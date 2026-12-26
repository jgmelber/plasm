; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/serve/dspark/kernels/k_dsp_markov_bias.asm
; DSpark vanilla Markov head, one draft step, this GPU's vocab shard (65536 columns):
;   logits[r][v] += sum_k W2[v][k] * E[r][k]      r = 0..c-1, v = 0..65535, k = 0..255
; E[r] = markov_w1[prev_r] (BF16 rows gathered by this kernel from the replicated W1 table by the
; prev_ids array: prev_0 = the anchor, prev_s = draft s-1), W2 = markov_w2 rows [g*65536, (g+1)*65536) (BF16 [65536, 256]).
; logits = the step's base-logit row of request 0 (DSP_WS_LOGITS + s * 262144); request r's row
; is at + r * req_row_stride (8-row slots: 8 * 262144 B). Result: corrected F32 logits in place,
; read next by k_cb_lmhead_sample_topk_ergo with row_stride = req_row_stride.
;
; One thread per vocab column: W2[v] (256 BF16 = 128 dwords) stays in v[64:191]; E is staged once
; per WG into LDS as F32 [64][256] (64 KiB); per row r the dot product is 256
; v_fma_mix_f32_bf16 (src0 = BF16 half of a W2 dword via op_sel, src1 = F32 E, src2 = acc) into
; 4 accumulators, then one RMW of the logit. W2 is read once per step (32 MiB / GPU).
; Accumulation order differs from a plain F32 dot (4 partial sums): ~1 ulp-level differences.
;
; Kernarg (40 B):
;   +0x00 u64 logits          f32, row of request 0 for this step
;   +0x08 u64 w2              bf16[65536, 256] (this GPU's shard)
;   +0x10 u64 w1              bf16[262144, 256] markov_w1 (replicated)
;   +0x18 u32 c               1..64
;   +0x1C u32 req_row_stride  bytes between requests' logit rows
;   +0x20 u64 prev_ids        u32[64] previous token per request; entries >= c must hold a valid
;                             id (the host writes 0): all 64 rows are staged
; Launch: block_x = 256 (8 Wave32), grid_x = 256 WGs * 256 (65536 columns), lds_bytes = 65536,
;         vgprs = 256
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define VA_WAIT  G1250_S_WAIT_ALU 0x0f9f      ; s_wait_alu depctr_va_vdst(0)

; v_fma_mix_f32_bf16 vdst, vsrc0(bf16 half sel), vsrc1(f32), vsrc2(f32) op_sel_hi:[1,0,0]
; (encodings checked with llvm-mc --mcpu=gfx1250: lo half 0xCC3D0000, hi half adds 0x800)
%macro MIXBF 5 ; vdst, vsrc0, sel(0 lo / 1 hi), vsrc1, vsrc2
    dd (0xCC3D0000 | (((%3) & 1) << 11) | ((%1) & 0xFF))
    dd (0x08000000 | ((256 + (%5)) << 18) | ((256 + (%4)) << 9) | (256 + (%2)))
%endmacro

GFX1250_KERNEL_DESC 256, 40, 65536, 256, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg (0..255): columns wg*256 .. +255
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5] logits, s[6:7] w2, s[8:9] w1, s10 c, s11 stride
    R4_S_LOAD_B64        18, 0, 32                  ; s[18:19] prev_ids
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     16, 0xFFFF0000

    ; ---- Stage E = W1[prev] (bf16) -> LDS f32 [64][256]: thread t, it = 0..7: 16-B chunk
    ;      q = it*256 + t = row (it*8 + t/32), chunk t%32 of that row ----
    R4_V_LSHRREV_B32_E32 20, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20           ; v20 = (t / 32) * 4 (prev_ids byte offset)
    R4_V_AND_B32_E32     21, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(4), 21           ; v21 = (t % 32) * 16
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 0             ; v3 = t * 32 (LDS byte offset)
    VA_WAIT
    %assign _it 0
    %rep 8
    R4_GLOBAL_LOAD_B32   (24 + _it), 20, 18, (_it * 32)
    %assign _it _it + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _it 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (24 + _it), R_IMM(9), (24 + _it)
    R4_V_ADD_NC_U32_E32  (24 + _it), R_VSRC(21), (24 + _it)   ; prev * 512 + chunk * 16
    %assign _it _it + 1
    %endrep
    VA_WAIT
    %assign _it 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (192 + _it * 4), (24 + _it), 8, 0
    %assign _it _it + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _it 0
    %rep 8
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (64 + _it * 8 + _d * 2), R_IMM(16), (192 + _it * 4 + _d)
    R4_V_AND_B32_E32     (64 + _it * 8 + _d * 2 + 1), 16, (192 + _it * 4 + _d)
    %assign _d _d + 1
    %endrep
    %assign _it _it + 1
    %endrep
    VA_WAIT
    %assign _it 0
    %rep 8
    R4_DS_STORE_B128     3, (64 + _it * 8), (_it * 8192)
    R4_DS_STORE_B128     3, (64 + _it * 8 + 4), (_it * 8192 + 16)
    %assign _it _it + 1
    %endrep
    R4_S_WAIT_DSCNT      0                          ; v[64:127] free again
    R4_S_BARRIER

    ; ---- W2 row of column v = wg*256 + t -> v[64:191] ----
    R4_S_LSHL_B32        15, 2, R_IMM(17)           ; wg * 256 * 512
    R4_V_LSHLREV_B32_E32 7, R_IMM(9), 0             ; t * 512
    R4_V_ADD_NC_U32_E32  7, 15, 7                   ; v7 = v * 512
    R4_S_LSHL_B32        15, 2, R_IMM(10)           ; wg * 256 * 4
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  1, 15, 1                   ; v1 = v * 4
    VA_WAIT
    %assign _j 0
    %rep 32
    R4_GLOBAL_LOAD_B128  (64 + _j * 4), 7, 6, (_j * 16)
    %assign _j _j + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; ---- rows ----
    R4_S_MOV_B32         12, R_IMM(0)               ; s12 = r
    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = r * req_row_stride
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = r * 1024 (LDS row)
.row:
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .row_go
    R4_S_WAIT_STORECNT   0                          ; drain the last row's stores before exit
    R4_S_ENDPGM
.row_go:
    G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  5, 13, 1                   ; v5 = r * stride + v * 4
    R4_V_MOV_B32_E32     3, 14                      ; v3 = LDS row base (uniform)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    VA_WAIT
    R4_GLOBAL_LOAD_B32   6, 5, 4, 0                 ; old logit (overlaps the dot product)
    %assign _q 0
    %rep 4                                          ; 4 quarters of 64 k
    %assign _l 0
    %rep 16
    R4_DS_LOAD_B128      (192 + _l * 4), 3, (_q * 256 + _l * 16)
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    %assign _l _l + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    ; k = _q*64 + m, m = 0..63: E f32 in v[192 + m]; W2 dword (k >> 1) = v[64 + _q*32 + (m >> 1)]
    %assign _m 0
    %rep 64
    %if (_m & 3) == 0
    %assign _acc 2
    %else
    %assign _acc ((_m & 3) + 7)
    %endif
    MIXBF                _acc, (64 + _q * 32 + (_m >> 1)), (_m & 1), (192 + _m), _acc
    %assign _m _m + 1
    %endrep
    %assign _q _q + 1
    %endrep
    R4_V_ADD_F32_E32     2, R_VSRC(8), 2
    R4_V_ADD_F32_E32     9, R_VSRC(10), 9
    R4_V_ADD_F32_E32     2, R_VSRC(9), 2            ; acc
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     6, R_VSRC(2), 6
    VA_WAIT
    R4_GLOBAL_STORE_B32  5, 6, 4, 0
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_ADD_CO_U32      13, 13, 11
    R4_S_MOV_B32_LIT     15, 1024
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_BRANCH          .row

    ; 16 KiB of s_nop: instruction prefetch reads past s_endpgm
    times 4096 dd 0xBF800000
