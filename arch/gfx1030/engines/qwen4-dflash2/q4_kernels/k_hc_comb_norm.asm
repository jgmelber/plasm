; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_hc_comb_norm.asm - RDNA4 (gfx1201) Fused HC Combine + Next
;   Grouped RMSNorm + Inline Wave32 Q8_1 Quantizer!
;
; Eliminates 79 serial AQL barriers + 79 x 128 KiB VRAM roundtrips per step!
; Keeps all 8 updated res_hc values/thread in VGPRs v24..v31 across RMSNorm!
;
; Kernarg (64B):
;   +0x00: u64 res_hc       (float[B, 4, 2048], updated in-place)
;   +0x08: u64 block_out    (float[B, 2048])
;   +0x10: u64 inject       (float[B, 512]: inject[0..3] at +0, stride 2048B)
;   +0x18: u64 shexp_out    (0 => skip; else float[B, 2048])
;   +0x20: u64 shexp_gate   (float[B, 4], stride 16B)
;   +0x28: u64 next_norm_w  (float[4, 2048])
;   +0x30: u64 out_xn       (float[B, 4, 2048])
;   +0x38: u64 out_xn_q8    (Q8_1[B, 4, 2048], stride 2560B/stream)
; Launch: block_x = 256, grid_x = B * 4 * 256 (16*256 for B=4), lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 64, 1024, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..15)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=res_hc, s[6:7]=blk, s[8:9]=inj, s[10:11]=shexp_out
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=shexp_gate, s[14:15]=norm_w, s[16:17]=out_xn, s[18:19]=out_q8
    R4_S_WAIT_KMCNT      0

    ; tok = tgid >> 2, c = tgid & 3
    R4_S_LSHR_B32        20, 2, R_IMM(2)            ; s20 = tok (0..3)
    R4_S_AND_B32         21, 2, R_IMM(3)            ; s21 = c   (0..3)

    ; Offset res_hc & out_xn by tgid * 8192; out_q8 by tgid * 2560; norm_w by c * 8192
    R4_S_LSHL_B32        22, 2, R_IMM(13)           ; tgid * 8192
    R4_S_ADD_CO_U32      4, 4, 22
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 22
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_MOV_B32_LIT     22, 2560
    R4_S_MUL_I32         22, 2, 22                  ; tgid * 2560
    R4_S_ADD_CO_U32      18, 18, 22
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LSHL_B32        22, 21, R_IMM(13)          ; c * 8192
    R4_S_ADD_CO_U32      14, 14, 22
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Offset block_out by tok * 8192; inject by tok * 2048 + c * 4
    R4_S_LSHL_B32        22, 20, R_IMM(13)          ; tok * 8192
    R4_S_ADD_CO_U32      6, 6, 22
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        22, 20, R_IMM(11)          ; tok * 2048
    R4_S_LSHL_B32        23, 21, R_IMM(2)           ; c * 4
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_ADD_CO_U32      8, 8, 22
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        23, 8, 0                   ; s23 = inject[tok, c]

    ; Check optional shexp_out != 0 -> s30 != 0
    R4_S_OR_B32          30, 10, 11
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sh_setup
    R4_S_LSHL_B32        22, 20, R_IMM(13)          ; tok * 8192
    R4_S_ADD_CO_U32      10, 10, 22
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        22, 20, R_IMM(4)           ; tok * 16
    R4_S_ADD_CO_U32      12, 12, 22
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        31, 12, 0                  ; s31 = shexp_gate[tok]
.no_sh_setup:
    R4_S_WAIT_KMCNT      0

    ; v3 = w_inj = 2.0 * sigmoid(inject * 0.25)
    R4_V_MOV_B32_E32     3, 23
    R4_V_MUL_F32_LIT     3, 0x3E800000, 3
    R4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     3, R_F2, 3

    ; v4 = w_shexp = sigmoid(shexp_gate) (if s30 != 0)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sh_sig
    R4_V_MOV_B32_E32     4, 31
    R4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_RCP_F32_E32     4, R_VSRC(4)
.no_sh_sig:

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f

    ; --- Pass 1: Update 8 elements in res_hc, cache in v24..v31, accumulate sum_sq ---
    ; Batched loads (2 waits instead of 8 waits!)
    R4_GLOBAL_LOAD_B32   24, 1, 4, 0
    R4_GLOBAL_LOAD_B32   25, 1, 4, 1024
    R4_GLOBAL_LOAD_B32   26, 1, 4, 2048
    R4_GLOBAL_LOAD_B32   27, 1, 4, 3072
    R4_GLOBAL_LOAD_B32   28, 1, 4, 4096
    R4_GLOBAL_LOAD_B32   29, 1, 4, 5120
    R4_GLOBAL_LOAD_B32   30, 1, 4, 6144
    R4_GLOBAL_LOAD_B32   31, 1, 4, 7168

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_no_shexp

    ; First 4 elements (k=0..3)
    R4_GLOBAL_LOAD_B32   8,  1, 6, 0
    R4_GLOBAL_LOAD_B32   9,  1, 6, 1024
    R4_GLOBAL_LOAD_B32   10, 1, 6, 2048
    R4_GLOBAL_LOAD_B32   11, 1, 6, 3072
    R4_GLOBAL_LOAD_B32   12, 1, 10, 0
    R4_GLOBAL_LOAD_B32   13, 1, 10, 1024
    R4_GLOBAL_LOAD_B32   14, 1, 10, 2048
    R4_GLOBAL_LOAD_B32   15, 1, 10, 3072
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 4
    R4_V_FMAC_F32_E32    (8 + _k), R_VSRC(12 + _k), 4
    R4_V_FMAC_F32_E32    (24 + _k), R_VSRC(8 + _k), 3
    R4_GLOBAL_STORE_B32  1, (24 + _k), 4, (_k * 1024)
    R4_V_FMAC_F32_E32    2, R_VSRC(24 + _k), (24 + _k)
%assign _k (_k + 1)
%endrep

    ; Second 4 elements (k=4..7)
    R4_GLOBAL_LOAD_B32   8,  1, 6, 4096
    R4_GLOBAL_LOAD_B32   9,  1, 6, 5120
    R4_GLOBAL_LOAD_B32   10, 1, 6, 6144
    R4_GLOBAL_LOAD_B32   11, 1, 6, 7168
    R4_GLOBAL_LOAD_B32   12, 1, 10, 4096
    R4_GLOBAL_LOAD_B32   13, 1, 10, 5120
    R4_GLOBAL_LOAD_B32   14, 1, 10, 6144
    R4_GLOBAL_LOAD_B32   15, 1, 10, 7168
    R4_S_WAIT_LOADCNT    0
%assign _k 4
%rep 4
    R4_V_FMAC_F32_E32    (4 + _k), R_VSRC(8 + _k), 4
    R4_V_FMAC_F32_E32    (24 + _k), R_VSRC(4 + _k), 3
    R4_GLOBAL_STORE_B32  1, (24 + _k), 4, (_k * 1024)
    R4_V_FMAC_F32_E32    2, R_VSRC(24 + _k), (24 + _k)
%assign _k (_k + 1)
%endrep
    R4_S_BRANCH          .p1_done

.p1_no_shexp:
    R4_GLOBAL_LOAD_B32   8,  1, 6, 0
    R4_GLOBAL_LOAD_B32   9,  1, 6, 1024
    R4_GLOBAL_LOAD_B32   10, 1, 6, 2048
    R4_GLOBAL_LOAD_B32   11, 1, 6, 3072
    R4_GLOBAL_LOAD_B32   12, 1, 6, 4096
    R4_GLOBAL_LOAD_B32   13, 1, 6, 5120
    R4_GLOBAL_LOAD_B32   14, 1, 6, 6144
    R4_GLOBAL_LOAD_B32   15, 1, 6, 7168
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 8
    R4_V_FMAC_F32_E32    (24 + _k), R_VSRC(8 + _k), 3
    R4_GLOBAL_STORE_B32  1, (24 + _k), 4, (_k * 1024)
    R4_V_FMAC_F32_E32    2, R_VSRC(24 + _k), (24 + _k)
%assign _k (_k + 1)
%endrep

.p1_done:
    ; --- Fast 256-thread DPP + 1-barrier sum reduction (1 barrier instead of 9!) ---
    ; Also prefetch ALL 8 next_norm_w into v32..v39 in parallel with reduction!
    R4_GLOBAL_LOAD_B32   32, 1, 14, 0
    R4_GLOBAL_LOAD_B32   33, 1, 14, 1024
    R4_GLOBAL_LOAD_B32   34, 1, 14, 2048
    R4_GLOBAL_LOAD_B32   35, 1, 14, 3072
    R4_GLOBAL_LOAD_B32   36, 1, 14, 4096
    R4_GLOBAL_LOAD_B32   37, 1, 14, 5120
    R4_GLOBAL_LOAD_B32   38, 1, 14, 6144
    R4_GLOBAL_LOAD_B32   39, 1, 14, 7168

    R4_V_ADD_F32_DPP     2, 2, 2, 0x00B1
    R4_V_ADD_F32_DPP     2, 2, 2, 0x004E
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0164
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0168
    R4_V_MOV_B32_E32     6, R_IMM(64)
    R4_DS_BPERMUTE_B32   7, 6, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 7

    ; Lane 0 of each wave (tid & 31 == 0) stores wave sum to LDS[wave_id * 4]
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_STORE_B32      6, 2, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_S_BARRIER

    ; Every wave loads LDS[0..28] into lanes 0..7, 3-step DPP, broadcasts lane 0 -> v7!
    R4_V_AND_B32_E32     6, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_DPP     7, 7, 7, 0x00B1
    R4_V_ADD_F32_DPP     7, 7, 7, 0x004E
    R4_V_ADD_F32_DPP     7, 7, 7, 0x0164
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_BPERMUTE_B32   7, 6, 7
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_MUL_F32_LIT     7, 0x3A000000, 7           ; / 2048.0f (1/2048 = 0x3A000000)
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6f
    R4_V_RSQ_F32_E32     7, R_VSRC(7)               ; v7 = inv_rms

    ; --- Pass 2: Normalize cached v24..v31 * v32..v39 -> out_xn (F32) + out_xn_q8 (Q8_1)! ---
%assign _k 0
%rep 8
    %assign _off (_k * 1024)
    R4_V_MUL_F32_E32     5, R_VSRC(24 + _k), (32 + _k)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7            ; val = res * w * inv_rms
    R4_GLOBAL_STORE_B32  1, 5, 16, _off             ; out_xn
    %if _k == 0
        R4_V_MOV_B32_E32 6, R_VSRC(0)
    %else
        R4_S_MOV_B32_LIT 22, (_k * 256)
        R4_V_ADD_NC_U32_E32 6, 22, 0
    %endif
    WAVE32_QUANT_Q8_1    5, 6, 18, 8, 24
%assign _k (_k + 1)
%endrep

    R4_S_ENDPGM
