; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gqa_gate_fast.asm - RDNA4 (gfx1201)
; VGPR-Resident b128 GQA Decode + Sigmoid Output Gate (36 VGPRs, 0 B LDS!)
;
; Eliminates ALL Q re-loads, ALL LDS O-accumulator traffic, and ALL b32 scalar
; K/V loads from k_gqa_gate.asm:
;   - Q[0..255] loaded ONCE before .t_loop via 2x global_load_b128 -> v8..v15
;   - O[0..255] kept 100% in VGPRs v16..v23 (0 B LDS!)
;   - K[t] loaded via 2x global_load_b128 -> v24..v31
;   - V[t] issued via 2x global_load_b128 BEFORE softmax/DPP/O*=alpha so V
;     memory latency is completely hidden behind softmax math!
;   - Output written via 2x global_store_b128!
;
; Kernarg (56B, identical to k_gqa_gate.asm; out_q8 must be 0):
;   +0x00: u64 out      (float[B, 16, 256])
;   +0x08: u64 Q        (float[B, 16, 256])
;   +0x10: u64 K_cache  (float[max_seq, 2, 256])
;   +0x18: u64 V_cache  (float[max_seq, 2, 256])
;   +0x20: u64 gate     (float[B, 16, 256])
;   +0x28: u32 seq_len  (base seq_len; causal seq_len_t = seq_len + tok)
;   +0x2C: f32 scale    (0.0625f)
;   +0x30: u64 out_q8   (unused, 0)
; Launch: block_x = 32, grid_x = B * 16 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_GLOBAL_STORE_B128 4       ; vaddr, vdata(4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

RDNA4_KERNEL_DESC 256, 56, 0, 36, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (tok*16 + h)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=Q, s[8:9]=K, s[10:11]=V
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=gate, s14=seq_len, s15=scale
    R4_S_WAIT_KMCNT      0

    ; Causal seq_len_t = seq_len + (tgid >> 4)
    R4_S_LSHR_B32        20, 2, R_IMM(4)
    R4_S_ADD_CO_U32      14, 14, 20

    ; Offset out, Q, gate by tgid * 1024
    R4_S_MOV_B32_LIT     18, 2048                   ; kv_stride = 2 * 256 * 4
    R4_S_LSHL_B32        19, 2, R_IMM(10)
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; kvh = (tgid & 15) >> 3 -> offset K, V by kvh * 1024
    R4_S_LSHR_B32        20, 2, R_IMM(3)
    R4_S_AND_B32         20, 20, R_IMM(1)
    R4_S_LSHL_B32        20, 20, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Precompute lane offsets:
    ;   v3  = lane * 16 (covers bytes 0..511 at +0 and 512..1023 at +512)
    ;   v32 = (lane ^ 16) * 4 (cross-half bpermute index)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_XOR_B32_E32     32, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 32, R_IMM(2), 32

    ; Load Q[0..255] ONCE into v8..v15 (2x global_load_b128)
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 512

    ; Zero O[0..255] in v16..v23, init m = -2^99 (v1), l = 0.0f (v2)
    R4_V_MOV_B32_LIT     1, 0xF1000000
    R4_V_MOV_B32_E32     2, R_IMM(0)
%assign _i 16
%rep 8
    R4_V_MOV_B32_E32     _i, R_IMM(0)
%assign _i (_i + 1)
%endrep

    R4_S_MOV_B32         22, R_IMM(0)               ; t = 0
    R4_S_WAIT_LOADCNT    0                          ; Q is ready in v8..v15

.t_loop:
    ; 1. Load K[t] (2x b128 -> v24..v31)
    R4_GLOBAL_LOAD_B128  24, 3, 8, 0
    R4_GLOBAL_LOAD_B128  28, 3, 8, 512
    R4_S_WAIT_LOADCNT    0

    ; 2. Partial Q . K dot (8 floats/lane -> v4)
    R4_V_MUL_F32_E32     4, R_VSRC(8),  24
    R4_V_FMAC_F32_E32    4, R_VSRC(9),  25
    R4_V_FMAC_F32_E32    4, R_VSRC(10), 26
    R4_V_FMAC_F32_E32    4, R_VSRC(11), 27
    R4_V_FMAC_F32_E32    4, R_VSRC(12), 28
    R4_V_FMAC_F32_E32    4, R_VSRC(13), 29
    R4_V_FMAC_F32_E32    4, R_VSRC(14), 30
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 31

    ; 3. Issue V[t] load EARLY (hides V latency behind DPP + softmax + O*=alpha!)
    R4_GLOBAL_LOAD_B128  24, 3, 10, 0
    R4_GLOBAL_LOAD_B128  28, 3, 10, 512

    ; 4. Wave32 DPP reduction -> full sum in v4 across all 32 lanes
    R4_V_ADD_F32_DPP     4, 4, 4, 0x00B1
    R4_V_ADD_F32_DPP     4, 4, 4, 0x004E
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0164
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0168
    R4_DS_BPERMUTE_B32   33, 32, 4
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 33

    ; 5. Online softmax update
    R4_V_MUL_F32_E32     4, 15, 4                   ; score = dot * scale
    R4_V_MAX_NUM_F32_E32 5, R_VSRC(1), 4            ; new_m
    R4_V_SUB_F32_E32     6, R_VSRC(1), 5
    R4_V_MUL_F32_LIT     6, 0x3FB8AA3B, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)               ; alpha
    R4_V_SUB_F32_E32     7, R_VSRC(4), 5
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 7
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; p
    R4_V_MUL_F32_E32     2, R_VSRC(2), 6
    R4_V_ADD_F32_E32     2, R_VSRC(2), 7
    R4_V_MOV_B32_E32     1, R_VSRC(5)

    ; 6. Rescale O[0..7] *= alpha while V[t] finishes loading
%assign _i 0
%rep 8
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), 6
%assign _i (_i + 1)
%endrep

    ; 7. Accumulate O[0..7] += p * V[t]
    R4_S_WAIT_LOADCNT    0
%assign _i 0
%rep 8
    R4_V_FMAC_F32_E32    (16 + _i), R_VSRC(7), (24 + _i)
%assign _i (_i + 1)
%endrep

    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_LT_U32      22, 14
    R4_S_CBRANCH_SCC1    .t_loop

    ; Epilogue: load gate[0..255] (2x b128), apply (O / l) * sigmoid(gate), store 2x b128!
    R4_GLOBAL_LOAD_B128  24, 3, 12, 0
    R4_GLOBAL_LOAD_B128  28, 3, 12, 512
    R4_V_RCP_F32_E32     2, R_VSRC(2)               ; inv_l = 1.0f / l
%assign _i 0
%rep 8
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), 2
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
%assign _i 0
%rep 8
    R4_V_MUL_F32_LIT     (24 + _i), 0xBFB8AA3B, (24 + _i)
    R4_V_EXP_F32_E32     (24 + _i), R_VSRC(24 + _i)
    R4_V_ADD_F32_E32     (24 + _i), R_F1, (24 + _i)
    R4_V_RCP_F32_E32     (24 + _i), R_VSRC(24 + _i)
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), (24 + _i)
%assign _i (_i + 1)
%endrep

    R4_GLOBAL_STORE_B128 3, 16, 4, 0
    R4_GLOBAL_STORE_B128 3, 20, 4, 512
    R4_S_ENDPGM
