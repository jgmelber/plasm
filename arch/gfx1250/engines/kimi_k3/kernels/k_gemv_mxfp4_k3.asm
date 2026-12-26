; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_gemv_mxfp4_k3.asm - gfx1250-strict Quark MXFP4 GEMV
;
; Computes y[m] = dot(dequant_mxfp4(W[m, :]), x[:]) for m = 0..M-1.
; Matches amd/Kimi-K3-Quark-MXFP4-AttnFP8:
;   - Layer 0 dense MLP (33792x7168, 7168x33792)
;   - Layers 1..92 Latent MoE experts (w1/w3: 3072x3584, w2: 3584x3072)
;   - W_fp4: [M, K/2] uint8 (2x E2M1 nibbles/byte)
;   - S_w:   [M, K/32] uint8 (E8M0 unsigned exponent: scale = (u32)e8m0 << 23)
;
; Parallelism: 1 Wave32 (32 lanes) per output row m = tgid_x.
; Processes 128 K-elements/iter (4 MXFP4 blocks of 32).
;
; Kernarg (40B):
;   +0x00: u64 y_out  (f32[M])
;   +0x08: u64 W_fp4  (u8[M, K/2])
;   +0x10: u64 S_e8m0 (u8[M, K/32])
;   +0x18: u64 x_f32  (f32[K])
;   +0x20: u32 M
;   +0x24: u32 K (multiple of 128)
; Launch: block_x = 32, grid_x = M * 32, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row m
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=S, s[10:11]=x
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M, s13=K
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Initialize 8-entry E2M1 magnitude LUT in LDS[0..28]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lut_done
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_LIT     2, 0x00000000              ; 0.0f
    R4_DS_STORE_B32      1, 2, 0
    R4_V_MOV_B32_LIT     2, 0x3F000000              ; 0.5f
    R4_DS_STORE_B32      1, 2, 4
    R4_V_MOV_B32_LIT     2, 0x3F800000              ; 1.0f
    R4_DS_STORE_B32      1, 2, 8
    R4_V_MOV_B32_LIT     2, 0x3FC00000              ; 1.5f
    R4_DS_STORE_B32      1, 2, 12
    R4_V_MOV_B32_LIT     2, 0x40000000              ; 2.0f
    R4_DS_STORE_B32      1, 2, 16
    R4_V_MOV_B32_LIT     2, 0x40400000              ; 3.0f
    R4_DS_STORE_B32      1, 2, 20
    R4_V_MOV_B32_LIT     2, 0x40800000              ; 4.0f
    R4_DS_STORE_B32      1, 2, 24
    R4_V_MOV_B32_LIT     2, 0x40C00000              ; 6.0f
    R4_DS_STORE_B32      1, 2, 28
    R4_S_WAIT_DSCNT      0
.lut_done:
    R4_S_MOV_B32         S_EXEC_LO, 14

    ; Advance W by m*(K/2) and S by m*(K/32)
    R4_S_LSHR_B32        15, 13, R_IMM(1)
    R4_S_MUL_I32         16, 2, 15
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHR_B32        15, 13, R_IMM(5)
    R4_S_MUL_I32         16, 2, 15
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHR_B32        14, 13, R_IMM(7)           ; n_iters = K / 128
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 64                     ; W stride = 64 B
    R4_S_MOV_B32_LIT     17, 4                      ; S stride = 4 B
    R4_S_MOV_B32_LIT     18, 512                    ; x stride = 512 B

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; acc = 0.0f
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; lane * 2
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; lane * 16
    R4_V_LSHRREV_B32_E32 4, R_IMM(3), 0             ; lane >> 3

.k_lp:
    R4_GLOBAL_LOAD_U16   5, 2, 6, 0                 ; 4 x FP4 nibbles
    R4_GLOBAL_LOAD_U8    6, 4, 8, 0                 ; E8M0 scale byte
    R4_GLOBAL_LOAD_B128  8, 3, 10, 0                ; 4 x F32 inputs
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(23), 6            ; E8M0 -> F32
    R4_V_MOV_B32_E32     7, R_IMM(0)

%macro DECODE_NIB_FMAC 1 ; %1 = x_vreg
    R4_V_AND_B32_E32     12, R_IMM(7), 5
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_DS_LOAD_B32       13, 12, 0
    R4_V_AND_B32_E32     14, R_IMM(8), 5
    R4_V_LSHLREV_B32_E32 14, R_IMM(28), 14
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      13, R_VSRC(13), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(13), %1
    R4_V_LSHRREV_B32_E32 5, R_IMM(4), 5
%endmacro

    DECODE_NIB_FMAC      8
    DECODE_NIB_FMAC      9
    DECODE_NIB_FMAC      10
    DECODE_NIB_FMAC      11

    R4_V_FMAC_F32_E32    1, R_VSRC(7), 6

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

    R4_WAVE32_SUM_F32    1, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        15, 2, R_IMM(2)
    R4_V_MOV_B32_E32     2, 15
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
.done:
    R4_S_ENDPGM
