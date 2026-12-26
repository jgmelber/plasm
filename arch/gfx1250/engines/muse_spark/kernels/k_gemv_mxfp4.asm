; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gemv_mxfp4.asm - gfx1250-strict OCP MXFP4 (B=1) GEMV
;
; Computes y[m] = dot(dequant_mxfp4(W[m, :]), x[:]) for m = 0..M-1.
; OCP MXFP4 layout (Quark):
; - W_fp4: [M, K/2] uint8 (2 x E2M1 nibbles/byte, low nibble = even k)
; - S_w: [M, K/32] uint8 (E8M0 unsigned exponent: scale_f32 = (u32)e8m0 << 23!)
; - x_f32: [K] float32
;
; Parallelism: 1 Wave32 (32 lanes) per output row m = tgid_x.
; Each iteration processes 128 K-elements (4 MXFP4 blocks of 32):
; - Each lane reads 4 FP4 weights (2 bytes = 1 u16) + 4 F32 inputs (b128)
; - Scale e8m0 for lane's group (lane >> 3 = 0..3) loaded via 1 scalar u32!
; - Branchless E2M1 -> F32 decode: sign = (nib&8)<<28, mag = LUT[nib&7]
; - Exact E8M0 scale application: scale_f32 = e8m0 << 23 (1 cycle!)
; - Final Wave32 DPP reduction -> lane 0 stores y[m].
;
; Kernarg (40B):
; +0x00: u64 y_out (f32[M])
; +0x08: u64 W_fp4 (u8[M, K/2])
; +0x10: u64 S_e8m0 (u8[M, K/32])
; +0x18: u64 x_f32 (f32[K])
; +0x20: u32 M
; +0x24: u32 K (multiple of 128, e.g. 4096)
; Launch: block_x = 32, grid_x = M * 32, lds_bytes = 32 (8-entry E2M1 mag LUT)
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

    ; Initialize 8-entry E2M1 positive magnitude LUT in LDS[0..28] (lane 0..7):
    ; {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    ; Packed via lane-selected immediate stores (only lanes 0..7 active, 1x at start)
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

    ; Advance W_fp4 by m * (K/2), S_e8m0 by m * (K/32)
    R4_S_LSHR_B32        15, 13, R_IMM(1)           ; K/2
    R4_S_MUL_I32         16, 2, 15
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHR_B32        15, 13, R_IMM(5)           ; K/32
    R4_S_MUL_I32         16, 2, 15
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Loop counters & per-lane byte offsets
    R4_S_LSHR_B32        14, 13, R_IMM(7)           ; n_iters = K / 128
    R4_S_MOV_B32         15, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32_LIT     16, 64                     ; W stride = 128 / 2 = 64 B
    R4_S_MOV_B32_LIT     17, 4                      ; S stride = 128 / 32 = 4 B
    R4_S_MOV_B32_LIT     18, 512                    ; x stride = 128 * 4 = 512 B

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = acc = 0.0f
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; v2 = lane * 2 (W u16 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = lane * 16 (x b128 offset)
    R4_V_LSHRREV_B32_E32 4, R_IMM(3), 0             ; v4 = grp = lane >> 3 (0..3, S u8 offset)

.k_lp:
    R4_GLOBAL_LOAD_U16   5, 2, 6, 0                 ; v5 = 4 x FP4 nibbles
    R4_GLOBAL_LOAD_U8    6, 4, 8, 0                 ; v6 = e8m0 scale byte
    R4_GLOBAL_LOAD_B128  8, 3, 10, 0                ; v[8:11] = 4 x F32 inputs
    R4_S_WAIT_LOADCNT    0

    ; Convert E8M0 byte -> exact F32 power-of-2 scale in 1 cycle: (u32)e8m0 << 23!
    R4_V_LSHLREV_B32_E32 6, R_IMM(23), 6            ; v6 = scale_f32
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = block_dot = 0.0f

    ; Decode 4 nibbles via LDS[mag*4] | ((nib & 8) << 28)
    ; Nibble 0 (bits 3:0)
    R4_V_AND_B32_E32     12, R_IMM(7), 5
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_DS_LOAD_B32       13, 12, 0
    R4_V_AND_B32_E32     14, R_IMM(8), 5
    R4_V_LSHLREV_B32_E32 14, R_IMM(28), 14
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      13, R_VSRC(13), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(13), 8

    ; Nibble 1 (bits 7:4)
    R4_V_LSHRREV_B32_E32 5, R_IMM(4), 5
    R4_V_AND_B32_E32     12, R_IMM(7), 5
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_DS_LOAD_B32       13, 12, 0
    R4_V_AND_B32_E32     14, R_IMM(8), 5
    R4_V_LSHLREV_B32_E32 14, R_IMM(28), 14
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      13, R_VSRC(13), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(13), 9

    ; Nibble 2 (bits 11:8)
    R4_V_LSHRREV_B32_E32 5, R_IMM(4), 5
    R4_V_AND_B32_E32     12, R_IMM(7), 5
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_DS_LOAD_B32       13, 12, 0
    R4_V_AND_B32_E32     14, R_IMM(8), 5
    R4_V_LSHLREV_B32_E32 14, R_IMM(28), 14
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      13, R_VSRC(13), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(13), 10

    ; Nibble 3 (bits 15:12)
    R4_V_LSHRREV_B32_E32 5, R_IMM(4), 5
    R4_V_AND_B32_E32     12, R_IMM(7), 5
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_DS_LOAD_B32       13, 12, 0
    R4_V_AND_B32_E32     14, R_IMM(8), 5
    R4_V_LSHLREV_B32_E32 14, R_IMM(28), 14
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      13, R_VSRC(13), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(13), 11

    ; Accumulate scaled block_dot into acc
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 6

    ; Advance W, S, x pointers
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

    ; Wave32 DPP reduction -> lane 0 stores y[m]
    R4_WAVE32_SUM_F32    1, 12
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        19, 2, R_IMM(2)            ; m * 4
    R4_V_MOV_B32_E32     15, 19
    R4_GLOBAL_STORE_B32  15, 1, 4, 0
.done:
    R4_S_ENDPGM
