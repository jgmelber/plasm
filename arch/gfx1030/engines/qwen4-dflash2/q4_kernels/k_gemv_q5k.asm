; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_q5k.asm - RDNA4 (gfx1201) DP4A Dense Q5_K x Q8_1 GEMV
; Kernarg (32B): { u64 y, u64 W_q5k, u64 x_q8_1, u32 M, u32 K } (K % 256 == 0)
; Launch: block_x = 32, grid_x = M * 32 (1 Wave32 per output row)
; Used for blk.40 MTP layer dense projections (eh_proj, hc_*, attn_*, shexp_*).
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x_q8_1, s10=M, s11=K
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 11, R_IMM(8)           ; s12 = n_sblks = K >> 8
    R4_S_MOV_B32_LIT     16, 176                    ; Q5_K super-block bytes
    R4_S_MOV_B32_LIT     17, 320                    ; 8 * 40 bytes per super-block in Q8_1
    R4_S_MUL_I32         13, 12, 16                 ; s13 = row_bytes
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32_LIT     30, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     31, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     32, 0x30303030
    R4_S_MOV_B32_LIT     33, 0xBE000000             ; -0.125f
    R4_S_MOV_B32_LIT     34, 0x01010101

    ; Per-lane offsets (g = lane >> 3 in 0..3, l = lane & 7 in 0..7)
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = lane * 4
    R4_V_LSHRREV_B32_E32 25, R_IMM(3), 0            ; v25 = g
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      21, R_VSRC(25), 14         ; v21 = g * 80
    R4_V_AND_B32_E32     26, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 26           ; v26 = l * 4
    R4_V_ADD_NC_U32_E32  22, R_IMM(8), 26
    R4_V_ADD_NC_U32_E32  22, R_VSRC(21), 22         ; v22 = g * 80 + 8 + l * 4
    R4_V_AND_B32_E32     23, R_IMM(1), 25
    R4_V_LSHLREV_B32_E32 23, R_IMM(4), 23
    R4_V_ADD_NC_U32_E32  24, R_IMM(8), 23
    R4_V_LSHLREV_B32_E32 27, R_IMM(1), 25           ; v27 = 2 * g
    R4_V_ADD_NC_U32_E32  28, R_IMM(1), 27           ; v28 = 2 * g + 1

    R4_S_MOV_B32         15, R_IMM(0)

.sb_loop:
    R4_S_LOAD_B128       20, 6, 0
    R4_GLOBAL_LOAD_B32   19, 26, 6, 16              ; v19 = qh[l*4 .. +3]
    R4_GLOBAL_LOAD_B32   6, 3, 6, 48                ; v6  = qs[lane*4 .. +3]
    R4_GLOBAL_LOAD_B64   8, 21, 8, 0                ; v8=dx0, v9=sx0
    R4_GLOBAL_LOAD_B32   7, 22, 8, 0                ; v7=qx0
    R4_GLOBAL_LOAD_B64   10, 21, 8, 40              ; v10=dx1, v11=sx1
    R4_GLOBAL_LOAD_B32   12, 22, 8, 40              ; v12=qx1
    R4_S_WAIT_KMCNT      0

    R4_V_CVT_F32_F16_E32 4, 20
    R4_S_LSHR_B32        20, 20, R_IMM(16)
    R4_V_CVT_F32_F16_E32 5, 20

    R4_S_AND_B32         24, 21, 30
    R4_S_AND_B32         25, 22, 30
    R4_S_AND_B32         26, 23, 31
    R4_S_LSHR_B32        14, 21, R_IMM(2)
    R4_S_AND_B32         14, 14, 32
    R4_S_OR_B32          26, 26, 14
    R4_S_LSHR_B32        27, 23, R_IMM(4)
    R4_S_AND_B32         27, 27, 31
    R4_S_LSHR_B32        14, 22, R_IMM(2)
    R4_S_AND_B32         14, 14, 32
    R4_S_OR_B32          27, 27, 14

    R4_V_MOV_B32_E32     15, 26
    R4_V_MOV_B32_E32     16, 27
    R4_V_CMP_LE_U32_E32  R_IMM(2), 25
    R4_V_CNDMASK_B32_E32 13, 24, 15
    R4_V_CNDMASK_B32_E32 14, 25, 16

    R4_V_BFE_U32         15, R_VSRC(13), R_VSRC(23), R_IMM(8)
    R4_V_BFE_U32         16, R_VSRC(14), R_VSRC(23), R_IMM(8)
    R4_V_BFE_U32         17, R_VSRC(13), R_VSRC(24), R_IMM(8)
    R4_V_BFE_U32         18, R_VSRC(14), R_VSRC(24), R_IMM(8)
    R4_V_CVT_F32_U32_E32 15, R_VSRC(15)
    R4_V_CVT_F32_U32_E32 16, R_VSRC(16)
    R4_V_CVT_F32_U32_E32 17, R_VSRC(17)
    R4_V_CVT_F32_U32_E32 18, R_VSRC(18)
    R4_V_MUL_F32_E32     15, R_VSRC(4), 15
    R4_V_MUL_F32_E32     16, R_VSRC(5), 16
    R4_V_MUL_F32_E32     17, R_VSRC(4), 17
    R4_V_MUL_F32_E32     18, R_VSRC(5), 18

    R4_S_WAIT_LOADCNT    0

    R4_V_AND_B32_E32     13, 31, 6
    R4_V_LSHRREV_B32_E32 29, R_VSRC(27), 19
    R4_V_AND_B32_E32     29, 34, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 29
    R4_V_OR_B32_E32      13, R_VSRC(13), 29
    R4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(13), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     15, R_VSRC(15), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(15), 13
    R4_V_MUL_F32_E32     16, R_VSRC(16), 9
    R4_V_FMAC_F32_E32    1, 33, 16

    R4_V_LSHRREV_B32_E32 14, R_IMM(4), 6
    R4_V_AND_B32_E32     14, 31, 14
    R4_V_LSHRREV_B32_E32 29, R_VSRC(28), 19
    R4_V_AND_B32_E32     29, 34, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 29
    R4_V_OR_B32_E32      14, R_VSRC(14), 29
    R4_V_DOT4_I32_I8     14, R_VSRC(12), R_VSRC(14), R_IMM(0)
    R4_V_CVT_F32_I32_E32 14, R_VSRC(14)
    R4_V_MUL_F32_E32     17, R_VSRC(17), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(17), 14
    R4_V_MUL_F32_E32     18, R_VSRC(18), 11
    R4_V_FMAC_F32_E32    1, 33, 18

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .sb_loop

    R4_WAVE32_SUM_F32    1, 7

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM
