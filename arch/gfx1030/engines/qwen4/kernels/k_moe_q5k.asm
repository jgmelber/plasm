; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_q5k.asm - RDNA4 (gfx1201) DP4A Batched 8-Expert Q5_K GEMV
; Uses hardware V_DOT4_I32_IU8 (Q5_K x Q8_1): processes ENTIRE 256-elem
; super-block in ONE pass of 32 lanes!
; GGML Q5_K super-block (256 elems, 176 bytes):
;   +0: fp16 d, +2: fp16 dmin, +4: scales[12], +16: qh[32], +48: qs[128]
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 56, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       28, 0, 32
    R4_S_LOAD_B64        32, 0, 48
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         40, 6
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32         42, 8
    R4_S_MOV_B32         43, 9

    R4_S_LSHR_B32        12, 31, R_IMM(8)
    R4_S_MOV_B32_LIT     16, 176
    R4_S_MOV_B32_LIT     17, 320
    R4_S_MUL_I32         13, 12, 16
    R4_S_MUL_I32         44, 12, 17

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 0xBE000000             ; -0.125f
    R4_S_MOV_B32_LIT     54, 0x01010101

    ; Per-lane offsets (g = lane >> 3 in 0..3, l = lane & 7 in 0..7):
    ;   v3  = lane * 4                 (qs[128] offset at +48)
    ;   v26 = l * 4                    (qh[32] offset at +16)
    ;   v27 = g * 2                    (qh bit shift for 2g)
    ;   v28 = g * 2 + 1                (qh bit shift for 2g+1)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0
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
    R4_V_MOV_B32_E32     20, R_IMM(0)

    R4_S_OR_B32          36, 28, 29
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_down

    R4_S_LSHR_B32        47, 2, R_IMM(12)
    R4_S_LSHL_B32        14, 47, R_IMM(5)
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         14, 47, 44
    R4_S_ADD_CO_U32      42, 42, 14
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_LSHR_B32        34, 2, R_IMM(9)
    R4_S_AND_B32         34, 34, R_IMM(7)
    R4_S_MOV_B32_LIT     38, 511
    R4_S_AND_B32         38, 2, 38
    R4_S_MUL_I32         39, 38, 13
    R4_S_ADD_CO_U32      45, 34, R_IMM(1)
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_BRANCH          .exp_loop

.mode_down:
    R4_S_LSHR_B32        47, 2, R_IMM(11)
    R4_S_LSHL_B32        14, 47, R_IMM(5)
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 14
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_LSHL_B32        14, 44, R_IMM(3)
    R4_S_MUL_I32         14, 47, 14
    R4_S_ADD_CO_U32      42, 42, 14
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_MOV_B32_LIT     38, 2047
    R4_S_AND_B32         38, 2, 38
    R4_S_MOV_B32         34, R_IMM(0)
    R4_S_MUL_I32         39, 38, 13
    R4_S_MOV_B32         45, 32
    R4_S_MOV_B32         46, R_IMM(1)

.exp_loop:
    R4_S_LSHL_B32        36, 34, R_IMM(2)
    R4_S_ADD_CO_U32      48, 10, 36
    R4_S_ADD_CO_CI_U32   49, 11, R_IMM(0)
    R4_S_LOAD_B32        35, 48, 0

    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_w_load
    R4_S_ADD_CO_U32      48, 28, 36
    R4_S_ADD_CO_CI_U32   49, 29, R_IMM(0)
    R4_S_LOAD_B32        37, 48, 0
.no_w_load:
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         14, 35, 33
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         8, 42
    R4_S_MOV_B32         9, 43
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .x_ready
    R4_S_MUL_I32         14, 34, 44
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
.x_ready:

    R4_S_MOV_B32         15, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(0)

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

    R4_S_AND_B32         24, 21, 50
    R4_S_AND_B32         25, 22, 50
    R4_S_AND_B32         26, 23, 51
    R4_S_LSHR_B32        14, 21, R_IMM(2)
    R4_S_AND_B32         14, 14, 52
    R4_S_OR_B32          26, 26, 14
    R4_S_LSHR_B32        27, 23, R_IMM(4)
    R4_S_AND_B32         27, 27, 51
    R4_S_LSHR_B32        14, 22, R_IMM(2)
    R4_S_AND_B32         14, 14, 52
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

    ; DP4A low 5-bit values
    R4_V_AND_B32_E32     13, 51, 6                  ; qs & 0x0F0F0F0F
    R4_V_LSHRREV_B32_E32 29, R_VSRC(27), 19         ; qh >> (2*g)
    R4_V_AND_B32_E32     29, 54, 29                 ; & 0x01010101
    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 29           ; << 4
    R4_V_OR_B32_E32      13, R_VSRC(13), 29         ; i8x4 in [0..31]
    R4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(13), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     15, R_VSRC(15), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(15), 13
    R4_V_MUL_F32_E32     16, R_VSRC(16), 9
    R4_V_FMAC_F32_E32    1, 53, 16

    ; DP4A high 5-bit values
    R4_V_LSHRREV_B32_E32 14, R_IMM(4), 6
    R4_V_AND_B32_E32     14, 51, 14
    R4_V_LSHRREV_B32_E32 29, R_VSRC(28), 19         ; qh >> (2*g + 1)
    R4_V_AND_B32_E32     29, 54, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 29
    R4_V_OR_B32_E32      14, R_VSRC(14), 29
    R4_V_DOT4_I32_I8     14, R_VSRC(12), R_VSRC(14), R_IMM(0)
    R4_V_CVT_F32_I32_E32 14, R_VSRC(14)
    R4_V_MUL_F32_E32     17, R_VSRC(17), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(17), 14
    R4_V_MUL_F32_E32     18, R_VSRC(18), 11
    R4_V_FMAC_F32_E32    1, 53, 18

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .sb_loop

    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_exps
    R4_V_FMAC_F32_E32    20, 37, 1

    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, 45
    R4_S_CBRANCH_SCC1    .exp_loop

    R4_V_MOV_B32_E32     1, R_VSRC(20)

.done_exps:
    R4_WAVE32_SUM_F32    1, 7

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM
