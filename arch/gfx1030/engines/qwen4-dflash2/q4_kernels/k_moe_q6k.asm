; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_q6k.asm - RDNA4 (gfx1201) DP4A Batched 8-Expert Q6_K GEMV
; Uses hardware V_DOT4_I32_I8 (Q6_K x Q8_1) with branchless SWAR 6-bit->i8x4!
; GGML Q6_K super-block (256 elems, 210 bytes):
;   +0: ql[128], +128: qh[64], +192: scales[16] (i8), +208: d (fp16)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 56, 0, 32, 0, 0x80
times (256 - 64) db 0

; Process half n (0 or 1, 128 elems = 4 quadrants * 32 elems) in 1 pass of 32 lanes!
; q = lane >> 3 (0..3), l = lane & 7 (0..7)
;   v21 = (q&1)*32 + l*4        (ql offset within half)
;   v22 = l*4                   (qh offset within half)
;   v23 = q*2 + (l >> 2)        (scale offset within half's 8 scales)
;   v24 = (q >> 1) * 4          (ql nibble shift: 0 or 4)
;   v25 = q * 2                 (qh 2-bit shift: 0, 2, 4, 6)
;   v26 = q * 40                (dx offset in Q8_1 half)
;   v27 = q * 40 + 8 + l * 4    (qx offset in Q8_1 half)
%macro Q6K_DP4A_HALF 1
    %assign _n (%1)
    %assign _ql_off (_n * 64)
    %assign _qh_off (128 + _n * 32)
    %assign _sc_off (192 + _n * 8)
    %assign _x_off  (_n * 160)

    %if _n == 0
        R4_GLOBAL_LOAD_U16 4, 2, 6, 208             ; overlap d load with Half 0!
    %endif
    R4_GLOBAL_LOAD_B32   5, 21, 6, _ql_off          ; ql4
    R4_GLOBAL_LOAD_B32   6, 22, 6, _qh_off          ; qh4
    R4_GLOBAL_LOAD_I8    7, 23, 6, _sc_off          ; sc (i8)
    R4_GLOBAL_LOAD_B32   8, 26, 8, _x_off           ; dx (f32)
    R4_GLOBAL_LOAD_B32   9, 27, 8, _x_off           ; qx (i8x4)
    R4_S_WAIT_LOADCNT    0
    %if _n == 0
        R4_V_CVT_F32_F16_E32 4, R_VSRC(4)           ; v4 = float(d)
    %endif

    ; Assemble 4 x u6 in [0..63]: q6 = ((ql4 >> ql_sh) & 0x0F0F0F0F) | (((qh4 >> qh_sh) & 0x03030303) << 4)
    R4_V_LSHRREV_B32_E32 10, R_VSRC(24), 5
    R4_V_AND_B32_E32     10, 50, 10                 ; s50 = 0x0F0F0F0F
    R4_V_LSHRREV_B32_E32 11, R_VSRC(25), 6
    R4_V_AND_B32_E32     11, 51, 11                 ; s51 = 0x03030303
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 11
    R4_V_OR_B32_E32      10, R_VSRC(10), 11         ; v10 = u8x4 in [0..63]

    ; Branchless SWAR subtract 32 per byte: x in [0..63] -> signed i8 in [-32..31]
    ;   inv5 = (x ^ 0x20202020) & 0x20202020  (0x20 where x<32, 0x00 where x>=32)
    ;   sign_ext = inv5 | (inv5 << 1) | (inv5 << 2)  (0xE0 or 0x00)
    ;   q6_i8x4 = (x & 0x1F1F1F1F) | sign_ext
    R4_V_XOR_B32_E32     11, 52, 10                 ; s52 = 0x20202020
    R4_V_AND_B32_E32     11, 52, 11                 ; inv5
    R4_V_LSHLREV_B32_E32 12, R_IMM(1), 11
    R4_V_OR_B32_E32      12, R_VSRC(11), 12
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 11
    R4_V_OR_B32_E32      11, R_VSRC(12), 11         ; sign_ext (0xE0 or 0x00)
    R4_V_AND_B32_E32     10, 53, 10                 ; s53 = 0x1F1F1F1F
    R4_V_OR_B32_E32      10, R_VSRC(10), 11         ; v10 = q6_i8x4

    ; DP4A 4 signed int8 MACs!
    R4_V_DOT4_I32_I8     10, R_VSRC(10), R_VSRC(9), R_IMM(0)
    R4_V_CVT_F32_I32_E32 10, R_VSRC(10)
    R4_V_CVT_F32_I32_E32 7, R_VSRC(7)               ; float(sc)
    R4_V_MUL_F32_E32     7, R_VSRC(4), 7            ; d * sc
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8            ; d * sc * dx
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 10
%endmacro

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
    R4_S_MOV_B32_LIT     16, 210
    R4_S_MOV_B32_LIT     17, 320
    R4_S_MUL_I32         13, 12, 16
    R4_S_MUL_I32         44, 12, 17

    R4_S_MOV_B32_LIT     50, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     51, 0x03030303
    R4_S_MOV_B32_LIT     52, 0x20202020
    R4_S_MOV_B32_LIT     53, 0x1F1F1F1F

    ; Per-lane offsets
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_LSHRREV_B32_E32 14, R_IMM(3), 0            ; q = lane >> 3 (0..3)
    R4_V_AND_B32_E32     15, R_IMM(7), 0            ; l = lane & 7 (0..7)
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 15           ; v22 = l * 4
    R4_V_AND_B32_E32     21, R_IMM(1), 14           ; q & 1
    R4_V_LSHLREV_B32_E32 21, R_IMM(5), 21           ; (q & 1) * 32
    R4_V_ADD_NC_U32_E32  21, R_VSRC(21), 22         ; v21 = (q&1)*32 + l*4
    R4_V_LSHLREV_B32_E32 23, R_IMM(1), 14           ; q * 2
    R4_V_LSHRREV_B32_E32 16, R_IMM(2), 15           ; l >> 2 (0 or 1)
    R4_V_ADD_NC_U32_E32  23, R_VSRC(23), 16         ; v23 = q*2 + (l >> 2)
    R4_V_LSHRREV_B32_E32 24, R_IMM(1), 14           ; q >> 1
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 24           ; v24 = (q >> 1) * 4
    R4_V_LSHLREV_B32_E32 25, R_IMM(1), 14           ; v25 = q * 2
    R4_V_MUL_LO_U32      26, R_VSRC(14), R_IMM(40)  ; v26 = q * 40
    R4_V_ADD_NC_U32_E32  27, R_IMM(8), 22           ; l * 4 + 8
    R4_V_ADD_NC_U32_E32  27, R_VSRC(26), 27         ; v27 = q * 40 + 8 + l * 4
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
    Q6K_DP4A_HALF 0
    Q6K_DP4A_HALF 1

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
