; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/qwen4/kernels/k_q4_0_wmma_b16_i8.asm
; Pure-NASM RDNA4 (gfx1201) Wave32 B=1..16 Q4_0 x Q8_1 Dense GEMM via INT8 WMMA
;
; Computes Y[n_tok, M] = X_q8_1[n_tok, K] @ W_q4_0[M, K]^T using hardware
; v_wmma_i32_16x16x16_iu8 (neg_lo:[1,1,0], signed i8 x signed i8 -> i32).
; Generalized from k_gemv_q4_0_b16_wmma.asm with n_tok (+0x28) clamping &
; store predication for B = 1..16 (MTP=3 B=4, DFlash-2 B=8, CB B=4..16).
;
; Kernarg (48B, ABI-compatible with run_gemv_q4_0_b4 / run_gemv_q4_0_b8):
;   +0x00: u64 y_base       (float[n_tok, M], row stride = y_stride bytes)
;   +0x08: u64 W_q4_0       (Q4_0 [M, K], row stride = (K/32)*18 bytes)
;   +0x10: u64 x_q8_1_base  (Q8_1 [n_tok, K], row stride = x_stride bytes)
;   +0x18: u32 M            (output rows, M % 64 == 0)
;   +0x1C: u32 K            (inner dim, K % 128 == 0)
;   +0x20: u32 y_stride     (bytes between Y tokens, e.g. M * 4)
;   +0x24: u32 x_stride     (bytes between X tokens, e.g. (K / 32) * 40)
;   +0x28: u32 n_tok        (1..16)
;
; Launch: block_x = 128, grid_x = (M / 64) * 128, lds_bytes = 2560, VGPRs = 60
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MIN_U32_E32 3
    dd ((0x13 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro WMMA_Q4_STEP 4
    R4_DS_LOAD_B64       40, 2, ((%1) * 256)
    R4_DS_LOAD_B64       42, 2, (1024 + (%1) * 256)
    R4_S_WAIT_LOADCNT    %4

    R4_V_AND_B32_E32     44, 26, (%3)
    R4_V_AND_B32_E32     45, 26, ((%3) + 1)
    R4_V_LSHRREV_B32_E32 46, R_IMM(4), (%3)
    R4_V_LSHRREV_B32_E32 47, R_IMM(4), ((%3) + 1)
    R4_V_AND_B32_E32     46, 26, 46
    R4_V_AND_B32_E32     47, 26, 47
    R4_V_CVT_F32_F16_E32 52, R_VSRC(%2)

    R4_S_WAIT_DSCNT      0

    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(40), R_VSRC(44), R_IMM(0)
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 0)
    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(42), R_VSRC(46), R_VSRC(32)
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 16)

    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(32)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    53, 27, 49
    R4_V_FMAC_F32_E32    8,  R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(33)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    53, 27, 51
    R4_V_FMAC_F32_E32    9,  R_VSRC(52), 53

    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 32)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(34)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    53, 27, 57
    R4_V_FMAC_F32_E32    10, R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(35)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    53, 27, 59
    R4_V_FMAC_F32_E32    11, R_VSRC(52), 53

    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 48)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(36)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    53, 27, 49
    R4_V_FMAC_F32_E32    12, R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(37)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    53, 27, 51
    R4_V_FMAC_F32_E32    13, R_VSRC(52), 53

    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_I32_E32 53, R_VSRC(38)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    53, 27, 57
    R4_V_FMAC_F32_E32    14, R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(39)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    53, 27, 59
    R4_V_FMAC_F32_E32    15, R_VSRC(52), 53
%endmacro

RDNA4_KERNEL_DESC 256, 48, 2560, 60, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=y_stride, s13=x_stride, s14=n_tok (1..16)
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         21, 14                     ; s21 = n_tok (save)
    R4_S_SUB_CO_U32      22, 21, R_IMM(1)           ; s22 = n_tok - 1

    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 14, 55                   ; s14 = wave_id (0..3)
    R4_S_LSHL_B32        15, 2, R_IMM(6)
    R4_S_LSHL_B32        28, 14, R_IMM(4)
    R4_S_ADD_CO_U32      15, 15, 28                 ; row_base = tgid_x*64 + wave_id*16

    R4_S_LSHR_B32        16, 11, R_IMM(5)
    R4_S_MUL_I32         16, 16, R_IMM(18)          ; w_row_stride
    R4_S_LSHR_B32        17, 11, R_IMM(7)           ; k_iters = K / 128

    R4_S_MUL_I32         28, 15, 16
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         18, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 72
    R4_S_MOV_B32_LIT     20, 160
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0xC1000000             ; -8.0f

    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 55
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 54

    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 17
    R4_V_MOV_B32_LIT     54, 2048
    R4_V_ADD_NC_U32_E32  3, R_VSRC(54), 3

    R4_V_MUL_LO_U32      4, R_VSRC(55), 16
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  54, R_IMM(2), 54
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54

    ; Cooperative X q_x load addressing (clamped tok_q = min(tid >> 3, n_tok - 1))
    R4_V_LSHRREV_B32_E32 54, R_IMM(3), 0            ; tok_q (0..15)
    R4_V_MIN_U32_E32     19, 22, 54                 ; tok_q_clamped
    R4_V_LSHRREV_B32_E32 55, R_IMM(1), 0
    R4_V_AND_B32_E32     55, R_IMM(3), 55           ; kb_q
    R4_V_AND_B32_E32     18, R_IMM(1), 0            ; half_q

    R4_V_MUL_LO_U32      6, R_VSRC(19), 13
    R4_V_MUL_LO_U32      19, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 18
    R4_V_ADD_NC_U32_E32  19, R_IMM(8), 19
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 19

    R4_V_LSHLREV_B32_E32 1, R_IMM(10), 18
    R4_V_LSHLREV_B32_E32 19, R_IMM(8), 55
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 54
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19

    ; Cooperative X (d_x, s_x) load addressing (clamped tok_d = min(tid >> 2, n_tok - 1))
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 0
    R4_V_MIN_U32_E32     19, 22, 54
    R4_V_AND_B32_E32     55, R_IMM(3), 0
    R4_V_MUL_LO_U32      7, R_VSRC(19), 13
    R4_V_MUL_LO_U32      19, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 19
    R4_V_LSHLREV_B32_E32 16, R_IMM(7), 55
    R4_V_LSHLREV_B32_E32 19, R_IMM(3), 54
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 19
    R4_V_MOV_B32_LIT     19, 2048
    R4_V_ADD_NC_U32_E32  16, R_VSRC(19), 16

%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

.k_loop:
    R4_GLOBAL_LOAD_B128  48, 6, 8, 0
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_dxsx_ld
    R4_GLOBAL_LOAD_B64   52, 7, 8, 0
.no_dxsx_ld:

    R4_GLOBAL_LOAD_U16   20, 4, 6, 0
    R4_GLOBAL_LOAD_B64   24, 5, 6, 0
    R4_GLOBAL_LOAD_U16   21, 4, 6, 18
    R4_GLOBAL_LOAD_B64   26, 5, 6, 18
    R4_GLOBAL_LOAD_U16   22, 4, 6, 36
    R4_GLOBAL_LOAD_B64   28, 5, 6, 36
    R4_GLOBAL_LOAD_U16   23, 4, 6, 54
    R4_GLOBAL_LOAD_B64   30, 5, 6, 54

    R4_S_WAIT_LOADCNT    8
    R4_DS_STORE_B128     1, 48, 0
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_dxsx_st
    R4_DS_STORE_B64      16, 52, 0
.no_dxsx_st:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    WMMA_Q4_STEP         0, 20, 24, 6
    WMMA_Q4_STEP         1, 21, 26, 4
    WMMA_Q4_STEP         2, 22, 28, 2
    WMMA_Q4_STEP         3, 23, 30, 0

    R4_S_BARRIER

    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .k_loop

    ; Predicated store for m < n_tok (s21)
    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54
    R4_V_LSHLREV_B32_E32 17, R_IMM(3), 17           ; m = k_half * 8

    R4_S_LSHL_B32        28, 15, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_MUL_LO_U32      7, R_VSRC(17), 12
    R4_V_LSHLREV_B32_E32 55, R_IMM(2), 55
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 55

    R4_S_MOV_B32         29, S_EXEC_LO
%assign _r 0
%rep 8
    R4_V_CMP_GT_U32_E32  21, 17
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .q4_skip_%[_r]
    R4_GLOBAL_STORE_B32  7, (8 + _r), 4, 0
.q4_skip_%[_r]:
    R4_S_MOV_B32         S_EXEC_LO, 29
%if _r < 7
    R4_V_ADD_NC_U32_E32  17, R_IMM(1), 17
    R4_V_ADD_NC_U32_E32  7, 12, 7
%endif
%assign _r (_r + 1)
%endrep

    R4_S_ENDPGM
