; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/qwen4/kernels/k_df_q8_wmma_i8.asm
; RDNA4 (gfx1201) Pure INT8-WMMA Q8_0 x Q8_1 GEMM (B = 1..16, Split-K, zero LDS)
;
; Uses native hardware v_wmma_i32_16x16x16_iu8 (neg_lo:[1,1,0]):
;   - BN = 64 (4 Wave32s/WG x 16 rows/wave) + arbitrary split_k.
;   - Q8_0 (34B/blk) loaded via 1x u16 + 1x b128/lane + 2x ds_bpermute (xor 16).
;   - Q8_1 (40B/blk) loaded directly from L1$ with m = min(lane & 15, n_tok - 1).
;   - Exact per-block fold: acc[t] = fma(float(C_32), f32(d_w * d_x[t]), acc[t]).
;
; Kernarg (80B):
;   +0x00: u64 y_f32            (f32[split_k, B, N], row stride y_stride)
;   +0x08: u64 w_q8_0           (Q8_0[N, K], row stride (K/32)*34 bytes)
;   +0x10: u64 x_q8_1           (Q8_1[B, K], row stride x_stride = (K/32)*40 bytes)
;   +0x18: u32 N                (multiple of 64)
;   +0x1C: u32 K                (multiple of 32)
;   +0x20: u32 n_tok            (B = 1..16)
;   +0x24: u32 y_stride         (bytes between token rows, e.g. N*4)
;   +0x28: u32 x_stride         (bytes between token Q8_1 rows, e.g. (K/32)*40)
;   +0x2C: u32 blk32_per_split  ((K/32) / split_k)
;   +0x30: u32 split_stride     (bytes between split_k slices in y_f32, 0 if split_k==1)
;   +0x34: u32 n_nb             (N / 64)
;
; Launch: block_x = 128, grid_x = (N / 64) * split_k * 128, lds_bytes = 0
; VGPRs: 64
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_MIN_U32_E32 3
    dd ((0x13 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

RDNA4_KERNEL_DESC 256, 80, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = split_id * n_nb + nb
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=w_q8_0, s[8:9]=x_q8_1, s10=N, s11=K
    R4_S_LOAD_B256       12, 0, 32                  ; s12=n_tok, s13=y_stride, s14=x_stride, s15=bps, s16=split_stride, s17=n_nb
    R4_S_WAIT_KMCNT      0

    ; Exact divmod: split_id = tgid / n_nb (s20), nb = tgid % n_nb (s21)
    R4_V_CVT_F32_U32_E32 2, 17
    R4_V_RCP_F32_E32     2, R_VSRC(2)
    R4_V_CVT_F32_U32_E32 3, 2
    R4_V_MUL_F32_E32     2, R_VSRC(3), 2
    R4_V_CVT_I32_F32_E32 2, R_VSRC(2)
    R4_V_READFIRSTLANE_B32 20, 2
    R4_S_MUL_I32         22, 20, 17
    R4_S_CMP_GE_U32      2, 22
    R4_S_CBRANCH_SCC1    .div_ok1
    R4_S_SUB_CO_U32      20, 20, R_IMM(1)
    R4_S_SUB_CO_U32      22, 22, 17
.div_ok1:
    R4_S_SUB_CO_U32      21, 2, 22
.div_inc:
    R4_S_CMP_GE_U32      21, 17
    R4_S_CBRANCH_SCC0    .div_done
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_SUB_CO_U32      21, 21, 17
    R4_S_BRANCH          .div_inc
.div_done:

    R4_S_MUL_I32         22, 20, 15                 ; blk_start = split_id * bps

    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 23, 2                    ; wave (0..3)

    R4_S_LSHL_B32        24, 21, R_IMM(6)
    R4_S_LSHL_B32        25, 23, R_IMM(4)
    R4_S_ADD_CO_U32      24, 24, 25                 ; n_wave = nb * 64 + wave * 16

    R4_S_LSHR_B32        25, 11, R_IMM(5)
    R4_S_MUL_I32         25, 25, R_IMM(34)          ; w_row_stride = (K / 32) * 34

    R4_S_MUL_I32         26, 24, 25
    R4_S_MUL_HI_U32      27, 24, 25
    R4_S_MUL_I32         28, 22, R_IMM(34)
    R4_S_ADD_CO_U32      26, 26, 28
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  26
    R4_S_ADD_CO_CI_U32   7,  7,  27

    R4_S_MUL_I32         26, 22, R_IMM(40)
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_V_AND_B32_E32     2, R_IMM(15), 1            ; row (0..15)
    R4_V_LSHRREV_B32_E32 3, R_IMM(4),  1            ; k_half (0 or 1)

    R4_V_MUL_LO_U32      4, R_VSRC(2), 25
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  5, R_IMM(2), 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 5

    R4_S_SUB_CO_U32      26, 12, R_IMM(1)
    R4_V_MIN_U32_E32     24, 26, 2
    R4_V_MUL_LO_U32      6, R_VSRC(24), 14
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 3
    R4_V_ADD_NC_U32_E32  7, R_IMM(8), 7
    R4_V_ADD_NC_U32_E32  7, R_VSRC(6), 7

    R4_V_XOR_B32_E32     25, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 25
    R4_V_LSHLREV_B32_E32 26, R_IMM(5), 3

%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    R4_GLOBAL_LOAD_U16   27, 4, 6, 0
    R4_GLOBAL_LOAD_B128  28, 5, 6, 0
    R4_GLOBAL_LOAD_B32   32, 6, 8, 0
    R4_GLOBAL_LOAD_B64   34, 7, 8, 0
    R4_GLOBAL_LOAD_B64   36, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, R_IMM(34)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, R_IMM(40)
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MOV_B32         28, R_IMM(0)

.blk_loop:
    R4_S_WAIT_LOADCNT    0

    R4_DS_BPERMUTE_B32   38, 25, 30
    R4_DS_BPERMUTE_B32   39, 25, 31
    R4_DS_BPERMUTE_B32   40, 25, 28
    R4_DS_BPERMUTE_B32   41, 25, 29
    R4_V_CVT_F32_F16_E32 51, R_VSRC(27)
    R4_V_MOV_B32_E32     50, R_VSRC(32)
    R4_V_MOV_B32_E32     52, R_VSRC(34)
    R4_V_MOV_B32_E32     53, R_VSRC(35)
    R4_V_MOV_B32_E32     54, R_VSRC(36)
    R4_V_MOV_B32_E32     55, R_VSRC(37)
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_NE_U32_E32  R_IMM(0), 3
    R4_V_CNDMASK_B32_E32 42, R_VSRC(28), 38
    R4_V_CNDMASK_B32_E32 43, R_VSRC(29), 39
    R4_V_CNDMASK_B32_E32 44, R_VSRC(40), 30
    R4_V_CNDMASK_B32_E32 45, R_VSRC(41), 31

    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 15
    R4_S_CBRANCH_SCC0    .no_next_pf
    R4_GLOBAL_LOAD_U16   27, 4, 6, 0
    R4_GLOBAL_LOAD_B128  28, 5, 6, 0
    R4_GLOBAL_LOAD_B32   32, 6, 8, 0
    R4_GLOBAL_LOAD_B64   34, 7, 8, 0
    R4_GLOBAL_LOAD_B64   36, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, R_IMM(34)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, R_IMM(40)
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
.no_next_pf:

    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(52), R_VSRC(42), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 16, R_VSRC(54), R_VSRC(44), R_VSRC(16)

    R4_V_MOV_B32_E32     46, R_VSRC(26)
%assign _t 0
%rep 8
%if _t > 0
    R4_V_ADD_NC_U32_E32  46, R_IMM(4), 46
%endif
    R4_DS_BPERMUTE_B32   (38 + _t), 46, 50
%assign _t (_t + 1)
%endrep
    R4_S_WAIT_DSCNT      0

%assign _t 0
%rep 8
    R4_V_CVT_F32_I32_E32 (16 + _t), R_VSRC(16 + _t)
    R4_V_MUL_F32_E32     47, R_VSRC(38 + _t), 51
    R4_V_FMA_F32         (8 + _t), R_VSRC(16 + _t), R_VSRC(47), R_VSRC(8 + _t)
%assign _t (_t + 1)
%endrep

    R4_S_CMP_LT_U32      28, 15
    R4_S_CBRANCH_SCC1    .blk_loop

    R4_S_MUL_I32         26, 20, 16
    R4_S_LSHL_B32        27, 24, R_IMM(2)
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      4,  4,  26
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 28, R_IMM(2), 2
    R4_V_LSHLREV_B32_E32 29, R_IMM(3), 3
    R4_V_MUL_LO_U32      30, R_VSRC(29), 13
    R4_V_ADD_NC_U32_E32  30, R_VSRC(30), 28

    R4_S_MOV_B32         29, S_EXEC_LO
%assign _t 0
%rep 8
    R4_V_CMP_GT_U32_E32  12, 29
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .q8_skip_%[_t]
    R4_GLOBAL_STORE_B32  30, (8 + _t), 4, 0
.q8_skip_%[_t]:
    R4_S_MOV_B32         S_EXEC_LO, 29
%if _t < 7
    R4_V_ADD_NC_U32_E32  29, R_IMM(1), 29
    R4_V_ADD_NC_U32_E32  30, 13, 30
%endif
%assign _t (_t + 1)
%endrep

    R4_S_ENDPGM
