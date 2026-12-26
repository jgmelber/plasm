; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_q8_b6.asm - RDNA4 (gfx1201) B128 4/5/6-Token DP4A Q8_0xQ8_1
; Reads Q8_0 weights ONCE for all n_tok (4..6) tokens! 3+3 overlapped x-loads
; keep VGPRs = 40 (strictly <= 48 VGPR occupancy cliff!).
;
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (K==256 or K%512==0)
;   +0x20: u32 y_stride, +0x24: u32 x_stride, +0x28: u32 n_tok (4, 5, or 6)
; Launch: block_x = 32, grid_x = M * 32
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 40, 0, 0x80
times (256 - 64) db 0

%macro Q8_B128_TOK 3                ; acc_v, dx_v, qx_base_v
    R4_V_DOT4_I32_I8     36, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     36, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(36)
    R4_V_DOT4_I32_I8     36, R_VSRC(18), R_VSRC(%3 + 2), R_VSRC(36)
    R4_V_DOT4_I32_I8     36, R_VSRC(19), R_VSRC(%3 + 3), R_VSRC(36)
    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_MUL_F32_E32     37, R_VSRC(14), %2
    R4_V_FMAC_F32_E32    %1, R_VSRC(37), 36
%endmacro

%macro Q8_B64_TOK 3                 ; acc_v, dx_v, qx_base_v
    R4_V_DOT4_I32_I8     36, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     36, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(36)
    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_MUL_F32_E32     37, R_VSRC(14), %2
    R4_V_FMAC_F32_E32    %1, R_VSRC(37), 36
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B128       24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 11, R_IMM(5)           ; n_blocks = K / 32
    R4_S_MUL_I32         13, 12, R_IMM(34)          ; s13 = row_bytes
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 6 x_q8_1 pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31]
    R4_S_ADD_CO_U32      18, 8, 25
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 25
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 25
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      28, 22, 25
    R4_S_ADD_CO_CI_U32   29, 23, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 25
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)

    ; Zero 6 token accumulators (v1..v6)
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)

    R4_S_MOV_B32_LIT     14, 512
    R4_S_CMP_LT_U32      11, 14
    R4_S_CBRANCH_SCC1    .k256_path

    ; === Fast B128 Path (512 elems/iter = 16 Q8_0 blocks/iter!) ===
    R4_S_LSHR_B32        12, 11, R_IMM(9)           ; n_iters = K / 512
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 544                    ; 16 * 34 bytes per iter for W_q8_0
    R4_S_MOV_B32_LIT     17, 640                    ; 16 * 40 bytes per iter for x_q8_1

    R4_V_LSHRREV_B32_E32 36, R_IMM(1), 0
    R4_V_MUL_LO_U32      10, R_VSRC(36), R_IMM(40)  ; dx_off
    R4_V_MUL_LO_U32      12, R_VSRC(36), R_IMM(34)  ; dw_off
    R4_V_AND_B32_E32     36, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 36, R_IMM(4), 36           ; sub_lane * 16
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 36
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11         ; qx b128 offset
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 36
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13         ; qw b128 offset

.blk_loop:
    R4_GLOBAL_LOAD_U16   14, 12, 6, 0               ; v14 = dw
    R4_GLOBAL_LOAD_B128  16, 13, 6, 0               ; v[16:19] = qw (16 x i8!)
    R4_GLOBAL_LOAD_B32   7, 10, 8, 0                ; dx0
    R4_GLOBAL_LOAD_B128  20, 11, 8, 0               ; qx0
    R4_GLOBAL_LOAD_B32   8, 10, 18, 0               ; dx1
    R4_GLOBAL_LOAD_B128  24, 11, 18, 0              ; qx1
    R4_GLOBAL_LOAD_B32   9, 10, 20, 0               ; dx2
    R4_GLOBAL_LOAD_B128  28, 11, 20, 0              ; qx2
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)

    Q8_B128_TOK          1, 7, 20
    R4_GLOBAL_LOAD_B32   7, 10, 22, 0               ; dx3
    R4_GLOBAL_LOAD_B128  20, 11, 22, 0              ; qx3

    Q8_B128_TOK          2, 8, 24
    R4_S_CMP_GE_U32      26, R_IMM(5)
    R4_S_CBRANCH_SCC0    .skip_ld4
    R4_GLOBAL_LOAD_B32   8, 10, 28, 0               ; dx4
    R4_GLOBAL_LOAD_B128  24, 11, 28, 0              ; qx4
.skip_ld4:

    Q8_B128_TOK          3, 9, 28
    R4_S_CMP_GE_U32      26, R_IMM(6)
    R4_S_CBRANCH_SCC0    .skip_ld5
    R4_GLOBAL_LOAD_B32   9, 10, 30, 0               ; dx5
    R4_GLOBAL_LOAD_B128  28, 11, 30, 0              ; qx5
.skip_ld5:

    R4_S_WAIT_LOADCNT    0

    Q8_B128_TOK          4, 7, 20
    R4_S_CMP_GE_U32      26, R_IMM(5)
    R4_S_CBRANCH_SCC0    .skip_c45
    Q8_B128_TOK          5, 8, 24
    R4_S_CMP_GE_U32      26, R_IMM(6)
    R4_S_CBRANCH_SCC0    .skip_c45
    Q8_B128_TOK          6, 9, 28
.skip_c45:

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 17
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 17
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 17
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 17
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 17
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .blk_loop
    R4_S_BRANCH          .reduce

.k256_path:
    ; Single-iteration B64 path for K == 256 (hc_up: 8 blocks = 32 lanes * 8 elems)
    R4_V_LSHRREV_B32_E32 36, R_IMM(2), 0
    R4_V_MUL_LO_U32      10, R_VSRC(36), R_IMM(40)
    R4_V_MUL_LO_U32      12, R_VSRC(36), R_IMM(34)
    R4_V_AND_B32_E32     36, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 36, R_IMM(3), 36
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 36
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 36
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13

    R4_GLOBAL_LOAD_U16   14, 12, 6, 0
    R4_GLOBAL_LOAD_B64   16, 13, 6, 0
    R4_GLOBAL_LOAD_B32   7, 10, 8, 0
    R4_GLOBAL_LOAD_B64   20, 11, 8, 0
    R4_GLOBAL_LOAD_B32   8, 10, 18, 0
    R4_GLOBAL_LOAD_B64   24, 11, 18, 0
    R4_GLOBAL_LOAD_B32   9, 10, 20, 0
    R4_GLOBAL_LOAD_B64   28, 11, 20, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)

    Q8_B64_TOK           1, 7, 20
    R4_GLOBAL_LOAD_B32   7, 10, 22, 0
    R4_GLOBAL_LOAD_B64   20, 11, 22, 0

    Q8_B64_TOK           2, 8, 24
    R4_S_CMP_GE_U32      26, R_IMM(5)
    R4_S_CBRANCH_SCC0    .k256_skip4
    R4_GLOBAL_LOAD_B32   8, 10, 28, 0
    R4_GLOBAL_LOAD_B64   24, 11, 28, 0
.k256_skip4:

    Q8_B64_TOK           3, 9, 28
    R4_S_CMP_GE_U32      26, R_IMM(6)
    R4_S_CBRANCH_SCC0    .k256_skip5
    R4_GLOBAL_LOAD_B32   9, 10, 30, 0
    R4_GLOBAL_LOAD_B64   28, 11, 30, 0
.k256_skip5:

    R4_S_WAIT_LOADCNT    0

    Q8_B64_TOK           4, 7, 20
    R4_S_CMP_GE_U32      26, R_IMM(5)
    R4_S_CBRANCH_SCC0    .reduce
    Q8_B64_TOK           5, 8, 24
    R4_S_CMP_GE_U32      26, R_IMM(6)
    R4_S_CBRANCH_SCC0    .reduce
    Q8_B64_TOK           6, 9, 28

.reduce:
%assign _v 1
%rep 6
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     10, R_IMM(64)
    R4_DS_BPERMUTE_B32   11, 10, 1
    R4_DS_BPERMUTE_B32   12, 10, 2
    R4_DS_BPERMUTE_B32   13, 10, 3
    R4_DS_BPERMUTE_B32   14, 10, 4
    R4_DS_BPERMUTE_B32   15, 10, 5
    R4_DS_BPERMUTE_B32   16, 10, 6
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 12
    R4_V_ADD_F32_E32     3, R_VSRC(3), 13
    R4_V_ADD_F32_E32     4, R_VSRC(4), 14
    R4_V_ADD_F32_E32     5, R_VSRC(5), 15
    R4_V_ADD_F32_E32     6, R_VSRC(6), 16

    ; Lane 0 stores y[0..n_tok-1, row]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 1, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 2, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 3, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 4, 4, 0
    R4_S_CMP_GE_U32      26, R_IMM(5)
    R4_S_CBRANCH_SCC0    .done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 5, 4, 0
    R4_S_CMP_GE_U32      26, R_IMM(6)
    R4_S_CBRANCH_SCC0    .done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 6, 4, 0
.done:
    R4_S_ENDPGM
