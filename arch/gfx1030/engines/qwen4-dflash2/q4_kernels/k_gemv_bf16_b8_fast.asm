; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_bf16_b8_fast.asm - RDNA4 (gfx1201) 4-Wave b128 B=8 BF16
;
; block_x = 128 (4 Wave32s): 128 lanes x 8 BF16 weights (global_load_b128) = 1024 elems/iter!
;   - ONLY 2 iters for K=2048 (vs 16 iters in k_gemv_bf16_b8 -> 8x fewer iters!)
;   - 4x higher occupancy for ffn_gate_inp (M=256 -> 1024 waves = 16 waves/CU, 40x/step!)
;   - Also accelerates Layer 1 ple_key (M=8192) & ple_val (M=2048)!
;   - Double-buffered 2-token streaming over single-read W_bf16, 40 VGPRs (<= 48 max occ!)
;   - 128 bytes LDS (1 barrier + Wave 0 2-step DPP across 4 waves)
;
; Kernarg (48B, identical to k_gemv_bf16_b8.asm):
;   +0x00: u64 y_base, +0x08: u64 W_bf16, +0x10: u64 x_base
;   +0x18: u32 M, +0x1C: u32 K (K%1024==0), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 128, grid_x = M * 128, lds_bytes = 128
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 128, 40, 0, 0x80
times (256 - 64) db 0

; 8-elem BF16 x F32 dot: w0..w3 in v16..v19, w4..w7 in v36..v39
%macro BF16_FMAC8 3                 ; acc_v, xlo_base_v, xhi_base_v
    R4_V_FMAC_F32_E32    %1, R_VSRC(16), (%2 + 0)
    R4_V_FMAC_F32_E32    %1, R_VSRC(17), (%2 + 1)
    R4_V_FMAC_F32_E32    %1, R_VSRC(18), (%2 + 2)
    R4_V_FMAC_F32_E32    %1, R_VSRC(19), (%2 + 3)
    R4_V_FMAC_F32_E32    %1, R_VSRC(36), (%3 + 0)
    R4_V_FMAC_F32_E32    %1, R_VSRC(37), (%3 + 1)
    R4_V_FMAC_F32_E32    %1, R_VSRC(38), (%3 + 2)
    R4_V_FMAC_F32_E32    %1, R_VSRC(39), (%3 + 3)
%endmacro

%macro DPP_RED4 4
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x00B1
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x004E
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0164
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0168
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0168
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0168
%endmacro

%macro DPP_RED4_4LANE 4
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x00B1
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x004E
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x004E
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride, s25=x_stride
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 11, R_IMM(10)          ; n_iters = K / 1024 (2 for K=2048)
    R4_S_LSHL_B32        13, 11, R_IMM(1)           ; row_bytes = K * 2
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 8 x pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31], s[32:33], s[34:35]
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
    R4_S_ADD_CO_U32      32, 30, 25
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 25
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 2048                   ; 1024 * 2 bytes for W_bf16
    R4_S_MOV_B32_LIT     17, 4096                   ; 1024 * 4 bytes for x_f32
    R4_S_MOV_B32_LIT     26, 0xFFFF0000

    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 0            ; v10 = tid * 16 (W b128)
    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 0            ; v11 = tid * 32 (x 2*b128)

    ; Zero 8 accumulators: v[1, 2, 4, 5, 6, 7, 8, 9]
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)

.lp:
    R4_GLOBAL_LOAD_B128  12, 10, 6, 0               ; 8 BF16 weights ONCE!
    R4_GLOBAL_LOAD_B128  20, 11, 8, 0               ; tok 0 lo
    R4_GLOBAL_LOAD_B128  24, 11, 8, 16              ; tok 0 hi
    R4_GLOBAL_LOAD_B128  28, 11, 18, 0              ; tok 1 lo
    R4_GLOBAL_LOAD_B128  32, 11, 18, 16             ; tok 1 hi
    R4_S_WAIT_LOADCNT    0

    ; Unpack 8 BF16 -> v16..v19 (w0..w3) and v36..v39 (w4..w7)
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 12
    R4_V_AND_B32_E32     17, 26, 12
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 13
    R4_V_AND_B32_E32     19, 26, 13
    R4_V_LSHLREV_B32_E32 36, R_IMM(16), 14
    R4_V_AND_B32_E32     37, 26, 14
    R4_V_LSHLREV_B32_E32 38, R_IMM(16), 15
    R4_V_AND_B32_E32     39, 26, 15

    BF16_FMAC8           1, 20, 24
    R4_GLOBAL_LOAD_B128  20, 11, 20, 0              ; tok 2
    R4_GLOBAL_LOAD_B128  24, 11, 20, 16

    BF16_FMAC8           2, 28, 32
    R4_GLOBAL_LOAD_B128  28, 11, 22, 0              ; tok 3
    R4_GLOBAL_LOAD_B128  32, 11, 22, 16
    R4_S_WAIT_LOADCNT    0

    BF16_FMAC8           4, 20, 24
    R4_GLOBAL_LOAD_B128  20, 11, 28, 0              ; tok 4
    R4_GLOBAL_LOAD_B128  24, 11, 28, 16

    BF16_FMAC8           5, 28, 32
    R4_GLOBAL_LOAD_B128  28, 11, 30, 0              ; tok 5
    R4_GLOBAL_LOAD_B128  32, 11, 30, 16
    R4_S_WAIT_LOADCNT    0

    BF16_FMAC8           6, 20, 24
    R4_GLOBAL_LOAD_B128  20, 11, 32, 0              ; tok 6
    R4_GLOBAL_LOAD_B128  24, 11, 32, 16

    BF16_FMAC8           7, 28, 32
    R4_GLOBAL_LOAD_B128  28, 11, 34, 0              ; tok 7
    R4_GLOBAL_LOAD_B128  32, 11, 34, 16
    R4_S_WAIT_LOADCNT    0

    BF16_FMAC8           8, 20, 24
    BF16_FMAC8           9, 28, 32

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC0    .reduce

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
    R4_S_ADD_CO_U32      32, 32, 17
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 17
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_BRANCH          .lp

.reduce:
    DPP_RED4             1, 2, 4, 5
    DPP_RED4             6, 7, 8, 9
    R4_V_MOV_B32_E32     10, R_IMM(64)
    R4_DS_BPERMUTE_B32   11, 10, 1
    R4_DS_BPERMUTE_B32   12, 10, 2
    R4_DS_BPERMUTE_B32   13, 10, 4
    R4_DS_BPERMUTE_B32   14, 10, 5
    R4_DS_BPERMUTE_B32   15, 10, 6
    R4_DS_BPERMUTE_B32   16, 10, 7
    R4_DS_BPERMUTE_B32   17, 10, 8
    R4_DS_BPERMUTE_B32   18, 10, 9
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 12
    R4_V_ADD_F32_E32     4, R_VSRC(4), 13
    R4_V_ADD_F32_E32     5, R_VSRC(5), 14
    R4_V_ADD_F32_E32     6, R_VSRC(6), 15
    R4_V_ADD_F32_E32     7, R_VSRC(7), 16
    R4_V_ADD_F32_E32     8, R_VSRC(8), 17
    R4_V_ADD_F32_E32     9, R_VSRC(9), 18

    ; Lane 0 of each of 4 waves writes 8 sums to LDS[tok*16 + wave*4]
    R4_V_AND_B32_E32     11, R_IMM(31), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_LSHRREV_B32_E32 10, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_STORE_B32      10, 1, 0
    R4_DS_STORE_B32      10, 2, 16
    R4_DS_STORE_B32      10, 4, 32
    R4_DS_STORE_B32      10, 5, 48
    R4_DS_STORE_B32      10, 6, 64
    R4_DS_STORE_B32      10, 7, 80
    R4_DS_STORE_B32      10, 8, 96
    R4_DS_STORE_B32      10, 9, 112
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER

    ; Wave 0 reduces 4 waves via 2-step DPP and stores y[0..7, row]
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_AND_B32_E32     10, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_LOAD_B32       1, 10, 0
    R4_DS_LOAD_B32       2, 10, 16
    R4_DS_LOAD_B32       4, 10, 32
    R4_DS_LOAD_B32       5, 10, 48
    R4_DS_LOAD_B32       6, 10, 64
    R4_DS_LOAD_B32       7, 10, 80
    R4_DS_LOAD_B32       8, 10, 96
    R4_DS_LOAD_B32       9, 10, 112
    R4_S_WAIT_DSCNT      0

    DPP_RED4_4LANE       1, 2, 4, 5
    DPP_RED4_4LANE       6, 7, 8, 9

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
    R4_GLOBAL_STORE_B32  10, 4, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 5, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 6, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 7, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 8, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 9, 4, 0
.done:
    R4_S_ENDPGM
