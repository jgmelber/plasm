; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_q8_b8_k8192.asm - RDNA4 (gfx1201) 8-Wave b128 B=8 Q8_0 (K=8192)
;
; Specifically targets hc_dn (M=260 or 256, K=8192, 81x/step):
;   - block_x = 256 (8 Wave32s): 256 lanes x 1 Q8_0 block (32 elems) = ALL K=8192 in ONE PASS!
;   - ZERO K-loop! 260 WGs x 8 waves = 2080 waves = 32.5 waves/CU on 64 CUs!
;   - Reads W_q8_0 ONCE from GDDR6 for all 8 tokens (double-buffered 2-token streaming!)
;   - 48 VGPRs (max occupancy!), 256 bytes LDS (1 barrier + Wave 0 3-step DPP across 8 waves!)
;
; Kernarg (48B, identical to k_gemv_q8_b8.asm):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (==8192), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 256
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 256, 48, 0, 0x80
times (256 - 64) db 0

; Single-pass 32-elem Q8_0 x Q8_1 dot for 1 token:
;   v14 = d_w, v16..v19 = qw_lo, v20..v23 = qw_hi
%macro Q8_B128_1PASS_TOK 4          ; dst_v, dx_v, qxlo_base, qxhi_base
    R4_V_DOT4_I32_I8     44, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     44, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(18), R_VSRC(%3 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(19), R_VSRC(%3 + 3), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(20), R_VSRC(%4 + 0), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(21), R_VSRC(%4 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(22), R_VSRC(%4 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(23), R_VSRC(%4 + 3), R_VSRC(44)
    R4_V_CVT_F32_I32_E32 44, R_VSRC(44)
    R4_V_MUL_F32_E32     45, R_VSRC(14), %2
    R4_V_MUL_F32_E32     %1, R_VSRC(45), 44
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

%macro DPP_RED4_8LANE 4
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
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..M-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride, s25=x_stride
    R4_S_WAIT_KMCNT      0

    ; W_ptr += row * (8192 / 32) * 34 = row * 8704
    R4_S_MOV_B32_LIT     12, 8704
    R4_S_MUL_I32         14, 2, 12
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 8 x_q8_1 pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31], s[32:33], s[34:35]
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

    R4_V_MUL_LO_U32      10, R_VSRC(0), R_IMM(40)   ; v10 = tid * 40
    R4_V_MUL_LO_U32      12, R_VSRC(0), R_IMM(34)   ; v12 = tid * 34

    ; Single pass: load W ONCE + Token 0 + Token 1
    R4_GLOBAL_LOAD_U16   14, 12, 6, 0               ; d_w
    R4_GLOBAL_LOAD_B128  16, 12, 6, 2               ; qw_lo[0..3]
    R4_GLOBAL_LOAD_B128  20, 12, 6, 18              ; qw_hi[0..3]
    R4_GLOBAL_LOAD_B32   24, 10, 8, 0               ; dx0
    R4_GLOBAL_LOAD_B128  26, 10, 8, 8               ; qx0_lo
    R4_GLOBAL_LOAD_B128  30, 10, 8, 24              ; qx0_hi
    R4_GLOBAL_LOAD_B32   34, 10, 18, 0              ; dx1
    R4_GLOBAL_LOAD_B128  36, 10, 18, 8              ; qx1_lo
    R4_GLOBAL_LOAD_B128  40, 10, 18, 24             ; qx1_hi
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)

    ; Double-buffered 2-token streaming over W!
    Q8_B128_1PASS_TOK    1, 24, 26, 30
    R4_GLOBAL_LOAD_B32   24, 10, 20, 0              ; tok 2
    R4_GLOBAL_LOAD_B128  26, 10, 20, 8
    R4_GLOBAL_LOAD_B128  30, 10, 20, 24

    Q8_B128_1PASS_TOK    2, 34, 36, 40
    R4_GLOBAL_LOAD_B32   34, 10, 22, 0              ; tok 3
    R4_GLOBAL_LOAD_B128  36, 10, 22, 8
    R4_GLOBAL_LOAD_B128  40, 10, 22, 24
    R4_S_WAIT_LOADCNT    0

    Q8_B128_1PASS_TOK    4, 24, 26, 30
    R4_GLOBAL_LOAD_B32   24, 10, 28, 0              ; tok 4
    R4_GLOBAL_LOAD_B128  26, 10, 28, 8
    R4_GLOBAL_LOAD_B128  30, 10, 28, 24

    Q8_B128_1PASS_TOK    5, 34, 36, 40
    R4_GLOBAL_LOAD_B32   34, 10, 30, 0              ; tok 5
    R4_GLOBAL_LOAD_B128  36, 10, 30, 8
    R4_GLOBAL_LOAD_B128  40, 10, 30, 24
    R4_S_WAIT_LOADCNT    0

    Q8_B128_1PASS_TOK    6, 24, 26, 30
    R4_GLOBAL_LOAD_B32   24, 10, 32, 0              ; tok 6
    R4_GLOBAL_LOAD_B128  26, 10, 32, 8
    R4_GLOBAL_LOAD_B128  30, 10, 32, 24

    Q8_B128_1PASS_TOK    7, 34, 36, 40
    R4_GLOBAL_LOAD_B32   34, 10, 34, 0              ; tok 7
    R4_GLOBAL_LOAD_B128  36, 10, 34, 8
    R4_GLOBAL_LOAD_B128  40, 10, 34, 24
    R4_S_WAIT_LOADCNT    0

    Q8_B128_1PASS_TOK    8, 24, 26, 30
    Q8_B128_1PASS_TOK    9, 34, 36, 40

    ; Step 1: Intra-wave32 reduction (32 -> 1 in lane 0 of each wave)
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

    ; Step 2: Lane 0 of each wave (tid & 31 == 0) writes 8 token partials to LDS[tok*32 + wave*4]
    R4_V_AND_B32_E32     11, R_IMM(31), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_LSHRREV_B32_E32 10, R_IMM(5), 0            ; wave_id (0..7)
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10           ; wave_id * 4 (0..28)
    R4_DS_STORE_B32      10, 1, 0
    R4_DS_STORE_B32      10, 2, 32
    R4_DS_STORE_B32      10, 4, 64
    R4_DS_STORE_B32      10, 5, 96
    R4_DS_STORE_B32      10, 6, 128
    R4_DS_STORE_B32      10, 7, 160
    R4_DS_STORE_B32      10, 8, 192
    R4_DS_STORE_B32      10, 9, 224
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER

    ; Step 3: Wave 0 (tid < 32) loads 8 wave partials into lanes 0..7 and does 3-step DPP!
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_AND_B32_E32     10, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10           ; (lane & 7) * 4
    R4_DS_LOAD_B32       1, 10, 0
    R4_DS_LOAD_B32       2, 10, 32
    R4_DS_LOAD_B32       4, 10, 64
    R4_DS_LOAD_B32       5, 10, 96
    R4_DS_LOAD_B32       6, 10, 128
    R4_DS_LOAD_B32       7, 10, 160
    R4_DS_LOAD_B32       8, 10, 192
    R4_DS_LOAD_B32       9, 10, 224
    R4_S_WAIT_DSCNT      0

    DPP_RED4_8LANE       1, 2, 4, 5
    DPP_RED4_8LANE       6, 7, 8, 9

    ; Lane 0 (tid == 0) stores y[0..7, row]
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
