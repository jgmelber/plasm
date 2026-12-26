; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_q8_b8.asm - RDNA4 (gfx1201) 8-Token DP4A Q8_0xQ8_1
;
; Reads every Q8_0 weight ONCE from GDDR6 for all 8 tokens (two 4-token passes per weight load)!
; Uses <= 48 VGPRs (44 VGPRs: v0..v41).
;   - K >= 512 (K%512==0): B128 path (512 elems/iter = 16 Q8_0 blocks/iter)
;   - K == 256 (hc_up):    1-iter B64 path (256 elems = 8 Q8_0 blocks)
;
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K, +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 32, grid_x = M * 32 (1 Wave32 per row, 8 tokens/wave)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 44, 0, 0x80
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

%macro WAVE32_RED_F32 1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride, s25=x_stride
    R4_S_WAIT_KMCNT      0

    ; W += row * (K/32) * 34
    R4_S_LSHR_B32        12, 11, R_IMM(5)
    R4_S_MUL_I32         13, 12, R_IMM(34)
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 8 x_q8_1 pointers:
    ;   tok 0..3: s[8:9], s[18:19], s[20:21], s[22:23]
    ;   tok 4..7: s[26:27], s[28:29], s[30:31], s[32:33]
    R4_S_ADD_CO_U32      18, 8, 25
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 25
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 25
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      26, 22, 25
    R4_S_ADD_CO_CI_U32   27, 23, R_IMM(0)
    R4_S_ADD_CO_U32      28, 26, 25
    R4_S_ADD_CO_CI_U32   29, 27, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 25
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 25
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)

    ; Zero 8 accumulators: v[1, 2, 4, 5] (tok 0..3) and v[38, 39, 40, 41] (tok 4..7)
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     38, R_IMM(0)
    R4_V_MOV_B32_E32     39, R_IMM(0)
    R4_V_MOV_B32_E32     40, R_IMM(0)
    R4_V_MOV_B32_E32     41, R_IMM(0)

    ; If K < 512 (K == 256 for hc_up), jump to 1-iter B64 path
    R4_S_MOV_B32_LIT     14, 512
    R4_S_CMP_LT_U32      11, 14
    R4_S_CBRANCH_SCC1    .k256_path

    R4_S_LSHR_B32        12, 11, R_IMM(9)           ; n_iters = K / 512
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 544                    ; 16 * 34 bytes/iter for W_q8_0
    R4_S_MOV_B32_LIT     17, 640                    ; 16 * 40 bytes/iter for x_q8_1

    R4_V_LSHRREV_B32_E32 3, R_IMM(1), 0
    R4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)   ; dx_off
    R4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(34)   ; dw_off
    R4_V_AND_B32_E32     36, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 36, R_IMM(4), 36           ; sub_lane * 16
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 36
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11         ; qx b128 offset
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 36
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13         ; qw b128 offset

.blk_loop:
    ; Load W_q8_0 ONCE + tokens 0..3
    R4_GLOBAL_LOAD_U16   14, 12, 6, 0               ; dw
    R4_GLOBAL_LOAD_B128  16, 13, 6, 0               ; qw[0..15]
    R4_GLOBAL_LOAD_B32   6, 10, 8, 0                ; dx0
    R4_GLOBAL_LOAD_B128  20, 11, 8, 0               ; qx0
    R4_GLOBAL_LOAD_B32   7, 10, 18, 0               ; dx1
    R4_GLOBAL_LOAD_B128  24, 11, 18, 0              ; qx1
    R4_GLOBAL_LOAD_B32   8, 10, 20, 0               ; dx2
    R4_GLOBAL_LOAD_B128  28, 11, 20, 0              ; qx2
    R4_GLOBAL_LOAD_B32   9, 10, 22, 0               ; dx3
    R4_GLOBAL_LOAD_B128  32, 11, 22, 0              ; qx3
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    Q8_B128_TOK          1, 6, 20
    Q8_B128_TOK          2, 7, 24
    Q8_B128_TOK          4, 8, 28
    Q8_B128_TOK          5, 9, 32

    ; Load tokens 4..7 reusing W_q8_0 already in v14 and v[16:19]!
    R4_GLOBAL_LOAD_B32   6, 10, 26, 0               ; dx4
    R4_GLOBAL_LOAD_B128  20, 11, 26, 0              ; qx4
    R4_GLOBAL_LOAD_B32   7, 10, 28, 0               ; dx5
    R4_GLOBAL_LOAD_B128  24, 11, 28, 0              ; qx5
    R4_GLOBAL_LOAD_B32   8, 10, 30, 0               ; dx6
    R4_GLOBAL_LOAD_B128  28, 11, 30, 0              ; qx6
    R4_GLOBAL_LOAD_B32   9, 10, 32, 0               ; dx7
    R4_GLOBAL_LOAD_B128  32, 11, 32, 0              ; qx7
    R4_S_WAIT_LOADCNT    0

    Q8_B128_TOK          38, 6, 20
    Q8_B128_TOK          39, 7, 24
    Q8_B128_TOK          40, 8, 28
    Q8_B128_TOK          41, 9, 32

    ; Advance W and all 8 x pointers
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
    R4_S_ADD_CO_U32      26, 26, 17
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 17
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 17
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 17
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .blk_loop
    R4_S_BRANCH          .reduce

.k256_path:
    ; Single-iteration B64 path for K == 256 (hc_up: 8 blocks = 32 lanes * 8 elems)
    R4_V_LSHRREV_B32_E32 3, R_IMM(2), 0
    R4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)
    R4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(34)
    R4_V_AND_B32_E32     36, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 36, R_IMM(3), 36
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 36
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 36
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13

    R4_GLOBAL_LOAD_U16   14, 12, 6, 0
    R4_GLOBAL_LOAD_B64   16, 13, 6, 0
    R4_GLOBAL_LOAD_B32   6, 10, 8, 0
    R4_GLOBAL_LOAD_B64   20, 11, 8, 0
    R4_GLOBAL_LOAD_B32   7, 10, 18, 0
    R4_GLOBAL_LOAD_B64   24, 11, 18, 0
    R4_GLOBAL_LOAD_B32   8, 10, 20, 0
    R4_GLOBAL_LOAD_B64   28, 11, 20, 0
    R4_GLOBAL_LOAD_B32   9, 10, 22, 0
    R4_GLOBAL_LOAD_B64   32, 11, 22, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    Q8_B64_TOK           1, 6, 20
    Q8_B64_TOK           2, 7, 24
    Q8_B64_TOK           4, 8, 28
    Q8_B64_TOK           5, 9, 32

    R4_GLOBAL_LOAD_B32   6, 10, 26, 0
    R4_GLOBAL_LOAD_B64   20, 11, 26, 0
    R4_GLOBAL_LOAD_B32   7, 10, 28, 0
    R4_GLOBAL_LOAD_B64   24, 11, 28, 0
    R4_GLOBAL_LOAD_B32   8, 10, 30, 0
    R4_GLOBAL_LOAD_B64   28, 11, 30, 0
    R4_GLOBAL_LOAD_B32   9, 10, 32, 0
    R4_GLOBAL_LOAD_B64   32, 11, 32, 0
    R4_S_WAIT_LOADCNT    0

    Q8_B64_TOK           38, 6, 20
    Q8_B64_TOK           39, 7, 24
    Q8_B64_TOK           40, 8, 28
    Q8_B64_TOK           41, 9, 32

.reduce:
    WAVE32_RED_F32       1
    WAVE32_RED_F32       2
    WAVE32_RED_F32       4
    WAVE32_RED_F32       5
    WAVE32_RED_F32       38
    WAVE32_RED_F32       39
    WAVE32_RED_F32       40
    WAVE32_RED_F32       41
    R4_V_MOV_B32_E32     10, R_IMM(64)
    R4_DS_BPERMUTE_B32   11, 10, 1
    R4_DS_BPERMUTE_B32   12, 10, 2
    R4_DS_BPERMUTE_B32   13, 10, 4
    R4_DS_BPERMUTE_B32   14, 10, 5
    R4_DS_BPERMUTE_B32   15, 10, 38
    R4_DS_BPERMUTE_B32   16, 10, 39
    R4_DS_BPERMUTE_B32   17, 10, 40
    R4_DS_BPERMUTE_B32   18, 10, 41
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 12
    R4_V_ADD_F32_E32     4, R_VSRC(4), 13
    R4_V_ADD_F32_E32     5, R_VSRC(5), 14
    R4_V_ADD_F32_E32     38, R_VSRC(38), 15
    R4_V_ADD_F32_E32     39, R_VSRC(39), 16
    R4_V_ADD_F32_E32     40, R_VSRC(40), 17
    R4_V_ADD_F32_E32     41, R_VSRC(41), 18

    ; Lane 0 stores 8 outputs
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
    R4_GLOBAL_STORE_B32  10, 38, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 39, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 40, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 41, 4, 0
    R4_S_ENDPGM
