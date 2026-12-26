; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_q4_0_b8_k512.asm - RDNA4 (gfx1201) 2-Row/Wave B=8 Q4_0 (K=512)
;
; Specifically targets ffn_down_shexp (M=2048, K=512, 40x/step):
;   - 1 Wave32 (block_x=32) computes 2 rows in parallel:
;       row_in_wave = lane >> 4 (0..1), blk = lane & 15 (0..15) -> 32/32 lanes active!
;   - Each lane handles 1 full Q4_0 block (32 elems) with b128 loads -> ZERO K-loop!
;   - 2x fewer WGs (1024 WGs), 0 B LDS, ZERO barriers, 4-step DPP ONLY (zero ds_bpermute!)
;   - 48 VGPRs (max occupancy!), single-read W_q4_0 with double-buffered 2-token streaming.
;
; Kernarg (48B, identical to k_gemv_q4_0_b8.asm):
;   +0x00: u64 y_base, +0x08: u64 W_q4_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M (M%2==0), +0x1C: u32 K (==512), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 32, grid_x = (M / 2) * 32 = M * 16, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 48, 0, 0x80
times (256 - 64) db 0

%macro Q4_B128_1PASS_TOK 4          ; dst_v, dxsx_base, qxlo_base, qxhi_base
    R4_V_DOT4_I32_I8     44, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     44, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(18), R_VSRC(%3 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(19), R_VSRC(%3 + 3), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(20), R_VSRC(%4 + 0), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(21), R_VSRC(%4 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(22), R_VSRC(%4 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(23), R_VSRC(%4 + 3), R_VSRC(44)
    R4_V_CVT_F32_I32_E32 44, R_VSRC(44)
    R4_V_MUL_F32_E32     44, R_VSRC(%2 + 0), 44
    R4_V_FMAC_F32_E32    44, 27, (%2 + 1)
    R4_V_MUL_F32_E32     %1, R_VSRC(14), 44
%endmacro

%macro DPP_RED4_16LANE 4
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

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (base_row = tgid * 2)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride, s25=x_stride
    R4_S_WAIT_KMCNT      0

    ; W_ptr += tgid * 2 * (512/32) * 18 = tgid * 576
    R4_S_MOV_B32_LIT     12, 576
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      6, 6, 13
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

    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0xC1000000             ; -8.0f

    ; row_in_wave = v0 >> 4 (0..1), blk = v0 & 15 (0..15)
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0
    R4_V_AND_B32_E32     11, R_IMM(15), 0
    R4_V_MUL_LO_U32      10, R_VSRC(11), R_IMM(40)  ; v10 = blk * 40

    ; v12 = row_in_wave * 288 + blk * 18
    R4_S_MOV_B32_LIT     14, 288
    R4_V_MUL_LO_U32      12, 14, R_VSRC(3)
    R4_V_MUL_LO_U32      13, R_VSRC(11), R_IMM(18)
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 13

    ; Load W ONCE + Token 0 + Token 1
    R4_GLOBAL_LOAD_U16   14, 12, 6, 0
    R4_GLOBAL_LOAD_B128  16, 12, 6, 2
    R4_GLOBAL_LOAD_B64   24, 10, 8, 0
    R4_GLOBAL_LOAD_B128  26, 10, 8, 8
    R4_GLOBAL_LOAD_B128  30, 10, 8, 24
    R4_GLOBAL_LOAD_B64   34, 10, 18, 0
    R4_GLOBAL_LOAD_B128  36, 10, 18, 8
    R4_GLOBAL_LOAD_B128  40, 10, 18, 24
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    R4_V_LSHRREV_B32_E32 20, R_IMM(4), 16
    R4_V_LSHRREV_B32_E32 21, R_IMM(4), 17
    R4_V_LSHRREV_B32_E32 22, R_IMM(4), 18
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), 19
    R4_V_AND_B32_E32     20, 26, 20
    R4_V_AND_B32_E32     21, 26, 21
    R4_V_AND_B32_E32     22, 26, 22
    R4_V_AND_B32_E32     23, 26, 23
    R4_V_AND_B32_E32     16, 26, 16
    R4_V_AND_B32_E32     17, 26, 17
    R4_V_AND_B32_E32     18, 26, 18
    R4_V_AND_B32_E32     19, 26, 19

    Q4_B128_1PASS_TOK    1, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 20, 0              ; tok 2
    R4_GLOBAL_LOAD_B128  26, 10, 20, 8
    R4_GLOBAL_LOAD_B128  30, 10, 20, 24

    Q4_B128_1PASS_TOK    2, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 22, 0              ; tok 3
    R4_GLOBAL_LOAD_B128  36, 10, 22, 8
    R4_GLOBAL_LOAD_B128  40, 10, 22, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_1PASS_TOK    4, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 28, 0              ; tok 4
    R4_GLOBAL_LOAD_B128  26, 10, 28, 8
    R4_GLOBAL_LOAD_B128  30, 10, 28, 24

    Q4_B128_1PASS_TOK    5, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 30, 0              ; tok 5
    R4_GLOBAL_LOAD_B128  36, 10, 30, 8
    R4_GLOBAL_LOAD_B128  40, 10, 30, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_1PASS_TOK    6, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 32, 0              ; tok 6
    R4_GLOBAL_LOAD_B128  26, 10, 32, 8
    R4_GLOBAL_LOAD_B128  30, 10, 32, 24

    Q4_B128_1PASS_TOK    7, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 34, 0              ; tok 7
    R4_GLOBAL_LOAD_B128  36, 10, 34, 8
    R4_GLOBAL_LOAD_B128  40, 10, 34, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_1PASS_TOK    8, 24, 26, 30
    Q4_B128_1PASS_TOK    9, 34, 36, 40

    ; 4-step DPP reduction per 16-lane row (lanes 0..15 -> 0, lanes 16..31 -> 16, ZERO ds_bpermute!)
    DPP_RED4_16LANE      1, 2, 4, 5
    DPP_RED4_16LANE      6, 7, 8, 9

    ; Lanes 0 and 16 (blk == 0) store 2 contiguous rows x 8 tokens!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(3)            ; tgid * 8 bytes (2 floats)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 3            ; row_in_wave * 4 (0, 4)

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
    R4_S_ENDPGM
