; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_q8_b8_k256.asm - RDNA4 (gfx1201) 4-Row/Wave B=8 Q8_0 (K=256)
;
; Specifically targets hc_up (M=8192, K=256, 81x/step):
;   - 1 Wave32 (block_x=32) computes 4 rows in parallel:
;       row_in_wave = lane >> 3 (0..3), blk = lane & 7 (0..7) -> 32/32 lanes active (0% idle!)
;   - Each lane handles 1 full Q8_0 block (32 elems) with b128 loads -> ZERO K-loop!
;   - 4x fewer workgroups (2048 WGs instead of 8192 WGs), 0 B LDS, ZERO barriers!
;   - 3-step DPP reduction ONLY (0x00B1, 0x004E, 0x0164) — zero ds_bpermute!
;   - Double-buffered 2-token streaming over single-read W_q8_0, 46 VGPRs (<= 48 max occ!)
;
; Kernarg (48B, identical to k_gemv_q8_b8.asm):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M (M%4==0), +0x1C: u32 K (==256), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 32, grid_x = (M / 4) * 32 = M * 8, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 48, 0, 0x80
times (256 - 64) db 0

; Single-pass 32-elem Q8_0 x Q8_1 dot for 1 token (no prior acc -> v_mul_f32 directly!):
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

; 3-step DPP reduction across 8-lane groups (lanes 0..7, 8..15, 16..23, 24..31):
;   Result for each group lands in lane 0, 8, 16, 24!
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

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (base_row = tgid * 4)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride, s25=x_stride
    R4_S_WAIT_KMCNT      0

    ; W_ptr += tgid * 4 * (256/32) * 34 = tgid * 1088
    R4_S_MOV_B32_LIT     12, 1088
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

    ; row_in_wave = v0 >> 3 (0..3), blk = v0 & 7 (0..7)
    R4_V_LSHRREV_B32_E32 3, R_IMM(3), 0             ; v3  = row_in_wave (0..3)
    R4_V_AND_B32_E32     11, R_IMM(7), 0            ; v11 = blk (0..7)
    R4_V_MUL_LO_U32      10, R_VSRC(11), R_IMM(40)  ; v10 = blk * 40 (x_q8_1 offset)

    ; v12 = row_in_wave * 272 + blk * 34 (W_q8_0 offset)
    R4_S_MOV_B32_LIT     14, 272
    R4_V_MUL_LO_U32      12, 14, R_VSRC(3)
    R4_V_MUL_LO_U32      13, R_VSRC(11), R_IMM(34)
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 13

    ; Load W ONCE + Token 0 + Token 1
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

    ; 3-step DPP reduction per 8-lane row (ZERO ds_bpermute, ZERO LDS!)
    DPP_RED4_8LANE       1, 2, 4, 5
    DPP_RED4_8LANE       6, 7, 8, 9

    ; Lanes 0, 8, 16, 24 (blk == 0) store 4 contiguous rows x 8 tokens!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(4)            ; tgid * 16 bytes (4 floats)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 3            ; row_in_wave * 4 (0, 4, 8, 12)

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
