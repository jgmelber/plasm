; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_q8.asm - RDNA4 (gfx1201) DP4A B64 2-Row Q8_0 x Q8_1
; Kernarg (32B): { u64 y, u64 W_q8_0, u64 x_q8_1, u32 M, u32 K } (M%2==0, K%256==0)
; Launch: block_x = 32, grid_x = (M / 2) * 32 = M * 16
;
; Each Wave32 maps 4 lanes per 32-elem block -> 32 lanes = 8 blocks (256 elems)
; in ONE coalesced GLOBAL_LOAD_B64 per row! Two V_DOT4_I32_I8 accumulate 8 int8
; MACs into 1 i32 before a single FP32 scale multiply!
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

; DP4A 8-element accumulate: acc += (f16(dw) * dx[v14]) * float(dot8_i8(qw[2], qx[v16:v17]))
%macro Q8_DP4A8 3                   ; acc_v, dw_v, qw_lo_v (qw_hi = qw_lo + 1)
    R4_V_DOT4_I32_I8     22, R_VSRC(%3),     R_VSRC(16), R_IMM(0)
    R4_V_DOT4_I32_I8     22, R_VSRC(%3 + 1), R_VSRC(17), R_VSRC(22)
    R4_V_CVT_F32_I32_E32 22, R_VSRC(22)
    R4_V_CVT_F32_F16_E32 %2, R_VSRC(%2)
    R4_V_MUL_F32_E32     %2, R_VSRC(%2), 14
    R4_V_FMAC_F32_E32    %1, R_VSRC(%2), 22
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x
    R4_S_LSHL_B32        2, 2, R_IMM(1)             ; s2 = row0 = tgid_x * 2
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x_q8_1, s10=M, s11=K
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 11, R_IMM(5)           ; n_blocks = K / 32
    R4_S_MUL_I32         13, 12, R_IMM(34)          ; s13 = row_bytes
    R4_S_LSHR_B32        12, 11, R_IMM(8)           ; s12 = n_iters = K / 256

    ; 2 row pointers for W_q8_0: s[6:7], s[18:19]
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 6, 13
    R4_S_ADD_CO_CI_U32   19, 7, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)               ; iter = 0
    R4_S_MOV_B32_LIT     16, 272                    ; 8 * 34 bytes per iter for W_q8_0
    R4_S_MOV_B32_LIT     17, 320                    ; 8 * 40 bytes per iter for x_q8_1

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)

    ; Per-lane offsets (sub_blk = lane >> 2 in 0..7, sub_lane = lane & 3 in 0..3):
    ;   v10 = sub_blk * 40                    (dx f32 offset in x_q8_1)
    ;   v11 = sub_blk * 40 + 8 + sub_lane * 8 (qx b64 offset in x_q8_1)
    ;   v12 = sub_blk * 34                    (dw f16 offset in W_q8_0)
    ;   v13 = sub_blk * 34 + 2 + sub_lane * 8 (qw b64 offset in W_q8_0)
    R4_V_LSHRREV_B32_E32 3, R_IMM(2), 0             ; sub_blk = 0..7
    R4_V_MUL_LO_U32      10, R_VSRC(3), R_IMM(40)
    R4_V_MUL_LO_U32      12, R_VSRC(3), R_IMM(34)
    R4_V_AND_B32_E32     6, R_IMM(3), 0             ; sub_lane = 0..3
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 6             ; sub_lane * 8
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 6
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 6
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13

.blk_loop:
    ; Only 6 loads for 256 elems x 2 rows!
    R4_GLOBAL_LOAD_B32   14, 10, 8, 0               ; v14 = dx (f32)
    R4_GLOBAL_LOAD_B64   16, 11, 8, 0               ; v[16:17] = qx (8 x i8)
    R4_GLOBAL_LOAD_U16   15, 12, 6, 0               ; v15 = dw0
    R4_GLOBAL_LOAD_B64   18, 13, 6, 0               ; v[18:19] = qw0 (8 x i8)
    R4_GLOBAL_LOAD_U16   23, 12, 18, 0              ; v23 = dw1
    R4_GLOBAL_LOAD_B64   20, 13, 18, 0              ; v[20:21] = qw1 (8 x i8)
    R4_S_WAIT_LOADCNT    0

    Q8_DP4A8             1, 15, 18
    Q8_DP4A8             2, 23, 20

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 16
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .blk_loop

    R4_V_ADD_F32_DPP     1, 1, 1, 0x00B1
    R4_V_ADD_F32_DPP     1, 1, 1, 0x004E
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0164
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0168
    R4_V_ADD_F32_DPP     2, 2, 2, 0x00B1
    R4_V_ADD_F32_DPP     2, 2, 2, 0x004E
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0164
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0168
    R4_V_MOV_B32_E32     7, R_IMM(64)
    R4_DS_BPERMUTE_B32   8, 7, 1
    R4_DS_BPERMUTE_B32   9, 7, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 9

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 1, 4, 0
    R4_GLOBAL_STORE_B32  6, 2, 4, 4
    R4_S_ENDPGM
