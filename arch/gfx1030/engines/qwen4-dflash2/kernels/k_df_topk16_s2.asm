; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_topk16_s2.asm - RDNA4 (gfx1201) Top-16 Stage 2
;
; Reduces 64 * 16 = 1024 partial (val, idx) pairs per row -> exact top-16
; (out_val[row, 0..15], out_idx[row, 0..15]) for R rows (e.g. R=7) in ONE dispatch!
;
; LDS layout (10240 bytes):
;   +0x0000: pool_val[1024]  (4096 B)
;   +0x1000: pool_idx[1024]  (4096 B)
;   +0x2000: red_val[256]    (1024 B)
;   +0x2400: red_slot[256]   (1024 B)
;
; Kernarg (32B):
;   +0x00: u64 out_val   (f32[R * 16])
;   +0x08: u64 out_idx   (u32[R * 16])
;   +0x10: u64 in_val    (f32[R * 1024])
;   +0x18: u64 in_idx    (u32[R * 1024])
;
; Launch: block_x = 256, grid_x = R * 256, lds_bytes = 10240
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 10240, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..R-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=in_val, s[10:11]=in_idx
    R4_S_WAIT_KMCNT      0

    ; out += row * 64, in += row * 4096
    R4_S_LSHL_B32        12, 2, R_IMM(6)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        12, 2, R_IMM(12)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 12
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Load 1024 (val, idx) into LDS pool (4 elements per thread)
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; v6 = tid * 4
    R4_GLOBAL_LOAD_B32   1, 6, 8, 0
    R4_GLOBAL_LOAD_B32   2, 6, 8, 1024
    R4_GLOBAL_LOAD_B32   3, 6, 8, 2048
    R4_GLOBAL_LOAD_B32   4, 6, 8, 3072
    R4_GLOBAL_LOAD_B32   10, 6, 10, 0
    R4_GLOBAL_LOAD_B32   11, 6, 10, 1024
    R4_GLOBAL_LOAD_B32   12, 6, 10, 2048
    R4_GLOBAL_LOAD_B32   13, 6, 10, 3072
    R4_S_WAIT_LOADCNT    0

    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_DS_STORE_B32      6, 3, 2048
    R4_DS_STORE_B32      6, 4, 3072
    R4_DS_STORE_B32      6, 10, 4096
    R4_DS_STORE_B32      6, 11, 5120
    R4_DS_STORE_B32      6, 12, 6144
    R4_DS_STORE_B32      6, 13, 7168
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Precompute slot indices tid, tid+256, tid+512, tid+768
    R4_V_MOV_B32_E32     14, R_VSRC(0)
    R4_S_MOV_B32_LIT     19, 256
    R4_V_ADD_NC_U32_E32  15, 19, 0
    R4_S_MOV_B32_LIT     19, 512
    R4_V_ADD_NC_U32_E32  16, 19, 0
    R4_S_MOV_B32_LIT     19, 768
    R4_V_ADD_NC_U32_E32  17, 19, 0

    R4_S_MOV_B32         18, R_IMM(0)               ; k = 0..15
.topk_lp:
    ; Load 4 pool_val entries per thread, find max -> (v1, v2=slot)
    R4_DS_LOAD_B32       1, 6, 0
    R4_DS_LOAD_B32       3, 6, 1024
    R4_DS_LOAD_B32       4, 6, 2048
    R4_DS_LOAD_B32       5, 6, 3072
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_E32     2, R_VSRC(14)
    R4_V_CMP_GT_F32_E32  R_VSRC(3), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 3
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 15

    R4_V_CMP_GT_F32_E32  R_VSRC(4), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 4
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 16

    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 17

    R4_DS_STORE_B32      6, 1, 8192                 ; red_val[tid]
    R4_DS_STORE_B32      6, 2, 9216                 ; red_slot[tid]
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 8192
    R4_DS_LOAD_B32       9, 7, 9216
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_DS_STORE_B32      6, 1, 8192
    R4_DS_STORE_B32      6, 2, 9216
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .t0_skip
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 2
    R4_DS_LOAD_B32       8, 7, 4096                 ; pool_idx[winner_slot]
    R4_V_MOV_B32_LIT     9, 0xF1000000
    R4_DS_STORE_B32      7, 9, 0                    ; pool_val[winner_slot] = -inf
    R4_S_WAIT_DSCNT      0
    R4_S_LSHL_B32        20, 18, R_IMM(2)
    R4_V_MOV_B32_E32     7, 20
    R4_GLOBAL_STORE_B32  7, 1, 4, 0
    R4_GLOBAL_STORE_B32  7, 8, 6, 0
.t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, R_IMM(16)
    R4_S_CBRANCH_SCC1    .topk_lp

    R4_S_ENDPGM
