; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_gemv_bf16_ksplit.asm - gfx1250-strict
;   8-Wave-Per-Row K-Split B128 BF16 GEMV for Small-N Projections
;
; Used for small-N, large-K projections (hc_proj N=24 K=16384, kda_b N=64,
; kda_f_a/g_a N=128, moe_router N=288 K=4096) where 1 wave/row underutilizes
; the 256-CU array!
;   - block_x = 256 (8 Wave32s per output row n = tgid_x)
;   - Each iteration processes 256 * 8 = 2048 K-elements (8 BF16/lane via B128)
;   - Wave32 DPP reduction -> LDS[wave * 4] -> barrier -> wave 0 sums 8 dwords
;
; Kernarg (32B):
;   +0x00: u64 y_out    (f32[N])
;   +0x08: u64 x_in     (f32[K])
;   +0x10: u64 W_bf16   (bf16[N, K])
;   +0x18: u32 N
;   +0x1C: u32 K        (multiple of 2048)
; Launch: block_x = 256, grid_x = N * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row n
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=W, s10=N, s11=K
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    ; W += n * K * 2
    R4_S_LSHL_B32        12, 11, R_IMM(1)
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; n_iters = K / 2048 (K >> 11)
    R4_S_LSHR_B32        14, 11, R_IMM(11)
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 4096                   ; W stride = 2048 * 2 B
    R4_S_MOV_B32_LIT     17, 8192                   ; x stride = 2048 * 4 B
    R4_S_MOV_B32_LIT     18, 0xFFFF0000

    ; tid (v0 = 0..255): each thread handles 8 consecutive K-elements!
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (W B128 offset)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32 (x B128 offset)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = acc

.k_lp:
    R4_GLOBAL_LOAD_B128  4,  1, 8, 0                ; v[4:7]   = 8 BF16 weights
    R4_GLOBAL_LOAD_B128  8,  2, 6, 0                ; v[8:11]  = x[0..3]
    R4_GLOBAL_LOAD_B128  12, 2, 6, 16               ; v[12:15] = x[4..7]
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), (4 + _j)
    R4_V_AND_B32_E32     17, 18, (4 + _j)
    R4_V_FMAC_F32_E32    3, R_VSRC(16), (8 + _j * 2)
    R4_V_FMAC_F32_E32    3, R_VSRC(17), (9 + _j * 2)
    %assign _j _j + 1
    %endrep

    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

    ; Wave32 reduction -> LDS[wave * 4]
    R4_WAVE32_SUM_F32    3, 16
    R4_V_AND_B32_E32     18, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 19, R_IMM(5), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 18
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 19
    R4_DS_STORE_B32      20, 3, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Thread 0 sums 8 waves and stores y[n]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_DS_LOAD_B32       4, 1, 0
    R4_DS_LOAD_B32       5, 1, 4
    R4_DS_LOAD_B32       6, 1, 8
    R4_DS_LOAD_B32       7, 1, 12
    R4_DS_LOAD_B32       8, 1, 16
    R4_DS_LOAD_B32       9, 1, 20
    R4_DS_LOAD_B32       10, 1, 24
    R4_DS_LOAD_B32       11, 1, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     8, R_VSRC(8), 10
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_S_LSHL_B32        13, 2, R_IMM(2)
    R4_V_MOV_B32_E32     1, 13
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
