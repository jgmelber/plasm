; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gemm_mxfp4_wmma_sk.asm - Split-K gfx1250-strict FP4 WMMA
;
; Software-pipelined (2-stage double-buffered) Split-K
; `v_wmma_scale_f32_16x16x128_f8f6f4` (16x16x128 Wave32 WMMA) kernel
; for OCP MXFP4 (e8m0 g32) & NVFP4 (e4m3 g16) MoE / B=8 DFlash2 verify GEMM:
; partials[k_slice, M, N] = global_scale * (A_fp4[M, K_slice] * B_fp4[N, K_slice]^T)
;
; Launches grid = ((M+15)/16) * ((N+15)/16) * split_k Wave32s:
; - tgid = (tile_m * tiles_n + tile_n) * split_k + k_slice
; - k_slice = 0 .. split_k - 1 (split_k is a power of 2: 1, 2, 4, 8, 16, ...)
; - When split_k == 1: partials[0, M, N] IS C[M, N] (no reduction needed).
; - When split_k > 1: follow with k_reduce_splitk to sum partials -> C[M, N].
;
; Preserves verified gfx1250 WMMA layouts:
; - Contiguous C/D output rows (lanes 0..15 -> rows 0..7, lanes 16..31 -> rows 8..15)
; - [blk0, blk2, blk1, blk3] byte-1 <-> byte-2 swap via single-op V_PERM_B32
; - 2-stage double-buffered K-loop (Bank 0: v[8:23]+v4/v5, Bank 1: v[40:55]+v38/v39)
;
; Kernarg (64B):
; +0x00: u64 C_out (f32[split_k, M, N] partials; or f32[M, N] when split_k=1)
; +0x08: u64 A_fp4 (u8[M, K/2])
; +0x10: u64 B_fp4 (u8[N, K/2])
; +0x18: u64 SA_ptr (u8[M, K/32] MXFP4 or u8[M, K/16] NVFP4)
; +0x20: u64 SB_ptr (u8[N, K/32] MXFP4 or u8[N, K/16] NVFP4)
; +0x28: u32 M (1..inf, e.g. B=8 for DFlash2 verify)
; +0x2C: u32 N (e.g. 4096 or 8192)
; +0x30: u32 K (multiple of 128 * split_k, e.g. 4096)
; +0x34: u32 quant_type (1 = MXFP4 e8m0 g32, 2 = NVFP4 e4m3 g16)
; +0x38: f32 global_scale (1.0f for MXFP4, gs_A*gs_B for NVFP4)
; +0x3C: u32 split_k (power of 2: 1, 2, 4, 8, 16, ...)
; Launch: block_x = 32, grid_x = ((M+15)/16) * ((N+15)/16) * split_k * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s[10:11]=SA
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=SB, s14=M, s15=N, s16=K, s17=quant, s18=gscale, s19=split_k
    R4_S_WAIT_KMCNT      0

    ; Compute split_k_shift = log2(split_k) into s36
    R4_S_MOV_B32         36, R_IMM(0)               ; s36 = split_k_shift
    R4_S_MOV_B32         37, 19                     ; s37 = tmp = split_k
.sk_log_lp:
    R4_S_CMP_GE_U32      37, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        37, 37, R_IMM(1)
    R4_S_ADD_CO_U32      36, 36, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      37, 19, R_IMM(1)           ; s37 = split_k - 1
    R4_S_AND_B32         38, 2, 37                  ; s38 = k_slice = tgid & (split_k - 1)
    R4_S_LSHR_B32        22, 2, 36                  ; s22 = mn_tile = tgid >> split_k_shift

    ; tiles_n = (N + 15) >> 4
    R4_S_ADD_CO_U32      20, 15, R_IMM(15)
    R4_S_LSHR_B32        20, 20, R_IMM(4)           ; s20 = tiles_n

    ; Decompose mn_tile -> (tile_m = s21, tile_n = s22)
    R4_S_MOV_B32         21, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      22, 20
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      22, 22, 20
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        23, 21, R_IMM(4)           ; s23 = m_base = tile_m * 16
    R4_S_LSHL_B32        24, 22, R_IMM(4)           ; s24 = n_base = tile_n * 16

    ; Exit if tile is completely out of bounds
    R4_S_CMP_LT_U32      23, 14
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_ENDPGM
.m_ok:
    R4_S_CMP_LT_U32      24, 15
    R4_S_CBRANCH_SCC1    .n_ok
    R4_S_ENDPGM
.n_ok:

    ; Advance C_out (partials) pointer to slice k_slice: C_out += k_slice * M * N * 4
    R4_S_MUL_I32         29, 14, 15                 ; M * N
    R4_S_LSHL_B32        29, 29, R_IMM(2)           ; M * N * 4
    R4_S_MUL_I32         29, 29, 38                 ; k_slice * M * N * 4
    R4_S_ADD_CO_U32      4, 4, 29
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Scale layout: MXFP4 (g32 -> K/32 bytes/row, step 4B/K128)
    ; NVFP4 (g16 -> K/16 bytes/row, step 8B/K128, half1 at +4B)
    R4_S_LSHR_B32        25, 16, R_IMM(5)           ; s25 = s_row_bytes (MXFP4: K/32)
    R4_S_MOV_B32         26, R_IMM(4)               ; s26 = s_k_step (MXFP4: 4B)
    R4_S_MOV_B32         28, R_IMM(0)               ; s28 = s_half_mask (0 for MXFP4)
    R4_S_CMP_EQ_U32      17, R_IMM(2)
    R4_S_CBRANCH_SCC0    .quant_ready
    R4_S_LSHR_B32        25, 16, R_IMM(4)           ; NVFP4: K/16 bytes/row
    R4_S_MOV_B32         26, R_IMM(8)               ; NVFP4: 8B per K=128
    R4_S_MOV_B32         28, R_IMM(4)               ; NVFP4: half1 scale at +4B
.quant_ready:

    ; Data row stride = K / 2 bytes (2 FP4 nibbles per byte)
    R4_S_LSHR_B32        27, 16, R_IMM(1)           ; s27 = d_row_bytes = K/2

    ; K-slice parameters: n_k_iters = (K / 128) >> split_k_shift
    R4_S_LSHR_B32        32, 16, R_IMM(7)           ; K / 128
    R4_S_LSHR_B32        32, 32, 36                 ; s32 = n_k_iters per slice
    R4_S_MUL_I32         33, 38, 32                 ; s33 = k_start_tile = k_slice * n_k_iters
    R4_S_LSHL_B32        34, 33, R_IMM(6)           ; s34 = k_start_data_bytes = k_start_tile * 64
    R4_S_MUL_I32         35, 33, 26                 ; s35 = k_start_scale_bytes = k_start_tile * s_k_step

    ; Advance A, B, SA, SB base pointers to (tile_origin, k_start)
    R4_S_MUL_I32         29, 23, 27
    R4_S_ADD_CO_U32      6, 6, 29
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 34
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         29, 24, 27
    R4_S_ADD_CO_U32      8, 8, 29
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 34
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MUL_I32         29, 23, 25
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 35
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MUL_I32         29, 24, 25
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 35
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Lane decomposition
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane_half (0..1)

    ; Clamp local row indices to [0, M-m_base-1] and [0, N-n_base-1] for safe loads
    R4_S_SUB_CO_U32      30, 14, 23
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)
    R4_V_MOV_B32_E32     33, 30
    R4_V_CMP_LT_U32_E32  30, 1
    R4_V_CNDMASK_B32_E32 32, R_VSRC(1), 33          ; v32 = clamped m_local

    R4_S_SUB_CO_U32      31, 15, 24
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_V_MOV_B32_E32     33, 31
    R4_V_CMP_LT_U32_E32  31, 1
    R4_V_CNDMASK_B32_E32 33, R_VSRC(1), 33          ; v33 = clamped n_local

    ; Per-lane byte offsets for A data (v3), B data (v7), SA (v6), SB (v34)
    R4_V_LSHLREV_B32_E32 35, R_IMM(5), 2            ; v35 = lane_half * 32 (64 FP4 = 32B)
    R4_V_MUL_LO_U32      3, R_VSRC(32), 27
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 35           ; v3 = A data byte offset
    R4_V_MUL_LO_U32      7, R_VSRC(33), 27
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 35           ; v7 = B data byte offset

    R4_V_MUL_LO_U32      35, R_VSRC(2), 28          ; lane_half * s_half_mask (0 or 4)
    R4_V_MUL_LO_U32      6, R_VSRC(32), 25
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 35           ; v6 = SA byte offset
    R4_V_MUL_LO_U32      34, R_VSRC(33), 25
    R4_V_ADD_NC_U32_E32  34, R_VSRC(34), 35         ; v34 = SB byte offset

    ; Zero 8 F32 WMMA accumulators v[24:31]
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    R4_V_MOV_B32_E32     28, R_IMM(0)
    R4_V_MOV_B32_E32     29, R_IMM(0)
    R4_V_MOV_B32_E32     30, R_IMM(0)
    R4_V_MOV_B32_E32     31, R_IMM(0)

    ; 2-stage software-pipelined K-loop
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_MOV_B32         34, R_IMM(64)              ; s34 = 64B data stride
    ; V_PERM_B32 selector for [blk0, blk1, blk2, blk3] -> [blk0, blk2, blk1, blk3]
    R4_S_MOV_B32_LIT     39, 0x03010200

    ; Prologue: preload tile 0 into Bank 0 (v[8:23], v4, v5)
    R4_GLOBAL_LOAD_B128  8,  3,  6,  0
    R4_GLOBAL_LOAD_B128  12, 3,  6,  16
    R4_GLOBAL_LOAD_B128  16, 7,  8,  0
    R4_GLOBAL_LOAD_B128  20, 7,  8,  16
    R4_GLOBAL_LOAD_B32   4,  6,  10, 0
    R4_GLOBAL_LOAD_B32   5,  34, 12, 0
    R4_S_ADD_CO_U32      6,  6,  34
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  34
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_SUB_CO_U32      32, 32, R_IMM(1)           ; s32 = remaining tiles to load

.k_lp2:
    R4_S_CMP_GE_U32      32, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail

    ; Stage A: preload into Bank 1 (v[40:55], v38, v39), consume Bank 0
    R4_GLOBAL_LOAD_B128  40, 3,  6,  0
    R4_GLOBAL_LOAD_B128  44, 3,  6,  16
    R4_GLOBAL_LOAD_B128  48, 7,  8,  0
    R4_GLOBAL_LOAD_B128  52, 7,  8,  16
    R4_GLOBAL_LOAD_B32   38, 6,  10, 0
    R4_GLOBAL_LOAD_B32   39, 34, 12, 0
    R4_S_ADD_CO_U32      6,  6,  34
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  34
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_WAIT_LOADCNT    6
    R4_V_PERM_B32        4, R_VSRC(4), R_VSRC(4), 39
    R4_V_PERM_B32        5, R_VSRC(5), R_VSRC(5), 39
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 24, 8, 16, 24, 4, 5

    ; Stage B: preload into Bank 0 (v[8:23], v4, v5), consume Bank 1
    R4_GLOBAL_LOAD_B128  8,  3,  6,  0
    R4_GLOBAL_LOAD_B128  12, 3,  6,  16
    R4_GLOBAL_LOAD_B128  16, 7,  8,  0
    R4_GLOBAL_LOAD_B128  20, 7,  8,  16
    R4_GLOBAL_LOAD_B32   4,  6,  10, 0
    R4_GLOBAL_LOAD_B32   5,  34, 12, 0
    R4_S_ADD_CO_U32      6,  6,  34
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  34
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_WAIT_LOADCNT    6
    R4_V_PERM_B32        38, R_VSRC(38), R_VSRC(38), 39
    R4_V_PERM_B32        39, R_VSRC(39), R_VSRC(39), 39
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 24, 40, 48, 24, 38, 39

    R4_S_SUB_CO_U32      32, 32, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail:
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_epilogue

    ; rem == 1: preload final tile into Bank 1, consume Bank 0, then Bank 1
    R4_GLOBAL_LOAD_B128  40, 3,  6,  0
    R4_GLOBAL_LOAD_B128  44, 3,  6,  16
    R4_GLOBAL_LOAD_B128  48, 7,  8,  0
    R4_GLOBAL_LOAD_B128  52, 7,  8,  16
    R4_GLOBAL_LOAD_B32   38, 6,  10, 0
    R4_GLOBAL_LOAD_B32   39, 34, 12, 0

    R4_S_WAIT_LOADCNT    6
    R4_V_PERM_B32        4, R_VSRC(4), R_VSRC(4), 39
    R4_V_PERM_B32        5, R_VSRC(5), R_VSRC(5), 39
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 24, 8, 16, 24, 4, 5

    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        38, R_VSRC(38), R_VSRC(38), 39
    R4_V_PERM_B32        39, R_VSRC(39), R_VSRC(39), 39
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 24, 40, 48, 24, 38, 39
    R4_S_BRANCH          .k_done

.k_epilogue:
    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        4, R_VSRC(4), R_VSRC(4), 39
    R4_V_PERM_B32        5, R_VSRC(5), R_VSRC(5), 39
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 24, 8, 16, 24, 4, 5
.k_done:

    ; Apply global_scale (1.0f for MXFP4, gs_A * gs_B for NVFP4)
    R4_V_MUL_F32_E32     24, 18, 24
    R4_V_MUL_F32_E32     25, 18, 25
    R4_V_MUL_F32_E32     26, 18, 26
    R4_V_MUL_F32_E32     27, 18, 27
    R4_V_MUL_F32_E32     28, 18, 28
    R4_V_MUL_F32_E32     29, 18, 29
    R4_V_MUL_F32_E32     30, 18, 30
    R4_V_MUL_F32_E32     31, 18, 31

    ; Store 16x16 F32 tile to partials[k_slice, row, col] with col < N and row < M guards
    ; GFX1250 Wave32 16x16 layout: col = n_base + lane_row, row = m_base + 8*lane_half + i
    R4_V_ADD_NC_U32_E32  35, 24, 1                  ; v35 = col = n_base + lane_row
    R4_V_CMP_GT_U32_E32  15, 35                     ; vcc = (N > col)
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 36, R_IMM(3), 2            ; v36 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  36, 23, 36                 ; v36 = row0 = m_base + 8 * lane_half
    R4_S_LSHL_B32        37, 15, R_IMM(2)           ; s37 = N * 4 (1-row byte stride)

    ; Base byte offset for row0: (row0 * N + col) * 4
    R4_V_MUL_LO_U32      37, R_VSRC(36), 15
    R4_V_ADD_NC_U32_E32  37, R_VSRC(37), 35
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 37           ; v37 = byte offset of C[row0, col]

    ; Store i = 0..7
    %assign _i 0
    %rep 8
    R4_V_CMP_GT_U32_E32  14, 36                     ; vcc = (M > row)
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_%[_i]
    R4_GLOBAL_STORE_B32  37, (24 + _i), 4, 0
.skip_st_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_V_ADD_NC_U32_E32  36, R_IMM(1), 36
    R4_V_ADD_NC_U32_E32  37, 37, 37
    %assign _i _i + 1
    %endrep

.done:
    R4_S_ENDPGM
