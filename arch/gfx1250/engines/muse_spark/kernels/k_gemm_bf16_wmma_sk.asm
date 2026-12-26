; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gemm_bf16_wmma_sk.asm - Split-K gfx1250-strict BF16 WMMA
;
; Software-pipelined (2-stage double-buffered) Split-K
; `v_wmma_f32_16x16x32_bf16` (16x16x32 Wave32 WMMA) kernel for
; Muse Spark BF16 projections: QKV, attn_gate, O-proj, pre_expert, post_expert,
; dense MLP, and TP8-sharded LM head (N=25256):
; partials[k_slice, M, N] = A_bf16[M, K_slice] * B_bf16[N, K_slice]^T
;
; Launches grid = ((M+15)/16) * ((N+15)/16) * split_k Wave32s:
; - tgid = (tile_m * tiles_n + tile_n) * split_k + k_slice
; - k_slice = 0 .. split_k - 1 (split_k is a power of 2: 1, 2, 4, 8, 16, ...)
; - When split_k == 1: partials[0, M, N] IS C[M, N] (no reduction needed).
; - When split_k > 1: follow with k_reduce_splitk to sum partials -> C[M, N].
;
; Preserves verified gfx1250 WMMA contiguous C/D output row layout:
; lanes 0..15 -> rows 0..7, lanes 16..31 -> rows 8..15.
; 2-stage double-buffered K-loop (Bank 0: v[8:23], Bank 1: v[40:55]).
;
; Kernarg (48B):
; +0x00: u64 C_out (f32[split_k, M, N] partials; or f32[M, N] when split_k=1)
; +0x08: u64 A_bf16 (bf16[M, K])
; +0x10: u64 B_bf16 (bf16[N, K])
; +0x18: u32 M (1..inf)
; +0x1C: u32 N (1..inf, e.g. 1024, 1280, 4096, 8192, 25256)
; +0x20: u32 K (multiple of 32 * split_k, e.g. 1024, 4096, 8192)
; +0x24: u32 split_k (power of 2: 1, 2, 4, 8, 16, ...)
; Launch: block_x = 32, grid_x = ((M+15)/16) * ((N+15)/16) * split_k * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B64        12, 0, 32                  ; s12=K, s13=split_k
    R4_S_WAIT_KMCNT      0

    ; Compute split_k_shift = log2(split_k) into s26
    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = split_k_shift
    R4_S_MOV_B32         27, 13                     ; s27 = tmp = split_k
.sk_log_lp:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      27, 13, R_IMM(1)           ; s27 = split_k - 1
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice = tgid & (split_k - 1)
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_tile = tgid >> split_k_shift

    ; tiles_n = (N + 15) >> 4
    R4_S_ADD_CO_U32      14, 11, R_IMM(15)
    R4_S_LSHR_B32        14, 14, R_IMM(4)           ; s14 = tiles_n

    ; Decompose mn_tile -> (tile_m = s15, tile_n = s16)
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 15, R_IMM(4)           ; s17 = m_base = tile_m * 16
    R4_S_LSHL_B32        18, 16, R_IMM(4)           ; s18 = n_base = tile_n * 16

    ; Bounds check tile origin
    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_ENDPGM
.m_ok:
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC1    .n_ok
    R4_S_ENDPGM
.n_ok:

    ; Advance C_out (partials) pointer to slice k_slice: C_out += k_slice * M * N * 4
    R4_S_MUL_I32         20, 10, 11                 ; M * N
    R4_S_LSHL_B32        20, 20, R_IMM(2)           ; M * N * 4
    R4_S_MUL_I32         20, 20, 28                 ; k_slice * M * N * 4
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Row stride in bytes = K * 2 (BF16)
    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = d_row_bytes = K * 2

    ; K-slice parameters: n_k_iters = (K / 32) >> split_k_shift
    R4_S_LSHR_B32        23, 12, R_IMM(5)           ; K / 32
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_k_iters per slice
    R4_S_MUL_I32         24, 28, 23                 ; s24 = k_start_tile = k_slice * n_k_iters
    R4_S_LSHL_B32        24, 24, R_IMM(6)           ; s24 = k_start_bytes = k_start_tile * 64

    ; Advance A and B base pointers to (m_base, k_start) and (n_base, k_start)
    R4_S_MUL_I32         20, 17, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Lane decomposition
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane_half (0..1)

    ; Clamp local row indices to [0, M-m_base-1] and [0, N-n_base-1] for safe loads
    R4_S_SUB_CO_U32      21, 10, 17
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)
    R4_V_MOV_B32_E32     33, 21
    R4_V_CMP_LT_U32_E32  21, 1
    R4_V_CNDMASK_B32_E32 32, R_VSRC(1), 33          ; v32 = clamped m_local

    R4_S_SUB_CO_U32      22, 11, 18
    R4_S_SUB_CO_U32      22, 22, R_IMM(1)
    R4_V_MOV_B32_E32     33, 22
    R4_V_CMP_LT_U32_E32  22, 1
    R4_V_CNDMASK_B32_E32 33, R_VSRC(1), 33          ; v33 = clamped n_local

    ; Per-lane byte offsets for A (v3) and B (v7): row * (K*2) + lane_half * 32
    R4_V_LSHLREV_B32_E32 34, R_IMM(5), 2            ; v34 = lane_half * 32 (16 BF16 = 32B)
    R4_V_MUL_LO_U32      3, R_VSRC(32), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 34           ; v3 = A byte offset
    R4_V_MUL_LO_U32      7, R_VSRC(33), 19
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 34           ; v7 = B byte offset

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
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_MOV_B32         25, R_IMM(64)              ; s25 = 64B stride

    ; Prologue: preload tile 0 into Bank 0 (v[8:23])
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_GLOBAL_LOAD_B128  16, 7, 8, 0
    R4_GLOBAL_LOAD_B128  20, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)           ; s23 = remaining tiles to load

.k_lp2:
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail

    ; Stage A: preload into Bank 1 (v[40:55]), consume Bank 0
    R4_GLOBAL_LOAD_B128  40, 3, 6, 0
    R4_GLOBAL_LOAD_B128  44, 3, 6, 16
    R4_GLOBAL_LOAD_B128  48, 7, 8, 0
    R4_GLOBAL_LOAD_B128  52, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_WAIT_LOADCNT    4
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 16, 24

    ; Stage B: preload into Bank 0 (v[8:23]), consume Bank 1
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_GLOBAL_LOAD_B128  16, 7, 8, 0
    R4_GLOBAL_LOAD_B128  20, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_WAIT_LOADCNT    4
    G1250_V_WMMA_F32_16X16X32_BF16 24, 40, 48, 24

    R4_S_SUB_CO_U32      23, 23, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_epilogue

    ; rem == 1: preload final tile into Bank 1, consume Bank 0, then Bank 1
    R4_GLOBAL_LOAD_B128  40, 3, 6, 0
    R4_GLOBAL_LOAD_B128  44, 3, 6, 16
    R4_GLOBAL_LOAD_B128  48, 7, 8, 0
    R4_GLOBAL_LOAD_B128  52, 7, 8, 16

    R4_S_WAIT_LOADCNT    4
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 16, 24

    R4_S_WAIT_LOADCNT    0
    G1250_V_WMMA_F32_16X16X32_BF16 24, 40, 48, 24
    R4_S_BRANCH          .k_done

.k_epilogue:
    R4_S_WAIT_LOADCNT    0
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 16, 24
.k_done:

    ; Store 16x16 F32 tile to partials[k_slice, row, col] with col < N and row < M guards
    ; GFX1250 Wave32 16x16 layout: col = n_base + lane_row, row = m_base + 8*lane_half + i
    R4_V_ADD_NC_U32_E32  35, 18, 1                  ; v35 = col = n_base + lane_row
    R4_V_CMP_GT_U32_E32  11, 35                     ; vcc = (N > col)
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 36, R_IMM(3), 2            ; v36 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  36, 17, 36                 ; v36 = row0 = m_base + 8 * lane_half
    R4_S_LSHL_B32        27, 11, R_IMM(2)           ; s27 = N * 4 (1-row byte stride)

    R4_V_MUL_LO_U32      37, R_VSRC(36), 11
    R4_V_ADD_NC_U32_E32  37, R_VSRC(37), 35
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 37           ; v37 = byte offset of C[row0, col]

    %assign _i 0
    %rep 8
    R4_V_CMP_GT_U32_E32  10, 36                     ; vcc = (M > row)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_%[_i]
    R4_GLOBAL_STORE_B32  37, (24 + _i), 4, 0
.skip_st_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_ADD_NC_U32_E32  36, R_IMM(1), 36
    R4_V_ADD_NC_U32_E32  37, 27, 37
    %assign _i _i + 1
    %endrep

.done:
    R4_S_ENDPGM
