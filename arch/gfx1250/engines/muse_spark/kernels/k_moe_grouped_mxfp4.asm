; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_mxfp4.asm - Grouped MoE MXFP4 WMMA Kernel
;
; Computes ALL active local routed experts (slot = 0..7) in a SINGLE PM4
; dispatch with ZERO host readback of topk_ids!
;
; Grid layout:
; block_x = 32 (1 Wave32 per 16x16 output tile)
; grid_x = 8 * (N / 16) * 32
; slot = tgid / (N / 16) (0..7)
; n_tile = tgid % (N / 16) (0..N/16-1; for N=4096: slot=tgid>>8, n_tile=tgid&255)
;
; Each Wave32 reads e_local = local_ids[slot] (s32):
; - If e_local < 0 (remote expert): immediately s_endpgm!
; - Otherwise computes:
; W_ptr = W_base + e_local * W_exp_stride
; Ws_ptr = Ws_base + e_local * Ws_exp_stride
; A_ptr = A_base + slot * A_exp_stride (0 for shared gate/up input)
; As_ptr = As_base + slot * As_exp_stride (0 for shared gate/up input)
; C_ptr = C_base + slot * M * N * 4
; and runs the verified gfx1250 2-stage software-pipelined
; `v_wmma_scale_f32_16x16x128_f8f6f4` loop with:
; - [blk0, blk2, blk1, blk3] byte-1 <-> byte-2 swap via single-op V_PERM_B32
; - 2-stage double-buffered K-loop (Bank 0: v[8:23]+v4/v5, Bank 1: v[40:55]+v38/v39)
; - Contiguous C/D output row layout (lanes 0..15 -> rows 0..7, 16..31 -> rows 8..15)
;
; Kernarg (80B):
; +0x00: u64 C_base (f32[8, M, N])
; +0x08: u64 A_base (u8[M, K/2] or u8[8, M, K/2])
; +0x10: u64 As_base (u8[M, K/32] or u8[8, M, K/32])
; +0x18: u64 W_base (u8[E_local, N, K/2])
; +0x20: u64 Ws_base (u8[E_local, N, K/32])
; +0x28: u64 local_ids (i32[8])
; +0x30: u32 M (1..16, e.g. B=1 or B=8)
; +0x34: u32 N (multiple of 16, e.g. 4096)
; +0x38: u32 K (multiple of 128, e.g. 4096)
; +0x3C: u32 A_exp_stride (0 for shared input, M*(K/2) for per-slot input)
; +0x40: u32 As_exp_stride (0 for shared input, M*(K/32) for per-slot input)
; +0x44: u32 W_exp_stride (N*(K/2) bytes/expert)
; +0x48: u32 Ws_exp_stride (N*(K/32) bytes/expert)
; +0x4C: u32 _pad
; Launch: block_x = 32, grid_x = 8 * (N / 16) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 80, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=As, s[10:11]=W
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Ws, s[14:15]=local_ids, s16=M, s17=N, s18=K, s19=A_stride
    R4_S_LOAD_B128       20, 0, 64                  ; s20=As_stride, s21=W_stride, s22=Ws_stride, s23=_pad
    R4_S_WAIT_KMCNT      0

    ; tiles_n = N >> 4
    R4_S_LSHR_B32        24, 17, R_IMM(4)           ; s24 = tiles_n

    ; Decompose tgid -> (slot = s25, n_tile = s26)
    R4_S_MOV_B32         25, R_IMM(0)               ; s25 = slot = 0
    R4_S_MOV_B32         26, 2                      ; s26 = rem = tgid
.div_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      26, 26, 24
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Guard slot < 32 (supports B=1 8-slot and B=8 32-slot deduplicated grids)
    R4_S_CMP_LT_U32      25, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Load e_local = local_ids[slot] (s32)
    R4_S_LSHL_B32        27, 25, R_IMM(2)           ; s27 = slot * 4
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0                  ; s28 = e_local
    R4_S_WAIT_KMCNT      0

    ; Early-exit if remote expert (e_local < 0, sign bit 31 set)
    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; n_base = n_tile * 16; guard n_base < N
    R4_S_LSHL_B32        27, 26, R_IMM(4)           ; s27 = n_base
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC1    .n_ok
    R4_S_ENDPGM
.n_ok:

    ; Advance C_ptr += slot * M * N * 4
    R4_S_MUL_I32         29, 16, 17                 ; M * N
    R4_S_LSHL_B32        29, 29, R_IMM(2)           ; M * N * 4
    R4_S_MUL_I32         29, 29, 25                 ; slot * M * N * 4
    R4_S_ADD_CO_U32      4, 4, 29
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr += slot * A_exp_stride, As_ptr += slot * As_exp_stride
    R4_S_MUL_I32         29, 25, 19
    R4_S_ADD_CO_U32      6, 6, 29
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         29, 25, 20
    R4_S_ADD_CO_U32      8, 8, 29
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Row strides: d_row_bytes = K/2 (s30), s_row_bytes = K/32 (s31)
    R4_S_LSHR_B32        30, 18, R_IMM(1)           ; s30 = K / 2
    R4_S_LSHR_B32        31, 18, R_IMM(5)           ; s31 = K / 32

    ; Advance W_ptr += e_local * W_exp_stride + n_base * d_row_bytes
    R4_S_MUL_I32         29, 28, 21
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         29, 27, 30
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Advance Ws_ptr += e_local * Ws_exp_stride + n_base * s_row_bytes
    R4_S_MUL_I32         29, 28, 22
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_MUL_I32         29, 27, 31
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Lane decomposition
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane_half (0..1)

    ; Clamp local row indices to [0, M-1] and [0, N-n_base-1] for safe loads
    R4_S_SUB_CO_U32      33, 16, R_IMM(1)           ; s33 = M - 1
    R4_V_MOV_B32_E32     33, 33
    R4_V_CMP_LT_U32_E32  33, 1
    R4_V_CNDMASK_B32_E32 32, R_VSRC(1), 33          ; v32 = clamped m_local

    R4_S_SUB_CO_U32      36, 17, 27
    R4_S_SUB_CO_U32      36, 36, R_IMM(1)           ; s36 = N - n_base - 1
    R4_V_MOV_B32_E32     33, 36
    R4_V_CMP_LT_U32_E32  36, 1
    R4_V_CNDMASK_B32_E32 33, R_VSRC(1), 33          ; v33 = clamped n_local

    ; Per-lane byte offsets for A data (v3), W data (v7), As (v6), Ws (v34)
    R4_V_LSHLREV_B32_E32 35, R_IMM(5), 2            ; v35 = lane_half * 32 (64 FP4 = 32B)
    R4_V_MUL_LO_U32      3, R_VSRC(32), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 35           ; v3 = A data byte offset
    R4_V_MUL_LO_U32      7, R_VSRC(33), 30
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 35           ; v7 = W data byte offset

    R4_V_MUL_LO_U32      6, R_VSRC(32), 31          ; v6 = As byte offset (MXFP4 g32)
    R4_V_MUL_LO_U32      34, R_VSRC(33), 31         ; v34 = Ws byte offset (MXFP4 g32)

    ; Zero 8 F32 WMMA accumulators v[24:31]
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    R4_V_MOV_B32_E32     28, R_IMM(0)
    R4_V_MOV_B32_E32     29, R_IMM(0)
    R4_V_MOV_B32_E32     30, R_IMM(0)
    R4_V_MOV_B32_E32     31, R_IMM(0)

    ; 2-stage software-pipelined K-loop (n_k_iters = K / 128)
    R4_S_LSHR_B32        32, 18, R_IMM(7)           ; s32 = n_k_iters
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_MOV_B32         34, R_IMM(64)              ; s34 = 64B data stride per K=128
    R4_S_MOV_B32         35, R_IMM(4)               ; s35 = 4B MXFP4 scale stride per K=128
    ; V_PERM_B32 selector for [blk0, blk1, blk2, blk3] -> [blk0, blk2, blk1, blk3]
    R4_S_MOV_B32_LIT     39, 0x03010200

    ; Prologue: preload tile 0 into Bank 0 (v[8:23], v4, v5)
    R4_GLOBAL_LOAD_B128  8,  3,  6,  0              ; A[0..15]
    R4_GLOBAL_LOAD_B128  12, 3,  6,  16             ; A[16..31]
    R4_GLOBAL_LOAD_B128  16, 7,  10, 0              ; W[0..15]
    R4_GLOBAL_LOAD_B128  20, 7,  10, 16             ; W[16..31]
    R4_GLOBAL_LOAD_B32   4,  6,  8,  0              ; As
    R4_GLOBAL_LOAD_B32   5,  34, 12, 0              ; Ws
    R4_S_ADD_CO_U32      6,  6,  34
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 34
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  35
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 35
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_SUB_CO_U32      32, 32, R_IMM(1)           ; s32 = remaining tiles to load

.k_lp2:
    R4_S_CMP_GE_U32      32, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail

    ; Stage A: preload into Bank 1 (v[40:55], v38, v39), consume Bank 0
    R4_GLOBAL_LOAD_B128  40, 3,  6,  0
    R4_GLOBAL_LOAD_B128  44, 3,  6,  16
    R4_GLOBAL_LOAD_B128  48, 7,  10, 0
    R4_GLOBAL_LOAD_B128  52, 7,  10, 16
    R4_GLOBAL_LOAD_B32   38, 6,  8,  0
    R4_GLOBAL_LOAD_B32   39, 34, 12, 0
    R4_S_ADD_CO_U32      6,  6,  34
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 34
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  35
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 35
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_WAIT_LOADCNT    6
    R4_V_PERM_B32        4, R_VSRC(4), R_VSRC(4), 39
    R4_V_PERM_B32        5, R_VSRC(5), R_VSRC(5), 39
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 24, 8, 16, 24, 4, 5

    ; Stage B: preload into Bank 0 (v[8:23], v4, v5), consume Bank 1
    R4_GLOBAL_LOAD_B128  8,  3,  6,  0
    R4_GLOBAL_LOAD_B128  12, 3,  6,  16
    R4_GLOBAL_LOAD_B128  16, 7,  10, 0
    R4_GLOBAL_LOAD_B128  20, 7,  10, 16
    R4_GLOBAL_LOAD_B32   4,  6,  8,  0
    R4_GLOBAL_LOAD_B32   5,  34, 12, 0
    R4_S_ADD_CO_U32      6,  6,  34
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 34
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  35
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 35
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
    R4_GLOBAL_LOAD_B128  48, 7,  10, 0
    R4_GLOBAL_LOAD_B128  52, 7,  10, 16
    R4_GLOBAL_LOAD_B32   38, 6,  8,  0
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

    ; Store 16x16 F32 tile to C_ptr[row, col] with col < N and row < M guards
    ; GFX1250 Wave32 16x16 layout: col = n_base + lane_row, row = 8*lane_half + i
    R4_V_ADD_NC_U32_E32  35, 27, 1                  ; v35 = col = n_base + lane_row
    R4_V_CMP_GT_U32_E32  17, 35                     ; vcc = (N > col)
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 36, R_IMM(3), 2            ; v36 = row0 = 8 * lane_half
    R4_S_LSHL_B32        37, 17, R_IMM(2)           ; s37 = N * 4 (1-row byte stride)

    ; Base byte offset for row0: (row0 * N + col) * 4
    R4_V_MUL_LO_U32      37, R_VSRC(36), 17
    R4_V_ADD_NC_U32_E32  37, R_VSRC(37), 35
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 37           ; v37 = byte offset of C[row0, col]

    ; Store i = 0..7
    %assign _i 0
    %rep 8
    R4_V_CMP_GT_U32_E32  16, 36                     ; vcc = (M > row)
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_%[_i]
    R4_GLOBAL_STORE_B32  37, (24 + _i), 4, 0
.skip_st_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_V_ADD_NC_U32_E32  36, R_IMM(1), 36
    R4_V_ADD_NC_U32_E32  37, 37, 37
    %assign _i _i + 1
    %endrep

    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
