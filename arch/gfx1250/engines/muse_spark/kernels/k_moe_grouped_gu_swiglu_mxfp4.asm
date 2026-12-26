; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_gu_swiglu_mxfp4.asm
; Fused Grouped MoE gate_proj + up_proj + SwiGLU MXFP4 WMMA Kernel
;
; Computes BOTH gate_proj AND up_proj AND in-register SwiGLU for ALL active
; local routed experts (slot = 0..7) in a SINGLE PM4 dispatch with zero host
; readback of topk_ids and zero intermediate HBM4 round-trip
;
; gate[slot, m, n] = A[m, :] * Wg[e_local, n, :]^T
; up[slot, m, n] = A[m, :] * Wu[e_local, n, :]^T
; act_out[slot, m, n] = silu(gate[slot, m, n]) * up[slot, m, n]
; where silu(x) = x * rcp(1.0 + exp2(-x * log2(e)))
;
; Fused replacement for separate gate_proj + up_proj + k_swiglu_muse:
; - expert_gu_out (256 KiB) is never written to or read back from memory
; - Eliminates 2 PM4 dispatches + 2 barrier waits per MoE layer (120 across 60 layers)
; - A + As are loaded once and shared across gate and up WMMAs
;
; Preserves verified gfx1250 MXFP4 WMMA layouts:
; - [blk0, blk2, blk1, blk3] byte-1 <-> byte-2 swap via single-op V_PERM_B32
; - 2-stage double-buffered K-loop (Bank 0: v[8:34], Bank 1: v[36:62])
; - Dual accumulators in VGPRs: gate_acc = v[64:71], up_acc = v[72:79] (80 VGPRs)
; - Contiguous C/D output row layout (lanes 0..15 -> rows 0..7, 16..31 -> rows 8..15)
;
; Kernarg (96B):
; +0x00: u64 C_base (f32[8, M, N] act_out)
; +0x08: u64 A_base (u8[M, K/2] shared expert input)
; +0x10: u64 As_base (u8[M, K/32] shared expert input scales)
; +0x18: u64 Wg_base (u8[E_local, N, K/2] gate weights)
; +0x20: u64 Wgs_base (u8[E_local, N, K/32] gate scales)
; +0x28: u64 Wu_base (u8[E_local, N, K/2] up weights)
; +0x30: u64 Wus_base (u8[E_local, N, K/32] up scales)
; +0x38: u64 local_ids (i32[8]; < 0 means remote expert -> early exit)
; +0x40: u32 M (1..16, e.g. B=1 or B=8)
; +0x44: u32 N (multiple of 16, e.g. 4096)
; +0x48: u32 K (multiple of 128, e.g. 4096)
; +0x4C: u32 W_exp_stride (bytes/expert for Wg & Wu, e.g. N*(K/2))
; +0x50: u32 Ws_exp_stride (bytes/expert for Wgs & Wus, e.g. N*(K/32))
; +0x54: u32 _pad0
; +0x58: u64 _pad1
; Launch: block_x = 32, grid_x = 8 * (N / 16) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 96, 0, 80, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=C, s[6:7]=A, s[8:9]=As, s[10:11]=Wg
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Wgs, s[14:15]=Wu, s[16:17]=Wus, s[18:19]=local_ids
    R4_S_LOAD_B256       20, 0, 64                  ; s20=M, s21=N, s22=K, s23=W_stride, s24=Ws_stride, s25..27=pad
    R4_S_WAIT_KMCNT      0

    ; tiles_n = N >> 4
    R4_S_LSHR_B32        26, 21, R_IMM(4)           ; s26 = tiles_n

    ; Decompose tgid -> (slot = s27, n_tile = s28)
    R4_S_MOV_B32         27, R_IMM(0)               ; s27 = slot = 0
    R4_S_MOV_B32         28, 2                      ; s28 = rem = tgid
.div_lp:
    R4_S_CMP_LT_U32      28, 26
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      28, 28, 26
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Guard slot < 32 (supports B=1 8-slot and B=8 32-slot deduplicated grids)
    R4_S_CMP_LT_U32      27, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Load e_local = local_ids[slot] (s32)
    R4_S_LSHL_B32        29, 27, R_IMM(2)           ; s29 = slot * 4
    R4_S_ADD_CO_U32      18, 18, 29
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B32        30, 18, 0                  ; s30 = e_local
    R4_S_WAIT_KMCNT      0

    ; Early-exit if remote expert (e_local < 0, sign bit 31 set)
    R4_S_LSHR_B32        31, 30, R_IMM(31)
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; n_base = n_tile * 16; guard n_base < N
    R4_S_LSHL_B32        29, 28, R_IMM(4)           ; s29 = n_base
    R4_S_CMP_LT_U32      29, 21
    R4_S_CBRANCH_SCC1    .n_ok
    R4_S_ENDPGM
.n_ok:

    ; Advance C_ptr += slot * M * N * 4
    R4_S_MUL_I32         31, 20, 21                 ; M * N
    R4_S_LSHL_B32        31, 31, R_IMM(2)           ; M * N * 4
    R4_S_MUL_I32         31, 31, 27                 ; slot * M * N * 4
    R4_S_ADD_CO_U32      4, 4, 31
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Row strides: d_row_bytes = K/2 (s32), s_row_bytes = K/32 (s33)
    R4_S_LSHR_B32        32, 22, R_IMM(1)           ; s32 = K / 2
    R4_S_LSHR_B32        33, 22, R_IMM(5)           ; s33 = K / 32

    ; Compute expert + tile byte offset for Wg & Wu:
    ; w_off_exp = e_local * W_exp_stride, w_off_n = n_base * d_row_bytes
    R4_S_MUL_I32         31, 30, 23                 ; e_local * W_exp_stride
    R4_S_MUL_I32         37, 29, 32                 ; n_base * d_row_bytes

    ; Advance Wg_ptr
    R4_S_ADD_CO_U32      10, 10, 31
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 37
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Advance Wu_ptr
    R4_S_ADD_CO_U32      14, 14, 31
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 37
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Compute expert + tile byte offset for Wgs & Wus:
    R4_S_MUL_I32         31, 30, 24                 ; e_local * Ws_exp_stride
    R4_S_MUL_I32         37, 29, 33                 ; n_base * s_row_bytes

    ; Advance Wgs_ptr
    R4_S_ADD_CO_U32      12, 12, 31
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 37
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Advance Wus_ptr
    R4_S_ADD_CO_U32      16, 16, 31
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 37
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    ; Lane decomposition
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane_half (0..1)

    ; Clamp local row indices to [0, M-1] and [0, N-n_base-1] for safe loads
    R4_S_SUB_CO_U32      37, 20, R_IMM(1)           ; s37 = M - 1
    R4_V_MOV_B32_E32     7, 37
    R4_V_CMP_LT_U32_E32  37, 1
    R4_V_CNDMASK_B32_E32 3, R_VSRC(1), 7            ; v3 = clamped m_local (tmp)

    R4_S_SUB_CO_U32      38, 21, 29
    R4_S_SUB_CO_U32      38, 38, R_IMM(1)           ; s38 = N - n_base - 1
    R4_V_MOV_B32_E32     7, 38
    R4_V_CMP_LT_U32_E32  38, 1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 7            ; v5 = clamped n_local (tmp)

    ; Per-lane byte offsets:
    ; v3 = A data off, v4 = As scale off, v5 = Wg/Wu data off, v6 = Wgs/Wus scale off
    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32 (64 FP4 = 32B)
    R4_V_MUL_LO_U32      4, R_VSRC(3), 33           ; v4 = As byte offset
    R4_V_MUL_LO_U32      3, R_VSRC(3), 32
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; v3 = A data byte offset

    R4_V_MUL_LO_U32      6, R_VSRC(5), 33           ; v6 = Wgs/Wus byte offset
    R4_V_MUL_LO_U32      5, R_VSRC(5), 32
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 7            ; v5 = Wg/Wu data byte offset

    ; Zero 16 F32 WMMA accumulators: gate_acc v[64:71], up_acc v[72:79]
    %assign _r 64
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; 2-stage software-pipelined K-loop (n_k_iters = K / 128)
    R4_S_LSHR_B32        34, 22, R_IMM(7)           ; s34 = n_k_iters
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_MOV_B32         35, R_IMM(64)              ; s35 = 64B data stride per K=128
    R4_S_MOV_B32         36, R_IMM(4)               ; s36 = 4B MXFP4 scale stride per K=128
    ; V_PERM_B32 selector for [blk0, blk1, blk2, blk3] -> [blk0, blk2, blk1, blk3]
    R4_S_MOV_B32_LIT     41, 0x03010200

    ; Prologue: preload tile 0 into Bank 0 (v[8:31], v32, v33, v34) — 9 global loads
    R4_GLOBAL_LOAD_B128  8,  3, 6,  0               ; A[0..15]
    R4_GLOBAL_LOAD_B128  12, 3, 6,  16              ; A[16..31]
    R4_GLOBAL_LOAD_B128  16, 5, 10, 0               ; Wg[0..15]
    R4_GLOBAL_LOAD_B128  20, 5, 10, 16              ; Wg[16..31]
    R4_GLOBAL_LOAD_B128  24, 5, 14, 0               ; Wu[0..15]
    R4_GLOBAL_LOAD_B128  28, 5, 14, 16              ; Wu[16..31]
    R4_GLOBAL_LOAD_B32   32, 4, 8,  0               ; As
    R4_GLOBAL_LOAD_B32   33, 6, 12, 0               ; Wgs
    R4_GLOBAL_LOAD_B32   34, 6, 16, 0               ; Wus
    R4_S_ADD_CO_U32      6,  6,  35
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 35
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 35
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  36
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 36
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_SUB_CO_U32      34, 34, R_IMM(1)           ; s34 = remaining tiles to load

.k_lp2:
    R4_S_CMP_GE_U32      34, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail

    ; ---- Stage A: preload into Bank 1 (v[36:59], v60..62), consume Bank 0 ----
    R4_GLOBAL_LOAD_B128  36, 3, 6,  0
    R4_GLOBAL_LOAD_B128  40, 3, 6,  16
    R4_GLOBAL_LOAD_B128  44, 5, 10, 0
    R4_GLOBAL_LOAD_B128  48, 5, 10, 16
    R4_GLOBAL_LOAD_B128  52, 5, 14, 0
    R4_GLOBAL_LOAD_B128  56, 5, 14, 16
    R4_GLOBAL_LOAD_B32   60, 4, 8,  0
    R4_GLOBAL_LOAD_B32   61, 6, 12, 0
    R4_GLOBAL_LOAD_B32   62, 6, 16, 0
    R4_S_ADD_CO_U32      6,  6,  35
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 35
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 35
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  36
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 36
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_S_WAIT_LOADCNT    9
    R4_V_PERM_B32        32, R_VSRC(32), R_VSRC(32), 41
    R4_V_PERM_B32        33, R_VSRC(33), R_VSRC(33), 41
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 41
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 8, 16, 64, 32, 33
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 8, 24, 72, 32, 34

    ; ---- Stage B: preload into Bank 0 (v[8:31], v32..34), consume Bank 1 ----
    R4_GLOBAL_LOAD_B128  8,  3, 6,  0
    R4_GLOBAL_LOAD_B128  12, 3, 6,  16
    R4_GLOBAL_LOAD_B128  16, 5, 10, 0
    R4_GLOBAL_LOAD_B128  20, 5, 10, 16
    R4_GLOBAL_LOAD_B128  24, 5, 14, 0
    R4_GLOBAL_LOAD_B128  28, 5, 14, 16
    R4_GLOBAL_LOAD_B32   32, 4, 8,  0
    R4_GLOBAL_LOAD_B32   33, 6, 12, 0
    R4_GLOBAL_LOAD_B32   34, 6, 16, 0
    R4_S_ADD_CO_U32      6,  6,  35
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 35
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 35
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  36
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 36
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_S_WAIT_LOADCNT    9
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 41
    R4_V_PERM_B32        61, R_VSRC(61), R_VSRC(61), 41
    R4_V_PERM_B32        62, R_VSRC(62), R_VSRC(62), 41
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 44, 64, 60, 61
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 52, 72, 60, 62

    R4_S_SUB_CO_U32      34, 34, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail:
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_epilogue

    ; rem == 1: preload final tile into Bank 1, consume Bank 0, then Bank 1
    R4_GLOBAL_LOAD_B128  36, 3, 6,  0
    R4_GLOBAL_LOAD_B128  40, 3, 6,  16
    R4_GLOBAL_LOAD_B128  44, 5, 10, 0
    R4_GLOBAL_LOAD_B128  48, 5, 10, 16
    R4_GLOBAL_LOAD_B128  52, 5, 14, 0
    R4_GLOBAL_LOAD_B128  56, 5, 14, 16
    R4_GLOBAL_LOAD_B32   60, 4, 8,  0
    R4_GLOBAL_LOAD_B32   61, 6, 12, 0
    R4_GLOBAL_LOAD_B32   62, 6, 16, 0

    R4_S_WAIT_LOADCNT    9
    R4_V_PERM_B32        32, R_VSRC(32), R_VSRC(32), 41
    R4_V_PERM_B32        33, R_VSRC(33), R_VSRC(33), 41
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 41
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 8, 16, 64, 32, 33
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 8, 24, 72, 32, 34

    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 41
    R4_V_PERM_B32        61, R_VSRC(61), R_VSRC(61), 41
    R4_V_PERM_B32        62, R_VSRC(62), R_VSRC(62), 41
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 44, 64, 60, 61
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 52, 72, 60, 62
    R4_S_BRANCH          .k_done

.k_epilogue:
    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        32, R_VSRC(32), R_VSRC(32), 41
    R4_V_PERM_B32        33, R_VSRC(33), R_VSRC(33), 41
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 41
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 8, 16, 64, 32, 33
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 8, 24, 72, 32, 34
.k_done:

    ; In-register SwiGLU + Store 16x16 F32 tile to act_out[slot, row, col]
    ; GFX1250 Wave32 16x16 layout: col = n_base + lane_row, row = 8*lane_half + i
    R4_V_ADD_NC_U32_E32  8, 29, 1                   ; v8 = col = n_base + lane_row
    R4_V_CMP_GT_U32_E32  21, 8                      ; vcc = (N > col)
    R4_S_AND_SAVEEXEC_B32 39, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_MOV_B32_LIT     42, 0xBFB8AA3B             ; s42 = -log2(e) = -1.44269504f
    R4_V_LSHLREV_B32_E32 9, R_IMM(3), 2             ; v9 = row0 = 8 * lane_half
    R4_S_LSHL_B32        38, 21, R_IMM(2)           ; s38 = N * 4 (1-row byte stride)

    ; Base byte offset for row0: (row0 * N + col) * 4
    R4_V_MUL_LO_U32      10, R_VSRC(9), 21
    R4_V_ADD_NC_U32_E32  10, R_VSRC(10), 8
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10           ; v10 = byte offset of C[row0, col]

    ; Compute silu(gate_acc[i]) * up_acc[i] and store for i = 0..7
    %assign _i 0
    %rep 8
    R4_V_CMP_GT_U32_E32  20, 9                      ; vcc = (M > row)
    R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_%[_i]
    R4_V_MUL_F32_E32     7, 42, (64 + _i)           ; v7 = -gate * log2(e)
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; v7 = exp(-gate)
    R4_V_ADD_F32_E32     7, R_F1, 7                 ; v7 = 1.0 + exp(-gate)
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; v7 = sigmoid(gate)
    R4_V_MUL_F32_E32     7, R_VSRC(64 + _i), 7      ; v7 = silu(gate)
    R4_V_MUL_F32_E32     7, R_VSRC(7), (72 + _i)    ; v7 = silu(gate) * up
    R4_GLOBAL_STORE_B32  10, 7, 4, 0
.skip_st_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_V_ADD_NC_U32_E32  9, R_IMM(1), 9
    R4_V_ADD_NC_U32_E32  10, 38, 10
    %assign _i _i + 1
    %endrep

    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
