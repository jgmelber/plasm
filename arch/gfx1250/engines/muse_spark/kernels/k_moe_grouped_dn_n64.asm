; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_dn_n64.asm
; 4-Wave N_TILE=64 Barrier-Free Grouped MoE MXFP4 down_proj WMMA Kernel
;
; Computes ALL active local routed experts (slot = 0..31) in a SINGLE PM4
; dispatch with 4 Wave32s/WG (block_x = 128, N_TILE = 64):
; C[slot, m, n] = A[slot, m, :] * W[e_local, n, :]^T
;
; Architecture:
; - 4 Wave32s/WG (block_x = 128), N_TILE = 64 (4 x 16-col Wave32s)
; - ZERO barriers in the K-loop: A_fp4[M<=16, K/2] (<=16 KiB/slot) broadcasts
; from L1 cache across the 4 co-scheduled waves on the same CU with full
; 2-stage double-buffered prefetching (64 VGPRs/wave, 0 LDS) — zero
; cross-wave HBM4 stall coupling!
; - Active-expert early exit: reads e_local = local_ids[slot]; if < 0,
; all 4 waves immediately R4_S_ENDPGM.
;
; Kernarg (80B — identical layout to k_moe_grouped_mxfp4.asm):
; +0x00: u64 C_base (f32[num_slots, M, N])
; +0x08: u64 A_base (u8[M, K/2] or u8[num_slots, M, K/2])
; +0x10: u64 As_base (u8[M, K/32] or u8[num_slots, M, K/32])
; +0x18: u64 W_base (u8[E_local, N, K/2])
; +0x20: u64 Ws_base (u8[E_local, N, K/32])
; +0x28: u64 local_ids (i32[num_slots]; < 0 -> early exit)
; +0x30: u32 M (1..16, e.g. B=1 or B=8)
; +0x34: u32 N (multiple of 64, e.g. 4096)
; +0x38: u32 K (multiple of 128, e.g. 4096)
; +0x3C: u32 A_exp_stride (0 for shared input, M*(K/2) for per-slot input)
; +0x40: u32 As_exp_stride (0 for shared input, M*(K/32) for per-slot input)
; +0x44: u32 W_exp_stride (N*(K/2) bytes/expert)
; +0x48: u32 Ws_exp_stride (N*(K/32) bytes/expert)
; +0x4C: u32 _pad
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = num_slots * (N / 64) * 128
; lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 80, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=C, s[6:7]=A, s[8:9]=As, s[10:11]=W
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Ws, s[14:15]=local_ids, s16=M, s17=N, s18=K, s19=A_stride
    R4_S_LOAD_B128       20, 0, 64                  ; s20=As_stride, s21=W_stride, s22=Ws_stride, s23=_pad
    R4_S_WAIT_KMCNT      0

    ; wg_tiles_n = N >> 6
    R4_S_LSHR_B32        24, 17, R_IMM(6)           ; s24 = wg_tiles_n

    ; Decompose tgid -> (slot = s25, wg_n = s26)
    R4_S_MOV_B32         25, R_IMM(0)               ; s25 = slot = 0
    R4_S_MOV_B32         26, 2                      ; s26 = rem = tgid
.div_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      26, 26, 24
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Guard slot < 32
    R4_S_CMP_LT_U32      25, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Load e_local = local_ids[slot] (s32)
    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0                  ; s28 = e_local
    R4_S_WAIT_KMCNT      0

    ; Active-expert early exit if e_local < 0
    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; wg_n_base = wg_n * 64; guard wg_n_base < N
    R4_S_LSHL_B32        27, 26, R_IMM(6)           ; s27 = wg_n_base
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC1    .wgn_ok
    R4_S_ENDPGM
.wgn_ok:

    ; Wave & lane decomposition from v0 = tid (0..127)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4

    ; Per-wave column base: n_base = wg_n_base + wave_id * 16
    R4_S_LSHL_B32        30, 29, R_IMM(4)
    R4_S_ADD_CO_U32      27, 27, 30                 ; s27 = n_base

    ; Advance C_ptr += slot * M * N * 4
    R4_S_MUL_I32         30, 16, 17
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_MUL_I32         30, 30, 25
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr += slot * A_exp_stride, As_ptr += slot * As_exp_stride
    R4_S_MUL_I32         30, 25, 19
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         30, 25, 20
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Row strides: d_row_bytes = K/2 (s30), s_row_bytes = K/32 (s31)
    R4_S_LSHR_B32        30, 18, R_IMM(1)           ; s30 = K / 2
    R4_S_LSHR_B32        31, 18, R_IMM(5)           ; s31 = K / 32

    ; Advance W_ptr += e_local * W_exp_stride + n_base * d_row_bytes
    R4_S_MUL_I32         32, 28, 21
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         32, 27, 30
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Advance Ws_ptr += e_local * Ws_exp_stride + n_base * s_row_bytes
    R4_S_MUL_I32         32, 28, 22
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_MUL_I32         32, 27, 31
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Per-lane byte offsets for A data (v3), W data (v7), As (v6), Ws (v34)
    R4_S_SUB_CO_U32      33, 16, R_IMM(1)           ; s33 = M - 1
    R4_V_MOV_B32_E32     33, 33
    R4_V_CMP_LT_U32_E32  33, 1
    R4_V_CNDMASK_B32_E32 32, R_VSRC(1), 33          ; v32 = clamped m_local

    R4_V_LSHLREV_B32_E32 35, R_IMM(5), 2            ; v35 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(32), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 35           ; v3 = A data byte offset
    R4_V_MUL_LO_U32      7, R_VSRC(1), 30
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 35           ; v7 = W data byte offset

    R4_V_MUL_LO_U32      6, R_VSRC(32), 31          ; v6 = As byte offset
    R4_V_MUL_LO_U32      34, R_VSRC(1), 31          ; v34 = Ws byte offset

    ; Zero 8 F32 WMMA accumulators v[24:31]
    %assign _r 24
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; 2-stage software-pipelined K-loop (n_k_iters = K / 128), ZERO barriers!
    R4_S_LSHR_B32        32, 18, R_IMM(7)           ; s32 = n_k_iters
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_MOV_B32         34, R_IMM(64)              ; s34 = 64B data stride
    R4_S_MOV_B32         35, R_IMM(4)               ; s35 = 4B scale stride
    R4_S_MOV_B32_LIT     39, 0x03010200             ; V_PERM_B32 [blk0, blk2, blk1, blk3]

    ; Prologue: preload tile 0 into Bank 0 (v[8:23], v4, v5)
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
    R4_S_SUB_CO_U32      32, 32, R_IMM(1)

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

    ; Store 16x16 F32 tile to C_ptr[row, col]
    R4_V_ADD_NC_U32_E32  35, 27, 1                  ; v35 = col = n_base + lane_row
    R4_V_CMP_GT_U32_E32  17, 35
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 36, R_IMM(3), 2            ; v36 = row0 = 8 * lane_half
    R4_S_LSHL_B32        36, 17, R_IMM(2)           ; s36 = N * 4 (1-row byte stride)

    R4_V_MUL_LO_U32      37, R_VSRC(36), 17
    R4_V_ADD_NC_U32_E32  37, R_VSRC(37), 35
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 37           ; v37 = byte offset of C[row0, col]

    %assign _i 0
    %rep 8
    R4_V_CMP_GT_U32_E32  16, 36                     ; vcc = (M > row)
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_%[_i]
    R4_GLOBAL_STORE_B32  37, (24 + _i), 4, 0
.skip_st_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_V_ADD_NC_U32_E32  36, R_IMM(1), 36
    R4_V_ADD_NC_U32_E32  37, 36, 37
    %assign _i _i + 1
    %endrep

    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
