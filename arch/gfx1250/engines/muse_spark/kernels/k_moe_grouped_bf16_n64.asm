; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_bf16_n64.asm
; 4-Wave N_TILE=64 Barrier-Free Grouped MoE BF16 WMMA Kernel (L0 & L61)
;
; Computes ALL active local routed experts (slot = 0..31) in a SINGLE PM4
; dispatch with 4 Wave32s/WG (block_x = 128, N_TILE = 64):
; C[slot, m, n] = A[slot, m, :] * W[e_local, n, :]^T
;
; Eliminates host kfd_mgpu_sync_all + sequential expert dispatch loop on
; BF16 MoE layers (L0 & L61), enabling all 62 layers in a single GPU kick.
;
; Architecture:
; - 4 Wave32s/WG (block_x = 128), N_TILE = 64 (4 x 16-col Wave32s)
; - ZERO barriers in the K-loop: A_bf16[M<=16, K] (<=64 KiB/slot for M=8)
; broadcasts from L1/L2 cache across the 4 co-scheduled waves on the same
; CU with full 2-stage double-buffered prefetching (64 VGPRs/wave, 0 LDS).
; - Active-expert early exit: reads e_local = local_ids[slot]; if < 0,
; all 4 waves immediately R4_S_ENDPGM.
;
; Kernarg (64B):
; +0x00: u64 C_base (f32[num_slots, M, N])
; +0x08: u64 A_base (bf16[M, K] or bf16[num_slots, M, K])
; +0x10: u64 W_base (bf16[E_local, N, K])
; +0x18: u64 local_ids (i32[num_slots]; < 0 -> early exit)
; +0x20: u32 M (1..16, e.g. B=1 or B=8)
; +0x24: u32 N (multiple of 64, e.g. 4096)
; +0x28: u32 K (multiple of 32, e.g. 4096)
; +0x2C: u32 A_exp_stride (0 for gate/up_proj, M*K*2=65536 for down_proj)
; +0x30: u32 W_exp_stride (N*K*2 = 33554432 bytes/expert)
; +0x34: u32 _pad0
; +0x38: u64 _pad1
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = num_slots * (N / 64) * 128
; lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=C, s[6:7]=A, s[8:9]=W, s[10:11]=local_ids
    R4_S_LOAD_B256       12, 0, 32                  ; s12=M, s13=N, s14=K, s15=A_stride, s16=W_stride, s17..19=pad
    R4_S_WAIT_KMCNT      0

    ; wg_tiles_n = N >> 6
    R4_S_LSHR_B32        18, 13, R_IMM(6)           ; s18 = wg_tiles_n

    ; Decompose tgid -> (slot = s19, wg_n = s20)
    R4_S_MOV_B32         19, R_IMM(0)               ; s19 = slot = 0
    R4_S_MOV_B32         20, 2                      ; s20 = rem = tgid
.div_lp:
    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      20, 20, 18
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Guard slot < 32
    R4_S_CMP_LT_U32      19, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Load e_local = local_ids[slot] (s32)
    R4_S_LSHL_B32        21, 19, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B32        21, 10, 0                  ; s21 = e_local
    R4_S_WAIT_KMCNT      0

    ; Active-expert early exit if e_local < 0
    R4_S_LSHR_B32        22, 21, R_IMM(31)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; wg_n_base = wg_n * 64; guard wg_n_base < N
    R4_S_LSHL_B32        22, 20, R_IMM(6)           ; s22 = wg_n_base
    R4_S_CMP_LT_U32      22, 13
    R4_S_CBRANCH_SCC1    .wgn_ok
    R4_S_ENDPGM
.wgn_ok:

    ; Wave & lane decomposition from v0 = tid (0..127)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 23, 3                    ; s23 = wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4

    ; Per-wave column base: n_base = wg_n_base + wave_id * 16
    R4_S_LSHL_B32        24, 23, R_IMM(4)
    R4_S_ADD_CO_U32      22, 22, 24                 ; s22 = n_base

    ; Advance C_ptr += slot * M * N * 4
    R4_S_MUL_I32         24, 12, 13
    R4_S_LSHL_B32        24, 24, R_IMM(2)
    R4_S_MUL_I32         24, 24, 19
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr += slot * A_exp_stride
    R4_S_MUL_I32         24, 19, 15
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Row stride in bytes: d_row_bytes = K * 2 (BF16)
    R4_S_LSHL_B32        24, 14, R_IMM(1)           ; s24 = K * 2

    ; Advance W_ptr += e_local * W_exp_stride + n_base * d_row_bytes
    R4_S_MUL_I32         25, 21, 16
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MUL_I32         25, 22, 24
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Per-lane byte offsets for A (v3) and W (v7)
    R4_S_SUB_CO_U32      27, 12, R_IMM(1)           ; s27 = M - 1
    R4_V_MOV_B32_E32     33, 27
    R4_V_CMP_LT_U32_E32  27, 1
    R4_V_CNDMASK_B32_E32 32, R_VSRC(1), 33          ; v32 = clamped m_local

    R4_V_LSHLREV_B32_E32 34, R_IMM(5), 2            ; v34 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(32), 24
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 34           ; v3 = A byte offset
    R4_V_MUL_LO_U32      7, R_VSRC(1), 24
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 34           ; v7 = W byte offset

    ; Zero 8 F32 WMMA accumulators v[24:31]
    %assign _r 24
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; 2-stage software-pipelined K-loop (n_k_iters = K / 32), ZERO barriers!
    R4_S_LSHR_B32        25, 14, R_IMM(5)           ; s25 = n_k_iters
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_MOV_B32         26, R_IMM(64)              ; s26 = 64B K-step stride (32 BF16)

    ; Prologue: preload tile 0 into Bank 0 (A: v[8:15], W: v[16:23])
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_GLOBAL_LOAD_B128  16, 7, 8, 0
    R4_GLOBAL_LOAD_B128  20, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)

.k_lp2:
    R4_S_CMP_GE_U32      25, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail

    ; Stage A: preload into Bank 1 (A: v[40:47], W: v[48:55]), consume Bank 0
    R4_GLOBAL_LOAD_B128  40, 3, 6, 0
    R4_GLOBAL_LOAD_B128  44, 3, 6, 16
    R4_GLOBAL_LOAD_B128  48, 7, 8, 0
    R4_GLOBAL_LOAD_B128  52, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_WAIT_LOADCNT    4
    G1250_V_WMMA_F32_16X16X32_BF16 24, 8, 16, 24

    ; Stage B: preload into Bank 0 (A: v[8:15], W: v[16:23]), consume Bank 1
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_GLOBAL_LOAD_B128  16, 7, 8, 0
    R4_GLOBAL_LOAD_B128  20, 7, 8, 16
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_WAIT_LOADCNT    4
    G1250_V_WMMA_F32_16X16X32_BF16 24, 40, 48, 24

    R4_S_SUB_CO_U32      25, 25, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail:
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_epilogue

    ; rem == 1: preload final tile into Bank 1, consume Bank 0, then consume Bank 1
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

    ; Store 16x16 F32 tile to C_ptr[row, col]
    R4_V_ADD_NC_U32_E32  35, 22, 1                  ; v35 = col = n_base + lane_row
    R4_V_CMP_GT_U32_E32  13, 35
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 36, R_IMM(3), 2            ; v36 = row0 = 8 * lane_half
    R4_S_LSHL_B32        27, 13, R_IMM(2)           ; s27 = N * 4 (1-row byte stride)

    R4_V_MUL_LO_U32      37, R_VSRC(36), 13
    R4_V_ADD_NC_U32_E32  37, R_VSRC(37), 35
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 37           ; v37 = byte offset of C[row0, col]

    %assign _i 0
    %rep 8
    R4_V_CMP_GT_U32_E32  12, 36                     ; vcc = (M > row)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_%[_i]
    R4_GLOBAL_STORE_B32  37, (24 + _i), 4, 0
.skip_st_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_ADD_NC_U32_E32  36, R_IMM(1), 36
    R4_V_ADD_NC_U32_E32  37, 27, 37
    %assign _i _i + 1
    %endrep

    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
