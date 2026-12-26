; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dspark_fc_bf16.asm - BF16xBF16 WMMA GEMM (DSpark fc & TP4 lm_head)
;
; Computes Y[m, n] = sum_{k=0}^{K-1} X[m, k] * W[n, k]
;   - X: BF16 [M, K] row-major (stride x_stride_b)
;   - W: BF16 [N, K] row-major (stride w_stride_b = K * 2, or arbitrary >= K*2)
;   - Y: BF16 [M, N] (flags == 0, e.g. DSpark fc) OR FP32 [M, N] (flags == 1, e.g. lm_head)
;   - Handles any M >= 1, any N >= 1, and any K multiple of 32 (K >= 32).
;   - Zero LDS, zero barriers: 4 waves (block_x = 128) compute M_TILE=16 x N_TILE=64
;     (each wave handles 16 output columns x 16 rows).
;   - Double-buffered A (v[48:55] / v[64:71]) and B (v[56:63] / v[72:79]) across
;     K-steps + explicit G1250_WMMA_WAIT_VALU_BF16 (4x v_nop) before epilogue.
;   - Bit-exact invariant across M and safe for non-multiple-of-64 N (e.g. 50016).
;
; Kernarg (64 B):
;   +0x00: u64 y_ptr          (BF16 or FP32 [M, N])
;   +0x08: u64 w_ptr          (BF16 [N, K])
;   +0x10: u64 x_ptr          (BF16 [M, K])
;   +0x18: u32 M              (rows, >= 1)
;   +0x1C: u32 N              (output cols, >= 1)
;   +0x20: u32 K              (inner dim, multiple of 32, >= 32)
;   +0x24: u32 y_stride_b     (bytes between Y rows)
;   +0x28: u32 w_stride_b     (bytes between W rows, usually K * 2)
;   +0x2C: u32 x_stride_b     (bytes between X rows, usually K * 2)
;   +0x30: u32 flags          (bit 0: 0 = BF16 output, 1 = FP32 output;
;                              bit 1 [-DMM_T4_PAGED]: 1 = x_ptr is u64 x_row_ptrs[M])
;   +0x34: u32 reserved
;   +0x38: u64 reserved2
;
; Launch: block_x = 128 (4 waves), grid_x = ceil(N / 64) * ceil(M / 16) * 128
;   (tgid = n_tile * n_mtiles + m_tile), lds_bytes = 0, vgprs = 88
; ============================================================================
bits 64
%include "dspark_common.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 88, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    ; Load kernargs:
    ;   s[4:5]=y, s[6:7]=w, s[8:9]=x
    ;   s10=M, s11=N, s12=K, s13=y_stride_b, s14=w_stride_b, s15=x_stride_b, s16=flags
    R4_S_LOAD_B256       4,  0, 0                   ; s[4..11]
    R4_S_LOAD_B256       12, 0, 32                  ; s[12..19]
    R4_S_WAIT_KMCNT      0

    ; n_mtiles = (M + 15) >> 4, n_ntiles = (N + 63) >> 6
    R4_S_ADD_CO_U32      20, 10, R_IMM(15)
    R4_S_LSHR_B32        20, 20, R_IMM(4)           ; s20 = n_mtiles
    R4_S_ADD_CO_U32      21, 11, R_IMM(63)
    R4_S_LSHR_B32        21, 21, R_IMM(6)           ; s21 = n_ntiles

    ; tgid -> s22 = n_tile, s23 = m_tile
    DSPARK_UDIV_MOD         2, 20, 22, 23, 24, 2, 3
    R4_S_CMP_LT_U32      22, 21
    R4_S_CBRANCH_SCC1    .tile_ok
    R4_S_ENDPGM
.tile_ok:

    ; Tile bases:
    ;   s24 = m_base = m_tile * 16
    ;   s25 = n_base = n_tile * 64
    R4_S_LSHL_B32        24, 23, R_IMM(4)
    R4_S_LSHL_B32        25, 22, R_IMM(6)

    ; Wave ID (0..3) and lane coordinates:
    ;   s26 = wave_id = tid >> 5
    ;   v1  = lane = tid & 31
    ;   v2  = l_col = tid & 15   (row index for A, col index for B and D)
    ;   v3  = l_half = (tid >> 4) & 1
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 1                    ; s26 = wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_AND_B32_E32     2, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 1

    ; Wave column base: s27 = n_base + wave_id * 16
    R4_S_LSHL_B32        28, 26, R_IMM(4)
    R4_S_ADD_CO_U32      27, 25, 28
    R4_S_CMP_LT_U32      27, 11
    R4_S_CBRANCH_SCC1    .wave_active
    R4_S_ENDPGM
.wave_active:

    ; Advance global base pointers to tile origin (full 64-bit math, safe past 4 GiB):
    ;   w (s[6:7]) += (u64)wave_n_base * w_stride_b
    ;   y (s[4:5]) += (u64)m_base * y_stride_b
    DSPARK_ADD_MUL_U64      6, 27, 14, 28, 29
    DSPARK_ADD_MUL_U64      4, 24, 13, 28, 29

    ; Per-lane byte offsets within the 16x32 A and 16x32 B tiles:
    ;   v5 = l_col * w_stride_b + l_half * 32   (B byte offset, 16 BF16 = 32 B)
    ;   v6 = m_base + l_col                     (global row for A bounds check)
    ;   v7 = wave_n_base + l_col                (global col for B bounds check)
    R4_V_LSHLREV_B32_E32 8, R_IMM(5), 3             ; v8 = l_half * 32
    R4_V_MUL_LO_U32      5, R_VSRC(2), 14
    R4_V_ADD_NC_U32_E32  5, R_VSRC(8), 5
    R4_V_ADD_NC_U32_E32  6, 24, 2
    R4_V_ADD_NC_U32_E32  7, 27, 2

    ; Precompute active lane masks for A (v6 < M) and B (v7 < N) in s30 and s31
    ; Use v_cmp_gt_u32(M, v6) => M > v6 <=> v6 < M
    R4_V_CMP_GT_U32_E32  10, 6
    R4_S_MOV_B32         30, S_VCC_LO               ; s30 = mask_a (v6 < M)
    R4_V_CMP_GT_U32_E32  11, 7
    R4_S_MOV_B32         31, S_VCC_LO               ; s31 = mask_b (v7 < N)

    ; Zero WMMA accumulator v[32:39]
    %assign i 0
    %rep 8
        R4_V_MOV_B32_E32 32+i, R_IMM(0)
        %assign i i+1
    %endrep

    ; Zero A/B staging buffers v[48:79] so out-of-bounds lanes stay cleanly 0
    %assign i 0
    %rep 32
        R4_V_MOV_B32_E32 48+i, R_IMM(0)
        %assign i i+1
    %endrep

    ; Loop count: s32 = K >> 5 (number of K=32 tiles, >= 1)
    R4_S_LSHR_B32        32, 12, R_IMM(5)
    R4_S_MOV_B32         33, R_IMM(0)               ; s33 = parity (0 -> buf0 v[48:63], 1 -> buf1 v[64:79])

%ifdef MM_T4_PAGED
    R4_S_AND_B32         35, 16, R_IMM(2)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .init_indirect
%endif

    ; Contiguous A base and per-lane byte offset:
    ;   x (s[8:9]) += (u64)m_base * x_stride_b
    ;   v4 = l_col * x_stride_b + l_half * 32
    DSPARK_ADD_MUL_U64      8, 24, 15, 28, 29
    R4_V_MUL_LO_U32      4, R_VSRC(2), 15
    R4_V_ADD_NC_U32_E32  4, R_VSRC(8), 4

.k_lp:
    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k_odd

    ; Even K-step: load A -> v[48:55], B -> v[56:63], WMMA
    R4_S_AND_SAVEEXEC_B32 34, 30
    R4_GLOBAL_LOAD_B128  48, 4, 8, 0
    R4_GLOBAL_LOAD_B128  52, 4, 8, 16
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_AND_SAVEEXEC_B32 34, 31
    R4_GLOBAL_LOAD_B128  56, 5, 6, 0
    R4_GLOBAL_LOAD_B128  60, 5, 6, 16
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_WAIT_LOADCNT    0
    G1250_V_WMMA_F32_16X16X32_BF16 32, 48, 56, 32
    R4_S_MOV_B32         33, R_IMM(1)
    R4_S_BRANCH          .k_next

.k_odd:
    ; Odd K-step: load A -> v[64:71], B -> v[72:79], WMMA
    R4_S_AND_SAVEEXEC_B32 34, 30
    R4_GLOBAL_LOAD_B128  64, 4, 8, 0
    R4_GLOBAL_LOAD_B128  68, 4, 8, 16
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_AND_SAVEEXEC_B32 34, 31
    R4_GLOBAL_LOAD_B128  72, 5, 6, 0
    R4_GLOBAL_LOAD_B128  76, 5, 6, 16
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_WAIT_LOADCNT    0
    G1250_V_WMMA_F32_16X16X32_BF16 32, 64, 72, 32
    R4_S_MOV_B32         33, R_IMM(0)

.k_next:
    DSPARK_ADD_U64_U32      8, R_IMM(64)               ; x += 32 BF16 = 64 B
    DSPARK_ADD_U64_U32      6, R_IMM(64)               ; w += 32 BF16 = 64 B
    R4_S_SUB_CO_U32      32, 32, R_IMM(1)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k_lp
%ifdef MM_T4_PAGED
    R4_S_BRANCH          .k_done

.init_indirect:
    ; Indirect per-row 64-bit input pointers: v[14:15] = x_row_ptrs[v6] + l_half * 32
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 34, 30
    R4_V_LSHLREV_B32_E32 16, R_IMM(3), 6            ; v16 = global_row * 8
    R4_GLOBAL_LOAD_B64   14, 16, 8, 0               ; v[14:15] = x_row_ptrs[global_row]
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_NC_U32_E32  14, R_VSRC(8), 14
    R4_V_ADD_NC_U32_E32  16, R_IMM(1), 15
    DSPARK_V_CMP_LT_U32_E32 R_VSRC(14), 8              ; carry iff lo_new < l_half*32
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 16
    R4_S_MOV_B32         S_EXEC_LO, 34

.k_lp_ind:
    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k_odd_ind

    R4_S_AND_SAVEEXEC_B32 34, 30
    R4_GLOBAL_LOAD_B128  48, 14, S_NULL, 0
    R4_GLOBAL_LOAD_B128  52, 14, S_NULL, 16
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_AND_SAVEEXEC_B32 34, 31
    R4_GLOBAL_LOAD_B128  56, 5, 6, 0
    R4_GLOBAL_LOAD_B128  60, 5, 6, 16
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_WAIT_LOADCNT    0
    G1250_V_WMMA_F32_16X16X32_BF16 32, 48, 56, 32
    R4_S_MOV_B32         33, R_IMM(1)
    R4_S_BRANCH          .k_next_ind

.k_odd_ind:
    R4_S_AND_SAVEEXEC_B32 34, 30
    R4_GLOBAL_LOAD_B128  64, 14, S_NULL, 0
    R4_GLOBAL_LOAD_B128  68, 14, S_NULL, 16
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_AND_SAVEEXEC_B32 34, 31
    R4_GLOBAL_LOAD_B128  72, 5, 6, 0
    R4_GLOBAL_LOAD_B128  76, 5, 6, 16
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_WAIT_LOADCNT    0
    G1250_V_WMMA_F32_16X16X32_BF16 32, 64, 72, 32
    R4_S_MOV_B32         33, R_IMM(0)

.k_next_ind:
    R4_V_ADD_NC_U32_E32  14, R_IMM(64), 14          ; 64-bit v[14:15] += 64 B
    R4_V_ADD_NC_U32_E32  16, R_IMM(1), 15
    R4_V_CMP_GT_U32_E32  R_IMM(64), 14              ; carry iff lo_new < 64
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 16
    DSPARK_ADD_U64_U32      6, R_IMM(64)               ; w += 32 BF16 = 64 B
    R4_S_SUB_CO_U32      32, 32, R_IMM(1)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k_lp_ind

.k_done:
%endif

    ; Explicit BF16 WMMA -> dependent VALU hazard wait (4x v_nop)
    G1250_WMMA_WAIT_VALU_BF16

    ; Epilogue: lane L holds col = wave_n_base + l_col, rows = m_base + l_half*8 + (0..7)
    ; Restrict exec to valid columns (s31 = mask_b)
    R4_S_AND_SAVEEXEC_B32 34, 31

    ; Compute base row (v10 = l_half*8), global row (v11 = m_base + l_half*8),
    ; and base byte offset (v12 = v10 * y_stride_b + col_bytes)
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 3            ; l_half * 8
    R4_V_ADD_NC_U32_E32  11, 24, 10                 ; global row for i=0
    R4_V_MUL_LO_U32      12, R_VSRC(10), 13         ; row_in_tile * y_stride_b

    R4_S_AND_B32         35, 16, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_f32

    ; --- BF16 output store (flags & 1 == 0) ---
    ; Advance y += wave_n_base * 2; col byte offset = l_col * 2
    R4_S_LSHL_B32        36, 27, R_IMM(1)
    DSPARK_ADD_U64_U32      4, 36
    R4_V_LSHLREV_B32_E32 13, R_IMM(1), 2
    R4_V_ADD_NC_U32_E32  12, R_VSRC(13), 12

    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32  10, 11                 ; M > global_row
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        BF16_STORE1          12, (32+i), 4, 0
        R4_S_MOV_B32         S_EXEC_LO, 37
        %if i < 7
            R4_V_ADD_NC_U32_E32 11, R_IMM(1), 11
            R4_V_ADD_NC_U32_E32 12, 13, 12
        %endif
        %assign i i+1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.store_f32:
    ; --- FP32 output store (flags & 1 == 1, e.g. TP4 lm_head base_logits) ---
    ; Advance y += wave_n_base * 4; col byte offset = l_col * 4
    R4_S_LSHL_B32        36, 27, R_IMM(2)
    DSPARK_ADD_U64_U32      4, 36
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 2
    R4_V_ADD_NC_U32_E32  12, R_VSRC(13), 12

    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32  10, 11                 ; M > global_row
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_GLOBAL_STORE_B32  12, (32+i), 4, 0
        R4_S_MOV_B32         S_EXEC_LO, 37
        %if i < 7
            R4_V_ADD_NC_U32_E32 11, R_IMM(1), 11
            R4_V_ADD_NC_U32_E32 12, 13, 12
        %endif
        %assign i i+1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
