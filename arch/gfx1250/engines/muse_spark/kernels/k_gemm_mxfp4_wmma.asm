; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gemm_mxfp4_wmma.asm - gfx1250-strict FP4 WMMA GEMM
;
; Hardware `v_wmma_scale_f32_16x16x128_f8f6f4` (16x16x128 Wave32 WMMA) kernel
; for OCP MXFP4 (e8m0 g32) & NVFP4 (e4m3 g16) MoE / B=8 DFlash2 verify GEMM:
; C[M, N] = global_scale * (A_fp4[M, K] * B_fp4[N, K]^T)
;
; 1 Wave32 (block_x=32) computes one 16x16 output tile (tile_m, tile_n):
; - lane_row = tid & 15 (0..15)
; - lane_half = tid >> 4 (0..1, selects K-half 0..63 vs 64..127)
; - Each lane loads 64 FP4 elems (32 B = 2 x GLOBAL_LOAD_B128) for A and B
; - Scale registers v4 (A) & v5 (B) load 4 scale bytes per K=128 tile
; - Native 128-bit G1250_V_WMMA_SCALE_F32_16X16X128_FP4 accumulates v[24:31]
; - Clamped loads & predicated stores handle unpadded M (e.g. B=8 verify)
;
; Kernarg (64B):
; +0x00: u64 C_out (f32[M, N])
; +0x08: u64 A_fp4 (u8[M, K/2])
; +0x10: u64 B_fp4 (u8[N, K/2])
; +0x18: u64 SA_ptr (u8[M, K/32] MXFP4 or u8[M, K/16] NVFP4)
; +0x20: u64 SB_ptr (u8[N, K/32] MXFP4 or u8[N, K/16] NVFP4)
; +0x28: u32 M (1..inf, e.g. B=8 for DFlash2 verify)
; +0x2C: u32 N (e.g. 4096 or 8192)
; +0x30: u32 K (multiple of 128, e.g. 4096)
; +0x34: u32 quant_type (1 = MXFP4 e8m0 g32, 2 = NVFP4 e4m3 g16)
; +0x38: f32 global_scale (1.0f for MXFP4, gs_A*gs_B for NVFP4)
; +0x3C: u32 _pad
; Launch: block_x = 32, grid_x = ((M+15)/16) * ((N+15)/16) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s[10:11]=SA
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=SB, s14=M, s15=N, s16=K, s17=quant, s18=gscale
    R4_S_WAIT_KMCNT      0

    ; tiles_n = (N + 15) >> 4
    R4_S_ADD_CO_U32      20, 15, R_IMM(15)
    R4_S_LSHR_B32        20, 20, R_IMM(4)           ; s20 = tiles_n

    ; Decompose tgid -> (tile_m = s21, tile_n = s22)
    R4_S_MOV_B32         21, R_IMM(0)
    R4_S_MOV_B32         22, 2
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

    ; Scale layout: MXFP4 (g32 -> K/32 bytes/row, step 4B/K128, all 4 bytes in lane 0..15)
    ; NVFP4 (g16 -> K/16 bytes/row, step 8B/K128, half1 at +4B)
    R4_S_LSHR_B32        25, 16, R_IMM(5)           ; s25 = s_row_bytes (MXFP4: K/32)
    R4_S_MOV_B32         26, R_IMM(4)               ; s26 = s_k_step (MXFP4: 4B)
    R4_S_MOV_B32         28, R_IMM(0)               ; s28 = s_half_mask (0 for MXFP4: 4x e8m0 in v4/v5)
    R4_S_CMP_EQ_U32      17, R_IMM(2)
    R4_S_CBRANCH_SCC0    .quant_ready
    R4_S_LSHR_B32        25, 16, R_IMM(4)           ; NVFP4: K/16 bytes/row
    R4_S_MOV_B32         26, R_IMM(8)               ; NVFP4: 8B per K=128
    R4_S_MOV_B32         28, R_IMM(4)               ; NVFP4: half1 scale at +4B
.quant_ready:

    ; Data row stride = K / 2 bytes (2 FP4 nibbles per byte)
    R4_S_LSHR_B32        27, 16, R_IMM(1)           ; s27 = d_row_bytes = K/2

    ; Advance A, B, SA, SB base pointers to tile origin
    R4_S_MUL_I32         29, 23, 27                 ; m_base * (K/2)
    R4_S_ADD_CO_U32      6, 6, 29
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         29, 24, 27                 ; n_base * (K/2)
    R4_S_ADD_CO_U32      8, 8, 29
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MUL_I32         29, 23, 25                 ; m_base * s_row_bytes
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MUL_I32         29, 24, 25                 ; n_base * s_row_bytes
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Lane decomposition
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane_half (0..1)

    ; Clamp local row indices to [0, M-m_base-1] and [0, N-n_base-1] for safe loads
    R4_S_SUB_CO_U32      30, 14, 23
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)           ; s30 = max_m_local
    R4_V_MOV_B32_E32     33, 30
    R4_V_CMP_LT_U32_E32  30, 1                      ; vcc = (max_m_local < lane_row)
    R4_V_CNDMASK_B32_E32 32, R_VSRC(1), 33          ; v32 = clamped m_local

    R4_S_SUB_CO_U32      31, 15, 24
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)           ; s31 = max_n_local
    R4_V_MOV_B32_E32     33, 31
    R4_V_CMP_LT_U32_E32  31, 1                      ; vcc = (max_n_local < lane_row)
    R4_V_CNDMASK_B32_E32 33, R_VSRC(1), 33          ; v33 = clamped n_local

    ; Per-lane byte offsets for A data (v3), B data (v7), SA (v6), SB (v34)
    R4_V_LSHLREV_B32_E32 35, R_IMM(5), 2            ; v35 = lane_half * 32 (64 FP4 = 32B)
    R4_V_MUL_LO_U32      3, R_VSRC(32), 27          ; m_local * (K/2)
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 35           ; v3 = A data byte offset
    R4_V_MUL_LO_U32      7, R_VSRC(33), 27          ; n_local * (K/2)
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 35           ; v7 = B data byte offset

    R4_V_MUL_LO_U32      35, R_VSRC(2), 28          ; lane_half * s_half_mask (0 or 4)
    R4_V_MUL_LO_U32      6, R_VSRC(32), 25          ; m_local * s_row_bytes
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 35           ; v6 = SA byte offset
    R4_V_MUL_LO_U32      34, R_VSRC(33), 25         ; n_local * s_row_bytes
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

    ; K-loop: K / 128 iterations, 64 bytes per K=128 tile
    R4_S_LSHR_B32        32, 16, R_IMM(7)           ; s32 = n_k_iters = K / 128
    R4_S_MOV_B32         33, R_IMM(0)               ; s33 = k_iter
    R4_S_MOV_B32         34, R_IMM(64)              ; s34 = 64B data stride
    ; Masks for GFX1250 MXFP4 scale byte1<->byte2 swap (hardware expects [blk0, blk2, blk1, blk3])
    R4_S_MOV_B32_LIT     39, 0xFF0000FF
    R4_S_MOV_B32_LIT     40, 0x0000FF00
    R4_S_MOV_B32_LIT     41, 0x00FF0000
.k_lp:
    R4_GLOBAL_LOAD_B128  8,  3,  6,  0              ; v[8:11] = A[0..31]
    R4_GLOBAL_LOAD_B128  12, 3,  6,  16             ; v[12:15] = A[32..63]
    R4_GLOBAL_LOAD_B128  16, 7,  8,  0              ; v[16:19] = B[0..31]
    R4_GLOBAL_LOAD_B128  20, 7,  8,  16             ; v[20:23] = B[32..63]
    R4_GLOBAL_LOAD_B32   4,  6,  10, 0              ; v4 = scaleA [blk0, blk1, blk2, blk3]
    R4_GLOBAL_LOAD_B32   5,  34, 12, 0              ; v5 = scaleB [blk0, blk1, blk2, blk3]
    R4_S_WAIT_LOADCNT    0

    ; Permute [blk0, blk1, blk2, blk3] -> [blk0, blk2, blk1, blk3] for GFX1250 WMMA scale layout
    R4_V_AND_B32_E32     35, 40, 4
    R4_V_LSHLREV_B32_E32 35, R_IMM(8), 35
    R4_V_AND_B32_E32     36, 41, 4
    R4_V_LSHRREV_B32_E32 36, R_IMM(8), 36
    R4_V_AND_B32_E32     4,  39, 4
    R4_V_OR_B32_E32      4,  R_VSRC(4), 35
    R4_V_OR_B32_E32      4,  R_VSRC(4), 36

    R4_V_AND_B32_E32     35, 40, 5
    R4_V_LSHLREV_B32_E32 35, R_IMM(8), 35
    R4_V_AND_B32_E32     36, 41, 5
    R4_V_LSHRREV_B32_E32 36, R_IMM(8), 36
    R4_V_AND_B32_E32     5,  39, 5
    R4_V_OR_B32_E32      5,  R_VSRC(5), 35
    R4_V_OR_B32_E32      5,  R_VSRC(5), 36

    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 24, 8, 16, 24, 4, 5

    R4_S_ADD_CO_U32      6,  6,  34
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  34
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      33, 33, R_IMM(1)
    R4_S_CMP_LT_U32      33, 32
    R4_S_CBRANCH_SCC1    .k_lp

    ; Apply global_scale (1.0f for MXFP4, gs_A * gs_B for NVFP4)
    R4_V_MUL_F32_E32     24, 18, 24
    R4_V_MUL_F32_E32     25, 18, 25
    R4_V_MUL_F32_E32     26, 18, 26
    R4_V_MUL_F32_E32     27, 18, 27
    R4_V_MUL_F32_E32     28, 18, 28
    R4_V_MUL_F32_E32     29, 18, 29
    R4_V_MUL_F32_E32     30, 18, 30
    R4_V_MUL_F32_E32     31, 18, 31

    ; Store 16x16 F32 tile to C[row, col] with col < N and row < M guards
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
