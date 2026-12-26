; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_lmhead_q4_0_b7_topk16_r128.asm
; RDNA4 (gfx1201) Chunked R=128 Q4_0 x Q8_1 Target LM Head (B=7 tokens, K=2048)
; + Fused Exact Per-Chunk Top-16 Extraction (ZERO 6.95 MB ACT_LOGITS traffic!)
;
; Replaces: k_df_gemv_q4_0_b8 (248,320 WGs) + k_df_topk16_s1 (448 WGs)
; Launch:   1,940 WGs (R=128 rows/WG), block_x = 64 (2 Wave32s),
;           <= 40 VGPRs, 8448 B LDS
;
; Architecture:
;   1. Reads 286 MB Q4_0 output.weight ONCE from GDDR6 for ALL 7 draft tokens
;      (h_out[1..7]). 64 lanes x 1 Q4_0 block (32 elems) = ALL K=2048 elems,
;      ZERO K-loop!
;   2. Unpacks each row's Q4_0 weights ONCE into v3, v4..v11, streams 7 tokens'
;      L1-pinned Q8_1 blocks (17.5 KiB total) in 3 pairs + 1 single (tokens 0..6)
;      using signed R4_V_DOT4_I32_I8, prefetching row r+1 before final DPP+LDS.
;   3. After 128 rows (1 barrier), loops t = 0..6: each of the 64 lanes holds
;      rows r0=tid and r1=tid+64 in VGPRs (v4, v6) and extracts exact top-16
;      via 5-step Wave32 bpermute + 2-wave LDS exchange (ZERO LDS pool!).
;   4. Coalesced 16-lane global store writes partials_val[t, chunk, 0..15] and
;      partials_idx[t, chunk, 0..15] (only 848 KiB total, L3/MALL-resident)
;      directly feeding k_df_topk16_s2_r128.asm!
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[7 * n_chunks * 16], stride n_chunks*64 B/tok)
;   +0x08: u64 partials_idx  (u32[7 * n_chunks * 16], stride n_chunks*64 B/tok)
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048)
;   +0x18: u64 x_q8_1_base   (7 tokens, stride x_stride = 2560 B)
;   +0x20: u32 M             (248320)
;   +0x24: u32 n_chunks      (1940)
;   +0x28: u32 x_stride      (2560)
;   +0x2C: u32 reserved
;
; Launch: block_x = 64, grid_x = n_chunks * 64, lds_bytes = 8448
; VGPRs: 40 (v0..v39)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 8448, 40, 0, 0x80
times (256 - 64) db 0

; Load 2 tokens' Q8_1 blocks (from L1 cache) into v18..v27 (tokA) and v28..v37 (tokB)
%macro LOAD_2TOK_X 2                ; sptrA, sptrB
    R4_GLOBAL_LOAD_B64   18, 16, %1, 0              ; dxA, sxA
    R4_GLOBAL_LOAD_B128  20, 16, %1, 8              ; qxA_lo[0..3]
    R4_GLOBAL_LOAD_B128  24, 16, %1, 24             ; qxA_hi[0..3]
    R4_GLOBAL_LOAD_B64   28, 16, %2, 0              ; dxB, sxB
    R4_GLOBAL_LOAD_B128  30, 16, %2, 8              ; qxB_lo[0..3]
    R4_GLOBAL_LOAD_B128  34, 16, %2, 24             ; qxB_hi[0..3]
%endmacro

; Load 1 token's Q8_1 block into v18..v27
%macro LOAD_1TOK_X 1                ; sptrA
    R4_GLOBAL_LOAD_B64   18, 16, %1, 0              ; dxA, sxA
    R4_GLOBAL_LOAD_B128  20, 16, %1, 8              ; qxA_lo[0..3]
    R4_GLOBAL_LOAD_B128  24, 16, %1, 24             ; qxA_hi[0..3]
%endmacro

; Compute 2-way interleaved signed DP4A + FMA + d_w scale -> dstA, dstB
%macro Q4_2TOK_COMP 2               ; dstA, dstB
    R4_V_DOT4_I32_I8     %1, R_VSRC(4),  R_VSRC(20), R_IMM(0)
    R4_V_DOT4_I32_I8     %2, R_VSRC(4),  R_VSRC(30), R_IMM(0)
    R4_V_DOT4_I32_I8     %1, R_VSRC(5),  R_VSRC(21), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %2, R_VSRC(5),  R_VSRC(31), R_VSRC(%2)
    R4_V_DOT4_I32_I8     %1, R_VSRC(6),  R_VSRC(22), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %2, R_VSRC(6),  R_VSRC(32), R_VSRC(%2)
    R4_V_DOT4_I32_I8     %1, R_VSRC(7),  R_VSRC(23), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %2, R_VSRC(7),  R_VSRC(33), R_VSRC(%2)
    R4_V_DOT4_I32_I8     %1, R_VSRC(8),  R_VSRC(24), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %2, R_VSRC(8),  R_VSRC(34), R_VSRC(%2)
    R4_V_DOT4_I32_I8     %1, R_VSRC(9),  R_VSRC(25), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %2, R_VSRC(9),  R_VSRC(35), R_VSRC(%2)
    R4_V_DOT4_I32_I8     %1, R_VSRC(10), R_VSRC(26), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %2, R_VSRC(10), R_VSRC(36), R_VSRC(%2)
    R4_V_DOT4_I32_I8     %1, R_VSRC(11), R_VSRC(27), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %2, R_VSRC(11), R_VSRC(37), R_VSRC(%2)

    R4_V_CVT_F32_I32_E32 %1, R_VSRC(%1)
    R4_V_CVT_F32_I32_E32 %2, R_VSRC(%2)
    R4_V_MUL_F32_E32     19, R_VSRC(17), 19         ; -8.0f * sxA
    R4_V_MUL_F32_E32     29, R_VSRC(17), 29         ; -8.0f * sxB
    R4_V_FMA_F32         %1, R_VSRC(%1), R_VSRC(18), R_VSRC(19)
    R4_V_FMA_F32         %2, R_VSRC(%2), R_VSRC(28), R_VSRC(29)
    R4_V_MUL_F32_E32     %1, R_VSRC(3),  %1
    R4_V_MUL_F32_E32     %2, R_VSRC(3),  %2
%endmacro

; Compute 1-token signed DP4A + FMA + d_w scale -> dstA
%macro Q4_1TOK_COMP 1               ; dstA
    R4_V_DOT4_I32_I8     %1, R_VSRC(4),  R_VSRC(20), R_IMM(0)
    R4_V_DOT4_I32_I8     %1, R_VSRC(5),  R_VSRC(21), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %1, R_VSRC(6),  R_VSRC(22), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %1, R_VSRC(7),  R_VSRC(23), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %1, R_VSRC(8),  R_VSRC(24), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %1, R_VSRC(9),  R_VSRC(25), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %1, R_VSRC(10), R_VSRC(26), R_VSRC(%1)
    R4_V_DOT4_I32_I8     %1, R_VSRC(11), R_VSRC(27), R_VSRC(%1)

    R4_V_CVT_F32_I32_E32 %1, R_VSRC(%1)
    R4_V_MUL_F32_E32     19, R_VSRC(17), 19         ; -8.0f * sxA
    R4_V_FMA_F32         %1, R_VSRC(%1), R_VSRC(18), R_VSRC(19)
    R4_V_MUL_F32_E32     %1, R_VSRC(3),  %1
%endmacro

; Reduce 4 accumulators (v12..v15) across Wave32 and lane-0 store at lds_off + 0..12
%macro RED4_AND_LDS_STORE 1
    R4_V_ADD_F32_DPP     12, 12, 12, 0x00B1
    R4_V_ADD_F32_DPP     13, 13, 13, 0x00B1
    R4_V_ADD_F32_DPP     14, 14, 14, 0x00B1
    R4_V_ADD_F32_DPP     15, 15, 15, 0x00B1
    R4_V_ADD_F32_DPP     12, 12, 12, 0x004E
    R4_V_ADD_F32_DPP     13, 13, 13, 0x004E
    R4_V_ADD_F32_DPP     14, 14, 14, 0x004E
    R4_V_ADD_F32_DPP     15, 15, 15, 0x004E
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0164
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0164
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0164
    R4_V_ADD_F32_DPP     15, 15, 15, 0x0164
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0168
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0168
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0168
    R4_V_ADD_F32_DPP     15, 15, 15, 0x0168

    R4_V_MOV_B32_E32     18, R_IMM(64)
    R4_DS_BPERMUTE_B32   19, 18, 12
    R4_DS_BPERMUTE_B32   20, 18, 13
    R4_DS_BPERMUTE_B32   21, 18, 14
    R4_DS_BPERMUTE_B32   22, 18, 15
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     12, R_VSRC(12), 19
    R4_V_ADD_F32_E32     13, R_VSRC(13), 20
    R4_V_ADD_F32_E32     14, R_VSRC(14), 21
    R4_V_ADD_F32_E32     15, R_VSRC(15), 22

    R4_S_AND_SAVEEXEC_B32 28, R_IMM(1)
    R4_V_ADD_NC_U32_E32  18, 29, 2
    R4_DS_STORE_B32      18, 12, (%1 + 0)
    R4_DS_STORE_B32      18, 13, (%1 + 4)
    R4_DS_STORE_B32      18, 14, (%1 + 8)
    R4_DS_STORE_B32      18, 15, (%1 + 12)
    R4_S_MOV_B32         S_EXEC_LO, 28
%endmacro

; Reduce 3 accumulators (v12..v14) across Wave32 and lane-0 store at lds_off + 0..8
%macro RED3_AND_LDS_STORE 1
    R4_V_ADD_F32_DPP     12, 12, 12, 0x00B1
    R4_V_ADD_F32_DPP     13, 13, 13, 0x00B1
    R4_V_ADD_F32_DPP     14, 14, 14, 0x00B1
    R4_V_ADD_F32_DPP     12, 12, 12, 0x004E
    R4_V_ADD_F32_DPP     13, 13, 13, 0x004E
    R4_V_ADD_F32_DPP     14, 14, 14, 0x004E
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0164
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0164
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0164
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0168
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0168
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0168

    R4_V_MOV_B32_E32     18, R_IMM(64)
    R4_DS_BPERMUTE_B32   19, 18, 12
    R4_DS_BPERMUTE_B32   20, 18, 13
    R4_DS_BPERMUTE_B32   21, 18, 14
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     12, R_VSRC(12), 19
    R4_V_ADD_F32_E32     13, R_VSRC(13), 20
    R4_V_ADD_F32_E32     14, R_VSRC(14), 21

    R4_S_AND_SAVEEXEC_B32 28, R_IMM(1)
    R4_V_ADD_NC_U32_E32  18, 29, 2
    R4_DS_STORE_B32      18, 12, (%1 + 0)
    R4_DS_STORE_B32      18, 13, (%1 + 4)
    R4_DS_STORE_B32      18, 14, (%1 + 8)
    R4_S_MOV_B32         S_EXEC_LO, 28
%endmacro

; Wave32 argmax butterfly step using ds_bpermute_b32 (xor_mask = 64, 32, 16, 8, 4)
; Inputs: v8=val, v9=slot, v25=lane4=(tid&31)*4. Clobbers v10, v11, v12.
%macro WAVE32_ARGMAX_STEP 1
    R4_V_XOR_B32_E32     10, R_IMM(%1), 25
    R4_DS_BPERMUTE_B32   11, 10, 8
    R4_DS_BPERMUTE_B32   12, 10, 9
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(11), 8
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 11
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 12
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (chunk id)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W, s[10:11]=x0
    R4_S_LOAD_B128       12, 0, 32                  ; s12=M, s13=n_chunks, s14=x_stride, s15=res
    R4_S_WAIT_KMCNT      0

    ; --- Compute row_base = tgid * 128, n_rows = min(M - row_base, 128) ---
    R4_S_LSHL_B32        16, 2, R_IMM(7)
    R4_S_CMP_GE_U32      16, 12
    R4_S_CBRANCH_SCC1    .done

    R4_S_SUB_CO_U32      17, 12, 16
    R4_S_MOV_B32_LIT     18, 128
    R4_S_CMP_LT_U32      17, 18
    R4_S_CBRANCH_SCC1    .nrows_ok
    R4_S_MOV_B32         17, 18
.nrows_ok:

    ; --- Advance W_q4_0 pointer to row_base * 1152 ---
    R4_S_MOV_B32_LIT     20, 1152
    R4_S_MUL_I32         21, 16, 20
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; --- Compute x_q8_1 pointers for tokens 1..6 ---
    R4_S_ADD_CO_U32      22, 10, 14                 ; tok 1
    R4_S_ADD_CO_CI_U32   23, 11, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 14                 ; tok 2
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 14                 ; tok 3
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)
    R4_S_ADD_CO_U32      32, 26, 14                 ; tok 4
    R4_S_ADD_CO_CI_U32   33, 27, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 14                 ; tok 5
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)
    R4_S_ADD_CO_U32      36, 34, 14                 ; tok 6
    R4_S_ADD_CO_CI_U32   37, 35, R_IMM(0)

    ; --- Lane offsets ---
    R4_V_MUL_LO_U32      1,  R_VSRC(0), R_IMM(18)   ; v1  = tid * 18
    R4_V_LSHRREV_B32_E32 2,  R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2,  R_IMM(12), 2           ; v2  = (tid >> 5) * 4096
    R4_V_MUL_LO_U32      16, R_VSRC(0), R_IMM(40)   ; v16 = tid * 40
    R4_V_MOV_B32_LIT     17, 0xC1000000             ; v17 = -8.0f

    ; --- Issue row 0 Q4_0 weight loads ---
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2

    R4_S_MOV_B32_LIT     19, 0x0F0F0F0F
    R4_S_MOV_B32         18, R_IMM(0)               ; r = 0
    R4_S_MOV_B32         29, R_IMM(0)               ; lds_row_off = r * 32

    ; ========================================================================
    ; Main 128-row loop (reads W_q4_0 ONCE per row for ALL 7 tokens!)
    ; ========================================================================
.row_loop:
    ; Load tok 0, 1 while waiting for W(r)
    LOAD_2TOK_X          10, 22
    R4_S_WAIT_LOADCNT    0

    ; Unpack d_w (f16 -> f32) and qs[0..3] -> q_lo (v4..v7), q_hi (v8..v11) ONCE!
    R4_V_CVT_F32_F16_E32 3, R_VSRC(3)
    R4_V_LSHRREV_B32_E32 8,  R_IMM(4), 4
    R4_V_LSHRREV_B32_E32 9,  R_IMM(4), 5
    R4_V_LSHRREV_B32_E32 10, R_IMM(4), 6
    R4_V_LSHRREV_B32_E32 11, R_IMM(4), 7
    R4_V_AND_B32_E32     8,  19, 8
    R4_V_AND_B32_E32     9,  19, 9
    R4_V_AND_B32_E32     10, 19, 10
    R4_V_AND_B32_E32     11, 19, 11
    R4_V_AND_B32_E32     4,  19, 4
    R4_V_AND_B32_E32     5,  19, 5
    R4_V_AND_B32_E32     6,  19, 6
    R4_V_AND_B32_E32     7,  19, 7

    ; Tokens 0, 1 -> v12, v13
    Q4_2TOK_COMP         12, 13

    ; Tokens 2, 3 -> v14, v15
    LOAD_2TOK_X          24, 26
    R4_S_WAIT_LOADCNT    0
    Q4_2TOK_COMP         14, 15

    ; Reduce & LDS-store tokens 0..3 at +0..+12
    RED4_AND_LDS_STORE   0

    ; Tokens 4, 5 -> v12, v13
    LOAD_2TOK_X          32, 34
    R4_S_WAIT_LOADCNT    0
    Q4_2TOK_COMP         12, 13

    ; Token 6 -> v14
    LOAD_1TOK_X          36
    R4_S_WAIT_LOADCNT    0
    Q4_1TOK_COMP         14

    ; Prefetch row r+1 weights BEFORE Wave32 reduction of tokens 4..6!
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC0    .no_prefetch
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2
.no_prefetch:

    ; Reduce & LDS-store tokens 4..6 at +16..+24
    RED3_AND_LDS_STORE   16

    R4_S_ADD_CO_U32      29, 29, R_IMM(32)          ; lds_row_off += 32
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .row_loop

    ; ========================================================================
    ; Single Barrier + Exact Per-Chunk Top-16 for Each of the 7 Tokens
    ; ========================================================================
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Precompute constants for top-16 extraction:
    ; v20 = -2^99 (0xF1000000)
    ; v21 = tid + 64
    ; v22 = tid * 32
    ; v23 = (tid >> 5) * 8  (LDS offset for wave winner store: 0 or 8)
    ; v24 = tid & 31        (lane_id)
    ; v25 = (tid & 31) * 4  (lane_id * 4 for ds_bpermute_b32)
    ; v26 = tid * 4         (for coalesced 16-lane output store)
    ; v27 = 0               (constant 0 for LDS scalar broadcast loads)
    R4_V_MOV_B32_LIT     20, 0xF1000000
    R4_V_ADD_NC_U32_E32  21, R_IMM(64), 0
    R4_V_LSHLREV_B32_E32 22, R_IMM(5), 0
    R4_V_LSHRREV_B32_E32 23, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 23, R_IMM(3), 23
    R4_V_AND_B32_E32     24, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 24
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 0
    R4_V_MOV_B32_E32     27, R_IMM(0)

    ; Advance partials_val (s[4:5]) and partials_idx (s[6:7]) to chunk offset tgid * 64
    ; Token stride s30 = n_chunks * 64
    R4_S_LSHL_B32        29, 2,  R_IMM(6)           ; tgid * 64
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  29
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_LSHL_B32        30, 13, R_IMM(6)           ; n_chunks * 64

    ; Loop t = 0..6 (s20 = t, s21 = t * 4)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, R_IMM(0)

.tok_loop:
    ; Load & sum Wave0 + Wave1 logits for r0=tid -> v4, r1=tid+64 -> v6
    R4_V_ADD_NC_U32_E32  3, 21, 22                  ; tid*32 + t*4
    R4_DS_LOAD_B32       4, 3, 0
    R4_DS_LOAD_B32       5, 3, 4096
    R4_DS_LOAD_B32       6, 3, 2048
    R4_DS_LOAD_B32       7, 3, 6144
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7

    ; Mask out-of-bounds rows (r >= n_rows) to -2^99
    R4_V_CMP_GT_U32_E32  17, 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(20), 4
    R4_V_CMP_GT_U32_E32  17, 21
    R4_V_CNDMASK_B32_E32 6, R_VSRC(20), 6

    ; Extract exact top-16 for token t (k = 0..15, s22 = k*4)
    R4_S_MOV_B32         22, R_IMM(0)

.topk_loop:
    ; Local max of (v4, tid) vs (v6, tid+64) -> (v8, v9)
    R4_V_MOV_B32_E32     8, R_VSRC(4)
    R4_V_MOV_B32_E32     9, R_VSRC(0)
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 8
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 6
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 21

    ; Wave32 argmax reduction (5 bpermute steps, ZERO barriers!)
    WAVE32_ARGMAX_STEP   64
    WAVE32_ARGMAX_STEP   32
    WAVE32_ARGMAX_STEP   16
    WAVE32_ARGMAX_STEP   8
    WAVE32_ARGMAX_STEP   4

    ; Lane 0 of each wave stores (val, slot) to LDS +8192 / +8200
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 24
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_DS_STORE_B32      23, 8, 8192
    R4_DS_STORE_B32      23, 9, 8196
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All 64 lanes load Wave0 & Wave1 winners and pick chunk winner -> (v10, v11)
    R4_DS_LOAD_B32       10, 27, 8192
    R4_DS_LOAD_B32       11, 27, 8196
    R4_DS_LOAD_B32       12, 27, 8200
    R4_DS_LOAD_B32       13, 27, 8204
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_CMP_GT_F32_E32  R_VSRC(12), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 12         ; v10 = best_val
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 13         ; v11 = best_slot (0..127)

    ; Mask winning slot in VGPRs to -2^99 (ZERO LDS pool!)
    R4_V_CMP_EQ_U32_E32  R_VSRC(11), 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 20
    R4_V_CMP_EQ_U32_E32  R_VSRC(11), 21
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 20

    ; Thread 0 records (best_val, row_base + best_slot) in LDS output buffer
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_MOV_B32_E32     14, 22                     ; k * 4
    R4_V_ADD_NC_U32_E32  15, 16, 11                 ; row_base + best_slot
    R4_DS_STORE_B32      14, 10, 8256               ; out_val[k]
    R4_DS_STORE_B32      14, 15, 8320               ; out_idx[k]
    R4_S_MOV_B32         S_EXEC_LO, 28

    R4_S_ADD_CO_U32      22, 22, R_IMM(4)
    R4_S_CMP_LT_U32      22, R_IMM(64)
    R4_S_CBRANCH_SCC1    .topk_loop

    ; Coalesced 16-lane global store of token t's top-16
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0               ; tid < 16
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .store_skip
    R4_DS_LOAD_B32       10, 26, 8256
    R4_DS_LOAD_B32       11, 26, 8320
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  26, 10, 4, 0
    R4_GLOBAL_STORE_B32  26, 11, 6, 0
.store_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    ; Advance partials_val / partials_idx to next token
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, R_IMM(4)
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, R_IMM(7)
    R4_S_CBRANCH_SCC1    .tok_loop

.done:
    R4_S_ENDPGM
