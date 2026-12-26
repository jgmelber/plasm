; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_lmhead_q4_0_b8_r128.asm - RDNA4 (gfx1201) Chunked R=128
; Q4_0 x Q8_1 LM Head (B=8 tokens, K=2048) + Fused Local Argmax
;
; 1,940 WGs (R=128), block_x = 64 (2 Wave32s), <= 40 VGPRs, 8192 B LDS:
;   - Reads 286 MB Q4_0 output.weight ONCE from GDDR6 for ALL 8 verify tokens!
;   - 64 lanes x 1 Q4_0 block (32 elems) = ALL K=2048 elems, ZERO K-loop!
;   - Streams 8 tokens' L1-pinned Q8_1 blocks (20 KiB total) in 4 pairs of 2 tokens
;     against the unpacked Q4_0 weights in v3, v4..v11 -> stays at 40 VGPRs!
;   - Prefetches row r+1 weights BEFORE final Wave32 DPP reduction + LDS store!
;   - 1 barrier after 128 rows -> parallel 64-lane argmax across all 8 tokens ->
;     lane 0 writes partials_val[t * n_chunks + tgid] & partials_idx[t * n_chunks + tgid]
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[8 * n_chunks], stride n_chunks*4)
;   +0x08: u64 partials_idx  (u32[8 * n_chunks], stride n_chunks*4)
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048)
;   +0x18: u64 x_q8_1_base   (8 tokens, stride x_stride = 2560B)
;   +0x20: u32 M             (248320)
;   +0x24: u32 n_chunks      (1940)
;   +0x28: u32 x_stride      (2560)
;   +0x2C: u32 reserved
;
; Launch: block_x = 64, grid_x = n_chunks * 64, lds_bytes = 8192
; VGPRs: 40 (v0..v39)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 8192, 40, 0, 0x80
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

; Compute 2-way interleaved DP4A + FMA + d_w scale for tokA (v18..v27) -> dstA, tokB (v28..v37) -> dstB
; Uses v3 = d_w, v4..v7 = q_lo[0..3], v8..v11 = q_hi[0..3], v17 = -8.0f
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

; Reduce 4 accumulators (v12..v15) across Wave32 (clobbers v18..v22) and lane-0 store at lds_off
%macro RED4_AND_LDS_STORE 1         ; base_byte_off (0 or 16)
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
    R4_V_ADD_NC_U32_E32  18, 29, 2                  ; lds_addr = lds_wave_base + r*32
    R4_DS_STORE_B32      18, 12, (%1 + 0)
    R4_DS_STORE_B32      18, 13, (%1 + 4)
    R4_DS_STORE_B32      18, 14, (%1 + 8)
    R4_DS_STORE_B32      18, 15, (%1 + 12)
    R4_S_MOV_B32         S_EXEC_LO, 28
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

    ; --- Compute x_q8_1 pointers for tokens 1..7 ---
    R4_S_ADD_CO_U32      22, 10, 14
    R4_S_ADD_CO_CI_U32   23, 11, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 14
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 14
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)
    R4_S_ADD_CO_U32      32, 26, 14
    R4_S_ADD_CO_CI_U32   33, 27, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 14
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)
    R4_S_ADD_CO_U32      36, 34, 14
    R4_S_ADD_CO_CI_U32   37, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 36, 14
    R4_S_ADD_CO_CI_U32   39, 37, R_IMM(0)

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
    ; Main 128-row loop (reads W_q4_0 ONCE per row for ALL 8 tokens!)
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

    ; Reduce & LDS-store tokens 0..3 at +0..+12 (keeps v3..v11 intact!)
    RED4_AND_LDS_STORE   0

    ; Tokens 4, 5 -> v12, v13 (reusing unpacked W in v3, v4..v11!)
    LOAD_2TOK_X          32, 34
    R4_S_WAIT_LOADCNT    0
    Q4_2TOK_COMP         12, 13

    ; Tokens 6, 7 -> v14, v15
    LOAD_2TOK_X          36, 38
    R4_S_WAIT_LOADCNT    0
    Q4_2TOK_COMP         14, 15

    ; Prefetch row r+1 weights BEFORE Wave32 reduction of tokens 4..7!
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC0    .no_prefetch
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2
.no_prefetch:

    ; Reduce & LDS-store tokens 4..7 at +16..+28
    RED4_AND_LDS_STORE   16

    R4_S_ADD_CO_U32      29, 29, R_IMM(32)          ; lds_row_off += 32
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .row_loop

    ; ========================================================================
    ; Single Barrier + Parallel 64-lane Local Argmax over 128 rows (ALL 8 tokens!)
    ; ========================================================================
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All 64 lanes: r0 = tid (0..63), r1 = tid + 64 (64..127)
    ; lds_off0 = tid * 32 -> v3
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 0
    R4_V_MOV_B32_LIT     20, 0xF1000000             ; -2^99
    R4_V_ADD_NC_U32_E32  21, R_IMM(64), 0           ; v21 = r1 = tid + 64
    R4_V_ADD_NC_U32_E32  22, 16, 0                  ; v22 = row_base + r0
    R4_V_ADD_NC_U32_E32  23, 16, 21                 ; v23 = row_base + r1

    ; --- Group 0: tokens 0..3 -> best_val in v4..v7, best_idx in v12..v15 ---
    R4_DS_LOAD_B32       4,  3, 0
    R4_DS_LOAD_B32       5,  3, 4
    R4_DS_LOAD_B32       6,  3, 8
    R4_DS_LOAD_B32       7,  3, 12
    R4_DS_LOAD_B32       24, 3, 4096
    R4_DS_LOAD_B32       25, 3, 4100
    R4_DS_LOAD_B32       26, 3, 4104
    R4_DS_LOAD_B32       27, 3, 4108
    R4_DS_LOAD_B32       28, 3, 2048
    R4_DS_LOAD_B32       29, 3, 2052
    R4_DS_LOAD_B32       30, 3, 2056
    R4_DS_LOAD_B32       31, 3, 2060
    R4_DS_LOAD_B32       32, 3, 6144
    R4_DS_LOAD_B32       33, 3, 6148
    R4_DS_LOAD_B32       34, 3, 6152
    R4_DS_LOAD_B32       35, 3, 6156
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     4,  R_VSRC(4),  24
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  25
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  26
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  27
    R4_V_ADD_F32_E32     28, R_VSRC(28), 32
    R4_V_ADD_F32_E32     29, R_VSRC(29), 33
    R4_V_ADD_F32_E32     30, R_VSRC(30), 34
    R4_V_ADD_F32_E32     31, R_VSRC(31), 35

    R4_V_CMP_GT_U32_E32  17, 0
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(20), 4
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(20), 5
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(20), 6
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(20), 7
    R4_V_CMP_GT_U32_E32  17, 21
    R4_V_CNDMASK_B32_E32 28, R_VSRC(20), 28
    R4_V_CNDMASK_B32_E32 29, R_VSRC(20), 29
    R4_V_CNDMASK_B32_E32 30, R_VSRC(20), 30
    R4_V_CNDMASK_B32_E32 31, R_VSRC(20), 31

    R4_V_CMP_GT_F32_E32  R_VSRC(28), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4),  28
    R4_V_CNDMASK_B32_E32 12, R_VSRC(22), 23
    R4_V_CMP_GT_F32_E32  R_VSRC(29), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5),  29
    R4_V_CNDMASK_B32_E32 13, R_VSRC(22), 23
    R4_V_CMP_GT_F32_E32  R_VSRC(30), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(6),  30
    R4_V_CNDMASK_B32_E32 14, R_VSRC(22), 23
    R4_V_CMP_GT_F32_E32  R_VSRC(31), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7),  31
    R4_V_CNDMASK_B32_E32 15, R_VSRC(22), 23

    ; --- Group 1: tokens 4..7 -> best_val in v8..v11, best_idx in v16..v19 ---
    R4_DS_LOAD_B32       8,  3, 16
    R4_DS_LOAD_B32       9,  3, 20
    R4_DS_LOAD_B32       10, 3, 24
    R4_DS_LOAD_B32       11, 3, 28
    R4_DS_LOAD_B32       24, 3, 4112
    R4_DS_LOAD_B32       25, 3, 4116
    R4_DS_LOAD_B32       26, 3, 4120
    R4_DS_LOAD_B32       27, 3, 4124
    R4_DS_LOAD_B32       28, 3, 2064
    R4_DS_LOAD_B32       29, 3, 2068
    R4_DS_LOAD_B32       30, 3, 2072
    R4_DS_LOAD_B32       31, 3, 2076
    R4_DS_LOAD_B32       32, 3, 6160
    R4_DS_LOAD_B32       33, 3, 6164
    R4_DS_LOAD_B32       34, 3, 6168
    R4_DS_LOAD_B32       35, 3, 6172
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     8,  R_VSRC(8),  24
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  25
    R4_V_ADD_F32_E32     10, R_VSRC(10), 26
    R4_V_ADD_F32_E32     11, R_VSRC(11), 27
    R4_V_ADD_F32_E32     28, R_VSRC(28), 32
    R4_V_ADD_F32_E32     29, R_VSRC(29), 33
    R4_V_ADD_F32_E32     30, R_VSRC(30), 34
    R4_V_ADD_F32_E32     31, R_VSRC(31), 35

    R4_V_CMP_GT_U32_E32  17, 0
    R4_V_CNDMASK_B32_E32 8,  R_VSRC(20), 8
    R4_V_CNDMASK_B32_E32 9,  R_VSRC(20), 9
    R4_V_CNDMASK_B32_E32 10, R_VSRC(20), 10
    R4_V_CNDMASK_B32_E32 11, R_VSRC(20), 11
    R4_V_CMP_GT_U32_E32  17, 21
    R4_V_CNDMASK_B32_E32 28, R_VSRC(20), 28
    R4_V_CNDMASK_B32_E32 29, R_VSRC(20), 29
    R4_V_CNDMASK_B32_E32 30, R_VSRC(20), 30
    R4_V_CNDMASK_B32_E32 31, R_VSRC(20), 31

    R4_V_CMP_GT_F32_E32  R_VSRC(28), 8
    R4_V_CNDMASK_B32_E32 8,  R_VSRC(8),  28
    R4_V_CNDMASK_B32_E32 16, R_VSRC(22), 23
    R4_V_CMP_GT_F32_E32  R_VSRC(29), 9
    R4_V_CNDMASK_B32_E32 9,  R_VSRC(9),  29
    R4_V_CNDMASK_B32_E32 17, R_VSRC(22), 23
    R4_V_CMP_GT_F32_E32  R_VSRC(30), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 30
    R4_V_CNDMASK_B32_E32 18, R_VSRC(22), 23
    R4_V_CMP_GT_F32_E32  R_VSRC(31), 11
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 31
    R4_V_CNDMASK_B32_E32 19, R_VSRC(22), 23

    ; Barrier before reusing LDS for 64 -> 1 argmax tree (4096B)
    R4_S_BARRIER

    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; tid * 4
    R4_DS_STORE_B32      3, 4,  0                   ; tok0 val
    R4_DS_STORE_B32      3, 12, 256                 ; tok0 idx
    R4_DS_STORE_B32      3, 5,  512                 ; tok1 val
    R4_DS_STORE_B32      3, 13, 768                 ; tok1 idx
    R4_DS_STORE_B32      3, 6,  1024                ; tok2 val
    R4_DS_STORE_B32      3, 14, 1280                ; tok2 idx
    R4_DS_STORE_B32      3, 7,  1536                ; tok3 val
    R4_DS_STORE_B32      3, 15, 1792                ; tok3 idx
    R4_DS_STORE_B32      3, 8,  2048                ; tok4 val
    R4_DS_STORE_B32      3, 16, 2304                ; tok4 idx
    R4_DS_STORE_B32      3, 9,  2560                ; tok5 val
    R4_DS_STORE_B32      3, 17, 2816                ; tok5 idx
    R4_DS_STORE_B32      3, 10, 3072                ; tok6 val
    R4_DS_STORE_B32      3, 18, 3328                ; tok6 idx
    R4_DS_STORE_B32      3, 11, 3584                ; tok7 val
    R4_DS_STORE_B32      3, 19, 3840                ; tok7 idx
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 64 -> 1 tree reduction (s15 = 32, 16, 8, 4, 2, 1)
    R4_S_MOV_B32         15, R_IMM(32)
.ar_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ar_skip
    R4_V_ADD_NC_U32_E32  20, 15, 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20           ; (tid + stride) * 4

    R4_DS_LOAD_B32       24, 20, 0
    R4_DS_LOAD_B32       32, 20, 256
    R4_DS_LOAD_B32       25, 20, 512
    R4_DS_LOAD_B32       33, 20, 768
    R4_DS_LOAD_B32       26, 20, 1024
    R4_DS_LOAD_B32       34, 20, 1280
    R4_DS_LOAD_B32       27, 20, 1536
    R4_DS_LOAD_B32       35, 20, 1792
    R4_DS_LOAD_B32       28, 20, 2048
    R4_DS_LOAD_B32       36, 20, 2304
    R4_DS_LOAD_B32       29, 20, 2560
    R4_DS_LOAD_B32       37, 20, 2816
    R4_DS_LOAD_B32       30, 20, 3072
    R4_DS_LOAD_B32       38, 20, 3328
    R4_DS_LOAD_B32       31, 20, 3584
    R4_DS_LOAD_B32       39, 20, 3840
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_GT_F32_E32  R_VSRC(24), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4),  24
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), 32
    R4_V_CMP_GT_F32_E32  R_VSRC(25), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5),  25
    R4_V_CNDMASK_B32_E32 13, R_VSRC(13), 33
    R4_V_CMP_GT_F32_E32  R_VSRC(26), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(6),  26
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 34
    R4_V_CMP_GT_F32_E32  R_VSRC(27), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7),  27
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 35
    R4_V_CMP_GT_F32_E32  R_VSRC(28), 8
    R4_V_CNDMASK_B32_E32 8,  R_VSRC(8),  28
    R4_V_CNDMASK_B32_E32 16, R_VSRC(16), 36
    R4_V_CMP_GT_F32_E32  R_VSRC(29), 9
    R4_V_CNDMASK_B32_E32 9,  R_VSRC(9),  29
    R4_V_CNDMASK_B32_E32 17, R_VSRC(17), 37
    R4_V_CMP_GT_F32_E32  R_VSRC(30), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 30
    R4_V_CNDMASK_B32_E32 18, R_VSRC(18), 38
    R4_V_CMP_GT_F32_E32  R_VSRC(31), 11
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 31
    R4_V_CNDMASK_B32_E32 19, R_VSRC(19), 39

    R4_DS_STORE_B32      3, 4,  0
    R4_DS_STORE_B32      3, 12, 256
    R4_DS_STORE_B32      3, 5,  512
    R4_DS_STORE_B32      3, 13, 768
    R4_DS_STORE_B32      3, 6,  1024
    R4_DS_STORE_B32      3, 14, 1280
    R4_DS_STORE_B32      3, 7,  1536
    R4_DS_STORE_B32      3, 15, 1792
    R4_DS_STORE_B32      3, 8,  2048
    R4_DS_STORE_B32      3, 16, 2304
    R4_DS_STORE_B32      3, 9,  2560
    R4_DS_STORE_B32      3, 17, 2816
    R4_DS_STORE_B32      3, 10, 3072
    R4_DS_STORE_B32      3, 18, 3328
    R4_DS_STORE_B32      3, 11, 3584
    R4_DS_STORE_B32      3, 19, 3840
    R4_S_WAIT_DSCNT      0
.ar_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_lp

    ; --- Lane 0 writes 8 tokens' (best_val, best_idx) partials ---
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_LSHL_B32        30, 13, R_IMM(2)           ; s30 = n_chunks * 4
    R4_S_LSHL_B32        29, 2,  R_IMM(2)           ; s29 = tgid * 4
    R4_V_MOV_B32_E32     3,  29

%assign _t 0
%rep 8
    R4_GLOBAL_STORE_B32  3, (4 + _t),  4, 0
    R4_GLOBAL_STORE_B32  3, (12 + _t), 6, 0
    %if _t < 7
        R4_S_ADD_CO_U32      4, 4, 30
        R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
        R4_S_ADD_CO_U32      6, 6, 30
        R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    %endif
%assign _t (_t + 1)
%endrep

.done:
    R4_S_ENDPGM
