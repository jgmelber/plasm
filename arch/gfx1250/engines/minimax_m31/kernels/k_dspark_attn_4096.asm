; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dspark_attn_4096.asm - DSpark Non-Causal 4096-Window GQA Attention
;
; Computes exact non-causal sliding-window (W = 4096) GQA attention for M (7)
; draft query rows attending to:
;   1. Context KV ring buffer: positions kp in [max(0, q_pos - W + 1), ctx_len),
;      stored at slot = kp & ring_mask in k_ring / v_ring ([ring_size, n_kv, 128] BF16).
;   2. All M query KV rows: q_idx in [0, M) in k_q / v_q ([M, n_kv, 128] BF16),
;      bidirectional (no causal mask within the M-token draft block).
;
; Supports both single-pass (n_splits <= 1, writes normalized BF16 directly to
; out_ptr) and split-KV (n_splits > 1, divides [ctx_start, ctx_len) evenly across
; n_splits workgroups per (row, q_head), appends query KV on split == n_splits-1,
; and writes unnormalized FP32 partials [O(128), m, l, pad(2)] = 528 B/split to
; partials_ptr for k_dspark_attn_merge).
;
; Kernarg (96 B):
;   +0x00: u64 out_ptr        (BF16 [M, n_q, 128])
;   +0x08: u64 q_ptr          (BF16 [M, n_q, 128])
;   +0x10: u64 k_ring_ptr     (BF16 [ring_size, n_kv, 128])
;   +0x18: u64 v_ring_ptr     (BF16 [ring_size, n_kv, 128])
;   +0x20: u64 k_q_ptr        (BF16 [M, n_kv, 128])
;   +0x28: u64 v_q_ptr        (BF16 [M, n_kv, 128])
;   +0x30: u32 M              (query block size, e.g. 7)
;   +0x34: u32 n_q            (Q heads/rank, e.g. 16)
;   +0x38: u32 n_kv           (KV heads/rank, e.g. 1)
;   +0x3C: u32 ctx_len        (accepted context length, >= 0)
;   +0x40: u32 query_start_pos(position of query row 0, typically ctx_len)
;   +0x44: u32 window         (sliding window size, 4096)
;   +0x48: u32 ring_mask      (ring_size - 1, 4095)
;   +0x4C: u32 n_splits       (0 or 1 = single-pass, >1 = split-KV)
;   +0x50: u64 partials_ptr   (FP32 [M * n_q * n_splits, 132], unused if n_splits<=1)
;
; Launch: block_x = 32 (1 wave = 32 lanes x 4 dims = 128 dims/head),
;   grid_x = M * n_q * max(1, n_splits) * 32, lds_bytes = 0, vgprs = 44
; ============================================================================
bits 64
%include "dspark_common.inc"

%macro BF16_WIDEN4_INTO 2 ; dst_base (4 FP32), src_base (2 packed BF16)
    %assign %%i 3
    %rep 4
        dd 0x7e00e500 | (((%1)+%%i) << 17) | ((%%i & 1) << 7) | ((%2)+%%i/2)
        %assign %%i %%i-1
    %endrep
%endmacro

; Online-softmax update for one KV token (K in v[12:15], V in v[16:19])
; State: Q in v[2:5], O in v[6:9], m in v10, l in v11, scale in s51, log2e in s50
%macro DSPARK_GQA_STEP 0
    R4_V_MUL_F32_E32     20, R_VSRC(2), 12
    R4_V_FMAC_F32_E32    20, R_VSRC(3), 13
    R4_V_FMAC_F32_E32    20, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    20, R_VSRC(5), 15
    R4_WAVE32_SUM_F32    20, 21
    R4_V_READFIRSTLANE_B32 52, 20
    R4_V_MOV_B32_E32     20, 52
    R4_V_MUL_F32_E32     20, 51, 20                 ; score = dot * (1/sqrt(128))
    R4_V_MAX_NUM_F32_E32 21, R_VSRC(10), 20         ; m_new = max(m, score)
    R4_V_SUB_F32_E32     22, R_VSRC(10), 21
    R4_V_MUL_F32_E32     22, 50, 22
    R4_V_EXP_F32_E32     22, R_VSRC(22)             ; alpha = exp(m - m_new)
    R4_V_SUB_F32_E32     23, R_VSRC(20), 21
    R4_V_MUL_F32_E32     23, 50, 23
    R4_V_EXP_F32_E32     23, R_VSRC(23)             ; p = exp(score - m_new)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 22
    R4_V_MUL_F32_E32     7, R_VSRC(7), 22
    R4_V_MUL_F32_E32     8, R_VSRC(8), 22
    R4_V_MUL_F32_E32     9, R_VSRC(9), 22
    R4_V_FMAC_F32_E32    6, R_VSRC(23), 16
    R4_V_FMAC_F32_E32    7, R_VSRC(23), 17
    R4_V_FMAC_F32_E32    8, R_VSRC(23), 18
    R4_V_FMAC_F32_E32    9, R_VSRC(23), 19
    R4_V_MUL_F32_E32     11, R_VSRC(11), 22
    R4_V_ADD_F32_E32     11, R_VSRC(11), 23
    R4_V_MOV_B32_E32     10, R_VSRC(21)
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 44, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (preserved for partial idx)

    ; Load kernargs (96 B):
    ;   s[4:5]=out, s[6:7]=q, s[8:9]=k_ring, s[10:11]=v_ring
    ;   s[12:13]=k_q, s[14:15]=v_q
    ;   s16=M, s17=n_q, s18=n_kv, s19=ctx_len
    ;   s20=query_start_pos, s21=window, s22=ring_mask, s23=n_splits, s[24:25]=partials_ptr
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0

%ifdef MM_T4_PAGED
    ; T4 batched C-sequence DSpark draft attention (reuses 96 B kernarg):
    ;   +0x30 (s16): u32 M_per_seq (e.g. 7)
    ;   +0x3C (s19): u32 n_seqs    (C, e.g. 4)
    ;   +0x58 (s[26:27]): u64 seq_descs (T4DsparkSeqDesc[C], 32 B each):
    ;       +0x00: u64 k_ring_ptr
    ;       +0x08: u64 v_ring_ptr
    ;       +0x10: u32 valid_ctx_start
    ;       +0x14: u32 ctx_len
    ;       +0x18: u32 query_start_pos
    ;       +0x1C: u32 seq_active (0 = padded/inactive -> early exit)
    R4_S_MOV_B32         42, 26
    R4_S_MOV_B32         43, 27
%endif

    ; Normalize n_splits == 0 -> 1
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .splits_ok
    R4_S_MOV_B32         23, R_IMM(1)
.splits_ok:

    ; tgid -> s28 = linear_head (global_row * n_q + q_head), s29 = split (0..n_splits-1)
    DSPARK_UDIV_MOD         2, 23, 28, 29, 36, 2, 3
    ; linear_head -> s26 = global_row, s27 = q_head (0..n_q-1)
    DSPARK_UDIV_MOD         28, 17, 26, 27, 36, 2, 3
%ifdef MM_T4_PAGED
    ; global_row -> s44 = seq_idx (0..n_seqs-1), s45 = local_row (0..M_per_seq-1)
    DSPARK_UDIV_MOD         26, 16, 44, 45, 36, 2, 3
    R4_S_CMP_LT_U32      44, 19
    R4_S_CBRANCH_SCC1    .seq_ok
    R4_S_ENDPGM
.seq_ok:
    ; Load T4DsparkSeqDesc[seq_idx] (32 B)
    R4_S_LSHL_B32        36, 44, R_IMM(5)
    R4_S_ADD_CO_U32      42, 42, 36
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_LOAD_B128       8,  42, 0                  ; s[8:9]=k_ring, s[10:11]=v_ring
    R4_S_LOAD_B128       48, 42, 16                 ; s48=valid_ctx_start, s49=ctx_len, s50=q_start, s51=active
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .row_ok
    R4_S_ENDPGM
.row_ok:
    R4_S_MOV_B32         19, 49                     ; s19 = ctx_len
    R4_S_MOV_B32         20, 50                     ; s20 = query_start_pos
    R4_S_MOV_B32         26, 45                     ; s26 = local_row (0..M_per_seq-1)
%else
    R4_S_CMP_LT_U32      26, 16
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:
%endif

    ; kv_head (s30) = (q_head * n_kv) / n_q
    R4_S_MUL_I32         36, 27, 18
    DSPARK_UDIV_MOD         36, 17, 30, 37, 38, 2, 3   ; s30 = kv_head

    ; Lane byte offset for 4 contiguous BF16 elements (8 bytes per lane, 32 lanes = 256 B)
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 B

    ; Load Q[row, q_head] -> v[2:5] (FP32)
    R4_S_MOV_B32_LIT     36, 256
    DSPARK_ADD_MUL_U64      6, 28, 36, 37, 38
    DSPARK_ADD_MUL_U64      4, 28, 36, 37, 38          ; advance out ptr too
    BF16_LOAD4           2, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    BF16_WIDEN4          2

    ; Advance k_ring, v_ring, k_q, v_q base pointers by kv_head * 256
    R4_S_LSHL_B32        36, 30, R_IMM(8)           ; kv_head * 256 B
    DSPARK_ADD_U64_U32      8,  36
    DSPARK_ADD_U64_U32      10, 36
    DSPARK_ADD_U64_U32      12, 36
    DSPARK_ADD_U64_U32      14, 36

    ; Token stride in bytes: s31 = n_kv * 256
    R4_S_LSHL_B32        31, 18, R_IMM(8)
%ifdef MM_T4_PAGED
    ; Advance k_q, v_q to this sequence's M_per_seq query KV slice
    R4_S_MUL_I32         36, 44, 16                 ; seq_idx * M_per_seq
    DSPARK_ADD_MUL_U64      12, 36, 31, 37, 38
    DSPARK_ADD_MUL_U64      14, 36, 31, 37, 38
%endif

    ; Online softmax state init: O=0 (v[6:9]), m=-1e30 (v10), l=0 (v11)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_MOV_B32_LIT     10, 0xF149F2CA             ; -1e30f
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_S_MOV_B32_LIT     50, 0x3FB8AA3B             ; log2(e)
    R4_S_MOV_B32_LIT     51, 0x3DB504F3             ; 1 / sqrt(128)

    ; Compute context range [ctx_start, ctx_len):
    ;   q_pos = query_start_pos + row
    ;   ctx_start = (q_pos >= window) ? (q_pos - window + 1) : 0
    R4_S_ADD_CO_U32      33, 20, 26                 ; s33 = q_pos
    R4_S_MOV_B32         32, R_IMM(0)               ; s32 = ctx_start = 0
    R4_S_CMP_GE_U32      33, 21
    R4_S_CBRANCH_SCC0    .ctx_start_ok
    R4_S_SUB_CO_U32      32, 33, 21
    R4_S_ADD_CO_U32      32, 32, R_IMM(1)           ; q_pos - window + 1
.ctx_start_ok:
%ifdef MM_T4_PAGED
    ; Never read ring slots before valid_ctx_start (s48) — protects unretained/poisoned prefix history
    R4_S_CMP_LT_U32      32, 48
    R4_S_CBRANCH_SCC0    .valid_ctx_ok
    R4_S_MOV_B32         32, 48
.valid_ctx_ok:
%endif
    R4_S_MOV_B32         39, 19                     ; s39 = split_hi = ctx_len

    ; Partition [ctx_start, ctx_len) across n_splits when n_splits > 1
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC1    .ctx_batch4

    ; ctx_n = (ctx_len > ctx_start) ? (ctx_len - ctx_start) : 0
    R4_S_CMP_LT_U32      32, 19
    R4_S_CBRANCH_SCC1    .have_ctx_n
    R4_S_MOV_B32         32, 19                     ; empty ctx range -> [ctx_len, ctx_len)
    R4_S_BRANCH          .phase_query
.have_ctx_n:
    R4_S_SUB_CO_U32      36, 19, 32                 ; s36 = ctx_n
    R4_S_ADD_CO_U32      36, 36, 23
    R4_S_SUB_CO_U32      36, 36, R_IMM(1)           ; ctx_n + n_splits - 1
    ; Use v20, v21 as scratch for DSPARK_UDIV_MOD (v[2:5] holds Q!)
    DSPARK_UDIV_MOD         36, 23, 37, 38, 34, 20, 21 ; s37 = chunk = ceil(ctx_n / n_splits)
    R4_S_MUL_I32         38, 29, 37                 ; s38 = split * chunk
    R4_S_ADD_CO_U32      32, 32, 38                 ; s32 = split_lo = ctx_start + split * chunk
    R4_S_CMP_LT_U32      32, 19
    R4_S_CBRANCH_SCC1    .lo_in_bounds
    R4_S_MOV_B32         32, 19
    R4_S_BRANCH          .phase_query
.lo_in_bounds:
    R4_S_ADD_CO_U32      39, 32, 37                 ; s39 = split_lo + chunk
    R4_S_CMP_LT_U32      39, 19
    R4_S_CBRANCH_SCC1    .ctx_batch4
    R4_S_MOV_B32         39, 19                     ; clamp split_hi to ctx_len

    ; Phase 1: Context ring tokens kp in [s32 .. s39)
    ; Process in 4-token pipelined batches (8 global_load_b64 -> v[24:39]) then 1-token tail
.ctx_batch4:
    R4_S_ADD_CO_U32      33, 32, R_IMM(4)
    R4_S_CMP_GE_U32      39, 33
    R4_S_CBRANCH_SCC0    .ctx_tail

    ; Issue 4 K/V loads from ring slots (s32+t) & ring_mask
    %assign t 0
    %rep 4
        R4_S_ADD_CO_U32  34, 32, R_IMM(t)
        R4_S_AND_B32     34, 34, 22                 ; slot = (kp + t) & ring_mask
        R4_S_MUL_I32     35, 34, 31                 ; slot * n_kv * 256
        R4_V_ADD_NC_U32_E32 40, 35, 1
        BF16_LOAD4       (24 + 4*t), 40, 8,  0      ; K_t -> v[24+4t : 25+4t]
        BF16_LOAD4       (26 + 4*t), 40, 10, 0      ; V_t -> v[26+4t : 27+4t]
        %assign t t+1
    %endrep

    %assign t 0
    %rep 4
        R4_S_WAIT_LOADCNT (6 - 2*t)
        BF16_WIDEN4_INTO 12, (24 + 4*t)
        BF16_WIDEN4_INTO 16, (26 + 4*t)
        DSPARK_GQA_STEP
        %assign t t+1
    %endrep

    R4_S_ADD_CO_U32      32, 32, R_IMM(4)
    R4_S_BRANCH          .ctx_batch4

.ctx_tail:
    R4_S_CMP_LT_U32      32, 39
    R4_S_CBRANCH_SCC0    .phase_query
    R4_S_AND_B32         34, 32, 22
    R4_S_MUL_I32         35, 34, 31
    R4_V_ADD_NC_U32_E32  40, 35, 1
    BF16_LOAD4           12, 40, 8,  0
    BF16_LOAD4           16, 40, 10, 0
    R4_S_WAIT_LOADCNT    0
    BF16_WIDEN4          12
    BF16_WIDEN4          16
    DSPARK_GQA_STEP
    R4_S_ADD_CO_U32      32, 32, R_IMM(1)
    R4_S_BRANCH          .ctx_tail

.phase_query:
    ; Phase 2: Bidirectional query KV tokens q_idx in [0 .. M) — executed only by the last split
    R4_S_SUB_CO_U32      36, 23, R_IMM(1)           ; s36 = n_splits - 1
    R4_S_CMP_EQ_U32      29, 36
    R4_S_CBRANCH_SCC0    .done_attn

    R4_S_MOV_B32         32, R_IMM(0)
.q_lp:
    R4_S_CMP_LT_U32      32, 16
    R4_S_CBRANCH_SCC0    .done_attn
    R4_S_MUL_I32         35, 32, 31
    R4_V_ADD_NC_U32_E32  40, 35, 1
    BF16_LOAD4           12, 40, 12, 0
    BF16_LOAD4           16, 40, 14, 0
    R4_S_WAIT_LOADCNT    0
    BF16_WIDEN4          12
    BF16_WIDEN4          16
    DSPARK_GQA_STEP
    R4_S_ADD_CO_U32      32, 32, R_IMM(1)
    R4_S_BRANCH          .q_lp

.done_attn:
    ; Single-pass (n_splits == 1): normalize O /= l and store BF16 directly to out_ptr
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .store_partial

    R4_V_RCP_F32_E32     11, R_VSRC(11)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 11
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11
    R4_V_MUL_F32_E32     8, R_VSRC(8), 11
    R4_V_MUL_F32_E32     9, R_VSRC(9), 11
    BF16_STORE4          1, 6, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.store_partial:
    ; Split-KV: store unnormalized FP32 O[0..127] + (m, l) to partials_ptr + tgid * 528
    R4_S_MOV_B32_LIT     36, 528
    DSPARK_ADD_MUL_U64      24, 2, 36, 37, 38
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = lane * 16 B (4 FP32)
    R4_GLOBAL_STORE_B32  1, 6, 24, 0
    R4_GLOBAL_STORE_B32  1, 7, 24, 4
    R4_GLOBAL_STORE_B32  1, 8, 24, 8
    R4_GLOBAL_STORE_B32  1, 9, 24, 12
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_GLOBAL_STORE_B32  1, 10, 24, 512
    R4_GLOBAL_STORE_B32  1, 11, 24, 516
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
