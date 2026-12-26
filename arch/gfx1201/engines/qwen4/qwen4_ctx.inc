; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1201/engines/qwen4/qwen4_ctx.inc - QSA long-context layout and kernel ABI (gfx1151 port, -DQSA_CTX)
;
; This file is the contract between the host (main.asm), the QSA kernels (arch/gfx1151/engines/qwen4ctx/qsa_*.s)
; and the prefill host path (prefill_qwen4.asm). Include it after qwen4_consts.inc.
;
; Reference: llama.cpp v1.1.1 = ggml-org/llama.cpp commit 1579b02545274244eb159d204218d8dfab37baf0.
; Files read (all at that commit): src/models/qwen4exp.cpp (build_inp_kpool, build_qsa_sel, build_attn_qsa,
; build_layer_attn), src/llama-memory-hybrid-idx.{h,cpp} (kpool_layout_update, kpool_build_state,
; set_input_kpool), src/llama-model.cpp (memory types), src/llama-kv-cache.cpp (cell ext), src/llama-batch.cpp
; (M-RoPE text positions), src/llama-graph.cpp (build_rope), ggml/src/ggml.c and ggml-cpu/ops.cpp
; (lightning_indexer), ggml/src/ggml-cuda/{top-k.cu, argsort.cu, lightning-indexer.cu, rope.cu, common.cuh}
; (the HIP backend that runs on Strix Halo).
;
; ---------------------------------------------------------------------------------------------------------
; 1. What llama.cpp computes for one QSA layer (qwen4exp, single sequence, positions 0..n-1 in cache order)
; ---------------------------------------------------------------------------------------------------------
; Model constants: indexer 4 heads x 128, top_k 2048, compress ratio (kpool) 4, so 512 blocks of 4 cells.
; For the token at position (rank) r:
;   k_raw[r]  = index_k_proj . x            (BF16 weights, f32 x; NO norm, NO rope), stored F16 (cache type_k)
;   q[r][h]   = rope(rms_norm(index_q_proj . x)[h] * index_q_norm, r)      h = 0..3, f32
;   block j   = cells 4j..4j+3. Its pooled key, computed when cell 4j+3 is written:
;               pooled[j] = f16( rope( rms_norm( (((k0 + k1) + k2) + k3) * 0.25 ) * index_k_norm, 4j ) )
;               (the 0.25 scale comes before the norm; it matters through eps)
;               with k0..k3 the F16 raw keys of the 4 members read back as f32.
;   visible blocks for row r: nv = (r + 1) >> 2   (blocks that end at or before r; includes the block r completes)
;   tail cells for row r:     n_tail = (r + 1) & 3: cells r - n_tail + 1 .. r  (always kept)
;   score[j]  = sum_{h=0..3} max(q[r][h] . pooled[j], 0) * (1/sqrt(128))  for j < nv, -inf otherwise
;   ncols     = llama's padded pool count of the ubatch = max(64, pad64(((p0 + nrows) >> 2) + 1)), where
;               p0 + nrows is the number of cells in the cache after the ubatch is written
;   n_top     = min(ncols, 512) blocks by ggml_top_k on the HIP backend:
;               ncols <= 1024: bitonic argsort (descending) of all ncols columns, padded to next pow2, first n_top
;                              entries (argsort.cu k_argsort_f32_i32; the tie order is the network's)
;               ncols  > 1024: radix select on order-preserving u32 keys, 4 passes of 8 bits; keys above the
;                              threshold always, ties at the threshold in increasing column order (top-k.cu)
;   live      = selected blocks with a finite score (j < nv). When nv <= 512 every visible block is selected,
;               so the selection is exactly all cells 0..r ("dense"; every position r <= 2050 is dense).
;   attention = softmax over the kept cells (live blocks' 4 cells + tail) of (Q . K) * 1/16, times V,
;               times sigmoid(gate): the same math as Plasm's dense k_gqa_gate_fast over all cells.
; Rope (all three uses): NeoX pairs (i, i + 32), i = 0..31, on dims 0..63; text M-RoPE positions are [p,p,p,0]
; and the pooled key's are [4j,4j,4j,4j] (ext.x = ext.y = p for text cells), so with sections [11,11,10,0]
; (32 pairs, all in t/h/w) every pair rotates by p: theta_i = f32(p) * f32(powf(theta_scale, i)),
; theta_scale = powf(1e7, -2/64). The qsa kernels compute theta in f32 exactly so and reduce it in f64
; before v_sin/v_cos (Plasm's k_qk_norm_rope uses f32 turns, which drifts beyond a few thousand positions).
;
; Precision stored by llama.cpp (llama-server default cache_type_k = cache_type_v = f16, indexer cache = type_k):
;   K, V: F16. Indexer raw keys and pooled keys: F16 (one F16[256] row per cell: raw | pooled).
; Stored by Plasm here:
;   Default (F32 KV): K, V F32 (2048 B/pos each; 4416 B/pos/layer, 48,576 B/pos across 11 layers).
;   With -DQSA_KV_F16 (default for gfx1201, gfx1151, gfx1100): K, V F16 RNE (1024 B/pos each; 2368 B/pos/layer,
;   26,048 B/pos across 11 layers — matching llama.cpp default cache_type_k=f16, cache_type_v=f16
;   while keeping Q and softmax weights in F32 via v_fma_mix_f32).
;   Indexer raw and pooled keys are always F16 (f32 -> f16 RNE at store).
;
; ---------------------------------------------------------------------------------------------------------
; 2. Context store (one KFD BO "g_ctx", contiguous VA made of 1 GiB chunks, sized by Q4_MAX_SEQ)
; ---------------------------------------------------------------------------------------------------------
; 11 attention layers: ctx layer L = Q4Layer.state_idx (trunk QSA layers 3,7,..,39 -> 0..9, MTP blk.40 -> 10).
; The MTP layer has its own position space (Plasm's MTP pos = the trunk position whose h it reads).
; Per layer L at g_ctx + L * CTX_LAYER_STRIDE:
;   +CTX_K_OFF   K  f32 [Q4_MAX_SEQ][2 kv heads][256]     2048 B per position (Plasm's layout, unchanged)
;   +CTX_V_OFF   V  f32 [Q4_MAX_SEQ][2][256]              2048 B per position
;   +CTX_IK_OFF  IK f16 [Q4_MAX_SEQ][128]   raw indexer keys, 256 B per position
;   +CTX_IP_OFF  IP f16 [Q4_MAX_SEQ/4][128] pooled keys of block j = positions 4j..4j+3, 64 B per position
; Then the per-launch score scratch (depends on Q4_MAX_SEQ):
;   +CTX_SCORES_OFF  f32 [QSA_B_MAX][QSA_NPOOL_CAP]       llama's indexer_score rows (mask applied)
; Every entry is position-indexed and append-only: an MTP rollback needs no checkpoint of K/V/IK/IP.
; A rejected position is rewritten before any row can read it, and block j is re-pooled whenever position
; 4j+3 is (re)written, from the then-current raw keys (invariant: IP[j] valid iff written after IK[4j..4j+3]).
;
; Memory per position: 11 x (2048 + 2048 + 256 + 64) = 48,576 B, plus 8 B of score scratch = 48,584 B.
;   Q4_MAX_SEQ   16,384:   0.74 GiB      131,072:   5.93 GiB      1,048,576:  47.44 GiB
; Box (halo, 128 GB, GTT limit ~121 GiB): weights 21.7 GiB + state BO 0.625 GiB (7 x 64 MiB slots inside) +
; draft head 72 MiB + indexer weights 27.5 MiB + code/arena 1.4 MiB = ~22.45 GiB. Left ~98.5 GiB = 2.17M
; positions. The model's context_length (1,048,576) is the binding limit: Q4_MAX_SEQ = 1,048,576 uses
; ~70 GiB of GTT in total. Default build: Q4_MAX_SEQ = 16,384 (override -DQ4_MAX_SEQ=N, N a multiple of 1024).
;
; Bytes read per token per QSA layer at context n (decode, B = 1):
;   indexer scoring: n/4 pooled keys x 256 B = 64 B per position (all blocks, every step)
;   gathered attention: min(n, 2051) cells x 2 kv heads x (1 KiB K + 1 KiB V) <= 8.4 MB
;
; ---------------------------------------------------------------------------------------------------------
; 3. Per-launch scratch (state BO, the former ST_KV_K/ST_KV_V region, fixed size, QSA_B_MAX rows)
; ---------------------------------------------------------------------------------------------------------
;   ACT_QSA_IQK      f32 [8][640]        indexer GEMV out: q (4 x 128) | k_raw (128), row stride 2560 B
;   ACT_QSA_IQ       f32 [8][4][128]     normed + roped indexer q, row stride 2048 B
;   ACT_QSA_SEL      u32 [8][1024]       selection rows (QSA_SEL_STRIDE = 4096 B):
;                      [0] n_live  [1] nv  [2] mode (0 dense, 1 bitonic, 2 radix)  [3] radix threshold key
;                      [4 .. 4 + n_live) selected block ids, ascending
;   ACT_QSA_PART_ML  f32 [8][16][QSA_NCH][2]    per-chunk running max (log2 domain) and sum
;   ACT_QSA_PART_O   f32 [8][16][QSA_NCH][256]  per-chunk unnormalized output
;
; ---------------------------------------------------------------------------------------------------------
; 4. Kernels and launch order for one QSA layer, nrows rows at positions p0 .. p0+nrows-1 (1 <= nrows <= 8)
; ---------------------------------------------------------------------------------------------------------
;   a. Q / K / V GEMVs (Plasm's, unchanged) and the indexer GEMV on the concatenated BF16 [640 x 2048]
;      weight (Q4Layer.idx_qk; Plasm's k_gemv_bf16, B = 1 or B_VERIFY mode) -> ACT_QSA_IQK, all in parallel.
;   b. k_qsa_qk_rope   (barrier) Q/gate split, Q/K RMSNorm, accurate RoPE, K/V store at p0 + row.
;   c. k_qsa_iprep     (no barrier: needs only a.) indexer q norm + rope -> ACT_QSA_IQ; raw k -> IK;
;                       pooled keys of the blocks this launch completes -> IP.
;   d. only if ((p0 + nrows) >> 2) > 512 (some row is sparse):
;      k_qsa_score     (barrier) scores of blocks 0 .. nv_max-1 for every row -> CTX scores
;      k_qsa_topk      (barrier) selection rows -> ACT_QSA_SEL
;   e. k_qsa_attn      (barrier) split-K gathered attention partials (64 cells per chunk)
;   f. k_qsa_combine   (barrier) merge chunks, / sum, * sigmoid(gate) -> ACT_ATTN_OUT f32 [rows][16][256]
;   then Plasm's run_quant_q8_1 + attn_output GEMV as before.
; Decode (main.asm qsa_attn_layer and qsa_attn_layer_cb) replaces e and f by one dense launch (k_qsa_attn_pf, or
; k_gqa_gate_fast with F32 K/V) for a row with pos + 1 <= QSA_SHORT_CELLS. The dense launch and e + f do not
; round alike, so the choice is made per row from that row's position alone, never from the other rows of
; the step or the other slots of a fused pass: a row gets the same attention kernel in an MTP step, a
; DFlash-2 step and a fused SERVE_CB pass.
; Prefill (prefill_qwen4.asm): call c..f per group of <= 8 rows in position order (each group sees the raw keys and pooled
; keys of earlier groups), with ncols = llama's value for its ubatch if exact tie order matters.
; ============================================================================

%ifndef QWEN4_CTX_INC
%define QWEN4_CTX_INC

; --- QSA model constants ---
%define QSA_IDX_HEADS       4
%define QSA_IDX_DIM         128
%define QSA_IDX_ROWS        640         ; 4*128 q rows + 128 k rows in the concatenated BF16 weight
%define QSA_KPOOL           4
%define QSA_TOPB            512         ; top_k 2048 / kpool 4 blocks
%define QSA_DENSE_NV        512         ; nv <= 512: every visible block is selected
%define QSA_SHORT_CELLS     512         ; decode row with pos + 1 <= 512: one dense launch (section 4)
; qsa_attn_layer does not offset the selection rows of a step that straddles the boundary (up to 8 rows)
%if QSA_SHORT_CELLS + 7 > (4 * QSA_DENSE_NV + 3)
%error "QSA_SHORT_CELLS: a step that holds a short row must hold no sparse row"
%endif
%define QSA_B_MAX           64          ; rows per QSA launch (fills all 64 R9700 CUs on topk, 8x less score IP traffic)
%define QSA_CHUNK           64          ; cells per attention chunk
%define QSA_NCH             33          ; ceil((4*512 + 3) / 64) chunks per row
%define QSA_CTX_LAYERS      11          ; 10 trunk QSA layers + MTP blk.40
%define QSA_IDX_SCALE_F32   0x3DB504F3  ; 1/sqrt(128)

; --- Context store (g_ctx) ---
%ifdef QSA_KV_F16
%define CTX_K_OFF           0
%define CTX_V_OFF           (Q4_MAX_SEQ * 1024)
%define CTX_IK_OFF          (Q4_MAX_SEQ * 2048)
%define CTX_IP_OFF          (Q4_MAX_SEQ * 2304)
%define CTX_LAYER_STRIDE    (Q4_MAX_SEQ * 2368)
%else
%define CTX_K_OFF           0
%define CTX_V_OFF           (Q4_MAX_SEQ * 2048)
%define CTX_IK_OFF          (Q4_MAX_SEQ * 4096)
%define CTX_IP_OFF          (Q4_MAX_SEQ * 4352)
%define CTX_LAYER_STRIDE    (Q4_MAX_SEQ * 4416)
%endif
%define QSA_NPOOL_CAP       (Q4_MAX_SEQ / 4 + 64)          ; >= max llama ncols = pad64(MAX_SEQ/4 + 1)
%define CTX_SCORES_OFF      (QSA_CTX_LAYERS * CTX_LAYER_STRIDE)
%define CTX_TOTAL_RAW       (CTX_SCORES_OFF + QSA_B_MAX * QSA_NPOOL_CAP * 4)
%define CTX_TOTAL           ((CTX_TOTAL_RAW + 0xFFFF) & ~0xFFFF)
; Sushi-style 8.5-bit affine KV8 layout (bits=8, group_size=64; active at runtime when g_wmma_i8 == 1):
;   q_u8[256] = 512 B/pos (2 KV heads) + sb_f16[4] = 32 B/pos (2 KV heads) = 544 B/pos per K and V;
;   + 256 B IK + 64 B IP = 1,408 B/pos/layer (1.68x smaller than FP16 2,368 B/pos/layer; 15.13 GiB at 1M ctx)
%define CTX_KV8_K_OFF           0
%define CTX_KV8_SB_OFF          (Q4_MAX_SEQ * 512)
%define CTX_KV8_V_OFF           (Q4_MAX_SEQ * 544)
%define CTX_KV8_IK_OFF          (Q4_MAX_SEQ * 1088)
%define CTX_KV8_IP_OFF          (Q4_MAX_SEQ * 1344)
%define CTX_KV8_LAYER_STRIDE    (Q4_MAX_SEQ * 1408)
%define CTX_KV8_SCORES_OFF      (QSA_CTX_LAYERS * CTX_KV8_LAYER_STRIDE)
%define CTX_KV8_TOTAL_RAW       (CTX_KV8_SCORES_OFF + QSA_B_MAX * QSA_NPOOL_CAP * 4)
%define CTX_KV8_TOTAL           ((CTX_KV8_TOTAL_RAW + 0xFFFF) & ~0xFFFF)
%define CTX_CHUNK           0x40000000  ; allocated as contiguous 1 GiB BOs (the last one smaller)

; --- Per-launch scratch in the state BO (former ST_KV_K / ST_KV_V region 0x1C000000..0x22000000) ---
%define ACT_QSA_IQK         0x1C000000  ; f32 [64][640]           (160 KiB, padded to 192 KiB)
%define ACT_QSA_IQK_STRIDE  2560
%define ACT_QSA_IQ          0x1C030000  ; f32 [512][4][128]       (1 MiB; holds full PF_C=512 1-launch iprep)
%define ACT_QSA_IQ_STRIDE   2048
%define ACT_QSA_SEL         0x1C130000  ; u32 [512][1024]         (2 MiB; holds full PF_C=512 1-launch attn_pf)
%define QSA_SEL_STRIDE      4096
%define ACT_QSA_PART_ML     0x1C330000  ; f32 [64][16][33][2]     (264 KiB, padded to 320 KiB)
%define ACT_QSA_PART_O      0x1C380000  ; f32 [64][16][33][256]   (33 MiB, ends 0x1E480000 << 0x22000000)

; --- Kernarg layouts (all <= KSLOT_KERNARG_STRIDE = 128 B) ---
; k_qsa_qk_rope   block 32, grid nrows*18*32 (wg = row*18 + h; h < 16 Q head, 16..17 KV head), lds 0
%define KA_QR_Q_OUT         0x00        ; u64 f32 [rows][16][256]
%define KA_QR_GATE_OUT      0x08        ; u64 f32 [rows][16][256]
%define KA_QR_QFULL         0x10        ; u64 f32 [rows][8192]  (per head: q 256 | gate 256)
%define KA_QR_K_IN          0x18        ; u64 f32 [rows][512]   (row stride 2048 B)
%define KA_QR_V_IN          0x20        ; u64 f32 [rows][512]
%define KA_QR_K_CACHE       0x28        ; u64 ctx layer + CTX_K_OFF
%define KA_QR_V_CACHE       0x30        ; u64 ctx layer + CTX_V_OFF
%define KA_QR_Q_NORM        0x38        ; u64 f32 [256]
%define KA_QR_K_NORM        0x40        ; u64 f32 [256]
%define KA_QR_POS0          0x48        ; u32
%define KA_QR_NROWS         0x4C        ; u32
%define KA_QR_SIZE          0x50
; k_qsa_iprep     block 256, grid 256 (one workgroup), lds 4096
%define KA_IP_IQK           0x00        ; u64 ACT_QSA_IQK
%define KA_IP_IQ_OUT        0x08        ; u64 ACT_QSA_IQ
%define KA_IP_IK            0x10        ; u64 ctx layer + CTX_IK_OFF
%define KA_IP_IP            0x18        ; u64 ctx layer + CTX_IP_OFF
%define KA_IP_Q_NORM        0x20        ; u64 f32 [128] index_q_norm
%define KA_IP_K_NORM        0x28        ; u64 f32 [128] index_k_norm
%define KA_IP_POS0          0x30        ; u32
%define KA_IP_NROWS         0x34        ; u32
%define KA_IP_SIZE          0x38
; k_qsa_score     block 128, grid ceil(nv_max/128)*128 (one key per lane), lds 0 (q via scalar loads)
%define KA_SC_IQ            0x00        ; u64 ACT_QSA_IQ
%define KA_SC_IP            0x08        ; u64 ctx layer + CTX_IP_OFF
%define KA_SC_SCORES        0x10        ; u64 g_ctx + CTX_SCORES_OFF
%define KA_SC_POS0          0x18        ; u32
%define KA_SC_NROWS         0x1C        ; u32
%define KA_SC_STRIDE        0x20        ; u32 score row stride in floats (QSA_NPOOL_CAP)
%define KA_SC_NV_MAX        0x24        ; u32 (p0 + nrows) >> 2
%define KA_SC_SIZE          0x28
; k_qsa_topk      block 1024, grid nrows*1024 (one workgroup per row), lds 40960 (34304 static);
;                 needs score_stride >= nv + 64 (QSA_NPOOL_CAP guarantees it)
%define KA_TK_SCORES        0x00        ; u64
%define KA_TK_SEL           0x08        ; u64 ACT_QSA_SEL
%define KA_TK_POS0          0x10        ; u32
%define KA_TK_NROWS         0x14        ; u32
%define KA_TK_STRIDE        0x18        ; u32 score row stride in floats
%define KA_TK_NCOLS         0x1C        ; u32 llama's ncols (see section 1)
%define KA_TK_SIZE          0x20
; k_qsa_attn      block 256 (wave w = q head g*8 + w), grid nrows*2*QSA_NCH*256, lds 0
;                 wg = (row*2 + g)*QSA_NCH + chunk; chunks at or past the row's cell count exit at once
%define KA_AT_Q             0x00        ; u64 f32 [rows][16][256]
%define KA_AT_K_CACHE       0x08        ; u64
%define KA_AT_V_CACHE       0x10        ; u64
%define KA_AT_SEL           0x18        ; u64 ACT_QSA_SEL (read only for rows with nv > 512)
%define KA_AT_PART_O        0x20        ; u64
%define KA_AT_PART_ML       0x28        ; u64
%define KA_AT_POS0          0x30        ; u32
%define KA_AT_NROWS         0x34        ; u32
%define KA_AT_SCALE         0x38        ; f32 1/16
%define KA_AT_SIZE          0x40
; k_qsa_combine   block 32, grid nrows*16*32 (wg = row*16 + h), lds 0
%define KA_CB_OUT           0x00        ; u64 f32 [rows][16][256] (ACT_ATTN_OUT)
%define KA_CB_GATE          0x08        ; u64 f32 [rows][16][256]
%define KA_CB_PART_O        0x10        ; u64
%define KA_CB_PART_ML       0x18        ; u64
%define KA_CB_POS0          0x20        ; u32
%define KA_CB_NROWS         0x24        ; u32
%define KA_CB_SIZE          0x28
; k_qsa_attn_pf   block 256 (8 waves = 8 q heads per kv head), grid nrows*2*256, lds 0
%define KA_APF_OUT          0x00        ; u64 f32 [rows][16][256]
%define KA_APF_Q            0x08        ; u64 f32 [rows][16][256]
%define KA_APF_K_CACHE      0x10        ; u64 ctx layer + CTX_K_OFF
%define KA_APF_V_CACHE      0x18        ; u64 ctx layer + CTX_V_OFF
%define KA_APF_GATE         0x20        ; u64 f32 [rows][16][256]
%define KA_APF_SEL          0x28        ; u64 ACT_QSA_SEL [rows][1024]
%define KA_APF_POS0         0x30        ; u32
%define KA_APF_NROWS        0x34        ; u32
%define KA_APF_SCALE        0x38        ; f32 (0x3D800000)
%define KA_APF_SIZE         0x40

; Cells kept for row r (both attention kernels use this):
;   nv = (r+1) >> 2;  dense if nv <= 512: n_cells = r+1, cell(i) = i
;   else n_cells = 2048 + ((r+1) & 3), cell(i) = 4*blk[i>>2] + (i&3) for i < 2048, 4*nv + (i-2048) after.
;   n_chunks = ceil(n_cells / 64)

%endif
