; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/muse_tp.inc
; Host-side layout for the tensor-parallel Muse Glimmer engine (-DMG_TP=n).
;
; Rank r of n holds:
;   attn_qkvg rows [Q heads r*NQ .. +NQ | its KV head (K, V) | matching Gate]
;   attn_o    columns of its Q heads (NQ*128 of 4096)
;   ffn_gu    gate and up rows of FFN superblocks [r*FSB, (r+1)*FSB), zero padded
;   ffn_down  the same FFN columns, zero padded
;   output    vocab rows of 64-row groups [n_groups*r/n, n_groups*(r+1)/n)
;   token_embd, all norms and the KV cache of its KV head (replicated).
; O and down produce partial sums, reduced by k_ar_sandwich_q8.
; ============================================================================
%include "mg_tp.inc"

%ifndef MG_TP
%fatal "muse_tp.inc requires -DMG_TP=n"
%endif

%define TP_N            MG_TP
%define TP_NQ           MG_LNQ
%define TP_NKV          MG_LNKV
%define TP_QL           (MG_LNQ * 128)              ; local Q (and Gate) width
%define TP_QKVG         (2 * TP_QL + MG_LNKV * 256) ; local qkvg rows
%define TP_O_SB         (MG_LNQ / 2)                ; attn_o superblocks per row
%define TP_FSB          MG_L_FF_SB                  ; FFN superblocks per rank
%define TP_FL           MG_L_FF                     ; local FFN width (padded)
%define TP_GU           (2 * TP_FL)
%define TP_KV_POS       (MG_LNKV * 256)             ; F16 KV bytes per position
%define TP_SWA_BYTES    (MG_SWA_RING * TP_KV_POS)
%define TP_FULL_BYTES   (MG_MAX_SEQ * TP_KV_POS)
%define TP_ROW_Q4K      (26 * 144)                  ; Q4_K row bytes for K = 6656
%define TP_BMAX         MG_PF_CHUNK                 ; rows per forward
%define TP_AR_PER_FWD   (2 * MG_N_LAYER)

; Per-rank activation slab (VRAM), 64 KiB aligned regions, TP_BMAX rows
%define TA_X            0
%define TA_SUB          (TA_X + TP_BMAX * 26624)
%define TA_X_Q8         (TA_SUB + TP_BMAX * 26624)
%define TA_QKVG         ((TA_X_Q8 + TP_BMAX * 8320 + 0xFFFF) & ~0xFFFF)
%define TA_ATTN_Q8      ((TA_QKVG + TP_BMAX * TP_QKVG * 4 + 0xFFFF) & ~0xFFFF)
%define TA_FFN_GU       ((TA_ATTN_Q8 + TP_BMAX * TP_NQ * 160 + 0xFFFF) & ~0xFFFF)
%define TA_FFN_Q8       ((TA_FFN_GU + TP_BMAX * TP_GU * 4 + 0xFFFF) & ~0xFFFF)
%define TA_LM_PVAL      ((TA_FFN_Q8 + TP_BMAX * (TP_FL / 32) * 40 + 0xFFFF) & ~0xFFFF)
%define TA_LM_PID       (TA_LM_PVAL + 0x10000)
%define TA_ROPE_FREQ    (TA_LM_PID + 0x10000)
%define TA_ATT_ML       (TA_ROPE_FREQ + 0x10000)     ; split-KV (m, l) partials, 1 MiB
%define TA_ATT_O        (TA_ATT_ML + 0x100000)      ; split-KV O partials, 32 MiB
%define TA_ATT_O_BYTES  0x2000000
%define TA_BYTES        (TA_ATT_O + TA_ATT_O_BYTES)

; Shared coherent GTT (mapped by the host and every GPU)
%define SH_TOK_IDS      0x0000                      ; u32[512]
%define SH_ROW_META     0x0800                      ; {u32 pos, u32 slot}[512]
%define SH_OUT          0x1800                      ; per rank 64 B: u32 id, f32 val
%define SH_ROW_CALLS    0x2000                      ; u32[2][512] per-row AR call bases
%define SH_AR_STATUS    0x3000                      ; u32[8] sticky AR status
%define SH_TOPK         0x4000                      ; per rank 8 KiB: f32 val[64][16], u32 idx[64][16]
; k_logit_sample output per rank (g_samp): f32 val[32][512], +0x10000 u32 idx[32][512],
; +0x20000 meta {max, argmax, count, 0}[32]
%define SAMP_RANK_BYTES 0x21000
%define SH_KA           0x20000                     ; per-rank kernarg rings
%define SH_KA_BYTES     0x80000
%define SH_SLOTS        (SH_KA + 8 * SH_KA_BYTES)
%define SH_SLOT_ROW     (3 * TP_N * MG_D_MODEL * 4) ; one row's three-slot ring
%define SH_BYTES        (SH_SLOTS + TP_BMAX * SH_SLOT_ROW)

; A forward has up to DF_B verify rows or MG_MAX_SLOTS decode rows. Two buffers
; hold 32 of them: TA_ATT_O (64 splits of 16 KiB per row) and g_samp.
%if DF_B > 32 || MG_MAX_SLOTS > 32
%fatal "muse_tp.inc: DF_B and MG_MAX_SLOTS must be <= 32 (TA_ATT_O and g_samp hold 32 rows)"
%endif

struc TPRank
    .idx:           resd 1
    .lm_first:      resd 1          ; first vocab row
    .lm_groups:     resd 1          ; 64-row LM groups on this rank
    ._pad0:         resd 1
    .act:           resq 1          ; VRAM activation slab
    .tok_embd:      resq 1          ; full Q4_K token_embd (replicated)
    .output_w:      resq 1          ; Q4_K LM head shard
    .output_norm:   resq 1
    .ka_base:       resq 1          ; GTT kernarg ring
    .ka_ptr:        resq 1
    ._pad1:         resq 2
    .layers:        resb MG_N_LAYER * MGLayer_size
endstruc
