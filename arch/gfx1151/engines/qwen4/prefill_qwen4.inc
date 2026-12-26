; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; arch/gfx1151/engines/qwen4/prefill_qwen4.inc - chunked prefill (gfx1151 port): sizes and layouts
; (overlay: build_qwen4.sh copies it over the shared arch/gfx1201/engines/qwen4/prefill_qwen4.inc)
;
; One prefill chunk = up to PF_C prompt tokens through all 40 layers + the blk.40 MTP KV rows.
; Activation rows keep the per-token strides of Plasm's B=4 verify layout (qwen4_consts.inc ACT_*),
; so Plasm's row-generic kernels (k_hc_norm, k_hc_pre_mix, k_hc_combine, k_scale_silu, k_init_hc,
; k_qk_norm_rope, k_moe_router, k_swiglu, k_quant_q8_1) run on n rows unchanged.
; ============================================================================
%ifndef PREFILL_QWEN4_INC
%define PREFILL_QWEN4_INC

%ifndef PF_C
%define PF_C                    512         ; rows per chunk (multiple of 16; build constant)
%endif
%if (PF_C % 16) != 0 || PF_C < 16 || PF_C > 4096
%error "PF_C must be a multiple of 16 in 16..4096"
%endif
%ifndef PF_GEMV_FALLBACK
%if PF_C != 128 && PF_C != 256 && PF_C != 512 && PF_C != 1024 && PF_C != 2048 && PF_C != 4096
%error "the pf_gemm kernels exist for PF_C = 128, 256, 512, 1024, 2048, 4096 (or build with -DPF_GEMV_FALLBACK)"
%endif
%endif
%ifndef PF_QSA_G
%define PF_QSA_G                512         ; rows per QSA score / top-k launch (multiple of 8 dividing 512)
%endif
%if (PF_QSA_G % 8) != 0 || (512 % PF_QSA_G) != 0
%error "PF_QSA_G must be a multiple of 8 that divides 512"
%endif
; PF_MOE_C (see the prefill_qwen4.asm header): rows per qwen4_prefill_chunk call. The routed MoE grouping and
; expert GEMMs run once per layer over all of them; everything else (trunk, router, shared expert, MTP) runs
; in pieces of PF_C rows, in token order. Without -DPF_MOE_C it equals PF_C (one piece); build_qwen4.sh
; passes 8192 for PF_C 512..4096.
%ifndef PF_MOE_C
%define PF_MOE_C                PF_C
%endif
%if (PF_MOE_C % PF_C) != 0 || PF_MOE_C > 16384
%error "PF_MOE_C must be a multiple of PF_C, at most 16384"
%endif
%if PF_MOE_C != PF_C
%if (PF_C % 512) != 0
%error "PF_MOE_C > PF_C needs PF_C a multiple of 512 (QSA top-k ubatch rule, pieces at p*PF_C)"
%endif
%ifdef PF_GEMV_FALLBACK
%error "PF_MOE_C > PF_C needs the pf_gemm build (no PF_GEMV_FALLBACK)"
%endif
%endif
; The pf_gemm build runs the dense prefill GEMMs as f16 WMMA and keeps QKVZ as f16 rows (PF_H16); the GEMV fallback
; writes f32 QKVZ rows, which the f16 scan / conv kernels would misread. Exactly one of the two.
%ifdef PF_GEMV_FALLBACK
%ifdef PF_H16
%error "PF_H16 (f16 QKVZ rows) does not work with PF_GEMV_FALLBACK (f32 rows): build with one of them"
%endif
%else
%ifndef PF_H16
%error "the pf_gemm prefill build needs PF_H16 (the iu8 dense path is not supported)"
%endif
%endif
%define PF_SYNC_DISPS           2000        ; sync before the PM4 ring (~4365) or kernarg ring (5632) fills

; --- per-token strides (bytes) ---
%define PFS_RES_HC      32768       ; f32 [4][2048]
%define PFS_XN          32768
%define PFS_XN_Q8       10240       ; Q8_1 [4][2048]
%define PFS_CUR         8192        ; f32 [2048]
%define PFS_CUR_Q8      2560
%define PFS_LO_INJ      2048        ; f32 [260] in a 512-float row (inject[0..3] at +1024)
%define PFS_LO_Q8       320
%define PFS_HC_GATE     32768
%define PFS_QKVZ        49152       ; f32 [12288]: qkv 8192 | z 4096
%define PFS_BA          256         ; f32 [64]
%define PFS_MIX_Q8      5120        ; Q8_1 [4096]
%define PFS_BLOCK_OUT   8192
%define PFS_QFULL       32768       ; f32 [16][512]
%define PFS_ATTN_Q      16384       ; f32 [16][256]
%define PFS_ATTN_GATE   16384
%define PFS_ATTN_K      2048        ; f32 [2][256]
%define PFS_ATTN_V      2048
%define PFS_ATTN_OUT    16384
%define PFS_PLE_KEY     32768
%define PFS_PLE_VAL     8192
%define PFS_PLE_GATED   32768
%define PFS_PLE_NORMED  32768
%define PFS_ROUTER      1024        ; f32 [256]
%define PFS_TOPK        32          ; u32 [8] / f32 [8]
%define PFS_EXP         16384       ; f32 [8][512]
%define PFS_EXP_G_Q8    5120        ; Q8_1 [8][512]
%define PFS_MOE_OUT     8192
%define PFS_SHEXP_OUT   8192
%define PFS_SHEXP_GATE  16
%define PFS_SHEXP       2048        ; f32 [512]
%define PFS_SHEXP_G_Q8  640
%define PFS_MTP_E_Q8    2560
%define PFS_MTP_H_Q8    10240
%define PFS_MTP_EH_Q8   20480       ; 4 rows of [e_q8 | h_q8(c)] (5120 B each)
%define PFS_IQK         2560        ; QSA indexer GEMV out: q 4x128 | k_raw 128 (qwen4_ctx.inc ACT_QSA_IQK)
%define PFS_LO_PACK     1040        ; pf_gemm hc_dn output [C][260] (inject[0..3] at +1024)
%define PFS_HC_RSTD     16          ; pf_hc_cn rstd f32 [4] per token (read by pf_gemm_hc_upmix)
%define PFS_IQ_Q        2048        ; pf_gemm indexer q output [C][512]
%define PFS_IQ_K        512         ; pf_gemm indexer k output [C][128]
%define PFS_SLOT        32          ; pf_gemm MoE: slot_tok / slot_w / tok_slot, 8 x 4 B per token
%define PFS_H_MOE       8192        ; pf_gemm MoE gate/up H: 8 slots x f16[512] (1024 B) or Q8_1 (640 B) per token
%define PFS_YPAIR       65536       ; pf_gemm MoE down Ypair: 8 slots x f16[2048] (32768 B) or f32[2048] (65536 B)

; --- offsets in the prefill activation BO (each region PF_C rows, 64 KiB aligned) ---
%define PF_ALIGN(x)     (((x) + 0xFFFF) & ~0xFFFF)
; PF_C > 2048: the BO is over 2 GiB, more than a signed 32-bit displacement reaches; pf_bo then holds
; BO + PF_BO_BIAS and the PFA_* offsets start at -PF_BO_BIAS, so every [base+PFA_*] stays within +-2 GiB
%if PF_C > 2048
%define PF_BO_BIAS      0x40000000
%else
%define PF_BO_BIAS      0
%endif
; PF_MOE_C > PF_C: the routed-MoE regions (TOPK_* .. YPAIR) live in pf_obo, so the per-piece blocks leave
; them out (PF_PMOE = 0: zero size, and the names are undefined below, so a stray use fails to assemble).
%if PF_MOE_C == PF_C
%define PF_PMOE         1
%else
%define PF_PMOE         0
%endif
%xdefine PFA_RES_HC      (0 - PF_BO_BIAS)
%xdefine PFA_XN          (PFA_RES_HC      + PF_ALIGN(PF_C * PFS_RES_HC))
%xdefine PFA_XN_Q8       (PFA_XN          + PF_ALIGN(PF_C * PFS_XN))
%xdefine PFA_CUR         (PFA_XN_Q8       + PF_ALIGN(PF_C * PFS_XN_Q8))
%xdefine PFA_CUR_Q8      (PFA_CUR         + PF_ALIGN(PF_C * PFS_CUR))
%xdefine PFA_LO_INJ      (PFA_CUR_Q8      + PF_ALIGN(PF_C * PFS_CUR_Q8))
%xdefine PFA_LO_Q8       (PFA_LO_INJ      + PF_ALIGN(PF_C * PFS_LO_INJ))
%xdefine PFA_HC_GATE     (PFA_LO_Q8       + PF_ALIGN(PF_C * PFS_LO_Q8))
%xdefine PFA_QKVZ        (PFA_HC_GATE     + PF_ALIGN(PF_C * PFS_HC_GATE))
%xdefine PFA_BA          (PFA_QKVZ        + PF_ALIGN(PF_C * PFS_QKVZ))
%xdefine PFA_MIX_Q8      (PFA_BA          + PF_ALIGN(PF_C * PFS_BA))
%xdefine PFA_BLOCK_OUT   (PFA_MIX_Q8      + PF_ALIGN(PF_C * PFS_MIX_Q8))
%xdefine PFA_QFULL       (PFA_BLOCK_OUT   + PF_ALIGN(PF_C * PFS_BLOCK_OUT))
%xdefine PFA_ATTN_Q      (PFA_QFULL       + PF_ALIGN(PF_C * PFS_QFULL))
%xdefine PFA_ATTN_GATE   (PFA_ATTN_Q      + PF_ALIGN(PF_C * PFS_ATTN_Q))
%xdefine PFA_ATTN_K      (PFA_ATTN_GATE   + PF_ALIGN(PF_C * PFS_ATTN_GATE))
%xdefine PFA_ATTN_V      (PFA_ATTN_K      + PF_ALIGN(PF_C * PFS_ATTN_K))
%xdefine PFA_ATTN_OUT    (PFA_ATTN_V      + PF_ALIGN(PF_C * PFS_ATTN_V))
%xdefine PFA_PLE_KEY     (PFA_ATTN_OUT    + PF_ALIGN(PF_C * PFS_ATTN_OUT))
%xdefine PFA_PLE_VAL     (PFA_PLE_KEY     + PF_ALIGN(PF_C * PFS_PLE_KEY))
%xdefine PFA_PLE_GATED   (PFA_PLE_VAL     + PF_ALIGN(PF_C * PFS_PLE_VAL))
%xdefine PFA_PLE_NORMED  (PFA_PLE_GATED   + PF_ALIGN(PF_C * PFS_PLE_GATED))
%xdefine PFA_ROUTER      (PFA_PLE_NORMED  + PF_ALIGN(PF_C * PFS_PLE_NORMED))
%xdefine PFA_TOPK_IDS    (PFA_ROUTER      + PF_ALIGN(PF_C * PFS_ROUTER))
%xdefine PFA_TOPK_W      (PFA_TOPK_IDS    + PF_ALIGN(PF_C * PFS_TOPK) * PF_PMOE)
%xdefine PFA_EXP_GATE    (PFA_TOPK_W      + PF_ALIGN(PF_C * PFS_TOPK) * PF_PMOE)
%xdefine PFA_EXP_UP      (PFA_EXP_GATE    + PF_ALIGN(PF_C * PFS_EXP) * PF_PMOE)
%xdefine PFA_EXP_G_Q8    (PFA_EXP_UP      + PF_ALIGN(PF_C * PFS_EXP) * PF_PMOE)
%xdefine PFA_MOE_OUT     (PFA_EXP_G_Q8    + PF_ALIGN(PF_C * PFS_EXP_G_Q8) * PF_PMOE)
%xdefine PFA_SHEXP_OUT   (PFA_MOE_OUT     + PF_ALIGN(PF_C * PFS_MOE_OUT) * PF_PMOE)
%xdefine PFA_SHEXP_GATE  (PFA_SHEXP_OUT   + PF_ALIGN(PF_C * PFS_SHEXP_OUT))
%xdefine PFA_SHEXP_G     (PFA_SHEXP_GATE  + PF_ALIGN(PF_C * PFS_SHEXP_GATE))
%xdefine PFA_SHEXP_U     (PFA_SHEXP_G     + PF_ALIGN(PF_C * PFS_SHEXP))
%xdefine PFA_SHEXP_G_Q8  (PFA_SHEXP_U     + PF_ALIGN(PF_C * PFS_SHEXP))
%xdefine PFA_MTP_E_Q8    (PFA_SHEXP_G_Q8  + PF_ALIGN(PF_C * PFS_SHEXP_G_Q8))
%xdefine PFA_MTP_H_Q8    (PFA_MTP_E_Q8    + PF_ALIGN(PF_C * PFS_MTP_E_Q8))
%xdefine PFA_MTP_EH_Q8   (PFA_MTP_H_Q8    + PF_ALIGN(PF_C * PFS_MTP_H_Q8))
%xdefine PFA_IQK         (PFA_MTP_EH_Q8   + PF_ALIGN(PF_C * PFS_MTP_EH_Q8))
%xdefine PFA_LO_PACK     (PFA_IQK         + PF_ALIGN(PF_C * PFS_IQK))
%xdefine PFA_IQ_Q        (PFA_LO_PACK     + PF_ALIGN(PF_C * PFS_LO_PACK))
%xdefine PFA_IQ_K        (PFA_IQ_Q        + PF_ALIGN(PF_C * PFS_IQ_Q))
%xdefine PFA_SLOT_TOK    (PFA_IQ_K        + PF_ALIGN(PF_C * PFS_IQ_K))
%xdefine PFA_SLOT_W      (PFA_SLOT_TOK    + PF_ALIGN(PF_C * PFS_SLOT) * PF_PMOE)
%xdefine PFA_TOK_SLOT    (PFA_SLOT_W      + PF_ALIGN(PF_C * PFS_SLOT) * PF_PMOE)
%xdefine PFA_EINFO       (PFA_TOK_SLOT    + PF_ALIGN(PF_C * PFS_SLOT) * PF_PMOE)         ; {u32 off, u32 cnt}[256]
%xdefine PFA_H_MOE       (PFA_EINFO       + 0x10000 * PF_PMOE)
%xdefine PFA_YPAIR       (PFA_H_MOE       + PF_ALIGN(PF_C * PFS_H_MOE) * PF_PMOE)
%xdefine PFA_DUMMY       (PFA_YPAIR       + PF_ALIGN(PF_C * PFS_YPAIR) * PF_PMOE)  ; unused f32 outputs (8 KiB rows)
%xdefine PFA_ENORM4      (PFA_DUMMY       + PF_ALIGN(PF_C * 8192))            ; blk.40 enorm x 4 (for k_hc_norm)
; QSA scratch (pf_qsa_groups): indexer q and selection of every row, scores of one group of PF_QSA_G rows
; (qwen4_ctx.inc ACT_QSA_* layouts with more rows)
%define PFS_QSA_IQ      2048        ; f32 [4][128]
%define PFS_QSA_SEL     4096        ; u32 [1024] (QSA_SEL_STRIDE)
%define PFS_QSA_SC      ((Q4_MAX_SEQ / 4 + 64) * 4)                         ; f32 [QSA_NPOOL_CAP]
%xdefine PFA_QSA_IQ      (PFA_ENORM4      + 0x10000)
%xdefine PFA_QSA_SEL     (PFA_QSA_IQ      + PF_ALIGN(PF_C * PFS_QSA_IQ))
%xdefine PFA_QSA_SC      (PFA_QSA_SEL     + PF_ALIGN(PF_C * PFS_QSA_SEL))
%xdefine PFA_HC_RSTD     (PFA_QSA_SC      + PF_ALIGN(PF_QSA_G * PFS_QSA_SC))
%xdefine PFA_GDN_SCR     (PFA_HC_RSTD     + PF_ALIGN(PF_C * PFS_HC_RSTD))  ; pf_gdn_scan q/k rows: [32 v-heads][16][256] f32
%xdefine PF_BO_SIZE      (PFA_GDN_SCR     + PF_ALIGN(32 * 16384) + PF_BO_BIAS)
%if (PF_BO_SIZE - PF_BO_BIAS) >= 0x80000000
%error "prefill activation layout: the last PFA_* region ends past +2 GiB of pf_bo (signed 32-bit displacements)"
%endif
%if PF_MOE_C != PF_C
%undef PFA_TOPK_IDS
%undef PFA_TOPK_W
%undef PFA_EXP_GATE
%undef PFA_EXP_UP
%undef PFA_EXP_G_Q8
%undef PFA_MOE_OUT
%undef PFA_SLOT_TOK
%undef PFA_SLOT_W
%undef PFA_TOK_SLOT
%undef PFA_EINFO
%undef PFA_H_MOE
%undef PFA_YPAIR
%endif
; pf_qsa_fattn's K/V split (its own BO pf_kvs, not pf_bo): per QSA layer KS f16 [pos][2][hi|lo 256], then VS f16
; [pos/4][2][hi|lo][256 dims][4 cells]: 4 KiB per position. Up to Q4_MAX_SEQ 131072 (5.6 GiB) every layer keeps its
; copy and a chunk converts only the blocks it appends (pf_kvs_hw: complete blocks converted per layer); above that
; one copy is shared and each layer's chunk reconverts its whole context.
%define PF_KVS_STRIDE   (Q4_MAX_SEQ * 4096)
%if Q4_MAX_SEQ <= 131072
%define PF_KVS_LAYERS   QSA_CTX_LAYERS
%else
%define PF_KVS_LAYERS   1
%endif

; --- PF_MOE_C > PF_C: the activation BO holds one block of the layout above per trunk piece (block p
; at pf_bo + p * PF_BLOCK; trunk code addresses its piece's block through rbx unchanged). The MoE block's
; outer-chunk buffers live in a second BO (pf_obo, PF_MOE_C rows): top-k (written per piece at row p*PF_C),
; the expert GEMMs' input rows (CUR_Q8, copied per piece when there are several), the slot arrays, H, Ypair.
%define PF_BLOCK        PF_ALIGN(PF_BO_SIZE)
%define PF_NPIECE       (PF_MOE_C / PF_C)
%if PF_C == 512
%define PF_C_LOG2       9
%elif PF_C == 1024
%define PF_C_LOG2       10
%elif PF_C == 2048
%define PF_C_LOG2       11
%elif PF_C == 4096
%define PF_C_LOG2       12
%elif PF_MOE_C != PF_C
%error "PF_MOE_C > PF_C needs PF_C = 512, 1024, 2048 or 4096"
%endif
%define PFO_TOPK_IDS    0
%define PFO_TOPK_W      (PFO_TOPK_IDS    + PF_ALIGN(PF_MOE_C * PFS_TOPK))
%define PFO_CUR_Q8      (PFO_TOPK_W      + PF_ALIGN(PF_MOE_C * PFS_TOPK))
%define PFO_SLOT_TOK    (PFO_CUR_Q8      + PF_ALIGN(PF_MOE_C * PFS_CUR_Q8))
%define PFO_SLOT_W      (PFO_SLOT_TOK    + PF_ALIGN(PF_MOE_C * PFS_SLOT))
%define PFO_TOK_SLOT    (PFO_SLOT_W      + PF_ALIGN(PF_MOE_C * PFS_SLOT))
%define PFO_EINFO       (PFO_TOK_SLOT    + PF_ALIGN(PF_MOE_C * PFS_SLOT))
%define PFO_H_MOE       (PFO_EINFO       + 0x10000)
%define PFO_YPAIR       (PFO_H_MOE       + PF_ALIGN(PF_MOE_C * PFS_H_MOE))
%define PFO_MOE_OUT     (PFO_YPAIR       + PF_ALIGN(PF_MOE_C * PFS_YPAIR))
%define PF_OBO_SIZE     (PFO_MOE_OUT     + PF_ALIGN(PF_MOE_C * PFS_MOE_OUT))

; --- host-written rows (GTT coherent): embeddings (PF_MOE_C + 1 rows: row n = next token for MTP), PLE ---
%define PFH_EMB         0
%define PFH_PLE         PF_ALIGN((PF_MOE_C + 1) * 8192)
%define PF_HOST_SIZE    (PFH_PLE + PF_ALIGN(PF_MOE_C * 8192))

; --- prefill kernel code BO: blobs packed at 256-byte alignment at load, descriptor VAs in pf_kva[] ---
; PFK_* = byte offset of the kernel's entry in pf_kva (index * 8)
%define PFK_GDN_SCAN    (0*8)
%define PFK_CONV_C      (1*8)
%define PFK_PLE_GATE    (2*8)
%define PFK_PLE_CONV    (3*8)
%define PFK_ATTN_DENSE  (4*8)
%define PFK_ROWDOT      (5*8)
%define PFK_MTP_PACK    (6*8)
%define PFK_ROWCOPY     (7*8)
; pf_gemm matrix kernels (arch/gfx1151/engines/qwen4ctx/pf_gemm, variant _c<PF_C>; ABI pf_abi.inc)
%define PFK_G_GDN_IN    (8*8)
%define PFK_G_QSA_IN    (9*8)
%define PFK_G_OUT       (10*8)
%define PFK_G_HC_DN     (11*8)
%define PFK_G_SHEXP_GU  (12*8)
%define PFK_G_SHEXP_DN  (13*8)
%define PFK_G_ROUTER    (14*8)
%define PFK_G_PLE       (15*8)
%define PFK_G_INDEXER   (16*8)
%define PFK_G_GU_Q4K    (17*8)
%define PFK_G_GU_Q5K    (18*8)
%define PFK_G_GU_IQ4XS  (19*8)
%define PFK_G_DN_Q5K    (20*8)
%define PFK_G_DN_Q6K    (21*8)
%define PFK_G_MTP_EH    (22*8)
%define PFK_G_MTP_HC_DN (23*8)
%define PFK_G_MTP_HC_UP (24*8)
%define PFK_G_MTP_KV    (25*8)      ; blk.40 K/V GEMM (pf_gemm_mtp_kv)
%define PFK_QSA_FATTN   (26*8)      ; pf_qsa_fattn: QSA gathered attention, one wave per (row, kv head)
%define PFK_HC_CN       (27*8)      ; pf_hc_cn: HC combine + grouped RMSNorm -> Q8_1 + rstd (gen_pf_hc.py)
%define PFK_HC_SILU     (28*8)      ; pf_hc_silu: k_scale_silu on the hc_dn [C][260] rows
%define PFK_G_HC_UPMIX  (29*8)      ; pf_gemm_hc_upmix: hc_up GEMM + k_hc_pre_mix epilogue (pf_gemm)
%define PFK_G_BA        (30*8)      ; pf_gemm_ba: gdn_in's Q8_0 beta/alpha rows alone (PF_H16 builds)
%define PFK_MOE_TOPK    (31*8)      ; pf_moe_topk: router softmax + top-8, one wave per row (k_moe_router's bits)
%define PFK_MOE_GROUP   (32*8)      ; pf_moe_group: moe_group with per-word popcount prefixes, any C <= 16384 (same outputs)
; Opt-in INT8 WMMA prefill kernels (--wmma-i8 / PLASM_WMMA_I8=1): zero f16/bf16 WMMA
%define PFK_GDN_SCAN_I8 (33*8)
%define PFK_G_GDN_IN_I8 (34*8)
%define PFK_G_QSA_IN_I8 (35*8)
%define PFK_G_OUT_I8    (36*8)
%define PFK_G_SHEXP_GU_I8 (37*8)
%define PFK_G_SHEXP_DN_I8 (38*8)
%define PFK_G_ROUTER_I8 (39*8)
%define PFK_G_PLE_I8    (40*8)
%define PFK_G_INDEXER_I8 (41*8)
%define PFK_G_GU_Q4K_I8 (42*8)
%define PFK_G_GU_Q5K_I8 (43*8)
%define PFK_G_GU_IQ4XS_I8 (44*8)
%define PFK_G_DN_Q5K_I8 (45*8)
%define PFK_G_DN_Q6K_I8 (46*8)
%define PFK_G_COMBINE_I8 (47*8)
%define PFK_QSA_F16_KV8 (48*8)
; pf_moe_group kernarg (56 B; gen_pf_route.py), independent of C
%define PFMG_TOPK_IDS   0x00        ; u64 topk_ids u32 [C][8]
%define PFMG_TOPK_W     0x08        ; u64 topk_w f32 [C][8]
%define PFMG_C          0x10        ; u32 C (<= 16384)
%define PFMG_EINFO      0x18        ; u64 einfo {u32 off, u32 cnt} [256]
%define PFMG_SLOT_TOK   0x20        ; u64 slot_tok u32 [C * 8]
%define PFMG_SLOT_W     0x28        ; u64 slot_w f32 [C * 8]
%define PFMG_TOK_SLOT   0x30        ; u64 tok_slot u32 [C][8]
%define PF_NKERN        49
%define PF_CODE_SIZE    0x100000    ; 1 MiB (f16 + opt-in iu8 pf_gemm blobs at one PF_C)

%define PF_GDN_LDS      41472       ; pf_gdn_scan group segment (gen_pf.py GDN_LDS)

%endif
