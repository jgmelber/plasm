; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_splitkv_merge_bf16.asm
; Stage-9 Pass 2: FlashDecoding Split-KV Online Softmax Merge + O-Norm + Gate -> BF16
;
; Merges `n_splits` partial records (o_s[64], m_s, l_s) produced by
; k_gqa_verify_splitkv_bf16.asm using exact log-sum-exp rescaling, then runs
; the exact Muse Spark attention epilogue (matching k_gqa_verify_bf16_fused):
; 1. Final softmax normalization: o /= l_acc
; 2. Per-head weightless O-Norm (head_dim=64, eps=1e-5=0x3727C5AC, ZERO LDS)
; 3. Sigmoid attention gate: o *= sigmoid(attn_gate[tok, q_h, d])
; 4. Optional F32 store to out_f32 (if non-null) + RNE BF16 pack to out_bf16
;
; 1 WG = 32 threads (1 Wave32) = 1 (tok, q_h) head; lane l (0..31) holds
; dims (2*l, 2*l+1). ZERO LDS, ZERO barriers, 128 WGs for B=8 TP8 (16 heads).
; Empty splits (l_s == 0.0f) are skipped via scalar check before loading o_s!
;
; Partial Scratch Record Layout (320 bytes per split, contiguous per q_idx):
; partials[(q_idx * n_splits + split_id) * 320]:
; +0x000..+0x0FC : f32 o[64]
; +0x100 : f32 m
; +0x104 : f32 l
;
; Kernarg (48B):
; +0x00: u64 out_bf16 (bf16[B, q_heads_pg, 64] = ws.x_bf16)
; +0x08: u64 partials (scratch buffer from k_gqa_verify_splitkv_bf16)
; +0x10: u64 attn_gate (f32[B, q_heads_pg, 64])
; +0x18: u32 total_heads (B * q_heads_pg, e.g. 8 * 16 = 128 in TP8)
; +0x1C: u32 n_splits (number of KV splits from Pass 1, >= 1)
; +0x20: u64 out_f32 (optional f32[B, q_heads_pg, 64]; 0 = BF16 only)
; +0x28: u64 _pad
; Launch: block_x = 32, grid_x = B * q_heads_pg * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = q_idx = tok * q_heads_pg + q_h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_bf16, s[6:7]=partials, s[8:9]=attn_gate, s10=total_heads, s11=n_splits
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=out_f32 (optional, 0=skip)
    R4_S_WAIT_KMCNT      0

    ; Whole-WG bounds check: q_idx < total_heads
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .head_ok
    R4_S_ENDPGM
.head_ok:

    ; Advance out_bf16 by q_idx * 128 (64 BF16s = 128B)
    R4_S_LSHL_B32        16, 2, R_IMM(7)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance attn_gate by q_idx * 256 (64 F32s = 256B)
    R4_S_LSHL_B32        16, 2, R_IMM(8)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Advance partials to (q_idx * n_splits) * 320
    R4_S_MOV_B32_LIT     14, 320                    ; s14 = split record stride (320B)
    R4_S_MUL_I32         16, 2, 11                  ; q_idx * n_splits
    R4_S_MUL_I32         16, 16, 14                 ; * 320
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Lane byte offsets (block_x = 32 -> v0 == lane_id in 0..31)
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0            ; v1 = lane_id * 8 (F32 b64 offset)
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 0            ; v16 = lane_id * 4 (BF16 b32 offset)

    ; Initialize online softmax merge accumulators
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = o0_acc = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = o1_acc = 0.0f
    R4_V_MOV_B32_LIT     6, 0xF149F2CA              ; v6 = m_acc = -1e30f
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = l_acc = 0.0f

    R4_S_MOV_B32_LIT     25, 0x3FB8AA3B             ; s25 = +log2(e)
    R4_S_MOV_B32         15, 11                     ; s15 = rem_splits = n_splits

    ; --- Log-sum-exp online merge across n_splits (software-pipelined scalar prefetch) ---
    ; Prefetch split 0's (m_0, l_0) before entering loop (n_splits >= 1)
    R4_S_LOAD_B64        20, 6, 256
.merge_lp:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         18, 20                     ; s18 = m_s
    R4_S_MOV_B32         19, 21                     ; s19 = l_s
    R4_S_SUB_CO_U32      15, 15, R_IMM(1)           ; s15 = splits remaining after this one

    ; Prefetch next split's (m_{s+1}, l_{s+1}) at partials + 320 + 256 = +576
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_prefetch
    R4_S_LOAD_B64        20, 6, 576
.no_prefetch:

    ; Skip empty splits (l_s == 0.0f) without touching o_s[64]
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .next_split

    ; Issue coalesced 256B load of o_s[0..63] while computing alpha & beta
    R4_GLOBAL_LOAD_B64   8, 1, 6, 0                 ; v[8:9] = (o0_s, o1_s)

    R4_V_MAX_NUM_F32_E32 13, 18, 6                  ; v13 = m_new = max(m_s, m_acc)

    R4_V_SUB_F32_E32     14, R_VSRC(6), 13          ; m_acc - m_new
    R4_V_MUL_F32_E32     14, 25, 14
    R4_V_EXP_F32_E32     14, R_VSRC(14)             ; v14 = alpha = exp(m_acc - m_new)

    R4_V_SUB_F32_E32     15, 18, 13                 ; m_s - m_new
    R4_V_MUL_F32_E32     15, 25, 15
    R4_V_EXP_F32_E32     15, R_VSRC(15)             ; v15 = beta = exp(m_s - m_new)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 19, 15                  ; l_acc = l_acc * alpha + l_s * beta

    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 8           ; o0_acc = o0_acc * alpha + o0_s * beta

    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 9           ; o1_acc = o1_acc * alpha + o1_s * beta

    R4_V_MOV_B32_E32     6, R_VSRC(13)              ; m_acc = m_new

.next_split:
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge_done
    R4_S_ADD_CO_U32      6, 6, 14                   ; partials += 320
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_BRANCH          .merge_lp
.merge_done:

    ; --- Fused Epilogue (exact match to k_gqa_verify_bf16_fused.asm) ---
    ; Prefetch attn_gate[tok, q_h, 2*lane .. 2*lane+1] while running norm
    R4_GLOBAL_LOAD_B64   8, 1, 8, 0                 ; v[8:9] = (g0, g1)

    ; Final softmax normalization: o /= l_acc
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7            ; v4 = o0
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7            ; v5 = o1

    ; Per-head weightless O-Norm (head_dim=64, eps=1e-5=0x3727C5AC, ZERO LDS)
    R4_V_MUL_F32_E32     12, R_VSRC(4), 4           ; v12 = o0^2
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 5           ; v12 = o0^2 + o1^2
    R4_WAVE32_SUM_F32    12, 13                     ; lane 0 = sum_sq across all 64 dims
    R4_V_READFIRSTLANE_B32 28, 12                   ; s28 = sum_sq
    R4_V_MOV_B32_E32     12, 28                     ; broadcast sum_sq
    R4_V_MUL_F32_LIT     12, 0x3C800000, 12         ; mean_sq = sum_sq * (1/64.0f)
    R4_V_ADD_F32_LIT     12, 0x3727C5AC, 12         ; mean_sq + 1e-5f
    R4_V_RSQ_F32_E32     12, R_VSRC(12)             ; inv_rms
    R4_V_MUL_F32_E32     4, R_VSRC(4), 12           ; v4 = norm_o0
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12           ; v5 = norm_o1

    ; Prepare sigmoid & BF16 RNE constants
    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B             ; s25 = -log2(e)
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = BF16 RNE rounding bias
    R4_S_MOV_B32_LIT     31, 0xFFFF0000             ; s31 = BF16 hi-half mask

    ; Wait for attn_gate (g0, g1) and apply sigmoid(g)
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     8, 25, 8                   ; -g0 * log2(e)
    R4_V_EXP_F32_E32     8, R_VSRC(8)               ; exp(-g0)
    R4_V_ADD_F32_E32     8, R_F1, 8                 ; 1.0 + exp(-g0)
    R4_V_RCP_F32_E32     8, R_VSRC(8)               ; sigmoid(g0)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8            ; v4 = norm_o0 * sigmoid(g0)

    R4_V_MUL_F32_E32     9, 25, 9                   ; -g1 * log2(e)
    R4_V_EXP_F32_E32     9, R_VSRC(9)               ; exp(-g1)
    R4_V_ADD_F32_E32     9, R_F1, 9                 ; 1.0 + exp(-g1)
    R4_V_RCP_F32_E32     9, R_VSRC(9)               ; sigmoid(g1)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9            ; v5 = norm_o1 * sigmoid(g1)

    ; Optional F32 output store (if out_f32 != 0)
    R4_S_OR_B32          16, 12, 13
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pack_bf16
    R4_S_LSHL_B32        16, 2, R_IMM(8)            ; q_idx * 256
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 4, 12, 0                ; out_f32[q_idx, 2*lane]
    R4_GLOBAL_STORE_B32  1, 5, 12, 4                ; out_f32[q_idx, 2*lane + 1]

.pack_bf16:
    ; Round-to-nearest-even BF16 pack: (bf16(v5) << 16) | bf16(v4)
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  4, 28, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 4
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 4            ; v4 = bf16_lo (zero-extended)

    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 5
    R4_V_AND_B32_E32     15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  5, 28, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5
    R4_V_AND_B32_E32     5, 31, 5                   ; v5 = bf16_hi << 16

    R4_V_OR_B32_E32      4, R_VSRC(4), 5            ; v4 = packed (bf16_1 << 16) | bf16_0
    R4_GLOBAL_STORE_B32  16, 4, 4, 0                ; out_bf16[tok, q_h, 2*l..2*l+1]
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
