; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_router_muse_remap.asm
; Muse Spark 256-Expert Top-8 Router with Optional Profile-Guided EP8 Remap
;
; Implements exact FusedMuseSparkRouting:
; - score[e] = sigmoid(logit[e] * out_mult) (out_mult = 0.176776695f)
; - sel[e] = score[e] + router_bias[e] (if router_bias != 0)
; - Top-8 selection by sel[e], gathering unbiased score[e] for each winner
; - sum8 = sum(win_score[0..7]) + 1e-15f; inv_sum8 = rcp(sum8)
; - topk_w[k] = win_score[k] * inv_sum8 (renormalized)
; - EP8 local-expert filter:
; * If ep_remap_layer != 0: entry = ep_remap_layer[win_id]
; owner_gpu = (entry >> 5) & 7, local_id = entry & 31
; matches this rank iff owner_gpu == ep_rank
; * If ep_remap_layer == 0: contiguous EP8/EP4 fallback
; [ep_rank * experts_per_gpu, (ep_rank + 1) * experts_per_gpu)
;
; 1 Wave32 (block_x=32) per token, zero LDS.
;
; Kernarg (64B, 16B-aligned):
; +0x00: u64 local_ids_out (i32[B, 8]: 0..experts_per_gpu-1 or -1)
; +0x08: u64 local_w_out (f32[B, 8]: renormalized score or 0.0f)
; +0x10: u64 logits_in (f32[B, 256])
; +0x18: u32 ep_rank (0..7 in EP8, 0..3 in EP4)
; +0x1C: u32 experts_per_gpu (32 in EP8, 64 in EP4)
; +0x20: f32 out_mult (0x3E3504F3 = 0.176776695f = 1/sqrt(32))
; +0x24: u32 B (batch size)
; +0x28: u64 router_bias (optional f32[256] e_score_correction_bias, or 0)
; +0x30: u64 ep_remap_layer (optional u8[256] per-layer remap table, or 0)
; +0x38: u64 _pad
; Launch: block_x = 32, grid_x = B * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 64, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s10=rank, s11=epg
    R4_S_LOAD_B64        12, 0, 32                  ; s12=out_mult, s13=B
    R4_S_LOAD_B64        24, 0, 40                  ; s[24:25]=router_bias (or 0)
    R4_S_LOAD_B64        28, 0, 48                  ; s[28:29]=ep_remap_layer (u8[256] or 0)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 13
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Advance pointers for token `tok`:
    ; logits_in += tok * 1024 (256 * 4)
    ; local_ids_out, local_w_out += tok * 32 (8 * 4)
    R4_S_LSHL_B32        14, 2, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHL_B32        14, 2, R_IMM(5)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Contiguous EP local-expert range: [s14 = ep_rank * epg, s15 = s14 + epg)
    R4_S_MUL_I32         14, 10, 11                 ; s14 = lo = ep_rank * epg
    R4_S_ADD_CO_U32      15, 14, 11                 ; s15 = hi = lo + epg

    ; Load 8 logits per lane: e = lane + 32*j (byte offset = lane*4 + j*128)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_GLOBAL_LOAD_B32   8,  1, 8, 0
    R4_GLOBAL_LOAD_B32   9,  1, 8, 128
    R4_GLOBAL_LOAD_B32   10, 1, 8, 256
    R4_GLOBAL_LOAD_B32   11, 1, 8, 384
    R4_GLOBAL_LOAD_B32   12, 1, 8, 512
    R4_GLOBAL_LOAD_B32   13, 1, 8, 640
    R4_GLOBAL_LOAD_B32   14, 1, 8, 768
    R4_GLOBAL_LOAD_B32   15, 1, 8, 896
    R4_S_MOV_B32_LIT     16, 0xBFB8AA3B             ; s16 = -log2(e) = -1.44269504f
    R4_S_WAIT_LOADCNT    0

    ; Step 1: score[e] = sigmoid(logit[e] * out_mult) in v[8:15]
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (8 + _j), 12, (8 + _j)     ; logit[e] * out_mult
    R4_V_MUL_F32_E32     (8 + _j), 16, (8 + _j)     ; -(logit[e] * out_mult) * log2(e)
    R4_V_EXP_F32_E32     (8 + _j), R_VSRC(8 + _j)   ; exp(-(logit[e] * out_mult))
    R4_V_ADD_F32_E32     (8 + _j), R_F1, (8 + _j)   ; 1.0f + exp(...)
    R4_V_RCP_F32_E32     (8 + _j), R_VSRC(8 + _j)   ; score[e] = sigmoid(logit[e] * out_mult)
    %assign _j _j + 1
    %endrep

    ; Step 2: Compute selection scores in v[24:31]:
    ; sel[e] = score[e] + router_bias[e] (if router_bias != 0), else score[e]
    ; Unbiased sigmoid scores remain intact in v[8:15] for top-8 renormalization.
    R4_S_OR_B32          26, 24, 25
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_bias

    R4_GLOBAL_LOAD_B32   24, 1, 24, 0
    R4_GLOBAL_LOAD_B32   25, 1, 24, 128
    R4_GLOBAL_LOAD_B32   26, 1, 24, 256
    R4_GLOBAL_LOAD_B32   27, 1, 24, 384
    R4_GLOBAL_LOAD_B32   28, 1, 24, 512
    R4_GLOBAL_LOAD_B32   29, 1, 24, 640
    R4_GLOBAL_LOAD_B32   30, 1, 24, 768
    R4_GLOBAL_LOAD_B32   31, 1, 24, 896
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (24 + _j), R_VSRC(8 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .bias_done

.no_bias:
    %assign _j 0
    %rep 8
    R4_V_MOV_B32_E32     (24 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep

.bias_done:
    ; Step 3: Iterative Top-8 selection (k = 0..7) on sel[e] = v[24:31]
    ; - Lanes 0..7 of v20 hold local_id[0..7] (-1 for remote)
    ; - Lanes 0..7 of v21 hold local_score[0..7] (0.0f for remote)
    ; - v22 accumulates global sum8 = sum(win_score[0..7]) across all 8 winners
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = k = 0
    R4_S_MOV_B32         19, R_IMM(8)               ; s19 = 8
    R4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; v19 = -FLT_MAX mask value
    R4_V_MOV_B32_LIT     20, 0xFFFFFFFF             ; v20 = local_id[lane] = -1
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; v21 = local_score[lane] = 0.0f
    R4_V_MOV_B32_E32     22, R_IMM(0)               ; v22 = global sum8 = 0.0f
.top8_lp:
    ; Local argmax across lane's 8 slots -> (v4=best_sel, v5=best_id, v6=best_score)
    R4_V_MOV_B32_E32     4, R_VSRC(24)
    R4_V_MOV_B32_E32     5, R_VSRC(0)
    R4_V_MOV_B32_E32     6, R_VSRC(8)
    R4_V_MOV_B32_E32     16, R_VSRC(0)

    %assign _j 1
    %rep 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    R4_V_CMP_GT_F32_E32  R_VSRC(24 + _j), 4         ; vcc = (sel[j] > best_sel)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), (24 + _j)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 16
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    ; Wave32 cross-lane argmax via 5 XOR bpermutes -> all lanes get winning (v4, v5, v6)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   17, 16, 4                  ; v17 = peer_sel
    R4_DS_BPERMUTE_B32   18, 16, 5                  ; v18 = peer_id
    R4_DS_BPERMUTE_B32   7,  16, 6                  ; v7 = peer_score
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(17), 4              ; vcc = (peer_sel > best_sel)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 18
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7
    %assign _xor _xor >> 1
    %endrep

    ; Broadcast canonical lane-0 winner (s20=win_id, s21=win_score) and mask only that slot
    R4_ROUTER_BROADCAST_MASK_WINNER 5, 6, 20, 21, 0, 16, 24, 8, 19

    ; Accumulate global sum8 += win_score (v6 is now canonical across all 32 lanes)
    R4_V_ADD_F32_E32     22, R_VSRC(22), 6

    ; EP local-expert filter: ep_remap_layer[win_id] if s[28:29] != 0, else contiguous [lo, hi)
    ; (s20 already holds canonical win_global_id from R4_ROUTER_BROADCAST_MASK_WINNER)
    R4_S_MOV_B32_LIT     21, 0xFFFFFFFF             ; s21 = -1 (remote default)
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = 0.0f (remote default)

    R4_S_OR_B32          26, 28, 29
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .contig_ep

    ; Profile-guided EP8 remap: entry = ep_remap_layer[win_id] = (owner_gpu << 5) | local_id
    R4_S_LSHR_B32        26, 20, R_IMM(2)           ; win_id >> 2
    R4_S_LSHL_B32        26, 26, R_IMM(2)           ; aligned byte offset = win_id & ~3
    R4_S_ADD_CO_U32      24, 28, 26
    R4_S_ADD_CO_CI_U32   25, 29, R_IMM(0)
    R4_S_LOAD_B32        26, 24, 0                  ; K$-cached 4B load
    R4_S_AND_B32         24, 20, R_IMM(3)           ; byte lane = win_id & 3
    R4_S_LSHL_B32        24, 24, R_IMM(3)           ; bit shift = (win_id & 3) * 8
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        26, 26, 24                 ; entry in bits [7:0]
    R4_S_LSHR_B32        24, 26, R_IMM(5)
    R4_S_AND_B32         24, 24, R_IMM(7)           ; s24 = owner_gpu (0..7)
    R4_S_CMP_EQ_U32      24, 10                     ; owner_gpu == ep_rank?
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_AND_B32         21, 26, R_IMM(31)          ; s21 = local_id (0..31)
    R4_V_MOV_B32_E32     7, R_VSRC(6)               ; v7 = unbiased win_score
    R4_S_BRANCH          .record_slot

.contig_ep:
    R4_S_CMP_GE_U32      20, 14                     ; win_id >= lo?
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_CMP_LT_U32      20, 15                     ; win_id < hi?
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_SUB_CO_U32      21, 20, 14                 ; s21 = local_id = win_id - lo
    R4_V_MOV_B32_E32     7, R_VSRC(6)               ; v7 = unbiased win_score

.record_slot:
    R4_V_MOV_B32_E32     23, 21                     ; v23 = local_id
    R4_V_CMP_EQ_U32_E32  18, 0                      ; vcc = (k == lane)
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 23         ; lane k gets local_id
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 7          ; lane k gets local_score

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC1    .top8_lp

    ; Step 4: Renormalize top-8 weights by inv_sum8 = rcp(sum8 + 1e-15f)
    ; 1e-15f = 0x26901D7D
    R4_V_ADD_F32_LIT     22, 0x26901D7D, 22         ; v22 = sum8 + 1e-15f
    R4_V_RCP_F32_E32     22, R_VSRC(22)             ; v22 = inv_sum8
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22         ; v21 = local_score * inv_sum8 (0.0f for remote)

    ; Lanes 0..7 store coalesced local_ids_out[0..7] and local_w_out[0..7]
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; vcc = (8 > lane)
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_GLOBAL_STORE_B32  1, 20, 4, 0                ; local_ids_out[lane]
    R4_GLOBAL_STORE_B32  1, 21, 6, 0                ; local_w_out[lane]
.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
