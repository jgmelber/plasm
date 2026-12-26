; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_router_dedup_b8.asm
; Stage-8c 3-in-1 Fused Router Split-K Reduction + Top-8 + Dedup Compaction
; Target: gfx1250, Wave32
;
; Fuses 4 prior dispatches' router path into a SINGLE 1-WG kernel:
; k_reduce_splitk (router slice [0..255])
; + k_split_router_preexp_b8 (router demux)
; + k_moe_router_muse (scaled sigmoid + optional bias + Top-8 + EP filter + renorm)
; + k_moe_dedup_compact_b8 (B=8 dedup + 5-step Wave32 prefix compaction)
;
; Eliminates HBM4 round-trips for ws.router_logits, ws.topk_ids, and
; ws.topk_weights completely — all inter-stage communication stays in 512B LDS!
;
; Architecture (1 WG = 256 threads = 8 Wave32s, 1 Wave32 per token b = 0..7):
; Phase 1 (Split-K Reduce, waves b < B):
; Each lane l = 0..31 of Wave b owns 8 experts e = l + 32*j (j = 0..7).
; Sums split_k slices of sk_partials[k, b, e] (row_stride = 768) into v[8:15].
; Phase 2 (Exact FusedMuseSparkRouting, waves b < B):
; - score[e] = sigmoid(logit[e] * out_mult) in v[8:15]
; - sel[e] = score[e] + router_bias[e] (if router_bias != 0) in v[24:31]
; - 8 rounds of local + Wave32 DS_BPERMUTE XOR argmax, EP8 local filter,
; renormalization by rcp(sum8 + 1e-15f)
; - Lanes 0..7 store local_id[b, 0..7] -> LDS[0..255] and
; topk_w[b, 0..7] -> LDS[256..511] (waves b >= B store -1 / 0.0f).
; Phase 3 (WG Barrier -> Wave 0 Dedup + Branchless Prefix Compaction):
; - Waves 1..7 exit after S_BARRIER.
; - Wave 0 (lane e = 0..31 = local expert e) scans LDS[0..511] (8x8),
; runs 5-step Hillis-Steele DS_BPERMUTE prefix sum, and writes:
; compact_ids_out[0..31] (i32[32]: active IDs in 0..u_cnt-1, -1 rest)
; compact_w_out[0..31, 8] (f32[32, 8]: weights in 0..u_cnt-1, 0 rest)
; n_active_out[0] (optional u32 u_cnt if n_active_out != 0)
;
; Kernarg (64B, 16B-aligned):
; +0x00: u64 compact_ids_out (i32[32]: ws.b8_active_ids)
; +0x08: u64 compact_w_out (f32[32, 8]: ws.b8_w_table)
; +0x10: u64 sk_partials (f32[split_k, B, row_stride]: ws.sk_partials)
; +0x18: u64 router_bias (optional f32[256] e_score_correction_bias, or 0)
; +0x20: u64 n_active_out (optional u32* u_cnt output, or 0 to skip)
; +0x28: u32 ep_rank (0..7 in EP8)
; +0x2C: u32 experts_per_gpu (32 in EP8)
; +0x30: f32 out_mult (0x3E3504F3 = 0.176776695f = 1/sqrt(32))
; +0x34: u32 B (batch size, 1..8, e.g. 8)
; +0x38: u32 split_k (>= 1, e.g. 8)
; +0x3C: u32 row_stride (768 for fused Router[256]||PreExp[512])
;
; Launch: block_x = 256 (8 Wave32s), grid_x = 256 (1 WG), lds_bytes = 512, vgprs = 40
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Verified via llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250 --show-encoding:
%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_PIPE_WAIT_FLAG 1           ; kernarg_off
    R4_S_LOAD_B128       24, 0, (%1)
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          27, 24, 25
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pipe_wait_done

    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 27, 1
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_barrier

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 0x04000000
.pipe_spin:
    R4_S_MOV_B32         28, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 24, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_READFIRSTLANE_B32 28, 2
    R4_S_CMP_GE_U32      28, 26
    R4_S_CBRANCH_SCC1    .pipe_barrier
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_spin
.pipe_barrier:
    R4_S_BARRIER
.pipe_wait_done:
%endmacro

GFX1250_KERNEL_DESC 256, 80, 512, 40, 0, 0x80
times (256 - 64) db 0

    ; Load all 64B kernargs:
    ; s[4:5]=compact_ids_out, s[6:7]=compact_w_out, s[8:9]=sk_partials, s[10:11]=router_bias
    ; s[12:13]=n_active_out, s14=ep_rank, s15=experts_per_gpu, s16=out_mult
    ; s17=B, s18=split_k, s19=row_stride
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; bar=0 pipelined wait on producer GEMM wave-completion flag (+0x40)
    G1250_PIPE_WAIT_FLAG 0x40

    ; Decompose tid (v0 = 0..255) -> wave_id s20 = b (0..7), lane v1 (0..31)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = lane * 4
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..7)
    R4_V_READFIRSTLANE_B32 20, 3                    ; s20 = b = wave_id (uniform per Wave32)

    ; Precompute LDS byte address for this wave's 8 slots: b * 32 + lane * 4
    R4_S_LSHL_B32        25, 20, R_IMM(5)           ; s25 = b * 32
    R4_V_ADD_NC_U32_E32  3, 25, 2                   ; v3 = b * 32 + lane * 4

    ; Default winner outputs (-1, 0.0f) for inactive waves (b >= B) or remote slots
    R4_V_MOV_B32_LIT     20, 0xFFFFFFFF             ; v20 = local_id[lane] = -1
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; v21 = local_score[lane] = 0.0f

    ; If b >= B, skip reduction & routing, write (-1, 0.0f) to LDS and hit barrier
    R4_S_CMP_LT_U32      20, 17
    R4_S_CBRANCH_SCC0    .store_lds

    ; ========================================================================
    ; Phase 1: Split-K Reduction of router logits [0..255] for token b
    ; ========================================================================
    ; row_bytes = row_stride * 4; sk_slice_bytes = B * row_bytes
    R4_S_LSHL_B32        25, 19, R_IMM(2)           ; s25 = row_bytes
    R4_S_MUL_I32         24, 17, 25                 ; s24 = sk_slice_bytes = B * row_bytes
    R4_S_MUL_I32         25, 20, 25                 ; s25 = b * row_bytes
    R4_S_ADD_CO_U32      32, 8, 25
    R4_S_ADD_CO_CI_U32   33, 9, R_IMM(0)            ; s[32:33] = &sk_partials[0, b, 0]

    ; Zero 8 logit accumulators v[8:15]
    %assign _j 0
    %rep 8
    R4_V_MOV_B32_E32     (8 + _j), R_IMM(0)
    %assign _j _j + 1
    %endrep

    R4_S_MOV_B32         25, 18                     ; s25 = rem = split_k
.sk_lp:
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    ; Coalesced 8 x GLOBAL_LOAD_B32_DEV across Wave32 (e = lane + 32*j)
    G1250_GLOBAL_LOAD_B32_DEV 24, 2, 32, 0
    G1250_GLOBAL_LOAD_B32_DEV 25, 2, 32, 128
    G1250_GLOBAL_LOAD_B32_DEV 26, 2, 32, 256
    G1250_GLOBAL_LOAD_B32_DEV 27, 2, 32, 384
    G1250_GLOBAL_LOAD_B32_DEV 28, 2, 32, 512
    G1250_GLOBAL_LOAD_B32_DEV 29, 2, 32, 640
    G1250_GLOBAL_LOAD_B32_DEV 30, 2, 32, 768
    G1250_GLOBAL_LOAD_B32_DEV 31, 2, 32, 896

    R4_S_ADD_CO_U32      32, 32, 24
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)           ; p_sk += sk_slice_bytes
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (8 + _j), R_VSRC(8 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp

.sk_done:
    ; ========================================================================
    ; Phase 2: Exact FusedMuseSparkRouting (matching k_moe_router_muse.asm)
    ; ========================================================================
    ; Contiguous EP local-expert range: [s21 = ep_rank * epg, s22 = s21 + epg)
    R4_S_MUL_I32         21, 14, 15                 ; s21 = lo = ep_rank * epg
    R4_S_ADD_CO_U32      22, 21, 15                 ; s22 = hi = lo + epg
    R4_S_MOV_B32_LIT     23, 0xBFB8AA3B             ; s23 = -log2(e) = -1.44269504f

    ; Step 1: score[e] = sigmoid(logit[e] * out_mult) in v[8:15]
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (8 + _j), 16, (8 + _j)     ; logit[e] * out_mult
    R4_V_MUL_F32_E32     (8 + _j), 23, (8 + _j)     ; -(logit[e] * out_mult) * log2(e)
    R4_V_EXP_F32_E32     (8 + _j), R_VSRC(8 + _j)   ; exp(-(logit[e] * out_mult))
    R4_V_ADD_F32_E32     (8 + _j), R_F1, (8 + _j)   ; 1.0f + exp(...)
    R4_V_RCP_F32_E32     (8 + _j), R_VSRC(8 + _j)   ; score[e] = sigmoid(...)
    %assign _j _j + 1
    %endrep

    ; Step 2: sel[e] = score[e] + router_bias[e] (if router_bias != 0) in v[24:31]
    R4_S_OR_B32          25, 10, 11
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_bias

    R4_GLOBAL_LOAD_B32   24, 2, 10, 0
    R4_GLOBAL_LOAD_B32   25, 2, 10, 128
    R4_GLOBAL_LOAD_B32   26, 2, 10, 256
    R4_GLOBAL_LOAD_B32   27, 2, 10, 384
    R4_GLOBAL_LOAD_B32   28, 2, 10, 512
    R4_GLOBAL_LOAD_B32   29, 2, 10, 640
    R4_GLOBAL_LOAD_B32   30, 2, 10, 768
    R4_GLOBAL_LOAD_B32   31, 2, 10, 896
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
    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = k = 0
    R4_S_MOV_B32         27, R_IMM(8)               ; s27 = 8
    R4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; v19 = -FLT_MAX mask value
    R4_V_MOV_B32_E32     22, R_IMM(0)               ; v22 = global sum8 = 0.0f
.top8_lp:
    ; Local argmax across lane's 8 slots -> (v4=best_sel, v5=best_id, v6=best_score)
    R4_V_MOV_B32_E32     4, R_VSRC(24)
    R4_V_MOV_B32_E32     5, R_VSRC(1)               ; slot 0 id = lane
    R4_V_MOV_B32_E32     6, R_VSRC(8)
    R4_V_MOV_B32_E32     16, R_VSRC(1)              ; running slot_id = lane

    %assign _j 1
    %rep 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    R4_V_CMP_GT_F32_E32  R_VSRC(24 + _j), 4         ; vcc = (sel[j] > best_sel)
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), (24 + _j)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 16
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    ; Wave32 cross-lane argmax via 5 XOR bpermutes -> all 32 lanes get winning (v4, v5, v6)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_xor), 1         ; lane ^ _xor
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

    ; Broadcast canonical lane-0 winner (s28=win_id, s29=win_score) and mask only that slot
    R4_ROUTER_BROADCAST_MASK_WINNER 5, 6, 28, 29, 1, 16, 24, 8, 19

    ; Accumulate global sum8 += win_score (v6 is now canonical across all 32 lanes)
    R4_V_ADD_F32_E32     22, R_VSRC(22), 6

    ; Contiguous EP local-expert filter: lo <= win_id < hi -> local_id = win_id - lo
    ; (s28 already holds canonical win_global_id from R4_ROUTER_BROADCAST_MASK_WINNER)
    R4_S_MOV_B32_LIT     29, 0xFFFFFFFF             ; s29 = -1 (remote default)
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = 0.0f (remote default)

    R4_S_CMP_GE_U32      28, 21                     ; win_id >= lo?
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_CMP_LT_U32      28, 22                     ; win_id < hi?
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_SUB_CO_U32      29, 28, 21                 ; s29 = local_id = win_id - lo
    R4_V_MOV_B32_E32     7, R_VSRC(6)               ; v7 = unbiased win_score

.record_slot:
    R4_V_MOV_B32_E32     23, 29                     ; v23 = local_id
    R4_V_CMP_EQ_U32_E32  26, 1                      ; vcc = (k == lane)
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 23         ; lane k gets local_id
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 7          ; lane k gets local_score

    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, 27
    R4_S_CBRANCH_SCC1    .top8_lp

    ; Step 4: Renormalize top-8 weights by inv_sum8 = rcp(sum8 + 1e-15f)
    R4_V_ADD_F32_LIT     22, 0x26901D7D, 22         ; v22 = sum8 + 1e-15f
    R4_V_RCP_F32_E32     22, R_VSRC(22)             ; v22 = inv_sum8
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22         ; v21 = local_score * inv_sum8 (0.0f for remote)

.store_lds:
    ; Lanes 0..7 of each Wave b write local_ids[b, 0..7] -> LDS[0..255] and
    ; topk_w[b, 0..7] -> LDS[256..511]
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1                ; vcc = (8 > lane)
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      3, 20, 0                   ; LDS[b*32 + lane*4] = local_id
    R4_DS_STORE_B32      3, 21, 256                 ; LDS[256 + b*32 + lane*4] = topk_w
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    ; ========================================================================
    ; Phase 3: Wave 0 ONLY runs B=8 Dedup + Branchless Wave32 Prefix Compaction
    ; ========================================================================
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .dedup_wave0
    R4_S_ENDPGM

.dedup_wave0:
    ; Initialize per-lane state: w_tok[0..7] = 0.0f in v[16:23], active_id = -1 in v24
    %assign _b 0
    %rep 8
    R4_V_MOV_B32_E32     (16 + _b), R_IMM(0)
    %assign _b _b + 1
    %endrep
    R4_V_MOV_B32_LIT     24, 0xFFFFFFFF             ; v24 = -1 (inactive)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0 (LDS broadcast base)

    ; Scan all 8 tokens x 8 top-k slots directly from LDS (0 bank conflicts: uniform broadcast)
    %assign _b 0
    %rep 8
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (4 + _k),  3, (_b * 32 + _k * 4)
    R4_DS_LOAD_B32       (25 + _k), 3, (256 + _b * 32 + _k * 4)
    %assign _k _k + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  R_VSRC(4 + _k), 1          ; vcc = (local_ids[b, k] == lane)
    R4_V_CNDMASK_B32_E32 (16 + _b), R_VSRC(16 + _b), (25 + _k)
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 1
    %assign _k _k + 1
    %endrep
    %assign _b _b + 1
    %endrep

    ; Branchless Wave32 Prefix Compaction (DS_BPERMUTE_B32, 5 steps)
    R4_V_MOV_B32_LIT     2, 0xFFFFFFFF              ; v2 = -1
    R4_V_CMP_NE_U32_E32  R_VSRC(2), 24              ; vcc = (v24 != -1) = is_act
    R4_V_MOV_B32_E32     4, R_IMM(1)                ; v4 = 1
    R4_V_CNDMASK_B32_E32 33, R_IMM(0), 4            ; v33 = is_act (0 or 1)
    R4_V_MOV_B32_E32     3, R_VSRC(33)              ; v3 = incl_sum = is_act

    ; 5-step Hillis-Steele inclusive prefix sum across 32 lanes (strides 1, 2, 4, 8, 16)
    %assign _s 1
    %rep 5
    R4_V_MOV_B32_E32     4, R_IMM(_s)
    R4_V_SUB_NC_U32_E32  4, R_VSRC(1), 4            ; v4 = lane - _s
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane - _s) * 4
    R4_DS_BPERMUTE_B32   5, 4, 3                    ; v5 = v3[lane - _s]
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(3), 5            ; v5 = v3 + v3[lane - _s]
    R4_V_CMP_LE_U32_E32  R_IMM(_s), 1               ; vcc = (_s <= lane)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 5            ; if lane >= _s: v3 = v5
    %assign _s _s * 2
    %endrep

    ; Broadcast u_cnt = v3[lane 31] to all 32 lanes -> v5
    R4_V_MOV_B32_LIT     4, 124                     ; 31 * 4 = 124
    R4_DS_BPERMUTE_B32   5, 4, 3                    ; v5 = u_cnt
    R4_S_WAIT_DSCNT      0

    ; dst_slot = is_act ? active_rank : (u_cnt + (lane - active_rank)) -> v6
    R4_V_SUB_NC_U32_E32  6, R_VSRC(3), 33           ; v6 = active_rank = incl_sum - is_act
    R4_V_SUB_NC_U32_E32  7, R_VSRC(1), 6            ; v7 = inactive_rank = lane - active_rank
    R4_V_ADD_NC_U32_E32  7, R_VSRC(5), 7            ; v7 = u_cnt + inactive_rank
    R4_V_CMP_NE_U32_E32  R_VSRC(2), 24              ; vcc = is_act
    R4_V_CNDMASK_B32_E32 6, R_VSRC(7), 6            ; v6 = dst_slot

    ; Store compact_ids_out[dst_slot] (dst_slot * 4)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 6             ; v3 = dst_slot * 4
    R4_GLOBAL_STORE_B32  3, 24, 4, 0

    ; Store compact_w_out[dst_slot*8 + 0..7] (dst_slot * 32 + b * 4)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 6             ; v4 = dst_slot * 32
    %assign _b 0
    %rep 8
    R4_GLOBAL_STORE_B32  4, (16 + _b), 6, (_b * 4)
    %assign _b _b + 1
    %endrep

    ; Optional: store u_cnt to n_active_out[0] if n_active_out != 0
    R4_S_OR_B32          25, 12, 13
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; lane 0 only
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_nact
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, 5, 12, 0                ; n_active_out[0] = u_cnt
.skip_nact:
    R4_S_MOV_B32         S_EXEC_LO, 30

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
