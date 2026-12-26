; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dspark_markov_conf.asm - Persistent TP4 Sequential Greedy Markov Head
;                            + Bounded Lamport Argmax + Confidence Head
;
; Runs all K (e.g. 7) sequential DSpark Markov steps in ONE kernel dispatch:
;   prev = last_token
;   for step = 0..K-1:
;     1. Load m_emb[0..R-1] = markov_w1[prev, :] (BF16 -> FP32 in LDS, R = 256).
;     2. Stream markov_w2_local[row, 0..R-1] (BF16) and base_logits_local[step, row] (FP32)
;        over this rank's vocab shard [vocab_base .. vocab_base + V_local - 1],
;        finding deterministic greedy argmax (lowest global index on ties).
;     3. Intra-WG reduction in LDS (128 threads -> 1 (val, global_idx) per WG).
;     4. If n_wgs > 1: bounded-poll WG arrival into wg_sync -> WG 0 reduces rank argmax.
;     5. WG 0 pushes (rank_val, rank_idx, step+1, 0) via SYS-bypass B128 to all tp_size
;        peer Lamport inboxes (3-slot ring, sentinel 0x80000000 = -0.0f sanitized to +0.0f),
;        clears clr_slot, and polls own inbox with bounded poll_limit.
;        On timeout: writes {1, my_rank, step, stage} to timeout_record and exits cleanly!
;     6. WG 0 reduces all tp_size ranks -> winner_tok, stores draft_tokens[step],
;        computes confidence prob sigmoid(dot(head_hidden[step], conf_w[:H]) +
;        dot(m_emb, conf_w[H:H+R]) + conf_b) -> conf_probs[step],
;        and broadcasts winner_tok to other WGs (if n_wgs > 1, bounded poll).
;     7. prev = winner_tok.
;
; Kernarg (160 B):
;   +0x00: u64 draft_tokens_ptr   (u32 [K])
;   +0x08: u64 conf_probs_ptr     (f32 [K])
;   +0x10: u64 base_logits_ptr    (f32 [K, V_local])
;   +0x18: u64 markov_w1_ptr      (bf16 [V_total, 256])
;   +0x20: u64 markov_w2_ptr      (bf16 [V_local, 256])
;   +0x28: u64 head_hidden_ptr    (bf16 [K, H])
;   +0x30: u64 conf_w_ptr         (bf16 [H + 256])
;   +0x38: u64 conf_b_ptr         (f32  [1])
;   +0x40: u64 inbox_p0           (P2P VRAM, 3 * K * tp_size * 16 B, init 0x80000000)
;   +0x48: u64 inbox_p1
;   +0x50: u64 inbox_p2
;   +0x58: u64 inbox_p3
;   +0x60: u64 wg_sync_ptr        (local VRAM, 3 * K * (n_wgs+1) * 16 B, init 0x80000000)
;   +0x68: u64 timeout_rec_ptr    (coherent host mem, u32[4]: {flag, rank, step, stage})
;   +0x70: u32 K                  (draft block size, e.g. 7)
;   +0x74: u32 V_local            (vocab rows on this rank)
;   +0x78: u32 vocab_base         (global vocab offset for this rank)
;   +0x7C: u32 H                  (hidden_size, multiple of 128, e.g. 6144)
;   +0x80: u32 last_token         (initial prev token ID)
;   +0x84: u32 my_rank            (0..tp_size-1)
;   +0x88: u32 tp_size            (1..4)
;   +0x8C: u32 n_wgs              (resident workgroups per rank, >= 1)
;   +0x90: u32 cur_slot_idx       (call_idx % 3)
;   +0x94: u32 clr_slot_idx       ((call_idx + 2) % 3)
;   +0x98: u32 poll_limit         (max poll iterations per barrier, e.g. 98304)
;   +0x9C: u32 reserved
;
; LDS (2048 B):
;   [0..1023]:    m_emb FP32[256]
;   [1024..1535]: wg_red_val FP32[128]
;   [1536..2047]: wg_red_idx u32[128]
;
; Launch: block_x = 128 (4 waves), grid_x = n_wgs * 128, lds_bytes = 2048, vgprs = 44
; ============================================================================
bits 64
%include "dspark_common.inc"

%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst4, vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (0x003C0000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4    ; vaddr, vdata4, saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (0x003C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Deterministic argmax update: if (cand_v > best_v) || (cand_v == best_v && cand_i < best_i)
;   best_v = cand_v; best_i = cand_i
; Args: v_best_v, v_best_i, v_cand_v, v_cand_i, s_tmp0, s_tmp1
%macro ARGMAX_UPDATE 6
    R4_V_CMP_GT_F32_E32  R_VSRC(%3), %1             ; vcc = (cand_v > best_v) -- wait: CMP_GT(src0, vsrc1) is src0 > vsrc1!
    R4_S_MOV_B32         %5, S_VCC_LO
    DSPARK_V_CMP_EQ_F32_E32 R_VSRC(%3), %1             ; vcc = (cand_v == best_v)
    R4_S_MOV_B32         %6, S_VCC_LO
    DSPARK_V_CMP_LT_U32_E32 R_VSRC(%4), %2             ; vcc = (cand_i < best_i)
    R4_S_AND_B32         %6, %6, S_VCC_LO
    R4_S_OR_B32          S_VCC_LO, %5, %6
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), %3
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), %4
%endmacro

%ifdef MM_T4_PAGED
; ============================================================================
; Batched multi-sequence Markov + Confidence head (-DMM_T4_PAGED, n_seqs=1..8)
;
; Shares a single markov_w2 HBM stream (double-buffered 16 B loads) and ONE
; inter-WG + TP4 Lamport argmax barrier per step across up to 8 sequences
; (7 shared barriers total instead of 7 * n_seqs).
;
; Kernarg (192 B):
;   +0x00..+0x9B: identical to DsparkMarkovKernarg (base pointers cover [n_seqs, K, ...])
;   +0x9C: u32 n_seqs           (1..8; 0 treated as 1 using last_token at +0x80)
;   +0xA0: u32 last_tokens[8]   (initial prev token per sequence 0..n_seqs-1)
;
; LDS (16384 B):
;   [0..8191]:     m_emb[0..7]      FP32[256] (1024 B/seq)
;   [8192..12287]: wg_red_val[0..7] FP32[128] (512 B/seq; [8192..8227] reused for status+winners)
;   [12288..16383]: wg_red_idx[0..7] u32[128] (512 B/seq)
;
; wg_sync layout:  3 * K * (n_wgs * 8 + 2) * 16 B (init 0x80000000)
; mk_inbox layout: 3 * K * (tp_size * 8)   * 16 B (init 0x80000000)
; ============================================================================
%macro BF16_WIDEN4_INTO 2 ; dst_base (4 FP32), src_base (2 packed BF16)
    %assign %%i 3
    %rep 4
        dd 0x7e00e500 | (((%1)+%%i) << 17) | ((%%i & 1) << 7) | ((%2)+%%i/2)
        %assign %%i %%i-1
    %endrep
%endmacro

%macro T4_DOT8_SEQ 2 ; v_acc, lds_seq_base
    R4_DS_LOAD_B128      48, 30, (%2)
    R4_DS_LOAD_B128      52, 30, ((%2) + 16)
    R4_S_WAIT_DSCNT      0
    R4_V_FMAC_F32_E32    %1, R_VSRC(40), 48
    R4_V_FMAC_F32_E32    %1, R_VSRC(41), 49
    R4_V_FMAC_F32_E32    %1, R_VSRC(42), 50
    R4_V_FMAC_F32_E32    %1, R_VSRC(43), 51
    R4_V_FMAC_F32_E32    %1, R_VSRC(44), 52
    R4_V_FMAC_F32_E32    %1, R_VSRC(45), 53
    R4_V_FMAC_F32_E32    %1, R_VSRC(46), 54
    R4_V_FMAC_F32_E32    %1, R_VSRC(47), 55
%endmacro

%macro T4_V_READLANE_B32_SGPR 3 ; sdst, vsrc, s_lane
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((%3) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 192, 16384, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..n_wgs-1)

    ; Load scalar params (+0x70..+0x9F) -> s[20..31], primary ptrs -> s[4..19]
    R4_S_LOAD_B256       20, 0, 112                 ; s20=K, s21=V_local, s22=vocab_base, s23=H, s24=last_tok, s25=my_rank, s26=tp_size, s27=n_wgs
    R4_S_LOAD_B128       28, 0, 144                 ; s28=cur_slot, s29=clr_slot, s30=poll_limit, s31=n_seqs
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 27
    R4_S_CBRANCH_SCC1    .wg_ok
    R4_S_ENDPGM
.wg_ok:
    ; Load initial prev_tok[0..7] into v56 (lanes 0..7 of all 4 waves)
    R4_V_AND_B32_E32     20, R_IMM(31), 0
    R4_V_CMP_GT_U32_E32  R_IMM(8), 20
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20
    R4_GLOBAL_LOAD_B32   56, 20, 0, 160             ; kernarg + 0xA0 + lane*4
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; Normalize n_seqs == 0 -> 1 using legacy last_token (s24); clamp > 8 -> 8
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .nseqs_nonzero
    R4_S_MOV_B32         31, R_IMM(1)
    R4_V_MOV_B32_E32     56, 24
.nseqs_nonzero:
    R4_S_CMP_LT_U32      31, R_IMM(9)
    R4_S_CBRANCH_SCC1    .nseqs_ok
    R4_S_MOV_B32         31, R_IMM(8)
.nseqs_ok:

    ; Load my_inbox (s[32:33]), wg_sync (s[34:35]), timeout_rec (s[36:37])
    R4_S_LSHL_B32        70, 25, R_IMM(3)
    R4_S_ADD_CO_U32      70, 0, 70
    R4_S_ADD_CO_CI_U32   71, 1, R_IMM(0)
    R4_S_LOAD_B64        32, 70, 64
    R4_S_LOAD_B64        34, 0, 96
    R4_S_LOAD_B64        36, 0, 104
    R4_S_WAIT_KMCNT      0

    ; Constants:
    ;   s38 = SENTINEL (0x80000000), s39 = 512, s93 = 1024, s94 = 0xFFFF0000, s95 = -inf
    ;   v[60..63] = SENTINEL (constant 16 B clear vector)
    ;   s40 = step_wg_stride = (n_wgs * 8 + 2) * 16 B
    ;   s41 = step_inbox_stride = tp_size * 8 * 16 B
    R4_S_MOV_B32_LIT     38, 0x80000000
    R4_S_LSHL_B32        39, R_IMM(1), R_IMM(9)
    R4_S_LSHL_B32        93, R_IMM(1), R_IMM(10)
    R4_S_MOV_B32_LIT     94, 0xFFFF0000
    R4_S_MOV_B32_LIT     95, 0xFF800000
    R4_V_MOV_B32_E32     60, 38
    R4_V_MOV_B32_E32     61, 38
    R4_V_MOV_B32_E32     62, 38
    R4_V_MOV_B32_E32     63, 38
    R4_S_LSHL_B32        40, 27, R_IMM(3)           ; n_wgs * 8
    R4_S_ADD_CO_U32      40, 40, R_IMM(2)           ; n_wgs * 8 + 2
    R4_S_LSHL_B32        40, 40, R_IMM(4)           ; * 16 B
    R4_S_LSHL_B32        41, 26, R_IMM(7)           ; tp_size * 128 B
    R4_S_MUL_I32         46, 20, 40
    R4_S_MUL_I32         42, 28, 46                 ; cur_wg_base
    R4_S_MUL_I32         43, 29, 46                 ; clr_wg_base
    R4_S_MUL_I32         46, 20, 41
    R4_S_MUL_I32         44, 28, 46                 ; cur_inbox_base
    R4_S_MUL_I32         45, 29, 46                 ; clr_inbox_base

    R4_V_LSHRREV_B32_E32 20, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 73, 20                   ; s73 = wave_id (0..3)
    R4_S_MUL_I32         74, 26, 21                 ; s74 = V_total
    R4_S_LSHL_B32        54, 21, R_IMM(2)           ; V_local * 4
    R4_S_MUL_I32         75, 20, 54                 ; s75 = seq_logit_stride = K * V_local * 4
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8
    R4_S_LSHL_B32        47, 27, R_IMM(7)           ; s47 = n_wgs * 128
    R4_S_LSHL_B32        48, 2, R_IMM(7)
    R4_V_ADD_NC_U32_E32  3, 48, 0                   ; v3 = row_init
    R4_S_MOV_B32         49, R_IMM(0)               ; s49 = step (0..K-1)

.step_lp:
    R4_S_CMP_LT_U32      49, 20
    R4_S_CBRANCH_SCC1    .do_step
    R4_S_ENDPGM
.do_step:
    ; 1. Load m_emb[0..n_seqs-1] = markov_w1[prev_tok[s], :] -> LDS[s*1024]
    R4_S_MOV_B32         92, R_IMM(0)
.memb_lp:
    R4_S_CMP_LT_U32      92, 31
    R4_S_CBRANCH_SCC0    .memb_done
    T4_V_READLANE_B32_SGPR 58, 56, 92               ; s58 = prev_tok[s] from v56 lane s
    R4_S_CMP_LT_U32      58, 74
    R4_S_CBRANCH_SCC1    .memb_prev_ok
    R4_S_MOV_B32         72, R_IMM(4)
    R4_S_BRANCH          .write_timeout
.memb_prev_ok:
    R4_S_MOV_B32         50, 10
    R4_S_MOV_B32         51, 11
    DSPARK_ADD_MUL_U64      50, 58, 39, 52, 53
    R4_GLOBAL_LOAD_B32   36, 1, 50, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 37, R_IMM(16), 36
    R4_V_AND_B32_E32     38, 94, 36
    R4_S_LSHL_B32        56, 92, R_IMM(10)          ; s * 1024 B
    R4_V_ADD_NC_U32_E32  20, 56, 2                  ; s * 1024 + tid * 8
    R4_DS_STORE_B32      20, 37, 0
    R4_DS_STORE_B32      20, 38, 4
    R4_S_ADD_CO_U32      92, 92, R_IMM(1)
    R4_S_BRANCH          .memb_lp
.memb_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 2. Stream markov_w2 ONCE across all n_seqs sequences (double-buffered 16 B loads)
    R4_S_MOV_B32         50, 8
    R4_S_MOV_B32         51, 9
    R4_S_LSHL_B32        54, 21, R_IMM(2)           ; V_local * 4
    DSPARK_ADD_MUL_U64      50, 49, 54, 52, 53         ; s[50:51] = base_logits[0, step, 0]

    %assign s 0
    %rep 8
        R4_V_MOV_B32_E32 (4+s),  95                 ; best_val[s] = -inf
        R4_V_MOV_B32_E32 (12+s), R_NEG(1)           ; best_idx[s] = 0xFFFFFFFF
        %assign s s+1
    %endrep
    R4_V_MOV_B32_E32     28, R_VSRC(3)              ; v28 = cur_row

.row_lp:
    R4_V_CMP_GT_U32_E32  21, 28
    R4_S_CBRANCH_VCCZ    .rows_done
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO

    ; Issue parallel base_logits[s, step, cur_row] loads + first 16 B of markov_w2[cur_row]
    R4_V_LSHLREV_B32_E32 48, R_IMM(2), 28           ; cur_row * 4 B
    R4_GLOBAL_LOAD_B32   20, 48, 50, 0
    %assign s 1
    %rep 7
        R4_S_CMP_LT_U32      31, R_IMM(s + 1)
        R4_S_CBRANCH_SCC1    .bl_done
        R4_V_ADD_NC_U32_E32  48, 75, 48
        R4_GLOBAL_LOAD_B32   (20+s), 48, 50, 0
        %assign s s+1
    %endrep
.bl_done:
    R4_V_LSHLREV_B32_E32 29, R_IMM(9), 28           ; v29 = cur_row * 512 B
    R4_GLOBAL_LOAD_B128  32, 29, 12, 0              ; prefetch dims 0..7 (8 BF16 = 16 B)
    R4_V_ADD_NC_U32_E32  29, R_IMM(16), 29
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32         56, R_IMM(0)               ; lds_off scalar (0..1024 step 32)
    R4_V_MOV_B32_E32     30, R_IMM(0)               ; v30 = lds_off
.dot_lp:
    R4_S_ADD_CO_U32      56, 56, R_IMM(32)
    R4_S_CMP_LT_U32      56, 93                     ; s93 = 1024
    R4_S_CBRANCH_SCC0    .no_prefetch
    R4_GLOBAL_LOAD_B128  36, 29, 12, 0              ; prefetch next 8 BF16 into v[36:39]
    R4_V_ADD_NC_U32_E32  29, R_IMM(16), 29
.no_prefetch:
    BF16_WIDEN4_INTO     40, 32                     ; v[40:43] = dims 0..3 FP32
    BF16_WIDEN4_INTO     44, 34                     ; v[44:47] = dims 4..7 FP32
    T4_DOT8_SEQ          20, 0
    %assign s 1
    %rep 7
        R4_S_CMP_LT_U32      31, R_IMM(s + 1)
        R4_S_CBRANCH_SCC1    .dot_seqs_done
        T4_DOT8_SEQ          (20+s), (s * 1024)
        %assign s s+1
    %endrep
.dot_seqs_done:
    R4_V_ADD_NC_U32_E32  30, R_IMM(32), 30
    R4_S_CMP_LT_U32      56, 93
    R4_S_CBRANCH_SCC0    .dot_done
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     32, R_VSRC(36)
    R4_V_MOV_B32_E32     33, R_VSRC(37)
    R4_V_MOV_B32_E32     34, R_VSRC(38)
    R4_V_MOV_B32_E32     35, R_VSRC(39)
    R4_S_BRANCH          .dot_lp
.dot_done:
    ; cur_row strictly increases per thread (< 0xFFFFFFFF), so strict > preserves lowest-index ties
    ; and rejects NaN (leaving best_idx=0xFFFFFFFF -> stage-4 fail-closed).
    R4_V_ADD_NC_U32_E32  31, 22, 28                 ; v31 = global_idx
    %assign s 0
    %rep 8
        R4_V_CMP_GT_F32_E32  R_VSRC(20+s), (4+s)
        R4_V_CNDMASK_B32_E32 (4+s),  R_VSRC(4+s),  (20+s)
        R4_V_CNDMASK_B32_E32 (12+s), R_VSRC(12+s), 31
        %assign s s+1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_V_ADD_NC_U32_E32  28, 47, 28
    R4_S_BRANCH          .row_lp

.rows_done:
    ; 3. Store all 8 per-thread winners into LDS[8192 + s*512], LDS[12288 + s*512]
    %assign s 0
    %rep 8
        R4_DS_STORE_B32      1, (4+s),  (8192 + s * 512)
        R4_DS_STORE_B32      1, (12+s), (12288 + s * 512)
        %assign s s+1
    %endrep
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Compact 128-thread intra-WG tree reduction loop over s = 0..n_seqs-1
    R4_S_MOV_B32         92, R_IMM(0)               ; s92 = s_idx
.wg_red_seq_lp:
    R4_S_CMP_LT_U32      92, 31
    R4_S_CBRANCH_SCC0    .wg_red_all_done
    R4_S_LSHL_B32        56, 92, R_IMM(9)           ; s_idx * 512
    R4_V_ADD_NC_U32_E32  14, 56, 1                  ; v14 = s_idx * 512 + tid * 4
    R4_DS_LOAD_B32       16, 14, 8192
    R4_DS_LOAD_B32       17, 14, 12288
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         57, R_IMM(64)              ; stride = 64, 32, 16, 8, 4, 2, 1
.wg_red_st_lp:
    R4_V_CMP_GT_U32_E32  57, 0                      ; tid < stride
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_LSHL_B32        58, 57, R_IMM(2)           ; stride * 4
    R4_V_ADD_NC_U32_E32  15, 58, 14
    R4_DS_LOAD_B32       18, 15, 8192
    R4_DS_LOAD_B32       19, 15, 12288
    R4_S_WAIT_DSCNT      0
    ARGMAX_UPDATE        16, 17, 18, 19, 58, 59
    R4_DS_STORE_B32      14, 16, 8192
    R4_DS_STORE_B32      14, 17, 12288
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BARRIER
    R4_S_LSHR_B32        57, 57, R_IMM(1)
    R4_S_CMP_EQ_U32      57, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wg_red_st_lp
    R4_S_ADD_CO_U32      92, 92, R_IMM(1)
    R4_S_BRANCH          .wg_red_seq_lp
.wg_red_all_done:

    ; 4. Cross-WG reduction & TP4 Lamport argmax (Wave 0 only, ONE barrier per step!)
    R4_S_CMP_EQ_U32      73, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sync_status_barrier

    R4_S_CMP_EQ_U32      27, R_IMM(1)
    R4_S_CBRANCH_SCC1    .rank_argmax_ready

    ; Compute wg_sync step offsets: s62 = cur_wg_base + step * step_wg_stride
    R4_S_MUL_I32         62, 49, 40
    R4_S_ADD_CO_U32      63, 43, 62                 ; clr_wg_step_off
    R4_S_ADD_CO_U32      62, 42, 62                 ; cur_wg_step_off

    ; Wave 0 lanes 0..n_seqs-1 push all n_seqs records to wg_sync[cur][step][tgid*8 + s] & clear clr
    R4_V_CMP_GT_U32_E32  31, 0                      ; tid < n_seqs
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_LSHLREV_B32_E32 14, R_IMM(9), 0            ; s * 512
    R4_DS_LOAD_B32       24, 14, 8192               ; wg_val[s]
    R4_DS_LOAD_B32       25, 14, 12288              ; wg_idx[s]
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     39, R_IMM(0)               ; +0.0f for -0.0f sanitization
    R4_V_CMP_EQ_U32_E32  38, 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 39
    R4_S_LSHL_B32        64, 2, R_IMM(3)            ; tgid * 8
    R4_V_ADD_NC_U32_E32  15, 64, 0                  ; tgid * 8 + s
    R4_V_LSHLREV_B32_E32 15, R_IMM(4), 15           ; * 16 B
    R4_V_ADD_NC_U32_E32  20, 62, 15                 ; cur_wg_step_off + (tgid*8 + s)*16
    R4_S_ADD_CO_U32      66, 49, R_IMM(1)
    R4_V_MOV_B32_E32     26, 66                     ; tag = step + 1
    R4_V_MOV_B32_E32     27, R_VSRC(0)              ; seq = s
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 34, 0
    R4_V_ADD_NC_U32_E32  20, 63, 15                 ; clr_wg_step_off + (tgid*8 + s)*16
    G1250_GLOBAL_STORE_B128_SYS 20, 60, 34, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55

    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .non_wg0_wait_bcast

    ; WG 0 Wave 0 polls all n_wgs WGs in parallel (32 lanes/iter) for each s = 0..n_seqs-1
    R4_S_MOV_B32         92, R_IMM(0)
.wg0_poll_seq:
    R4_S_CMP_LT_U32      92, 31
    R4_S_CBRANCH_SCC0    .rank_argmax_ready
    R4_V_MOV_B32_E32     16, 95
    R4_V_MOV_B32_E32     17, R_NEG(1)
    R4_V_MOV_B32_E32     12, R_VSRC(0)              ; g = lane (0..31)
.wg0_poll_g:
    R4_V_CMP_GT_U32_E32  27, 12                     ; g < n_wgs
    R4_S_CBRANCH_VCCZ    .wg0_poll_g_done
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_LSHLREV_B32_E32 20, R_IMM(3), 12           ; g * 8
    R4_V_ADD_NC_U32_E32  20, 92, 20                 ; g * 8 + s
    R4_V_LSHLREV_B32_E32 20, R_IMM(4), 20           ; * 16 B
    R4_V_ADD_NC_U32_E32  20, 62, 20                 ; + cur_wg_step_off
    R4_S_MOV_B32         67, 30                     ; poll_limit
.wg0_spin_g:
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .timed_out_wg_restore
    R4_S_SUB_CO_U32      67, 67, R_IMM(1)
    G1250_GLOBAL_LOAD_B128_SYS 24, 20, 34, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_EQ_U32_E32  38, 24                     ; val == SENT?
    R4_S_MOV_B32         68, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  38, 26                     ; tag == SENT?
    R4_S_OR_B32          68, 68, S_VCC_LO
    R4_S_AND_B32         68, 68, S_EXEC_LO          ; any active lane still SENT?
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .wg0_spin_g
    ARGMAX_UPDATE        16, 17, 24, 25, 58, 59
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_V_ADD_NC_U32_E32  12, R_IMM(32), 12
    R4_S_BRANCH          .wg0_poll_g
.timed_out_wg_restore:
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BRANCH          .timed_out_wg
.wg0_poll_g_done:
    ; Reduce Wave 0's 32 lanes via LDS[8192 + s*512] / LDS[12288 + s*512] (single wave -> no barrier!)
    R4_S_LSHL_B32        56, 92, R_IMM(9)
    R4_V_ADD_NC_U32_E32  14, 56, 1
    R4_DS_STORE_B32      14, 16, 8192
    R4_DS_STORE_B32      14, 17, 12288
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         57, R_IMM(16)              ; stride = 16, 8, 4, 2, 1
.w0_red_lp:
    R4_V_CMP_GT_U32_E32  57, 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_LSHL_B32        58, 57, R_IMM(2)
    R4_V_ADD_NC_U32_E32  15, 58, 14
    R4_DS_LOAD_B32       18, 15, 8192
    R4_DS_LOAD_B32       19, 15, 12288
    R4_S_WAIT_DSCNT      0
    ARGMAX_UPDATE        16, 17, 18, 19, 58, 59
    R4_DS_STORE_B32      14, 16, 8192
    R4_DS_STORE_B32      14, 17, 12288
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_LSHR_B32        57, 57, R_IMM(1)
    R4_S_CMP_EQ_U32      57, R_IMM(0)
    R4_S_CBRANCH_SCC0    .w0_red_lp
    R4_S_ADD_CO_U32      92, 92, R_IMM(1)
    R4_S_BRANCH          .wg0_poll_seq

.rank_argmax_ready:
    ; 5. WG 0 Wave 0 TP4 Lamport argmax across tp_size ranks (ONE round-trip for ALL n_seqs!)
    R4_S_CMP_EQ_U32      26, R_IMM(1)
    R4_S_CBRANCH_SCC1    .global_winner_ready

    R4_S_MUL_I32         64, 49, 41
    R4_S_ADD_CO_U32      62, 44, 64                 ; cur_inbox_step_off
    R4_S_ADD_CO_U32      63, 45, 64                 ; clr_inbox_step_off

    ; Wave 0 lanes 0..n_seqs-1 push all n_seqs rank winners to all tp_size peers in parallel
    R4_V_CMP_GT_U32_E32  31, 0                      ; tid < n_seqs
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_LSHLREV_B32_E32 14, R_IMM(9), 0            ; s * 512
    R4_DS_LOAD_B32       24, 14, 8192
    R4_DS_LOAD_B32       25, 14, 12288
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     39, R_IMM(0)               ; +0.0f for -0.0f sanitization
    R4_V_CMP_EQ_U32_E32  38, 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 39
    R4_S_LSHL_B32        65, 25, R_IMM(3)           ; my_rank * 8
    R4_V_ADD_NC_U32_E32  20, 65, 0                  ; my_rank * 8 + s
    R4_V_LSHLREV_B32_E32 20, R_IMM(4), 20           ; * 16 B
    R4_V_ADD_NC_U32_E32  20, 62, 20                 ; cur_inbox_step_off + (my_rank*8 + s)*16
    R4_S_ADD_CO_U32      66, 49, R_IMM(1)
    R4_V_MOV_B32_E32     26, 66
    R4_V_MOV_B32_E32     27, R_VSRC(0)
    R4_S_MOV_B32         64, R_IMM(0)
.push_peer:
    R4_S_CMP_LT_U32      64, 26
    R4_S_CBRANCH_SCC0    .push_peer_done
    R4_S_LSHL_B32        67, 64, R_IMM(3)
    R4_S_ADD_CO_U32      68, 0, 67
    R4_S_ADD_CO_CI_U32   69, 1, R_IMM(0)
    R4_S_LOAD_B64        70, 68, 64
    R4_S_WAIT_KMCNT      0
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 70, 0
    R4_S_ADD_CO_U32      64, 64, R_IMM(1)
    R4_S_BRANCH          .push_peer
.push_peer_done:
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; Clear own clr_slot: Wave 0 lanes 0..(tp_size*8 - 1) clear all slots in one parallel store
    R4_S_LSHL_B32        64, 26, R_IMM(3)           ; tp_size * 8 (<= 32)
    R4_V_CMP_GT_U32_E32  64, 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_LSHLREV_B32_E32 20, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  20, 63, 20
    G1250_GLOBAL_STORE_B128_SYS 20, 60, 32, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; Parallel Wave 0 peer poll across all (r < tp_size, s < n_seqs) lanes (<= 32 lanes)
    R4_V_AND_B32_E32     14, R_IMM(7), 0            ; s = tid & 7
    R4_V_CMP_GT_U32_E32  31, 14                     ; s < n_seqs
    R4_S_MOV_B32         64, S_VCC_LO
    R4_S_LSHL_B32        65, 26, R_IMM(3)           ; tp_size * 8
    R4_V_CMP_GT_U32_E32  65, 0                      ; tid < tp_size * 8
    R4_S_AND_B32         64, 64, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 55, 64
    R4_V_LSHLREV_B32_E32 20, R_IMM(4), 0            ; (r * 8 + s) * 16 B
    R4_V_ADD_NC_U32_E32  20, 62, 20
    R4_S_MOV_B32         68, 30                     ; poll_limit
.spin_peer:
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC1    .timed_out_peer_restore
    R4_S_SUB_CO_U32      68, 68, R_IMM(1)
    G1250_GLOBAL_LOAD_B128_SYS 24, 20, 32, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_EQ_U32_E32  38, 24
    R4_S_MOV_B32         69, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  38, 26
    R4_S_OR_B32          69, 69, S_VCC_LO
    R4_S_AND_B32         69, 69, S_EXEC_LO
    R4_S_CMP_EQ_U32      69, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_peer
    R4_DS_STORE_B32      1, 24, 8192                ; peer_val[r*8 + s]
    R4_DS_STORE_B32      1, 25, 12288               ; peer_idx[r*8 + s]
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; Reduce across r = 0..tp_size-1 for lanes 0..n_seqs-1 in parallel
    R4_V_CMP_GT_U32_E32  31, 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_MOV_B32_E32     16, 95
    R4_V_MOV_B32_E32     17, R_NEG(1)
    R4_S_MOV_B32         64, R_IMM(0)
.red_peer_r:
    R4_S_CMP_LT_U32      64, 26
    R4_S_CBRANCH_SCC0    .red_peer_done
    R4_S_LSHL_B32        65, 64, R_IMM(5)           ; r * 8 * 4 B
    R4_V_ADD_NC_U32_E32  15, 65, 1                  ; (r * 8 + s) * 4 B
    R4_DS_LOAD_B32       18, 15, 8192
    R4_DS_LOAD_B32       19, 15, 12288
    R4_S_WAIT_DSCNT      0
    ARGMAX_UPDATE        16, 17, 18, 19, 58, 59
    R4_S_ADD_CO_U32      64, 64, R_IMM(1)
    R4_S_BRANCH          .red_peer_r
.red_peer_done:
    R4_V_LSHLREV_B32_E32 14, R_IMM(9), 0            ; s * 512 B
    R4_DS_STORE_B32      14, 17, 12288
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BRANCH          .global_winner_ready
.timed_out_peer_restore:
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BRANCH          .timed_out_peer

.global_winner_ready:
    ; Wave 0 lanes 0..n_seqs-1 validate winners < V_total & store draft_tokens[s * K + step]
    R4_S_ADD_CO_U32      66, 49, R_IMM(1)
    R4_V_MOV_B32_E32     21, 66                     ; unused slots filled with step+1 != SENTINEL
    R4_V_CMP_GT_U32_E32  31, 0                      ; tid < n_seqs
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_LSHLREV_B32_E32 14, R_IMM(9), 0            ; s * 512
    R4_DS_LOAD_B32       21, 14, 12288              ; winner_tok[s]
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_U32_E32  74, 21                     ; winner_tok[s] < V_total
    R4_S_CMP_EQ_U32      S_VCC_LO, S_EXEC_LO
    R4_S_CBRANCH_SCC0    .wg0_invalid_restore
    R4_V_MUL_LO_U32      20, R_VSRC(0), 20          ; s * K
    R4_V_ADD_NC_U32_E32  20, 49, 20                 ; s * K + step
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20           ; * 4 B
    R4_GLOBAL_STORE_B32  20, 21, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lanes 0..7 stage winners to LDS[8192..8223]
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_DS_STORE_B32      1, 21, 8192
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_MOV_B32         72, R_IMM(0)
    R4_S_BRANCH          .wg0_maybe_bcast

.wg0_invalid_restore:
    R4_S_MOV_B32         S_EXEC_LO, 55
.wg0_invalid_winner:
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lanes 0..7 stage 0xFFFFFFFF to LDS[8192..8223]
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_MOV_B32_E32     21, R_NEG(1)
    R4_DS_STORE_B32      1, 21, 8192
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_MOV_B32         72, R_IMM(4)

.wg0_maybe_bcast:
    R4_S_CMP_EQ_U32      27, R_IMM(1)
    R4_S_CBRANCH_SCC1    .w0_publish_status
    R4_S_MUL_I32         62, 49, 40
    R4_S_ADD_CO_U32      63, 43, 62
    R4_S_ADD_CO_U32      62, 42, 62
    R4_S_LSHL_B32        64, 27, R_IMM(7)           ; n_wgs * 8 * 16 B
    R4_V_CMP_GT_U32_E32  R_IMM(2), 0                ; lanes 0..1 push & clear both B128 bcast slots
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_LSHLREV_B32_E32 22, R_IMM(4), 0            ; tid * 16 B
    R4_DS_LOAD_B128      24, 22, 8192               ; lane0={w0..w3}, lane1={w4..w7}
    R4_S_WAIT_DSCNT      0
    R4_S_ADD_CO_U32      65, 62, 64
    R4_V_ADD_NC_U32_E32  20, 65, 22
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 34, 0
    R4_S_ADD_CO_U32      65, 63, 64
    R4_V_ADD_NC_U32_E32  20, 65, 22
    G1250_GLOBAL_STORE_B128_SYS 20, 60, 34, 0       ; clear both clr bcast slots
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BRANCH          .w0_publish_status

.non_wg0_wait_bcast:
    ; Non-WG0 Wave 0 lanes 0..1 poll both B128 broadcast slots ({w0..w3}, {w4..w7}) in parallel
    R4_S_LSHL_B32        64, 27, R_IMM(7)           ; n_wgs * 8 * 16 B
    R4_S_ADD_CO_U32      65, 62, 64
    R4_V_LSHLREV_B32_E32 22, R_IMM(4), 0            ; tid * 16 B
    R4_V_ADD_NC_U32_E32  20, 65, 22                 ; bcast_base + tid * 16 B
    R4_S_MOV_B32         67, 30
.spin_bcast:
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .timed_out_bcast
    R4_S_SUB_CO_U32      67, 67, R_IMM(1)
    R4_V_CMP_GT_U32_E32  R_IMM(2), 0                ; lanes 0..1 load & stage both B128 slots
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    G1250_GLOBAL_LOAD_B128_SYS 24, 20, 34, 0
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     22, 24, 8192
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lanes 0..7 check != SENTINEL
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_DS_LOAD_B32       21, 1, 8192
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_EQ_U32_E32  38, 21
    R4_S_AND_B32         68, S_VCC_LO, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_bcast
    ; Validate all active broadcast winners 0..n_seqs-1 < V_total in parallel (v21 already loaded)
    R4_V_CMP_GT_U32_E32  31, 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_CMP_GT_U32_E32  74, 21
    R4_S_CMP_EQ_U32      S_VCC_LO, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_CBRANCH_SCC0    .timed_out_invalid

.w0_ok:
    R4_S_MOV_B32         72, R_IMM(0)
    R4_S_BRANCH          .w0_publish_status
.timed_out_wg:
    R4_S_MOV_B32         72, R_IMM(1)
    R4_S_BRANCH          .w0_publish_status
.timed_out_peer:
    R4_S_MOV_B32         72, R_IMM(2)
    R4_S_BRANCH          .w0_publish_status
.timed_out_bcast:
    R4_S_MOV_B32         72, R_IMM(3)
    R4_S_BRANCH          .w0_publish_status
.timed_out_invalid:
    R4_S_MOV_B32         72, R_IMM(4)
.w0_publish_status:
    ; winners[0..7] already staged in LDS[8192..8223]; lane 0 publishes status to LDS[8192 + 32]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     23, 72
    R4_DS_STORE_B32      20, 23, (8192 + 32)
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55

.sync_status_barrier:
    R4_S_BARRIER
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_DS_LOAD_B32       23, 20, (8192 + 32)
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 72, 23
    R4_S_CMP_EQ_U32      72, R_IMM(0)
    R4_S_CBRANCH_SCC0    .write_timeout
    ; All 4 waves load winners[0..7] into v56 (lanes 0..7) before conf_seq_lp reuses LDS[8192]
    R4_V_AND_B32_E32     20, R_IMM(31), 0
    R4_V_CMP_GT_U32_E32  R_IMM(8), 20
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20
    R4_DS_LOAD_B32       56, 20, 8192
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .next_step

    ; 6. WG 0 computes confidence_prob[s * K + step] for s = 0..n_seqs-1
    R4_S_MOV_B32         92, R_IMM(0)
.conf_seq_lp:
    R4_S_CMP_LT_U32      92, 31
    R4_S_CBRANCH_SCC0    .next_step
    R4_S_MUL_I32         64, 92, 20                 ; s * K
    R4_S_ADD_CO_U32      64, 64, 49                 ; linear_row = s * K + step
    R4_S_MOV_B32         50, 14
    R4_S_MOV_B32         51, 15
    R4_S_LSHL_B32        54, 23, R_IMM(1)           ; H * 2 B
    DSPARK_ADD_MUL_U64      50, 64, 54, 52, 53         ; s[50:51] = head_hidden[s, step]

    R4_V_MOV_B32_E32     28, R_IMM(0)
    R4_V_LSHLREV_B32_E32 29, R_IMM(1), 0
    R4_S_MOV_B32         56, R_IMM(0)
    R4_S_LSHL_B32        57, R_IMM(1), R_IMM(8)
    R4_S_LSHL_B32        58, R_IMM(1), R_IMM(7)
.conf_h_lp:
    R4_S_CMP_LT_U32      56, 23
    R4_S_CBRANCH_SCC0    .conf_m_part
    BF16_LOAD1           30, 29, 50, 0
    BF16_LOAD1           31, 29, 16, 0
    R4_S_WAIT_LOADCNT    0
    BF16_WIDEN1          30
    BF16_WIDEN1          31
    R4_V_FMAC_F32_E32    28, R_VSRC(30), 31
    R4_V_ADD_NC_U32_E32  29, 57, 29
    R4_S_ADD_CO_U32      56, 56, 58
    R4_S_BRANCH          .conf_h_lp
.conf_m_part:
    R4_S_MOV_B32         50, 16
    R4_S_MOV_B32         51, 17
    DSPARK_ADD_U64_U32      50, 54                     ; conf_w + H * 2
    R4_S_LSHL_B32        56, 92, R_IMM(10)          ; s * 1024 B
    R4_V_ADD_NC_U32_E32  14, 56, 2                  ; s * 1024 + tid * 8
    R4_DS_LOAD_B32       30, 14, 0
    R4_DS_LOAD_B32       31, 14, 4
    R4_GLOBAL_LOAD_B32   32, 1, 50, 0
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 33, R_IMM(16), 32
    R4_V_AND_B32_E32     34, 94, 32
    R4_V_FMAC_F32_E32    28, R_VSRC(30), 33
    R4_V_FMAC_F32_E32    28, R_VSRC(31), 34

    ; Compact 128-thread tree sum in LDS[8192..8703]
    R4_DS_STORE_B32      1, 28, 8192
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32         57, R_IMM(64)
.conf_red_lp:
    R4_V_CMP_GT_U32_E32  57, 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_LSHL_B32        58, 57, R_IMM(2)
    R4_V_ADD_NC_U32_E32  15, 58, 1
    R4_DS_LOAD_B32       30, 15, 8192
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     28, R_VSRC(28), 30
    R4_DS_STORE_B32      1, 28, 8192
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BARRIER
    R4_S_LSHR_B32        57, 57, R_IMM(1)
    R4_S_CMP_EQ_U32      57, R_IMM(0)
    R4_S_CBRANCH_SCC0    .conf_red_lp

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_GLOBAL_LOAD_B32   30, 20, 18, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     28, R_VSRC(28), 30
    R4_V_MUL_F32_LIT     28, 0xBFB8AA3B, 28
    R4_V_EXP_F32_E32     28, R_VSRC(28)
    R4_V_ADD_F32_E32     28, R_F1, 28
    R4_V_RCP_F32_E32     28, R_VSRC(28)
    R4_S_LSHL_B32        65, 64, R_IMM(2)           ; (s * K + step) * 4 B
    R4_V_MOV_B32_E32     20, 65
    R4_GLOBAL_STORE_B32  20, 28, 6, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BARRIER
    R4_S_ADD_CO_U32      92, 92, R_IMM(1)
    R4_S_BRANCH          .conf_seq_lp

.next_step:
    R4_S_ADD_CO_U32      49, 49, R_IMM(1)
    R4_S_BARRIER
    R4_S_BRANCH          .step_lp

.write_timeout:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     24, R_IMM(1)
    R4_V_MOV_B32_E32     25, 25
    R4_V_MOV_B32_E32     26, 49
    R4_V_MOV_B32_E32     27, 72
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 36, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_ENDPGM

%else
GFX1250_KERNEL_DESC 256, 160, 2048, 44, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..n_wgs-1)

    ; Load scalar params (+0x70..+0x9F) into s[20..31]
    ;   s20=K, s21=V_local, s22=vocab_base, s23=H
    ;   s24=last_token (prev), s25=my_rank, s26=tp_size, s27=n_wgs
    ;   s28=cur_slot_idx, s29=clr_slot_idx, s30=poll_limit
    R4_S_LOAD_B256       20, 0, 112                 ; +0x70..+0x8F -> s[20..27]
    R4_S_LOAD_B128       28, 0, 144                 ; +0x90..+0x9F -> s[28..31]
    ; Load primary pointers (+0x00..+0x3F) into s[4..19]
    ;   s[4:5]=draft_tokens, s[6:7]=conf_probs, s[8:9]=base_logits, s[10:11]=markov_w1
    ;   s[12:13]=markov_w2, s[14:15]=head_hidden, s[16:17]=conf_w, s[18:19]=conf_b
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 27
    R4_S_CBRANCH_SCC1    .wg_ok
    R4_S_ENDPGM
.wg_ok:

    ; Compute own local inbox pointer s[32:33] = *(u64 *)(kernarg + 0x40 + my_rank*8)
    ; Use 2-aligned s[70:71] as address base and separate 2-aligned S_LOAD_B64 for s[34:35], s[36:37]
    R4_S_LSHL_B32        70, 25, R_IMM(3)
    R4_S_ADD_CO_U32      70, 70, R_IMM(64)
    R4_S_ADD_CO_U32      70, 0, 70
    R4_S_ADD_CO_CI_U32   71, 1, R_IMM(0)
    R4_S_LOAD_B64        32, 70, 0                  ; s[32:33] = my_inbox
    R4_S_LOAD_B64        34, 0, 96                  ; s[34:35] = wg_sync
    R4_S_LOAD_B64        36, 0, 104                 ; s[36:37] = timeout_rec
    R4_S_WAIT_KMCNT      0

    ; Constants:
    ;   s38 = SENTINEL = 0x80000000 (-0.0f)
    ;   s39 = stride_w2_row = 512 B (256 BF16)
    ;   s40 = step_wg_stride = (n_wgs + 1) * 16 B
    ;   s41 = step_inbox_stride = tp_size * 16 B
    ;   s42 = cur_wg_base = cur_slot_idx * K * step_wg_stride
    ;   s43 = clr_wg_base = clr_slot_idx * K * step_wg_stride
    ;   s44 = cur_inbox_base = cur_slot_idx * K * step_inbox_stride
    ;   s45 = clr_inbox_base = clr_slot_idx * K * step_inbox_stride
    R4_S_MOV_B32_LIT     38, 0x80000000
    R4_S_MOV_B32_LIT     39, 512
    R4_S_ADD_CO_U32      40, 27, R_IMM(1)
    R4_S_LSHL_B32        40, 40, R_IMM(4)
    R4_S_LSHL_B32        41, 26, R_IMM(4)
    R4_S_MUL_I32         46, 20, 40                 ; K * step_wg_stride
    R4_S_MUL_I32         42, 28, 46
    R4_S_MUL_I32         43, 29, 46
    R4_S_MUL_I32         46, 20, 41                 ; K * step_inbox_stride
    R4_S_MUL_I32         44, 28, 46
    R4_S_MUL_I32         45, 29, 46

    ; Thread coordinates:
    ;   v0 = tid (0..127)
    ;   v1 = tid * 4 (byte offset for LDS[0..127])
    ;   v2 = tid * 8 (byte offset for 2 FP32 in LDS[0..255])
    ;   s73 = wave_id (0..3), s74 = V_total = tp_size * V_local
    R4_V_LSHRREV_B32_E32 20, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 73, 20                   ; s73 = wave_id (0..3)
    R4_S_MUL_I32         74, 26, 21                 ; s74 = V_total = tp_size * V_local
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0

    ; Row stride across WGs: s47 = n_wgs * 128
    R4_S_LSHL_B32        47, 27, R_IMM(7)
    ; Initial row for this thread: v3 = tgid * 128 + tid
    R4_S_LSHL_B32        48, 2, R_IMM(7)
    R4_V_ADD_NC_U32_E32  3, 48, 0                   ; v3 = row_init

    R4_S_MOV_B32         49, R_IMM(0)               ; s49 = step (0..K-1)

.step_lp:
    R4_S_CMP_LT_U32      49, 20
    R4_S_CBRANCH_SCC1    .do_step
    R4_S_ENDPGM
.do_step:
    ; Guard prev token against out-of-range index before reading markov_w1[prev, :]
    R4_S_CMP_LT_U32      24, 74
    R4_S_CBRANCH_SCC1    .prev_ok
    R4_S_MOV_B32         72, R_IMM(4)
    R4_S_BRANCH          .write_timeout
.prev_ok:

    ; ------------------------------------------------------------------------
    ; 1. Load m_emb[0..255] = markov_w1[prev, :] -> LDS[0..1023] (2 BF16/thread)
    ; ------------------------------------------------------------------------
    R4_S_MOV_B32         50, 10
    R4_S_MOV_B32         51, 11
    DSPARK_ADD_MUL_U64      50, 24, 39, 52, 53         ; s[50:51] = w1 + prev * 512
    R4_GLOBAL_LOAD_B32   4, 1, 50, 0                ; v4 = 2 packed BF16 (dims 2*tid, 2*tid+1)
    R4_S_WAIT_LOADCNT    0
    ; Widen 2 packed BF16 in v4 -> v5 (lo), v6 (hi) FP32
    R4_S_MOV_B32_LIT     59, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 5, R_IMM(16), 4            ; lo16 << 16 = f32(d0)
    R4_V_AND_B32_E32     6, 59, 4                   ; hi16 & 0xFFFF0000 = f32(d1)
    R4_DS_STORE_B32      2, 5, 0
    R4_DS_STORE_B32      2, 6, 4
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ------------------------------------------------------------------------
    ; 2. Stream markov_w2_local[row, 0..255] + base_logits_local[step, row]
    ; ------------------------------------------------------------------------
    ; Base pointer for base_logits[step, 0]: s[50:51] = base_logits + (u64)step * V_local * 4
    R4_S_MOV_B32         50, 8
    R4_S_MOV_B32         51, 9
    R4_S_LSHL_B32        54, 21, R_IMM(2)           ; V_local * 4
    DSPARK_ADD_MUL_U64      50, 49, 54, 52, 53

    ; Thread argmax init: v10 = best_val (-inf), v11 = best_idx (0xFFFFFFFF)
    R4_V_MOV_B32_LIT     10, 0xFF800000             ; -inf
    R4_V_MOV_B32_LIT     11, 0xFFFFFFFF
    R4_V_MOV_B32_E32     12, R_VSRC(3)              ; v12 = cur_row

.row_lp:
    ; Check if ANY lane in this wave has cur_row < V_local
    R4_V_CMP_GT_U32_E32  21, 12                     ; vcc = (V_local > cur_row)
    R4_S_CBRANCH_VCCZ    .rows_done

    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO

    ; Load base_logits[step, cur_row] -> v13
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12           ; cur_row * 4 B
    R4_GLOBAL_LOAD_B32   13, 14, 50, 0              ; v13 = base_logit

    ; Compute 64-bit pointer or 32-bit byte offset for markov_w2[cur_row, 0]:
    ; V_local <= 200064 -> V_local * 512 <= 102.4 MB < 4 GiB -> 32-bit byte offset fits cleanly!
    R4_V_LSHLREV_B32_E32 15, R_IMM(9), 12           ; v15 = cur_row * 512 B
    R4_S_WAIT_LOADCNT    0                          ; v13 ready as accumulator!

    ; Dot product over 256 dims (64 iterations of 4 BF16 = 8 B global_load_b64 + 16 B ds_load_b128)
    R4_S_MOV_B32         56, R_IMM(0)               ; s56 = d_off_bytes_lds (0..1024 step 16)
    R4_S_MOV_B32_LIT     57, 1024
    R4_V_MOV_B32_E32     16, R_IMM(0)               ; v16 = lds byte offset
.dot_lp:
    BF16_LOAD4           20, 15, 12, 0              ; v[20:21] = 4 BF16 of w2
    R4_DS_LOAD_B128      24, 16, 0                  ; v[24:27] = 4 FP32 of m_emb
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0
    BF16_WIDEN4          20                         ; v[20:23] = 4 FP32 of w2
    R4_V_FMAC_F32_E32    13, R_VSRC(20), 24
    R4_V_FMAC_F32_E32    13, R_VSRC(21), 25
    R4_V_FMAC_F32_E32    13, R_VSRC(22), 26
    R4_V_FMAC_F32_E32    13, R_VSRC(23), 27
    R4_V_ADD_NC_U32_E32  15, R_IMM(8), 15
    R4_V_ADD_NC_U32_E32  16, R_IMM(16), 16
    R4_S_ADD_CO_U32      56, 56, R_IMM(16)
    R4_S_CMP_LT_U32      56, 57
    R4_S_CBRANCH_SCC1    .dot_lp

    ; Update thread argmax with (v13, global_idx = vocab_base + cur_row)
    R4_V_ADD_NC_U32_E32  17, 22, 12                 ; v17 = global_idx
    ARGMAX_UPDATE        10, 11, 13, 17, 58, 59

    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_V_ADD_NC_U32_E32  12, 47, 12                 ; cur_row += n_wgs * 128
    R4_S_BRANCH          .row_lp

.rows_done:
    ; ------------------------------------------------------------------------
    ; 3. Intra-WG argmax reduction in LDS (128 threads -> thread 0)
    ; ------------------------------------------------------------------------
    R4_DS_STORE_B32      1, 10, 1024                ; wg_red_val[tid]
    R4_DS_STORE_B32      1, 11, 1536                ; wg_red_idx[tid]
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Tree reduce stride = 64, 32, 16, 8, 4, 2, 1
    %assign st 64
    %rep 7
        R4_V_CMP_GT_U32_E32  R_IMM(st), 0           ; tid < st
        R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
        R4_DS_LOAD_B32       13, 1, (1024 + st*4)
        R4_DS_LOAD_B32       17, 1, (1536 + st*4)
        R4_S_WAIT_DSCNT      0
        ARGMAX_UPDATE        10, 11, 13, 17, 58, 59
        R4_DS_STORE_B32      1, 10, 1024
        R4_DS_STORE_B32      1, 11, 1536
        R4_S_WAIT_DSCNT      0
        R4_S_MOV_B32         S_EXEC_LO, 55
        R4_S_BARRIER
        %assign st st / 2
    %endrep

    ; ------------------------------------------------------------------------
    ; 4. Cross-WG reduction & TP4 Lamport argmax (Wave 0 only, uniform barrier!)
    ;    Only Wave 0 reloads LDS[1024]/LDS[1536] and runs cross-WG/peer polls,
    ;    then publishes (status, winner_tok) to LDS[1536..1543] across
    ;    .sync_status_barrier so all 4 waves branch uniformly on timeout.
    ; ------------------------------------------------------------------------
    R4_S_CMP_EQ_U32      73, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sync_status_barrier

    ; Reload WG winner from LDS[1024]/LDS[1536] in Wave 0 -> s60=wg_val, s61=wg_idx
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_DS_LOAD_B32       10, 20, 1024
    R4_DS_LOAD_B32       11, 20, 1536
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 60, 10
    R4_V_READFIRSTLANE_B32 61, 11
    ; Sanitize -0.0f (0x80000000) -> +0.0f (0x00000000) for Lamport sentinel safety
    R4_S_CMP_EQ_U32      60, 38
    R4_S_CBRANCH_SCC0    .wg_val_clean
    R4_S_MOV_B32         60, R_IMM(0)
.wg_val_clean:

    R4_S_CMP_EQ_U32      27, R_IMM(1)
    R4_S_CBRANCH_SCC1    .rank_argmax_ready         ; n_wgs == 1 -> WG 0 already has rank argmax!

    ; Compute wg_sync step offset: s62 = cur_wg_base + step * step_wg_stride
    R4_S_MUL_I32         62, 49, 40
    R4_S_ADD_CO_U32      63, 43, 62                 ; clr_wg_step_off
    R4_S_ADD_CO_U32      62, 42, 62                 ; cur_wg_step_off

    ; Lane 0 of every WG pushes (wg_val, wg_idx, step+1, 0) to wg_sync[cur][step][tgid]
    ; and clears wg_sync[clr][step][tgid]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_LSHL_B32        64, 2, R_IMM(4)            ; tgid * 16
    R4_S_ADD_CO_U32      65, 62, 64
    R4_V_MOV_B32_E32     20, 65
    R4_V_MOV_B32_E32     24, 60
    R4_V_MOV_B32_E32     25, 61
    R4_S_ADD_CO_U32      66, 49, R_IMM(1)
    R4_V_MOV_B32_E32     26, 66
    R4_V_MOV_B32_E32     27, R_IMM(0)
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 34, 0
    R4_S_ADD_CO_U32      65, 63, 64
    R4_V_MOV_B32_E32     20, 65
    R4_V_MOV_B32_E32     24, 38
    R4_V_MOV_B32_E32     25, 38
    R4_V_MOV_B32_E32     26, 38
    R4_V_MOV_B32_E32     27, 38
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 34, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55

    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .non_wg0_wait_bcast

    ; WG 0 Wave 0 polls all n_wgs slots in wg_sync[cur][step][0..n_wgs-1] with bounded poll_limit
    R4_S_MOV_B32         64, R_IMM(0)               ; g = 0
    R4_V_MOV_B32_LIT     10, 0xFF800000
    R4_V_MOV_B32_LIT     11, 0xFFFFFFFF
.wg0_poll_g:
    R4_S_CMP_LT_U32      64, 27
    R4_S_CBRANCH_SCC0    .wg0_done_local
    R4_S_LSHL_B32        65, 64, R_IMM(4)
    R4_S_ADD_CO_U32      65, 62, 65
    R4_V_MOV_B32_E32     20, 65
    R4_S_MOV_B32         67, 30                     ; s67 = poll_limit
.wg0_spin_g:
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .timed_out_wg
    R4_S_SUB_CO_U32      67, 67, R_IMM(1)
    G1250_GLOBAL_LOAD_B128_SYS 24, 20, 34, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 68, 24
    R4_V_READFIRSTLANE_B32 69, 26
    R4_S_CMP_EQ_U32      68, 38
    R4_S_CBRANCH_SCC1    .wg0_spin_g
    R4_S_CMP_EQ_U32      69, 38
    R4_S_CBRANCH_SCC1    .wg0_spin_g
    ARGMAX_UPDATE        10, 11, 24, 25, 58, 59
    R4_S_ADD_CO_U32      64, 64, R_IMM(1)
    R4_S_BRANCH          .wg0_poll_g
.wg0_done_local:
    R4_V_READFIRSTLANE_B32 60, 10
    R4_V_READFIRSTLANE_B32 61, 11
    R4_S_CMP_EQ_U32      60, 38
    R4_S_CBRANCH_SCC0    .rank_argmax_ready
    R4_S_MOV_B32         60, R_IMM(0)

.rank_argmax_ready:
    ; ------------------------------------------------------------------------
    ; 5. WG 0 Wave 0 TP4 Lamport argmax across tp_size ranks (bounded poll!)
    ; ------------------------------------------------------------------------
    ; If tp_size == 1, skip peer inbox traffic entirely
    R4_S_CMP_EQ_U32      26, R_IMM(1)
    R4_S_CBRANCH_SCC1    .global_winner_ready

    ; Step offsets into 3-slot Lamport inbox:
    ;   s62 = cur_inbox_base + step * step_inbox_stride
    ;   s63 = clr_inbox_base + step * step_inbox_stride
    R4_S_MUL_I32         64, 49, 41
    R4_S_ADD_CO_U32      62, 44, 64
    R4_S_ADD_CO_U32      63, 45, 64

    ; Lane 0 pushes (rank_val, rank_idx, step+1, 0) to all tp_size peer inboxes
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO

    R4_S_LSHL_B32        65, 25, R_IMM(4)           ; my_rank * 16 B
    R4_S_ADD_CO_U32      65, 62, 65                 ; cur_inbox_step + my_rank * 16
    R4_V_MOV_B32_E32     20, 65
    R4_V_MOV_B32_E32     24, 60                     ; rank_val (sanitized != -0.0f)
    R4_V_MOV_B32_E32     25, 61                     ; rank_global_idx
    R4_S_ADD_CO_U32      66, 49, R_IMM(1)
    R4_V_MOV_B32_E32     26, 66                     ; step + 1
    R4_V_MOV_B32_E32     27, R_IMM(0)

    ; Push to peer r = 0 .. tp_size-1 by loading peer ptr from kernarg + 0x40 + r*8
    R4_S_MOV_B32         64, R_IMM(0)
.push_peer:
    R4_S_CMP_LT_U32      64, 26
    R4_S_CBRANCH_SCC0    .push_done
    R4_S_LSHL_B32        67, 64, R_IMM(3)
    R4_S_ADD_CO_U32      67, 67, R_IMM(64)
    R4_S_ADD_CO_U32      68, 0, 67
    R4_S_ADD_CO_CI_U32   69, 1, R_IMM(0)
    R4_S_LOAD_B64        70, 68, 0                  ; s[70:71] = inbox_p[r]
    R4_S_WAIT_KMCNT      0
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 70, 0
    R4_S_ADD_CO_U32      64, 64, R_IMM(1)
    R4_S_BRANCH          .push_peer
.push_done:

    ; Clear previous call's slot in own inbox: clr_inbox_step + r*16 for r=0..tp_size-1
    R4_V_MOV_B32_E32     24, 38
    R4_V_MOV_B32_E32     25, 38
    R4_V_MOV_B32_E32     26, 38
    R4_V_MOV_B32_E32     27, 38
    R4_S_MOV_B32         64, R_IMM(0)
.clr_peer:
    R4_S_CMP_LT_U32      64, 26
    R4_S_CBRANCH_SCC0    .clr_done
    R4_S_LSHL_B32        67, 64, R_IMM(4)
    R4_S_ADD_CO_U32      67, 63, 67
    R4_V_MOV_B32_E32     20, 67
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 32, 0
    R4_S_ADD_CO_U32      64, 64, R_IMM(1)
    R4_S_BRANCH          .clr_peer
.clr_done:
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55

    ; Poll own inbox for all tp_size peers with bounded poll_limit!
    R4_V_MOV_B32_LIT     10, 0xFF800000
    R4_V_MOV_B32_LIT     11, 0xFFFFFFFF
    R4_S_MOV_B32         64, R_IMM(0)
.poll_peer:
    R4_S_CMP_LT_U32      64, 26
    R4_S_CBRANCH_SCC0    .peers_done
    R4_S_LSHL_B32        67, 64, R_IMM(4)
    R4_S_ADD_CO_U32      67, 62, 67
    R4_V_MOV_B32_E32     20, 67
    R4_S_MOV_B32         68, 30                     ; s68 = poll_limit
.spin_peer:
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC1    .timed_out_peer
    R4_S_SUB_CO_U32      68, 68, R_IMM(1)
    G1250_GLOBAL_LOAD_B128_SYS 24, 20, 32, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 69, 24
    R4_V_READFIRSTLANE_B32 70, 26
    R4_S_CMP_EQ_U32      69, 38
    R4_S_CBRANCH_SCC1    .spin_peer
    R4_S_CMP_EQ_U32      70, 38
    R4_S_CBRANCH_SCC1    .spin_peer
    ARGMAX_UPDATE        10, 11, 24, 25, 58, 59
    R4_S_ADD_CO_U32      64, 64, R_IMM(1)
    R4_S_BRANCH          .poll_peer
.peers_done:
    R4_V_READFIRSTLANE_B32 61, 11                   ; s61 = global winner_tok

.global_winner_ready:
    ; Validate winner_tok < V_total (protects next step markov_w1 load from NaN argmax 0xFFFFFFFF)
    R4_S_CMP_LT_U32      61, 74
    R4_S_CBRANCH_SCC0    .wg0_invalid_winner

    ; s61 = winner_tok. Store draft_tokens[step] = s61 (lane 0 of WG 0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_LSHL_B32        64, 49, R_IMM(2)           ; step * 4 B
    R4_V_MOV_B32_E32     20, 64
    R4_V_MOV_B32_E32     21, 61
    R4_GLOBAL_STORE_B32  20, 21, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_MOV_B32         72, R_IMM(0)               ; status = OK
    R4_S_BRANCH          .wg0_maybe_bcast

.wg0_invalid_winner:
    R4_S_MOV_B32         61, R_NEG(1)               ; 0xFFFFFFFF signals invalid winner to non-WG0
    R4_S_MOV_B32         72, R_IMM(4)               ; status = invalid/NaN token

.wg0_maybe_bcast:
    ; If n_wgs > 1, WG 0 broadcasts winner_tok (or 0xFFFFFFFF on invalid) to wg_sync[cur][step][n_wgs]
    R4_S_CMP_EQ_U32      27, R_IMM(1)
    R4_S_CBRANCH_SCC1    .w0_publish_status
    R4_S_MUL_I32         62, 49, 40
    R4_S_ADD_CO_U32      63, 43, 62
    R4_S_ADD_CO_U32      62, 42, 62
    R4_S_LSHL_B32        64, 27, R_IMM(4)           ; n_wgs * 16
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_S_ADD_CO_U32      65, 62, 64
    R4_V_MOV_B32_E32     20, 65
    R4_V_MOV_B32_E32     24, 61                     ; winner_tok (or 0xFFFFFFFF)
    R4_S_ADD_CO_U32      66, 49, R_IMM(1)
    R4_V_MOV_B32_E32     25, 66                     ; step + 1
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 34, 0
    R4_S_ADD_CO_U32      65, 63, 64
    R4_V_MOV_B32_E32     20, 65
    R4_V_MOV_B32_E32     24, 38
    R4_V_MOV_B32_E32     25, 38
    R4_V_MOV_B32_E32     26, 38
    R4_V_MOV_B32_E32     27, 38
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 34, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_BRANCH          .w0_publish_status

.non_wg0_wait_bcast:
    ; Non-WG0 Wave 0 polls wg_sync[cur][step][n_wgs] with bounded poll_limit
    R4_S_LSHL_B32        64, 27, R_IMM(4)
    R4_S_ADD_CO_U32      65, 62, 64
    R4_V_MOV_B32_E32     20, 65
    R4_S_MOV_B32         67, 30                     ; poll_limit
.spin_bcast:
    R4_S_CMP_EQ_U32      67, R_IMM(0)
    R4_S_CBRANCH_SCC1    .timed_out_bcast
    R4_S_SUB_CO_U32      67, 67, R_IMM(1)
    G1250_GLOBAL_LOAD_B128_SYS 24, 20, 34, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 61, 24                   ; winner_tok
    R4_V_READFIRSTLANE_B32 68, 25                   ; step + 1
    R4_S_CMP_EQ_U32      68, 38
    R4_S_CBRANCH_SCC1    .spin_bcast
    R4_S_CMP_LT_U32      61, 74
    R4_S_CBRANCH_SCC0    .timed_out_invalid

.w0_ok:
    R4_S_MOV_B32         72, R_IMM(0)
    R4_S_BRANCH          .w0_publish_status
.timed_out_wg:
    R4_S_MOV_B32         72, R_IMM(1)
    R4_S_BRANCH          .w0_publish_status
.timed_out_peer:
    R4_S_MOV_B32         72, R_IMM(2)
    R4_S_BRANCH          .w0_publish_status
.timed_out_bcast:
    R4_S_MOV_B32         72, R_IMM(3)
    R4_S_BRANCH          .w0_publish_status
.timed_out_invalid:
    R4_S_MOV_B32         72, R_IMM(4)
.w0_publish_status:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     24, 72
    R4_V_MOV_B32_E32     25, 61
    R4_DS_STORE_B32      20, 24, 1536
    R4_DS_STORE_B32      20, 25, 1540
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 55

.sync_status_barrier:
    ; All 4 waves of every WG meet here unconditionally and branch uniformly!
    R4_S_BARRIER
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_DS_LOAD_B32       24, 20, 1536
    R4_DS_LOAD_B32       25, 20, 1540
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 72, 24
    R4_V_READFIRSTLANE_B32 61, 25
    R4_S_CMP_EQ_U32      72, R_IMM(0)
    R4_S_CBRANCH_SCC0    .write_timeout
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .next_step

.do_confidence:
    ; ------------------------------------------------------------------------
    ; 6. WG 0 computes confidence_prob[step] = sigmoid(dot([head_hidden[step], m_emb], conf_w) + conf_b)
    ;    head_hidden[step] is BF16[H], m_emb is FP32[256] in LDS[0..1023], conf_w is BF16[H+256].
    ; ------------------------------------------------------------------------
    R4_S_MOV_B32         50, 14
    R4_S_MOV_B32         51, 15
    R4_S_LSHL_B32        54, 23, R_IMM(1)           ; H * 2 B
    DSPARK_ADD_MUL_U64      50, 49, 54, 52, 53         ; s[50:51] = head_hidden[step]

    R4_V_MOV_B32_E32     28, R_IMM(0)               ; v28 = partial dot sum
    R4_V_LSHLREV_B32_E32 29, R_IMM(1), 0            ; v29 = tid * 2 B (H loop, stride 256 B)
    R4_S_MOV_B32         56, R_IMM(0)               ; s56 = col_base (0..H step 128)
    R4_S_MOV_B32_LIT     57, 256
    R4_S_MOV_B32_LIT     58, 128
.conf_h_lp:
    R4_S_CMP_LT_U32      56, 23
    R4_S_CBRANCH_SCC0    .conf_m_part
    BF16_LOAD1           30, 29, 50, 0              ; head_hidden[step, col]
    BF16_LOAD1           31, 29, 16, 0              ; conf_w[col]
    R4_S_WAIT_LOADCNT    0
    BF16_WIDEN1          30
    BF16_WIDEN1          31
    R4_V_FMAC_F32_E32    28, R_VSRC(30), 31
    R4_V_ADD_NC_U32_E32  29, 57, 29
    R4_S_ADD_CO_U32      56, 56, 58
    R4_S_BRANCH          .conf_h_lp

.conf_m_part:
    ; Add dot(m_emb[0..255], conf_w[H .. H+255]) (2 elements per thread)
    R4_S_MOV_B32         50, 16
    R4_S_MOV_B32         51, 17
    DSPARK_ADD_U64_U32      50, 54                     ; s[50:51] = conf_w + H*2
    R4_DS_LOAD_B32       30, 2, 0                   ; m_emb[2*tid]
    R4_DS_LOAD_B32       31, 2, 4                   ; m_emb[2*tid+1]
    R4_GLOBAL_LOAD_B32   32, 1, 50, 0               ; 2 packed BF16 conf_w[H + 2*tid .. +1]
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32_LIT     59, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 33, R_IMM(16), 32
    R4_V_AND_B32_E32     34, 59, 32
    R4_V_FMAC_F32_E32    28, R_VSRC(30), 33
    R4_V_FMAC_F32_E32    28, R_VSRC(31), 34

    ; Reduce v28 across 128 threads in LDS[1024..1535]
    R4_DS_STORE_B32      1, 28, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    %assign st 64
    %rep 7
        R4_V_CMP_GT_U32_E32  R_IMM(st), 0
        R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
        R4_DS_LOAD_B32       30, 1, (1024 + st*4)
        R4_S_WAIT_DSCNT      0
        R4_V_ADD_F32_E32     28, R_VSRC(28), 30
        R4_DS_STORE_B32      1, 28, 1024
        R4_S_WAIT_DSCNT      0
        R4_S_MOV_B32         S_EXEC_LO, 55
        R4_S_BARRIER
        %assign st st / 2
    %endrep

    ; Lane 0 computes sigmoid(sum + conf_b[0]) = 1 / (1 + exp2(-x * log2(e))) -> conf_probs[step]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_GLOBAL_LOAD_B32   30, 20, 18, 0              ; conf_b[0]
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     28, R_VSRC(28), 30         ; logit
    R4_V_MUL_F32_LIT     28, 0xBFB8AA3B, 28         ; -logit * log2(e)
    R4_V_EXP_F32_E32     28, R_VSRC(28)             ; exp(-logit)
    R4_V_ADD_F32_E32     28, R_F1, 28               ; 1 + exp(-logit)
    R4_V_RCP_F32_E32     28, R_VSRC(28)             ; sigmoid(logit)
    R4_S_LSHL_B32        64, 49, R_IMM(2)
    R4_V_MOV_B32_E32     20, 64
    R4_GLOBAL_STORE_B32  20, 28, 6, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55

.next_step:
    R4_S_MOV_B32         24, 61                     ; prev = winner_tok
    R4_S_ADD_CO_U32      49, 49, R_IMM(1)           ; step += 1
    R4_S_BARRIER
    R4_S_BRANCH          .step_lp

; ----------------------------------------------------------------------------
; Uniform bounded-poll timeout exit: lane 0 writes {1, my_rank, step, stage}
;   stage 1 = inter-WG arrival timeout
;   stage 2 = inter-rank Lamport peer timeout
;   stage 3 = non-WG0 broadcast timeout
;   stage 4 = invalid/out-of-range token ID (e.g. NaN logits)
; ----------------------------------------------------------------------------
.write_timeout:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 55, S_VCC_LO
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     24, R_IMM(1)               ; flag = 1
    R4_V_MOV_B32_E32     25, 25                     ; my_rank (from s25!)
    R4_V_MOV_B32_E32     26, 49                     ; step
    R4_V_MOV_B32_E32     27, 72                     ; stage
    G1250_GLOBAL_STORE_B128_SYS 20, 24, 36, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 55
    R4_S_ENDPGM
%endif
