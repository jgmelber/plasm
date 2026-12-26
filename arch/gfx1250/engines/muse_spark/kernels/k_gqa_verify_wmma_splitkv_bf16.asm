; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_verify_wmma_splitkv_bf16.asm
; Pass 1 of 2-Pass 96-192 WG Exact 2-Term BF16 WMMA Split-KV GQA
; Target: gfx1250, Wave32
;
; Architecture:
; - Uses the exact 2-Term v_wmma_f32_16x16x32_bf16 8Q-per-WG FlashAttention
; core from k_gqa_verify_fused_1k_bf16.asm (32-token aligned tiling,
; double-buffered 2-slot per-wave LDS V-transpose, fast 9-op RTN 2-term
; BF16 packing, interleaved V_EXP + O-rescale, software-pipelined K/V loads).
; - Splits [t_start .. t_end) across `n_splits` workgroups per (tok, kv_h)
; (e.g. n_splits=6 -> 96 WGs = 1x CUs, n_splits=12 -> 192 WGs = 2x CUs!),
; and within each WG across WAVES Wave32s (default WAVES=8 -> block_x=256,
; lds_bytes=18432; optional -DWAVES=4 -> block_x=128, lds_bytes=9216).
; - Merges internal WG waves in LDS and writes partial (o[0..63], m_log2, l)
; into ws.sk_partials at (q_idx * n_splits + split_id) * 320 bytes.
; Note: m_log2 is in base-2 (log2) units for direct V_EXP_F32 in Pass 2!
;
; 64B Kernarg ABI (100% identical to k_gqa_verify_splitkv_bf16_b8.asm):
; +0x00: u64 partials (ws.sk_partials, stride 320B per (q_idx, split_id))
; +0x08: u64 qkv_in (ws.q_rot, f32[B, q_heads_pg, 64])
; +0x10: u64 k_cache (bf16[max_seq, kv_heads_pg, 64])
; +0x18: u64 v_cache (bf16[max_seq, kv_heads_pg, 64])
; +0x20: u32 base_pos (IB-patchable!)
; +0x24: u32 B
; +0x28: u32 is_full_attn (0 = SWA window=2048, 1 = Full)
; +0x2C: u32 q_heads_pg (16)
; +0x30: u32 kv_heads_pg (2)
; +0x34: u32 n_splits (4, 6, 8, 12, ...)
; +0x38: u64 _reserved (0)
;
; Launch:
; WAVES=8 (default): block_x=256, grid_x=(B * kv_heads_pg * n_splits) * 256, lds=18432
; WAVES=4 (-DWAVES=4): block_x=128, grid_x=(B * kv_heads_pg * n_splits) * 128, lds=9216
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef WAVES
%define WAVES 8
%endif

%if WAVES == 4
  %define WAVE_SHIFT 2
  %define WAVE_ROUND 3
  %define LDS_BYTES  9216
%elif WAVES == 8
  %define WAVE_SHIFT 3
  %define WAVE_ROUND 7
  %define LDS_BYTES  18432
%else
  %error "WAVES must be 4 or 8"
%endif

%define SLOT_STRIDE     272
%define HEAD_LDS_STRIDE (WAVES * SLOT_STRIDE)
%define V_ROW_STRIDE    36
%define V_SLOT_BYTES    (32 * V_ROW_STRIDE)     ; 1152 bytes/slot
%define V_WAVE_STRIDE   (2 * V_SLOT_BYTES)      ; 2304 bytes/wave (2 slots)
%define PARTIAL_STRIDE  320

; Verified via llvm-mc --mcpu=gfx1250: v_readlane_b32 sdst, vsrc, lane_imm
%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; Fast 9-op RTN 2-Term BF16 Pack (<= 1 BF16 ULP exact parity!):
; Expects: vcc = (lane_row >= 8), s26 = 0x00007FFF, s27 = 0xFFFF0000, s28 = 0x07060302
; Clobbers: v13, v14, v15
%macro PACK_2TERM_BF16_PAIR 3 ; vdst, v_even, v_odd
    R4_V_ADD_NC_U32_E32  14, 26, (%2)
    R4_V_AND_B32_E32     14, 27, 14
    R4_V_SUB_F32_E32     13, R_VSRC((%2)), 14
    R4_V_ADD_NC_U32_E32  13, 26, 13
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 13
    R4_V_ADD_NC_U32_E32  15, 26, (%3)
    R4_V_AND_B32_E32     15, 27, 15
    R4_V_SUB_F32_E32     13, R_VSRC((%3)), 15
    R4_V_ADD_NC_U32_E32  13, 26, 13
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 13
    R4_V_PERM_B32        (%1), R_VSRC(15), R_VSRC(14), 28
%endmacro

%macro PV_LOAD_SLOT 1 ; slot_off (0 or V_SLOT_BYTES)
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (80 + _k), 6, ((%1) + _k * V_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (96 + _k), 6, ((%1) + (8 + _k) * V_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
%endmacro

%macro PV_PERM_WMMA 1 ; o_vbase (32, 40, 48, or 56)
    R4_V_PERM_B32        80, R_VSRC(81), R_VSRC(80), R_VSRC(7)
    R4_V_PERM_B32        81, R_VSRC(83), R_VSRC(82), R_VSRC(7)
    R4_V_PERM_B32        82, R_VSRC(85), R_VSRC(84), R_VSRC(7)
    R4_V_PERM_B32        83, R_VSRC(87), R_VSRC(86), R_VSRC(7)
    R4_V_PERM_B32        84, R_VSRC(97),  R_VSRC(96),  R_VSRC(7)
    R4_V_PERM_B32        85, R_VSRC(99),  R_VSRC(98),  R_VSRC(7)
    R4_V_PERM_B32        86, R_VSRC(101), R_VSRC(100), R_VSRC(7)
    R4_V_PERM_B32        87, R_VSRC(103), R_VSRC(102), R_VSRC(7)
    G1250_V_WMMA_F32_16X16X32_BF16 (%1), 64, 80, (%1)
%endmacro

; 104 VGPRs, 64 SGPRs, LDS_BYTES
GFX1250_KERNEL_DESC 256, 64, LDS_BYTES, 104, 0, 0x80
times (256 - 64) db 0

    ; s2 = tgid (0 .. B*kv_heads_pg*n_splits - 1), s3 = wave_id (0..WAVES-1), v0 = lane_id (0..31)
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    ; Load all 64B of kernargs:
    ; s[4:5]=partials, s[6:7]=qkv_in, s[8:9]=k_cache, s[10:11]=v_cache
    ; s12=base_pos, s13=B, s14=is_full_attn, s15=q_heads_pg, s16=kv_heads_pg, s17=n_splits
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> (group_id = s22, split_id = s41) via exact loop (group_id < 32)
    R4_S_MOV_B32         22, R_IMM(0)
    R4_S_MOV_B32         41, 2
.div_sp_lp:
    R4_S_CMP_LT_U32      41, 17
    R4_S_CBRANCH_SCC1    .div_sp_done
    R4_S_SUB_CO_U32      41, 41, 17
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_BRANCH          .div_sp_lp
.div_sp_done:

    ; Decompose group_id (s22) -> (tok = s20, kv_h = s21), head_idx0 = s22 = group_id * 8
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, 22
.div_kv_lp:
    R4_S_CMP_LT_U32      21, 16
    R4_S_CBRANCH_SCC1    .div_kv_done
    R4_S_SUB_CO_U32      21, 21, 16
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_kv_lp
.div_kv_done:
    R4_S_LSHL_B32        22, 22, R_IMM(3)           ; s22 = head_idx0 = group_id * 8

    ; Bounds check tok < B (all waves in WG take the same branch)
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    R4_S_MOV_B32_LIT     29, 0xFF800000             ; s29 = -inf

    ; Causal & SWA bounds: [t_start = s24, t_end = s23)
    R4_S_ADD_CO_U32      23, 12, 20
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)           ; s23 = t_end = base_pos + tok + 1
    R4_S_MOV_B32         24, R_IMM(0)               ; s24 = t_start = 0
    R4_S_CMP_EQ_U32      14, R_IMM(0)               ; is_full_attn == 0 (SWA)?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     30, 2048
    R4_S_CMP_LT_U32      30, 23
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      24, 23, 30                 ; s24 = t_end - 2048
.win_done:

    ; Level-1 Split across n_splits WGs (32-token aligned):
    ; total_chunks = (t_end - t_start + 31) >> 5
    ; wg_chunks = ceil(total_chunks / n_splits) = (total_chunks + n_splits - 1) / n_splits
    R4_S_SUB_CO_U32      30, 23, 24
    R4_S_ADD_CO_U32      30, 30, R_IMM(31)
    R4_S_LSHR_B32        30, 30, R_IMM(5)           ; s30 = total_chunks
    R4_S_ADD_CO_U32      31, 30, 17
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)           ; s31 = num = total_chunks + n_splits - 1

    ; O(1) exact integer division: s30 = num / n_splits
    R4_V_CVT_F32_U32_E32 14, 17
    R4_V_RCP_F32_E32     14, R_VSRC(14)
    R4_V_CVT_F32_U32_E32 15, 31
    R4_V_MUL_F32_E32     14, R_VSRC(15), 14
    R4_V_CVT_I32_F32_E32 14, R_VSRC(14)
    R4_V_READFIRSTLANE_B32 30, 14                   ; s30 = approx q
    R4_S_MUL_I32         32, 30, 17
    R4_S_CMP_LT_U32      31, 32                     ; num < q * n_splits?
    R4_S_CBRANCH_SCC0    .div_chk_lo
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)
.div_chk_lo:
    R4_S_ADD_CO_U32      32, 30, R_IMM(1)
    R4_S_MUL_I32         32, 32, 17
    R4_S_CMP_LT_U32      31, 32                     ; num < (q + 1) * n_splits?
    R4_S_CBRANCH_SCC1    .div_wg_ok
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
.div_wg_ok:

    R4_S_LSHL_B32        31, 30, R_IMM(5)           ; s31 = wg_size (multiple of 32)
    R4_S_MUL_I32         30, 41, 31                 ; split_id * wg_size
    R4_S_ADD_CO_U32      24, 24, 30                 ; s24 = wg_start

    ; Check if entire WG split is empty (wg_start >= t_end)
    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .wg_nonempty

    ; Empty WG fast path (ZERO barriers!): wave 0 writes (m=-inf, l=0) for all 8 Q heads
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC1    .empty_wg_w0
    R4_S_ENDPGM
.empty_wg_w0:
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lane_id < 8
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_V_ADD_NC_U32_E32  14, 22, 0                  ; v14 = q_idx = head_idx0 + lane_id
    R4_V_MUL_LO_U32      14, R_VSRC(14), 17         ; q_idx * n_splits
    R4_V_ADD_NC_U32_E32  14, 41, 14                 ; + split_id
    R4_S_MOV_B32_LIT     30, PARTIAL_STRIDE
    R4_V_MUL_LO_U32      14, R_VSRC(14), 30         ; byte offset into partials
    R4_V_MOV_B32_E32     15, 29                     ; -inf
    R4_V_MOV_B32_E32     16, R_IMM(0)               ; 0.0f
    R4_GLOBAL_STORE_B32  14, 15, 4, 256             ; m_s = -inf
    R4_GLOBAL_STORE_B32  14, 16, 4, 260             ; l_s = 0.0f
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.wg_nonempty:
    ; Clamp wg_end = min(wg_start + wg_size, t_end)
    R4_S_ADD_CO_U32      30, 24, 31
    R4_S_CMP_LT_U32      30, 23
    R4_S_CBRANCH_SCC0    .wg_end_ok
    R4_S_MOV_B32         23, 30
.wg_end_ok:

    R4_S_LSHL_B32        19, 16, R_IMM(7)           ; s19 = kv_stride = kv_heads_pg * 128
    R4_S_LSHL_B32        25, 16, R_IMM(12)          ; s25 = 32 * kv_stride
    R4_S_MOV_B32_LIT     26, 0x00007FFF
    R4_S_MOV_B32_LIT     27, 0xFFFF0000
    R4_S_MOV_B32_LIT     28, 0x07060302

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1 = (lane ^ 16) * 4

    ; Level-2 Split across WAVES Wave32s inside this WG (32-token aligned):
    ; n_wchunks = (wg_end - wg_start + 31) >> 5
    ; wchunks_per_wave = (n_wchunks + WAVES - 1) >> WAVE_SHIFT
    ; wave_size = wchunks_per_wave << 5
    R4_S_SUB_CO_U32      30, 23, 24
    R4_S_ADD_CO_U32      31, 30, R_IMM(31)
    R4_S_LSHR_B32        31, 31, R_IMM(5)
    R4_S_ADD_CO_U32      31, 31, R_IMM(WAVE_ROUND)
    R4_S_LSHR_B32        31, 31, R_IMM(WAVE_SHIFT)
    R4_S_LSHL_B32        31, 31, R_IMM(5)           ; s31 = wave_size (multiple of 32)
    R4_S_MUL_I32         30, 3, 31
    R4_S_ADD_CO_U32      24, 24, 30                 ; s24 = wave_start

    ; Initialize per-wave softmax & O accumulators.
    ; m starts at -1e30f instead of -inf so splits with no visible keys for a row
    ; keep m = -1e30, l = 0 instead of producing exp2(-inf - -inf) = NaN.
    R4_V_MOV_B32_LIT     8, 0xF149F2CA              ; m = -1e30f
    R4_V_MOV_B32_E32     9, R_IMM(0)                ; l = 0.0f
    %assign _r 32
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .wave_nonempty
    R4_S_BRANCH          .split_store_bar

.wave_nonempty:
    R4_S_ADD_CO_U32      30, 24, 31
    R4_S_CMP_LT_U32      30, 23
    R4_S_CBRANCH_SCC0    .end_clamped
    R4_S_MOV_B32         23, 30
.end_clamped:
    R4_S_SUB_CO_U32      23, 23, 24                 ; s23 = rem (>= 1)

    ; Load Q[head_idx0 + (lane_row & 7), 0..63]
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      6,  6, 30
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    R4_V_AND_B32_E32     14, R_IMM(7), 12
    R4_V_LSHLREV_B32_E32 14, R_IMM(8), 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(6), 13
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15

    R4_GLOBAL_LOAD_B128  64, 14, 6, 0
    R4_GLOBAL_LOAD_B128  68, 14, 6, 16
    R4_GLOBAL_LOAD_B128  72, 14, 6, 32
    R4_GLOBAL_LOAD_B128  76, 14, 6, 48
    R4_GLOBAL_LOAD_B128  80, 14, 6, 128
    R4_GLOBAL_LOAD_B128  84, 14, 6, 144
    R4_GLOBAL_LOAD_B128  88, 14, 6, 160
    R4_GLOBAL_LOAD_B128  92, 14, 6, 176

    ; Advance k_cache and v_cache to wave_start
    R4_S_MUL_I32         30, 24, 16
    R4_S_ADD_CO_U32      30, 30, 21
    R4_S_LSHL_B32        30, 30, R_IMM(7)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Precompute K/V byte offsets
    R4_V_AND_B32_E32     2, R_IMM(7), 12
    R4_V_AND_B32_E32     3, R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3
    R4_V_MUL_LO_U32      2, R_VSRC(2), 19
    R4_V_LSHLREV_B32_E32 15, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 15
    R4_S_LSHL_B32        30, 19, R_IMM(3)
    R4_V_ADD_NC_U32_E32  3, 30, 2
    R4_V_MUL_LO_U32      4, R_VSRC(0), 19

    ; Precompute 2-slot per-wave LDS transpose addresses (2304 B/wave)
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    R4_S_MUL_I32         30, 3, 30
    R4_S_MOV_B32_LIT     31, V_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(0), 31
    R4_V_ADD_NC_U32_E32  5, 30, 5

    R4_S_MOV_B32_LIT     31, (16 * V_ROW_STRIDE)
    R4_V_MUL_LO_U32      6, R_VSRC(13), 31
    R4_V_ADD_NC_U32_E32  6, 30, 6
    R4_V_AND_B32_E32     15, R_IMM(14), 12
    R4_V_LSHLREV_B32_E32 15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 15

    R4_V_AND_B32_E32     15, R_IMM(1), 12
    R4_V_CMP_NE_U32_E32  R_IMM(0), 15
    R4_V_MOV_B32_LIT     7,  0x05040100
    R4_V_MOV_B32_E32     15, 28
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7), 15

    R4_S_MOV_B32_LIT     40, 0x3E38AA3B             ; (1/sqrt(64)) * log2(e)
    R4_S_WAIT_LOADCNT    0

    %assign _qi 64
    %rep 32
    R4_V_MUL_F32_E32     _qi, 40, _qi
    %assign _qi _qi + 1
    %endrep

    R4_V_CMP_LT_U32_E32  R_IMM(7), 12
    %assign _p 0
    %rep 8
    PACK_2TERM_BF16_PAIR (16 + _p), (64 + 2*_p), (64 + 2*_p + 1)
    PACK_2TERM_BF16_PAIR (24 + _p), (80 + 2*_p), (80 + 2*_p + 1)
    %assign _p _p + 1
    %endrep

    ; ========================================================================
    ; Main Software-Pipelined 32-Token WMMA FlashAttention Loop
    ; ========================================================================
    R4_S_CMP_LT_U32      23, R_IMM(32)
    R4_S_CBRANCH_SCC0    .pro_k0

    ; Partial first/only tile (1 <= rem < 32): clamp K0, K1, V offsets
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_S_SUB_CO_U32      31, 23, R_IMM(1)
    R4_V_MOV_B32_E32     15, 31

    R4_V_AND_B32_E32     2, R_IMM(7), 12
    R4_V_AND_B32_E32     3, R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3
    R4_V_ADD_NC_U32_E32  3, R_IMM(8), 2

    R4_V_CMP_LT_U32_E32  31, 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 15
    R4_V_MUL_LO_U32      2, R_VSRC(2), 19
    R4_V_LSHLREV_B32_E32 14, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 14

    R4_V_CMP_LT_U32_E32  31, 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 15
    R4_V_MUL_LO_U32      3, R_VSRC(3), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 14

    R4_V_CMP_LT_U32_E32  31, 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(0), 15
    R4_V_MUL_LO_U32      4, R_VSRC(4), 19

.pro_k0:
    R4_GLOBAL_LOAD_B128  72, 2, 8, 0
    R4_GLOBAL_LOAD_B128  76, 2, 8, 16
    R4_GLOBAL_LOAD_B128  88, 2, 8, 64
    R4_GLOBAL_LOAD_B128  92, 2, 8, 80

.tile_lp:
    R4_GLOBAL_LOAD_B128  96,  3, 8, 0
    R4_GLOBAL_LOAD_B128  100, 3, 8, 16
    R4_GLOBAL_LOAD_B128  80,  3, 8, 64
    R4_GLOBAL_LOAD_B128  84,  3, 8, 80
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    %assign _r 64
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_WAIT_LOADCNT    4
    G1250_V_WMMA_F32_16X16X32_BF16 64, 72, 16, 64
    G1250_V_WMMA_F32_16X16X32_BF16 64, 88, 24, 64

    R4_GLOBAL_LOAD_B128  88, 4, 10, 0
    R4_GLOBAL_LOAD_B128  92, 4, 10, 16

    %assign _r 72
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    %assign _s 64
    %rep 8
    R4_V_ADD_F32_DPP     _s, _s, _s, 0x0168
    %assign _s _s + 1
    %endrep

    R4_S_WAIT_LOADCNT    2
    G1250_V_WMMA_F32_16X16X32_BF16 72, 96, 16, 72
    G1250_V_WMMA_F32_16X16X32_BF16 72, 80, 24, 72

    R4_GLOBAL_LOAD_B128  80, 4, 10, 32
    R4_GLOBAL_LOAD_B128  84, 4, 10, 48

    %assign _s 72
    %rep 8
    R4_V_ADD_F32_DPP     _s, _s, _s, 0x0168
    %assign _s _s + 1
    %endrep

    R4_S_CMP_LT_U32      23, R_IMM(32)
    R4_S_CBRANCH_SCC0    .no_mask

    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 13
    R4_V_MOV_B32_E32     15, 29
    %assign _j 0
    %rep 16
    R4_V_CMP_LE_U32_E32  23, 14
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
.no_mask:

    ; Online Softmax across all 32 keys
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11

    R4_V_SUB_F32_E32     10, R_VSRC(8), 11
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_MOV_B32_E32     8,  R_VSRC(11)

    %assign _j 0
    %rep 16
    R4_V_SUB_F32_E32     (64 + _j), R_VSRC(64 + _j), 11
    %assign _j _j + 1
    %endrep

    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q
    %assign _q _q + 1
    %endrep

    %assign _q 0
    %rep 8
    R4_V_EXP_F32_E32     (64 + 2*_q),     R_VSRC(64 + 2*_q)
    R4_V_MUL_F32_E32     (32 + _q), (32 + _q), (32 + _q)
    R4_V_MUL_F32_E32     (40 + _q), (32 + _q), (40 + _q)
    R4_V_EXP_F32_E32     (64 + 2*_q + 1), R_VSRC(64 + 2*_q + 1)
    R4_V_MUL_F32_E32     (48 + _q), (32 + _q), (48 + _q)
    R4_V_MUL_F32_E32     (56 + _q), (32 + _q), (56 + _q)
    %assign _q _q + 1
    %endrep

    R4_V_ADD_F32_E32     14, R_VSRC(64), 65
    R4_V_ADD_F32_E32     15, R_VSRC(66), 67
    R4_V_ADD_F32_E32     11, R_VSRC(68), 69
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     15, R_VSRC(70), 71
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_ADD_F32_E32     14, R_VSRC(14), 11

    R4_V_ADD_F32_E32     15, R_VSRC(72), 73
    R4_V_ADD_F32_E32     11, R_VSRC(74), 75
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(76), 77
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(78), 79
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(14), 15

    R4_DS_BPERMUTE_B32   15, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         9,  R_VSRC(9), R_VSRC(10), R_VSRC(11)

    ; Fast 9-op RTN 2-Term BF16 Pack P[0..15] -> P_packed[0..7] (v[64:71])
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12
    %assign _p 0
    %rep 8
    PACK_2TERM_BF16_PAIR (64 + _p), (64 + 2*_p), (64 + 2*_p + 1)
    %assign _p _p + 1
    %endrep

    ; Double-Buffered 2-Slot LDS V-Transpose + Pipelined PV_TILE 0..3 + Next-Iter K0 Prefetch
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5, 88, 0
    R4_DS_STORE_B128     5, 92, 16
    R4_DS_STORE_B128     5, 80, (V_SLOT_BYTES + 0)
    R4_DS_STORE_B128     5, 84, (V_SLOT_BYTES + 16)

    R4_GLOBAL_LOAD_B128  72, 4, 10, 64
    R4_GLOBAL_LOAD_B128  76, 4, 10, 80
    R4_GLOBAL_LOAD_B128  88, 4, 10, 96
    R4_GLOBAL_LOAD_B128  92, 4, 10, 112
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_WAIT_DSCNT      0
    PV_LOAD_SLOT         0
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    2
    R4_DS_STORE_B128     5, 72, 0
    R4_DS_STORE_B128     5, 76, 16
    PV_PERM_WMMA         32

    PV_LOAD_SLOT         V_SLOT_BYTES
    R4_S_WAIT_DSCNT      0
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5, 88, (V_SLOT_BYTES + 0)
    R4_DS_STORE_B128     5, 92, (V_SLOT_BYTES + 16)
    PV_PERM_WMMA         40

    PV_LOAD_SLOT         0
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         48

    R4_S_CMP_LT_U32      R_IMM(32), 23
    R4_S_CBRANCH_SCC0    .last_od3

    R4_S_SUB_CO_U32      23, 23, R_IMM(32)
    R4_S_CMP_LT_U32      23, R_IMM(32)
    R4_S_CBRANCH_SCC0    .next_k0_pref

    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_S_SUB_CO_U32      31, 23, R_IMM(1)
    R4_V_MOV_B32_E32     15, 31

    R4_V_AND_B32_E32     2, R_IMM(7), 12
    R4_V_AND_B32_E32     3, R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3
    R4_V_ADD_NC_U32_E32  3, R_IMM(8), 2

    R4_V_CMP_LT_U32_E32  31, 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 15
    R4_V_MUL_LO_U32      2, R_VSRC(2), 19
    R4_V_LSHLREV_B32_E32 14, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 14

    R4_V_CMP_LT_U32_E32  31, 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 15
    R4_V_MUL_LO_U32      3, R_VSRC(3), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 14

    R4_V_CMP_LT_U32_E32  31, 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(0), 15
    R4_V_MUL_LO_U32      4, R_VSRC(4), 19

.next_k0_pref:
    R4_GLOBAL_LOAD_B128  72, 2, 8, 0
    R4_GLOBAL_LOAD_B128  76, 2, 8, 16
    R4_GLOBAL_LOAD_B128  88, 2, 8, 64
    R4_GLOBAL_LOAD_B128  92, 2, 8, 80
    PV_LOAD_SLOT         V_SLOT_BYTES
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         56
    R4_S_BRANCH          .tile_lp

.last_od3:
    PV_LOAD_SLOT         V_SLOT_BYTES
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         56

.loop_done:
    %assign _r 32
    %rep 16
    R4_DS_BPERMUTE_B32   (64 + (_r - 32)), 1, _r
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _r 32
    %rep 16
    R4_V_ADD_F32_E32     _r, R_VSRC(_r), (64 + (_r - 32))
    %assign _r _r + 1
    %endrep

    %assign _r 48
    %rep 16
    R4_DS_BPERMUTE_B32   (64 + (_r - 48)), 1, _r
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _r 48
    %rep 16
    R4_V_ADD_F32_E32     _r, R_VSRC(_r), (64 + (_r - 48))
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; Intra-WG LDS Merge across WAVES -> Write Partials to ws.sk_partials
    ; ========================================================================
.split_store_bar:
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     30, SLOT_STRIDE
    R4_S_MUL_I32         31, 3, 30
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  14, 31, 14

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_o_st

    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    %assign _q 0
    %rep 8
    R4_DS_STORE_B32      14, (32 + _q), 0
    R4_DS_STORE_B32      14, (40 + _q), 64
    R4_DS_STORE_B32      14, (48 + _q), 128
    R4_DS_STORE_B32      14, (56 + _q), 192
    %if _q < 7
    R4_V_ADD_NC_U32_E32  14, 32, 14
    %endif
    %assign _q _q + 1
    %endrep
.skip_o_st:
    R4_S_MOV_B32         S_EXEC_LO, 36

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_ml_st
    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    R4_V_MUL_LO_U32      15, R_VSRC(0), 32
    R4_V_ADD_NC_U32_E32  15, 31, 15
    R4_DS_STORE_B32      15, 8, 256
    R4_DS_STORE_B32      15, 9, 260
.skip_ml_st:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; v1 = lane_id * 8 (byte offset for (o0, o1) across 64 dims)
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0
    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    R4_S_MOV_B32_LIT     33, SLOT_STRIDE
    R4_S_MOV_B32_LIT     44, PARTIAL_STRIDE

%if WAVES == 4
    ; Each of the 4 waves merges 2 Q heads: q_local = wave_id, then wave_id + 4
    R4_S_MOV_B32         43, 3                      ; s43 = q_local (starts at wave_id)
.head_lp:
%else
    ; Each of the 8 waves merges 1 Q head: q_local = wave_id
    R4_S_MOV_B32         43, 3                      ; s43 = q_local = wave_id
%endif

    R4_V_MOV_B32_E32     4, R_IMM(0)                ; o0_acc = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; o1_acc = 0.0f
    R4_V_MOV_B32_E32     6, 29                      ; m_acc = -inf (base-2)
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; l_acc = 0.0f

    R4_S_MUL_I32         30, 43, 32                 ; q_local * HEAD_LDS_STRIDE
    R4_V_MOV_B32_E32     16, 30
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_S_MOV_B32         37, R_IMM(0)

.merge_lp:
    R4_DS_LOAD_B64       18, 16, 256                ; v18 = m_w (base-2), v19 = l_w
    R4_DS_LOAD_B64       10, 17, 0                  ; v10 = o0_w, v11 = o1_w
    R4_V_ADD_NC_U32_E32  16, 33, 16
    R4_V_ADD_NC_U32_E32  17, 33, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 35, 19
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge_next

    R4_V_READFIRSTLANE_B32 34, 18
    R4_V_MAX_NUM_F32_E32 13, 34, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)             ; alpha = 2^(m_acc - m_new)
    R4_V_SUB_F32_E32     15, 34, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)             ; beta = 2^(m_w - m_new)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 35, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)

.merge_next:
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(WAVES)
    R4_S_CBRANCH_SCC1    .merge_lp

    ; Store partial record to partials[((head_idx0 + q_local) * n_splits + split_id) * 320]
    R4_S_ADD_CO_U32      30, 22, 43                 ; q_idx = head_idx0 + q_local
    R4_S_MUL_I32         30, 30, 17                 ; q_idx * n_splits
    R4_S_ADD_CO_U32      30, 30, 41                 ; + split_id
    R4_S_MUL_I32         30, 30, 44                 ; * 320
    R4_S_ADD_CO_U32      20, 4,  30                 ; s[20:21] = &partials[rec]
    R4_S_ADD_CO_CI_U32   21, 5,  R_IMM(0)

    R4_GLOBAL_STORE_B32  1, 4, 20, 0                ; o[2*lane]
    R4_GLOBAL_STORE_B32  1, 5, 20, 4                ; o[2*lane + 1]

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_ml
    R4_GLOBAL_STORE_B32  1, 6, 20, 256              ; m_s (base-2)
    R4_GLOBAL_STORE_B32  1, 7, 20, 260              ; l_s
.skip_st_ml:
    R4_S_MOV_B32         S_EXEC_LO, 36

%if WAVES == 4
    R4_S_ADD_CO_U32      43, 43, R_IMM(4)
    R4_S_CMP_LT_U32      43, R_IMM(8)
    R4_S_CBRANCH_SCC1    .head_lp
%endif

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
