; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/kernels/k_gqa_paged_wmma_bf16.asm
; 1-Pass Fused 8Q-per-WG Exact 2-Term BF16 WMMA Paged FlashAttention GQA
; Target: gfx1250, Wave32
;
; Implements RFC-002 §2.4B (Paged KV Cache, page_size = 16, ragged batching):
; - Reads K/V from paged pools (FullKvPool or SwaKvPool) via per-request
; block_table[req_slot * max_pages_req + ((t >> 4) & page_idx_mask)]
; - Supports ragged multi-request batches via tok_meta_ptr[tok] = (seq_pos, req_slot)
; - Supports both Full Attention (is_full_attn=1) and SWA window=2048 (is_full_attn=0)
; with exact 16-aligned page lookup + unaligned SWA lower-bound masking!
; - Preserves 100% of k_gqa_verify_fused_1k_bf16's exact 2-term BF16 WMMA,
; double-buffered 2-slot LDS V-transpose, interleaved V_EXP+O-rescale,
; and parallel 2-stage LDS merge (SPLITS=8 default, -DSPLITS=16 variant).
;
; Kernarg (96B, 16B aligned):
; +0x00: u64 out_bf16 (bf16[M, q_heads_pg, 64])
; +0x08: u64 q_rot (f32[M, q_heads_pg, 64])
; +0x10: u64 k_pool (bf16[N_pages, 16, kv_heads_pg, 64])
; +0x18: u64 v_pool (bf16[N_pages, 16, kv_heads_pg, 64])
; +0x20: u64 attn_gate (f32[M, q_heads_pg, 64])
; +0x28: u32 max_pages_req (block_table row stride in u32 entries)
; +0x2C: u32 M (total ragged tokens in batch)
; +0x30: u32 is_full_attn (0 = SWA window=2048, 1 = Full)
; +0x34: u32 q_heads_pg (16 TP8, 32 TP4)
; +0x38: u32 kv_heads_pg (2 TP8, 4 TP4)
; +0x3C: u32 page_idx_mask (0xFFFFFFFF linear; 0x7F for 128-page SWA ring)
; +0x40: u64 out_f32 (optional, 0 = BF16 only)
; +0x48: u64 tok_meta_ptr (u64[M]: lo32 = seq_pos, hi32 = req_slot)
; +0x50: u64 block_table_ptr (u32[MAX_REQS, max_pages_req])
; +0x58: u64 _pad
;
; Launch:
; SPLITS=8: block_x = 256, grid_x = (M * kv_heads_pg) * 256, lds_bytes = 18432
; SPLITS=16: block_x = 512, grid_x = (M * kv_heads_pg) * 512, lds_bytes = 36864
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef SPLITS
%define SPLITS 8
%endif

%if SPLITS == 8
  %define SPLIT_SHIFT 3
  %define SPLIT_ROUND 7
  %define LDS_BYTES   18432
%elif SPLITS == 16
  %define SPLIT_SHIFT 4
  %define SPLIT_ROUND 15
  %define LDS_BYTES   36864
%else
  %error "SPLITS must be 8 or 16"
%endif

%define SLOT_STRIDE     272
%define HEAD_LDS_STRIDE (SPLITS * SLOT_STRIDE)
%define V_ROW_STRIDE    36
%define V_SLOT_BYTES    (32 * V_ROW_STRIDE)     ; 1152 bytes/slot
%define V_WAVE_STRIDE   (2 * V_SLOT_BYTES)      ; 2304 bytes/wave (2 slots)

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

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
    %if %1 != 56
        times 4 dd 0x7e000000    ; v_nop. Protect v80 before the next V tile.
    %endif
%endmacro

; Lookup (p0_byte_off = s44, p1_byte_off = s45) and compute paged K0(v2), K1(v3), V(v4)
; offsets for 16-aligned tile starting at t_cur (s24), clamped to t_wave_end (s49).
; Uses scratch: s30, s31, s50, s52..s55, v13, v14, v15.
%macro LOOKUP_PAGED_TILE 1 ; label_suffix
    ; lp0 = (t_cur >> 4) & page_idx_mask
    R4_S_LSHR_B32        30, 24, R_IMM(4)
    R4_S_AND_B32         31, 30, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      52, 42, 31
    R4_S_ADD_CO_CI_U32   53, 43, R_IMM(0)
    R4_S_LOAD_B32        44, 52, 0                  ; s44 = phys_p0

    ; Fetch p1 only if t_cur + 16 < t_wave_end (else reuse p0)
    R4_S_ADD_CO_U32      50, 24, R_IMM(16)
    R4_S_CMP_LT_U32      50, 49
    R4_S_CBRANCH_SCC0    .no_p1_%1
    R4_S_ADD_CO_U32      31, 30, R_IMM(1)
    R4_S_AND_B32         31, 31, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      54, 42, 31
    R4_S_ADD_CO_CI_U32   55, 43, R_IMM(0)
    R4_S_LOAD_B32        45, 54, 0                  ; s45 = phys_p1
    R4_S_WAIT_KMCNT      0
    R4_S_BRANCH          .p_ready_%1
.no_p1_%1:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         45, 44                     ; s45 = phys_p0
.p_ready_%1:
    R4_S_MUL_I32         44, 44, 41                 ; s44 = p0_byte_off
    R4_S_MUL_I32         45, 45, 41                 ; s45 = p1_byte_off

    ; rem = t_wave_end - t_cur
    R4_S_SUB_CO_U32      30, 49, 24
    R4_S_CMP_LT_U32      30, R_IMM(32)
    R4_S_CBRANCH_SCC1    .partial_off_%1

    ; Fast full-tile paged offsets (v2 = K0, v3 = K1, v4 = V)
    R4_V_AND_B32_E32     2,  R_IMM(7), 12           ; lane_row & 7 (0..7)
    R4_V_MUL_LO_U32      2,  R_VSRC(2), 25          ; * kv_stride
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; lane_half (0..1)
    R4_V_LSHLREV_B32_E32 13, R_IMM(5), 13           ; lane_half * 32
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 13
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12               ; vcc = (lane_row >= 8)
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; p0_off or p1_off
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 14          ; v2 = K0 byte offset
    R4_V_ADD_NC_U32_E32  3,  46, 2                  ; v3 = K1 byte offset = v2 + 8*kv_stride

    R4_V_MUL_LO_U32      4,  R_VSRC(12), 25         ; (lane & 15) * kv_stride
    R4_V_CMP_LT_U32_E32  R_IMM(15), 0               ; vcc = (lane >= 16)
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(4), 14          ; v4 = V byte offset
    R4_S_BRANCH          .off_done_%1

.partial_off_%1:
    ; Clamped partial-tile paged offsets (1 <= rem < 32)
    R4_S_SUB_CO_U32      31, 30, R_IMM(1)           ; s31 = max_idx = rem - 1
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 13, R_IMM(5), 13           ; v13 = lane_half * 32

    ; Unclamped k0 = (lane_row & 7) + ((lane_row & 8) << 1), k1 = k0 + 8
    R4_V_AND_B32_E32     2,  R_IMM(7), 12
    R4_V_AND_B32_E32     3,  R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 3,  R_IMM(1), 3
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 3           ; v2 = k0_raw
    R4_V_ADD_NC_U32_E32  3,  R_IMM(8), 2            ; v3 = k1_raw

    ; Clamp & map K0
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 2
    R4_V_CNDMASK_B32_E32 2,  R_VSRC(2), 15          ; k0_clamped
    R4_V_CMP_LT_U32_E32  R_IMM(15), 2               ; vcc = (k0_clamped >= 16)
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; page_off
    R4_V_AND_B32_E32     2,  R_IMM(15), 2           ; slot = k0_clamped & 15
    R4_V_MUL_LO_U32      2,  R_VSRC(2), 25
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 13
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 14

    ; Clamp & map K1
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 3
    R4_V_CNDMASK_B32_E32 3,  R_VSRC(3), 15          ; k1_clamped
    R4_V_CMP_LT_U32_E32  R_IMM(15), 3               ; vcc = (k1_clamped >= 16)
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_AND_B32_E32     3,  R_IMM(15), 3
    R4_V_MUL_LO_U32      3,  R_VSRC(3), 25
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 13
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 14

    ; Clamp & map V
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 0
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(0), 15          ; vt_clamped
    R4_V_CMP_LT_U32_E32  R_IMM(15), 4               ; vcc = (vt_clamped >= 16)
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_AND_B32_E32     4,  R_IMM(15), 4
    R4_V_MUL_LO_U32      4,  R_VSRC(4), 25
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(4), 14

.off_done_%1:
%endmacro

; 104 VGPRs, 64 SGPRs, LDS_BYTES
GFX1250_KERNEL_DESC 256, 96, LDS_BYTES, 104, 0, 0x80
times (256 - 64) db 0

    ; s2 = tgid (0..M*kv_heads_pg-1), s3 = wave_id (0..SPLITS-1), v0 = lane_id (0..31)
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    ; Load kernargs +0x00..+0x3F
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_bf16, s[6:7]=q_rot, s[8:9]=k_pool, s[10:11]=v_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=attn_gate, s14=max_pages_req, s15=M,
                                                    ; s16=is_full_attn, s17=q_heads_pg, s18=kv_heads_pg, s19=page_idx_mask
    ; Load tok_meta_ptr (s[42:43]) and block_table_ptr (s[44:45]) from +0x48..+0x57
    R4_S_LOAD_B64        42, 0, 72                  ; s[42:43] = tok_meta_ptr
    R4_S_LOAD_B64        44, 0, 80                  ; s[44:45] = block_table_ptr
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> (tok = s20, kv_h = s21), head_idx0 = s22 = tgid * 8
    R4_S_LSHL_B32        22, 2, R_IMM(3)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, 2
.div_lp:
    R4_S_CMP_LT_U32      21, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 18
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_BARRIER
    R4_S_BARRIER
%if SPLITS == 16
    R4_S_BARRIER
%endif
    R4_S_ENDPGM
.tok_ok:

    ; Load tok_meta[tok]: s46 = seq_pos, s47 = req_slot
    R4_S_LSHL_B32        30, 20, R_IMM(3)
    R4_S_ADD_CO_U32      52, 42, 30
    R4_S_ADD_CO_CI_U32   53, 43, R_IMM(0)
    R4_S_LOAD_B64        46, 52, 0
    R4_S_WAIT_KMCNT      0

    ; Compute bt_row_ptr = block_table_ptr + req_slot * max_pages_req * 4 -> s[42:43]
    R4_S_MUL_I32         30, 47, 14
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_ADD_CO_U32      42, 44, 30
    R4_S_ADD_CO_CI_U32   43, 45, R_IMM(0)

    ; Strides & constants
    R4_S_LSHL_B32        25, 18, R_IMM(7)           ; s25 = kv_stride = kv_heads_pg * 128
    R4_S_LSHL_B32        41, 18, R_IMM(11)          ; s41 = page_bytes = 16 * kv_stride
    R4_S_LSHL_B32        47, 18, R_IMM(10)          ; s47 = 8 * kv_stride (moved to s46 below!)
    R4_S_MOV_B32_LIT     26, 0x00007FFF
    R4_S_MOV_B32_LIT     27, 0xFFFF0000
    R4_S_MOV_B32_LIT     28, 0x07060302
    R4_S_MOV_B32_LIT     29, 0xFF800000

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1 = (lane ^ 16) * 4

    ; Causal & SWA bounds:
    ; t_end = seq_pos + 1 (s23)
    ; t_start_true = is_full_attn ? 0 : max(0, t_end - 2048) (s48)
    ; t_start_aligned = t_start_true & ~15 (s24) -> guarantees 16-aligned page lookup!
    R4_S_ADD_CO_U32      23, 46, R_IMM(1)           ; s23 = t_end = seq_pos + 1
    R4_S_MOV_B32         46, 47                     ; s46 = 8 * kv_stride
    R4_S_MOV_B32         48, R_IMM(0)               ; s48 = t_start_true = 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     30, 2048
    R4_S_CMP_LT_U32      30, 23
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      48, 23, 30                 ; s48 = t_end - 2048
.win_done:
    R4_S_MOV_B32_LIT     30, 0xFFFFFFF0
    R4_S_AND_B32         24, 48, 30                 ; s24 = t_start_aligned = t_start_true & ~15

    ; 32-Token Aligned Split Sizing starting from t_start_aligned:
    R4_S_SUB_CO_U32      30, 23, 24                 ; n_toks_aligned = t_end - t_start_aligned
    R4_S_ADD_CO_U32      31, 30, R_IMM(31)
    R4_S_LSHR_B32        31, 31, R_IMM(5)
    R4_S_ADD_CO_U32      31, 31, R_IMM(SPLIT_ROUND)
    R4_S_LSHR_B32        31, 31, R_IMM(SPLIT_SHIFT)
    R4_S_LSHL_B32        31, 31, R_IMM(5)           ; s31 = split_size (multiple of 32!)
    R4_S_MUL_I32         30, 3, 31
    R4_S_ADD_CO_U32      24, 24, 30                 ; s24 = t_cur (16-aligned!)

    R4_V_MOV_B32_E32     8, 29
    R4_V_MOV_B32_E32     9, R_IMM(0)
    %assign _r 32
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .split_nonempty
    R4_S_BRANCH          .split_store_bar

.split_nonempty:
    ; t_wave_end (s49) = min(t_cur + split_size, t_end)
    R4_S_ADD_CO_U32      49, 24, 31
    R4_S_CMP_LT_U32      49, 23
    R4_S_CBRANCH_SCC1    .end_clamped
    R4_S_MOV_B32         49, 23
.end_clamped:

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

    ; Advance k_pool & v_pool base once by kv_h * 128 (invariant across loop!)
    R4_S_LSHL_B32        30, 21, R_IMM(7)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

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
    ; Main Software-Pipelined 32-Token Paged WMMA FlashAttention Loop
    ; Prologue: lookup first tile (p0, p1) -> v2, v3, v4; prefetch K0
    ; ========================================================================
    LOOKUP_PAGED_TILE    pro

    R4_GLOBAL_LOAD_B128  72, 2, 8, 0
    R4_GLOBAL_LOAD_B128  76, 2, 8, 16
    R4_GLOBAL_LOAD_B128  88, 2, 8, 64
    R4_GLOBAL_LOAD_B128  92, 2, 8, 80

.tile_lp:
    ; 1. Issue ALL 4 K1 loads from current tile's v3
    R4_GLOBAL_LOAD_B128  96,  3, 8, 0
    R4_GLOBAL_LOAD_B128  100, 3, 8, 16
    R4_GLOBAL_LOAD_B128  80,  3, 8, 64
    R4_GLOBAL_LOAD_B128  84,  3, 8, 80

    ; Zero S0 (v[64:71]) while waiting for prefetched K0
    times 4 dd 0x7e000000    ; v_nop. Protect PV input v64 on the loop edge.
    %assign _r 64
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_WAIT_LOADCNT    4
    G1250_V_WMMA_F32_16X16X32_BF16 64, 72, 16, 64
    G1250_V_WMMA_F32_16X16X32_BF16 64, 88, 24, 64

    ; Prefetch V_tile0 (d=0..15) -> v[88:95] using current tile's v4
    R4_GLOBAL_LOAD_B128  88, 4, 10, 0
    R4_GLOBAL_LOAD_B128  92, 4, 10, 16

    ; Zero S1 (v[72:79]) and combine S0 = S0_hi + S0_lo
    times 3 dd 0x7e000000    ; v_nop. Protect input v72 after the second QK WMMA.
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

    ; Wait for K1 (leave V_tile0's 2 loads in flight)
    R4_S_WAIT_LOADCNT    2
    G1250_V_WMMA_F32_16X16X32_BF16 72, 96, 16, 72
    G1250_V_WMMA_F32_16X16X32_BF16 72, 80, 24, 72

    ; Prefetch V_tile1 (d=16..31) -> v[80:87]
    R4_GLOBAL_LOAD_B128  80, 4, 10, 32
    R4_GLOBAL_LOAD_B128  84, 4, 10, 48

    times 4 dd 0x7e000000    ; v_nop. Separate the BF16 WMMA from the first DPP read of v72.
    %assign _s 72
    %rep 8
    R4_V_ADD_F32_DPP     _s, _s, _s, 0x0168
    %assign _s _s + 1
    %endrep

    ; Mask out-of-bounds keys if t_cur < t_start_true OR t_cur + 32 > t_wave_end
    R4_S_CMP_LT_U32      24, 48
    R4_S_CBRANCH_SCC1    .do_mask
    R4_S_ADD_CO_U32      30, 24, R_IMM(32)
    R4_S_CMP_LT_U32      49, 30
    R4_S_CBRANCH_SCC0    .no_mask

.do_mask:
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 13
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos = t_cur + lane_half*16
    R4_V_MOV_B32_E32     15, 29                     ; -inf
    %assign _j 0
    %rep 16
    R4_V_CMP_GT_U32_E32  48, 14                     ; vcc = (k_pos < t_start_true)
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_CMP_LE_U32_E32  49, 14                     ; vcc = (k_pos >= t_wave_end)
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
.no_mask:

    ; 3. Online Softmax across all 32 keys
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

    ; Interleave 16x V_EXP_F32 with 32x O-rescale V_MUL_F32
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

    ; 4. Fast 9-op RTN 2-Term BF16 Pack P[0..15] -> P_packed[0..7] (v[64:71])
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12
    %assign _p 0
    %rep 8
    PACK_2TERM_BF16_PAIR (64 + _p), (64 + 2*_p), (64 + 2*_p + 1)
    %assign _p _p + 1
    %endrep

    ; 5. Double-Buffered 2-Slot LDS V-Transpose + Pipelined PV_TILE 0..3
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5, 88, 0
    R4_DS_STORE_B128     5, 92, 16
    R4_DS_STORE_B128     5, 80, (V_SLOT_BYTES + 0)
    R4_DS_STORE_B128     5, 84, (V_SLOT_BYTES + 16)

    ; Prefetch V_tile2 -> v[72:79] and V_tile3 -> v[88:95] using current tile's v4
    R4_GLOBAL_LOAD_B128  72, 4, 10, 64
    R4_GLOBAL_LOAD_B128  76, 4, 10, 80
    R4_GLOBAL_LOAD_B128  88, 4, 10, 96
    R4_GLOBAL_LOAD_B128  92, 4, 10, 112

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

    ; Advance t_cur += 32; if t_cur < t_wave_end, lookup next paged tile & prefetch K0
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC0    .last_od3

    LOOKUP_PAGED_TILE    nxt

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
    ; 1-Pass Fused LDS Split-KV Merge + O-Norm + Sigmoid Gate -> RNE BF16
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

%if SPLITS == 16
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, 29
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_AND_B32         34, 3, R_IMM(7)
    R4_S_LSHR_B32        35, 3, R_IMM(3)
    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    R4_S_MUL_I32         30, 34, 32
    R4_S_MOV_B32_LIT     33, (8 * SLOT_STRIDE)
    R4_S_MUL_I32         31, 35, 33
    R4_S_ADD_CO_U32      30, 30, 31
    R4_S_MOV_B32_LIT     33, SLOT_STRIDE
    R4_V_MOV_B32_E32     16, 30
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_S_MOV_B32         37, R_IMM(0)

.m1_lp:
    R4_DS_LOAD_B64       18, 16, 256
    R4_DS_LOAD_B64       10, 17, 0
    R4_V_ADD_NC_U32_E32  16, 33, 16
    R4_V_ADD_NC_U32_E32  17, 33, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 39, 19
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m1_next

    R4_V_READFIRSTLANE_B32 38, 18
    R4_V_MAX_NUM_F32_E32 13, 38, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 38, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 39, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)

.m1_next:
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(8)
    R4_S_CBRANCH_SCC1    .m1_lp

    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m2_bar
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_DS_STORE_B32      17, 4, 0
    R4_DS_STORE_B32      17, 5, 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_m1_ml
    R4_V_MOV_B32_E32     16, 30
    R4_DS_STORE_B32      16, 6, 256
    R4_DS_STORE_B32      16, 7, 260
.skip_m1_ml:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0

.m2_bar:
    R4_S_BARRIER
    R4_S_CMP_LT_U32      3, R_IMM(8)
    R4_S_CBRANCH_SCC1    .do_stage2
    R4_S_ENDPGM

.do_stage2:
    R4_S_ADD_CO_U32      22, 22, 3
    R4_S_LSHL_B32        31, 22, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 31
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B64   8,  1, 12, 0

    R4_S_MOV_B32_LIT     33, (8 * SLOT_STRIDE)
    R4_S_ADD_CO_U32      30, 30, 33
    R4_V_MOV_B32_E32     16, 30
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_DS_LOAD_B64       18, 16, 256
    R4_DS_LOAD_B64       10, 17, 0
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 39, 19
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC1    .epilogue

    R4_V_READFIRSTLANE_B32 38, 18
    R4_V_MAX_NUM_F32_E32 13, 38, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 38, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 39, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)
%else
    R4_S_ADD_CO_U32      22, 22, 3
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 30
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B64   8,  1, 12, 0

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, 29
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32_LIT     32, HEAD_LDS_STRIDE
    R4_S_MUL_I32         30, 3, 32
    R4_S_MOV_B32_LIT     33, SLOT_STRIDE
    R4_V_MOV_B32_E32     16, 30
    R4_V_ADD_NC_U32_E32  17, 30, 1
    R4_S_MOV_B32         37, R_IMM(0)

.merge_lp:
    R4_DS_LOAD_B64       18, 16, 256
    R4_DS_LOAD_B64       10, 17, 0
    R4_V_ADD_NC_U32_E32  16, 33, 16
    R4_V_ADD_NC_U32_E32  17, 33, 17
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 35, 19
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge_next

    R4_V_READFIRSTLANE_B32 34, 18
    R4_V_MAX_NUM_F32_E32 13, 34, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 34, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)

    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_FMAC_F32_E32    7, 35, 15
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)

.merge_next:
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(8)
    R4_S_CBRANCH_SCC1    .merge_lp
%endif

.epilogue:
    R4_S_LOAD_B64        12, 0, 64                  ; out_f32

    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7

    R4_V_MUL_F32_E32     12, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 29, 12
    R4_V_MOV_B32_E32     12, 29
    R4_V_MUL_F32_LIT     12, 0x3C800000, 12
    R4_V_ADD_F32_LIT     12, 0x3727C5AC, 12
    R4_V_RSQ_F32_E32     12, R_VSRC(12)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 12
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12

    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B             ; -log2(e)
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     8, 25, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8

    R4_V_MUL_F32_E32     9, 25, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_ADD_F32_E32     9, R_F1, 9
    R4_V_RCP_F32_E32     9, R_VSRC(9)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9

    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          16, 12, 13
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pack_bf16
    R4_S_LSHL_B32        16, 22, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 4, 12, 0
    R4_GLOBAL_STORE_B32  1, 5, 12, 4

.pack_bf16:
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  4, 26, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 4

    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 5
    R4_V_AND_B32_E32     15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  5, 26, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5

    R4_V_PERM_B32        4, R_VSRC(5), R_VSRC(4), 28

    R4_S_LSHL_B32        16, 22, R_IMM(7)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 0
    R4_GLOBAL_STORE_B32  16, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
