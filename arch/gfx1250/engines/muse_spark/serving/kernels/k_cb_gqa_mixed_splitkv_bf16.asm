; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gqa_mixed_splitkv_bf16.asm
;   Wave 9 P7: Cooperative Shared-LDS Double-Buffered Split-KV Paged GQA
;   (n_splits = 1..8, 100% bit-exact 2-term BF16 WMMA + FP32 online softmax)
;
;   All 8 waves (8 Q-heads sharing 1 KV head) cooperatively load 32 K tokens
;   + 32 V tokens via 2 coalesced 128B GLOBAL_LOAD_B128/thread (8x fewer VMEM
;   loads, 64x less L1/L2 tag pressure) into double-buffered 18,432 B shared
;   LDS (2 x [K: 32x144B + V: 32x144B], zero bank conflicts, 1 S_BARRIER/tile).
;   Pairs with k_cb_gqa_splitkv_merge_bf16.asm.
;
; Kernarg (96B, 16B aligned):
;   +0x00: u64 O_part          (f32[n_splits, M_total, q_heads_pg, 64])
;   +0x08: u64 q_rot           (f32[M_total, q_heads_pg, 64])
;   +0x10: u64 k_pool          (bf16[N_pages, 16, kv_heads_pg, 64])
;   +0x18: u64 v_pool          (bf16[N_pages, 16, kv_heads_pg, 64])
;   +0x20: u64 ml_part         (f32[n_splits, M_total, q_heads_pg, 2])
;   +0x28: u32 max_pages_req
;   +0x2C: u32 n_tiles
;   +0x30: u32 is_full_attn
;   +0x34: u32 q_heads_pg      (16 TP8)
;   +0x38: u32 kv_heads_pg     (2 TP8)
;   +0x3C: u32 page_idx_mask   (0xFFFFFFFF)
;   +0x40: u32 M_total         (ragged batch size M)
;   +0x44: u32 n_splits        (1..8)
;   +0x48: u64 block_table_ptr
;   +0x50: u64 attn_tiles_ptr
;   +0x58: u64 _pad
;
; Launch: block_x = 256, grid_x = (n_tiles * kv_heads_pg * n_splits) * 256, lds_bytes = 18432
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LDS_BYTES       18432
%define KV_ROW_STRIDE   144                     ; 128B + 16B pad (16B-aligned, zero-conflict)
%define KV_MAT_BYTES    (32 * KV_ROW_STRIDE)    ; 4608 bytes (0x1200)
%define BUF_STRIDE      (2 * KV_MAT_BYTES)      ; 9216 bytes (0x2400), 2 buffers = 18432B
%define EP_WAVE_STRIDE  2304                    ; epilogue private 2304B/wave (8 * 2304 = 18432B)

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

%macro PV_LOAD_SLOT_V 2 ; vaddr_reg (6 or 10), d_off (0 or 64)
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (80 + _k), (%1), ((%2) + _k * KV_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (96 + _k), (%1), ((%2) + (8 + _k) * KV_ROW_STRIDE)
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

; Cooperative 8-wave coalesced load of 32 K tokens + 32 V tokens at t_cur (s24),
; clamped to my_t_end (s49). Waves 0..3 load phys_p0, waves 4..7 load phys_p1.
%macro LOAD_COOP_KV 3 ; label_suffix, k_vdst, v_vdst
    R4_S_LSHR_B32        30, 24, R_IMM(4)
    R4_S_AND_B32         31, 30, 19
    R4_S_LSHL_B32        31, 31, R_IMM(2)
    R4_S_ADD_CO_U32      52, 42, 31
    R4_S_ADD_CO_CI_U32   53, 43, R_IMM(0)
    R4_S_LOAD_B32        44, 52, 0                  ; s44 = phys_p0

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
    R4_S_MOV_B32         45, 44
.p_ready_%1:
    R4_S_MUL_I32         44, 44, 41                 ; s44 = p0_byte_off
    R4_S_MUL_I32         45, 45, 41                 ; s45 = p1_byte_off

    R4_S_SUB_CO_U32      30, 49, 24                 ; rem = my_t_end - t_cur
    R4_S_CMP_LT_U32      30, R_IMM(32)
    R4_S_CBRANCH_SCC1    .partial_kv_%1

    ; Fast full-tile coalesced cooperative load (2 GLOBAL_LOAD_B128/thread!)
    R4_S_MOV_B32         50, 44
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC1    .use_p0_%1
    R4_S_MOV_B32         50, 45
.use_p0_%1:
    R4_S_ADD_CO_U32      52, 8,  50
    R4_S_ADD_CO_CI_U32   53, 9,  R_IMM(0)
    R4_S_ADD_CO_U32      54, 10, 50
    R4_S_ADD_CO_CI_U32   55, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (%2), 4, 52, 0
    R4_GLOBAL_LOAD_B128  (%3), 4, 54, 0
    R4_S_BRANCH          .kv_done_%1

.partial_kv_%1:
    ; Partial last tile: clamp tok_in_tile = wave_id*4 + (lane>>3) to rem - 1
    R4_S_SUB_CO_U32      31, 30, R_IMM(1)           ; s31 = rem - 1
    R4_S_LSHL_B32        30, 3,  R_IMM(2)           ; s30 = wave_id * 4
    R4_V_LSHRREV_B32_E32 13, R_IMM(3), 0            ; lane >> 3 (0..3)
    R4_V_ADD_NC_U32_E32  13, 30, 13                 ; v13 = tok_in_tile (0..31)
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 13                     ; vcc = (tok_in_tile > rem - 1)
    R4_V_CNDMASK_B32_E32 13, R_VSRC(13), 15         ; v13 = tok_clamped
    R4_V_CMP_LT_U32_E32  R_IMM(15), 13              ; vcc = (tok_clamped >= 16)
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; v14 = p0 or p1 byte off
    R4_V_AND_B32_E32     13, R_IMM(15), 13          ; tok_clamped & 15
    R4_V_MUL_LO_U32      13, R_VSRC(13), 25         ; * kv_stride
    R4_V_AND_B32_E32     15, R_IMM(7), 0            ; d_grp = lane & 7
    R4_V_LSHLREV_B32_E32 15, R_IMM(4), 15           ; d_grp * 16
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 15
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 14
    R4_GLOBAL_LOAD_B128  (%2), 13, 8,  0
    R4_GLOBAL_LOAD_B128  (%3), 13, 10, 0

.kv_done_%1:
%endmacro

; 104 VGPRs, 64 SGPRs, 18432 B LDS (double-buffered shared K/V, non-TDM)
GFX1250_KERNEL_DESC 256, 96, LDS_BYTES, 104, 0, 0x80
times (256 - 64) db 0

    ; s2 = tgid, s3 = wave_id (0..7 = qh_local), v0 = lane_id (0..31)
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    ; Load kernargs
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=q_rot, s[8:9]=k_pool, s[10:11]=v_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=ml_part, s14=max_pages_req, s15=n_tiles,
                                                    ; s16=is_full_attn, s17=q_heads_pg, s18=kv_heads_pg, s19=page_idx_mask
    R4_S_LOAD_B64        60, 0, 64                  ; s60=M_total, s61=n_splits
    R4_S_LOAD_B64        42, 0, 72                  ; s[42:43] = block_table_ptr
    R4_S_LOAD_B64        52, 0, 80                  ; s[52:53] = attn_tiles_ptr
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid (s2) -> (split_idx = s62, kv_h = s21, tile_idx = s20)
    R4_S_MOV_B32         21, R_IMM(0)
    R4_S_MOV_B32         62, 2
.div_sp_lp:
    R4_S_CMP_LT_U32      62, 61
    R4_S_CBRANCH_SCC1    .div_sp_done
    R4_S_SUB_CO_U32      62, 62, 61
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_BRANCH          .div_sp_lp
.div_sp_done:
    R4_S_MOV_B32         20, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      21, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 18
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Bounds check tile_idx < n_tiles (s15)
    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC1    .tile_ok
    R4_S_ENDPGM
.tile_ok:

    ; Load AttnTileDesc[tile_idx] (16B):
    ;   s56 = tok_offset, s57 = seq_pos, s58 = req_slot, s59 = tile_m (1..8)
    R4_S_LSHL_B32        30, 20, R_IMM(4)
    R4_S_ADD_CO_U32      52, 52, 30
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_LOAD_B128       56, 52, 0
    R4_S_WAIT_KMCNT      0

    ; Advance block_table_ptr (s[42:43]) to this request's row
    R4_S_MUL_I32         30, 58, 14
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_ADD_CO_U32      42, 42, 30
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    R4_S_MOV_B32         20, 56                     ; s20 = tok_base
    R4_S_MOV_B32         23, 59                     ; s23 = n_valid_toks (1..8)
    R4_S_MOV_B32         47, 57                     ; s47 = q_pos_min
    R4_S_ADD_CO_U32      49, 47, 23                 ; s49 = t_max_end

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tile_m_ok
    R4_S_ENDPGM
.tile_m_ok:

    ; qh = s22 = kv_h * 8 + wave_id
    R4_S_LSHL_B32        22, 21, R_IMM(3)
    R4_S_ADD_CO_U32      22, 22, 3

    ; Strides & constants
    R4_S_LSHL_B32        25, 18, R_IMM(7)           ; s25 = kv_stride = kv_heads_pg * 128
    R4_S_LSHL_B32        41, 18, R_IMM(11)          ; s41 = page_bytes = 16 * kv_stride
    R4_S_MOV_B32_LIT     26, 0x00007FFF
    R4_S_MOV_B32_LIT     27, 0xFFFF0000
    R4_S_MOV_B32_LIT     28, 0x07060302
    R4_S_MOV_B32_LIT     29, 0xFF800000

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1 = (lane ^ 16) * 4

    ; SWA window=2048 lower bounds for this tile
    R4_S_MOV_B32         48, R_IMM(0)
    R4_S_MOV_B32         51, R_IMM(0)

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     30, 2048
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      30, 31
    R4_S_CBRANCH_SCC0    .chk_max_sw
    R4_S_SUB_CO_U32      48, 31, 30
.chk_max_sw:
    R4_S_CMP_LT_U32      30, 49
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      51, 49, 30
.win_done:
    R4_S_MOV_B32_LIT     30, 0xFFFFFFF0
    R4_S_AND_B32         24, 48, 30                 ; s24 = t_start_all

    ; Partition [t_start_all, t_max_end) across n_splits (s61) in 32-token chunks
    R4_S_SUB_CO_U32      30, 49, 24
    R4_S_ADD_CO_U32      30, 30, R_IMM(31)
    R4_S_LSHR_B32        30, 30, R_IMM(5)           ; s30 = n_chunks
    R4_S_ADD_CO_U32      30, 30, 61
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)
    R4_S_MOV_B32         31, R_IMM(0)
.div_ch_lp:
    R4_S_CMP_LT_U32      30, 61
    R4_S_CBRANCH_SCC1    .div_ch_done
    R4_S_SUB_CO_U32      30, 30, 61
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_BRANCH          .div_ch_lp
.div_ch_done:
    R4_S_MUL_I32         30, 62, 31
    R4_S_LSHL_B32        30, 30, R_IMM(5)
    R4_S_ADD_CO_U32      24, 24, 30                 ; s24 = my_t_start
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC1    .split_nonempty

    ; Empty split: store m = -inf, l = 0.0f for q = 0..tile_m-1 and exit
    R4_S_MUL_I32         34, 62, 60
    R4_S_ADD_CO_U32      34, 34, 20
    R4_S_MUL_I32         34, 34, 17
    R4_S_ADD_CO_U32      34, 34, 22
    R4_S_LSHL_B32        30, 34, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 30
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        35, 17, R_IMM(3)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .empty_done
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     4, 29
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_S_MOV_B32         37, R_IMM(0)
.empty_lp:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .empty_done
    R4_GLOBAL_STORE_B32  1, 4, 12, 0
    R4_GLOBAL_STORE_B32  1, 5, 12, 4
    R4_S_ADD_CO_U32      12, 12, 35
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .empty_lp
.empty_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.split_nonempty:
    R4_S_LSHL_B32        31, 31, R_IMM(5)
    R4_S_ADD_CO_U32      31, 24, 31
    R4_S_CMP_LT_U32      31, 49
    R4_S_CBRANCH_SCC0    .split_end_ok
    R4_S_MOV_B32         49, 31                     ; s49 = my_t_end
.split_end_ok:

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

    ; Load Q[tok_base + min(lane_row & 7, n_valid_toks - 1), qh, 0..63]
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_ADD_CO_U32      31, 20, 23
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_V_AND_B32_E32     14, R_IMM(7), 12
    R4_V_ADD_NC_U32_E32  14, 20, 14
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 14
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_S_LSHL_B32        30, 17, R_IMM(8)
    R4_V_MUL_LO_U32      14, R_VSRC(14), 30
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

    ; Advance k_pool & v_pool base once by kv_h * 128
    R4_S_LSHL_B32        30, 21, R_IMM(7)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; ========================================================================
    ; Precompute Cooperative Global Load + Double-Buffered Shared LDS Addresses
    ; ========================================================================
    ; v4 = v_kv_fast = ((wave_id & 3) * 4 + (lane >> 3)) * kv_stride + (lane & 7) * 16
    R4_S_AND_B32         30, 3,  R_IMM(3)
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_V_LSHRREV_B32_E32 4,  R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  4,  30, 4
    R4_V_MUL_LO_U32      4,  R_VSRC(4), 25
    R4_V_AND_B32_E32     15, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 15           ; v14 = d_grp * 16
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(4), 14

    ; v5 = k_lds_st = row * 144 + d_grp * 16 (buf0)
    ; v11 = v_lds_st = 4608 + row * 144 + ((wave_id >= 4) ? (d_grp ^ 2) : d_grp) * 16 (buf0)
    R4_S_LSHL_B32        30, 3,  R_IMM(2)           ; wave_id * 4
    R4_V_LSHRREV_B32_E32 5,  R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  5,  30, 5                  ; v5 = row (0..31)
    R4_S_MOV_B32_LIT     31, KV_ROW_STRIDE
    R4_V_MUL_LO_U32      5,  R_VSRC(5), 31          ; row * 144
    R4_V_MOV_B32_E32     11, R_VSRC(5)
    R4_V_ADD_NC_U32_E32  5,  R_VSRC(5), 14          ; v5 = k_lds_st (buf0)

    R4_S_CMP_LT_U32      3,  R_IMM(4)
    R4_S_CBRANCH_SCC1    .vst_no_xor
    R4_V_XOR_B32_E32     15, R_IMM(2), 15           ; d_grp ^ 2 for t=16..31 (zero bank conflicts!)
.vst_no_xor:
    R4_V_LSHLREV_B32_E32 15, R_IMM(4), 15
    R4_V_ADD_NC_U32_E32  11, R_VSRC(11), 15
    R4_S_MOV_B32_LIT     30, KV_MAT_BYTES
    R4_V_ADD_NC_U32_E32  11, 30, 11                 ; v11 = v_lds_st (buf0)

    ; v2 = k0_lds_rd = ((lane_row & 7) + ((lane_row & 8) << 1)) * 144 + lane_half * 32 (buf0)
    ; v3 = k1_lds_rd = v2 + 8 * 144 (buf0)
    R4_V_AND_B32_E32     2,  R_IMM(7), 12
    R4_V_AND_B32_E32     15, R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 15
    R4_V_MUL_LO_U32      2,  R_VSRC(2), 31          ; * 144
    R4_V_LSHLREV_B32_E32 15, R_IMM(5), 13           ; lane_half * 32
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 15
    R4_S_MOV_B32_LIT     31, (8 * KV_ROW_STRIDE)
    R4_V_ADD_NC_U32_E32  3,  31, 2

    ; v6 = v_lds_rd_even = 4608 + lane_half * (16*144 + 32) + (lane_row & 14) * 2 (buf0)
    ; v10 = v_lds_rd_odd = v6 ^ 32 (buf0)
    R4_S_MOV_B32_LIT     31, (16 * KV_ROW_STRIDE + 32)
    R4_V_MUL_LO_U32      6,  R_VSRC(13), 31
    R4_V_ADD_NC_U32_E32  6,  30, 6                  ; + 4608
    R4_V_AND_B32_E32     15, R_IMM(14), 12
    R4_V_LSHLREV_B32_E32 15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  6,  R_VSRC(6), 15
    R4_V_XOR_B32_E32     10, R_IMM(32), 6

    ; v7 = perm_sel for PV_PERM_WMMA
    R4_V_AND_B32_E32     15, R_IMM(1), 12
    R4_V_CMP_NE_U32_E32  R_IMM(0), 15
    R4_V_MOV_B32_LIT     7,  0x05040100
    R4_V_MOV_B32_E32     15, 28
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7), 15

    ; Scale & 2-term BF16 pack Q (v[16:31])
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
    ; Prologue: Cooperative Load Tile 0 -> Shared LDS buf0, Advance Write -> buf1
    ; ========================================================================
    LOAD_COOP_KV         pro, 72, 76
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5,  72, 0
    R4_DS_STORE_B128     11, 76, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     46, BUF_STRIDE             ; s46 = +9216
    R4_V_ADD_NC_U32_E32  5,  46, 5                  ; write ptrs -> buf1
    R4_V_ADD_NC_U32_E32  11, 46, 11

    ; ========================================================================
    ; Main Double-Buffered Cooperative Shared-LDS 32-Token FlashAttention Loop
    ; ========================================================================
.tile_lp:
    ; Step 1: Load K0 & K1 from shared LDS buf_cur & compute QK^T (S0, S1)
    R4_DS_LOAD_B128      72,  2, 0
    R4_DS_LOAD_B128      76,  2, 16
    R4_DS_LOAD_B128      88,  2, 64
    R4_DS_LOAD_B128      92,  2, 80
    R4_DS_LOAD_B128      96,  3, 0
    R4_DS_LOAD_B128      100, 3, 16
    R4_DS_LOAD_B128      80,  3, 64
    R4_DS_LOAD_B128      84,  3, 80

    %assign _r 64
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_WAIT_DSCNT      4
    G1250_V_WMMA_F32_16X16X32_BF16 64, 72, 16, 64
    G1250_V_WMMA_F32_16X16X32_BF16 64, 88, 24, 64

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

    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 72, 96, 16, 72
    G1250_V_WMMA_F32_16X16X32_BF16 72, 80, 24, 72

    times 4 dd 0x7e000000    ; v_nop. Separate the BF16 WMMA from the first DPP read of v72.
    %assign _s 72
    %rep 8
    R4_V_ADD_F32_DPP     _s, _s, _s, 0x0168
    %assign _s _s + 1
    %endrep

    ; Fast interior tile check: skip mask iff t_cur >= t_max_start_true AND t_cur + 32 <= q_pos_min + 1
    R4_S_CMP_LT_U32      24, 51
    R4_S_CBRANCH_SCC1    .do_mask
    R4_S_ADD_CO_U32      30, 24, R_IMM(32)
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      31, 30
    R4_S_CBRANCH_SCC0    .no_mask

.do_mask:
    ; Use v80 (v_qpos) & v81 (v_tstart) as scratch (v10/v11 hold persistent LDS ptrs!)
    R4_V_AND_B32_E32     80, R_IMM(7), 0
    R4_V_ADD_NC_U32_E32  80, 47, 80                 ; v80 = v_qpos
    R4_V_MOV_B32_E32     81, R_IMM(0)               ; v81 = v_tstart = 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mask_lp_prep
    R4_S_MOV_B32_LIT     30, 2048
    R4_V_ADD_NC_U32_E32  13, R_IMM(1), 80
    R4_V_MOV_B32_E32     15, 30
    R4_V_SUB_NC_U32_E32  15, R_VSRC(13), 15
    R4_V_CMP_LT_U32_E32  30, 13
    R4_V_CNDMASK_B32_E32 81, R_VSRC(81), 15

.mask_lp_prep:
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 13
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos
    R4_V_MOV_B32_E32     15, 29                     ; -inf
    %assign _j 0
    %rep 16
    R4_V_CMP_LT_U32_E32  R_VSRC(80), 14
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 81
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
.no_mask:

    ; Step 2: Online Softmax across all 32 keys (uses v80, v81, v14, v15 as scratch)
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 80, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(81), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 80
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(81), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 80, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 80, R_VSRC(80), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 80
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(81), 14

    R4_DS_BPERMUTE_B32   14, 1, 81
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(81), 14
    R4_V_MAX_NUM_F32_E32 81, R_VSRC(8), 81

    R4_V_SUB_F32_E32     80, R_VSRC(8), 81
    R4_V_EXP_F32_E32     80, R_VSRC(80)
    R4_V_MOV_B32_E32     8,  R_VSRC(81)

    %assign _j 0
    %rep 16
    R4_V_SUB_F32_E32     (64 + _j), R_VSRC(64 + _j), 81
    %assign _j _j + 1
    %endrep

    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 80, _q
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
    R4_V_ADD_F32_E32     81, R_VSRC(68), 69
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     15, R_VSRC(70), 71
    R4_V_ADD_F32_E32     81, R_VSRC(81), 15
    R4_V_ADD_F32_E32     14, R_VSRC(14), 81

    R4_V_ADD_F32_E32     15, R_VSRC(72), 73
    R4_V_ADD_F32_E32     81, R_VSRC(74), 75
    R4_V_ADD_F32_E32     15, R_VSRC(15), 81
    R4_V_ADD_F32_E32     81, R_VSRC(76), 77
    R4_V_ADD_F32_E32     15, R_VSRC(15), 81
    R4_V_ADD_F32_E32     81, R_VSRC(78), 79
    R4_V_ADD_F32_E32     15, R_VSRC(15), 81
    R4_V_ADD_F32_E32     81, R_VSRC(14), 15

    R4_DS_BPERMUTE_B32   15, 1, 81
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     81, R_VSRC(81), 15
    R4_V_FMA_F32         9,  R_VSRC(9), R_VSRC(80), R_VSRC(81)

    ; Pack P[0..15] -> P_packed[0..7] (v[64:71]); v[72:79] are now free!
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12
    %assign _p 0
    %rep 8
    PACK_2TERM_BF16_PAIR (64 + _p), (64 + 2*_p), (64 + 2*_p + 1)
    %assign _p _p + 1
    %endrep

    ; Step 3: Advance t_cur += 32; prefetch next tile's K & V into v[72:79] BEFORE PV!
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC0    .skip_prefetch
    LOAD_COOP_KV         nxt, 72, 76
.skip_prefetch:

    ; Step 4: PV_TILE 0..3 from shared LDS buf_cur (overlaps global prefetch!)
    PV_LOAD_SLOT_V       6,  0
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         32

    PV_LOAD_SLOT_V       10, 0
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         40

    PV_LOAD_SLOT_V       6,  64
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         48

    PV_LOAD_SLOT_V       10, 64
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA         56

    ; Step 5: If next tile was prefetched, commit to buf_next, barrier, swap buffers!
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC0    .loop_done

    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5,  72, 0
    R4_DS_STORE_B128     11, 76, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_ADD_NC_U32_E32  2,  46, 2
    R4_V_ADD_NC_U32_E32  3,  46, 3
    R4_V_ADD_NC_U32_E32  6,  46, 6
    R4_V_ADD_NC_U32_E32  10, 46, 10
    R4_S_SUB_CO_U32      46, R_IMM(0), 46
    R4_V_ADD_NC_U32_E32  5,  46, 5
    R4_V_ADD_NC_U32_E32  11, 46, 11
    R4_S_BRANCH          .tile_lp

.loop_done:
    ; Ensure all 8 waves finished reading shared V LDS before epilogue reuses LDS
    R4_S_BARRIER

    ; Combine hi+lo halves of O across lane ^ 16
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
    ; Intra-Wave Epilogue using Wave's Private 2304 B LDS
    ; ========================================================================
    R4_S_MOV_B32_LIT     30, EP_WAVE_STRIDE
    R4_S_MUL_I32         31, 3, 30                  ; s31 = lds_wave_base

    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  14, 31, 14                 ; v14 = lds_wave_base + lane*4
    R4_S_MOV_B32_LIT     32, 256

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_o_st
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
    R4_S_CBRANCH_EXECZ   .skip_l_st
    R4_V_LSHLREV_B32_E32 15, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  15, 31, 15
    R4_DS_STORE_B32      15, 9, 2048                ; l[0..7] at +2048
    R4_DS_STORE_B32      15, 8, 2080                ; m[0..7] at +2080
.skip_l_st:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0

    ; Base pointers for (split_idx, tok_base, qh)
    R4_S_MUL_I32         34, 62, 60
    R4_S_ADD_CO_U32      34, 34, 20
    R4_S_MUL_I32         34, 34, 17
    R4_S_ADD_CO_U32      34, 34, 22
    R4_S_LSHL_B32        35, 17, R_IMM(8)
    R4_S_LSHL_B32        36, 17, R_IMM(3)

    R4_S_LSHL_B32        30, 34, R_IMM(8)
    R4_S_ADD_CO_U32      4,  4,  30
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_LSHL_B32        33, 34, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_ADD_NC_U32_E32  17, 31, 1
    R4_V_MOV_B32_E32     18, 31
    R4_S_MOV_B32         37, R_IMM(0)

.ep_lp:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .ep_done

    R4_DS_LOAD_B64       4, 17, 0
    R4_DS_LOAD_B32       6, 18, 2080
    R4_DS_LOAD_B32       7, 18, 2048
    R4_S_WAIT_DSCNT      0

    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_ml
    R4_GLOBAL_STORE_B32  16, 6, 12, 0
    R4_GLOBAL_STORE_B32  16, 7, 12, 4
.sk_ml:
    R4_S_MOV_B32         S_EXEC_LO, 38

    R4_V_ADD_NC_U32_E32  17, 32, 17
    R4_V_ADD_NC_U32_E32  18, R_IMM(4), 18
    R4_S_ADD_CO_U32      4,  4,  35
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .ep_lp

.ep_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
