; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/kernels/k_gqa_chunked_prefill_wmma_bf16.asm
; Zero-Barrier FlashAttention-Style Causal Chunked Prefill Kernel (Paged KV)
; Exact 2-Term v_wmma_f32_16x16x32_bf16, page_size = 16, Full + SWA (win=2048)
; Target: gfx1250, Wave32
;
; Architecture:
; - 1 WG = 8 Q tokens (tok_base = m_block * 8) x 1 KV head (all 8 Q heads!)
; - 8 Wave32s/WG (block_x = 256): wave_id = 0..7 handles Q head kv_h*8 + wave_id
; across 8 Q tokens in exact 2-term BF16 WMMA (<= 1 BF16 ULP vs FP64!).
; - 8x L1 KV cache reuse across the 8 Q heads sharing each 32-token KV tile.
; - Reads paged K/V via block_table_row[(t >> 4) & page_idx_mask] (seamless
; RadixAttention prefix cache hits + newly scattered chunk pages!).
; - Causal early-exit at t_max_end = prefix_len + min(tok_base + 7, M - 1) + 1
; (2x FLOP/BW savings on cold prefill) + SWA window=2048 lower-bound clamp.
; - ZERO S_BARRIER instructions in the entire kernel! Each wave uses its own
; 2304 B private LDS for 2-slot V-transpose and intra-wave epilogue.
;
; Kernarg (96B, 16B aligned):
; +0x00: u64 out_bf16 (bf16[M, q_heads_pg, 64])
; +0x08: u64 q_rot (f32[M, q_heads_pg, 64])
; +0x10: u64 k_pool (bf16[N_pages, 16, kv_heads_pg, 64])
; +0x18: u64 v_pool (bf16[N_pages, 16, kv_heads_pg, 64])
; +0x20: u64 attn_gate (f32[M, q_heads_pg, 64])
; +0x28: u32 prefix_len (starting seq_pos of chunk token 0)
; +0x2C: u32 M (chunk length in tokens, e.g. 128..1024)
; +0x30: u32 is_full_attn (0 = SWA window=2048, 1 = Full)
; +0x34: u32 q_heads_pg (16 TP8, 32 TP4)
; +0x38: u32 kv_heads_pg (2 TP8, 4 TP4)
; +0x3C: u32 page_idx_mask (0xFFFFFFFF linear; 0x7F for 128-page SWA ring)
; +0x40: u64 out_f32 (optional, 0 = BF16 only)
; +0x48: u64 block_table_row (u32* pointer to this request's block_table row)
; +0x50: u64 _pad0
; +0x58: u64 _pad1
;
; Launch: block_x = 256, grid_x = (((M + 7) / 8) * kv_heads_pg) * 256, lds_bytes = 18432
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LDS_BYTES       18432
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
; for 16-aligned tile starting at t_cur (s24), clamped to t_max_end (s49).
%macro LOOKUP_PAGED_TILE 1 ; label_suffix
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

    R4_S_SUB_CO_U32      30, 49, 24                 ; rem = t_max_end - t_cur
    R4_S_CMP_LT_U32      30, R_IMM(32)
    R4_S_CBRANCH_SCC1    .partial_off_%1

    ; Fast full-tile paged offsets
    R4_V_AND_B32_E32     2,  R_IMM(7), 12
    R4_V_MUL_LO_U32      2,  R_VSRC(2), 25
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 13, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 13
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 14
    R4_V_ADD_NC_U32_E32  3,  46, 2

    R4_V_MUL_LO_U32      4,  R_VSRC(12), 25
    R4_V_CMP_LT_U32_E32  R_IMM(15), 0
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(4), 14
    R4_S_BRANCH          .off_done_%1

.partial_off_%1:
    R4_S_SUB_CO_U32      31, 30, R_IMM(1)
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 13, R_IMM(5), 13

    R4_V_AND_B32_E32     2,  R_IMM(7), 12
    R4_V_AND_B32_E32     3,  R_IMM(8), 12
    R4_V_LSHLREV_B32_E32 3,  R_IMM(1), 3
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 3
    R4_V_ADD_NC_U32_E32  3,  R_IMM(8), 2

    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 2
    R4_V_CNDMASK_B32_E32 2,  R_VSRC(2), 15
    R4_V_CMP_LT_U32_E32  R_IMM(15), 2
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_AND_B32_E32     2,  R_IMM(15), 2
    R4_V_MUL_LO_U32      2,  R_VSRC(2), 25
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 13
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 14

    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 3
    R4_V_CNDMASK_B32_E32 3,  R_VSRC(3), 15
    R4_V_CMP_LT_U32_E32  R_IMM(15), 3
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_AND_B32_E32     3,  R_IMM(15), 3
    R4_V_MUL_LO_U32      3,  R_VSRC(3), 25
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 13
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 14

    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 0
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(0), 15
    R4_V_CMP_LT_U32_E32  R_IMM(15), 4
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_AND_B32_E32     4,  R_IMM(15), 4
    R4_V_MUL_LO_U32      4,  R_VSRC(4), 25
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(4), 14

.off_done_%1:
%endmacro

; 104 VGPRs, 64 SGPRs, 18432 B LDS (zero barriers!)
GFX1250_KERNEL_DESC 256, 96, LDS_BYTES, 104, 0, 0x80
times (256 - 64) db 0

    ; s2 = tgid, s3 = wave_id (0..7 = qh_local), v0 = lane_id (0..31)
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    ; Load kernargs
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_bf16, s[6:7]=q_rot, s[8:9]=k_pool, s[10:11]=v_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=attn_gate, s14=prefix_len, s15=M,
                                                    ; s16=is_full_attn, s17=q_heads_pg, s18=kv_heads_pg, s19=page_idx_mask
    R4_S_LOAD_B64        42, 0, 72                  ; s[42:43] = block_table_row
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> (m_block = s20, kv_h = s21)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, 2
.div_lp:
    R4_S_CMP_LT_U32      21, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 18
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; tok_base = s20 = m_block * 8; bounds check tok_base < M
    R4_S_LSHL_B32        20, 20, R_IMM(3)
    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; qh = s22 = kv_h * 8 + wave_id
    R4_S_LSHL_B32        22, 21, R_IMM(3)
    R4_S_ADD_CO_U32      22, 22, 3

    ; n_valid_toks = s23 = min(8, M - tok_base)
    R4_S_SUB_CO_U32      23, 15, 20
    R4_S_CMP_LT_U32      R_IMM(8), 23
    R4_S_CBRANCH_SCC0    .nvalid_ok
    R4_S_MOV_B32         23, R_IMM(8)
.nvalid_ok:

    ; Strides & constants
    R4_S_LSHL_B32        25, 18, R_IMM(7)           ; s25 = kv_stride = kv_heads_pg * 128
    R4_S_LSHL_B32        41, 18, R_IMM(11)          ; s41 = page_bytes = 16 * kv_stride
    R4_S_LSHL_B32        46, 18, R_IMM(10)          ; s46 = 8 * kv_stride
    R4_S_MOV_B32_LIT     26, 0x00007FFF
    R4_S_MOV_B32_LIT     27, 0xFFFF0000
    R4_S_MOV_B32_LIT     28, 0x07060302
    R4_S_MOV_B32_LIT     29, 0xFF800000

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1 = (lane ^ 16) * 4

    ; Causal & SWA sequence bounds for this 8-token block:
    ; q_pos_min = s47 = prefix_len + tok_base
    ; t_max_end = s49 = prefix_len + tok_base + n_valid_toks (= q_pos_max + 1)
    ; t_min_start_true = s48 = is_full ? 0 : max(0, q_pos_min + 1 - 2048)
    ; t_max_start_true = s51 = is_full ? 0 : max(0, t_max_end - 2048)
    R4_S_ADD_CO_U32      47, 14, 20                 ; s47 = q_pos_min
    R4_S_ADD_CO_U32      49, 47, 23                 ; s49 = t_max_end = q_pos_max + 1
    R4_S_MOV_B32         48, R_IMM(0)               ; s48 = t_min_start_true
    R4_S_MOV_B32         51, R_IMM(0)               ; s51 = t_max_start_true

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     30, 2048
    ; t_min_start_true = max(0, (q_pos_min + 1) - 2048)
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      30, 31
    R4_S_CBRANCH_SCC0    .chk_max_sw
    R4_S_SUB_CO_U32      48, 31, 30
.chk_max_sw:
    ; t_max_start_true = max(0, t_max_end - 2048)
    R4_S_CMP_LT_U32      30, 49
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      51, 49, 30
.win_done:
    R4_S_MOV_B32_LIT     30, 0xFFFFFFF0
    R4_S_AND_B32         24, 48, 30                 ; s24 = t_cur = t_min_start_true & ~15

    ; Initialize per-wave softmax & O accumulators
    R4_V_MOV_B32_E32     8, 29                      ; m = -inf
    R4_V_MOV_B32_E32     9, R_IMM(0)                ; l = 0.0f
    %assign _r 32
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Load Q[min(tok_base + (lane_row & 7), M - 1), qh, 0..63]
    ; Advance q_rot by qh * 256
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_SUB_CO_U32      31, 15, R_IMM(1)           ; s31 = M - 1
    R4_V_AND_B32_E32     14, R_IMM(7), 12           ; q_row (0..7)
    R4_V_ADD_NC_U32_E32  14, 20, 14                 ; tok = tok_base + q_row
    R4_V_MOV_B32_E32     15, 31                     ; M - 1
    R4_V_CMP_LT_U32_E32  31, 14                     ; vcc = (tok > M - 1)
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; tok_clamped
    R4_S_LSHL_B32        30, 17, R_IMM(8)           ; s30 = q_tok_stride = q_heads_pg * 256
    R4_V_MUL_LO_U32      14, R_VSRC(14), 30         ; tok_clamped * q_tok_stride
    R4_V_LSHLREV_B32_E32 15, R_IMM(6), 13           ; lane_half * 64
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
    ; Main Software-Pipelined 32-Token Paged Causal FlashAttention Loop
    ; ========================================================================
    LOOKUP_PAGED_TILE    pro

    R4_GLOBAL_LOAD_B128  72, 2, 8, 0
    R4_GLOBAL_LOAD_B128  76, 2, 8, 16
    R4_GLOBAL_LOAD_B128  88, 2, 8, 64
    R4_GLOBAL_LOAD_B128  92, 2, 8, 80

.tile_lp:
    R4_GLOBAL_LOAD_B128  96,  3, 8, 0
    R4_GLOBAL_LOAD_B128  100, 3, 8, 16
    R4_GLOBAL_LOAD_B128  80,  3, 8, 64
    R4_GLOBAL_LOAD_B128  84,  3, 8, 80

    times 4 dd 0x7e000000    ; v_nop. Protect PV input v64 on the loop edge.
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

    R4_S_WAIT_LOADCNT    2
    G1250_V_WMMA_F32_16X16X32_BF16 72, 96, 16, 72
    G1250_V_WMMA_F32_16X16X32_BF16 72, 80, 24, 72

    R4_GLOBAL_LOAD_B128  80, 4, 10, 32
    R4_GLOBAL_LOAD_B128  84, 4, 10, 48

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
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)           ; s31 = q_pos_min + 1
    R4_S_CMP_LT_U32      31, 30
    R4_S_CBRANCH_SCC0    .no_mask

.do_mask:
    ; Per-lane causal + SWA mask:
    ; v10 = v_qpos = q_pos_min + (lane_id & 7)
    ; v11 = v_tstart = is_full ? 0 : max(0, v_qpos + 1 - 2048)
    ; v14 = k_pos = t_cur + lane_half * 16 + j
    R4_V_AND_B32_E32     10, R_IMM(7), 0
    R4_V_ADD_NC_U32_E32  10, 47, 10                 ; v10 = v_qpos
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = v_tstart = 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mask_lp_prep
    R4_S_MOV_B32_LIT     30, 2048
    R4_V_ADD_NC_U32_E32  13, R_IMM(1), 10           ; v_qpos + 1
    R4_V_MOV_B32_E32     15, 30                     ; v15 = 2048
    R4_V_SUB_NC_U32_E32  15, R_VSRC(13), 15         ; (v_qpos + 1) - 2048
    R4_V_CMP_LT_U32_E32  30, 13                     ; vcc = (2048 < v_qpos + 1)
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 15         ; v11 = v_tstart

.mask_lp_prep:
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 13
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos
    R4_V_MOV_B32_E32     15, 29                     ; -inf
    %assign _j 0
    %rep 16
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14             ; vcc = (v_qpos < k_pos) -> causal mask!
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11             ; vcc = (k_pos < v_tstart) -> SWA mask!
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

    ; Pack P[0..15] -> P_packed[0..7] (v[64:71])
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12
    %assign _p 0
    %rep 8
    PACK_2TERM_BF16_PAIR (64 + _p), (64 + 2*_p), (64 + 2*_p + 1)
    %assign _p _p + 1
    %endrep

    ; Double-Buffered 2-Slot LDS V-Transpose + Pipelined PV_TILE 0..3
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5, 88, 0
    R4_DS_STORE_B128     5, 92, 16
    R4_DS_STORE_B128     5, 80, (V_SLOT_BYTES + 0)
    R4_DS_STORE_B128     5, 84, (V_SLOT_BYTES + 16)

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

    ; Advance t_cur += 32; if t_cur < t_max_end, lookup next paged tile & prefetch K0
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
    ; Zero-Barrier Intra-Wave Epilogue using Wave's Private 2304 B LDS:
    ; - Store O[0..7, 0..63] -> lds_wave_base + q_row*256 + d*4 (2048 B)
    ; - Store l[0..7] -> lds_wave_base + 2048 + q_row*4 (32 B)
    ; - Loop q_local = 0 .. n_valid_toks - 1:
    ; O /= l, Weightless O-RMSNorm, Sigmoid Gate, optional F32 + RNE BF16
    ; ========================================================================
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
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
    R4_DS_STORE_B32      15, 9, 2048
.skip_l_st:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0

    ; Load out_f32 (s[6:7]) from kernarg +0x40
    R4_S_LOAD_B64        6, 0, 64
    R4_S_WAIT_KMCNT      0

    ; Compute base pointers for (tok_base, qh):
    ; head_idx0 = tok_base * q_heads_pg + qh (s34)
    ; f32_tok_stride = q_heads_pg * 256 (s35)
    ; bf16_tok_stride = q_heads_pg * 128 (s36)
    R4_S_MUL_I32         34, 20, 17
    R4_S_ADD_CO_U32      34, 34, 22                 ; s34 = head_idx0
    R4_S_LSHL_B32        35, 17, R_IMM(8)           ; s35 = f32_tok_stride
    R4_S_LSHL_B32        36, 17, R_IMM(7)           ; s36 = bf16_tok_stride

    ; Advance attn_gate (s[12:13]) by head_idx0 * 256
    R4_S_LSHL_B32        30, 34, R_IMM(8)
    R4_S_ADD_CO_U32      12, 12, 30
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Advance out_bf16 (s[4:5]) by head_idx0 * 128
    R4_S_LSHL_B32        33, 34, R_IMM(7)
    R4_S_ADD_CO_U32      4,  4,  33
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; Check if out_f32 != 0 (s38 = has_f32); if so advance s[6:7] by head_idx0 * 256
    R4_S_OR_B32          38, 6, 7
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ep_init
    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

.ep_init:
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0            ; v1 = lane * 8 (F32 pair offset)
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 0            ; v16 = lane * 4 (BF16 pair offset)
    R4_V_ADD_NC_U32_E32  17, 31, 1                  ; v17 = lds_o_rd = lds_wave_base + lane*8
    R4_V_MOV_B32_E32     18, 31                     ; v18 = lds_l_rd = lds_wave_base
    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B             ; s25 = -log2(e)
    R4_S_MOV_B32         37, R_IMM(0)               ; s37 = q_local (0..n_valid_toks-1)

.ep_lp:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .ep_done

    R4_DS_LOAD_B64       4, 17, 0                   ; v4 = o[2*lane], v5 = o[2*lane+1]
    R4_DS_LOAD_B32       7, 18, 2048                ; v7 = l[q_local] (uniform across wave)
    R4_GLOBAL_LOAD_B64   8, 1, 12, 0                ; v8 = gate[2*lane], v9 = gate[2*lane+1]
    R4_S_WAIT_DSCNT      0

    ; O /= l
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7

    ; Weightless O-RMSNorm (d=64, eps=1e-5)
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

    ; Wait for attn_gate and apply Sigmoid(gate)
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

    ; Optional F32 output
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ep_bf16
    R4_GLOBAL_STORE_B32  1, 4, 6, 0
    R4_GLOBAL_STORE_B32  1, 5, 6, 4
    R4_S_ADD_CO_U32      6, 6, 35
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

.ep_bf16:
    ; RNE F32 -> BF16 pack & store
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  4, 26, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 4

    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 5
    R4_V_AND_B32_E32     15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  5, 26, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5

    R4_V_PERM_B32        4, R_VSRC(5), R_VSRC(4), 28
    R4_GLOBAL_STORE_B32  16, 4, 4, 0

    ; Advance LDS & global pointers to next token in 8-token block
    R4_V_ADD_NC_U32_E32  17, 32, 17                 ; lds_o_rd += 256
    R4_V_ADD_NC_U32_E32  18, R_IMM(4), 18           ; lds_l_rd += 4
    R4_S_ADD_CO_U32      12, 12, 35                 ; attn_gate += f32_tok_stride
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      4,  4,  36                 ; out_bf16 += bf16_tok_stride
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .ep_lp

.ep_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
