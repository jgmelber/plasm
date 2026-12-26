; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gqa_mixed_splitkv_fp8.asm
; Native GFX1250 HW FP8 WMMA (v_wmma_f32_16x16x64_fp8_fp8) Split-KV
; Mixed-Batch Ragged Paged FlashAttention GQA (n_splits = 1..8)
;
; 2x less HBM4 KV bandwidth (64B/head OCP FP8 E4M3 vs 128B/head BF16) +
; 2x fewer QK^T WMMAs (1x 16x16x64_fp8 vs 2x 16x16x32_bf16 per 16 keys)!
; Per-(token, kv_head) F32 k_scale & v_scale from [N_pages, n_kv, 16] table:
; - Q quantized on-the-fly per-row to FP8 E4M3 with q_scale (v24)
; - S[q, t] = (K_fp8 @ Q_fp8^T) * (q_scale[q] * k_scale[t])
; - Pv[q, t] = P[q, t] * v_scale[t], quantized per-row to FP8 with p_scale[q]
; - O[q, d] += (Pv_fp8 @ V_fp8) * p_scale[q]
; Pairs directly with k_cb_gqa_splitkv_merge_bf16.asm. ZERO S_BARRIER!
;
; Kernarg (112B, 16B aligned):
; +0x00: u64 O_part (f32[n_splits, M_total, q_heads_pg, 64])
; +0x08: u64 q_rot (f32[M_total, q_heads_pg, 64])
; +0x10: u64 k_pool (e4m3[N_pages, 16, kv_heads_pg, 64], 64B/head)
; +0x18: u64 v_pool (e4m3[N_pages, 16, kv_heads_pg, 64], 64B/head)
; +0x20: u64 ml_part (f32[n_splits, M_total, q_heads_pg, 2])
; +0x28: u32 max_pages_req
; +0x2C: u32 n_tiles
; +0x30: u32 is_full_attn
; +0x34: u32 q_heads_pg (16 TP8)
; +0x38: u32 kv_heads_pg (2 TP8)
; +0x3C: u32 page_idx_mask (0xFFFFFFFF)
; +0x40: u32 M_total (ragged batch size M)
; +0x44: u32 n_splits (1..8)
; +0x48: u64 block_table_ptr
; +0x50: u64 attn_tiles_ptr
; +0x58: u64 k_scale_pool (f32[N_pages, kv_heads_pg, 16])
; +0x60: u64 v_scale_pool (f32[N_pages, kv_heads_pg, 16])
; +0x68: u64 _pad
;
; Launch: block_x = 256, grid_x = (n_tiles * kv_heads_pg * n_splits) * 256, lds_bytes = 17408
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro R4_S_CSELECT_B32 3           ; sdst, ssrc0 (SCC==1), ssrc1 (SCC==0) (op=0x30)
    dd (0x98000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%define V_ROW_STRIDE    68                          ; 64B FP8 + 4B bank-pad
%define V_WAVE_STRIDE   (32 * V_ROW_STRIDE)         ; 2176 B/wave (>= 2112 B epilogue!)
%define LDS_BYTES       (8 * V_WAVE_STRIDE)         ; 17408 B total (zero barriers!)
%macro WMMA_ZERO 3
    dd (0xCC6A0000 | (%1))
    dd (0x1A000000 | ((256+(%2))) | ((256+(%3))<<9))
%endmacro
%macro X16 2
    dd 0xd65c0000 | (%1)
    dd (256+(%2)) | (76<<9) | (77<<18)
%endmacro
%macro PK_MUL 3
    dd 0xcc284000 | (%1)
    dd 0x1a000000 | (256+(%2)) | ((256+(%3))<<9)
%endmacro
%macro PK_BCAST_MUL 3
    dd 0xcc284000 | (%1)
    dd 0x12000000 | (256+(%2)) | ((256+(%3))<<9)
%endmacro
%macro PK_SUB11 2
    dd 0xcc295200 | (%1)
    dd 0x5a000000 | (256+(%2)) | (266<<9)
%endmacro
%macro PK_FMA10 2
    dd 0xcc1f4000 | (%1)
    dd 0x10000000 | 266 | ((256+(%2))<<9) | ((256+(%1))<<18)
%endmacro
%macro MAX3 4
    dd 0xd62a0000 | (%1)
    dd (256+(%2)) | ((256+(%3))<<9) | ((256+(%4))<<18)
%endmacro

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro PV_LOAD_DT 1 ; d_off (0, 16, 32, or 48)
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (88 + _k), 6, ((%1) + _k * V_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    R4_DS_LOAD_B32       (96 + _k), 6, ((%1) + (8 + _k) * V_ROW_STRIDE)
    %assign _k _k + 1
    %endrep
%endmacro

%macro PV_PERM_WMMA 0
    ; Pack 16 keys (v[88..103]) -> 4 FP8 dwords (v[80..83]) using v7 & s28=0x05040100
    R4_V_PERM_B32        14, R_VSRC(89), R_VSRC(88), R_VSRC(7)
    R4_V_PERM_B32        15, R_VSRC(91), R_VSRC(90), R_VSRC(7)
    R4_V_PERM_B32        80, R_VSRC(15), R_VSRC(14), 28

    R4_V_PERM_B32        14, R_VSRC(93), R_VSRC(92), R_VSRC(7)
    R4_V_PERM_B32        15, R_VSRC(95), R_VSRC(94), R_VSRC(7)
    R4_V_PERM_B32        81, R_VSRC(15), R_VSRC(14), 28

    R4_V_PERM_B32        14, R_VSRC(97), R_VSRC(96), R_VSRC(7)
    R4_V_PERM_B32        15, R_VSRC(99), R_VSRC(98), R_VSRC(7)
    R4_V_PERM_B32        82, R_VSRC(15), R_VSRC(14), 28

    R4_V_PERM_B32        14, R_VSRC(101), R_VSRC(100), R_VSRC(7)
    R4_V_PERM_B32        15, R_VSRC(103), R_VSRC(102), R_VSRC(7)
    R4_V_PERM_B32        83, R_VSRC(15),  R_VSRC(14),  28

    ; Pull k=16..31 from lane_half=1 into v[84:87] of lane_half=0
    R4_DS_BPERMUTE_B32   84, 1, 80
    R4_DS_BPERMUTE_B32   85, 1, 81
    R4_DS_BPERMUTE_B32   86, 1, 82
    R4_DS_BPERMUTE_B32   87, 1, 83

    R4_S_WAIT_DSCNT 0
    WMMA_ZERO 72,64,80
    dd 0x7e000000       ; v_nop. Separate the FP8 WMMA result from its first VALU read.
%endmacro

%macro PV_ACC 1 ; o_vbase (32, 40, 48, or 56)
    ; O_acc[o_vbase + q] += p_scale[q] * O_tile[72 + q] (s[32:39] = p_scale[0..7])
    %assign _q 0
    %rep 8
    R4_V_FMAC_F32_E32    ((%1) + _q), (32 + _q), (72 + _q)
    %assign _q _q + 1
    %endrep
%endmacro

; Lookup (p0_byte_off=s44, p1_byte_off=s45, p0_scale_off=s46, p1_scale_off=s50)
; and compute paged K0(v2), K1(v3), V(v4), scale(v25) offsets for 32-tok tile
; starting at t_cur (s24), clamped to my_t_end (s49).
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
    ; Clamp RADIX_NULL (0xFFFFFFFF) -> 0 before page_id * stride / XOR 0x80000000
    R4_S_CMP_EQ_U32      44, R_NEG(1)
    R4_S_CSELECT_B32     44, R_IMM(0), 44
    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CSELECT_B32     45, R_IMM(0), 45
    R4_S_MUL_I32         46, 44, 25                 ; s46 = p0_scale_off = phys_p0 * (n_kv * 64)
    R4_S_MUL_I32         50, 45, 25                 ; s50 = p1_scale_off = phys_p1 * (n_kv * 64)
    R4_S_MUL_I32         44, 44, 41                 ; s44 = p0_byte_off = phys_p0 * page_bytes
    R4_S_MUL_I32         45, 45, 41                 ; s45 = p1_byte_off = phys_p1 * page_bytes
    ; Bias-cancel bit 31 for signed 32-bit GLOBAL_LOAD vaddr (paired with +0x80000000 on k_pool/v_pool)
    R4_S_MOV_B32_LIT     30, 0x80000000
    R4_S_XOR_B32         44, 44, 30
    R4_S_XOR_B32         45, 45, 30

    R4_S_SUB_CO_U32      30, 49, 24                 ; rem = my_t_end - t_cur
    R4_S_CMP_LT_U32      30, R_IMM(32)
    R4_S_CBRANCH_SCC1    .partial_off_%1

    ; Fast full-tile paged offsets:
    ; K0 (v2) = p0_byte_off + lane_row * kv_stride + lane_half * 32
    ; K1 (v3) = p1_byte_off + lane_row * kv_stride + lane_half * 32
    ; V (v4) = (lane < 16 ? p0_byte_off : p1_byte_off) + lane_row * kv_stride
    ; sc (v25)= (lane < 16 ? p0_scale_off : p1_scale_off) + lane_row * 4
    R4_V_MUL_LO_U32      14, R_VSRC(12), 25         ; v14 = lane_row * kv_stride
    R4_V_LSHLREV_B32_E32 15, R_IMM(5), 13           ; v15 = lane_half * 32
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15         ; v15 = lane_row * kv_stride + lane_half * 32
    R4_V_ADD_NC_U32_E32  2,  44, 15                 ; v2 = K0 offset
    R4_V_ADD_NC_U32_E32  3,  45, 15                 ; v3 = K1 offset

    R4_V_CMP_LT_U32_E32  R_IMM(15), 0               ; vcc = (15 < lane) => lane >= 16
    R4_V_MOV_B32_E32     15, 44
    R4_V_MOV_B32_E32     11, 45
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(14), 15         ; v4 = V offset

    R4_V_MOV_B32_E32     15, 46
    R4_V_MOV_B32_E32     11, 50
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11         ; v15 = p0/p1 scale_off
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12           ; v14 = lane_row * 4
    R4_V_ADD_NC_U32_E32  25, R_VSRC(14), 15         ; v25 = scale offset
    R4_S_BRANCH          .off_done_%1

.partial_off_%1:
    R4_S_SUB_CO_U32      31, 30, R_IMM(1)           ; s31 = max_k = rem - 1
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 13           ; v10 = lane_half * 32

    ; K0: k0_idx = min(lane_row, max_k) -> always < 16 (in p0)
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 12
    R4_V_CNDMASK_B32_E32 2,  R_VSRC(12), 15
    R4_V_MUL_LO_U32      2,  R_VSRC(2), 25
    R4_V_ADD_NC_U32_E32  2,  R_VSRC(2), 10
    R4_V_ADD_NC_U32_E32  2,  44, 2

    ; K1: k1_idx = min(16 + lane_row, max_k)
    R4_V_ADD_NC_U32_E32  3,  R_IMM(16), 12
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 3
    R4_V_CNDMASK_B32_E32 3,  R_VSRC(3), 15
    R4_V_CMP_LT_U32_E32  R_IMM(15), 3
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_AND_B32_E32     3,  R_IMM(15), 3
    R4_V_MUL_LO_U32      3,  R_VSRC(3), 25
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 10
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 14

    ; V & scale: v_idx = min(lane, max_k)
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 0
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(0), 15          ; v4 = v_idx (0..31)
    R4_V_CMP_LT_U32_E32  R_IMM(15), 4               ; vcc = (v_idx >= 16)
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; v14 = p0/p1 byte_off
    R4_V_MOV_B32_E32     10, 46
    R4_V_MOV_B32_E32     11, 50
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 11         ; v10 = p0/p1 scale_off
    R4_V_AND_B32_E32     4,  R_IMM(15), 4           ; v4 = v_idx & 15
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 4
    R4_V_ADD_NC_U32_E32  25, R_VSRC(25), 10         ; v25 = scale offset
    R4_V_MUL_LO_U32      4,  R_VSRC(4), 25
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(4), 14          ; v4 = V offset

.off_done_%1:
%endmacro

; 112 VGPRs, 17408 B LDS (zero barriers!)
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 112, 0, 0x80
times (256 - 64) db 0

    ; s2 = tgid, s3 = wave_id (0..7 = qh_local), v0 = lane_id (0..31)
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    ; Load kernargs (112B)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=q_rot, s[8:9]=k_pool, s[10:11]=v_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=ml_part, s14=max_pages_req, s15=n_tiles,
                                                    ; s16=is_full_attn, s17=q_heads_pg, s18=kv_heads_pg, s19=page_idx_mask
    R4_S_LOAD_B64        60, 0, 64                  ; s60=M_total, s61=n_splits (0 = fused single-split BF16!)
    R4_S_LOAD_B64        42, 0, 72                  ; s[42:43] = block_table_ptr
    R4_S_LOAD_B64        52, 0, 80                  ; s[52:53] = attn_tiles_ptr
    R4_S_LOAD_B128       64, 0, 88                  ; s[64:65]=k_scale_pool, s[66:67]=v_scale_pool
    R4_S_WAIT_KMCNT      0

    ; Fused single-split direct BF16 mode when n_splits == 0:
    ; s68 = 1 (fused), s61 = 1 (n_splits=1), s[4:5] = out_bf16, s[12:13] = attn_gate!
    R4_S_MOV_B32         68, R_IMM(0)
    R4_S_CMP_EQ_U32      61, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ns_nonzero
    R4_S_MOV_B32         68, R_IMM(1)
    R4_S_MOV_B32         61, R_IMM(1)
.ns_nonzero:

    ; Decompose tgid (s2) -> (split_idx = s62, kv_h = s21, tile_idx = s20)
    ; Fast-path power-of-2 n_splits (1,2,4,8,16,32,64) & kv_heads_pg (2,4) — ZERO subtraction loops!
    R4_S_SUB_CO_U32      30, 61, R_IMM(1)
    R4_S_AND_B32         31, 61, 30
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .div_sp_slow
    R4_S_MOV_B32         31, R_IMM(0)
    R4_S_MOV_B32         21, 61
.sp_log_lp:
    R4_S_CMP_GE_U32      21, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sp_log_done
    R4_S_LSHR_B32        21, 21, R_IMM(1)
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_BRANCH          .sp_log_lp
.sp_log_done:
    R4_S_LSHR_B32        21, 2, 31                  ; q = tgid >> log2(n_splits)
    R4_S_AND_B32         62, 2, 30                  ; split_idx = tgid & (n_splits - 1)
    R4_S_BRANCH          .div_sp_done
.div_sp_slow:
    R4_S_MOV_B32         21, R_IMM(0)
    R4_S_MOV_B32         62, 2
    R4_S_LSHL_B32        30, 61, R_IMM(4)           ; 16 * n_splits
.div_sp_lp16:
    R4_S_CMP_LT_U32      62, 30
    R4_S_CBRANCH_SCC1    .div_sp_lp
    R4_S_SUB_CO_U32      62, 62, 30
    R4_S_ADD_CO_U32      21, 21, R_IMM(16)
    R4_S_BRANCH          .div_sp_lp16
.div_sp_lp:
    R4_S_CMP_LT_U32      62, 61
    R4_S_CBRANCH_SCC1    .div_sp_done
    R4_S_SUB_CO_U32      62, 62, 61
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_BRANCH          .div_sp_lp
.div_sp_done:
    ; Fast-path kv_heads_pg == 4 (TP4) or 2 (TP8)
    R4_S_CMP_EQ_U32      18, R_IMM(4)
    R4_S_CBRANCH_SCC0    .chk_kv2
    R4_S_LSHR_B32        20, 21, R_IMM(2)
    R4_S_AND_B32         21, 21, R_IMM(3)
    R4_S_BRANCH          .div_done
.chk_kv2:
    R4_S_CMP_EQ_U32      18, R_IMM(2)
    R4_S_CBRANCH_SCC0    .div_kv_slow
    R4_S_LSHR_B32        20, 21, R_IMM(1)
    R4_S_AND_B32         21, 21, R_IMM(1)
    R4_S_BRANCH          .div_done
.div_kv_slow:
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
    ; s56 = tok_offset, s57 = seq_pos, s58 = req_slot, s59 = tile_m (1..8)
    R4_S_LSHL_B32        30, 20, R_IMM(4)
    R4_S_ADD_CO_U32      52, 52, 30
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_LOAD_B128       56, 52, 0
    R4_S_WAIT_KMCNT      0

    ; Advance block_table_ptr (s[42:43]) to req_slot's row
    R4_S_MUL_I32         30, 58, 14
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_ADD_CO_U32      42, 42, 30
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    R4_S_MOV_B32         20, 56                     ; tok_base
    R4_S_MOV_B32         23, 59                     ; n_valid_toks (tile_m)
    R4_S_MOV_B32         47, 57                     ; q_pos_min
    R4_S_ADD_CO_U32      49, 47, 23                 ; t_max_end = seq_pos + tile_m

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tile_m_ok
    R4_S_ENDPGM
.tile_m_ok:

    ; qh = s22 = kv_h * 8 + wave_id
    R4_S_LSHL_B32        22, 21, R_IMM(3)
    R4_S_ADD_CO_U32      22, 22, 3

    ; FP8 KV strides & constants
    R4_S_LSHL_B32        25, 18, R_IMM(6)           ; s25 = kv_stride = kv_heads_pg * 64 (also scale_page_stride!)
    R4_S_LSHL_B32        41, 18, R_IMM(10)          ; s41 = page_bytes = 16 * kv_stride (2048B for TP8)
    R4_S_MOV_B32_LIT     26, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     27, 0x3B14F209             ; 1.0f / 440.0f
    R4_S_MOV_B32_LIT     28, 0x05040100             ; perm sel: combine two u16 pairs
    R4_S_MOV_B32_LIT     29, 0xFF800000             ; -inf
    R4_S_MOV_B32_LIT     63, 0x7FFFFFFF             ; abs mask

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half (0..1)
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1 = (lane ^ 16) * 4
    R4_V_LSHLREV_B32_E32 28, R_IMM(5), 13           ; v28 = lane_half * 32 (bperm base for k/v scales)

    ; SWA window=2048 lower bounds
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
    ; Fast-path power-of-2 n_splits (0 subtraction trips even at 1M context!)
    R4_S_SUB_CO_U32      34, 61, R_IMM(1)
    R4_S_AND_B32         35, 61, 34
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .div_ch_slow
    R4_S_MOV_B32         35, R_IMM(0)
    R4_S_MOV_B32         31, 61
.ch_log_lp:
    R4_S_CMP_GE_U32      31, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ch_log_done
    R4_S_LSHR_B32        31, 31, R_IMM(1)
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)
    R4_S_BRANCH          .ch_log_lp
.ch_log_done:
    R4_S_LSHR_B32        31, 30, 35
    R4_S_BRANCH          .div_ch_done
.div_ch_slow:
    R4_S_MOV_B32         31, R_IMM(0)
    R4_S_LSHL_B32        34, 61, R_IMM(4)
.div_ch_lp16:
    R4_S_CMP_LT_U32      30, 34
    R4_S_CBRANCH_SCC1    .div_ch_lp
    R4_S_SUB_CO_U32      30, 30, 34
    R4_S_ADD_CO_U32      31, 31, R_IMM(16)
    R4_S_BRANCH          .div_ch_lp16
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
    R4_V_MOV_B32_E32     4, 29                      ; -inf
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; 0.0f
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

    ; Initialize per-wave softmax & O accumulators (m = -1e30f for NaN-free empty-row safety!)
    R4_V_MOV_B32_LIT     8, 0xF149F2CA              ; m = -1e30f
    R4_V_MOV_B32_E32     9, R_IMM(0)                ; l = 0.0f
    %assign _r 32
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Load Q[tok_base + min(lane_row & 7, n_valid_toks - 1), qh, lane_half*32 + 0..31]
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
    R4_V_LSHLREV_B32_E32 15, R_IMM(7), 13           ; lane_half * 128 (32 F32s)
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15

    R4_GLOBAL_LOAD_B128  64, 14, 6, 0
    R4_GLOBAL_LOAD_B128  68, 14, 6, 16
    R4_GLOBAL_LOAD_B128  88, 14, 6, 32
    R4_GLOBAL_LOAD_B128  92, 14, 6, 48
    R4_GLOBAL_LOAD_B128  96, 14, 6, 64
    R4_GLOBAL_LOAD_B128  100, 14, 6, 80
    R4_GLOBAL_LOAD_B128  104, 14, 6, 96
    R4_GLOBAL_LOAD_B128  108, 14, 6, 112

    ; Advance k_pool, v_pool, k_scale_pool, v_scale_pool once by kv_h * 64
    R4_S_LSHL_B32        30, 21, R_IMM(6)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      64, 64, 30
    R4_S_ADD_CO_CI_U32   65, 65, R_IMM(0)
    R4_S_ADD_CO_U32      66, 66, 30
    R4_S_ADD_CO_CI_U32   67, 67, R_IMM(0)
    ; Bias k_pool/v_pool by +2 GiB so signed 32-bit vaddr XOR 0x80000000 covers [0..4 GiB)
    R4_S_MOV_B32_LIT     30, 0x80000000
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Precompute per-wave LDS V-transpose addresses (2176 B/wave, zero bank conflicts!)
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    R4_S_MUL_I32         30, 3, 30                  ; s30 = wave_base
    R4_S_MOV_B32_LIT     31, V_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(0), 31
    R4_V_ADD_NC_U32_E32  5, 30, 5                   ; v5 = lds_wr = wave_base + lane * 68

    R4_S_MOV_B32_LIT     31, (16 * V_ROW_STRIDE)
    R4_V_MUL_LO_U32      6, R_VSRC(13), 31
    R4_V_ADD_NC_U32_E32  6, 30, 6
    R4_V_AND_B32_E32     15, R_IMM(12), 12          ; (lane_row & 12) = dword byte offset (0,4,8,12)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 15           ; v6 = lds_rd

    ; v7 = perm_sel_lo = 0x00000400 + (lane_row & 3) * 0x00000101
    R4_V_AND_B32_E32     7, R_IMM(3), 12
    R4_S_MOV_B32_LIT     31, 0x00000101
    R4_V_MUL_LO_U32      7, R_VSRC(7), 31
    R4_S_MOV_B32_LIT     31, 0x00000400
    R4_V_ADD_NC_U32_E32  7, 31, 7

    R4_S_MOV_B32_LIT     40, 0x3E38AA3B             ; (1/sqrt(64)) * log2(e)
    ; Overlap block table with Q. Wait all Q loads before quantizing.
    LOOKUP_PAGED_TILE    pro
    R4_S_WAIT_LOADCNT    0
    ; K occupies v72:87, scales v26:27. Q uses v64:71 and v88:111.
    R4_GLOBAL_LOAD_B128  72, 2, 8, 0
    R4_GLOBAL_LOAD_B128  76, 2, 8, 16

    ; Issue K1 (2 loads) + k_scale (1 load) + v_scale (1 load)
    R4_GLOBAL_LOAD_B128  80, 3, 8, 0
    R4_GLOBAL_LOAD_B128  84, 3, 8, 16
    R4_GLOBAL_LOAD_B32   26, 25, 64, 0              ; v26 = k_scale[0..31]
    R4_GLOBAL_LOAD_B32   27, 25, 66, 0              ; v27 = v_scale[0..31]

    ; Scale Q by log2(e)/sqrt(64) and compute per-row amax across all 64 dims
    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _qi 64
    %rep 32
    R4_V_MUL_F32_E32     _qi, 40, _qi
    R4_V_AND_B32_E32     15, 63, _qi
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    %assign _qi _qi + 1
    %if _qi = 72
    %assign _qi 88
    %endif
    %endrep

    R4_DS_BPERMUTE_B32   15, 1, 14
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15         ; v14 = q_amax

    ; v24 = q_scale = (q_amax == 0) ? 1.0f : q_amax / 440.0f
    ; v15 = inv_q_scale = (q_amax == 0) ? 1.0f : 440.0f / q_amax
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_MUL_F32_E32     24, 27, 14
    R4_V_MOV_B32_E32     11, R_F1
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 11         ; v24 = q_scale
    R4_V_RCP_F32_E32     15, R_VSRC(14)
    R4_V_MUL_F32_E32     15, 26, 15
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11         ; v15 = inv_q_scale

    ; Quantize Q -> FP8 E4M3 in v[16:23] (8 VGPRs!)
    %assign _p 0
    %rep 8
    %assign _qreg 64 + 4*_p
    %if _p >= 2
    %assign _qreg _qreg + 16
    %endif
    R4_V_MUL_F32_E32     (_qreg + 0), R_VSRC(_qreg + 0), 15
    R4_V_MUL_F32_E32     (_qreg + 1), R_VSRC(_qreg + 1), 15
    R4_V_MUL_F32_E32     (_qreg + 2), R_VSRC(_qreg + 2), 15
    R4_V_MUL_F32_E32     (_qreg + 3), R_VSRC(_qreg + 3), 15
    G1250_V_CVT_PK_FP8_F32_LO (16 + _p), (_qreg + 0), (_qreg + 1)
    G1250_V_CVT_PK_FP8_F32_HI (16 + _p), (_qreg + 2), (_qreg + 3)
    %assign _p _p + 1
    %endrep

    ; ========================================================================
    ; Main Software-Pipelined 32-Token Paged FP8 WMMA FlashAttention Loop
    ; ========================================================================
.tile_lp:
    ; Wait for K0 (4 loads remain: K1*2 + k_scale + v_scale)
    R4_S_WAIT_LOADCNT    4
    WMMA_ZERO 64,72,16

    ; Issue ALL 4 V loads (64 FP8 dims = 4 GLOBAL_LOAD_B128s -> 2x less than BF16!)
    R4_GLOBAL_LOAD_B128  96,  4, 10, 0
    R4_GLOBAL_LOAD_B128  100, 4, 10, 16
    R4_GLOBAL_LOAD_B128  72,  4, 10, 32
    R4_GLOBAL_LOAD_B128  76,  4, 10, 48

    ; Wait for K1 + k_scale + v_scale (4 V loads remain)
    R4_S_WAIT_LOADCNT    4
    WMMA_ZERO 88,80,16

    ; Multiply S0 (v[64..71]) by q_scale (v24) * k_scale[8*lane_half + 0..7]
    R4_V_MOV_B32_E32     14, R_VSRC(28)
    %assign _r 0
    %rep 8
    R4_DS_BPERMUTE_B32   (80 + _r), 14, 26
    %if _r < 7
    R4_V_ADD_NC_U32_E32  14, R_IMM(4), 14
    %endif
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (80 + _r), R_VSRC(24), (80 + _r)
    R4_V_MUL_F32_E32     (64 + _r), R_VSRC(64 + _r), (80 + _r)
    %assign _r _r + 1
    %endrep

    ; Multiply S1 (v[88..95]) by q_scale (v24) * k_scale[16 + 8*lane_half + 0..7]
    R4_V_ADD_NC_U32_E32  14, R_IMM(64), 28
    %assign _r 0
    %rep 8
    R4_DS_BPERMUTE_B32   (80 + _r), 14, 26
    %if _r < 7
    R4_V_ADD_NC_U32_E32  14, R_IMM(4), 14
    %endif
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (80 + _r), R_VSRC(24), (80 + _r)
    R4_V_MUL_F32_E32     (88 + _r), R_VSRC(88 + _r), (80 + _r)
    %assign _r _r + 1
    %endrep

    ; Fast interior tile check: skip mask iff t_cur >= t_max_start_true AND t_cur + 32 <= q_pos_min + 1
    R4_S_CMP_LT_U32      24, 51
    R4_S_CBRANCH_SCC1    .do_mask
    R4_S_ADD_CO_U32      30, 24, R_IMM(32)
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      31, 30
    R4_S_CBRANCH_SCC0    .no_mask

.do_mask:
    R4_V_AND_B32_E32     10, R_IMM(7), 0
    R4_V_ADD_NC_U32_E32  10, 47, 10                 ; v10 = v_qpos
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = v_tstart = 0
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mask_lp_prep
    R4_S_MOV_B32_LIT     30, 2048
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 10
    R4_V_MOV_B32_E32     15, 30
    R4_V_SUB_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_CMP_LT_U32_E32  30, 14
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 15

.mask_lp_prep:
    ; S0 (v[64..71]) has k_pos = t_cur + 8*lane_half + 0..7
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 13
    R4_V_ADD_NC_U32_E32  14, 24, 14                 ; v14 = k_pos0
    R4_V_MOV_B32_E32     15, 29                     ; -inf
    %assign _j 0
    %rep 8
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    R4_V_CNDMASK_B32_E32 (64 + _j), R_VSRC(64 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
    ; S1 (v[88..95]) has k_pos = t_cur + 16 + 8*lane_half + 0..7
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14           ; v14 = k_pos0 + 16
    %assign _j 0
    %rep 8
    R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
    R4_V_CNDMASK_B32_E32 (88 + _j), R_VSRC(88 + _j), 15
    R4_V_CMP_LT_U32_E32  R_VSRC(14), 11
    R4_V_CNDMASK_B32_E32 (88 + _j), R_VSRC(88 + _j), 15
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
    %assign _j _j + 1
    %endrep
.no_mask:

    ; Online Softmax across all 32 keys (S0 in v[64..71], S1 in v[88..95])
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(88), 89
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(90), 91
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(92), 93
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(94), 95
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11          ; v11 = m_new

    R4_V_SUB_F32_E32     10, R_VSRC(8), 11
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = alpha
    R4_V_MOV_B32_E32     8,  R_VSRC(11)             ; m = m_new

    %assign _j 0
    %rep 8
    R4_V_SUB_F32_E32     (64 + _j), R_VSRC(64 + _j), 11
    R4_V_SUB_F32_E32     (88 + _j), R_VSRC(88 + _j), 11
    %assign _j _j + 1
    %endrep

    ; Read alpha[0..7] -> s[32:39] and rescale O_acc interleaved with exp2
    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q
    %assign _q _q + 1
    %endrep

    %assign _q 0
    %rep 8
    R4_V_EXP_F32_E32     (64 + _q), R_VSRC(64 + _q)
    R4_V_MUL_F32_E32     (32 + _q), (32 + _q), (32 + _q)
    R4_V_MUL_F32_E32     (40 + _q), (32 + _q), (40 + _q)
    R4_V_EXP_F32_E32     (88 + _q), R_VSRC(88 + _q)
    R4_V_MUL_F32_E32     (48 + _q), (32 + _q), (48 + _q)
    R4_V_MUL_F32_E32     (56 + _q), (32 + _q), (56 + _q)
    %assign _q _q + 1
    %endrep

    ; Sum P (unscaled!) -> update l = l * alpha + l_tile
    R4_V_ADD_F32_E32     14, R_VSRC(64), 65
    R4_V_ADD_F32_E32     15, R_VSRC(66), 67
    R4_V_ADD_F32_E32     11, R_VSRC(68), 69
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     15, R_VSRC(70), 71
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_ADD_F32_E32     14, R_VSRC(14), 11

    R4_V_ADD_F32_E32     15, R_VSRC(88), 89
    R4_V_ADD_F32_E32     11, R_VSRC(90), 91
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(92), 93
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(94), 95
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(14), 15

    R4_DS_BPERMUTE_B32   15, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         9,  R_VSRC(9), R_VSRC(10), R_VSRC(11)

    ; Fold per-token v_scale (v27) into P0 (v[64..71]) and P1 (v[88..95])!
    R4_V_MOV_B32_E32     14, R_VSRC(28)
    %assign _r 0
    %rep 8
    R4_DS_BPERMUTE_B32   (80 + _r), 14, 27
    %if _r < 7
    R4_V_ADD_NC_U32_E32  14, R_IMM(4), 14
    %endif
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (64 + _r), R_VSRC(64 + _r), (80 + _r)
    %assign _r _r + 1
    %endrep

    R4_V_ADD_NC_U32_E32  14, R_IMM(64), 28
    %assign _r 0
    %rep 8
    R4_DS_BPERMUTE_B32   (80 + _r), 14, 27
    %if _r < 7
    R4_V_ADD_NC_U32_E32  14, R_IMM(4), 14
    %endif
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (88 + _r), R_VSRC(88 + _r), (80 + _r)
    %assign _r _r + 1
    %endrep

    ; Compute per-row pv_max across all 32 keys (Pv >= 0 always!) -> p_scale[0..7] in s[32:39]
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(88), 89
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(90), 91
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(92), 93
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(94), 95
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14         ; v11 = pv_max

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_V_MUL_F32_E32     10, 27, 11
    R4_V_MOV_B32_E32     15, R_F1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15         ; v10 = p_scale
    R4_V_RCP_F32_E32     14, R_VSRC(11)
    R4_V_MUL_F32_E32     14, 26, 14
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; v14 = inv_p_scale
    ; A positive, tiny pv_max can make 440 * rcp(pv_max) overflow.
    ; Only for +inf, choose reciprocal normal powers of two. The largest
    ; scaled input is then about 110. Keep the existing zero case intact.
    R4_V_CMP_NE_U32_E32  255, 14
    dd 0x7F800000                                   ; +inf
    R4_V_CNDMASK_B32_E32 14, 255, 14
    dd 0x7E800000                                   ; 2^126
    R4_V_CNDMASK_B32_E32 10, 255, 10
    dd 0x00800000                                   ; 2^-126

    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q      ; s[32:39] = p_scale[0..7]
    %assign _q _q + 1
    %endrep

    ; Quantize Pv -> FP8 E4M3 in v[64:71] (lane_half=0 holds all 32 keys, lane_half=1 zeroed!)
    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (64 + _r), R_VSRC(64 + _r), 14
    R4_V_MUL_F32_E32     (88 + _r), R_VSRC(88 + _r), 14
    %assign _r _r + 1
    %endrep

    G1250_V_CVT_PK_FP8_F32_LO 64, 64, 65
    G1250_V_CVT_PK_FP8_F32_HI 64, 66, 67
    G1250_V_CVT_PK_FP8_F32_LO 65, 68, 69
    G1250_V_CVT_PK_FP8_F32_HI 65, 70, 71

    G1250_V_CVT_PK_FP8_F32_LO 68, 88, 89
    G1250_V_CVT_PK_FP8_F32_HI 68, 90, 91
    G1250_V_CVT_PK_FP8_F32_LO 69, 92, 93
    G1250_V_CVT_PK_FP8_F32_HI 69, 94, 95

    R4_DS_BPERMUTE_B32   66, 1, 64                  ; k=8..11 into lane_half=0
    R4_DS_BPERMUTE_B32   67, 1, 65                  ; k=12..15
    R4_DS_BPERMUTE_B32   70, 1, 68                  ; k=24..27
    R4_DS_BPERMUTE_B32   71, 1, 69                  ; k=28..31
    R4_S_WAIT_DSCNT      0

    ; Zero v[64:71] in lane_half=1 (K=32..63 of 16x16x64 FP8 WMMA = 0)
    R4_V_CMP_LT_U32_E32  R_IMM(15), 0               ; vcc = (lane >= 16)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    %assign _r 64
    %rep 8
    R4_V_CNDMASK_B32_E32 _r, R_VSRC(_r), 15
    %assign _r _r + 1
    %endrep

    ; Store all 32 V tokens (2048 B) into wave's private LDS (2176 B, zero barriers!)
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5, 96,  0
    R4_DS_STORE_B128     5, 100, 16
    R4_DS_STORE_B128     5, 72,  32
    R4_DS_STORE_B128     5, 76,  48
    R4_S_WAIT_DSCNT      0

    ; Pipelined 4 d-tiles: overlap next PV_LOAD_DT between WMMA and FMAC (hides WMMA RAW + LDS latency!)
    PV_LOAD_DT           0
    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA
    PV_LOAD_DT           16
    PV_ACC               32

    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA
    PV_LOAD_DT           32
    PV_ACC               40

    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA
    PV_LOAD_DT           48
    PV_ACC               48

    R4_S_WAIT_DSCNT      0
    PV_PERM_WMMA
    ; Advance t_cur += 32; overlap LOOKUP_PAGED_TILE with dt=3 WMMA before PV_ACC 56!
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC0    .last_od3

    LOOKUP_PAGED_TILE    nxt
    PV_ACC               56
    R4_GLOBAL_LOAD_B128  72, 2, 8, 0
    R4_GLOBAL_LOAD_B128  76, 2, 8, 16
    ; Issue K1 (2 loads) + k_scale (1 load) + v_scale (1 load)
    R4_GLOBAL_LOAD_B128  80, 3, 8, 0
    R4_GLOBAL_LOAD_B128  84, 3, 8, 16
    R4_GLOBAL_LOAD_B32   26, 25, 64, 0              ; v26 = k_scale[0..31]
    R4_GLOBAL_LOAD_B32   27, 25, 66, 0              ; v27 = v_scale[0..31]

    R4_S_BRANCH          .tile_lp

.last_od3:
    R4_S_NOP             7
    PV_ACC               56

.loop_done:
    ; ========================================================================
    ; Non-fused complete tile only. Each of lanes 0..15 already owns
    ; O[q][lane + 16*d] in v[32 + 8*d + q]. Lanes 0..7 own m and l.
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .generic_ep
    R4_S_CMP_EQ_U32      23, R_IMM(8)
    R4_S_CBRANCH_SCC0    .generic_ep
    R4_S_MUL_I32         34, 62, 60
    R4_S_ADD_CO_U32      34, 34, 20
    R4_S_MUL_I32         34, 34, 17
    R4_S_ADD_CO_U32      34, 34, 22
    R4_S_LSHL_B32        30, 34, R_IMM(8)
    R4_S_ADD_CO_U32      4,  4,  30
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_LSHL_B32        33, 34, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        35, 17, R_IMM(8)
    R4_S_LSHL_B32        36, 17, R_IMM(3)
    R4_V_MUL_LO_U32      2, R_VSRC(0), 36
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 0
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x0000ffff
    %assign _q 0
    %rep 8
    R4_GLOBAL_STORE_B32  (16 + _q), (32 + _q), 4, 0
    R4_GLOBAL_STORE_B32  (16 + _q), (40 + _q), 4, 64
    R4_GLOBAL_STORE_B32  (16 + _q), (48 + _q), 4, 128
    R4_GLOBAL_STORE_B32  (16 + _q), (56 + _q), 4, 192
    %if _q < 7
    R4_V_ADD_NC_U32_E32  (17 + _q), 35, (16 + _q)
    %endif
    %assign _q _q + 1
    %endrep
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x000000ff
    R4_GLOBAL_STORE_B32  2, 8, 12, 0
    R4_GLOBAL_STORE_B32  2, 9, 12, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
.generic_ep:
    ; Zero-Barrier Intra-Wave Epilogue using Wave's Private 2176 B LDS
    ; (lanes 0..15 ALREADY hold full O_acc[q=0..7, d=0..63] — no lane^16 sum!)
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

    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_fused

    R4_S_LSHL_B32        35, 17, R_IMM(8)           ; s35 = o_tok_stride = q_heads_pg * 256
    R4_S_LSHL_B32        36, 17, R_IMM(3)           ; s36 = ml_tok_stride = q_heads_pg * 8

    R4_S_LSHL_B32        30, 34, R_IMM(8)
    R4_S_ADD_CO_U32      4,  4,  30
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_LSHL_B32        33, 34, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0            ; v1 = lane * 8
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

.ep_fused:
    ; Fused single-split epilogue: 1/l norm + Per-Head RMSNorm(64, 1e-5) + Sigmoid(gate) + RNE BF16
    ; s[4:5] = out_bf16 (stride q_heads_pg * 128), s[12:13] = attn_gate (stride q_heads_pg * 256)
    R4_S_LSHL_B32        35, 17, R_IMM(7)           ; s35 = out_bf16 tok stride = q_heads_pg * 128
    R4_S_LSHL_B32        36, 17, R_IMM(8)           ; s36 = gate tok stride = q_heads_pg * 256

    R4_S_LSHL_B32        30, 34, R_IMM(7)           ; base_head * 128
    R4_S_ADD_CO_U32      4,  4,  30
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_LSHL_B32        33, 34, R_IMM(8)           ; base_head * 256
    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 0            ; v1 = lane * 8 (F32 B64 off)
    R4_V_LSHLREV_B32_E32 2,  R_IMM(2), 0            ; v2 = lane * 4 (BF16 B32 off)
    R4_V_ADD_NC_U32_E32  17, 31, 1                  ; v17 = LDS O ptr
    R4_V_MOV_B32_E32     18, 31                     ; v18 = LDS l ptr
    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     26, 0x00007FFF             ; RNE round base
    R4_S_MOV_B32_LIT     28, 0x07060302             ; BF16 pack perm
    R4_S_MOV_B32         37, R_IMM(0)

.ep_fused_lp:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .ep_done

    R4_GLOBAL_LOAD_B64   8, 1, 12, 0                ; preload attn_gate[tok, qh] (overlaps LDS + RMSNorm!)
    R4_DS_LOAD_B64       4, 17, 0                   ; v[4:5] = O_acc
    R4_DS_LOAD_B32       7, 18, 2048                ; v7 = l_tot
    R4_S_WAIT_DSCNT      0

    ; Normalize O by 1 / l_tot
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7

    ; Per-head RMSNorm (dim=64, eps=1e-5)
    R4_V_MUL_F32_E32     12, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 24, 12
    R4_V_MOV_B32_E32     12, 24
    R4_V_MUL_F32_LIT     12, 0x3C800000, 12         ; / 64.0f
    R4_V_ADD_F32_LIT     12, 0x3727C5AC, 12         ; + 1e-5f
    R4_V_RSQ_F32_E32     12, R_VSRC(12)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 12
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12

    ; Sigmoid(attn_gate) multiplication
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

    ; RNE BF16 pack -> out_bf16
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  4, 26, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 4

    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 5
    R4_V_AND_B32_E32     15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  5, 26, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5

    R4_V_PERM_B32        4, R_VSRC(5), R_VSRC(4), 28
    R4_GLOBAL_STORE_B32  2, 4, 4, 0

    R4_V_ADD_NC_U32_E32  17, 32, 17
    R4_V_ADD_NC_U32_E32  18, R_IMM(4), 18
    R4_S_ADD_CO_U32      4,  4,  35
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .ep_fused_lp

.ep_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
