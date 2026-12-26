; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/serve/kernels/k_cb_gqa_mixed_splitkv_fp8_ergo.asm
; Ergo (head_dim 128) FP8 WMMA (v_wmma_f32_16x16x64_fp8_fp8) split-KV mixed-batch
; ragged paged FlashAttention GQA (group 8), causal + sliding window (kernarg).
;
; Forked from muse_spark/serving/kernels/k_cb_gqa_mixed_splitkv_fp8.asm. Same
; structure (1 workgroup = 1 (attn tile <= 8 query tokens, kv head, split); wave w
; = q head kv_h*8 + w; 32-key tiles; zero barriers), changed for head_dim 128:
;   - QK^T = 2 chained 16x16x64 FP8 WMMAs per 16 keys (dims split per lane half:
;     lane half h holds dims [64h, 64h+32) in the 1st WMMA, [64h+32, 64h+64) in the
;     2nd; Q and K use the same mapping, so the dot product is exact),
;   - 8 PV WMMAs (16 dims each) per 32-key tile, O accumulators v[32:63] + v[120:151],
;   - V rows staged in LDS at a 144 B stride (128 B + 16 B pad, bank spread),
;   - sliding window W is a kernarg (+0x30; 0 = full causal; Muse hard-coded 2048
;     behind is_full_attn); keys allowed for query position p: max(0, p+1-W) <= t <= p,
;   - softmax scale log2(e)/sqrt(128) (Muse: log2(e)/8),
;   - fused single-split epilogue (n_splits == 0) writes plain BF16 O / l
;     (RNE, v_cvt_pk_bf16_f32): NO per-head norm, NO sigmoid gate,
;   - ds_bpermute scale broadcasts use the DS offset field (no VALU address chain).
; FP8 math is Muse's: Q quantized per row to E4M3 (amax/440), S = (K8 . Q8) *
; q_scale[q] * k_scale[t]; P*v_scale quantized per row (p_scale); O += (P8 V8) p_scale.
;
; Kernarg (112 B, 16 B aligned) - Muse layout; +0x30 now the window:
; +0x00: u64 O_part      n_splits >= 1: f32[n_splits, M_total, q_heads_pg, 128]
;                        n_splits == 0: out_bf16 bf16[M_total, q_heads_pg * 128]
; +0x08: u64 q_rot       f32[M_total, q_heads_pg, 128] (from k_cb_qkv_rope_paged_kv_fp8_ergo)
; +0x10: u64 k_pool      e4m3[N_pages, 16, kv_heads_pg, 128]
; +0x18: u64 v_pool      e4m3[N_pages, 16, kv_heads_pg, 128]
; +0x20: u64 ml_part     f32[n_splits, M_total, q_heads_pg, 2] = (m, l) in log2 domain
;                        (unused when n_splits == 0)
; +0x28: u32 max_pages_req
; +0x2C: u32 n_tiles
; +0x30: u32 window      (0 = full causal attention / global layer; 512 = Ergo SWA)
; +0x34: u32 q_heads_pg  (16 at TP4)
; +0x38: u32 kv_heads_pg (2 at TP4); q_heads_pg must be 8 * kv_heads_pg
; +0x3C: u32 page_idx_mask (0xFFFFFFFF)
; +0x40: u32 M_total
; +0x44: u32 n_splits    (0 = fused single split -> BF16 out; 1..64 = partials)
; +0x48: u64 block_table_ptr  u32[MAX_REQS, max_pages_req]
; +0x50: u64 attn_tiles_ptr   AttnTileDesc[n_tiles] {u32 tok_offset, seq_pos, req_slot, tile_m (1..8)}
; +0x58: u64 k_scale_pool     f32[N_pages, kv_heads_pg, 16]
; +0x60: u64 v_scale_pool     f32[N_pages, kv_heads_pg, 16]
; +0x68: u64 _pad
;
; Launch: block_x = 256, grid = n_tiles * kv_heads_pg * max(n_splits, 1) workgroups
;         (Muse: grid_x = that * 256 threads), lds_bytes = 36864, vgprs = 200.
; Split s of n_splits covers 32-key chunks [s*cps, (s+1)*cps) of
; [t_start_all & ~15, seq_pos + tile_m), cps = ceil(n_chunks / n_splits); an empty
; split writes m = -inf, l = 0 (merge skips it).
; Output (n_splits >= 1): O_part = sum_t 2^(s_t - m) v_t (unnormalized), m = max_t s_t,
; l = sum_t 2^(s_t - m), with s_t = log2(e) * q.k_t / sqrt(128).
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define V_ROW_STRIDE    144                         ; 128 B FP8 + 16 B bank pad
%define V_WAVE_STRIDE   (32 * V_ROW_STRIDE)         ; 4608 B/wave (>= 4160 B epilogue)
%define LDS_BYTES       (8 * V_WAVE_STRIDE)         ; 36864 B
%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f

%macro WMMA_ZERO 3
    dd (0xCC6A0000 | (%1))
    dd (0x1A000000 | ((256+(%2))) | ((256+(%3))<<9))
%endmacro
%macro WMMA_ACC 3 ; D(=C), A, B
    G1250_V_WMMA_F32_16X16X64_FP8 %1, %2, %3, %1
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
%macro S4_TRANSPOSE 3
    dd 0xdbf40000 | (%3)                      ; ds_load_tr8_b64
    dd ((%1)<<24) | (%2)
%endmacro

; O accumulator base VGPR of 16-dim block dt (0..7): O[q][lane + 16*dt] in v[OB(dt) + q]
%define OB(dt) ((dt) < 4 ? (32 + 8*(dt)) : (120 + 8*((dt) - 4)))
; V^T B-operand base VGPR of block dt (ds_load_tr8 destination)
%define VB(dt) ((dt) < 4 ? (80 + 8*(dt)) : (168 + 8*((dt) - 4)))

%macro PV_ACC 1 ; o_vbase
    ; O_acc[o_vbase + q] += p_scale[q] * O_tile[72 + q] (s[32:39] = p_scale[0..7])
    %assign _q 0
    %rep 8
    R4_V_FMAC_F32_E32    ((%1) + _q), (32 + _q), (72 + _q)
    %assign _q _q + 1
    %endrep
%endmacro

; Lookup (p0_byte_off=s44, p1_byte_off=s45, p0_scale_off=s46, p1_scale_off=s50)
; and compute paged K0(v2), K1(v3), V(v4), scale(v25) offsets for the 32-token tile
; starting at t_cur (s24), clamped to my_t_end (s49).
; s70 = kv_stride (kv_heads_pg * 128), s25 = scale page stride (kv_heads_pg * 64).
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
    R4_S_MUL_I32         46, 44, 25                 ; s46 = p0_scale_off = phys_p0 * (n_kv * 64)
    R4_S_MUL_I32         50, 45, 25                 ; s50 = p1_scale_off
    R4_S_MUL_I32         44, 44, 41                 ; s44 = p0_byte_off = phys_p0 * page_bytes
    R4_S_MUL_I32         45, 45, 41                 ; s45 = p1_byte_off

    R4_S_SUB_CO_U32      30, 49, 24                 ; rem = my_t_end - t_cur
    R4_S_CMP_LT_U32      30, R_IMM(32)
    R4_S_CBRANCH_SCC1    .partial_off_%1

    ; Full tile:
    ; K0 (v2) = p0_byte_off + lane_row * kv_stride + lane_half * 64
    ; K1 (v3) = p1_byte_off + lane_row * kv_stride + lane_half * 64
    ; V  (v4) = (lane < 16 ? p0 : p1)_byte_off + lane_row * kv_stride
    ; sc (v25)= (lane < 16 ? p0 : p1)_scale_off + lane_row * 4
    R4_V_MUL_LO_U32      14, R_VSRC(12), 70         ; v14 = lane_row * kv_stride
    R4_V_LSHLREV_B32_E32 15, R_IMM(6), 13           ; v15 = lane_half * 64
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_ADD_NC_U32_E32  2,  44, 15                 ; v2 = K0 offset
    R4_V_ADD_NC_U32_E32  3,  45, 15                 ; v3 = K1 offset

    R4_V_CMP_LT_U32_E32  R_IMM(15), 0               ; vcc = lane >= 16
    R4_V_MOV_B32_E32     15, 44
    R4_V_MOV_B32_E32     11, 45
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(14), 15         ; v4 = V offset

    R4_V_MOV_B32_E32     15, 46
    R4_V_MOV_B32_E32     11, 50
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12           ; v14 = lane_row * 4
    R4_V_ADD_NC_U32_E32  25, R_VSRC(14), 15         ; v25 = scale offset
    R4_S_BRANCH          .off_done_%1

.partial_off_%1:
    R4_S_SUB_CO_U32      31, 30, R_IMM(1)           ; s31 = max_k = rem - 1
    R4_V_LSHLREV_B32_E32 10, R_IMM(6), 13           ; v10 = lane_half * 64

    ; K0: k0_idx = min(lane_row, max_k) (in p0)
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 12
    R4_V_CNDMASK_B32_E32 2,  R_VSRC(12), 15
    R4_V_MUL_LO_U32      2,  R_VSRC(2), 70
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
    R4_V_MUL_LO_U32      3,  R_VSRC(3), 70
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 10
    R4_V_ADD_NC_U32_E32  3,  R_VSRC(3), 14

    ; V & scale: v_idx = min(lane, max_k)
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 0
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(0), 15
    R4_V_CMP_LT_U32_E32  R_IMM(15), 4
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_MOV_B32_E32     10, 46
    R4_V_MOV_B32_E32     11, 50
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 11
    R4_V_AND_B32_E32     4,  R_IMM(15), 4
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 4
    R4_V_ADD_NC_U32_E32  25, R_VSRC(25), 10
    R4_V_MUL_LO_U32      4,  R_VSRC(4), 70
    R4_V_ADD_NC_U32_E32  4,  R_VSRC(4), 14

.off_done_%1:
    WAIT_VA_VDST                                    ; v2/v3/v4/v25 feed global loads
%endmacro

; Issue the 10 loads of one 32-key tile: K0 (4), K1 (4), k_scale, v_scale.
; K0 bytes [64h, 64h+64) of key lane_row -> v[72:79] (WMMA 1) + v[152:159] (WMMA 2)
%macro ISSUE_K_TILE 0
    R4_GLOBAL_LOAD_B128  72,  2, 8, 0
    R4_GLOBAL_LOAD_B128  76,  2, 8, 16
    R4_GLOBAL_LOAD_B128  152, 2, 8, 32
    R4_GLOBAL_LOAD_B128  156, 2, 8, 48
    R4_GLOBAL_LOAD_B128  80,  3, 8, 0
    R4_GLOBAL_LOAD_B128  84,  3, 8, 16
    R4_GLOBAL_LOAD_B128  160, 3, 8, 32
    R4_GLOBAL_LOAD_B128  164, 3, 8, 48
    R4_GLOBAL_LOAD_B32   26, 25, 64, 0              ; v26 = k_scale[key = lane]
    R4_GLOBAL_LOAD_B32   27, 25, 66, 0              ; v27 = v_scale[key = lane]
%endmacro

; 200 VGPRs, 36864 B LDS (zero barriers)
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 200, 0, 0x80
times (256 - 64) db 0

    ; s2 = tgid, s3 = wave_id (0..7 = qh_local), v0 = lane_id (0..31)
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=q_rot, s[8:9]=k_pool, s[10:11]=v_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=ml_part, s14=max_pages_req, s15=n_tiles,
                                                    ; s16=window, s17=q_heads_pg, s18=kv_heads_pg, s19=page_idx_mask
    R4_S_LOAD_B64        60, 0, 64                  ; s60=M_total, s61=n_splits
    R4_S_LOAD_B64        42, 0, 72                  ; s[42:43] = block_table_ptr
    R4_S_LOAD_B64        52, 0, 80                  ; s[52:53] = attn_tiles_ptr
    R4_S_LOAD_B128       64, 0, 88                  ; s[64:65]=k_scale_pool, s[66:67]=v_scale_pool
    R4_S_WAIT_KMCNT      0

    ; n_splits == 0: fused single split (s68 = 1), BF16 out at s[4:5]
    R4_S_MOV_B32         68, R_IMM(0)
    R4_S_CMP_EQ_U32      61, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ns_nonzero
    R4_S_MOV_B32         68, R_IMM(1)
    R4_S_MOV_B32         61, R_IMM(1)
.ns_nonzero:

    ; Decompose tgid (s2) -> (split_idx = s62, kv_h = s21, tile_idx = s20)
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
    R4_S_LSHR_B32        21, 2, 31
    R4_S_AND_B32         62, 2, 30
    R4_S_BRANCH          .div_sp_done
.div_sp_slow:
    R4_S_MOV_B32         21, R_IMM(0)
    R4_S_MOV_B32         62, 2
    R4_S_LSHL_B32        30, 61, R_IMM(4)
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

    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC1    .tile_ok
    R4_S_ENDPGM
.tile_ok:

    ; AttnTileDesc[tile_idx]: s56 = tok_offset, s57 = seq_pos, s58 = req_slot, s59 = tile_m
    R4_S_LSHL_B32        30, 20, R_IMM(4)
    R4_S_ADD_CO_U32      52, 52, 30
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_LOAD_B128       56, 52, 0
    R4_S_WAIT_KMCNT      0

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

    ; FP8 KV strides & constants (head_dim 128)
    R4_S_LSHL_B32        25, 18, R_IMM(6)           ; s25 = scale page stride = kv_heads_pg * 16 * 4
    R4_S_LSHL_B32        70, 18, R_IMM(7)           ; s70 = kv_stride = kv_heads_pg * 128
    R4_S_LSHL_B32        41, 18, R_IMM(11)          ; s41 = page_bytes = 16 * kv_stride
    R4_S_MOV_B32_LIT     71, V_ROW_STRIDE           ; s71 = 144
    R4_S_MOV_B32_LIT     72, (V_ROW_STRIDE / 2)     ; s72 = 72 ((lane & 8) * 72 = 4 rows)
    R4_S_MOV_B32_LIT     26, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     27, 0x3B14F209             ; 1.0f / 440.0f
    R4_S_MOV_B32_LIT     28, 0x05040100
    R4_S_MOV_B32_LIT     29, 0xFF800000             ; -inf
    R4_S_MOV_B32_LIT     63, 0x7FFFFFFF             ; abs mask

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half
    R4_S_MOV_B32_LIT 76,0x76543210
    R4_S_MOV_B32_LIT 77,0xfedcba98
    R4_V_LSHLREV_B32_E32 28, R_IMM(5), 13           ; v28 = lane_half * 32 (bperm base for k/v scales)

    ; Sliding-window lower bounds (window s16; 0 = full)
    ; s48 = window start of the first query (q_pos_min), s51 = of the last query
    R4_S_MOV_B32         48, R_IMM(0)
    R4_S_MOV_B32         51, R_IMM(0)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .win_done
    R4_S_MOV_B32         30, 16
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
    R4_S_LSHR_B32        30, 30, R_IMM(5)           ; n_chunks
    R4_S_ADD_CO_U32      30, 30, 61
    R4_S_SUB_CO_U32      30, 30, R_IMM(1)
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

    ; Empty split: m = -inf, l = 0 for q = 0..tile_m-1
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
    R4_V_MOV_B32_E32     5, R_IMM(0)
    WAIT_VA_VDST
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

    R4_V_MOV_B32_LIT     8, 0xF149F2CA              ; m = -1e30f
    R4_V_MOV_B32_E32     9, R_IMM(0)                ; l = 0

    ; Q[tok_base + min(lane_row & 7, tile_m - 1), qh, 64*lane_half + 0..63] (f32)
    ;   dims [64h, 64h+32)    -> v[32:63]   (later O accumulators dt 0..3)
    ;   dims [64h+32, 64h+64) -> v[120:151] (later O accumulators dt 4..7)
    R4_S_LSHL_B32        30, 22, R_IMM(9)           ; qh * 512
    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_ADD_CO_U32      31, 20, 23
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_V_AND_B32_E32     14, R_IMM(7), 12
    R4_V_ADD_NC_U32_E32  14, 20, 14
    R4_V_MOV_B32_E32     15, 31
    R4_V_CMP_LT_U32_E32  31, 14
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_S_LSHL_B32        30, 17, R_IMM(9)           ; q token stride = q_heads_pg * 512
    R4_V_MUL_LO_U32      14, R_VSRC(14), 30
    R4_V_LSHLREV_B32_E32 15, R_IMM(8), 13           ; lane_half * 256 (64 f32)
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15
    WAIT_VA_VDST

    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (32 + 4*_i), 14, 6, (16*_i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (120 + 4*_i), 14, 6, (128 + 16*_i)
    %assign _i _i + 1
    %endrep

    ; Advance k_pool, v_pool by kv_h * 128 and the scale pools by kv_h * 64
    R4_S_LSHL_B32        30, 21, R_IMM(7)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        30, 21, R_IMM(6)
    R4_S_ADD_CO_U32      64, 64, 30
    R4_S_ADD_CO_CI_U32   65, 65, R_IMM(0)
    R4_S_ADD_CO_U32      66, 66, 30
    R4_S_ADD_CO_CI_U32   67, 67, R_IMM(0)

    ; LDS V staging: v5 = wave_base + lane * 144 (row = key = lane)
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    R4_S_MUL_I32         30, 3, 30
    R4_V_MUL_LO_U32      5, R_VSRC(0), 71
    R4_V_ADD_NC_U32_E32  5, 30, 5
    ; ds_load_tr8_b64 address: v6 = wave_base + (lane & 3) * 144 + (lane & 8) * 72 + (lane & 4) * 2
    R4_V_AND_B32_E32     6, R_IMM(3), 0
    R4_V_MUL_LO_U32      6, R_VSRC(6), 71
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_AND_B32_E32     14, R_IMM(8), 0
    R4_V_MUL_LO_U32      14, R_VSRC(14), 72
    R4_V_ADD_NC_U32_E32  6, R_VSRC(14), 6
    R4_V_AND_B32_E32     14, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  6, R_VSRC(14), 6
    R4_V_ADD_NC_U32_E32  6, 30, 6

    R4_S_MOV_B32_LIT     40, 0x3E0293EE             ; log2(e) / sqrt(128)
    LOOKUP_PAGED_TILE    pro
    R4_S_WAIT_LOADCNT    0                          ; Q
    ISSUE_K_TILE

    ; Scale Q by log2(e)/sqrt(128); per-row amax over all 128 dims
    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _qi 32
    %rep 64
    R4_V_MUL_F32_E32     _qi, 40, _qi
    R4_V_AND_B32_E32     15, 63, _qi
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    %assign _qi _qi + 1
    %if _qi = 64
    %assign _qi 120
    %endif
    %endrep

    X16 15,14
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15         ; v14 = q_amax (row)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_MUL_F32_E32     24, 27, 14
    R4_V_MOV_B32_E32     11, R_F1
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 11         ; v24 = q_scale
    R4_V_RCP_F32_E32     15, R_VSRC(14)
    R4_V_MUL_F32_E32     15, 26, 15
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11
    R4_V_MOV_B32_E32 14,R_VSRC(15)                  ; v14 = inv_q_scale
    ; Quantize Q -> E4M3: v[16:23] (WMMA 1 operand), v[112:119] (WMMA 2 operand)
    %assign _p 0
    %rep 8
    %assign _qreg 32 + 4*_p
    PK_BCAST_MUL _qreg,14,_qreg
    PK_BCAST_MUL (_qreg+2),14,(_qreg+2)
    G1250_V_CVT_PK_FP8_F32_LO (16 + _p), (_qreg + 0), (_qreg + 1)
    G1250_V_CVT_PK_FP8_F32_HI (16 + _p), (_qreg + 2), (_qreg + 3)
    %assign _qreg 120 + 4*_p
    PK_BCAST_MUL _qreg,14,_qreg
    PK_BCAST_MUL (_qreg+2),14,(_qreg+2)
    G1250_V_CVT_PK_FP8_F32_LO (112 + _p), (_qreg + 0), (_qreg + 1)
    G1250_V_CVT_PK_FP8_F32_HI (112 + _p), (_qreg + 2), (_qreg + 3)
    %assign _p _p + 1
    %endrep

    ; Zero the O accumulators (they held Q f32 until now)
    %assign _r 32
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    %assign _r 120
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; Main software-pipelined 32-token paged FP8 WMMA FlashAttention loop
    ; ========================================================================
.tile_lp:
    ; Wait for K0 (6 loads remain: K1 * 4 + k_scale + v_scale)
    R4_S_WAIT_LOADCNT    6
    WMMA_ZERO 64,72,16                              ; S0  = K0[:, 64h..64h+32)   . Q
    WMMA_ACC  64,152,112                            ; S0 += K0[:, 64h+32..64h+64) . Q

    ; Issue the V tile (key = lane, 128 B): bytes 0..63 -> v[96:111], 64..127 -> v[72:79], v[152:159]
    R4_GLOBAL_LOAD_B128  96,  4, 10, 0
    R4_GLOBAL_LOAD_B128  100, 4, 10, 16
    R4_GLOBAL_LOAD_B128  104, 4, 10, 32
    R4_GLOBAL_LOAD_B128  108, 4, 10, 48
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_LOAD_B128  72,  4, 10, 64
    R4_GLOBAL_LOAD_B128  76,  4, 10, 80
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  152, 4, 10, 96
    R4_GLOBAL_LOAD_B128  156, 4, 10, 112

    ; Wait for K1 + k_scale + v_scale (8 V loads remain)
    R4_S_WAIT_LOADCNT    8
    WMMA_ZERO 88,80,16                              ; S1
    WMMA_ACC  88,160,112

    ; S0 (v[64..71]) *= q_scale (v24) * k_scale[8*lane_half + 0..7]
    ; (broadcast temps in v[168:175] = VB(4), free until the V^T loads; keeps the
    ;  just-issued S1 WMMA's K1 operand v[80:87] free of a DS write-after-read)
    %assign _r 0
    %rep 8
    G1250_DS_BPERMUTE_B32 (168 + _r), 28, 26, (4 * _r)
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    PK_BCAST_MUL 168,24,168
    PK_MUL 64,64,168
    PK_BCAST_MUL 170,24,170
    PK_MUL 66,66,170
    PK_BCAST_MUL 172,24,172
    PK_MUL 68,68,172
    PK_BCAST_MUL 174,24,174
    PK_MUL 70,70,174

    ; S1 (v[88..95]) *= q_scale * k_scale[16 + 8*lane_half + 0..7]
    %assign _r 0
    %rep 8
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    G1250_DS_BPERMUTE_B32 (168 + _r), 28, 26, (64 + 4 * _r)
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    PK_BCAST_MUL 168,24,168
    PK_MUL 88,88,168
    PK_BCAST_MUL 170,24,170
    PK_MUL 90,90,170
    PK_BCAST_MUL 172,24,172
    PK_MUL 92,92,172
    PK_BCAST_MUL 174,24,174
    PK_MUL 94,94,174

    ; Interior tile: skip the mask iff t_cur >= s51 AND t_cur + 32 <= q_pos_min + 1
    R4_S_CMP_LT_U32      24, 51
    R4_S_CBRANCH_SCC1    .do_mask
    R4_S_ADD_CO_U32      30, 24, R_IMM(32)
    R4_S_ADD_CO_U32      31, 47, R_IMM(1)
    R4_S_CMP_LT_U32      31, 30
    R4_S_CBRANCH_SCC0    .no_mask

.do_mask:
    R4_V_AND_B32_E32     10, R_IMM(7), 0
    R4_V_ADD_NC_U32_E32  10, 47, 10                 ; v10 = q_pos
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = window start
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mask_lp_prep
    R4_S_MOV_B32         30, 16
    R4_V_ADD_NC_U32_E32  14, R_IMM(1), 10
    R4_V_MOV_B32_E32     15, 30
    R4_V_SUB_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_CMP_LT_U32_E32  30, 14
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 15         ; v11 = (W < q_pos+1) ? q_pos+1-W : 0

.mask_lp_prep:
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
    R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14           ; k_pos0 + 16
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

    ; Online softmax over 32 keys
    MAX3 11,64,65,66
    MAX3 14,67,68,69
    MAX3 15,70,71,88
    MAX3 10,89,90,91
    MAX3 11,11,14,15
    MAX3 14,93,94,95
    R4_V_MAX_NUM_F32_E32 10,R_VSRC(10),92
    MAX3 11,11,10,14
    X16 14,11
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(8), 11          ; v11 = m_new

    R4_V_SUB_F32_E32     10, R_VSRC(8), 11
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = alpha
    R4_V_MOV_B32_E32     8,  R_VSRC(11)

    PK_SUB11 64,64
    PK_SUB11 88,88
    PK_SUB11 66,66
    PK_SUB11 90,90
    PK_SUB11 68,68
    PK_SUB11 92,92
    PK_SUB11 70,70
    PK_SUB11 94,94

    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q      ; s[32:39] = alpha[q]
    %assign _q _q + 1
    %endrep

    ; exp2 of S, interleaved with the O rescale (64 accumulators)
    %assign _q 0
    %rep 8
    R4_V_EXP_F32_E32     (64 + _q), R_VSRC(64 + _q)
    R4_V_MUL_F32_E32     (32 + _q), (32 + _q), (32 + _q)
    R4_V_MUL_F32_E32     (40 + _q), (32 + _q), (40 + _q)
    R4_V_MUL_F32_E32     (48 + _q), (32 + _q), (48 + _q)
    R4_V_EXP_F32_E32     (88 + _q), R_VSRC(88 + _q)
    R4_V_MUL_F32_E32     (56 + _q), (32 + _q), (56 + _q)
    R4_V_MUL_F32_E32     (120 + _q), (32 + _q), (120 + _q)
    R4_V_MUL_F32_E32     (128 + _q), (32 + _q), (128 + _q)
    R4_V_MUL_F32_E32     (136 + _q), (32 + _q), (136 + _q)
    R4_V_MUL_F32_E32     (144 + _q), (32 + _q), (144 + _q)
    %assign _q _q + 1
    %endrep

    ; l = l * alpha + sum(P)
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

    X16 15,11
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         9,  R_VSRC(9), R_VSRC(10), R_VSRC(11)

    ; Fold per-token v_scale (v27) into P0 / P1
    %assign _r 0
    %rep 8
    G1250_DS_BPERMUTE_B32 (168 + _r), 28, 27, (4 * _r)
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    PK_MUL 64,64,168
    PK_MUL 66,66,170
    PK_MUL 68,68,172
    PK_MUL 70,70,174

    %assign _r 0
    %rep 8
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    G1250_DS_BPERMUTE_B32 (168 + _r), 28, 27, (64 + 4 * _r)
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    PK_MUL 88,88,168
    PK_MUL 90,90,170
    PK_MUL 92,92,172
    PK_MUL 94,94,174

    ; Per-row pv_max over 32 keys -> p_scale[0..7] in s[32:39]
    MAX3 11,64,65,66
    MAX3 14,67,68,69
    MAX3 15,70,71,88
    MAX3 10,89,90,91
    MAX3 11,11,14,15
    MAX3 14,93,94,95
    R4_V_MAX_NUM_F32_E32 10,R_VSRC(10),92
    MAX3 11,11,10,14
    X16 14,11
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14         ; v11 = pv_max

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_V_MUL_F32_E32     10, 27, 11
    R4_V_MOV_B32_E32     15, R_F1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15         ; v10 = p_scale
    R4_V_RCP_F32_E32     14, R_VSRC(11)
    R4_V_MUL_F32_E32     14, 26, 14
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; v14 = inv_p_scale
    R4_V_CMP_NE_U32_E32  255, 14
    dd 0x7F800000                                   ; +inf
    R4_V_CNDMASK_B32_E32 14, 255, 14
    dd 0x7E800000                                   ; 2^126
    R4_V_CNDMASK_B32_E32 10, 255, 10
    dd 0x00800000                                   ; 2^-126

    %assign _q 0
    %rep 8
    G1250_V_READLANE_B32_IMM (32 + _q), 10, _q      ; s[32:39] = p_scale[q]
    %assign _q _q + 1
    %endrep

    ; Quantize Pv -> E4M3 in v[64:71] (lane_half 0 holds all 32 keys, lane_half 1 zeroed)
    PK_BCAST_MUL 64,14,64
    PK_BCAST_MUL 88,14,88
    PK_BCAST_MUL 66,14,66
    PK_BCAST_MUL 90,14,90
    PK_BCAST_MUL 68,14,68
    PK_BCAST_MUL 92,14,92
    PK_BCAST_MUL 70,14,70
    PK_BCAST_MUL 94,14,94

    G1250_V_CVT_PK_FP8_F32_LO 64, 64, 65
    G1250_V_CVT_PK_FP8_F32_HI 64, 66, 67
    G1250_V_CVT_PK_FP8_F32_LO 65, 68, 69
    G1250_V_CVT_PK_FP8_F32_HI 65, 70, 71

    G1250_V_CVT_PK_FP8_F32_LO 68, 88, 89
    G1250_V_CVT_PK_FP8_F32_HI 68, 90, 91
    G1250_V_CVT_PK_FP8_F32_LO 69, 92, 93
    G1250_V_CVT_PK_FP8_F32_HI 69, 94, 95

    X16 66,64
    X16 67,65
    X16 70,68
    X16 71,69

    R4_V_CMP_LT_U32_E32  R_IMM(15), 0               ; vcc = lane >= 16
    R4_V_MOV_B32_E32     15, R_IMM(0)
    %assign _r 64
    %rep 8
    R4_V_CNDMASK_B32_E32 _r, R_VSRC(_r), 15
    %assign _r _r + 1
    %endrep

    ; Stage the 32 V rows (128 B each) in the wave's private LDS (144 B stride)
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     5, 96,  0
    R4_DS_STORE_B128     5, 100, 16
    R4_DS_STORE_B128     5, 104, 32
    R4_DS_STORE_B128     5, 108, 48
    R4_DS_STORE_B128     5, 72,  64
    R4_DS_STORE_B128     5, 76,  80
    R4_DS_STORE_B128     5, 152, 96
    R4_DS_STORE_B128     5, 156, 112
    R4_S_WAIT_DSCNT      0

    ; V^T B operands: block dt (dims 16dt..16dt+15), key blocks kb = 0..3 (8 keys each)
    %assign _dt 0
    %rep 8
    %assign _kb 0
    %rep 4
    G1250_S_WAIT_ALU 0xef9f   ; gfx1250 hazard: va_vdst(14)
    S4_TRANSPOSE (VB(_dt) + 2*_kb), 6, (_kb * 8 * V_ROW_STRIDE + 16 * _dt)
    %assign _kb _kb + 1
    %endrep
    %assign _dt _dt + 1
    %endrep

    R4_S_WAIT_DSCNT      16                         ; dt 0..3 landed
    WMMA_ZERO 72,64,VB(0)
    dd 0x7e000000
    PV_ACC OB(0)
    WMMA_ZERO 72,64,VB(1)
    dd 0x7e000000
    PV_ACC OB(1)
    WMMA_ZERO 72,64,VB(2)
    dd 0x7e000000
    PV_ACC OB(2)
    WMMA_ZERO 72,64,VB(3)
    dd 0x7e000000
    PV_ACC OB(3)
    R4_S_WAIT_DSCNT      0                          ; dt 4..7 landed
    WMMA_ZERO 72,64,VB(4)
    dd 0x7e000000
    PV_ACC OB(4)
    WMMA_ZERO 72,64,VB(5)
    dd 0x7e000000
    PV_ACC OB(5)
    WMMA_ZERO 72,64,VB(6)
    dd 0x7e000000
    PV_ACC OB(6)
    WMMA_ZERO 72,64,VB(7)
    dd 0x7e000000
    ; Advance t_cur += 32; overlap LOOKUP_PAGED_TILE with the last WMMA before PV_ACC
    R4_S_ADD_CO_U32      24, 24, R_IMM(32)
    R4_S_CMP_LT_U32      24, 49
    R4_S_CBRANCH_SCC0    .last_od

    LOOKUP_PAGED_TILE    nxt
    PV_ACC               OB(7)
    G1250_S_WAIT_ALU 0x4f9f   ; gfx1250 hazard: va_vdst(4)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0): the VALU still reads or writes these VGPRs
    ISSUE_K_TILE
    R4_S_BRANCH          .tile_lp

.last_od:
    R4_S_NOP             7
    PV_ACC               OB(7)

.loop_done:
    ; ========================================================================
    ; Lanes 0..15 own O[q][lane + 16*dt] in v[OB(dt) + q]; lanes 0..7 own m, l of q = lane.
    ; Fast path: non-fused complete tile (tile_m == 8) -> direct partial stores.
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .generic_ep
    R4_S_CMP_EQ_U32      23, R_IMM(8)
    R4_S_CBRANCH_SCC0    .generic_ep
    R4_S_MUL_I32         34, 62, 60
    R4_S_ADD_CO_U32      34, 34, 20
    R4_S_MUL_I32         34, 34, 17
    R4_S_ADD_CO_U32      34, 34, 22                 ; s34 = (split*M + tok_base)*q_heads + qh
    R4_S_LSHL_B32        30, 34, R_IMM(9)
    R4_S_ADD_CO_U32      4,  4,  30
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_LSHL_B32        33, 34, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        35, 17, R_IMM(9)           ; O token stride = q_heads * 512
    R4_S_LSHL_B32        36, 17, R_IMM(3)           ; ml token stride = q_heads * 8
    R4_V_MUL_LO_U32      2, R_VSRC(0), 36           ; v2 = lane * ml stride
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 0            ; v16 = lane * 4
    %assign _q 1
    %rep 7
    R4_V_ADD_NC_U32_E32  (16 + _q), 35, (15 + _q)   ; v[16+q] = lane*4 + q * stride
    %assign _q _q + 1
    %endrep
    WAIT_VA_VDST
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x0000ffff
    %assign _q 0
    %rep 8
    %assign _dt 0
    %rep 8
    R4_GLOBAL_STORE_B32  (16 + _q), (OB(_dt) + _q), 4, (64 * _dt)
    %assign _dt _dt + 1
    %endrep
    %assign _q _q + 1
    %endrep
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0x000000ff
    R4_GLOBAL_STORE_B32  2, 8, 12, 0
    R4_GLOBAL_STORE_B32  2, 9, 12, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.generic_ep:
    ; Intra-wave epilogue through the wave's private LDS:
    ;   O[q][d] f32 at wave_base + q*512 + d*4 (4096 B), l[q] at +4096, m[q] at +4128
    R4_S_MOV_B32_LIT     30, V_WAVE_STRIDE
    R4_S_MUL_I32         31, 3, 30                  ; s31 = lds_wave_base

    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  14, 31, 14                 ; v14 = base + lane*4
    WAIT_VA_VDST

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_o_st
    %assign _q 0
    %rep 8
    %assign _dt 0
    %rep 8
    R4_DS_STORE_B32      14, (OB(_dt) + _q), (_q * 512 + 64 * _dt)
    %assign _dt _dt + 1
    %endrep
    %assign _q _q + 1
    %endrep
.skip_o_st:
    R4_S_MOV_B32         S_EXEC_LO, 36

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_l_st
    R4_DS_STORE_B32      14, 9, 4096                ; l[0..7]
    R4_DS_STORE_B32      14, 8, 4128                ; m[0..7]
.skip_l_st:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_WAIT_DSCNT      0

    R4_S_MUL_I32         34, 62, 60
    R4_S_ADD_CO_U32      34, 34, 20
    R4_S_MUL_I32         34, 34, 17
    R4_S_ADD_CO_U32      34, 34, 22                 ; s34 = (split*M + tok_base)*q_heads + qh

    R4_V_LSHLREV_B32_E32 1,  R_IMM(4), 0            ; v1 = lane * 16 (f32x4)
    R4_V_ADD_NC_U32_E32  17, 31, 1                  ; v17 = LDS O row ptr
    R4_V_MOV_B32_E32     18, 31                     ; v18 = LDS m/l ptr
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_S_MOV_B32         37, R_IMM(0)

    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_fused

    R4_S_LSHL_B32        35, 17, R_IMM(9)           ; O token stride
    R4_S_LSHL_B32        36, 17, R_IMM(3)           ; ml token stride
    R4_S_LSHL_B32        30, 34, R_IMM(9)
    R4_S_ADD_CO_U32      4,  4,  30
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_LSHL_B32        33, 34, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_MOV_B32_LIT     39, 512

.ep_lp:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .ep_done
    G1250_S_WAIT_ALU     0x0f83                     ; v17/v18 updates visible; prior stores read v4..v11
    R4_DS_LOAD_B128      4, 17, 0                   ; v[4:7] = O[q][4l .. 4l+3]
    R4_DS_LOAD_B32       10, 18, 4128               ; m
    R4_DS_LOAD_B32       11, 18, 4096               ; l
    R4_S_WAIT_DSCNT      0
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_ml
    R4_GLOBAL_STORE_B32  16, 10, 12, 0
    R4_GLOBAL_STORE_B32  16, 11, 12, 4
.sk_ml:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_V_ADD_NC_U32_E32  17, 39, 17                 ; next O row (s39 = 512)
    R4_V_ADD_NC_U32_E32  18, R_IMM(4), 18
    R4_S_ADD_CO_U32      4,  4,  35
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 36
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .ep_lp

.ep_fused:
    ; Fused single split: out_bf16[tok, qh*128 + d] = bf16_rne(O[q][d] / l[q])
    R4_S_LSHL_B32        35, 17, R_IMM(8)           ; out token stride = q_heads * 256 B
    R4_S_LSHL_B32        30, 34, R_IMM(8)           ; (tok*q_heads + qh) * 256
    R4_S_ADD_CO_U32      4,  4,  30
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_V_LSHLREV_B32_E32 2,  R_IMM(3), 0            ; v2 = lane * 8 (bf16x4)
    R4_S_MOV_B32_LIT     39, 512

.ep_fused_lp:
    R4_S_CMP_LT_U32      37, 23
    R4_S_CBRANCH_SCC0    .ep_done
    G1250_S_WAIT_ALU     0x0f83
    R4_DS_LOAD_B128      4, 17, 0
    R4_DS_LOAD_B32       11, 18, 4096               ; l
    R4_S_WAIT_DSCNT      0
    R4_V_RCP_F32_E32     11, R_VSRC(11)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 11
    R4_V_MUL_F32_E32     5, R_VSRC(5), 11
    R4_V_MUL_F32_E32     6, R_VSRC(6), 11
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11
    G1250_V_CVT_PK_BF16_F32 4, (256 + 4), (256 + 5)
    G1250_V_CVT_PK_BF16_F32 5, (256 + 6), (256 + 7)
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B64 2, 4, 4, 0
    R4_V_ADD_NC_U32_E32  17, 39, 17
    R4_V_ADD_NC_U32_E32  18, R_IMM(4), 18
    R4_S_ADD_CO_U32      4,  4,  35
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_BRANCH          .ep_fused_lp

.ep_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; Instruction-prefetch guard: 16 KB of s_nop past the end of code.
    times 4096 dd 0xBF800000
