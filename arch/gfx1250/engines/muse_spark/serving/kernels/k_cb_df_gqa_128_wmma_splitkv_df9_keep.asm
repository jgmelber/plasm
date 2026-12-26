; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_gqa_128_wmma_splitkv.asm
; Split-KV WMMA 16x16x32 BF16 FlashAttention for Batched DFlash2 GQA (d=128)
; Widens 64 WGs -> 192..256 WGs (3-4x CU occupancy across all 96 CUs!)
; Pairs with k_cb_df_gqa_splitkv_merge_fp8.asm!
; Target: gfx1250, Wave32, 8 Wave32s/WG = 1 (req_idx, split_id)
;
; Kernarg (96B):
; +0x00: u64 O_part (f32[c_active * n_splits, 8, 8, 128])
; +0x08: u64 Q (f32[M_df, n_q, 128])
; +0x10: u64 K_blk (f32[M_df, n_kv, 128])
; +0x18: u64 V_blk (f32[M_df, n_kv, 128])
; +0x20: u64 K_rings_base (f32[MAX_REQS, 2048, n_kv, 128])
; +0x28: u64 V_rings_base (f32[MAX_REQS, 2048, n_kv, 128])
; +0x30: u64 req_slots_ptr (u32[c_active])
; +0x38: u64 req_base_pos_ptr (u32[c_active])
; +0x40: u32 c_active (1..64)
; +0x44: u32 n_q (8 in TP8)
; +0x48: u32 ring_stride_b (0x100000 in TP8)
; +0x4C: u32 n_splits (2, 3, or 4)
; +0x50: u64 ml_part (f32[c_active * n_splits, 8, 8, 2])
; +0x58: u64 _pad
;
; Launch: block_x = 256, grid_x = (c_active * n_splits) * 256, lds_bytes = 12800, vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro MOV_XOR 3
    dd 0x7e0002fa | ((%1)<<17)
    dd 0xff000000 | ((0x160+(%3))<<8) | (%2)
%endmacro
%define KV_ROW_STRIDE   272
%define K_LDS_BASE      0
%define V_LDS_BASE      4352
%define P_LDS_BASE      8704
%define LDS_TOTAL_BYTES 12800

%macro ADD3_RNE 3
    dd 0xd6550000 | (%1)
    dd (36<<18) | ((256+(%3))<<9) | (256+(%2))
%endmacro
%macro PACK_2F32_BF16 3
    R4_V_BFE_U32 14,R_VSRC(%2),R_IMM(16),R_IMM(1)
    R4_V_BFE_U32 15,R_VSRC(%3),R_IMM(16),R_IMM(1)
    ADD3_RNE 14,(%2),14
    ADD3_RNE 15,(%3),15
    R4_V_PERM_B32 (%1),R_VSRC(15),R_VSRC(14),78
%endmacro

GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         3,  S_TTMP9                ; s3 = tgid = req_idx * n_splits + split_id
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=Q, s[8:9]=K_blk, s[10:11]=V_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=K_rings, s[14:15]=V_rings, s[16:17]=req_slots, s[18:19]=req_base_pos
    R4_S_LOAD_B256       20, 0, 64                  ; s20=c_active, s21=n_q, s22=ring_stride_b, s23=n_splits, s[24:25]=ml_part
    R4_S_WAIT_KMCNT      0

    ; Save ml_part in s[64:65] and n_splits in s66
    R4_S_MOV_B32         64, 24
    R4_S_MOV_B32         65, 25
    R4_S_MOV_B32         66, 23                     ; s66 = n_splits (2, 3, or 4)

    ; Decompose tgid (s3) -> req_idx (s2), split_id (s67) (supports n_splits = 2, 3, 4, 8, 16, 32!)
    R4_S_CMP_EQ_U32      66, R_IMM(32)
    R4_S_CBRANCH_SCC1    .dec_32
    R4_S_CMP_EQ_U32      66, R_IMM(16)
    R4_S_CBRANCH_SCC1    .dec_16
    R4_S_CMP_EQ_U32      66, R_IMM(8)
    R4_S_CBRANCH_SCC1    .dec_8
    R4_S_CMP_EQ_U32      66, R_IMM(4)
    R4_S_CBRANCH_SCC1    .dec_4
    R4_S_CMP_EQ_U32      66, R_IMM(3)
    R4_S_CBRANCH_SCC1    .dec_3
    ; n_splits == 2
    R4_S_LSHR_B32        2,  3, R_IMM(1)
    R4_S_AND_B32         67, 3, R_IMM(1)
    R4_S_BRANCH          .dec_ok
.dec_32:
    R4_S_LSHR_B32        2,  3, R_IMM(5)
    R4_S_AND_B32         67, 3, R_IMM(31)
    R4_S_BRANCH          .dec_ok
.dec_16:
    R4_S_LSHR_B32        2,  3, R_IMM(4)
    R4_S_AND_B32         67, 3, R_IMM(15)
    R4_S_BRANCH          .dec_ok
.dec_8:
    R4_S_LSHR_B32        2,  3, R_IMM(3)
    R4_S_AND_B32         67, 3, R_IMM(7)
    R4_S_BRANCH          .dec_ok
.dec_4:
    R4_S_LSHR_B32        2,  3, R_IMM(2)
    R4_S_AND_B32         67, 3, R_IMM(3)
    R4_S_BRANCH          .dec_ok
.dec_3:
    ; exact div-by-3 for tgid < 1024: (tgid * 0xAAAB) >> 17
    R4_S_MOV_B32_LIT     29, 0xAAAB
    R4_S_MUL_I32         2,  3, 29
    R4_S_LSHR_B32        2,  2, R_IMM(17)
    R4_S_MUL_I32         29, 2, R_IMM(3)
    R4_S_SUB_CO_U32      67, 3, 29
.dec_ok:
%ifdef MS_SPX_TP4
    ; TP4: tgid = (req_idx * 2 + kv_h) * n_splits + split_id -> s2 = req_idx, s68 = kv_h (0..1)
    R4_S_AND_B32         68, 2, R_IMM(1)
    R4_S_LSHR_B32        2,  2, R_IMM(1)
%endif
    R4_S_CMP_LT_U32      2, 20
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    ; Load req_slots[req_idx] and req_base_pos[req_idx]
%ifdef MS_SPX_TP4
    ; TP4 64-bit metadata (supports 1M+ seq_pos):
    ; req_slots[req]    = {lo32=(donor_slot<<8)|req_slot, hi32=prefix_len}
    ; req_base_pos[req] = {lo32=ring_end, hi32=req_ring_begin}
    R4_S_LSHL_B32        29, 2, R_IMM(3)
    R4_S_ADD_CO_U32      16, 16, 29
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 29
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B64        26, 16, 0                  ; s26 = lo32(slots), s27 = hi32(prefix_len)
    R4_S_LOAD_B64        28, 18, 0                  ; s28 = lo32(ring_end), s29 = hi32(req_ring_begin)
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         23, 29                     ; s23 = req_ring_begin
    R4_S_MOV_B32         24, 27                     ; s24 = prefix_len
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         25, 26, 29                 ; s25 = req_slot
    R4_S_LSHR_B32        20, 26, R_IMM(8)
    R4_S_AND_B32         20, 20, 29                 ; s20 = donor_slot
%else
    R4_S_LSHL_B32        29, 2, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 29
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 29
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B32        27, 16, 0
    R4_S_LOAD_B32        28, 18, 0
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        23, 28, R_IMM(16)          ; s23 = req_ring_begin
    R4_S_MOV_B32_LIT     29, 0xFFFF
    R4_S_AND_B32         28, 28, 29                 ; s28 = ring_end

    ; Unpack req_slot (s25), donor_slot (s20), prefix_len (s24)
    R4_S_MOV_B32_LIT     29, 0xFF
    R4_S_AND_B32         25, 27, 29
    R4_S_LSHR_B32        20, 27, R_IMM(8)
    R4_S_AND_B32         20, 20, 29
    R4_S_LSHR_B32        24, 27, R_IMM(16)
%endif

    ; Donor ring pointers -> s[16:17], s[18:19]
    R4_S_MUL_I32         29, 20, 22
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        30, 68, R_IMM(8)           ; + kv_h * 256 (BF16 head)
    R4_S_ADD_CO_U32      29, 29, 30
%endif
    R4_S_ADD_CO_U32      16, 12, 29
    R4_S_ADD_CO_CI_U32   17, 13, R_IMM(0)
    R4_S_ADD_CO_U32      18, 14, 29
    R4_S_ADD_CO_CI_U32   19, 15, R_IMM(0)

    ; Own ring pointers -> s[12:13], s[14:15]
    R4_S_MUL_I32         29, 25, 22
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        30, 68, R_IMM(8)           ; + kv_h * 256 (BF16 head)
    R4_S_ADD_CO_U32      29, 29, 30
%endif
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 29
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Advance K_blk & V_blk to blk_base = req_idx * 8 (+ kv_h * 256 BF16 in TP4)
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        29, 2, R_IMM(12)           ; req_idx * 8 * 2 * 256 = req_idx * 4096
    R4_S_LSHL_B32        30, 68, R_IMM(8)           ; + kv_h * 256
    R4_S_ADD_CO_U32      29, 29, 30
%else
    R4_S_LSHL_B32        29, 2, R_IMM(12)
%endif
    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Thread & wave coordinates
    R4_V_LSHRREV_B32_E32 9, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 9                    ; s26 = wave_id = h (0..7)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half (0..1)
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0             ; v3 = k_row (0..15)
    R4_V_AND_B32_E32     4, R_IMM(15), 0            ; v4 = k_col_grp (0..15)

    R4_S_MOV_B32_LIT     29, KV_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(3), 29
    R4_V_LSHLREV_B32_E32 9, R_IMM(4), 4
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 9

    R4_V_MUL_LO_U32      6, R_VSRC(1), 29
    R4_V_LSHLREV_B32_E32 9, R_IMM(5), 2
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 9

    ; lane%8 selects V token within each group of 8. Bit 3 selects its 16-byte column panel.
    R4_V_AND_B32_E32 8, R_IMM(7), 1
    R4_V_MUL_LO_U32 8, R_VSRC(8), 29
    R4_V_AND_B32_E32 7, R_IMM(8), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(1), 7
    R4_V_ADD_NC_U32_E32 8, R_VSRC(7), 8
    R4_S_MOV_B32_LIT     29, V_LDS_BASE
    R4_V_ADD_NC_U32_E32  8, 29, 8

    R4_S_LSHL_B32        38, 26, R_IMM(9)
    R4_S_MOV_B32_LIT     29, P_LDS_BASE
    R4_S_ADD_CO_U32      38, 38, 29

    R4_S_MOV_B32_LIT     36, 0x00007FFF
    R4_S_MOV_B32_LIT 78, 0x07060302
    R4_S_MOV_B32_LIT     37, 0xFFFF0000

    ; Ring bounds & Split-KV range [k_start (s35) .. k_end (s34))
    R4_S_MOV_B32_LIT     31, 2048
    R4_S_MOV_B32         32, R_IMM(0)               ; s32 = ring_begin
    R4_S_CMP_GE_U32      28, 31
    R4_S_CBRANCH_SCC0    .rb_win_ok
    R4_S_SUB_CO_U32      32, 28, 31
.rb_win_ok:
    R4_S_CMP_LT_U32      32, 23
    R4_S_CBRANCH_SCC0    .rb_ok
    R4_S_MOV_B32         32, 23
.rb_ok:
    R4_S_MOV_B32         33, R_IMM(0)               ; s33 = n_ring
    R4_S_CMP_LT_U32      32, 28
    R4_S_CBRANCH_SCC0    .rb_len_ok
    R4_S_SUB_CO_U32      33, 28, 32
.rb_len_ok:
    R4_S_ADD_CO_U32      34, 33, R_IMM(8)           ; s34 = total_keys = n_ring + 8

    ; n_tiles = (total_keys + 15) >> 4 -> s29
    R4_S_ADD_CO_U32      29, 34, R_IMM(15)
    R4_S_LSHR_B32        29, 29, R_IMM(4)
    ; tiles_per_split -> s30
    R4_S_CMP_EQ_U32      66, R_IMM(32)
    R4_S_CBRANCH_SCC1    .tps_32
    R4_S_CMP_EQ_U32      66, R_IMM(16)
    R4_S_CBRANCH_SCC1    .tps_16
    R4_S_CMP_EQ_U32      66, R_IMM(8)
    R4_S_CBRANCH_SCC1    .tps_8
    R4_S_CMP_EQ_U32      66, R_IMM(4)
    R4_S_CBRANCH_SCC1    .tps_4
    R4_S_CMP_EQ_U32      66, R_IMM(3)
    R4_S_CBRANCH_SCC1    .tps_3
    R4_S_ADD_CO_U32      30, 29, R_IMM(1)
    R4_S_LSHR_B32        30, 30, R_IMM(1)
    R4_S_BRANCH          .tps_ok
.tps_32:
    R4_S_ADD_CO_U32      30, 29, R_IMM(31)
    R4_S_LSHR_B32        30, 30, R_IMM(5)
    R4_S_BRANCH          .tps_ok
.tps_16:
    R4_S_ADD_CO_U32      30, 29, R_IMM(15)
    R4_S_LSHR_B32        30, 30, R_IMM(4)
    R4_S_BRANCH          .tps_ok
.tps_8:
    R4_S_ADD_CO_U32      30, 29, R_IMM(7)
    R4_S_LSHR_B32        30, 30, R_IMM(3)
    R4_S_BRANCH          .tps_ok
.tps_4:
    R4_S_ADD_CO_U32      30, 29, R_IMM(3)
    R4_S_LSHR_B32        30, 30, R_IMM(2)
    R4_S_BRANCH          .tps_ok
.tps_3:
    R4_S_ADD_CO_U32      30, 29, R_IMM(2)
    R4_S_MOV_B32_LIT     31, 0xAAAB
    R4_S_MUL_I32         30, 30, 31
    R4_S_LSHR_B32        30, 30, R_IMM(17)
.tps_ok:
    R4_S_MUL_I32         35, 67, 30
    R4_S_LSHL_B32        35, 35, R_IMM(4)           ; s35 = k_start
    R4_S_ADD_CO_U32      29, 67, R_IMM(1)
    R4_S_MUL_I32         29, 29, 30
    R4_S_LSHL_B32        29, 29, R_IMM(4)           ; s29 = k_end_cand
    R4_S_CMP_LT_U32      29, 34
    R4_S_CBRANCH_SCC0    .kend_ok
    R4_S_MOV_B32         34, 29                     ; s34 = k_end = min(total_keys, k_end_cand)
.kend_ok:

    ; Initialize m[0..7]=-1e30f, l[0..7]=0.0f
    %assign _m 0
    %rep 8
    R4_S_MOV_B32_LIT     (48 + _m), 0xF1800000
    R4_S_MOV_B32         (56 + _m), R_IMM(0)
    %assign _m _m + 1
    %endrep

    ; Early exit for empty split (k_start >= k_end): just write l=0 to ml_part!
    R4_S_CMP_LT_U32      35, 34
    R4_S_CBRANCH_SCC1    .split_active
    R4_S_BRANCH          .store_ml_only

.split_active:
    ; Preload Q[req_idx*8 + 0..7, h_global, 0..127] -> BF16 WMMA A-layout in v[16..47]
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        29, 2,  R_IMM(16)          ; req_idx * 8 * 16 * 512 = req_idx * 65536
    R4_S_LSHL_B32        30, 68, R_IMM(12)          ; kv_h * 8 * 512 = kv_h * 4096
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_LSHL_B32        30, 26, R_IMM(9)           ; h_local * 512
    R4_S_ADD_CO_U32      29, 29, 30
%else
    R4_S_LSHL_B32        29, 2,  R_IMM(15)
    R4_S_LSHL_B32        30, 26, R_IMM(9)
    R4_S_ADD_CO_U32      29, 29, 30
%endif
    R4_S_ADD_CO_U32      6,  6,  29
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    %assign _r 16
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32_LIT     30, 0x3E0293EE
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .q_ld_done

%ifdef MS_SPX_TP4
    R4_V_LSHLREV_B32_E32 9,  R_IMM(13), 1           ; lane_row * (16 * 512) = lane_row * 8192
%else
    R4_V_LSHLREV_B32_E32 9,  R_IMM(12), 1
%endif
    R4_V_LSHLREV_B32_E32 10, R_IMM(6),  2
    R4_V_ADD_NC_U32_E32  9,  R_VSRC(9), 10

    R4_GLOBAL_LOAD_B128 64, 9, 6, 0
    R4_GLOBAL_LOAD_B128 68, 9, 6, 16
    R4_GLOBAL_LOAD_B128 72, 9, 6, 32
    R4_GLOBAL_LOAD_B128 76, 9, 6, 48
    R4_GLOBAL_LOAD_B128 80, 9, 6, 128
    R4_GLOBAL_LOAD_B128 84, 9, 6, 144
    R4_GLOBAL_LOAD_B128 88, 9, 6, 160
    R4_GLOBAL_LOAD_B128 92, 9, 6, 176
    R4_GLOBAL_LOAD_B128 96, 9, 6, 256
    R4_GLOBAL_LOAD_B128 100, 9, 6, 272
    R4_GLOBAL_LOAD_B128 104, 9, 6, 288
    R4_GLOBAL_LOAD_B128 108, 9, 6, 304
    R4_GLOBAL_LOAD_B128 112, 9, 6, 384
    R4_GLOBAL_LOAD_B128 116, 9, 6, 400
    R4_GLOBAL_LOAD_B128 120, 9, 6, 416
    R4_GLOBAL_LOAD_B128 124, 9, 6, 432
    R4_S_WAIT_LOADCNT 0
    R4_V_MUL_F32_E32 64,30,64
    R4_V_MUL_F32_E32 65,30,65
    R4_V_MUL_F32_E32 66,30,66
    R4_V_MUL_F32_E32 67,30,67
    R4_V_MUL_F32_E32 68,30,68
    R4_V_MUL_F32_E32 69,30,69
    R4_V_MUL_F32_E32 70,30,70
    R4_V_MUL_F32_E32 71,30,71
    R4_V_MUL_F32_E32 72,30,72
    R4_V_MUL_F32_E32 73,30,73
    R4_V_MUL_F32_E32 74,30,74
    R4_V_MUL_F32_E32 75,30,75
    R4_V_MUL_F32_E32 76,30,76
    R4_V_MUL_F32_E32 77,30,77
    R4_V_MUL_F32_E32 78,30,78
    R4_V_MUL_F32_E32 79,30,79
    R4_V_MUL_F32_E32 80,30,80
    R4_V_MUL_F32_E32 81,30,81
    R4_V_MUL_F32_E32 82,30,82
    R4_V_MUL_F32_E32 83,30,83
    R4_V_MUL_F32_E32 84,30,84
    R4_V_MUL_F32_E32 85,30,85
    R4_V_MUL_F32_E32 86,30,86
    R4_V_MUL_F32_E32 87,30,87
    R4_V_MUL_F32_E32 88,30,88
    R4_V_MUL_F32_E32 89,30,89
    R4_V_MUL_F32_E32 90,30,90
    R4_V_MUL_F32_E32 91,30,91
    R4_V_MUL_F32_E32 92,30,92
    R4_V_MUL_F32_E32 93,30,93
    R4_V_MUL_F32_E32 94,30,94
    R4_V_MUL_F32_E32 95,30,95
    R4_V_MUL_F32_E32 96,30,96
    R4_V_MUL_F32_E32 97,30,97
    R4_V_MUL_F32_E32 98,30,98
    R4_V_MUL_F32_E32 99,30,99
    R4_V_MUL_F32_E32 100,30,100
    R4_V_MUL_F32_E32 101,30,101
    R4_V_MUL_F32_E32 102,30,102
    R4_V_MUL_F32_E32 103,30,103
    R4_V_MUL_F32_E32 104,30,104
    R4_V_MUL_F32_E32 105,30,105
    R4_V_MUL_F32_E32 106,30,106
    R4_V_MUL_F32_E32 107,30,107
    R4_V_MUL_F32_E32 108,30,108
    R4_V_MUL_F32_E32 109,30,109
    R4_V_MUL_F32_E32 110,30,110
    R4_V_MUL_F32_E32 111,30,111
    R4_V_MUL_F32_E32 112,30,112
    R4_V_MUL_F32_E32 113,30,113
    R4_V_MUL_F32_E32 114,30,114
    R4_V_MUL_F32_E32 115,30,115
    R4_V_MUL_F32_E32 116,30,116
    R4_V_MUL_F32_E32 117,30,117
    R4_V_MUL_F32_E32 118,30,118
    R4_V_MUL_F32_E32 119,30,119
    R4_V_MUL_F32_E32 120,30,120
    R4_V_MUL_F32_E32 121,30,121
    R4_V_MUL_F32_E32 122,30,122
    R4_V_MUL_F32_E32 123,30,123
    R4_V_MUL_F32_E32 124,30,124
    R4_V_MUL_F32_E32 125,30,125
    R4_V_MUL_F32_E32 126,30,126
    R4_V_MUL_F32_E32 127,30,127
    PACK_2F32_BF16 16,64,65
    PACK_2F32_BF16 17,66,67
    PACK_2F32_BF16 18,68,69
    PACK_2F32_BF16 19,70,71
    PACK_2F32_BF16 20,72,73
    PACK_2F32_BF16 21,74,75
    PACK_2F32_BF16 22,76,77
    PACK_2F32_BF16 23,78,79
    PACK_2F32_BF16 24,80,81
    PACK_2F32_BF16 25,82,83
    PACK_2F32_BF16 26,84,85
    PACK_2F32_BF16 27,86,87
    PACK_2F32_BF16 28,88,89
    PACK_2F32_BF16 29,90,91
    PACK_2F32_BF16 30,92,93
    PACK_2F32_BF16 31,94,95
    PACK_2F32_BF16 32,96,97
    PACK_2F32_BF16 33,98,99
    PACK_2F32_BF16 34,100,101
    PACK_2F32_BF16 35,102,103
    PACK_2F32_BF16 36,104,105
    PACK_2F32_BF16 37,106,107
    PACK_2F32_BF16 38,108,109
    PACK_2F32_BF16 39,110,111
    PACK_2F32_BF16 40,112,113
    PACK_2F32_BF16 41,114,115
    PACK_2F32_BF16 42,116,117
    PACK_2F32_BF16 43,118,119
    PACK_2F32_BF16 44,120,121
    PACK_2F32_BF16 45,122,123
    PACK_2F32_BF16 46,124,125
    PACK_2F32_BF16 47,126,127
.q_ld_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    %assign _r 64
    %rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; Main 16-Key Tile Loop (k_base = k_start, +16, ... < k_end)
    ; ========================================================================
.tile_lp:
    R4_S_CMP_LT_U32      35, 34
    R4_S_CBRANCH_SCC0    .tiles_done

    R4_V_ADD_NC_U32_E32  9, 35, 3
%ifdef MS_SPX_TP4
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 4            ; BF16: 8 dims = 16 bytes
    %assign _r 48
    %rep 4
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    R4_V_MOV_B32_E32     (_r + 8), R_IMM(0)
    %assign _r _r + 1
    %endrep
%else
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 4
    %assign _r 48
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
%endif

    ; Case A: k_idx < n_ring
    R4_V_CMP_GT_U32_E32  33, 9
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .kv_ring_done

    R4_V_ADD_NC_U32_E32  11, 32, 9
    R4_S_MOV_B32_LIT     29, 2047
    R4_V_AND_B32_E32     12, 29, 11
    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 12           ; TP4 BF16: 2*256=512 B/tok; TP8 F32: 1*512=512 B/tok
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 10

    R4_V_CMP_GT_U32_E32  24, 11
    R4_S_AND_SAVEEXEC_B32 46, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .kv_ring_own
    R4_GLOBAL_LOAD_B128  48, 12, 16, 0
%ifndef MS_SPX_TP4
    R4_GLOBAL_LOAD_B128  52, 12, 16, 16
%endif
    R4_GLOBAL_LOAD_B128  56, 12, 18, 0
%ifndef MS_SPX_TP4
    R4_GLOBAL_LOAD_B128  60, 12, 18, 16
%endif
.kv_ring_own:
    R4_S_XOR_B32         S_EXEC_LO, 46, S_EXEC_LO
    R4_S_CBRANCH_EXECZ   .kv_ring_done
    R4_GLOBAL_LOAD_B128  48, 12, 12, 0
%ifndef MS_SPX_TP4
    R4_GLOBAL_LOAD_B128  52, 12, 12, 16
%endif
    R4_GLOBAL_LOAD_B128  56, 12, 14, 0
%ifndef MS_SPX_TP4
    R4_GLOBAL_LOAD_B128  60, 12, 14, 16
%endif
.kv_ring_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; Case B: n_ring <= k_idx < k_end (block keys)
    R4_V_CMP_LE_U32_E32  33, 9
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_CMP_GT_U32_E32  34, 9
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .kv_ld_wait

    R4_S_SUB_CO_U32      29, R_IMM(0), 33
    R4_V_ADD_NC_U32_E32  11, 29, 9
    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 11           ; 512 B/tok (BF16 TP4 / F32 TP8)
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 10
    R4_GLOBAL_LOAD_B128  48, 12, 8,  0
%ifndef MS_SPX_TP4
    R4_GLOBAL_LOAD_B128  52, 12, 8,  16
%endif
    R4_GLOBAL_LOAD_B128  56, 12, 10, 0
%ifndef MS_SPX_TP4
    R4_GLOBAL_LOAD_B128  60, 12, 10, 16
%endif
.kv_ld_wait:
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_WAIT_LOADCNT    0

%ifndef MS_SPX_TP4
    %assign _p 0
    %rep 4
    PACK_2F32_BF16       (48 + _p), (48 + _p * 2), (48 + _p * 2 + 1)
    PACK_2F32_BF16       (56 + _p), (56 + _p * 2), (56 + _p * 2 + 1)
    %assign _p _p + 1
    %endrep
%endif

    R4_DS_STORE_B128     5, 48, K_LDS_BASE
    R4_DS_STORE_B128     5, 56, V_LDS_BASE
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Step 2: S = Q * K^T
    %assign _kc 0
    %rep 4
    R4_DS_LOAD_B128      56, 6, (_kc * 64 + 0)
    R4_DS_LOAD_B128      60, 6, (_kc * 64 + 16)
    R4_S_WAIT_DSCNT      0
        %if _kc == 0
            ; v_wmma_f32_16x16x32_bf16 v[48:55], v[16:23], v[56:63], 0
            dd 0xcc620030,0x1a027110
        %else
    G1250_V_WMMA_F32_16X16X32_BF16 48, (16 + _kc * 8), 56, 48
        %endif
    %assign _kc _kc + 1
    %endrep

    ; Step 3: Online Softmax (wait for WMMA write to v[48:55] before VALU mask!)
    R4_V_ADD_NC_U32_E32  9, 35, 1
    R4_V_CMP_LE_U32_E32  34, 9
    R4_V_MOV_B32_LIT     10, 0xF1800000
    times 1 dd 0x7e000000    ; v_nop. Fourth VALU slot before the mask reads WMMA result v48.
    R4_S_NOP             12
    %assign _m 0
    %rep 8
    R4_V_CNDMASK_B32_E32 (48 + _m), R_VSRC(48 + _m), 10
    %assign _m _m + 1
    %endrep

    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  11, 38, 11

    ; Lower half uses exactly the old order. Only lane zero leaves this reduction.
    R4_V_MOV_B32_E32 56, R_VSRC(48)
    R4_V_MOV_B32_E32 57, R_VSRC(49)
    R4_V_MOV_B32_E32 58, R_VSRC(50)
    R4_V_MOV_B32_E32 59, R_VSRC(51)
    R4_V_MOV_B32_E32 60, R_VSRC(52)
    R4_V_MOV_B32_E32 61, R_VSRC(53)
    R4_V_MOV_B32_E32 62, R_VSRC(54)
    R4_V_MOV_B32_E32 63, R_VSRC(55)
    MOV_XOR 9,56,8
    MOV_XOR 10,57,8
    MOV_XOR 12,58,8
    MOV_XOR 13,59,8
    R4_V_MAX_NUM_F32_E32 56, R_VSRC(56), 9
    R4_V_MAX_NUM_F32_E32 57, R_VSRC(57), 10
    R4_V_MAX_NUM_F32_E32 58, R_VSRC(58), 12
    R4_V_MAX_NUM_F32_E32 59, R_VSRC(59), 13
    MOV_XOR 9,60,8
    MOV_XOR 10,61,8
    MOV_XOR 12,62,8
    MOV_XOR 13,63,8
    R4_V_MAX_NUM_F32_E32 60, R_VSRC(60), 9
    R4_V_MAX_NUM_F32_E32 61, R_VSRC(61), 10
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(62), 12
    R4_V_MAX_NUM_F32_E32 63, R_VSRC(63), 13
    MOV_XOR 9,56,4
    MOV_XOR 10,57,4
    MOV_XOR 12,58,4
    MOV_XOR 13,59,4
    R4_V_MAX_NUM_F32_E32 56, R_VSRC(56), 9
    R4_V_MAX_NUM_F32_E32 57, R_VSRC(57), 10
    R4_V_MAX_NUM_F32_E32 58, R_VSRC(58), 12
    R4_V_MAX_NUM_F32_E32 59, R_VSRC(59), 13
    MOV_XOR 9,60,4
    MOV_XOR 10,61,4
    MOV_XOR 12,62,4
    MOV_XOR 13,63,4
    R4_V_MAX_NUM_F32_E32 60, R_VSRC(60), 9
    R4_V_MAX_NUM_F32_E32 61, R_VSRC(61), 10
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(62), 12
    R4_V_MAX_NUM_F32_E32 63, R_VSRC(63), 13
    MOV_XOR 9,56,2
    MOV_XOR 10,57,2
    MOV_XOR 12,58,2
    MOV_XOR 13,59,2
    R4_V_MAX_NUM_F32_E32 56, R_VSRC(56), 9
    R4_V_MAX_NUM_F32_E32 57, R_VSRC(57), 10
    R4_V_MAX_NUM_F32_E32 58, R_VSRC(58), 12
    R4_V_MAX_NUM_F32_E32 59, R_VSRC(59), 13
    MOV_XOR 9,60,2
    MOV_XOR 10,61,2
    MOV_XOR 12,62,2
    MOV_XOR 13,63,2
    R4_V_MAX_NUM_F32_E32 60, R_VSRC(60), 9
    R4_V_MAX_NUM_F32_E32 61, R_VSRC(61), 10
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(62), 12
    R4_V_MAX_NUM_F32_E32 63, R_VSRC(63), 13
    MOV_XOR 9,56,1
    MOV_XOR 10,57,1
    MOV_XOR 12,58,1
    MOV_XOR 13,59,1
    R4_V_MAX_NUM_F32_E32 56, R_VSRC(56), 9
    R4_V_MAX_NUM_F32_E32 57, R_VSRC(57), 10
    R4_V_MAX_NUM_F32_E32 58, R_VSRC(58), 12
    R4_V_MAX_NUM_F32_E32 59, R_VSRC(59), 13
    MOV_XOR 9,60,1
    MOV_XOR 10,61,1
    MOV_XOR 12,62,1
    MOV_XOR 13,63,1
    R4_V_MAX_NUM_F32_E32 60, R_VSRC(60), 9
    R4_V_MAX_NUM_F32_E32 61, R_VSRC(61), 10
    R4_V_MAX_NUM_F32_E32 62, R_VSRC(62), 12
    R4_V_MAX_NUM_F32_E32 63, R_VSRC(63), 13
    %assign _m 0
    %rep 8
        R4_V_READFIRSTLANE_B32 40, (56 + _m)
        R4_V_MOV_B32_E32     12, (48 + _m)
        R4_V_MAX_NUM_F32_E32 13, 40, 12
        R4_V_SUB_F32_E32     15, (48 + _m), 13
        R4_V_EXP_F32_E32     15, R_VSRC(15)
        R4_V_READFIRSTLANE_B32 (48 + _m), 13
        R4_V_READFIRSTLANE_B32 (70 + _m), 15

        R4_V_SUB_F32_E32     12, R_VSRC(48 + _m), 13
        R4_V_EXP_F32_E32     (48 + _m), R_VSRC(12)

        %assign _dt 0
        %rep 8
        R4_V_MUL_F32_E32     (64 + _dt * 8 + _m), (70 + _m), (64 + _dt * 8 + _m)
        %assign _dt _dt + 1
        %endrep
        %assign _m _m + 1
    %endrep
    ; Lower half uses exactly the old order. Only lane zero leaves this reduction.
    R4_V_MOV_B32_E32 56, R_VSRC(48)
    R4_V_MOV_B32_E32 57, R_VSRC(49)
    R4_V_MOV_B32_E32 58, R_VSRC(50)
    R4_V_MOV_B32_E32 59, R_VSRC(51)
    R4_V_MOV_B32_E32 60, R_VSRC(52)
    R4_V_MOV_B32_E32 61, R_VSRC(53)
    R4_V_MOV_B32_E32 62, R_VSRC(54)
    R4_V_MOV_B32_E32 63, R_VSRC(55)
    MOV_XOR 9,56,8
    MOV_XOR 10,57,8
    MOV_XOR 12,58,8
    MOV_XOR 13,59,8
    R4_V_ADD_F32_E32 56, R_VSRC(56), 9
    R4_V_ADD_F32_E32 57, R_VSRC(57), 10
    R4_V_ADD_F32_E32 58, R_VSRC(58), 12
    R4_V_ADD_F32_E32 59, R_VSRC(59), 13
    MOV_XOR 9,60,8
    MOV_XOR 10,61,8
    MOV_XOR 12,62,8
    MOV_XOR 13,63,8
    R4_V_ADD_F32_E32 60, R_VSRC(60), 9
    R4_V_ADD_F32_E32 61, R_VSRC(61), 10
    R4_V_ADD_F32_E32 62, R_VSRC(62), 12
    R4_V_ADD_F32_E32 63, R_VSRC(63), 13
    MOV_XOR 9,56,4
    MOV_XOR 10,57,4
    MOV_XOR 12,58,4
    MOV_XOR 13,59,4
    R4_V_ADD_F32_E32 56, R_VSRC(56), 9
    R4_V_ADD_F32_E32 57, R_VSRC(57), 10
    R4_V_ADD_F32_E32 58, R_VSRC(58), 12
    R4_V_ADD_F32_E32 59, R_VSRC(59), 13
    MOV_XOR 9,60,4
    MOV_XOR 10,61,4
    MOV_XOR 12,62,4
    MOV_XOR 13,63,4
    R4_V_ADD_F32_E32 60, R_VSRC(60), 9
    R4_V_ADD_F32_E32 61, R_VSRC(61), 10
    R4_V_ADD_F32_E32 62, R_VSRC(62), 12
    R4_V_ADD_F32_E32 63, R_VSRC(63), 13
    MOV_XOR 9,56,2
    MOV_XOR 10,57,2
    MOV_XOR 12,58,2
    MOV_XOR 13,59,2
    R4_V_ADD_F32_E32 56, R_VSRC(56), 9
    R4_V_ADD_F32_E32 57, R_VSRC(57), 10
    R4_V_ADD_F32_E32 58, R_VSRC(58), 12
    R4_V_ADD_F32_E32 59, R_VSRC(59), 13
    MOV_XOR 9,60,2
    MOV_XOR 10,61,2
    MOV_XOR 12,62,2
    MOV_XOR 13,63,2
    R4_V_ADD_F32_E32 60, R_VSRC(60), 9
    R4_V_ADD_F32_E32 61, R_VSRC(61), 10
    R4_V_ADD_F32_E32 62, R_VSRC(62), 12
    R4_V_ADD_F32_E32 63, R_VSRC(63), 13
    MOV_XOR 9,56,1
    MOV_XOR 10,57,1
    MOV_XOR 12,58,1
    MOV_XOR 13,59,1
    R4_V_ADD_F32_E32 56, R_VSRC(56), 9
    R4_V_ADD_F32_E32 57, R_VSRC(57), 10
    R4_V_ADD_F32_E32 58, R_VSRC(58), 12
    R4_V_ADD_F32_E32 59, R_VSRC(59), 13
    MOV_XOR 9,60,1
    MOV_XOR 10,61,1
    MOV_XOR 12,62,1
    MOV_XOR 13,63,1
    R4_V_ADD_F32_E32 60, R_VSRC(60), 9
    R4_V_ADD_F32_E32 61, R_VSRC(61), 10
    R4_V_ADD_F32_E32 62, R_VSRC(62), 12
    R4_V_ADD_F32_E32 63, R_VSRC(63), 13
    %assign _m 0
    %rep 8
        R4_V_MOV_B32_E32 15, (70 + _m)
        R4_V_FMA_F32 12, (56 + _m), R_VSRC(15), R_VSRC(56 + _m)
        R4_V_READFIRSTLANE_B32 (56 + _m), 12
        %assign _m _m + 1
    %endrep
        R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
        R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    %assign _m 0
    %rep 8
        R4_DS_STORE_B32      11, (48 + _m), (_m * 64)
        %assign _m _m + 1
    %endrep
        R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_WAIT_DSCNT      0

    ; Step 4: Load P -> WMMA A-layout
    %assign _r 48
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p_a_done

    R4_V_LSHLREV_B32_E32 11, R_IMM(6), 1
    R4_V_ADD_NC_U32_E32  11, 38, 11
    R4_DS_LOAD_B128      56, 11, 0
    R4_DS_LOAD_B128      60, 11, 16
    R4_S_WAIT_DSCNT      0
    PACK_2F32_BF16       48, 56, 57
    PACK_2F32_BF16       49, 58, 59
    PACK_2F32_BF16       50, 60, 61
    PACK_2F32_BF16       51, 62, 63

    R4_DS_LOAD_B128      56, 11, 32
    R4_DS_LOAD_B128      60, 11, 48
    R4_S_WAIT_DSCNT      0
    PACK_2F32_BF16       52, 56, 57
    PACK_2F32_BF16       53, 58, 59
    PACK_2F32_BF16       54, 60, 61
    PACK_2F32_BF16       55, 62, 63
.p_a_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; Step 5: O += P * V
        %assign _r 56
        %rep 8
        R4_V_MOV_B32_E32     _r, R_IMM(0)
        %assign _r _r + 1
        %endrep
    %assign _dt 0
    %rep 8

        R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
        R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
        ; EXEC low 16 only, the other half stays zero.
        dd 0xdbf00000 | (_dt*32)
        dd (56<<24) | 8
        dd 0xdbf00000 | (_dt*32+8*KV_ROW_STRIDE)
        dd (60<<24) | 8
        R4_S_WAIT_DSCNT 0
        R4_S_MOV_B32         S_EXEC_LO, 45

        G1250_V_WMMA_F32_16X16X32_BF16 (64 + _dt * 8), 48, 56, (64 + _dt * 8)
        %if _dt < 7
            times 4 dd 0x7e000000    ; v_nop. Protect v56 before the next V tile.
        %else
            times 2 dd 0x7e000000    ; v_nop. Two more VALU slots precede v48 reuse on the loop edge.
        %endif
        %assign _dt _dt + 1
    %endrep

    R4_S_BARRIER
    R4_S_ADD_CO_U32      35, 35, R_IMM(16)
    R4_S_BRANCH          .tile_lp

.tiles_done:
    ; Store O_part[tgid, m=0..7, h, d=0..127] (F32, stride per tgid = 32768 B, per m = 4096 B, per h = 512 B)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    R4_S_LSHL_B32        29, 3,  R_IMM(15)          ; tgid * 32768
    R4_S_LSHL_B32        30, 26, R_IMM(9)           ; h * 512
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 1            ; v10 = lane_row * 4 (F32 offset)

    %assign _m 0
    %rep 8
        %assign _dt 0
        %rep 8
        R4_GLOBAL_STORE_B32  10, (64 + _dt * 8 + _m), 4, (_m * 4096 + _dt * 64)
        %assign _dt _dt + 1
        %endrep
        %assign _m _m + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 45

.store_ml_only:
    ; Lane 0 of each wave h stores ml_part[tgid, m=0..7, h, 0..1] (stride per tgid=512B, per m=64B, per h=8B)
    R4_V_AND_B32_E32     9, R_IMM(31), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .exit

    R4_S_LSHL_B32        29, 3,  R_IMM(9)           ; tgid * 512
    R4_S_LSHL_B32        30, 26, R_IMM(3)           ; h * 8
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_ADD_CO_U32      64, 64, 29
    R4_S_ADD_CO_CI_U32   65, 65, R_IMM(0)

    R4_V_MOV_B32_E32     10, R_IMM(0)
    %assign _m 0
    %rep 8
    R4_V_MOV_B32_E32     12, (48 + _m)
    R4_V_MOV_B32_E32     13, (56 + _m)
    R4_GLOBAL_STORE_B32  10, 12, 64, (_m * 64 + 0)
    R4_GLOBAL_STORE_B32  10, 13, 64, (_m * 64 + 4)
    %assign _m _m + 1
    %endrep

    R4_S_WAIT_STORECNT   0
.exit:
    R4_S_ENDPGM
