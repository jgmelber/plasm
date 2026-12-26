; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; muse_glimmer/kernels/k_gqa_splitkv_s1_kv8.asm
; Pure-NASM RDNA4 (gfx1201) 8-Wave Cooperative BQ=8 Split-KV Flash-GQA Stage 1
; reading Sushi 8.5-bit Affine KV8 Cache (bits=8, group_size=64, 272 B/pos)
; (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV, XOR-swizzle K LDS)
;
; Accelerates BOTH:
;   1. Single-slot B=16 DFlash-2 verify (n_splits=16 -> 64 WGs, 100% CU saturation,
;      8x KV DRAM reuse instead of 16x unshared scalar reads -> ~2x 16K-128K decode)
;   2. 16K-128K Global Prefill (n_splits=4 -> 512 WGs @ PF_C=512, 3 WGs/CU + 0 stragglers)
;
; Kernarg (64B):
;   +0x00: u64 O_part       (float[n_splits, B, 32, 128], split_stride = B * 16384 B)
;   +0x08: u64 qkvg         (float[B, 8704], Q at +0, stride 34816 B)
;   +0x10: u64 K_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x18: u64 V_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x20: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x28: u32 is_swa
;   +0x2C: u32 slot_bytes
;   +0x30: u32 B
;   +0x34: u32 log2_splits  (1, 2, 3, or 4 -> n_splits = 2, 4, 8, or 16)
;   +0x38: u64 ml_part      (float2[n_splits, B, 32], split_stride = B * 256 B)
;   TP builds (68B): +0x40 u32 flags (bit 0: no cooperative 8-row blocks: every row takes
;   the per-row path). With 64 splits a per-row split covers max(4, ceil(n_tiles/64))
;   tiles of that row, so its result does not depend on the other rows.
; Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * (1 << log2_splits) * 256,
;         lds_bytes = 16384
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "mg_tp.inc"

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_PK_ADD_F16 3                    ; vdst, src0(9b), src1(9b)
    dd (0xCC0F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; v_pk_fma_f16 vdst, v_q, v_sb, v_sb op_sel:[0,0,1] op_sel_hi:[1,0,1]
%macro R4_V_PK_FMA_F16_SB 3                 ; vdst, vsrc_q, vsrc_sb
    dd (0xCC0E6000 | ((%1) & 0xFF))
    dd (0x08000000 | ((R_VSRC(%3) & 0x1FF) << 18) | ((R_VSRC(%3) & 0x1FF) << 9) | (R_VSRC(%2) & 0x1FF))
%endmacro

%macro DEQUANT8_KV8_TO_F16X2 11
    R4_V_MOV_B32_E32     %11, R_VSRC(%4)
    R4_V_PERM_B32        ((%1) + 3), 44, R_VSRC(%3), 47
    R4_V_PERM_B32        ((%1) + 2), 44, R_VSRC(%3), 46
    R4_V_PERM_B32        ((%1) + 1), 44, R_VSRC(%2), 47
    R4_V_PERM_B32        ((%1) + 0), 44, R_VSRC(%2), 46
    R4_V_PK_ADD_F16      ((%1) + 0), R_VSRC((%1) + 0), 45
    R4_V_PK_ADD_F16      ((%1) + 1), R_VSRC((%1) + 1), 45
    R4_V_PK_ADD_F16      ((%1) + 2), R_VSRC((%1) + 2), 45
    R4_V_PK_ADD_F16      ((%1) + 3), R_VSRC((%1) + 3), 45
    R4_V_PK_FMA_F16_SB   ((%1) + 0), ((%1) + 0), %11
    R4_V_PK_FMA_F16_SB   ((%1) + 1), ((%1) + 1), %11
    R4_V_PK_FMA_F16_SB   ((%1) + 2), ((%1) + 2), %11
    R4_V_PK_FMA_F16_SB   ((%1) + 3), ((%1) + 3), %11
%endmacro

%macro R4_V_WMMA_F32_16X16X16_F16 4         ; vdst(8), src0(4), src1(4), src2(8 or R_IMM(0))
    dd (0xCC404000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_U16 3
    dd (0xD8F00000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_U16_D16_HI 3
    dd (0xDA9C0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro PACK_RNE_F16 4
    R4_V_CVT_F16_F32_E32 %1, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %4, R_VSRC(%3)
    R4_V_AND_B32_E32     %1, 25, %1
    R4_V_LSHLREV_B32_E32 %4, R_IMM(16), %4
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %4
%endmacro

%macro WMMA_PV_PAIR_256 2
    %assign _bo0 ((%1) * 32)
    %assign _bo1 ((%2) * 32)
    R4_DS_LOAD_U16        112, 3, (_bo0 + 0 * 256)
    R4_DS_LOAD_U16        113, 3, (_bo0 + 2 * 256)
    R4_DS_LOAD_U16        114, 3, (_bo0 + 4 * 256)
    R4_DS_LOAD_U16        115, 3, (_bo0 + 6 * 256)
    R4_DS_LOAD_U16        116, 3, (_bo1 + 0 * 256)
    R4_DS_LOAD_U16        117, 3, (_bo1 + 2 * 256)
    R4_DS_LOAD_U16        118, 3, (_bo1 + 4 * 256)
    R4_DS_LOAD_U16        119, 3, (_bo1 + 6 * 256)
    R4_S_WAIT_DSCNT       4
    R4_DS_LOAD_U16_D16_HI 112, 3, (_bo0 + 1 * 256)
    R4_DS_LOAD_U16_D16_HI 113, 3, (_bo0 + 3 * 256)
    R4_DS_LOAD_U16_D16_HI 114, 3, (_bo0 + 5 * 256)
    R4_DS_LOAD_U16_D16_HI 115, 3, (_bo0 + 7 * 256)
    R4_S_WAIT_DSCNT       4
    R4_DS_LOAD_U16_D16_HI 116, 3, (_bo1 + 1 * 256)
    R4_DS_LOAD_U16_D16_HI 117, 3, (_bo1 + 3 * 256)
    R4_DS_LOAD_U16_D16_HI 118, 3, (_bo1 + 5 * 256)
    R4_DS_LOAD_U16_D16_HI 119, 3, (_bo1 + 7 * 256)
    R4_S_WAIT_DSCNT       4
    R4_V_WMMA_F32_16X16X16_F16 (8 + (%1) * 8), R_VSRC(112), R_VSRC(72), R_VSRC(8 + (%1) * 8)
    R4_S_WAIT_DSCNT       0
    R4_V_WMMA_F32_16X16X16_F16 (8 + (%2) * 8), R_VSRC(116), R_VSRC(72), R_VSRC(8 + (%2) * 8)
%endmacro

%macro WMMA_PV_PAIR_128 3
    %assign _bo0 ((%3) * 32)
    %assign _bo1 (((%3) + 1) * 32)
    R4_DS_LOAD_U16        112, 3, (_bo0 + 0 * 128)
    R4_DS_LOAD_U16        113, 3, (_bo0 + 2 * 128)
    R4_DS_LOAD_U16        114, 3, (_bo0 + 4 * 128)
    R4_DS_LOAD_U16        115, 3, (_bo0 + 6 * 128)
    R4_DS_LOAD_U16        116, 3, (_bo1 + 0 * 128)
    R4_DS_LOAD_U16        117, 3, (_bo1 + 2 * 128)
    R4_DS_LOAD_U16        118, 3, (_bo1 + 4 * 128)
    R4_DS_LOAD_U16        119, 3, (_bo1 + 6 * 128)
    R4_S_WAIT_DSCNT       4
    R4_DS_LOAD_U16_D16_HI 112, 3, (_bo0 + 1 * 128)
    R4_DS_LOAD_U16_D16_HI 113, 3, (_bo0 + 3 * 128)
    R4_DS_LOAD_U16_D16_HI 114, 3, (_bo0 + 5 * 128)
    R4_DS_LOAD_U16_D16_HI 115, 3, (_bo0 + 7 * 128)
    R4_S_WAIT_DSCNT       4
    R4_DS_LOAD_U16_D16_HI 116, 3, (_bo1 + 1 * 128)
    R4_DS_LOAD_U16_D16_HI 117, 3, (_bo1 + 3 * 128)
    R4_DS_LOAD_U16_D16_HI 118, 3, (_bo1 + 5 * 128)
    R4_DS_LOAD_U16_D16_HI 119, 3, (_bo1 + 7 * 128)
    R4_S_WAIT_DSCNT       4
    R4_V_WMMA_F32_16X16X16_F16 (8 + (%1) * 8), R_VSRC(112), R_VSRC(72), R_VSRC(8 + (%1) * 8)
    R4_S_WAIT_DSCNT       0
    R4_V_WMMA_F32_16X16X16_F16 (8 + (%2) * 8), R_VSRC(116), R_VSRC(72), R_VSRC(8 + (%2) * 8)
%endmacro

%macro ONLINE_SOFTMAX_RESCALE 1
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 113, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 115, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 113
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 114
    R4_DS_BPERMUTE_B32   113, 4, 112
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 113

    R4_V_CMP_LT_F32_E32  R_VSRC(5), 112
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_MAX_NUM_F32_E32 117, R_VSRC(5), 112
    R4_V_SUB_F32_E32     116, R_VSRC(5), 117
    R4_V_MUL_F32_LIT     116, 0x3E0295B5, 116
    R4_V_EXP_F32_E32     116, R_VSRC(116)
    R4_V_MOV_B32_E32     5, R_VSRC(117)

%assign _sr 72
%rep 8
    R4_V_SUB_F32_E32     _sr, R_VSRC(_sr), 117
    R4_V_MUL_F32_LIT     _sr, 0x3E0295B5, _sr
    R4_V_EXP_F32_E32     _sr, R_VSRC(_sr)
%assign _sr (_sr + 1)
%endrep

    R4_V_ADD_F32_E32     112, R_VSRC(72), 73
    R4_V_ADD_F32_E32     113, R_VSRC(74), 75
    R4_V_ADD_F32_E32     114, R_VSRC(76), 77
    R4_V_ADD_F32_E32     115, R_VSRC(78), 79
    R4_V_ADD_F32_E32     112, R_VSRC(112), 113
    R4_V_ADD_F32_E32     114, R_VSRC(114), 115
    R4_V_ADD_F32_E32     112, R_VSRC(112), 114
    R4_DS_BPERMUTE_B32   113, 4, 112
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     112, R_VSRC(112), 113

    R4_V_MUL_F32_E32     6, R_VSRC(6), 116
    R4_V_ADD_F32_E32     6, R_VSRC(6), 112

    PACK_RNE_F16         72, 72, 73, 118
    PACK_RNE_F16         73, 74, 75, 118
    PACK_RNE_F16         74, 76, 77, 118
    PACK_RNE_F16         75, 78, 79, 118

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    %1
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    %1
    R4_V_MOV_B32_E32     117, R_VSRC(116)
%assign _sr 8
%rep 32
    R4_V_DUAL_MUL_F32    _sr, R_VSRC(116), _sr, (_sr + 1), R_VSRC(117), (_sr + 1)
%assign _sr (_sr + 2)
%endrep
%1:
    R4_S_MOV_B32         30, R_IMM(0)
%endmacro

%ifdef MG_TP
RDNA4_KERNEL_DESC 256, 68, 16384, 128, 0, 0x80      ; + u32 flags at +0x40
%else
RDNA4_KERNEL_DESC 256, 64, 16384, 128, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=qkvg, s[8:9]=Kc, s[10:11]=Vc
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=row_meta, s14=is_swa, s15=slot_bytes
    R4_S_LOAD_B128       56, 0, 48                  ; s56=B, s57=log2_splits, s[58:59]=ml_part
%ifdef MG_TP
    R4_S_LOAD_B32        67, 0, 64                  ; s67 = flags (bit 0: no cooperative blocks)
%endif
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         38, 56                     ; s38 = B
    R4_S_MOV_B32         60, R_IMM(1)
    R4_S_LSHL_B32        60, 60, 57                 ; s60 = n_splits = 1 << log2_splits
    R4_S_SUB_CO_U32      61, 60, R_IMM(1)
    R4_S_AND_B32         61, 2, 61                  ; s61 = split_id (0 .. n_splits-1)
    R4_S_LSHR_B32        2,  2, 57                  ; s2 = base_tgid

%if MG_LNKV == 2
    R4_S_LSHR_B32        39, 2, R_IMM(1)
    R4_S_LSHL_B32        39, 39, R_IMM(3)           ; s39 = r0 = row_blk * 8 (BQ=8)
    R4_S_AND_B32         18, 2, R_IMM(1)            ; s18 = kvh (0 or 1)
%else
    R4_S_LSHL_B32        39, 2, R_IMM(3)            ; s39 = r0 = row_blk * 8 (one local KV head)
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = kvh = 0
%endif

    ; wave_id = tid >> 5 -> s17 (0..7); row = r0 + wave_id -> s16
    R4_V_LSHRREV_B32_E32 112, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 17, 112
    R4_S_ADD_CO_U32      16, 39, 17                 ; s16 = row

    ; Cooperative eligibility check (8 consecutive rows in 1 slot, span <= 15) (see k_gqa_splitkv_s1_kv8.s)
    R4_S_MOV_B32         40, R_IMM(0)
%ifdef MG_TP
    R4_S_AND_B32         19, 67, R_IMM(1)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .coop_chk_done
%endif
    R4_S_ADD_CO_U32      19, 39, R_IMM(7)
    R4_S_CMP_LT_U32      19, 38
    R4_S_CBRANCH_SCC0    .coop_chk_done

    R4_S_LSHL_B32        19, 39, R_IMM(3)
    R4_S_ADD_CO_U32      32, 12, 19
    R4_S_ADD_CO_CI_U32   33, 13, R_IMM(0)
    R4_S_LOAD_B256       40, 32, 0
    R4_S_LOAD_B256       48, 32, 32
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      41, 43
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 45
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 47
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 49
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 51
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 53
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_EQ_U32      41, 55
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      42, 40
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      44, 42
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      46, 44
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      48, 46
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      50, 48
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      52, 50
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      54, 52
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_SUB_CO_U32      19, 54, 40
    R4_S_CMP_LT_U32      19, R_IMM(16)
    R4_S_CBRANCH_SCC0    .not_coop

    R4_S_MOV_B32         28, 54                     ; s28 = pos_max_wg = p7
    R4_S_MOV_B32         24, 40                     ; s24 = p0
    R4_S_MOV_B32         40, R_IMM(1)               ; s40 = is_coop = 1
    R4_S_BRANCH          .coop_chk_done
.not_coop:
    R4_S_MOV_B32         40, R_IMM(0)
.coop_chk_done:

    R4_S_CMP_LT_U32      16, 38
    R4_S_CBRANCH_SCC1    .row_in_bounds
    R4_S_ENDPGM
.row_in_bounds:

    ; Offset O_part (s[4:5]) += (split_id * B + row) * 16384 + kvh * 8192
    ; Offset ml_part (s[58:59]) += (split_id * B + row) * 256 + kvh * 128
    R4_S_MUL_I32         19, 61, 38
    R4_S_ADD_CO_U32      19, 19, 16                 ; split_id * B + row
    R4_S_LSHL_B32        32, 19, R_IMM(14)          ; * 16384
    R4_S_LSHL_B32        33, 18, R_IMM(13)          ; kvh * 8192
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      4, 4, 32
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        32, 19, R_IMM(8)           ; * 256
    R4_S_LSHL_B32        33, 18, R_IMM(7)           ; kvh * 128
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      58, 58, 32
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)

    ; Fast empty-split exit for fallback splits with split_id > 0
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chk_coop_split
%ifdef MG_TP
    R4_S_BRANCH          .need_compute              ; TP: every split takes a tile range
%else
    R4_S_CMP_EQ_U32      61, R_IMM(0)
    R4_S_CBRANCH_SCC1    .need_compute
    R4_S_BRANCH          .store_empty_ml
%endif

.chk_coop_split:
    ; Compute t_wg_start -> s24 (0 if global, else max(0, p0 - 2047))
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wg_ts_zero
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      24, 19
    R4_S_CBRANCH_SCC0    .wg_ts_zero
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      24, 24, 19
    R4_S_LSHR_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_BRANCH          .wg_ts_done
.wg_ts_zero:
    R4_S_MOV_B32         24, R_IMM(0)
.wg_ts_done:

    ; Compute 16-pos tile range for this split (100% uniform across all 8 waves):
    ;   n_tiles = ((pos_max_wg - t_wg_start) >> 4) + 1 -> s62
    ;   tps     = (n_tiles + n_splits - 1) >> log2_splits -> s63
    ;   tile_lo = split_id * tps -> s64
    ;   tile_hi = min(n_tiles, tile_lo + tps) -> s65
    R4_S_SUB_CO_U32      62, 28, 24
    R4_S_LSHR_B32        62, 62, R_IMM(4)
    R4_S_ADD_CO_U32      62, 62, R_IMM(1)
    R4_S_ADD_CO_U32      63, 62, 60
    R4_S_SUB_CO_U32      63, 63, R_IMM(1)
    R4_S_LSHR_B32        63, 63, 57                 ; tps
    R4_S_MUL_I32         64, 61, 63                 ; tile_lo
    R4_S_CMP_LT_U32      64, 62                     ; tile_lo < n_tiles?
    R4_S_CBRANCH_SCC0    .store_empty_ml            ; uniform empty split -> fast exit
    R4_S_ADD_CO_U32      65, 64, 63                 ; tile_hi = tile_lo + tps
    R4_S_CMP_LT_U32      65, 62
    R4_S_CBRANCH_SCC1    .thi_ok
    R4_S_MOV_B32         65, 62
.thi_ok:
    ; t_blk_start = t_wg_start + (tile_lo << 4) -> s64
    ; t_end_pos   = min(pos_max_wg, t_wg_start + (tile_hi << 4) - 1) -> s28
    R4_S_LSHL_B32        64, 64, R_IMM(4)
    R4_S_ADD_CO_U32      64, 24, 64                 ; s64 = t_blk_start
    R4_S_LSHL_B32        65, 65, R_IMM(4)
    R4_S_ADD_CO_U32      65, 24, 65
    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
    R4_S_CMP_LT_U32      65, 28
    R4_S_CBRANCH_SCC0    .tend_ok
    R4_S_MOV_B32         28, 65
.tend_ok:
    R4_S_MOV_B32         24, 64                     ; s24 = t_blk_start

.need_compute:
    ; Load own {cur_pos (s20), slot_id (s21)}
    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0
    R4_S_WAIT_KMCNT      0

    ; Offset qkvg += row * 34816 + kvh * 8192
    R4_S_MOV_B32_LIT     19, MG_L_QKVG_STRIDE
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHL_B32        32, 18, R_IMM(13)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 64-bit KV8 slot offset + split-array sb_base
    R4_S_MUL_I32         19, 21, 15
    R4_S_MUL_HI_U32      32, 21, 15
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, 32
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, 32

    R4_S_LSHR_B32        19, 15, R_IMM(4)
    R4_COLL_S_MUL_HI_U32_LIT 19, 19, 0xF0F0F0F1
    R4_S_LSHR_B32        19, 19, R_IMM(4)
    R4_S_LSHL_B32        19, 19, R_IMM(8)

    R4_S_LSHL_B32        32, 18, R_IMM(3)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      12, 8, 19                  ; s[12:13] = K_sb_base
    R4_S_ADD_CO_CI_U32   13, 9, R_IMM(0)
    R4_S_ADD_CO_U32      42, 10, 19                 ; s[42:43] = V_sb_base
    R4_S_ADD_CO_CI_U32   43, 11, R_IMM(0)

    R4_S_LSHL_B32        32, 18, R_IMM(7)
    R4_S_ADD_CO_U32      8, 8, 32                   ; s[8:9] = K_q_base
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32                 ; s[10:11] = V_q_base
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Per-lane constants: m = col = lane & 15 -> v1, half -> v74, v4 = (lane ^ 16) * 4
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 112
    R4_V_LSHRREV_B32_E32 74, R_IMM(4), 112
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    ; Load Q [16 Q heads, 128 F32] ONCE -> pack RNE FP16 into v[80:111]
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 74
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75

    R4_S_MOV_B32_LIT     25, 0xFFFF
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  112, 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  116, 72, 6, (_db * 64 + 16)
    R4_S_WAIT_LOADCNT    0
    PACK_RNE_F16         (80 + _db * 4 + 0), 112, 113, 73
    PACK_RNE_F16         (80 + _db * 4 + 1), 114, 115, 73
    PACK_RNE_F16         (80 + _db * 4 + 2), 116, 117, 73
    PACK_RNE_F16         (80 + _db * 4 + 3), 118, 119, 73
%assign _db (_db + 1)
%endrep

    ; Own t_start -> s26
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .own_ts_done
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    .own_ts_done
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      26, 20, 19
.own_ts_done:

%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)               ; first_tile = 1 (stays 1 iff 0 tiles processed)
    R4_S_MOV_B32_LIT     44, 0x64006400             ; {1024.0h, 1024.0h}
    R4_S_MOV_B32_LIT     45, 0xE400E400             ; {-1024.0h, -1024.0h}
    R4_S_MOV_B32_LIT     46, 0x05010500             ; perm bytes 0,1 -> 1024+b
    R4_S_MOV_B32_LIT     47, 0x05030502             ; perm bytes 2,3 -> 1024+b

    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fallback_path

    ; =========================================================================
    ; FAST 8-WAVE COOPERATIVE PATH (XOR-swizzled K LDS + linear V LDS)
    ; =========================================================================
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112
    R4_V_AND_B32_E32     113, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 114, R_IMM(8), 1

    R4_V_XOR_B32_E32     2, R_VSRC(112), 113
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(114), 2

    R4_V_OR_B32_E32      124, R_IMM(2), 112
    R4_V_XOR_B32_E32     124, R_VSRC(124), 113
    R4_V_LSHLREV_B32_E32 124, R_IMM(4), 124
    R4_V_ADD_NC_U32_E32  124, R_VSRC(114), 124

    R4_V_OR_B32_E32      125, R_IMM(4), 112
    R4_V_XOR_B32_E32     125, R_VSRC(125), 113
    R4_V_LSHLREV_B32_E32 125, R_IMM(4), 125
    R4_V_ADD_NC_U32_E32  125, R_VSRC(114), 125

    R4_V_OR_B32_E32      126, R_IMM(6), 112
    R4_V_XOR_B32_E32     126, R_VSRC(126), 113
    R4_V_LSHLREV_B32_E32 126, R_IMM(4), 126
    R4_V_ADD_NC_U32_E32  126, R_VSRC(114), 126

    R4_V_LSHLREV_B32_E32 3, R_IMM(11), 112
    R4_V_LSHLREV_B32_E32 113, R_IMM(1), 1
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_MOV_B32_LIT     113, 4096
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113

    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 0
    R4_V_AND_B32_E32     114, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(8), 113
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 114
    R4_V_ADD_NC_U32_E32  127, R_VSRC(7), 115
    R4_V_MOV_B32_LIT     115, 4096
    R4_V_ADD_NC_U32_E32  127, R_VSRC(127), 115
    R4_V_AND_B32_E32     113, R_IMM(7), 113
    R4_V_XOR_B32_E32     114, R_VSRC(114), 113
    R4_V_LSHLREV_B32_E32 114, R_IMM(4), 114
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 114

.coop_loop:
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  112, 24, 112
    R4_V_CMP_GE_U32_E32  28, 112
    R4_S_MOV_B32         31, S_VCC_LO

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_nowrap
    R4_V_AND_B32_E32     112, 27, 112
.coop_nowrap:
    R4_V_AND_B32_E32     113, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 117, R_IMM(4), 112
    R4_V_LSHRREV_B32_E32 118, R_IMM(3), 113
    R4_V_LSHLREV_B32_E32 118, R_IMM(2), 118
    R4_V_ADD_NC_U32_E32  117, R_VSRC(117), 118

    R4_V_LSHLREV_B32_E32 112, R_IMM(8), 112
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 113
    R4_V_ADD_NC_U32_E32  116, R_VSRC(112), 113

    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      28, 19
    R4_S_CBRANCH_SCC0    .coop_load_part

    R4_GLOBAL_LOAD_B64   112, 116, 8,  0
    R4_GLOBAL_LOAD_B32   114, 117, 12, 0
    R4_GLOBAL_LOAD_B64   120, 116, 10, 0
    R4_GLOBAL_LOAD_B32   122, 117, 42, 0
    R4_S_BRANCH          .coop_k_store

.coop_load_part:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     120, R_IMM(0)
    R4_V_MOV_B32_E32     121, R_IMM(0)
    R4_V_MOV_B32_E32     122, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 32, 31
    R4_GLOBAL_LOAD_B64   112, 116, 8,  0
    R4_GLOBAL_LOAD_B32   114, 117, 12, 0
    R4_GLOBAL_LOAD_B64   120, 116, 10, 0
    R4_GLOBAL_LOAD_B32   122, 117, 42, 0
    R4_S_MOV_B32         S_EXEC_LO, 32

.coop_k_store:
    R4_S_WAIT_LOADCNT    2
    DEQUANT8_KV8_TO_F16X2 112, 112, 113, 114, 72, 73, 74, 75, 76, 77, 78
    R4_DS_STORE_B128     7, 112, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .coop_v_store
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      19, 26
    R4_S_CBRANCH_SCC0    .coop_v_store

    R4_DS_LOAD_B128      112, 2,   0
    R4_DS_LOAD_B128      116, 124, 0
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(112), R_VSRC(80), R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(116), R_VSRC(84), R_VSRC(72)

    R4_DS_LOAD_B128      112, 125, 0
    R4_DS_LOAD_B128      116, 126, 0
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(112), R_VSRC(88), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(116), R_VSRC(92), R_VSRC(72)

    R4_DS_LOAD_B128      112, 2,   128
    R4_DS_LOAD_B128      116, 124, 128
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(112), R_VSRC(96), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(116), R_VSRC(100), R_VSRC(72)

    R4_DS_LOAD_B128      112, 125, 128
    R4_DS_LOAD_B128      116, 126, 128
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(112), R_VSRC(104), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(116), R_VSRC(108), R_VSRC(72)

    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    .coop_mask
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC1    .coop_softmax

.coop_mask:
    R4_V_AND_B32_E32     118, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 118, R_IMM(1), 118
    R4_V_ADD_NC_U32_E32  118, 24, 118
    R4_V_MOV_B32_E32     117, 29
%assign _r 0
%rep 8
    R4_V_CMP_LE_U32_E32  26, 118
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 118
    R4_S_AND_B32         S_VCC_LO, S_VCC_LO, 31
    R4_V_CNDMASK_B32_E32 (72 + _r), R_VSRC(117), (72 + _r)
%if _r < 7
    R4_V_ADD_NC_U32_E32  118, R_IMM(1), 118
%endif
%assign _r (_r + 1)
%endrep

.coop_softmax:
    ONLINE_SOFTMAX_RESCALE .coop_skip_resc

.coop_v_store:
    R4_S_WAIT_LOADCNT    0
    DEQUANT8_KV8_TO_F16X2 120, 120, 121, 122, 112, 113, 114, 115, 116, 117, 118
    R4_DS_STORE_B128     127, 120, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .coop_next_blk
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      19, 26
    R4_S_CBRANCH_SCC0    .coop_next_blk

    WMMA_PV_PAIR_256     0, 1
    WMMA_PV_PAIR_256     2, 3
    WMMA_PV_PAIR_256     4, 5
    WMMA_PV_PAIR_256     6, 7

.coop_next_blk:
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      28, 24
    R4_S_CBRANCH_SCC1    .coop_loop

    R4_S_BARRIER
    R4_S_BRANCH          .split_epilogue

    ; =========================================================================
    ; BARRIER-FREE FALLBACK PATH (split_id == 0 only, private 2 KiB LDS/wave) (see k_gqa_splitkv_s1_i8.s)
    ; =========================================================================
.fallback_path:
    ; Align t_blk to fixed 16-pos grid (same phase as coop path)
    R4_S_LSHR_B32        24, 26, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
%ifdef MG_TP
    ; TP: split this row's 16-pos tiles across the n_splits WGs like the coop path.
    ; s66 = last position of this split (loop bound instead of cur_pos).
    R4_S_SUB_CO_U32      62, 20, 24
    R4_S_LSHR_B32        62, 62, R_IMM(4)
    R4_S_ADD_CO_U32      62, 62, R_IMM(1)           ; n_tiles
    R4_S_CMP_EQ_U32      57, R_IMM(6)
    R4_S_CBRANCH_SCC0    .tps_even
    ; 64 splits: tiles per split from the row's own span (max(4, ceil(n/64))),
    ; so a row's partition and merge order do not depend on the batch
    R4_S_ADD_CO_U32      63, 62, R_IMM(63)
    R4_S_LSHR_B32        63, 63, R_IMM(6)
    R4_S_CMP_LT_U32      63, R_IMM(4)
    R4_S_CBRANCH_SCC0    .tps_ok
    R4_S_MOV_B32         63, R_IMM(4)
    R4_S_BRANCH          .tps_ok
.tps_even:
    R4_S_ADD_CO_U32      63, 62, 60
    R4_S_SUB_CO_U32      63, 63, R_IMM(1)
    R4_S_LSHR_B32        63, 63, 57                 ; tiles per split
.tps_ok:
    R4_S_MUL_I32         64, 61, 63                 ; tile_lo
    R4_S_CMP_LT_U32      64, 62
    R4_S_CBRANCH_SCC0    .store_empty_ml
    R4_S_ADD_CO_U32      65, 64, 63
    R4_S_CMP_LT_U32      65, 62
    R4_S_CBRANCH_SCC1    .fb_thi_ok
    R4_S_MOV_B32         65, 62
.fb_thi_ok:
    R4_S_LSHL_B32        65, 65, R_IMM(4)
    R4_S_ADD_CO_U32      66, 24, 65
    R4_S_SUB_CO_U32      66, 66, R_IMM(1)           ; t_al + tile_hi*16 - 1
    R4_S_CMP_LT_U32      66, 20
    R4_S_CBRANCH_SCC1    .fb_tend_ok
    R4_S_MOV_B32         66, 20
.fb_tend_ok:
    R4_S_LSHL_B32        64, 64, R_IMM(4)
    R4_S_ADD_CO_U32      24, 24, 64                 ; t_blk = t_al + tile_lo*16
%endif
    R4_S_LSHL_B32        32, 17, R_IMM(11)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112

    R4_V_LSHLREV_B32_E32 2, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 112
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 113
    R4_V_ADD_NC_U32_E32  2, 32, 2

    R4_V_LSHLREV_B32_E32 3, R_IMM(10), 112
    R4_V_LSHLREV_B32_E32 113, R_IMM(1), 1
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_ADD_NC_U32_E32  3, 32, 3

    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 112

.fb_loop:
    R4_V_ADD_NC_U32_E32  124, 24, 1                 ; t = t_blk + m
    R4_V_CMP_LE_U32_E32  26, 124                    ; t_start_own <= t?
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 124                    ; cur_pos >= t?
    R4_S_AND_B32         28, S_VCC_LO, 31           ; two-sided valid_kv_mask
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fb_nowrap
    R4_V_AND_B32_E32     124, 27, 124
.fb_nowrap:
    R4_V_LSHLREV_B32_E32 125, R_IMM(4), 124
    R4_V_LSHLREV_B32_E32 124, R_IMM(8), 124
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 7

    R4_V_MOV_B32_E32     126, R_IMM(0)
    R4_V_MOV_B32_E32     127, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B64   126, 125, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0

%assign _db 0
%rep 8
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B64   112, 124, 8, (_db * 16)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
%if _db < 4
    DEQUANT8_KV8_TO_F16X2 112, 112, 113, 126, 116, 117, 118, 119, 120, 121, 122
%else
    DEQUANT8_KV8_TO_F16X2 112, 112, 113, 127, 116, 117, 118, 119, 120, 121, 122
%endif
%if _db == 0
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(112), R_VSRC(80 + _db * 4), R_IMM(0)
%else
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(112), R_VSRC(80 + _db * 4), R_VSRC(72)
%endif
%assign _db (_db + 1)
%endrep

    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    .fb_mask
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC1    .fb_softmax
.fb_mask:
    R4_V_ADD_NC_U32_E32  118, 24, 7                 ; t_blk + half * 8
    R4_V_MOV_B32_E32     117, 29
%assign _r 0
%rep 8
    R4_V_CMP_LE_U32_E32  26, 118
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 118
    R4_S_AND_B32         S_VCC_LO, S_VCC_LO, 31
    R4_V_CNDMASK_B32_E32 (72 + _r), R_VSRC(117), (72 + _r)
%if _r < 7
    R4_V_ADD_NC_U32_E32  118, R_IMM(1), 118
%endif
%assign _r (_r + 1)
%endrep

.fb_softmax:
    ONLINE_SOFTMAX_RESCALE .fb_skip_resc

    R4_V_MOV_B32_E32     126, R_IMM(0)
    R4_V_MOV_B32_E32     127, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B64   126, 125, 42, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0

%assign _db 0
%rep 4
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B64   112, 124, 10, (_db * 16)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
    DEQUANT8_KV8_TO_F16X2 112, 112, 113, 126, 116, 117, 118, 119, 120, 121, 122
    R4_DS_STORE_B128     2, 112, (_db * 32)
%assign _db (_db + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    WMMA_PV_PAIR_128     0, 1, 0
    WMMA_PV_PAIR_128     2, 3, 2

%assign _db 0
%rep 4
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B64   112, 124, 10, (64 + _db * 16)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
    DEQUANT8_KV8_TO_F16X2 112, 112, 113, 127, 116, 117, 118, 119, 120, 121, 122
    R4_DS_STORE_B128     2, 112, (_db * 32)
%assign _db (_db + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    WMMA_PV_PAIR_128     4, 5, 0
    WMMA_PV_PAIR_128     6, 7, 2

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
%ifdef MG_TP
    R4_S_CMP_GE_U32      66, 24
%else
    R4_S_CMP_GE_U32      20, 24
%endif
    R4_S_CBRANCH_SCC1    .fb_loop

    ; =========================================================================
    ; SPLIT-KV EPILOGUE: store (m, l) to ml_part + unnormalized O to O_part (see k_gqa_splitkv_s1_i8.s)
    ; =========================================================================
.split_epilogue:
    R4_V_AND_B32_E32     112, R_IMM(31), 0          ; lane (0..31)
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112         ; lane * 8
    R4_V_CMP_GT_U32_E32  R_IMM(16), 112             ; half == 0 (lanes 0..15)
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0              ; m_part[h]
    R4_GLOBAL_STORE_B32  113, 6, 58, 4              ; l_part[h]
    R4_S_MOV_B32         S_EXEC_LO, 32

    ; If s30 != 0 (0 tiles processed => l_part == 0.0), skip O_part stores
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_o_part
    R4_S_ENDPGM

.store_empty_ml:
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 112
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_ENDPGM

.store_o_part:
    R4_S_LSHL_B32        28, 17, R_IMM(11)          ; wave_id * 2048
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 112           ; v2 = lane * 4 (0..124)
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112         ; half (0 or 1)
    R4_V_LSHLREV_B32_E32 118, R_IMM(7), 1           ; col * 128
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 113         ; half * 32
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_ADD_NC_U32_E32  118, 28, 118

    R4_S_MOV_B32_LIT     29, 128
    R4_S_MOV_B32_LIT     30, 512

%macro STORE_O_CHUNK 1
    %assign _ob0 (8 + (%1) * 16)
    %assign _ob1 (_ob0 + 8)
    R4_DS_STORE_B128     118, (_ob0 + 0), 0
    R4_DS_STORE_B128     118, (_ob0 + 4), 16
    R4_DS_STORE_B128     118, (_ob1 + 0), 64
    R4_DS_STORE_B128     118, (_ob1 + 4), 80
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_NC_U32_E32  7, 28, 2
    R4_S_MOV_B32         24, 4                      ; O_part base copy
    R4_S_MOV_B32         25, 5
    R4_S_MOV_B32         26, R_IMM(0)               ; h_local = 0..15
%%och_lp:
    R4_DS_LOAD_B32       114, 7, 0
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  2, 114, 24, ((%1) * 128)   ; 128B coalesced store
    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_S_ADD_CO_U32      24, 24, 30                 ; O_part += 512 (next Q head)
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, R_IMM(16)
    R4_S_CBRANCH_SCC1    %%och_lp
%endmacro

    STORE_O_CHUNK        0
    STORE_O_CHUNK        1
    STORE_O_CHUNK        2
    STORE_O_CHUNK        3

    R4_S_ENDPGM
