; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; muse_glimmer/kernels/k_gqa_dec_sk_s1_kv8.asm
; Split-KV GQA decode attention, stage 1 (32 Q / 2 KV heads, HD=128, 8.5-bit KV8)
;
; One Wave32 work-group per (row, kv head, KV chunk). The 16 Q heads that share
; a KV head are the WMMA N dimension against 16-position K tiles:
;   S^T[16 pos, 16 heads] = K_tile[16 pos, 128] x Q^T[128, 16 heads]  (16 WMMA: Q = Q_hi + Q_lo F16)
;   O^T[128, 16 heads]   += V_tile^T[128, 16 pos] x P[16 pos, 16 heads] (16 WMMA: P = P_hi + P_lo F16)
; with the same 16-position tile grid, masking and online softmax as the
; k_gqa_splitkv_s1 per-wave path.
;
; Chunks are fixed (1 << log2_chunk) position ranges on the absolute position
; grid, numbered from the chunk holding the row's first visible position. A
; row's partition therefore depends only on its own position (and is_swa), so
; results are independent of the batch it runs in. Chunks past the row's
; position write l = 0, which k_gqa_dec_sk_s2 skips exactly.
;
; Kernarg (80B):
;   +0x00: u64 O_part       (per (split, row, kvh): 8 KiB in WMMA accumulator
;                            layout, offset ((split * B + row) * 2 + kvh) * 8192)
;   +0x08: u64 qkvg         (float[B, 8704], Q at +0, stride 34816 B)
;   +0x10: u64 K_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x18: u64 V_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x20: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x28: u32 is_swa
;   +0x2C: u32 slot_bytes
;   +0x30: u32 B
;   +0x34: u32 log2_chunk   (positions per split = 1 << log2_chunk, >= 4)
;   +0x38: u64 ml_part      (float2[n_splits, B, 32], split_stride = B * 256 B)
;   +0x40: u32 log2_rows    (row field width: B <= 1 << log2_rows)
;   +0x44: u32 finalize     (1 iff n_splits == 1: write gated Q8_1 output here, no stage 2)
;   +0x48: u64 out_q8       (Q8_1[B, 128], stride 5120 B; read iff finalize)
; Launch: block_x = 32, grid_x = n_splits * (1 << log2_rows) * 2 * 32,
;         lds_bytes = 4096. tgid = (split << (log2_rows + 1)) | (row << 1) | kvh
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

; Conservative build (make KDEFS=-DMG_SAFE_LOADCNT): every partial s_wait_loadcnt becomes 0,
; for use if in-order load completion is ever in doubt. Outputs are identical either way.
%ifdef MG_SAFE_LOADCNT
%define SAFE_CNT(n) 0
%else
%define SAFE_CNT(n) (n)
%endif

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

; Packed FP16 dequantize: 8 u8s (v_lo, v_hi) + packed f16x2 v_sb -> 4 f16x2 in vdst..vdst+3.
; Uses s48=0x64006400, s49=0xE400E400, s50=0x05010500, s51=0x05030502.
%macro DEQUANT8_KV8_PK_F16X2 4              ; vdst4, v_lo, v_hi, v_sb
    R4_V_PERM_B32        ((%1) + 3), 48, R_VSRC(%3), 51
    R4_V_PERM_B32        ((%1) + 2), 48, R_VSRC(%3), 50
    R4_V_PERM_B32        ((%1) + 1), 48, R_VSRC(%2), 51
    R4_V_PERM_B32        ((%1) + 0), 48, R_VSRC(%2), 50
    R4_V_PK_ADD_F16      ((%1) + 0), R_VSRC((%1) + 0), 49
    R4_V_PK_ADD_F16      ((%1) + 1), R_VSRC((%1) + 1), 49
    R4_V_PK_ADD_F16      ((%1) + 2), R_VSRC((%1) + 2), 49
    R4_V_PK_ADD_F16      ((%1) + 3), R_VSRC((%1) + 3), 49
    R4_V_PK_FMA_F16_SB   ((%1) + 0), ((%1) + 0), %4
    R4_V_PK_FMA_F16_SB   ((%1) + 1), ((%1) + 1), %4
    R4_V_PK_FMA_F16_SB   ((%1) + 2), ((%1) + 2), %4
    R4_V_PK_FMA_F16_SB   ((%1) + 3), ((%1) + 3), %4
%endmacro

%macro R4_V_WMMA_F32_16X16X16_F16 4         ; vdst(8), src0(4), src1(4), src2(8 or R_IMM(0))
    dd (0xCC404000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_GLOBAL_STORE_B64 4                ; vaddr, vdata(2), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_GLOBAL_STORE_B128 4               ; vaddr, vdata(4), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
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

; Split two F32 values a, b into packed RNE F16 hi = (f16(a), f16(b)) and lo = (f16(a - hi_a), f16(b - hi_b)).
; Clobbers a, b, v73, v75..v77 (callers only use this before the tile loop). hi must be < v128.
%macro PACK_HILO_F16 4                      ; hi, lo, a, b
    R4_V_CVT_F16_F32_E32 73, R_VSRC(%3)
    R4_V_CVT_F32_F16_E32 75, R_VSRC(73)
    R4_V_SUB_F32_E32     %3, R_VSRC(%3), 75
    R4_V_CVT_F16_F32_E32 76, R_VSRC(%4)
    R4_V_CVT_F32_F16_E32 77, R_VSRC(76)
    R4_V_SUB_F32_E32     %4, R_VSRC(%4), 77
    R4_V_AND_B32_E32     %1, 25, 73
    R4_V_LSHLREV_B32_E32 76, R_IMM(16), 76
    R4_V_OR_B32_E32      %1, R_VSRC(%1), 76
    PACK_RNE_F16         73, %3, %4, 76         ; 16-bit VOP1 dsts must be < v128 (bit 7 = .h)
    R4_V_MOV_B32_E32     %2, R_VSRC(73)
%endmacro

; PV for two 16-dim blocks %1, %2: V^T rows from the LDS tile [16 pos][128 dims] (256 B rows)
%macro WMMA_PV_PAIR 2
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
    R4_V_WMMA_F32_16X16X16_F16 (8 + (%1) * 8), R_VSRC(112), R_VSRC(76), R_VSRC(8 + (%1) * 8)
    R4_S_WAIT_DSCNT       0
    R4_V_WMMA_F32_16X16X16_F16 (8 + (%2) * 8), R_VSRC(116), R_VSRC(72), R_VSRC(8 + (%2) * 8)
    R4_V_WMMA_F32_16X16X16_F16 (8 + (%2) * 8), R_VSRC(116), R_VSRC(76), R_VSRC(8 + (%2) * 8)
%endmacro

; Identical to k_gqa_splitkv_s1 ONLINE_SOFTMAX_RESCALE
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

    ; P = P_hi + P_lo in F16 (P_hi -> v72..v75, P_lo -> v76..v79): P x V keeps ~F32 precision
%assign _i 0
%rep 4
    R4_V_CVT_F16_F32_E32 118, R_VSRC(72 + 2 * _i)
    R4_V_CVT_F16_F32_E32 119, R_VSRC(73 + 2 * _i)
    R4_V_CVT_F32_F16_E32 232, R_VSRC(118)
    R4_V_CVT_F32_F16_E32 233, R_VSRC(119)
    R4_V_SUB_F32_E32     (224 + 2 * _i), R_VSRC(72 + 2 * _i), 232
    R4_V_SUB_F32_E32     (225 + 2 * _i), R_VSRC(73 + 2 * _i), 233
    R4_V_AND_B32_E32     118, 25, 118
    R4_V_LSHLREV_B32_E32 119, R_IMM(16), 119
    R4_V_OR_B32_E32      (72 + _i), R_VSRC(118), 119
%assign _i (_i + 1)
%endrep
%assign _i 0
%rep 4
    PACK_RNE_F16         (76 + _i), (224 + 2 * _i), (225 + 2 * _i), 118
%assign _i (_i + 1)
%endrep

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

; Issue 9 K loads (8x b64 K_u8 -> v[128:143], 1x b64 K_sb -> v[144:145])
; and 9 V loads (8x b64 V_u8 -> v[160:175], 1x b64 V_sb -> v[176:177])
%macro ISSUE_KV_LOADS 0
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B64   (128 + _db * 2), 124, 8, (_db * 16)
%assign _db (_db + 1)
%endrep
    R4_GLOBAL_LOAD_B64   144, 125, 12, 0
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B64   (160 + _db * 2), 124, 10, (_db * 16)
%assign _db (_db + 1)
%endrep
    R4_GLOBAL_LOAD_B64   176, 125, 42, 0
%endmacro

; Address + issue the KV8 loads of the tile at t_blk = s24 (sets s22 = partial, s28 = valid mask)
%macro TILE_ADDR_ISSUE 0
    ; t = t_blk + m ; valid = t_start <= t <= pos -> s28
    R4_V_ADD_NC_U32_E32  124, 24, 1
    R4_V_CMP_LE_U32_E32  26, 124
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 124
    R4_S_AND_B32         28, S_VCC_LO, 31
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%nowrap
    R4_V_AND_B32_E32     124, 27, 124
%%nowrap:
    R4_V_LSHLREV_B32_E32 125, R_IMM(4), 124         ; v125 = t_slot * 16 (sb_vaddr)
    R4_V_LSHLREV_B32_E32 124, R_IMM(8), 124
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 120      ; v124 = t_slot * 256 + half * 8 (q_vaddr)

    ; Full tile iff t_blk >= t_start and t_blk + 15 <= pos
    R4_S_MOV_B32         22, R_IMM(1)               ; s22 = partial
    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    %%partial
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    %%partial
    R4_S_MOV_B32         22, R_IMM(0)
    ISSUE_KV_LOADS
    R4_S_BRANCH          %%issued
%%partial:
%assign _r 128
%rep 18
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
%assign _r 160
%rep 18
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 31, 28
    ISSUE_KV_LOADS
    R4_S_MOV_B32         S_EXEC_LO, 31
%%issued:
%endmacro

RDNA4_KERNEL_DESC 256, 80, 4096, 240, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=qkvg, s[8:9]=Kc, s[10:11]=Vc
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=row_meta, s14=is_swa, s15=slot_bytes
    R4_S_LOAD_B128       56, 0, 48                  ; s56=B, s57=log2_chunk, s[58:59]=ml_part
    R4_S_LOAD_B32        60, 0, 64                  ; s60=log2_rows
    R4_S_LOAD_B32        41, 0, 68                  ; s41=finalize
    R4_S_LOAD_B64        44, 0, 72                  ; s[44:45]=out_q8 (finalize only)
    R4_S_WAIT_KMCNT      0

    ; Decode tgid -> kvh (s18), row (s16), split (s61)
    R4_S_AND_B32         18, 2, R_IMM(1)
    R4_S_LSHR_B32        2, 2, R_IMM(1)
    R4_S_MOV_B32         19, R_IMM(1)
    R4_S_LSHL_B32        19, 19, 60
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_AND_B32         16, 2, 19                  ; row
    R4_S_LSHR_B32        61, 2, 60                  ; split
    R4_S_CMP_LT_U32      16, 56
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; ml_part += (split * B + row) * 256 + kvh * 128 ; O_part += ((split * B + row) * 2 + kvh) * 8192
    R4_S_MUL_I32         19, 61, 56
    R4_S_ADD_CO_U32      19, 19, 16
    R4_S_LSHL_B32        32, 19, R_IMM(8)
    R4_S_LSHL_B32        33, 18, R_IMM(7)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      58, 58, 32
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_LSHL_B32        32, 19, R_IMM(14)
    R4_S_LSHL_B32        33, 18, R_IMM(13)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      4, 4, 32
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; {cur_pos (s20), slot_id (s21)} = row_meta[row]
    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0
    R4_S_WAIT_KMCNT      0

    ; Own first visible position t_start -> s26 (SWA: max(0, pos - 2047))
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ts_done
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    .ts_done
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      26, 20, 19
.ts_done:

    ; Chunk range: lo = ((t_start >> L) + split) << L ; empty if lo > pos
    R4_S_LSHR_B32        19, 26, 57
    R4_S_ADD_CO_U32      19, 19, 61
    R4_S_LSHL_B32        22, 19, 57                 ; s22 = lo
    R4_S_CMP_GE_U32      20, 22
    R4_S_CBRANCH_SCC1    .not_empty

    ; Empty split: m = -2^99, l = 0 for the 16 heads
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 0           ; lane * 8
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_ENDPGM

.not_empty:
    ; t_end (s23) = min(pos, lo + chunk - 1); t_blk (s24) = max(lo, t_start) & ~15
    R4_S_MOV_B32         19, R_IMM(1)
    R4_S_LSHL_B32        19, 19, 57
    R4_S_ADD_CO_U32      23, 22, 19
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_LT_U32      20, 23
    R4_S_CBRANCH_SCC0    .tend_ok
    R4_S_MOV_B32         23, 20
.tend_ok:
    R4_S_MOV_B32         24, 22
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .tblk_ok
    R4_S_MOV_B32         24, 26
.tblk_ok:
    R4_S_LSHR_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)

    ; qkvg += row * 34816 + kvh * 8192 (Q of the 16 heads of this KV head)
    R4_S_MOV_B32_LIT     19, 34816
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

    ; Per-lane constants: v1 = m = lane & 15, v74 = half, v4 = (lane ^ 16) * 4
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 74, R_IMM(4), 0
    R4_V_XOR_B32_E32     4, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    ; Q [16 heads, 128] F32 -> RNE F16 v[80:111] (B-matrix layout: col = head m, k = half*8..+7)
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 74
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  (112 + _db * 8), 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  (116 + _db * 8), 72, 6, (_db * 64 + 16)
%assign _db (_db + 1)
%endrep
    R4_S_MOV_B32_LIT     25, 0xFFFF
    R4_S_WAIT_LOADCNT    0
%assign _db 0
%rep 8
%assign _k 0
%rep 4
    PACK_HILO_F16        (80 + _db * 4 + _k), (192 + _db * 4 + _k), (112 + _db * 8 + _k * 2), (112 + _db * 8 + _k * 2 + 1)
%assign _k (_k + 1)
%endrep
%assign _db (_db + 1)
%endrep

    ; LDS V tile [16 pos][128 dims] F16: store addr v2 = m*256 + half*16; PV read base v3 = half*2048 + m*2
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), 1
    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 74
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 113
    R4_V_LSHLREV_B32_E32 3, R_IMM(11), 74
    R4_V_LSHLREV_B32_E32 113, R_IMM(1), 1
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    ; v7 = half * 8 (row offset of this lane's S rows), v120 = half * 8 (KV8 byte offset)
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 74
    R4_V_LSHLREV_B32_E32 120, R_IMM(3), 74

    ; State: O = 0 (v8..v71), m = -2^99 (v5), l = 0 (v6)
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)               ; first tile flag
    R4_S_MOV_B32_LIT     48, 0x64006400
    R4_S_MOV_B32_LIT     49, 0xE400E400
    R4_S_MOV_B32_LIT     50, 0x05010500
    R4_S_MOV_B32_LIT     51, 0x05030502

    TILE_ADDR_ISSUE
.tile_loop:

    ; S^T = K_deq x Q^T (ping-pong v[146:149] and v[150:153] overlapped with FP16 WMMA)
    R4_S_WAIT_LOADCNT    SAFE_CNT(9)
    DEQUANT8_KV8_PK_F16X2 146, 128, 129, 144
%assign _db 0
%rep 8
    %assign _cur (146 + (_db & 1) * 4)
    %assign _nxt (146 + ((_db + 1) & 1) * 4)
%if _db == 0
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(_cur), R_VSRC(192), R_IMM(0)
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(_cur), R_VSRC(80), R_VSRC(72)
%else
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(_cur), R_VSRC(192 + _db * 4), R_VSRC(72)
    R4_V_WMMA_F32_16X16X16_F16 72, R_VSRC(_cur), R_VSRC(80 + _db * 4), R_VSRC(72)
%endif
%if _db < 7
%if (_db + 1) < 4
    DEQUANT8_KV8_PK_F16X2 _nxt, (128 + (_db + 1) * 2), (128 + (_db + 1) * 2 + 1), 144
%else
    DEQUANT8_KV8_PK_F16X2 _nxt, (128 + (_db + 1) * 2), (128 + (_db + 1) * 2 + 1), 145
%endif
%endif
%assign _db (_db + 1)
%endrep

    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .softmax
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

.softmax:
    ONLINE_SOFTMAX_RESCALE .skip_resc

    ; Dequant V_u8 + V_sb -> FP16 LDS (ping-pong v[178:181] and v[182:185])
    R4_S_WAIT_LOADCNT    0
%assign _db 0
%rep 8
    %assign _vd (178 + (_db & 1) * 4)
%if _db < 4
    DEQUANT8_KV8_PK_F16X2 _vd, (160 + _db * 2), (160 + _db * 2 + 1), 176
%else
    DEQUANT8_KV8_PK_F16X2 _vd, (160 + _db * 2), (160 + _db * 2 + 1), 177
%endif
    R4_DS_STORE_B128     2, _vd, (_db * 32)
%assign _db (_db + 1)
%endrep
    R4_S_WAIT_DSCNT      0

    ; Prefetch the next tile's K/V behind this tile's P x V
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      23, 24
    R4_S_CBRANCH_SCC0    .no_next
    TILE_ADDR_ISSUE
.no_next:
    WMMA_PV_PAIR         0, 1
    WMMA_PV_PAIR         2, 3
    WMMA_PV_PAIR         4, 5
    WMMA_PV_PAIR         6, 7

    R4_S_CMP_GE_U32      23, 24
    R4_S_CBRANCH_SCC1    .tile_loop

    ; Single-split batch (finalize = 1): normalise, gate and quantize here, exactly as (see k_gqa_dec_sk_s1_i8.asm)
    ; k_gqa_dec_sk_s2 does for one split (o * rcp(l), * sigmoid(gate), Q8_1), and skip stage 2.
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_partial
    ; gate ptr s[38:39] = Q ptr + 18432; lane gate offset v113 = m * 512 + half * 32
    R4_S_MOV_B32_LIT     19, 18432
    R4_S_ADD_CO_U32      38, 6, 19
    R4_S_ADD_CO_CI_U32   39, 7, R_IMM(0)
    R4_V_LSHLREV_B32_E32 113, R_IMM(9), 1
    R4_V_LSHLREV_B32_E32 114, R_IMM(2), 7           ; half * 32 (v7 = half * 8)
    R4_V_ADD_NC_U32_E32  113, R_VSRC(113), 114
    R4_GLOBAL_LOAD_B128  128, 113, 38, 0
    R4_GLOBAL_LOAD_B128  132, 113, 38, 16
    R4_GLOBAL_LOAD_B128  136, 113, 38, 64
    R4_GLOBAL_LOAD_B128  140, 113, 38, 80
    R4_GLOBAL_LOAD_B128  144, 113, 38, 128
    R4_GLOBAL_LOAD_B128  148, 113, 38, 144
    R4_GLOBAL_LOAD_B128  152, 113, 38, 192
    R4_GLOBAL_LOAD_B128  156, 113, 38, 208
    R4_GLOBAL_LOAD_B128  160, 113, 38, 256
    R4_GLOBAL_LOAD_B128  164, 113, 38, 272
    R4_GLOBAL_LOAD_B128  168, 113, 38, 320
    R4_GLOBAL_LOAD_B128  172, 113, 38, 336
    R4_GLOBAL_LOAD_B128  176, 113, 38, 384
    R4_GLOBAL_LOAD_B128  180, 113, 38, 400
    R4_GLOBAL_LOAD_B128  184, 113, 38, 448
    R4_GLOBAL_LOAD_B128  188, 113, 38, 464
    R4_V_RCP_F32_E32     112, R_VSRC(6)             ; 1 / l
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     8, R_VSRC(8), 112
    R4_V_MUL_F32_LIT     128, 0xBFB8AA3B, 128
    R4_V_EXP_F32_E32     128, R_VSRC(128)
    R4_V_ADD_F32_E32     128, R_F1, 128
    R4_V_RCP_F32_E32     128, R_VSRC(128)
    R4_V_MUL_F32_E32     8, R_VSRC(8), 128
    R4_V_MUL_F32_E32     9, R_VSRC(9), 112
    R4_V_MUL_F32_LIT     129, 0xBFB8AA3B, 129
    R4_V_EXP_F32_E32     129, R_VSRC(129)
    R4_V_ADD_F32_E32     129, R_F1, 129
    R4_V_RCP_F32_E32     129, R_VSRC(129)
    R4_V_MUL_F32_E32     9, R_VSRC(9), 129
    R4_V_MUL_F32_E32     10, R_VSRC(10), 112
    R4_V_MUL_F32_LIT     130, 0xBFB8AA3B, 130
    R4_V_EXP_F32_E32     130, R_VSRC(130)
    R4_V_ADD_F32_E32     130, R_F1, 130
    R4_V_RCP_F32_E32     130, R_VSRC(130)
    R4_V_MUL_F32_E32     10, R_VSRC(10), 130
    R4_V_MUL_F32_E32     11, R_VSRC(11), 112
    R4_V_MUL_F32_LIT     131, 0xBFB8AA3B, 131
    R4_V_EXP_F32_E32     131, R_VSRC(131)
    R4_V_ADD_F32_E32     131, R_F1, 131
    R4_V_RCP_F32_E32     131, R_VSRC(131)
    R4_V_MUL_F32_E32     11, R_VSRC(11), 131
    R4_V_MUL_F32_E32     12, R_VSRC(12), 112
    R4_V_MUL_F32_LIT     132, 0xBFB8AA3B, 132
    R4_V_EXP_F32_E32     132, R_VSRC(132)
    R4_V_ADD_F32_E32     132, R_F1, 132
    R4_V_RCP_F32_E32     132, R_VSRC(132)
    R4_V_MUL_F32_E32     12, R_VSRC(12), 132
    R4_V_MUL_F32_E32     13, R_VSRC(13), 112
    R4_V_MUL_F32_LIT     133, 0xBFB8AA3B, 133
    R4_V_EXP_F32_E32     133, R_VSRC(133)
    R4_V_ADD_F32_E32     133, R_F1, 133
    R4_V_RCP_F32_E32     133, R_VSRC(133)
    R4_V_MUL_F32_E32     13, R_VSRC(13), 133
    R4_V_MUL_F32_E32     14, R_VSRC(14), 112
    R4_V_MUL_F32_LIT     134, 0xBFB8AA3B, 134
    R4_V_EXP_F32_E32     134, R_VSRC(134)
    R4_V_ADD_F32_E32     134, R_F1, 134
    R4_V_RCP_F32_E32     134, R_VSRC(134)
    R4_V_MUL_F32_E32     14, R_VSRC(14), 134
    R4_V_MUL_F32_E32     15, R_VSRC(15), 112
    R4_V_MUL_F32_LIT     135, 0xBFB8AA3B, 135
    R4_V_EXP_F32_E32     135, R_VSRC(135)
    R4_V_ADD_F32_E32     135, R_F1, 135
    R4_V_RCP_F32_E32     135, R_VSRC(135)
    R4_V_MUL_F32_E32     15, R_VSRC(15), 135
    R4_V_MUL_F32_E32     16, R_VSRC(16), 112
    R4_V_MUL_F32_LIT     136, 0xBFB8AA3B, 136
    R4_V_EXP_F32_E32     136, R_VSRC(136)
    R4_V_ADD_F32_E32     136, R_F1, 136
    R4_V_RCP_F32_E32     136, R_VSRC(136)
    R4_V_MUL_F32_E32     16, R_VSRC(16), 136
    R4_V_MUL_F32_E32     17, R_VSRC(17), 112
    R4_V_MUL_F32_LIT     137, 0xBFB8AA3B, 137
    R4_V_EXP_F32_E32     137, R_VSRC(137)
    R4_V_ADD_F32_E32     137, R_F1, 137
    R4_V_RCP_F32_E32     137, R_VSRC(137)
    R4_V_MUL_F32_E32     17, R_VSRC(17), 137
    R4_V_MUL_F32_E32     18, R_VSRC(18), 112
    R4_V_MUL_F32_LIT     138, 0xBFB8AA3B, 138
    R4_V_EXP_F32_E32     138, R_VSRC(138)
    R4_V_ADD_F32_E32     138, R_F1, 138
    R4_V_RCP_F32_E32     138, R_VSRC(138)
    R4_V_MUL_F32_E32     18, R_VSRC(18), 138
    R4_V_MUL_F32_E32     19, R_VSRC(19), 112
    R4_V_MUL_F32_LIT     139, 0xBFB8AA3B, 139
    R4_V_EXP_F32_E32     139, R_VSRC(139)
    R4_V_ADD_F32_E32     139, R_F1, 139
    R4_V_RCP_F32_E32     139, R_VSRC(139)
    R4_V_MUL_F32_E32     19, R_VSRC(19), 139
    R4_V_MUL_F32_E32     20, R_VSRC(20), 112
    R4_V_MUL_F32_LIT     140, 0xBFB8AA3B, 140
    R4_V_EXP_F32_E32     140, R_VSRC(140)
    R4_V_ADD_F32_E32     140, R_F1, 140
    R4_V_RCP_F32_E32     140, R_VSRC(140)
    R4_V_MUL_F32_E32     20, R_VSRC(20), 140
    R4_V_MUL_F32_E32     21, R_VSRC(21), 112
    R4_V_MUL_F32_LIT     141, 0xBFB8AA3B, 141
    R4_V_EXP_F32_E32     141, R_VSRC(141)
    R4_V_ADD_F32_E32     141, R_F1, 141
    R4_V_RCP_F32_E32     141, R_VSRC(141)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 141
    R4_V_MUL_F32_E32     22, R_VSRC(22), 112
    R4_V_MUL_F32_LIT     142, 0xBFB8AA3B, 142
    R4_V_EXP_F32_E32     142, R_VSRC(142)
    R4_V_ADD_F32_E32     142, R_F1, 142
    R4_V_RCP_F32_E32     142, R_VSRC(142)
    R4_V_MUL_F32_E32     22, R_VSRC(22), 142
    R4_V_MUL_F32_E32     23, R_VSRC(23), 112
    R4_V_MUL_F32_LIT     143, 0xBFB8AA3B, 143
    R4_V_EXP_F32_E32     143, R_VSRC(143)
    R4_V_ADD_F32_E32     143, R_F1, 143
    R4_V_RCP_F32_E32     143, R_VSRC(143)
    R4_V_MUL_F32_E32     23, R_VSRC(23), 143
    R4_V_MUL_F32_E32     24, R_VSRC(24), 112
    R4_V_MUL_F32_LIT     144, 0xBFB8AA3B, 144
    R4_V_EXP_F32_E32     144, R_VSRC(144)
    R4_V_ADD_F32_E32     144, R_F1, 144
    R4_V_RCP_F32_E32     144, R_VSRC(144)
    R4_V_MUL_F32_E32     24, R_VSRC(24), 144
    R4_V_MUL_F32_E32     25, R_VSRC(25), 112
    R4_V_MUL_F32_LIT     145, 0xBFB8AA3B, 145
    R4_V_EXP_F32_E32     145, R_VSRC(145)
    R4_V_ADD_F32_E32     145, R_F1, 145
    R4_V_RCP_F32_E32     145, R_VSRC(145)
    R4_V_MUL_F32_E32     25, R_VSRC(25), 145
    R4_V_MUL_F32_E32     26, R_VSRC(26), 112
    R4_V_MUL_F32_LIT     146, 0xBFB8AA3B, 146
    R4_V_EXP_F32_E32     146, R_VSRC(146)
    R4_V_ADD_F32_E32     146, R_F1, 146
    R4_V_RCP_F32_E32     146, R_VSRC(146)
    R4_V_MUL_F32_E32     26, R_VSRC(26), 146
    R4_V_MUL_F32_E32     27, R_VSRC(27), 112
    R4_V_MUL_F32_LIT     147, 0xBFB8AA3B, 147
    R4_V_EXP_F32_E32     147, R_VSRC(147)
    R4_V_ADD_F32_E32     147, R_F1, 147
    R4_V_RCP_F32_E32     147, R_VSRC(147)
    R4_V_MUL_F32_E32     27, R_VSRC(27), 147
    R4_V_MUL_F32_E32     28, R_VSRC(28), 112
    R4_V_MUL_F32_LIT     148, 0xBFB8AA3B, 148
    R4_V_EXP_F32_E32     148, R_VSRC(148)
    R4_V_ADD_F32_E32     148, R_F1, 148
    R4_V_RCP_F32_E32     148, R_VSRC(148)
    R4_V_MUL_F32_E32     28, R_VSRC(28), 148
    R4_V_MUL_F32_E32     29, R_VSRC(29), 112
    R4_V_MUL_F32_LIT     149, 0xBFB8AA3B, 149
    R4_V_EXP_F32_E32     149, R_VSRC(149)
    R4_V_ADD_F32_E32     149, R_F1, 149
    R4_V_RCP_F32_E32     149, R_VSRC(149)
    R4_V_MUL_F32_E32     29, R_VSRC(29), 149
    R4_V_MUL_F32_E32     30, R_VSRC(30), 112
    R4_V_MUL_F32_LIT     150, 0xBFB8AA3B, 150
    R4_V_EXP_F32_E32     150, R_VSRC(150)
    R4_V_ADD_F32_E32     150, R_F1, 150
    R4_V_RCP_F32_E32     150, R_VSRC(150)
    R4_V_MUL_F32_E32     30, R_VSRC(30), 150
    R4_V_MUL_F32_E32     31, R_VSRC(31), 112
    R4_V_MUL_F32_LIT     151, 0xBFB8AA3B, 151
    R4_V_EXP_F32_E32     151, R_VSRC(151)
    R4_V_ADD_F32_E32     151, R_F1, 151
    R4_V_RCP_F32_E32     151, R_VSRC(151)
    R4_V_MUL_F32_E32     31, R_VSRC(31), 151
    R4_V_MUL_F32_E32     32, R_VSRC(32), 112
    R4_V_MUL_F32_LIT     152, 0xBFB8AA3B, 152
    R4_V_EXP_F32_E32     152, R_VSRC(152)
    R4_V_ADD_F32_E32     152, R_F1, 152
    R4_V_RCP_F32_E32     152, R_VSRC(152)
    R4_V_MUL_F32_E32     32, R_VSRC(32), 152
    R4_V_MUL_F32_E32     33, R_VSRC(33), 112
    R4_V_MUL_F32_LIT     153, 0xBFB8AA3B, 153
    R4_V_EXP_F32_E32     153, R_VSRC(153)
    R4_V_ADD_F32_E32     153, R_F1, 153
    R4_V_RCP_F32_E32     153, R_VSRC(153)
    R4_V_MUL_F32_E32     33, R_VSRC(33), 153
    R4_V_MUL_F32_E32     34, R_VSRC(34), 112
    R4_V_MUL_F32_LIT     154, 0xBFB8AA3B, 154
    R4_V_EXP_F32_E32     154, R_VSRC(154)
    R4_V_ADD_F32_E32     154, R_F1, 154
    R4_V_RCP_F32_E32     154, R_VSRC(154)
    R4_V_MUL_F32_E32     34, R_VSRC(34), 154
    R4_V_MUL_F32_E32     35, R_VSRC(35), 112
    R4_V_MUL_F32_LIT     155, 0xBFB8AA3B, 155
    R4_V_EXP_F32_E32     155, R_VSRC(155)
    R4_V_ADD_F32_E32     155, R_F1, 155
    R4_V_RCP_F32_E32     155, R_VSRC(155)
    R4_V_MUL_F32_E32     35, R_VSRC(35), 155
    R4_V_MUL_F32_E32     36, R_VSRC(36), 112
    R4_V_MUL_F32_LIT     156, 0xBFB8AA3B, 156
    R4_V_EXP_F32_E32     156, R_VSRC(156)
    R4_V_ADD_F32_E32     156, R_F1, 156
    R4_V_RCP_F32_E32     156, R_VSRC(156)
    R4_V_MUL_F32_E32     36, R_VSRC(36), 156
    R4_V_MUL_F32_E32     37, R_VSRC(37), 112
    R4_V_MUL_F32_LIT     157, 0xBFB8AA3B, 157
    R4_V_EXP_F32_E32     157, R_VSRC(157)
    R4_V_ADD_F32_E32     157, R_F1, 157
    R4_V_RCP_F32_E32     157, R_VSRC(157)
    R4_V_MUL_F32_E32     37, R_VSRC(37), 157
    R4_V_MUL_F32_E32     38, R_VSRC(38), 112
    R4_V_MUL_F32_LIT     158, 0xBFB8AA3B, 158
    R4_V_EXP_F32_E32     158, R_VSRC(158)
    R4_V_ADD_F32_E32     158, R_F1, 158
    R4_V_RCP_F32_E32     158, R_VSRC(158)
    R4_V_MUL_F32_E32     38, R_VSRC(38), 158
    R4_V_MUL_F32_E32     39, R_VSRC(39), 112
    R4_V_MUL_F32_LIT     159, 0xBFB8AA3B, 159
    R4_V_EXP_F32_E32     159, R_VSRC(159)
    R4_V_ADD_F32_E32     159, R_F1, 159
    R4_V_RCP_F32_E32     159, R_VSRC(159)
    R4_V_MUL_F32_E32     39, R_VSRC(39), 159
    R4_V_MUL_F32_E32     40, R_VSRC(40), 112
    R4_V_MUL_F32_LIT     160, 0xBFB8AA3B, 160
    R4_V_EXP_F32_E32     160, R_VSRC(160)
    R4_V_ADD_F32_E32     160, R_F1, 160
    R4_V_RCP_F32_E32     160, R_VSRC(160)
    R4_V_MUL_F32_E32     40, R_VSRC(40), 160
    R4_V_MUL_F32_E32     41, R_VSRC(41), 112
    R4_V_MUL_F32_LIT     161, 0xBFB8AA3B, 161
    R4_V_EXP_F32_E32     161, R_VSRC(161)
    R4_V_ADD_F32_E32     161, R_F1, 161
    R4_V_RCP_F32_E32     161, R_VSRC(161)
    R4_V_MUL_F32_E32     41, R_VSRC(41), 161
    R4_V_MUL_F32_E32     42, R_VSRC(42), 112
    R4_V_MUL_F32_LIT     162, 0xBFB8AA3B, 162
    R4_V_EXP_F32_E32     162, R_VSRC(162)
    R4_V_ADD_F32_E32     162, R_F1, 162
    R4_V_RCP_F32_E32     162, R_VSRC(162)
    R4_V_MUL_F32_E32     42, R_VSRC(42), 162
    R4_V_MUL_F32_E32     43, R_VSRC(43), 112
    R4_V_MUL_F32_LIT     163, 0xBFB8AA3B, 163
    R4_V_EXP_F32_E32     163, R_VSRC(163)
    R4_V_ADD_F32_E32     163, R_F1, 163
    R4_V_RCP_F32_E32     163, R_VSRC(163)
    R4_V_MUL_F32_E32     43, R_VSRC(43), 163
    R4_V_MUL_F32_E32     44, R_VSRC(44), 112
    R4_V_MUL_F32_LIT     164, 0xBFB8AA3B, 164
    R4_V_EXP_F32_E32     164, R_VSRC(164)
    R4_V_ADD_F32_E32     164, R_F1, 164
    R4_V_RCP_F32_E32     164, R_VSRC(164)
    R4_V_MUL_F32_E32     44, R_VSRC(44), 164
    R4_V_MUL_F32_E32     45, R_VSRC(45), 112
    R4_V_MUL_F32_LIT     165, 0xBFB8AA3B, 165
    R4_V_EXP_F32_E32     165, R_VSRC(165)
    R4_V_ADD_F32_E32     165, R_F1, 165
    R4_V_RCP_F32_E32     165, R_VSRC(165)
    R4_V_MUL_F32_E32     45, R_VSRC(45), 165
    R4_V_MUL_F32_E32     46, R_VSRC(46), 112
    R4_V_MUL_F32_LIT     166, 0xBFB8AA3B, 166
    R4_V_EXP_F32_E32     166, R_VSRC(166)
    R4_V_ADD_F32_E32     166, R_F1, 166
    R4_V_RCP_F32_E32     166, R_VSRC(166)
    R4_V_MUL_F32_E32     46, R_VSRC(46), 166
    R4_V_MUL_F32_E32     47, R_VSRC(47), 112
    R4_V_MUL_F32_LIT     167, 0xBFB8AA3B, 167
    R4_V_EXP_F32_E32     167, R_VSRC(167)
    R4_V_ADD_F32_E32     167, R_F1, 167
    R4_V_RCP_F32_E32     167, R_VSRC(167)
    R4_V_MUL_F32_E32     47, R_VSRC(47), 167
    R4_V_MUL_F32_E32     48, R_VSRC(48), 112
    R4_V_MUL_F32_LIT     168, 0xBFB8AA3B, 168
    R4_V_EXP_F32_E32     168, R_VSRC(168)
    R4_V_ADD_F32_E32     168, R_F1, 168
    R4_V_RCP_F32_E32     168, R_VSRC(168)
    R4_V_MUL_F32_E32     48, R_VSRC(48), 168
    R4_V_MUL_F32_E32     49, R_VSRC(49), 112
    R4_V_MUL_F32_LIT     169, 0xBFB8AA3B, 169
    R4_V_EXP_F32_E32     169, R_VSRC(169)
    R4_V_ADD_F32_E32     169, R_F1, 169
    R4_V_RCP_F32_E32     169, R_VSRC(169)
    R4_V_MUL_F32_E32     49, R_VSRC(49), 169
    R4_V_MUL_F32_E32     50, R_VSRC(50), 112
    R4_V_MUL_F32_LIT     170, 0xBFB8AA3B, 170
    R4_V_EXP_F32_E32     170, R_VSRC(170)
    R4_V_ADD_F32_E32     170, R_F1, 170
    R4_V_RCP_F32_E32     170, R_VSRC(170)
    R4_V_MUL_F32_E32     50, R_VSRC(50), 170
    R4_V_MUL_F32_E32     51, R_VSRC(51), 112
    R4_V_MUL_F32_LIT     171, 0xBFB8AA3B, 171
    R4_V_EXP_F32_E32     171, R_VSRC(171)
    R4_V_ADD_F32_E32     171, R_F1, 171
    R4_V_RCP_F32_E32     171, R_VSRC(171)
    R4_V_MUL_F32_E32     51, R_VSRC(51), 171
    R4_V_MUL_F32_E32     52, R_VSRC(52), 112
    R4_V_MUL_F32_LIT     172, 0xBFB8AA3B, 172
    R4_V_EXP_F32_E32     172, R_VSRC(172)
    R4_V_ADD_F32_E32     172, R_F1, 172
    R4_V_RCP_F32_E32     172, R_VSRC(172)
    R4_V_MUL_F32_E32     52, R_VSRC(52), 172
    R4_V_MUL_F32_E32     53, R_VSRC(53), 112
    R4_V_MUL_F32_LIT     173, 0xBFB8AA3B, 173
    R4_V_EXP_F32_E32     173, R_VSRC(173)
    R4_V_ADD_F32_E32     173, R_F1, 173
    R4_V_RCP_F32_E32     173, R_VSRC(173)
    R4_V_MUL_F32_E32     53, R_VSRC(53), 173
    R4_V_MUL_F32_E32     54, R_VSRC(54), 112
    R4_V_MUL_F32_LIT     174, 0xBFB8AA3B, 174
    R4_V_EXP_F32_E32     174, R_VSRC(174)
    R4_V_ADD_F32_E32     174, R_F1, 174
    R4_V_RCP_F32_E32     174, R_VSRC(174)
    R4_V_MUL_F32_E32     54, R_VSRC(54), 174
    R4_V_MUL_F32_E32     55, R_VSRC(55), 112
    R4_V_MUL_F32_LIT     175, 0xBFB8AA3B, 175
    R4_V_EXP_F32_E32     175, R_VSRC(175)
    R4_V_ADD_F32_E32     175, R_F1, 175
    R4_V_RCP_F32_E32     175, R_VSRC(175)
    R4_V_MUL_F32_E32     55, R_VSRC(55), 175
    R4_V_MUL_F32_E32     56, R_VSRC(56), 112
    R4_V_MUL_F32_LIT     176, 0xBFB8AA3B, 176
    R4_V_EXP_F32_E32     176, R_VSRC(176)
    R4_V_ADD_F32_E32     176, R_F1, 176
    R4_V_RCP_F32_E32     176, R_VSRC(176)
    R4_V_MUL_F32_E32     56, R_VSRC(56), 176
    R4_V_MUL_F32_E32     57, R_VSRC(57), 112
    R4_V_MUL_F32_LIT     177, 0xBFB8AA3B, 177
    R4_V_EXP_F32_E32     177, R_VSRC(177)
    R4_V_ADD_F32_E32     177, R_F1, 177
    R4_V_RCP_F32_E32     177, R_VSRC(177)
    R4_V_MUL_F32_E32     57, R_VSRC(57), 177
    R4_V_MUL_F32_E32     58, R_VSRC(58), 112
    R4_V_MUL_F32_LIT     178, 0xBFB8AA3B, 178
    R4_V_EXP_F32_E32     178, R_VSRC(178)
    R4_V_ADD_F32_E32     178, R_F1, 178
    R4_V_RCP_F32_E32     178, R_VSRC(178)
    R4_V_MUL_F32_E32     58, R_VSRC(58), 178
    R4_V_MUL_F32_E32     59, R_VSRC(59), 112
    R4_V_MUL_F32_LIT     179, 0xBFB8AA3B, 179
    R4_V_EXP_F32_E32     179, R_VSRC(179)
    R4_V_ADD_F32_E32     179, R_F1, 179
    R4_V_RCP_F32_E32     179, R_VSRC(179)
    R4_V_MUL_F32_E32     59, R_VSRC(59), 179
    R4_V_MUL_F32_E32     60, R_VSRC(60), 112
    R4_V_MUL_F32_LIT     180, 0xBFB8AA3B, 180
    R4_V_EXP_F32_E32     180, R_VSRC(180)
    R4_V_ADD_F32_E32     180, R_F1, 180
    R4_V_RCP_F32_E32     180, R_VSRC(180)
    R4_V_MUL_F32_E32     60, R_VSRC(60), 180
    R4_V_MUL_F32_E32     61, R_VSRC(61), 112
    R4_V_MUL_F32_LIT     181, 0xBFB8AA3B, 181
    R4_V_EXP_F32_E32     181, R_VSRC(181)
    R4_V_ADD_F32_E32     181, R_F1, 181
    R4_V_RCP_F32_E32     181, R_VSRC(181)
    R4_V_MUL_F32_E32     61, R_VSRC(61), 181
    R4_V_MUL_F32_E32     62, R_VSRC(62), 112
    R4_V_MUL_F32_LIT     182, 0xBFB8AA3B, 182
    R4_V_EXP_F32_E32     182, R_VSRC(182)
    R4_V_ADD_F32_E32     182, R_F1, 182
    R4_V_RCP_F32_E32     182, R_VSRC(182)
    R4_V_MUL_F32_E32     62, R_VSRC(62), 182
    R4_V_MUL_F32_E32     63, R_VSRC(63), 112
    R4_V_MUL_F32_LIT     183, 0xBFB8AA3B, 183
    R4_V_EXP_F32_E32     183, R_VSRC(183)
    R4_V_ADD_F32_E32     183, R_F1, 183
    R4_V_RCP_F32_E32     183, R_VSRC(183)
    R4_V_MUL_F32_E32     63, R_VSRC(63), 183
    R4_V_MUL_F32_E32     64, R_VSRC(64), 112
    R4_V_MUL_F32_LIT     184, 0xBFB8AA3B, 184
    R4_V_EXP_F32_E32     184, R_VSRC(184)
    R4_V_ADD_F32_E32     184, R_F1, 184
    R4_V_RCP_F32_E32     184, R_VSRC(184)
    R4_V_MUL_F32_E32     64, R_VSRC(64), 184
    R4_V_MUL_F32_E32     65, R_VSRC(65), 112
    R4_V_MUL_F32_LIT     185, 0xBFB8AA3B, 185
    R4_V_EXP_F32_E32     185, R_VSRC(185)
    R4_V_ADD_F32_E32     185, R_F1, 185
    R4_V_RCP_F32_E32     185, R_VSRC(185)
    R4_V_MUL_F32_E32     65, R_VSRC(65), 185
    R4_V_MUL_F32_E32     66, R_VSRC(66), 112
    R4_V_MUL_F32_LIT     186, 0xBFB8AA3B, 186
    R4_V_EXP_F32_E32     186, R_VSRC(186)
    R4_V_ADD_F32_E32     186, R_F1, 186
    R4_V_RCP_F32_E32     186, R_VSRC(186)
    R4_V_MUL_F32_E32     66, R_VSRC(66), 186
    R4_V_MUL_F32_E32     67, R_VSRC(67), 112
    R4_V_MUL_F32_LIT     187, 0xBFB8AA3B, 187
    R4_V_EXP_F32_E32     187, R_VSRC(187)
    R4_V_ADD_F32_E32     187, R_F1, 187
    R4_V_RCP_F32_E32     187, R_VSRC(187)
    R4_V_MUL_F32_E32     67, R_VSRC(67), 187
    R4_V_MUL_F32_E32     68, R_VSRC(68), 112
    R4_V_MUL_F32_LIT     188, 0xBFB8AA3B, 188
    R4_V_EXP_F32_E32     188, R_VSRC(188)
    R4_V_ADD_F32_E32     188, R_F1, 188
    R4_V_RCP_F32_E32     188, R_VSRC(188)
    R4_V_MUL_F32_E32     68, R_VSRC(68), 188
    R4_V_MUL_F32_E32     69, R_VSRC(69), 112
    R4_V_MUL_F32_LIT     189, 0xBFB8AA3B, 189
    R4_V_EXP_F32_E32     189, R_VSRC(189)
    R4_V_ADD_F32_E32     189, R_F1, 189
    R4_V_RCP_F32_E32     189, R_VSRC(189)
    R4_V_MUL_F32_E32     69, R_VSRC(69), 189
    R4_V_MUL_F32_E32     70, R_VSRC(70), 112
    R4_V_MUL_F32_LIT     190, 0xBFB8AA3B, 190
    R4_V_EXP_F32_E32     190, R_VSRC(190)
    R4_V_ADD_F32_E32     190, R_F1, 190
    R4_V_RCP_F32_E32     190, R_VSRC(190)
    R4_V_MUL_F32_E32     70, R_VSRC(70), 190
    R4_V_MUL_F32_E32     71, R_VSRC(71), 112
    R4_V_MUL_F32_LIT     191, 0xBFB8AA3B, 191
    R4_V_EXP_F32_E32     191, R_VSRC(191)
    R4_V_ADD_F32_E32     191, R_F1, 191
    R4_V_RCP_F32_E32     191, R_VSRC(191)
    R4_V_MUL_F32_E32     71, R_VSRC(71), 191
    ; out base s[44:45] += row * 5120 + kvh * 2560; lane v119 = m * 160 + half * 8, v120 = m * 160
    R4_S_MOV_B32_LIT     19, 5120
    R4_S_MUL_I32         19, 16, 19
    R4_S_MOV_B32_LIT     32, 2560
    R4_S_MUL_I32         32, 18, 32
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      44, 44, 19
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 160
    R4_V_MUL_LO_U32      120, R_VSRC(1), 19
    R4_V_ADD_NC_U32_E32  119, R_VSRC(7), 120
    R4_S_MOV_B32_LIT     42, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     43, 0x42FE0000
    R4_S_MOV_B32_LIT     46, 0xC2FE0000
    R4_S_MOV_B32_LIT     47, 0xFF
    ; Q8_1 block 0 of the head (dims 32*0..+31; this lane holds 16, lane ^ 16 the rest)
    R4_V_AND_B32_E32     114, 42, 8
    R4_V_AND_B32_E32     115, 42, 9
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 10
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 11
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 12
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 13
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 14
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 15
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 16
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 17
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 18
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 19
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 20
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 21
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 22
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 23
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_DS_BPERMUTE_B32   115, 4, 114
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115    ; amax
    R4_V_MUL_F32_LIT     116, 0x3C010204, 114      ; d = amax / 127
    R4_V_RCP_F32_E32     117, R_VSRC(114)
    R4_V_MUL_F32_LIT     117, 0x42FE0000, 117
    R4_V_CMP_LT_F32_E32  R_IMM(0), 114
    R4_V_CNDMASK_B32_E32 117, R_IMM(0), 117       ; inv_d
    R4_V_MOV_B32_E32     118, R_IMM(0)             ; sum(q_f)
    R4_V_MUL_F32_E32     8, R_VSRC(8), 117
    R4_V_RNDNE_F32_E32   8, R_VSRC(8)
    R4_V_MIN_NUM_F32_E32 8, 43, 8
    R4_V_MAX_NUM_F32_E32 8, 46, 8
    R4_V_ADD_F32_E32     118, R_VSRC(118), 8
    R4_V_CVT_I32_F32_E32 8, R_VSRC(8)
    R4_V_AND_B32_E32     8, 47, 8
    R4_V_MUL_F32_E32     9, R_VSRC(9), 117
    R4_V_RNDNE_F32_E32   9, R_VSRC(9)
    R4_V_MIN_NUM_F32_E32 9, 43, 9
    R4_V_MAX_NUM_F32_E32 9, 46, 9
    R4_V_ADD_F32_E32     118, R_VSRC(118), 9
    R4_V_CVT_I32_F32_E32 9, R_VSRC(9)
    R4_V_AND_B32_E32     9, 47, 9
    R4_V_MUL_F32_E32     10, R_VSRC(10), 117
    R4_V_RNDNE_F32_E32   10, R_VSRC(10)
    R4_V_MIN_NUM_F32_E32 10, 43, 10
    R4_V_MAX_NUM_F32_E32 10, 46, 10
    R4_V_ADD_F32_E32     118, R_VSRC(118), 10
    R4_V_CVT_I32_F32_E32 10, R_VSRC(10)
    R4_V_AND_B32_E32     10, 47, 10
    R4_V_MUL_F32_E32     11, R_VSRC(11), 117
    R4_V_RNDNE_F32_E32   11, R_VSRC(11)
    R4_V_MIN_NUM_F32_E32 11, 43, 11
    R4_V_MAX_NUM_F32_E32 11, 46, 11
    R4_V_ADD_F32_E32     118, R_VSRC(118), 11
    R4_V_CVT_I32_F32_E32 11, R_VSRC(11)
    R4_V_AND_B32_E32     11, 47, 11
    R4_V_MUL_F32_E32     12, R_VSRC(12), 117
    R4_V_RNDNE_F32_E32   12, R_VSRC(12)
    R4_V_MIN_NUM_F32_E32 12, 43, 12
    R4_V_MAX_NUM_F32_E32 12, 46, 12
    R4_V_ADD_F32_E32     118, R_VSRC(118), 12
    R4_V_CVT_I32_F32_E32 12, R_VSRC(12)
    R4_V_AND_B32_E32     12, 47, 12
    R4_V_MUL_F32_E32     13, R_VSRC(13), 117
    R4_V_RNDNE_F32_E32   13, R_VSRC(13)
    R4_V_MIN_NUM_F32_E32 13, 43, 13
    R4_V_MAX_NUM_F32_E32 13, 46, 13
    R4_V_ADD_F32_E32     118, R_VSRC(118), 13
    R4_V_CVT_I32_F32_E32 13, R_VSRC(13)
    R4_V_AND_B32_E32     13, 47, 13
    R4_V_MUL_F32_E32     14, R_VSRC(14), 117
    R4_V_RNDNE_F32_E32   14, R_VSRC(14)
    R4_V_MIN_NUM_F32_E32 14, 43, 14
    R4_V_MAX_NUM_F32_E32 14, 46, 14
    R4_V_ADD_F32_E32     118, R_VSRC(118), 14
    R4_V_CVT_I32_F32_E32 14, R_VSRC(14)
    R4_V_AND_B32_E32     14, 47, 14
    R4_V_MUL_F32_E32     15, R_VSRC(15), 117
    R4_V_RNDNE_F32_E32   15, R_VSRC(15)
    R4_V_MIN_NUM_F32_E32 15, 43, 15
    R4_V_MAX_NUM_F32_E32 15, 46, 15
    R4_V_ADD_F32_E32     118, R_VSRC(118), 15
    R4_V_CVT_I32_F32_E32 15, R_VSRC(15)
    R4_V_AND_B32_E32     15, 47, 15
    R4_V_MUL_F32_E32     16, R_VSRC(16), 117
    R4_V_RNDNE_F32_E32   16, R_VSRC(16)
    R4_V_MIN_NUM_F32_E32 16, 43, 16
    R4_V_MAX_NUM_F32_E32 16, 46, 16
    R4_V_ADD_F32_E32     118, R_VSRC(118), 16
    R4_V_CVT_I32_F32_E32 16, R_VSRC(16)
    R4_V_AND_B32_E32     16, 47, 16
    R4_V_MUL_F32_E32     17, R_VSRC(17), 117
    R4_V_RNDNE_F32_E32   17, R_VSRC(17)
    R4_V_MIN_NUM_F32_E32 17, 43, 17
    R4_V_MAX_NUM_F32_E32 17, 46, 17
    R4_V_ADD_F32_E32     118, R_VSRC(118), 17
    R4_V_CVT_I32_F32_E32 17, R_VSRC(17)
    R4_V_AND_B32_E32     17, 47, 17
    R4_V_MUL_F32_E32     18, R_VSRC(18), 117
    R4_V_RNDNE_F32_E32   18, R_VSRC(18)
    R4_V_MIN_NUM_F32_E32 18, 43, 18
    R4_V_MAX_NUM_F32_E32 18, 46, 18
    R4_V_ADD_F32_E32     118, R_VSRC(118), 18
    R4_V_CVT_I32_F32_E32 18, R_VSRC(18)
    R4_V_AND_B32_E32     18, 47, 18
    R4_V_MUL_F32_E32     19, R_VSRC(19), 117
    R4_V_RNDNE_F32_E32   19, R_VSRC(19)
    R4_V_MIN_NUM_F32_E32 19, 43, 19
    R4_V_MAX_NUM_F32_E32 19, 46, 19
    R4_V_ADD_F32_E32     118, R_VSRC(118), 19
    R4_V_CVT_I32_F32_E32 19, R_VSRC(19)
    R4_V_AND_B32_E32     19, 47, 19
    R4_V_MUL_F32_E32     20, R_VSRC(20), 117
    R4_V_RNDNE_F32_E32   20, R_VSRC(20)
    R4_V_MIN_NUM_F32_E32 20, 43, 20
    R4_V_MAX_NUM_F32_E32 20, 46, 20
    R4_V_ADD_F32_E32     118, R_VSRC(118), 20
    R4_V_CVT_I32_F32_E32 20, R_VSRC(20)
    R4_V_AND_B32_E32     20, 47, 20
    R4_V_MUL_F32_E32     21, R_VSRC(21), 117
    R4_V_RNDNE_F32_E32   21, R_VSRC(21)
    R4_V_MIN_NUM_F32_E32 21, 43, 21
    R4_V_MAX_NUM_F32_E32 21, 46, 21
    R4_V_ADD_F32_E32     118, R_VSRC(118), 21
    R4_V_CVT_I32_F32_E32 21, R_VSRC(21)
    R4_V_AND_B32_E32     21, 47, 21
    R4_V_MUL_F32_E32     22, R_VSRC(22), 117
    R4_V_RNDNE_F32_E32   22, R_VSRC(22)
    R4_V_MIN_NUM_F32_E32 22, 43, 22
    R4_V_MAX_NUM_F32_E32 22, 46, 22
    R4_V_ADD_F32_E32     118, R_VSRC(118), 22
    R4_V_CVT_I32_F32_E32 22, R_VSRC(22)
    R4_V_AND_B32_E32     22, 47, 22
    R4_V_MUL_F32_E32     23, R_VSRC(23), 117
    R4_V_RNDNE_F32_E32   23, R_VSRC(23)
    R4_V_MIN_NUM_F32_E32 23, 43, 23
    R4_V_MAX_NUM_F32_E32 23, 46, 23
    R4_V_ADD_F32_E32     118, R_VSRC(118), 23
    R4_V_CVT_I32_F32_E32 23, R_VSRC(23)
    R4_V_AND_B32_E32     23, 47, 23
    R4_V_LSHLREV_B32_E32 9, R_IMM(8), 9
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(24), 11
    R4_V_OR_B32_E32      121, R_VSRC(8), 9
    R4_V_OR_B32_E32      121, R_VSRC(121), 10
    R4_V_OR_B32_E32      121, R_VSRC(121), 11
    R4_V_LSHLREV_B32_E32 13, R_IMM(8), 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(24), 15
    R4_V_OR_B32_E32      122, R_VSRC(12), 13
    R4_V_OR_B32_E32      122, R_VSRC(122), 14
    R4_V_OR_B32_E32      122, R_VSRC(122), 15
    R4_V_LSHLREV_B32_E32 17, R_IMM(8), 17
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 18
    R4_V_LSHLREV_B32_E32 19, R_IMM(24), 19
    R4_V_OR_B32_E32      123, R_VSRC(16), 17
    R4_V_OR_B32_E32      123, R_VSRC(123), 18
    R4_V_OR_B32_E32      123, R_VSRC(123), 19
    R4_V_LSHLREV_B32_E32 21, R_IMM(8), 21
    R4_V_LSHLREV_B32_E32 22, R_IMM(16), 22
    R4_V_LSHLREV_B32_E32 23, R_IMM(24), 23
    R4_V_OR_B32_E32      124, R_VSRC(20), 21
    R4_V_OR_B32_E32      124, R_VSRC(124), 22
    R4_V_OR_B32_E32      124, R_VSRC(124), 23
    R4_DS_BPERMUTE_B32   115, 4, 118
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     118, R_VSRC(118), 115
    R4_V_MUL_F32_E32     118, R_VSRC(116), 118    ; s = d * sum(q_f)
    R4_GLOBAL_STORE_B64  119, 121, 44, 8
    R4_GLOBAL_STORE_B64  119, 123, 44, 24
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  120, 116, 44, 0
    R4_GLOBAL_STORE_B32  120, 118, 44, 4
    R4_S_MOV_B32         S_EXEC_LO, 32
    ; Q8_1 block 1 of the head (dims 32*1..+31; this lane holds 16, lane ^ 16 the rest)
    R4_V_AND_B32_E32     114, 42, 24
    R4_V_AND_B32_E32     115, 42, 25
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 26
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 27
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 28
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 29
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 30
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 31
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 32
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 33
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 34
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 35
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 36
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 37
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 38
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 39
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_DS_BPERMUTE_B32   115, 4, 114
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115    ; amax
    R4_V_MUL_F32_LIT     116, 0x3C010204, 114      ; d = amax / 127
    R4_V_RCP_F32_E32     117, R_VSRC(114)
    R4_V_MUL_F32_LIT     117, 0x42FE0000, 117
    R4_V_CMP_LT_F32_E32  R_IMM(0), 114
    R4_V_CNDMASK_B32_E32 117, R_IMM(0), 117       ; inv_d
    R4_V_MOV_B32_E32     118, R_IMM(0)             ; sum(q_f)
    R4_V_MUL_F32_E32     24, R_VSRC(24), 117
    R4_V_RNDNE_F32_E32   24, R_VSRC(24)
    R4_V_MIN_NUM_F32_E32 24, 43, 24
    R4_V_MAX_NUM_F32_E32 24, 46, 24
    R4_V_ADD_F32_E32     118, R_VSRC(118), 24
    R4_V_CVT_I32_F32_E32 24, R_VSRC(24)
    R4_V_AND_B32_E32     24, 47, 24
    R4_V_MUL_F32_E32     25, R_VSRC(25), 117
    R4_V_RNDNE_F32_E32   25, R_VSRC(25)
    R4_V_MIN_NUM_F32_E32 25, 43, 25
    R4_V_MAX_NUM_F32_E32 25, 46, 25
    R4_V_ADD_F32_E32     118, R_VSRC(118), 25
    R4_V_CVT_I32_F32_E32 25, R_VSRC(25)
    R4_V_AND_B32_E32     25, 47, 25
    R4_V_MUL_F32_E32     26, R_VSRC(26), 117
    R4_V_RNDNE_F32_E32   26, R_VSRC(26)
    R4_V_MIN_NUM_F32_E32 26, 43, 26
    R4_V_MAX_NUM_F32_E32 26, 46, 26
    R4_V_ADD_F32_E32     118, R_VSRC(118), 26
    R4_V_CVT_I32_F32_E32 26, R_VSRC(26)
    R4_V_AND_B32_E32     26, 47, 26
    R4_V_MUL_F32_E32     27, R_VSRC(27), 117
    R4_V_RNDNE_F32_E32   27, R_VSRC(27)
    R4_V_MIN_NUM_F32_E32 27, 43, 27
    R4_V_MAX_NUM_F32_E32 27, 46, 27
    R4_V_ADD_F32_E32     118, R_VSRC(118), 27
    R4_V_CVT_I32_F32_E32 27, R_VSRC(27)
    R4_V_AND_B32_E32     27, 47, 27
    R4_V_MUL_F32_E32     28, R_VSRC(28), 117
    R4_V_RNDNE_F32_E32   28, R_VSRC(28)
    R4_V_MIN_NUM_F32_E32 28, 43, 28
    R4_V_MAX_NUM_F32_E32 28, 46, 28
    R4_V_ADD_F32_E32     118, R_VSRC(118), 28
    R4_V_CVT_I32_F32_E32 28, R_VSRC(28)
    R4_V_AND_B32_E32     28, 47, 28
    R4_V_MUL_F32_E32     29, R_VSRC(29), 117
    R4_V_RNDNE_F32_E32   29, R_VSRC(29)
    R4_V_MIN_NUM_F32_E32 29, 43, 29
    R4_V_MAX_NUM_F32_E32 29, 46, 29
    R4_V_ADD_F32_E32     118, R_VSRC(118), 29
    R4_V_CVT_I32_F32_E32 29, R_VSRC(29)
    R4_V_AND_B32_E32     29, 47, 29
    R4_V_MUL_F32_E32     30, R_VSRC(30), 117
    R4_V_RNDNE_F32_E32   30, R_VSRC(30)
    R4_V_MIN_NUM_F32_E32 30, 43, 30
    R4_V_MAX_NUM_F32_E32 30, 46, 30
    R4_V_ADD_F32_E32     118, R_VSRC(118), 30
    R4_V_CVT_I32_F32_E32 30, R_VSRC(30)
    R4_V_AND_B32_E32     30, 47, 30
    R4_V_MUL_F32_E32     31, R_VSRC(31), 117
    R4_V_RNDNE_F32_E32   31, R_VSRC(31)
    R4_V_MIN_NUM_F32_E32 31, 43, 31
    R4_V_MAX_NUM_F32_E32 31, 46, 31
    R4_V_ADD_F32_E32     118, R_VSRC(118), 31
    R4_V_CVT_I32_F32_E32 31, R_VSRC(31)
    R4_V_AND_B32_E32     31, 47, 31
    R4_V_MUL_F32_E32     32, R_VSRC(32), 117
    R4_V_RNDNE_F32_E32   32, R_VSRC(32)
    R4_V_MIN_NUM_F32_E32 32, 43, 32
    R4_V_MAX_NUM_F32_E32 32, 46, 32
    R4_V_ADD_F32_E32     118, R_VSRC(118), 32
    R4_V_CVT_I32_F32_E32 32, R_VSRC(32)
    R4_V_AND_B32_E32     32, 47, 32
    R4_V_MUL_F32_E32     33, R_VSRC(33), 117
    R4_V_RNDNE_F32_E32   33, R_VSRC(33)
    R4_V_MIN_NUM_F32_E32 33, 43, 33
    R4_V_MAX_NUM_F32_E32 33, 46, 33
    R4_V_ADD_F32_E32     118, R_VSRC(118), 33
    R4_V_CVT_I32_F32_E32 33, R_VSRC(33)
    R4_V_AND_B32_E32     33, 47, 33
    R4_V_MUL_F32_E32     34, R_VSRC(34), 117
    R4_V_RNDNE_F32_E32   34, R_VSRC(34)
    R4_V_MIN_NUM_F32_E32 34, 43, 34
    R4_V_MAX_NUM_F32_E32 34, 46, 34
    R4_V_ADD_F32_E32     118, R_VSRC(118), 34
    R4_V_CVT_I32_F32_E32 34, R_VSRC(34)
    R4_V_AND_B32_E32     34, 47, 34
    R4_V_MUL_F32_E32     35, R_VSRC(35), 117
    R4_V_RNDNE_F32_E32   35, R_VSRC(35)
    R4_V_MIN_NUM_F32_E32 35, 43, 35
    R4_V_MAX_NUM_F32_E32 35, 46, 35
    R4_V_ADD_F32_E32     118, R_VSRC(118), 35
    R4_V_CVT_I32_F32_E32 35, R_VSRC(35)
    R4_V_AND_B32_E32     35, 47, 35
    R4_V_MUL_F32_E32     36, R_VSRC(36), 117
    R4_V_RNDNE_F32_E32   36, R_VSRC(36)
    R4_V_MIN_NUM_F32_E32 36, 43, 36
    R4_V_MAX_NUM_F32_E32 36, 46, 36
    R4_V_ADD_F32_E32     118, R_VSRC(118), 36
    R4_V_CVT_I32_F32_E32 36, R_VSRC(36)
    R4_V_AND_B32_E32     36, 47, 36
    R4_V_MUL_F32_E32     37, R_VSRC(37), 117
    R4_V_RNDNE_F32_E32   37, R_VSRC(37)
    R4_V_MIN_NUM_F32_E32 37, 43, 37
    R4_V_MAX_NUM_F32_E32 37, 46, 37
    R4_V_ADD_F32_E32     118, R_VSRC(118), 37
    R4_V_CVT_I32_F32_E32 37, R_VSRC(37)
    R4_V_AND_B32_E32     37, 47, 37
    R4_V_MUL_F32_E32     38, R_VSRC(38), 117
    R4_V_RNDNE_F32_E32   38, R_VSRC(38)
    R4_V_MIN_NUM_F32_E32 38, 43, 38
    R4_V_MAX_NUM_F32_E32 38, 46, 38
    R4_V_ADD_F32_E32     118, R_VSRC(118), 38
    R4_V_CVT_I32_F32_E32 38, R_VSRC(38)
    R4_V_AND_B32_E32     38, 47, 38
    R4_V_MUL_F32_E32     39, R_VSRC(39), 117
    R4_V_RNDNE_F32_E32   39, R_VSRC(39)
    R4_V_MIN_NUM_F32_E32 39, 43, 39
    R4_V_MAX_NUM_F32_E32 39, 46, 39
    R4_V_ADD_F32_E32     118, R_VSRC(118), 39
    R4_V_CVT_I32_F32_E32 39, R_VSRC(39)
    R4_V_AND_B32_E32     39, 47, 39
    R4_V_LSHLREV_B32_E32 25, R_IMM(8), 25
    R4_V_LSHLREV_B32_E32 26, R_IMM(16), 26
    R4_V_LSHLREV_B32_E32 27, R_IMM(24), 27
    R4_V_OR_B32_E32      121, R_VSRC(24), 25
    R4_V_OR_B32_E32      121, R_VSRC(121), 26
    R4_V_OR_B32_E32      121, R_VSRC(121), 27
    R4_V_LSHLREV_B32_E32 29, R_IMM(8), 29
    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 30
    R4_V_LSHLREV_B32_E32 31, R_IMM(24), 31
    R4_V_OR_B32_E32      122, R_VSRC(28), 29
    R4_V_OR_B32_E32      122, R_VSRC(122), 30
    R4_V_OR_B32_E32      122, R_VSRC(122), 31
    R4_V_LSHLREV_B32_E32 33, R_IMM(8), 33
    R4_V_LSHLREV_B32_E32 34, R_IMM(16), 34
    R4_V_LSHLREV_B32_E32 35, R_IMM(24), 35
    R4_V_OR_B32_E32      123, R_VSRC(32), 33
    R4_V_OR_B32_E32      123, R_VSRC(123), 34
    R4_V_OR_B32_E32      123, R_VSRC(123), 35
    R4_V_LSHLREV_B32_E32 37, R_IMM(8), 37
    R4_V_LSHLREV_B32_E32 38, R_IMM(16), 38
    R4_V_LSHLREV_B32_E32 39, R_IMM(24), 39
    R4_V_OR_B32_E32      124, R_VSRC(36), 37
    R4_V_OR_B32_E32      124, R_VSRC(124), 38
    R4_V_OR_B32_E32      124, R_VSRC(124), 39
    R4_DS_BPERMUTE_B32   115, 4, 118
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     118, R_VSRC(118), 115
    R4_V_MUL_F32_E32     118, R_VSRC(116), 118    ; s = d * sum(q_f)
    R4_GLOBAL_STORE_B64  119, 121, 44, 48
    R4_GLOBAL_STORE_B64  119, 123, 44, 64
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  120, 116, 44, 40
    R4_GLOBAL_STORE_B32  120, 118, 44, 44
    R4_S_MOV_B32         S_EXEC_LO, 32
    ; Q8_1 block 2 of the head (dims 32*2..+31; this lane holds 16, lane ^ 16 the rest)
    R4_V_AND_B32_E32     114, 42, 40
    R4_V_AND_B32_E32     115, 42, 41
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 42
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 43
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 44
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 45
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 46
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 47
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 48
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 49
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 50
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 51
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 52
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 53
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 54
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 55
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_DS_BPERMUTE_B32   115, 4, 114
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115    ; amax
    R4_V_MUL_F32_LIT     116, 0x3C010204, 114      ; d = amax / 127
    R4_V_RCP_F32_E32     117, R_VSRC(114)
    R4_V_MUL_F32_LIT     117, 0x42FE0000, 117
    R4_V_CMP_LT_F32_E32  R_IMM(0), 114
    R4_V_CNDMASK_B32_E32 117, R_IMM(0), 117       ; inv_d
    R4_V_MOV_B32_E32     118, R_IMM(0)             ; sum(q_f)
    R4_V_MUL_F32_E32     40, R_VSRC(40), 117
    R4_V_RNDNE_F32_E32   40, R_VSRC(40)
    R4_V_MIN_NUM_F32_E32 40, 43, 40
    R4_V_MAX_NUM_F32_E32 40, 46, 40
    R4_V_ADD_F32_E32     118, R_VSRC(118), 40
    R4_V_CVT_I32_F32_E32 40, R_VSRC(40)
    R4_V_AND_B32_E32     40, 47, 40
    R4_V_MUL_F32_E32     41, R_VSRC(41), 117
    R4_V_RNDNE_F32_E32   41, R_VSRC(41)
    R4_V_MIN_NUM_F32_E32 41, 43, 41
    R4_V_MAX_NUM_F32_E32 41, 46, 41
    R4_V_ADD_F32_E32     118, R_VSRC(118), 41
    R4_V_CVT_I32_F32_E32 41, R_VSRC(41)
    R4_V_AND_B32_E32     41, 47, 41
    R4_V_MUL_F32_E32     42, R_VSRC(42), 117
    R4_V_RNDNE_F32_E32   42, R_VSRC(42)
    R4_V_MIN_NUM_F32_E32 42, 43, 42
    R4_V_MAX_NUM_F32_E32 42, 46, 42
    R4_V_ADD_F32_E32     118, R_VSRC(118), 42
    R4_V_CVT_I32_F32_E32 42, R_VSRC(42)
    R4_V_AND_B32_E32     42, 47, 42
    R4_V_MUL_F32_E32     43, R_VSRC(43), 117
    R4_V_RNDNE_F32_E32   43, R_VSRC(43)
    R4_V_MIN_NUM_F32_E32 43, 43, 43
    R4_V_MAX_NUM_F32_E32 43, 46, 43
    R4_V_ADD_F32_E32     118, R_VSRC(118), 43
    R4_V_CVT_I32_F32_E32 43, R_VSRC(43)
    R4_V_AND_B32_E32     43, 47, 43
    R4_V_MUL_F32_E32     44, R_VSRC(44), 117
    R4_V_RNDNE_F32_E32   44, R_VSRC(44)
    R4_V_MIN_NUM_F32_E32 44, 43, 44
    R4_V_MAX_NUM_F32_E32 44, 46, 44
    R4_V_ADD_F32_E32     118, R_VSRC(118), 44
    R4_V_CVT_I32_F32_E32 44, R_VSRC(44)
    R4_V_AND_B32_E32     44, 47, 44
    R4_V_MUL_F32_E32     45, R_VSRC(45), 117
    R4_V_RNDNE_F32_E32   45, R_VSRC(45)
    R4_V_MIN_NUM_F32_E32 45, 43, 45
    R4_V_MAX_NUM_F32_E32 45, 46, 45
    R4_V_ADD_F32_E32     118, R_VSRC(118), 45
    R4_V_CVT_I32_F32_E32 45, R_VSRC(45)
    R4_V_AND_B32_E32     45, 47, 45
    R4_V_MUL_F32_E32     46, R_VSRC(46), 117
    R4_V_RNDNE_F32_E32   46, R_VSRC(46)
    R4_V_MIN_NUM_F32_E32 46, 43, 46
    R4_V_MAX_NUM_F32_E32 46, 46, 46
    R4_V_ADD_F32_E32     118, R_VSRC(118), 46
    R4_V_CVT_I32_F32_E32 46, R_VSRC(46)
    R4_V_AND_B32_E32     46, 47, 46
    R4_V_MUL_F32_E32     47, R_VSRC(47), 117
    R4_V_RNDNE_F32_E32   47, R_VSRC(47)
    R4_V_MIN_NUM_F32_E32 47, 43, 47
    R4_V_MAX_NUM_F32_E32 47, 46, 47
    R4_V_ADD_F32_E32     118, R_VSRC(118), 47
    R4_V_CVT_I32_F32_E32 47, R_VSRC(47)
    R4_V_AND_B32_E32     47, 47, 47
    R4_V_MUL_F32_E32     48, R_VSRC(48), 117
    R4_V_RNDNE_F32_E32   48, R_VSRC(48)
    R4_V_MIN_NUM_F32_E32 48, 43, 48
    R4_V_MAX_NUM_F32_E32 48, 46, 48
    R4_V_ADD_F32_E32     118, R_VSRC(118), 48
    R4_V_CVT_I32_F32_E32 48, R_VSRC(48)
    R4_V_AND_B32_E32     48, 47, 48
    R4_V_MUL_F32_E32     49, R_VSRC(49), 117
    R4_V_RNDNE_F32_E32   49, R_VSRC(49)
    R4_V_MIN_NUM_F32_E32 49, 43, 49
    R4_V_MAX_NUM_F32_E32 49, 46, 49
    R4_V_ADD_F32_E32     118, R_VSRC(118), 49
    R4_V_CVT_I32_F32_E32 49, R_VSRC(49)
    R4_V_AND_B32_E32     49, 47, 49
    R4_V_MUL_F32_E32     50, R_VSRC(50), 117
    R4_V_RNDNE_F32_E32   50, R_VSRC(50)
    R4_V_MIN_NUM_F32_E32 50, 43, 50
    R4_V_MAX_NUM_F32_E32 50, 46, 50
    R4_V_ADD_F32_E32     118, R_VSRC(118), 50
    R4_V_CVT_I32_F32_E32 50, R_VSRC(50)
    R4_V_AND_B32_E32     50, 47, 50
    R4_V_MUL_F32_E32     51, R_VSRC(51), 117
    R4_V_RNDNE_F32_E32   51, R_VSRC(51)
    R4_V_MIN_NUM_F32_E32 51, 43, 51
    R4_V_MAX_NUM_F32_E32 51, 46, 51
    R4_V_ADD_F32_E32     118, R_VSRC(118), 51
    R4_V_CVT_I32_F32_E32 51, R_VSRC(51)
    R4_V_AND_B32_E32     51, 47, 51
    R4_V_MUL_F32_E32     52, R_VSRC(52), 117
    R4_V_RNDNE_F32_E32   52, R_VSRC(52)
    R4_V_MIN_NUM_F32_E32 52, 43, 52
    R4_V_MAX_NUM_F32_E32 52, 46, 52
    R4_V_ADD_F32_E32     118, R_VSRC(118), 52
    R4_V_CVT_I32_F32_E32 52, R_VSRC(52)
    R4_V_AND_B32_E32     52, 47, 52
    R4_V_MUL_F32_E32     53, R_VSRC(53), 117
    R4_V_RNDNE_F32_E32   53, R_VSRC(53)
    R4_V_MIN_NUM_F32_E32 53, 43, 53
    R4_V_MAX_NUM_F32_E32 53, 46, 53
    R4_V_ADD_F32_E32     118, R_VSRC(118), 53
    R4_V_CVT_I32_F32_E32 53, R_VSRC(53)
    R4_V_AND_B32_E32     53, 47, 53
    R4_V_MUL_F32_E32     54, R_VSRC(54), 117
    R4_V_RNDNE_F32_E32   54, R_VSRC(54)
    R4_V_MIN_NUM_F32_E32 54, 43, 54
    R4_V_MAX_NUM_F32_E32 54, 46, 54
    R4_V_ADD_F32_E32     118, R_VSRC(118), 54
    R4_V_CVT_I32_F32_E32 54, R_VSRC(54)
    R4_V_AND_B32_E32     54, 47, 54
    R4_V_MUL_F32_E32     55, R_VSRC(55), 117
    R4_V_RNDNE_F32_E32   55, R_VSRC(55)
    R4_V_MIN_NUM_F32_E32 55, 43, 55
    R4_V_MAX_NUM_F32_E32 55, 46, 55
    R4_V_ADD_F32_E32     118, R_VSRC(118), 55
    R4_V_CVT_I32_F32_E32 55, R_VSRC(55)
    R4_V_AND_B32_E32     55, 47, 55
    R4_V_LSHLREV_B32_E32 41, R_IMM(8), 41
    R4_V_LSHLREV_B32_E32 42, R_IMM(16), 42
    R4_V_LSHLREV_B32_E32 43, R_IMM(24), 43
    R4_V_OR_B32_E32      121, R_VSRC(40), 41
    R4_V_OR_B32_E32      121, R_VSRC(121), 42
    R4_V_OR_B32_E32      121, R_VSRC(121), 43
    R4_V_LSHLREV_B32_E32 45, R_IMM(8), 45
    R4_V_LSHLREV_B32_E32 46, R_IMM(16), 46
    R4_V_LSHLREV_B32_E32 47, R_IMM(24), 47
    R4_V_OR_B32_E32      122, R_VSRC(44), 45
    R4_V_OR_B32_E32      122, R_VSRC(122), 46
    R4_V_OR_B32_E32      122, R_VSRC(122), 47
    R4_V_LSHLREV_B32_E32 49, R_IMM(8), 49
    R4_V_LSHLREV_B32_E32 50, R_IMM(16), 50
    R4_V_LSHLREV_B32_E32 51, R_IMM(24), 51
    R4_V_OR_B32_E32      123, R_VSRC(48), 49
    R4_V_OR_B32_E32      123, R_VSRC(123), 50
    R4_V_OR_B32_E32      123, R_VSRC(123), 51
    R4_V_LSHLREV_B32_E32 53, R_IMM(8), 53
    R4_V_LSHLREV_B32_E32 54, R_IMM(16), 54
    R4_V_LSHLREV_B32_E32 55, R_IMM(24), 55
    R4_V_OR_B32_E32      124, R_VSRC(52), 53
    R4_V_OR_B32_E32      124, R_VSRC(124), 54
    R4_V_OR_B32_E32      124, R_VSRC(124), 55
    R4_DS_BPERMUTE_B32   115, 4, 118
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     118, R_VSRC(118), 115
    R4_V_MUL_F32_E32     118, R_VSRC(116), 118    ; s = d * sum(q_f)
    R4_GLOBAL_STORE_B64  119, 121, 44, 88
    R4_GLOBAL_STORE_B64  119, 123, 44, 104
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  120, 116, 44, 80
    R4_GLOBAL_STORE_B32  120, 118, 44, 84
    R4_S_MOV_B32         S_EXEC_LO, 32
    ; Q8_1 block 3 of the head (dims 32*3..+31; this lane holds 16, lane ^ 16 the rest)
    R4_V_AND_B32_E32     114, 42, 56
    R4_V_AND_B32_E32     115, 42, 57
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 58
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 59
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 60
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 61
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 62
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 63
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 64
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 65
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 66
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 67
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 68
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 69
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 70
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_AND_B32_E32     115, 42, 71
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_DS_BPERMUTE_B32   115, 4, 114
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115    ; amax
    R4_V_MUL_F32_LIT     116, 0x3C010204, 114      ; d = amax / 127
    R4_V_RCP_F32_E32     117, R_VSRC(114)
    R4_V_MUL_F32_LIT     117, 0x42FE0000, 117
    R4_V_CMP_LT_F32_E32  R_IMM(0), 114
    R4_V_CNDMASK_B32_E32 117, R_IMM(0), 117       ; inv_d
    R4_V_MOV_B32_E32     118, R_IMM(0)             ; sum(q_f)
    R4_V_MUL_F32_E32     56, R_VSRC(56), 117
    R4_V_RNDNE_F32_E32   56, R_VSRC(56)
    R4_V_MIN_NUM_F32_E32 56, 43, 56
    R4_V_MAX_NUM_F32_E32 56, 46, 56
    R4_V_ADD_F32_E32     118, R_VSRC(118), 56
    R4_V_CVT_I32_F32_E32 56, R_VSRC(56)
    R4_V_AND_B32_E32     56, 47, 56
    R4_V_MUL_F32_E32     57, R_VSRC(57), 117
    R4_V_RNDNE_F32_E32   57, R_VSRC(57)
    R4_V_MIN_NUM_F32_E32 57, 43, 57
    R4_V_MAX_NUM_F32_E32 57, 46, 57
    R4_V_ADD_F32_E32     118, R_VSRC(118), 57
    R4_V_CVT_I32_F32_E32 57, R_VSRC(57)
    R4_V_AND_B32_E32     57, 47, 57
    R4_V_MUL_F32_E32     58, R_VSRC(58), 117
    R4_V_RNDNE_F32_E32   58, R_VSRC(58)
    R4_V_MIN_NUM_F32_E32 58, 43, 58
    R4_V_MAX_NUM_F32_E32 58, 46, 58
    R4_V_ADD_F32_E32     118, R_VSRC(118), 58
    R4_V_CVT_I32_F32_E32 58, R_VSRC(58)
    R4_V_AND_B32_E32     58, 47, 58
    R4_V_MUL_F32_E32     59, R_VSRC(59), 117
    R4_V_RNDNE_F32_E32   59, R_VSRC(59)
    R4_V_MIN_NUM_F32_E32 59, 43, 59
    R4_V_MAX_NUM_F32_E32 59, 46, 59
    R4_V_ADD_F32_E32     118, R_VSRC(118), 59
    R4_V_CVT_I32_F32_E32 59, R_VSRC(59)
    R4_V_AND_B32_E32     59, 47, 59
    R4_V_MUL_F32_E32     60, R_VSRC(60), 117
    R4_V_RNDNE_F32_E32   60, R_VSRC(60)
    R4_V_MIN_NUM_F32_E32 60, 43, 60
    R4_V_MAX_NUM_F32_E32 60, 46, 60
    R4_V_ADD_F32_E32     118, R_VSRC(118), 60
    R4_V_CVT_I32_F32_E32 60, R_VSRC(60)
    R4_V_AND_B32_E32     60, 47, 60
    R4_V_MUL_F32_E32     61, R_VSRC(61), 117
    R4_V_RNDNE_F32_E32   61, R_VSRC(61)
    R4_V_MIN_NUM_F32_E32 61, 43, 61
    R4_V_MAX_NUM_F32_E32 61, 46, 61
    R4_V_ADD_F32_E32     118, R_VSRC(118), 61
    R4_V_CVT_I32_F32_E32 61, R_VSRC(61)
    R4_V_AND_B32_E32     61, 47, 61
    R4_V_MUL_F32_E32     62, R_VSRC(62), 117
    R4_V_RNDNE_F32_E32   62, R_VSRC(62)
    R4_V_MIN_NUM_F32_E32 62, 43, 62
    R4_V_MAX_NUM_F32_E32 62, 46, 62
    R4_V_ADD_F32_E32     118, R_VSRC(118), 62
    R4_V_CVT_I32_F32_E32 62, R_VSRC(62)
    R4_V_AND_B32_E32     62, 47, 62
    R4_V_MUL_F32_E32     63, R_VSRC(63), 117
    R4_V_RNDNE_F32_E32   63, R_VSRC(63)
    R4_V_MIN_NUM_F32_E32 63, 43, 63
    R4_V_MAX_NUM_F32_E32 63, 46, 63
    R4_V_ADD_F32_E32     118, R_VSRC(118), 63
    R4_V_CVT_I32_F32_E32 63, R_VSRC(63)
    R4_V_AND_B32_E32     63, 47, 63
    R4_V_MUL_F32_E32     64, R_VSRC(64), 117
    R4_V_RNDNE_F32_E32   64, R_VSRC(64)
    R4_V_MIN_NUM_F32_E32 64, 43, 64
    R4_V_MAX_NUM_F32_E32 64, 46, 64
    R4_V_ADD_F32_E32     118, R_VSRC(118), 64
    R4_V_CVT_I32_F32_E32 64, R_VSRC(64)
    R4_V_AND_B32_E32     64, 47, 64
    R4_V_MUL_F32_E32     65, R_VSRC(65), 117
    R4_V_RNDNE_F32_E32   65, R_VSRC(65)
    R4_V_MIN_NUM_F32_E32 65, 43, 65
    R4_V_MAX_NUM_F32_E32 65, 46, 65
    R4_V_ADD_F32_E32     118, R_VSRC(118), 65
    R4_V_CVT_I32_F32_E32 65, R_VSRC(65)
    R4_V_AND_B32_E32     65, 47, 65
    R4_V_MUL_F32_E32     66, R_VSRC(66), 117
    R4_V_RNDNE_F32_E32   66, R_VSRC(66)
    R4_V_MIN_NUM_F32_E32 66, 43, 66
    R4_V_MAX_NUM_F32_E32 66, 46, 66
    R4_V_ADD_F32_E32     118, R_VSRC(118), 66
    R4_V_CVT_I32_F32_E32 66, R_VSRC(66)
    R4_V_AND_B32_E32     66, 47, 66
    R4_V_MUL_F32_E32     67, R_VSRC(67), 117
    R4_V_RNDNE_F32_E32   67, R_VSRC(67)
    R4_V_MIN_NUM_F32_E32 67, 43, 67
    R4_V_MAX_NUM_F32_E32 67, 46, 67
    R4_V_ADD_F32_E32     118, R_VSRC(118), 67
    R4_V_CVT_I32_F32_E32 67, R_VSRC(67)
    R4_V_AND_B32_E32     67, 47, 67
    R4_V_MUL_F32_E32     68, R_VSRC(68), 117
    R4_V_RNDNE_F32_E32   68, R_VSRC(68)
    R4_V_MIN_NUM_F32_E32 68, 43, 68
    R4_V_MAX_NUM_F32_E32 68, 46, 68
    R4_V_ADD_F32_E32     118, R_VSRC(118), 68
    R4_V_CVT_I32_F32_E32 68, R_VSRC(68)
    R4_V_AND_B32_E32     68, 47, 68
    R4_V_MUL_F32_E32     69, R_VSRC(69), 117
    R4_V_RNDNE_F32_E32   69, R_VSRC(69)
    R4_V_MIN_NUM_F32_E32 69, 43, 69
    R4_V_MAX_NUM_F32_E32 69, 46, 69
    R4_V_ADD_F32_E32     118, R_VSRC(118), 69
    R4_V_CVT_I32_F32_E32 69, R_VSRC(69)
    R4_V_AND_B32_E32     69, 47, 69
    R4_V_MUL_F32_E32     70, R_VSRC(70), 117
    R4_V_RNDNE_F32_E32   70, R_VSRC(70)
    R4_V_MIN_NUM_F32_E32 70, 43, 70
    R4_V_MAX_NUM_F32_E32 70, 46, 70
    R4_V_ADD_F32_E32     118, R_VSRC(118), 70
    R4_V_CVT_I32_F32_E32 70, R_VSRC(70)
    R4_V_AND_B32_E32     70, 47, 70
    R4_V_MUL_F32_E32     71, R_VSRC(71), 117
    R4_V_RNDNE_F32_E32   71, R_VSRC(71)
    R4_V_MIN_NUM_F32_E32 71, 43, 71
    R4_V_MAX_NUM_F32_E32 71, 46, 71
    R4_V_ADD_F32_E32     118, R_VSRC(118), 71
    R4_V_CVT_I32_F32_E32 71, R_VSRC(71)
    R4_V_AND_B32_E32     71, 47, 71
    R4_V_LSHLREV_B32_E32 57, R_IMM(8), 57
    R4_V_LSHLREV_B32_E32 58, R_IMM(16), 58
    R4_V_LSHLREV_B32_E32 59, R_IMM(24), 59
    R4_V_OR_B32_E32      121, R_VSRC(56), 57
    R4_V_OR_B32_E32      121, R_VSRC(121), 58
    R4_V_OR_B32_E32      121, R_VSRC(121), 59
    R4_V_LSHLREV_B32_E32 61, R_IMM(8), 61
    R4_V_LSHLREV_B32_E32 62, R_IMM(16), 62
    R4_V_LSHLREV_B32_E32 63, R_IMM(24), 63
    R4_V_OR_B32_E32      122, R_VSRC(60), 61
    R4_V_OR_B32_E32      122, R_VSRC(122), 62
    R4_V_OR_B32_E32      122, R_VSRC(122), 63
    R4_V_LSHLREV_B32_E32 65, R_IMM(8), 65
    R4_V_LSHLREV_B32_E32 66, R_IMM(16), 66
    R4_V_LSHLREV_B32_E32 67, R_IMM(24), 67
    R4_V_OR_B32_E32      123, R_VSRC(64), 65
    R4_V_OR_B32_E32      123, R_VSRC(123), 66
    R4_V_OR_B32_E32      123, R_VSRC(123), 67
    R4_V_LSHLREV_B32_E32 69, R_IMM(8), 69
    R4_V_LSHLREV_B32_E32 70, R_IMM(16), 70
    R4_V_LSHLREV_B32_E32 71, R_IMM(24), 71
    R4_V_OR_B32_E32      124, R_VSRC(68), 69
    R4_V_OR_B32_E32      124, R_VSRC(124), 70
    R4_V_OR_B32_E32      124, R_VSRC(124), 71
    R4_DS_BPERMUTE_B32   115, 4, 118
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     118, R_VSRC(118), 115
    R4_V_MUL_F32_E32     118, R_VSRC(116), 118    ; s = d * sum(q_f)
    R4_GLOBAL_STORE_B64  119, 121, 44, 128
    R4_GLOBAL_STORE_B64  119, 123, 44, 144
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  120, 116, 44, 120
    R4_GLOBAL_STORE_B32  120, 118, 44, 124
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_ENDPGM

.store_partial:
    ; Epilogue: m, l for the 16 heads (lanes 0..15) and O^T in accumulator layout
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 0           ; lane * 8
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 0           ; lane * 16
%assign _j 0
%rep 16
    R4_GLOBAL_STORE_B128 113, (8 + _j * 4), 4, (_j * 512)
%assign _j (_j + 1)
%endrep
    R4_S_ENDPGM
