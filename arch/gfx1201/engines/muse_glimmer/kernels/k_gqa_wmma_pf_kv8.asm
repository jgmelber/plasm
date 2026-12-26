; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; muse_glimmer/kernels/k_gqa_wmma_pf_kv8.asm
; Pure-NASM RDNA4 (gfx1201) 4-Wave Cooperative FP16-WMMA Flash-GQA Prefill SDPA
; reading Sushi 8.5-bit Affine KV8 Cache (bits=8, group_size=64, 272 B/pos)
; (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV)
; + SWA-2048 Ring / Global Full Causal + Sigmoid Output Gate + inline Q8_1
;
; V3 Shape-Optimized 4-Wave Cooperative Design (block_x = 128, 8,192 B LDS, 128 VGPRs):
;   - 4 consecutive Q tokens (4 Wave32s) share ONE KV head & cooperatively load
;     K[16, 128] (4 KiB LDS) + V[16, 128] (4 KiB LDS) in 100% coalesced 128B bursts:
;       * 8-row Q tile shares each KV8 tile across 8 Q rows (see PR #172)
;       * 8 threads/pos -> 2 b128/thread for K + 2 for V
;       * 3x higher occupancy (24 waves/CU vs 8 waves/CU in 64 KiB LDS)
;       * V global loads 100% overlapped with S=K@Q^T WMMAs + softmax + O*=alpha
;       * Only 2 workgroup barriers per 16-pos KV tile (0 barriers in epilogue).
;   - Automatic barrier-free fallback path (using private 2 KiB LDS/wave) for the
;     <=1% tail/slot-straddling WGs -> 100% bit-identical for ANY B=1..256 & multi-slot CB
;
; Kernarg (56B):
;   +0x00: u64 out_q8       (Q8_1[B, 128], stride 5120 B)
;   +0x08: u64 qkvg         (float[B, 8704], Q at +0, Gate at +18432, stride 34816 B)
;   +0x10: u64 K_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x18: u64 V_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x20: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x28: u32 is_swa
;   +0x2C: u32 slot_bytes
;   +0x30: u32 B
;   +0x34: u32 pad
; Launch: block_x = 128, grid_x = ((B + 3) >> 2) * 2 * 128 (= n_rtiles << 8), lds_bytes = 8192
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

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

; Dequantize 8 u8s (v_lo, v_hi) + packed f16x2 {scale, bias} (v_sb) -> 4 packed f16x2 (vdst..vdst+3).
; Uses s44=0x64006400 (1024.0h), s45=0xE400E400 (-1024.0h), s46=0x05010500, s47=0x05030502.
; Safe in-place when vdst == v_lo and v_sb == vdst + 2 (saves v_sb -> v_save first).
%macro DEQUANT8_KV8_TO_F16X2 11             ; vdst4, v_lo, v_hi, v_sb, vt0, vt1, vt2, vt3, vs, vb, v_save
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

%macro R4_V_CVT_F16_F32_E32 2               ; vdst, src0 (RNE)
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B128 3                   ; vaddr, vdata(4), offset16
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3                    ; vdst(4), vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_U16 3                     ; vdst, vaddr, offset16
    dd (0xD8F00000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_LOAD_U16_D16_HI 3              ; vdst, vaddr, offset16
    dd (0xDA9C0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6                  ; vdstX, srcX0(9b), vsrcX1, vdstY, srcY0(9b), vsrcY1
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro PACK_RNE_F16 4                       ; dst, f_lo, f_hi, v_tmp
    R4_V_CVT_F16_F32_E32 %1, R_VSRC(%2)
    R4_V_CVT_F16_F32_E32 %4, R_VSRC(%3)
    R4_V_AND_B32_E32     %1, 25, %1
    R4_V_LSHLREV_B32_E32 %4, R_IMM(16), %4
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %4
%endmacro

; Pair-pipelined V^T LDS load + WMMA (stride = 256 B/pos in 4 KiB LDS, v3 = base + half*2048 + m*2)
%macro WMMA_PV_PAIR_256 2                   ; db0, db1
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

; Fallback half-V^T LDS load + WMMA (stride = 128 B/pos in private 2 KiB LDS, v3 = wave*2048 + half*1024 + m*2)
%macro WMMA_PV_PAIR_128 3                   ; db_out0, db_out1, local_db0 (0 or 2)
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

; Online softmax + P_f16 pack + VOPD O *= alpha (shared by coop & fallback)
%macro ONLINE_SOFTMAX_RESCALE 1             ; skip_label
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(72), 73
    R4_V_MAX_NUM_F32_E32 113, R_VSRC(74), 75
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(76), 77
    R4_V_MAX_NUM_F32_E32 115, R_VSRC(78), 79
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 113
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 114
    R4_DS_BPERMUTE_B32   113, 4, 112
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 112, R_VSRC(112), 113      ; m_tile

    ; (1/sqrt(128)) * log2(e) = 0.12751742999733163f = 0x3E0295B5
    R4_V_CMP_LT_F32_E32  R_VSRC(5), 112
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_MAX_NUM_F32_E32 117, R_VSRC(5), 112
    R4_V_SUB_F32_E32     116, R_VSRC(5), 117
    R4_V_MUL_F32_LIT     116, 0x3E0295B5, 116
    R4_V_EXP_F32_E32     116, R_VSRC(116)           ; v116 = alpha (bank 0)
    R4_V_MOV_B32_E32     5, R_VSRC(117)             ; m_run = m_new

%assign _sr 0
%rep 8
    R4_V_SUB_F32_E32     (72 + _sr), R_VSRC(72 + _sr), 117
    R4_V_MUL_F32_LIT     (72 + _sr), 0x3E0295B5, (72 + _sr)
    R4_V_EXP_F32_E32     (72 + _sr), R_VSRC(72 + _sr)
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
    R4_V_ADD_F32_E32     112, R_VSRC(112), 113      ; l_tile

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

RDNA4_KERNEL_DESC 256, 56, 16384, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. n_rtiles*2 - 1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_q8, s[6:7]=qkvg, s[8:9]=Kc, s[10:11]=Vc
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=row_meta, s14=is_swa, s15=slot_bytes
    R4_S_LOAD_B32        38, 0, 48                  ; s38 = B
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        39, 2, R_IMM(1)            ; row_blk = tgid >> 1
    R4_S_LSHL_B32        39, 39, R_IMM(3)           ; s39 = r0 = row_blk * 8 (BQ=8)
    R4_S_AND_B32         18, 2, R_IMM(1)            ; s18 = kvh (0 or 1)

    ; wave_id = tid >> 5 -> s17 (0..7); row = r0 + wave_id -> s16
    R4_V_LSHRREV_B32_E32 112, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 17, 112
    R4_S_ADD_CO_U32      16, 39, 17                 ; s16 = row

    ; Check cooperative eligibility: (r0 + 7 < B) && same slot_id && 0 <= pos7-pos0 <= 15 && monotone
    R4_S_MOV_B32         40, R_IMM(0)               ; s40 = is_coop = 0
    R4_S_ADD_CO_U32      19, 39, R_IMM(7)
    R4_S_CMP_LT_U32      19, 38                     ; r0 + 7 < B?
    R4_S_CBRANCH_SCC0    .coop_chk_done

    ; Load all 8 {pos, slot} pairs from row_meta + r0 * 8 -> s[40:55]
    R4_S_LSHL_B32        19, 39, R_IMM(3)
    R4_S_ADD_CO_U32      32, 12, 19
    R4_S_ADD_CO_CI_U32   33, 13, R_IMM(0)
    R4_S_LOAD_B256       40, 32, 0                  ; s40=p0,41=sl0 .. s46=p3,47=sl3
    R4_S_LOAD_B256       48, 32, 32                 ; s48=p4,49=sl4 .. s54=p7,55=sl7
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
    R4_S_CMP_GE_U32      42, 40                     ; p1 >= p0
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      44, 42                     ; p2 >= p1
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      46, 44                     ; p3 >= p2
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      48, 46                     ; p4 >= p3
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      50, 48                     ; p5 >= p4
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      52, 50                     ; p6 >= p5
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_CMP_GE_U32      54, 52                     ; p7 >= p6
    R4_S_CBRANCH_SCC0    .not_coop
    R4_S_SUB_CO_U32      19, 54, 40                 ; p7 - p0
    R4_S_CMP_LT_U32      19, R_IMM(16)              ; p7 - p0 <= 15?
    R4_S_CBRANCH_SCC0    .not_coop

    ; Cooperative Save s28 = p7 (pos_max_wg), s24 = p0 (temp), s40 = 1
    R4_S_MOV_B32         28, 54                     ; s28 = pos_max_wg = p7
    R4_S_MOV_B32         24, 40                     ; s24 = p0
    R4_S_MOV_B32         40, R_IMM(1)               ; s40 = is_coop = 1
    R4_S_BRANCH          .coop_chk_done
.not_coop:
    R4_S_MOV_B32         40, R_IMM(0)
.coop_chk_done:

    ; If fallback (is_coop == 0) and row >= B, exit immediately
    R4_S_CMP_LT_U32      16, 38
    R4_S_CBRANCH_SCC1    .row_in_bounds
    R4_S_ENDPGM
.row_in_bounds:

    ; Load own {cur_pos (s20), slot_id (s21)}
    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0
    R4_S_WAIT_KMCNT      0

    ; Offset out_q8 += row * 5120
    R4_S_MOV_B32_LIT     19, 5120
    R4_S_MUL_I32         19, 16, 19
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Offset qkvg += row * 34816 + kvh * 8192; Gate = Q + 18432
    R4_S_MOV_B32_LIT     19, 34816
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHL_B32        32, 18, R_IMM(13)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 18432
    R4_S_ADD_CO_U32      22, 6, 19
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

    ; 64-bit KV8 slot offset + split-array sb_base = ((slot_bytes >> 4) * 0xF0F0F0F1 >> 36) << 8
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

    R4_S_LSHL_B32        32, 18, R_IMM(3)           ; kvh * 8
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      12, 8, 19                  ; s[12:13] = K_sb_base
    R4_S_ADD_CO_CI_U32   13, 9, R_IMM(0)
    R4_S_ADD_CO_U32      42, 10, 19                 ; s[42:43] = V_sb_base
    R4_S_ADD_CO_CI_U32   43, 11, R_IMM(0)

    R4_S_LSHL_B32        32, 18, R_IMM(7)           ; kvh * 128
    R4_S_ADD_CO_U32      8, 8, 32                   ; s[8:9] = K_q_base
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32                 ; s[10:11] = V_q_base
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Per-lane constants: lane = v0 & 31, m = col = lane & 15 -> v1, half = lane >> 4 -> v74
    R4_V_AND_B32_E32     112, R_IMM(31), 0          ; lane (0..31)
    R4_V_AND_B32_E32     1, R_IMM(15), 112          ; v1 = m = col (0..15)
    R4_V_LSHRREV_B32_E32 74, R_IMM(4), 112          ; v74 = half (0 or 1)

    ; v4 = (lane ^ 16) * 4
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    ; Load Q [16 Q heads, 128 F32] ONCE -> pack RNE FP16 into v[80:111] (NO pre-scale)
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1            ; col * 512
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 74           ; half * 32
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

    ; Compute own t_start -> s26
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .own_ts_done
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    .own_ts_done
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      26, 20, 19
.own_ts_done:

    ; Initialize O[0..63] = 0, m_run (v5) = -2^99, l_run (v6) = 0
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)               ; first_tile = 1
    R4_S_MOV_B32_LIT     44, 0x64006400             ; {1024.0h, 1024.0h}
    R4_S_MOV_B32_LIT     45, 0xE400E400             ; {-1024.0h, -1024.0h}
    R4_S_MOV_B32_LIT     46, 0x05010500             ; perm bytes 0,1 -> 1024+b
    R4_S_MOV_B32_LIT     47, 0x05030502             ; perm bytes 2,3 -> 1024+b

    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fallback_path

    ; =========================================================================
    ; FAST 4-WAVE COOPERATIVE PATH (4 Q tokens share K[16,128] & V[16,128] in 8 KiB LDS)
    ; =========================================================================
    ; Compute t_blk = t_start(p0) -> s24 (currently s24 holds p0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wg_ts_zero
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      24, 19
    R4_S_CBRANCH_SCC0    .wg_ts_zero
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      24, 24, 19
    ; Align t_wg_start to fixed 16-pos tile grid -> 100% batch/slot/chunk phase invariance
    R4_S_LSHR_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_BRANCH          .wg_ts_done
.wg_ts_zero:
    R4_S_MOV_B32         24, R_IMM(0)
.wg_ts_done:

    ; Cooperative BQ=8 LDS addressing (XOR-swizzled K permuted LDS layout):
    ;   v2, v124, v125, v126 = m*256 + (((db*2 + half) ^ (m & 7)) * 16) for db=0..3 (+128 for db=4..7)
    ;   v3   = v_lds_v_rd = 4096 + half * 2048 + m * 2 (reads V^T from LDS 4096..8191)
    ;   v7   = v_lds_k_st = pos_t*256 + ((col_t ^ (pos_t & 7)) * 16) (writes swizzled K @ 0..4095)
    ;   v127 = v_lds_v_st = 4096 + pos_t*256 + col_t*16 (writes linear V @ 4096..8191)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; v112 = half (0 or 1)
    R4_V_AND_B32_E32     113, R_IMM(7), 1           ; v113 = m & 7
    R4_V_LSHLREV_B32_E32 114, R_IMM(8), 1           ; v114 = m * 256

    ; db=0 -> v2
    R4_V_XOR_B32_E32     2, R_VSRC(112), 113
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(114), 2
    ; db=1 -> v124
    R4_V_OR_B32_E32      124, R_IMM(2), 112
    R4_V_XOR_B32_E32     124, R_VSRC(124), 113
    R4_V_LSHLREV_B32_E32 124, R_IMM(4), 124
    R4_V_ADD_NC_U32_E32  124, R_VSRC(114), 124
    ; db=2 -> v125
    R4_V_OR_B32_E32      125, R_IMM(4), 112
    R4_V_XOR_B32_E32     125, R_VSRC(125), 113
    R4_V_LSHLREV_B32_E32 125, R_IMM(4), 125
    R4_V_ADD_NC_U32_E32  125, R_VSRC(114), 125
    ; db=3 -> v126
    R4_V_OR_B32_E32      126, R_IMM(6), 112
    R4_V_XOR_B32_E32     126, R_VSRC(126), 113
    R4_V_LSHLREV_B32_E32 126, R_IMM(4), 126
    R4_V_ADD_NC_U32_E32  126, R_VSRC(114), 126

    R4_V_LSHLREV_B32_E32 3, R_IMM(11), 112          ; half * 2048
    R4_V_LSHLREV_B32_E32 113, R_IMM(1), 1           ; m * 2
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_MOV_B32_LIT     113, 4096
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113          ; v3 = v_lds_v_rd

    ; 256 threads = 16 threads/pos x 16 positions: pos_t = tid >> 4, col_t = tid & 15
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 0           ; pos_t (0..15)
    R4_V_AND_B32_E32     114, R_IMM(15), 0          ; col_t (0..15)
    R4_V_LSHLREV_B32_E32 7, R_IMM(8), 113           ; pos_t * 256
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 114         ; col_t * 16
    R4_V_ADD_NC_U32_E32  127, R_VSRC(7), 115
    R4_V_MOV_B32_LIT     115, 4096
    R4_V_ADD_NC_U32_E32  127, R_VSRC(127), 115      ; v127 = v_lds_v_st (linear V)
    R4_V_AND_B32_E32     113, R_IMM(7), 113         ; pos_t & 7
    R4_V_XOR_B32_E32     114, R_VSRC(114), 113      ; swz_col = col_t ^ (pos_t & 7)
    R4_V_LSHLREV_B32_E32 114, R_IMM(4), 114
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 114          ; v7 = v_lds_k_st (XOR-swizzled K)

.coop_loop:
    ; 1. ALL 256 threads load KV8 K_u8 (b64) + K_sb (b32) + overlapped V_u8 (b64) + V_sb (b32)
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 0           ; pos_t (0..15)
    R4_V_ADD_NC_U32_E32  112, 24, 112               ; t_abs = t_blk + pos_t
    R4_V_CMP_GE_U32_E32  28, 112                    ; vcc = (pos_max_wg >= t_abs)
    R4_S_MOV_B32         31, S_VCC_LO               ; s31 = load_valid_mask

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_nowrap
    R4_V_AND_B32_E32     112, 27, 112               ; t_slot = t_abs & 4095
.coop_nowrap:
    R4_V_AND_B32_E32     113, R_IMM(15), 0          ; col_t (0..15)
    R4_V_LSHLREV_B32_E32 117, R_IMM(4), 112         ; t_slot * 16
    R4_V_LSHRREV_B32_E32 118, R_IMM(3), 113         ; g = col_t >> 3 (0 or 1)
    R4_V_LSHLREV_B32_E32 118, R_IMM(2), 118         ; g * 4
    R4_V_ADD_NC_U32_E32  117, R_VSRC(117), 118      ; v117 = sb_vaddr (t_slot*16 + g*4)

    R4_V_LSHLREV_B32_E32 112, R_IMM(8), 112         ; t_slot * 256
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 113         ; col_t * 8
    R4_V_ADD_NC_U32_E32  116, R_VSRC(112), 113      ; v116 = q_vaddr (t_slot*256 + col_t*8)

    ; Check if full WG tile (t_blk + 15 <= pos_max_wg) -> zero divergence
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      28, 19
    R4_S_CBRANCH_SCC0    .coop_load_part

    R4_GLOBAL_LOAD_B64   112, 116, 8,  0            ; K_u8 (8 B)
    R4_GLOBAL_LOAD_B32   114, 117, 12, 0            ; K_sb (4 B, L1$ broadcast)
    R4_GLOBAL_LOAD_B64   120, 116, 10, 0            ; V_u8 (8 B, overlapped)
    R4_GLOBAL_LOAD_B32   122, 117, 42, 0            ; V_sb (4 B, overlapped)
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
    ; Wait for K_u8 + K_sb (keep V_u8 + V_sb in flight) -> dequant to f16x2 -> store swizzled K
    R4_S_WAIT_LOADCNT    2
    DEQUANT8_KV8_TO_F16X2 112, 112, 113, 114, 72, 73, 74, 75, 76, 77, 78
    R4_DS_STORE_B128     7, 112, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 2. If this wave has 0 valid positions in [t_blk..t_blk+15], skip S & softmax
    R4_S_CMP_GE_U32      20, 24                     ; cur_pos >= t_blk?
    R4_S_CBRANCH_SCC0    .coop_v_store
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      19, 26                     ; t_blk + 15 >= t_start_own?
    R4_S_CBRANCH_SCC0    .coop_v_store

    ; 3. S = K @ Q^T reading XOR-swizzled K from LDS 0..4095 (XOR-swizzled, bank-conflict-free)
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

    ; Fast interior check: if (t_blk >= t_start_own) && (cur_pos >= t_blk + 15) -> skip masking
    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    .coop_mask
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC1    .coop_softmax

.coop_mask:
    ; Exact two-sided mask: keep S[r] iff t_start_own (s26) <= (t_blk + half*8 + r) <= cur_pos (s20)
    R4_V_AND_B32_E32     118, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 118, R_IMM(1), 118         ; half * 8
    R4_V_ADD_NC_U32_E32  118, 24, 118               ; t_blk + half * 8
    R4_V_MOV_B32_E32     117, 29                    ; -inf
%assign _r 0
%rep 8
    R4_V_CMP_LE_U32_E32  26, 118                    ; t_start_own <= t?
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 118                    ; cur_pos >= t?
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
    ; 4. Wait for V_u8 + V_sb -> dequant to f16x2 -> store linear V to LDS 4096..8191 + barrier
    R4_S_WAIT_LOADCNT    0
    DEQUANT8_KV8_TO_F16X2 120, 120, 121, 122, 112, 113, 114, 115, 116, 117, 118
    R4_DS_STORE_B128     127, 120, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 5. O += V^T @ P^T (skip if 0 valid positions in [t_blk..t_blk+15])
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
    R4_S_CMP_GE_U32      28, 24                     ; pos_max_wg >= t_blk?
    R4_S_CBRANCH_SCC1    .coop_loop

    ; One final barrier before waves repurpose LDS as 4 x 2 KiB private epilogue buffers
    R4_S_BARRIER
    R4_S_BRANCH          .epilogue

    ; =========================================================================
    ; BARRIER-FREE FALLBACK PATH (<=1% tail or multi-slot boundary WGs)
    ; Each active wave uses its private 2 KiB LDS slice (wave_id * 2048)
    ; =========================================================================
.fallback_path:
    ; Align t_blk to fixed 16-pos tile grid (matches .coop_loop bit-for-bit)
    R4_S_LSHR_B32        24, 26, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        32, 17, R_IMM(11)          ; s32 = wave_id * 2048 (private LDS base)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half (0 or 1)

    ; v2 = private V store addr (stride 128 B/pos) = wave_id*2048 + m*128 + half*16
    R4_V_LSHLREV_B32_E32 2, R_IMM(7), 1             ; m * 128
    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 112         ; half * 16
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 113
    R4_V_ADD_NC_U32_E32  2, 32, 2

    ; v3 = private V^T read addr (stride 128 B/pos) = wave_id*2048 + half*1024 + m*2
    R4_V_LSHLREV_B32_E32 3, R_IMM(10), 112          ; half * 1024
    R4_V_LSHLREV_B32_E32 113, R_IMM(1), 1           ; m * 2
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113
    R4_V_ADD_NC_U32_E32  3, 32, 3

    ; v7 = half * 8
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
    R4_V_LSHLREV_B32_E32 125, R_IMM(4), 124         ; v125 = t_slot * 16 (sb_vaddr)
    R4_V_LSHLREV_B32_E32 124, R_IMM(8), 124
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 7        ; v124 = t_slot * 256 + half * 8 (q_vaddr)

    ; Load K_sb (both groups: v126=g0, v127=g1)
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

    ; Load V_sb (v126=g0, v127=g1)
    R4_V_MOV_B32_E32     126, R_IMM(0)
    R4_V_MOV_B32_E32     127, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B64   126, 125, 42, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0

    ; Pass A: V dims 0..63 (group 0) -> private 2 KiB LDS -> O[0..3]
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

    ; Pass B: V dims 64..127 (group 1) -> private 2 KiB LDS -> O[4..7]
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
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC1    .fb_loop

    ; =========================================================================
    ; Parallel 4-wave epilogue (barrier-free; each wave uses wave_id * 2048 B LDS)
    ; Processes 4 chunks of 32 dims (= 2 d_blks = 16 Q heads * 32 F32 = 2,048 B)
    ; =========================================================================
.epilogue:
    R4_V_RCP_F32_E32     116, R_VSRC(6)             ; 1/l_run (bank 0)
    R4_V_MOV_B32_E32     117, R_VSRC(116)           ; 1/l_run (bank 1)

    R4_S_LSHL_B32        28, 17, R_IMM(11)          ; s28 = wave_id * 2048 (private LDS base)
    R4_V_AND_B32_E32     112, R_IMM(31), 0          ; lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 112           ; v2 = lane * 4 (for Gate & LDS read)
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112         ; half (0 or 1)

    ; v118 = wave_id*2048 + col*128 + half*32 (stores 2 d_blks = 32 F32 per Q head)
    R4_V_LSHLREV_B32_E32 118, R_IMM(7), 1           ; col * 128
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 113         ; half * 32
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_ADD_NC_U32_E32  118, 28, 118

    ; Normalize all 64 O regs in-place ONCE via VOPD
%assign _r 8
%rep 32
    R4_V_DUAL_MUL_F32    _r, R_VSRC(116), _r, (_r + 1), R_VSRC(117), (_r + 1)
%assign _r (_r + 2)
%endrep

    R4_S_MOV_B32_LIT     29, 128
    R4_S_MOV_B32_LIT     30, 512

%macro EPILOGUE_CHUNK 1                     ; ch = 0..3 (dims ch*32 .. ch*32+31)
    %assign _ob0 (8 + (%1) * 16)
    %assign _ob1 (_ob0 + 8)
    ; Store O[ch*2] & O[ch*2+1] (2048 B) into private wave LDS slice
    R4_DS_STORE_B128     118, (_ob0 + 0), 0
    R4_DS_STORE_B128     118, (_ob0 + 4), 16
    R4_DS_STORE_B128     118, (_ob1 + 0), 64
    R4_DS_STORE_B128     118, (_ob1 + 4), 80
    R4_S_WAIT_DSCNT      0

    ; Loop h_local = 0..15: read O[h, ch*32 + lane], Gate[h, ch*32 + lane], quant Q8_1
    R4_V_ADD_NC_U32_E32  7, 28, 2                   ; v7 = wave_id*2048 + lane*4
    R4_S_MOV_B32         24, 22                     ; Gate_ptr copy
    R4_S_MOV_B32         25, 23
    R4_S_LSHL_B32        19, 18, R_IMM(4)           ; h = kvh * 16
    R4_S_MOV_B32         26, R_IMM(0)               ; h_local = 0..15
%%ch_lp:
    R4_DS_LOAD_B32       114, 7, 0                  ; O
    R4_GLOBAL_LOAD_B32   115, 2, 24, ((%1) * 128)   ; Gate
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0

    R4_V_MUL_F32_LIT     115, 0xBFB8AA3B, 115
    R4_V_EXP_F32_E32     115, R_VSRC(115)
    R4_V_ADD_F32_E32     115, R_F1, 115
    R4_V_RCP_F32_E32     115, R_VSRC(115)
    R4_V_MUL_F32_E32     114, R_VSRC(114), 115

    ; gid = h * 128 + ch * 32 + lane -> v6
    R4_S_LSHL_B32        27, 19, R_IMM(7)
%if (%1) > 0
    R4_S_MOV_B32_LIT     31, ((%1) * 32)
    R4_S_ADD_CO_U32      27, 27, 31
%endif
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_ADD_NC_U32_E32  6, 27, 6

    ; WAVE32_QUANT_Q8_1 uses v[80..91] (Q is dead) & s[32..37]
    WAVE32_QUANT_Q8_1    114, 6, 4, 80, 32

    R4_V_ADD_NC_U32_E32  7, 29, 7                   ; LDS += 128
    R4_S_ADD_CO_U32      24, 24, 30                 ; Gate += 512
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, R_IMM(16)
    R4_S_CBRANCH_SCC1    %%ch_lp
%endmacro

    EPILOGUE_CHUNK       0
    EPILOGUE_CHUNK       1
    EPILOGUE_CHUNK       2
    EPILOGUE_CHUNK       3

    R4_S_ENDPGM
