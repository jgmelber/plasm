; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_gqa_wmma_pf_i8.asm
; Pure-NASM RDNA4 (gfx1201) 8-Wave Cooperative INT8-WMMA Flash-GQA Prefill SDPA
; Reading Sushi 8.5-bit affine KV8 cache directly (no on-the-fly K/V quant)
; (32 Q / 2 KV = 16 Q heads per KV head, HD=128, bits=8, group_size=64)
; + SWA-2048 Ring / Global Full Causal + Sigmoid Output Gate + inline Q8_1
;
; Opt-in --wmma-i8 / PLASM_WMMA_I8=1 path:
;   - Reads 272 B/pos KV8 directly (1.88x smaller KV VRAM & bandwidth vs FP16):
;       * K_u8[16, 128] loaded directly via coalesced global_load_b64 -> LDS_K_U8
;       * V_u8[16, 128] loaded directly via coalesced global_load_b64 -> zero-bank-conflict
;         4x ds_load_u16 + 4x v_perm_b32 + 2x ds_store_b32 transpose to V_T_u8[128, 16]
;       * Q quantized ONCE per 64-dim group -> Q_i8 + (q_scale_g, q_sum_g)
;       * S = sum_{g=0,1} (scale_k[t,g]*q_scale_g * (K_u8 @ Q_i8^T) + bias_k[t,g]*q_sum_g)
;         via 8x v_wmma_i32_16x16x16_iu8 neg_lo:[0,1,0] (u8 x i8)
;       * O_g += p_scale_g * (V_T_u8 @ P_u8_g) + sum_t P[t]*bias_v[t,g]
;         via 8x v_wmma_i32_16x16x16_iu8 neg_lo:[0,0,0] (u8 x u8)
;   - Because scale_v[t,g] and bias_v[t,g] are strictly per-position t, cooperative
;     BQ=8 tiling is 100% causally exact & batch-invariant on ALL tiles (including
;     diagonal and SWA boundary tiles)
;   - 64-bit safe slot addressing (supports up to 1M+ context per slot).
;
; Kernarg (56B, identical ABI to k_gqa_wmma_pf.asm):
;   +0x00: u64 out_q8       (Q8_1[B, 128], stride 5120 B)
;   +0x08: u64 qkvg         (float[B, 8704], Q at +0, Gate at +18432, stride 34816 B)
;   +0x10: u64 K_cache      (kv8[MAX_SLOTS, slot_bytes])
;   +0x18: u64 V_cache      (kv8[MAX_SLOTS, slot_bytes])
;   +0x20: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x28: u32 is_swa
;   +0x2C: u32 slot_bytes   (n_pos * 272)
;   +0x30: u32 B
;   +0x34: u32 pad
; Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * 256, lds_bytes = 16384
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; VOP3P WMMA: signed i8 (A) x signed i8 (B) -> i32 (neg_lo:[1,1,0])
%macro R4_V_WMMA_I32_16X16X16_U8_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P WMMA: signed i8 (A) x unsigned u8 (B) -> i32 (neg_lo:[1,0,0])
%macro R4_V_WMMA_I32_16X16X16_U8_U8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x38000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_U32_F32_E32 2
    dd (0x7E000E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B8 3
    dd (0xD8780000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_U16 3
    dd (0xD8F00000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_ADD_F32 6
    dd (0xC9080000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAAK_F32 7             ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1, lit32
    dd (0xC8420000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
    dd (%7)
%endmacro

%macro R4_V_DUAL_MAX_NUM_F32 6
    dd (0xCA940000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_SUB_F32 6
    dd (0xC94A0000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_CVT_PK_U8_F32 4             ; vdst, src0(9b), byte_idx(0..3), src2(9b)
    dd (0xD6260000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((R_IMM(%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; Cooperative LDS map (7,936 B total; K_u8+K_sb strictly disjoint from VT_u8+V_sb):
%define LDS_VT_U8       0               ; 128 * 24 = 3,072 B (0..3071)
%define LDS_V_U8        3072            ; 16 * 136 = 2,176 B (3072..5247)
%define LDS_K_U8        5248            ; 16 * 136 = 2,176 B (5248..7423)
%define LDS_K_SCALE0    7424            ; 64 B
%define LDS_K_BIAS0     7488            ; 64 B
%define LDS_K_SCALE1    7552            ; 64 B
%define LDS_K_BIAS1     7616            ; 64 B
%define LDS_V_SCALE0    7680            ; 64 B
%define LDS_V_BIAS0     7744            ; 64 B
%define LDS_V_SCALE1    7808            ; 64 B
%define LDS_V_BIAS1     7872            ; 64 B

; Quantize 4 floats (f0..f3) using v_inv_s -> packed i8x4 in dst. Clobbers vt0, vt1.
; Uses s25 = 0xFF, s36 = +127.0f, s37 = -127.0f.
%macro QUANT4_I8_PACK 8                 ; dst, f0, f1, f2, f3, v_inv_s, vt0, vt1
    R4_V_MUL_F32_E32     %7, R_VSRC(%2), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %1, R_VSRC(%7)
    R4_V_AND_B32_E32     %1, 25, %1

    R4_V_MUL_F32_E32     %7, R_VSRC(%3), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(8), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%4), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_AND_B32_E32     %8, 25, %8
    R4_V_LSHLREV_B32_E32 %8, R_IMM(16), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8

    R4_V_MUL_F32_E32     %7, R_VSRC(%5), %6
    R4_V_RNDNE_F32_E32   %7, R_VSRC(%7)
    R4_V_MIN_NUM_F32_E32 %7, 36, %7
    R4_V_MAX_NUM_F32_E32 %7, 37, %7
    R4_V_CVT_I32_F32_E32 %8, R_VSRC(%7)
    R4_V_LSHLREV_B32_E32 %8, R_IMM(24), %8
    R4_V_OR_B32_E32      %1, R_VSRC(%1), %8
%endmacro

; Online softmax in log2 domain + rescale O[0..63] *= alpha. Leaves P[0..7] in v[72:79]. (see k_gqa_splitkv_s1_i8.s)
; Preserves v[110:113] (in-flight V_u8 & V_sb in coop path). Clobbers v[114:125].
%macro ONLINE_SOFTMAX_RESCALE 1         ; skip_rescale_label
    R4_V_DUAL_MAX_NUM_F32 114, R_VSRC(72), 73, 115, R_VSRC(74), 75
    R4_V_DUAL_MAX_NUM_F32 116, R_VSRC(76), 77, 117, R_VSRC(78), 79
    R4_V_DUAL_MAX_NUM_F32 114, R_VSRC(114), 115, 117, R_VSRC(116), 117
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 117
    R4_DS_BPERMUTE_B32   115, 4, 114
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(114), 115      ; v114 = m_tile (log2)

    R4_V_CMP_LT_F32_E32  R_VSRC(5), 114             ; vcc = (m_old < m_tile)
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_MAX_NUM_F32_E32 118, R_VSRC(5), 114        ; v118 = m_new (even)
    R4_V_SUB_F32_E32     116, R_VSRC(5), 118        ; m_run - m_new
    R4_V_EXP_F32_E32     116, R_VSRC(116)           ; v116 = alpha
    R4_V_MOV_B32_E32     5, R_VSRC(118)             ; m_run = m_new
    R4_V_MOV_B32_E32     119, R_VSRC(118)           ; v119 = m_new (odd)

%assign _r 0
%rep 4
    R4_V_DUAL_SUB_F32    (72 + 2*_r), R_VSRC(72 + 2*_r), 118, (73 + 2*_r), R_VSRC(73 + 2*_r), 119
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 8
    R4_V_EXP_F32_E32     (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep

    R4_V_DUAL_ADD_F32    114, R_VSRC(72), 73, 115, R_VSRC(74), 75
    R4_V_DUAL_ADD_F32    120, R_VSRC(76), 77, 121, R_VSRC(78), 79
    R4_V_DUAL_ADD_F32    114, R_VSRC(114), 115, 121, R_VSRC(120), 121
    R4_V_ADD_F32_E32     114, R_VSRC(114), 121
    R4_DS_BPERMUTE_B32   115, 4, 114
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     114, R_VSRC(114), 115
    R4_V_FMAC_F32_E32    114, R_VSRC(6), 116
    R4_V_MOV_B32_E32     6, R_VSRC(114)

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
    R4_V_DUAL_MUL_F32    126, R_VSRC(116), 126, 127, R_VSRC(117), 127
%1:
    R4_S_MOV_B32         30, R_IMM(0)
%endmacro

; Overlapped VOPD S dequantization:
;   S_log2 = S0*q_scale_g0*scale_k0 + q_sum_g0*bias_k0 + S1*q_scale_g1*scale_k1 + q_sum_g1*bias_k1
; Preserves v[110:113] (in-flight V_u8 & V_sb in coop) and v[126:127] (bias_run).
%macro DEQUANT_S_KV8 4                  ; off_s0, off_b0, off_s1, off_b1
    R4_DS_LOAD_B128      116, 100, ((%1) + 0)
    R4_DS_LOAD_B128      120, 100, ((%1) + 16)
    R4_V_MOV_B32_E32     114, R_VSRC(96)
    R4_V_MOV_B32_E32     115, R_VSRC(96)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(116 + 2*_r), (72 + 2*_r), (73 + 2*_r), R_VSRC(117 + 2*_r), (73 + 2*_r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(114), (72 + 2*_r), (73 + 2*_r), R_VSRC(115), (73 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_DS_LOAD_B128      116, 100, ((%2) + 0)
    R4_DS_LOAD_B128      120, 100, ((%2) + 16)
    R4_V_MOV_B32_E32     114, R_VSRC(98)
    R4_V_MOV_B32_E32     115, R_VSRC(98)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (102 + _r), R_VSRC(102 + _r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (102 + 2*_r), R_VSRC(114), (102 + 2*_r), (103 + 2*_r), R_VSRC(115), (103 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     114, R_VSRC(97)
    R4_V_MOV_B32_E32     115, R_VSRC(97)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(114), (116 + 2*_r), (73 + 2*_r), R_VSRC(115), (117 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_DS_LOAD_B128      116, 100, ((%3) + 0)
    R4_DS_LOAD_B128      120, 100, ((%3) + 16)
    R4_V_MOV_B32_E32     114, R_VSRC(99)
    R4_V_MOV_B32_E32     115, R_VSRC(99)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(102 + 2*_r), (116 + 2*_r), (73 + 2*_r), R_VSRC(103 + 2*_r), (117 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_DS_LOAD_B128      116, 100, ((%4) + 0)
    R4_DS_LOAD_B128      120, 100, ((%4) + 16)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(114), (116 + 2*_r), (73 + 2*_r), R_VSRC(115), (117 + 2*_r)
%assign _r (_r + 1)
%endrep
%endmacro

; Fused 2-group P preparation: (see k_gqa_wmma_pf_i8_kv8.s)
;   - Updates v126 += sum_t P[t]*bias_v[t,0], v127 += sum_t P[t]*bias_v[t,1]
;   - Produces P_u8_g0 in v[102:103], P_u8_g1 in v[104:105] via v_dual_fmaak + v_cvt_pk_u8
;   - Produces p_scale_g0 in v106/v107 (even/odd), p_scale_g1 in v108/v109 (even/odd)
; Consumes P[0..7] in v[72:79]. Clobbers v[72:79] and v[110:125]. Preserves v2, v3, v100, v101
%macro PREP_P_BOTH_GROUPS 4             ; off_s0, off_b0, off_s1, off_b1
    ; Load bias_v0 (v[110:117]) + bias_v1 (v[118:125]) in ONE burst
    R4_DS_LOAD_B128      110, 100, ((%2) + 0)
    R4_DS_LOAD_B128      114, 100, ((%2) + 16)
    R4_DS_LOAD_B128      118, 100, ((%4) + 0)
    R4_DS_LOAD_B128      122, 100, ((%4) + 16)
    R4_S_WAIT_DSCNT      0

    ; bias_acc_g0 -> v102, bias_acc_g1 -> v104 (VOPD)
    R4_V_DUAL_MUL_F32    102, R_VSRC(72), 110, 103, R_VSRC(73), 111
    R4_V_DUAL_FMAC_F32   102, R_VSRC(74), 112, 103, R_VSRC(75), 113
    R4_V_DUAL_FMAC_F32   102, R_VSRC(76), 114, 103, R_VSRC(77), 115
    R4_V_DUAL_FMAC_F32   102, R_VSRC(78), 116, 103, R_VSRC(79), 117
    R4_V_ADD_F32_E32     102, R_VSRC(102), 103

    R4_V_DUAL_MUL_F32    104, R_VSRC(72), 118, 105, R_VSRC(73), 119
    R4_V_DUAL_FMAC_F32   104, R_VSRC(74), 120, 105, R_VSRC(75), 121
    R4_V_DUAL_FMAC_F32   104, R_VSRC(76), 122, 105, R_VSRC(77), 123
    R4_V_DUAL_FMAC_F32   104, R_VSRC(78), 124, 105, R_VSRC(79), 125
    R4_V_ADD_F32_E32     104, R_VSRC(104), 105

    ; Issue BOTH bias bpermutes + overlap with scale_v0 & scale_v1 LDS loads
    R4_DS_BPERMUTE_B32   103, 4, 102
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_DS_LOAD_B128      110, 100, ((%1) + 0)
    R4_DS_LOAD_B128      114, 100, ((%1) + 16)
    R4_DS_LOAD_B128      118, 100, ((%3) + 0)
    R4_DS_LOAD_B128      122, 100, ((%3) + 16)
    R4_S_WAIT_DSCNT      4                          ; bias bpermutes ready
    R4_V_DUAL_ADD_F32    102, R_VSRC(102), 103, 105, R_VSRC(104), 105
    R4_V_DUAL_ADD_F32    126, R_VSRC(126), 102, 127, R_VSRC(127), 105

    R4_S_WAIT_DSCNT      0                          ; scale_v0 & scale_v1 ready

    ; P_eff0 -> v[110:117], P_eff1 -> v[118:125] (VOPD)
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (110 + 2*_r), R_VSRC(72 + 2*_r), (110 + 2*_r), (111 + 2*_r), R_VSRC(73 + 2*_r), (111 + 2*_r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (118 + 2*_r), R_VSRC(72 + 2*_r), (118 + 2*_r), (119 + 2*_r), R_VSRC(73 + 2*_r), (119 + 2*_r)
%assign _r (_r + 1)
%endrep

    ; p_max_g0 -> v106, p_max_g1 -> v108 (VOPD, v[72:79] is now FREE)
    R4_V_DUAL_MAX_NUM_F32 72, R_VSRC(110), 111, 73, R_VSRC(112), 113
    R4_V_DUAL_MAX_NUM_F32 74, R_VSRC(114), 115, 75, R_VSRC(116), 117
    R4_V_DUAL_MAX_NUM_F32 76, R_VSRC(118), 119, 77, R_VSRC(120), 121
    R4_V_DUAL_MAX_NUM_F32 78, R_VSRC(122), 123, 79, R_VSRC(124), 125
    R4_V_DUAL_MAX_NUM_F32 72, R_VSRC(72),  73,  75, R_VSRC(74),  75
    R4_V_DUAL_MAX_NUM_F32 77, R_VSRC(76),  77,  78, R_VSRC(78),  79
    R4_V_MAX_NUM_F32_E32  106, R_VSRC(72), 75
    R4_V_MAX_NUM_F32_E32  108, R_VSRC(77), 78

    ; BOTH p_max bpermutes in ONE wait
    R4_DS_BPERMUTE_B32   107, 4, 106
    R4_DS_BPERMUTE_B32   109, 4, 108
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(106), 107      ; p_max_g0
    R4_V_MAX_NUM_F32_E32 108, R_VSRC(108), 109      ; p_max_g1

    ; Group 0: inv_p0 -> v72/v73, p_scale_g0 -> v106/v107, pack P_u8_g0 -> v[102:103]
    R4_V_RCP_F32_E32     72, R_VSRC(106)
    R4_V_MUL_F32_E32     72, 33, 72
    R4_V_CMP_LT_F32_E32  R_IMM(0), 106
    R4_V_CNDMASK_B32_E32 72, R_IMM(0), 72
    R4_V_MOV_B32_E32     73, R_VSRC(72)
    R4_V_MUL_F32_LIT     106, 0x3B808081, 106
    R4_V_MOV_B32_E32     107, R_VSRC(106)

    R4_V_DUAL_FMAAK_F32  110, R_VSRC(72), 110, 111, R_VSRC(73), 111, 0x3F000000
    R4_V_DUAL_FMAAK_F32  112, R_VSRC(72), 112, 113, R_VSRC(73), 113, 0x3F000000
    R4_V_DUAL_FMAAK_F32  114, R_VSRC(72), 114, 115, R_VSRC(73), 115, 0x3F000000
    R4_V_DUAL_FMAAK_F32  116, R_VSRC(72), 116, 117, R_VSRC(73), 117, 0x3F000000
    R4_V_CVT_PK_U8_F32   102, R_VSRC(110), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(111), 1, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(112), 2, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(113), 3, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(114), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(115), 1, R_VSRC(103)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(116), 2, R_VSRC(103)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(117), 3, R_VSRC(103)

    ; Group 1: inv_p1 -> v72/v73, p_scale_g1 -> v108/v109, pack P_u8_g1 -> v[104:105]
    R4_V_RCP_F32_E32     72, R_VSRC(108)
    R4_V_MUL_F32_E32     72, 33, 72
    R4_V_CMP_LT_F32_E32  R_IMM(0), 108
    R4_V_CNDMASK_B32_E32 72, R_IMM(0), 72
    R4_V_MOV_B32_E32     73, R_VSRC(72)
    R4_V_MUL_F32_LIT     108, 0x3B808081, 108
    R4_V_MOV_B32_E32     109, R_VSRC(108)

    R4_V_DUAL_FMAAK_F32  118, R_VSRC(72), 118, 119, R_VSRC(73), 119, 0x3F000000
    R4_V_DUAL_FMAAK_F32  120, R_VSRC(72), 120, 121, R_VSRC(73), 121, 0x3F000000
    R4_V_DUAL_FMAAK_F32  122, R_VSRC(72), 122, 123, R_VSRC(73), 123, 0x3F000000
    R4_V_DUAL_FMAAK_F32  124, R_VSRC(72), 124, 125, R_VSRC(73), 125, 0x3F000000
    R4_V_CVT_PK_U8_F32   104, R_VSRC(118), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   104, R_VSRC(119), 1, R_VSRC(104)
    R4_V_CVT_PK_U8_F32   104, R_VSRC(120), 2, R_VSRC(104)
    R4_V_CVT_PK_U8_F32   104, R_VSRC(121), 3, R_VSRC(104)
    R4_V_CVT_PK_U8_F32   105, R_VSRC(122), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   105, R_VSRC(123), 1, R_VSRC(105)
    R4_V_CVT_PK_U8_F32   105, R_VSRC(124), 2, R_VSRC(105)
    R4_V_CVT_PK_U8_F32   105, R_VSRC(125), 3, R_VSRC(105)
%endmacro

; Ping-pong 4x V_T_u8 @ P_u8_g (pure unsigned u8 x u8 WMMA + VOPD fmac, bias folded outside loop)
; Uses v[72:79] & v[114:121] ping-pong accumulators + v[110:113] LDS loads.
; Preserves v124, v125, v126, v127
%macro WMMA_PV_U8_QUAD 6                ; o_db0, lds_db0, v_pu8, v_ps_e, v_ps_o, db_stride
    R4_DS_LOAD_B64       110, 3, (((%2) + 0) * (%6))
    R4_DS_LOAD_B64       112, 3, (((%2) + 1) * (%6))
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_U8 72,  R_VSRC(110), R_VSRC(%3), R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_U8_U8 114, R_VSRC(112), R_VSRC(%3), R_IMM(0)
    R4_DS_LOAD_B64       110, 3, (((%2) + 2) * (%6))
    R4_DS_LOAD_B64       112, 3, (((%2) + 3) * (%6))

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + ((%1) + 0)*8 + 2*_k), R_VSRC(%4), (72 + 2*_k), (8 + ((%1) + 0)*8 + 2*_k + 1), R_VSRC(%5), (73 + 2*_k)
%assign _k (_k + 1)
%endrep

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_U8 72,  R_VSRC(110), R_VSRC(%3), R_IMM(0)

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (114 + _k), R_VSRC(114 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + ((%1) + 1)*8 + 2*_k), R_VSRC(%4), (114 + 2*_k), (8 + ((%1) + 1)*8 + 2*_k + 1), R_VSRC(%5), (115 + 2*_k)
%assign _k (_k + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_U8_U8 114, R_VSRC(112), R_VSRC(%3), R_IMM(0)

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + ((%1) + 2)*8 + 2*_k), R_VSRC(%4), (72 + 2*_k), (8 + ((%1) + 2)*8 + 2*_k + 1), R_VSRC(%5), (73 + 2*_k)
%assign _k (_k + 1)
%endrep

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (114 + _k), R_VSRC(114 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + ((%1) + 3)*8 + 2*_k), R_VSRC(%4), (114 + 2*_k), (8 + ((%1) + 3)*8 + 2*_k + 1), R_VSRC(%5), (115 + 2*_k)
%assign _k (_k + 1)
%endrep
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

    ; Cooperative eligibility: (r0 + 7 < B) && same slot_id && monotone && pos7-pos0 <= 15
    R4_S_MOV_B32         40, R_IMM(0)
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

    R4_S_MOV_B32         41, 40                     ; s41 = pos_min_wg = p0
    R4_S_MOV_B32         28, 54                     ; s28 = pos_max_wg = p7
    R4_S_MOV_B32         40, R_IMM(1)               ; is_coop = 1
    R4_S_BRANCH          .coop_chk_done
.not_coop:
    R4_S_MOV_B32         40, R_IMM(0)
.coop_chk_done:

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

    ; 64-bit slot offset: (s19, s32) = u64(slot_id) * u64(slot_bytes)
    R4_S_MUL_I32         19, 21, 15
    R4_S_MUL_HI_U32      32, 21, 15
    R4_S_ADD_CO_U32      8, 8, 19                   ; K_slot_base
    R4_S_ADD_CO_CI_U32   9, 9, 32
    R4_S_ADD_CO_U32      10, 10, 19                 ; V_slot_base
    R4_S_ADD_CO_CI_U32   11, 11, 32

    ; sb_base = ((slot_bytes >> 4) * 0xF0F0F0F1 >> 36) << 8 (exact for any n_pos)
    R4_S_LSHR_B32        19, 15, R_IMM(4)
    R4_COLL_S_MUL_HI_U32_LIT 19, 19, 0xF0F0F0F1
    R4_S_LSHR_B32        19, 19, R_IMM(4)
    R4_S_LSHL_B32        19, 19, R_IMM(8)

    ; K_sb_base in s[12:13], V_sb_base in s[42:43] = slot_base + sb_base + kvh * 8
    R4_S_LSHL_B32        32, 18, R_IMM(3)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      12, 8, 19
    R4_S_ADD_CO_CI_U32   13, 9, R_IMM(0)
    R4_S_ADD_CO_U32      42, 10, 19
    R4_S_ADD_CO_CI_U32   43, 11, R_IMM(0)

    ; K_q_base in s[8:9], V_q_base in s[10:11] += kvh * 128
    R4_S_LSHL_B32        32, 18, R_IMM(7)
    R4_S_ADD_CO_U32      8, 8, 32
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Per-lane constants
    R4_V_AND_B32_E32     112, R_IMM(31), 0          ; lane (0..31)
    R4_V_AND_B32_E32     1, R_IMM(15), 112          ; v1 = m = col (0..15)
    R4_V_LSHRREV_B32_E32 74, R_IMM(4), 112          ; v74 = half (0 or 1)
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 16) * 4

    ; Scalar quant & transpose constants (live across loop)
    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_MOV_B32_LIT     33, 0x437F0000             ; 255.0f
    R4_S_MOV_B32_LIT     34, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     35, 0xFFFF                 ; lo16 mask
    R4_S_MOV_B32_LIT     36, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     37, 0xC2FE0000             ; -127.0f
    R4_S_MOV_B32_LIT     44, 0x05010400
    R4_S_MOV_B32_LIT     45, 0x05040100
    R4_S_MOV_B32_LIT     46, 0x07060302
    R4_S_MOV_B32_LIT     47, 0x80808080             ; u8 -> zero-centered i8 (q - 128)
    R4_S_MOV_B32_LIT     48, 0x43000000             ; 128.0f (bias' = bias + 128*scale)

    ; -------------------------------------------------------------------------
    ; Quantize Q [16 Q heads, 128 F32] ONCE per 64-dim group g in {0, 1}:
    ;   Group 0 (d=0..63)  -> Q_i8 in v[80:87], v96 = q_scale_g0, v97 = q_sum_g0
    ;   Group 1 (d=64..127)-> Q_i8 in v[88:95], v98 = q_scale_g1, v99 = q_sum_g1
    ; (Both q_scale_g and q_sum_g pre-multiplied by log2(e)/sqrt(128) = 0x3E0295B5)
    ; -------------------------------------------------------------------------
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1            ; col * 512
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 74           ; half * 32
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75         ; Q addr for (col, half)

%macro QUANT_Q_GROUP64 4                ; db_off (0 or 4), v_qdst_base, v_qscale_out, v_qsum_out
    R4_V_MOV_B32_E32     104, R_IMM(0)              ; amax_q
    R4_V_MOV_B32_E32     105, R_IMM(0)              ; sum_q
%assign _ldb 0
%rep 4
    R4_GLOBAL_LOAD_B128  108, 72, 6, (((%1) + _ldb) * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (((%1) + _ldb) * 64 + 16)
    R4_S_WAIT_LOADCNT    0
%assign _j 0
%rep 8
    R4_V_ADD_F32_E32     105, R_VSRC(105), (108 + _j)
    R4_V_AND_B32_E32     106, 34, (108 + _j)
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 106
%assign _j (_j + 1)
%endrep
%assign _ldb (_ldb + 1)
%endrep
    R4_DS_BPERMUTE_B32   106, 4, 104
    R4_DS_BPERMUTE_B32   107, 4, 105
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 106      ; amax_q_g
    R4_V_ADD_F32_E32     105, R_VSRC(105), 107      ; sum_q_g

    R4_V_MUL_F32_LIT     %3, 0x3A839B24, 104        ; (amax_q_g/127) * log2(e)/sqrt(128)
    R4_V_MUL_F32_LIT     %4, 0x3E0295B5, 105        ; sum_q_g * log2(e)/sqrt(128)

    R4_V_RCP_F32_E32     106, R_VSRC(104)
    R4_V_MUL_F32_E32     106, 36, 106
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 106, R_IMM(0), 106         ; inv_sq_g

%assign _ldb 0
%rep 4
    R4_GLOBAL_LOAD_B128  108, 72, 6, (((%1) + _ldb) * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (((%1) + _ldb) * 64 + 16)
    R4_S_WAIT_LOADCNT    0
    QUANT4_I8_PACK       ((%2) + _ldb * 2 + 0), 108, 109, 110, 111, 106, 104, 105
    QUANT4_I8_PACK       ((%2) + _ldb * 2 + 1), 112, 113, 114, 115, 106, 104, 105
%assign _ldb (_ldb + 1)
%endrep
%endmacro

    QUANT_Q_GROUP64      0, 80, 96, 97
    QUANT_Q_GROUP64      4, 88, 98, 99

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

    ; Initialize O[0..63] = 0, bias_run_g0/g1 (v126/v127) = 0, m_run (v5) = -2^99, l_run (v6) = 0
%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     126, R_IMM(0)
    R4_V_MOV_B32_E32     127, R_IMM(0)
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)               ; first_tile = 1

    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fallback_path

    ; =========================================================================
    ; FAST 8-WAVE COOPERATIVE KV8 INT8-WMMA PATH (ALL tiles, 100% causally exact)
    ; =========================================================================
    R4_S_MOV_B32         24, R_IMM(0)               ; t_blk = 0
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_ts_ok
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      41, 19
    R4_S_CBRANCH_SCC0    .coop_ts_ok
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      24, 41, 19
    R4_S_LSHR_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)           ; align_down_16(pos_min_wg - 2047)
.coop_ts_ok:

    ; Precompute cooperative LDS addresses:
    ;   v2   = LDS_K_U8 + m * 136 + half * 8
    ;   v3   = LDS_VT_U8 + m * 24 + half * 8
    ;   v7   = LDS_K_U8 + pos_t * 136 + col_t * 8
    ;   v100 = half * 32   (broadcast SB read base; add LDS_*_SCALE0..BIAS1 in offset)
    ;   v101 = LDS_V_U8 + pos_t * 136 + col_t * 8
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half (0 or 1)
    R4_V_LSHLREV_B32_E32 100, R_IMM(5), 112         ; v100 = half * 32

    R4_S_MOV_B32_LIT     19, 136
    R4_V_MUL_LO_U32      2, 19, R_VSRC(1)
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112         ; half * 8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 113
    R4_V_MOV_B32_LIT     114, LDS_K_U8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 114          ; v2

    R4_V_MUL_LO_U32      3, R_IMM(24), R_VSRC(1)
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113          ; v3 (LDS_VT_U8 = 0)

    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 0           ; pos_t = tid >> 4 (0..15)
    R4_V_AND_B32_E32     114, R_IMM(15), 0          ; col_t = tid & 15 (0..15)
    R4_V_MUL_LO_U32      7, 19, R_VSRC(113)         ; pos_t * 136
    R4_V_LSHLREV_B32_E32 115, R_IMM(3), 114         ; col_t * 8
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115
    R4_V_MOV_B32_LIT     115, LDS_V_U8
    R4_V_ADD_NC_U32_E32  101, R_VSRC(7), 115        ; v101
    R4_V_MOV_B32_LIT     115, LDS_K_U8
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115          ; v7

.coop_loop:
    ; 1. Coalesced K_u8 (b64 -> v[114:115]) + overlapped V_u8 (b64 -> v[110:111])
    ;    Plus wave 0 lanes 0..15 load K_sb (b64 -> v[116:117]) & V_sb (b64 -> v[112:113])
    R4_V_LSHRREV_B32_E32 118, R_IMM(4), 0           ; pos_t
    R4_V_ADD_NC_U32_E32  118, 24, 118               ; t_abs = t_blk + pos_t
    R4_V_CMP_GE_U32_E32  28, 118                    ; t_abs <= pos_max_wg?
    R4_S_MOV_B32         31, S_VCC_LO

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_nowrap
    R4_V_AND_B32_E32     118, 27, 118               ; t_slot = t_abs & 4095
.coop_nowrap:
    R4_V_LSHLREV_B32_E32 119, R_IMM(8), 118         ; t_slot * 256
    R4_V_AND_B32_E32     120, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 120, R_IMM(3), 120         ; col_t * 8
    R4_V_ADD_NC_U32_E32  119, R_VSRC(119), 120      ; q_vaddr

    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      28, 19
    R4_S_CBRANCH_SCC0    .coop_load_part

    ; Full tile: issue K_u8 (all waves) + K_sb (wave 0) BEFORE V_u8 + V_sb
    ; so wave 0 wait_loadcnt(2) keeps BOTH V_u8 and V_sb in flight behind S WMMA
    R4_GLOBAL_LOAD_B64   114, 119, 8,  0            ; K_u8 (8 B)
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .coop_full_v_other
    R4_V_ADD_NC_U32_E32  118, 24, 0                 ; t_abs = t_blk + lane (wave 0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_fsb_nowrap
    R4_V_AND_B32_E32     118, 27, 118
.coop_fsb_nowrap:
    R4_V_LSHLREV_B32_E32 118, R_IMM(4), 118         ; t_slot * 16
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_LOAD_B64   116, 118, 12, 0            ; K_sb (8 B, issued BEFORE V)
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_GLOBAL_LOAD_B64   110, 119, 10, 0            ; V_u8 (8 B, overlapped)
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_LOAD_B64   112, 118, 42, 0            ; V_sb (8 B, overlapped)
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_WAIT_LOADCNT    2                          ; K_u8 & K_sb ready; V_u8 & V_sb in flight
    R4_S_BRANCH          .coop_w0_store_k
.coop_full_v_other:
    R4_GLOBAL_LOAD_B64   110, 119, 10, 0            ; V_u8 (8 B, overlapped)
    R4_S_BRANCH          .coop_wait_k_other

.coop_load_part:
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_V_MOV_B32_E32     110, R_IMM(0)
    R4_V_MOV_B32_E32     111, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 32, 31
    R4_GLOBAL_LOAD_B64   114, 119, 8,  0
    R4_GLOBAL_LOAD_B64   110, 119, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .coop_wait_k_other

    R4_V_MOV_B32_E32     116, R_IMM(0)
    R4_V_MOV_B32_E32     117, R_IMM(0)
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_ADD_NC_U32_E32  118, 24, 0
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  28, 118
    R4_S_AND_B32         31, S_VCC_LO, 31
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_sb_nowrap
    R4_V_AND_B32_E32     118, 27, 118
.coop_sb_nowrap:
    R4_V_LSHLREV_B32_E32 118, R_IMM(4), 118
    R4_S_AND_SAVEEXEC_B32 32, 31
    R4_GLOBAL_LOAD_B64   116, 118, 12, 0
    R4_GLOBAL_LOAD_B64   112, 118, 42, 0
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_WAIT_LOADCNT    1
.coop_w0_store_k:
    R4_V_XOR_B32_E32     114, 47, 114               ; K_i8 = K_u8 ^ 0x80 (zero-centered)
    R4_V_XOR_B32_E32     115, 47, 115
    R4_DS_STORE_B64      7, 114, 0                  ; K_i8 -> LDS_K_U8

    ; Unpack & store K_sb (lanes 0..15) -> LDS_K_SCALE0/BIAS0'/SCALE1/BIAS1' (bias' = bias + 128*scale)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_V_LSHLREV_B32_E32 118, R_IMM(2), 0           ; lane * 4
    R4_V_AND_B32_E32     119, 35, 116
    R4_V_LSHRREV_B32_E32 120, R_IMM(16), 116
    R4_V_CVT_F32_F16_E32 119, R_VSRC(119)
    R4_V_CVT_F32_F16_E32 120, R_VSRC(120)
    R4_V_FMAC_F32_E32    120, 48, 119
    R4_DS_STORE_B32      118, 119, LDS_K_SCALE0
    R4_DS_STORE_B32      118, 120, LDS_K_BIAS0
    R4_V_AND_B32_E32     119, 35, 117
    R4_V_LSHRREV_B32_E32 120, R_IMM(16), 117
    R4_V_CVT_F32_F16_E32 119, R_VSRC(119)
    R4_V_CVT_F32_F16_E32 120, R_VSRC(120)
    R4_V_FMAC_F32_E32    120, 48, 119
    R4_DS_STORE_B32      118, 119, LDS_K_SCALE1
    R4_DS_STORE_B32      118, 120, LDS_K_BIAS1
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_BRANCH          .coop_k_bar

.coop_wait_k_other:
    R4_S_WAIT_LOADCNT    1                          ; K_u8 ready, V_u8 stays in flight
    R4_V_XOR_B32_E32     114, 47, 114               ; K_i8 = K_u8 ^ 0x80
    R4_V_XOR_B32_E32     115, 47, 115
    R4_DS_STORE_B64      7, 114, 0                  ; K_i8 -> LDS_K_U8

.coop_k_bar:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 2. Skip S & softmax if wave has 0 valid positions in [t_blk..t_blk+15]
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .coop_v_store
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      19, 26
    R4_S_CBRANCH_SCC0    .coop_v_store

    ; 3. Group 0: S0_i32 = K_u8[0..63] @ Q_i8[0..63]^T -> v[72:79] (4x U8_I8 WMMA)
    R4_DS_LOAD_B64       114, 2, 0
    R4_DS_LOAD_B64       116, 2, 16
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 72, R_VSRC(114), R_VSRC(80), R_IMM(0)
    R4_DS_LOAD_B64       114, 2, 32
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 72, R_VSRC(116), R_VSRC(82), R_VSRC(72)
    R4_DS_LOAD_B64       116, 2, 48
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 72, R_VSRC(114), R_VSRC(84), R_VSRC(72)
    ; Overlap Group 1 loads with last Group 0 WMMA
    R4_DS_LOAD_B64       114, 2, 64
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 72, R_VSRC(116), R_VSRC(86), R_VSRC(72)

    ; Group 1: S1_i32 = K_i8[64..127] @ Q_i8[64..127]^T -> v[102:109]
    ; Overlapped with K_SCALE0 load (v[118:125]) + S0 cvt + S0 *= K_SCALE0
    R4_DS_LOAD_B64       116, 2, 80
    R4_DS_LOAD_B128      118, 100, (LDS_K_SCALE0 + 0)
    R4_DS_LOAD_B128      122, 100, (LDS_K_SCALE0 + 16)
    R4_S_WAIT_DSCNT      3
    R4_V_WMMA_I32_16X16X16_U8_I8 102, R_VSRC(114), R_VSRC(88), R_IMM(0)
%assign _r 0
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep
    R4_DS_LOAD_B64       114, 2, 96
    R4_S_WAIT_DSCNT      3
    R4_V_WMMA_I32_16X16X16_U8_I8 102, R_VSRC(116), R_VSRC(90), R_VSRC(102)
%assign _r 4
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep
    R4_DS_LOAD_B64       116, 2, 112
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_I8 102, R_VSRC(114), R_VSRC(92), R_VSRC(102)
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(118 + 2*_r), (72 + 2*_r), (73 + 2*_r), R_VSRC(119 + 2*_r), (73 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_DS_LOAD_B128      118, 100, (LDS_K_BIAS0 + 0)
    R4_DS_LOAD_B128      122, 100, (LDS_K_BIAS0 + 16)
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_U8_I8 102, R_VSRC(116), R_VSRC(94), R_VSRC(102)

    ; Finish S dequant (S0 *= q_scale0, += q_sum0*K_BIAS0, += S1*q_scale1*K_SCALE1 + q_sum1*K_BIAS1)
    R4_V_MOV_B32_E32     114, R_VSRC(96)
    R4_V_MOV_B32_E32     115, R_VSRC(96)
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(114), (72 + 2*_r), (73 + 2*_r), R_VSRC(115), (73 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     114, R_VSRC(97)
    R4_V_MOV_B32_E32     115, R_VSRC(97)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(114), (118 + 2*_r), (73 + 2*_r), R_VSRC(115), (119 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_DS_LOAD_B128      118, 100, (LDS_K_SCALE1 + 0)
    R4_DS_LOAD_B128      122, 100, (LDS_K_SCALE1 + 16)
    R4_V_MOV_B32_E32     114, R_VSRC(98)
    R4_V_MOV_B32_E32     115, R_VSRC(98)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (102 + _r), R_VSRC(102 + _r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (102 + 2*_r), R_VSRC(114), (102 + 2*_r), (103 + 2*_r), R_VSRC(115), (103 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     114, R_VSRC(99)
    R4_V_MOV_B32_E32     115, R_VSRC(99)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(102 + 2*_r), (118 + 2*_r), (73 + 2*_r), R_VSRC(103 + 2*_r), (119 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_DS_LOAD_B128      118, 100, (LDS_K_BIAS1 + 0)
    R4_DS_LOAD_B128      122, 100, (LDS_K_BIAS1 + 16)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(114), (118 + 2*_r), (73 + 2*_r), R_VSRC(115), (119 + 2*_r)
%assign _r (_r + 1)
%endrep

    ; Causal / SWA mask check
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
    ; 4. Store zero-centered V_i8 -> LDS_V_U8 and wave 0 V_sb (bias' = bias + 128*scale)
    R4_S_WAIT_LOADCNT    0
    R4_V_XOR_B32_E32     110, 47, 110
    R4_V_XOR_B32_E32     111, 47, 111
    R4_DS_STORE_B64      101, 110, 0

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .coop_v_bar
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_V_LSHLREV_B32_E32 118, R_IMM(2), 0
    R4_V_AND_B32_E32     119, 35, 112
    R4_V_LSHRREV_B32_E32 120, R_IMM(16), 112
    R4_V_CVT_F32_F16_E32 119, R_VSRC(119)
    R4_V_CVT_F32_F16_E32 120, R_VSRC(120)
    R4_V_FMAC_F32_E32    120, 48, 119
    R4_DS_STORE_B32      118, 119, LDS_V_SCALE0
    R4_DS_STORE_B32      118, 120, LDS_V_BIAS0
    R4_V_AND_B32_E32     119, 35, 113
    R4_V_LSHRREV_B32_E32 120, R_IMM(16), 113
    R4_V_CVT_F32_F16_E32 119, R_VSRC(119)
    R4_V_CVT_F32_F16_E32 120, R_VSRC(120)
    R4_V_FMAC_F32_E32    120, 48, 119
    R4_DS_STORE_B32      118, 119, LDS_V_SCALE1
    R4_DS_STORE_B32      118, 120, LDS_V_BIAS1
    R4_S_MOV_B32         S_EXEC_LO, 32

.coop_v_bar:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 5. Zero-bank-conflict V_u8[16, 128] -> V_T_u8[128, 16] transpose (10 instructions)
    ;    d_pair = tid >> 2 (0..63), t_grp = tid & 3 (0..3)
    ;    v_src = LDS_V_U8 + t_grp * 544 + d_pair * 2
    ;    v_dst = LDS_VT_U8 + d_pair * 48 + t_grp * 4
    R4_V_LSHRREV_B32_E32 110, R_IMM(2), 0           ; d_pair
    R4_V_AND_B32_E32     111, R_IMM(3), 0           ; t_grp
    R4_S_MOV_B32_LIT     19, 544
    R4_V_MUL_LO_U32      120, 19, R_VSRC(111)       ; t_grp * 544
    R4_V_LSHLREV_B32_E32 121, R_IMM(1), 110         ; d_pair * 2
    R4_V_ADD_NC_U32_E32  120, R_VSRC(120), 121
    R4_V_MOV_B32_LIT     121, LDS_V_U8
    R4_V_ADD_NC_U32_E32  120, R_VSRC(120), 121      ; v_src

    R4_V_MUL_LO_U32      121, R_IMM(48), R_VSRC(110); d_pair * 48
    R4_V_LSHLREV_B32_E32 122, R_IMM(2), 111         ; t_grp * 4
    R4_V_ADD_NC_U32_E32  121, R_VSRC(121), 122      ; v_dst (LDS_VT_U8 = 0)

    R4_DS_LOAD_U16       112, 120, 0
    R4_DS_LOAD_U16       113, 120, 136
    R4_DS_LOAD_U16       114, 120, 272
    R4_DS_LOAD_U16       115, 120, 408
    R4_S_WAIT_DSCNT      0

    R4_V_PERM_B32        116, R_VSRC(113), R_VSRC(112), 44
    R4_V_PERM_B32        117, R_VSRC(115), R_VSRC(114), 44
    R4_V_PERM_B32        118, R_VSRC(117), R_VSRC(116), 45
    R4_V_PERM_B32        119, R_VSRC(117), R_VSRC(116), 46
    R4_DS_STORE_B32      121, 118, 0                ; V_T_u8[2*d_pair, 4*t_grp..+3]
    R4_DS_STORE_B32      121, 119, 24               ; V_T_u8[2*d_pair+1, 4*t_grp..+3]

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 6. O += P @ V_deq via 8x unsigned u8 x u8 WMMA (skip if wave has 0 valid positions)
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .coop_next_blk
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      19, 26
    R4_S_CBRANCH_SCC0    .coop_next_blk

    PREP_P_BOTH_GROUPS   LDS_V_SCALE0, LDS_V_BIAS0, LDS_V_SCALE1, LDS_V_BIAS1

    WMMA_PV_U8_QUAD      0, 0, 102, 106, 107, 384
    WMMA_PV_U8_QUAD      4, 4, 104, 108, 109, 384

.coop_next_blk:
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      28, 24
    R4_S_CBRANCH_SCC1    .coop_loop

    R4_S_BARRIER
    R4_S_BRANCH          .epilogue

    ; =========================================================================
    ; BARRIER-FREE FALLBACK PATH (<=1% tail or multi-slot boundary WGs) (see k_gqa_wmma_pf_i8.s)
    ; Private 2 KiB LDS per wave (wave_id * 2048):
    ;   +0    .. +1023 : V_T_u8[64 dim, 16 pos] (stride 16 B, 2 passes of 64 dims)
    ;   +1536 .. +1791 : K_sb (scale0, bias0, scale1, bias1 x 64 B)
    ;   +1792 .. +2047 : V_sb (scale0, bias0, scale1, bias1 x 64 B)
    ; =========================================================================
.fallback_path:
    R4_S_LSHR_B32        24, 26, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_LSHL_B32        32, 17, R_IMM(11)          ; wave_lds = wave_id * 2048
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half (0 or 1)
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 112           ; v7 = half * 8

    R4_V_LSHLREV_B32_E32 100, R_IMM(5), 112         ; half * 32
    R4_V_MOV_B32_LIT     113, 1536
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 113
    R4_V_ADD_NC_U32_E32  100, 32, 100               ; v100 = wave_lds + 1536 + half*32

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1             ; m * 16
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; m * 16 + half * 8
    R4_V_ADD_NC_U32_E32  3, 32, 3                   ; v3 = wave_lds + m*16 + half*8

.fb_loop:
    R4_V_ADD_NC_U32_E32  2, 24, 1                   ; t = t_blk + m (v2 survives PREP_P_GROUP)
    R4_V_CMP_LE_U32_E32  26, 2
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 2
    R4_S_AND_B32         28, S_VCC_LO, 31           ; valid_kv_mask
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fb_nowrap
    R4_V_AND_B32_E32     2, 27, 2
.fb_nowrap:
    R4_V_LSHLREV_B32_E32 101, R_IMM(4), 2           ; v101 = t_slot * 16 (sb_vaddr)
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 7            ; v2 = t_slot * 256 + half * 8 (q_vaddr)

    ; Load K_sb & V_sb (half == 0 lanes only, zero-guarded) -> wave_lds + 1536..2047
    R4_V_MOV_B32_E32     110, R_IMM(0)
    R4_V_MOV_B32_E32     111, R_IMM(0)
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_B32         31, S_VCC_LO, 28
    R4_S_AND_SAVEEXEC_B32 19, 31
    R4_GLOBAL_LOAD_B64   110, 101, 12, 0            ; K_sb
    R4_GLOBAL_LOAD_B64   112, 101, 42, 0            ; V_sb
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_V_LSHLREV_B32_E32 118, R_IMM(2), 1           ; m * 4
    R4_V_ADD_NC_U32_E32  118, 32, 118               ; wave_lds + m * 4
    R4_V_AND_B32_E32     114, 35, 110
    R4_V_LSHRREV_B32_E32 115, R_IMM(16), 110
    R4_V_CVT_F32_F16_E32 114, R_VSRC(114)
    R4_V_CVT_F32_F16_E32 115, R_VSRC(115)
    R4_V_FMAC_F32_E32    115, 48, 114
    R4_DS_STORE_B32      118, 114, 1536             ; K_scale0
    R4_DS_STORE_B32      118, 115, 1600             ; K_bias0'
    R4_V_AND_B32_E32     114, 35, 111
    R4_V_LSHRREV_B32_E32 115, R_IMM(16), 111
    R4_V_CVT_F32_F16_E32 114, R_VSRC(114)
    R4_V_CVT_F32_F16_E32 115, R_VSRC(115)
    R4_V_FMAC_F32_E32    115, 48, 114
    R4_DS_STORE_B32      118, 114, 1664             ; K_scale1
    R4_DS_STORE_B32      118, 115, 1728             ; K_bias1'
    R4_V_AND_B32_E32     114, 35, 112
    R4_V_LSHRREV_B32_E32 115, R_IMM(16), 112
    R4_V_CVT_F32_F16_E32 114, R_VSRC(114)
    R4_V_CVT_F32_F16_E32 115, R_VSRC(115)
    R4_V_FMAC_F32_E32    115, 48, 114
    R4_DS_STORE_B32      118, 114, 1792             ; V_scale0
    R4_DS_STORE_B32      118, 115, 1856             ; V_bias0'
    R4_V_AND_B32_E32     114, 35, 113
    R4_V_LSHRREV_B32_E32 115, R_IMM(16), 113
    R4_V_CVT_F32_F16_E32 114, R_VSRC(114)
    R4_V_CVT_F32_F16_E32 115, R_VSRC(115)
    R4_V_FMAC_F32_E32    115, 48, 114
    R4_DS_STORE_B32      118, 114, 1920             ; V_scale1
    R4_DS_STORE_B32      118, 115, 1984             ; V_bias1'
    R4_S_MOV_B32         S_EXEC_LO, 19

    ; Load K_u8 -> XOR 0x80 -> K_i8 directly into registers & fire 8x I8_I8 WMMA
%macro FB_K_LOAD_WMMA 3                 ; db, acc_dst, acc_src_expr
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 19, 28
    R4_GLOBAL_LOAD_B64   114, 2, 8, ((%1) * 16)
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_WAIT_LOADCNT    0
    R4_V_XOR_B32_E32     114, 47, 114
    R4_V_XOR_B32_E32     115, 47, 115
    R4_V_WMMA_I32_16X16X16_U8_I8 %2, R_VSRC(114), R_VSRC(80 + (%1) * 2), %3
%endmacro

    FB_K_LOAD_WMMA       0, 72,  R_IMM(0)
    FB_K_LOAD_WMMA       1, 72,  R_VSRC(72)
    FB_K_LOAD_WMMA       2, 72,  R_VSRC(72)
    FB_K_LOAD_WMMA       3, 72,  R_VSRC(72)
    FB_K_LOAD_WMMA       4, 102, R_IMM(0)
    FB_K_LOAD_WMMA       5, 102, R_VSRC(102)
    FB_K_LOAD_WMMA       6, 102, R_VSRC(102)
    FB_K_LOAD_WMMA       7, 102, R_VSRC(102)

    DEQUANT_S_KV8        0, 64, 128, 192

    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    .fb_mask
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC1    .fb_softmax
.fb_mask:
    R4_V_ADD_NC_U32_E32  118, 24, 7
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

    ; Prepare P_u8_g0 & P_u8_g1 from wave_lds + 1792..2047 (v100 + 256..448)
    PREP_P_BOTH_GROUPS   256, 320, 384, 448

    ; Fallback V: 2 passes x 64 dims -> 1,024 B V_T_u8 in wave_lds + 0..1023
    R4_V_MOV_B32_E32     124, R_VSRC(2)             ; running V_u8 global offset (from v2)
    R4_S_MOV_B32         41, R_IMM(0)               ; pass = 0 (g0) or 1 (g1)
.fb_vpass:
    R4_V_LSHLREV_B32_E32 125, R_IMM(4), 7           ; half * 128
    R4_V_ADD_NC_U32_E32  125, R_VSRC(125), 1        ; + m (t)
    R4_V_ADD_NC_U32_E32  125, 32, 125               ; wave_lds + half*128 + t (step +256 per ldb)
    R4_S_MOV_B32         19, R_IMM(0)               ; ldb = 0..3
.fb_vtr_lp:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B64   112, 124, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
    R4_V_XOR_B32_E32     112, 47, 112
    R4_V_XOR_B32_E32     113, 47, 113

    R4_DS_STORE_B8       125, 112, 0
    R4_V_LSHRREV_B32_E32 114, R_IMM(8), 112
    R4_DS_STORE_B8       125, 114, 16
    R4_V_LSHRREV_B32_E32 114, R_IMM(16), 112
    R4_DS_STORE_B8       125, 114, 32
    R4_V_LSHRREV_B32_E32 114, R_IMM(24), 112
    R4_DS_STORE_B8       125, 114, 48
    R4_DS_STORE_B8       125, 113, 64
    R4_V_LSHRREV_B32_E32 114, R_IMM(8), 113
    R4_DS_STORE_B8       125, 114, 80
    R4_V_LSHRREV_B32_E32 114, R_IMM(16), 113
    R4_DS_STORE_B8       125, 114, 96
    R4_V_LSHRREV_B32_E32 114, R_IMM(24), 113
    R4_DS_STORE_B8       125, 114, 112

    R4_V_ADD_NC_U32_E32  124, R_IMM(16), 124
    R4_V_MOV_B32_LIT     114, 256
    R4_V_ADD_NC_U32_E32  125, R_VSRC(125), 114
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, R_IMM(4)
    R4_S_CBRANCH_SCC1    .fb_vtr_lp
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fb_vwmma_hi
    WMMA_PV_U8_QUAD      0, 0, 102, 106, 107, 256
    R4_S_MOV_B32         41, R_IMM(1)
    R4_S_BRANCH          .fb_vpass
.fb_vwmma_hi:
    WMMA_PV_U8_QUAD      4, 0, 104, 108, 109, 256

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC1    .fb_loop

    ; =========================================================================
    ; PARALLEL 8-WAVE EPILOGUE (Identical to k_gqa_wmma_pf.asm)
    ; =========================================================================
.epilogue:
    ; Add accumulated V bias_run ONCE (v126 -> O[0..31], v127 -> O[32..63])
    R4_V_MOV_B32_E32     115, R_VSRC(126)
%assign _r 8
%rep 16
    R4_V_DUAL_ADD_F32    _r, R_VSRC(126), _r, (_r + 1), R_VSRC(115), (_r + 1)
%assign _r (_r + 2)
%endrep
    R4_V_MOV_B32_E32     114, R_VSRC(127)
%assign _r 40
%rep 16
    R4_V_DUAL_ADD_F32    _r, R_VSRC(114), _r, (_r + 1), R_VSRC(127), (_r + 1)
%assign _r (_r + 2)
%endrep

    R4_V_RCP_F32_E32     116, R_VSRC(6)
    R4_V_MOV_B32_E32     117, R_VSRC(116)

    R4_S_LSHL_B32        28, 17, R_IMM(11)          ; wave_id * 2048
    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 112
    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 112

    R4_V_LSHLREV_B32_E32 118, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 113
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_ADD_NC_U32_E32  118, 28, 118

%assign _r 8
%rep 32
    R4_V_DUAL_MUL_F32    _r, R_VSRC(116), _r, (_r + 1), R_VSRC(117), (_r + 1)
%assign _r (_r + 2)
%endrep

    R4_S_MOV_B32_LIT     29, 128
    R4_S_MOV_B32_LIT     30, 512

%macro EPILOGUE_CHUNK 1
    %assign _ob0 (8 + (%1) * 16)
    %assign _ob1 (_ob0 + 8)
    R4_DS_STORE_B128     118, (_ob0 + 0), 0
    R4_DS_STORE_B128     118, (_ob0 + 4), 16
    R4_DS_STORE_B128     118, (_ob1 + 0), 64
    R4_DS_STORE_B128     118, (_ob1 + 4), 80
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_NC_U32_E32  7, 28, 2
    R4_S_MOV_B32         24, 22
    R4_S_MOV_B32         25, 23
    R4_S_LSHL_B32        19, 18, R_IMM(4)
    R4_S_MOV_B32         26, R_IMM(0)
%%ch_lp:
    R4_DS_LOAD_B32       114, 7, 0
    R4_GLOBAL_LOAD_B32   115, 2, 24, ((%1) * 128)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0

    R4_V_MUL_F32_LIT     115, 0xBFB8AA3B, 115
    R4_V_EXP_F32_E32     115, R_VSRC(115)
    R4_V_ADD_F32_E32     115, R_F1, 115
    R4_V_RCP_F32_E32     115, R_VSRC(115)
    R4_V_MUL_F32_E32     114, R_VSRC(114), 115

    R4_S_LSHL_B32        27, 19, R_IMM(7)
%if (%1) > 0
    R4_S_MOV_B32_LIT     31, ((%1) * 32)
    R4_S_ADD_CO_U32      27, 27, 31
%endif
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_ADD_NC_U32_E32  6, 27, 6

    WAVE32_QUANT_Q8_1    114, 6, 4, 80, 32

    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_S_ADD_CO_U32      24, 24, 30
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
