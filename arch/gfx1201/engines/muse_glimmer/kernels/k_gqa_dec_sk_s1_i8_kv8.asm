; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_gqa_dec_sk_s1_i8.asm
; Pure-NASM RDNA4 (gfx1201) INT8-WMMA Split-KV GQA Decode Attention, Stage 1
; Reading Sushi 8.5-bit affine KV8 cache directly (no on-the-fly K/V quant)
; (32 Q / 2 KV = 16 Q heads per KV head, HD=128, bits=8, group_size=64, 1 Wave32)
;
; Opt-in --wmma-i8 / PLASM_WMMA_I8=1 path:
;   - 160 VGPRs (down from 192 -> higher wave occupancy on R9700)
;   - Reads 272 B/pos KV8 directly (vs 512 B/pos FP16):
;       * K_u8 prefetched into v[128:143] (8x b64) -> fires 8x U8_I8 WMMA directly
;       * V_u8 prefetched into v[144:159] (8x b64) -> direct byte transpose into
;         2,048 B LDS V_T_u8[128, 16] (no f16 unpack, no amax DPP, no V quant)
;       * K_sb (v[124:125]) & V_sb (v[126:127]) -> 512 B LDS
;       * 8x pure unsigned u8 x u8 WMMA for O += P @ V_deq (no LDS scale loads)
;   - Exact 80B kernarg ABI, chunk partition, finalize Q8_1 epilogue, and
;     .store_partial accumulator layout as k_gqa_dec_sk_s1.asm
;   - 64-bit safe slot addressing (supports up to 1M+ context per slot).
;
; Launch: block_x = 32, grid_x = n_splits * (1 << log2_rows) * 2 * 32,
;         lds_bytes = 4096
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%ifdef MG_SAFE_LOADCNT
%define SAFE_CNT(n) 0
%else
%define SAFE_CNT(n) (n)
%endif

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_U8_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_U8_U8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x38000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_U32_F32_E32 2
    dd (0x7E000E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_STORE_B8 3
    dd (0xD8780000 | ((%3) & 0xFFFF))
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

%macro R4_V_DUAL_FMAAK_F32 7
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

%macro R4_V_MOV_B32_DPP 3               ; vdst, vsrc, dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0x1FF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_CVT_PK_U8_F32 4
    dd (0xD6260000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((R_IMM(%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; Private 4 KiB LDS layout (1 Wave32, 2,560 B used):
%define LDS_VT_U8       0               ; 128 * 16 = 2,048 B
%define LDS_K_SCALE0    2048            ; 64 B
%define LDS_K_BIAS0     2112            ; 64 B
%define LDS_K_SCALE1    2176            ; 64 B
%define LDS_K_BIAS1     2240            ; 64 B
%define LDS_V_SCALE0    2304            ; 64 B
%define LDS_V_BIAS0     2368            ; 64 B
%define LDS_V_SCALE1    2432            ; 64 B
%define LDS_V_BIAS1     2496            ; 64 B

%macro QUANT4_I8_PACK 8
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

%macro ONLINE_SOFTMAX_RAW_RESCALE 1
    R4_V_DUAL_MAX_NUM_F32 110, R_VSRC(72), 73, 111, R_VSRC(74), 75
    R4_V_DUAL_MAX_NUM_F32 112, R_VSRC(76), 77, 113, R_VSRC(78), 79
    R4_V_DUAL_MAX_NUM_F32 110, R_VSRC(110), 111, 113, R_VSRC(112), 113
    R4_V_MAX_NUM_F32_E32 110, R_VSRC(110), 113
    R4_DS_BPERMUTE_B32   111, 4, 110
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 110, R_VSRC(110), 111

    R4_V_CMP_LT_F32_E32  R_VSRC(5), 110             ; vcc = (m_old < m_tile)
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_MAX_NUM_F32_E32 114, R_VSRC(5), 110        ; m_new (even)
    R4_V_SUB_F32_E32     116, R_VSRC(5), 114
    R4_V_EXP_F32_E32     116, R_VSRC(116)
    R4_V_MOV_B32_E32     5, R_VSRC(114)
    R4_V_MOV_B32_E32     115, R_VSRC(114)           ; m_new (odd)

%assign _r 0
%rep 4
    R4_V_DUAL_SUB_F32    (72 + 2*_r), R_VSRC(72 + 2*_r), 114, (73 + 2*_r), R_VSRC(73 + 2*_r), 115
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 8
    R4_V_EXP_F32_E32     (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep

    R4_V_DUAL_ADD_F32    110, R_VSRC(72), 73, 111, R_VSRC(74), 75
    R4_V_DUAL_ADD_F32    112, R_VSRC(76), 77, 113, R_VSRC(78), 79
    R4_V_DUAL_ADD_F32    110, R_VSRC(110), 111, 113, R_VSRC(112), 113
    R4_V_ADD_F32_E32     110, R_VSRC(110), 113
    R4_DS_BPERMUTE_B32   111, 4, 110
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     110, R_VSRC(110), 111
    R4_V_FMAC_F32_E32    110, R_VSRC(6), 116
    R4_V_MOV_B32_E32     6, R_VSRC(110)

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
    R4_V_DUAL_MUL_F32    122, R_VSRC(116), 122, 123, R_VSRC(117), 123
%1:
    R4_S_MOV_B32         30, R_IMM(0)
%endmacro

; Fused 2-group P preparation using v[124:139] (free before next-tile prefetch) (see k_gqa_wmma_pf_i8_kv8.s)
; Updates v122/v123 (bias_run_g0/g1), outputs P_u8_g0 in v[102:103], P_u8_g1 in v[104:105],
; p_scale_g0 in v106/v107, p_scale_g1 in v108/v109.
%macro PREP_P_BOTH_GROUPS_DEC 0
    R4_DS_LOAD_B128      124, 100, (LDS_V_BIAS0 + 0)
    R4_DS_LOAD_B128      128, 100, (LDS_V_BIAS0 + 16)
    R4_DS_LOAD_B128      132, 100, (LDS_V_BIAS1 + 0)
    R4_DS_LOAD_B128      136, 100, (LDS_V_BIAS1 + 16)
    R4_S_WAIT_DSCNT      0

    R4_V_DUAL_MUL_F32    102, R_VSRC(72), 124, 103, R_VSRC(73), 125
    R4_V_DUAL_FMAC_F32   102, R_VSRC(74), 126, 103, R_VSRC(75), 127
    R4_V_DUAL_FMAC_F32   102, R_VSRC(76), 128, 103, R_VSRC(77), 129
    R4_V_DUAL_FMAC_F32   102, R_VSRC(78), 130, 103, R_VSRC(79), 131
    R4_V_ADD_F32_E32     102, R_VSRC(102), 103

    R4_V_DUAL_MUL_F32    104, R_VSRC(72), 132, 105, R_VSRC(73), 133
    R4_V_DUAL_FMAC_F32   104, R_VSRC(74), 134, 105, R_VSRC(75), 135
    R4_V_DUAL_FMAC_F32   104, R_VSRC(76), 136, 105, R_VSRC(77), 137
    R4_V_DUAL_FMAC_F32   104, R_VSRC(78), 138, 105, R_VSRC(79), 139
    R4_V_ADD_F32_E32     104, R_VSRC(104), 105

    R4_DS_BPERMUTE_B32   103, 4, 102
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_DS_LOAD_B128      124, 100, (LDS_V_SCALE0 + 0)
    R4_DS_LOAD_B128      128, 100, (LDS_V_SCALE0 + 16)
    R4_DS_LOAD_B128      132, 100, (LDS_V_SCALE1 + 0)
    R4_DS_LOAD_B128      136, 100, (LDS_V_SCALE1 + 16)
    R4_S_WAIT_DSCNT      4
    R4_V_DUAL_ADD_F32    102, R_VSRC(102), 103, 105, R_VSRC(104), 105
    R4_V_DUAL_ADD_F32    122, R_VSRC(122), 102, 123, R_VSRC(123), 105

    R4_S_WAIT_DSCNT      0

%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (124 + 2*_r), R_VSRC(72 + 2*_r), (124 + 2*_r), (125 + 2*_r), R_VSRC(73 + 2*_r), (125 + 2*_r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (132 + 2*_r), R_VSRC(72 + 2*_r), (132 + 2*_r), (133 + 2*_r), R_VSRC(73 + 2*_r), (133 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_V_DUAL_MAX_NUM_F32 72,  R_VSRC(124), 125, 73,  R_VSRC(126), 127
    R4_V_DUAL_MAX_NUM_F32 74,  R_VSRC(128), 129, 75,  R_VSRC(130), 131
    R4_V_DUAL_MAX_NUM_F32 76,  R_VSRC(132), 133, 77,  R_VSRC(134), 135
    R4_V_DUAL_MAX_NUM_F32 78,  R_VSRC(136), 137, 79,  R_VSRC(138), 139
    R4_V_DUAL_MAX_NUM_F32 72,  R_VSRC(72),  73,  75,  R_VSRC(74),  75
    R4_V_DUAL_MAX_NUM_F32 77,  R_VSRC(76),  77,  78,  R_VSRC(78),  79
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(72),  75
    R4_V_MAX_NUM_F32_E32 108, R_VSRC(77),  78

    R4_DS_BPERMUTE_B32   107, 4, 106
    R4_DS_BPERMUTE_B32   109, 4, 108
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 106, R_VSRC(106), 107
    R4_V_MAX_NUM_F32_E32 108, R_VSRC(108), 109

    R4_V_RCP_F32_E32     72, R_VSRC(106)
    R4_V_MUL_F32_E32     72, 33, 72
    R4_V_CMP_LT_F32_E32  R_IMM(0), 106
    R4_V_CNDMASK_B32_E32 72, R_IMM(0), 72
    R4_V_MOV_B32_E32     73, R_VSRC(72)
    R4_V_MUL_F32_LIT     106, 0x3B808081, 106
    R4_V_MOV_B32_E32     107, R_VSRC(106)

    R4_V_DUAL_FMAAK_F32  124, R_VSRC(72), 124, 125, R_VSRC(73), 125, 0x3F000000
    R4_V_DUAL_FMAAK_F32  126, R_VSRC(72), 126, 127, R_VSRC(73), 127, 0x3F000000
    R4_V_DUAL_FMAAK_F32  128, R_VSRC(72), 128, 129, R_VSRC(73), 129, 0x3F000000
    R4_V_DUAL_FMAAK_F32  130, R_VSRC(72), 130, 131, R_VSRC(73), 131, 0x3F000000
    R4_V_CVT_PK_U8_F32   102, R_VSRC(124), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(125), 1, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(126), 2, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(127), 3, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(128), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(129), 1, R_VSRC(103)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(130), 2, R_VSRC(103)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(131), 3, R_VSRC(103)

    R4_V_RCP_F32_E32     72, R_VSRC(108)
    R4_V_MUL_F32_E32     72, 33, 72
    R4_V_CMP_LT_F32_E32  R_IMM(0), 108
    R4_V_CNDMASK_B32_E32 72, R_IMM(0), 72
    R4_V_MOV_B32_E32     73, R_VSRC(72)
    R4_V_MUL_F32_LIT     108, 0x3B808081, 108
    R4_V_MOV_B32_E32     109, R_VSRC(108)

    R4_V_DUAL_FMAAK_F32  132, R_VSRC(72), 132, 133, R_VSRC(73), 133, 0x3F000000
    R4_V_DUAL_FMAAK_F32  134, R_VSRC(72), 134, 135, R_VSRC(73), 135, 0x3F000000
    R4_V_DUAL_FMAAK_F32  136, R_VSRC(72), 136, 137, R_VSRC(73), 137, 0x3F000000
    R4_V_DUAL_FMAAK_F32  138, R_VSRC(72), 138, 139, R_VSRC(73), 139, 0x3F000000
    R4_V_CVT_PK_U8_F32   104, R_VSRC(132), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   104, R_VSRC(133), 1, R_VSRC(104)
    R4_V_CVT_PK_U8_F32   104, R_VSRC(134), 2, R_VSRC(104)
    R4_V_CVT_PK_U8_F32   104, R_VSRC(135), 3, R_VSRC(104)
    R4_V_CVT_PK_U8_F32   105, R_VSRC(136), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   105, R_VSRC(137), 1, R_VSRC(105)
    R4_V_CVT_PK_U8_F32   105, R_VSRC(138), 2, R_VSRC(105)
    R4_V_CVT_PK_U8_F32   105, R_VSRC(139), 3, R_VSRC(105)
%endmacro

; Ping-pong 4x V_T_u8 @ P_u8_g (uses v[72:79] & v[110:121]; preserves v[122:159])
%macro WMMA_PV_U8_QUAD_16 4             ; db0, v_pu8, v_ps_e, v_ps_o
    R4_DS_LOAD_B64       110, 3, (((%1) + 0) * 256)
    R4_DS_LOAD_B64       112, 3, (((%1) + 1) * 256)
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_U8 72,  R_VSRC(110), R_VSRC(%2), R_IMM(0)
    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_U8_U8 114, R_VSRC(112), R_VSRC(%2), R_IMM(0)
    R4_DS_LOAD_B64       110, 3, (((%1) + 2) * 256)
    R4_DS_LOAD_B64       112, 3, (((%1) + 3) * 256)

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + ((%1) + 0)*8 + 2*_k), R_VSRC(%3), (72 + 2*_k), (8 + ((%1) + 0)*8 + 2*_k + 1), R_VSRC(%4), (73 + 2*_k)
%assign _k (_k + 1)
%endrep

    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_U8_U8 72,  R_VSRC(110), R_VSRC(%2), R_IMM(0)

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (114 + _k), R_VSRC(114 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + ((%1) + 1)*8 + 2*_k), R_VSRC(%3), (114 + 2*_k), (8 + ((%1) + 1)*8 + 2*_k + 1), R_VSRC(%4), (115 + 2*_k)
%assign _k (_k + 1)
%endrep

    R4_S_WAIT_DSCNT      0
    R4_V_WMMA_I32_16X16X16_U8_U8 114, R_VSRC(112), R_VSRC(%2), R_IMM(0)

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + ((%1) + 2)*8 + 2*_k), R_VSRC(%3), (72 + 2*_k), (8 + ((%1) + 2)*8 + 2*_k + 1), R_VSRC(%4), (73 + 2*_k)
%assign _k (_k + 1)
%endrep

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (114 + _k), R_VSRC(114 + _k)
%assign _k (_k + 1)
%endrep
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + ((%1) + 3)*8 + 2*_k), R_VSRC(%3), (114 + 2*_k), (8 + ((%1) + 3)*8 + 2*_k + 1), R_VSRC(%4), (115 + 2*_k)
%assign _k (_k + 1)
%endrep
%endmacro

; 9 K loads (8 K_u8 + 1 K_sb) followed by 9 V loads (8 V_u8 + 1 V_sb)
; Uses v118 = q_vaddr (t_slot*256 + half*8), v119 = sb_vaddr (t_slot*16).
%macro ISSUE_KV8_LOADS 0
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B64   (128 + _db * 2), 118, 8, (_db * 16)
%assign _db (_db + 1)
%endrep
    R4_GLOBAL_LOAD_B64   124, 119, 12, 0            ; K_sb (all lanes, L1$ broadcast)
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B64   (144 + _db * 2), 118, 10, (_db * 16)
%assign _db (_db + 1)
%endrep
    R4_GLOBAL_LOAD_B64   126, 119, 42, 0            ; V_sb
%endmacro

%macro TILE_ADDR_ISSUE 0
    R4_V_ADD_NC_U32_E32  118, 24, 1                 ; t = t_blk + m
    R4_V_CMP_LE_U32_E32  26, 118
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 118
    R4_S_AND_B32         28, S_VCC_LO, 31           ; valid_kv_mask
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%nowrap
    R4_V_AND_B32_E32     118, 27, 118
%%nowrap:
    R4_V_LSHLREV_B32_E32 119, R_IMM(4), 118         ; v119 = t_slot * 16 (sb_vaddr)
    R4_V_LSHLREV_B32_E32 118, R_IMM(8), 118
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 7        ; v118 = t_slot * 256 + half * 8 (q_vaddr)

    R4_S_MOV_B32         22, R_IMM(1)               ; need_mask = 1
    R4_S_CMP_GE_U32      24, 26
    R4_S_CBRANCH_SCC0    %%partial
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    %%partial
    R4_S_MOV_B32         22, R_IMM(0)               ; full interior tile
    ISSUE_KV8_LOADS
    R4_S_BRANCH          %%issued
%%partial:
%assign _r 124
%rep 36
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 31, 28
    ISSUE_KV8_LOADS
    R4_S_MOV_B32         S_EXEC_LO, 31
%%issued:
%endmacro

RDNA4_KERNEL_DESC 256, 80, 4096, 160, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B128       56, 0, 48
    R4_S_LOAD_B32        60, 0, 64
    R4_S_LOAD_B32        41, 0, 68
    R4_S_LOAD_B64        44, 0, 72
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         18, 2, R_IMM(1)
    R4_S_LSHR_B32        2, 2, R_IMM(1)
    R4_S_MOV_B32         19, R_IMM(1)
    R4_S_LSHL_B32        19, 19, 60
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_AND_B32         16, 2, 19
    R4_S_LSHR_B32        61, 2, 60
    R4_S_CMP_LT_U32      16, 56
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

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

    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ts_done
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    .ts_done
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      26, 20, 19
.ts_done:

    R4_S_LSHR_B32        19, 26, 57
    R4_S_ADD_CO_U32      19, 19, 61
    R4_S_LSHL_B32        22, 19, 57
    R4_S_CMP_GE_U32      20, 22
    R4_S_CBRANCH_SCC1    .not_empty

    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 0
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32
    R4_S_ENDPGM

.not_empty:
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

    R4_S_MOV_B32_LIT     19, 34816
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHL_B32        32, 18, R_IMM(13)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 64-bit slot offset + sb_base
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

    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = m = col (0..15)
    R4_V_LSHRREV_B32_E32 101, R_IMM(4), 0           ; v101 = half (0 or 1)
    R4_V_XOR_B32_E32     4, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 16) * 4

    R4_S_MOV_B32_LIT     25, 0xFF
    R4_S_MOV_B32_LIT     33, 0x437F0000
    R4_S_MOV_B32_LIT     34, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     35, 0xFFFF
    R4_S_MOV_B32_LIT     36, 0x42FE0000
    R4_S_MOV_B32_LIT     37, 0xC2FE0000
    R4_S_MOV_B32_LIT     46, 0x80808080
    R4_S_MOV_B32_LIT     47, 0x43000000

    ; Quantize Q[16, 128] ONCE per 64-dim group (RAW domain)
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 101
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75

%macro QUANT_Q_GROUP64_RAW 4            ; db_off, v_qdst_base, v_qscale_out, v_qsum_out
    R4_V_MOV_B32_E32     104, R_IMM(0)
    R4_V_MOV_B32_E32     105, R_IMM(0)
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
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 106
    R4_V_ADD_F32_E32     105, R_VSRC(105), 107
    R4_V_MUL_F32_LIT     %3, 0x3A839B24, 104
    R4_V_MUL_F32_LIT     %4, 0x3E0295B5, 105

    R4_V_RCP_F32_E32     106, R_VSRC(104)
    R4_V_MUL_F32_E32     106, 36, 106
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 106, R_IMM(0), 106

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

    QUANT_Q_GROUP64_RAW  0, 80, 96, 97
    QUANT_Q_GROUP64_RAW  4, 88, 98, 99

    ; Precompute LDS offsets:
    ;   v7   = half * 8
    ;   v2   = half * 128 + d_in_4 * 16 + t_grp * 4  (V_T_i8 4x4 DPP ds_store_b32 base)
    ;   v3   = m * 16 + half * 8                     (V_T_i8 ds_load_b64 base, +256 per db)
    ;   v100 = half * 32                             (SB broadcast read base)
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 101
    R4_V_AND_B32_E32     110, R_IMM(1), 1           ; q & 1
    R4_V_LSHRREV_B32_E32 111, R_IMM(1), 1
    R4_V_AND_B32_E32     111, R_IMM(1), 111         ; (q >> 1) & 1
    R4_V_LSHLREV_B32_E32 110, R_IMM(1), 110
    R4_V_OR_B32_E32      110, R_VSRC(110), 111      ; d_in_4 = bitrev2(q)
    R4_V_LSHLREV_B32_E32 110, R_IMM(4), 110         ; d_in_4 * 16
    R4_V_AND_B32_E32     111, R_IMM(12), 1          ; t_grp * 4
    R4_V_LSHLREV_B32_E32 2, R_IMM(7), 101           ; half * 128
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 110
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 111          ; v2
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7
    R4_V_LSHLREV_B32_E32 100, R_IMM(5), 101

%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     122, R_IMM(0)
    R4_V_MOV_B32_E32     123, R_IMM(0)
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)

    TILE_ADDR_ISSUE
.tile_loop:
    ; Wait for 9 K loads (K_u8 + K_sb); keep all 9 V loads in flight
    R4_S_WAIT_LOADCNT    SAFE_CNT(9)

    ; 1. Store K_sb (half == 0) to LDS_K_SCALE0..BIAS1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 101
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_LSHLREV_B32_E32 110, R_IMM(2), 1
    R4_V_CVT_F32_F16_E32 111, R_VSRC(124)
    R4_V_LSHRREV_B32_E32 112, R_IMM(16), 124
    R4_V_CVT_F32_F16_E32 112, R_VSRC(112)
    R4_V_FMAC_F32_E32    112, 47, 111
    R4_DS_STORE_B32      110, 111, LDS_K_SCALE0
    R4_DS_STORE_B32      110, 112, LDS_K_BIAS0
    R4_V_CVT_F32_F16_E32 111, R_VSRC(125)
    R4_V_LSHRREV_B32_E32 112, R_IMM(16), 125
    R4_V_CVT_F32_F16_E32 112, R_VSRC(112)
    R4_V_FMAC_F32_E32    112, 47, 111
    R4_DS_STORE_B32      110, 111, LDS_K_SCALE1
    R4_DS_STORE_B32      110, 112, LDS_K_BIAS1
    R4_S_MOV_B32         S_EXEC_LO, 31

    ; 2. Zero-center K_u8 -> K_i8 (q - 128) & fire 8x I8_I8 WMMA
    ;    Overlap K_SCALE0 load + S0 cvt/mul with Group 1 WMMAs
%assign _r 128
%rep 16
    R4_V_XOR_B32_E32     _r, 46, _r
%assign _r (_r + 1)
%endrep
    R4_V_WMMA_I32_16X16X16_U8_I8 72,  R_VSRC(128), R_VSRC(80), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_U8_I8 72,  R_VSRC(130), R_VSRC(82), R_VSRC(72)
    R4_V_WMMA_I32_16X16X16_U8_I8 72,  R_VSRC(132), R_VSRC(84), R_VSRC(72)
    R4_V_WMMA_I32_16X16X16_U8_I8 72,  R_VSRC(134), R_VSRC(86), R_VSRC(72)
    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B128      112, 100, (LDS_K_SCALE0 + 0)
    R4_DS_LOAD_B128      116, 100, (LDS_K_SCALE0 + 16)
    R4_V_WMMA_I32_16X16X16_U8_I8 102, R_VSRC(136), R_VSRC(88), R_IMM(0)
    R4_V_MOV_B32_E32     110, R_VSRC(96)
    R4_V_MOV_B32_E32     111, R_VSRC(96)
%assign _r 0
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep
    R4_V_WMMA_I32_16X16X16_U8_I8 102, R_VSRC(138), R_VSRC(90), R_VSRC(102)
%assign _r 4
%rep 4
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep
    R4_V_WMMA_I32_16X16X16_U8_I8 102, R_VSRC(140), R_VSRC(92), R_VSRC(102)
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(110), (72 + 2*_r), (73 + 2*_r), R_VSRC(111), (73 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_V_WMMA_I32_16X16X16_U8_I8 102, R_VSRC(142), R_VSRC(94), R_VSRC(102)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(112 + 2*_r), (72 + 2*_r), (73 + 2*_r), R_VSRC(113 + 2*_r), (73 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_DS_LOAD_B128      112, 100, (LDS_K_BIAS0 + 0)
    R4_DS_LOAD_B128      116, 100, (LDS_K_BIAS0 + 16)
    R4_V_MOV_B32_E32     110, R_VSRC(98)
    R4_V_MOV_B32_E32     111, R_VSRC(98)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (102 + _r), R_VSRC(102 + _r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (102 + 2*_r), R_VSRC(110), (102 + 2*_r), (103 + 2*_r), R_VSRC(111), (103 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_E32     110, R_VSRC(97)
    R4_V_MOV_B32_E32     111, R_VSRC(97)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(110), (112 + 2*_r), (73 + 2*_r), R_VSRC(111), (113 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_DS_LOAD_B128      112, 100, (LDS_K_SCALE1 + 0)
    R4_DS_LOAD_B128      116, 100, (LDS_K_SCALE1 + 16)
    R4_V_MOV_B32_E32     110, R_VSRC(99)
    R4_V_MOV_B32_E32     111, R_VSRC(99)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(102 + 2*_r), (112 + 2*_r), (73 + 2*_r), R_VSRC(103 + 2*_r), (113 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_DS_LOAD_B128      112, 100, (LDS_K_BIAS1 + 0)
    R4_DS_LOAD_B128      116, 100, (LDS_K_BIAS1 + 16)
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_FMAC_F32   (72 + 2*_r), R_VSRC(110), (112 + 2*_r), (73 + 2*_r), R_VSRC(111), (113 + 2*_r)
%assign _r (_r + 1)
%endrep

    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .softmax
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

.softmax:
    ONLINE_SOFTMAX_RAW_RESCALE .skip_resc

    ; 3. Wait for V_u8 (v[144:159]) + V_sb (v[126:127])
    R4_S_WAIT_LOADCNT    0

    ; Store V_sb (half == 0) to LDS_V_SCALE0..BIAS1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 101
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_LSHLREV_B32_E32 110, R_IMM(2), 1
    R4_V_CVT_F32_F16_E32 111, R_VSRC(126)
    R4_V_LSHRREV_B32_E32 112, R_IMM(16), 126
    R4_V_CVT_F32_F16_E32 112, R_VSRC(112)
    R4_V_FMAC_F32_E32    112, 47, 111
    R4_DS_STORE_B32      110, 111, LDS_V_SCALE0
    R4_DS_STORE_B32      110, 112, LDS_V_BIAS0
    R4_V_CVT_F32_F16_E32 111, R_VSRC(127)
    R4_V_LSHRREV_B32_E32 112, R_IMM(16), 127
    R4_V_CVT_F32_F16_E32 112, R_VSRC(112)
    R4_V_FMAC_F32_E32    112, 47, 111
    R4_DS_STORE_B32      110, 111, LDS_V_SCALE1
    R4_DS_STORE_B32      110, 112, LDS_V_BIAS1
    R4_S_MOV_B32         S_EXEC_LO, 31

    ; Zero-center V_u8 -> V_i8 (q - 128) & 4x4 byte DPP transpose + 16x ds_store_b32
    R4_V_AND_B32_E32     110, R_IMM(1), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 110
    R4_V_MOV_B32_LIT     118, 0x05010400
    R4_V_MOV_B32_LIT     111, 0x03070206
    R4_V_CNDMASK_B32_E32 118, R_VSRC(111), 118      ; v118 = v_sel1
    R4_V_AND_B32_E32     110, R_IMM(2), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 110
    R4_V_MOV_B32_LIT     119, 0x05040100
    R4_V_MOV_B32_LIT     111, 0x03020706
    R4_V_CNDMASK_B32_E32 119, R_VSRC(111), 119      ; v119 = v_sel2

%assign _db 0
%rep 8
    R4_V_XOR_B32_E32     110, 46, (144 + _db * 2 + 0)
    R4_V_MOV_B32_DPP     111, 110, 0x00B1
    R4_V_PERM_B32        112, R_VSRC(111), R_VSRC(110), R_VSRC(118)
    R4_V_MOV_B32_DPP     113, 112, 0x004E
    R4_V_PERM_B32        110, R_VSRC(113), R_VSRC(112), R_VSRC(119)
    R4_DS_STORE_B32      2, 110, (_db * 256 + 0)

    R4_V_XOR_B32_E32     110, 46, (144 + _db * 2 + 1)
    R4_V_MOV_B32_DPP     111, 110, 0x00B1
    R4_V_PERM_B32        112, R_VSRC(111), R_VSRC(110), R_VSRC(118)
    R4_V_MOV_B32_DPP     113, 112, 0x004E
    R4_V_PERM_B32        110, R_VSRC(113), R_VSRC(112), R_VSRC(119)
    R4_DS_STORE_B32      2, 110, (_db * 256 + 64)
%assign _db (_db + 1)
%endrep
    R4_S_WAIT_DSCNT      0

    ; Prepare P_u8_g0 & P_u8_g1 BEFORE prefetching next tile (uses v[124:139]; preserves v[122:123])
    PREP_P_BOTH_GROUPS_DEC

    ; Prefetch NEXT tile's K/V behind this tile's 8x V_T_u8 @ P_u8 WMMA
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      23, 24
    R4_S_CBRANCH_SCC0    .no_next
    TILE_ADDR_ISSUE
.no_next:
    WMMA_PV_U8_QUAD_16   0, 102, 106, 107
    WMMA_PV_U8_QUAD_16   4, 104, 108, 109

    R4_S_CMP_GE_U32      23, 24
    R4_S_CBRANCH_SCC1    .tile_loop

    ; Add accumulated V bias_run ONCE (v122 -> O[0..31], v123 -> O[32..63])
    R4_V_MOV_B32_E32     115, R_VSRC(122)
%assign _r 8
%rep 16
    R4_V_DUAL_ADD_F32    _r, R_VSRC(122), _r, (_r + 1), R_VSRC(115), (_r + 1)
%assign _r (_r + 2)
%endrep
    R4_V_MOV_B32_E32     114, R_VSRC(123)
%assign _r 40
%rep 16
    R4_V_DUAL_ADD_F32    _r, R_VSRC(114), _r, (_r + 1), R_VSRC(123), (_r + 1)
%assign _r (_r + 2)
%endrep

    ; Single-split finalize (finalize == 1): normalize, sigmoid-gate, inline Q8_1 (see k_gqa_dec_sk_s1_i8.asm)
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_partial

    R4_S_MOV_B32_LIT     19, 5120
    R4_S_MUL_I32         19, 16, 19
    R4_S_ADD_CO_U32      4, 44, 19
    R4_S_ADD_CO_CI_U32   5, 45, R_IMM(0)

    R4_S_MOV_B32_LIT     19, 18432
    R4_S_ADD_CO_U32      22, 6, 19
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

    R4_V_RCP_F32_E32     116, R_VSRC(6)
    R4_V_MOV_B32_E32     117, R_VSRC(116)
%assign _r 8
%rep 32
    R4_V_DUAL_MUL_F32    _r, R_VSRC(116), _r, (_r + 1), R_VSRC(117), (_r + 1)
%assign _r (_r + 2)
%endrep

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 118, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 101
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119

    R4_S_MOV_B32_LIT     29, 128
    R4_S_MOV_B32_LIT     30, 512

%macro FIN_EPILOGUE_CHUNK 1
    %assign _ob0 (8 + (%1) * 16)
    %assign _ob1 (_ob0 + 8)
    R4_DS_STORE_B128     118, (_ob0 + 0), 0
    R4_DS_STORE_B128     118, (_ob0 + 4), 16
    R4_DS_STORE_B128     118, (_ob1 + 0), 64
    R4_DS_STORE_B128     118, (_ob1 + 4), 80
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_E32     7, R_VSRC(2)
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
    R4_V_ADD_NC_U32_E32  6, 27, 0

    WAVE32_QUANT_Q8_1    114, 6, 4, 80, 32

    R4_V_ADD_NC_U32_E32  7, 29, 7
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_CMP_LT_U32      26, R_IMM(16)
    R4_S_CBRANCH_SCC1    %%ch_lp
%endmacro

    FIN_EPILOGUE_CHUNK   0
    FIN_EPILOGUE_CHUNK   1
    FIN_EPILOGUE_CHUNK   2
    FIN_EPILOGUE_CHUNK   3
    R4_S_ENDPGM

.store_partial:
    R4_V_MUL_F32_LIT     114, 0x40FAEEC8, 5         ; m_raw = m_log2 / (log2(e)/sqrt(128))
    R4_V_CMP_LT_F32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 114
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 0
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_GLOBAL_STORE_B32  113, 5, 58, 0
    R4_GLOBAL_STORE_B32  113, 6, 58, 4
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_V_LSHLREV_B32_E32 113, R_IMM(4), 0
%assign _j 0
%rep 16
    R4_GLOBAL_STORE_B128 113, (8 + _j * 4), 4, (_j * 512)
%assign _j (_j + 1)
%endrep
    R4_S_ENDPGM
