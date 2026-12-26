; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_gqa_dec_sk_s1_i8.asm
; Pure-NASM RDNA4 (gfx1201) INT8-WMMA Split-KV GQA Decode Attention, Stage 1
; (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV, 1 Wave32 / WG)
;
; Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
;   - Packed FP16 amax (v_and 0x7FFF7FFF + v_pk_max_num_f16) for K
;   - 13-inst QUANT4_F16_FAST (v_dual_fmaak_f32 + v_cvt_pk_u8_f32 + xor 0x80)
;   - Per-dimension V quantization (matches baseline KLD ~0.00075, 192 VGPRs)
;   - Pre-scaled log2 Q + wave-uniform O *= alpha skip + ping-pong WMMA_PV_I8_PAIR_16
;   - Exact 80B kernarg ABI, chunk partition, finalize Q8_1 epilogue, and
;     .store_partial accumulator layout as k_gqa_dec_sk_s1.asm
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

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_I8_U8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x38000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_PK_MAX_NUM_F16 3            ; vdst, src0(9b), src1(9b)
    dd (0xCC1C4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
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

%macro R4_V_DUAL_SUB_F32 6
    dd (0xC94A0000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MAX_NUM_F32 6
    dd (0xCA940000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_FMAAK_F32 7
    dd (0xC8420000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
    dd (%7)
%endmacro

%macro R4_V_CVT_PK_U8_F32 4
    dd (0xD6260000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | ((R_IMM(%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MOV_B32_DPP 3
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0x1FF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_CVT_F32_F16_E64 2
    dd (0xD58B0000 | ((%1) & 0xFF))
    dd ((%2) & 0x1FF)
%endmacro

; Private 4 KiB LDS layout (1 Wave32, 2,624 B used):
%define LDS_VT_I8       0               ; 128 * 16 = 2,048 B
%define LDS_V_SCALE     2048            ; 128 * 4  =   512 B (scale_v_div255)
%define LDS_K_SCALE     2560            ; 16 * 4   =    64 B

; Fast 7-inst FP32x4 -> packed i8x4 using inv_s in v122 (even) / v123 (odd) and s38 = 0x80808080.
%macro QUANT4_F32_FAST 2                ; dst, f32_base (4 consecutive regs starting even)
    R4_V_DUAL_FMAAK_F32  (%2 + 0), R_VSRC(122), (%2 + 0), (%2 + 1), R_VSRC(123), (%2 + 1), 0x43007F00
    R4_V_DUAL_FMAAK_F32  (%2 + 2), R_VSRC(122), (%2 + 2), (%2 + 3), R_VSRC(123), (%2 + 3), 0x43007F00
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 0), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 1), 1, R_VSRC(%1)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 2), 2, R_VSRC(%1)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 3), 3, R_VSRC(%1)
    R4_V_XOR_B32_E32     %1, 38, %1
%endmacro

; Fast 13-inst FP16x4 -> packed i8x4 (uses v[108:111], inv_s in v122/v123, s38=0x80808080).
%macro QUANT4_F16_FAST 3                ; dst, f16_reg0, f16_reg1
    R4_V_CVT_F32_F16_E64 108, R_VSRC(%2)
    R4_V_LSHRREV_B32_E32 109, R_IMM(16), %2
    R4_V_CVT_F32_F16_E32 109, R_VSRC(109)
    R4_V_CVT_F32_F16_E64 110, R_VSRC(%3)
    R4_V_LSHRREV_B32_E32 111, R_IMM(16), %3
    R4_V_CVT_F32_F16_E32 111, R_VSRC(111)
    QUANT4_F32_FAST      %1, 108
%endmacro

; Online softmax in log2 domain + pack P_u8 [0..255] into v[102:103] + O *= alpha. (see k_gqa_splitkv_s1_i8.s)
%macro ONLINE_SOFTMAX_U8_RESCALE 1
    R4_V_DUAL_MAX_NUM_F32 110, R_VSRC(72), 73, 111, R_VSRC(74), 75
    R4_V_DUAL_MAX_NUM_F32 112, R_VSRC(76), 77, 113, R_VSRC(78), 79
    R4_V_DUAL_MAX_NUM_F32 110, R_VSRC(110), 111, 113, R_VSRC(112), 113
    R4_V_MAX_NUM_F32_E32 110, R_VSRC(110), 113
    R4_DS_BPERMUTE_B32   111, 4, 110
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 110, R_VSRC(110), 111

    R4_V_CMP_LT_F32_E32  R_VSRC(5), 110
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

    R4_V_MOV_B32_E32     104, 33
    R4_V_MOV_B32_E32     105, 33
    R4_V_DUAL_MUL_F32    72, R_VSRC(104), 72, 73, R_VSRC(105), 73
    R4_V_DUAL_MUL_F32    74, R_VSRC(104), 74, 75, R_VSRC(105), 75
    R4_V_DUAL_MUL_F32    76, R_VSRC(104), 76, 77, R_VSRC(105), 77
    R4_V_DUAL_MUL_F32    78, R_VSRC(104), 78, 79, R_VSRC(105), 79
%assign _pp 0
%rep 8
    R4_V_RNDNE_F32_E32   (72 + _pp), R_VSRC(72 + _pp)
%assign _pp (_pp + 1)
%endrep
    R4_V_CVT_PK_U8_F32   102, R_VSRC(72), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(73), 1, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(74), 2, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   102, R_VSRC(75), 3, R_VSRC(102)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(76), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(77), 1, R_VSRC(103)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(78), 2, R_VSRC(103)
    R4_V_CVT_PK_U8_F32   103, R_VSRC(79), 3, R_VSRC(103)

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

; Ping-pong 2x V_T_i8 @ P_u8 with per-dim scale_v_div255 and VOPD v_dual_fmac_f32
; Uses v[72:79], v[104:119], v[122:127]; preserves v[102:103], v[120:121], v[128:191].
%macro WMMA_PV_I8_PAIR_16 2             ; db0, db1
    R4_DS_LOAD_B64       104, 3, ((%1) * 256)
    R4_DS_LOAD_B64       106, 3, ((%2) * 256)
    R4_DS_LOAD_B128      116, 98, ((%1) * 64 + 0)
    R4_DS_LOAD_B128      122, 98, ((%1) * 64 + 16)
    R4_S_WAIT_DSCNT      3
    R4_V_WMMA_I32_16X16X16_I8_U8 72,  R_VSRC(104), R_VSRC(102), R_IMM(0)
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_I8_U8 108, R_VSRC(106), R_VSRC(102), R_IMM(0)
    R4_S_WAIT_DSCNT      0

%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _k), R_VSRC(72 + _k)
%assign _k (_k + 1)
%endrep
    R4_V_DUAL_FMAC_F32   (8 + (%1)*8 + 0), R_VSRC(116), 72, (8 + (%1)*8 + 1), R_VSRC(117), 73
    R4_V_DUAL_FMAC_F32   (8 + (%1)*8 + 2), R_VSRC(118), 74, (8 + (%1)*8 + 3), R_VSRC(119), 75
    R4_V_DUAL_FMAC_F32   (8 + (%1)*8 + 4), R_VSRC(122), 76, (8 + (%1)*8 + 5), R_VSRC(123), 77
    R4_V_DUAL_FMAC_F32   (8 + (%1)*8 + 6), R_VSRC(124), 78, (8 + (%1)*8 + 7), R_VSRC(125), 79

    R4_DS_LOAD_B128      116, 98, ((%2) * 64 + 0)
    R4_DS_LOAD_B128      122, 98, ((%2) * 64 + 16)
%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (108 + _k), R_VSRC(108 + _k)
%assign _k (_k + 1)
%endrep
    R4_S_WAIT_DSCNT      0
    R4_V_DUAL_FMAC_F32   (8 + (%2)*8 + 0), R_VSRC(116), 108, (8 + (%2)*8 + 1), R_VSRC(117), 109
    R4_V_DUAL_FMAC_F32   (8 + (%2)*8 + 2), R_VSRC(118), 110, (8 + (%2)*8 + 3), R_VSRC(119), 111
    R4_V_DUAL_FMAC_F32   (8 + (%2)*8 + 4), R_VSRC(122), 112, (8 + (%2)*8 + 5), R_VSRC(123), 113
    R4_V_DUAL_FMAC_F32   (8 + (%2)*8 + 6), R_VSRC(124), 114, (8 + (%2)*8 + 7), R_VSRC(125), 115
%endmacro

%macro ISSUE_KV_LOADS 0
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  (128 + _db * 4), 124, 8, (_db * 32)
%assign _db (_db + 1)
%endrep
%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  (160 + _db * 4), 124, 10, (_db * 32)
%assign _db (_db + 1)
%endrep
%endmacro

%macro TILE_ADDR_ISSUE 0
    R4_V_ADD_NC_U32_E32  124, 24, 1
    R4_V_CMP_LE_U32_E32  26, 124
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 124
    R4_S_AND_B32         28, S_VCC_LO, 31
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%nowrap
    R4_V_AND_B32_E32     124, 27, 124
%%nowrap:
    R4_V_LSHLREV_B32_E32 124, R_IMM(9), 124
    R4_V_ADD_NC_U32_E32  124, R_VSRC(124), 120

    R4_S_MOV_B32         22, R_IMM(1)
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
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_S_AND_SAVEEXEC_B32 31, 28
    ISSUE_KV_LOADS
    R4_S_MOV_B32         S_EXEC_LO, 31
%%issued:
%endmacro

RDNA4_KERNEL_DESC 256, 80, 4096, 192, 0, 0x80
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

    R4_S_MUL_I32         19, 21, 15
    R4_S_LSHL_B32        32, 18, R_IMM(8)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 121, R_IMM(4), 0
    R4_V_XOR_B32_E32     4, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    R4_S_MOV_B32_LIT     33, 0x437F0000             ; 255.0f
    R4_S_MOV_B32_LIT     34, 0x7FFFFFFF             ; f32 abs mask
    R4_S_MOV_B32_LIT     35, 0x7FFF7FFF             ; f16x2 abs mask
    R4_S_MOV_B32_LIT     36, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     38, 0x80808080             ; u8 -> i8 xor mask

    ; Quantize Q[16, 128] ONCE -> Q_i8 in v[80:95], v96 = amax_q / 127.0f (RAW)
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 121
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75
    R4_V_MOV_B32_E32     104, R_IMM(0)
    R4_V_MOV_B32_E32     73, R_VSRC(72)
    R4_S_MOV_B32         37, R_IMM(0)
.q_amax_lp:
    R4_GLOBAL_LOAD_B128  108, 73, 6, 0
    R4_GLOBAL_LOAD_B128  112, 73, 6, 16
    R4_S_WAIT_LOADCNT    0
%assign _j 0
%rep 8
    R4_V_AND_B32_E32     105, 34, (108 + _j)
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
%assign _j (_j + 1)
%endrep
    R4_V_ADD_NC_U32_E32  73, R_IMM(64), 73
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(8)
    R4_S_CBRANCH_SCC1    .q_amax_lp

    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105

    R4_V_MUL_F32_LIT     96, 0x3A839B24, 104        ; (amax_q/127) * log2(e)/sqrt(128)
    R4_V_RCP_F32_E32     122, R_VSRC(104)
    R4_V_MUL_F32_E32     122, 36, 122
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 122, R_IMM(0), 122
    R4_V_MOV_B32_E32     123, R_VSRC(122)

%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  108, 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (_db * 64 + 16)
    R4_S_WAIT_LOADCNT    0
    QUANT4_F32_FAST      (80 + _db * 2 + 0), 108
    QUANT4_F32_FAST      (80 + _db * 2 + 1), 112
%assign _db (_db + 1)
%endrep

    ; Precompute LDS offsets & 4x4 byte DPP transpose selectors (v99, v100):
    ;   v7   = half * 8
    ;   v120 = half * 16
    ;   v2   = half * 128 + d_in_4 * 16 + t_grp * 4 (V_T_i8 4x4 DPP ds_store_b32 base)
    ;   v3   = m * 16 + half * 8                    (V_T_i8 ds_load_b64 base)
    ;   v97  = LDS_K_SCALE + half * 32
    ;   v98  = LDS_V_SCALE + half * 32
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 121
    R4_V_LSHLREV_B32_E32 120, R_IMM(4), 121
    R4_V_AND_B32_E32     106, R_IMM(1), 1
    R4_V_LSHRREV_B32_E32 107, R_IMM(1), 1
    R4_V_AND_B32_E32     107, R_IMM(1), 107
    R4_V_LSHLREV_B32_E32 106, R_IMM(1), 106
    R4_V_OR_B32_E32      106, R_VSRC(106), 107
    R4_V_LSHLREV_B32_E32 106, R_IMM(4), 106
    R4_V_AND_B32_E32     107, R_IMM(12), 1
    R4_V_LSHLREV_B32_E32 2, R_IMM(7), 121
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 106
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 107
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7
    R4_V_LSHLREV_B32_E32 97, R_IMM(5), 121
    R4_V_MOV_B32_LIT     104, LDS_V_SCALE
    R4_V_ADD_NC_U32_E32  98, R_VSRC(97), 104
    R4_V_MOV_B32_LIT     104, LDS_K_SCALE
    R4_V_ADD_NC_U32_E32  97, R_VSRC(97), 104

    R4_V_AND_B32_E32     106, R_IMM(1), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 106
    R4_V_MOV_B32_LIT     99,  0x05010400
    R4_V_MOV_B32_LIT     107, 0x03070206
    R4_V_CNDMASK_B32_E32 99,  R_VSRC(107), 99       ; v99 = v_sel1
    R4_V_AND_B32_E32     106, R_IMM(2), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 106
    R4_V_MOV_B32_LIT     100, 0x05040100
    R4_V_MOV_B32_LIT     107, 0x03020706
    R4_V_CNDMASK_B32_E32 100, R_VSRC(107), 100      ; v100 = v_sel2

%assign _r 8
%rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
    R4_V_MOV_B32_LIT     5, 0xF1000000
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 4095
    R4_S_MOV_B32_LIT     29, 0xF1000000
    R4_S_MOV_B32         30, R_IMM(1)

    TILE_ADDR_ISSUE
.tile_loop:
    ; Wait for all 8 K_f16 loads (v[128:159]); keep all 8 V_f16 loads in flight
    R4_S_WAIT_LOADCNT    SAFE_CNT(8)

    ; 1. Packed FP16 amax_k[m] across 64 fp16 (32 regs) -> 68 insts total
    R4_V_AND_B32_E32     104, 35, 128
    R4_V_AND_B32_E32     105, 35, 129
%assign _r 130
%rep 15
    R4_V_AND_B32_E32     106, 35, (_r + 0)
    R4_V_AND_B32_E32     107, 35, (_r + 1)
    R4_V_PK_MAX_NUM_F16  104, R_VSRC(104), R_VSRC(106)
    R4_V_PK_MAX_NUM_F16  105, R_VSRC(105), R_VSRC(107)
%assign _r (_r + 2)
%endrep
    R4_V_PK_MAX_NUM_F16  104, R_VSRC(104), R_VSRC(105)
    R4_V_CVT_F32_F16_E32 105, R_VSRC(104)
    R4_V_LSHRREV_B32_E32 104, R_IMM(16), 104
    R4_V_CVT_F32_F16_E32 104, R_VSRC(104)
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105      ; v104 = amax_k[m]

    R4_V_MUL_F32_LIT     105, 0x3C010204, 104
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 121
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_LSHLREV_B32_E32 106, R_IMM(2), 1
    R4_DS_STORE_B32      106, 105, LDS_K_SCALE
    R4_S_MOV_B32         S_EXEC_LO, 31

    R4_V_RCP_F32_E32     122, R_VSRC(104)
    R4_V_MUL_F32_E32     122, 36, 122
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 122, R_IMM(0), 122
    R4_V_MOV_B32_E32     123, R_VSRC(122)

    ; 2. Quantize K_f16 in-register via QUANT4_F16_FAST & fire 8x INT8 WMMA
%assign _db 0
%rep 8
    QUANT4_F16_FAST      106, (128 + _db * 4 + 0), (128 + _db * 4 + 1)
    QUANT4_F16_FAST      107, (128 + _db * 4 + 2), (128 + _db * 4 + 3)
%if _db == 0
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(80), R_IMM(0)
%else
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(80 + _db * 2), R_VSRC(72)
%endif
%assign _db (_db + 1)
%endrep

    ; Convert S_i32 -> S_f32 (RAW unscaled) with overlapped VOPD
    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B128      108, 97, 0
    R4_DS_LOAD_B128      112, 97, 16
    R4_V_MOV_B32_E32     106, R_VSRC(96)
    R4_V_MOV_B32_E32     107, R_VSRC(96)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(106), (72 + 2*_r), (73 + 2*_r), R_VSRC(107), (73 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(108 + 2*_r), (72 + 2*_r), (73 + 2*_r), R_VSRC(109 + 2*_r), (73 + 2*_r)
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
    ONLINE_SOFTMAX_U8_RESCALE .skip_resc

    ; 3. Wait for V_f16 (v[160:191]) -> per-dim quant -> LDS_VT_I8 + LDS_V_SCALE
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 100, R_IMM(7), 121
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 1        ; half*128 + m (LDS_VT_I8)
    R4_V_MOV_B32_E32     101, R_VSRC(98)            ; LDS_V_SCALE + half*32
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; m == 0?
    R4_S_MOV_B32         43, S_VCC_LO
    R4_S_MOV_B32         42, R_IMM(0)               ; db = 0..7
.vq_db_lp:
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC0    .vq_chk1
    R4_V_MOV_B32_E32     112, R_VSRC(160)
    R4_V_MOV_B32_E32     113, R_VSRC(161)
    R4_V_MOV_B32_E32     114, R_VSRC(162)
    R4_V_MOV_B32_E32     115, R_VSRC(163)
    R4_S_BRANCH          .vq_have4
.vq_chk1:
    R4_S_CMP_EQ_U32      42, R_IMM(1)
    R4_S_CBRANCH_SCC0    .vq_chk2
    R4_V_MOV_B32_E32     112, R_VSRC(164)
    R4_V_MOV_B32_E32     113, R_VSRC(165)
    R4_V_MOV_B32_E32     114, R_VSRC(166)
    R4_V_MOV_B32_E32     115, R_VSRC(167)
    R4_S_BRANCH          .vq_have4
.vq_chk2:
    R4_S_CMP_EQ_U32      42, R_IMM(2)
    R4_S_CBRANCH_SCC0    .vq_chk3
    R4_V_MOV_B32_E32     112, R_VSRC(168)
    R4_V_MOV_B32_E32     113, R_VSRC(169)
    R4_V_MOV_B32_E32     114, R_VSRC(170)
    R4_V_MOV_B32_E32     115, R_VSRC(171)
    R4_S_BRANCH          .vq_have4
.vq_chk3:
    R4_S_CMP_EQ_U32      42, R_IMM(3)
    R4_S_CBRANCH_SCC0    .vq_chk4
    R4_V_MOV_B32_E32     112, R_VSRC(172)
    R4_V_MOV_B32_E32     113, R_VSRC(173)
    R4_V_MOV_B32_E32     114, R_VSRC(174)
    R4_V_MOV_B32_E32     115, R_VSRC(175)
    R4_S_BRANCH          .vq_have4
.vq_chk4:
    R4_S_CMP_EQ_U32      42, R_IMM(4)
    R4_S_CBRANCH_SCC0    .vq_chk5
    R4_V_MOV_B32_E32     112, R_VSRC(176)
    R4_V_MOV_B32_E32     113, R_VSRC(177)
    R4_V_MOV_B32_E32     114, R_VSRC(178)
    R4_V_MOV_B32_E32     115, R_VSRC(179)
    R4_S_BRANCH          .vq_have4
.vq_chk5:
    R4_S_CMP_EQ_U32      42, R_IMM(5)
    R4_S_CBRANCH_SCC0    .vq_chk6
    R4_V_MOV_B32_E32     112, R_VSRC(180)
    R4_V_MOV_B32_E32     113, R_VSRC(181)
    R4_V_MOV_B32_E32     114, R_VSRC(182)
    R4_V_MOV_B32_E32     115, R_VSRC(183)
    R4_S_BRANCH          .vq_have4
.vq_chk6:
    R4_S_CMP_EQ_U32      42, R_IMM(6)
    R4_S_CBRANCH_SCC0    .vq_chk7
    R4_V_MOV_B32_E32     112, R_VSRC(184)
    R4_V_MOV_B32_E32     113, R_VSRC(185)
    R4_V_MOV_B32_E32     114, R_VSRC(186)
    R4_V_MOV_B32_E32     115, R_VSRC(187)
    R4_S_BRANCH          .vq_have4
.vq_chk7:
    R4_V_MOV_B32_E32     112, R_VSRC(188)
    R4_V_MOV_B32_E32     113, R_VSRC(189)
    R4_V_MOV_B32_E32     114, R_VSRC(190)
    R4_V_MOV_B32_E32     115, R_VSRC(191)
.vq_have4:
%assign _k 0
%rep 4
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 0), R_VSRC(112 + _k)
    R4_V_LSHRREV_B32_E32 117, R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (104 + _k * 2 + 1), R_VSRC(117)
%assign _k (_k + 1)
%endrep
%assign _d 0
%rep 8
    R4_V_AND_B32_E32     112, 34, (104 + _d)
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x00B1
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x004E
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0164
    R4_V_MAX_NUM_F32_DPP 112, 112, 112, 0x0168
    R4_V_MUL_F32_LIT     113, 0x38018388, 112
    R4_S_AND_SAVEEXEC_B32 31, 43
    R4_DS_STORE_B32      101, 113, (_d * 4)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_RCP_F32_E32     114, R_VSRC(112)
    R4_V_MUL_F32_E32     114, 36, 114
    R4_V_CMP_LT_F32_E32  R_IMM(0), 112
    R4_V_CNDMASK_B32_E32 114, R_IMM(0), 114
    R4_V_MUL_F32_E32     115, R_VSRC(104 + _d), 114
    R4_V_ADD_F32_LIT     115, 0x43007F00, 115
    R4_V_CVT_PK_U8_F32   115, R_VSRC(115), 0, R_IMM(0)
    R4_V_XOR_B32_E32     115, 38, 115
    R4_DS_STORE_B8       100, 115, (_d * 16)
%assign _d (_d + 1)
%endrep
    R4_V_MOV_B32_LIT     116, 256
    R4_V_ADD_NC_U32_E32  100, R_VSRC(100), 116
    R4_V_ADD_NC_U32_E32  101, R_IMM(64), 101
    R4_S_ADD_CO_U32      42, 42, R_IMM(1)
    R4_S_CMP_LT_U32      42, R_IMM(8)
    R4_S_CBRANCH_SCC1    .vq_db_lp
    R4_S_WAIT_DSCNT      0

    ; Prefetch next tile's K/V behind this tile's 8x V_T_i8 @ P_u8 WMMA
    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      23, 24
    R4_S_CBRANCH_SCC0    .no_next
    TILE_ADDR_ISSUE
.no_next:
    WMMA_PV_I8_PAIR_16   0, 1
    WMMA_PV_I8_PAIR_16   2, 3
    WMMA_PV_I8_PAIR_16   4, 5
    WMMA_PV_I8_PAIR_16   6, 7

    R4_S_CMP_GE_U32      23, 24
    R4_S_CBRANCH_SCC1    .tile_loop

    ; Single-split finalize (finalize == 1): normalize, sigmoid-gate, inline Q8_1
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
    R4_V_LSHLREV_B32_E32 119, R_IMM(5), 121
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
    R4_V_MUL_F32_LIT     114, 0x40FAEEC8, 5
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
