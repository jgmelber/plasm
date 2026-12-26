; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/exl3_isa.inc - Extra RDNA2 (gfx1030) ISA Encodings for EXL3
; Include after rdna2_gfx1030.inc. Checked by cdna4_verify.py --mcpu gfx1030.
; ============================================================================

; VOP3: v_alignbit_b32 vdst, src0, src1, src2 (op=0x14E)
%macro R4_V_ALIGNBIT_B32 4
    dd (0xD54E0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3: v_sad_u8 vdst, src0, src1, src2 (op=0x15A)
%macro R4_V_SAD_U8 4
    dd (0xD55A0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3: v_sad_hi_u8 vdst, src0, src1, src2 (op=0x15B)
%macro R4_V_SAD_HI_U8 4
    dd (0xD55B0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P: v_pk_fma_f16 vdst, src0, src1, src2 (op=0x0E, op_sel_hi=[1,1,1])
%macro R4_V_PK_FMA_F16 4
    dd (0xCC0E4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P: v_dot2_f32_f16 vdst, src0, src1, src2 (op=0x13, op_sel_hi=[1,1,1])
%macro R4_V_DOT2_F32_F16 4
    dd (0xCC134000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP1: v_cvt_f16_f32_e32 vdst, src0 (op=0x0A)
%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

; VOP2: v_cvt_pk_rtz_f16_f32_e32 vdst, src0, vsrc1 (op=0x2F)
%macro R4_V_CVT_PK_RTZ_F16_F32_E32 3
    dd ((0x2F << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; DS: ds_store_b64 vaddr, vdata, offset16
%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; DS: ds_load_b64 vdst, vaddr, offset16
%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; GLOBAL: global_store_dwordx2 vaddr, vdata, saddr, offset
%macro R4_GLOBAL_STORE_B64 4
    _GFX1030_GLOBAL 0xDC748000, 2, 1, %2, %1, %3, %4
%endmacro

; SOP2: s_mul_hi_u32 sdst, ssrc0, ssrc1
%macro R4_S_MUL_HI_U32 3
    dd (0x9A800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

; SOPC: s_bitcmp1_b32 ssrc0, ssrc1 -> scc = ((ssrc0 >> (ssrc1 & 31)) & 1)
%macro R4_S_BITCMP1_B32 2
    dd (0xBF0D0000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

; SOP1: s_ff1_i32_b32 sdst, ssrc0
%macro R4_S_CTZ_I32_B32 2
    dd (0xBE801300 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

; VOP2: v_mul_u32_u24_e32 vdst, src0, vsrc1 (op=0x0B)
%macro R4_V_MUL_U32_U24_E32 3
    dd ((0x0B << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3: v_lshl_or_b32 vdst, src0, src1, src2 (op=0x36F)
%macro R4_V_LSHL_OR_B32 4
    dd (0xD76F0000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; VOP3P: v_pk_add_f16 vdst, src0, src1 (op=0x0F, op_sel_hi=[1,1])
%macro R4_V_PK_ADD_F16 3
    dd (0xCC0F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

; DS: ds_load_b128 vdst, vaddr, offset16
%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_I8 4
    %error "R4_V_WMMA_I32_16X16X16_I8: not available on gfx1030 (no WMMA)"
%endmacro

; VOP2 DPP: v_max_f32_dpp vdst, vsrc0, vsrc1, dpp_ctrl16 (op=0x10)
%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x200000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro
