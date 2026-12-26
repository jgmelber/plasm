; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; arch/gfx1201/engines/muse_glimmer/kernels/k_gqa_wmma_pf_i8.asm
; Pure-NASM RDNA4 (gfx1201) 8-Wave Cooperative INT8-WMMA Flash-GQA Prefill SDPA
; (32 Q / 2 KV = 16 Q heads per KV head, HD=128, F16 KV cache)
; + SWA-2048 Ring / Global Full Causal + Sigmoid Output Gate + inline Q8_1
;
; Opt-in INT8 WMMA path (--wmma-i8 / PLASM_WMMA_I8=1):
;   - Packed FP16 amax (v_and 0x7FFF7FFF + v_pk_max_num_f16) + 13-inst QUANT4_F16_FAST
;   - 256-thread cooperative per-dimension V quant + transpose (0-way bank conflicts,
;     stride 264 B LDS_V_F16 -> stride 24 B LDS_VT_I8, matches baseline KLD ~0.00075)
;   - 100% causally exact & batch-invariant on ALL cooperative tiles
;   - Ping-pong WMMA_PV_I8_PAIR_FAST with VOPD v_dual_fmac_f32 and wave-uniform O*=alpha skip
;   - Exact same 56B kernarg ABI, launch grid, and epilogue as k_gqa_wmma_pf.asm
;
; Launch: block_x = 256, grid_x = ((B + 7) >> 3) * 2 * 256, lds_bytes = 16384
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_WMMA_I32_16X16X16_I8_U8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x38000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_PK_MAX_NUM_F16 3
    dd (0xCC1C4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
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

; Cooperative LDS map (10,112 B total, disjoint K_i8 / V_F16 / V_T_i8):
%define LDS_VT_I8       0               ; 128 * 24 = 3,072 B (0 bank conflicts)
%define LDS_V_SCALE     3072            ; 128 * 4  =   512 B (scale_v_div255)
%define LDS_K_I8        3584            ; 16 * 136 = 2,176 B (0 bank conflicts)
%define LDS_K_SCALE     5760            ; 16 * 4   =    64 B
%define LDS_V_F16       5888            ; 16 * 264 = 4,224 B (0 bank conflicts)

; Fast 7-inst FP32x4 -> i8x4 using inv_s in v124/v125 and s37 = 0x80808080.
%macro QUANT4_F32_FAST 2                ; dst, f32_base (even)
    R4_V_DUAL_FMAAK_F32  (%2 + 0), R_VSRC(124), (%2 + 0), (%2 + 1), R_VSRC(125), (%2 + 1), 0x43007F00
    R4_V_DUAL_FMAAK_F32  (%2 + 2), R_VSRC(124), (%2 + 2), (%2 + 3), R_VSRC(125), (%2 + 3), 0x43007F00
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 0), 0, R_IMM(0)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 1), 1, R_VSRC(%1)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 2), 2, R_VSRC(%1)
    R4_V_CVT_PK_U8_F32   %1, R_VSRC(%2 + 3), 3, R_VSRC(%1)
    R4_V_XOR_B32_E32     %1, 37, %1
%endmacro

; Fast 13-inst FP16x4 -> i8x4 using v[104:107] scratch, inv_s in v124/v125, s37 = 0x80808080.
%macro QUANT4_F16_FAST 3                ; dst, f16_reg0, f16_reg1
    R4_V_CVT_F32_F16_E32 104, R_VSRC(%2)
    R4_V_LSHRREV_B32_E32 105, R_IMM(16), %2
    R4_V_CVT_F32_F16_E32 105, R_VSRC(105)
    R4_V_CVT_F32_F16_E32 106, R_VSRC(%3)
    R4_V_LSHRREV_B32_E32 107, R_IMM(16), %3
    R4_V_CVT_F32_F16_E32 107, R_VSRC(107)
    QUANT4_F32_FAST      %1, 104
%endmacro

; Online softmax in log2 domain + pack P_u8 [0..255] into v[102:103] + O *= alpha. (see k_gqa_splitkv_s1_i8.s)
; Preserves v[120:123] (in-flight V_f16 in coop).
%macro ONLINE_SOFTMAX_U8_RESCALE 1
    R4_V_DUAL_MAX_NUM_F32 104, R_VSRC(72), 73, 105, R_VSRC(74), 75
    R4_V_DUAL_MAX_NUM_F32 106, R_VSRC(76), 77, 107, R_VSRC(78), 79
    R4_V_DUAL_MAX_NUM_F32 104, R_VSRC(104), 105, 107, R_VSRC(106), 107
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 107
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105

    R4_V_CMP_LT_F32_E32  R_VSRC(5), 104
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_MAX_NUM_F32_E32 108, R_VSRC(5), 104        ; m_new (even)
    R4_V_SUB_F32_E32     116, R_VSRC(5), 108
    R4_V_EXP_F32_E32     116, R_VSRC(116)           ; alpha (even)
    R4_V_MOV_B32_E32     5, R_VSRC(108)
    R4_V_MOV_B32_E32     109, R_VSRC(108)           ; m_new (odd)

%assign _r 0
%rep 4
    R4_V_DUAL_SUB_F32    (72 + 2*_r), R_VSRC(72 + 2*_r), 108, (73 + 2*_r), R_VSRC(73 + 2*_r), 109
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 8
    R4_V_EXP_F32_E32     (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep

    R4_V_DUAL_ADD_F32    104, R_VSRC(72), 73, 105, R_VSRC(74), 75
    R4_V_DUAL_ADD_F32    106, R_VSRC(76), 77, 107, R_VSRC(78), 79
    R4_V_DUAL_ADD_F32    104, R_VSRC(104), 105, 107, R_VSRC(106), 107
    R4_V_ADD_F32_E32     104, R_VSRC(104), 107
    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     104, R_VSRC(104), 105
    R4_V_FMAC_F32_E32    104, R_VSRC(6), 116
    R4_V_MOV_B32_E32     6, R_VSRC(104)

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
%macro WMMA_PV_I8_PAIR_FAST 5           ; o_db0, o_db1, lds_db0, lds_db1, db_stride
    R4_DS_LOAD_B64       104, 3, ((%3) * (%5))
    R4_DS_LOAD_B64       106, 3, ((%4) * (%5))
    R4_DS_LOAD_B128      116, 98, ((%3) * 64 + 0)
    R4_DS_LOAD_B128      120, 98, ((%3) * 64 + 16)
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
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + (%1)*8 + 2*_k), R_VSRC(116 + 2*_k), (72 + 2*_k), (8 + (%1)*8 + 2*_k + 1), R_VSRC(117 + 2*_k), (73 + 2*_k)
%assign _k (_k + 1)
%endrep

    R4_DS_LOAD_B128      116, 98, ((%4) * 64 + 0)
    R4_DS_LOAD_B128      120, 98, ((%4) * 64 + 16)
%assign _k 0
%rep 8
    R4_V_CVT_F32_I32_E32 (108 + _k), R_VSRC(108 + _k)
%assign _k (_k + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _k 0
%rep 4
    R4_V_DUAL_FMAC_F32   (8 + (%2)*8 + 2*_k), R_VSRC(116 + 2*_k), (108 + 2*_k), (8 + (%2)*8 + 2*_k + 1), R_VSRC(117 + 2*_k), (109 + 2*_k)
%assign _k (_k + 1)
%endrep
%endmacro

RDNA4_KERNEL_DESC 256, 56, 16384, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B32        38, 0, 48
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        39, 2, R_IMM(1)
    R4_S_LSHL_B32        39, 39, R_IMM(3)
    R4_S_AND_B32         18, 2, R_IMM(1)

    R4_V_LSHRREV_B32_E32 112, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 17, 112
    R4_S_ADD_CO_U32      16, 39, 17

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

    R4_S_MOV_B32         46, 40                     ; s46 = pos_min_wg = p0
    R4_S_MOV_B32         28, 54                     ; s28 = pos_max_wg = p7
    R4_S_MOV_B32         40, R_IMM(1)
    R4_S_BRANCH          .coop_chk_done
.not_coop:
    R4_S_MOV_B32         40, R_IMM(0)
.coop_chk_done:

    R4_S_CMP_LT_U32      16, 38
    R4_S_CBRANCH_SCC1    .row_in_bounds
    R4_S_ENDPGM
.row_in_bounds:

    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     19, 5120
    R4_S_MUL_I32         19, 16, 19
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MOV_B32_LIT     19, 34816
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHL_B32        32, 18, R_IMM(13)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     19, 18432
    R4_S_ADD_CO_U32      22, 6, 19
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

    R4_S_MUL_I32         19, 21, 15
    R4_S_LSHL_B32        32, 18, R_IMM(8)
    R4_S_ADD_CO_U32      19, 19, 32
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_AND_B32_E32     112, R_IMM(31), 0
    R4_V_AND_B32_E32     1, R_IMM(15), 112
    R4_V_LSHRREV_B32_E32 74, R_IMM(4), 112
    R4_V_XOR_B32_E32     4, R_IMM(16), 112
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    R4_S_MOV_B32_LIT     33, 0x437F0000             ; 255.0f
    R4_S_MOV_B32_LIT     34, 0x7FFFFFFF             ; f32 abs mask
    R4_S_MOV_B32_LIT     35, 0x7FFF7FFF             ; f16x2 abs mask
    R4_S_MOV_B32_LIT     36, 0x42FE0000             ; +127.0f
    R4_S_MOV_B32_LIT     37, 0x80808080             ; u8 -> i8 xor mask

    ; Quantize Q[16, 128] ONCE -> Q_i8 in v[80:95], v96 = amax_q/127 * log2(e)/sqrt(128)
    R4_V_LSHLREV_B32_E32 72, R_IMM(9), 1
    R4_V_LSHLREV_B32_E32 75, R_IMM(5), 74
    R4_V_ADD_NC_U32_E32  72, R_VSRC(72), 75
    R4_V_MOV_B32_E32     104, R_IMM(0)

%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  108, 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (_db * 64 + 16)
    R4_S_WAIT_LOADCNT    0
%assign _j 0
%rep 8
    R4_V_AND_B32_E32     105, 34, (108 + _j)
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105
%assign _j (_j + 1)
%endrep
%assign _db (_db + 1)
%endrep

    R4_DS_BPERMUTE_B32   105, 4, 104
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 104, R_VSRC(104), 105

    R4_V_MUL_F32_LIT     96, 0x3A839B24, 104
    R4_V_RCP_F32_E32     124, R_VSRC(104)
    R4_V_MUL_F32_E32     124, 36, 124
    R4_V_CMP_LT_F32_E32  R_IMM(0), 104
    R4_V_CNDMASK_B32_E32 124, R_IMM(0), 124
    R4_V_MOV_B32_E32     125, R_VSRC(124)

%assign _db 0
%rep 8
    R4_GLOBAL_LOAD_B128  108, 72, 6, (_db * 64 + 0)
    R4_GLOBAL_LOAD_B128  112, 72, 6, (_db * 64 + 16)
    R4_S_WAIT_LOADCNT    0
    QUANT4_F32_FAST      (80 + _db * 2 + 0), 108
    QUANT4_F32_FAST      (80 + _db * 2 + 1), 112
%assign _db (_db + 1)
%endrep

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
    R4_S_MOV_B32         30, R_IMM(1)

    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fallback_path

    ; =========================================================================
    ; FAST 8-WAVE COOPERATIVE INT8-WMMA PATH (strictly interior tiles only so
    ; per-dim amax_v never sees masked tokens -> 100% batch-invariant N=1..16)
    ; =========================================================================
    R4_S_MOV_B32         47, R_IMM(0)               ; s47 = coop_start
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_enter
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      28, 19
    R4_S_CBRANCH_SCC0    .coop_enter
    R4_S_MOV_B32_LIT     19, 2032
    R4_S_SUB_CO_U32      47, 28, 19
    R4_S_LSHR_B32        47, 47, R_IMM(4)
    R4_S_LSHL_B32        47, 47, R_IMM(4)
    R4_S_LSHR_B32        24, 26, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_SUB_CO_U32      48, 47, R_IMM(1)
    R4_S_CMP_GE_U32      48, 24
    R4_S_CBRANCH_SCC1    .fb_setup
.swa_left_done:
    R4_S_BARRIER

.coop_enter:
    R4_S_MOV_B32         24, 47
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      46, 19
    R4_S_CBRANCH_SCC0    .fb_from_coop

    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112         ; half

    R4_S_MOV_B32_LIT     19, 136
    R4_V_MUL_LO_U32      2, 19, R_VSRC(1)
    R4_V_LSHLREV_B32_E32 113, R_IMM(3), 112         ; half * 8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 113
    R4_V_MOV_B32_LIT     114, LDS_K_I8
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 114          ; v2

    R4_V_MUL_LO_U32      3, R_IMM(24), R_VSRC(1)
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 113          ; v3 (LDS_VT_I8 = 0)

    R4_V_LSHLREV_B32_E32 97, R_IMM(5), 112
    R4_V_MOV_B32_LIT     114, LDS_V_SCALE
    R4_V_ADD_NC_U32_E32  98, R_VSRC(97), 114        ; v98 = LDS_V_SCALE + half*32
    R4_V_MOV_B32_LIT     114, LDS_K_SCALE
    R4_V_ADD_NC_U32_E32  97, R_VSRC(97), 114        ; v97 = LDS_K_SCALE + half*32

    R4_V_LSHRREV_B32_E32 113, R_IMM(4), 0           ; pos_t
    R4_V_AND_B32_E32     114, R_IMM(15), 0          ; col_t
    R4_V_MUL_LO_U32      7, 19, R_VSRC(113)
    R4_V_LSHLREV_B32_E32 115, R_IMM(3), 114
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115
    R4_V_MOV_B32_LIT     115, LDS_K_I8
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 115          ; v7 = LDS_K_I8 + pos_t*136 + col_t*8

    R4_S_MOV_B32_LIT     19, 264
    R4_V_MUL_LO_U32      99, 19, R_VSRC(113)
    R4_V_LSHLREV_B32_E32 115, R_IMM(4), 114
    R4_V_ADD_NC_U32_E32  99, R_VSRC(99), 115
    R4_V_MOV_B32_LIT     115, LDS_V_F16
    R4_V_ADD_NC_U32_E32  99, R_VSRC(99), 115        ; v99 = LDS_V_F16 + pos_t*264 + col_t*16

.coop_loop:
    ; 1. Coalesced full-tile K_f16 (v[112:115]) + overlapped V_f16 (v[120:123]) loads
    R4_V_LSHRREV_B32_E32 118, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  118, 24, 118
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .coop_nowrap
    R4_V_AND_B32_E32     118, 27, 118
.coop_nowrap:
    R4_V_LSHLREV_B32_E32 118, R_IMM(9), 118
    R4_V_AND_B32_E32     119, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 119, R_IMM(4), 119
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119

    R4_GLOBAL_LOAD_B128  112, 118, 8,  0
    R4_GLOBAL_LOAD_B128  120, 118, 10, 0

.coop_k_quant:
    ; Wait for K_f16 (V_f16 remains in flight in v[120:123])
    R4_S_WAIT_LOADCNT    1
    R4_V_AND_B32_E32     104, 35, 112
    R4_V_AND_B32_E32     105, 35, 113
    R4_V_AND_B32_E32     106, 35, 114
    R4_V_AND_B32_E32     107, 35, 115
    R4_V_PK_MAX_NUM_F16  104, R_VSRC(104), R_VSRC(105)
    R4_V_PK_MAX_NUM_F16  106, R_VSRC(106), R_VSRC(107)
    R4_V_PK_MAX_NUM_F16  104, R_VSRC(104), R_VSRC(106)
    R4_V_CVT_F32_F16_E32 105, R_VSRC(104)
    R4_V_LSHRREV_B32_E32 104, R_IMM(16), 104
    R4_V_CVT_F32_F16_E32 104, R_VSRC(104)
    R4_V_MAX_NUM_F32_E32 108, R_VSRC(104), 105
    R4_V_MAX_NUM_F32_DPP 108, 108, 108, 0x00B1
    R4_V_MAX_NUM_F32_DPP 108, 108, 108, 0x004E
    R4_V_MAX_NUM_F32_DPP 108, 108, 108, 0x0164
    R4_V_MAX_NUM_F32_DPP 108, 108, 108, 0x0168      ; amax_k[pos_t]

    R4_V_MUL_F32_LIT     109, 0x3C010204, 108       ; scale_k
    R4_V_RCP_F32_E32     124, R_VSRC(108)
    R4_V_MUL_F32_E32     124, 36, 124
    R4_V_CMP_LT_F32_E32  R_IMM(0), 108
    R4_V_CNDMASK_B32_E32 124, R_IMM(0), 124
    R4_V_MOV_B32_E32     125, R_VSRC(124)

    QUANT4_F16_FAST      116, 112, 113
    QUANT4_F16_FAST      117, 114, 115
    R4_DS_STORE_B64      7, 116, 0

    R4_V_AND_B32_E32     110, R_IMM(15), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 110
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_V_LSHRREV_B32_E32 110, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 110, R_IMM(2), 110
    R4_DS_STORE_B32      110, 109, LDS_K_SCALE
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 3. S_i32 = K_i8 @ Q_i8^T (8x INT8 WMMA; overlap scale_k load with 8th WMMA)
    R4_DS_LOAD_B64       104, 2, 0
    R4_DS_LOAD_B64       106, 2, 16
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(80), R_IMM(0)
    R4_DS_LOAD_B64       104, 2, 32
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(82), R_VSRC(72)
    R4_DS_LOAD_B64       106, 2, 48
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(84), R_VSRC(72)
    R4_DS_LOAD_B64       104, 2, 64
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(86), R_VSRC(72)
    R4_DS_LOAD_B64       106, 2, 80
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(88), R_VSRC(72)
    R4_DS_LOAD_B64       104, 2, 96
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(90), R_VSRC(72)
    R4_DS_LOAD_B64       106, 2, 112
    R4_S_WAIT_DSCNT      1
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(104), R_VSRC(92), R_VSRC(72)
    R4_DS_LOAD_B128      108, 97, 0
    R4_DS_LOAD_B128      112, 97, 16
    R4_S_WAIT_DSCNT      2
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(106), R_VSRC(94), R_VSRC(72)

    R4_V_MOV_B32_E32     104, R_VSRC(96)
    R4_V_MOV_B32_E32     105, R_VSRC(96)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(104), (72 + 2*_r), (73 + 2*_r), R_VSRC(105), (73 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(108 + 2*_r), (72 + 2*_r), (73 + 2*_r), R_VSRC(109 + 2*_r), (73 + 2*_r)
%assign _r (_r + 1)
%endrep

.coop_softmax:
    ONLINE_SOFTMAX_U8_RESCALE .coop_skip_resc

.coop_v_quant:
    ; 4. Stage raw V_f16 -> LDS_V_F16 (stride 264 B, 0-way bank conflicts)
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B64      99, 120, 0
    R4_DS_STORE_B64      99, 122, 8
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 5. 256-thread parallel per-dim V quant + transpose -> LDS_VT_I8 + LDS_V_SCALE
    R4_V_LSHRREV_B32_E32 100, R_IMM(2), 0           ; d_pair (0..63)
    R4_V_AND_B32_E32     101, R_IMM(3), 0           ; t_grp (0..3)
    R4_S_MOV_B32_LIT     19, 1056                   ; 4 * 264
    R4_V_MUL_LO_U32      118, 19, R_VSRC(101)
    R4_V_LSHLREV_B32_E32 119, R_IMM(2), 100
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_V_MOV_B32_LIT     119, LDS_V_F16
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119

    R4_DS_LOAD_B32       112, 118, 0
    R4_DS_LOAD_B32       113, 118, 264
    R4_DS_LOAD_B32       114, 118, 528
    R4_DS_LOAD_B32       115, 118, 792
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     104, 35, 112
    R4_V_AND_B32_E32     105, 35, 113
    R4_V_AND_B32_E32     106, 35, 114
    R4_V_AND_B32_E32     107, 35, 115
    R4_V_PK_MAX_NUM_F16  104, R_VSRC(104), R_VSRC(105)
    R4_V_PK_MAX_NUM_F16  106, R_VSRC(106), R_VSRC(107)
    R4_V_PK_MAX_NUM_F16  104, R_VSRC(104), R_VSRC(106)
    R4_V_CVT_F32_F16_E32 108, R_VSRC(104)
    R4_V_LSHRREV_B32_E32 109, R_IMM(16), 104
    R4_V_CVT_F32_F16_E32 109, R_VSRC(109)
    R4_V_MAX_NUM_F32_DPP 108, 108, 108, 0x00B1
    R4_V_MAX_NUM_F32_DPP 108, 108, 108, 0x004E      ; amax[2*d_pair]
    R4_V_MAX_NUM_F32_DPP 109, 109, 109, 0x00B1
    R4_V_MAX_NUM_F32_DPP 109, 109, 109, 0x004E      ; amax[2*d_pair+1]

%assign _k 0
%rep 4
    R4_V_CVT_F32_F16_E32 (104 + _k), R_VSRC(112 + _k)
    R4_V_LSHRREV_B32_E32 (120 + _k), R_IMM(16), (112 + _k)
    R4_V_CVT_F32_F16_E32 (120 + _k), R_VSRC(120 + _k)
%assign _k (_k + 1)
%endrep

    R4_V_RCP_F32_E32     124, R_VSRC(108)
    R4_V_MUL_F32_E32     124, 36, 124
    R4_V_CMP_LT_F32_E32  R_IMM(0), 108
    R4_V_CNDMASK_B32_E32 124, R_IMM(0), 124
    R4_V_MOV_B32_E32     125, R_VSRC(124)
    QUANT4_F32_FAST      116, 104

    R4_V_RCP_F32_E32     124, R_VSRC(109)
    R4_V_MUL_F32_E32     124, 36, 124
    R4_V_CMP_LT_F32_E32  R_IMM(0), 109
    R4_V_CNDMASK_B32_E32 124, R_IMM(0), 124
    R4_V_MOV_B32_E32     125, R_VSRC(124)
    QUANT4_F32_FAST      117, 120

    R4_V_MUL_LO_U32      118, R_IMM(48), R_VSRC(100)
    R4_V_LSHLREV_B32_E32 119, R_IMM(2), 101
    R4_V_ADD_NC_U32_E32  118, R_VSRC(118), 119
    R4_DS_STORE_B32      118, 116, 0
    R4_DS_STORE_B32      118, 117, 24

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 101
    R4_S_AND_SAVEEXEC_B32 32, S_VCC_LO
    R4_V_MUL_F32_LIT     108, 0x38018388, 108
    R4_V_MUL_F32_LIT     109, 0x38018388, 109
    R4_V_LSHLREV_B32_E32 119, R_IMM(3), 100
    R4_DS_STORE_B64      119, 108, LDS_V_SCALE
    R4_S_MOV_B32         S_EXEC_LO, 32

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 6. O += scale_v_div255 * (V_T_i8 @ P_u8)
    WMMA_PV_I8_PAIR_FAST 0, 1, 0, 1, 384
    WMMA_PV_I8_PAIR_FAST 2, 3, 2, 3, 384
    WMMA_PV_I8_PAIR_FAST 4, 5, 4, 5, 384
    WMMA_PV_I8_PAIR_FAST 6, 7, 6, 7, 384

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_ADD_CO_U32      19, 24, R_IMM(15)
    R4_S_CMP_GE_U32      46, 19
    R4_S_CBRANCH_SCC1    .coop_loop

    R4_S_BARRIER
.fb_from_coop:
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC0    .epilogue
    R4_S_MOV_B32         48, 20
    R4_S_BRANCH          .fb_setup

    ; =========================================================================
    ; BARRIER-FREE FALLBACK PATH (<=1% tail, multi-slot, or diagonal tiles) (see k_gqa_wmma_pf_i8.s)
    ; Private 2 KiB LDS per wave (wave_id * 2048):
    ;   +0    .. +1023 : V_T_i8 (4 dbs = 1,024 B, 2 passes)
    ;   +1024 .. +1279 : scale_v_div255[64] (256 B)
    ;   +1280 .. +1343 : scale_k[16] (64 B)
    ; =========================================================================
.fallback_path:
    R4_S_LSHR_B32        24, 26, R_IMM(4)
    R4_S_LSHL_B32        24, 24, R_IMM(4)
    R4_S_MOV_B32         48, 20
.fb_setup:
    R4_S_LSHL_B32        32, 17, R_IMM(11)
    R4_V_AND_B32_E32     112, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 112, R_IMM(4), 112
    R4_V_LSHLREV_B32_E32 7, R_IMM(3), 112           ; half * 8

    R4_V_LSHLREV_B32_E32 97, R_IMM(5), 112
    R4_V_MOV_B32_LIT     113, 1024
    R4_V_ADD_NC_U32_E32  98, R_VSRC(97), 113
    R4_V_ADD_NC_U32_E32  98, 32, 98                 ; wave_lds + 1024 + half*32
    R4_V_MOV_B32_LIT     113, 1280
    R4_V_ADD_NC_U32_E32  97, R_VSRC(97), 113
    R4_V_ADD_NC_U32_E32  97, 32, 97                 ; wave_lds + 1280 + half*32

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7
    R4_V_ADD_NC_U32_E32  3, 32, 3                   ; wave_lds + m*16 + half*8

.fb_loop:
    R4_V_ADD_NC_U32_E32  99, 24, 1
    R4_V_CMP_LE_U32_E32  26, 99
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_GE_U32_E32  20, 99
    R4_S_AND_B32         28, S_VCC_LO, 31
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fb_nowrap
    R4_V_AND_B32_E32     99, 27, 99
.fb_nowrap:
    R4_V_LSHLREV_B32_E32 99, R_IMM(9), 99
    R4_V_LSHLREV_B32_E32 118, R_IMM(1), 7
    R4_V_ADD_NC_U32_E32  99, R_VSRC(99), 118        ; v99 = v_kv_base (survives PREP_P)

    ; Pass 1: packed FP16 amax_k[m]
    R4_V_MOV_B32_E32     122, R_IMM(0)
    R4_V_MOV_B32_E32     123, R_VSRC(99)
    R4_S_MOV_B32         41, R_IMM(0)
.fb_kamax_lp:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 123, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_E32     104, 35, 112
    R4_V_AND_B32_E32     105, 35, 113
    R4_V_AND_B32_E32     106, 35, 114
    R4_V_AND_B32_E32     107, 35, 115
    R4_V_PK_MAX_NUM_F16  104, R_VSRC(104), R_VSRC(105)
    R4_V_PK_MAX_NUM_F16  106, R_VSRC(106), R_VSRC(107)
    R4_V_PK_MAX_NUM_F16  104, R_VSRC(104), R_VSRC(106)
    R4_V_PK_MAX_NUM_F16  122, R_VSRC(122), R_VSRC(104)
    R4_V_ADD_NC_U32_E32  123, R_IMM(32), 123
    R4_S_ADD_CO_U32      41, 41, R_IMM(1)
    R4_S_CMP_LT_U32      41, R_IMM(8)
    R4_S_CBRANCH_SCC1    .fb_kamax_lp

    R4_V_CVT_F32_F16_E32 105, R_VSRC(122)
    R4_V_LSHRREV_B32_E32 122, R_IMM(16), 122
    R4_V_CVT_F32_F16_E32 122, R_VSRC(122)
    R4_V_MAX_NUM_F32_E32 122, R_VSRC(122), 105
    R4_DS_BPERMUTE_B32   105, 4, 122
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 122, R_VSRC(122), 105

    R4_V_MUL_F32_LIT     116, 0x3C010204, 122
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_V_LSHLREV_B32_E32 117, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  117, 32, 117
    R4_DS_STORE_B32      117, 116, 1280
    R4_S_MOV_B32         S_EXEC_LO, 31

    R4_V_RCP_F32_E32     124, R_VSRC(122)
    R4_V_MUL_F32_E32     124, 36, 124
    R4_V_CMP_LT_F32_E32  R_IMM(0), 122
    R4_V_CNDMASK_B32_E32 124, R_IMM(0), 124
    R4_V_MOV_B32_E32     125, R_VSRC(124)

    ; Pass 2: quantize K_f16 -> direct in-register K_i8 -> 8x INT8 WMMA (zero LDS for K)
    R4_V_MOV_B32_E32     123, R_VSRC(99)
%macro FB_K_QUANT_WMMA 2                ; db, acc_src_expr
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 123, 8, ((%1) * 32)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
    QUANT4_F16_FAST      116, 112, 113
    QUANT4_F16_FAST      117, 114, 115
    R4_V_WMMA_I32_16X16X16_I8 72, R_VSRC(116), R_VSRC(80 + (%1) * 2), %2
%endmacro

    FB_K_QUANT_WMMA      0, R_IMM(0)
    FB_K_QUANT_WMMA      1, R_VSRC(72)
    FB_K_QUANT_WMMA      2, R_VSRC(72)
    FB_K_QUANT_WMMA      3, R_VSRC(72)
    FB_K_QUANT_WMMA      4, R_VSRC(72)
    FB_K_QUANT_WMMA      5, R_VSRC(72)
    FB_K_QUANT_WMMA      6, R_VSRC(72)
    FB_K_QUANT_WMMA      7, R_VSRC(72)

    R4_S_WAIT_DSCNT      0
    R4_DS_LOAD_B128      108, 97, 0
    R4_DS_LOAD_B128      112, 97, 16
    R4_V_MOV_B32_E32     104, R_VSRC(96)
    R4_V_MOV_B32_E32     105, R_VSRC(96)
%assign _r 0
%rep 8
    R4_V_CVT_F32_I32_E32 (72 + _r), R_VSRC(72 + _r)
%assign _r (_r + 1)
%endrep
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(104), (72 + 2*_r), (73 + 2*_r), R_VSRC(105), (73 + 2*_r)
%assign _r (_r + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _r 0
%rep 4
    R4_V_DUAL_MUL_F32    (72 + 2*_r), R_VSRC(108 + 2*_r), (72 + 2*_r), (73 + 2*_r), R_VSRC(109 + 2*_r), (73 + 2*_r)
%assign _r (_r + 1)
%endrep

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
    ONLINE_SOFTMAX_U8_RESCALE .fb_skip_resc

    ; Fallback V: 2 passes x 64 dims per-dim quant -> V_T_i8 (+0..1023) + scale_v_div255 (+1024..1279)
    R4_S_MOV_B32         41, R_IMM(0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; m == 0?
    R4_S_MOV_B32         42, S_VCC_LO
.fb_vpass:
    R4_S_LSHL_B32        19, 41, R_IMM(7)           ; pass * 128 B
    R4_V_ADD_NC_U32_E32  123, 19, 99                ; recompute v123 (WMMA_PV clobbers v123)
    R4_V_LSHLREV_B32_E32 122, R_IMM(4), 7
    R4_V_ADD_NC_U32_E32  122, R_VSRC(122), 1
    R4_V_ADD_NC_U32_E32  122, 32, 122               ; wave_lds + half*128 + m
    R4_V_MOV_B32_E32     121, R_VSRC(98)            ; wave_lds + 1024 + half*32
    R4_S_MOV_B32         19, R_IMM(0)
.fb_vq_lp:
    R4_V_MOV_B32_E32     112, R_IMM(0)
    R4_V_MOV_B32_E32     113, R_IMM(0)
    R4_V_MOV_B32_E32     114, R_IMM(0)
    R4_V_MOV_B32_E32     115, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 31, 28
    R4_GLOBAL_LOAD_B128  112, 123, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_WAIT_LOADCNT    0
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
    R4_S_AND_SAVEEXEC_B32 31, 42
    R4_DS_STORE_B32      121, 113, (_d * 4)
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_RCP_F32_E32     114, R_VSRC(112)
    R4_V_MUL_F32_E32     114, 36, 114
    R4_V_CMP_LT_F32_E32  R_IMM(0), 112
    R4_V_CNDMASK_B32_E32 114, R_IMM(0), 114
    R4_V_MOV_B32_LIT     115, 0x43007F00
    R4_V_FMAC_F32_E32    115, R_VSRC(114), (104 + _d)
    R4_V_CVT_PK_U8_F32   115, R_VSRC(115), 0, R_IMM(0)
    R4_V_XOR_B32_E32     115, 37, 115
    R4_DS_STORE_B8       122, 115, (_d * 16)
%assign _d (_d + 1)
%endrep

    R4_V_ADD_NC_U32_E32  123, R_IMM(32), 123
    R4_V_MOV_B32_LIT     110, 256
    R4_V_ADD_NC_U32_E32  122, R_VSRC(122), 110
    R4_V_ADD_NC_U32_E32  121, R_IMM(64), 121
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, R_IMM(4)
    R4_S_CBRANCH_SCC1    .fb_vq_lp
    R4_S_WAIT_DSCNT      0

    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fb_vwmma_hi
    WMMA_PV_I8_PAIR_FAST 0, 1, 0, 1, 256
    WMMA_PV_I8_PAIR_FAST 2, 3, 2, 3, 256
    R4_S_MOV_B32         41, R_IMM(1)
    R4_S_BRANCH          .fb_vpass
.fb_vwmma_hi:
    WMMA_PV_I8_PAIR_FAST 4, 5, 0, 1, 256
    WMMA_PV_I8_PAIR_FAST 6, 7, 2, 3, 256

    R4_S_ADD_CO_U32      24, 24, R_IMM(16)
    R4_S_CMP_GE_U32      48, 24
    R4_S_CBRANCH_SCC1    .fb_loop
    R4_S_CMP_EQ_U32      48, 20
    R4_S_CBRANCH_SCC0    .swa_left_done

    ; =========================================================================
    ; PARALLEL 8-WAVE EPILOGUE (Identical to k_gqa_wmma_pf.asm)
    ; =========================================================================
.epilogue:
    R4_V_RCP_F32_E32     116, R_VSRC(6)
    R4_V_MOV_B32_E32     117, R_VSRC(116)

    R4_S_LSHL_B32        28, 17, R_IMM(11)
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
