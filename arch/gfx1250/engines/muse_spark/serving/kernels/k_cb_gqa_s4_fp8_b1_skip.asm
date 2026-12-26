; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; S4 Bucket 1 + Exact Skip (B1-1 through B1-10) — 100% IEEE-754 BIT-EXACT vs late.bin
; Same as s4_b1_uncond.asm PLUS B1-10: wave-uniform exact (m_new == m_old && m_new != -inf)
; skip of O *= alpha & alpha = exp2(0), plus pure-TRANS 16x v_exp_f32 burst on skipped chunks.
;
; Exact IEEE-754 proof for B1-10:
;   - compute_pgm_rsrc1 = 0xE00F000F -> FLOAT_MODE = 0xF0 (FP32 denormals PRESERVED, no FTZ).
;   - Guard: v_cmp_ne_u32_e64 s30, m_old, m_new; v_cmp_eq_u32_e32 vcc_lo, s29(-inf), m_new;
;            s_or_b32 s30, s30, vcc_lo; s_cbranch_scc1 %%do_rescale.
;   - Fast path runs ONLY when EVERY lane has bitwise (m_new == m_old) AND (m_new != -inf):
;     * First chunk (m_old == -inf) NEVER takes fast path (whether all-masked or partially-masked).
;     * For every finite m_old == m_new (including ±0.0): m_old - m_new = +0.0, alpha = +1.0f.
;     * Under RNE with denormals enabled: O * (+1.0f) === O bit-for-bit for all normals,
;       subnormals, +0.0, -0.0, and ±inf.
;     * Setting v10 = 1.0f before shared row-sum executes exact same v_fma_f32 l, l, 1.0, sum.

bits 64
%include "gfx1250_strict.inc"

%macro R4_S_CSELECT_B32 3           ; sdst, ssrc0 (SCC==1), ssrc1 (SCC==0) (op=0x30)
    dd (0x98000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro
%define LDS_BYTES 33792
%define PRIVATE_BYTES 3328
%define ZERO_LDS_BASE 26624

%macro S4_LOAD_PAGES 0
    dd 0xF4008000 | (80 << 6) | (72 >> 1)    ; s_load_b512 s[80:95],s[72:73],0
    dd S_NULL << 25
%endmacro
%macro S4_MOVE_PAIR 2
    dd 0xbe800100 | ((%1)<<16) | (%2)        ; s_mov_b64
%endmacro
%macro S4_TRANSPOSE 3
    dd 0xdbf40000 | (%3)                      ; ds_load_tr8_b64
    dd ((%1)<<24) | (%2)
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; B1-3: v_cvt_scalef32_pk8_fp8_f32 v[dst:dst+1], v[src:src+7], 1.0 (non-overlapping dst/src)
%macro CVT_PK8_FP8 2 ; vdst_pair, vsrc_oct
    dd (0xD6C30000 | ((%1) & 0xFF))
    dd (0x02000000 | (R_F1 << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; Load 16 Q rows. Each half wave supplies 32 columns of its row.
%macro QUANTIZE_Q 3  ; row offset, Q, Q scale
    R4_V_AND_B32_E32 14,R_IMM(7),12
    R4_V_LSHLREV_B32_E32 14,R_IMM(13),14
    R4_V_LSHRREV_B32_E32 15,R_IMM(3),12
    R4_V_ADD_NC_U32_E32 15,R_IMM(%1),15
    R4_V_LSHLREV_B32_E32 15,R_IMM(8),15
    R4_V_ADD_NC_U32_E32 14,R_VSRC(15),14
    R4_V_LSHLREV_B32_E32 15, R_IMM(7), 13
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 15
    R4_GLOBAL_LOAD_B128  64, 14, 6, 0
    R4_GLOBAL_LOAD_B128  68, 14, 6, 16
    R4_GLOBAL_LOAD_B128  72, 14, 6, 32
    R4_GLOBAL_LOAD_B128  76, 14, 6, 48
    R4_GLOBAL_LOAD_B128  80, 14, 6, 64
    R4_GLOBAL_LOAD_B128  84, 14, 6, 80
    R4_GLOBAL_LOAD_B128  88, 14, 6, 96
    R4_GLOBAL_LOAD_B128  92, 14, 6, 112
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _qi 64
    %rep 32
    R4_V_MUL_F32_E32     _qi, 40, _qi
    R4_V_AND_B32_E32     15, 63, _qi
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    %assign _qi _qi + 1
    %endrep

    R4_DS_BPERMUTE_B32   15, 1, 14
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_MUL_F32_E32     %3, 27, 14
    R4_V_MOV_B32_E32     11, R_F1
    R4_V_CNDMASK_B32_E32 %3, R_VSRC(%3), 11
    R4_V_RCP_F32_E32     15, R_VSRC(14)
    R4_V_MUL_F32_E32     15, 26, 15
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11

    %assign _p 0
    %rep 8
    R4_V_MUL_F32_E32     (64 + 4*_p + 0), R_VSRC(64 + 4*_p + 0), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 1), R_VSRC(64 + 4*_p + 1), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 2), R_VSRC(64 + 4*_p + 2), 15
    R4_V_MUL_F32_E32     (64 + 4*_p + 3), R_VSRC(64 + 4*_p + 3), 15
    G1250_V_CVT_PK_FP8_F32_LO (%2 + _p), (64 + 4*_p + 0), (64 + 4*_p + 1)
    G1250_V_CVT_PK_FP8_F32_HI (%2 + _p), (64 + 4*_p + 2), (64 + 4*_p + 3)
    %assign _p _p + 1
    %endrep
%endmacro

%macro FETCH 2 ; first K register, first scale register
    R4_S_CMP_LT_U32 46,48
    R4_S_CBRANCH_SCC0 %%end
    R4_S_SUB_CO_U32 74,49,46
    R4_S_CMP_EQ_U32 70,R_IMM(0)
    R4_S_CBRANCH_SCC0 %%cached
    R4_S_LSHR_B32 30,46,R_IMM(2)
    R4_S_ADD_CO_U32 72,42,30
    R4_S_ADD_CO_CI_U32 73,43,R_IMM(0)
    R4_S_MOV_B32_LIT 31,256
    R4_S_CMP_LT_U32 74,31
    R4_S_CBRANCH_SCC1 %%small
    S4_LOAD_PAGES
    R4_S_MOV_B32 70,R_IMM(8)
    R4_S_WAIT_KMCNT 0
%%cached:
    S4_MOVE_PAIR 44,80
    %assign _s 80
    %rep 7
        S4_MOVE_PAIR _s,(_s+2)
        %assign _s _s+2
    %endrep
    R4_S_SUB_CO_U32 70,70,R_IMM(1)
    R4_S_BRANCH %%have
%%small:
    R4_S_CMP_LT_U32 74,R_IMM(17)
    R4_S_CBRANCH_SCC1 %%one
    R4_S_LOAD_B64 44,72,0
    R4_S_WAIT_KMCNT 0
    R4_S_BRANCH %%have
%%one:
    R4_S_LOAD_B32 44,72,0
    R4_S_WAIT_KMCNT 0
    R4_S_MOV_B32 45,44
%%have:
    ; Clamp RADIX_NULL (0xFFFFFFFF) to 0 before shift/XOR (defense-in-depth vs OOB SWA/dummy page)
    R4_S_CMP_EQ_U32 44,R_NEG(1)
    R4_S_CSELECT_B32 44,R_IMM(0),44
    R4_S_CMP_EQ_U32 45,R_NEG(1)
    R4_S_CSELECT_B32 45,R_IMM(0),45
    R4_S_LSHL_B32 50,44,R_IMM(8)
    R4_S_LSHL_B32 51,45,R_IMM(8)
    R4_S_LSHL_B32 44,44,R_IMM(12)
    R4_S_LSHL_B32 45,45,R_IMM(12)
    ; Bias-cancel bit 31 for signed 32-bit GLOBAL_LOAD vaddr (paired with +0x80000000 on k_pool/v_pool)
    R4_S_MOV_B32_LIT 30,0x80000000
    R4_S_XOR_B32 44,44,30
    R4_S_XOR_B32 45,45,30
    dd 0xCF41002C, 0x00060032, 0x0E00070A
    dd 0xCF41002D, 0x0006002C, 0x0F00010B
    R4_S_MOV_B32 S_EXEC_LO, 68
    dd 0xCF410033, 0x0007002D, 0x0F00010E
    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)
    R4_S_CMP_GE_U32 74,R_IMM(32)
    R4_S_CBRANCH_SCC1 %%issue
    R4_V_MOV_B32_E32 80,44
    R4_V_MOV_B32_E32 81,50
    R4_V_CMP_GT_U32_E32 74,0
    R4_V_CNDMASK_B32_E32 14,R_VSRC(81),14
    R4_V_CNDMASK_B32_E32 15,R_VSRC(80),15
    R4_V_CMP_GT_U32_E32 74,12
    R4_V_CNDMASK_B32_E32 10,R_VSRC(80),10
    R4_V_ADD_NC_U32_E32 81,R_IMM(16),12
    R4_V_CMP_GT_U32_E32 74,81
    R4_V_CNDMASK_B32_E32 11,R_VSRC(80),11
%%issue:
    R4_GLOBAL_LOAD_B128 %1,10,8,0
    R4_GLOBAL_LOAD_B128 (%1+4),10,8,16
    R4_GLOBAL_LOAD_B128 (%1+8),11,8,0
    R4_GLOBAL_LOAD_B128 (%1+12),11,8,16
    R4_GLOBAL_LOAD_B32 %2,14,64,0
    R4_GLOBAL_LOAD_B32 (%2+1),14,66,0
    R4_GLOBAL_LOAD_B128 (%1+16),15,10,0
    R4_GLOBAL_LOAD_B128 (%1+20),15,10,16
    R4_GLOBAL_LOAD_B128 (%1+24),15,10,32
    R4_GLOBAL_LOAD_B128 (%1+28),15,10,48
    R4_S_ADD_CO_U32 46,46,R_IMM(32)
%%end:
%endmacro

%macro LOAD_V 2
    %assign _u 0
    %rep 4
        S4_TRANSPOSE (%1+2*_u),25,(16*(%2)+768*_u)
        %assign _u _u+1
    %endrep
%endmacro

%macro ZERO_VECTOR 2
    %assign _z 0
    %rep %2
        R4_V_MOV_B32_E32 (%1 + _z), R_IMM(0)
        %assign _z _z+1
    %endrep
%endmacro

%macro WMMA_ZERO 3
    dd (0xCC6A0000 | (%1))
    dd (0x1A000000 | ((256+(%2))) | ((256+(%3))<<9))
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
%macro PK_BCAST_HI73_MUL 2
    dd 0xCC284800 | (%1)
    dd 0x1A000000 | (256+72) | ((256+(%2))<<9)
%endmacro
%macro PK_SUB11 2
    dd 0xCC295200 | (%1)
    dd 0x5A000000 | (256+(%2)) | ((256+10)<<9)
%endmacro
%macro PK_SUB15 2
    dd 0xCC295200 | (%1)
    dd 0x5A000000 | (256+(%2)) | ((256+14)<<9)
%endmacro
%macro PK_FMA10 2
    dd 0xcc1f4000 | (%1)
    dd 0x10000000 | 266 | ((256+(%2))<<9) | ((256+(%1))<<18)
%endmacro
%macro MAX3 4
    dd 0xd62a0000 | (%1)
    dd (256+(%2)) | ((256+(%3))<<9) | ((256+(%4))<<18)
%endmacro

%macro FRAGMENT 6  ; query offset, Q, Q scale, running max, sum, O
    %if %2 == 16
        R4_S_WAIT_DSCNT 0
        %assign _r 0
        %rep 4
            PK_BCAST_MUL 80,24,(160+_r)
            PK_BCAST_MUL 82,24,(168+_r)
            PK_BCAST_MUL 84,4,(160+_r)
            PK_BCAST_MUL 86,4,(168+_r)
            PK_MUL (64+_r),(64+_r),80
            PK_MUL (88+_r),(88+_r),82
            PK_MUL (144+_r),(72+_r),84
            PK_MUL (152+_r),(96+_r),86
            %assign _r _r+2
        %endrep
        LOAD_V 80,0
        LOAD_V 160,1
        LOAD_V 168,2
        LOAD_V 96,3
        %assign _lo 64
        %assign _hi 88
    %else
        %assign _lo 144
        %assign _hi 152
    %endif

    R4_S_CMP_LT_U32      47, 69
    R4_S_CBRANCH_SCC0    %%unmasked
    R4_V_AND_B32_E32     10, R_IMM(7), 12
    R4_V_ADD_NC_U32_E32  10, 47, 10
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 13
    R4_V_ADD_NC_U32_E32  14, 24, 14
    R4_V_MOV_B32_E32     15, 29
    %assign _k 0
    %rep 2
        %assign _j 0
        %rep 8
            %assign _reg (_lo + (_hi-_lo)*_k + _j)
            R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
            R4_V_CNDMASK_B32_E32 _reg, R_VSRC(_reg), 15
            R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
            %assign _j _j + 1
        %endrep
        R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
        %assign _k _k + 1
    %endrep
%%unmasked:
    MAX3 11,(_lo+0),(_lo+1),(_lo+2)
    MAX3 14,(_lo+3),(_lo+4),(_lo+5)
    MAX3 15,(_lo+6),(_lo+7),(_hi+0)
    MAX3 10,(_hi+1),(_hi+2),(_hi+3)
    MAX3 11,11,14,15
    MAX3 14,(_hi+5),(_hi+6),(_hi+7)
    R4_V_MAX_NUM_F32_E32 10,R_VSRC(10),(_hi+4)
    MAX3 11,11,10,14
    X16 14,11
    MAX3 11, 11, 14, %4                               ; v11 = m_new

    ; B1-10: Check wave-uniform (m_new == m_old) && (m_new != -inf)
    ; v_cmp_ne_u32_e64 s30, %4, v11
    dd 0xD44D001E, (0x02021700 | ((%4) & 0xFF))
    R4_V_CMP_EQ_U32_E32  29, 11                       ; vcc_lo = (m_new == -inf)
    R4_S_OR_B32          30, 30, S_VCC_LO             ; SCC = ((m_old!=m_new) | (m_new==-inf)) != 0
    R4_S_CBRANCH_SCC1    %%do_rescale

    ; FAST PATH (all lanes finite & m_new == m_old): skip alpha & O *= 1.0!
    %assign _j 0
    %rep 4
        PK_SUB11 (64+_j),(_lo+_j)
        PK_SUB11 (88+_j),(_hi+_j)
        %assign _j _j+2
    %endrep
    R4_V_MOV_B32_E32     10, R_F1                     ; alpha = 1.0f for shared l = fma(l, 1.0, sum)
    ; Pure 16x TRANS burst (zero TRANS<->VALU interleaving stalls)
    %assign _q 0
    %rep 8
        R4_V_EXP_F32_E32 (64+_q), R_VSRC(64+_q)
        %assign _q _q+1
    %endrep
    %assign _q 0
    %rep 8
        R4_V_EXP_F32_E32 (88+_q), R_VSRC(88+_q)
        %assign _q _q+1
    %endrep
    R4_S_BRANCH          %%row_sum

%%do_rescale:
    ; SLOW PATH: vcc_lo ALREADY holds (m_new == -inf) from above!
    dd 0xD501000F, 0x01A9010B                         ; v_cndmask_b32_e64 v15, v11, 0, vcc_lo
    dd (0xCF148100 | ((%4) & 0xFF)), 0x000F010B, (0x0000000A | (((%4) & 0xFF) << 24))
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    %assign _j 0
    %rep 4
        PK_SUB15 (64+_j),(_lo+_j)
        PK_SUB15 (88+_j),(_hi+_j)
        %assign _j _j+2
    %endrep
    %assign _q 0
    %rep 8
        R4_V_EXP_F32_E32 (64+_q), R_VSRC(64+_q)
        PK_BCAST_MUL (%6+2*_q),10,(%6+2*_q)
        R4_V_EXP_F32_E32 (88+_q), R_VSRC(88+_q)
        PK_BCAST_MUL (%6+16+2*_q),10,(%6+16+2*_q)
        %assign _q _q+1
    %endrep

%%row_sum:
    dd 0xC9088340, 0x48488742
    dd 0xC9088B44, 0x4A4A8F46
    dd 0xC9089348, 0x4848974A
    dd 0xC908B358, 0x4A4AB75A
    dd 0xC908BB5C, 0x4C0EBF5E
    dd 0xC9089348, 0x0E4A974A
    R4_V_ADD_F32_E32     75, R_VSRC(75), 76
    R4_V_ADD_F32_E32     15, R_VSRC(75), 15
    R4_V_ADD_F32_E32     11, R_VSRC(14), 15

    X16 15,11
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         %5, R_VSRC(%5), R_VSRC(10), R_VSRC(11)

    %assign _r 0
    %rep 4
        PK_MUL (64+_r),(64+_r),(176+_r)
        PK_MUL (88+_r),(88+_r),(184+_r)
        %assign _r _r+2
    %endrep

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

    R4_V_RCP_F32_E32     73, R_VSRC(11)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    dd 0xC8D0161B, 0x0A0E00F2
    R4_V_MUL_F32_E32     73, 26, 73
    dd 0xCA521F0A, 0x0A481F49
    R4_V_CMP_NE_U32_E32  78, 73
    R4_V_CNDMASK_B32_E32 73, 79, 73
    R4_V_CNDMASK_B32_E32 10, 96, 10

    %assign _r 0
    %rep 4
        PK_BCAST_HI73_MUL (64+_r),(64+_r)
        PK_BCAST_HI73_MUL (88+_r),(88+_r)
        %assign _r _r+2
    %endrep

    CVT_PK8_FP8 72, 64
    CVT_PK8_FP8 76, 88

    X16 74,72
    X16 75,73
    X16 78,76
    X16 79,77

    %if %2 == 16
        R4_S_WAIT_DSCNT 0
    %endif
    WMMA_ZERO 88, 80, 72
    WMMA_ZERO 64, 160, 72
    %assign _q 0
    %rep 4
        PK_FMA10 (%6+0+_q), (88+_q)
        %assign _q _q+2
    %endrep
    WMMA_ZERO 88, 168, 72
    %assign _q 0
    %rep 4
        PK_FMA10 (%6+8+_q), (64+_q)
        %assign _q _q+2
    %endrep
    WMMA_ZERO 64, 96, 72
    %assign _q 0
    %rep 4
        PK_FMA10 (%6+16+_q), (88+_q)
        %assign _q _q+2
    %endrep
    %assign _q 0
    %rep 4
        PK_FMA10 (%6+24+_q), (64+_q)
        %assign _q _q+2
    %endrep
%endmacro

%macro PHASE 2
    R4_S_ADD_CO_U32 69,24,R_IMM(32)
    R4_S_CMP_LT_U32 69,48
    R4_S_CBRANCH_SCC0 %%drain
    R4_S_WAIT_LOADCNT 10
    R4_S_BRANCH %%ready
%%drain:
    R4_S_WAIT_LOADCNT 0
%%ready:
    R4_DS_STORE_B32 30,%2,3072
    R4_DS_STORE_B32 30,(%2+1),3200
    %assign _u 0
    %rep 4
        R4_DS_STORE_B128 5,(%1+16+4*_u),(16*_u)
        %assign _u _u+1
    %endrep
    R4_S_WAIT_DSCNT 0
    %assign _u 0
    %rep 2
        R4_DS_LOAD_B128 (160+16*_u),31,(3072+128*_u)
        R4_DS_LOAD_B128 (164+16*_u),31,(3088+128*_u)
        R4_DS_LOAD_B128 (168+16*_u),31,(3136+128*_u)
        R4_DS_LOAD_B128 (172+16*_u),31,(3152+128*_u)
        %assign _u _u+1
    %endrep
    WMMA_ZERO 64,%1,16
    WMMA_ZERO 88,(%1+8),16
    WMMA_ZERO 72,%1,104
    WMMA_ZERO 96,(%1+8),104
    FETCH %1,%2
    FRAGMENT 0,16,24,8,9,32
    FRAGMENT 0,104,4,2,3,112
    R4_S_ADD_CO_U32 24,24,R_IMM(32)
    R4_S_CMP_LT_U32 24,48
    R4_S_CBRANCH_SCC0 .merge
%endmacro

%macro REDUCE 4 ; head offset, max, sum, O
    R4_S_LSHL_B32 30,3,R_IMM(12)
    R4_V_LSHLREV_B32_E32 14,R_IMM(5),0
    R4_V_ADD_NC_U32_E32 15,30,14
    %assign _j 0
    %rep 8
        R4_DS_STORE_B128 15,(%4+4*_j),(1024*(_j/2)+16*(_j&1))
        %assign _j _j+1
    %endrep
    R4_S_LSHL_B32 30,3,R_IMM(7)
    R4_V_LSHLREV_B32_E32 10,R_IMM(3),12
    R4_V_ADD_NC_U32_E32 15,30,10
    R4_V_CMP_EQ_U32_E32 R_IMM(0),13
    R4_S_AND_SAVEEXEC_B32 38,S_VCC_LO
    R4_DS_STORE_B32 15,%2,32768
    R4_DS_STORE_B32 15,%3,32772
    R4_S_MOV_B32 S_EXEC_LO,38
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    R4_S_LSHL_B32 30,35,R_IMM(7)
    R4_V_ADD_NC_U32_E32 10,30,10
    R4_S_LSHL_B32 30,35,R_IMM(12)
    R4_S_LSHL_B32 31,36,R_IMM(10)
    R4_S_ADD_CO_U32 30,30,31
    R4_V_ADD_NC_U32_E32 14,30,14
    %assign _j 0
    %rep 4
        R4_DS_LOAD_B64 (16+2*_j),10,(32768+256*_j)
        R4_DS_LOAD_B128 (64+8*_j),14,(8192*_j)
        R4_DS_LOAD_B128 (68+8*_j),14,(8192*_j+16)
        %assign _j _j+1
    %endrep
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    R4_V_MAX_NUM_F32_E32 28,R_VSRC(16),18
    R4_V_MAX_NUM_F32_E32 29,R_VSRC(20),22
    R4_V_MAX_NUM_F32_E32 28,R_VSRC(28),29
    R4_V_CMP_EQ_U32_E32 29,28
    R4_V_MOV_B32_E32 11,R_IMM(0)
    R4_V_CNDMASK_B32_E32 10,R_VSRC(28),11
    %assign _j 0
    %rep 4
        R4_V_SUB_F32_E32 (24+_j),R_VSRC(16+2*_j),10
        R4_V_EXP_F32_E32 (24+_j),R_VSRC(24+_j)
        %assign _j _j+1
    %endrep
    R4_V_MUL_F32_E32 29,R_VSRC(17),24
    %assign _j 0
    %rep 8
        R4_V_MUL_F32_E32 (64+_j),R_VSRC(24),(64+_j)
        %assign _j _j+1
    %endrep
    %assign _j 1
    %rep 3
        R4_V_FMAC_F32_E32 29,R_VSRC(24+_j),(17+2*_j)
        %assign _k 0
        %rep 8
            R4_V_FMAC_F32_E32 (64+_k),R_VSRC(24+_j),(64+8*_j+_k)
            %assign _k _k+1
        %endrep
        %assign _j _j+1
    %endrep
    R4_S_MUL_I32 30,62,60
    R4_S_ADD_CO_U32 30,30,56
    R4_S_LSHL_B32 30,30,R_IMM(5)
    R4_S_ADD_CO_U32 30,30,22
    R4_S_ADD_CO_U32 30,30,R_IMM(%1)
    R4_V_AND_B32_E32 14,R_IMM(7),12
    R4_V_LSHLREV_B32_E32 14,R_IMM(5),14
    R4_V_LSHRREV_B32_E32 15,R_IMM(3),12
    R4_V_ADD_NC_U32_E32 14,R_VSRC(15),14
    R4_V_ADD_NC_U32_E32 14,30,14
    R4_V_LSHLREV_B32_E32 15,R_IMM(8),14
    R4_S_LSHL_B32 30,36,R_IMM(6)
    R4_V_LSHLREV_B32_E32 10,R_IMM(5),13
    R4_V_ADD_NC_U32_E32 15,R_VSRC(10),15
    R4_V_ADD_NC_U32_E32 15,30,15
    %assign _j 0
    %rep 8
        R4_GLOBAL_STORE_B32 15,(64+_j),4,(4*_j)
        %assign _j _j+1
    %endrep
    R4_S_CMP_EQ_U32 36,R_IMM(0)
    R4_S_CBRANCH_SCC0 %%done
    R4_V_LSHLREV_B32_E32 14,R_IMM(3),14
    R4_V_CMP_EQ_U32_E32 R_IMM(0),13
    R4_S_AND_SAVEEXEC_B32 38,S_VCC_LO
    R4_GLOBAL_STORE_B32 14,28,12,0
    R4_GLOBAL_STORE_B32 14,29,12,4
    R4_S_MOV_B32 S_EXEC_LO,38
%%done:
%endmacro

GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 128, 0, 0x80
times (256 - 64) db 0
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, 1
    R4_V_AND_B32_E32     0, R_IMM(31), 0

    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B64        60, 0, 64
    R4_S_LOAD_B64        42, 0, 72
    R4_S_LOAD_B64        52, 0, 80
    R4_S_LOAD_B128       64, 0, 88
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32 16,R_IMM(1)
    R4_S_CBRANCH_SCC0 .exit
    R4_S_CMP_EQ_U32 17,R_IMM(32)
    R4_S_CBRANCH_SCC0 .exit
    R4_S_CMP_EQ_U32 18,R_IMM(4)
    R4_S_CBRANCH_SCC0 .exit
    R4_S_SUB_CO_U32 30,61,R_IMM(1)
    R4_S_CMP_LT_U32 30,R_IMM(64)
    R4_S_CBRANCH_SCC0 .exit
    R4_S_AND_B32 31,30,61
    R4_S_CMP_EQ_U32 31,R_IMM(0)
    R4_S_CBRANCH_SCC0 .exit
    R4_S_AND_B32 62,2,30
    R4_S_MOV_B32 32,R_IMM(0)
    R4_S_MOV_B32 31,61
.log2:
    R4_S_CMP_EQ_U32 31,R_IMM(1)
    R4_S_CBRANCH_SCC1 .heads
    R4_S_LSHR_B32 31,31,R_IMM(1)
    R4_S_ADD_CO_U32 32,32,R_IMM(1)
    R4_S_BRANCH .log2
.heads:
    R4_S_LSHR_B32 21,2,32
    R4_S_LSHR_B32 20,21,R_IMM(2)
    R4_S_AND_B32 21,21,R_IMM(3)
    R4_S_CMP_LT_U32 20,15
    R4_S_CBRANCH_SCC0 .exit
    R4_S_LSHL_B32 30,20,R_IMM(4)
    R4_S_ADD_CO_U32 52,52,30
    R4_S_ADD_CO_CI_U32 53,53,R_IMM(0)
    R4_S_LOAD_B128 56,52,0
    R4_S_WAIT_KMCNT 0
    R4_S_ADD_CO_U32 30,56,59
    R4_S_CMP_LT_U32 60,30
    R4_S_CBRANCH_SCC1 .exit
    R4_S_LSHL_B32 30,56,R_IMM(13)
    R4_S_ADD_CO_U32 6,6,30
    R4_S_ADD_CO_CI_U32 7,7,R_IMM(0)
    R4_S_CMP_EQ_U32 59,R_IMM(8)
    R4_S_CBRANCH_SCC0 .exit
    R4_S_MUL_I32 30,58,14
    R4_S_LSHL_B32 30,30,R_IMM(2)
    R4_S_ADD_CO_U32 42,42,30
    R4_S_ADD_CO_CI_U32 43,43,R_IMM(0)
    R4_S_AND_B32 35,3,R_IMM(1)
    R4_S_LSHR_B32 36,3,R_IMM(1)
    R4_S_LSHL_B32 22,21,R_IMM(3)
    R4_S_LSHL_B32 30,35,R_IMM(2)
    R4_S_ADD_CO_U32 22,22,30
    R4_S_MOV_B32 47,57
    R4_S_ADD_CO_U32 49,57,R_IMM(8)
    R4_S_ADD_CO_U32 30,49,R_IMM(31)
    R4_S_LSHR_B32 30,30,R_IMM(5)
    R4_S_SUB_CO_U32 31,61,R_IMM(1)
    R4_S_ADD_CO_U32 31,30,31
    R4_S_LSHR_B32 31,31,32
    R4_S_MUL_I32 24,31,62
    R4_S_ADD_CO_U32 48,24,31
    R4_S_CMP_LT_U32 30,48
    R4_S_CBRANCH_SCC0 .bound
    R4_S_MOV_B32 48,30
.bound:
    R4_S_CMP_LT_U32 24,48
    R4_S_CBRANCH_SCC1 .nonempty
    R4_S_MOV_B32 24,48
.nonempty:
    R4_S_SUB_CO_U32 31,48,24
    R4_S_MUL_I32 30,31,36
    R4_S_ADD_CO_U32 31,30,31
    R4_S_LSHR_B32 30,30,R_IMM(2)
    R4_S_LSHR_B32 31,31,R_IMM(2)
    R4_S_ADD_CO_U32 48,24,31
    R4_S_ADD_CO_U32 24,24,30
    R4_S_LSHL_B32 24,24,R_IMM(5)
    R4_S_LSHL_B32 48,48,R_IMM(5)

    R4_S_MOV_B32_LIT     26, 0x43DC0000
    R4_S_MOV_B32_LIT     27, 0x3B14F209
    R4_S_MOV_B32_LIT     28, 0x05040100
    R4_S_MOV_B32_LIT     29, 0xFF800000
    R4_S_MOV_B32_LIT     63, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     68, 0xFFFF0000
    R4_S_MOV_B32_LIT     78, 0x7F800000
    R4_S_MOV_B32_LIT     79, 0x7E800000
    R4_S_MOV_B32_LIT     96, 0x00800000

    R4_V_AND_B32_E32     12, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1
    R4_S_LSHL_B32        30, 22, R_IMM(8)
    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_LSHL_B32        30, 21, R_IMM(6)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      64, 64, 30
    R4_S_ADD_CO_CI_U32   65, 65, R_IMM(0)
    R4_S_ADD_CO_U32      66, 66, 30
    R4_S_ADD_CO_CI_U32   67, 67, R_IMM(0)
    ; Bias k_pool/v_pool by +2 GiB so signed 32-bit vaddr XOR 0x80000000 covers [0..4 GiB)
    R4_S_MOV_B32_LIT     30, 0x80000000
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32_LIT 40,0x3E38AA3B
    R4_V_MOV_B32_E32 8,29
    R4_V_MOV_B32_E32 2,29
    R4_V_MOV_B32_E32 9,R_IMM(0)
    R4_V_MOV_B32_E32 3,R_IMM(0)
    ZERO_VECTOR 32,32
    ZERO_VECTOR 112,32

    R4_S_LSHL_B32        30, 3, R_IMM(9)
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  14, 30, 14
    R4_DS_STORE_B128     14, 32, ZERO_LDS_BASE
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_CMP_LT_U32 24,48
    R4_S_CBRANCH_SCC0 .merge
    QUANTIZE_Q 0,16,24
    QUANTIZE_Q 2,104,4
    R4_S_MOV_B32_LIT 76,0x76543210
    R4_S_MOV_B32_LIT 77,0xfedcba98
    R4_S_MOV_B32 70,R_IMM(0)
    R4_S_MOV_B32 46,24
    R4_V_LSHLREV_B32_E32 1,R_IMM(8),12
    R4_V_LSHLREV_B32_E32 14,R_IMM(5),13
    R4_V_ADD_NC_U32_E32  6,R_VSRC(14),1
    R4_V_LSHLREV_B32_E32 7,R_IMM(2),12
    FETCH 192,26
    R4_S_MOV_B32_LIT 30,PRIVATE_BYTES
    R4_S_MUL_I32 34,3,30
    R4_S_MOV_B32_LIT 33,96
    R4_V_MUL_LO_U32 5,R_VSRC(0),33
    R4_V_ADD_NC_U32_E32 5,34,5
    R4_V_LSHLREV_B32_E32 30,R_IMM(2),0
    R4_V_ADD_NC_U32_E32 30,34,30
    R4_V_LSHLREV_B32_E32 31,R_IMM(5),13
    R4_V_ADD_NC_U32_E32 31,34,31
    R4_V_AND_B32_E32 25,R_IMM(3),0
    R4_V_AND_B32_E32 14,R_IMM(8),0
    R4_V_LSHRREV_B32_E32 14,R_IMM(1),14
    R4_V_ADD_NC_U32_E32 25,R_VSRC(14),25
    R4_V_MUL_LO_U32 25,R_VSRC(25),33
    R4_V_AND_B32_E32 14,R_IMM(4),0
    R4_V_LSHLREV_B32_E32 14,R_IMM(1),14
    R4_V_ADD_NC_U32_E32 25,R_VSRC(14),25
    R4_V_CMP_LT_U32_E32 R_IMM(15),0
    R4_V_MOV_B32_LIT 14,ZERO_LDS_BASE
    R4_V_CNDMASK_B32_E32 14,34,14
    R4_V_ADD_NC_U32_E32 25,R_VSRC(14),25
    FETCH 224,28
.loop:
    PHASE 192,26
    PHASE 224,28
    R4_S_BRANCH .loop
.merge:
    R4_S_WAIT_LOADCNT 0
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    REDUCE 0,8,9,32
    REDUCE 2,2,3,112
    R4_S_WAIT_STORECNT 0
.exit:
    R4_S_ENDPGM
