; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; TP4 B8 multi-tile full attention, gfx1250. Same 112-byte arguments,
; split ranges and unnormalized FP32 O / (log2 max, sum) layout as CK64.
; Grid n_tiles * 4 * n_splits groups of 256. Each pair of waves visits 1/4 of
; its split, four query heads per wave. Lane low 3 bits = query token,
; bit 3 = head in pair, bit 4 = half of reduction/output.
; Two 32-key slots per wave. One wave reuses K and transposed V across
; two 16-row fragments. No cross-wave waits inside the key loop.
; LDS is reused for the two four-way reductions, 32 KiB + 1 KiB.
bits 64
%include "gfx1250_strict.inc"

%macro R4_S_CSELECT_B32 3           ; sdst, ssrc0 (SCC==1), ssrc1 (SCC==0) (op=0x30)
    dd (0x98000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro
%define LDS_BYTES 33792
%define PRIVATE_BYTES 3328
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

    ; Scale Q by log2(e)/sqrt(64) and compute per-row amax across all 64 dims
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
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15         ; v14 = q_amax

    ; v24 = q_scale = (q_amax == 0) ? 1.0f : q_amax / 440.0f
    ; v15 = inv_q_scale = (q_amax == 0) ? 1.0f : 440.0f / q_amax
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_MUL_F32_E32     %3, 27, 14
    R4_V_MOV_B32_E32     11, R_F1
    R4_V_CNDMASK_B32_E32 %3, R_VSRC(%3), 11         ; v24 = q_scale
    R4_V_RCP_F32_E32     15, R_VSRC(14)
    R4_V_MUL_F32_E32     15, 26, 15
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11         ; v15 = inv_q_scale

    ; Quantize Q -> FP8 E4M3 in v[16:23] (8 VGPRs!)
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

; s46 = next key to issue, s48 = slice limit (rounded up to 32).
; s49 is the true end of the sequence. Load 16 page indices only when
; all 16 pages exist in the same request. Keep tails within the row.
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
    R4_S_SUB_CO_U32 30,48,46
    R4_S_CMP_LT_U32 30,31
    R4_S_CBRANCH_SCC1 %%small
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
    ; K loads two half-rows per lane across two pages. V loads a full
    ; row per lane. Select the corresponding scale at that same key.
    ; Clamp RADIX_NULL (0xFFFFFFFF) -> 0 before shift / XOR 0x80000000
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
    R4_V_ADD_NC_U32_E32 10,44,5
    R4_V_ADD_NC_U32_E32 11,45,5
    R4_V_CMP_LT_U32_E32 R_IMM(15),0
    R4_V_MOV_B32_E32 14,51
    R4_V_CNDMASK_B32_E32 14,50,14
    R4_V_ADD_NC_U32_E32 14,R_VSRC(7),14
    R4_V_MOV_B32_E32 15,45
    R4_V_CNDMASK_B32_E32 15,44,15
    R4_V_LSHLREV_B32_E32 96,R_IMM(8),12
    R4_V_ADD_NC_U32_E32 15,R_VSRC(96),15
    R4_S_CMP_GE_U32 74,R_IMM(32)
    R4_S_CBRANCH_SCC1 %%issue
    ; Even a zero probability times an uninitialized NaN poisons PV.
    ; All non-existent keys borrow key 0 of this chunk until masking.
    R4_V_MOV_B32_E32 96,44
    R4_V_MOV_B32_E32 97,50
    R4_V_CMP_GT_U32_E32 74,0
    R4_V_CNDMASK_B32_E32 14,R_VSRC(97),14
    R4_V_CNDMASK_B32_E32 15,R_VSRC(96),15
    R4_V_CMP_GT_U32_E32 74,12
    R4_V_CNDMASK_B32_E32 10,R_VSRC(96),10
    R4_V_ADD_NC_U32_E32 97,R_IMM(16),12
    R4_V_CMP_GT_U32_E32 74,97
    R4_V_CNDMASK_B32_E32 11,R_VSRC(96),11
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
        S4_TRANSPOSE (%1+2*_u),29,(16*(%2)+768*_u)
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

; Process 16 distinct query rows. QK uses K as the row operand.
; In PV, transposed V takes that role and packed P supplies the queries.
; Both products therefore leave one query row per lane in each half wave.
%macro FRAGMENT 6  ; query offset, Q, Q scale, running max, sum, O
    ZERO_VECTOR          64, 8
    ZERO_VECTOR          88, 8
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X64_FP8 64, 144, %2, 64
    G1250_V_WMMA_F32_16X16X64_FP8 88, 152, %2, 88
    %assign _r 0
    %rep 8
        R4_V_MUL_F32_E32 80, R_VSRC(%3), (160 + _r)
        R4_V_MUL_F32_E32 81, R_VSRC(%3), (168 + _r)
        R4_V_MUL_F32_E32 (64 + _r), R_VSRC(64 + _r), 80
        R4_V_MUL_F32_E32 (88 + _r), R_VSRC(88 + _r), 81
        %assign _r _r+1
    %endrep

    ; Only a diagonal block needs the causal test. Each lane owns
    ; keys 0..7 and 16..23, or 8..15 and 24..31 in the high half.
    R4_S_ADD_CO_U32      30, 24, R_IMM(32)
    R4_S_CMP_LT_U32      47, 30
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
            %assign _reg (64 + 24*_k + _j)
            R4_V_CMP_LT_U32_E32  R_VSRC(10), 14
            R4_V_CNDMASK_B32_E32 _reg, R_VSRC(_reg), 15
            R4_V_ADD_NC_U32_E32  14, R_IMM(1), 14
            %assign _j _j + 1
        %endrep
        R4_V_ADD_NC_U32_E32  14, R_IMM(8), 14
        %assign _k _k + 1
    %endrep
%%unmasked:
    ; Online Softmax across all 32 keys (S0 in v[64..71], S1 in v[88..95])
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(88), 89
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(90), 91
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(92), 93
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(94), 95
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(%4), 11          ; v11 = m_new

    ; A final slice may contain no visible key for the earlier tokens.
    R4_V_MOV_B32_E32     10,R_VSRC(%4)
    R4_V_MOV_B32_E32     %4,R_VSRC(11)
    R4_V_CMP_EQ_U32_E32  29,11
    R4_V_MOV_B32_E32     15,R_IMM(0)
    R4_V_CNDMASK_B32_E32 11,R_VSRC(11),15
    R4_V_SUB_F32_E32     10,R_VSRC(10),11
    R4_V_EXP_F32_E32     10,R_VSRC(10)
    %assign _j 0
    %rep 8
    R4_V_SUB_F32_E32     (64 + _j), R_VSRC(64 + _j), 11
    R4_V_SUB_F32_E32     (88 + _j), R_VSRC(88 + _j), 11
    %assign _j _j + 1
    %endrep

    ; Scale all four O panels by this query's alpha in v10.
    %assign _q 0
    %rep 8
        R4_V_EXP_F32_E32 (64 + _q), R_VSRC(64 + _q)
        R4_V_MUL_F32_E32 (%6 + _q), R_VSRC(10), (%6 + _q)
        R4_V_MUL_F32_E32 (%6 + 8 + _q), R_VSRC(10), (%6 + 8 + _q)
        R4_V_EXP_F32_E32 (88 + _q), R_VSRC(88 + _q)
        R4_V_MUL_F32_E32 (%6 + 16 + _q), R_VSRC(10), (%6 + 16 + _q)
        R4_V_MUL_F32_E32 (%6 + 24 + _q), R_VSRC(10), (%6 + 24 + _q)
        %assign _q _q + 1
    %endrep
    ; Sum P (unscaled!) -> update l = l * alpha + l_tile
    R4_V_ADD_F32_E32     14, R_VSRC(64), 65
    R4_V_ADD_F32_E32     15, R_VSRC(66), 67
    R4_V_ADD_F32_E32     11, R_VSRC(68), 69
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     15, R_VSRC(70), 71
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_ADD_F32_E32     14, R_VSRC(14), 11

    R4_V_ADD_F32_E32     15, R_VSRC(88), 89
    R4_V_ADD_F32_E32     11, R_VSRC(90), 91
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(92), 93
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(94), 95
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11
    R4_V_ADD_F32_E32     11, R_VSRC(14), 15

    R4_DS_BPERMUTE_B32   15, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         %5, R_VSRC(%5), R_VSRC(10), R_VSRC(11)

    ; Fold the per-key V scales into the unnormalized probabilities.
    %assign _r 0
    %rep 8
        R4_V_MUL_F32_E32 (64 + _r), R_VSRC(64 + _r), (176 + _r)
        R4_V_MUL_F32_E32 (88 + _r), R_VSRC(88 + _r), (184 + _r)
        %assign _r _r + 1
    %endrep
    LOAD_V 80,0
    ; Normalize the packed probabilities with one scale per query.
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(64), 65
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(66), 67
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(68), 69
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(70), 71
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 15

    R4_V_MAX_NUM_F32_E32 14, R_VSRC(88), 89
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(90), 91
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(92), 93
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(94), 95
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 15
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14

    R4_DS_BPERMUTE_B32   14, 1, 11
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 14         ; v11 = pv_max

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_V_MUL_F32_E32     10, 27, 11
    R4_V_MOV_B32_E32     15, R_F1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 15         ; v10 = p_scale
    R4_V_RCP_F32_E32     14, R_VSRC(11)
    R4_V_MUL_F32_E32     14, 26, 14
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15         ; v14 = inv_p_scale
    ; A positive, tiny pv_max can make 440 * rcp(pv_max) overflow.
    ; Only for +inf, choose reciprocal normal powers of two. The largest
    ; scaled input is then about 110. Keep the existing zero case intact.
    R4_V_CMP_NE_U32_E32  255, 14
    dd 0x7F800000                                   ; +inf
    R4_V_CNDMASK_B32_E32 14, 255, 14
    dd 0x7E800000                                   ; 2^126
    R4_V_CNDMASK_B32_E32 10, 255, 10
    dd 0x00800000                                   ; 2^-126

    %assign _r 0
    %rep 8
    R4_V_MUL_F32_E32     (64 + _r), R_VSRC(64 + _r), 14
    R4_V_MUL_F32_E32     (88 + _r), R_VSRC(88 + _r), 14
    %assign _r _r + 1
    %endrep

    G1250_V_CVT_PK_FP8_F32_LO 64, 64, 65
    G1250_V_CVT_PK_FP8_F32_HI 64, 66, 67
    G1250_V_CVT_PK_FP8_F32_LO 65, 68, 69
    G1250_V_CVT_PK_FP8_F32_HI 65, 70, 71

    G1250_V_CVT_PK_FP8_F32_LO 68, 88, 89
    G1250_V_CVT_PK_FP8_F32_HI 68, 90, 91
    G1250_V_CVT_PK_FP8_F32_LO 69, 92, 93
    G1250_V_CVT_PK_FP8_F32_HI 69, 94, 95

    R4_DS_BPERMUTE_B32   66, 1, 64                  ; k=8..11 into lane_half=0
    R4_DS_BPERMUTE_B32   67, 1, 65                  ; k=12..15
    R4_DS_BPERMUTE_B32   70, 1, 68                  ; k=24..27
    R4_DS_BPERMUTE_B32   71, 1, 69                  ; k=28..31
    R4_S_WAIT_DSCNT      0

    ; Zero v[64:71] in lane_half=1 (K=32..63 of 16x16x64 FP8 WMMA = 0)
    R4_V_CMP_LT_U32_E32  R_IMM(15), 0               ; vcc = (lane >= 16)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    %assign _r 64
    %rep 8
    R4_V_CNDMASK_B32_E32 _r, R_VSRC(_r), 15
    %assign _r _r + 1
    %endrep

    ; Read a transposed V row, alternating register panels. Both halves
    ; read the same row. Zero P in the upper half cancels the extra keys.
    %assign _d 0
    %rep 4
        %assign _v (80 + 16*(_d & 1))
        %assign _next (96 - 16*(_d & 1))
        ZERO_VECTOR      72, 8
        R4_S_WAIT_DSCNT  0
        G1250_V_WMMA_F32_16X16X64_FP8 72, _v, 64, 72
        %if _d < 3
            LOAD_V _next,(_d+1)
        %endif
        dd 0x7e000000
        %assign _q 0
        %rep 8
            R4_V_FMAC_F32_E32 (%6 + _d*8 + _q), R_VSRC(10), (72 + _q)
            %assign _q _q + 1
        %endrep
        %assign _d _d + 1
    %endrep
%endmacro

; If the following slot is live, retire exactly this slot's ten loads.
; Once its inputs are captured, refill it for tile n+2 before QK(n).
%macro PHASE 2
    R4_S_ADD_CO_U32 30,24,R_IMM(32)
    R4_S_CMP_LT_U32 30,48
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
        R4_DS_STORE_B128 6,(%1+16+4*_u),(16*_u)
        %assign _u _u+1
    %endrep
    %assign _u 0
    %rep 16
        R4_V_MOV_B32_E32 (144+_u),R_VSRC(%1+_u)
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
    FETCH %1,%2
    FRAGMENT 0,16,24,8,9,32
    FRAGMENT 0,104,4,2,3,112
    R4_S_ADD_CO_U32 24,24,R_IMM(32)
    R4_S_CMP_LT_U32 24,48
    R4_S_CBRANCH_SCC0 .merge
%endmacro

; Each wave publishes 16 rows x 64 dimensions of O, plus (max,sum).
; Read back four partials for each of 16 rows x 16 dimensions. A fixed
; subset of lanes (sector 0, low half) writes the combined m and l.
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
    ; No wave can reuse this LDS until every slice has been captured.
    R4_S_BARRIER
    R4_V_MAX_NUM_F32_E32 28,R_VSRC(16),18
    R4_V_MAX_NUM_F32_E32 29,R_VSRC(20),22
    R4_V_MAX_NUM_F32_E32 28,R_VSRC(28),29
    ; All-empty row keeps (-inf,0). Use 0 only as exp2's subtraction base.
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
    ; Flatten [split][token][head]. Each lane stores 8 consecutive dwords.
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

    ; Load kernargs (112B)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=q_rot, s[8:9]=k_pool, s[10:11]=v_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=ml_part, s14=max_pages_req, s15=n_tiles,
                                                    ; s16=is_full_attn, s17=q_heads_pg, s18=kv_heads_pg, s19=page_idx_mask
    R4_S_LOAD_B64        60, 0, 64                  ; s60=M_total, s61=n_splits (0 = fused single-split BF16!)
    R4_S_LOAD_B64        42, 0, 72                  ; s[42:43] = block_table_ptr
    R4_S_LOAD_B64        52, 0, 80                  ; s[52:53] = attn_tiles_ptr
    R4_S_LOAD_B128       64, 0, 88                  ; s[64:65]=k_scale_pool, s[66:67]=v_scale_pool
    R4_S_WAIT_KMCNT      0

; All exits are workgroup-uniform. Positive power-of-two split count.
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
    R4_S_AND_B32 35,3,R_IMM(1)         ; parity = query head group
    R4_S_LSHR_B32 36,3,R_IMM(1)        ; slice, then output sector
    R4_S_LSHL_B32 22,21,R_IMM(3)
    R4_S_LSHL_B32 30,35,R_IMM(2)
    R4_S_ADD_CO_U32 22,22,30
    R4_S_MOV_B32 47,57
    R4_S_ADD_CO_U32 49,57,R_IMM(8)
    ; CK64 splits ceil(total chunks / n_splits). Clamp trailing empties.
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
    ; Divide the real chunks into four contiguous sequences.
    R4_S_SUB_CO_U32 31,48,24
    R4_S_MUL_I32 30,31,36
    R4_S_ADD_CO_U32 31,30,31
    R4_S_LSHR_B32 30,30,R_IMM(2)
    R4_S_LSHR_B32 31,31,R_IMM(2)
    R4_S_ADD_CO_U32 48,24,31
    R4_S_ADD_CO_U32 24,24,30
    R4_S_LSHL_B32 24,24,R_IMM(5)
    R4_S_LSHL_B32 48,48,R_IMM(5)

    R4_S_MOV_B32_LIT     26, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     27, 0x3B14F209             ; 1.0f / 440.0f
    R4_S_MOV_B32_LIT     28, 0x05040100             ; perm sel: combine two u16 pairs
    R4_S_MOV_B32_LIT     29, 0xFF800000             ; -inf
    R4_S_MOV_B32_LIT     63, 0x7FFFFFFF             ; abs mask

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half (0..1)
    R4_V_XOR_B32_E32     1,  R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1,  R_IMM(2), 1            ; v1 = (lane ^ 16) * 4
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
    R4_S_CMP_LT_U32 24,48
    R4_S_CBRANCH_SCC0 .merge
    QUANTIZE_Q 0,16,24
    QUANTIZE_Q 2,104,4
    R4_S_MOV_B32 70,R_IMM(0)
    R4_S_MOV_B32 46,24
    R4_V_LSHLREV_B32_E32 5,R_IMM(8),12
    R4_V_LSHLREV_B32_E32 14,R_IMM(5),13
    R4_V_ADD_NC_U32_E32 5,R_VSRC(14),5
    R4_V_LSHLREV_B32_E32 7,R_IMM(2),12
    FETCH 192,25
    ; A private LDS slot per wave, 32 rows of 96 bytes, two 128-byte
    ; vectors of scales. tr8 reads {0..3,8..11} or {4..7,12..15}.
    R4_S_MOV_B32_LIT 30,PRIVATE_BYTES
    R4_S_MUL_I32 34,3,30
    R4_S_MOV_B32_LIT 33,96
    R4_V_MUL_LO_U32 6,R_VSRC(0),33
    R4_V_ADD_NC_U32_E32 6,34,6
    R4_V_LSHLREV_B32_E32 30,R_IMM(2),0
    R4_V_ADD_NC_U32_E32 30,34,30
    R4_V_LSHLREV_B32_E32 31,R_IMM(5),13
    R4_V_ADD_NC_U32_E32 31,34,31
    R4_V_AND_B32_E32 29,R_IMM(3),0
    R4_V_AND_B32_E32 14,R_IMM(8),0
    R4_V_LSHRREV_B32_E32 14,R_IMM(1),14
    R4_V_ADD_NC_U32_E32 29,R_VSRC(14),29
    R4_V_MUL_LO_U32 29,R_VSRC(29),33
    R4_V_AND_B32_E32 14,R_IMM(4),0
    R4_V_LSHLREV_B32_E32 14,R_IMM(1),14
    R4_V_ADD_NC_U32_E32 29,R_VSRC(14),29
    R4_V_ADD_NC_U32_E32 29,34,29
    FETCH 224,27
.loop:
    PHASE 192,25
    PHASE 224,27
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
