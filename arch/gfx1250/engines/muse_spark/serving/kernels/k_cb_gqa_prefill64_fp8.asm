; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; gfx1250 TP4 full attention, 64-row prefill kernel.
; One 512-thread group owns 64 consecutive query rows and one KV head.
; Contract: one request per workgroup, prefix divisible by 64, 2/4/8/16 splits, FP8 KV,
; four KV heads, 32 query heads, full attention, 64 dimensions per head.
; CK64 args, except tiles counts complete 64-row groups. Keep the original
; 8-row descriptors and total M. Dispatch groups = tiles * 4 * n_splits.
; For S > 2 the planner requires prefix >= 16384. Every split is nonempty.
; The partial O and (max, sum) arrays feed the existing split-KV merge.
; Never enqueue a partial group. A 1..63 row tail stays on CK64.
;
; Each wave has one query head and two consecutive fragments of 16 rows.
; v0 = lane, v1 = partner lane byte offset, v12 = lane row, v13 = lane half.
; v2:3 and v8:9 = m,l. v4 and v24 = Q scales. v5:6 = producer offsets.
; Q in v16:23 and v104:111. O in v32:63 and v112:143.
; v25:27 = consumer offsets, v28:31 = LDS addresses. v64:103 scratch.
; K panels v144:159, K scales v160:175, V scales v176:191.
; v192:195 hold the next block. v196:199 transpose V.
;
; K row k begins at 64*k + 16*(k/2). V column d begins at
; 2304 + 32*d + 16*(d/4). Scales start at 4608 and 4736.
; Only a wave's producer code depends on its role. Every wave
; executes one publication barrier per block. The next block writes
; the other slot, so no wave overwrites a slot still being read.

bits 64
%include "gfx1250_strict.inc"

%macro R4_S_CSELECT_B32 3           ; sdst, ssrc0 (SCC==1), ssrc1 (SCC==0) (op=0x30)
    dd (0x98000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro
%define SLOT_BYTES 4864
%define LDS_BYTES (2*SLOT_BYTES)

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
    R4_S_ADD_CO_U32      30, 20, R_IMM(%1)
    R4_V_ADD_NC_U32_E32  14, 30, 12
    R4_V_LSHLREV_B32_E32 14, R_IMM(13), 14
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

; v5 is an intra-page global offset. v6 is an intra-slot LDS offset.
; K waves 0..3 move 8 rows each, 4 lanes per row.
; V waves 4..7 move 8 rows each, transposing four rows per half wave.
; Wave 8 moves both scale arrays. The remaining waves only consume.
%macro PRODUCER_SETUP 0
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%v
    R4_S_LSHL_B32        30, 3, R_IMM(3)
    R4_V_LSHRREV_B32_E32 14, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  14, 30, 14
    R4_V_AND_B32_E32     15, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 15, R_IMM(4), 15
    R4_V_AND_B32_E32     5, R_IMM(15), 14
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5
    R4_V_LSHLREV_B32_E32 6, R_IMM(6), 14
    R4_V_ADD_NC_U32_E32  6, R_VSRC(15), 6
    R4_V_LSHRREV_B32_E32 14, R_IMM(1), 14
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 14
    R4_V_ADD_NC_U32_E32  6, R_VSRC(14), 6
    R4_S_BRANCH          %%done
%%v:
    R4_S_CMP_LT_U32      3, R_IMM(8)
    R4_S_CBRANCH_SCC0    %%scale
    R4_S_SUB_CO_U32      30, 3, R_IMM(4)
    R4_S_LSHL_B32        30, 30, R_IMM(3)
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 13
    R4_V_ADD_NC_U32_E32  14, 30, 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(2), 12
    R4_V_AND_B32_E32     5, R_IMM(15), 14
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5
    R4_S_MOV_B32_LIT     30, 144
    R4_V_MUL_LO_U32      6, R_VSRC(12), 30
    R4_V_ADD_NC_U32_E32  6, R_VSRC(14), 6
    R4_S_BRANCH          %%done
%%scale:
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 12
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0
%%done:
%endmacro

; s46 is a valid 32-token block start. Both pages exist because every
; split ends on a 32-key boundary and the group covers 64 real rows.
%macro PREFETCH 0
    R4_S_CMP_LT_U32      3, R_IMM(9)
    R4_S_CBRANCH_SCC0    %%done
    R4_S_LSHR_B32        30, 46, R_IMM(2)
    R4_S_ADD_CO_U32      52, 42, 30
    R4_S_ADD_CO_CI_U32   53, 43, R_IMM(0)
    R4_S_CMP_EQ_U32      3, R_IMM(8)
    R4_S_CBRANCH_SCC1    %%scales
    R4_S_AND_B32         30, 3, R_IMM(2)
    R4_S_LSHL_B32        30, 30, R_IMM(1)
    R4_S_ADD_CO_U32      52, 52, 30
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_LOAD_B32        44, 52, 0
    R4_S_WAIT_KMCNT      0
    ; Clamp RADIX_NULL (0xFFFFFFFF) -> 0 before shift / XOR 0x80000000
    R4_S_CMP_EQ_U32      44, R_NEG(1)
    R4_S_CSELECT_B32     44, R_IMM(0), 44
    R4_S_LSHL_B32        44, 44, R_IMM(12)
    ; Bias-cancel bit 31 for signed 32-bit GLOBAL_LOAD vaddr (paired with +0x80000000 on k_pool/v_pool)
    R4_S_MOV_B32_LIT     30, 0x80000000
    R4_S_XOR_B32         44, 44, 30
    R4_V_ADD_NC_U32_E32  14, 44, 5
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%v
    R4_GLOBAL_LOAD_B128  192, 14, 8, 0
    R4_S_BRANCH          %%done
%%v:
    R4_GLOBAL_LOAD_B32   192, 14, 10, 0
    R4_GLOBAL_LOAD_B32   193, 14, 10, 256
    R4_GLOBAL_LOAD_B32   194, 14, 10, 512
    R4_GLOBAL_LOAD_B32   195, 14, 10, 768
    R4_S_BRANCH          %%done
%%scales:
    R4_S_LOAD_B64        44, 52, 0
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      44, R_NEG(1)
    R4_S_CSELECT_B32     44, R_IMM(0), 44
    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CSELECT_B32     45, R_IMM(0), 45
    R4_S_LSHL_B32        44, 44, R_IMM(8)
    R4_S_LSHL_B32        45, 45, R_IMM(8)
    R4_V_MOV_B32_E32     14, 44
    R4_V_MOV_B32_E32     15, 45
    R4_V_CMP_LT_U32_E32  R_IMM(15), 0
    R4_V_CNDMASK_B32_E32 14, R_VSRC(14), 15
    R4_V_ADD_NC_U32_E32  14, R_VSRC(5), 14
    R4_GLOBAL_LOAD_B32   192, 14, 64, 0
    R4_GLOBAL_LOAD_B32   193, 14, 66, 0
%%done:
%endmacro

%macro PUBLISH 0
    R4_S_WAIT_LOADCNT    0
    R4_S_CMP_LT_U32      3, R_IMM(9)
    R4_S_CBRANCH_SCC0    %%join
    R4_V_ADD_NC_U32_E32  14, 49, 6
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%v
    R4_DS_STORE_B128     14, 192, 0
    R4_S_BRANCH          %%join
%%v:
    R4_S_CMP_EQ_U32      3, R_IMM(8)
    R4_S_CBRANCH_SCC1    %%scale
    R4_V_PERM_B32        196, R_VSRC(193), R_VSRC(192), 32
    R4_V_PERM_B32        197, R_VSRC(195), R_VSRC(194), 32
    R4_V_PERM_B32        198, R_VSRC(193), R_VSRC(192), 33
    R4_V_PERM_B32        199, R_VSRC(195), R_VSRC(194), 33
    R4_V_PERM_B32        192, R_VSRC(197), R_VSRC(196), 28
    R4_V_PERM_B32        193, R_VSRC(197), R_VSRC(196), 34
    R4_V_PERM_B32        194, R_VSRC(199), R_VSRC(198), 28
    R4_V_PERM_B32        195, R_VSRC(199), R_VSRC(198), 34
    R4_DS_STORE_B32      14, 192, 2304
    R4_DS_STORE_B32      14, 193, 2336
    R4_DS_STORE_B32      14, 194, 2368
    R4_DS_STORE_B32      14, 195, 2400
    R4_S_BRANCH          %%join
%%scale:
    R4_DS_STORE_B32      14, 192, 4608
    R4_DS_STORE_B32      14, 193, 4736
%%join:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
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
; gfx1250 Wave32. C is inline positive zero encoded as inline integer 0.
%macro PA_QDOT 3
    dd 0xcc6a0000 | %1
    dd (256+(%2)) | ((256+(%3))<<9) | (128<<18) | 0x18000000
%endmacro
; op_sel_hi:[1,0] broadcasts the low register of operand B.
%macro PA_MUL_SCALAR 3
    dd 0xcc284000 | (%1)
    dd 0x0a000000 | (256+(%2)) | ((256+(%3))<<9)
%endmacro
%macro PA_MUL 3
    dd 0xcc284000 | (%1)
    dd 0x1a000000 | (256+(%2)) | ((256+(%3))<<9)
%endmacro
; v[10:11] with op_sel:[0,1], op_sel_hi:[1,1], neg_lo/hi:[0,1].
%macro PA_SUB_M 1
    dd 0xcc295200 | (%1)
    dd 0x5a000000 | (256+(%1)) | ((256+10)<<9)
%endmacro
%macro PA_FMA 3
    dd 0xcc1f4000 | (%1)
    dd 0x08000000 | (256+(%2)) | ((256+(%3))<<9) | ((256+(%1))<<18)
%endmacro
%macro PA_MAX3 4
    dd 0xd62a0000 | (%1)
    dd (256+(%2)) | ((256+(%3))<<9) | ((256+(%4))<<18)
%endmacro
%macro PA_ROW_MAX 0
    PA_MAX3 10,64,65,66
    PA_MAX3 11,67,68,69
    PA_MAX3 14,70,71,88
    PA_MAX3 15,89,90,91
    PA_MAX3 10,10,11,92
    PA_MAX3 14,14,15,93
    PA_MAX3 10,10,94,95
    R4_V_MAX_NUM_F32_E32 11,R_VSRC(10),14
%endmacro
%macro PA_PEER 2
    dd 0xd65c0000 | (%1)
    dd (256+(%2)) | (54<<9) | (55<<18)
%endmacro
%macro FRAGMENT 6  ; query offset, Q, Q scale, running max, sum, O
    R4_S_ADD_CO_U32      31, 47, R_IMM(%1)
    R4_S_ADD_CO_U32      30, 31, R_IMM(16)
    R4_S_CMP_LT_U32      24, 30
    R4_S_CBRANCH_SCC0    %%done

    R4_S_WAIT_DSCNT      0
    PA_QDOT 64, 144, %2
    PA_QDOT 88, 152, %2
    %assign _r 0
    %rep 4
        PA_MUL_SCALAR 80,(160+_r),%3
        PA_MUL_SCALAR 82,(168+_r),%3
        PA_MUL (64+_r),(64+_r),80
        PA_MUL (88+_r),(88+_r),82
        %assign _r _r+2
    %endrep

    ; Only a diagonal block needs the causal test. Each lane owns
    ; keys 0..7 and 16..23, or 8..15 and 24..31 in the high half.
    R4_S_ADD_CO_U32      30, 24, R_IMM(32)
    R4_S_CMP_LT_U32      31, 30
    R4_S_CBRANCH_SCC0    %%unmasked
    R4_V_ADD_NC_U32_E32  10, 31, 12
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
    PA_ROW_MAX
    PA_PEER 14, 11
    PA_MAX3 11, %4, 11, 14
    R4_V_SUB_F32_E32     10, R_VSRC(%4), 11
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = alpha
    R4_V_MOV_B32_E32     %4, R_VSRC(11)             ; m = m_new

    %assign _j 0
    %rep 4
        PA_SUB_M (64+_j)
        PA_SUB_M (88+_j)
        %assign _j _j+2
    %endrep

    %assign _q 0
    %rep 8
        R4_V_EXP_F32_E32 (64+_q), R_VSRC(64+_q)
        PA_MUL_SCALAR (%6+2*_q),(%6+2*_q),10
        R4_V_EXP_F32_E32 (88+_q), R_VSRC(88+_q)
        PA_MUL_SCALAR (%6+16+2*_q),(%6+16+2*_q),10
        %assign _q _q+1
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

    PA_PEER 15, 11
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15
    R4_V_FMA_F32         %5, R_VSRC(%5), R_VSRC(10), R_VSRC(11)

    ; Fold the per-key V scales into the unnormalized probabilities.
    %assign _r 0
    %rep 4
        PA_MUL (64+_r),(64+_r),(176+_r)
        PA_MUL (88+_r),(88+_r),(184+_r)
        %assign _r _r+2
    %endrep
    R4_DS_LOAD_B128      80, 29, 2304
    R4_DS_LOAD_B128      84, 29, 2320
    ; Normalize the packed probabilities with one scale per query.
    PA_ROW_MAX
    PA_PEER 14, 11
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
    %rep 4
        PA_MUL_SCALAR (64+_r),(64+_r),14
        PA_MUL_SCALAR (88+_r),(88+_r),14
        %assign _r _r+2
    %endrep

    G1250_V_CVT_PK_FP8_F32_LO 64, 64, 65
    G1250_V_CVT_PK_FP8_F32_HI 64, 66, 67
    G1250_V_CVT_PK_FP8_F32_LO 65, 68, 69
    G1250_V_CVT_PK_FP8_F32_HI 65, 70, 71

    G1250_V_CVT_PK_FP8_F32_LO 68, 88, 89
    G1250_V_CVT_PK_FP8_F32_HI 68, 90, 91
    G1250_V_CVT_PK_FP8_F32_LO 69, 92, 93
    G1250_V_CVT_PK_FP8_F32_HI 69, 94, 95

    PA_PEER 66, 64
    PA_PEER 67, 65
    PA_PEER 70, 68
    PA_PEER 71, 69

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
        R4_S_WAIT_DSCNT  0
        PA_QDOT 72, _v, 64
        %if _d < 3
            R4_DS_LOAD_B128 _next, 29, (2304 + 576*(_d+1))
            R4_DS_LOAD_B128 (_next+4), 29, (2320 + 576*(_d+1))
        %endif
        dd 0x7e000000
        %assign _q 0
        %rep 4
            PA_FMA (%6+_d*8+_q),(72+_q),10
            %assign _q _q+2
        %endrep
        %assign _d _d + 1
    %endrep
%%done:
%endmacro

%macro STORE_FRAGMENT 4 ; row offset, max, sum, O
    R4_S_MUL_I32         34, 62, 60
    R4_S_ADD_CO_U32      34, 34, 20
    R4_S_ADD_CO_U32      34, 34, R_IMM(%1)
    R4_V_ADD_NC_U32_E32  14, 34, 12
    R4_V_LSHLREV_B32_E32 14, R_IMM(5), 14
    R4_V_ADD_NC_U32_E32  14, 22, 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(8), 14
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  15, R_VSRC(10), 15
    %assign _i 0
    %rep 32
        R4_GLOBAL_STORE_B32 15, (%4+_i), 4, (64*(_i/8)+4*(_i & 7))
        %assign _i _i+1
    %endrep
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 14
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_GLOBAL_STORE_B32  14, %2, 12, 0
    R4_GLOBAL_STORE_B32  14, %3, 12, 4
    R4_S_MOV_B32         S_EXEC_LO, 38
%endmacro

; The descriptor macro counts legacy eight-register blocks. gfx1250 uses
; sixteen per block here, so 13 blocks reserve v0..207.
GFX1250_KERNEL_DESC 256, 112, LDS_BYTES, 104, 0, 0x80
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

    ; Reject unsupported descriptors before any barrier. All tests below
    ; depend only on arguments or the group index, never on the wave.
    ; s35 = log2(S). Reject invalid S before accessing the descriptor list.
    R4_S_MOV_B32         35, R_IMM(1)
    R4_S_CMP_EQ_U32      61, R_IMM(2)
    R4_S_CBRANCH_SCC1    .split_ok
    R4_S_MOV_B32         35, R_IMM(2)
    R4_S_CMP_EQ_U32      61, R_IMM(4)
    R4_S_CBRANCH_SCC1    .split_ok
    R4_S_MOV_B32         35, R_IMM(3)
    R4_S_CMP_EQ_U32      61, R_IMM(8)
    R4_S_CBRANCH_SCC1    .split_ok
    R4_S_MOV_B32         35, R_IMM(4)
    R4_S_CMP_EQ_U32      61, R_IMM(16)
    R4_S_CBRANCH_SCC0    .exit
.split_ok:
    R4_S_CMP_EQ_U32      16, R_IMM(1)
    R4_S_CBRANCH_SCC0    .exit
    R4_S_CMP_EQ_U32      17, R_IMM(32)
    R4_S_CBRANCH_SCC0    .exit
    R4_S_CMP_EQ_U32      18, R_IMM(4)
    R4_S_CBRANCH_SCC0    .exit
    R4_S_SUB_CO_U32      34, 61, R_IMM(1)
    R4_S_AND_B32         62, 2, 34
    R4_S_LSHR_B32        21, 2, 35
    R4_S_LSHR_B32        20, 21, R_IMM(2)
    R4_S_AND_B32         21, 21, R_IMM(3)
    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC0    .exit
    R4_S_LSHL_B32        30, 20, R_IMM(7)
    R4_S_ADD_CO_U32      52, 52, 30
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_LOAD_B128       56, 52, 0
    R4_S_WAIT_KMCNT      0

    ; Advance block_table_ptr (s[42:43]) to req_slot's row
    R4_S_MUL_I32         30, 58, 14
    R4_S_LSHL_B32        30, 30, R_IMM(2)
    R4_S_ADD_CO_U32      42, 42, 30
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    R4_S_AND_B32         30, 57, R_IMM(63)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .exit
    R4_S_ADD_CO_U32      30, 56, R_IMM(64)
    R4_S_CMP_LT_U32      60, 30
    R4_S_CBRANCH_SCC1    .exit

    ; Same 32-key stride as CK64. N=(prefix+64)/32 is even, so
    ; ceil((N-1)/S) = ceil(N/S) for all supported S. Trim the final
    ; split before PREFETCH, including both scale pages of each block.
    R4_S_ADD_CO_U32      31, 57, R_IMM(64)
    R4_S_LSHR_B32        30, 31, R_IMM(5)
    R4_S_ADD_CO_U32      30, 30, 34
    R4_S_LSHR_B32        30, 30, 35
    R4_S_LSHL_B32        30, 30, R_IMM(5)
    R4_S_MUL_I32         24, 30, 62
    R4_S_ADD_CO_U32      48, 24, 30
    R4_S_CMP_LT_U32      24, 31
    R4_S_CBRANCH_SCC0    .exit
    R4_S_CMP_LT_U32      31, 48
    R4_S_CBRANCH_SCC0    .split_end_ok
    R4_S_MOV_B32         48, 31
.split_end_ok:
    R4_S_LSHL_B32        22, 21, R_IMM(3)
    R4_S_LSHR_B32        30, 3, R_IMM(1)
    R4_S_ADD_CO_U32      22, 22, 30
    R4_S_AND_B32         30, 3, R_IMM(1)
    R4_S_LSHL_B32        30, 30, R_IMM(5)
    R4_S_ADD_CO_U32      20, 56, 30
    R4_S_ADD_CO_U32      47, 57, 30
    R4_S_MOV_B32_LIT     26, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     27, 0x3B14F209             ; 1.0f / 440.0f
    R4_S_MOV_B32_LIT     28, 0x05040100             ; perm sel: combine two u16 pairs
    R4_S_MOV_B32_LIT     29, 0xFF800000             ; -inf
    R4_S_MOV_B32_LIT     63, 0x7FFFFFFF             ; abs mask

    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half (0..1)
    R4_S_MOV_B32_LIT 54, 0x76543210
    R4_S_MOV_B32_LIT 55, 0xfedcba98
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

    R4_S_MOV_B32_LIT     40, 0x3E38AA3B
    R4_S_MOV_B32_LIT     32, 0x05010400
    R4_S_MOV_B32_LIT     33, 0x07030602
    R4_S_MOV_B32_LIT     34, 0x07060302
    R4_S_MOV_B32_LIT     51, SLOT_BYTES
    R4_S_MOV_B32         49, R_IMM(0)
    QUANTIZE_Q           0, 16, 24
    QUANTIZE_Q           16, 104, 4
    R4_V_MOV_B32_E32     8, 29
    R4_V_MOV_B32_E32     2, 29
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    ZERO_VECTOR          32, 32
    ZERO_VECTOR          112, 32
    PRODUCER_SETUP
    R4_S_MOV_B32         46, 24
    PREFETCH

    ; Consumer row offsets for K, V and the two arrays of scales.
    R4_V_LSHLREV_B32_E32 25, R_IMM(6), 12
    R4_V_LSHRREV_B32_E32 14, R_IMM(1), 12
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 14
    R4_V_ADD_NC_U32_E32  25, R_VSRC(14), 25
    R4_V_LSHLREV_B32_E32 27, R_IMM(5), 13
    R4_V_ADD_NC_U32_E32  25, R_VSRC(27), 25
    R4_V_LSHLREV_B32_E32 26, R_IMM(5), 12
    R4_V_LSHRREV_B32_E32 14, R_IMM(2), 12
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 14
    R4_V_ADD_NC_U32_E32  26, R_VSRC(14), 26

.publish:
    PUBLISH
    R4_V_ADD_NC_U32_E32  28, 49, 25
    R4_V_ADD_NC_U32_E32  29, 49, 26
    R4_V_ADD_NC_U32_E32  30, 49, 27
    R4_DS_LOAD_B128      144, 28, 0
    R4_DS_LOAD_B128      148, 28, 16
    R4_DS_LOAD_B128      152, 28, 1152
    R4_DS_LOAD_B128      156, 28, 1168
    %assign _s 0
    %rep 2
        R4_DS_LOAD_B128  (160+16*_s), 30, (4608+128*_s)
        R4_DS_LOAD_B128  (164+16*_s), 30, (4624+128*_s)
        R4_DS_LOAD_B128  (168+16*_s), 30, (4672+128*_s)
        R4_DS_LOAD_B128  (172+16*_s), 30, (4688+128*_s)
        %assign _s _s+1
    %endrep

    R4_S_ADD_CO_U32      46, 24, R_IMM(32)
    R4_S_CMP_LT_U32      46, 48
    R4_S_CBRANCH_SCC0    .consume
    PREFETCH
.consume:
    FRAGMENT             0, 16, 24, 8, 9, 32
    FRAGMENT             16, 104, 4, 2, 3, 112
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         24, 46
    R4_S_XOR_B32         49, 49, 51
    R4_S_CMP_LT_U32      24, 48
    R4_S_CBRANCH_SCC1    .publish

    STORE_FRAGMENT       0, 8, 9, 32
    STORE_FRAGMENT       16, 2, 3, 112
    R4_S_WAIT_STORECNT   0
.exit:
    R4_S_ENDPGM
