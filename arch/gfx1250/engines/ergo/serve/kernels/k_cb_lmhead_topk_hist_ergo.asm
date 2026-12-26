; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; Per-row softmax normalizer and top-K candidates of one 65536-column logit shard.
; Same kernarg block and outputs as k_cb_lmhead_sample_topk_ergo; one 1024-thread
; workgroup per row.
;   s = T > 1e-4 ? rcp(T) : 1        y_i = x_i * s        m = max y
;   Z = sum exp2((y_i - m) * log2e)
;   out_cand[r][k] = {f32 y, u32 vocab_offset + i}: the K largest y, descending;
;                    equal y: the lower id first
;   out_stats[r]   = {f32 m, f32 Z}
;
; Kernarg (64 B): +0x00 logits, +0x08 temps f32[R], +0x10 out_cand, +0x18 out_stats,
;   +0x20 u32 row_stride, +0x24 u32 vocab_local (65536), +0x28 u32 vocab_offset,
;   +0x2C u32 R, +0x30 u32 K (1..64), +0x34..0x3F unused
; Launch: block 1024, grid R workgroups, lds LDS_BYTES, 128 VGPRs
;
; Thread t holds column c*4096 + 4t + q in v[32 + 4c + q].
;   1. m = largest and lo = smallest finite thread maximum.
;   2. Histogram of the 1024 thread maxima over the float bits of (max - lo), counted
;      down from those of (m - lo). The first bin where the running count reaches K
;      gives a threshold that at least K logits pass, so the top K all pass it.
;   3. Every y >= threshold goes to a survivor list as a 64-bit key {order(y), ~i}.
;      The rank of a survivor is the number of larger keys.
;   4. Fewer than K or more than CAP survivors (ties, -inf rows): K rounds of
;      workgroup argmax on the same keys.
; order(y) is y as an unsigned integer that sorts like the float. NaN is unsupported.
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA         G1250_S_WAIT_ALU 0x019f     ; va_vdst(0) va_sdst(0)
%define WAIT_VM         G1250_S_WAIT_ALU 0xff83     ; vm_vsrc(0)

%define CAP             512
%define BIN_SHIFT       18                          ; 32 bins an octave
%define L_SLOT          0                           ; [32] {max, min}; fallback slot A
%define L_ZW            256                         ; [32] f32
%define L_CNT           384
%define L_HIST          512                         ; [256] u32
%define L_SURV          2048                        ; [CAP + 1] {~i, order(y)}; fallback slot B
%define L_OUT           6208                        ; [64] {~i, order(y)}
%define LDS_BYTES       (L_OUT + 512)

%define S_SCALE         20                          ; pair
%define S_WAVE          22
%define S_ROUND         23
%define S_M             24
%define S_LO            25
%define S_DBITS         26
%define S_THR           27
%define S_NEGM          28                          ; pair
%define S_L2E           30                          ; pair

%define V_LANE          1
%define V_LDOFF         2
%define V_LANE8         3
%define V_NID           12                          ; ~(4t)
%define V_TMAX          13
%define V_ZERO          28
%define V_ONE           29
%define V_WAVE8         30
%define V_WAVE4         31
%define V_D             32
%define V_G             96                          ; [8] maxima of 8 registers each

%define OP2_ADD_F32     0x03
%define OP2_MIN_F32     0x15
%define OP2_MAX_F32     0x16
%define OP2_ADD_U32     0x25

; Reduction over the wave; every lane ends with the same bits. %1 VOP2 opcode, %2 value, %3 temp
%macro WAVE_RED 3
    G1250_ENC_VOP2_DPP   %1, %2, %2, %2, DPP_QUAD_PERM(1, 0, 3, 2), DPP_ALL_ROWS_BANKS
    G1250_ENC_VOP2_DPP   %1, %2, %2, %2, DPP_QUAD_PERM(2, 3, 0, 1), DPP_ALL_ROWS_BANKS
    G1250_ENC_VOP2_DPP   %1, %2, %2, %2, 0x164, DPP_ALL_ROWS_BANKS
    G1250_ENC_VOP2_DPP   %1, %2, %2, %2, 0x168, DPP_ALL_ROWS_BANKS
    G1250_V_PERMLANEX16_B32 %3, R_VSRC(%2), R_NEG(1), R_NEG(1), V3_OPSEL(1)
    G1250_ENC_VOP2       %1, %2, R_VSRC(%3), %2, 0
%endmacro

; Unsigned 64-bit maximum of v[%1:%1+1] over the wave. Temps v[%2:%2+1].
%macro KEEP_LARGER 2
    G1250_ENC_VOPC       0x5C, R_VSRC(%2), %1, 0    ; v_cmp_gt_u64
    R4_V_CNDMASK_B32_E32 (%1), R_VSRC(%1), (%2)
    R4_V_CNDMASK_B32_E32 (%1) + 1, R_VSRC((%1) + 1), (%2) + 1
%endmacro
%macro KEY_STAGE 3 ; pair, temp pair, dpp ctrl
    G1250_ENC_VOP1_DPP   0x01, (%2), (%1), (%3), DPP_ALL_ROWS_BANKS
    G1250_ENC_VOP1_DPP   0x01, (%2) + 1, (%1) + 1, (%3), DPP_ALL_ROWS_BANKS
    KEEP_LARGER          %1, %2
%endmacro
%macro WAVE_MAX_KEY 2
    KEY_STAGE            %1, %2, DPP_QUAD_PERM(1, 0, 3, 2)
    KEY_STAGE            %1, %2, DPP_QUAD_PERM(2, 3, 0, 1)
    KEY_STAGE            %1, %2, 0x164
    KEY_STAGE            %1, %2, 0x168
    G1250_V_PERMLANEX16_B32 (%2), R_VSRC(%1), R_NEG(1), R_NEG(1), V3_OPSEL(1)
    G1250_V_PERMLANEX16_B32 (%2) + 1, R_VSRC((%1) + 1), R_NEG(1), R_NEG(1), V3_OPSEL(1)
    KEEP_LARGER          %1, %2
%endmacro

%macro PK_ADD_F32 3 ; vdst pair, 9-bit src0 pair, 9-bit src1 pair
    G1250_ENC_VOP3P      0x29, %1, %2, %3, R_IMM(0), P_OPSEL_HI(7), 0
%endmacro
%macro PK_MUL_F32 3
    G1250_ENC_VOP3P      0x28, %1, %2, %3, R_IMM(0), P_OPSEL_HI(7), 0
%endmacro
%macro PK_FMA_F32 4
    G1250_ENC_VOP3P      0x1F, %1, %2, %3, %4, P_OPSEL_HI(7), 0
%endmacro

; order(y): y ^ (sign ? ~0 : 0x80000000). %1 dst (not %2), %2 src
%macro ORDER_KEY 2
    R4_V_ASHRREV_I32_E32 %1, R_IMM(31), %2
    G1250_ENC_VOP2       0x1C, %1, 255, %1, 0x80000000      ; v_or_b32
    R4_V_XOR_B32_E32     %1, R_VSRC(%2), %1
%endmacro
; {~i, order(y)} v[%2:%2+1] -> {y, vocab_offset + i} v[%1:%1+1]. s29 = vocab_offset - 1
%macro KEY_TO_CAND 2
    R4_V_ASHRREV_I32_E32 (%1), R_IMM(31), (%2) + 1
    R4_V_XOR_B32_E32     (%1), R_NEG(1), (%1)
    G1250_ENC_VOP2       0x1C, (%1), 255, (%1), 0x80000000
    R4_V_XOR_B32_E32     (%1), R_VSRC((%2) + 1), (%1)
    G1250_V_SUB_NC_U32_E32 (%1) + 1, 29, (%2)
%endmacro

%define COL(j)          ((((j) >> 2) << 12) + ((j) & 3))

; exec = lanes with y >= threshold: append register %1 to the survivor list
%macro APPEND 1
    WAIT_VM
    ORDER_KEY            5, V_D + (%1)
    G1250_ENC_VOP2       OP2_ADD_U32, 4, 255, V_NID, (-COL(%1)) & 0xFFFFFFFF
    WAIT_VA
    G1250_ENC_VDS        0x20, 6, V_ZERO, V_ONE, 0, L_CNT & 0xFF, L_CNT >> 8        ; ds_add_rtn_u32
    R4_S_WAIT_DSCNT      0
    G1250_ENC_VOP2       0x13, 6, 255, 6, CAP       ; v_min_u32: overflow goes to the spare entry
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 6
    WAIT_VA
    G1250_DS_STORE_B64   6, 4, L_SURV
%endmacro

; Fallback: thread maximum of the keys in v[32..95] -> v[6:7] = {~i, order}
%macro RESCAN 0
    R4_V_MOV_B32_E32     7, R_VSRC(V_D)
    R4_V_MOV_B32_E32     6, R_VSRC(V_NID)
    %assign _j 1
    %rep 63
    G1250_ENC_VOP2       OP2_ADD_U32, 8, 255, V_NID, (-COL(_j)) & 0xFFFFFFFF
    R4_V_CMP_GT_U32_E32  R_VSRC(V_D + _j), 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), (V_D + _j)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 8
    %assign _j _j + 1
    %endrep
%endmacro

; Fallback round: s[32:33] = largest key of the workgroup, stored as candidate S_ROUND; its
; owner takes it out and rescans. %1 = LDS slot, alternating so that one barrier a round is enough.
%macro FB_ROUND 1
    R4_V_MOV_B32_E32     4, R_VSRC(6)
    R4_V_MOV_B32_E32     5, R_VSRC(7)
    WAVE_MAX_KEY         4, 10
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    WAIT_VA
    G1250_DS_STORE_B64   V_WAVE8, 4, %1
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    G1250_DS_LOAD_B64    4, V_LANE8, %1
    R4_S_WAIT_DSCNT      0
    WAVE_MAX_KEY         4, 10
    R4_V_READFIRSTLANE_B32 32, 4
    R4_V_READFIRSTLANE_B32 33, 5
    WAIT_VA
    R4_S_CMP_EQ_U32      S_WAVE, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%not0
    R4_S_LSHL_B32        34, S_ROUND, R_IMM(3)
    R4_V_MOV_B32_E32     9, 34
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    WAIT_VA
    G1250_DS_STORE_B64   9, 4, L_OUT
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
%%not0:
    G1250_ENC_VOPC       0x5A, 32, 6, 0             ; v_cmp_eq_u64: the owner lane
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%next
    R4_S_XOR_B32         34, 32, R_NEG(1)           ; i
    R4_S_LSHR_B32        36, 34, R_IMM(12)
    R4_S_LSHL_B32        36, 36, R_IMM(2)
    R4_S_AND_B32         34, 34, R_IMM(3)
    R4_S_ADD_CO_U32      34, 34, 36                 ; register j
    %assign _k 0
    %rep 64
    R4_S_CMP_EQ_U32      34, R_IMM(_k)
    R4_S_CBRANCH_SCC0    %%keep %+ _k
    R4_V_MOV_B32_E32     (V_D + _k), R_IMM(0)       ; below every key, -inf included
%%keep %+ _k:
    %assign _k _k + 1
    %endrep
    RESCAN
%%next:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_ADD_CO_U32      S_ROUND, S_ROUND, R_IMM(1)
%endmacro

GFX1250_KERNEL_DESC 256, 64, LDS_BYTES, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; row
    R4_S_LOAD_B256       4, 0, 0                    ; s4:5 logits, s6:7 temps, s8:9 cand, s10:11 stats
    R4_S_LOAD_B256       12, 0, 32                  ; s12 stride, s13 vocab_local, s14 vocab_offset, s15 R, s16 K
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      2, 15
    R4_S_CBRANCH_SCC0    .quit
    R4_S_SUB_CO_U32      28, 16, R_IMM(1)
    R4_S_CMP_LT_U32      28, R_IMM(64)              ; 1 <= K <= 64
    R4_S_CBRANCH_SCC0    .quit
    R4_S_MOV_B32_LIT     28, 65536
    R4_S_CMP_EQ_U32      13, 28
    R4_S_CBRANCH_SCC1    .valid
.quit:
    R4_S_ENDPGM
.valid:
    R4_S_LSHL_B32        28, 2, R_IMM(2)
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LOAD_B32        19, 6, 0                   ; T
    R4_S_MUL_I32         28, 2, 12
    G1250_S_MUL_HI_U32   29, 2, 12
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, 29
    R4_S_MUL_I32         28, 2, 16
    R4_S_LSHL_B32        28, 28, R_IMM(3)
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        28, 2, R_IMM(3)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32_LIT     28, 0x3FF
    R4_V_AND_B32_E32     0, 28, 0                   ; t
    R4_V_LSHLREV_B32_E32 V_LDOFF, R_IMM(4), 0
    WAIT_VA
    %assign _c 0
    %rep 16
    R4_GLOBAL_LOAD_B128  (V_D + 4 * _c), V_LDOFF, 4, (_c * 16384)
    %assign _c _c + 1
    %endrep

    R4_V_AND_B32_E32     V_LANE, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 V_LANE8, R_IMM(3), V_LANE
    R4_V_LSHRREV_B32_E32 V_WAVE4, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 S_WAVE, V_WAVE4
    R4_V_LSHLREV_B32_E32 V_WAVE8, R_IMM(3), V_WAVE4
    R4_V_LSHLREV_B32_E32 V_WAVE4, R_IMM(2), V_WAVE4
    R4_V_LSHLREV_B32_E32 V_NID, R_IMM(2), 0
    R4_V_XOR_B32_E32     V_NID, R_NEG(1), V_NID
    R4_V_MOV_B32_E32     V_ZERO, R_IMM(0)
    R4_V_MOV_B32_E32     V_ONE, R_IMM(1)
    WAIT_VA

    ; wave 0 clears the histogram and the counter
    R4_S_CMP_EQ_U32      S_WAVE, R_IMM(0)
    R4_S_CBRANCH_SCC0    .cleared
    %assign _i 4
    %rep 4
    R4_V_MOV_B32_E32     _i, R_IMM(0)
    %assign _i _i + 1
    %endrep
    R4_V_LSHLREV_B32_E32 8, R_IMM(5), V_LANE
    WAIT_VA
    R4_DS_STORE_B128     8, 4, L_HIST
    R4_DS_STORE_B128     8, 4, L_HIST + 16
    R4_DS_STORE_B32      V_LANE8, V_ZERO, L_CNT     ; lane 0 clears L_CNT, the others words that are 0 already
.cleared:

    ; scale: s = T > 1e-4 ? rcp(T) : 1 (0 and NaN: greedy)
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     28, 0x38D1B717             ; 1e-4
    R4_V_MOV_B32_E32     20, 19
    R4_V_RCP_F32_E32     21, R_VSRC(20)
    R4_V_CMP_LT_F32_E32  28, 20
    R4_V_MOV_B32_E32     22, R_F1
    R4_V_CNDMASK_B32_E32 22, R_VSRC(22), 21
    R4_V_READFIRSTLANE_B32 S_SCALE, 22
    WAIT_VA
    R4_S_MOV_B32         S_SCALE + 1, S_SCALE

    ; y = x * s + 0: the sum makes -0 a +0, so equal values have equal keys
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 32
    PK_FMA_F32           (V_D + 2 * _i), R_VSRC(V_D + 2 * _i), S_SCALE, R_IMM(0)
    %assign _i _i + 1
    %endrep
    %assign _g 0
    %rep 8
    G1250_V_MAX3_NUM_F32    (V_G + _g), R_VSRC(V_D + 8 * _g), R_VSRC(V_D + 8 * _g + 1), R_VSRC(V_D + 8 * _g + 2)
    %assign _g _g + 1
    %endrep
    %assign _g 0
    %rep 8
    G1250_V_MAX3_NUM_F32    (V_G + _g), R_VSRC(V_G + _g), R_VSRC(V_D + 8 * _g + 3), R_VSRC(V_D + 8 * _g + 4)
    %assign _g _g + 1
    %endrep
    %assign _g 0
    %rep 8
    G1250_V_MAX3_NUM_F32    (V_G + _g), R_VSRC(V_G + _g), R_VSRC(V_D + 8 * _g + 5), R_VSRC(V_D + 8 * _g + 6)
    %assign _g _g + 1
    %endrep
    %assign _g 0
    %rep 8
    G1250_ENC_VOP2       OP2_MAX_F32, (V_G + _g), R_VSRC(V_G + _g), (V_D + 8 * _g + 7), 0
    %assign _g _g + 1
    %endrep
    G1250_V_MAX3_NUM_F32    V_TMAX, R_VSRC(V_G), R_VSRC(V_G + 1), R_VSRC(V_G + 2)
    G1250_V_MAX3_NUM_F32    V_TMAX, R_VSRC(V_TMAX), R_VSRC(V_G + 3), R_VSRC(V_G + 4)
    G1250_V_MAX3_NUM_F32    V_TMAX, R_VSRC(V_TMAX), R_VSRC(V_G + 5), R_VSRC(V_G + 6)
    G1250_ENC_VOP2       OP2_MAX_F32, V_TMAX, R_VSRC(V_TMAX), V_G + 7, 0

    ; v14 = m, v15 = lo; a thread that holds only -inf does not count for lo
    R4_V_MOV_B32_E32     14, R_VSRC(V_TMAX)
    R4_V_MOV_B32_LIT     15, 0x7F800000
    G1250_ENC_VOPC       0x12, 255, V_TMAX, 0xFF800000      ; v_cmp_eq_f32
    R4_V_CNDMASK_B32_E32 15, R_VSRC(V_TMAX), 15
    WAVE_RED             OP2_MAX_F32, 14, 16
    WAVE_RED             OP2_MIN_F32, 15, 16
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    WAIT_VA
    G1250_DS_STORE_B64   V_WAVE8, 14, L_SLOT
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    G1250_DS_LOAD_B64    14, V_LANE8, L_SLOT
    R4_S_WAIT_DSCNT      0
    WAVE_RED             OP2_MAX_F32, 14, 16
    WAVE_RED             OP2_MIN_F32, 15, 16

    ; bin = min((bits(m - lo) - bits(max(v - lo, 0))) >> BIN_SHIFT, 255)
    R4_V_SUB_F32_E32     16, R_VSRC(14), 15
    R4_V_SUB_F32_E32     17, R_VSRC(V_TMAX), 15
    G1250_ENC_VOP2       OP2_MAX_F32, 17, R_IMM(0), 17, 0
    G1250_V_SUB_NC_U32_E32 17, R_VSRC(16), 17
    R4_V_LSHRREV_B32_E32 17, R_IMM(BIN_SHIFT), 17
    G1250_ENC_VOP2       0x13, 17, 255, 17, 255
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 17
    R4_V_READFIRSTLANE_B32 S_M, 14
    R4_V_READFIRSTLANE_B32 S_LO, 15
    R4_V_READFIRSTLANE_B32 S_DBITS, 16
    WAIT_VA
    G1250_ENC_VDS        0x00, 0, 17, V_ONE, 0, L_HIST & 0xFF, L_HIST >> 8          ; ds_add_u32

    ; Z: exp2((y - m) * log2e), eight partial sums a thread
    R4_S_MOV_B32_LIT     29, 0x80000000
    R4_S_XOR_B32         S_NEGM, S_M, 29
    R4_S_MOV_B32         S_NEGM + 1, S_NEGM
    R4_S_MOV_B32_LIT     S_L2E, 0x3FB8AA3B
    R4_S_MOV_B32         S_L2E + 1, S_L2E
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     (104 + _i), R_IMM(0)
    %assign _i _i + 1
    %endrep
    %assign _g 0
    %rep 8
    %assign _i 0
    %rep 4
    PK_ADD_F32           (112 + 2 * _i), R_VSRC(V_D + 8 * _g + 2 * _i), S_NEGM
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    PK_MUL_F32           (112 + 2 * _i), R_VSRC(112 + 2 * _i), S_L2E
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 8
    R4_V_EXP_F32_E32     (112 + _i), R_VSRC(112 + _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 4
    PK_ADD_F32           (104 + 2 * _i), R_VSRC(104 + 2 * _i), R_VSRC(112 + 2 * _i)
    %assign _i _i + 1
    %endrep
    %assign _g _g + 1
    %endrep
    PK_ADD_F32           104, R_VSRC(104), R_VSRC(106)
    PK_ADD_F32           108, R_VSRC(108), R_VSRC(110)
    PK_ADD_F32           104, R_VSRC(104), R_VSRC(108)
    R4_V_ADD_F32_E32     104, R_VSRC(104), 105
    WAVE_RED             OP2_ADD_F32, 104, 105
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    WAIT_VA
    R4_DS_STORE_B32      V_WAVE4, 104, L_ZW
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; running count over the bins; lane l has bins 8l..8l+7
    R4_V_LSHLREV_B32_E32 18, R_IMM(5), V_LANE
    WAIT_VA
    R4_DS_LOAD_B128      4, 18, L_HIST
    R4_DS_LOAD_B128      8, 18, L_HIST + 16
    R4_S_WAIT_DSCNT      0
    ; v12 is V_NID: the counts stay in v[4..11]
    %assign _i 5
    %rep 7
    R4_V_ADD_NC_U32_E32  _i, R_VSRC(_i - 1), _i
    %assign _i _i + 1
    %endrep
    R4_V_MOV_B32_E32     16, R_VSRC(11)
    %assign _n 1
    %rep 4
    G1250_ENC_VOP2_DPP   OP2_ADD_U32, 16, 16, 16, DPP_ROW_SHR(_n), DPP_ALL_ROWS_BANKS | DPP_BC
    %assign _n _n * 2
    %endrep
    G1250_V_PERMLANEX16_B32 17, R_VSRC(16), R_NEG(1), R_NEG(1), V3_OPSEL(1)
    R4_S_MOV_B32_LIT     S_EXEC_LO, 0xFFFF0000
    R4_V_ADD_NC_U32_E32  16, R_VSRC(17), 16
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    G1250_V_SUB_NC_U32_E32 16, R_VSRC(16), 11
    ; s40 = number of bins with a running count below K = the bin that reaches K
    %assign _i 0
    %rep 8
    R4_V_ADD_NC_U32_E32  (4 + _i), R_VSRC(16), (4 + _i)
    G1250_V_CMP_GT_U32_E64 (32 + _i), 16, R_VSRC(4 + _i)
    %assign _i _i + 1
    %endrep
    WAIT_VA
    R4_S_MOV_B32         40, R_IMM(0)
    %assign _i 0
    %rep 8
    G1250_S_BCNT1_I32_B32 41, (32 + _i)
    R4_S_ADD_CO_U32      40, 40, 41
    %assign _i _i + 1
    %endrep
    ; threshold = lo + e * (1 - 2^-10), e = lower edge of that bin; the last bin is open
    R4_S_ADD_CO_U32      41, 40, R_IMM(1)
    R4_S_LSHL_B32        41, 41, R_IMM(BIN_SHIFT)
    R4_S_SUB_CO_U32      42, S_DBITS, 41            ; scc = borrow
    G1250_S_CSELECT_B32  42, R_IMM(0), 42
    R4_S_MOV_B32_LIT     41, 255
    R4_S_CMP_LT_U32      40, 41
    G1250_S_CSELECT_B32  42, 42, R_IMM(0)
    R4_S_MOV_B32_LIT     41, 0x3F7FC000
    G1250_S_MUL_F32      42, 42, 41
    G1250_S_ADD_F32      S_THR, S_LO, 42

    %assign _g 0
    %rep 8
    G1250_ENC_VOPC       0x13, S_THR, (V_G + _g), 0         ; v_cmp_le_f32
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    .group_done %+ _g
    %assign _q 0
    %rep 8
    %assign _j 8 * _g + _q
    G1250_ENC_VOPC       0x13, S_THR, (V_D + _j), 0
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .reg_done %+ _j
    APPEND               _j
.reg_done %+ _j:
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    %assign _q _q + 1
    %endrep
.group_done %+ _g:
    %assign _g _g + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_DS_LOAD_B32       4, V_ZERO, L_CNT
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 18, 4                    ; survivors
    WAIT_VA
    R4_S_CMP_LT_U32      18, 16
    R4_S_CBRANCH_SCC1    .fallback
    R4_S_MOV_B32_LIT     41, CAP + 1
    R4_S_CMP_LT_U32      18, 41
    R4_S_CBRANCH_SCC0    .fallback

    ; rank of survivor t: count the larger keys, 32 at a time
    R4_S_LSHL_B32        41, S_WAVE, R_IMM(5)
    R4_S_CMP_LT_U32      41, 18
    R4_S_CBRANCH_SCC0    .ranked
    R4_V_LSHLREV_B32_E32 9, R_IMM(3), 0
    R4_V_MOV_B32_E32     8, R_IMM(0)
    WAIT_VA
    G1250_DS_LOAD_B64    6, 9, L_SURV
    R4_S_MOV_B32         19, R_IMM(0)
.rank_chunk:
    WAIT_VM
    R4_V_ADD_NC_U32_E32  10, 19, V_LANE
    R4_V_LSHLREV_B32_E32 9, R_IMM(3), 10
    WAIT_VA
    G1250_DS_LOAD_B64    4, 9, L_SURV
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_U32_E32  18, 10
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4             ; past the end: key 0
    R4_V_CNDMASK_B32_E32 5, R_IMM(0), 5
    %assign _l 0
    %rep 32
    G1250_V_READLANE_B32 (32 + 2 * _l), R_VSRC(4), R_IMM(_l)
    G1250_V_READLANE_B32 (33 + 2 * _l), R_VSRC(5), R_IMM(_l)
    %assign _l _l + 1
    %endrep
    WAIT_VA
    %assign _l 0
    %rep 32
    G1250_ENC_VOPC       0x5C, (32 + 2 * _l), 6, 0          ; v_cmp_gt_u64
    G1250_ENC_VOP2       0x20, 8, R_IMM(0), 8, 0            ; v_add_co_ci_u32: rank += vcc
    %assign _l _l + 1
    %endrep
    R4_S_ADD_CO_U32      19, 19, R_IMM(32)
    R4_S_CMP_LT_U32      19, 18
    R4_S_CBRANCH_SCC1    .rank_chunk
    G1250_V_CMP_GT_U32_E64 41, 18, R_VSRC(0)
    R4_V_CMP_GT_U32_E32  16, 8
    R4_V_LSHLREV_B32_E32 9, R_IMM(3), 8
    WAIT_VA
    R4_S_AND_B32         S_EXEC_LO, S_VCC_LO, 41
    G1250_DS_STORE_B64   9, 6, L_OUT
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
.ranked:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

.out:
    R4_S_CMP_EQ_U32      S_WAVE, R_IMM(0)
    R4_S_CBRANCH_SCC0    .quit
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), V_LANE
    WAIT_VA
    G1250_DS_LOAD_B64    4, V_LANE8, L_OUT
    G1250_DS_LOAD_B64    6, V_LANE8, L_OUT + 256
    R4_DS_LOAD_B32       15, 9, L_ZW
    R4_S_WAIT_DSCNT      0
    WAVE_RED             OP2_ADD_F32, 15, 16
    R4_V_MOV_B32_E32     14, S_M
    R4_S_SUB_CO_U32      29, 14, R_IMM(1)
    KEY_TO_CAND          20, 4
    KEY_TO_CAND          22, 6
    R4_V_ADD_NC_U32_E32  10, R_IMM(32), V_LANE
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    WAIT_VA
    G1250_GLOBAL_STORE_B64 V_ZERO, 14, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_V_CMP_GT_U32_E32  16, V_LANE
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    G1250_GLOBAL_STORE_B64 V_LANE8, 20, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
    R4_V_CMP_GT_U32_E32  16, 10
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    G1250_GLOBAL_STORE_B64 V_LANE8, 22, 8, 256
    R4_S_ENDPGM

.fallback:
    %assign _j 0
    %rep 64
    ORDER_KEY            8, V_D + _j
    R4_V_MOV_B32_E32     (V_D + _j), R_VSRC(8)
    %assign _j _j + 1
    %endrep
    RESCAN
    R4_S_MOV_B32         S_ROUND, R_IMM(0)
.fb_loop:
    FB_ROUND             L_SLOT
    R4_S_CMP_LT_U32      S_ROUND, 16
    R4_S_CBRANCH_SCC0    .out
    FB_ROUND             L_SURV
    R4_S_CMP_LT_U32      S_ROUND, 16
    R4_S_CBRANCH_SCC1    .fb_loop
    R4_S_BRANCH          .out

    times 4096 dd 0xBF800000
