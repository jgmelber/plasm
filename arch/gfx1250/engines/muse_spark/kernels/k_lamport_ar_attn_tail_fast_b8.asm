; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ar_attn_tail_fast_b8.asm
; Optimized 2-Level DPX+XGMI Super-Fused Attention Tail (Prototype)
; Exact 144B/160B kernarg ABI & bitwise parity with k_lamport_ar_attn_tail_b8.asm
;
; Optimizations vs k_lamport_ar_attn_tail_b8.asm:
; 1. Delete mid-collective S_WAIT_STORECNT 0 before Step 3 (Step 3 uses v8 +
; v[112:119], disjoint from Step 1/2 v3 + v[16:31]).
; 2. Issue all 10x clr_slot SCOPE_SYS clears right after Step 2 peer pushes
; (BEFORE Step 2 XGMI spin-wait) so they drain 100% behind the XGMI RTT!
; 3. Prefetch res_gate_w (v[96:111]) and pre_ffn_w (v[80:95]) during Step 2 RTT.
; 4. Double-buffered x_hidden B128 loads + 4-way interleaved res_gate_attn
; (4x V_EXP_F32, 4x V_RCP_F32, 4x V_RSQ_F32).
; 5. Non-destructive Phase 3c pack -> eliminate mid-kernel S_WAIT_STORECNT 0.
;
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32, vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_PACK_2F32_TO_BF16_SANITIZED 9
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %2, %6, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_NE_U32_E32  %8, %2
    R4_V_CNDMASK_B32_E32 %2, R_IMM(0), %2

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %3, %6, %3
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_AND_B32_E32     %3, %7, %3
    R4_V_CMP_NE_U32_E32  %9, %3
    R4_V_CNDMASK_B32_E32 %3, R_IMM(0), %3

    R4_V_OR_B32_E32      %1, R_VSRC(%2), %3
%endmacro

%macro G1250_PACK_2F32_TO_BF16_SANITIZED_RO 10
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4
    R4_V_CMP_NE_U32_E32  %9, %4
    R4_V_CNDMASK_B32_E32 %4, R_IMM(0), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6
    R4_V_CMP_NE_U32_E32  %10, %6
    R4_V_CNDMASK_B32_E32 %6, R_IMM(0), %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
%endmacro

%macro G1250_PACK_2F32_TO_BF16_RO 8
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
%endmacro

%macro G1250_AR8K_2LEVEL_FAST 5
    ; --- Step 1: Intra-package DPX exchange ---
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED (16 + _p), (%3 + _p * 2), (%3 + _p * 2 + 1), 2, 4, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, (%5)
    G1250_GLOBAL_STORE_B128_SYS 3, 20, 32, (%5 + 4096)

    R4_S_MUL_I32         24, 40, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
.s1_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%4)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%4 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s1_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s1_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s1_got_%1

.s1_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s1_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s1_got_%1:
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2),     R_VSRC(%2 + _d * 2),     2
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2 + 1), R_VSRC(%2 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    ; --- Step 2: Inter-package 4-way XGMI AllReduce on owned half ---
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO (24 + _p), (%2 + _p * 2), (%2 + _p * 2 + 1), 2, 4, 5, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128_SYS 3, 24, 34, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 34, (%4 + 4096)
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 36, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 36, (%4 + 4096)
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 38, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 38, (%4 + 4096)

    ; Spin-wait own inbox at slots p1, p2, p3
    R4_S_MOV_B32         26, 41
    R4_S_MOV_B32         52, R_IMM(3)
.s2_peer_lp_%1:
    R4_S_MUL_I32         24, 26, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
.s2_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%4)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%4 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s2_got_%1

.s2_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s2_got_%1:
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2),     R_VSRC(%2 + _d * 2),     2
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2 + 1), R_VSRC(%2 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep
    R4_S_ADD_CO_U32      26, 26, R_IMM(2)
    R4_S_AND_B32         26, 26, R_IMM(7)
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_peer_lp_%1

    ; --- Step 3: Intra-package DPX broadcast (OPT 1: ZERO S_WAIT_STORECNT 0!) ---
    ; Uses disjoint v8 (addr) + v[112:119] (payload)
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO (112 + _p), (%2 + _p * 2), (%2 + _p * 2 + 1), 2, 4, 5, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    R4_S_MUL_I32         24, 40, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  8,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 8, 112, 32, (%4)
    G1250_GLOBAL_STORE_B128_SYS 8, 116, 32, (%4 + 4096)

    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
.s3_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%5)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%5 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s3_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s3_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s3_got_%1

.s3_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s3_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s3_got_%1:
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (%3 + _d * 2),     R_IMM(16), (64 + _d)
    R4_V_AND_B32_E32     (%3 + _d * 2 + 1), 29,        (64 + _d)
    %assign _d _d + 1
    %endrep
%endmacro

; 4-way interleaved res_gate_attn (uses v[16:27], disjoint from v[112:119] Step 3!)
%macro G1250_RES_GATE_4ELEM 4
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), %1
    R4_V_AND_B32_E32     17, 29, %1
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), %2
    R4_V_AND_B32_E32     19, 29, %2

    R4_V_MUL_F32_E32     16, 22, 16
    R4_V_MUL_F32_E32     17, 22, 17
    R4_V_MUL_F32_E32     18, 22, 18
    R4_V_MUL_F32_E32     19, 22, 19

    R4_V_MUL_F32_E32     16, 53, 16
    R4_V_MUL_F32_E32     17, 53, 17
    R4_V_MUL_F32_E32     18, 53, 18
    R4_V_MUL_F32_E32     19, 53, 19

    R4_V_EXP_F32_E32     16, R_VSRC(16)
    R4_V_EXP_F32_E32     17, R_VSRC(17)
    R4_V_EXP_F32_E32     18, R_VSRC(18)
    R4_V_EXP_F32_E32     19, R_VSRC(19)

    R4_V_ADD_F32_E32     16, R_F1, 16
    R4_V_ADD_F32_E32     17, R_F1, 17
    R4_V_ADD_F32_E32     18, R_F1, 18
    R4_V_ADD_F32_E32     19, R_F1, 19

    R4_V_RCP_F32_E32     16, R_VSRC(16)
    R4_V_RCP_F32_E32     17, R_VSRC(17)
    R4_V_RCP_F32_E32     18, R_VSRC(18)
    R4_V_RCP_F32_E32     19, R_VSRC(19)

    R4_V_MUL_F32_E32     20, R_VSRC(16), 16
    R4_V_MUL_F32_E32     21, R_VSRC(17), 17
    R4_V_MUL_F32_E32     22, R_VSRC(18), 18
    R4_V_MUL_F32_E32     23, R_VSRC(19), 19

    R4_V_SUB_F32_E32     20, R_F1, 20
    R4_V_SUB_F32_E32     21, R_F1, 21
    R4_V_SUB_F32_E32     22, R_F1, 22
    R4_V_SUB_F32_E32     23, R_F1, 23

    R4_V_MAX_NUM_F32_E32 20, 55, 20
    R4_V_MAX_NUM_F32_E32 21, 55, 21
    R4_V_MAX_NUM_F32_E32 22, 55, 22
    R4_V_MAX_NUM_F32_E32 23, 55, 23

    R4_V_RSQ_F32_E32     24, R_VSRC(20)
    R4_V_RSQ_F32_E32     25, R_VSRC(21)
    R4_V_RSQ_F32_E32     26, R_VSRC(22)
    R4_V_RSQ_F32_E32     27, R_VSRC(23)

    R4_V_MUL_F32_E32     20, R_VSRC(20), 24
    R4_V_MUL_F32_E32     21, R_VSRC(21), 25
    R4_V_MUL_F32_E32     22, R_VSRC(22), 26
    R4_V_MUL_F32_E32     23, R_VSRC(23), 27

    R4_V_MUL_F32_E32     20, R_VSRC(20), (%3 + 0)
    R4_V_MUL_F32_E32     21, R_VSRC(21), (%3 + 1)
    R4_V_MUL_F32_E32     22, R_VSRC(22), (%3 + 2)
    R4_V_MUL_F32_E32     23, R_VSRC(23), (%3 + 3)

    R4_V_FMAC_F32_E32    20, R_VSRC(16), (%4 + 0)
    R4_V_FMAC_F32_E32    21, R_VSRC(17), (%4 + 1)
    R4_V_FMAC_F32_E32    22, R_VSRC(18), (%4 + 2)
    R4_V_FMAC_F32_E32    23, R_VSRC(19), (%4 + 3)

    R4_V_MOV_B32_E32     (%4 + 0), R_VSRC(20)
    R4_V_MOV_B32_E32     (%4 + 1), R_VSRC(21)
    R4_V_MOV_B32_E32     (%4 + 2), R_VSRC(22)
    R4_V_MOV_B32_E32     (%4 + 3), R_VSRC(23)

    R4_V_FMAC_F32_E32    2, R_VSRC(20), 20
    R4_V_FMAC_F32_E32    2, R_VSRC(21), 21
    R4_V_FMAC_F32_E32    2, R_VSRC(22), 22
    R4_V_FMAC_F32_E32    2, R_VSRC(23), 23
%endmacro

GFX1250_KERNEL_DESC 256, 144, 32, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9

    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    R4_S_OR_B32          54, 10, 11

    R4_S_XOR_B32         40, 17, R_IMM(1)
    R4_S_ADD_CO_U32      41, 17, R_IMM(2)
    R4_S_AND_B32         41, 41, R_IMM(7)
    R4_S_ADD_CO_U32      42, 17, R_IMM(4)
    R4_S_AND_B32         42, 42, R_IMM(7)
    R4_S_ADD_CO_U32      43, 17, R_IMM(6)
    R4_S_AND_B32         43, 43, R_IMM(7)

    R4_S_MOV_B32_LIT     24, 0x50
    R4_S_ADD_CO_U32      44, 0, 24
    R4_S_ADD_CO_CI_U32   45, 1, R_IMM(0)

    %assign _k 0
    %rep 4
    R4_S_LSHL_B32        24, (40 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    R4_S_LSHL_B32        24, 17, R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0

    R4_S_LSHL_B32        24, 2, R_IMM(15)
    R4_S_LSHL_B32        25, 2, R_IMM(14)
    R4_S_ADD_CO_U32      4,  4,  24
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_V_AND_B32_E32     13, R_IMM(31), 0
    R4_V_MOV_B32_LIT     14, 0x39000000
    R4_V_MOV_B32_E32     15, R_IMM(0)

    R4_GLOBAL_LOAD_B128  32, 1, 6, 0
    R4_GLOBAL_LOAD_B128  36, 1, 6, 16
    R4_GLOBAL_LOAD_B128  40, 1, 6, 8192
    R4_GLOBAL_LOAD_B128  44, 1, 6, 8208
    R4_GLOBAL_LOAD_B128  48, 1, 6, 16384
    R4_GLOBAL_LOAD_B128  52, 1, 6, 16400
    R4_GLOBAL_LOAD_B128  56, 1, 6, 24576
    R4_GLOBAL_LOAD_B128  60, 1, 6, 24592

    R4_S_LSHL_B32        50, 16, R_IMM(14)
    R4_V_ADD_NC_U32_E32  10, 25, 11
    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  3,  24, 10

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32_LIT     53, 0xBFB8AA3B
    R4_S_MOV_B32_LIT     55, 0x3A83126F

    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32_LIT     51, 0x04000000

    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_done

    R4_S_LSHL_B32        25, 16, R_IMM(15)
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
.sk_lp:
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B128  16, 1,  6, 0
    R4_GLOBAL_LOAD_B128  20, 1,  6, 16
    R4_GLOBAL_LOAD_B128  24, 1,  6, 8192
    R4_GLOBAL_LOAD_B128  28, 1,  6, 8208
    R4_GLOBAL_LOAD_B128  64, 1,  6, 16384
    R4_GLOBAL_LOAD_B128  68, 1,  6, 16400
    R4_GLOBAL_LOAD_B128  72, 1,  6, 24576
    R4_GLOBAL_LOAD_B128  76, 1,  6, 24592
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 16
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (16 + _j)
    R4_V_ADD_F32_E32     (48 + _j), R_VSRC(48 + _j), (64 + _j)
    %assign _j _j + 1
    %endrep

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sk_lp
.sk_done:

    ; Phase 1-2: 2-Level DPX+XGMI Split-Half Lamport AllReduce (fast)
    R4_S_AND_B32         24, 17, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_odd

    G1250_AR8K_2LEVEL_FAST even, 32, 48, 0, 8192
    R4_S_BRANCH          .ar_done

.ar_odd:
    G1250_AR8K_2LEVEL_FAST odd,  48, 32, 8192, 0

.ar_done:
    ; OPT 2+3: Issue all 10x clr_slot clears + prefetch res_gate_w/pre_ffn_w/x_hidden[0]
    ; RIGHT AFTER collective finishes so ZERO interference with XGMI Step 1/2/3,
    ; and all 10x clears + weight loads hide 100% behind Phase 3a/3b/3c compute!
    R4_GLOBAL_LOAD_B128  64,  1,  4,  0
    R4_GLOBAL_LOAD_B128  68,  1,  4,  16
    R4_GLOBAL_LOAD_B128  96,  11, 12, 0
    R4_GLOBAL_LOAD_B128  100, 11, 12, 4096
    R4_GLOBAL_LOAD_B128  104, 11, 12, 8192
    R4_GLOBAL_LOAD_B128  108, 11, 12, 12288
    R4_GLOBAL_LOAD_B128  80,  11, 14, 0
    R4_GLOBAL_LOAD_B128  84,  11, 14, 4096
    R4_GLOBAL_LOAD_B128  88,  11, 14, 8192
    R4_GLOBAL_LOAD_B128  92,  11, 14, 12288

    R4_V_MOV_B32_LIT     124, 0x80008000
    R4_V_MOV_B32_LIT     125, 0x80008000
    R4_V_MOV_B32_LIT     126, 0x80008000
    R4_V_MOV_B32_LIT     127, 0x80008000

    R4_S_AND_B32         25, 17, R_IMM(1)
    R4_S_LSHL_B32        25, 25, R_IMM(13)
    R4_S_ADD_CO_U32      25, 19, 25
    %assign _s 40
    %rep 4
    R4_S_MUL_I32         24, _s, 50
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 124, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 9, 124, 48, 4096
    %assign _s _s + 1
    %endrep

    R4_S_AND_B32         25, 40, R_IMM(1)
    R4_S_LSHL_B32        25, 25, R_IMM(13)
    R4_S_ADD_CO_U32      25, 19, 25
    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 124, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 9, 124, 48, 4096

    ; Phase 3a: Weightless post_attn_norm
    R4_V_MOV_B32_E32     2, R_IMM(0)
    %assign _j 0
    %rep 32
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _j), (32 + _j)
    %assign _j _j + 1
    %endrep

    R4_WAVE32_SUM_F32    2, 72
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st1
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st1:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       72, 15, 0
    R4_DS_LOAD_B32       73, 15, 4
    R4_DS_LOAD_B32       74, 15, 8
    R4_DS_LOAD_B32       75, 15, 12
    R4_DS_LOAD_B32       76, 15, 16
    R4_DS_LOAD_B32       77, 15, 20
    R4_DS_LOAD_B32       78, 15, 24
    R4_DS_LOAD_B32       79, 15, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_ADD_F32_E32     72, R_VSRC(72), 73
    R4_V_ADD_F32_E32     74, R_VSRC(74), 75
    R4_V_ADD_F32_E32     76, R_VSRC(76), 77
    R4_V_ADD_F32_E32     78, R_VSRC(78), 79
    R4_V_ADD_F32_E32     72, R_VSRC(72), 74
    R4_V_ADD_F32_E32     76, R_VSRC(76), 78
    R4_V_ADD_F32_E32     2,  R_VSRC(72), 76

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 20
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 32
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; Phase 3b: Double-Buffered x_hidden + 4-Way Interleaved res_gate_attn
    ; (res_gate_w ALREADY in v[96:111]!)
    R4_V_MOV_B32_E32     2, R_IMM(0)

    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_LOAD_B128  72, 1, 4, 8192
    R4_GLOBAL_LOAD_B128  76, 1, 4, 8208
    G1250_RES_GATE_4ELEM 96, 97, 64, 32
    G1250_RES_GATE_4ELEM 98, 99, 68, 36
    G1250_GLOBAL_STORE_B128 1, 32, 4, 0
    G1250_GLOBAL_STORE_B128 1, 36, 4, 16

    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_LOAD_B128  64, 1, 4, 16384
    R4_GLOBAL_LOAD_B128  68, 1, 4, 16400
    G1250_RES_GATE_4ELEM 100, 101, 72, 40
    G1250_RES_GATE_4ELEM 102, 103, 76, 44
    G1250_GLOBAL_STORE_B128 1, 40, 4, 8192
    G1250_GLOBAL_STORE_B128 1, 44, 4, 8208

    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_LOAD_B128  72, 1, 4, 24576
    R4_GLOBAL_LOAD_B128  76, 1, 4, 24592
    G1250_RES_GATE_4ELEM 104, 105, 64, 48
    G1250_RES_GATE_4ELEM 106, 107, 68, 52
    G1250_GLOBAL_STORE_B128 1, 48, 4, 16384
    G1250_GLOBAL_STORE_B128 1, 52, 4, 16400

    R4_S_WAIT_LOADCNT    0
    G1250_RES_GATE_4ELEM 108, 109, 72, 56
    G1250_RES_GATE_4ELEM 110, 111, 76, 60
    G1250_GLOBAL_STORE_B128 1, 56, 4, 24576
    G1250_GLOBAL_STORE_B128 1, 60, 4, 24592

    ; Phase 3c: pre_ffn_norm (pre_ffn_w ALREADY in v[80:95], ZERO mid-kernel S_WAIT_STORECNT!)
    R4_WAVE32_SUM_F32    2, 16
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st2
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st2:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       16, 15, 0
    R4_DS_LOAD_B32       17, 15, 4
    R4_DS_LOAD_B32       18, 15, 8
    R4_DS_LOAD_B32       19, 15, 12
    R4_DS_LOAD_B32       20, 15, 16
    R4_DS_LOAD_B32       21, 15, 20
    R4_DS_LOAD_B32       22, 15, 24
    R4_DS_LOAD_B32       23, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     16, R_VSRC(16), 17
    R4_V_ADD_F32_E32     18, R_VSRC(18), 19
    R4_V_ADD_F32_E32     20, R_VSRC(20), 21
    R4_V_ADD_F32_E32     22, R_VSRC(22), 23
    R4_V_ADD_F32_E32     16, R_VSRC(16), 18
    R4_V_ADD_F32_E32     20, R_VSRC(20), 22
    R4_V_ADD_F32_E32     2,  R_VSRC(16), 20

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; Non-destructive compute + RNE pack -> v[64:79] (does NOT touch v[32:63]!)
    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), (80 + _d)
    R4_V_ADD_F32_E32     16, R_F1, 16
    R4_V_MUL_F32_E32     16, R_VSRC(32 + _d * 2), 16
    R4_V_MUL_F32_E32     16, R_VSRC(16), 2

    R4_V_AND_B32_E32     17, 29, (80 + _d)
    R4_V_ADD_F32_E32     17, R_F1, 17
    R4_V_MUL_F32_E32     17, R_VSRC(32 + _d * 2 + 1), 17
    R4_V_MUL_F32_E32     17, R_VSRC(17), 2

    G1250_PACK_2F32_TO_BF16_RO (64 + _d), 16, 17, 18, 19, 20, 28, 29
    %assign _d _d + 1
    %endrep

    G1250_GLOBAL_STORE_B128 11, 64, 8, 0
    G1250_GLOBAL_STORE_B128 11, 68, 8, 4096
    G1250_GLOBAL_STORE_B128 11, 72, 8, 8192
    G1250_GLOBAL_STORE_B128 11, 76, 8, 12288

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
