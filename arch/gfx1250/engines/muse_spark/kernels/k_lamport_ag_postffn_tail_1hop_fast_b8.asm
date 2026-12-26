; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ag_postffn_tail_1hop_fast_b8.asm
; Optimized 1-Hop Direct 7-Peer Lamport 5-in-1 Post-Expert Tail (Prototype)
; Exact 144B/160B kernarg ABI & bitwise parity with k_lamport_ag_postffn_tail_1hop_b8.asm
;
; Optimizations vs k_lamport_ag_postffn_tail_1hop_b8.asm:
; 1. Hide SCOPE_SYS clr_slot clears (4x B128_SYS) BEFORE .ag_spin_all so they
; drain 100% in parallel with the 8-GPU XGMI RTT (Waves 4..7 clear even
; during Waves 0..3's Phase 1!).
; 2. Prefetch post_ffn_w (v[80:95]) & res_gate_w (v[96:111]) before Phase 3a.
; 3. 4-way interleaved res_gate transcendental pipeline (4x V_EXP_F32,
; 4x V_RCP_F32, 4x V_RSQ_F32) + double-buffered x_hidden B128 loads.
; 4. Overlap next_inorm_w loads with Phase 3c LDS sum_sq reduction, and
; eliminate mid-kernel S_WAIT_STORECNT 0 (non-destructive v[32:63] pack).
;
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32, vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef LAMP_MEM_MOD
%define LAMP_MEM_MOD 0x003C0000
%endif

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

; 4-way interleaved res_gate_ffn on 4 elements:
; Args: gw0_reg (packed 2x BF16), gw1_reg (packed 2x BF16),
; x_base (4 consecutive VGPRs: x0..x3),
; y_base (4 consecutive VGPRs: y0..y3, updated in-place -> x_new)
; Uses v[112:123] (12 VGPRs) as 4-way interleaved beta/alpha/tmp.
%macro G1250_RES_GATE_4ELEM 4
    ; Unpack 4 BF16 gate weights -> v112..v115
    R4_V_LSHLREV_B32_E32 112, R_IMM(16), %1
    R4_V_AND_B32_E32     113, 29, %1
    R4_V_LSHLREV_B32_E32 114, R_IMM(16), %2
    R4_V_AND_B32_E32     115, 29, %2

    ; * inv_temp (s23) * (-log2(e)) (s53)
    R4_V_MUL_F32_E32     112, 23, 112
    R4_V_MUL_F32_E32     113, 23, 113
    R4_V_MUL_F32_E32     114, 23, 114
    R4_V_MUL_F32_E32     115, 23, 115

    R4_V_MUL_F32_E32     112, 53, 112
    R4_V_MUL_F32_E32     113, 53, 113
    R4_V_MUL_F32_E32     114, 53, 114
    R4_V_MUL_F32_E32     115, 53, 115

    ; 4x back-to-back V_EXP_F32
    R4_V_EXP_F32_E32     112, R_VSRC(112)
    R4_V_EXP_F32_E32     113, R_VSRC(113)
    R4_V_EXP_F32_E32     114, R_VSRC(114)
    R4_V_EXP_F32_E32     115, R_VSRC(115)

    R4_V_ADD_F32_E32     112, R_F1, 112
    R4_V_ADD_F32_E32     113, R_F1, 113
    R4_V_ADD_F32_E32     114, R_F1, 114
    R4_V_ADD_F32_E32     115, R_F1, 115

    ; 4x back-to-back V_RCP_F32 -> beta[0..3] in v112..v115
    R4_V_RCP_F32_E32     112, R_VSRC(112)
    R4_V_RCP_F32_E32     113, R_VSRC(113)
    R4_V_RCP_F32_E32     114, R_VSRC(114)
    R4_V_RCP_F32_E32     115, R_VSRC(115)

    ; 1 - beta^2 -> v116..v119
    R4_V_MUL_F32_E32     116, R_VSRC(112), 112
    R4_V_MUL_F32_E32     117, R_VSRC(113), 113
    R4_V_MUL_F32_E32     118, R_VSRC(114), 114
    R4_V_MUL_F32_E32     119, R_VSRC(115), 115

    R4_V_SUB_F32_E32     116, R_F1, 116
    R4_V_SUB_F32_E32     117, R_F1, 117
    R4_V_SUB_F32_E32     118, R_F1, 118
    R4_V_SUB_F32_E32     119, R_F1, 119

    R4_V_MAX_NUM_F32_E32 116, 55, 116
    R4_V_MAX_NUM_F32_E32 117, 55, 117
    R4_V_MAX_NUM_F32_E32 118, 55, 118
    R4_V_MAX_NUM_F32_E32 119, 55, 119

    ; 4x back-to-back V_RSQ_F32 -> v120..v123
    R4_V_RSQ_F32_E32     120, R_VSRC(116)
    R4_V_RSQ_F32_E32     121, R_VSRC(117)
    R4_V_RSQ_F32_E32     122, R_VSRC(118)
    R4_V_RSQ_F32_E32     123, R_VSRC(119)

    ; alpha = (1-beta^2) * rsq(1-beta^2)
    R4_V_MUL_F32_E32     116, R_VSRC(116), 120
    R4_V_MUL_F32_E32     117, R_VSRC(117), 121
    R4_V_MUL_F32_E32     118, R_VSRC(118), 122
    R4_V_MUL_F32_E32     119, R_VSRC(119), 123

    ; x_new = alpha * x_old + beta * y
    R4_V_MUL_F32_E32     116, R_VSRC(116), (%3 + 0)
    R4_V_MUL_F32_E32     117, R_VSRC(117), (%3 + 1)
    R4_V_MUL_F32_E32     118, R_VSRC(118), (%3 + 2)
    R4_V_MUL_F32_E32     119, R_VSRC(119), (%3 + 3)

    R4_V_FMAC_F32_E32    116, R_VSRC(112), (%4 + 0)
    R4_V_FMAC_F32_E32    117, R_VSRC(113), (%4 + 1)
    R4_V_FMAC_F32_E32    118, R_VSRC(114), (%4 + 2)
    R4_V_FMAC_F32_E32    119, R_VSRC(115), (%4 + 3)

    R4_V_MOV_B32_E32     (%4 + 0), R_VSRC(116)
    R4_V_MOV_B32_E32     (%4 + 1), R_VSRC(117)
    R4_V_MOV_B32_E32     (%4 + 2), R_VSRC(118)
    R4_V_MOV_B32_E32     (%4 + 3), R_VSRC(119)

    R4_V_FMAC_F32_E32    2, R_VSRC(116), 116
    R4_V_FMAC_F32_E32    2, R_VSRC(117), 117
    R4_V_FMAC_F32_E32    2, R_VSRC(118), 118
    R4_V_FMAC_F32_E32    2, R_VSRC(119), 119
%endmacro

GFX1250_KERNEL_DESC 256, 144, 32, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    R4_S_OR_B32          54, 14, 15                 ; next_inorm_w != 0 flag

    ; Load own inbox pointer into s[48:49]
    R4_S_MOV_B32_LIT     25, 0x50
    R4_S_LSHL_B32        24, 18, R_IMM(3)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      26, 0, 24
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0

    ; Advance per-token pointers
    R4_S_LSHL_B32        24, 2, R_IMM(15)
    R4_S_LSHL_B32        25, 2, R_IMM(14)
    R4_S_LSHL_B32        26, 2, R_IMM(12)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        50, 16, R_IMM(11)          ; s50 = msg_bytes = B * 2048
    R4_S_LSHL_B32        56, 50, R_IMM(1)           ; s56 = 2 * msg_bytes
    R4_S_LSHL_B32        57, 16, R_IMM(12)          ; s57 = sk_slice_bytes = B * 4096
    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32_LIT     53, 0xBFB8AA3B
    R4_S_MOV_B32_LIT     55, 0x3A83126F

    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane
    R4_V_MOV_B32_LIT     14, 0x39000000             ; v14 = 1.0f / 8192.0f
    R4_V_MOV_B32_E32     15, R_IMM(0)

    R4_V_LSHRREV_B32_E32 2, R_IMM(7), 0
    R4_V_READFIRSTLANE_B32 52, 2                    ; s52 = wave_half (0 or 1)

    ; ========================================================================
    ; Phase 1: Split-K Reduce (sk) + 1-Hop Direct 7-Peer + Self Push (Waves 0..3)
    ; ========================================================================
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .phase2

    %assign _r 32
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32         24, 17

.sk_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_lp1

    R4_S_ADD_CO_U32      26, 6, 57
    R4_S_ADD_CO_CI_U32   27, 7, R_IMM(0)

    R4_GLOBAL_LOAD_B128  64, 1, 6,  0
    R4_GLOBAL_LOAD_B128  68, 1, 6,  16
    R4_GLOBAL_LOAD_B128  72, 1, 26, 0
    R4_GLOBAL_LOAD_B128  76, 1, 26, 16

    R4_S_ADD_CO_U32      6, 26, 57
    R4_S_ADD_CO_CI_U32   7, 27, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (64 + _j), R_VSRC(64 + _j), (72 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (64 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp2

.sk_lp1:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    R4_GLOBAL_LOAD_B128  64, 1, 6, 0
    R4_GLOBAL_LOAD_B128  68, 1, 6, 16
    R4_S_ADD_CO_U32      6, 6, 57
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (64 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp1

.sk_done:
    R4_S_MOV_B32_LIT     24, 0x50
    R4_S_ADD_CO_U32      46, 0, 24
    R4_S_ADD_CO_CI_U32   47, 1, R_IMM(0)

    R4_S_XOR_B32         25, 18, R_IMM(1)

    R4_S_LSHL_B32        24, 25, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        32, 26, 0

    %assign _k 0
    %rep 3
    R4_S_ADD_CO_U32      24, 18, R_IMM((_k + 1) * 2)
    R4_S_AND_B32         24, 24, R_IMM(7)
    R4_S_LSHL_B32        24, 24, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        (34 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    %assign _k 0
    %rep 3
    R4_S_ADD_CO_U32      24, 25, R_IMM((_k + 1) * 2)
    R4_S_AND_B32         24, 24, R_IMM(7)
    R4_S_LSHL_B32        24, 24, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        (40 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    G1250_PACK_2F32_TO_BF16_SANITIZED 16, 32, 33, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 17, 34, 35, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 18, 36, 37, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 19, 38, 39, 2, 4, 28, 29, 30, 31

    R4_S_MUL_I32         24, 18, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_S_LSHL_B32        25, 2, R_IMM(11)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_ADD_NC_U32_E32  3,  24, 11

    R4_S_WAIT_KMCNT      0

    ; 1-Hop Direct Push to ALL 7 remote peers + self
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 34, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 36, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 38, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 40, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 42, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 44, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 48, 0

    ; ========================================================================
    ; Phase 2: Issue clr_slot clears + prefetch post_ffn_w/res_gate_w BEFORE spin!
    ; ========================================================================
.phase2:
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     25, 127
    R4_V_AND_B32_E32     5, 25, 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5
    R4_S_LSHL_B32        24, 2, R_IMM(11)
    R4_S_MUL_I32         25, 52, 50
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off

    ; OPT 1: Issue 4x clr_slot B128_SYS clears NOW so they overlap XGMI RTT!
    R4_V_ADD_NC_U32_E32  9, 20, 10
    R4_V_MOV_B32_LIT     20, 0x80008000
    R4_V_MOV_B32_LIT     21, 0x80008000
    R4_V_MOV_B32_LIT     22, 0x80008000
    R4_V_MOV_B32_LIT     23, 0x80008000

    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0

    ; OPT 2: Prefetch post_ffn_w (v[80:95]) & res_gate_w (v[96:111]) during XGMI RTT!
    R4_GLOBAL_LOAD_B128  80, 11, 10, 0
    R4_GLOBAL_LOAD_B128  84, 11, 10, 4096
    R4_GLOBAL_LOAD_B128  88, 11, 10, 8192
    R4_GLOBAL_LOAD_B128  92, 11, 10, 12288

    R4_GLOBAL_LOAD_B128  96,  11, 12, 0
    R4_GLOBAL_LOAD_B128  100, 11, 12, 4096
    R4_GLOBAL_LOAD_B128  104, 11, 12, 8192
    R4_GLOBAL_LOAD_B128  108, 11, 12, 12288

    R4_V_ADD_NC_U32_E32  24, 19, 10
    R4_V_ADD_NC_U32_E32  25, 56, 24
    R4_V_ADD_NC_U32_E32  26, 56, 25
    R4_V_ADD_NC_U32_E32  27, 56, 26

    R4_S_MOV_B32_LIT     51, 0x04000000

.ag_spin_all:
    G1250_GLOBAL_LOAD_B128_SYS 64, 24, 48, 0
    G1250_GLOBAL_LOAD_B128_SYS 68, 25, 48, 0
    G1250_GLOBAL_LOAD_B128_SYS 72, 26, 48, 0
    G1250_GLOBAL_LOAD_B128_SYS 76, 27, 48, 0
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 (32 + _d * 2),     R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_all
    R4_V_AND_B32_E32     (32 + _d * 2 + 1), 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2 + 1)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_all
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .ag_got_all

.ag_spin_delay_all:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_spin_all
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ag_got_all:
    ; ========================================================================
    ; Phase 3a: post_ffn_norm (post_ffn_w ALREADY in v[80:95], zero load wait!)
    ; Also prefetch x_hidden chunk 0 (v[64:71]) right away!
    ; ========================================================================
    R4_GLOBAL_LOAD_B128  64, 1, 4, 0
    R4_GLOBAL_LOAD_B128  68, 1, 4, 16
    R4_V_MOV_B32_E32     2, R_IMM(0)

    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (80 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2),     (32 + _d * 2)
    R4_V_AND_B32_E32     4, 29, (80 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2 + 1), (32 + _d * 2 + 1)
    %assign _d _d + 1
    %endrep

    R4_WAVE32_SUM_F32    2, 112
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st1
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st1:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       112, 15, 0
    R4_DS_LOAD_B32       113, 15, 4
    R4_DS_LOAD_B32       114, 15, 8
    R4_DS_LOAD_B32       115, 15, 12
    R4_DS_LOAD_B32       116, 15, 16
    R4_DS_LOAD_B32       117, 15, 20
    R4_DS_LOAD_B32       118, 15, 24
    R4_DS_LOAD_B32       119, 15, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_ADD_F32_E32     112, R_VSRC(112), 113
    R4_V_ADD_F32_E32     114, R_VSRC(114), 115
    R4_V_ADD_F32_E32     116, R_VSRC(116), 117
    R4_V_ADD_F32_E32     118, R_VSRC(118), 119
    R4_V_ADD_F32_E32     112, R_VSRC(112), 114
    R4_V_ADD_F32_E32     116, R_VSRC(116), 118
    R4_V_ADD_F32_E32     2,   R_VSRC(112), 116

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 32
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; ========================================================================
    ; Phase 3b: Double-Buffered x_hidden + 4-Way Interleaved res_gate_ffn
    ; (res_gate_w ALREADY in v[96:111]!)
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)

    ; Chunk 0: x_hidden[0] in v[64:71]; prefetch x_hidden[1] -> v[72:79]
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_LOAD_B128  72, 1, 4, 8192
    R4_GLOBAL_LOAD_B128  76, 1, 4, 8208
    G1250_RES_GATE_4ELEM 96, 97, 64, 32
    G1250_RES_GATE_4ELEM 98, 99, 68, 36
    G1250_GLOBAL_STORE_B128 1, 32, 4, 0
    G1250_GLOBAL_STORE_B128 1, 36, 4, 16

    ; Chunk 1: x_hidden[1] in v[72:79]; prefetch x_hidden[2] -> v[64:71]
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_LOAD_B128  64, 1, 4, 16384
    R4_GLOBAL_LOAD_B128  68, 1, 4, 16400
    G1250_RES_GATE_4ELEM 100, 101, 72, 40
    G1250_RES_GATE_4ELEM 102, 103, 76, 44
    G1250_GLOBAL_STORE_B128 1, 40, 4, 8192
    G1250_GLOBAL_STORE_B128 1, 44, 4, 8208

    ; Chunk 2: x_hidden[2] in v[64:71]; prefetch x_hidden[3] -> v[72:79]
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_LOAD_B128  72, 1, 4, 24576
    R4_GLOBAL_LOAD_B128  76, 1, 4, 24592
    G1250_RES_GATE_4ELEM 104, 105, 64, 48
    G1250_RES_GATE_4ELEM 106, 107, 68, 52
    G1250_GLOBAL_STORE_B128 1, 48, 4, 16384
    G1250_GLOBAL_STORE_B128 1, 52, 4, 16400

    ; Chunk 3: x_hidden[3] in v[72:79]
    R4_S_WAIT_LOADCNT    0
    G1250_RES_GATE_4ELEM 108, 109, 72, 56
    G1250_RES_GATE_4ELEM 110, 111, 76, 60
    G1250_GLOBAL_STORE_B128 1, 56, 4, 24576
    G1250_GLOBAL_STORE_B128 1, 60, 4, 24592

    ; ========================================================================
    ; Phase 3c: Optional Next-Layer input_layernorm -> out_bf16[b, :]
    ; Overlap next_inorm_w loads with LDS barrier; NO mid-kernel S_WAIT_STORECNT!
    ; ========================================================================
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_GLOBAL_LOAD_B128  80, 11, 14, 0
    R4_GLOBAL_LOAD_B128  84, 11, 14, 4096
    R4_GLOBAL_LOAD_B128  88, 11, 14, 8192
    R4_GLOBAL_LOAD_B128  92, 11, 14, 12288

    R4_WAVE32_SUM_F32    2, 112
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st2
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st2:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       112, 15, 0
    R4_DS_LOAD_B32       113, 15, 4
    R4_DS_LOAD_B32       114, 15, 8
    R4_DS_LOAD_B32       115, 15, 12
    R4_DS_LOAD_B32       116, 15, 16
    R4_DS_LOAD_B32       117, 15, 20
    R4_DS_LOAD_B32       118, 15, 24
    R4_DS_LOAD_B32       119, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     112, R_VSRC(112), 113
    R4_V_ADD_F32_E32     114, R_VSRC(114), 115
    R4_V_ADD_F32_E32     116, R_VSRC(116), 117
    R4_V_ADD_F32_E32     118, R_VSRC(118), 119
    R4_V_ADD_F32_E32     112, R_VSRC(112), 114
    R4_V_ADD_F32_E32     116, R_VSRC(116), 118
    R4_V_ADD_F32_E32     2,   R_VSRC(112), 116

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 22
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    R4_S_WAIT_LOADCNT    0

    ; Non-destructive compute + RNE pack -> v[64:79] (does NOT touch v[32:63]!)
    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 112, R_IMM(16), (80 + _d)
    R4_V_ADD_F32_E32     112, R_F1, 112
    R4_V_MUL_F32_E32     112, R_VSRC(32 + _d * 2), 112
    R4_V_MUL_F32_E32     112, R_VSRC(112), 2

    R4_V_AND_B32_E32     113, 29, (80 + _d)
    R4_V_ADD_F32_E32     113, R_F1, 113
    R4_V_MUL_F32_E32     113, R_VSRC(32 + _d * 2 + 1), 113
    R4_V_MUL_F32_E32     113, R_VSRC(113), 2

    G1250_PACK_2F32_TO_BF16_RO (64 + _d), 112, 113, 114, 115, 116, 28, 29
    %assign _d _d + 1
    %endrep

    G1250_GLOBAL_STORE_B128 11, 64, 8, 0
    G1250_GLOBAL_STORE_B128 11, 68, 8, 4096
    G1250_GLOBAL_STORE_B128 11, 72, 8, 8192
    G1250_GLOBAL_STORE_B128 11, 76, 8, 12288

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
