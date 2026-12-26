; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_lmhead_q4k_argmax.asm
; Fused LM Head (202048 x 6656 Q4_K x Q8_1) + Partial Argmax!
;
; 3157 workgroups (3157 * 64 = 202,048 exact!), 1 Wave32 per WG:
;   - Each WG evaluates 64 vocab rows [tgid*64 .. tgid*64 + 63] in pairs of 2
;     (loading x_q8 once per pair, identical to k_q4k_gemv_r1!)
;   - Tracks (best_val, best_id) in SGPRs across all 64 rows (ties -> lowest id)
;   - Writes pval[tgid] and pid[tgid] (only 3157 entries -> 25 KB!)
;   - Optional: if logits_out != 0, ALSO writes raw dot products to logits_out[row]
;     (for unit tests / debug inspection).
;
; Kernarg (40B):
;   +0x00: u64 pval       (float[3157])
;   +0x08: u64 pid        (u32[3157])
;   +0x10: u64 W_out      (Q4_K [202048, 6656])
;   +0x18: u64 x_q8       (Q8_1 [208], 8320 B)
;   +0x20: u64 logits_out (0 => none; else float[202048])
; Launch: block_x = 32, grid_x = 3157 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 32, 0, 0x80
times (256 - 64) db 0

%macro LM_Q4K_SB_ACC 3              ; hdr_sbase, qs_v, acc_v
    R4_V_CVT_F32_F16_E32 14, (%1 + 0)
    R4_S_LSHR_B32        14, (%1 + 0), R_IMM(16)
    R4_V_CVT_F32_F16_E32 15, 14

    R4_S_AND_B32         24, (%1 + 1), 50
    R4_S_AND_B32         25, (%1 + 2), 50
    R4_S_AND_B32         26, (%1 + 3), 51
    R4_S_LSHR_B32        14, (%1 + 1), R_IMM(2)
    R4_S_AND_B32         14, 14, 52
    R4_S_OR_B32          26, 26, 14
    R4_S_LSHR_B32        27, (%1 + 3), R_IMM(4)
    R4_S_AND_B32         27, 27, 51
    R4_S_LSHR_B32        14, (%1 + 2), R_IMM(2)
    R4_S_AND_B32         14, 14, 52
    R4_S_OR_B32          27, 27, 14

    R4_V_MOV_B32_E32     18, 26
    R4_V_MOV_B32_E32     19, 27
    R4_V_CMP_LE_U32_E32  R_IMM(2), 7
    R4_V_CNDMASK_B32_E32 16, 24, 18
    R4_V_CNDMASK_B32_E32 17, 25, 19

    R4_V_BFE_U32         18, R_VSRC(16), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         19, R_VSRC(17), R_VSRC(5), R_IMM(8)
    R4_V_BFE_U32         20, R_VSRC(16), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         21, R_VSRC(17), R_VSRC(6), R_IMM(8)
    R4_V_CVT_F32_U32_E32 18, R_VSRC(18)
    R4_V_CVT_F32_U32_E32 19, R_VSRC(19)
    R4_V_CVT_F32_U32_E32 20, R_VSRC(20)
    R4_V_CVT_F32_U32_E32 21, R_VSRC(21)

    R4_V_MUL_F32_E32     18, R_VSRC(14), 18
    R4_V_MUL_F32_E32     19, R_VSRC(15), 19
    R4_V_MUL_F32_E32     20, R_VSRC(14), 20
    R4_V_MUL_F32_E32     21, R_VSRC(15), 21

    R4_V_AND_B32_E32     22, 51, %2
    R4_V_DOT4_I32_I8     23, R_VSRC(10), R_VSRC(22), R_IMM(0)
    R4_V_CVT_F32_I32_E32 23, R_VSRC(23)
    R4_V_MUL_F32_E32     24, R_VSRC(18), 8
    R4_V_FMAC_F32_E32    %3, R_VSRC(24), 23
    R4_V_MUL_F32_E32     24, R_VSRC(19), 9
    R4_V_FMAC_F32_E32    %3, 53, 24

    R4_V_LSHRREV_B32_E32 22, R_IMM(4), %2
    R4_V_AND_B32_E32     22, 51, 22
    R4_V_DOT4_I32_I8     23, R_VSRC(13), R_VSRC(22), R_IMM(0)
    R4_V_CVT_F32_I32_E32 23, R_VSRC(23)
    R4_V_MUL_F32_E32     24, R_VSRC(20), 11
    R4_V_FMAC_F32_E32    %3, R_VSRC(24), 23
    R4_V_MUL_F32_E32     24, R_VSRC(21), 12
    R4_V_FMAC_F32_E32    %3, 53, 24
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..3156)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=pval, s[6:7]=pid, s[8:9]=W_out, s[10:11]=x_q8
    R4_S_LOAD_B64        34, 0, 32                  ; s[34:35]=logits_out
    R4_S_WAIT_KMCNT      0

    ; row_base = tgid * 64; row_bytes = 26 * 144 = 3744
    R4_S_LSHL_B32        36, 2, R_IMM(6)            ; s36 = cur_row
    R4_S_MOV_B32_LIT     13, 3744                   ; row_bytes
    R4_S_MUL_I32         14, 36, 13                 ; byte offset (< 757 MB)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9] = W_row0

    R4_S_OR_B32          37, 34, 35                 ; s37 != 0 iff logits_out != 0
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_log_off
    R4_S_LSHL_B32        14, 36, R_IMM(2)
    R4_S_ADD_CO_U32      34, 34, 14
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
.no_log_off:

    R4_S_MOV_B32_LIT     16, 144
    R4_S_MOV_B32_LIT     17, 320
    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 0xBE000000

    ; Per-lane offsets
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0
    R4_V_LSHRREV_B32_E32 7, R_IMM(3), 0
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      3, R_VSRC(7), 14
    R4_V_AND_B32_E32     4, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_V_ADD_NC_U32_E32  4, R_IMM(8), 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(3), 4
    R4_V_AND_B32_E32     5, R_IMM(1), 7
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5
    R4_V_ADD_NC_U32_E32  6, R_IMM(8), 5

    ; best_val in v29 = -1e30, best_id in v30 = row_base
    R4_V_MOV_B32_LIT     29, 0xF1000000
    R4_V_MOV_B32_E32     30, 36
    R4_S_MOV_B32         38, R_IMM(0)               ; pair = 0..31 (32 pairs = 64 rows)

.pair_loop:
    ; W0_cur = s[8:9], W1_cur = W0 + 3744 -> s[18:19], x_cur = s[40:41]
    R4_S_ADD_CO_U32      18, 8, 13
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
    R4_S_MOV_B32         40, 10
    R4_S_MOV_B32         41, 11
    R4_S_MOV_B32         42, 8                      ; running W0
    R4_S_MOV_B32         43, 9

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; acc0
    R4_V_MOV_B32_E32     28, R_IMM(0)               ; acc1
    R4_S_MOV_B32         15, R_IMM(0)               ; sb = 0..25

.sb_loop:
    R4_S_LOAD_B128       20, 42, 0
    R4_S_LOAD_B128       28, 18, 0
    R4_GLOBAL_LOAD_B64   8, 3, 40, 0
    R4_GLOBAL_LOAD_B32   10, 4, 40, 0
    R4_GLOBAL_LOAD_B64   11, 3, 40, 40
    R4_GLOBAL_LOAD_B32   13, 4, 40, 40
    R4_GLOBAL_LOAD_B32   26, 2, 42, 16
    R4_GLOBAL_LOAD_B32   27, 2, 18, 16
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    LM_Q4K_SB_ACC        20, 26, 1
    LM_Q4K_SB_ACC        28, 27, 28

    R4_S_ADD_CO_U32      42, 42, 16
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 16
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, 17
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, R_IMM(26)
    R4_S_CBRANCH_SCC1    .sb_loop

    R4_WAVE32_SUM_F32    1, 14
    R4_WAVE32_SUM_F32    28, 14

    ; Update (best_val=v29, best_id=v30) in lane 0 (all lanes compare lane0's value via readfirstlane!)
    R4_V_READFIRSTLANE_B32 44, 1                    ; s44 = val0
    R4_V_READFIRSTLANE_B32 45, 28                   ; s45 = val1
    R4_V_MOV_B32_E32     14, 44                     ; v14 = val0
    R4_V_CMP_LT_F32_E32  R_VSRC(29), 14             ; best_val < val0?
    R4_V_CNDMASK_B32_E32 29, R_VSRC(29), 14
    R4_V_MOV_B32_E32     15, 36                     ; cur_row
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), 15

    R4_S_ADD_CO_U32      46, 36, R_IMM(1)           ; cur_row + 1
    R4_V_MOV_B32_E32     14, 45                     ; v14 = val1
    R4_V_CMP_LT_F32_E32  R_VSRC(29), 14             ; best_val < val1?
    R4_V_CNDMASK_B32_E32 29, R_VSRC(29), 14
    R4_V_MOV_B32_E32     15, 46
    R4_V_CNDMASK_B32_E32 30, R_VSRC(30), 15

    ; Optional raw logit store
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_log_st
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_GLOBAL_STORE_B32  14, 1, 34, 0
    R4_GLOBAL_STORE_B32  14, 28, 34, 4
    R4_S_MOV_B32         S_EXEC_LO, 47
    R4_S_ADD_CO_U32      34, 34, R_IMM(8)
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
.no_log_st:

    ; Advance W0 += 2 * 3744 = 7488, cur_row += 2
    R4_S_MOV_B32_LIT     14, 7488
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, R_IMM(2)
    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(32)
    R4_S_CBRANCH_SCC1    .pair_loop

    ; Lane 0 stores pval[tgid] and pid[tgid]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        14, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_GLOBAL_STORE_B32  14, 29, 4, 0
    R4_GLOBAL_STORE_B32  14, 30, 6, 0
    R4_S_ENDPGM
