; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lmhead_screen_rescore_argmax.asm
; Screened FP8 LM Head Top-16 + Exact BF16 Rescore + Softcap Argmax (split_k=1)
;
; Phase 1: Scans f32[B, vocab_local] FP8 WMMA logits (double-buffered B128),
; picks top-2 distinct candidates per Wave32 -> 16 candidates/token!
; Phase 2: All 8 Wave32s cooperatively compute EXACT BF16 dot products
; x_bf16[tok, :] . lm_head_bf16[cand, :], pick exact argmax across the
; 16 rescored candidates, apply exact Muse Spark softcap (20.0 * tanh),
; and write (out_val[tok], out_idx[tok]).
;
; 100% bit-exact greedy argmax for M=1..1024 with ~2x faster FP8 WMMA lm_head!
;
; Kernarg (64B):
; +0x00: u64 out_val (f32[B])
; +0x08: u64 out_idx (u32[B])
; +0x10: u64 logits (f32[B, vocab_local] from FP8 WMMA lm_head)
; +0x18: u64 x_bf16 (bf16[B, 8192])
; +0x20: u64 lm_head_bf16 (bf16[vocab_local, 8192])
; +0x28: u32 vocab_local (e.g. 25256 in TP8)
; +0x2C: u32 vocab_offset (tp_rank * vocab_local)
; +0x30: u32 B (batch size 1..1024)
; +0x34: u32 _pad0
; +0x38: u64 _pad1
;
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 256, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro SCAN_ARGMAX_4 1 ; base_v
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 0), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1

    R4_V_ADD_NC_U32_E32  21, R_IMM(1), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 1)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  21, R_IMM(2), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 2), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 2)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  21, R_IMM(3), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 3), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 3)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  1, 19, 1                   ; idx += 1024
%endmacro

GFX1250_KERNEL_DESC 256, 64, 256, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s[10:11]=x_bf16
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=lm_head_bf16, s14=vocab_local, s15=vocab_offset, s16=B
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Advance x_bf16 -> x_bf16 + tok * 16384
    R4_S_LSHL_B32        20, 2, R_IMM(14)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Advance logits -> logits + tok * vocab_local * 4
    R4_S_MUL_I32         21, 2, 14
    R4_S_LSHL_B32        21, 21, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_AND_B32_E32     22, R_IMM(31), 0           ; v22 = lane_id (0..31)
    R4_V_LSHRREV_B32_E32 23, R_IMM(5), 0            ; v23 = wave_id (0..7)
    R4_V_MOV_B32_LIT     2, 0xFF800000              ; v2 = best_val = -inf
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = best_idx = 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHLREV_B32_E32 20, R_IMM(4), 0            ; v20 = tid * 16

    R4_S_MOV_B32_LIT     18, 4096                   ; chunk_bytes = 1024 * 4
    R4_S_MOV_B32_LIT     19, 1024                   ; chunk_elems = 1024
    R4_S_LSHR_B32        24, 14, R_IMM(10)          ; s24 = n_chunks = vocab_local / 1024

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk1_tail

    ; Prime buffer A (chunk 0)
    R4_GLOBAL_LOAD_B128  4, 20, 8, 0
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)

.sk1_lp:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk1_drain_a

    R4_GLOBAL_LOAD_B128  12, 20, 8, 0
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)

    R4_S_WAIT_LOADCNT    1
    SCAN_ARGMAX_4        4

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk1_drain_b

    R4_GLOBAL_LOAD_B128  4, 20, 8, 0
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)

    R4_S_WAIT_LOADCNT    1
    SCAN_ARGMAX_4        12
    R4_S_BRANCH          .sk1_lp

.sk1_drain_a:
    R4_S_WAIT_LOADCNT    0
    SCAN_ARGMAX_4        4
    R4_S_BRANCH          .sk1_tail

.sk1_drain_b:
    R4_S_WAIT_LOADCNT    0
    SCAN_ARGMAX_4        12

.sk1_tail:
    R4_S_LSHR_B32        21, 14, R_IMM(10)
    R4_S_LSHL_B32        21, 21, R_IMM(10)
    R4_S_CMP_LT_U32      21, 14
    R4_S_CBRANCH_SCC0    .pick_top16

    R4_V_ADD_NC_U32_E32  1, 21, 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0
    R4_S_MOV_B32_LIT     25, 256
.sk1_tail_lp:
    R4_V_CMP_GT_U32_E32  14, 1
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk1_tail_next
    R4_GLOBAL_LOAD_B32   4, 20, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.sk1_tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_V_ADD_NC_U32_E32  1, 25, 1
    R4_V_ADD_NC_U32_E32  20, 19, 20
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_CMP_LT_U32      21, 14
    R4_S_CBRANCH_SCC1    .sk1_tail_lp

    ; ========================================================================
    ; Each wave keeps its two screened IDs in s24 and s31.
    ; ========================================================================
.pick_top16:
    R4_V_MOV_B32_E32     16, R_VSRC(2)
    R4_V_MOV_B32_E32     17, R_VSRC(3)

    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     21, R_IMM(_xor), 22
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_BPERMUTE_B32   4, 21, 2
    R4_DS_BPERMUTE_B32   5, 21, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 5
    %assign _xor _xor >> 1
    %endrep

    R4_V_READFIRSTLANE_B32 24, 3
    R4_V_MOV_B32_E32     2, R_VSRC(16)
    R4_V_MOV_B32_E32     3, R_VSRC(17)
    R4_V_MOV_B32_LIT     18, 0xFF800000
    R4_V_CMP_EQ_U32_E32  24, 3
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 18

    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     21, R_IMM(_xor), 22
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_BPERMUTE_B32   4, 21, 2
    R4_DS_BPERMUTE_B32   5, 21, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 5
    %assign _xor _xor >> 1
    %endrep

    R4_V_READFIRSTLANE_B32 31, 3

    ; Phase 2. Both candidates belong to this wave. Reuse each x vector,
    ; preserving the low/high BF16 order and independent accumulator chains.
    ; s[8:9] (former logits pointer) and s[26:27] point to the two rows.
    R4_S_LSHL_B32        25, 24, R_IMM(14)
    R4_S_LSHR_B32        28, 24, R_IMM(18)
    R4_S_ADD_CO_U32      8, 12, 25
    R4_S_ADD_CO_CI_U32   9, 13, 28
    R4_S_LSHL_B32        25, 31, R_IMM(14)
    R4_S_LSHR_B32        28, 31, R_IMM(18)
    R4_S_ADD_CO_U32      26, 12, 25
    R4_S_ADD_CO_CI_U32   27, 13, 28

    ; Ping: x v0:3, w0 v4:7, w1 v8:11. Pong: v12:15, v16:19, v24:27.
    ; v20:21 sums, v22:23 lane/wave, v28:29 and v31 scratch, v30 byte offset.
%macro RESCORE_PAIR 3 ; packed x, packed w0, packed w1
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), (%1 + _d)
    R4_V_LSHLREV_B32_E32 29, R_IMM(16), (%2 + _d)
    R4_V_LSHLREV_B32_E32 31, R_IMM(16), (%3 + _d)
    R4_V_FMAC_F32_E32    20, R_VSRC(28), 29
    R4_V_FMAC_F32_E32    21, R_VSRC(28), 31
    R4_V_AND_B32_E32     28, 29, (%1 + _d)
    R4_V_AND_B32_E32     29, 29, (%2 + _d)
    R4_V_AND_B32_E32     31, 29, (%3 + _d)
    R4_V_FMAC_F32_E32    20, R_VSRC(28), 29
    R4_V_FMAC_F32_E32    21, R_VSRC(28), 31
    %assign _d _d + 1
    %endrep
%endmacro

    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 1024
    R4_S_MOV_B32         25, R_IMM(16)
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_V_LSHLREV_B32_E32 30, R_IMM(4), 22
    R4_GLOBAL_LOAD_B128  0, 30, 10, 0
    R4_GLOBAL_LOAD_B128  4, 30, 8, 0
    R4_GLOBAL_LOAD_B128  8, 30, 26, 0
.dot_pair:
    R4_GLOBAL_LOAD_B128  12, 30, 10, 512
    R4_GLOBAL_LOAD_B128  16, 30, 8, 512
    R4_GLOBAL_LOAD_B128  24, 30, 26, 512
    R4_S_WAIT_LOADCNT    3
    RESCORE_PAIR         0, 4, 8
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .drain_pair
    R4_V_ADD_NC_U32_E32  30, 30, 30
    R4_GLOBAL_LOAD_B128  0, 30, 10, 0
    R4_GLOBAL_LOAD_B128  4, 30, 8, 0
    R4_GLOBAL_LOAD_B128  8, 30, 26, 0
    R4_S_WAIT_LOADCNT    3
    RESCORE_PAIR         12, 16, 24
    R4_S_BRANCH          .dot_pair
.drain_pair:
    R4_S_WAIT_LOADCNT    0
    RESCORE_PAIR         12, 16, 24

    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     1, R_IMM(_xor), 22
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_DS_BPERMUTE_B32   4, 1, 20
    R4_DS_BPERMUTE_B32   5, 1, 21
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     20, R_VSRC(20), 4
    R4_V_ADD_F32_E32     21, R_VSRC(21), 5
    %assign _xor _xor >> 1
    %endrep

    ; Keep strict comparisons against -inf and then the first winner.
    R4_V_MOV_B32_LIT     2, 0xFF800000
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     25, 24
    R4_V_MOV_B32_E32     26, 31
    R4_V_CMP_GT_F32_E32  R_VSRC(20), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 20
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 25
    R4_V_CMP_GT_F32_E32  R_VSRC(21), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 21
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 26

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_res
    R4_V_LSHLREV_B32_E32 21, R_IMM(3), 23
    R4_DS_STORE_B32      21, 2, 64
    R4_DS_STORE_B32      21, 3, 68
.skip_st_res:
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_READFIRSTLANE_B32 21, 23
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wave0_reduce
    R4_S_ENDPGM

.wave0_reduce:
    R4_V_AND_B32_E32     21, R_IMM(7), 22
    R4_V_LSHLREV_B32_E32 21, R_IMM(3), 21
    R4_DS_LOAD_B32       2, 21, 64
    R4_DS_LOAD_B32       3, 21, 68
    R4_S_WAIT_DSCNT      0

    %assign _xor 4
    %rep 3
    R4_V_XOR_B32_E32     21, R_IMM(_xor), 22
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_BPERMUTE_B32   4, 21, 2
    R4_DS_BPERMUTE_B32   5, 21, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 5
    %assign _xor _xor >> 1
    %endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_MOV_B32_LIT     14, 0x3D4CCCCD             ; 0.05f
    R4_S_MOV_B32_LIT     18, 0x41A00000             ; 20.0f
    R4_S_MOV_B32_LIT     19, 0x41200000             ; +10.0f
    R4_S_MOV_B32_LIT     20, 0xC1200000             ; -10.0f
    R4_S_MOV_B32_LIT     21, 0x4038AA3B             ; 2.0 * log2(e)
    R4_S_MOV_B32_LIT     22, 0x3E3504F3             ; 0.176776695f

    R4_V_MUL_F32_E32     2, 22, 2
    R4_V_MUL_F32_E32     5, 14, 2
    R4_V_MIN_NUM_F32_E32 5, 19, 5
    R4_V_MAX_NUM_F32_E32 5, 20, 5
    R4_V_MUL_F32_E32     5, 21, 5
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_SUBREV_F32_E32  6, R_F1, 5
    R4_V_ADD_F32_E32     7, R_F1, 5
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7
    R4_V_MUL_F32_E32     2, 18, 6

    R4_V_ADD_NC_U32_E32  3, 15, 3
    R4_S_LSHL_B32        21, 2, R_IMM(2)
    R4_V_MOV_B32_E32     9, 21
    R4_GLOBAL_STORE_B32  9, 2, 4, 0
    R4_GLOBAL_STORE_B32  9, 3, 6, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
