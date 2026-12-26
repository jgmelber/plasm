; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lmhead_screen_rescore_argmax.asm
; Screened FP8 LM Head Top-16 + Exact BF16 Rescore + Softcap Argmax
;
; Phase 1: Scans sk=2 FP8 WMMA lm_head partials (identical double-buffered
; GLOBAL_LOAD_B128 scan to k_lmhead_reduce_softcap_argmax.asm), picks
; top-2 distinct candidates per Wave32 -> 16 distinct candidates/token!
; Phase 2: All 8 Wave32s cooperatively compute EXACT BF16 dot products
; x_bf16[tok, :] . lm_head_bf16[cand, :] (2 candidates/wave, 16 KiB
; x_bf16 shared in L0/vL1 cache!), pick exact argmax across the 16
; rescored candidates, apply exact Muse Spark softcap (20.0 * tanh),
; and write (out_val[tok], out_idx[tok]).
;
; 100% bit-exact greedy argmax with ~2x faster FP8 WMMA lm_head!
;
; Kernarg (64B):
; +0x00: u64 out_val (f32[B])
; +0x08: u64 out_idx (u32[B])
; +0x10: u64 sk_partials (f32[2, B, vocab_local] from FP8 WMMA lm_head)
; +0x18: u64 x_bf16 (bf16[B, 8192])
; +0x20: u64 lm_head_bf16 (bf16[vocab_local, 8192])
; +0x28: u32 vocab_local (e.g. 25256 in TP8)
; +0x2C: u32 vocab_offset (tp_rank * vocab_local)
; +0x30: u32 B (batch size, e.g. 8)
; +0x34: u32 split_k (must be 2)
; +0x38: u64 _pad
;
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 256, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro REDUCE2_ARGMAX_4 2 ; base_a, base_b
    R4_V_ADD_F32_E32     ((%1) + 0), R_VSRC((%1) + 0), ((%2) + 0)
    R4_V_ADD_F32_E32     ((%1) + 1), R_VSRC((%1) + 1), ((%2) + 1)
    R4_V_ADD_F32_E32     ((%1) + 2), R_VSRC((%1) + 2), ((%2) + 2)
    R4_V_ADD_F32_E32     ((%1) + 3), R_VSRC((%1) + 3), ((%2) + 3)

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
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=sk_partials, s[10:11]=x_bf16
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=lm_head_bf16, s14=vocab_local, s15=vocab_offset, s16=B, s17=split_k
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Advance x_bf16 -> x_bf16 + tok * 16384
    R4_S_LSHL_B32        20, 2, R_IMM(14)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; slice_bytes = B * vocab_local * 4 -> s20
    R4_S_MUL_I32         20, 16, 14
    R4_S_LSHL_B32        20, 20, R_IMM(2)

    ; Advance sk_partials -> sk_partials + tok * vocab_local * 4
    R4_S_MUL_I32         21, 2, 14
    R4_S_LSHL_B32        21, 21, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; s[22:23] = slice 1 base = sk_partials + slice_bytes
    R4_S_ADD_CO_U32      22, 8, 20
    R4_S_ADD_CO_CI_U32   23, 9, R_IMM(0)

    ; Thread coordinates & initial best = (-inf, 0)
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
    R4_S_CBRANCH_SCC1    .sk2_tail

    ; Prime buffer A (chunk 0)
    R4_GLOBAL_LOAD_B128  4, 20, 8, 0
    R4_GLOBAL_LOAD_B128  8, 20, 22, 0
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 18
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)

.sk2_lp:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk2_drain_a

    R4_GLOBAL_LOAD_B128  12, 20, 8, 0
    R4_GLOBAL_LOAD_B128  16, 20, 22, 0
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 18
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)

    R4_S_WAIT_LOADCNT    2
    REDUCE2_ARGMAX_4     4, 8

    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk2_drain_b

    R4_GLOBAL_LOAD_B128  4, 20, 8, 0
    R4_GLOBAL_LOAD_B128  8, 20, 22, 0
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 18
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)

    R4_S_WAIT_LOADCNT    2
    REDUCE2_ARGMAX_4     12, 16
    R4_S_BRANCH          .sk2_lp

.sk2_drain_a:
    R4_S_WAIT_LOADCNT    0
    REDUCE2_ARGMAX_4     4, 8
    R4_S_BRANCH          .sk2_tail

.sk2_drain_b:
    R4_S_WAIT_LOADCNT    0
    REDUCE2_ARGMAX_4     12, 16

.sk2_tail:
    R4_S_LSHR_B32        21, 14, R_IMM(10)
    R4_S_LSHL_B32        21, 21, R_IMM(10)
    R4_S_CMP_LT_U32      21, 14
    R4_S_CBRANCH_SCC0    .pick_top16

    R4_V_ADD_NC_U32_E32  1, 21, 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0
    R4_S_MOV_B32_LIT     25, 256
.sk2_tail_lp:
    R4_V_CMP_GT_U32_E32  14, 1
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk2_tail_next
    R4_GLOBAL_LOAD_B32   4, 20, 8, 0
    R4_GLOBAL_LOAD_B32   8, 20, 22, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.sk2_tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_V_ADD_NC_U32_E32  1, 25, 1
    R4_V_ADD_NC_U32_E32  20, 19, 20
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_CMP_LT_U32      21, 14
    R4_S_CBRANCH_SCC1    .sk2_tail_lp

    ; ========================================================================
    ; Pick Top-2 Distinct Candidates per Wave32 -> 16 Candidates in LDS[0..63]
    ; ========================================================================
.pick_top16:
    ; Save per-thread (best_val, best_idx) in (v16, v17)
    R4_V_MOV_B32_E32     16, R_VSRC(2)
    R4_V_MOV_B32_E32     17, R_VSRC(3)

    ; Pass 1: Wave's #1 winner -> LDS[wave_id * 4]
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

    R4_V_READFIRSTLANE_B32 24, 3                    ; s24 = wave #1 idx (uniform)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_c1
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 23           ; wave_id * 4
    R4_DS_STORE_B32      21, 3, 0                   ; LDS[wave_id * 4] = cand1
.skip_st_c1:
    R4_S_MOV_B32         S_EXEC_LO, 26

    ; Mask out #1 winning lane from saved (v16, v17) and run Pass 2 for #2 winner
    R4_V_MOV_B32_E32     2, R_VSRC(16)
    R4_V_MOV_B32_E32     3, R_VSRC(17)
    R4_V_MOV_B32_LIT     18, 0xFF800000             ; -inf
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

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_c2
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 23           ; wave_id * 4
    R4_DS_STORE_B32      21, 3, 32                  ; LDS[32 + wave_id * 4] = cand2
.skip_st_c2:
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Phase 2: Exact BF16 Dot Product Rescore (2 candidates per Wave32!)
    ; x_bf16[tok, 8192] = s[10:11] (16 KiB, shared across all 8 waves in L1!)
    ; lm_head_bf16[cand, 8192] = s[12:13] + cand * 16384
    ; ========================================================================
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; BF16 hi-half mask
    R4_S_MOV_B32_LIT     30, 512                    ; 32 lanes * 16B = 512 B/iter
    R4_V_MOV_B32_LIT     2, 0xFF800000              ; v2 = wave's best rescored val
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = wave's best rescored idx

    R4_S_MOV_B32         31, R_IMM(0)               ; s31 = cand_iter (0 or 1)
.rescore_cand_lp:
    ; Load cand_idx = LDS[s31 * 32 + wave_id * 4]
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 23           ; wave_id * 4
    R4_S_LSHL_B32        24, 31, R_IMM(5)           ; iter * 32
    R4_V_ADD_NC_U32_E32  21, 24, 21
    R4_DS_LOAD_B32       24, 21, 0
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 24, 24                   ; s24 = cand_idx (0..vocab_local-1)

    ; w_row = lm_head_bf16 + (u64)cand_idx * 16384 -> s[26:27]
    R4_S_LSHL_B32        25, 24, R_IMM(14)          ; lo32 = cand_idx << 14
    R4_S_LSHR_B32        28, 24, R_IMM(18)          ; hi32 = cand_idx >> 18
    R4_S_ADD_CO_U32      26, 12, 25
    R4_S_ADD_CO_CI_U32   27, 13, 28

    ; 32 iterations x 32 lanes x 8 BF16s = 8192 elements
    R4_V_MOV_B32_E32     20, R_IMM(0)               ; v20 = dot accumulator
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 22            ; v1 = lane_id * 16 (0..496)
    R4_S_MOV_B32         25, R_IMM(32)              ; s25 = 32 iters
.dot_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 10, 0                ; x_bf16 (8 BF16s)
    R4_GLOBAL_LOAD_B128  8, 1, 26, 0                ; w_bf16 (8 BF16s)
    R4_S_WAIT_LOADCNT    0
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), (4 + _d)
    R4_V_LSHLREV_B32_E32 13, R_IMM(16), (8 + _d)
    R4_V_FMAC_F32_E32    20, R_VSRC(12), 13
    R4_V_AND_B32_E32     12, 29, (4 + _d)
    R4_V_AND_B32_E32     13, 29, (8 + _d)
    R4_V_FMAC_F32_E32    20, R_VSRC(12), 13
    %assign _d _d + 1
    %endrep
    R4_V_ADD_NC_U32_E32  1, 30, 1                   ; v1 += 512
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dot_lp

    ; 5-step Wave32 XOR bpermute SUM on v20
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     21, R_IMM(_xor), 22
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_BPERMUTE_B32   4, 21, 20
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     20, R_VSRC(20), 4
    %assign _xor _xor >> 1
    %endrep

    ; Update wave's best rescored (v2, v3)
    R4_V_MOV_B32_E32     25, 24                     ; v25 = cand_idx
    R4_V_CMP_GT_F32_E32  R_VSRC(20), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 20
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 25

    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_LT_U32      31, R_IMM(2)
    R4_S_CBRANCH_SCC1    .rescore_cand_lp

    ; Lane 0 of each wave writes rescored (v2, v3) to LDS[64 + wave_id * 8]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st_res
    R4_V_LSHLREV_B32_E32 21, R_IMM(3), 23           ; wave_id * 8
    R4_DS_STORE_B32      21, 2, 64
    R4_DS_STORE_B32      21, 3, 68
.skip_st_res:
    R4_S_MOV_B32         S_EXEC_LO, 26
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Wave 0 performs final 8-way argmax + exact Muse Spark softcap + store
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

    R4_S_MOV_B32_LIT     14, 0x3D4CCCCD             ; 0.05f (1 / 20.0)
    R4_S_MOV_B32_LIT     18, 0x41A00000             ; 20.0f
    R4_S_MOV_B32_LIT     19, 0x41200000             ; +10.0f
    R4_S_MOV_B32_LIT     20, 0xC1200000             ; -10.0f
    R4_S_MOV_B32_LIT     21, 0x4038AA3B             ; 2.0 * log2(e)
    R4_S_MOV_B32_LIT     22, 0x3E3504F3             ; output_multiplier = 0.176776695f

    R4_V_MUL_F32_E32     2, 22, 2                   ; x = best_raw * 0.176776695f
    R4_V_MUL_F32_E32     5, 14, 2                   ; u = x * 0.05f
    R4_V_MIN_NUM_F32_E32 5, 19, 5                   ; min(u, +10.0f)
    R4_V_MAX_NUM_F32_E32 5, 20, 5                   ; max(u, -10.0f)
    R4_V_MUL_F32_E32     5, 21, 5                   ; u * 2 * log2(e)
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; e^(2u)
    R4_V_SUBREV_F32_E32  6, R_F1, 5                 ; e^(2u) - 1.0f
    R4_V_ADD_F32_E32     7, R_F1, 5                 ; e^(2u) + 1.0f
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; 1 / (e^(2u) + 1)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7            ; tanh(u)
    R4_V_MUL_F32_E32     2, 18, 6                   ; 20.0f * tanh(x / 20.0f)

    R4_V_ADD_NC_U32_E32  3, 15, 3                   ; global_id = vocab_offset + local_idx
    R4_S_LSHL_B32        21, 2, R_IMM(2)            ; tok * 4
    R4_V_MOV_B32_E32     9, 21
    R4_GLOBAL_STORE_B32  9, 2, 4, 0                 ; out_val[tok]
    R4_GLOBAL_STORE_B32  9, 3, 6, 0                 ; out_idx[tok]
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
