; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/serving/kernels/k_lmhead_reduce_softcap_argmax_fsm.asm
; Serving RFC Phase 4: Fused Split-K Reduce + In-Kernel FSM Bitmasking +
; Softcap (20.0) + Local Argmax (8 Wave32s/WG, Zero Extra Launches)
;
; Extends k_lmhead_reduce_softcap_argmax.asm with optional structured-output
; FSM bitmasking at kernarg +0x28 (ZERO kernarg size increase, 48B total):
; - When fsm_bitmask_ptr == 0: executes the exact unconstrained fast path.
; - When fsm_bitmask_ptr != 0: masks any vocab token v where
; (mask[tok * V_WORDS + (v >> 5)] >> (v & 31)) & 1 == 0
; to -inf (0xFF800000) before argmax reduction, where
; V_WORDS = (vocab_local + 31) >> 5.
; - Double-buffered B32 mask prefetch overlaps with B128 logit loads in the
; split_k == 2 fast path .
;
; Kernarg (48B):
; +0x00: u64 out_val (f32[B]: local max softcapped logit, or -inf if all masked)
; +0x08: u64 out_idx (u32[B]: global token ID = vocab_offset + local_idx)
; +0x10: u64 sk_partials (f32[split_k, B, vocab_local])
; +0x18: u32 vocab_local (e.g. 25256 in TP8, 50512 in TP4)
; +0x1C: u32 vocab_offset (tp_rank * vocab_local)
; +0x20: u32 B (batch size, e.g. 1..64)
; +0x24: u32 split_k (>= 1; fast-pathed for split_k == 2)
; +0x28: u64 fsm_bitmask_ptr (0 = unconstrained; else u32[B * V_WORDS])
;
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 64, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Helper macro: apply 4-bit FSM nibble mask to v[a..a+3] using mask word in v_mask
; v25 = (tid & 7) << 2, s30 = 0xFF800000 (-inf)
%macro APPLY_FSM_MASK_4 2 ; base_a, v_mask
    R4_V_LSHRREV_B32_E32 28, R_VSRC(25), %2         ; v28 = mask_word >> ((tid & 7) * 4)
    %assign _k 0
    %rep 4
    R4_V_AND_B32_E32     29, R_IMM(1 << _k), 28     ; test bit _k
    R4_V_CMP_NE_U32_E32  R_IMM(0), 29               ; vcc_lo = allowed?
    R4_V_CNDMASK_B32_E32 ((%1) + _k), 30, ((%1) + _k) ; disallowed -> -inf (s30)
    %assign _k _k + 1
    %endrep
%endmacro

; Helper macro: sum 2 slices (v[a..a+3] += v[b..b+3]) and update per-thread argmax (v2, v3)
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

; Helper macro: sum 2 slices + FSM bitmask + argmax update
%macro REDUCE2_ARGMAX_4_FSM 3 ; base_a, base_b, v_mask
    R4_V_ADD_F32_E32     ((%1) + 0), R_VSRC((%1) + 0), ((%2) + 0)
    R4_V_ADD_F32_E32     ((%1) + 1), R_VSRC((%1) + 1), ((%2) + 1)
    R4_V_ADD_F32_E32     ((%1) + 2), R_VSRC((%1) + 2), ((%2) + 2)
    R4_V_ADD_F32_E32     ((%1) + 3), R_VSRC((%1) + 3), ((%2) + 3)

    APPLY_FSM_MASK_4     %1, %3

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

; Helper macro: update per-thread argmax (v2, v3) from v[a..a+3]
%macro ARGMAX_4 1 ; base_a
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

GFX1250_KERNEL_DESC 256, 48, 64, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (tgid)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=sk_partials, s10=vloc, s11=voff
    R4_S_LOAD_B128       12, 0, 32                  ; s12=B, s13=split_k, s[14:15]=fsm_bitmask_ptr
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Save fsm_bitmask_ptr into s[26:27] and set s28 = (fsm_bitmask_ptr != 0)
    R4_S_MOV_B32         26, 14
    R4_S_MOV_B32         27, 15
    R4_S_OR_B32          28, 26, 27                 ; s28 = 0 iff NULL
    R4_S_MOV_B32_LIT     30, 0xFF800000             ; s30 = -inf (f32)

    ; slice_bytes = B * vocab_local * 4 -> s16
    R4_S_MUL_I32         16, 12, 10
    R4_S_LSHL_B32        16, 16, R_IMM(2)           ; s16 = slice_bytes

    ; Advance p0 (s[8:9]) += tok * vocab_local * 4
    R4_S_MUL_I32         14, 2, 10
    R4_S_LSHL_B32        14, 14, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Lane and wave IDs
    R4_V_AND_B32_E32     22, R_IMM(31), 0           ; v22 = lane_id (0..31)
    R4_V_LSHRREV_B32_E32 23, R_IMM(5), 0            ; v23 = wave_id (0..7)

    ; Per-thread running (best_val = v2 = -inf, best_idx = v3 = 0)
    R4_V_MOV_B32_E32     2, 30                      ; v2 = -inf (0xFF800000)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0

    ; Common chunk setup: 256 threads * 4 F32s = 1024 elems/chunk = 4096 B/slice/chunk
    R4_S_LSHR_B32        17, 10, R_IMM(10)          ; s17 = n_chunks = vocab_local >> 10
    R4_S_MOV_B32_LIT     18, 4096                   ; s18 = 4096 B chunk stride
    R4_S_MOV_B32_LIT     19, 1024                   ; s19 = 1024 elems/chunk
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4 (first elem idx)
    R4_V_LSHLREV_B32_E32 20, R_IMM(4), 0            ; v20 = tid * 16 (B128 byte offset)

    ; If fsm_bitmask_ptr != 0, advance s[26:27] += tok * V_WORDS * 4 and setup mask offsets
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_fsm_setup

    R4_S_ADD_CO_U32      29, 10, R_IMM(31)          ; vocab_local + 31
    R4_S_LSHR_B32        29, 29, R_IMM(5)           ; s29 = V_WORDS = (vocab_local + 31) >> 5
    R4_S_MUL_I32         29, 2, 29                  ; tok * V_WORDS
    R4_S_LSHL_B32        29, 29, R_IMM(2)           ; tok * V_WORDS * 4 bytes
    R4_S_ADD_CO_U32      26, 26, 29
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)           ; s[26:27] = &fsm_bitmask_ptr[tok * V_WORDS]
    R4_S_MOV_B32_LIT     29, 128                    ; s29 = 128 B/chunk (1024 bits)
    R4_S_MOV_B32_LIT     31, 32                     ; s31 = 32 B/tail_iter (256 bits)

    ; v24 = (tid >> 3) << 2 (u32 word byte offset in 1024-bit chunk)
    ; v25 = (tid & 7) << 2 (nibble shift 0..28)
    R4_V_LSHRREV_B32_E32 24, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 24
    R4_V_AND_B32_E32     25, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 25

    ; Branch to FSM split_k == 2 fast path vs general FSM path
    R4_S_CMP_EQ_U32      13, R_IMM(2)
    R4_S_CBRANCH_SCC1    .fsm_sk2
    R4_S_BRANCH          .gen_sk

.no_fsm_setup:
    ; Fast path for unconstrained split_k == 2
    R4_S_CMP_EQ_U32      13, R_IMM(2)
    R4_S_CBRANCH_SCC0    .gen_sk

    ; ========================================================================
    ; Unconstrained Fast Path: split_k == 2 (Double-Buffered B128, 0 FSM overhead)
    ; ========================================================================
    R4_S_ADD_CO_U32      14, 8, 16                  ; s[14:15] = p1 = p0 + slice_bytes
    R4_S_ADD_CO_CI_U32   15, 9, R_IMM(0)

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk2_tail

    R4_GLOBAL_LOAD_B128  4,  20, 8,  0
    R4_GLOBAL_LOAD_B128  8,  20, 14, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)

.sk2_lp:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk2_last_a

    R4_GLOBAL_LOAD_B128  12, 20, 8,  0
    R4_GLOBAL_LOAD_B128  16, 20, 14, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_WAIT_LOADCNT    2
    REDUCE2_ARGMAX_4     4, 8

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk2_last_b

    R4_GLOBAL_LOAD_B128  4,  20, 8,  0
    R4_GLOBAL_LOAD_B128  8,  20, 14, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_WAIT_LOADCNT    2
    REDUCE2_ARGMAX_4     12, 16
    R4_S_BRANCH          .sk2_lp

.sk2_last_a:
    R4_S_WAIT_LOADCNT    0
    REDUCE2_ARGMAX_4     4, 8
    R4_S_BRANCH          .sk2_tail

.sk2_last_b:
    R4_S_WAIT_LOADCNT    0
    REDUCE2_ARGMAX_4     12, 16

.sk2_tail:
    R4_S_LSHR_B32        21, 10, R_IMM(10)
    R4_S_LSHL_B32        21, 21, R_IMM(10)          ; s21 = base = vocab_local & ~1023
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC0    .reduce_wg

    R4_V_ADD_NC_U32_E32  1, 21, 0                   ; v1 = base + tid
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0            ; v20 = tid * 4
    R4_S_MOV_B32_LIT     22, 256
.sk2_tail_lp:
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk2_tail_next
    R4_GLOBAL_LOAD_B32   4, 20, 8,  0
    R4_GLOBAL_LOAD_B32   8, 20, 14, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.sk2_tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32  1, 22, 1
    R4_V_ADD_NC_U32_E32  20, 19, 20
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC1    .sk2_tail_lp
    R4_S_BRANCH          .reduce_wg

    ; ========================================================================
    ; FSM-Masked Fast Path: split_k == 2 (Double-Buffered B128 + B32 Mask)
    ; ========================================================================
.fsm_sk2:
    R4_S_ADD_CO_U32      14, 8, 16                  ; s[14:15] = p1 = p0 + slice_bytes
    R4_S_ADD_CO_CI_U32   15, 9, R_IMM(0)

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fsm_sk2_tail

    ; Prologue: Bank A (v[4:7], v[8:11], v26)
    R4_GLOBAL_LOAD_B128  4,  20, 8,  0
    R4_GLOBAL_LOAD_B128  8,  20, 14, 0
    R4_GLOBAL_LOAD_B32   26, 24, 26, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 29                 ; mask_ptr += 128 B
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)

.fsm_sk2_lp:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fsm_sk2_last_a

    ; Prefetch Bank B (v[12:15], v[16:19], v27) while reducing Bank A
    R4_GLOBAL_LOAD_B128  12, 20, 8,  0
    R4_GLOBAL_LOAD_B128  16, 20, 14, 0
    R4_GLOBAL_LOAD_B32   27, 24, 26, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 29
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_WAIT_LOADCNT    3
    REDUCE2_ARGMAX_4_FSM 4, 8, 26

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fsm_sk2_last_b

    ; Prefetch Bank A (v[4:7], v[8:11], v26) while reducing Bank B
    R4_GLOBAL_LOAD_B128  4,  20, 8,  0
    R4_GLOBAL_LOAD_B128  8,  20, 14, 0
    R4_GLOBAL_LOAD_B32   26, 24, 26, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 29
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_WAIT_LOADCNT    3
    REDUCE2_ARGMAX_4_FSM 12, 16, 27
    R4_S_BRANCH          .fsm_sk2_lp

.fsm_sk2_last_a:
    R4_S_WAIT_LOADCNT    0
    REDUCE2_ARGMAX_4_FSM 4, 8, 26
    R4_S_BRANCH          .fsm_sk2_tail

.fsm_sk2_last_b:
    R4_S_WAIT_LOADCNT    0
    REDUCE2_ARGMAX_4_FSM 12, 16, 27

.fsm_sk2_tail:
    R4_S_LSHR_B32        21, 10, R_IMM(10)
    R4_S_LSHL_B32        21, 21, R_IMM(10)          ; s21 = base = vocab_local & ~1023
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC0    .reduce_wg

    R4_V_ADD_NC_U32_E32  1, 21, 0                   ; v1 = base + tid
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0            ; v20 = tid * 4
    R4_V_LSHRREV_B32_E32 24, R_IMM(5), 0            ; v24 = (tid >> 5) << 2 (word byte off in 256-bit slice)
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 24
    R4_S_MOV_B32_LIT     22, 256
.fsm_sk2_tail_lp:
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .fsm_sk2_tail_next
    R4_GLOBAL_LOAD_B32   4,  20, 8,  0
    R4_GLOBAL_LOAD_B32   8,  20, 14, 0
    R4_GLOBAL_LOAD_B32   26, 24, 26, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_LSHRREV_B32_E32 28, R_VSRC(22), 26         ; mask_word >> (tid & 31)
    R4_V_AND_B32_E32     29, R_IMM(1), 28
    R4_V_CMP_NE_U32_E32  R_IMM(0), 29
    R4_V_CNDMASK_B32_E32 4, 30, 4                   ; disallowed -> -inf
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.fsm_sk2_tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32  1, 22, 1
    R4_V_ADD_NC_U32_E32  20, 19, 20
    R4_S_ADD_CO_U32      26, 26, 31                 ; mask_ptr += 32 B (256 bits)
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC1    .fsm_sk2_tail_lp
    R4_S_BRANCH          .reduce_wg

    ; ========================================================================
    ; General Path: arbitrary split_k >= 1 (supports both unconstrained & FSM)
    ; ========================================================================
.gen_sk:
.gen_chunk_lp:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .gen_tail

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32         22, 8                      ; s[22:23] = cur_p = p0
    R4_S_MOV_B32         23, 9
    R4_S_MOV_B32         24, 13                     ; s24 = rem_sk = split_k
.gen_sk_lp:
    R4_GLOBAL_LOAD_B128  8, 20, 22, 0
    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gen_sk_lp

    ; Optional FSM mask for this 1024-logit chunk
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .gen_chunk_nomask
    R4_GLOBAL_LOAD_B32   26, 24, 26, 0
    R4_S_ADD_CO_U32      26, 26, 29                 ; mask_ptr += 128 B
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    APPLY_FSM_MASK_4     4, 26
.gen_chunk_nomask:

    ARGMAX_4             4
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_BRANCH          .gen_chunk_lp

.gen_tail:
    R4_S_LSHR_B32        21, 10, R_IMM(10)
    R4_S_LSHL_B32        21, 21, R_IMM(10)
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC0    .reduce_wg

    R4_V_ADD_NC_U32_E32  1, 21, 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0
    R4_V_LSHRREV_B32_E32 24, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 24
    R4_S_MOV_B32_LIT     25, 256
.gen_tail_lp:
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .gen_tail_next
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_MOV_B32         22, 8
    R4_S_MOV_B32         23, 9
    R4_S_MOV_B32         24, 13
.gen_tail_sk_lp:
    R4_GLOBAL_LOAD_B32   8, 20, 22, 0
    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gen_tail_sk_lp

    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .gen_tail_nomask
    R4_GLOBAL_LOAD_B32   26, 24, 26, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHRREV_B32_E32 28, R_VSRC(22), 26
    R4_V_AND_B32_E32     29, R_IMM(1), 28
    R4_V_CMP_NE_U32_E32  R_IMM(0), 29
    R4_V_CNDMASK_B32_E32 4, 30, 4
.gen_tail_nomask:
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.gen_tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32  1, 25, 1
    R4_V_ADD_NC_U32_E32  20, 19, 20
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .gen_tail_noadv
    R4_S_ADD_CO_U32      26, 26, 31
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
.gen_tail_noadv:
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC1    .gen_tail_lp

    ; ========================================================================
    ; 2-Level WG Argmax Reduction:
    ; 1) 5-step Wave32 XOR bpermute -> lane 0 of each wave writes to LDS[wave_id*8]
    ; 2) R4_S_BARRIER -> Wave 0 reads 8 pairs, 3-step XOR bpermute -> tid 0
    ; ========================================================================
.reduce_wg:
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     21, R_IMM(_xor), 22        ; lane_id ^ _xor
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_BPERMUTE_B32   4, 21, 2                   ; v4 = peer_val
    R4_DS_BPERMUTE_B32   5, 21, 3                   ; v5 = peer_idx
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 5
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 of each wave (0..7) writes (best_val, best_idx) to LDS[wave_id * 8]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_V_LSHLREV_B32_E32 21, R_IMM(3), 23           ; wave_id * 8
    R4_DS_STORE_B32      21, 2, 0
    R4_DS_STORE_B32      21, 3, 4
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Only Wave 0 performs final 8-way reduction + softcap + store
    R4_V_READFIRSTLANE_B32 21, 23                   ; s21 = wave_id (uniform per wave)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wave0_reduce
    R4_S_ENDPGM

.wave0_reduce:
    ; All 32 lanes of wave 0 load LDS[(lane_id & 7) * 8] (no divergence, no OOB)
    R4_V_AND_B32_E32     21, R_IMM(7), 22
    R4_V_LSHLREV_B32_E32 21, R_IMM(3), 21
    R4_DS_LOAD_B32       2, 21, 0
    R4_DS_LOAD_B32       3, 21, 4
    R4_S_WAIT_DSCNT      0

    ; 3-step XOR bpermute across lanes 0..7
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

    ; Lane 0 applies Muse Spark softcap ONCE and stores (out_val[tok], out_idx[tok])
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_MOV_B32_E32     8, R_VSRC(2)               ; save raw best_val for -inf check
    R4_S_MOV_B32_LIT     14, 0x3D4CCCCD             ; 0.05f (1 / 20.0)
    R4_S_MOV_B32_LIT     15, 0x41A00000             ; 20.0f
    R4_S_MOV_B32_LIT     16, 0x41200000             ; +10.0f
    R4_S_MOV_B32_LIT     17, 0xC1200000             ; -10.0f
    R4_S_MOV_B32_LIT     18, 0x4038AA3B             ; 2.0 * log2(e)
    R4_S_MOV_B32_LIT     22, 0x3E3504F3             ; output_multiplier = 0.176776695f

    R4_V_MUL_F32_E32     2, 22, 2                   ; x = best_raw * 0.176776695f
    R4_V_MUL_F32_E32     5, 14, 2                   ; u = x * 0.05f
    R4_V_MIN_NUM_F32_E32 5, 16, 5                   ; min(u, +10.0f)
    R4_V_MAX_NUM_F32_E32 5, 17, 5                   ; max(u, -10.0f)
    R4_V_MUL_F32_E32     5, 18, 5                   ; u * 2 * log2(e)
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; e^(2u)
    R4_V_SUBREV_F32_E32  6, R_F1, 5                 ; e^(2u) - 1.0f
    R4_V_ADD_F32_E32     7, R_F1, 5                 ; e^(2u) + 1.0f
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; 1 / (e^(2u) + 1)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7            ; tanh(u)
    R4_V_MUL_F32_E32     2, 15, 6                   ; 20.0f * tanh(x / 20.0f)

    ; If all tokens in this shard were masked (v8 == -inf), preserve -inf
    R4_V_CMP_EQ_U32_E32  30, 8                      ; vcc_lo = (raw == -inf)
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 8            ; -inf if all masked, else softcap

    R4_V_ADD_NC_U32_E32  3, 11, 3                   ; global_id = vocab_offset + local_idx
    R4_S_LSHL_B32        21, 2, R_IMM(2)            ; tok * 4
    R4_V_MOV_B32_E32     9, 21
    R4_GLOBAL_STORE_B32  9, 2, 4, 0                 ; out_val[tok]
    R4_GLOBAL_STORE_B32  9, 3, 6, 0                 ; out_idx[tok]
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
