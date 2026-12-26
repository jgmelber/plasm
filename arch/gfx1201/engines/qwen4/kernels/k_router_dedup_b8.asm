; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_router_dedup_b8.asm - RDNA4 (gfx1201) Fused B=1..8
;   MoE Router (Softmax + Top-8) + Vectorized 32-Wide VGPR Deduplicator
;   + Deterministic 64-Element Wave32 Bitonic Sort (Ascending)!
;
; 1 workgroup of 256 threads (8 Wave32s = up to 8 tokens), 256 bytes LDS, 24 VGPRs:
;   - Phase 1: Active Wave32s (tok < n_tok) compute softmax + top-8 in VGPRs (0 barriers!),
;              writing topk_ids/topk_w to global AND topk_ids[tok][0..7] to LDS (256B).
;   - 1 s_barrier
;   - Phase 2: Wave 0 runs 32-wide vectorized VGPR dedup over LDS[0..n_tok*32-1] (0 inner loops!),
;              then runs a 21-step 64-element Wave32 VGPR bitonic sort (0 extra LDS, 0 loops)
;              so uniq_ids[0..u_cnt-1] are strictly ascending (0xFFFFFFFF at u_cnt..63) —
;              guaranteeing 100% bit-exact batch invariance across N=1..8!
;   - Eliminates 40 KSLOT_MOE_DEDUP_B6 dispatches + 40 barrier=1 full-GPU drains/step!
;
; Kernarg (56B):
;   +0x00: u64 topk_ids, +0x08: u64 topk_w, +0x10: u64 logits
;   +0x18: u64 uniq_ids, +0x20: u64 uniq_mask, +0x28: u64 uniq_slots
;   +0x30: u32 n_tok (1..8)
; Launch: block_x = 256, grid_x = 256, lds_bytes = 256
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 56, 256, 24, 0, 0x80
times (256 - 64) db 0

%macro DEDUP_ONE_SLOT 2             ; slot_imm (0..7), e_sgpr
    R4_S_LSHL_B32        21, R_IMM(%1), 23          ; s21 = slot << (tok * 4)

    R4_V_CMP_EQ_U32_E32  %2, 2
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%chk_hi
    R4_V_OR_B32_E32      8, 22, 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 8
    R4_V_OR_B32_E32      8, 21, 6
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 8
    R4_S_BRANCH          %%done_slot

%%chk_hi:
    R4_V_CMP_EQ_U32_E32  %2, 3
    R4_S_CMP_EQ_U32      S_VCC_LO, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%not_found
    R4_V_OR_B32_E32      8, 22, 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_OR_B32_E32      8, 21, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 8
    R4_S_BRANCH          %%done_slot

%%not_found:
    R4_S_CMP_LT_U32      13, R_IMM(32)
    R4_S_CBRANCH_SCC0    %%ins_hi
    R4_V_CMP_EQ_U32_E32  13, 0
    R4_V_MOV_B32_E32     8, %2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 8
    R4_V_MOV_B32_E32     8, 22
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 8
    R4_V_MOV_B32_E32     8, 21
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 8
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_BRANCH          %%done_slot

%%ins_hi:
    R4_S_AND_B32         17, 13, R_IMM(31)
    R4_V_CMP_EQ_U32_E32  17, 0
    R4_V_MOV_B32_E32     8, %2
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 8
    R4_V_MOV_B32_E32     8, 22
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_MOV_B32_E32     8, 21
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 8
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)

%%done_slot:
%endmacro

; Intra-half Wave32 bitonic compare-exchange for both lo (v2,v4,v6) and hi (v3,v5,v7).
;   %1 = j (1, 2, 4, 8, or 16)
;   %2 = mlo (32-bit lane mask where lo wants min)
;   %3 = flip_hi (0 => mhi == mlo; 1 => mhi == ~mlo, used only for k == 32)
%macro BITONIC_INTRA 3
    R4_V_XOR_B32_E32     14, R_IMM(%1), 0           ; partner = lane ^ j
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 14           ; partner * 4
    R4_DS_BPERMUTE_B32   8,  14, 2
    R4_DS_BPERMUTE_B32   9,  14, 4
    R4_DS_BPERMUTE_B32   10, 14, 6
    R4_DS_BPERMUTE_B32   11, 14, 3
    R4_DS_BPERMUTE_B32   12, 14, 5
    R4_DS_BPERMUTE_B32   13, 14, 7
    R4_S_MOV_B32_LIT     17, (%2)
    R4_S_MOV_B32_LIT     18, ((~(%2)) & 0xFFFFFFFF)
    R4_S_WAIT_DSCNT      0

    ; lo: take partner iff (want_min && p < me) || (!want_min && p > me)
    R4_V_CMP_LT_U32_E32  R_VSRC(8), 2
    R4_S_MOV_B32         15, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_VSRC(8), 2
    R4_S_MOV_B32         16, S_VCC_LO
    R4_S_AND_B32         15, 15, 17
    R4_S_AND_B32         16, 16, 18
    R4_S_OR_B32          S_VCC_LO, 15, 16
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 8
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 9
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 10

    ; hi
    R4_V_CMP_LT_U32_E32  R_VSRC(11), 3
    R4_S_MOV_B32         15, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_VSRC(11), 3
    R4_S_MOV_B32         16, S_VCC_LO
%if (%3) == 0
    R4_S_AND_B32         15, 15, 17
    R4_S_AND_B32         16, 16, 18
%else
    R4_S_AND_B32         15, 15, 18
    R4_S_AND_B32         16, 16, 17
%endif
    R4_S_OR_B32          S_VCC_LO, 15, 16
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 11
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 12
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 13
%endmacro

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=topk_w, s[8:9]=logits, s[10:11]=u_ids
    R4_S_LOAD_B128       24, 0, 32                  ; s[24:25]=u_mask, s[26:27]=u_slots
    R4_S_LOAD_B32        28, 0, 48                  ; s28 = n_tok (1..8)
    R4_S_WAIT_KMCNT      0

    ; wave_id = tid >> 5 (0..7 = tok), lane = tid & 31 (v19), v1 = lane * 4
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 2, 1                     ; s2 = tok (0..7)
    R4_V_AND_B32_E32     19, R_IMM(31), 0           ; v19 = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 19            ; v1 = lane * 4

    ; Inactive waves (tok >= n_tok) skip Phase 1 directly to the WG barrier
    R4_S_CMP_LT_U32      2, 28
    R4_S_CBRANCH_SCC0    .after_p1

    ; Offset topk_ids & topk_w by tok*32, logits by tok*1024
    R4_S_LSHL_B32        12, 2, R_IMM(5)            ; s12 = tok * 32 (also LDS base!)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        13, 2, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Load 256 logits (8 per lane) -> v2..v9
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0
    R4_GLOBAL_LOAD_B32   3, 1, 8, 128
    R4_GLOBAL_LOAD_B32   4, 1, 8, 256
    R4_GLOBAL_LOAD_B32   5, 1, 8, 384
    R4_GLOBAL_LOAD_B32   6, 1, 8, 512
    R4_GLOBAL_LOAD_B32   7, 1, 8, 640
    R4_GLOBAL_LOAD_B32   8, 1, 8, 768
    R4_GLOBAL_LOAD_B32   9, 1, 8, 896
    R4_S_WAIT_LOADCNT    0

    ; 1. Max across 8 VGPRs per lane -> v10, then Wave32 max reduction
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(2), 3
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(4), 5
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(6), 7
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(8), 9
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 12

%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_st), 19
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 13
%assign _st (_st >> 1)
%endrep

    ; 2. exp(logit - max) & sum reduction -> v11 (DPP + 1 bpermute!)
    R4_V_MOV_B32_E32     11, R_IMM(0)
%assign _k 0
%rep 8
    R4_V_SUB_F32_E32     (2 + _k), R_VSRC(2 + _k), 10
    R4_V_MUL_F32_LIT     (2 + _k), 0x3FB8AA3B, (2 + _k)
    R4_V_EXP_F32_E32     (2 + _k), R_VSRC(2 + _k)
    R4_V_ADD_F32_E32     11, R_VSRC(11), (2 + _k)
%assign _k (_k + 1)
%endrep

    R4_V_ADD_F32_DPP     11, 11, 11, 0x00B1
    R4_V_ADD_F32_DPP     11, 11, 11, 0x004E
    R4_V_ADD_F32_DPP     11, 11, 11, 0x0164
    R4_V_ADD_F32_DPP     11, 11, 11, 0x0168
    R4_V_XOR_B32_E32     16, R_IMM(16), 19
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 11
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 13

    R4_V_RCP_F32_E32     11, R_VSRC(11)
%assign _k 0
%rep 8
    R4_V_MUL_F32_E32     (2 + _k), R_VSRC(2 + _k), 11
%assign _k (_k + 1)
%endrep

    ; 3. Iteratively select top-8 (k = 0..7)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = w_sum = 0.0f
    R4_V_MOV_B32_E32     17, R_FN1                  ; v17 = -1.0f
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = k = 0

.topk_lp:
    R4_V_MOV_B32_E32     10, R_VSRC(2)
    R4_V_MOV_B32_E32     11, R_VSRC(19)
    R4_V_MOV_B32_E32     12, R_VSRC(19)
%assign _k 1
%rep 7
    R4_V_ADD_NC_U32_E32  12, R_IMM(32), 12
    R4_V_CMP_GT_F32_E32  R_VSRC(2 + _k), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), (2 + _k)
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 12
%assign _k (_k + 1)
%endrep

%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_st), 19
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 10
    R4_DS_BPERMUTE_B32   14, 16, 11
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(13), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 13
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 14
%assign _st (_st >> 1)
%endrep

    ; Broadcast lane 0's winning best_id -> s16; lane 0 stores global + LDS[tok*32 + k*4]
    R4_V_READFIRSTLANE_B32 16, 11
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 19
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_LSHL_B32        15, 14, R_IMM(2)           ; k * 4
    R4_V_MOV_B32_E32     18, 15
    R4_GLOBAL_STORE_B32  18, 11, 4, 0               ; topk_ids[tok, k]
    R4_GLOBAL_STORE_B32  18, 10, 6, 0               ; topk_w[tok, k]
    R4_S_ADD_CO_U32      15, 12, 15                 ; tok*32 + k*4
    R4_V_MOV_B32_E32     18, 15
    R4_DS_STORE_B32      18, 11, 0                  ; LDS[tok*32 + k*4] = best_id
    R4_V_ADD_F32_E32     15, R_VSRC(15), 10
    R4_S_MOV_B32         S_EXEC_LO, 13

    ; Mask out s16 -> -1.0f
    R4_V_MOV_B32_E32     12, R_VSRC(19)
%assign _k 0
%rep 8
    R4_V_CMP_EQ_U32_E32  16, 12
    R4_V_CNDMASK_B32_E32 (2 + _k), R_VSRC(2 + _k), 17
    %if _k < 7
        R4_V_ADD_NC_U32_E32 12, R_IMM(32), 12
    %endif
%assign _k (_k + 1)
%endrep

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; 4. Normalize topk_w[0..7] /= w_sum (lanes 0..7 of each wave)
    R4_V_READFIRSTLANE_B32 16, 15
    R4_S_WAIT_STORECNT   0
    R4_V_CMP_GT_U32_E32  R_IMM(8), 19
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_GLOBAL_LOAD_B32   11, 1, 6, 0
    R4_V_RCP_F32_E32     10, 16
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     11, R_VSRC(11), 10
    R4_GLOBAL_STORE_B32  1, 11, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 13

.after_p1:
    ; Barrier so all active waves' LDS writes are visible to Wave 0!
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; === Phase 2: Wave 0 runs 32-wide vectorized VGPR dedup over LDS[0..n_tok*32-1]! ===
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done

    ; Init VGPR tables: uniq_ids = 0xFFFFFFFF, uniq_mask = 0, uniq_slots = 0
    R4_V_MOV_B32_E32     2, R_NEG(1)
    R4_V_MOV_B32_E32     3, R_NEG(1)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = u_cnt = 0
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = tok = 0..n_tok-1

.dedup_tok_lp:
    ; Load all 8 topk_ids for token tok from LDS[tok*32 + 0..28] in 1 batch!
    R4_S_LSHL_B32        15, 14, R_IMM(5)           ; tok * 32
    R4_V_MOV_B32_E32     18, 15
    R4_DS_LOAD_B32       10, 18, 0
    R4_DS_LOAD_B32       11, 18, 4
    R4_DS_LOAD_B32       12, 18, 8
    R4_DS_LOAD_B32       13, 18, 12
    R4_DS_LOAD_B32       14, 18, 16
    R4_DS_LOAD_B32       15, 18, 20
    R4_DS_LOAD_B32       16, 18, 24
    R4_DS_LOAD_B32       17, 18, 28
    R4_S_LSHL_B32        22, R_IMM(1), 14           ; s22 = 1 << tok
    R4_S_LSHL_B32        23, 14, R_IMM(2)           ; s23 = tok * 4
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 32, 10
    R4_V_READFIRSTLANE_B32 33, 11
    R4_V_READFIRSTLANE_B32 34, 12
    R4_V_READFIRSTLANE_B32 35, 13
    R4_V_READFIRSTLANE_B32 36, 14
    R4_V_READFIRSTLANE_B32 37, 15
    R4_V_READFIRSTLANE_B32 38, 16
    R4_V_READFIRSTLANE_B32 39, 17

    DEDUP_ONE_SLOT       0, 32
    DEDUP_ONE_SLOT       1, 33
    DEDUP_ONE_SLOT       2, 34
    DEDUP_ONE_SLOT       3, 35
    DEDUP_ONE_SLOT       4, 36
    DEDUP_ONE_SLOT       5, 37
    DEDUP_ONE_SLOT       6, 38
    DEDUP_ONE_SLOT       7, 39

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, 28
    R4_S_CBRANCH_SCC1    .dedup_tok_lp

    ; === Phase 3: 64-Element Wave32 VGPR Bitonic Sort (Ascending by uniq_ids) ===
    ; Guarantees deterministic ascending expert order across ALL batch sizes N=1..8!
    ; Unused 0xFFFFFFFF sentinels naturally sort to indices [u_cnt..63].
    BITONIC_INTRA        1,  0x99999999, 0          ; k=2,  j=1
    BITONIC_INTRA        2,  0xC3C3C3C3, 0          ; k=4,  j=2
    BITONIC_INTRA        1,  0xA5A5A5A5, 0          ; k=4,  j=1
    BITONIC_INTRA        4,  0xF00FF00F, 0          ; k=8,  j=4
    BITONIC_INTRA        2,  0xCC33CC33, 0          ; k=8,  j=2
    BITONIC_INTRA        1,  0xAA55AA55, 0          ; k=8,  j=1
    BITONIC_INTRA        8,  0xFF0000FF, 0          ; k=16, j=8
    BITONIC_INTRA        4,  0xF0F00F0F, 0          ; k=16, j=4
    BITONIC_INTRA        2,  0xCCCC3333, 0          ; k=16, j=2
    BITONIC_INTRA        1,  0xAAAA5555, 0          ; k=16, j=1
    BITONIC_INTRA        16, 0x0000FFFF, 1          ; k=32, j=16 (hi descending)
    BITONIC_INTRA        8,  0x00FF00FF, 1          ; k=32, j=8
    BITONIC_INTRA        4,  0x0F0F0F0F, 1          ; k=32, j=4
    BITONIC_INTRA        2,  0x33333333, 1          ; k=32, j=2
    BITONIC_INTRA        1,  0x55555555, 1          ; k=32, j=1

    ; k=64, j=32 (cross-half: lo = min(lo, hi), hi = max(lo, hi))
    R4_V_CMP_LT_U32_E32  R_VSRC(3), 2               ; vcc = (hi < lo)
    R4_V_CNDMASK_B32_E32 8, R_VSRC(2), 3
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 2
    R4_V_MOV_B32_E32     2, R_VSRC(8)
    R4_V_CNDMASK_B32_E32 8, R_VSRC(4), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 4
    R4_V_MOV_B32_E32     4, R_VSRC(8)
    R4_V_CNDMASK_B32_E32 8, R_VSRC(6), 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 6
    R4_V_MOV_B32_E32     6, R_VSRC(8)

    BITONIC_INTRA        16, 0x0000FFFF, 0          ; k=64, j=16 (all ascending)
    BITONIC_INTRA        8,  0x00FF00FF, 0          ; k=64, j=8
    BITONIC_INTRA        4,  0x0F0F0F0F, 0          ; k=64, j=4
    BITONIC_INTRA        2,  0x33333333, 0          ; k=64, j=2
    BITONIC_INTRA        1,  0x55555555, 0          ; k=64, j=1

    ; Store sorted uniq_ids (s[10:11]), uniq_mask (s[24:25]), uniq_slots (s[26:27])!
    R4_GLOBAL_STORE_B32  1, 2, 10, 0
    R4_GLOBAL_STORE_B32  1, 4, 24, 0
    R4_GLOBAL_STORE_B32  1, 6, 26, 0
    R4_GLOBAL_STORE_B32  1, 3, 10, 128
    R4_GLOBAL_STORE_B32  1, 5, 24, 128
    R4_GLOBAL_STORE_B32  1, 7, 26, 128
.done:
    R4_S_ENDPGM
