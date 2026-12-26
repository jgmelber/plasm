; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_ar_sandwich_q8.asm
; Tensor-parallel all-reduce + Muse sandwich post-norm + residual + next
; pre-norm + inline Q8_1, for D = 6656 (one WG of 832 lanes per row).
;
; For each row r = 0..B-1:
;   s = sum over ranks of part[rank][r]     (PCIe all-reduce through coherent
;       GTT, fixed rank order, so every rank gets bit-identical s)
;   then exactly k_postnorm_res_prenorm_q8 with sub_in = s:
;   x[r] += (s * rsqrt(mean(s^2) + 1e-8)) * post_w;  tap[r] = x[r] (optional)
;   out_q8[r] = Q8_1(x[r] * rsqrt(mean(x[r]^2) + 1e-5) * pre_w)
;
; Phase A (all 26 waves): the k_ar_two_shot protocol (llama3/kernels) with
; two B128 stripes per lane at byte offsets 0 and 13312, so lanes cover
; s[0..6655] contiguously. Wave w's owner is (w % n); TP2 exchanges directly;
; TP1 takes part as s. s is staged in LDS [0, 26624).
; Phase B (waves 0..7): the 256-lane k_postnorm_res_prenorm_q8 schedule with
; sub_in read from LDS instead of global memory (same FP32 operation order).
;
; Kernarg (96 B, 16-byte aligned buffers):
;   +0x00: u64 x        (float[B, 6656], stride 26624 B, in/out residual)
;   +0x08: u64 part     (float[B, 6656], stride 26624 B, local partial sums)
;   +0x10: u64 slots    (coherent GTT f32[B][3][n][6656], initially -0)
;   +0x18: u64 status   (coherent GTT u32[8], initially zero)
;   +0x20: u32 H (6656), +0x24 u32 n (1..8), +0x28 u32 rank, +0x2C u32 call,
;   +0x30: u32 timeout (100 MHz ticks, 0 = 2 s), +0x34 u32 flags (bit 0 tree,
;          bit 1 P2P: +0x10 is a table u64 inbox[8], one slot array per rank,
;          e.g. in each GPU's own VRAM; one-shot: publish to every peer's inbox,
;          poll only one's own)
;   +0x38: u64 post_w   (float[6656]; 0 = sum only: x[r] = s, no norm, no Q8_1)
;   +0x40: u64 pre_w    (float[6656])
;   +0x48: u64 out_q8   (Q8_1[B, 208], stride 8320 B)
;   +0x50: u64 tap      (0 => none; else float[B, 6656])
;   +0x58: u64 row_calls (0 => every row uses call; else row r uses
;          call + row_calls[r], u32[B] in memory all ranks read)
;   +0x60: u32 B, +0x64..+0x6F zero
; Launch: block_x = 832, grid_x = B * 832, lds_bytes = 26656.
; Each row has its own three-slot ring and its own call sequence, so batches
; of any size can follow each other as long as every rank passes the same
; per-row calls and each row's calls increase by exactly one per use.
; Status and timeout rules are those of k_ar_two_shot.
; ============================================================================
%define AR_TWO_SHOT 1
%define AR_NORM_Q8 1
%define AR_STRIPE 13312
%include "k_lamport_ar_res.asm"
%include "q8_1_inline.inc"

; P2P mode (flags bit 1): +0x10 points to u64 inbox[8], one per rank, each laid
; out like the shared slots. Every rank publishes its part into each peer's
; inbox (and clears its old slice there), polls only its own inbox and sums all
; ranks (one-shot). s[64:79] = inbox table, s80 = row offset, s[30:31] scratch.
%macro AR_P2P_STORE 2                   ; vaddr, vdata (both stripes)
    R4_S_CMP_LT_U32             R_IMM(0), 13
    R4_S_CBRANCH_SCC0           %%skip0
    R4_S_CMP_EQ_U32             14, R_IMM(0)
    R4_S_CBRANCH_SCC1           %%skip0
    R4_S_ADD_CO_U32             30, 64, 80
    R4_S_ADD_CO_CI_U32          31, 65, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   %1, %2, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   %1, %2+56, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip0:
    R4_S_CMP_LT_U32             R_IMM(1), 13
    R4_S_CBRANCH_SCC0           %%skip1
    R4_S_CMP_EQ_U32             14, R_IMM(1)
    R4_S_CBRANCH_SCC1           %%skip1
    R4_S_ADD_CO_U32             30, 66, 80
    R4_S_ADD_CO_CI_U32          31, 67, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   %1, %2, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   %1, %2+56, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip1:
    R4_S_CMP_LT_U32             R_IMM(2), 13
    R4_S_CBRANCH_SCC0           %%skip2
    R4_S_CMP_EQ_U32             14, R_IMM(2)
    R4_S_CBRANCH_SCC1           %%skip2
    R4_S_ADD_CO_U32             30, 68, 80
    R4_S_ADD_CO_CI_U32          31, 69, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   %1, %2, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   %1, %2+56, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip2:
    R4_S_CMP_LT_U32             R_IMM(3), 13
    R4_S_CBRANCH_SCC0           %%skip3
    R4_S_CMP_EQ_U32             14, R_IMM(3)
    R4_S_CBRANCH_SCC1           %%skip3
    R4_S_ADD_CO_U32             30, 70, 80
    R4_S_ADD_CO_CI_U32          31, 71, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   %1, %2, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   %1, %2+56, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip3:
    R4_S_CMP_LT_U32             R_IMM(4), 13
    R4_S_CBRANCH_SCC0           %%skip4
    R4_S_CMP_EQ_U32             14, R_IMM(4)
    R4_S_CBRANCH_SCC1           %%skip4
    R4_S_ADD_CO_U32             30, 72, 80
    R4_S_ADD_CO_CI_U32          31, 73, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   %1, %2, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   %1, %2+56, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip4:
    R4_S_CMP_LT_U32             R_IMM(5), 13
    R4_S_CBRANCH_SCC0           %%skip5
    R4_S_CMP_EQ_U32             14, R_IMM(5)
    R4_S_CBRANCH_SCC1           %%skip5
    R4_S_ADD_CO_U32             30, 74, 80
    R4_S_ADD_CO_CI_U32          31, 75, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   %1, %2, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   %1, %2+56, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip5:
    R4_S_CMP_LT_U32             R_IMM(6), 13
    R4_S_CBRANCH_SCC0           %%skip6
    R4_S_CMP_EQ_U32             14, R_IMM(6)
    R4_S_CBRANCH_SCC1           %%skip6
    R4_S_ADD_CO_U32             30, 76, 80
    R4_S_ADD_CO_CI_U32          31, 77, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   %1, %2, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   %1, %2+56, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip6:
    R4_S_CMP_LT_U32             R_IMM(7), 13
    R4_S_CBRANCH_SCC0           %%skip7
    R4_S_CMP_EQ_U32             14, R_IMM(7)
    R4_S_CBRANCH_SCC1           %%skip7
    R4_S_ADD_CO_U32             30, 78, 80
    R4_S_ADD_CO_CI_U32          31, 79, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   %1, %2, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   %1, %2+56, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip7:
%endmacro

%macro AR_P2P_CLEAR 0                   ; -0 (v4..v7) into my old slice of every peer
    R4_S_CMP_LT_U32             R_IMM(0), 13
    R4_S_CBRANCH_SCC0           %%skip0
    R4_S_CMP_EQ_U32             14, R_IMM(0)
    R4_S_CBRANCH_SCC1           %%skip0
    R4_S_ADD_CO_U32             30, 64, 80
    R4_S_ADD_CO_CI_U32          31, 65, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip0:
    R4_S_CMP_LT_U32             R_IMM(1), 13
    R4_S_CBRANCH_SCC0           %%skip1
    R4_S_CMP_EQ_U32             14, R_IMM(1)
    R4_S_CBRANCH_SCC1           %%skip1
    R4_S_ADD_CO_U32             30, 66, 80
    R4_S_ADD_CO_CI_U32          31, 67, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip1:
    R4_S_CMP_LT_U32             R_IMM(2), 13
    R4_S_CBRANCH_SCC0           %%skip2
    R4_S_CMP_EQ_U32             14, R_IMM(2)
    R4_S_CBRANCH_SCC1           %%skip2
    R4_S_ADD_CO_U32             30, 68, 80
    R4_S_ADD_CO_CI_U32          31, 69, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip2:
    R4_S_CMP_LT_U32             R_IMM(3), 13
    R4_S_CBRANCH_SCC0           %%skip3
    R4_S_CMP_EQ_U32             14, R_IMM(3)
    R4_S_CBRANCH_SCC1           %%skip3
    R4_S_ADD_CO_U32             30, 70, 80
    R4_S_ADD_CO_CI_U32          31, 71, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip3:
    R4_S_CMP_LT_U32             R_IMM(4), 13
    R4_S_CBRANCH_SCC0           %%skip4
    R4_S_CMP_EQ_U32             14, R_IMM(4)
    R4_S_CBRANCH_SCC1           %%skip4
    R4_S_ADD_CO_U32             30, 72, 80
    R4_S_ADD_CO_CI_U32          31, 73, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip4:
    R4_S_CMP_LT_U32             R_IMM(5), 13
    R4_S_CBRANCH_SCC0           %%skip5
    R4_S_CMP_EQ_U32             14, R_IMM(5)
    R4_S_CBRANCH_SCC1           %%skip5
    R4_S_ADD_CO_U32             30, 74, 80
    R4_S_ADD_CO_CI_U32          31, 75, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip5:
    R4_S_CMP_LT_U32             R_IMM(6), 13
    R4_S_CBRANCH_SCC0           %%skip6
    R4_S_CMP_EQ_U32             14, R_IMM(6)
    R4_S_CBRANCH_SCC1           %%skip6
    R4_S_ADD_CO_U32             30, 76, 80
    R4_S_ADD_CO_CI_U32          31, 77, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip6:
    R4_S_CMP_LT_U32             R_IMM(7), 13
    R4_S_CBRANCH_SCC0           %%skip7
    R4_S_CMP_EQ_U32             14, R_IMM(7)
    R4_S_CBRANCH_SCC1           %%skip7
    R4_S_ADD_CO_U32             30, 78, 80
    R4_S_ADD_CO_CI_U32          31, 79, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 30, AR_STRIPE, R4_COLL_SYS_BYPASS
%%skip7:
%endmacro

RDNA4_KERNEL_DESC 256, 112, 26656, 112, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32                2, S_TTMP9
    R4_COLL_S_GET_REALTIME      20
    R4_S_LOAD_B256              4, 0, 0
    R4_S_LOAD_B256              12, 0, 32
    R4_S_LOAD_B256              36, 0, 56
    R4_S_LOAD_B128              44, 0, 88
    R4_V_LSHLREV_B32_E32        1, R_IMM(4), 0
    R4_S_WAIT_KMCNT             0
    R4_S_CMP_LT_U32             2, 46
    R4_S_CBRANCH_SCC1           .row_ok
    R4_S_ENDPGM
.row_ok:
    R4_S_OR_B32                 25, 44, 45
    R4_S_CMP_EQ_U32             25, R_IMM(0)
    R4_S_CBRANCH_SCC1           .call_ok
    R4_S_LSHL_B32               25, 2, R_IMM(2)
    R4_S_ADD_CO_U32             44, 44, 25
    R4_S_ADD_CO_CI_U32          45, 45, R_IMM(0)
    R4_S_LOAD_B32               24, 44, 0
    R4_S_WAIT_KMCNT             0
    R4_S_ADD_CO_U32             15, 15, 24
.call_ok:
    ; x, part, tap += row * 26624; out_q8 += row * 8320; slots += row * 12*n*H
    R4_S_MOV_B32_LIT            24, 26624
    R4_S_MUL_I32                24, 2, 24
    R4_S_ADD_CO_U32             4, 4, 24
    R4_S_ADD_CO_CI_U32          5, 5, R_IMM(0)
    R4_S_ADD_CO_U32             6, 6, 24
    R4_S_ADD_CO_CI_U32          7, 7, R_IMM(0)
    R4_S_OR_B32                 25, 42, 43
    R4_S_CMP_EQ_U32             25, R_IMM(0)
    R4_S_CBRANCH_SCC1           .no_tap
    R4_S_ADD_CO_U32             42, 42, 24
    R4_S_ADD_CO_CI_U32          43, 43, R_IMM(0)
.no_tap:
    R4_S_MOV_B32_LIT            24, 8320
    R4_S_MUL_I32                24, 2, 24
    R4_S_ADD_CO_U32             40, 40, 24
    R4_S_ADD_CO_CI_U32          41, 41, R_IMM(0)
    R4_S_MUL_I32                24, 2, 13
    R4_S_MUL_I32                24, 24, 12
    R4_S_MUL_I32                24, 24, R_IMM(12)
    R4_S_AND_B32                25, 17, R_IMM(2)
    R4_S_CMP_EQ_U32             25, R_IMM(0)
    R4_S_CBRANCH_SCC1           .gtt_base
    ; P2P: inbox table, own inbox as the poll base
    R4_S_LOAD_B256              64, 8, 0
    R4_S_LOAD_B256              72, 8, 32
    R4_S_WAIT_KMCNT             0
    R4_S_MOV_B32                80, 24
%assign p 0
%rep 8
    R4_S_CMP_EQ_U32             14, R_IMM(p)
    R4_S_CBRANCH_SCC0           .own_%[p]
    R4_S_MOV_B32                8, 64+2*p
    R4_S_MOV_B32                9, 65+2*p
.own_%[p]:
%assign p p+1
%endrep
.gtt_base:
    R4_S_ADD_CO_U32             8, 8, 24
    R4_S_ADD_CO_CI_U32          9, 9, R_IMM(0)

    R4_GLOBAL_LOAD_B128         4, 1, 6, 0
    R4_GLOBAL_LOAD_B128         60, 1, 6, AR_STRIPE
    R4_S_MOV_B32                35, R_IMM(1)
    R4_S_CMP_EQ_U32             13, R_IMM(1)
    R4_S_CBRANCH_SCC1           .tp1

    AR_SLOTS
    R4_S_MOV_B32                47, R_IMM(0)
    R4_V_MOV_B32_E32            12, R_IMM(0)
    R4_S_MOV_B32                32, 13
    R4_S_CMP_EQ_U32             13, R_IMM(2)
    R4_S_CBRANCH_SCC1           .chosen
    R4_S_AND_B32                33, 29, R_IMM(2)
    R4_S_CMP_EQ_U32             33, R_IMM(0)
    R4_S_CBRANCH_SCC0           .chosen         ; P2P: one-shot, owner = n
    R4_V_READFIRSTLANE_B32      32, 1
    R4_S_LSHR_B32               32, 32, R_IMM(9)
    R4_S_AND_B32                32, 32, R_IMM(31)
    R4_S_SUB_CO_U32             33, 13, R_IMM(1)
    R4_S_AND_B32                26, 33, 13
    R4_S_CBRANCH_SCC1           .modulo
    R4_S_AND_B32                32, 32, 33
    R4_S_BRANCH                 .chosen
.modulo:
    R4_S_CMP_LT_U32             32, 13
    R4_S_CBRANCH_SCC1           .chosen
    R4_S_SUB_CO_U32             32, 32, 13
    R4_S_BRANCH                 .modulo

.chosen:
    R4_S_WAIT_LOADCNT           0
    AR_CANONICALIZE             4
    AR_CANONICALIZE             60
    R4_S_CMP_EQ_U32             32, 14
    R4_S_CBRANCH_SCC1           .use_local
    R4_S_AND_B32                33, 29, R_IMM(2)
    R4_S_CMP_EQ_U32             33, R_IMM(0)
    R4_S_CBRANCH_SCC1           .gtt_pub
    AR_P2P_STORE                2, 4
    R4_S_BRANCH                 .pubbed
.gtt_pub:
    R4_COLL_GLOBAL_STORE_B128   2, 4, 8, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   2, 60, 8, AR_STRIPE, R4_COLL_SYS_BYPASS
.pubbed:
    R4_S_CMP_EQ_U32             32, 13
    R4_S_CBRANCH_SCC1           .use_local
    R4_S_MUL_I32                33, 32, 17
    R4_V_ADD_NC_U32_E32         48, 33, 48
    R4_S_MOV_B32                28, R_IMM(1)
    R4_S_BRANCH                 .published

.use_local:
    R4_COLL_S_BITSET0_B32       28, 14
%assign sender 0
%rep 8
    R4_S_CMP_EQ_U32             14, R_IMM(sender)
    R4_S_CBRANCH_SCC0           .next_%[sender]
%assign elem 0
%rep 4
    R4_V_MOV_B32_E32            16+4*sender+elem, R_VSRC(4+elem)
    R4_V_MOV_B32_E32            76+4*sender+elem, R_VSRC(60+elem)
%assign elem elem+1
%endrep
    R4_S_BRANCH                 .published
.next_%[sender]:
%assign sender sender+1
%endrep

.published:
    R4_S_WAIT_STORECNT          0
    R4_S_CMP_EQ_U32             32, 13
    R4_S_CBRANCH_SCC1           .poll
    R4_S_BARRIER
    R4_S_CMP_EQ_U32             32, 14
    R4_S_CBRANCH_SCC1           .poll
    R4_S_BARRIER
    AR_POLL
    R4_S_CMP_EQ_U32             32, 13
    R4_S_CBRANCH_SCC1           .sum
    R4_S_CMP_EQ_U32             32, 14
    R4_S_CBRANCH_SCC0           .clear
.sum:
    AR_RANK_SUM
    R4_S_CMP_EQ_U32             32, 13
    R4_S_CBRANCH_SCC1           .clear
    R4_COLL_GLOBAL_STORE_B128   2, 16, 8, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   2, 76, 8, AR_STRIPE, R4_COLL_SYS_BYPASS
    R4_S_WAIT_STORECNT          0
    R4_S_BARRIER

.clear:
%assign elem 0
%rep 4
    R4_V_MOV_B32_E32            4+elem, 3
%assign elem elem+1
%endrep
    R4_S_AND_B32                33, 29, R_IMM(2)
    R4_S_CMP_EQ_U32             33, R_IMM(0)
    R4_S_CBRANCH_SCC1           .gtt_clear
    AR_P2P_CLEAR
    R4_S_BRANCH                 .stage
.gtt_clear:
    R4_COLL_GLOBAL_STORE_B128   3, 4, 8, 0, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   3, 4, 8, AR_STRIPE, R4_COLL_SYS_BYPASS
    R4_S_BRANCH                 .stage

.tp1:
    R4_S_WAIT_LOADCNT           0
%assign elem 0
%rep 4
    R4_V_MOV_B32_E32            16+elem, R_VSRC(4+elem)
    R4_V_MOV_B32_E32            76+elem, R_VSRC(60+elem)
%assign elem elem+1
%endrep

.stage:
    R4_S_OR_B32                 33, 36, 37
    R4_S_CMP_EQ_U32             33, R_IMM(0)
    R4_S_CBRANCH_SCC0           .stage_lds
    R4_COLL_GLOBAL_STORE_B128   1, 16, 4, 0
    R4_COLL_GLOBAL_STORE_B128   1, 76, 4, AR_STRIPE
    R4_S_WAIT_STORECNT          0
    R4_S_ENDPGM
.stage_lds:
    R4_COLL_DS_STORE_B128       1, 16, 0
    R4_COLL_DS_STORE_B128       1, 76, AR_STRIPE
    R4_S_WAIT_DSCNT             0
    R4_S_WAIT_STORECNT          0
    R4_S_BARRIER
    R4_V_LSHRREV_B32_E32        2, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32      33, 2
    R4_S_CMP_LT_U32             33, R_IMM(8)
    R4_S_CBRANCH_SCC1           .norm
    R4_S_ENDPGM

.miss:
    R4_S_ADD_CO_U32             47, 47, R_IMM(1)
    R4_S_AND_B32                33, 47, R_IMM(7)
    R4_S_CBRANCH_SCC1           .clock
    R4_S_MOV_B32                S_EXEC_LO, R_IMM(1)
    R4_COLL_GLOBAL_LOAD_B32_SYS 13, 12, 10, 0
    R4_S_WAIT_LOADCNT           0
    R4_V_CMP_NE_U32_E32         R_IMM(0), 13
    R4_S_CBRANCH_VCCNZ          .failed
    R4_S_MOV_B32                S_EXEC_LO, R_NEG(1)
.clock:
    R4_COLL_S_GET_REALTIME      22
    R4_S_WAIT_KMCNT             0
    R4_S_SUB_CO_U32             24, 22, 20
    R4_COLL_S_SUB_CO_CI_U32     25, 23, 21
    R4_S_CMP_EQ_U32             25, R_IMM(0)
    R4_S_CBRANCH_SCC0           .timeout
    R4_S_CMP_GE_U32             24, 16
    R4_S_CBRANCH_SCC1           .timeout
    R4_COLL_S_SLEEP             1
    R4_S_BRANCH                 .poll

.timeout:
    AR_REPORT_TIMEOUT           .failed
.failed:
    R4_S_MOV_B32                S_EXEC_LO, R_NEG(1)
    R4_S_CMP_EQ_U32             32, 14
    R4_S_CBRANCH_SCC0           .abort
    R4_S_BARRIER
.abort:
%assign elem 0
%rep 4
    R4_V_MOV_B32_E32            16+elem, R_IMM(0)
    R4_V_MOV_B32_E32            76+elem, R_IMM(0)
%assign elem elem+1
%endrep
    R4_S_BRANCH                 .stage

; ----------------------------------------------------------------------------
; Phase B: k_postnorm_res_prenorm_q8 for this row (256 lanes, sub_in in LDS).
; s4:5 = x row, s8:9 post_w, s10:11 pre_w, s12:13 out_q8 row, s14:15 tap row.
; ----------------------------------------------------------------------------
%define PB_PART 26624                               ; LDS wave partials

.norm:
    R4_S_MOV_B32                8, 36
    R4_S_MOV_B32                9, 37
    R4_S_MOV_B32                10, 38
    R4_S_MOV_B32                11, 39
    R4_S_MOV_B32                12, 40
    R4_S_MOV_B32                13, 41
    R4_S_MOV_B32                14, 42
    R4_S_MOV_B32                15, 43
    R4_S_OR_B32                 30, 14, 15          ; s30 != 0 iff tap_out != 0

    R4_V_LSHLREV_B32_E32        1, R_IMM(2), 0      ; v1 = tid * 4
    R4_V_LSHRREV_B32_E32        2, R_IMM(5), 0      ; v2 = wave_id
    R4_V_AND_B32_E32            3, R_IMM(31), 0     ; v3 = lane
    R4_S_MOV_B32_LIT            16, 4096            ; 4 * 256 floats stride

    ; --- Pass 1: 26 sub_in values from LDS into v[32..57] + ss1 ---
    R4_V_MOV_B32_E32            4, R_IMM(0)
%assign _g 0
%rep 6
    %assign _r (32 + _g * 4)
    R4_DS_LOAD_B32              (_r + 0), 1, (_g * 4096 + 0)
    R4_DS_LOAD_B32              (_r + 1), 1, (_g * 4096 + 1024)
    R4_DS_LOAD_B32              (_r + 2), 1, (_g * 4096 + 2048)
    R4_DS_LOAD_B32              (_r + 3), 1, (_g * 4096 + 3072)
    R4_S_WAIT_DSCNT             0
    R4_V_FMAC_F32_E32           4, R_VSRC(_r + 0), (_r + 0)
    R4_V_FMAC_F32_E32           4, R_VSRC(_r + 1), (_r + 1)
    R4_V_FMAC_F32_E32           4, R_VSRC(_r + 2), (_r + 2)
    R4_V_FMAC_F32_E32           4, R_VSRC(_r + 3), (_r + 3)
%assign _g (_g + 1)
%endrep
    R4_DS_LOAD_B32              56, 1, 24576
    R4_DS_LOAD_B32              57, 1, 25600
    R4_S_WAIT_DSCNT             0
    R4_V_FMAC_F32_E32           4, R_VSRC(56), 56
    R4_V_FMAC_F32_E32           4, R_VSRC(57), 57

    R4_WAVE32_SUM_F32           4, 5
    R4_V_LSHLREV_B32_E32        5, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32         R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32       28, S_VCC_LO
    R4_DS_STORE_B32             5, 4, PB_PART
    R4_S_WAIT_DSCNT             0
    R4_S_MOV_B32                S_EXEC_LO, 28
    R4_S_BARRIER

    R4_V_MOV_B32_E32            6, R_IMM(0)
    R4_DS_LOAD_B32              4, 6, PB_PART + 0
    R4_DS_LOAD_B32              5, 6, PB_PART + 4
    R4_DS_LOAD_B32              7, 6, PB_PART + 8
    R4_DS_LOAD_B32              8, 6, PB_PART + 12
    R4_S_WAIT_DSCNT             0
    R4_V_ADD_F32_E32            4, R_VSRC(4), 5
    R4_V_ADD_F32_E32            7, R_VSRC(7), 8
    R4_V_ADD_F32_E32            4, R_VSRC(4), 7
    R4_DS_LOAD_B32              5, 6, PB_PART + 16
    R4_DS_LOAD_B32              7, 6, PB_PART + 20
    R4_DS_LOAD_B32              8, 6, PB_PART + 24
    R4_DS_LOAD_B32              9, 6, PB_PART + 28
    R4_S_WAIT_DSCNT             0
    R4_V_ADD_F32_E32            5, R_VSRC(5), 7
    R4_V_ADD_F32_E32            8, R_VSRC(8), 9
    R4_V_ADD_F32_E32            5, R_VSRC(5), 8
    R4_V_ADD_F32_E32            4, R_VSRC(4), 5
    R4_S_BARRIER

    ; rstd_post = rsq(ss1 / 6656 + 1e-8) -> v6
    R4_V_MUL_F32_LIT            6, 0x391D89D9, 4
    R4_V_ADD_F32_LIT            6, 0x322BCC77, 6
    R4_V_RSQ_F32_E32            6, R_VSRC(6)

    ; --- Pass 2: x_new = x + sub * rstd_post * post_w (cached), store x (+ tap), ss2 ---
    ; all 26 x and post_w loads in flight at once (element e at e * 1024 bytes)
    R4_V_MOV_B32_E32            4, R_IMM(0)
    R4_GLOBAL_LOAD_B32          58, 1, 4, 0
    R4_GLOBAL_LOAD_B32          84, 1, 8, 0
    R4_GLOBAL_LOAD_B32          59, 1, 4, 1024
    R4_GLOBAL_LOAD_B32          85, 1, 8, 1024
    R4_GLOBAL_LOAD_B32          60, 1, 4, 2048
    R4_GLOBAL_LOAD_B32          86, 1, 8, 2048
    R4_GLOBAL_LOAD_B32          61, 1, 4, 3072
    R4_GLOBAL_LOAD_B32          87, 1, 8, 3072
    R4_GLOBAL_LOAD_B32          62, 1, 4, 4096
    R4_GLOBAL_LOAD_B32          88, 1, 8, 4096
    R4_GLOBAL_LOAD_B32          63, 1, 4, 5120
    R4_GLOBAL_LOAD_B32          89, 1, 8, 5120
    R4_GLOBAL_LOAD_B32          64, 1, 4, 6144
    R4_GLOBAL_LOAD_B32          90, 1, 8, 6144
    R4_GLOBAL_LOAD_B32          65, 1, 4, 7168
    R4_GLOBAL_LOAD_B32          91, 1, 8, 7168
    R4_GLOBAL_LOAD_B32          66, 1, 4, 8192
    R4_GLOBAL_LOAD_B32          92, 1, 8, 8192
    R4_GLOBAL_LOAD_B32          67, 1, 4, 9216
    R4_GLOBAL_LOAD_B32          93, 1, 8, 9216
    R4_GLOBAL_LOAD_B32          68, 1, 4, 10240
    R4_GLOBAL_LOAD_B32          94, 1, 8, 10240
    R4_GLOBAL_LOAD_B32          69, 1, 4, 11264
    R4_GLOBAL_LOAD_B32          95, 1, 8, 11264
    R4_GLOBAL_LOAD_B32          70, 1, 4, 12288
    R4_GLOBAL_LOAD_B32          96, 1, 8, 12288
    R4_GLOBAL_LOAD_B32          71, 1, 4, 13312
    R4_GLOBAL_LOAD_B32          97, 1, 8, 13312
    R4_GLOBAL_LOAD_B32          72, 1, 4, 14336
    R4_GLOBAL_LOAD_B32          98, 1, 8, 14336
    R4_GLOBAL_LOAD_B32          73, 1, 4, 15360
    R4_GLOBAL_LOAD_B32          99, 1, 8, 15360
    R4_GLOBAL_LOAD_B32          74, 1, 4, 16384
    R4_GLOBAL_LOAD_B32          100, 1, 8, 16384
    R4_GLOBAL_LOAD_B32          75, 1, 4, 17408
    R4_GLOBAL_LOAD_B32          101, 1, 8, 17408
    R4_GLOBAL_LOAD_B32          76, 1, 4, 18432
    R4_GLOBAL_LOAD_B32          102, 1, 8, 18432
    R4_GLOBAL_LOAD_B32          77, 1, 4, 19456
    R4_GLOBAL_LOAD_B32          103, 1, 8, 19456
    R4_GLOBAL_LOAD_B32          78, 1, 4, 20480
    R4_GLOBAL_LOAD_B32          104, 1, 8, 20480
    R4_GLOBAL_LOAD_B32          79, 1, 4, 21504
    R4_GLOBAL_LOAD_B32          105, 1, 8, 21504
    R4_GLOBAL_LOAD_B32          80, 1, 4, 22528
    R4_GLOBAL_LOAD_B32          106, 1, 8, 22528
    R4_GLOBAL_LOAD_B32          81, 1, 4, 23552
    R4_GLOBAL_LOAD_B32          107, 1, 8, 23552
    R4_GLOBAL_LOAD_B32          82, 1, 4, 24576
    R4_GLOBAL_LOAD_B32          108, 1, 8, 24576
    R4_GLOBAL_LOAD_B32          83, 1, 4, 25600
    R4_GLOBAL_LOAD_B32          109, 1, 8, 25600
    R4_S_WAIT_LOADCNT           0
    R4_V_MUL_F32_E32            32, R_VSRC(32), 6
    R4_V_FMAC_F32_E32           58, R_VSRC(32), 84
    R4_V_MOV_B32_E32            32, R_VSRC(58)
    R4_GLOBAL_STORE_B32         1, 32, 4, 0
    R4_V_MUL_F32_E32            33, R_VSRC(33), 6
    R4_V_FMAC_F32_E32           59, R_VSRC(33), 85
    R4_V_MOV_B32_E32            33, R_VSRC(59)
    R4_GLOBAL_STORE_B32         1, 33, 4, 1024
    R4_V_MUL_F32_E32            34, R_VSRC(34), 6
    R4_V_FMAC_F32_E32           60, R_VSRC(34), 86
    R4_V_MOV_B32_E32            34, R_VSRC(60)
    R4_GLOBAL_STORE_B32         1, 34, 4, 2048
    R4_V_MUL_F32_E32            35, R_VSRC(35), 6
    R4_V_FMAC_F32_E32           61, R_VSRC(35), 87
    R4_V_MOV_B32_E32            35, R_VSRC(61)
    R4_GLOBAL_STORE_B32         1, 35, 4, 3072
    R4_V_MUL_F32_E32            36, R_VSRC(36), 6
    R4_V_FMAC_F32_E32           62, R_VSRC(36), 88
    R4_V_MOV_B32_E32            36, R_VSRC(62)
    R4_GLOBAL_STORE_B32         1, 36, 4, 4096
    R4_V_MUL_F32_E32            37, R_VSRC(37), 6
    R4_V_FMAC_F32_E32           63, R_VSRC(37), 89
    R4_V_MOV_B32_E32            37, R_VSRC(63)
    R4_GLOBAL_STORE_B32         1, 37, 4, 5120
    R4_V_MUL_F32_E32            38, R_VSRC(38), 6
    R4_V_FMAC_F32_E32           64, R_VSRC(38), 90
    R4_V_MOV_B32_E32            38, R_VSRC(64)
    R4_GLOBAL_STORE_B32         1, 38, 4, 6144
    R4_V_MUL_F32_E32            39, R_VSRC(39), 6
    R4_V_FMAC_F32_E32           65, R_VSRC(39), 91
    R4_V_MOV_B32_E32            39, R_VSRC(65)
    R4_GLOBAL_STORE_B32         1, 39, 4, 7168
    R4_V_MUL_F32_E32            40, R_VSRC(40), 6
    R4_V_FMAC_F32_E32           66, R_VSRC(40), 92
    R4_V_MOV_B32_E32            40, R_VSRC(66)
    R4_GLOBAL_STORE_B32         1, 40, 4, 8192
    R4_V_MUL_F32_E32            41, R_VSRC(41), 6
    R4_V_FMAC_F32_E32           67, R_VSRC(41), 93
    R4_V_MOV_B32_E32            41, R_VSRC(67)
    R4_GLOBAL_STORE_B32         1, 41, 4, 9216
    R4_V_MUL_F32_E32            42, R_VSRC(42), 6
    R4_V_FMAC_F32_E32           68, R_VSRC(42), 94
    R4_V_MOV_B32_E32            42, R_VSRC(68)
    R4_GLOBAL_STORE_B32         1, 42, 4, 10240
    R4_V_MUL_F32_E32            43, R_VSRC(43), 6
    R4_V_FMAC_F32_E32           69, R_VSRC(43), 95
    R4_V_MOV_B32_E32            43, R_VSRC(69)
    R4_GLOBAL_STORE_B32         1, 43, 4, 11264
    R4_V_MUL_F32_E32            44, R_VSRC(44), 6
    R4_V_FMAC_F32_E32           70, R_VSRC(44), 96
    R4_V_MOV_B32_E32            44, R_VSRC(70)
    R4_GLOBAL_STORE_B32         1, 44, 4, 12288
    R4_V_MUL_F32_E32            45, R_VSRC(45), 6
    R4_V_FMAC_F32_E32           71, R_VSRC(45), 97
    R4_V_MOV_B32_E32            45, R_VSRC(71)
    R4_GLOBAL_STORE_B32         1, 45, 4, 13312
    R4_V_MUL_F32_E32            46, R_VSRC(46), 6
    R4_V_FMAC_F32_E32           72, R_VSRC(46), 98
    R4_V_MOV_B32_E32            46, R_VSRC(72)
    R4_GLOBAL_STORE_B32         1, 46, 4, 14336
    R4_V_MUL_F32_E32            47, R_VSRC(47), 6
    R4_V_FMAC_F32_E32           73, R_VSRC(47), 99
    R4_V_MOV_B32_E32            47, R_VSRC(73)
    R4_GLOBAL_STORE_B32         1, 47, 4, 15360
    R4_V_MUL_F32_E32            48, R_VSRC(48), 6
    R4_V_FMAC_F32_E32           74, R_VSRC(48), 100
    R4_V_MOV_B32_E32            48, R_VSRC(74)
    R4_GLOBAL_STORE_B32         1, 48, 4, 16384
    R4_V_MUL_F32_E32            49, R_VSRC(49), 6
    R4_V_FMAC_F32_E32           75, R_VSRC(49), 101
    R4_V_MOV_B32_E32            49, R_VSRC(75)
    R4_GLOBAL_STORE_B32         1, 49, 4, 17408
    R4_V_MUL_F32_E32            50, R_VSRC(50), 6
    R4_V_FMAC_F32_E32           76, R_VSRC(50), 102
    R4_V_MOV_B32_E32            50, R_VSRC(76)
    R4_GLOBAL_STORE_B32         1, 50, 4, 18432
    R4_V_MUL_F32_E32            51, R_VSRC(51), 6
    R4_V_FMAC_F32_E32           77, R_VSRC(51), 103
    R4_V_MOV_B32_E32            51, R_VSRC(77)
    R4_GLOBAL_STORE_B32         1, 51, 4, 19456
    R4_V_MUL_F32_E32            52, R_VSRC(52), 6
    R4_V_FMAC_F32_E32           78, R_VSRC(52), 104
    R4_V_MOV_B32_E32            52, R_VSRC(78)
    R4_GLOBAL_STORE_B32         1, 52, 4, 20480
    R4_V_MUL_F32_E32            53, R_VSRC(53), 6
    R4_V_FMAC_F32_E32           79, R_VSRC(53), 105
    R4_V_MOV_B32_E32            53, R_VSRC(79)
    R4_GLOBAL_STORE_B32         1, 53, 4, 21504
    R4_V_MUL_F32_E32            54, R_VSRC(54), 6
    R4_V_FMAC_F32_E32           80, R_VSRC(54), 106
    R4_V_MOV_B32_E32            54, R_VSRC(80)
    R4_GLOBAL_STORE_B32         1, 54, 4, 22528
    R4_V_MUL_F32_E32            55, R_VSRC(55), 6
    R4_V_FMAC_F32_E32           81, R_VSRC(55), 107
    R4_V_MOV_B32_E32            55, R_VSRC(81)
    R4_GLOBAL_STORE_B32         1, 55, 4, 23552
    R4_V_MUL_F32_E32            56, R_VSRC(56), 6
    R4_V_FMAC_F32_E32           82, R_VSRC(56), 108
    R4_V_MOV_B32_E32            56, R_VSRC(82)
    R4_GLOBAL_STORE_B32         1, 56, 4, 24576
    R4_V_MUL_F32_E32            57, R_VSRC(57), 6
    R4_V_FMAC_F32_E32           83, R_VSRC(57), 109
    R4_V_MOV_B32_E32            57, R_VSRC(83)
    R4_GLOBAL_STORE_B32         1, 57, 4, 25600
    R4_S_CMP_EQ_U32             30, R_IMM(0)
    R4_S_CBRANCH_SCC1           .no_tap_st
    R4_GLOBAL_STORE_B32         1, 32, 14, 0
    R4_GLOBAL_STORE_B32         1, 33, 14, 1024
    R4_GLOBAL_STORE_B32         1, 34, 14, 2048
    R4_GLOBAL_STORE_B32         1, 35, 14, 3072
    R4_GLOBAL_STORE_B32         1, 36, 14, 4096
    R4_GLOBAL_STORE_B32         1, 37, 14, 5120
    R4_GLOBAL_STORE_B32         1, 38, 14, 6144
    R4_GLOBAL_STORE_B32         1, 39, 14, 7168
    R4_GLOBAL_STORE_B32         1, 40, 14, 8192
    R4_GLOBAL_STORE_B32         1, 41, 14, 9216
    R4_GLOBAL_STORE_B32         1, 42, 14, 10240
    R4_GLOBAL_STORE_B32         1, 43, 14, 11264
    R4_GLOBAL_STORE_B32         1, 44, 14, 12288
    R4_GLOBAL_STORE_B32         1, 45, 14, 13312
    R4_GLOBAL_STORE_B32         1, 46, 14, 14336
    R4_GLOBAL_STORE_B32         1, 47, 14, 15360
    R4_GLOBAL_STORE_B32         1, 48, 14, 16384
    R4_GLOBAL_STORE_B32         1, 49, 14, 17408
    R4_GLOBAL_STORE_B32         1, 50, 14, 18432
    R4_GLOBAL_STORE_B32         1, 51, 14, 19456
    R4_GLOBAL_STORE_B32         1, 52, 14, 20480
    R4_GLOBAL_STORE_B32         1, 53, 14, 21504
    R4_GLOBAL_STORE_B32         1, 54, 14, 22528
    R4_GLOBAL_STORE_B32         1, 55, 14, 23552
    R4_GLOBAL_STORE_B32         1, 56, 14, 24576
    R4_GLOBAL_STORE_B32         1, 57, 14, 25600
.no_tap_st:
    R4_V_FMAC_F32_E32           4, R_VSRC(32), 32
    R4_V_FMAC_F32_E32           4, R_VSRC(33), 33
    R4_V_FMAC_F32_E32           4, R_VSRC(34), 34
    R4_V_FMAC_F32_E32           4, R_VSRC(35), 35
    R4_V_FMAC_F32_E32           4, R_VSRC(36), 36
    R4_V_FMAC_F32_E32           4, R_VSRC(37), 37
    R4_V_FMAC_F32_E32           4, R_VSRC(38), 38
    R4_V_FMAC_F32_E32           4, R_VSRC(39), 39
    R4_V_FMAC_F32_E32           4, R_VSRC(40), 40
    R4_V_FMAC_F32_E32           4, R_VSRC(41), 41
    R4_V_FMAC_F32_E32           4, R_VSRC(42), 42
    R4_V_FMAC_F32_E32           4, R_VSRC(43), 43
    R4_V_FMAC_F32_E32           4, R_VSRC(44), 44
    R4_V_FMAC_F32_E32           4, R_VSRC(45), 45
    R4_V_FMAC_F32_E32           4, R_VSRC(46), 46
    R4_V_FMAC_F32_E32           4, R_VSRC(47), 47
    R4_V_FMAC_F32_E32           4, R_VSRC(48), 48
    R4_V_FMAC_F32_E32           4, R_VSRC(49), 49
    R4_V_FMAC_F32_E32           4, R_VSRC(50), 50
    R4_V_FMAC_F32_E32           4, R_VSRC(51), 51
    R4_V_FMAC_F32_E32           4, R_VSRC(52), 52
    R4_V_FMAC_F32_E32           4, R_VSRC(53), 53
    R4_V_FMAC_F32_E32           4, R_VSRC(54), 54
    R4_V_FMAC_F32_E32           4, R_VSRC(55), 55
    R4_V_FMAC_F32_E32           4, R_VSRC(56), 56
    R4_V_FMAC_F32_E32           4, R_VSRC(57), 57

    R4_WAVE32_SUM_F32           4, 5
    R4_V_LSHLREV_B32_E32        5, R_IMM(2), 2
    R4_V_CMP_EQ_U32_E32         R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32       28, S_VCC_LO
    R4_DS_STORE_B32             5, 4, PB_PART
    R4_S_WAIT_DSCNT             0
    R4_S_MOV_B32                S_EXEC_LO, 28
    R4_S_BARRIER

    R4_V_MOV_B32_E32            6, R_IMM(0)
    R4_DS_LOAD_B32              4, 6, PB_PART + 0
    R4_DS_LOAD_B32              5, 6, PB_PART + 4
    R4_DS_LOAD_B32              7, 6, PB_PART + 8
    R4_DS_LOAD_B32              8, 6, PB_PART + 12
    R4_S_WAIT_DSCNT             0
    R4_V_ADD_F32_E32            4, R_VSRC(4), 5
    R4_V_ADD_F32_E32            7, R_VSRC(7), 8
    R4_V_ADD_F32_E32            4, R_VSRC(4), 7
    R4_DS_LOAD_B32              5, 6, PB_PART + 16
    R4_DS_LOAD_B32              7, 6, PB_PART + 20
    R4_DS_LOAD_B32              8, 6, PB_PART + 24
    R4_DS_LOAD_B32              9, 6, PB_PART + 28
    R4_S_WAIT_DSCNT             0
    R4_V_ADD_F32_E32            5, R_VSRC(5), 7
    R4_V_ADD_F32_E32            8, R_VSRC(8), 9
    R4_V_ADD_F32_E32            5, R_VSRC(5), 8
    R4_V_ADD_F32_E32            4, R_VSRC(4), 5

    ; rstd_pre = rsq(ss2 / 6656 + 1e-5) -> v6
    R4_V_MUL_F32_LIT            6, 0x391D89D9, 4
    R4_V_ADD_F32_LIT            6, 0x3727C5AC, 6
    R4_V_RSQ_F32_E32            6, R_VSRC(6)

    ; --- Pass 3: pre_w * cached x_new -> Q8_1 (all 26 pre_w loads at once) ---
    R4_S_MOV_B32_LIT            29, 256             ; gid stride
    R4_V_MOV_B32_E32            7, R_VSRC(0)        ; gid = tid
    R4_GLOBAL_LOAD_B32          58, 1, 10, 0
    R4_GLOBAL_LOAD_B32          59, 1, 10, 1024
    R4_GLOBAL_LOAD_B32          60, 1, 10, 2048
    R4_GLOBAL_LOAD_B32          61, 1, 10, 3072
    R4_GLOBAL_LOAD_B32          62, 1, 10, 4096
    R4_GLOBAL_LOAD_B32          63, 1, 10, 5120
    R4_GLOBAL_LOAD_B32          64, 1, 10, 6144
    R4_GLOBAL_LOAD_B32          65, 1, 10, 7168
    R4_GLOBAL_LOAD_B32          66, 1, 10, 8192
    R4_GLOBAL_LOAD_B32          67, 1, 10, 9216
    R4_GLOBAL_LOAD_B32          68, 1, 10, 10240
    R4_GLOBAL_LOAD_B32          69, 1, 10, 11264
    R4_GLOBAL_LOAD_B32          70, 1, 10, 12288
    R4_GLOBAL_LOAD_B32          71, 1, 10, 13312
    R4_GLOBAL_LOAD_B32          72, 1, 10, 14336
    R4_GLOBAL_LOAD_B32          73, 1, 10, 15360
    R4_GLOBAL_LOAD_B32          74, 1, 10, 16384
    R4_GLOBAL_LOAD_B32          75, 1, 10, 17408
    R4_GLOBAL_LOAD_B32          76, 1, 10, 18432
    R4_GLOBAL_LOAD_B32          77, 1, 10, 19456
    R4_GLOBAL_LOAD_B32          78, 1, 10, 20480
    R4_GLOBAL_LOAD_B32          79, 1, 10, 21504
    R4_GLOBAL_LOAD_B32          80, 1, 10, 22528
    R4_GLOBAL_LOAD_B32          81, 1, 10, 23552
    R4_GLOBAL_LOAD_B32          82, 1, 10, 24576
    R4_GLOBAL_LOAD_B32          83, 1, 10, 25600
    R4_S_WAIT_LOADCNT           0
    R4_V_MUL_F32_E32            8, R_VSRC(32), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 58
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(33), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 59
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(34), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 60
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(35), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 61
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(36), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 62
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(37), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 63
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(38), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 64
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(39), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 65
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(40), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 66
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(41), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 67
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(42), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 68
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(43), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 69
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(44), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 70
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(45), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 71
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(46), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 72
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(47), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 73
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(48), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 74
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(49), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 75
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(50), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 76
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(51), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 77
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(52), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 78
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(53), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 79
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(54), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 80
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(55), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 81
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(56), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 82
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22
    R4_V_ADD_NC_U32_E32         7, 29, 7
    R4_V_MUL_F32_E32            8, R_VSRC(57), 6
    R4_V_MUL_F32_E32            8, R_VSRC(8), 83
    WAVE32_QUANT_Q8_1           8, 7, 12, 10, 22

    R4_S_WAIT_STORECNT          0
    R4_S_ENDPGM
