; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; llama3/kernels/k_lamport_ar_res.asm - gfx1201 Wave32 PCIe all-reduce
;
; x[i] += sum(part[rank][i]) in FP32, with the same grouping on every GPU.
; By default fold ranks 0..n-1 from left to right. At power-of-two TP the
; optional balanced tree preserves the association of locally reduced subtrees:
; ((r0+r1)+(r2+r3)) + ((r4+r5)+(r6+r7)) at TP8, the left half at TP4.
; TP1 adds part directly, with no communication. Otherwise the data IS the
; ready flag: canonicalize -0 to +0 and test every dword of every B128 load.
; No atomicity of a whole vector and no visibility of a separate flag needed.
;
; Kernarg (64 bytes, buffers aligned to 16 bytes):
;   +0x00: u64 x        (local f32[H], in/out residual)
;   +0x08: u64 part     (local f32[H], distinct from x)
;   +0x10: u64 slots    (shared coherent GTT f32[3][n][H], initially -0)
;   +0x18: u64 status   (shared coherent GTT u32[8], initially zero)
;   +0x20: u32 H        (4096 or 8192)
;   +0x24: u32 n        (1..8, slots/status may be null at n=1)
;   +0x28: u32 rank     (0..n-1)
;   +0x2C: u32 call     (start at 0, increment together, wrap after 0xfffffffe)
;   +0x30: u32 timeout  (100 MHz GET_REALTIME ticks, 0 = 200000000, about 2 s)
;   +0x34: u32 flags    (bit 0 = balanced tree if n is a power of two)
;   +0x38: reserved     (zero; test build only: u64 timestamp pair VA)
; Launch: grid_x = H/4, block_x = 32, lds_bytes = 0. One wave per 128 floats.
; Use ordered dispatches on each queue, including the producer and consumer.
; Check status[0] after every sync; discard the batch on error. Status words:
;   code (1 = timeout), rank, call, missing peer, slot, WG, elapsed ticks, 0.
;
; Each wave publishes its own slice of slot c%3 and polls that slice from all
; ranks with system-scope bypass accesses. Seeing every peer's call c proves
; each finished reading call c-1 before publishing c. Only now may this writer
; clear its slice of (c+2)%3. It waits for that store before exiting and is
; the only writer to reuse the slice, two calls later. No cross-WG barrier.
;
; s4:15 = pointers, H, n, rank, call; s16 timeout, s17 rank stride, s18 slot,
; s19 slot stride, s20:23 clocks, s28 pending mask, s29 flags. v1 byte index, v2:3 own
; write/clear offsets, v4:7 part, v8:11 x, v16:47 snapshots, v48:55 offsets.
; k_ar_two_shot includes the slot, poll, rank tree and error macros below.
; Its fused build also polls a second B128 per lane when s35 != 0 (H=8192),
; keeping those snapshots in v76:107 under the same per-peer pending bit.
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

; Byte offset of the second B128 per lane in fused builds (H=8192 here).
%ifndef AR_STRIPE
%define AR_STRIPE 16384
%endif

%macro AR_ADD 2
%assign elem 0
%rep 4
    R4_V_ADD_F32_E32            16+4*(%1)+elem, R_VSRC(16+4*(%1)+elem), 16+4*(%2)+elem
%assign elem elem+1
%endrep
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           %%done
%assign elem 0
%rep 4
    R4_V_ADD_F32_E32            76+4*(%1)+elem, R_VSRC(76+4*(%1)+elem), 76+4*(%2)+elem
%assign elem elem+1
%endrep
%%done:
%endif
%endmacro

%macro AR_SLOTS 0
    R4_S_MOV_B32                29, 17
    R4_S_MOV_B32_LIT            3, 0x80000000
    R4_S_LSHL_B32               17, 12, R_IMM(2)
    R4_S_MUL_I32                19, 17, 13
    R4_COLL_S_MUL_HI_U32_LIT    24, 15, 0xaaaaaaab
    R4_S_LSHR_B32               24, 24, R_IMM(1)
    R4_S_MUL_I32                24, 24, R_IMM(3)
    R4_S_SUB_CO_U32             18, 15, 24
    R4_S_SUB_CO_U32             25, 18, R_IMM(1)
    R4_S_CBRANCH_SCC0           %%prev
    R4_S_MOV_B32                25, R_IMM(2)
%%prev:
    R4_S_MUL_I32                24, 18, 19
    R4_S_MUL_I32                25, 25, 19
    R4_S_MUL_I32                26, 14, 17
    R4_S_ADD_CO_U32             27, 24, 26
    R4_S_ADD_CO_U32             25, 25, 26
    R4_V_ADD_NC_U32_E32         2, 27, 1
    R4_V_ADD_NC_U32_E32         3, 25, 1
    R4_V_ADD_NC_U32_E32         48, 24, 1
%assign peer 1
%rep 7
    R4_V_ADD_NC_U32_E32         48+peer, 17, 47+peer
%assign peer peer+1
%endrep
    R4_S_LSHL_B32               28, R_IMM(1), 13
    R4_S_SUB_CO_U32             28, 28, R_IMM(1)
    R4_S_CMP_EQ_U32             16, R_IMM(0)
    R4_S_CBRANCH_SCC0           %%publish
    R4_S_MOV_B32_LIT            16, 200000000
%%publish:
%endmacro

%macro AR_CANONICALIZE 1
%assign elem 0
%rep 4
    R4_V_CMP_NE_U32_E32         3, %1+elem
    R4_V_CNDMASK_B32_E32        %1+elem, R_IMM(0), %1+elem
%assign elem elem+1
%endrep
%endmacro

%macro AR_POLL 0
.poll:
%assign peer 0
%rep 8
    R4_COLL_S_BITCMP1_B32       28, R_IMM(peer)
    R4_S_CBRANCH_SCC0           .loaded_%[peer]
    R4_COLL_GLOBAL_LOAD_B128_SYS 16+4*peer, 48+peer, 8, 0
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .loaded_%[peer]
    R4_COLL_GLOBAL_LOAD_B128_SYS 76+4*peer, 48+peer, 8, AR_STRIPE
%endif
.loaded_%[peer]:
%assign peer peer+1
%endrep
    R4_S_WAIT_LOADCNT           0
%assign peer 0
%rep 8
    R4_COLL_S_BITCMP1_B32       28, R_IMM(peer)
    R4_S_CBRANCH_SCC0           .checked_%[peer]
%assign elem 0
%rep 4
    R4_V_CMP_EQ_U32_E32         3, 16+4*peer+elem
    R4_S_CBRANCH_VCCNZ          .checked_%[peer]
%assign elem elem+1
%endrep
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .ready_%[peer]
%assign elem 0
%rep 4
    R4_V_CMP_EQ_U32_E32         3, 76+4*peer+elem
    R4_S_CBRANCH_VCCNZ          .checked_%[peer]
%assign elem elem+1
%endrep
.ready_%[peer]:
%endif
    R4_COLL_S_BITSET0_B32       28, R_IMM(peer)
.checked_%[peer]:
%assign peer peer+1
%endrep
    R4_S_CMP_EQ_U32             28, R_IMM(0)
    R4_S_CBRANCH_SCC0           .miss
%ifdef AR_TIMESTAMPS
    R4_COLL_S_GET_REALTIME      22
%endif
%endmacro

%macro AR_RANK_SUM 0
    R4_COLL_S_BITCMP1_B32       29, R_IMM(0)
    R4_S_CBRANCH_SCC0           %%linear
    R4_S_CMP_EQ_U32             13, R_IMM(4)
    R4_S_CBRANCH_SCC1           %%tree4
    R4_S_CMP_EQ_U32             13, R_IMM(8)
    R4_S_CBRANCH_SCC0           %%linear
    AR_ADD                      4, 5
    AR_ADD                      6, 7
    AR_ADD                      4, 6
%%tree4:
    AR_ADD                      0, 1
    AR_ADD                      2, 3
    AR_ADD                      0, 2
    R4_S_CMP_EQ_U32             13, R_IMM(4)
    R4_S_CBRANCH_SCC1           %%done
    AR_ADD                      0, 4
    R4_S_BRANCH                 %%done
%%linear:
%assign peer 1
%rep 7
%if peer > 1
    R4_S_CMP_EQ_U32             13, R_IMM(peer)
    R4_S_CBRANCH_SCC1           %%done
%endif
    AR_ADD                      0, peer
%assign peer peer+1
%endrep
%%done:
%endmacro

%macro AR_STAMPS 0
    R4_V_MOV_B32_E32            4, 20
    R4_V_MOV_B32_E32            5, 21
    R4_V_MOV_B32_E32            6, 22
    R4_V_MOV_B32_E32            7, 23
    R4_COLL_GLOBAL_STORE_B128   0, 4, 30, 0, R4_COLL_SYS_BYPASS
%endmacro

%macro AR_REPORT_TIMEOUT 1
    R4_S_MOV_B32                S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32            14, R_IMM(1)
    R4_V_MOV_B32_E32            15, R_IMM(0)
    R4_COLL_GLOBAL_ATOMIC_CMPSWAP_B32_SYS 13, 12, 14, 10, 0
    R4_S_WAIT_LOADCNT           0
    R4_V_CMP_NE_U32_E32         R_IMM(0), 13
    R4_S_CBRANCH_VCCNZ          %1
    R4_COLL_S_CTZ_I32_B32       25, 28
%ifdef AR_TWO_SHOT
    R4_S_CMP_EQ_U32             32, 14
    R4_S_CBRANCH_SCC1           %%sender
    R4_S_CMP_EQ_U32             32, 13
    R4_S_CBRANCH_SCC1           %%sender
    R4_S_MOV_B32                25, 32
%%sender:
%endif
    R4_V_MOV_B32_E32            5, 14
    R4_V_MOV_B32_E32            6, 15
    R4_V_MOV_B32_E32            7, 25
    R4_V_MOV_B32_E32            8, 18
    R4_V_MOV_B32_E32            9, 2
    R4_V_MOV_B32_E32            10, 24
    R4_V_MOV_B32_E32            11, R_IMM(0)
    R4_COLL_GLOBAL_STORE_B32_SYS 12, 5, 10, 4
    R4_COLL_GLOBAL_STORE_B64    12, 6, 10, 8, R4_COLL_SYS_BYPASS
    R4_COLL_GLOBAL_STORE_B128   12, 8, 10, 16, R4_COLL_SYS_BYPASS
%endmacro

%ifndef AR_TWO_SHOT
RDNA4_KERNEL_DESC 256, 64, 0, 56, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32                2, S_TTMP9
    R4_COLL_S_GET_REALTIME      20
    R4_S_LOAD_B256              4, 0, 0
    R4_S_LOAD_B256              12, 0, 32
    R4_S_LSHL_B32               24, 2, R_IMM(5)
    R4_V_ADD_NC_U32_E32         1, 24, 0
    R4_V_LSHLREV_B32_E32        1, R_IMM(4), 1
    R4_S_WAIT_KMCNT             0
    R4_GLOBAL_LOAD_B128         4, 1, 6, 0
    R4_GLOBAL_LOAD_B128         8, 1, 4, 0
%ifdef AR_TIMESTAMPS
    R4_S_MOV_B32                30, 18
    R4_S_MOV_B32                31, 19
%endif
    R4_S_CMP_EQ_U32             13, R_IMM(1)
    R4_S_CBRANCH_SCC1           .tp1

    AR_SLOTS
    R4_S_WAIT_LOADCNT           0
    AR_CANONICALIZE             4
    R4_COLL_GLOBAL_STORE_B128   2, 4, 8, 0, R4_COLL_SYS_BYPASS
    AR_POLL
    AR_RANK_SUM
%assign elem 0
%rep 4
    R4_V_ADD_F32_E32            8+elem, R_VSRC(8+elem), 16+elem
    R4_V_MOV_B32_E32            4+elem, 3
%assign elem elem+1
%endrep
    R4_COLL_GLOBAL_STORE_B128   3, 4, 8, 0, R4_COLL_SYS_BYPASS
    R4_S_BRANCH                 .write

.tp1:
    R4_S_WAIT_LOADCNT           0
%ifdef AR_TIMESTAMPS
    R4_COLL_S_GET_REALTIME      22
%endif
%assign elem 0
%rep 4
    R4_V_ADD_F32_E32            8+elem, R_VSRC(8+elem), 4+elem
%assign elem elem+1
%endrep
.write:
    R4_COLL_GLOBAL_STORE_B128   1, 8, 4, 0
%ifdef AR_TIMESTAMPS
    R4_S_WAIT_KMCNT             0
    R4_S_CMP_EQ_U32             2, R_IMM(0)
    R4_S_CBRANCH_SCC0           .done
    R4_S_MOV_B32                S_EXEC_LO, R_IMM(1)
    AR_STAMPS
%endif
.done:
    R4_S_WAIT_STORECNT          0
    R4_S_ENDPGM

.miss:
    R4_V_MOV_B32_E32            12, R_IMM(0)
    R4_COLL_GLOBAL_LOAD_B32_SYS 13, 12, 10, 0
    R4_COLL_S_GET_REALTIME      22
    R4_S_WAIT_KMCNT             0
    R4_S_SUB_CO_U32             24, 22, 20
    R4_COLL_S_SUB_CO_CI_U32     25, 23, 21
    R4_S_WAIT_LOADCNT           0
    R4_V_CMP_NE_U32_E32         R_IMM(0), 13
    R4_S_CBRANCH_VCCNZ          .done
    R4_S_CMP_EQ_U32             25, R_IMM(0)
    R4_S_CBRANCH_SCC0           .timeout
    R4_S_CMP_GE_U32             24, 16
    R4_S_CBRANCH_SCC1           .timeout
    R4_COLL_S_SLEEP             1
    R4_S_BRANCH                 .poll

.timeout:
    AR_REPORT_TIMEOUT           .done
    R4_S_BRANCH                 .done
%endif
