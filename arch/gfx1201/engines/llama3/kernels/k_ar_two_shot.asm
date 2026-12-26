; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; llama3/kernels/k_ar_two_shot.asm - gfx1201 PCIe reduce-scatter + all-gather
;
; Same FP32 residual update and 64-byte kernarg as k_lamport_ar_res:
;   +0x00 x, +0x08 part (distinct local f32[H]), +0x10 slots, +0x18 status
;   (u64 pointers, 16-byte aligned); +0x20 H (4096/8192), +0x24 n (1..8),
;   +0x28 rank, +0x2C call, +0x30 timeout ticks (100 MHz, 0 = 2 s),
;   +0x34 flags (bit 0: balanced rank tree at power-of-two n, else linear),
;   +0x38 zero (test build: u64 timestamp pair VA).
; Launch: grid_x = H/4, block_x = 256, lds_bytes = 0. Use ordered dispatches.
; At n=1 just add part to x. Otherwise share 3*n*H dwords of coherent GTT
; filled with -0, and 8 zeroed status dwords. Start all calls at 0, increment
; together, wrap after 0xfffffffe. Check status[0] after each sync; discard
; the batch on a timeout. Diagnostics follow k_lamport_ar_res (the missing
; peer for a gather is the owner). Never reset live slots or status.
;
; Wave i's owner is ((i & 31) % n). Non-owners publish canonicalized parts;
; the owner keeps its own in registers, polls the other rows, and publishes
; the sum INSTEAD of its part. The sum cannot recreate -0: inputs have no
; -0, exact cancellation rounds to +0, and a nonzero sum is at least one
; FP32 subnormal quantum. The other ranks poll just that row. At TP2
; both publish a part and read just the peer. In either case a ready result
; proves all ranks reached call c after reading c-1. Each writer can now
; clear its own c-1 slice. That store drains before exit, before the writer
; can reuse this slice at c+2. Every transfer uses data-as-flag, not a fence
; on a separate doorbell. The two local barriers pace the PCIe reads, not
; visibility: first after publishing parts, then after publishing sums. An
; owner must also reach the second barrier on error. No cross-WG waits.
;
; s32 = owner (n for TP2), s47 = retry count. Check time on every miss, but
; avoid serializing all waves on the same uncached status word each retry.
; k_ar_res_norm_q8_1 uses one WG and covers H=8192 with two B128s per lane.
; ============================================================================
%define AR_TWO_SHOT 1
%include "k_lamport_ar_res.asm"

%ifdef AR_BATCH
    AR_BATCH_DESC
%elifdef AR_NORM_Q8
%ifdef AR_TIMESTAMPS
RDNA4_KERNEL_DESC 256, 96, 32768, 112, 0, 0x80
%else
RDNA4_KERNEL_DESC 256, 80, 32768, 112, 0, 0x80
%endif
%else
RDNA4_KERNEL_DESC 256, 64, 0, 56, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32                2, S_TTMP9
    R4_COLL_S_GET_REALTIME      20
    R4_S_LOAD_B256              4, 0, 0
    R4_S_LOAD_B256              12, 0, 32
%ifdef AR_BATCH
    AR_BATCH_ROW
%else
%ifdef AR_NORM_Q8
    R4_S_LOAD_B128              36, 0, 64
%ifdef AR_TIMESTAMPS
    R4_S_LOAD_B64               30, 0, 80
%endif
    R4_V_LSHLREV_B32_E32        1, R_IMM(4), 0
%else
    R4_S_LSHL_B32               24, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32         1, 24, 0
    R4_V_LSHLREV_B32_E32        1, R_IMM(4), 1
%endif
    R4_S_WAIT_KMCNT             0
%endif
    R4_GLOBAL_LOAD_B128         4, 1, 6, 0
    R4_GLOBAL_LOAD_B128         8, 1, 4, 0
%ifdef AR_NORM_Q8
    R4_S_MOV_B32                34, 38
    R4_S_MOV_B32                38, 36
    R4_S_MOV_B32                39, 37
    R4_S_MOV_B32                36, 18
    R4_S_MOV_B32                37, 19
    R4_GLOBAL_LOAD_B128         68, 1, 36, 0
    R4_S_LSHR_B32               35, 12, R_IMM(13)
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .loaded
    R4_GLOBAL_LOAD_B128         60, 1, 6, 16384
    R4_GLOBAL_LOAD_B128         64, 1, 4, 16384
    R4_GLOBAL_LOAD_B128         72, 1, 36, 16384
.loaded:
%elifdef AR_TIMESTAMPS
%ifndef AR_BATCH
    R4_S_MOV_B32                30, 18
    R4_S_MOV_B32                31, 19
%endif
%endif
    R4_S_CMP_EQ_U32             13, R_IMM(1)
    R4_S_CBRANCH_SCC1           .tp1

    AR_SLOTS
    R4_S_MOV_B32                47, R_IMM(0)
    R4_V_MOV_B32_E32            12, R_IMM(0)
    R4_S_MOV_B32                32, 13
    R4_S_CMP_EQ_U32             13, R_IMM(2)
    R4_S_CBRANCH_SCC1           .chosen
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
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .publish
    AR_CANONICALIZE             60
%endif
.publish:
    R4_S_CMP_EQ_U32             32, 14
    R4_S_CBRANCH_SCC1           .use_local
    R4_COLL_GLOBAL_STORE_B128   2, 4, 8, 0, R4_COLL_SYS_BYPASS
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .sent
    R4_COLL_GLOBAL_STORE_B128   2, 60, 8, 16384, R4_COLL_SYS_BYPASS
.sent:
%endif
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
%assign elem elem+1
%endrep
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .published
%assign elem 0
%rep 4
    R4_V_MOV_B32_E32            76+4*sender+elem, R_VSRC(60+elem)
%assign elem elem+1
%endrep
%endif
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
    R4_S_CBRANCH_SCC0           .residual
.sum:
    AR_RANK_SUM
    R4_S_CMP_EQ_U32             32, 13
    R4_S_CBRANCH_SCC1           .residual
    R4_COLL_GLOBAL_STORE_B128   2, 16, 8, 0, R4_COLL_SYS_BYPASS
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .sum_sent
    R4_COLL_GLOBAL_STORE_B128   2, 76, 8, 16384, R4_COLL_SYS_BYPASS
.sum_sent:
%endif
    R4_S_WAIT_STORECNT          0
    R4_S_BARRIER

.residual:
%assign elem 0
%rep 4
    R4_V_ADD_F32_E32            8+elem, R_VSRC(8+elem), 16+elem
    R4_V_MOV_B32_E32            4+elem, 3
%assign elem elem+1
%endrep
    R4_COLL_GLOBAL_STORE_B128   3, 4, 8, 0, R4_COLL_SYS_BYPASS
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .write
%assign elem 0
%rep 4
    R4_V_ADD_F32_E32            64+elem, R_VSRC(64+elem), 76+elem
%assign elem elem+1
%endrep
    R4_COLL_GLOBAL_STORE_B128   3, 4, 8, 16384, R4_COLL_SYS_BYPASS
%endif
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
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .write
%assign elem 0
%rep 4
    R4_V_ADD_F32_E32            64+elem, R_VSRC(64+elem), 60+elem
%assign elem elem+1
%endrep
%endif
.write:
    R4_COLL_GLOBAL_STORE_B128   1, 8, 4, 0
%ifdef AR_NORM_Q8
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .stamps
    R4_COLL_GLOBAL_STORE_B128   1, 64, 4, 16384
%endif
.stamps:
%ifdef AR_TIMESTAMPS
    R4_S_WAIT_KMCNT             0
    R4_S_CMP_EQ_U32             2, R_IMM(0)
    R4_S_CBRANCH_SCC0           .finish
    R4_V_CMP_EQ_U32_E32         R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32       40, S_VCC_LO
    R4_S_CBRANCH_EXECZ          .restore
    AR_STAMPS
.restore:
    R4_S_MOV_B32                S_EXEC_LO, 40
%endif
.finish:
%ifdef AR_NORM_Q8
    R4_S_BRANCH                 .norm
%else
    R4_S_WAIT_STORECNT          0
    R4_S_ENDPGM
%endif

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
%ifdef AR_NORM_Q8
%assign elem 0
%rep 4
    R4_V_MOV_B32_E32            8+elem, R_IMM(0)
    R4_V_MOV_B32_E32            64+elem, R_IMM(0)
%assign elem elem+1
%endrep
    R4_S_BRANCH                 .norm
%else
    R4_S_BRANCH                 .finish
%endif
