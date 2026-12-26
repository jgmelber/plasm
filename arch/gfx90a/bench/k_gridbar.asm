; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx90a/bench/k_gridbar.asm - grid barriers on MI250 / MI210 (gfx90a)
;
; One wave64 per workgroup, all resident (104, 208 or 416 WGs on 104 CUs).
; Each round is one grid barrier between dependent phases of a megakernel.
; Kernarg (20 B): +0 u64 counters (10 KiB incl. data and flags), +8 u32 n_rounds,
;                 +12 u32 n_wg (multiple of 8), +16 u32 mode.
; mode bits:
;   1  agent release: wait for payload stores before publishing arrival
;   2  agent acquire: invalidate vector L1 after the wait
;   4  s_sleep 1 in the spin loop
;   8  two levels: 8 group counters (wg & 7, 256 B apart) + one top counter at
;      +2048; the last arrival of a group increments the top counter
;   64 data check: each round lane 0 stores the round to data[wg] (+4096);
;      after the barrier it loads data[(wg + 1 + 7 * round) % n_wg]
;      and counts values < round (stale) in the error counter (+3072);
;      data store and load with glc
;   128 data check with plain (cpol 0) store and load
;   1024 flag barrier instead of counters: lane 0 stores the round to
;      flags[wg] (+8192); every lane polls flags[lane + 64 j] with glc until
;      all >= round. The host sets flags[n_wg..511] = 0xFFFFFFFF.
; Every spin gives up after 2^20 polls and increments the error counter.
; Launch: block 64, grid n_wg * 64. Final top counter = n_rounds * n_wg
; (one level) or n_rounds * 8 (two levels).
; Flag barrier: counters +2048 untouched, flags[0..n_wg-1] = n_rounds.
; ============================================================================
bits 64
%include "cdna2_gfx90a.inc"

%macro C4_GLOBAL_ATOMIC_INC 6               ; vdst, vaddr, vdata, saddr, offset, cpol
    C4_GLOBAL 0x4B, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_GLOBAL_ATOMIC_ADD 6
    C4_GLOBAL 0x42, %1, %2, %3, %4, %5, %6
%endmacro
%macro C4_V_MIN_U32 3                       ; vdst, src0, vsrc1
    C4_VOP2 0x0E, %1, %2, %3
%endmacro
%macro C4_S_SLEEP 1
    C4_SOPP 0x0E, (%1)
%endmacro
%macro TESTMODE 1                           ; SCC = (mode & bit) != 0
    C4_S_AND_B32 26, 14, R_IMM(%1)
%endmacro
%macro TESTHI 1                             ; SCC = ((mode >> 6) & bit) != 0
    C4_S_AND_B32 26, 13, R_IMM(%1)
%endmacro

CDNA4_KERNEL_DESC 256, 20, 0, 20, 40, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX4    4, 0, 0                    ; s[4:5]=counters, s6=n_rounds, s7=n_wg
    C4_S_LOAD_DWORD      14, 0, 16                  ; s14 = mode
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHR_B32        13, 14, R_IMM(6)          ; s13 = data-check bits
    C4_V_MOV_B32         1, R_IMM(0)                ; address offset 0
    C4_V_MOV_B32         4, R_NEG(1)                ; inc wrap 0xFFFFFFFF (= +1)
    C4_V_MOV_B32         6, R_IMM(1)                ; add 1
    C4_S_MOV_B32         8, R_IMM(0)                ; one-level / group target
    C4_S_MOV_B32         9, R_IMM(0)                ; round
    C4_S_MOV_B32         23, R_IMM(0)               ; top target (two levels)
    C4_S_MOV_B32         17, 7                      ; group size = n_wg (one level)
    C4_S_MOV_B32         18, 4                      ; s[18:19] = arrive counter
    C4_S_MOV_B32         19, 5
    C4_S_MOV_B32         20, 4                      ; s[20:21] = spin counter
    C4_S_MOV_B32         21, 5
    C4_S_ADD_U32_LIT     30, 4, 4096                ; s[30:31] = data
    C4_S_ADDC_U32        31, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     32, 4, 8192                ; s[32:33] = flags
    C4_S_ADDC_U32        33, 5, R_IMM(0)
    C4_S_ADD_U32         34, 2, R_IMM(1)            ; rolling data index, initially wg + 1
    C4_V_LSHLREV_B32     10, R_IMM(2), 0            ; v10 = lane * 4
    TESTMODE 8
    C4_S_CBRANCH_SCC0    .round
    C4_S_LSHR_B32        17, 7, R_IMM(3)            ; group size = n_wg / 8
    C4_S_AND_B32         15, 2, R_IMM(7)
    C4_S_LSHL_B32        15, 15, R_IMM(8)
    C4_S_ADD_U32         18, 4, 15
    C4_S_ADDC_U32        19, 5, R_IMM(0)
    C4_S_ADD_U32_LIT     20, 4, 2048
    C4_S_ADDC_U32        21, 5, R_IMM(0)
.round:
    C4_S_CMP_LT_U32      9, 6
    C4_S_CBRANCH_SCC0    .done
    C4_S_ADD_U32         9, 9, R_IMM(1)
    C4_S_ADD_U32         8, 8, 17
    C4_S_ADD_U32         23, 23, R_IMM(8)
    C4_V_CMP_EQ_U32      R_IMM(0), 0                ; lane 0 arrives
    C4_S_AND_SAVEEXEC_B64 10, S_VCC
    C4_S_LSHL_B32        28, 2, R_IMM(2)            ; data[wg] = round
    C4_V_MOV_B32         7, 28
    C4_V_MOV_B32         9, 9
    TESTHI 1
    C4_S_CBRANCH_SCC0    .nost1
    C4_GLOBAL_STORE_DWORD 7, 9, 30, 0, CPOL_SC1
.nost1:
    TESTHI 2
    C4_S_CBRANCH_SCC0    .nost2
    C4_GLOBAL_STORE_DWORD 7, 9, 30, 0, 0
.nost2:
    TESTMODE 1
    C4_S_CBRANCH_SCC0    .norel
    C4_AGENT_RELEASE
.norel:
    TESTHI 16
    C4_S_CBRANCH_SCC1    .flagbar
    TESTMODE 8
    C4_S_CBRANCH_SCC1    .two
    C4_GLOBAL_ATOMIC_INC 0, 1, 4, 18, 0, 0
    C4_S_BRANCH          .arrived
.two:
    C4_GLOBAL_ATOMIC_ADD 5, 1, 6, 18, 0, CPOL_SC0
    C4_S_WAITCNT_VMCNT   0
    C4_V_READFIRSTLANE_B32 24, R_VSRC(5)
    C4_S_ADD_U32         24, 24, R_IMM(1)
    C4_S_CMP_EQ_U32      24, 8                      ; last of the group?
    C4_S_CBRANCH_SCC0    .arrived
    C4_GLOBAL_ATOMIC_INC 0, 1, 4, 20, 0, 0
.arrived:
    C4_S_MOV_B64         S_EXEC, 10
    C4_S_MOV_B32         25, R_IMM(0)
    C4_S_MOV_B32         27, 8                      ; spin target
    TESTMODE 8
    C4_S_CBRANCH_SCC0    .spin
    C4_S_MOV_B32         27, 23
.spin:
    C4_GLOBAL_LOAD_DWORD 3, 1, 20, 0, CPOL_SC1
    C4_S_WAITCNT_VMCNT   0
    C4_V_READFIRSTLANE_B32 12, R_VSRC(3)
    C4_S_CMP_LT_U32      12, 27
    C4_S_CBRANCH_SCC0    .passed
    C4_S_ADD_U32         25, 25, R_IMM(1)
    C4_S_LSHR_B32        26, 25, R_IMM(20)
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC0    .timeout
    TESTMODE 4
    C4_S_CBRANCH_SCC0    .spin
    C4_S_SLEEP           1
    C4_S_BRANCH          .spin
.passed:
    TESTMODE 2
    C4_S_CBRANCH_SCC0    .check
    C4_AGENT_ACQUIRE
.check:
    TESTHI 3
    C4_S_CBRANCH_SCC0    .round
    C4_S_ADD_U32         34, 34, R_IMM(7)
    C4_S_SUB_U32         28, 34, 7
    C4_S_MIN_U32         34, 34, 28                 ; wrap if idx >= n_wg (unsigned)
    C4_S_LSHL_B32        28, 34, R_IMM(2)
    C4_V_MOV_B32         7, 28
    TESTHI 1
    C4_S_CBRANCH_SCC0    .nold1
    C4_GLOBAL_LOAD_DWORD 8, 7, 30, 0, CPOL_SC1
    C4_S_BRANCH          .ld
.nold1:
    C4_GLOBAL_LOAD_DWORD 8, 7, 30, 0, 0
.ld:
    C4_S_WAITCNT_VMCNT   0
    C4_V_READFIRSTLANE_B32 29, R_VSRC(8)
    C4_S_CMP_LT_U32      29, 9
    C4_S_CBRANCH_SCC0    .round
.error:
    C4_V_CMP_EQ_U32      R_IMM(0), 0                ; lane 0 counts the error
    C4_S_AND_SAVEEXEC_B64 10, S_VCC
    C4_GLOBAL_ATOMIC_INC 0, 1, 4, 4, 3072, 0
    C4_S_MOV_B64         S_EXEC, 10
    C4_S_BRANCH          .round
.timeout:
    C4_S_MOV_B32         9, 6
    C4_S_BRANCH          .error
.done:
    C4_S_ENDPGM

.flagbar:                                           ; exec = lane 0, v7 = wg * 4, v9 = round
    C4_GLOBAL_STORE_DWORD 7, 9, 32, 0, CPOL_SC1
    C4_S_MOV_B64         S_EXEC, 10
    C4_S_MOV_B32         25, R_IMM(0)
.fpoll:
%assign i 0
%rep 8
    C4_GLOBAL_LOAD_DWORD 12 + i, 10, 32, 256 * i, CPOL_SC1
%assign i i + 1
%endrep
    C4_S_WAITCNT_VMCNT   0
%assign i 1
%rep 7
    C4_V_MIN_U32         12, 12 + i + 256, 12
%assign i i + 1
%endrep
    C4_V_CMP_LE_U32      9, 12                      ; round <= min flag
    C4_S_ANDN2_B64       36, S_EXEC, S_VCC
    C4_S_CBRANCH_SCC0    .passed
    C4_S_ADD_U32         25, 25, R_IMM(1)
    C4_S_LSHR_B32        26, 25, R_IMM(20)
    C4_S_CMP_EQ_U32      26, R_IMM(0)
    C4_S_CBRANCH_SCC0    .timeout
    C4_S_BRANCH          .fpoll
