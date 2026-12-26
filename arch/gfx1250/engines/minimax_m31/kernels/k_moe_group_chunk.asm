; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

%ifdef MM_TP_EXPERTS
; One 32-bit mask per wave and expert. Rank each routed pair first
; inside the wave then across waves. One thread per input row, up to
; 32 waves. LDS holds masks, then per-wave pair offsets (16 KiB),
; expert counts (512 B) and packed exclusive tile/pair offsets (512 B).
; The plan uses at most 376 tiles plus one 64-byte header. The reverse
; indices start at 0x6000 and end at 0xa000 for a 1024-row chunk.
bits 64
%include "gfx1250_strict.inc"
%macro BCNT 3 ; v_bcnt_u32_b32 dst, mask, addend
    dd 0xd71e0000 | (%1), 0x02000100 | (%2) | ((%3)<<9)
%endmacro
GFX1250_KERNEL_DESC 256, 32, 17408, 36, 0, 0x80
times (256-64) db 0
    R4_S_LOAD_B256 4, 0, 0
    R4_V_AND_B32_E32 1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
%assign i 0
%rep 4
    R4_V_MOV_B32_E32 16+i, R_IMM(0)
%assign i i+1
%endrep
    R4_DS_STORE_B128 3, 16, 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(6), 0
    R4_S_WAIT_KMCNT 0
    R4_V_READFIRSTLANE_B32 10, 2
    ; A final partial wave still participates in all LDS barriers.
    ; Invalid lanes contribute no pairs and never access row storage.
%assign i 0
%rep 4
    R4_V_MOV_B32_E32 4+i, R_NEG(1)
%assign i i+1
%endrep
    R4_V_CMP_GT_U32_E32 8, 0
    R4_S_MOV_B32 11, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 14, 11
    R4_GLOBAL_LOAD_B128 4, 21, 6, 0
    R4_S_MOV_B32 S_EXEC_LO, 14
    R4_V_MOV_B32_E32 20, R_IMM(1)
    R4_V_LSHLREV_B32_E32 20, R_VSRC(1), 20
    R4_V_ADD_NC_U32_E32 21, R_NEG(1), 20
    R4_V_LSHLREV_B32_E32 22, R_IMM(9), 2
    R4_S_MOV_B32_LIT 13, 128
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    R4_S_WAIT_LOADCNT 0
%assign i 0
%rep 4
    R4_V_CMP_GT_U32_E32 13, 4+i
    R4_V_CNDMASK_B32_E32 12+i, R_IMM(0), 4+i
    R4_V_LSHLREV_B32_E32 12+i, R_IMM(2), 12+i
    R4_V_ADD_NC_U32_E32 23, R_VSRC(12+i), 22
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    dd 0xd8280000, 0x00001417 ; ds_or_b32 v23, v20
    R4_S_MOV_B32 S_EXEC_LO, 14
%assign i i+1
%endrep
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
%assign i 0
%rep 4
    R4_V_ADD_NC_U32_E32 23, R_VSRC(12+i), 22
    R4_DS_LOAD_B32 8+i, 23, 0
%assign i i+1
%endrep
    R4_S_WAIT_DSCNT 0
%assign i 0
%rep 4
    R4_V_AND_B32_E32 8+i, R_VSRC(21), 8+i
    BCNT 8+i, 8+i, R_IMM(0)
%assign i i+1
%endrep
    ; Each lane owns four consecutive experts. Remember counts from
    ; preceding waves before adding this wave's mask population.
    R4_V_LSHLREV_B32_E32 32, R_IMM(4), 1
    R4_S_MOV_B32 12, R_IMM(0)
    R4_S_MOV_B32_LIT 15, 512
.waves:
    R4_DS_LOAD_B128 28, 32, 0
    R4_V_ADD_NC_U32_E32 32, 15, 32
    R4_S_CMP_EQ_U32 12, 10
    R4_S_CBRANCH_SCC0 .other
%assign i 0
%rep 4
    R4_V_MOV_B32_E32 20+i, R_VSRC(16+i)
%assign i i+1
%endrep
.other:
    R4_S_WAIT_DSCNT 0
%assign i 0
%rep 4
    BCNT 16+i, 28+i, R_VSRC(16+i)
%assign i i+1
%endrep
    R4_S_ADD_CO_U32 12, 12, R_IMM(1)
    R4_S_CMP_LT_U32 12, 9
    R4_S_CBRANCH_SCC1 .waves
    R4_S_BARRIER
    R4_DS_STORE_B128 3, 20, 0
    ; Pack tiles in the high half and pairs in the low half. Counts
    ; never exceed 4096, so the prefix scan can add both at once.
%assign i 0
%rep 4
    R4_V_ADD_NC_U32_E32 24+i, R_IMM(15), 16+i
    R4_V_LSHRREV_B32_E32 24+i, R_IMM(4), 24+i
    R4_V_LSHLREV_B32_E32 24+i, R_IMM(16), 24+i
    R4_V_OR_B32_E32 24+i, R_VSRC(16+i), 24+i
%if i
    R4_V_ADD_NC_U32_E32 24+i, R_VSRC(23+i), 24+i
%endif
%assign i i+1
%endrep
    R4_S_CMP_EQ_U32 10, R_IMM(0)
    R4_S_CBRANCH_SCC0 .written
    R4_DS_STORE_B128 3, 16, 0x4000
    R4_V_MOV_B32_E32 28, R_VSRC(27)
%assign step 1
%rep 5
    R4_V_ADD_NC_U32_E32 29, R_NEG(step), 1
    R4_V_LSHLREV_B32_E32 29, R_IMM(2), 29
    R4_DS_BPERMUTE_B32 30, 29, 28
    R4_S_WAIT_DSCNT 0
    R4_V_ADD_NC_U32_E32 30, R_VSRC(30), 28
    R4_V_CMP_LE_U32_E32 R_IMM(step), 1
    R4_V_CNDMASK_B32_E32 28, R_VSRC(28), 30
%assign step step*2
%endrep
    R4_V_SUB_NC_U32_E32 31, R_VSRC(28), 27
%assign i 3
%rep 3
    R4_V_ADD_NC_U32_E32 24+i, R_VSRC(31), 23+i
%assign i i-1
%endrep
    R4_V_MOV_B32_E32 24, R_VSRC(31)
    R4_DS_STORE_B128 3, 24, 0x4200
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), 28
    R4_V_BFE_U32 21, R_VSRC(28), R_IMM(0), R_IMM(16)
    R4_V_MOV_B32_E32 22, R_IMM(0)
    R4_V_CMP_EQ_U32_E32 R_IMM(31), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_GLOBAL_STORE_B32 22, 20, 4, 0
    R4_GLOBAL_STORE_B32 22, 21, 4, 4
    R4_S_MOV_B32 S_EXEC_LO, 14
.written:
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    ; For each slot publish its reverse index. The first pair of a
    ; tile writes the expert, count and pair base.
    R4_V_LSHLREV_B32_E32 31, R_IMM(9), 2
%assign j 0
%rep 4
        R4_DS_LOAD_B32 22, 12+j, 0x4000
        R4_DS_LOAD_B32 20, 12+j, 0x4200
        R4_V_ADD_NC_U32_E32 30, R_VSRC(31), 12+j
        R4_DS_LOAD_B32 21, 30, 0
        R4_S_WAIT_DSCNT 0
        R4_V_ADD_NC_U32_E32 21, R_VSRC(8+j), 21
        R4_V_BFE_U32 23, R_VSRC(20), R_IMM(0), R_IMM(16)
        R4_V_ADD_NC_U32_E32 23, R_VSRC(21), 23
        R4_V_CMP_GT_U32_E32 13, 4+j
        R4_S_MOV_B32 15, S_VCC_LO
        R4_V_CNDMASK_B32_E32 23, R_NEG(1), 23
        R4_S_MOV_B32 14, S_EXEC_LO
        R4_S_MOV_B32 S_EXEC_LO, 11
        R4_GLOBAL_STORE_B32 3, 23, 4, 0x6000+4*j
        R4_S_MOV_B32 S_EXEC_LO, 15
        R4_S_CBRANCH_EXECZ .next_%[j]
        R4_V_LSHRREV_B32_E32 24, R_IMM(16), 20
        R4_V_LSHRREV_B32_E32 25, R_IMM(4), 21
        R4_V_ADD_NC_U32_E32 24, R_VSRC(25), 24
        R4_V_LSHLREV_B32_E32 24, R_IMM(6), 24
        R4_V_AND_B32_E32 25, R_IMM(15), 21
        R4_V_LSHLREV_B32_E32 26, R_IMM(1), 25
        R4_V_ADD_NC_U32_E32 26, R_VSRC(24), 26
        dd 0xee064004, 0, (96 << 8) | 26 ; global_store_b16 v26, v0, s[4:5] offset:96
        R4_V_CMP_EQ_U32_E32 R_IMM(0), 25
        R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
        R4_S_CBRANCH_EXECZ .next_%[j]
        R4_V_SUB_NC_U32_E32 27, R_VSRC(22), 21
        R4_V_CMP_LT_U32_E32 R_IMM(16), 27
        R4_V_MOV_B32_E32 28, R_IMM(16)
        R4_V_CNDMASK_B32_E32 27, R_VSRC(27), 28
        R4_GLOBAL_STORE_B32 24, 4+j, 4, 64
        R4_GLOBAL_STORE_B32 24, 27, 4, 68
        R4_GLOBAL_STORE_B32 24, 23, 4, 84
.next_%[j]:
        R4_S_MOV_B32 S_EXEC_LO, 14
        %assign j j+1
    %endrep
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
%else
; Group four route slots per row into 16-row tiles of local experts.
; One workgroup with ceil(rows/32) waves, <= 1024 threads, 4096 B LDS.
; Args {u64 plan, ids; u32 rows, waves; u64 reserved}.
; plan[0:8] = {u32 tile_count, pair_count}. Each 64-byte tile from +64
; holds {u32 expert, count}, u32 pair_base at +20 and u16 row IDs at +32.
; plan+0x5000 maps [row, slot] to the unpadded output pair index or -1.
; At most 4096 pairs and 32 experts require <= 286 tiles of 16.
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 4096, 32, 0, 0x80
times (256-64) db 0
    R4_S_LOAD_B256 4, 0, 0
    R4_V_AND_B32_E32 1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 0
    R4_S_WAIT_KMCNT 0
    ; The argument load writes s4:s11. Reuse s10 only after it finishes.
    R4_V_READFIRSTLANE_B32 10, 2
    R4_V_CMP_GT_U32_E32 8, 0
    R4_S_MOV_B32 11, S_VCC_LO
    %assign j 0
    %rep 4
        R4_V_MOV_B32_E32 4+j, R_NEG(1)
        R4_V_MOV_B32_E32 8+j, R_IMM(0)
        %assign j j+1
    %endrep
    R4_S_AND_SAVEEXEC_B32 20, 11
    R4_GLOBAL_LOAD_B128 4, 3, 6, 0
    R4_S_MOV_B32 S_EXEC_LO, 20
    R4_S_MOV_B32 12, R_IMM(0)
    R4_V_LSHLREV_B32_E32 13, R_IMM(7), 2
    R4_S_WAIT_LOADCNT 0

    ; One lane per row. Count matches in this wave and remember the
    ; number of earlier matching lanes for each of the four slots.
.expert:
    %assign j 0
    %rep 4
        R4_V_CMP_EQ_U32_E32 12, 4+j
        R4_S_MOV_B32 14+j, S_VCC_LO
        %assign j j+1
    %endrep
    R4_S_OR_B32 18, 14, 15
    R4_S_OR_B32 19, 16, 17
    R4_S_OR_B32 18, 18, 19
    dd 0xd71f000c, 0x02010012    ; v_mbcnt_lo_u32_b32 v12, s18, 0
    dd 0xbe931812                ; s_bcnt1_i32_b32 s19, s18
    %assign j 0
    %rep 4
        R4_S_MOV_B32 S_VCC_LO, 14+j
        R4_V_CNDMASK_B32_E32 8+j, R_VSRC(8+j), 12
        %assign j j+1
    %endrep
    R4_V_MOV_B32_E32 14, 19
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)
    R4_DS_STORE_B32 13, 14, 0
    R4_S_MOV_B32 S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32 13, R_IMM(4), 13
    R4_S_ADD_CO_U32 12, 12, R_IMM(1)
    R4_S_CMP_LT_U32 12, R_IMM(32)
    R4_S_CBRANCH_SCC1 .expert
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER

    ; Each lane now owns one expert. Sum the counts from all waves
    ; and the subset preceding our wave.
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 1
    R4_V_MOV_B32_E32 16, R_IMM(0)
    R4_V_MOV_B32_E32 17, R_IMM(0)
    R4_S_MOV_B32 12, R_IMM(0)
    R4_S_MOV_B32_LIT 13, 128
.waves:
    R4_DS_LOAD_B32 14, 13, 0
    R4_V_ADD_NC_U32_E32 13, 13, 13
    R4_S_WAIT_DSCNT 0
    R4_V_ADD_NC_U32_E32 16, R_VSRC(14), 16
    R4_S_CMP_LT_U32 12, 10
    R4_S_CBRANCH_SCC0 .past
    R4_V_ADD_NC_U32_E32 17, R_VSRC(14), 17
.past:
    R4_S_ADD_CO_U32 12, 12, R_IMM(1)
    R4_S_CMP_LT_U32 12, 9
    R4_S_CBRANCH_SCC1 .waves

    ; Packed prefix scan, tiles in the upper half and pairs in the lower.
    R4_V_ADD_NC_U32_E32 18, R_IMM(15), 16
    R4_V_LSHRREV_B32_E32 18, R_IMM(4), 18
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 18
    R4_V_OR_B32_E32 18, R_VSRC(16), 18
    R4_V_MOV_B32_E32 19, R_VSRC(18)
    %assign step 1
    %rep 5
        R4_V_ADD_NC_U32_E32 20, R_NEG(step), 1
        R4_V_CMP_LE_U32_E32 R_IMM(step), 1
        R4_V_CNDMASK_B32_E32 20, R_IMM(0), 20
        R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20
        R4_DS_BPERMUTE_B32 21, 20, 19
        R4_S_WAIT_DSCNT 0
        R4_V_ADD_NC_U32_E32 21, R_VSRC(19), 21
        R4_V_CMP_LE_U32_E32 R_IMM(step), 1
        R4_V_CNDMASK_B32_E32 19, R_VSRC(19), 21
        %assign step step*2
    %endrep
    R4_V_SUB_NC_U32_E32 18, R_VSRC(19), 18
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), 19
    R4_V_BFE_U32 21, R_VSRC(19), R_IMM(0), R_IMM(16)
    R4_V_MOV_B32_E32 22, R_IMM(0)
    R4_V_CMP_EQ_U32_E32 R_IMM(31), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_GLOBAL_STORE_B32 22, 20, 4, 0
    R4_GLOBAL_STORE_B32 22, 21, 4, 4
    R4_S_MOV_B32 S_EXEC_LO, 14

    ; Return to one lane per row. All lanes participate in the gathers.
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    %assign j 0
    %rep 4
        R4_V_AND_B32_E32 12, R_IMM(31), 4+j
        R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
        R4_DS_BPERMUTE_B32 20, 12, 18
        R4_DS_BPERMUTE_B32 21, 12, 17
        R4_DS_BPERMUTE_B32 22, 12, 16
        R4_S_WAIT_DSCNT 0
        R4_V_ADD_NC_U32_E32 21, R_VSRC(8+j), 21
        R4_V_BFE_U32 23, R_VSRC(20), R_IMM(0), R_IMM(16)
        R4_V_ADD_NC_U32_E32 23, R_VSRC(21), 23
        R4_V_CMP_GT_U32_E32 R_IMM(32), 4+j
        R4_S_MOV_B32 15, S_VCC_LO
        R4_V_CNDMASK_B32_E32 23, R_NEG(1), 23
        R4_S_AND_SAVEEXEC_B32 14, 11
        R4_GLOBAL_STORE_B32 3, 23, 4, 0x5000+4*j
        R4_S_MOV_B32 S_EXEC_LO, 15
        R4_S_CBRANCH_EXECZ .next_%[j]
        R4_V_LSHRREV_B32_E32 24, R_IMM(16), 20
        R4_V_LSHRREV_B32_E32 25, R_IMM(4), 21
        R4_V_ADD_NC_U32_E32 24, R_VSRC(25), 24
        R4_V_LSHLREV_B32_E32 24, R_IMM(6), 24
        R4_V_AND_B32_E32 25, R_IMM(15), 21
        R4_V_LSHLREV_B32_E32 26, R_IMM(1), 25
        R4_V_ADD_NC_U32_E32 26, R_VSRC(24), 26
        dd 0xee064004, 0, (96 << 8) | 26 ; global_store_b16 v26, v0, s[4:5] offset:96
        R4_V_CMP_EQ_U32_E32 R_IMM(0), 25
        R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
        R4_S_CBRANCH_EXECZ .next_%[j]
        R4_V_SUB_NC_U32_E32 27, R_VSRC(22), 21
        R4_V_CMP_LT_U32_E32 R_IMM(16), 27
        R4_V_MOV_B32_E32 28, R_IMM(16)
        R4_V_CNDMASK_B32_E32 27, R_VSRC(27), 28
        R4_GLOBAL_STORE_B32 24, 4+j, 4, 64
        R4_GLOBAL_STORE_B32 24, 27, 4, 68
        R4_GLOBAL_STORE_B32 24, 23, 4, 84
.next_%[j]:
        R4_S_MOV_B32 S_EXEC_LO, 14
        %assign j j+1
    %endrep
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM

%endif
