; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Draft FP8 projection only, split_k=1, scale_A=NULL, N <= 65536.
; Store one pair per 32 columns into logits[M, ceil(N/32), 2].
; v1 = lane % 16, v2 = half, v10 = first row of that half in tile.
%include "kernels/df_top1.inc"

    R4_S_MOV_B32_LIT     31, 0xF149F2CA            ; stock -1e30 sentinel
    R4_S_ADD_CO_U32      36, 11, R_IMM(31)
    R4_S_LSHR_B32        36, 36, R_IMM(5)          ; row stride in pairs
    R4_S_LSHR_B32        39, 18, R_IMM(5)          ; pair within row
    R4_S_LSHR_B32        40, 11, R_IMM(7)
    R4_S_LSHL_B32        40, 40, R_IMM(7)          ; full 128-column chunks
    R4_S_MOV_B32         41, R_IMM(2)
    R4_S_CMP_LT_U32      18, 40
    R4_S_CBRANCH_SCC1    .packed
    R4_S_MOV_B32         41, R_IMM(0)              ; scalar tail
.packed:
    ; The dense B128 scan assigns 4 adjacent columns to one lane.
    ; Its XOR tree breaks ties by reversed scan lane, then column.
    %assign half 0
    %rep 2
        R4_V_ADD_NC_U32_E32  (12+half), 18, 1
        %if half
            R4_V_ADD_NC_U32_E32  13, R_IMM(16), 13
        %endif
        R4_V_LSHRREV_B32_E32  14, 41, (12+half)
        %assign bitno 0
        %rep 5
            R4_V_BFE_U32          15, R_VSRC(14), R_IMM(bitno), R_IMM(1)
            R4_V_LSHLREV_B32_E32  15, R_IMM(20-bitno), 15
            R4_V_OR_B32_E32       (12+half), R_VSRC(15), (12+half)
            %assign bitno bitno+1
        %endrep
        %assign half half+1
    %endrep

    ; Missing columns must never outrank a valid negative logit.
    R4_V_ADD_NC_U32_E32   14, 18, 1
    R4_V_CMP_GT_U32_E32   11, 14
    R4_S_MOV_B32          42, S_VCC_LO
    R4_V_ADD_NC_U32_E32   14, R_IMM(16), 14
    R4_V_CMP_GT_U32_E32   11, 14
    R4_S_MOV_B32          43, S_VCC_LO
    R4_V_LSHLREV_B32_E32  3, R_IMM(4), 2
    R4_V_ADD_NC_U32_E32   3, R_VSRC(1), 3          ; lane in wave
    R4_V_MUL_LO_U32       4, R_VSRC(10), 36
    R4_V_ADD_NC_U32_E32   4, 39, 4
    R4_V_LSHLREV_B32_E32  4, R_IMM(3), 4
    R4_S_LSHL_B32         36, 36, R_IMM(3)         ; row stride in bytes
    R4_S_LSHL_B32         44, 36, R_IMM(3)         ; skip other half's rows

    %assign tile 0
    %rep 4
        %assign acc (64+tile*16)
        ; Reduce eight rows together to overlap independent shuffles.
        %assign i 0
        %rep 8
            R4_V_MUL_F32_E32      (32+i), R_VSRC(acc+i), 16
            R4_V_MUL_F32_E32      (48+i), R_VSRC(acc+8+i), 17
            R4_V_MAX_NUM_F32_E32  (32+i), 31, (32+i)
            R4_V_MAX_NUM_F32_E32  (48+i), 31, (48+i)
            R4_S_MOV_B32          S_VCC_LO, 42
            R4_V_CNDMASK_B32_E32  (32+i), 31, (32+i)
            R4_S_MOV_B32          S_VCC_LO, 43
            R4_V_CNDMASK_B32_E32  (48+i), 31, (48+i)
            ; First half has priority within a lane for both scans.
            R4_V_CMP_GT_F32_E32   R_VSRC(48+i), (32+i)
            R4_V_CNDMASK_B32_E32  (32+i), R_VSRC(32+i), (48+i)
            R4_V_CNDMASK_B32_E32  (40+i), R_VSRC(12), 13
            %assign i i+1
        %endrep
        %assign delta 8
        %rep 4
            R4_V_XOR_B32_E32      5, R_IMM(delta), 3
            R4_V_LSHLREV_B32_E32  5, R_IMM(2), 5
            %assign i 0
            %rep 8
                R4_DS_BPERMUTE_B32 (48+i), 5, (32+i)
                R4_DS_BPERMUTE_B32 (56+i), 5, (40+i)
                %assign i i+1
            %endrep
            R4_S_WAIT_DSCNT 0
            %assign i 0
            %rep 8
                TOP1_MERGE (32+i), (40+i), (48+i), (56+i)
                %assign i i+1
            %endrep
            %assign delta delta >> 1
        %endrep
        R4_V_CMP_EQ_U32_E32    R_IMM(0), 1
        R4_S_AND_SAVEEXEC_B32  37, S_VCC_LO
        %assign i 0
        %rep 8
            R4_V_CMP_GT_U32_E32    10, 10
            R4_S_AND_SAVEEXEC_B32  38, S_VCC_LO
            R4_GLOBAL_STORE_B32    4, (32+i), 4, 0
            R4_GLOBAL_STORE_B32    4, (40+i), 4, 4
            R4_S_MOV_B32           S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32    10, R_IMM(1), 10
            R4_V_ADD_NC_U32_E32    4, 36, 4
            %assign i i+1
        %endrep
        R4_V_ADD_NC_U32_E32    10, R_IMM(8), 10
        R4_V_ADD_NC_U32_E32    4, 44, 4
        R4_S_MOV_B32           S_EXEC_LO, 37
        %assign tile tile+1
    %endrep
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
