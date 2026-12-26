; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Producer ABI: s2 tile, s3 split, s4:5 output, s10 M, s11 N, s18 nbase,
; v0 lane ID, v2 column mod 16. Lanes 0..15 own rows 0..7 in v80..87.
    R4_S_LSHL_B32 20,11,R_IMM(2)
    R4_V_ADD_NC_U32_E32 7,18,2
    R4_V_LSHLREV_B32_E32 7,R_IMM(2),7
    R4_V_LSHLREV_B32_E32 6,R_IMM(2),2
    R4_V_CMP_GT_U32_E32 R_IMM(16),0
    R4_S_AND_SAVEEXEC_B32 25,S_VCC_LO
%if REDUCE
    R4_S_MOV_B32_LIT 21,SCRATCH
    R4_S_LSHL_B32 22,3,R_IMM(9)
    R4_S_ADD_CO_U32 22,21,22
    R4_V_ADD_NC_U32_E32 8,22,6
    %assign j 0
    %rep 8
        R4_DS_STORE_B32 8,(ACC+j),(64*j)
        %assign j j+1
    %endrep
    R4_S_MOV_B32 S_EXEC_LO,25
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    R4_S_CMP_GE_U32 3,10
    R4_S_CBRANCH_SCC1 .exit
    R4_V_CMP_GT_U32_E32 R_IMM(16),0
    R4_S_AND_SAVEEXEC_B32 25,S_VCC_LO
    R4_S_LSHL_B32 22,3,R_IMM(6)
    R4_S_ADD_CO_U32 22,21,22
    R4_V_ADD_NC_U32_E32 8,22,6
    %assign j 0
    %rep SPLITS
        R4_DS_LOAD_B32 (16+j),8,(512*j)
        %assign j j+1
    %endrep
    R4_S_MUL_I32 23,3,20
    R4_V_ADD_NC_U32_E32 7,23,7
    R4_S_WAIT_DSCNT 0
    %assign j 1
    %rep SPLITS-1
        R4_V_ADD_F32_E32 16,R_VSRC(16),(16+j)
        %assign j j+1
    %endrep
    ; Each active wave now owns a complete output row across 16 lanes.
    R4_GLOBAL_STORE_B32 7,16,4,0
%else
    R4_S_MUL_I32 21,3,10
    R4_S_MUL_I32 22,21,20
    R4_V_ADD_NC_U32_E32 7,22,7
    %assign j 0
    %rep 8
        R4_S_CMP_GE_U32 10,R_IMM(j+1)
        R4_S_CBRANCH_SCC0 .exit
        R4_GLOBAL_STORE_B32 7,(ACC+j),4,0
        R4_V_ADD_NC_U32_E32 7,20,7
        %assign j j+1
    %endrep
%endif
.exit:
    R4_S_ENDPGM
