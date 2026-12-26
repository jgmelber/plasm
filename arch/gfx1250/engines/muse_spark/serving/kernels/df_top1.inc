; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Merge two non-NaN (raw logit, tie key) pairs. Equal signed zeros
; compare equal, but copy the exact bits from the winning column.
; Scratch s38. %1, %2 are the running score and key.
%macro TOP1_MERGE 4
    R4_V_CMP_GT_U32_E32   R_VSRC(%2), %4
    R4_S_MOV_B32          38, S_VCC_LO
    R4_V_CMP_GT_F32_E32   R_VSRC(%1), %3
    R4_S_AND_NOT1_B32     38, 38, S_VCC_LO
    R4_V_CMP_GT_F32_E32   R_VSRC(%3), %1
    R4_S_OR_B32           S_VCC_LO, 38, S_VCC_LO
    R4_V_CNDMASK_B32_E32  %1, R_VSRC(%1), %3
    R4_V_CNDMASK_B32_E32  %2, R_VSRC(%2), %4
%endmacro
