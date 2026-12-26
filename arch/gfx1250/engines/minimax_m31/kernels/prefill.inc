; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; SPX prefill interleaves adjacent prompt rows in the workgroup ID.
; For dense projections, consecutive groups read identical weights.
%include "kernels/activation.inc"
; s3 holds the prompt row. s48 is scratch until all row offsets are set.
%macro MM_ROW 0
%ifdef MM_PREFILL
    R4_S_MOV_B32    2, S_TTMP9
%if MM_ROW_BITS > 6
    R4_S_MOV_B32_LIT 48, MM_ROWS-1
    R4_S_AND_B32    3, 2, 48
%else
    R4_S_AND_B32    3, 2, R_IMM(MM_ROWS-1)
%endif
    R4_S_LSHR_B32   2, 2, R_IMM(MM_ROW_BITS)
%endif
%endmacro

; Add the same row offset to each supplied SGPR pointer pair.
%macro MM_ADVANCE 2-*
%ifdef MM_PREFILL
    R4_S_MOV_B32_LIT 48, %1
    R4_S_MUL_I32 48, 3, 48
    %rep %0-1
        %rotate 1
        R4_S_ADD_CO_U32 %1, %1, 48
        R4_S_ADD_CO_CI_U32 %1+1, %1+1, R_IMM(0)
    %endrep
%endif
%endmacro

%macro MM_ROW_ID 0
%ifdef MM_PREFILL
    MM_ROW
%else
    R4_S_MOV_B32 2, S_TTMP9
%endif
%endmacro
