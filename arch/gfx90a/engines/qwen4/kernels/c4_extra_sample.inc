; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; c4_extra_sample.inc - extra gfx90a encoders for k_sample (GPU sampling).
; Test lines: c4_extra_sample_tests.asm, checked with
;   python3 toolchain/verify/cdna4_verify.py --mcpu gfx90a --inc arch/gfx90a/engines/qwen4/kernels/c4_extra_sample.inc \
;           --tests arch/gfx90a/engines/qwen4/kernels/c4_extra_sample_tests.asm
; ============================================================================
%ifndef C4_EXTRA_SAMPLE_INC
%define C4_EXTRA_SAMPLE_INC
%ifnmacro C4_SOP2 4
%include "cdna2_gfx90a.inc"
%endif
%macro C4_S_BCNT1_I32_B64 2             ; sdst, ssrc0 pair (SCC = sdst != 0)
    C4_SOP1 0x0D, %1, %2
%endmacro
%macro C4_S_FF1_I32_B64 2               ; sdst = lowest set bit of the pair (-1 if none)
    C4_SOP1 0x11, %1, %2
%endmacro
%ifnmacro C4_S_SET_GPR_IDX_ON 2
%define C4_GPR_IDX_SRC0  1
%macro C4_S_SET_GPR_IDX_ON 2            ; sidx (SGPR), mode (as c4_extra_moe.inc)
    dd (0xBF110000 | (((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro
%macro C4_S_SET_GPR_IDX_OFF 0
    C4_SOPP 0x1C, 0
%endmacro
%endif
%endif
