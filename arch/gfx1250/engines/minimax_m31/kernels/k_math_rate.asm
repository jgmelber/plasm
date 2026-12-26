; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Register-resident per-rank compute calibration. Each wave issues 64 ops
; per iteration on four independent accumulators. All inputs are +1.
bits 64
%include "gfx1250_strict.inc"
GFX1250_KERNEL_DESC 256, 16, 0, 64, 0, 0x80
times (256-64) db 0
%if WIDTH == 4
    %define ONE 0x22222222
%elif WIDTH == 8
    %define ONE 0x38383838
%elif WIDTH == 16
    %define ONE 0x3f803f80
%elif WIDTH == 32
    %define ONE 0x3f800000
%else
    %error "Unsupported calibration width"
%endif
    R4_S_LOAD_B128 4, 0, 0
    R4_S_MOV_B32 2, S_TTMP9
    %assign i 0
    %rep 16
        R4_V_MOV_B32_LIT 8+i, ONE
        %assign i i+1
    %endrep
    R4_V_MOV_B32_LIT 24, 0x7f7f7f7f
    R4_V_MOV_B32_LIT 25, 0x7f7f7f7f
    %assign i 0
    %rep 32
        R4_V_MOV_B32_E32 32+i, R_IMM(0)
        %assign i i+1
    %endrep
    R4_S_WAIT_KMCNT 0
.loop:
    %assign i 0
    %rep 64
        %assign d 32+8*(i & 3)
%if WIDTH == 4
        G1250_V_WMMA_SCALE_F32_16X16X128_FP4 d, 8, 16, d, 24, 25
%elif WIDTH == 8
        G1250_V_WMMA_F32_16X16X64_FP8 d, 8, 16, d
%elif WIDTH == 16
        G1250_V_WMMA_F32_16X16X32_BF16 d, 8, 16, d
%else
        R4_V_FMAC_F32_E32 d, R_VSRC(8), 16
%endif
        %assign i i+1
    %endrep
    R4_S_SUB_CO_U32 6, 6, R_IMM(1)
    R4_S_CMP_EQ_U32 6, R_IMM(0)
    R4_S_CBRANCH_SCC0 .loop
    R4_S_NOP 7
    R4_V_CMP_EQ_U32_E32 R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 8, S_VCC_LO
    R4_S_LSHL_B32 2, 2, R_IMM(2)
    R4_V_MOV_B32_E32 1, 2
    R4_V_ADD_F32_E32 32, R_VSRC(32), 40
    R4_V_ADD_F32_E32 48, R_VSRC(48), 56
    R4_V_ADD_F32_E32 32, R_VSRC(32), 48
    R4_GLOBAL_STORE_B32 1, 32, 4, 0
    R4_S_ENDPGM
