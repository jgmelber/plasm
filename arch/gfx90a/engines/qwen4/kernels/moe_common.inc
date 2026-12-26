; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/moe_common.inc - shared helpers for the gfx90a MoE kernels
; (k_moe_*.asm). No new encoders: only range-checked GLOBAL wrappers around
; the shared C4_ encoders. GFX9 GLOBAL immediate offsets are 13-bit signed
; (-4096..4095); NASM masks the field, so an offset out of range would
; assemble to a wrong address with no error. These wrappers stop the build.
; ============================================================================
%include "cdna2_gfx90a.inc"

%macro MOE_GU_REDUCE_4 1
    C4_PERMLANE16_SWAP_X %1, (%1+1), (%1+4), (%1+5), 54
    C4_PERMLANE16_SWAP_X (%1+2), (%1+3), (%1+4), (%1+5), 54
    C4_V_ADD_F32         %1, R_VSRC(%1), (%1+1)
    C4_V_ADD_F32         (%1+2), R_VSRC(%1+2), (%1+3)
    C4_ROW16_SUM_F32     %1, (%1+4)
    C4_ROW16_SUM_F32     (%1+2), (%1+4)
    C4_PERMLANE32_SWAP_X %1, (%1+2), (%1+4), (%1+5), 54
    MOE_SILU_MUL         %1, (%1+2), (%1+4)
%endmacro

%macro MOE_OFFCHK 1
%if ((%1) > 4095) || ((%1) < -4096)
%error "MoE GLOBAL offset out of the 13-bit signed range"
%endif
%endmacro

; Loads: vdst, vaddr, saddr, offset (cpol 0)
%macro GLD_DW 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORD %1, %2, %3, %4, 0
%endmacro
%macro GLD_X2 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORDX2 %1, %2, %3, %4, 0
%endmacro
%macro GLD_X4 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_DWORDX4 %1, %2, %3, %4, 0
%endmacro
%macro GLD_UB 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_UBYTE %1, %2, %3, %4, 0
%endmacro
%macro GLD_SB 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_SBYTE %1, %2, %3, %4, 0
%endmacro
%macro GLD_US 4
    MOE_OFFCHK %4
    C4_GLOBAL_LOAD_USHORT %1, %2, %3, %4, 0
%endmacro
; Store: vaddr, vdata, saddr, offset (cpol 0)
%macro GST_DW 4
    MOE_OFFCHK %4
    C4_GLOBAL_STORE_DWORD %1, %2, %3, %4, 0
%endmacro

; SiLU(g) * u on one lane set: v%1 = g (in/out: result), v%2 = u, v%3 = tmp.
; Same op sequence as the gfx1201 kernels: g * rcp(1 + exp2(-g * log2 e)) * u.
%macro MOE_SILU_MUL 3
    C4_V_MUL_F32_LIT     %3, 0xBFB8AA3B, %1
    C4_V_EXP_F32         %3, R_VSRC(%3)
    C4_HAZ_TRANS
    C4_V_ADD_F32         %3, R_F1, %3
    C4_V_RCP_F32         %3, R_VSRC(%3)
    C4_HAZ_TRANS
    C4_V_MUL_F32         %1, R_VSRC(%1), %3
    C4_V_MUL_F32         %1, R_VSRC(%1), %2
%endmacro

; Allow three wait states between v_dot4_i32_i8 and a non-DOT VALU read.
; A chain of the same DOT reading the result as src2 needs no wait.
%macro MOE_HAZ_DOT 0
    C4_S_NOP 2
%endmacro

; -DB8 (k_moe_*_b8.bin, B = 8 verify): one dispatch of 2 x 512 WGs; WGs >= 512
; are half 1: tgid -= 512, the activation pointers %1.. + ACT_H1_OFF
%macro MOE_B8 1-*
%ifdef B8
    C4_S_MOV_B32_LIT     3, 512
    C4_S_CMP_LT_U32      2, 3
    C4_S_CBRANCH_SCC1    %%h0
    C4_S_SUB_U32         2, 2, 3
%rep %0
    C4_S_ADD_U32_LIT     %1, %1, 0x2A000000
    C4_S_ADDC_U32        (%1 + 1), (%1 + 1), R_IMM(0)
%rotate 1
%endrep
%%h0:
%endif
%endmacro
