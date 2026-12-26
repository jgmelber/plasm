; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; DSpark residual add + RMSNorm, one workgroup a row:
;   h = res_x[t] + x_ar[t],   y[row] = bf16(h * w * rsqrt(mean(h^2) + eps))
; k_dsp_final_norm:  the first K of the 8 slot rows of every request, packed: t = 8 (row / K) + row % K
; k_dsp_trunk_norm (TRUNK defined): every row, t = row, and h is written back to res_x
; Both give the bits of k_df_dyn_conv_res_rmsnorm with the identity convolution: same arithmetic, same
; order of the sums, and its term 0 * x_ar[t - 1], which decides the sign of a zero h.
;
; Kernarg (48 B):
;   +0x00 u64 y        bf16[rows, 8192]
;   +0x08 u64 x_ar     f32[.., 8192]
;   +0x10 u64 res_x    f32[.., 8192]
;   +0x18 u64 w        bf16[8192]
;   +0x20 u32 K        1..8                 (final norm only)
;   +0x24 u32 rcp_k    ceil(65536 / K)      (final norm only)
;   +0x28 u32 eps      f32
; Launch: block 256, grid = rows, 32 B of LDS, 144 VGPRs
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA         G1250_S_WAIT_ALU 0x019f     ; va_vdst(0) va_sdst(0)

%define V_OFF16         1                           ; tid * 16
%define V_SUM           2
%define V_OFF8          3                           ; tid * 8
%define V_T             4                           ; [8]
%define V_W             16                          ; [8 chunks][2]
%define V_H             32                          ; [8 chunks][4]
%define V_RES           64                          ; [8 chunks][4]
%define V_Y             96                          ; [8 chunks][2]
%define V_XP            112                         ; [8 chunks][4]: row t - 1 of x_ar

; bf16 pair (round to nearest even): %1 = low half from %2, high half from %3
%macro PACK_BF16 3
    R4_V_LSHRREV_B32_E32 V_T + 4, R_IMM(16), %2
    R4_V_AND_B32_E32     V_T + 4, R_IMM(1), V_T + 4
    R4_V_ADD_NC_U32_E32  %1, 19, %2
    R4_V_ADD_NC_U32_E32  %1, R_VSRC(V_T + 4), %1
    R4_V_LSHRREV_B32_E32 %1, R_IMM(16), %1
    R4_V_LSHRREV_B32_E32 V_T + 5, R_IMM(16), %3
    R4_V_AND_B32_E32     V_T + 5, R_IMM(1), V_T + 5
    R4_V_ADD_NC_U32_E32  V_T + 6, 19, %3
    R4_V_ADD_NC_U32_E32  V_T + 6, R_VSRC(V_T + 5), V_T + 6
    R4_V_AND_B32_E32     V_T + 6, 18, V_T + 6
    R4_V_OR_B32_E32      %1, R_VSRC(%1), V_T + 6
%endmacro

GFX1250_KERNEL_DESC 256, 48, 32, 144, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s4:5 y, s6:7 x_ar, s8:9 res_x, s10:11 w
    R4_S_LOAD_B128       12, 0, 32                  ; s12 K, s13 rcp_k, s14 eps
    R4_S_MOV_B32_LIT     3, 0x3FF
    R4_V_AND_B32_E32     0, 3, 0
    R4_V_LSHLREV_B32_E32 V_OFF16, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 V_OFF8, R_IMM(3), 0
    R4_V_MOV_B32_E32     V_SUM, R_IMM(0)
    R4_S_MOV_B32_LIT     18, 0xFFFF0000
    R4_S_MOV_B32_LIT     19, 0x00007FFF
    R4_S_WAIT_KMCNT      0

%ifdef TRUNK
    R4_S_MOV_B32         2, S_TTMP9                 ; t
%else
    R4_S_MUL_I32         2, S_TTMP9, 13
    R4_S_LSHR_B32        2, 2, R_IMM(16)            ; q = row / K
    R4_S_MUL_I32         3, 2, 12
    R4_S_SUB_CO_U32      3, S_TTMP9, 3              ; s = row - q * K
    R4_S_LSHL_B32        2, 2, R_IMM(3)
    R4_S_ADD_CO_U32      2, 2, 3                    ; t = 8 q + s
%endif
    R4_S_SUB_CO_U32      3, 2, R_IMM(1)
    R4_S_LSHL_B32        3, 3, R_IMM(15)
    R4_S_ADD_CO_U32      16, 6, 3                   ; x_ar[t - 1], not used for t = 0
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_LSHL_B32        3, 2, R_IMM(15)            ; t * 32768
    R4_S_ADD_CO_U32      6, 6, 3
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 3
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        3, S_TTMP9, R_IMM(14)      ; row * 16384
    R4_S_ADD_CO_U32      4, 4, 3
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    WAIT_VA
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC1    .first_row
    %assign _k 0
    %rep 8
    G1250_GLOBAL_LOAD_B128 V_XP + 4 * _k, V_OFF16, 16, 4096 * _k, M_SCOPE_DEV
    %assign _k _k + 1
    %endrep
    R4_S_BRANCH          .loads
.first_row:                                         ; no term: 0 * -1 = -0 leaves every x_ar as it is
    R4_S_MOV_B32_LIT     3, 0xBF800000
    %assign _k 0
    %rep 32
    R4_V_MOV_B32_E32     V_XP + _k, 3
    %assign _k _k + 1
    %endrep
.loads:
    %assign _k 0
    %rep 8
    G1250_GLOBAL_LOAD_B128 V_H + 4 * _k, V_OFF16, 6, 4096 * _k, M_SCOPE_DEV
    G1250_GLOBAL_LOAD_B128 V_RES + 4 * _k, V_OFF16, 8, 4096 * _k
    %assign _k _k + 1
    %endrep
    %assign _k 0
    %rep 8
    G1250_GLOBAL_LOAD_B64 V_W + 2 * _k, V_OFF8, 10, 2048 * _k
    %assign _k _k + 1
    %endrep

    ; the loads return in order: chunk k is complete when the later ones are the only ones left
    %assign _k 0
    %rep 8
    R4_S_WAIT_LOADCNT    22 - 2 * _k
    %assign _e 0
    %rep 4
    R4_V_FMAC_F32_E32    V_H + 4 * _k + _e, R_IMM(0), V_XP + 4 * _k + _e
    %assign _e _e + 1
    %endrep
    %assign _e 0
    %rep 4
    R4_V_ADD_F32_E32     V_H + 4 * _k + _e, R_VSRC(V_H + 4 * _k + _e), V_RES + 4 * _k + _e
    %assign _e _e + 1
    %endrep
    %assign _e 0
    %rep 4
    R4_V_FMAC_F32_E32    V_SUM, R_VSRC(V_H + 4 * _k + _e), V_H + 4 * _k + _e
    %assign _e _e + 1
    %endrep
    %assign _k _k + 1
    %endrep

%ifdef TRUNK
    WAIT_VA
    %assign _k 0
    %rep 8
    G1250_GLOBAL_STORE_B128 V_OFF16, V_H + 4 * _k, 8, 4096 * _k
    %assign _k _k + 1
    %endrep
%endif

    ; sum over the wave, then over the 8 waves
    R4_WAVE32_SUM_F32    V_SUM, V_T
    R4_V_AND_B32_E32     V_T, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 V_T + 1, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 V_T + 1, R_IMM(2), V_T + 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), V_T
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    WAIT_VA
    R4_DS_STORE_B32      V_T + 1, V_SUM, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_BARRIER
    R4_V_MOV_B32_E32     8, R_IMM(0)
    WAIT_VA
    %assign _i 0
    %rep 8
    R4_DS_LOAD_B32       V_RES + _i, 8, 4 * _i
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     V_RES + 0, R_VSRC(V_RES + 0), V_RES + 1
    R4_V_ADD_F32_E32     V_RES + 2, R_VSRC(V_RES + 2), V_RES + 3
    R4_V_ADD_F32_E32     V_RES + 4, R_VSRC(V_RES + 4), V_RES + 5
    R4_V_ADD_F32_E32     V_RES + 6, R_VSRC(V_RES + 6), V_RES + 7
    R4_V_ADD_F32_E32     V_RES + 0, R_VSRC(V_RES + 0), V_RES + 2
    R4_V_ADD_F32_E32     V_RES + 4, R_VSRC(V_RES + 4), V_RES + 6
    R4_V_ADD_F32_E32     V_SUM, R_VSRC(V_RES + 0), V_RES + 4
    R4_V_MOV_B32_LIT     V_T, 0x39000000            ; 1 / 8192
    R4_V_FMA_F32         V_SUM, R_VSRC(V_SUM), R_VSRC(V_T), 14
    R4_V_RSQ_F32_E32     V_SUM, R_VSRC(V_SUM)
    R4_S_WAIT_LOADCNT    0
%ifdef TRUNK
    G1250_S_WAIT_ALU     0xff83                     ; vm_vsrc(0): the stores above read V_H
%endif

    %assign _k 0
    %rep 8
    %assign _h V_H + 4 * _k
    R4_V_LSHLREV_B32_E32 V_T + 0, R_IMM(16), V_W + 2 * _k
    R4_V_AND_B32_E32     V_T + 1, 18, V_W + 2 * _k
    R4_V_LSHLREV_B32_E32 V_T + 2, R_IMM(16), V_W + 2 * _k + 1
    R4_V_AND_B32_E32     V_T + 3, 18, V_W + 2 * _k + 1
    %assign _e 0
    %rep 4
    R4_V_MUL_F32_E32     _h + _e, R_VSRC(_h + _e), V_T + _e
    R4_V_MUL_F32_E32     _h + _e, R_VSRC(_h + _e), V_SUM
    %assign _e _e + 1
    %endrep
    PACK_BF16            V_Y + 2 * _k, _h, _h + 1
    PACK_BF16            V_Y + 2 * _k + 1, _h + 2, _h + 3
    %assign _k _k + 1
    %endrep
    WAIT_VA
    %assign _k 0
    %rep 8
    G1250_GLOBAL_STORE_B64 V_OFF8, V_Y + 2 * _k, 4, 2048 * _k, M_SCOPE_DEV
    %assign _k _k + 1
    %endrep
    R4_S_ENDPGM

    ; instruction prefetch reads past s_endpgm
    times 4096 dd 0xBF800000
