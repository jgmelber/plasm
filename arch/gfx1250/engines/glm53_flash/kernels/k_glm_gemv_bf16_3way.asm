; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_gemv_bf16_3way.asm - gfx1250-strict
;   Fused 2-Way / 3-Way High-BW 4-Row/Wave B128 BF16 GEMV
;
; Fuses 2 or 3 independent BF16 GEMVs of equal N (multiple of 4) and K:
;   y0 = W0 @ x0, y1 = W1 @ x1, [y2 = W2 @ x2]
; Used for:
;   - KDA q_proj + k_proj + v_proj (3-way, N=4096, K=4096, x0=x1=x2=x_norm)
;   - KDA f_b + g_b                (2-way, N=4096, K=128,  x0=kda_fa, x1=kda_ga)
; Eliminates 102 dispatches & barriers per token!
;
; Kernarg (80B):
;   +0x00: u64 y0       +0x08: u64 x0       +0x10: u64 W0
;   +0x18: u64 y1       +0x20: u64 x1       +0x28: u64 W1
;   +0x30: u64 y2       +0x38: u64 x2       +0x40: u64 W2
;   +0x48: u32 N        (per matrix, multiple of 4)
;   +0x4C: u32 K        (128 or multiple of 256)
; Launch: block_x = 32, grid_x = n_ways * (N / 4) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 80, 0, 36, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. n_ways*(N/4)-1)
    R4_S_LOAD_B64        10, 0, 72                  ; s10=N, s11=K
    R4_S_WAIT_KMCNT      0

    ; grp_per_way = N >> 2
    R4_S_LSHR_B32        12, 10, R_IMM(2)
    ; Determine way (0, 1, or 2) and local_grp = tgid % grp_per_way
    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .way0
    R4_S_SUB_CO_U32         2, 2, 12
    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .way1
    R4_S_SUB_CO_U32         2, 2, 12
    ; way 2: offset 48 (0x30)
    R4_S_LOAD_B128       4, 0, 48                   ; s[4:5]=y2, s[6:7]=x2
    R4_S_LOAD_B64        8, 0, 64                   ; s[8:9]=W2
    R4_S_BRANCH          .loaded
.way0:
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=y0, s[6:7]=x0
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=W0
    R4_S_BRANCH          .loaded
.way1:
    R4_S_LOAD_B128       4, 0, 24                   ; s[4:5]=y1, s[6:7]=x1
    R4_S_LOAD_B64        8, 0, 40                   ; s[8:9]=W1
.loaded:
    R4_S_WAIT_KMCNT      0

    ; s2 = n0 = local_grp * 4
    R4_S_LSHL_B32        2, 2, R_IMM(2)
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    R4_S_LSHL_B32        12, 11, R_IMM(1)           ; row_bytes = K * 2
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      14, 8, 12
    R4_S_ADD_CO_CI_U32   15, 9, R_IMM(0)
    R4_S_ADD_CO_U32      16, 14, 12
    R4_S_ADD_CO_CI_U32   17, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 16, 12
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)

    R4_S_MOV_B32_LIT     23, 0xFFFF0000
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32_LIT     20, 128
    R4_S_CMP_EQ_U32      11, 20
    R4_S_CBRANCH_SCC1    .k128

    ; Main K >= 256 loop
    R4_S_LSHR_B32        20, 11, R_IMM(8)
    R4_S_MOV_B32         21, R_IMM(0)
    R4_S_MOV_B32_LIT     22, 512
    R4_S_MOV_B32_LIT     24, 1024
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0

.k256_lp:
    R4_GLOBAL_LOAD_B128  8,  2, 6,  0
    R4_GLOBAL_LOAD_B128  12, 2, 6,  16
    R4_GLOBAL_LOAD_B128  16, 1, 8,  0
    R4_GLOBAL_LOAD_B128  20, 1, 14, 0
    R4_GLOBAL_LOAD_B128  24, 1, 16, 0
    R4_GLOBAL_LOAD_B128  28, 1, 18, 0

    %macro ACC_8BF16_3W 2
        %assign _j 0
        %rep 4
        R4_V_LSHLREV_B32_E32 32, R_IMM(16), (%2 + _j)
        R4_V_AND_B32_E32     33, 23, (%2 + _j)
        R4_V_FMAC_F32_E32    %1, R_VSRC(32), (8 + _j * 2)
        R4_V_FMAC_F32_E32    %1, R_VSRC(33), (9 + _j * 2)
        %assign _j _j + 1
        %endrep
    %endmacro

    R4_S_WAIT_LOADCNT    0
    ACC_8BF16_3W         4, 16
    ACC_8BF16_3W         5, 20
    ACC_8BF16_3W         6, 24
    ACC_8BF16_3W         7, 28

    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  22
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 22
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 22
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 22
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, 20
    R4_S_CBRANCH_SCC1    .k256_lp
    R4_S_BRANCH          .reduce

.k128:
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0
    R4_GLOBAL_LOAD_B128  8,  2, 6,  0
    R4_GLOBAL_LOAD_B64   16, 1, 8,  0
    R4_GLOBAL_LOAD_B64   18, 1, 14, 0
    R4_GLOBAL_LOAD_B64   20, 1, 16, 0
    R4_GLOBAL_LOAD_B64   22, 1, 18, 0

    %macro ACC_4BF16_3W 2
        R4_V_LSHLREV_B32_E32 32, R_IMM(16), (%2)
        R4_V_AND_B32_E32     33, 23, (%2)
        R4_V_FMAC_F32_E32    %1, R_VSRC(32), 8
        R4_V_FMAC_F32_E32    %1, R_VSRC(33), 9
        R4_V_LSHLREV_B32_E32 32, R_IMM(16), (%2 + 1)
        R4_V_AND_B32_E32     33, 23, (%2 + 1)
        R4_V_FMAC_F32_E32    %1, R_VSRC(32), 10
        R4_V_FMAC_F32_E32    %1, R_VSRC(33), 11
    %endmacro

    R4_S_WAIT_LOADCNT    0
    ACC_4BF16_3W         4, 16
    ACC_4BF16_3W         5, 18
    ACC_4BF16_3W         6, 20
    ACC_4BF16_3W         7, 22

.reduce:
    R4_WAVE32_SUM_F32    4, 32
    R4_WAVE32_SUM_F32    5, 32
    R4_WAVE32_SUM_F32    6, 32
    R4_WAVE32_SUM_F32    7, 32

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        13, 2, R_IMM(2)
    R4_V_MOV_B32_E32     1, 13
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
