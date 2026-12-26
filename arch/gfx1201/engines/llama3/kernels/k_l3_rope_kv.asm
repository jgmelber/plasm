; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Adjacent-pair RoPE on fused [Q; K; V]. Rotate Q in place and append
; rotated K and unmodified V to [position, kv_head, component] caches.
; +0 u64 qkv, +8 u64 k_cache, +16 u64 v_cache, +24 u64 factors[D/2] (or ones)
; +32 u32 position, +36 u32 heads, +40 u32 kv_heads, +44 u32 D
; +48 u64 angles[D/2] (position * freq_base^(-2i/D), before factors)
; One workgroup per Q or K head, block = round_up(D/2,32), LDS = 0.

bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 56, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32            2, S_TTMP9
    R4_S_LOAD_B256          4, 0, 0
    R4_S_LOAD_B128          12, 0, 32
    R4_S_LOAD_B64           22, 0, 48
    R4_S_WAIT_KMCNT         0

    R4_S_LSHR_B32           17, 15, R_IMM(1)
    R4_V_CMP_GT_U32_E32     17, 0
    R4_S_AND_SAVEEXEC_B32   18, S_VCC_LO
    R4_S_LSHL_B32           17, 15, R_IMM(2)
    R4_S_MUL_I32            18, 2, 17
    R4_S_ADD_CO_U32         4, 4, 18
    R4_S_ADD_CO_CI_U32      5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32    1, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32    2, R_IMM(2), 0
    R4_GLOBAL_LOAD_B64      4, 1, 4, 0
    R4_GLOBAL_LOAD_B32      6, 2, 10, 0
    R4_GLOBAL_LOAD_B32      3, 2, 22, 0

    R4_S_CMP_GE_U32         2, 13
    R4_S_CBRANCH_SCC1       .kv_head
    R4_S_MOV_B32            6, 4
    R4_S_MOV_B32            7, 5
    R4_S_BRANCH             .rotate

.kv_head:
    R4_S_MUL_I32            19, 14, 17
    R4_S_ADD_CO_U32         20, 4, 19
    R4_S_ADD_CO_CI_U32      21, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B64      8, 1, 20, 0
    R4_S_SUB_CO_U32         18, 2, 13
    R4_S_MUL_I32            18, 18, 17
    R4_S_MUL_I32            19, 19, 12
    R4_S_ADD_CO_U32         18, 18, 19
    R4_S_ADD_CO_U32         6, 6, 18
    R4_S_ADD_CO_CI_U32      7, 7, R_IMM(0)
    R4_S_ADD_CO_U32         8, 8, 18
    R4_S_ADD_CO_CI_U32      9, 9, R_IMM(0)

.rotate:
    R4_S_WAIT_LOADCNT       0
    R4_V_RCP_F32_E32        7, R_VSRC(6)
    R4_V_MUL_F32_E32        10, R_VSRC(7), 3
    R4_V_MUL_F32_E32        6, R_FN1, 6
    R4_V_FMA_F32            3, R_VSRC(6), R_VSRC(10), R_VSRC(3)
    R4_V_FMA_F32            3, R_VSRC(7), R_VSRC(3), R_VSRC(10)
    R4_V_MUL_F32_E32        7, R_INV2PI, 3
    R4_V_RNDNE_F32_E32      7, R_VSRC(7)
    R4_V_MUL_F32_E32        7, R_FN1, 7
    R4_V_FMA_F32            10, R_INV2PI, R_VSRC(3), R_VSRC(7)
    R4_V_MOV_B32_LIT        11, 0x31dc9c88
    R4_V_FMA_F32            3, R_VSRC(11), R_VSRC(3), R_VSRC(10)
    R4_V_COS_F32_E32        10, R_VSRC(3)
    R4_V_SIN_F32_E32        11, R_VSRC(3)
    R4_V_MUL_F32_E32        12, R_VSRC(5), 11
    R4_V_MUL_F32_E32        12, R_FN1, 12
    R4_V_FMAC_F32_E32       12, R_VSRC(4), 10
    R4_V_MUL_F32_E32        13, R_VSRC(4), 11
    R4_V_FMAC_F32_E32       13, R_VSRC(5), 10
    R4_GLOBAL_STORE_B32     1, 12, 6, 0
    R4_GLOBAL_STORE_B32     1, 13, 6, 4
    R4_S_CMP_LT_U32         2, 13
    R4_S_CBRANCH_SCC1       .done
    R4_GLOBAL_STORE_B32     1, 8, 8, 0
    R4_GLOBAL_STORE_B32     1, 9, 8, 4
.done:
    R4_S_ENDPGM
