; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; gfx1201: RMSNorm to 40-byte Q8_1 blocks, including d * sum(q).
; Kernarg (32B): { u64 out_q8_1, u64 x_f32, u64 weight_f32, u32 dim, f32 eps }
; Launch: grid_x = block_x = 1024, lds_bytes = 1024. dim = 4096 or 8192.
; The first 256 threads reproduce dense/k_rmsnorm's strided partials.
; Each wave folds the same LDS tree, then each group of eight lanes
; quantizes one 32-float block (two for 8192) without an FP32 spill.

bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 32, 1024, 64, 0, 0x80
times (256 - 64) db 0

%macro LOAD_STRIPE 1
%assign _idx %1
%rep 16
    R4_GLOBAL_LOAD_B32   (32+_idx), 2, 6, (1024*_idx)
%assign _idx (_idx+1)
%endrep
%endmacro

%macro SUM_STRIPE 1
%assign _idx %1
%rep 16
    R4_V_FMAC_F32_E32    20, R_VSRC(32+_idx), (32+_idx)
%assign _idx (_idx+1)
%endrep
%endmacro

%macro L3_MAX_F32_DPP 2
    dd (0x2C0000FA | ((%1) << 17) | ((%1) << 9))
    dd (0xFF000000 | ((%2) << 8) | (%1))
%endmacro

%macro QUANT_OCTET 3
%assign _elem 0
%rep 4
    R4_V_MUL_F32_E32     (%1+_elem), R_VSRC(24), (%1+_elem)
    R4_V_MUL_F32_E32     (%1+_elem), R_VSRC(%1+_elem), (%2+_elem)
    R4_V_AND_B32_E32     (28+_elem), 18, (%1+_elem)
%assign _elem (_elem+1)
%endrep
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 30, R_VSRC(30), 31
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 30
    L3_MAX_F32_DPP       28, 0x00B1
    L3_MAX_F32_DPP       28, 0x004E
    L3_MAX_F32_DPP       28, 0x0164
    R4_V_MUL_F32_LIT     26, 0x3C010204, 28
    R4_V_RCP_F32_E32     27, R_VSRC(28)
    R4_V_MUL_F32_E32     27, 19, 27
    R4_V_CMP_LT_F32_E32  R_IMM(0), 28
    R4_V_CNDMASK_B32_E32 27, R_IMM(0), 27

%assign _elem 0
%rep 4
    R4_V_MUL_F32_E32     (%1+_elem), R_VSRC(27), (%1+_elem)
    R4_V_RNDNE_F32_E32   (%1+_elem), R_VSRC(%1+_elem)
    R4_V_MIN_NUM_F32_E32 (%1+_elem), 19, (%1+_elem)
    R4_V_MAX_NUM_F32_E32 (%1+_elem), 20, (%1+_elem)
    R4_V_CVT_I32_F32_E32 (28+_elem), R_VSRC(%1+_elem)
%assign _elem (_elem+1)
%endrep
    R4_V_PERM_B32        28, R_VSRC(29), R_VSRC(28), 21
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 21
    R4_V_PERM_B32        28, R_VSRC(30), R_VSRC(28), 22
    R4_GLOBAL_STORE_B32  22, 28, 4, (%3+8)

    R4_V_ADD_F32_E32     28, R_VSRC(%1), (%1+1)
    R4_V_ADD_F32_E32     29, R_VSRC(%1+2), (%1+3)
    R4_V_ADD_F32_E32     28, R_VSRC(28), 29
    R4_V_ADD_F32_DPP     28, 28, 28, 0x00B1
    R4_V_ADD_F32_DPP     28, 28, 28, 0x004E
    R4_V_ADD_F32_DPP     28, 28, 28, 0x0164
    R4_V_MUL_F32_E32     28, R_VSRC(26), 28
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 23
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_GLOBAL_STORE_B32  22, 26, 4, %3
    R4_GLOBAL_STORE_B32  22, 28, 4, (%3+4)
    R4_S_MOV_B32         S_EXEC_LO, 16
%endmacro

    R4_S_LOAD_B256       4, 0, 0
    R4_S_MOV_B32_LIT     12, 256
    R4_S_MOV_B32_LIT     13, 4096
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0
    R4_S_WAIT_KMCNT      0
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_GLOBAL_LOAD_B128  12, 1, 8, 0
    R4_S_CMP_EQ_U32      10, 13
    R4_S_CBRANCH_SCC1    .partials
    R4_GLOBAL_LOAD_B128  8, 1, 6, 16384
    R4_GLOBAL_LOAD_B128  16, 1, 8, 16384

.partials:
    R4_V_CMP_GT_U32_E32  12, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .share
    LOAD_STRIPE          0
    R4_S_CMP_EQ_U32      10, 13
    R4_S_CBRANCH_SCC1    .squares
    LOAD_STRIPE          16
.squares:
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    SUM_STRIPE           0
    R4_S_CMP_EQ_U32      10, 13
    R4_S_CBRANCH_SCC1    .save
    SUM_STRIPE           16
.save:
    R4_DS_STORE_B32      2, 20, 0
    R4_S_WAIT_DSCNT      0
.share:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER

.tree_128_64_32:
    R4_V_AND_B32_E32     21, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
%assign _wave 0
%rep 8
    R4_DS_LOAD_B32       (24+_wave), 21, (128*_wave)
%assign _wave (_wave+1)
%endrep
    R4_V_CVT_F32_U32_E32 20, 10
    R4_V_RCP_F32_E32     20, R_VSRC(20)
    R4_S_WAIT_DSCNT      0
%assign _stride 4
%rep 3
%assign _idx 0
%rep _stride
    R4_V_ADD_F32_E32     (24+_idx), R_VSRC(24+_idx), (24+_idx+_stride)
%assign _idx (_idx+1)
%endrep
%assign _stride (_stride>>1)
%endrep

.tree_16_to_1:
    R4_V_XOR_B32_E32     21, R_IMM(64), 21
    R4_DS_BPERMUTE_B32   25, 21, 24
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     24, R_VSRC(24), 25
    R4_V_ADD_F32_DPP     24, 24, 24, 0x0168
    R4_V_ADD_F32_DPP     24, 24, 24, 0x0164
    R4_V_ADD_F32_DPP     24, 24, 24, 0x004E
    R4_V_ADD_F32_DPP     24, 24, 24, 0x00B1
    R4_V_MUL_F32_E32     24, R_VSRC(20), 24
    R4_V_ADD_F32_E32     24, 11, 24
    R4_V_RSQ_F32_E32     24, R_VSRC(24)

.pack_q8_1:
    R4_S_MOV_B32_LIT     18, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     19, 0x42FE0000
    R4_S_MOV_B32_LIT     20, 0xC2FE0000
    R4_S_MOV_B32_LIT     21, 0x00000400
    R4_S_MOV_B32_LIT     22, 0x05040100
    R4_V_LSHRREV_B32_E32 22, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 22, R_IMM(3), 22
    R4_V_ADD_NC_U32_E32  22, R_VSRC(22), 2
    R4_V_AND_B32_E32     23, R_IMM(7), 0
    R4_S_WAIT_LOADCNT    0
    QUANT_OCTET          4, 12, 0
    R4_S_CMP_EQ_U32      10, 13
    R4_S_CBRANCH_SCC1    .done
    QUANT_OCTET          8, 16, 5120
.done:
    R4_S_ENDPGM
