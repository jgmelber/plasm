; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/dsv41_flash/kernels/dsv41_moe_abi.inc
; DeepSeek-V4.1-Flash TP4 Routed MoE W4A8 Small-M Kernel ABI (NASM)
; Lockstep mirror of dsv41_moe_abi.h
; ============================================================================

%ifndef DSV41_MOE_ABI_INC
%define DSV41_MOE_ABI_INC

; --- Core Tile Constants ---
%define DSV41_MOE_M_TILE                16
%define DSV41_MOE_GU_N_TILE             32
%define DSV41_MOE_DN_N_TILE             64
%define DSV41_MOE_K_TILE                128
%define DSV41_MOE_SCALE_GROUP           32
%define DSV41_MOE_TASKS_OVERFLOW        0xFFFFFFFF

; --- Task flags (Dsv41MoeTask.flags at +0x0C) ---
%define DSV41_MOE_TASK_FLAG_SHARED_FP8  1

; --- GU flags ---
%define DSV41_MOE_GU_FLAG_PAD_K640      1

; --- DN output modes ---
%define DSV41_MOE_DN_OUT_PICK_F32       0
%define DSV41_MOE_DN_OUT_PICK_BF16      1
%define DSV41_MOE_DN_OUT_ATOMIC_F32     2
%define DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH 3

; --- DN Mode 3 push_flags ---
%define DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER 1

; --- Dsv41MoeTask (208 bytes, 16-byte aligned) ---
%define DSV41_TASK_EXPERT_ID            0x00
%define DSV41_TASK_N_TOKS               0x04
%define DSV41_TASK_SLOT_ID              0x08
%define DSV41_TASK_FLAGS                0x0C
%define DSV41_TASK_TOK_INDICES          0x10
%define DSV41_TASK_TOK_WEIGHTS          0x50
%define DSV41_TASK_PICK_INDICES         0x90
%define DSV41_TASK_SIZE                 208

; --- Dsv41MoeGuArgs (112 bytes, 16-byte aligned) ---
%define DSV41_GU_X_FP8                  0x00
%define DSV41_GU_X_SCALE                0x08
%define DSV41_GU_W1_FP4                 0x10
%define DSV41_GU_W1_SCALE               0x18
%define DSV41_GU_W3_FP4                 0x20
%define DSV41_GU_W3_SCALE               0x28
%define DSV41_GU_TASK_LIST              0x30
%define DSV41_GU_OUT_MID_FP8            0x38
%define DSV41_GU_OUT_MID_SCALE          0x40
%define DSV41_GU_N_TASKS                0x48
%define DSV41_GU_H                      0x4C
%define DSV41_GU_I_LOCAL                0x50
%define DSV41_GU_MID_K_STRIDE           0x54
%define DSV41_GU_MID_S_STRIDE           0x58
%define DSV41_GU_EXP_W_STRIDE           0x5C
%define DSV41_GU_EXP_S_STRIDE           0x60
%define DSV41_GU_FLAGS                  0x64
%define DSV41_GU_N_TASKS_PTR            0x68
%define DSV41_GU_KERNARG_SIZE           112

; --- Dsv41MoeGuSharedArgs (160 bytes, 16-byte aligned; E2-1 v4 PL_FUSE_SHARED) ---
%define DSV41_GU_SH_W1_PTR              0x70
%define DSV41_GU_SH_W1S_PTR             0x78
%define DSV41_GU_SH_W3_PTR              0x80
%define DSV41_GU_SH_W3S_PTR             0x88
%define DSV41_GU_SH_M                   0x90
%define DSV41_GU_SH_KERNARG_SIZE        160

; --- Dsv41MoeDnArgs (176 bytes, 16-byte aligned) ---
%define DSV41_DN_MID_FP8                0x00
%define DSV41_DN_MID_SCALE              0x08
%define DSV41_DN_W2_FP4                 0x10
%define DSV41_DN_W2_SCALE               0x18
%define DSV41_DN_TASK_LIST              0x20
%define DSV41_DN_OUT_PTR                0x28
%define DSV41_DN_N_TASKS                0x30
%define DSV41_DN_H                      0x34
%define DSV41_DN_I_LOCAL                0x38
%define DSV41_DN_MID_K_STRIDE           0x3C
%define DSV41_DN_MID_S_STRIDE           0x40
%define DSV41_DN_EXP_W_STRIDE           0x44
%define DSV41_DN_EXP_S_STRIDE           0x48
%define DSV41_DN_OUT_MODE               0x4C
%define DSV41_DN_W2_ROW_BYTES           0x50
%define DSV41_DN_W2_S_ROW_BYTES         0x54
%define DSV41_DN_N_TASKS_PTR            0x58
%define DSV41_DN_PUSH_ADD2_PTR          0x60
%define DSV41_DN_PUSH_COUNTERS_PTR      0x68
%define DSV41_DN_PUSH_ERR_PTR           0x70
%define DSV41_DN_PUSH_DST0              0x78
%define DSV41_DN_PUSH_DST1              0x80
%define DSV41_DN_PUSH_DST2              0x88
%define DSV41_DN_PUSH_DST3              0x90
%define DSV41_DN_PUSH_N_DST             0x98
%define DSV41_DN_PUSH_FLAGS             0x9C
%define DSV41_DN_PUSH_M                 0xA0
%define DSV41_DN_PUSH_DST_LD            0xA4
%define DSV41_DN_KERNARG_SIZE           176

; --- Dsv41MoeDnSharedArgs (208 bytes, 16-byte aligned; E2-1 v4 PL_FUSE_SHARED) ---
%define DSV41_DN_SH_W2_PTR              0xB0
%define DSV41_DN_SH_W2S_PTR             0xB8
%define DSV41_DN_SH_M                   0xC0
%define DSV41_DN_SH_KERNARG_SIZE        208

; --- IEEE-754 F32 Constants for SwiGLU & MXFP8 Quant ---
%define DSV41_F32_POS_10                0x41200000  ; +10.0f
%define DSV41_F32_NEG_10                0xC1200000  ; -10.0f
%define DSV41_F32_NEG_LOG2E             0xBFB8AA3B  ; -1.4426950408889634f
%define DSV41_F32_MXFP8_FLOOR           0x38D1B717  ; 1.0e-4f
%define DSV41_F32_INV_448               0x3B124925  ; 1.0f / 448.0f
%define DSV41_F32_POS_448               0x43E00000  ; +448.0f
%define DSV41_F32_NEG_448               0xC3E00000  ; -448.0f
%define DSV41_F32_ABS_MASK              0x7FFFFFFF
%define DSV41_F32_MANT_MASK             0x007FFFFF
%define DSV41_BF16_RND_BIAS             0x00007FFF
%define DSV41_BF16_TRUNC_MASK           0xFFFF0000
%define DSV41_WMMA_SCALE_PERM           0x03010200  ; [b0, b1, b2, b3] -> [b0, b2, b1, b3]

%endif ; DSV41_MOE_ABI_INC
