; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ergo_moe_up_m64_n256_k256_v3_agy.inc - launch metadata (kernargs as ergo_moe_up_m64_n256_k256_b2_w4m2.inc)
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_BLOCK_X 128
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_LDS 105696
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KARG_SIZE 96
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_VGPRS 256
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_Y 0     ; 8 B global_buffer *fp8e4nv
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_YS 8     ; 8 B global_buffer *u8
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_X 16    ; 8 B global_buffer *fp8e4nv
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_XS 24    ; 8 B global_buffer *u8
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_W 32    ; 8 B global_buffer *u8
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_WS 40    ; 8 B global_buffer *u8
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_TILEE 48    ; 8 B global_buffer *i32
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_TILETOK 56    ; 8 B global_buffer *i32
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_META 64    ; 8 B global_buffer *i32
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_MAX_TILES 72    ; 4 B by_value i32
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_N_X_ROWS 76    ; 4 B by_value i32
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_GLOBAL_SCRATCH 80    ; 8 B global_buffer *
%define ERGO_MOE_UP_M64_N256_K256_V3_AGY_KA_PROFILE_SCRATCH 88    ; 8 B global_buffer *
