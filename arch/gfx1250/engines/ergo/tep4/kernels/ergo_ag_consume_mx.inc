; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ergo_ag_consume_mx.inc - hand-written by agy (asm/elementwise/gen_ag_consume.py 1 2048 256); same kernargs as the Gluon kernel it replaces
%define ERGO_AG_CONSUME_MX_BLOCK_X 256
%define ERGO_AG_CONSUME_MX_LDS 0
%define ERGO_AG_CONSUME_MX_KARG_SIZE 56
%define ERGO_AG_CONSUME_MX_VGPRS 39
%define ERGO_AG_CONSUME_MX_KA_XG 0     ; 8 B global_buffer *i16
%define ERGO_AG_CONSUME_MX_KA_XOUT 8     ; 8 B global_buffer *bf16
%define ERGO_AG_CONSUME_MX_KA_XQ 16    ; 8 B global_buffer *fp8e4nv
%define ERGO_AG_CONSUME_MX_KA_XS 24    ; 8 B global_buffer *u8
%define ERGO_AG_CONSUME_MX_KA_S 32    ; 4 B by_value i32
%define ERGO_AG_CONSUME_MX_KA_GLOBAL_SCRATCH 40    ; 8 B global_buffer *
%define ERGO_AG_CONSUME_MX_KA_PROFILE_SCRATCH 48    ; 8 B global_buffer *
