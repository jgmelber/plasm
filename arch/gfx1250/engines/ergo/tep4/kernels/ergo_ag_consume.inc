; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ergo_ag_consume.inc - hand-written by agy (asm/elementwise/gen_ag_consume.py 0 2048 256); same kernargs as the Gluon kernel it replaces
%define ERGO_AG_CONSUME_BLOCK_X 256
%define ERGO_AG_CONSUME_LDS 0
%define ERGO_AG_CONSUME_KARG_SIZE 40
%define ERGO_AG_CONSUME_VGPRS 35
%define ERGO_AG_CONSUME_KA_XG 0     ; 8 B global_buffer *i16
%define ERGO_AG_CONSUME_KA_XOUT 8     ; 8 B global_buffer *bf16
%define ERGO_AG_CONSUME_KA_S 16    ; 4 B by_value i32
%define ERGO_AG_CONSUME_KA_GLOBAL_SCRATCH 24    ; 8 B global_buffer *
%define ERGO_AG_CONSUME_KA_PROFILE_SCRATCH 32    ; 8 B global_buffer *
