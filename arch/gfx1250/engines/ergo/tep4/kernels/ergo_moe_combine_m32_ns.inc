; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ergo_moe_combine_m32_ns.inc - hand-written by agy (asm/elementwise/gen_moe_combine.py 0 256); same kernargs as the Gluon kernel it replaces
%define ERGO_MOE_COMBINE_M32_NS_BLOCK_X 256
%define ERGO_MOE_COMBINE_M32_NS_LDS 32
%define ERGO_MOE_COMBINE_M32_NS_KARG_SIZE 136
%define ERGO_MOE_COMBINE_M32_NS_VGPRS 120
%define ERGO_MOE_COMBINE_M32_NS_KA_Y 0     ; 8 B global_buffer *bf16
%define ERGO_MOE_COMBINE_M32_NS_KA_TILEE 8     ; 8 B global_buffer *i32
%define ERGO_MOE_COMBINE_M32_NS_KA_TOKSLOT 16    ; 8 B global_buffer *i32
%define ERGO_MOE_COMBINE_M32_NS_KA_TOPKW 24    ; 8 B global_buffer *fp32
%define ERGO_MOE_COMBINE_M32_NS_KA_ESCALE 32    ; 8 B global_buffer *fp32
%define ERGO_MOE_COMBINE_M32_NS_KA_SHAREDPART 40    ; 8 B global_buffer *bf16
%define ERGO_MOE_COMBINE_M32_NS_KA_INBOX0 48    ; 8 B global_buffer *i16
%define ERGO_MOE_COMBINE_M32_NS_KA_INBOX1 56    ; 8 B global_buffer *i16
%define ERGO_MOE_COMBINE_M32_NS_KA_INBOX2 64    ; 8 B global_buffer *i16
%define ERGO_MOE_COMBINE_M32_NS_KA_INBOX3 72    ; 8 B global_buffer *i16
%define ERGO_MOE_COMBINE_M32_NS_KA_SINBOX0 80    ; 8 B global_buffer *i16
%define ERGO_MOE_COMBINE_M32_NS_KA_SINBOX1 88    ; 8 B global_buffer *i16
%define ERGO_MOE_COMBINE_M32_NS_KA_SINBOX2 96    ; 8 B global_buffer *i16
%define ERGO_MOE_COMBINE_M32_NS_KA_SINBOX3 104   ; 8 B global_buffer *i16
%define ERGO_MOE_COMBINE_M32_NS_KA_ROWS_PER_RANK 112   ; 4 B by_value i32
%define ERGO_MOE_COMBINE_M32_NS_KA_EPS 116   ; 4 B by_value fp32
%define ERGO_MOE_COMBINE_M32_NS_KA_GLOBAL_SCRATCH 120   ; 8 B global_buffer *
%define ERGO_MOE_COMBINE_M32_NS_KA_PROFILE_SCRATCH 128   ; 8 B global_buffer *
