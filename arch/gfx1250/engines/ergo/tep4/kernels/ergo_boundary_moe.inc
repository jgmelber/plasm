; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ergo_boundary_moe.inc - hand-written by agy (asm/elementwise/gen_boundary.py 1 512); same kernargs as the Gluon kernel it replaces
%define ERGO_BOUNDARY_MOE_BLOCK_X 512
%define ERGO_BOUNDARY_MOE_LDS 64
%define ERGO_BOUNDARY_MOE_KARG_SIZE 128
%define ERGO_BOUNDARY_MOE_VGPRS 92
%define ERGO_BOUNDARY_MOE_KA_INBOX 0     ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_MOE_KA_SINBOX 8     ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_MOE_KA_RESIDUAL 16    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_MOE_KA_SHAREDSCALE 24    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_MOE_KA_POSTW 32    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_MOE_KA_BRANCHC 40    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_MOE_KA_RESIDC 48    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_MOE_KA_NEXTW 56    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_MOE_KA_XG0 64    ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_MOE_KA_XG1 72    ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_MOE_KA_XG2 80    ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_MOE_KA_XG3 88    ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_MOE_KA_ROWS_PER_RANK 96    ; 4 B by_value i32
%define ERGO_BOUNDARY_MOE_KA_MY_RANK 100   ; 4 B by_value i32
%define ERGO_BOUNDARY_MOE_KA_EPS 104   ; 4 B by_value fp32
%define ERGO_BOUNDARY_MOE_KA_GLOBAL_SCRATCH 112   ; 8 B global_buffer *
%define ERGO_BOUNDARY_MOE_KA_PROFILE_SCRATCH 120   ; 8 B global_buffer *
