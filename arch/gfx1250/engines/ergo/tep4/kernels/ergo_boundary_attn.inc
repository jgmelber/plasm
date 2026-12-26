; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ergo_boundary_attn.inc - hand-written by agy (asm/elementwise/gen_boundary.py 0 512); same kernargs as the Gluon kernel it replaces
%define ERGO_BOUNDARY_ATTN_BLOCK_X 512
%define ERGO_BOUNDARY_ATTN_LDS 64
%define ERGO_BOUNDARY_ATTN_KARG_SIZE 112
%define ERGO_BOUNDARY_ATTN_VGPRS 92
%define ERGO_BOUNDARY_ATTN_KA_INBOX 0     ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_ATTN_KA_RESIDUAL 8     ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_ATTN_KA_POSTW 16    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_ATTN_KA_BRANCHC 24    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_ATTN_KA_RESIDC 32    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_ATTN_KA_NEXTW 40    ; 8 B global_buffer *fp32
%define ERGO_BOUNDARY_ATTN_KA_XG0 48    ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_ATTN_KA_XG1 56    ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_ATTN_KA_XG2 64    ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_ATTN_KA_XG3 72    ; 8 B global_buffer *i16
%define ERGO_BOUNDARY_ATTN_KA_ROWS_PER_RANK 80    ; 4 B by_value i32
%define ERGO_BOUNDARY_ATTN_KA_MY_RANK 84    ; 4 B by_value i32
%define ERGO_BOUNDARY_ATTN_KA_EPS 88    ; 4 B by_value fp32
%define ERGO_BOUNDARY_ATTN_KA_GLOBAL_SCRATCH 96    ; 8 B global_buffer *
%define ERGO_BOUNDARY_ATTN_KA_PROFILE_SCRATCH 104   ; 8 B global_buffer *
