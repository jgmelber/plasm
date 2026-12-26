; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_allgather_8gpu.asm - Zero-RCCL 8-GPU XGMI P2P AllGather
;
; Reads 8 per-GPU slices p0..p7 (each [B, slice_dim] F32 in XGMI peer HBM4 or
; coherent GTT) and writes contiguous out[B, 8 * slice_dim]:
; out[b, g * slice_dim + d] = p_g[b, d]
;
; Designed for TP8 column-split pre_expert_proj (slice_dim=512 -> 4096) and
; post_expert_proj (slice_dim=1024 -> 8192) on 8x gfx1250 Wave32.
; 1 WG = 64 threads, 4 F32s/thread via R4_GLOBAL_LOAD_B128 (256 F32s/WG).
;
; Kernarg (80B):
; +0x00: u64 out_ptr (f32[B, 8 * slice_dim])
; +0x08: u64 p0_ptr (f32[B, slice_dim])
; +0x10: u64 p1_ptr (f32[B, slice_dim])
; +0x18: u64 p2_ptr (f32[B, slice_dim])
; +0x20: u64 p3_ptr (f32[B, slice_dim])
; +0x28: u64 p4_ptr (f32[B, slice_dim])
; +0x30: u64 p5_ptr (f32[B, slice_dim])
; +0x38: u64 p6_ptr (f32[B, slice_dim])
; +0x40: u64 p7_ptr (f32[B, slice_dim])
; +0x48: u32 B (batch size, e.g. 1..8)
; +0x4C: u32 slice_dim (multiple of 256, e.g. 512 or 1024)
; Launch: block_x = 64, grid_x = B * 8 * (slice_dim / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 80, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    ; Load out_ptr (s[4:5]) and (B, slice_dim) (s22, s23)
    R4_S_LOAD_B64        4, 0, 0                    ; s[4:5] = out_ptr
    R4_S_LOAD_B64        22, 0, 72                  ; s22 = B, s23 = slice_dim

    ; Select source GPU g = tgid & 7, load p_g directly from kernarg + (g+1)*8
    R4_S_AND_B32         24, 2, R_IMM(7)            ; s24 = g (0..7)
    R4_S_ADD_CO_U32      25, 24, R_IMM(1)           ; s25 = g + 1
    R4_S_LSHL_B32        25, 25, R_IMM(3)           ; s25 = (g + 1) * 8
    R4_S_ADD_CO_U32      6, 0, 25                   ; s6 = kernarg_lo + (g+1)*8
    R4_S_ADD_CO_CI_U32   7, 1, R_IMM(0)             ; s7 = kernarg_hi + carry
    R4_S_LOAD_B64        8, 6, 0                    ; s[8:9] = p_g
    R4_S_WAIT_KMCNT      0

    ; chunks_per_slice C = slice_dim >> 8 (256 F32s/WG)
    R4_S_LSHR_B32        21, 23, R_IMM(8)           ; s21 = C
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Decompose q = tgid >> 3 into b = q / C, c = q % C
    R4_S_LSHR_B32        26, 2, R_IMM(3)            ; s26 = q = b*C + c
    R4_S_MOV_B32         25, R_IMM(0)               ; s25 = b = 0
.div_lp:
    R4_S_CMP_LT_U32      26, 21                     ; rem < C ?
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      26, 26, 21                 ; rem -= C
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)           ; b += 1
    R4_S_BRANCH          .div_lp
.div_done:

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      25, 22
    R4_S_CBRANCH_SCC1    .in_bounds
.exit:
    R4_S_ENDPGM
.in_bounds:

    ; Scalar byte offsets:
    ; slice_bytes = slice_dim * 4
    ; src_wg_off = b * slice_bytes + c * 1024
    ; dst_wg_off = b * (8 * slice_bytes) + g * slice_bytes + c * 1024
    R4_S_LSHL_B32        27, 23, R_IMM(2)           ; s27 = slice_bytes
    R4_S_MUL_I32         28, 25, 27                 ; s28 = b * slice_bytes
    R4_S_LSHL_B32        29, 26, R_IMM(10)          ; s29 = c * 1024
    R4_S_ADD_CO_U32      30, 28, 29                 ; s30 = src_wg_off

    R4_S_LSHL_B32        31, 28, R_IMM(3)           ; s31 = b * 8 * slice_bytes
    R4_S_MUL_I32         32, 24, 27                 ; s32 = g * slice_bytes
    R4_S_ADD_CO_U32      31, 31, 32                 ; s31 = (b*8 + g) * slice_bytes
    R4_S_ADD_CO_U32      32, 31, 29                 ; s32 = dst_wg_off

    ; Per-thread 16B offsets (4 F32s/thread)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_ADD_NC_U32_E32  2, 30, 1                   ; v2 = src_byte_off
    R4_V_ADD_NC_U32_E32  3, 32, 1                   ; v3 = dst_byte_off

    ; Load 4 F32s from p_g[b, c*256 + tid*4 .. +3]
    R4_GLOBAL_LOAD_B128  4, 2, 8, 0                 ; v[4:7] = p_g[...]
    R4_S_WAIT_LOADCNT    0

    ; Store 4 F32s to out[b, g*slice_dim + c*256 + tid*4 .. +3]
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_GLOBAL_STORE_B32  3, 5, 4, 4
    R4_GLOBAL_STORE_B32  3, 6, 4, 8
    R4_GLOBAL_STORE_B32  3, 7, 4, 12
    R4_S_ENDPGM
