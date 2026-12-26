; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_res_add.asm - gfx1250-strict Vectorized Residual Add
;
; Computes y[i] = y[i] + x[i] for i = 0..N-1 (N multiple of 256, e.g. 6144).
; 1 WG = 64 threads, 4 F32s/thread = 256 F32s/WG.
;
; Kernarg (24B):
;   +0x00: u64 y_io     (f32[N])
;   +0x08: u64 x_in     (f32[N])
;   +0x10: u32 N
;   +0x14: u32 _pad
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 24, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=y, s[6:7]=x
    R4_S_LOAD_B32        8, 0, 16                   ; s8=N
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        9, 2, R_IMM(8)
    R4_S_CMP_LT_U32      9, 8
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    R4_S_LSHL_B32        10, 2, R_IMM(10)           ; tgid * 1024
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 10, 1

    R4_GLOBAL_LOAD_B128  4, 1, 4, 0
    R4_GLOBAL_LOAD_B128  8, 1, 6, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
