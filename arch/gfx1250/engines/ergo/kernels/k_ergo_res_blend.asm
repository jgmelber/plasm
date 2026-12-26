; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_res_blend.asm - Ergo Spherical Residual Gate (FP32)
;
; Computes in-place:
;   res[i] = bc[i] * br_norm[i] + rc[i] * res[i]
; where bc = sigmoid(scale) and rc = sqrt(1 - bc^2) are precomputed at load time.
;
; 1 WG = 64 threads, 4 F32/thread (B128) = 256 F32/WG -> 32 WGs for N=8192.
;
; Kernarg (40B):
;   +0x00: u64 res_io   (f32[N])
;   +0x08: u64 br_norm  (f32[N])
;   +0x10: u64 bc_ptr   (f32[N])
;   +0x18: u64 rc_ptr   (f32[N])
;   +0x20: u32 N        (multiple of 256, e.g. 8192)
;   +0x24: u32 _pad
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=res, s[6:7]=br, s[8:9]=bc, s[10:11]=rc
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = N
    R4_S_WAIT_KMCNT      0

    ; byte_off = (tgid * 64 + tid) * 16 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        14, 2, R_IMM(10)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 14, 1                   ; v1 = byte offset

    R4_GLOBAL_LOAD_B128  4,  1, 4,  0               ; v[4:7]   = res
    R4_GLOBAL_LOAD_B128  8,  1, 6,  0               ; v[8:11]  = br_norm
    R4_GLOBAL_LOAD_B128  12, 1, 8,  0               ; v[12:15] = bc
    R4_GLOBAL_LOAD_B128  16, 1, 10, 0               ; v[16:19] = rc
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, R_VSRC(4), 16           ; rc * res
    R4_V_MUL_F32_E32     5, R_VSRC(5), 17
    R4_V_MUL_F32_E32     6, R_VSRC(6), 18
    R4_V_MUL_F32_E32     7, R_VSRC(7), 19

    R4_V_FMAC_F32_E32    4, R_VSRC(8), 12           ; + bc * br_norm
    R4_V_FMAC_F32_E32    5, R_VSRC(9), 13
    R4_V_FMAC_F32_E32    6, R_VSRC(10), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(11), 15

    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
