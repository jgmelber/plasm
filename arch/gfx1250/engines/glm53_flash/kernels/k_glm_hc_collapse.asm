; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_hc_collapse.asm - gfx1250-strict mHC Stream Collapse
;
; Computes out[d] = sum_{i=0..3} w[i] * streams[i, d] for d = 0..4095.
; Also used for final Glm5NextTextHyperHead with w = {0.25, 0.25, 0.25, 0.25}.
;
; Kernarg (32B):
;   +0x00: u64 out_f32      (f32[4096])
;   +0x08: u64 streams_f32  (f32[4, 4096])
;   +0x10: u64 w_f32        (f32[4])
;   +0x18: u32 dim          (4096)
;   +0x1C: u32 _pad
; Launch: block_x = 256, grid_x = 4096, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=streams, s[8:9]=w, s10=dim
    R4_S_WAIT_KMCNT      0

    R4_S_LOAD_B128       12, 8, 0                   ; s[12:15] = w[0..3]
    R4_S_WAIT_KMCNT      0

    ; d = tgid * 256 + tid (dim=4096 is exact multiple of 256)
    R4_S_LSHL_B32        16, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 16, 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = d * 4

    ; Stream byte stride = dim * 4 = 16384
    R4_S_LSHL_B32        17, 10, R_IMM(2)

    R4_GLOBAL_LOAD_B32   4, 2, 6, 0                 ; stream 0
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   5, 2, 6, 0                 ; stream 1
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   6, 2, 6, 0                 ; stream 2
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   7, 2, 6, 0                 ; stream 3
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, 12, 4
    R4_V_FMAC_F32_E32    4, 13, 5
    R4_V_FMAC_F32_E32    4, 14, 6
    R4_V_FMAC_F32_E32    4, 15, 7

    R4_GLOBAL_STORE_B32  2, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
