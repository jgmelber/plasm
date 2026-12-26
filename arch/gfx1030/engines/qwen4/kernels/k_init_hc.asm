; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_init_hc.asm - RDNA4 (gfx1201) Broadcast emb[2048] -> res_hc[4, 2048]
; Kernarg (16B): { u64 res_hc, u64 emb }
; Launch: block_x = 256, grid_x = 2048
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 16, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=res_hc, s[6:7]=emb
    R4_S_WAIT_KMCNT      0

    ; Support B=1 (grid=2048) and B=4 (grid=8192): tok = tgid >> 3, wg = tgid & 7
    R4_S_LSHR_B32        8, 2, R_IMM(3)             ; tok
    R4_S_AND_B32         2, 2, R_IMM(7)             ; wg
    R4_S_LSHL_B32        9, 8, R_IMM(15)            ; tok * 32768
    R4_S_ADD_CO_U32      4, 4, 9
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        9, 8, R_IMM(13)            ; tok * 8192
    R4_S_ADD_CO_U32      6, 6, 9
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        8, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 8, 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1             ; i * 4
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; emb[i]
    R4_S_WAIT_LOADCNT    0

    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 2, 4, 8192
    R4_GLOBAL_STORE_B32  1, 2, 4, 16384
    R4_GLOBAL_STORE_B32  1, 2, 4, 24576
    R4_S_ENDPGM
