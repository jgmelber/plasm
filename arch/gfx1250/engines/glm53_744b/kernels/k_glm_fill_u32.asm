; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_fill_u32.asm - Fill u32[N] buffer with constant val
;
; Used at startup to pre-initialize 3-slot Lamport XGMI P2P inboxes to
; SENT_F32 = 0x80000000 (-0.0f).
;
; Kernarg (16B):
;   +0x00: u64 dst      (u32[N])
;   +0x08: u32 N
;   +0x0C: u32 val
; Launch: block_x = 64, grid_x = ((N + 63) / 64) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 16, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; tgid
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=dst, s6=N, s7=val
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        8, 2, R_IMM(6)             ; tgid * 64
    R4_V_ADD_NC_U32_E32  1, 8, 0                    ; idx = tgid * 64 + tid
    R4_V_CMP_GT_U32_E32  6, 1                       ; vcc = (N > idx)
    R4_S_AND_SAVEEXEC_B32 9, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1             ; byte_off = idx * 4
    R4_V_MOV_B32_E32     2, 7                       ; val
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
