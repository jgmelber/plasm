; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_fill_u32.asm - gfx1250-strict U32 Buffer Fill
;
; Kernarg (16B):
;   +0x00: u64 dst_u32
;   +0x08: u32 count    (number of u32 dwords)
;   +0x0C: u32 val      (e.g. 0 or 0x80000000 for Lamport sentinel)
; Launch: block_x = 256, grid_x = ((count + 255) / 256) * 256, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 16, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=dst, s6=count, s7=val
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        8, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32  1, 8, 0
    R4_V_CMP_GT_U32_E32  6, 1                       ; count > idx
    R4_S_AND_SAVEEXEC_B32 9, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1
    R4_V_MOV_B32_E32     3, 7
    R4_GLOBAL_STORE_B32  2, 3, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
