; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; k_cb_ergo_zero_b128.asm
; gfx1250 zero fill: dst[0 .. 16 * n16) = 0 (16 B a thread).
; Clears the split-KV (m, l) partials of the splits the prefill attention does not write in a
; mixed step (it runs fewer splits than the verify tiles; the LSE merge skips l == 0 splits).
;
; Kernarg (16 B):
;   +0x00: u64 dst (16 B aligned)
;   +0x08: u32 n16 (16-byte chunks)
;   +0x0C: u32 pad
; Launch: block_x = 256, grid_x = ceil(n16 / 256) * 256, lds 0, vgprs = 16.
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f

; 16 VGPRs -> granule 0
G1250_KERNEL_DESC_FULL 0, 0, 16, 0xe00f0000, 0x00000084, 0x00000010, 0x0408, 0x0000

    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5] = dst, s6 = n16
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        2, S_TTMP9, R_IMM(8)       ; wg * 256
    R4_V_ADD_NC_U32_E32  1, 2, 0                    ; v1 = global chunk index
    R4_V_CMP_GT_U32_E32  6, 1                       ; n16 > idx
    R4_S_AND_SAVEEXEC_B32 7, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 1             ; byte offset (< 4 GiB)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; 16 KB instruction-prefetch guard
    times 4096 dd 0xBF800000
