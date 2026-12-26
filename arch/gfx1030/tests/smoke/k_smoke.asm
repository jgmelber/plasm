; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/tests/smoke/k_smoke.asm - Hand-Assembled RDNA2 (gfx1030) Smoke Kernel
;
; Implements: out[tid] = tid * 3 + base (256 threads, Wave32)
; Layout:
;   +0x000 .. +0x03F : 64-byte HSA kernel_descriptor_t (entry_off = 256)
;   +0x040 .. +0x0FF : padding for 256-byte entry alignment
;   +0x100 .. +0x12B : 44-byte RDNA2 (gfx1030) machine code
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

; 64-byte HSA kernel_descriptor_t (entry_off=256 REQUIRED for 256B COMPUTE_PGM alignment!)
RDNA4_KERNEL_DESC 256, 12, 0, 2, 0, 0x80
times (256 - 64) db 0

; Kernel entry (+0x100, 256-byte aligned):
;   s[0:1] = kernarg_segment_ptr -> { u64 out_ptr, u32 base }
;   v0     = workitem_id_x (0..255)
    R4_S_LOAD_B96        0, 0, 0                        ; s[0:2] = {out_lo, out_hi, base}
    R4_S_WAIT_KMCNT      0                              ; wait for scalar load
    R4_V_MAD_U32_U24     1, R_VSRC(0), R_IMM(3), 2      ; v1 = v0 * 3 + s2
    R4_V_LSHLREV_B32_E32 0, R_IMM(2), 0                 ; v0 = v0 << 2 (byte offset)
    R4_GLOBAL_STORE_B32  0, 1, 0, 0                     ; *(u32*)(s[0:1] + v0) = v1
    R4_S_ENDPGM
