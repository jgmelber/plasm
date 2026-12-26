; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_f32_to_bf16.asm - gfx1250-strict F32 -> Packed BF16 Cast
;
; Converts N IEEE-754 F32 values to packed BF16 using round-to-nearest-even:
; bf16(x) = (x_u32 + 0x7FFF + ((x_u32 >> 16) & 1)) >> 16
; Packs adjacent pairs (lo, hi) into a single 32-bit GLOBAL_STORE_B32.
;
; 1 WG = 64 threads, each thread converts 2 F32s -> 1 u32 (2 BF16s) = 128 elems/WG.
; Supports N = even & multiple of 128 (e.g. 1024, 2048, 4096, 8192).
;
; Kernarg (24B):
; +0x00: u64 out_bf16 (bf16[N])
; +0x08: u64 in_f32 (f32[N])
; +0x10: u32 N (even & multiple of 128, e.g. 1024, 4096, 8192)
; +0x14: u32 _pad
; Launch: block_x = 64, grid_x = (N / 128) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 24, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_bf16, s[6:7]=in_f32
    R4_S_LOAD_B32        8, 0, 16                   ; s8=N
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tgid * 128 < N
    R4_S_LSHL_B32        9, 2, R_IMM(7)             ; s9 = tgid * 128
    R4_S_CMP_LT_U32      9, 8
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Input byte offset: (tgid * 64 + tid) * 8 = (tgid << 9) + (tid << 3)
    R4_S_LSHL_B32        10, 2, R_IMM(9)            ; s10 = tgid * 512
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = tid * 8
    R4_V_ADD_NC_U32_E32  1, 10, 1                   ; v1 = in_byte_off

    ; Output byte offset: (tgid * 64 + tid) * 4 = (tgid << 8) + (tid << 2)
    R4_S_LSHL_B32        11, 2, R_IMM(8)            ; s11 = tgid * 256
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = tid * 4
    R4_V_ADD_NC_U32_E32  2, 11, 2                   ; v2 = out_byte_off

    ; Load pair (lo, hi) F32 into v[4:5]
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_LOAD_B64   4, 1, 6, 0                 ; v4 = lo_f32, v5 = hi_f32
    R4_S_MOV_B32_LIT     12, 0x00007FFF             ; s12 = 0x7FFF rounding bias
    R4_S_MOV_B32_LIT     13, 0xFFFF0000             ; s13 = upper-16 mask for hi
    R4_S_WAIT_LOADCNT    0

    ; Round-to-nearest-even for lo -> bits [15:0] of v4
    R4_V_LSHRREV_B32_E32 6, R_IMM(16), 4            ; v6 = lo >> 16
    R4_V_AND_B32_E32     6, R_IMM(1), 6             ; v6 = (lo >> 16) & 1
    R4_V_ADD_NC_U32_E32  4, 12, 4                   ; v4 = lo + 0x7FFF
    R4_V_ADD_NC_U32_E32  4, R_VSRC(6), 4            ; v4 = lo + 0x7FFF + ((lo >> 16) & 1)
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 4            ; v4 = bf16_lo (zero-extended)

    ; Round-to-nearest-even for hi -> bits [31:16] of v5
    R4_V_LSHRREV_B32_E32 7, R_IMM(16), 5            ; v7 = hi >> 16
    R4_V_AND_B32_E32     7, R_IMM(1), 7             ; v7 = (hi >> 16) & 1
    R4_V_ADD_NC_U32_E32  5, 12, 5                   ; v5 = hi + 0x7FFF
    R4_V_ADD_NC_U32_E32  5, R_VSRC(7), 5            ; v5 = hi + 0x7FFF + ((hi >> 16) & 1)
    R4_V_AND_B32_E32     5, 13, 5                   ; v5 = bf16_hi << 16

    ; Pack (hi << 16) | lo and store 32-bit pair
    R4_V_OR_B32_E32      4, R_VSRC(4), 5            ; v4 = (bf16_hi << 16) | bf16_lo
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  2, 4, 4, 0                 ; out_bf16[out_byte_off] = v4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
