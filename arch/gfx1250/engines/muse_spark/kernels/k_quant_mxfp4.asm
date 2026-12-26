; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_quant_mxfp4.asm - gfx1250-strict Dynamic FP32 -> OCP MXFP4
;
; Quantizes F32 activations x[0..N-1] into OCP MXFP4 (Quark layout):
; - out_fp4: u8[N/2] (2 x E2M1 nibbles/byte, low nibble = even elem)
; - out_scale: u8[N/32] (E8M0 unsigned exponent per 32-element block)
;
; 1 Wave32 (32 lanes) = 1 MXFP4 block of 32 elements; 4 Wave32s/WG (block_x=128):
; - Each Wave32 computes Wave32 max-abs via 5-step DS_BPERMUTE XOR tree
; - Computes OCP E8M0 shared exponent: e8m0 = clamp(exp(max_abs) - 2, 1, 253)
; - Scales each lane by exact power-of-2 inv_scale = (254 - e8m0) << 23
; - Branchless nearest-E2M1 quantize ({0, 0.5, 1, 1.5, 2, 3, 4, 6} + sign)
; - Packs 8 lanes (4 bytes) via 3-step DS_BPERMUTE -> lanes 0,8,16,24 store 16B
; - 4 Wave32 e8m0 bytes packed via 16B LDS -> thread 0 writes 4B via STORE_B32
;
; Kernarg (32B):
; +0x00: u64 out_fp4 (u8[N/2])
; +0x08: u64 out_scale (u8[N/32])
; +0x10: u64 x_f32 (f32[N])
; +0x18: u32 N (multiple of 128, e.g. 4096, 8192, B*4096)
; +0x1C: u32 _pad
; Launch: block_x = 128, grid_x = N, lds_bytes = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 16, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (1 WG = 128 elems = 4 MXFP4 blocks)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_fp4, s[6:7]=out_scale, s[8:9]=x_f32, s10=N, s11=_pad
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tgid * 128 < N
    R4_S_LSHL_B32        12, 2, R_IMM(7)            ; s12 = tgid * 128
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Decompose tid (0..127) -> lane (0..31) and wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id (0..3)

    ; Load x[tgid * 128 + tid]
    R4_S_LSHL_B32        13, 12, R_IMM(2)           ; s13 = tgid * 512 (F32 byte offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = tid * 4
    R4_V_ADD_NC_U32_E32  3, 13, 3                   ; v3 = byte offset in x_f32
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B32   3, 3, 8, 0                 ; v3 = x[i]
    R4_S_MOV_B32_LIT     14, 0x7FFFFFFF             ; s14 = abs mask
    R4_S_WAIT_LOADCNT    0

    ; v4 = abs(x[i])
    R4_V_AND_B32_E32     4, 14, 3

    ; 5-step Wave32 XOR bpermute max-abs reduction (all 32 lanes get block max_abs in v4)
    R4_V_XOR_B32_E32     7, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(8), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    ; Compute OCP MXFP4 E8M0 shared exponent:
    ; exp_biased = bits(max_abs) >> 23
    ; e8m0 = clamp(exp_biased, 3, 255) - 2 (in [1, 253])
    ; inv_scale_f32 = (254 - e8m0) << 23 (exact power-of-2 reciprocal)
    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 4           ; v10 = biased exp (0..255)
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 10               ; vcc = (v10 >= 3)
    R4_V_CNDMASK_B32_E32 10, R_VSRC(7), 10          ; v10 = max(v10, 3)
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_SUB_NC_U32_E32  10, R_VSRC(10), 7          ; v10 = e8m0 (1..253)

    R4_S_MOV_B32_LIT     15, 254
    R4_V_SUB_NC_U32_E32  11, 15, 10                 ; v11 = 254 - e8m0 (1..253)
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11          ; v11 = inv_scale_f32

    ; Scale lane's element: v3 = x[i] * inv_scale
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3

    ; Extract sign bit (0 or 8) in v5, magnitude abs(v3) in v4
    R4_V_LSHRREV_B32_E32 5, R_IMM(28), 3
    R4_V_AND_B32_E32     5, R_IMM(8), 5             ; v5 = sign bit in bit 3
    R4_V_AND_B32_E32     4, 14, 3                   ; v4 = |x * inv_scale|

    ; Branchless nearest-E2M1 quantization ({0, 0.5, 1, 1.5, 2, 3, 4, 6})
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = mag code (0..7)

    R4_S_MOV_B32_LIT     16, 0x3E800000             ; 0.25f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x3F400000             ; 0.75f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x3FA00000             ; 1.25f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x3FE00000             ; 1.75f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(4)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x40200000             ; 2.50f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(5)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x40600000             ; 3.50f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(6)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x40A00000             ; 5.00f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(7)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    ; v6 = 4-bit E2M1 nibble (sign | mag)
    R4_V_OR_B32_E32      6, R_VSRC(5), 6

    ; Pack 8 consecutive lanes' nibbles -> 1 u32 in lanes 0, 8, 16, 24:
    ; Step 1: pair (2j, 2j+1) -> byte in even lanes (low nibble = even)
    R4_V_XOR_B32_E32     7, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    ; Step 2: pair (4m, 4m+2) -> u16 in lanes 0,4,8,12,16,20,24,28
    R4_V_XOR_B32_E32     7, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(8), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    ; Step 3: pair (8w, 8w+4) -> u32 in lanes 0, 8, 16, 24
    R4_V_XOR_B32_E32     7, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    ; Lanes 0, 8, 16, 24 write 4 dwords (= 16 bytes packed FP4) per Wave32
    R4_V_AND_B32_E32     7, R_IMM(7), 1             ; lane & 7
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_fp4_st

    ; out_fp4 byte_off = tgid * 64 + wave_id * 16 + (lane >> 3) * 4
    R4_S_LSHL_B32        18, 2, R_IMM(6)            ; s18 = tgid * 64
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 2             ; v7 = wave_id * 16
    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 1             ; v8 = lane >> 3 (0..3)
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8             ; v8 = (lane >> 3) * 4
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 8
    R4_V_ADD_NC_U32_E32  7, 18, 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  7, 6, 4, 0
.skip_fp4_st:
    R4_S_MOV_B32         S_EXEC_LO, 17

    ; Each Wave32's lane 0 writes its E8M0 scale byte to LDS[wave_id * 4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 2             ; wave_id * 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      7, 10, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER

    ; Thread 0 packs the 4 E8M0 bytes into 1 dword and stores to out_scale[tgid * 4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       8,  7, 0                   ; e8m0[0]
    R4_DS_LOAD_B32       9,  7, 4                   ; e8m0[1]
    R4_DS_LOAD_B32       12, 7, 8                   ; e8m0[2]
    R4_DS_LOAD_B32       13, 7, 12                  ; e8m0[3]
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 9,  R_IMM(8),  9
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 12
    R4_V_LSHLREV_B32_E32 13, R_IMM(24), 13
    R4_V_OR_B32_E32      8, R_VSRC(8), 9
    R4_V_OR_B32_E32      8, R_VSRC(8), 12
    R4_V_OR_B32_E32      8, R_VSRC(8), 13
    R4_S_LSHL_B32        18, 2, R_IMM(2)            ; s18 = tgid * 4
    R4_V_MOV_B32_E32     7, 18                      ; v7 = tgid * 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  7, 8, 6, 0                 ; out_scale[tgid*4 .. +3]
.done:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
