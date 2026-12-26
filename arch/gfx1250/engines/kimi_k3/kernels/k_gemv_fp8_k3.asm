; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_gemv_fp8_k3.asm - gfx1250-strict Per-Channel AttnFP8 GEMV
;
; Computes y[m] = scale[m] * dot(dequant_fp8_e4m3(W[m, :]), x[:]) for m = 0..M-1.
; Matches amd/Kimi-K3-Quark-MXFP4-AttnFP8 *self_attn* quantization:
;   - W_fp8: [M, K] F8_E4M3FN (OCP E4M3: 1 sign, 4 exp bias 7, 3 mantissa)
;   - S_f32: [M] float32 per-output-channel weight_scale
;   - x_f32: [K] float32
;
; Exact OCP FP8 E4M3FN -> F32 decode (normal + subnormal + zero, 0 LUT):
;   sign = (b & 0x80) << 24
;   exp4 = (b >> 3) & 0xF
;   man3 = b & 7
;   If exp4 != 0: f32 = sign | ((exp4 + 120) << 23) | (man3 << 20)
;   If exp4 == 0: f32 = (sign ? -1 : 1) * float(man3) * 2^-9  (0x3B000000 = 2^-9)
;
; Parallelism: 1 Wave32 (32 lanes) per output row m = tgid_x.
; Processes 128 K-elements/iter (4 FP8 bytes = 1 u32 + 4 F32 inputs = b128 per lane).
;
; Kernarg (40B):
;   +0x00: u64 y_out (f32[M])
;   +0x08: u64 W_fp8 (u8[M, K])
;   +0x10: u64 S_f32 (f32[M])
;   +0x18: u64 x_f32 (f32[K])
;   +0x20: u32 M
;   +0x24: u32 K (multiple of 128)
; Launch: block_x = 32, grid_x = M * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row m
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=S, s[10:11]=x
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M, s13=K
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Advance W_fp8 by m * K
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Loop counters
    R4_S_LSHR_B32        14, 13, R_IMM(7)           ; n_iters = K / 128
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 128                    ; W stride = 128 B
    R4_S_MOV_B32_LIT     17, 512                    ; x stride = 128 * 4 = 512 B
    R4_S_MOV_B32_LIT     18, 120                    ; E4M3 -> F32 exp bias diff (127 - 7)
    R4_S_MOV_B32_LIT     19, 0x3B000000             ; 2^-9 (subnormal scale)
    R4_S_MOV_B32_LIT     20, 0x80                   ; FP8 sign bit mask

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = acc = 0.0f
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = lane * 4 (W u32 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = lane * 16 (x b128 offset)

%macro DECODE_E4M3_FMAC 3 ; %1=packed_vreg, %2=shift, %3=x_vreg
    R4_V_LSHRREV_B32_E32 12, R_IMM(%2), %1
    R4_V_AND_B32_E32     13, 20, 12                 ; sign bit (s20 = 0x80)
    R4_V_LSHLREV_B32_E32 13, R_IMM(24), 13          ; v13 = sign << 24
    R4_V_LSHRREV_B32_E32 14, R_IMM(3), 12
    R4_V_AND_B32_E32     14, R_IMM(15), 14          ; v14 = exp4
    R4_V_AND_B32_E32     15, R_IMM(7), 12           ; v15 = man3
    ; Normal path: ((exp4 + 120) << 23) | (man3 << 20)
    R4_V_ADD_NC_U32_E32  16, 18, 14
    R4_V_LSHLREV_B32_E32 16, R_IMM(23), 16
    R4_V_LSHLREV_B32_E32 17, R_IMM(20), 15
    R4_V_OR_B32_E32      16, R_VSRC(16), 17         ; v16 = normal mag
    ; Subnormal path: float(man3) * 2^-9
    R4_V_CVT_F32_U32_E32 17, R_VSRC(15)
    R4_V_MUL_F32_E32     17, 19, 17                 ; v17 = subnormal mag
    ; Select: vcc = (exp4 != 0)
    R4_V_CMP_NE_U32_E32  R_IMM(0), 14
    R4_V_CNDMASK_B32_E32 16, R_VSRC(17), 16         ; v16 = (exp4!=0 ? normal : subnormal)
    R4_V_OR_B32_E32      16, R_VSRC(16), 13         ; apply sign
    R4_V_FMAC_F32_E32    1, R_VSRC(16), %3
%endmacro

.k_lp:
    R4_GLOBAL_LOAD_B32   5, 2, 6, 0                 ; v5 = 4 x FP8 bytes
    R4_GLOBAL_LOAD_B128  8, 3, 10, 0                ; v[8:11] = 4 x F32 inputs
    R4_S_WAIT_LOADCNT    0

    DECODE_E4M3_FMAC     5, 0,  8
    DECODE_E4M3_FMAC     5, 8,  9
    DECODE_E4M3_FMAC     5, 16, 10
    DECODE_E4M3_FMAC     5, 24, 11

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 17
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

    ; Reduce across Wave32
    R4_WAVE32_SUM_F32    1, 6

    ; Lane 0 multiplies by S_f32[m] and stores y[m]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        15, 2, R_IMM(2)            ; m * 4
    R4_V_MOV_B32_E32     2, 15
    R4_GLOBAL_LOAD_B32   3, 2, 8, 0                 ; v3 = S_f32[m]
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     1, R_VSRC(1), 3
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
.done:
    R4_S_ENDPGM
