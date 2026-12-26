; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kernels/k_cb_quant_mxfp8_bf16_ergo.asm
; Ergo serve: MXFP8 quantization of the normed MoE input (A8W4 expert path).
;
;   x_bf16 [M, 8192] bf16  ->  xq [M, 8192] e4m3 (OCP fn) + xs [M, 256] e8m0
;
; One e8m0 scale per 32-column block, the rule of tep4 ergo_ag_consume_mx /
; moe_gemm.py RELU2_MX_OUT (the vLLM Ergo rule):
;   v = f32(bf16); amax = max |v| over the block
;   u = bits(amax * f32(1/448)); e = (u >> 23) & 255
;   e += ((u & 0x7fffff) != 0 && e < 254); e = max(e, 1)
;   q = e4m3_rne(v * 2^(127 - e))       (|v * 2^(127-e)| <= 448: never saturates)
; The instruction sequence (v_max3_num_f32 on |x|, v_mul_f32 by 0x3b124925,
; v_cvt_scalef32_pk8_fp8_f32 with scale 1.0) is the one the Triton compile of
; ergo_ag_consume_mx emits, so the codes match the tep4 expert-up input exactly.
;
; Kernarg (32 B):
;   +0x00 u64 xq_out   (u8 [M, 8192])
;   +0x08 u64 xs_out   (u8 [M, 256])
;   +0x10 u64 x_bf16   (bf16 [M, 8192])
;   +0x18 u32 M
;   +0x1C u32 _pad
; Launch: block_x = 256, grid_x = M * 256 (one workgroup a row; thread t owns
; scale block t = columns [32 t, 32 t + 32)), lds_bytes = 0, 80 VGPRs.
;
; Registers: v0 tid, v1 tid*64 (bf16 row offset), v2 tid*32 (fp8 row offset),
; v[4:19] 32 packed bf16, v[20:51] f32, v52 amax, v53 u, v54 mant, v55 e,
; v56 2^(127-e), v[58:65] 32 e4m3 codes.
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f

GFX1250_KERNEL_DESC 256, 32, 0, 80, 0, 0x80
times (256 - 64) db 0

    ; Triton prologue (WAVE_MODE bits 25 and 23 as ergo_ag_consume_mx sets them)
    G1250_S_SETREG_IMM32_B32 HWREG(1, 25, 1), 0x1
    G1250_S_SETREG_IMM32_B32 HWREG(1, 23, 1), 0x1

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5] xq, s[6:7] xs, s[8:9] x, s10 M
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_V_LSHLREV_B32_E32 1, R_IMM(6), 0             ; v1 = tid * 64
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
    ; s[12:13] = x + row * 16384
    R4_S_LSHL_B32        14, 2, R_IMM(14)
    R4_S_LSHR_B32        15, 2, R_IMM(18)
    R4_S_ADD_CO_U32      12, 8, 14
    R4_S_ADD_CO_CI_U32   13, 9, 15
    ; s[16:17] = xq + row * 8192
    R4_S_LSHL_B32        14, 2, R_IMM(13)
    R4_S_LSHR_B32        15, 2, R_IMM(19)
    R4_S_ADD_CO_U32      16, 4, 14
    R4_S_ADD_CO_CI_U32   17, 5, 15
    ; s[18:19] = xs + row * 256
    R4_S_LSHL_B32        14, 2, R_IMM(8)
    R4_S_LSHR_B32        15, 2, R_IMM(24)
    R4_S_ADD_CO_U32      18, 6, 14
    R4_S_ADD_CO_CI_U32   19, 7, 15

    WAIT_VA_VDST                                    ; v1 / v2 (VALU) -> VMEM address
    R4_GLOBAL_LOAD_B128  4,  1, 12, 0
    R4_GLOBAL_LOAD_B128  8,  1, 12, 16
    R4_GLOBAL_LOAD_B128  12, 1, 12, 32
    R4_GLOBAL_LOAD_B128  16, 1, 12, 48
    R4_S_WAIT_LOADCNT    0

    ; bf16 -> f32: packed dword j (columns 2j, 2j+1) -> v[20+2j] (lo), v[21+2j] (hi)
    %assign _j 0
    %rep 16
    G1250_V_LSHLREV_B32_E32 (20 + 2*_j), R_IMM(16), (4 + _j)
    G1250_V_AND_B32_E32     (21 + 2*_j), S_LIT32, (4 + _j), 0xffff0000
    %assign _j _j + 1
    %endrep

    ; amax = max |v| over the 32 columns
    G1250_V_MAX3_NUM_F32 52, R_VSRC(20), R_VSRC(21), R_VSRC(22), V3_ABS(7)
    %assign _i 23
    %rep 14
    G1250_V_MAX3_NUM_F32 52, R_VSRC(52), R_VSRC(_i), R_VSRC(_i + 1), V3_ABS(6)
    %assign _i _i + 2
    %endrep
    G1250_V_MAX_NUM_F32_E64 52, R_VSRC(52), R_VSRC(51), R_IMM(0), V3_ABS(2)

    ; e8m0 exponent (ceil_pow2(amax / 448), code >= 1) and 2^(127 - e)
    G1250_V_MUL_F32_E32  53, S_LIT32, 52, 0x3b124925
    G1250_V_AND_B32_E32  54, S_LIT32, 53, 0x7fffff
    G1250_V_BFE_U32      55, R_VSRC(53), R_IMM(23), R_IMM(8)
    G1250_V_CMP_NE_U32_E32 R_IMM(0), 54                         ; vcc = mant != 0
    G1250_V_CMP_GT_U32_E64 20, S_LIT32, R_VSRC(55), R_IMM(0), 0, 0xfe   ; s20 = e < 254
    G1250_S_AND_B32      S_VCC_LO, S_VCC_LO, 20
    G1250_V_ADD_CO_CI_U32_E64 55, S_NULL, R_IMM(0), R_VSRC(55), S_VCC_LO
    G1250_V_MAX_U32_E32  55, R_IMM(1), 55
    G1250_V_LSHLREV_B32_E32 56, R_IMM(23), 55
    G1250_V_SUB_NC_U32_E32 56, S_LIT32, 56, 0x7f000000          ; (254 - e) << 23

    %assign _i 0
    %rep 32
    G1250_V_MUL_F32_E32  (20 + _i), R_VSRC(56), (20 + _i)
    %assign _i _i + 1
    %endrep

    %assign _k 0
    %rep 4
    G1250_V_CVT_SCALEF32_PK8_FP8_F32 (58 + 2*_k), R_VSRC(20 + 8*_k), R_F1, R_IMM(0)
    %assign _k _k + 1
    %endrep

    WAIT_VA_VDST                                    ; v[58:65], v55 (VALU) -> VMEM store data
    G1250_GLOBAL_STORE_B128 2, 58, 16, 0
    G1250_GLOBAL_STORE_B128 2, 62, 16, 16
    G1250_GLOBAL_STORE_B8   0, 55, 18, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; 16 KB instruction-prefetch guard
    times 4096 dd 0xBF800000
