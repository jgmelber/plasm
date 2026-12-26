; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/tools/k_wmma_probe.asm - gfx1250-strict Native WMMA Encoding Probe
;
; Verifies assembly & llvm-objdump --mcpu=gfx1250-strict decoding of:
; - v_wmma_scale_f32_16x16x128_f8f6f4 (MXFP4 / NVFP4)
; - v_wmma_f32_16x16x32_bf16 (BF16)
; - v_wmma_f32_16x16x64_fp8_fp8 (FP8)
; ============================================================================

bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 8, 0, 32, 0, 0x80
times (256 - 64) db 0

    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 0, 8, 16, 0, 24, 25
    G1250_V_WMMA_F32_16X16X32_BF16       0, 8, 16, 0
    G1250_V_WMMA_F32_16X16X64_FP8        0, 8, 16, 0
    R4_S_ENDPGM
