; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_gemv_mxfp8.asm - gfx1250 OCP MXFP8 (F8_E4M3 + E8M0) GEMV
;
; Computes y[m] = dot(dequant_mxfp8(W[m, :]), x[:]) for m = 0..M-1.
; Optional accumulate mode (flags & 1): y[m] += dot.
;
; OCP MXFP8 layout (Quark / MiniMax M3.1):
;   - W_fp8:  [M, K] F8_E4M3FN (1 byte per weight)
;   - S_e8m0: [M, K/32] uint8 (scale_f32 = (u32)e8m0 << 23)
;   - x:      [K] activation dtype
;
; Kernarg (48B):
;   +0x00: u64 y_out  (act[M])
;   +0x08: u64 W_fp8  (u8[M, K])
;   +0x10: u64 S_e8m0 (u8[M, K/32])
;   +0x18: u64 x      (act[K])
;   +0x20: u32 M
;   +0x24: u32 K (multiple of 128: 6144, 1536, 1024, 384)
;   +0x28: u32 flags (bit 0: accumulate into y_out)
;   +0x2C: u32 _pad
; Launch: block_x = 32, grid_x = M * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"

%define MX_BITS 8
%include "kernels/mx_dot.inc"
GFX1250_KERNEL_DESC 256, 48, 0, MX_VGPRS, 0, 0x80
times (256 - 64) db 0

    MM_ROW_ID
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=S, s[10:11]=x
    R4_S_LOAD_B128       12, 0, 32                  ; s12=M, s13=K, s14=flags
    R4_S_WAIT_KMCNT      0

    MX_GROUP_ROW
    MM_ADVANCE MM_ROW_BYTES, 4, 10

    ; Advance W by m * K and S by m * (K/32)
    R4_S_MUL_I32         16, 2, 13
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHR_B32        15, 13, R_IMM(5)           ; K/32
    R4_S_MUL_I32         16, 2, 15
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    MX_DOT

    ; Lane 0 stores (or accumulates) y[m]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        17, 2, R_IMM(ACT_SHIFT)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_AND_B32         18, 14, R_IMM(1)
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_only
    ACT_LOAD 3, 2, 4, 0
    R4_S_WAIT_LOADCNT 0
    ACT_WIDEN 3
    R4_V_ADD_F32_E32     1, R_VSRC(1), 3
.store_only:
    ACT_STORE 2, 1, 4, 0
.done:
    R4_S_ENDPGM
