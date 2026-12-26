; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; k_cb_ergo_norm_add_bf16_rows.asm
; gfx1250 row-batched RMSNorm + add into a BF16 accumulator (dim = 8192):
;   acc[row, i] = bf16_rne(f32(acc[row, i]) + x[row, i] * rsqrt(mean(x[row]^2) + 1e-12) * scale[i] * w)
; with acc and x BF16. Ergo token-parallel shared expert: x = this GPU's full shared-expert output rows,
; acc = the same rows of its routed BF16 partials (cb_p2p_a), so the one all-reduce sums both.
;
; Thread t of a row owns elements 4t + 1024 i, i = 0..7 (BF16 b64 at 8t + 2048 i, F32 b128 at
; 16t + 4096 i), the same split as k_cb_ergo_blend_norm_rows.
;
; Kernarg (32 B):
;   +0x00: u64 acc_bf16  (bf16[M, dim], in/out)
;   +0x08: u64 x_bf16    (bf16[M, dim])
;   +0x10: u64 scale_f32 (f32[dim])
;   +0x18: f32 weight_f32
;   +0x1C: u32 dim       (8192)
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 112
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f
%define WAIT_VA_SDST    G1250_S_WAIT_ALU 0xf19f

; 112 VGPRs -> granule (7 - 1) = 6
G1250_KERNEL_DESC_FULL 32, 0, 32, 0xe00f0006, 0x00000084, 0x00000010, 0x0408, 0x0000

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=acc, s[6:7]=x, s[8:9]=scale, s10=w_f32, s11=dim
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LSHL_B32        3, 2, R_IMM(14)            ; row * 16384 (bf16 row)
    R4_S_ADD_CO_U32      4, 4, 3
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 3
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (f32 b128 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8  (bf16 b64 off)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = 0
    WAIT_VA_VDST

    ; x (bf16) -> v[16:31], acc (bf16) -> v[32:47]: 16 loads in flight
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B64   (16 + 2*_i), 2, 6, (2048 * _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B64   (32 + 2*_i), 2, 4, (2048 * _i)
    %assign _i _i + 1
    %endrep

    ; x -> f32 v[48:79] (element 4i+j in v[48 + 4i + j]); sum of squares in v4
    R4_S_WAIT_LOADCNT    8
    %assign _i 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (48 + 4*_i),     R_IMM(16), (16 + 2*_i)
    R4_V_LSHRREV_B32_E32 (49 + 4*_i),     R_IMM(16), (16 + 2*_i)
    R4_V_LSHLREV_B32_E32 (50 + 4*_i),     R_IMM(16), (17 + 2*_i)
    R4_V_LSHRREV_B32_E32 (51 + 4*_i),     R_IMM(16), (17 + 2*_i)
    R4_V_LSHLREV_B32_E32 (49 + 4*_i),     R_IMM(16), (49 + 4*_i)
    R4_V_LSHLREV_B32_E32 (51 + 4*_i),     R_IMM(16), (51 + 4*_i)
    %assign _i _i + 1
    %endrep
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _j 0
    %rep 32
    R4_V_FMAC_F32_E32    4, R_VSRC(48 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep

    ; 1-barrier reduction -> s21 = inv_rms * weight_f32
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st
    WAIT_VA_VDST
    R4_DS_STORE_B32      12, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
    R4_DS_LOAD_B32       4,  13, 0
    R4_DS_LOAD_B32       5,  13, 4
    R4_DS_LOAD_B32       6,  13, 8
    R4_DS_LOAD_B32       7,  13, 12
    R4_DS_LOAD_B32       8,  13, 16
    R4_DS_LOAD_B32       9,  13, 20
    R4_DS_LOAD_B32       10, 13, 24
    R4_DS_LOAD_B32       11, 13, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  6
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_MUL_F32_LIT     4,  0x39000000, 4          ; / 8192
    R4_V_ADD_F32_LIT     4,  0x2B8CBCCC, 4          ; + 1e-12
    R4_V_RSQ_F32_E32     4,  R_VSRC(4)
    R4_V_MUL_F32_E32     4,  10, 4                  ; inv_rms * weight_f32
    R4_V_READFIRSTLANE_B32 21, 4
    WAIT_VA_SDST

    ; acc += x * s21 * scale, scale double-buffered in v[80:83] / v[84:87]; acc f32 in v[88:91];
    ; packed BF16 out of chunk i in v[96 + 2i : 97 + 2i] (one pair a chunk: no store/VALU reuse hazard)
    R4_GLOBAL_LOAD_B128  80, 1, 8, 0
    %assign _i 0
    %rep 8
    %assign _cur (80 + 4 * (_i & 1))
    %assign _nxt (80 + 4 * ((_i + 1) & 1))
    %if _i < 7
    R4_GLOBAL_LOAD_B128  _nxt, 1, 8, (4096 * (_i + 1))
    R4_S_WAIT_LOADCNT    1
    %else
    R4_S_WAIT_LOADCNT    0
    %endif
    R4_V_LSHLREV_B32_E32 88, R_IMM(16), (32 + 2*_i)
    R4_V_LSHRREV_B32_E32 89, R_IMM(16), (32 + 2*_i)
    R4_V_LSHLREV_B32_E32 90, R_IMM(16), (33 + 2*_i)
    R4_V_LSHRREV_B32_E32 91, R_IMM(16), (33 + 2*_i)
    R4_V_LSHLREV_B32_E32 89, R_IMM(16), 89
    R4_V_LSHLREV_B32_E32 91, R_IMM(16), 91
    %assign _j 0
    %rep 4
    R4_V_MUL_F32_E32     (48 + 4*_i + _j), 21, (48 + 4*_i + _j)
    R4_V_FMAC_F32_E32    (88 + _j), R_VSRC(48 + 4*_i + _j), (_cur + _j)
    %assign _j _j + 1
    %endrep
    G1250_V_CVT_PK_BF16_F32 (96 + 2*_i),     R_VSRC(88), R_VSRC(89)
    G1250_V_CVT_PK_BF16_F32 (96 + 2*_i + 1), R_VSRC(90), R_VSRC(91)
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B64  2, (96 + 2*_i), 4, (2048 * _i)
    %assign _i _i + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; 16 KB instruction-prefetch guard
    times 4096 dd 0xBF800000
