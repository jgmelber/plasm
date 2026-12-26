; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_cb_ergo_norm_accum_rows.asm
; Tuned & hazard-fixed gfx1250 row-batched RMSNorm + scaled accumulate (dim = 8192):
;   accum[row, i] += x[row, i] * rsqrt(mean(x[row]^2) + 1e-12) * scale[i] * w
;
; Changes from baseline (static analysis):
;   - CRITICAL FIX: Added 16 KB s_nop instruction-prefetch guard at end of image.
;   - CRITICAL FIX: Added gfx1250 s_wait_alu depctr_va_vdst(0) / depctr_va_sdst(0).
;   - PERF (2-pass -> 1-pass in-register for dim == 8192): holds x[0..31] in v[16:47],
;     issues all 8 global_load_b128 in parallel, eliminates 2nd read of x, 1-barrier
;     wave reduction, and uses G1250_GLOBAL_STORE_B128 instead of 4x B32!
;
; Kernarg (32B, unchanged ABI):
;   +0x00: u64 accum_io   (f32[M, dim])
;   +0x08: u64 x          (f32[M, dim])
;   +0x10: u64 scale_f32  (f32[dim])
;   +0x18: f32 weight_f32
;   +0x1C: u32 dim        (8192)
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 96
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f
%define WAIT_VA_SDST    G1250_S_WAIT_ALU 0xf19f

; Proper gfx1250 16-VGPR granularity: 96 VGPRs -> (6-1)=5 -> rsrc1=0xc00f0005 (5 WGs/CU!)
G1250_KERNEL_DESC_FULL 32, 0, 32, 0xe00f0005, 0x00000084, 0x00000010, 0x0408, 0x0000

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=accum, s[6:7]=x, s[8:9]=scale, s10=w_f32, s11=dim
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LSHL_B32        3, 11, R_IMM(2)
    R4_S_MUL_I32         3, 2, 3
    R4_S_ADD_CO_U32      4, 4, 3
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 3
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = 0
    WAIT_VA_VDST

    ; Parallel load all 8 chunks of x (v[16:47]) and accum (v[48:79])
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (16 + 4*_i), 1, 6, (4096 * _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (48 + 4*_i), 1, 4, (4096 * _i)
    %assign _i _i + 1
    %endrep

    ; Wait for x (8 accum loads stay in flight during sum_sq reduction!)
    R4_S_WAIT_LOADCNT    8
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _j 0
    %rep 32
    R4_V_FMAC_F32_E32    4, R_VSRC(16 + _j), (16 + _j)
    %assign _j _j + 1
    %endrep

    ; 1-barrier reduction -> s21 = inv_rms * weight_f32
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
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
    R4_V_CVT_F32_U32_E32 3,  11
    R4_V_RCP_F32_E32     3,  R_VSRC(3)
    R4_V_MUL_F32_E32     4,  R_VSRC(4),  3
    R4_V_ADD_F32_LIT     4,  0x2B8CBCCC, 4
    R4_V_RSQ_F32_E32     4,  R_VSRC(4)
    R4_V_MUL_F32_E32     4,  10, 4                  ; inv_rms * weight_f32
    R4_V_READFIRSTLANE_B32 21, 4
    WAIT_VA_SDST

    ; Wait for accum, double-buffer scale_f32 in v[80:83] / v[84:87]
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
    %assign _j 0
    %rep 4
    R4_V_MUL_F32_E32     (16 + 4*_i + _j), 21, (16 + 4*_i + _j)
    R4_V_FMAC_F32_E32    (48 + 4*_i + _j), R_VSRC(16 + 4*_i + _j), (_cur + _j)
    %assign _j _j + 1
    %endrep
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B128 1, (48 + 4*_i), 4, (4096 * _i)
    %assign _i _i + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; 16 KB instruction-prefetch guard
    times 4096 dd 0xBF800000
