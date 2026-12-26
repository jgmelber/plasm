; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_hc_pre_proj.asm - gfx1250-strict
;   Fused Unweighted RMSNorm(streams[16384]) + BF16 GEMV hc_proj[24]
;
; Mathematically exact factorization:
;   hc_proj[n] = dot(fn[n, :], streams[:] * inv_rms)
;              = dot(fn[n, :], streams[:]) * rsqrt(mean(streams^2) + eps)
; Eliminates 90 standalone unweighted RMSNorm dispatches & barriers per token!
;
; Kernarg (32B):
;   +0x00: u64 y_out    (f32[N], N=24)
;   +0x08: u64 x_in     (f32[K], K=16384, streams)
;   +0x10: u64 W_bf16   (bf16[N, K])
;   +0x18: u32 N        (24)
;   +0x1C: u32 K        (multiple of 2048, e.g. 16384)
; Launch: block_x = 256, grid_x = N * 256, lds_bytes = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 64, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row n
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=W, s10=N, s11=K
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    ; W += n * K * 2
    R4_S_LSHL_B32        12, 11, R_IMM(1)
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHR_B32        14, 11, R_IMM(11)          ; n_iters = K / 2048
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 4096                   ; W stride = 2048 * 2 B
    R4_S_MOV_B32_LIT     17, 8192                   ; x stride = 2048 * 4 B
    R4_S_MOV_B32_LIT     18, 0xFFFF0000

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (W B128)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32 (x B128)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = dot acc
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; v21 = sum_sq acc

.k_lp:
    R4_GLOBAL_LOAD_B128  4,  1, 8, 0                ; W (8 BF16)
    R4_GLOBAL_LOAD_B128  8,  2, 6, 0                ; x[0..3]
    R4_GLOBAL_LOAD_B128  12, 2, 6, 16               ; x[4..7]
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), (4 + _j)
    R4_V_AND_B32_E32     17, 18, (4 + _j)
    R4_V_FMAC_F32_E32    3,  R_VSRC(16), (8 + _j * 2)
    R4_V_FMAC_F32_E32    3,  R_VSRC(17), (9 + _j * 2)
    R4_V_FMAC_F32_E32    21, R_VSRC(8 + _j * 2), (8 + _j * 2)
    R4_V_FMAC_F32_E32    21, R_VSRC(9 + _j * 2), (9 + _j * 2)
    %assign _j _j + 1
    %endrep

    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

    ; Reduce both v3 (dot) and v21 (sum_sq) across 8 waves via LDS[0..31] and LDS[32..63]
    R4_WAVE32_SUM_F32    3,  16
    R4_WAVE32_SUM_F32    21, 16
    R4_V_AND_B32_E32     18, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 19, R_IMM(5), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 18
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 19
    R4_DS_STORE_B32      20, 3,  0
    R4_DS_STORE_B32      20, 21, 32
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Thread 0 sums 8 waves for dot and sum_sq, computes dot * rsqrt(sum_sq/K + 1e-5f)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     1, R_IMM(0)
    ; Load 8 dot partials -> v[4..11]
    %assign _w 0
    %rep 8
    R4_DS_LOAD_B32       (4 + _w), 1, (_w * 4)
    %assign _w _w + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     8, R_VSRC(8), 10
    R4_V_ADD_F32_E32     3, R_VSRC(4), 8            ; v3 = total dot

    ; Load 8 sum_sq partials -> v[4..11]
    %assign _w 0
    %rep 8
    R4_DS_LOAD_B32       (4 + _w), 1, (32 + _w * 4)
    %assign _w _w + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4, R_VSRC(4), 6
    R4_V_ADD_F32_E32     8, R_VSRC(8), 10
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8            ; v4 = total sum_sq

    R4_V_CVT_F32_U32_E32 5, 11                      ; (float)K
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 5            ; mean(x^2)
    R4_S_MOV_B32_LIT     22, 0x3727C5AC             ; rms_norm_eps = 1e-5f
    R4_V_ADD_F32_E32     4, 22, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)               ; inv_rms
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4            ; hc_proj[n] = dot * inv_rms

    R4_S_LSHL_B32        13, 2, R_IMM(2)
    R4_V_MOV_B32_E32     1, 13
    R4_GLOBAL_STORE_B32  1, 3, 4, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
