; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_router_gemv_f32.asm - gfx1250-strict F32 Router GEMV
;
; Computes MoE router logits on GPU (zero host WC BAR0 reads):
; logits[m] = dot(W_f32[m, :], x_f32[:]) for m = 0..M-1 (M=256, K=8192)
;
; Parallelism: 1 Wave32 (32 lanes) per output row m = tgid_x.
; Each iteration processes 128 floats (4 floats/lane via GLOBAL_LOAD_B128
; for both W and x), accumulates with V_FMAC_F32_E32, finishes with
; R4_WAVE32_SUM_F32, and lane 0 stores logits[m].
;
; Kernarg (32B):
; +0x00: u64 out_f32 (f32[M])
; +0x08: u64 W_f32 (f32[M, K])
; +0x10: u64 x_f32 (f32[K])
; +0x18: u32 M (e.g. 256)
; +0x1C: u32 K (multiple of 128, e.g. 8192)
; Launch: block_x = 32, grid_x = M * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row m
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_WAIT_KMCNT      0

    ; Bounds check: m < M
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Advance W_f32 to row m: W += m * K * 4
    R4_S_LSHL_B32        12, 11, R_IMM(2)           ; s12 = K * 4 (bytes/row)
    R4_S_MUL_I32         13, 2, 12                  ; s13 = m * K * 4
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Loop setup: n_iters = K / 128, stride = 512 bytes (128 floats)
    R4_S_LSHR_B32        14, 11, R_IMM(7)           ; s14 = n_iters = K / 128
    R4_S_MOV_B32         15, R_IMM(0)               ; s15 = iter = 0
    R4_S_MOV_B32_LIT     16, 512                    ; s16 = 512B/iter

    R4_V_MOV_B32_E32     1, R_IMM(0)                ; v1 = acc = 0.0f
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane * 16 (b128 byte offset)

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

.k_lp:
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0                 ; v[4:7] = W[m, k..k+3]
    R4_GLOBAL_LOAD_B128  8, 2, 8, 0                 ; v[8:11] = x[k..k+3]
    R4_S_WAIT_LOADCNT    0

    R4_V_FMAC_F32_E32    1, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    1, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    1, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(7), 11

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

.k_done:
    ; Wave32 DPP reduction -> lane 0 stores logits[m]
    R4_WAVE32_SUM_F32    1, 12
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        18, 2, R_IMM(2)            ; s18 = m * 4
    R4_V_MOV_B32_E32     13, 18                     ; v13 = m * 4
    R4_GLOBAL_STORE_B32  13, 1, 4, 0                ; out_f32[m] = v1
.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
