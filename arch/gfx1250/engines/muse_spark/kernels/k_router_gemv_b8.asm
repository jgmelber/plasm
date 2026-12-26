; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_router_gemv_b8.asm - gfx1250-strict B=8 F32 Router GEMV
;
; Native B=8 batched MoE router GEMV reading W_f32[m, :] ONCE for all 8 tokens:
; logits[b, m] = dot(W_f32[m, :], x_f32[b, :]) for m = 0..M-1, b = 0..7
; Cuts router HBM4 weight traffic by 8x and eliminates 434 dispatches/step.
;
; Parallelism: 1 Wave32 (32 lanes) per output row m = tgid_x, ZERO LDS.
; Each iteration processes 128 floats (4 floats/lane via GLOBAL_LOAD_B128):
; - Loads W[m, k..k+3] into v[4:7] once
; - Loads x[0..3] and x[4..7] via GLOBAL_LOAD_B128 (4-way overlapped)
; - Accumulates into 8 VGPRs v[16:23] for b = 0..7
; - Finishes with 8x R4_WAVE32_SUM_F32; lane 0 stores logits[b*M + m]
;
; Kernarg (32B):
; +0x00: u64 out_f32 (f32[8, M])
; +0x08: u64 W_f32 (f32[M, K])
; +0x10: u64 x_f32 (f32[8, K])
; +0x18: u32 M (e.g. 256)
; +0x1C: u32 K (multiple of 128, e.g. 8192)
; Launch: block_x = 32, grid_x = M * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row m
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W, s[8:9]=x[0], s10=M, s11=K
    R4_S_WAIT_KMCNT      0

    ; Bounds check: m < M
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Row byte stride = K * 4; advance W_f32 to row m: W += m * K * 4
    R4_S_LSHL_B32        12, 11, R_IMM(2)           ; s12 = K * 4 (bytes/row)
    R4_S_MUL_I32         13, 2, 12                  ; s13 = m * K * 4
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Precompute 64-bit base pointers for x[1..7] in even SGPR pairs s[20:33]
    R4_S_ADD_CO_U32      20, 8, 12                  ; s[20:21] = x[1]
    R4_S_ADD_CO_CI_U32   21, 9, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 12                 ; s[22:23] = x[2]
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 12                 ; s[24:25] = x[3]
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 12                 ; s[26:27] = x[4]
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)
    R4_S_ADD_CO_U32      28, 26, 12                 ; s[28:29] = x[5]
    R4_S_ADD_CO_CI_U32   29, 27, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 12                 ; s[30:31] = x[6]
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 12                 ; s[32:33] = x[7]
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)

    ; Loop setup: n_iters = K / 128, stride = 512 bytes (128 floats)
    R4_S_LSHR_B32        14, 11, R_IMM(7)           ; s14 = n_iters = K / 128
    R4_S_MOV_B32         15, R_IMM(0)               ; s15 = iter = 0
    R4_S_MOV_B32_LIT     16, 512                    ; s16 = 512B/iter

    ; Zero 8 accumulators v[16:23] for b = 0..7
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_MOV_B32_E32     17, R_IMM(0)
    R4_V_MOV_B32_E32     18, R_IMM(0)
    R4_V_MOV_B32_E32     19, R_IMM(0)
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_V_MOV_B32_E32     22, R_IMM(0)
    R4_V_MOV_B32_E32     23, R_IMM(0)

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane * 16 (shared b128 byte offset)

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

.k_lp:
    ; Load W[m, k..k+3] once + first 4 tokens x[0..3]
    R4_GLOBAL_LOAD_B128  4,  2, 6,  0               ; v[4:7] = W[m, k..k+3]
    R4_GLOBAL_LOAD_B128  8,  2, 8,  0               ; v[8:11] = x[0, k..k+3]
    R4_GLOBAL_LOAD_B128  12, 2, 20, 0               ; v[12:15] = x[1, k..k+3]
    R4_GLOBAL_LOAD_B128  24, 2, 22, 0               ; v[24:27] = x[2, k..k+3]
    R4_GLOBAL_LOAD_B128  28, 2, 24, 0               ; v[28:31] = x[3, k..k+3]
    R4_S_WAIT_LOADCNT    0

    ; Accumulate b = 0..3
    R4_V_FMAC_F32_E32    16, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    16, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    16, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    16, R_VSRC(7), 11

    R4_V_FMAC_F32_E32    17, R_VSRC(4), 12
    R4_V_FMAC_F32_E32    17, R_VSRC(5), 13
    R4_V_FMAC_F32_E32    17, R_VSRC(6), 14
    R4_V_FMAC_F32_E32    17, R_VSRC(7), 15

    R4_V_FMAC_F32_E32    18, R_VSRC(4), 24
    R4_V_FMAC_F32_E32    18, R_VSRC(5), 25
    R4_V_FMAC_F32_E32    18, R_VSRC(6), 26
    R4_V_FMAC_F32_E32    18, R_VSRC(7), 27

    R4_V_FMAC_F32_E32    19, R_VSRC(4), 28
    R4_V_FMAC_F32_E32    19, R_VSRC(5), 29
    R4_V_FMAC_F32_E32    19, R_VSRC(6), 30
    R4_V_FMAC_F32_E32    19, R_VSRC(7), 31

    ; Load remaining 4 tokens x[4..7] while W stays live in v[4:7]
    R4_GLOBAL_LOAD_B128  8,  2, 26, 0               ; v[8:11] = x[4, k..k+3]
    R4_GLOBAL_LOAD_B128  12, 2, 28, 0               ; v[12:15] = x[5, k..k+3]
    R4_GLOBAL_LOAD_B128  24, 2, 30, 0               ; v[24:27] = x[6, k..k+3]
    R4_GLOBAL_LOAD_B128  28, 2, 32, 0               ; v[28:31] = x[7, k..k+3]
    R4_S_WAIT_LOADCNT    0

    ; Accumulate b = 4..7
    R4_V_FMAC_F32_E32    20, R_VSRC(4), 8
    R4_V_FMAC_F32_E32    20, R_VSRC(5), 9
    R4_V_FMAC_F32_E32    20, R_VSRC(6), 10
    R4_V_FMAC_F32_E32    20, R_VSRC(7), 11

    R4_V_FMAC_F32_E32    21, R_VSRC(4), 12
    R4_V_FMAC_F32_E32    21, R_VSRC(5), 13
    R4_V_FMAC_F32_E32    21, R_VSRC(6), 14
    R4_V_FMAC_F32_E32    21, R_VSRC(7), 15

    R4_V_FMAC_F32_E32    22, R_VSRC(4), 24
    R4_V_FMAC_F32_E32    22, R_VSRC(5), 25
    R4_V_FMAC_F32_E32    22, R_VSRC(6), 26
    R4_V_FMAC_F32_E32    22, R_VSRC(7), 27

    R4_V_FMAC_F32_E32    23, R_VSRC(4), 28
    R4_V_FMAC_F32_E32    23, R_VSRC(5), 29
    R4_V_FMAC_F32_E32    23, R_VSRC(6), 30
    R4_V_FMAC_F32_E32    23, R_VSRC(7), 31

    ; Advance shared byte offset v2 += 512 (advances W and all 8 x[b] simultaneously)
    R4_V_ADD_NC_U32_E32  2, 16, 2
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .k_lp

.k_done:
    ; 8x Wave32 DPP reduction -> lane 0 stores logits[b*M + m] for b = 0..7
    R4_WAVE32_SUM_F32    16, 1
    R4_WAVE32_SUM_F32    17, 1
    R4_WAVE32_SUM_F32    18, 1
    R4_WAVE32_SUM_F32    19, 1
    R4_WAVE32_SUM_F32    20, 1
    R4_WAVE32_SUM_F32    21, 1
    R4_WAVE32_SUM_F32    22, 1
    R4_WAVE32_SUM_F32    23, 1

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_LSHL_B32        18, 2, R_IMM(2)            ; s18 = m * 4
    R4_S_LSHL_B32        19, 10, R_IMM(2)           ; s19 = M * 4 (output row stride)
    R4_V_MOV_B32_E32     3, 18                      ; v3 = 0*M*4 + m*4

    R4_GLOBAL_STORE_B32  3, 16, 4, 0                ; out[0, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 17, 4, 0                ; out[1, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 18, 4, 0                ; out[2, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 19, 4, 0                ; out[3, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 20, 4, 0                ; out[4, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 21, 4, 0                ; out[5, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 22, 4, 0                ; out[6, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 23, 4, 0                ; out[7, m]
.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
