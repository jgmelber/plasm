; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_router_gemv_b8_sk.asm - gfx1250-strict Split-K B=8 F32 Router GEMV
;
; Split-K native B=8 batched MoE router GEMV reading W_f32[m, :] ONCE for all 8 tokens:
; partials[ks, b, m] = dot(W_f32[m, k_start..k_end], x_f32[b, k_start..k_end])
; for m = 0..M-1, ks = 0..split_k-1, b = 0..7
;
; With M = 256, K = 8192, split_k = 8:
; - Launches 256 * 8 = 2,048 Wave32s (saturating all 96 CUs vs 256 waves!)
; - Each wave processes K_slice = K / split_k = 1024 floats (8 iters of 128 floats)
; - Writes partials[ks * (8 * M) + b * M + m] (f32[split_k, 8, M])
; - Followed by k_reduce_splitk(N = 8 * M = 2048, split_k = 8) -> router_logits[8, M]
;
; Kernarg (40B):
; +0x00: u64 partials_f32 (f32[split_k, 8, M])
; +0x08: u64 W_f32 (f32[M, K])
; +0x10: u64 x_f32 (f32[8, K])
; +0x18: u32 M (e.g. 256)
; +0x1C: u32 K (multiple of 128 * split_k, e.g. 8192)
; +0x20: u32 split_k (power of 2: 1, 2, 4, 8, 16, ...)
; +0x24: u32 _pad
; Launch: block_x = 32, grid_x = M * split_k * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=partials, s[6:7]=W, s[8:9]=x[0], s10=M, s11=K
    R4_S_LOAD_B32        12, 0, 32                  ; s12=split_k
    R4_S_WAIT_KMCNT      0

    ; Compute sk_shift = log2(split_k) into s17; decompose tgid -> (m = s2, ks = s3)
    R4_S_MOV_B32         17, R_IMM(0)               ; s17 = sk_shift
    R4_S_MOV_B32         18, 12                     ; s18 = tmp = split_k
.sk_log_lp:
    R4_S_CMP_GE_U32      18, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        18, 18, R_IMM(1)
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      18, 12, R_IMM(1)           ; s18 = split_k - 1
    R4_S_AND_B32         3, 2, 18                   ; s3 = ks = tgid & (split_k - 1)
    R4_S_LSHR_B32        2, 2, 17                   ; s2 = m = tgid >> sk_shift

    ; Bounds check: m < M
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; K_slice = K >> sk_shift; k_start_bytes = (ks * K_slice) * 4; n_iters = K_slice / 128
    R4_S_LSHR_B32        14, 11, 17                 ; s14 = K_slice
    R4_S_MUL_I32         18, 3, 14                  ; s18 = ks * K_slice (floats)
    R4_S_LSHL_B32        18, 18, R_IMM(2)           ; s18 = k_start_bytes = ks * K_slice * 4
    R4_S_LSHR_B32        14, 14, R_IMM(7)           ; s14 = n_iters = K_slice / 128

    ; Row byte stride = K * 4; advance W_f32 to W[m, k_start]: W += m * K * 4 + k_start_bytes
    R4_S_LSHL_B32        12, 11, R_IMM(2)           ; s12 = K * 4 (bytes/row)
    R4_S_MUL_I32         13, 2, 12                  ; s13 = m * K * 4
    R4_S_ADD_CO_U32      13, 13, 18                 ; s13 = m * K * 4 + k_start_bytes
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance x[0] to x[0, k_start] and precompute x[1..7, k_start] in even SGPR pairs s[20:33]
    R4_S_ADD_CO_U32      8, 8, 18                   ; s[8:9] = x[0, k_start]
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 8, 12                  ; s[20:21] = x[1, k_start]
    R4_S_ADD_CO_CI_U32   21, 9, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 12                 ; s[22:23] = x[2, k_start]
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 12                 ; s[24:25] = x[3, k_start]
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 12                 ; s[26:27] = x[4, k_start]
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)
    R4_S_ADD_CO_U32      28, 26, 12                 ; s[28:29] = x[5, k_start]
    R4_S_ADD_CO_CI_U32   29, 27, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 12                 ; s[30:31] = x[6, k_start]
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 12                 ; s[32:33] = x[7, k_start]
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)

    ; Loop setup: stride = 512 bytes (128 floats)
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
    ; 8x Wave32 DPP reduction -> lane 0 stores partials[ks*(8*M) + b*M + m] for b = 0..7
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

    R4_S_LSHL_B32        19, 10, R_IMM(2)           ; s19 = M * 4 (token row stride)
    R4_S_LSHL_B32        18, 19, R_IMM(3)           ; s18 = 8 * M * 4 (split_k slice stride)
    R4_S_MUL_I32         18, 3, 18                  ; s18 = ks * 8 * M * 4
    R4_S_LSHL_B32        14, 2, R_IMM(2)            ; s14 = m * 4
    R4_S_ADD_CO_U32      18, 18, 14                 ; s18 = (ks * 8 * M + m) * 4
    R4_V_MOV_B32_E32     3, 18                      ; v3 = partials[ks, 0, m] byte offset

    R4_GLOBAL_STORE_B32  3, 16, 4, 0                ; partials[ks, 0, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 17, 4, 0                ; partials[ks, 1, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 18, 4, 0                ; partials[ks, 2, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 19, 4, 0                ; partials[ks, 3, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 20, 4, 0                ; partials[ks, 4, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 21, 4, 0                ; partials[ks, 5, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 22, 4, 0                ; partials[ks, 6, m]
    R4_V_ADD_NC_U32_E32  3, 19, 3
    R4_GLOBAL_STORE_B32  3, 23, 4, 0                ; partials[ks, 7, m]
.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
