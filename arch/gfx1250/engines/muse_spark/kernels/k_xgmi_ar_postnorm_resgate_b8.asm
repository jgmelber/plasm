; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_xgmi_ar_postnorm_resgate_b8.asm
; Symmetric 1-Shot 8-GPU XGMI AllReduce + Fused Weightless post_attn_norm
; (eps=1e-8) + Norm-Preserving res_gate_attn (temp=0.3f) for gfx1250
;
; Runs symmetrically on ALL 8 GPUs (g = 0..7) after a single m_xgmi_barrier_all:
; Pass 1: s[b, d] = sum_{g=0..7} p_g[b, d], stored to local tmp_f32[b, d]
; and accumulated into sum_sq = sum_d s[b, d]^2
; -> Wave32 DPP + 32B LDS -> inv_rms = rsqrt(sum_sq / 8192.0f + 1e-8f)
; Pass 2: reload s[b, d] from local tmp_f32 (L1/L2 hot)
; post_attn = s[b, d] * inv_rms
; w = bf16_to_f32(gate_w_bf16[d]) * inv_temp
; beta = sigmoid(w)
; alpha_sq = max(1.0f - beta * beta, 0.001f)
; alpha = alpha_sq * rsqrt(alpha_sq)
; x_io[b, d] = alpha * x_io[b, d] + beta * post_attn
;
; 1 WG per token (block_x = 256 = 8 Wave32s), dim = 8192 (8 iters x 1024 elems).
; Each thread owns 32 floats (8 x GLOBAL_LOAD_B128 across 8192).
;
; Kernarg (112B):
; +0x00: u64 x_io (f32[B, 8192], updated in-place)
; +0x08: u64 tmp_f32 (f32[B, 8192], local HBM4 scratch)
; +0x10: u64 gate_w_bf16 (bf16[8192], learned residual gate weights)
; +0x18: u64 p0 (f32[B, 8192], XGMI P2P partial from GPU 0)
; +0x20: u64 p1 (f32[B, 8192], XGMI P2P partial from GPU 1)
; +0x28: u64 p2 (f32[B, 8192], XGMI P2P partial from GPU 2)
; +0x30: u64 p3 (f32[B, 8192], XGMI P2P partial from GPU 3)
; +0x38: u64 p4 (f32[B, 8192], XGMI P2P partial from GPU 4)
; +0x40: u64 p5 (f32[B, 8192], XGMI P2P partial from GPU 5)
; +0x48: u64 p6 (f32[B, 8192], XGMI P2P partial from GPU 6)
; +0x50: u64 p7 (f32[B, 8192], XGMI P2P partial from GPU 7)
; +0x58: u32 B (batch size, e.g. 1..8)
; +0x5C: f32 inv_temp (1.0 / 0.3 = 3.3333333f = 0x40555555)
; +0x60..+0x6F: 16B pad
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 112, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b (token index 0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x_io, s[6:7]=tmp_f32, s[8:9]=gate_w, s[10:11]=p0
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=p1, s[14:15]=p2, s[16:17]=p3, s[18:19]=p4
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=p5, s[22:23]=p6, s[24:25]=p7, s26=B, s27=inv_temp
    R4_S_WAIT_KMCNT      0

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      2, 26
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Advance per-token F32 buffers by b * 8192 * 4 = b << 15
    R4_S_LSHL_B32        28, 2, R_IMM(15)           ; s28 = b * 32768
    R4_S_ADD_CO_U32      4, 4, 28                   ; x_io += b * 32768
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 28                   ; tmp_f32 += b * 32768
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 28                 ; p0 += b * 32768
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 28                 ; p1 += b * 32768
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 28                 ; p2 += b * 32768
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 28                 ; p3 += b * 32768
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 28                 ; p4 += b * 32768
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 28                 ; p5 += b * 32768
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 28                 ; p6 += b * 32768
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 28                 ; p7 += b * 32768
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)

    ; ------------------------------------------------------------------------
    ; Pass 1: 8-GPU XGMI AllReduce -> tmp_f32 + sum_sq accumulation
    ; 8 iterations x 1024 floats/iter = 8192 floats
    ; ------------------------------------------------------------------------
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 byte offset)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    R4_S_MOV_B32_LIT     29, 4096                   ; s29 = 4096B/iter (1024 F32s)
    R4_S_MOV_B32         30, R_IMM(0)               ; s30 = iter = 0

.p1_lp:
    ; Batch 1: load p0..p3
    R4_GLOBAL_LOAD_B128  4, 1, 10, 0                ; v[4:7] = p0
    R4_GLOBAL_LOAD_B128  8, 1, 12, 0                ; v[8:11] = p1
    R4_GLOBAL_LOAD_B128  12, 1, 14, 0               ; v[12:15] = p2
    R4_GLOBAL_LOAD_B128  16, 1, 16, 0               ; v[16:19] = p3
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_V_ADD_F32_E32     12, R_VSRC(12), 16
    R4_V_ADD_F32_E32     13, R_VSRC(13), 17
    R4_V_ADD_F32_E32     14, R_VSRC(14), 18
    R4_V_ADD_F32_E32     15, R_VSRC(15), 19

    R4_V_ADD_F32_E32     4, R_VSRC(4), 12
    R4_V_ADD_F32_E32     5, R_VSRC(5), 13
    R4_V_ADD_F32_E32     6, R_VSRC(6), 14
    R4_V_ADD_F32_E32     7, R_VSRC(7), 15

    ; Batch 2: load p4..p7
    R4_GLOBAL_LOAD_B128  8, 1, 18, 0                ; v[8:11] = p4
    R4_GLOBAL_LOAD_B128  12, 1, 20, 0               ; v[12:15] = p5
    R4_GLOBAL_LOAD_B128  16, 1, 22, 0               ; v[16:19] = p6
    R4_GLOBAL_LOAD_B128  20, 1, 24, 0               ; v[20:23] = p7
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     8, R_VSRC(8), 12
    R4_V_ADD_F32_E32     9, R_VSRC(9), 13
    R4_V_ADD_F32_E32     10, R_VSRC(10), 14
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15

    R4_V_ADD_F32_E32     16, R_VSRC(16), 20
    R4_V_ADD_F32_E32     17, R_VSRC(17), 21
    R4_V_ADD_F32_E32     18, R_VSRC(18), 22
    R4_V_ADD_F32_E32     19, R_VSRC(19), 23

    R4_V_ADD_F32_E32     8, R_VSRC(8), 16
    R4_V_ADD_F32_E32     9, R_VSRC(9), 17
    R4_V_ADD_F32_E32     10, R_VSRC(10), 18
    R4_V_ADD_F32_E32     11, R_VSRC(11), 19

    ; Combine Batch 1 + Batch 2 -> v[4:7] = s[0..3]
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    ; Store reduced s[0..3] to local tmp_f32 (L1/L2 hot for Pass 2)
    R4_GLOBAL_STORE_B32  1, 4, 6, 0
    R4_GLOBAL_STORE_B32  1, 5, 6, 4
    R4_GLOBAL_STORE_B32  1, 6, 6, 8
    R4_GLOBAL_STORE_B32  1, 7, 6, 12

    ; Accumulate sum_sq += s^2
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    2, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    2, R_VSRC(7), 7

    R4_V_ADD_NC_U32_E32  1, 29, 1                   ; v1 += 4096
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(8)
    R4_S_CBRANCH_SCC1    .p1_lp

    ; ------------------------------------------------------------------------
    ; Reduce sum_sq across Wave32 (DPP) + 8 waves (32B LDS) -> inv_rms
    ; ------------------------------------------------------------------------
    R4_WAVE32_SUM_F32    2, 3
    R4_V_LSHRREV_B32_E32 8, R_IMM(5), 0             ; v8 = wave_id (0..7)
    R4_V_AND_B32_E32     9, R_IMM(31), 0            ; v9 = lane (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 8
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_BARRIER

    ; Every thread sums 8 wave partials from LDS[0..28] -> v2 = total sum_sq
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_DS_LOAD_B32       3, 10, 4
    R4_DS_LOAD_B32       4, 10, 8
    R4_DS_LOAD_B32       5, 10, 12
    R4_DS_LOAD_B32       6, 10, 16
    R4_DS_LOAD_B32       7, 10, 20
    R4_DS_LOAD_B32       8, 10, 24
    R4_DS_LOAD_B32       9, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6

    ; inv_rms = rsqrt(sum_sq / 8192.0f + 1e-8f)
    R4_V_MOV_B32_LIT     3, 0x39000000              ; v3 = 1.0f / 8192.0f
    R4_S_MOV_B32_LIT     32, 0x322BCC77             ; s32 = 1e-8f
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(3), 32 ; v2 = sum_sq/8192 + 1e-8
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms

    ; Ensure all Pass 1 tmp_f32 stores are visible before Pass 2 reloads
    R4_S_WAIT_STORECNT   0

    ; ------------------------------------------------------------------------
    ; Pass 2: post_attn = s * inv_rms + Norm-Preserving Residual Gate on x_io
    ; ------------------------------------------------------------------------
    R4_S_MOV_B32_LIT     31, 0xBFB8AA3B             ; s31 = -log2(e) = -1.44269504f
    R4_S_MOV_B32_LIT     32, 0x3A83126F             ; s32 = 0.001f (alpha_sq clamp min)
    R4_S_MOV_B32_LIT     33, 0xFFFF0000             ; s33 = BF16 hi-half mask
    R4_S_MOV_B32_LIT     34, 2048                   ; s34 = 2048B/iter (1024 BF16s)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; v3 = tid * 8 (BF16 offset)
    R4_S_MOV_B32         30, R_IMM(0)               ; s30 = iter = 0

.p2_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = s[0..3] from tmp_f32
    R4_GLOBAL_LOAD_B128  8, 1, 4, 0                 ; v[8:11] = x_io[0..3]
    R4_GLOBAL_LOAD_B64   12, 3, 8, 0                ; v[12:13] = 4 x gate_w_bf16
    R4_S_WAIT_LOADCNT    0

    ; post_attn = s * inv_rms
    R4_V_MUL_F32_E32     4, R_VSRC(4), 2
    R4_V_MUL_F32_E32     5, R_VSRC(5), 2
    R4_V_MUL_F32_E32     6, R_VSRC(6), 2
    R4_V_MUL_F32_E32     7, R_VSRC(7), 2

    ; Unpack 4 BF16 gate weights -> v[14:17]
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12          ; w0
    R4_V_AND_B32_E32     15, 33, 12                 ; w1
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13          ; w2
    R4_V_AND_B32_E32     17, 33, 13                 ; w3

    ; beta = sigmoid(w * inv_temp)
    R4_V_MUL_F32_E32     14, 27, 14
    R4_V_MUL_F32_E32     15, 27, 15
    R4_V_MUL_F32_E32     16, 27, 16
    R4_V_MUL_F32_E32     17, 27, 17
    R4_V_MUL_F32_E32     14, 31, 14
    R4_V_MUL_F32_E32     15, 31, 15
    R4_V_MUL_F32_E32     16, 31, 16
    R4_V_MUL_F32_E32     17, 31, 17
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_EXP_F32_E32     15, R_VSRC(15)
    R4_V_EXP_F32_E32     16, R_VSRC(16)
    R4_V_EXP_F32_E32     17, R_VSRC(17)
    R4_V_ADD_F32_E32     14, R_F1, 14
    R4_V_ADD_F32_E32     15, R_F1, 15
    R4_V_ADD_F32_E32     16, R_F1, 16
    R4_V_ADD_F32_E32     17, R_F1, 17
    R4_V_RCP_F32_E32     14, R_VSRC(14)             ; v14 = beta0
    R4_V_RCP_F32_E32     15, R_VSRC(15)             ; v15 = beta1
    R4_V_RCP_F32_E32     16, R_VSRC(16)             ; v16 = beta2
    R4_V_RCP_F32_E32     17, R_VSRC(17)             ; v17 = beta3

    ; alpha_sq = max(1.0f - beta^2, 0.001f); alpha = alpha_sq * rsqrt(alpha_sq)
    R4_V_MUL_F32_E32     18, R_VSRC(14), 14
    R4_V_MUL_F32_E32     19, R_VSRC(15), 15
    R4_V_MUL_F32_E32     20, R_VSRC(16), 16
    R4_V_MUL_F32_E32     21, R_VSRC(17), 17
    R4_V_SUB_F32_E32     18, R_F1, 18
    R4_V_SUB_F32_E32     19, R_F1, 19
    R4_V_SUB_F32_E32     20, R_F1, 20
    R4_V_SUB_F32_E32     21, R_F1, 21
    R4_V_MAX_NUM_F32_E32 18, 32, 18
    R4_V_MAX_NUM_F32_E32 19, 32, 19
    R4_V_MAX_NUM_F32_E32 20, 32, 20
    R4_V_MAX_NUM_F32_E32 21, 32, 21
    R4_V_RSQ_F32_E32     22, R_VSRC(18)
    R4_V_MUL_F32_E32     18, R_VSRC(18), 22         ; v18 = alpha0
    R4_V_RSQ_F32_E32     23, R_VSRC(19)
    R4_V_MUL_F32_E32     19, R_VSRC(19), 23         ; v19 = alpha1
    R4_V_RSQ_F32_E32     22, R_VSRC(20)
    R4_V_MUL_F32_E32     20, R_VSRC(20), 22         ; v20 = alpha2
    R4_V_RSQ_F32_E32     23, R_VSRC(21)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 23         ; v21 = alpha3

    ; x_io = alpha * x_io + beta * post_attn
    R4_V_MUL_F32_E32     8, R_VSRC(18), 8
    R4_V_MUL_F32_E32     9, R_VSRC(19), 9
    R4_V_MUL_F32_E32     10, R_VSRC(20), 10
    R4_V_MUL_F32_E32     11, R_VSRC(21), 11
    R4_V_FMAC_F32_E32    8, R_VSRC(14), 4
    R4_V_FMAC_F32_E32    9, R_VSRC(15), 5
    R4_V_FMAC_F32_E32    10, R_VSRC(16), 6
    R4_V_FMAC_F32_E32    11, R_VSRC(17), 7

    R4_GLOBAL_STORE_B32  1, 8, 4, 0
    R4_GLOBAL_STORE_B32  1, 9, 4, 4
    R4_GLOBAL_STORE_B32  1, 10, 4, 8
    R4_GLOBAL_STORE_B32  1, 11, 4, 12

    R4_V_ADD_NC_U32_E32  1, 29, 1                   ; v1 += 4096
    R4_V_ADD_NC_U32_E32  3, 34, 3                   ; v3 += 2048
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_CMP_LT_U32      30, R_IMM(8)
    R4_S_CBRANCH_SCC1    .p2_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
