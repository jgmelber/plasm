; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_kda_recurrent_k3.asm - gfx1250-strict KDA Recurrent Step + Gated RMSNorm
;
; Implements exact KimiDeltaAttention decode step for 1 head per WG (block_x=128):
;   1. L2-normalize q[h, 0..127] and k[h, 0..127] (eps = 1e-6)
;   2. Per-dim decay gate:
;        sp = ln(1 + exp(f[h, d] + dt_bias[h, d]))   (softplus)
;        g  = max(-exp(A_log[h]) * sp, gate_lb)      (gate_lb = -5.0f)
;        decay[d] = exp(g)
;   3. beta = sigmoid(b_proj[h])
;   4. State S[h, d_k, d_v] (128x128 F32, row-major by d_k):
;        For each lane d_v = tid (0..127):
;          kv_pred = sum_{dk=0..127} (decay[dk] * S[dk, dv]) * k[dk]
;          delta   = beta * (v[dv] - kv_pred)
;          out_v   = 0
;          For dk = 0..127:
;            s_new = decay[dk] * S[dk, dv] + k[dk] * delta
;            S[dk, dv] = s_new
;            out_v += s_new * q[dk]
;   5. FusedRMSNormGated(sigmoid):
;        o_normed[dv] = out_v * rsqrt(mean(out_v^2) + 1e-5) * o_norm[dv] * sigmoid(g_proj[h, dv])
;
; LDS (1568 bytes):
;   LDS[0..511]:     q_norm[128]
;   LDS[512..1023]:  k_norm[128]
;   LDS[1024..1535]: decay[128]
;   LDS[1536..1567]: 4 wave partials (16 B) + scratch
;
; Kernarg (88B):
;   +0x00: u64 out_f32    (f32[H, 128])
;   +0x08: u64 state_f32  (f32[H, 128, 128], updated in-place)
;   +0x10: u64 q_f32      (f32[H, 128])
;   +0x18: u64 k_f32      (f32[H, 128])
;   +0x20: u64 v_f32      (f32[H, 128])
;   +0x28: u64 f_f32      (f32[H, 128])   -- output of f_b_proj(f_a_proj(x))
;   +0x30: u64 b_f32      (f32[H])        -- output of b_proj(x)
;   +0x38: u64 g_f32      (f32[H, 128])   -- output of g_proj(x)
;   +0x40: u64 A_log_f32  (f32[H])
;   +0x48: u64 dt_bias    (f32[H, 128])
;   +0x50: u64 o_norm_f32 (f32[128])
; Launch: block_x = 128, grid_x = H * 128, lds_bytes = 1568
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 88, 1568, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = head h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=S, s[8:9]=q, s[10:11]=k
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=v, s[14:15]=f, s[16:17]=b, s[18:19]=g
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=A_log, s[22:23]=dt_bias, s[24:25]=o_norm
    R4_S_WAIT_KMCNT      0

    ; Head byte offsets:
    ;   vec_off = h * 512 (128 * 4)
    ;   mat_off = h * 65536 (128 * 128 * 4)
    ;   sca_off = h * 4
    R4_S_LSHL_B32        28, 2, R_IMM(9)            ; vec_off
    R4_S_LSHL_B32        29, 2, R_IMM(16)           ; mat_off
    R4_S_LSHL_B32        30, 2, R_IMM(2)            ; sca_off

    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 29
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 28
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 28
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 28
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 28
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 28
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHRREV_B32_E32 18, R_IMM(5), 0            ; v18 = wave_id (0..3)
    R4_V_AND_B32_E32     19, R_IMM(31), 0           ; v19 = lane (0..31)

    ; Load q[tid], k[tid], v[tid], f[tid], dt_bias[tid]
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0                 ; v2 = q[tid]
    R4_GLOBAL_LOAD_B32   3, 1, 10, 0                ; v3 = k[tid]
    R4_GLOBAL_LOAD_B32   4, 1, 12, 0                ; v4 = v[tid]
    R4_GLOBAL_LOAD_B32   5, 1, 14, 0                ; v5 = f[tid]
    R4_GLOBAL_LOAD_B32   6, 1, 22, 0                ; v6 = dt_bias[tid]
    ; Scalar loads for b[h] and A_log[h]
    R4_V_MOV_B32_E32     7, 30                      ; sca_off
    R4_GLOBAL_LOAD_B32   8, 7, 16, 0                ; v8 = b_proj[h]
    R4_GLOBAL_LOAD_B32   9, 7, 20, 0                ; v9 = A_log[h]
    R4_S_WAIT_LOADCNT    0

    ; --- 1. L2-normalize q and k ---
    R4_V_MUL_F32_E32     10, R_VSRC(2), 2           ; q^2
    R4_V_MUL_F32_E32     11, R_VSRC(3), 3           ; k^2
    R4_WAVE32_SUM_F32    10, 12
    R4_WAVE32_SUM_F32    11, 12
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 19
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_qk
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 18
    R4_DS_STORE_B32      13, 10, 1536               ; LDS[1536+w*4] = q_sq
    R4_DS_STORE_B32      13, 11, 1552               ; LDS[1552+w*4] = k_sq
    R4_S_WAIT_DSCNT      0
.sk_qk:
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_BARRIER

    R4_V_MOV_B32_E32     13, R_IMM(0)
    R4_DS_LOAD_B32       10, 13, 1536
    R4_DS_LOAD_B32       12, 13, 1540
    R4_DS_LOAD_B32       14, 13, 1544
    R4_DS_LOAD_B32       15, 13, 1548
    R4_DS_LOAD_B32       11, 13, 1552
    R4_DS_LOAD_B32       16, 13, 1556
    R4_DS_LOAD_B32       17, 13, 1560
    R4_DS_LOAD_B32       20, 13, 1564
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     10, R_VSRC(10), 12
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     10, R_VSRC(10), 14
    R4_V_ADD_F32_LIT     10, 0x358637BD, 10         ; + 1e-6f
    R4_V_RSQ_F32_E32     10, R_VSRC(10)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 10           ; q_norm
    ; KDA q scaling: 1/sqrt(128) = 0.0883883476f = 0x3DB504F3
    R4_V_MUL_F32_LIT     2, 0x3DB504F3, 2

    R4_V_ADD_F32_E32     11, R_VSRC(11), 16
    R4_V_ADD_F32_E32     17, R_VSRC(17), 20
    R4_V_ADD_F32_E32     11, R_VSRC(11), 17
    R4_V_ADD_F32_LIT     11, 0x358637BD, 11         ; + 1e-6f
    R4_V_RSQ_F32_E32     11, R_VSRC(11)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 11           ; k_norm

    ; --- 2. Decay gate: g = max(-exp(A_log) * softplus(f + dt_bias), -5.0), decay = exp(g) ---
    R4_V_ADD_F32_E32     5, R_VSRC(5), 6            ; z = f + dt_bias
    ; softplus(z) = ln(1 + exp(z)) = ln(2) * log2(1 + 2^(z * log2(e)))
    R4_V_MUL_F32_LIT     10, 0x3FB8AA3B, 5          ; z * log2(e)
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; exp(z)
    R4_V_ADD_F32_E32     10, R_F1, 10               ; 1 + exp(z)
    R4_V_LOG_F32_E32     10, R_VSRC(10)             ; log2(1 + exp(z))
    R4_V_MUL_F32_LIT     10, 0x3F317218, 10         ; softplus(z)
    ; -exp(A_log)
    R4_V_MUL_F32_LIT     9, 0x3FB8AA3B, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)               ; exp(A_log)
    R4_V_MUL_F32_E32     10, R_VSRC(10), 9
    R4_V_MUL_F32_LIT     10, 0xBF800000, 10         ; -exp(A_log) * softplus(z)
    ; clamp >= -5.0f (0xC0A00000)
    R4_V_MOV_B32_LIT     11, 0xC0A00000
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    ; decay = exp(g)
    R4_V_MUL_F32_LIT     10, 0x3FB8AA3B, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)             ; v10 = decay[tid]

    ; Store q_norm, k_norm, decay to LDS
    R4_DS_STORE_B32      1, 2, 0                    ; LDS[0..511] = q_norm
    R4_DS_STORE_B32      1, 3, 512                  ; LDS[512..1023] = k_norm
    R4_DS_STORE_B32      1, 10, 1024                ; LDS[1024..1535] = decay
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- 3. beta = sigmoid(b_proj[h]) ---
    R4_V_MUL_F32_LIT     8, 0xBFB8AA3B, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     8, R_VSRC(8)               ; v8 = beta

    ; --- 4a. Pass 1 over S[dk, dv]: kv_pred = sum_dk (decay[dk] * S[dk, dv]) * k[dk] ---
    R4_S_MOV_B32         26, 6                      ; S_lo
    R4_S_MOV_B32         27, 7                      ; S_hi
    R4_S_MOV_B32         28, R_IMM(0)               ; dk = 0
    R4_S_MOV_B32_LIT     29, 128                    ; D = 128
    R4_S_MOV_B32_LIT     30, 512                    ; row stride = 128 * 4
    R4_V_MOV_B32_E32     12, R_IMM(0)               ; v12 = kv_pred = 0

.p1_lp:
    R4_S_LSHL_B32        31, 28, R_IMM(2)
    R4_V_MOV_B32_E32     13, 31
    R4_DS_LOAD_B32       14, 13, 512                ; k[dk]
    R4_DS_LOAD_B32       15, 13, 1024               ; decay[dk]
    R4_GLOBAL_LOAD_B32   16, 1, 26, 0               ; S[dk, dv]
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_MUL_F32_E32     16, R_VSRC(16), 15         ; decay * S
    R4_V_FMAC_F32_E32    12, R_VSRC(16), 14         ; += (decay * S) * k[dk]

    R4_S_ADD_CO_U32      26, 26, 30
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .p1_lp

    ; delta[dv] = beta * (v[dv] - kv_pred)
    R4_V_SUB_F32_E32     12, R_VSRC(4), 12
    R4_V_MUL_F32_E32     12, R_VSRC(12), 8          ; v12 = delta[dv]

    ; --- 4b. Pass 2: S[dk, dv] = decay[dk]*S[dk, dv] + k[dk]*delta[dv]; out[dv] += S * q[dk] ---
    R4_S_MOV_B32         26, 6
    R4_S_MOV_B32         27, 7
    R4_S_MOV_B32         28, R_IMM(0)
    R4_V_MOV_B32_E32     17, R_IMM(0)               ; v17 = out_v = 0

.p2_lp:
    R4_S_LSHL_B32        31, 28, R_IMM(2)
    R4_V_MOV_B32_E32     13, 31
    R4_DS_LOAD_B32       2, 13, 0                   ; q[dk]
    R4_DS_LOAD_B32       14, 13, 512                ; k[dk]
    R4_DS_LOAD_B32       15, 13, 1024               ; decay[dk]
    R4_GLOBAL_LOAD_B32   16, 1, 26, 0               ; S[dk, dv]
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_MUL_F32_E32     16, R_VSRC(16), 15         ; decay * S
    R4_V_FMAC_F32_E32    16, R_VSRC(14), 12         ; + k[dk] * delta[dv]
    R4_GLOBAL_STORE_B32  1, 16, 26, 0               ; write updated S[dk, dv]
    R4_V_FMAC_F32_E32    17, R_VSRC(16), 2          ; out_v += S_new * q[dk]

    R4_S_ADD_CO_U32      26, 26, 30
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .p2_lp

    ; --- 5. FusedRMSNormGated(sigmoid): out * rsqrt(mean(out^2) + 1e-5) * o_norm * sigmoid(g) ---
    R4_V_MUL_F32_E32     10, R_VSRC(17), 17
    R4_WAVE32_SUM_F32    10, 11
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 19
    R4_S_AND_SAVEEXEC_B32 31, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_on
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 18
    R4_DS_STORE_B32      13, 10, 1536
    R4_S_WAIT_DSCNT      0
.sk_on:
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_S_BARRIER

    R4_V_MOV_B32_E32     13, R_IMM(0)
    R4_DS_LOAD_B32       10, 13, 1536
    R4_DS_LOAD_B32       11, 13, 1540
    R4_DS_LOAD_B32       14, 13, 1544
    R4_DS_LOAD_B32       15, 13, 1548
    R4_GLOBAL_LOAD_B32   2, 1, 24, 0                ; o_norm[dv]
    R4_GLOBAL_LOAD_B32   3, 1, 18, 0                ; g_proj[h, dv]
    R4_S_WAIT_LOADCNT_DSCNT 0

    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     10, R_VSRC(10), 14
    R4_V_MUL_F32_LIT     10, 0x3C000000, 10         ; / 128.0f (0x3C000000 = 1/128)
    R4_V_ADD_F32_LIT     10, 0x3727C5AC, 10         ; + 1e-5f
    R4_V_RSQ_F32_E32     10, R_VSRC(10)

    R4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)               ; sigmoid(g)

    R4_V_MUL_F32_E32     17, R_VSRC(17), 10
    R4_V_MUL_F32_E32     17, R_VSRC(17), 2
    R4_V_MUL_F32_E32     17, R_VSRC(17), 3
    R4_GLOBAL_STORE_B32  1, 17, 4, 0
    R4_S_ENDPGM
