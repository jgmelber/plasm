; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_kda_step.asm - gfx1250-strict Fused KDA Recurrent Step
;
; Exact Glm5NextTextLinearAttention recurrent step (64 heads, head_dim = 128):
;   - g_exp[h,d] = exp(-5.0f * sigmoid(exp(A_log[h]) * (g_lin[h,d] + dt_bias[h,d])))
;   - beta[h]    = sigmoid(b_raw[h])
;   - q_n = l2norm(q[h], 1e-6f) * (1/sqrt(128))
;   - k_n = l2norm(k[h], 1e-6f)
;   - S[h,k,v] *= g_exp[h,k]
;   - kv_mem[v] = sum_k S[h,k,v] * k_n[k]
;   - delta[v]  = (v[h,v] - kv_mem[v]) * beta[h]
;   - S[h,k,v] += k_n[k] * delta[v]
;   - out[v]    = sum_k S[h,k,v] * q_n[k]
;   - y[h,v]    = rmsnorm(out, o_norm_w, 1e-5f)[v] * sigmoid(og[h,v])
;
; Kernarg (96B):
;   +0x00: u64 y_out        (f32[8192])
;   +0x08: u64 state_inout  (f32[64, 128, 128])
;   +0x10: u64 q_in         (f32[8192])
;   +0x18: u64 k_in         (f32[8192])
;   +0x20: u64 v_in         (f32[8192])
;   +0x28: u64 g_lin_in     (f32[8192])
;   +0x30: u64 dt_bias_in   (f32[8192])
;   +0x38: u64 a_log_in     (f32[64])
;   +0x40: u64 b_raw_in     (f32[64])
;   +0x48: u64 og_in        (f32[8192])
;   +0x50: u64 o_norm_w     (bf16[128])
;   +0x58: u64 _pad
; Launch: block_x = 128, grid_x = 64 * 128 (8192), lds_bytes = 1600
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 96, 1600, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = head h (0..63)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=y, s[6:7]=S, s[8:9]=q, s[10:11]=k
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=v, s[14:15]=g_lin, s[16:17]=dt_bias, s[18:19]=a_log
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=b_raw, s[22:23]=og, s[24:25]=o_norm_w
    R4_S_WAIT_KMCNT      0

    ; Head byte offsets:
    ;   h_vec_off = h * 512 (128 * 4 B)
    ;   h_scl_off = h * 4
    ;   h_st_off  = h * 65536 (128 * 128 * 4 B)
    R4_S_LSHL_B32        26, 2, R_IMM(9)            ; s26 = h * 512
    R4_S_LSHL_B32        27, 2, R_IMM(2)            ; s27 = h * 4
    R4_S_LSHL_B32        28, 2, R_IMM(16)           ; s28 = h * 65536

    ; Advance S base to head h
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Load scalar A_log[h] -> s30, b_raw[h] -> s31
    R4_S_ADD_CO_U32      18, 18, 27
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 27
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B32        30, 18, 0                  ; s30 = A_log[h]
    R4_S_LOAD_B32        31, 20, 0                  ; s31 = b_raw[h]
    R4_S_WAIT_KMCNT      0

    ; Compute decay_rate = exp(A_log[h]) -> s30, beta = sigmoid(b_raw[h]) -> s31
    R4_S_MOV_B32_LIT     32, 0x3FB8AA3B             ; +log2(e)
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_V_MOV_B32_E32     4, 30
    R4_V_MUL_F32_E32     4, 32, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_READFIRSTLANE_B32 30, 4                    ; s30 = exp(A_log[h])

    R4_V_MOV_B32_E32     4, 31
    R4_V_MUL_F32_E32     4, 33, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_RCP_F32_E32     4, R_VSRC(4)
    R4_V_READFIRSTLANE_B32 31, 4                    ; s31 = beta = sigmoid(b_raw[h])

    ; Per-thread byte offset in head vector: v1 = h*512 + d*4
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = d * 4 (LDS & state col offset)
    R4_V_ADD_NC_U32_E32  1, 26, 2                   ; v1 = h*512 + d*4

    ; Load q[d], k[d], v[d], g_lin[d], dt_bias[d]
    R4_GLOBAL_LOAD_B32   4, 1, 8,  0                ; v4 = q[d]
    R4_GLOBAL_LOAD_B32   5, 1, 10, 0                ; v5 = k[d]
    R4_GLOBAL_LOAD_B32   6, 1, 12, 0                ; v6 = v[d] (kept across loops!)
    R4_GLOBAL_LOAD_B32   7, 1, 14, 0                ; v7 = g_lin[d]
    R4_GLOBAL_LOAD_B32   8, 1, 16, 0                ; v8 = dt_bias[d]
    R4_S_WAIT_LOADCNT    0

    ; g_exp[d] = exp(-5.0f * sigmoid(decay_rate * (g_lin[d] + dt_bias[d]))) -> LDS[1024 + d*4]
    R4_S_MOV_B32_LIT     34, 0xC0A00000             ; -5.0f
    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_MUL_F32_E32     7, 30, 7
    R4_V_MUL_F32_E32     7, 33, 7                   ; * -log2(e)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; sigmoid(...)
    R4_V_MUL_F32_E32     7, 34, 7                   ; * -5.0f
    R4_V_MUL_F32_E32     7, 32, 7                   ; * log2(e)
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; exp(g)
    R4_DS_STORE_B32      2, 7, 1024

    ; Prepare wave_id and lane_in_wave for 4-wave LDS reductions
    R4_V_AND_B32_E32     20, R_IMM(31), 0           ; v20 = lane (0..31)
    R4_V_LSHRREV_B32_E32 21, R_IMM(5), 0            ; v21 = wave (0..3)
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 21           ; v22 = wave * 4

    ; --- L2 norm of q (eps = 1e-6f) * (1/sqrt(128)) -> LDS[0 + d*4] ---
    R4_V_MUL_F32_E32     9, R_VSRC(4), 4
    R4_WAVE32_SUM_F32    9, 10
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 20
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .q_skip_st
    R4_DS_STORE_B32      22, 9, 1536
    R4_S_WAIT_DSCNT      0
.q_skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 35
    R4_S_BARRIER
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       11, 10, 1536
    R4_DS_LOAD_B32       12, 10, 1540
    R4_DS_LOAD_B32       13, 10, 1544
    R4_DS_LOAD_B32       14, 10, 1548
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 12
    R4_V_ADD_F32_E32     13, R_VSRC(13), 14
    R4_V_ADD_F32_E32     11, R_VSRC(11), 13
    R4_S_MOV_B32_LIT     36, 0x358637BD             ; 1e-6f
    R4_S_MOV_B32_LIT     37, 0x3DB504F3             ; 1/sqrt(128)
    R4_V_ADD_F32_E32     11, 36, 11
    R4_V_RSQ_F32_E32     11, R_VSRC(11)
    R4_V_MUL_F32_E32     11, 37, 11
    R4_V_MUL_F32_E32     4, R_VSRC(4), 11
    R4_DS_STORE_B32      2, 4, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- L2 norm of k (eps = 1e-6f) -> LDS[512 + d*4] ---
    R4_V_MUL_F32_E32     9, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    9, 10
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 20
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .k_skip_st
    R4_DS_STORE_B32      22, 9, 1536
    R4_S_WAIT_DSCNT      0
.k_skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 35
    R4_S_BARRIER
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       11, 10, 1536
    R4_DS_LOAD_B32       12, 10, 1540
    R4_DS_LOAD_B32       13, 10, 1544
    R4_DS_LOAD_B32       14, 10, 1548
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 12
    R4_V_ADD_F32_E32     13, R_VSRC(13), 14
    R4_V_ADD_F32_E32     11, R_VSRC(11), 13
    R4_V_ADD_F32_E32     11, 36, 11
    R4_V_RSQ_F32_E32     11, R_VSRC(11)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 11
    R4_DS_STORE_B32      2, 5, 512
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- Recurrent Pass 1 (4x unrolled): kv_mem[v] = sum_{k=0..127} (S[k,v] * g_exp[k]) * k_n[k] ---
    R4_S_MOV_B32         38, 6                      ; save S base lo
    R4_S_MOV_B32         39, 7                      ; save S base hi
    R4_S_MOV_B32         40, R_IMM(0)               ; k = 0
    R4_S_MOV_B32_LIT     41, 128
    R4_S_MOV_B32_LIT     42, 2048                   ; 4 S rows = 4 * 512 B
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = kv_mem = 0.0f

.p1_lp:
    R4_S_LSHL_B32        43, 40, R_IMM(2)           ; s43 = k * 4
    R4_V_MOV_B32_E32     16, 43
    R4_GLOBAL_LOAD_B32   17, 2, 6, 0                ; S[k+0, v]
    R4_GLOBAL_LOAD_B32   18, 2, 6, 512              ; S[k+1, v]
    R4_GLOBAL_LOAD_B32   19, 2, 6, 1024             ; S[k+2, v]
    R4_GLOBAL_LOAD_B32   23, 2, 6, 1536             ; S[k+3, v]
    R4_DS_LOAD_B128      24, 16, 1024               ; v[24:27] = g_exp[k..k+3]
    R4_DS_LOAD_B128      28, 16, 512                ; v[28:31] = k_n[k..k+3]
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     17, R_VSRC(17), 24
    R4_V_FMAC_F32_E32    15, R_VSRC(17), 28
    R4_V_MUL_F32_E32     18, R_VSRC(18), 25
    R4_V_FMAC_F32_E32    15, R_VSRC(18), 29
    R4_V_MUL_F32_E32     19, R_VSRC(19), 26
    R4_V_FMAC_F32_E32    15, R_VSRC(19), 30
    R4_V_MUL_F32_E32     23, R_VSRC(23), 27
    R4_V_FMAC_F32_E32    15, R_VSRC(23), 31

    R4_S_ADD_CO_U32      6, 6, 42
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, R_IMM(4)
    R4_S_CMP_LT_U32      40, 41
    R4_S_CBRANCH_SCC1    .p1_lp

    ; delta[v] = (v[v] - kv_mem[v]) * beta -> v6
    R4_V_SUB_F32_E32     6, R_VSRC(6), 15
    R4_V_MUL_F32_E32     6, 31, 6

    ; --- Recurrent Pass 2 (4x unrolled): S_new = S*g_exp + k_n*delta, out += S_new*q_n ---
    R4_S_MOV_B32         6, 38
    R4_S_MOV_B32         7, 39
    R4_S_MOV_B32         40, R_IMM(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = core_out[v]

.p2_lp:
    R4_S_LSHL_B32        43, 40, R_IMM(2)
    R4_V_MOV_B32_E32     16, 43
    R4_GLOBAL_LOAD_B32   17, 2, 6, 0                ; S[k+0, v]
    R4_GLOBAL_LOAD_B32   18, 2, 6, 512              ; S[k+1, v]
    R4_GLOBAL_LOAD_B32   19, 2, 6, 1024             ; S[k+2, v]
    R4_GLOBAL_LOAD_B32   23, 2, 6, 1536             ; S[k+3, v]
    R4_DS_LOAD_B128      24, 16, 1024               ; g_exp[k..k+3]
    R4_DS_LOAD_B128      28, 16, 512                ; k_n[k..k+3]
    R4_DS_LOAD_B128      32, 16, 0                  ; q_n[k..k+3]
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0

    R4_V_MUL_F32_E32     17, R_VSRC(17), 24
    R4_V_FMAC_F32_E32    17, R_VSRC(28), 6
    R4_GLOBAL_STORE_B32  2, 17, 6, 0
    R4_V_FMAC_F32_E32    15, R_VSRC(17), 32

    R4_V_MUL_F32_E32     18, R_VSRC(18), 25
    R4_V_FMAC_F32_E32    18, R_VSRC(29), 6
    R4_GLOBAL_STORE_B32  2, 18, 6, 512
    R4_V_FMAC_F32_E32    15, R_VSRC(18), 33

    R4_V_MUL_F32_E32     19, R_VSRC(19), 26
    R4_V_FMAC_F32_E32    19, R_VSRC(30), 6
    R4_GLOBAL_STORE_B32  2, 19, 6, 1024
    R4_V_FMAC_F32_E32    15, R_VSRC(19), 34

    R4_V_MUL_F32_E32     23, R_VSRC(23), 27
    R4_V_FMAC_F32_E32    23, R_VSRC(31), 6
    R4_GLOBAL_STORE_B32  2, 23, 6, 1536
    R4_V_FMAC_F32_E32    15, R_VSRC(23), 35

    R4_S_ADD_CO_U32      6, 6, 42
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, R_IMM(4)
    R4_S_CMP_LT_U32      40, 41
    R4_S_CBRANCH_SCC1    .p2_lp

    ; --- Gated RMSNorm (eps = 1e-5f): y[h,v] = rmsnorm(core_out, o_norm_w) * sigmoid(og[h,v]) ---
    R4_V_MUL_F32_E32     9, R_VSRC(15), 15
    R4_WAVE32_SUM_F32    9, 10
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 20
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .o_skip_st
    R4_DS_STORE_B32      22, 9, 1536
    R4_S_WAIT_DSCNT      0
.o_skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 35
    R4_S_BARRIER
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       11, 10, 1536
    R4_DS_LOAD_B32       12, 10, 1540
    R4_DS_LOAD_B32       13, 10, 1544
    R4_DS_LOAD_B32       14, 10, 1548
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 12
    R4_V_ADD_F32_E32     13, R_VSRC(13), 14
    R4_V_ADD_F32_E32     11, R_VSRC(11), 13
    R4_S_MOV_B32_LIT     36, 0x3C000000             ; 1/128 = 0.0078125f
    R4_S_MOV_B32_LIT     37, 0x3727C5AC             ; rms_norm_eps = 1e-5f
    R4_V_MUL_F32_E32     11, 36, 11
    R4_V_ADD_F32_E32     11, 37, 11
    R4_V_RSQ_F32_E32     11, R_VSRC(11)             ; inv_rms

    ; Load o_norm_w[d] (bf16) and og[h,d] (f32)
    R4_V_LSHLREV_B32_E32 16, R_IMM(1), 0            ; d * 2
    R4_GLOBAL_LOAD_U16   17, 16, 24, 0              ; o_norm_w[d]
    R4_GLOBAL_LOAD_B32   18, 1,  22, 0              ; og[h, d]
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 17, R_IMM(16), 17          ; bf16 -> f32
    R4_V_MUL_F32_E32     15, R_VSRC(15), 11
    R4_V_MUL_F32_E32     15, R_VSRC(15), 17

    ; sigmoid(og)
    R4_V_MUL_F32_E32     18, 33, 18
    R4_V_EXP_F32_E32     18, R_VSRC(18)
    R4_V_ADD_F32_E32     18, R_F1, 18
    R4_V_RCP_F32_E32     18, R_VSRC(18)
    R4_V_MUL_F32_E32     15, R_VSRC(15), 18

    R4_GLOBAL_STORE_B32  1, 15, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
