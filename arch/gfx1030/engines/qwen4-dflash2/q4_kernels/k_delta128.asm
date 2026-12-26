; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_delta128.asm - RDNA4 (gfx1201) Gated DeltaNet 128x128 Step
;
; 32 workgroups (hv = 0..31, hk = hv >> 1), 128 threads/wg (j = 0..127).
;   1. L2-norm q[hk] (scaled by 1/sqrt(128)) & k[hk] (eps=1e-6) -> LDS
;   2. g = exp(ssm_a[hv] * softplus(alpha[hv] + dt_bias[hv])), b = sigmoid(beta[hv])
;   3. S[hv, :, j] *= g; kv_mem = sum_i S[i,j]*k[i]; delta = (v[j]-kv_mem)*b
;   4. S[hv, :, j] += k[:] * delta; out[j] = sum_i S[i,j]*q[i]
;   5. RMSNorm(out, ssm_norm, eps=1e-6) * sigmoid(z[hv, j]) -> gdn_out[hv, j]
;
; Kernarg (64B):
;   +0x00: u64 gdn_out   (float[4096])
;   +0x08: u64 qkv_conv  (float[8192]: Q[2048] | K[2048] | V[4096])
;   +0x10: u64 z_ptr     (float[4096])
;   +0x18: u64 ba_ptr    (float[64]: beta[32] | alpha[32])
;   +0x20: u64 state     (float[32, 128, 128])
;   +0x28: u64 dt_bias   (float[32])
;   +0x30: u64 ssm_a     (float[32])
;   +0x38: u64 ssm_norm  (float[128])
; Launch: block_x = 128, grid_x = 32 * 128, lds_bytes = 2048
;   LDS+0x000: q_norm[128], LDS+0x200: k_norm[128], LDS+0x400: red[128]
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 64, 2048, 32, 0, 0x80
times (256 - 64) db 0

; Helper: 128-thread LDS sum reduction of VGPR %1 into LDS[0x400], result in %2
; Uses v20 = tid*4, s20 = stride, s21 = saved exec, v21 = tmp addr, v22 = tmp val
%macro LDS_SUM_128 2
    R4_V_MOV_B32_E32     22, R_VSRC(%1)
    R4_DS_STORE_B32      20, 22, 0x400
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_MOV_B32         20, R_IMM(64)
%%rlp:
    R4_V_CMP_GT_U32_E32  20, 0
    R4_S_AND_SAVEEXEC_B32 21, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%rskip
    R4_V_ADD_NC_U32_E32  21, 20, 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_LOAD_B32       23, 21, 0x400
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     22, R_VSRC(22), 23
    R4_DS_STORE_B32      20, 22, 0x400
    R4_S_WAIT_DSCNT      0
%%rskip:
    R4_S_MOV_B32         S_EXEC_LO, 21
    R4_S_BARRIER
    R4_S_LSHR_B32        20, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%rlp
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_DS_LOAD_B32       %2, 21, 0x400
    R4_S_WAIT_DSCNT      0
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = hv (0..31)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=qkv, s[8:9]=z, s[10:11]=ba
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=S, s[14:15]=dt_bias, s[16:17]=ssm_a, s[18:19]=ssm_norm
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0            ; v20 = j * 4

    ; 1. Load q[hk, j] and k[hk, j] (GGUF _LinearAttentionVReorderBase tiled order: hk = hv & 15!)
    R4_S_AND_B32         22, 2, R_IMM(15)           ; s22 = hk = hv % 16
    R4_S_LSHL_B32        23, 22, R_IMM(9)           ; hk * 512
    R4_S_ADD_CO_U32      24, 6, 23
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)            ; s[24:25] = q_ptr
    R4_GLOBAL_LOAD_B32   1, 20, 24, 0               ; v1 = q[j]
    R4_GLOBAL_LOAD_B32   2, 20, 24, 8192            ; v2 = k[j] (K starts at +2048*4 = +8192)
    R4_S_WAIT_LOADCNT    0

    ; L2-norm q: q_norm = q * rsqrt(sum(q^2) + 1e-6) * (1/sqrt(128))
    R4_V_MUL_F32_E32     3, R_VSRC(1), 1
    LDS_SUM_128          3, 4                       ; v4 = sum(q^2)
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4           ; + 1e-6f
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_LIT     4, 0x3DB504F3, 4           ; * 1/sqrt(128)
    R4_V_MUL_F32_E32     1, R_VSRC(1), 4
    R4_DS_STORE_B32      20, 1, 0x000               ; LDS[0x000 + j*4] = q_norm[j]

    ; L2-norm k: k_norm = k * rsqrt(sum(k^2) + 1e-6)
    R4_V_MUL_F32_E32     3, R_VSRC(2), 2
    LDS_SUM_128          3, 4                       ; v4 = sum(k^2)
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_DS_STORE_B32      20, 2, 0x200               ; LDS[0x200 + j*4] = k_norm[j]
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 2. Compute scalar decay g (v5) and update rate b (v6) for head hv
    R4_S_LSHL_B32        26, 2, R_IMM(2)            ; hv * 4
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; ba + hv*4
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)           ; dt_bias + hv*4
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)           ; ssm_a + hv*4
    R4_S_LOAD_B32        27, 10, 0                  ; s27 = beta[hv]
    R4_S_LOAD_B32        28, 10, 128                ; s28 = alpha[hv] (+32*4)
    R4_S_LOAD_B32        29, 14, 0                  ; s29 = dt_bias[hv]
    R4_S_LOAD_B32        30, 16, 0                  ; s30 = ssm_a[hv] (-exp(A_log))
    R4_S_WAIT_KMCNT      0

    ; b = sigmoid(beta) in v6
    R4_V_MOV_B32_E32     6, 27
    R4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_RCP_F32_E32     6, R_VSRC(6)

    ; sp = softplus(alpha + dt_bias): if x > 20.0 ? x : log2(1 + exp2(x*log2e)) * ln2
    R4_V_MOV_B32_E32     5, 28
    R4_V_ADD_F32_E32     5, 29, 5                   ; v5 = x = alpha + dt_bias
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 5           ; x * log2(e)
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; exp(x)
    R4_V_ADD_F32_E32     7, R_F1, 7                 ; 1 + exp(x)
    R4_V_LOG_F32_E32     7, R_VSRC(7)               ; log2(1 + exp(x))
    R4_V_MUL_F32_LIT     7, 0x3F317218, 7           ; * ln(2)
    R4_S_MOV_B32_LIT     31, 0x41A00000             ; 20.0f
    R4_V_CMP_LT_F32_E32  31, 5                      ; vcc_lo = (20.0 < x)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(7), 5            ; v5 = softplus(x)

    ; g = exp(ssm_a * sp) in v5
    R4_V_MUL_F32_E32     5, 30, 5                   ; ssm_a * sp
    R4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5           ; * log2(e)
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; v5 = g

    ; Load v[hv, j] (V starts at qkv + 4096*4 = +16384, head stride 512)
    R4_S_LSHL_B32        23, 2, R_IMM(9)            ; hv * 512
    R4_S_MOV_B32_LIT     31, 16384
    R4_S_ADD_CO_U32      31, 31, 23
    R4_S_ADD_CO_U32      6, 6, 31
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B32   7, 20, 6, 0                ; v7 = v[hv, j]

    ; Advance S to head hv: S += hv * 65536 (hv << 16)
    R4_S_LSHL_B32        32, 2, R_IMM(16)
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)           ; s[12:13] = S_base for head hv
    R4_S_WAIT_LOADCNT    0

    ; 3. Pass A (read-only, 4x unrolled): kv_mem = g * sum_i S[i, j] * k_norm[i]
    R4_S_MOV_B32         24, 12
    R4_S_MOV_B32         25, 13                     ; s[24:25] = row ptr
    R4_S_MOV_B32_LIT     33, 2048                   ; 4 * 512 bytes per iter
    R4_S_MOV_B32         34, R_IMM(0)               ; i = 0..124 step 4
    R4_S_MOV_B32_LIT     35, 128
    R4_V_MOV_B32_E32     8, R_IMM(0)                ; v8 = kv_mem = 0.0f
.pass_a:
    R4_S_LSHL_B32        36, 34, R_IMM(2)           ; i * 4
    R4_V_MOV_B32_E32     9, 36
    R4_DS_LOAD_B32       10, 9, 0x200               ; k_norm[i+0]
    R4_DS_LOAD_B32       13, 9, 0x204               ; k_norm[i+1]
    R4_DS_LOAD_B32       14, 9, 0x208               ; k_norm[i+2]
    R4_DS_LOAD_B32       15, 9, 0x20C               ; k_norm[i+3]
    R4_GLOBAL_LOAD_B32   11, 20, 24, 0              ; S[i+0, j]
    R4_GLOBAL_LOAD_B32   16, 20, 24, 512            ; S[i+1, j]
    R4_GLOBAL_LOAD_B32   17, 20, 24, 1024           ; S[i+2, j]
    R4_GLOBAL_LOAD_B32   18, 20, 24, 1536           ; S[i+3, j]
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_FMAC_F32_E32    8, R_VSRC(11), 10
    R4_V_FMAC_F32_E32    8, R_VSRC(16), 13
    R4_V_FMAC_F32_E32    8, R_VSRC(17), 14
    R4_V_FMAC_F32_E32    8, R_VSRC(18), 15
    R4_S_ADD_CO_U32      24, 24, 33
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(4)
    R4_S_CMP_LT_U32      34, 35
    R4_S_CBRANCH_SCC1    .pass_a

    ; delta = (v[j] - g * kv_mem) * b in v8
    R4_V_MUL_F32_E32     8, R_VSRC(8), 5            ; g * kv_mem
    R4_V_SUB_F32_E32     8, R_VSRC(7), 8            ; v[j] - g * kv_mem
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6            ; * b

    ; 4. Pass B (4x unrolled): S[i, j] = S[i, j]*g + k_norm[i]*delta; out[j] = sum_i S[i, j]*q_norm[i]
    R4_S_MOV_B32         24, 12
    R4_S_MOV_B32         25, 13
    R4_S_MOV_B32         34, R_IMM(0)
    R4_V_MOV_B32_E32     12, R_IMM(0)               ; v12 = out[j] = 0.0f
.pass_b:
    R4_S_LSHL_B32        36, 34, R_IMM(2)
    R4_V_MOV_B32_E32     9, 36
    R4_DS_LOAD_B32       10, 9, 0x200               ; k_norm[i+0..3] in v10,v13,v14,v15
    R4_DS_LOAD_B32       13, 9, 0x204
    R4_DS_LOAD_B32       14, 9, 0x208
    R4_DS_LOAD_B32       15, 9, 0x20C
    R4_DS_LOAD_B32       24, 9, 0x000               ; q_norm[i+0..3] in v24..v27
    R4_DS_LOAD_B32       25, 9, 0x004
    R4_DS_LOAD_B32       26, 9, 0x008
    R4_DS_LOAD_B32       27, 9, 0x00C
    R4_GLOBAL_LOAD_B32   11, 20, 24, 0              ; S[i+0..3, j] in v11,v16,v17,v18
    R4_GLOBAL_LOAD_B32   16, 20, 24, 512
    R4_GLOBAL_LOAD_B32   17, 20, 24, 1024
    R4_GLOBAL_LOAD_B32   18, 20, 24, 1536
    R4_S_WAIT_LOADCNT_DSCNT 0

    R4_V_MUL_F32_E32     11, R_VSRC(11), 5
    R4_V_FMAC_F32_E32    11, R_VSRC(10), 8
    R4_GLOBAL_STORE_B32  20, 11, 24, 0
    R4_V_FMAC_F32_E32    12, R_VSRC(11), 24

    R4_V_MUL_F32_E32     16, R_VSRC(16), 5
    R4_V_FMAC_F32_E32    16, R_VSRC(13), 8
    R4_GLOBAL_STORE_B32  20, 16, 24, 512
    R4_V_FMAC_F32_E32    12, R_VSRC(16), 25

    R4_V_MUL_F32_E32     17, R_VSRC(17), 5
    R4_V_FMAC_F32_E32    17, R_VSRC(14), 8
    R4_GLOBAL_STORE_B32  20, 17, 24, 1024
    R4_V_FMAC_F32_E32    12, R_VSRC(17), 26

    R4_V_MUL_F32_E32     18, R_VSRC(18), 5
    R4_V_FMAC_F32_E32    18, R_VSRC(15), 8
    R4_GLOBAL_STORE_B32  20, 18, 24, 1536
    R4_V_FMAC_F32_E32    12, R_VSRC(18), 27

    R4_S_ADD_CO_U32      24, 24, 33
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, R_IMM(4)
    R4_S_CMP_LT_U32      34, 35
    R4_S_CBRANCH_SCC1    .pass_b

    ; 5. RMSNorm(out, ssm_norm, eps=1e-6) * sigmoid(z[hv, j])
    R4_V_MUL_F32_E32     3, R_VSRC(12), 12
    LDS_SUM_128          3, 4                       ; v4 = sum(out^2)
    R4_V_MUL_F32_LIT     4, 0x3C000000, 4           ; / 128.0f (1/128 = 0.0078125 = 0x3C000000)
    R4_V_ADD_F32_LIT     4, 0x358637BD, 4           ; + 1e-6f
    R4_V_RSQ_F32_E32     4, R_VSRC(4)               ; inv_rms

    ; Load ssm_norm[j] and z[hv, j]
    R4_S_ADD_CO_U32      8, 8, 23                   ; z + hv*512
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B32   14, 20, 18, 0              ; ssm_norm[j]
    R4_GLOBAL_LOAD_B32   15, 20, 8, 0               ; z[hv, j]
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     12, R_VSRC(12), 4          ; out * inv_rms
    R4_V_MUL_F32_E32     12, R_VSRC(12), 14         ; * ssm_norm

    ; Qwen4 GDN output gate = sigmoid(z) (NOT silu!)
    R4_V_MUL_F32_LIT     15, 0xBFB8AA3B, 15
    R4_V_EXP_F32_E32     15, R_VSRC(15)
    R4_V_ADD_F32_E32     15, R_F1, 15
    R4_V_RCP_F32_E32     15, R_VSRC(15)             ; sigmoid(z)
    R4_V_MUL_F32_E32     12, R_VSRC(12), 15

    ; Fused Q8_1 quantization directly into gdn_out_q8 (s[4:5])!
    ; gid = hv * 128 + j in v1 (dead), val = v12
    R4_S_LSHL_B32        36, 2, R_IMM(7)
    R4_V_ADD_NC_U32_E32  1, 36, 0
    WAVE32_QUANT_Q8_1    12, 1, 4, 16, 38
    R4_S_ENDPGM
