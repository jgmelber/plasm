; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_mla_decode.asm - gfx1250-strict Causal MLA Decode
;
; Computes exact FP32 online-softmax attention over t = 0..pos for each local
; head h = tgid_x (0..n_heads-1), D_qk = 256, D_v = 256, scale = 0.0625f.
;
; 1 WG = 256 threads (8 Wave32s, 1 thread per dim d = 0..255) per head h.
; LDS = 32 bytes (8 wave partials for dot product reduction).
;
; Kernarg (40B):
;   +0x00: u64 out_f32      (f32[n_heads, 256])
;   +0x08: u64 q_f32        (f32[n_heads, 256])
;   +0x10: u64 kv_cache_k   (f32[max_seq, n_heads, 256])
;   +0x18: u64 kv_cache_v   (f32[max_seq, n_heads, 256])
;   +0x20: u32 pos          (current token index; attends to 0..pos inclusive)
;   +0x24: u32 n_heads      (8)
; Launch: block_x = 256, grid_x = n_heads * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

GFX1250_KERNEL_DESC 256, 40, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = h
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=q, s[8:9]=kc_k, s[10:11]=kc_v
    R4_S_LOAD_B64        12, 0, 32                  ; s12=pos, s13=n_heads
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 13
    R4_S_CBRANCH_SCC1    .h_ok
    R4_S_ENDPGM
.h_ok:

    ; Advance out, q, kc_k, kc_v by h * 1024 (256 * 4)
    R4_S_LSHL_B32        14, 2, R_IMM(10)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Load q_d = q[h, d] * 0.0625f once into v2
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = d * 4
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_LIT     2, 0x3D800000, 2           ; q_d * (1/16)

    ; Online softmax state: v3 = acc_d = 0, v4 = m = -1e30f, v5 = l = 0
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_LIT     4, 0xF149F2CA              ; -1e30f
    R4_V_MOV_B32_E32     5, R_IMM(0)

    ; Precompute lane_in_wave (v6), wave_lds_off (v7)
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7             ; wave_id * 4

    ; Token stride in KV cache = n_heads * 1024
    R4_S_LSHL_B32        15, 13, R_IMM(10)          ; s15 = stride_bytes
    R4_S_ADD_CO_U32      16, 12, R_IMM(1)           ; s16 = n_steps = pos + 1
    R4_S_MOV_B32         17, R_IMM(0)               ; s17 = t = 0
    R4_S_MOV_B32_LIT     18, 0x3FB8AA3B             ; s18 = log2(e)

.t_lp:
    G1250_GLOBAL_LOAD_B32_DEV 8, 1, 8, 0            ; v8 = K[t, h, d]
    G1250_GLOBAL_LOAD_B32_DEV 9, 1, 10, 0           ; v9 = V[t, h, d]
    R4_S_WAIT_LOADCNT    0

    ; dot = sum_{d=0..255} q_d * k_d
    R4_V_MUL_F32_E32     10, R_VSRC(2), 8
    R4_WAVE32_SUM_F32    10, 11

    ; Lane 0 of each wave writes partial to LDS[wave_id * 4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_DS_STORE_B32      7, 10, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 19
    R4_S_BARRIER

    ; Every thread sums 8 wave partials from LDS[0..28] (broadcasts exact dot!)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_DS_LOAD_B32       12, 11, 0
    R4_DS_LOAD_B32       13, 11, 4
    R4_DS_LOAD_B32       14, 11, 8
    R4_DS_LOAD_B32       15, 11, 12
    R4_DS_LOAD_B32       16, 11, 16
    R4_DS_LOAD_B32       17, 11, 20
    R4_DS_LOAD_B32       18, 11, 24
    R4_DS_LOAD_B32       19, 11, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     16, R_VSRC(16), 17
    R4_V_ADD_F32_E32     18, R_VSRC(18), 19
    R4_V_ADD_F32_E32     12, R_VSRC(12), 14
    R4_V_ADD_F32_E32     16, R_VSRC(16), 18
    R4_V_ADD_F32_E32     10, R_VSRC(12), 16         ; v10 = score = dot(q, k)

    ; Online softmax update:
    ; m_new = max(m, score)
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(4), 10          ; v11 = m_new
    ; alpha = exp2((m - m_new) * log2(e))
    R4_V_SUB_F32_E32     12, R_VSRC(4), 11
    R4_V_MUL_F32_E32     12, 18, 12
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; v12 = alpha
    ; p = exp2((score - m_new) * log2(e))
    R4_V_SUB_F32_E32     13, R_VSRC(10), 11
    R4_V_MUL_F32_E32     13, 18, 13
    R4_V_EXP_F32_E32     13, R_VSRC(13)             ; v13 = p

    ; l = l * alpha + p, m = m_new
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12
    R4_V_ADD_F32_E32     5, R_VSRC(5), 13
    R4_V_MOV_B32_E32     4, R_VSRC(11)

    ; acc_d = acc_d * alpha + p * v_d
    R4_V_MUL_F32_E32     3, R_VSRC(3), 12
    R4_V_FMAC_F32_E32    3, R_VSRC(13), 9

    ; Advance K/V pointers by stride_bytes
    R4_S_ADD_CO_U32      8, 8, 15
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 15
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_BARRIER                                    ; keep LDS safe for next t
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 16
    R4_S_CBRANCH_SCC1    .t_lp

    ; Normalize acc_d / l and store out[h, d]
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 5
    G1250_GLOBAL_STORE_B32_DEV 1, 3, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
