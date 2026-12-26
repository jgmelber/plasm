; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_attn_res_k3.asm - gfx1250-strict Attention Residuals Mixer
;
; Implements exact Kimi K3 `_apply_attn_res(prefix_sum, block_residual, proj, norm)`:
;   Given N_blk vectors v[0..N_blk-1] of dim H=7168 (where v[0..N_blk-2] are
;   block_residual slots and v[N_blk-1] is prefix_sum; 1 <= N_blk <= 10):
;   For each b in 0..N_blk-1:
;     rms_b    = rsqrt(mean(v[b]^2) + eps)
;     score[b] = sum_j (v[b][j] * rms_b * norm_w[j] * proj_w[j])
;   probs = softmax(score[0..N_blk-1])
;   out[j] = sum_b probs[b] * v[b][j]
;
; Single WG (block_x=128 = 4 Wave32s), LDS = 128 bytes:
;   LDS[0..15]:  wave partial sum_sq
;   LDS[16..31]: wave partial score
;   LDS[32..71]: score[0..9] / probs[0..9]
;
; Kernarg (48B):
;   +0x00: u64 out        (f32[H])
;   +0x08: u64 blocks_ptr (f32[N_blk, H]) — v[0..N_blk-1] contiguous
;   +0x10: u64 norm_w     (bf16[H])
;   +0x18: u64 proj_w     (bf16[H])
;   +0x20: u32 H          (7168, multiple of 128)
;   +0x24: u32 N_blk      (1..10)
;   +0x28: f32 eps        (1e-5f)
;   +0x2C: u32 _pad
; Launch: block_x = 128, grid_x = 128, lds_bytes = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 128, 22, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=blocks, s[8:9]=norm_w, s[10:11]=proj_w
    R4_S_LOAD_B128       12, 0, 32                  ; s12=H, s13=N_blk, s14=eps
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        15, 12, R_IMM(7)           ; n_iters = H / 128
    R4_S_LSHL_B32        16, 12, R_IMM(2)           ; blk_stride = H * 4
    R4_S_MOV_B32_LIT     17, 512                    ; x stride/iter = 128*4
    R4_S_MOV_B32_LIT     18, 256                    ; bf16 w stride/iter = 128*2

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; v2 = tid * 2
    R4_V_LSHRREV_B32_E32 18, R_IMM(5), 0            ; v18 = wave_id (0..3)
    R4_V_AND_B32_E32     19, R_IMM(31), 0           ; v19 = lane (0..31)

    ; Pass 1: For b = 0..N_blk-1, compute sum_sq and dot(v[b], norm_w * proj_w)
    R4_S_MOV_B32         20, R_IMM(0)               ; b = 0
    R4_S_MOV_B32         22, 6                      ; cur_blk_lo
    R4_S_MOV_B32         23, 7                      ; cur_blk_hi

.blk_score_lp:
    R4_S_MOV_B32         24, 22
    R4_S_MOV_B32         25, 23
    R4_S_MOV_B32         26, 8
    R4_S_MOV_B32         27, 9
    R4_S_MOV_B32         28, 10
    R4_S_MOV_B32         29, 11
    R4_S_MOV_B32         21, R_IMM(0)               ; iter = 0
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = sum_sq
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = raw_dot

.h_lp1:
    R4_GLOBAL_LOAD_B32   5, 1, 24, 0                ; v5 = v[b][j]
    R4_GLOBAL_LOAD_U16   6, 2, 26, 0                ; v6 = norm_w[j] bf16
    R4_GLOBAL_LOAD_U16   7, 2, 28, 0                ; v7 = proj_w[j] bf16
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 7
    R4_V_FMAC_F32_E32    3, R_VSRC(5), 5            ; sum_sq += v^2
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7            ; score_w = norm_w * proj_w
    R4_V_FMAC_F32_E32    4, R_VSRC(5), 6            ; raw_dot += v * score_w

    R4_S_ADD_CO_U32      24, 24, 17
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 18
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 18
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, 15
    R4_S_CBRANCH_SCC1    .h_lp1

    ; Wave32 reduce v3 (sum_sq) and v4 (raw_dot) -> LDS
    R4_WAVE32_SUM_F32    3, 8
    R4_WAVE32_SUM_F32    4, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 19
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk1
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 18
    R4_DS_STORE_B32      9, 3, 0                    ; LDS[wave*4] = sum_sq
    R4_DS_STORE_B32      9, 4, 16                   ; LDS[16+wave*4] = raw_dot
    R4_S_WAIT_DSCNT      0
.sk1:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    ; Lane 0 computes score[b] = raw_dot * rsqrt(sum_sq/H + eps) -> LDS[32 + b*4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk2
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_DS_LOAD_B32       3, 9, 0
    R4_DS_LOAD_B32       5, 9, 4
    R4_DS_LOAD_B32       6, 9, 8
    R4_DS_LOAD_B32       7, 9, 12
    R4_DS_LOAD_B32       4, 9, 16
    R4_DS_LOAD_B32       8, 9, 20
    R4_DS_LOAD_B32       10, 9, 24
    R4_DS_LOAD_B32       11, 9, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     3, R_VSRC(3), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     3, R_VSRC(3), 6
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4, R_VSRC(4), 10

    R4_V_CVT_F32_U32_E32 5, 12
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     3, R_VSRC(3), 5
    R4_V_ADD_F32_E32     3, 14, 3
    R4_V_RSQ_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 3            ; score[b]
    R4_S_LSHL_B32        31, 20, R_IMM(2)
    R4_V_MOV_B32_E32     9, 31
    R4_DS_STORE_B32      9, 4, 32                   ; LDS[32 + b*4] = score[b]
    R4_S_WAIT_DSCNT      0
.sk2:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC1    .blk_score_lp

    ; Lane 0 computes softmax over LDS[32 .. 32 + (N_blk-1)*4] in-place
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sm_done
    R4_V_MOV_B32_LIT     3, 0xFF800000              ; max = -inf
    R4_S_MOV_B32         20, R_IMM(0)
.sm_max_lp:
    R4_S_LSHL_B32        31, 20, R_IMM(2)
    R4_V_MOV_B32_E32     9, 31
    R4_DS_LOAD_B32       4, 9, 32
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 4
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC1    .sm_max_lp

    R4_V_MOV_B32_E32     5, R_IMM(0)                ; sum_exp = 0
    R4_S_MOV_B32         20, R_IMM(0)
.sm_exp_lp:
    R4_S_LSHL_B32        31, 20, R_IMM(2)
    R4_V_MOV_B32_E32     9, 31
    R4_DS_LOAD_B32       4, 9, 32
    R4_S_WAIT_DSCNT      0
    R4_V_SUBREV_F32_E32  4, R_VSRC(3), 4            ; score - max
    R4_V_MUL_F32_LIT     4, 0x3FB8AA3B, 4           ; * log2(e)
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     5, R_VSRC(5), 4
    R4_DS_STORE_B32      9, 4, 32
    R4_S_WAIT_DSCNT      0
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC1    .sm_exp_lp

    R4_V_RCP_F32_E32     5, R_VSRC(5)               ; inv_sum
    R4_S_MOV_B32         20, R_IMM(0)
.sm_norm_lp:
    R4_S_LSHL_B32        31, 20, R_IMM(2)
    R4_V_MOV_B32_E32     9, 31
    R4_DS_LOAD_B32       4, 9, 32
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     4, R_VSRC(4), 5
    R4_DS_STORE_B32      9, 4, 32
    R4_S_WAIT_DSCNT      0
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC1    .sm_norm_lp
.sm_done:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    ; Pass 2: out[j] = sum_b probs[b] * v[b][j]
    R4_S_MOV_B32         21, R_IMM(0)               ; iter = 0
.out_h_lp:
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; acc = 0.0f
    R4_S_MOV_B32         20, R_IMM(0)               ; b = 0
    R4_S_MOV_B32         22, 6
    R4_S_MOV_B32         23, 7
.out_b_lp:
    R4_S_LSHL_B32        31, 20, R_IMM(2)
    R4_V_MOV_B32_E32     9, 31
    R4_DS_LOAD_B32       4, 9, 32                   ; v4 = probs[b]
    R4_GLOBAL_LOAD_B32   5, 1, 22, 0                ; v5 = v[b][j]
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_FMAC_F32_E32    3, R_VSRC(4), 5
    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC1    .out_b_lp

    R4_GLOBAL_STORE_B32  1, 3, 4, 0
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_LT_U32      21, 15
    R4_S_CBRANCH_SCC1    .out_h_lp

    R4_S_ENDPGM
