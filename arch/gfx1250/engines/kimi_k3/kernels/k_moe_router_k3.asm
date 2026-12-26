; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_moe_router_k3.asm - gfx1250-strict Kimi K3 Top-16 MoE Router
;
; Implements exact KimiMoEGate (num_experts=896, top_k=16, sigmoid + bias, renorm):
;   scores[e] = sigmoid(logits[e])
;   choice[e] = scores[e] + bias[e]
;   Select top-16 experts by choice[e] (noaux_tc, num_expert_group=1)
;   weight[k] = scores[idx[k]] / (sum(scores[idx[0..15]]) + 1e-20) * scaling
;
; Single Wave32 (block_x=32), LDS = 7168 bytes (896 scores + 896 choice F32s).
;
; Kernarg (48B):
;   +0x00: u64 topk_idx_out (u32[16])
;   +0x08: u64 topk_w_out   (f32[16])
;   +0x10: u64 logits_f32   (f32[N_exp])
;   +0x18: u64 bias_f32     (f32[N_exp])
;   +0x20: u32 N_exp        (896)
;   +0x24: u32 top_k        (16)
;   +0x28: f32 scaling      (1.0f = 0x3F800000)
;   +0x2C: u32 _pad
; Launch: block_x = 32, grid_x = 32, lds_bytes = 7168
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 7168, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=idx, s[6:7]=w, s[8:9]=logits, s[10:11]=bias
    R4_S_LOAD_B128       12, 0, 32                  ; s12=N_exp, s13=top_k, s14=scaling
    R4_S_WAIT_KMCNT      0

    ; Pass 1: all 32 lanes cooperatively compute scores & choice into LDS
    ; LDS[0..3583]    = scores[0..895]
    ; LDS[3584..7167] = choice[0..895]
    R4_S_MOV_B32         15, R_IMM(0)               ; base = 0
    R4_S_MOV_B32_LIT     16, 3584                   ; byte offset to choice[]
.sc_lp:
    R4_V_ADD_NC_U32_E32  1, 15, 0                   ; v1 = e = base + lane
    R4_V_CMP_GT_U32_E32  12, 1                      ; vcc = (N_exp > e)
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sc_sk
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; e * 4
    R4_GLOBAL_LOAD_B32   3, 2, 8, 0                 ; logits[e]
    R4_GLOBAL_LOAD_B32   4, 2, 10, 0                ; bias[e]
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)               ; scores[e]
    R4_V_ADD_F32_E32     4, R_VSRC(3), 4            ; choice[e]
    R4_DS_STORE_B32      2, 3, 0
    R4_DS_STORE_B32      2, 4, 3584
    R4_S_WAIT_DSCNT      0
.sc_sk:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_ADD_CO_U32      15, 15, R_IMM(32)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .sc_lp

    ; Pass 2: Lane 0 performs exact top-k selection (16 passes over 896 LDS entries)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_MOV_B32_E32     10, R_IMM(0)               ; v10 = sum_w = 0.0f
    R4_S_MOV_B32         18, R_IMM(0)               ; k = 0
.tk_lp:
    R4_V_MOV_B32_LIT     5, 0xFF800000              ; best_val = -inf
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; best_idx = 0
    R4_S_MOV_B32         19, R_IMM(0)               ; e = 0
.scan_lp:
    R4_S_LSHL_B32        20, 19, R_IMM(2)
    R4_V_MOV_B32_E32     2, 20
    R4_DS_LOAD_B32       3, 2, 3584                 ; choice[e]
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_LT_F32_E32  R_VSRC(5), 3               ; vcc = (best_val < choice[e])
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 3
    R4_V_MOV_B32_E32     7, 19
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, 12
    R4_S_CBRANCH_SCC1    .scan_lp

    ; Mask out chosen expert in LDS choice[] = -inf, load its score
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 6
    R4_V_MOV_B32_LIT     8, 0xFF800000
    R4_DS_STORE_B32      2, 8, 3584
    R4_DS_LOAD_B32       9, 2, 0                    ; scores[best_idx]
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     10, R_VSRC(10), 9          ; sum_w += score
    R4_S_LSHL_B32        20, 18, R_IMM(2)
    R4_V_MOV_B32_E32     11, 20
    R4_GLOBAL_STORE_B32  11, 6, 4, 0                ; topk_idx[k] = best_idx
    R4_GLOBAL_STORE_B32  11, 9, 6, 0                ; topk_w[k] = raw score
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 13
    R4_S_CBRANCH_SCC1    .tk_lp

    ; Renormalize top-k weights: w[k] = w[k] / (sum_w + 1e-20) * scaling
    R4_S_WAIT_STORECNT   0
    R4_V_ADD_F32_LIT     10, 0x1E3CE508, 10         ; + 1e-20f
    R4_V_RCP_F32_E32     10, R_VSRC(10)
    R4_V_MUL_F32_E32     10, 14, 10                 ; scaling / (sum_w + 1e-20)
    R4_S_MOV_B32         18, R_IMM(0)
.rn_lp:
    R4_S_LSHL_B32        20, 18, R_IMM(2)
    R4_V_MOV_B32_E32     11, 20
    R4_GLOBAL_LOAD_B32   9, 11, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     9, R_VSRC(9), 10
    R4_GLOBAL_STORE_B32  11, 9, 6, 0
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 13
    R4_S_CBRANCH_SCC1    .rn_lp
.done:
    R4_S_ENDPGM
