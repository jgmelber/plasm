; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_router_288.asm - gfx1250-strict 288-Expert Router
;
; Exact Glm5NextTextTopkRouter (288 experts, top-8, n_group=1, topk_group=1):
;   - score[e] = sigmoid(logit[e])
;   - sel[e]   = score[e] + e_score_correction_bias[e]
;   - Top-8 selection by sel[e], gathering unbiased score[e]
;   - topk_w[k] = (win_score[k] / (sum8 + 1e-20f)) * 2.5f
;   - EP2 local-expert mask: local_id = (id in [lo, hi)) ? (id - lo) : -1
;
; 1 Wave32 (32 lanes), 9 experts per lane (32 * 9 = 288 exact!).
;
; Kernarg (48B):
;   +0x00: u64 local_ids_out    (i32[8])
;   +0x08: u64 local_w_out      (f32[8])
;   +0x10: u64 logits_in        (f32[288])
;   +0x18: u64 bias_in          (f32[288])
;   +0x20: u32 ep_rank          (0 or 1)
;   +0x24: u32 experts_per_gpu  (144 for EP2, 288 for 1-GPU)
;   +0x28: f32 routed_scale     (0x40200000 = 2.5f)
;   +0x2C: u32 _pad
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 36, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s[10:11]=bias
    R4_S_LOAD_B128       12, 0, 32                  ; s12=ep_rank, s13=epg, s14=routed_scale
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         15, 12, 13                 ; s15 = lo = ep_rank * epg
    R4_S_ADD_CO_U32      16, 15, 13                 ; s16 = hi = lo + epg

    ; Load 9 logits into v[8..16] and 9 biases into v[24..32]
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    %assign _j 0
    %rep 9
    R4_GLOBAL_LOAD_B32   (8 + _j),  1, 8,  (_j * 128)
    R4_GLOBAL_LOAD_B32   (24 + _j), 1, 10, (_j * 128)
    %assign _j _j + 1
    %endrep
    R4_S_MOV_B32_LIT     17, 0xBFB8AA3B             ; -log2(e)
    R4_S_WAIT_LOADCNT    0

    ; score[e] = sigmoid(logit[e]) in v[8..16], sel[e] = score[e] + bias[e] in v[24..32]
    %assign _j 0
    %rep 9
    R4_V_MUL_F32_E32     (8 + _j), 17, (8 + _j)
    R4_V_EXP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    R4_V_ADD_F32_E32     (8 + _j), R_F1, (8 + _j)
    R4_V_RCP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    R4_V_ADD_F32_E32     (24 + _j), R_VSRC(8 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep

    ; Iterative Top-8 selection on v[24..32]
    R4_S_MOV_B32         18, R_IMM(0)               ; k = 0
    R4_S_MOV_B32         19, R_IMM(8)
    R4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; -FLT_MAX
    R4_V_MOV_B32_LIT     20, 0xFFFFFFFF             ; local_id[lane] = -1
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; local_score[lane] = 0.0f
    R4_V_MOV_B32_E32     22, R_IMM(0)               ; sum8 = 0.0f

.top8_lp:
    R4_V_MOV_B32_E32     4, R_VSRC(24)              ; best_sel
    R4_V_MOV_B32_E32     5, R_VSRC(0)               ; best_id
    R4_V_MOV_B32_E32     6, R_VSRC(8)               ; best_score
    R4_V_MOV_B32_E32     17, R_VSRC(0)              ; cur_id = lane

    %assign _j 1
    %rep 8
    R4_V_ADD_NC_U32_E32  17, R_IMM(32), 17
    R4_V_CMP_GT_F32_E32  R_VSRC(24 + _j), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), (24 + _j)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 17
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    ; Wave32 XOR bpermute argmax across 32 lanes
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     17, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 17
    R4_DS_BPERMUTE_B32   2,  17, 4
    R4_DS_BPERMUTE_B32   3,  17, 5
    R4_DS_BPERMUTE_B32   7,  17, 6
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 3
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7
    %assign _xor _xor / 2
    %endrep

    R4_V_READFIRSTLANE_B32 20, 5                    ; s20 = win_id
    R4_V_READFIRSTLANE_B32 21, 6                    ; s21 = win_score

    ; Mask out winner from v[24..32]
    R4_V_MOV_B32_E32     17, R_VSRC(0)
    %assign _j 0
    %rep 9
    R4_V_CMP_EQ_U32_E32  20, 17
    R4_V_CNDMASK_B32_E32 (24 + _j), R_VSRC(24 + _j), 19
    %if _j < 8
    R4_V_ADD_NC_U32_E32  17, R_IMM(32), 17
    %endif
    %assign _j _j + 1
    %endrep

    ; Accumulate sum8 += win_score
    R4_V_ADD_F32_E32     22, 21, 22

    ; Record in lane k (if win_id in [lo, hi), store local_id = win_id - lo and win_score)
    R4_S_CMP_GE_U32      20, 15
    R4_S_CBRANCH_SCC0    .not_local
    R4_S_CMP_LT_U32      20, 16
    R4_S_CBRANCH_SCC0    .not_local
    R4_S_SUB_CO_U32      22, 20, 15                 ; s22 = local_id
    R4_V_MOV_B32_E32     2, 22
    R4_V_MOV_B32_E32     3, 21
    R4_V_CMP_EQ_U32_E32  18, 0
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 2
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 3
.not_local:
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC1    .top8_lp

    ; Normalize weights: w = (local_score / (sum8 + 1e-20f)) * routed_scale (2.5f)
    R4_S_MOV_B32_LIT     23, 0x1E3CE508             ; 1e-20f
    R4_V_ADD_F32_E32     22, 23, 22
    R4_V_RCP_F32_E32     22, R_VSRC(22)
    R4_V_MUL_F32_E32     22, 14, 22                 ; routed_scale / (sum8 + 1e-20)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22

    ; Lanes 0..7 store local_ids_out[lane] and local_w_out[lane]
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_GLOBAL_STORE_B32  1, 20, 4, 0
    R4_GLOBAL_STORE_B32  1, 21, 6, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
