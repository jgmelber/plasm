; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_router.asm - Ergo 256-Expert Sigmoid Top-8 Router
;
; Implements exact ErgoTopkRouter:
;   - score[e] = sigmoid(logit[e])
;   - sel[e]   = score[e] + router_bias[e]
;   - Top-8 selection by sel[e], gathering unbiased score[e] for each winner
;   - sum8     = sum(win_score[0..7]) + 1e-20f
;   - topk_w[k] = (win_score[k] / sum8) * routed_scaling_factor (sqrt(8))
;   - EP4 local-expert mask: outputs local_id in 0..63 or -1, and w or 0.0f
;
; Kernarg (48B):
;   +0x00: u64 local_ids_out    (i32[B, 8])
;   +0x08: u64 local_w_out      (f32[B, 8])
;   +0x10: u64 logits_in        (f32[B, 256])
;   +0x18: u32 ep_rank          (0..3)
;   +0x1C: u32 experts_per_gpu  (64)
;   +0x20: f32 routed_scale     (0x403504F3 = sqrt(8))
;   +0x24: u32 B                (batch size)
;   +0x28: u64 router_bias      (f32[256])
; Launch: block_x = 32, grid_x = B * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s10=rank, s11=epg
    R4_S_LOAD_B64        12, 0, 32                  ; s12=routed_scale, s13=B
    R4_S_LOAD_B64        24, 0, 40                  ; s[24:25]=router_bias
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 13
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    R4_S_LSHL_B32        14, 2, R_IMM(10)           ; tok * 1024
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_LSHL_B32        14, 2, R_IMM(5)            ; tok * 32
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         14, 10, 11                 ; s14 = lo = ep_rank * epg
    R4_S_ADD_CO_U32      15, 14, 11                 ; s15 = hi = lo + epg

    ; Load 8 logits per lane: e = lane + 32*j
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B32   8,  1, 8, 0
    R4_GLOBAL_LOAD_B32   9,  1, 8, 128
    R4_GLOBAL_LOAD_B32   10, 1, 8, 256
    R4_GLOBAL_LOAD_B32   11, 1, 8, 384
    R4_GLOBAL_LOAD_B32   12, 1, 8, 512
    R4_GLOBAL_LOAD_B32   13, 1, 8, 640
    R4_GLOBAL_LOAD_B32   14, 1, 8, 768
    R4_GLOBAL_LOAD_B32   15, 1, 8, 896
    R4_S_MOV_B32_LIT     16, 0xBFB8AA3B             ; -log2(e)
    R4_S_WAIT_LOADCNT    0

    ; Step 1: score[e] = sigmoid(logit[e]) in v[8:15]
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (8 + _j), 16, (8 + _j)
    R4_V_EXP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    R4_V_ADD_F32_E32     (8 + _j), R_F1, (8 + _j)
    R4_V_RCP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep

    ; Step 2: sel[e] = score[e] + router_bias[e] in v[24:31]
    R4_GLOBAL_LOAD_B32   24, 1, 24, 0
    R4_GLOBAL_LOAD_B32   25, 1, 24, 128
    R4_GLOBAL_LOAD_B32   26, 1, 24, 256
    R4_GLOBAL_LOAD_B32   27, 1, 24, 384
    R4_GLOBAL_LOAD_B32   28, 1, 24, 512
    R4_GLOBAL_LOAD_B32   29, 1, 24, 640
    R4_GLOBAL_LOAD_B32   30, 1, 24, 768
    R4_GLOBAL_LOAD_B32   31, 1, 24, 896
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (24 + _j), R_VSRC(8 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep

    ; Step 3: Iterative Top-8 selection on v[24:31]
    R4_S_MOV_B32         18, R_IMM(0)               ; k = 0
    R4_S_MOV_B32         19, R_IMM(8)               ; 8
    R4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; -FLT_MAX
    R4_V_MOV_B32_LIT     20, 0xFFFFFFFF             ; local_id[lane] = -1
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; local_score[lane] = 0.0f
    R4_V_MOV_B32_E32     22, R_IMM(0)               ; sum8 = 0.0f

.top8_lp:
    R4_V_MOV_B32_E32     4, R_VSRC(24)              ; best_sel
    R4_V_MOV_B32_E32     5, R_VSRC(0)               ; best_id
    R4_V_MOV_B32_E32     6, R_VSRC(8)               ; best_score
    R4_V_MOV_B32_E32     16, R_VSRC(0)

    %assign _j 1
    %rep 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    R4_V_CMP_GT_F32_E32  R_VSRC(24 + _j), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), (24 + _j)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 16
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    ; Wave32 XOR bpermute argmax across 32 lanes
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   17, 16, 4                  ; peer_sel
    R4_DS_BPERMUTE_B32   18, 16, 5                  ; peer_id
    R4_DS_BPERMUTE_B32   23, 16, 6                  ; peer_score
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 18
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 23
    %assign _xor _xor >> 1
    %endrep

    ; Winner in lane 0 -> broadcast to s20 (win_id), s21 (win_score)
    R4_V_READFIRSTLANE_B32 20, 5
    R4_V_READFIRSTLANE_B32 21, 6

    ; Accumulate sum8 += win_score
    R4_V_ADD_F32_E32     22, 21, 22

    ; Record winner in lane k if local (lo <= win_id < hi)
    R4_S_CMP_GE_U32      20, 14
    R4_S_CBRANCH_SCC0    .not_local
    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC0    .not_local
    R4_S_SUB_CO_U32      22, 20, 14                 ; s22 = local_id = win_id - lo
    R4_V_CMP_EQ_U32_E32  18, 0                      ; lane == k?
    R4_V_MOV_B32_E32     17, 22
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 17
    R4_V_MOV_B32_E32     17, 21
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 17
.not_local:

    ; Mask winning slot to -FLT_MAX in v[24:31]
    R4_V_MOV_B32_E32     16, R_VSRC(0)
    %assign _j 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  20, 16
    R4_V_CNDMASK_B32_E32 (24 + _j), R_VSRC(24 + _j), 19
    %if _j < 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    %endif
    %assign _j _j + 1
    %endrep

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC1    .top8_lp

    ; Step 4: Renormalize & multiply by routed_scaling_factor (sqrt(8))
    R4_V_ADD_F32_LIT     22, 0x1E3CE508, 22         ; sum8 + 1e-20f
    R4_V_RCP_F32_E32     22, R_VSRC(22)             ; inv_sum8
    R4_V_MUL_F32_E32     22, 12, 22                 ; inv_sum8 * sqrt(8)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22         ; scaled topk_w

    ; Lanes 0..7 store local_ids_out[0..7] & local_w_out[0..7]
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_GLOBAL_STORE_B32  1, 20, 4, 0
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 21, 6, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
