; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_router_topk4.asm - gfx1250 MiniMax M3.1 128-Expert Top-4 Router
;
; Exact MiniMax M3.1 Flash routing:
;   - score[e] = sigmoid(logit[e])                     (e = 0..127)
;   - sel[e]   = score[e] + e_score_correction_bias[e]
;   - Select Top-4 experts by sel[e]
;   - Renormalize unbiased scores & scale by routed_scaling_factor (2.0f):
;       topk_w[k] = (score[idx[k]] / (sum4 + 1e-15f)) * 2.0f
;   - EP8 local mask: if global_id in [ep_rank*epg, (ep_rank+1)*epg),
;       local_ids[k] = global_id - ep_rank*epg, local_w[k] = topk_w[k]
;     else:
;       local_ids[k] = -1, local_w[k] = 0.0f
;
; 1 Wave32 (block_x = 32), ZERO LDS: each lane owns 4 experts e = lane + 32*j (j=0..3).
;
; Kernarg (48B):
;   +0x00: u64 local_ids_out (i32[4])
;   +0x08: u64 local_w_out   (f32[4])
;   +0x10: u64 logits_in     (f32[128])
;   +0x18: u64 bias_in       (f32[128])
;   +0x20: u32 ep_rank       (0..7)
;   +0x24: u32 experts_per_gpu (16 in EP8; 128 for single-GPU test)
;   +0x28: f32 routed_scale  (2.0f = 0x40000000)
;   +0x2C: u32 _pad
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"

%ifdef MM_T4_PAGED
; T4 multi-sequence paged extension (64 B):
;   +0x30: u64 row_meta (T4RowMeta[M_pad], 16 B/row; seq_slot at +4)
;   +0x38: u32 M_pad
;   +0x3C: u32 _pad2
; Padded rows (seq_slot == 0xFFFFFFFF) skip logit/bias loads and write
; local_ids = [-1, -1, -1, -1], local_w = [0.0f, 0.0f, 0.0f, 0.0f].
GFX1250_KERNEL_DESC 256, 64, 0, 28, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 48, 0, 28, 0, 0x80
%endif
times (256 - 64) db 0

%ifdef MM_T4_PAGED
    R4_S_MOV_B32         3, S_TTMP9                 ; s3 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s[10:11]=bias
    R4_S_LOAD_B96        12, 0, 32                  ; s12=ep_rank, s13=epg, s14=routed_scale
    R4_S_LOAD_B128       24, 0, 48                  ; s[24:25]=row_meta, s26=M_pad
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      3, 26
    R4_S_CBRANCH_SCC1    .t4_row_ok
    R4_S_ENDPGM
.t4_row_ok:
    R4_S_LSHL_B32        48, 3, R_IMM(6)            ; row * 64 (MM_ROUTE_BYTES)
    R4_S_ADD_CO_U32      4, 4, 48
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 48
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        48, 3, R_IMM(9)            ; row * 512 (MM_LOGIT_BYTES)
    R4_S_ADD_CO_U32      8, 8, 48
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    ; Check row_meta[row].seq_slot (+4): neutralize padded rows before any logit read!
    R4_S_LSHL_B32        28, 3, R_IMM(4)
    R4_S_ADD_CO_U32      28, 28, R_IMM(4)
    R4_S_ADD_CO_U32      28, 24, 28
    R4_S_ADD_CO_CI_U32   29, 25, R_IMM(0)
    R4_S_LOAD_B32        28, 28, 0
    R4_S_WAIT_KMCNT      0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_S_CMP_EQ_U32      28, R_NEG(1)
    R4_S_CBRANCH_SCC0    .t4_row_active
    R4_V_MOV_B32_LIT     20, 0xFFFFFFFF             ; local_ids = -1
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; local_w = 0.0f
    R4_S_BRANCH          .store_out
.t4_row_active:
%else
    MM_ROW
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=ids, s[6:7]=w, s[8:9]=logits, s[10:11]=bias
    R4_S_LOAD_B96        12, 0, 32                  ; s12=ep_rank, s13=epg, s14=routed_scale
    R4_S_WAIT_KMCNT      0
    MM_ADVANCE MM_ROUTE_BYTES, 4, 6
    MM_ADVANCE MM_LOGIT_BYTES, 8
%endif

    R4_S_MUL_I32         15, 12, 13                 ; s15 = lo = ep_rank * epg
    R4_S_ADD_CO_U32      16, 15, 13                 ; s16 = hi = lo + epg
    R4_S_MOV_B32_LIT     17, 0xBFB8AA3B             ; -log2(e)

    ; Load 4 logits -> v[8:11], 4 biases -> v[12:15]
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_GLOBAL_LOAD_B32   8,  1, 8,  0
    R4_GLOBAL_LOAD_B32   9,  1, 8,  128
    R4_GLOBAL_LOAD_B32   10, 1, 8,  256
    R4_GLOBAL_LOAD_B32   11, 1, 8,  384
    R4_GLOBAL_LOAD_B32   12, 1, 10, 0
    R4_GLOBAL_LOAD_B32   13, 1, 10, 128
    R4_GLOBAL_LOAD_B32   14, 1, 10, 256
    R4_GLOBAL_LOAD_B32   15, 1, 10, 384
    R4_S_WAIT_LOADCNT    0

    ; score[e] = sigmoid(logit[e]) in v[8:11]; sel[e] = score[e] + bias[e] in v[12:15]
    %assign _j 0
    %rep 4
    R4_V_MUL_F32_E32     (8 + _j), 17, (8 + _j)
    R4_V_EXP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    R4_V_ADD_F32_E32     (8 + _j), R_F1, (8 + _j)
    R4_V_RCP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    R4_V_ADD_F32_E32     (12 + _j), R_VSRC(8 + _j), (12 + _j)
    %assign _j _j + 1
    %endrep

    ; 4 rounds of Top-1 selection
    R4_S_MOV_B32         18, R_IMM(0)               ; k = 0
    R4_S_MOV_B32         19, R_IMM(4)               ; 4
    R4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; -FLT_MAX
    R4_V_MOV_B32_LIT     20, 0xFFFFFFFF             ; local_id[lane] = -1
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; local_score[lane] = 0.0f
    R4_V_MOV_B32_E32     22, R_IMM(0)               ; global sum4 = 0.0f

.top4_lp:
    ; Local argmax across lane's 4 slots -> (v4=best_sel, v5=best_id, v6=best_score)
    R4_V_MOV_B32_E32     4, R_VSRC(12)
    R4_V_MOV_B32_E32     5, R_VSRC(0)
    R4_V_MOV_B32_E32     6, R_VSRC(8)
    R4_V_MOV_B32_E32     16, R_VSRC(0)

    %assign _j 1
    %rep 3
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    R4_V_CMP_GT_F32_E32  R_VSRC(12 + _j), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), (12 + _j)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 16
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    ; Wave32 cross-lane argmax via 5 XOR bpermutes
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   17, 16, 4
    R4_DS_BPERMUTE_B32   18, 16, 5
    R4_DS_BPERMUTE_B32   7,  16, 6
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 18
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7
    %assign _xor _xor >> 1
    %endrep

    ; Broadcast canonical lane-0 winner (win_id, win_score) before sum4 and masking.
    ; Under exact score ties, different lanes can hold different winning IDs after
    ; strict-GT XOR reductions; broadcasting prevents masking multiple tied slots
    ; or accumulating mismatched per-lane unbiased scores.
    R4_V_READFIRSTLANE_B32 20, 5                    ; s20 = win_id
    R4_V_READFIRSTLANE_B32 21, 6                    ; s21 = win_score

    ; Accumulate global sum4 += win_score
    R4_V_ADD_F32_E32     22, 21, 22

    ; Mask only the canonical winning slot (s20) in v[12:15]
    R4_V_MOV_B32_E32     16, R_VSRC(0)
    %assign _j 0
    %rep 4
    %if _j > 0
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    %endif
    R4_V_CMP_EQ_U32_E32  20, 16
    R4_V_CNDMASK_B32_E32 (12 + _j), R_VSRC(12 + _j), 19
    %assign _j _j + 1
    %endrep

    ; Record canonical winner in lane k (if local to this EP rank)
    R4_S_CMP_GE_U32      20, 15
    R4_S_CBRANCH_SCC0    .not_local
    R4_S_CMP_LT_U32      20, 16
    R4_S_CBRANCH_SCC0    .not_local
    R4_S_SUB_CO_U32      22, 20, 15                 ; s22 = local_id = win_id - lo
    R4_V_MOV_B32_E32     23, 22                     ; v23 = local_id
    R4_V_MOV_B32_E32     16, 21                     ; v16 = win_score
    R4_V_CMP_EQ_U32_E32  18, 0                      ; lane == k?
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 23
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 16
.not_local:
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC1    .top4_lp

    ; Renormalize & scale by routed_scale (2.0f)
    R4_V_ADD_F32_LIT     22, 0x26AD7F29, 22         ; sum4 + 1e-15f
    R4_V_RCP_F32_E32     22, R_VSRC(22)
    R4_V_MUL_F32_E32     22, 14, 22                 ; routed_scale / sum4
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22

    ; Lanes 0..3 store local_ids[0..3] and local_w[0..3]
.store_out:
    R4_V_CMP_GT_U32_E32  R_IMM(4), 0
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_GLOBAL_STORE_B32  1, 20, 4, 0
    R4_GLOBAL_STORE_B32  1, 21, 6, 0
.done:
    R4_S_ENDPGM
