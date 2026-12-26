; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_moe_router_fast.asm - RDNA4 (gfx1201) Zero-Barrier MoE Router
;
; 1 Wave32 (32 threads) per token, 0 bytes LDS, ZERO s_barriers!
; Each lane owns 8 experts: lane + k*32 (k = 0..7) in VGPRs v2..v9.
; Replaces 88-barrier 256-thread LDS tree reduction with 100% VGPR-resident Wave32!
;
; Kernarg (24B, identical to k_moe_router.asm): { u64 topk_ids, u64 topk_w, u64 logits }
; Launch: block_x = 32, grid_x = B * 32 (256 for B=8), lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..7)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=topk_ids, s[6:7]=topk_w
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=logits
    R4_S_WAIT_KMCNT      0

    ; Offset topk_ids & topk_w by tok*32, logits by tok*1024
    R4_S_LSHL_B32        12, 2, R_IMM(5)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        12, 2, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Load 256 logits (8 per lane, coalesced 128B per load) -> v2..v9
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0
    R4_GLOBAL_LOAD_B32   3, 1, 8, 128
    R4_GLOBAL_LOAD_B32   4, 1, 8, 256
    R4_GLOBAL_LOAD_B32   5, 1, 8, 384
    R4_GLOBAL_LOAD_B32   6, 1, 8, 512
    R4_GLOBAL_LOAD_B32   7, 1, 8, 640
    R4_GLOBAL_LOAD_B32   8, 1, 8, 768
    R4_GLOBAL_LOAD_B32   9, 1, 8, 896
    R4_S_WAIT_LOADCNT    0

    ; 1. Max across 8 VGPRs per lane -> v10, then Wave32 max reduction
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(2), 3
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(4), 5
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(6), 7
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(8), 9
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 12

%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_st), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 13
%assign _st (_st >> 1)
%endrep

    ; 2. exp(logit - max) & sum reduction -> v11
    R4_V_MOV_B32_E32     11, R_IMM(0)
%assign _k 0
%rep 8
    R4_V_SUB_F32_E32     (2 + _k), R_VSRC(2 + _k), 10
    R4_V_MUL_F32_LIT     (2 + _k), 0x3FB8AA3B, (2 + _k)
    R4_V_EXP_F32_E32     (2 + _k), R_VSRC(2 + _k)
    R4_V_ADD_F32_E32     11, R_VSRC(11), (2 + _k)
%assign _k (_k + 1)
%endrep

%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_st), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 11
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     11, R_VSRC(11), 13
%assign _st (_st >> 1)
%endrep

    R4_V_RCP_F32_E32     11, R_VSRC(11)
%assign _k 0
%rep 8
    R4_V_MUL_F32_E32     (2 + _k), R_VSRC(2 + _k), 11
%assign _k (_k + 1)
%endrep

    ; 3. Iteratively select top-8 (k = 0..7) in registers (ZERO barriers, ZERO LDS!)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = w_sum = 0.0f
    R4_V_MOV_B32_E32     17, R_FN1                  ; v17 = -1.0f
    R4_S_MOV_B32         14, R_IMM(0)               ; s14 = k = 0

.topk_lp:
    ; Local best across v2..v9 -> (v10 = best_p, v11 = best_id)
    R4_V_MOV_B32_E32     10, R_VSRC(2)
    R4_V_MOV_B32_E32     11, R_VSRC(0)
    R4_V_MOV_B32_E32     12, R_VSRC(0)
%assign _k 1
%rep 7
    R4_V_ADD_NC_U32_E32  12, R_IMM(32), 12
    R4_V_CMP_GT_F32_E32  R_VSRC(2 + _k), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), (2 + _k)
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 12
%assign _k (_k + 1)
%endrep

    ; Wave32 argmax reduction across 32 lanes
%assign _st 16
%rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_st), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   13, 16, 10
    R4_DS_BPERMUTE_B32   14, 16, 11
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(13), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 13
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 14
%assign _st (_st >> 1)
%endrep

    ; Broadcast lane 0's winning best_id to all lanes (s16) & store from lane 0
    R4_V_READFIRSTLANE_B32 16, 11
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_LSHL_B32        15, 14, R_IMM(2)           ; k * 4
    R4_V_MOV_B32_E32     18, 15
    R4_GLOBAL_STORE_B32  18, 11, 4, 0               ; topk_ids[k] = best_id
    R4_GLOBAL_STORE_B32  18, 10, 6, 0               ; topk_w[k] = best_p
    R4_V_ADD_F32_E32     15, R_VSRC(15), 10         ; w_sum += best_p
    R4_S_MOV_B32         S_EXEC_LO, 13

    ; Mask out picked expert (s16) -> -1.0f across v2..v9
    R4_V_MOV_B32_E32     12, R_VSRC(0)
%assign _k 0
%rep 8
    R4_V_CMP_EQ_U32_E32  16, 12
    R4_V_CNDMASK_B32_E32 (2 + _k), R_VSRC(2 + _k), 17
    %if _k < 7
        R4_V_ADD_NC_U32_E32 12, R_IMM(32), 12
    %endif
%assign _k (_k + 1)
%endrep

    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, R_IMM(8)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; 4. Normalize topk_w[0..7] /= w_sum (lanes 0..7)
    R4_V_READFIRSTLANE_B32 16, 15                   ; s16 = w_sum from lane 0
    R4_S_WAIT_STORECNT   0
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lane < 8
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_GLOBAL_LOAD_B32   11, 1, 6, 0                ; topk_w[lane]
    R4_V_RCP_F32_E32     10, 16                     ; 1.0f / w_sum
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     11, R_VSRC(11), 10
    R4_GLOBAL_STORE_B32  1, 11, 6, 0
    R4_S_ENDPGM
