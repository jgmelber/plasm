; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kimi_k3/kernels/k_lmhead_argmax_k3.asm - gfx1250-strict Vocab Argmax
;
; Finds argmax over logits[0..V-1] (single Wave32, block_x=32, LDS=256B):
;   out_tok[0] = base_tok + best_local_idx
;   out_val[0] = best_val
;
; Kernarg (32B):
;   +0x00: u64 out_tok   (u32[1])
;   +0x08: u64 out_val   (f32[1])
;   +0x10: u64 logits    (f32[V])
;   +0x18: u32 V         (20480 per GPU TP8 or 163840 full)
;   +0x1C: u32 base_tok  (gpu_rank * 20480)
; Launch: block_x = 32, grid_x = 32, lds_bytes = 256
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 256, 12, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_tok, s[6:7]=out_val, s[8:9]=logits, s10=V, s11=base
    R4_S_WAIT_KMCNT      0

    R4_V_MOV_B32_LIT     1, 0xFF800000              ; v1 = best_val = -inf
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = best_idx = 0
    R4_S_MOV_B32         12, R_IMM(0)               ; base = 0

.lp:
    R4_V_ADD_NC_U32_E32  3, 12, 0                   ; v3 = idx = base + lane
    R4_V_CMP_GT_U32_E32  10, 3
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0                 ; logits[idx]
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_LT_F32_E32  R_VSRC(1), 5               ; vcc = (best_val < logits[idx])
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3
.sk:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_S_ADD_CO_U32      12, 12, R_IMM(32)
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .lp

    ; Store all 32 lane bests to LDS: [0..127]=vals, [128..255]=idxs
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 0
    R4_DS_STORE_B32      4, 1, 0
    R4_DS_STORE_B32      4, 2, 128
    R4_S_WAIT_DSCNT      0

    ; Lane 0 reduces 32 entries
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_MOV_B32         12, R_IMM(1)
.red_lp:
    R4_S_LSHL_B32        14, 12, R_IMM(2)
    R4_V_MOV_B32_E32     4, 14
    R4_DS_LOAD_B32       5, 4, 0
    R4_DS_LOAD_B32       6, 4, 128
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_LT_F32_E32  R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_CMP_LT_U32      12, R_IMM(32)
    R4_S_CBRANCH_SCC1    .red_lp

    R4_V_ADD_NC_U32_E32  2, 11, 2                   ; + base_tok
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_GLOBAL_STORE_B32  4, 2, 4, 0                 ; out_tok[0]
    R4_GLOBAL_STORE_B32  4, 1, 6, 0                 ; out_val[0]
.done:
    R4_S_ENDPGM
