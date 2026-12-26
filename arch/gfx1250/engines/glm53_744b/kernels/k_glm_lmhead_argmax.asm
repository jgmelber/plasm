; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_lmhead_argmax.asm - gfx1250-strict Local Argmax
;
; Computes Wave32 argmax over TP8-sharded vocab (19360 F32 logits/GPU, exact
; multiple of 32: 19360 = 605 * 32).
;
; Kernarg (32B):
;   +0x00: u64 out_val      (f32[1])
;   +0x08: u64 out_idx      (u32[1]: global token ID = vocab_offset + local_idx)
;   +0x10: u64 logits_in    (f32[vocab_local])
;   +0x18: u32 vocab_local  (19360, multiple of 32)
;   +0x1C: u32 vocab_offset (tp_rank * 19360)
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=vloc, s11=voff
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        12, 10, R_IMM(5)           ; n_iters = vocab_local / 32
    R4_S_MOV_B32_LIT     13, 128                    ; 32 * 4B
    R4_S_MOV_B32         14, R_IMM(32)

    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; best_val = -1e30f
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; best_idx = 0
    R4_V_MOV_B32_E32     1, R_VSRC(0)               ; idx = lane
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0             ; lane * 4

.lp:
    G1250_GLOBAL_LOAD_B32_DEV 4, 5, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1

    R4_V_ADD_NC_U32_E32  1, 14, 1
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      12, 12, R_IMM(1)
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .lp

    ; Wave32 XOR bpermute argmax
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     10, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   11, 10, 2
    R4_DS_BPERMUTE_B32   12, 10, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(11), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 11
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 12
    %assign _xor _xor >> 1
    %endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 15, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_ADD_NC_U32_E32  3, 11, 3                   ; global_idx = vocab_offset + best_idx
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 6, 0
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
