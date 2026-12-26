; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_argmax_partials.asm
; Multi-Token Argmax Partials Reduction (1 Wave32 per token b = 0..B-1).
; Reduces N (val, id) partials per token into out_id[b], out_val[b].
; Ties break to lowest id (exact batch invariance!).
;
; Kernarg (40B):
;   +0x00: u64 out_id    (u32[B])
;   +0x08: u64 out_val   (float[B])
;   +0x10: u64 pval      (float[B, N])
;   +0x18: u64 pid       (u32[B, N])
;   +0x20: u32 N         (3157 for Muse Glimmer)
;   +0x24: u32 pad
; Launch: block_x = 32, grid_x = B * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_id, s[6:7]=out_val, s[8:9]=pval, s[10:11]=pid
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = N
    R4_S_WAIT_KMCNT      0

    ; Offset pval & pid by tok * N * 4; out_id & out_val by tok * 4
    R4_S_MUL_I32         13, 2, 12
    R4_S_LSHL_B32        13, 13, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 13
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHL_B32        13, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_MOV_B32_LIT     1, 0xF1000000              ; v1 = best_val = -2^99
    R4_V_MOV_B32_LIT     2, 0xFFFFFFFF              ; v2 = best_id
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; v3 = idx = lane

.loop:
    R4_V_CMP_GT_U32_E32  12, 3                      ; vcc = (N > idx)
    R4_S_CBRANCH_VCCZ    .reduce
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0                 ; val
    R4_GLOBAL_LOAD_B32   6, 4, 10, 0                ; id
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_LT_F32_E32  R_VSRC(1), 5               ; best_val < val
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6

    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_V_ADD_NC_U32_E32  3, R_IMM(32), 3
    R4_S_BRANCH          .loop

.reduce:
%assign _stride 16
%rep 5
    R4_V_XOR_B32_E32     4, R_IMM(_stride), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_DS_BPERMUTE_B32   5, 4, 1
    R4_DS_BPERMUTE_B32   6, 4, 2
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_LT_F32_E32  R_VSRC(1), 5
    R4_S_MOV_B32         15, S_VCC_LO
    R4_V_CMP_LT_F32_E32  R_VSRC(5), 1
    R4_S_OR_B32          16, 15, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_VSRC(2), 6
    R4_S_AND_NOT1_B32    16, S_VCC_LO, 16
    R4_S_OR_B32          S_VCC_LO, 15, 16
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
%assign _stride (_stride >> 1)
%endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_GLOBAL_STORE_B32  4, 2, 4, 0
    R4_GLOBAL_STORE_B32  4, 1, 6, 0
    R4_S_ENDPGM
