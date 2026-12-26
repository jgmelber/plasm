; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/engines/dense/k_argmax.asm - RDNA4 (gfx1201) Greedy Vocab Argmax
;
; Computes: out_idx[0] = argmax_{i=0..V-1} logits[i]
; Kernarg (24 bytes):
;   +0x00 : u64 out_idx  (u32[1])
;   +0x08 : u64 logits   (float[V])
;   +0x10 : u32 V
; Launch: block_x = 256, grid_x = 256 (1 workgroup), lds_bytes = 2048
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 2048, 16, 0, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, v0 = tid_x (0..255)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_idx, s[6:7]=logits
    R4_S_LOAD_B32        8, 0, 16                   ; s8=V
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     13, 256                    ; stride 256
    R4_V_MOV_B32_LIT     1, 0xF1000000              ; v1 = best_val = -2^99
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = best_idx = 0
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; v3 = idx = tid

.scan_loop:
    R4_V_CMP_GT_U32_E32  8, 3                       ; vcc_lo = (V > idx)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_exit
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 6, 0                 ; v5 = logits[idx]
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1               ; vcc_lo = (v5 > best_val)
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5            ; update best_val
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3            ; update best_idx
    R4_V_ADD_NC_U32_E32  3, 13, 3                   ; idx += 256
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .scan_loop
.scan_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14

    ; Store local (best_val, best_idx) to LDS: vals at +0, idxs at +1024
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; v6 = tid * 4
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; LDS tree reduction: stride = 128 down to 1
    R4_S_MOV_B32_LIT     15, 128
.red_loop:
    R4_V_CMP_GT_U32_E32  15, 0                      ; tid < stride
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7             ; (tid + stride) * 4
    R4_DS_LOAD_B32       8, 7, 0                    ; other_val
    R4_DS_LOAD_B32       9, 7, 1024                 ; other_idx
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1               ; other_val > best_val
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_loop

    ; Thread 0 writes out_idx[0]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_GLOBAL_STORE_B32  7, 2, 4, 0
    R4_S_ENDPGM
