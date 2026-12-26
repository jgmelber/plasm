; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_argmax_partials.asm - RDNA4 (gfx1201) Stage-2 Argmax
; Reduces n_chunks (e.g. 1940 or 512/515) (val, idx) partials per token ->
; u32 out_idx[t] for B tokens in 1 single dispatch (1 WG per token).
;
; Kernarg (32B):
;   +0x00: u64 out_idx   (u32[B])
;   +0x08: u64 in_val    (f32[B * n_chunks], stride n_chunks * 4)
;   +0x10: u64 in_idx    (u32[B * n_chunks], stride n_chunks * 4)
;   +0x18: u32 n_chunks  (number of partial chunks per token)
;   +0x1C: u32 reserved
;
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 2048
; VGPRs: 16
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 2048, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = t (token id: 0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_idx, s[6:7]=in_val, s[8:9]=in_idx, s10=n_chunks
    R4_S_WAIT_KMCNT      0

    ; Advance in_val and in_idx by t * n_chunks * 4
    R4_S_MUL_I32         12, 2, 10                  ; t * n_chunks
    R4_S_LSHL_B32        12, 12, R_IMM(2)           ; * 4 bytes
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     13, 256                    ; stride = 256
    R4_V_MOV_B32_LIT     1, 0xF1000000              ; best_val = -2^99
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; best_idx = 0
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; i = tid (0..255)

.scan_lp:
    R4_V_CMP_GT_U32_E32  10, 3                      ; vcc = (n_chunks > i)
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_exit
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3             ; i * 4
    R4_GLOBAL_LOAD_B32   5, 4, 6, 0                 ; val
    R4_GLOBAL_LOAD_B32   10, 4, 8, 0                ; idx
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1               ; vcc = (val > best_val)
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 10
    R4_V_ADD_NC_U32_E32  3, 13, 3                   ; i += 256
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BRANCH          .scan_lp
.scan_exit:
    R4_S_MOV_B32         S_EXEC_LO, 14

    ; 256 -> 1 LDS tree reduction
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; tid * 4
    R4_DS_STORE_B32      6, 1, 0
    R4_DS_STORE_B32      6, 2, 1024
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     15, 128
.red_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 0
    R4_DS_LOAD_B32       9, 7, 1024
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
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
    R4_S_CBRANCH_SCC0    .red_lp

    ; Lane 0 writes out_idx[t]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        16, 2, R_IMM(2)            ; t * 4
    R4_V_MOV_B32_E32     7, 16
    R4_GLOBAL_STORE_B32  7, 2, 4, 0

.done:
    R4_S_ENDPGM
