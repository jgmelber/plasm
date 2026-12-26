; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_row_nll.asm
; Per-row log-sum-exp and target logit (teacher-forced NLL = lse - logit[target]).
;
; One WG (256 threads) per row. Pass 1: per-thread max over a strided slice, combined by
; thread 0 in index order; pass 2: per-thread sum of exp(x - max) in F32, combined by
; thread 0 in index order (deterministic); lse = max + ln(sum).
; Writes out[row] = { f32 lse, f32 logit[target[row]] }.
;
; Kernarg (32B):
;   +0x00: u64 logits   (f32[R, V], stride V * 4 B)
;   +0x08: u64 target   (u32[R])
;   +0x10: u64 out      (f32[R, 2])
;   +0x18: u32 V
;   +0x1C: u32 pad
; Launch: block_x = 256, grid_x = R * 256, lds_bytes = 1040
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 32, 1040, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=logits, s[6:7]=target, s[8:9]=out, s10=V
    R4_S_WAIT_KMCNT      0
    R4_S_MUL_I32         12, 2, 10
    R4_S_LSHL_B32        12, 12, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = this row's logits
    R4_S_LSHL_B32        12, 2, R_IMM(2)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &target[row]
    R4_S_LSHL_B32        12, 2, R_IMM(3)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9] = &out[row]
    R4_S_LSHL_B32        11, 10, R_IMM(2)           ; s11 = V * 4
    R4_S_MOV_B32_LIT     13, 1024                   ; bytes per iteration (256 lanes * 4)
    R4_S_MOV_B32_LIT     16, 255
    R4_S_ADD_CO_U32      16, 10, 16
    R4_S_LSHR_B32        16, 16, R_IMM(8)           ; s16 = ceil(V / 256) iterations
    R4_S_MOV_B32_LIT     18, 256

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4 (LDS slot / first byte offset)

    ; ---- pass 1: per-thread max ----
    R4_V_MOV_B32_LIT     2, 0xFF800000              ; -inf
    R4_V_MOV_B32_E32     3, R_VSRC(1)
    R4_S_MOV_B32         17, R_IMM(0)
.p1:
    R4_V_CMP_GT_U32_E32  11, 3                      ; off < V * 4 ?
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_GLOBAL_LOAD_B32   4, 3, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 4
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_V_ADD_NC_U32_E32  3, 13, 3
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 16
    R4_S_CBRANCH_SCC1    .p1
    R4_DS_STORE_B32      1, 2, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    ; thread 0: m = max over LDS[0..255] in index order -> LDS[1024]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_bcast
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; LDS address
    R4_V_MOV_B32_LIT     5, 0xFF800000
    R4_S_MOV_B32         17, R_IMM(0)
.p1_red:
    R4_DS_LOAD_B32       4, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 5, R_VSRC(5), 4
    R4_V_ADD_NC_U32_E32  6, R_IMM(4), 6
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 18                     ; s18 = 256
    R4_S_CBRANCH_SCC1    .p1_red
    R4_DS_STORE_B32      6, 5, 0                    ; v6 = 1024 here
    R4_S_WAIT_DSCNT      0
.p1_bcast:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
    R4_V_MOV_B32_LIT     6, 1024
    R4_DS_LOAD_B32       5, 6, 0                    ; v5 = row max (all lanes)
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ---- pass 2: per-thread sum exp2((x - m) * log2e) ----
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_VSRC(1)
    R4_S_MOV_B32         17, R_IMM(0)
.p2:
    R4_V_CMP_GT_U32_E32  11, 3
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_GLOBAL_LOAD_B32   4, 3, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_SUB_F32_E32     4, R_VSRC(4), 5
    R4_V_MUL_F32_LIT     4, 0x3FB8AA3B, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_V_ADD_NC_U32_E32  3, 13, 3
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 16
    R4_S_CBRANCH_SCC1    .p2
    R4_DS_STORE_B32      1, 2, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    ; thread 0: sum in index order, lse = m + log2(sum) * ln2, target logit, store
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         17, R_IMM(0)
.p2_red:
    R4_DS_LOAD_B32       4, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     7, R_VSRC(7), 4
    R4_V_ADD_NC_U32_E32  6, R_IMM(4), 6
    R4_S_ADD_CO_U32      17, 17, R_IMM(1)
    R4_S_CMP_LT_U32      17, 18
    R4_S_CBRANCH_SCC1    .p2_red
    R4_V_LOG_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_LIT     7, 0x3F317218, 7           ; * ln 2
    R4_V_ADD_F32_E32     7, R_VSRC(7), 5            ; lse
    R4_S_LOAD_B32        19, 6, 0                   ; target id
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        19, 19, R_IMM(2)
    R4_V_MOV_B32_E32     8, 19
    R4_GLOBAL_LOAD_B32   9, 8, 4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 7, 8, 0
    R4_GLOBAL_STORE_B32  8, 9, 8, 4
.done:
    R4_S_ENDPGM
