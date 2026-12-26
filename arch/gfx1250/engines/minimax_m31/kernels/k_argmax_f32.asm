; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_argmax_f32.asm - gfx1250 Local Vocab Argmax
;
; Finds (max_val, vocab_offset + max_idx) over f32[vocab_local].
; 1 Wave32 (block_x = 32), ZERO LDS.
;
; Kernarg (32B):
;   +0x00: u64 out_val     (f32[1])
;   +0x08: u64 out_idx     (u32[1])
;   +0x10: u64 logits_in   (f32[vocab_local])
;   +0x18: u32 vocab_local (25008 in TP8)
;   +0x1C: u32 vocab_offset (tp_rank * 25008)
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%ifdef MM_T4_PAGED
%include "kernels/chunk_attention.inc"
%else
%include "gfx1250_strict.inc"
%endif
%include "kernels/prefill.inc"

%ifdef MM_T4_PAGED
; T4 compacted LM-head argmax extension (40 B):
;   +0x20: u32 n_head
;   +0x24: u32 _pad
; Launch: block_x = 32, grid_x = n_head * 32
GFX1250_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
%elifdef MM_PREFILL
GFX1250_KERNEL_DESC 256, 32, 0, 56, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
%endif
times (256 - 64) db 0

%ifdef MM_T4_PAGED
    R4_S_MOV_B32         3, S_TTMP9                 ; s3 = h_idx
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=vloc, s11=voff
    R4_S_LOAD_B32        14, 0, 32                  ; s14 = n_head
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      3, 14
    R4_S_CBRANCH_SCC1    .t4_head_ok
    R4_S_ENDPGM
.t4_head_ok:
    R4_S_LSHL_B32        15, 3, R_IMM(2)            ; h_idx * 4 bytes
    R4_S_ADD_CO_U32      4, 4, 15
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 15
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        15, 10, R_IMM(2)           ; vloc * 4 bytes/row
    CHUNK_ADD_MUL_U64    8, 3, 15, 16, 17
%else
    MM_ROW
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=vloc, s11=voff
    R4_S_WAIT_KMCNT      0
%ifdef MM_PREFILL
    R4_S_LSHL_B32        48, 3, R_IMM(2)            ; row * 4 bytes
    R4_S_ADD_CO_U32      4, 4, 48
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 48
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        48, 10, R_IMM(2)           ; vloc * 4 bytes/row
    R4_S_MUL_I32         48, 3, 48
    R4_S_ADD_CO_U32      8, 8, 48
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
%endif
%endif

    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; best_val = -1e30f
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; best_idx = 0
    R4_V_MOV_B32_E32     1, R_VSRC(0)               ; idx = lane
    R4_S_MOV_B32         12, R_IMM(0)               ; base = 0

.lp:
    R4_V_CMP_GT_U32_E32  10, 1                      ; vcc = (vloc > idx)
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lp_next
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.lp_next:
    R4_S_MOV_B32         S_EXEC_LO, 13
    R4_V_ADD_NC_U32_E32  1, R_IMM(32), 1
    R4_S_ADD_CO_U32      12, 12, R_IMM(32)
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .lp

    ; 5-step Wave32 XOR bpermute reduction
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     6, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_BPERMUTE_B32   7, 6, 2
    R4_DS_BPERMUTE_B32   8, 6, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(7), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 8
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 stores (best_val, vocab_offset + best_idx)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 13, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_ADD_NC_U32_E32  3, 11, 3
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 6, 0
.done:
    R4_S_ENDPGM
