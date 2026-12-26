; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; One group per row. Each wave takes a contiguous run of 32-logit
; stripes, so merging in wave order preserves the first maximum per lane.
; Args: FP32 max[rows], u32 index[rows], FP32 logits[rows,N], u32 N, u32 offset.
; Grid: 512 threads per row. LDS holds one value and index per thread.
bits 64
%include "gfx1250_strict.inc"
%define WAVES 16
%define UNROLL 16
%define BANK (WAVES*128)
GFX1250_KERNEL_DESC 256, 32, 2*BANK, 48, 0, 0x80
times (256 - 64) db 0
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 12, 1
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_MOV_B32_LIT     2, 0xF149F2CA
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        13, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MUL_I32         13, 13, 10
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Span = ceil(vocab / 512) * 32. Clip the last wave to vocab.
    R4_S_MOV_B32_LIT     14, 511
    R4_S_ADD_CO_U32      13, 10, 14
    R4_S_LSHR_B32        13, 13, R_IMM(9)
    R4_S_LSHL_B32        13, 13, R_IMM(5)
    R4_S_MUL_I32         14, 13, 12
    R4_S_ADD_CO_U32      15, 14, 13
    R4_S_CMP_LT_U32      15, 10
    R4_S_CBRANCH_SCC1    .begin
    R4_S_MOV_B32         15, 10
.begin:
    R4_V_ADD_NC_U32_E32  1, 14, 1
    R4_S_MOV_B32_LIT     16, UNROLL*32
.loop:
    R4_S_ADD_CO_U32      17, 14, 16
    R4_S_CMP_LT_U32      15, 17
    R4_S_CBRANCH_SCC1    .tail
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 1
%assign i 0
%rep UNROLL
    R4_GLOBAL_LOAD_B32   16+i, 4, 8, i*128
%assign i i+1
%endrep
%assign i 0
%rep UNROLL
    R4_S_WAIT_LOADCNT    UNROLL-i-1
    R4_V_CMP_GT_F32_E32  R_VSRC(16+i), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 16+i
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
    R4_V_ADD_NC_U32_E32  1, R_IMM(32), 1
%assign i i+1
%endrep
    R4_S_MOV_B32         14, 17
    R4_S_BRANCH          .loop
.tail:
    R4_V_CMP_GT_U32_E32  15, 1
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .store
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 1
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
    R4_S_MOV_B32         S_EXEC_LO, 18
    R4_V_ADD_NC_U32_E32  1, R_IMM(32), 1
    R4_S_BRANCH          .tail
.store:
    R4_S_MOV_B32         S_EXEC_LO, 18
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 0
    R4_DS_STORE_B32      4, 2, 0
    R4_DS_STORE_B32      4, 3, BANK
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .done
%assign i 1
%rep WAVES-1
    R4_DS_LOAD_B32       8+i, 4, i*128
    R4_DS_LOAD_B32       24+i, 4, BANK+i*128
%assign i i+1
%endrep
    R4_S_WAIT_DSCNT      0
%assign i 1
%rep WAVES-1
    R4_V_CMP_GT_F32_E32  R_VSRC(8+i), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 8+i
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 24+i
%assign i i+1
%endrep
    ; Keep the scalar XOR reduction order for equal maxima across lanes.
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
