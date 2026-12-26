; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Select 15 completed blocks in descending score order, then the causal block.
; One 512-thread workgroup per row. A score tie goes to the lower block ID.
; Each of 32 half-waves finds its maximum. The 15th largest such maximum
; bounds the global top 15 from below. Compact candidates at or above it
; in LDS and count better candidates to determine each output position.
;
; Scalar and verify use the GQA kernarg. Chunk prefill and batched verify
; take per-row metadata and ignore padding rows. Up to 8192 scores per row.
bits 64
%include "kernels/chunk_attention.inc"
%ifdef MM_TOPK_GQA_ABI
%include "prefill_layout.inc"
%define ARG_BYTES 88
%else
%define ARG_BYTES 32
%endif

; Tie-safe max update: replace (v_best_val, v_best_id) with (v_cand_val, v_cand_id)
; iff (cand_val > best_val) || (cand_val == best_val && cand_id < best_id).
%macro TOPK_TAKE_BETTER 6 ; v_best_val, v_best_id, v_cand_val, v_cand_id, s_m0, s_m1
    R4_V_CMP_GT_F32_E32  R_VSRC(%3), %1
    R4_S_MOV_B32         %5, S_VCC_LO
    CHUNK_V_CMP_EQ_F32_E32 R_VSRC(%3), %1
    R4_S_MOV_B32         %6, S_VCC_LO
    R4_V_CMP_LT_U32_E32  R_VSRC(%4), %2
    R4_S_AND_B32         %6, %6, S_VCC_LO
    R4_S_OR_B32          S_VCC_LO, %5, %6
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), %3
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), %4
%endmacro

GFX1250_KERNEL_DESC 256, ARG_BYTES, 29696, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                   ; s2 = row
%ifdef MM_TOPK_GQA_ABI
    R4_S_LOAD_B32        12, 0, 32                    ; start_pos
    R4_S_LOAD_B64        4,  0, 56                    ; blocks
    R4_S_LOAD_B64        6,  0, 80                    ; scores
    R4_S_WAIT_KMCNT      0
%ifdef MM_PREFILL
    R4_S_ADD_CO_U32      12, 12, 2                    ; start_pos + row
%endif
    R4_S_LSHR_B32        12, 12, R_IMM(7)             ; s12 = score_blocks
    R4_S_CMP_LT_U32      12, R_IMM(16)
    R4_S_CBRANCH_SCC1    .done
    R4_S_MOV_B32_LIT     11, MM_SCORE_BYTES           ; s11 = score_stride_bytes
%else
    R4_S_LOAD_B256       4, 0, 0                      ; s[4:5]=blocks, s[6:7]=scores, s[8:9]=meta, s10=M, s11=score_stride_bytes
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC0    .done
    ; Load seq_slot (+4) and score_blocks (+8) from RowMeta[row]
    R4_S_LSHL_B32        13, 2, R_IMM(4)
    CHUNK_ADD_U64_U32    8, 13
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_GLOBAL_LOAD_B64   2, 1, 8, 4                   ; v2 = seq_slot, v3 = score_blocks
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 13, 2                      ; s13 = seq_slot
    R4_S_CMP_EQ_U32      13, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done
    R4_V_READFIRSTLANE_B32 12, 3                      ; s12 = score_blocks
    R4_S_CMP_LT_U32      12, R_IMM(16)
    R4_S_CBRANCH_SCC1    .done
%endif

    ; Advance blocks += row * 64, scores += (u64)row * score_stride_bytes
    R4_S_LSHL_B32        13, 2, R_IMM(6)
    CHUNK_ADD_U64_U32    4, 13
    CHUNK_ADD_MUL_U64    6, 2, 11, 14, 15

; 512 lanes, 32 partitions. Take max over 16 coalesced slots then 16 lanes.
; LDS layout: 0 count, 8 cutoff, 16:272 maxima, 512:29192 candidates.
%macro PAIR_WRITE 3 ; addr, pair, offset
    ; ds_store_b64
    dd 0xd9340000 | (%3), (%1) | ((%2)<<8)
%endmacro
%macro READ_LANE 3 ; scalar dest, vector src, scalar lane
    ; v_readlane_b32
    dd 0xd7600000 | (%1), 0x02000100 | (%2) | ((%3)<<9)
%endmacro
%macro BETTER_MASK 2 ; s22:23 vs rival vector pair, result s20
    R4_V_CMP_LT_F32_E32 22, %1
    R4_S_MOV_B32 20, S_VCC_LO
    CHUNK_V_CMP_EQ_F32_E32 22, %1
    R4_S_MOV_B32 21, S_VCC_LO
    R4_V_CMP_GT_U32_E32 23, %2
    R4_S_AND_B32 21, 21, S_VCC_LO
    R4_S_OR_B32 20, 20, 21
%endmacro
%macro POPCOUNT 2
    ; s_bcnt1_i32_b32
    dd 0xbe801800 | ((%1)<<16) | (%2)
%endmacro
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_MOV_B32_LIT 2, 0xff800000
    R4_V_MOV_B32_E32 3, R_VSRC(0)
    R4_V_AND_B32_E32 4, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 5, R_IMM(5), 0
    R4_V_MOV_B32_E32 6, R_IMM(0)
    R4_V_READFIRSTLANE_B32 17, 5
    R4_S_MOV_B32_LIT 16, 512
    R4_S_ADD_CO_U32 18, 12, R_NEG(1)
    R4_S_LSHR_B32 18, 18, R_IMM(9)
%assign i 0
%rep 16
%if i>0 && (i & 3)==0
    R4_S_CMP_LT_U32 18, R_IMM(i)
    R4_S_CBRANCH_SCC1 .loaded
%endif
    R4_V_MOV_B32_E32 32+i, R_VSRC(2)
    R4_V_CMP_GT_U32_E32 12, 3
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_GLOBAL_LOAD_B32 32+i, 1, 6, (2048*i)
    R4_S_MOV_B32 S_EXEC_LO, 19
    R4_V_ADD_NC_U32_E32 3, 16, 3
%assign i i+1
%endrep
.loaded:
    R4_S_WAIT_LOADCNT 0
    R4_V_MOV_B32_E32 7, R_VSRC(32)
    R4_V_MOV_B32_E32 8, R_VSRC(0)
    R4_V_MOV_B32_E32 3, R_VSRC(0)
%assign i 1
%rep 15
%if (i & 3)==0
    R4_S_CMP_LT_U32 18, R_IMM(i)
    R4_S_CBRANCH_SCC1 .scanned
%endif
    R4_V_ADD_NC_U32_E32 3, 16, 3
    R4_V_CMP_GT_F32_E32 R_VSRC(32+i), 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 3
    R4_V_MAX_NUM_F32_E32 7, R_VSRC(32+i), 7
%assign i i+1
%endrep
.scanned:
%assign step 8
%rep 4
    R4_V_XOR_B32_E32 9, R_IMM(step), 4
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_BPERMUTE_B32 10, 9, 7
    R4_DS_BPERMUTE_B32 11, 9, 8
    R4_S_WAIT_DSCNT 0
    TOPK_TAKE_BETTER 7, 8, 10, 11, 20, 21
%assign step step>>1
%endrep
    R4_V_LSHRREV_B32_E32 9, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 9, R_IMM(3), 9
    R4_V_CMP_EQ_U32_E32 R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_DS_STORE_B32 6, 6, 0
    R4_V_MOV_B32_E32 15, 12
    R4_GLOBAL_STORE_B32 6, 15, 4, 60
    R4_S_MOV_B32_LIT S_EXEC_LO, 0x10001
    R4_V_MOV_B32_E32 10, R_VSRC(7)
    R4_V_MOV_B32_E32 11, R_VSRC(8)
    PAIR_WRITE 9,10,16
    R4_S_MOV_B32 S_EXEC_LO, 19
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    R4_V_LSHLREV_B32_E32 9, R_IMM(3), 4
    R4_DS_LOAD_B64 10, 9, 16
    R4_S_WAIT_DSCNT 0
    ; Each wave ranks two of the 32 maxima. Exactly one has rank 14.
    R4_S_MOV_B32 25, 17
.pivot:
    READ_LANE 22,10,25
    READ_LANE 23,11,25
    BETTER_MASK 10,11
    POPCOUNT 24,20
    R4_S_CMP_EQ_U32 24, R_IMM(14)
    R4_S_CBRANCH_SCC0 .nextpivot
    R4_V_CMP_EQ_U32_E32 25, 4
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    PAIR_WRITE 6,10,8
    R4_S_MOV_B32 S_EXEC_LO, 19
.nextpivot:
    R4_S_ADD_CO_U32 25, 25, R_IMM(16)
    R4_S_CMP_LT_U32 25, R_IMM(32)
    R4_S_CBRANCH_SCC1 .pivot
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    R4_DS_LOAD_B64 12, 6, 8
    R4_V_MOV_B32_E32 3, R_VSRC(0)
    R4_V_MOV_B32_E32 14, R_IMM(1)
    R4_S_WAIT_DSCNT 0
; No partition below the cutoff contributes; the pivot partition contributes
; exactly one. At most 14 * 256 + 1 pairs survive, including ties by ID.
%assign i 0
%rep 16
%if i>0
    R4_S_CMP_LT_U32 18, R_IMM(i)
    R4_S_CBRANCH_SCC1 .packed
    R4_V_ADD_NC_U32_E32 3, 16, 3
%endif
    R4_V_CMP_GT_F32_E32 R_VSRC(32+i), 12
    R4_S_MOV_B32 20, S_VCC_LO
    CHUNK_V_CMP_EQ_F32_E32 R_VSRC(32+i), 12
    R4_S_MOV_B32 21, S_VCC_LO
    R4_V_CMP_LE_U32_E32 R_VSRC(3), 13
    R4_S_AND_B32 21, 21, S_VCC_LO
    R4_S_OR_B32 20, 20, 21
    R4_V_CMP_GT_U32_E32 12, 3
    R4_S_AND_B32 20, 20, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 19, 20
    R4_S_CBRANCH_EXECZ .skip%+i
    dd 0xd8800000,0x08000e06 ; ds_add_rtn_u32 v8,v6,v14
    R4_V_MOV_B32_E32 10, R_VSRC(32+i)
    R4_V_MOV_B32_E32 11, R_VSRC(3)
    R4_S_WAIT_DSCNT 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(3), 8
    PAIR_WRITE 8,10,512
.skip%+i:
    R4_S_MOV_B32 S_EXEC_LO, 19
%assign i i+1
%endrep
.packed:
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    R4_DS_LOAD_B32 8, 6, 0
    R4_S_WAIT_DSCNT 0
    R4_V_READFIRSTLANE_B32 26, 8
    R4_S_MOV_B32 25, 17
    ; One candidate per wave, one rival per lane. Stop counting as soon
    ; as 15 better rivals rule out a candidate. No more workgroup barriers.
.candidate:
    R4_S_CMP_LT_U32 25, 26
    R4_S_CBRANCH_SCC0 .finish
    R4_S_LSHL_B32 27, 25, R_IMM(3)
    R4_V_MOV_B32_E32 7, 27
    R4_DS_LOAD_B64 10, 7, 512
    R4_S_MOV_B32 24, R_IMM(0)
    R4_S_MOV_B32 28, R_IMM(0)
    R4_S_WAIT_DSCNT 0
    R4_V_READFIRSTLANE_B32 22, 10
    R4_V_READFIRSTLANE_B32 23, 11
.ranks:
    R4_V_ADD_NC_U32_E32 7, 28, 4
    R4_V_CMP_GT_U32_E32 26, 7
    R4_S_AND_SAVEEXEC_B32 19, S_VCC_LO
    R4_V_LSHLREV_B32_E32 8, R_IMM(3), 7
    R4_DS_LOAD_B64 10, 8, 512
    R4_S_WAIT_DSCNT 0
    BETTER_MASK 10,11
    R4_S_MOV_B32 S_EXEC_LO, 19
    POPCOUNT 29,20
    R4_S_ADD_CO_U32 24, 24, 29
    R4_S_CMP_LT_U32 24, R_IMM(15)
    R4_S_CBRANCH_SCC0 .next
    R4_S_ADD_CO_U32 28, 28, R_IMM(32)
    R4_S_CMP_LT_U32 28, 26
    R4_S_CBRANCH_SCC1 .ranks
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)
    R4_S_LSHL_B32 27, 24, R_IMM(2)
    R4_V_MOV_B32_E32 7, 27
    R4_V_MOV_B32_E32 8, 23
    R4_GLOBAL_STORE_B32 7, 8, 4, 0
    R4_S_MOV_B32 S_EXEC_LO, 19
.next:
    R4_S_ADD_CO_U32 25, 25, R_IMM(16)
    R4_S_BRANCH .candidate
.finish:
    R4_S_WAIT_STORECNT 0
.done:
    R4_S_ENDPGM
