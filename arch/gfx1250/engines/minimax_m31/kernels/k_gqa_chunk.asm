; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_gqa_chunk.asm - Pipelined Split-KV Causal/Sparse GQA Kernel
;
; Stage eight K/V pairs in packed BF16 and widen each pair as it is
; consumed. The online softmax visits tokens in ascending order.
;
; Launch: block_x = 32, lds = 0, grid_x = M * grid_splits * n_q * 32
; ============================================================================
bits 64
%include "kernels/chunk_attention.inc"

; Widen 4 packed BF16 values from src[0:1] -> dst[0:3] (FP32), non-destructive to src
%macro BF16_WIDEN4_INTO 2 ; dst_base (4 FP32 regs), src_base (2 packed BF16 regs)
    %assign %%i 3
    %rep 4
        dd 0x7e00e500 | (((%1)+%%i) << 17) | ((%%i & 1) << 7) | ((%2)+%%i/2)
        %assign %%i %%i-1
    %endrep
%endmacro

; Online-softmax update for one KV token (K in v[12:15], V in v[16:19])
%macro GQA_STEP_TOKEN 0
    R4_V_MUL_F32_E32     20, R_VSRC(2), 12
    R4_V_FMAC_F32_E32    20, R_VSRC(3), 13
    R4_V_FMAC_F32_E32    20, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    20, R_VSRC(5), 15
    R4_WAVE32_SUM_F32    20, 21
    R4_V_READFIRSTLANE_B32 52, 20
    R4_V_MOV_B32_E32     20, 52
    R4_V_MUL_F32_E32     20, 51, 20
    R4_V_MAX_NUM_F32_E32 21, R_VSRC(10), 20
    R4_V_SUB_F32_E32     22, R_VSRC(10), 21
    R4_V_MUL_F32_E32     22, 50, 22
    R4_V_EXP_F32_E32     22, R_VSRC(22)
    R4_V_SUB_F32_E32     23, R_VSRC(20), 21
    R4_V_MUL_F32_E32     23, 50, 23
    R4_V_EXP_F32_E32     23, R_VSRC(23)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 22
    R4_V_MUL_F32_E32     7, R_VSRC(7), 22
    R4_V_MUL_F32_E32     8, R_VSRC(8), 22
    R4_V_MUL_F32_E32     9, R_VSRC(9), 22
    R4_V_FMAC_F32_E32    6, R_VSRC(23), 16
    R4_V_FMAC_F32_E32    7, R_VSRC(23), 17
    R4_V_FMAC_F32_E32    8, R_VSRC(23), 18
    R4_V_FMAC_F32_E32    9, R_VSRC(23), 19
    R4_V_MUL_F32_E32     11, R_VSRC(11), 22
    R4_V_ADD_F32_E32     11, R_VSRC(11), 23
    R4_V_MOV_B32_E32     10, R_VSRC(21)
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=q, s[8:9]=kv_k, s[10:11]=kv_v
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=partials, s[14:15]=blocks, s[16:17]=meta, s[18:19]=bt
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=err_flag, s22=M, s23=n_q, s24=n_kv, s25=grid_splits, s26=q_stride, s27=bt_stride
    R4_S_WAIT_KMCNT      0

    CHUNK_UDIV_MOD         2, 23, 28, 29, 30, 2, 3    ; s28 = rs, s29 = head
    CHUNK_UDIV_MOD         28, 25, 30, 31, 32, 2, 3   ; s30 = row, s31 = split
    R4_S_CMP_LT_U32      30, 22
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    R4_S_LSHL_B32        36, 30, R_IMM(4)
    CHUNK_ADD_U64_U32      16, 36
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_GLOBAL_LOAD_B128  4, 2, 16, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 32, 4                    ; s32 = pos
    R4_V_READFIRSTLANE_B32 33, 5                    ; s33 = seq_slot
    R4_V_READFIRSTLANE_B32 34, 6                    ; s34 = score_blocks
    R4_V_READFIRSTLANE_B32 35, 7                    ; s35 = n_splits

    ; Padded rows carry seq_slot = -1: exit BEFORE any block_table / KV read!
    R4_S_CMP_EQ_U32      33, R_NEG(1)
    R4_S_CBRANCH_SCC0    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_MOV_B32_LIT     10, 0xF149F2CA
    R4_V_MOV_B32_E32     11, R_IMM(0)

    R4_S_CMP_EQ_U32      35, R_IMM(1)
    R4_S_CBRANCH_SCC0    .multi_split
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .single_ok
    R4_S_ENDPGM
.single_ok:
    CHUNK_ADD_MUL_U64      4, 30, 26, 36, 37
    R4_S_LSHL_B32        36, 29, R_IMM(8)
    CHUNK_ADD_U64_U32      4, 36
    R4_S_MOV_B32         38, R_IMM(0)
    R4_S_MOV_B32         39, R_IMM(0)
    R4_S_ADD_CO_U32      40, 32, R_IMM(1)
    R4_S_BRANCH          .resolve_kv

.multi_split:
    R4_S_MOV_B32         4, 12
    R4_S_MOV_B32         5, 13
    R4_S_MOV_B32_LIT     36, 528
    CHUNK_ADD_MUL_U64      4, 2, 36, 38, 39

    R4_S_CMP_LT_U32      31, 35
    R4_S_CBRANCH_SCC0    .store_neutral

    R4_S_ADD_CO_U32      41, 32, R_IMM(1)
    R4_S_CMP_LT_U32      34, R_IMM(16)
    R4_S_CBRANCH_SCC0    .sparse

    R4_S_LSHL_B32        42, 31, R_IMM(5)
    R4_S_CMP_LT_U32      42, 41
    R4_S_CBRANCH_SCC0    .store_neutral
    R4_S_ADD_CO_U32      43, 42, R_IMM(32)
    R4_S_CMP_LT_U32      41, 43
    R4_S_CBRANCH_SCC0    .dense_full
    R4_S_MOV_B32         43, 41
.dense_full:
    R4_S_SUB_CO_U32      40, 43, 42
    R4_S_LSHR_B32        38, 31, R_IMM(2)
    R4_S_AND_B32         39, 31, R_IMM(3)
    R4_S_LSHL_B32        39, 39, R_IMM(5)
    R4_S_BRANCH          .resolve_kv

.sparse:
    R4_S_LSHR_B32        44, 31, R_IMM(2)
    R4_S_AND_B32         39, 31, R_IMM(3)
    R4_S_LSHL_B32        39, 39, R_IMM(5)

    R4_S_LSHL_B32        36, 30, R_IMM(6)
    R4_S_LSHL_B32        37, 44, R_IMM(2)
    R4_S_ADD_CO_U32      36, 36, 37
    CHUNK_ADD_U64_U32      14, 36
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_GLOBAL_LOAD_B32   3, 2, 14, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 38, 3

    R4_S_CMP_EQ_U32      44, R_IMM(15)
    R4_S_CBRANCH_SCC1    .chk_cur
    R4_S_CMP_LT_U32      38, 34
    R4_S_CBRANCH_SCC1    .blk_valid
    R4_S_BRANCH          .blk_invalid
.chk_cur:
    R4_S_CMP_EQ_U32      38, 34
    R4_S_CBRANCH_SCC1    .blk_valid
.blk_invalid:
    R4_S_OR_B32          36, 20, 21
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_err_ptr
    R4_V_MOV_B32_E32     3, R_IMM(1)
    R4_GLOBAL_STORE_B32  2, 3, 20, 0
    R4_S_WAIT_STORECNT   0
.no_err_ptr:
    R4_S_MOV_B32         38, R_IMM(0)
.blk_valid:
    R4_S_LSHL_B32        42, 38, R_IMM(7)
    R4_S_ADD_CO_U32      42, 42, 39
    R4_S_CMP_LT_U32      42, 41
    R4_S_CBRANCH_SCC0    .store_neutral
    R4_S_ADD_CO_U32      43, 42, R_IMM(32)
    R4_S_CMP_LT_U32      41, 43
    R4_S_CBRANCH_SCC0    .sparse_full
    R4_S_MOV_B32         43, 41
.sparse_full:
    R4_S_SUB_CO_U32      40, 43, 42

.resolve_kv:
    CHUNK_RESOLVE_BLK      44, 38, 33, 18, 27, 46, 48, 2, 3
    R4_S_LSHL_B32        44, 44, R_IMM(7)
    R4_S_ADD_CO_U32      44, 44, 39

    R4_S_MOV_B32         45, R_IMM(0)
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .kv_h_ok
    CHUNK_UDIV_MOD         23, 24, 46, 47, 48, 2, 3
    CHUNK_UDIV_MOD         29, 46, 45, 47, 48, 2, 3
.kv_h_ok:
    R4_S_LSHL_B32        49, 24, R_IMM(8)           ; s49 = tok_step_bytes = n_kv * 256
    R4_S_MUL_I32         46, 44, 24
    R4_S_ADD_CO_U32      46, 46, 45
    R4_S_MOV_B32_LIT     47, 256
    CHUNK_ADD_MUL_U64      8,  46, 47, 50, 51
    CHUNK_ADD_MUL_U64      10, 46, 47, 50, 51

    CHUNK_ADD_MUL_U64      6, 30, 26, 50, 51
    R4_S_LSHL_B32        50, 29, R_IMM(8)
    CHUNK_ADD_U64_U32      6, 50

    R4_S_MOV_B32_LIT     50, 0x3FB8AA3B             ; log2(e)
    R4_S_MOV_B32_LIT     51, 0x3DB504F3             ; 1/sqrt(128)

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 bytes (4 BF16)
    BF16_LOAD4           2, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    BF16_WIDEN4          2

    ; --- Fast pipelined 8-token batch loop (while count >= 8) ---
.batch8_chk:
    R4_S_CMP_LT_U32      40, R_IMM(8)
    R4_S_CBRANCH_SCC1    .tail_chk

    ; Issue 8 K + 8 V loads in flight (16 loads total) into v[28:59]
    %assign b 0
    %rep 8
        BF16_LOAD4       (28 + 4*b),     1, 8,  0
        BF16_LOAD4       (28 + 4*b + 2), 1, 10, 0
        CHUNK_ADD_U64_U32  8,  49
        CHUNK_ADD_U64_U32  10, 49
        %assign b b+1
    %endrep

    ; Consume in exact ascending order 0..7 with progressive FIFO waits
    %assign b 0
    %rep 8
        R4_S_WAIT_LOADCNT (2 * (7 - b))
        BF16_WIDEN4_INTO 12, (28 + 4*b)
        BF16_WIDEN4_INTO 16, (28 + 4*b + 2)
        GQA_STEP_TOKEN
        %assign b b+1
    %endrep

    R4_S_SUB_CO_U32      40, 40, R_IMM(8)
    R4_S_BRANCH          .batch8_chk

    ; --- Tail loop for remaining 0..7 tokens ---
.tail_chk:
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .kv_done
.kv_tail:
    BF16_LOAD4           12, 1, 8,  0
    BF16_LOAD4           16, 1, 10, 0
    CHUNK_ADD_U64_U32      8,  49
    CHUNK_ADD_U64_U32      10, 49
    R4_S_WAIT_LOADCNT    0
    BF16_WIDEN4          12
    BF16_WIDEN4          16
    GQA_STEP_TOKEN
    R4_S_SUB_CO_U32      40, 40, R_IMM(1)
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .kv_tail

.kv_done:
    R4_S_CMP_EQ_U32      35, R_IMM(1)
    R4_S_CBRANCH_SCC1    .normalize

.store_neutral:
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_GLOBAL_STORE_B32  1, 6, 4, 0
    R4_GLOBAL_STORE_B32  1, 7, 4, 4
    R4_GLOBAL_STORE_B32  1, 8, 4, 8
    R4_GLOBAL_STORE_B32  1, 9, 4, 12
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 52, S_VCC_LO
    R4_GLOBAL_STORE_B32  1, 10, 4, 512
    R4_GLOBAL_STORE_B32  1, 11, 4, 516
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.normalize:
    R4_V_RCP_F32_E32     11, R_VSRC(11)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 11
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11
    R4_V_MUL_F32_E32     8, R_VSRC(8), 11
    R4_V_MUL_F32_E32     9, R_VSRC(9), 11
    BF16_STORE4          1, 6, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
