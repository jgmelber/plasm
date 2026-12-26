; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; SPX GQA. One wave evaluates all 16 query heads for one KV head
; and a causal split of at most 32 tokens. Use the chunk GQA arguments
; and the existing FP32 [row, split, head, 132] partial layout.
; Grid = M * grid_splits * 32, block = 32, LDS = 8192 bytes.
;
; Q*K^T and P*V accumulate in FP32. Keep the softmax in FP32 and
; use two BF16 components per probability for the second product.
; v16:31 hold scores, v32:127 hold Q and K, v128:191 stage V.
bits 64
%include "kernels/chunk_attention.inc"

; global_store_b128 vaddr, vdata[0:3], s[4:5] offset
%macro STORE128 3
    dd 0xee074004, (%2) << 23, ((%3) << 8) | (%1)
%endmacro
; ds_load_tr16_b128 vdst[0:3], vaddr, offset. Each group of eight
; lanes transposes one 8x8 BF16 tile.
%macro TR16 3
    dd 0xdbf00000 | (%3), ((%1) << 24) | (%2)
%endmacro

; Duplicate a valid token for out-of-range loads. The causal mask
; removes these scores before softmax. Operands are byte address,
; token offset within the split, and channel offset in bytes.
%macro TOKEN_ADDRESS 3
    R4_V_CMP_GT_U32_E32 40, %2
    R4_V_CNDMASK_B32_E32 %1, R_IMM(0), %2
    R4_V_LSHLREV_B32_E32 %1, R_IMM(8), %1
    R4_V_ADD_NC_U32_E32 %1, R_VSRC(%3), %1
%endmacro

; gfx1250 allocates 16 VGPRs per block. The descriptor helper counts in eights.
GFX1250_KERNEL_DESC 256, 96, 8192, (192/2), 0, 0x80
times (256-64) db 0
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=q, s[8:9]=kv_k, s[10:11]=kv_v
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=partials, s[14:15]=blocks, s[16:17]=meta, s[18:19]=bt
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=err_flag, s22=M, s23=n_q, s24=n_kv, s25=grid_splits, s26=q_stride, s27=bt_stride
    R4_S_WAIT_KMCNT      0

    CHUNK_UDIV_MOD 2, 25, 30, 31, 32, 2, 3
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

    ; Padded rows carry seq_slot = -1: exit BEFORE any block_table / KV read
    R4_S_CMP_EQ_U32      33, R_NEG(1)
    R4_S_CBRANCH_SCC0    .slot_ok
    R4_S_ENDPGM
.slot_ok:
    R4_S_CMP_EQ_U32      35, R_IMM(1)
    R4_S_CBRANCH_SCC0    .multi_split
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .single_ok
    R4_S_ENDPGM
.single_ok:
    CHUNK_ADD_MUL_U64      4, 30, 26, 36, 37
    R4_S_MOV_B32         38, R_IMM(0)
    R4_S_MOV_B32         39, R_IMM(0)
    R4_S_ADD_CO_U32      40, 32, R_IMM(1)
    R4_S_BRANCH          .resolve_kv

.multi_split:
    R4_S_MOV_B32         4, 12
    R4_S_MOV_B32         5, 13
    R4_S_MOV_B32_LIT     36, (16 * 528)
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

    ; The contiguous SPX cache spans at most 2^20 tokens.
    R4_S_LSHL_B32 46, 44, R_IMM(8)
    CHUNK_ADD_U64_U32 8, 46
    CHUNK_ADD_U64_U32 10, 46
    CHUNK_ADD_MUL_U64 6, 30, 26, 50, 51
    R4_S_MOV_B32_LIT 50, 0x3fb8aa3b
    R4_S_MOV_B32_LIT 51, 0x3db504f3
    R4_S_MOV_B32_LIT 52, 0xf149f2ca
    ; K and Q panel rows are selected by lane modulo 16.
    R4_V_AND_B32_E32 2, R_IMM(15), 0
    R4_V_AND_B32_E32 3, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(1), 3
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 2
    R4_V_ADD_NC_U32_E32 5, R_VSRC(4), 5
    R4_V_ADD_NC_U32_E32 7, R_IMM(16), 2
    ; V loads are 8 tokens by 8 channels per octet of lanes.
    R4_V_AND_B32_E32 8, R_IMM(8), 0
    R4_V_AND_B32_E32 9, R_IMM(23), 0
    R4_V_ADD_NC_U32_E32 10, R_IMM(8), 9
    R4_V_LSHLREV_B32_E32 8, R_IMM(1), 8
    TOKEN_ADDRESS 6, 2, 4
    TOKEN_ADDRESS 7, 7, 4
    TOKEN_ADDRESS 9, 9, 8
    TOKEN_ADDRESS 10, 10, 8
    ; Stage all V, Q and K loads before waiting. Every pair of V
    ; loads supplies a 16-channel panel for all 32 tokens.
    %assign i 0
    %rep 8
        R4_GLOBAL_LOAD_B128 128+8*i, 9, 10, 32*i
        R4_GLOBAL_LOAD_B128 132+8*i, 10, 10, 32*i
        %assign i i+1
    %endrep
    %assign i 0
    %rep 4
        %assign j 0
        %rep 3
            R4_GLOBAL_LOAD_B128 32+32*j+8*i, 5+j, (j==0 ? 6 : 8), 64*i
            R4_GLOBAL_LOAD_B128 36+32*j+8*i, 5+j, (j==0 ? 6 : 8), 64*i+16
            %assign j j+1
        %endrep
        %assign i i+1
    %endrep
    R4_V_LSHLREV_B32_E32 9, R_IMM(4), 0
    %assign i 0
    %rep 16
        R4_V_MOV_B32_E32 16+i, R_IMM(0)
        %assign i i+1
    %endrep
    %assign i 0
    %rep 16
        R4_S_WAIT_LOADCNT (39-i)
        R4_DS_STORE_B128 9, 128+4*i, 512*i
        %assign i i+1
    %endrep
    %assign i 0
    %rep 4
        R4_S_WAIT_LOADCNT (18-6*i)
        G1250_V_WMMA_F32_16X16X32_BF16 16, 64+8*i, 32+8*i, 16
        G1250_V_WMMA_F32_16X16X32_BF16 24, 96+8*i, 32+8*i, 24
        %assign i i+1
    %endrep
    R4_V_XOR_B32_E32 1, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1
    R4_V_LSHRREV_B32_E32 8, R_IMM(1), 3
    R4_V_ADD_NC_U32_E32 10, R_IMM(16), 8
    ; Each half wave has 8 scores from each 16-token half.
    %assign i 0
    %rep 16
        R4_V_MUL_F32_E32 16+i, 51, 16+i
        %assign i i+1
    %endrep
    R4_S_CMP_EQ_U32 40, R_IMM(32)
    R4_S_CBRANCH_SCC1 .maximum
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32 40, 8
        R4_V_CNDMASK_B32_E32 16+i, 52, 16+i
        R4_V_CMP_GT_U32_E32 40, 10
        R4_V_CNDMASK_B32_E32 24+i, 52, 24+i
        R4_V_ADD_NC_U32_E32 8, R_IMM(1), 8
        R4_V_ADD_NC_U32_E32 10, R_IMM(1), 10
        %assign i i+1
    %endrep
.maximum:
    %assign i 0
    %rep 8
        R4_V_MAX_NUM_F32_E32 32+i, R_VSRC(16+i), 24+i
        %assign i i+1
    %endrep
    %assign n 4
    %rep 3
        %assign i 0
        %rep n
            R4_V_MAX_NUM_F32_E32 32+i, R_VSRC(32+i), 32+n+i
            %assign i i+1
        %endrep
        %assign n n/2
    %endrep
    ; Lane L and L+16 share a query. Exchange half-wave maxima.
    R4_DS_BPERMUTE_B32 4, 1, 32
    R4_S_WAIT_DSCNT 0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(32), 4
    %assign i 0
    %rep 16
        R4_V_SUB_F32_E32 16+i, R_VSRC(16+i), 4
        R4_V_MUL_F32_E32 16+i, 50, 16+i
        R4_V_EXP_F32_E32 16+i, R_VSRC(16+i)
        %assign i i+1
    %endrep
    %assign i 0
    %rep 8
        R4_V_ADD_F32_E32 32+i, R_VSRC(16+i), 24+i
        %assign i i+1
    %endrep
    %assign n 4
    %rep 3
        %assign i 0
        %rep n
            R4_V_ADD_F32_E32 32+i, R_VSRC(32+i), 32+i+n
            %assign i i+1
        %endrep
        %assign n n/2
    %endrep
    R4_DS_BPERMUTE_B32 5, 1, 32
    R4_S_WAIT_DSCNT 0
    R4_V_ADD_F32_E32 5, R_VSRC(32), 5
    ; Exchange probabilities 8..15 with 16..23 before P*V.
    R4_V_CMP_GT_U32_E32 R_IMM(16), 0
    %assign i 0
    %rep 8
        R4_V_CNDMASK_B32_E32 40+i, R_VSRC(16+i), 24+i
        R4_DS_BPERMUTE_B32 48+i, 1, 40+i
        %assign i i+1
    %endrep
    R4_S_WAIT_DSCNT 0
    %assign i 0
    %rep 8
        R4_V_CNDMASK_B32_E32 16+i, R_VSRC(48+i), 16+i
        R4_V_CNDMASK_B32_E32 24+i, R_VSRC(24+i), 48+i
        %assign i i+1
    %endrep
    ; P = high BF16 + BF16 remainder. Keep both products in FP32.
    ; Convert each rounded high component back to FP32 before subtracting.
    %assign i 0
    %rep 8
        BF16_PACK 64+i, 16+2*i, 17+2*i
        dd 0x7e00e500 | ((32+2*i)<<17) | (64+i)
        dd 0x7e00e580 | ((33+2*i)<<17) | (64+i)
        R4_V_SUB_F32_E32 32+2*i, R_VSRC(16+2*i), 32+2*i
        R4_V_SUB_F32_E32 33+2*i, R_VSRC(17+2*i), 33+2*i
        BF16_PACK 72+i, 32+2*i, 33+2*i
        %assign i i+1
    %endrep
    R4_S_BRANCH .output
.store_neutral:
    R4_S_MOV_B32 40, R_IMM(0)
    R4_V_AND_B32_E32 2, R_IMM(15), 0
    R4_V_AND_B32_E32 3, R_IMM(16), 0
    R4_V_MOV_B32_LIT 4, 0xf149f2ca
    R4_V_MOV_B32_E32 5, R_IMM(0)
.output:
    R4_S_CMP_EQ_U32 35, R_IMM(1)
    R4_S_CBRANCH_SCC1 .direct
    R4_S_MOV_B32_LIT 53, 528
    R4_V_MUL_LO_U32 8, R_VSRC(2), 53
    R4_V_CMP_GT_U32_E32 R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 54, S_VCC_LO
    R4_GLOBAL_STORE_B32 8, 4, 4, 512
    R4_GLOBAL_STORE_B32 8, 5, 4, 516
    R4_S_MOV_B32 S_EXEC_LO, 54
    R4_V_LSHLREV_B32_E32 10, R_IMM(1), 3
    R4_V_ADD_NC_U32_E32 8, R_VSRC(10), 8
    R4_S_BRANCH .channels
.direct:
    R4_V_RCP_F32_E32 5, R_VSRC(5)
    R4_V_LSHLREV_B32_E32 8, R_IMM(8), 2
    R4_V_ADD_NC_U32_E32 8, R_VSRC(3), 8
.channels:
    R4_S_MOV_B32 55, R_IMM(8)
    R4_S_MOV_B32_LIT 56, 1024
.next:
    %assign i 0
    %rep 8
        R4_V_MOV_B32_E32 80+i, R_IMM(0)
        %assign i i+1
    %endrep
    R4_S_CMP_EQ_U32 40, R_IMM(0)
    R4_S_CBRANCH_SCC1 .store
    ; TR16: each lane reads one channel across 16 consecutive tokens.
    TR16 32, 9, 0
    TR16 36, 9, 512
    R4_V_ADD_NC_U32_E32 9, 56, 9
    R4_S_WAIT_DSCNT 0
    G1250_V_WMMA_F32_16X16X32_BF16 80, 32, 64, 80
    G1250_V_WMMA_F32_16X16X32_BF16 80, 32, 72, 80
    G1250_WMMA_WAIT_VALU_BF16
.store:
    R4_S_CMP_EQ_U32 35, R_IMM(1)
    R4_S_CBRANCH_SCC1 .normalize
    STORE128 8, 80, 0
    STORE128 8, 84, 16
    CHUNK_ADD_U64_U32 4, R_IMM(64)
    R4_S_BRANCH .advance
.normalize:
    %assign i 0
    %rep 8
        R4_V_MUL_F32_E32 80+i, R_VSRC(80+i), 5
        %assign i i+1
    %endrep
    %assign i 0
    %rep 4
        BF16_PACK 80+i, 80+2*i, 81+2*i
        %assign i i+1
    %endrep
    STORE128 8, 80, 0
    CHUNK_ADD_U64_U32 4, R_IMM(32)
.advance:
    R4_S_SUB_CO_U32 55, 55, R_IMM(1)
    R4_S_CMP_EQ_U32 55, R_IMM(0)
    R4_S_CBRANCH_SCC0 .next
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
