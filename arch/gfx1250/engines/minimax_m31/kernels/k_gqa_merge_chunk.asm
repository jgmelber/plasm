; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_gqa_merge_chunk.asm - Pipelined Split-KV Merge Kernel
;
; Pipeline eight split states. Compute four rescale pairs together,
; then apply the updates in the same FP32 order as a scalar merge.
;
; Launch: block_x = 32, lds = 0, grid_x = M * n_q * 32
; ============================================================================
bits 64
%include "kernels/chunk_attention.inc"

%define DEPTH 8
%define WIDTH 4

; Short rows and the tail update v[6:9] (output), v10 (max) and v11 (sum).
%macro MERGE_STEP_ML 1 ; v_m_s (m_s = %1, l_s = %1+1)
    R4_V_MAX_NUM_F32_E32 21, R_VSRC(10), (%1)
    R4_V_SUB_F32_E32     22, R_VSRC(10), 21
    R4_V_SUB_F32_E32     23, R_VSRC(%1), 21
    R4_V_MUL_F32_E32     22, 27, 22
    R4_V_MUL_F32_E32     23, 27, 23
    R4_V_EXP_F32_E32     22, R_VSRC(22)
    R4_V_EXP_F32_E32     23, R_VSRC(23)
    R4_V_MOV_B32_E32     10, R_VSRC(21)
    R4_V_MUL_F32_E32     11, R_VSRC(11), 22
    R4_V_FMAC_F32_E32    11, R_VSRC((%1)+1), 23
%endmacro

%macro MERGE_STEP_O 1 ; v_o_s (o_s[0..3] = %1..%1+3)
    %assign %%j 0
    %rep 4
        R4_V_MUL_F32_E32  6+%%j, R_VSRC(6+%%j), 22
        R4_V_FMAC_F32_E32 6+%%j, R_VSRC((%1)+%%j), 23
        %assign %%j %%j+1
    %endrep
%endmacro

; Each entry has two loads in flight. Keep the next eight splits
; queued across loop iterations without changing the order of the FMAs.
%macro ISSUE_SPLIT 1
    CHUNK_ADD_U64_U32 6, 26
    R4_GLOBAL_LOAD_B64  (32+6*(%1)+4), 26, 6, 512
    R4_GLOBAL_LOAD_B128 (32+6*(%1)), 1, 6, 0
%endmacro

%macro REDUCE_BLOCK 2
    ; %1 is the first FIFO slot. %2 is one for a full refill.
    ; With a partial refill, count only old loads in the wait threshold.
    %assign pending DEPTH
    %if !%2
        %assign pending DEPTH-%1
    %endif
    ; Alternate v10/v12 for the running maximum. v14:21 hold
    ; exp(old_max - new_max) and exp(split_max - new_max).
    %assign i 0
    %rep WIDTH
        %assign b %1+i
        %assign old (10+2*(i&1))
        %assign new (12-2*(i&1))
        R4_S_WAIT_LOADCNT (2*(pending-1-i)+1)
        R4_V_MAX_NUM_F32_E32 new, R_VSRC(old), (36+6*b)
        R4_V_SUB_F32_E32 14+2*i, R_VSRC(old), new
        R4_V_SUB_F32_E32 15+2*i, R_VSRC(36+6*b), new
        %assign i i+1
    %endrep
    %assign i 0
    %rep WIDTH*2
        R4_V_MUL_F32_E32 14+i, 27, 14+i
        %assign i i+1
    %endrep
    %assign i 0
    %rep WIDTH*2
        R4_V_EXP_F32_E32 14+i, R_VSRC(14+i)
        %assign i i+1
    %endrep
    R4_S_WAIT_LOADCNT (2*(pending-WIDTH))
    %assign i 0
    %rep WIDTH
        %assign b %1+i
        R4_V_MUL_F32_E32 11, R_VSRC(11), 14+2*i
        %assign j 0
        %rep 4
            R4_V_MUL_F32_E32 6+j, R_VSRC(6+j), 14+2*i
            %assign j j+1
        %endrep
        R4_V_FMAC_F32_E32 11, R_VSRC(37+6*b), 15+2*i
        %assign j 0
        %rep 4
            R4_V_FMAC_F32_E32 6+j, R_VSRC(32+6*b+j), 15+2*i
            %assign j j+1
        %endrep
        %if %2
            ISSUE_SPLIT b
        %elif b < DEPTH-1
            R4_S_CMP_LT_U32 23, R_IMM(b+1)
            R4_S_CBRANCH_SCC1 .skip_%[b]
            ISSUE_SPLIT b
            .skip_%[b]:
        %endif
        %assign i i+1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, (32+6*DEPTH), 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B64        4,  0, 0                   ; s[4:5] = out
    R4_S_LOAD_B64        6,  0, 32                  ; s[6:7] = partials
    R4_S_LOAD_B64        8,  0, 48                  ; s[8:9] = meta
    R4_S_LOAD_B256       12, 0, 64                  ; s[12:13]=err, s14=M, s15=n_q, s16=n_kv, s17=grid_splits, s18=q_stride, s19=bt_stride
    R4_S_WAIT_KMCNT      0

    CHUNK_UDIV_MOD         2, 15, 20, 21, 22, 2, 3    ; s20 = row, s21 = head
    R4_S_CMP_LT_U32      20, 14
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    R4_S_LSHL_B32        22, 20, R_IMM(4)
    CHUNK_ADD_U64_U32      8, 22
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_GLOBAL_LOAD_B32   2, 1, 8, 4                 ; seq_slot (+4)
    R4_GLOBAL_LOAD_B32   3, 1, 8, 12                ; n_splits (+12)
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 22, 2                    ; s22 = seq_slot
    R4_V_READFIRSTLANE_B32 23, 3                    ; s23 = n_splits
    R4_S_CMP_EQ_U32      22, R_NEG(1)
    R4_S_CBRANCH_SCC0    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_CMP_LT_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .do_merge
    R4_S_ENDPGM

.do_merge:
    CHUNK_ADD_MUL_U64      4, 20, 18, 24, 25
    R4_S_LSHL_B32        24, 21, R_IMM(8)
    CHUNK_ADD_U64_U32      4, 24

    R4_S_MUL_I32         24, 20, 17
    R4_S_MUL_I32         24, 24, 15
    R4_S_ADD_CO_U32      24, 24, 21
    R4_S_MOV_B32_LIT     25, 528
    CHUNK_ADD_MUL_U64      6, 24, 25, 26, 27

    R4_S_MUL_I32         26, 15, 25                 ; s26 = split_step_bytes = n_q * 528
    R4_S_MOV_B32_LIT     27, 0x3FB8AA3B             ; log2(e)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; lane * 16 B
    R4_V_MOV_B32_E32     26, R_IMM(0)

    ; Load split 0 directly into running state (v[6:9], v[10:11])
    R4_GLOBAL_LOAD_B128  6, 1, 6, 0
    R4_GLOBAL_LOAD_B64   10, 26, 6, 512
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)

    R4_S_CMP_LT_U32 23, R_IMM(DEPTH)
    R4_S_CBRANCH_SCC1 .short
%assign b 0
%rep DEPTH
    ISSUE_SPLIT b
    %assign b b+1
%endrep
    R4_S_WAIT_LOADCNT (DEPTH*2)
.batch:
    R4_S_CMP_LT_U32 23, R_IMM(2*DEPTH)
    R4_S_CBRANCH_SCC1 .last
%assign f 0
%rep DEPTH/WIDTH
    REDUCE_BLOCK f, 1
    %assign f f+WIDTH
%endrep
    R4_S_SUB_CO_U32 23, 23, R_IMM(DEPTH)
    R4_S_BRANCH .batch

.last:
    R4_S_SUB_CO_U32 23, 23, R_IMM(DEPTH)
%assign f 0
%rep DEPTH/WIDTH
    REDUCE_BLOCK f, 0
    %assign f f+WIDTH
%endrep
    R4_S_BRANCH .tail
.short:
%assign b 0
%rep DEPTH-1
    R4_S_CMP_LT_U32 23, R_IMM(b+1)
    R4_S_CBRANCH_SCC1 .tail
    ISSUE_SPLIT b
    %assign b b+1
%endrep
.tail:
    R4_S_WAIT_LOADCNT 0
%assign b 0
%rep DEPTH-1
    R4_S_CMP_LT_U32 23, R_IMM(b+1)
    R4_S_CBRANCH_SCC1 .merge_done
    MERGE_STEP_ML (32+6*b+4)
    MERGE_STEP_O (32+6*b)
    %assign b b+1
%endrep
.merge_done:
    R4_V_RCP_F32_E32     11, R_VSRC(11)
%assign j 0
%rep 4
    R4_V_MUL_F32_E32 6+j, R_VSRC(6+j), 11
    %assign j j+1
%endrep
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    BF16_STORE4          1, 6, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
