; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dspark_attn_merge.asm - Pipelined Split-KV Merge for DSpark 4096-Window GQA
;
; Merges n_splits FP32 partials written by k_dspark_attn_4096 (528 B/split:
; 128 FP32 O + m + l + 2 pad) in ascending order via pipelined 8/4/1 split
; batches, normalizes O /= l, and stores BF16 [M, n_q, 128] to out_ptr.
;
; Shares the exact 96-byte DsparkAttnKernarg with k_dspark_attn_4096:
;   +0x00: u64 out_ptr
;   +0x30: u32 M
;   +0x34: u32 n_q
;   +0x4C: u32 n_splits
;   +0x50: u64 partials_ptr
;
; Launch: block_x = 32, grid_x = M * n_q * 32, lds_bytes = 0, vgprs = 84
; ============================================================================
bits 64
%include "dspark_common.inc"

%macro DS_MERGE_ML 1 ; v_m_s (m_s = %1, l_s = %1+1)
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

%macro DS_MERGE_O 1 ; v_o_s (o_s[0..3] = %1..%1+3)
    %assign %%j 0
    %rep 4
        R4_V_MUL_F32_E32  6+%%j, R_VSRC(6+%%j), 22
        R4_V_FMAC_F32_E32 6+%%j, R_VSRC((%1)+%%j), 23
        %assign %%j %%j+1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 84, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = linear_head (row * n_q + q_head)

    ; Aligned SMEM loads from DsparkAttnKernarg (96 B):
    ;   +0x00 (B64)  -> s[4:5] = out_ptr
    ;   +0x30 (B64)  -> s12 = M, s13 = n_q
    ;   +0x40 (B256) -> s16=qstart, s17=win, s18=rmask, s19=n_splits, s[20:21]=partials_ptr
    R4_S_LOAD_B64        4,  0, 0
%ifdef MM_T4_PAGED
    R4_S_LOAD_B128       12, 0, 48                  ; s12=M_per_seq, s13=n_q, s14=n_kv, s15=n_seqs
%else
    R4_S_LOAD_B64        12, 0, 48
%endif
    R4_S_LOAD_B256       16, 0, 64                  ; s19=n_splits, s[20:21]=partials, s[22:23]=seq_descs (T4)
    R4_S_WAIT_KMCNT      0

    ; Exit early if n_splits < 2 or linear_head out of range (or inactive seq in T4)
    R4_S_CMP_LT_U32      19, R_IMM(2)
    R4_S_CBRANCH_SCC1    .exit_early
    R4_S_MUL_I32         14, 12, 13                 ; heads_per_seq = M_per_seq * n_q
%ifdef MM_T4_PAGED
    R4_S_MUL_I32         24, 14, 15                 ; total_heads = heads_per_seq * n_seqs
    R4_S_CMP_LT_U32      2, 24
    R4_S_CBRANCH_SCC0    .exit_early
    DSPARK_UDIV_MOD         2, 14, 25, 26, 28, 2, 3    ; s25 = seq_idx
    R4_S_LSHL_B32        28, 25, R_IMM(5)
    R4_S_ADD_CO_U32      28, 28, R_IMM(28)          ; +0x1C = seq_active
    R4_S_ADD_CO_U32      28, 22, 28
    R4_S_ADD_CO_CI_U32   29, 23, R_IMM(0)
    R4_S_LOAD_B32        28, 28, 0
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .head_ok
%else
    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .head_ok
%endif
.exit_early:
    R4_S_ENDPGM

.head_ok:
    ; out_ptr += linear_head * 256
    R4_S_MOV_B32_LIT     24, 256
    DSPARK_ADD_MUL_U64      4, 2, 24, 28, 29

    ; partials_ptr += (linear_head * n_splits) * 528
    R4_S_MUL_I32         25, 2, 19
    R4_S_MOV_B32_LIT     26, 528                    ; s26 = split_step_bytes = 528
    DSPARK_ADD_MUL_U64      20, 25, 26, 28, 29

    R4_S_MOV_B32_LIT     27, 0x3FB8AA3B             ; s27 = log2(e)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = lane * 16 B (4 FP32)
    R4_V_MOV_B32_E32     26, R_IMM(0)               ; v26 = 0 (scalar offset for m, l)

    ; Load split 0 directly into running state (v[6:9], v[10:11])
    R4_GLOBAL_LOAD_B128  6, 1, 20, 0
    R4_GLOBAL_LOAD_B64   10, 26, 20, 512
    R4_S_WAIT_LOADCNT    0
    R4_S_SUB_CO_U32      23, 19, R_IMM(1)           ; s23 = remaining splits (>= 1)

    ; --- Pipelined 8-split batch loop ---
.batch8_chk:
    R4_S_CMP_LT_U32      23, R_IMM(8)
    R4_S_CBRANCH_SCC1    .batch4_chk

    %assign b 0
    %rep 8
        DSPARK_ADD_U64_U32     20, 26
        R4_GLOBAL_LOAD_B64  (32 + 6*b + 4), 26, 20, 512
        R4_GLOBAL_LOAD_B128 (32 + 6*b + 0), 1,  20, 0
        %assign b b+1
    %endrep

    %assign b 0
    %rep 8
        R4_S_WAIT_LOADCNT (2 * (7 - b) + 1)
        DS_MERGE_ML       (32 + 6*b + 4)
        R4_S_WAIT_LOADCNT (2 * (7 - b))
        DS_MERGE_O        (32 + 6*b + 0)
        %assign b b+1
    %endrep

    R4_S_SUB_CO_U32      23, 23, R_IMM(8)
    R4_S_BRANCH          .batch8_chk

    ; --- Pipelined 4-split batch ---
.batch4_chk:
    R4_S_CMP_LT_U32      23, R_IMM(4)
    R4_S_CBRANCH_SCC1    .tail_chk

    %assign b 0
    %rep 4
        DSPARK_ADD_U64_U32     20, 26
        R4_GLOBAL_LOAD_B64  (32 + 6*b + 4), 26, 20, 512
        R4_GLOBAL_LOAD_B128 (32 + 6*b + 0), 1,  20, 0
        %assign b b+1
    %endrep

    %assign b 0
    %rep 4
        R4_S_WAIT_LOADCNT (2 * (3 - b) + 1)
        DS_MERGE_ML       (32 + 6*b + 4)
        R4_S_WAIT_LOADCNT (2 * (3 - b))
        DS_MERGE_O        (32 + 6*b + 0)
        %assign b b+1
    %endrep

    R4_S_SUB_CO_U32      23, 23, R_IMM(4)

    ; --- Scalar tail for remaining 0..3 splits ---
.tail_chk:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge_done
.merge_tail:
    DSPARK_ADD_U64_U32      20, 26
    R4_GLOBAL_LOAD_B64   12, 26, 20, 512
    R4_GLOBAL_LOAD_B128  2,  1,  20, 0
    R4_S_WAIT_LOADCNT    1
    DS_MERGE_ML          12
    R4_S_WAIT_LOADCNT    0
    DS_MERGE_O           2
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .merge_tail

.merge_done:
    R4_V_RCP_F32_E32     11, R_VSRC(11)
    %assign j 0
    %rep 4
        R4_V_MUL_F32_E32 6+j, R_VSRC(6+j), 11
        %assign j j+1
    %endrep
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 B (4 BF16)
    BF16_STORE4          1, 6, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
