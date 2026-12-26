; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Routed W4A16 experts. Four waves split K for a 16-column panel,
; except in the TP down projection where each of two waves computes
; two adjacent panels with no reduction. The loader packs each
; 16-column panel for contiguous B128 loads, software-pipelined
; across K-iterations so the next iteration's weights and scales overlap
; with the current iteration's unpack and WMMA.
; Kernarg {out, W, S, Wup, Sup, x, plan, reserved}. Down ignores Wup/Sup.
; Both projections write BF16 [pair, column] in plan order, bit-identical
; across M=1, M=8, and M=64/256/1024.
bits 64
%include "gfx1250_strict.inc"
%include "kernels/activation.inc"
%ifndef MM_BF16_ACT
    %error "Grouped expert projections require BF16 activations"
%endif
%ifdef DOWN
    %define N 6144
%ifdef MM_TP_EXPERTS
    ; Use both accumulators for down. One wave covers 32 columns.
    %define PROJS 2
    %define VGPR_COUNT 128
    %define K 768
    %define DIV_SHIFT 22
    %define SPLIT 1
    %define COL_SHIFT 6
%else
    %define PROJS 1
    %define VGPR_COUNT 112
    %define K 3072
    %define DIV_SHIFT 24
%endif
%else
    %define K 6144
    %define PROJS 2
    %define VGPR_COUNT 128
%ifdef MM_TP_EXPERTS
    %define N 768
    %define DIV_SHIFT 21
%else
    %define N 3072
    %define DIV_SHIFT 23
%endif
%endif
%ifndef SPLIT
    %define SPLIT 4
    %define COL_SHIFT 4
%endif
%define STEP (128*SPLIT)
%define N_W_LOADS (3*PROJS)
%ifdef MM_CHUNK_MOE
    %define TILE_ROWS 16
    %define SPLIT_SHIFT 10
%else
    %define TILE_ROWS 8
    %define SPLIT_SHIFT 9
%endif
%define SPLIT_BYTES (1 << SPLIT_SHIFT)
%define LDS_PER_PROJ (SPLIT_BYTES*SPLIT)
%macro ADD_BASE 2
    R4_S_ADD_CO_U32    %1, %1, %2
    R4_S_ADD_CO_CI_U32 %1+1, %1+1, R_IMM(0)
%endmacro
; v_cvt_scale_pk8_bf16_fp4 dest[0:3], packed, scale
%macro UNPACK8 3
    dd 0xd6a00000 | (%1), 0x02020100 | (%2) | ((%3) << 9)
%endmacro

; Issue 16-byte weight loads + scale load(s) for one K=128 stage (0 or 1),
; then advance W and S by 16*STEP/2 and 16*STEP/32 bytes.
; Stage 0 -> sbuf=v[24:25], wbuf=v[32:47]; Stage 1 -> sbuf=v[26:27], wbuf=v[48:63].
%macro ISSUE_WS 1
    %assign _ws_sb (24 + 2*(%1))
    %assign _ws_wb (32 + 16*(%1))
    R4_GLOBAL_LOAD_B32  _ws_sb,   7, 8, 0
%if SPLIT == 1
    R4_GLOBAL_LOAD_B32  _ws_sb+1, 7, 8, 16*K/32
%elifndef DOWN
    R4_GLOBAL_LOAD_B32  _ws_sb+1, 7, 12, 0
%endif
    R4_GLOBAL_LOAD_B128 _ws_wb,   6, 6, 0
    R4_GLOBAL_LOAD_B128 _ws_wb+4, 6, 6, 512
%if SPLIT == 1
    R4_GLOBAL_LOAD_B128 _ws_wb+8,  6, 6, 16*K/2
    R4_GLOBAL_LOAD_B128 _ws_wb+12, 6, 6, 16*K/2+512
%elifndef DOWN
    R4_GLOBAL_LOAD_B128 _ws_wb+8,  6, 10, 0
    R4_GLOBAL_LOAD_B128 _ws_wb+12, 6, 10, 512
%endif
    ADD_BASE 6, 31
    ADD_BASE 8, 44
%ifndef DOWN
    ADD_BASE 10, 31
    ADD_BASE 12, 44
%endif
%endmacro

; Issue 8x B128 BF16 activation loads into v[64:95] and advance x pointer.
%macro ISSUE_ACT 0
    %assign _i 0
    %rep 4
        R4_GLOBAL_LOAD_B128 64+8*_i, 3, 14, 64*_i
        R4_GLOBAL_LOAD_B128 68+8*_i, 3, 14, 64*_i+16
        %assign _i _i+1
    %endrep
    ADD_BASE 14, 32
%endmacro

; Compute stage %1. When %2 is set, keep the next weights and scales
; outstanding behind this stage's eight activation loads. TP down issues
; both stages in the caller. TP gate/up queues the next stage here.
%macro COMPUTE_STAGE 2
    %assign _sb (24 + 2*(%1))
    %assign _wb (32 + 16*(%1))
    %assign _tail ((%2) * N_W_LOADS)
%ifdef MM_TP_EXPERTS
%if %2 && SPLIT > 1
    ISSUE_WS (1 - (%1))
%endif
    R4_S_WAIT_LOADCNT (8 + _tail)
%else
    R4_S_WAIT_LOADCNT 8
%if %2
    ISSUE_WS (1 - (%1))
%endif
%endif
    %assign _i 0
    %rep 4
        %assign _p 0
        %rep PROJS
            %assign _dst (96 + (_i & 1) * (8 * PROJS) + 8 * _p)
            %assign _pw (_wb + 8 * _p)
            R4_V_PERM_B32 28+_p, R_VSRC(_sb+_p), R_VSRC(_sb+_p), 40+_i
            UNPACK8 _dst,   _pw+2*_i, 28+_p
            UNPACK8 _dst+4, _pw+2*_i+1, 28+_p
            %assign _p _p+1
        %endrep
        R4_S_WAIT_LOADCNT (_tail + (3 - _i) * 2)
        G1250_V_WMMA_F32_16X16X32_BF16 8, 64+8*_i, 96+(_i&1)*(8*PROJS), 8
%if PROJS == 2
        G1250_V_WMMA_F32_16X16X32_BF16 16, 64+8*_i, 96+(_i&1)*(8*PROJS)+8, 16
%endif
        %assign _i _i+1
    %endrep
%if %2 && SPLIT > 1
    ISSUE_ACT
%endif
%endmacro

%if SPLIT == 1
GFX1250_KERNEL_DESC 256, 64, 0, VGPR_COUNT, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 64, (LDS_PER_PROJ*PROJS), VGPR_COUNT, 0, 0x80
%endif
%include "moe_layout.inc"
times (MM_EXPERT_TAG_OFFSET - ($-$$)) db 0
dd MM_EXPERT_LAYOUT
times (256 - ($-$$)) db 0
    R4_S_MOV_B32 2, S_TTMP9
    R4_S_LOAD_B256 4, 0, 0
    R4_S_LOAD_B256 12, 0, 32
    ; floor(block / (N >> COL_SHIFT)). Factor out powers of two first for the
    ; large grid so the multiply cannot overflow in the chunk stream.
%ifdef MM_CHUNK_MOE
    R4_S_LSHR_B32 3, 2, R_IMM(DIV_SHIFT-17)
    R4_S_MOV_B32_LIT 28, 43691
    R4_S_MUL_I32 3, 3, 28
    R4_S_LSHR_B32 3, 3, R_IMM(17)
%else
    R4_S_MOV_B32_LIT 3, 43691
    R4_S_MUL_I32 3, 2, 3
    R4_S_LSHR_B32 3, 3, R_IMM(DIV_SHIFT)
%endif
    R4_S_WAIT_KMCNT 0
    R4_S_LOAD_B32 18, 16, 0
    R4_S_LSHL_B32 19, 3, R_IMM(6)
    R4_S_ADD_CO_U32 38, 16, 19
    R4_S_ADD_CO_CI_U32 39, 17, R_IMM(0)
    R4_S_LOAD_B256 20, 38, 64
    R4_S_MOV_B32_LIT 28, (N >> COL_SHIFT)
    R4_S_MUL_I32 28, 3, 28
    R4_S_SUB_CO_U32 2, 2, 28
    R4_S_LSHL_B32 2, 2, R_IMM(COL_SHIFT)
    R4_S_WAIT_KMCNT 0
    R4_S_CMP_LT_U32 3, 18
    R4_S_CBRANCH_SCC1 .active
    R4_S_ENDPGM
.active:
    ; s20 expert, s21 count, s23:s24 packed row IDs, s25 pair offset.
    ; v1 wave, v2 column, v3 source row, v4 lane half (0 or 16).
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
%if SPLIT == 1
    R4_V_LSHLREV_B32_E32 5, R_IMM(5), 1
    R4_V_AND_B32_E32 2, R_IMM(15), 0
    R4_V_ADD_NC_U32_E32 2, R_VSRC(5), 2
%else
    R4_V_AND_B32_E32 2, R_IMM(15), 0
%endif
    R4_V_ADD_NC_U32_E32 2, 2, 2
    R4_V_AND_B32_E32 3, R_IMM(TILE_ROWS-1), 0
    R4_V_AND_B32_E32 4, R_IMM(16), 0
%ifdef DOWN
    R4_V_CMP_GT_U32_E32 21, 3
    R4_V_CNDMASK_B32_E32 3, R_IMM(0), 3
    R4_V_ADD_NC_U32_E32 3, 25, 3
%elifdef MM_CHUNK_MOE
    ; Duplicate the first valid row for the unused lanes of a partial tile.
    R4_V_CMP_GT_U32_E32 21, 3
    R4_V_CNDMASK_B32_E32 3, R_IMM(0), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_GLOBAL_LOAD_U16 3, 3, 38, 96
    R4_S_WAIT_LOADCNT 0
%else
%ifdef MM_TP_EXPERTS
    ; The TP planner writes just count byte-sized row IDs.
    R4_V_CMP_GT_U32_E32 21, 3
    R4_V_CNDMASK_B32_E32 3, R_IMM(0), 3
%endif
    R4_V_MOV_B32_E32 5, 24
    R4_V_CMP_LE_U32_E32 R_IMM(4), 3
    R4_V_CNDMASK_B32_E32 5, 23, 5
    R4_V_AND_B32_E32 3, R_IMM(3), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 3
    R4_V_BFE_U32 3, R_VSRC(5), R_VSRC(3), R_IMM(8)
%endif
    R4_S_MOV_B32_LIT 28, N
    R4_S_MUL_I32 28, 20, 28
    R4_V_ADD_NC_U32_E32 5, 28, 2
    ; v6 = panel base + wave * 1024 + lane * 16. v7 indexes the
    ; corresponding 64-byte scale panel, shared by the half-waves.
    R4_V_LSHRREV_B32_E32 6, R_IMM(4), 5
    R4_S_MOV_B32_LIT 29, 16*K/2
    R4_V_MUL_LO_U32 6, R_VSRC(6), 29
%if SPLIT > 1
    R4_V_LSHLREV_B32_E32 5, R_IMM(10), 1
    R4_V_ADD_NC_U32_E32 6, R_VSRC(5), 6
%endif
    R4_V_LSHRREV_B32_E32 7, R_IMM(4), 6
    R4_V_AND_B32_E32 5, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_V_ADD_NC_U32_E32 7, R_VSRC(5), 7
    R4_V_AND_B32_E32 5, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5
    R4_V_ADD_NC_U32_E32 6, R_VSRC(5), 6
    R4_S_MOV_B32_LIT 29, K*2
    R4_V_MUL_LO_U32 3, R_VSRC(3), 29
%if SPLIT > 1
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 1
    R4_V_ADD_NC_U32_E32 3, R_VSRC(5), 3
%endif
    R4_V_LSHLREV_B32_E32 5, R_IMM(1), 4
    R4_V_ADD_NC_U32_E32 3, R_VSRC(5), 3
    R4_S_MOV_B32 40, R_IMM(0)
    R4_S_MOV_B32_LIT 41, 0x01010101
    R4_S_MOV_B32_LIT 42, 0x02020202
    R4_S_MOV_B32_LIT 43, 0x03030303
    R4_S_MOV_B32 30, R_IMM((K/STEP)/2)
    R4_S_MOV_B32_LIT 44, 16*STEP/32
    R4_S_MOV_B32_LIT 31, 16*STEP/2
    R4_S_MOV_B32_LIT 32, STEP*2
    %assign i 0
    %rep 8*PROJS
        R4_V_MOV_B32_E32 8+i, R_IMM(0)
        %assign i i+1
    %endrep

%if SPLIT == 1
    ; Three pairs of K=128 stages. Queue W0, A0, W1 together and
    ; reuse the activation registers for A1 after the last WMMA of A0.
.loop:
    ISSUE_WS 0
    ISSUE_ACT
    ISSUE_WS 1
    COMPUTE_STAGE 0, 1
    ISSUE_ACT
    COMPUTE_STAGE 1, 0
    R4_S_SUB_CO_U32 30, 30, R_IMM(1)
    R4_S_CMP_EQ_U32 30, R_IMM(0)
    R4_S_CBRANCH_SCC0 .loop
%else
    ; Prologue: launch iteration 0 weights+scales and activations.
    ISSUE_WS 0
    ISSUE_ACT
.loop:
    COMPUTE_STAGE 0, 1
    R4_S_SUB_CO_U32 30, 30, R_IMM(1)
    R4_S_CMP_EQ_U32 30, R_IMM(0)
    R4_S_CBRANCH_SCC1 .final
    COMPUTE_STAGE 1, 1
    R4_S_BRANCH .loop
.final:
    COMPUTE_STAGE 1, 0
%endif

%if SPLIT == 1
    ; Each half-wave holds one vector of 8 rows from the same column.
    R4_V_LSHRREV_B32_E32 5, R_IMM(1), 4
    R4_S_MOV_B32_LIT 32, N*2
    R4_V_ADD_NC_U32_E32 3, 25, 5
    R4_V_MUL_LO_U32 3, R_VSRC(3), 32
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 2
    R4_V_ADD_NC_U32_E32 3, R_VSRC(2), 3
    %assign i 0
    %rep 8
        R4_V_CMP_GT_U32_E32 21, 5
        R4_S_AND_SAVEEXEC_B32 33, S_VCC_LO
        R4_S_CBRANCH_EXECZ .done
        ACT_STORE 3, 8+i, 4, 0
        ACT_STORE 3, 16+i, 4, 32
        R4_S_MOV_B32 S_EXEC_LO, 33
        %if i < 7
            R4_V_ADD_NC_U32_E32 5, R_IMM(1), 5
            R4_V_ADD_NC_U32_E32 3, 32, 3
        %endif
        %assign i i+1
    %endrep
.done:
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
%else
    ; Transpose to [projection, split, row, column] in LDS.
    R4_V_LSHLREV_B32_E32 5, R_IMM(SPLIT_SHIFT), 1
    R4_V_AND_B32_E32 3, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_V_ADD_NC_U32_E32 5, R_VSRC(3), 5
%ifdef MM_CHUNK_MOE
    ; The upper half-wave owns rows 8..15, 512 bytes after rows 0..7.
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 4
    R4_V_ADD_NC_U32_E32 5, R_VSRC(3), 5
%else
    R4_V_CMP_EQ_U32_E32 R_IMM(0), 4
    R4_S_AND_SAVEEXEC_B32 33, S_VCC_LO
%endif
    %assign i 0
    %rep 8*PROJS
        R4_DS_STORE_B32 5, 8+i, (i/8)*LDS_PER_PROJ + 64*(i&7)
        %assign i i+1
    %endrep
%ifndef MM_CHUNK_MOE
    R4_S_MOV_B32 S_EXEC_LO, 33
%endif
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER

%macro REDUCE_ROWS 1
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0
%if %1
    R4_V_ADD_NC_U32_E32 3, R_IMM(%1), 3
%endif
    R4_V_CMP_GT_U32_E32 21, 3
    R4_S_AND_SAVEEXEC_B32 33, S_VCC_LO
    R4_S_CBRANCH_EXECZ .end
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    %assign i 0
    %rep SPLIT*PROJS
        R4_DS_LOAD_B32 8+i, 5, i*SPLIT_BYTES+%1*64
        %assign i i+1
    %endrep
    R4_S_MOV_B32_LIT 34, N
    R4_V_ADD_NC_U32_E32 3, 25, 3
    R4_V_MUL_LO_U32 3, R_VSRC(3), 34
    R4_V_ADD_NC_U32_E32 3, R_VSRC(2), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3
    R4_S_WAIT_DSCNT 0
    %assign p 0
    %rep PROJS
        %assign base 8+4*p
        R4_V_ADD_F32_E32 base, R_VSRC(base), base+2
        R4_V_ADD_F32_E32 base+1, R_VSRC(base+1), base+3
        R4_V_ADD_F32_E32 base, R_VSRC(base), base+1
        %assign p p+1
    %endrep
%ifndef DOWN
    ; SwiGLU-OAI in FP32.
    R4_S_MOV_B32_LIT 35, 0x40e00000
    R4_S_MOV_B32_LIT 36, 0xc0e00000
    R4_S_MOV_B32_LIT 37, 0xc01d265f
    R4_V_MIN_NUM_F32_E32 8, 35, 8
    R4_V_MIN_NUM_F32_E32 12, 35, 12
    R4_V_MAX_NUM_F32_E32 12, 36, 12
    R4_V_ADD_F32_E32 12, R_F1, 12
    R4_V_MUL_F32_E32 9, 37, 8
    R4_V_EXP_F32_E32 9, R_VSRC(9)
    R4_V_ADD_F32_E32 9, R_F1, 9
    R4_V_RCP_F32_E32 9, R_VSRC(9)
    R4_V_MUL_F32_E32 8, R_VSRC(8), 9
    R4_V_MUL_F32_E32 8, R_VSRC(8), 12
%endif
    ACT_STORE 3, 8, 4, 0
%endmacro
    REDUCE_ROWS 0
%ifdef MM_CHUNK_MOE
    R4_S_MOV_B32 S_EXEC_LO, 33
    REDUCE_ROWS 8
%endif
.end:
    R4_S_ENDPGM
%endif
