; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; SPX dense MXFP8, BF16 input/output, FP32 accumulation.
; Reuse the scalar linear and gate+up arguments for all three streams.
; Eight waves partition K in 128-element blocks and reduce in LDS.
; A workgroup computes up to 16 rows of one or two 16-column panels.
bits 64
%include "kernels/chunk_attention.inc"
%include "kernels/activation.inc"
%ifndef MM_BF16_ACT
    %error "MXFP8 split-K requires BF16 activations"
%endif
%ifdef MM_BATCH
    %define ROWS 16
    %ifndef MM_TILE_BITS
        %define MM_TILE_BITS MM_ROW_BITS
    %endif
    %define TILE_ROWS (1 << MM_TILE_BITS)
%elifdef MM_PREFILL
    %define ROWS MM_ROWS
%else
    %define ROWS 1
%endif
%ifdef MM_PACKED_STRIDE
    %define MM_HAS_M_ARG 1
%elifdef MM_T4_PAGED
    %define MM_HAS_M_ARG 1
%endif
%ifdef SWIGLU
    %define PROJS 2
%ifdef MM_HAS_M_ARG
    %define ARG_BYTES 64
%else
    %define ARG_BYTES 56
%endif
%else
    %define PROJS 1
    %define ARG_BYTES 48
    %define MX_BITS 8
    %include "kernels/mx_dot.inc"
%endif
%define SPLIT 8
%define STEP (128*SPLIT)
%define SPLIT_SHIFT 10
%define SPLIT_BYTES (1 << SPLIT_SHIFT)
%define LDS_PER_PROJ (SPLIT_BYTES*SPLIT)

; v_cvt_scale_pk8_bf16_fp8 dest[0:3], packed[0:1], scale
%macro UNPACK8 3
    dd 0xd6a90000 | (%1), 0x02020100 | (%2) | ((%3) << 9)
%endmacro

; Target projections use 16-column panels. The draft has independent
; row strides and row-major weights. Keep the same launch ABI for both.
%define PANEL 1
%ifdef MM_CHUNK_PREFILL
    %ifndef MM_PACKED_STRIDE
        %define PANEL 16
    %endif
%endif
; Use the second accumulator for the adjacent panel in chunk linear
; projections. All target widths, including grouped QKV, divide by 32.
%define COL_SHIFT 4
%if PANEL == 16 && ROWS == 16 && PROJS == 1
    %define COL_SHIFT 5
    %define PROJS 2
%endif
%define UNROLL 1
%if PANEL = 16 && ROWS < 16
    %ifdef SWIGLU
        ; Target gate/up always has K=6144, six split-K iterations.
        %define UNROLL 2
    %else
        %define PIPE_QKV
    %endif
%endif
%define BLOCK_REGS (32 + 16*PROJS)
%define TEMP (32 + UNROLL*BLOCK_REGS)
%ifdef PIPE_QKV
    %define REGS 120
%else
    %define REGS (TEMP + 16*PROJS)
%endif
GFX1250_KERNEL_DESC 256, ARG_BYTES, (LDS_PER_PROJ*PROJS), REGS, 0, 0x80
times (256-64) db 0
    R4_S_MOV_B32 2, S_TTMP9
    R4_S_LOAD_B256 4, 0, 0
    R4_S_LOAD_B128 12, 0, 32
%ifdef SWIGLU
%ifdef MM_HAS_M_ARG
    R4_S_LOAD_B128 16, 0, 48
%else
    R4_S_LOAD_B64 16, 0, 48
%endif
%endif
%ifndef MM_T4_PAGED
%ifdef MM_BATCH
    ; Consecutive workgroups reuse the same 16 weight rows.
    R4_S_AND_B32 25, 2, R_IMM(TILE_ROWS/16-1)
    R4_S_LSHL_B32 25, 25, R_IMM(4)
    R4_S_LSHR_B32 2, 2, R_IMM(MM_TILE_BITS-4)
%else
    R4_S_MOV_B32 25, R_IMM(0)
%endif
    R4_S_LSHL_B32 2, 2, R_IMM(COL_SHIFT)
%endif
    R4_S_WAIT_KMCNT 0
%ifdef SWIGLU
%ifdef MM_HAS_M_ARG
    R4_S_MOV_B32 24, 18
%endif
%ifdef MM_T4_PAGED
    R4_S_CMP_EQ_U32 24, R_IMM(0)
    R4_S_CBRANCH_SCC1 .end
    R4_S_ADD_CO_U32 26, 24, R_IMM(15)
    R4_S_LSHR_B32 26, 26, R_IMM(4)
    CHUNK_UDIV_MOD 2, 26, 27, 25, 28, 2, 3
    R4_S_LSHL_B32 25, 25, R_IMM(4)
    R4_S_LSHL_B32 2, 27, R_IMM(4)
    R4_S_CMP_LT_U32 2, 16
    R4_S_CBRANCH_SCC0 .end
%endif
    R4_S_MOV_B32 18, 17
%ifdef MM_PACKED_STRIDE
    R4_S_LSHL_B32 19, 18, R_IMM(1)
    R4_S_LSHL_B32 20, 16, R_IMM(1)
%else
    R4_S_MOV_B32_LIT 19, MM_ROW_BYTES
%endif
%else
    ; {out, W, S, x, N, K, flags/M, pad}, with up to four additional
    ; {out, W, S, N, pad} records for grouped Q/K/V/index Q/index K.
%ifdef MM_HAS_M_ARG
    R4_S_MOV_B32 24, 14
%endif
%ifdef MM_T4_PAGED
    R4_S_CMP_EQ_U32 24, R_IMM(0)
    R4_S_CBRANCH_SCC1 .end
    R4_S_ADD_CO_U32 26, 24, R_IMM(15)
    R4_S_LSHR_B32 26, 26, R_IMM(4)
    CHUNK_UDIV_MOD 2, 26, 27, 25, 28, 2, 3
    R4_S_LSHL_B32 25, 25, R_IMM(4)
    R4_S_LSHL_B32 2, 27, R_IMM(COL_SHIFT)
%endif
    R4_S_MOV_B32 14, 10
    R4_S_MOV_B32 15, 11
    R4_S_MOV_B32 18, 13
    MX_GROUP_ROW
%if COL_SHIFT == 5
    ; Form the second weight and scale bases after selecting the
    ; projection. A panel contains 16*K bytes and 16*K/32 scales.
    R4_S_MOV_B32 10, 6
    R4_S_MOV_B32 11, 7
    R4_S_MOV_B32 12, 8
    R4_S_MOV_B32 13, 9
    R4_S_LSHL_B32 26, 18, R_IMM(4)
    CHUNK_ADD_U64_U32 10, 26
    R4_S_LSHR_B32 26, 18, R_IMM(1)
    CHUNK_ADD_U64_U32 12, 26
%endif
%ifdef MM_PACKED_STRIDE
    R4_S_LSHL_B32 19, 18, R_IMM(1)
    R4_S_LSHL_B32 20, 12, R_IMM(1)
%else
    R4_S_MOV_B32_LIT 19, MM_ROW_BYTES
%endif
%endif
%ifdef MM_HAS_M_ARG
    R4_S_CMP_EQ_U32 24, R_IMM(0)
    R4_S_CBRANCH_SCC0 .have_m
%ifdef MM_BATCH
    R4_S_MOV_B32_LIT 24, TILE_ROWS
%else
    R4_S_MOV_B32 24, R_IMM(ROWS)
%endif
.have_m:
%ifdef MM_BATCH
    R4_S_CMP_GE_U32 25, 24
    R4_S_CBRANCH_SCC1 .end
%endif
    R4_S_SUB_CO_U32 21, 24, R_IMM(1)
%endif
    ; v1 wave, v2 column, v3 source row, v4 lane half (0 or 16).
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_AND_B32_E32 2, R_IMM(15), 0
    R4_V_ADD_NC_U32_E32 2, 2, 2
    R4_V_AND_B32_E32 3, R_IMM(ROWS-1), 0
    R4_V_AND_B32_E32 4, R_IMM(16), 0
    R4_V_ADD_NC_U32_E32 3, 25, 3
%ifdef MM_HAS_M_ARG
    R4_V_CMP_GT_U32_E32 24, 3
    R4_V_CNDMASK_B32_E32 3, 21, 3
%endif
%if PANEL = 16
    ; W [N/16, K/32, 16, 32], S [N/16, K/128, 16, 4].
    ; One wave reads consecutive 512-byte slices, with a shared
    ; four-byte scale word for lanes c and c+16.
    R4_S_MUL_I32 26, 2, 18
    R4_V_LSHLREV_B32_E32 6, R_IMM(11), 1
    R4_V_ADD_NC_U32_E32 6, 26, 6
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 6
    R4_V_AND_B32_E32 5, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_V_ADD_NC_U32_E32 7, R_VSRC(5), 7
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 5
    R4_V_ADD_NC_U32_E32 6, R_VSRC(5), 6
%else
    R4_V_MUL_LO_U32 6, R_VSRC(2), 18
    R4_V_LSHLREV_B32_E32 7, R_IMM(7), 1
    R4_V_ADD_NC_U32_E32 6, R_VSRC(7), 6
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 6
%endif
    R4_V_ADD_NC_U32_E32 6, R_VSRC(4), 6
    R4_V_MUL_LO_U32 3, R_VSRC(3), 19
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 1
    R4_V_ADD_NC_U32_E32 3, R_VSRC(5), 3
    R4_V_LSHLREV_B32_E32 5, R_IMM(1), 4
    R4_V_ADD_NC_U32_E32 3, R_VSRC(5), 3
    R4_S_MOV_B32 40, R_IMM(0)
    R4_S_MOV_B32_LIT 41, 0x01010101
    R4_S_MOV_B32_LIT 42, 0x02020202
    R4_S_MOV_B32_LIT 43, 0x03030303
    R4_S_MOV_B32_LIT 31, STEP*PANEL*UNROLL
    R4_S_MOV_B32_LIT 32, STEP*2*UNROLL
    R4_S_MOV_B32_LIT 33, STEP*PANEL*UNROLL/32
    R4_S_LSHR_B32 30, 18, R_IMM(10)
%if UNROLL = 2
    ; Reject incompatible gate/up strides before issuing either block.
    R4_S_CMP_EQ_U32 30, R_IMM(6)
    R4_S_CBRANCH_SCC0 .end
%endif
    %assign i 0
    %rep 8*PROJS
        R4_V_MOV_B32_E32 8+i, R_IMM(0)
        %assign i i+1
    %endrep
%ifndef SWIGLU
    ; O, dense down and QKV have K=2048, 3072 and 6144. Shared
    ; down has K=768 (or any K<1024 multiple of 128), so unused waves
    ; contribute zero and issue no loads.
    R4_S_CMP_EQ_U32 30, R_IMM(0)
    R4_S_CBRANCH_SCC0 .active
    R4_S_MOV_B32 30, R_IMM(1)
    R4_S_LSHR_B32 22, 18, R_IMM(7)
    R4_V_CMP_GT_U32_E32 22, 1
    R4_S_MOV_B32 S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ .reduce
%endif
.active:
%ifdef PIPE_QKV
    ; At K=6144 the small-row linear kernel streams 24 WMMA steps.
    ; Keep six steps in flight in v32..103, one scale VGPR per four
    ; steps in v24..29, and alternating conversion buffers in v104..119.
    ; O and down use the shorter loop below.
    R4_S_CMP_EQ_U32 30, R_IMM(6)
    R4_S_CBRANCH_SCC0 .loop
    %macro ISSUE_QKV 1
        %assign %%v 32 + ((%1) % 6)*12
        %assign %%block (%1)/4
        %assign %%tile (%1) & 3
        %if %%tile = 0
            R4_GLOBAL_LOAD_B32 24+%%block, 7, 8, %%block*512
        %endif
        R4_GLOBAL_LOAD_B128 %%v, 6, 6, %%block*16384 + %%tile*512
        R4_GLOBAL_LOAD_B128 %%v+4, 3, 14, %%block*2048 + %%tile*64
        R4_GLOBAL_LOAD_B128 %%v+8, 3, 14, %%block*2048 + %%tile*64 + 16
    %endmacro
    %assign i 0
    %rep 6
        ISSUE_QKV i
        %assign i i+1
    %endrep
    %assign i 0
    %rep 24
        %assign last (i+5 < 24 ? i+5 : 23)
        ; Three loads per later step, plus a scale at each block boundary.
        %assign pending 3*(last-i) + last/4 - i/4
        %assign v 32 + (i % 6)*12
        %assign dst 104 + (i&1)*8
        R4_S_WAIT_LOADCNT pending+2
        R4_V_PERM_B32 30, R_VSRC(24+i/4), R_VSRC(24+i/4), 40+(i&3)
        UNPACK8 dst,   v,   30
        UNPACK8 dst+4, v+2, 30
        R4_S_WAIT_LOADCNT pending
        G1250_V_WMMA_F32_16X16X32_BF16 8, v+4, dst, 8
        %if i+6 < 24
            ISSUE_QKV i+6
        %endif
        %assign i i+1
    %endrep
    R4_S_BRANCH .reduce
%endif
.loop:
    ; v3 activation offset, v6 weight offset, v7 scale offset.
    %assign b 0
    %rep UNROLL
        %assign v 32+b*BLOCK_REGS
        %assign p 0
        %rep PROJS
            R4_GLOBAL_LOAD_B32 24+b*PROJS+p, 7, 8+4*p, b*STEP*PANEL/32
            %assign p p+1
        %endrep
        %assign i 0
        %rep 4
            %assign p 0
            %rep PROJS
                R4_GLOBAL_LOAD_B128 v+16*p+4*i, 6, 6+4*p, (b*STEP+32*i)*PANEL
                %assign p p+1
            %endrep
            R4_GLOBAL_LOAD_B128 v+16*PROJS+8*i,   3, 14, b*STEP*2+64*i
            R4_GLOBAL_LOAD_B128 v+16*PROJS+8*i+4, 3, 14, b*STEP*2+64*i+16
            %assign i i+1
        %endrep
        %assign b b+1
    %endrep
    CHUNK_ADD_U64_U32 14, 32
    CHUNK_ADD_U64_U32 6, 31
    CHUNK_ADD_U64_U32 8, 33
%if PROJS == 2
    CHUNK_ADD_U64_U32 10, 31
    CHUNK_ADD_U64_U32 12, 33
%endif
    %assign b 0
    %rep UNROLL
        %assign v 32+b*BLOCK_REGS
        %assign i 0
        %rep 4
            %assign pending (UNROLL-b-1)*(5*PROJS+8) + (3-i)*(2+PROJS)
            %assign dst TEMP + (i&1)*8*PROJS
            R4_S_WAIT_LOADCNT pending+2
            %assign p 0
            %rep PROJS
                %assign scale 24+b*PROJS+p
                R4_V_PERM_B32 30+p, R_VSRC(scale), R_VSRC(scale), 40+i
                UNPACK8 dst+8*p,   v+16*p+4*i,   30+p
                UNPACK8 dst+8*p+4, v+16*p+4*i+2, 30+p
                %assign p p+1
            %endrep
            R4_S_WAIT_LOADCNT pending
            G1250_V_WMMA_F32_16X16X32_BF16 8, v+16*PROJS+8*i, dst, 8
%if PROJS == 2
            G1250_V_WMMA_F32_16X16X32_BF16 16, v+16*PROJS+8*i, dst+8, 16
%endif
            %assign i i+1
        %endrep
        %assign b b+1
    %endrep
    R4_S_SUB_CO_U32 30, 30, R_IMM(UNROLL)
    R4_S_CMP_GE_U32 30, R_IMM(UNROLL)
    R4_S_CBRANCH_SCC1 .loop
%ifndef SWIGLU
.reduce:
    R4_S_MOV_B32 S_EXEC_LO, R_NEG(1)
%endif
    ; Transpose to [projection, split, row, column] in LDS.
    R4_V_LSHLREV_B32_E32 5, R_IMM(SPLIT_SHIFT), 1
    R4_V_AND_B32_E32 3, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_V_ADD_NC_U32_E32 5, R_VSRC(3), 5
    ; The upper half-wave owns rows 8..15, 512 bytes after rows 0..7.
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 4
    R4_V_ADD_NC_U32_E32 5, R_VSRC(3), 5
    %assign i 0
    %rep 8*PROJS
        R4_DS_STORE_B32 5, 8+i, (i/8)*LDS_PER_PROJ + 64*(i&7)
        %assign i i+1
    %endrep
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER

    ; One thread per output element. Discard duplicated/out-of-range rows.
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0
%ifdef MM_HAS_M_ARG
    R4_V_ADD_NC_U32_E32 3, 25, 3
    R4_V_CMP_GT_U32_E32 24, 3
    R4_S_MOV_B32 S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ .end
%elif ROWS < 16
    R4_V_CMP_GT_U32_E32 R_IMM(ROWS), 3
    R4_S_MOV_B32 S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ .end
%endif
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    %assign i 0
    %rep SPLIT*PROJS
        R4_DS_LOAD_B32 8+i, 5, i*SPLIT_BYTES
        %assign i i+1
    %endrep
%ifdef MM_PACKED_STRIDE
    R4_V_MUL_LO_U32 3, R_VSRC(3), 20
%elifdef MM_T4_PAGED
    R4_V_MUL_LO_U32 3, R_VSRC(3), 19
%else
    R4_V_ADD_NC_U32_E32 3, 25, 3
    R4_V_MUL_LO_U32 3, R_VSRC(3), 19
%endif
    R4_V_LSHLREV_B32_E32 5, R_IMM(1), 2
    R4_V_ADD_NC_U32_E32 3, R_VSRC(5), 3
    R4_S_WAIT_DSCNT 0
    %assign p 0
    %rep PROJS
        %assign base 8+SPLIT*p
        %assign i 0
        %rep 4
            R4_V_ADD_F32_E32 base+i, R_VSRC(base+i), base+i+4
            %assign i i+1
        %endrep
        R4_V_ADD_F32_E32 base, R_VSRC(base), base+2
        R4_V_ADD_F32_E32 base+1, R_VSRC(base+1), base+3
        R4_V_ADD_F32_E32 base, R_VSRC(base), base+1
        %assign p p+1
    %endrep
%ifdef SWIGLU
    R4_V_MOV_B32_E32 12, R_VSRC(16)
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
%if COL_SHIFT == 5
    ACT_STORE 3, 16, 4, 32
%endif
.end:
    R4_S_ENDPGM
