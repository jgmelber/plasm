; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; gfx1201 fp32 GQA decode, pass 1. One workgroup per (8 positions, KV head),
; one Wave32 per query sharing that KV head. Use k_l3_attn_merge after a BAR.
; Kernarg (64B, same in both passes):
;   +0 out, +8 Q, +16 K cache, +24 V cache (u64, as in dense/k_attn)
;   +32 u32 seq_len > 0, +36 u32 n_kv_heads (1,2,4,8), +40 u32 head_dim=128
;   +44 u32 gqa_shift (2 or 3), +48 f32 scale, +52 u32 chunks=ceil(seq_len/8)
;   +56 u64 scratch[chunks][n_heads], n_heads = n_kv_heads << gqa_shift
; Each 528B record holds f32 numerator[128], max, denominator and 8B padding.
; KV layout [position][kv_head][128]. Each buffer must fit 32-bit offsets.
; Launch: block_x=32<<gqa_shift, grid_x=32*n_heads*chunks, lds_bytes=0.

bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 88, 0, 0x80
times (256 - 64) db 0

%define CHUNK 8
%define RECORD_SIZE 528
%define LOG2_E 0x3FB8AA3B
%define QUERY 4
%define SCORE 8
%define KEYS 16
%define VALUES 48
%define LAST_ADDR 1
%define ADDR 80

%macro REDUCE_SCORES 1
%assign _pos 0
%rep CHUNK
    R4_V_ADD_F32_DPP     (SCORE+_pos), (SCORE+_pos), (SCORE+_pos), %1
%assign _pos (_pos+1)
%endrep
%endmacro

    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_LOAD_B128       16, 0, 48
    R4_S_MOV_B32         2, S_TTMP9
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1
    R4_V_XOR_B32_E32     3, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_V_LSHRREV_B32_E32 4, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 20, 4
    R4_S_MOV_B32_LIT     24, RECORD_SIZE
    R4_S_WAIT_KMCNT      0

.query_head:
    R4_S_SUB_CO_U32      21, 13, R_IMM(1)
    R4_S_AND_B32         21, 21, 2
    R4_S_LSHL_B32        22, 21, 15
    R4_S_ADD_CO_U32      22, 22, 20
    R4_S_LSHL_B32        22, 22, R_IMM(9)
    R4_V_ADD_NC_U32_E32  8, 22, 2
    R4_GLOBAL_LOAD_B128  QUERY, 8, 6, 0

.chunk_and_head:
    R4_S_LSHL_B32        23, 2, 15
    R4_S_ADD_CO_U32      23, 23, 20
    R4_S_MUL_I32         23, 23, 24
    R4_S_ADD_CO_U32      18, 18, 23
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LSHL_B32        25, 13, R_IMM(9)
    R4_S_MUL_I32         26, 25, 12
    R4_S_SUB_CO_U32      27, 2, 21
    R4_S_MUL_I32         27, 27, R_IMM(CHUNK)
    R4_S_ADD_CO_U32      27, 27, 21
    R4_S_LSHL_B32        27, 27, R_IMM(9)
    R4_S_SUB_CO_U32      28, 26, 25
    R4_S_LSHL_B32        21, 21, R_IMM(9)
    R4_S_ADD_CO_U32      28, 28, 21
    R4_V_ADD_NC_U32_E32  LAST_ADDR, 28, 2
    R4_V_ADD_NC_U32_E32  ADDR, 27, 2

.clamp_loads_to_last_position:
%assign _pos 0
%rep CHUNK
%if _pos = 0
    R4_V_MOV_B32_E32     8, R_VSRC(ADDR)
%else
    R4_V_ADD_NC_U32_E32  (ADDR+_pos), 25, (ADDR+_pos-1)
    R4_V_CMP_GT_U32_E32  26, (ADDR+_pos)
    R4_V_CNDMASK_B32_E32 8, R_VSRC(LAST_ADDR), (ADDR+_pos)
%endif
    R4_GLOBAL_LOAD_B128  (KEYS+4*_pos), 8, 8, 0
    R4_GLOBAL_LOAD_B128  (VALUES+4*_pos), 8, 10, 0
%assign _pos (_pos+1)
%endrep

.scores:
%assign _pos 0
%rep CHUNK
    R4_S_WAIT_LOADCNT    (2*(CHUNK-_pos-1)+1)
    R4_V_MUL_F32_E32     (SCORE+_pos), R_VSRC(QUERY), (KEYS+4*_pos)
%assign _dim 1
%rep 3
    R4_V_FMAC_F32_E32    (SCORE+_pos), R_VSRC(QUERY+_dim), (KEYS+4*_pos+_dim)
%assign _dim (_dim+1)
%endrep
%assign _pos (_pos+1)
%endrep
    REDUCE_SCORES        0x00B1
    REDUCE_SCORES        0x004E
    REDUCE_SCORES        0x0164
    REDUCE_SCORES        0x0168
%assign _pos 0
%rep CHUNK
    R4_DS_BPERMUTE_B32   (16+_pos), 3, (SCORE+_pos)
%assign _pos (_pos+1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _pos 0
%rep CHUNK
    R4_V_ADD_F32_E32     (SCORE+_pos), R_VSRC(SCORE+_pos), (16+_pos)
    R4_V_MUL_F32_E32     (SCORE+_pos), 16, (SCORE+_pos)
%assign _pos (_pos+1)
%endrep

.chunk_max:
    R4_V_MOV_B32_E32     16, R_VSRC(SCORE)
%assign _pos 1
%rep CHUNK-1
    R4_V_MAX_NUM_F32_E32 16, R_VSRC(16), (SCORE+_pos)
%assign _pos (_pos+1)
%endrep

.masked_softmax:
    R4_V_MOV_B32_E32     17, R_IMM(0)
%assign _pos 0
%rep CHUNK
    R4_V_SUB_F32_E32     (SCORE+_pos), R_VSRC(SCORE+_pos), 16
    R4_V_MUL_F32_LIT     (SCORE+_pos), LOG2_E, (SCORE+_pos)
    R4_V_EXP_F32_E32     (SCORE+_pos), R_VSRC(SCORE+_pos)
%if _pos > 0
    R4_V_CMP_GT_U32_E32  26, (ADDR+_pos)
    R4_V_CNDMASK_B32_E32 (SCORE+_pos), R_IMM(0), (SCORE+_pos)
%endif
    R4_V_ADD_F32_E32     17, R_VSRC(SCORE+_pos), 17
%assign _pos (_pos+1)
%endrep

.numerator:
    R4_S_WAIT_LOADCNT    0
%assign _dim 0
%rep 4
    R4_V_MUL_F32_E32     (18+_dim), R_VSRC(SCORE), (VALUES+_dim)
%assign _pos 1
%rep CHUNK-1
    R4_V_FMAC_F32_E32    (18+_dim), R_VSRC(SCORE+_pos), (VALUES+4*_pos+_dim)
%assign _pos (_pos+1)
%endrep
    R4_GLOBAL_STORE_B32  2, (18+_dim), 18, (4*_dim)
%assign _dim (_dim+1)
%endrep
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_GLOBAL_STORE_B32  2, 16, 18, 512
    R4_GLOBAL_STORE_B32  2, 17, 18, 516
    R4_S_ENDPGM
