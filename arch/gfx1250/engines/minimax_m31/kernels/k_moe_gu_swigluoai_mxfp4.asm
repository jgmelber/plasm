; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_moe_gu_swigluoai_mxfp4.asm
; gfx1250 GPU-Indirect EP4/EP8 Routed Experts Gate + Up + SwiGLU-OAI (OCP MXFP4)
;
; For each slot s in 0..3 and row m in 0..3071 (tgid = s * 4096 + m):
;   - If m >= 3072: exit immediately.
;   - Reads e = local_ids[s]. If e >= MM_EXPERTS_PER_GPU (unsigned, rejects -1): exit immediately!
;   - Computes g = dot(dequant_mxfp4(W_gate[e, m]), x)
;              u = dot(dequant_mxfp4(W_up[e, m]),   x)
;   - Stores h_out[s, m] = swigluoai(g, u) (alpha=1.702, limit=7.0).
;
; Use one wave per row. Each tile reuses four inputs for both
; projections. Overlap eight tiles of loads and unpack E2M1 in registers.
; Kernarg (56B):
;   +0x00: u64 h_out     (act[4, 3072])
;   +0x08: u64 W_gate    (u8[experts, 3072, 3072])
;   +0x10: u64 S_gate    (u8[experts, 3072, 192])
;   +0x18: u64 W_up      (u8[experts, 3072, 3072])
;   +0x20: u64 S_up      (u8[experts, 3072, 192])
;   +0x28: u64 x         (act[6144])
;   +0x30: u64 local_ids (i32[4])
; Launch: block_x = 32, grid_x = 4 * 4096 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"
%include "minimax_parallel.inc"

%define MX_BITS 4
%define MX_TILES 8
%include "kernels/mx_dot.inc"
GFX1250_KERNEL_DESC 256, 56, 0, (16 + 8*MX_TILES), 0, 0x80
times (256 - 64) db 0

    MM_ROW_ID
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=h, s[6:7]=Wg, s[8:9]=Sg, s[10:11]=Wu
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=Su, s[14:15]=x
    R4_S_LOAD_B64        16, 0, 48                  ; s[16:17]=local_ids
    R4_S_WAIT_KMCNT      0
    MM_ADVANCE MM_MOE_BYTES, 4
    MM_ADVANCE MM_ROW_BYTES, 14
    MM_ADVANCE MM_ROUTE_BYTES, 16

    R4_S_LSHR_B32        18, 2, R_IMM(12)           ; s18 = slot
    R4_S_MOV_B32_LIT     19, 4095
    R4_S_AND_B32         19, 2, 19                  ; s19 = m
    R4_S_MOV_B32_LIT     20, 3072
    R4_S_CMP_LT_U32      19, 20
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_ENDPGM
.m_ok:

    R4_S_LSHL_B32        20, 18, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 20
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        20, 16, 0                  ; s20 = e (local ID or -1)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      20, R_IMM(MM_EXPERTS_PER_GPU)
    R4_S_CBRANCH_SCC1    .active
    R4_S_ENDPGM
.active:

    R4_S_MOV_B32_LIT     22, 3072
    R4_S_MUL_I32         21, 20, 22
    R4_S_ADD_CO_U32      21, 21, 19

    R4_S_MUL_I32         23, 21, 22
    R4_S_ADD_CO_U32      6,  6,  23
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 23
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32_LIT     22, 192
    R4_S_MUL_I32         23, 21, 22
    R4_S_ADD_CO_U32      8,  8,  23
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 23
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    MX_FP4_LUT
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     13, R_IMM(0)
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2+ACT_SHIFT), 0
    R4_V_LSHRREV_B32_E32 4, R_IMM(3), 0
    R4_S_MOV_B32         21, R_IMM(48/MX_TILES)
    R4_S_MOV_B32_LIT     22, 64*MX_TILES
    R4_S_MOV_B32_LIT     23, 128*ACT_BYTES*MX_TILES
.tile_loop:
    %assign tile 0
    %rep MX_TILES
        %assign base 16 + 8*tile
        ACT_LOAD4 base, 3, 14, 128*ACT_BYTES*tile
        R4_GLOBAL_LOAD_U8   base+4, 4, 8,    4*tile
        R4_GLOBAL_LOAD_U16  base+5, 2, 6,   64*tile
        R4_GLOBAL_LOAD_U8   base+6, 4, 12,   4*tile
        R4_GLOBAL_LOAD_U16  base+7, 2, 10,  64*tile
        %assign tile tile+1
    %endrep
    %assign tile 0
    %rep MX_TILES
        %assign base 16 + 8*tile
        R4_S_WAIT_LOADCNT (5*(MX_TILES-tile-1)+2)
        ACT_WIDEN4 base
        MX_ACCUM base, base+4, base+5, 1
        R4_S_WAIT_LOADCNT (5*(MX_TILES-tile-1))
        MX_ACCUM base, base+6, base+7, 13
        %assign tile tile+1
    %endrep
    R4_S_ADD_CO_U32      6,  6,  22
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  R_IMM(4*MX_TILES)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 22
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, R_IMM(4*MX_TILES)
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 23
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tile_loop

    R4_WAVE32_SUM_F32    1, 16
    R4_WAVE32_SUM_F32    13, 16
    R4_V_MOV_B32_E32     2, R_VSRC(13)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_MOV_B32_LIT     26, 0x40E00000
    R4_S_MOV_B32_LIT     27, 0xC0E00000
    R4_S_MOV_B32_LIT     28, 0xC01D265F

    R4_V_MIN_NUM_F32_E32 1, 26, 1
    R4_V_MIN_NUM_F32_E32 2, 26, 2
    R4_V_MAX_NUM_F32_E32 2, 27, 2
    R4_V_ADD_F32_E32     2, R_F1, 2
    R4_V_MUL_F32_E32     3, 28, 1
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     1, R_VSRC(1), 3
    R4_V_MUL_F32_E32     1, R_VSRC(1), 2

    R4_S_MOV_B32_LIT     26, 3072
    R4_S_MUL_I32         27, 18, 26
    R4_S_ADD_CO_U32      27, 27, 19
    R4_S_LSHL_B32        27, 27, R_IMM(ACT_SHIFT)
    R4_S_ADD_CO_U32      4, 4, 27
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    ACT_STORE 3, 1, 4, 0
.done:
    R4_S_ENDPGM
