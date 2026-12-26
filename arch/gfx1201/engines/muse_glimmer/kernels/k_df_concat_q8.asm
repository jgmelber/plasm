; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; muse_glimmer/kernels/k_df_concat_q8.asm
; Concatenates 5 tapped target layers [5, 256, 6656] F32 -> Q8_1 [B, 33280]
; for DFlash-2 fc.weight [6656, 33280] Q4_K injection!
;
; Kernarg (32B):
;   +0x00: u64 out_q8   (Q8_1[B, 1040], stride 41600 B)
;   +0x08: u64 taps     (float[5, 512, 6656], tap_stride = 13631488 B, tok_stride = 26624 B)
;   +0x10: u32 B        (1..512)
;   +0x14: u32 use_idx  (0 = sequential src_tok = tok; nonzero = gather src_tok = row_idx[tok])
;   +0x18: u64 row_idx  (u32[B], read when use_idx != 0)
; Launch: block_x = 32, grid_x = B * 2048 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LSHR_B32        10, 2, R_IMM(11)           ; s10 = tok = tgid >> 11
    R4_S_MOV_B32_LIT     11, 2047
    R4_S_AND_B32         11, 2, 11                  ; s11 = blk (0..1039)
    R4_S_MOV_B32_LIT     12, 1040
    R4_S_CMP_LT_U32      11, 12
    R4_S_CBRANCH_SCC1    .blk_ok
    R4_S_ENDPGM
.blk_ok:
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=taps
    R4_S_LOAD_B64        16, 0, 16                  ; s16=B, s17=use_idx
    R4_S_WAIT_KMCNT      0

    ; Optional gather: src_tok = (use_idx != 0) ? row_idx[tok] : tok -> s20
    R4_S_MOV_B32         20, 10
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .src_tok_ok
    R4_S_LOAD_B64        18, 0, 24                  ; s[18:19] = row_idx
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        15, 10, R_IMM(2)
    R4_S_ADD_CO_U32      18, 18, 15
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LOAD_B32        20, 18, 0                  ; s20 = row_idx[tok]
    R4_S_WAIT_KMCNT      0
.src_tok_ok:

    ; out_q8 += tok * 41600
    R4_S_MOV_B32_LIT     12, 41600
    R4_S_MUL_I32         12, 10, 12
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Compute tap_idx (s12 = 0..4) and sub_blk (s13 = blk - tap_idx * 208)
    R4_S_MOV_B32         12, R_IMM(0)
    R4_S_MOV_B32         13, 11
    R4_S_MOV_B32_LIT     14, 208
.div_lp:
    R4_S_CMP_LT_U32      13, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      13, 13, 14
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; taps += tap_idx * 13631488 + src_tok * 26624 + sub_blk * 128
    R4_S_MOV_B32_LIT     14, 13631488
    R4_S_MUL_I32         14, 12, 14
    R4_S_MOV_B32_LIT     15, 26624
    R4_S_MUL_I32         15, 20, 15
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_LSHL_B32        15, 13, R_IMM(7)
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; lane * 4
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0
    R4_S_WAIT_LOADCNT    0

    ; gid = blk * 32 + lane -> v3
    R4_S_LSHL_B32        14, 11, R_IMM(5)
    R4_V_ADD_NC_U32_E32  3, 14, 0
    WAVE32_QUANT_Q8_1    2, 3, 4, 6, 16
    R4_S_ENDPGM
