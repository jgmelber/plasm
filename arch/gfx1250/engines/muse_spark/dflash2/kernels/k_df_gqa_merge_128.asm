; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_gqa_merge_128.asm
; GFX1250 Small-Grid (4 WGs at B=8 TP8, 8 WGs at B=16 TP8) Split-KV GQA Merge (d=128)
;
; Shrinks grid from total_heads WGs (64 WGs at B=8 TP8) -> ceil(total_heads/16) WGs
; (4 WGs at B=8 TP8, 8 WGs at B=16 TP8) using 16 Wave32s/WG (block_x = 512).
; ZERO LDS, ZERO S_BARRIER, 100% bit-exact.
;
; Kernarg (32B, unchanged):
; +0x00: u64 out (float[total_heads, 128] or bf16[total_heads, 128] if out_bf16 != 0)
; +0x08: u64 partials (1024B * total_heads * n_splits)
; +0x10: u32 total_heads (B * n_q_heads)
; +0x14: u32 out_bf16 (0=F32, 1=RNE BF16)
; +0x18: u32 n_splits (8)
; +0x1C: u32 _pad
; Launch: block_x = 512, grid_x = ((total_heads + 15) / 16) * 512, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=partials, s8=total_heads, s9=out_bf16, s10=n_splits, s11=_pad

    ; Extract wave_id (0..15) and lane_id (0..31)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 12, 1                    ; s12 = wave_id
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane_id
    R4_S_LSHL_B32        2, 2, R_IMM(4)             ; tgid * 16
    R4_S_ADD_CO_U32      2, 2, 12                   ; s2 = head_idx

    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 8
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Advance partials base to head_idx * n_splits * 1024
    R4_S_MUL_I32         12, 2, 10                  ; head_idx * n_splits
    R4_S_LSHL_B32        12, 12, R_IMM(10)          ; * 1024
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &partials[head_idx, 0]

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = lane_id * 16 (0..496)
    R4_V_MOV_B32_LIT     16, 512                    ; v16 = 512 (offset to {m, l})

    R4_S_MOV_B32_LIT     14, 0xFF800000             ; m_tot = -inf
    R4_S_MOV_B32         15, R_IMM(0)               ; l_tot = 0.0f
    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_S_MOV_B32         16, R_IMM(0)               ; s16 = s = 0
    R4_S_MOV_B32_LIT     17, 1024                   ; s17 = slot stride

.merge_lp:
    R4_GLOBAL_LOAD_B64   18, 16, 6, 0               ; v18 = m_s, v19 = l_s
    R4_GLOBAL_LOAD_B128  10, 1,  6, 0               ; v[10:13] = acc_s[0..3]
    R4_S_ADD_CO_U32      6,  6,  17
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    R4_V_READFIRSTLANE_B32 18, 19                   ; s18 = l_s
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .merge_next

    R4_V_READFIRSTLANE_B32 19, 18                   ; s19 = m_s
    R4_V_MAX_NUM_F32_E32 20, 14, 18                 ; v20 = m_new
    R4_V_SUB_F32_E32     21, 14, 20
    R4_V_EXP_F32_E32     21, R_VSRC(21)             ; v21 = alpha
    R4_V_SUB_F32_E32     22, 19, 20
    R4_V_EXP_F32_E32     22, R_VSRC(22)             ; v22 = beta

    R4_V_MUL_F32_E32     23, 15, 21
    R4_V_FMAC_F32_E32    23, 18, 22
    R4_V_READFIRSTLANE_B32 14, 20
    R4_V_READFIRSTLANE_B32 15, 23

    R4_V_MUL_F32_E32     6,  R_VSRC(6),  21
    R4_V_FMAC_F32_E32    6,  R_VSRC(22), 10
    R4_V_MUL_F32_E32     7,  R_VSRC(7),  21
    R4_V_FMAC_F32_E32    7,  R_VSRC(22), 11
    R4_V_MUL_F32_E32     8,  R_VSRC(8),  21
    R4_V_FMAC_F32_E32    8,  R_VSRC(22), 12
    R4_V_MUL_F32_E32     9,  R_VSRC(9),  21
    R4_V_FMAC_F32_E32    9,  R_VSRC(22), 13

.merge_next:
    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, 10
    R4_S_CBRANCH_SCC1    .merge_lp

    R4_V_MOV_B32_E32     20, 15
    R4_V_RCP_F32_E32     20, R_VSRC(20)
    R4_V_MUL_F32_E32     6,  R_VSRC(6), 20
    R4_V_MUL_F32_E32     7,  R_VSRC(7), 20
    R4_V_MUL_F32_E32     8,  R_VSRC(8), 20
    R4_V_MUL_F32_E32     9,  R_VSRC(9), 20

    R4_S_CMP_EQ_U32      9, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_bf16

    R4_S_LSHL_B32        12, 2, R_IMM(9)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 6, 4, 0
    R4_GLOBAL_STORE_B32  1, 7, 4, 4
    R4_GLOBAL_STORE_B32  1, 8, 4, 8
    R4_GLOBAL_STORE_B32  1, 9, 4, 12
    R4_S_ENDPGM

.store_bf16:
    R4_S_MOV_B32_LIT     20, 0x00007FFF
    R4_S_MOV_B32_LIT     21, 0xFFFF0000

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 6
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  6,  20, 6
    R4_V_ADD_NC_U32_E32  6,  R_VSRC(10), 6
    R4_V_LSHRREV_B32_E32 6,  R_IMM(16), 6

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 7
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  7,  20, 7
    R4_V_ADD_NC_U32_E32  7,  R_VSRC(11), 7
    R4_V_AND_B32_E32     7,  21, 7
    R4_V_OR_B32_E32      6,  R_VSRC(6), 7

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  8,  20, 8
    R4_V_ADD_NC_U32_E32  8,  R_VSRC(10), 8
    R4_V_LSHRREV_B32_E32 8,  R_IMM(16), 8

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  9,  20, 9
    R4_V_ADD_NC_U32_E32  9,  R_VSRC(11), 9
    R4_V_AND_B32_E32     9,  21, 9
    R4_V_OR_B32_E32      8,  R_VSRC(8), 9

    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 23, R_IMM(3), 0
    R4_GLOBAL_STORE_B32  23, 6, 4, 0
    R4_GLOBAL_STORE_B32  23, 8, 4, 4
    R4_S_ENDPGM
