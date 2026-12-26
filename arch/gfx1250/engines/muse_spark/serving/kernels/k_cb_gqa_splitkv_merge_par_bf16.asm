; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; P7M: parallel split-KV LSE merge + RMSNorm + sigmoid gate -> BF16. Standalone copy of
; serving/p7r/k_p7m.asm (p7r_isa.inc inlined). Same ABI and bits as k_cb_gqa_splitkv_merge_bf16 (t0a: EXACT 9/9);
; faster when n_splits is large (c4 64K s48: 22.3 -> 3.9 us), slower at n_splits <= 6 -> used only for P7S.
; ============================================================================
; serving/p7r/k_p7m.asm — P7M: latency-hidden split-KV merge
;   Bit-exact drop-in for kernels/k_cb_gqa_splitkv_merge_bf16.asm (same ABI/launch, any n_splits).
;   HEAD walks the splits serially with a dependent s_load (+ global load) per split, twice.
;   P7M loads all (m, l) lane-parallel (lane = split, 32 per group) and all O_part rows of a group
;   up front, then runs HEAD's exact per-split arithmetic in split order:
;     m_max = max over splits (order-free); w = exp2(m_s - m_max) (same v_sub/v_exp, per lane);
;     l_tot = fma(l_s, w, l_tot); O += w * O_s (same fmac); splits with l_s == 0 (bits) skipped.
; ============================================================================
; ============================================================================
; serving/kernels/k_cb_gqa_splitkv_merge_bf16.asm
;   FlashDecoding Log-Sum-Exp Merge + Per-Head RMSNorm + Sigmoid Gate + RNE BF16
;   Pairs with k_cb_gqa_mixed_splitkv_bf16.asm (1 Wave32 = 1 (tok, qh), 64 dims!)
;   Zero LDS, zero barriers, 24 VGPRs!
;
; Kernarg (48B):
;   +0x00: u64 out_bf16      (bf16[M, q_heads_pg, 64])
;   +0x08: u64 O_part        (f32[n_splits, M, q_heads_pg, 64])
;   +0x10: u64 ml_part       (f32[n_splits, M, q_heads_pg, 2])
;   +0x18: u64 attn_gate     (f32[M, q_heads_pg, 64])
;   +0x20: u32 total_heads   (M * q_heads_pg)
;   +0x24: u32 n_splits      (1..8)
;   +0x28: u64 _pad
;
; Launch: block_x = 32, grid_x = (M * q_heads_pg) * 32, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
; ---- begin inlined p7r_isa.inc ----
; p7r_isa.inc — gfx1250 encodings used by the P7R CB attention prototypes (Agent P).
; All derived from llvm-mc -mcpu=gfx1250 -show-encoding (llvm-mc -mcpu=gfx1250 -show-encoding).
; Operands: plain register numbers (VGPR n -> 256+n in 9-bit src fields; SGPR n -> n).

; v_wmma_f32_16x16x32_bf16 vD, vA, vB, 0   (C = inline constant 0)
;   ref: v[0:7],v[8:15],v[16:23],0 -> 00 00 62 cc 08 21 02 1a
%macro P7_WMMA_BF16_C0 3 ; vdst, vA, vB
    dd (0xCC620000 | ((%1) & 0xFF))
    dd (0x18000000 | (128 << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_max3_num_f32 vD, vS0, vS1, vS2   ref: v0,v1,v2,v3 -> 00 00 2a d6 01 05 0e 04
%macro P7_V_MAX3_NUM_F32 4
    dd (0xD62A0000 | ((%1) & 0xFF))
    dd ((((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_pk_mul_f32 v[D:D+1], v[S0:S0+1], s[S1:S1+1]   ref (vgpr src1): 00 40 28 cc 02 09 02 1a
%macro P7_V_PK_MUL_F32_VS 3 ; vdst, vsrc0, ssrc1 (even SGPR)
    dd (0xCC284000 | ((%1) & 0xFF))
    dd (0x18000000 | (128 << 18) | (((%3) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_pk_fma_f32 v[D:D+1], v[S0..], v[S1..], v[S2..]   ref: 00 40 1f cc 02 09 1a 1c
%macro P7_V_PK_FMA_F32 4
    dd (0xCC1F4000 | ((%1) & 0xFF))
    dd (0x18000000 | (((256 + (%4)) & 0x1FF) << 18) | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_permlane16_swap_b32 vD, vS   (VOP1, swaps row1 of vD with row0 of vS)   ref: v0,v1 -> 01 93 00 7e
%macro P7_V_PERMLANE16_SWAP 2
    dd (0x7E000000 | (((%1) & 0xFF) << 17) | (0x49 << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_mov_b32_e32 vD, vS   (VOP1 op 0x01)
%macro P7_V_MOV 2
    dd (0x7E000000 | (((%1) & 0xFF) << 17) | (0x01 << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_readlane_b32 sD, vS, lane_imm
%macro P7_READLANE_IMM 3
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_max_num_f32_dpp vD, vS0 (dpp), vS1, ctrl   (VOP2 op 0x16)
%macro P7_V_MAX_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; ---- end inlined p7r_isa.inc ----

GFX1250_KERNEL_DESC 256, 48, 0, 96, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = h (0 .. total_heads-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=O_part, s[8:9]=ml_part, s[10:11]=gate
    R4_S_LOAD_B64        12, 0, 32                  ; s12=total_heads, s13=n_splits
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Strides per split:
    ;   s14 = o_split_stride  = total_heads * 256 (bytes)
    ;   s15 = ml_split_stride = total_heads * 8   (bytes)
    R4_S_LSHL_B32        14, 12, R_IMM(8)
    R4_S_LSHL_B32        15, 12, R_IMM(3)

    ; Advance base pointers to head h:
    R4_S_LSHL_B32        16, 2, R_IMM(7)            ; h * 128 (BF16)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        16, 2, R_IMM(8)            ; h * 256 (F32)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 16
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHL_B32        16, 2, R_IMM(3)            ; h * 8 (ml pair)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Preload attn_gate[h, 2*lane..2*lane+1] -> v[8:9] early!
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 (F32 B64 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = lane * 4 (BF16 B32 off)
    R4_GLOBAL_LOAD_B64   8, 1, 10, 0

    ; ---- Pass 1: m_max over all splits (lane-parallel loads, butterfly max) ----
    R4_V_MOV_B32_LIT     3, 0xFF800000              ; v3 = -inf
    R4_S_MOV_B32         20, R_IMM(0)               ; s20 = group base split
.p1_grp:
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC0    .p1_red
    R4_V_ADD_NC_U32_E32  16, 20, 0                  ; v16 = split = base + lane
    R4_V_MUL_LO_U32      17, R_VSRC(16), 15         ; * ml_split_stride
    R4_V_CMP_GT_U32_E32  13, 16                     ; vcc = n_splits > split
    R4_S_MOV_B32         21, S_EXEC_LO
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_GLOBAL_LOAD_B64   18, 17, 8, 0               ; v18 = m_s, v19 = l_s
    R4_S_WAIT_LOADCNT    0
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 18
    R4_S_MOV_B32         S_EXEC_LO, 21
    R4_S_ADD_CO_U32      20, 20, R_IMM(32)
    R4_S_BRANCH          .p1_grp
.p1_red:
    P7_V_MOV             18, 3
    P7_V_PERMLANE16_SWAP 3, 18                      ; v18 = v3[lane ^ 16]
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 18
    P7_V_MAX_DPP         3, 3, 3, 0x168             ; row_xmask:8
    P7_V_MAX_DPP         3, 3, 3, 0x164             ; row_xmask:4
    P7_V_MAX_DPP         3, 3, 3, 0x162             ; row_xmask:2
    P7_V_MAX_DPP         3, 3, 3, 0x161             ; row_xmask:1
    R4_V_READFIRSTLANE_B32 22, 3
    R4_V_MOV_B32_E32     3, 22                      ; v3 = m_max (uniform)

    ; ---- Pass 2: groups of 32 splits; issue every load of the group, then HEAD's serial math ----
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         16, 6                      ; s[16:17] = cur_o_ptr
    R4_S_MOV_B32         17, 7
    R4_S_MOV_B32         20, R_IMM(0)
.p2_grp:
    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC0    .p2_done
    R4_S_SUB_CO_U32      23, 13, 20                 ; s23 = splits left in this group (cap 32 below)
    R4_S_CMP_LT_U32      23, R_IMM(32)
    R4_S_CBRANCH_SCC1    .p2_cnt_ok
    R4_S_MOV_B32         23, R_IMM(32)
.p2_cnt_ok:
    ; lane-parallel (m_s, l_s) and w_s = exp2(m_s - m_max) for split = base + lane
    R4_V_ADD_NC_U32_E32  16, 20, 0
    R4_V_MUL_LO_U32      17, R_VSRC(16), 15
    R4_V_CMP_GT_U32_E32  13, 16
    R4_S_MOV_B32         21, S_EXEC_LO
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_GLOBAL_LOAD_B64   18, 17, 8, 0               ; v18 = m_s, v19 = l_s
    R4_S_MOV_B32         S_EXEC_LO, 21
    ; O rows of the group: v[24 + 2j : 25 + 2j] = O_part[base + j, h, 2*lane..]
    %assign _j 0
    %rep 32
    R4_S_CMP_LT_U32      R_IMM(_j), 23
    R4_S_CBRANCH_SCC0    .p2_issued
    R4_GLOBAL_LOAD_B64   (24 + 2*_j), 1, 16, 0
    R4_S_ADD_CO_U32      16, 16, 14
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    %assign _j _j + 1
    %endrep
.p2_issued:
    R4_S_WAIT_LOADCNT    0
    R4_V_SUB_F32_E32     20, R_VSRC(18), 3          ; HEAD: v_sub(m_s - m_max)
    R4_V_EXP_F32_E32     20, R_VSRC(20)             ; w_s
    %assign _j 0
    %rep 32
    R4_S_CMP_LT_U32      R_IMM(_j), 23
    R4_S_CBRANCH_SCC0    .p2_grp_end
    P7_READLANE_IMM 24, 19, _j             ; s24 = l_s
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_skip_%[_j]
    P7_READLANE_IMM 25, 20, _j             ; s25 = w_s
    R4_V_MOV_B32_E32     21, 25
    R4_V_FMAC_F32_E32    7, 24, 21                  ; l_tot += l_s * w   (HEAD: v_fmac v7, s_l, v_w)
    R4_V_FMAC_F32_E32    4, R_VSRC(21), (24 + 2*_j) ; O.x += w * O_s.x
    R4_V_FMAC_F32_E32    5, R_VSRC(21), (25 + 2*_j) ; O.y += w * O_s.y
.p2_skip_%[_j]:
    %assign _j _j + 1
    %endrep
.p2_grp_end:
    R4_S_ADD_CO_U32      20, 20, R_IMM(32)
    R4_S_BRANCH          .p2_grp
.p2_done:

    ; Normalize O by 1 / l_tot
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7

    ; Per-head RMSNorm (dim=64, eps=1e-5) — exact match to k_gqa_mixed_batch_wmma_bf16
    R4_V_MUL_F32_E32     12, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 24, 12
    R4_V_MOV_B32_E32     12, 24
    R4_V_MUL_F32_LIT     12, 0x3C800000, 12         ; / 64.0f
    R4_V_ADD_F32_LIT     12, 0x3727C5AC, 12         ; + 1e-5f
    R4_V_RSQ_F32_E32     12, R_VSRC(12)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 12
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12

    ; Sigmoid(attn_gate) multiplication (v[8:9] already preloaded!)
    R4_S_MOV_B32_LIT     25, 0xBFB8AA3B             ; -log2(e)
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     8, 25, 8
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8

    R4_V_MUL_F32_E32     9, 25, 9
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_ADD_F32_E32     9, R_F1, 9
    R4_V_RCP_F32_E32     9, R_VSRC(9)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9

    ; RNE BF16 pack -> out_bf16
    R4_S_MOV_B32_LIT     26, 0x00007FFF
    R4_S_MOV_B32_LIT     28, 0x07060302
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 4
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  4, 26, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(14), 4

    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 5
    R4_V_AND_B32_E32     15, R_IMM(1), 15
    R4_V_ADD_NC_U32_E32  5, 26, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(15), 5

    R4_V_PERM_B32        4, R_VSRC(5), R_VSRC(4), 28
    R4_GLOBAL_STORE_B32  2, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
