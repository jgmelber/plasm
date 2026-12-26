; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_df_causal_gqa.asm - RDNA4 (gfx1201) Split-KV (S=8) Wave32
; Zero-Barrier Causal Sliding-Window GQA (16 Q heads, 2 KV heads, D=128, W=2048)
;
; Two modes in one binary (selected by ring_end):
;   Pass 1 (ring_end != 0xFFFFFFFF): Split-KV S=8, grid_x = (B * 16 * 8) * 32
;     - 1,024 Wave32s (16 waves/CU on R9700!), 0 LDS, 0 WG barriers!
;     - split = tgid & 7, qh = tgid >> 3 (tok = qh >> 4, h = qh & 15)
;     - Strided k_idx = split, split+8, ... < total_keys (<= 256 iters/wave!)
;     - Writes unnormalized acc[128] -> out_f32 (PACC[tgid]) and [m, l] -> out_q8 (PML[tgid])
;   Pass 2 (ring_end == 0xFFFFFFFF): Combine 8 splits, grid_x = (B * 16) * 32
;     - Reads PACC from K_ring (s[14:15]) and PML from V_ring (s[16:17])
;     - Exact log-sum-exp merge over s=0..7 (skips l_s==0), divides by l_tot
;     - Writes optional out_f32 and/or 4x inline WAVE32_QUANT_Q8_1 to out_q8!
;
; Kernarg (64B):
;   +0x00: u64 out_f32    (Pass1: PACC; Pass2: optional f32 out)
;   +0x08: u64 out_q8     (Pass1: PML;  Pass2: Q8_1[B, 2048])
;   +0x10: u64 Q          (float[B, 16, 128])
;   +0x18: u64 K_blk      (float[B, 2, 128])
;   +0x20: u64 V_blk      (float[B, 2, 128])
;   +0x28: u64 K_ring     (Pass1: K_ring; Pass2: PACC)
;   +0x30: u64 V_ring     (Pass1: V_ring; Pass2: PML)
;   +0x38: u32 ring_begin
;   +0x3C: u32 ring_end   (0xFFFFFFFF => Pass 2 Combine!)
; Launch: block_x = 32, lds_bytes = 0, 32 VGPRs
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; Pass1: qh*8+split; Pass2: qh
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_f32/PACC, s[6:7]=out_q8/PML, s[8:9]=Q, s[10:11]=K_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=V_blk, s[14:15]=K_ring/PACC, s[16:17]=V_ring/PML, s18=ring_begin, s19=ring_end
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_S_CMP_EQ_U32      19, R_NEG(1)
    R4_S_CBRANCH_SCC1    .pass2_combine

    ; === PASS 1: Split-KV S=8 ===
    R4_S_AND_B32         34, 2, R_IMM(7)            ; s34 = split (0..7)
    R4_S_LSHR_B32        35, 2, R_IMM(3)            ; s35 = qh = tok * 16 + h
    R4_S_LSHR_B32        20, 35, R_IMM(4)           ; s20 = tok
    R4_S_AND_B32         21, 35, R_IMM(15)          ; s21 = h
    R4_S_LSHR_B32        22, 21, R_IMM(3)           ; s22 = kvh (0 or 1)

    ; Load Q[tok, h, lane + {0,32,64,96}] -> v[2..5]
    R4_S_LSHL_B32        23, 35, R_IMM(9)
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0
    R4_GLOBAL_LOAD_B32   3, 1, 8, 128
    R4_GLOBAL_LOAD_B32   4, 1, 8, 256
    R4_GLOBAL_LOAD_B32   5, 1, 8, 384

    ; Cross-half bpermute byte address: v24 = (lane ^ 16) * 4
    R4_V_XOR_B32_E32     24, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 24

    ; Sliding window: first = max(ring_begin, ring_end + tok - 2047), clamped [0, ring_end]
    R4_S_ADD_CO_U32      24, 19, 20
    R4_S_MOV_B32_LIT     25, 2047
    R4_S_CMP_LT_U32      25, 24
    R4_S_CBRANCH_SCC1    .win_sub
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_BRANCH          .win_max
.win_sub:
    R4_S_SUB_CO_U32      24, 24, 25
.win_max:
    R4_S_CMP_LT_U32      24, 18
    R4_S_CBRANCH_SCC0    .win_min
    R4_S_MOV_B32         24, 18
.win_min:
    R4_S_CMP_LT_U32      19, 24
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32         24, 19
.win_done:
    R4_S_SUB_CO_U32      25, 19, 24                 ; s25 = n_ctx
    R4_S_ADD_CO_U32      26, 25, 20
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)           ; s26 = total_keys

    ; Pre-advance K_ring, V_ring, K_blk, V_blk by kvh * 512
    R4_S_LSHL_B32        27, 22, R_IMM(9)
    R4_S_ADD_CO_U32      10, 10, 27
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 27
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    ; Online softmax state
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_MOV_B32_LIT     10, 0xFF800000             ; -inf
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; l = 0.0f

    R4_S_MOV_B32         27, 34                     ; k_idx = split (0..7)
    R4_S_MOV_B32_LIT     28, 2047
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_LT_U32      27, 26
    R4_S_CBRANCH_SCC0    .p1_store

.kv_loop:
    R4_S_CMP_LT_U32      27, 25
    R4_S_CBRANCH_SCC0    .use_blk

    R4_S_ADD_CO_U32      29, 24, 27
    R4_S_AND_B32         29, 29, 28
    R4_S_LSHL_B32        29, 29, R_IMM(10)
    R4_S_ADD_CO_U32      30, 14, 29
    R4_S_ADD_CO_CI_U32   31, 15, R_IMM(0)
    R4_S_ADD_CO_U32      32, 16, 29
    R4_S_ADD_CO_CI_U32   33, 17, R_IMM(0)
    R4_S_BRANCH          .load_kv

.use_blk:
    R4_S_SUB_CO_U32      29, 27, 25
    R4_S_LSHL_B32        29, 29, R_IMM(10)
    R4_S_ADD_CO_U32      30, 10, 29
    R4_S_ADD_CO_CI_U32   31, 11, R_IMM(0)
    R4_S_ADD_CO_U32      32, 12, 29
    R4_S_ADD_CO_CI_U32   33, 13, R_IMM(0)

.load_kv:
    R4_GLOBAL_LOAD_B32   12, 1, 30, 0
    R4_GLOBAL_LOAD_B32   13, 1, 30, 128
    R4_GLOBAL_LOAD_B32   14, 1, 30, 256
    R4_GLOBAL_LOAD_B32   15, 1, 30, 384
    R4_GLOBAL_LOAD_B32   16, 1, 32, 0
    R4_GLOBAL_LOAD_B32   17, 1, 32, 128
    R4_GLOBAL_LOAD_B32   18, 1, 32, 256
    R4_GLOBAL_LOAD_B32   19, 1, 32, 384
    R4_S_WAIT_LOADCNT    4

    R4_V_MUL_F32_E32     20, R_VSRC(2), 12
    R4_V_FMAC_F32_E32    20, R_VSRC(3), 13
    R4_V_FMAC_F32_E32    20, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    20, R_VSRC(5), 15
    R4_V_ADD_F32_DPP     20, 20, 20, 0x00B1
    R4_V_ADD_F32_DPP     20, 20, 20, 0x004E
    R4_V_ADD_F32_DPP     20, 20, 20, 0x0164
    R4_V_ADD_F32_DPP     20, 20, 20, 0x0168
    R4_DS_BPERMUTE_B32   22, 24, 20
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     20, R_VSRC(20), 22

    R4_V_MUL_F32_LIT     20, 0x3DB504F3, 20

    R4_V_MAX_NUM_F32_E32 21, R_VSRC(10), 20
    R4_V_SUB_F32_E32     22, R_VSRC(10), 21
    R4_V_MUL_F32_LIT     22, 0x3FB8AA3B, 22
    R4_V_EXP_F32_E32     22, R_VSRC(22)
    R4_V_SUB_F32_E32     23, R_VSRC(20), 21
    R4_V_MUL_F32_LIT     23, 0x3FB8AA3B, 23
    R4_V_EXP_F32_E32     23, R_VSRC(23)
    R4_V_MOV_B32_E32     10, R_VSRC(21)
    R4_V_FMA_F32         11, R_VSRC(11), R_VSRC(22), R_VSRC(23)

    R4_V_MUL_F32_E32     6, R_VSRC(6), 22
    R4_V_MUL_F32_E32     7, R_VSRC(7), 22
    R4_V_MUL_F32_E32     8, R_VSRC(8), 22
    R4_V_MUL_F32_E32     9, R_VSRC(9), 22

    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    6, R_VSRC(23), 16
    R4_V_FMAC_F32_E32    7, R_VSRC(23), 17
    R4_V_FMAC_F32_E32    8, R_VSRC(23), 18
    R4_V_FMAC_F32_E32    9, R_VSRC(23), 19

    R4_S_ADD_CO_U32      27, 27, R_IMM(8)           ; stride = 8 splits
    R4_S_CMP_LT_U32      27, 26
    R4_S_CBRANCH_SCC1    .kv_loop

.p1_store:
    ; Store PACC[tgid] (512 B) to out_f32 (s[4:5])
    R4_S_LSHL_B32        29, 2, R_IMM(9)
    R4_S_ADD_CO_U32      30, 4, 29
    R4_S_ADD_CO_CI_U32   31, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 6, 30, 0
    R4_GLOBAL_STORE_B32  1, 7, 30, 128
    R4_GLOBAL_STORE_B32  1, 8, 30, 256
    R4_GLOBAL_STORE_B32  1, 9, 30, 384

    ; Lane 0 stores PML[tgid] = {m, l} (8 B) to out_q8 (s[6:7])
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_LSHL_B32        28, 2, R_IMM(3)            ; tgid * 8
    R4_S_ADD_CO_U32      30, 6, 28
    R4_S_ADD_CO_CI_U32   31, 7, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 10, 30, 0               ; m
    R4_GLOBAL_STORE_B32  1, 11, 30, 4               ; l
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_ENDPGM

    ; === PASS 2: Combine S=8 splits -> Q8_1 (and optional f32) ===
.pass2_combine:
    ; s2 = qh (0..B*16-1), s[14:15] = PACC, s[16:17] = PML
    R4_S_LSHL_B32        29, 2, R_IMM(12)           ; qh * 8 * 512
    R4_S_ADD_CO_U32      14, 14, 29
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LSHL_B32        29, 2, R_IMM(6)            ; qh * 8 * 8
    R4_S_ADD_CO_U32      16, 16, 29
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_MOV_B32_LIT     10, 0xFF800000             ; m = -inf
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; l = 0.0f

    R4_S_MOV_B32         27, R_IMM(0)               ; s = 0..7
    R4_S_MOV_B32_LIT     34, 512                    ; PACC split stride (512 B)
.comb_lp:
    R4_S_LOAD_B64        28, 16, 0                  ; s28 = m_s, s29 = l_s
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      29, R_IMM(0)               ; l_s == 0.0f? (empty split)
    R4_S_CBRANCH_SCC1    .comb_next

    R4_GLOBAL_LOAD_B32   12, 1, 14, 0
    R4_GLOBAL_LOAD_B32   13, 1, 14, 128
    R4_GLOBAL_LOAD_B32   14, 1, 14, 256
    R4_GLOBAL_LOAD_B32   15, 1, 14, 384
    R4_V_MOV_B32_E32     20, 28                     ; v20 = m_s
    R4_V_MOV_B32_E32     23, 29                     ; v23 = l_s
    R4_V_MAX_NUM_F32_E32 21, R_VSRC(10), 20         ; v21 = m_new
    R4_V_SUB_F32_E32     22, R_VSRC(10), 21
    R4_V_MUL_F32_LIT     22, 0x3FB8AA3B, 22
    R4_V_EXP_F32_E32     22, R_VSRC(22)             ; v22 = alpha
    R4_V_SUB_F32_E32     20, R_VSRC(20), 21
    R4_V_MUL_F32_LIT     20, 0x3FB8AA3B, 20
    R4_V_EXP_F32_E32     20, R_VSRC(20)             ; v20 = beta
    R4_V_MOV_B32_E32     10, R_VSRC(21)             ; m = m_new
    R4_V_MUL_F32_E32     11, R_VSRC(11), 22
    R4_V_FMAC_F32_E32    11, R_VSRC(23), 20         ; l = l*alpha + l_s*beta
    R4_V_MUL_F32_E32     6, R_VSRC(6), 22
    R4_V_MUL_F32_E32     7, R_VSRC(7), 22
    R4_V_MUL_F32_E32     8, R_VSRC(8), 22
    R4_V_MUL_F32_E32     9, R_VSRC(9), 22
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    6, R_VSRC(20), 12
    R4_V_FMAC_F32_E32    7, R_VSRC(20), 13
    R4_V_FMAC_F32_E32    8, R_VSRC(20), 14
    R4_V_FMAC_F32_E32    9, R_VSRC(20), 15

.comb_next:
    R4_S_ADD_CO_U32      14, 14, 34
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, R_IMM(8)
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, R_IMM(8)
    R4_S_CBRANCH_SCC1    .comb_lp

    ; Finalize: acc[0..3] /= l
    R4_V_RCP_F32_E32     11, R_VSRC(11)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 11
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11
    R4_V_MUL_F32_E32     8, R_VSRC(8), 11
    R4_V_MUL_F32_E32     9, R_VSRC(9), 11

    ; Optional f32 store
    R4_S_OR_B32          29, 4, 5
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    R4_S_LSHL_B32        29, 2, R_IMM(9)
    R4_S_ADD_CO_U32      30, 4, 29
    R4_S_ADD_CO_CI_U32   31, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 6, 30, 0
    R4_GLOBAL_STORE_B32  1, 7, 30, 128
    R4_GLOBAL_STORE_B32  1, 8, 30, 256
    R4_GLOBAL_STORE_B32  1, 9, 30, 384
.skip_f32:

    ; Optional fused Q8_1 store: 4 contiguous 32-element Q8_1 blocks (160 B per head)
    R4_S_OR_B32          29, 6, 7
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_MOV_B32_LIT     29, 160
    R4_S_MUL_I32         29, 2, 29
    R4_S_ADD_CO_U32      30, 6, 29
    R4_S_ADD_CO_CI_U32   31, 7, R_IMM(0)
    WAVE32_QUANT_Q8_1    6, 0, 30, 12, 32
    R4_S_ADD_CO_U32      30, 30, R_IMM(40)
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    WAVE32_QUANT_Q8_1    7, 0, 30, 12, 32
    R4_S_ADD_CO_U32      30, 30, R_IMM(40)
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    WAVE32_QUANT_Q8_1    8, 0, 30, 12, 32
    R4_S_ADD_CO_U32      30, 30, R_IMM(40)
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    WAVE32_QUANT_Q8_1    9, 0, 30, 12, 32

.done:
    R4_S_ENDPGM
