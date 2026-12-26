; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_gqa_128.asm
; GFX1250 1-Wave32 B128-Coalesced 4-Key-Prefetched Zero-LDS Zero-Barrier GQA (d=128)
;
; RadixArk/Muse-Spark-Open-DFlash2 Drafter Attention:
; - Pure Wave32 on gfx1250-strict
; - 1 WG = 1 Wave32 (block_x = 32), 4 contiguous dims/lane (d = 4*tid + 0..3)
; - ZERO LDS (lds_bytes = 0), ZERO S_BARRIER instructions in entire kernel!
; - 4-key batched R4_GLOBAL_LOAD_B128 prefetching (8 B128 loads in flight!)
; with staggered S_WAIT_LOADCNT 6/4/2/0 -> hides 4x HBM4/L2 latency!
; - Register-only Wave32 DPP dot reduction + R4_V_READFIRSTLANE_B32 broadcast
; - Optional fused RNE BF16 packed output (register-only, ZERO LDS!)
;
; Kernarg (64B — 100% ABI-compatible):
; +0x00: u64 out (float[B, n_q_heads, 128] or bf16[B, n_q_heads, 128] if B_flags & 0x80000000)
; +0x08: u64 Q (float[B, n_q_heads, 128])
; +0x10: u64 K_blk (float[B, n_kv_heads, 128])
; +0x18: u64 V_blk (float[B, n_kv_heads, 128])
; +0x20: u64 K_ring (float[2048, n_kv_heads, 128])
; +0x28: u64 V_ring (float[2048, n_kv_heads, 128])
; +0x30: u32 ring_begin (first valid position in ring)
; +0x34: u32 ring_end (exclusive end position in ring)
; +0x38: u32 B_flags (bits[30:0] = B (8/16); bit 31 = 1 for RNE-packed BF16 output)
; +0x3C: u32 n_q_heads (8 in TP8, 16 in TP4; n_kv_heads = n_q_heads >> 3)
; Launch: block_x = 32, grid_x = (B * n_q_heads) * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Process 1 key (k in v[%1:%1+3], v in v[%2:%2+3]) with online softmax update
%macro GQA_STEP_KEY 2 ; k_vgpr, v_vgpr
    R4_V_MUL_F32_E32     18, R_VSRC(2), (%1)+0
    R4_V_FMAC_F32_E32    18, R_VSRC(3), (%1)+1
    R4_V_FMAC_F32_E32    18, R_VSRC(4), (%1)+2
    R4_V_FMAC_F32_E32    18, R_VSRC(5), (%1)+3
    R4_WAVE32_SUM_F32    18, 19
    R4_V_READFIRSTLANE_B32 40, 18                   ; s40 = score_log2

    R4_V_MOV_B32_E32     18, 40
    R4_V_MAX_NUM_F32_E32 19, 38, 18                 ; v19 = m_new
    R4_V_SUB_F32_E32     20, 38, 19                 ; v20 = m - m_new
    R4_V_EXP_F32_E32     20, R_VSRC(20)             ; v20 = alpha
    R4_V_SUB_F32_E32     21, 40, 19                 ; v21 = score - m_new
    R4_V_EXP_F32_E32     21, R_VSRC(21)             ; v21 = p
    R4_V_FMA_F32         22, 39, R_VSRC(20), R_VSRC(21) ; v22 = l_new
    R4_V_READFIRSTLANE_B32 38, 19
    R4_V_READFIRSTLANE_B32 39, 22

    R4_V_MUL_F32_E32     6,  R_VSRC(6),  20
    R4_V_FMAC_F32_E32    6,  R_VSRC(21), (%2)+0
    R4_V_MUL_F32_E32     7,  R_VSRC(7),  20
    R4_V_FMAC_F32_E32    7,  R_VSRC(21), (%2)+1
    R4_V_MUL_F32_E32     8,  R_VSRC(8),  20
    R4_V_FMAC_F32_E32    8,  R_VSRC(21), (%2)+2
    R4_V_MUL_F32_E32     9,  R_VSRC(9),  20
    R4_V_FMAC_F32_E32    9,  R_VSRC(21), (%2)+3
%endmacro

; Issue 1 ring K+V B128 load pair at (first + k_idx + %1) & 2047 into v[%2:%2+3], v[%3:%3+3]
%macro GQA_LOAD_RING_KV 3 ; delta, k_vgpr, v_vgpr
    R4_S_ADD_CO_U32      29, 24, 27
%if (%1) > 0
    R4_S_ADD_CO_U32      29, 29, R_IMM(%1)
%endif
    R4_S_AND_B32         29, 29, 28
    R4_S_MUL_I32         29, 29, 26
    R4_S_ADD_CO_U32      30, 12, 29
    R4_S_ADD_CO_CI_U32   31, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (%2), 1, 30, 0
    R4_S_ADD_CO_U32      32, 14, 29
    R4_S_ADD_CO_CI_U32   33, 15, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (%3), 1, 32, 0
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 56, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = tok * n_q_heads + h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=Q, s[8:9]=K_blk, s[10:11]=V_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=K_ring, s[14:15]=V_ring, s16=ring_begin, s17=ring_end, s18=B_flags, s19=n_q_heads
    R4_S_WAIT_KMCNT      0

    ; Extract out_bf16 (bit 31), split_kv (bit 30), and B = B_flags & 0x3FFFFFFF
    R4_S_LSHR_B32        36, 18, R_IMM(31)          ; s36 = out_bf16 (0 or 1)
    R4_S_LSHR_B32        42, 18, R_IMM(30)
    R4_S_AND_B32         42, 42, R_IMM(1)           ; s42 = split_kv (0 or 1, 8-way Split-KV)
    R4_S_MOV_B32_LIT     37, 0x3FFFFFFF
    R4_S_AND_B32         18, 18, 37                 ; s18 = B

    ; If split_kv == 1: raw tgid = head_idx * 8 + split_id
    R4_S_MOV_B32         44, 2                      ; s44 = raw tgid
    R4_S_MOV_B32         43, R_IMM(0)               ; s43 = split_id (0)
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tgid_ok
    R4_S_AND_B32         43, 2, R_IMM(7)            ; s43 = split_id (0..7)
    R4_S_LSHR_B32        2,  2, R_IMM(3)            ; s2 = head_idx = tok * n_q_heads + h
.tgid_ok:

    ; Decompose tgid -> (tok = s20, h = s21)
    R4_S_MOV_B32         20, R_IMM(0)
    R4_S_MOV_B32         21, 2
.div_lp:
    R4_S_CMP_LT_U32      21, 19
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      21, 21, 19
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    R4_S_LSHR_B32        22, 21, R_IMM(3)           ; s22 = kvh = h >> 3
    R4_S_LSHR_B32        26, 19, R_IMM(3)           ; s26 = n_kv = n_q_heads >> 3
    R4_S_LSHL_B32        26, 26, R_IMM(9)           ; s26 = kv_row_bytes = n_kv * 512

    ; Load Q[tok, h, 4*tid..4*tid+3] -> v[2:5] via 1x B128
    R4_S_LSHL_B32        23, 2, R_IMM(9)            ; s23 = tgid * 512
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..496)
    R4_GLOBAL_LOAD_B128  2, 1, 6, 0
    R4_S_MOV_B32_LIT     34, 0x3E0293EE             ; s34 = (1 / sqrt(128)) * log2(e)

    ; Sliding window [first .. ring_end)
    R4_S_ADD_CO_U32      24, 17, 18
    R4_S_MOV_B32_LIT     25, 2048
    R4_S_CMP_LT_U32      25, 24
    R4_S_CBRANCH_SCC1    .win_sub
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_BRANCH          .win_max
.win_sub:
    R4_S_SUB_CO_U32      24, 24, 25
.win_max:
    R4_S_CMP_LT_U32      24, 16
    R4_S_CBRANCH_SCC0    .win_min
    R4_S_MOV_B32         24, 16
.win_min:
    R4_S_CMP_LT_U32      17, 24
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32         24, 17
.win_done:
    R4_S_SUB_CO_U32      25, 17, 24                 ; s25 = n_ctx

    ; Pre-advance K_blk, V_blk, K_ring, V_ring by kvh * 512
    R4_S_LSHL_B32        27, 22, R_IMM(9)
    R4_S_ADD_CO_U32      8,  8,  27
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 27
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Wait for Q and pre-scale into base-2 log softmax space
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     2, 34, 2
    R4_V_MUL_F32_E32     3, 34, 3
    R4_V_MUL_F32_E32     4, 34, 4
    R4_V_MUL_F32_E32     5, 34, 5

    ; Online softmax state: s38 = m (-inf), s39 = l (0.0f), v[6:9] = acc[0..3] (0.0f)
    R4_S_MOV_B32_LIT     38, 0xFF800000
    R4_S_MOV_B32         39, R_IMM(0)
    R4_V_MOV_B32_E32     6,  R_IMM(0)
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)

    ; ========================================================================
    ; Loop 1: Context Ring KV (4-key batched B128 prefetch + 1-key tail)
    ; If split_kv == 0: [0 .. n_ctx)
    ; If split_kv == 1: [k_start .. k_end) for split_id in 0..7
    ; ========================================================================
    R4_S_MOV_B32         27, R_IMM(0)               ; s27 = k_start = 0
    R4_S_MOV_B32         45, 25                     ; s45 = k_end = n_ctx
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ctx_range_ok
    R4_S_ADD_CO_U32      46, 25, R_IMM(7)
    R4_S_LSHR_B32        46, 46, R_IMM(3)           ; s46 = chunk = ceil(n_ctx / 8)
    R4_S_MUL_I32         27, 43, 46                 ; s27 = k_start = split_id * chunk
    R4_S_ADD_CO_U32      45, 27, 46                 ; s45 = k_start + chunk
    R4_S_CMP_LT_U32      25, 27                     ; n_ctx < k_start?
    R4_S_CBRANCH_SCC0    .ks_ok
    R4_S_MOV_B32         27, 25
.ks_ok:
    R4_S_CMP_LT_U32      25, 45                     ; n_ctx < k_end?
    R4_S_CBRANCH_SCC0    .ctx_range_ok
    R4_S_MOV_B32         45, 25
.ctx_range_ok:
    R4_S_MOV_B32_LIT     28, 2047                   ; s28 = ring mask
    R4_S_SUB_CO_U32      46, 45, 27                 ; s46 = slice_len = k_end - k_start
    R4_S_CMP_LT_U32      46, R_IMM(4)               ; slice_len < 4?
    R4_S_CBRANCH_SCC1    .ctx_tail_chk
    R4_S_SUB_CO_U32      41, 45, R_IMM(3)           ; s41 = k_end - 3

.ctx_lp4:
    GQA_LOAD_RING_KV     0, 10, 14
    GQA_LOAD_RING_KV     1, 24, 28
    GQA_LOAD_RING_KV     2, 32, 36
    GQA_LOAD_RING_KV     3, 40, 44

    R4_S_WAIT_LOADCNT    6
    GQA_STEP_KEY         10, 14
    R4_S_WAIT_LOADCNT    4
    GQA_STEP_KEY         24, 28
    R4_S_WAIT_LOADCNT    2
    GQA_STEP_KEY         32, 36
    R4_S_WAIT_LOADCNT    0
    GQA_STEP_KEY         40, 44

    R4_S_ADD_CO_U32      27, 27, R_IMM(4)
    R4_S_CMP_LT_U32      27, 41
    R4_S_CBRANCH_SCC1    .ctx_lp4

.ctx_tail_chk:
    R4_S_CMP_LT_U32      27, 45
    R4_S_CBRANCH_SCC0    .blk_chk
.ctx_lp1:
    GQA_LOAD_RING_KV     0, 10, 14
    R4_S_WAIT_LOADCNT    0
    GQA_STEP_KEY         10, 14
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, 45
    R4_S_CBRANCH_SCC1    .ctx_lp1

    ; ========================================================================
    ; Loop 2: Block KV (B keys; in Split-KV mode only split_id == 7 runs this!)
    ; ========================================================================
.blk_chk:
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .blk_start
    R4_S_CMP_EQ_U32      43, R_IMM(7)
    R4_S_CBRANCH_SCC0    .split_store
.blk_start:
    R4_S_MOV_B32         27, R_IMM(0)               ; s27 = b_idx = 0
.blk_lp4:
    R4_GLOBAL_LOAD_B128  10, 1, 8,  0
    R4_GLOBAL_LOAD_B128  14, 1, 10, 0
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B128  24, 1, 8,  0
    R4_GLOBAL_LOAD_B128  28, 1, 10, 0
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B128  32, 1, 8,  0
    R4_GLOBAL_LOAD_B128  36, 1, 10, 0
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B128  40, 1, 8,  0
    R4_GLOBAL_LOAD_B128  44, 1, 10, 0
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_WAIT_LOADCNT    6
    GQA_STEP_KEY         10, 14
    R4_S_WAIT_LOADCNT    4
    GQA_STEP_KEY         24, 28
    R4_S_WAIT_LOADCNT    2
    GQA_STEP_KEY         32, 36
    R4_S_WAIT_LOADCNT    0
    GQA_STEP_KEY         40, 44

    R4_S_ADD_CO_U32      27, 27, R_IMM(4)
    R4_S_CMP_LT_U32      27, 18
    R4_S_CBRANCH_SCC1    .blk_lp4

    ; In Split-KV mode, write unnormalized {acc[0..127], m, l} to 1024B slot
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .single_norm
.split_store:
    R4_S_LSHL_B32        23, 44, R_IMM(10)          ; raw_tgid * 1024
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 6, 4, 0
    R4_GLOBAL_STORE_B32  1, 7, 4, 4
    R4_GLOBAL_STORE_B32  1, 8, 4, 8
    R4_GLOBAL_STORE_B32  1, 9, 4, 12
    ; Lane 0 writes {m, l} at +512, +516
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_V_MOV_B32_LIT     10, 512
    R4_V_MOV_B32_E32     11, 38                     ; m
    R4_V_MOV_B32_E32     12, 39                     ; l
    R4_GLOBAL_STORE_B32  10, 11, 4, 0
    R4_GLOBAL_STORE_B32  10, 12, 4, 4
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_ENDPGM

.single_norm:
    ; Normalize: acc[0..3] /= l
    R4_V_MOV_B32_E32     20, 39
    R4_V_RCP_F32_E32     20, R_VSRC(20)
    R4_V_MUL_F32_E32     6,  R_VSRC(6), 20
    R4_V_MUL_F32_E32     7,  R_VSRC(7), 20
    R4_V_MUL_F32_E32     8,  R_VSRC(8), 20
    R4_V_MUL_F32_E32     9,  R_VSRC(9), 20

    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_bf16

    ; F32 output: out_f32 + tgid * 512 + tid * 16
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 6, 4, 0
    R4_GLOBAL_STORE_B32  1, 7, 4, 4
    R4_GLOBAL_STORE_B32  1, 8, 4, 8
    R4_GLOBAL_STORE_B32  1, 9, 4, 12
    R4_S_ENDPGM

.store_bf16:
    ; Register-only RNE BF16 pack of (v6, v7) and (v8, v9) — ZERO LDS, ZERO BARRIER!
    R4_S_MOV_B32_LIT     35, 0x00007FFF
    R4_S_MOV_B32_LIT     37, 0xFFFF0000

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 6
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  6,  35, 6
    R4_V_ADD_NC_U32_E32  6,  R_VSRC(10), 6
    R4_V_LSHRREV_B32_E32 6,  R_IMM(16), 6

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 7
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  7,  35, 7
    R4_V_ADD_NC_U32_E32  7,  R_VSRC(11), 7
    R4_V_AND_B32_E32     7,  37, 7
    R4_V_OR_B32_E32      6,  R_VSRC(6), 7

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  8,  35, 8
    R4_V_ADD_NC_U32_E32  8,  R_VSRC(10), 8
    R4_V_LSHRREV_B32_E32 8,  R_IMM(16), 8

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  9,  35, 9
    R4_V_ADD_NC_U32_E32  9,  R_VSRC(11), 9
    R4_V_AND_B32_E32     9,  37, 9
    R4_V_OR_B32_E32      8,  R_VSRC(8), 9

    R4_S_LSHR_B32        23, 23, R_IMM(1)           ; s23 = tgid * 256
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 23, R_IMM(3), 0            ; v23 = tid * 8
    R4_GLOBAL_STORE_B32  23, 6, 4, 0
    R4_GLOBAL_STORE_B32  23, 8, 4, 4
    R4_S_ENDPGM
