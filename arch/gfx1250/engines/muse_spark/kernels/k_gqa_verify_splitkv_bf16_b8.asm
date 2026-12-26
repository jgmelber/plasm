; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_verify_splitkv_bf16_b8.asm
; 8-Token Unrolled + Batch-4 Online Softmax 8Q-Packed BF16 Split-KV GQA
; Target: gfx1250, Wave32
;
; Key optimizations over k_gqa_verify_splitkv_bf16.asm :
; 1. 8-token KV chunks with ALL 8 waves prefetching in parallel (Wave w loads
; K[t+w], V[t+w] -> 2x MLP, 2x fewer R4_S_BARRIERs: 1 barrier per 8 tokens,
; double-buffered 4096B LDS).
; 2. Batch-4 Online Softmax (KV_BATCH4):
; - Batch-loads K0..K3 from LDS (1 S_WAIT_DSCNT instead of 4)
; - Interleaved 4-way DPP XOR + 4x back-to-back DS_BPERMUTE (1 S_WAIT_DSCNT
; instead of 4, hides 4-cycle VALU pipeline latency!)
; - Issues V0..V3 DS_LOADs BEFORE S_WAIT_DSCNT so V loads overlap all 5 V_EXP_F32s
; - Rescales (o0, o1, l_i) ONCE per 4 tokens instead of 4x (5 V_EXP_F32 vs 8,
; 38% fewer transcendental ops, 4x fewer rescalings!)
; 3. Optional kernarg +0x38: u64 done_flag_ptr (0 = disabled, bar=1 compatible;
; non-zero = SCOPE_DEV partial stores + Wave 0 atomic +1 for bar=0 pipelining).
;
; EXACT SAME 64B kernarg ABI as k_gqa_verify_splitkv_bf16.asm:
; +0x00: u64 partials (scratch buffer; B*q_heads*n_splits*320 B)
; +0x08: u64 qkv_in (f32[B, q_heads_pg, 64])
; +0x10: u64 k_cache (bf16[max_seq, kv_heads_pg, 64], 128B/head)
; +0x18: u64 v_cache (bf16[max_seq, kv_heads_pg, 64], 128B/head)
; +0x20: u32 base_pos
; +0x24: u32 B
; +0x28: u32 is_full_attn (0 = SWA window 2048, 1 = Full causal)
; +0x2C: u32 q_heads_pg (16 in TP8, 32 in TP4)
; +0x30: u32 kv_heads_pg (2 in TP8, 4 in TP4)
; +0x34: u32 n_splits (>= 1)
; +0x38: u64 done_flag_ptr (optional u32* WG completion counter; 0 = disable)
; Launch: block_x = 256, grid_x = B * kv_heads_pg * n_splits * 256, lds_bytes = 4096
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV     0x00080000

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3 ; vaddr, vdata, saddr
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

; 4-token batched online softmax from LDS[v18 + %1 .. %1 + 1023]
; Expects: v[2:3]=(q0,q1) scaled by log2(e)/sqrt(64), v[4:5]=(o0,o1), v6=m_i, v7=l_i,
; v22=64 (lane 16*4 for bpermute), s31=0xFFFF0000
; Clobbers: v[8:15], v[23:27], s28, s32, s33, s34
%macro KV_BATCH4 1 ; lds_base_off (0 or 1024)
    ; 1. Batch-load K0..K3 from LDS (1 wait instead of 4!)
    R4_DS_LOAD_B32       8,  18, ((%1) + 0)
    R4_DS_LOAD_B32       9,  18, ((%1) + 256)
    R4_DS_LOAD_B32       10, 18, ((%1) + 512)
    R4_DS_LOAD_B32       11, 18, ((%1) + 768)
    R4_S_WAIT_DSCNT      0

    ; 2. Unpack K0..K3 and compute 4 partial dot products -> v12..v15
    R4_V_AND_B32_E32     23, 31, 8
    R4_V_LSHLREV_B32_E32 24, R_IMM(16), 8
    R4_V_MUL_F32_E32     12, R_VSRC(2), 24
    R4_V_FMAC_F32_E32    12, R_VSRC(3), 23

    R4_V_AND_B32_E32     25, 31, 9
    R4_V_LSHLREV_B32_E32 26, R_IMM(16), 9
    R4_V_MUL_F32_E32     13, R_VSRC(2), 26
    R4_V_FMAC_F32_E32    13, R_VSRC(3), 25

    R4_V_AND_B32_E32     23, 31, 10
    R4_V_LSHLREV_B32_E32 24, R_IMM(16), 10
    R4_V_MUL_F32_E32     14, R_VSRC(2), 24
    R4_V_FMAC_F32_E32    14, R_VSRC(3), 23

    R4_V_AND_B32_E32     25, 31, 11
    R4_V_LSHLREV_B32_E32 26, R_IMM(16), 11
    R4_V_MUL_F32_E32     15, R_VSRC(2), 26
    R4_V_FMAC_F32_E32    15, R_VSRC(3), 25

    ; 3. Interleaved 4-way DPP XOR reduction (breaks RAW pipeline hazards!)
    R4_V_ADD_F32_DPP     12, 12, 12, 0x00B1
    R4_V_ADD_F32_DPP     13, 13, 13, 0x00B1
    R4_V_ADD_F32_DPP     14, 14, 14, 0x00B1
    R4_V_ADD_F32_DPP     15, 15, 15, 0x00B1

    R4_V_ADD_F32_DPP     12, 12, 12, 0x004E
    R4_V_ADD_F32_DPP     13, 13, 13, 0x004E
    R4_V_ADD_F32_DPP     14, 14, 14, 0x004E
    R4_V_ADD_F32_DPP     15, 15, 15, 0x004E

    R4_V_ADD_F32_DPP     12, 12, 12, 0x0164
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0164
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0164
    R4_V_ADD_F32_DPP     15, 15, 15, 0x0164

    R4_V_ADD_F32_DPP     12, 12, 12, 0x0168
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0168
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0168
    R4_V_ADD_F32_DPP     15, 15, 15, 0x0168

    ; 4. Issue 4x DS_BPERMUTE + 4x V DS_LOADs (V loads hide behind exp2!)
    R4_DS_BPERMUTE_B32   23, 22, 12
    R4_DS_BPERMUTE_B32   24, 22, 13
    R4_DS_BPERMUTE_B32   25, 22, 14
    R4_DS_BPERMUTE_B32   26, 22, 15

    R4_DS_LOAD_B32       8,  18, ((%1) + 128)
    R4_DS_LOAD_B32       9,  18, ((%1) + 384)
    R4_DS_LOAD_B32       10, 18, ((%1) + 640)
    R4_DS_LOAD_B32       11, 18, ((%1) + 896)

    ; Wait for 4x bpermute only (4 V loads remain in flight)
    R4_S_WAIT_DSCNT      4

    R4_V_ADD_F32_E32     12, R_VSRC(12), 23
    R4_V_ADD_F32_E32     13, R_VSRC(13), 24
    R4_V_ADD_F32_E32     14, R_VSRC(14), 25
    R4_V_ADD_F32_E32     15, R_VSRC(15), 26

    R4_V_READFIRSTLANE_B32 28, 12                   ; s28 = score0
    R4_V_READFIRSTLANE_B32 32, 13                   ; s32 = score1
    R4_V_READFIRSTLANE_B32 33, 14                   ; s33 = score2
    R4_V_READFIRSTLANE_B32 34, 15                   ; s34 = score3

    ; 5. Block-4 Online Softmax: m_new = max(m_i, s0, s1, s2, s3), 5 independent V_EXP_F32!
    R4_V_MAX_NUM_F32_E32 27, 28, 6                  ; v27 = max(s0, m_i)
    R4_V_MAX_NUM_F32_E32 27, 32, 27                 ; v27 = max(s1, v27)
    R4_V_MAX_NUM_F32_E32 27, 33, 27                 ; v27 = max(s2, v27)
    R4_V_MAX_NUM_F32_E32 27, 34, 27                 ; v27 = m_new

    R4_V_SUB_F32_E32     23, R_VSRC(6), 27          ; m_i - m_new
    R4_V_SUB_F32_E32     24, 28, 27                 ; s0 - m_new
    R4_V_SUB_F32_E32     25, 32, 27                 ; s1 - m_new
    R4_V_SUB_F32_E32     26, 33, 27                 ; s2 - m_new
    R4_V_SUB_F32_E32     12, 34, 27                 ; s3 - m_new

    R4_V_EXP_F32_E32     23, R_VSRC(23)             ; v23 = alpha
    R4_V_EXP_F32_E32     24, R_VSRC(24)             ; v24 = p0
    R4_V_EXP_F32_E32     25, R_VSRC(25)             ; v25 = p1
    R4_V_EXP_F32_E32     26, R_VSRC(26)             ; v26 = p2
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; v12 = p3

    ; Update l_i, rescale o0/o1 ONCE per 4 tokens, update m_i (overlaps V DS_LOADs!)
    R4_V_ADD_F32_E32     13, R_VSRC(24), 25         ; p0 + p1
    R4_V_ADD_F32_E32     14, R_VSRC(26), 12         ; p2 + p3
    R4_V_ADD_F32_E32     13, R_VSRC(13), 14         ; p0 + p1 + p2 + p3
    R4_V_FMA_F32         7, R_VSRC(7), R_VSRC(23), R_VSRC(13) ; l_i = l_i * alpha + sum_p

    R4_V_MUL_F32_E32     4, R_VSRC(4), 23           ; o0 *= alpha
    R4_V_MUL_F32_E32     5, R_VSRC(5), 23           ; o1 *= alpha
    R4_V_MOV_B32_E32     6, R_VSRC(27)              ; m_i = m_new

    ; 6. Wait for V0..V3 (already ready!) and accumulate p_j * V_j into (o0, o1)
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     13, 31, 8
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 8
    R4_V_FMAC_F32_E32    4, R_VSRC(24), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(24), 13

    R4_V_AND_B32_E32     13, 31, 9
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 9
    R4_V_FMAC_F32_E32    4, R_VSRC(25), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(25), 13

    R4_V_AND_B32_E32     13, 31, 10
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 10
    R4_V_FMAC_F32_E32    4, R_VSRC(26), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(26), 13

    R4_V_AND_B32_E32     13, 31, 11
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 11
    R4_V_FMAC_F32_E32    4, R_VSRC(12), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(12), 13
%endmacro

; Single-token step for 1..7-token tail
%macro KV_STEP1 0
    R4_DS_LOAD_B32       8,  18, 0
    R4_DS_LOAD_B32       10, 18, 128
    R4_S_WAIT_DSCNT      1

    R4_V_AND_B32_E32     9,  31, 8
    R4_V_LSHLREV_B32_E32 8,  R_IMM(16), 8

    R4_V_MUL_F32_E32     12, R_VSRC(2), 8
    R4_V_FMAC_F32_E32    12, R_VSRC(3), 9
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 28, 12

    R4_V_AND_B32_E32     11, 31, 10
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 10

    R4_V_MAX_NUM_F32_E32 13, 28, 6
    R4_V_SUB_F32_E32     14, R_VSRC(6), 13
    R4_V_EXP_F32_E32     14, R_VSRC(14)
    R4_V_SUB_F32_E32     15, 28, 13
    R4_V_EXP_F32_E32     15, R_VSRC(15)
    R4_V_FMA_F32         7, R_VSRC(7), R_VSRC(14), R_VSRC(15)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11
    R4_V_MOV_B32_E32     6, R_VSRC(13)
%endmacro

GFX1250_KERNEL_DESC 256, 64, 4096, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=partials, s[6:7]=qkv_in, s[8:9]=k_cache, s[10:11]=v_cache
    R4_S_LOAD_B256       12, 0, 32                  ; s12=base_pos, s13=B, s14=is_full_attn, s15=q_heads_pg, s16=kv_heads_pg, s17=n_splits
    R4_S_WAIT_KMCNT      0

    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 1                    ; s29 = wave_id (0..7)
    R4_V_AND_B32_E32     17, R_IMM(31), 0           ; v17 = lane_id (0..31)

    ; Decompose tgid -> (s22 = tok * kv_heads_pg + kv_h, s18 = split_id)
    R4_S_MOV_B32         22, R_IMM(0)
    R4_S_MOV_B32         18, 2
.div_sp_lp:
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .div_sp_done
    R4_S_SUB_CO_U32      18, 18, 17
    R4_S_ADD_CO_U32      22, 22, R_IMM(1)
    R4_S_BRANCH          .div_sp_lp
.div_sp_done:

    ; Decompose s22 -> (s20 = tok, s22 = kv_h)
    R4_S_MOV_B32         20, R_IMM(0)
.div_kv_lp:
    R4_S_CMP_LT_U32      22, 16
    R4_S_CBRANCH_SCC1    .div_kv_done
    R4_S_SUB_CO_U32      22, 22, 16
    R4_S_ADD_CO_U32      20, 20, R_IMM(1)
    R4_S_BRANCH          .div_kv_lp
.div_kv_done:

    R4_S_CMP_LT_U32      20, 13
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_BRANCH          .sig_and_exit
.tok_ok:

    ; GQA mapping: q_h = kv_h * 8 + wave_id, q_idx = tok * q_heads_pg + q_h
    R4_S_LSHL_B32        21, 22, R_IMM(3)
    R4_S_ADD_CO_U32      21, 21, 29
    R4_S_MUL_I32         30, 20, 15
    R4_S_ADD_CO_U32      30, 30, 21                 ; s30 = q_idx

    ; Lane byte offsets
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 17           ; v1 = lane_id * 8
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 17           ; v16 = lane_id * 4

    ; Advance partials pointer to ((q_idx * n_splits + split_id) * 320)
    R4_S_MUL_I32         25, 30, 17
    R4_S_ADD_CO_U32      25, 25, 18
    R4_S_MOV_B32_LIT     28, 320
    R4_S_MUL_I32         25, 25, 28
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Causal & sliding window bounds: [t_start = s24, t_end = s23)
    R4_S_ADD_CO_U32      23, 12, 20
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)
    R4_S_MOV_B32         24, R_IMM(0)

    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     25, 2048
    R4_S_CMP_LT_U32      25, 23
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      24, 23, 25
.win_done:

    ; chunk_size = align8(ceil((t_end - t_start) / n_splits))
    R4_S_SUB_CO_U32      25, 23, 24
    R4_S_ADD_CO_U32      27, 25, 17
    R4_S_SUB_CO_U32      27, 27, R_IMM(1)
    R4_V_CVT_F32_U32_E32 8, 27
    R4_V_CVT_F32_U32_E32 9, 17
    R4_V_RCP_F32_E32     9, R_VSRC(9)
    R4_V_MUL_F32_E32     8, R_VSRC(8), 9
    R4_V_CVT_I32_F32_E32 8, R_VSRC(8)
    R4_V_READFIRSTLANE_B32 25, 8

    R4_S_MUL_I32         28, 25, 17
    R4_S_CMP_LT_U32      27, 28
    R4_S_CBRANCH_SCC0    .div_chk_lo
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_BRANCH          .div_exact
.div_chk_lo:
    R4_S_ADD_CO_U32      28, 28, 17
    R4_S_CMP_LT_U32      27, 28
    R4_S_CBRANCH_SCC1    .div_exact
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
.div_exact:
    R4_S_ADD_CO_U32      25, 25, R_IMM(7)
    R4_S_AND_B32         25, 25, R_NEG(8)           ; s25 = chunk_aligned (multiple of 8)

    ; Compute [split_start = s24, split_end = s23)
    R4_S_MUL_I32         28, 18, 25
    R4_S_ADD_CO_U32      24, 24, 28
    R4_S_CMP_LT_U32      24, 23
    R4_S_CBRANCH_SCC1    .split_nonempty

    ; Empty split
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_LIT     6, 0xFF800000
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_BRANCH          .store_partial

.split_nonempty:
    R4_S_ADD_CO_U32      28, 24, 25
    R4_S_CMP_LT_U32      28, 23
    R4_S_CBRANCH_SCC0    .end_clamped
    R4_S_MOV_B32         23, 28
.end_clamped:

    ; Load Q -> v[2:3]
    R4_S_LSHL_B32        25, 30, R_IMM(8)
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B64   2, 1, 6, 0

    ; Advance k_cache and v_cache for ALL 8 waves to ((split_start + wave_id) * kv_heads_pg + kv_h) * 128
    R4_S_ADD_CO_U32      25, 24, 29
    R4_S_MUL_I32         25, 25, 16
    R4_S_ADD_CO_U32      25, 25, 22
    R4_S_LSHL_B32        25, 25, R_IMM(7)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; 8-token BF16 KV byte stride = 8 * kv_heads_pg * 128 = kv_heads_pg << 10
    R4_S_LSHL_B32        26, 16, R_IMM(10)          ; s26 = kv_step8

    ; n_toks -> n_chunks8 (s21) and rem (s22 = 0..7)
    R4_S_SUB_CO_U32      28, 23, 24
    R4_S_LSHR_B32        21, 28, R_IMM(3)           ; s21 = n_chunks8
    R4_S_AND_B32         22, 28, R_IMM(7)           ; s22 = rem (0..7)

    ; Setup double-buffered 4096B LDS (bank 0: 0..2047, bank 1: 2048..4095)
    R4_V_MOV_B32_E32     18, R_VSRC(16)             ; v18 = lds_rd = lane_id * 4
    R4_S_LSHL_B32        28, 29, R_IMM(8)           ; s28 = wave_id * 256
    R4_V_ADD_NC_U32_E32  19, 28, 16                 ; v19 = lds_wr = wave_id * 256 + lane_id * 4

    ; Initialize online softmax state & constants
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_LIT     6, 0xF149F2CA
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     22, R_IMM(64)              ; v22 = 64 (lane 16 * 4 for bpermute)

    R4_S_MOV_B32_LIT     19, 2048                   ; s19 = LDS ping-pong XOR toggle (2048B)
    R4_S_MOV_B32_LIT     25, 0x3F317218             ; s25 = ln(2)
    R4_S_MOV_B32_LIT     27, 0x3E38AA3B             ; s27 = log2(e) / sqrt(64)
    R4_S_MOV_B32_LIT     31, 0xFFFF0000             ; s31 = BF16 hi-half mask

    ; Wait for Q and pre-scale
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     2, 27, 2
    R4_V_MUL_F32_E32     3, 27, 3

    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tail

    ; --- Prologue: ALL 8 waves load first 8-token chunk into LDS[bank 0] ---
    R4_GLOBAL_LOAD_B32   20, 16, 8, 0
    R4_GLOBAL_LOAD_B32   21, 16, 10, 0
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      19, 20, 0
    R4_DS_STORE_B32      19, 21, 128
    R4_V_XOR_B32_E32     19, 19, 19                 ; v19 ^= 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; --- Main software-pipelined 8-token KV loop (1 S_BARRIER per 8 tokens!) ---
.chunk8_lp:
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)

    ; All 8 waves issue async prefetch of next 8 tokens while computing current 8!
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .chunk8_compute
    R4_GLOBAL_LOAD_B32   20, 16, 8, 0
    R4_GLOBAL_LOAD_B32   21, 16, 10, 0
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

.chunk8_compute:
    KV_BATCH4 0
    KV_BATCH4 1024
    R4_V_XOR_B32_E32     18, 19, 18                 ; v18 ^= 2048

    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tail

    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      19, 20, 0
    R4_DS_STORE_B32      19, 21, 128
    R4_V_XOR_B32_E32     19, 19, 19                 ; v19 ^= 2048
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_BRANCH          .chunk8_lp

    ; --- Tail: 0..7 remaining tokens loaded in parallel (1 S_BARRIER) ---
.tail:
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .scale_m_and_store

    R4_S_CMP_LT_U32      29, 22
    R4_S_CBRANCH_SCC0    .tail_bar
    R4_GLOBAL_LOAD_B32   20, 16, 8, 0
    R4_GLOBAL_LOAD_B32   21, 16, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      19, 20, 0
    R4_DS_STORE_B32      19, 21, 128
    R4_S_WAIT_DSCNT      0
.tail_bar:
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     19, 256
.tail_lp:
    KV_STEP1
    R4_V_ADD_NC_U32_E32  18, 19, 18
    R4_S_SUB_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tail_lp

.scale_m_and_store:
    R4_V_MUL_F32_E32     6, 25, 6                   ; m_nat = m_log2 * ln(2)

.store_partial:
    G1250_GLOBAL_STORE_B32_DEV 1, 4, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 1, 5, 4, 4

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    G1250_GLOBAL_STORE_B32_DEV 1, 6, 4, 256
    G1250_GLOBAL_STORE_B32_DEV 1, 7, 4, 260
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_STORECNT   0

.sig_and_exit:
    R4_S_LOAD_B64        4, 0, 56                   ; s[4:5] = done_flag_ptr
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sig

    R4_S_BARRIER
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_sig

    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.no_sig:
    R4_S_ENDPGM
