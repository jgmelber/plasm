; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gqa_verify_splitkv_fp8.asm
; Stage-12 Opt-in FP8 E4M3FN KV Cache:
; FlashDecoding Split-KV + 4-Token Unrolled 8Q-Packed OCP E4M3FN GQA
;
; Mirrors k_gqa_verify_splitkv_bf16.asm (identical 64B kernarg ABI, grid_x,
; block_x=256, lds_bytes=2048, partial scratch record layout -> drops straight
; into k_gqa_splitkv_merge_bf16!).
;
; Reads 64B/head OCP FP8 E4M3FN KV cache (2x smaller than BF16 128B/head!):
; - Waves 0..3 issue coalesced GLOBAL_LOAD_U16 (32 lanes x 2B = 64B/head)
; and store zero-extended u16 pairs into the exact same 2048B double-buffered
; LDS layout (zero bank conflicts, 4-token software-pipelined prefetch).
; - All 8 waves read packed (b1 << 8 | b0) via DS_LOAD_B32 and unpack exact
; OCP E4M3FN -> F32 in registers using 100% pure-VALU verified instructions.
;
; Kernarg (64B):
; +0x00: u64 partials (scratch buffer; B*q_heads*n_splits*320 B)
; +0x08: u64 qkv_in (f32[B, q_heads_pg, 64], rotated & QK-normed Q)
; +0x10: u64 k_cache (e4m3fn[max_seq, kv_heads_pg, 64], 64B/head)
; +0x18: u64 v_cache (e4m3fn[max_seq, kv_heads_pg, 64], 64B/head)
; +0x20: u32 base_pos (starting sequence position of token 0)
; +0x24: u32 B (batch size: 1, 8, or 16)
; +0x28: u32 is_full_attn (0 = SWA window 2048, 1 = Full causal)
; +0x2C: u32 q_heads_pg (16 in TP8, 32 in TP4)
; +0x30: u32 kv_heads_pg (2 in TP8, 4 in TP4)
; +0x34: u32 n_splits (KV splits per (tok, kv_h), >= 1; e.g. 6)
; +0x38: u64 _pad
; Launch: block_x = 256, grid_x = B * kv_heads_pg * n_splits * 256, lds_bytes = 2048
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Unpack 2x OCP E4M3FN bytes in %1 (bits [7:0] -> %1, bits [15:8] -> %2) to 2x F32.
; Clobbers v12..v15; expects SGPR constants:
; s12 = 0x000003C0 (120 << 3, E4M3FN -> F32 exp bias delta)
; s13 = 0x3B000000 (2^-9, E4M3FN subnormal scale)
; s30 = 0x0000007F (magnitude mask)
; s31 = 0x80000000 (F32 sign bit mask)
%macro UNPACK_E4M3_PAIR 2 ; v_lo_and_raw, v_hi
    ; --- Hi byte (bits [15:8]) -> %2 ---
    R4_V_LSHRREV_B32_E32 12, R_IMM(8), %1           ; v12 = b1
    R4_V_LSHLREV_B32_E32 13, R_IMM(16), %1          ; v13 = raw << 16 (b1 sign at bit 31)
    R4_V_AND_B32_E32     13, 31, 13                 ; v13 = sign1
    R4_V_AND_B32_E32     12, 30, 12                 ; v12 = mag1 (0..127)
    R4_V_ADD_NC_U32_E32  14, 12, 12                 ; v14 = s12 (0x3C0) + mag1
    R4_V_LSHLREV_B32_E32 14, R_IMM(20), 14          ; v14 = f_norm1
    R4_V_CVT_F32_U32_E32 15, R_VSRC(12)             ; v15 = float(mag1)
    R4_V_MUL_F32_E32     15, 13, 15                 ; v15 = f_sub1 = float(mag1) * 2^-9
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12               ; vcc = (7 < mag1) => normal
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(15), 14         ; %2 = normal ? f_norm1 : f_sub1
    R4_V_OR_B32_E32      %2, R_VSRC(13), %2         ; %2 |= sign1

    ; --- Lo byte (bits [7:0]) -> %1 ---
    R4_V_LSHLREV_B32_E32 13, R_IMM(24), %1          ; v13 = raw << 24 (b0 sign at bit 31)
    R4_V_AND_B32_E32     13, 31, 13                 ; v13 = sign0
    R4_V_AND_B32_E32     12, 30, %1                 ; v12 = mag0 (0..127)
    R4_V_ADD_NC_U32_E32  14, 12, 12                 ; v14 = s12 (0x3C0) + mag0
    R4_V_LSHLREV_B32_E32 14, R_IMM(20), 14          ; v14 = f_norm0
    R4_V_CVT_F32_U32_E32 15, R_VSRC(12)             ; v15 = float(mag0)
    R4_V_MUL_F32_E32     15, 13, 15                 ; v15 = f_sub0 = float(mag0) * 2^-9
    R4_V_CMP_LT_U32_E32  R_IMM(7), 12               ; vcc = (7 < mag0) => normal
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(15), 14         ; %1 = normal ? f_norm0 : f_sub0
    R4_V_OR_B32_E32      %1, R_VSRC(13), %1         ; %1 |= sign0
%endmacro

; 1-timestep online softmax update from LDS[v18 + %1] (K at +%1, V at +%1+128)
%macro KV_STEP 1
    R4_DS_LOAD_B32       8,  18, (%1)               ; v8 = packed 2x E4M3FN K
    R4_DS_LOAD_B32       10, 18, ((%1) + 128)       ; v10 = packed 2x E4M3FN V
    R4_S_WAIT_DSCNT      1                          ; wait for K only; V overlaps K math!

    ; Unpack 2x E4M3FN K -> 2x F32 (v8 = k0, v9 = k1)
    UNPACK_E4M3_PAIR     8, 9

    ; Partial dot product + Wave32 DPP sum -> scalar score_log2 (drains V DS_LOAD!)
    R4_V_MUL_F32_E32     12, R_VSRC(2), 8
    R4_V_FMAC_F32_E32    12, R_VSRC(3), 9
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 28, 12                   ; s28 = score_log2 = dot(Q, K) * log2(e) / sqrt(64)

    ; Unpack 2x E4M3FN V -> 2x F32 (v10 = v0, v11 = v1; v10 ready after WAVE32_SUM)
    UNPACK_E4M3_PAIR     10, 11

    ; Online softmax update directly in log2-score space
    R4_V_MAX_NUM_F32_E32 13, 28, 6                  ; v13 = m_new = max(score_log2, m_i)

    R4_V_SUB_F32_E32     14, R_VSRC(6), 13          ; m_i - m_new
    R4_V_EXP_F32_E32     14, R_VSRC(14)             ; v14 = alpha = exp2(m_i - m_new)

    R4_V_SUB_F32_E32     15, 28, 13                 ; score_log2 - m_new
    R4_V_EXP_F32_E32     15, R_VSRC(15)             ; v15 = p = exp2(score_log2 - m_new)

    R4_V_FMA_F32         7, R_VSRC(7), R_VSRC(14), R_VSRC(15) ; l_i = l_i * alpha + p

    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_FMAC_F32_E32    4, R_VSRC(15), 10          ; o0 = o0 * alpha + p * v0

    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_FMAC_F32_E32    5, R_VSRC(15), 11          ; o1 = o1 * alpha + p * v1

    R4_V_MOV_B32_E32     6, R_VSRC(13)              ; m_i = m_new
%endmacro

GFX1250_KERNEL_DESC 256, 64, 2048, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = (tok * kv_heads_pg + kv_h) * n_splits + split_id
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=partials, s[6:7]=qkv_in, s[8:9]=k_cache, s[10:11]=v_cache
    R4_S_LOAD_B256       12, 0, 32                  ; s12=base_pos, s13=B, s14=is_full_attn, s15=q_heads_pg, s16=kv_heads_pg, s17=n_splits
    R4_S_WAIT_KMCNT      0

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

    ; Whole-WG bounds check (uniform across all 8 waves -> barrier-safe early exit)
    R4_S_CMP_LT_U32      20, 13                     ; tok < B?
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Extract wave_id (s29 = 0..7, uniform per wave) and lane_id (v17 = 0..31)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid >> 5 (wave_id 0..7)
    R4_V_READFIRSTLANE_B32 29, 1                    ; s29 = wave_id (0..7)
    R4_V_AND_B32_E32     17, R_IMM(31), 0           ; v17 = lane_id (0..31)

    ; GQA mapping: q_h = kv_h * 8 + wave_id, q_idx = tok * q_heads_pg + q_h
    R4_S_LSHL_B32        21, 22, R_IMM(3)           ; kv_h * 8
    R4_S_ADD_CO_U32      21, 21, 29                 ; s21 = q_h
    R4_S_MUL_I32         30, 20, 15                 ; tok * q_heads_pg
    R4_S_ADD_CO_U32      30, 30, 21                 ; s30 = q_idx

    ; Lane byte offsets
    R4_V_LSHLREV_B32_E32 1,  R_IMM(3), 17           ; v1 = lane_id * 8 (F32 b64 offset)
    R4_V_LSHLREV_B32_E32 16, R_IMM(1), 17           ; v16 = lane_id * 2 (FP8 u16 global load offset)
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 17           ; v18 = lane_id * 4 (LDS b32 offset)

    ; Advance partials pointer to ((q_idx * n_splits + split_id) * 320)
    R4_S_MUL_I32         25, 30, 17                 ; q_idx * n_splits
    R4_S_ADD_CO_U32      25, 25, 18                 ; + split_id
    R4_S_MOV_B32_LIT     28, 320                    ; 320B per partial record
    R4_S_MUL_I32         25, 25, 28
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Causal & sliding window bounds: [t_start = s24, t_end = s23) (uniform across WG)
    R4_S_ADD_CO_U32      23, 12, 20
    R4_S_ADD_CO_U32      23, 23, R_IMM(1)           ; s23 = t_end = base_pos + tok + 1
    R4_S_MOV_B32         24, R_IMM(0)               ; s24 = t_start = 0

    R4_S_CMP_EQ_U32      14, R_IMM(0)               ; is_full_attn == 0 (SWA)?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32_LIT     25, 2048                   ; SWA window = 2048
    R4_S_CMP_LT_U32      25, 23                     ; 2048 < t_end?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_SUB_CO_U32      24, 23, 25                 ; t_start = t_end - 2048
.win_done:

    ; Compute chunk_size = align4(ceil((t_end - t_start) / n_splits)) via exact rcp+fix
    R4_S_SUB_CO_U32      25, 23, 24                 ; s25 = total_len (>= 1)
    R4_S_ADD_CO_U32      27, 25, 17                 ; total_len + n_splits
    R4_S_SUB_CO_U32      27, 27, R_IMM(1)           ; s27 = num = total_len + n_splits - 1
    R4_V_CVT_F32_U32_E32 8, 27                      ; v8 = float(num)
    R4_V_CVT_F32_U32_E32 9, 17                      ; v9 = float(n_splits)
    R4_V_RCP_F32_E32     9, R_VSRC(9)               ; v9 = 1.0f / n_splits
    R4_V_MUL_F32_E32     8, R_VSRC(8), 9            ; v8 = num / n_splits
    R4_V_CVT_I32_F32_E32 8, R_VSRC(8)               ; v8 = approx floor(num / n_splits)
    R4_V_READFIRSTLANE_B32 25, 8                    ; s25 = q_approx

    R4_S_MUL_I32         28, 25, 17                 ; s28 = q * n_splits
    R4_S_CMP_LT_U32      27, 28                     ; num < q * n_splits?
    R4_S_CBRANCH_SCC0    .div_chk_lo
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)           ; q -= 1
    R4_S_BRANCH          .div_exact
.div_chk_lo:
    R4_S_ADD_CO_U32      28, 28, 17                 ; (q + 1) * n_splits
    R4_S_CMP_LT_U32      27, 28                     ; num < (q + 1) * n_splits?
    R4_S_CBRANCH_SCC1    .div_exact
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)           ; q += 1
.div_exact:
    R4_S_ADD_CO_U32      25, 25, R_IMM(3)
    R4_S_AND_B32         25, 25, R_NEG(4)           ; s25 = chunk_aligned (multiple of 4)

    ; Compute [split_start = s24, split_end = s23)
    R4_S_MUL_I32         28, 18, 25                 ; split_id * chunk_aligned
    R4_S_ADD_CO_U32      24, 24, 28                 ; s24 = split_start
    R4_S_CMP_LT_U32      24, 23                     ; split_start < t_end?
    R4_S_CBRANCH_SCC1    .split_nonempty

    ; Empty split: write o = 0, m = -inf (0xFF800000), l = 0.0f
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_LIT     6, 0xFF800000              ; -inf
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_BRANCH          .store_partial

.split_nonempty:
    R4_S_ADD_CO_U32      28, 24, 25                 ; split_start + chunk_aligned
    R4_S_CMP_LT_U32      28, 23                     ; (split_start + chunk) < t_end?
    R4_S_CBRANCH_SCC0    .end_clamped
    R4_S_MOV_B32         23, 28                     ; s23 = split_end
.end_clamped:

    ; Advance qkv_in by q_idx * 256 (64 F32s = 256B) and load Q -> v[2:3]
    R4_S_LSHL_B32        25, 30, R_IMM(8)
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B64   2, 1, 6, 0                 ; v[2:3] = (q0, q1)

    ; Advance k_cache and v_cache for Waves 0..3 to ((split_start + wave_id) * kv_heads_pg + kv_h) * 64
    R4_S_ADD_CO_U32      25, 24, 29                 ; split_start + wave_id
    R4_S_MUL_I32         25, 25, 16                 ; * kv_heads_pg
    R4_S_ADD_CO_U32      25, 25, 22                 ; + kv_h
    R4_S_LSHL_B32        25, 25, R_IMM(6)           ; * 64 bytes (64 E4M3FNs)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; 4-token FP8 KV byte stride = 4 * kv_heads_pg * 64 = kv_heads_pg << 8
    R4_S_LSHL_B32        26, 16, R_IMM(8)           ; s26 = kv_step4

    ; Compute n_toks -> n_chunks4 (s21) and rem (s22)
    R4_S_SUB_CO_U32      28, 23, 24                 ; n_toks = split_end - split_start (>= 1)
    R4_S_LSHR_B32        21, 28, R_IMM(2)           ; s21 = n_chunks4 = n_toks >> 2
    R4_S_AND_B32         22, 28, R_IMM(3)           ; s22 = rem = n_toks & 3

    ; Setup double-buffered LDS write address (v18 = lds_rd = lane_id * 4 already set)
    R4_S_LSHL_B32        28, 29, R_IMM(8)           ; s28 = wave_id * 256
    R4_V_ADD_NC_U32_E32  19, 28, 18                 ; v19 = lds_wr = wave_id * 256 + lane_id * 4

    ; Initialize online softmax state & constants
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = o0 = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = o1 = 0.0f
    R4_V_MOV_B32_LIT     6, 0xF149F2CA              ; v6 = m_i = -1e30f
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = l_i = 0.0f

    R4_S_MOV_B32_LIT     19, 1024                   ; s19 = LDS ping-pong XOR toggle (1024B)
    R4_S_MOV_B32_LIT     25, 0x3F317218             ; s25 = ln(2) = 0.69314718f
    R4_S_MOV_B32_LIT     27, 0x3E38AA3B             ; s27 = log2(e) / sqrt(64) = 0.18033688f

    ; Hoist OCP E4M3FN -> F32 unpack constants into free SGPRs
    R4_S_MOV_B32_LIT     12, 0x000003C0             ; s12 = 120 << 3
    R4_S_MOV_B32_LIT     13, 0x3B000000             ; s13 = 2^-9
    R4_S_MOV_B32_LIT     30, 0x0000007F             ; s30 = mag mask
    R4_S_MOV_B32_LIT     31, 0x80000000             ; s31 = F32 sign mask

    ; Wait for Q[tok, q_h] and pre-scale by log2(e) / sqrt(64) once outside the KV loop
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     2, 27, 2                   ; q0 *= log2(e) / sqrt(64)
    R4_V_MUL_F32_E32     3, 27, 3                   ; q1 *= log2(e) / sqrt(64)

    ; If n_chunks4 == 0, jump directly to 1..3-token tail
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tail

    ; --- Prologue: Waves 0..3 load first 4-token chunk into LDS[buf 0] (64B/head) ---
    R4_S_CMP_LT_U32      29, R_IMM(4)               ; wave_id < 4?
    R4_S_CBRANCH_SCC0    .pro_bar
    R4_GLOBAL_LOAD_U16   20, 16, 8, 0               ; v20 = 2x E4M3FN K[split_start + wave_id]
    R4_GLOBAL_LOAD_U16   21, 16, 10, 0              ; v21 = 2x E4M3FN V[split_start + wave_id]
    R4_S_ADD_CO_U32      8, 8, 26                   ; k_ptr += 4 * kv_step
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26                 ; v_ptr += 4 * kv_step
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      19, 20, 0                  ; LDS[lds_wr + 0] = k_pack (u16 in u32)
    R4_DS_STORE_B32      19, 21, 128                ; LDS[lds_wr + 128] = v_pack (u16 in u32)
    R4_V_XOR_B32_E32     19, 19, 19                 ; v19 ^= s19 (1024)
    R4_S_WAIT_DSCNT      0
.pro_bar:
    R4_S_BARRIER

    ; --- Main software-pipelined 4-token KV loop (1 S_BARRIER per 4 tokens!) ---
.chunk4_lp:
    R4_S_SUB_CO_U32      21, 21, R_IMM(1)           ; s21 = chunks remaining after this one

    ; Issue async prefetch of next 4-token chunk while computing current chunk
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .chunk4_compute
    R4_S_CMP_LT_U32      29, R_IMM(4)
    R4_S_CBRANCH_SCC0    .chunk4_compute
    R4_GLOBAL_LOAD_U16   20, 16, 8, 0               ; async prefetch next K (64B/head)
    R4_GLOBAL_LOAD_U16   21, 16, 10, 0              ; async prefetch next V (64B/head)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

.chunk4_compute:
    ; All 8 waves compute 4 KV timesteps from LDS[cur_buf]
    KV_STEP 0
    KV_STEP 256
    KV_STEP 512
    KV_STEP 768
    R4_V_XOR_B32_E32     18, 19, 18                 ; v18 ^= s19 (1024)

    ; Exit 4-token loop if no more full chunks remain
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .tail

    ; Commit prefetched K/V into LDS[next_buf] and synchronize
    R4_S_CMP_LT_U32      29, R_IMM(4)
    R4_S_CBRANCH_SCC0    .chunk4_bar
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      19, 20, 0
    R4_DS_STORE_B32      19, 21, 128
    R4_V_XOR_B32_E32     19, 19, 19                 ; v19 ^= s19 (1024)
    R4_S_WAIT_DSCNT      0
.chunk4_bar:
    R4_S_BARRIER
    R4_S_BRANCH          .chunk4_lp

    ; --- Tail: 0..3 remaining tokens loaded in one parallel batch (1 S_BARRIER) ---
.tail:
    R4_S_CMP_EQ_U32      22, R_IMM(0)               ; rem == 0?
    R4_S_CBRANCH_SCC1    .scale_m_and_store

    R4_S_CMP_LT_U32      29, 22                     ; wave_id < rem?
    R4_S_CBRANCH_SCC0    .tail_bar
    R4_GLOBAL_LOAD_U16   20, 16, 8, 0
    R4_GLOBAL_LOAD_U16   21, 16, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B32      19, 20, 0
    R4_DS_STORE_B32      19, 21, 128
    R4_S_WAIT_DSCNT      0
.tail_bar:
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     19, 256                    ; token stride in LDS = 256B
.tail_lp:
    KV_STEP 0
    R4_V_ADD_NC_U32_E32  18, 19, 18                 ; v18 += 256
    R4_S_SUB_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tail_lp

    ; Convert m_i from log2-score space back to natural score units (ABI-compatible with merge!)
.scale_m_and_store:
    R4_V_MUL_F32_E32     6, 25, 6                   ; m_nat = m_log2 * ln(2)

    ; --- Store partial record (o[64], m, l) to partials[q_idx, split_id] ---
.store_partial:
    R4_GLOBAL_STORE_B32  1, 4, 4, 0                 ; o[2*lane]
    R4_GLOBAL_STORE_B32  1, 5, 4, 4                 ; o[2*lane + 1]

    ; Lane 0 writes (m_i, l_i) at +0x100, +0x104 (v1 == 0 on lane 0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17               ; vcc = (lane_id == 0)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_STORE_B32  1, 6, 4, 256               ; m_i
    R4_GLOBAL_STORE_B32  1, 7, 4, 260               ; l_i
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
