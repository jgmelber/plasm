; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_causal_gqa.asm - RDNA4 (gfx1201) Causal Sliding-Window GQA
;
; 16 Q heads, 2 KV heads (ratio 8:1), head_dim = 128, sliding window W = 2048.
; For each block token tok in 0..B-1 and Q head h in 0..15 (kvh = h >> 3):
;   Attends to:
;     - Context ring slots: first .. ring_end - 1 (where first = max(ring_begin, ring_end + tok - 2047))
;     - Block KV rows:      0 .. tok (CAUSAL within block, matching config.is_causal = true!)
;   Writes att[tok, h, d] to out_f32 (if non-zero) and/or fused Q8_1 to out_q8 (if non-zero).
;
; Kernarg (64B):
;   +0x00: u64 out_f32    (float[B, 16, 128], optional 0)
;   +0x08: u64 out_q8     (Q8_1[B, 2048], optional 0)
;   +0x10: u64 Q          (float[B, 16, 128])
;   +0x18: u64 K_blk      (float[B, 2, 128])
;   +0x20: u64 V_blk      (float[B, 2, 128])
;   +0x28: u64 K_ring     (float[2048, 2, 128])
;   +0x30: u64 V_ring     (float[2048, 2, 128])
;   +0x38: u32 ring_begin (first valid position in ring)
;   +0x3C: u32 ring_end   (exclusive end position in ring; n_ctx = ring_end - first)
; Launch: block_x = 128, grid_x = (B * 16) * 128, lds_bytes = 16 (4 waves x 4B)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 64, 16, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok * 16 + h
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_f32, s[6:7]=out_q8, s[8:9]=Q, s[10:11]=K_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=V_blk, s[14:15]=K_ring, s[16:17]=V_ring, s18=ring_begin, s19=ring_end
    R4_S_WAIT_KMCNT      0

    ; tok = tgid >> 4, h = tgid & 15, kvh = h >> 3
    R4_S_LSHR_B32        20, 2, R_IMM(4)            ; s20 = tok
    R4_S_AND_B32         21, 2, R_IMM(15)           ; s21 = h
    R4_S_LSHR_B32        22, 21, R_IMM(3)           ; s22 = kvh (0 or 1)

    ; Load Q[tok, h, d] -> v2 (offset = tgid * 512 + d * 4)
    R4_S_LSHL_B32        23, 2, R_IMM(9)
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = d * 4
    R4_GLOBAL_LOAD_B32   2, 1, 8, 0                 ; v2 = q[d]
    R4_S_WAIT_LOADCNT    0

    ; Compute sliding window: first = max(ring_begin, ring_end + tok - 2047) (clamped >= 0, <= ring_end)
    R4_S_ADD_CO_U32      24, 19, 20                 ; ring_end + tok
    R4_S_MOV_B32_LIT     25, 2047
    R4_S_CMP_LT_U32      25, 24                     ; 2047 < ring_end + tok?
    R4_S_CBRANCH_SCC1    .win_sub
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_BRANCH          .win_max
.win_sub:
    R4_S_SUB_CO_U32      24, 24, 25
.win_max:
    R4_S_CMP_LT_U32      24, 18                     ; first < ring_begin?
    R4_S_CBRANCH_SCC0    .win_min
    R4_S_MOV_B32         24, 18
.win_min:
    R4_S_CMP_LT_U32      19, 24                     ; ring_end < first?
    R4_S_CBRANCH_SCC0    .win_done
    R4_S_MOV_B32         24, 19
.win_done:
    R4_S_SUB_CO_U32      25, 19, 24                 ; s25 = n_ctx = ring_end - first
    R4_S_ADD_CO_U32      26, 25, 20                 ; n_ctx + tok
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)           ; s26 = total_keys = n_ctx + tok + 1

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

    ; Online softmax state: v3 = m (-inf), v4 = l (0), v5 = acc[d] (0)
    R4_V_MOV_B32_LIT     3, 0xFF800000              ; -inf
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; l = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; acc = 0.0f

    ; Wave ID byte offset for 4-wave LDS reduction: v10 = (tid >> 5) * 4, v11 = tid & 31
    R4_V_LSHRREV_B32_E32 10, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_V_AND_B32_E32     11, R_IMM(31), 0

    R4_S_MOV_B32         27, R_IMM(0)               ; s27 = k_idx = 0
    R4_S_MOV_B32_LIT     28, 2047                   ; ring mask

.kv_loop:
    R4_S_CMP_LT_U32      27, 25                     ; k_idx < n_ctx?
    R4_S_CBRANCH_SCC0    .use_blk

    ; Ring slot = (first + k_idx) & 2047; byte off = slot << 10 (1024 bytes/slot for 2 KV heads)
    R4_S_ADD_CO_U32      29, 24, 27
    R4_S_AND_B32         29, 29, 28
    R4_S_LSHL_B32        29, 29, R_IMM(10)
    R4_S_ADD_CO_U32      30, 14, 29
    R4_S_ADD_CO_CI_U32   31, 15, R_IMM(0)
    R4_GLOBAL_LOAD_B32   6, 1, 30, 0                ; v6 = K_ring[slot, kvh, d]
    R4_S_ADD_CO_U32      30, 16, 29
    R4_S_ADD_CO_CI_U32   31, 17, R_IMM(0)
    R4_GLOBAL_LOAD_B32   7, 1, 30, 0                ; v7 = V_ring[slot, kvh, d]
    R4_S_BRANCH          .do_dot

.use_blk:
    ; Block row = k_idx - n_ctx; byte off = row << 10
    R4_S_SUB_CO_U32      29, 27, 25
    R4_S_LSHL_B32        29, 29, R_IMM(10)
    R4_S_ADD_CO_U32      30, 10, 29
    R4_S_ADD_CO_CI_U32   31, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B32   6, 1, 30, 0                ; v6 = K_blk[row, kvh, d]
    R4_S_ADD_CO_U32      30, 12, 29
    R4_S_ADD_CO_CI_U32   31, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B32   7, 1, 30, 0                ; v7 = V_blk[row, kvh, d]

.do_dot:
    R4_S_WAIT_LOADCNT    0

    ; Dot product q[d] * k[d] across 128 threads (4 waves)
    R4_V_MUL_F32_E32     8, R_VSRC(2), 6
    R4_V_ADD_F32_DPP     8, 8, 8, 0x00B1
    R4_V_ADD_F32_DPP     8, 8, 8, 0x004E
    R4_V_ADD_F32_DPP     8, 8, 8, 0x0164
    R4_V_ADD_F32_DPP     8, 8, 8, 0x0168
    R4_V_MOV_B32_E32     9, R_IMM(64)
    R4_DS_BPERMUTE_B32   12, 9, 8
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     8, R_VSRC(8), 12           ; wave sum

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_DS_STORE_B32      10, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_DS_LOAD_B32       8, 9, 0
    R4_DS_LOAD_B32       12, 9, 4
    R4_DS_LOAD_B32       13, 9, 8
    R4_DS_LOAD_B32       14, 9, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     8, R_VSRC(8), 12
    R4_V_ADD_F32_E32     13, R_VSRC(13), 14
    R4_V_ADD_F32_E32     8, R_VSRC(8), 13           ; v8 = dot(q, k)

    ; score = dot * (1/sqrt(128)) = dot * 0.08838835f (0x3DB504F3)
    R4_V_MUL_F32_LIT     8, 0x3DB504F3, 8

    ; Online softmax:
    ; m_new = max(m, score) -> v12
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(3), 8
    ; alpha = exp2((m - m_new) * log2(e)) -> v13
    R4_V_SUB_F32_E32     13, R_VSRC(3), 12
    R4_V_MUL_F32_LIT     13, 0x3FB8AA3B, 13
    R4_V_EXP_F32_E32     13, R_VSRC(13)
    ; p = exp2((score - m_new) * log2(e)) -> v14
    R4_V_SUB_F32_E32     14, R_VSRC(8), 12
    R4_V_MUL_F32_LIT     14, 0x3FB8AA3B, 14
    R4_V_EXP_F32_E32     14, R_VSRC(14)

    ; l = l * alpha + p
    R4_V_MUL_F32_E32     4, R_VSRC(4), 13
    R4_V_ADD_F32_E32     4, R_VSRC(4), 14
    ; acc = acc * alpha + p * v[d]
    R4_V_MUL_F32_E32     5, R_VSRC(5), 13
    R4_V_FMAC_F32_E32    5, R_VSRC(14), 7
    ; m = m_new
    R4_V_MOV_B32_E32     3, R_VSRC(12)

    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, 26
    R4_S_CBRANCH_SCC1    .kv_loop

    ; Normalize: out = acc / l
    R4_V_RCP_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 4            ; v5 = att[tok, h, d]

    ; Optional F32 store
    R4_S_OR_B32          29, 4, 5
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 5, 4, 0

.skip_f32:
    ; Optional fused Q8_1 store: gid = tgid * 128 + d
    R4_S_OR_B32          29, 6, 7
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_LSHL_B32        29, 2, R_IMM(7)            ; tgid * 128
    R4_V_ADD_NC_U32_E32  6, 29, 0                   ; v6 = gid
    WAVE32_QUANT_Q8_1    5, 6, 6, 8, 20

.done:
    R4_S_ENDPGM
