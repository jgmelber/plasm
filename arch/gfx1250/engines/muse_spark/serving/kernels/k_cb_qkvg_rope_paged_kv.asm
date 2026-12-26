; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_qkvg_rope_paged_kv.asm
; Single-Dispatch Ragged Continuous-Batching QKVG Split + Per-Head QK-Norm
; + Per-Token RoPE/NoPE + Direct BF16 Paged KV Pool Scatter!
; 8-Wave32/Token (block_x=256, 1 WG = 1 token -> 36x fewer WGs: 18432 -> 512!)
; Precomputes RoPE cos/sin ONCE per wave instead of 18x per token!
; 100% bit-exact with previous 1-wave/head version. Zero LDS, zero barriers!
;
; Kernarg (80B):
; +0x00: u64 qkvg_in (f32[M, 2*n_q + 2*n_kv, 64])
; +0x08: u64 q_out (f32[M, n_q, 64])
; +0x10: u64 attn_gate_out (f32[M, n_q, 64])
; +0x18: u64 k_pool (bf16[N_pages, 16, n_kv, 64])
; +0x20: u64 v_pool (bf16[N_pages, 16, n_kv, 64])
; +0x28: u64 tok_meta_ptr (u64[M]: lo32 = seq_pos, hi32 = req_slot)
; +0x30: u64 block_table_ptr (u32[MAX_REQS, max_pages_req])
; +0x38: u32 M (1..2048)
; +0x3C: u32 n_q (16 in TP8)
; +0x40: u32 n_kv (2 in TP8)
; +0x44: u32 is_full_attn (0 = SWA + RoPE, 1 = Full + NoPE)
; +0x48: u32 max_pages_req (block_table row stride)
; +0x4C: f32 qk_scale (0x40AF230E = 5.4730065f)
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 80, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         25, S_TTMP9                ; s25 = tok (0..M-1)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 1                    ; s26 = wave_id (0..7) = starting head_idx
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane (0..31)

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=qkvg, s[6:7]=q_out, s[8:9]=gate_out, s[10:11]=k_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=v_pool, s[14:15]=tok_meta, s[16:17]=block_table, s18=M, s19=n_q
    R4_S_LOAD_B128       20, 0, 64                  ; s20=n_kv, s21=is_full, s22=max_pages_req, s23=qk_scale
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      25, 18
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; total_heads = 2 * n_q + 2 * n_kv (36 in TP8) -> s24
    R4_S_ADD_CO_U32      24, 19, 20
    R4_S_LSHL_B32        24, 24, R_IMM(1)

    ; Precompute head threshold constants:
    ; s28 = n_q + 2*n_kv (AttnGate start)
    ; s29 = n_q + n_kv (V start)
    R4_S_LSHL_B32        28, 20, R_IMM(1)
    R4_S_ADD_CO_U32      28, 19, 28
    R4_S_ADD_CO_U32      29, 19, 20

    ; Load tok_meta[tok]: s30 = seq_pos, s31 = req_slot
    R4_S_LSHL_B32        27, 25, R_IMM(3)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B64        30, 14, 0
    R4_S_WAIT_KMCNT      0

    ; Advance qkvg_in, q_out, attn_gate_out to tok base ONCE!
    R4_S_MUL_I32         27, 25, 24                 ; tok * total_heads
    R4_S_LSHL_B32        27, 27, R_IMM(8)           ; * 256
    R4_S_ADD_CO_U32      4, 4, 27
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MUL_I32         27, 25, 19                 ; tok * n_q
    R4_S_LSHL_B32        27, 27, R_IMM(8)           ; * 256
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 27
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Precompute phys_page ONCE -> s36 (0xFFFFFFFF if RADIX_NULL)
    R4_S_LSHR_B32        34, 30, R_IMM(4)           ; logical_page
    R4_S_MUL_I32         35, 31, 22                 ; req_slot * max_pages_req
    R4_S_ADD_CO_U32      35, 35, 34
    R4_S_LSHL_B32        35, 35, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 35
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        36, 16, 0                  ; s36 = phys_page
    R4_S_WAIT_KMCNT      0

    ; Precompute RoPE cos (v14) & sin (v15) ONCE if is_full_attn == 0!
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_rope_pre
    R4_V_CVT_F32_U32_E32 12, R_VSRC(0)
    R4_V_MUL_F32_LIT     12, 0xBF1773DA, 12         ; -log2(500000)/32
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; inv_freq
    R4_V_CVT_F32_U32_E32 13, 30                     ; (float)seq_pos
    R4_V_MUL_F32_E32     13, R_VSRC(13), 12
    R4_V_MUL_F32_E32     13, R_INV2PI, 13
    R4_V_COS_F32_E32     14, R_VSRC(13)             ; v14 = cos
    R4_V_SIN_F32_E32     15, R_VSRC(13)             ; v15 = sin
.no_rope_pre:

    ; Precompute lane offsets & BF16 constants
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4 (0..124)
    R4_S_MOV_B32_LIT     37, 0x00007FFF
    R4_S_MOV_B32_LIT     38, 0xFFFF0000
    R4_S_MOV_B32_LIT     39, 0x0000FFFF

    ; Loop head_idx = s26 (wave_id, wave_id+8, ...) while head_idx < total_heads (s24)
.head_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .head_do
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.head_do:
    ; Load (x0, x1) from qkvg_in + head_idx * 256
    R4_S_LSHL_B32        27, 26, R_IMM(8)
    R4_S_ADD_CO_U32      40, 4, 27
    R4_S_ADD_CO_CI_U32   41, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   2, 1, 40, 0
    R4_GLOBAL_LOAD_B32   3, 1, 40, 128
    R4_S_WAIT_LOADCNT    0

    ; Check if AttnGate head: head_idx >= s28 (n_q + 2*n_kv)
    R4_S_CMP_GE_U32      26, 28
    R4_S_CBRANCH_SCC0    .not_gate

    R4_S_SUB_CO_U32      33, 26, 28
    R4_S_LSHL_B32        33, 33, R_IMM(8)
    R4_S_ADD_CO_U32      42, 8, 33
    R4_S_ADD_CO_CI_U32   43, 9, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 42, 0
    R4_GLOBAL_STORE_B32  1, 3, 42, 128
    R4_S_BRANCH          .head_next

.not_gate:
    ; Check if V head: head_idx >= s29 (n_q + n_kv)
    R4_S_CMP_GE_U32      26, 29
    R4_S_CBRANCH_SCC1    .store_v

    ; Q or K head: per-head weightless RMSNorm (head_dim=64, eps=1e-5)
    R4_V_MUL_F32_E32     4, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    4, R_VSRC(3), 3
    R4_WAVE32_SUM_F32    4, 5
    R4_V_READFIRSTLANE_B32 32, 4
    R4_V_MOV_B32_E32     4, 32
    R4_V_MUL_F32_LIT     4, 0x3C800000, 4
    R4_V_ADD_F32_LIT     4, 0x3727C5AC, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4

    ; Apply precomputed RoPE (v14=cos, v15=sin) if is_full_attn == 0
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rope_done

    R4_V_MUL_F32_E32     8, R_VSRC(2), 14
    R4_V_MUL_F32_E32     9, R_VSRC(3), 15
    R4_V_SUB_F32_E32     8, R_VSRC(8), 9

    R4_V_MUL_F32_E32     9, R_VSRC(2), 15
    R4_V_FMAC_F32_E32    9, R_VSRC(3), 14

    R4_V_MOV_B32_E32     2, R_VSRC(8)
    R4_V_MOV_B32_E32     3, R_VSRC(9)

.rope_done:
    ; Dispatch Q vs K
    R4_S_CMP_LT_U32      26, 19
    R4_S_CBRANCH_SCC0    .store_k

    ; Q head: scale by qk_scale & store F32 -> q_out[head_idx * 256]
    R4_V_MUL_F32_E32     2, 23, 2
    R4_V_MUL_F32_E32     3, 23, 3
    R4_S_LSHL_B32        33, 26, R_IMM(8)
    R4_S_ADD_CO_U32      42, 6, 33
    R4_S_ADD_CO_CI_U32   43, 7, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 42, 0
    R4_GLOBAL_STORE_B32  1, 3, 42, 128
    R4_S_BRANCH          .head_next

.store_k:
    R4_S_SUB_CO_U32      33, 26, 19                 ; kv_h
    R4_S_MOV_B32         42, 10                     ; k_pool
    R4_S_MOV_B32         43, 11
    R4_S_BRANCH          .store_kv

.store_v:
    R4_S_SUB_CO_U32      33, 26, 29                 ; kv_h
    R4_S_MOV_B32         42, 12                     ; v_pool
    R4_S_MOV_B32         43, 13

.store_kv:
    ; Guard RADIX_NULL
    R4_S_MOV_B32_LIT     34, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      36, 34
    R4_S_CBRANCH_SCC1    .head_next

    ; dst byte offset = (((phys_page << 4) + (seq_pos & 15)) * n_kv + kv_h) * 128
    R4_S_LSHL_B32        34, 36, R_IMM(4)
    R4_S_AND_B32         35, 30, R_IMM(15)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_MUL_I32         34, 34, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(7)
    R4_S_ADD_CO_U32      42, 42, 34
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    ; RNE F32 -> BF16 pack
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 2
    R4_V_AND_B32_E32     4, R_IMM(1), 4
    R4_V_ADD_NC_U32_E32  2, 37, 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(4), 2
    R4_V_LSHRREV_B32_E32 2, R_IMM(16), 2

    R4_V_LSHRREV_B32_E32 5, R_IMM(16), 3
    R4_V_AND_B32_E32     5, R_IMM(1), 5
    R4_V_ADD_NC_U32_E32  3, 37, 3
    R4_V_ADD_NC_U32_E32  3, R_VSRC(5), 3
    R4_V_AND_B32_E32     3, 38, 3

    R4_V_OR_B32_E32      4, R_VSRC(2), 3

    R4_V_AND_B32_E32     6, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 6
    R4_V_OR_B32_E32      7, R_IMM(4), 6

    R4_DS_BPERMUTE_B32   8, 6, 4
    R4_DS_BPERMUTE_B32   9, 7, 4
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     10, R_IMM(16), 0
    R4_V_LSHRREV_B32_E32 8, R_VSRC(10), 8
    R4_V_LSHRREV_B32_E32 9, R_VSRC(10), 9
    R4_V_AND_B32_E32     8, 39, 8
    R4_V_LSHLREV_B32_E32 9, R_IMM(16), 9
    R4_V_OR_B32_E32      8, R_VSRC(8), 9

    R4_GLOBAL_STORE_B32  1, 8, 42, 0

.head_next:
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_BRANCH          .head_lp
