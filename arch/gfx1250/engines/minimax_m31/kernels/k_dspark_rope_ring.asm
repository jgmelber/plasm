; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dspark_rope_ring.asm - DSpark Gemma QK-Norm + Partial NeoX RoPE + Ring KV
;
; Performs per-head Gemma RMSNorm (eps = 1e-6, scale = 1 + w) and partial NeoX
; RoPE (rotary_dim = 64, dims [0..31] paired with [32..63]; dims [64..127] pass
; through unchanged) for DSpark context KV ring updates and query Q/K/V prep.
;
; Two modes (selected by kernarg flags):
;   flags == 0 (Context KV update into 4096-slot ring buffer):
;     - Processes n_kv heads per row (M = T_new accepted rows).
;     - Normalizes + RoPEs k_in[r, h, 0..127] -> k_ring[pos & ring_mask, h, 0..127]
;     - Copies v_in[r, h, 0..127]             -> v_ring[pos & ring_mask, h, 0..127]
;   flags == 1 (Query Q + K prep, non-ring):
;     - Processes (n_q + n_kv) heads per row (M = 7 query rows):
;         h < n_q:   Gemma RMSNorm(q_norm_w) + RoPE(q_in[r, h]) -> q_out[r, h]
;         h >= n_q:  Gemma RMSNorm(k_norm_w) + RoPE(k_in[r, h-n_q]) -> k_out[r, h-n_q]
;
; Kernarg (96 B):
;   +0x00: u64 q_out_ptr      (BF16 [M, n_q, 128]; unused if flags == 0)
;   +0x08: u64 k_out_ptr      (BF16 [ring_size or M, n_kv, 128])
;   +0x10: u64 v_out_ptr      (BF16 [ring_size, n_kv, 128]; unused if flags == 1)
;   +0x18: u64 q_in_ptr       (BF16 [M, n_q, 128]; unused if flags == 0)
;   +0x20: u64 k_in_ptr       (BF16 [M, n_kv, 128])
;   +0x28: u64 v_in_ptr       (BF16 [M, n_kv, 128]; unused if flags == 1)
;   +0x30: u64 q_norm_w_ptr   (BF16 [128]; unused if flags == 0)
;   +0x38: u64 k_norm_w_ptr   (BF16 [128])
;   +0x40: u64 cos_tab_ptr    (FP32 [max_pos, 32])
;   +0x48: u64 sin_tab_ptr    (FP32 [max_pos, 32])
;   +0x50: u64 pos_ptr        (u32  [M], absolute token positions)
;   +0x58: u32 M              (rows, >= 1)
;   +0x5C: u32 n_q            (Q heads/rank, e.g. 16; ignored if flags == 0)
;   +0x60: u32 n_kv           (KV heads/rank, e.g. 1)
;   +0x64: u32 ring_mask      (ring_size - 1, e.g. 4095 for 4096-slot ring)
;   +0x68: u32 flags          (0 = ctx KV ring update, 1 = query Q+K prep)
;   +0x6C: u32 reserved
;
; Launch: block_x = 32 (1 wave = 32 lanes x 4 dims = 128 dims/head),
;   grid_x = M * total_heads * 32, lds_bytes = 0, vgprs = 32
;   where total_heads = n_kv (flags==0) or n_q + n_kv (flags==1).
; ============================================================================
bits 64
%include "dspark_common.inc"

GFX1250_KERNEL_DESC 256, 112, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    ; Load kernargs (112 B = 3x B256 + 1x B128 -> s[4..31]):
    ;   s[4:5]=q_out, s[6:7]=k_out, s[8:9]=v_out, s[10:11]=q_in
    ;   s[12:13]=k_in, s[14:15]=v_in, s[16:17]=q_norm_w, s[18:19]=k_norm_w
    ;   s[20:21]=cos_tab, s[22:23]=sin_tab, s[24:25]=pos_ptr
    ;   s26=M, s27=n_q, s28=n_kv, s29=ring_mask, s30=flags
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_LOAD_B128       28, 0, 96
    R4_S_WAIT_KMCNT      0

    ; total_heads (s32) = (flags == 0) ? n_kv : (n_q + n_kv)
    R4_S_MOV_B32         32, 28
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .have_th
    R4_S_ADD_CO_U32      32, 27, 28
.have_th:

    ; tgid -> s33 = row, s34 = head_idx
    DSPARK_UDIV_MOD         2, 32, 33, 34, 35, 1, 2
    R4_S_CMP_LT_U32      33, 26
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Load pos = pos_ptr[row] (s35)
    R4_S_LSHL_B32        36, 33, R_IMM(2)
    R4_V_MOV_B32_E32     1, 36
    R4_GLOBAL_LOAD_B32   2, 1, 24, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 35, 2                    ; s35 = pos
%ifdef MM_T4_PAGED
    ; Skip padded/inactive rows (pos == 0xFFFFFFFF) before reading cos/sin or writing rings
    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC0    .t4_pos_ok
    R4_S_ENDPGM
.t4_pos_ok:
%endif

    ; Load cos (v20) and sin (v21) for lane L in 0..31 at cos_tab[pos, L]
    ; Offset = (u64)pos * 128 + L * 4
    R4_S_MOV_B32_LIT     52, 128
    DSPARK_ADD_MUL_U64      20, 35, 52, 36, 37
    DSPARK_ADD_MUL_U64      22, 35, 52, 36, 37
    R4_S_MOV_B32_LIT     52, 256                    ; 256 B per 128-dim BF16 head
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = L * 4 (FP32 byte offset)
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; v2 = L * 2 (BF16 byte offset)
    R4_GLOBAL_LOAD_B32   20, 1, 20, 0               ; v20 = cos[pos, L]
    R4_GLOBAL_LOAD_B32   21, 1, 22, 0               ; v21 = sin[pos, L]

    ; Select source ptr (s[40:41]), dest ptr (s[42:43]), norm_w ptr (s[44:45])
    ; Lane L holds 4 strided dims: d0=L, d1=L+32, d2=L+64, d3=L+96!
    ; (This pairs d0=L with d1=L+32 directly in the same lane -> ZERO shuffle for NeoX RoPE!)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_query

    ; --- Mode 0: Context KV ring update ---
%ifdef MM_T4_PAGED
    ; T4 multi-sequence ring scatter:
    ;   s[4:5] (q_out_ptr) = u32 *row_seq_slot (0xFFFFFFFF -> skip)
    ;   s[6:7] (k_out_ptr) = u64 *k_ring_table (k_ring_table[seq_slot])
    ;   s[8:9] (v_out_ptr) = u64 *v_ring_table (v_ring_table[seq_slot])
    R4_S_LSHL_B32        36, 33, R_IMM(2)
    R4_S_ADD_CO_U32      36, 4, 36
    R4_S_ADD_CO_CI_U32   37, 5, R_IMM(0)
    R4_S_LOAD_B32        38, 36, 0                  ; s38 = seq_slot
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      38, R_NEG(1)
    R4_S_CBRANCH_SCC0    .t4_slot_ok
    R4_S_ENDPGM
.t4_slot_ok:
    R4_S_LSHL_B32        38, 38, R_IMM(3)           ; seq_slot * 8
    R4_S_ADD_CO_U32      36, 6, 38
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)
    R4_S_ADD_CO_U32      40, 8, 38
    R4_S_ADD_CO_CI_U32   41, 9, R_IMM(0)
    R4_S_LOAD_B64        6, 36, 0                   ; s[6:7] = k_ring_table[seq_slot]
    R4_S_LOAD_B64        8, 40, 0                   ; s[8:9] = v_ring_table[seq_slot]
    R4_S_WAIT_KMCNT      0
%else
    ; Guard against multi-writer race on the same ring slot when M > ring_size (ring_mask + 1):
    ; only the newest ring_size rows (row >= M - ring_size) write to the ring buffer.
    R4_S_ADD_CO_U32      36, 29, R_IMM(1)           ; s36 = ring_size = ring_mask + 1
    R4_S_CMP_LT_U32      36, 26                     ; ring_size < M?
    R4_S_CBRANCH_SCC0    .ring_writer_ok
    R4_S_SUB_CO_U32      36, 26, 36                 ; s36 = first_keep_row = M - ring_size
    R4_S_CMP_GE_U32      33, 36                     ; row >= first_keep_row?
    R4_S_CBRANCH_SCC1    .ring_writer_ok
    R4_S_ENDPGM
.ring_writer_ok:
%endif
    ; src_idx = row * n_kv + head_idx; dst_slot = (pos & ring_mask) * n_kv + head_idx
    R4_S_MUL_I32         36, 33, 28
    R4_S_ADD_CO_U32      36, 36, 34                 ; s36 = src head linear idx
    R4_S_AND_B32         37, 35, 29                 ; s37 = pos & ring_mask
    R4_S_MUL_I32         37, 37, 28
    R4_S_ADD_CO_U32      37, 37, 34                 ; s37 = dst ring head linear idx

    ; Copy V[src_idx] -> V_ring[dst_slot] (4 BF16 per lane: d=L, L+32, L+64, L+96)
    R4_S_MOV_B32         40, 14
    R4_S_MOV_B32         41, 15
    DSPARK_ADD_MUL_U64      40, 36, 52, 38, 39
    R4_S_MOV_B32         42, 8
    R4_S_MOV_B32         43, 9
    DSPARK_ADD_MUL_U64      42, 37, 52, 38, 39
    R4_GLOBAL_LOAD_U16   12, 2, 40, 0
    R4_GLOBAL_LOAD_U16   13, 2, 40, 64
    R4_GLOBAL_LOAD_U16   14, 2, 40, 128
    R4_GLOBAL_LOAD_U16   15, 2, 40, 192
    R4_S_WAIT_LOADCNT    0
    dd 0xee064000 | 42, (12 << 23), (0   << 8) | 2
    dd 0xee064000 | 42, (13 << 23), (64  << 8) | 2
    dd 0xee064000 | 42, (14 << 23), (128 << 8) | 2
    dd 0xee064000 | 42, (15 << 23), (192 << 8) | 2

    ; Set up K src/dst/norm_w for shared norm+RoPE path
    R4_S_MOV_B32         40, 12
    R4_S_MOV_B32         41, 13
    DSPARK_ADD_MUL_U64      40, 36, 52, 38, 39
    R4_S_MOV_B32         42, 6
    R4_S_MOV_B32         43, 7
    DSPARK_ADD_MUL_U64      42, 37, 52, 38, 39
    R4_S_MOV_B32         44, 18
    R4_S_MOV_B32         45, 19
    R4_S_BRANCH          .do_norm_rope

.mode_query:
    ; --- Mode 1: Query Q (head < n_q) or Query K (head >= n_q) ---
    R4_S_CMP_LT_U32      34, 27
    R4_S_CBRANCH_SCC0    .mode_query_k

    ; Query Q: linear idx = row * n_q + head_idx
    R4_S_MUL_I32         36, 33, 27
    R4_S_ADD_CO_U32      36, 36, 34
    R4_S_MOV_B32         40, 10
    R4_S_MOV_B32         41, 11
    DSPARK_ADD_MUL_U64      40, 36, 52, 38, 39
    R4_S_MOV_B32         42, 4
    R4_S_MOV_B32         43, 5
    DSPARK_ADD_MUL_U64      42, 36, 52, 38, 39
    R4_S_MOV_B32         44, 16
    R4_S_MOV_B32         45, 17
    R4_S_BRANCH          .do_norm_rope

.mode_query_k:
    ; Query K: kv_h = head_idx - n_q; linear idx = row * n_kv + kv_h
    R4_S_SUB_CO_U32      34, 34, 27
    R4_S_MUL_I32         36, 33, 28
    R4_S_ADD_CO_U32      36, 36, 34
    R4_S_MOV_B32         40, 12
    R4_S_MOV_B32         41, 13
    DSPARK_ADD_MUL_U64      40, 36, 52, 38, 39
    R4_S_MOV_B32         42, 6
    R4_S_MOV_B32         43, 7
    DSPARK_ADD_MUL_U64      42, 36, 52, 38, 39
    R4_S_MOV_B32         44, 18
    R4_S_MOV_B32         45, 19

.do_norm_rope:
    ; Load 4 BF16 elements (d = L, L+32, L+64, L+96) and 4 norm weights
    BF16_LOAD1           4, 2, 40, 0
    BF16_LOAD1           5, 2, 40, 64
    BF16_LOAD1           6, 2, 40, 128
    BF16_LOAD1           7, 2, 40, 192
    BF16_LOAD1           8, 2, 44, 0
    BF16_LOAD1           9, 2, 44, 64
    BF16_LOAD1           10, 2, 44, 128
    BF16_LOAD1           11, 2, 44, 192
    R4_S_WAIT_LOADCNT    0

    ; Widen all 8 BF16 -> FP32
    %assign r 4
    %rep 8
        BF16_WIDEN1      r
        %assign r r+1
    %endrep

    ; Sum of squares across 4 dims per lane
    R4_V_MUL_F32_E32     16, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    16, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    16, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    16, R_VSRC(7), 7

    ; Wave32 reduction via R4_WAVE32_SUM_F32
    R4_WAVE32_SUM_F32    16, 17
    R4_V_READFIRSTLANE_B32 46, 16
    R4_V_MOV_B32_E32     16, 46                     ; v16 = sum_sq (128 dims)

    ; inv_rms = rsqrt(sum_sq * (1/128) + 1e-6)
    R4_S_MOV_B32_LIT     48, 0x3C000000             ; 1/128 = 0.0078125f
    R4_S_MOV_B32_LIT     49, 0x358637BD             ; eps = 1e-6f
    R4_V_MUL_F32_E32     16, 48, 16
    R4_V_ADD_F32_E32     16, 49, 16
    R4_V_RSQ_F32_E32     16, R_VSRC(16)             ; v16 = inv_rms

    ; Apply Gemma RMSNorm: x_norm[i] = x[i] * inv_rms * (1.0 + w[i])
    R4_S_MOV_B32_LIT     50, 0x3F800000             ; 1.0f
    %assign i 0
    %rep 4
        R4_V_ADD_F32_E32 (8+i), 50, (8+i)           ; 1 + w[i]
        R4_V_MUL_F32_E32 (4+i), R_VSRC(4+i), 16     ; x[i] * inv_rms
        R4_V_MUL_F32_E32 (4+i), R_VSRC(4+i), (8+i)  ; * (1 + w[i])
        %assign i i+1
    %endrep

    ; Partial NeoX RoPE on first 64 dims (v4 = d=L, v5 = d=L+32):
    ;   out0 = v4 * cos - v5 * sin
    ;   out1 = v5 * cos + v4 * sin
    ; Dims [64..127] (v6, v7) are unchanged!
    R4_V_MUL_F32_E32     22, R_VSRC(4), 20          ; v4 * cos
    R4_V_MUL_F32_E32     23, R_VSRC(5), 21          ; v5 * sin
    R4_V_SUB_F32_E32     24, R_VSRC(22), 23         ; out0 = v4*cos - v5*sin

    R4_V_MUL_F32_E32     22, R_VSRC(5), 20          ; v5 * cos
    R4_V_FMAC_F32_E32    22, R_VSRC(4), 21          ; out1 = v5*cos + v4*sin

    ; Store all 4 outputs as BF16
    BF16_STORE1          2, 24, 42, 0
    BF16_STORE1          2, 22, 42, 64
    BF16_STORE1          2, 6,  42, 128
    BF16_STORE1          2, 7,  42, 192
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
