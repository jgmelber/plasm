; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_lmhead_q4_0_b4_r128.asm - RDNA4 (gfx1201) Chunked R=128
; Q4_0 x Q8_1 LM Head (B=4 tokens, K=2048) + Fused Local Argmax
;
; 1 WG (block_x=64, 2 Wave32s) processes 128 output rows:
;   - 64 lanes x 1 Q4_0 block (32 elems) = ALL K=2048 elems, ZERO K-loop!
;   - Preloads all 4 tokens' Q8_1 blocks ONCE into VGPRs (b64 + 2x b128 / tok)
;   - Software-pipelined row r+1 global_load_u16 + global_load_b128 behind
;     row r's Wave32 DPP reduction + LDS staging (ZERO barriers inside loop!)
;   - 1 barrier after 128 rows -> parallel 64-lane argmax -> lane 0 writes
;     partials_val[t * n_chunks + tgid] & partials_idx[t * n_chunks + tgid]
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[4 * n_chunks], stride n_chunks*4)
;   +0x08: u64 partials_idx  (u32[4 * n_chunks], stride n_chunks*4)
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048 = 64 Q4_0 blocks/row)
;   +0x18: u64 x_q8_1_base   (4 tokens, each 64*40=2560B, stride x_stride)
;   +0x20: u32 M             (vocab size, e.g. 248320)
;   +0x24: u32 n_chunks      (ceil(M / 128), e.g. 1940)
;   +0x28: u32 x_stride      (byte stride between tokens in x_q8_1_base)
;   +0x2C: u32 reserved
;
; Launch: block_x = 64, grid_x = n_chunks * 64, lds_bytes = 4096
; VGPRs: 56 (v0..v55)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 4096, 56, 0, 0x80
times (256 - 64) db 0

; Interleaved 4-token DP4A + FMA + scale across v12..v15 (hides 4-cycle DOT4 latency!)
; Uses v3 = d_w (f32), v4..v7 = q_lo[0..3], v8..v11 = q_hi[0..3]
; Token 0: dx=v16, neg8_sx=v17, qx_lo=v18..v21, qx_hi=v22..v25
; Token 1: dx=v26, neg8_sx=v27, qx_lo=v28..v31, qx_hi=v32..v35
; Token 2: dx=v36, neg8_sx=v37, qx_lo=v38..v41, qx_hi=v42..v45
; Token 3: dx=v46, neg8_sx=v47, qx_lo=v48..v51, qx_hi=v52..v55
%macro Q4_B4_ALL4_INTERLEAVED 0
    R4_V_DOT4_I32_I8     12, R_VSRC(4),  R_VSRC(18), R_IMM(0)
    R4_V_DOT4_I32_I8     13, R_VSRC(4),  R_VSRC(28), R_IMM(0)
    R4_V_DOT4_I32_I8     14, R_VSRC(4),  R_VSRC(38), R_IMM(0)
    R4_V_DOT4_I32_I8     15, R_VSRC(4),  R_VSRC(48), R_IMM(0)

    R4_V_DOT4_I32_I8     12, R_VSRC(5),  R_VSRC(19), R_VSRC(12)
    R4_V_DOT4_I32_I8     13, R_VSRC(5),  R_VSRC(29), R_VSRC(13)
    R4_V_DOT4_I32_I8     14, R_VSRC(5),  R_VSRC(39), R_VSRC(14)
    R4_V_DOT4_I32_I8     15, R_VSRC(5),  R_VSRC(49), R_VSRC(15)

    R4_V_DOT4_I32_I8     12, R_VSRC(6),  R_VSRC(20), R_VSRC(12)
    R4_V_DOT4_I32_I8     13, R_VSRC(6),  R_VSRC(30), R_VSRC(13)
    R4_V_DOT4_I32_I8     14, R_VSRC(6),  R_VSRC(40), R_VSRC(14)
    R4_V_DOT4_I32_I8     15, R_VSRC(6),  R_VSRC(50), R_VSRC(15)

    R4_V_DOT4_I32_I8     12, R_VSRC(7),  R_VSRC(21), R_VSRC(12)
    R4_V_DOT4_I32_I8     13, R_VSRC(7),  R_VSRC(31), R_VSRC(13)
    R4_V_DOT4_I32_I8     14, R_VSRC(7),  R_VSRC(41), R_VSRC(14)
    R4_V_DOT4_I32_I8     15, R_VSRC(7),  R_VSRC(51), R_VSRC(15)

    R4_V_DOT4_I32_I8     12, R_VSRC(8),  R_VSRC(22), R_VSRC(12)
    R4_V_DOT4_I32_I8     13, R_VSRC(8),  R_VSRC(32), R_VSRC(13)
    R4_V_DOT4_I32_I8     14, R_VSRC(8),  R_VSRC(42), R_VSRC(14)
    R4_V_DOT4_I32_I8     15, R_VSRC(8),  R_VSRC(52), R_VSRC(15)

    R4_V_DOT4_I32_I8     12, R_VSRC(9),  R_VSRC(23), R_VSRC(12)
    R4_V_DOT4_I32_I8     13, R_VSRC(9),  R_VSRC(33), R_VSRC(13)
    R4_V_DOT4_I32_I8     14, R_VSRC(9),  R_VSRC(43), R_VSRC(14)
    R4_V_DOT4_I32_I8     15, R_VSRC(9),  R_VSRC(53), R_VSRC(15)

    R4_V_DOT4_I32_I8     12, R_VSRC(10), R_VSRC(24), R_VSRC(12)
    R4_V_DOT4_I32_I8     13, R_VSRC(10), R_VSRC(34), R_VSRC(13)
    R4_V_DOT4_I32_I8     14, R_VSRC(10), R_VSRC(44), R_VSRC(14)
    R4_V_DOT4_I32_I8     15, R_VSRC(10), R_VSRC(54), R_VSRC(15)

    R4_V_DOT4_I32_I8     12, R_VSRC(11), R_VSRC(25), R_VSRC(12)
    R4_V_DOT4_I32_I8     13, R_VSRC(11), R_VSRC(35), R_VSRC(13)
    R4_V_DOT4_I32_I8     14, R_VSRC(11), R_VSRC(45), R_VSRC(14)
    R4_V_DOT4_I32_I8     15, R_VSRC(11), R_VSRC(55), R_VSRC(15)

    R4_V_CVT_F32_I32_E32 12, R_VSRC(12)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_CVT_F32_I32_E32 14, R_VSRC(14)
    R4_V_CVT_F32_I32_E32 15, R_VSRC(15)

    R4_V_FMA_F32         12, R_VSRC(12), R_VSRC(16), R_VSRC(17)
    R4_V_FMA_F32         13, R_VSRC(13), R_VSRC(26), R_VSRC(27)
    R4_V_FMA_F32         14, R_VSRC(14), R_VSRC(36), R_VSRC(37)
    R4_V_FMA_F32         15, R_VSRC(15), R_VSRC(46), R_VSRC(47)

    R4_V_MUL_F32_E32     12, R_VSRC(3),  12
    R4_V_MUL_F32_E32     13, R_VSRC(3),  13
    R4_V_MUL_F32_E32     14, R_VSRC(3),  14
    R4_V_MUL_F32_E32     15, R_VSRC(3),  15
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (chunk id)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W, s[10:11]=x0
    R4_S_LOAD_B128       12, 0, 32                  ; s12=M, s13=n_chunks, s14=x_stride, s15=res
    R4_S_WAIT_KMCNT      0

    ; --- Compute row_base = tgid * 128, n_rows = min(M - row_base, 128) ---
    R4_S_LSHL_B32        16, 2, R_IMM(7)            ; s16 = row_base = tgid * 128
    R4_S_CMP_GE_U32      16, 12                     ; if row_base >= M: exit
    R4_S_CBRANCH_SCC1    .done

    R4_S_SUB_CO_U32      17, 12, 16                 ; s17 = M - row_base
    R4_S_MOV_B32_LIT     18, 128
    R4_S_CMP_LT_U32      17, 18                     ; if (M - row_base) < 128 keep s17
    R4_S_CBRANCH_SCC1    .nrows_ok
    R4_S_MOV_B32         17, 18                     ; s17 = 128
.nrows_ok:

    ; --- Advance W_q4_0 pointer to row_base * 1152 ---
    R4_S_MOV_B32_LIT     20, 1152                   ; Q4_0 row stride (64 * 18)
    R4_S_MUL_I32         21, 16, 20                 ; byte offset = row_base * 1152
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; --- Compute x_q8_1 pointers for tokens 1, 2, 3 ---
    R4_S_ADD_CO_U32      22, 10, 14
    R4_S_ADD_CO_CI_U32   23, 11, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 14
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 14
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)

    ; --- Lane offsets ---
    ; v0 = tid (0..63)
    ; v1 = w_off = tid * 18
    ; v2 = lds_wave_base = (tid >> 5) * 2048
    ; v3 = x_off = tid * 40 (temp for preload)
    R4_V_MUL_LO_U32      1, R_VSRC(0), R_IMM(18)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(11), 2            ; (tid >> 5) << 11 = 0 or 2048
    R4_V_MUL_LO_U32      3, R_VSRC(0), R_IMM(40)

    ; --- Preload ALL 4 tokens' Q8_1 blocks ONCE into v16..v55 ---
    ; Token 0 -> v16..v25
    R4_GLOBAL_LOAD_B64   16, 3, 10, 0               ; dx0, sx0
    R4_GLOBAL_LOAD_B128  18, 3, 10, 8               ; qx0_lo[0..3]
    R4_GLOBAL_LOAD_B128  22, 3, 10, 24              ; qx0_hi[0..3]
    ; Token 1 -> v26..v35
    R4_GLOBAL_LOAD_B64   26, 3, 22, 0               ; dx1, sx1
    R4_GLOBAL_LOAD_B128  28, 3, 22, 8               ; qx1_lo[0..3]
    R4_GLOBAL_LOAD_B128  32, 3, 22, 24              ; qx1_hi[0..3]
    ; Token 2 -> v36..v45
    R4_GLOBAL_LOAD_B64   36, 3, 24, 0               ; dx2, sx2
    R4_GLOBAL_LOAD_B128  38, 3, 24, 8               ; qx2_lo[0..3]
    R4_GLOBAL_LOAD_B128  42, 3, 24, 24              ; qx2_hi[0..3]
    ; Token 3 -> v46..v55
    R4_GLOBAL_LOAD_B64   46, 3, 26, 0               ; dx3, sx3
    R4_GLOBAL_LOAD_B128  48, 3, 26, 8               ; qx3_lo[0..3]
    R4_GLOBAL_LOAD_B128  52, 3, 26, 24              ; qx3_hi[0..3]

    ; --- Issue row 0 Q4_0 weight loads while waiting for x_q8_1 ---
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0                 ; d_w (f16)
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2                 ; qs[0..3]
    R4_S_WAIT_LOADCNT    0

    ; Pre-multiply sx[0..3] by -8.0f (0xC1000000) ONCE!
    R4_V_MUL_F32_LIT     17, 0xC1000000, 17
    R4_V_MUL_F32_LIT     27, 0xC1000000, 27
    R4_V_MUL_F32_LIT     37, 0xC1000000, 37
    R4_V_MUL_F32_LIT     47, 0xC1000000, 47

    ; --- Loop constants ---
    R4_S_MOV_B32_LIT     19, 0x0F0F0F0F             ; nibble mask
    R4_S_MOV_B32         18, R_IMM(0)               ; r = 0
    R4_S_MOV_B32         29, R_IMM(0)               ; lds_row_off = 0 (r * 16)

    ; ========================================================================
    ; Main 128-row loop (ZERO barriers inside loop! Row r+1 prefetched!)
    ; ========================================================================
.row_loop:
    R4_S_WAIT_LOADCNT    0

    ; Unpack d_w (f16 -> f32) and qs[0..3] -> q_lo[0..3] (v4..v7), q_hi[0..3] (v8..v11)
    R4_V_CVT_F32_F16_E32 3, R_VSRC(3)
    R4_V_LSHRREV_B32_E32 8,  R_IMM(4), 4
    R4_V_LSHRREV_B32_E32 9,  R_IMM(4), 5
    R4_V_LSHRREV_B32_E32 10, R_IMM(4), 6
    R4_V_LSHRREV_B32_E32 11, R_IMM(4), 7
    R4_V_AND_B32_E32     8,  19, 8
    R4_V_AND_B32_E32     9,  19, 9
    R4_V_AND_B32_E32     10, 19, 10
    R4_V_AND_B32_E32     11, 19, 11
    R4_V_AND_B32_E32     4,  19, 4
    R4_V_AND_B32_E32     5,  19, 5
    R4_V_AND_B32_E32     6,  19, 6
    R4_V_AND_B32_E32     7,  19, 7

    ; Compute interleaved DP4A + FMA + scale for all 4 tokens -> v12..v15
    Q4_B4_ALL4_INTERLEAVED

    ; --- Prefetch row r+1 weights BEFORE Wave32 reduction + LDS store! ---
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)           ; r_next = r + 1
    R4_S_CMP_LT_U32      18, 17                     ; if r_next < n_rows
    R4_S_CBRANCH_SCC0    .no_prefetch
    R4_S_ADD_CO_U32      8, 8, 20                   ; W_ptr += 1152
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0                 ; prefetch d_w(r+1)
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2                 ; prefetch qs(r+1)
.no_prefetch:

    ; --- Interleaved Wave32 DPP reduction for all 4 tokens (v12..v15) ---
    R4_V_ADD_F32_DPP     12, 12, 12, 0x00B1         ; xor 1
    R4_V_ADD_F32_DPP     13, 13, 13, 0x00B1
    R4_V_ADD_F32_DPP     14, 14, 14, 0x00B1
    R4_V_ADD_F32_DPP     15, 15, 15, 0x00B1
    R4_V_ADD_F32_DPP     12, 12, 12, 0x004E         ; xor 2
    R4_V_ADD_F32_DPP     13, 13, 13, 0x004E
    R4_V_ADD_F32_DPP     14, 14, 14, 0x004E
    R4_V_ADD_F32_DPP     15, 15, 15, 0x004E
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0164         ; xor 4
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0164
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0164
    R4_V_ADD_F32_DPP     15, 15, 15, 0x0164
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0168         ; xor 8
    R4_V_ADD_F32_DPP     13, 13, 13, 0x0168
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0168
    R4_V_ADD_F32_DPP     15, 15, 15, 0x0168

    ; Lane 0 of each wave reads lane 16 via bpermute (v8..v11 free!)
    R4_V_MOV_B32_E32     8, R_IMM(64)
    R4_DS_BPERMUTE_B32   9,  8, 13
    R4_DS_BPERMUTE_B32   10, 8, 14
    R4_DS_BPERMUTE_B32   11, 8, 15
    R4_DS_BPERMUTE_B32   8,  8, 12                  ; overwrite v8 last!
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     12, R_VSRC(12), 8
    R4_V_ADD_F32_E32     13, R_VSRC(13), 9
    R4_V_ADD_F32_E32     14, R_VSRC(14), 10
    R4_V_ADD_F32_E32     15, R_VSRC(15), 11

    ; Lane 0 of Wave 0 (tid=0) writes LDS[0 + r*16], Wave 1 (tid=32) writes LDS[2048 + r*16]
    R4_S_AND_SAVEEXEC_B32 28, R_IMM(1)              ; mask to lane 0 of each Wave32
    R4_V_ADD_NC_U32_E32  8, 29, 2                   ; lds_addr = lds_wave_base + lds_row_off
    R4_DS_STORE_B32      8, 12, 0
    R4_DS_STORE_B32      8, 13, 4
    R4_DS_STORE_B32      8, 14, 8
    R4_DS_STORE_B32      8, 15, 12
    R4_S_MOV_B32         S_EXEC_LO, 28

    R4_S_ADD_CO_U32      29, 29, R_IMM(16)          ; lds_row_off += 16
    R4_S_CMP_LT_U32      18, 17                     ; while r_next < n_rows
    R4_S_CBRANCH_SCC1    .row_loop

    ; ========================================================================
    ; Single Barrier + Parallel 64-lane Local Argmax over 128 rows (4 tokens)
    ; ========================================================================
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All 64 lanes: r0 = tid (0..63), r1 = tid + 64 (64..127)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; lds_off0 = tid * 16
    R4_DS_LOAD_B32       4,  3, 0                   ; r0 wave0 tok0..3
    R4_DS_LOAD_B32       5,  3, 4
    R4_DS_LOAD_B32       6,  3, 8
    R4_DS_LOAD_B32       7,  3, 12
    R4_DS_LOAD_B32       8,  3, 2048                ; r0 wave1 tok0..3
    R4_DS_LOAD_B32       9,  3, 2052
    R4_DS_LOAD_B32       10, 3, 2056
    R4_DS_LOAD_B32       11, 3, 2060
    R4_DS_LOAD_B32       12, 3, 1024                ; r1 wave0 tok0..3
    R4_DS_LOAD_B32       13, 3, 1028
    R4_DS_LOAD_B32       14, 3, 1032
    R4_DS_LOAD_B32       15, 3, 1036
    R4_DS_LOAD_B32       16, 3, 3072                ; r1 wave1 tok0..3
    R4_DS_LOAD_B32       17, 3, 3076
    R4_DS_LOAD_B32       18, 3, 3080
    R4_DS_LOAD_B32       19, 3, 3084
    R4_S_WAIT_DSCNT      0

    ; Combine Wave 0 + Wave 1 partial sums
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  9
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  10
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 16
    R4_V_ADD_F32_E32     13, R_VSRC(13), 17
    R4_V_ADD_F32_E32     14, R_VSRC(14), 18
    R4_V_ADD_F32_E32     15, R_VSRC(15), 19

    ; Guard r0 < n_rows and r1 < n_rows (replace OOB with -2^99)
    R4_V_MOV_B32_LIT     20, 0xF1000000
    R4_V_CMP_GT_U32_E32  17, 0                      ; vcc = (n_rows > r0)
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(20), 4
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(20), 5
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(20), 6
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(20), 7

    R4_V_ADD_NC_U32_E32  21, R_IMM(64), 0           ; v21 = r1 = tid + 64
    R4_V_CMP_GT_U32_E32  17, 21                     ; vcc = (n_rows > r1)
    R4_V_CNDMASK_B32_E32 12, R_VSRC(20), 12
    R4_V_CNDMASK_B32_E32 13, R_VSRC(20), 13
    R4_V_CNDMASK_B32_E32 14, R_VSRC(20), 14
    R4_V_CNDMASK_B32_E32 15, R_VSRC(20), 15

    ; Global row indices: v26 = row_base + r0, v27 = row_base + r1
    R4_V_ADD_NC_U32_E32  26, 16, 0
    R4_V_ADD_NC_U32_E32  27, 16, 21

    ; Max of (r0, r1) -> best_val in v4..v7, best_idx in v22..v25
    R4_V_CMP_GT_F32_E32  R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4),  12
    R4_V_CNDMASK_B32_E32 22, R_VSRC(26), 27

    R4_V_CMP_GT_F32_E32  R_VSRC(13), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5),  13
    R4_V_CNDMASK_B32_E32 23, R_VSRC(26), 27

    R4_V_CMP_GT_F32_E32  R_VSRC(14), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(6),  14
    R4_V_CNDMASK_B32_E32 24, R_VSRC(26), 27

    R4_V_CMP_GT_F32_E32  R_VSRC(15), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7),  15
    R4_V_CNDMASK_B32_E32 25, R_VSRC(26), 27

    ; Barrier before reusing LDS for 64 -> 1 argmax tree
    R4_S_BARRIER

    ; Store 64 (val, idx) pairs for all 4 tokens into LDS (2048B)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; tid * 4
    R4_DS_STORE_B32      3, 4,  0                   ; tok0 val [0..255]
    R4_DS_STORE_B32      3, 22, 256                 ; tok0 idx [256..511]
    R4_DS_STORE_B32      3, 5,  512                 ; tok1 val [512..767]
    R4_DS_STORE_B32      3, 23, 768                 ; tok1 idx [768..1023]
    R4_DS_STORE_B32      3, 6,  1024                ; tok2 val [1024..1279]
    R4_DS_STORE_B32      3, 24, 1280                ; tok2 idx [1280..1535]
    R4_DS_STORE_B32      3, 7,  1536                ; tok3 val [1536..1791]
    R4_DS_STORE_B32      3, 25, 1792                ; tok3 idx [1792..2047]
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 64 -> 1 tree reduction (s15 = 32, 16, 8, 4, 2, 1)
    R4_S_MOV_B32         15, R_IMM(32)
.ar_lp:
    R4_V_CMP_GT_U32_E32  15, 0                      ; vcc = (stride > tid)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ar_skip
    R4_V_ADD_NC_U32_E32  8, 15, 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8             ; (tid + stride) * 4

    R4_DS_LOAD_B32       12, 8, 0
    R4_DS_LOAD_B32       16, 8, 256
    R4_DS_LOAD_B32       13, 8, 512
    R4_DS_LOAD_B32       17, 8, 768
    R4_DS_LOAD_B32       14, 8, 1024
    R4_DS_LOAD_B32       18, 8, 1280
    R4_DS_LOAD_B32       15, 8, 1536
    R4_DS_LOAD_B32       19, 8, 1792
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_GT_F32_E32  R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4),  12
    R4_V_CNDMASK_B32_E32 22, R_VSRC(22), 16

    R4_V_CMP_GT_F32_E32  R_VSRC(13), 5
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5),  13
    R4_V_CNDMASK_B32_E32 23, R_VSRC(23), 17

    R4_V_CMP_GT_F32_E32  R_VSRC(14), 6
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(6),  14
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 18

    R4_V_CMP_GT_F32_E32  R_VSRC(15), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7),  15
    R4_V_CNDMASK_B32_E32 25, R_VSRC(25), 19

    R4_DS_STORE_B32      3, 4,  0
    R4_DS_STORE_B32      3, 22, 256
    R4_DS_STORE_B32      3, 5,  512
    R4_DS_STORE_B32      3, 23, 768
    R4_DS_STORE_B32      3, 6,  1024
    R4_DS_STORE_B32      3, 24, 1280
    R4_DS_STORE_B32      3, 7,  1536
    R4_DS_STORE_B32      3, 25, 1792
    R4_S_WAIT_DSCNT      0
.ar_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_lp

    ; --- Lane 0 (tid == 0) writes 4 tokens' (best_val, best_idx) partials ---
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_LSHL_B32        30, 13, R_IMM(2)           ; s30 = n_chunks * 4 (token stride)
    R4_S_LSHL_B32        29, 2,  R_IMM(2)           ; s29 = tgid * 4
    R4_V_MOV_B32_E32     3,  29                     ; v3 = tgid * 4

    ; Token 0
    R4_GLOBAL_STORE_B32  3, 4,  4, 0
    R4_GLOBAL_STORE_B32  3, 22, 6, 0
    ; Token 1
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, 5,  4, 0
    R4_GLOBAL_STORE_B32  3, 23, 6, 0
    ; Token 2
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, 6,  4, 0
    R4_GLOBAL_STORE_B32  3, 24, 6, 0
    ; Token 3
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, 7,  4, 0
    R4_GLOBAL_STORE_B32  3, 25, 6, 0

.done:
    R4_S_ENDPGM
