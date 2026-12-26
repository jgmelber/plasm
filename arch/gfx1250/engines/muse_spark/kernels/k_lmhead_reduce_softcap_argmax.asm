; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lmhead_reduce_softcap_argmax.asm
; Fused Split-K Reduce + Softcap (20.0) + Local Argmax (8 Wave32s/WG)
;
; Eliminates k_reduce_splitk dispatch barrier + 808 KiB logits_local
; HBM4 round-trip by reducing sk_partials directly in registers and computing
; per-token local argmax + Muse Spark softcap in a single B-WG kernel!
;
; Math (bit-exact with k_reduce_splitk + k_lmhead_softcap_argmax):
; raw[tok, j] = sum_{s=0..split_k-1} sk_partials[s, tok, j]
; (best_raw, best_idx) = argmax_{j in 0..vocab_local-1} raw[tok, j]
; out_val[tok] = 20.0f * tanh((best_raw * 0.176776695f) / 20.0f)
; out_idx[tok] = vocab_offset + best_idx
;
; Architecture:
; - 8 Wave32s/WG (block_x = 256), 1 WG per token (grid_x = B * 256 = 8 WGs for B=8)
; - Fast path for split_k == 2: double-buffered GLOBAL_LOAD_B128 (4 loads in flight,
; 1024 logits/iter = 4096 B/slice/iter) + exact tail handling for arbitrary vocab_local
; (e.g. 25256 in TP8, 50512 in TP4).
; - General path for arbitrary split_k >= 1 (e.g. sk=1 or sk=4 for B=1).
; - 5-step Wave32 XOR bpermute + 64B LDS 8-wave reduction + 3-step Wave0 XOR bpermute.
; - Softcap applied ONCE on thread 0 to the winning raw logit (strictly monotonic).
;
; Kernarg (48B):
; +0x00: u64 out_val (f32[B]: local max softcapped logit)
; +0x08: u64 out_idx (u32[B]: global token ID = vocab_offset + local_idx)
; +0x10: u64 sk_partials (f32[split_k, B, vocab_local])
; +0x18: u32 vocab_local (e.g. 25256 in TP8, 50512 in TP4)
; +0x1C: u32 vocab_offset (tp_rank * vocab_local)
; +0x20: u32 B (batch size, e.g. 1, 8, 16)
; +0x24: u32 split_k (>= 1; fast-pathed for split_k == 2)
; +0x28: u64 _pad
;
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 64, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Helper macro: sum 2 slices (v[a..a+3] += v[b..b+3]) and update per-thread argmax (v2, v3)
%macro REDUCE2_ARGMAX_4 2 ; base_a, base_b
    R4_V_ADD_F32_E32     ((%1) + 0), R_VSRC((%1) + 0), ((%2) + 0)
    R4_V_ADD_F32_E32     ((%1) + 1), R_VSRC((%1) + 1), ((%2) + 1)
    R4_V_ADD_F32_E32     ((%1) + 2), R_VSRC((%1) + 2), ((%2) + 2)
    R4_V_ADD_F32_E32     ((%1) + 3), R_VSRC((%1) + 3), ((%2) + 3)

    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 0), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1

    R4_V_ADD_NC_U32_E32  21, R_IMM(1), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 1)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  21, R_IMM(2), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 2), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 2)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  21, R_IMM(3), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 3), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 3)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  1, 19, 1                   ; idx += 1024
%endmacro

; Helper macro: update per-thread argmax (v2, v3) from v[a..a+3]
%macro ARGMAX_4 1 ; base_a
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 0), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1

    R4_V_ADD_NC_U32_E32  21, R_IMM(1), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 1)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  21, R_IMM(2), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 2), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 2)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  21, R_IMM(3), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 3), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 3)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 21

    R4_V_ADD_NC_U32_E32  1, 19, 1                   ; idx += 1024
%endmacro

GFX1250_KERNEL_DESC 256, 48, 64, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (tgid)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=sk_partials, s10=vloc, s11=voff
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=split_k
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; slice_bytes = B * vocab_local * 4 -> s16
    R4_S_MUL_I32         16, 12, 10
    R4_S_LSHL_B32        16, 16, R_IMM(2)           ; s16 = slice_bytes

    ; Advance p0 (s[8:9]) += tok * vocab_local * 4
    R4_S_MUL_I32         14, 2, 10
    R4_S_LSHL_B32        14, 14, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Lane and wave IDs
    R4_V_AND_B32_E32     22, R_IMM(31), 0           ; v22 = lane_id (0..31)
    R4_V_LSHRREV_B32_E32 23, R_IMM(5), 0            ; v23 = wave_id (0..7)

    ; Per-thread running (best_val = v2, best_idx = v3)
    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; v2 = -1e30f
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0

    ; Common chunk setup: 256 threads * 4 F32s = 1024 elems/chunk = 4096 B/slice/chunk
    R4_S_LSHR_B32        17, 10, R_IMM(10)          ; s17 = n_chunks = vocab_local >> 10
    R4_S_MOV_B32_LIT     18, 4096                   ; s18 = 4096 B chunk stride
    R4_S_MOV_B32_LIT     19, 1024                   ; s19 = 1024 elems/chunk
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4 (first elem idx)
    R4_V_LSHLREV_B32_E32 20, R_IMM(4), 0            ; v20 = tid * 16 (B128 byte offset)

    ; Fast path for split_k == 2 (B=8/B=16 LM head production config)
    R4_S_CMP_EQ_U32      13, R_IMM(2)
    R4_S_CBRANCH_SCC0    .gen_sk

    ; ========================================================================
    ; Fast Path: split_k == 2 (Double-Buffered B128, 4 loads in flight)
    ; ========================================================================
    R4_S_ADD_CO_U32      14, 8, 16                  ; s[14:15] = p1 = p0 + slice_bytes
    R4_S_ADD_CO_CI_U32   15, 9, R_IMM(0)

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk2_tail

    ; Prologue: issue chunk 0 (slice 0 -> v[4:7], slice 1 -> v[8:11])
    R4_GLOBAL_LOAD_B128  4,  20, 8,  0
    R4_GLOBAL_LOAD_B128  8,  20, 14, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)

.sk2_lp:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk2_last_a

    ; Prefetch next chunk into Bank B (v[12:15], v[16:19]) while reducing Bank A
    R4_GLOBAL_LOAD_B128  12, 20, 8,  0
    R4_GLOBAL_LOAD_B128  16, 20, 14, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_WAIT_LOADCNT    2
    REDUCE2_ARGMAX_4     4, 8

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk2_last_b

    ; Prefetch next chunk into Bank A (v[4:7], v[8:11]) while reducing Bank B
    R4_GLOBAL_LOAD_B128  4,  20, 8,  0
    R4_GLOBAL_LOAD_B128  8,  20, 14, 0
    R4_S_ADD_CO_U32      8,  8,  18
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 18
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_WAIT_LOADCNT    2
    REDUCE2_ARGMAX_4     12, 16
    R4_S_BRANCH          .sk2_lp

.sk2_last_a:
    R4_S_WAIT_LOADCNT    0
    REDUCE2_ARGMAX_4     4, 8
    R4_S_BRANCH          .sk2_tail

.sk2_last_b:
    R4_S_WAIT_LOADCNT    0
    REDUCE2_ARGMAX_4     12, 16

.sk2_tail:
    ; Remaining (vocab_local & 1023) elements (< 1024, at most 4 iters of 256)
    ; s[8:9] and s[14:15] already point to base * 4!
    R4_S_LSHR_B32        21, 10, R_IMM(10)
    R4_S_LSHL_B32        21, 21, R_IMM(10)          ; s21 = base = vocab_local & ~1023
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC0    .reduce_wg

    R4_V_ADD_NC_U32_E32  1, 21, 0                   ; v1 = base + tid
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0            ; v20 = tid * 4 (relative to p0/p1)
    R4_S_MOV_B32_LIT     22, 256                    ; s22 = 256 elems/iter
.sk2_tail_lp:
    R4_V_CMP_GT_U32_E32  10, 1                      ; vcc = (vocab_local > idx)
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk2_tail_next
    R4_GLOBAL_LOAD_B32   4, 20, 8,  0
    R4_GLOBAL_LOAD_B32   8, 20, 14, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.sk2_tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32  1, 22, 1                   ; idx += 256
    R4_V_ADD_NC_U32_E32  20, 19, 20                 ; byte_off += 1024 (256 * 4)
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC1    .sk2_tail_lp
    R4_S_BRANCH          .reduce_wg

    ; ========================================================================
    ; General Path: arbitrary split_k >= 1 (e.g. sk=1 or sk=4)
    ; ========================================================================
.gen_sk:
.gen_chunk_lp:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .gen_tail

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32         22, 8                      ; s[22:23] = cur_p = p0
    R4_S_MOV_B32         23, 9
    R4_S_MOV_B32         24, 13                     ; s24 = rem_sk = split_k
.gen_sk_lp:
    R4_GLOBAL_LOAD_B128  8, 20, 22, 0
    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gen_sk_lp

    ARGMAX_4             4
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      17, 17, R_IMM(1)
    R4_S_BRANCH          .gen_chunk_lp

.gen_tail:
    R4_S_LSHR_B32        21, 10, R_IMM(10)
    R4_S_LSHL_B32        21, 21, R_IMM(10)
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC0    .reduce_wg

    R4_V_ADD_NC_U32_E32  1, 21, 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 0
    R4_S_MOV_B32_LIT     25, 256
.gen_tail_lp:
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .gen_tail_next
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_MOV_B32         22, 8
    R4_S_MOV_B32         23, 9
    R4_S_MOV_B32         24, 13
.gen_tail_sk_lp:
    R4_GLOBAL_LOAD_B32   8, 20, 22, 0
    R4_S_ADD_CO_U32      22, 22, 16
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gen_tail_sk_lp
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.gen_tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32  1, 25, 1
    R4_V_ADD_NC_U32_E32  20, 19, 20
    R4_S_ADD_CO_U32      21, 21, 25
    R4_S_CMP_LT_U32      21, 10
    R4_S_CBRANCH_SCC1    .gen_tail_lp

    ; ========================================================================
    ; 2-Level WG Argmax Reduction:
    ; 1) 5-step Wave32 XOR bpermute -> lane 0 of each wave writes to LDS[wave_id*8]
    ; 2) R4_S_BARRIER -> Wave 0 reads 8 pairs, 3-step XOR bpermute -> tid 0
    ; ========================================================================
.reduce_wg:
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     21, R_IMM(_xor), 22        ; lane_id ^ _xor
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_BPERMUTE_B32   4, 21, 2                   ; v4 = peer_val
    R4_DS_BPERMUTE_B32   5, 21, 3                   ; v5 = peer_idx
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 5
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 of each wave (0..7) writes (best_val, best_idx) to LDS[wave_id * 8]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_V_LSHLREV_B32_E32 21, R_IMM(3), 23           ; wave_id * 8
    R4_DS_STORE_B32      21, 2, 0
    R4_DS_STORE_B32      21, 3, 4
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Only Wave 0 performs final 8-way reduction + softcap + store
    R4_V_READFIRSTLANE_B32 21, 23                   ; s21 = wave_id (uniform per wave)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wave0_reduce
    R4_S_ENDPGM

.wave0_reduce:
    ; All 32 lanes of wave 0 load LDS[(lane_id & 7) * 8] (no divergence, no OOB)
    R4_V_AND_B32_E32     21, R_IMM(7), 22
    R4_V_LSHLREV_B32_E32 21, R_IMM(3), 21
    R4_DS_LOAD_B32       2, 21, 0
    R4_DS_LOAD_B32       3, 21, 4
    R4_S_WAIT_DSCNT      0

    ; 3-step XOR bpermute across lanes 0..7
    %assign _xor 4
    %rep 3
    R4_V_XOR_B32_E32     21, R_IMM(_xor), 22
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21
    R4_DS_BPERMUTE_B32   4, 21, 2
    R4_DS_BPERMUTE_B32   5, 21, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 5
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 applies Muse Spark softcap ONCE and stores (out_val[tok], out_idx[tok])
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 22
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_MOV_B32_LIT     14, 0x3D4CCCCD             ; 0.05f (1 / 20.0)
    R4_S_MOV_B32_LIT     15, 0x41A00000             ; 20.0f
    R4_S_MOV_B32_LIT     16, 0x41200000             ; +10.0f
    R4_S_MOV_B32_LIT     17, 0xC1200000             ; -10.0f
    R4_S_MOV_B32_LIT     18, 0x4038AA3B             ; 2.0 * log2(e)
    R4_S_MOV_B32_LIT     22, 0x3E3504F3             ; output_multiplier = 0.176776695f

    R4_V_MUL_F32_E32     2, 22, 2                   ; x = best_raw * 0.176776695f
    R4_V_MUL_F32_E32     5, 14, 2                   ; u = x * 0.05f
    R4_V_MIN_NUM_F32_E32 5, 16, 5                   ; min(u, +10.0f)
    R4_V_MAX_NUM_F32_E32 5, 17, 5                   ; max(u, -10.0f)
    R4_V_MUL_F32_E32     5, 18, 5                   ; u * 2 * log2(e)
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; e^(2u)
    R4_V_SUBREV_F32_E32  6, R_F1, 5                 ; e^(2u) - 1.0f
    R4_V_ADD_F32_E32     7, R_F1, 5                 ; e^(2u) + 1.0f
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; 1 / (e^(2u) + 1)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7            ; tanh(u)
    R4_V_MUL_F32_E32     2, 15, 6                   ; 20.0f * tanh(x / 20.0f)

    R4_V_ADD_NC_U32_E32  3, 11, 3                   ; global_id = vocab_offset + local_idx
    R4_S_LSHL_B32        21, 2, R_IMM(2)            ; tok * 4
    R4_V_MOV_B32_E32     9, 21
    R4_GLOBAL_STORE_B32  9, 2, 4, 0                 ; out_val[tok]
    R4_GLOBAL_STORE_B32  9, 3, 6, 0                 ; out_idx[tok]
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
