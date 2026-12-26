; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lmhead_softcap_argmax.asm - Softcap (20.0) + Local Argmax
;
; Applies Muse Spark output_multiplier (0.176776695) + final_logit_softcapping = 20.0:
; y[i] = 20.0 * tanh((x[i] * 0.176776695) / 20.0)
; and computes Wave32 cross-lane local argmax over TP8-sharded vocab
; (25256 logits/GPU; also supports TP4 50512 logits/GPU).
;
; Overflow-safe branchless tanh(u):
; u = clamp(x * 0.05f, -10.0f, 10.0f)
; e2u = exp2(u * 2.0 * log2(e))
; y = 20.0f * (e2u - 1.0f) / (e2u + 1.0f)
;
; 1 Wave32 (block_x=32) per token, ZERO LDS:
; - Strides by 32 across vocab_local with exact tail predication
; - Optional in-place writeback of softcapped logits (write_capped != 0)
; - 5-step Wave32 XOR bpermute argmax -> lane 0 stores (val, global_id)
;
; Kernarg (40B):
; +0x00: u64 out_val (f32[B]: local max softcapped logit)
; +0x08: u64 out_idx (u32[B]: global token ID = vocab_offset + local_idx)
; +0x10: u64 logits_io (f32[B, vocab_local])
; +0x18: u32 vocab_local (25256 in TP8, 50512 in TP4)
; +0x1C: u32 vocab_offset (tp_rank * vocab_local)
; +0x20: u32 B (batch size)
; +0x24: u32 write_capped (0 = argmax + softcap winner, 1 = write softcapped logits back, 2 = raw un-clamped argmax)
; Launch: block_x = 32, grid_x = B * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=vloc, s11=voff
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=write_capped
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Advance logits_io by tok * vocab_local * 4
    R4_S_MUL_I32         14, 2, 10
    R4_S_LSHL_B32        14, 14, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Softcapping F32 constants
    R4_S_MOV_B32_LIT     14, 0x3D4CCCCD             ; s14 = 0.05f (1 / 20.0)
    R4_S_MOV_B32_LIT     15, 0x41A00000             ; s15 = 20.0f
    R4_S_MOV_B32_LIT     16, 0x41200000             ; s16 = +10.0f
    R4_S_MOV_B32_LIT     17, 0xC1200000             ; s17 = -10.0f
    R4_S_MOV_B32_LIT     18, 0x4038AA3B             ; s18 = 2.0 * log2(e) = 2.8853901f
    R4_S_MOV_B32_LIT     22, 0x3E3504F3             ; s22 = output_multiplier = 0.176776695f

    ; Per-lane running (best_val = v2, best_idx = v3)
    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; v2 = best_val = -1e30f
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = best_idx = 0

    ; Fast path when write_capped != 1 (0 = softcap winner once, 2 = raw un-clamped argmax):
    ; 20.0 * tanh((x * 0.176776695) / 20.0) is strictly monotonic, so we find
    ; argmax on raw F32 logits using double-buffered GLOBAL_LOAD_B128 (128 logits/iter,
    ; ZERO exp/rcp in the loop!). Mode 0 applies softcap ONCE; mode 2 stores raw max!
    R4_S_CMP_EQ_U32      13, R_IMM(1)
    R4_S_CBRANCH_SCC0    .fast_argmax

    ; --- Slow / Writeback Path (write_capped != 0): softcap + store every logit ---
    R4_V_MOV_B32_E32     1, R_VSRC(0)               ; v1 = idx = lane
    R4_S_MOV_B32         19, R_IMM(0)               ; s19 = base = 0

.vocab_lp:
    ; Predicate active lanes: idx < vocab_local
    R4_V_CMP_GT_U32_E32  10, 1                      ; vcc = (vocab_local > idx)
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .lp_next

    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 1             ; v8 = idx * 4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B32   4, 8, 8, 0                 ; v4 = raw logit
    R4_S_WAIT_LOADCNT    0

    ; y = 20.0 * tanh((x * output_multiplier) / 20.0)
    R4_V_MUL_F32_E32     4, 22, 4                   ; x = raw_logit * 0.176776695f
    R4_V_MUL_F32_E32     5, 14, 4                   ; u = x * 0.05f
    R4_V_MIN_NUM_F32_E32 5, 16, 5                   ; min(u, +10.0f)
    R4_V_MAX_NUM_F32_E32 5, 17, 5                   ; max(u, -10.0f)
    R4_V_MUL_F32_E32     5, 18, 5                   ; u * 2 * log2(e)
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; v5 = e^(2u)
    R4_V_SUBREV_F32_E32  6, R_F1, 5                 ; v6 = e^(2u) - 1.0f
    R4_V_ADD_F32_E32     7, R_F1, 5                 ; v7 = e^(2u) + 1.0f
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; v7 = 1 / (e^(2u) + 1)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7            ; v6 = tanh(u)
    R4_V_MUL_F32_E32     4, 15, 6                   ; v4 = 20.0f * tanh(x / 20.0f)

    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  8, 4, 8, 0

    ; Update per-lane argmax
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2               ; vcc = (y > best_val)
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1

.lp_next:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32  1, R_IMM(32), 1
    R4_S_ADD_CO_U32      19, 19, R_IMM(32)
    R4_S_CMP_LT_U32      19, 10
    R4_S_CBRANCH_SCC1    .vocab_lp
    R4_S_BRANCH          .reduce_argmax

    ; --- Fast Path (write_capped == 0): Double-Buffered B128 Raw Argmax ---
.fast_argmax:
    R4_S_LSHR_B32        19, 10, R_IMM(7)           ; s19 = n_chunks = vocab_local >> 7 (128 elems/chunk)
    R4_S_MOV_B32_LIT     21, 512                    ; s21 = 128 * 4B = 512B chunk stride
    R4_S_MOV_B32_LIT     23, 128                    ; s23 = 128 elems per chunk
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4 (first elem idx)
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 0             ; v8 = lane * 16 (B128 byte offset)

    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fast_tail

    ; Prologue: issue first 512B chunk -> v[4:7]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 8, 8, 0
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)

%macro FAST_ARGMAX_4 1                              ; base_vgpr (4 or 12)
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 0), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
    R4_V_ADD_NC_U32_E32  9, R_IMM(1), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 1), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 1)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 9
    R4_V_ADD_NC_U32_E32  9, R_IMM(2), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 2), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 2)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 9
    R4_V_ADD_NC_U32_E32  9, R_IMM(3), 1
    R4_V_CMP_GT_F32_E32  R_VSRC((%1) + 3), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), ((%1) + 3)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 9
    R4_V_ADD_NC_U32_E32  1, 23, 1                   ; idx += 128
%endmacro

.fast_lp:
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fast_last_a

    ; Prefetch next chunk into v[12:15] while consuming v[4:7]
    G1250_S_WAIT_ALU 0x2f9f   ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_LOAD_B128  12, 8, 8, 0
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_WAIT_LOADCNT    1                          ; v[4:7] ready, v[12:15] in flight!
    FAST_ARGMAX_4        4

    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fast_last_b

    ; Prefetch next chunk into v[4:7] while consuming v[12:15]
    G1250_S_WAIT_ALU 0x2f9f   ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_LOAD_B128  4, 8, 8, 0
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      19, 19, R_IMM(1)
    R4_S_WAIT_LOADCNT    1                          ; v[12:15] ready, v[4:7] in flight!
    FAST_ARGMAX_4        12
    R4_S_BRANCH          .fast_lp

.fast_last_a:
    R4_S_WAIT_LOADCNT    0
    FAST_ARGMAX_4        4
    R4_S_BRANCH          .fast_tail

.fast_last_b:
    R4_S_WAIT_LOADCNT    0
    FAST_ARGMAX_4        12

.fast_tail:
    ; Handle remaining (vocab_local & 127) elements (< 128, at most 3 iterations of 32)
    ; s[8:9] already points to logits_io + (vocab_local & ~127) * 4!
    R4_S_LSHR_B32        19, 10, R_IMM(7)
    R4_S_LSHL_B32        19, 19, R_IMM(7)           ; s19 = base = vocab_local & ~127
    R4_S_CMP_LT_U32      19, 10
    R4_S_CBRANCH_SCC0    .reduce_argmax

    R4_V_ADD_NC_U32_E32  1, 19, 0                   ; v1 = base + lane
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 0             ; v8 = lane * 4 (relative to s[8:9])
.fast_tail_lp:
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .fast_tail_next
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_LOAD_B32   4, 8, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1
.fast_tail_next:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32  1, R_IMM(32), 1
    R4_V_ADD_NC_U32_E32  8, 23, 8                   ; v8 += 128 bytes (32 floats)
    R4_S_ADD_CO_U32      19, 19, R_IMM(32)
    R4_S_CMP_LT_U32      19, 10
    R4_S_CBRANCH_SCC1    .fast_tail_lp

.reduce_argmax:
    ; Wave32 cross-lane argmax reduction (5 XOR bpermute steps)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     9, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   10, 9, 2                   ; v10 = peer_val
    R4_DS_BPERMUTE_B32   11, 9, 3                   ; v11 = peer_idx
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(10), 2              ; vcc = (peer_val > best_val)
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 10
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 11
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 applies softcap ONCE (if write_capped == 0) and stores (best_val, vocab_offset + best_idx)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_res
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
.store_res:
    R4_V_ADD_NC_U32_E32  3, 11, 3                   ; global_id = vocab_offset + local_idx
    R4_S_LSHL_B32        21, 2, R_IMM(2)            ; tok * 4
    R4_V_MOV_B32_E32     9, 21
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  9, 2, 4, 0                 ; out_val[tok]
    R4_GLOBAL_STORE_B32  9, 3, 6, 0                 ; out_idx[tok]
.done:
    R4_S_ENDPGM
