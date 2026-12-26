; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_lmhead_argmax_w8g.asm
; GFX1250 Fast 16-Wave/WG (block_x=512, 8 WGs) Softcap + Local Argmax
; + Optional Fused Split-K=2 Reduction!
;
; 16x higher memory parallelism than 1-Wave32 k_lmhead_softcap_argmax:
; - 512 threads x B128 = 2048 logits/iter (12 iters for 25256 vocab vs 197!)
; - Drops argmax from
; - Optional fused split_k=2 (passed in +0x24 when >= 2) eliminates lm_head's
; reduce_splitk + barrier
;
; Kernarg (40B — 100% ABI-compatible with k_lmhead_softcap_argmax):
; +0x00: u64 out_val (f32[B])
; +0x08: u64 out_idx (u32[B])
; +0x10: u64 logits (f32[split_k, B, vocab_local])
; +0x18: u32 vocab_local (25256 in TP8, 50512 in TP4)
; +0x1C: u32 vocab_offset (tp_rank * vocab_local)
; +0x20: u32 B (8 or 16)
; +0x24: u32 split_k (0/1 = single slice, 2 = fuse 2-way split-K!)
;
; Launch: block_x = 512, grid_x = B * 512 (8 WGs at B=8), lds_bytes = 128, vgprs = 20
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

GFX1250_KERNEL_DESC 256, 56, 128, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=vloc, s11=voff
    R4_S_LOAD_B64        12, 0, 32                  ; s12=B, s13=split_k
    R4_S_LOAD_B128       28, 0, 40                  ; s[28:29]=done_flag_ptr, s30=target_cnt, s31=pad
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Optional bar=0 atomic-flag wait before reading lm_head sk_partials
    R4_S_OR_B32          31, 28, 29
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    .lm_pipe_done
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 31, 1
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .lm_pipe_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     31, 0x04000000
.lm_pipe_spin:
    R4_S_MOV_B32         20, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_READFIRSTLANE_B32 20, 1
    R4_S_CMP_GE_U32      20, 30
    R4_S_CBRANCH_SCC1    .lm_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .lm_pipe_spin
.lm_pipe_bar:
    R4_S_BARRIER
.lm_pipe_done:

    ; Compute slice 0 ptr = logits + tok * vloc * 4 -> s[8:9]
    ; Compute slice 1 ptr (if split_k >= 2) = slice0 + B * vloc * 4 -> s[24:25]
    R4_S_MUL_I32         14, 2, 10
    R4_S_LSHL_B32        14, 14, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MUL_I32         14, 12, 10
    R4_S_LSHL_B32        14, 14, R_IMM(2)           ; s14 = sk_slice_bytes = B * vloc * 4
    R4_S_ADD_CO_U32      24, 8, 14
    R4_S_ADD_CO_CI_U32   25, 9, R_IMM(0)            ; s[24:25] = slice 1 ptr

    ; Per-thread running (best_val = v2, best_idx = v3)
    R4_V_MOV_B32_LIT     2, 0xF149F2CA              ; -1e30f
    R4_V_MOV_B32_E32     3, R_IMM(0)

    ; Main vectorized B128 loop: 512 threads x 4 floats = 2048 floats/iter (8192B stride)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = idx = tid * 4
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 0             ; v8 = byte_off = tid * 16
    R4_S_MOV_B32         19, R_IMM(0)               ; s19 = base = 0
    R4_S_MOV_B32_LIT     26, 2048                   ; s26 = elem stride
    R4_S_MOV_B32_LIT     27, 8192                   ; s27 = byte stride

.chunk_lp:
    R4_S_CMP_LT_U32      19, 10
    R4_S_CBRANCH_SCC0    .reduce_wave

    ; Predicate active lanes: idx < vocab_local (vocab_local=25256 is a multiple of 8, hence of 4!)
    R4_V_CMP_GT_U32_E32  10, 1
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .chunk_next

    G1250_GLOBAL_LOAD_B128_DEV 4, 8, 8, 0           ; v[4:7] = slice 0
    R4_S_CMP_GE_U32      13, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_sk2
    G1250_GLOBAL_LOAD_B128_DEV 12, 8, 24, 0         ; v[12:15] = slice 1
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 12
    R4_V_ADD_F32_E32     5, R_VSRC(5), 13
    R4_V_ADD_F32_E32     6, R_VSRC(6), 14
    R4_V_ADD_F32_E32     7, R_VSRC(7), 15
    R4_S_BRANCH          .cmp_4
.no_sk2:
    R4_S_WAIT_LOADCNT    0

.cmp_4:
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 1

    R4_V_ADD_NC_U32_E32  16, R_IMM(1), 1
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 16

    R4_V_ADD_NC_U32_E32  16, R_IMM(2), 1
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 16

    R4_V_ADD_NC_U32_E32  16, R_IMM(3), 1
    R4_V_CMP_GT_F32_E32  R_VSRC(7), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 7
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 16

.chunk_next:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_V_ADD_NC_U32_E32  1, 26, 1
    R4_V_ADD_NC_U32_E32  8, 27, 8
    R4_S_ADD_CO_U32      19, 19, 26
    R4_S_BRANCH          .chunk_lp

.reduce_wave:
    ; Wave32 cross-lane argmax reduction (5 XOR bpermute steps)
    R4_V_AND_B32_E32     17, R_IMM(31), 0           ; v17 = lane (0..31)
    R4_V_LSHRREV_B32_E32 18, R_IMM(5), 0            ; v18 = wave_id (0..15)

    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     9, R_IMM(_xor), 17
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_BPERMUTE_B32   10, 9, 2
    R4_DS_BPERMUTE_B32   11, 9, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(10), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 10
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 11
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 of each wave stores (val, idx) to LDS[wave_id*4] and LDS[64 + wave_id*4]
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 18           ; v19 = wave_id * 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      19, 2, 0
    R4_DS_STORE_B32      19, 3, 64
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BARRIER

    ; Only Wave 0 (tid < 32) reduces the 16 wave winners
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0               ; active: tid 0..15
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 0            ; tid * 4
    R4_DS_LOAD_B32       2, 19, 0
    R4_DS_LOAD_B32       3, 19, 64
    R4_S_WAIT_DSCNT      0

    ; 4-step XOR bpermute across lanes 0..15
    %assign _xor 8
    %rep 4
    R4_V_XOR_B32_E32     9, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_BPERMUTE_B32   10, 9, 2
    R4_DS_BPERMUTE_B32   11, 9, 3
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(10), 2
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 10
    R4_V_CNDMASK_B32_E32 3, R_VSRC(3), 11
    %assign _xor _xor >> 1
    %endrep

    ; Lane 0 applies softcap ONCE and stores (out_val[tok], vocab_offset + best_idx)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_S_MOV_B32_LIT     14, 0x3D4CCCCD             ; 0.05f
    R4_S_MOV_B32_LIT     15, 0x41A00000             ; 20.0f
    R4_S_MOV_B32_LIT     16, 0x41200000             ; +10.0f
    R4_S_MOV_B32_LIT     17, 0xC1200000             ; -10.0f
    R4_S_MOV_B32_LIT     18, 0x4038AA3B             ; 2*log2(e)
    R4_S_MOV_B32_LIT     22, 0x3E3504F3             ; 0.176776695f

    R4_V_MUL_F32_E32     2, 22, 2
    R4_V_MUL_F32_E32     5, 14, 2
    R4_V_MIN_NUM_F32_E32 5, 16, 5
    R4_V_MAX_NUM_F32_E32 5, 17, 5
    R4_V_MUL_F32_E32     5, 18, 5
    R4_V_EXP_F32_E32     5, R_VSRC(5)
    R4_V_SUBREV_F32_E32  6, R_F1, 5
    R4_V_ADD_F32_E32     7, R_F1, 5
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     6, R_VSRC(6), 7
    R4_V_MUL_F32_E32     2, 15, 6

    R4_V_ADD_NC_U32_E32  3, 11, 3
    R4_S_LSHL_B32        21, 2, R_IMM(2)
    R4_V_MOV_B32_E32     9, 21
    R4_GLOBAL_STORE_B32  9, 2, 4, 0
    R4_GLOBAL_STORE_B32  9, 3, 6, 0
.done:
    R4_S_ENDPGM
