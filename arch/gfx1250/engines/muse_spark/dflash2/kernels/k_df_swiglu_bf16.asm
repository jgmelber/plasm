; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_swiglu_bf16.asm
; GFX1250 Small-Grid (8 WGs) Fused Split-K Reduce (Gate + Up) + SwiGLU + RNE BF16 Pack
;
; Shrinks grid from (N/128) WGs (224 WGs at B=8 TP8, 448 WGs at B=16 TP8) -> 8 WGs!
; 1 WG = 512 threads (16 Wave32s), 8 WGs = 4096 threads = 8192 elems/iter.
; Grid-stride loop over pairs (stride = 4096 pairs = 8192 elems).
; ZERO LDS, ZERO S_BARRIER, 100% bit-exact.
;
; Kernarg (32B, unchanged):
; +0x00: u64 out_bf16 (bf16[N])
; +0x08: u64 gate_partials (f32[split_k, N])
; +0x10: u64 up_partials (f32[split_k, N])
; +0x18: u32 N (even, e.g. 28672 in TP8 / 57344 in TP4)
; +0x1C: u32 split_k (>= 1, e.g. 4 or 8)
; Launch: block_x = 512, grid_x = 8 * 512 = 4096 (8 WGs), lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B64_DEV 4
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

GFX1250_KERNEL_DESC 256, 56, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..7)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_bf16, s[6:7]=gate_p, s[8:9]=up_p, s10=N, s11=split_k
    R4_S_LOAD_B128       28, 0, 32                  ; s[28:29]=done_flag_ptr, s30=target_cnt, s31=pad (4-aligned!)
    R4_S_WAIT_KMCNT      0

    ; Optional bar=0 atomic-flag wait before reading gate/up sk_partials
    R4_S_OR_B32          25, 28, 29
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sw_pipe_done
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 25, 1
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sw_pipe_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     25, 0x04000000
.sw_pipe_spin:
    R4_S_MOV_B32         31, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_READFIRSTLANE_B32 31, 1
    R4_S_CMP_GE_U32      31, 30
    R4_S_CBRANCH_SCC1    .sw_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sw_pipe_spin
.sw_pipe_bar:
    R4_S_BARRIER
.sw_pipe_done:

    ; Constants
    R4_S_LSHR_B32        18, 10, R_IMM(1)           ; s18 = half_N = N / 2
    R4_S_LSHL_B32        12, 10, R_IMM(2)           ; s12 = slice_stride = N * 4
    R4_S_MOV_B32_LIT     14, 0xBFB8AA3B             ; s14 = -log2(e)
    R4_S_MOV_B32_LIT     15, 0x00007FFF             ; s15 = BF16 RNE bias
    R4_S_MOV_B32_LIT     16, 0xFFFF0000             ; s16 = BF16 hi-half mask
    R4_S_MOV_B32_LIT     17, 4096                   ; s17 = pair stride (8 WGs * 512 threads)

    ; Initial pair index: v3 = tgid * 512 + tid_x
    R4_S_LSHL_B32        19, 2, R_IMM(9)            ; s19 = tgid * 512
    R4_V_ADD_NC_U32_E32  3, 19, 0                   ; v3 = pair

.pair_lp:
    ; Whole-WG exit when min pair (s19) >= half_N (s18)
    R4_S_CMP_LT_U32      19, 18
    R4_S_CBRANCH_SCC0    .all_done

    ; Per-lane bounds guard: pair < half_N (handles arbitrary even N)
    R4_V_CMP_GT_U32_E32  18, 3                      ; vcc = (half_N > pair)
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .next_pair

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 3             ; v1 = pair * 8 (F32 byte off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 3             ; v2 = pair * 4 (BF16 byte off)

    ; Copy base pointers for split-K loop
    R4_S_MOV_B32         20, 6
    R4_S_MOV_B32         21, 7
    R4_S_MOV_B32         22, 8
    R4_S_MOV_B32         23, 9

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = k = 0

.sk_lp:
    G1250_GLOBAL_LOAD_B64_DEV 8,  1, 20, 0
    G1250_GLOBAL_LOAD_B64_DEV 10, 1, 22, 0
    R4_S_ADD_CO_U32      20, 20, 12
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 12
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_CMP_LT_U32      13, 11
    R4_S_CBRANCH_SCC1    .sk_lp

    ; SwiGLU: y = (g * rcp(1.0 + exp2(-g * log2(e)))) * u
    R4_V_MUL_F32_E32     8, 14, 4
    R4_V_MUL_F32_E32     9, 14, 5
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_ADD_F32_E32     9, R_F1, 9
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_RCP_F32_E32     9, R_VSRC(9)
    R4_V_MUL_F32_E32     8, R_VSRC(4), 8
    R4_V_MUL_F32_E32     9, R_VSRC(5), 9
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6
    R4_V_MUL_F32_E32     9, R_VSRC(9), 7

    ; RNE BF16 pack
    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  8,  15, 8
    R4_V_ADD_NC_U32_E32  8,  R_VSRC(10), 8
    R4_V_LSHRREV_B32_E32 8,  R_IMM(16), 8

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  9,  15, 9
    R4_V_ADD_NC_U32_E32  9,  R_VSRC(11), 9
    R4_V_AND_B32_E32     9,  16, 9

    R4_V_OR_B32_E32      8, R_VSRC(8), 9
    G1250_GLOBAL_STORE_B32_DEV 2, 8, 4, 0

.next_pair:
    R4_S_MOV_B32         S_EXEC_LO, 24              ; restore EXEC
    R4_S_ADD_CO_U32      19, 19, 17                 ; s19 += 4096
    R4_V_ADD_NC_U32_E32  3, 17, 3                   ; v3 += 4096
    R4_S_BRANCH          .pair_lp

.all_done:
    R4_S_WAIT_STORECNT   0
    ; Optional wave completion signal at kernarg+0x30 (for bar=0 pipelined down_proj!)
    R4_S_LOAD_B64        4, 0, 48
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sw_no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.sw_no_sig:
    R4_S_ENDPGM
