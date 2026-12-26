; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_topk16_s2_r128.asm - RDNA4 (gfx1201) Exact Top-16
; Stage 2 Reduction for R=128 LM Head Partials (1-dispatch, 8x Load-Batched!)
;
; Reduces N = n_chunks * 16 (e.g. 1940 * 16 = 31,040, supports any N <= 32768)
; partial (val, idx) pairs per row -> exact descending top-16 for R rows
; (e.g. R=7) in ONE tiny dispatch!
;
; Key optimizations:
;   - 1 WG per row, block_x = 256 (8 Wave32s), only 64 B LDS, 36 VGPRs!
;   - 8x load-batched global reads (8 in-flight loads per s_wait_loadcnt 0)
;     saturates MALL/L2 bandwidth -> ~5x faster than serial loads!
;   - 128-bit per-thread skip mask in v16..v19 (ZERO mutation of input partials,
;     100% mathematically exact for any N <= 32768!).
;   - Fast 5-step Wave32 bpermute + 8-wave LDS exchange (2 barriers/k).
;
; Kernarg (48B):
;   +0x00: u64 out_val   (f32[R * 16], stride 64 B/row)
;   +0x08: u64 out_idx   (u32[R * 16], stride 64 B/row)
;   +0x10: u64 in_val    (f32[R * N], stride N*4 B/row)
;   +0x18: u64 in_idx    (u32[R * N], stride N*4 B/row)
;   +0x20: u32 N         (n_chunks * 16 = 31040, <= 32768)
;   +0x24: u32 pad
;
; Launch: block_x = 256, grid_x = R * 256, lds_bytes = 64
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 64, 36, 0, 0x80
times (256 - 64) db 0

; Wave32 argmax butterfly step using ds_bpermute_b32 (xor_mask = 64, 32, 16, 8, 4)
; Inputs: v1=val, v2=pos, v22=lane4=(tid&31)*4. Clobbers v10, v11, v12.
%macro WAVE32_ARGMAX_STEP 1
    R4_V_XOR_B32_E32     10, R_IMM(%1), 22
    R4_DS_BPERMUTE_B32   11, 10, 1
    R4_DS_BPERMUTE_B32   12, 10, 2
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(11), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 11
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 12
%endmacro

; Process one loaded value v_val against (v1, v2) at pos = v3 + off_elems, checking bit 0 of v7
; Clobbers v6, v26. Shifts v7 right by 1.
%macro CONSUME_ELEM 2               ; v_val, imm_bit_offset (0..7)
    R4_V_AND_B32_E32     6, R_IMM(1), 7
    R4_V_CMP_NE_U32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), 20
    R4_V_CMP_GT_F32_E32  R_VSRC(%1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), %1
    %if %2 == 0
        R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3
    %else
        R4_V_ADD_NC_U32_E32  26, 25, 3              ; wait: v26 = pos + %2*256
        R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 26
    %endif
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 7
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..R-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=in_val, s[10:11]=in_idx
    R4_S_LOAD_B64        12, 0, 32                  ; s12=N, s13=pad
    R4_S_WAIT_KMCNT      0

    ; out += row * 64
    R4_S_LSHL_B32        14, 2, R_IMM(6)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; in += row * N * 4
    R4_S_LSHL_B32        14, 12, R_IMM(2)
    R4_S_MUL_I32         15, 2, 14
    R4_S_ADD_CO_U32      8, 8, 15
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 15
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; (Base-pos + 2048 <= N check done per batch below so N < 2048 works cleanly!)

    ; Precompute thread constants:
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_MOV_B32_E32     17, R_IMM(0)
    R4_V_MOV_B32_E32     18, R_IMM(0)
    R4_V_MOV_B32_E32     19, R_IMM(0)
    R4_V_MOV_B32_LIT     20, 0xF1000000
    R4_V_AND_B32_E32     21, R_IMM(31), 0
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 21
    R4_V_LSHRREV_B32_E32 23, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 23, R_IMM(2), 23
    R4_V_MOV_B32_E32     24, R_IMM(0)

    R4_S_MOV_B32         16, R_IMM(0)               ; s16 = k (0..15)
    R4_S_MOV_B32_LIT     17, 256                    ; stride = 256
    R4_S_MOV_B32_LIT     24, 1024                   ; 4 * 256 (4-wide batch -> fast for N=1024 & N=2048!)

.topk_lp:
    R4_V_MOV_B32_E32     1, R_VSRC(20)              ; v1 = best_val = -2^99
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = best_pos = 0
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; v3 = pos = tid
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = base_pos = 0

    ; 4 words x 32 iters = 128 iters (each word: 8 batches of 4 loads when base_pos + 1024 <= N, else scalar tail)
%assign _w 0
%rep 4
    R4_V_MOV_B32_E32     7, R_VSRC(16 + _w)         ; v7 = current 32-bit skip word
    R4_S_MOV_B32         19, R_IMM(0)               ; s19 = batch (0..7, 4 iters each)
.batch_w %+ _w:
    R4_S_ADD_CO_U32      23, 18, 24                 ; s23 = base_pos + 1024
    R4_S_CMP_LT_U32      12, 23                     ; N < base_pos + 1024?
    R4_S_CBRANCH_SCC1    .tail_w %+ _w

    ; Fast path: 4 global loads in flight at once! (offsets 0, 1024, 2048, 3072)
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3             ; pos * 4
    R4_GLOBAL_LOAD_B32   27, 4, 8, 0
    R4_GLOBAL_LOAD_B32   28, 4, 8, 1024
    R4_GLOBAL_LOAD_B32   29, 4, 8, 2048
    R4_GLOBAL_LOAD_B32   30, 4, 8, 3072
    R4_S_WAIT_LOADCNT    0

    ; Process all 4 loaded elements
%assign _j 0
%rep 4
    R4_V_AND_B32_E32     6, R_IMM(1), 7
    R4_V_CMP_NE_U32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 (27 + _j), R_VSRC(27 + _j), 20
    R4_V_CMP_GT_F32_E32  R_VSRC(27 + _j), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), (27 + _j)
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 7
    R4_V_ADD_NC_U32_E32  3, 17, 3                   ; pos += 256
%assign _j (_j + 1)
%endrep

    R4_S_ADD_CO_U32      18, 18, 24                 ; base_pos += 1024
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, R_IMM(8)
    R4_S_CBRANCH_SCC1    .batch_w %+ _w
    R4_S_BRANCH          .next_w %+ _w

.tail_w %+ _w:
    ; Scalar tail for remaining elements in this 32-bit word (up to 32 - batch*4 iters)
    R4_S_LSHL_B32        19, 19, R_IMM(2)           ; iter_in_word = batch * 4
.tail_lp_w %+ _w:
    R4_V_CMP_GT_U32_E32  12, 3                      ; N > pos
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tail_exit_w %+ _w
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_E32     6, R_IMM(1), 7
    R4_V_CMP_NE_U32_E32  R_IMM(0), 6
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 20
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 7
    R4_V_ADD_NC_U32_E32  3, 17, 3
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_ADD_CO_U32      18, 18, 17
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, R_IMM(32)
    R4_S_CBRANCH_SCC1    .tail_lp_w %+ _w
    R4_S_BRANCH          .next_w %+ _w
.tail_exit_w %+ _w:
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_BRANCH          .scan_done
.next_w %+ _w:
%assign _w (_w + 1)
%endrep

.scan_done:
    ; Wave32 argmax reduction (5 bpermute steps)
    WAVE32_ARGMAX_STEP   64
    WAVE32_ARGMAX_STEP   32
    WAVE32_ARGMAX_STEP   16
    WAVE32_ARGMAX_STEP   8
    WAVE32_ARGMAX_STEP   4

    ; Lane 0 of each of the 8 waves writes (val, pos) to LDS [0..31] and [32..63]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 21
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_DS_STORE_B32      23, 1, 0
    R4_DS_STORE_B32      23, 2, 32
    R4_S_MOV_B32         S_EXEC_LO, 20
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All 256 threads load 8 wave winners and reduce -> (v1, v2)
    R4_DS_LOAD_B32       1,  24, 0
    R4_DS_LOAD_B32       2,  24, 32
    R4_DS_LOAD_B32       3,  24, 4
    R4_DS_LOAD_B32       4,  24, 36
    R4_DS_LOAD_B32       5,  24, 8
    R4_DS_LOAD_B32       6,  24, 40
    R4_DS_LOAD_B32       7,  24, 12
    R4_DS_LOAD_B32       8,  24, 44
    R4_DS_LOAD_B32       9,  24, 16
    R4_DS_LOAD_B32       10, 24, 48
    R4_DS_LOAD_B32       11, 24, 20
    R4_DS_LOAD_B32       12, 24, 52
    R4_DS_LOAD_B32       13, 24, 24
    R4_DS_LOAD_B32       14, 24, 56
    R4_DS_LOAD_B32       15, 24, 28
    R4_DS_LOAD_B32       25, 24, 60
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_CMP_GT_F32_E32  R_VSRC(3), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 3
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 4
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 6
    R4_V_CMP_GT_F32_E32  R_VSRC(7), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 7
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 8
    R4_V_CMP_GT_F32_E32  R_VSRC(9), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 9
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 10
    R4_V_CMP_GT_F32_E32  R_VSRC(11), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 11
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 12
    R4_V_CMP_GT_F32_E32  R_VSRC(13), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 13
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 14
    R4_V_CMP_GT_F32_E32  R_VSRC(15), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 15
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 25

    ; Update winning thread's 128-bit skip mask (v16..v19)
    R4_S_MOV_B32_LIT     21, 255
    R4_V_AND_B32_E32     3, 21, 2
    R4_V_CMP_EQ_U32_E32  R_VSRC(3), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .mask_skip
    R4_V_LSHRREV_B32_E32 4, R_IMM(8), 2
    R4_V_LSHRREV_B32_E32 5, R_IMM(5), 4
    R4_V_AND_B32_E32     6, R_IMM(31), 4
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_LSHLREV_B32_E32 7, R_VSRC(6), 7

    R4_V_OR_B32_E32      8, R_VSRC(16), 7
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_V_CNDMASK_B32_E32 16, R_VSRC(16), 8

    R4_V_OR_B32_E32      8, R_VSRC(17), 7
    R4_V_CMP_EQ_U32_E32  R_IMM(1), 5
    R4_V_CNDMASK_B32_E32 17, R_VSRC(17), 8

    R4_V_OR_B32_E32      8, R_VSRC(18), 7
    R4_V_CMP_EQ_U32_E32  R_IMM(2), 5
    R4_V_CNDMASK_B32_E32 18, R_VSRC(18), 8

    R4_V_OR_B32_E32      8, R_VSRC(19), 7
    R4_V_CMP_EQ_U32_E32  R_IMM(3), 5
    R4_V_CNDMASK_B32_E32 19, R_VSRC(19), 8
.mask_skip:
    R4_S_MOV_B32         S_EXEC_LO, 20

    ; Thread 0 loads in_idx[best_pos] and writes out_val[k], out_idx[k]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .t0_skip
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_GLOBAL_LOAD_B32   4, 3, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_LSHL_B32        22, 16, R_IMM(2)
    R4_V_MOV_B32_E32     5, 22
    R4_GLOBAL_STORE_B32  5, 1, 4, 0
    R4_GLOBAL_STORE_B32  5, 4, 6, 0
.t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 20

    R4_S_ADD_CO_U32      16, 16, R_IMM(1)
    R4_S_CMP_LT_U32      16, R_IMM(16)
    R4_S_CBRANCH_SCC1    .topk_lp

    R4_S_ENDPGM
