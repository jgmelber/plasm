; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_head_verify_topk16_q4_0_b7.asm - RDNA4 (gfx1201)
; Exact Q4_0 Candidate Row Verifier + Exact Top-16 Extractor (B=7 draft slots)
;
; Pairs with k_head_screen_2bit_b8 + k_head_pick_top4x64 (256 candidates/tok)
; to replace full 286 MB Q4_0 draft LM head (783 us) with 2-bit screen +
; 256-row exact Q4_0 Top-16 (~435 us total -> -350 us/step)!
;
; Grid: 7 WGs (1 per draft slot t=0..6), block_x = 64 (2 Wave32s),
;       32 VGPRs, 2304 B LDS:
;   - Phase 1: Loads token t's Q8_1 block ONCE into v18..v27, loops r=0..255
;     evaluating exact Q4_0 dot product for row_id = hot_rows[t*256 + r],
;     writes wave sums to LDS [0..1023] (Wave0) and [1024..2047] (Wave1).
;   - Phase 2: Each of 64 lanes sums 4 rows (tid, tid+64, tid+128, tid+192)
;     into v4..v7 and caches hot_rows[0..255] in LDS [0..1023].
;   - Phase 3: 16 iterations of 5-step Wave32 ds_bpermute + 2-wave LDS max
;     extract exact descending Top-16 (val, row_id) -> coalesced 16-lane store.
;
; Kernarg (56B):
;   +0x00: u64 out_val       (f32[B * 16], stride 64 B/tok)
;   +0x08: u64 out_idx       (u32[B * 16], stride 64 B/tok)
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048)
;   +0x18: u64 x_q8_1_base   (B tokens, stride x_stride = 2560B)
;   +0x20: u64 hot_rows      (u32[B * K_cand])
;   +0x28: u32 K_cand        (<= 256, e.g. 256)
;   +0x2C: u32 x_stride      (2560)
;   +0x30: u64 reserved
;
; Launch: block_x = 64, grid_x = B * 64, lds_bytes = 2304
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 56, 2304, 32, 0, 0x80
times (256 - 64) db 0

; Wave32 argmax butterfly step using ds_bpermute_b32 (xor_mask = 64, 32, 16, 8, 4)
; Inputs: v8=val, v9=slot, v25=lane4=(tid&31)*4. Clobbers v1, v2, v3.
%macro WAVE32_ARGMAX_STEP 1
    R4_V_XOR_B32_E32     1, R_IMM(%1), 25
    R4_DS_BPERMUTE_B32   2, 1, 8
    R4_DS_BPERMUTE_B32   3, 1, 9
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(2), 8
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 2
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 3
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token t (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=o_val, s[6:7]=o_idx, s[8:9]=W, s[10:11]=x0
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=hot_rows, s14=K_cand, s15=x_stride
    R4_S_WAIT_KMCNT      0

    ; Advance out_val, out_idx to token t * 64
    R4_S_LSHL_B32        16, 2, R_IMM(6)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance x_q8_1 to token t
    R4_S_MUL_I32         16, 2, 15
    R4_S_ADD_CO_U32      10, 10, 16
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Advance hot_rows to token t * K_cand * 4
    R4_S_MUL_I32         17, 2, 14
    R4_S_LSHL_B32        17, 17, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 17
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Lane offsets
    R4_V_MUL_LO_U32      1,  R_VSRC(0), R_IMM(18)   ; v1 = tid * 18
    R4_V_MUL_LO_U32      16, R_VSRC(0), R_IMM(40)   ; v16 = tid * 40
    R4_V_LSHRREV_B32_E32 2,  R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2,  R_IMM(10), 2           ; v2 = wave * 1024
    R4_V_MOV_B32_LIT     17, 0xC1000000             ; -8.0f

    ; Load token t's Q8_1 block ONCE into v18..v27
    R4_GLOBAL_LOAD_B64   18, 16, 10, 0
    R4_GLOBAL_LOAD_B128  20, 16, 10, 8
    R4_GLOBAL_LOAD_B128  24, 16, 10, 24
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     19, R_VSRC(17), 19         ; -8.0f * sx

    R4_S_MOV_B32_LIT     24, 1152
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32         27, R_IMM(0)               ; r = 0
    R4_S_MOV_B32         30, R_IMM(0)               ; lds_off = r * 4

.row_lp:
    ; Load row_id = hot_rows[r] via scalar load
    R4_S_ADD_CO_U32      20, 12, 30
    R4_S_ADD_CO_CI_U32   21, 13, R_IMM(0)
    R4_S_LOAD_B32        22, 20, 0                  ; s22 = row_id
    R4_S_WAIT_KMCNT      0

    ; W_row = W_base + row_id * 1152
    R4_S_MUL_I32         23, 22, 24
    R4_S_ADD_CO_U32      20, 8, 23
    R4_S_ADD_CO_CI_U32   21, 9, R_IMM(0)

    R4_GLOBAL_LOAD_U16   3, 1, 20, 0
    R4_GLOBAL_LOAD_B128  4, 1, 20, 2
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 3, R_VSRC(3)
    R4_V_LSHRREV_B32_E32 8,  R_IMM(4), 4
    R4_V_LSHRREV_B32_E32 9,  R_IMM(4), 5
    R4_V_LSHRREV_B32_E32 10, R_IMM(4), 6
    R4_V_LSHRREV_B32_E32 11, R_IMM(4), 7
    R4_V_AND_B32_E32     8,  26, 8
    R4_V_AND_B32_E32     9,  26, 9
    R4_V_AND_B32_E32     10, 26, 10
    R4_V_AND_B32_E32     11, 26, 11
    R4_V_AND_B32_E32     4,  26, 4
    R4_V_AND_B32_E32     5,  26, 5
    R4_V_AND_B32_E32     6,  26, 6
    R4_V_AND_B32_E32     7,  26, 7

    R4_V_DOT4_I32_I8     12, R_VSRC(4),  R_VSRC(20), R_IMM(0)
    R4_V_DOT4_I32_I8     12, R_VSRC(5),  R_VSRC(21), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(6),  R_VSRC(22), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(7),  R_VSRC(23), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(8),  R_VSRC(24), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(9),  R_VSRC(25), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(10), R_VSRC(26), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(11), R_VSRC(27), R_VSRC(12)

    R4_V_CVT_F32_I32_E32 12, R_VSRC(12)
    R4_V_FMA_F32         12, R_VSRC(12), R_VSRC(18), R_VSRC(19)
    R4_V_MUL_F32_E32     12, R_VSRC(3),  12

    R4_WAVE32_SUM_F32    12, 13
    R4_S_AND_SAVEEXEC_B32 29, R_IMM(1)
    R4_V_ADD_NC_U32_E32  14, 30, 2
    R4_DS_STORE_B32      14, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 29

    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_ADD_CO_U32      30, 30, R_IMM(4)
    R4_S_CMP_LT_U32      27, 14
    R4_S_CBRANCH_SCC1    .row_lp

    ; ========================================================================
    ; Phase 2: Load 4 summed scores/lane into v4..v7 & cache hot_rows in LDS
    ; ========================================================================
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_MOV_B32_LIT     20, 0xF1000000             ; -2^99
    R4_V_ADD_NC_U32_E32  21, R_IMM(64), 0           ; tid + 64
    R4_S_MOV_B32_LIT     18, 128
    R4_V_ADD_NC_U32_E32  22, 18, 0                  ; tid + 128
    R4_S_MOV_B32_LIT     19, 192
    R4_V_ADD_NC_U32_E32  23, 19, 0                  ; tid + 192
    R4_V_AND_B32_E32     24, R_IMM(31), 0           ; lane_id
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 24           ; lane_id * 4
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 0            ; tid * 4
    R4_V_LSHRREV_B32_E32 27, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 27, R_IMM(3), 27           ; wave * 8 (0 or 8)
    R4_V_MOV_B32_E32     28, R_IMM(0)               ; constant 0

    ; Load Wave0 + Wave1 scores for r0..r3 + hot_rows[r0..r3]
    R4_DS_LOAD_B32       4,  26, 0
    R4_DS_LOAD_B32       8,  26, 1024
    R4_DS_LOAD_B32       5,  26, 256
    R4_DS_LOAD_B32       9,  26, 1280
    R4_DS_LOAD_B32       6,  26, 512
    R4_DS_LOAD_B32       10, 26, 1536
    R4_DS_LOAD_B32       7,  26, 768
    R4_DS_LOAD_B32       11, 26, 1792
    R4_GLOBAL_LOAD_B32   16, 26, 12, 0
    R4_GLOBAL_LOAD_B32   17, 26, 12, 256
    R4_GLOBAL_LOAD_B32   18, 26, 12, 512
    R4_GLOBAL_LOAD_B32   19, 26, 12, 768
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_S_BARRIER

    ; Sum Wave0 + Wave1 and mask out-of-bounds rows
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_V_CMP_GT_U32_E32  14, 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(20), 4
    R4_V_CMP_GT_U32_E32  14, 21
    R4_V_CNDMASK_B32_E32 5, R_VSRC(20), 5
    R4_V_CMP_GT_U32_E32  14, 22
    R4_V_CNDMASK_B32_E32 6, R_VSRC(20), 6
    R4_V_CMP_GT_U32_E32  14, 23
    R4_V_CNDMASK_B32_E32 7, R_VSRC(20), 7

    ; Cache hot_rows[0..255] in LDS [0..1023]
    R4_DS_STORE_B32      26, 16, 0
    R4_DS_STORE_B32      26, 17, 256
    R4_DS_STORE_B32      26, 18, 512
    R4_DS_STORE_B32      26, 19, 768
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Phase 3: Exact Descending Top-16 Extraction (k = 0..15, s22 = k*4)
    ; ========================================================================
    R4_S_MOV_B32         22, R_IMM(0)

.topk_lp:
    ; Local max over 4 elements -> (v8=val, v9=slot)
    R4_V_MOV_B32_E32     8, R_VSRC(4)
    R4_V_MOV_B32_E32     9, R_VSRC(0)
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 8
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 5
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 21
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 8
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 6
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 22
    R4_V_CMP_GT_F32_E32  R_VSRC(7), 8
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 7
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 23

    ; Wave32 argmax reduction (5 bpermute steps, ZERO barriers!)
    WAVE32_ARGMAX_STEP   64
    WAVE32_ARGMAX_STEP   32
    WAVE32_ARGMAX_STEP   16
    WAVE32_ARGMAX_STEP   8
    WAVE32_ARGMAX_STEP   4

    ; Lane 0 of each wave writes (val, slot) to LDS +2048 / +2056
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 24
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_DS_STORE_B32      27, 8, 2048
    R4_DS_STORE_B32      27, 9, 2052
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; All 64 lanes load Wave0 & Wave1 winners -> (v10=best_val, v11=best_slot)
    R4_DS_LOAD_B32       10, 28, 2048
    R4_DS_LOAD_B32       11, 28, 2052
    R4_DS_LOAD_B32       12, 28, 2056
    R4_DS_LOAD_B32       13, 28, 2060
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_CMP_GT_F32_E32  R_VSRC(12), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 12
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 13

    ; Mask winning slot in VGPRs v4..v7 to -2^99
    R4_V_CMP_EQ_U32_E32  R_VSRC(11), 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 20
    R4_V_CMP_EQ_U32_E32  R_VSRC(11), 21
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 20
    R4_V_CMP_EQ_U32_E32  R_VSRC(11), 22
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 20
    R4_V_CMP_EQ_U32_E32  R_VSRC(11), 23
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 20

    ; Thread 0 looks up row_id = lds[best_slot*4] and stores (best_val, row_id)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 15, R_IMM(2), 11
    R4_DS_LOAD_B32       15, 15, 0
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     14, 22                     ; k * 4
    R4_DS_STORE_B32      14, 10, 2112               ; out_val[k]
    R4_DS_STORE_B32      14, 15, 2176               ; out_idx[k]
    R4_S_MOV_B32         S_EXEC_LO, 28

    R4_S_ADD_CO_U32      22, 22, R_IMM(4)
    R4_S_CMP_LT_U32      22, R_IMM(64)
    R4_S_CBRANCH_SCC1    .topk_lp

    ; ========================================================================
    ; Phase 4: Coalesced 16-lane global store of token t's Top-16
    ; ========================================================================
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0               ; tid < 16
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_DS_LOAD_B32       10, 26, 2112
    R4_DS_LOAD_B32       11, 26, 2176
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  26, 10, 4, 0
    R4_GLOBAL_STORE_B32  26, 11, 6, 0
.done:
    R4_S_ENDPGM
