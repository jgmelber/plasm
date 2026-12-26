; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_head_pick_toph.asm - RDNA4 (gfx1201) Top-H Chunk Picker
;
; 1 WG per token (grid_x = B * 64, block_x = 64, 24 VGPRs, 8704 B LDS):
;   - Loads partials_val[t * n_chunks + 0..n_chunks-1] (n_chunks <= 2048) into LDS
;   - Iterates H times (H <= 256): each of 64 lanes finds max over its 32 slots,
;     then 64 -> 1 LDS reduction picks global winning chunk_id, writes:
;       hot_chunks[t * H + h] = win_chunk
;       hot_rows[t * H + h]   = partials_idx[t * n_chunks + win_chunk]
;     and masks lds_vals[win_chunk] = -2^99.
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[B * n_chunks])
;   +0x08: u64 partials_idx  (u32[B * n_chunks])
;   +0x10: u64 hot_chunks    (u32[B * H])
;   +0x18: u64 hot_rows      (u32[B * H])
;   +0x20: u32 n_chunks      (1940, <= 2048)
;   +0x24: u32 H             (e.g. 8, 16, 32, 128, 256)
;   +0x28: u64 reserved
;
; LDS layout (8704 B):
;   0..8191:    f32 vals[2048]
;   8192..8447: f32 red_val[64]
;   8448..8703: u32 red_idx[64]
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 8704, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token t
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=hot_c, s[10:11]=hot_r
    R4_S_LOAD_B64        12, 0, 32                  ; s12=n_chunks, s13=H
    R4_S_WAIT_KMCNT      0

    ; Advance pointers for token t
    R4_S_MUL_I32         14, 2, 12
    R4_S_LSHL_B32        14, 14, R_IMM(2)           ; t * n_chunks * 4
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         15, 2, 13
    R4_S_LSHL_B32        15, 15, R_IMM(2)           ; t * H * 4
    R4_S_ADD_CO_U32      8, 8, 15
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 15
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; --- Load n_chunks floats into LDS[0..8191], pad >= n_chunks with -2^99 ---
    R4_V_MOV_B32_LIT     1, 0xF1000000              ; v1 = -2^99
    R4_S_MOV_B32         16, R_IMM(0)               ; base = 0
    R4_S_MOV_B32_LIT     17, 2048
.ld_lp:
    R4_V_ADD_NC_U32_E32  2, 16, 0                   ; idx = base + tid
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2             ; byte_off = idx * 4
    R4_V_MOV_B32_E32     4, R_VSRC(1)               ; default = -2^99
    R4_V_CMP_GT_U32_E32  12, 2                      ; n_chunks > idx
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ld_oob
    R4_GLOBAL_LOAD_B32   4, 3, 4, 0
    R4_S_WAIT_LOADCNT    0
.ld_oob:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_DS_STORE_B32      3, 4, 0
    R4_S_ADD_CO_U32      16, 16, R_IMM(64)
    R4_S_CMP_LT_U32      16, 17
    R4_S_CBRANCH_SCC1    .ld_lp

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Precompute lane's red LDS offset: v10 = tid * 4
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 0

    ; --- Outer loop h = 0..H-1 ---
    R4_S_MOV_B32         18, R_IMM(0)               ; h = 0
.h_lp:
    ; Each lane scans 32 elements: idx = tid, tid+64, ..., tid+1984
    R4_V_MOV_B32_E32     5, R_VSRC(1)               ; best_val = -2^99
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; best_idx = 0
    R4_S_MOV_B32         16, R_IMM(0)               ; base = 0
.scan_lp:
    R4_V_ADD_NC_U32_E32  2, 16, 0                   ; idx = base + tid
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 2
    R4_DS_LOAD_B32       4, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(4), 5               ; val > best_val
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 4
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 2
    R4_S_ADD_CO_U32      16, 16, R_IMM(64)
    R4_S_CMP_LT_U32      16, 17
    R4_S_CBRANCH_SCC1    .scan_lp

    ; Store (best_val, best_idx) to red LDS
    R4_DS_STORE_B32      10, 5, 8192
    R4_DS_STORE_B32      10, 6, 8448
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 64 -> 1 reduction
    R4_S_MOV_B32         19, R_IMM(32)
.red_lp:
    R4_V_CMP_GT_U32_E32  19, 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 19, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 8192
    R4_DS_LOAD_B32       9, 7, 8448
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 8
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 9
    R4_DS_STORE_B32      10, 5, 8192
    R4_DS_STORE_B32      10, 6, 8448
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER
    R4_S_LSHR_B32        19, 19, R_IMM(1)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    ; Lane 0 writes hot_chunks[h], hot_rows[h], and masks LDS[win_chunk] = -2^99
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .w_skip
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 6            ; win_chunk * 4
    R4_DS_STORE_B32      11, 1, 0                   ; lds[win_chunk] = -2^99
    R4_GLOBAL_LOAD_B32   12, 11, 6, 0               ; win_row = partials_idx[win_chunk]
    R4_S_WAIT_LOADCNT    0
    R4_S_LSHL_B32        20, 18, R_IMM(2)           ; h * 4
    R4_V_MOV_B32_E32     13, 20
    R4_GLOBAL_STORE_B32  13, 6,  8,  0              ; hot_chunks[h] = win_chunk
    R4_GLOBAL_STORE_B32  13, 12, 10, 0              ; hot_rows[h]   = win_row
    R4_S_WAIT_DSCNT      0
.w_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 13
    R4_S_CBRANCH_SCC1    .h_lp

    R4_S_ENDPGM
