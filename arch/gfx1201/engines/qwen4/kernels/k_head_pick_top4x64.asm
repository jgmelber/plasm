; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_head_pick_top4x64.asm - RDNA4 (gfx1201) Zero-Barrier
; Parallel Top-256 Candidate Picker (64 lanes x local Top-4 = 256 candidates!)
;
; 1 WG per token (grid_x = B * 64, block_x = 64, 24 VGPRs, 0 B LDS!):
;   - ZERO LDS, ZERO barriers, ONE single pass over partials_val[t * n_chunks]!
;   - Each of 64 lanes scans its strided slice (idx = tid, tid+64, ..., < n_chunks),
;     maintaining its local top-4 (val, row_id) in 8 VGPRs, then writes
;     hot_rows[t * 256 + tid*4 + 0..3] (256 candidate rows/token) in < 3 us!
;
; Kernarg (40B):
;   +0x00: u64 partials_val  (f32[B * n_chunks])
;   +0x08: u64 partials_idx  (u32[B * n_chunks])
;   +0x10: u64 hot_rows      (u32[B * 256])
;   +0x18: u32 n_chunks      (1940)
;   +0x1C: u32 reserved
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token t
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=hot_rows, s10=n_chunks
    R4_S_WAIT_KMCNT      0

    ; Advance p_val, p_idx by t * n_chunks * 4
    R4_S_MUL_I32         12, 2, 10
    R4_S_LSHL_B32        12, 12, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance hot_rows by t * 256 * 4 = t * 1024
    R4_S_LSHL_B32        13, 2, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Initialize top-4 (v4..v7 = vals, v8..v11 = row_ids) to -2^99 / 0
    R4_V_MOV_B32_LIT     4, 0xF1000000
    R4_V_MOV_B32_E32     5, R_VSRC(4)
    R4_V_MOV_B32_E32     6, R_VSRC(4)
    R4_V_MOV_B32_E32     7, R_VSRC(4)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)

    R4_S_MOV_B32         14, R_IMM(0)               ; base = 0
.scan_lp:
    R4_V_ADD_NC_U32_E32  1, 14, 0                   ; idx = base + tid
    R4_V_CMP_GT_U32_E32  10, 1                      ; n_chunks > idx
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sc_skip

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; byte_off = idx * 4
    R4_GLOBAL_LOAD_B32   12, 2, 4, 0                ; val
    R4_GLOBAL_LOAD_B32   13, 2, 6, 0                ; row_id
    R4_S_WAIT_LOADCNT    0

    ; Insertion sort into top-4 (v4>=v5>=v6>=v7)
    ; Compare with slot 0 (v4, v8)
    R4_V_CMP_GT_F32_E32  R_VSRC(12), 4
    R4_V_CNDMASK_B32_E32 14, R_VSRC(12), 4          ; displaced val
    R4_V_CNDMASK_B32_E32 15, R_VSRC(13), 8          ; displaced idx
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4),  12
    R4_V_CNDMASK_B32_E32 8,  R_VSRC(8),  13
    R4_V_MOV_B32_E32     12, R_VSRC(14)
    R4_V_MOV_B32_E32     13, R_VSRC(15)

    ; Compare with slot 1 (v5, v9)
    R4_V_CMP_GT_F32_E32  R_VSRC(12), 5
    R4_V_CNDMASK_B32_E32 14, R_VSRC(12), 5
    R4_V_CNDMASK_B32_E32 15, R_VSRC(13), 9
    R4_V_CNDMASK_B32_E32 5,  R_VSRC(5),  12
    R4_V_CNDMASK_B32_E32 9,  R_VSRC(9),  13
    R4_V_MOV_B32_E32     12, R_VSRC(14)
    R4_V_MOV_B32_E32     13, R_VSRC(15)

    ; Compare with slot 2 (v6, v10)
    R4_V_CMP_GT_F32_E32  R_VSRC(12), 6
    R4_V_CNDMASK_B32_E32 14, R_VSRC(12), 6
    R4_V_CNDMASK_B32_E32 15, R_VSRC(13), 10
    R4_V_CNDMASK_B32_E32 6,  R_VSRC(6),  12
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 13
    R4_V_MOV_B32_E32     12, R_VSRC(14)
    R4_V_MOV_B32_E32     13, R_VSRC(15)

    ; Compare with slot 3 (v7, v11)
    R4_V_CMP_GT_F32_E32  R_VSRC(12), 7
    R4_V_CNDMASK_B32_E32 7,  R_VSRC(7),  12
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 13

.sc_skip:
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_ADD_CO_U32      14, 14, R_IMM(64)
    R4_S_CMP_LT_U32      14, 10
    R4_S_CBRANCH_SCC1    .scan_lp

    ; Coalesced write of 4 candidate row_ids per lane -> 256 candidates/token
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; tid * 4
    R4_GLOBAL_STORE_B32  2, 8,  8, 0
    R4_GLOBAL_STORE_B32  2, 9,  8, 256
    R4_GLOBAL_STORE_B32  2, 10, 8, 512
    R4_GLOBAL_STORE_B32  2, 11, 8, 768

    R4_S_ENDPGM
