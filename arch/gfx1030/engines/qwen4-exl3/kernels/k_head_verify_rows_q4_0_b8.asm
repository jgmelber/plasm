; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_head_verify_rows_q4_0_b8.asm - RDNA4 (gfx1201) Exact Q4_0
; Candidate Row Verifier (1 WG per token, evaluates K arbitrary candidate rows)
;
; Grid: B WGs (e.g. 8 WGs), block_x = 64 (2 Wave32s), 32 VGPRs, 2048 B LDS:
;   - Loads token t's Q8_1 block ONCE into v18..v27 (ZERO activation reloads!)
;   - Loops over r = 0..K-1 (K <= 256): loads row_id = hot_rows[t * K + r],
;     evaluates exact Q4_0 row_id, writes wave sum to lds[wave*1024 + r*4]
;   - Single barrier -> 64-lane parallel argmax over K rows -> lane 0 writes
;     out_val[t] and out_idx[t] (exact vocab token ID)!
;
; Kernarg (56B):
;   +0x00: u64 out_val       (f32[B])
;   +0x08: u64 out_idx       (u32[B])
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048)
;   +0x18: u64 x_q8_1_base   (B tokens, stride x_stride = 2560B)
;   +0x20: u64 hot_rows      (u32[B * K_cand])
;   +0x28: u32 K_cand        (<= 256, e.g. 128 or 256)
;   +0x2C: u32 x_stride      (2560)
;   +0x30: u64 reserved
;
; Launch: block_x = 64, grid_x = B * 64, lds_bytes = 2048
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 56, 2048, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = token t
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=o_val, s[6:7]=o_idx, s[8:9]=W, s[10:11]=x0
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=hot_rows, s14=K_cand, s15=x_stride
    R4_S_WAIT_KMCNT      0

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

    ; Single barrier + 64-lane argmax over K_cand <= 256 rows
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_MOV_B32_LIT     20, 0xF1000000             ; best_val = -2^99
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; best_idx = 0
    R4_S_MOV_B32         27, R_IMM(0)               ; base = 0
.scan_lp:
    R4_V_ADD_NC_U32_E32  3, 27, 0                   ; r = base + tid
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 3             ; r * 4
    R4_V_CMP_GT_U32_E32  14, 3                      ; K_cand > r
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sc_skip
    R4_DS_LOAD_B32       6, 5, 0
    R4_DS_LOAD_B32       7, 5, 1024
    R4_GLOBAL_LOAD_B32   8, 5, 12, 0                ; row_id = hot_rows[r]
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 6
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 8
.sc_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_ADD_CO_U32      27, 27, R_IMM(64)
    R4_S_CMP_LT_U32      27, 14
    R4_S_CBRANCH_SCC1    .scan_lp

    R4_S_BARRIER
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0
    R4_DS_STORE_B32      3, 20, 0
    R4_DS_STORE_B32      3, 21, 256
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32         15, R_IMM(32)
.ar_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ar_skip
    R4_V_ADD_NC_U32_E32  8, 15, 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_LOAD_B32       9,  8, 0
    R4_DS_LOAD_B32       10, 8, 256
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(9), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 9
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 10
    R4_DS_STORE_B32      3, 20, 0
    R4_DS_STORE_B32      3, 21, 256
    R4_S_WAIT_DSCNT      0
.ar_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_lp

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        16, 2, R_IMM(2)
    R4_V_MOV_B32_E32     13, 16
    R4_GLOBAL_STORE_B32  13, 20, 4, 0
    R4_GLOBAL_STORE_B32  13, 21, 6, 0
.done:
    R4_S_ENDPGM
