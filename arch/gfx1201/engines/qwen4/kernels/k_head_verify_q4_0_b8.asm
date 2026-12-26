; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_head_verify_q4_0_b8.asm - RDNA4 (gfx1201) Exact Q4_0
; Candidate Chunk Verifier (1 WG per hot chunk, 128 exact Q4_0 rows/WG)
;
; Grid: (B * H) WGs, block_x = 64 (2 Wave32s), 32 VGPRs, 1024 B LDS:
;   - ZERO barriers in the 128-row loop!
;   - Loads token t's Q8_1 block ONCE into v18..v27 (ZERO activation reloads!)
;   - Each wave writes row r's Wave32 sum to lds[wave*512 + r*4]
;   - Single barrier after 128 rows -> 64-lane parallel argmax -> lane 0 writes
;     verify_val[tgid] and verify_idx[tgid]
;
; Kernarg (56B):
;   +0x00: u64 verify_val    (f32[B * H])
;   +0x08: u64 verify_idx    (u32[B * H])
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048)
;   +0x18: u64 x_q8_1_base   (B tokens, stride x_stride = 2560B)
;   +0x20: u64 hot_chunks    (u32[B * H])
;   +0x28: u32 M             (248320)
;   +0x2C: u32 H_log2        (e.g. 3 for H=8, 4 for H=16, 5 for H=32)
;   +0x30: u32 x_stride      (2560)
;   +0x34: u32 reserved
;
; Launch: block_x = 64, grid_x = (B * H) * 64, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 56, 1024, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. B*H - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=v_val, s[6:7]=v_idx, s[8:9]=W, s[10:11]=x0
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=hot_chunks, s14=M, s15=H_log2
    R4_S_LOAD_B32        16, 0, 48                  ; s16=x_stride
    R4_S_WAIT_KMCNT      0

    ; t = tgid >> H_log2
    R4_S_LSHR_B32        17, 2, 15                  ; s17 = t
    R4_S_MUL_I32         18, 17, 16                 ; t * x_stride
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; s[10:11] = x_q8_1[t]

    ; Load chunk_id = hot_chunks[tgid]
    R4_S_LSHL_B32        19, 2, R_IMM(2)            ; tgid * 4
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        20, 12, 0                  ; s20 = chunk_id
    R4_S_WAIT_KMCNT      0

    ; row_base = chunk_id * 128, n_rows = min(M - row_base, 128)
    R4_S_LSHL_B32        21, 20, R_IMM(7)           ; s21 = row_base
    R4_S_SUB_CO_U32      22, 14, 21
    R4_S_MOV_B32_LIT     23, 128
    R4_S_CMP_LT_U32      22, 23
    R4_S_CBRANCH_SCC1    .nr_ok
    R4_S_MOV_B32         22, 23
.nr_ok:

    ; Advance W_q4_0 pointer to row_base * 1152
    R4_S_MOV_B32_LIT     24, 1152
    R4_S_MUL_I32         25, 21, 24
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Lane offsets
    R4_V_MUL_LO_U32      1,  R_VSRC(0), R_IMM(18)   ; v1 = tid * 18
    R4_V_MUL_LO_U32      16, R_VSRC(0), R_IMM(40)   ; v16 = tid * 40
    R4_V_LSHRREV_B32_E32 2,  R_IMM(5), 0            ; v2 = wave (0 or 1)
    R4_V_LSHLREV_B32_E32 2,  R_IMM(9), 2            ; v2 = wave * 512
    R4_V_MOV_B32_LIT     17, 0xC1000000             ; v17 = -8.0f

    ; Load token t's Q8_1 block ONCE into v18..v27!
    R4_GLOBAL_LOAD_B64   18, 16, 10, 0
    R4_GLOBAL_LOAD_B128  20, 16, 10, 8
    R4_GLOBAL_LOAD_B128  24, 16, 10, 24

    ; Prefetch row 0 Q4_0 weights
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2
    R4_S_WAIT_LOADCNT    0

    ; Precompute v19 = -8.0f * sx ONCE!
    R4_V_MUL_F32_E32     19, R_VSRC(17), 19

    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32         27, R_IMM(0)               ; r = 0
    R4_S_MOV_B32         30, R_IMM(0)               ; lds_off = r * 4

.row_lp:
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

    ; Prefetch row r+1 BEFORE Wave32 reduction!
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_LT_U32      27, 22
    R4_S_CBRANCH_SCC0    .no_pf
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2
.no_pf:

    ; Wave32 reduction -> lane 0 of each wave stores to lds[wave*512 + r*4]
    R4_WAVE32_SUM_F32    12, 13
    R4_S_AND_SAVEEXEC_B32 29, R_IMM(1)
    R4_V_ADD_NC_U32_E32  14, 30, 2
    R4_DS_STORE_B32      14, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 29

    R4_S_ADD_CO_U32      30, 30, R_IMM(4)
    R4_S_CMP_LT_U32      27, 22
    R4_S_CBRANCH_SCC0    .done_rows
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .row_lp

.done_rows:
    ; Single barrier + 64-lane parallel argmax over 128 rows
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; tid * 4
    R4_V_MOV_B32_LIT     20, 0xF1000000             ; -2^99
    R4_V_ADD_NC_U32_E32  21, R_IMM(64), 0           ; r1 = tid + 64
    R4_V_ADD_NC_U32_E32  22, 21, 0                  ; row_base + tid (WAIT: s21 is row_base!)
    R4_V_ADD_NC_U32_E32  23, 21, 21                 ; row_base + r1

    R4_DS_LOAD_B32       4, 3, 0                    ; wave0[r0]
    R4_DS_LOAD_B32       5, 3, 512                  ; wave1[r0]
    R4_DS_LOAD_B32       6, 3, 256                  ; wave0[r1]
    R4_DS_LOAD_B32       7, 3, 768                  ; wave1[r1]
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7

    R4_V_CMP_GT_U32_E32  22, 0
    R4_V_CNDMASK_B32_E32 4, R_VSRC(20), 4
    R4_V_CMP_GT_U32_E32  22, 21
    R4_V_CNDMASK_B32_E32 6, R_VSRC(20), 6

    R4_V_CMP_GT_F32_E32  R_VSRC(6), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 6
    R4_V_CNDMASK_B32_E32 12, R_VSRC(22), 23

    R4_S_BARRIER
    R4_DS_STORE_B32      3, 4,  0
    R4_DS_STORE_B32      3, 12, 256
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
    R4_V_CMP_GT_F32_E32  R_VSRC(9), 4
    R4_V_CNDMASK_B32_E32 4,  R_VSRC(4),  9
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), 10
    R4_DS_STORE_B32      3, 4,  0
    R4_DS_STORE_B32      3, 12, 256
    R4_S_WAIT_DSCNT      0
.ar_skip:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_lp

    ; Lane 0 writes verify_val[tgid], verify_idx[tgid]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     13, 19                     ; tgid * 4
    R4_GLOBAL_STORE_B32  13, 4,  4, 0
    R4_GLOBAL_STORE_B32  13, 12, 6, 0
.done:
    R4_S_ENDPGM
