; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_lmhead_q4_0_b1_r128.asm - RDNA4 (gfx1201) Chunked R=128
; Q4_0 x Q8_1 LM Head (B=1 token, K=2048) + Fused Local Argmax
;
; 1 WG (block_x=64, 2 Wave32s) processes 128 output rows:
;   - 64 lanes x 1 Q4_0 block (32 elems) = ALL K=2048 elems, ZERO K-loop!
;   - Preloads 1 token's Q8_1 block ONCE into VGPRs (b64 + 2x b128)
;   - Software-pipelined row r+1 global_load_u16 + global_load_b128 behind
;     row r's Wave32 DPP reduction + LDS staging (ZERO barriers inside loop!)
;   - 1 barrier after 128 rows -> parallel 64-lane argmax -> lane 0 writes
;     partials_val[tgid] & partials_idx[tgid]
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[n_chunks])
;   +0x08: u64 partials_idx  (u32[n_chunks])
;   +0x10: u64 W_q4_0        (M * 1152 bytes, K=2048 = 64 Q4_0 blocks/row)
;   +0x18: u64 x_q8_1        (64 * 40 = 2560 bytes)
;   +0x20: u32 M             (vocab size, e.g. 65536)
;   +0x24: u32 n_chunks      (ceil(M / 128), e.g. 512)
;
; Launch: block_x = 64, grid_x = n_chunks * 64, lds_bytes = 1024
; VGPRs: 24 (v0..v23)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 1024, 24, 0, 0x80
times (256 - 64) db 0

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (chunk id)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W, s[10:11]=x
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M, s13=n_chunks
    R4_S_WAIT_KMCNT      0

    ; --- Compute row_base = tgid * 128, n_rows = min(M - row_base, 128) ---
    R4_S_LSHL_B32        16, 2, R_IMM(7)            ; s16 = row_base = tgid * 128
    R4_S_CMP_GE_U32      16, 12
    R4_S_CBRANCH_SCC1    .done

    R4_S_SUB_CO_U32      17, 12, 16                 ; s17 = M - row_base
    R4_S_MOV_B32_LIT     18, 128
    R4_S_CMP_LT_U32      17, 18
    R4_S_CBRANCH_SCC1    .nrows_ok
    R4_S_MOV_B32         17, 18
.nrows_ok:

    ; --- Advance W_q4_0 pointer to row_base * 1152 ---
    R4_S_MOV_B32_LIT     20, 1152
    R4_S_MUL_I32         21, 16, 20
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; --- Lane offsets ---
    ; v0 = tid (0..63)
    ; v1 = w_off = tid * 18
    ; v2 = lds_wave_base = (tid >> 5) * 512
    ; v3 = x_off = tid * 40 (temp for preload)
    R4_V_MUL_LO_U32      1, R_VSRC(0), R_IMM(18)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(9), 2             ; (tid >> 5) << 9 = 0 or 512
    R4_V_MUL_LO_U32      3, R_VSRC(0), R_IMM(40)

    ; --- Preload token 0's Q8_1 block ONCE into v13..v22 ---
    R4_GLOBAL_LOAD_B64   13, 3, 10, 0               ; v13=dx, v14=sx
    R4_GLOBAL_LOAD_B128  15, 3, 10, 8               ; v15..v18 = qx_lo[0..3]
    R4_GLOBAL_LOAD_B128  19, 3, 10, 24              ; v19..v22 = qx_hi[0..3]

    ; --- Issue row 0 Q4_0 weight loads ---
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0                 ; d_w (f16)
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2                 ; qs[0..3]
    R4_S_WAIT_LOADCNT    0

    ; Pre-multiply sx by -8.0f ONCE!
    R4_V_MUL_F32_LIT     14, 0xC1000000, 14

    ; --- Loop constants ---
    R4_S_MOV_B32_LIT     19, 0x0F0F0F0F
    R4_S_MOV_B32         18, R_IMM(0)               ; r = 0
    R4_S_MOV_B32         29, R_IMM(0)               ; lds_row_off = r * 4

    ; ========================================================================
    ; Main 128-row loop (ZERO barriers inside loop! Row r+1 prefetched!)
    ; ========================================================================
.row_loop:
    R4_S_WAIT_LOADCNT    0

    ; Unpack d_w and qs[0..3] -> v4..v7 (lo), v8..v11 (hi)
    R4_V_CVT_F32_F16_E32 3, R_VSRC(3)
    R4_V_LSHRREV_B32_E32 8,  R_IMM(4), 4
    R4_V_LSHRREV_B32_E32 9,  R_IMM(4), 5
    R4_V_LSHRREV_B32_E32 10, R_IMM(4), 6
    R4_V_LSHRREV_B32_E32 11, R_IMM(4), 7
    R4_V_AND_B32_E32     8,  19, 8
    R4_V_AND_B32_E32     9,  19, 9
    R4_V_AND_B32_E32     10, 19, 10
    R4_V_AND_B32_E32     11, 19, 11
    R4_V_AND_B32_E32     4,  19, 4
    R4_V_AND_B32_E32     5,  19, 5
    R4_V_AND_B32_E32     6,  19, 6
    R4_V_AND_B32_E32     7,  19, 7

    ; DP4A + FMA + scale -> v12
    R4_V_DOT4_I32_I8     12, R_VSRC(4),  R_VSRC(15), R_IMM(0)
    R4_V_DOT4_I32_I8     12, R_VSRC(5),  R_VSRC(16), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(6),  R_VSRC(17), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(7),  R_VSRC(18), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(8),  R_VSRC(19), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(9),  R_VSRC(20), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(10), R_VSRC(21), R_VSRC(12)
    R4_V_DOT4_I32_I8     12, R_VSRC(11), R_VSRC(22), R_VSRC(12)
    R4_V_CVT_F32_I32_E32 12, R_VSRC(12)
    R4_V_FMA_F32         12, R_VSRC(12), R_VSRC(13), R_VSRC(14)
    R4_V_MUL_F32_E32     12, R_VSRC(3),  12

    ; --- Prefetch row r+1 weights BEFORE Wave32 reduction + LDS store ---
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC0    .no_prefetch
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_U16   3, 1, 8, 0
    R4_GLOBAL_LOAD_B128  4, 1, 8, 2
.no_prefetch:

    ; --- Wave32 DPP reduction -> lane 0 of each wave ---
    R4_V_ADD_F32_DPP     12, 12, 12, 0x00B1
    R4_V_ADD_F32_DPP     12, 12, 12, 0x004E
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0164
    R4_V_ADD_F32_DPP     12, 12, 12, 0x0168
    R4_V_MOV_B32_E32     8, R_IMM(64)
    R4_DS_BPERMUTE_B32   8, 8, 12
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     12, R_VSRC(12), 8

    ; Lane 0 of Wave 0 writes LDS[0 + r*4], Wave 1 writes LDS[512 + r*4]
    R4_S_AND_SAVEEXEC_B32 28, R_IMM(1)
    R4_V_ADD_NC_U32_E32  8, 29, 2
    R4_DS_STORE_B32      8, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 28

    R4_S_ADD_CO_U32      29, 29, R_IMM(4)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .row_loop

    ; ========================================================================
    ; Single Barrier + Parallel 64-lane Local Argmax over 128 rows
    ; ========================================================================
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; lds_off0 = tid * 4
    R4_DS_LOAD_B32       4, 3, 0                    ; r0 wave0
    R4_DS_LOAD_B32       5, 3, 512                  ; r0 wave1
    R4_DS_LOAD_B32       6, 3, 256                  ; r1 wave0
    R4_DS_LOAD_B32       7, 3, 768                  ; r1 wave1
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 5            ; val0
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7            ; val1

    R4_V_MOV_B32_LIT     8, 0xF1000000
    R4_V_CMP_GT_U32_E32  17, 0                      ; r0 < n_rows
    R4_V_CNDMASK_B32_E32 4, R_VSRC(8), 4
    R4_V_ADD_NC_U32_E32  9, R_IMM(64), 0            ; r1 = tid + 64
    R4_V_CMP_GT_U32_E32  17, 9                      ; r1 < n_rows
    R4_V_CNDMASK_B32_E32 6, R_VSRC(8), 6

    R4_V_ADD_NC_U32_E32  10, 16, 0                  ; row_base + r0
    R4_V_ADD_NC_U32_E32  11, 16, 9                  ; row_base + r1

    R4_V_CMP_GT_F32_E32  R_VSRC(6), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4),  6           ; best_val
    R4_V_CNDMASK_B32_E32 5, R_VSRC(10), 11          ; best_idx

    R4_S_BARRIER

    ; Store 64 (val, idx) into LDS [0..255] and [256..511]
    R4_DS_STORE_B32      3, 4, 0
    R4_DS_STORE_B32      3, 5, 256
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 64 -> 1 tree reduction
    R4_S_MOV_B32         15, R_IMM(32)
.ar_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ar_skip
    R4_V_ADD_NC_U32_E32  8, 15, 0
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_LOAD_B32       6, 8, 0
    R4_DS_LOAD_B32       7, 8, 256
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(6), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 6
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 7
    R4_DS_STORE_B32      3, 4, 0
    R4_DS_STORE_B32      3, 5, 256
    R4_S_WAIT_DSCNT      0
.ar_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_lp

    ; Lane 0 writes partials_val[tgid], partials_idx[tgid]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        29, 2, R_IMM(2)
    R4_V_MOV_B32_E32     3,  29
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_GLOBAL_STORE_B32  3, 5, 6, 0

.done:
    R4_S_ENDPGM
