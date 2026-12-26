; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_head_verify_topk16_q4_0_b7.asm - RDNA4 (gfx1201)
; 64-CU Parallel Exact Q4_0 Rescore for 2-bit Head Screen (7 slots x 256 cands)
;
; 1 Wave32 per (slot in 0..6, cand in 0..255) = 1,792 Wave32s across 64 CUs!
;   - Loads row_id = hot_rows[slot * 256 + cand]
;   - Computes exact Q4_0 x Q8_1 dot over K=2048 (2 blocks/lane, single load wave!)
;   - Lane 0 stores (logit, row_id) at out_{val,idx}[slot * 1024 + cand]
;   - Lanes 1..3 pad out_val[slot * 1024 + cand + lane*256] = -2^99 so the
;     existing DF_KSLOT_TOPK16_S2 reduces all 7 x 1024 -> exact Top-16 in <8 us!
;
; Kernarg (40B):
;   +0x00: u64 out_val    (f32[7 * 1024], DF_ST_TOPK_PVAL)
;   +0x08: u64 out_idx    (u32[7 * 1024], DF_ST_TOPK_PIDX)
;   +0x10: u64 W_q4_0     (248320 * 1152 B, K=2048)
;   +0x18: u64 x_q8_1     (tokens 1..7, stride 2560 B)
;   +0x20: u64 hot_rows   (u32[7 * 256], tokens 1..7)
; Launch: block_x = 32, grid_x = (7 * 256) * 32, lds_bytes = 0, 32 VGPRs
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 40, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = slot * 256 + cand (0..1791)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=W, s[10:11]=x
    R4_S_LOAD_B64        12, 0, 32                  ; s[12:13]=hot_rows
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        14, 2, R_IMM(8)            ; s14 = slot (0..6)
    R4_S_MOV_B32_LIT     18, 255
    R4_S_AND_B32         15, 2, 18                  ; s15 = cand (0..255)

    ; Load row_id = hot_rows[tgid]
    R4_S_LSHL_B32        16, 2, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        17, 12, 0                  ; s17 = row_id
    R4_S_WAIT_KMCNT      0

    ; W_row = W_q4_0 + row_id * 1152
    R4_S_MOV_B32_LIT     18, 1152
    R4_S_MUL_I32         19, 17, 18
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; x_slot = x_q8_1 + slot * 2560
    R4_S_MOV_B32_LIT     18, 2560
    R4_S_MUL_I32         19, 14, 18
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Lane offsets for block b0 = lane (0..31) and b1 = lane + 32 (32..63)
    R4_V_MUL_LO_U32      1, R_VSRC(0), R_IMM(18)    ; v1 = lane * 18
    R4_V_MUL_LO_U32      2, R_VSRC(0), R_IMM(40)    ; v2 = lane * 40
    R4_S_MOV_B32_LIT     20, 0x0F0F0F0F
    R4_V_MOV_B32_LIT     3, 0xC1000000              ; -8.0f

    ; Load block b0 = lane (W + 0, X + 0)
    R4_GLOBAL_LOAD_U16   4,  1, 8, 0                ; W0.d
    R4_GLOBAL_LOAD_B128  8,  1, 8, 2                ; W0.qs[0..15]
    R4_GLOBAL_LOAD_B64   6,  2, 10, 0               ; X0.d, X0.s
    R4_GLOBAL_LOAD_B128  12, 2, 10, 8               ; X0.qs[0..15]
    R4_GLOBAL_LOAD_B128  16, 2, 10, 24              ; X0.qs[16..31]
    R4_S_WAIT_LOADCNT    0

    ; Block b0 dot -> v28
    R4_V_CVT_F32_F16_E32 4, R_VSRC(4)
    R4_V_LSHRREV_B32_E32 20, R_IMM(4), 8
    R4_V_LSHRREV_B32_E32 21, R_IMM(4), 9
    R4_V_LSHRREV_B32_E32 22, R_IMM(4), 10
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), 11
    R4_V_AND_B32_E32     20, 20, 20
    R4_V_AND_B32_E32     21, 20, 21
    R4_V_AND_B32_E32     22, 20, 22
    R4_V_AND_B32_E32     23, 20, 23
    R4_V_AND_B32_E32     8,  20, 8
    R4_V_AND_B32_E32     9,  20, 9
    R4_V_AND_B32_E32     10, 20, 10
    R4_V_AND_B32_E32     11, 20, 11

    R4_V_DOT4_I32_I8     24, R_VSRC(8),  R_VSRC(12), R_IMM(0)
    R4_V_DOT4_I32_I8     24, R_VSRC(9),  R_VSRC(13), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(10), R_VSRC(14), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(11), R_VSRC(15), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(20), R_VSRC(16), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(21), R_VSRC(17), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(22), R_VSRC(18), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(23), R_VSRC(19), R_VSRC(24)
    R4_V_CVT_F32_I32_E32 24, R_VSRC(24)
    R4_V_MUL_F32_E32     7, R_VSRC(3), 7            ; -8.0f * X0.s
    R4_V_FMA_F32         24, R_VSRC(24), R_VSRC(6), R_VSRC(7)
    R4_V_MUL_F32_E32     28, R_VSRC(4), 24          ; v28 = acc0

    ; Load block b1 = lane + 32 (W + 576, X + 1280)
    R4_GLOBAL_LOAD_U16   4,  1, 8, 576
    R4_GLOBAL_LOAD_B128  8,  1, 8, 578
    R4_GLOBAL_LOAD_B64   6,  2, 10, 1280
    R4_GLOBAL_LOAD_B128  12, 2, 10, 1288
    R4_GLOBAL_LOAD_B128  16, 2, 10, 1304
    R4_S_WAIT_LOADCNT    0

    ; Block b1 dot -> accumulate into v28
    R4_V_CVT_F32_F16_E32 4, R_VSRC(4)
    R4_V_LSHRREV_B32_E32 20, R_IMM(4), 8
    R4_V_LSHRREV_B32_E32 21, R_IMM(4), 9
    R4_V_LSHRREV_B32_E32 22, R_IMM(4), 10
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), 11
    R4_V_AND_B32_E32     20, 20, 20
    R4_V_AND_B32_E32     21, 20, 21
    R4_V_AND_B32_E32     22, 20, 22
    R4_V_AND_B32_E32     23, 20, 23
    R4_V_AND_B32_E32     8,  20, 8
    R4_V_AND_B32_E32     9,  20, 9
    R4_V_AND_B32_E32     10, 20, 10
    R4_V_AND_B32_E32     11, 20, 11

    R4_V_DOT4_I32_I8     24, R_VSRC(8),  R_VSRC(12), R_IMM(0)
    R4_V_DOT4_I32_I8     24, R_VSRC(9),  R_VSRC(13), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(10), R_VSRC(14), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(11), R_VSRC(15), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(20), R_VSRC(16), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(21), R_VSRC(17), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(22), R_VSRC(18), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(23), R_VSRC(19), R_VSRC(24)
    R4_V_CVT_F32_I32_E32 24, R_VSRC(24)
    R4_V_MUL_F32_E32     7, R_VSRC(3), 7
    R4_V_FMA_F32         24, R_VSRC(24), R_VSRC(6), R_VSRC(7)
    R4_V_FMAC_F32_E32    28, R_VSRC(4), 24          ; v28 = acc0 + acc1

    ; Wave32 sum -> lane 0 has exact logit!
    R4_WAVE32_SUM_F32    28, 29

    ; out_val/out_idx base for (slot, cand) = slot * 4096 + cand * 4
    R4_S_LSHL_B32        18, 14, R_IMM(12)          ; slot * 4096
    R4_S_LSHL_B32        19, 15, R_IMM(2)           ; cand * 4
    R4_S_ADD_CO_U32      18, 18, 19
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 18
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Lanes 0..3 write offsets {0, 1024, 2048, 3072}:
    ;   lane 0 -> (logit, row_id); lanes 1..3 -> (-2^99, 0) to pad 1024 for TOPK16_S2!
    R4_V_CMP_GT_U32_E32  R_IMM(4), 0                ; lane < 4
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_V_LSHLREV_B32_E32 25, R_IMM(10), 0           ; lane * 1024
    R4_V_MOV_B32_LIT     26, 0xF1000000             ; -2^99
    R4_V_MOV_B32_E32     27, R_IMM(0)               ; pad idx 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                ; lane == 0?
    R4_V_CNDMASK_B32_E32 26, R_VSRC(26), 28         ; lane 0 = logit, lanes 1..3 = -2^99
    R4_V_MOV_B32_E32     29, 17                     ; v29 = row_id
    R4_V_CNDMASK_B32_E32 27, R_VSRC(27), 29         ; lane 0 = row_id, lanes 1..3 = 0
    R4_GLOBAL_STORE_B32  25, 26, 4, 0
    R4_GLOBAL_STORE_B32  25, 27, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 22
    R4_S_ENDPGM
