; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_topk16_s1.asm - RDNA4 (gfx1201) Top-16 Stage 1
;
; Processes R rows (e.g. 7 mask rows) x 64 WGs/row = 448 WGs in ONE dispatch.
; Each WG (block_x=256) scans logits[row, 0..V-1] with stride 16384 (coalesced!),
; maintains top-2 per thread -> 512 candidates in LDS -> extracts exact top-16
; (val, idx) per WG into out_val[row*1024 + wg*16 + k], out_idx[...].
;
; LDS layout (6144 bytes):
;   +0x0000: pool_val[512]   (2048 B)
;   +0x0800: pool_idx[512]   (2048 B)
;   +0x1000: red_val[256]    (1024 B)
;   +0x1400: red_slot[256]   (1024 B)
;
; Kernarg (32B):
;   +0x00: u64 out_val   (f32[R * 64 * 16])
;   +0x08: u64 out_idx   (u32[R * 64 * 16])
;   +0x10: u64 logits    (f32[R * V], starting at row 0 of the R rows)
;   +0x18: u32 V         (vocab size = 248320)
;   +0x1C: u32 pad
;
; Launch: block_x = 256, grid_x = (R * 64) * 256, lds_bytes = 6144
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 32, 6144, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = row * 64 + wg
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_val, s[6:7]=out_idx, s[8:9]=logits, s10=V
    R4_S_WAIT_KMCNT      0

    ; row = tgid >> 6, wg = tgid & 63
    R4_S_LSHR_B32        11, 2, R_IMM(6)            ; s11 = row
    R4_S_AND_B32         12, 2, R_IMM(63)           ; s12 = wg

    ; logits += row * V * 4
    R4_S_LSHL_B32        13, 10, R_IMM(2)           ; V * 4
    R4_S_MUL_I32         14, 11, 13                 ; row * V * 4
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; out_val/out_idx += tgid * 16 * 4 = tgid << 6
    R4_S_LSHL_B32        14, 2, R_IMM(6)
    R4_S_ADD_CO_U32      4, 4, 14
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Per-thread top-2 scan: idx = wg*256 + tid, stride = 16384
    R4_S_LSHL_B32        15, 12, R_IMM(8)           ; wg * 256
    R4_S_MOV_B32_LIT     16, 16384                  ; stride = 64 * 256
    R4_V_MOV_B32_LIT     1, 0xF1000000              ; v1 = top1_val
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = top1_idx
    R4_V_MOV_B32_LIT     10, 0xF1000000             ; v10 = top2_val
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = top2_idx
    R4_V_ADD_NC_U32_E32  3, 15, 0                   ; v3 = idx

.scan_lp:
    R4_V_CMP_GT_U32_E32  10, 3                      ; V > idx
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .scan_exit
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 3
    R4_GLOBAL_LOAD_B32   5, 4, 8, 0                 ; v5 = logits[idx]
    R4_S_WAIT_LOADCNT    0

    ; If v5 > v1 (new top1): demote old top1 -> top2, set top1 = (v5, v3)
    ; Else if v5 > v10 (new top2): set top2 = (v5, v3)
    R4_V_CMP_GT_F32_E32  R_VSRC(5), 1               ; vcc = (v5 > v1)
    R4_V_CNDMASK_B32_E32 12, R_VSRC(5), 1           ; v12 = cand for top2 (old v1 if v5>v1 else v5)
    R4_V_CNDMASK_B32_E32 13, R_VSRC(3), 2           ; v13 = cand idx for top2
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 5            ; v1 = max(v1, v5)
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 3            ; v2 = argmax(v1, v5)

    R4_V_CMP_GT_F32_E32  R_VSRC(12), 10             ; vcc = (v12 > v10)
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 12
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 13

    R4_V_ADD_NC_U32_E32  3, 16, 3
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BRANCH          .scan_lp
.scan_exit:
    R4_S_MOV_B32         S_EXEC_LO, 17

    ; Store 512 candidates into LDS pool: [0..255] = top1, [256..511] = top2
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 0             ; v6 = tid * 4
    R4_DS_STORE_B32      6, 1, 0                    ; pool_val[tid]
    R4_DS_STORE_B32      6, 10, 1024                ; pool_val[256 + tid]
    R4_DS_STORE_B32      6, 2, 2048                 ; pool_idx[tid]
    R4_DS_STORE_B32      6, 11, 3072                ; pool_idx[256 + tid]
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Extract top-16 via 16 iterations of 256-thread WG argmax
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = k (0..15)
    R4_V_ADD_NC_U32_E32  14, R_IMM(0), 0            ; v14 = tid
    R4_S_MOV_B32_LIT     19, 256
    R4_V_ADD_NC_U32_E32  15, 19, 0                  ; v15 = tid + 256

.topk_lp:
    ; Load pool_val[tid] and pool_val[tid + 256], pick max -> (v1, v2=slot)
    R4_DS_LOAD_B32       1, 6, 0
    R4_DS_LOAD_B32       8, 6, 1024
    R4_S_WAIT_DSCNT      0
    R4_V_MOV_B32_E32     2, R_VSRC(14)              ; slot = tid
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 15

    R4_DS_STORE_B32      6, 1, 4096                 ; red_val[tid]
    R4_DS_STORE_B32      6, 2, 5120                 ; red_slot[tid]
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 8-step tree reduction (128 .. 1)
    R4_S_MOV_B32_LIT     15, 128
.red_lp:
    R4_V_CMP_GT_U32_E32  15, 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  7, 15, 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_LOAD_B32       8, 7, 4096
    R4_DS_LOAD_B32       9, 7, 5120
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(8), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 8
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 9
    R4_DS_STORE_B32      6, 1, 4096
    R4_DS_STORE_B32      6, 2, 5120
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    ; Thread 0 writes winner (v1, pool_idx[v2]) to global & masks pool_val[v2] = -inf
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .t0_skip
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 2             ; winner_slot * 4
    R4_DS_LOAD_B32       8, 7, 2048                 ; v8 = pool_idx[winner_slot]
    R4_V_MOV_B32_LIT     9, 0xF1000000
    R4_DS_STORE_B32      7, 9, 0                    ; pool_val[winner_slot] = -inf
    R4_S_WAIT_DSCNT      0
    R4_S_LSHL_B32        20, 18, R_IMM(2)           ; k * 4
    R4_V_MOV_B32_E32     7, 20
    R4_GLOBAL_STORE_B32  7, 1, 4, 0                 ; out_val[k]
    R4_GLOBAL_STORE_B32  7, 8, 6, 0                 ; out_idx[k]
.t0_skip:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, R_IMM(16)
    R4_S_CBRANCH_SCC1    .topk_lp

    R4_S_ENDPGM
