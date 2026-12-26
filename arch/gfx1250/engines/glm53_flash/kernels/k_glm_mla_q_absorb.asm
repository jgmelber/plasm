; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_mla_q_absorb.asm - gfx1250-strict MLA Q Absorption
;
; Computes q_abs[h, r] = sum_{d=0..255} q[h, d] * W_K[h, d, r]
; where W_K[h] is rows (512*h .. 512*h + 255) of kv_b_proj (BF16 [32768, 512]).
; Parallelism: 1 WG (64 threads) per (h, r_blk) where r_blk in 0..7 (8*64 = 512).
;   tgid = h * 8 + r_blk (0..511), each thread owns one r = r_blk*64 + tid!
;   Loops d = 0..255: scalar-broadcast q[h, d], each thread reads W_K[h, d, r]!
;   Coalesced BF16 reads across 64 consecutive r columns!
;
; Kernarg (24B):
;   +0x00: u64 q_abs_out  (f32[64, 512])
;   +0x08: u64 q_in       (f32[64, 256])
;   +0x10: u64 kvb_bf16   (bf16[32768, 512])
; Launch: block_x = 64, grid_x = 512 * 64 (32768), lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 24, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..511)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=q_abs, s[6:7]=q, s[8:9]=kvb
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        10, 2, R_IMM(3)            ; s10 = h = tgid >> 3 (0..63)
    R4_S_AND_B32         11, 2, R_IMM(7)            ; s11 = r_blk = tgid & 7 (0..7)

    ; q_in += h * 256 * 4 = h << 10
    R4_S_LSHL_B32        12, 10, R_IMM(10)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; kvb_bf16 += h * 512 * 512 * 2 = h << 19 (524288 B per head!)
    R4_S_LSHL_B32        12, 10, R_IMM(19)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; r = r_blk * 64 + tid
    R4_S_LSHL_B32        13, 11, R_IMM(6)
    R4_V_ADD_NC_U32_E32  1, 13, 0                   ; v1 = r (0..511)
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 1             ; v2 = r * 2 (BF16 col offset)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = acc

    R4_S_MOV_B32         14, R_IMM(0)               ; d = 0
    R4_S_MOV_B32_LIT     15, 256
    R4_S_MOV_B32_LIT     16, 4096                   ; 4 kvb rows = 4 * 1024 B

.d_lp:
    R4_S_LOAD_B128       20, 6, 0                   ; s[20:23] = q[h, d..d+3]
    R4_GLOBAL_LOAD_U16   4, 2, 8, 0                 ; W_K[h, d+0, r]
    R4_GLOBAL_LOAD_U16   5, 2, 8, 1024              ; W_K[h, d+1, r]
    R4_GLOBAL_LOAD_U16   6, 2, 8, 2048              ; W_K[h, d+2, r]
    R4_GLOBAL_LOAD_U16   7, 2, 8, 3072              ; W_K[h, d+3, r]
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), 4
    R4_V_FMAC_F32_E32    3, 20, 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(16), 5
    R4_V_FMAC_F32_E32    3, 21, 5
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6
    R4_V_FMAC_F32_E32    3, 22, 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 7
    R4_V_FMAC_F32_E32    3, 23, 7

    R4_S_ADD_CO_U32      6, 6, R_IMM(16)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, R_IMM(4)
    R4_S_CMP_LT_U32      14, 15
    R4_S_CBRANCH_SCC1    .d_lp

    ; Store q_abs[h, r]
    R4_S_LSHL_B32        12, 10, R_IMM(11)          ; h * 512 * 4 = h << 11
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; r * 4
    R4_GLOBAL_STORE_B32  2, 3, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
