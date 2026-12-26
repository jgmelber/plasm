; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/kernels/k_df_qk_norm_rope.asm - RDNA4 (gfx1201) DFlash2 QK Norm + Full NeoX RoPE
;
; Head dim = 128 (full rotation, half = 64, theta = 1e7, log2_theta = 0x41BA0727).
; Two modes via kernarg `mode`:
;   mode == 0 (Draft block, B tokens):
;     grid_x = (B * 18) * 128, block_x = 128 (18 heads/token: 0..15 = Q, 16..17 = K)
;     In-place RMSNorm + NeoX RoPE on Q[tok, 0..15] and K[tok, 0..1] at pos = pos0 + tok.
;   mode == 1 (Absorb into 2048-slot ring buffer, B tokens):
;     grid_x = (B * 2) * 128, block_x = 128 (2 KV heads/token)
;     RMSNorm + NeoX RoPE on K[tok, kvh] -> K_ring[(pos0 + tok) & 2047, kvh]
;     Copy V[tok, kvh] -> V_ring[(pos0 + tok) & 2047, kvh]
;
; Kernarg (72B):
;   +0x00: u64 Q          (float[B, 16, 128], unused in mode=1)
;   +0x08: u64 K          (float[B, 2, 128])
;   +0x10: u64 V          (float[B, 2, 128], unused in mode=0)
;   +0x18: u64 K_ring     (float[2048, 2, 128], unused in mode=0)
;   +0x20: u64 V_ring     (float[2048, 2, 128], unused in mode=0)
;   +0x28: u64 q_norm     (float[128])
;   +0x30: u64 k_norm     (float[128])
;   +0x38: u32 pos0
;   +0x3C: u32 mode       (0 = draft block in-place, 1 = absorb -> ring)
;   +0x40: u32 log2_theta (0x41BA0727)
;   +0x44: u32 pad
; Launch: block_x = 128, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 72, 512, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=Q, s[6:7]=K, s[8:9]=V, s[10:11]=K_ring
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=V_ring, s[14:15]=q_norm, s[16:17]=k_norm, s18=pos0, s19=mode
    R4_S_LOAD_B32        20, 0, 64                  ; s20=log2_theta
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = d * 4

    R4_S_CMP_EQ_U32      19, R_IMM(1)
    R4_S_CBRANCH_SCC1    .mode_absorb

    ; === Mode 0: Draft block in-place (tgid = tok * 18 + head) ===
    ; tok = tgid / 18 via fast multiply-shift (or loop since tok <= 15)
    R4_S_MOV_B32         21, R_IMM(0)               ; tok = 0
    R4_S_MOV_B32         22, 2                      ; rem = tgid
.div18:
    R4_S_CMP_LT_U32      22, R_IMM(18)
    R4_S_CBRANCH_SCC1    .div18_done
    R4_S_SUB_CO_U32      22, 22, R_IMM(18)
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_BRANCH          .div18
.div18_done:
    ; s21 = tok, s22 = head (0..15 = Q, 16..17 = K)
    R4_S_ADD_CO_U32      18, 18, 21                 ; s18 = pos = pos0 + tok

    R4_S_CMP_LT_U32      22, R_IMM(16)
    R4_S_CBRANCH_SCC0    .draft_k

    ; Q[tok, head]: offset = (tok * 16 + head) * 512 = ((tok << 4) + head) << 9
    R4_S_LSHL_B32        23, 21, R_IMM(4)
    R4_S_ADD_CO_U32      23, 23, 22
    R4_S_LSHL_B32        23, 23, R_IMM(9)
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = dst/src ptr
    R4_GLOBAL_LOAD_B32   2, 1, 4, 0                 ; v2 = Q[tok, head, d]
    R4_GLOBAL_LOAD_B32   4, 1, 14, 0                ; v4 = q_norm[d]
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .do_norm_rope

.draft_k:
    ; K[tok, kvh]: kvh = head - 16, offset = (tok * 2 + kvh) * 512
    R4_S_SUB_CO_U32      22, 22, R_IMM(16)
    R4_S_LSHL_B32        23, 21, R_IMM(1)
    R4_S_ADD_CO_U32      23, 23, 22
    R4_S_LSHL_B32        23, 23, R_IMM(9)
    R4_S_ADD_CO_U32      4, 6, 23
    R4_S_ADD_CO_CI_U32   5, 7, R_IMM(0)             ; s[4:5] = dst/src ptr
    R4_GLOBAL_LOAD_B32   2, 1, 4, 0                 ; v2 = K[tok, kvh, d]
    R4_GLOBAL_LOAD_B32   4, 1, 16, 0                ; v4 = k_norm[d]
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .do_norm_rope

.mode_absorb:
    ; === Mode 1: Absorb (tgid = tok * 2 + kvh) ===
    R4_S_LSHR_B32        21, 2, R_IMM(1)            ; s21 = tok
    R4_S_AND_B32         22, 2, R_IMM(1)            ; s22 = kvh
    R4_S_ADD_CO_U32      18, 18, 21                 ; s18 = pos = pos0 + tok

    ; src offset = (tok * 2 + kvh) * 512 = tgid << 9
    R4_S_LSHL_B32        23, 2, R_IMM(9)
    R4_S_ADD_CO_U32      6, 6, 23
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; K_in ptr
    R4_S_ADD_CO_U32      8, 8, 23
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; V_in ptr

    ; ring slot = pos & 2047; dst offset = (slot * 2 + kvh) * 512 = (slot << 10) + (kvh << 9)
    R4_S_MOV_B32_LIT     24, 2047
    R4_S_AND_B32         24, 18, 24                 ; slot
    R4_S_LSHL_B32        24, 24, R_IMM(10)
    R4_S_LSHL_B32        25, 22, R_IMM(9)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      4, 10, 24                  ; s[4:5] = K_ring[slot, kvh]
    R4_S_ADD_CO_CI_U32   5, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 24                 ; s[12:13] = V_ring[slot, kvh]
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; v2 = K[tok, kvh, d]
    R4_GLOBAL_LOAD_B32   3, 1, 8, 0                 ; v3 = V[tok, kvh, d]
    R4_GLOBAL_LOAD_B32   4, 1, 16, 0                ; v4 = k_norm[d]
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 3, 12, 0                ; V_ring[slot, kvh, d] = V

.do_norm_rope:
    ; 128-thread LDS RMSNorm on v2 with weight v4 (eps = 1e-6)
    R4_V_MUL_F32_E32     5, R_VSRC(2), 2
    R4_DS_STORE_B32      1, 5, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32         27, R_IMM(64)
.red_lp:
    R4_V_CMP_GT_U32_E32  27, 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  6, 27, 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_DS_STORE_B32      1, 5, 0
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_LIT     7, 0x3C000000, 7           ; / 128.0f (1/128 = 0x3C000000)
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6f
    R4_V_RSQ_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 7
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4            ; v2 = normed[d]

    ; Store normed[d] to LDS so threads 0..63 read pair (d, d+64)
    R4_DS_STORE_B32      1, 2, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Threads 0..63: full 128-dim NeoX RoPE on (d, d+64), half = 64
    R4_V_CMP_GT_U32_E32  R_IMM(64), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_DS_LOAD_B32       8, 1, 256                  ; v8 = normed[d + 64]
    R4_S_WAIT_DSCNT      0

    ; turns = (pos * exp2((-d / 64.0) * log2_theta)) * (1/(2*pi))
    R4_V_CVT_F32_U32_E32 9, R_VSRC(0)
    R4_V_MUL_F32_LIT     9, 0xBC800000, 9           ; -1/64 = -0.015625f
    R4_V_MUL_F32_E32     9, 20, 9                   ; * log2_theta
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_CVT_F32_U32_E32 10, 18                     ; float(pos)
    R4_V_MUL_F32_E32     9, R_VSRC(9), 10           ; angle (rad)
    R4_V_MUL_F32_E32     9, R_INV2PI, 9             ; turns
    R4_V_COS_F32_E32     10, R_VSRC(9)              ; cos
    R4_V_SIN_F32_E32     11, R_VSRC(9)              ; sin

    R4_V_MUL_F32_E32     12, R_VSRC(2), 10
    R4_V_MUL_F32_E32     13, R_VSRC(8), 11
    R4_V_SUB_F32_E32     12, R_VSRC(12), 13         ; y0 = x0*cos - x1*sin
    R4_V_MUL_F32_E32     13, R_VSRC(2), 11
    R4_V_FMAC_F32_E32    13, R_VSRC(8), 10          ; y1 = x0*sin + x1*cos

    R4_GLOBAL_STORE_B32  1, 12, 4, 0
    R4_GLOBAL_STORE_B32  1, 13, 4, 256

.done:
    R4_S_ENDPGM
