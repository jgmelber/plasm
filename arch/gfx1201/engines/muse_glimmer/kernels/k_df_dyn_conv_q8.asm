; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; muse_glimmer/kernels/k_df_dyn_conv_q8.asm
; Muse Glimmer DFlash-2 Dynamic 2-Tap Grouped Conv (D=6656, group=16, 416 groups)
; + optional residual add + optional F32 output + optional inline Q8_1!
;
; For t in 0..B-1, c in 0..6655, g = c >> 4 (0..415):
;   y[t, c] = (base[side, 0, c] + dyn[t, side, 0, g]) * x[t, c]
;           + (t > 0 ? (base[side, 1, c] + dyn[t, side, 1, g]) * x[t-1, c] : 0)
;           + (res != 0 ? res[t, c] : 0)
;
; Strides:
;   x / out_f32 / res: row = 26624 B (6656 * 4)
;   base [6656, 2, 2]: tap = 26624 B, side = 53248 B
;   dyn  [416, 2, 2, B]: tap = 1664 B, side = 3328 B, tok = 6656 B
;   out_q8: row = 8320 B (208 * 40)
;
; Kernarg (56B):
;   +0x00: u64 out_f32   (0 => skip)
;   +0x08: u64 x
;   +0x10: u64 dyn
;   +0x18: u64 base
;   +0x20: u64 res       (0 => skip)
;   +0x28: u64 out_q8    (0 => skip)
;   +0x30: u32 side      (0 or 1)
;   +0x34: u32 block_k   (tokens per slot block; tap 1 skipped when t % block_k == 0, 0 => t == 0)
; Launch: block_x = 32, grid_x = B * 256 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 56, 0, 28, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LSHR_B32        28, 2, R_IMM(8)            ; s28 = t (0..B-1)
    R4_S_MOV_B32_LIT     29, 255
    R4_S_AND_B32         29, 2, 29                  ; s29 = blk (0..207)
    R4_S_MOV_B32_LIT     20, 208
    R4_S_CMP_LT_U32      29, 20
    R4_S_CBRANCH_SCC1    .blk_ok
    R4_S_ENDPGM
.blk_ok:
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_f32, s[6:7]=x, s[8:9]=dyn, s[10:11]=base
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=res, s[14:15]=out_q8, s16=side, s17=block_k
    R4_S_WAIT_KMCNT      0

    ; c = blk * 32 + lane -> v1; c * 4 -> v2; g * 4 = (c >> 4) * 4 -> v4
    R4_S_LSHL_B32        20, 29, R_IMM(5)
    R4_V_ADD_NC_U32_E32  1, 20, 0                   ; v1 = c (0..6655)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = c * 4
    R4_V_LSHRREV_B32_E32 4, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = g * 4

    ; row_off = t * 26624 -> s20
    R4_S_MOV_B32_LIT     21, 26624
    R4_S_MUL_I32         20, 28, 21

    ; base_side = base + side * 53248
    R4_S_MOV_B32_LIT     21, 53248
    R4_S_MUL_I32         21, 16, 21
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; dyn_t_side = dyn + t * 6656 + side * 3328
    R4_S_MOV_B32_LIT     21, 6656
    R4_S_MUL_I32         21, 28, 21
    R4_S_MOV_B32_LIT     22, 3328
    R4_S_MUL_I32         22, 16, 22
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; x_t = x + row_off -> s[22:23]
    R4_S_ADD_CO_U32      22, 6, 20
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

    ; Tap 0: x[t, c], base[side, 0, c], dyn[t, side, 0, g]
    R4_GLOBAL_LOAD_B32   5, 2, 22, 0
    R4_GLOBAL_LOAD_B32   6, 2, 10, 0
    R4_GLOBAL_LOAD_B32   7, 4, 8, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 6            ; v5 = acc

    ; Tap 1 if (t % block_k) > 0 (block_k == 0 => t > 0)
    R4_S_MOV_B32         21, 28
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .chk_t0
.mod_lp:
    R4_S_CMP_LT_U32      21, 17
    R4_S_CBRANCH_SCC1    .chk_t0
    R4_S_SUB_CO_U32      21, 21, 17
    R4_S_BRANCH          .mod_lp
.chk_t0:
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_tap1

    R4_S_MOV_B32_LIT     21, 26624
    R4_S_SUB_CO_U32      24, 20, 21                 ; (t - 1) * 26624
    R4_S_ADD_CO_U32      24, 6, 24
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)            ; x_{t-1}

    ; base_side_tap1 = base_side + 26624 -> s[26:27]
    R4_S_ADD_CO_U32      26, 10, 21
    R4_S_ADD_CO_CI_U32   27, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B32   6, 2, 24, 0                ; x[t-1, c]
    R4_GLOBAL_LOAD_B32   7, 2, 26, 0                ; base[side, 1, c]
    R4_GLOBAL_LOAD_B32   8, 4, 8, 1664              ; dyn[t, side, 1, g] (1664 <= 4095!)
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 7

.skip_tap1:
    ; Optional residual add
    R4_S_OR_B32          21, 12, 13
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_res
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B32   6, 2, 12, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 6

.skip_res:
    ; Optional F32 store
    R4_S_OR_B32          21, 4, 5
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 5, 4, 0

.skip_f32:
    ; Optional Q8_1 store (out_q8 += t * 8320, gid = c)
    R4_S_OR_B32          21, 14, 15
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_MOV_B32_LIT     21, 8320
    R4_S_MUL_I32         21, 28, 21
    R4_S_ADD_CO_U32      14, 14, 21
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    WAVE32_QUANT_Q8_1    5, 1, 14, 6, 22

.done:
    R4_S_ENDPGM
