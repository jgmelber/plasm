; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; See LICENSE in the repository root.

; ============================================================================
; qwen4-dflash2/kernels/k_df_dyn_conv.asm - RDNA4 (gfx1201) Dynamic 2-Tap Grouped Conv
;
; Computes for t in 0..B-1, c in 0..2047, g = c >> 4 (128 groups of 16):
;   y[t, c] = (base[side, 0, c] + dyn[t, side, 0, g]) * x[t, c]
;           + (t > 0 ? (base[side, 1, c] + dyn[t, side, 1, g]) * x[t-1, c] : 0)
;           + (res != 0 ? res[t, c] : 0)
; Optional fused Q8_1 quantization to out_q8 (if out_q8 != 0, skips F32 store if out_f32 == 0,
; or writes BOTH if both non-zero!).
;
; Kernarg (56B):
;   +0x00: u64 out_f32    (float[B, 2048], optional 0)
;   +0x08: u64 x          (float[B, 2048])
;   +0x10: u64 dyn        (float[B, 512])
;   +0x18: u64 base       (float[2, 2, 2048])
;   +0x20: u64 res        (float[B, 2048], optional 0)
;   +0x28: u64 out_q8     (Q8_1[B, 2048], optional 0)
;   +0x30: u32 side       (bit 0: 0 = input/prepare, 1 = output/finish; bit 1: 4-token group boundary)
;   +0x34: u32 B          (8)
; Launch: block_x = 256, grid_x = B * 2048 (8 workgroups per row)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 56, 0, 28, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. B*8 - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_f32, s[6:7]=x, s[8:9]=dyn, s[10:11]=base
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=res, s[14:15]=out_q8, s16=side|flags, s17=B
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         26, 16, R_IMM(2)           ; s26 = group4 flag (0 or 2)
    R4_S_AND_B32         16, 16, R_IMM(1)           ; s16 = side (0 or 1)

    ; t = tgid >> 3, chunk = tgid & 7 (each chunk is 256 channels)
    R4_S_LSHR_B32        18, 2, R_IMM(3)            ; s18 = t (0..B-1)
    R4_S_AND_B32         19, 2, R_IMM(7)            ; s19 = chunk (0..7)
    R4_S_LSHL_B32        19, 19, R_IMM(8)           ; s19 = chunk * 256
    R4_V_ADD_NC_U32_E32  1, 19, 0                   ; v1 = c (0..2047)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = c * 4

    ; gid = t * 2048 + c -> v3, row byte offset = t * 8192 -> s20
    R4_S_LSHL_B32        20, 18, R_IMM(11)
    R4_V_ADD_NC_U32_E32  3, 20, 1                   ; v3 = gid
    R4_S_LSHL_B32        20, 18, R_IMM(13)          ; s20 = t * 8192

    ; Advance base by side * 2 * 2048 * 4 = side * 16384 (side << 14)
    R4_S_LSHL_B32        21, 16, R_IMM(14)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; base_side = base + side*16384

    ; Advance dyn by t * 512 * 4 + side * 256 * 4 = (t << 11) + (side << 10)
    R4_S_LSHL_B32        21, 18, R_IMM(11)
    R4_S_LSHL_B32        22, 16, R_IMM(10)
    R4_S_ADD_CO_U32      21, 21, 22
    R4_S_ADD_CO_U32      8, 8, 21
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; dyn_t_side

    ; g_byte = (c >> 4) * 4 -> v4
    R4_V_LSHRREV_B32_E32 4, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    ; x_t ptr = x + t * 8192 -> s[22:23]
    R4_S_ADD_CO_U32      22, 6, 20
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)

    ; Load tap 0: x[t, c], base[side, 0, c], dyn[t, side, 0, g]
    R4_GLOBAL_LOAD_B32   5, 2, 22, 0                ; v5 = x[t, c]
    R4_GLOBAL_LOAD_B32   6, 2, 10, 0                ; v6 = base[side, 0, c]
    R4_GLOBAL_LOAD_B32   7, 4, 8, 0                 ; v7 = dyn[t, side, 0, g]
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_MUL_F32_E32     5, R_VSRC(5), 6            ; v5 = acc (tap 0)

    ; Tap 1 if t > 0 (group4 == 0) or (t & 3) > 0 (group4 != 0)
    R4_S_MOV_B32         21, 18
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .chk_t0
    R4_S_AND_B32         21, 18, R_IMM(3)
.chk_t0:
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_tap1

    ; x_{t-1} ptr = x + (t - 1) * 8192 -> s[24:25]
    R4_S_SUB_CO_U32      21, 18, R_IMM(1)
    R4_S_LSHL_B32        21, 21, R_IMM(13)
    R4_S_ADD_CO_U32      24, 6, 21
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)

    R4_GLOBAL_LOAD_B32   6, 2, 24, 0                ; v6 = x[t-1, c]
    R4_GLOBAL_LOAD_B32   7, 2, 10, 8192             ; v7 = base[side, 1, c]
    R4_GLOBAL_LOAD_B32   8, 4, 8, 512               ; v8 = dyn[t, side, 1, g]
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_FMAC_F32_E32    5, R_VSRC(6), 7            ; acc += (base1 + dyn1) * x[t-1, c]

.skip_tap1:
    ; Optional residual add: if res != 0
    R4_S_OR_B32          21, 12, 13
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_res
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_GLOBAL_LOAD_B32   6, 2, 12, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 6

.skip_res:
    ; Optional F32 store: if out_f32 != 0
    R4_S_OR_B32          21, 4, 5
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 5, 4, 0

.skip_f32:
    ; Optional Q8_1 store: if out_q8 != 0
    R4_S_OR_B32          21, 14, 15
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    WAVE32_QUANT_Q8_1    5, 3, 14, 6, 20

.done:
    R4_S_ENDPGM
