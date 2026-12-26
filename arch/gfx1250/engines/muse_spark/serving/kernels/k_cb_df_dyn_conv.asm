; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_dyn_conv.asm
; Batched DFlash2 2-Tap Grouped Depthwise Conv (M_df = c_active * 8 tokens!)
; Strictly isolates every 8-token request block: pos_in_blk = tok & 7,
; when pos_in_blk == 0 -> x_{t-1} = 0 (ZERO cross-request bleed!).
; Target: gfx1250, Wave32
;
; 1 WG = 64 threads = 16 chunks of 512 elems -> Wait: 1 WG = 256 threads = 1 token!
; Each thread loops 8 iters * 4 elems/iter (32 elems/thread, 256*32 = 8192)!
; Zero LDS, zero barriers!
;
; Kernarg (48B):
; +0x00: u64 out (f32[M, 8192] or bf16[M, 8192] if flags & 2)
; +0x08: u64 x (f32[M, 8192])
; +0x10: u64 dyn (f32[M, 2048])
; +0x18: u64 base_bf16 (bf16[2, 2, 8192])
; +0x20: u64 res (f32[M, 8192] optional residual, 0 = none)
; +0x28: u32 flags (bit 0: side 0/1; bit 1: out_bf16)
; +0x2C: u32 M (c_active * 8, up to 512)
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 0, vgprs = 28
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 48, 0, 28, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..M-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=x, s[8:9]=dyn, s[10:11]=base_bf16
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=res, s14=flags, s15=M
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 15
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    R4_S_AND_B32         16, 14, R_IMM(1)           ; s16 = side (0 or 1)
    R4_S_AND_B32         17, 14, R_IMM(2)           ; s17 = out_bf16
    R4_S_OR_B32          18, 12, 13                 ; s18 = has_res
    R4_S_AND_B32         19, 2,  R_IMM(7)           ; s19 = pos_in_blk = tok & 7

    ; base_bf16 += side * 32768 (2 taps * 8192 * 2)
    R4_S_LSHL_B32        20, 16, R_IMM(15)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; dyn += tok * 8192 + side * 4096
    R4_S_LSHL_B32        20, 2,  R_IMM(13)
    R4_S_LSHL_B32        21, 16, R_IMM(12)
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_ADD_CO_U32      8,  8,  20
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; x_t = x + tok * 32768 -> s[22:23], x_{t-1} = x + (tok-1) * 32768 -> s[24:25]
    R4_S_LSHL_B32        20, 2, R_IMM(15)
    R4_S_ADD_CO_U32      22, 6, 20
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_prev
    R4_S_SUB_CO_U32      21, 2, R_IMM(1)
    R4_S_LSHL_B32        21, 21, R_IMM(15)
    R4_S_ADD_CO_U32      24, 6, 21
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)
.no_prev:
    ; res += tok * 32768 if has_res
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .prep_out
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
.prep_out:
    ; out += tok * (out_bf16 ? 16384 : 32768)
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .out_f32
    R4_S_LSHR_B32        20, 20, R_IMM(1)
.out_f32:
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Per-thread offsets:
    ; Each iter processes 1024 elems across 256 threads (4 elems/thread)
    ; v1 = tid * 16 (F32 byte off), v2 = tid * 8 (BF16 byte off), v3 = (tid >> 2) * 4 (dyn group off)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; F32 off (0..4080)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; BF16 off (0..2040)
    R4_V_LSHRREV_B32_E32 3, R_IMM(2), 0             ; group_in_iter = tid / 4 (0..63)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3             ; dyn byte off (0..252)

    R4_S_MOV_B32_LIT     26, 0x00007FFF
    R4_S_MOV_B32_LIT     27, 0xFFFF0000
    R4_S_MOV_B32_LIT     28, 4096                   ; F32 iter stride
    R4_S_MOV_B32_LIT     29, 2048                   ; BF16 iter stride
    R4_S_MOV_B32_LIT     30, 256                    ; dyn iter stride (64 groups * 4B)
    R4_S_MOV_B32         31, R_IMM(0)               ; iter = 0..7

.lp:
    ; Load x_t (4 F32s -> v[4:7]), base0 (4 BF16s -> v[8:9]), dyn0 (1 F32 -> v10)
    R4_GLOBAL_LOAD_B128  4,  1, 22, 0
    R4_GLOBAL_LOAD_B64   8,  2, 10, 0
    R4_GLOBAL_LOAD_B32   10, 3, 8,  0
    R4_S_WAIT_LOADCNT    0

    ; Unpack 4 BF16 base0 -> v[12:15], add dyn0 (v10), mul x_t (v[4:7])
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 8
    R4_V_AND_B32_E32     13, 27, 8
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 9
    R4_V_AND_B32_E32     15, 27, 9
    R4_V_ADD_F32_E32     12, R_VSRC(12), 10
    R4_V_ADD_F32_E32     13, R_VSRC(13), 10
    R4_V_ADD_F32_E32     14, R_VSRC(14), 10
    R4_V_ADD_F32_E32     15, R_VSRC(15), 10
    R4_V_MUL_F32_E32     4,  R_VSRC(4),  12
    R4_V_MUL_F32_E32     5,  R_VSRC(5),  13
    R4_V_MUL_F32_E32     6,  R_VSRC(6),  14
    R4_V_MUL_F32_E32     7,  R_VSRC(7),  15

    ; Tap 1 if pos_in_blk > 0: base1 (+16384), dyn1 (+2048), x_{t-1}
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .chk_res
    R4_GLOBAL_LOAD_B128  16, 1, 24, 0
    R4_GLOBAL_LOAD_B64   8,  2, 10, 16384
    R4_GLOBAL_LOAD_B32   10, 3, 8,  2048
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 8
    R4_V_AND_B32_E32     13, 27, 8
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 9
    R4_V_AND_B32_E32     15, 27, 9
    R4_V_ADD_F32_E32     12, R_VSRC(12), 10
    R4_V_ADD_F32_E32     13, R_VSRC(13), 10
    R4_V_ADD_F32_E32     14, R_VSRC(14), 10
    R4_V_ADD_F32_E32     15, R_VSRC(15), 10
    R4_V_FMAC_F32_E32    4,  R_VSRC(16), 12
    R4_V_FMAC_F32_E32    5,  R_VSRC(17), 13
    R4_V_FMAC_F32_E32    6,  R_VSRC(18), 14
    R4_V_FMAC_F32_E32    7,  R_VSRC(19), 15

.chk_res:
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_store
    R4_GLOBAL_LOAD_B128  16, 1, 12, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 16
    R4_V_ADD_F32_E32     5, R_VSRC(5), 17
    R4_V_ADD_F32_E32     6, R_VSRC(6), 18
    R4_V_ADD_F32_E32     7, R_VSRC(7), 19

.do_store:
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .st_bf16
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
    R4_S_BRANCH          .next_iter
.st_bf16:
    ; Pack 4 F32s -> 2 u32 (4 RNE BF16s) in v[20:21]
    %assign _p 0
    %rep 2
    R4_V_LSHRREV_B32_E32 22, R_IMM(16), (4 + _p*2)
    R4_V_AND_B32_E32     22, R_IMM(1), 22
    R4_V_ADD_NC_U32_E32  23, 26, (4 + _p*2)
    R4_V_ADD_NC_U32_E32  23, R_VSRC(22), 23
    R4_V_LSHRREV_B32_E32 23, R_IMM(16), 23
    R4_V_LSHRREV_B32_E32 22, R_IMM(16), (5 + _p*2)
    R4_V_AND_B32_E32     22, R_IMM(1), 22
    R4_V_ADD_NC_U32_E32  24, 26, (5 + _p*2)
    R4_V_ADD_NC_U32_E32  24, R_VSRC(22), 24
    R4_V_AND_B32_E32     24, 27, 24
    R4_V_OR_B32_E32      (20 + _p), R_VSRC(23), 24
    %assign _p _p + 1
    %endrep
    R4_GLOBAL_STORE_B32  2, 20, 4, 0
    R4_GLOBAL_STORE_B32  2, 21, 4, 4

.next_iter:
    R4_S_ADD_CO_U32      22, 22, 28
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 28
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  30
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 28
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .adv_bf16
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_BRANCH          .inc_it
.adv_bf16:
    R4_S_ADD_CO_U32      4, 4, 29
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
.inc_it:
    R4_S_ADD_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_LT_U32      31, R_IMM(8)
    R4_S_CBRANCH_SCC1    .lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
