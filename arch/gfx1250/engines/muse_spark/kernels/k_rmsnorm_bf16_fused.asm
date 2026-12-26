; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_rmsnorm_bf16_fused.asm - gfx1250-strict Fused RMSNorm + BF16
;
; Fused Vectorized RMSNorm + round-to-nearest-even BF16 pack:
; bf16(x) = (x_u32 + 0x7FFF + ((x_u32 >> 16) & 1)) >> 16
; Supports Muse Spark hidden=8192 (eps=1e-5) and moe_hidden=4096 (eps=1e-8),
; with exact reference Muse-Spark norm variants via `flags`:
; flags == 0: standard post-scaled rms_norm(x, eps) * w
; flags & 1 (ZERO_CENTER): effective weight eff_w = w + 1.0f
; flags & 2 (WEIGHTLESS): ignore w_bf16, eff_w = 1.0f
; flags & 4 (INPUT_SCALED): MuseSpark1xRMSNormWithInputScale:
; z = eff_w * x in Pass 1 (sum_sq = sum(z^2)),
; output z * rsqrt(sum_sq/dim + eps) in Pass 2
;
; Writes packed BF16 to y_bf16[B, dim] (2x BF16 per GLOBAL_STORE_B32) AND
; optionally writes F32 to y_f32[B, dim] if y_f32_ptr != 0.
; Eliminates separate k_f32_to_bf16 dispatches (~186 dispatches/step).
;
; 1 WG per token (block_x=256 = 8 Wave32s), LDS = 32 bytes (8 wave partials).
; Uses GLOBAL_LOAD_B128 (4 F32s/lane = 1024 elems/iter) + Wave32 DPP sum.
;
; Kernarg (48B):
; +0x00: u64 y_bf16 (bf16[B, dim])
; +0x08: u64 y_f32 (f32[B, dim], optional; 0 = skip F32 stores)
; +0x10: u64 x_in (f32[B, dim])
; +0x18: u64 w_bf16 (bf16[dim], ignored if flags & 2)
; +0x20: u32 dim (4096 or 8192, multiple of 1024)
; +0x24: f32 eps (1e-5f or 1e-8f)
; +0x28: u32 flags (bit 0: ZERO_CENTER, bit 1: WEIGHTLESS, bit 2: INPUT_SCALED, bit 3: SRC_ROW_MAP via y_f32 ptr)
; +0x2C: u32 _pad
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y_bf16, s[6:7]=y_f32, s[8:9]=x_in, s[10:11]=w_bf16
    R4_S_LOAD_B128       12, 0, 32                  ; s12=dim, s13=eps, s14=flags, s15=_pad
    R4_S_WAIT_KMCNT      0

    ; If flags & 8 (SRC_ROW_MAP): s[6:7] = const u32* src_row_idx, y_f32 disabled!
    R4_S_AND_B32         29, 14, R_IMM(8)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_row_map
    R4_S_LSHL_B32        29, 2, R_IMM(2)            ; tok * 4
    R4_S_ADD_CO_U32      6, 6, 29
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LOAD_B32        29, 6, 0                   ; s29 = src_row_idx[tok]
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         30, R_IMM(0)               ; disable y_f32 store
    R4_S_LSHL_B32        16, 12, R_IMM(2)           ; s16 = row_bytes_f32 = dim * 4
    R4_S_MUL_I32         17, 2, 16                  ; tok * dim * 4
    R4_S_LSHR_B32        18, 17, R_IMM(1)           ; dst y_bf16 off = tok * dim * 2
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MUL_I32         17, 29, 16                 ; src x_in off = src_row * dim * 4
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_BRANCH          .ptr_ready

.no_row_map:
    ; Record whether optional y_f32 pointer is non-zero (s30 != 0 -> also store F32)
    R4_S_OR_B32          30, 6, 7

    ; Offset y_bf16 by tok * dim * 2, y_f32 & x_in by tok * dim * 4
    R4_S_LSHL_B32        16, 12, R_IMM(2)           ; s16 = row_bytes_f32 = dim * 4
    R4_S_MUL_I32         17, 2, 16                  ; s17 = tok * dim * 4
    R4_S_LSHR_B32        18, 17, R_IMM(1)           ; s18 = tok * dim * 2
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 17
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
.ptr_ready:

    ; Pass 1: sum of squares (1024 elems/iter = 4096B F32, 2048B BF16)
    R4_S_LSHR_B32        19, 12, R_IMM(10)          ; s19 = n_iters = dim / 1024 (4 or 8)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (b128 F32 offset)
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 0            ; v11 = tid * 8 (b64 BF16 offset: 4 BF16s)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    R4_S_MOV_B32         28, R_IMM(0)               ; s28 = iter = 0
    R4_S_MOV_B32_LIT     20, 4096                   ; s20 = 4096B/iter (F32)
    R4_S_MOV_B32_LIT     21, 2048                   ; s21 = 2048B/iter (BF16)
    R4_S_MOV_B32_LIT     26, 0xFFFF0000             ; s26 = BF16 hi-half mask
    R4_S_MOV_B32_LIT     27, 0x00007FFF             ; s27 = BF16 RNE rounding bias

    R4_S_MOV_B32         22, 8                      ; save x_lo
    R4_S_MOV_B32         23, 9                      ; save x_hi
    R4_S_MOV_B32         24, 10                     ; save w_lo
    R4_S_MOV_B32         25, 11                     ; save w_hi

    ; Check if Pass 1 uses input-scaled z = eff_w * x: (flags & 4) && !(flags & 2)
    R4_S_AND_B32         29, 14, R_IMM(4)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ss_lp
    R4_S_AND_B32         29, 14, R_IMM(2)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ss_lp

.ss_scaled_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 8, 0                 ; v[4:7] = 4 x F32
    R4_GLOBAL_LOAD_B64   12, 11, 10, 0              ; v[12:13] = 4 x w_bf16
    R4_S_WAIT_LOADCNT    0

    ; Unpack 4 BF16 weights -> F32
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12          ; w0
    R4_V_AND_B32_E32     15, 26, 12                 ; w1
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13          ; w2
    R4_V_AND_B32_E32     17, 26, 13                 ; w3

    ; If NORM_ZERO_CENTER (flags & 1): eff_w = w + 1.0f
    R4_S_AND_B32         29, 14, R_IMM(1)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ss_no_zc
    R4_V_ADD_F32_E32     14, R_F1, 14
    R4_V_ADD_F32_E32     15, R_F1, 15
    R4_V_ADD_F32_E32     16, R_F1, 16
    R4_V_ADD_F32_E32     17, R_F1, 17
.ss_no_zc:
    ; z = eff_w * x; sum_sq += z^2
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_MUL_F32_E32     5, R_VSRC(5), 15
    R4_V_MUL_F32_E32     6, R_VSRC(6), 16
    R4_V_MUL_F32_E32     7, R_VSRC(7), 17
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    2, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    2, R_VSRC(7), 7

    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 19
    R4_S_CBRANCH_SCC1    .ss_scaled_lp
    R4_S_BRANCH          .ss_done

.ss_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 8, 0                 ; v[4:7] = 4 x F32
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    2, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    2, R_VSRC(7), 7
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 19
    R4_S_CBRANCH_SCC1    .ss_lp

.ss_done:
    ; Reduce sum_sq across Wave32 -> LDS[wave_id*4]
    R4_WAVE32_SUM_F32    2, 3
    R4_V_LSHRREV_B32_E32 8, R_IMM(5), 0             ; v8 = wave_id (0..7)
    R4_V_AND_B32_E32     9, R_IMM(31), 0            ; v9 = lane (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 29, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 8
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 29
    R4_S_BARRIER

    ; Every thread sums 8 wave partials from LDS[0..28] -> v2 = total sum_sq
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_DS_LOAD_B32       3, 10, 4
    R4_DS_LOAD_B32       4, 10, 8
    R4_DS_LOAD_B32       5, 10, 12
    R4_DS_LOAD_B32       6, 10, 16
    R4_DS_LOAD_B32       7, 10, 20
    R4_DS_LOAD_B32       8, 10, 24
    R4_DS_LOAD_B32       9, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6

    ; inv_rms = rsqrt(sum_sq / dim + eps)
    R4_V_CVT_F32_U32_E32 3, 12                      ; v3 = (float)dim
    R4_V_RCP_F32_E32     3, R_VSRC(3)               ; v3 = 1.0f / dim
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(3), 13 ; v2 = sum_sq/dim + eps
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms

    ; Pass 2: normalize (& optionally scale by eff_w) + RNE BF16 pack + optional F32 store
    R4_S_MOV_B32         8, 22                      ; restore x_lo
    R4_S_MOV_B32         9, 23                      ; restore x_hi
    R4_S_MOV_B32         10, 24                     ; restore w_lo
    R4_S_MOV_B32         11, 25                     ; restore w_hi
    R4_S_MOV_B32         28, R_IMM(0)               ; s28 = iter = 0

    ; Check NORM_WEIGHTLESS (flags & 2): if set, ignore w_bf16 (eff_w = 1.0f)
    R4_S_AND_B32         29, 14, R_IMM(2)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .norm_lp

.norm_weightless_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 8, 0                 ; v[4:7] = 4 x x_f32
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, R_VSRC(4), 2
    R4_V_MUL_F32_E32     5, R_VSRC(5), 2
    R4_V_MUL_F32_E32     6, R_VSRC(6), 2
    R4_V_MUL_F32_E32     7, R_VSRC(7), 2

    ; Optional F32 store if y_f32_ptr != 0
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wl_skip_f32
    R4_GLOBAL_STORE_B32  1, 4, 6, 0
    R4_GLOBAL_STORE_B32  1, 5, 6, 4
    R4_GLOBAL_STORE_B32  1, 6, 6, 8
    R4_GLOBAL_STORE_B32  1, 7, 6, 12
.wl_skip_f32:

    ; Pack (v4, v5) -> v14 and (v6, v7) -> v16 using RNE BF16
    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 4
    R4_V_AND_B32_E32     18, R_IMM(1), 18
    R4_V_ADD_NC_U32_E32  14, 27, 4
    R4_V_ADD_NC_U32_E32  14, R_VSRC(18), 14
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 14

    R4_V_LSHRREV_B32_E32 19, R_IMM(16), 5
    R4_V_AND_B32_E32     19, R_IMM(1), 19
    R4_V_ADD_NC_U32_E32  15, 27, 5
    R4_V_ADD_NC_U32_E32  15, R_VSRC(19), 15
    R4_V_AND_B32_E32     15, 26, 15
    R4_V_OR_B32_E32      14, R_VSRC(14), 15

    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 6
    R4_V_AND_B32_E32     18, R_IMM(1), 18
    R4_V_ADD_NC_U32_E32  16, 27, 6
    R4_V_ADD_NC_U32_E32  16, R_VSRC(18), 16
    R4_V_LSHRREV_B32_E32 16, R_IMM(16), 16

    R4_V_LSHRREV_B32_E32 19, R_IMM(16), 7
    R4_V_AND_B32_E32     19, R_IMM(1), 19
    R4_V_ADD_NC_U32_E32  17, 27, 7
    R4_V_ADD_NC_U32_E32  17, R_VSRC(19), 17
    R4_V_AND_B32_E32     17, 26, 17
    R4_V_OR_B32_E32      16, R_VSRC(16), 17

    R4_GLOBAL_STORE_B32  11, 14, 4, 0
    R4_GLOBAL_STORE_B32  11, 16, 4, 4

    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 19
    R4_S_CBRANCH_SCC1    .norm_weightless_lp
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.norm_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 8, 0                 ; v[4:7] = 4 x x_f32
    R4_GLOBAL_LOAD_B64   12, 11, 10, 0              ; v[12:13] = 4 x w_bf16
    R4_S_WAIT_LOADCNT    0

    ; Unpack 4 BF16 weights -> F32
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12          ; w0
    R4_V_AND_B32_E32     15, 26, 12                 ; w1
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13          ; w2
    R4_V_AND_B32_E32     17, 26, 13                 ; w3

    ; If NORM_ZERO_CENTER (flags & 1): eff_w = w + 1.0f
    R4_S_AND_B32         29, 14, R_IMM(1)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .norm_no_zc
    R4_V_ADD_F32_E32     14, R_F1, 14
    R4_V_ADD_F32_E32     15, R_F1, 15
    R4_V_ADD_F32_E32     16, R_F1, 16
    R4_V_ADD_F32_E32     17, R_F1, 17
.norm_no_zc:
    ; y = (eff_w * x) * inv_rms
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_MUL_F32_E32     5, R_VSRC(5), 15
    R4_V_MUL_F32_E32     6, R_VSRC(6), 16
    R4_V_MUL_F32_E32     7, R_VSRC(7), 17
    R4_V_MUL_F32_E32     4, R_VSRC(4), 2
    R4_V_MUL_F32_E32     5, R_VSRC(5), 2
    R4_V_MUL_F32_E32     6, R_VSRC(6), 2
    R4_V_MUL_F32_E32     7, R_VSRC(7), 2

    ; Optional F32 store if y_f32_ptr != 0
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .norm_skip_f32
    R4_GLOBAL_STORE_B32  1, 4, 6, 0
    R4_GLOBAL_STORE_B32  1, 5, 6, 4
    R4_GLOBAL_STORE_B32  1, 6, 6, 8
    R4_GLOBAL_STORE_B32  1, 7, 6, 12
.norm_skip_f32:

    ; Pack (v4, v5) -> v14 and (v6, v7) -> v16 using RNE BF16
    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 4
    R4_V_AND_B32_E32     18, R_IMM(1), 18
    R4_V_ADD_NC_U32_E32  14, 27, 4
    R4_V_ADD_NC_U32_E32  14, R_VSRC(18), 14
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), 14

    R4_V_LSHRREV_B32_E32 19, R_IMM(16), 5
    R4_V_AND_B32_E32     19, R_IMM(1), 19
    R4_V_ADD_NC_U32_E32  15, 27, 5
    R4_V_ADD_NC_U32_E32  15, R_VSRC(19), 15
    R4_V_AND_B32_E32     15, 26, 15
    R4_V_OR_B32_E32      14, R_VSRC(14), 15

    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 6
    R4_V_AND_B32_E32     18, R_IMM(1), 18
    R4_V_ADD_NC_U32_E32  16, 27, 6
    R4_V_ADD_NC_U32_E32  16, R_VSRC(18), 16
    R4_V_LSHRREV_B32_E32 16, R_IMM(16), 16

    R4_V_LSHRREV_B32_E32 19, R_IMM(16), 7
    R4_V_AND_B32_E32     19, R_IMM(1), 19
    R4_V_ADD_NC_U32_E32  17, 27, 7
    R4_V_ADD_NC_U32_E32  17, R_VSRC(19), 17
    R4_V_AND_B32_E32     17, 26, 17
    R4_V_OR_B32_E32      16, R_VSRC(16), 17

    R4_GLOBAL_STORE_B32  11, 14, 4, 0
    R4_GLOBAL_STORE_B32  11, 16, 4, 4

    R4_S_ADD_CO_U32      4, 4, 21
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 19
    R4_S_CBRANCH_SCC1    .norm_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
