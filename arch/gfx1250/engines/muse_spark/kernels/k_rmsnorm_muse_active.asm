; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_rmsnorm_muse_active.asm - Active-Only Vectorized RMSNorm
;
; Identical math/flags to k_rmsnorm_muse.asm (block_x=256, lds_bytes=32,
; 1 WG per row), PLUS an active_ids early-exit guard for B=8 deduplicated EP8
; MoE post_expert_norm:
; slot = tgid >> rows_per_slot_shift
; if active_ids[slot] < 0: immediately s_endpgm!
;
; Skips ~80% of the 256-row post_expert_norm work across all 60 MXFP4 layers
; (and L0/L61 deduplicated BF16 MoE layers).
;
; Kernarg (48B):
; +0x00: u64 y_out (f32[B, dim])
; +0x08: u64 x_in (f32[B, dim])
; +0x10: u64 w_bf16 (bf16[dim], ignored if flags & 2)
; +0x18: u32 dim (4096 or 8192, multiple of 1024)
; +0x1C: f32 eps (1e-5f or 1e-8f)
; +0x20: u32 flags (bit 0: ZERO_CENTER, bit 1: WEIGHTLESS, bit 2: INPUT_SCALED)
; +0x24: u32 rows_per_slot_shift (e.g. 3 since B=8 rows/slot -> slot = tgid >> 3)
; +0x28: u64 active_ids (i32[32]: e if active, -1 if inactive)
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 32, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (tgid)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_LOAD_B64        22, 0, 32                  ; s22=flags, s23=rows_per_slot_shift
    R4_S_LOAD_B64        26, 0, 40                  ; s[26:27]=active_ids
    R4_S_WAIT_KMCNT      0

    ; Active-slot early-exit: slot = tok >> rows_per_slot_shift; if active_ids[slot] < 0 -> endpgm
    R4_S_LSHR_B32        12, 2, 23                  ; s12 = slot = tok >> rows_per_slot_shift
    R4_S_LSHL_B32        12, 12, R_IMM(2)           ; s12 = slot * 4
    R4_S_ADD_CO_U32      26, 26, 12
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)           ; s[26:27] = &active_ids[slot]
    R4_S_LOAD_B32        13, 26, 0                  ; s13 = active_ids[slot] (s32)
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        13, 13, R_IMM(31)          ; s13 = sign bit (1 if < 0, 0 if >= 0)
    R4_S_CMP_EQ_U32      13, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_active
    R4_S_ENDPGM
.slot_active:

    ; Offset y and x by tok * dim * 4
    R4_S_LSHL_B32        12, 10, R_IMM(2)           ; row_bytes = dim * 4
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Pass 1: sum of squares (1024 elems/iter = 4096 bytes/iter)
    R4_S_LSHR_B32        14, 10, R_IMM(10)          ; n_iters = dim / 1024 (4 or 8)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (b128 offset)
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 0            ; v11 = tid * 8 (b64 offset for 4 BF16s)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 4096
    R4_S_MOV_B32_LIT     17, 2048                   ; 1024 BF16s = 2048 bytes/iter
    R4_S_MOV_B32_LIT     21, 0xFFFF0000             ; BF16 hi-half mask

    R4_S_MOV_B32         18, 6                      ; save x_lo
    R4_S_MOV_B32         19, 7                      ; save x_hi
    R4_S_MOV_B32         23, 8                      ; save w_lo
    R4_S_MOV_B32         24, 9                      ; save w_hi

    ; Check if Pass 1 uses input-scaled z = eff_w * x: (flags & 4) && !(flags & 2)
    R4_S_AND_B32         25, 22, R_IMM(4)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ss_lp
    R4_S_AND_B32         25, 22, R_IMM(2)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ss_lp

.ss_scaled_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = 4 x F32
    R4_GLOBAL_LOAD_B64   12, 11, 8, 0               ; v[12:13] = 4 x w_bf16
    R4_S_WAIT_LOADCNT    0

    ; Unpack 4 BF16 weights -> F32
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12          ; w0
    R4_V_AND_B32_E32     15, 21, 12                 ; w1
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13          ; w2
    R4_V_AND_B32_E32     17, 21, 13                 ; w3

    ; If NORM_ZERO_CENTER (flags & 1): eff_w = w + 1.0f
    R4_S_AND_B32         25, 22, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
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

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .ss_scaled_lp
    R4_S_BRANCH          .ss_done

.ss_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = 4 x F32
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    2, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    2, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    2, R_VSRC(7), 7
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .ss_lp

.ss_done:
    ; Reduce sum_sq across Wave32 -> LDS[wave_id*4]
    R4_WAVE32_SUM_F32    2, 3
    R4_V_LSHRREV_B32_E32 8, R_IMM(5), 0             ; v8 = wave_id (0..7)
    R4_V_AND_B32_E32     9, R_IMM(31), 0            ; v9 = lane (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 20, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 8
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 20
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
    R4_V_CVT_F32_U32_E32 3, 10                      ; v3 = (float)dim
    R4_V_RCP_F32_E32     3, R_VSRC(3)               ; v3 = 1.0f / dim
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(3), 11 ; v2 = sum_sq/dim + eps
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms

    ; Pass 2: normalize (& optionally scale by eff_w)
    R4_S_MOV_B32         6, 18                      ; restore x_lo
    R4_S_MOV_B32         7, 19                      ; restore x_hi
    R4_S_MOV_B32         8, 23                      ; restore w_lo
    R4_S_MOV_B32         9, 24                      ; restore w_hi
    R4_S_MOV_B32         15, R_IMM(0)

    ; Check NORM_WEIGHTLESS (flags & 2): if set, ignore w_bf16 (eff_w = 1.0f)
    R4_S_AND_B32         25, 22, R_IMM(2)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .norm_lp

.norm_weightless_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = 4 x x_f32
    R4_S_WAIT_LOADCNT    0

    R4_V_MUL_F32_E32     4, R_VSRC(4), 2
    R4_V_MUL_F32_E32     5, R_VSRC(5), 2
    R4_V_MUL_F32_E32     6, R_VSRC(6), 2
    R4_V_MUL_F32_E32     7, R_VSRC(7), 2

    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12

    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .norm_weightless_lp
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.norm_lp:
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = 4 x x_f32
    R4_GLOBAL_LOAD_B64   12, 11, 8, 0               ; v[12:13] = 4 x w_bf16
    R4_S_WAIT_LOADCNT    0

    ; Unpack 4 BF16 weights -> F32 via shift/mask (exact IEEE-754 BF16->F32!)
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 12          ; w0
    R4_V_AND_B32_E32     15, 21, 12                 ; w1
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 13          ; w2
    R4_V_AND_B32_E32     17, 21, 13                 ; w3

    ; If NORM_ZERO_CENTER (flags & 1): eff_w = w + 1.0f
    R4_S_AND_B32         25, 22, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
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

    ; Store 4 F32 outputs (4 x 32-bit stores)
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12

    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 14
    R4_S_CBRANCH_SCC1    .norm_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
