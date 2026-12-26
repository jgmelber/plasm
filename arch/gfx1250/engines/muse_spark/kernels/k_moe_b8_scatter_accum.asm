; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_b8_scatter_accum.asm - Batched B=8 MoE Scatter-Accum
;
; Accumulates post_expert_norm'd deduplicated expert outputs across all 32
; local experts for all B=8 tokens in a SINGLE PM4 dispatch:
; moe_out[b, d] = sum_{e=0..31, active_ids[e] >= 0, w_table[e*8 + b] != 0}
; w_table[e*8 + b] * dn_base[e, b, d]
;
; Grid layout:
; block_x = 64 (2 Wave32s, 4 F32s/thread via GLOBAL_LOAD_B128 = 256 F32s/WG)
; grid_x = 8 * (N / 256) * 64 (for N=4096: 128 WGs = 16 WGs/token)
; b = tgid / (N / 256) (0..7)
; d_wg = tgid % (N / 256) (0..N/256-1)
;
; Inactive experts (active_ids[e] < 0) are skipped in 3 scalar cycles with
; zero global loads; active experts not selected by token b (w == 0.0f) also
; skip global loads, so each WG loads only ~1 expert on average in EP8.
;
; Kernarg (40B):
; +0x00: u64 moe_out (f32[8, N], e.g. g_ar_partials[g])
; +0x08: u64 dn_base (f32[32, 8, N] post-norm expert outputs)
; +0x10: u64 active_ids (i32[32]: e if active, -1 if inactive)
; +0x18: u64 w_table (f32[32, 8]: routing weight for (e, b))
; +0x20: u32 N (multiple of 256, e.g. 4096)
; +0x24: u32 _pad
; Launch: block_x = 64, grid_x = 8 * (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=moe_out, s[6:7]=dn_base, s[8:9]=active_ids, s[10:11]=w_table
    R4_S_LOAD_B64        12, 0, 32                  ; s12=N, s13=_pad
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid -> (b = s15, d_wg = s16) where wgs_per_tok = N >> 8
    R4_S_LSHR_B32        14, 12, R_IMM(8)           ; s14 = wgs_per_tok
    R4_S_MOV_B32         15, R_IMM(0)               ; s15 = b = 0
    R4_S_MOV_B32         16, 2                      ; s16 = rem = tgid
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Guard b < 8
    R4_S_CMP_LT_U32      15, R_IMM(8)
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    ; Advance moe_out and dn_base by b * row_bytes (N * 4); w_table by b * 4
    R4_S_LSHL_B32        17, 12, R_IMM(2)           ; s17 = row_bytes = N * 4
    R4_S_LSHL_B32        18, 12, R_IMM(5)           ; s18 = e_stride = 8 * N * 4
    R4_S_MUL_I32         19, 15, 17                 ; s19 = b * row_bytes
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        19, 15, R_IMM(2)           ; s19 = b * 4
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Load all 32 active_ids[0..31] into s[32:63] ONCE
    R4_S_LOAD_B256       32, 8, 0
    R4_S_LOAD_B256       40, 8, 32
    R4_S_LOAD_B256       48, 8, 64
    R4_S_LOAD_B256       56, 8, 96

    ; Per-thread byte offset within row: (d_wg * 64 + tid) * 16 = (d_wg << 10) + (tid << 4)
    R4_S_LSHL_B32        20, 16, R_IMM(10)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 20, 1                   ; v1 = byte offset

    ; Zero accumulators v[4:7] while scalar loads are in flight
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_WAIT_KMCNT      0

    ; Unrolled 32-expert weighted accumulation
%assign _e 0
%rep 32
    R4_S_LSHR_B32        22, (32 + _e), R_IMM(31)
    R4_S_CMP_EQ_U32      22, R_IMM(0)               ; SCC=1 if active_ids[e] >= 0
    R4_S_CBRANCH_SCC0    .skip_ %+ _e
    R4_S_LOAD_B32        23, 10, (_e * 32)          ; s23 = w_table[e*8 + b]
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      23, R_IMM(0)               ; skip if w == 0.0f
    R4_S_CBRANCH_SCC1    .skip_ %+ _e
    R4_S_MUL_I32         24, 18, R_IMM(_e)          ; s24 = e * e_stride
    R4_S_ADD_CO_U32      24, 6, 24
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)            ; s[24:25] = &dn[e, b, 0]
    R4_GLOBAL_LOAD_B128  8, 1, 24, 0                ; v[8:11] = dn[e, b, d..d+3]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, 23, 8
    R4_V_FMAC_F32_E32    5, 23, 9
    R4_V_FMAC_F32_E32    6, 23, 10
    R4_V_FMAC_F32_E32    7, 23, 11
.skip_ %+ _e:
%assign _e _e + 1
%endrep

    ; Store final accumulated v[4:7] to moe_out[b, d..d+3]
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
