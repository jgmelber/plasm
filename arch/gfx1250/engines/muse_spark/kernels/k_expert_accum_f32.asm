; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_expert_accum_f32.asm - GPU Weighted Expert Accumulation
;
; Accumulates a routed MoE expert's down_proj output into the GPU's AllReduce
; partial buffer with zero host readback or WC BAR0 reads:
; e_local = local_ids[slot]
; w = topk_w[slot]
; if e_local < 0:
; if first_flag == 0: early-exit s_endpgm
; else: acc[i] = 0.0f
; else:
; if first_flag != 0: acc[i] = w * in[i]
; else: acc[i] += w * in[i]
;
; 1 WG = 64 threads, 4 F32s/thread via GLOBAL_LOAD_B128 (256 F32s/WG).
; For N=4096: 16 WGs -> sub-microsecond accumulation!
;
; Kernarg (40B):
; +0x00: u64 acc_f32 (f32[N])
; +0x08: u64 in_f32 (f32[N])
; +0x10: u64 local_ids (i32[8])
; +0x18: u64 topk_w (f32[8])
; +0x20: u32 N (multiple of 256, e.g. 4096)
; +0x24: u32 slot_and_flags (bits 0..7 = slot, bit 8 = first_flag)
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=acc, s[6:7]=in, s[8:9]=local_ids, s[10:11]=topk_w
    R4_S_LOAD_B64        12, 0, 32                  ; s12=N, s13=slot_and_flags
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tgid * 256 < N
    R4_S_LSHL_B32        14, 2, R_IMM(8)
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Unpack slot (bits 0..7) and first_flag (bit 8)
    R4_S_MOV_B32_LIT     15, 0xFF
    R4_S_AND_B32         16, 13, 15                 ; s16 = slot
    R4_S_LSHR_B32        17, 13, R_IMM(8)
    R4_S_AND_B32         17, 17, R_IMM(1)           ; s17 = first_flag (0 or 1)

    ; Load local_ids[slot] (s19) and topk_w[slot] (s20)
    R4_S_LSHL_B32        18, 16, R_IMM(2)           ; s18 = slot * 4
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 18
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B32        19, 8, 0                   ; s19 = e_local (s32)
    R4_S_LOAD_B32        20, 10, 0                  ; s20 = w (f32)
    R4_S_WAIT_KMCNT      0

    ; Per-thread byte offset: (tgid * 64 + tid) * 16 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        21, 2, R_IMM(10)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 21, 1                   ; v1 = byte offset

    ; Check if e_local < 0 (sign bit 31 set)
    R4_S_LSHR_B32        22, 19, R_IMM(31)
    R4_S_CMP_EQ_U32      22, R_IMM(0)               ; SCC=1 if e_local >= 0
    R4_S_CBRANCH_SCC1    .is_local

    ; Remote expert (e_local < 0): early-exit if first_flag == 0, else zero acc
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 4, 4, 4
    R4_GLOBAL_STORE_B32  1, 4, 4, 8
    R4_GLOBAL_STORE_B32  1, 4, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.is_local:
    R4_GLOBAL_LOAD_B128  8, 1, 6, 0                 ; v[8:11] = in[i..i+3]
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .first_store

    ; first_flag == 0: acc[i..i+3] += w * in[i..i+3]
    R4_GLOBAL_LOAD_B128  4, 1, 4, 0                 ; v[4:7] = acc[i..i+3]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, 20, 8
    R4_V_FMAC_F32_E32    5, 20, 9
    R4_V_FMAC_F32_E32    6, 20, 10
    R4_V_FMAC_F32_E32    7, 20, 11
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.first_store:
    ; first_flag != 0: acc[i..i+3] = w * in[i..i+3]
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_F32_E32     4, 20, 8
    R4_V_MUL_F32_E32     5, 20, 9
    R4_V_MUL_F32_E32     6, 20, 10
    R4_V_MUL_F32_E32     7, 20, 11
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
