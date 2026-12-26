; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_expert_accum_all8_f32.asm - Fused All-8 Expert Accum
;
; Replaces 8 separate k_expert_accum_f32 dispatches per layer with 1 dispatch:
; acc_out[i] = sum_{slot=0..7, local_ids[slot] >= 0}
; topk_w[slot] * dn_base[slot * slot_stride + i]
;
; 1 WG = 64 threads, 4 F32s/thread via GLOBAL_LOAD_B128 (256 F32s/WG).
; For N=4096: 16 WGs -> eliminates 7 dispatches + 7 CS_PARTIAL_FLUSH barriers
; per MXFP4 layer (420 barriers/token across 60 layers).
;
; Kernarg (40B):
; +0x00: u64 acc_out (f32[N])
; +0x08: u64 dn_base (f32[8, N])
; +0x10: u64 local_ids (s32[8])
; +0x18: u64 topk_w (f32[8])
; +0x20: u32 N (multiple of 256, e.g. 4096)
; +0x24: u32 slot_stride_bytes (N * 4 = 16384)
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=acc_out, s[6:7]=dn_base, s[8:9]=local_ids, s[10:11]=topk_w
    R4_S_LOAD_B64        12, 0, 32                  ; s12=N, s13=slot_stride_bytes
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tgid * 256 < N
    R4_S_LSHL_B32        14, 2, R_IMM(8)
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Load all 8 local_ids[0..7] into s[16:23] and topk_w[0..7] into s[24:31] ONCE
    R4_S_LOAD_B256       16, 8, 0                   ; s[16:23] = local_ids[0..7]
    R4_S_LOAD_B256       24, 10, 0                  ; s[24:31] = topk_w[0..7]

    ; Per-thread byte offset: (tgid * 64 + tid) * 16 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        15, 2, R_IMM(10)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 15, 1                   ; v1 = byte offset

    ; Zero accumulators v[4:7] while scalar loads are in flight
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_WAIT_KMCNT      0

    ; Unrolled 8-slot weighted accumulation in exact slot order 0..7
%assign slot 0
%rep 8
    R4_S_LSHR_B32        32, (16 + slot), R_IMM(31)
    R4_S_CMP_EQ_U32      32, R_IMM(0)               ; SCC=1 if local_ids[slot] >= 0
    R4_S_CBRANCH_SCC0    .skip_ %+ slot
    R4_GLOBAL_LOAD_B128  8, 1, 6, 0                 ; v[8:11] = dn_base[slot, i..i+3]
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, (24 + slot), 8
    R4_V_FMAC_F32_E32    5, (24 + slot), 9
    R4_V_FMAC_F32_E32    6, (24 + slot), 10
    R4_V_FMAC_F32_E32    7, (24 + slot), 11
.skip_ %+ slot:
%if slot < 7
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
%endif
%assign slot slot + 1
%endrep

    ; Store final accumulated v[4:7] to acc_out
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
