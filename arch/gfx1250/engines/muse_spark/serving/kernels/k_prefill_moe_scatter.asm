; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_prefill_moe_scatter.asm
; Deterministic Weighted MoE Scatter-Accumulate (k = 0..7 in exact order)
;
; For each token m = 0..M-1 and dim chunk c = 0..15 (256 F32s/WG, 64 threads x 4 F32s):
; out[m, d..d+3] = sum_{k=0..7, slot[m,k]>=0} topk_weights[m,k] * tile_dn_f32[slot[m,k], d..d+3]
;
; Kernarg (48B):
; +0x00: u64 out_f32 (f32[M, 4096])
; +0x08: u64 tile_dn_f32 (f32[max_tiles*16, 4096])
; +0x10: u64 tok_tile_slot (i32[M, 8])
; +0x18: u64 topk_weights (f32[M, 8])
; +0x20: u32 M
; +0x24: u32 dim (4096)
; +0x28: u64 _pad
; Launch: block_x = 64, grid_x = M * 16 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = m * 16 + c
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=tile_dn, s[8:9]=tok_tile_slot, s[10:11]=topk_w
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M, s13=dim
    R4_S_WAIT_KMCNT      0

    ; m = tgid >> 4, c = tgid & 15
    R4_S_LSHR_B32        14, 2, R_IMM(4)            ; s14 = m
    R4_S_AND_B32         15, 2, R_IMM(15)           ; s15 = c (0..15)
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Load tok_tile_slot[m, 0..7] -> s[16:23] and topk_weights[m, 0..7] -> s[24:31]
    R4_S_LSHL_B32        32, 14, R_IMM(5)           ; m * 32
    R4_S_ADD_CO_U32      8,  8,  32
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B256       16, 8,  0                  ; s[16:23] = slots[0..7]
    R4_S_LOAD_B256       24, 10, 0                  ; s[24:31] = weights[0..7]
    R4_S_WAIT_KMCNT      0

    ; Advance out_f32 += m * 16384 + c * 1024
    R4_S_LSHL_B32        32, 14, R_IMM(14)
    R4_S_LSHL_B32        33, 15, R_IMM(10)          ; c * 1024 (256 F32s = 1024B)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      4,  4,  32
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; Advance tile_dn_f32 base by c * 1024 once
    R4_S_ADD_CO_U32      6,  6,  33
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..1008)
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; acc[0..3] = 0.0f
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    %assign _k 0
    %rep 8
    R4_S_LSHR_B32        34, (16 + _k), R_IMM(31)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_%+_k
    ; row_ptr = tile_dn_f32 + slot * 16384
    R4_S_LSHL_B32        35, (16 + _k), R_IMM(14)
    R4_S_ADD_CO_U32      36, 6, 35
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  8, 1, 36, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, (24 + _k), 8
    R4_V_FMAC_F32_E32    5, (24 + _k), 9
    R4_V_FMAC_F32_E32    6, (24 + _k), 10
    R4_V_FMAC_F32_E32    7, (24 + _k), 11
.skip_%+_k:
    %assign _k _k + 1
    %endrep

    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    R4_GLOBAL_STORE_B32  1, 7, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
