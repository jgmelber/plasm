; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_scatter_bf16.asm
; Deterministic Weighted MoE Scatter-Accumulate -> BF16 P2P Output (2x smaller XGMI!)
;
; For each token m = 0..M-1 and chunk c = 0..7 (512 elems/WG, 64 threads x 8 elems):
; acc[0..7] = sum_{k=0..7, slot[m,k]>=0} topk_weights[m,k] * tile_dn_f32[slot[m,k], d..d+7]
; out_bf16[m, d..d+7] = rne_bf16(acc[0..7]) (1x G1250_GLOBAL_STORE_B128!)
;
; Kernarg (48B):
; +0x00: u64 out_bf16 (bf16[M, 4096])
; +0x08: u64 tile_dn_f32 (f32[max_tiles*16, 4096])
; +0x10: u64 tok_tile_slot (i32[M, 8])
; +0x18: u64 topk_weights (f32[M, 8])
; +0x20: u32 M
; +0x24: u32 dim (4096)
; +0x28: u64 _pad
; Launch: block_x = 64, grid_x = M * 8 * 64, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%2)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  21, 38, (%2)
    R4_V_ADD_NC_U32_E32  21, R_VSRC(20), 21
    R4_V_LSHRREV_B32_E32 21, R_IMM(16), 21

    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%3)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  (%1), 38, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(20), (%1)
    R4_V_AND_B32_E32     (%1), 39, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 21
%endmacro

GFX1250_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = m * 8 + c
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_bf16, s[6:7]=tile_dn, s[8:9]=slots, s[10:11]=weights
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M, s13=dim
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        14, 2, R_IMM(3)            ; s14 = m
    R4_S_AND_B32         15, 2, R_IMM(7)            ; s15 = c (0..7)
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Load tok_tile_slot[m, 0..7] -> s[16:23] and topk_weights[m, 0..7] -> s[24:31]
    R4_S_LSHL_B32        32, 14, R_IMM(5)
    R4_S_ADD_CO_U32      8,  8,  32
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B256       16, 8,  0
    R4_S_LOAD_B256       24, 10, 0
    R4_S_WAIT_KMCNT      0

    ; out_bf16 += m * 8192 + c * 1024 = tgid * 1024
    R4_S_LSHL_B32        32, 2, R_IMM(10)
    R4_S_ADD_CO_U32      4,  4, 32
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)

    ; tile_dn_f32 += c * 2048 (512 F32s = 2048 B)
    R4_S_LSHL_B32        33, 15, R_IMM(11)
    R4_S_ADD_CO_U32      6,  6,  33
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (BF16 store offset)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32 (F32 load offset, 8 contiguous F32s)
    %assign _a 4
    %rep 8
    R4_V_MOV_B32_E32     _a, R_IMM(0)
    %assign _a _a + 1
    %endrep

    %assign _k 0
    %rep 8
    R4_S_LSHR_B32        34, (16 + _k), R_IMM(31)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_%+_k
    R4_S_LSHL_B32        35, (16 + _k), R_IMM(14)   ; slot * 16384
    R4_S_ADD_CO_U32      36, 6, 35
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  12, 2, 36, 0
    R4_GLOBAL_LOAD_B128  16, 2, 36, 16
    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 8
    R4_V_FMAC_F32_E32    (4 + _j), (24 + _k), (12 + _j)
    %assign _j _j + 1
    %endrep
.skip_%+_k:
    %assign _k _k + 1
    %endrep

    R4_S_MOV_B32_LIT     38, 0x00007FFF
    R4_S_MOV_B32_LIT     39, 0xFFFF0000
    PACK_2F32_BF16 12, 4,  5
    PACK_2F32_BF16 13, 6,  7
    PACK_2F32_BF16 14, 8,  9
    PACK_2F32_BF16 15, 10, 11
    G1250_GLOBAL_STORE_B128 1, 12, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
