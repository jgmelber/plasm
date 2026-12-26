; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_norm_scatter_bf16.asm
; Fused Post-Expert ZC_INSCALED RMSNorm + Deterministic Weighted MoE Scatter
; -> BF16 P2P Output (Eliminates k_cb_rmsnorm_tiles_persist = -62 dispatches/step
; and eliminates 2 full HBM4 round-trips of tile_dn_f32!)
;
; 100% BIT-EXACT with k_cb_rmsnorm_tiles_persist + k_cb_moe_scatter_bf16!
; 1 WG = 1 token m (0..M-1), 256 threads/WG (8 Wave32s, 16 F32/lane = 4096).
;
; Kernarg (56B):
; +0x00: u64 out_bf16 (bf16[M, 4096])
; +0x08: u64 tile_dn_f32 (f32[max_tiles*16, 4096])
; +0x10: u64 tok_tile_slot (i32[M, 8])
; +0x18: u64 topk_weights (f32[M, 8])
; +0x20: u64 w_bf16 (bf16[4096] post_expert_norm, ZC_INSCALED)
; +0x28: u32 M
; +0x2C: f32 eps (1e-8f)
; +0x30: u64 _pad
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi (uses v14, v15 scratch; s38=0x7FFF, s39=0xFFFF0000)
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%2)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 38, (%2)
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%3)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  (%1), 38, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(14), (%1)
    R4_V_AND_B32_E32     (%1), 39, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 15
%endmacro

GFX1250_KERNEL_DESC 256, 56, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (0..M-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_bf16, s[6:7]=tile_dn, s[8:9]=slots, s[10:11]=weights
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=w_bf16, s14=M, s15=eps
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Load tok_tile_slot[m, 0..7] -> s[16:23] and topk_weights[m, 0..7] -> s[24:31]
    R4_S_LSHL_B32        32, 2, R_IMM(5)
    R4_S_ADD_CO_U32      8,  8,  32
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B256       16, 8,  0
    R4_S_LOAD_B256       24, 10, 0
    R4_S_WAIT_KMCNT      0

    ; out_bf16 += m * 8192 (m << 13)
    R4_S_LSHL_B32        32, 2, R_IMM(13)
    R4_S_ADD_CO_U32      4,  4, 32
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)

    ; Precompute offsets
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 B128 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8 (BF16 B64 off)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = 0

    R4_S_MOV_B32_LIT     38, 0x00007FFF
    R4_S_MOV_B32_LIT     39, 0xFFFF0000
    R4_S_MOV_B32_LIT     40, 0x39800000             ; 1.0f / 4096.0f

    ; Zero accumulators v[48..63]
    %assign _a 48
    %rep 16
    R4_V_MOV_B32_E32     _a, R_IMM(0)
    %assign _a _a + 1
    %endrep

    ; Check if this token has ANY local expert slots (skip w_bf16 load if none!)
    R4_S_MOV_B32         34, R_IMM(0)
    %assign _k 0
    %rep 8
    R4_S_LSHR_B32        35, (16 + _k), R_IMM(31)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chk_next_%+_k
    R4_S_MOV_B32         34, R_IMM(1)
.chk_next_%+_k:
    %assign _k _k + 1
    %endrep
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_store

    ; Preload 16 eff_w = (1.0f + w_bf16) into v[32..47]
    R4_GLOBAL_LOAD_B64   16, 2, 12, 0
    R4_GLOBAL_LOAD_B64   18, 2, 12, 2048
    R4_GLOBAL_LOAD_B64   20, 2, 12, 4096
    R4_GLOBAL_LOAD_B64   22, 2, 12, 6144
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (32 + _d*2 + 0), R_IMM(16), (16 + _d)
    R4_V_AND_B32_E32     (32 + _d*2 + 1), 39, (16 + _d)
    R4_V_ADD_F32_E32     (32 + _d*2 + 0), R_F1, (32 + _d*2 + 0)
    R4_V_ADD_F32_E32     (32 + _d*2 + 1), R_F1, (32 + _d*2 + 1)
    %assign _d _d + 1
    %endrep

    ; Loop over 8 expert slots
    %assign _k 0
    %rep 8
    R4_S_LSHR_B32        34, (16 + _k), R_IMM(31)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_%+_k

    R4_S_LSHL_B32        35, (16 + _k), R_IMM(14)   ; slot * 16384
    R4_S_ADD_CO_U32      36, 6, 35
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)

    R4_GLOBAL_LOAD_B128  16, 1, 36, 0
    R4_GLOBAL_LOAD_B128  20, 1, 36, 4096
    R4_GLOBAL_LOAD_B128  24, 1, 36, 8192
    R4_GLOBAL_LOAD_B128  28, 1, 36, 12288
    R4_S_WAIT_LOADCNT    0

    ; z = eff_w * x; sum_sq = sum(z^2) -> v4
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), (32 + _i)
    R4_V_FMAC_F32_E32    4, R_VSRC(16 + _i), (16 + _i)
    %assign _i _i + 1
    %endrep

    ; Reduce sum_sq across 256 threads via 32B LDS
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_%+_k
    R4_DS_STORE_B32      12, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st_%+_k:
    R4_S_MOV_B32         S_EXEC_LO, 41
    R4_S_BARRIER
    R4_DS_LOAD_B32       4,  13, 0
    R4_DS_LOAD_B32       5,  13, 4
    R4_DS_LOAD_B32       6,  13, 8
    R4_DS_LOAD_B32       7,  13, 12
    R4_DS_LOAD_B32       8,  13, 16
    R4_DS_LOAD_B32       9,  13, 20
    R4_DS_LOAD_B32       10, 13, 24
    R4_DS_LOAD_B32       11, 13, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_ADD_F32_E32     4,  R_VSRC(4),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  6
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8

    ; inv_rms = rsqrt(sum_sq / 4096 + eps) -> v5
    R4_V_MUL_F32_E32     5, 40, 4
    R4_V_ADD_F32_E32     5, 15, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; z_norm = z * inv_rms; acc += topk_w * z_norm (100% bit-exact!)
    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), 5
    R4_V_FMAC_F32_E32    (48 + _i), (24 + _k), (16 + _i)
    %assign _i _i + 1
    %endrep

.skip_%+_k:
    %assign _k _k + 1
    %endrep

.do_store:
    ; Pack 16 F32s (v[48..63]) -> 8 u32s (v[16..23]) and store 4x B64 (or 8x B32)
    PACK_2F32_BF16 16, 48, 49
    PACK_2F32_BF16 17, 50, 51
    PACK_2F32_BF16 18, 52, 53
    PACK_2F32_BF16 19, 54, 55
    PACK_2F32_BF16 20, 56, 57
    PACK_2F32_BF16 21, 58, 59
    PACK_2F32_BF16 22, 60, 61
    PACK_2F32_BF16 23, 62, 63

    R4_GLOBAL_STORE_B32  2, 16, 4, 0
    R4_GLOBAL_STORE_B32  2, 17, 4, 4
    R4_GLOBAL_STORE_B32  2, 18, 4, 2048
    R4_GLOBAL_STORE_B32  2, 19, 4, 2052
    R4_GLOBAL_STORE_B32  2, 20, 4, 4096
    R4_GLOBAL_STORE_B32  2, 21, 4, 4100
    R4_GLOBAL_STORE_B32  2, 22, 4, 6144
    R4_GLOBAL_STORE_B32  2, 23, 4, 6148
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
