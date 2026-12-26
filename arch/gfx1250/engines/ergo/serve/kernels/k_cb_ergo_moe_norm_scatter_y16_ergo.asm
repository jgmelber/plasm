; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; kernels/k_cb_ergo_moe_norm_scatter_y16_ergo.asm
; Ergo serve, A8W4 (tep4) MoE path: per-route expert_output_norm RMSNorm * topk
; weight, summed per token -> BF16, reading the BF16 tile rows the tep4 expert
; down GEMM (ergo_moe_dn_m{16,32}_n128_k512_b2) writes.
;
; Copy of engine_kernels/k_cb_ergo_moe_norm_scatter_bf16.asm (2026-12-19 working
; tree: agy's tuned version) with two changes:
;   - tile rows are BF16 [rows, 8192] (16 KiB a row, 8x B64 loads a thread,
;     expanded to F32 in registers) instead of F32 [rows, 8192];
;   - the tile of a slot is slot >> tile_shift (kernarg +0x38: 4 for 16-row
;     tiles, 5 for 32-row tiles) instead of slot >> 4.
; Math is unchanged: out[m] = sum_k w[m,k] * y[s] * rsqrt(mean(y[s]^2) + eps)
;   * exp_norm[e], s = tok_tile_slot[m, k] >= 0, e = tile_local_e[s >> shift] & 63.
;
; Kernarg (64B):
;   +0x00: u64 out_bf16      (bf16[M, 8192])
;   +0x08: u64 tile_y_bf16   (bf16[max_tiles*BM, 8192])
;   +0x10: u64 tok_tile_slot (i32[M, 8])
;   +0x18: u64 topk_weights  (f32[M, 8])
;   +0x20: u64 exp_norm      (f32[64, 8192])
;   +0x28: u64 tile_local_e  (i32[max_tiles])
;   +0x30: u32 M
;   +0x34: f32 eps           (1e-12f)
;   +0x38: u32 tile_shift    (log2 BM: 4 or 5)
;   +0x3C: u32 _pad
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 256, vgprs = 112
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f

; Proper gfx1250 16-VGPR granularity: 112 VGPRs -> (7-1)=6 -> rsrc1=0xc00f0006 (4 WGs/CU!)
G1250_KERNEL_DESC_FULL 256, 0, 64, 0xe00f0006, 0x00000084, 0x00000010, 0x0408, 0x0000

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_S_LSHL_B32        36, 2, R_IMM(5)
    R4_S_ADD_CO_U32      8,  8,  36
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 36
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B256       20, 8,  0
    R4_S_LOAD_B256       28, 10, 0
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        36, 2, R_IMM(14)
    R4_S_ADD_CO_U32      4,  4, 36
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 B128 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8  (BF16 B64 off)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = 0

    R4_S_MOV_B32_LIT     46, 0x39000000             ; 1.0f / 8192.0f

    ; Pre-issue ALL valid tile_local_e[slot >> 4] loads into s[48:55] before the k=0..7 loop!
    %assign _p 0
    %rep 8
    R4_S_LSHR_B32        36, (20 + _p), R_IMM(31)
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pre_sk_%+_p
    R4_S_LSHR_B32        36, (20 + _p), 18          ; tile = slot >> tile_shift
    R4_S_LSHL_B32        36, 36, R_IMM(2)
    R4_S_ADD_CO_U32      38, 14, 36
    R4_S_ADD_CO_CI_U32   39, 15, R_IMM(0)
    R4_S_LOAD_B32        (48 + _p), 38, 0
.pre_sk_%+_p:
    %assign _p _p + 1
    %endrep

    %assign _a 80
    %rep 32
    R4_V_MOV_B32_E32     _a, R_IMM(0)
    %assign _a _a + 1
    %endrep
    WAIT_VA_VDST                                    ; gfx1250 hazard fix: v1/v2/v12/v13 -> VMEM/DS
    R4_S_WAIT_KMCNT      0                          ; all tile_local_e[] arrived!

    %assign _k 0
    %rep 8
    %assign _lds_off (_k * 32)      ; a slot a route: a wave may store its next sum while another still reads this one
    R4_S_LSHR_B32        36, (20 + _k), R_IMM(31)
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_%+_k

    R4_S_LSHL_B32        36, (20 + _k), R_IMM(14)   ; slot * 16384 (bf16 row)
    R4_S_LSHR_B32        42, (20 + _k), R_IMM(18)
    R4_S_ADD_CO_U32      38, 6, 36
    R4_S_ADD_CO_CI_U32   39, 7, 42
    R4_S_AND_B32         37, (48 + _k), R_IMM(0x3F)
    R4_S_LSHL_B32        36, 37, R_IMM(15)
    R4_S_ADD_CO_U32      40, 12, 36
    R4_S_ADD_CO_CI_U32   41, 13, R_IMM(0)

    ; 4 bf16 (columns tid*4 + 1024 i .. +3) into the low half of v[16+4i : 19+4i]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0): VALU of the route before still reads these VGPRs
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B64   (16 + 4*_i), 2, 38, (2048 * _i)
    %assign _i _i + 1
    %endrep
    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (48 + 4*_i), 1, 40, (4096 * _i)
    %assign _i _i + 1
    %endrep
    ; Wait for x (8 exp_norm loads stay in flight during sum_sq reduction!)
    R4_S_WAIT_LOADCNT    8

    ; bf16 -> f32 in place: v[16+4i] = (c0, c1), v[17+4i] = (c2, c3) -> v[16+4i .. 19+4i]
    %assign _i 0
    %rep 8
    G1250_V_AND_B32_E32     (19 + 4*_i), S_LIT32, (17 + 4*_i), 0xffff0000
    G1250_V_LSHLREV_B32_E32 (18 + 4*_i), R_IMM(16), (17 + 4*_i)
    G1250_V_AND_B32_E32     (17 + 4*_i), S_LIT32, (16 + 4*_i), 0xffff0000
    G1250_V_LSHLREV_B32_E32 (16 + 4*_i), R_IMM(16), (16 + 4*_i)
    %assign _i _i + 1
    %endrep

    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 0
    %rep 32
    R4_V_FMAC_F32_E32    4, R_VSRC(16 + _i), (16 + _i)
    %assign _i _i + 1
    %endrep

    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 43, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_%+_k
    WAIT_VA_VDST                                    ; gfx1250 hazard fix: VALU v4 -> DS store
    R4_DS_STORE_B32      12, 4, _lds_off
    R4_S_WAIT_DSCNT      0
.sk_st_%+_k:
    R4_S_MOV_B32         S_EXEC_LO, 43
    R4_S_BARRIER
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1): the sum in v4
    R4_DS_LOAD_B32       4,  13, (_lds_off + 0)
    R4_DS_LOAD_B32       5,  13, (_lds_off + 4)
    R4_DS_LOAD_B32       6,  13, (_lds_off + 8)
    R4_DS_LOAD_B32       7,  13, (_lds_off + 12)
    R4_DS_LOAD_B32       8,  13, (_lds_off + 16)
    R4_DS_LOAD_B32       9,  13, (_lds_off + 20)
    R4_DS_LOAD_B32       10, 13, (_lds_off + 24)
    R4_DS_LOAD_B32       11, 13, (_lds_off + 28)
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     4,  R_VSRC(4),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  6
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8

    R4_V_MUL_F32_E32     5, 46, 4
    R4_V_ADD_F32_E32     5, 17, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)
    R4_V_MUL_F32_E32     5, (28 + _k), 5

    R4_S_WAIT_LOADCNT    0                          ; ensure exp_norm landed
    %assign _i 0
    %rep 32
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), (48 + _i)
    R4_V_FMAC_F32_E32    (80 + _i), R_VSRC(16 + _i), 5
    %assign _i _i + 1
    %endrep

.skip_%+_k:
    %assign _k _k + 1
    %endrep

    ; Hardware RNE BF16 pack (16 instructions instead of 176!)
    %assign _j 0
    %rep 16
    G1250_V_CVT_PK_BF16_F32 (16 + _j), R_VSRC(80 + 2*_j), R_VSRC(81 + 2*_j)
    %assign _j _j + 1
    %endrep
    WAIT_VA_VDST                                    ; gfx1250 hazard fix: VALU v[16:31] -> VMEM store

    ; 8x B64 coalesced stores (instead of 16x B32!)
    %assign _i 0
    %rep 8
    G1250_GLOBAL_STORE_B64 2, (16 + 2*_i), 4, (2048 * _i)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; 16 KB instruction-prefetch guard
    times 4096 dd 0xBF800000
