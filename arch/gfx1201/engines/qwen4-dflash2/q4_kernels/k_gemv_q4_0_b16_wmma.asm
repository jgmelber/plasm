; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_q4_0_b16_wmma.asm
; Pure-NASM RDNA4 (gfx1201) Wave32 B=16 Q4_0 x Q8_1 Dense Matvec via WMMA
;
; Computes Y[16, M] = X_q8_1[16, K] @ W_q4_0[M, K]^T using hardware
; v_wmma_i32_16x16x16_iu8 (neg_lo:[1,1,0], signed int8 x signed int8 -> int32).
;
; Key RDNA4 Wave32 insight:
;   Each Q4_0 block (32 elems = 2B fp16 d_w + 16B qs) maps 1:1 to TWO K=16
;   WMMA steps with ZERO shuffles/transposes:
;     - Lane l (col = l & 15, k_half = l >> 4) loads 8B qs[k_half*8 .. +7].
;     - B_lo = qs & 0x0F0F0F0F         -> q_w[col, 0..15]  (elements 0..15)
;     - B_hi = (qs >> 4) & 0x0F0F0F0F  -> q_w[col, 16..31] (elements 16..31)
;     - 2x v_wmma_i32_16x16x16_iu8 computes ALL 16x16 = 256 32-elem dot products!
;   4 waves/WG (block_x = 128) share X_q8_1 for K=128 (4 blocks) in 2,560B LDS,
;   reading W_q4_0 ONCE from GDDR6 across all 16 tokens!
;
; Kernarg (48B, ABI-compatible with k_gemv_q4_0_b8_fast):
;   +0x00: u64 y_base       (float[16, M], row stride = y_stride bytes)
;   +0x08: u64 W_q4_0       (Q4_0 [M, K], row stride = (K/32)*18 bytes)
;   +0x10: u64 x_q8_1_base  (Q8_1 [16, K], row stride = x_stride bytes)
;   +0x18: u32 M            (output rows, M % 64 == 0)
;   +0x1C: u32 K            (inner dim, K % 128 == 0)
;   +0x20: u32 y_stride     (bytes between Y tokens, e.g. M * 4)
;   +0x24: u32 x_stride     (bytes between X tokens, e.g. (K / 32) * 40)
;
; Launch:
;   block_x   = 128 (4 Wave32s = 64 output rows / WG)
;   grid_x    = (M / 64) * 128
;   lds_bytes = 2560
;   VGPRs     = 60 (v0..v59, fits in 64-VGPR granularity)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

; --- Verified GFX12 (RDNA4) Wave32 WMMA & DS b64/b128 macros (llvm-mc --mcpu=gfx1201) ---
; v_wmma_i32_16x16x16_iu8 v[vdst:vdst+7], src0(2), src1(2), src2(8 or 0) neg_lo:[1,1,0]
; neg_lo:[1,1,0] => signed i8 x signed i8 (Q4_0 nibbles 0..15 fit in i8; Q8_1 is i8)
%macro R4_V_WMMA_I32_16X16X16_I8 4          ; vdst, src0, src1, src2
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3                    ; vaddr, vdata(2), offset16
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3                     ; vdst(2), vaddr, offset16
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3                   ; vaddr, vdata(4), offset16
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3                    ; vdst(4), vaddr, offset16
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

; ----------------------------------------------------------------------------
; One Q4_0 x Q8_1 block (32 elements, 16 rows x 16 tokens) via 2x WMMA:
;   %1 = kb (0..3)
;   %2 = v_dw (u16 fp16 scale VGPR, 20..23)
;   %3 = v_qs (base of 2 VGPRs holding 8B qs, 24/26/28/30)
;   %4 = loadcnt threshold before unpacking this block (6, 4, 2, 0)
; ----------------------------------------------------------------------------
%macro WMMA_Q4_STEP 4
    ; Load A_lo (elems 0..15) and A_hi (elems 16..31) from LDS while W lands
    R4_DS_LOAD_B64       40, 2, ((%1) * 256)
    R4_DS_LOAD_B64       42, 2, (1024 + (%1) * 256)

    ; Wait only for this block's W loads (rest stay in flight!)
    R4_S_WAIT_LOADCNT    %4

    ; Unpack W nibbles -> B_lo (v[44:45]) & B_hi (v[46:47]) + cvt d_w -> fp32 (v52)
    R4_V_AND_B32_E32     44, 26, (%3)
    R4_V_AND_B32_E32     45, 26, ((%3) + 1)
    R4_V_LSHRREV_B32_E32 46, R_IMM(4), (%3)
    R4_V_LSHRREV_B32_E32 47, R_IMM(4), ((%3) + 1)
    R4_V_AND_B32_E32     46, 26, 46
    R4_V_AND_B32_E32     47, 26, 47
    R4_V_CVT_F32_F16_E32 52, R_VSRC(%2)

    R4_S_WAIT_DSCNT      0

    ; 2x K=16 WMMA -> v[32:39] = exact 32-elem int32 dot products for 16 rows x 16 tokens!
    ; Prefetch Pair 0 (v[48:51]) & Pair 1 (v[56:59]) during WMMAs!
    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(40), R_VSRC(44), R_IMM(0)
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 0)
    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(42), R_VSRC(46), R_VSRC(32)
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 16)

    ; Double-buffered (d_x, s_x) dequantize & accumulate (zero LDS stalls!):
    ; Pair 0: r = 0, 1 (wait for Pair 0 while Pair 1 stays in flight)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(32)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    53, 27, 49
    R4_V_FMAC_F32_E32    8,  R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(33)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    53, 27, 51
    R4_V_FMAC_F32_E32    9,  R_VSRC(52), 53

    ; Issue Pair 2 into v[48:51], consume Pair 1 from v[56:59]
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 32)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(34)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    53, 27, 57
    R4_V_FMAC_F32_E32    10, R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(35)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    53, 27, 59
    R4_V_FMAC_F32_E32    11, R_VSRC(52), 53

    ; Issue Pair 3 into v[56:59], consume Pair 2 from v[48:51]
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 48)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(36)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    53, 27, 49
    R4_V_FMAC_F32_E32    12, R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(37)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    53, 27, 51
    R4_V_FMAC_F32_E32    13, R_VSRC(52), 53

    ; Consume Pair 3 from v[56:59]
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_I32_E32 53, R_VSRC(38)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    53, 27, 57
    R4_V_FMAC_F32_E32    14, R_VSRC(52), 53

    R4_V_CVT_F32_I32_E32 53, R_VSRC(39)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    53, 27, 59
    R4_V_FMAC_F32_E32    15, R_VSRC(52), 53
%endmacro

; 64-byte HSA Kernel Descriptor: entry=256, kernarg=48, lds=2560, vgprs=60, rsrc2=0x80
RDNA4_KERNEL_DESC 256, 48, 2560, 60, 0, 0x80
times (256 - 64) db 0

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x, s10=M, s11=K
    R4_S_LOAD_B64        12, 0, 32                  ; s12=y_stride, s13=x_stride
    R4_S_WAIT_KMCNT      0

    ; --- Wave & row geometry ---
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0            ; v55 = tid >> 5 (wave 0..3)
    R4_V_READFIRSTLANE_B32 14, 55                   ; s14 = wave_id (0..3)
    R4_S_LSHL_B32        15, 2, R_IMM(6)            ; s15 = tgid_x * 64
    R4_S_LSHL_B32        28, 14, R_IMM(4)           ; s28 = wave_id * 16
    R4_S_ADD_CO_U32      15, 15, 28                 ; s15 = row_base = tgid_x*64 + wave_id*16

    ; w_row_stride = (K / 32) * 18
    R4_S_LSHR_B32        16, 11, R_IMM(5)
    R4_S_MUL_I32         16, 16, R_IMM(18)          ; s16 = w_row_stride
    R4_S_LSHR_B32        17, 11, R_IMM(7)           ; s17 = k_iters = K / 128

    ; Advance W_ptr += row_base * w_row_stride
    R4_S_MUL_I32         28, 15, 16
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Constants
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = k_idx = 0
    R4_S_MOV_B32_LIT     19, 72                     ; 4 * 18B/iter for W
    R4_S_MOV_B32_LIT     20, 160                    ; 4 * 40B/iter for X
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0xC1000000             ; -8.0f

    ; --- Precompute per-lane addressing ---
    ; v54 = lane = tid & 31, v55 = col = lane & 15, v17 = k_half = lane >> 4
    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54          ; col (0..15)
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54           ; k_half (0 or 1)

    ; v2 = v_lds_ld_a = col * 16 + k_half * 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 55
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 54

    ; v3 = v_lds_ld_dx = 2048 + k_half * 64
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 17
    R4_V_MOV_B32_LIT     54, 2048
    R4_V_ADD_NC_U32_E32  3, R_VSRC(54), 3

    ; v4 = v_w_d_off = col * w_row_stride
    R4_V_MUL_LO_U32      4, R_VSRC(55), 16
    ; v5 = v_w_q_off = v_w_d_off + 2 + k_half * 8
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  54, R_IMM(2), 54
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54

    ; Cooperative X q_x load addressing (all 128 threads):
    ;   tok_q = tid >> 3 (0..15), kb_q = (tid >> 1) & 3 (0..3), half_q = tid & 1 (0..1)
    R4_V_LSHRREV_B32_E32 54, R_IMM(3), 0            ; v54 = tok_q
    R4_V_LSHRREV_B32_E32 55, R_IMM(1), 0
    R4_V_AND_B32_E32     55, R_IMM(3), 55           ; v55 = kb_q
    R4_V_AND_B32_E32     18, R_IMM(1), 0            ; v18 = half_q

    ; v6 = v_x_q_off = tok_q * x_stride + kb_q * 40 + 8 + half_q * 16
    R4_V_MUL_LO_U32      6, R_VSRC(54), 13
    R4_V_MUL_LO_U32      19, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 18
    R4_V_ADD_NC_U32_E32  19, R_IMM(8), 19
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 19

    ; v1 = v_lds_st_q = half_q * 1024 + kb_q * 256 + tok_q * 16
    R4_V_LSHLREV_B32_E32 1, R_IMM(10), 18
    R4_V_LSHLREV_B32_E32 19, R_IMM(8), 55
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 54
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19

    ; Cooperative X (d_x, s_x) load addressing (Wave 0 & Wave 1: tid = 0..63):
    ;   tok_d = tid >> 2 (0..15), kb_d = tid & 3 (0..3)
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 0            ; v54 = tok_d
    R4_V_AND_B32_E32     55, R_IMM(3), 0            ; v55 = kb_d
    ; v7 = v_x_d_off = tok_d * x_stride + kb_d * 40
    R4_V_MUL_LO_U32      7, R_VSRC(54), 13
    R4_V_MUL_LO_U32      19, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 19
    ; v16 = v_lds_st_d = 2048 + kb_d * 128 + tok_d * 8
    R4_V_LSHLREV_B32_E32 16, R_IMM(7), 55
    R4_V_LSHLREV_B32_E32 19, R_IMM(3), 54
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 19
    R4_V_MOV_B32_LIT     19, 2048
    R4_V_ADD_NC_U32_E32  16, R_VSRC(19), 16

    ; --- Zero 8 FP32 accumulators v[8:15] ---
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_MOV_B32_E32     12, R_IMM(0)
    R4_V_MOV_B32_E32     13, R_IMM(0)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)

    ; =========================================================================
    ; Main K-loop: 128 elements (4 Q4_0 blocks) per iteration
    ; =========================================================================
.k_loop:
    ; 1. Issue X cooperative loads (all 4 waves load q_x; Wave 0..1 load d_x, s_x)
    R4_GLOBAL_LOAD_B128  48, 6, 8, 0                ; v[48:51] = q_x (16B)
    R4_S_CMP_LT_U32      14, R_IMM(2)               ; wave_id < 2? (uniform!)
    R4_S_CBRANCH_SCC0    .no_dxsx_ld
    R4_GLOBAL_LOAD_B64   52, 7, 8, 0                ; v[52:53] = (d_x, s_x) (8B)
.no_dxsx_ld:

    ; 2. Prefetch all 4 Q4_0 blocks of W_q4_0 for this wave's 16 rows (72B/row)
    R4_GLOBAL_LOAD_U16   20, 4, 6, 0
    R4_GLOBAL_LOAD_B64   24, 5, 6, 0
    R4_GLOBAL_LOAD_U16   21, 4, 6, 18
    R4_GLOBAL_LOAD_B64   26, 5, 6, 18
    R4_GLOBAL_LOAD_U16   22, 4, 6, 36
    R4_GLOBAL_LOAD_B64   28, 5, 6, 36
    R4_GLOBAL_LOAD_U16   23, 4, 6, 54
    R4_GLOBAL_LOAD_B64   30, 5, 6, 54

    ; Wait ONLY for X loads (8 W loads stay in flight during ds_store + s_barrier!)
    R4_S_WAIT_LOADCNT    8
    R4_DS_STORE_B128     1, 48, 0
    R4_S_CMP_LT_U32      14, R_IMM(2)
    R4_S_CBRANCH_SCC0    .no_dxsx_st
    R4_DS_STORE_B64      16, 52, 0
.no_dxsx_st:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 3. Execute 4x Q4_0 WMMA steps (8x v_wmma_i32_16x16x16_iu8 per K=128!)
    WMMA_Q4_STEP         0, 20, 24, 6
    WMMA_Q4_STEP         1, 21, 26, 4
    WMMA_Q4_STEP         2, 22, 28, 2
    WMMA_Q4_STEP         3, 23, 30, 0

    R4_S_BARRIER

    ; 4. Advance W_ptr += 72, X_ptr += 160
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .k_loop

    ; =========================================================================
    ; Epilogue: coalesced store of Y[0..15, row_base + col]
    ; =========================================================================
    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54          ; col (0..15)
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54           ; k_half (0 or 1)
    R4_V_LSHLREV_B32_E32 17, R_IMM(3), 17           ; tok_base = k_half * 8 (0 or 8)

    ; y_wave = y_base + row_base * 4
    R4_S_LSHL_B32        28, 15, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; v7 = tok_base * y_stride + col * 4
    R4_V_MUL_LO_U32      7, R_VSRC(17), 12
    R4_V_LSHLREV_B32_E32 55, R_IMM(2), 55
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 55

%assign _r 0
%rep 8
    R4_GLOBAL_STORE_B32  7, (8 + _r), 4, 0
%if _r < 7
    R4_V_ADD_NC_U32_E32  7, 12, 7                   ; v7 += y_stride
%endif
%assign _r _r + 1
%endrep

    R4_S_ENDPGM
