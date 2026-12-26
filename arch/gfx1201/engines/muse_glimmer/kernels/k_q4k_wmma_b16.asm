; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_q4k_wmma_b16.asm
; Pure-NASM RDNA4 (gfx1201) Wave32 Hardware WMMA Q4_K x Q8_1 GEMM (B = 1..16)
;
; Computes Y[0..B-1, 0..M-1] = X_q8_1[0..B-1, K] @ W_q4_k[M, K]^T using hardware
; v_wmma_i32_16x16x16_iu8 (neg_lo:[1,1,0], signed int8 x signed int8 -> int32).
;
;   - 4 Wave32s / WG (block_x = 128) = 64 output rows / WG (16 rows / wave)
;   - All Muse Glimmer & DFlash-2 shapes are exact multiples of M=64, K=256!
;   - Cooperative 3-load/thread X_q8_1 stream into 5,120 B LDS per 256-elem superblock
;   - Ping-pong W_q4_k qs prefetch across groups g=0,1,2,3 overlapped with 16x WMMA
;   - 60 VGPRs (64-VGPR granularity -> max occupancy!), 5,120 B LDS
;   - Exact Q4_K x Q8_1 math: sum_{sb,sub} (d*sc*dx*dot_i32 - dmin*m*sx)
;
; Kernarg (48B, identical ABI to k_q4k_gemm_r4_* / k_q4k_lds_r4_*):
;   +0x00: u64 y              (float[B, y_stride/4])
;   +0x08: u64 W_q4k          (M rows of (K/256)*144 bytes)
;   +0x10: u64 x_q8           (Q8_1[16, x_stride/40], allocated for 16 tokens)
;   +0x18: u32 M              (multiple of 64)
;   +0x1C: u32 K              (multiple of 256)
;   +0x20: u32 B              (1..16)
;   +0x24: u32 y_stride_bytes (e.g. M * 4)
;   +0x28: u32 x_stride_bytes (e.g. (K / 32) * 40)
;   +0x2C: u32 pad
; Launch: block_x = 128, grid_x = (M / 64) * 128 (= M * 2), lds_bytes = 5120
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

; --- Verified GFX12 (RDNA4) Wave32 WMMA & DS b64/b128 macros ---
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
; One 32-element Q4_K sub-block (sb8 = 0..7) via 2x WMMA + double-buffered (dx,sx)
; Expects B_lo in v[44:45], B_hi in v[46:47], d in v17, -dmin in v18,
;         sc03/m03/sc47/m47 in v20..v23.
; Clobbers v[32:43], v[48:53], v[56:59], v19.
; ----------------------------------------------------------------------------
%macro WMMA_Q4K_SUB 1                       ; sb8 (0..7)
    %if (%1) < 4
        %assign _sc_v 20
        %assign _m_v  21
    %else
        %assign _sc_v 22
        %assign _m_v  23
    %endif
    %assign _boff (((%1) & 3) * 8)

    ; Load A_lo (elems 0..15) and A_hi (elems 16..31) for sub-block sb8 from LDS
    R4_DS_LOAD_B64       40, 2, ((%1) * 256)
    R4_DS_LOAD_B64       42, 2, (2048 + (%1) * 256)

    ; Unpack dsc = d * sc[sb8] -> v52, dm_neg = (-dmin) * m[sb8] -> v19 while LDS loads!
    R4_V_BFE_U32         52, R_VSRC(_sc_v), R_IMM(_boff), R_IMM(8)
    R4_V_BFE_U32         19, R_VSRC(_m_v),  R_IMM(_boff), R_IMM(8)
    R4_V_CVT_F32_U32_E32 52, R_VSRC(52)
    R4_V_CVT_F32_U32_E32 19, R_VSRC(19)
    R4_V_MUL_F32_E32     52, R_VSRC(17), 52         ; v52 = dsc
    R4_V_MUL_F32_E32     19, R_VSRC(18), 19         ; v19 = -dm

    R4_S_WAIT_DSCNT      0

    ; 2x K=16 WMMA -> v[32:39] = exact 32-elem int32 dot products (16 rows x 16 tokens)
    ; Prefetch (dx, sx) Pair 0 (v[48:51]) & Pair 1 (v[56:59]) during WMMAs!
    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(40), R_VSRC(44), R_IMM(0)
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 0)
    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(42), R_VSRC(46), R_VSRC(32)
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 16)

    ; Pair 0 (r = 0, 1)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(32)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    8,  R_VSRC(52), 53
    R4_V_FMAC_F32_E32    8,  R_VSRC(19), 49

    R4_V_CVT_F32_I32_E32 53, R_VSRC(33)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    9,  R_VSRC(52), 53
    R4_V_FMAC_F32_E32    9,  R_VSRC(19), 51

    ; Issue Pair 2 into v[48:51], consume Pair 1 from v[56:59]
    R4_DS_LOAD_B128      48, 3, ((%1) * 128 + 32)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(34)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    10, R_VSRC(52), 53
    R4_V_FMAC_F32_E32    10, R_VSRC(19), 57

    R4_V_CVT_F32_I32_E32 53, R_VSRC(35)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    11, R_VSRC(52), 53
    R4_V_FMAC_F32_E32    11, R_VSRC(19), 59

    ; Issue Pair 3 into v[56:59], consume Pair 2 from v[48:51]
    R4_DS_LOAD_B128      56, 3, ((%1) * 128 + 48)
    R4_S_WAIT_DSCNT      1
    R4_V_CVT_F32_I32_E32 53, R_VSRC(36)
    R4_V_MUL_F32_E32     53, R_VSRC(48), 53
    R4_V_FMAC_F32_E32    12, R_VSRC(52), 53
    R4_V_FMAC_F32_E32    12, R_VSRC(19), 49

    R4_V_CVT_F32_I32_E32 53, R_VSRC(37)
    R4_V_MUL_F32_E32     53, R_VSRC(50), 53
    R4_V_FMAC_F32_E32    13, R_VSRC(52), 53
    R4_V_FMAC_F32_E32    13, R_VSRC(19), 51

    ; Consume Pair 3 from v[56:59]
    R4_S_WAIT_DSCNT      0
    R4_V_CVT_F32_I32_E32 53, R_VSRC(38)
    R4_V_MUL_F32_E32     53, R_VSRC(56), 53
    R4_V_FMAC_F32_E32    14, R_VSRC(52), 53
    R4_V_FMAC_F32_E32    14, R_VSRC(19), 57

    R4_V_CVT_F32_I32_E32 53, R_VSRC(39)
    R4_V_MUL_F32_E32     53, R_VSRC(58), 53
    R4_V_FMAC_F32_E32    15, R_VSRC(52), 53
    R4_V_FMAC_F32_E32    15, R_VSRC(19), 59
%endmacro

; Process one 64-element Q4_K group g (0..3) from qs in v[qs_v .. qs_v+3]:
;   qs_v+0..1 = bytes 0..15  (elems 0..15 of sub 2g [lo] and 2g+1 [hi])
;   qs_v+2..3 = bytes 16..31 (elems 16..31 of sub 2g [lo] and 2g+1 [hi])
%macro WMMA_Q4K_GROUP 3                     ; g (0..3), qs_v (24 or 28), wait_cnt
    R4_S_WAIT_LOADCNT    %3
    ; Sub-block 2*g: low nibbles of q0 & q1 -> B_lo=v[44:45], B_hi=v[46:47]
    R4_V_AND_B32_E32     44, 26, (%2 + 0)
    R4_V_AND_B32_E32     45, 26, (%2 + 1)
    R4_V_AND_B32_E32     46, 26, (%2 + 2)
    R4_V_AND_B32_E32     47, 26, (%2 + 3)
    WMMA_Q4K_SUB         ((%1) * 2 + 0)

    ; Sub-block 2*g + 1: high nibbles of q0 & q1 -> B_lo=v[44:45], B_hi=v[46:47]
    R4_V_LSHRREV_B32_E32 44, R_IMM(4), (%2 + 0)
    R4_V_LSHRREV_B32_E32 45, R_IMM(4), (%2 + 1)
    R4_V_LSHRREV_B32_E32 46, R_IMM(4), (%2 + 2)
    R4_V_LSHRREV_B32_E32 47, R_IMM(4), (%2 + 3)
    R4_V_AND_B32_E32     44, 26, 44
    R4_V_AND_B32_E32     45, 26, 45
    R4_V_AND_B32_E32     46, 26, 46
    R4_V_AND_B32_E32     47, 26, 47
    WMMA_Q4K_SUB         ((%1) * 2 + 1)
%endmacro

RDNA4_KERNEL_DESC 256, 48, 5120, 60, 0, 0x80
times (256 - 64) db 0

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid_x (0..M/64 - 1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x_q8, s10=M, s11=K
    R4_S_LOAD_B128       12, 0, 32                  ; s12=B, s13=y_stride, s14=x_stride, s15=pad
    R4_S_WAIT_KMCNT      0

    ; --- Wave & row geometry ---
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0            ; wave_id = tid >> 5 (0..3)
    R4_V_READFIRSTLANE_B32 21, 55                   ; s21 = wave_id
    R4_S_LSHL_B32        22, 2, R_IMM(6)            ; tgid_x * 64
    R4_S_LSHL_B32        28, 21, R_IMM(4)           ; wave_id * 16
    R4_S_ADD_CO_U32      22, 22, 28                 ; s22 = row_base = tgid_x*64 + wave_id*16

    ; n_sblks = K >> 8; w_row_stride = n_sblks * 144
    R4_S_LSHR_B32        17, 11, R_IMM(8)           ; s17 = n_sblks
    R4_S_MOV_B32_LIT     19, 144
    R4_S_MOV_B32_LIT     20, 320                    ; 8 * 40B per Q8_1 superblock
    R4_S_MUL_I32         16, 17, 19                 ; s16 = w_row_stride

    ; Advance W_ptr += row_base * w_row_stride
    R4_S_MUL_I32         28, 22, 16
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Constants
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = sb = 0
    R4_S_MOV_B32_LIT     25, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0x30303030

    ; --- Per-lane WMMA & weight addressing ---
    R4_V_AND_B32_E32     54, R_IMM(31), 0           ; lane (0..31)
    R4_V_AND_B32_E32     55, R_IMM(15), 54          ; col (0..15)
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54           ; k_half (0 or 1) (temp)

    ; v2 = v_lds_ld_a = col * 16 + k_half * 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 55
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 54

    ; v3 = v_lds_ld_dx = 4096 + k_half * 64
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 17
    R4_V_MOV_B32_LIT     54, 4096
    R4_V_ADD_NC_U32_E32  3, R_VSRC(54), 3

    ; v4 = v_w_hdr_off = col * w_row_stride
    R4_V_MUL_LO_U32      4, R_VSRC(55), 16
    ; v5 = v_w_qs_off = v4 + 16 + k_half * 8
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  54, R_IMM(16), 54
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54

    ; --- Cooperative X q_x load addressing (all 128 threads, 2x b128/thread) ---
    ;   tok_q = tid >> 3 (0..15), sb4 = (tid >> 1) & 3 (0..3), half_q = tid & 1 (0..1)
    R4_V_LSHRREV_B32_E32 54, R_IMM(3), 0            ; tok_q
    R4_V_LSHRREV_B32_E32 55, R_IMM(1), 0
    R4_V_AND_B32_E32     55, R_IMM(3), 55           ; sb4
    R4_V_AND_B32_E32     18, R_IMM(1), 0            ; half_q (temp)

    ; v6 = v_x_q_off = tok_q * x_stride + sb4 * 40 + 8 + half_q * 16
    R4_V_MUL_LO_U32      6, R_VSRC(54), 14
    R4_V_MUL_LO_U32      19, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 18
    R4_V_ADD_NC_U32_E32  19, R_IMM(8), 19
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 19

    ; v1 = v_lds_st_q = half_q * 2048 + sb4 * 256 + tok_q * 16
    R4_V_LSHLREV_B32_E32 1, R_IMM(11), 18
    R4_V_LSHLREV_B32_E32 19, R_IMM(8), 55
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 54
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19

    ; --- Cooperative X (d_x, s_x) load addressing (all 128 threads, 1x b64/thread) ---
    ;   tok_d = tid >> 3 (0..15), sb8_d = tid & 7 (0..7)
    R4_V_LSHRREV_B32_E32 54, R_IMM(3), 0            ; tok_d
    R4_V_AND_B32_E32     55, R_IMM(7), 0            ; sb8_d
    ; v7 = v_x_d_off = tok_d * x_stride + sb8_d * 40
    R4_V_MUL_LO_U32      7, R_VSRC(54), 14
    R4_V_MUL_LO_U32      19, R_VSRC(55), R_IMM(40)
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 19
    ; v16 = v_lds_st_d = 4096 + sb8_d * 128 + tok_d * 8
    R4_V_LSHLREV_B32_E32 16, R_IMM(7), 55
    R4_V_LSHLREV_B32_E32 19, R_IMM(3), 54
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 19
    R4_V_MOV_B32_LIT     19, 4096
    R4_V_ADD_NC_U32_E32  16, R_VSRC(19), 16

    ; Zero 8 FP32 accumulators v[8:15]
%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; =========================================================================
    ; Main Superblock Loop (256 elements = 8 Q4_K sub-blocks per iteration)
    ; =========================================================================
.sb_loop:
    ; 1. Issue 3 cooperative X_q8_1 loads (all 128 threads, zero divergence!)
    R4_GLOBAL_LOAD_B128  48, 6, 8, 0                ; q_x sb8 = 0..3
    R4_GLOBAL_LOAD_B128  52, 6, 8, 160              ; q_x sb8 = 4..7
    R4_GLOBAL_LOAD_B64   56, 7, 8, 0                ; (d_x, s_x) sb8 = 0..7

    ; 2. Prefetch 16B Q4_K header + Group 0 & Group 1 qs (5 loads stay in flight!)
    R4_GLOBAL_LOAD_B128  20, 4, 6, 0                ; v[20:23] = hdr
    R4_GLOBAL_LOAD_B64   24, 5, 6, 0                ; g0 q0 (elems 0..15)
    R4_GLOBAL_LOAD_B64   26, 5, 6, 16               ; g0 q1 (elems 16..31)
    R4_GLOBAL_LOAD_B64   28, 5, 6, 32               ; g1 q0
    R4_GLOBAL_LOAD_B64   30, 5, 6, 48               ; g1 q1

    ; Wait ONLY for the 3 X loads (5 W loads remain in flight during LDS store + barrier!)
    R4_S_WAIT_LOADCNT    5
    R4_DS_STORE_B128     1, 48, 0
    R4_DS_STORE_B128     1, 52, 1024
    R4_DS_STORE_B64      16, 56, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; 3. Wait for Q4_K header (4 qs loads stay in flight!) & SWAR unpack 8 scales/mins
    R4_S_WAIT_LOADCNT    4
    R4_V_CVT_F32_F16_E32 17, R_VSRC(20)             ; v17 = d
    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 20
    R4_V_CVT_F32_F16_E32 18, R_VSRC(18)             ; dmin
    R4_V_MUL_F32_E32     18, R_FN1, 18              ; v18 = -dmin

    R4_V_AND_B32_E32     20, 25, 21                 ; v20 = sc[0..3]
    R4_V_AND_B32_E32     52, 25, 22                 ; v52 = m[0..3]
    R4_V_AND_B32_E32     53, 26, 23                 ; scales[8..11] & 0x0F
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 21
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      53, R_VSRC(53), 54         ; v53 = sc[4..7]
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), 23
    R4_V_AND_B32_E32     23, 26, 23
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 22
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      23, R_VSRC(23), 54         ; v23 = m[4..7]
    R4_V_MOV_B32_E32     21, R_VSRC(52)             ; v21 = m[0..3]
    R4_V_MOV_B32_E32     22, R_VSRC(53)             ; v22 = sc[4..7]

    ; 4. Ping-pong 4 Q4_K groups (16x v_wmma_i32_16x16x16_iu8 per superblock!)
    WMMA_Q4K_GROUP       0, 24, 2
    R4_GLOBAL_LOAD_B64   24, 5, 6, 64               ; prefetch g2 q0
    R4_GLOBAL_LOAD_B64   26, 5, 6, 80               ; prefetch g2 q1

    WMMA_Q4K_GROUP       1, 28, 2
    R4_GLOBAL_LOAD_B64   28, 5, 6, 96               ; prefetch g3 q0
    R4_GLOBAL_LOAD_B64   30, 5, 6, 112              ; prefetch g3 q1

    WMMA_Q4K_GROUP       2, 24, 2
    WMMA_Q4K_GROUP       3, 28, 0

    R4_S_BARRIER

    ; Advance W_ptr += 144, X_ptr += 320
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .sb_loop

    ; =========================================================================
    ; Epilogue: guarded store of Y[0..B-1, row_base + col]
    ; =========================================================================
    R4_V_AND_B32_E32     54, R_IMM(31), 0           ; lane
    R4_V_AND_B32_E32     55, R_IMM(15), 54          ; col (0..15)
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54           ; k_half (0 or 1)
    R4_V_LSHLREV_B32_E32 17, R_IMM(3), 17           ; v17 = tok = k_half * 8

    ; y_wave = y_base + row_base * 4
    R4_S_LSHL_B32        28, 22, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; v7 = tok * y_stride + col * 4
    R4_V_MUL_LO_U32      7, R_VSRC(17), 13
    R4_V_LSHLREV_B32_E32 55, R_IMM(2), 55
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 55

%assign _r 0
%rep 8
    R4_V_CMP_GT_U32_E32  12, 17                     ; B > tok?
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_STORE_B32  7, (8 + _r), 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
%if _r < 7
    R4_V_ADD_NC_U32_E32  17, R_IMM(1), 17           ; tok += 1
    R4_V_ADD_NC_U32_E32  7, 13, 7                   ; v7 += y_stride
%endif
%assign _r (_r + 1)
%endrep

    R4_S_ENDPGM
