; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_q4k_wmma_pf.asm
; Pure-NASM RDNA4 (gfx1201) Wave32 Hardware WMMA Q4_K x Q8_1 Prefill GEMM (V6-C2)
;
; Shape-optimized BM=64 x BN=128 prefill tile (block_x=256, 2M x 4N = 8 waves/WG):
;   - 2M x 4N wave grid: my = wave_id >> 2 (32 tok), nx = wave_id & 3 (32 rows)
;   - 2x L1$ W_q4k sharing inside every WG + 2x fewer L2/IC W fetches across B-tiles
;   - 21,504 B LDS/WG + 128 VGPRs -> 3 WGs/CU x 8 waves = 24 waves/CU (12 w/SIMD)
;   - 100% ZERO LDS bank conflicts (XOR-swizzled q_x + 160 B/sb padded dx/sx)
;   - ZERO WMMA->VALU RAW stalls (8 back-to-back m0+m1 WMMAs before VOPD)
;   - ZERO dx/sx LDS wait stalls (double-buffered ping-pong bufA=v52/56, bufB=v40/102)
;   - ZERO exposed X AND W global load latency (next-sb W prefetched behind sb8=7
;     WMMAs; next-sb X prefetched into dead VGPRs behind sb8=7 VOPDs for full tiles!)
;   - 100% bit-exact same FP32 accumulation order as k_q4k_wmma_b16!
;
; Kernarg (48B, identical ABI to k_q4k_wmma_b16):
;   +0x00: u64 y              (float[B, y_stride/4])
;   +0x08: u64 W_q4k          (M rows of (K/256)*144 bytes)
;   +0x10: u64 x_q8           (Q8_1[B, x_stride/40])
;   +0x18: u32 M              (multiple of 128)
;   +0x1C: u32 K              (multiple of 256)
;   +0x20: u32 B              (1..512+, dispatched for B > 16)
;   +0x24: u32 y_stride_bytes (e.g. M * 4)
;   +0x28: u32 x_stride_bytes (e.g. (K / 32) * 40)
;   +0x2C: u32 log2_ksplit    (0 = no split-K)
;   +0x30: u32 part_stride    (bytes between split-K partial outputs; read iff log2_ksplit > 0)
; Launch: block_x = 256, grid_x = (M / 128) * ceil(B / 64) * 256 * 2^log2_ksplit,
;         lds_bytes = 21504
;
; Split-K (log2_ksplit = L > 0): tgid = tile * 2^L + part; part p sums superblocks
; [p * nsb >> L, (p + 1) * nsb >> L) and stores its partial Y at y + p * part_stride (zeros
; for an empty range, which needs nsb < 2^L).
; The consumer adds the 2^L partials in part order (fixed per shape, so batch-invariant).
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_WMMA_I32_16X16X16_I8 4
    dd (0xCC444000 | ((%1) & 0xFF))
    dd (0x78000000 | (((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro R4_DS_STORE_B64 3
    dd (0xD9340000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B64 3
    dd (0xD9D80000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_DS_STORE_B128 3
    dd (0xDB7C0000 | ((%3) & 0xFFFF))
    dd ((((%2) & 0xFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_DS_LOAD_B128 3
    dd (0xDBFC0000 | ((%3) & 0xFFFF))
    dd ((((%1) & 0xFF) << 24) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; ----------------------------------------------------------------------------
; Zero-Bank-Conflict VOPD dual-issue FP32 epilogue pairing n0 & n1!
; Supports ping-pong dx/sx buffers: (d0_r, d1_r) = (52, 56) or (40, 102)!
; Exact same FP32 order as k_q4k_wmma_b16: acc = (acc + dsc*(dx*dot)) + (-dm)*sx!
; ----------------------------------------------------------------------------
%macro VOPD_SCALE_ACC4_PP 7                 ; c0_r, c1_r, a0_r, a1_r, wait_ds, d0_r, d1_r
    R4_V_CVT_F32_I32_E32 ((%1) + 0), R_VSRC((%1) + 0)
    R4_V_CVT_F32_I32_E32 ((%1) + 1), R_VSRC((%1) + 1)
    R4_V_CVT_F32_I32_E32 ((%1) + 2), R_VSRC((%1) + 2)
    R4_V_CVT_F32_I32_E32 ((%1) + 3), R_VSRC((%1) + 3)
    R4_V_CVT_F32_I32_E32 ((%2) + 0), R_VSRC((%2) + 0)
    R4_V_CVT_F32_I32_E32 ((%2) + 1), R_VSRC((%2) + 1)
    R4_V_CVT_F32_I32_E32 ((%2) + 2), R_VSRC((%2) + 2)
    R4_V_CVT_F32_I32_E32 ((%2) + 3), R_VSRC((%2) + 3)

    R4_S_WAIT_DSCNT      %5

    R4_V_DUAL_MUL_F32    ((%1) + 0), R_VSRC((%6) + 0), ((%1) + 0), ((%1) + 1), R_VSRC((%6) + 2), ((%1) + 1)
    R4_V_DUAL_MUL_F32    ((%1) + 2), R_VSRC((%7) + 0), ((%1) + 2), ((%1) + 3), R_VSRC((%7) + 2), ((%1) + 3)
    R4_V_DUAL_MUL_F32    ((%2) + 0), R_VSRC((%6) + 0), ((%2) + 0), ((%2) + 1), R_VSRC((%6) + 2), ((%2) + 1)
    R4_V_DUAL_MUL_F32    ((%2) + 2), R_VSRC((%7) + 0), ((%2) + 2), ((%2) + 3), R_VSRC((%7) + 2), ((%2) + 3)

    R4_V_DUAL_FMAC_F32   ((%3) + 0), R_VSRC(98), ((%1) + 0), ((%4) + 1), R_VSRC(99), ((%2) + 1)
    R4_V_DUAL_FMAC_F32   ((%4) + 0), R_VSRC(99), ((%2) + 0), ((%3) + 1), R_VSRC(98), ((%1) + 1)
    R4_V_DUAL_FMAC_F32   ((%3) + 2), R_VSRC(98), ((%1) + 2), ((%4) + 3), R_VSRC(99), ((%2) + 3)
    R4_V_DUAL_FMAC_F32   ((%4) + 2), R_VSRC(99), ((%2) + 2), ((%3) + 3), R_VSRC(98), ((%1) + 3)

    R4_V_DUAL_FMAC_F32   ((%3) + 0), R_VSRC(100), ((%6) + 1), ((%4) + 1), R_VSRC(101), ((%6) + 3)
    R4_V_DUAL_FMAC_F32   ((%4) + 0), R_VSRC(101), ((%6) + 1), ((%3) + 1), R_VSRC(100), ((%6) + 3)
    R4_V_DUAL_FMAC_F32   ((%3) + 2), R_VSRC(100), ((%7) + 1), ((%4) + 3), R_VSRC(101), ((%7) + 3)
    R4_V_DUAL_FMAC_F32   ((%4) + 2), R_VSRC(101), ((%7) + 1), ((%3) + 3), R_VSRC(100), ((%7) + 3)
%endmacro

; ----------------------------------------------------------------------------
; One Q4_K sub-block (sb8 = 0..7) across 2M x 2N = 32x32!
;   Ping-pong dx/sx (bufA=v52/56, bufB=v40/102) -> ZERO dx/sx LDS wait stalls!
;   On sb8 == 7:
;     - Next-sb W0/W1 headers + group-0 qs prefetched behind sb8=7 WMMAs!
;     - Next-sb X (4 b128 + 2 b64) prefetched into dead VGPRs (v44,48,32,36,124,126)
;       behind sb8=7 VOPDs when wg_n_tok == 64!
; ----------------------------------------------------------------------------
%macro WMMA_Q4K_SUB_PF 1                    ; sb8 (0..7)
    %if (%1) < 4
        %assign _sc0_v 20
        %assign _m0_v  21
        %assign _sc1_v 86
        %assign _m1_v  87
    %else
        %assign _sc0_v 22
        %assign _m0_v  23
        %assign _sc1_v 88
        %assign _m1_v  89
    %endif
    %assign _boff (((%1) & 3) * 8)
    %assign _qoff ((%1) * 256)
    %assign _doff ((%1) * 160)
    %if ((%1) & 1) == 0
        %assign _va_lo 2
        %assign _va_hi 3
    %else
        %assign _va_lo 122
        %assign _va_hi 123
    %endif

    ; Issue BOTH A0 (m0) and A1 (m1) LDS loads overlapped with scale unpack!
    R4_DS_LOAD_B64       40, _va_lo, _qoff
    R4_DS_LOAD_B64       42, _va_hi, _qoff
    R4_DS_LOAD_B64       102, _va_lo, (5376 + _qoff)
    R4_DS_LOAD_B64       104, _va_hi, (5376 + _qoff)

    R4_V_BFE_U32         98,  R_VSRC(_sc0_v), R_IMM(_boff), R_IMM(8)
    R4_V_BFE_U32         99,  R_VSRC(_sc1_v), R_IMM(_boff), R_IMM(8)
    R4_V_BFE_U32         100, R_VSRC(_m0_v),  R_IMM(_boff), R_IMM(8)
    R4_V_BFE_U32         101, R_VSRC(_m1_v),  R_IMM(_boff), R_IMM(8)
    R4_V_CVT_F32_U32_E32 98,  R_VSRC(98)
    R4_V_CVT_F32_U32_E32 99,  R_VSRC(99)
    R4_V_CVT_F32_U32_E32 100, R_VSRC(100)
    R4_V_CVT_F32_U32_E32 101, R_VSRC(101)
    R4_V_DUAL_MUL_F32    98,  R_VSRC(17), 98,  99,  R_VSRC(84), 99
    R4_V_DUAL_MUL_F32    100, R_VSRC(18), 100, 101, R_VSRC(85), 101

%if (%1) == 7
    ; Prefetch NEXT superblock's W0/W1 headers + group-0 qs behind sb8=7 WMMAs!
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    %%no_next_w
    R4_GLOBAL_LOAD_B128  20, 4, 6,  144
    R4_GLOBAL_LOAD_B128  86, 4, 30, 144
    R4_GLOBAL_LOAD_B64   24, 5, 6,  144
    R4_GLOBAL_LOAD_B64   26, 5, 6,  160
    R4_GLOBAL_LOAD_B64   28, 5, 30, 144
    R4_GLOBAL_LOAD_B64   30, 5, 30, 160
%%no_next_w:
%endif

    ; Wait for A0 (A1's 2 loads may stay in flight -> wait_dscnt 2!)
    R4_S_WAIT_DSCNT      2

    ; Issue m0 WMMAs (lo/hi) + prefetch m0 dx/sx[0..3] into bufA (v52, v56)!
    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(40), R_VSRC(44), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 90, R_VSRC(40), R_VSRC(48), R_IMM(0)
    R4_DS_LOAD_B128      52, 19, (_doff + 0)
    R4_V_WMMA_I32_16X16X16_I8 32, R_VSRC(42), R_VSRC(46), R_VSRC(32)
    R4_DS_LOAD_B128      56, 19, (_doff + 16)
    R4_V_WMMA_I32_16X16X16_I8 90, R_VSRC(42), R_VSRC(50), R_VSRC(90)

    ; Fast skip m1 when wave_n_tok <= 16 (tail WGs only)
    R4_S_CMP_LT_U32      R_IMM(16), 15
    R4_S_CBRANCH_SCC0    %%sub_m0_only

    ; Wait for A1 (2 bufA dx/sx loads stay in flight -> wait_dscnt 2!)
    R4_S_WAIT_DSCNT      2

    ; Issue ALL 4 m1 WMMAs while m0 WMMAs drain -> ZERO WMMA->VALU RAW stalls!
    R4_V_WMMA_I32_16X16X16_I8 106, R_VSRC(102), R_VSRC(44), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 114, R_VSRC(102), R_VSRC(48), R_IMM(0)
    R4_V_WMMA_I32_16X16X16_I8 106, R_VSRC(104), R_VSRC(46), R_VSRC(106)
    R4_V_WMMA_I32_16X16X16_I8 114, R_VSRC(104), R_VSRC(50), R_VSRC(114)

    ; Ping-pong dx/sx: A0/A1 (v40..43, v102..105) are 100% dead -> use as bufB!
    R4_DS_LOAD_B128      40,  19, (_doff + 32)
    R4_DS_LOAD_B128      102, 19, (_doff + 48)
%if (%1) == 7
    ; Prefetch 4 of 6 next-sb X loads into dead v44, v48, v124, v126 (full tile only)!
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    %%no_next_x1
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    %%no_next_x1
    R4_GLOBAL_LOAD_B128  44,  6, 8, (320 + 0)
    R4_GLOBAL_LOAD_B128  48,  6, 8, (320 + 80)
    R4_GLOBAL_LOAD_B64   124, 7, 8, (320 + 0)
    R4_GLOBAL_LOAD_B64   126, 7, 8, (320 + 160)
%%no_next_x1:
%endif
    VOPD_SCALE_ACC4_PP   32, 90, 8, 60, 2, 52, 56

    ; Issue m1 dx/sx[0..3] into bufA (v52, v56), run m0 r4..7 from bufB (v40, v102)!
    R4_DS_LOAD_B128      52, 19, (5376 + _doff + 0)
    R4_DS_LOAD_B128      56, 19, (5376 + _doff + 16)
%if (%1) == 7
    ; v[32..35] are dead now -> prefetch X b128 #2!
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    %%no_next_x2
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    %%no_next_x2
    R4_GLOBAL_LOAD_B128  32, 6, 8, (320 + 160)
%%no_next_x2:
%endif
    VOPD_SCALE_ACC4_PP   36, 94, 12, 64, 2, 40, 102

    ; Issue m1 dx/sx[4..7] into bufB (v40, v102), run m1 r0..3 from bufA (v52, v56)!
    R4_DS_LOAD_B128      40,  19, (5376 + _doff + 32)
    R4_DS_LOAD_B128      102, 19, (5376 + _doff + 48)
%if (%1) == 7
    ; v[36..39] are dead now -> prefetch X b128 #3!
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    %%no_next_x3
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    %%no_next_x3
    R4_GLOBAL_LOAD_B128  36, 6, 8, (320 + 240)
%%no_next_x3:
%endif
    VOPD_SCALE_ACC4_PP   106, 114, 68, 76, 2, 52, 56

    ; Run m1 r4..7 from bufB (v40, v102) — already ready!
    VOPD_SCALE_ACC4_PP   110, 118, 72, 80, 0, 40, 102
    R4_S_BRANCH          %%sub_done

%%sub_m0_only:
    VOPD_SCALE_ACC4_PP   32, 90, 8, 60, 0, 52, 56
    R4_DS_LOAD_B128      52, 19, (_doff + 32)
    R4_DS_LOAD_B128      56, 19, (_doff + 48)
    VOPD_SCALE_ACC4_PP   36, 94, 12, 64, 0, 52, 56
%%sub_done:
%endmacro

%macro WMMA_Q4K_GROUP_PF 2                  ; g (0..3), next_qs_off (-1 if none)
    R4_S_WAIT_LOADCNT    0
    R4_V_AND_B32_E32     44, 26, 24
    R4_V_AND_B32_E32     45, 26, 25
    R4_V_AND_B32_E32     46, 26, 26
    R4_V_AND_B32_E32     47, 26, 27
    R4_V_AND_B32_E32     48, 26, 28
    R4_V_AND_B32_E32     49, 26, 29
    R4_V_AND_B32_E32     50, 26, 30
    R4_V_AND_B32_E32     51, 26, 31
    WMMA_Q4K_SUB_PF      ((%1) * 2 + 0)

    R4_V_LSHRREV_B32_E32 44, R_IMM(4), 24
    R4_V_LSHRREV_B32_E32 45, R_IMM(4), 25
    R4_V_LSHRREV_B32_E32 46, R_IMM(4), 26
    R4_V_LSHRREV_B32_E32 47, R_IMM(4), 27
    R4_V_LSHRREV_B32_E32 48, R_IMM(4), 28
    R4_V_LSHRREV_B32_E32 49, R_IMM(4), 29
    R4_V_LSHRREV_B32_E32 50, R_IMM(4), 30
    R4_V_LSHRREV_B32_E32 51, R_IMM(4), 31
%if (%2) >= 0
    R4_GLOBAL_LOAD_B64   24, 5, 6,  (%2 + 0)
    R4_GLOBAL_LOAD_B64   26, 5, 6,  (%2 + 16)
    R4_GLOBAL_LOAD_B64   28, 5, 30, (%2 + 0)
    R4_GLOBAL_LOAD_B64   30, 5, 30, (%2 + 16)
%endif
    R4_V_AND_B32_E32     44, 26, 44
    R4_V_AND_B32_E32     45, 26, 45
    R4_V_AND_B32_E32     46, 26, 46
    R4_V_AND_B32_E32     47, 26, 47
    R4_V_AND_B32_E32     48, 26, 48
    R4_V_AND_B32_E32     49, 26, 49
    R4_V_AND_B32_E32     50, 26, 50
    R4_V_AND_B32_E32     51, 26, 51
    WMMA_Q4K_SUB_PF      ((%1) * 2 + 1)
%endmacro

%macro STORE_Y_SLAB_2N 3                    ; m_sub (0 or 1), acc_n0, acc_n1
%if (%1) > 0
    R4_S_CMP_LT_U32      R_IMM(16), 15
    R4_S_CBRANCH_SCC0    .epilogue_done
%endif
%assign _r 0
%rep 8
    R4_V_CMP_GT_U32_E32  15, 17
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_STORE_B32  7, ((%2) + _r), 4,  0
    R4_GLOBAL_STORE_B32  7, ((%3) + _r), 32, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_ADD_NC_U32_E32  17, R_IMM(1), 17
    R4_V_ADD_NC_U32_E32  7, 13, 7
%assign _r (_r + 1)
%endrep
%if (%1) == 0
    R4_V_ADD_NC_U32_E32  17, R_IMM(8), 17
    R4_V_ADD_NC_U32_E32  7, 29, 7
%endif
%endmacro

; 21,504 B LDS (3 WGs/CU x 8 waves = 24 waves/CU), 128 VGPRs (12 w/SIMD = 24 waves/CU)!
RDNA4_KERNEL_DESC 256, 56, 21504, 128, 0, 0x80
times (256 - 64) db 0

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; --- Split-K: s34 = L, s35 = part = tgid & (2^L - 1), tgid >>= L, y += part * part_stride ---
    R4_S_MOV_B32         34, 15
    R4_S_MOV_B32         35, R_IMM(0)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_ksplit
    R4_S_LOAD_B32        36, 0, 48
    R4_S_MOV_B32         35, R_IMM(1)
    R4_S_LSHL_B32        35, 35, 34
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_AND_B32         35, 2, 35
    R4_S_LSHR_B32        2, 2, 34
    R4_S_WAIT_KMCNT      0
    R4_S_MUL_I32         36, 35, 36
    R4_S_ADD_CO_U32      4, 4, 36
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
.no_ksplit:

    ; --- Decompose 1D tgid_x -> (wg_m = s2, wg_b = s24) ---
    R4_S_ADD_CO_U32      28, 12, R_IMM(63)
    R4_S_LSHR_B32        28, 28, R_IMM(6)

    R4_S_CMP_EQ_U32      28, R_IMM(8)
    R4_S_CBRANCH_SCC1    .div_8
    R4_S_CMP_EQ_U32      28, R_IMM(4)
    R4_S_CBRANCH_SCC1    .div_4
    R4_S_CMP_EQ_U32      28, R_IMM(2)
    R4_S_CBRANCH_SCC1    .div_2
    R4_S_CMP_EQ_U32      28, R_IMM(1)
    R4_S_CBRANCH_SCC1    .div_1
    R4_S_CMP_EQ_U32      28, R_IMM(6)
    R4_S_CBRANCH_SCC1    .div_6
    R4_S_CMP_EQ_U32      28, R_IMM(3)
    R4_S_CBRANCH_SCC1    .div_3

    R4_S_MOV_B32         24, 2
    R4_S_MOV_B32         2, R_IMM(0)
.div_gen_lp:
    R4_S_CMP_GE_U32      24, 28
    R4_S_CBRANCH_SCC0    .div_done
    R4_S_SUB_CO_U32      24, 24, 28
    R4_S_ADD_CO_U32      2, 2, R_IMM(1)
    R4_S_BRANCH          .div_gen_lp

.div_8:
    R4_S_AND_B32         24, 2, R_IMM(7)
    R4_S_LSHR_B32        2, 2, R_IMM(3)
    R4_S_BRANCH          .div_done
.div_4:
    R4_S_AND_B32         24, 2, R_IMM(3)
    R4_S_LSHR_B32        2, 2, R_IMM(2)
    R4_S_BRANCH          .div_done
.div_2:
    R4_S_AND_B32         24, 2, R_IMM(1)
    R4_S_LSHR_B32        2, 2, R_IMM(1)
    R4_S_BRANCH          .div_done
.div_1:
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_BRANCH          .div_done
.div_6:
    R4_S_LSHR_B32        29, 2, R_IMM(1)
    R4_S_MOV_B32_LIT     24, 21846
    R4_S_MUL_I32         29, 29, 24
    R4_S_LSHR_B32        29, 29, R_IMM(16)
    R4_S_MUL_I32         24, 29, R_IMM(6)
    R4_S_SUB_CO_U32      24, 2, 24
    R4_S_MOV_B32         2, 29
    R4_S_BRANCH          .div_done
.div_3:
    R4_S_MOV_B32_LIT     29, 21846
    R4_S_MUL_I32         29, 2, 29
    R4_S_LSHR_B32        29, 29, R_IMM(16)
    R4_S_MUL_I32         24, 29, R_IMM(3)
    R4_S_SUB_CO_U32      24, 2, 24
    R4_S_MOV_B32         2, 29

.div_done:
    ; wg_tok_base = wg_b * 64 -> s24; wg_n_tok = min(64, B - wg_tok_base) -> s29
    R4_S_LSHL_B32        24, 24, R_IMM(6)
    R4_S_SUB_CO_U32      29, 12, 24
    R4_S_CMP_LT_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC1    .wg_ntok_ok
    R4_S_MOV_B32         29, R_IMM(64)
.wg_ntok_ok:

    ; --- 2M x 4N wave geometry ---
    R4_V_LSHRREV_B32_E32 55, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 21, 55
    R4_S_LSHR_B32        23, 21, R_IMM(2)           ; s23 = my (0 or 1)
    R4_S_AND_B32         21, 21, R_IMM(3)           ; s21 = nx (0..3)

    ; wave_n_tok (s15) = clamp(wg_n_tok - my*32, 0, 32)
    R4_S_LSHL_B32        28, 23, R_IMM(5)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .wave_has_tok
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_BRANCH          .wave_ntok_ok
.wave_has_tok:
    R4_S_SUB_CO_U32      15, 29, 28
    R4_S_CMP_LT_U32      15, R_IMM(32)
    R4_S_CBRANCH_SCC1    .wave_ntok_ok
    R4_S_MOV_B32         15, R_IMM(32)
.wave_ntok_ok:

    ; row_base = wg_m * 128 + nx * 32 -> s22 (guard row_base < M for M=202048 LM head!)
    R4_S_LSHL_B32        22, 2, R_IMM(7)
    R4_S_LSHL_B32        28, 21, R_IMM(5)
    R4_S_ADD_CO_U32      22, 22, 28
    R4_S_CMP_LT_U32      22, 10
    R4_S_CBRANCH_SCC1    .row_in_m
    R4_S_MOV_B32         15, R_IMM(0)
.row_in_m:

    ; n_sblks = K >> 8; w_row_stride = n_sblks * 144
    R4_S_LSHR_B32        17, 11, R_IMM(8)
    R4_S_MOV_B32_LIT     19, 144
    R4_S_MOV_B32_LIT     20, 320
    R4_S_MUL_I32         16, 17, 19

    ; W0 (s[6:7]), W1 (s[30:31])
    R4_S_MUL_I32         28, 22, 16
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        28, 16, R_IMM(4)
    R4_S_ADD_CO_U32      30, 6, 28
    R4_S_ADD_CO_CI_U32   31, 7, R_IMM(0)

    ; X_ptr (s[8:9]) += wg_tok_base * x_stride
    R4_S_MUL_I32         28, 24, 14
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Y0_ptr (s[4:5]), Y1_ptr (s[32:33])
    R4_S_LSHL_B32        28, 23, R_IMM(5)
    R4_S_ADD_CO_U32      28, 24, 28
    R4_S_MUL_I32         28, 28, 13
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        28, 22, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      32, 4, R_IMM(64)
    R4_S_ADD_CO_CI_U32   33, 5, R_IMM(0)

    ; Superblock range [s18, s17) of this split-K part (whole K when L = 0); W0/W1/X += lo * stride
    R4_S_MUL_I32         18, 35, 17
    R4_S_LSHR_B32        18, 18, 34
    R4_S_ADD_CO_U32      28, 35, R_IMM(1)
    R4_S_MUL_I32         28, 28, 17
    R4_S_LSHR_B32        17, 28, 34
    R4_S_MUL_I32         28, 18, 19
    R4_S_ADD_CO_U32      6, 6, 28
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 28
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_MUL_I32         28, 18, 20
    R4_S_ADD_CO_U32      8, 8, 28
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MOV_B32_LIT     25, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0x30303030

    ; --- Per-lane WMMA & weight addressing (0-bank-conflict XOR-swizzled A!) ---
    R4_S_MOV_B32_LIT     28, 10752
    R4_S_MUL_I32         28, 23, 28

    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54
    R4_V_LSHLREV_B32_E32 54, R_IMM(3), 17

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 55
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 54
    R4_V_ADD_NC_U32_E32  2, 28, 2

    R4_V_XOR_B32_E32     3, R_IMM(2), 55
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 54
    R4_V_MOV_B32_LIT     32, 2048
    R4_V_ADD_NC_U32_E32  3, R_VSRC(32), 3
    R4_V_ADD_NC_U32_E32  3, 28, 3

    R4_V_XOR_B32_E32     122, R_IMM(4), 55
    R4_V_LSHLREV_B32_E32 122, R_IMM(4), 122
    R4_V_ADD_NC_U32_E32  122, R_VSRC(122), 54
    R4_V_ADD_NC_U32_E32  122, 28, 122

    R4_V_XOR_B32_E32     123, R_IMM(6), 55
    R4_V_LSHLREV_B32_E32 123, R_IMM(4), 123
    R4_V_ADD_NC_U32_E32  123, R_VSRC(123), 54
    R4_V_ADD_NC_U32_E32  123, R_VSRC(32), 123
    R4_V_ADD_NC_U32_E32  123, 28, 123

    R4_V_LSHLREV_B32_E32 19, R_IMM(6), 17
    R4_V_MOV_B32_LIT     32, 4096
    R4_V_ADD_NC_U32_E32  19, R_VSRC(32), 19
    R4_V_ADD_NC_U32_E32  19, 28, 19

    R4_V_MUL_LO_U32      4, R_VSRC(55), 16
    R4_V_ADD_NC_U32_E32  54, R_IMM(16), 54
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 54

    ; --- Cooperative BM=64 X load addressing ---
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 0
    R4_V_AND_B32_E32     18, R_IMM(3), 0
    R4_V_LSHRREV_B32_E32 55, R_IMM(4), 54
    R4_V_AND_B32_E32     17, R_IMM(15), 54
    R4_S_MOV_B32_LIT     28, 5376
    R4_V_MUL_LO_U32      55, R_VSRC(55), 28

    R4_V_AND_B32_E32     52, R_IMM(1), 18
    R4_V_LSHRREV_B32_E32 53, R_IMM(1), 18

    R4_V_MUL_LO_U32      6, R_VSRC(54), 14
    R4_V_MUL_LO_U32      32, R_VSRC(53), R_IMM(40)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 32
    R4_V_LSHLREV_B32_E32 32, R_IMM(4), 52
    R4_V_ADD_NC_U32_E32  32, R_IMM(8), 32
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 32

    R4_V_LSHLREV_B32_E32 32, R_IMM(1), 18
    R4_V_XOR_B32_E32     32, R_VSRC(17), 32
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 32
    R4_V_LSHLREV_B32_E32 32, R_IMM(8), 53
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 32
    R4_V_LSHLREV_B32_E32 32, R_IMM(11), 52
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 32
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 55

    R4_V_MUL_LO_U32      7, R_VSRC(54), 14
    R4_V_MUL_LO_U32      32, R_VSRC(18), R_IMM(40)
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 32

    R4_S_MOV_B32_LIT     28, 160
    R4_V_MUL_LO_U32      16, R_VSRC(18), 28
    R4_V_LSHLREV_B32_E32 32, R_IMM(3), 17
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 32
    R4_V_MOV_B32_LIT     32, 4096
    R4_V_ADD_NC_U32_E32  16, R_VSRC(32), 16
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 55

    ; Zero all 32 FP32 accumulators: v[8:15] + v[60:83]
%assign _r 8
%rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep
%assign _r 60
%rep 24
    R4_V_MOV_B32_E32     _r, R_IMM(0)
%assign _r (_r + 1)
%endrep

    ; Empty split-K part (lo >= hi: fewer superblocks than parts): no loads and no pass through
    ; the do-while superblock loop; the epilogue stores the zeroed accumulators. lo and hi are
    ; the same for every wave of the WG, so the WG barriers stay matched.
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC0    .sb_done

    ; Prologue: prefetch superblock 0's W0/W1 headers + group-0 qs (only if wave active!)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .prol_x
    R4_GLOBAL_LOAD_B128  20, 4, 6,  0
    R4_GLOBAL_LOAD_B128  86, 4, 30, 0
    R4_GLOBAL_LOAD_B64   24, 5, 6,  0
    R4_GLOBAL_LOAD_B64   26, 5, 6,  16
    R4_GLOBAL_LOAD_B64   28, 5, 30, 0
    R4_GLOBAL_LOAD_B64   30, 5, 30, 16
.prol_x:

    ; Full tile (wg_n_tok == 64): also prefetch superblock 0's X into v44,48,32,36,124,126!
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    .sb_loop
    R4_GLOBAL_LOAD_B128  44,  6, 8, 0
    R4_GLOBAL_LOAD_B128  48,  6, 8, 80
    R4_GLOBAL_LOAD_B128  32,  6, 8, 160
    R4_GLOBAL_LOAD_B128  36,  6, 8, 240
    R4_GLOBAL_LOAD_B64   124, 7, 8, 0
    R4_GLOBAL_LOAD_B64   126, 7, 8, 160

    ; =========================================================================
    ; Main Superblock Loop (256 K-elements = 8 Q4_K sub-blocks per iteration)
    ; =========================================================================
.sb_loop:
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    .load_x_partial

    ; Fast path (wg_n_tok == 64): BOTH X AND W are ALREADY prefetched in registers!
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     1, 44,  0
    R4_DS_STORE_B128     1, 48,  512
    R4_DS_STORE_B128     1, 32,  1024
    R4_DS_STORE_B128     1, 36,  1536
    R4_DS_STORE_B64      16, 124, 0
    R4_DS_STORE_B64      16, 126, 640
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
    R4_S_BRANCH          .x_loaded

.load_x_partial:
%assign _z 32
%rep 20
    R4_V_MOV_B32_E32     _z, R_IMM(0)
%assign _z (_z + 1)
%endrep
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 0
    R4_V_CMP_GT_U32_E32  29, 54
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_LOAD_B128  32, 6, 8, 0
    R4_GLOBAL_LOAD_B128  36, 6, 8, 80
    R4_GLOBAL_LOAD_B128  40, 6, 8, 160
    R4_GLOBAL_LOAD_B128  44, 6, 8, 240
    R4_GLOBAL_LOAD_B64   48, 7, 8, 0
    R4_GLOBAL_LOAD_B64   50, 7, 8, 160
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_WAIT_LOADCNT    0
    R4_DS_STORE_B128     1, 32, 0
    R4_DS_STORE_B128     1, 36, 512
    R4_DS_STORE_B128     1, 40, 1024
    R4_DS_STORE_B128     1, 44, 1536
    R4_DS_STORE_B64      16, 48, 0
    R4_DS_STORE_B64      16, 50, 640
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

.x_loaded:
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sb_skip_wave

    ; n0 header -> v17=d0, v18=-dmin0, v[20:23]=sc03/m03/sc47/m47
    R4_V_CVT_F32_F16_E32 17, R_VSRC(20)
    R4_V_LSHRREV_B32_E32 18, R_IMM(16), 20
    R4_V_CVT_F32_F16_E32 18, R_VSRC(18)
    R4_V_MUL_F32_E32     18, R_FN1, 18

    R4_V_AND_B32_E32     20, 25, 21
    R4_V_AND_B32_E32     52, 25, 22
    R4_V_AND_B32_E32     53, 26, 23
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 21
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      53, R_VSRC(53), 54
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), 23
    R4_V_AND_B32_E32     23, 26, 23
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 22
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      23, R_VSRC(23), 54
    R4_V_MOV_B32_E32     21, R_VSRC(52)
    R4_V_MOV_B32_E32     22, R_VSRC(53)

    ; n1 header -> v84=d1, v85=-dmin1, v[86:89]=sc03/m03/sc47/m47
    R4_V_CVT_F32_F16_E32 84, R_VSRC(86)
    R4_V_LSHRREV_B32_E32 85, R_IMM(16), 86
    R4_V_CVT_F32_F16_E32 85, R_VSRC(85)
    R4_V_MUL_F32_E32     85, R_FN1, 85

    R4_V_AND_B32_E32     86, 25, 87
    R4_V_AND_B32_E32     52, 25, 88
    R4_V_AND_B32_E32     53, 26, 89
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 87
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      53, R_VSRC(53), 54
    R4_V_LSHRREV_B32_E32 89, R_IMM(4), 89
    R4_V_AND_B32_E32     89, 26, 89
    R4_V_LSHRREV_B32_E32 54, R_IMM(2), 88
    R4_V_AND_B32_E32     54, 27, 54
    R4_V_OR_B32_E32      89, R_VSRC(89), 54
    R4_V_MOV_B32_E32     87, R_VSRC(52)
    R4_V_MOV_B32_E32     88, R_VSRC(53)

    WMMA_Q4K_GROUP_PF    0, 32
    WMMA_Q4K_GROUP_PF    1, 64
    WMMA_Q4K_GROUP_PF    2, 96
    WMMA_Q4K_GROUP_PF    3, -1

.sb_skip_wave:
    ; If wg_n_tok == 64 and this wave skipped compute (row_base >= M on M=202048),
    ; it still participates in next-sb X prefetch so top of .sb_loop stays uniform!
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sb_bar_adv
    R4_S_CMP_EQ_U32      29, R_IMM(64)
    R4_S_CBRANCH_SCC0    .sb_bar_adv
    R4_S_ADD_CO_U32      28, 18, R_IMM(1)
    R4_S_CMP_LT_U32      28, 17
    R4_S_CBRANCH_SCC0    .sb_bar_adv
    R4_GLOBAL_LOAD_B128  44,  6, 8, (320 + 0)
    R4_GLOBAL_LOAD_B128  48,  6, 8, (320 + 80)
    R4_GLOBAL_LOAD_B128  32,  6, 8, (320 + 160)
    R4_GLOBAL_LOAD_B128  36,  6, 8, (320 + 240)
    R4_GLOBAL_LOAD_B64   124, 7, 8, (320 + 0)
    R4_GLOBAL_LOAD_B64   126, 7, 8, (320 + 160)
.sb_bar_adv:
    R4_S_BARRIER

    R4_S_ADD_CO_U32      6,  6,  19
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 19
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  20
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 17
    R4_S_CBRANCH_SCC1    .sb_loop

    ; =========================================================================
    ; Epilogue: guarded store of Y[wave_tok_base + 0..wave_n_tok-1, row_base + 0..31]
    ; =========================================================================
.sb_done:
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .epilogue_done

    R4_V_AND_B32_E32     54, R_IMM(31), 0
    R4_V_AND_B32_E32     55, R_IMM(15), 54
    R4_V_LSHRREV_B32_E32 17, R_IMM(4), 54
    R4_V_LSHLREV_B32_E32 17, R_IMM(3), 17

    R4_S_LSHL_B32        29, 13, R_IMM(3)

    R4_V_MUL_LO_U32      7, R_VSRC(17), 13
    R4_V_LSHLREV_B32_E32 55, R_IMM(2), 55
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 55

    STORE_Y_SLAB_2N      0, 8,  60
    STORE_Y_SLAB_2N      1, 68, 76

.epilogue_done:
    R4_S_ENDPGM
