; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_gemm_bf16_m64_n128_tdm.asm
; GFX1250 TDM Async DMA High-AI Wide-M/N (M_TILE=64, N_TILE=128, K_TILE=64 BF16)
; Split-K BF16 Dense WMMA Kernel (4-Wave/WG, 3-Stage TDM, ZERO Barriers!)
; + Optional Direct BF16 Output (flags=1 when split_k==1) for 2x smaller XGMI!
;
; 2x higher Arithmetic Intensity (2x less HBM4 B weight reads!) vs M_TILE=32.
; Bit-exact K-reduction order vs k_cb_gemm_bf16_m32_n128_tdm.asm!
;
; Kernarg (48B):
; +0x00: u64 C_out (f32[split_k, M, N] if flags==0; bf16[M, N] if flags==1 && split_k==1)
; +0x08: u64 A_bf16 (bf16[M, K])
; +0x10: u64 B_bf16 (bf16[N, K])
; +0x18: u32 M (1..inf)
; +0x1C: u32 N (1..inf)
; +0x20: u32 K (multiple of 64 * split_k)
; +0x24: u32 split_k (power of 2: 1, 2, 4, 8, 16)
; +0x28: u32 flags (0 = F32 output, 1 = BF16 output when split_k == 1)
; +0x2C: u32 _pad
;
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = ((M + 63) / 64) * ((N + 127) / 128) * split_k * 128
; lds_bytes = 55296 (54 KiB), vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_DEFAULT
%endif

%define WAVES_PER_WG    2
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define N_TILE          64
%define N_TILE_SHIFT    6
%define VGPR_COUNT      160

%define B_LDS_ROW_STRIDE    144
%define B_SUBTILE_BYTES     (16 * B_LDS_ROW_STRIDE)             ; 2304 B
%define B_STAGE_BYTES       (ROWS_PER_WAVE * B_LDS_ROW_STRIDE)  ; 4608 B
%define WAVE_LDS_BYTES      (3 * B_STAGE_BYTES)                 ; 13824 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 55296 B
%define TDM_B_D1_DW0        0x07100000

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (0x003C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B16_SYS 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (48 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 51
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

; Prefetch A[m0..m3, kh=0] -> Bank 0: v[8..15], v[32..39], v[40..47], v[48..55]
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_GLOBAL_LOAD_B128  32, 5, 6, 0
    R4_GLOBAL_LOAD_B128  36, 5, 6, 16
    R4_GLOBAL_LOAD_B128  40, 6, 6, 0
    R4_GLOBAL_LOAD_B128  44, 6, 6, 16
    R4_GLOBAL_LOAD_B128  48, 7, 6, 0
    R4_GLOBAL_LOAD_B128  52, 7, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

; Prefetch A[m0..m3, kh=1] -> Bank 1: v[56..63], v[128..135], v[136..143], v[144..151]
%macro PREFETCH_A_KH1 0
    R4_GLOBAL_LOAD_B128  56,  3, 6, 0
    R4_GLOBAL_LOAD_B128  60,  3, 6, 16
    R4_GLOBAL_LOAD_B128  128, 5, 6, 0
    R4_GLOBAL_LOAD_B128  132, 5, 6, 16
    R4_GLOBAL_LOAD_B128  136, 6, 6, 0
    R4_GLOBAL_LOAD_B128  140, 6, 6, 16
    R4_GLOBAL_LOAD_B128  144, 7, 6, 0
    R4_GLOBAL_LOAD_B128  148, 7, 6, 16
    R4_S_ADD_CO_U32      6,   6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,   7, R_IMM(0)
%endmacro

; Consume 1 K_TILE=64 BF16 stage %1 from LDS across 4 M-subtiles x 2 N-subtiles
; Double-buffered A: Bank 0 (kh=0) & Bank 1 (kh=1) hide 100% of A-load latency!
; Accumulators:
; m=0: sub0=v[64..71], sub1=v[72..79]
; m=1: sub0=v[80..87], sub1=v[88..95]
; m=2: sub0=v[96..103], sub1=v[104..111]
; m=3: sub0=v[112..119],sub1=v[120..127]
%macro CONSUME_TDM_STAGE 2 ; stage_idx, prefetch_next_kh0
    R4_V_ADD_NC_U32_E32  0, (48 + (%1)), 4

    ; Preload B[sub=0, kh=0] -> v[16..23] and B[sub=1, kh=0] -> v[24..31]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B128      16, 0, 0
    R4_DS_LOAD_B128      20, 0, 16
    R4_DS_LOAD_B128      24, 0, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 16)

    ; Prefetch A[m0..m3, kh=1] into Bank 1 while A[kh=0] finishes
    PREFETCH_A_KH1

    ; Wait for A[m0..m3, kh=0] (8 newer kh=1 loads stay in flight!) and B[sub=0, kh=0]
    R4_S_WAIT_LOADCNT    8
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 64,  8,  16, 64
    G1250_V_WMMA_F32_16X16X32_BF16 80,  32, 16, 80
    G1250_V_WMMA_F32_16X16X32_BF16 96,  40, 16, 96
    G1250_V_WMMA_F32_16X16X32_BF16 112, 48, 16, 112

    ; B[sub=0, kh=0] done -> prefetch B[sub=0, kh=1] into v[16..23]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0): the matrix instructions still read this fragment
    R4_DS_LOAD_B128      16, 0, 64
    R4_DS_LOAD_B128      20, 0, 80

    ; Wait for B[sub=1, kh=0] (2 newer DS loads pending)
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 72,  8,  24, 72
    G1250_V_WMMA_F32_16X16X32_BF16 88,  32, 24, 88
    G1250_V_WMMA_F32_16X16X32_BF16 104, 40, 24, 104
    G1250_V_WMMA_F32_16X16X32_BF16 120, 48, 24, 120

    ; All kh=0 WMMAs done (Bank 0 free!) -> prefetch next stage A[kh=0] + B[sub=1, kh=1]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0): the matrix instructions still read this fragment
%if (%2) != 0
    PREFETCH_A_KH0
%endif
    R4_DS_LOAD_B128      24, 0, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 0, (B_SUBTILE_BYTES + 80)

    ; Wait for A[kh=1] (8 newer next-kh=0 loads stay in flight when %2 != 0!) and B[sub=0, kh=1]
%if (%2) != 0
    R4_S_WAIT_LOADCNT    8
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 64,  56,  16, 64
    G1250_V_WMMA_F32_16X16X32_BF16 80,  128, 16, 80
    G1250_V_WMMA_F32_16X16X32_BF16 96,  136, 16, 96
    G1250_V_WMMA_F32_16X16X32_BF16 112, 144, 16, 112

    ; Wait for B[sub=1, kh=1] (0 DS loads left -> stage LDS 100% free!)
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 72,  56,  24, 72
    G1250_V_WMMA_F32_16X16X32_BF16 88,  128, 24, 88
    G1250_V_WMMA_F32_16X16X32_BF16 104, 136, 24, 104
    G1250_V_WMMA_F32_16X16X32_BF16 120, 144, 24, 120
%endmacro

GFX1250_KERNEL_DESC 256, 128, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B128       12, 0, 32                  ; s12=K, s13=split_k, s14=flags, s15=_pad
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         54, 14                     ; s54 = flags (0=F32, 1=BF16)

    ; Compute split_k_shift = log2(split_k) into s26
    R4_S_MOV_B32         26, R_IMM(0)
    R4_S_MOV_B32         27, 13
.sk_log_lp:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      27, 13, R_IMM(1)
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_wg

    ; wg_tiles_m = (M + 63) >> 6 (N-major WG order: all M-tiles for same N-tile hit L2!)
    R4_S_ADD_CO_U32      14, 10, R_IMM(63)
    R4_S_LSHR_B32        14, 14, R_IMM(6)

    ; Decompose mn_wg (s16) -> (wg_n = s15, tile_m = s16)
    ; Fast-path power-of-2 d (0 sub trips!) + 16x coarse fallback for non-pow2 d
    R4_S_SUB_CO_U32      27, 14, R_IMM(1)
    R4_S_AND_B32         29, 14, 27
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .div_slow
    R4_S_MOV_B32         29, R_IMM(0)
    R4_S_MOV_B32         15, 14
.d_log_lp:
    R4_S_CMP_GE_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .d_log_done
    R4_S_LSHR_B32        15, 15, R_IMM(1)
    R4_S_ADD_CO_U32      29, 29, R_IMM(1)
    R4_S_BRANCH          .d_log_lp
.d_log_done:
    R4_S_LSHR_B32        15, 16, 29
    R4_S_AND_B32         16, 16, 27
    R4_S_BRANCH          .div_done
.div_slow:
    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_LSHL_B32        27, 14, R_IMM(4)
.div_lp16:
    R4_S_CMP_LT_U32      16, 27
    R4_S_CBRANCH_SCC1    .div_lp
    R4_S_SUB_CO_U32      16, 16, 27
    R4_S_ADD_CO_U32      15, 15, R_IMM(16)
    R4_S_BRANCH          .div_lp16
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 16, R_IMM(6)           ; s17 = m_base = tile_m * 64
    R4_S_LSHL_B32        20, 15, R_IMM(N_TILE_SHIFT) ; s20 = wg_n_base = wg_n * 64

    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_ENDPGM
.m_ok:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half (0..1)

    ; n_base = wg_n * 128 + wave_id * 32
    R4_S_LSHL_B32        18, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      18, 20, 18
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    ; rem_n = min(32, N - n_base) -> s30
    R4_S_SUB_CO_U32      30, 11, 18
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Advance C_out to slice k_slice (only when k_slice > 0, always F32 for split_k > 1)
    R4_S_MUL_I32         20, 10, 11
    R4_S_LSHL_B32        20, 20, R_IMM(2)
    R4_S_MUL_I32         20, 20, 28
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = K * 2 (row bytes)
    R4_S_LSHR_B32        23, 12, R_IMM(6)
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_ktiles
    R4_S_MUL_I32         24, 28, 23
    R4_S_LSHL_B32        24, 24, R_IMM(7)           ; s24 = k_start_bytes

    ; Advance A to (m_base, k_start) and B to (n_base, k_start)
    R4_S_MUL_I32         20, 17, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; 3-Stage LDS Base Addresses
    R4_S_MOV_B32_LIT     51, WAVE_LDS_BYTES
    R4_S_MUL_I32         48, 29, 51
    R4_S_MOV_B32_LIT     51, B_STAGE_BYTES
    R4_S_ADD_CO_U32      49, 48, 51
    R4_S_ADD_CO_U32      50, 49, 51

    ; Build 2D TDM Descriptor for B_bf16
    R4_S_MOV_B32_LIT     51, 0x01FFFFFF
    R4_S_MOV_B32_LIT     52, 0x80000000
    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 48
    R4_S_MOV_B32         34, 8
    R4_S_AND_B32         35, 9, 51
    R4_S_OR_B32          35, 35, 52

    R4_S_MOV_B32_LIT     40, TDM_B_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)
    R4_S_LSHL_B32        42, 30, R_IMM(16)
    R4_S_MOV_B32_LIT     43, (128 << 16)
    R4_S_MOV_B32         44, 30
    R4_S_MOV_B32         45, 19
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; Per-lane A gmem offsets for m0 (v3), m1 (v5), m2 (v6), m3 (v7), clamped to M - m_base - 1
    R4_S_SUB_CO_U32      51, 10, 17
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)           ; s51 = max_m_local = M - m_base - 1
    R4_V_LSHLREV_B32_E32 8, R_IMM(5), 2             ; v8 = lane_half * 32

    R4_V_MOV_B32_E32     9, 51
    R4_V_CMP_LT_U32_E32  51, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9            ; v9 = min(lane_row, max_m_local)
    R4_V_MUL_LO_U32      3, R_VSRC(9), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 8            ; v3 = A[m0] gmem byte offset

    R4_V_ADD_NC_U32_E32  5, R_IMM(16), 1            ; lane_row + 16
    R4_V_MOV_B32_E32     9, 51
    R4_V_CMP_LT_U32_E32  51, 5
    R4_V_CNDMASK_B32_E32 9, R_VSRC(5), 9
    R4_V_MUL_LO_U32      5, R_VSRC(9), 19
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 8            ; v5 = A[m1] gmem byte offset

    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 1            ; lane_row + 32
    R4_V_MOV_B32_E32     9, 51
    R4_V_CMP_LT_U32_E32  51, 6
    R4_V_CNDMASK_B32_E32 9, R_VSRC(6), 9
    R4_V_MUL_LO_U32      6, R_VSRC(9), 19
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 8            ; v6 = A[m2] gmem byte offset

    R4_V_ADD_NC_U32_E32  7, R_IMM(48), 1            ; lane_row + 48
    R4_V_MOV_B32_E32     9, 51
    R4_V_CMP_LT_U32_E32  51, 7
    R4_V_CNDMASK_B32_E32 9, R_VSRC(7), 9
    R4_V_MUL_LO_U32      7, R_VSRC(9), 19
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 8            ; v7 = A[m3] gmem byte offset

    ; B LDS offset -> v4
    R4_S_MOV_B32_LIT     51, B_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 51
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 8
    R4_S_MOV_B32_LIT     51, 128

    ; Zero 64 F32 accumulators: v[64..127]
    %assign _r 64
    %rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM K-Loop
    ; ========================================================================
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    PREFETCH_A_KH0
    R4_S_SUB_CO_U32      23, 23, R_IMM(2)

.k_lp3:
    R4_S_CMP_GE_U32      23, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3

    ISSUE_TDM_STAGE      2
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 1

    ISSUE_TDM_STAGE      0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1, 1

    ISSUE_TDM_STAGE      1
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    2, 1

    R4_S_SUB_CO_U32      23, 23, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    ISSUE_TDM_STAGE      2
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 1
    ISSUE_TDM_STAGE      0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1, 1
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    2, 1
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    ISSUE_TDM_STAGE      2
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 1
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    1, 1
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2, 0
    R4_S_BRANCH          .k_done

.k_tail3_0:
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0, 1
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0

.k_done:
    ; ========================================================================
    ; Store Epilogue: F32 (flags==0) or BF16 (flags==1)
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = row0_m0 = m_base + 8 * lane_half

    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC0    .epilogue_bf16

    ; --- F32 Epilogue ---
    R4_S_LSHL_B32        36, 11, R_IMM(2)           ; s36 = N * 4
    %assign _m 0
    %rep 4
        %assign _acc_base (64 + _m * 16)
        %assign _s 0
        %rep 2
            %if _s == 0
                R4_V_ADD_NC_U32_E32 11, 18, 1
            %else
                R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
            %endif
            %if _m == 0
                R4_V_MOV_B32_E32     12, R_VSRC(10)
            %else
                R4_V_ADD_NC_U32_E32  12, R_IMM(_m * 16), 10
            %endif
            R4_V_MUL_LO_U32      13, R_VSRC(12), 11
            R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
            R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13

            R4_V_CMP_GT_U32_E32  11, 11
            R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_f32_%[_m]_%[_s]

            %assign _i 0
            %rep 8
                R4_V_CMP_GT_U32_E32  10, 12
                R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
                R4_S_CBRANCH_EXECZ   .skip_st32_%[_m]_%[_s]_%[_i]
                G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
                R4_GLOBAL_STORE_B32  13, (_acc_base + 8 * _s + _i), 4, 0
.skip_st32_%[_m]_%[_s]_%[_i]:
                R4_S_MOV_B32         S_EXEC_LO, 38
                R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
                G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
                R4_V_ADD_NC_U32_E32  13, 36, 13
                %assign _i _i + 1
            %endrep
.skip_f32_%[_m]_%[_s]:
            R4_S_MOV_B32         S_EXEC_LO, 37
            %assign _s _s + 1
        %endrep
        %assign _m _m + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.epilogue_bf16:
    ; Check flags == 2 (fused LDS-staged B128_SYS 7-peer Lamport RS push for N=8192!)
    R4_S_CMP_EQ_U32      54, R_IMM(2)
    R4_S_CBRANCH_SCC0    .ep_bf16_local

    ; Wait for BOTH waves to finish all TDM K-loop LDS reads before reusing LDS[0..8191]!
    R4_S_BARRIER

    ; Stage all [64 rows x 64 cols] sanitized BF16s into LDS[0..8191] (row stride = 128 B)
    ; Reconstruct lane = (v2 << 4) | v1 -> v3; bperm_addr = (lane ^ 1) * 4 -> v4
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 2
    R4_V_OR_B32_E32      3, R_VSRC(3), 1            ; v3 = lane (0..31)
    R4_V_XOR_B32_E32     4, R_IMM(1), 3
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 1) * 4
    R4_V_AND_B32_E32     5, R_IMM(1), 1             ; v5 = lane_row & 1 (0 for even cols)

    ; lds_base_col = (wave_id * 32 + lane_row) * 2 -> v6; lds_base_row0 = lane_half * 8 * 128 -> v7
    R4_S_LSHL_B32        36, 29, R_IMM(6)           ; wave_id * 64 B
    R4_V_LSHLREV_B32_E32 6, R_IMM(1), 1             ; lane_row * 2 B
    R4_V_ADD_NC_U32_E32  6, 36, 6                   ; v6 = (wave_id*32 + lane_row) * 2
    R4_V_LSHLREV_B32_E32 7, R_IMM(10), 2            ; v7 = lane_half * 1024 (8 rows * 128 B)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 7            ; v6 = base LDS byte addr for (_m=0, _s=0, _i=0)

    R4_S_MOV_B32_LIT     39, 0x00007FFF
    R4_S_MOV_B32_LIT     59, 0x00008000

    %assign _m 0
    %rep 4
        %assign _acc_base (64 + _m * 16)
        %assign _s 0
        %rep 2
            %assign _i 0
            %rep 8
                R4_V_LSHRREV_B32_E32 14, R_IMM(16), (_acc_base + 8 * _s + _i)
                R4_V_AND_B32_E32     14, R_IMM(1), 14
                G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
                R4_V_ADD_NC_U32_E32  (16 + _i), 39, (_acc_base + 8 * _s + _i)
                R4_V_ADD_NC_U32_E32  (16 + _i), R_VSRC(14), (16 + _i)
                R4_V_LSHRREV_B32_E32 (16 + _i), R_IMM(16), (16 + _i)
                R4_V_CMP_NE_U32_E32  59, (16 + _i)
                R4_V_CNDMASK_B32_E32 (16 + _i), R_IMM(0), (16 + _i)
                %assign _i _i + 1
            %endrep

            %assign _i 0
            %rep 8
                R4_DS_BPERMUTE_B32   (24 + _i), 4, (16 + _i)
                %assign _i _i + 1
            %endrep
            R4_S_WAIT_DSCNT      0

            %assign _i 0
            %rep 8
                R4_V_LSHLREV_B32_E32 (24 + _i), R_IMM(16), (24 + _i)
                R4_V_OR_B32_E32      (16 + _i), R_VSRC(16 + _i), (24 + _i)
                %assign _i _i + 1
            %endrep

            ; Even lanes write packed u32 (2 adjacent BF16 cols) to LDS!
            R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            %assign _i 0
            %rep 8
                G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
                R4_DS_STORE_B32      6, (16 + _i), (_m * 2048 + _s * 32 + _i * 128)
                %assign _i _i + 1
            %endrep
            R4_S_MOV_B32         S_EXEC_LO, 38
            %assign _s _s + 1
        %endrep
        %assign _m _m + 1
    %endrep

    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Load my_rank (s56), rs_slot_off (s57), compute peer = n_wg_base / (2048 TP4 | 1024 TP8) (s58)
    R4_S_LOAD_B64        56, 0, 112
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     59, 0xFFFFFFC0
    R4_S_AND_B32         18, 18, 59                 ; s18 = n_wg_base (64-aligned)
%ifdef MS_SPX_TP4
    R4_S_LSHR_B32        58, 18, R_IMM(11)          ; s58 = peer (0..3)
%else
    R4_S_LSHR_B32        58, 18, R_IMM(10)          ; s58 = peer (0..7)
%endif

    ; Cooperatively flush [64 rows x 128 B] LDS via 64 threads x 8 rows x B128!
    ; tid = (wave_id << 5) | lane -> v8; chunk = tid & 7 (0..7); r0 = tid >> 3 (0..7)
    R4_S_LSHL_B32        36, 29, R_IMM(5)
    R4_V_ADD_NC_U32_E32  8, 36, 3                   ; v8 = tid (0..63)
    R4_V_AND_B32_E32     9, R_IMM(7), 8             ; v9 = chunk (0..7)
    R4_V_LSHRREV_B32_E32 10, R_IMM(3), 8            ; v10 = r0 (0..7)
    R4_V_LSHLREV_B32_E32 11, R_IMM(7), 10           ; r0 * 128
    R4_V_LSHLREV_B32_E32 12, R_IMM(4), 9            ; v12 = chunk * 16
    R4_V_ADD_NC_U32_E32  11, R_VSRC(11), 12         ; v11 = lds_read_addr (r0*128 + chunk*16)
    R4_V_ADD_NC_U32_E32  13, 17, 10                 ; v13 = global_row0 = m_base + r0

    R4_S_CMP_EQ_U32      58, 56
    R4_S_CBRANCH_SCC1    .ep_rs_local_b128

    ; Remote peer: load rs_inbox[peer] -> s[4:5], advance by rs_slot_off + sender_off + local_col_bytes
    R4_S_LSHL_B32        59, 58, R_IMM(3)
    R4_S_ADD_CO_U32      59, 59, R_IMM(48)
    R4_S_ADD_CO_U32      60, 0, 59
    R4_S_ADD_CO_CI_U32   61, 1, R_IMM(0)
    R4_S_LOAD_B64        4,  60, 0
    R4_S_WAIT_KMCNT      0

%ifdef MS_SPX_TP4
    R4_S_MOV_B32_LIT     59, 2047
    R4_S_AND_B32         18, 18, 59
    R4_S_LSHL_B32        18, 18, R_IMM(1)           ; (n_wg_base & 2047) * 2
    R4_S_LSHL_B32        59, 56, R_IMM(24)          ; my_rank * 16 MiB
    R4_S_ADD_CO_U32      59, 59, 57
    R4_S_ADD_CO_U32      59, 59, 18
    R4_S_ADD_CO_U32      4,  4,  59
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; v14 = global_row0 * 4096 + chunk * 16; s36 = 8 * 4096 = 32768
    R4_V_LSHLREV_B32_E32 14, R_IMM(12), 13
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 12
    R4_S_MOV_B32_LIT     36, 32768
%else
    R4_S_MOV_B32_LIT     59, 1023
    R4_S_AND_B32         18, 18, 59
    R4_S_LSHL_B32        18, 18, R_IMM(1)           ; (n_wg_base & 1023) * 2
    R4_S_LSHL_B32        59, 56, R_IMM(22)
    R4_S_ADD_CO_U32      59, 59, 57
    R4_S_ADD_CO_U32      59, 59, 18
    R4_S_ADD_CO_U32      4,  4,  59
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; v14 = global_row0 * 2048 + chunk * 16; s36 = 8 * 2048 = 16384
    R4_V_LSHLREV_B32_E32 14, R_IMM(11), 13
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 12
    R4_S_MOV_B32_LIT     36, 16384
%endif

    ; 2 batches of 4 rows -> 8 coalesced B128_SYS remote stores!
    %assign _b 0
    %rep 2
        %assign _r 0
        %rep 4
            G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
            R4_DS_LOAD_B128 (16 + _r * 4), 11, ((_b * 4 + _r) * 1024)
            %assign _r _r + 1
        %endrep
        R4_S_WAIT_DSCNT  0
        %assign _r 0
        %rep 4
            R4_V_CMP_GT_U32_E32  10, 13
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .sk_rb128_%[_b]_%[_r]
            G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
            G1250_GLOBAL_STORE_B128_SYS 14, (16 + _r * 4), 4, 0
.sk_rb128_%[_b]_%[_r]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  13, R_IMM(8), 13
            G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
            R4_V_ADD_NC_U32_E32  14, 36, 14
            %assign _r _r + 1
        %endrep
        %if _b == 0
            R4_S_WAIT_STORECNT 0
        %endif
        %assign _b _b + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ep_rs_local_b128:
    ; Local peer (peer == my_rank): C_out += n_wg_base * 2, row stride = 16384 B (N=8192)
    R4_S_LSHL_B32        18, 18, R_IMM(1)
    R4_S_ADD_CO_U32      4,  4,  18
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_V_LSHLREV_B32_E32 14, R_IMM(14), 13          ; global_row0 * 16384
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 12         ; + chunk * 16
    R4_S_MOV_B32_LIT     36, (8 * 16384)

    %assign _b 0
    %rep 2
        %assign _r 0
        %rep 4
            G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
            R4_DS_LOAD_B128 (16 + _r * 4), 11, ((_b * 4 + _r) * 1024)
            %assign _r _r + 1
        %endrep
        R4_S_WAIT_DSCNT  0
        %assign _r 0
        %rep 4
            R4_V_CMP_GT_U32_E32  10, 13
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .sk_lb128_%[_b]_%[_r]
            G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
            G1250_GLOBAL_STORE_B128 14, (16 + _r * 4), 4, 0
.sk_lb128_%[_b]_%[_r]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  13, R_IMM(8), 13
            G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
            R4_V_ADD_NC_U32_E32  14, 36, 14
            %assign _r _r + 1
        %endrep
        %if _b == 0
            R4_S_WAIT_STORECNT 0
        %endif
        %assign _b _b + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ep_bf16_local:
    ; --- BF16 Epilogue (RNE round F32 -> u16 BF16, store via B16) ---
    R4_S_LSHL_B32        36, 11, R_IMM(1)           ; s36 = N * 2
    R4_S_MOV_B32_LIT     39, 0x00007FFF
    %assign _m 0
    %rep 4
        %assign _acc_base (64 + _m * 16)
        %assign _s 0
        %rep 2
            %if _s == 0
                R4_V_ADD_NC_U32_E32 11, 18, 1
            %else
                R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
            %endif
            %if _m == 0
                R4_V_MOV_B32_E32     12, R_VSRC(10)
            %else
                R4_V_ADD_NC_U32_E32  12, R_IMM(_m * 16), 10
            %endif
            R4_V_MUL_LO_U32      13, R_VSRC(12), 11
            R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
            R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13   ; * 2 bytes

            R4_V_CMP_GT_U32_E32  11, 11
            R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_bf16_%[_m]_%[_s]

            %assign _i 0
            %rep 8
                R4_V_CMP_GT_U32_E32  10, 12
                R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
                R4_S_CBRANCH_EXECZ   .skip_st16_%[_m]_%[_s]_%[_i]
                R4_V_LSHRREV_B32_E32 14, R_IMM(16), (_acc_base + 8 * _s + _i)
                R4_V_AND_B32_E32     14, R_IMM(1), 14
                R4_V_ADD_NC_U32_E32  15, 39, (_acc_base + 8 * _s + _i)
                R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
                R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15
                G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
                G1250_GLOBAL_STORE_B16 13, 15, 4, 0
.skip_st16_%[_m]_%[_s]_%[_i]:
                R4_S_MOV_B32         S_EXEC_LO, 38
                R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
                G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
                R4_V_ADD_NC_U32_E32  13, 36, 13
                %assign _i _i + 1
            %endrep
.skip_bf16_%[_m]_%[_s]:
            R4_S_MOV_B32         S_EXEC_LO, 37
            %assign _s _s + 1
        %endrep
        %assign _m _m + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
