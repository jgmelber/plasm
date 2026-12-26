; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_gemm_bf16_wmma_n128_tdm.asm
; GFX1250 TDM Async DMA Wide-Tile (N_TILE=128, K_TILE=64 BF16) Split-K
; BF16 Dense WMMA Kernel (4-Wave/WG, 3-Stage TDM Ring in LDS, ZERO Barriers!)
;
; Computes dense BF16 projections with optional Split-K:
; partials[k_slice, M, N] = A_bf16[M, K_slice] * B_bf16[N, K_slice]^T
;
; Targets:
; - qkvg_proj [8, 2304, 8192]
; - o_proj [8, 8192, 1024]
; - post_expert [8, 1024, 4096]
; - router_preexp [8, 768, 8192]
; - lm_head [8, 25256, 8192] (arbitrary N, including non-multiple of 128)
;
; Architecture:
; - 4 Wave32s/WG (block_x = 128), N_TILE = 128 (32 cols/wave = 2x 16x16
; N-subtiles/wave), K_TILE = 64 BF16 (128 B/row = 2x K=32 BF16 WMMAs/stage).
; - Per-wave independent 3-stage GFX1250 TDM (tensor_load_to_lds) async DMA
; pipeline for B_bf16 into gfx1250 320 KiB LDS with ZERO workgroup barriers
; in the entire kernel! Each stage issues 1 TDM op per wave:
; B tile: rem_n (<=32) rows x 128 B with HW 16B/128B LDS pad (144 B/row)
; for bank-conflict-free R4_DS_LOAD_B128!
; - Double-buffered L1 A_bf16 loads (v[8:15] and v[48:55], 64 VGPRs/wave):
; A[kh=0] loads in parallel with s_wait_tensorcnt, and A[kh=1] loads in
; parallel with kh=0 WMMAs — zero A-load stalls!
; - Arbitrary N support (e.g. lm_head N=25256): OOB waves (n_base >= N) exit
; immediately (barrier-free); partial boundary wave clamps TDM tensor_dim1
; and tile_dim1 to (N - n_base) so zero OOB global reads occur, and stores
; are guarded by col < N and row < M.
; - Preserves verified gfx1250 WMMA contiguous C/D output row layout:
; lanes 0..15 -> rows 0..7, lanes 16..31 -> rows 8..15 (row = m_base + 8*lane_half + i).
;
; Kernarg (48B — identical layout to k_gemm_bf16_wmma_n64.asm):
; +0x00: u64 C_out (f32[split_k, M, N] partials; or f32[M, N] when split_k=1)
; +0x08: u64 A_bf16 (bf16[M, K])
; +0x10: u64 B_bf16 (bf16[N, K])
; +0x18: u32 M (1..inf)
; +0x1C: u32 N (1..inf, e.g. 768, 1024, 2304, 8192, 25256)
; +0x20: u32 K (multiple of 64 * split_k, e.g. 1024, 4096, 8192)
; +0x24: u32 split_k (power of 2: 1, 2, 4, 8, 16, ...)
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = ((M + 15) / 16) * ((N + 127) / 128) * split_k * 128
; lds_bytes = 55296 (54 KiB -> 5 WGs/CU = 20 waves/CU in 320 KiB LDS)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV     0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_INV_DEV 0
    dd 0xEE0AC07C
    dd 0x00080000
    dd 0x00000000
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3 ; vaddr, vdata, saddr
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%define WAVES_PER_WG    4
%define SUBTILES        2               ; 32 cols/wave (2x 16x16 N-subtiles)
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define N_TILE          128
%define N_TILE_SHIFT    7
%define VGPR_COUNT      64

; LDS layout per wave (3 stages, K_TILE=64 BF16 = 128 B/row):
; B_LDS_ROW_STRIDE = 144 B (128 B data + 16 B TDM hardware pad)
%define B_LDS_ROW_STRIDE    144
%define B_SUBTILE_BYTES     (16 * B_LDS_ROW_STRIDE)             ; 2304 B
%define B_STAGE_BYTES       (ROWS_PER_WAVE * B_LDS_ROW_STRIDE)  ; 4608 B
%define WAVE_LDS_BYTES      (3 * B_STAGE_BYTES)                 ; 13824 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 55296 B

; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3)
%define TDM_B_D1_DW0        0x07100000

; ============================================================================
; Helper Macros
; ============================================================================

; Issue 1 K_TILE=64 BF16 (128 B/row) TDM stage into stage %1 (0, 1, or 2)
; D0_B = s[32:35], D1_B = s[40:47], s[48:50] = stage_base[0..2], s51 = 128
%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (48 + (%1))            ; D0_B[1] = stage_base[stage]
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; B (rem_n x 128 B -> LDS)
    R4_S_ADD_CO_U32      34, 34, 51                 ; B_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

; Issue A[kh=0] (K=32 BF16 = 64 B/row) into A-Bank 0 (v[8:15]) BEFORE s_wait_tensorcnt
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

; Consume 1 K_TILE=64 BF16 stage %1 from LDS (A[kh=0] already in flight in A-Bank 0!)
; Double-buffers A[kh=1] into A-Bank 1 (v[48:55]) during kh=0 WMMAs.
; Accumulators: sub0 = v[32:39], sub1 = v[40:47].
; Guarantees R4_S_WAIT_DSCNT 0 before returning so LDS stage %1 is safe to overwrite.
%macro CONSUME_TDM_STAGE 1 ; stage_idx
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4          ; v6 = stage_base + v_B_lds_base

    ; Preload B[sub=0, kh=0] into B-Bank 0 (v[16:23])
    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16

    ; Issue A[kh=1] into A-Bank 1 (v[48:55]) in parallel with kh=0 WMMAs!
    R4_GLOBAL_LOAD_B128  48, 3, 6, 0
    R4_GLOBAL_LOAD_B128  52, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    ; Prefetch B[sub=1, kh=0] into B-Bank 1 (v[24:31])
    R4_DS_LOAD_B128      24, 6, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 16)

    ; Wait for A[kh=0] (2 global loads left) and B[sub=0, kh=0] (2 DS loads left)
    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 8, 16, 32

    ; Prefetch B[sub=0, kh=1] into B-Bank 0 (v[16:23])
    R4_DS_LOAD_B128      16, 6, 64
    R4_DS_LOAD_B128      20, 6, 80

    ; Consume B[sub=1, kh=0]
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 40, 8, 24, 40

    ; Prefetch B[sub=1, kh=1] into B-Bank 1 (v[24:31])
    R4_DS_LOAD_B128      24, 6, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 80)

    ; Wait for A[kh=1] (0 global loads left) and B[sub=0, kh=1] (2 DS loads left)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 48, 16, 32

    ; Wait for B[sub=1, kh=1] (0 DS loads left -> stage LDS now 100% free!)
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 40, 48, 24, 40
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 48, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (workgroup id)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B64        12, 0, 32                  ; s12=K, s13=split_k
    R4_S_WAIT_KMCNT      0

    ; Compute split_k_shift = log2(split_k) into s26
    R4_S_MOV_B32         26, R_IMM(0)               ; s26 = split_k_shift
    R4_S_MOV_B32         27, 13                     ; s27 = tmp = split_k
.sk_log_lp:
    R4_S_CMP_GE_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_log_done
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .sk_log_lp
.sk_log_done:
    R4_S_SUB_CO_U32      27, 13, R_IMM(1)           ; s27 = split_k - 1
    R4_S_AND_B32         28, 2, 27                  ; s28 = k_slice = tgid & (split_k - 1)
    R4_S_LSHR_B32        16, 2, 26                  ; s16 = mn_wg = tgid >> split_k_shift

    ; wg_tiles_n = (N + 127) >> 7
    R4_S_MOV_B32_LIT     14, (N_TILE - 1)
    R4_S_ADD_CO_U32      14, 11, 14
    R4_S_LSHR_B32        14, 14, R_IMM(N_TILE_SHIFT) ; s14 = wg_tiles_n

    ; Decompose mn_wg -> (tile_m = s15, wg_n = s16)
    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 15, R_IMM(4)           ; s17 = m_base = tile_m * 16
    R4_S_LSHL_B32        20, 16, R_IMM(N_TILE_SHIFT) ; s20 = wg_n_base = wg_n * 128

    ; Bounds check m_base < M
    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_BRANCH          .sig_and_exit
.m_ok:

    ; Wave & lane decomposition from v0 = tid (0..127)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3, uniform per wave)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15 (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31 (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4 (0..1)

    ; Per-wave column base: n_base = wg_n * 128 + wave_id * 32
    ; Barrier-free kernel -> OOB waves exit immediately!
    R4_S_LSHL_B32        18, 29, R_IMM(WAVE_ROW_SHIFT) ; s18 = wave_id * 32
    R4_S_ADD_CO_U32      18, 20, 18                 ; s18 = n_base
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_BRANCH          .sig_and_exit
.nbase_ok:

    ; rem_n = min(32, N - n_base) in s30 (1..32, guarantees zero OOB B reads for arbitrary N!)
    R4_S_SUB_CO_U32      30, 11, 18                 ; s30 = N - n_base
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Advance C_out (partials) pointer to slice k_slice: C_out += k_slice * M * N * 4
    R4_S_MUL_I32         20, 10, 11                 ; M * N
    R4_S_LSHL_B32        20, 20, R_IMM(2)           ; M * N * 4
    R4_S_MUL_I32         20, 20, 28                 ; k_slice * M * N * 4
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Row stride in bytes = K * 2 (BF16)
    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = d_row_bytes = K * 2

    ; K-slice parameters: n_ktiles = (K / 64) >> split_k_shift
    R4_S_LSHR_B32        23, 12, R_IMM(6)           ; K / 64
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_ktiles per slice
    R4_S_MUL_I32         24, 28, 23                 ; s24 = k_start_tile = k_slice * n_ktiles
    R4_S_LSHL_B32        24, 24, R_IMM(7)           ; s24 = k_start_bytes = k_start_tile * 128

    ; Advance A base pointer to (m_base, k_start)
    R4_S_MUL_I32         20, 17, 19
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance B base pointer to (n_base, k_start)
    R4_S_MUL_I32         20, 18, 19
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Per-Wave 3-Stage LDS Base Addresses: s[48:50] = stage_base[0..2]
    R4_S_MOV_B32_LIT     51, WAVE_LDS_BYTES
    R4_S_MUL_I32         48, 29, 51                 ; s48 = stage_base[0]
    R4_S_MOV_B32_LIT     51, B_STAGE_BYTES
    R4_S_ADD_CO_U32      49, 48, 51                 ; s49 = stage_base[1]
    R4_S_ADD_CO_U32      50, 49, 51                 ; s50 = stage_base[2]

    ; Build GFX1250 2D TDM Descriptor for B_bf16: D0_B = s[32:35], D1_B = s[40:47]
    R4_S_MOV_B32_LIT     51, 0x01FFFFFF
    R4_S_MOV_B32_LIT     52, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 48
    R4_S_MOV_B32         34, 8
    R4_S_AND_B32         35, 9, 51
    R4_S_OR_B32          35, 35, 52

    R4_S_MOV_B32_LIT     40, TDM_B_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)            ; tensor_dim0 = 128 B (64 BF16)
    R4_S_LSHL_B32        42, 30, R_IMM(16)          ; tensor_dim1 = rem_n (1..32)
    R4_S_MOV_B32_LIT     43, (128 << 16)            ; tile_dim0 = 128 B
    R4_S_MOV_B32         44, 30                     ; tile_dim1 = rem_n (1..32)
    R4_S_MOV_B32         45, 19                     ; stride = K * 2 bytes
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; Per-lane A gmem offset (L1-broadcast) and B LDS offset
    R4_S_SUB_CO_U32      51, 10, 17
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)           ; s51 = M - m_base - 1
    R4_V_MOV_B32_E32     5, 51
    R4_V_CMP_LT_U32_E32  51, 1                      ; vcc = (M - m_base - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5            ; v5 = clamped m_local

    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(5), 19
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; v3 = A gmem byte offset

    R4_S_MOV_B32_LIT     51, B_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 51
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 7            ; v4 = lane_row * 144 + lane_half * 32

    R4_S_MOV_B32_LIT     51, 128                    ; s51 = 128 B/stage TDM ptr advance

    ; Zero 16 F32 accumulators: sub0 = v[32:39], sub1 = v[40:47]
    %assign _r 32
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM Async DMA K-Loop (n_ktiles = (K >> 6) >> split_k_shift, 1 op/stage)
    ; ========================================================================
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0
    R4_S_BRANCH          .k_done

.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    R4_S_SUB_CO_U32      23, 23, R_IMM(2)

.k_lp3:
    R4_S_CMP_GE_U32      23, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3

    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0

    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1

    ISSUE_TDM_STAGE      1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    2

    R4_S_SUB_CO_U32      23, 23, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    ; rem == 2
    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    ; rem == 1
    ISSUE_TDM_STAGE      2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2
    R4_S_BRANCH          .k_done

.k_tail3_0:
    ; rem == 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1

.k_done:
    ; ========================================================================
    ; Store 2 x (16x16) F32 tiles to partials[k_slice, row, col]
    ; GFX1250 Wave32 16x16 layout: col = n_base + 16*sub + lane_row,
    ; row = m_base + 8*lane_half + i
    ; ========================================================================
    times 2 dd 0x7e000000    ; v_nop. Allow four VALU slots before reusing BF16 WMMA input v10.
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = row0 = m_base + 8 * lane_half
    R4_S_LSHL_B32        36, 11, R_IMM(2)           ; s36 = N * 4 (1-row byte stride)

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 18, 1           ; v11 = col = n_base + lane_row
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11   ; v11 = col += 16
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)         ; v12 = row = row0
        R4_V_MUL_LO_U32      13, R_VSRC(12), 11
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13       ; v13 = byte offset of C[row0, col]

        R4_V_CMP_GT_U32_E32  11, 11                 ; vcc = (N > col)
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  10, 12             ; vcc = (M > row)
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            G1250_GLOBAL_STORE_B32_DEV 13, (32 + 8 * _s + _i), 4, 0
.skip_st_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            R4_V_ADD_NC_U32_E32  13, 36, 13
            %assign _i _i + 1
        %endrep

.skip_sub_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep

    R4_S_WAIT_STORECNT   0

.sig_and_exit:
    R4_S_LOAD_B64        4, 0, 40                   ; s[4:5] = done_flag_ptr (0 = disabled)
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.no_sig:
    R4_S_ENDPGM
