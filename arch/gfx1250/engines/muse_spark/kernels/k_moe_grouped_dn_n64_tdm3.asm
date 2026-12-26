; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_dn_n64_tdm3.asm
; GFX1250 TDM Async DMA 4-Wave N_TILE=64 3-Stage Ring Grouped MoE
; MXFP4 down_proj WMMA Kernel (ZERO Barriers, F32 or RNE BF16 Output!)
;
; Computes ALL active local routed experts (slot = 0..31) in a SINGLE PM4
; dispatch:
; C[slot, m, n] = A[slot, m, :] * W[e_local, n, :]^T
;
; Architecture (Stage 11b):
; - 4 Wave32s/WG (block_x = 128), N_TILE = 64 (16 cols/wave = 1x 16x16
; N-subtile/wave), K_TILE = 256 (2x K=128 WMMA halves/stage).
; - Doubles WG count vs N_TILE=128 (e.g. 6 active experts * 64 tiles = 384 WGs
; = 4 WGs/CU = 16 waves/CU on 96 CUs) to saturate HBM4 latency hiding on
; cold MoE weights.
; - Per-wave independent 3-stage GFX1250 TDM (tensor_load_to_lds) async DMA
; pipeline with 2-stage lookahead (s_wait_tensorcnt 4 in main loop) and
; ZERO workgroup barriers in the entire kernel! Uses TH_LOAD_NT (0x10) so
; weights do not thrash L2, while keeping A/As L2-cached.
; Per stage per wave (2432 B):
; W tile: 16 rows x 144 B = 2304 B (128 B data + 16 B HW pad)
; Ws tile: 16 rows x 8 B = 128 B
; 3 stages x 2432 B x 4 waves = 29,184 B (28.5 KiB -> 8+ WGs/CU = 32 waves/CU
; on 320 KiB LDS).
; - Double-buffered L1 A/As loads (v[10:17]/v9 and v[44:51]/v52, 64 VGPRs/wave):
; A[kh=0] loads in parallel with s_wait_tensorcnt, and A[kh=1] loads in
; parallel with kh=0 WMMA — zero A-load stalls!
; - Active-expert early exit: reads e_local = local_ids[slot]; if < 0,
; all waves immediately R4_S_ENDPGM.
; - Dual output mode via bit 31 of w_table_off (+0x4C):
; bit 31 == 0: F32 output (f32[num_slots, M, N], global_store_b32)
; bit 31 == 1: BF16 output (bf16[num_slots, M, N], RNE + global_store_b16)
;
; Kernarg (80B — identical ABI to k_moe_grouped_dn_n256_tdm.asm):
; +0x00: u64 C_base (f32[num_slots, M, N] or bf16[num_slots, M, N])
; +0x08: u64 A_base (u8[M, K/2] or u8[num_slots, M, K/2])
; +0x10: u64 As_base (u8[M, K/32] or u8[num_slots, M, K/32])
; +0x18: u64 W_base (u8[E_local, N, K/2])
; +0x20: u64 Ws_base (u8[E_local, N, K/32])
; +0x28: u64 local_ids (i32[num_slots]; < 0 -> early exit)
; +0x30: u32 M (1..16, e.g. B=1, B=8, B=16)
; +0x34: u32 N (multiple of 64, e.g. 4096)
; +0x38: u32 K (multiple of 256, e.g. 4096)
; +0x3C: u32 A_exp_stride (0 for shared input, M*(K/2) for per-slot input)
; +0x40: u32 As_exp_stride (0 for shared input, M*(K/32) for per-slot input)
; +0x44: u32 W_exp_stride (N*(K/2) bytes/expert)
; +0x48: u32 Ws_exp_stride (N*(K/32) bytes/expert)
; +0x4C: u32 w_table_off (bits [30:0]: 0 = store all M rows; non-zero = byte
; offset from local_ids to compact_w f32[num_slots, M],
; e.g. 0x1000, to skip dead token rows with w==0;
; bit 31 (0x80000000): 1 = RNE BF16 output mode)
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = num_slots * (N / 64) * 128
; lds_bytes = 29184 (28.5 KiB -> 8+ WGs/CU = 32 waves/CU in 320 KiB LDS)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%ifndef WAVES_PER_WG
%define WAVES_PER_WG    4               ; 4 (N_TILE=64, default) or 2 (N_TILE=32)
%endif

%define SUBTILES        1               ; 16 cols/wave (1x 16x16 N-subtile)
%define ROWS_PER_WAVE   16
%define WAVE_ROW_SHIFT  4
%define N_TILE          (WAVES_PER_WG * ROWS_PER_WAVE)
%define VGPR_COUNT      64

%if N_TILE == 64
%define N_TILE_SHIFT    6
%elif N_TILE == 32
%define N_TILE_SHIFT    5
%else
%error "WAVES_PER_WG must be 4 (N_TILE=64) or 2 (N_TILE=32)"
%endif

; LDS layout per wave (3 stages, K_TILE=256, 16 rows/wave):
; W_LDS_ROW_STRIDE = 144 B (128 B data + 16 B TDM hardware pad)
; Ws_LDS_ROW_STRIDE = 8 B
; Per stage: 2304 B (W) + 128 B (Ws) = 2432 B
; 3 stages = 7296 B/wave -> 4 waves = 29184 B/WG (28.5 KiB)
%define W_LDS_ROW_STRIDE    144
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)      ; 2304 B
%define WS_STAGE_BYTES      (ROWS_PER_WAVE * 8)                     ; 128 B
%define WAVE_LDS_BYTES      (3 * (W_STAGE_BYTES + WS_STAGE_BYTES))  ; 7296 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)         ; 29184 B

; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3)
%define TDM_W_D1_DW0        0x07100000
%define TDM_WS_D1_DW0       0x00000000

; GFX1250 VGLOBAL global_store_b16 (op = 0x19 -> 0xEE064000, between b8=0xEE060000 and b32=0xEE068000):
; global_store_b16 vaddr, vdata, saddr offset:off -> dw0=0xEE064000|saddr, dw1=(vdata<<23), dw2=(off<<8)|vaddr
%macro G1250_GLOBAL_STORE_B16 4     ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

; Issue 1 K_TILE=256 TDM stage (W + Ws = 2 TDM ops) into stage %1 (0, 1, or 2)
; Scale-L2 fix: W uses TDM_FLAGS (TH_NT streaming), Ws uses TDM_FLAG_DEFAULT (L2-cached).
%macro ISSUE_TDM_STAGE 1 ; stage_idx
    R4_S_MOV_B32         33, (56 + (%1))            ; D0_W[1] = lds_W_base[stage]
    R4_S_MOV_B32         37, (59 + (%1))            ; D0_Ws[1] = lds_Ws_base[stage]
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; W (16 x 128 B -> LDS, TH_NT)
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_FLAG_DEFAULT ; Ws (16 x 8 B -> LDS, L2-cached)
    R4_S_ADD_CO_U32      34, 34, 62                 ; W_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, R_IMM(8)           ; Ws_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endmacro

; Issue A[kh=0] + As[kh=0] into A-Bank 0 (v[10:17], v9) BEFORE s_wait_tensorcnt
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 6, 0
    R4_GLOBAL_LOAD_B128  14, 3, 6, 16
    R4_GLOBAL_LOAD_B32   9,  4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)
%endmacro

; Consume 1 K_TILE=256 stage %1 from LDS (A[kh=0] already in flight in A-Bank 0!)
; Double-buffers A[kh=1] into A-Bank 1 (v[44:51], v52) during kh=0 WMMA.
; If %2 != 0, reissues TDM stage %1 immediately after R4_S_WAIT_DSCNT 0 (before kh=1 WMMA!).
; Accumulators: C=v[36:43] (16 cols/wave = 1x 16x16 subtile).
%macro CONSUME_TDM_STAGE 2 ; stage_idx, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (56 + (%1)), 5          ; v7 = stage_W_base + v_W_lds_base
    R4_V_ADD_NC_U32_E32  8, (59 + (%1)), 6          ; v8 = stage_Ws_base + v_Ws_lds_base

    ; Preload W[kh=0] + Ws[kh=0] into W-Bank 0 (v[18:25], v34)
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, 0

    ; Issue A[kh=1] + As[kh=1] into A-Bank 1 (v[44:51], v52) in parallel with kh=0!
    R4_GLOBAL_LOAD_B128  44, 3, 6, 0
    R4_GLOBAL_LOAD_B128  48, 3, 6, 16
    R4_GLOBAL_LOAD_B32   52, 4, 8, 0
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    ; Prefetch W[kh=1] + Ws[kh=1] into W-Bank 1 (v[26:33], v35)
    R4_DS_LOAD_B128      26, 7, 64
    R4_DS_LOAD_B128      30, 7, 80
    R4_DS_LOAD_B32       35, 8, 4

    ; Wait for A[kh=0] (3 loads left) and W[kh=0] (3 DS loads left)
    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  23
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 10, 18, 36, 9, 34

    ; Wait for A[kh=1] (0 loads left) and W[kh=1] (0 DS loads left -> stage LDS now 100% free!)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      0
%if (%2) != 0
    ISSUE_TDM_STAGE      %1
%endif
    R4_V_PERM_B32        52, R_VSRC(52), R_VSRC(52), 23
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 23
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 36, 44, 26, 36, 52, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 80, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=C, s[6:7]=A, s[8:9]=As, s[10:11]=W
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Ws, s[14:15]=local_ids, s16=M, s17=N, s18=K, s19=A_stride
    R4_S_LOAD_B128       20, 0, 64                  ; s20=As_stride, s21=W_stride, s22=Ws_stride, s23=w_table_off|bf16_flag
    R4_S_WAIT_KMCNT      0

    ; wg_tiles_n = N >> N_TILE_SHIFT (N / 64)
    R4_S_LSHR_B32        24, 17, R_IMM(N_TILE_SHIFT)

    ; Decompose tgid -> (slot = s25, wg_n = s26)
    R4_S_MOV_B32         25, R_IMM(0)
    R4_S_MOV_B32         26, 2
.div_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      26, 26, 24
    R4_S_ADD_CO_U32      25, 25, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_CMP_LT_U32      25, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    R4_S_LSHL_B32        27, 25, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        28, 14, 0                  ; s28 = e_local
    R4_S_WAIT_KMCNT      0

    ; Active-expert early exit if e_local < 0
    R4_S_LSHR_B32        29, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; Extract bit-31 bf16_out flag into s63 (saved into s15 after act_mask),
    ; and mask w_table_off to bits [30:0] in s23.
    R4_S_LSHR_B32        63, 23, R_IMM(31)          ; s63 = bf16_out (0 or 1)
    R4_S_MOV_B32_LIT     32, 0x7FFFFFFF
    R4_S_AND_B32         23, 23, 32                 ; s23 = w_table_off (bits [30:0])

    ; Build active-token bitmask in s14 (bit r = 1 iff row r is active).
    ; Backward-compatible: if w_table_off (s23) == 0, s14 = 0xFFFFFFFF (all rows active).
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_act_mask
    R4_S_MOV_B32_LIT     14, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.load_act_mask:
    ; s[14:15] currently = local_ids + slot * 4.
    ; w_table[slot, 0..M-1] is at local_ids + w_table_off + slot * (M * 4)
    ; = s[14:15] + w_table_off + slot * ((M - 1) * 4).
    R4_S_SUB_CO_U32      32, 16, R_IMM(1)           ; M - 1
    R4_S_LSHL_B32        32, 32, R_IMM(2)           ; (M - 1) * 4
    R4_S_MUL_I32         32, 32, 25                 ; slot * (M - 1) * 4
    R4_S_ADD_CO_U32      32, 32, 23                 ; w_table_off + slot * (M - 1) * 4
    R4_S_ADD_CO_U32      14, 14, 32
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B256       32, 14, 0                  ; s[32:39] = w_table[slot, 0..7]
    R4_S_CMP_GE_U32      16, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_wait_lo
    R4_S_LOAD_B256       48, 14, 32                 ; s[48:55] = w_table[slot, 8..15]
.act_wait_lo:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     14, 0xFFFFFF00             ; bits 8..31 = 1 (active for M <= 8)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF             ; abs mask (ignore -0.0f sign bit)
    R4_S_MOV_B32         42, R_IMM(1)               ; bit = 1 << _b
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (32 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      16, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_mask_done
    ; M > 8: clear bits 8..15 and populate from s[48:55] (leaving bits 16..31 = 1)
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         14, 14, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (40 + _b), 40          ; s[48..55]
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          14, 14, 42
.act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.act_mask_done:
    R4_S_MOV_B32         15, 63                     ; s15 = bf16_out (0 or 1, survives K-loop!)

    R4_S_LSHL_B32        27, 26, R_IMM(N_TILE_SHIFT) ; s27 = wg_n * 64
    R4_S_CMP_LT_U32      27, 17
    R4_S_CBRANCH_SCC1    .wgn_ok
    R4_S_ENDPGM
.wgn_ok:

    ; Wave & lane decomposition
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4

    ; Per-wave column base: n_base = wg_n * 64 + wave_id * 16
    R4_S_LSHL_B32        30, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      27, 27, 30                 ; s27 = n_base

    ; Advance C_ptr += slot * M * N * (bf16_out ? 2 : 4)
    R4_S_MUL_I32         30, 16, 17                 ; M * N
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC0    .cptr_bf16
    R4_S_LSHL_B32        30, 30, R_IMM(2)           ; M * N * 4 (F32)
    R4_S_BRANCH          .cptr_add
.cptr_bf16:
    R4_S_LSHL_B32        30, 30, R_IMM(1)           ; M * N * 2 (BF16)
.cptr_add:
    R4_S_MUL_I32         30, 30, 25                 ; slot * M * N * elem_bytes
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr, As_ptr
    R4_S_MUL_I32         30, 25, 19
    R4_S_ADD_CO_U32      6, 6, 30
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MUL_I32         30, 25, 20
    R4_S_ADD_CO_U32      8, 8, 30
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Row strides: s30 = K/2, s31 = K/32
    R4_S_LSHR_B32        30, 18, R_IMM(1)
    R4_S_LSHR_B32        31, 18, R_IMM(5)

    ; Advance W_ptr, Ws_ptr
    R4_S_MUL_I32         32, 28, 21
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         32, 27, 30
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MUL_I32         32, 28, 22
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_MUL_I32         32, 27, 31
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Per-Wave 3-Stage LDS Base Addresses (s56..s58 = W[0..2], s59..s61 = Ws[0..2])
    R4_S_MOV_B32_LIT     62, WAVE_LDS_BYTES
    R4_S_MUL_I32         56, 29, 62                 ; s56 = W_stage0
    R4_S_MOV_B32_LIT     62, W_STAGE_BYTES
    R4_S_ADD_CO_U32      57, 56, 62                 ; s57 = W_stage1
    R4_S_ADD_CO_U32      58, 57, 62                 ; s58 = W_stage2
    R4_S_ADD_CO_U32      59, 58, 62                 ; s59 = Ws_stage0
    R4_S_MOV_B32_LIT     62, WS_STAGE_BYTES
    R4_S_ADD_CO_U32      60, 59, 62                 ; s60 = Ws_stage1
    R4_S_ADD_CO_U32      61, 60, 62                 ; s61 = Ws_stage2

    ; Build GFX1250 2D TDM Descriptors
    R4_S_MOV_B32_LIT     62, 0x01FFFFFF
    R4_S_MOV_B32_LIT     63, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 56
    R4_S_MOV_B32         34, 10
    R4_S_AND_B32         35, 11, 62
    R4_S_OR_B32          35, 35, 63

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 59
    R4_S_MOV_B32         38, 12
    R4_S_AND_B32         39, 13, 62
    R4_S_OR_B32          39, 39, 63

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (128 << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    R4_S_MOV_B32_LIT     48, TDM_WS_D1_DW0
    R4_S_MOV_B32_LIT     49, (8 << 16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     51, (8 << 16)
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 31
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    ; Per-lane offsets
    R4_S_SUB_CO_U32      62, 16, R_IMM(1)
    R4_V_MOV_B32_E32     9, 62
    R4_V_CMP_LT_U32_E32  62, 1
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10
    R4_V_MUL_LO_U32      4, R_VSRC(9), 31

    R4_S_MOV_B32_LIT     62, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 62
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 1

    R4_S_MOV_B32_LIT     62, 128
    R4_S_MOV_B32_LIT     23, 0x03010200

    ; Zero 8 F32 accumulators v[36:43]
    %assign _r 36
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM Async DMA K-Loop (n_ktiles = K >> 8, K_TILE = 256, 2 ops/stage)
    ; Prologue issues Stages 0, 1, 2 (6 ops). Main loop waits s_wait_tensorcnt 4
    ; and reissues stage s early inside CONSUME_TDM_STAGE (before kh=1 WMMA!).
    ; ========================================================================
    R4_S_LSHR_B32        24, 18, R_IMM(8)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_ge2
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_ge2:
    R4_S_CMP_EQ_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0
    R4_S_BRANCH          .k_done

.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    ISSUE_TDM_STAGE      2
    R4_S_SUB_CO_U32      24, 24, R_IMM(3)

.k_lp3:
    R4_S_CMP_GE_U32      24, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    0, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    1, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    2, 1

    R4_S_SUB_CO_U32      24, 24, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    ; rem == 2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    1, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1, 0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    ; rem == 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    0, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    0, 0
    R4_S_BRANCH          .k_done

.k_tail3_0:
    ; rem == 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 4
    CONSUME_TDM_STAGE    0, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    2, 0

.k_done:
    ; ========================================================================
    ; Store 1 x (16x16) tile to C_ptr[row, col]
    ; bf16_out (s15) == 0 -> F32 (global_store_b32, row stride = N * 4)
    ; bf16_out (s15) == 1 -> BF16 (RNE + global_store_b16, row stride = N * 2)
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = lane_half * 8 (row base: 0 or 8)
    R4_V_ADD_NC_U32_E32  11, 27, 1                  ; v11 = col = n_base + lane_row
    R4_V_MOV_B32_E32     12, R_VSRC(10)             ; v12 = row
    R4_V_MOV_B32_E32     14, 14                     ; v14 = s14 = active-token bitmask

    R4_V_CMP_GT_U32_E32  17, 11                     ; col < N ?
    R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_done

    R4_V_MUL_LO_U32      13, R_VSRC(12), 17         ; v13 = row * N
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11         ; v13 = row * N + col

    R4_S_CMP_EQ_U32      15, R_IMM(0)               ; bf16_out == 0 ?
    R4_S_CBRANCH_SCC0    .ep_bf16

    ; --- F32 output path ---
    R4_S_LSHL_B32        36, 17, R_IMM(2)           ; s36 = N * 4
    R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13           ; v13 = (row * N + col) * 4

    %assign _i 0
    %rep 8
        R4_V_CMP_GT_U32_E32  16, 12                 ; row < M ?
        R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_f32_%[_i]
        R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14     ; v15 = act_mask >> row
        R4_V_AND_B32_E32     15, R_IMM(1), 15       ; v15 = (act_mask >> row) & 1
        R4_V_CMP_NE_U32_E32  R_IMM(0), 15           ; vcc = is_active
        R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_f32_%[_i]
        R4_GLOBAL_STORE_B32  13, (36 + _i), 4, 0
.skip_f32_%[_i]:
        R4_S_MOV_B32         S_EXEC_LO, 38
        R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
        R4_V_ADD_NC_U32_E32  13, 36, 13
        %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .ep_done

.ep_bf16:
    ; --- RNE BF16 output path ---
    ; bf16(x) = (x_u32 + 0x7FFF + ((x_u32 >> 16) & 1)) >> 16
    R4_S_LSHL_B32        36, 17, R_IMM(1)           ; s36 = N * 2
    R4_S_MOV_B32_LIT     39, 0x00007FFF             ; s39 = RNE rounding bias
    R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13           ; v13 = (row * N + col) * 2

    %assign _i 0
    %rep 8
        R4_V_CMP_GT_U32_E32  16, 12                 ; row < M ?
        R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_bf16_%[_i]
        R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14     ; v15 = act_mask >> row
        R4_V_AND_B32_E32     15, R_IMM(1), 15       ; v15 = (act_mask >> row) & 1
        R4_V_CMP_NE_U32_E32  R_IMM(0), 15           ; vcc = is_active
        R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_bf16_%[_i]
        R4_V_LSHRREV_B32_E32 15, R_IMM(16), (36 + _i)
        R4_V_AND_B32_E32     15, R_IMM(1), 15       ; (x >> 16) & 1
        R4_V_ADD_NC_U32_E32  (36 + _i), 39, (36 + _i)             ; x + 0x7FFF
        R4_V_ADD_NC_U32_E32  (36 + _i), R_VSRC(15), (36 + _i)     ; x + 0x7FFF + lsb
        R4_V_LSHRREV_B32_E32 (36 + _i), R_IMM(16), (36 + _i)      ; bf16 u16 in low 16 bits
        G1250_GLOBAL_STORE_B16 13, (36 + _i), 4, 0
.skip_bf16_%[_i]:
        R4_S_MOV_B32         S_EXEC_LO, 38
        R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
        R4_V_ADD_NC_U32_E32  13, 36, 13
        %assign _i _i + 1
    %endrep

.ep_done:
    R4_S_MOV_B32         S_EXEC_LO, 37
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
