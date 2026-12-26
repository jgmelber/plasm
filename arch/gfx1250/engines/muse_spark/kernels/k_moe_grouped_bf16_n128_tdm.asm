; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_bf16_n128_tdm.asm
; GFX1250 TDM Async DMA 4-Wave N_TILE=128 Barrier-Free Grouped MoE BF16
; WMMA Kernel (Layer 0 & Layer 61)
;
; Computes ALL active local routed experts (slot = 0..num_slots-1) in a SINGLE
; PM4 dispatch with 4 Wave32s/WG (block_x = 128, N_TILE = 128, K_TILE = 64):
; C[slot, m, n] = A[slot, m, :] * W[e_local, n, :]^T
;
; Architecture:
; - 4 Wave32s/WG (block_x = 128), N_TILE = 128 (32 cols/wave = 2x 16x16
; N-subtiles/wave), K_TILE = 64 BF16 (128 B/row = 2x K=32 BF16 WMMAs/stage).
; - Per-wave independent 3-stage GFX1250 TDM (tensor_load_to_lds) async DMA
; pipeline for W_bf16 into gfx1250 320 KiB LDS with ZERO workgroup barriers
; in the entire kernel! Each stage issues 1 TDM op per wave:
; W tile: rem_n (<=32) rows x 128 B with HW 16B/128B LDS pad (144 B/row,
; D1[0] = 0x07100000, TDM_FLAG_TH_NT = 0x10) for bank-conflict-free
; R4_DS_LOAD_B128!
; - Double-buffered L1 A_bf16 loads (v[8:15] and v[48:55], 64 VGPRs/wave):
; A[kh=0] loads in parallel with s_wait_tensorcnt, and A[kh=1] loads in
; parallel with kh=0 WMMAs — zero A-load stalls!
; - Active-expert early exit: reads e_local = local_ids[slot]; if < 0,
; all 4 waves immediately R4_S_ENDPGM (barrier-free).
; - Arbitrary N support: OOB waves (n_base >= N) exit immediately; partial
; boundary wave clamps TDM tensor_dim1/tile_dim1 to rem_n = min(32, N-n_base).
; - Preserves verified gfx1250 WMMA contiguous C/D output row layout:
; lanes 0..15 -> rows 0..7, lanes 16..31 -> rows 8..15 (row = 8*lane_half + i).
;
; Kernarg (64B — EXACT ABI match to k_moe_grouped_bf16_n64.asm):
; +0x00: u64 C_base (f32[num_slots, M, N])
; +0x08: u64 A_base (bf16[M, K] or bf16[num_slots, M, K])
; +0x10: u64 W_base (bf16[E_local, N, K])
; +0x18: u64 local_ids (i32[num_slots]; < 0 -> early exit)
; +0x20: u32 M (1..16, e.g. B=1 or B=8)
; +0x24: u32 N (e.g. 4096; arbitrary N supported via rem_n clamp)
; +0x28: u32 K (multiple of 64, e.g. 4096)
; +0x2C: u32 A_exp_stride (0 for gate/up_proj, M*K*2=65536 for down_proj)
; +0x30: u32 W_exp_stride (N*K*2 = 33554432 bytes/expert)
; +0x34: u32 _pad0
; +0x38: u64 _pad1
;
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = num_slots * ((N + 127) / 128) * 128
; (e.g. num_slots=16 or 32, N=4096 -> num_slots * 32 * 128)
; lds_bytes = 55296 (54 KiB -> 5 WGs/CU = 20 waves/CU in 320 KiB LDS)
; vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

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
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; W (rem_n x 128 B -> LDS)
    R4_S_ADD_CO_U32      34, 34, 51                 ; W_ptr_lo += 128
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

    ; Preload W[sub=0, kh=0] into B-Bank 0 (v[16:23])
    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16

    ; Issue A[kh=1] into A-Bank 1 (v[48:55]) in parallel with kh=0 WMMAs!
    R4_GLOBAL_LOAD_B128  48, 3, 6, 0
    R4_GLOBAL_LOAD_B128  52, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    ; Prefetch W[sub=1, kh=0] into B-Bank 1 (v[24:31])
    R4_DS_LOAD_B128      24, 6, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 16)

    ; Wait for A[kh=0] (2 global loads left) and W[sub=0, kh=0] (2 DS loads left)
    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 8, 16, 32

    ; Prefetch W[sub=0, kh=1] into B-Bank 0 (v[16:23])
    R4_DS_LOAD_B128      16, 6, 64
    R4_DS_LOAD_B128      20, 6, 80

    ; Consume W[sub=1, kh=0]
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 40, 8, 24, 40

    ; Prefetch W[sub=1, kh=1] into B-Bank 1 (v[24:31])
    R4_DS_LOAD_B128      24, 6, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 80)

    ; Wait for A[kh=1] (0 global loads left) and W[sub=0, kh=1] (2 DS loads left)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 32, 48, 16, 32

    ; Wait for W[sub=1, kh=1] (0 DS loads left -> stage LDS now 100% free!)
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 40, 48, 24, 40
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 64, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (workgroup id)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=C, s[6:7]=A, s[8:9]=W, s[10:11]=local_ids
    R4_S_LOAD_B256       12, 0, 32                  ; s12=M, s13=N, s14=K, s15=A_stride, s16=W_stride, s17..19=pad
    R4_S_WAIT_KMCNT      0

    ; wg_tiles_n = (N + 127) >> 7
    R4_S_MOV_B32_LIT     18, (N_TILE - 1)
    R4_S_ADD_CO_U32      18, 13, 18
    R4_S_LSHR_B32        18, 18, R_IMM(N_TILE_SHIFT) ; s18 = wg_tiles_n

    ; Decompose tgid -> (slot = s19, wg_n = s20)
    R4_S_MOV_B32         19, R_IMM(0)               ; s19 = slot = 0
    R4_S_MOV_B32         20, 2                      ; s20 = rem = tgid
.div_lp:
    R4_S_CMP_LT_U32      20, 18
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      20, 20, 18
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Guard slot < 32
    R4_S_CMP_LT_U32      19, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Load e_local = local_ids[slot] (s32)
    R4_S_LSHL_B32        21, 19, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B32        21, 10, 0                  ; s21 = e_local
    R4_S_WAIT_KMCNT      0

    ; Active-expert early exit if e_local < 0
    R4_S_LSHR_B32        22, 21, R_IMM(31)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; Wave & lane decomposition from v0 = tid (0..127)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3, uniform per wave)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15 (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31 (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4 (0..1)

    ; Per-wave column base: n_base = wg_n * 128 + wave_id * 32
    ; Barrier-free kernel -> OOB waves exit immediately!
    R4_S_LSHL_B32        20, 20, R_IMM(N_TILE_SHIFT) ; s20 = wg_n_base = wg_n * 128
    R4_S_LSHL_B32        22, 29, R_IMM(WAVE_ROW_SHIFT) ; s22 = wave_id * 32
    R4_S_ADD_CO_U32      22, 20, 22                 ; s22 = n_base
    R4_S_CMP_LT_U32      22, 13
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    ; rem_n = min(32, N - n_base) in s30 (1..32, guarantees zero OOB W reads)
    R4_S_SUB_CO_U32      30, 13, 22                 ; s30 = N - n_base
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Advance C_ptr += slot * M * N * 4
    R4_S_MUL_I32         25, 12, 13
    R4_S_LSHL_B32        25, 25, R_IMM(2)
    R4_S_MUL_I32         25, 25, 19
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr += slot * A_exp_stride
    R4_S_MUL_I32         25, 19, 15
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Row stride in bytes: d_row_bytes = K * 2 (BF16)
    R4_S_LSHL_B32        24, 14, R_IMM(1)           ; s24 = d_row_bytes = K * 2

    ; Advance W_ptr += e_local * W_exp_stride + n_base * d_row_bytes
    R4_S_MUL_I32         25, 21, 16
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_MUL_I32         25, 22, 24
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Per-Wave 3-Stage LDS Base Addresses: s[48:50] = stage_base[0..2]
    R4_S_MOV_B32_LIT     51, WAVE_LDS_BYTES
    R4_S_MUL_I32         48, 29, 51                 ; s48 = stage_base[0]
    R4_S_MOV_B32_LIT     51, B_STAGE_BYTES
    R4_S_ADD_CO_U32      49, 48, 51                 ; s49 = stage_base[1]
    R4_S_ADD_CO_U32      50, 49, 51                 ; s50 = stage_base[2]

    ; Build GFX1250 2D TDM Descriptor for W_bf16: D0_B = s[32:35], D1_B = s[40:47]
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
    R4_S_MOV_B32         45, 24                     ; stride = K * 2 bytes
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; Per-lane A gmem offset (L1-broadcast, m clamped to M-1) and W LDS offset
    R4_S_SUB_CO_U32      51, 12, R_IMM(1)           ; s51 = M - 1
    R4_V_MOV_B32_E32     5, 51
    R4_V_CMP_LT_U32_E32  51, 1                      ; vcc = (M - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5            ; v5 = clamped m_local

    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(5), 24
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
    ; 3-Stage TDM Async DMA K-Loop (n_ktiles = K >> 6, 1 op/stage, ZERO barriers)
    ; ========================================================================
    R4_S_LSHR_B32        23, 14, R_IMM(6)           ; s23 = n_ktiles = K / 64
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
    ; Store 2 x (16x16) F32 tiles to C_base[slot, row, col]
    ; GFX1250 Wave32 16x16 layout: col = n_base + 16*sub + lane_row,
    ; row = 8*lane_half + i
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = row0 = 8 * lane_half
    R4_S_LSHL_B32        36, 13, R_IMM(2)           ; s36 = N * 4 (1-row byte stride)

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 22, 1           ; v11 = col = n_base + lane_row
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11   ; v11 = col += 16
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)         ; v12 = row = row0
        R4_V_MUL_LO_U32      13, R_VSRC(12), 13     ; v13 = row0 * N
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11     ; v13 = row0 * N + col
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13       ; v13 = byte offset of C[row0, col]

        R4_V_CMP_GT_U32_E32  13, 11                 ; vcc = (N > col)
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  12, 12             ; vcc = (M > row)
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_GLOBAL_STORE_B32  13, (32 + 8 * _s + _i), 4, 0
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
    R4_S_ENDPGM
