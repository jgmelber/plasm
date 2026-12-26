; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_bf16_dn_bf16_tdm.asm
; GFX1250 TDM Async DMA 4-Wave N_TILE=128 Barrier-Free Grouped MoE BF16
; WMMA Kernel with Direct RNE BF16 Output & Active-Token Masking (L0 & L61)
;
; Drop-in ABI-compatible upgrade to k_moe_grouped_bf16_n128_tdm.asm:
; - Kernarg +0x34 (_pad0 in k_moe_grouped_bf16_n128_tdm):
; bit 31 (0x80000000): 0 = F32 output (f32[num_slots, M, N])
; 1 = RNE BF16 output (bf16[num_slots, M, N])
; bits [30:0] : w_table_off (0 = store all M rows; non-zero = byte
; offset from local_ids to compact_w f32[num_slots, M]
; to skip dead token rows with w == 0 in epilogue)
; - Already supported by k_lamport_moe_finalize_8gpu_b128 via bit 31 of num_slots
; - zero R4_S_BARRIER anywhere in the kernel
;
; Kernarg (64B — 100% ABI-compatible with k_moe_grouped_bf16_n128_tdm.asm):
; +0x00: u64 C_base (f32 or bf16[num_slots, M, N] per +0x34 bit 31)
; +0x08: u64 A_base (bf16[M, K] or bf16[num_slots, M, K])
; +0x10: u64 W_base (bf16[E_local, N, K])
; +0x18: u64 local_ids (i32[num_slots]; < 0 -> early exit)
; +0x20: u32 M (1..16, e.g. B=1, B=8, B=16)
; +0x24: u32 N (e.g. 4096; arbitrary N supported via rem_n clamp)
; +0x28: u32 K (multiple of 64, e.g. 4096)
; +0x2C: u32 A_exp_stride (0 for shared input, M*K*2 for down_proj)
; +0x30: u32 W_exp_stride (N*K*2 = 33554432 bytes/expert)
; +0x34: u32 flags_w_off (bit 31 = BF16 output; bits [30:0] = w_table_off)
; +0x38: u64 _pad1
;
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = num_slots * ((N + 127) / 128) * 128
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

; GFX1250 16-bit global store (VFLAT op=0x19: 0xEE064000)
%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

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

; Consume 1 K_TILE=64 BF16 stage %1 from LDS (A[kh=0] already in flight in A-Bank 0)
; Double-buffers A[kh=1] into A-Bank 1 (v[48:55]) during kh=0 WMMAs.
; Accumulators: sub0 = v[32:39], sub1 = v[40:47].
%macro CONSUME_TDM_STAGE 1 ; stage_idx
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4          ; v6 = stage_base + v_B_lds_base

    ; Preload W[sub=0, kh=0] into B-Bank 0 (v[16:23])
    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16

    ; Issue A[kh=1] into A-Bank 1 (v[48:55]) in parallel with kh=0 WMMAs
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

    ; Wait for W[sub=1, kh=1] (0 DS loads left -> stage LDS now 100% free)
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
    R4_S_LOAD_B256       12, 0, 32                  ; s12=M, s13=N, s14=K, s15=A_stride, s16=W_stride, s17=flags_w_off
    R4_S_WAIT_KMCNT      0

    ; Extract bit 31 (bf16_out) -> s3, and bits [30:0] (w_table_off) -> s17
    R4_S_LSHR_B32        3, 17, R_IMM(31)           ; s3 = 1 iff BF16 output
    R4_S_MOV_B32_LIT     18, 0x7FFFFFFF
    R4_S_AND_B32         17, 17, 18                 ; s17 = w_table_off (bits [30:0])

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

    ; Load e_local = local_ids[slot] (s21)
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

    ; Build active-token bitmask in s10 (bit r = 1 iff row r is active).
    ; If w_table_off (s17) == 0, s10 = 0xFFFFFFFF (all rows active).
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_act_mask
    R4_S_MOV_B32_LIT     10, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.load_act_mask:
    R4_S_SUB_CO_U32      32, 12, R_IMM(1)           ; M - 1
    R4_S_LSHL_B32        32, 32, R_IMM(2)           ; (M - 1) * 4
    R4_S_MUL_I32         32, 32, 19                 ; slot * (M - 1) * 4
    R4_S_ADD_CO_U32      32, 32, 17                 ; w_table_off + slot * (M - 1) * 4
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B256       32, 10, 0                  ; s[32:39] = w_table[slot, 0..7]
    R4_S_CMP_GE_U32      12, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_wait_lo
    R4_S_LOAD_B256       48, 10, 32                 ; s[48:55] = w_table[slot, 8..15]
.act_wait_lo:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     10, 0xFFFFFF00             ; bits 8..31 = 1 (active for M <= 8)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32         42, R_IMM(1)
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (32 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          10, 10, 42
.act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      12, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_mask_done
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         10, 10, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (40 + _b), 40          ; s[48..55]
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          10, 10, 42
.act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.act_mask_done:

    ; Wave & lane decomposition from v0 = tid (0..127)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id (0..3, uniform per wave)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15 (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31 (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4 (0..1)

    ; Per-wave column base: n_base = wg_n * 128 + wave_id * 32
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

    ; Advance C_ptr += slot * M * N * (bf16_out ? 2 : 4)
    R4_S_MUL_I32         25, 12, 13
    R4_S_SUB_CO_U32      26, R_IMM(2), 3            ; s26 = 2 (F32) or 1 (BF16)
    R4_S_LSHL_B32        25, 25, 26                 ; M * N * elem_bytes
    R4_S_MUL_I32         25, 25, 19                 ; slot * M * N * elem_bytes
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
    ; 3-Stage TDM Async DMA K-Loop (n_ktiles = K >> 6, 1 op/stage, zero barriers)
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
    ; Store 2 x (16x16) tiles to C_base[slot, row, col]
    ; s3 == 0 -> F32 output; s3 == 1 -> RNE BF16 output
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = row0 = 8 * lane_half
    R4_V_MOV_B32_E32     14, 10                     ; v14 = s10 = active-token bitmask
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ep_bf16

    ; --- F32 Epilogue ---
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
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14 ; v15 = act_mask >> row
            R4_V_AND_B32_E32     15, R_IMM(1), 15   ; v15 = (act_mask >> row) & 1
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15       ; vcc = is_active
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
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
    R4_S_BRANCH          .ep_done

.ep_bf16:
    ; --- Direct RNE BF16 Epilogue ---
    R4_S_LSHL_B32        36, 13, R_IMM(1)           ; s36 = N * 2 (BF16 row stride in bytes)
    R4_S_MOV_B32_LIT     39, 0x00007FFF             ; s39 = RNE rounding bias

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 22, 1
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)
        R4_V_MUL_LO_U32      13, R_VSRC(12), 13
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
        R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13       ; byte off = (row0 * N + col) * 2

        R4_V_CMP_GT_U32_E32  13, 11                 ; vcc = (N > col)
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_bf16_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  12, 12             ; vcc = (M > row)
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_bf16_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14 ; v15 = act_mask >> row
            R4_V_AND_B32_E32     15, R_IMM(1), 15   ; v15 = (act_mask >> row) & 1
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15       ; vcc = is_active
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_bf16_%[_s]_%[_i]
            ; RNE F32 -> BF16: (u + 0x7FFF + ((u >> 16) & 1)) >> 16
            R4_V_LSHRREV_B32_E32 15, R_IMM(16), (32 + 8 * _s + _i)
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_ADD_NC_U32_E32  (32 + 8 * _s + _i), 39, (32 + 8 * _s + _i)
            R4_V_ADD_NC_U32_E32  (32 + 8 * _s + _i), R_VSRC(15), (32 + 8 * _s + _i)
            R4_V_LSHRREV_B32_E32 (32 + 8 * _s + _i), R_IMM(16), (32 + 8 * _s + _i)
            G1250_GLOBAL_STORE_B16 13, (32 + 8 * _s + _i), 4, 0
.skip_st_bf16_%[_s]_%[_i]:
            R4_S_MOV_B32         S_EXEC_LO, 38
            R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
            R4_V_ADD_NC_U32_E32  13, 36, 13
            %assign _i _i + 1
        %endrep

.skip_sub_bf16_%[_s]:
        R4_S_MOV_B32         S_EXEC_LO, 37
        %assign _s _s + 1
    %endrep

.ep_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
