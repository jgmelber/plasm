; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_bf16_gu_swiglu_tdm.asm
; GFX1250 TDM Async DMA 4-Wave N_TILE=128 Barrier-Free Fused Grouped MoE
; BF16 gate_proj + up_proj + In-Register SwiGLU -> RNE BF16 Output
; (Layer 0 & Layer 61)
;
; Computes BOTH BF16 gate_proj AND BF16 up_proj + in-register SiLU(gate) * up
; + direct RNE BF16 output in a SINGLE zero-S_BARRIER PM4 dispatch for all
; active local routed experts (slot = 0..num_slots-1):
; gate[slot, m, n] = A[slot, m, :] * Wg[e_local, n, :]^T
; up [slot, m, n] = A[slot, m, :] * Wu[e_local, n, :]^T
; out_bf16[slot, m, n] = rne_bf16(silu(gate) * up)
;
; Eliminates 3 dispatches per layer (up_proj, k_swiglu_muse, k_f32_to_bf16)
; + 2x barriers + 8 MiB HBM4 intermediate round-trip across L0 & L61!
;
; Architecture:
; - 4 Wave32s/WG (block_x = 128), N_TILE = 128 (32 cols/wave = 2x 16x16
; N-subtiles/wave), K_TILE = 64 BF16 (128 B/row = 2x K=32 BF16 WMMAs/stage).
; - Per-wave independent 2-stage GFX1250 TDM (tensor_load_to_lds) async DMA
; pipeline into gfx1250 320 KiB LDS with ZERO workgroup barriers in the
; entire kernel! 72 KiB LDS/WG -> 4 WGs/CU = 16 waves/CU (2x HBM4 MLP).
; - Split Wg/Wu tensorcnt waits + early next-stage TDM reissue overlap all
; HBM4 weight DMA latency with 8 BF16 WMMAs per stage.
; - Double-buffered L1 A_bf16 loads (v[8:15] and v[32:39], 80 VGPRs/wave).
; - Active-expert early exit (e_local < 0 -> R4_S_ENDPGM) + optional
; active-token bitmask (w_table_off != 0 skips dead token rows in epilogue).
; - Arbitrary N support via rem_n = min(32, N - n_base) TDM clamp.
;
; Kernarg (64B):
; +0x00: u64 out_bf16 (bf16[num_slots, M, N])
; +0x08: u64 A_base (bf16[M, K] or bf16[num_slots, M, K])
; +0x10: u64 Wg_base (bf16[E_local, N, K] gate weights)
; +0x18: u64 Wu_base (bf16[E_local, N, K] up weights)
; +0x20: u64 local_ids (i32[num_slots]; < 0 -> early exit)
; +0x28: u32 M (1..16, e.g. B=1, B=8, B=16)
; +0x2C: u32 N (e.g. 4096; arbitrary N supported)
; +0x30: u32 K (multiple of 64, e.g. 4096)
; +0x34: u32 A_exp_stride (0 for shared gate/up input)
; +0x38: u32 W_exp_stride (N * K * 2 = 33554432 bytes/expert)
; +0x3C: u32 w_table_off (0 = store all M rows; non-zero = byte offset
; from local_ids to compact_w f32[num_slots, M],
; e.g. 0x1000, to skip dead rows with w == 0)
;
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = num_slots * ((N + 127) / 128) * 128
; lds_bytes = 73728 (72 KiB -> 4 WGs/CU = 16 waves/CU in 320 KiB LDS)
; vgprs = 80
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
%define VGPR_COUNT      80

; Per-stage LDS layout per wave (2 stages, K_TILE=64 BF16 = 128 B/row):
; +0 : Wg (32 rows x 144 B = 4608 B; 128 B data + 16 B HW pad)
; +4608 : Wu (32 rows x 144 B = 4608 B; 128 B data + 16 B HW pad)
; Total = 9216 B/stage -> 2 stages = 18432 B/wave -> 4 waves = 73728 B/WG
%define W_LDS_ROW_STRIDE    144
%define W_SUBTILE_BYTES     (16 * W_LDS_ROW_STRIDE)             ; 2304 B
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 4608 B
%define W_U_OFF             W_STAGE_BYTES                       ; 4608 B
%define STAGE_BYTES         (2 * W_STAGE_BYTES)                 ; 9216 B
%define WAVE_LDS_BYTES      (2 * STAGE_BYTES)                   ; 18432 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 73728 B (72 KiB)

; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3)
%define TDM_W_D1_DW0        0x07100000

; GFX1250 16-bit global store (VFLAT op=0x19: 0xEE064000)
%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

; Split TDM issue macros for early reissue & split tensorcnt waits:
; D0_Wg = s[32:35], D0_Wu = s[36:39], D1_W = s[40:47],
; s[48:49] = stage_base[0..1], s50 = W_U_OFF (4608), s51 = 128
%macro ISSUE_TDM_WG 1 ; stage_idx (0 or 1)
    R4_S_MOV_B32         33, (48 + (%1))            ; D0_Wg[1] = stage_base
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; Wg (rem_n x 128 B -> LDS)
    R4_S_ADD_CO_U32      34, 34, 51                 ; Wg_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

%macro ISSUE_TDM_WU 1 ; stage_idx (0 or 1)
    R4_S_ADD_CO_U32      37, (48 + (%1)), 50        ; D0_Wu[1] = stage_base + 4608
    G1250_TENSOR_LOAD_TO_LDS 36, 40, TDM_FLAGS      ; Wu (rem_n x 128 B -> LDS)
    R4_S_ADD_CO_U32      38, 38, 51                 ; Wu_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    ISSUE_TDM_WG %1
    ISSUE_TDM_WU %1
%endmacro

; Issue A[kh=0] (K=32 BF16 = 64 B/row) into A-Bank 0 (v[8:15]) BEFORE s_wait_tensorcnt
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

; Consume 1 K_TILE=64 BF16 stage %1 from LDS with split Wg/Wu wait (%2 = wu_wait_cnt)
; and early next-stage TDM reissue (%3 = 1 to reissue stage %1 before final WMMAs).
; Accumulators: gate_sub0 = v[48:55], up_sub0 = v[56:63],
; gate_sub1 = v[64:71], up_sub1 = v[72:79].
%macro CONSUME_TDM_STAGE 3 ; stage_idx, wu_wait_cnt, reissue_flag
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4          ; v6 = stage_base + v_W_lds_base

    ; Preload Wg[sub=0, kh=0] into W-Bank 0 (v[16:23]) while Wu is still arriving!
    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16

    ; Issue A[kh=1] into A-Bank 1 (v[32:39]) in parallel with kh=0 WMMAs!
    R4_GLOBAL_LOAD_B128  32, 3, 6, 0
    R4_GLOBAL_LOAD_B128  36, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    ; Wait for Wu of this stage before issuing Wu DS_LOADs!
    G1250_S_WAIT_TENSORCNT (%2)

    ; Prefetch Wu[sub=0, kh=0] into W-Bank 1 (v[24:31])
    R4_DS_LOAD_B128      24, 6, W_U_OFF
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + 16)

    ; Wait for A[kh=0] (2 global loads left) and Wg[sub=0, kh=0] (2 DS loads left)
    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 48, 8, 16, 48

    ; Prefetch Wg[sub=1, kh=0] into W-Bank 0 (v[16:23])
    R4_DS_LOAD_B128      16, 6, W_SUBTILE_BYTES
    R4_DS_LOAD_B128      20, 6, (W_SUBTILE_BYTES + 16)

    ; Consume Wu[sub=0, kh=0]
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 56, 8, 24, 56

    ; Prefetch Wu[sub=1, kh=0] into W-Bank 1 (v[24:31])
    R4_DS_LOAD_B128      24, 6, (W_U_OFF + W_SUBTILE_BYTES)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + W_SUBTILE_BYTES + 16)

    ; Consume Wg[sub=1, kh=0]
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 64, 8, 16, 64

    ; Prefetch Wg[sub=0, kh=1] into W-Bank 0 (v[16:23])
    R4_DS_LOAD_B128      16, 6, 64
    R4_DS_LOAD_B128      20, 6, 80

    ; Consume Wu[sub=1, kh=0]
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 72, 8, 24, 72

    ; Prefetch Wu[sub=0, kh=1] into W-Bank 1 (v[24:31])
    R4_DS_LOAD_B128      24, 6, (W_U_OFF + 64)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + 80)

    ; Wait for A[kh=1] (0 global loads left) and Wg[sub=0, kh=1] (2 DS loads left)
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 48, 32, 16, 48

    ; Prefetch Wg[sub=1, kh=1] into W-Bank 0 (v[16:23])
    R4_DS_LOAD_B128      16, 6, (W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      20, 6, (W_SUBTILE_BYTES + 80)

    ; Consume Wu[sub=0, kh=1]
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 56, 32, 24, 56

    ; Prefetch Wu[sub=1, kh=1] into W-Bank 1 (v[24:31])
    R4_DS_LOAD_B128      24, 6, (W_U_OFF + W_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 6, (W_U_OFF + W_SUBTILE_BYTES + 80)

    ; Consume Wg[sub=1, kh=1]: after S_WAIT_DSCNT 2, Wg in stage %1 is 100% FREE!
    R4_S_WAIT_DSCNT      2
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    G1250_V_WMMA_F32_16X16X32_BF16 64, 32, 16, 64

    ; Consume Wu[sub=1, kh=1]: after S_WAIT_DSCNT 0, Wu in stage %1 is 100% FREE!
    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    G1250_V_WMMA_F32_16X16X32_BF16 72, 32, 24, 72
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 64, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (workgroup id)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_bf16, s[6:7]=A, s[8:9]=Wg, s[10:11]=Wu
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=local_ids, s14=M, s15=N, s16=K, s17=A_stride, s18=W_stride, s19=w_table_off
    R4_S_WAIT_KMCNT      0

    ; wg_tiles_n = (N + 127) >> 7
    R4_S_MOV_B32_LIT     20, (N_TILE - 1)
    R4_S_ADD_CO_U32      20, 15, 20
    R4_S_LSHR_B32        20, 20, R_IMM(N_TILE_SHIFT) ; s20 = wg_tiles_n

    ; Decompose tgid -> (slot = s21, wg_n = s22)
    R4_S_MOV_B32         21, R_IMM(0)               ; s21 = slot = 0
    R4_S_MOV_B32         22, 2                      ; s22 = rem = tgid
.div_lp:
    R4_S_CMP_LT_U32      22, 20
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      22, 22, 20
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Guard slot < 32
    R4_S_CMP_LT_U32      21, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Load e_local = local_ids[slot] (s23)
    R4_S_LSHL_B32        23, 21, R_IMM(2)           ; s23 = slot * 4
    R4_S_ADD_CO_U32      12, 12, 23
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        23, 12, 0                  ; s23 = e_local
    R4_S_WAIT_KMCNT      0

    ; Active-expert early exit if e_local < 0
    R4_S_LSHR_B32        25, 23, R_IMM(31)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; Build active-token bitmask in s12 (bit r = 1 iff row r is active).
    ; If w_table_off (s19) == 0, s12 = 0xFFFFFFFF (all rows active).
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_act_mask
    R4_S_MOV_B32_LIT     12, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.load_act_mask:
    ; s[12:13] currently = local_ids + slot * 4.
    ; w_table[slot, 0..M-1] is at s[12:13] + w_table_off + slot * ((M - 1) * 4)
    R4_S_SUB_CO_U32      32, 14, R_IMM(1)           ; M - 1
    R4_S_LSHL_B32        32, 32, R_IMM(2)           ; (M - 1) * 4
    R4_S_MUL_I32         32, 32, 21                 ; slot * (M - 1) * 4
    R4_S_ADD_CO_U32      32, 32, 19                 ; w_table_off + slot * (M - 1) * 4
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B256       32, 12, 0                  ; s[32:39] = w_table[slot, 0..7]
    R4_S_CMP_GE_U32      14, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_wait_lo
    R4_S_LOAD_B256       48, 12, 32                 ; s[48:55] = w_table[slot, 8..15]
.act_wait_lo:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     12, 0xFFFFFF00             ; bits 8..31 = 1 (active for M <= 8)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF             ; abs mask (ignore -0.0f sign bit)
    R4_S_MOV_B32         42, R_IMM(1)               ; bit = 1 << _b
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (32 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          12, 12, 42
.act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      14, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_mask_done
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         12, 12, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (40 + _b), 40          ; s[48..55]
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          12, 12, 42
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
    ; Barrier-free kernel -> OOB waves exit immediately!
    R4_S_LSHL_B32        22, 22, R_IMM(N_TILE_SHIFT) ; s22 = wg_n * 128
    R4_S_LSHL_B32        25, 29, R_IMM(WAVE_ROW_SHIFT) ; s25 = wave_id * 32
    R4_S_ADD_CO_U32      22, 22, 25                 ; s22 = n_base
    R4_S_CMP_LT_U32      22, 15
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_ENDPGM
.nbase_ok:

    ; rem_n = min(32, N - n_base) in s30 (1..32, guarantees zero OOB W reads)
    R4_S_SUB_CO_U32      30, 15, 22                 ; s30 = N - n_base
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Advance out_bf16 += slot * M * N * 2
    R4_S_MUL_I32         25, 14, 15
    R4_S_LSHL_B32        25, 25, R_IMM(1)           ; M * N * 2 (BF16)
    R4_S_MUL_I32         25, 25, 21                 ; slot * M * N * 2
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance A_ptr += slot * A_exp_stride
    R4_S_MUL_I32         25, 21, 17
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Row stride in bytes: d_row_bytes = K * 2 (BF16)
    R4_S_LSHL_B32        24, 16, R_IMM(1)           ; s24 = d_row_bytes = K * 2

    ; Advance Wg_ptr & Wu_ptr += e_local * W_exp_stride + n_base * d_row_bytes
    R4_S_MUL_I32         25, 23, 18                 ; e_local * W_exp_stride
    R4_S_MUL_I32         26, 22, 24                 ; n_base * K * 2

    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Per-Wave 2-Stage LDS Base Addresses: s[48:49] = stage_base[0..1]
    R4_S_MOV_B32_LIT     51, WAVE_LDS_BYTES
    R4_S_MUL_I32         48, 29, 51                 ; s48 = stage_base[0]
    R4_S_MOV_B32_LIT     51, STAGE_BYTES
    R4_S_ADD_CO_U32      49, 48, 51                 ; s49 = stage_base[1]

    ; Build GFX1250 2D TDM Descriptors:
    ; D0_Wg = s[32:35], D0_Wu = s[36:39], D1_W = s[40:47] (shared)
    R4_S_MOV_B32_LIT     50, 0x01FFFFFF
    R4_S_MOV_B32_LIT     51, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 48
    R4_S_MOV_B32         34, 8
    R4_S_AND_B32         35, 9, 50
    R4_S_OR_B32          35, 35, 51

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 48
    R4_S_MOV_B32         38, 10
    R4_S_AND_B32         39, 11, 50
    R4_S_OR_B32          39, 39, 51

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)            ; tensor_dim0 = 128 B (64 BF16)
    R4_S_LSHL_B32        42, 30, R_IMM(16)          ; tensor_dim1 = rem_n (1..32)
    R4_S_MOV_B32_LIT     43, (128 << 16)            ; tile_dim0 = 128 B
    R4_S_MOV_B32         44, 30                     ; tile_dim1 = rem_n (1..32)
    R4_S_MOV_B32         45, 24                     ; stride = K * 2 bytes
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; Per-lane A gmem offset (L1-broadcast, m clamped to M-1) and W LDS offset
    R4_S_SUB_CO_U32      51, 14, R_IMM(1)           ; s51 = M - 1
    R4_V_MOV_B32_E32     5, 51
    R4_V_CMP_LT_U32_E32  51, 1                      ; vcc = (M - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5            ; v5 = clamped m_local

    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(5), 24
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; v3 = A gmem byte offset

    R4_S_MOV_B32_LIT     51, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 51
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 7            ; v4 = lane_row * 144 + lane_half * 32

    R4_S_MOV_B32_LIT     50, W_U_OFF                ; s50 = 4608 B
    R4_S_MOV_B32_LIT     51, 128                    ; s51 = 128 B/stage TDM ptr advance

    ; Zero 32 F32 accumulators: v[48:79]
    ; gate_sub0 = v[48:55], up_sub0 = v[56:63], gate_sub1 = v[64:71], up_sub1 = v[72:79]
    %assign _r 48
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 2-Stage TDM Async DMA K-Loop (n_ktiles = K >> 6, 2 ops/stage, ZERO barriers)
    ; ========================================================================
    R4_S_LSHR_B32        23, 16, R_IMM(6)           ; s23 = n_ktiles = K / 64
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    R4_S_SUB_CO_U32      23, 23, R_IMM(2)

.k_lp2:
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail2

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    0, 2, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    1, 2, 1

    R4_S_SUB_CO_U32      23, 23, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail2:
    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail2_0

    ; rem == 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    0, 2, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    1, 2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_tail2_0:
    ; rem == 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 3
    CONSUME_TDM_STAGE    0, 2, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    1, 0, 0

.k_done:
    ; ========================================================================
    ; In-Register SwiGLU:
    ; sub0: silu(v[48+i]) * v[56+i] -> v[48+i] (cols 0..15)
    ; sub1: silu(v[64+i]) * v[72+i] -> v[64+i] (cols 16..31)
    ; ========================================================================
    R4_S_MOV_B32_LIT     28, 0xBFB8AA3B             ; s28 = -log2(e) = -1.44269504f
    %assign _i 0
    %rep 8
    R4_V_MUL_F32_E32     7, 28, (48 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(48 + _i), 7
    R4_V_MUL_F32_E32     (48 + _i), R_VSRC(7), (56 + _i)

    R4_V_MUL_F32_E32     7, 28, (64 + _i)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_RCP_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(64 + _i), 7
    R4_V_MUL_F32_E32     (64 + _i), R_VSRC(7), (72 + _i)
    %assign _i _i + 1
    %endrep

    ; ========================================================================
    ; Direct RNE BF16 Store to out_bf16[slot, row, col] via GLOBAL_STORE_B16
    ; col = n_base + 16*sub + lane_row, row = 8*lane_half + i
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = row0 = 8 * lane_half
    R4_V_MOV_B32_E32     14, 12                     ; v14 = s12 = active-token bitmask
    R4_S_LSHL_B32        36, 15, R_IMM(1)           ; s36 = N * 2 (BF16 row stride in bytes)
    R4_S_MOV_B32_LIT     39, 0x00007FFF             ; s39 = RNE rounding bias

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 22, 1           ; v11 = col = n_base + lane_row
            %assign _base_reg 48
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11   ; v11 = col += 16
            %assign _base_reg 64
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)         ; v12 = row = row0
        R4_V_MUL_LO_U32      13, R_VSRC(12), 15     ; v13 = row0 * N
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11     ; v13 = row0 * N + col
        R4_V_LSHLREV_B32_E32 13, R_IMM(1), 13       ; v13 = byte offset = (row0 * N + col) * 2

        R4_V_CMP_GT_U32_E32  15, 11                 ; vcc = (N > col)
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  14, 12             ; vcc = (M > row)
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_V_LSHRREV_B32_E32 15, R_VSRC(12), 14 ; v15 = act_mask >> row
            R4_V_AND_B32_E32     15, R_IMM(1), 15   ; v15 = (act_mask >> row) & 1
            R4_V_CMP_NE_U32_E32  R_IMM(0), 15       ; vcc = is_active
            R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            ; RNE F32 -> BF16: (u + 0x7FFF + ((u >> 16) & 1)) >> 16
            R4_V_LSHRREV_B32_E32 15, R_IMM(16), (_base_reg + _i)
            R4_V_AND_B32_E32     15, R_IMM(1), 15
            R4_V_ADD_NC_U32_E32  (_base_reg + _i), 39, (_base_reg + _i)
            R4_V_ADD_NC_U32_E32  (_base_reg + _i), R_VSRC(15), (_base_reg + _i)
            R4_V_LSHRREV_B32_E32 (_base_reg + _i), R_IMM(16), (_base_reg + _i)
            G1250_GLOBAL_STORE_B16 13, (_base_reg + _i), 4, 0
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
