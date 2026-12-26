; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_gemm_fp8_wmma_n128_tdm_sig.asm
; GFX1250 Native Hardware FP8 WMMA (v_wmma_f32_16x16x64_fp8_fp8) + 3-Stage
; TDM Async DMA Wide-Tile (N_TILE=128, K_TILE=128 FP8 = 128 B/row) Split-K
; GEMM Kernel (4-Wave/WG, 54 KiB LDS, 64 VGPRs, ZERO Barriers, ZERO Unpack!)
;
; Computes:
; partials[k_slice, row, col] = scale_B[col] * (A_fp8[row, K_slice] . B_fp8[col, K_slice])
;
; HBM4 weight bandwidth reduction + WMMA K-throughput vs BF16!
;
; Kernarg (64B):
; +0x00: u64 C_out (f32[split_k, M, N] partials; or f32[M, N] when split_k=1)
; +0x08: u64 A_fp8 (u8[M, K] OCP FP8 E4M3)
; +0x10: u64 B_fp8 (u8[N, K] OCP FP8 E4M3)
; +0x18: u32 M (1..inf)
; +0x1C: u32 N (1..inf, arbitrary N supported)
; +0x20: u32 K (multiple of 128 * split_k)
; +0x24: u32 split_k (power of 2: 1, 2, 4, 8, 16, ...)
; +0x28: u64 done_flag_ptr (optional bar=0 wave completion counter; 0 = disabled)
; +0x30: u64 scale_B (f32[N] per-row weight dequant scale)
; +0x38: u64 _pad
;
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = ((M + 15) / 16) * ((N + 127) / 128) * split_k * 128
; lds_bytes = 55296 (54 KiB -> 5 WGs/CU = 20 waves/CU in 320 KiB LDS)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV     0x00080000

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%define WAVES_PER_WG    4
%define ROWS_PER_WAVE   32
%define WAVE_ROW_SHIFT  5
%define N_TILE          128
%define N_TILE_SHIFT    7
%define VGPR_COUNT      64

%define B_LDS_ROW_STRIDE    144
%define B_SUBTILE_BYTES     (16 * B_LDS_ROW_STRIDE)             ; 2304 B
%define B_STAGE_BYTES       (ROWS_PER_WAVE * B_LDS_ROW_STRIDE)  ; 4608 B
%define WAVE_LDS_BYTES      (3 * B_STAGE_BYTES)                 ; 13824 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 55296 B

%define TDM_B_D1_DW0        0x07100000

; Issue 1 K_TILE=128 FP8 (128 B/row) TDM stage into stage %1 (0, 1, or 2)
%macro ISSUE_TDM_STAGE 1
    R4_S_MOV_B32         33, (48 + (%1))
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS
    R4_S_ADD_CO_U32      34, 34, 51
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
%endmacro

; Prefetch A[kh=0] (K=64 FP8 = 64 B/row) into A-Bank 0 (v[8:15]) BEFORE s_wait_tensorcnt
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  8,  3, 6, 0
    R4_GLOBAL_LOAD_B128  12, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
%endmacro

; Consume 1 K_TILE=128 FP8 stage %1 from LDS (2x K=64 native FP8 WMMAs per subtile!)
%macro CONSUME_TDM_STAGE 1
    R4_V_ADD_NC_U32_E32  6, (48 + (%1)), 4

    R4_DS_LOAD_B128      16, 6, 0
    R4_DS_LOAD_B128      20, 6, 16

    R4_GLOBAL_LOAD_B128  48, 3, 6, 0
    R4_GLOBAL_LOAD_B128  52, 3, 6, 16
    R4_S_ADD_CO_U32      6,  6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)

    R4_DS_LOAD_B128      24, 6, B_SUBTILE_BYTES
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 16)

    R4_S_WAIT_LOADCNT    2
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 32, 8, 16, 32

    R4_DS_LOAD_B128      16, 6, 64
    R4_DS_LOAD_B128      20, 6, 80

    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 40, 8, 24, 40

    R4_DS_LOAD_B128      24, 6, (B_SUBTILE_BYTES + 64)
    R4_DS_LOAD_B128      28, 6, (B_SUBTILE_BYTES + 80)

    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X64_FP8 32, 48, 16, 32

    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X64_FP8 40, 48, 24, 40
%endmacro

GFX1250_KERNEL_DESC 256, 64, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=C, s[6:7]=A_fp8, s[8:9]=B_fp8, s10=M, s11=N
    R4_S_LOAD_B64        12, 0, 32                  ; s12=K, s13=split_k
    R4_S_WAIT_KMCNT      0

    ; split_k_shift -> s26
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

    R4_S_MOV_B32_LIT     14, (N_TILE - 1)
    R4_S_ADD_CO_U32      14, 11, 14
    R4_S_LSHR_B32        14, 14, R_IMM(N_TILE_SHIFT)

    R4_S_MOV_B32         15, R_IMM(0)
.div_lp:
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      16, 16, 14
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    R4_S_LSHL_B32        17, 15, R_IMM(4)           ; s17 = m_base
    R4_S_LSHL_B32        20, 16, R_IMM(N_TILE_SHIFT) ; s20 = wg_n_base

    R4_S_CMP_LT_U32      17, 10
    R4_S_CBRANCH_SCC1    .m_ok
    R4_S_BRANCH          .sig_and_exit
.m_ok:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 29, 3                    ; s29 = wave_id
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half

    R4_S_LSHL_B32        18, 29, R_IMM(WAVE_ROW_SHIFT)
    R4_S_ADD_CO_U32      18, 20, 18                 ; s18 = n_base
    R4_S_CMP_LT_U32      18, 11
    R4_S_CBRANCH_SCC1    .nbase_ok
    R4_S_BRANCH          .sig_and_exit
.nbase_ok:

    R4_S_SUB_CO_U32      30, 11, 18
    R4_S_CMP_LT_U32      30, R_IMM(ROWS_PER_WAVE)
    R4_S_CBRANCH_SCC1    .remn_ok
    R4_S_MOV_B32         30, R_IMM(ROWS_PER_WAVE)
.remn_ok:

    ; Advance C_out to slice k_slice
    R4_S_MUL_I32         20, 10, 11
    R4_S_LSHL_B32        20, 20, R_IMM(2)
    R4_S_MUL_I32         20, 20, 28
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Row stride for BOTH A_fp8 and B_fp8 = K bytes (s12)!
    R4_S_LSHR_B32        23, 12, R_IMM(7)           ; K / 128
    R4_S_LSHR_B32        23, 23, 26                 ; s23 = n_ktiles per slice
    R4_S_MUL_I32         24, 28, 23                 ; k_start_tile
    R4_S_LSHL_B32        24, 24, R_IMM(7)           ; s24 = k_start_bytes = k_start_tile * 128

    ; Advance A_fp8 to (m_base, k_start)
    R4_S_MUL_I32         20, 17, 12
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance B_fp8 to (n_base, k_start)
    R4_S_MUL_I32         20, 18, 12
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

    ; 2D TDM Descriptor for B_fp8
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
    R4_S_MOV_B32         45, 12                     ; stride = K bytes
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; Per-lane A_fp8 gmem offset and B_fp8 LDS offset (32 B/lane for K=64 FP8!)
    R4_S_SUB_CO_U32      51, 10, 17
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_V_MOV_B32_E32     5, 51
    R4_V_CMP_LT_U32_E32  51, 1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(1), 5

    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(5), 12           ; m_local * K
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; v3 = A_fp8 byte offset

    R4_S_MOV_B32_LIT     51, B_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      4, R_VSRC(1), 51
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 7            ; v4 = lane_row * 144 + lane_half * 32

    R4_S_MOV_B32_LIT     51, 128

    %assign _r 32
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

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
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 1
    CONSUME_TDM_STAGE    0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 0
    CONSUME_TDM_STAGE    1

.k_done:
    R4_S_LOAD_B128       56, 0, 48                  ; s[56:57]=scale_B (f32[N]), s[58:59]=scale_A (f32[M] or 0)
    R4_S_WAIT_KMCNT      0

    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 2            ; v10 = 8 * lane_half
    R4_V_ADD_NC_U32_E32  10, 17, 10                 ; v10 = row0 = m_base + 8 * lane_half
    R4_S_LSHL_B32        36, 11, R_IMM(2)           ; s36 = N * 4
    R4_S_OR_B32          54, 58, 59                 ; s54 != 0 -> has scale_A

    ; Preload up to 8 per-row scale_A[row0 + 0..7] into v[16:23] (1.0f if scale_A == NULL)
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_scale_a
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_LIT     (16 + _i), 0x3F800000
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .scale_a_ready
.load_scale_a:
    ; Fast scalar S_LOAD_B256 path when M <= 8 (all c=1 DFlash2 B=8 GEMMs -> 0 vector loads, 0 branches!)
    R4_S_CMP_LT_U32      10, R_IMM(9)
    R4_S_CBRANCH_SCC0    .load_scale_a_vec
    R4_S_LOAD_B256       40, 58, 0
    R4_S_WAIT_KMCNT      0
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     (16 + _i), (40 + _i)
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .scale_a_ready
.load_scale_a_vec:
    R4_V_MOV_B32_E32     12, R_VSRC(10)             ; v12 = row = row0
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_LIT     (16 + _i), 0x3F800000
    R4_V_CMP_GT_U32_E32  10, 12                     ; vcc = (M > row)
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_sa_%[_i]
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
    R4_GLOBAL_LOAD_B32   (16 + _i), 14, 58, 0
.skip_sa_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_V_ADD_NC_U32_E32  12, R_IMM(1), 12
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
.scale_a_ready:

    %assign _s 0
    %rep 2
        %if _s == 0
            R4_V_ADD_NC_U32_E32 11, 18, 1
        %else
            R4_V_ADD_NC_U32_E32 11, R_IMM(16), 11
        %endif

        R4_V_MOV_B32_E32     12, R_VSRC(10)
        R4_V_MUL_LO_U32      13, R_VSRC(12), 11
        R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 11
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13

        R4_V_CMP_GT_U32_E32  11, 11
        R4_S_AND_SAVEEXEC_B32 37, S_VCC_LO
        R4_S_CBRANCH_EXECZ   .skip_sub_%[_s]

        R4_V_LSHLREV_B32_E32 14, R_IMM(2), 11
        R4_GLOBAL_LOAD_B32   15, 14, 56, 0          ; v15 = scale_B[col]
        R4_S_WAIT_LOADCNT    0

        %assign _i 0
        %rep 8
            R4_V_CMP_GT_U32_E32  10, 12
            R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
            R4_S_CBRANCH_EXECZ   .skip_st_%[_s]_%[_i]
            R4_V_MUL_F32_E32     14, R_VSRC(15), (16 + _i) ; scale_B[col] * scale_A[row]
            R4_V_MUL_F32_E32     (32 + 8 * _s + _i), R_VSRC(32 + 8 * _s + _i), 14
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
    R4_S_LOAD_B64        4, 0, 40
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
