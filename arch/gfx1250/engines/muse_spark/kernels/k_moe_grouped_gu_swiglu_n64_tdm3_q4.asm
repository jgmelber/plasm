; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_gu_swiglu_n64_tdm3_q4.asm
; GFX1250 TDM Async DMA 4-Wave N_TILE=64 3-Stage Ring Grouped MoE
; MXFP4 gate+up+SwiGLU + In-Epilogue OCP MXFP4 Quantization Kernel
; (4-Wave/WG, 16 cols/wave, 3-Stage TDM Ring in 57 KiB LDS, ZERO K-Loop Barriers!)
;
; Computes BOTH gate_proj AND up_proj AND in-register SiLU(gate) * up AND
; quantizes the result DIRECTLY to OCP MXFP4 (out_fp4 + out_scale e8m0, g=32)
; in a single PM4 dispatch for all active local routed experts (slot = 0..31):
; gate[slot, m, n] = A[m, :] * Wg[e_local, n, :]^T
; up [slot, m, n] = A[m, :] * Wu[e_local, n, :]^T
; out_fp4, out_scale = quant_mxfp4_g32(silu(gate) * up)
;
; Architecture (Stage 11b):
; - 4 Wave32s/WG (block_x = 128), N_TILE = 64 (16 cols/wave = 1x 16x16
; N-subtile/wave), K_TILE = 256 (2x K=128 WMMA halves/stage).
; - Doubles WG count vs N_TILE=128 (e.g. 6 active experts * 64 tiles = 384 WGs
; = 4 WGs/CU = 16 waves/CU on 96 CUs) to saturate HBM4 latency hiding on
; cold MoE weights.
; - Per-wave independent 3-stage GFX1250 TDM (tensor_load_to_lds) async DMA
; pipeline with 2-stage lookahead (s_wait_tensorcnt 8 in main loop) and
; ZERO K-loop barriers. Uses TH_LOAD_NT (0x10) so weights do not thrash L2.
; Per stage per wave (4864 B):
; +0 : Wg (16 rows x 144 B = 2304 B; 128 B data + 16 B HW pad)
; +2304 : Wu (16 rows x 144 B = 2304 B; 128 B data + 16 B HW pad)
; +4608 : Wgs (16 rows x 8 B = 128 B)
; +4736 : Wus (16 rows x 8 B = 128 B)
; 3 stages x 4864 B x 4 waves = 58,368 B (57 KiB -> 5 WGs/CU in 320 KiB LDS).
; - Double-buffered L1 A/As loads (v[10:17]/v9 and v[36:43]/v44, 64 VGPRs/wave):
; A[kh=0] loads in parallel with s_wait_tensorcnt, and A[kh=1] loads in
; parallel with kh=0 WMMAs.
; - Single-barrier epilogue (1 pass for all M = 1..16): stages all 16x64 F32
; SwiGLU outputs (4096 B) into LDS[0..4095] (reusing stage 0 LDS after
; K-loop drain), single R4_S_BARRIER, then all 4 waves quantize 2x g=32
; MXFP4 blocks in parallel (blk_half = wave_id & 1, row_start = wave_id >> 1,
; row stride = 2) with 5-step XOR ds_bpermute max-abs reduction, E8M0 +
; E2M1 quantization, nibble packing, and active-row masking.
;
; Kernarg (96B — identical ABI to k_moe_grouped_gu_swiglu_n128_tdm_q4.asm):
; +0x00: u64 out_fp4 (u8[num_slots, M, N/2] quantized act_out)
; +0x08: u64 out_scale (u8[num_slots, M, N/32] e8m0 scales)
; +0x10: u64 A_base (u8[M, K/2] shared expert input)
; +0x18: u64 As_base (u8[M, K/32] shared expert input scales)
; +0x20: u64 Wg_base (u8[E_local, N, K/2] gate weights)
; +0x28: u64 Wgs_base (u8[E_local, N, K/32] gate scales)
; +0x30: u64 Wu_base (u8[E_local, N, K/2] up weights)
; +0x38: u64 Wus_base (u8[E_local, N, K/32] up scales)
; +0x40: u64 local_ids (i32[num_slots]; < 0 -> early exit)
; +0x48: u32 M (1..16, e.g. B=1, B=8, B=16)
; +0x4C: u32 N (multiple of 64, e.g. 4096)
; +0x50: u32 K (multiple of 256, e.g. 4096)
; +0x54: u32 W_exp_stride (N * (K/2) bytes/expert)
; +0x58: u32 Ws_exp_stride (N * (K/32) bytes/expert)
; +0x5C: u32 w_table_off (0 = process all M rows; non-zero = byte offset
; from local_ids to compact_w f32[num_slots, M], e.g. 0x1000,
; to skip dead token rows with w==0 in epilogue)
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = num_slots * (N / 64) * 128
; lds_bytes = 58368 (57 KiB -> 5 WGs/CU = 20 waves/CU in 320 KiB LDS)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef TDM_FLAGS
%define TDM_FLAGS       TDM_FLAG_TH_NT
%endif

%define WAVES_PER_WG    4
%define SUBTILES        1               ; 16 cols/wave (1x 16x16 N-subtile)
%define ROWS_PER_WAVE   16
%define WAVE_ROW_SHIFT  4
%define N_TILE          64
%define N_TILE_SHIFT    6
%define VGPR_COUNT      64

; Per-stage LDS layout per wave (K_TILE=256, 16 rows/wave, Wg + Wu + Wgs + Wus):
; +0 : Wg (16 rows x 144 B = 2304 B; 128 B data + 16 B HW pad)
; +2304 : Wu (16 rows x 144 B = 2304 B; 128 B data + 16 B HW pad)
; +4608 : Wgs (16 rows x 8 B = 128 B)
; +4736 : Wus (16 rows x 8 B = 128 B)
; Total = 4864 B/stage -> 3 stages = 14592 B/wave -> 4 waves = 58368 B/WG (57 KiB)
%define W_LDS_ROW_STRIDE    144
%define W_STAGE_BYTES       (ROWS_PER_WAVE * W_LDS_ROW_STRIDE)  ; 2304 B
%define WS_STAGE_BYTES      (ROWS_PER_WAVE * 8)                 ; 128 B
%define W_U_OFF             W_STAGE_BYTES                       ; 2304 B
%define WS_G_OFF            (2 * W_STAGE_BYTES)                 ; 4608 B
%define WS_U_OFF            (WS_G_OFF + WS_STAGE_BYTES)         ; 4736 B
%define STAGE_BYTES         (WS_U_OFF + WS_STAGE_BYTES)         ; 4864 B
%define WAVE_LDS_BYTES      (3 * STAGE_BYTES)                   ; 14592 B
%define LDS_TOTAL_BYTES     (WAVES_PER_WG * WAVE_LDS_BYTES)     ; 58368 B

; TDM D1[0]: data_size=0 (u8), pad_en=1, interval=128B (enc=4), pad=16B (enc=3)
%define TDM_W_D1_DW0        0x07100000
%define TDM_WS_D1_DW0       0x00000000

; Verified via /opt/rocm/llvm/bin/llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250 --show-encoding:
; global_store_b8 vaddr, vdata, saddr offset:off -> dw0=0xEE060000|saddr, dw1=(vdata<<23), dw2=(off<<8)|vaddr
%macro G1250_GLOBAL_STORE_B8 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ============================================================================
; Helper Macros
; ============================================================================

; Split TDM issue macros for early reissue & split tensorcnt waits:
; Scale-L2 fix: Wg/Wu use TDM_FLAGS (TH_NT streaming), Wgs/Wus use TDM_FLAG_DEFAULT (L2-cached).
; s[68:70] = stage_base[0..2], s64 = W_U_OFF (2304), s65 = WS_G_OFF (4608),
; s66 = WS_U_OFF (4736), s67 = 128
; D0_Wg=s[32:35], D0_Wgs=s[36:39], D1_W=s[40:47], D1_Ws=s[48:55],
; D0_Wu=s[56:59], D0_Wus=s[60:63]
%macro ISSUE_TDM_WG 1 ; stage_idx
    R4_S_MOV_B32         33, (68 + (%1))            ; D0_Wg[1] = stage_base
    R4_S_ADD_CO_U32      37, (68 + (%1)), 65        ; D0_Wgs[1] = stage_base + 4608
    G1250_TENSOR_LOAD_TO_LDS 32, 40, TDM_FLAGS      ; Wg (16 x 128 B -> LDS, TH_NT)
    G1250_TENSOR_LOAD_TO_LDS 36, 48, TDM_FLAG_DEFAULT ; Wgs (16 x 8 B -> LDS, L2-cached)
    R4_S_ADD_CO_U32      34, 34, 67                 ; Wg_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      38, 38, R_IMM(8)           ; Wgs_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)
%endmacro

%macro ISSUE_TDM_WU 1 ; stage_idx
    R4_S_ADD_CO_U32      57, (68 + (%1)), 64        ; D0_Wu[1] = stage_base + 2304
    R4_S_ADD_CO_U32      61, (68 + (%1)), 66        ; D0_Wus[1] = stage_base + 4736
    G1250_TENSOR_LOAD_TO_LDS 56, 40, TDM_FLAGS      ; Wu (16 x 128 B -> LDS, TH_NT)
    G1250_TENSOR_LOAD_TO_LDS 60, 48, TDM_FLAG_DEFAULT ; Wus (16 x 8 B -> LDS, L2-cached)
    R4_S_ADD_CO_U32      58, 58, 67                 ; Wu_ptr_lo += 128
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_ADD_CO_U32      62, 62, R_IMM(8)           ; Wus_ptr_lo += 8
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)
%endmacro

%macro ISSUE_TDM_STAGE 1 ; stage_idx
    ISSUE_TDM_WG %1
    ISSUE_TDM_WU %1
%endmacro

; Issue A[kh=0] + As[kh=0] into A-Bank 0 (v[10:17], v9) BEFORE s_wait_tensorcnt
%macro PREFETCH_A_KH0 0
    R4_GLOBAL_LOAD_B128  10, 3, 8,  0
    R4_GLOBAL_LOAD_B128  14, 3, 8,  16
    R4_GLOBAL_LOAD_B32   9,  4, 10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

; Consume 1 K_TILE=256 stage %1 from LDS with split Wg/Wu wait (%2 = wu_wait_cnt)
; and early next-stage TDM reissue (%3 = 1 to reissue stage %1 early before last 2 WMMAs!).
; Double-buffers A[kh=1] into A-Bank 1 (v[36:43], v44) during kh=0 WMMAs.
; Accumulators: gate=v[48:55], up=v[56:63] (16 cols/wave = 1x 16x16 subtile).
%macro CONSUME_TDM_STAGE 3 ; stage_idx, wu_wait_cnt, reissue_flag
    R4_V_ADD_NC_U32_E32  7, (68 + (%1)), 5          ; v7 = stage_base + v_W_lds_base
    R4_V_ADD_NC_U32_E32  8, (68 + (%1)), 6          ; v8 = stage_base + v_Ws_lds_base

    ; Preload Wg[kh=0] into W-Bank 0 (v[18:25], v34) while Wu is still arriving!
    R4_DS_LOAD_B128      18, 7, 0
    R4_DS_LOAD_B128      22, 7, 16
    R4_DS_LOAD_B32       34, 8, WS_G_OFF

    ; Issue A[kh=1] + As[kh=1] into A-Bank 1 (v[36:43], v44) in parallel with kh=0!
    R4_GLOBAL_LOAD_B128  36, 3, 8,  0
    R4_GLOBAL_LOAD_B128  40, 3, 8,  16
    R4_GLOBAL_LOAD_B32   44, 4, 10, 0
    R4_S_ADD_CO_U32      8,  8,  R_IMM(64)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Wait for Wu+Wus of this stage before issuing Wu DS_LOADs!
    G1250_S_WAIT_TENSORCNT (%2)

    ; Prefetch Wu[kh=0] into W-Bank 1 (v[26:33], v35)
    R4_DS_LOAD_B128      26, 7, W_U_OFF
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 16)
    R4_DS_LOAD_B32       35, 8, WS_U_OFF

    ; Wait for A[kh=0] (3 global loads left) and Wg[kh=0] (3 DS loads left)
    R4_S_WAIT_LOADCNT    3
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 10, 18, 48, 9, 34

    ; Prefetch Wg[kh=1] into W-Bank 0 (v[18:25], v34)
    R4_DS_LOAD_B128      18, 7, 64
    R4_DS_LOAD_B128      22, 7, 80
    R4_DS_LOAD_B32       34, 8, (WS_G_OFF + 4)

    ; Consume Wu[kh=0]
    R4_S_WAIT_DSCNT      3
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 10, 26, 56, 9, 35

    ; Prefetch Wu[kh=1] into W-Bank 1 (v[26:33], v35)
    R4_DS_LOAD_B128      26, 7, (W_U_OFF + 64)
    R4_DS_LOAD_B128      30, 7, (W_U_OFF + 80)
    R4_DS_LOAD_B32       35, 8, (WS_U_OFF + 4)

    ; Wait for A[kh=1] (0 global loads left) and Wg[kh=1] (3 DS loads left):
    ; after S_WAIT_DSCNT 3, Wg+Wgs in stage %1 are 100% FREE!
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_DSCNT      3
%if (%3) != 0
    ISSUE_TDM_WG         %1
%endif
    R4_V_PERM_B32        44, R_VSRC(44), R_VSRC(44), 28
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 48, 36, 18, 48, 44, 34

    ; Consume Wu[kh=1] (0 DS loads left -> Wu+Wus in stage %1 are 100% FREE!)
    R4_S_WAIT_DSCNT      0
%if (%3) != 0
    ISSUE_TDM_WU         %1
%endif
    R4_V_PERM_B32        35, R_VSRC(35), R_VSRC(35), 28
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 56, 36, 26, 56, 44, 35
%endmacro

; ============================================================================
; Kernel Descriptor & Entry
; ============================================================================
GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_fp4, s[6:7]=out_scale, s[8:9]=A, s[10:11]=As
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Wg, s[14:15]=Wgs, s[16:17]=Wu, s[18:19]=Wus
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=local_ids, s22=M, s23=N, s24=K, s25=W_stride, s26=Ws_stride, s27=w_table_off
    R4_S_WAIT_KMCNT      0

    ; wg_tiles_n = N >> N_TILE_SHIFT (N / 64)
    R4_S_LSHR_B32        28, 23, R_IMM(N_TILE_SHIFT) ; s28 = wg_tiles_n

    ; Decompose tgid -> (slot = s29, wg_n = s30)
    R4_S_MOV_B32         29, R_IMM(0)               ; s29 = slot = 0
    R4_S_MOV_B32         30, 2                      ; s30 = rem = tgid
.div_lp:
    R4_S_CMP_LT_U32      30, 28
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      30, 30, 28
    R4_S_ADD_CO_U32      29, 29, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Guard slot < 32 (WG-uniform)
    R4_S_CMP_LT_U32      29, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Load e_local = local_ids[slot] (s31)
    R4_S_LSHL_B32        31, 29, R_IMM(2)           ; s31 = slot * 4
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B32        31, 20, 0                  ; s31 = e_local
    R4_S_WAIT_KMCNT      0

    ; Active-expert early exit if e_local < 0 (WG-uniform)
    R4_S_LSHR_B32        28, 31, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; Build active-token bitmask in s20 (bit r = 1 iff row r is active).
    ; Backward-compatible: if w_table_off (s27) == 0, s20 = 0xFFFFFFFF (all rows active).
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_act_mask
    R4_S_MOV_B32_LIT     20, 0xFFFFFFFF
    R4_S_BRANCH          .act_mask_done
.load_act_mask:
    ; s[20:21] currently = local_ids + slot * 4.
    ; w_table[slot, 0..M-1] is at local_ids + w_table_off + slot * (M * 4)
    ; = s[20:21] + w_table_off + slot * ((M - 1) * 4).
    R4_S_SUB_CO_U32      32, 22, R_IMM(1)           ; M - 1
    R4_S_LSHL_B32        32, 32, R_IMM(2)           ; (M - 1) * 4
    R4_S_MUL_I32         32, 32, 29                 ; slot * (M - 1) * 4
    R4_S_ADD_CO_U32      32, 32, 27                 ; w_table_off + slot * (M - 1) * 4
    R4_S_ADD_CO_U32      20, 20, 32
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B256       32, 20, 0                  ; s[32:39] = w_table[slot, 0..7]
    R4_S_CMP_GE_U32      22, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_wait_lo
    R4_S_LOAD_B256       48, 20, 32                 ; s[48:55] = w_table[slot, 8..15]
.act_wait_lo:
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     20, 0xFFFFFF00             ; bits 8..31 = 1 (active for M <= 8)
    R4_S_MOV_B32_LIT     40, 0x7FFFFFFF             ; abs mask (ignore -0.0f sign bit)
    R4_S_MOV_B32         42, R_IMM(1)               ; bit = 1 << _b
    %assign _b 0
    %rep 8
    R4_S_AND_B32         41, (32 + _b), 40
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          20, 20, 42
.act_skip_%[_b]:
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %assign _b _b + 1
    %endrep
    R4_S_CMP_GE_U32      22, R_IMM(9)               ; M > 8 ?
    R4_S_CBRANCH_SCC0    .act_mask_done
    ; M > 8: clear bits 8..15 and populate from s[48:55] (leaving bits 16..31 = 1)
    R4_S_MOV_B32_LIT     41, 0xFFFF00FF
    R4_S_AND_B32         20, 20, 41
    %assign _b 8
    %rep 8
    R4_S_AND_B32         41, (40 + _b), 40          ; s[48..55]
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .act_skip_%[_b]
    R4_S_OR_B32          20, 20, 42
.act_skip_%[_b]:
    %if _b < 15
    R4_S_LSHL_B32        42, 42, R_IMM(1)
    %endif
    %assign _b _b + 1
    %endrep
.act_mask_done:

    ; WG column base: wg_col = wg_n * 64; guard wg_col < N (WG-uniform for epilogue barrier!)
    R4_S_LSHL_B32        27, 30, R_IMM(N_TILE_SHIFT) ; s27 = wg_col = wg_n * 64
    R4_S_CMP_LT_U32      27, 23
    R4_S_CBRANCH_SCC1    .wgcol_ok
    R4_S_ENDPGM
.wgcol_ok:

    ; Wave & lane decomposition from v0 = tid (0..127)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 71, 3                    ; s71 = wave_id (0..3, saved for epilogue!)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15 (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31 (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4 (0..1)

    ; Advance out_fp4 += slot * M * (N/2) + wg_col / 2 (WG base for 2x g=32 blocks)
    R4_S_LSHR_B32        64, 23, R_IMM(1)           ; s64 = fp4_row_bytes = N / 2
    R4_S_MUL_I32         65, 22, 64                 ; M * (N / 2)
    R4_S_MUL_I32         65, 65, 29                 ; slot * M * (N / 2)
    R4_S_LSHR_B32        66, 27, R_IMM(1)           ; wg_col / 2 = wg_n * 32
    R4_S_ADD_CO_U32      4, 4, 65
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 66
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance out_scale += slot * M * (N/32) + wg_col / 32 (WG base for 2x scales)
    R4_S_LSHR_B32        65, 23, R_IMM(5)           ; s65 = sc_row_bytes = N / 32
    R4_S_MUL_I32         66, 22, 65                 ; M * (N / 32)
    R4_S_MUL_I32         66, 66, 29                 ; slot * M * (N / 32)
    R4_S_LSHR_B32        67, 27, R_IMM(5)           ; wg_col / 32 = wg_n * 2
    R4_S_ADD_CO_U32      6, 6, 66
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 67
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Per-wave column base: n_base = wg_col + wave_id * 16
    R4_S_LSHL_B32        32, 71, R_IMM(WAVE_ROW_SHIFT) ; s32 = wave_id * 16
    R4_S_ADD_CO_U32      27, 27, 32                 ; s27 = n_base

    ; Row strides for K: s30 = K/2, s29 = K/32
    R4_S_LSHR_B32        30, 24, R_IMM(1)           ; s30 = K / 2
    R4_S_LSHR_B32        29, 24, R_IMM(5)           ; s29 = K / 32

    ; Advance Wg_ptr & Wu_ptr by e_local * W_exp_stride + n_base * (K / 2)
    R4_S_MUL_I32         66, 31, 25
    R4_S_MUL_I32         67, 27, 30

    R4_S_ADD_CO_U32      12, 12, 66
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 67
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_ADD_CO_U32      16, 16, 66
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 67
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    ; Advance Wgs_ptr & Wus_ptr by e_local * Ws_exp_stride + n_base * (K / 32)
    R4_S_MUL_I32         66, 31, 26
    R4_S_MUL_I32         67, 27, 29

    R4_S_ADD_CO_U32      14, 14, 66
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 67
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_S_ADD_CO_U32      18, 18, 66
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 67
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    ; Save fp4_row_bytes (s25) and sc_row_bytes (s26) for epilogue
    R4_S_MOV_B32         25, 64                     ; s25 = fp4_row_bytes = N / 2
    R4_S_MOV_B32         26, 65                     ; s26 = sc_row_bytes = N / 32

    ; Per-Wave 3-Stage LDS Base Addresses: s[68:70] = stage_base[0..2]
    R4_S_MOV_B32_LIT     67, WAVE_LDS_BYTES
    R4_S_MUL_I32         68, 71, 67                 ; s68 = stage_base[0]
    R4_S_MOV_B32_LIT     67, STAGE_BYTES
    R4_S_ADD_CO_U32      69, 68, 67                 ; s69 = stage_base[1]
    R4_S_ADD_CO_U32      70, 69, 67                 ; s70 = stage_base[2]

    ; Build GFX1250 2D TDM Descriptors:
    ; D0_Wg=s[32:35], D0_Wgs=s[36:39], D1_W=s[40:47], D1_Ws=s[48:55],
    ; D0_Wu=s[56:59], D0_Wus=s[60:63]
    R4_S_MOV_B32_LIT     66, 0x01FFFFFF
    R4_S_MOV_B32_LIT     67, 0x80000000

    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         33, 68
    R4_S_MOV_B32         34, 12
    R4_S_AND_B32         35, 13, 66
    R4_S_OR_B32          35, 35, 67

    R4_S_MOV_B32         36, R_IMM(1)
    R4_S_MOV_B32         37, 68
    R4_S_MOV_B32         38, 14
    R4_S_AND_B32         39, 15, 66
    R4_S_OR_B32          39, 39, 67

    R4_S_MOV_B32         56, R_IMM(1)
    R4_S_MOV_B32         57, 68
    R4_S_MOV_B32         58, 16
    R4_S_AND_B32         59, 17, 66
    R4_S_OR_B32          59, 59, 67

    R4_S_MOV_B32         60, R_IMM(1)
    R4_S_MOV_B32         61, 68
    R4_S_MOV_B32         62, 18
    R4_S_AND_B32         63, 19, 66
    R4_S_OR_B32          63, 63, 67

    R4_S_MOV_B32_LIT     40, TDM_W_D1_DW0
    R4_S_MOV_B32_LIT     41, (128 << 16)
    R4_S_MOV_B32_LIT     42, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     43, (128 << 16)
    R4_S_MOV_B32_LIT     44, ROWS_PER_WAVE
    R4_S_MOV_B32         45, 30                     ; stride = K / 2
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    R4_S_MOV_B32_LIT     48, TDM_WS_D1_DW0
    R4_S_MOV_B32_LIT     49, (8 << 16)
    R4_S_MOV_B32_LIT     50, (ROWS_PER_WAVE << 16)
    R4_S_MOV_B32_LIT     51, (8 << 16)
    R4_S_MOV_B32_LIT     52, ROWS_PER_WAVE
    R4_S_MOV_B32         53, 29                     ; stride = K / 32
    R4_S_MOV_B32         54, R_IMM(0)
    R4_S_MOV_B32         55, R_IMM(0)

    ; Per-lane A/As gmem offsets & W/Ws LDS offsets
    R4_S_SUB_CO_U32      67, 22, R_IMM(1)           ; s67 = M - 1
    R4_V_MOV_B32_E32     9, 67
    R4_V_CMP_LT_U32_E32  67, 1                      ; vcc = (M - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(1), 9            ; v9 = clamped m_local

    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 2            ; v10 = lane_half * 32
    R4_V_MUL_LO_U32      3, R_VSRC(9), 30
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 10           ; v3 = A gmem byte offset
    R4_V_MUL_LO_U32      4, R_VSRC(9), 29           ; v4 = As gmem byte offset

    R4_S_MOV_B32_LIT     67, W_LDS_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(1), 67
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 10           ; v5 = lane_row * 144 + lane_half * 32
    R4_V_LSHLREV_B32_E32 6, R_IMM(3), 1             ; v6 = lane_row * 8

    ; Constants for K-loop
    R4_S_MOV_B32_LIT     64, W_U_OFF                ; 2304
    R4_S_MOV_B32_LIT     65, WS_G_OFF               ; 4608
    R4_S_MOV_B32_LIT     66, WS_U_OFF               ; 4736
    R4_S_MOV_B32_LIT     67, 128                    ; 128 B/stage ptr advance
    R4_S_MOV_B32_LIT     28, 0x03010200             ; V_PERM_B32 [blk0, blk2, blk1, blk3]

    ; Zero 16 F32 accumulators: gate=v[48:55], up=v[56:63]
    %assign _r 48
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; 3-Stage TDM Async DMA K-Loop (n_ktiles = K >> 8, K_TILE = 256, 4 ops/stage)
    ; Prologue issues Stages 0, 1, 2 (12 ops). Main loop waits s_wait_tensorcnt 10
    ; (Wg+Wgs ready) then 8 (Wu+Wus ready) and reissues Wg/Wu early inside CONSUME!
    ; ========================================================================
    R4_S_LSHR_B32        27, 24, R_IMM(8)           ; s27 = n_ktiles
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done

    R4_S_CMP_EQ_U32      27, R_IMM(1)
    R4_S_CBRANCH_SCC0    .k_ge2
    ISSUE_TDM_STAGE      0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_ge2:
    R4_S_CMP_EQ_U32      27, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_multi
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_STAGE    0, 4, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1, 0, 0
    R4_S_BRANCH          .k_done

.k_multi:
    ISSUE_TDM_STAGE      0
    ISSUE_TDM_STAGE      1
    ISSUE_TDM_STAGE      2
    R4_S_SUB_CO_U32      27, 27, R_IMM(3)

.k_lp3:
    R4_S_CMP_GE_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC0    .k_tail3

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    0, 8, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    1, 8, 1

    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    2, 8, 1

    R4_S_SUB_CO_U32      27, 27, R_IMM(3)
    R4_S_BRANCH          .k_lp3

.k_tail3:
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_tail3_0
    R4_S_CMP_EQ_U32      27, R_IMM(1)
    R4_S_CBRANCH_SCC1    .k_tail3_1

    ; rem == 2
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    0, 8, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    1, 8, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    2, 8, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_STAGE    0, 4, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    1, 0, 0
    R4_S_BRANCH          .k_done

.k_tail3_1:
    ; rem == 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    0, 8, 1
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    1, 8, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_STAGE    2, 4, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    0, 0, 0
    R4_S_BRANCH          .k_done

.k_tail3_0:
    ; rem == 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 10
    CONSUME_TDM_STAGE    0, 8, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 6
    CONSUME_TDM_STAGE    1, 4, 0
    PREFETCH_A_KH0
    G1250_S_WAIT_TENSORCNT 2
    CONSUME_TDM_STAGE    2, 0, 0

.k_done:
    ; ========================================================================
    ; In-Register SwiGLU:
    ; silu(v[48+i]) * v[56+i] -> v[48+i] (16 cols/wave)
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
    %assign _i _i + 1
    %endrep

    ; ========================================================================
    ; Two-Barrier OCP MXFP4 Quantization (g=32, 2 blocks/WG x M rows)
    ; Stage all 16x64 F32 SwiGLU outputs (4096 B) into LDS[0..4095]:
    ; row_stride = 64 * 4 = 256 B
    ; wave_id (s71) writes cols [wave_id*16 .. wave_id*16+15]
    ; lane_half (v2) writes rows [0..7] or [8..15]
    ; First R4_S_BARRIER ensures Wave 0 has finished all K-loop TDM/DS ops
    ; on LDS[0..4863] before Waves 1..3 stage into LDS[0..4095]!
    ; ========================================================================
    R4_S_LSHL_B32        64, 71, R_IMM(6)           ; s64 = wave_id * 64 (16 cols * 4 B)
    R4_V_LSHLREV_B32_E32 16, R_IMM(11), 2           ; v16 = lane_half * 2048 (8 rows * 256 B)
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 1            ; v17 = lane_row * 4
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  16, 64, 16                 ; v16 = lane_half*2048 + wave_id*64 + lane_row*4

    R4_S_BARRIER                                    ; wait for Wave 0 K-loop TDM/DS to finish LDS[0..4863]
    %assign _r 0
    %rep 8
    R4_DS_STORE_B32      16, (48 + _r), (_r * 256)
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; sync staged 16x64 F32 outputs across all 4 waves

    ; Distribute 2x g=32 blocks x M rows across all 4 waves:
    ; blk_half = wave_id & 1 (0: cols 0..31, 1: cols 32..63)
    ; row_start = wave_id >> 1 (0: even rows 0,2,4..; 1: odd rows 1,3,5..)
    R4_S_AND_B32         27, 71, R_IMM(1)           ; s27 = blk_half (0 or 1)
    R4_S_LSHR_B32        31, 71, R_IMM(1)           ; s31 = r = row_start (0 or 1)

    R4_V_AND_B32_E32     17, R_IMM(31), 0           ; v17 = lane_id (0..31)
    R4_S_LSHL_B32        64, 27, R_IMM(7)           ; s64 = blk_half * 128 (32 cols * 4 B)
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 17           ; v19 = lane_id * 4
    R4_V_ADD_NC_U32_E32  19, 64, 19                 ; v19 = blk_half*128 + lane_id*4

    R4_S_LSHL_B32        64, 27, R_IMM(4)           ; s64 = blk_half * 16 (fp4 block byte off)
    R4_V_LSHRREV_B32_E32 18, R_IMM(3), 17           ; v18 = lane_id >> 3 (0..3)
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18           ; v18 = (lane_id >> 3) * 4
    R4_V_ADD_NC_U32_E32  18, 64, 18                 ; v18 = blk_half*16 + (lane_id >> 3)*4

    R4_S_MOV_B32_LIT     29, 0x7FFFFFFF             ; s29 = abs mask
    R4_S_MOV_B32_LIT     30, 254                    ; s30 = 254

.ep_row_lp:
    R4_S_CMP_LT_U32      31, 22                     ; r < M ?
    R4_S_CBRANCH_SCC0    .done

    ; Active-token epilogue mask: skip dead row r if bit r of act_mask (s20) == 0
    R4_S_LSHR_B32        65, 20, 31
    R4_S_AND_B32         65, 65, R_IMM(1)
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ep_next_row

    R4_S_LSHL_B32        64, 31, R_IMM(8)           ; s64 = r * 256
    R4_V_ADD_NC_U32_E32  20, 64, 19                 ; v20 = r * 256 + blk_half*128 + lane_id*4
    R4_DS_LOAD_B32       3, 20, 0                   ; v3 = act[r, blk_half*32 + lane_id] (BCF!)
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     4, 29, 3                   ; v4 = abs(x)

    ; 5-step Wave32 XOR bpermute max-abs reduction across all 32 columns
    R4_V_XOR_B32_E32     7, R_IMM(1), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(2), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(4), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(8), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(16), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    ; OCP MXFP4 E8M0 shared exponent
    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(7), 10
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_SUB_NC_U32_E32  10, R_VSRC(10), 7

    R4_V_SUB_NC_U32_E32  11, 30, 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3

    R4_V_LSHRREV_B32_E32 5, R_IMM(28), 3
    R4_V_AND_B32_E32     5, R_IMM(8), 5
    R4_V_AND_B32_E32     4, 29, 3

    R4_V_MOV_B32_E32     6, R_IMM(0)

    R4_S_MOV_B32_LIT     65, 0x3E800000             ; 0.25f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3F400000             ; 0.75f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3FA00000             ; 1.25f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x3FE00000             ; 1.75f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(4)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40200000             ; 2.50f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(5)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40600000             ; 3.50f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(6)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     65, 0x40A00000             ; 5.00f
    R4_V_CMP_LT_F32_E32  65, 4
    R4_V_MOV_B32_E32     7, R_IMM(7)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_V_OR_B32_E32      6, R_VSRC(5), 6

    ; Pack 8 consecutive lanes' nibbles -> 1 u32 in lanes 0, 8, 16, 24
    R4_V_XOR_B32_E32     7, R_IMM(1), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    R4_V_XOR_B32_E32     7, R_IMM(2), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(8), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    R4_V_XOR_B32_E32     7, R_IMM(4), 17
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    ; Lanes 0, 8, 16, 24 store 16B packed FP4
    R4_V_AND_B32_E32     7, R_IMM(7), 17
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_fp4
    R4_S_MUL_I32         67, 31, 25                 ; r * fp4_row_bytes
    R4_V_ADD_NC_U32_E32  7, 67, 18                  ; r * (N/2) + blk_half*16 + (lane_id>>3)*4
    R4_GLOBAL_STORE_B32  7, 6, 4, 0
.ep_skip_fp4:
    R4_S_MOV_B32         S_EXEC_LO, 66

    ; Lane 0 stores 1B e8m0 scale
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 66, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_sc
    R4_S_MUL_I32         67, 31, 26                 ; r * sc_row_bytes
    R4_S_ADD_CO_U32      67, 67, 27                 ; r * (N/32) + blk_half
    R4_V_MOV_B32_E32     7, 67
    G1250_GLOBAL_STORE_B8 7, 10, 6, 0
.ep_skip_sc:
    R4_S_MOV_B32         S_EXEC_LO, 66

.ep_next_row:
    R4_S_ADD_CO_U32      31, 31, R_IMM(2)           ; r += 2 (even/odd split across waves)
    R4_S_BRANCH          .ep_row_lp

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
