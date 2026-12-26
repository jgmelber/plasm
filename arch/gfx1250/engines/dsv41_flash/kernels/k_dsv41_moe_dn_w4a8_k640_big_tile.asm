; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_dsv41_moe_dn_w4a8_k640_big_tile.asm
; DeepSeek-V4.1-Flash TP4 Routed MoE Stage-2 (W4A8 Big-M, M > 96 / M=1024):
;   8-Wave Cooperative-LDS Down Projection (MXFP8 MID x 16xK128-Tiled MXFP4 W2)
;
; Architecture & Performance Design:
;   - Exact 176-byte Dsv41MoeDnArgs ABI & exact dn_pack_tp4 16xK128-tiled W2
;     layout matching k_dsv41_moe_dn_w4a8_k640_tile.bin (SHA 455ae1e33af5).
;   - Supports BOTH:
;       out_mode == 0 (DSV41_MOE_DN_OUT_PICK_F32)  : deterministic per-pick F32
;           store out[pick_indices[r] * H + col] (exact 0-bit-diff vs tile.bin)
;       out_mode == 2 (DSV41_MOE_DN_OUT_ATOMIC_F32): device-coherent F32 atomic
;           scatter out[tok_indices[r] * H + col] += acc (production M > 96)
;     Any other out_mode exits early uniformly before touching LDS or global mem.
;   - Workgroup geometry:
;       block_x = 256 (8 Wave32s per WG: wave_id = 0..7, lane_id = 0..31)
;       n_wgs_per_task = H >> 9 (= 10 for H = 5120)
;       grid_x = n_tasks_bound * 10 * 256 (10 WGs/task instead of 80 WGs/task!)
;       Each wave owns 64 output cols (4 x 16x16 WMMA tiles simultaneously):
;         n_base = n_grp * 512 + wave_id * 64  (10 * 512 = 5120 EXACT!)
;   - 8x reduction in MID global bandwidth & 8x fewer WGs dispatched:
;       All 256 threads cooperatively load ALL 5 K-steps of MID [16, 640] FP8
;       (640 x 16B = 10,240 B) + MID_scale [16, 20] UE8M0 (80 dwords = 320 B)
;       ONCE into bank-conflict-free padded LDS (stride 144 B/row -> 0/32 bank
;       conflicts on BOTH ds_store_b128 and WMMA ds_load_b128!):
;         * Rounds 0 & 1 (all 8 waves): 2x global_load_b128 -> ds_store_b128
;           (waves 0..3: ks=0,2; waves 4..7: ks=1,3)
;         * Round 2: waves 0..3 load ks=4 FP8 (1x global_load_b128 -> ds_store_b128);
;           waves 4..6 load ks=0..4 scales (1x global_load_b32 -> pre-apply
;           V_PERM_B32(0x03010200) ONCE -> ds_store_b32, 0/32 bank conflicts!).
;       ONE s_barrier_signal/wait syncs LDS (with W2 ks=0 loads already in flight!).
;   - Single-pass 4-subtile unrolled K=0..4 compute loop (96 VGPRs = 6 granules):
;       * Reads A(ks) from LDS ONCE per K-step and reuses across all 4 WMMAs!
;       * Overlaps W2(ks+1) sub0..sub3 prefetching across WMMA0..WMMA3 with
;         0 pointer advances & 0 XCNT waits in K-loop!
;       * Unmasked fast-path epilogue for full 16-token tasks (zero EXEC churn,
;         zero per-row XCNT waits), plus exact masked early-exit path for n_toks<16.
;
; Launch:
;   block_x = 256, grid_x = n_tasks_bound * (H / 512) * 256
;   lds_bytes = 12288, vgprs = 96 (6 x 16-VGPR granules), kernarg_size = 176
; ============================================================================

bits 64
%ifndef DSV41_MOE_CACHED
%define DSV41_MOE_CACHED 1
%endif
%include "dsv41_w4a8_isa.inc"
%include "dsv41_moe_abi.inc"

%define DN_BIG_LDS_BYTES        12288       ; 5*2304 (11520) FP8 + 6*64 (384) scale + 384 pad
%define DN_BIG_VGPR_COUNT       96          ; v0..v95 (6 x 16-VGPR granules)
%define DN_BIG_ROW_STRIDE       144         ; 128 B + 16 B bank-conflict-free pad
%define DN_BIG_STEP_BYTES       2304        ; 16 * 144 B per K-step in LDS
%define DN_BIG_SCALE_LDS_BASE   11520       ; 5 * 2304 B

; ============================================================================
; W2 16xK128-Tiled Load Macros (subtiles 0..3 -> v[32..63] + scales v[8..11])
; Each 16-row block has 5 K-steps: data tile = 1024 B (2 x 512 B planes),
; scale tile = 64 B. Base pointers s[36:47], s[64:67] & offsets v3, v4 are
; invariant across all 5 K-steps -> ZERO XCNT WAR & ZERO pointer adds!
; ============================================================================
%macro DN_BIG_LOAD_W2_SUB0 1 ; ks (0..4)
    G1250_GLOBAL_LOAD_B128_NT 32, 3, 36, ((%1) * 1024)
    G1250_GLOBAL_LOAD_B128_NT 36, 3, 36, ((%1) * 1024 + 512)
    G1250_GLOBAL_LOAD_B32_NT  8,  4, 38, ((%1) * 64)
%endmacro

%macro DN_BIG_LOAD_W2_SUB1 1 ; ks (0..4)
    G1250_GLOBAL_LOAD_B128_NT 40, 3, 40, ((%1) * 1024)
    G1250_GLOBAL_LOAD_B128_NT 44, 3, 40, ((%1) * 1024 + 512)
    G1250_GLOBAL_LOAD_B32_NT  9,  4, 42, ((%1) * 64)
%endmacro

%macro DN_BIG_LOAD_W2_SUB2 1 ; ks (0..4)
    G1250_GLOBAL_LOAD_B128_NT 48, 3, 44, ((%1) * 1024)
    G1250_GLOBAL_LOAD_B128_NT 52, 3, 44, ((%1) * 1024 + 512)
    G1250_GLOBAL_LOAD_B32_NT  10, 4, 46, ((%1) * 64)
%endmacro

%macro DN_BIG_LOAD_W2_SUB3 1 ; ks (0..4)
    G1250_GLOBAL_LOAD_B128_NT 56, 3, 64, ((%1) * 1024)
    G1250_GLOBAL_LOAD_B128_NT 60, 3, 64, ((%1) * 1024 + 512)
    G1250_GLOBAL_LOAD_B32_NT  11, 4, 66, ((%1) * 64)
%endmacro

; ============================================================================
; Unrolled K-Step Macro (ks = 0..4, do_prefetch = 1 for ks=0..3, 0 for ks=4)
; Entry invariant:
;   - B_s0..B_s3(ks) [12 loads] are in flight in FIFO order
;   - >= 4 VALUs elapsed since any prior WMMA -> A (v[16..31], v7) WAR-free
; ============================================================================
%macro DN_BIG_KSTEP 2 ; ks (0..4), do_prefetch (0 or 1)
    ; Load A(ks) [G0, G2, G1, G3] + pre-permuted sA(ks) from LDS (0 bank conflicts)
    DS_LOAD_B128         16, 5, ((%1) * DN_BIG_STEP_BYTES + 0)
    DS_LOAD_B128         20, 5, ((%1) * DN_BIG_STEP_BYTES + 64)
    DS_LOAD_B128         24, 5, ((%1) * DN_BIG_STEP_BYTES + 32)
    DS_LOAD_B128         28, 5, ((%1) * DN_BIG_STEP_BYTES + 96)
    R4_DS_LOAD_B32       7,  6, (DN_BIG_SCALE_LDS_BASE + (%1) * 64)

    ; Wait B_s0(ks) (B_s1..B_s3 = 9 loads left) & LDS A(ks)
    R4_S_WAIT_LOADCNT    9
    R4_S_WAIT_DSCNT      0
    R4_V_PERM_B32        8, R_VSRC(8), R_VSRC(8), 32
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 64, 16, 32, 64, 7, 8

    ; Wait B_s1(ks) (B_s2..B_s3 = 6 loads left)
    R4_S_WAIT_LOADCNT    6
    R4_V_PERM_B32        9, R_VSRC(9), R_VSRC(9), 32
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 72, 16, 40, 72, 7, 9

    ; Wait B_s2(ks) (B_s3 = 3 loads left)
    R4_S_WAIT_LOADCNT    3
    R4_V_PERM_B32        10, R_VSRC(10), R_VSRC(10), 32
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 80, 16, 48, 80, 7, 10

%if (%2) != 0
    ; 4 VALUs elapsed since WMMA0 (perm9, WMMA1, perm10, WMMA2) -> B_s0 WAR-free!
    DN_BIG_LOAD_W2_SUB0  ((%1) + 1)                 ; loadcnt = 6 (B_s3(ks)[3] + B_s0(ks+1)[3])
    R4_S_WAIT_LOADCNT    3                          ; B_s3(ks) ready, B_s0(ks+1)[3] in flight
%else
    R4_S_WAIT_LOADCNT    0                          ; final K-step: all W2 loads drained
%endif
    R4_V_PERM_B32        11, R_VSRC(11), R_VSRC(11), 32
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 88, 16, 56, 88, 7, 11

%if (%2) != 0
    ; 4 VALUs elapsed since WMMA1 (perm10, WMMA2, perm11, WMMA3) -> B_s1 WAR-free!
    DN_BIG_LOAD_W2_SUB1  ((%1) + 1)                 ; loadcnt = 6
    R4_V_NOP
    R4_V_NOP                                        ; 4 VALUs elapsed since WMMA2 -> B_s2 WAR-free!
    DN_BIG_LOAD_W2_SUB2  ((%1) + 1)                 ; loadcnt = 9
    R4_V_NOP
    R4_V_NOP                                        ; 4 VALUs elapsed since WMMA3 -> B_s3 & A WAR-free!
    DN_BIG_LOAD_W2_SUB3  ((%1) + 1)                 ; loadcnt = 12
%else
    ; Final K-step: 4 VALUs before epilogue reads Acc0..Acc3 (v[64..95])
    G1250_WMMA_WAIT_VALU_MIXED
%endif
%endmacro

; ============================================================================
; 256-Byte AMDHSA Kernel Descriptor
; ============================================================================
DSV41_GFX1250_KDESC DSV41_DN_KERNARG_SIZE, DN_BIG_LDS_BYTES, DN_BIG_VGPR_COUNT, _dn_big_code_start, _dn_big_code_end

_dn_big_code_start:
    ; LLVM 24 gfx1250 HSA kernel entry sequence (dedicated scratch pair s[80:81])
    G1250_ENTRY_PREFETCH_SE 80

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = task_id * n_wgs_per_task + n_grp

    ; Load base 96-byte Dsv41MoeDnArgs from s[0:1]
    R4_S_LOAD_B256       8,  0, 0x00                ; s[8:15]  = mid_fp8, mid_scale, w2_fp4, w2_scale
    R4_S_LOAD_B256       16, 0, 0x20                ; s[16:23] = task_list, out_ptr, n_tasks, H, I_local, mid_k_stride
    R4_S_LOAD_B128       24, 0, 0x40                ; s[24:27] = mid_s_stride, exp_w_stride, exp_s_stride, out_mode
    R4_S_LOAD_B128       28, 0, 0x50                ; s[28:31] = w2_row_bytes, w2_s_row_bytes, n_tasks_ptr (u64)
    G1250_S_WAIT_XCNT    0                          ; drain entry prefetch XCNT under SMEM latency
    R4_S_WAIT_KMCNT      0

    ; 8-Wave WG (block_x = 256): extract wave_id s3 = v0 >> 5 (0..7) & lane_id v0 = v0 & 31
    R4_V_READFIRSTLANE_B32 3, 0                     ; s3 = lane0's v0 (0, 32, ..., 224)
    R4_S_LSHR_B32        3, 3, R_IMM(5)             ; s3 = wave_id (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane_id (0..31)

    ; WG-uniform out_mode guard: ONLY Mode 0 (PICK_F32) or Mode 2 (ATOMIC_F32) allowed!
    R4_S_CMP_EQ_U32      27, R_IMM(DSV41_MOE_DN_OUT_PICK_F32)
    R4_S_CBRANCH_SCC1    .mode_ok
    R4_S_CMP_EQ_U32      27, R_IMM(DSV41_MOE_DN_OUT_ATOMIC_F32)
    R4_S_CBRANCH_SCC0    .early_exit
.mode_ok:

    ; Zero-host-sync device n_tasks override: if n_tasks_ptr != 0, load *n_tasks_ptr (SCOPE_DEV)
    G1250_S_CMP_EQ_U64_ZERO 30
    R4_S_CBRANCH_SCC1    .ntasks_ready
    G1250_S_LOAD_B32_DEV 20, 30, 0x0                ; s20 = *n_tasks_ptr (device-coherent L2)
    R4_S_WAIT_KMCNT      0
.ntasks_ready:
    ; Router overflow sentinel (0xFFFFFFFF) or zero tasks -> WG-uniform clean exit
    R4_S_CMP_EQ_U32      20, R_NEG(1)
    R4_S_CBRANCH_SCC1    .early_exit
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; n_wgs_per_task = H >> 9 (10 for H = 5120)
    R4_S_LSHR_B32        32, 21, R_IMM(9)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; Decompose tgid (s2) -> (task_id = s30, n_grp = s31): fast exact reciprocal for divisor 10
    R4_S_CMP_EQ_U32      32, R_IMM(10)
    R4_S_CBRANCH_SCC0    .div_general
    R4_S_MOV_B32_LIT     72, 0xCCCCCCCD             ; ceil(2^35 / 10): exact for ALL u32!
    G1250_S_MUL_HI_U32   30, 2, 72
    R4_S_LSHR_B32        30, 30, R_IMM(3)           ; s30 = tgid / 10
    R4_S_MUL_I32         72, 30, 32
    R4_S_SUB_CO_U32      31, 2, 72                  ; s31 = tgid % 10 (0..9)
    R4_S_BRANCH          .div_done
.div_general:
    R4_S_MOV_B32         30, R_IMM(0)
    R4_S_MOV_B32         31, 2
.div_lp:
    R4_S_CMP_LT_U32      31, 32
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      31, 31, 32
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; WG-uniform bounds check: task_id < actual_n_tasks (BEFORE any LDS/global access!)
    R4_S_CMP_LT_U32      30, 20
    R4_S_CBRANCH_SCC0    .early_exit

    ; Advance task_list ptr s[16:17] to &task_list[task_id] (stride = 208 B)
    R4_S_MOV_B32_LIT     72, DSV41_TASK_SIZE
    R4_S_MUL_I32         73, 30, 72
    G1250_S_MUL_HI_U32   74, 30, 72
    R4_S_ADD_CO_U32      16, 16, 73
    R4_S_ADD_CO_CI_U32   17, 17, 74

    ; Load task header into s[72:75] (expert_id, n_toks, slot_id, flags)
    R4_S_LOAD_B128       72, 16, DSV41_TASK_EXPERT_ID
    ; Load 16 output row indices into s[48:63]:
    ;   out_mode == 2 -> tok_indices (+0x10); out_mode == 0 -> pick_indices (+0x90)
    R4_S_CMP_EQ_U32      27, R_IMM(DSV41_MOE_DN_OUT_ATOMIC_F32)
    R4_S_CBRANCH_SCC1    .load_tok_ids
    G1250_S_LOAD_B512    48, 16, DSV41_TASK_PICK_INDICES
    R4_S_BRANCH          .hdr_wait
.load_tok_ids:
    G1250_S_LOAD_B512    48, 16, DSV41_TASK_TOK_INDICES
.hdr_wait:
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         33, 72                     ; s33 = expert_id
    R4_S_MOV_B32         34, 73                     ; s34 = n_toks (0..16)
    R4_S_MOV_B32         35, 74                     ; s35 = slot_id

    ; WG-uniform empty-task exit BEFORE any LDS/barrier
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; ========================================================================
    ; Stage A: Cooperative 8-Wave Load of ALL 16x640 MID + 16x20 MID_scale
    ; ========================================================================
    ; Lane decomposition: v1 = lane_row (0..15), v2 = lane_half (0..1)
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0

    ; Wave decomposition: s4 = sub_w = wave_id & 3 (0..3), s5 = k_half = wave_id >> 2 (0..1)
    R4_S_AND_B32         4, 3, R_IMM(3)
    R4_S_LSHR_B32        5, 3, R_IMM(2)

    ; Advance mid_fp8 (s[8:9]) and mid_scale (s[10:11]) to slot_id * 16 row 0
    R4_S_LSHL_B32        72, 35, R_IMM(4)           ; slot_id * 16
    R4_S_MUL_I32         73, 72, 23                 ; (slot_id * 16) * mid_k_stride
    G1250_S_MUL_HI_U32   74, 72, 23
    R4_S_ADD_CO_U32      8,  8,  73
    R4_S_ADD_CO_CI_U32   9,  9,  74

    R4_S_MUL_I32         73, 72, 24                 ; (slot_id * 16) * mid_s_stride
    G1250_S_MUL_HI_U32   74, 72, 24
    R4_S_ADD_CO_U32      10, 10, 73
    R4_S_ADD_CO_CI_U32   11, 11, 74

    ; Cooperative MID_fp8 addressing (all 8 waves):
    ;   load_row = sub_w * 4 + (lane_id >> 3)   (0..15)
    ;   col16    = (lane_id & 7) << 4           (0, 16, ..., 112)
    R4_S_SUB_CO_U32      72, 34, R_IMM(1)           ; s72 = n_toks - 1 (0..15)
    R4_S_LSHL_B32        73, 4,  R_IMM(2)           ; sub_w * 4
    R4_V_LSHRREV_B32_E32 28, R_IMM(3), 0            ; lane_id >> 3 (0..3)
    R4_V_ADD_NC_U32_E32  28, 73, 28                 ; v28 = load_row (0..15)
    ; Clamp row for safe in-bounds global load: v29 = min(load_row, n_toks - 1)
    R4_V_MOV_B32_E32     29, 72
    R4_V_CMP_LT_U32_E32  72, 28                     ; vcc = (n_toks - 1 < load_row)
    R4_V_CNDMASK_B32_E32 29, R_VSRC(28), 29         ; v29 = row_clamped
    R4_V_AND_B32_E32     30, R_IMM(7), 0            ; lane_id & 7
    R4_V_LSHLREV_B32_E32 30, R_IMM(4), 30           ; v30 = col16 (0..112)

    ; v13 = v_mid_g = row_clamped * mid_k_stride + k_half * 128 + col16
    R4_S_LSHL_B32        74, 5, R_IMM(7)            ; k_half * 128 (0 or 128)
    R4_V_MUL_LO_U32      13, R_VSRC(29), 23
    R4_V_ADD_NC_U32_E32  13, R_VSRC(13), 30
    R4_V_ADD_NC_U32_E32  13, 74, 13

    ; v14 = v_lds_st = k_half * 2304 + load_row * 144 + col16
    R4_S_MOV_B32_LIT     74, DN_BIG_ROW_STRIDE      ; 144
    R4_V_MUL_LO_U32      14, R_VSRC(28), 74
    R4_V_ADD_NC_U32_E32  14, R_VSRC(14), 30
    R4_S_MOV_B32_LIT     75, DN_BIG_STEP_BYTES      ; 2304
    R4_S_MUL_I32         75, 5, 75                  ; k_half * 2304 (0 or 2304)
    R4_V_ADD_NC_U32_E32  14, 75, 14

    ; Issue Rounds 0 & 1 of MID_fp8 global loads on ALL 8 waves:
    ;   Waves 0..3: ks=0 (off=0) & ks=2 (off=256)
    ;   Waves 4..7: ks=1 (off=0) & ks=3 (off=256)
    R4_GLOBAL_LOAD_B128  16, 13, 8, 0
    R4_GLOBAL_LOAD_B128  20, 13, 8, 256

    ; Round 2: Waves 0..3 load ks=4 FP8 (off=512); Waves 4..6 load ALL 80 scale dwords!
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC0    .mid_load_scales
    R4_GLOBAL_LOAD_B128  24, 13, 8, 512
    R4_S_BRANCH          .mid_loads_issued
.mid_load_scales:
    R4_S_CMP_LT_U32      3, R_IMM(7)
    R4_S_CBRANCH_SCC0    .mid_loads_issued          ; Wave 7 needs no Round 2 load!
    ; Waves 4..6: ks_raw = (wave_id - 4) * 2 + lane_half (0..5), row = lane_row (0..15)
    R4_V_MOV_B32_E32     29, 72                     ; n_toks - 1
    R4_V_CMP_LT_U32_E32  72, 1                      ; vcc = (n_toks - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 29, R_VSRC(1), 29          ; v29 = min(lane_row, n_toks - 1)
    R4_S_LSHL_B32        73, 4, R_IMM(1)            ; (wave_id - 4) * 2 == sub_w * 2 (0, 2, 4)
    R4_V_ADD_NC_U32_E32  30, 73, 2                  ; v30 = ks_raw (0..5)
    R4_V_MOV_B32_E32     31, R_IMM(4)
    R4_V_CMP_LT_U32_E32  R_IMM(4), 30               ; vcc = (4 < ks_raw)
    R4_V_CNDMASK_B32_E32 31, R_VSRC(30), 31         ; v31 = ks_clamped = min(ks_raw, 4)
    R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31           ; ks_clamped * 4
    R4_V_MUL_LO_U32      15, R_VSRC(29), 24         ; row_clamped * mid_s_stride
    R4_V_ADD_NC_U32_E32  15, R_VSRC(15), 31         ; v15 = v_sc_g
    ; v7 = v_sc_lds = ks_raw * 64 + lane_row * 4 (0/32 bank conflicts across all 32 lanes!)
    R4_V_LSHLREV_B32_E32 7,  R_IMM(6), 30           ; ks_raw * 64
    R4_V_LSHLREV_B32_E32 31, R_IMM(2), 1            ; lane_row * 4
    R4_V_ADD_NC_U32_E32  7,  R_VSRC(7), 31
    R4_GLOBAL_LOAD_B32   12, 15, 10, 0
.mid_loads_issued:

    ; --- Hide W2 pointer setup, LDS read offsets, & Acc zeroing under MID load latency! ---
    ; n_base (s69) = n_grp * 512 + wave_id * 64
    R4_S_LSHL_B32        69, 31, R_IMM(9)
    R4_S_LSHL_B32        72, 3,  R_IMM(6)
    R4_S_ADD_CO_U32      69, 69, 72

    ; w2_fp4 (s[12:13]) += expert_id * exp_w_stride + n_base * w2_row_bytes
    R4_S_MUL_I32         72, 33, 25
    G1250_S_MUL_HI_U32   73, 33, 25
    R4_S_MUL_I32         74, 69, 28
    R4_S_ADD_CO_U32      72, 72, 74
    R4_S_ADD_CO_CI_U32   73, 73, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 72
    R4_S_ADD_CO_CI_U32   13, 13, 73

    ; w2_scale (s[14:15]) += expert_id * exp_s_stride + n_base * w2_s_row_bytes
    R4_S_MUL_I32         72, 33, 26
    G1250_S_MUL_HI_U32   73, 33, 26
    R4_S_MUL_I32         74, 69, 29
    R4_S_ADD_CO_U32      72, 72, 74
    R4_S_ADD_CO_CI_U32   73, 73, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 72
    R4_S_ADD_CO_CI_U32   15, 15, 73

    ; Precompute all 4 subtile W2 base pointers:
    ;   sub0 = s[36:37]/s[38:39], sub1 = s[40:41]/s[42:43],
    ;   sub2 = s[44:45]/s[46:47], sub3 = s[64:65]/s[66:67]
    R4_S_LSHL_B32        70, 28, R_IMM(4)           ; s70 = 16 * w2_row_bytes (5120)
    R4_S_LSHL_B32        71, 29, R_IMM(4)           ; s71 = 16 * w2_s_row_bytes (320)
    R4_S_MOV_B32         36, 12
    R4_S_MOV_B32         37, 13
    R4_S_MOV_B32         38, 14
    R4_S_MOV_B32         39, 15
    R4_S_ADD_CO_U32      40, 36, 70
    R4_S_ADD_CO_CI_U32   41, 37, R_IMM(0)
    R4_S_ADD_CO_U32      42, 38, 71
    R4_S_ADD_CO_CI_U32   43, 39, R_IMM(0)
    R4_S_ADD_CO_U32      44, 40, 70
    R4_S_ADD_CO_CI_U32   45, 41, R_IMM(0)
    R4_S_ADD_CO_U32      46, 42, 71
    R4_S_ADD_CO_CI_U32   47, 43, R_IMM(0)
    R4_S_ADD_CO_U32      64, 44, 70
    R4_S_ADD_CO_CI_U32   65, 45, R_IMM(0)
    R4_S_ADD_CO_U32      66, 46, 71
    R4_S_ADD_CO_CI_U32   67, 47, R_IMM(0)

    ; Permanent K-loop lane offsets:
    ;   v3 = lane_id * 16 (tiled W2 FP4), v4 = lane_row * 4 (tiled W2 scale)
    ;   v5 = lane_row * 144 + lane_half * 16 (LDS A read), v6 = lane_row * 4 (LDS sA read)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 1
    R4_S_MOV_B32_LIT     74, DN_BIG_ROW_STRIDE      ; 144
    R4_V_MUL_LO_U32      5, R_VSRC(1), 74
    R4_V_LSHLREV_B32_E32 28, R_IMM(4), 2            ; lane_half * 16
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 28

    ; Scale-swap constant (reuses s32 after grid div)
    R4_S_MOV_B32_LIT     32, DSV41_WMMA_SCALE_PERM  ; 0x03010200

    ; Zero all 32 F32 accumulators (Acc0..Acc3 = v[64..95])
    %assign _r 64
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Wait for cooperative MID global loads & write ALL 5 K-steps + scales to LDS
    R4_S_WAIT_LOADCNT    0
    DS_STORE_B128        14, 16, 0
    DS_STORE_B128        14, 20, (2 * DN_BIG_STEP_BYTES)
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC0    .mid_store_scales
    DS_STORE_B128        14, 24, (4 * DN_BIG_STEP_BYTES)
    R4_S_BRANCH          .mid_stored
.mid_store_scales:
    R4_S_CMP_LT_U32      3, R_IMM(7)
    R4_S_CBRANCH_SCC0    .mid_stored
    R4_V_PERM_B32        12, R_VSRC(12), R_VSRC(12), 32 ; pre-permute sA ONCE in LDS!
    R4_DS_STORE_B32      7, 12, DN_BIG_SCALE_LDS_BASE
.mid_stored:

    ; Prefetch ALL 4 subtiles of W2(ks=0) BEFORE barrier so W2 latency overlaps LDS/barrier!
    DN_BIG_LOAD_W2_SUB0  0
    DN_BIG_LOAD_W2_SUB1  0
    DN_BIG_LOAD_W2_SUB2  0
    DN_BIG_LOAD_W2_SUB3  0

    ; Drain LDS writes & synchronize all 8 waves ONCE
    R4_S_WAIT_DSCNT      0
    G1250_S_BARRIER_SIGNAL -1
    G1250_S_BARRIER_WAIT   -1

    ; ========================================================================
    ; Stage B: Unrolled 5-Step K-Loop (K=640, 4 Subtiles = 64 Cols / Wave)
    ; ========================================================================
    DN_BIG_KSTEP         0, 1
    DN_BIG_KSTEP         1, 1
    DN_BIG_KSTEP         2, 1
    DN_BIG_KSTEP         3, 1
    DN_BIG_KSTEP         4, 0

    ; ========================================================================
    ; Stage C: Epilogue — 4 Subtiles (64 Cols / Wave)
    ;   out_mode == 0: direct global_store_b32 to out_ptr[pick_indices[r]*H + col]
    ;   out_mode == 2: global_atomic_add_f32 (SCOPE_DEV) to out_ptr[tok_indices[r]*H + col]
    ; ========================================================================
    R4_V_ADD_NC_U32_E32  12, 69, 1                  ; v12 = col0 = n_base + lane_row
    R4_V_LSHLREV_B32_E32 13, R_IMM(3), 2            ; v13 = tok0 = 8 * lane_half

    R4_S_CMP_EQ_U32      27, R_IMM(DSV41_MOE_DN_OUT_ATOMIC_F32)
    R4_S_CBRANCH_SCC1    .ep_mode2

    ; --- Mode 0: Deterministic per-pick F32 store ---
    R4_S_CMP_GE_U32      34, R_IMM(16)
    R4_S_CBRANCH_SCC0    .ep_m0_partial
    ; Mode 0 fast path (n_toks == 16): all 32 lanes active, 8 disjoint vaddrs, 0 XCNT stalls!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; vcc = (lane_half == 0)
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     15, (48 + _i)              ; pick[_i]
    R4_V_CNDMASK_B32_E32 15, (56 + _i), 15          ; pick[8+_i] if lh==1
    R4_V_MUL_LO_U32      (16 + _i), R_VSRC(15), 21  ; pick * H
    R4_V_ADD_NC_U32_E32  (16 + _i), R_VSRC(16 + _i), 12
    R4_V_LSHLREV_B32_E32 (16 + _i), R_IMM(2), (16 + _i)
    R4_GLOBAL_STORE_B32  (16 + _i), (64 + _i), 18, 0
    R4_GLOBAL_STORE_B32  (16 + _i), (72 + _i), 18, 64
    R4_GLOBAL_STORE_B32  (16 + _i), (80 + _i), 18, 128
    R4_GLOBAL_STORE_B32  (16 + _i), (88 + _i), 18, 192
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .dn_done

.ep_m0_partial:
    ; Mode 0 partial path (1 <= n_toks <= 15)
    %assign _i 0
    %rep 8
    %if _i > 0
    R4_S_CMP_LT_U32      R_IMM(_i), 34              ; _i < n_toks?
    R4_S_CBRANCH_SCC0    .dn_done
    %endif
    R4_V_ADD_NC_U32_E32  14, R_IMM(_i), 13          ; tok = 8*lh + _i
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_V_MOV_B32_E32     15, (48 + _i)
    R4_V_CNDMASK_B32_E32 15, (56 + _i), 15
    R4_V_CMP_GT_U32_E32  34, 14                     ; vcc = (n_toks > tok)
    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m0_skip_%[_i]
    R4_V_MUL_LO_U32      16, R_VSRC(15), 21
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 12
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_GLOBAL_STORE_B32  16, (64 + _i), 18, 0
    R4_GLOBAL_STORE_B32  16, (72 + _i), 18, 64
    R4_GLOBAL_STORE_B32  16, (80 + _i), 18, 128
    R4_GLOBAL_STORE_B32  16, (88 + _i), 18, 192
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v16/vdata/EXEC consumed
.m0_skip_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 68
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .dn_done

.ep_mode2:
    ; --- Mode 2: Device-coherent Atomic F32 scatter into out_ptr[tok * H + col] ---
    R4_S_CMP_GE_U32      34, R_IMM(16)
    R4_S_CBRANCH_SCC0    .ep_m2_partial
    ; Mode 2 fast path (n_toks == 16): all 32 lanes active, 8 disjoint vaddrs, 0 XCNT stalls!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; vcc = (lane_half == 0)
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     15, (48 + _i)              ; tok_indices[_i]
    R4_V_CNDMASK_B32_E32 15, (56 + _i), 15          ; tok_indices[8+_i] if lh==1
    R4_V_MUL_LO_U32      (16 + _i), R_VSRC(15), 21  ; tok * H
    R4_V_ADD_NC_U32_E32  (16 + _i), R_VSRC(16 + _i), 12
    R4_V_LSHLREV_B32_E32 (16 + _i), R_IMM(2), (16 + _i)
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV (16 + _i), (64 + _i), 18, 0
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV (16 + _i), (72 + _i), 18, 64
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV (16 + _i), (80 + _i), 18, 128
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV (16 + _i), (88 + _i), 18, 192
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .dn_done

.ep_m2_partial:
    ; Mode 2 partial path (1 <= n_toks <= 15)
    %assign _i 0
    %rep 8
    %if _i > 0
    R4_S_CMP_LT_U32      R_IMM(_i), 34              ; _i < n_toks?
    R4_S_CBRANCH_SCC0    .dn_done
    %endif
    R4_V_ADD_NC_U32_E32  14, R_IMM(_i), 13          ; tok = 8*lh + _i
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_V_MOV_B32_E32     15, (48 + _i)
    R4_V_CNDMASK_B32_E32 15, (56 + _i), 15
    R4_V_CMP_GT_U32_E32  34, 14                     ; vcc = (n_toks > tok)
    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m2_skip_%[_i]
    R4_V_MUL_LO_U32      16, R_VSRC(15), 21
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 12
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV 16, (64 + _i), 18, 0
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV 16, (72 + _i), 18, 64
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV 16, (80 + _i), 18, 128
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV 16, (88 + _i), 18, 192
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v16/vdata/EXEC consumed
.m2_skip_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 68
    %assign _i _i + 1
    %endrep

.dn_done:
    R4_S_WAIT_STORECNT   0
.early_exit:
    G1250_S_SENDMSG_DEALLOC_VGPRS
    R4_S_ENDPGM

_dn_big_code_end:
