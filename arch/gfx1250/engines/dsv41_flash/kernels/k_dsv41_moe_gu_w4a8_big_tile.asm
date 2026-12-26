; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; Requires W1 and W3 in the tile layout from layout.py, incompatible with row-major weights.
; k_dsv41_moe_gu_w4a8_big.asm
; DeepSeek-V4.1-Flash TP4 Routed MoE Stage-1 (W4A8 High-Throughput Big-Prefill):
;   Gate + Up (MXFP8 x MXFP4) + Clamped SwiGLU + Route Weight + BF16 + MXFP8 Quant
;
; Architecture & Performance Design (6-Wave N-Parallel Cooperative-LDS X Staging):
;   - Exact same 112-byte Dsv41MoeGuArgs ABI & bit-identical output as
;     k_dsv41_moe_gu_w4a8.bin (including DSV41_MOE_GU_FLAG_PAD_K640 and
;     device-coherent n_tasks_ptr override + 0 / 0xFFFFFFFF early exit).
;   - Workgroup geometry:
;       block_x = 192 (6 Wave32s per WG: wave_id = 0..5)
;       3 WGs per task for I_local = 576 (n_wgs_per_task = ceil(I_local / 192))
;       grid_x = n_tasks * n_wgs_per_task * 192 (= n_tasks * 576 for I_local=576)
;       Each wave owns 1 N-block of 32 output cols (= 1 full MXFP8 scale group):
;         ng = n_group * 6 + wave_id (3 * 6 = 18 = 576 / 32 EXACTLY!).
;   - 6x reduction in scattered X reads & 24x fewer X VMEM instructions:
;       Cooperative 192-thread load of X[16, 128] FP8 + X_scale[16, 4] per K-step:
;         * Waves 0..3 (128 threads): 1x global_load_b128 each (4 tokens/wave,
;           perfect 128B contiguous cache-line coalescing!) -> 1x ds_store_b128.
;         * Waves 4..5 (64 threads):  1x global_load_b32 each (rows 0..7 / 8..15),
;           pre-apply V_PERM_B32(0x03010200) ONCE -> 1x ds_store_b32.
;         * Every wave executes EXACTLY 1 X global load & 1 X DS store -> 100%
;           uniform loadcnt/dscnt across all 6 waves, ZERO EXEC masking in K-loop!
;   - Zero-bank-conflict double-buffered LDS X staging (2 * 2560 B = 5120 B):
;       Stage stride = 2560 B (0xA00):
;         +0..2303   : X_fp8 [16 rows x 144 B/row] (+16B pad -> 0 bank conflicts
;                      on BOTH cooperative ds_store_b128 and WMMA ds_load_b128!)
;         +2304..2367: pre-permuted X_scale [16 dwords] (Wave 4: 0..7, Wave 5: 8..15)
;         +2368..2559: harmless duplicate-lane pad for Wave 4 & Wave 5 (never read)
;       After K-loop + 1 final barrier, LDS is reused as 6 x 2048 B = 12288 B
;       wave-private SwiGLU/MXFP8 transpose buffers.
;   - Strict 96 VGPRs (6 x 16-VGPR granules; down from 160 VGPRs -> ~1.67x-2x
;     higher wave occupancy!) with overlapped B_s0/B_s1 + X(k+1) prefetching,
;     0 Category-0 WMMA hazards, 0 WMMA->VMEM/DS WAR hazards, 0 XCNT WAR hazards,
;     and 0 divergent barriers.
;
; Launch:
;   block_x = 192, grid_x = n_tasks * ceil(I_local / 192) * 192
;   lds_bytes = 12288, vgprs = 96 (6 x 16-VGPR granules), kernarg_size = 112
; ============================================================================

bits 64
%include "dsv41_w4a8_isa.inc"
%include "dsv41_moe_abi.inc"

%define GU_BIG_LDS_BYTES    12288       ; max(2*2560 X staging, 6*2048 epilogue)
%define GU_BIG_VGPR_COUNT   96          ; v0..v95 (6 x 16-VGPR granules)
%define GU_BIG_STAGE_BYTES  2560        ; 16*144 (2304) FP8 + 64 scale + 192 pad
%define GU_BIG_SCALE_OFF    2304        ; offset of 16x4B permuted X_scale in stage
%define GU_BIG_ROW_STRIDE   144         ; 128B + 16B bank-conflict-free pad

; ============================================================================
; VGPR Map (96 VGPRs: v0..v95)
;   v0         : lane_id (0..31)
;   v1         : v_xld_g    (global byte offset for cooperative X load)
;   v2         : v_xst_lds  (LDS byte offset for cooperative X store, stage 0)
;   v3         : v_b_off    (lane_id * 16)
;   v4         : v_bs_off   (lane_row * 4)
;   v5         : v_ard_lds  (lane_row * 144 + lane_half * 16, stage 0)
;   v6         : v_sard_lds (lane_row * 4, stage 0 scale base +2304)
;   v7         : v_sa       (pre-permuted A scale loaded from LDS)
;   v[8..11]   : v_xtmp[0..3] (cooperative X global load -> LDS store, Align2!)
;   v[12..27]  : v_a[0..15] (FP8 A loaded from LDS: G0, G2, G1, G3)
;   v[28..35]  : W1_s0      (8 VGPRs FP4)
;   v[36..43]  : W3_s0      (8 VGPRs FP4)
;   v[44..51]  : W1_s1      (8 VGPRs FP4)
;   v[52..59]  : W3_s1      (8 VGPRs FP4)
;   v60..v63   : sb_w1_s0, sb_w3_s0, sb_w1_s1, sb_w3_s1
;   v[64..71]  : acc_gate0  (8 F32)
;   v[72..79]  : acc_up0    (8 F32)
;   v[80..87]  : acc_gate1  (8 F32)
;   v[88..95]  : acc_up1    (8 F32)
; ============================================================================

; Issue cooperative X load (1 VMEM load on EVERY wave: waves 0..3 b128, waves 4..5 b32)
%macro GU_BIG_LOAD_X_NOADV 0
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%xld_sc
    R4_GLOBAL_LOAD_B128  8, 1, 8, 0                 ; waves 0..3: 16B FP8 into v[8..11]
    R4_S_BRANCH          %%xld_done
%%xld_sc:
    R4_GLOBAL_LOAD_B32   8, 1, 10, 0                ; waves 4..5: 4B UE8M0 into v8
%%xld_done:
%endmacro

; Store cooperative X into LDS stage (%1 = 0 or 1); waves 4..5 pre-permute scale!
%macro GU_BIG_STORE_X_LDS 1 ; stage_idx (0 or 1)
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC0    %%xst_sc
    DS_STORE_B128        2, 8, ((%1) * GU_BIG_STAGE_BYTES)
    R4_S_BRANCH          %%xst_done
%%xst_sc:
    R4_V_PERM_B32        8, R_VSRC(8), R_VSRC(8), 64 ; [s0,s1,s2,s3] -> [s0,s2,s1,s3] ONCE!
    R4_DS_STORE_B32      2, 8, ((%1) * GU_BIG_STAGE_BYTES)
%%xst_done:
%endmacro

; Issue 6 weight loads for subtile 0 (W1_s0 -> v[28..35]/v60, W3_s0 -> v[36..43]/v61)
%macro GU_BIG_LOAD_B_SUB0_NOADV 0
    G1250_GLOBAL_LOAD_B128_NT 28, 3, 12, 0          ; W1_s0 G0/G2
    G1250_GLOBAL_LOAD_B128_NT 32, 3, 12, 512        ; W1_s0 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  60, 4, 14, 0          ; W1_s0 scale
    G1250_GLOBAL_LOAD_B128_NT 36, 3, 16, 0          ; W3_s0 G0/G2
    G1250_GLOBAL_LOAD_B128_NT 40, 3, 16, 512        ; W3_s0 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  61, 4, 18, 0          ; W3_s0 scale
%endmacro

; Issue 6 weight loads for subtile 1 (W1_s1 -> v[44..51]/v62, W3_s1 -> v[52..59]/v63)
%macro GU_BIG_LOAD_B_SUB1_NOADV 0
    G1250_GLOBAL_LOAD_B128_NT 44, 3, 40, 0          ; W1_s1 G0/G2
    G1250_GLOBAL_LOAD_B128_NT 48, 3, 40, 512        ; W1_s1 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  62, 4, 42, 0          ; W1_s1 scale
    G1250_GLOBAL_LOAD_B128_NT 52, 3, 44, 0          ; W3_s1 G0/G2
    G1250_GLOBAL_LOAD_B128_NT 56, 3, 44, 512        ; W3_s1 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  63, 4, 46, 0          ; W3_s1 scale
%endmacro

; Drain XCNT and advance all global X/W pointers by 1 K-step (+128B X, +1024B W, +64B W scales)
%macro GU_BIG_ADV_PTRS 0
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: s[8:19], s[40:47] consumed
    R4_S_ADD_CO_U32      8,  8,  66                 ; x_fp8 += 128
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)           ; x_scale += 4
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 67                 ; w1_s0 += 1024
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, R_IMM(64)           ; w1s_s0 += 64
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 67                 ; w3_s0 += 1024
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(64)           ; w3s_s0 += 64
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, 67                 ; w1_s1 += 1024
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      42, 42, R_IMM(64)           ; w1s_s1 += 64
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_ADD_CO_U32      44, 44, 67                 ; w3_s1 += 1024
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, R_IMM(64)           ; w3s_s1 += 64
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
%endmacro

; Execute one full K=128 step consuming LDS[cur_stage] + prefetched B(k),
; while prefetching X(k+1) -> LDS[nxt_stage] and B(k+1) overlapped with WMMAs & barrier!
; Entry invariant:
;   - LDS[cur_stage] holds X(k) & pre-permuted X_scale(k) (synced by barrier)
;   - In-flight VMEM = [B_s0(k) (6), B_s1(k) (6)] = 12 loads on ALL 6 waves
;   - >= 4 VALUs elapsed since any prior WMMA -> v[12..27], v11 100% WAR-free
%macro GU_BIG_STEP 3 ; cur_stage, nxt_stage, do_prefetch
    ; 1. Load A(k) [G0, G2, G1, G3] + pre-permuted v_sa from LDS[cur_stage] (0 bank conflicts)
    DS_LOAD_B128         12, 5, ((%1) * GU_BIG_STAGE_BYTES + 0)
    DS_LOAD_B128         16, 5, ((%1) * GU_BIG_STAGE_BYTES + 64)
    DS_LOAD_B128         20, 5, ((%1) * GU_BIG_STAGE_BYTES + 32)
    DS_LOAD_B128         24, 5, ((%1) * GU_BIG_STAGE_BYTES + 96)
    R4_DS_LOAD_B32       7,  6, ((%1) * GU_BIG_STAGE_BYTES + GU_BIG_SCALE_OFF)

%if (%3) != 0
    ; 2. Issue cooperative X(k+1) load (1 load/wave -> loadcnt = 13 on ALL 6 waves)
    GU_BIG_LOAD_X_NOADV
    ; 3. Wait B_s0(k) (B_s1[6] + X_nxt[1] = 7 in flight) & LDS A(k)
    R4_S_WAIT_LOADCNT    7
%else
    ; 3. Wait B_s0(k) (B_s1[6] = 6 in flight) & LDS A(k)
    R4_S_WAIT_LOADCNT    6
%endif
    R4_S_WAIT_DSCNT      0

    ; 4. Permute B_s0 scales + WMMA 0 (gate0) & WMMA 1 (up0)
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 64
    R4_V_PERM_B32        61, R_VSRC(61), R_VSRC(61), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 64, 12, 28, 64, 7, 60
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 72, 12, 36, 72, 7, 61

    ; 5. Wait W1_s1(k), permute scale, WMMA 2 (gate1)
%if (%3) != 0
    R4_S_WAIT_LOADCNT    4                          ; W3_s1[3] + X_nxt[1] = 4 in flight
%else
    R4_S_WAIT_LOADCNT    3                          ; W3_s1[3] = 3 in flight
%endif
    R4_V_PERM_B32        62, R_VSRC(62), R_VSRC(62), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 80, 12, 44, 80, 7, 62

    ; 6. Wait W3_s1(k), permute scale, WMMA 3 (up1)
%if (%3) != 0
    R4_S_WAIT_LOADCNT    1                          ; X_nxt[1] = 1 in flight
%else
    R4_S_WAIT_LOADCNT    0                          ; all loads drained
%endif
    R4_V_PERM_B32        63, R_VSRC(63), R_VSRC(63), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 88, 12, 52, 88, 7, 63

%if (%3) != 0
    ; 7. 5 VALUs since WMMA 0 & 4 VALUs since WMMA 1 -> B_s0(v[28..43],v60..61) WAR-free!
    ;    Issue B_s0(k+1) immediately (loadcnt = 7: X_nxt[1] + B_s0_nxt[6])!
    GU_BIG_LOAD_B_SUB0_NOADV
    ;    4 VALUs after WMMA 3 -> B_s1(v[44..59],v62..63) & A(v[12..27],v11) WAR-free!
    G1250_WMMA_WAIT_VALU_MIXED
    ;    Issue B_s1(k+1) before LDS store & barrier (loadcnt = 13: X_nxt[1] + B_nxt[12])!
    GU_BIG_LOAD_B_SUB1_NOADV
    ; 8. Wait X(k+1) (B_nxt[12] stays in flight across ds_store, ptr adv, & barrier!)
    R4_S_WAIT_LOADCNT    12
    GU_BIG_STORE_X_LDS   %2
    GU_BIG_ADV_PTRS
    R4_S_WAIT_DSCNT      0
    G1250_S_BARRIER_SIGNAL -1
    G1250_S_BARRIER_WAIT   -1
%endif
%endmacro

; ============================================================================
; 256-Byte AMDHSA Kernel Descriptor
; ============================================================================
DSV41_GFX1250_KDESC DSV41_GU_KERNARG_SIZE, GU_BIG_LDS_BYTES, GU_BIG_VGPR_COUNT, _gu_big_code_start, _gu_big_code_end

_gu_big_code_start:
    ; LLVM 24 gfx1250 HSA kernel entry sequence (dedicated scratch pair s[80:81])
    G1250_ENTRY_PREFETCH_SE 80

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = task_id * n_wgs_per_task + n_group

    ; Load 112-byte Dsv41MoeGuArgs from s[0:1]
    R4_S_LOAD_B256       8,  0, 0x00                ; s[8:15]  = x_fp8, x_scale, w1_fp4, w1_scale
    R4_S_LOAD_B256       16, 0, 0x20                ; s[16:23] = w3_fp4, w3_scale, task_list, out_mid_fp8
    R4_S_LOAD_B256       24, 0, 0x40                ; s[24:31] = out_mid_scale, n_tasks, H, I_local, mid_k, mid_s, exp_w
    R4_S_LOAD_B128       32, 0, 0x60                ; s[32:35] = exp_s_stride, flags, n_tasks_ptr (u64)
    G1250_S_WAIT_XCNT    0                          ; drain entry prefetch XCNT under SMEM latency
    R4_S_WAIT_KMCNT      0

    ; 6-Wave WG (block_x = 192): extract wave_id s3 = v0 >> 5 (0..5) & mask v0 = lane_id (0..31)
    R4_V_READFIRSTLANE_B32 3, 0                     ; s3 = lane0's v0 (0, 32, 64, 96, 128, 160)
    R4_S_LSHR_B32        3, 3, R_IMM(5)             ; s3 = wave_id (0..5)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane_id (0..31)

    ; Zero-host-sync device n_tasks override: if n_tasks_ptr != 0, load *n_tasks_ptr (SCOPE_DEV)
    G1250_S_CMP_EQ_U64_ZERO 34
    R4_S_CBRANCH_SCC1    .ntasks_ready
    G1250_S_LOAD_B32_DEV 26, 34, 0x0                ; s26 = *n_tasks_ptr (device-coherent L2)
    R4_S_WAIT_KMCNT      0
.ntasks_ready:
    ; Router overflow sentinel (0xFFFFFFFF) or zero tasks -> WG-uniform clean exit
    R4_S_CMP_EQ_U32      26, R_NEG(1)
    R4_S_CBRANCH_SCC1    .early_exit
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; n_ngroups = I_local >> 5 (18 for I_local=576); H_pairs = H >> 8 (20 for H=5120)
    R4_S_LSHR_B32        36, 28, R_IMM(5)           ; s36 = n_ngroups
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit
    R4_S_LSHR_B32        65, 27, R_IMM(8)           ; s65 = H / 256
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; n_wgs_per_task = (n_ngroups + 5) / 6 = mul_hi(n_ngroups + 5, 0xAAAAAAAB) >> 2 (3 for I_local=576)
    R4_S_ADD_CO_U32      68, 36, R_IMM(5)
    R4_S_MOV_B32_LIT     69, 0xAAAAAAAB
    G1250_S_MUL_HI_U32   68, 68, 69
    R4_S_LSHR_B32        68, 68, R_IMM(2)           ; s68 = n_wgs_per_task

    ; Decompose tgid (s2) -> (task_id = s34, n_group = s35): fast reciprocal for divisor 3
    R4_S_CMP_EQ_U32      68, R_IMM(3)
    R4_S_CBRANCH_SCC0    .div_general
    G1250_S_MUL_HI_U32   34, 2, 69                  ; s69 == 0xAAAAAAAB
    R4_S_LSHR_B32        34, 34, R_IMM(1)           ; s34 = tgid / 3 (exact for all u32!)
    R4_S_MUL_I32         70, 34, 68
    R4_S_SUB_CO_U32      35, 2, 70                  ; s35 = tgid % 3 (0, 1, 2)
    R4_S_BRANCH          .div_done
.div_general:
    R4_S_MOV_B32         34, R_IMM(0)
    R4_S_MOV_B32         35, 2
.div_lp:
    R4_S_CMP_LT_U32      35, 68
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      35, 35, 68
    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; WG-uniform bounds check: task_id < n_tasks
    R4_S_CMP_LT_U32      34, 26
    R4_S_CBRANCH_SCC0    .early_exit

    ; Advance task_list ptr s[20:21] to &task_list[task_id] (stride = 208 bytes)
    R4_S_MOV_B32_LIT     68, DSV41_TASK_SIZE
    R4_S_MUL_I32         69, 34, 68
    G1250_S_MUL_HI_U32   70, 34, 68
    R4_S_ADD_CO_U32      20, 20, 69
    R4_S_ADD_CO_CI_U32   21, 21, 70

    ; Load task header into s[68:71] and all 16 routing weights into s[48:63]
    R4_S_LOAD_B128       68, 20, DSV41_TASK_EXPERT_ID
    G1250_S_LOAD_B512    48, 20, DSV41_TASK_TOK_WEIGHTS
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         37, 68                     ; s37 = expert_id
    R4_S_MOV_B32         38, 69                     ; s38 = n_toks (1..16)
    R4_S_MOV_B32         39, 70                     ; s39 = slot_id

    ; WG-uniform empty-task exit before any barrier
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; Per-wave N-block: ng = n_group * 6 + wave_id; guard ng >= n_ngroups without barrier divergence
    R4_S_MUL_I32         35, 35, R_IMM(6)
    R4_S_ADD_CO_U32      35, 35, 3                  ; s35 = ng (0..17 for I_local=576)
    R4_S_MOV_B32         4, R_IMM(0)                ; s4 = ng_oob (0 = in-bounds)
    R4_S_CMP_LT_U32      35, 36
    R4_S_CBRANCH_SCC1    .ng_in_bounds
    R4_S_MOV_B32         4, R_IMM(1)                ; s4 = 1 -> skip epilogue store after barriers
    R4_S_SUB_CO_U32      35, 36, R_IMM(1)           ; clamp ng for OOB-safe K-loop weight reads
.ng_in_bounds:

    ; Precompute common stride constants: s68 = H/2 (2560), s69 = H/32 (160), s70 = ng*32
    R4_S_LSHR_B32        68, 27, R_IMM(1)           ; s68 = H / 2
    R4_S_LSHR_B32        69, 27, R_IMM(5)           ; s69 = H / 32
    R4_S_LSHL_B32        70, 35, R_IMM(5)           ; s70 = ng * 32

    ; Temporary lane_row (v12) and lane_half (v13) for setup
    R4_V_AND_B32_E32     12, R_IMM(15), 0           ; v12 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 13, R_IMM(4), 0            ; v13 = lane_half (0..1)

    ; Per-lane WMMA B byte offsets: v3 (FP4 data), v4 (UE8M0 scale)
    ; Routed weights only. Each 16x128 tile has two planes of 32 lanes x 16 B.
    ; The 64 B of scales use logical row order, shared between wave halves.
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 12

    ; Per-lane WMMA A LDS read offsets (stage 0):
    ;   v5 = lane_row * 144 + lane_half * 16
    ;   v6 = lane_row * 4 (scale read uses offset +2304 / +4864)
    R4_S_MOV_B32_LIT     71, GU_BIG_ROW_STRIDE      ; 144
    R4_V_MUL_LO_U32      5, R_VSRC(12), 71          ; lane_row * 144
    R4_V_LSHLREV_B32_E32 14, R_IMM(4), 13           ; lane_half * 16
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 14           ; v5 = v_ard_lds
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 12            ; v6 = v_sard_lds = lane_row * 4

    ; Cooperative X load/store lane mapping (zero EXEC mask, 1 load & 1 DS store per wave!):
    ;   Waves 0..3: load_row = (s3 << 2) + (lane_id >> 3) [0..15], col16 = (lane_id & 7) << 4
    ;               v1 = tok_idx[load_row] * H + col16
    ;               v2 = load_row * 144 + col16
    ;   Waves 4..5: load_row = ((s3 - 4) << 3) + (lane_id & 7) [0..7 or 8..15]
    ;               v1 = tok_idx[load_row] * (H / 32)
    ;               v2 = (lane_id < 8 ? base_lo : base_hi) + lane_id * 4
    R4_S_CMP_LT_U32      3, R_IMM(4)
    R4_S_CBRANCH_SCC0    .setup_x_scale

    ; Waves 0..3 (FP8 data loaders)
    R4_S_LSHL_B32        72, 3, R_IMM(2)            ; s72 = wave_id * 4
    R4_V_LSHRREV_B32_E32 14, R_IMM(3), 0            ; lane_id >> 3 (0..3)
    R4_V_ADD_NC_U32_E32  14, 72, 14                 ; v14 = load_row (0..15)
    R4_V_AND_B32_E32     15, R_IMM(7), 0            ; lane_id & 7 (0..7)
    R4_V_LSHLREV_B32_E32 15, R_IMM(4), 15           ; v15 = col16 = (lane_id & 7) * 16
    ; v2 = load_row * 144 + col16 (s71 == 144)
    R4_V_MUL_LO_U32      2, R_VSRC(14), 71
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 15           ; v2 = v_xst_lds
    ; Load tok_idx = task.tok_indices[load_row] -> v1
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 14            ; load_row * 4
    R4_GLOBAL_LOAD_B32   1, 1, 20, DSV41_TASK_TOK_INDICES
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_LO_U32      1, R_VSRC(1), 27           ; tok_idx * H
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 15           ; v1 = v_xld_g
    R4_S_BRANCH          .setup_x_done

.setup_x_scale:
    ; Waves 4..5 (UE8M0 scale loaders)
    R4_S_SUB_CO_U32      72, 3, R_IMM(4)            ; 0 for wave 4, 1 for wave 5
    R4_S_LSHL_B32        73, 72, R_IMM(3)           ; 0 for wave 4, 8 for wave 5
    R4_V_AND_B32_E32     14, R_IMM(7), 0            ; lane_id & 7
    R4_V_ADD_NC_U32_E32  14, 73, 14                 ; v14 = load_row (0..7 or 8..15)
    ; Load tok_idx = task.tok_indices[load_row] -> v1
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 14            ; load_row * 4
    R4_GLOBAL_LOAD_B32   1, 1, 20, DSV41_TASK_TOK_INDICES
    ; Select disjoint 0-bank-conflict LDS base for wave 4 (2304 / 2432) vs wave 5 (2336 / 2336)
    R4_S_CMP_EQ_U32      72, R_IMM(0)
    R4_S_MOV_B32_LIT     73, 2304
    R4_S_MOV_B32_LIT     74, 2336
    G1250_S_CSELECT_B32  71, 73, 74                 ; s71 = (wave==4) ? 2304 : 2336 (for lane < 8)
    R4_S_MOV_B32_LIT     73, 2432
    G1250_S_CSELECT_B32  72, 73, 74                 ; s72 = (wave==4) ? 2432 : 2336 (for lane >= 8)
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; vcc = (lane_id < 8)
    R4_V_MOV_B32_E32     2, 71                      ; true:  s71
    R4_V_CNDMASK_B32_E32 2, 72, 2                   ; false: s72
    R4_V_LSHLREV_B32_E32 15, R_IMM(2), 0            ; lane_id * 4
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 15           ; v2 = v_xst_lds
    R4_S_WAIT_LOADCNT    0
    R4_V_MUL_LO_U32      1, R_VSRC(1), 69           ; v1 = tok_idx * (H / 32)
.setup_x_done:

    ; Compute 64-bit expert weight & scale offsets for this wave's ng (s35)
    ; w_off = expert_id * exp_w_stride + (ng * 32) * (H / 2)
    R4_S_MUL_I32         71, 37, 31
    G1250_S_MUL_HI_U32   72, 37, 31
    R4_S_MUL_I32         73, 70, 68
    R4_S_ADD_CO_U32      71, 71, 73
    R4_S_ADD_CO_CI_U32   72, 72, R_IMM(0)

    ; Advance w1_fp4 (s[12:13]) and w3_fp4 (s[16:17]) to subtile 0
    R4_S_ADD_CO_U32      12, 12, 71
    R4_S_ADD_CO_CI_U32   13, 13, 72
    R4_S_ADD_CO_U32      16, 16, 71
    R4_S_ADD_CO_CI_U32   17, 17, 72

    ; Subtile 1 pointers (+16 * (H / 2)) in s[40:41] (w1) and s[44:45] (w3)
    R4_S_LSHL_B32        73, 68, R_IMM(4)
    R4_S_ADD_CO_U32      40, 12, 73
    R4_S_ADD_CO_CI_U32   41, 13, R_IMM(0)
    R4_S_ADD_CO_U32      44, 16, 73
    R4_S_ADD_CO_CI_U32   45, 17, R_IMM(0)

    ; s_off = expert_id * exp_s_stride + (ng * 32) * (H / 32)
    R4_S_MUL_I32         71, 37, 32
    G1250_S_MUL_HI_U32   72, 37, 32
    R4_S_MUL_I32         73, 70, 69
    R4_S_ADD_CO_U32      71, 71, 73
    R4_S_ADD_CO_CI_U32   72, 72, R_IMM(0)

    ; Advance w1_scale (s[14:15]) and w3_scale (s[18:19]) to subtile 0
    R4_S_ADD_CO_U32      14, 14, 71
    R4_S_ADD_CO_CI_U32   15, 15, 72
    R4_S_ADD_CO_U32      18, 18, 71
    R4_S_ADD_CO_CI_U32   19, 19, 72

    ; Subtile 1 scale pointers (+16 * (H / 32)) in s[42:43] (w1s) and s[46:47] (w3s)
    R4_S_LSHL_B32        73, 69, R_IMM(4)
    R4_S_ADD_CO_U32      42, 14, 73
    R4_S_ADD_CO_CI_U32   43, 15, R_IMM(0)
    R4_S_ADD_CO_U32      46, 18, 73
    R4_S_ADD_CO_CI_U32   47, 19, R_IMM(0)

    ; Advance out_mid_fp8 (s[22:23]) and out_mid_scale (s[24:25]) to slot_id row 0, col ng*32
    R4_S_LSHL_B32        71, 39, R_IMM(4)           ; slot_id * 16
    R4_S_MUL_I32         72, 71, 29                 ; (slot_id * 16) * mid_k_stride
    G1250_S_MUL_HI_U32   73, 71, 29
    R4_S_ADD_CO_U32      72, 72, 70                 ; + ng * 32
    R4_S_ADD_CO_CI_U32   73, 73, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 72
    R4_S_ADD_CO_CI_U32   23, 23, 73

    R4_S_MUL_I32         72, 71, 30                 ; (slot_id * 16) * mid_s_stride
    G1250_S_MUL_HI_U32   73, 71, 30
    R4_S_ADD_CO_U32      72, 72, 35                 ; + ng
    R4_S_ADD_CO_CI_U32   73, 73, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 72
    R4_S_ADD_CO_CI_U32   25, 25, 73

    ; K-loop constants
    R4_S_MOV_B32_LIT     64, DSV41_WMMA_SCALE_PERM  ; 0x03010200
    R4_S_MOV_B32_LIT     66, 128                    ; FP8 K=128 byte step
    R4_S_MOV_B32_LIT     67, 1024                     ; FP4 K=128 byte step

    ; ========================================================================
    ; K-Loop Prologue:
    ;   1. Issue cooperative X(0) [1 load/wave] + B_s0(0) [6] + B_s1(0) [6]
    ;   2. Zero 32 F32 accumulators v[64..95] under VMEM latency
    ;   3. Drain XCNT & advance all pointers to k=1
    ;   4. Wait X(0) (12 B loads remain in flight!), store X(0) -> LDS[0], barrier!
    ; ========================================================================
    GU_BIG_LOAD_X_NOADV
    GU_BIG_LOAD_B_SUB0_NOADV
    GU_BIG_LOAD_B_SUB1_NOADV

    %assign _r 64
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    GU_BIG_ADV_PTRS                                 ; XCNT 0 (already drained) + ptrs -> k=1
    R4_S_WAIT_LOADCNT    12                         ; X(0) ready (B_s0(0)[6] + B_s1(0)[6] in flight!)
    GU_BIG_STORE_X_LDS   0
    R4_S_WAIT_DSCNT      0
    G1250_S_BARRIER_SIGNAL -1
    G1250_S_BARRIER_WAIT   -1

    ; ========================================================================
    ; Double-Buffered 2-K-Step (256-elem) Cooperative-LDS K-Loop
    ;   s65 = (H / 256) - 1 (19 main pairs + 1 drain pair for H=5120 -> 40 steps)
    ; ========================================================================
    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
.k_pair_lp:
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_drain
    GU_BIG_STEP          0, 1, 1
    GU_BIG_STEP          1, 0, 1
    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
    R4_S_BRANCH          .k_pair_lp

.k_drain:
    GU_BIG_STEP          0, 1, 1
    GU_BIG_STEP          1, 0, 0

    ; Category-0 WMMA -> VALU wait (4 v_nop) before SwiGLU reads v[64..95]
    G1250_WMMA_WAIT_VALU_MIXED

    ; ========================================================================
    ; Fused Epilogue (exact match to k_dsv41_moe_gu_w4a8.asm):
    ;   1. Clamped SwiGLU (gate <= 10.0, up in [-10.0, 10.0]) * route_weight -> BF16 RNE
    ;   2. One WG barrier so ALL 6 waves finish LDS[1] reads before reusing LDS
    ;      as 6 x 2048 B = 12288 B wave-private transpose buffers!
    ;   3. Per-active-token g=32 UE8M0 MXFP8 quant + coalesced store
    ;   4. Optional K=640 pad on last N-group (ng == n_ngroups - 1 -> wave 5 of n_group 2)
    ; ========================================================================
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane_half (0..1)

    R4_S_MOV_B32_LIT     68, DSV41_F32_POS_10       ; +10.0f
    R4_S_MOV_B32_LIT     69, DSV41_F32_NEG_10       ; -10.0f
    R4_S_MOV_B32_LIT     70, DSV41_F32_NEG_LOG2E    ; -log2(e)
    R4_S_MOV_B32_LIT     71, DSV41_BF16_RND_BIAS    ; 0x00007FFF
    R4_S_MOV_B32_LIT     72, DSV41_BF16_TRUNC_MASK  ; 0xFFFF0000

    %assign _i 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; vcc = (lane_half == 0)
    R4_V_MOV_B32_E32     30, (48 + _i)              ; true:  w[i]
    R4_V_CNDMASK_B32_E32 30, (56 + _i), 30          ; false: w[8+i]
    DSV41_CLAMPED_SWIGLU_WEIGHT_BF16 (64 + _i), (72 + _i), 30, 31, 68, 69, 70, 71, 72
    DSV41_CLAMPED_SWIGLU_WEIGHT_BF16 (80 + _i), (88 + _i), 30, 31, 68, 69, 70, 71, 72
    %assign _i _i + 1
    %endrep

    ; Sync WG before reusing X staging LDS for 6 x 2048 B wave-private epilogue transpose
    R4_S_WAIT_DSCNT      0
    G1250_S_BARRIER_SIGNAL -1
    G1250_S_BARRIER_WAIT   -1

    ; Safe post-barrier exit for out-of-bounds wave when I_local % 192 != 0 (never taken for I_local=576)
    R4_S_CMP_EQ_U32      4, R_IMM(0)
    R4_S_CBRANCH_SCC0    .early_exit

    ; Store 16 x 32 F32(BF16) values to wave-private 2 KiB LDS slice at wave_id * 2048:
    ;   v16 = wave_id * 2048 + (lane_half << 10) + (lane_row << 2)
    R4_S_LSHL_B32        75, 3, R_IMM(11)           ; s75 = wave_id * 2048
    R4_V_LSHLREV_B32_E32 16, R_IMM(10), 2
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  16, 75, 16
    %assign _i 0
    %rep 8
    R4_DS_STORE_B32      16, (64 + _i), (_i * 128)
    R4_DS_STORE_B32      16, (80 + _i), (_i * 128 + 64)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    ; Per-lane LDS read address for row 0 in this wave's 2 KiB slice: v19 = wave_id*2048 + tid*4
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  19, 75, 19

    ; Prepare MXFP8 quantization constants in SGPRs
    R4_S_MOV_B32_LIT     68, DSV41_F32_ABS_MASK     ; 0x7FFFFFFF
    R4_S_MOV_B32_LIT     69, DSV41_F32_MXFP8_FLOOR  ; 1.0e-4f
    R4_S_MOV_B32_LIT     70, DSV41_F32_INV_448      ; 1.0f / 448.0f
    R4_S_MOV_B32_LIT     71, DSV41_F32_MANT_MASK    ; 0x007FFFFF
    R4_S_MOV_B32_LIT     72, 254
    R4_S_MOV_B32_LIT     73, DSV41_F32_POS_448      ; +448.0f
    R4_S_MOV_B32_LIT     74, DSV41_F32_NEG_448      ; -448.0f
    R4_S_MOV_B32_LIT     75, 128                    ; LDS row stride

    ; Check if this wave should emit K=640 pad tail: (flags & 1) && (ng == n_ngroups - 1)
    R4_S_MOV_B32         76, R_IMM(0)               ; s76 = do_pad_k640 (0 or 1)
    R4_S_AND_B32         77, 33, R_IMM(1)
    R4_S_CMP_EQ_U32      77, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pad_chk_done
    R4_S_SUB_CO_U32      77, 36, R_IMM(1)
    R4_S_CMP_EQ_U32      35, 77
    R4_S_CBRANCH_SCC0    .pad_chk_done
    R4_S_MOV_B32         76, R_IMM(1)
.pad_chk_done:

    ; Precompute bpermute partner addresses for packing 4 adjacent FP8 cols (t, t+1, t+2, t+3)
    R4_V_XOR_B32_E32     20, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20           ; v20 = (tid ^ 1) * 4
    R4_V_XOR_B32_E32     21, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21           ; v21 = (tid ^ 2) * 4
    R4_V_XOR_B32_E32     22, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22           ; v22 = (tid ^ 3) * 4
    ; Precompute pad-zero register v23 = 0, neutral scale pair v24 = 0x7F7F, v25 = tid * 4
    R4_V_MOV_B32_E32     23, R_IMM(0)
    R4_V_MOV_B32_LIT     24, 0x00007F7F
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 0

    R4_S_MOV_B32         77, R_IMM(0)               ; s77 = row (0 .. n_toks - 1)
.ep_row_lp:
    R4_S_CMP_LT_U32      77, 38
    R4_S_CBRANCH_SCC0    .ep_done

    ; Load 32 columns of active token `row` (1 col per lane)
    R4_DS_LOAD_B32       3, 19, 0
    R4_S_WAIT_DSCNT      0

    ; Wave32 amax = max_{c=0..31} |y[row, c]| -> broadcast to all 32 lanes in v4
    R4_V_AND_B32_E32     4, 68, 3
    G1250_WAVE32_MAX_F32 4, 7, 0

    ; Compute exact UE8M0 scale code (v10) and F32 inv_scale (v11)
    DSV41_MXFP8_QUANT_SCALE 4, 10, 11, 7, 69, 70, 71, 72

    ; Scale & clamp to [-448.0f, +448.0f]
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3
    R4_V_MIN_NUM_F32_E32 3, 73, 3
    R4_V_MAX_NUM_F32_E32 3, 74, 3

    ; Gather cols t+1, t+2, t+3 into v12, v13, v14 and pack 4x E4M3FN into v15
    R4_DS_BPERMUTE_B32   12, 20, 3
    R4_DS_BPERMUTE_B32   13, 21, 3
    R4_DS_BPERMUTE_B32   14, 22, 3
    R4_S_WAIT_DSCNT      0
    G1250_V_CVT_PK_FP8_F32_LO 15, 3, 12
    G1250_V_CVT_PK_FP8_F32_HI 15, 13, 14

    ; Store 32 FP8 bytes via 8 lanes where (tid & 3) == 0 (coalesced 4B each)
    R4_V_AND_B32_E32     7, R_IMM(3), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 78, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_fp8
    R4_S_MUL_I32         79, 77, 29                 ; row * mid_k_stride
    R4_V_ADD_NC_U32_E32  7, 79, 0                   ; byte offset = row*mid_k_stride + tid
    R4_GLOBAL_STORE_B32  7, 15, 22, 0
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v7/v15/EXEC consumed before restore
.ep_skip_fp8:
    R4_S_MOV_B32         S_EXEC_LO, 78

    ; Store 1 UE8M0 scale byte from lane 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 78, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_sc
    R4_S_MUL_I32         79, 77, 30                 ; row * mid_s_stride
    R4_V_MOV_B32_E32     7, 79
    G1250_GLOBAL_STORE_B8 7, 10, 24, 0
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v7/v10/EXEC consumed before restore
.ep_skip_sc:
    R4_S_MOV_B32         S_EXEC_LO, 78

    ; Optional K=640 pad on last N-group (cols 576..639 = 0, scale cols 18..19 = 127)
    R4_S_CMP_EQ_U32      76, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ep_next_row

    ; Lanes 0..15 write 16 x 4 = 64 zero bytes at +32 past current ng*32 (= +I_local)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; vcc = (tid < 16)
    R4_S_AND_SAVEEXEC_B32 78, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_pad_d
    R4_S_MUL_I32         79, 77, 29
    R4_V_ADD_NC_U32_E32  7, 79, 25                  ; row * mid_k_stride + tid * 4
    R4_GLOBAL_STORE_B32  7, 23, 22, 32              ; offset +32 = cols 576..639
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v7/v23/EXEC consumed before restore
.ep_skip_pad_d:
    R4_S_MOV_B32         S_EXEC_LO, 78

    ; Lane 0 writes 0x7F7F (two neutral 127 scales) at +1 past current ng (= cols 18..19)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 78, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_pad_s
    R4_S_MUL_I32         79, 77, 30
    R4_V_MOV_B32_E32     7, 79
    G1250_GLOBAL_STORE_B16 7, 24, 24, 1             ; offset +1 = scale cols 18..19
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v7/v24/EXEC consumed before restore
.ep_skip_pad_s:
    R4_S_MOV_B32         S_EXEC_LO, 78

.ep_next_row:
    R4_V_ADD_NC_U32_E32  19, 75, 19                 ; next LDS row (+128 B)
    R4_S_ADD_CO_U32      77, 77, R_IMM(1)
    R4_S_BRANCH          .ep_row_lp

.ep_done:
    R4_S_WAIT_STORECNT   0
.early_exit:
    G1250_S_SENDMSG_DEALLOC_VGPRS
    R4_S_ENDPGM

_gu_big_code_end:
