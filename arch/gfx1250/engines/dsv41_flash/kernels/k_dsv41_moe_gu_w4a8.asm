; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/dsv41_flash/kernels/k_dsv41_moe_gu_w4a8.asm
; DeepSeek-V4.1-Flash TP4 Routed MoE Stage-1 (W4A8 Small-M, M <= 96):
;   Gate + Up (MXFP8 x MXFP4) + Clamped SwiGLU + Route Weight + BF16 + MXFP8 Quant
;
; Geometry:
;   - H = 5120 (40 K-tiles of 128 = 20 double-buffered 2-K-step pairs of 256)
;   - I_local = 576 (18 N-groups of 32 = 36 N-tiles of 16 for Gate & Up)
;   - Also supports DSpark (E=128, top_k=3, M=5..80) via compact task_list.
;
; Micro-architecture (gfx1250 Wave32):
;   - 1 Wave32 per WG owns one (task_id, n_group) = 16 tokens x 32 output cols
;     (exact 32-element MXFP8 quantization block).
;   - Native 128-bit v_wmma_scale_f32_16x16x128_f8f6f4 (FP8 A [16 VGPRs] x
;     FP4 B [8 VGPRs]), V_PERM_B32(..., 0x03010200) applied ONCE per scale dword.
;   - Non-temporal (th:TH_LOAD_NT) weight & weight-scale streaming loads.
;   - Double-buffered 2-K-step (256-elem) K-loop with Category-0 WMMA spacing.
;   - Fused epilogue: gate=min(g,10), up=clamp(u,-10,10), y=bf16(silu(g)*u*w),
;     exact g=32 UE8M0 MXFP8 quant (amax>=1e-4, max=448.0), optional K=640 pad
;     (zeros in cols 576..639, neutral UE8M0 127 in scales 18..19).
;
; Launch:
;   block_x = 32, grid_x = n_tasks * (I_local / 32) * 32
;   lds_bytes = 2048, vgprs = 112 (7 x 16-VGPR granules), kernarg_size = 112
; ============================================================================

bits 64
%include "dsv41_w4a8_isa.inc"
%include "dsv41_moe_abi.inc"

%ifndef DSV41_MOE_SHARED_FP8
%define DSV41_MOE_SHARED_FP8 0
%endif

%ifndef DSV41_MOE_PIPE
%define DSV41_MOE_PIPE 0
%endif

%ifndef DSV41_MOE_K4
%define DSV41_MOE_K4 0
%endif

%ifndef DSV41_MOE_SH_FIRST
%define DSV41_MOE_SH_FIRST 0
%endif

%ifndef DSV41_MOE_K4_FAST
%define DSV41_MOE_K4_FAST 0
%endif

%ifndef DSV41_MOE_W13_TILE
%define DSV41_MOE_W13_TILE 0
%endif
%if DSV41_MOE_W13_TILE != 0
%define GU_B_HALF_OFF  512
%define GU_B_K_STEP    1024
%define GU_BS_K_STEP   64
%else
%define GU_B_HALF_OFF  16
%define GU_B_K_STEP    64
%define GU_BS_K_STEP   4
%endif

%if DSV41_MOE_K4 != 0 && DSV41_MOE_PIPE == 0
%error "DSV41_MOE_K4=1 requires DSV41_MOE_PIPE=1"
%endif

%if DSV41_MOE_K4 != 0
%define GU_LDS_BYTES    12288                       ; 3 peer waves x 32 F32 x 32 lanes (12 KiB) + 2 KiB epilogue reuse
%else
%define GU_LDS_BYTES    2048                        ; 16 rows x 32 cols x 4 B epilogue transpose
%endif
%if DSV41_MOE_PIPE != 0
%define GU_VGPR_COUNT   160                         ; v0..v159 (10 x 16-VGPR granules; 2-bank A & B pipeline)
%else
%define GU_VGPR_COUNT   112                         ; v0..v111 (7 x 16-VGPR granules)
%endif

; ============================================================================
; Helper Macros for 2-K-Step Double-Buffered FP8 x FP4 Pipeline
;
; Hardware K-group slot order for v_wmma_scale_f32_16x16x128_f8f6f4 with
; V_PERM_B32(..., 0x03010200) -> [s0, s2, s1, s3]:
;   Slot 0 (s0): K[0..31]   - FP8 v[0..3]   (lh0:+0,  lh1:+16), FP4 lh0 v[0..3] (+0)
;   Slot 1 (s2): K[64..95]  - FP8 v[4..7]   (lh0:+64, lh1:+80), FP4 lh1 v[0..3] (+0)
;   Slot 2 (s1): K[32..63]  - FP8 v[8..11]  (lh0:+32, lh1:+48), FP4 lh0 v[4..7] (+16)
;   Slot 3 (s3): K[96..127] - FP8 v[12..15] (lh0:+96, lh1:+112),FP4 lh1 v[4..7] (+16)
; ============================================================================

; Issue 5 loads for FP8 A (16 VGPRs at %1) + UE8M0 scale (%2), advance A/As ptrs
%macro GU_LOAD_A 2 ; v_a_base, v_sa
    R4_GLOBAL_LOAD_B128  ((%1) + 0),  3, 8,  0      ; G0: k=0..31
    R4_GLOBAL_LOAD_B128  ((%1) + 4),  3, 8,  64     ; G2: k=64..95
    R4_GLOBAL_LOAD_B128  ((%1) + 8),  3, 8,  32     ; G1: k=32..63
    R4_GLOBAL_LOAD_B128  ((%1) + 12), 3, 8,  96     ; G3: k=96..127
    R4_GLOBAL_LOAD_B32   (%2),        4, 10, 0      ; [s0, s1, s2, s3]
    G1250_S_WAIT_XCNT    0                          ; ensure VMEM consumed s[8:11] before advance
    R4_S_ADD_CO_U32      8,  8,  66                 ; x_fp8 += 128
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)           ; x_scale += 4
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%endmacro

; Issue 6 NT loads for subtile 0 (W1_s0 -> v[42..49]/v74, W3_s0 -> v[50..57]/v75)
; and advance s[12..19] pointers by 1 K-step (+64B data, +4B scale)
%macro GU_LOAD_B_SUB0 0
    G1250_GLOBAL_LOAD_B128_NT 42, 5, 12, 0          ; W1_s0 G0/G2
    G1250_GLOBAL_LOAD_B128_NT 46, 5, 12, GU_B_HALF_OFF ; W1_s0 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  74, 6, 14, 0          ; W1_s0 scale
    G1250_GLOBAL_LOAD_B128_NT 50, 5, 16, 0          ; W3_s0 G0/G2
    G1250_GLOBAL_LOAD_B128_NT 54, 5, 16, GU_B_HALF_OFF ; W3_s0 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  75, 6, 18, 0          ; W3_s0 scale
    G1250_S_WAIT_XCNT    0                          ; ensure VMEM consumed s[12:19] before advance
    R4_S_ADD_CO_U32      12, 12, 67                 ; w1_s0 += 64
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, R_IMM(GU_BS_K_STEP) ; w1s_s0 += scale step
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 67                 ; w3_s0 += 64
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(GU_BS_K_STEP) ; w3s_s0 += scale step
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
%endmacro

; Issue 6 NT loads for subtile 1 (W1_s1 -> v[58..65]/v76, W3_s1 -> v[66..73]/v77)
; and advance s[40..47] pointers by 1 K-step (+64B data, +4B scale)
%macro GU_LOAD_B_SUB1 0
    G1250_GLOBAL_LOAD_B128_NT 58, 5, 40, 0          ; W1_s1 G0/G2
    G1250_GLOBAL_LOAD_B128_NT 62, 5, 40, GU_B_HALF_OFF ; W1_s1 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  76, 6, 42, 0          ; W1_s1 scale
    G1250_GLOBAL_LOAD_B128_NT 66, 5, 44, 0          ; W3_s1 G0/G2
    G1250_GLOBAL_LOAD_B128_NT 70, 5, 44, GU_B_HALF_OFF ; W3_s1 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  77, 6, 46, 0          ; W3_s1 scale
    G1250_S_WAIT_XCNT    0                          ; ensure VMEM consumed s[40:47] before advance
    R4_S_ADD_CO_U32      40, 40, 67                 ; w1_s1 += 64
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      42, 42, R_IMM(GU_BS_K_STEP) ; w1s_s1 += scale step
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_ADD_CO_U32      44, 44, 67                 ; w3_s1 += 64
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, R_IMM(GU_BS_K_STEP) ; w3s_s1 += scale step
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
%endmacro

; Execute one full K=128 step consuming A=(%1, %2) and prefetched B_sub0/B_sub1,
; while prefetching the next K-step's A=(%3, %4) and B_sub0/B_sub1 if (%5)==1.
; Guarantees >= 6 intervening VALUs before any WAR on scale/operand VGPRs!
%macro GU_STEP_K 5 ; v_a_cur, v_sa_cur, v_a_nxt, v_sa_nxt, do_prefetch
%if (%5) != 0
    GU_LOAD_A            %3, %4                     ; 5 loads: prefetch next A bank
    R4_S_WAIT_LOADCNT    11                         ; wait cur A + B_sub0 (B_sub1[6]+next A[5]=11 in flight)
%else
    R4_S_WAIT_LOADCNT    6                          ; wait cur A + B_sub0 (B_sub1[6] in flight)
%endif
    ; Apply V_PERM_B32(..., 0x03010200) ONCE on cur A scale and B_sub0 scales
    R4_V_PERM_B32        %2, R_VSRC(%2), R_VSRC(%2), 64
    R4_V_PERM_B32        74, R_VSRC(74), R_VSRC(74), 64
    R4_V_PERM_B32        75, R_VSRC(75), R_VSRC(75), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 80, %1, 42, 80, %2, 74
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 88, %1, 50, 88, %2, 75

%if (%5) != 0
    R4_S_WAIT_LOADCNT    8                          ; wait W1_s1[3] (W3_s1[3]+next A[5]=8 in flight)
%else
    R4_S_WAIT_LOADCNT    3                          ; wait W1_s1[3] (W3_s1[3]=3 in flight)
%endif
    R4_V_PERM_B32        76, R_VSRC(76), R_VSRC(76), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 96, %1, 58, 96, %2, 76

%if (%5) != 0
    R4_S_WAIT_LOADCNT    5                          ; wait W3_s1[3] (next A[5]=5 in flight)
%else
    R4_S_WAIT_LOADCNT    0                          ; wait W3_s1[3]
%endif
    R4_V_PERM_B32        77, R_VSRC(77), R_VSRC(77), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 104, %1, 66, 104, %2, 77

%if (%5) != 0
    ; 5 VALUs elapsed since WMMA(80) and 4 since WMMA(88) -> B_sub0 ready for refill;
    ; issue next B_sub0 + B_sub1 overlapped with pipeline!
    GU_LOAD_B_SUB0
    GU_LOAD_B_SUB1
%endif
%endmacro

%if DSV41_MOE_PIPE != 0
; ============================================================================
; Software-Pipelined 2-Bank A & B Macros (DSV41_MOE_PIPE=1, 160 VGPRs)
;   - A bank0: v[10..25]/v8,  bank1: v[26..41]/v9
;   - B bank0: v[42..73]/v[74..77], bank1: v[112..143]/v[144..147]
;   - Splits load issue (NOADV) from pointer advance (single XCNT 0 after WMMAs)
;   - Guarantees >= 4 VALUs before every global_load refilling any bank!
; ============================================================================
%macro GU_LOAD_A_NOADV 2 ; v_a_base, v_sa
    R4_GLOBAL_LOAD_B128  ((%1) + 0),  3, 8,  0      ; G0: k=0..31
    R4_GLOBAL_LOAD_B128  ((%1) + 4),  3, 8,  64     ; G2: k=64..95
    R4_GLOBAL_LOAD_B128  ((%1) + 8),  3, 8,  32     ; G1: k=32..63
    R4_GLOBAL_LOAD_B128  ((%1) + 12), 3, 8,  96     ; G3: k=96..127
    R4_GLOBAL_LOAD_B32   (%2),        4, 10, 0      ; [s0, s1, s2, s3]
%endmacro

%macro GU_LOAD_B_SUB0_NOADV 2 ; v_b_base, v_sb_base
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 0),  5, 12, 0     ; W1_s0 G0/G2
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 4),  5, 12, GU_B_HALF_OFF ; W1_s0 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  ((%2) + 0),  6, 14, 0     ; W1_s0 scale
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 8),  5, 16, 0     ; W3_s0 G0/G2
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 12), 5, 16, GU_B_HALF_OFF ; W3_s0 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  ((%2) + 1),  6, 18, 0     ; W3_s0 scale
%endmacro

%macro GU_LOAD_B_SUB1_NOADV 2 ; v_b_base, v_sb_base
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 16), 5, 40, 0     ; W1_s1 G0/G2
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 20), 5, 40, GU_B_HALF_OFF ; W1_s1 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  ((%2) + 2),  6, 42, 0     ; W1_s1 scale
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 24), 5, 44, 0     ; W3_s1 G0/G2
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 28), 5, 44, GU_B_HALF_OFF ; W3_s1 G1/G3
    G1250_GLOBAL_LOAD_B32_NT  ((%2) + 3),  6, 46, 0     ; W3_s1 scale
%endmacro

%macro GU_ADV_PTRS 0
    G1250_S_WAIT_XCNT    0                          ; ensure VMEM consumed s[8:19], s[40:47]
    R4_S_ADD_CO_U32      8,  8,  66                 ; x_fp8 += 128
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)           ; x_scale += 4
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 67                 ; w1_s0 += 64
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, R_IMM(GU_BS_K_STEP) ; w1s_s0 += scale step
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 67                 ; w3_s0 += 64
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(GU_BS_K_STEP) ; w3s_s0 += scale step
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, 67                 ; w1_s1 += 64
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      42, 42, R_IMM(GU_BS_K_STEP) ; w1s_s1 += scale step
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_ADD_CO_U32      44, 44, 67                 ; w3_s1 += 64
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, R_IMM(GU_BS_K_STEP) ; w3s_s1 += scale step
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
%endmacro

%macro GU_STEP_K_PIPE 9 ; a_cur, sa_cur, b_cur, sb_cur, a_nxt, sa_nxt, b_nxt, sb_nxt, do_prefetch
    R4_S_WAIT_LOADCNT    6                          ; A_cur[5] + B_cur_s0[6] ready (B_cur_s1[6] in flight)
    R4_V_PERM_B32        (%2),      R_VSRC(%2),      R_VSRC(%2),      64
    R4_V_PERM_B32        ((%4) + 0), R_VSRC((%4) + 0), R_VSRC((%4) + 0), 64
    R4_V_PERM_B32        ((%4) + 1), R_VSRC((%4) + 1), R_VSRC((%4) + 1), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 80, (%1), ((%3) + 0), 80, (%2), ((%4) + 0)
%if (%9) != 0
    ; 4 VALUs elapsed since prev step's WMMA(104) -> bank_nxt 100% WAR-free!
    ; Issue all 17 loads for k+1 overlapped with WMMAs 88, 96, 104!
    GU_LOAD_A_NOADV      %5, %6
    GU_LOAD_B_SUB0_NOADV %7, %8
    GU_LOAD_B_SUB1_NOADV %7, %8
%endif
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 88, (%1), ((%3) + 8), 88, (%2), ((%4) + 1)
%if (%9) != 0
    R4_S_WAIT_LOADCNT    20                         ; W1_cur_s1 ready (W3_cur_s1[3] + k+1[17] = 20 in flight)
%else
    R4_S_WAIT_LOADCNT    3                          ; W1_cur_s1 ready (W3_cur_s1[3] in flight)
%endif
    R4_V_PERM_B32        ((%4) + 2), R_VSRC((%4) + 2), R_VSRC((%4) + 2), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 96, (%1), ((%3) + 16), 96, (%2), ((%4) + 2)
%if (%9) != 0
    R4_S_WAIT_LOADCNT    17                         ; W3_cur_s1 ready (k+1[17] in flight)
%else
    R4_S_WAIT_LOADCNT    0                          ; W3_cur_s1 ready
%endif
    R4_V_PERM_B32        ((%4) + 3), R_VSRC((%4) + 3), R_VSRC((%4) + 3), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 104, (%1), ((%3) + 24), 104, (%2), ((%4) + 3)
%if (%9) != 0
    ; All 17 loads of k+1 were issued before 3 WMMAs + 2 perms -> XCNT already 0!
    GU_ADV_PTRS
%endif
%endmacro

%if DSV41_MOE_K4_FAST != 0
; Zero-XCNT immediate-offset load macros for unrolled 10-step K4 routed fast path (H==5120)
%macro GU_LOAD_A_K 3 ; v_a_base, v_sa, k_step
    R4_GLOBAL_LOAD_B128  ((%1) + 0),  3, 8,  ((%3) * 128 + 0)
    R4_GLOBAL_LOAD_B128  ((%1) + 4),  3, 8,  ((%3) * 128 + 64)
    R4_GLOBAL_LOAD_B128  ((%1) + 8),  3, 8,  ((%3) * 128 + 32)
    R4_GLOBAL_LOAD_B128  ((%1) + 12), 3, 8,  ((%3) * 128 + 96)
    R4_GLOBAL_LOAD_B32   (%2),        4, 10, ((%3) * 4)
%endmacro

%macro GU_LOAD_B_SUB0_K 3 ; v_b_base, v_sb_base, k_step
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 0),  5, 12, ((%3) * GU_B_K_STEP + 0)
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 4),  5, 12, ((%3) * GU_B_K_STEP + GU_B_HALF_OFF)
    G1250_GLOBAL_LOAD_B32_NT  ((%2) + 0),  6, 14, ((%3) * GU_BS_K_STEP)
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 8),  5, 16, ((%3) * GU_B_K_STEP + 0)
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 12), 5, 16, ((%3) * GU_B_K_STEP + GU_B_HALF_OFF)
    G1250_GLOBAL_LOAD_B32_NT  ((%2) + 1),  6, 18, ((%3) * GU_BS_K_STEP)
%endmacro

%macro GU_LOAD_B_SUB1_K 3 ; v_b_base, v_sb_base, k_step
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 16), 5, 40, ((%3) * GU_B_K_STEP + 0)
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 20), 5, 40, ((%3) * GU_B_K_STEP + GU_B_HALF_OFF)
    G1250_GLOBAL_LOAD_B32_NT  ((%2) + 2),  6, 42, ((%3) * GU_BS_K_STEP)
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 24), 5, 44, ((%3) * GU_B_K_STEP + 0)
    G1250_GLOBAL_LOAD_B128_NT ((%1) + 28), 5, 44, ((%3) * GU_B_K_STEP + GU_B_HALF_OFF)
    G1250_GLOBAL_LOAD_B32_NT  ((%2) + 3),  6, 46, ((%3) * GU_BS_K_STEP)
%endmacro

; Unrolled step consuming bank_cur while prefetching k_nxt into bank_nxt (0 XCNT, 0 SALU ptr adds!)
%macro GU_STEP_K_IMM 9 ; a_cur, sa_cur, b_cur, sb_cur, a_nxt, sa_nxt, b_nxt, sb_nxt, k_nxt (or -1)
    R4_S_WAIT_LOADCNT    6
    R4_V_PERM_B32        (%2),      R_VSRC(%2),      R_VSRC(%2),      64
    R4_V_PERM_B32        ((%4) + 0), R_VSRC((%4) + 0), R_VSRC((%4) + 0), 64
    R4_V_PERM_B32        ((%4) + 1), R_VSRC((%4) + 1), R_VSRC((%4) + 1), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 80, (%1), ((%3) + 0), 80, (%2), ((%4) + 0)
%if (%9) >= 0
    GU_LOAD_A_K          %5, %6, %9
    GU_LOAD_B_SUB0_K     %7, %8, %9
    GU_LOAD_B_SUB1_K     %7, %8, %9
%endif
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 88, (%1), ((%3) + 8), 88, (%2), ((%4) + 1)
%if (%9) >= 0
    R4_S_WAIT_LOADCNT    20
%else
    R4_S_WAIT_LOADCNT    3
%endif
    R4_V_PERM_B32        ((%4) + 2), R_VSRC((%4) + 2), R_VSRC((%4) + 2), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 96, (%1), ((%3) + 16), 96, (%2), ((%4) + 2)
%if (%9) >= 0
    R4_S_WAIT_LOADCNT    17
%else
    R4_S_WAIT_LOADCNT    0
%endif
    R4_V_PERM_B32        ((%4) + 3), R_VSRC((%4) + 3), R_VSRC((%4) + 3), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 104, (%1), ((%3) + 24), 104, (%2), ((%4) + 3)
%endmacro
%endif ; DSV41_MOE_K4_FAST != 0
%endif ; DSV41_MOE_PIPE != 0

%if DSV41_MOE_SHARED_FP8 != 0
; ============================================================================
; E2-1 v4 (PL_FUSE_SHARED) FP8 x FP8 Shared-Expert K-Loop Macros
;   - Raw row-major FP8 weights [I_local=576, H=5120] in [G0, G2, G1, G3]
;   - Raw 32x32 UE8M0 scales [18, 160]: 1 scalar dword covers BOTH sub0 & sub1!
;   - Reuses B buffers v[42..57] (W1) and v[58..73] (W3) -> 112 VGPRs UNCHANGED!
; ============================================================================
%macro GU_SH_LOAD_SCALES 0
    R4_S_LOAD_B32        74, 14, 0                  ; s74 = sh_w1s [s0,s1,s2,s3]
    R4_S_LOAD_B32        75, 18, 0                  ; s75 = sh_w3s [s0,s1,s2,s3]
    R4_S_ADD_CO_U32      14, 14, R_IMM(4)
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(4)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
%endmacro

%macro GU_SH_LOAD_B_S0 0
    G1250_GLOBAL_LOAD_B128_NT 42, 5, 12, 0          ; sh_w1_s0 G0
    G1250_GLOBAL_LOAD_B128_NT 46, 5, 12, 64         ; sh_w1_s0 G2
    G1250_GLOBAL_LOAD_B128_NT 50, 5, 12, 32         ; sh_w1_s0 G1
    G1250_GLOBAL_LOAD_B128_NT 54, 5, 12, 96         ; sh_w1_s0 G3
    G1250_GLOBAL_LOAD_B128_NT 58, 5, 16, 0          ; sh_w3_s0 G0
    G1250_GLOBAL_LOAD_B128_NT 62, 5, 16, 64         ; sh_w3_s0 G2
    G1250_GLOBAL_LOAD_B128_NT 66, 5, 16, 32         ; sh_w3_s0 G1
    G1250_GLOBAL_LOAD_B128_NT 70, 5, 16, 96         ; sh_w3_s0 G3
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: s[12:13], s[16:17] consumed
    R4_S_ADD_CO_U32      12, 12, 66                 ; sh_w1_s0 += 128
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 66                 ; sh_w3_s0 += 128
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
%endmacro

%macro GU_SH_LOAD_B_S1 0
    G1250_GLOBAL_LOAD_B128_NT 42, 5, 40, 0          ; sh_w1_s1 G0
    G1250_GLOBAL_LOAD_B128_NT 46, 5, 40, 64         ; sh_w1_s1 G2
    G1250_GLOBAL_LOAD_B128_NT 50, 5, 40, 32         ; sh_w1_s1 G1
    G1250_GLOBAL_LOAD_B128_NT 54, 5, 40, 96         ; sh_w1_s1 G3
    G1250_GLOBAL_LOAD_B128_NT 58, 5, 44, 0          ; sh_w3_s1 G0
    G1250_GLOBAL_LOAD_B128_NT 62, 5, 44, 64         ; sh_w3_s1 G2
    G1250_GLOBAL_LOAD_B128_NT 66, 5, 44, 32         ; sh_w3_s1 G1
    G1250_GLOBAL_LOAD_B128_NT 70, 5, 44, 96         ; sh_w3_s1 G3
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: s[40:41], s[44:45] consumed
    R4_S_ADD_CO_U32      40, 40, 66                 ; sh_w1_s1 += 128
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      44, 44, 66                 ; sh_w3_s1 += 128
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
%endmacro

%macro GU_SH_STEP_K 5 ; v_a_cur, v_sa_cur, v_a_nxt, v_sa_nxt, do_prefetch
    R4_S_WAIT_LOADCNT    4                          ; A_cur + W1_s0 ready (W3_s0[4] in flight)
    R4_S_WAIT_KMCNT      0                          ; s74 (w1s) & s75 (w3s) ready
    R4_V_PERM_B32        %2, R_VSRC(%2), R_VSRC(%2), 64
    R4_V_MOV_B32_E32     74, 74
    R4_V_PERM_B32        74, R_VSRC(74), R_VSRC(74), 64
    R4_V_MOV_B32_E32     75, 75
    R4_V_PERM_B32        75, R_VSRC(75), R_VSRC(75), 64
    G1250_WMMA_F8F8_16x16x128 80, %1, 42, 80, %2, 74
    R4_S_WAIT_LOADCNT    0                          ; W3_s0 ready
    G1250_WMMA_F8F8_16x16x128 88, %1, 58, 88, %2, 75
    G1250_WMMA_WAIT_VALU_MIXED                      ; >=4 VALUs before refilling v[42..73]
    GU_SH_LOAD_B_S1
%if (%5) != 0
    GU_LOAD_A            %3, %4                     ; 5 loads: prefetch next A bank
    GU_SH_LOAD_SCALES                               ; 2 SMEM loads: prefetch next scales
    R4_S_WAIT_LOADCNT    9                          ; W1_s1 ready (W3_s1[4] + A_nxt[5] = 9)
%else
    R4_S_WAIT_LOADCNT    4                          ; W1_s1 ready (W3_s1[4] = 4)
%endif
    G1250_WMMA_F8F8_16x16x128 96, %1, 42, 96, %2, 74
%if (%5) != 0
    R4_S_WAIT_LOADCNT    5                          ; W3_s1 ready (A_nxt[5] = 5)
%else
    R4_S_WAIT_LOADCNT    0                          ; W3_s1 ready
%endif
    G1250_WMMA_F8F8_16x16x128 104, %1, 58, 104, %2, 75
%if (%5) != 0
    G1250_WMMA_WAIT_VALU_MIXED                      ; >=4 VALUs before refilling v[42..73]
    GU_SH_LOAD_B_S0                                 ; 8 loads: next W1_s0 + W3_s0
%endif
%endmacro

%if DSV41_MOE_PIPE != 0
; ============================================================================
; Software-Pipelined Shared FP8xFP8 K-Loop Macros (DSV41_MOE_PIPE=1, 160 VGPRs)
;   - Disjoint B_s0 (v[42..73]) and B_s1 (v[112..143]) banks
;   - 2-bank A (v[10..25]/v8, v[26..41]/v9) & 2-bank shared scales (v74/v75, v76/v77)
;   - Overlaps B_s1(k) + A(k+1) + scales(k+1) with WMMAs 80..104, ZERO XCNT stalls!
; ============================================================================
%macro GU_SH_LOAD_B_S0_NOADV 0
    G1250_GLOBAL_LOAD_B128_NT 42, 5, 12, 0          ; sh_w1_s0 G0
    G1250_GLOBAL_LOAD_B128_NT 46, 5, 12, 64         ; sh_w1_s0 G2
    G1250_GLOBAL_LOAD_B128_NT 50, 5, 12, 32         ; sh_w1_s0 G1
    G1250_GLOBAL_LOAD_B128_NT 54, 5, 12, 96         ; sh_w1_s0 G3
    G1250_GLOBAL_LOAD_B128_NT 58, 5, 16, 0          ; sh_w3_s0 G0
    G1250_GLOBAL_LOAD_B128_NT 62, 5, 16, 64         ; sh_w3_s0 G2
    G1250_GLOBAL_LOAD_B128_NT 66, 5, 16, 32         ; sh_w3_s0 G1
    G1250_GLOBAL_LOAD_B128_NT 70, 5, 16, 96         ; sh_w3_s0 G3
%endmacro

%macro GU_SH_LOAD_B_S1_NOADV 0
    G1250_GLOBAL_LOAD_B128_NT 112, 5, 40, 0         ; sh_w1_s1 G0
    G1250_GLOBAL_LOAD_B128_NT 116, 5, 40, 64        ; sh_w1_s1 G2
    G1250_GLOBAL_LOAD_B128_NT 120, 5, 40, 32        ; sh_w1_s1 G1
    G1250_GLOBAL_LOAD_B128_NT 124, 5, 40, 96        ; sh_w1_s1 G3
    G1250_GLOBAL_LOAD_B128_NT 128, 5, 44, 0         ; sh_w3_s1 G0
    G1250_GLOBAL_LOAD_B128_NT 132, 5, 44, 64        ; sh_w3_s1 G2
    G1250_GLOBAL_LOAD_B128_NT 136, 5, 44, 32        ; sh_w3_s1 G1
    G1250_GLOBAL_LOAD_B128_NT 140, 5, 44, 96        ; sh_w3_s1 G3
%endmacro

%macro GU_SH_ADV_ALL_PTRS 0
    G1250_S_WAIT_XCNT    0                          ; drain XCNT for A, B_s0(k), B_s1(k)
    R4_S_ADD_CO_U32      8,  8,  66                 ; x_fp8 += 128
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)           ; x_scale += 4
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 66                 ; sh_w1_s0 += 128
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 66                 ; sh_w3_s0 += 128
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, 66                 ; sh_w1_s1 += 128
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      44, 44, 66                 ; sh_w3_s1 += 128
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
%endmacro

%macro GU_SH_STEP_K_PIPE 7 ; a_cur, sa_cur, sb1_cur, sb3_cur, a_nxt, sa_nxt, do_prefetch
    R4_S_WAIT_LOADCNT    4                          ; A_cur[5] + W1_s0[4] ready (W3_s0[4] in flight)
    R4_S_WAIT_KMCNT      0                          ; s74 (w1s) & s75 (w3s) ready
    R4_V_PERM_B32        %2, R_VSRC(%2), R_VSRC(%2), 64
    R4_V_MOV_B32_E32     %3, 74
    R4_V_PERM_B32        %3, R_VSRC(%3), R_VSRC(%3), 64
    R4_V_MOV_B32_E32     %4, 75
    ; 4 VALUs elapsed since prev step's WMMA(104) -> v[112..143] & a_nxt 100% WAR-free;
    ; s74 & s75 already consumed -> safe to issue B_s1(k), A(k+1), scales(k+1)!
    GU_SH_LOAD_B_S1_NOADV                           ; 8 loads into v[112..143]
%if (%7) != 0
    GU_LOAD_A_NOADV      %5, %6                     ; 5 loads into a_nxt, sa_nxt
    GU_SH_LOAD_SCALES                               ; 2 SMEM loads into s74, s75 for k+1
%endif
    R4_V_PERM_B32        %4, R_VSRC(%4), R_VSRC(%4), 64
    G1250_WMMA_F8F8_16x16x128 80, %1, 42, 80, %2, %3
%if (%7) != 0
    R4_S_WAIT_LOADCNT    13                         ; W3_s0 ready (B_s1[8] + A_nxt[5] = 13)
%else
    R4_S_WAIT_LOADCNT    8                          ; W3_s0 ready (B_s1[8] = 8)
%endif
    G1250_WMMA_F8F8_16x16x128 88, %1, 58, 88, %2, %4
%if (%7) != 0
    R4_S_WAIT_LOADCNT    9                          ; W1_s1 ready (W3_s1[4] + A_nxt[5] = 9)
%else
    R4_S_WAIT_LOADCNT    4                          ; W1_s1 ready (W3_s1[4] = 4)
%endif
    G1250_WMMA_F8F8_16x16x128 96, %1, 112, 96, %2, %3
%if (%7) != 0
    R4_S_WAIT_LOADCNT    5                          ; W3_s1 ready (A_nxt[5] = 5)
%else
    R4_S_WAIT_LOADCNT    0                          ; W3_s1 ready
%endif
    G1250_WMMA_F8F8_16x16x128 104, %1, 128, 104, %2, %4
%if (%7) != 0
    ; All prior loads (B_s0(k), B_s1(k), A(k+1)) issued before 4 WMMAs -> XCNT already 0!
    GU_SH_ADV_ALL_PTRS
    R4_V_NOP
    R4_V_NOP                                        ; 4 VALUs since WMMA(88) -> v[42..73] WAR-free!
    GU_SH_LOAD_B_S0_NOADV                           ; 8 loads into v[42..73] for k+1 (no XCNT stall!)
%endif
%endmacro
%endif ; DSV41_MOE_PIPE != 0
%endif ; DSV41_MOE_SHARED_FP8 != 0

; ============================================================================
; 256-Byte AMDHSA Kernel Descriptor
; ============================================================================
%if DSV41_MOE_SHARED_FP8 != 0
DSV41_GFX1250_KDESC DSV41_GU_SH_KERNARG_SIZE, GU_LDS_BYTES, GU_VGPR_COUNT, _gu_code_start, _gu_code_end
%else
DSV41_GFX1250_KDESC DSV41_GU_KERNARG_SIZE, GU_LDS_BYTES, GU_VGPR_COUNT, _gu_code_start, _gu_code_end
%endif

_gu_code_start:
    ; LLVM 24 gfx1250 HSA kernel entry sequence (dedicated scratch pair s[80:81])
    G1250_ENTRY_PREFETCH_SE 80

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = task_id * n_ngroups + ng

    ; Load 112-byte Dsv41MoeGuArgs from s[0:1] (4/8-SGPR aligned destinations)
    R4_S_LOAD_B256       8,  0, 0x00                ; s[8:15]  = x_fp8, x_scale, w1_fp4, w1_scale
    R4_S_LOAD_B256       16, 0, 0x20                ; s[16:23] = w3_fp4, w3_scale, task_list, out_mid_fp8
    R4_S_LOAD_B256       24, 0, 0x40                ; s[24:31] = out_mid_scale, n_tasks, H, I_local, mid_k, mid_s, exp_w
    R4_S_LOAD_B128       32, 0, 0x60                ; s[32:35] = exp_s_stride, flags, n_tasks_ptr (u64)
    G1250_S_WAIT_XCNT    0                          ; drain entry prefetch XCNT under SMEM latency
    R4_S_WAIT_KMCNT      0

%if DSV41_MOE_K4 != 0
    ; 4-Wave Split-K (block_x = 128): extract WG-uniform wave ID s3 = v0 >> 5 (0..3)
    ; and mask v0 = lane_id (0..31) after entry prefetch XCNT drain so all downstream
    ; lane math (v1, v2, epilogue) is 100% unchanged.
    R4_V_READFIRSTLANE_B32 3, 0                     ; s3 = lane0's v0 (0, 32, 64, 96)
    R4_S_LSHR_B32        3, 3, R_IMM(5)             ; s3 = s_wave (0, 1, 2, 3)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane_id (0..31)
%endif

    ; Zero-host-sync device n_tasks override: if n_tasks_ptr != 0, load *n_tasks_ptr (SCOPE_DEV)
    G1250_S_CMP_EQ_U64_ZERO 34
    R4_S_CBRANCH_SCC1    .ntasks_ready
    G1250_S_LOAD_B32_DEV 26, 34, 0x0                ; s26 = *n_tasks_ptr (device-coherent L2)
    R4_S_WAIT_KMCNT      0
.ntasks_ready:
    ; Router overflow sentinel (0xFFFFFFFF) or zero tasks -> clean exit before touching memory
    R4_S_CMP_EQ_U32      26, R_NEG(1)
    R4_S_CBRANCH_SCC1    .early_exit
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; n_ngroups = I_local >> 5 (18 for I_local=576)
    R4_S_LSHR_B32        36, 28, R_IMM(5)
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; Decompose tgid -> (task_id = s34, ng = s35): fast reciprocal for n_ngroups==18, fallback loop otherwise
    R4_S_CMP_EQ_U32      36, R_IMM(18)
    R4_S_CBRANCH_SCC0    .div_general
    R4_S_MOV_B32_LIT     68, 0xE38E38E4             ; ceil(2^36 / 18)
    G1250_S_MUL_HI_U32   34, 2, 68
    R4_S_LSHR_B32        34, 34, R_IMM(4)           ; s34 = tgid / 18 (exact for tgid < 2^28)
    R4_S_MUL_I32         68, 34, 36
    R4_S_SUB_CO_U32      35, 2, 68                  ; s35 = tgid % 18
    R4_S_BRANCH          .div_done
.div_general:
    R4_S_MOV_B32         34, R_IMM(0)
    R4_S_MOV_B32         35, 2
.div_lp:
    R4_S_CMP_LT_U32      35, 36
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      35, 35, 36
    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

%if DSV41_MOE_SHARED_FP8 != 0
    ; Implicit shared chunks (E2-1 v4): load sh_M (+0x90), n_sh = (sh_M + 15) >> 4
    R4_S_LOAD_B32        74, 0, DSV41_GU_SH_M       ; s74 = sh_M (0 = disabled, 1..96)
    R4_S_WAIT_KMCNT      0
    R4_S_ADD_CO_U32      75, 74, R_IMM(15)
    R4_S_LSHR_B32        75, 75, R_IMM(4)           ; s75 = n_sh = (sh_M + 15) >> 4
    R4_S_ADD_CO_U32      76, 26, 75                 ; s76 = total_tasks = n_tasks + n_sh
    R4_S_CMP_LT_U32      34, 76                     ; task_id < total_tasks?
    R4_S_CBRANCH_SCC0    .early_exit
%if DSV41_MOE_SH_FIRST != 0
    ; Schedule slower FP8 shared chunks at the FRONT of the grid (0..n_sh-1) to eliminate tail stragglers!
    R4_S_CMP_LT_U32      34, 75                     ; task_id < n_sh?
    R4_S_CBRANCH_SCC1    .gu_sh_entry               ; 0 <= task_id < n_sh -> implicit shared!
    R4_S_SUB_CO_U32      34, 34, 75                 ; routed task_id = wg_task - n_sh (0..n_tasks-1)
%else
    R4_S_CMP_LT_U32      34, 26                     ; task_id < n_tasks?
    R4_S_CBRANCH_SCC0    .gu_sh_entry               ; n_tasks <= task_id < total_tasks -> implicit shared!
%endif
%else
    ; Bounds check task_id < n_tasks
    R4_S_CMP_LT_U32      34, 26
    R4_S_CBRANCH_SCC0    .early_exit
%endif

    ; Advance task_list ptr s[20:21] to &task_list[task_id] (stride = 208 bytes)
    R4_S_MOV_B32_LIT     68, DSV41_TASK_SIZE
    R4_S_MUL_I32         69, 34, 68
    G1250_S_MUL_HI_U32   70, 34, 68
    R4_S_ADD_CO_U32      20, 20, 69
    R4_S_ADD_CO_CI_U32   21, 21, 70

    ; Load task header into s[68:71] (expert_id, n_toks, slot_id, flags)
    ; and all 16 routing weights into s[48:63] in parallel!
    R4_S_LOAD_B128       68, 20, DSV41_TASK_EXPERT_ID
    G1250_S_LOAD_B512    48, 20, DSV41_TASK_TOK_WEIGHTS
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         37, 68                     ; s37 = expert_id
    R4_S_MOV_B32         38, 69                     ; s38 = n_toks (1..16)
    R4_S_MOV_B32         39, 70                     ; s39 = slot_id

    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; Lane decomposition: v0=tid(0..31), v1=lane_row(0..15), v2=lane_half(0..1)
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0

    ; Load per-lane tok_idx = task.tok_indices[lane_row] into v7
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 1             ; lane_row * 4
    R4_GLOBAL_LOAD_B32   7, 7, 20, DSV41_TASK_TOK_INDICES

    ; Compute expert base offsets (full 64-bit multiply -> no 4 GiB limit)
    ; Expert weight offset = expert_id * exp_w_stride + (ng * 32) * (H / 2)
    R4_S_LSHR_B32        68, 27, R_IMM(1)           ; s68 = H / 2 (2560)
    R4_S_LSHR_B32        69, 27, R_IMM(5)           ; s69 = H / 32 (160)
    R4_S_LSHL_B32        70, 35, R_IMM(5)           ; s70 = ng * 32 (row base)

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
    R4_S_LSHL_B32        73, 68, R_IMM(4)           ; 16 * (H / 2)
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
    R4_S_LSHL_B32        73, 69, R_IMM(4)           ; 16 * (H / 32)
    R4_S_ADD_CO_U32      42, 14, 73
    R4_S_ADD_CO_CI_U32   43, 15, R_IMM(0)
    R4_S_ADD_CO_U32      46, 18, 73
    R4_S_ADD_CO_CI_U32   47, 19, R_IMM(0)

    ; Advance out_mid_fp8 (s[22:23]) and out_mid_scale (s[24:25]) to slot_id row 0, col ng*32
    ; slot_row0 = slot_id * 16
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

    ; Compute per-lane byte offsets for B (v5, v6) while tok_idx load completes
%if DSV41_MOE_W13_TILE != 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 0             ; 16-byte fragment per lane
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 1             ; scale group per row
%else
    R4_V_LSHLREV_B32_E32 79, R_IMM(5), 2            ; lane_half * 32 (FP4 half stride)
    R4_V_MUL_LO_U32      5, R_VSRC(1), 68           ; lane_row * (H / 2)
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 79           ; v5 = B data byte offset
    R4_V_MUL_LO_U32      6, R_VSRC(1), 69           ; v6 = B scale byte offset
%endif

    ; Wait for tok_idx (v7) and build per-lane A offsets (v3, v4)
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 79, R_IMM(4), 2            ; lane_half * 16 (FP8 half stride)
    R4_V_MUL_LO_U32      3, R_VSRC(7), 27           ; tok_idx * H
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 79           ; v3 = A data byte offset
    R4_V_MUL_LO_U32      4, R_VSRC(7), 69           ; v4 = A scale byte offset

    ; K-loop constants
    R4_S_MOV_B32_LIT     64, DSV41_WMMA_SCALE_PERM  ; 0x03010200
    R4_S_MOV_B32_LIT     66, 128                    ; FP8 K=128 byte step
    R4_S_MOV_B32_LIT     67, GU_B_K_STEP            ; FP4 K=128 byte step
%if DSV41_MOE_K4 != 0
    ; 4-Wave contiguous Split-K partitioning when H >= 1024 && (H & 1023) == 0:
    ;   Wave w (s3 = 0..3) owns [w*(H/4), (w+1)*(H/4)) = H/1024 double-buffered pairs.
    ;   Fallback (H < 1024 or H % 1024 != 0): Wave 0 runs all H/256 pairs, waves 1..3 zero & join barrier.
    R4_S_MOV_B32_LIT     68, 1023
    R4_S_AND_B32         68, 27, 68
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k4_rt_fallback
    R4_S_LSHR_B32        65, 27, R_IMM(10)          ; s65 = H >> 10 (5 pairs for H=5120)
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k4_rt_fallback

    ; Advance A/As and B/Bs pointers by wave w's contiguous K-quarter offset
    R4_S_LSHR_B32        68, 27, R_IMM(2)           ; H >> 2 (1280)
    R4_S_MUL_I32         68, 68, 3                  ; w * (H >> 2) FP8 data offset
    R4_S_LSHR_B32        69, 27, R_IMM(3)           ; H >> 3 (640)
    R4_S_MUL_I32         69, 69, 3                  ; w * (H >> 3) FP4 data offset
    R4_S_LSHR_B32        70, 27, R_IMM(7)           ; H >> 7 (40)
    R4_S_MUL_I32         70, 70, 3                  ; w * (H >> 7) UE8M0 scale offset

    R4_S_ADD_CO_U32      8,  8,  68                 ; x_fp8 += w * (H >> 2)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 70                 ; x_scale += w * (H >> 7)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
%if DSV41_MOE_W13_TILE != 0
    R4_S_LSHL_B32        69, 69, R_IMM(4)           ; 16 rows in a packed tile
    R4_S_LSHL_B32        70, 70, R_IMM(4)
%endif
    R4_S_ADD_CO_U32      12, 12, 69                 ; w1_s0 += w * (H >> 3)
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 70                 ; w1s_s0 += w * (H >> 7)
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 69                 ; w3_s0 += w * (H >> 3)
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 70                 ; w3s_s0 += w * (H >> 7)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, 69                 ; w1_s1 += w * (H >> 3)
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      42, 42, 70                 ; w1s_s1 += w * (H >> 7)
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_ADD_CO_U32      44, 44, 69                 ; w3_s1 += w * (H >> 3)
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, 70                 ; w3s_s1 += w * (H >> 7)
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)
    R4_S_BRANCH          .k4_rt_start

.k4_rt_fallback:
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k4_rt_peer_zero
    R4_S_LSHR_B32        65, 27, R_IMM(8)           ; Wave 0 runs all H / 256 pairs
    R4_S_BRANCH          .k4_rt_start
.k4_rt_peer_zero:
    %assign _r 80
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    R4_S_BRANCH          .gu_epilogue_wait
.k4_rt_start:
%else
    R4_S_LSHR_B32        65, 27, R_IMM(8)           ; s65 = H / 256 (20 pairs for H=5120)
%endif

    ; ========================================================================
    ; Double-Buffered 2-K-Step (256-elem) K-Loop
    ; ========================================================================
%if DSV41_MOE_PIPE != 0
%if DSV41_MOE_K4 != 0 && DSV41_MOE_K4_FAST != 0
    ; Fast path for standard H == 5120 (s65 == 5 pairs = 10 K-steps/wave):
    ; Fully unrolled immediate-offset K-loop with ZERO s_wait_xcnt and ZERO ptr adds!
    R4_S_CMP_EQ_U32      65, R_IMM(5)
    R4_S_CBRANCH_SCC0    .k_pipe_gen

    ; Prologue: prefetch k=0 (bank0) AND k=1 (bank1) while zeroing v[80..111]!
    GU_LOAD_A_K          10, 8,  0
    GU_LOAD_B_SUB0_K     42, 74, 0
    GU_LOAD_B_SUB1_K     42, 74, 0
    GU_LOAD_A_K          26, 9,  1
    GU_LOAD_B_SUB0_K     112, 144, 1
    GU_LOAD_B_SUB1_K     112, 144, 1

    %assign _r 80
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; k = 0: consume bank0 while bank1 (k=1, 17 loads) stays in flight!
    R4_S_WAIT_LOADCNT    23                         ; k=0 A+B_s0 ready (k=0 B_s1[6] + k=1[17] = 23)
    R4_V_PERM_B32        8,  R_VSRC(8),  R_VSRC(8),  64
    R4_V_PERM_B32        74, R_VSRC(74), R_VSRC(74), 64
    R4_V_PERM_B32        75, R_VSRC(75), R_VSRC(75), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 80,  10, 42, 80,  8, 74
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 88,  10, 50, 88,  8, 75
    R4_S_WAIT_LOADCNT    20                         ; k=0 W1_s1 ready (k=0 W3_s1[3] + k=1[17] = 20)
    R4_V_PERM_B32        76, R_VSRC(76), R_VSRC(76), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 96,  10, 58, 96,  8, 76
    R4_S_WAIT_LOADCNT    17                         ; k=0 W3_s1 ready (k=1[17] = 17)
    R4_V_PERM_B32        77, R_VSRC(77), R_VSRC(77), 64
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 104, 10, 66, 104, 8, 77

    ; k = 1..8: consume cur bank, prefetch k+1 into opposite bank (zero XCNT, zero ptr adds!)
    GU_STEP_K_IMM        26, 9,  112, 144,  10, 8,  42, 74,   2
    GU_STEP_K_IMM        10, 8,  42,  74,   26, 9,  112, 144, 3
    GU_STEP_K_IMM        26, 9,  112, 144,  10, 8,  42, 74,   4
    GU_STEP_K_IMM        10, 8,  42,  74,   26, 9,  112, 144, 5
    GU_STEP_K_IMM        26, 9,  112, 144,  10, 8,  42, 74,   6
    GU_STEP_K_IMM        10, 8,  42,  74,   26, 9,  112, 144, 7
    GU_STEP_K_IMM        26, 9,  112, 144,  10, 8,  42, 74,   8
    GU_STEP_K_IMM        10, 8,  42,  74,   26, 9,  112, 144, 9
    ; k = 9: final drain (0 new loads)
    GU_STEP_K_IMM        26, 9,  112, 144,  10, 8,  42, 74,  -1
    R4_S_BRANCH          .gu_epilogue_wait

.k_pipe_gen:
%endif
    ; Prologue: prefetch K-step 0 into bank0 (A: v[10..25]/v8, B: v[42..73]/v[74..77])
    GU_LOAD_A_NOADV      10, 8
    GU_LOAD_B_SUB0_NOADV 42, 74
    GU_LOAD_B_SUB1_NOADV 42, 74

    ; Zero 32 F32 accumulators v[80..111] while K-step 0 loads & XCNT drain!
    %assign _r 80
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    GU_ADV_PTRS                                     ; XCNT 0 (already drained) + advance all ptrs to k=1

    R4_S_SUB_CO_U32      65, 65, R_IMM(1)           ; s65 = (H / 256) - 1 (19 main pairs + 1 drain pair)
.k_pair_lp:
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_drain
    ; kh = 0: consume bank0, prefetch k+1 into bank1 (v[26..41]/v9, v[112..143]/v[144..147])
    GU_STEP_K_PIPE       10, 8,  42, 74,  26, 9, 112, 144,  1
    ; kh = 1: consume bank1, prefetch k+1 into bank0 (v[10..25]/v8, v[42..73]/v[74..77])
    GU_STEP_K_PIPE       26, 9, 112, 144, 10, 8,  42, 74,   1
    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
    R4_S_BRANCH          .k_pair_lp

.k_drain:
    ; Final 2-K-step pair: kh=0 prefetches final kh=1; kh=1 drains with 0 extra loads
    GU_STEP_K_PIPE       10, 8,  42, 74,  26, 9, 112, 144,  1
    GU_STEP_K_PIPE       26, 9, 112, 144, 10, 8,  42, 74,   0
%else
    ; Prologue: prefetch K-step 0 into A_bank0 (v[10..25], v8) and B_sub0/sub1
    GU_LOAD_A            10, 8
    GU_LOAD_B_SUB0
    GU_LOAD_B_SUB1

    ; Zero 32 F32 accumulators v[80..111] while K-step 0 loads are in flight
    %assign _r 80
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_SUB_CO_U32      65, 65, R_IMM(1)           ; s65 = (H / 256) - 1 (19 main pairs + 1 drain pair)
.k_pair_lp:
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_drain
    ; kh = 0: consume A_bank0 (v[10..25], v8), prefetch A_bank1 (v[26..41], v9) + next B
    GU_STEP_K            10, 8,  26, 9,  1
    ; kh = 1: consume A_bank1 (v[26..41], v9), prefetch A_bank0 (v[10..25], v8) + next B
    GU_STEP_K            26, 9,  10, 8,  1
    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
    R4_S_BRANCH          .k_pair_lp

.k_drain:
    ; Final 2-K-step pair: kh=0 prefetches final kh=1; kh=1 drains with 0 extra loads
    GU_STEP_K            10, 8,  26, 9,  1
    GU_STEP_K            26, 9,  10, 8,  0
%endif

.gu_epilogue_wait:
    ; Category-0 WMMA -> VALU wait (4 v_nop) before epilogue reads v[80..111]
    G1250_WMMA_WAIT_VALU_MIXED

%if DSV41_MOE_K4 != 0
    ; ========================================================================
    ; 4-Wave Split-K In-WG 12 KiB LDS FP32 Reduction (w0 + w1 + w2 + w3)
    ;   - Peer waves (s3 = 1, 2, 3): store 32 F32s to LDS[(w-1)*4096 + tid*16]
    ;     via 8 x DS_STORE_B128 (stride 512 B, zero bank conflicts), drain DSCNT,
    ;     signal/wait WG barrier, and exit cleanly.
    ;   - Wave 0 (s3 = 0): signal/wait WG barrier, load & accumulate waves 1..3
    ;     via temp v[112..143] in deterministic order (w0 + w1 + w2 + w3), then
    ;     fall straight through into exclusive Stage-B SwiGLU + 2 KiB LDS epilogue!
    ; ========================================================================
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k4_wave0_reduce

    ; Peer waves (s3 = 1, 2, 3): v16 = (s3 - 1) * 4096 + v0 * 16
    R4_S_SUB_CO_U32      68, 3, R_IMM(1)            ; s68 = w - 1 (0, 1, 2)
    R4_S_LSHL_B32        68, 68, R_IMM(12)          ; s68 = (w - 1) * 4096
    R4_V_LSHLREV_B32_E32 16, R_IMM(4), 0            ; v16 = lane_id * 16
    R4_V_ADD_NC_U32_E32  16, 68, 16                 ; v16 = (w - 1) * 4096 + lane_id * 16

    %assign _c 0
    %rep 8
    DS_STORE_B128        16, (80 + _c * 4), (_c * 512)
    %assign _c _c + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    G1250_S_BARRIER_SIGNAL -1
    G1250_S_BARRIER_WAIT   -1
    R4_S_BRANCH          .early_exit

.k4_wave0_reduce:
    R4_S_WAIT_DSCNT      0
    G1250_S_BARRIER_SIGNAL -1
    G1250_S_BARRIER_WAIT   -1

    ; Load & sum peer waves 1, 2, 3 into v[80..111] using dead B bank 0 v[42..73]
    ; (last read >= 1 full K-step / >= 6 VALUs prior on both routed & shared paths)
    R4_V_LSHLREV_B32_E32 16, R_IMM(4), 0            ; v16 = lane_id * 16 (p = 0 base)
    R4_S_MOV_B32_LIT     68, 4096                   ; peer slice stride = 4096 B
    %assign _p 0
    %rep 3
    %assign _c 0
    %rep 8
    DS_LOAD_B128         (42 + _c * 4), 16, (_c * 512)
    %assign _c _c + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _k 0
    %rep 32
    R4_V_ADD_F32_E32     (80 + _k), R_VSRC(80 + _k), (42 + _k)
    %assign _k _k + 1
    %endrep
    %if _p < 2
    R4_V_ADD_NC_U32_E32  16, 68, 16                 ; v16 += 4096 (next peer slice)
    %endif
    %assign _p _p + 1
    %endrep
%endif

    ; ========================================================================
    ; Fused Epilogue:
    ;   1. Clamped SwiGLU (gate <= 10.0, up in [-10.0, 10.0]) * route_weight -> BF16 RNE
    ;   2. Transpose 16 x 32 through 2 KiB wave-private LDS (zero barriers)
    ;   3. Per-active-token g=32 UE8M0 MXFP8 quant + coalesced store
    ;   4. Optional K=640 pad (cols 576..639 = 0, scale cols 18..19 = 127)
    ; ========================================================================
    R4_S_MOV_B32_LIT     68, DSV41_F32_POS_10       ; +10.0f
    R4_S_MOV_B32_LIT     69, DSV41_F32_NEG_10       ; -10.0f
    R4_S_MOV_B32_LIT     70, DSV41_F32_NEG_LOG2E    ; -log2(e)
    R4_S_MOV_B32_LIT     71, DSV41_BF16_RND_BIAS    ; 0x00007FFF
    R4_S_MOV_B32_LIT     72, DSV41_BF16_TRUNC_MASK  ; 0xFFFF0000

    ; vcc = (lane_half == 0) is invariant across i = 0..7!
    ; For each i = 0..7, select tok_weight[i] (lh==0) vs tok_weight[8+i] (lh==1) into v78
    %assign _i 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; vcc = (lane_half == 0)
    R4_V_MOV_B32_E32     78, (48 + _i)              ; true:  w[i]
    R4_V_CNDMASK_B32_E32 78, (56 + _i), 78          ; false: w[8+i]
    DSV41_CLAMPED_SWIGLU_WEIGHT_BF16 (80 + _i), (88 + _i), 78, 79, 68, 69, 70, 71, 72
    DSV41_CLAMPED_SWIGLU_WEIGHT_BF16 (96 + _i), (104 + _i), 78, 79, 68, 69, 70, 71, 72
    %assign _i _i + 1
    %endrep

    ; Store 16 x 32 F32(BF16) values to 2 KiB wave-private LDS:
    ;   v16 = (lane_half << 10) + (lane_row << 2)  (row stride = 32 * 4 = 128 B)
    R4_V_LSHLREV_B32_E32 16, R_IMM(10), 2
    R4_V_LSHLREV_B32_E32 17, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    %assign _i 0
    %rep 8
    R4_DS_STORE_B32      16, (80 + _i), (_i * 128)
    R4_DS_STORE_B32      16, (96 + _i), (_i * 128 + 64)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    ; Prepare MXFP8 quantization constants in SGPRs
    R4_S_MOV_B32_LIT     68, DSV41_F32_ABS_MASK     ; 0x7FFFFFFF
    R4_S_MOV_B32_LIT     69, DSV41_F32_MXFP8_FLOOR  ; 1.0e-4f
    R4_S_MOV_B32_LIT     70, DSV41_F32_INV_448      ; 1.0f / 448.0f
    R4_S_MOV_B32_LIT     71, DSV41_F32_MANT_MASK    ; 0x007FFFFF
    R4_S_MOV_B32_LIT     72, 254
    R4_S_MOV_B32_LIT     73, DSV41_F32_POS_448      ; +448.0f
    R4_S_MOV_B32_LIT     74, DSV41_F32_NEG_448      ; -448.0f
    R4_S_MOV_B32_LIT     75, 128                    ; LDS row stride

    ; Check if this WG should emit K=640 pad tail: (flags & 1) && (ng == n_ngroups - 1)
    R4_S_MOV_B32         76, R_IMM(0)               ; s76 = do_pad_k640 (0 or 1)
    R4_S_AND_B32         77, 33, R_IMM(1)
    R4_S_CMP_EQ_U32      77, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pad_chk_done
    R4_S_SUB_CO_U32      77, 36, R_IMM(1)
    R4_S_CMP_EQ_U32      35, 77
    R4_S_CBRANCH_SCC0    .pad_chk_done
    R4_S_MOV_B32         76, R_IMM(1)
.pad_chk_done:

    ; Per-lane LDS read address for row 0: v19 = tid * 4
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 0
    ; Precompute bpermute partner addresses for packing 4 adjacent FP8 cols (t, t+1, t+2, t+3)
    R4_V_XOR_B32_E32     20, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20           ; v20 = (tid ^ 1) * 4
    R4_V_XOR_B32_E32     21, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 21, R_IMM(2), 21           ; v21 = (tid ^ 2) * 4
    R4_V_XOR_B32_E32     22, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22           ; v22 = (tid ^ 3) * 4
    ; Precompute pad-zero register v23 = 0 and neutral scale pair v24 = 0x7F7F
    R4_V_MOV_B32_E32     23, R_IMM(0)
    R4_V_MOV_B32_LIT     24, 0x00007F7F
    ; Precompute v25 = tid * 4 (for pad store of 64 bytes across lanes 0..15)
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

%if DSV41_MOE_SHARED_FP8 != 0
; ============================================================================
; E2-1 v4 (PL_FUSE_SHARED) FP8 x FP8 Shared-Expert GU Path
;   Reuses the exact Stage B SwiGLU + BF16 + MXFP8 quant + K640 pad epilogue!
; ============================================================================
.gu_sh_entry:
    ; Implicit shared chunk c = task_id - n_tasks (ZERO read of tasks[]!):
    ;   tok_base = c * 16 (s75), n_toks = min(16, sh_M - tok_base) (s38), slot_id = task_id (s39)
    R4_S_LOAD_B256       12, 0, DSV41_GU_SH_W1_PTR  ; s[12:19] = sh_w1, sh_w1s, sh_w3, sh_w3s

%if DSV41_MOE_SH_FIRST != 0
    ; Shared-first mapping: c = task_id (0..n_sh-1), output slot_id = n_tasks + c (identical MID layout!)
    R4_S_LSHL_B32        75, 34, R_IMM(4)           ; s75 = tok_base = c * 16
    R4_S_SUB_CO_U32      38, 74, 75                 ; rem = sh_M - tok_base
    R4_S_CMP_LT_U32      38, R_IMM(16)
    G1250_S_CSELECT_B32  38, 38, R_IMM(16)          ; s38 = n_toks = min(16, rem)
    R4_S_ADD_CO_U32      39, 26, 34                 ; s39 = slot_id = n_tasks + c
%else
    R4_S_SUB_CO_U32      75, 34, 26                 ; c = task_id - n_tasks
    R4_S_LSHL_B32        75, 75, R_IMM(4)           ; s75 = tok_base = c * 16
    R4_S_SUB_CO_U32      38, 74, 75                 ; rem = sh_M - tok_base
    R4_S_CMP_LT_U32      38, R_IMM(16)
    G1250_S_CSELECT_B32  38, 38, R_IMM(16)          ; s38 = n_toks = min(16, rem)
    R4_S_MOV_B32         39, 34                     ; s39 = slot_id = task_id
%endif

    ; Populate s[48:63] = tok_weights[0..15] = (row < n_toks) ? 1.0f : 0.0f
    %assign _i 0
    %rep 16
    R4_S_CMP_LT_U32      R_IMM(_i), 38
    G1250_S_CSELECT_B32  (48 + _i), R_F1, R_IMM(0)
    %assign _i _i + 1
    %endrep

    ; Lane decomposition & implicit clamped tok_idx = (lane_row < n_toks) ? (tok_base + lane_row) : tok_base
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  7, 75, 1                   ; tok_base + lane_row
    R4_V_MOV_B32_E32     79, 75                     ; tok_base
    R4_V_CMP_GT_U32_E32  38, 1                      ; vcc = (n_toks > lane_row)
    R4_V_CNDMASK_B32_E32 7, R_VSRC(79), 7           ; v7 = clamped tok_idx (OOB-safe!)

    R4_S_WAIT_KMCNT      0

    ; Shared FP8 weight offsets: (ng * 32) * H; sub1 = sub0 + 16 * H
    R4_S_LSHR_B32        69, 27, R_IMM(5)           ; s69 = H / 32 (160)
    R4_S_LSHL_B32        70, 35, R_IMM(5)           ; s70 = ng * 32
    R4_S_MUL_I32         71, 70, 27
    G1250_S_MUL_HI_U32   72, 70, 27
    R4_S_ADD_CO_U32      12, 12, 71                 ; sh_w1_s0
    R4_S_ADD_CO_CI_U32   13, 13, 72
    R4_S_ADD_CO_U32      16, 16, 71                 ; sh_w3_s0
    R4_S_ADD_CO_CI_U32   17, 17, 72

    R4_S_LSHL_B32        73, 27, R_IMM(4)           ; 16 * H
    R4_S_ADD_CO_U32      40, 12, 73                 ; sh_w1_s1
    R4_S_ADD_CO_CI_U32   41, 13, R_IMM(0)
    R4_S_ADD_CO_U32      44, 16, 73                 ; sh_w3_s1
    R4_S_ADD_CO_CI_U32   45, 17, R_IMM(0)

    ; Shared 32x32 scale row ng: offset = ng * (H / 32) (shared by sub0 & sub1!)
    R4_S_MUL_I32         71, 35, 69
    G1250_S_MUL_HI_U32   72, 35, 69
    R4_S_ADD_CO_U32      14, 14, 71                 ; sh_w1s row ng
    R4_S_ADD_CO_CI_U32   15, 15, 72
    R4_S_ADD_CO_U32      18, 18, 71                 ; sh_w3s row ng
    R4_S_ADD_CO_CI_U32   19, 19, 72

    ; Advance out_mid_fp8 (s[22:23]) and out_mid_scale (s[24:25]) to slot_id row 0, col ng*32
    R4_S_LSHL_B32        71, 39, R_IMM(4)           ; slot_id * 16
    R4_S_MUL_I32         72, 71, 29
    G1250_S_MUL_HI_U32   73, 71, 29
    R4_S_ADD_CO_U32      72, 72, 70                 ; + ng * 32
    R4_S_ADD_CO_CI_U32   73, 73, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 72
    R4_S_ADD_CO_CI_U32   23, 23, 73

    R4_S_MUL_I32         72, 71, 30
    G1250_S_MUL_HI_U32   73, 71, 30
    R4_S_ADD_CO_U32      72, 72, 35                 ; + ng
    R4_S_ADD_CO_CI_U32   73, 73, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 72
    R4_S_ADD_CO_CI_U32   25, 25, 73

    ; Per-lane FP8 B offset (v5) and A offsets (v3, v4)
    R4_V_LSHLREV_B32_E32 79, R_IMM(4), 2
    R4_V_MUL_LO_U32      5, R_VSRC(1), 27
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 79
    R4_V_MUL_LO_U32      3, R_VSRC(7), 27
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 79
    R4_V_MUL_LO_U32      4, R_VSRC(7), 69

    ; K-loop constants & prologue
    R4_S_MOV_B32_LIT     64, DSV41_WMMA_SCALE_PERM  ; 0x03010200
    R4_S_MOV_B32_LIT     66, 128                    ; FP8 K=128 byte step
%if DSV41_MOE_K4 != 0
    ; 4-Wave contiguous Split-K partitioning for Shared FP8 path
    R4_S_MOV_B32_LIT     68, 1023
    R4_S_AND_B32         68, 27, 68
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k4_sh_fallback
    R4_S_LSHR_B32        65, 27, R_IMM(10)          ; s65 = H >> 10 (5 pairs for H=5120)
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k4_sh_fallback

    R4_S_LSHR_B32        68, 27, R_IMM(2)           ; H >> 2 (1280)
    R4_S_MUL_I32         68, 68, 3                  ; w * (H >> 2) FP8 byte offset
    R4_S_LSHR_B32        70, 27, R_IMM(7)           ; H >> 7 (40)
    R4_S_MUL_I32         70, 70, 3                  ; w * (H >> 7) UE8M0 scale offset

    R4_S_ADD_CO_U32      8,  8,  68                 ; x_fp8 += w * (H >> 2)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 70                 ; x_scale += w * (H >> 7)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 68                 ; sh_w1_s0 += w * (H >> 2)
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 70                 ; sh_w1s += w * (H >> 7)
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 68                 ; sh_w3_s0 += w * (H >> 2)
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 70                 ; sh_w3s += w * (H >> 7)
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      40, 40, 68                 ; sh_w1_s1 += w * (H >> 2)
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_ADD_CO_U32      44, 44, 68                 ; sh_w3_s1 += w * (H >> 2)
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)
    R4_S_BRANCH          .k4_sh_start

.k4_sh_fallback:
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .k4_sh_peer_zero
    R4_S_LSHR_B32        65, 27, R_IMM(8)           ; Wave 0 runs all H / 256 pairs
    R4_S_BRANCH          .k4_sh_start
.k4_sh_peer_zero:
    %assign _r 80
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep
    R4_S_BRANCH          .gu_epilogue_wait
.k4_sh_start:
%else
    R4_S_LSHR_B32        65, 27, R_IMM(8)           ; H / 256 (20 pairs)
%endif

%if DSV41_MOE_PIPE != 0
    GU_LOAD_A_NOADV      10, 8
    GU_SH_LOAD_SCALES
    GU_SH_LOAD_B_S0_NOADV

    %assign _r 80
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Drain XCNT for prologue A(0) & B_s0(0) and advance ONLY A ptrs to k=1
    ; (B_s0 ptrs s[12:13], s[16:17] advance inside GU_SH_STEP_K_PIPE before B_s0(k+1))
    G1250_S_WAIT_XCNT    0
    R4_S_ADD_CO_U32      8,  8,  66                 ; x_fp8 += 128
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)           ; x_scale += 4
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
.sh_k_pair_lp:
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sh_k_drain
    GU_SH_STEP_K_PIPE    10, 8,  74, 75,  26, 9,  1
    GU_SH_STEP_K_PIPE    26, 9,  76, 77,  10, 8,  1
    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
    R4_S_BRANCH          .sh_k_pair_lp

.sh_k_drain:
    GU_SH_STEP_K_PIPE    10, 8,  74, 75,  26, 9,  1
    GU_SH_STEP_K_PIPE    26, 9,  76, 77,  10, 8,  0
    R4_S_BRANCH          .gu_epilogue_wait
%else
    GU_LOAD_A            10, 8
    GU_SH_LOAD_SCALES
    GU_SH_LOAD_B_S0

    %assign _r 80
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
.sh_k_pair_lp:
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sh_k_drain
    GU_SH_STEP_K         10, 8,  26, 9,  1
    GU_SH_STEP_K         26, 9,  10, 8,  1
    R4_S_SUB_CO_U32      65, 65, R_IMM(1)
    R4_S_BRANCH          .sh_k_pair_lp

.sh_k_drain:
    GU_SH_STEP_K         10, 8,  26, 9,  1
    GU_SH_STEP_K         26, 9,  10, 8,  0
    R4_S_BRANCH          .gu_epilogue_wait
%endif
%endif ; DSV41_MOE_SHARED_FP8 != 0

_gu_code_end:
