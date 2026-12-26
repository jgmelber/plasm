; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_grouped_gu_swiglu_n64_q4.asm
; 4-Wave N_TILE=64 Grouped MoE MXFP4 gate+up+SwiGLU + In-Epilogue
; OCP MXFP4 Quantization Kernel (gfx1250 / gfx1250)
;
; Computes BOTH gate_proj AND up_proj AND in-register SiLU(gate) * up AND
; quantizes the result DIRECTLY to OCP MXFP4 (out_fp4 + out_scale e8m0, g=32)
; in the epilogue — completely eliminating k_quant_mxfp4_active and 270 MiB/step
; of intermediate F32 HBM4 write+read traffic!
;
; Architecture:
; - 4 Wave32s/WG (block_x = 128), N_TILE = 64 (4 x 16-col Wave32s)
; - ZERO barriers in the K-loop: A_fp4[M<=16, K/2] (<=16 KiB) broadcasts
; directly from L1 cache with full 2-stage double-buffered prefetching
; (Bank 0: v[8:34], Bank 1: v[36:62], 80 VGPRs/wave) — zero cross-wave
; HBM4 stall coupling!
; - lds_bytes = 2048: epilogue stages 8 rows x 64 cols F32 = 2048 B with a
; SINGLE S_BARRIER (1 pass for M<=8, 2 passes for 8<M<=16); 4 Wave32s
; quantize 2 MXFP4 blocks/row in parallel with zero bank conflicts!
; - Active-expert early exit: reads e_local = local_ids[slot]; if < 0,
; all 4 waves immediately R4_S_ENDPGM (uniform, barrier-safe).
;
; Kernarg (96B):
; +0x00: u64 out_fp4 (u8[num_slots, M, N/2] quantized act_out)
; +0x08: u64 out_scale (u8[num_slots, M, N/32] e8m0 scales)
; +0x10: u64 A_base (u8[M, K/2] shared expert input)
; +0x18: u64 As_base (u8[M, K/32] shared expert input scales)
; +0x20: u64 Wg_base (u8[E_local, N, K/2] gate weights)
; +0x28: u64 Wgs_base (u8[E_local, N, K/32] gate scales)
; +0x30: u64 Wu_base (u8[E_local, N, K/2] up weights)
; +0x38: u64 Wus_base (u8[E_local, N, K/32] up scales)
; +0x40: u64 local_ids (i32[num_slots]; < 0 -> early exit)
; +0x48: u32 M (1..16, e.g. B=1 or B=8)
; +0x4C: u32 N (multiple of 64, e.g. 4096)
; +0x50: u32 K (multiple of 128, e.g. 4096)
; +0x54: u32 W_exp_stride (N * (K/2) bytes/expert)
; +0x58: u32 Ws_exp_stride (N * (K/32) bytes/expert)
; +0x5C: u32 _pad
; Launch:
; block_x = 128 (4 Wave32s/WG)
; grid_x = num_slots * (N / 64) * 128
; lds_bytes = 2048
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Verified via /opt/rocm/llvm/bin/llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250 --show-encoding:
; global_store_b8 vaddr, vdata, saddr offset:off -> dw0=0xEE060000|saddr, dw1=(vdata<<23), dw2=(off<<8)|vaddr
%macro G1250_GLOBAL_STORE_B8 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 96, 2048, 80, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_fp4, s[6:7]=out_scale, s[8:9]=A, s[10:11]=As
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Wg, s[14:15]=Wgs, s[16:17]=Wu, s[18:19]=Wus
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=local_ids, s22=M, s23=N, s24=K, s25=W_stride, s26=Ws_stride, s27=_pad
    R4_S_WAIT_KMCNT      0

    ; wg_tiles_n = N >> 6
    R4_S_LSHR_B32        28, 23, R_IMM(6)           ; s28 = wg_tiles_n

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

    ; Guard slot < 32
    R4_S_CMP_LT_U32      29, R_IMM(32)
    R4_S_CBRANCH_SCC1    .slot_ok
    R4_S_ENDPGM
.slot_ok:

    ; Load e_local = local_ids[slot] (s32) — uniform across all 4 waves
    R4_S_LSHL_B32        31, 29, R_IMM(2)           ; s31 = slot * 4
    R4_S_ADD_CO_U32      20, 20, 31
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B32        32, 20, 0                  ; s32 = e_local
    R4_S_WAIT_KMCNT      0

    ; Active-expert early exit if e_local < 0
    R4_S_LSHR_B32        33, 32, R_IMM(31)
    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC1    .local_ok
    R4_S_ENDPGM
.local_ok:

    ; wg_n_base = wg_n * 64; guard wg_n_base < N
    R4_S_LSHL_B32        34, 30, R_IMM(6)           ; s34 = wg_n_base
    R4_S_CMP_LT_U32      34, 23
    R4_S_CBRANCH_SCC1    .wgn_ok
    R4_S_ENDPGM
.wgn_ok:

    ; Wave & lane decomposition from v0 = tid (0..127)
    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0             ; v3 = wave_id (0..3)
    R4_V_READFIRSTLANE_B32 35, 3                    ; s35 = wave_id (0..3, uniform per wave)
    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row = tid & 15 (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane_id = tid & 31 (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half = (tid & 31) >> 4 (0..1)

    ; Per-wave column base: n_base = wg_n_base + wave_id * 16
    R4_S_LSHL_B32        36, 35, R_IMM(4)           ; s36 = wave_id * 16
    R4_S_ADD_CO_U32      36, 34, 36                 ; s36 = n_base

    ; Advance out_fp4 += slot * M * (N/2) + wg_n * 32
    R4_S_LSHR_B32        37, 23, R_IMM(1)           ; s37 = fp4_row_bytes = N / 2
    R4_S_MUL_I32         38, 22, 37                 ; M * (N / 2)
    R4_S_MUL_I32         38, 38, 29                 ; slot * M * (N / 2)
    R4_S_LSHL_B32        39, 30, R_IMM(5)           ; wg_n * 32
    R4_S_ADD_CO_U32      4, 4, 38
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      4, 4, 39
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance out_scale += slot * M * (N/32) + wg_n * 2
    R4_S_LSHR_B32        38, 23, R_IMM(5)           ; s38 = sc_row_bytes = N / 32
    R4_S_MUL_I32         39, 22, 38                 ; M * (N / 32)
    R4_S_MUL_I32         39, 39, 29                 ; slot * M * (N / 32)
    R4_S_LSHL_B32        40, 30, R_IMM(1)           ; wg_n * 2
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 40
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Row strides for K: d_row_bytes = K/2 (s39), s_row_bytes = K/32 (s40)
    R4_S_LSHR_B32        39, 24, R_IMM(1)           ; s39 = K / 2
    R4_S_LSHR_B32        40, 24, R_IMM(5)           ; s40 = K / 32

    ; Advance Wg_ptr & Wu_ptr by e_local * W_exp_stride + n_base * (K / 2)
    R4_S_MUL_I32         41, 32, 25
    R4_S_MUL_I32         42, 36, 39

    R4_S_ADD_CO_U32      12, 12, 41
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 42
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_ADD_CO_U32      16, 16, 41
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 42
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    ; Advance Wgs_ptr & Wus_ptr by e_local * Ws_exp_stride + n_base * (K / 32)
    R4_S_MUL_I32         41, 32, 26
    R4_S_MUL_I32         42, 36, 40

    R4_S_ADD_CO_U32      14, 14, 41
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 42
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_S_ADD_CO_U32      18, 18, 41
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 42
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    ; Per-lane byte offsets (L1-broadcast A, zero barriers in K-loop):
    ; v3 = A data off, v4 = As scale off, v5 = Wg/Wu data off, v6 = Wgs/Wus scale off
    R4_S_SUB_CO_U32      41, 22, R_IMM(1)           ; s41 = M - 1
    R4_V_MOV_B32_E32     7, 41
    R4_V_CMP_LT_U32_E32  41, 1                      ; vcc = (M - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(1), 7            ; v3 = clamped m_local

    R4_V_LSHLREV_B32_E32 7, R_IMM(5), 2             ; v7 = lane_half * 32 (64 FP4 = 32B)
    R4_V_MUL_LO_U32      4, R_VSRC(3), 40           ; v4 = As byte offset
    R4_V_MUL_LO_U32      3, R_VSRC(3), 39
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 7            ; v3 = A data byte offset

    R4_V_MUL_LO_U32      6, R_VSRC(1), 40           ; v6 = Wgs/Wus byte offset
    R4_V_MUL_LO_U32      5, R_VSRC(1), 39
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 7            ; v5 = Wg/Wu data byte offset

    ; Zero 16 F32 WMMA accumulators: gate_acc v[64:71], up_acc v[72:79]
    %assign _r 64
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; 2-stage software-pipelined K-loop (n_k_iters = K / 128), ZERO barriers!
    R4_S_LSHR_B32        42, 24, R_IMM(7)           ; s42 = n_k_iters
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_done
    R4_S_MOV_B32         43, R_IMM(64)              ; s43 = 64B data stride per K=128
    R4_S_MOV_B32         44, R_IMM(4)               ; s44 = 4B scale stride per K=128
    R4_S_MOV_B32_LIT     45, 0x03010200             ; V_PERM_B32 [blk0, blk2, blk1, blk3]

    ; Prologue: preload tile 0 into Bank 0 (v[8:31], v32..34) — 9 global loads
    R4_GLOBAL_LOAD_B128  8,  3, 8,  0               ; A[0..15]
    R4_GLOBAL_LOAD_B128  12, 3, 8,  16              ; A[16..31]
    R4_GLOBAL_LOAD_B128  16, 5, 12, 0               ; Wg[0..15]
    R4_GLOBAL_LOAD_B128  20, 5, 12, 16              ; Wg[16..31]
    R4_GLOBAL_LOAD_B128  24, 5, 16, 0               ; Wu[0..15]
    R4_GLOBAL_LOAD_B128  28, 5, 16, 16              ; Wu[16..31]
    R4_GLOBAL_LOAD_B32   32, 4, 10, 0               ; As
    R4_GLOBAL_LOAD_B32   33, 6, 14, 0               ; Wgs
    R4_GLOBAL_LOAD_B32   34, 6, 18, 0               ; Wus
    R4_S_ADD_CO_U32      8,  8,  43
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 43
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 43
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 44
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 44
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 44
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_SUB_CO_U32      42, 42, R_IMM(1)

.k_lp2:
    R4_S_CMP_GE_U32      42, R_IMM(2)
    R4_S_CBRANCH_SCC0    .k_tail

    ; ---- Stage A: preload into Bank 1 (v[36:59], v60..62), consume Bank 0 ----
    R4_GLOBAL_LOAD_B128  36, 3, 8,  0
    R4_GLOBAL_LOAD_B128  40, 3, 8,  16
    R4_GLOBAL_LOAD_B128  44, 5, 12, 0
    R4_GLOBAL_LOAD_B128  48, 5, 12, 16
    R4_GLOBAL_LOAD_B128  52, 5, 16, 0
    R4_GLOBAL_LOAD_B128  56, 5, 16, 16
    R4_GLOBAL_LOAD_B32   60, 4, 10, 0
    R4_GLOBAL_LOAD_B32   61, 6, 14, 0
    R4_GLOBAL_LOAD_B32   62, 6, 18, 0
    R4_S_ADD_CO_U32      8,  8,  43
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 43
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 43
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 44
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 44
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 44
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_WAIT_LOADCNT    9
    R4_V_PERM_B32        32, R_VSRC(32), R_VSRC(32), 45
    R4_V_PERM_B32        33, R_VSRC(33), R_VSRC(33), 45
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 45
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 8, 16, 64, 32, 33
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 8, 24, 72, 32, 34

    ; ---- Stage B: preload into Bank 0 (v[8:31], v32..34), consume Bank 1 ----
    R4_GLOBAL_LOAD_B128  8,  3, 8,  0
    R4_GLOBAL_LOAD_B128  12, 3, 8,  16
    R4_GLOBAL_LOAD_B128  16, 5, 12, 0
    R4_GLOBAL_LOAD_B128  20, 5, 12, 16
    R4_GLOBAL_LOAD_B128  24, 5, 16, 0
    R4_GLOBAL_LOAD_B128  28, 5, 16, 16
    R4_GLOBAL_LOAD_B32   32, 4, 10, 0
    R4_GLOBAL_LOAD_B32   33, 6, 14, 0
    R4_GLOBAL_LOAD_B32   34, 6, 18, 0
    R4_S_ADD_CO_U32      8,  8,  43
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 43
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 43
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 44
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 44
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 44
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_WAIT_LOADCNT    9
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 45
    R4_V_PERM_B32        61, R_VSRC(61), R_VSRC(61), 45
    R4_V_PERM_B32        62, R_VSRC(62), R_VSRC(62), 45
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 44, 64, 60, 61
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 52, 72, 60, 62

    R4_S_SUB_CO_U32      42, 42, R_IMM(2)
    R4_S_BRANCH          .k_lp2

.k_tail:
    R4_S_CMP_EQ_U32      42, R_IMM(0)
    R4_S_CBRANCH_SCC1    .k_epilogue

    R4_GLOBAL_LOAD_B128  36, 3, 8,  0
    R4_GLOBAL_LOAD_B128  40, 3, 8,  16
    R4_GLOBAL_LOAD_B128  44, 5, 12, 0
    R4_GLOBAL_LOAD_B128  48, 5, 12, 16
    R4_GLOBAL_LOAD_B128  52, 5, 16, 0
    R4_GLOBAL_LOAD_B128  56, 5, 16, 16
    R4_GLOBAL_LOAD_B32   60, 4, 10, 0
    R4_GLOBAL_LOAD_B32   61, 6, 14, 0
    R4_GLOBAL_LOAD_B32   62, 6, 18, 0

    R4_S_WAIT_LOADCNT    9
    R4_V_PERM_B32        32, R_VSRC(32), R_VSRC(32), 45
    R4_V_PERM_B32        33, R_VSRC(33), R_VSRC(33), 45
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 45
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 8, 16, 64, 32, 33
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 8, 24, 72, 32, 34

    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        60, R_VSRC(60), R_VSRC(60), 45
    R4_V_PERM_B32        61, R_VSRC(61), R_VSRC(61), 45
    R4_V_PERM_B32        62, R_VSRC(62), R_VSRC(62), 45
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 36, 44, 64, 60, 61
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 36, 52, 72, 60, 62
    R4_S_BRANCH          .k_done

.k_epilogue:
    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        32, R_VSRC(32), R_VSRC(32), 45
    R4_V_PERM_B32        33, R_VSRC(33), R_VSRC(33), 45
    R4_V_PERM_B32        34, R_VSRC(34), R_VSRC(34), 45
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 64, 8, 16, 64, 32, 33
    G1250_V_WMMA_SCALE_F32_16X16X128_FP4 72, 8, 24, 72, 32, 34
.k_done:

    ; ========================================================================
    ; In-Register SwiGLU: act[i] = silu(gate_acc[i]) * up_acc[i] -> v[64:71]
    ; ========================================================================
    R4_S_MOV_B32_LIT     42, 0xBFB8AA3B             ; s42 = -log2(e) = -1.44269504f
    %assign _i 0
    %rep 8
    R4_V_MUL_F32_E32     7, 42, (64 + _i)           ; v7 = -gate * log2(e)
    R4_V_EXP_F32_E32     7, R_VSRC(7)               ; v7 = exp(-gate)
    R4_V_ADD_F32_E32     7, R_F1, 7                 ; v7 = 1.0 + exp(-gate)
    R4_V_RCP_F32_E32     7, R_VSRC(7)               ; v7 = sigmoid(gate)
    R4_V_MUL_F32_E32     7, R_VSRC(64 + _i), 7      ; v7 = silu(gate)
    R4_V_MUL_F32_E32     (64 + _i), R_VSRC(7), (72 + _i) ; v[64+i] = silu(gate) * up
    %assign _i _i + 1
    %endrep

    ; ========================================================================
    ; In-Epilogue OCP MXFP4 Quantization (g=32, 2 blocks/row x up to 16 rows)
    ; LDS[0..2047] stages 8 rows x 64 cols F32 per pass (1 barrier total for M<=8!)
    ; ========================================================================
    R4_S_LSHL_B32        41, 35, R_IMM(4)           ; s41 = wave_id * 16
    R4_V_ADD_NC_U32_E32  16, 41, 1                  ; v16 = col_in_wg (0..63)
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16           ; v16 = col_in_wg * 4
    R4_V_AND_B32_E32     17, R_IMM(31), 0           ; v17 = lane_id (0..31)
    R4_V_LSHRREV_B32_E32 18, R_IMM(3), 17           ; v18 = lane_id >> 3 (0..3)
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18           ; v18 = (lane_id >> 3) * 4

    R4_S_AND_B32         43, 35, R_IMM(1)           ; s43 = blk_half (0 or 1)
    R4_S_LSHR_B32        44, 35, R_IMM(1)           ; s44 = row_start (0 or 1)
    R4_S_MOV_B32_LIT     45, 0x7FFFFFFF             ; s45 = abs mask
    R4_S_MOV_B32_LIT     46, 254                    ; s46 = 254
    R4_S_MOV_B32         47, R_IMM(0)               ; s47 = pass_base = 0

    R4_S_LSHL_B32        48, 43, R_IMM(7)           ; s48 = blk_half * 128
    R4_V_LSHLREV_B32_E32 19, R_IMM(2), 17           ; v19 = lane_id * 4
    R4_V_ADD_NC_U32_E32  19, 48, 19                 ; v19 = lds_rd_base

    R4_S_LSHL_B32        49, 43, R_IMM(4)           ; s49 = blk_half * 16
    R4_V_ADD_NC_U32_E32  18, 49, 18                 ; v18 = blk_fp4_off

.ep_pass:
    R4_S_LSHR_B32        50, 47, R_IMM(3)           ; s50 = target_half = pass_base >> 3
    R4_V_CMP_EQ_U32_E32  50, 2                      ; vcc = (lane_half == target_half)
    R4_S_AND_SAVEEXEC_B32 51, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_lds_wr
    %assign _r 0
    %rep 8
    R4_DS_STORE_B32      16, (64 + _r), (_r * 256)
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_DSCNT      0
.ep_skip_lds_wr:
    R4_S_MOV_B32         S_EXEC_LO, 51
    R4_S_BARRIER                                    ; ONLY barrier in the entire kernel for M<=8!

    R4_S_MOV_B32         52, 44                     ; s52 = r = row_start (0 or 1)
.ep_row_lp:
    R4_S_ADD_CO_U32      53, 47, 52                 ; s53 = global row = pass_base + r
    R4_S_CMP_LT_U32      53, 22                     ; row < M ?
    R4_S_CBRANCH_SCC0    .ep_row_next

    R4_S_LSHL_B32        54, 52, R_IMM(8)           ; s54 = r * 256
    R4_V_ADD_NC_U32_E32  20, 54, 19                 ; v20 = r * 256 + lds_rd_base
    R4_DS_LOAD_B32       3, 20, 0
    R4_S_WAIT_DSCNT      0

    R4_V_AND_B32_E32     4, 45, 3                   ; v4 = abs(x)

    ; 5-step Wave32 XOR bpermute max-abs reduction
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

    R4_V_SUB_NC_U32_E32  11, 46, 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3

    R4_V_LSHRREV_B32_E32 5, R_IMM(28), 3
    R4_V_AND_B32_E32     5, R_IMM(8), 5
    R4_V_AND_B32_E32     4, 45, 3

    R4_V_MOV_B32_E32     6, R_IMM(0)

    R4_S_MOV_B32_LIT     55, 0x3E800000             ; 0.25f
    R4_V_CMP_LT_F32_E32  55, 4
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     55, 0x3F400000             ; 0.75f
    R4_V_CMP_LT_F32_E32  55, 4
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     55, 0x3FA00000             ; 1.25f
    R4_V_CMP_LT_F32_E32  55, 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     55, 0x3FE00000             ; 1.75f
    R4_V_CMP_LT_F32_E32  55, 4
    R4_V_MOV_B32_E32     7, R_IMM(4)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     55, 0x40200000             ; 2.50f
    R4_V_CMP_LT_F32_E32  55, 4
    R4_V_MOV_B32_E32     7, R_IMM(5)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     55, 0x40600000             ; 3.50f
    R4_V_CMP_LT_F32_E32  55, 4
    R4_V_MOV_B32_E32     7, R_IMM(6)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     55, 0x40A00000             ; 5.00f
    R4_V_CMP_LT_F32_E32  55, 4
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
    R4_S_AND_SAVEEXEC_B32 51, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_fp4
    R4_S_MUL_I32         54, 53, 37
    R4_V_ADD_NC_U32_E32  7, 54, 18
    R4_GLOBAL_STORE_B32  7, 6, 4, 0
.ep_skip_fp4:
    R4_S_MOV_B32         S_EXEC_LO, 51

    ; Lane 0 stores 1B e8m0 scale
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 17
    R4_S_AND_SAVEEXEC_B32 51, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ep_skip_sc
    R4_S_MUL_I32         54, 53, 38
    R4_S_ADD_CO_U32      54, 54, 43
    R4_V_MOV_B32_E32     7, 54
    G1250_GLOBAL_STORE_B8 7, 10, 6, 0
.ep_skip_sc:
    R4_S_MOV_B32         S_EXEC_LO, 51

.ep_row_next:
    R4_S_ADD_CO_U32      52, 52, R_IMM(2)
    R4_S_CMP_LT_U32      52, R_IMM(8)
    R4_S_CBRANCH_SCC1    .ep_row_lp

    R4_S_ADD_CO_U32      47, 47, R_IMM(8)
    R4_S_CMP_LT_U32      47, 22
    R4_S_CBRANCH_SCC0    .done
    R4_S_BARRIER
    R4_S_BRANCH          .ep_pass

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
