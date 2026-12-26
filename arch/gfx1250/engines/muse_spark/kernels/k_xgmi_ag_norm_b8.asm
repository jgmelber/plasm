; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_xgmi_ag_norm_b8.asm
; Symmetric 1-Shot 8-GPU XGMI AllGather + Fused RMSNorm + RNE BF16 Pack
; targeting gfx1250, Wave32
;
; Runs symmetrically on ALL 8 GPUs (g = 0..7) after a single m_xgmi_barrier_all:
; - Gathers 8 per-GPU slices p0..p7 (each f32[B, slice_dim], where
; dim = 8 * slice_dim is 4096 for slice_dim=512 or 8192 for slice_dim=1024)
; directly into VGPRs in ONE XGMI P2P pass (zero second-pass XGMI reads!).
; - Wave32 w = tid >> 5 (0..7) maps 1:1 to source GPU g = w (p_w), so every
; wave uses a single scalar base pointer s[10:11] = p_w with 100% coalesced
; 512B/wave GLOBAL_LOAD_B128 bursts (4 bursts for slice_dim=512, 8 for 1024).
; - Applies exact reference Muse-Spark RMSNorm variants via `flags`:
; flags == 0: standard post-scaled rms_norm(x, eps) * w
; flags & 1 (ZERO_CENTER): eff_w = w + 1.0f (e.g. pre_expert_norm, 4096)
; flags & 2 (WEIGHTLESS): ignore w_bf16, eff_w = 1.0f
; flags & 4 (INPUT_SCALED): z = eff_w * x in Pass 1 (sum_sq = sum(z^2)),
; output z * inv_rms in Pass 2
; (e.g. flags=5 ZC_INSCALED for post_ffn_norm)
; - Writes optional y_f32[B, dim] (if y_f32 != 0) and optional RNE-packed
; y_bf16[B, dim] (if y_bf16 != 0) in a single fused kernel.
;
; Kernarg (128B):
; +0x00: u64 y_bf16 (bf16[B, 8*slice_dim], optional; 0 = skip BF16 store)
; +0x08: u64 y_f32 (f32[B, 8*slice_dim], optional; 0 = skip F32 store)
; +0x10: u64 w_bf16 (bf16[8*slice_dim], ignored if flags & 2)
; +0x18: u64 p0 (f32[B, slice_dim], XGMI P2P slice from GPU 0)
; +0x20: u64 p1 (f32[B, slice_dim], XGMI P2P slice from GPU 1)
; +0x28: u64 p2 (f32[B, slice_dim], XGMI P2P slice from GPU 2)
; +0x30: u64 p3 (f32[B, slice_dim], XGMI P2P slice from GPU 3)
; +0x38: u64 p4 (f32[B, slice_dim], XGMI P2P slice from GPU 4)
; +0x40: u64 p5 (f32[B, slice_dim], XGMI P2P slice from GPU 5)
; +0x48: u64 p6 (f32[B, slice_dim], XGMI P2P slice from GPU 6)
; +0x50: u64 p7 (f32[B, slice_dim], XGMI P2P slice from GPU 7)
; +0x58: u32 slice_dim (512 -> dim=4096, or 1024 -> dim=8192)
; +0x5C: f32 eps (1e-5f or 1e-8f)
; +0x60: u32 flags (bit 0: ZERO_CENTER, bit 1: WEIGHTLESS, bit 2: INPUT_SCALED)
; +0x64: u32 B (batch size, e.g. 1..8)
; +0x68..+0x7F: 24B pad
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; --- Local helper macros (expanded at assembly time) ---

; Pass 1 (INPUT_SCALED): load 4 BF16 weights, optional +1.0f, z = eff_w * x, sum_sq += z^2
%macro AG_P1_SCALE_ACCUM 2          ; vbase, bf16_off
    R4_GLOBAL_LOAD_B64   4, 11, 8, (%2)
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 4
    R4_V_AND_B32_E32     7, 26, 4
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 5
    R4_V_AND_B32_E32     9, 26, 5
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%no_zc
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_ADD_F32_E32     9, R_F1, 9
%%no_zc:
    R4_V_MUL_F32_E32     (%1),     R_VSRC((%1)),     6
    R4_V_MUL_F32_E32     (%1) + 1, R_VSRC((%1) + 1), 7
    R4_V_MUL_F32_E32     (%1) + 2, R_VSRC((%1) + 2), 8
    R4_V_MUL_F32_E32     (%1) + 3, R_VSRC((%1) + 3), 9
    R4_V_FMAC_F32_E32    2, R_VSRC((%1)),     (%1)
    R4_V_FMAC_F32_E32    2, R_VSRC((%1) + 1), (%1) + 1
    R4_V_FMAC_F32_E32    2, R_VSRC((%1) + 2), (%1) + 2
    R4_V_FMAC_F32_E32    2, R_VSRC((%1) + 3), (%1) + 3
%endmacro

; Pass 1 (plain): sum_sq += x^2
%macro AG_P1_PLAIN_ACCUM 1          ; vbase
    R4_V_FMAC_F32_E32    2, R_VSRC((%1)),     (%1)
    R4_V_FMAC_F32_E32    2, R_VSRC((%1) + 1), (%1) + 1
    R4_V_FMAC_F32_E32    2, R_VSRC((%1) + 2), (%1) + 2
    R4_V_FMAC_F32_E32    2, R_VSRC((%1) + 3), (%1) + 3
%endmacro

; Pass 2 output writer: optional F32 store + optional RNE BF16 pack & store
%macro AG_STORE_OUTS 3              ; vbase, f32_off, bf16_off
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_f32
    R4_GLOBAL_STORE_B32  1, (%1),     6, (%2)
    R4_GLOBAL_STORE_B32  1, (%1) + 1, 6, (%2) + 4
    R4_GLOBAL_STORE_B32  1, (%1) + 2, 6, (%2) + 8
    R4_GLOBAL_STORE_B32  1, (%1) + 3, 6, (%2) + 12
%%skip_f32:
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_bf16
    R4_V_LSHRREV_B32_E32 12, R_IMM(16), (%1)
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  6, 27, (%1)
    R4_V_ADD_NC_U32_E32  6, R_VSRC(12), 6
    R4_V_LSHRREV_B32_E32 6, R_IMM(16), 6

    R4_V_LSHRREV_B32_E32 13, R_IMM(16), (%1) + 1
    R4_V_AND_B32_E32     13, R_IMM(1), 13
    R4_V_ADD_NC_U32_E32  7, 27, (%1) + 1
    R4_V_ADD_NC_U32_E32  7, R_VSRC(13), 7
    R4_V_AND_B32_E32     7, 26, 7
    R4_V_OR_B32_E32      6, R_VSRC(6), 7

    R4_V_LSHRREV_B32_E32 12, R_IMM(16), (%1) + 2
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  8, 27, (%1) + 2
    R4_V_ADD_NC_U32_E32  8, R_VSRC(12), 8
    R4_V_LSHRREV_B32_E32 8, R_IMM(16), 8

    R4_V_LSHRREV_B32_E32 13, R_IMM(16), (%1) + 3
    R4_V_AND_B32_E32     13, R_IMM(1), 13
    R4_V_ADD_NC_U32_E32  9, 27, (%1) + 3
    R4_V_ADD_NC_U32_E32  9, R_VSRC(13), 9
    R4_V_AND_B32_E32     9, 26, 9
    R4_V_OR_B32_E32      8, R_VSRC(8), 9

    R4_GLOBAL_STORE_B32  11, 6, 4, (%3)
    R4_GLOBAL_STORE_B32  11, 8, 4, (%3) + 4
%%skip_bf16:
%endmacro

; Pass 2 (already input-scaled or weightless): y = v * inv_rms
%macro AG_P2_NORM_NOWEIGHT 3        ; vbase, f32_off, bf16_off
    R4_V_MUL_F32_E32     (%1),     R_VSRC((%1)),     2
    R4_V_MUL_F32_E32     (%1) + 1, R_VSRC((%1) + 1), 2
    R4_V_MUL_F32_E32     (%1) + 2, R_VSRC((%1) + 2), 2
    R4_V_MUL_F32_E32     (%1) + 3, R_VSRC((%1) + 3), 2
    AG_STORE_OUTS        %1, %2, %3
%endmacro

; Pass 2 (post-scaled with w_bf16): y = (eff_w * x) * inv_rms
%macro AG_P2_NORM_WEIGHTED 3        ; vbase, f32_off, bf16_off
    R4_GLOBAL_LOAD_B64   4, 11, 8, (%3)
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 4
    R4_V_AND_B32_E32     7, 26, 4
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 5
    R4_V_AND_B32_E32     9, 26, 5
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%no_zc
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_ADD_F32_E32     9, R_F1, 9
%%no_zc:
    R4_V_MUL_F32_E32     (%1),     R_VSRC((%1)),     6
    R4_V_MUL_F32_E32     (%1) + 1, R_VSRC((%1) + 1), 7
    R4_V_MUL_F32_E32     (%1) + 2, R_VSRC((%1) + 2), 8
    R4_V_MUL_F32_E32     (%1) + 3, R_VSRC((%1) + 3), 9
    R4_V_MUL_F32_E32     (%1),     R_VSRC((%1)),     2
    R4_V_MUL_F32_E32     (%1) + 1, R_VSRC((%1) + 1), 2
    R4_V_MUL_F32_E32     (%1) + 2, R_VSRC((%1) + 2), 2
    R4_V_MUL_F32_E32     (%1) + 3, R_VSRC((%1) + 3), 2
    AG_STORE_OUTS        %1, %2, %3
%endmacro

GFX1250_KERNEL_DESC 256, 128, 32, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b (token index 0..B-1)

    ; Load outputs, w_bf16, and scalar params
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=y_bf16, s[6:7]=y_f32
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=w_bf16
    R4_S_LOAD_B64        12, 0, 88                  ; s12=slice_dim, s13=eps
    R4_S_LOAD_B64        14, 0, 96                  ; s14=flags, s15=B

    ; Map Wave32 w = tid >> 5 (0..7) -> source GPU slice p_w from kernarg + 0x18 + w*8
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0             ; v1 = wave_id (0..7)
    R4_V_READFIRSTLANE_B32 16, 1                    ; s16 = g = wave_id (uniform per wave)
    R4_S_LSHL_B32        17, 16, R_IMM(3)           ; s17 = g * 8
    R4_S_ADD_CO_U32      17, 17, R_IMM(24)          ; s17 = 0x18 + g * 8
    R4_S_ADD_CO_U32      18, 0, 17                  ; s18 = kernarg_lo + 0x18 + g*8
    R4_S_ADD_CO_CI_U32   19, 1, R_IMM(0)            ; s19 = kernarg_hi + carry
    R4_S_LOAD_B64        10, 18, 0                  ; s[10:11] = p_g
    R4_S_WAIT_KMCNT      0

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      2, 15
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Record non-null output flags BEFORE offsetting pointers
    R4_S_OR_B32          20, 4, 5                   ; s20 != 0 -> write y_bf16
    R4_S_OR_B32          21, 6, 7                   ; s21 != 0 -> write y_f32

    ; Compute per-token & per-wave byte offsets:
    ; p_g += b * slice_dim * 4
    ; y_f32 += (b * 8 + g) * slice_dim * 4
    ; y_bf16 += (b * 8 + g) * slice_dim * 2
    ; w_bf16 += g * slice_dim * 2
    R4_S_LSHL_B32        22, 12, R_IMM(2)           ; s22 = slice_bytes_f32 = slice_dim * 4
    R4_S_LSHL_B32        23, 12, R_IMM(1)           ; s23 = slice_bytes_bf16 = slice_dim * 2
    R4_S_LSHL_B32        25, 12, R_IMM(3)           ; s25 = dim = 8 * slice_dim

    R4_S_MUL_I32         24, 2, 22                  ; s24 = b * slice_bytes_f32
    R4_S_ADD_CO_U32      10, 10, 24                 ; p_g += b * slice_bytes_f32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHL_B32        33, 2, R_IMM(3)            ; s33 = b * 8
    R4_S_ADD_CO_U32      33, 33, 16                 ; s33 = b * 8 + g
    R4_S_MUL_I32         33, 33, 22                 ; s33 = (b * 8 + g) * slice_bytes_f32
    R4_S_ADD_CO_U32      6, 6, 33                   ; y_f32 += (b*8 + g) * slice_bytes_f32
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHR_B32        33, 33, R_IMM(1)           ; s33 = (b * 8 + g) * slice_bytes_bf16
    R4_S_ADD_CO_U32      4, 4, 33                   ; y_bf16 += (b*8 + g) * slice_bytes_bf16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MUL_I32         28, 16, 23                 ; s28 = g * slice_bytes_bf16
    R4_S_ADD_CO_U32      8, 8, 28                   ; w_bf16 += g * slice_bytes_bf16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Per-lane offsets within 128-elem (512B F32 / 256B BF16) wave chunk
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 3             ; v1 = lane * 16 (F32 offset)
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 3            ; v11 = lane * 8 (BF16 offset)

    ; Decode flags & constants
    R4_S_MOV_B32_LIT     26, 0xFFFF0000             ; s26 = BF16 hi-half mask
    R4_S_MOV_B32_LIT     27, 0x00007FFF             ; s27 = BF16 RNE rounding bias
    R4_S_MOV_B32_LIT     29, 512                    ; s29 = 512 (threshold for slice_dim=1024)
    R4_S_AND_B32         31, 14, R_IMM(1)           ; s31 = ZERO_CENTER (flags & 1)
    R4_S_AND_B32         32, 14, R_IMM(2)           ; s32 = WEIGHTLESS (flags & 2)
    R4_S_AND_B32         30, 14, R_IMM(4)           ; s30 = INPUT_SCALED (flags & 4)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wl_not_set
    R4_S_MOV_B32         30, R_IMM(0)               ; WEIGHTLESS overrides INPUT_SCALED
.wl_not_set:

    ; ------------------------------------------------------------------------
    ; Pass 1: 1-Shot XGMI AllGather into VGPRs v[16:31] (+ v[32:47] if 1024)
    ; Issue all GLOBAL_LOAD_B128s back-to-back to hide XGMI latency!
    ; ------------------------------------------------------------------------
    R4_GLOBAL_LOAD_B128  16, 1, 10, 0
    R4_GLOBAL_LOAD_B128  20, 1, 10, 512
    R4_GLOBAL_LOAD_B128  24, 1, 10, 1024
    R4_GLOBAL_LOAD_B128  28, 1, 10, 1536
    R4_S_CMP_LT_U32      29, 12                     ; 512 < slice_dim ?
    R4_S_CBRANCH_SCC0    .ld_wait
    R4_GLOBAL_LOAD_B128  32, 1, 10, 2048
    R4_GLOBAL_LOAD_B128  36, 1, 10, 2560
    R4_GLOBAL_LOAD_B128  40, 1, 10, 3072
    R4_GLOBAL_LOAD_B128  44, 1, 10, 3584
.ld_wait:
    R4_S_WAIT_LOADCNT    0

    ; Accumulate sum_sq (with optional INPUT_SCALED z = eff_w * x)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_plain

    ; INPUT_SCALED path (e.g. post_ffn_norm flags=5)
    AG_P1_SCALE_ACCUM    16, 0
    AG_P1_SCALE_ACCUM    20, 256
    AG_P1_SCALE_ACCUM    24, 512
    AG_P1_SCALE_ACCUM    28, 768
    R4_S_CMP_LT_U32      29, 12
    R4_S_CBRANCH_SCC0    .ss_done
    AG_P1_SCALE_ACCUM    32, 1024
    AG_P1_SCALE_ACCUM    36, 1280
    AG_P1_SCALE_ACCUM    40, 1536
    AG_P1_SCALE_ACCUM    44, 1792
    R4_S_BRANCH          .ss_done

.p1_plain:
    ; Standard / ZERO_CENTER / WEIGHTLESS path (e.g. pre_expert_norm flags=1)
    AG_P1_PLAIN_ACCUM    16
    AG_P1_PLAIN_ACCUM    20
    AG_P1_PLAIN_ACCUM    24
    AG_P1_PLAIN_ACCUM    28
    R4_S_CMP_LT_U32      29, 12
    R4_S_CBRANCH_SCC0    .ss_done
    AG_P1_PLAIN_ACCUM    32
    AG_P1_PLAIN_ACCUM    36
    AG_P1_PLAIN_ACCUM    40
    AG_P1_PLAIN_ACCUM    44

.ss_done:
    ; ------------------------------------------------------------------------
    ; Reduce sum_sq across Wave32 (DPP) + 8 waves (32B LDS) -> inv_rms
    ; ------------------------------------------------------------------------
    R4_WAVE32_SUM_F32    2, 3
    R4_V_LSHRREV_B32_E32 8, R_IMM(5), 0             ; v8 = wave_id (0..7)
    R4_V_AND_B32_E32     9, R_IMM(31), 0            ; v9 = lane (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_st
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 8
    R4_DS_STORE_B32      10, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    ; Every thread sums 8 wave partials from LDS[0..28] -> v2 = total sum_sq
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_DS_LOAD_B32       3, 10, 4
    R4_DS_LOAD_B32       4, 10, 8
    R4_DS_LOAD_B32       5, 10, 12
    R4_DS_LOAD_B32       6, 10, 16
    R4_DS_LOAD_B32       7, 10, 20
    R4_DS_LOAD_B32       8, 10, 24
    R4_DS_LOAD_B32       9, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6

    ; inv_rms = rsqrt(sum_sq / dim + eps), dim = s25 = 8 * slice_dim
    R4_V_CVT_F32_U32_E32 3, 25                      ; v3 = (float)dim
    R4_V_RCP_F32_E32     3, R_VSRC(3)               ; v3 = 1.0f / dim
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(3), 13 ; v2 = sum_sq/dim + eps
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms

    ; ------------------------------------------------------------------------
    ; Pass 2: Normalize in registers + optional F32 & RNE BF16 stores
    ; If INPUT_SCALED (s30 != 0) or WEIGHTLESS (s32 != 0): no weight loads!
    ; ------------------------------------------------------------------------
    R4_S_OR_B32          28, 30, 32
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p2_weighted

    ; No-weight Pass 2 (INPUT_SCALED or WEIGHTLESS)
    AG_P2_NORM_NOWEIGHT  16, 0,    0
    AG_P2_NORM_NOWEIGHT  20, 512,  256
    AG_P2_NORM_NOWEIGHT  24, 1024, 512
    AG_P2_NORM_NOWEIGHT  28, 1536, 768
    R4_S_CMP_LT_U32      29, 12
    R4_S_CBRANCH_SCC0    .done
    AG_P2_NORM_NOWEIGHT  32, 2048, 1024
    AG_P2_NORM_NOWEIGHT  36, 2560, 1280
    AG_P2_NORM_NOWEIGHT  40, 3072, 1536
    AG_P2_NORM_NOWEIGHT  44, 3584, 1792
    R4_S_BRANCH          .done

.p2_weighted:
    ; Post-scaled Pass 2 (standard or ZERO_CENTER, e.g. pre_expert_norm)
    AG_P2_NORM_WEIGHTED  16, 0,    0
    AG_P2_NORM_WEIGHTED  20, 512,  256
    AG_P2_NORM_WEIGHTED  24, 1024, 512
    AG_P2_NORM_WEIGHTED  28, 1536, 768
    R4_S_CMP_LT_U32      29, 12
    R4_S_CBRANCH_SCC0    .done
    AG_P2_NORM_WEIGHTED  32, 2048, 1024
    AG_P2_NORM_WEIGHTED  36, 2560, 1280
    AG_P2_NORM_WEIGHTED  40, 3072, 1536
    AG_P2_NORM_WEIGHTED  44, 3584, 1792

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
