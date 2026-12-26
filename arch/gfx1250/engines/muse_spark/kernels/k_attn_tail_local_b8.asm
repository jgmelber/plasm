; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_attn_tail_local_b8.asm
; Local L2-Resident 3-in-1 Fused Attention Tail (post-AR):
; Weightless post_attn_norm (32B LDS 8-wave sum_sq)
; + res_gate_attn (in-place x_hidden update)
; + pre_ffn_norm (zero-centered -> out_bf16 + optional out_f32)
; Target: gfx1250, Wave32
;
; Designed to pair with 64-WG k_lamport_ar_8gpu_b128 (writing L2-resident
; in_f32 = ws.x_norm): replaces the 8-WG XGMI phase of k_lamport_ar_attn_tail_b8
; while keeping all 3 local tail ops fused in a single 64-VGPR kernel.
;
; Algorithm (dim = 8192, 1 WG of 256 threads per token b = 0..B-1):
; Each thread tid (0..255) owns 32 floats in 4 contiguous 8-float chunks:
; - Chunk 0: [tid*8 .. +7] (F32 off: tid*32 + 0, BF16 off: tid*16 + 0)
; - Chunk 1: [2048 + tid*8 .. +7] (F32 off: tid*32 + 8192, BF16 off: tid*16 + 4096)
; - Chunk 2: [4096 + tid*8 .. +7] (F32 off: tid*32 + 16384, BF16 off: tid*16 + 8192)
; - Chunk 3: [6144 + tid*8 .. +7] (F32 off: tid*32 + 24576, BF16 off: tid*16 + 12288)
;
; Phase 1: Load 32 F32s from in_f32[b, :] -> v[32:63] (L2-resident).
; Phase 2: Weightless post_attn_norm on v[32:63] (eps_post, 32B LDS 8-wave sum_sq).
; Phase 3: res_gate_attn: beta = sigmoid(bf16(res_gate_w) * inv_temp),
; alpha = sqrt(max(1 - beta^2, 1e-3)), x_new = alpha * x + beta * y;
; writes x_new to x_hidden[b, :] in-place and accumulates sum_sq_pre.
; Phase 4: Zero-centered pre_ffn_norm (eps_pre, eff_w = pre_ffn_w + 1.0f):
; writes out_bf16[b, :] (RNE BF16) and optional out_f32[b, :] (if non-null).
;
; Kernarg (64B, 16B-aligned):
; +0x00: u64 x_hidden (f32[B, 8192], updated in-place by res_gate_attn)
; +0x08: u64 in_f32 (f32[B, 8192], L2-resident AR output ws.x_norm)
; +0x10: u64 out_bf16 (bf16[B, 8192], pre_ffn_norm BF16 output -> ws.x_bf16)
; +0x18: u64 out_f32 (optional f32[B, 8192]; 0 to skip)
; +0x20: u64 res_gate_w (bf16[8192], res_gate_attn weights)
; +0x28: u64 pre_ffn_w (bf16[8192], pre_ffn_norm weights, zero-centered)
; +0x30: u32 B (1..16)
; +0x34: f32 eps_post (MS_POST_NORM_EPS_F32)
; +0x38: f32 eps_pre (MS_RMS_EPS_F32)
; +0x3C: f32 inv_temp (MS_INV_RES_TEMP_F32)
;
; Launch:
; block_x = 256 (8 Wave32s/WG)
; grid_x = B * 256
; lds_bytes = 32
; vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Normal cached 128-bit global store (verified via llvm-mc --mcpu=gfx1250):
%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Non-destructive RNE pack 2 F32s (vlo, vhi) -> 1 packed BF16 dword (vdst).
; Args: vdst, vlo, vhi, vtmp0, vtmp1, vtmp2, s_bias(0x7FFF), s_himask(0xFFFF0000)
%macro G1250_PACK_2F32_TO_BF16_RO 8
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
%endmacro

; Apply exact Muse Spark residual gate to one element (v_gate_f32 in v20):
; x_new = alpha * x_old + beta * y; v2 += x_new^2; v_y_dst = x_new
; Uses: v20 (gate_f32 -> beta), v21 (alpha -> x_new), v22 (rsqrt tmp),
; s19 (inv_temp), s23 (-log2(e)), s24 (0.001f), v2 (sum_sq_pre)
%macro G1250_RES_GATE_ELEM 2            ; v_x_old, v_y_inout
    R4_V_MUL_F32_E32     20, 19, 20                 ; v20 = w = gate_w * inv_temp
    R4_V_MUL_F32_E32     20, 23, 20                 ; v20 = -w * log2(e)
    R4_V_EXP_F32_E32     20, R_VSRC(20)             ; v20 = exp(-w)
    R4_V_ADD_F32_E32     20, R_F1, 20               ; v20 = 1.0 + exp(-w)
    R4_V_RCP_F32_E32     20, R_VSRC(20)             ; v20 = beta = sigmoid(w)

    R4_V_MUL_F32_E32     21, R_VSRC(20), 20         ; v21 = beta^2
    R4_V_SUB_F32_E32     21, R_F1, 21               ; v21 = 1.0 - beta^2
    R4_V_MAX_NUM_F32_E32 21, 24, 21                 ; v21 = alpha_sq = max(1 - beta^2, 0.001f)
    R4_V_RSQ_F32_E32     22, R_VSRC(21)             ; v22 = rsqrt(alpha_sq)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22         ; v21 = alpha

    R4_V_MUL_F32_E32     21, R_VSRC(21), %1         ; v21 = alpha * x_old
    R4_V_FMAC_F32_E32    21, R_VSRC(20), %2         ; v21 = alpha * x_old + beta * y
    R4_V_MOV_B32_E32     %2, R_VSRC(21)             ; v_y_inout = x_new
    R4_V_FMAC_F32_E32    2,  R_VSRC(21), 21         ; v2 += x_new^2
%endmacro

GFX1250_KERNEL_DESC 256, 64, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load 64B kernarg:
    ; s[4:5]=x_hidden, s[6:7]=in_f32, s[8:9]=out_bf16, s[10:11]=out_f32
    ; s[12:13]=res_gate_w, s[14:15]=pre_ffn_w, s16=B, s17=eps_post, s18=eps_pre, s19=inv_temp
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    ; Record optional out_f32 non-null flag BEFORE advancing s[10:11]
    R4_S_OR_B32          20, 10, 11

    ; Advance per-token pointers:
    ; f32_row_off = b * 32768 (b << 15)
    ; bf16_row_off = b * 16384 (b << 14)
    R4_S_LSHL_B32        25, 2, R_IMM(15)           ; s25 = b * 32768
    R4_S_LSHL_B32        26, 2, R_IMM(14)           ; s26 = b * 16384
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)           ; s[4:5] = &x_hidden[b, 0]
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)           ; s[6:7] = &in_f32[b, 0]
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)           ; s[8:9] = &out_bf16[b, 0]
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; s[10:11] = &out_f32[b, 0]

    ; Precompute thread byte offsets & wave reduction helpers:
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid * 32 (F32 chunk off)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (BF16 chunk off)
    R4_V_LSHRREV_B32_E32 4, R_IMM(5), 0             ; v4 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     5, R_IMM(31), 0            ; v5 = lane (0..31)
    R4_V_MOV_B32_LIT     6, 0x39000000              ; v6 = 1.0f / 8192.0f (exact 2^-13)
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = 0 (LDS load base)

    ; ========================================================================
    ; Phase 1: Load 32 L2-resident F32s from in_f32[b, :] into v[32:63]
    ; ========================================================================
    R4_GLOBAL_LOAD_B128  32, 1, 6, 0                ; Chunk 0 [0..3]
    R4_GLOBAL_LOAD_B128  36, 1, 6, 16               ; Chunk 0 [4..7]
    R4_GLOBAL_LOAD_B128  40, 1, 6, 8192             ; Chunk 1 [8..11]
    R4_GLOBAL_LOAD_B128  44, 1, 6, 8208             ; Chunk 1 [12..15]
    R4_GLOBAL_LOAD_B128  48, 1, 6, 16384            ; Chunk 2 [16..19]
    R4_GLOBAL_LOAD_B128  52, 1, 6, 16400            ; Chunk 2 [20..23]
    R4_GLOBAL_LOAD_B128  56, 1, 6, 24576            ; Chunk 3 [24..27]
    R4_GLOBAL_LOAD_B128  60, 1, 6, 24592            ; Chunk 3 [28..31]

    ; Constants for RNE BF16 pack and res_gate (hidden under load latency)
    R4_S_MOV_B32_LIT     21, 0x00007FFF             ; s21 = RNE rounding bias
    R4_S_MOV_B32_LIT     22, 0xFFFF0000             ; s22 = hi16 mask
    R4_S_MOV_B32_LIT     23, 0xBFB8AA3B             ; s23 = -log2(e) = -1.44269504f
    R4_S_MOV_B32_LIT     24, 0x3A83126F             ; s24 = 0.001f (alpha_sq clamp min)

    R4_S_WAIT_LOADCNT    0

    ; ========================================================================
    ; Phase 2: Weightless post_attn_norm on v[32:63] (eps_post = s17)
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    %assign _j 0
    %rep 32
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _j), (32 + _j)
    %assign _j _j + 1
    %endrep

    ; Reduce sum_sq across 8 Wave32s via 32B LDS
    R4_WAVE32_SUM_F32    2, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st1
    R4_DS_STORE_B32      4, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st1:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_BARRIER

    R4_DS_LOAD_B32       8,  7, 0
    R4_DS_LOAD_B32       9,  7, 4
    R4_DS_LOAD_B32       10, 7, 8
    R4_DS_LOAD_B32       11, 7, 12
    R4_DS_LOAD_B32       12, 7, 16
    R4_DS_LOAD_B32       13, 7, 20
    R4_DS_LOAD_B32       14, 7, 24
    R4_DS_LOAD_B32       15, 7, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; ensure all waves read LDS before Phase 4 reuse

    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     12, R_VSRC(12), 14
    R4_V_ADD_F32_E32     2,  R_VSRC(8),  12         ; v2 = total sum_sq

    ; inv_rms_post = rsqrt(sum_sq / 8192 + eps_post); y[j] = in_f32[j] * inv_rms_post
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(6), 17
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 32
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; ========================================================================
    ; Phase 3: res_gate_attn updating x_hidden[b, :] in-place + sum_sq_pre
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq_pre = 0.0f

    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  8,  1, 4,  (_c * 8192)         ; v[8:11] = x_old[0..3]
    R4_GLOBAL_LOAD_B128  12, 1, 4,  (_c * 8192 + 16)    ; v[12:15] = x_old[4..7]
    R4_GLOBAL_LOAD_B128  16, 3, 12, (_c * 4096)         ; v[16:19] = gate_w_bf16[0..7]
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 20, R_IMM(16), (16 + _p)
    G1250_RES_GATE_ELEM  (8 + _p * 2),     (32 + _c * 8 + _p * 2)
    R4_V_AND_B32_E32     20, 22, (16 + _p)
    G1250_RES_GATE_ELEM  (8 + _p * 2 + 1), (32 + _c * 8 + _p * 2 + 1)
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8),     4, (_c * 8192)
    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8 + 4), 4, (_c * 8192 + 16)
    %assign _c _c + 1
    %endrep

    ; ========================================================================
    ; Phase 4: pre_ffn_norm (ZERO_CENTER, eps_pre = s18) -> out_bf16 + opt out_f32
    ; ========================================================================
    R4_WAVE32_SUM_F32    2, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st2
    R4_DS_STORE_B32      4, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st2:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_BARRIER

    R4_DS_LOAD_B32       8,  7, 0
    R4_DS_LOAD_B32       9,  7, 4
    R4_DS_LOAD_B32       10, 7, 8
    R4_DS_LOAD_B32       11, 7, 12
    R4_DS_LOAD_B32       12, 7, 16
    R4_DS_LOAD_B32       13, 7, 20
    R4_DS_LOAD_B32       14, 7, 24
    R4_DS_LOAD_B32       15, 7, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     12, R_VSRC(12), 14
    R4_V_ADD_F32_E32     2,  R_VSRC(8),  12         ; v2 = total sum_sq_pre

    ; inv_rms_pre = rsqrt(sum_sq_pre / 8192 + eps_pre)
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(6), 18
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; Load all 32 pre_ffn_w BF16 weights into v[16:31]
    R4_GLOBAL_LOAD_B128  16, 3, 14, 0
    R4_GLOBAL_LOAD_B128  20, 3, 14, 4096
    R4_GLOBAL_LOAD_B128  24, 3, 14, 8192
    R4_GLOBAL_LOAD_B128  28, 3, 14, 12288

    ; Drain Phase 3 x_hidden stores (v[32:63]) before mutating v[32:63]
    R4_S_WAIT_STORECNT   0
    R4_S_WAIT_LOADCNT    0

    ; y_pre[j] = ((w_pre[j] + 1.0f) * x_new[j]) * inv_rms_pre -> v[32:63]
    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), (16 + _d)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     8
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     2
    R4_V_AND_B32_E32     8, 22, (16 + _d)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 8
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    ; Optional F32 store to out_f32 if non-null
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_out_f32
    G1250_GLOBAL_STORE_B128 1, 32, 10, 0
    G1250_GLOBAL_STORE_B128 1, 36, 10, 16
    G1250_GLOBAL_STORE_B128 1, 40, 10, 8192
    G1250_GLOBAL_STORE_B128 1, 44, 10, 8208
    G1250_GLOBAL_STORE_B128 1, 48, 10, 16384
    G1250_GLOBAL_STORE_B128 1, 52, 10, 16400
    G1250_GLOBAL_STORE_B128 1, 56, 10, 24576
    G1250_GLOBAL_STORE_B128 1, 60, 10, 24592
.skip_out_f32:

    ; Non-destructive RNE pack v[32:63] -> v[16:31] and store to out_bf16
    %assign _p 0
    %rep 16
    G1250_PACK_2F32_TO_BF16_RO (16 + _p), (32 + _p * 2), (32 + _p * 2 + 1), 8, 9, 10, 21, 22
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 3, 16, 8, 0
    G1250_GLOBAL_STORE_B128 3, 20, 8, 4096
    G1250_GLOBAL_STORE_B128 3, 24, 8, 8192
    G1250_GLOBAL_STORE_B128 3, 28, 8, 12288

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
