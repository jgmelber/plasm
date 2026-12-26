; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_postffn_tail_local_b8.asm
; Local L2-Resident Post-FFN Tail (dim = 8192):
; Input-Scaled Zero-Centered post_ffn_norm (32B LDS 8-wave sum_sq)
; + res_gate_ffn (in-place x_hidden update)
; + Optional Next-Layer input_layernorm (zero-centered -> out_bf16)
; Target: gfx1250, Wave32
;
; Paired with k_reduce_lamport_ag_64wg_b128.asm (which writes L2-resident
; in_f32 = ws.x_norm at).
;
; Algorithm (dim = 8192, 1 WG of 256 threads per token, <= 64 VGPRs):
; Each thread tid = 0..255 owns 4 contiguous 8-float chunks:
; Chunk c (c = 0..3): elements [c*2048 + tid*8 .. +7]
; - Phase 3a: Load 32 F32s from in_f32[b, :] -> v[32:63] & 32 BF16 weights
; from post_ffn_w -> v[16:31]; z[j] = (w_post[j] + 1.0f) * x[j];
; 8-wave 32B LDS sum_sq reduction; y[j] = z[j] * rsqrt(sum_sq/8192 + eps_post).
; - Phase 3b: res_gate_ffn: beta = sigmoid(bf16(res_gate_w) * inv_temp),
; alpha = sqrt(max(1 - beta^2, 1e-3)), x_new = alpha * x_old + beta * y;
; stores x_new in-place to x_hidden[b, :] and accumulates sum_sq_next.
; - Phase 3c: If next_inorm_w != 0: zero-centered input_layernorm (eps_next)
; on x_new -> RNE-packed BF16 stored to out_bf16[b, :].
;
; Kernarg (64B, 16B-aligned):
; +0x00: u64 x_hidden (f32[B, 8192], in-place)
; +0x08: u64 in_f32 (f32[B, 8192], L2-resident AG output ws.x_norm)
; +0x10: u64 out_bf16 (bf16[B, 8192], ws.x_bf16; skipped if next_inorm_w == 0)
; +0x18: u64 post_ffn_w (bf16[8192], ZC + input-scaled)
; +0x20: u64 res_gate_w (bf16[8192])
; +0x28: u64 next_inorm_w (bf16[8192] or 0 on L61)
; +0x30: u32 B (1..16)
; +0x34: f32 eps_post (MS_POST_NORM_EPS_F32)
; +0x38: f32 eps_next (MS_RMS_EPS_F32)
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

; Apply exact Muse Spark residual gate to one element (v_gate_f32 in v28):
; x_new = alpha * x_old + beta * y; v2 += x_new^2; v_y_inout = x_new
; Uses: v28 (gate_f32 -> beta), v29 (alpha -> x_new), v30 (rsqrt tmp),
; s19 (inv_temp), s30 (-log2(e)), s31 (0.001f), v2 (sum_sq_next)
%macro G1250_RES_GATE_ELEM 2            ; v_x_old, v_y_inout
    R4_V_MUL_F32_E32     28, 19, 28                 ; v28 = w = gate_w * inv_temp
    R4_V_MUL_F32_E32     28, 30, 28                 ; v28 = -w * log2(e)
    R4_V_EXP_F32_E32     28, R_VSRC(28)             ; v28 = exp(-w)
    R4_V_ADD_F32_E32     28, R_F1, 28               ; v28 = 1.0 + exp(-w)
    R4_V_RCP_F32_E32     28, R_VSRC(28)             ; v28 = beta = sigmoid(w)

    R4_V_MUL_F32_E32     29, R_VSRC(28), 28         ; v29 = beta^2
    R4_V_SUB_F32_E32     29, R_F1, 29               ; v29 = 1.0 - beta^2
    R4_V_MAX_NUM_F32_E32 29, 31, 29                 ; v29 = alpha_sq = max(1 - beta^2, 0.001f)
    R4_V_RSQ_F32_E32     30, R_VSRC(29)             ; v30 = rsqrt(alpha_sq)
    R4_V_MUL_F32_E32     29, R_VSRC(29), 30         ; v29 = alpha

    R4_V_MUL_F32_E32     29, R_VSRC(29), %1         ; v29 = alpha * x_old
    R4_V_FMAC_F32_E32    29, R_VSRC(28), %2         ; v29 = alpha * x_old + beta * y
    R4_V_MOV_B32_E32     %2, R_VSRC(29)             ; v_y_inout = x_new
    R4_V_FMAC_F32_E32    2,  R_VSRC(29), 29         ; v2 += x_new^2
%endmacro

GFX1250_KERNEL_DESC 256, 64, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load all 64B of kernargs:
    ; s[4:5]=x_hidden, s[6:7]=in_f32, s[8:9]=out_bf16, s[10:11]=post_ffn_w
    ; s[12:13]=res_gate_w, s[14:15]=next_inorm_w, s16=B, s17=eps_post,
    ; s18=eps_next, s19=inv_temp
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    ; Record optional next_inorm_w non-null flag (s20 != 0 -> fuse next-layer input_layernorm)
    R4_S_OR_B32          20, 14, 15

    ; Advance per-token pointers:
    ; x_hidden += b * 32768 (b << 15)
    ; in_f32 += b * 32768 (b << 15)
    ; out_bf16 += b * 16384 (b << 14)
    R4_S_LSHL_B32        24, 2, R_IMM(15)
    R4_S_LSHL_B32        25, 2, R_IMM(14)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = &x_hidden[b, 0]
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &in_f32[b, 0]
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9] = &out_bf16[b, 0]

    ; Constants
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask
    R4_S_MOV_B32_LIT     30, 0xBFB8AA3B             ; s30 = -log2(e)
    R4_S_MOV_B32_LIT     31, 0x3A83126F             ; s31 = 0.001f

    ; Precompute thread offsets & wave reduction helpers (v0..v7):
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid * 32 (F32 chunk off)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (BF16 chunk off)
    R4_V_LSHRREV_B32_E32 4, R_IMM(5), 0             ; v4 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     5, R_IMM(31), 0            ; v5 = lane (0..31)
    R4_V_MOV_B32_LIT     6, 0x39000000              ; v6 = 1.0f / 8192.0f (exact 2^-13)
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = 0 (LDS load base)

    ; ========================================================================
    ; Phase 3a: Load L2-resident in_f32 (v[32:63]) + post_ffn_w (v[16:31])
    ; Input-Scaled Zero-Centered post_ffn_norm (eps_post = s17)
    ; z[j] = (w_post[j] + 1.0f) * x[j]; y[j] = z[j] * inv_rms_post
    ; ========================================================================
    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  (32 + _c * 8),     1, 6, (_c * 8192)
    R4_GLOBAL_LOAD_B128  (32 + _c * 8 + 4), 1, 6, (_c * 8192 + 16)
    %assign _c _c + 1
    %endrep

    R4_GLOBAL_LOAD_B128  16, 3, 10, 0               ; post_ffn_w Chunk 0
    R4_GLOBAL_LOAD_B128  20, 3, 10, 4096            ; post_ffn_w Chunk 1
    R4_GLOBAL_LOAD_B128  24, 3, 10, 8192            ; post_ffn_w Chunk 2
    R4_GLOBAL_LOAD_B128  28, 3, 10, 12288           ; post_ffn_w Chunk 3
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), (16 + _d)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     8
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2),     (32 + _d * 2)
    R4_V_AND_B32_E32     8, 29, (16 + _d)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 8
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2 + 1), (32 + _d * 2 + 1)
    %assign _d _d + 1
    %endrep

    ; Reduce sum_sq across 8 Wave32s via 32B LDS (uses v[16:23])
    R4_WAVE32_SUM_F32    2, 16
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st1
    R4_DS_STORE_B32      4, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st1:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       16, 7, 0
    R4_DS_LOAD_B32       17, 7, 4
    R4_DS_LOAD_B32       18, 7, 8
    R4_DS_LOAD_B32       19, 7, 12
    R4_DS_LOAD_B32       20, 7, 16
    R4_DS_LOAD_B32       21, 7, 20
    R4_DS_LOAD_B32       22, 7, 24
    R4_DS_LOAD_B32       23, 7, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; ensure all waves read LDS before 3c reuse

    R4_V_ADD_F32_E32     16, R_VSRC(16), 17
    R4_V_ADD_F32_E32     18, R_VSRC(18), 19
    R4_V_ADD_F32_E32     20, R_VSRC(20), 21
    R4_V_ADD_F32_E32     22, R_VSRC(22), 23
    R4_V_ADD_F32_E32     16, R_VSRC(16), 18
    R4_V_ADD_F32_E32     20, R_VSRC(20), 22
    R4_V_ADD_F32_E32     2,  R_VSRC(16), 20         ; v2 = total sum_sq

    ; inv_rms_post = rsqrt(sum_sq / 8192 + eps_post); y[j] = z[j] * inv_rms_post
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(6), 17
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 32
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; ========================================================================
    ; Phase 3b: res_gate_ffn updating x_hidden[b, :] in-place + sum_sq_next
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq_next = 0.0f

    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  16, 1, 4,  (_c * 8192)         ; x_old[0..3]
    R4_GLOBAL_LOAD_B128  20, 1, 4,  (_c * 8192 + 16)    ; x_old[4..7]
    R4_GLOBAL_LOAD_B128  24, 3, 12, (_c * 4096)         ; res_gate_w[0..7]
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), (24 + _p)
    G1250_RES_GATE_ELEM  (16 + _p * 2),     (32 + _c * 8 + _p * 2)
    R4_V_AND_B32_E32     28, 29, (24 + _p)
    G1250_RES_GATE_ELEM  (16 + _p * 2 + 1), (32 + _c * 8 + _p * 2 + 1)
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8),     4, (_c * 8192)
    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8 + 4), 4, (_c * 8192 + 16)
    %assign _c _c + 1
    %endrep

    ; ========================================================================
    ; Phase 3c: Optional Next-Layer input_layernorm (ZERO_CENTER, eps_next = s18)
    ; -> out_bf16[b, :] if next_inorm_w != 0
    ; ========================================================================
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_WAVE32_SUM_F32    2, 16
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st2
    R4_DS_STORE_B32      4, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st2:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       16, 7, 0
    R4_DS_LOAD_B32       17, 7, 4
    R4_DS_LOAD_B32       18, 7, 8
    R4_DS_LOAD_B32       19, 7, 12
    R4_DS_LOAD_B32       20, 7, 16
    R4_DS_LOAD_B32       21, 7, 20
    R4_DS_LOAD_B32       22, 7, 24
    R4_DS_LOAD_B32       23, 7, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     16, R_VSRC(16), 17
    R4_V_ADD_F32_E32     18, R_VSRC(18), 19
    R4_V_ADD_F32_E32     20, R_VSRC(20), 21
    R4_V_ADD_F32_E32     22, R_VSRC(22), 23
    R4_V_ADD_F32_E32     16, R_VSRC(16), 18
    R4_V_ADD_F32_E32     20, R_VSRC(20), 22
    R4_V_ADD_F32_E32     2,  R_VSRC(16), 20         ; v2 = total sum_sq_next

    ; inv_rms_next = rsqrt(sum_sq_next / 8192 + eps_next)
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(6), 18
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; Load all 32 next_inorm_w BF16 weights into v[16:31]
    R4_GLOBAL_LOAD_B128  16, 3, 14, 0
    R4_GLOBAL_LOAD_B128  20, 3, 14, 4096
    R4_GLOBAL_LOAD_B128  24, 3, 14, 8192
    R4_GLOBAL_LOAD_B128  28, 3, 14, 12288

    ; Drain Phase 3b x_hidden stores (v[32:63]) before mutating v[32:63]
    R4_S_WAIT_STORECNT   0
    R4_S_WAIT_LOADCNT    0

    ; y_next[j] = ((w_next[j] + 1.0f) * x_new[j]) * inv_rms_next -> v[32:63]
    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), (16 + _d)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     8
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     2
    R4_V_AND_B32_E32     8, 29, (16 + _d)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 8
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    ; Non-destructive RNE pack v[32:63] -> v[16:31] and store to out_bf16 (ws.x_bf16)
    %assign _p 0
    %rep 16
    G1250_PACK_2F32_TO_BF16_RO (16 + _p), (32 + _p * 2), (32 + _p * 2 + 1), 8, 9, 10, 28, 29
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 3, 16, 8, 0
    G1250_GLOBAL_STORE_B128 3, 20, 8, 4096
    G1250_GLOBAL_STORE_B128 3, 24, 8, 8192
    G1250_GLOBAL_STORE_B128 3, 28, 8, 12288

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
