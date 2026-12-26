; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_preexp_norm_q4_local_b8.asm
; Pure-Local 8-WG Split-K Reduce + Pre-Expert Norm + MXFP4/BF16 Tail
; (ZERO Lamport P2P / ZERO SCOPE_SYS — paired with replicated pre_expert_proj!)
; Target: gfx1250, Wave32
;
; Algorithm (dim = 4096, 1 WG of 256 threads per token, 64 VGPRs):
; Each thread tid = 0..255 owns 16 consecutive elements [tid*16 .. +15]:
; - Phase 1: Reduce split_k slices of sk_partials[k, b, col_offset + tid*16 .. +15]
; (row_stride = 4352, col_offset = 256) directly into v[32:47].
; Fast path when split_k == 1 overlaps k=0 loads with pre_norm_w loads!
; - Phase 2 (skipped if pre_norm_w == 0):
; Zero-centered RMSNorm (dim=4096, eps=1e-5, 32B LDS 8-wave reduction):
; sum_sq = sum(x^2);
; inv_rms = rsqrt(sum_sq / 4096.0f + eps);
; y[j] = ((w[j] + 1.0f) * x[j]) * inv_rms in v[32:47].
; - Phase 3a (if out_bf16 != 0, L0/L61):
; Non-destructive RNE pack v[32:47] -> 8 BF16 dwords -> 2x GLOBAL_STORE_B128
; at out_bf16[b, tid*16 .. +15].
; - Phase 3b (if out_fp4 != 0, L1..60):
; 2 adjacent threads {2k, 2k+1} = 1 MXFP4 block of 32 elements:
; - Local max_abs across v[32:47] + 1-step DS_BPERMUTE (lane ^ 1)
; - Exact OCP E8M0 scale: e8m0 = max(exp(max_abs), 3) - 2
; - Branchless nearest-E2M1 quantize into 2 packed u32s (8B) -> out_fp4
; - 2-step DS_BPERMUTE (lane ^ 2, lane ^ 4) packs 4 E8M0 bytes -> lanes
; 0,8,16,24 store 4B to out_scale (ZERO extra LDS!).
;
; Kernarg (64B, 16B-aligned):
; +0x00: u64 out_fp4 (u8[B, 2048] on L1..60; 0 on L0/L61)
; +0x08: u64 out_scale (u8[B, 128] on L1..60; 0 on L0/L61)
; +0x10: u64 out_bf16 (bf16[B, 4096] on L0/L61; 0 on L1..60)
; +0x18: u64 sk_partials (f32[split_k, B, row_stride])
; +0x20: u64 pre_norm_w (bf16[4096], zero-centered, or 0 to skip norm)
; +0x28: u32 B (1..16)
; +0x2C: u32 split_k (1, 2, 4, ...)
; +0x30: u32 row_stride (4352 for Router[256]||PreExp[4096])
; +0x34: u32 col_offset (256)
; +0x38: f32 eps (MS_RMS_EPS_F32)
; +0x3C: u32 _pad (0)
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

; Branchless nearest-E2M1 quantize 1 F32 element into a 4-bit nibble and pack into v_acc.
; Uses: v25 (inv_scale), s22 (0x7FFFFFFF), s[57..63] (7 E2M1 thresholds),
; v[56..62] (int codes 1..7), v[5..8] (scratch)
%macro G1250_QUANT_E2M1_PACK 3          ; v_in, v_acc, shift_bits (0,4,8,...,28)
    R4_V_MUL_F32_E32     5, R_VSRC(25), %1          ; v5 = x * inv_scale
    R4_V_LSHRREV_B32_E32 6, R_IMM(28), 5
    R4_V_AND_B32_E32     6, R_IMM(8), 6             ; v6 = sign bit in bit 3
    R4_V_AND_B32_E32     7, 22, 5                   ; v7 = |x * inv_scale|
    R4_V_MOV_B32_E32     8, R_IMM(0)                ; v8 = mag code (0..7)

    R4_V_CMP_LT_F32_E32  57, 7                      ; 0.25f < mag
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 56           ; 1
    R4_V_CMP_LT_F32_E32  58, 7                      ; 0.75f < mag
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 57           ; 2
    R4_V_CMP_LT_F32_E32  59, 7                      ; 1.25f < mag
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 58           ; 3
    R4_V_CMP_LT_F32_E32  60, 7                      ; 1.75f < mag
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 59           ; 4
    R4_V_CMP_LT_F32_E32  61, 7                      ; 2.50f < mag
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 60           ; 5
    R4_V_CMP_LT_F32_E32  62, 7                      ; 3.50f < mag
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 61           ; 6
    R4_V_CMP_LT_F32_E32  63, 7                      ; 5.00f < mag
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 62           ; 7

    R4_V_OR_B32_E32      8, R_VSRC(6), 8            ; v8 = 4-bit E2M1 nibble
%if %3 == 0
    R4_V_MOV_B32_E32     %2, R_VSRC(8)
%else
    R4_V_LSHLREV_B32_E32 8, R_IMM(%3), 8
    R4_V_OR_B32_E32      %2, R_VSRC(%2), 8
%endif
%endmacro

GFX1250_KERNEL_DESC 256, 64, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load all 64B of kernargs:
    ; s[4:5]=out_fp4, s[6:7]=out_scale, s[8:9]=out_bf16, s[10:11]=sk_partials
    ; s[12:13]=pre_norm_w, s14=B, s15=split_k, s16=row_stride, s17=col_offset, s18=eps
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    ; Record optional output / norm flags
    R4_S_OR_B32          20, 12, 13                 ; s20 != 0 -> run pre_expert_norm
    R4_S_OR_B32          21, 8,  9                  ; s21 != 0 -> store out_bf16
    R4_S_OR_B32          19, 4,  5                  ; s19 != 0 -> quantize & store out_fp4/out_scale

    ; Advance per-token output pointers:
    ; out_fp4 += b * 2048 (b << 11)
    ; out_scale += b * 128 (b << 7)
    ; out_bf16 += b * 8192 (b << 13)
    R4_S_LSHL_B32        24, 2, R_IMM(11)
    R4_S_LSHL_B32        25, 2, R_IMM(7)
    R4_S_LSHL_B32        26, 2, R_IMM(13)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = &out_fp4[b, 0]
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &out_scale[b, 0]
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9] = &out_bf16[b, 0]

    ; Advance sk_partials to &sk_partials[0, b, col_offset]:
    ; row_bytes = row_stride * 4
    ; sk_slice_bytes = B * row_bytes -> s25
    ; off0 = b * row_bytes + col_offset * 4
    R4_S_LSHL_B32        24, 16, R_IMM(2)           ; s24 = row_bytes
    R4_S_MUL_I32         25, 14, 24                 ; s25 = sk_slice_bytes
    R4_S_MUL_I32         26, 2,  24                 ; s26 = b * row_bytes
    R4_S_LSHL_B32        27, 17, R_IMM(2)           ; s27 = col_offset * 4
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; s[10:11] = &sk_partials[0, b, col_offset]

    ; Constants
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask

    ; Precompute thread offsets & wave/lane indices:
    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32 (BF16 off: pre_norm_w & out_bf16)
    R4_V_LSHLREV_B32_E32 3,  R_IMM(6), 0            ; v3 = tid * 64 (F32 off: sk_partials)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_MOV_B32_LIT     14, 0x39800000             ; v14 = 1.0f / 4096.0f (exact 2^-12)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; ========================================================================
    ; Phase 1: Local Split-K Reduction of sk_partials[0..sk-1, b, col_offset + tid*16 .. +15]
    ; ========================================================================
    R4_GLOBAL_LOAD_B128  32, 3, 10, 0
    R4_GLOBAL_LOAD_B128  36, 3, 10, 16
    R4_GLOBAL_LOAD_B128  40, 3, 10, 32
    R4_GLOBAL_LOAD_B128  44, 3, 10, 48

    R4_S_SUB_CO_U32      24, 15, R_IMM(1)           ; s24 = rem = split_k - 1
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

.sk_lp:
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; p_sk += sk_slice_bytes
    R4_GLOBAL_LOAD_B128  16, 3, 10, 0
    R4_GLOBAL_LOAD_B128  20, 3, 10, 16
    R4_GLOBAL_LOAD_B128  24, 3, 10, 32
    R4_GLOBAL_LOAD_B128  28, 3, 10, 48
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 16
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (16 + _j)
    %assign _j _j + 1
    %endrep

    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sk_lp

.sk_done:
    ; ========================================================================
    ; Phase 2: Zero-Centered pre_expert_norm (dim=4096, eps=s18)
    ; Skipped if pre_norm_w == 0!
    ; ========================================================================
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_in_skip_norm

    ; Issue pre_norm_w loads (v[48:55]) overlapped with k=0 loads when sk==1!
    R4_GLOBAL_LOAD_B128  48, 1, 12, 0               ; w_bf16[0..7]
    R4_GLOBAL_LOAD_B128  52, 1, 12, 16              ; w_bf16[8..15]
    R4_S_WAIT_LOADCNT    0

    ; Accumulate sum_sq = sum(x[0..15]^2) in v2
    R4_V_MOV_B32_E32     2, R_IMM(0)
    %assign _j 0
    %rep 16
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _j), (32 + _j)
    %assign _j _j + 1
    %endrep

    ; Reduce sum_sq across 8 Wave32s via 32B LDS (uses v[56:63], preserves v[48:55]!)
    R4_WAVE32_SUM_F32    2, 56
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       56, 15, 0
    R4_DS_LOAD_B32       57, 15, 4
    R4_DS_LOAD_B32       58, 15, 8
    R4_DS_LOAD_B32       59, 15, 12
    R4_DS_LOAD_B32       60, 15, 16
    R4_DS_LOAD_B32       61, 15, 20
    R4_DS_LOAD_B32       62, 15, 24
    R4_DS_LOAD_B32       63, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     56, R_VSRC(56), 57
    R4_V_ADD_F32_E32     58, R_VSRC(58), 59
    R4_V_ADD_F32_E32     60, R_VSRC(60), 61
    R4_V_ADD_F32_E32     62, R_VSRC(62), 63
    R4_V_ADD_F32_E32     56, R_VSRC(56), 58
    R4_V_ADD_F32_E32     60, R_VSRC(60), 62
    R4_V_ADD_F32_E32     2,  R_VSRC(56), 60         ; v2 = total sum_sq

    ; inv_rms = rsqrt(sum_sq / 4096.0f + eps)
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 18
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; Apply y[j] = ((w[j] + 1.0f) * x[j]) * inv_rms
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (48 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     2
    R4_V_AND_B32_E32     4, 29, (48 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .after_norm

.wait_in_skip_norm:
    R4_S_WAIT_LOADCNT    0

.after_norm:
    ; ========================================================================
    ; Phase 3a: Optional BF16 Store (if out_bf16 != 0, e.g. L0/L61 BF16 MoE)
    ; ========================================================================
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_bf16

    ; Non-destructive RNE pack v[32:47] -> v[48:55] and store 32B at out_bf16 + tid*32
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_RO (48 + _p), (32 + _p * 2), (32 + _p * 2 + 1), 4, 5, 6, 28, 29
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, 48, 8, 0             ; out_bf16[b, tid*16 + 0..7]
    G1250_GLOBAL_STORE_B128 1, 52, 8, 16            ; out_bf16[b, tid*16 + 8..15]

.skip_bf16:
    ; ========================================================================
    ; Phase 3b: Optional OCP MXFP4 Quant + Store (if out_fp4 != 0, L1..60)
    ; Preserves v[48:55] in case out_bf16 stores are still in flight!
    ; ========================================================================
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_MOV_B32_LIT     22, 0x7FFFFFFF             ; s22 = abs mask

    ; Local max_abs across this thread's 16 elements v[32:47] -> v4
    R4_V_AND_B32_E32     4, 22, 32
    %assign _j 1
    %rep 15
    R4_V_AND_B32_E32     5, 22, (32 + _j)
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 5
    %assign _j _j + 1
    %endrep

    ; 1-step DS_BPERMUTE (lane ^ 1) -> 32-element MXFP4 block max_abs in v4
    R4_V_XOR_B32_E32     5, R_IMM(1), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 6

    ; Compute OCP MXFP4 E8M0 shared exponent (exact match to k_quant_mxfp4.asm):
    ; e8m0 = max(bits(max_abs) >> 23, 3) - 2 (in [1..253])
    ; inv_scale_f32 = (254 - e8m0) << 23
    R4_V_LSHRREV_B32_E32 24, R_IMM(23), 4           ; v24 = biased exp (0..255)
    R4_V_MOV_B32_E32     5, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 24               ; vcc = (v24 >= 3)
    R4_V_CNDMASK_B32_E32 24, R_VSRC(5), 24          ; v24 = max(v24, 3)
    R4_V_MOV_B32_E32     5, R_IMM(2)
    R4_V_SUB_NC_U32_E32  24, R_VSRC(24), 5          ; v24 = e8m0 (1..253)

    R4_S_MOV_B32_LIT     23, 254
    R4_V_SUB_NC_U32_E32  25, 23, 24                 ; v25 = 254 - e8m0
    R4_V_LSHLREV_B32_E32 25, R_IMM(23), 25          ; v25 = inv_scale_f32

    ; Preload 7 E2M1 thresholds in s[57:63] and 7 mag codes (1..7) in v[56:62]
    R4_S_MOV_B32_LIT     57, 0x3E800000             ; 0.25f
    R4_S_MOV_B32_LIT     58, 0x3F400000             ; 0.75f
    R4_S_MOV_B32_LIT     59, 0x3FA00000             ; 1.25f
    R4_S_MOV_B32_LIT     60, 0x3FE00000             ; 1.75f
    R4_S_MOV_B32_LIT     61, 0x40200000             ; 2.50f
    R4_S_MOV_B32_LIT     62, 0x40600000             ; 3.50f
    R4_S_MOV_B32_LIT     63, 0x40A00000             ; 5.00f
    R4_V_MOV_B32_E32     56, R_IMM(1)
    R4_V_MOV_B32_E32     57, R_IMM(2)
    R4_V_MOV_B32_E32     58, R_IMM(3)
    R4_V_MOV_B32_E32     59, R_IMM(4)
    R4_V_MOV_B32_E32     60, R_IMM(5)
    R4_V_MOV_B32_E32     61, R_IMM(6)
    R4_V_MOV_B32_E32     62, R_IMM(7)

    ; Quantize elements 0..7 -> packed u32 in v26 (low nibble = even elem)
    %assign _j 0
    %rep 8
    G1250_QUANT_E2M1_PACK (32 + _j), 26, (_j * 4)
    %assign _j _j + 1
    %endrep

    ; Quantize elements 8..15 -> packed u32 in v27
    %assign _j 0
    %rep 8
    G1250_QUANT_E2M1_PACK (40 + _j), 27, (_j * 4)
    %assign _j _j + 1
    %endrep

    ; Store 8 bytes (16 FP4 nibbles) to out_fp4[b, tid*8 .. +7]
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0             ; v5 = tid * 8
    R4_GLOBAL_STORE_B32  5, 26, 4, 0
    R4_GLOBAL_STORE_B32  5, 27, 4, 4

    ; Pack 4 E8M0 scale bytes from lanes {8m+0, 8m+2, 8m+4, 8m+6} into lanes 0,8,16,24
    R4_V_XOR_B32_E32     5, R_IMM(2), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 24
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 6, R_IMM(8), 6
    R4_V_OR_B32_E32      24, R_VSRC(24), 6

    R4_V_XOR_B32_E32     5, R_IMM(4), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 24
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6
    R4_V_OR_B32_E32      24, R_VSRC(24), 6

    ; Lanes 0, 8, 16, 24 write 4 E8M0 bytes to out_scale[b, tid >> 1]
    R4_V_AND_B32_E32     5, R_IMM(7), 13            ; lane & 7
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_scale_st
    R4_V_LSHRREV_B32_E32 5, R_IMM(1), 0             ; tid >> 1 (0, 4, 8, ..., 124)
    R4_GLOBAL_STORE_B32  5, 24, 6, 0
.skip_scale_st:
    R4_S_MOV_B32         S_EXEC_LO, 24

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
