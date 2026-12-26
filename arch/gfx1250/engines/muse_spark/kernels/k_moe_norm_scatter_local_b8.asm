; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_norm_scatter_local_b8.asm
; Local Post-Expert RMSNorm + Dynamic-B (B<=16) MoE Weighted Scatter-Accumulate
; -> out_f32 (g_ar_partials[g], ready for 64-WG k_lamport_ar_8gpu_b128 BF16-out)
; Target: gfx1250, Wave32
;
; Algorithm (dim = 4096, 1 WG of 256 threads per token b = 0..B-1):
; Each thread tid (0..255) owns 16 floats in 2 contiguous 8-float chunks:
; - Chunk 0: floats [tid*8 .. tid*8 + 7] (F32 off: tid*32, BF16 off: tid*16)
; - Chunk 1: floats [2048 + tid*8 .. 2048+tid*8+7] (F32 off: tid*32+8192, BF16 off: tid*16+4096)
;
; acc[0..15] = sum_{slot=0..actual_num_slots-1, active_ids[slot]>=0, w_table[slot,b]!=0}
; w_table[slot, b] * rms_norm(eff_w * exp_dn[slot, b, :], eps)
; where eff_w = ((norm_flags & 2) || post_exp_w == 0) ? 1.0f
; : ((norm_flags & 1) ? (post_exp_w + 1.0f) : post_exp_w).
; Supports BOTH F32 (num_slots bit 31 == 0) and BF16 (num_slots bit 31 == 1) exp_dn input.
; If a GPU has 0 active experts for token b, writes +0.0f to out_f32[b, :].
;
; Kernarg (64B, 16B-aligned):
; +0x00: u64 out_f32 (f32[B, 4096], g_ar_partials[g])
; +0x08: u64 exp_dn (f32 or bf16[num_slots, B, 4096], ws.b8_exp_dn)
; +0x10: u64 active_ids (i32[32], ws.b8_active_ids)
; +0x18: u64 w_table (f32[32, B], ws.b8_w_table)
; +0x20: u64 post_exp_w (bf16[4096], or 0 for weightless)
; +0x28: u32 B (1..16)
; +0x2C: u32 num_slots (bits[30:0] = 16 or 24; bit 31 = 1 for BF16 exp_dn input)
; +0x30: f32 eps (MS_POST_NORM_EPS_F32)
; +0x34: u32 norm_flags (bit 0: MS_NORM_ZERO_CENTER, bit 1: MS_NORM_WEIGHTLESS)
; +0x38: u64 _pad (0)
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

GFX1250_KERNEL_DESC 256, 64, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load 64B kernarg:
    ; s[4:5]=out_f32, s[6:7]=exp_dn, s[8:9]=active_ids, s[10:11]=w_table
    ; s[12:13]=post_exp_w, s14=B, s15=num_slots, s16=eps, s17=norm_flags, s[18:19]=_pad
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:
    ; Extract bit 31 of num_slots (s15) -> s3 = bf16_in (0=F32 exp_dn, 1=BF16 exp_dn),
    ; and mask s15 &= 0x7FFFFFFF for the slot loop.
    R4_S_LSHR_B32        3, 15, R_IMM(31)           ; s3 = bf16_in
    R4_S_MOV_B32_LIT     28, 0x7FFFFFFF
    R4_S_AND_B32         15, 15, 28                 ; s15 = actual_num_slots

    ; Compute strides & advance pointers for token b (dim = 4096):
    ; out_row_bytes = 16384 (b << 14)
    ; s28 = dn_row_bytes = 4096 << (2 - bf16_in) (16384 for F32, 8192 for BF16)
    ; s25 = e_stride = B * dn_row_bytes
    ; s26 = w_row_bytes = B * 4
    R4_S_MOV_B32_LIT     24, 4096
    R4_S_SUB_CO_U32      28, R_IMM(2), 3            ; s28 = 2 (F32) or 1 (BF16)
    R4_S_LSHL_B32        28, 24, 28                 ; s28 = dn_row_bytes
    R4_S_MUL_I32         25, 14, 28                 ; s25 = B * dn_row_bytes
    R4_S_LSHL_B32        26, 14, R_IMM(2)           ; s26 = B * 4

    R4_S_LSHL_B32        27, 2, R_IMM(14)           ; s27 = b * 16384
    R4_S_ADD_CO_U32      4, 4, 27
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = &out_f32[b, 0]

    R4_S_MUL_I32         27, 2, 28                  ; s27 = b * dn_row_bytes
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &exp_dn[0, b, 0]

    R4_S_LSHL_B32        27, 2, R_IMM(2)            ; s27 = b * 4
    R4_S_ADD_CO_U32      10, 10, 27
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; s[10:11] = &w_table[0, b]

    ; Precompute thread byte offsets & wave reduction helpers:
    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32 (F32 chunk off)
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16 (BF16 chunk off)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_MOV_B32_LIT     14, 0x39800000             ; v14 = 1.0f / 4096.0f (exact 2^-12)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; Zero 16 F32 accumulators v[32:47]
    %assign _r 32
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; Load post_exp_w weights (or 1.0f if WEIGHTLESS or post_exp_w == 0)
    ; ========================================================================
    R4_S_MOV_B32_LIT     31, 0xFFFF0000             ; s31 = BF16 hi-half mask
    R4_S_AND_B32         28, 17, R_IMM(2)           ; norm_flags & WEIGHTLESS
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .w_weightless
    R4_S_OR_B32          28, 12, 13                 ; post_exp_w == 0?
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_w_bf16

.w_weightless:
    ; WEIGHTLESS: eff_w[0..15] = 1.0f
    %assign _r 16
    %rep 16
    R4_V_MOV_B32_E32     _r, R_F1
    %assign _r _r + 1
    %endrep
    R4_S_BRANCH          .w_ready

.load_w_bf16:
    ; 2x coalesced B128 loads covering 16 BF16 weights (Chunk 0 + Chunk 1)
    R4_GLOBAL_LOAD_B128  2, 11, 12, 0               ; v[2:5] = w[tid*8 .. tid*8+7]
    R4_GLOBAL_LOAD_B128  6, 11, 12, 4096            ; v[6:9] = w[2048 + tid*8 .. +7]
    R4_S_WAIT_LOADCNT    0

    ; Unpack 8 x u32 (16 BF16) -> 16 x F32 in v[16:31]
    %assign _g 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (16 + _g * 2),     R_IMM(16), (2 + _g)
    R4_V_AND_B32_E32     (16 + _g * 2 + 1), 31,        (2 + _g)
    %assign _g _g + 1
    %endrep

    ; If ZERO_CENTER (norm_flags & 1): eff_w[j] += 1.0f
    R4_S_AND_B32         28, 17, R_IMM(1)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .w_ready
    %assign _r 16
    %rep 16
    R4_V_ADD_F32_E32     _r, R_F1, _r
    %assign _r _r + 1
    %endrep

.w_ready:
    ; ========================================================================
    ; Loop over slot = 0 .. actual_num_slots - 1
    ; ========================================================================
    R4_S_MOV_B32         27, R_IMM(0)
.slot_lp:
    R4_S_CMP_LT_U32      27, 15
    R4_S_CBRANCH_SCC0    .slot_done

    ; Check active_ids[slot] >= 0
    R4_S_LOAD_B32        28, 8, 0
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        28, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .slot_next

    ; Load routing weight w_table[slot, b]; skip if == 0.0f
    R4_S_LOAD_B32        29, 10, 0                  ; s29 = route_w (f32)
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_next

    ; Single-pass load of exp_dn[slot, b, 0..4095] into v[48:63]
    ; bf16_in == 0: F32 (4 x B128, 2 chunks of 8 floats)
    ; bf16_in == 1: BF16 (2 x B128 + unpack 8 packed dwords -> 16 F32s)
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_dn_bf16

    R4_GLOBAL_LOAD_B128  48, 1, 6, 0                ; Chunk 0 lo [0..3]
    R4_GLOBAL_LOAD_B128  52, 1, 6, 16               ; Chunk 0 hi [4..7]
    R4_GLOBAL_LOAD_B128  56, 1, 6, 8192             ; Chunk 1 lo [8..11]
    R4_GLOBAL_LOAD_B128  60, 1, 6, 8208             ; Chunk 1 hi [12..15]
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .dn_loaded

.load_dn_bf16:
    R4_GLOBAL_LOAD_B128  2, 11, 6, 0                ; v[2:5] = dn_bf16[tid*8 .. tid*8+7]
    R4_GLOBAL_LOAD_B128  6, 11, 6, 4096             ; v[6:9] = dn_bf16[2048 + tid*8 .. +7]
    R4_S_WAIT_LOADCNT    0

    ; Unpack 8 x u32 (16 BF16) -> 16 x F32 in v[48:63]
    %assign _g 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (48 + _g * 2),     R_IMM(16), (2 + _g)
    R4_V_AND_B32_E32     (48 + _g * 2 + 1), 31,        (2 + _g)
    %assign _g _g + 1
    %endrep
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f

.dn_loaded:
    ; z[j] = eff_w[j] * dn[j]; sum_sq += z[j]^2
    %assign _j 0
    %rep 16
    R4_V_MUL_F32_E32     (48 + _j), R_VSRC(16 + _j), (48 + _j)
    R4_V_FMAC_F32_E32    2, R_VSRC(48 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep

    ; Reduce sum_sq across 8 Wave32s via 32B LDS
    R4_WAVE32_SUM_F32    2, 3
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    R4_DS_LOAD_B32       2, 15, 0
    R4_DS_LOAD_B32       3, 15, 4
    R4_DS_LOAD_B32       4, 15, 8
    R4_DS_LOAD_B32       5, 15, 12
    R4_DS_LOAD_B32       6, 15, 16
    R4_DS_LOAD_B32       7, 15, 20
    R4_DS_LOAD_B32       8, 15, 24
    R4_DS_LOAD_B32       9, 15, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; ensure all waves read LDS before next slot

    R4_V_ADD_F32_E32     2, R_VSRC(2), 3
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     2, R_VSRC(2), 4
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_V_ADD_F32_E32     2, R_VSRC(2), 6            ; v2 = total sum_sq

    ; inv_rms = rsqrt(sum_sq / 4096 + eps); scale = route_w * inv_rms
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 16
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms
    R4_V_MUL_F32_E32     2, 29, 2                   ; v2 = route_w * inv_rms

    ; acc[j] += scale * z[j]
    %assign _j 0
    %rep 16
    R4_V_FMAC_F32_E32    (32 + _j), R_VSRC(2), (48 + _j)
    %assign _j _j + 1
    %endrep

.slot_next:
    R4_S_ADD_CO_U32      8,  8,  R_IMM(4)
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_BRANCH          .slot_lp

.slot_done:
    ; Write 16 accumulated F32s to out_f32[b, :] (4x B128)
    G1250_GLOBAL_STORE_B128 1, 32, 4, 0             ; out_f32[b, tid*8 + 0..3]
    G1250_GLOBAL_STORE_B128 1, 36, 4, 16            ; out_f32[b, tid*8 + 4..7]
    G1250_GLOBAL_STORE_B128 1, 40, 4, 8192          ; out_f32[b, 2048 + tid*8 + 0..3]
    G1250_GLOBAL_STORE_B128 1, 44, 4, 8208          ; out_f32[b, 2048 + tid*8 + 4..7]

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
