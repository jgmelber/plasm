; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_moe_finalize_8gpu_b128.asm
; Fused Post-Expert RMSNorm + Dynamic-B (B<=16) MoE Scatter-Accumulate + Zero-Barrier
; 8-GPU Lamport Data-as-Flag Push-Memory AllReduce (Wide B128 BF16)
; Target: gfx1250, Wave32
;
; Eliminates:
; 1) Intermediate g_ar_partials[g] HBM4 write & read between
; k_moe_b8_norm_scatter and k_lamport_ar_8gpu_b128
; 2) Inter-kernel dispatch/barrier gap on all 62 MoE layers
; 3) Optional: fuses local F32->BF16 cast (ws.moe_pre -> ws.x_bf16) when
; out_bf16 != 0 (pass 0 to skip BF16 output)
;
; Algorithm (dim = 4096, 1 WG of 256 threads per token b = 0..B-1):
; Each thread tid (0..255) owns 16 floats in 2 contiguous 8-float chunks:
; - Chunk 0: floats [tid*8 .. tid*8 + 7] (F32 off: tid*32, BF16 off: tid*16)
; - Chunk 1: floats [2048 + tid*8 .. 2048+tid*8+7] (F32 off: tid*32+8192, BF16 off: tid*16+4096)
; Phase 0 (Local Norm + Scatter, 1 WG/token, 32B LDS 8-wave sum_sq reduce):
; acc[0..15] = sum_{slot=0..num_slots-1, active_ids[slot]>=0, w_table[slot,b]!=0}
; w_table[slot, b] * rms_norm(eff_w * dn[slot, b, :], eps)
; where eff_w = (flags & 2) ? 1.0f : ((flags & 1) ? (w_norm + 1.0f) : w_norm).
; If a GPU has 0 active experts for token b, acc[0..15] = +0.0f (valid non-sentinel).
; Phase 1-2 (2-Level DPX+XGMI Split-Half Lamport AllReduce, ZERO WG barriers):
; Even rank owns Half 0 (Chunk 0: +0); Odd rank owns Half 1 (Chunk 1: +4096).
; Step 1 (Intra-package DPX, twin = r ^ 1): push non-owned half to inbox[twin] slot r,
; spin-wait own inbox slot twin for owned half, F32-reduce owned_half += twin.
; Step 2 (Inter-package 4-way XGMI, rotated p1=(r+2)&7, p2=(r+4)&7, p3=(r+6)&7):
; push reduced owned half to p1,p2,p3 slot r, spin-wait own inbox slots p1,p2,p3,
; F32-reduce owned_half += p1 + p2 + p3 (4x less inter-package XGMI traffic!).
; Step 3 (Intra-package DPX broadcast, twin = r ^ 1): push fully-reduced owned half
; to inbox[twin] slot twin, spin-wait own inbox slot r for twin's fully-reduced
; non-owned half. All 5 used slots {twin, p1, p2, p3, r} are 100% disjoint!
; Phase 3 (Output + Optional BF16 Output + Clean 5 Used Half-Slots in (c+2)%3):
; Writes 16 reduced F32s to out_f32[b, :] (4x GLOBAL_STORE_B128), optionally
; RNE-packs and writes 16 BF16s to out_bf16[b, :] (2x GLOBAL_STORE_B128) if
; out_bf16 != 0, resets ONLY the 5 used half-slots in own inbox's clr_slot
; ((c+2)%3) to {0x80008000 x 4} , and waits storecnt 0.
;
; Deadlock Freedom (8x gfx1250):
; - Grid is B WGs (e.g. 8-16 WGs x 8 waves = 64-128 Wave32s/GPU at 64 VGPRs, 32B LDS),
; all simultaneously resident on gfx1250 256+ CUs.
; - WG barriers (R4_S_BARRIER) occur ONLY in Phase 0 (local scalar branches).
; - All 8 GPUs push to all 8 peers before spinning, using the exact 3-slot
; Lamport inbox ring (g_lamp_ar4k_inboxes, 3 * 8 * (B * 4096 * 2) bytes/GPU).
;
; Kernarg (144B, 16B-aligned):
; +0x00: u64 out_f32 (f32[B, 4096], e.g. ws.moe_pre)
; +0x08: u64 dn_base (f32[num_slots, B, 4096], or bf16[num_slots, B, 4096] when +0x3C bit 31=1)
; +0x10: u64 w_norm_bf16 (bf16[4096] post_expert_norm weights)
; +0x18: u64 active_ids (i32[num_slots]: e if active, -1 if inactive)
; +0x20: u64 w_table (f32[num_slots, B]: routing weight for (slot, b))
; +0x28: u64 out_bf16 (optional bf16[B, 4096], e.g. ws.x_bf16; 0 to skip)
; +0x30: u32 dim (4096)
; +0x34: f32 eps (1e-8f)
; +0x38: u32 B (dynamic batch size, e.g. 8 or 16)
; +0x3C: u32 num_slots (bits [30:0]: 16 or 32; bit 31 (0x80000000): 0=F32 dn_base, 1=BF16 dn_base)
; +0x40: u32 flags (bit 0: ZERO_CENTER -> w+1.0, bit 1: WEIGHTLESS -> 1.0)
; +0x44: u32 my_rank (0..7)
; +0x48: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * dim * 2))
; +0x4C: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * dim * 2))
; +0x50: u64 inbox_p0 (GPU 0 3-slot Lamport inbox base)
; +0x58: u64 inbox_p1 (GPU 1 3-slot Lamport inbox base)
; +0x60: u64 inbox_p2 (GPU 2 3-slot Lamport inbox base)
; +0x68: u64 inbox_p3 (GPU 3 3-slot Lamport inbox base)
; +0x70: u64 inbox_p4 (GPU 4 3-slot Lamport inbox base)
; +0x78: u64 inbox_p5 (GPU 5 3-slot Lamport inbox base)
; +0x80: u64 inbox_p6 (GPU 6 3-slot Lamport inbox base)
; +0x88: u64 inbox_p7 (GPU 7 3-slot Lamport inbox base)
;
; Launch:
; block_x = 256 (8 Wave32s/WG)
; grid_x = B * 256 (e.g. 8*256=2048 for B=8, 16*256=4096 for B=16)
; lds_bytes = 32
; vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; 2x Byte-Reduction via Per-Wave32 Dynamic OCP FP8 E4M3FN on Inter-Package XGMI Leg
; Set to 0 to revert to exact BF16 inter-package for instant A/B testing.
%ifndef LAMP_INTER_FP8
%define LAMP_INTER_FP8 0
%endif

; GFX1250 coherent system-bypass global load/store:
; dw1[21:20] = TH_BYPASS (3), dw1[19:18] = SCOPE_SYS (3) -> 0x003C0000
%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B32_SYS 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_SYS 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B64_SYS 4      ; vdst (2 regs), vaddr, saddr, offset
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64_SYS 4     ; vaddr, vdata (2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4    ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Normal cached 128-bit global store (verified via llvm-mc --mcpu=gfx1250):
%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Convert 2 F32s (vlo, vhi) -> RNE BF16, sanitize -0.0 (0x8000 -> 0x0000), pack -> vdst.
; Mutates vlo and vhi in place.
; Args: vdst, vlo, vhi, vtmp0, vtmp1, s_bias(0x7FFF), s_himask(0xFFFF0000), s_losent(0x8000), s_hisent(0x80000000)
%macro G1250_PACK_2F32_TO_BF16_SANITIZED 9
    ; lo: RNE -> bits [15:0], sanitize 0x00008000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %2, %6, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_NE_U32_E32  %8, %2
    R4_V_CNDMASK_B32_E32 %2, R_IMM(0), %2

    ; hi: RNE -> bits [31:16], sanitize 0x80000000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %3, %6, %3
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_AND_B32_E32     %3, %7, %3
    R4_V_CMP_NE_U32_E32  %9, %3
    R4_V_CNDMASK_B32_E32 %3, R_IMM(0), %3

    ; Pack (bf16_hi << 16) | bf16_lo
    R4_V_OR_B32_E32      %1, R_VSRC(%2), %3
%endmacro

; Non-destructive RNE pack 2 F32s (vlo, vhi) -> sanitized BF16 dword (vdst).
; Does NOT mutate vlo or vhi; sanitizes -0.0 (0x8000 -> 0x0000) in both halves.
; Args: vdst, vlo, vhi, vtmp0, vtmp1, vtmp2, s_bias(0x7FFF), s_himask(0xFFFF0000), s_losent(0x8000), s_hisent(0x80000000)
%macro G1250_PACK_2F32_TO_BF16_SANITIZED_RO 10
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4
    R4_V_CMP_NE_U32_E32  %9, %4
    R4_V_CNDMASK_B32_E32 %4, R_IMM(0), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6
    R4_V_CMP_NE_U32_E32  %10, %6
    R4_V_CNDMASK_B32_E32 %6, R_IMM(0), %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
%endmacro

%if LAMP_INTER_FP8
; 5-step register-only Wave32 max_abs butterfly reduction via ds_bpermute (0 LDS!).
%macro G1250_WAVE32_MAX_F32 4           ; v_val, v_lane, v_t0, v_t1
    %assign _xor 1
    %rep 5
    R4_V_XOR_B32_E32     %3, R_IMM(_xor), %2
    R4_V_LSHLREV_B32_E32 %3, R_IMM(2), %3
    R4_DS_BPERMUTE_B32   %4, %3, %1
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 %1, R_VSRC(%1), %4
    %assign _xor _xor * 2
    %endrep
%endmacro

; Non-destructive F32 * s69(inv_S) -> sanitized OCP E4M3FN byte in %1 (0x80 -> 0x00).
; Expects SGPRs: s56=0x7FFFFFFF, s57=448.0f, s58=512.0f, s59=0xC407FFFF,
; s60=0x3C800000, s61=0x00000080, s69=inv_S
%macro G1250_F32_TO_FP8_SANITIZED_RO 5  ; v_out, v_src, v_t0, v_t1, v_t2
    R4_V_MUL_F32_E32     %1, 69, %2
    R4_V_LSHRREV_B32_E32 %3, R_IMM(24), %1
    R4_V_AND_B32_E32     %3, 61, %3
    R4_V_AND_B32_E32     %4, 56, %1
    R4_V_MIN_NUM_F32_E32 %4, 57, %4

    R4_V_MUL_F32_E32     %5, 58, %4
    R4_V_RNDNE_F32_E32   %5, R_VSRC(%5)
    R4_V_CVT_I32_F32_E32 %5, R_VSRC(%5)

    R4_V_LSHRREV_B32_E32 %1, R_IMM(20), %4
    R4_V_AND_B32_E32     %1, R_IMM(1), %1
    R4_V_ADD_NC_U32_E32  %1, R_VSRC(%1), %4
    R4_V_ADD_NC_U32_E32  %1, 59, %1
    R4_V_LSHRREV_B32_E32 %1, R_IMM(20), %1

    R4_V_CMP_LE_U32_E32  60, %4
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%5), %1
    R4_V_OR_B32_E32      %1, R_VSRC(%3), %1

    ; Sanitize -0.0 (0x80 -> 0x00) so NO valid FP8 byte ever equals 0x80
    R4_V_CMP_NE_U32_E32  61, %1
    R4_V_CNDMASK_B32_E32 %1, R_IMM(0), %1
%endmacro

; Pack 4 F32s (read-only) -> 4 sanitized FP8 bytes in vdst (uses temps v48..v51)
%macro G1250_PACK_4F32_TO_FP8_RO 5      ; vdst, v0, v1, v2, v3
    G1250_F32_TO_FP8_SANITIZED_RO %1, %2, 49, 50, 51
    G1250_F32_TO_FP8_SANITIZED_RO 48, %3, 49, 50, 51
    R4_V_LSHLREV_B32_E32 48, R_IMM(8), 48
    R4_V_OR_B32_E32      %1, R_VSRC(%1), 48
    G1250_F32_TO_FP8_SANITIZED_RO 48, %4, 49, 50, 51
    R4_V_LSHLREV_B32_E32 48, R_IMM(16), 48
    R4_V_OR_B32_E32      %1, R_VSRC(%1), 48
    G1250_F32_TO_FP8_SANITIZED_RO 48, %5, 49, 50, 51
    R4_V_LSHLREV_B32_E32 48, R_IMM(24), 48
    R4_V_OR_B32_E32      %1, R_VSRC(%1), 48
%endmacro

; Unpack 1 OCP E4M3FN byte (byte_idx 0..3 of v_dw) -> F32 and FMAC: v_acc += s68 * val.
; Uses temps v48..v51.
; Expects SGPRs: s31=0x80000000, s62=0x000003C0, s63=0x3B000000, s64=0x0000007F, s68=scale_f32
%macro G1250_UNPACK_FP8_BYTE_FMAC 3     ; v_acc, v_dw, byte_idx (0..3)
%if %3 == 0
    R4_V_LSHLREV_B32_E32 48, R_IMM(24), %2
    R4_V_AND_B32_E32     48, 31, 48
    R4_V_AND_B32_E32     49, 64, %2
%elif %3 == 1
    R4_V_LSHLREV_B32_E32 48, R_IMM(16), %2
    R4_V_AND_B32_E32     48, 31, 48
    R4_V_LSHRREV_B32_E32 49, R_IMM(8), %2
    R4_V_AND_B32_E32     49, 64, 49
%elif %3 == 2
    R4_V_LSHLREV_B32_E32 48, R_IMM(8), %2
    R4_V_AND_B32_E32     48, 31, 48
    R4_V_LSHRREV_B32_E32 49, R_IMM(16), %2
    R4_V_AND_B32_E32     49, 64, 49
%else
    R4_V_AND_B32_E32     48, 31, %2
    R4_V_LSHRREV_B32_E32 49, R_IMM(24), %2
    R4_V_AND_B32_E32     49, 64, 49
%endif
    R4_V_ADD_NC_U32_E32  50, 62, 49
    R4_V_LSHLREV_B32_E32 50, R_IMM(20), 50
    R4_V_CVT_F32_U32_E32 51, R_VSRC(49)
    R4_V_MUL_F32_E32     51, 63, 51
    R4_V_CMP_LT_U32_E32  R_IMM(7), 49
    R4_V_CNDMASK_B32_E32 50, R_VSRC(51), 50
    R4_V_OR_B32_E32      50, R_VSRC(48), 50
    R4_V_FMAC_F32_E32    %1, 68, 50
%endmacro
%endif

; 2-Level DPX+XGMI Split-Half Lamport AllReduce (dim=4096, 1 chunk per half):
; %1 = tag (even/odd)
; %2 = own_f32_base (32 for even, 40 for odd)
; %3 = non_f32_base (40 for even, 32 for odd)
; %4 = own_off (0 for even, 4096 for odd)
; %5 = non_off (4096 for even, 0 for odd)
; Uses: s[32:33]=inbox[twin], s[34:35]=inbox[p1], s[36:37]=inbox[p2], s[38:39]=inbox[p3],
; s[48:49]=inbox[my_rank], s40=twin, s41=p1, s21=my_rank, s22=cur_slot_bytes,
; s51=msg_bytes, s52=timeout, v10=bf16_msg_off, v3=push_off(my_rank -> twin)
%macro G1250_AR4K_2LEVEL 5
    ; --- Step 1: Intra-package DPX exchange (twin = my_rank ^ 1) ---
    ; Pack non-owned half (v[%3..+7]) -> v[4:7] (destructive; overwritten in Step 3)
    G1250_PACK_2F32_TO_BF16_SANITIZED 4, (%3 + 0), (%3 + 1), 2, 8, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 5, (%3 + 2), (%3 + 3), 2, 8, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 6, (%3 + 4), (%3 + 5), 2, 8, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 7, (%3 + 6), (%3 + 7), 2, 8, 28, 29, 30, 31

    ; Push non-owned half to inbox[twin] at slot src=my_rank, off=%5
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 32, (%5)

    ; Spin-wait own inbox at slot src=twin, off=%4 for twin's owned-half contribution
    R4_S_MUL_I32         24, 40, 51                 ; s24 = twin * msg_bytes
    R4_S_ADD_CO_U32      24, 22, 24                 ; s24 = cur_slot_bytes + twin * msg_bytes
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = twin slot off
.s1_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 16, 9, 48, (%4)
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (48 + _p * 2),     R_IMM(16), (16 + _p)
    R4_V_CMP_EQ_U32_E32  31, (48 + _p * 2)
    R4_S_CBRANCH_VCCNZ   .s1_delay_%1
    R4_V_AND_B32_E32     (48 + _p * 2 + 1), 29,        (16 + _p)
    R4_V_CMP_EQ_U32_E32  31, (48 + _p * 2 + 1)
    R4_S_CBRANCH_VCCNZ   .s1_delay_%1
    %assign _p _p + 1
    %endrep
    R4_S_BRANCH          .s1_got_%1

.s1_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s1_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s1_got_%1:
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (%2 + _j), R_VSRC(%2 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep

    ; --- Step 2: Inter-package 4-way XGMI AllReduce on owned half (rotated p1,p2,p3) ---
%if LAMP_INTER_FP8
    ; Per-Wave32 dynamic E8M0 scale + OCP FP8 E4M3FN (2x inter-package byte reduction!)
    ; 1) Local max_abs across owned 8 F32s -> v48, then 5-step Wave32 ds_bpermute max
    R4_V_AND_B32_E32     48, 56, (%2 + 0)
    %assign _j 1
    %rep 7
    R4_V_AND_B32_E32     49, 56, (%2 + _j)
    R4_V_MAX_NUM_F32_E32 48, R_VSRC(48), 49
    %assign _j _j + 1
    %endrep
    G1250_WAVE32_MAX_F32 48, 13, 49, 50

    ; 2) Scalar E8M0 power-of-2 scale: e8m0 = clamp((exp(wave_max) - 7), 1, 248)
    R4_V_READFIRSTLANE_B32 68, 48
    R4_S_LSHR_B32        68, 68, R_IMM(23)
    R4_S_CMP_LT_U32      68, R_IMM(8)
    R4_S_CBRANCH_SCC0    .s2_exp_ok_%1
    R4_S_MOV_B32         68, R_IMM(8)
.s2_exp_ok_%1:
    R4_S_SUB_CO_U32      68, 68, R_IMM(7)           ; s68 = e8m0 (1..248, never 0x80008000!)
    R4_S_MOV_B32_LIT     69, 254
    R4_S_SUB_CO_U32      69, 69, 68
    R4_S_LSHL_B32        69, 69, R_IMM(23)          ; s69 = inv_S = 2^(127 - e8m0)

    ; 3) Non-destructively pack 8 F32s -> 2 sanitized FP8 dwords in v[20:21] (8B = 1x B64_SYS!)
    G1250_PACK_4F32_TO_FP8_RO 20, (%2 + 0), (%2 + 1), (%2 + 2), (%2 + 3)
    G1250_PACK_4F32_TO_FP8_RO 21, (%2 + 4), (%2 + 5), (%2 + 6), (%2 + 7)

    ; 4) Push 8B FP8 payload (1x B64_SYS per peer) + lane-0 4B E8M0 scale (1x B32_SYS per peer)
    ; Payload at [own_off + 0..2047], 8 wave scales at [own_off + 2048 + wave_id*4]
    R4_S_MUL_I32         24, 21, 51                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 22, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  23, 24, 28                 ; v23 = FP8 payload push off (+ b*8192 + tid*8)
    G1250_GLOBAL_STORE_B64_SYS 23, 20, 34, (%4)
    G1250_GLOBAL_STORE_B64_SYS 23, 20, 36, (%4)
    G1250_GLOBAL_STORE_B64_SYS 23, 20, 38, (%4)

    R4_V_MOV_B32_E32     22, 68                     ; v22 = {e8m0, 0, 0, 0}
    R4_S_ADD_CO_U32      24, 24, 70                 ; s24 += b * 8192
    R4_V_ADD_NC_U32_E32  24, 24, 12                 ; v24 = scale push off (+ wave_id*4)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13               ; lane 0 only
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .s2_skip_sc_st_%1
    G1250_GLOBAL_STORE_B32_SYS 24, 22, 34, (%4 + 2048)
    G1250_GLOBAL_STORE_B32_SYS 24, 22, 36, (%4 + 2048)
    G1250_GLOBAL_STORE_B32_SYS 24, 22, 38, (%4 + 2048)
.s2_skip_sc_st_%1:
    R4_S_MOV_B32         S_EXEC_LO, 25

    ; 5) Spin-wait own inbox at slots p1, p2, p3 for FP8 payload (1x B64_SYS) + wave scale (1x B32_SYS)
    R4_S_MOV_B32         26, 41                     ; s26 = peer_rank = p1
    R4_S_MOV_B32         25, R_IMM(3)               ; s25 = 3 same-parity peers
.s2_peer_lp_%1:
    R4_S_MUL_I32         24, 26, 51
    R4_S_ADD_CO_U32      24, 22, 24                 ; s24 = cur_slot + peer * msg_bytes
    R4_V_ADD_NC_U32_E32  9,  24, 28                 ; v9 = FP8 payload recv off (+ b*8192 + tid*8)
    R4_S_ADD_CO_U32      24, 24, 70                 ; s24 += b * 8192
    R4_V_ADD_NC_U32_E32  26, 24, 12                 ; v26 = scale recv off (+ wave_id*4)
.s2_spin_%1:
    G1250_GLOBAL_LOAD_B64_SYS 16, 9,  48, (%4)
    G1250_GLOBAL_LOAD_B32_SYS 18, 26, 48, (%4 + 2048)
    R4_S_WAIT_LOADCNT    0

    ; Check scale dword != 0x80008000 and bytes 1 & 3 of both payload dwords != 0x80
    R4_V_CMP_EQ_U32_E32  67, 18
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    %assign _d 0
    %rep 2
    R4_V_AND_B32_E32     48, 65, (16 + _d)          ; byte 1
    R4_V_CMP_EQ_U32_E32  30, 48                     ; == 0x00008000?
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    R4_V_AND_B32_E32     48, 66, (16 + _d)          ; byte 3
    R4_V_CMP_EQ_U32_E32  31, 48                     ; == 0x80000000?
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s2_got_%1

.s2_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s2_got_%1:
    ; Reconstruct F32 scale S = e8m0 << 23 in s68, unpack 8 FP8 bytes & FMAC into owned_half
    R4_V_READFIRSTLANE_B32 68, 18
    R4_S_LSHL_B32        68, 68, R_IMM(23)          ; s68 = S = 2^(e8m0 - 127)
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + 0), 16, 0
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + 1), 16, 1
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + 2), 16, 2
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + 3), 16, 3
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + 4), 17, 0
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + 5), 17, 1
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + 6), 17, 2
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + 7), 17, 3

    R4_S_ADD_CO_U32      26, 26, R_IMM(2)
    R4_S_AND_B32         26, 26, R_IMM(7)           ; next same-parity peer
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_peer_lp_%1
%else
    ; Non-destructively pack reduced owned half -> v[12:15] (disjoint from Step 1 v[4:7])
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 12, (%2 + 0), (%2 + 1), 2, 8, 9, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 13, (%2 + 2), (%2 + 3), 2, 8, 9, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 14, (%2 + 4), (%2 + 5), 2, 8, 9, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 15, (%2 + 6), (%2 + 7), 2, 8, 9, 28, 29, 30, 31

    ; Push reduced owned half to rotated same-parity peers p1, p2, p3 at slot src=my_rank, off=%4
    G1250_GLOBAL_STORE_B128_SYS 3, 12, 34, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 12, 36, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 12, 38, (%4)

    ; Spin-wait own inbox at slots p1, p2, p3 (off=%4) and accumulate into owned_half F32
    R4_S_MOV_B32         26, 41                     ; s26 = peer_rank = p1
    R4_S_MOV_B32         25, R_IMM(3)               ; s25 = 3 same-parity peers
.s2_peer_lp_%1:
    R4_S_MUL_I32         24, 26, 51
    R4_S_ADD_CO_U32      24, 22, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = cur_slot + peer * msg_bytes + bf16_msg_off
.s2_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 16, 9, 48, (%4)
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (48 + _p * 2),     R_IMM(16), (16 + _p)
    R4_V_CMP_EQ_U32_E32  31, (48 + _p * 2)
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    R4_V_AND_B32_E32     (48 + _p * 2 + 1), 29,        (16 + _p)
    R4_V_CMP_EQ_U32_E32  31, (48 + _p * 2 + 1)
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    %assign _p _p + 1
    %endrep
    R4_S_BRANCH          .s2_got_%1

.s2_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s2_got_%1:
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (%2 + _j), R_VSRC(%2 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_ADD_CO_U32      26, 26, R_IMM(2)
    R4_S_AND_B32         26, 26, R_IMM(7)           ; next same-parity peer
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_peer_lp_%1
%endif

    ; --- Step 3: Intra-package DPX broadcast (twin = my_rank ^ 1) ---
    ; Drain Step 1/2 stores so v3 & v[4:7] are free to reuse
    R4_S_WAIT_STORECNT   0

    ; Non-destructively pack fully-reduced owned half -> v[4:7]
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 4, (%2 + 0), (%2 + 1), 2, 8, 9, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 5, (%2 + 2), (%2 + 3), 2, 8, 9, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 6, (%2 + 4), (%2 + 5), 2, 8, 9, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 7, (%2 + 6), (%2 + 7), 2, 8, 9, 28, 29, 30, 31

    ; Push fully-reduced owned half to inbox[twin] at slot src=twin, off=%4 (= non_owned_off(twin))
    R4_S_MUL_I32         24, 40, 51                 ; s24 = twin * msg_bytes
    R4_S_ADD_CO_U32      24, 22, 24                 ; s24 = cur_slot_bytes + twin * msg_bytes
    R4_V_ADD_NC_U32_E32  3,  24, 10                 ; v3 = twin slot off
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 32, (%4)

    ; Spin-wait own inbox at slot src=my_rank, off=%5 for twin's fully-reduced non-owned half
    R4_S_MUL_I32         24, 21, 51                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 22, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = my_rank slot off
.s3_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 16, 9, 48, (%5)
    R4_S_WAIT_LOADCNT    0

    ; Unpack directly into v[%3..+7] while checking for sentinel 0x80000000
    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (%3 + _p * 2),     R_IMM(16), (16 + _p)
    R4_V_CMP_EQ_U32_E32  31, (%3 + _p * 2)
    R4_S_CBRANCH_VCCNZ   .s3_delay_%1
    R4_V_AND_B32_E32     (%3 + _p * 2 + 1), 29,        (16 + _p)
    R4_V_CMP_EQ_U32_E32  31, (%3 + _p * 2 + 1)
    R4_S_CBRANCH_VCCNZ   .s3_delay_%1
    %assign _p _p + 1
    %endrep
    R4_S_BRANCH          .s3_got_%1

.s3_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s3_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s3_got_%1:
%endmacro

; Non-destructive RNE pack 2 F32s (vlo, vhi) -> 1 packed BF16 dword (vdst) for out_bf16.
; Does NOT modify vlo or vhi (safe while async F32 stores read vlo/vhi).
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

GFX1250_KERNEL_DESC 256, 144, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load first 80B of kernargs (inbox_p0..p7 loaded later at .slot_done):
    ; s[4:5]=out_f32, s[6:7]=dn_base, s[8:9]=w_norm_bf16, s[10:11]=active_ids
    ; s[12:13]=w_table, s[14:15]=out_bf16, s16=dim, s17=eps, s18=B, s19=num_slots
    ; s20=flags, s21=my_rank, s22=cur_slot_bytes, s23=clr_slot_bytes
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 18
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:
    ; Extract bit 31 of num_slots (s19) -> s3 = bf16_in (0=F32 dn_base, 1=BF16 dn_base),
    ; and mask s19 &= 0x7FFFFFFF for the slot loop.
    R4_S_LSHR_B32        3, 19, R_IMM(31)           ; s3 = bf16_in (survives Phase 0)
    R4_S_MOV_B32_LIT     28, 0x7FFFFFFF
    R4_S_AND_B32         19, 19, 28                 ; s19 = actual_num_slots

    ; Compute strides & advance pointers for token b:
    ; s24 = out_row_bytes = dim * 4 (16384 for dim=4096)
    ; s28 = dn_row_bytes = dim * (bf16_in ? 2 : 4)
    ; s25 = e_stride = B * dn_row_bytes (65536 BF16 / 131072 F32 for B=8)
    ; s26 = w_row_bytes = B * 4 (32 for B=8)
    R4_S_LSHL_B32        24, 16, R_IMM(2)           ; s24 = dim * 4
    R4_S_SUB_CO_U32      28, R_IMM(2), 3            ; s28 = 2 (F32) or 1 (BF16)
    R4_S_LSHL_B32        28, 16, 28                 ; s28 = dn_row_bytes = dim * (2 or 4)
    R4_S_MUL_I32         25, 18, 28                 ; s25 = B * dn_row_bytes
    R4_S_LSHL_B32        26, 18, R_IMM(2)           ; s26 = B * 4

    R4_S_MUL_I32         27, 2, 24                  ; s27 = b * (dim * 4)
    R4_S_ADD_CO_U32      4, 4, 27
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = &out_f32[b, 0]

    R4_S_MUL_I32         27, 2, 28                  ; s27 = b * dn_row_bytes
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &dn_base[0, b, 0]

    R4_S_LSHL_B32        27, 2, R_IMM(2)            ; s27 = b * 4
    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)           ; s[12:13] = &w_table[0, b]

    ; Precompute thread byte offsets & wave reduction helpers:
    ; v1 = tid * 32 (F32 byte offset within row for 8 contiguous floats)
    ; v11 = tid * 16 (BF16 byte offset within row for 8 contiguous BF16s)
    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_CVT_F32_U32_E32 14, 16                     ; v14 = (float)dim
    R4_V_RCP_F32_E32     14, R_VSRC(14)             ; v14 = 1.0f / dim
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; Zero 16 F32 accumulators v[32:47]
    %assign _r 32
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; Phase 0: Load post_expert_norm weights & fused norm+scatter over slots
    ; ========================================================================
    R4_S_AND_B32         28, 20, R_IMM(2)           ; flags & WEIGHTLESS
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .load_w_bf16

    ; WEIGHTLESS: eff_w[0..15] = 1.0f
    %assign _r 16
    %rep 16
    R4_V_MOV_B32_E32     _r, R_F1
    %assign _r _r + 1
    %endrep
    R4_S_BRANCH          .w_ready

.load_w_bf16:
    ; 2x coalesced B128 loads covering 16 BF16 weights (Chunk 0 + Chunk 1)
    R4_GLOBAL_LOAD_B128  2, 11, 8, 0                ; v[2:5] = w[tid*8 .. tid*8+7]
    R4_GLOBAL_LOAD_B128  6, 11, 8, 4096             ; v[6:9] = w[2048 + tid*8 .. +7]
    R4_S_MOV_B32_LIT     31, 0xFFFF0000             ; BF16 hi-half mask
    R4_S_WAIT_LOADCNT    0

    ; Unpack 8 x u32 (16 BF16) -> 16 x F32 in v[16:31]
    %assign _g 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (16 + _g * 2),     R_IMM(16), (2 + _g)
    R4_V_AND_B32_E32     (16 + _g * 2 + 1), 31,        (2 + _g)
    %assign _g _g + 1
    %endrep

    ; If ZERO_CENTER (flags & 1): eff_w[j] += 1.0f
    R4_S_AND_B32         28, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .w_ready
    %assign _r 16
    %rep 16
    R4_V_ADD_F32_E32     _r, R_F1, _r
    %assign _r _r + 1
    %endrep

.w_ready:
    ; Ensure BF16 hi-half mask is always initialized (even when WEIGHTLESS skipped .load_w_bf16)
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    ; Loop over slot = 0 .. actual_num_slots - 1
    R4_S_MOV_B32         27, R_IMM(0)
.slot_lp:
    R4_S_CMP_LT_U32      27, 19
    R4_S_CBRANCH_SCC0    .slot_done

    ; Check active_ids[slot] >= 0
    R4_S_LOAD_B32        28, 10, 0
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        28, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .slot_next

    ; Load routing weight w_table[slot, b]; skip if == 0.0f
    R4_S_LOAD_B32        29, 12, 0                  ; s29 = route_w (f32)
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_next

    ; Single-pass load of dn[slot, b, 0..4095] into v[48:63]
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

    ; inv_rms = rsqrt(sum_sq / dim + eps); scale = route_w * inv_rms
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 17
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms
    R4_V_MUL_F32_E32     2, 29, 2                   ; v2 = route_w * inv_rms

    ; acc[j] += scale * z[j]
    %assign _j 0
    %rep 16
    R4_V_FMAC_F32_E32    (32 + _j), R_VSRC(2), (48 + _j)
    %assign _j _j + 1
    %endrep

.slot_next:
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_BRANCH          .slot_lp

.slot_done:
    ; ========================================================================
    ; Phase 1-2: 2-Level DPX+XGMI Split-Half Lamport AllReduce (dim=4096)
    ; ========================================================================
    ; Compute 4 peer ranks & load 5 needed inbox pointers in parallel:
    ; s40 = twin = my_rank ^ 1 -> s[32:33] = inbox[twin]
    ; s41 = p1 = (my_rank + 2) & 7 -> s[34:35] = inbox[p1]
    ; s42 = p2 = (my_rank + 4) & 7 -> s[36:37] = inbox[p2]
    ; s43 = p3 = (my_rank + 6) & 7 -> s[38:39] = inbox[p3]
    ; s21 = my_rank -> s[48:49] = inbox[my_rank]
    R4_S_XOR_B32         40, 21, R_IMM(1)
    R4_S_ADD_CO_U32      41, 21, R_IMM(2)
    R4_S_AND_B32         41, 41, R_IMM(7)
    R4_S_ADD_CO_U32      42, 21, R_IMM(4)
    R4_S_AND_B32         42, 42, R_IMM(7)
    R4_S_ADD_CO_U32      43, 21, R_IMM(6)
    R4_S_AND_B32         43, 43, R_IMM(7)

    R4_S_MOV_B32_LIT     24, 0x50
    R4_S_ADD_CO_U32      44, 0, 24
    R4_S_ADD_CO_CI_U32   45, 1, R_IMM(0)            ; s[44:45] = &kernarg.inbox_p0

    %assign _k 0
    %rep 4
    R4_S_LSHL_B32        24, (40 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    R4_S_LSHL_B32        24, 21, R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox[my_rank]

    ; Compute inbox offsets while scalar loads are in flight:
    ; s50 = bf16_row_bytes = dim * 2 (8192)
    ; s51 = msg_bytes = B * dim * 2 (65536 for B=8)
    ; v10 = bf16_msg_off = b * (dim * 2) + tid * 16
    ; v3 = push_byte_off = cur_slot_bytes + my_rank * msg_bytes + bf16_msg_off
    R4_S_LSHL_B32        50, 16, R_IMM(1)           ; s50 = dim * 2 (8192)
    R4_S_MUL_I32         51, 18, 50                 ; s51 = msg_bytes = B * dim * 2
    R4_S_MUL_I32         24, 2, 50                  ; s24 = b * dim * 2
    R4_V_ADD_NC_U32_E32  10, 24, 11                 ; v10 = bf16_msg_off

    R4_S_MUL_I32         25, 21, 51                 ; s25 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      25, 22, 25                 ; s25 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  3, 25, 10                  ; v3 = push_byte_off

    ; Constants for RNE BF16 conversion, -0.0 sanitization, and sentinel checks
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask
    R4_S_MOV_B32_LIT     30, 0x00008000             ; s30 = lo16 -0.0 / FP8 byte 1 sentinel
    R4_S_MOV_B32_LIT     31, 0x80000000             ; s31 = hi16 -0.0 / FP8 byte 3 / sign31
    R4_S_MOV_B32_LIT     52, 0x04000000             ; s52 = spin-timeout guard (~1-2s)
%if LAMP_INTER_FP8
    R4_S_MOV_B32         70, 24                     ; s70 = b * dim * 2 (8192 * b)
    R4_V_LSHLREV_B32_E32 28, R_IMM(3), 0            ; v28 = tid * 8
    R4_V_ADD_NC_U32_E32  28, 70, 28                 ; v28 = fp8_msg_off = b*8192 + tid*8
    R4_S_MOV_B32_LIT     56, 0x7FFFFFFF             ; s56 = abs mask
    R4_S_MOV_B32_LIT     57, 0x43E00000             ; s57 = 448.0f max E4M3FN
    R4_S_MOV_B32_LIT     58, 0x44000000             ; s58 = 512.0f subnormal scale
    R4_S_MOV_B32_LIT     59, 0xC407FFFF             ; s59 = E4M3FN RNE + exp bias delta
    R4_S_MOV_B32_LIT     60, 0x3C800000             ; s60 = 2^-6 min normal E4M3FN
    R4_S_MOV_B32_LIT     61, 0x00000080             ; s61 = E4M3FN sign bit / -0.0 sentinel
    R4_S_MOV_B32_LIT     62, 0x000003C0             ; s62 = 120 << 3 (E4M3FN->F32 bias)
    R4_S_MOV_B32_LIT     63, 0x3B000000             ; s63 = 2^-9 (E4M3FN->F32 subnormal scale)
    R4_S_MOV_B32_LIT     64, 0x0000007F             ; s64 = E4M3FN magnitude mask
    R4_S_MOV_B32_LIT     65, 0x0000FF00             ; s65 = byte 1 mask
    R4_S_MOV_B32_LIT     66, 0xFF000000             ; s66 = byte 3 mask
    R4_S_MOV_B32_LIT     67, 0x80008000             ; s67 = full sentinel dword (scale check)
%endif

    R4_S_WAIT_KMCNT      0                          ; ensure inbox[twin,p1,p2,p3,my_rank] valid

    R4_S_AND_B32         24, 21, R_IMM(1)           ; s24 = my_rank & 1
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_odd

    G1250_AR4K_2LEVEL    even, 32, 40, 0, 4096
    R4_S_BRANCH          .ar_done

.ar_odd:
    G1250_AR4K_2LEVEL    odd,  40, 32, 4096, 0

.ar_done:

    ; ========================================================================
    ; Phase 3: Write 16 reduced F32s + optional BF16s + clear (c+2)%3 slot
    ; ========================================================================
    G1250_GLOBAL_STORE_B128 1, 32, 4, 0             ; out_f32[b, tid*8 + 0..3]
    G1250_GLOBAL_STORE_B128 1, 36, 4, 16            ; out_f32[b, tid*8 + 4..7]
    G1250_GLOBAL_STORE_B128 1, 40, 4, 8192          ; out_f32[b, 2048 + tid*8 + 0..3]
    G1250_GLOBAL_STORE_B128 1, 44, 4, 8208          ; out_f32[b, 2048 + tid*8 + 4..7]

    ; Optional fused BF16 output (if out_bf16 != 0) -> eliminates k_f32_to_bf16!
    R4_S_OR_B32          25, 14, 15
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_bf16

    ; Advance out_bf16 += b * (dim * 2)
    R4_S_MUL_I32         24, 2, 50                  ; s24 = b * dim * 2
    R4_S_ADD_CO_U32      14, 14, 24
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Non-destructive RNE pack v[32:47] -> v[48:51] (Chunk 0) & v[52:55] (Chunk 1)
    ; (Uses v[48:55] and temps v2/v8/v9 to avoid any VGPR reuse with Phase 1 push stores on v3/v[4:7]/v[12:15])
    G1250_PACK_2F32_TO_BF16_RO 48, 32, 33, 2, 8, 9, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 49, 34, 35, 2, 8, 9, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 50, 36, 37, 2, 8, 9, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 51, 38, 39, 2, 8, 9, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 52, 40, 41, 2, 8, 9, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 53, 42, 43, 2, 8, 9, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 54, 44, 45, 2, 8, 9, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 55, 46, 47, 2, 8, 9, 28, 29

    G1250_GLOBAL_STORE_B128 11, 48, 14, 0           ; out_bf16[b, tid*8 + 0..7]
    G1250_GLOBAL_STORE_B128 11, 52, 14, 4096        ; out_bf16[b, 2048 + tid*8 + 0..7]

.skip_bf16:
    ; Reset ONLY the 5 used half-slots in clr_slot ((c + 2) % 3) back to {SENT2 x 4}
    ; - Slots {twin, p1, p2, p3} at own_off (+0 if even, +4096 if odd)
    ; - Slot {my_rank} at non_off (+4096 if even, +0 if odd)
    R4_V_MOV_B32_LIT     24, 0x80008000             ; v[24:27] = {SENT2 x 4} (disjoint from v[4:7])
    R4_V_MOV_B32_LIT     25, 0x80008000
    R4_V_MOV_B32_LIT     26, 0x80008000
    R4_V_MOV_B32_LIT     27, 0x80008000

    R4_S_AND_B32         25, 21, R_IMM(1)           ; s25 = my_rank & 1
    R4_S_LSHL_B32        25, 25, R_IMM(12)          ; s25 = own_off (0 or 4096)
    R4_S_ADD_CO_U32      25, 23, 25                 ; s25 = clr_slot_bytes + own_off

%if LAMP_INTER_FP8
    ; Slot twin (s40): full BF16 half-slot (1x B128_SYS)
    R4_S_MUL_I32         24, 40, 51
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 24, 48, 0

    ; Slots p1, p2, p3 (s41..s43): compressed FP8 half-slot (1x B64_SYS payload + lane-0 B32_SYS scale)
    %assign _s 41
    %rep 3
    R4_S_MUL_I32         24, _s, 51
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 28
    G1250_GLOBAL_STORE_B64_SYS 9, 24, 48, 0
    %assign _s _s + 1
    %endrep

    R4_S_ADD_CO_U32      26, 25, 70                 ; s26 = clr_slot_bytes + own_off + b * 8192
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13               ; lane 0 clears wave scale dwords at +2048 + wave_id*4
    R4_S_AND_SAVEEXEC_B32 27, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_clr_sc
    %assign _s 41
    %rep 3
    R4_S_MUL_I32         24, _s, 51
    R4_S_ADD_CO_U32      24, 26, 24
    R4_V_ADD_NC_U32_E32  9,  24, 12
    G1250_GLOBAL_STORE_B32_SYS 9, 24, 48, 2048
    %assign _s _s + 1
    %endrep
.skip_clr_sc:
    R4_S_MOV_B32         S_EXEC_LO, 27
%else
    %assign _s 40
    %rep 4
    R4_S_MUL_I32         24, _s, 51
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 24, 48, 0
    %assign _s _s + 1
    %endrep
%endif

    R4_S_AND_B32         25, 40, R_IMM(1)           ; s25 = twin & 1 = (my_rank ^ 1) & 1
    R4_S_LSHL_B32        25, 25, R_IMM(12)          ; s25 = non_off (4096 or 0)
    R4_S_ADD_CO_U32      25, 23, 25                 ; s25 = clr_slot_bytes + non_off
    R4_S_MUL_I32         24, 21, 51
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 24, 48, 0

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
