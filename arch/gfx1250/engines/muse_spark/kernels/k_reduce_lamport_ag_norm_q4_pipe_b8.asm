; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_lamport_ag_norm_q4_b8.asm
; Stage-8c 4-in-1 Super-Fused Pre-Expert Tail:
; Split-K Reduction (sk, pre_expert_proj slice [col_offset..+511])
; + Zero-Barrier 8-GPU Lamport B128 BF16 AllGather (slice_dim=512 -> 4096)
; + Zero-Centered pre_expert_norm (RMSNorm dim=4096, eps=1e-5, 32B LDS)
; + Dynamic OCP MXFP4 Quant (out_fp4 + out_scale, L1..60)
; AND/OR Optional RNE BF16 Output (out_bf16, L0/L61)
; Target: gfx1250, Wave32
;
; Together with k_reduce_router_dedup_b8.asm, collapses 7 prior dispatches
; (k_reduce_splitk, k_split_router_preexp_b8, k_moe_router_muse,
; k_moe_dedup_compact_b8, k_lamport_ag_8gpu_b128, k_rmsnorm_bf16_fused,
; k_quant_mxfp4) down to just 2 dispatches per layer!
;
; Algorithm (slice_dim = 512, full dim = 4096, 1 WG of 256 threads per token):
; 256 threads = 8 Wave32s = 1 Wave32 per source rank r = 0..7.
; Each thread tid = (wave_id=r, lane=l) owns 16 consecutive elements:
; elem = r * 512 + l * 16 .. +15 = tid * 16 .. +15.
;
; Phase 1 (Split-K Reduce + 2-Level Lamport B128 Push — Waves 0..1 / tid < 64 only):
; 64 threads x 8 floats = 512 = slice_dim (wave-uniform, zero divergence!).
; Each thread tid = 0..63 reduces split_k slices of 8 F32s from
; sk_partials[k, b, col_offset + tid*8 .. +7] (2x-unrolled, 4 B128 loads in
; flight), RNE-packs to 4 sanitized BF16 dwords (v[16:19], -0.0 -> +0.0),
; and pushes 16B to ONLY the 3 same-parity remote-package peers
; ((my_rank+2,+4,+6)&7) + self (inbox[my_rank]) via G1250_GLOBAL_STORE_B128_SYS
; .
;
; Phase 2 (Spin-Wait + Intra-Package DPX Forward + AllGather — ALL 256 threads):
; Wave r (wave_id = 0..7), lane l (0..31) polls ONLY rank r in my_inbox
; at cur_slot_bytes + r*msg_bytes + b*1024 + l*32 (+0 and +16, 2x B128_SYS),
; unpacking 16 consecutive F32s directly into v[32:47].
; Same-parity waves ((my_rank ^ wave_id) & 1 == 0) immediately forward each
; arrived 16B half (disjoint v[48:51] & v[52:55]) to inbox[my_rank ^ 1] over
; the link, draining storecnt before Phase 3a.
;
; Phase 3a (pre_expert_norm — skipped if pre_norm_w == 0):
; Zero-centered RMSNorm (dim=4096, eps=1e-5):
; sum_sq = sum(x^2) via 8-wave 32B LDS reduction;
; inv_rms = rsqrt(sum_sq / 4096.0f + eps);
; y[j] = ((w[j] + 1.0f) * x[j]) * inv_rms in v[32:47].
;
; Phase 3b (Optional BF16 Store — if out_bf16 != 0, e.g. L0 & L61):
; Non-destructive RNE pack v[32:47] -> 8 BF16 dwords -> 2x GLOBAL_STORE_B128
; at out_bf16[b, tid*16 .. +15].
;
; Phase 3c (Optional OCP MXFP4 Quant — if out_fp4 != 0, e.g. L1..60):
; 2 adjacent threads {2k, 2k+1} = 1 MXFP4 block of 32 elements!
; - Local max_abs across v[32:47] + 1-step DS_BPERMUTE (lane ^ 1)
; - Exact OCP E8M0 scale: e8m0 = max(exp(max_abs), 3) - 2
; - Branchless nearest-E2M1 quantize into 2 packed u32s (8B) -> out_fp4
; - 2-step DS_BPERMUTE (lane ^ 2, lane ^ 4) packs 4 E8M0 bytes -> lanes
; 0,8,16,24 store 4B to out_scale (ZERO extra LDS!).
;
; Phase 3d (Reset (c + 2) % 3 slot of OWN local inbox):
; Each thread clears its own 32B (2x B128_SYS) in clr_slot -> {0x80008000 x 4},
; covering all 8 ranks x 1024B of token b, waits storecnt 0, exits.
;
; Kernarg (144B, 16B-aligned):
; +0x00: u64 out_fp4 (u8[B, 2048] ws.expert_fp4; 0 to skip MXFP4 quant)
; +0x08: u64 out_scale (u8[B, 128] ws.expert_scale; ignored if out_fp4 == 0)
; +0x10: u64 out_bf16 (bf16[B, 4096] ws.x_bf16; 0 to skip BF16 store)
; +0x18: u64 sk_partials (f32[split_k, B, row_stride] ws.sk_partials)
; +0x20: u64 pre_norm_w (bf16[4096] pre_expert_norm.weight; 0 to skip norm)
; +0x28: u32 B (batch size, e.g. 8)
; +0x2C: u32 split_k (>= 1, e.g. 8)
; +0x30: u32 row_stride (768 for fused Router[256]||PreExp[512])
; +0x34: u32 col_offset (256 for fused Router[256]||PreExp[512])
; +0x38: u32 my_rank (0..7)
; +0x3C: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * 512 * 2))
; +0x40: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * 512 * 2))
; +0x44: f32 eps (pre_expert_norm eps, 1e-5f = 0x3727C5AC)
; +0x48: u64 _pad
; +0x50: u64 inbox_p0 (GPU 0 3-slot Lamport inbox base, g_lamp_ag512_inboxes[0])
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
; grid_x = B * 256 (e.g. 8 * 256 = 2048)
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

; Verified via llvm-mc --triple=amdgcn-amd-amdhsa --mcpu=gfx1250 --show-encoding:
%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_PIPE_WAIT_FLAG 1           ; kernarg_off
    R4_S_LOAD_B128       24, 0, (%1)
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          27, 24, 25
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pipe_wait_done

    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 27, 1
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_barrier

    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_S_MOV_B32_LIT     27, 0x04000000
.pipe_spin:
    R4_S_MOV_B32         28, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 24, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_READFIRSTLANE_B32 28, 2
    R4_S_CMP_GE_U32      28, 26
    R4_S_CBRANCH_SCC1    .pipe_barrier
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      27, 27, R_IMM(1)
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_spin
.pipe_barrier:
    R4_S_BARRIER
.pipe_wait_done:
%endmacro

%macro G1250_GLOBAL_STORE_B32_SYS 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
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
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %2, %6, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_NE_U32_E32  %8, %2
    R4_V_CNDMASK_B32_E32 %2, R_IMM(0), %2

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %3, %6, %3
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_AND_B32_E32     %3, %7, %3
    R4_V_CMP_NE_U32_E32  %9, %3
    R4_V_CNDMASK_B32_E32 %3, R_IMM(0), %3

    R4_V_OR_B32_E32      %1, R_VSRC(%2), %3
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

; Non-destructive F32 * s77(inv_S) -> sanitized OCP E4M3FN byte in %1 (0x80 -> 0x00).
; Expects SGPRs: s64=0x7FFFFFFF, s65=448.0f, s66=512.0f, s67=0xC407FFFF,
; s68=0x3C800000, s69=0x00000080, s77=inv_S
%macro G1250_F32_TO_FP8_SANITIZED_RO 5  ; v_out, v_src, v_t0, v_t1, v_t2
    R4_V_MUL_F32_E32     %1, 77, %2
    R4_V_LSHRREV_B32_E32 %3, R_IMM(24), %1
    R4_V_AND_B32_E32     %3, 69, %3
    R4_V_AND_B32_E32     %4, 64, %1
    R4_V_MIN_NUM_F32_E32 %4, 65, %4

    R4_V_MUL_F32_E32     %5, 66, %4
    R4_V_RNDNE_F32_E32   %5, R_VSRC(%5)
    R4_V_CVT_I32_F32_E32 %5, R_VSRC(%5)

    R4_V_LSHRREV_B32_E32 %1, R_IMM(20), %4
    R4_V_AND_B32_E32     %1, R_IMM(1), %1
    R4_V_ADD_NC_U32_E32  %1, R_VSRC(%1), %4
    R4_V_ADD_NC_U32_E32  %1, 67, %1
    R4_V_LSHRREV_B32_E32 %1, R_IMM(20), %1

    R4_V_CMP_LE_U32_E32  68, %4
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%5), %1
    R4_V_OR_B32_E32      %1, R_VSRC(%3), %1

    ; Sanitize -0.0 (0x80 -> 0x00) so NO valid FP8 byte ever equals 0x80
    R4_V_CMP_NE_U32_E32  69, %1
    R4_V_CNDMASK_B32_E32 %1, R_IMM(0), %1
%endmacro

; Pack 4 F32s -> 4 sanitized FP8 bytes in vdst (uses temps v2, v4, v5, v6)
%macro G1250_PACK_4F32_TO_FP8_RO 5      ; vdst, v0, v1, v2, v3
    G1250_F32_TO_FP8_SANITIZED_RO %1, %2, 4, 5, 6
    G1250_F32_TO_FP8_SANITIZED_RO 2,  %3, 4, 5, 6
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), 2
    R4_V_OR_B32_E32      %1, R_VSRC(%1), 2
    G1250_F32_TO_FP8_SANITIZED_RO 2,  %4, 4, 5, 6
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), 2
    R4_V_OR_B32_E32      %1, R_VSRC(%1), 2
    G1250_F32_TO_FP8_SANITIZED_RO 2,  %5, 4, 5, 6
    R4_V_LSHLREV_B32_E32 2, R_IMM(24), 2
    R4_V_OR_B32_E32      %1, R_VSRC(%1), 2
%endmacro

; Unpack 1 OCP E4M3FN byte (byte_idx 0..3 of v_dw) -> F32 in v_dst, multiplied by v54 (lane scale_f32).
; Clobbers v2, v4, v5, v6.
; Expects SGPRs: s31=0x80000000, s70=0x000003C0, s71=0x3B000000, s72=0x0000007F; VGPR v54=scale_f32
%macro G1250_UNPACK_FP8_BYTE_VSCALE 3   ; v_dst, v_dw, byte_idx (0..3)
%if %3 == 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(24), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_AND_B32_E32     4, 72, %2
%elif %3 == 1
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(8), %2
    R4_V_AND_B32_E32     4, 72, 4
%elif %3 == 2
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), %2
    R4_V_AND_B32_E32     4, 72, 4
%else
    R4_V_AND_B32_E32     2, 31, %2
    R4_V_LSHRREV_B32_E32 4, R_IMM(24), %2
    R4_V_AND_B32_E32     4, 72, 4
%endif
    R4_V_ADD_NC_U32_E32  5, 70, 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(20), 5
    R4_V_CVT_F32_U32_E32 6, R_VSRC(4)
    R4_V_MUL_F32_E32     6, 71, 6
    R4_V_CMP_LT_U32_E32  R_IMM(7), 4
    R4_V_CNDMASK_B32_E32 5, R_VSRC(6), 5
    R4_V_OR_B32_E32      5, R_VSRC(2), 5
    R4_V_MUL_F32_E32     %1, R_VSRC(54), 5
%endmacro
%endif

; Spin-wait, unpack 1 AG chunk (8 BF16s -> 8 F32s at v[vdst_base .. vdst_base+7]),
; and DPX-forward to inbox[twin] (s[46:47]) if same-parity wave (s44 == 0).
; Uses: v9 (inbox_off), s[48:49] (my_inbox), s[46:47] (twin_inbox),
; vbuf_base (v[48:51] or v[52:55]), s29 (0xFFFF0000), s31 (0x80000000),
; s51 (spin_timeout), s44 (fwd_flag: 0 = forward)
%macro G1250_AG_SPIN_HALF 4             ; half_idx (0 or 1), byte_off (0 or 16), vdst_base, vbuf_base
.ag_spin_load_%1:
    G1250_GLOBAL_LOAD_B128_SYS %4, 9, 48, %2
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 (%3 + 0), R_IMM(16), (%4 + 0)
    R4_V_CMP_EQ_U32_E32  31, (%3 + 0)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%3 + 1), 29, (%4 + 0)
    R4_V_CMP_EQ_U32_E32  31, (%3 + 1)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%3 + 2), R_IMM(16), (%4 + 1)
    R4_V_CMP_EQ_U32_E32  31, (%3 + 2)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%3 + 3), 29, (%4 + 1)
    R4_V_CMP_EQ_U32_E32  31, (%3 + 3)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%3 + 4), R_IMM(16), (%4 + 2)
    R4_V_CMP_EQ_U32_E32  31, (%3 + 4)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%3 + 5), 29, (%4 + 2)
    R4_V_CMP_EQ_U32_E32  31, (%3 + 5)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%3 + 6), R_IMM(16), (%4 + 3)
    R4_V_CMP_EQ_U32_E32  31, (%3 + 6)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%3 + 7), 29, (%4 + 3)
    R4_V_CMP_EQ_U32_E32  31, (%3 + 7)
    R4_S_CBRANCH_VCCZ    .ag_got_half_%1

.ag_spin_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_spin_load_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ag_got_half_%1:
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_skip_fwd_%1
    G1250_GLOBAL_STORE_B128_SYS 9, %4, 46, %2       ; DPX-forward to inbox[twin] at same slot
.ag_skip_fwd_%1:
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

GFX1250_KERNEL_DESC 256, 160, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load first 72B of kernargs (rotated peer inbox pointers loaded in Phase 1):
    ; s[4:5]=out_fp4, s[6:7]=out_scale, s[8:9]=out_bf16, s[10:11]=sk_partials
    ; s[12:13]=pre_norm_w, s14=B, s15=split_k, s16=row_stride, s17=col_offset,
    ; s18=my_rank, s19=cur_slot_bytes
    ; s20=clr_slot_bytes, s21=eps
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B64        20, 0, 64
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:
    ; bar=0 pipelined wait on producer GEMM wave-completion flag (+0x90)
    G1250_PIPE_WAIT_FLAG 0x90

    ; Record optional output / norm flags
    R4_S_OR_B32          54, 12, 13                 ; s54 != 0 -> run pre_expert_norm
    R4_S_OR_B32          55, 8,  9                  ; s55 != 0 -> store out_bf16
    R4_S_OR_B32          56, 4,  5                  ; s56 != 0 -> quantize & store out_fp4/out_scale

    ; Select own local inbox pointer: s[48:49] = *(u64 *)(kernarg + 0x50 + my_rank * 8)
    ; and intra-package DPX twin inbox: s[46:47] = *(u64 *)(kernarg + 0x50 + (my_rank ^ 1) * 8)
    R4_S_MOV_B32_LIT     25, 0x50
    R4_S_LSHL_B32        24, 18, R_IMM(3)           ; s24 = my_rank * 8
    R4_S_ADD_CO_U32      24, 24, 25                 ; s24 = 0x50 + my_rank * 8
    R4_S_ADD_CO_U32      26, 0, 24
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox_p[my_rank]

    R4_S_XOR_B32         24, 18, R_IMM(1)           ; s24 = twin = my_rank ^ 1
    R4_S_LSHL_B32        24, 24, R_IMM(3)           ; s24 = twin * 8
    R4_S_ADD_CO_U32      24, 24, 25                 ; s24 = 0x50 + twin * 8
    R4_S_ADD_CO_U32      26, 0, 24
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        46, 26, 0                  ; s[46:47] = inbox_p[twin]

    ; Advance per-token pointers:
    ; out_fp4 += b * 2048 (b << 11)
    ; out_scale += b * 128 (b << 7)
    ; out_bf16 += b * 8192 (b << 13)
    ; sk_partials += (b * row_stride + col_offset) * 4
    R4_S_LSHL_B32        24, 2, R_IMM(11)
    R4_S_LSHL_B32        25, 2, R_IMM(7)
    R4_S_LSHL_B32        26, 2, R_IMM(13)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = &out_fp4[b, 0]
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &out_scale[b, 0]
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9] = &out_bf16[b, 0]

    R4_S_MUL_I32         24, 2, 16                  ; b * row_stride
    R4_S_ADD_CO_U32      24, 24, 17                 ; b * row_stride + col_offset
    R4_S_LSHL_B32        24, 24, R_IMM(2)           ; * 4 bytes
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; s[10:11] = &sk_partials[0, b, col_offset]

    ; Strides & constants:
    ; s50 = msg_bytes = B * 1024 (B << 10, slice_dim = 512 BF16s)
    ; s53 = sk_slice_bytes = B * row_stride * 4
    R4_S_LSHL_B32        50, 14, R_IMM(10)          ; s50 = msg_bytes = B * 1024
    R4_S_MUL_I32         53, 14, 16
    R4_S_LSHL_B32        53, 53, R_IMM(2)           ; s53 = sk_slice_bytes = B * row_stride * 4

    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask
    R4_S_MOV_B32_LIT     30, 0x00008000             ; s30 = lo16 -0.0 / FP8 byte 1 sentinel
    R4_S_MOV_B32_LIT     31, 0x80000000             ; s31 = hi16 -0.0 / FP8 byte 3 / sign31
%if LAMP_INTER_FP8
    R4_S_MOV_B32_LIT     64, 0x7FFFFFFF             ; s64 = abs mask
    R4_S_MOV_B32_LIT     65, 0x43E00000             ; s65 = 448.0f max E4M3FN
    R4_S_MOV_B32_LIT     66, 0x44000000             ; s66 = 512.0f subnormal scale
    R4_S_MOV_B32_LIT     67, 0xC407FFFF             ; s67 = E4M3FN RNE + exp bias delta
    R4_S_MOV_B32_LIT     68, 0x3C800000             ; s68 = 2^-6 min normal E4M3FN
    R4_S_MOV_B32_LIT     69, 0x00000080             ; s69 = E4M3FN sign bit / -0.0 sentinel
    R4_S_MOV_B32_LIT     70, 0x000003C0             ; s70 = 120 << 3 (E4M3FN->F32 bias)
    R4_S_MOV_B32_LIT     71, 0x3B000000             ; s71 = 2^-9 (E4M3FN->F32 subnormal scale)
    R4_S_MOV_B32_LIT     72, 0x0000007F             ; s72 = E4M3FN magnitude mask
    R4_S_MOV_B32_LIT     73, 0x0000FF00             ; s73 = byte 1 mask
    R4_S_MOV_B32_LIT     74, 0xFF000000             ; s74 = byte 3 mask
    R4_S_MOV_B32_LIT     75, 0x80008000             ; s75 = full sentinel dword (scale check)
%endif

    ; Precompute thread offsets & wave/lane indices:
    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32 (Phase 1 F32 off & Phase 3 BF16 off)
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16 (Phase 1 push BF16 off)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_READFIRSTLANE_B32 52, 12                   ; s52 = wave_id (uniform per Wave32, 0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_MOV_B32_LIT     14, 0x39800000             ; v14 = 1.0f / 4096.0f (exact 2^-12)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; ========================================================================
    ; Phase 1: Split-K Reduce (sk) + Lamport B128 AG Push (Waves 0..1 ONLY!)
    ; 64 threads x 8 floats = 512 = slice_dim (wave-uniform!)
    ; ========================================================================
    R4_S_CMP_LT_U32      52, R_IMM(2)
    R4_S_CBRANCH_SCC0    .phase2

    ; Zero 8 F32 accumulators v[32:39]
    %assign _r 32
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32         24, 15                     ; s24 = rem = split_k

    ; 2x-unrolled Split-K reduction (4x GLOBAL_LOAD_B128 in flight per iter)
.sk_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_lp1

    R4_S_ADD_CO_U32      26, 10, 53
    R4_S_ADD_CO_CI_U32   27, 11, R_IMM(0)           ; s[26:27] = p + 1 * sk_slice_bytes

    G1250_GLOBAL_LOAD_B128_DEV 48, 1, 10, 0         ; slice +0 [0..3]
    G1250_GLOBAL_LOAD_B128_DEV 52, 1, 10, 16        ; slice +0 [4..7]
    G1250_GLOBAL_LOAD_B128_DEV 56, 1, 26, 0         ; slice +1 [0..3]
    G1250_GLOBAL_LOAD_B128_DEV 60, 1, 26, 16        ; slice +1 [4..7]

    R4_S_ADD_CO_U32      10, 26, 53
    R4_S_ADD_CO_CI_U32   11, 27, R_IMM(0)           ; p += 2 * sk_slice_bytes
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (48 + _j), R_VSRC(48 + _j), (56 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp2

.sk_lp1:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    G1250_GLOBAL_LOAD_B128_DEV 48, 1, 10, 0
    G1250_GLOBAL_LOAD_B128_DEV 52, 1, 10, 16
    R4_S_ADD_CO_U32      10, 10, 53
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp1

.sk_done:
    ; Load 3 rotated same-parity remote-package peer inbox pointers ((my_rank + 2,4,6) & 7)
    ; into s[32:37] overlapped with BF16 packing ALU
    R4_S_MOV_B32_LIT     24, 0x50
    R4_S_ADD_CO_U32      38, 0, 24
    R4_S_ADD_CO_CI_U32   39, 1, R_IMM(0)            ; s[38:39] = &kernarg.inbox_p0 (preserves s[46:47]!)
    %assign _k 0
    %rep 3
    R4_S_ADD_CO_U32      24, 18, R_IMM((_k + 1) * 2)
    R4_S_AND_B32         24, 24, R_IMM(7)           ; (my_rank + 2/4/6) & 7
    R4_S_LSHL_B32        24, 24, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      26, 38, 24
    R4_S_ADD_CO_CI_U32   27, 39, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

%if LAMP_INTER_FP8
    ; Per-Wave32 dynamic E8M0 scale + OCP FP8 E4M3FN (2x inter-package byte reduction!)
    ; Wave 0 (tid 0..31) covers elems [0..255] -> scale_lo at +512
    ; Wave 1 (tid 32..63) covers elems [256..511] -> scale_hi at +516
    R4_V_AND_B32_E32     2, 64, 32
    %assign _j 1
    %rep 7
    R4_V_AND_B32_E32     4, 64, (32 + _j)
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 4
    %assign _j _j + 1
    %endrep
    G1250_WAVE32_MAX_F32 2, 13, 4, 5

    ; Scalar E8M0 power-of-2 scale: e8m0 = clamp((exp(wave_max) - 7), 1, 248)
    R4_V_READFIRSTLANE_B32 76, 2
    R4_S_LSHR_B32        76, 76, R_IMM(23)
    R4_S_CMP_LT_U32      76, R_IMM(8)
    R4_S_CBRANCH_SCC0    .p1_exp_ok
    R4_S_MOV_B32         76, R_IMM(8)
.p1_exp_ok:
    R4_S_SUB_CO_U32      76, 76, R_IMM(7)           ; s76 = e8m0 (1..248, never 0x80008000!)
    R4_S_MOV_B32_LIT     77, 254
    R4_S_SUB_CO_U32      77, 77, 76
    R4_S_LSHL_B32        77, 77, R_IMM(23)          ; s77 = inv_S = 2^(127 - e8m0)

    ; Pack 8 reduced F32s -> 2 sanitized FP8 dwords in v[16:17] (8B = 1x B64_SYS, RESERVED!)
    G1250_PACK_4F32_TO_FP8_RO 16, 32, 33, 34, 35
    G1250_PACK_4F32_TO_FP8_RO 17, 36, 37, 38, 39
    R4_V_MOV_B32_E32     18, 76                     ; v18 = {e8m0, 0, 0, 0} (RESERVED!)

    ; Push offsets: payload at cur_slot + my_rank*msg_bytes + b*1024 + tid*8 (v3 RESERVED!)
    ; scale at cur_slot + my_rank*msg_bytes + b*1024 + 512 + wave_id*4 (v19 RESERVED!)
    R4_S_MUL_I32         24, 18, 50                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 19, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_S_LSHL_B32        25, 2, R_IMM(10)           ; s25 = b * 1024
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_LSHLREV_B32_E32 2,  R_IMM(3), 0            ; v2 = tid * 8
    R4_V_ADD_NC_U32_E32  3,  24, 2                  ; v3 = FP8 payload push off
    R4_V_ADD_NC_U32_E32  19, 24, 12                 ; v19 = FP8 scale push off (+ wave_id*4)

    R4_S_WAIT_KMCNT      0                          ; ensure rotated peer ptrs & s[46:49] valid

    ; Push 8B FP8 payload into 3 same-parity remote-package peers + self
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 32, 0         ; inbox[(my_rank + 2) & 7]
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 34, 0         ; inbox[(my_rank + 4) & 7]
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 36, 0         ; inbox[(my_rank + 6) & 7]
    G1250_GLOBAL_STORE_B64_SYS 3, 16, 48, 0         ; inbox[my_rank] (self-push last)

    ; Lane 0 pushes 4B wave E8M0 scale at +512 to 3 same-parity peers + self
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_skip_sc_st
    G1250_GLOBAL_STORE_B32_SYS 19, 18, 32, 512
    G1250_GLOBAL_STORE_B32_SYS 19, 18, 34, 512
    G1250_GLOBAL_STORE_B32_SYS 19, 18, 36, 512
    G1250_GLOBAL_STORE_B32_SYS 19, 18, 48, 512
.p1_skip_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 24
%else
    ; Pack 8 reduced F32s (v[32:39]) -> 4 sanitized BF16 dwords (v[16:19], RESERVED!)
    G1250_PACK_2F32_TO_BF16_SANITIZED 16, 32, 33, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 17, 34, 35, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 18, 36, 37, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 19, 38, 39, 4, 5, 28, 29, 30, 31

    ; Push offset: cur_slot_bytes + my_rank * msg_bytes + b * 1024 + tid * 16 (v3 RESERVED!)
    R4_S_MUL_I32         24, 18, 50                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 19, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_S_LSHL_B32        25, 2, R_IMM(10)           ; s25 = b * 1024
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_ADD_NC_U32_E32  3,  24, 11                 ; v3 = push_byte_off

    R4_S_WAIT_KMCNT      0                          ; ensure rotated peer ptrs & s[46:49] valid

    ; Push 16B into 3 same-parity remote-package peers + self (twin receives via Phase 2 DPX)
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, 0        ; inbox[(my_rank + 2) & 7]
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 34, 0        ; inbox[(my_rank + 4) & 7]
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 36, 0        ; inbox[(my_rank + 6) & 7]
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 48, 0        ; inbox[my_rank] (self-push last)
%endif

    ; ========================================================================
    ; Phase 2: Spin-wait on OWN local inbox (s[48:49]) for rank r = wave_id
    ; + DPX-forward same-parity waves to inbox[twin] (s[46:47])
    ; -> unpack 16 consecutive gathered F32s into v[32:47]
    ; ========================================================================
.phase2:
    R4_S_WAIT_KMCNT      0                          ; ensure s[48:49] = my_inbox & s[46:47] = twin_inbox valid

%if LAMP_INTER_FP8
    ; v10 = wave_id * msg_bytes + b * 1024 + lane * 16 (FP8 payload base, reused in Phase 3d!)
    ; v11 = wave_id * msg_bytes + b * 1024 + (lane >> 4) * 4 (FP8 scale base, reused in Phase 3d!)
    ; lanes 0..15 read scale_lo (+512, elems 0..255 from Phase 1 Wave 0)
    ; lanes 16..31 read scale_hi (+516, elems 256..511 from Phase 1 Wave 1)
    R4_S_MUL_I32         24, 52, 50                 ; s24 = wave_id * msg_bytes
    R4_S_LSHL_B32        25, 2, R_IMM(10)           ; s25 = b * 1024
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 13            ; v5 = lane * 16
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off (FP8 payload)
    R4_V_LSHRREV_B32_E32 5, R_IMM(4), 13            ; v5 = lane >> 4 (0 or 1)
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5             ; v5 = (lane >> 4) * 4 (0 or 4)
    R4_V_ADD_NC_U32_E32  11, 24, 5                  ; v11 = base_scale_off (FP8 scale)

    R4_V_ADD_NC_U32_E32  9,  19, 10                 ; v9 = cur_slot + base_rank_off
    R4_V_ADD_NC_U32_E32  53, 19, 11                 ; v53 = cur_slot + base_scale_off

    ; Uniform wave check: s44 == 0 iff (my_rank & 1) == (wave_id & 1) (same-parity -> DPX forward!)
    R4_S_XOR_B32         44, 18, 52
    R4_S_AND_B32         44, 44, R_IMM(1)
    R4_S_MOV_B32_LIT     51, 0x04000000             ; s51 = spin-timeout guard (~1-2s)

    ; Single B128_SYS loads ALL 16 FP8 bytes (v[48:51]) + B32_SYS loads scale_lo/hi (v52)
.ag_fp8_spin:
    G1250_GLOBAL_LOAD_B128_SYS 48, 9,  48, 0
    G1250_GLOBAL_LOAD_B32_SYS  52, 53, 48, 512
    R4_S_WAIT_LOADCNT    0

    ; Check both scale_lo/hi != 0x80008000 and bytes 1 & 3 of all 4 payload dwords != 0x80
    R4_V_CMP_EQ_U32_E32  75, 52
    R4_S_CBRANCH_VCCNZ   .ag_fp8_delay
    %assign _d 0
    %rep 4
    R4_V_AND_B32_E32     2, 73, (48 + _d)           ; byte 1
    R4_V_CMP_EQ_U32_E32  30, 2                      ; == 0x00008000?
    R4_S_CBRANCH_VCCNZ   .ag_fp8_delay
    R4_V_AND_B32_E32     2, 74, (48 + _d)           ; byte 3
    R4_V_CMP_EQ_U32_E32  31, 2                      ; == 0x80000000?
    R4_S_CBRANCH_VCCNZ   .ag_fp8_delay
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .ag_fp8_got

.ag_fp8_delay:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_fp8_spin
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ag_fp8_got:
    ; DPX-forward exact FP8 payload (1x B128_SYS) + scales (lanes 0 & 16, B32_SYS) to inbox[twin]
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_fp8_skip_fwd
    G1250_GLOBAL_STORE_B128_SYS 9, 48, 46, 0
    R4_V_AND_B32_E32     2, R_IMM(15), 13           ; lane & 15 == 0 -> lanes 0 & 16
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ag_fp8_skip_sc_fwd
    G1250_GLOBAL_STORE_B32_SYS 53, 52, 46, 512
.ag_fp8_skip_sc_fwd:
    R4_S_MOV_B32         S_EXEC_LO, 24
.ag_fp8_skip_fwd:
    ; Unpack 16 FP8 bytes -> 16 F32s in v[32:47], scaled by lane's S = (v52 << 23) in v54
    R4_V_LSHLREV_B32_E32 54, R_IMM(23), 52
    %assign _d 0
    %rep 4
    G1250_UNPACK_FP8_BYTE_VSCALE (32 + _d * 4 + 0), (48 + _d), 0
    G1250_UNPACK_FP8_BYTE_VSCALE (32 + _d * 4 + 1), (48 + _d), 1
    G1250_UNPACK_FP8_BYTE_VSCALE (32 + _d * 4 + 2), (48 + _d), 2
    G1250_UNPACK_FP8_BYTE_VSCALE (32 + _d * 4 + 3), (48 + _d), 3
    %assign _d _d + 1
    %endrep

    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .phase2_done
    R4_S_WAIT_STORECNT   0                          ; drain DPX forwards before Phase 3a/3b reuses v[48:55]
.phase2_done:
%else
    ; v10 = wave_id * msg_bytes + b * 1024 + lane * 32
    R4_S_MUL_I32         24, 52, 50                 ; s24 = wave_id * msg_bytes
    R4_S_LSHL_B32        25, 2, R_IMM(10)           ; s25 = b * 1024
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_LSHLREV_B32_E32 5, R_IMM(5), 13            ; v5 = lane * 32
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off (reused in Phase 3d!)
    R4_V_ADD_NC_U32_E32  9,  19, 10                 ; v9 = cur_slot_bytes + base_rank_off (constant in Phase 2!)

    ; Uniform wave check: s44 == 0 iff (my_rank & 1) == (wave_id & 1) (same-parity -> DPX forward!)
    R4_S_XOR_B32         44, 18, 52
    R4_S_AND_B32         44, 44, R_IMM(1)
    R4_S_MOV_B32_LIT     51, 0x04000000             ; s51 = spin-timeout guard (~1-2s)

    ; Disjoint vdata regs v[48:51] (half 0) & v[52:55] (half 1) for async DPX forwards!
    G1250_AG_SPIN_HALF   0, 0,  32, 48              ; elems [tid*16 + 0..7] -> v[32:39] (buf v[48:51])
    G1250_AG_SPIN_HALF   1, 16, 40, 52              ; elems [tid*16 + 8..15] -> v[40:47] (buf v[52:55])

    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .phase2_done
    R4_S_WAIT_STORECNT   0                          ; drain DPX forwards before Phase 3a/3b reuses v[48:55]
.phase2_done:
%endif

    ; ========================================================================
    ; Phase 3a: Zero-Centered pre_expert_norm (dim=4096, eps=s21)
    ; Skipped if pre_norm_w == 0!
    ; ========================================================================
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_norm

    ; Issue pre_norm_w loads early (v[48:55]) to hide latency behind LDS sum_sq!
    R4_GLOBAL_LOAD_B128  48, 1, 12, 0               ; w_bf16[0..7]
    R4_GLOBAL_LOAD_B128  52, 1, 12, 16              ; w_bf16[8..15]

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
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; Wait for pre_norm_w loads (v[48:55]) and apply y[j] = ((w[j] + 1.0f) * x[j]) * inv_rms
    R4_S_WAIT_LOADCNT    0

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

.skip_norm:
    ; ========================================================================
    ; Phase 3b: Optional BF16 Store (if out_bf16 != 0, e.g. L0/L61 BF16 MoE)
    ; ========================================================================
    R4_S_CMP_EQ_U32      55, R_IMM(0)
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
    ; Phase 3c: Optional OCP MXFP4 Quant + Store (if out_fp4 != 0, L1..60)
    ; Preserves v[48:55] in case out_bf16 stores are still in flight!
    ; ========================================================================
    R4_S_CMP_EQ_U32      56, R_IMM(0)
    R4_S_CBRANCH_SCC1    .clr_slot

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

    ; ========================================================================
    ; Phase 3d: Reset own inbox's clr_slot ((c + 2) % 3) for this thread's 32B
    ; ========================================================================
.clr_slot:
    R4_V_ADD_NC_U32_E32  9, 20, 10                  ; v9 = clr_slot_bytes + base_rank_off
    R4_V_MOV_B32_LIT     20, 0x80008000             ; v[20:23] = {SENT2 x 4} (never overlaps v[16:19])
    R4_V_MOV_B32_LIT     21, 0x80008000
    R4_V_MOV_B32_LIT     22, 0x80008000
    R4_V_MOV_B32_LIT     23, 0x80008000

%if LAMP_INTER_FP8
    ; Clear 16B FP8 payload (1x B128_SYS) + lanes 0 & 16 clear 4B scales (+512/+516, B32_SYS)
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0        ; bytes [0..15]
    R4_V_ADD_NC_U32_E32  9, 20, 11                  ; v9 = clr_slot_bytes + base_scale_off
    R4_V_AND_B32_E32     2, R_IMM(15), 13           ; lane & 15 == 0 -> lanes 0 & 16
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_clr_sc
    G1250_GLOBAL_STORE_B32_SYS 9, 20, 48, 512
.skip_clr_sc:
    R4_S_MOV_B32         S_EXEC_LO, 24
%else
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0        ; bytes [0..15]
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 16       ; bytes [16..31]
%endif

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
