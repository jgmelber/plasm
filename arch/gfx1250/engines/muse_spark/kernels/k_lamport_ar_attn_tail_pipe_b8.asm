; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ar_attn_tail_b8.asm
; Stage-8 4-in-1 Super-Fused Attention Tail:
; Zero-Barrier 8-GPU Lamport B128 BF16 AllReduce
; + Weightless post_attn_norm (32B LDS 8-wave sum_sq)
; + res_gate_attn (in-place x_hidden update)
; + pre_ffn_norm (zero-centered -> out_bf16 + optional out_f32)
; Target: gfx1250, Wave32
;
; Eliminates 3 inter-kernel barriers + 3 HBM4 round-trips on all 62 layers:
; k_lamport_ar_8gpu_b128 -> k_rmsnorm_muse (post_attn_norm) ->
; k_res_gate_b8 (res_gate_attn) -> k_rmsnorm_bf16_fused (pre_ffn_norm)
;
; Algorithm (dim = 8192, 1 WG of 256 threads per token b = 0..B-1):
; Each thread tid (0..255) owns 32 floats in 4 contiguous 8-float chunks:
; - Chunk 0: [tid*8 .. +7] (F32 off: tid*32 + 0, BF16 off: tid*16 + 0)
; - Chunk 1: [2048 + tid*8 .. +7] (F32 off: tid*32 + 8192, BF16 off: tid*16 + 4096)
; - Chunk 2: [4096 + tid*8 .. +7] (F32 off: tid*32 + 16384, BF16 off: tid*16 + 8192)
; - Chunk 3: [6144 + tid*8 .. +7] (F32 off: tid*32 + 24576, BF16 off: tid*16 + 12288)
;
; Phase 1-2 (2-Level DPX+XGMI Split-Half Lamport AllReduce):
; Even rank owns Half 0 (Chunks 0,1: +0,+4096); Odd rank owns Half 1 (Chunks 2,3: +8192,+12288).
; Step 1 (Intra-package DPX, twin = r ^ 1): push non-owned half to inbox[twin] slot r,
; spin-wait own inbox slot twin for owned half, F32-reduce owned_half += twin.
; Step 2 (Inter-package 4-way XGMI, rotated p1=(r+2)&7, p2=(r+4)&7, p3=(r+6)&7):
; push reduced owned half to p1,p2,p3 slot r, spin-wait own inbox slots p1,p2,p3,
; F32-reduce owned_half += p1 + p2 + p3 (4x less inter-package XGMI traffic!).
; Step 3 (Intra-package DPX broadcast, twin = r ^ 1): push fully-reduced owned half
; to inbox[twin] slot twin, spin-wait own inbox slot r for twin's fully-reduced
; non-owned half. All 5 used slots {twin, p1, p2, p3, r} are 100% disjoint!
; Phase 3 (post_attn_norm -> res_gate_attn -> pre_ffn_norm -> Clear 5 Half-Slots):
; 3a) Weightless RMSNorm on v[32:63] (eps_post, 32B LDS 8-wave sum_sq).
; 3b) res_gate_attn: beta = sigmoid(bf16(res_gate_w) * inv_temp),
; alpha = sqrt(max(1 - beta^2, 1e-3)), x_new = alpha * x + beta * y;
; writes x_new to x_hidden[b, :] in-place and accumulates sum_sq_pre.
; 3c) Zero-centered pre_ffn_norm (eps_pre, eff_w = pre_ffn_w + 1.0f):
; writes out_bf16[b, :] (BF16) and optional out_f32[b, :] (if non-null).
; 3d) Resets ONLY the 5 used half-slots in own inbox's clr_slot ((c + 2) % 3)
; back to {0x80008000 x 4} , waits storecnt 0, exits.
;
; Kernarg (144B, 16B-aligned):
; +0x00: u64 x_hidden (f32[B, 8192], updated in-place by res_gate_attn)
; +0x08: u64 in_local_f32 (f32[split_k, B, 8192], local O-proj partials, ws.sk_partials)
; +0x10: u64 out_bf16 (bf16[B, 8192], pre_ffn_norm BF16 output -> ws.x_bf16)
; +0x18: u64 out_f32 (optional f32[B, 8192] -> ws.x_norm; 0 to skip)
; +0x20: u64 res_gate_w (bf16[8192], res_gate_attn weights)
; +0x28: u64 pre_ffn_w (bf16[8192], pre_ffn_norm weights, zero-centered)
; +0x30: u32 B (batch size, e.g. 8)
; +0x34: u32 my_rank (0..7)
; +0x38: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * 8192 * 2))
; +0x3C: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * 8192 * 2))
; +0x40: f32 eps_post (post_attn_norm eps, e.g. 1e-8f = 0x322BCC77 or 1e-5f)
; +0x44: f32 eps_pre (pre_ffn_norm eps, e.g. 1e-5f = 0x3727C5AC)
; +0x48: f32 inv_temp (1.0 / 0.3 = 3.3333333f = 0x40555555)
; +0x4C: u32 split_k (0 or 1 = single slice; >= 2 = fused split-K reduction)
; +0x50: u64 inbox_p0 (GPU 0 3-slot Lamport inbox base, g_lamp_ar8k_inboxes[0])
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
; vgprs = 80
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

; Wait for monotonic wave completion flag *(u32 *)done_flag_ptr >= target_cnt
; Clobbers: s[24:28], v1, v2 (preserves s[0:23], v0, EXEC)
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
; Result wave_max is broadcast to all 32 lanes in %1.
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

; Pack 4 F32s (read-only) -> 4 sanitized FP8 bytes in vdst (uses temps v2, v4, v5, v6)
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

; Unpack 1 OCP E4M3FN byte (byte_idx 0..3 of v_dw) -> F32 and FMAC: v_acc += s68 * val.
; Expects SGPRs: s31=0x80000000, s62=0x000003C0, s63=0x3B000000, s64=0x0000007F, s68=scale_f32
%macro G1250_UNPACK_FP8_BYTE_FMAC 3     ; v_acc, v_dw, byte_idx (0..3)
%if %3 == 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(24), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_AND_B32_E32     4, 64, %2
%elif %3 == 1
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(8), %2
    R4_V_AND_B32_E32     4, 64, 4
%elif %3 == 2
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), %2
    R4_V_AND_B32_E32     4, 64, 4
%else
    R4_V_AND_B32_E32     2, 31, %2
    R4_V_LSHRREV_B32_E32 4, R_IMM(24), %2
    R4_V_AND_B32_E32     4, 64, 4
%endif
    R4_V_ADD_NC_U32_E32  5, 62, 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(20), 5
    R4_V_CVT_F32_U32_E32 6, R_VSRC(4)
    R4_V_MUL_F32_E32     6, 63, 6
    R4_V_CMP_LT_U32_E32  R_IMM(7), 4
    R4_V_CNDMASK_B32_E32 5, R_VSRC(6), 5
    R4_V_OR_B32_E32      5, R_VSRC(2), 5
    R4_V_FMAC_F32_E32    %1, 68, 5
%endmacro
%endif

; 2-Level DPX+XGMI Split-Half Lamport AllReduce (dim=8192, 2 chunks per half):
; %1 = tag (even/odd)
; %2 = own_f32_base (32 for even, 48 for odd)
; %3 = non_f32_base (48 for even, 32 for odd)
; %4 = own_off (0 for even, 8192 for odd)
; %5 = non_off (8192 for even, 0 for odd)
; Uses: s[32:33]=inbox[twin], s[34:35]=inbox[p1], s[36:37]=inbox[p2], s[38:39]=inbox[p3],
; s[48:49]=inbox[my_rank], s40=twin, s41=p1, s17=my_rank, s18=cur_slot_bytes,
; s50=msg_bytes, s51=timeout, v10=bf16_msg_off, v3=push_off(my_rank -> twin)
%macro G1250_AR8K_2LEVEL 5
    ; --- Step 1: Intra-package DPX exchange (twin = my_rank ^ 1) ---
    ; Pack non-owned half (v[%3..+15]) -> v[16:23] (destructive; overwritten in Step 3)
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED (16 + _p), (%3 + _p * 2), (%3 + _p * 2 + 1), 2, 4, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    ; Push non-owned half to inbox[twin] at slot src=my_rank, off=%5
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, (%5)
    G1250_GLOBAL_STORE_B128_SYS 3, 20, 32, (%5 + 4096)

    ; Spin-wait own inbox at slot src=twin, off=%4 for twin's owned-half contribution
    R4_S_MUL_I32         24, 40, 50                 ; s24 = twin * msg_bytes
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot_bytes + twin * msg_bytes
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = twin slot off
.s1_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%4)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%4 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s1_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s1_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s1_got_%1

.s1_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s1_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s1_got_%1:
    ; Reduce owned_half = local_owned + twin_owned (F32)
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2),     R_VSRC(%2 + _d * 2),     2
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2 + 1), R_VSRC(%2 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    ; --- Step 2: Inter-package 4-way XGMI AllReduce on owned half (rotated p1,p2,p3) ---
%if LAMP_INTER_FP8
    ; Per-Wave32 dynamic E8M0 scale + OCP FP8 E4M3FN (2x inter-package byte reduction!)
    ; 1) Local max_abs across owned 16 F32s -> v2, then 5-step Wave32 ds_bpermute max
    R4_V_AND_B32_E32     2, 56, (%2 + 0)
    %assign _j 1
    %rep 15
    R4_V_AND_B32_E32     4, 56, (%2 + _j)
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 4
    %assign _j _j + 1
    %endrep
    G1250_WAVE32_MAX_F32 2, 13, 4, 5

    ; 2) Scalar E8M0 power-of-2 scale: e8m0 = clamp((exp(wave_max) - 7), 1, 248)
    ; inv_S = (254 - e8m0) << 23 (wave_max * inv_S < 256.0f < 448.0f, zero overflow!)
    R4_V_READFIRSTLANE_B32 68, 2
    R4_S_LSHR_B32        68, 68, R_IMM(23)          ; s68 = exp (0..255)
    R4_S_CMP_LT_U32      68, R_IMM(8)
    R4_S_CBRANCH_SCC0    .s2_exp_ok_%1
    R4_S_MOV_B32         68, R_IMM(8)
.s2_exp_ok_%1:
    R4_S_SUB_CO_U32      68, 68, R_IMM(7)           ; s68 = e8m0 (1..248, never 0x80008000!)
    R4_S_MOV_B32_LIT     69, 254
    R4_S_SUB_CO_U32      69, 69, 68
    R4_S_LSHL_B32        69, 69, R_IMM(23)          ; s69 = inv_S = 2^(127 - e8m0)

    ; 3) Non-destructively pack 16 F32s -> 4 sanitized FP8 dwords in v[24:27] (16B = 1x B128_SYS!)
    %assign _p 0
    %rep 4
    G1250_PACK_4F32_TO_FP8_RO (24 + _p), (%2 + _p * 4), (%2 + _p * 4 + 1), (%2 + _p * 4 + 2), (%2 + _p * 4 + 3)
    %assign _p _p + 1
    %endrep

    ; 4) Push 16B FP8 payload (1x B128_SYS per peer) + lane-0 4B E8M0 scale (1x B32_SYS per peer)
    ; Payload at [own_off + 0..4095], 8 wave scales at [own_off + 4096 + wave_id*4]
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 34, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 36, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 38, (%4)

    R4_V_MOV_B32_E32     28, 68                     ; v28 = {e8m0, 0, 0, 0} (reserved until Step 3!)
    R4_S_MUL_I32         24, 17, 50                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 24, 70                 ; s24 += b * 16384
    R4_V_ADD_NC_U32_E32  29, 24, 12                 ; v29 = scale push off (+ wave_id*4, reserved!)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13               ; lane 0 only
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .s2_skip_sc_st_%1
    G1250_GLOBAL_STORE_B32_SYS 29, 28, 34, (%4 + 4096)
    G1250_GLOBAL_STORE_B32_SYS 29, 28, 36, (%4 + 4096)
    G1250_GLOBAL_STORE_B32_SYS 29, 28, 38, (%4 + 4096)
.s2_skip_sc_st_%1:
    R4_S_MOV_B32         S_EXEC_LO, 24

    ; 5) Spin-wait own inbox at slots p1, p2, p3 for FP8 payload (1x B128_SYS) + wave scale (1x B32_SYS)
    R4_S_MOV_B32         26, 41                     ; s26 = peer_rank = p1
    R4_S_MOV_B32         52, R_IMM(3)               ; s52 = 3 same-parity peers
.s2_peer_lp_%1:
    R4_S_MUL_I32         24, 26, 50
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot + peer * msg_bytes
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = payload recv off (+ b*16384 + tid*16)
    R4_S_ADD_CO_U32      24, 24, 70                 ; s24 += b * 16384
    R4_V_ADD_NC_U32_E32  30, 24, 12                 ; v30 = scale recv off (+ wave_id*4)
.s2_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9,  48, (%4)
    G1250_GLOBAL_LOAD_B32_SYS  68, 30, 48, (%4 + 4096)
    R4_S_WAIT_LOADCNT    0

    ; Check scale dword != 0x80008000 and bytes 1 & 3 of all 4 payload dwords != 0x80
    R4_V_CMP_EQ_U32_E32  67, 68
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    %assign _d 0
    %rep 4
    R4_V_AND_B32_E32     2, 65, (64 + _d)           ; byte 1
    R4_V_CMP_EQ_U32_E32  30, 2                      ; == 0x00008000?
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    R4_V_AND_B32_E32     2, 66, (64 + _d)           ; byte 3
    R4_V_CMP_EQ_U32_E32  31, 2                      ; == 0x80000000?
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s2_got_%1

.s2_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s2_got_%1:
    ; Reconstruct F32 scale S = e8m0 << 23 in s68, unpack 16 FP8 bytes & FMAC into owned_half
    R4_V_READFIRSTLANE_B32 68, 68
    R4_S_LSHL_B32        68, 68, R_IMM(23)          ; s68 = S = 2^(e8m0 - 127)
    %assign _d 0
    %rep 4
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + _d * 4 + 0), (64 + _d), 0
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + _d * 4 + 1), (64 + _d), 1
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + _d * 4 + 2), (64 + _d), 2
    G1250_UNPACK_FP8_BYTE_FMAC (%2 + _d * 4 + 3), (64 + _d), 3
    %assign _d _d + 1
    %endrep
    R4_S_ADD_CO_U32      26, 26, R_IMM(2)
    R4_S_AND_B32         26, 26, R_IMM(7)           ; next same-parity peer
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_peer_lp_%1
%else
    ; Non-destructively pack reduced owned half -> v[24:31] (disjoint from Step 1 v[16:23])
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO (24 + _p), (%2 + _p * 2), (%2 + _p * 2 + 1), 2, 4, 5, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    ; Push reduced owned half to rotated same-parity peers p1, p2, p3 at slot src=my_rank, off=%4
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 34, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 34, (%4 + 4096)
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 36, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 36, (%4 + 4096)
    G1250_GLOBAL_STORE_B128_SYS 3, 24, 38, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 28, 38, (%4 + 4096)

    ; Spin-wait own inbox at slots p1, p2, p3 (off=%4) and accumulate into owned_half F32
    R4_S_MOV_B32         26, 41                     ; s26 = peer_rank = p1
    R4_S_MOV_B32         52, R_IMM(3)               ; s52 = 3 same-parity peers
.s2_peer_lp_%1:
    R4_S_MUL_I32         24, 26, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = cur_slot + peer * msg_bytes + bf16_msg_off
.s2_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%4)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%4 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s2_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s2_got_%1

.s2_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s2_got_%1:
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2),     R_VSRC(%2 + _d * 2),     2
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_ADD_F32_E32     (%2 + _d * 2 + 1), R_VSRC(%2 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep
    R4_S_ADD_CO_U32      26, 26, R_IMM(2)
    R4_S_AND_B32         26, 26, R_IMM(7)           ; next same-parity peer
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_peer_lp_%1
%endif

    ; --- Step 3: Intra-package DPX broadcast (twin = my_rank ^ 1) ---
    ; Drain Step 1/2 stores so v3 & v[16:23] are free to reuse
    R4_S_WAIT_STORECNT   0

    ; Non-destructively pack fully-reduced owned half -> v[16:23]
    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO (16 + _p), (%2 + _p * 2), (%2 + _p * 2 + 1), 2, 4, 5, 28, 29, 30, 31
    %assign _p _p + 1
    %endrep

    ; Push fully-reduced owned half to inbox[twin] at slot src=twin, off=%4 (= non_owned_off(twin))
    R4_S_MUL_I32         24, 40, 50                 ; s24 = twin * msg_bytes
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot_bytes + twin * msg_bytes
    R4_V_ADD_NC_U32_E32  3,  24, 10                 ; v3 = twin slot off
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, (%4)
    G1250_GLOBAL_STORE_B128_SYS 3, 20, 32, (%4 + 4096)

    ; Spin-wait own inbox at slot src=my_rank, off=%5 for twin's fully-reduced non-owned half
    R4_S_MUL_I32         24, 17, 50                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = my_rank slot off
.s3_spin_%1:
    G1250_GLOBAL_LOAD_B128_SYS 64, 9, 48, (%5)
    G1250_GLOBAL_LOAD_B128_SYS 68, 9, 48, (%5 + 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s3_delay_%1
    R4_V_AND_B32_E32     2, 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .s3_delay_%1
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .s3_got_%1

.s3_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s3_spin_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.s3_got_%1:
    ; Unpack twin's fully-reduced non-owned half directly into v[%3..+15]
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (%3 + _d * 2),     R_IMM(16), (64 + _d)
    R4_V_AND_B32_E32     (%3 + _d * 2 + 1), 29,        (64 + _d)
    %assign _d _d + 1
    %endrep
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

; Apply exact Muse Spark residual gate to one element (v_gate_f32 in v76):
; x_new = alpha * x_old + beta * y; v2 += x_new^2; v_y_dst = x_new
; Uses: v76 (gate_f32 -> beta), v77 (alpha -> x_new), v78 (rsqrt tmp),
; s22 (inv_temp), s53 (-log2(e)), s55 (0.001f), v2 (sum_sq_pre)
%macro G1250_RES_GATE_ELEM 2            ; v_x_old, v_y_inout
    R4_V_MUL_F32_E32     76, 22, 76                 ; v76 = w = gate_w * inv_temp
    R4_V_MUL_F32_E32     76, 53, 76                 ; v76 = -w * log2(e)
    R4_V_EXP_F32_E32     76, R_VSRC(76)             ; v76 = exp(-w)
    R4_V_ADD_F32_E32     76, R_F1, 76               ; v76 = 1.0 + exp(-w)
    R4_V_RCP_F32_E32     76, R_VSRC(76)             ; v76 = beta = sigmoid(w)

    R4_V_MUL_F32_E32     77, R_VSRC(76), 76         ; v77 = beta^2
    R4_V_SUB_F32_E32     77, R_F1, 77               ; v77 = 1.0 - beta^2
    R4_V_MAX_NUM_F32_E32 77, 55, 77                 ; v77 = alpha_sq = max(1 - beta^2, 0.001f)
    R4_V_RSQ_F32_E32     78, R_VSRC(77)             ; v78 = rsqrt(alpha_sq)
    R4_V_MUL_F32_E32     77, R_VSRC(77), 78         ; v77 = alpha

    R4_V_MUL_F32_E32     77, R_VSRC(77), %1         ; v77 = alpha * x_old
    R4_V_FMAC_F32_E32    77, R_VSRC(76), %2         ; v77 = alpha * x_old + beta * y
    R4_V_MOV_B32_E32     %2, R_VSRC(77)             ; v_y_inout = x_new
    R4_V_FMAC_F32_E32    2,  R_VSRC(77), 77         ; v2 += x_new^2
%endmacro

GFX1250_KERNEL_DESC 256, 160, 32, 80, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load first 80B of kernargs (5 peer inbox pointers loaded via indexed B64 below):
    ; s[4:5]=x_hidden, s[6:7]=in_local_f32, s[8:9]=out_bf16, s[10:11]=out_f32
    ; s[12:13]=res_gate_w, s[14:15]=pre_ffn_w, s16=B, s17=my_rank
    ; s18=cur_slot_bytes, s19=clr_slot_bytes, s20=eps_post, s21=eps_pre
    ; s22=inv_temp, s23=split_k
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:
    ; bar=0 pipelined wait on producer GEMM wave-completion flag (+0x90)
    G1250_PIPE_WAIT_FLAG 0x90

    ; Record optional out_f32 non-null flag (s54 != 0 -> write out_f32)
    R4_S_OR_B32          54, 10, 11

    ; Compute 2-level peer ranks & load 5 needed inbox pointers in parallel:
    ; s40 = twin = my_rank ^ 1 -> s[32:33] = inbox[twin]
    ; s41 = p1 = (my_rank + 2) & 7 -> s[34:35] = inbox[p1]
    ; s42 = p2 = (my_rank + 4) & 7 -> s[36:37] = inbox[p2]
    ; s43 = p3 = (my_rank + 6) & 7 -> s[38:39] = inbox[p3]
    ; s17 = my_rank -> s[48:49] = inbox[my_rank]
    R4_S_XOR_B32         40, 17, R_IMM(1)
    R4_S_ADD_CO_U32      41, 17, R_IMM(2)
    R4_S_AND_B32         41, 41, R_IMM(7)
    R4_S_ADD_CO_U32      42, 17, R_IMM(4)
    R4_S_AND_B32         42, 42, R_IMM(7)
    R4_S_ADD_CO_U32      43, 17, R_IMM(6)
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

    R4_S_LSHL_B32        24, 17, R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox[my_rank]

    ; Advance per-token pointers:
    ; f32_row_off = b * 32768 (b << 15)
    ; bf16_row_off = b * 16384 (b << 14)
    R4_S_LSHL_B32        24, 2, R_IMM(15)           ; s24 = b * 32768
    R4_S_LSHL_B32        25, 2, R_IMM(14)           ; s25 = b * 16384
    R4_S_ADD_CO_U32      4,  4,  24
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)           ; s[4:5] = &x_hidden[b, 0]
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)           ; s[6:7] = &in_local_f32[b, 0]
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)           ; s[8:9] = &out_bf16[b, 0]
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; s[10:11] = &out_f32[b, 0]

    ; Precompute thread byte offsets & wave reduction helpers:
    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32 (F32 chunk off)
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16 (BF16 chunk off)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_MOV_B32_LIT     14, 0x39000000             ; v14 = 1.0f / 8192.0f (exact 2^-13)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; ========================================================================
    ; Phase 1: Load 32 local F32 partials -> RNE sanitized BF16 -> Push 8 peers
    ; ========================================================================
    G1250_GLOBAL_LOAD_B128_DEV 32, 1, 6, 0          ; Chunk 0 [0..3]
    G1250_GLOBAL_LOAD_B128_DEV 36, 1, 6, 16         ; Chunk 0 [4..7]
    G1250_GLOBAL_LOAD_B128_DEV 40, 1, 6, 8192       ; Chunk 1 [8..11]
    G1250_GLOBAL_LOAD_B128_DEV 44, 1, 6, 8208       ; Chunk 1 [12..15]
    G1250_GLOBAL_LOAD_B128_DEV 48, 1, 6, 16384      ; Chunk 2 [16..19]
    G1250_GLOBAL_LOAD_B128_DEV 52, 1, 6, 16400      ; Chunk 2 [20..23]
    G1250_GLOBAL_LOAD_B128_DEV 56, 1, 6, 24576      ; Chunk 3 [24..27]
    G1250_GLOBAL_LOAD_B128_DEV 60, 1, 6, 24592      ; Chunk 3 [28..31]

    ; Compute inbox offsets while loads are in flight:
    ; s50 = msg_bytes = B * 16384 (B << 14)
    ; v10 = bf16_msg_off = b * 16384 + tid * 16
    ; v3 = push_byte_off = cur_slot_bytes + my_rank * msg_bytes + bf16_msg_off
    R4_S_LSHL_B32        50, 16, R_IMM(14)          ; s50 = msg_bytes = B * 16384
    R4_V_ADD_NC_U32_E32  10, 25, 11                 ; v10 = b * 16384 + tid * 16
    R4_S_MUL_I32         24, 17, 50                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  3,  24, 10                 ; v3 = push_byte_off

    ; Constants for RNE BF16 pack, sanitization, sentinel check, and res_gate
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask
    R4_S_MOV_B32_LIT     30, 0x00008000             ; s30 = lo16 -0.0 / FP8 byte 1 sentinel
    R4_S_MOV_B32_LIT     31, 0x80000000             ; s31 = hi16 -0.0 / FP8 byte 3 / sign31
    R4_S_MOV_B32_LIT     53, 0xBFB8AA3B             ; s53 = -log2(e) = -1.44269504f
    R4_S_MOV_B32_LIT     55, 0x3A83126F             ; s55 = 0.001f (alpha_sq clamp min)
%if LAMP_INTER_FP8
    R4_S_MOV_B32         70, 25                     ; s70 = b * 16384 (for wave scale off)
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
    R4_S_WAIT_LOADCNT    0                          ; ensure local F32 partials v[32:63] valid
    R4_S_MOV_B32_LIT     51, 0x04000000             ; s51 = spin-timeout guard (~1-2s)

    ; Optional fused Split-K reduction when split_k >= 2 (0 or 1 = exact sk=1 fast path)
    ; Accumulates slices k = 1..split_k-1 from in_local_f32 + k * (B * 32768) into v[32:63]
    ; using free scratch v[16:31] (chunks 0..1) and v[64:79] (chunks 2..3) (all 8 B128 loads in flight).
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_done

    R4_S_LSHL_B32        25, 16, R_IMM(15)          ; s25 = sk_slice_bytes = B * 32768
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)           ; s23 = remaining slices (split_k - 1)
.sk_lp:
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)           ; s[6:7] += B * 32768
    G1250_GLOBAL_LOAD_B128_DEV 16, 1,  6, 0         ; Chunk 0 [0..3]
    G1250_GLOBAL_LOAD_B128_DEV 20, 1,  6, 16        ; Chunk 0 [4..7]
    G1250_GLOBAL_LOAD_B128_DEV 24, 1,  6, 8192      ; Chunk 1 [8..11]
    G1250_GLOBAL_LOAD_B128_DEV 28, 1,  6, 8208      ; Chunk 1 [12..15]
    G1250_GLOBAL_LOAD_B128_DEV 64, 1,  6, 16384     ; Chunk 2 [16..19]
    G1250_GLOBAL_LOAD_B128_DEV 68, 1,  6, 16400     ; Chunk 2 [20..23]
    G1250_GLOBAL_LOAD_B128_DEV 72, 1,  6, 24576     ; Chunk 3 [24..27]
    G1250_GLOBAL_LOAD_B128_DEV 76, 1,  6, 24592     ; Chunk 3 [28..31]
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 16
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (16 + _j)
    R4_V_ADD_F32_E32     (48 + _j), R_VSRC(48 + _j), (64 + _j)
    %assign _j _j + 1
    %endrep

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sk_lp
.sk_done:

    ; ========================================================================
    ; Phase 1-2: 2-Level DPX+XGMI Split-Half Lamport AllReduce (ZERO divergence!)
    ; ========================================================================
    R4_S_AND_B32         24, 17, R_IMM(1)           ; s24 = my_rank & 1
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_odd

    G1250_AR8K_2LEVEL    even, 32, 48, 0, 8192
    R4_S_BRANCH          .ar_done

.ar_odd:
    G1250_AR8K_2LEVEL    odd,  48, 32, 8192, 0

.ar_done:

    ; ========================================================================
    ; Phase 3a: Weightless post_attn_norm on v[32:63] (eps_post = s20)
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    %assign _j 0
    %rep 32
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _j), (32 + _j)
    %assign _j _j + 1
    %endrep

    ; Reduce sum_sq across 8 Wave32s via 32B LDS (uses v[64:71], preserves v3 & v[16:31])
    R4_WAVE32_SUM_F32    2, 64
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st1
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st1:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       64, 15, 0
    R4_DS_LOAD_B32       65, 15, 4
    R4_DS_LOAD_B32       66, 15, 8
    R4_DS_LOAD_B32       67, 15, 12
    R4_DS_LOAD_B32       68, 15, 16
    R4_DS_LOAD_B32       69, 15, 20
    R4_DS_LOAD_B32       70, 15, 24
    R4_DS_LOAD_B32       71, 15, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; ensure all waves read LDS before 3c reuse

    R4_V_ADD_F32_E32     64, R_VSRC(64), 65
    R4_V_ADD_F32_E32     66, R_VSRC(66), 67
    R4_V_ADD_F32_E32     68, R_VSRC(68), 69
    R4_V_ADD_F32_E32     70, R_VSRC(70), 71
    R4_V_ADD_F32_E32     64, R_VSRC(64), 66
    R4_V_ADD_F32_E32     68, R_VSRC(68), 70
    R4_V_ADD_F32_E32     2,  R_VSRC(64), 68         ; v2 = total sum_sq

    ; inv_rms_post = rsqrt(sum_sq / 8192 + eps_post); y[j] = attn_sum[j] * inv_rms_post
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 20
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 32
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; ========================================================================
    ; Phase 3b: res_gate_attn updating x_hidden[b, :] in-place + sum_sq_pre
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq_pre = 0.0f

    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  64, 1,  4,  (_c * 8192)        ; x_old[0..3]
    R4_GLOBAL_LOAD_B128  68, 1,  4,  (_c * 8192 + 16)   ; x_old[4..7]
    R4_GLOBAL_LOAD_B128  72, 11, 12, (_c * 4096)        ; gate_w_bf16[0..7]
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 76, R_IMM(16), (72 + _p)
    G1250_RES_GATE_ELEM  (64 + _p * 2),     (32 + _c * 8 + _p * 2)
    R4_V_AND_B32_E32     76, 29, (72 + _p)
    G1250_RES_GATE_ELEM  (64 + _p * 2 + 1), (32 + _c * 8 + _p * 2 + 1)
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8),     4, (_c * 8192)
    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8 + 4), 4, (_c * 8192 + 16)
    %assign _c _c + 1
    %endrep

    ; ========================================================================
    ; Phase 3c: pre_ffn_norm (ZERO_CENTER, eps_pre = s21) -> out_bf16 + opt out_f32
    ; ========================================================================
    R4_WAVE32_SUM_F32    2, 64
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st2
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st2:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       64, 15, 0
    R4_DS_LOAD_B32       65, 15, 4
    R4_DS_LOAD_B32       66, 15, 8
    R4_DS_LOAD_B32       67, 15, 12
    R4_DS_LOAD_B32       68, 15, 16
    R4_DS_LOAD_B32       69, 15, 20
    R4_DS_LOAD_B32       70, 15, 24
    R4_DS_LOAD_B32       71, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     64, R_VSRC(64), 65
    R4_V_ADD_F32_E32     66, R_VSRC(66), 67
    R4_V_ADD_F32_E32     68, R_VSRC(68), 69
    R4_V_ADD_F32_E32     70, R_VSRC(70), 71
    R4_V_ADD_F32_E32     64, R_VSRC(64), 66
    R4_V_ADD_F32_E32     68, R_VSRC(68), 70
    R4_V_ADD_F32_E32     2,  R_VSRC(64), 68         ; v2 = total sum_sq_pre

    ; inv_rms_pre = rsqrt(sum_sq_pre / 8192 + eps_pre)
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; Load all 32 pre_ffn_w BF16 weights into v[64:79]
    R4_GLOBAL_LOAD_B128  64, 11, 14, 0
    R4_GLOBAL_LOAD_B128  68, 11, 14, 4096
    R4_GLOBAL_LOAD_B128  72, 11, 14, 8192
    R4_GLOBAL_LOAD_B128  76, 11, 14, 12288

    ; Drain Phase 1 push stores (v[16:31]) & Phase 3b x_hidden stores (v[32:63])
    R4_S_WAIT_STORECNT   0
    R4_S_WAIT_LOADCNT    0

    ; y_pre[j] = ((w_pre[j] + 1.0f) * x_new[j]) * inv_rms_pre -> v[32:63]
    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     2
    R4_V_AND_B32_E32     4, 29, (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    ; Optional F32 store to out_f32 (ws.x_norm) if out_f32 != 0
    R4_S_CMP_EQ_U32      54, R_IMM(0)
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

    ; Non-destructive RNE pack v[32:63] -> v[64:79] and store to out_bf16 (ws.x_bf16)
    %assign _p 0
    %rep 16
    G1250_PACK_2F32_TO_BF16_RO (64 + _p), (32 + _p * 2), (32 + _p * 2 + 1), 4, 5, 6, 28, 29
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 11, 64, 8, 0
    G1250_GLOBAL_STORE_B128 11, 68, 8, 4096
    G1250_GLOBAL_STORE_B128 11, 72, 8, 8192
    G1250_GLOBAL_STORE_B128 11, 76, 8, 12288

    ; ========================================================================
    ; Phase 3d: Reset ONLY the 5 used half-slots in clr_slot ((c + 2) % 3)
    ; - Slots {twin, p1, p2, p3} at own_off (+0/+4096 if even, +8192/+12288 if odd)
    ; - Slot {my_rank} at non_off (+8192/+12288 if even, +0/+4096 if odd)
    ; ========================================================================
    R4_V_MOV_B32_LIT     16, 0x80008000             ; v[16:19] = {SENT2 x 4} (free after storecnt 0)
    R4_V_MOV_B32_LIT     17, 0x80008000
    R4_V_MOV_B32_LIT     18, 0x80008000
    R4_V_MOV_B32_LIT     19, 0x80008000

    R4_S_AND_B32         25, 17, R_IMM(1)           ; s25 = my_rank & 1
    R4_S_LSHL_B32        25, 25, R_IMM(13)          ; s25 = own_off (0 or 8192)
    R4_S_ADD_CO_U32      25, 19, 25                 ; s25 = clr_slot_bytes + own_off

%if LAMP_INTER_FP8
    ; Slot twin (s40): full BF16 half-slot (2x B128_SYS)
    R4_S_MUL_I32         24, 40, 50
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 16, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 9, 16, 48, 4096

    ; Slots p1, p2, p3 (s41..s43): compressed FP8 half-slot (1x B128_SYS payload + lane-0 B32_SYS scale)
    %assign _s 41
    %rep 3
    R4_S_MUL_I32         24, _s, 50
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 16, 48, 0
    %assign _s _s + 1
    %endrep

    R4_S_ADD_CO_U32      26, 25, 70                 ; s26 = clr_slot_bytes + own_off + b * 16384
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13               ; lane 0 clears wave scale dwords at +4096 + wave_id*4
    R4_S_AND_SAVEEXEC_B32 27, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_clr_sc
    %assign _s 41
    %rep 3
    R4_S_MUL_I32         24, _s, 50
    R4_S_ADD_CO_U32      24, 26, 24
    R4_V_ADD_NC_U32_E32  9,  24, 12
    G1250_GLOBAL_STORE_B32_SYS 9, 16, 48, 4096
    %assign _s _s + 1
    %endrep
.skip_clr_sc:
    R4_S_MOV_B32         S_EXEC_LO, 27
%else
    %assign _s 40
    %rep 4
    R4_S_MUL_I32         24, _s, 50
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 16, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 9, 16, 48, 4096
    %assign _s _s + 1
    %endrep
%endif

    R4_S_AND_B32         25, 40, R_IMM(1)           ; s25 = twin & 1 = (my_rank ^ 1) & 1
    R4_S_LSHL_B32        25, 25, R_IMM(13)          ; s25 = non_off (8192 or 0)
    R4_S_ADD_CO_U32      25, 19, 25                 ; s25 = clr_slot_bytes + non_off
    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 25, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 16, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 9, 16, 48, 4096

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
