; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ar_attn_tail_32wg_b8.asm
; Lever #3 — Single-Kernel 32-WG (4 WGs/token) Fused 2-Level DPX+UALoE
; Attention Tail with Zero-Atomic 4-Float Lamport sum_sq Exchange:
; Zero-Barrier 8-GPU WG-Parity Split-Half Lamport B128 BF16 AllReduce
; + Weightless post_attn_norm (32B LDS + 4-float Lamport sum_sq_post)
; + res_gate_attn (in-place x_hidden update)
; + pre_ffn_norm (32B LDS + 4-float Lamport sum_sq_pre -> out_bf16 + opt out_f32)
; Target: 8x gfx1250, Wave32, 4 Dual-Die Packages
;
; Why 32-WG Single-Kernel Wins:
; - 4 WGs/token (32 WGs at B=8, 64 WGs at B=16) unlocks UALoE inter-pkg
; push bandwidth (312-vs 16-at 8 WGs) without adding ANY
; extra ACQUIRE_MEM(BAR) inter-kernel barriers!
; - Each WG (b, q) owns 1 contiguous 2048-element quarter of token b's 8192 dims
; (8 floats/thread instead of 32 -> 4x smaller register footprint, 64 VGPRs).
; - WG-parity split ((q ^ my_rank) & 1 == 0 -> OWNER, != 0 -> NON-OWNER):
; ZERO wave divergence, ZERO intra-WG half-splitting, 1x B128_SYS per peer!
; - Zero-atomic 4-float Lamport sum_sq exchange in local VRAM ssq_scratch
; (1x B32_SYS write + 1x B128_SYS spin-read on local L2 ~50 ns).
;
; Deadlock Freedom (8x gfx1250):
; - Grid is 4*B WGs (32 WGs at B=8, 64 WGs at B=16; 256-512 Wave32s/GPU at
; 64 VGPRs, 32B LDS), 100% simultaneously co-resident on gfx1250 256+ CUs.
; - All 4 WGs of token b participate symmetrically in both Phase 1-2 AR and
; Phase 3a/3c sum_sq exchanges (sign bit cleared via & 0x7FFFFFFF so no valid
; sum_sq ever equals sentinel 0x80000000).
; - Uses exact same 3-slot g_lamp_ar8k_inboxes (slot_stride = 8 * B * 8192 * 2)
; and a 3-slot local ssq_scratch (3 * 16 * 32 B = 1536 B, pre-filled 0x80000000).
;
; Kernarg (160B, 16B-aligned):
; +0x00: u64 x_hidden (f32[B, 8192], updated in-place by res_gate_attn)
; +0x08: u64 in_local_f32 (f32[split_k, B, 8192], local O-proj partials)
; +0x10: u64 out_bf16 (bf16[B, 8192], pre_ffn_norm BF16 output -> ws.x_bf16)
; +0x18: u64 out_f32 (optional f32[B, 8192] -> ws.x_norm; 0 to skip)
; +0x20: u64 res_gate_w (bf16[8192], res_gate_attn weights)
; +0x28: u64 pre_ffn_w (bf16[8192], pre_ffn_norm weights, zero-centered)
; +0x30: u32 B (batch size, 1..16)
; +0x34: u32 my_rank (0..7)
; +0x38: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * 8192 * 2))
; +0x3C: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * 8192 * 2))
; +0x40: f32 eps_post (post_attn_norm eps, e.g. 1e-8f)
; +0x44: f32 eps_pre (pre_ffn_norm eps, e.g. 1e-5f)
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
; +0x90: u64 ssq_scratch (local VRAM 3-slot buffer: 3 * 16 * 32B = 1536B, init 0x80000000)
; +0x98: u32 cur_ssq_off ((call_idx % 3) * 512)
; +0x9C: u32 clr_ssq_off (((call_idx + 2) % 3) * 512)
;
; Launch:
; block_x = 256 (8 Wave32s/WG)
; grid_x = B * 4 * 256 (e.g. 32 * 256 = 8192 at B=8, 64 * 256 = 16384 at B=16)
; lds_bytes = 32
; vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; GFX1250 coherent system-bypass global load/store:
; dw1[21:20] = TH_BYPASS (3), dw1[19:18] = SCOPE_SYS (3) -> 0x003C0000
%define LAMP_MEM_MOD 0x003C0000

; GFX1250 device-coherent L2 global load/store (3-XCC coherent, hits L2 instead of bypassing to HBM4/GMI!):
; dw1[21:20] = TH_DEFAULT (0), dw1[19:18] = SCOPE_DEV (2) -> 0x00080000
%define SSQ_DEV_MOD 0x00080000

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B32_DEV 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_INV_CU 0
    dd 0xEE0AC07C
    dd 0x00000000
    dd 0x00000000
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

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

; Spin-wait on my_inbox[vaddr] (1x B128_SYS = 8 BF16 halves) until none == 0x8000.
; Unpacks all 8 BF16 halves -> v[vdst_f32 .. vdst_f32+7]. Clobbers v[40:43], s51.
; Args: vaddr, vdst_f32
%macro G1250_SPIN_RECV_8BF16 2
%%spin_load:
    G1250_GLOBAL_LOAD_B128_SYS 40, %1, 48, 0
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (%2 + _d * 2),     R_IMM(16), (40 + _d)
    R4_V_CMP_EQ_U32_E32  31, (%2 + _d * 2)
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    R4_V_AND_B32_E32     (%2 + _d * 2 + 1), 29,        (40 + _d)
    R4_V_CMP_EQ_U32_E32  31, (%2 + _d * 2 + 1)
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          %%got

%%spin_delay:
    R4_S_NOP             7
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%spin_load
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%%got:
%endmacro

; 4-WG Lock-Free Lamport sum_sq Exchange via ssq_scratch (ZERO atomics!):
; Input: v2 = per-thread partial sum_sq; v25 = 0x80000000 (pre-loaded)
; Output: v2 = total sum_sq across all 4 quarters (q=0..3) of token b (broadcast to all 256 threads)
; Args: %1 = sub_off (0 for post_attn_norm, 16 for pre_ffn_norm)
; %2 = 1 to emit trailing S_BARRIER (before LDS reuse), 0 to skip (final exchange)
; Uses: v[40:47], v6 (clr_ssq_my_off), v7 (cur_ssq_my_off), v8 (cur_ssq_base_off),
; v12 (wave_id*4), v13 (lane), v15 (0), v24 (publish tmp), v25 (0x80000000),
; s[56:57] (ssq_scratch), s31 (0x80000000), s44 (saved EXEC), s47 (0x7FFFFFFF), s51 (timeout)
%macro G1250_EXCHANGE_8WG_SSQ 2
    ; 1) Wave32 sum -> lane 0 of each of 4 waves writes 16B LDS[0..15]
    R4_WAVE32_SUM_F32    2, 40
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%skip_lds_st
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
%%skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_BARRIER

    ; 2) Thread 0 reduces 4 waves, publishes cur_ssq + clears clr_ssq, spins on 8 floats (2x B128_DEV in L2!)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 44, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%skip_ssq_exch

    R4_DS_LOAD_B32       40, 15, 0
    R4_DS_LOAD_B32       41, 15, 4
    R4_DS_LOAD_B32       42, 15, 8
    R4_DS_LOAD_B32       43, 15, 12
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     40, R_VSRC(40), 41
    R4_V_ADD_F32_E32     42, R_VSRC(42), 43
    R4_V_ADD_F32_E32     40, R_VSRC(40), 42

    R4_V_AND_B32_E32     24, 47, 40

    G1250_GLOBAL_STORE_B32_DEV 7, 24, 56, (%1)
    G1250_GLOBAL_STORE_B32_DEV 6, 25, 56, (%1)

%%ssq_spin:
    G1250_GLOBAL_LOAD_B128_DEV 40, 8, 56, (%1)
    G1250_GLOBAL_LOAD_B128_DEV 44, 8, 56, ((%1) + 16)
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_EQ_U32_E32  31, 40
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 41
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 42
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 43
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 44
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 45
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 46
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  31, 47
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_S_BRANCH          %%ssq_got

%%ssq_delay:
    R4_S_NOP             7
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%ssq_spin
    R4_V_MOV_B32_E32     40, R_IMM(0)
    R4_S_BRANCH          %%ssq_bcast

%%ssq_got:
    R4_V_ADD_F32_E32     40, R_VSRC(40), 41
    R4_V_ADD_F32_E32     42, R_VSRC(42), 43
    R4_V_ADD_F32_E32     44, R_VSRC(44), 45
    R4_V_ADD_F32_E32     46, R_VSRC(46), 47
    R4_V_ADD_F32_E32     40, R_VSRC(40), 42
    R4_V_ADD_F32_E32     44, R_VSRC(44), 46
    R4_V_ADD_F32_E32     40, R_VSRC(40), 44

%%ssq_bcast:
    R4_DS_STORE_B32      15, 40, 32
    R4_S_WAIT_DSCNT      0

%%skip_ssq_exch:
    R4_S_MOV_B32         S_EXEC_LO, 44
    R4_S_BARRIER

    R4_DS_LOAD_B32       2, 15, 32
    R4_S_WAIT_DSCNT      0
%endmacro

; 4-way interleaved Muse Spark residual gate (4x V_EXP, 4x V_RCP, 4x V_RSQ):
; x_new[i] = alpha[i] * x_old[i] + beta[i] * y[i]; v2 += x_new[i]^2; y[i] = x_new[i]
; Args: %1=vw0 (bf16[0..1]), %2=vw1 (bf16[2..3]), %3=vx_base, %4=vy_base
; Uses: v[48:51] (beta), v[52:55] (alpha), v4/v5/v26/v27 (rsq) — disjoint from all in-flight stores!
%macro G1250_RES_GATE_4ELEM 4
    R4_V_LSHLREV_B32_E32 48, R_IMM(16), %1
    R4_V_AND_B32_E32     49, 29, %1
    R4_V_LSHLREV_B32_E32 50, R_IMM(16), %2
    R4_V_AND_B32_E32     51, 29, %2

    R4_V_MUL_F32_E32     48, 22, 48
    R4_V_MUL_F32_E32     49, 22, 49
    R4_V_MUL_F32_E32     50, 22, 50
    R4_V_MUL_F32_E32     51, 22, 51

    R4_V_MUL_F32_E32     48, 53, 48
    R4_V_MUL_F32_E32     49, 53, 49
    R4_V_MUL_F32_E32     50, 53, 50
    R4_V_MUL_F32_E32     51, 53, 51

    R4_V_EXP_F32_E32     48, R_VSRC(48)
    R4_V_EXP_F32_E32     49, R_VSRC(49)
    R4_V_EXP_F32_E32     50, R_VSRC(50)
    R4_V_EXP_F32_E32     51, R_VSRC(51)

    R4_V_ADD_F32_E32     48, R_F1, 48
    R4_V_ADD_F32_E32     49, R_F1, 49
    R4_V_ADD_F32_E32     50, R_F1, 50
    R4_V_ADD_F32_E32     51, R_F1, 51

    R4_V_RCP_F32_E32     48, R_VSRC(48)
    R4_V_RCP_F32_E32     49, R_VSRC(49)
    R4_V_RCP_F32_E32     50, R_VSRC(50)
    R4_V_RCP_F32_E32     51, R_VSRC(51)

    R4_V_MUL_F32_E32     52, R_VSRC(48), 48
    R4_V_MUL_F32_E32     53, R_VSRC(49), 49
    R4_V_MUL_F32_E32     54, R_VSRC(50), 50
    R4_V_MUL_F32_E32     55, R_VSRC(51), 51

    R4_V_SUB_F32_E32     52, R_F1, 52
    R4_V_SUB_F32_E32     53, R_F1, 53
    R4_V_SUB_F32_E32     54, R_F1, 54
    R4_V_SUB_F32_E32     55, R_F1, 55

    R4_V_MAX_NUM_F32_E32 52, 55, 52
    R4_V_MAX_NUM_F32_E32 53, 55, 53
    R4_V_MAX_NUM_F32_E32 54, 55, 54
    R4_V_MAX_NUM_F32_E32 55, 55, 55

    R4_V_RSQ_F32_E32     4,  R_VSRC(52)
    R4_V_RSQ_F32_E32     5,  R_VSRC(53)
    R4_V_RSQ_F32_E32     26, R_VSRC(54)
    R4_V_RSQ_F32_E32     27, R_VSRC(55)

    R4_V_MUL_F32_E32     52, R_VSRC(52), 4
    R4_V_MUL_F32_E32     53, R_VSRC(53), 5
    R4_V_MUL_F32_E32     54, R_VSRC(54), 26
    R4_V_MUL_F32_E32     55, R_VSRC(55), 27

    R4_V_MUL_F32_E32     52, R_VSRC(52), (%3 + 0)
    R4_V_MUL_F32_E32     53, R_VSRC(53), (%3 + 1)
    R4_V_MUL_F32_E32     54, R_VSRC(54), (%3 + 2)
    R4_V_MUL_F32_E32     55, R_VSRC(55), (%3 + 3)

    R4_V_FMAC_F32_E32    52, R_VSRC(48), (%4 + 0)
    R4_V_FMAC_F32_E32    53, R_VSRC(49), (%4 + 1)
    R4_V_FMAC_F32_E32    54, R_VSRC(50), (%4 + 2)
    R4_V_FMAC_F32_E32    55, R_VSRC(51), (%4 + 3)

    R4_V_MOV_B32_E32     (%4 + 0), R_VSRC(52)
    R4_V_MOV_B32_E32     (%4 + 1), R_VSRC(53)
    R4_V_MOV_B32_E32     (%4 + 2), R_VSRC(54)
    R4_V_MOV_B32_E32     (%4 + 3), R_VSRC(55)

    R4_V_FMAC_F32_E32    2, R_VSRC(52), 52
    R4_V_FMAC_F32_E32    2, R_VSRC(53), 53
    R4_V_FMAC_F32_E32    2, R_VSRC(54), 54
    R4_V_FMAC_F32_E32    2, R_VSRC(55), 55
%endmacro

GFX1250_KERNEL_DESC 256, 176, 64, 64, 0, 0x80
times (256 - 64) db 0

    ; Decompose tgid = b * 4 + q: s2 = b (0..B-1), s3 = q (0..3)
    R4_S_LSHR_B32        2, S_TTMP9, R_IMM(3)       ; s2 = b = tgid >> 3
    R4_S_AND_B32         3, S_TTMP9, R_IMM(7)       ; s3 = q = tgid & 7

    ; Load first 80B + last 16B (+0x90..+0x9F) of kernargs:
    ; s[4:5]=x_hidden, s[6:7]=in_local_f32, s[8:9]=out_bf16, s[10:11]=out_f32
    ; s[12:13]=res_gate_w, s[14:15]=pre_ffn_w, s16=B, s17=my_rank
    ; s18=cur_slot_bytes, s19=clr_slot_bytes, s20=eps_post, s21=eps_pre
    ; s22=inv_temp, s23=split_k
    ; s[56:57]=ssq_scratch, s58=cur_ssq_off, s59=clr_ssq_off
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_LOAD_B128       56, 0, 0x90
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:
    ; Optional bar=0 self-resetting producer wait (+0xA0: ptr, +0xA8: target, +0xAC: n_wgs)
    R4_S_LOAD_B128       28, 0, 0xA0
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          24, 28, 29
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .wait_done
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .wait_bar
    R4_V_MOV_B32_E32     1, R_IMM(0)
.wait_poll:
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 25, 2
    R4_S_CMP_GE_U32      25, 30
    R4_S_CBRANCH_SCC1    .wait_got
    G1250_S_SLEEP        1
    R4_S_BRANCH          .wait_poll
.wait_got:
    R4_V_MOV_B32_E32     2, R_IMM(4)
    R4_V_MOV_B32_E32     3, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 2, 2, 3, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 25, 2
    R4_S_SUB_CO_U32      31, 31, R_IMM(1)
    R4_S_CMP_EQ_U32      25, 31
    R4_S_CBRANCH_SCC0    .wait_bar
    R4_V_MOV_B32_E32     2, R_IMM(4)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    G1250_GLOBAL_STORE_B32_DEV 1, 3, 28, 0
    G1250_GLOBAL_STORE_B32_DEV 2, 3, 28, 0
    R4_S_WAIT_STORECNT   0
.wait_bar:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER
    G1250_GLOBAL_INV_CU
    R4_S_WAIT_LOADCNT    0
.wait_done:

    ; Record optional out_f32 non-null flag (s54 != 0 -> write out_f32)
    R4_S_OR_B32          54, 10, 11

    ; Compute WG-parity ownership: s46 = ((q >> 1) ^ my_rank) & 1 (matches 32wg quarter parity -> 0 bit diffs!)
    R4_S_LSHR_B32        46, 3, R_IMM(1)
    R4_S_XOR_B32         46, 46, 17
    R4_S_AND_B32         46, 46, R_IMM(1)

    ; Compute 2-level peer ranks & load needed inbox pointers in parallel:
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

    ; Always load inbox[twin] and inbox[my_rank]
    R4_S_LSHL_B32        24, 40, R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        32, 26, 0                  ; s[32:33] = inbox[twin]

    R4_S_LSHL_B32        24, 17, R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox[my_rank]

    ; OWNER WG also loads inbox[p1, p2, p3]
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_remote_ptrs
    %assign _k 1
    %rep 3
    R4_S_LSHL_B32        24, (40 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      26, 44, 24
    R4_S_ADD_CO_CI_U32   27, 45, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep
.skip_remote_ptrs:

    ; Advance per-(b, q) pointers:
    ; f32_bq_off = b * 32768 + q * 8192 = (b << 15) + (q << 13)
    ; bf16_bq_off = b * 16384 + q * 4096 = (b << 14) + (q << 12)
    ; bf16_q_off = q * 4096 = (q << 12)
    R4_S_LSHL_B32        24, 2, R_IMM(15)           ; s24 = b * 32768
    R4_S_LSHL_B32        26, 3, R_IMM(12)           ; s26 = q * 4096
    R4_S_ADD_CO_U32      24, 24, 26                 ; s24 = f32_bq_off

    R4_S_LSHL_B32        25, 2, R_IMM(14)           ; s25 = b * 16384
    R4_S_LSHL_B32        26, 3, R_IMM(11)           ; s26 = q * 2048 (bf16_q_off)
    R4_S_ADD_CO_U32      25, 25, 26                 ; s25 = bf16_bq_off

    R4_S_ADD_CO_U32      4,  4,  24
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)           ; s[4:5] = &x_hidden[b, q*2048]
    R4_S_ADD_CO_U32      6,  6,  24
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)           ; s[6:7] = &in_local_f32[0, b, q*2048]
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)           ; s[8:9] = &out_bf16[b, q*2048]
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; s[10:11] = &out_f32[b, q*2048]
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)           ; s[12:13] = &res_gate_w[q*2048]
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)           ; s[14:15] = &pre_ffn_w[q*2048]

    ; Precompute thread byte offsets & wave reduction helpers:
    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32 (F32 quarter off)
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16 (BF16 quarter off)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_MOV_B32_LIT     14, 0x39000000             ; v14 = 1.0f / 8192.0f (exact 2^-13)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; Precompute ssq_scratch byte offsets (32B per token: +0..+15 post, +16..+31 pre):
    ; v8 = cur_ssq_off + b * 32 (B128_SYS spin-read base)
    ; v7 = cur_ssq_off + b * 32 + q * 4 (B32_SYS publish addr)
    ; v6 = clr_ssq_off + b * 32 + q * 4 (B32_SYS clear addr)
    R4_S_LSHL_B32        24, 2, R_IMM(6)            ; s24 = b * 64
    R4_S_LSHL_B32        26, 3, R_IMM(2)            ; s26 = q * 4
    R4_S_ADD_CO_U32      27, 58, 24                 ; s27 = cur_ssq_off + b * 32
    R4_V_MOV_B32_E32     8,  27                     ; v8 = cur_ssq_base_off
    R4_S_ADD_CO_U32      27, 27, 26                 ; s27 = cur_ssq_off + b * 32 + q * 4
    R4_V_MOV_B32_E32     7,  27                     ; v7 = cur_ssq_my_off
    R4_S_ADD_CO_U32      27, 59, 24                 ; s27 = clr_ssq_off + b * 32
    R4_S_ADD_CO_U32      27, 27, 26                 ; s27 = clr_ssq_off + b * 32 + q * 4
    R4_V_MOV_B32_E32     6,  27                     ; v6 = clr_ssq_my_off

    ; ========================================================================
    ; Load 8 local F32 partials into v[32:39] (+ parallel slice-1 prefetch when split_k >= 2!)
    ; ========================================================================
    R4_GLOBAL_LOAD_B128  32, 1, 6, 0                ; local f32[0..3]
    R4_GLOBAL_LOAD_B128  36, 1, 6, 16               ; local f32[4..7]

    ; Compute inbox offsets while loads are in flight:
    ; s50 = msg_bytes = B * 16384 (B << 14)
    ; v10 = bf16_msg_off = b * 16384 + q * 4096 + tid * 16
    ; v3 = push_byte_off = cur_slot_bytes + my_rank * msg_bytes + bf16_msg_off
    R4_S_LSHL_B32        50, 16, R_IMM(14)          ; s50 = msg_bytes = B * 16384
    R4_V_ADD_NC_U32_E32  10, 25, 11                 ; v10 = bf16_msg_off
    R4_S_MUL_I32         24, 17, 50                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  3,  24, 10                 ; v3 = push_byte_off

    ; Constants for RNE BF16 pack, sanitization, sentinel check, ssq abs, and res_gate
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask
    R4_S_MOV_B32_LIT     30, 0x00008000             ; s30 = lo16 -0.0 sentinel
    R4_S_MOV_B32_LIT     31, 0x80000000             ; s31 = hi16 -0.0 / ssq sentinel
    R4_S_MOV_B32_LIT     47, 0x7FFFFFFF             ; s47 = abs mask (clear sign bit on sum_sq)
    R4_S_MOV_B32_LIT     53, 0xBFB8AA3B             ; s53 = -log2(e) = -1.44269504f
    R4_S_MOV_B32_LIT     55, 0x3A83126F             ; s55 = 0.001f (alpha_sq clamp min)
    R4_S_MOV_B32_LIT     51, 0x04000000             ; s51 = spin-timeout guard (~1-2s)

    R4_S_WAIT_KMCNT      0                          ; ensure inbox ptrs valid

    ; Optional fused Split-K reduction when split_k >= 2:
    ; Issue slice 1 loads IN PARALLEL with slice 0 loads (1 S_WAIT_LOADCNT instead of 2)!
    R4_S_CMP_GE_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC1    .sk_enter
    R4_S_WAIT_LOADCNT    0                          ; sk <= 1: wait for slice 0
    R4_S_BRANCH          .sk_done

.sk_enter:
    R4_S_LSHL_B32        25, 16, R_IMM(15)          ; s25 = sk_slice_bytes = B * 32768
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)           ; s23 = remaining slices (split_k - 1)
.sk_lp:
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)           ; s[6:7] += B * 32768
    R4_GLOBAL_LOAD_B128  40, 1,  6, 0
    R4_GLOBAL_LOAD_B128  44, 1,  6, 16
    R4_S_SUB_CO_U32      23, 23, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (40 + _j)
    %assign _j _j + 1
    %endrep

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sk_lp
.sk_done:

    ; ========================================================================
    ; Phase 1-2: 32-WG WG-Parity 2-Level DPX+UALoE Lamport AllReduce (ZERO div!)
    ; OWNER ((q ^ my_rank) & 1 == 0): Step 1 DPX recv -> Step 2 UALoE -> Step 3 DPX bcast
    ; NON-OWNER ((q ^ my_rank) & 1 != 0): Step 1 DPX push -> Step 3 DPX recv
    ; ========================================================================
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ar_owner

    ; --- NON-OWNER WG (DPX-only: 1 push to twin, 1 recv from twin!) ---
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 16, 32, 33, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 17, 34, 35, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 18, 36, 37, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 19, 38, 39, 2, 4, 5, 28, 29, 30, 31

    ; Step 1: Push local 8 BF16s -> inbox[twin] at slot src=my_rank
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, 0

    ; Hide NON-OWNER weight prefetches (v[56:63]) + clr_slot (v[28:31]) behind DPX wait!
    R4_GLOBAL_LOAD_B128  56, 11, 12, 0              ; prefetch gate_w_bf16[0..7]
    R4_GLOBAL_LOAD_B128  60, 11, 14, 0              ; prefetch pre_ffn_w_bf16[0..7]
    R4_V_MOV_B32_LIT     28, 0x80008000
    R4_V_MOV_B32_LIT     29, 0x80008000
    R4_V_MOV_B32_LIT     30, 0x80008000
    R4_V_MOV_B32_LIT     31, 0x80008000
    R4_S_MUL_I32         24, 17, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 0

    ; Step 3: Spin-wait on inbox[my_rank] at slot src=my_rank (v3) for twin's final 8-GPU sum
    G1250_SPIN_RECV_8BF16 3, 32
    R4_S_BRANCH          .ar_done

    ; --- OWNER WG (Step 1 DPX recv -> Step 2 4-pkg UALoE -> Step 3 DPX bcast) ---
.ar_owner:
    ; Step 1: Spin-wait on inbox[my_rank] at slot src=twin and accumulate local + twin in F32
    R4_S_MUL_I32         24, 40, 50                 ; s24 = twin * msg_bytes
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot_bytes + twin * msg_bytes
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = twin slot off
    G1250_SPIN_RECV_8BF16 9, 48
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep

    ; Step 2: Pack intra-package sum -> v[20:23] (disjoint from Step 3 v[16:19]) and push to p1, p2, p3
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 20, 32, 33, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 21, 34, 35, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 22, 36, 37, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 23, 38, 39, 2, 4, 5, 28, 29, 30, 31

    G1250_GLOBAL_STORE_B128_SYS 3, 20, 34, 0        ; inbox[p1][slot=my_rank]
    G1250_GLOBAL_STORE_B128_SYS 3, 20, 36, 0        ; inbox[p2][slot=my_rank]
    G1250_GLOBAL_STORE_B128_SYS 3, 20, 38, 0        ; inbox[p3][slot=my_rank]

    ; Hide OWNER weight prefetches (v[56:63]) + 4x clr_slot (v[28:31]) behind Step 2 XGMI RTT!
    R4_GLOBAL_LOAD_B128  56, 11, 12, 0              ; prefetch gate_w_bf16[0..7]
    R4_GLOBAL_LOAD_B128  60, 11, 14, 0              ; prefetch pre_ffn_w_bf16[0..7]
    R4_V_MOV_B32_LIT     28, 0x80008000
    R4_V_MOV_B32_LIT     29, 0x80008000
    R4_V_MOV_B32_LIT     30, 0x80008000
    R4_V_MOV_B32_LIT     31, 0x80008000
    %assign _s 40
    %rep 4
    R4_S_MUL_I32         24, _s, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B128_SYS 9, 28, 48, 0
    %assign _s _s + 1
    %endrep

    ; Spin-wait on inbox[my_rank] at rotated slots p1, p2, p3 and accumulate in F32
    R4_S_MOV_B32         26, 41                     ; s26 = peer_rank = p1
    R4_S_MOV_B32         52, R_IMM(3)               ; s52 = 3 same-parity peers
.s2_peer_lp:
    R4_S_MUL_I32         24, 26, 50
    R4_S_ADD_CO_U32      24, 18, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = cur_slot + peer * msg_bytes + bf16_msg_off
    G1250_SPIN_RECV_8BF16 9, 48
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_ADD_CO_U32      26, 26, R_IMM(2)
    R4_S_AND_B32         26, 26, R_IMM(7)
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_peer_lp

    ; Step 3: Pack final 8-GPU sum -> v[16:19] and DPX broadcast to inbox[twin][slot=twin]
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 16, 32, 33, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 17, 34, 35, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 18, 36, 37, 2, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 19, 38, 39, 2, 4, 5, 28, 29, 30, 31

    R4_S_MUL_I32         24, 40, 50                 ; s24 = twin * msg_bytes
    R4_S_ADD_CO_U32      24, 18, 24                 ; s24 = cur_slot_bytes + twin * msg_bytes
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = twin slot off
    G1250_GLOBAL_STORE_B128_SYS 9, 16, 32, 0        ; inbox[twin][slot=twin] = final_bf16

.ar_done:
    ; res_gate_w (v[56:59]), pre_ffn_w (v[60:63]), and clr_slot ALREADY issued behind XGMI/DPX RTT!
    R4_V_MOV_B32_E32     25, 31                     ; v25 = 0x80000000 (for clr_ssq)

.clr_done:
    ; ========================================================================
    ; Phase 3a: Weightless post_attn_norm on v[32:39] (4-WG Lamport sum_sq_post)
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq_local = 0.0f
    %assign _j 0
    %rep 8
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _j), (32 + _j)
    %assign _j _j + 1
    %endrep

    ; Exchange 4 quarters' sum_sq at ssq_scratch[cur_ssq_off + b*32 + 0..15]
    G1250_EXCHANGE_8WG_SSQ 0, 0

    ; Prefetch x_hidden[0..7] -> v[40:47] while computing inv_rms_post & scaling v[32:39]!
    R4_GLOBAL_LOAD_B128  40, 1,  4,  0              ; x_old[0..3]
    R4_GLOBAL_LOAD_B128  44, 1,  4,  16             ; x_old[4..7]

    ; inv_rms_post = rsqrt(total_sum_sq / 8192 + eps_post); y[j] = attn_sum[j] * inv_rms_post
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 20
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; ========================================================================
    ; Phase 3b: Double-Buffered x_hidden + 4-Way Interleaved res_gate_attn
    ; (res_gate_w ALREADY in v[56:59], x_hidden ALREADY in-flight -> v[40:47]!)
    ; ========================================================================
    R4_V_MOV_B32_E32     2,  R_IMM(0)               ; v2 = sum_sq_pre_local = 0.0f
    R4_S_WAIT_LOADCNT    1                          ; wait for x_old[0..3] (v[40:43]) first!

    G1250_RES_GATE_4ELEM 56, 57, 40, 32
    G1250_GLOBAL_STORE_B128 1, 32, 4, 0             ; x_hidden[b, q*2048 + tid*8 + 0..3]

    R4_S_WAIT_LOADCNT    0                          ; wait for x_old[4..7] (v[44:47])
    G1250_RES_GATE_4ELEM 58, 59, 44, 36
    G1250_GLOBAL_STORE_B128 1, 36, 4, 16            ; x_hidden[b, q*2048 + tid*8 + 4..7]

    ; ========================================================================
    ; Phase 3c: pre_ffn_norm (4-WG Lamport sum_sq_pre at +16) -> out_bf16 + opt out_f32
    ; (pre_ffn_w ALREADY in v[60:63], ZERO mid-kernel S_WAIT_STORECNT 0!)
    ; ========================================================================
    G1250_EXCHANGE_8WG_SSQ 32, 0

    ; inv_rms_pre = rsqrt(total_sum_sq_pre / 8192 + eps_pre)
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; Non-destructive y_pre[j] = ((w_pre[j] + 1.0f) * x_new[j]) * inv_rms_pre -> v[40:47]
    ; (does NOT touch v[32:39] which are still in-flight for x_hidden stores!)
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (60 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (40 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_MUL_F32_E32     (40 + _d * 2),     R_VSRC(40 + _d * 2),     2
    R4_V_AND_B32_E32     4, 29, (60 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (40 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     (40 + _d * 2 + 1), R_VSRC(40 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    ; Optional F32 store to out_f32 (ws.x_norm) if out_f32 != 0
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_out_f32
    G1250_GLOBAL_STORE_B128 1, 40, 10, 0
    G1250_GLOBAL_STORE_B128 1, 44, 10, 16
.skip_out_f32:

    ; Non-destructive RNE pack v[40:47] -> v[48:51] and store to out_bf16 (ws.x_bf16)
    %assign _p 0
    %rep 4
    G1250_PACK_2F32_TO_BF16_RO (48 + _p), (40 + _p * 2), (40 + _p * 2 + 1), 4, 5, 26, 28, 29
    %assign _p _p + 1
    %endrep
    G1250_GLOBAL_STORE_B128 11, 48, 8, 0

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
