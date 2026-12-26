; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ag_postffn_tail_b8.asm
; Stage-8 5-in-1 Super-Fused Post-Expert Tail:
; Split-K Reduction (sk=8, post_expert_proj)
; + Zero-Barrier 8-GPU Lamport B128 BF16 AllGather (slice_dim=1024 -> 8192)
; + Input-Scaled Zero-Centered post_ffn_norm (32B LDS 8-wave sum_sq)
; + res_gate_ffn (in-place x_hidden update)
; + Optional Next-Layer input_layernorm (zero-centered -> out_bf16)
; Target: gfx1250, Wave32
;
; Eliminates 4 inter-kernel barriers + 4 HBM4 round-trips on all 62 layers:
; k_reduce_splitk(sk=8) -> k_lamport_ag_8gpu_b128 ->
; k_rmsnorm_muse (post_ffn_norm, flags=5) -> k_res_gate_b8 (res_gate_ffn) ->
; k_rmsnorm_bf16_fused (next layer input_layernorm)
;
; Algorithm (slice_dim = 1024, full dim = 8192, 1 WG of 256 threads per token):
; Phase 1 (Split-K Reduce + 2-Level Lamport B128 Push — Waves 0..3 / tid < 128 only):
; 128 threads x 8 floats = 1024 = slice_dim (wave-uniform, zero divergence!).
; Each thread tid = 0..127 reduces split_k (e.g. 8) slices of 8 F32s from
; sk_partials[k, b, tid*8 .. +7] (2x-unrolled, 4 B128 loads in flight),
; RNE-packs to 4 sanitized BF16 dwords (v[16:19], -0.0 -> +0.0), and pushes
; 16B to ONLY the 3 same-parity remote-package peers ((my_rank+2,+4,+6)&7)
; + self (inbox[my_rank]) via G1250_GLOBAL_STORE_B128_SYS .
; Phase 2 (Spin-Wait + Intra-Package DPX Forward + AllGather — ALL 256 threads):
; Each thread tid = 0..255 owns 4 contiguous 8-float chunks of dim=8192:
; - Chunk c (c = 0..3): elements [c*2048 + tid*8 .. +7]
; - Comes from inbox rank r = 2*c + (tid >> 7), local off (tid & 127)*16!
; (Proof: for tid<128, r=2c -> elem = 2c*1024 + tid*8 = c*2048 + tid*8;
; for tid>=128, r=2c+1 -> elem = (2c+1)*1024 + (tid-128)*8 = c*2048 + tid*8!)
; Spins on my_inbox for its 4 ranks with 4x R4_S_NOP 15 backoff + 0x04000000
; timeout guard, unpacking directly into v[32:63].
; Same-parity waves ((my_rank ^ wave_half) & 1 == 0) immediately forward each
; arrived 16B chunk (disjoint v[64:79] & v[24:27]) to inbox[my_rank ^ 1] over
; the link, draining storecnt before Phase 3a.
; Phase 3 (post_ffn_norm -> res_gate_ffn -> opt next_inorm -> Clear Slot):
; 3a) Input-scaled zero-centered post_ffn_norm (eps_post = 1e-8):
; z[j] = (w_post[j] + 1.0f) * x[j]; sum_sq = sum(z^2); y = z * inv_rms.
; 3b) res_gate_ffn: beta = sigmoid(bf16(res_gate_w) * inv_temp),
; alpha = sqrt(max(1 - beta^2, 1e-3)), x_new = alpha * x + beta * y;
; writes x_new to x_hidden[b, :] in-place and accumulates sum_sq_next.
; 3c) If next_inorm_w != 0: zero-centered input_layernorm (eps_next = 1e-5)
; on x_new -> RNE-packed BF16 stored to out_bf16[b, :].
; 3d) Resets own inbox's clr_slot ((c + 2) % 3) for this thread's 4 ranks
; (together all 256 threads cover all 8 ranks x 2048B of token b) back
; to {0x80008000 x 4}, waits storecnt 0, exits.
;
; Kernarg (144B, 16B-aligned):
; +0x00: u64 x_hidden (f32[B, 8192], updated in-place by res_gate_ffn)
; +0x08: u64 sk_partials (f32[split_k, B, 1024], post_expert_proj partials)
; +0x10: u64 out_bf16 (optional bf16[B, 8192] -> ws.x_bf16; ignored if next_inorm_w == 0)
; +0x18: u64 post_ffn_w (bf16[8192], post_ffn_norm weights, ZC + input-scaled)
; +0x20: u64 res_gate_w (bf16[8192], res_gate_ffn weights)
; +0x28: u64 next_inorm_w (optional bf16[8192], next-layer input_layernorm; 0 to skip)
; +0x30: u32 B (batch size, e.g. 8)
; +0x34: u32 split_k (>= 1, e.g. 8)
; +0x38: u32 my_rank (0..7)
; +0x3C: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * 1024 * 2))
; +0x40: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * 1024 * 2))
; +0x44: f32 eps_post (post_ffn_norm eps, 1e-8f = 0x322BCC77)
; +0x48: f32 eps_next (next input_layernorm eps, 1e-5f = 0x3727C5AC)
; +0x4C: f32 inv_temp (1.0 / 0.3 = 3.3333333f = 0x40555555)
; +0x50: u64 inbox_p0 (GPU 0 3-slot Lamport inbox base, g_lamp_ag1024_inboxes[0])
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

; Non-destructive F32 * s72(inv_S) -> sanitized OCP E4M3FN byte in %1 (0x80 -> 0x00).
; Expects SGPRs: s59=0x7FFFFFFF, s60=448.0f, s61=512.0f, s62=0xC407FFFF,
; s63=0x3C800000, s64=0x00000080, s72=inv_S
%macro G1250_F32_TO_FP8_SANITIZED_RO 5  ; v_out, v_src, v_t0, v_t1, v_t2
    R4_V_MUL_F32_E32     %1, 72, %2
    R4_V_LSHRREV_B32_E32 %3, R_IMM(24), %1
    R4_V_AND_B32_E32     %3, 64, %3
    R4_V_AND_B32_E32     %4, 59, %1
    R4_V_MIN_NUM_F32_E32 %4, 60, %4

    R4_V_MUL_F32_E32     %5, 61, %4
    R4_V_RNDNE_F32_E32   %5, R_VSRC(%5)
    R4_V_CVT_I32_F32_E32 %5, R_VSRC(%5)

    R4_V_LSHRREV_B32_E32 %1, R_IMM(20), %4
    R4_V_AND_B32_E32     %1, R_IMM(1), %1
    R4_V_ADD_NC_U32_E32  %1, R_VSRC(%1), %4
    R4_V_ADD_NC_U32_E32  %1, 62, %1
    R4_V_LSHRREV_B32_E32 %1, R_IMM(20), %1

    R4_V_CMP_LE_U32_E32  63, %4
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%5), %1
    R4_V_OR_B32_E32      %1, R_VSRC(%3), %1

    ; Sanitize -0.0 (0x80 -> 0x00) so NO valid FP8 byte ever equals 0x80
    R4_V_CMP_NE_U32_E32  64, %1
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

; Unpack 1 OCP E4M3FN byte (byte_idx 0..3 of v_dw) -> F32 in v_dst, multiplied by s71 (scale_f32).
; Clobbers v2, v4, v5, v6.
; Expects SGPRs: s31=0x80000000, s65=0x000003C0, s66=0x3B000000, s67=0x0000007F, s71=scale_f32
%macro G1250_UNPACK_FP8_BYTE_STORE 3    ; v_dst, v_dw, byte_idx (0..3)
%if %3 == 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(24), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_AND_B32_E32     4, 67, %2
%elif %3 == 1
    R4_V_LSHLREV_B32_E32 2, R_IMM(16), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(8), %2
    R4_V_AND_B32_E32     4, 67, 4
%elif %3 == 2
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), %2
    R4_V_AND_B32_E32     2, 31, 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), %2
    R4_V_AND_B32_E32     4, 67, 4
%else
    R4_V_AND_B32_E32     2, 31, %2
    R4_V_LSHRREV_B32_E32 4, R_IMM(24), %2
    R4_V_AND_B32_E32     4, 67, 4
%endif
    R4_V_ADD_NC_U32_E32  5, 65, 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(20), 5
    R4_V_CVT_F32_U32_E32 6, R_VSRC(4)
    R4_V_MUL_F32_E32     6, 66, 6
    R4_V_CMP_LT_U32_E32  R_IMM(7), 4
    R4_V_CNDMASK_B32_E32 5, R_VSRC(6), 5
    R4_V_OR_B32_E32      5, R_VSRC(2), 5
    R4_V_MUL_F32_E32     %1, 71, 5
%endmacro

; Spin-wait, unpack 1 FP8 AG chunk (8 FP8 bytes + 4B wave E8M0 scale -> 8 F32s at v[%2..+7]),
; and DPX-forward exact FP8 payload + scale to inbox[twin] (s[46:47]) if same-parity wave (s58 == 0).
; Args: chunk_idx (0..3), vdst_base, vbuf_base (2 regs), vsc_buf (1 reg), vaddr_reg, vsc_addr_reg
%macro G1250_AG_SPIN_CHUNK_FP8 6
.ag_spin_load_%1:
    G1250_GLOBAL_LOAD_B64_SYS %3, %5, 48, 0
    G1250_GLOBAL_LOAD_B32_SYS %4, %6, 48, 1024
    R4_S_WAIT_LOADCNT    0

    ; Check wave scale dword != 0x80008000 and bytes 1 & 3 of both payload dwords != 0x80
    R4_V_CMP_EQ_U32_E32  70, %4
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     2, 68, (%3 + 0)
    R4_V_CMP_EQ_U32_E32  30, 2
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     2, 69, (%3 + 0)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     2, 68, (%3 + 1)
    R4_V_CMP_EQ_U32_E32  30, 2
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     2, 69, (%3 + 1)
    R4_V_CMP_EQ_U32_E32  31, 2
    R4_S_CBRANCH_VCCZ    .ag_got_chunk_%1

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

.ag_got_chunk_%1:
    ; DPX-forward exact FP8 payload + wave scale to inbox[twin] immediately if same-parity
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_skip_fwd_%1
    G1250_GLOBAL_STORE_B64_SYS %5, %3, 46, 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ag_skip_sc_fwd_%1
    G1250_GLOBAL_STORE_B32_SYS %6, %4, 46, 1024
.ag_skip_sc_fwd_%1:
    R4_S_MOV_B32         S_EXEC_LO, 24
.ag_skip_fwd_%1:
    ; Unpack 8 FP8 bytes -> 8 F32s in v[%2..+7] scaled by S = (e8m0 << 23)
    R4_V_READFIRSTLANE_B32 71, %4
    R4_S_LSHL_B32        71, 71, R_IMM(23)
    G1250_UNPACK_FP8_BYTE_STORE (%2 + 0), (%3 + 0), 0
    G1250_UNPACK_FP8_BYTE_STORE (%2 + 1), (%3 + 0), 1
    G1250_UNPACK_FP8_BYTE_STORE (%2 + 2), (%3 + 0), 2
    G1250_UNPACK_FP8_BYTE_STORE (%2 + 3), (%3 + 0), 3
    G1250_UNPACK_FP8_BYTE_STORE (%2 + 4), (%3 + 1), 0
    G1250_UNPACK_FP8_BYTE_STORE (%2 + 5), (%3 + 1), 1
    G1250_UNPACK_FP8_BYTE_STORE (%2 + 6), (%3 + 1), 2
    G1250_UNPACK_FP8_BYTE_STORE (%2 + 7), (%3 + 1), 3
%endmacro
%endif

; Spin-wait, unpack 1 AG chunk (8 BF16s -> 8 F32s at v[vdst_base .. vdst_base+7]),
; and DPX-forward to inbox[twin] (s[46:47]) if same-parity wave (s58 == 0).
; Uses: vaddr_reg (v24..v27), s[48:49] (my_inbox), s[46:47] (twin_inbox),
; vbuf_base (v[64:67]..v[76:79]), s29 (0xFFFF0000), s31 (0x80000000),
; s51 (spin_timeout), s58 (fwd_flag: 0 = forward)
%macro G1250_AG_SPIN_CHUNK 4            ; chunk_idx (0..3), vdst_base, vbuf_base, vaddr_reg
.ag_spin_load_%1:
    G1250_GLOBAL_LOAD_B128_SYS %3, %4, 48, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 (%2 + 0), R_IMM(16), (%3 + 0)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 0)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%2 + 1), 29, (%3 + 0)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 1)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%2 + 2), R_IMM(16), (%3 + 1)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 2)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%2 + 3), 29, (%3 + 1)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 3)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%2 + 4), R_IMM(16), (%3 + 2)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 4)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%2 + 5), 29, (%3 + 2)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 5)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%2 + 6), R_IMM(16), (%3 + 3)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 6)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%2 + 7), 29, (%3 + 3)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 7)
    R4_S_CBRANCH_VCCZ    .ag_got_chunk_%1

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

.ag_got_chunk_%1:
    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_skip_fwd_%1
    G1250_GLOBAL_STORE_B128_SYS %4, %3, 46, 0       ; DPX-forward to inbox[twin] at same slot
.ag_skip_fwd_%1:
%endmacro

; Apply exact Muse Spark residual gate to one element (v_gate_f32 in v76):
; x_new = alpha * x_old + beta * y; v2 += x_new^2; v_y_inout = x_new
; Uses: v76 (gate_f32 -> beta), v77 (alpha -> x_new), v78 (rsqrt tmp),
; s23 (inv_temp), s53 (-log2(e)), s55 (0.001f), v2 (sum_sq_next)
%macro G1250_RES_GATE_ELEM 2            ; v_x_old, v_y_inout
    R4_V_MUL_F32_E32     76, 23, 76                 ; v76 = w = gate_w * inv_temp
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

    ; Load first 80B of kernargs (rotated peer inbox pointers loaded in Phase 1):
    ; s[4:5]=x_hidden, s[6:7]=sk_partials, s[8:9]=out_bf16, s[10:11]=post_ffn_w
    ; s[12:13]=res_gate_w, s[14:15]=next_inorm_w, s16=B, s17=split_k
    ; s18=my_rank, s19=cur_slot_bytes, s20=clr_slot_bytes, s21=eps_post
    ; s22=eps_next, s23=inv_temp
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

    ; Record optional next_inorm_w non-null flag (s54 != 0 -> fuse next-layer input_layernorm)
    R4_S_OR_B32          54, 14, 15

    ; Select own local inbox pointer: s[48:49] = *(u64 *)(kernarg + 0x50 + my_rank * 8)
    ; and intra-package DPX twin inbox: s[46:47] = *(u64 *)(kernarg + 0x50 + (my_rank ^ 1) * 8)
    R4_S_MOV_B32_LIT     25, 0x50
    R4_S_LSHL_B32        24, 18, R_IMM(3)           ; s24 = my_rank * 8
    R4_S_ADD_CO_U32      24, 24, 25                 ; s24 = 0x50 + my_rank * 8
    R4_S_ADD_CO_U32      26, 0, 24                  ; s26 = kernarg_lo + off
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)            ; s27 = kernarg_hi + carry
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox_p[my_rank]

    R4_S_XOR_B32         24, 18, R_IMM(1)           ; s24 = twin = my_rank ^ 1
    R4_S_LSHL_B32        24, 24, R_IMM(3)           ; s24 = twin * 8
    R4_S_ADD_CO_U32      24, 24, 25                 ; s24 = 0x50 + twin * 8
    R4_S_ADD_CO_U32      26, 0, 24
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        46, 26, 0                  ; s[46:47] = inbox_p[twin]

    ; Advance per-token pointers:
    ; x_hidden += b * 32768 (b << 15)
    ; out_bf16 += b * 16384 (b << 14)
    ; sk_partials += b * 4096 (b << 12) (slice_dim = 1024 floats = 4096B)
    R4_S_LSHL_B32        24, 2, R_IMM(15)
    R4_S_LSHL_B32        25, 2, R_IMM(14)
    R4_S_LSHL_B32        26, 2, R_IMM(12)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; s[4:5] = &x_hidden[b, 0]
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9] = &out_bf16[b, 0]
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = &sk_partials[0, b, 0]

    ; Strides & constants:
    ; s50 = msg_bytes = B * 2048 (B << 11)
    ; s56 = 2 * msg_bytes = B * 4096 (B << 12)
    ; s57 = sk_slice_bytes = B * 4096 (B << 12)
    R4_S_LSHL_B32        50, 16, R_IMM(11)          ; s50 = msg_bytes = B * 2048
    R4_S_LSHL_B32        56, 50, R_IMM(1)           ; s56 = 2 * msg_bytes
    R4_S_LSHL_B32        57, 16, R_IMM(12)          ; s57 = sk_slice_bytes = B * 4096
    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask
    R4_S_MOV_B32_LIT     30, 0x00008000             ; s30 = lo16 -0.0 sentinel
    R4_S_MOV_B32_LIT     31, 0x80000000             ; s31 = hi16 -0.0 sentinel
    R4_S_MOV_B32_LIT     53, 0xBFB8AA3B             ; s53 = -log2(e)
    R4_S_MOV_B32_LIT     55, 0x3A83126F             ; s55 = 0.001f
%if LAMP_INTER_FP8
    R4_S_MOV_B32_LIT     59, 0x7FFFFFFF             ; s59 = abs mask
    R4_S_MOV_B32_LIT     60, 0x43E00000             ; s60 = 448.0f max E4M3FN
    R4_S_MOV_B32_LIT     61, 0x44000000             ; s61 = 512.0f subnormal scale
    R4_S_MOV_B32_LIT     62, 0xC407FFFF             ; s62 = E4M3FN RNE + exp bias delta
    R4_S_MOV_B32_LIT     63, 0x3C800000             ; s63 = 2^-6 min normal E4M3FN
    R4_S_MOV_B32_LIT     64, 0x00000080             ; s64 = E4M3FN sign bit / -0.0 sentinel
    R4_S_MOV_B32_LIT     65, 0x000003C0             ; s65 = 120 << 3 (E4M3FN->F32 bias)
    R4_S_MOV_B32_LIT     66, 0x3B000000             ; s66 = 2^-9 (E4M3FN->F32 subnormal scale)
    R4_S_MOV_B32_LIT     67, 0x0000007F             ; s67 = E4M3FN magnitude mask
    R4_S_MOV_B32_LIT     68, 0x0000FF00             ; s68 = byte 1 mask
    R4_S_MOV_B32_LIT     69, 0xFF000000             ; s69 = byte 3 mask
    R4_S_MOV_B32_LIT     70, 0x80008000             ; s70 = full sentinel dword (scale check)
%endif

    ; Precompute thread offsets & wave reduction helpers:
    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32 (F32 chunk off)
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16 (BF16 chunk off)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_MOV_B32_LIT     14, 0x39000000             ; v14 = 1.0f / 8192.0f (exact 2^-13)
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; Determine wave_half: s52 = (tid >= 128) ? 1 : 0 (uniform per Wave32!)
    R4_V_LSHRREV_B32_E32 2, R_IMM(7), 0
    R4_V_READFIRSTLANE_B32 52, 2                    ; s52 = 0 (Waves 0..3) or 1 (Waves 4..7)

    ; ========================================================================
    ; Phase 1: Split-K Reduce (sk) + Lamport B128 AG Push (Waves 0..3 only!)
    ; ========================================================================
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .phase2

    ; Zero 8 F32 accumulators v[32:39]
    %assign _r 32
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32         24, 17                     ; s24 = rem = split_k

    ; 2x-unrolled Split-K reduction (4x GLOBAL_LOAD_B128 in flight per iter)
.sk_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_lp1

    R4_S_ADD_CO_U32      26, 6, 57
    R4_S_ADD_CO_CI_U32   27, 7, R_IMM(0)            ; s[26:27] = p + 1 * sk_slice_bytes

    G1250_GLOBAL_LOAD_B128_DEV 64, 1, 6,  0         ; slice +0 [0..3]
    G1250_GLOBAL_LOAD_B128_DEV 68, 1, 6,  16        ; slice +0 [4..7]
    G1250_GLOBAL_LOAD_B128_DEV 72, 1, 26, 0         ; slice +1 [0..3]
    G1250_GLOBAL_LOAD_B128_DEV 76, 1, 26, 16        ; slice +1 [4..7]

    R4_S_ADD_CO_U32      6, 26, 57
    R4_S_ADD_CO_CI_U32   7, 27, R_IMM(0)            ; p += 2 * sk_slice_bytes
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (64 + _j), R_VSRC(64 + _j), (72 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (64 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp2

.sk_lp1:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    G1250_GLOBAL_LOAD_B128_DEV 64, 1, 6, 0
    G1250_GLOBAL_LOAD_B128_DEV 68, 1, 6, 16
    R4_S_ADD_CO_U32      6, 6, 57
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (64 + _j)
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
    ; 1) Local max_abs across 8 reduced F32s v[32:39] -> v2, then 5-step Wave32 ds_bpermute max
    R4_V_AND_B32_E32     2, 59, 32
    %assign _j 1
    %rep 7
    R4_V_AND_B32_E32     4, 59, (32 + _j)
    R4_V_MAX_NUM_F32_E32 2, R_VSRC(2), 4
    %assign _j _j + 1
    %endrep
    G1250_WAVE32_MAX_F32 2, 13, 4, 5

    ; 2) Scalar E8M0 power-of-2 scale: e8m0 = clamp((exp(wave_max) - 7), 1, 248)
    R4_V_READFIRSTLANE_B32 71, 2
    R4_S_LSHR_B32        71, 71, R_IMM(23)
    R4_S_CMP_LT_U32      71, R_IMM(8)
    R4_S_CBRANCH_SCC0    .p1_exp_ok
    R4_S_MOV_B32         71, R_IMM(8)
.p1_exp_ok:
    R4_S_SUB_CO_U32      71, 71, R_IMM(7)           ; s71 = e8m0 (1..248, never 0x80008000!)
    R4_S_MOV_B32_LIT     72, 254
    R4_S_SUB_CO_U32      72, 72, 71
    R4_S_LSHL_B32        72, 72, R_IMM(23)          ; s72 = inv_S = 2^(127 - e8m0)

    ; 3) Pack 8 reduced F32s -> 2 sanitized FP8 dwords in v[16:17] (8B = 1x B64_SYS, RESERVED!)
    G1250_PACK_4F32_TO_FP8_RO 16, 32, 33, 34, 35
    G1250_PACK_4F32_TO_FP8_RO 17, 36, 37, 38, 39
    R4_V_MOV_B32_E32     18, 71                     ; v18 = {e8m0, 0, 0, 0} (RESERVED!)

    ; Push offsets: payload at cur_slot + my_rank*msg_bytes + b*2048 + tid*8 (v3 RESERVED!)
    ; scale at cur_slot + my_rank*msg_bytes + b*2048 + 1024 + wave_id*4 (v19 RESERVED!)
    R4_S_MUL_I32         24, 18, 50                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 19, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_S_LSHL_B32        25, 2, R_IMM(11)           ; s25 = b * 2048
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

    ; Lane 0 pushes 4B wave E8M0 scale at +1024 to 3 same-parity peers + self
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_skip_sc_st
    G1250_GLOBAL_STORE_B32_SYS 19, 18, 32, 1024
    G1250_GLOBAL_STORE_B32_SYS 19, 18, 34, 1024
    G1250_GLOBAL_STORE_B32_SYS 19, 18, 36, 1024
    G1250_GLOBAL_STORE_B32_SYS 19, 18, 48, 1024
.p1_skip_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 24
%else
    ; Pack 8 reduced F32s (v[32:39]) -> 4 sanitized BF16 dwords (v[16:19])
    G1250_PACK_2F32_TO_BF16_SANITIZED 16, 32, 33, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 17, 34, 35, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 18, 36, 37, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 19, 38, 39, 2, 4, 28, 29, 30, 31

    ; Push offset: cur_slot_bytes + my_rank * msg_bytes + b * 2048 + tid * 16
    R4_S_MUL_I32         24, 18, 50                 ; s24 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      24, 19, 24                 ; s24 = cur_slot_bytes + my_rank * msg_bytes
    R4_S_LSHL_B32        25, 2, R_IMM(11)           ; s25 = b * 2048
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
    ; Phase 2: Spin-wait on OWN local inbox (s[48:49]) for 4 assigned ranks
    ; + DPX-forward same-parity chunks to inbox[twin] (s[46:47])
    ; -> unpack 32 gathered F32s directly into v[32:63]
    ; ========================================================================
.phase2:
    R4_S_WAIT_KMCNT      0                          ; ensure s[48:49] = my_inbox & s[46:47] = twin_inbox valid

%if LAMP_INTER_FP8
    ; v10 = wave_half * msg_bytes + b * 2048 + (tid & 127) * 8 (FP8 payload base, reused in Phase 3d!)
    ; v28 = wave_half * msg_bytes + b * 2048 + ((tid & 127) >> 5) * 4 (FP8 scale base, reused in Phase 3d!)
    R4_S_MOV_B32_LIT     25, 127
    R4_V_AND_B32_E32     5, 25, 0                   ; v5 = tid & 127
    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 5             ; v6 = w_in_half (0..3)
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6             ; v6 = w_in_half * 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 5             ; v5 = (tid & 127) * 8
    R4_S_LSHL_B32        24, 2, R_IMM(11)           ; s24 = b * 2048
    R4_S_MUL_I32         25, 52, 50                 ; s25 = wave_half * msg_bytes
    R4_S_ADD_CO_U32      24, 24, 25                 ; s24 = wave_half * msg_bytes + b * 2048
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off (FP8 payload)
    R4_V_ADD_NC_U32_E32  28, 24, 6                  ; v28 = base_scale_off (FP8 scale)

    ; Disjoint vaddr regs v[24:27] (payload) & v[76:79] (scale) for async DPX forwards!
    R4_V_ADD_NC_U32_E32  24, 19, 10                 ; v24 = chunk 0 payload off
    R4_V_ADD_NC_U32_E32  25, 56, 24                 ; v25 = chunk 1 payload off (+2 * msg_bytes)
    R4_V_ADD_NC_U32_E32  26, 56, 25                 ; v26 = chunk 2 payload off (+4 * msg_bytes)
    R4_V_ADD_NC_U32_E32  27, 56, 26                 ; v27 = chunk 3 payload off (+6 * msg_bytes)

    R4_V_ADD_NC_U32_E32  76, 19, 28                 ; v76 = chunk 0 scale off
    R4_V_ADD_NC_U32_E32  77, 56, 76                 ; v77 = chunk 1 scale off
    R4_V_ADD_NC_U32_E32  78, 56, 77                 ; v78 = chunk 2 scale off
    R4_V_ADD_NC_U32_E32  79, 56, 78                 ; v79 = chunk 3 scale off

    ; Uniform wave check: s58 == 0 iff (my_rank & 1) == wave_half (same-parity -> DPX forward!)
    R4_S_XOR_B32         58, 18, 52
    R4_S_AND_B32         58, 58, R_IMM(1)
    R4_S_MOV_B32_LIT     51, 0x04000000             ; s51 = spin-timeout guard (~1-2s)

    G1250_AG_SPIN_CHUNK_FP8 0, 32, 64, 72, 24, 76   ; Chunk 0: rank 0/1 -> v[32:39]
    G1250_AG_SPIN_CHUNK_FP8 1, 40, 66, 73, 25, 77   ; Chunk 1: rank 2/3 -> v[40:47]
    G1250_AG_SPIN_CHUNK_FP8 2, 48, 68, 74, 26, 78   ; Chunk 2: rank 4/5 -> v[48:55]
    G1250_AG_SPIN_CHUNK_FP8 3, 56, 70, 75, 27, 79   ; Chunk 3: rank 6/7 -> v[56:63]
%else
    ; v10 = wave_half * msg_bytes + b * 2048 + (tid & 127) * 16
    R4_S_MOV_B32_LIT     25, 127
    R4_V_AND_B32_E32     5, 25, 0                   ; v5 = tid & 127
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5             ; v5 = (tid & 127) * 16
    R4_S_LSHL_B32        24, 2, R_IMM(11)           ; s24 = b * 2048
    R4_S_MUL_I32         25, 52, 50                 ; s25 = wave_half * msg_bytes
    R4_S_ADD_CO_U32      24, 24, 25                 ; s24 = wave_half * msg_bytes + b * 2048
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off (reused in Phase 3d!)

    ; Disjoint vaddr regs v[24:27] & disjoint vdata regs v[64:79] for async DPX forwards!
    R4_V_ADD_NC_U32_E32  24, 19, 10                 ; v24 = chunk 0 off (cur_slot + base_rank_off)
    R4_V_ADD_NC_U32_E32  25, 56, 24                 ; v25 = chunk 1 off (+2 * msg_bytes)
    R4_V_ADD_NC_U32_E32  26, 56, 25                 ; v26 = chunk 2 off (+4 * msg_bytes)
    R4_V_ADD_NC_U32_E32  27, 56, 26                 ; v27 = chunk 3 off (+6 * msg_bytes)

    ; Uniform wave check: s58 == 0 iff (my_rank & 1) == wave_half (same-parity -> DPX forward!)
    R4_S_XOR_B32         58, 18, 52
    R4_S_AND_B32         58, 58, R_IMM(1)
    R4_S_MOV_B32_LIT     51, 0x04000000             ; s51 = spin-timeout guard (~1-2s)

    G1250_AG_SPIN_CHUNK  0, 32, 64, 24              ; Chunk 0: rank 0/1 -> v[32:39] (buf v[64:67])
    G1250_AG_SPIN_CHUNK  1, 40, 68, 25              ; Chunk 1: rank 2/3 -> v[40:47] (buf v[68:71])
    G1250_AG_SPIN_CHUNK  2, 48, 72, 26              ; Chunk 2: rank 4/5 -> v[48:55] (buf v[72:75])
    G1250_AG_SPIN_CHUNK  3, 56, 76, 27              ; Chunk 3: rank 6/7 -> v[56:63] (buf v[76:79])
%endif

    R4_S_CMP_EQ_U32      58, R_IMM(0)
    R4_S_CBRANCH_SCC0    .phase2_done
    R4_S_WAIT_STORECNT   0                          ; drain DPX forwards before Phase 3a reuses v[64:79]
.phase2_done:

    ; ========================================================================
    ; Phase 3a: Input-Scaled Zero-Centered post_ffn_norm (eps_post = s21)
    ; z[j] = (w_post[j] + 1.0f) * x[j]; y[j] = z[j] * inv_rms_post
    ; ========================================================================
    R4_GLOBAL_LOAD_B128  64, 11, 10, 0              ; post_ffn_w Chunk 0
    R4_GLOBAL_LOAD_B128  68, 11, 10, 4096           ; post_ffn_w Chunk 1
    R4_GLOBAL_LOAD_B128  72, 11, 10, 8192           ; post_ffn_w Chunk 2
    R4_GLOBAL_LOAD_B128  76, 11, 10, 12288          ; post_ffn_w Chunk 3
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2),     (32 + _d * 2)
    R4_V_AND_B32_E32     4, 29, (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2 + 1), (32 + _d * 2 + 1)
    %assign _d _d + 1
    %endrep

    ; Reduce sum_sq across 8 Wave32s via 32B LDS (uses v[64:71], preserves v3 & v[16:19])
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

    ; inv_rms_post = rsqrt(sum_sq / 8192 + eps_post); y[j] = z[j] * inv_rms_post
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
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
    R4_GLOBAL_LOAD_B128  64, 1,  4,  (_c * 8192)        ; x_old[0..3]
    R4_GLOBAL_LOAD_B128  68, 1,  4,  (_c * 8192 + 16)   ; x_old[4..7]
    R4_GLOBAL_LOAD_B128  72, 11, 12, (_c * 4096)        ; res_gate_w[0..7]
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
    ; Phase 3c: Optional Next-Layer input_layernorm (ZERO_CENTER, eps_next = s22)
    ; -> out_bf16[b, :] if next_inorm_w != 0
    ; ========================================================================
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .clr_slot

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
    R4_V_ADD_F32_E32     2,  R_VSRC(64), 68         ; v2 = total sum_sq_next

    ; inv_rms_next = rsqrt(sum_sq_next / 8192 + eps_next)
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 22
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    ; Load all 32 next_inorm_w BF16 weights into v[64:79]
    R4_GLOBAL_LOAD_B128  64, 11, 14, 0
    R4_GLOBAL_LOAD_B128  68, 11, 14, 4096
    R4_GLOBAL_LOAD_B128  72, 11, 14, 8192
    R4_GLOBAL_LOAD_B128  76, 11, 14, 12288

    ; Drain Phase 3b x_hidden stores (v[32:63]) before mutating v[32:63]
    R4_S_WAIT_STORECNT   0
    R4_S_WAIT_LOADCNT    0

    ; y_next[j] = ((w_next[j] + 1.0f) * x_new[j]) * inv_rms_next -> v[32:63]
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
    ; Phase 3d: Reset own inbox's clr_slot ((c + 2) % 3) for this thread's 4 ranks
    ; ========================================================================
.clr_slot:
    R4_V_ADD_NC_U32_E32  9, 20, 10                  ; v9 = clr_slot_bytes + base_rank_off
    R4_V_MOV_B32_LIT     20, 0x80008000             ; v[20:23] = {SENT2 x 4} (never overlaps v[16:19])
    R4_V_MOV_B32_LIT     21, 0x80008000
%if LAMP_INTER_FP8
    ; Clear 8B FP8 payload (B64_SYS) for this thread's 4 ranks
    G1250_GLOBAL_STORE_B64_SYS 9, 20, 48, 0         ; rank r_start + 0
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B64_SYS 9, 20, 48, 0         ; rank r_start + 2
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B64_SYS 9, 20, 48, 0         ; rank r_start + 4
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B64_SYS 9, 20, 48, 0         ; rank r_start + 6

    ; Lane 0 clears 4B wave E8M0 scale (B32_SYS at +1024) for this wave's 4 ranks
    R4_V_ADD_NC_U32_E32  9, 20, 28                  ; v9 = clr_slot_bytes + base_scale_off
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_clr_sc
    G1250_GLOBAL_STORE_B32_SYS 9, 20, 48, 1024
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B32_SYS 9, 20, 48, 1024
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B32_SYS 9, 20, 48, 1024
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B32_SYS 9, 20, 48, 1024
.skip_clr_sc:
    R4_S_MOV_B32         S_EXEC_LO, 24
%else
    R4_V_MOV_B32_LIT     22, 0x80008000
    R4_V_MOV_B32_LIT     23, 0x80008000

    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0        ; rank r_start + 0
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0        ; rank r_start + 2
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0        ; rank r_start + 4
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0        ; rank r_start + 6
%endif

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
