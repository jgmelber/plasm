; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/serve/kernels/k_cb_qkv_rope_paged_kv_fp8_ergo.asm
; Ergo (hd = 128) ragged continuous-batching QKV split + per-head q/k RMSNorm
; (fp32 weight) + per-token GPT-J interleaved RoPE (theta 1e6) / NoPE + direct
; per-(token, kv_head) OCP FP8 E4M3 paged KV scatter + companion f32 scale table.
;
; Forked from muse_spark/serving/kernels/k_cb_qkvg_rope_paged_kv_fp8.asm (generic
; path). Differences from Muse: head_dim 128 (Muse 64), no attention gate (input row
; is [Q n_q*128 | K n_kv*128 | V n_kv*128] = 2560 f32 at TP4), q/k RMSNorm has an
; fp32 weight [128] and eps 1e-12 (Muse: weightless, 1e-5), RoPE pairs are (2i, 2i+1)
; with theta 1e6 (Muse: NeoX halves, theta 5e5), and the RoPE angle is range-reduced
; (v_fract) before v_sin/v_cos (their valid domain is |x| <= 256 revolutions).
; KV pool format is Muse's (pool code unchanged), with 128 B per (token, head).
;
; Kernarg (112 B, 16 B aligned). Fields at Muse offsets keep Muse meaning:
; +0x00: u64 qkv_in        f32[M, n_q + 2*n_kv, 128]  (QKV GEMM output, F32 epilogue)
; +0x08: u64 q_out         f32[M, n_q, 128]           (q_rot for attention)
; +0x10: u64 _unused       (Muse attn_gate_out; ignored, pass 0)
; +0x18: u64 k_pool        e4m3[N_pages, 16, n_kv, 128]  (128 B / (token, head))
; +0x20: u64 v_pool        e4m3[N_pages, 16, n_kv, 128]
; +0x28: u64 tok_meta_ptr  u64[M]: lo32 = seq_pos, hi32 = req_slot
; +0x30: u64 block_table   u32[MAX_REQS, max_pages_req]; 0xFFFFFFFF = no page (skip KV)
; +0x38: u32 M             (tokens; one workgroup each)
; +0x3C: u32 n_q           (16 at TP4)
; +0x40: u32 n_kv          (2 at TP4)
; +0x44: u32 is_full_attn  (0 = sliding-window layer: RoPE; 1 = global layer: NoPE)
; +0x48: u32 max_pages_req (block-table row stride)
; +0x4C: f32 q_scale       (multiplies q after norm/RoPE; Ergo: 1.0f = 0x3F800000.
;                           The attention kernel applies log2(e)/sqrt(128) itself.)
; +0x50: u64 k_scale_pool  f32[N_pages, n_kv, 16]; 0 = BF16 pools (sliding-window layers, AgentX rule):
;                          k_pool / v_pool are bf16[N_pages, 16, n_kv, 128] and no scales are written
; +0x58: u64 v_scale_pool  f32[N_pages, n_kv, 16]
; +0x60: u64 q_norm_w      f32[128] (this layer's q_norm weight, used as is)
; +0x68: u64 k_norm_w      f32[128] (this layer's k_norm weight, used as is)
;
; Launch: block_x = 256 (8 waves), grid = M workgroups (Muse: grid_x = M * 256
;         threads), lds_bytes = 0, vgprs = 32.
; Wave w handles heads h = w, w + 8, w + 16, ... < n_q + 2*n_kv. Lane l owns the
; 4 consecutive dims 4l..4l+3 = RoPE pairs i0 = 2l (dims 4l, 4l+1), i1 = 2l+1.
;
; Math, per token t (pos = seq_pos[t]), head h, x = qkv_in[t, h, :] (f32[128]):
;   Q/K heads: r = rsqrt(sum(x^2) / 128 + 1e-12); y = x * r * w (w = q_norm_w for Q,
;              k_norm_w for K).
;              is_full_attn == 0: for pair i (0..63): f_i = 1e6^(-2i/128) =
;              2^(-i * log2(1e6) / 64), a = pos * f_i,
;              y'[2i] = y[2i] cos a - y[2i+1] sin a, y'[2i+1] = y[2i+1] cos a + y[2i] sin a
;   Q heads:   q_out[t, h, :] = y' * q_scale
;   K/V heads (K: y', V: x as is), kv_h = head index within K (or V):
;              page = block_table[req_slot * max_pages_req + (pos >> 4)]; skip if 0xFFFFFFFF
;              amax = max|v|; scale = amax == 0 ? 1 : amax * (1/440); inv = amax == 0 ? 1 : 440 / amax
;              pool[((page*16 + (pos & 15)) * n_kv + kv_h) * 128 + d] = e4m3_rne(v[d] * inv)
;              scale_pool[((page * n_kv + kv_h) * 16 + (pos & 15))] = scale
; Hazards: s_wait_alu va_vdst(0) before memory ops reading VALU-written VGPRs;
; vm_vsrc(0) before VALU overwrites registers of issued stores. Image padded 16 KB.
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro
; v_max_num_f32_dpp vdst, vsrc0, vsrc1, dpp_ctrl16 (from Muse, llvm-mc verified)
%macro G1250_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro
; v_fract_f32 vdst, vsrc (VOP1 op 0x20)
%macro V_FRACT_F32 2
    G1250_ENC_VOP1 0x20, %1, (256 + (%2)), 0
%endmacro
%define WAIT_VA_VDST   G1250_S_WAIT_ALU 0x0f9f
%define WAIT_VM_VSRC   G1250_S_WAIT_ALU 0xff83

GFX1250_KERNEL_DESC 256, 112, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         25, S_TTMP9                ; s25 = tok
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 1                    ; s26 = wave_id = first head
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=qkv, s[6:7]=q_out, s[8:9]=unused, s[10:11]=k_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=v_pool, s[14:15]=tok_meta, s[16:17]=bt, s18=M, s19=n_q
    R4_S_LOAD_B128       20, 0, 64                  ; s20=n_kv, s21=is_full, s22=max_pages_req, s23=q_scale
    R4_S_LOAD_B256       48, 0, 80                  ; s[48:49]=k_sc, s[50:51]=v_sc, s[52:53]=q_norm_w, s[54:55]=k_norm_w
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      25, 18
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:
    ; tok_meta[tok] -> s30 = seq_pos, s31 = req_slot
    R4_S_LSHL_B32        27, 25, R_IMM(3)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B64        30, 14, 0

    ; s28 = n_q + n_kv (first V head), s24 = total_heads = n_q + 2*n_kv
    R4_S_ADD_CO_U32      28, 19, 20
    R4_S_ADD_CO_U32      24, 28, 20

    ; qkv_in += tok * total_heads * 512 ; q_out += tok * n_q * 512
    R4_S_MUL_I32         27, 25, 24
    R4_S_LSHL_B32        27, 27, R_IMM(9)
    R4_S_ADD_CO_U32      4, 4, 27
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MUL_I32         27, 25, 19
    R4_S_LSHL_B32        27, 27, R_IMM(9)
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Lane constants
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = lane * 16 (f32x4)
    R4_V_LSHLREV_B32_E32 23, R_IMM(2), 0            ; v23 = lane * 4 (fp8x4)
    R4_V_XOR_B32_E32     20, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 20, R_IMM(2), 20           ; v20 = (lane ^ 16) * 4
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; v21 = 0 (lane-0 scale store vaddr)
    R4_S_MOV_B32_LIT     37, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     38, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     39, 0x3B14F209             ; 1/440

    ; phys_page -> s36
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        34, 30, R_IMM(4)
    R4_S_MUL_I32         35, 31, 22
    R4_S_ADD_CO_U32      35, 35, 34
    R4_S_LSHL_B32        35, 35, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 35
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        36, 16, 0

    ; RoPE cos/sin for pairs i0 = 2*lane (v10 cos, v11 sin) and i1 = 2*lane+1 (v12, v13)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .no_rope_pre
    R4_V_CVT_F32_U32_E32 15, 30                     ; (float)pos (exact < 2^24)
    ; FP32-rounded exp2(f32(i * ROPE_C)) as in rope_f32. A single ULP
    ; of frequency error rotates the corresponding Q/K pair at long positions.
    ; v14 and v16 are independent while filling the two per-lane constants.
    G1250_V_WRITELANE_B32 14, 255, R_IMM(0), 128, 0, 0x3f800000
    G1250_V_WRITELANE_B32 16, 255, R_IMM(0), 128, 0, 0x3f4e4bad
    G1250_V_WRITELANE_B32 14, 255, R_IMM(1), 128, 0, 0x3f263de0
    G1250_V_WRITELANE_B32 16, 255, R_IMM(1), 128, 0, 0x3f05f6ee
    G1250_V_WRITELANE_B32 14, 255, R_IMM(2), 128, 0, 0x3ed7e89b
    G1250_V_WRITELANE_B32 16, 255, R_IMM(2), 128, 0, 0x3eadfd00
    G1250_V_WRITELANE_B32 14, 255, R_IMM(3), 128, 0, 0x3e8c3504
    G1250_V_WRITELANE_B32 16, 255, R_IMM(3), 128, 0, 0x3e61f836
    G1250_V_WRITELANE_B32 14, 255, R_IMM(4), 128, 0, 0x3e361888
    G1250_V_WRITELANE_B32 16, 255, R_IMM(4), 128, 0, 0x3e12bd91
    G1250_V_WRITELANE_B32 14, 255, R_IMM(5), 128, 0, 0x3dec7fd7
    G1250_V_WRITELANE_B32 16, 255, R_IMM(5), 128, 0, 0x3dbe94c7
    G1250_V_WRITELANE_B32 14, 255, R_IMM(6), 128, 0, 0x3d99940e
    G1250_V_WRITELANE_B32 16, 255, R_IMM(6), 128, 0, 0x3d778513
    G1250_V_WRITELANE_B32 14, 255, R_IMM(7), 128, 0, 0x3d47763f
    G1250_V_WRITELANE_B32 16, 255, R_IMM(7), 128, 0, 0x3d20bc1f
    G1250_V_WRITELANE_B32 14, 255, R_IMM(8), 128, 0, 0x3d0186e3
    G1250_V_WRITELANE_B32 16, 255, R_IMM(8), 128, 0, 0x3cd0c1a7
    G1250_V_WRITELANE_B32 14, 255, R_IMM(9), 128, 0, 0x3ca8398c
    G1250_V_WRITELANE_B32 16, 255, R_IMM(9), 128, 0, 0x3c879008
    G1250_V_WRITELANE_B32 14, 255, R_IMM(10), 128, 0, 0x3c5a7bf5
    G1250_V_WRITELANE_B32 16, 255, R_IMM(10), 128, 0, 0x3c301053
    G1250_V_WRITELANE_B32 14, 255, R_IMM(11), 128, 0, 0x3c0de12d
    G1250_V_WRITELANE_B32 16, 255, R_IMM(11), 128, 0, 0x3be4aa49
    G1250_V_WRITELANE_B32 14, 255, R_IMM(12), 128, 0, 0x3bb8449d
    G1250_V_WRITELANE_B32 16, 255, R_IMM(12), 128, 0, 0x3b947dae
    G1250_V_WRITELANE_B32 14, 255, R_IMM(13), 128, 0, 0x3b6f5211
    G1250_V_WRITELANE_B32 16, 255, R_IMM(13), 128, 0, 0x3b40dac6
    G1250_V_WRITELANE_B32 14, 255, R_IMM(14), 128, 0, 0x3b1b690c
    G1250_V_WRITELANE_B32 16, 255, R_IMM(14), 128, 0, 0x3afa78ee
    G1250_V_WRITELANE_B32 14, 255, R_IMM(15), 128, 0, 0x3ac9d761
    G1250_V_WRITELANE_B32 16, 255, R_IMM(15), 128, 0, 0x3aa2a6f9
    G1250_V_WRITELANE_B32 14, 255, R_IMM(16), 128, 0, 0x3a831270
    G1250_V_WRITELANE_B32 16, 255, R_IMM(16), 128, 0, 0x3a533f28
    G1250_V_WRITELANE_B32 14, 255, R_IMM(17), 128, 0, 0x3a2a3b42
    G1250_V_WRITELANE_B32 16, 255, R_IMM(17), 128, 0, 0x3a092e06
    G1250_V_WRITELANE_B32 14, 255, R_IMM(18), 128, 0, 0x39dd172a
    G1250_V_WRITELANE_B32 16, 255, R_IMM(18), 128, 0, 0x39b229fd
    G1250_V_WRITELANE_B32 14, 255, R_IMM(19), 128, 0, 0x398f9273
    G1250_V_WRITELANE_B32 16, 255, R_IMM(19), 128, 0, 0x39676491
    G1250_V_WRITELANE_B32 14, 255, R_IMM(20), 128, 0, 0x393a7759
    G1250_V_WRITELANE_B32 16, 255, R_IMM(20), 128, 0, 0x39164327
    G1250_V_WRITELANE_B32 14, 255, R_IMM(21), 128, 0, 0x38f22ce7
    G1250_V_WRITELANE_B32 16, 255, R_IMM(21), 128, 0, 0x38c327b7
    G1250_V_WRITELANE_B32 14, 255, R_IMM(22), 128, 0, 0x389d43a4
    G1250_V_WRITELANE_B32 16, 255, R_IMM(22), 128, 0, 0x387d75d3
    G1250_V_WRITELANE_B32 14, 255, R_IMM(23), 128, 0, 0x384c3fc4
    G1250_V_WRITELANE_B32 16, 255, R_IMM(23), 128, 0, 0x382497ae
    G1250_V_WRITELANE_B32 14, 255, R_IMM(24), 128, 0, 0x3804a2b5
    G1250_V_WRITELANE_B32 16, 255, R_IMM(24), 128, 0, 0x37d5c443
    G1250_V_WRITELANE_B32 14, 255, R_IMM(25), 128, 0, 0x37ac431d
    G1250_V_WRITELANE_B32 16, 255, R_IMM(25), 128, 0, 0x378ad0f2
    G1250_V_WRITELANE_B32 14, 255, R_IMM(26), 128, 0, 0x375fba55
    G1250_V_WRITELANE_B32 16, 255, R_IMM(26), 128, 0, 0x37344a0a
    G1250_V_WRITELANE_B32 14, 255, R_IMM(27), 128, 0, 0x371148e4
    G1250_V_WRITELANE_B32 16, 255, R_IMM(27), 128, 0, 0x36ea273c
    G1250_V_WRITELANE_B32 14, 255, R_IMM(28), 128, 0, 0x36bcb0c0
    G1250_V_WRITELANE_B32 16, 255, R_IMM(28), 128, 0, 0x36980e06
    G1250_V_WRITELANE_B32 14, 255, R_IMM(29), 128, 0, 0x3675106b
    G1250_V_WRITELANE_B32 16, 255, R_IMM(29), 128, 0, 0x36457bae
    G1250_V_WRITELANE_B32 14, 255, R_IMM(30), 128, 0, 0x361f23ec
    G1250_V_WRITELANE_B32 16, 255, R_IMM(30), 128, 0, 0x36003dec
    G1250_V_WRITELANE_B32 14, 255, R_IMM(31), 128, 0, 0x35ceaf80
    G1250_V_WRITELANE_B32 16, 255, R_IMM(31), 128, 0, 0x35a68e49
    R4_V_MUL_F32_E32     14, R_VSRC(15), 14
    R4_V_MUL_F32_E32     16, R_VSRC(15), 16
    R4_V_MUL_F32_E32     14, R_INV2PI, 14
    R4_V_MUL_F32_E32     16, R_INV2PI, 16
    V_FRACT_F32          14, 14
    V_FRACT_F32          16, 16
    R4_V_COS_F32_E32     10, R_VSRC(14)
    R4_V_SIN_F32_E32     11, R_VSRC(14)
    R4_V_COS_F32_E32     12, R_VSRC(16)
    R4_V_SIN_F32_E32     13, R_VSRC(16)
.no_rope_pre:
    R4_S_WAIT_KMCNT      0
    WAIT_VA_VDST                                    ; v1/v20/v21/v23 feed memory ops

.head_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .head_do
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.head_do:
    WAIT_VM_VSRC                                    ; previous head's stores have read v2..v5/v16/v19
    R4_S_LSHL_B32        27, 26, R_IMM(9)
    R4_S_ADD_CO_U32      40, 4, 27
    R4_S_ADD_CO_CI_U32   41, 5, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  2, 1, 40, 0                ; v[2:5] = x[4l .. 4l+3]

    R4_S_CMP_GE_U32      26, 28
    R4_S_CBRANCH_SCC1    .v_head

    ; Q or K head: norm weight pointer
    R4_S_CMP_LT_U32      26, 19
    R4_S_CBRANCH_SCC0    .w_k
    R4_S_MOV_B32         42, 52
    R4_S_MOV_B32         43, 53
    R4_S_BRANCH          .w_ld
.w_k:
    R4_S_MOV_B32         42, 54
    R4_S_MOV_B32         43, 55
.w_ld:
    R4_GLOBAL_LOAD_B128  6, 1, 42, 0                ; v[6:9] = w[4l .. 4l+3]
    R4_S_WAIT_LOADCNT    0

    ; RMSNorm over 128 dims (eps 1e-12), fp32 weight as is
    R4_V_MUL_F32_E32     14, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    14, R_VSRC(3), 3
    R4_V_FMAC_F32_E32    14, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    14, R_VSRC(5), 5
    R4_V_ADD_F32_DPP     14, 14, 14, 0x00B1
    R4_V_ADD_F32_DPP     14, 14, 14, 0x004E
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0164
    R4_V_ADD_F32_DPP     14, 14, 14, 0x0168
    R4_V_MOV_B32_E32     15, R_IMM(64)              ; lane 16 * 4
    WAIT_VA_VDST
    R4_DS_BPERMUTE_B32   15, 15, 14
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15         ; lane 0: full sum
    R4_V_READFIRSTLANE_B32 32, 14
    R4_V_MOV_B32_E32     14, 32
    R4_V_MUL_F32_LIT     14, 0x3C000000, 14         ; / 128
    R4_V_ADD_F32_LIT     14, 0x2B8CBCCC, 14         ; + 1e-12
    R4_V_RSQ_F32_E32     14, R_VSRC(14)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 14
    R4_V_MUL_F32_E32     3, R_VSRC(3), 14
    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_MUL_F32_E32     2, R_VSRC(2), 6
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9

    ; GPT-J RoPE on sliding-window layers
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rope_done
    R4_V_MUL_F32_E32     14, R_VSRC(2), 10          ; y0 c0
    R4_V_MUL_F32_E32     15, R_VSRC(3), 11          ; y1 s0
    R4_V_SUB_F32_E32     14, R_VSRC(14), 15         ; y0' = y0 c0 - y1 s0
    R4_V_MUL_F32_E32     15, R_VSRC(2), 11          ; y0 s0
    R4_V_FMAC_F32_E32    15, R_VSRC(3), 10          ; y1' = y0 s0 + y1 c0
    R4_V_MOV_B32_E32     2, R_VSRC(14)
    R4_V_MOV_B32_E32     3, R_VSRC(15)
    R4_V_MUL_F32_E32     14, R_VSRC(4), 12
    R4_V_MUL_F32_E32     15, R_VSRC(5), 13
    R4_V_SUB_F32_E32     14, R_VSRC(14), 15
    R4_V_MUL_F32_E32     15, R_VSRC(4), 13
    R4_V_FMAC_F32_E32    15, R_VSRC(5), 12
    R4_V_MOV_B32_E32     4, R_VSRC(14)
    R4_V_MOV_B32_E32     5, R_VSRC(15)
.rope_done:
    R4_S_CMP_LT_U32      26, 19
    R4_S_CBRANCH_SCC0    .k_head

    ; Q head -> q_out[tok, h, :] * q_scale
    R4_V_MUL_F32_E32     2, 23, 2
    R4_V_MUL_F32_E32     3, 23, 3
    R4_V_MUL_F32_E32     4, 23, 4
    R4_V_MUL_F32_E32     5, 23, 5
    R4_S_LSHL_B32        27, 26, R_IMM(9)
    R4_S_ADD_CO_U32      42, 6, 27
    R4_S_ADD_CO_CI_U32   43, 7, R_IMM(0)
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B128 1, 2, 42, 0
    R4_S_BRANCH          .head_next

.k_head:
    R4_S_SUB_CO_U32      33, 26, 19                 ; kv_h
    R4_S_MOV_B32         42, 10                     ; k_pool
    R4_S_MOV_B32         43, 11
    R4_S_MOV_B32         44, 48                     ; k_scale_pool
    R4_S_MOV_B32         45, 49
    R4_S_BRANCH          .kv_store

.v_head:
    R4_S_WAIT_LOADCNT    0
    R4_S_SUB_CO_U32      33, 26, 28                 ; kv_h
    R4_S_MOV_B32         42, 12                     ; v_pool
    R4_S_MOV_B32         43, 13
    R4_S_MOV_B32         44, 50                     ; v_scale_pool
    R4_S_MOV_B32         45, 51

.kv_store:
    R4_S_MOV_B32_LIT     34, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      36, 34
    R4_S_CBRANCH_SCC1    .head_next
    R4_S_OR_B32          34, 48, 49                 ; no k_scale_pool: BF16 pool (sliding-window layers)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .kv_bf16

    ; amax over 128 dims
    R4_V_AND_B32_E32     14, 37, 2
    R4_V_AND_B32_E32     15, 37, 3
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_AND_B32_E32     15, 37, 4
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_AND_B32_E32     15, 37, 5
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    G1250_V_MAX_NUM_F32_DPP 14, 14, 14, 0x00B1
    G1250_V_MAX_NUM_F32_DPP 14, 14, 14, 0x004E
    G1250_V_MAX_NUM_F32_DPP 14, 14, 14, 0x0164
    G1250_V_MAX_NUM_F32_DPP 14, 14, 14, 0x0168
    WAIT_VA_VDST
    R4_DS_BPERMUTE_B32   15, 20, 14                 ; other 16-lane row
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15         ; v14 = amax (all lanes)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 14
    R4_V_MUL_F32_E32     16, 39, 14
    R4_V_MOV_B32_E32     17, R_F1
    R4_V_CNDMASK_B32_E32 16, R_VSRC(16), 17         ; v16 = scale
    R4_V_RCP_F32_E32     18, R_VSRC(14)
    R4_V_MUL_F32_E32     18, 38, 18
    R4_V_CNDMASK_B32_E32 18, R_VSRC(18), 17         ; v18 = inv_scale

    R4_V_MUL_F32_E32     2, R_VSRC(2), 18
    R4_V_MUL_F32_E32     3, R_VSRC(3), 18
    R4_V_MUL_F32_E32     4, R_VSRC(4), 18
    R4_V_MUL_F32_E32     5, R_VSRC(5), 18
    G1250_V_CVT_PK_FP8_F32_LO 19, 2, 3              ; bytes 0,1 = dims 4l, 4l+1
    G1250_V_CVT_PK_FP8_F32_HI 19, 4, 5              ; bytes 2,3 = dims 4l+2, 4l+3

    ; scale_pool[((page * n_kv + kv_h) * 16 + (pos & 15)) * 4]
    R4_S_MUL_I32         34, 36, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(4)
    R4_S_AND_B32         35, 30, R_IMM(15)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_LSHL_B32        34, 34, R_IMM(2)
    R4_S_ADD_CO_U32      44, 44, 34
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)

    ; pool[(((page << 4) + (pos & 15)) * n_kv + kv_h) * 128]
    R4_S_LSHL_B32        34, 36, R_IMM(4)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_MUL_I32         34, 34, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(7)
    R4_S_ADD_CO_U32      42, 42, 34
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B32 23, 19, 42, 0            ; 128 B: lane l -> bytes 4l..4l+3
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_sc
    R4_GLOBAL_STORE_B32  21, 16, 44, 0
.sk_sc:
    R4_S_MOV_B32         S_EXEC_LO, 47

.head_next:
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_BRANCH          .head_lp

.kv_bf16:
    ; pool[(((page << 4) + (pos & 15)) * n_kv + kv_h) * 256 B] = bf16_rne(v): lane l -> bytes 8l .. 8l+7
    G1250_V_CVT_PK_BF16_F32 18, R_VSRC(2), R_VSRC(3)
    G1250_V_CVT_PK_BF16_F32 19, R_VSRC(4), R_VSRC(5)
    R4_V_LSHLREV_B32_E32 22, R_IMM(3), 0            ; v22 = lane * 8
    R4_S_AND_B32         35, 30, R_IMM(15)
    R4_S_LSHL_B32        34, 36, R_IMM(4)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_MUL_I32         34, 34, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHR_B32        35, 34, R_IMM(24)
    R4_S_LSHL_B32        34, 34, R_IMM(8)
    R4_S_ADD_CO_U32      42, 42, 34
    R4_S_ADD_CO_CI_U32   43, 43, 35
    WAIT_VA_VDST
    G1250_GLOBAL_STORE_B64 22, 18, 42, 0
    R4_S_BRANCH          .head_next

    ; Instruction-prefetch guard: 16 KB of s_nop past the end of code.
    times 4096 dd 0xBF800000
