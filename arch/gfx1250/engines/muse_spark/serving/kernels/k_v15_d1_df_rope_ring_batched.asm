; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_qkv_rope_ring.asm
; Batched DFlash2 Per-Head RMSNorm (d=128) + NeoX RoPE + V Copy!
; Supports BOTH:
; - Mode 0 (n_q == 0): Context KV scatter into per-request K/V rings
; using tok_meta[tok] = {lo32=seq_pos, hi32=req_slot}!
; k_rings_base[req_slot, seq_pos & 2047, 0..127] (1 MiB/req/layer TP8!)
; - Mode 1 (n_q == 8): Block QKV for M_df = c_active * 8 tokens
; using req_base_pos[tok >> 3] + (tok & 7)!
; Target: gfx1250, Wave32, TP8: n_q=8, n_kv=1, d=128
;
; 1 Wave32 (block_x=32) per (tok, h_local). Zero LDS, zero barriers!
;
; Kernarg (80B):
; +0x00: u64 out_q (f32[M, n_q, 128], NULL if mode 0)
; +0x08: u64 out_k (f32[M, n_kv, 128] or k_rings_base[MAX_REQS, 2048, n_kv, 128])
; +0x10: u64 out_v (f32[M, n_kv, 128] or v_rings_base[MAX_REQS, 2048, n_kv, 128])
; +0x18: u64 qkv_in (f32[M, n_q + 2*n_kv, 128])
; +0x20: u64 q_norm_bf16 (bf16[128])
; +0x28: u64 k_norm_bf16 (bf16[128])
; +0x30: u64 meta_ptr (u64[M] tok_meta if mode 0; u32[c_active] req_base_pos if mode 1)
; +0x38: u32 M (n_ctx if mode 0; c_active*8 if mode 1)
; +0x3C: u32 n_q (0 for mode 0; 8 for mode 1)
; +0x40: u32 n_kv (1 in TP8)
; +0x44: u32 ring_stride_b (2048 * n_kv * 128 * 4 = 0x100000 per req in TP8)
; +0x48: u64 _pad
;
; Launch: block_x = 32, grid_x = M * (n_q + 2*n_kv) * 32, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%ifndef MS_SPX_TP4
    %error "d1_df_rope_ring_batched.asm requires -DMS_SPX_TP4"
%endif

; D1 5-layer batched mode-0 RoPE wrapper: 160 WGs x 32, LDS=0, kernarg=640 B (5 x 128 B).
; w >= 160 -> s_endpgm; layer = w >> 5 (0..4); s[0:1] += layer * 128 (with carry);
; local_wg = w & 31 (0..31). Exact token >= M early exit and TP4 BF16 path verbatim.
    dd 0                                            ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                            ; +0x04: private_segment_fixed_size
    dd 640                                          ; +0x08: kernarg_size
    dd 0                                            ; +0x0C: reserved
    dq 256                                          ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                                   ; +0x18..+0x2B: reserved
    dd ((((_code_end - _code_start) + 127) / 128) << 4) ; +0x2C: compute_pgm_rsrc3 (inst_pref_size)
    dd (0xE00F0000 | ((24 - 1) / 16))              ; +0x30: compute_pgm_rsrc1 (gfx1250 gran=16)
    dd (0x00000004 | 0x80)                          ; +0x34: compute_pgm_rsrc2
    dw 0x0408                                       ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                                    ; +0x3A..+0x3F: reserved
times (256 - 64) db 0
_code_start:

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = w (global tgid_x in 0..159)
    R4_S_MOV_B32_LIT     3, 160
    R4_S_CMP_LT_U32      2, 3
    R4_S_CBRANCH_SCC1    .d1_wg_ok
    R4_S_ENDPGM
.d1_wg_ok:
    R4_S_LSHR_B32        3, 2, R_IMM(5)             ; s3 = layer = w >> 5 (0..4)
    R4_S_LSHL_B32        3, 3, R_IMM(7)             ; s3 = layer * 128
    R4_S_ADD_CO_U32      0, 0, 3                    ; rebase s[0:1] += layer * 128 (carry)
    R4_S_ADD_CO_CI_U32   1, 1, R_IMM(0)
    R4_S_AND_B32         2, 2, R_IMM(31)            ; s2 = local_wg = w & 31 (0..31)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_q, s[6:7]=out_k, s[8:9]=out_v, s[10:11]=qkv_in
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=q_norm, s[14:15]=k_norm, s[16:17]=meta_ptr, s18=M, s19=n_q
    R4_S_LOAD_B64        20, 0, 64                  ; s20=n_kv, s21=ring_stride_b
    R4_S_WAIT_KMCNT      0

    ; H_tot = n_q + 2*n_kv (2 in mode 0, 10 in mode 1)
    R4_S_LSHL_B32        22, 20, R_IMM(1)
    R4_S_ADD_CO_U32      22, 19, 22                 ; s22 = H_tot

    ; Exact 13-bit binary long division: tgid / H_tot -> s24 = tok (0..8191), s25 = h_local
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_MOV_B32         25, 2
    %assign _bit 12
    %rep 13
    R4_S_LSHL_B32        26, 22, R_IMM(_bit)
    R4_S_CMP_GE_U32      25, 26
    R4_S_CBRANCH_SCC0    .div_s_%[_bit]
    R4_S_SUB_CO_U32      25, 25, 26
    %if _bit <= 6
    R4_S_OR_B32          24, 24, R_IMM(1 << _bit)
    %else
    R4_S_MOV_B32_LIT     26, (1 << _bit)
    R4_S_OR_B32          24, 24, 26
    %endif
.div_s_%[_bit]:
    %assign _bit _bit - 1
    %endrep

    R4_S_CMP_LT_U32      24, 18
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Load 4 F32s: head[l], head[l+32], head[l+64], head[l+96] from qkv_in + tgid * 512
    R4_S_LSHL_B32        26, 2, R_IMM(9)            ; tgid * 512
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = l * 4
    R4_GLOBAL_LOAD_B32   2, 1, 10, 0
    R4_GLOBAL_LOAD_B32   3, 1, 10, 128
    R4_GLOBAL_LOAD_B32   4, 1, 10, 256
    R4_GLOBAL_LOAD_B32   5, 1, 10, 384

    ; Compute seq_pos (s28) and req_slot (s29)
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .meta_m1
    ; Mode 0: meta_ptr[tok] = u64 {seq_pos, req_slot}
    R4_S_LSHL_B32        26, 24, R_IMM(3)
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B64        28, 16, 0                  ; s28=seq_pos, s29=req_slot
    R4_S_WAIT_KMCNT      0
    R4_S_BRANCH          .classify
.meta_m1:
    ; Mode 1: seq_pos = ring_end + (tok & 7)
    R4_S_LSHR_B32        26, 24, R_IMM(3)
%ifdef MS_SPX_TP4
    ; TP4 64-bit req_base_pos[req] = {lo32=ring_end (full 32-bit), hi32=req_ring_begin}
    R4_S_LSHL_B32        26, 26, R_IMM(3)
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        28, 16, 0                  ; full 32-bit ring_end (supports 1M+ seq_pos)
    R4_S_WAIT_KMCNT      0
%else
    R4_S_LSHL_B32        26, 26, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        28, 16, 0
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     27, 0xFFFF
    R4_S_AND_B32         28, 28, 27                 ; lo16 = ring_end (seq_pos)
%endif
    R4_S_AND_B32         27, 24, R_IMM(7)
    R4_S_ADD_CO_U32      28, 28, 27                 ; s28 = seq_pos

.classify:
    ; Classify h_local (s25): Q / K / V
    R4_S_CMP_LT_U32      25, 19
    R4_S_CBRANCH_SCC0    .chk_k
    ; Q head -> s[4:5]=out_q, s[12:13]=q_norm, s30=n_q, s31=h_local
    R4_S_MOV_B32         30, 19
    R4_S_MOV_B32         31, 25
    R4_S_BRANCH          .do_norm
.chk_k:
    R4_S_SUB_CO_U32      31, 25, 19
    R4_S_CMP_LT_U32      31, 20
    R4_S_CBRANCH_SCC0    .is_v
    ; K head
    R4_S_MOV_B32         4, 6
    R4_S_MOV_B32         5, 7
    R4_S_MOV_B32         12, 14
    R4_S_MOV_B32         13, 15
    R4_S_MOV_B32         30, 20
    R4_S_BRANCH          .do_norm
.is_v:
    R4_S_MOV_B32         4, 8
    R4_S_MOV_B32         5, 9
    R4_S_MOV_B32         30, 20
    R4_S_SUB_CO_U32      31, 31, 20
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .do_store

.do_norm:
    R4_V_LSHLREV_B32_E32 10, R_IMM(1), 0
    R4_GLOBAL_LOAD_U16   6, 10, 12, 0
    R4_GLOBAL_LOAD_U16   7, 10, 12, 64
    R4_GLOBAL_LOAD_U16   8, 10, 12, 128
    R4_GLOBAL_LOAD_U16   9, 10, 12, 192
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 7
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_LSHLREV_B32_E32 9, R_IMM(16), 9

    ; Exact 4-quarter RMSNorm (d=128, eps=1e-5)
    R4_V_MUL_F32_E32     10, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    10, R_VSRC(3), 3
    R4_V_FMAC_F32_E32    10, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    10, R_VSRC(5), 5
    R4_WAVE32_SUM_F32    10, 11
    R4_V_READFIRSTLANE_B32 32, 10
    R4_V_MOV_B32_E32     10, 32
    R4_V_MUL_F32_LIT     10, 0x3C000000, 10         ; * (1/128.0f)
    R4_V_ADD_F32_LIT     10, 0x3727C5AC, 10         ; + 1e-5f
    R4_V_RSQ_F32_E32     10, R_VSRC(10)

    R4_V_MUL_F32_E32     6, R_VSRC(6), 10
    R4_V_MUL_F32_E32     7, R_VSRC(7), 10
    R4_V_MUL_F32_E32     8, R_VSRC(8), 10
    R4_V_MUL_F32_E32     9, R_VSRC(9), 10
    R4_V_MUL_F32_E32     2, R_VSRC(2), 6
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9

    ; NeoX RoPE (d=128, theta=500000): -log2(500000)/64 = -0.29580576f = 0xBE9773DA
    ; Pair A: (l, l+64) -> v2, v4; Pair B: (l+32, l+96) -> v3, v5
    R4_V_CVT_F32_U32_E32 10, R_VSRC(0)              ; l
    R4_V_MUL_F32_LIT     10, 0xBE9773DA, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_CVT_F32_U32_E32 11, 28                     ; (float)seq_pos
    R4_V_MUL_F32_E32     10, R_VSRC(10), 11
    R4_V_MUL_F32_E32     10, R_INV2PI, 10
    R4_V_COS_F32_E32     12, R_VSRC(10)
    R4_V_SIN_F32_E32     13, R_VSRC(10)
    R4_V_MUL_F32_E32     14, R_VSRC(2), 12
    R4_V_MUL_F32_E32     15, R_VSRC(4), 13
    R4_V_SUB_F32_E32     14, R_VSRC(14), 15         ; y0
    R4_V_MUL_F32_E32     15, R_VSRC(2), 13
    R4_V_FMAC_F32_E32    15, R_VSRC(4), 12          ; y2
    R4_V_MOV_B32_E32     2, R_VSRC(14)
    R4_V_MOV_B32_E32     4, R_VSRC(15)

    R4_V_ADD_NC_U32_E32  10, R_IMM(32), 0           ; l + 32
    R4_V_CVT_F32_U32_E32 10, R_VSRC(10)
    R4_V_MUL_F32_LIT     10, 0xBE9773DA, 10
    R4_V_EXP_F32_E32     10, R_VSRC(10)
    R4_V_MUL_F32_E32     10, R_VSRC(10), 11
    R4_V_MUL_F32_E32     10, R_INV2PI, 10
    R4_V_COS_F32_E32     12, R_VSRC(10)
    R4_V_SIN_F32_E32     13, R_VSRC(10)
    R4_V_MUL_F32_E32     14, R_VSRC(3), 12
    R4_V_MUL_F32_E32     15, R_VSRC(5), 13
    R4_V_SUB_F32_E32     14, R_VSRC(14), 15         ; y1
    R4_V_MUL_F32_E32     15, R_VSRC(3), 13
    R4_V_FMAC_F32_E32    15, R_VSRC(5), 12          ; y3
    R4_V_MOV_B32_E32     3, R_VSRC(14)
    R4_V_MOV_B32_E32     5, R_VSRC(15)

.do_store:
%ifdef MS_SPX_TP4
    ; Under MS_SPX_TP4: Q (h_local < n_q) stored as F32 (512B/head);
    ; K and V (both Mode 0 rings & Mode 1 K_blk/V_blk) stored as RNE BF16 (256B/head, 2x less HBM4!)
    R4_S_CMP_LT_U32      25, 19
    R4_S_CBRANCH_SCC1    .st_q_f32

    ; RNE F32->BF16 in-place on v2..v5 -> u16 in low 16 bits
    R4_S_MOV_B32_LIT     35, 0x00007FFF
    %assign _r 2
    %rep 4
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), _r
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  _r, 35, _r
    R4_V_ADD_NC_U32_E32  _r, R_VSRC(14), _r
    R4_V_LSHRREV_B32_E32 _r, R_IMM(16), _r
    %assign _r _r + 1
    %endrep

    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .st_kv_lin_bf16
    ; Mode 0 BF16 ring: dst += req_slot * ring_stride_b + ((seq_pos & 2047) * n_kv + dst_h) * 256
    R4_S_MUL_I32         33, 29, 21
    R4_S_MOV_B32_LIT     34, 2047
    R4_S_AND_B32         34, 28, 34
    R4_S_MUL_I32         34, 34, 30
    R4_S_ADD_CO_U32      34, 34, 31
    R4_S_LSHL_B32        34, 34, R_IMM(8)
    R4_S_ADD_CO_U32      33, 33, 34
    R4_S_ADD_CO_U32      4, 4, 33
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_BRANCH          .st_write_bf16
.st_kv_lin_bf16:
    ; Mode 1 BF16 K_blk/V_blk: dst += (tok * n_kv + dst_h) * 256
    R4_S_MUL_I32         33, 24, 30
    R4_S_ADD_CO_U32      33, 33, 31
    R4_S_LSHL_B32        33, 33, R_IMM(8)
    R4_S_ADD_CO_U32      4, 4, 33
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
.st_write_bf16:
    R4_V_LSHLREV_B32_E32 1, R_IMM(1), 0             ; v1 = l * 2 (BF16 byte offset)
    G1250_GLOBAL_STORE_B16 1, 2, 4, 0
    G1250_GLOBAL_STORE_B16 1, 3, 4, 64
    G1250_GLOBAL_STORE_B16 1, 4, 4, 128
    G1250_GLOBAL_STORE_B16 1, 5, 4, 192
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
.st_q_f32:
%endif
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC0    .st_linear
    ; Mode 0: dst += req_slot * ring_stride_b + ((seq_pos & 2047) * n_kv + dst_h) * 512
    R4_S_MUL_I32         33, 29, 21                 ; req_slot * ring_stride_b
    R4_S_MOV_B32_LIT     34, 2047
    R4_S_AND_B32         34, 28, 34                 ; seq_pos & 2047
    R4_S_MUL_I32         34, 34, 30
    R4_S_ADD_CO_U32      34, 34, 31
    R4_S_LSHL_B32        34, 34, R_IMM(9)
    R4_S_ADD_CO_U32      33, 33, 34
    R4_S_ADD_CO_U32      4, 4, 33
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_BRANCH          .st_write
.st_linear:
    ; Mode 1: dst += (tok * dst_n_heads + dst_h) * 512
    R4_S_MUL_I32         33, 24, 30
    R4_S_ADD_CO_U32      33, 33, 31
    R4_S_LSHL_B32        33, 33, R_IMM(9)
    R4_S_ADD_CO_U32      4, 4, 33
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
.st_write:
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
    R4_GLOBAL_STORE_B32  1, 3, 4, 128
    R4_GLOBAL_STORE_B32  1, 4, 4, 256
    R4_GLOBAL_STORE_B32  1, 5, 4, 384
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
_code_end:
