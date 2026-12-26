; ============================================================================
; serving/kernels/k_v16_qkvg_rope_paged_kv_fp8_atom.asm
; Extended TP4/Generic Single-Dispatch QKVG Split + Per-Head QK-Norm +
; RoPE/NoPE + Dual Paged FP8 KV Scatter:
;   1. Unmodified Plasm 16-token OCP FP8 E4M3 KV + per-(tok,head) F32 scales
;      (bit-for-bit identical to k_cb_qkvg_rope_paged_kv_fp8.asm)
;   2. Optional ATOM 256-token Head-Major T3b-i Preshuffled FP8 KV (unit scale 1.0)
;      + FP8 Q (e4m3[M, 32, 64]) + BF16 Gate (bf16[M, 32, 64]) on TP4
;
; SPDX-License-Identifier: MIT
; Note: ATOM T3b-i 256-token KV page swizzle geometry adapted from AITER
;       (Copyright (C) 2024-2026, Advanced Micro Devices, Inc., MIT License).
;
; Kernarg (128 B, 16B aligned):
; +0x00: u64 qkvg_in            (f32[M, 2*n_q + 2*n_kv, 64])
; +0x08: u64 q_out              (f32[M, n_q, 64])
; +0x10: u64 attn_gate_out      (f32[M, n_q, 64])
; +0x18: u64 k_pool             (e4m3[N_pages, 16, n_kv, 64], 64B/head)
; +0x20: u64 v_pool             (e4m3[N_pages, 16, n_kv, 64], 64B/head)
; +0x28: u64 tok_meta_ptr       (u64[M]: lo32 = seq_pos, hi32 = req_slot)
; +0x30: u64 block_table_ptr    (u32[MAX_REQS, max_pages_req])
; +0x38: u32 M                  (1..4096)
; +0x3C: u32 n_q                (32 in TP4, 16 in TP8)
; +0x40: u32 n_kv               (4 in TP4, 2 in TP8)
; +0x44: u32 is_full_attn       (0 = SWA + RoPE, 1 = Full + NoPE)
; +0x48: u32 max_pages_req      (Plasm 16-tok block_table row stride)
; +0x4C: f32 qk_scale           (0x40AF230E = 5.4730065f)
; +0x50: u64 k_scale_pool       (f32[N_pages, n_kv, 16])
; +0x58: u64 v_scale_pool       (f32[N_pages, n_kv, 16])
; +0x60: u64 atom_kv_layer_base (0 = skip ATOM KV; else [N_p256, 2, 4, 16384] fp8)
; +0x68: u64 atom_bt_ptr        (0 = skip ATOM KV; else i32[MAX_REQS, 4160])
; +0x70: u64 atom_q_fp8_out     (0 = skip FP8 Q;   else e4m3[M, 32, 64])
; +0x78: u64 atom_gate_bf16_out (0 = skip BF16 G;  else bf16[M, 32, 64])
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 0, vgprs = 48
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_V_CVT_PK_F32_FP8_LO 2
    dd (0x7E00DD00 | (((%1) & 0xFF) << 17) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_BF16_F32 3
    dd (0xD76D0000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_MAX_NUM_F32_DPP 4    ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B8 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B16 4     ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 128, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         25, S_TTMP9                ; s25 = tok (0..M-1)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 1                    ; s26 = wave_id (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane (0..31)

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=qkvg, s[6:7]=q_out, s[8:9]=gate_out, s[10:11]=k_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=v_pool, s[14:15]=tok_meta, s[16:17]=block_table, s18=M, s19=n_q
    R4_S_LOAD_B128       20, 0, 64                  ; s20=n_kv, s21=is_full, s22=max_pages_req, s23=qk_scale
    R4_S_LOAD_B128       48, 0, 80                  ; s[48:49]=k_scale_pool, s[50:51]=v_scale_pool
    R4_S_LOAD_B256       52, 0, 96                  ; s[52:53]=atom_kv, s[54:55]=atom_bt, s[56:57]=atom_q_fp8, s[58:59]=atom_gate_bf16
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      25, 18
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Issue tok_meta[tok] load immediately
    R4_S_LSHL_B32        27, 25, R_IMM(3)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B64        30, 14, 0                  ; s30 = seq_pos, s31 = req_slot (in flight)

    ; total_heads = 2 * n_q + 2 * n_kv -> s24
    R4_S_ADD_CO_U32      24, 19, 20
    R4_S_LSHL_B32        24, 24, R_IMM(1)

    ; Advance qkvg_in, q_out, attn_gate_out to tok base ONCE
    R4_S_MUL_I32         27, 25, 24                 ; tok * total_heads
    R4_S_LSHL_B32        27, 27, R_IMM(8)           ; * 256
    R4_S_ADD_CO_U32      4, 4, 27
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_S_MUL_I32         27, 25, 19                 ; tok * n_q
    R4_S_LSHL_B32        27, 27, R_IMM(8)           ; * 256
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 27
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Precompute lane offset & scalar FP8 constants while tok_meta is in flight
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4 (0..124)
    R4_S_MOV_B32_LIT     37, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     38, 0x43DC0000             ; 440.0f (safe OCP E4M3 max)
    R4_S_MOV_B32_LIT     39, 0x3B14F209             ; 1.0f / 440.0f
    R4_S_MOV_B32_LIT     46, 0x05040100             ; perm sel: combine two u16 pairs

    ; Dispatch TP4 fast path (n_q == 32 && n_kv == 4 -> 9 heads/wave) vs generic fallback
    R4_S_CMP_EQ_U32      19, R_IMM(32)
    R4_S_CBRANCH_SCC0    .generic_entry
    R4_S_CMP_EQ_U32      20, R_IMM(4)
    R4_S_CBRANCH_SCC0    .generic_entry

    ; ========================================================================
    ; TP4 FAST PATH: n_q = 32, n_kv = 4, total_heads = 72 (9 heads/wave)
    ;   h0..h3 (w + 0,8,16,24)   -> 4 Q heads    in v[24..31]
    ;   h4     (w + 32)          -> 1 K/V head   in v[32..33]
    ;   h5..h8 (w + 40,48,56,64) -> 4 Gate heads in v[34..41]
    ; ========================================================================
    R4_S_LSHL_B32        27, 26, R_IMM(8)           ; wave_id * 256
    R4_S_ADD_CO_U32      40, 4, 27
    R4_S_ADD_CO_CI_U32   41, 5, R_IMM(0)            ; s[40:41] = qkvg_in + (tok*72 + w)*256
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7]   = q_out + (tok*32 + w)*256
    R4_S_ADD_CO_U32      8, 8, 27
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9]   = gate_out + (tok*32 + w)*256

    ; Hoist ALL 9 head pairs (18 global_load_b32) BEFORE any load wait
    %assign _hi 0
    %rep 9
    R4_GLOBAL_LOAD_B32   (24 + _hi * 2),     1, 40, (_hi * 2048)
    R4_GLOBAL_LOAD_B32   (24 + _hi * 2 + 1), 1, 40, (_hi * 2048 + 128)
    %assign _hi _hi + 1
    %endrep

    ; Wait for tok_meta (s30=seq_pos, s31=req_slot) and issue Plasm block_table load
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        34, 30, R_IMM(4)           ; logical_page_16
    R4_S_MUL_I32         35, 31, 22                 ; req_slot * max_pages_req
    R4_S_ADD_CO_U32      35, 35, 34
    R4_S_LSHL_B32        35, 35, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 35
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        36, 16, 0                  ; s36 = phys16 (in flight)

    ; Precompute bpermute addresses & constants under vector + block_table latency
    R4_V_AND_B32_E32     16, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(4), 16
    R4_V_ADD_NC_U32_E32  17, R_IMM(4), 16
    R4_V_ADD_NC_U32_E32  18, R_IMM(8), 16
    R4_V_ADD_NC_U32_E32  19, R_IMM(12), 16

    R4_V_CMP_LT_U32_E32  R_IMM(7), 0                ; vcc = (7 < lane) => lane >= 8
    R4_V_MOV_B32_LIT     20, 0x00000400
    R4_V_MOV_B32_LIT     12, 0x00000501
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 12
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; v21 = 0 (lane-0 scale store vaddr)
    R4_V_MOV_B32_E32     22, R_IMM(64)              ; v22 = 64 (lane 16 * 4 for wave32 sum)
    R4_V_XOR_B32_E32     23, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 23, R_IMM(2), 23           ; v23 = (lane ^ 16) * 4 for amax bperm

    ; Precompute RoPE cos (v14) & sin (v15) ONCE if is_full_attn == 0
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp4_no_rope_pre
    R4_V_CVT_F32_U32_E32 12, R_VSRC(0)
    R4_V_MUL_F32_LIT     12, 0xBF1773DA, 12         ; -log2(500000)/32
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; inv_freq
    R4_V_CVT_F32_U32_E32 13, 30                     ; (float)seq_pos
    R4_V_MUL_F32_E32     13, R_VSRC(13), 12
    R4_V_MUL_F32_E32     13, R_INV2PI, 13
    R4_V_COS_F32_E32     14, R_VSRC(13)             ; v14 = cos
    R4_V_SIN_F32_E32     15, R_VSRC(13)             ; v15 = sin
.tp4_no_rope_pre:

    ; Single vector load wait for ALL 9 heads
    R4_S_WAIT_LOADCNT    0

    ; Compute scalar flag s65 = 1 iff BOTH atom_q_fp8_out != 0 && atom_gate_bf16_out != 0
    ; (active ATOM Q8 full layer -> skip dead legacy FP32 q_rot & attn_gate stores, -2 MiB/rank/step
    ;  Prefill / fallback pass 0 -> emit full legacy FP32 q_rot & attn_gate stores identically to v15)
    R4_S_MOV_B32         65, R_IMM(0)
    R4_S_OR_B32          62, 56, 57
    R4_S_CBRANCH_SCC0    .tp4_skip_flag_done
    R4_S_OR_B32          62, 58, 59
    R4_S_CBRANCH_SCC0    .tp4_skip_flag_done
    R4_S_MOV_B32         65, R_IMM(1)
.tp4_skip_flag_done:

    ; Fire all 4 F32 AttnGate stores only when legacy FP32 path needs them (s65 == 0)
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp4_skip_legacy_gate
    R4_GLOBAL_STORE_B32  1, 34, 8, 0
    R4_GLOBAL_STORE_B32  1, 35, 8, 128
    R4_GLOBAL_STORE_B32  1, 36, 8, 2048
    R4_GLOBAL_STORE_B32  1, 37, 8, 2176
    R4_GLOBAL_STORE_B32  1, 38, 8, 4096
    R4_GLOBAL_STORE_B32  1, 39, 8, 4224
    R4_GLOBAL_STORE_B32  1, 40, 8, 6144
    R4_GLOBAL_STORE_B32  1, 41, 8, 6272
.tp4_skip_legacy_gate:

    ; Optional ATOM BF16 Gate write (atom_gate_bf16_out != 0)
    ; bf16[M, 32, 64] -> 4096 B/tok, 128 B/head, stride 8 heads = 1024 B
    R4_S_OR_B32          62, 58, 59
    R4_S_CBRANCH_SCC0    .tp4_skip_atom_gate
    R4_S_LSHL_B32        60, 25, R_IMM(5)           ; tok * 32
    R4_S_ADD_CO_U32      60, 60, 26                 ; + w
    R4_S_LSHL_B32        60, 60, R_IMM(7)           ; * 128 B/head
    R4_S_ADD_CO_U32      62, 58, 60
    R4_S_ADD_CO_CI_U32   63, 59, R_IMM(0)
    R4_V_LSHLREV_B32_E32 42, R_IMM(1), 0            ; v42 = lane * 2 (0..62)
    %assign _gi 0
    %rep 4
    G1250_V_CVT_PK_BF16_F32 43, (34 + _gi * 2), (35 + _gi * 2)
    G1250_GLOBAL_STORE_B16  42, 43, 62, (_gi * 1024)
    R4_V_LSHRREV_B32_E32    44, R_IMM(16), 43
    G1250_GLOBAL_STORE_B16  42, 44, 62, (_gi * 1024 + 64)
    %assign _gi _gi + 1
    %endrep
.tp4_skip_atom_gate:

    ; Batched Q0..Q3 RMSNorm partial sums & interleaved DPP stages (exact v15 FP32 order)
    %assign _qi 0
    %rep 4
    R4_V_MUL_F32_E32     (2 + _qi), R_VSRC(24 + _qi * 2), (24 + _qi * 2)
    R4_V_FMAC_F32_E32    (2 + _qi), R_VSRC(25 + _qi * 2), (25 + _qi * 2)
    %assign _qi _qi + 1
    %endrep

    %assign _qi 0
    %rep 4
    R4_V_ADD_F32_DPP     (2 + _qi), (2 + _qi), (2 + _qi), 0x00B1
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_ADD_F32_DPP     (2 + _qi), (2 + _qi), (2 + _qi), 0x004E
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_ADD_F32_DPP     (2 + _qi), (2 + _qi), (2 + _qi), 0x0164
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_ADD_F32_DPP     (2 + _qi), (2 + _qi), (2 + _qi), 0x0168
    %assign _qi _qi + 1
    %endrep

    R4_DS_BPERMUTE_B32   7,  22, 2
    R4_DS_BPERMUTE_B32   8,  22, 3
    R4_DS_BPERMUTE_B32   9,  22, 4
    R4_DS_BPERMUTE_B32   10, 22, 5

    ; Wave-uniform branch: waves 0..3 own K head; waves 4..7 own V head
    R4_S_CMP_LT_U32      26, R_IMM(4)
    R4_S_CBRANCH_SCC0    .tp4_v_prep

    ; --- K wave (w = 0..3): 5th RMSNorm reduction batched behind D1 ---
    R4_V_MUL_F32_E32     6, R_VSRC(32), 32
    R4_V_FMAC_F32_E32    6, R_VSRC(33), 33
    R4_V_ADD_F32_DPP     6, 6, 6, 0x00B1
    R4_V_ADD_F32_DPP     6, 6, 6, 0x004E
    R4_V_ADD_F32_DPP     6, 6, 6, 0x0164
    R4_V_ADD_F32_DPP     6, 6, 6, 0x0168
    R4_DS_BPERMUTE_B32   11, 22, 6
    R4_S_WAIT_DSCNT      0

    ; Finish K0 RMSNorm + optional RoPE -> unscaled post-RMSNorm K in v[32:33]
    R4_V_ADD_F32_E32     6, R_VSRC(6), 11
    R4_V_READFIRSTLANE_B32 32, 6
    R4_V_MOV_B32_E32     6, 32
    R4_V_MUL_F32_LIT     6, 0x3C800000, 6
    R4_V_ADD_F32_LIT     6, 0x3727C5AC, 6
    R4_V_RSQ_F32_E32     6, R_VSRC(6)
    R4_V_MUL_F32_E32     32, R_VSRC(32), 6
    R4_V_MUL_F32_E32     33, R_VSRC(33), 6

    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp4_k_rope_done
    R4_V_MUL_F32_E32     12, R_VSRC(32), 14
    R4_V_MUL_F32_E32     13, R_VSRC(33), 15
    R4_V_SUB_F32_E32     12, R_VSRC(12), 13
    R4_V_MUL_F32_E32     13, R_VSRC(32), 15
    R4_V_FMAC_F32_E32    13, R_VSRC(33), 14
    R4_V_MOV_B32_E32     32, R_VSRC(12)
    R4_V_MOV_B32_E32     33, R_VSRC(13)
.tp4_k_rope_done:

    ; Launch K0 amax DPP + bpermute (overlaps with Q0..Q3 finish)
    R4_V_AND_B32_E32     6, 37, 32
    R4_V_AND_B32_E32     12, 37, 33
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 12
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x00B1
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x004E
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x0164
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x0168
    R4_DS_BPERMUTE_B32   11, 23, 6
    R4_S_BRANCH          .tp4_q_finish

.tp4_v_prep:
    ; --- V wave (w = 4..7): batch V0 amax bpermute with Q0..Q3 behind D1 ---
    R4_V_AND_B32_E32     6, 37, 32
    R4_V_AND_B32_E32     12, 37, 33
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 12
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x00B1
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x004E
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x0164
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x0168
    R4_DS_BPERMUTE_B32   11, 23, 6
    R4_S_WAIT_DSCNT      0

.tp4_q_finish:
    ; Complete Q0..Q3 RMSNorm (exact v15 FP32 sequence)
    %assign _qi 0
    %rep 4
    R4_V_ADD_F32_E32     (2 + _qi), R_VSRC(2 + _qi), (7 + _qi)
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_READFIRSTLANE_B32 (32 + _qi), (2 + _qi)
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_MOV_B32_E32     (2 + _qi), (32 + _qi)
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_MUL_F32_LIT     (2 + _qi), 0x3C800000, (2 + _qi)
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_ADD_F32_LIT     (2 + _qi), 0x3727C5AC, (2 + _qi)
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_RSQ_F32_E32     (2 + _qi), R_VSRC(2 + _qi)
    %assign _qi _qi + 1
    %endrep
    %assign _qi 0
    %rep 4
    R4_V_MUL_F32_E32     (24 + _qi * 2), R_VSRC(24 + _qi * 2), (2 + _qi)
    R4_V_MUL_F32_E32     (25 + _qi * 2), R_VSRC(25 + _qi * 2), (2 + _qi)
    %assign _qi _qi + 1
    %endrep

    ; Apply precomputed RoPE to Q0..Q3 if is_full_attn == 0
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp4_q_rope_done
    %assign _qi 0
    %rep 4
    R4_V_MUL_F32_E32     12, R_VSRC(24 + _qi * 2), 14
    R4_V_MUL_F32_E32     13, R_VSRC(25 + _qi * 2), 15
    R4_V_SUB_F32_E32     12, R_VSRC(12), 13
    R4_V_MUL_F32_E32     13, R_VSRC(24 + _qi * 2), 15
    R4_V_FMAC_F32_E32    13, R_VSRC(25 + _qi * 2), 14
    R4_V_MOV_B32_E32     (24 + _qi * 2), R_VSRC(12)
    R4_V_MOV_B32_E32     (25 + _qi * 2), R_VSRC(13)
    %assign _qi _qi + 1
    %endrep
.tp4_q_rope_done:

    ; Scale Q0..Q3 by qk_scale (always retained for atom_q_fp8); skip dead legacy F32 q_rot stores when s65==1
    %assign _qi 0
    %rep 4
    R4_V_MUL_F32_E32     (24 + _qi * 2), 23, (24 + _qi * 2)
    R4_V_MUL_F32_E32     (25 + _qi * 2), 23, (25 + _qi * 2)
    %assign _qi _qi + 1
    %endrep
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC0    .tp4_skip_legacy_q
    %assign _qi 0
    %rep 4
    R4_GLOBAL_STORE_B32  1, (24 + _qi * 2), 6, (_qi * 2048)
    R4_GLOBAL_STORE_B32  1, (25 + _qi * 2), 6, (_qi * 2048 + 128)
    %assign _qi _qi + 1
    %endrep
.tp4_skip_legacy_q:

    ; Select K vs V pool pointers (K wave drains its overlapped amax bpermute)
    R4_S_CMP_LT_U32      26, R_IMM(4)
    R4_S_CBRANCH_SCC0    .tp4_sel_v
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         33, 26                     ; kv_h = w (0..3)
    R4_S_MOV_B32         42, 10                     ; k_pool
    R4_S_MOV_B32         43, 11
    R4_S_MOV_B32         44, 48                     ; k_scale_pool
    R4_S_MOV_B32         45, 49
    R4_S_BRANCH          .tp4_kv_store
.tp4_sel_v:
    R4_S_SUB_CO_U32      33, 26, R_IMM(4)           ; kv_h = w - 4 (0..3)
    R4_S_MOV_B32         42, 12                     ; v_pool
    R4_S_MOV_B32         43, 13
    R4_S_MOV_B32         44, 50                     ; v_scale_pool
    R4_S_MOV_B32         45, 51

.tp4_kv_store:
    ; Deferred Plasm block-table wait
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     34, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      36, 34
    R4_S_CBRANCH_SCC1    .tp4_after_plasm_kv

    ; 1. Exact v15 Plasm per-(tok,head) FP8 KV + F32 scale store
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(6), 11

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_MUL_F32_E32     5, 39, 4
    R4_V_MOV_B32_E32     6, R_F1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 6            ; v5 = scale
    R4_V_RCP_F32_E32     7, R_VSRC(4)
    R4_V_MUL_F32_E32     7, 38, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 6            ; v7 = inv_scale

    R4_V_MUL_F32_E32     2, R_VSRC(32), 7
    R4_V_MUL_F32_E32     3, R_VSRC(33), 7
    G1250_V_CVT_PK_FP8_F32_LO 4, 2, 3

    ; Canonical decode of the just-packed Plasm FP8 * exact stored F32 scale into v[32:33]:
    ; guarantees 100% bit-identical ATOM KV bytes between cold Stage A3 write and Radix Repack
    G1250_V_CVT_PK_F32_FP8_LO 32, 4
    R4_V_MUL_F32_E32     32, R_VSRC(5), 32
    R4_V_MUL_F32_E32     33, R_VSRC(5), 33

    R4_DS_BPERMUTE_B32   8,  16, 4
    R4_DS_BPERMUTE_B32   9,  17, 4
    R4_DS_BPERMUTE_B32   10, 18, 4
    R4_DS_BPERMUTE_B32   11, 19, 4

    ; Store F32 scale at scale_pool[((phys16 * 4 + kv_h) * 16 + (seq_pos & 15)) * 4]
    R4_S_MUL_I32         34, 36, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(4)
    R4_S_AND_B32         35, 30, R_IMM(15)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_LSHL_B32        34, 34, R_IMM(2)
    R4_S_ADD_CO_U32      44, 44, 34
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp4_sk_sc_st
    R4_GLOBAL_STORE_B32  21, 5, 44, 0
.tp4_sk_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 47

    ; Store Plasm 16-tok FP8 KV (64B across lanes 0..15)
    R4_S_LSHL_B32        34, 36, R_IMM(4)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_MUL_I32         34, 34, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(6)
    R4_S_ADD_CO_U32      42, 42, 34
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    R4_S_WAIT_DSCNT      0
    R4_V_PERM_B32        8,  R_VSRC(9),  R_VSRC(8),  R_VSRC(20)
    R4_V_PERM_B32        10, R_VSRC(11), R_VSRC(10), R_VSRC(20)
    R4_V_PERM_B32        8,  R_VSRC(10), R_VSRC(8),  46

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp4_sk_kv_st
    R4_GLOBAL_STORE_B32  1, 8, 42, 0
.tp4_sk_kv_st:
    R4_S_MOV_B32         S_EXEC_LO, 47

.tp4_after_plasm_kv:
    ; 2. Optional ATOM FP8 Q write (atom_q_fp8_out != 0)
    ;    e4m3[M, 32, 64] -> 2048 B/tok, 64 B/head, stride 8 heads = 512 B
    R4_S_OR_B32          62, 56, 57
    R4_S_CBRANCH_SCC0    .tp4_skip_atom_q
    R4_S_LSHL_B32        60, 25, R_IMM(5)           ; tok * 32
    R4_S_ADD_CO_U32      60, 60, 26                 ; + w
    R4_S_LSHL_B32        60, 60, R_IMM(6)           ; * 64 B/head
    R4_S_ADD_CO_U32      62, 56, 60
    R4_S_ADD_CO_CI_U32   63, 57, R_IMM(0)

    %assign _qi 0
    %rep 4
    G1250_V_CVT_PK_FP8_F32_LO 4, (24 + _qi * 2), (25 + _qi * 2)
    R4_DS_BPERMUTE_B32   8,  16, 4
    R4_DS_BPERMUTE_B32   9,  17, 4
    R4_DS_BPERMUTE_B32   10, 18, 4
    R4_DS_BPERMUTE_B32   11, 19, 4
    R4_S_WAIT_DSCNT      0
    R4_V_PERM_B32        8,  R_VSRC(9),  R_VSRC(8),  R_VSRC(20)
    R4_V_PERM_B32        10, R_VSRC(11), R_VSRC(10), R_VSRC(20)
    R4_V_PERM_B32        8,  R_VSRC(10), R_VSRC(8),  46
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp4_aq_sk_%[_qi]
    R4_GLOBAL_STORE_B32  1, 8, 62, (_qi * 512)
.tp4_aq_sk_%[_qi]:
    R4_S_MOV_B32         S_EXEC_LO, 47
    %assign _qi _qi + 1
    %endrep
.tp4_skip_atom_q:

    ; 3. Optional ATOM 256-token T3b-i Preshuffled FP8 KV write (unit scale 1.0)
    ;    Requires atom_kv_layer_base != 0 && atom_bt_ptr != 0
    R4_S_OR_B32          62, 52, 53
    R4_S_CBRANCH_SCC0    .tp4_done
    R4_S_OR_B32          62, 54, 55
    R4_S_CBRANCH_SCC0    .tp4_done

    ; Lookup phys256 = atom_bt_ptr[req_slot * 4160 + (seq_pos >> 8)]
    R4_S_MOV_B32_LIT     61, 4160                   ; ATOM_MAX_PAGES_REQ = 66560 / 16
    R4_S_MUL_I32         61, 31, 61                 ; req_slot * 4160
    R4_S_LSHR_B32        60, 30, R_IMM(8)           ; logical_page_256 = seq_pos >> 8
    R4_S_ADD_CO_U32      61, 61, 60
    R4_S_LSHL_B32        61, 61, R_IMM(2)           ; * 4 B
    R4_S_ADD_CO_U32      62, 54, 61
    R4_S_ADD_CO_CI_U32   63, 55, R_IMM(0)
    R4_S_LOAD_B32        60, 62, 0                  ; s60 = phys256
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     34, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      60, 34
    R4_S_CBRANCH_SCC1    .tp4_done                  ; opted-out slot (RADIX_NULL)

    ; 64-bit page base: s[62:63] = atom_kv_layer_base + ((u64)phys256 << 17)
    R4_S_LSHL_B32        61, 60, R_IMM(17)          ; lo32
    R4_S_LSHR_B32        64, 60, R_IMM(15)          ; hi32
    R4_S_ADD_CO_U32      62, 52, 61
    R4_S_ADD_CO_CI_U32   63, 53, 64

    ; Add kv_h * 16384 + (j * 4096) where t = seq_pos & 255, j = t >> 6, tau = t & 63
    R4_S_MOV_B32_LIT     61, 255
    R4_S_AND_B32         60, 30, 61                 ; t = seq_pos & 255
    R4_S_LSHL_B32        61, 33, R_IMM(14)          ; kv_h * 16384
    R4_S_LSHR_B32        64, 60, R_IMM(6)           ; j = t >> 6 (0..3)
    R4_S_LSHL_B32        64, 64, R_IMM(12)          ; j * 4096
    R4_S_ADD_CO_U32      61, 61, 64
    R4_S_ADD_CO_U32      62, 62, 61
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)
    R4_S_AND_B32         60, 60, R_IMM(63)          ; tau = t & 63

    ; Convert canonically-decoded Plasm FP8*scale v[32:33] to unit-scale OCP FP8 E4M3FN
    ; (100% bit-identical to k_v16_plasm16_to_atom256_repack.asm)
    G1250_V_CVT_PK_FP8_F32_LO 4, 32, 33

    ; Branch K waves (w < 4) vs V waves (w >= 4)
    R4_S_CMP_LT_U32      26, R_IMM(4)
    R4_S_CBRANCH_SCC0    .tp4_atom_v

    ; --- ATOM K T3b-i write:
    ;     k_off(t, d) = 4096*j + 1024*tt + 16*r + (d>>4)*256 + (d&15) ---
    R4_S_LSHR_B32        61, 60, R_IMM(4)           ; tt = tau >> 4 (0..3)
    R4_S_LSHL_B32        61, 61, R_IMM(10)          ; tt * 1024
    R4_S_AND_B32         64, 60, R_IMM(15)          ; r = tau & 15
    R4_S_LSHL_B32        64, 64, R_IMM(4)           ; r * 16
    R4_S_ADD_CO_U32      61, 61, 64
    R4_S_ADD_CO_U32      62, 62, 61
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)

    ; Repack 64 FP8 bytes into lanes 0..15 (4 bytes/lane: d = 4*l..4*l+3)
    R4_DS_BPERMUTE_B32   8,  16, 4
    R4_DS_BPERMUTE_B32   9,  17, 4
    R4_DS_BPERMUTE_B32   10, 18, 4
    R4_DS_BPERMUTE_B32   11, 19, 4
    ; Overlap per-lane K swizzle offset v42 = ((l >> 2) << 8) + ((l & 3) << 2)
    R4_V_LSHRREV_B32_E32 42, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 42, R_IMM(8), 42
    R4_V_AND_B32_E32     43, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 43, R_IMM(2), 43
    R4_V_ADD_NC_U32_E32  42, R_VSRC(42), 43
    R4_S_WAIT_DSCNT      0

    R4_V_PERM_B32        8,  R_VSRC(9),  R_VSRC(8),  R_VSRC(20)
    R4_V_PERM_B32        10, R_VSRC(11), R_VSRC(10), R_VSRC(20)
    R4_V_PERM_B32        8,  R_VSRC(10), R_VSRC(8),  46

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp4_ak_sk
    R4_GLOBAL_STORE_B32  42, 8, 62, 0
.tp4_ak_sk:
    R4_S_MOV_B32         S_EXEC_LO, 47
    R4_S_BRANCH          .tp4_done

.tp4_atom_v:
    ; --- ATOM V T3b-i write:
    ;     v_off(t, d) = 65536 + 4096*j + 512*c2 + 256*hv + 8*(ch&1) + kk
    ;                 + (d>>4)*1024 + (d&15)*16 ---
    R4_S_MOV_B32_LIT     61, 65536                  ; ATOM_V_OFFSET_B
    R4_S_LSHR_B32        64, 60, R_IMM(5)           ; c2 = tau >> 5 (0..1)
    R4_S_LSHL_B32        64, 64, R_IMM(9)           ; c2 * 512
    R4_S_ADD_CO_U32      61, 61, 64
    R4_S_LSHR_B32        64, 60, R_IMM(4)           ; ch = tau >> 4 (0..3)
    R4_S_AND_B32         64, 64, R_IMM(1)           ; ch & 1
    R4_S_LSHL_B32        64, 64, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      61, 61, 64
    R4_S_AND_B32         64, 60, R_IMM(15)          ; tau & 15
    R4_S_LSHR_B32        64, 64, R_IMM(3)           ; hv = (tau & 15) >> 3 (0..1)
    R4_S_LSHL_B32        64, 64, R_IMM(8)           ; hv * 256
    R4_S_ADD_CO_U32      61, 61, 64
    R4_S_AND_B32         64, 60, R_IMM(7)           ; kk = tau & 7
    R4_S_ADD_CO_U32      61, 61, 64
    R4_S_ADD_CO_U32      62, 62, 61
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)

    ; Per-lane V swizzle offset for d0 = lane (0..31):
    ;   v42 = ((lane >> 4) << 10) + ((lane & 15) << 4)
    ;   d1 = lane + 32 is at v42 + 2048
    R4_V_LSHRREV_B32_E32 42, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 42, R_IMM(10), 42
    R4_V_AND_B32_E32     43, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 43, R_IMM(4), 43
    R4_V_ADD_NC_U32_E32  42, R_VSRC(42), 43
    R4_V_LSHRREV_B32_E32 5, R_IMM(8), 4             ; v5 lo8 = fp8(d = lane + 32)

    G1250_GLOBAL_STORE_B8 42, 4, 62, 0
    G1250_GLOBAL_STORE_B8 42, 5, 62, 2048

.tp4_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ========================================================================
    ; GENERIC FALLBACK PATH: identical to k_cb_qkvg_rope_paged_kv_fp8.asm
    ; ========================================================================
.generic_entry:
    R4_S_LSHL_B32        28, 20, R_IMM(1)
    R4_S_ADD_CO_U32      28, 19, 28
    R4_S_ADD_CO_U32      29, 19, 20

    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        34, 30, R_IMM(4)
    R4_S_MUL_I32         35, 31, 22
    R4_S_ADD_CO_U32      35, 35, 34
    R4_S_LSHL_B32        35, 35, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 35
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        36, 16, 0

    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gen_no_rope_pre
    R4_V_CVT_F32_U32_E32 12, R_VSRC(0)
    R4_V_MUL_F32_LIT     12, 0xBF1773DA, 12
    R4_V_EXP_F32_E32     12, R_VSRC(12)
    R4_V_CVT_F32_U32_E32 13, 30
    R4_V_MUL_F32_E32     13, R_VSRC(13), 12
    R4_V_MUL_F32_E32     13, R_INV2PI, 13
    R4_V_COS_F32_E32     14, R_VSRC(13)
    R4_V_SIN_F32_E32     15, R_VSRC(13)
.gen_no_rope_pre:

    R4_V_AND_B32_E32     16, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(4), 16
    R4_V_ADD_NC_U32_E32  17, R_IMM(4), 16
    R4_V_ADD_NC_U32_E32  18, R_IMM(8), 16
    R4_V_ADD_NC_U32_E32  19, R_IMM(12), 16

    R4_V_CMP_LT_U32_E32  R_IMM(7), 0
    R4_V_MOV_B32_LIT     20, 0x00000400
    R4_V_MOV_B32_LIT     12, 0x00000501
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 12
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_S_WAIT_KMCNT      0

.gen_head_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .gen_head_do
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.gen_head_do:
    R4_S_LSHL_B32        27, 26, R_IMM(8)
    R4_S_ADD_CO_U32      40, 4, 27
    R4_S_ADD_CO_CI_U32   41, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   2, 1, 40, 0
    R4_GLOBAL_LOAD_B32   3, 1, 40, 128
    R4_S_WAIT_LOADCNT    0

    R4_S_CMP_GE_U32      26, 28
    R4_S_CBRANCH_SCC0    .gen_not_gate

    R4_S_SUB_CO_U32      33, 26, 28
    R4_S_LSHL_B32        33, 33, R_IMM(8)
    R4_S_ADD_CO_U32      42, 8, 33
    R4_S_ADD_CO_CI_U32   43, 9, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 42, 0
    R4_GLOBAL_STORE_B32  1, 3, 42, 128
    R4_S_BRANCH          .gen_head_next

.gen_not_gate:
    R4_S_CMP_GE_U32      26, 29
    R4_S_CBRANCH_SCC1    .gen_store_v

    R4_V_MUL_F32_E32     4, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    4, R_VSRC(3), 3
    R4_WAVE32_SUM_F32    4, 5
    R4_V_READFIRSTLANE_B32 32, 4
    R4_V_MOV_B32_E32     4, 32
    R4_V_MUL_F32_LIT     4, 0x3C800000, 4
    R4_V_ADD_F32_LIT     4, 0x3727C5AC, 4
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4

    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gen_rope_done

    R4_V_MUL_F32_E32     8, R_VSRC(2), 14
    R4_V_MUL_F32_E32     9, R_VSRC(3), 15
    R4_V_SUB_F32_E32     8, R_VSRC(8), 9

    R4_V_MUL_F32_E32     9, R_VSRC(2), 15
    R4_V_FMAC_F32_E32    9, R_VSRC(3), 14

    R4_V_MOV_B32_E32     2, R_VSRC(8)
    R4_V_MOV_B32_E32     3, R_VSRC(9)

.gen_rope_done:
    R4_S_CMP_LT_U32      26, 19
    R4_S_CBRANCH_SCC0    .gen_store_k

    R4_V_MUL_F32_E32     2, 23, 2
    R4_V_MUL_F32_E32     3, 23, 3
    R4_S_LSHL_B32        33, 26, R_IMM(8)
    R4_S_ADD_CO_U32      42, 6, 33
    R4_S_ADD_CO_CI_U32   43, 7, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 42, 0
    R4_GLOBAL_STORE_B32  1, 3, 42, 128
    R4_S_BRANCH          .gen_head_next

.gen_store_k:
    R4_S_SUB_CO_U32      33, 26, 19
    R4_S_MOV_B32         42, 10
    R4_S_MOV_B32         43, 11
    R4_S_MOV_B32         44, 48
    R4_S_MOV_B32         45, 49
    R4_S_BRANCH          .gen_store_kv

.gen_store_v:
    R4_S_SUB_CO_U32      33, 26, 29
    R4_S_MOV_B32         42, 12
    R4_S_MOV_B32         43, 13
    R4_S_MOV_B32         44, 50
    R4_S_MOV_B32         45, 51

.gen_store_kv:
    R4_S_MOV_B32_LIT     34, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      36, 34
    R4_S_CBRANCH_SCC1    .gen_head_next

    R4_V_AND_B32_E32     4, 37, 2
    R4_V_AND_B32_E32     5, 37, 3
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 5

    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     5, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 6
    %assign _xor _xor >> 1
    %endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_MUL_F32_E32     5, 39, 4
    R4_V_MOV_B32_E32     6, R_F1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 6
    R4_V_RCP_F32_E32     7, R_VSRC(4)
    R4_V_MUL_F32_E32     7, 38, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 6

    R4_S_MUL_I32         34, 36, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(4)
    R4_S_AND_B32         35, 30, R_IMM(15)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_LSHL_B32        34, 34, R_IMM(2)
    R4_S_ADD_CO_U32      44, 44, 34
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .gen_sk_sc_st
    R4_GLOBAL_STORE_B32  21, 5, 44, 0
.gen_sk_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 47

    R4_S_LSHL_B32        34, 36, R_IMM(4)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_MUL_I32         34, 34, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(6)
    R4_S_ADD_CO_U32      42, 42, 34
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    R4_V_MUL_F32_E32     2, R_VSRC(2), 7
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7
    G1250_V_CVT_PK_FP8_F32_LO 4, 2, 3

    R4_DS_BPERMUTE_B32   8,  16, 4
    R4_DS_BPERMUTE_B32   9,  17, 4
    R4_DS_BPERMUTE_B32   10, 18, 4
    R4_DS_BPERMUTE_B32   11, 19, 4
    R4_S_WAIT_DSCNT      0

    R4_V_PERM_B32        8,  R_VSRC(9),  R_VSRC(8),  R_VSRC(20)
    R4_V_PERM_B32        10, R_VSRC(11), R_VSRC(10), R_VSRC(20)
    R4_V_PERM_B32        8,  R_VSRC(10), R_VSRC(8),  46

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .gen_sk_kv_st
    R4_GLOBAL_STORE_B32  1, 8, 42, 0
.gen_sk_kv_st:
    R4_S_MOV_B32         S_EXEC_LO, 47

.gen_head_next:
    R4_S_ADD_CO_U32      26, 26, R_IMM(8)
    R4_S_BRANCH          .gen_head_lp
