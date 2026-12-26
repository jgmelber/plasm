; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_qkvg_rope_paged_kv_fp8.asm
; Single-Dispatch Ragged Continuous-Batching QKVG Split + Per-Head QK-Norm
; + Per-Token RoPE/NoPE + Direct Per-(Token,Head) OCP FP8 E4M3 Paged KV Pool
; Scatter + Companion F32 Scale Table!
;
; Optimized TP4 fast path (n_q == 32, n_kv == 4 -> 72 heads / 8 waves = 9 heads/wave):
;   - Hoists all 9 head loads (18 global_load_b32) into v[24..41] behind ONE
;     s_wait_loadcnt 0 (V9 -> V1), overlapped with tok_meta, block_table, RoPE
;     cos/sin, and repack address setup!
;   - Moves block-table scalar load wait (s_wait_kmcnt 0) to first KV use
;     (fully overlapped behind V1 + Gate stores + Q RMSNorm/RoPE/stores).
;   - Batches 4 Q (+ 1 K on waves 0..3, or + 1 V amax on waves 4..7) wave
;     reductions behind ONE s_wait_dscnt 0, uses DPP for KV amax (5 DS waits ->
;     1 DS wait, overlapped on K wave with Q RoPE/stores; batched with Q on V
;     wave), and overlaps FP8 repack bpermutes with scale store + KV addr math!
;   - Preserves bit-for-bit identical FP32/FP8 arithmetic & generic fallback
;     for all non-(32,4) shapes (including TP8 n_q=16, n_kv=2).
;
; Kernarg (96B, 16B aligned):
; +0x00: u64 qkvg_in (f32[M, 2*n_q + 2*n_kv, 64])
; +0x08: u64 q_out (f32[M, n_q, 64])
; +0x10: u64 attn_gate_out (f32[M, n_q, 64])
; +0x18: u64 k_pool (e4m3[N_pages, 16, n_kv, 64], 64B/head)
; +0x20: u64 v_pool (e4m3[N_pages, 16, n_kv, 64], 64B/head)
; +0x28: u64 tok_meta_ptr (u64[M]: lo32 = seq_pos, hi32 = req_slot)
; +0x30: u64 block_table_ptr (u32[MAX_REQS, max_pages_req])
; +0x38: u32 M (1..2048)
; +0x3C: u32 n_q (32 in TP4, 16 in TP8)
; +0x40: u32 n_kv (4 in TP4, 2 in TP8)
; +0x44: u32 is_full_attn (0 = SWA + RoPE, 1 = Full + NoPE)
; +0x48: u32 max_pages_req (block_table row stride)
; +0x4C: f32 qk_scale (0x40AF230E = 5.4730065f)
; +0x50: u64 k_scale_pool (f32[N_pages, n_kv, 16])
; +0x58: u64 v_scale_pool (f32[N_pages, n_kv, 16])
; +0x60: u32 split_k (0 or 1 = single-slice; >1 = fused Split-K F32 reduction in TP4 fast path)
; +0x64..+0x6F: u32 _pad[3]
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 0, vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_max_num_f32_dpp vdst, vsrc0, vsrc1, dpp_ctrl16 (VOP2 op=0x16 -> 0x2C, src0=0xFA)
; Verified via llvm-mc --triple=amdgcn --mcpu=gfx1250 --show-encoding
%macro G1250_V_MAX_NUM_F32_DPP 4    ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 112, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         25, S_TTMP9                ; s25 = tok (0..M-1)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 1                    ; s26 = wave_id (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane (0..31)

    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=qkvg, s[6:7]=q_out, s[8:9]=gate_out, s[10:11]=k_pool
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=v_pool, s[14:15]=tok_meta, s[16:17]=block_table, s18=M, s19=n_q
    R4_S_LOAD_B128       20, 0, 64                  ; s20=n_kv, s21=is_full, s22=max_pages_req, s23=qk_scale
    R4_S_LOAD_B128       48, 0, 80                  ; s[48:49]=k_scale_pool, s[50:51]=v_scale_pool
    R4_S_LOAD_B32        52, 0, 96                  ; s52=split_k (0/1=single-slice, >1=fused Split-K)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      25, 18
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Issue tok_meta[tok] load immediately so it overlaps with base-ptr & constant prep!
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
    ;   h0..h3 (w + 0,8,16,24)  -> 4 Q heads  in v[24..31]
    ;   h4     (w + 32)         -> 1 K (w<4) or V (w>=4) head in v[32..33]
    ;   h5..h8 (w + 40,48,56,64)-> 4 Gate heads in v[34..41]
    ; ========================================================================
    R4_S_LSHL_B32        27, 26, R_IMM(8)           ; wave_id * 256
    R4_S_ADD_CO_U32      40, 4, 27
    R4_S_ADD_CO_CI_U32   41, 5, R_IMM(0)            ; s[40:41] = qkvg_in + (tok*72 + w)*256
    R4_S_ADD_CO_U32      6, 6, 27
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7]   = q_out + (tok*32 + w)*256
    R4_S_ADD_CO_U32      8, 8, 27
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9]   = gate_out + (tok*32 + w)*256

    ; Hoist ALL 9 head pairs (18 global_load_b32) BEFORE tok_meta/RoPE/any load wait!
    %assign _hi 0
    %rep 9
    R4_GLOBAL_LOAD_B32   (24 + _hi * 2),     1, 40, (_hi * 2048)
    R4_GLOBAL_LOAD_B32   (24 + _hi * 2 + 1), 1, 40, (_hi * 2048 + 128)
    %assign _hi _hi + 1
    %endrep

    ; Wait for tok_meta (s30=seq_pos, s31=req_slot) and immediately issue block_table load
    ; WITHOUT waiting on kmcnt — defer phys_page wait to first KV use!
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        34, 30, R_IMM(4)           ; logical_page
    R4_S_MUL_I32         35, 31, 22                 ; req_slot * max_pages_req
    R4_S_ADD_CO_U32      35, 35, 34
    R4_S_LSHL_B32        35, 35, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 35
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        36, 16, 0                  ; s36 = phys_page (in flight until KV store!)

    ; Precompute bpermute addresses & constants under vector + block_table load latency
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

    ; Precompute RoPE cos (v14) & sin (v15) ONCE if is_full_attn == 0 (still under V1!)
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

    ; Single vector load wait for ALL 9 heads (slice 0)!
    R4_S_WAIT_LOADCNT    0

    ; Fused Split-K F32 reduction (bit-exact sequential s = 1..split_k-1)
    R4_S_CMP_GE_U32      52, R_IMM(2)
    R4_S_CBRANCH_SCC0    .tp4_sk_done
    R4_S_MOV_B32_LIT     53, 18432                  ; 72 * 256 bytes/tok
    R4_S_MUL_I32         53, 18, 53                 ; s53 = M * 18432 (slice stride bytes)
    R4_S_MOV_B32         54, R_IMM(1)               ; s = 1
.tp4_sk_lp:
    R4_S_ADD_CO_U32      40, 40, 53
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    %assign _hi 0
    %rep 9
    R4_GLOBAL_LOAD_B32   (42 + _hi * 2),     1, 40, (_hi * 2048)
    R4_GLOBAL_LOAD_B32   (42 + _hi * 2 + 1), 1, 40, (_hi * 2048 + 128)
    %assign _hi _hi + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _hi 0
    %rep 18
    R4_V_ADD_F32_E32     (24 + _hi), R_VSRC(24 + _hi), (42 + _hi)
    %assign _hi _hi + 1
    %endrep
    R4_S_ADD_CO_U32      54, 54, R_IMM(1)
    R4_S_CMP_LT_U32      54, 52
    R4_S_CBRANCH_SCC1    .tp4_sk_lp
.tp4_sk_done:

    ; Fire all 4 AttnGate stores immediately (h5..h8 -> v[34..41], zero math!)
    R4_GLOBAL_STORE_B32  1, 34, 8, 0
    R4_GLOBAL_STORE_B32  1, 35, 8, 128
    R4_GLOBAL_STORE_B32  1, 36, 8, 2048
    R4_GLOBAL_STORE_B32  1, 37, 8, 2176
    R4_GLOBAL_STORE_B32  1, 38, 8, 4096
    R4_GLOBAL_STORE_B32  1, 39, 8, 4224
    R4_GLOBAL_STORE_B32  1, 40, 8, 6144
    R4_GLOBAL_STORE_B32  1, 41, 8, 6272

    ; Batched Q0..Q3 RMSNorm partial sums & interleaved DPP stages (exact per-head FP32 order)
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

    ; Wave-uniform branch: waves 0..3 own K head (batch 5th RMSNorm bperm);
    ; waves 4..7 own V head (batch V amax bperm with Q0..Q3!).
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
    R4_S_WAIT_DSCNT      0                          ; D1: drains Q0..Q3 + K0 sums

    ; Finish K0 RMSNorm + RoPE now so K0 amax bpermute overlaps with Q0..Q3 finish!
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

    ; Launch K0 amax DPP + bpermute (in flight while Q0..Q3 finish!)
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
    ; --- V wave (w = 4..7): batch V0 amax bpermute with Q0..Q3 behind D1! ---
    R4_V_AND_B32_E32     6, 37, 32
    R4_V_AND_B32_E32     12, 37, 33
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 12
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x00B1
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x004E
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x0164
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x0168
    R4_DS_BPERMUTE_B32   11, 23, 6
    R4_S_WAIT_DSCNT      0                          ; D1: drains Q0..Q3 sums + V0 amax

.tp4_q_finish:
    ; Complete Q0..Q3 RMSNorm (pipelined across 4 heads; exact per-head FP32 sequence)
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

    ; Scale Q0..Q3 by qk_scale and store F32 -> q_out
    %assign _qi 0
    %rep 4
    R4_V_MUL_F32_E32     (24 + _qi * 2), 23, (24 + _qi * 2)
    R4_V_MUL_F32_E32     (25 + _qi * 2), 23, (25 + _qi * 2)
    R4_GLOBAL_STORE_B32  1, (24 + _qi * 2), 6, (_qi * 2048)
    R4_GLOBAL_STORE_B32  1, (25 + _qi * 2), 6, (_qi * 2048 + 128)
    %assign _qi _qi + 1
    %endrep

    ; Select K vs V pool pointers (K wave drains its overlapped amax bpermute here)
    R4_S_CMP_LT_U32      26, R_IMM(4)
    R4_S_CBRANCH_SCC0    .tp4_sel_v
    R4_S_WAIT_DSCNT      0                          ; D2 (K wave only; overlapped with Q0..Q3!)
    R4_S_MOV_B32         33, 26                     ; kv_h = w
    R4_S_MOV_B32         42, 10                     ; k_pool
    R4_S_MOV_B32         43, 11
    R4_S_MOV_B32         44, 48                     ; k_scale_pool
    R4_S_MOV_B32         45, 49
    R4_S_BRANCH          .tp4_kv_store
.tp4_sel_v:
    R4_S_SUB_CO_U32      33, 26, R_IMM(4)           ; kv_h = w - 4
    R4_S_MOV_B32         42, 12                     ; v_pool
    R4_S_MOV_B32         43, 13
    R4_S_MOV_B32         44, 50                     ; v_scale_pool
    R4_S_MOV_B32         45, 51

.tp4_kv_store:
    ; Deferred block-table scalar wait at FIRST KV use!
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     34, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      36, 34
    R4_S_CBRANCH_SCC1    .tp4_done

    ; Finish global amax across all 32 lanes
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(6), 11

    ; scale = (amax == 0) ? 1.0f : amax / 440.0f
    ; inv_scale = (amax == 0) ? 1.0f : 440.0f / amax
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_MUL_F32_E32     5, 39, 4
    R4_V_MOV_B32_E32     6, R_F1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 6            ; v5 = scale
    R4_V_RCP_F32_E32     7, R_VSRC(4)
    R4_V_MUL_F32_E32     7, 38, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 6            ; v7 = inv_scale

    ; Scale, HW OCP FP8 E4M3 convert, and launch 4 repack bpermutes EARLY
    ; so they overlap with scale-store + KV address math!
    R4_V_MUL_F32_E32     2, R_VSRC(32), 7
    R4_V_MUL_F32_E32     3, R_VSRC(33), 7
    G1250_V_CVT_PK_FP8_F32_LO 4, 2, 3

    R4_DS_BPERMUTE_B32   8,  16, 4
    R4_DS_BPERMUTE_B32   9,  17, 4
    R4_DS_BPERMUTE_B32   10, 18, 4
    R4_DS_BPERMUTE_B32   11, 19, 4

    ; Store F32 scale at scale_pool[((phys_page * n_kv + kv_h) * 16 + (seq_pos & 15)) * 4]
    R4_S_MUL_I32         34, 36, 20                 ; phys_page * n_kv
    R4_S_ADD_CO_U32      34, 34, 33                 ; + kv_h
    R4_S_LSHL_B32        34, 34, R_IMM(4)           ; * 16
    R4_S_AND_B32         35, 30, R_IMM(15)          ; seq_pos & 15
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_LSHL_B32        34, 34, R_IMM(2)           ; * 4
    R4_S_ADD_CO_U32      44, 44, 34
    R4_S_ADD_CO_CI_U32   45, 45, R_IMM(0)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp4_sk_sc_st
    R4_GLOBAL_STORE_B32  21, 5, 44, 0
.tp4_sk_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 47

    ; dst FP8 KV byte offset = (((phys_page << 4) + (seq_pos & 15)) * n_kv + kv_h) * 64
    R4_S_LSHL_B32        34, 36, R_IMM(4)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_MUL_I32         34, 34, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(6)
    R4_S_ADD_CO_U32      42, 42, 34
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    ; Drain 4 repack bpermutes, pack 64B across lanes 0..15, store!
    R4_S_WAIT_DSCNT      0                          ; D3 (K) / D2 (V)
    R4_V_PERM_B32        8,  R_VSRC(9),  R_VSRC(8),  R_VSRC(20)
    R4_V_PERM_B32        10, R_VSRC(11), R_VSRC(10), R_VSRC(20)
    R4_V_PERM_B32        8,  R_VSRC(10), R_VSRC(8),  46

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0               ; lanes 0..15 only (64B)
    R4_S_AND_SAVEEXEC_B32 47, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .tp4_sk_kv_st
    R4_GLOBAL_STORE_B32  1, 8, 42, 0
.tp4_sk_kv_st:
    R4_S_MOV_B32         S_EXEC_LO, 47

.tp4_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ========================================================================
    ; GENERIC FALLBACK PATH: arbitrary (n_q, n_kv), e.g. TP8 (n_q=16, n_kv=2)
    ; ========================================================================
.generic_entry:
    ; Precompute head threshold constants:
    ; s28 = n_q + 2*n_kv (AttnGate start)
    ; s29 = n_q + n_kv (V start)
    R4_S_LSHL_B32        28, 20, R_IMM(1)
    R4_S_ADD_CO_U32      28, 19, 28
    R4_S_ADD_CO_U32      29, 19, 20

    ; Wait for tok_meta[tok] (already issued in prologue)
    R4_S_WAIT_KMCNT      0

    ; Precompute phys_page ONCE -> s36 (0xFFFFFFFF if RADIX_NULL)
    R4_S_LSHR_B32        34, 30, R_IMM(4)           ; logical_page
    R4_S_MUL_I32         35, 31, 22                 ; req_slot * max_pages_req
    R4_S_ADD_CO_U32      35, 35, 34
    R4_S_LSHL_B32        35, 35, R_IMM(2)
    R4_S_ADD_CO_U32      16, 16, 35
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        36, 16, 0                  ; s36 = phys_page

    ; Precompute RoPE cos (v14) & sin (v15) ONCE if is_full_attn == 0
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gen_no_rope_pre
    R4_V_CVT_F32_U32_E32 12, R_VSRC(0)
    R4_V_MUL_F32_LIT     12, 0xBF1773DA, 12         ; -log2(500000)/32
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; inv_freq
    R4_V_CVT_F32_U32_E32 13, 30                     ; (float)seq_pos
    R4_V_MUL_F32_E32     13, R_VSRC(13), 12
    R4_V_MUL_F32_E32     13, R_INV2PI, 13
    R4_V_COS_F32_E32     14, R_VSRC(13)             ; v14 = cos
    R4_V_SIN_F32_E32     15, R_VSRC(13)             ; v15 = sin
.gen_no_rope_pre:

    ; Precompute bpermute addresses for 64B FP8 repack (lanes 0..15)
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

    ; Loop head_idx = s26 (wave_id, wave_id+8, ...) while head_idx < total_heads (s24)
.gen_head_lp:
    R4_S_CMP_LT_U32      26, 24
    R4_S_CBRANCH_SCC1    .gen_head_do
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.gen_head_do:
    ; Load (x0, x1) from qkvg_in + head_idx * 256
    R4_S_LSHL_B32        27, 26, R_IMM(8)
    R4_S_ADD_CO_U32      40, 4, 27
    R4_S_ADD_CO_CI_U32   41, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B32   2, 1, 40, 0
    R4_GLOBAL_LOAD_B32   3, 1, 40, 128
    R4_S_WAIT_LOADCNT    0

    ; Check if AttnGate head: head_idx >= s28 (n_q + 2*n_kv)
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
    ; Check if V head: head_idx >= s29 (n_q + n_kv)
    R4_S_CMP_GE_U32      26, 29
    R4_S_CBRANCH_SCC1    .gen_store_v

    ; Q or K head: per-head weightless RMSNorm (head_dim=64, eps=1e-5)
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

    ; Apply precomputed RoPE (v14=cos, v15=sin) if is_full_attn == 0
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
    ; Dispatch Q vs K
    R4_S_CMP_LT_U32      26, 19
    R4_S_CBRANCH_SCC0    .gen_store_k

    ; Q head: scale by qk_scale & store F32 -> q_out[head_idx * 256]
    R4_V_MUL_F32_E32     2, 23, 2
    R4_V_MUL_F32_E32     3, 23, 3
    R4_S_LSHL_B32        33, 26, R_IMM(8)
    R4_S_ADD_CO_U32      42, 6, 33
    R4_S_ADD_CO_CI_U32   43, 7, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 42, 0
    R4_GLOBAL_STORE_B32  1, 3, 42, 128
    R4_S_BRANCH          .gen_head_next

.gen_store_k:
    R4_S_SUB_CO_U32      33, 26, 19                 ; kv_h
    R4_S_MOV_B32         42, 10                     ; k_pool
    R4_S_MOV_B32         43, 11
    R4_S_MOV_B32         44, 48                     ; k_scale_pool
    R4_S_MOV_B32         45, 49
    R4_S_BRANCH          .gen_store_kv

.gen_store_v:
    R4_S_SUB_CO_U32      33, 26, 29                 ; kv_h
    R4_S_MOV_B32         42, 12                     ; v_pool
    R4_S_MOV_B32         43, 13
    R4_S_MOV_B32         44, 50                     ; v_scale_pool
    R4_S_MOV_B32         45, 51

.gen_store_kv:
    ; Guard RADIX_NULL
    R4_S_MOV_B32_LIT     34, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      36, 34
    R4_S_CBRANCH_SCC1    .gen_head_next

    ; 1. Per-(token, kv_head) amax across 64 dims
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

    ; 2. scale & inv_scale
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_MUL_F32_E32     5, 39, 4
    R4_V_MOV_B32_E32     6, R_F1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 6
    R4_V_RCP_F32_E32     7, R_VSRC(4)
    R4_V_MUL_F32_E32     7, 38, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 6

    ; 3. Store F32 scale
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

    ; 4. dst FP8 KV byte offset
    R4_S_LSHL_B32        34, 36, R_IMM(4)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_MUL_I32         34, 34, 20
    R4_S_ADD_CO_U32      34, 34, 33
    R4_S_LSHL_B32        34, 34, R_IMM(6)
    R4_S_ADD_CO_U32      42, 42, 34
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)

    ; 5. Scale & HW OCP FP8 E4M3 convert
    R4_V_MUL_F32_E32     2, R_VSRC(2), 7
    R4_V_MUL_F32_E32     3, R_VSRC(3), 7
    G1250_V_CVT_PK_FP8_F32_LO 4, 2, 3

    ; 6. Repack 64 FP8 bytes across lanes 0..15 -> 1 coalesced 64B GLOBAL_STORE_B32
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
