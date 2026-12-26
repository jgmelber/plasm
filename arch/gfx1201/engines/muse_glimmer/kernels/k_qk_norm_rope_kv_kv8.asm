; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; muse_glimmer/kernels/k_qk_norm_rope_kv_kv8.asm
; Per-head QK-RMSNorm (HD=128, eps=1e-5) + conditional NORM RoPE (SWA only)
; + Continuous-Batching Multi-Slot Sushi 8.5-bit Affine KV Cache Store.
;
; Sushi 8.5-bit affine KV layout (bits=8, group_size=64, 2 KV heads, HD=128):
;   Per slot of n_pos positions (slot_bytes = n_pos * 272):
;     - q_u8  region: [0 .. n_pos*256 - 1], stride 256 B/pos, 128 B/head
;     - sb_f16 region: [n_pos*256 .. n_pos*272 - 1], stride 16 B/pos, 8 B/head
;       {f16 scale_g0, f16 bias_g0, f16 scale_g1, f16 bias_g1}
;   Exact per-group math (64 elements):
;     mn = min(x), mx = max(x), scale = (mx - mn) / 255.0f
;     bias_f16 = f16(mn), scale_f16 = f16(scale)
;     mn_q = f32(bias_f16), s_q = f32(scale_f16)
;     inv_s = (s_q > 0) ? 1.0f / s_q : 0.0f
;     q_u8 = clamp(rndne((x - mn_q) * inv_s), 0, 255)
;
; 1 Wave32 (32 lanes, 0 LDS, 0 barriers.) per (row, h):
;   - 64-bit safe slot addressing (supports up to 1M+ context per slot)
;   - 100% batch-invariant & 100% mechanically translatable to gfx1151.
;
; Kernarg (64B, identical ABI to k_qk_norm_rope_kv.asm):
;   +0x00: u64 qkvg         (float[B, 8704], stride 34816 B)
;   +0x08: u64 K_cache      (kv8[MAX_SLOTS, slot_bytes])
;   +0x10: u64 V_cache      (kv8[MAX_SLOTS, slot_bytes])
;   +0x18: u64 q_norm       (float[128])
;   +0x20: u64 k_norm       (float[128])
;   +0x28: u64 rope_freq    (float[64] = 500000^(-2i/128) / (2*pi))
;   +0x30: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x38: u32 is_swa       (1 = RoPE & cache_slot = pos & 4095; 0 = NoPE & linear)
;   +0x3C: u32 slot_bytes   (n_pos * 272: MG_SWA_SLOT_BYTES_KV8 or MG_FULL_SLOT_BYTES_KV8)
; Launch: block_x = 32, grid_x = B * 64 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "mg_tp.inc"

%macro R4_S_MUL_HI_U32 3
    dd (0x96800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_CVT_U32_F32_E32 2
    dd (0x7E000E00 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

%macro R4_V_MIN_NUM_F32_DPP 4
    dd (0x2A0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_MAX_NUM_F32_DPP 4
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; Quantize 64-element group (xa, xb across 32 lanes) -> packed 4-byte dword in v_dw (lanes 0..15)
; and packed {f16 scale, f16 bias} in v_sb (all lanes).
; Uses v3=(lane^16)*4, v24=(lane&15)*8, v25=(lane&15)*8+4, s27=0xFFFF, s28=255.0f.
; Clobbers v16..v23.
%macro QUANT_GRP64_KV8 4            ; xa, xb, v_dw_out, v_sb_out
    R4_V_MIN_NUM_F32_E32 16, R_VSRC(%1), %2
    R4_V_MAX_NUM_F32_E32 17, R_VSRC(%1), %2

    R4_V_MIN_NUM_F32_DPP 16, 16, 16, 0x00B1
    R4_V_MIN_NUM_F32_DPP 16, 16, 16, 0x004E
    R4_V_MIN_NUM_F32_DPP 16, 16, 16, 0x0164
    R4_V_MIN_NUM_F32_DPP 16, 16, 16, 0x0168
    R4_DS_BPERMUTE_B32   18, 3, 16

    R4_V_MAX_NUM_F32_DPP 17, 17, 17, 0x00B1
    R4_V_MAX_NUM_F32_DPP 17, 17, 17, 0x004E
    R4_V_MAX_NUM_F32_DPP 17, 17, 17, 0x0164
    R4_V_MAX_NUM_F32_DPP 17, 17, 17, 0x0168
    R4_DS_BPERMUTE_B32   19, 3, 17
    R4_S_WAIT_DSCNT      0

    R4_V_MIN_NUM_F32_E32 16, R_VSRC(16), 18         ; v16 = mn
    R4_V_MAX_NUM_F32_E32 17, R_VSRC(17), 19         ; v17 = mx

    R4_V_SUB_F32_E32     18, R_VSRC(17), 16         ; mx - mn
    R4_V_MUL_F32_LIT     18, 0x3B808081, 18         ; (mx - mn) / 255.0f

    R4_V_CVT_F16_F32_E32 19, R_VSRC(18)             ; scale_f16 (lo16)
    R4_V_CVT_F16_F32_E32 20, R_VSRC(16)             ; bias_f16 (lo16)
    R4_V_CVT_F32_F16_E32 18, R_VSRC(19)             ; v18 = s_q = f32(scale_f16)
    R4_V_CVT_F32_F16_E32 16, R_VSRC(20)             ; v16 = mn_q = f32(bias_f16)

    ; Pack {f16 scale (lo16), f16 bias (hi16)} -> v_sb_out
    R4_V_AND_B32_E32     19, 27, 19
    R4_V_LSHLREV_B32_E32 20, R_IMM(16), 20
    R4_V_OR_B32_E32      %4, R_VSRC(19), 20

    ; inv_s = (s_q > 0) ? 1.0f / s_q : 0.0f -> v19
    R4_V_RCP_F32_E32     19, R_VSRC(18)
    R4_V_CMP_LT_F32_E32  R_IMM(0), 18
    R4_V_CNDMASK_B32_E32 19, R_IMM(0), 19

    ; qa = clamp(rndne((xa - mn_q) * inv_s), 0, 255)
    R4_V_SUB_F32_E32     20, R_VSRC(%1), 16
    R4_V_MUL_F32_E32     20, R_VSRC(20), 19
    R4_V_RNDNE_F32_E32   20, R_VSRC(20)
    R4_V_MAX_NUM_F32_E32 20, R_IMM(0), 20
    R4_V_MIN_NUM_F32_E32 20, 28, 20
    R4_V_CVT_U32_F32_E32 21, R_VSRC(20)

    ; qb = clamp(rndne((xb - mn_q) * inv_s), 0, 255)
    R4_V_SUB_F32_E32     20, R_VSRC(%2), 16
    R4_V_MUL_F32_E32     20, R_VSRC(20), 19
    R4_V_RNDNE_F32_E32   20, R_VSRC(20)
    R4_V_MAX_NUM_F32_E32 20, R_IMM(0), 20
    R4_V_MIN_NUM_F32_E32 20, 28, 20
    R4_V_CVT_U32_F32_E32 22, R_VSRC(20)

    R4_V_LSHLREV_B32_E32 22, R_IMM(8), 22
    R4_V_OR_B32_E32      21, R_VSRC(21), 22         ; u16 pair [qb, qa]

    ; Pack lanes 2*l and 2*l+1 into 32-bit dword in lanes 0..15
    R4_DS_BPERMUTE_B32   22, 24, 21
    R4_DS_BPERMUTE_B32   23, 25, 21
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 23, R_IMM(16), 23
    R4_V_OR_B32_E32      %3, R_VSRC(22), 23
%endmacro

RDNA4_KERNEL_DESC 256, 64, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LSHR_B32        24, 2, R_IMM(MG_L_QKR_SH)  ; s24 = row = tgid >> 6
    R4_S_AND_B32         2, 2, R_IMM((1 << MG_L_QKR_SH) - 1) ; s2 = h = tgid & 63
    R4_S_CMP_LT_U32      2, R_IMM(MG_LNQ + MG_LNKV)
    R4_S_CBRANCH_SCC1    .h_ok
    R4_S_ENDPGM
.h_ok:
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=qkvg, s[6:7]=Kc, s[8:9]=Vc, s[10:11]=q_norm
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=k_norm, s[14:15]=rope_freq, s[16:17]=row_meta, s18=is_swa, s19=slot_bytes
    R4_S_WAIT_KMCNT      0

    ; Load {cur_pos (s20), slot_id (s21)} from row_meta + row * 8
    R4_S_LSHL_B32        25, 24, R_IMM(3)
    R4_S_ADD_CO_U32      16, 16, 25
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B64        20, 16, 0                  ; s20 = cur_pos, s21 = slot_id
    R4_S_WAIT_KMCNT      0

    ; qkvg += row * 34816
    R4_S_MOV_B32_LIT     25, MG_L_QKVG_STRIDE
    R4_S_MUL_I32         25, 24, 25
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; v1 = lane * 8, v2 = lane * 4
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0

    ; Branch: h < 32 => Q head, else KV head
    R4_S_CMP_LT_U32      2, R_IMM(MG_LNQ)
    R4_S_CBRANCH_SCC0    .kv_head

    ; --- Q head h (0..31): identical to k_qk_norm_rope_kv.asm ---
    R4_S_LSHL_B32        25, 2, R_IMM(9)            ; h * 512
    R4_S_ADD_CO_U32      22, 4, 25                  ; s[22:23] = dst_ptr (Q)
    R4_S_ADD_CO_CI_U32   23, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B64   4, 1, 22, 0
    R4_GLOBAL_LOAD_B64   6, 1, 22, 256
    R4_GLOBAL_LOAD_B64   8, 1, 10, 0
    R4_GLOBAL_LOAD_B64   10, 1, 10, 256
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         29, R_IMM(0)               ; s29 = 0 => Q store (F32)
    R4_S_BRANCH          .do_norm

.kv_head:
    ; Precompute bpermute addresses for KV8 quant:
    ;   v3  = (lane ^ 16) * 4
    ;   v24 = (lane & 15) * 8       (lane 2*l)
    ;   v25 = (lane & 15) * 8 + 4   (lane 2*l + 1)
    R4_V_XOR_B32_E32     3, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_V_AND_B32_E32     24, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 24, R_IMM(3), 24
    R4_V_ADD_NC_U32_E32  25, R_IMM(4), 24

    ; --- KV head kvh = h - 32 (0 or 1) ---
    R4_S_SUB_CO_U32      25, 2, R_IMM(MG_LNQ)       ; s25 = kvh
    R4_S_LSHL_B32        26, 25, R_IMM(9)           ; kvh * 512 (F32 input stride)

    ; K_in = qkvg + 16384 + kvh*512; V_in = K_in + 1024
    R4_S_MOV_B32_LIT     27, MG_L_K_OFF
    R4_S_ADD_CO_U32      27, 27, 26
    R4_S_ADD_CO_U32      22, 4, 27
    R4_S_ADD_CO_CI_U32   23, 5, R_IMM(0)            ; s[22:23] = K_in
    R4_S_MOV_B32_LIT     27, MG_L_V_REL
    R4_S_ADD_CO_U32      26, 22, 27
    R4_S_ADD_CO_CI_U32   27, 23, R_IMM(0)           ; s[26:27] = V_in

    ; 64-bit slot offset: (s29, s30) = u64(slot_id) * u64(slot_bytes)
    R4_S_MUL_I32         29, 21, 19
    R4_S_MUL_HI_U32      30, 21, 19
    R4_S_ADD_CO_U32      6, 6, 29                   ; s[6:7] = K_slot_base
    R4_S_ADD_CO_CI_U32   7, 7, 30
    R4_S_ADD_CO_U32      8, 8, 29                   ; s[8:9] = V_slot_base
    R4_S_ADD_CO_CI_U32   9, 9, 30

    ; sb_base = (slot_bytes / 17) * 16 = ((slot_bytes >> 4) * 0xF0F0F0F1 >> 36) << 8
    R4_S_LSHR_B32        31, 19, R_IMM(4)
    R4_COLL_S_MUL_HI_U32_LIT 31, 31, 0xF0F0F0F1
    R4_S_LSHR_B32        31, 31, R_IMM(4)
    R4_S_LSHL_B32        31, 31, R_IMM(8)           ; s31 = sb_base (n_pos * 256)

    ; cache_slot = is_swa ? (cur_pos & 4095) : cur_pos
    R4_S_MOV_B32         28, 20
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_ready
    R4_S_MOV_B32_LIT     29, 4095
    R4_S_AND_B32         28, 28, 29
.slot_ready:
    ; q_off  (s29) = (cache_slot << 8) + (kvh << 7)
    ; sb_off (s30) = sb_base + (cache_slot << 4) + (kvh << 3)
    R4_S_LSHL_B32        29, 28, R_IMM(8)
    R4_S_LSHL_B32        30, 25, R_IMM(7)
    R4_S_ADD_CO_U32      29, 29, 30

    R4_S_LSHL_B32        30, 28, R_IMM(4)
    R4_S_LSHL_B32        28, 25, R_IMM(3)
    R4_S_ADD_CO_U32      30, 30, 28
    R4_S_ADD_CO_U32      30, 30, 31

    ; Compute final K_q, K_sb, V_q, V_sb pointers
    R4_S_ADD_CO_U32      32, 6, 29                  ; s[32:33] = K_q_ptr
    R4_S_ADD_CO_CI_U32   33, 7, R_IMM(0)
    R4_S_ADD_CO_U32      34, 6, 30                  ; s[34:35] = K_sb_ptr
    R4_S_ADD_CO_CI_U32   35, 7, R_IMM(0)
    R4_S_ADD_CO_U32      36, 8, 29                  ; s[36:37] = V_q_ptr
    R4_S_ADD_CO_CI_U32   37, 9, R_IMM(0)
    R4_S_ADD_CO_U32      38, 8, 30                  ; s[38:39] = V_sb_ptr
    R4_S_ADD_CO_CI_U32   39, 9, R_IMM(0)

    ; Load K (v4..v7), V (v12..v15), k_norm (v8..v11)
    R4_GLOBAL_LOAD_B64   4, 1, 22, 0
    R4_GLOBAL_LOAD_B64   6, 1, 22, 256
    R4_GLOBAL_LOAD_B64   12, 1, 26, 0               ; V group 0 (v12, v13)
    R4_GLOBAL_LOAD_B64   14, 1, 26, 256             ; V group 1 (v14, v15)
    R4_GLOBAL_LOAD_B64   8, 1, 12, 0
    R4_GLOBAL_LOAD_B64   10, 1, 12, 256
    R4_S_WAIT_LOADCNT    0

    ; Quantize V (group 0 -> v26/v28, group 1 -> v27/v29) and store to V_q / V_sb
    R4_S_MOV_B32_LIT     27, 0xFFFF
    R4_S_MOV_B32_LIT     28, 0x437F0000             ; 255.0f
    QUANT_GRP64_KV8      12, 13, 26, 28
    QUANT_GRP64_KV8      14, 15, 27, 29

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_GLOBAL_STORE_B32  2, 26, 36, 0               ; V_q group 0 (64 B)
    R4_GLOBAL_STORE_B32  2, 27, 36, 64              ; V_q group 1 (64 B)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_GLOBAL_STORE_B32  2, 28, 38, 0               ; V_sb group 0 (4 B)
    R4_GLOBAL_STORE_B32  2, 29, 38, 4               ; V_sb group 1 (4 B)
    R4_S_MOV_B32         S_EXEC_LO, 25

    ; Mark KV8 store path for K after RMSNorm + RoPE
    R4_S_MOV_B32         29, R_IMM(1)

.do_norm:
    ; Wave32 RMSNorm over 128 elements (4 per lane), eps = 1e-5f
    R4_V_MUL_F32_E32     12, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    12, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    12, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    12, R_VSRC(7), 7
    R4_WAVE32_SUM_F32    12, 13
    R4_V_READFIRSTLANE_B32 25, 12
    R4_V_MOV_B32_E32     12, 25
    R4_V_MUL_F32_LIT     12, 0x3C000000, 12         ; / 128.0f
    R4_V_ADD_F32_LIT     12, 0x3727C5AC, 12         ; + 1e-5f
    R4_V_RSQ_F32_E32     12, R_VSRC(12)

    R4_V_MUL_F32_E32     4, R_VSRC(4), 12
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 12
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9
    R4_V_MUL_F32_E32     6, R_VSRC(6), 12
    R4_V_MUL_F32_E32     6, R_VSRC(6), 10
    R4_V_MUL_F32_E32     7, R_VSRC(7), 12
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11

    ; Apply NORM RoPE when is_swa != 0
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_out

    R4_GLOBAL_LOAD_B32   13, 2, 14, 0
    R4_GLOBAL_LOAD_B32   14, 2, 14, 128
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_U32_E32 15, 20                     ; float(cur_pos)

    ; Pair 0: (x0, x1)
    R4_V_MUL_F32_E32     13, R_VSRC(13), 15
    R4_V_RNDNE_F32_E32   16, R_VSRC(13)
    R4_V_SUB_F32_E32     13, R_VSRC(13), 16
    R4_V_COS_F32_E32     16, R_VSRC(13)
    R4_V_SIN_F32_E32     17, R_VSRC(13)
    R4_V_MUL_F32_E32     18, R_VSRC(4), 16
    R4_V_MUL_F32_E32     19, R_VSRC(5), 17
    R4_V_SUB_F32_E32     18, R_VSRC(18), 19
    R4_V_MUL_F32_E32     19, R_VSRC(4), 17
    R4_V_FMAC_F32_E32    19, R_VSRC(5), 16
    R4_V_MOV_B32_E32     4, R_VSRC(18)
    R4_V_MOV_B32_E32     5, R_VSRC(19)

    ; Pair 1: (x2, x3)
    R4_V_MUL_F32_E32     14, R_VSRC(14), 15
    R4_V_RNDNE_F32_E32   16, R_VSRC(14)
    R4_V_SUB_F32_E32     14, R_VSRC(14), 16
    R4_V_COS_F32_E32     16, R_VSRC(14)
    R4_V_SIN_F32_E32     17, R_VSRC(14)
    R4_V_MUL_F32_E32     18, R_VSRC(6), 16
    R4_V_MUL_F32_E32     19, R_VSRC(7), 17
    R4_V_SUB_F32_E32     18, R_VSRC(18), 19
    R4_V_MUL_F32_E32     19, R_VSRC(6), 17
    R4_V_FMAC_F32_E32    19, R_VSRC(7), 16
    R4_V_MOV_B32_E32     6, R_VSRC(18)
    R4_V_MOV_B32_E32     7, R_VSRC(19)

.store_out:
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_kv8

    ; Q store (F32)
    R4_GLOBAL_STORE_B32  1, 4, 22, 0
    R4_GLOBAL_STORE_B32  1, 5, 22, 4
    R4_GLOBAL_STORE_B32  1, 6, 22, 256
    R4_GLOBAL_STORE_B32  1, 7, 22, 260
    R4_S_ENDPGM

.store_kv8:
    ; Quantize K (group 0 -> v26/v28, group 1 -> v27/v29) and store to K_q / K_sb
    R4_S_MOV_B32_LIT     27, 0xFFFF
    R4_S_MOV_B32_LIT     28, 0x437F0000             ; 255.0f
    QUANT_GRP64_KV8      4, 5, 26, 28
    QUANT_GRP64_KV8      6, 7, 27, 29

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_GLOBAL_STORE_B32  2, 26, 32, 0               ; K_q group 0 (64 B)
    R4_GLOBAL_STORE_B32  2, 27, 32, 64              ; K_q group 1 (64 B)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 26, S_VCC_LO
    R4_GLOBAL_STORE_B32  2, 28, 34, 0               ; K_sb group 0 (4 B)
    R4_GLOBAL_STORE_B32  2, 29, 34, 4               ; K_sb group 1 (4 B)
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_ENDPGM
