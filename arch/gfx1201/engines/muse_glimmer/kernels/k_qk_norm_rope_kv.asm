; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_qk_norm_rope_kv.asm
; Per-head QK-RMSNorm (HD=128, eps=1e-5) + conditional NORM RoPE (SWA only!)
; + Continuous-Batching Multi-Slot F16 KV Cache Store!
;
; 1 Wave32 (32 lanes, 0 LDS, 0 barriers!) per (row, h):
;   - Stride 64 WGs per row: row = tgid >> 6, h = tgid & 63 (h >= 34 exits)
;   - Reads per-row metadata from row_meta[row] = {u32 pos, u32 slot}
;   - h = 0..31  : Q head h inside qkvg[row, 0..4095] (updated in-place, F32)
;   - h = 32..33 : KV head kvh = h - 32 from qkvg[row, 4096..4607],
;                  converted to IEEE-754 RNE FP16 and stored into:
;                  K_cache[slot * slot_bytes + cache_slot * 512 + kvh * 256]
;                  V_cache[slot * slot_bytes + cache_slot * 512 + kvh * 256]
;   - 100% batch-invariant & 100% translatable to gfx1151!
;
; Kernarg (64B):
;   +0x00: u64 qkvg         (float[B, 8704], stride 34816 B)
;   +0x08: u64 K_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x10: u64 V_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x18: u64 q_norm       (float[128])
;   +0x20: u64 k_norm       (float[128])
;   +0x28: u64 rope_freq    (float[64] = 500000^(-2i/128) / (2*pi))
;   +0x30: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x38: u32 is_swa       (1 = RoPE & cache_slot = pos & 2047; 0 = NoPE & linear)
;   +0x3C: u32 slot_bytes   (bytes per slot in K_cache/V_cache: 1 MiB SWA or MAX_SEQ*512)
; Launch: block_x = 32, grid_x = B * 64 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "mg_tp.inc"

; VOP1: v_cvt_f16_f32_e32 vdst, src0 (op=0x0A, identical on gfx12 & gfx11, RNE!)
%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

RDNA4_KERNEL_DESC 256, 64, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LSHR_B32        24, 2, R_IMM(MG_L_QKR_SH)  ; s24 = row = tgid >> 6
    R4_S_AND_B32         2, 2, R_IMM((1 << MG_L_QKR_SH) - 1) ; s2  = h = tgid & 63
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

    ; v1 = lane * 8 (F32 pair byte off), v2 = lane * 4 (rope_freq / packed F16 pair byte off)
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0

    ; Branch: h < 32 => Q head, else KV head
    R4_S_CMP_LT_U32      2, R_IMM(MG_LNQ)
    R4_S_CBRANCH_SCC0    .kv_head

    ; --- Q head h (0..31): src = dst = qkvg + h * 512, norm = q_norm ---
    R4_S_LSHL_B32        25, 2, R_IMM(9)            ; h * 512
    R4_S_ADD_CO_U32      22, 4, 25                  ; s[22:23] = dst_ptr (Q)
    R4_S_ADD_CO_CI_U32   23, 5, R_IMM(0)
    R4_GLOBAL_LOAD_B64   4, 1, 22, 0                ; v4=x0, v5=x1
    R4_GLOBAL_LOAD_B64   6, 1, 22, 256              ; v6=x2, v7=x3
    R4_GLOBAL_LOAD_B64   8, 1, 10, 0                ; v8=w0, v9=w1
    R4_GLOBAL_LOAD_B64   10, 1, 10, 256             ; v10=w2, v11=w3
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         29, R_IMM(0)               ; s29 = 0 => Q store (F32)
    R4_S_BRANCH          .do_norm

.kv_head:
    ; --- KV head kvh = h - 32 (0 or 1) ---
    R4_S_SUB_CO_U32      25, 2, R_IMM(MG_LNQ)       ; kvh
    R4_S_LSHL_B32        26, 25, R_IMM(9)           ; kvh * 512 (F32 input stride)
    R4_S_LSHL_B32        30, 25, R_IMM(8)           ; kvh * 256 (F16 cache stride!)

    ; K_in = qkvg + 16384 + kvh*512; V_in = K_in + 1024
    R4_S_MOV_B32_LIT     27, MG_L_K_OFF
    R4_S_ADD_CO_U32      27, 27, 26
    R4_S_ADD_CO_U32      22, 4, 27
    R4_S_ADD_CO_CI_U32   23, 5, R_IMM(0)            ; s[22:23] = K_in
    R4_S_MOV_B32_LIT     27, MG_L_V_REL
    R4_S_ADD_CO_U32      26, 22, 27
    R4_S_ADD_CO_CI_U32   27, 23, R_IMM(0)           ; s[26:27] = V_in

    ; cache_slot = is_swa ? (cur_pos & 4095) : cur_pos  (4096-entry ring avoids B=16 overwrite!)
    R4_S_MOV_B32         28, 20
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_ready
    R4_S_MOV_B32_LIT     29, 4095
    R4_S_AND_B32         28, 28, 29
.slot_ready:
    ; cache_byte_off = slot_id * slot_bytes + cache_slot * 512 + kvh * 256
    R4_S_MUL_I32         29, 21, 19                 ; slot_id * slot_bytes (< 256 MiB)
    R4_S_LSHL_B32        28, 28, R_IMM(MG_L_KV_SH)  ; cache_slot * 512
    R4_S_ADD_CO_U32      28, 28, 29
    R4_S_ADD_CO_U32      28, 28, 30                 ; + kvh * 256
    R4_S_ADD_CO_U32      6, 6, 28                   ; s[6:7] = K_cache[slot, cache_slot, kvh]
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 28                   ; s[8:9] = V_cache[slot, cache_slot, kvh]
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Load K (v4..v7), V (v12..v15), k_norm (v8..v11)
    R4_GLOBAL_LOAD_B64   4, 1, 22, 0
    R4_GLOBAL_LOAD_B64   6, 1, 22, 256
    R4_GLOBAL_LOAD_B64   12, 1, 26, 0               ; V pair 0 (v12, v13)
    R4_GLOBAL_LOAD_B64   14, 1, 26, 256             ; V pair 1 (v14, v15)
    R4_GLOBAL_LOAD_B64   8, 1, 12, 0
    R4_GLOBAL_LOAD_B64   10, 1, 12, 256
    R4_S_WAIT_LOADCNT    0

    ; Pack V to FP16 (RNE) and store to V_cache at lane*4 and 128 + lane*4!
    R4_S_MOV_B32_LIT     31, 0xFFFF
    R4_V_CVT_F16_F32_E32 12, R_VSRC(12)
    R4_V_CVT_F16_F32_E32 13, R_VSRC(13)
    R4_V_AND_B32_E32     12, 31, 12
    R4_V_LSHLREV_B32_E32 13, R_IMM(16), 13
    R4_V_OR_B32_E32      12, R_VSRC(12), 13
    R4_GLOBAL_STORE_B32  2, 12, 8, 0

    R4_V_CVT_F16_F32_E32 14, R_VSRC(14)
    R4_V_CVT_F16_F32_E32 15, R_VSRC(15)
    R4_V_AND_B32_E32     14, 31, 14
    R4_V_LSHLREV_B32_E32 15, R_IMM(16), 15
    R4_V_OR_B32_E32      14, R_VSRC(14), 15
    R4_GLOBAL_STORE_B32  2, 14, 8, 128

    ; Set dst_ptr = s[6:7] (K_cache) and s29 = 1 (FP16 store)
    R4_S_MOV_B32         22, 6
    R4_S_MOV_B32         23, 7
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

    ; Apply NORM RoPE ONLY if is_swa != 0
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
    R4_S_CBRANCH_SCC0    .store_f16

    ; Q store (F32)
    R4_GLOBAL_STORE_B32  1, 4, 22, 0
    R4_GLOBAL_STORE_B32  1, 5, 22, 4
    R4_GLOBAL_STORE_B32  1, 6, 22, 256
    R4_GLOBAL_STORE_B32  1, 7, 22, 260
    R4_S_ENDPGM

.store_f16:
    ; K store (packed FP16 RNE)
    R4_S_MOV_B32_LIT     31, 0xFFFF
    R4_V_CVT_F16_F32_E32 4, R_VSRC(4)
    R4_V_CVT_F16_F32_E32 5, R_VSRC(5)
    R4_V_AND_B32_E32     4, 31, 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(16), 5
    R4_V_OR_B32_E32      4, R_VSRC(4), 5
    R4_GLOBAL_STORE_B32  2, 4, 22, 0

    R4_V_CVT_F16_F32_E32 6, R_VSRC(6)
    R4_V_CVT_F16_F32_E32 7, R_VSRC(7)
    R4_V_AND_B32_E32     6, 31, 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 7
    R4_V_OR_B32_E32      6, R_VSRC(6), 7
    R4_GLOBAL_STORE_B32  2, 6, 22, 128
    R4_S_ENDPGM
