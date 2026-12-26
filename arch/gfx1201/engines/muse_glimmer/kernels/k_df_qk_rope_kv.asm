; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_df_qk_rope_kv.asm
; DFlash-2 QK-RMSNorm (eps=1e-5) + NORM RoPE (theta=500000) + Multi-Slot F16 KV Store
;
; 32 Q heads / 8 KV heads, HD = 128, SWA-2048 ring F16 KV cache (2048 B/pos, 4 MiB/slot).
;   - mode == 0 (INJECT): grid = B * 16 * 32 (row = tgid>>4, idx = tgid&15):
;       idx < 8  : K head idx in K_buf[row, idx] -> RMSNorm + RoPE(pos) -> F16 K_cache[slot, pos&2047, idx]
;       idx >= 8 : V head idx-8 in V_buf[row, idx-8] -> F16 V_cache[slot, pos&2047, idx-8]
;   - mode == 1 (DRAFT):  grid = B * 64 * 32 (row = tgid>>6, idx = tgid&63, exit if idx>=40):
;       idx < 32 : Q head idx in Q_buf[row, idx] -> RMSNorm + RoPE(pos) in-place
;       32..39   : K head idx-32 in K_buf[row, idx-32] -> RMSNorm + RoPE(pos) in-place
;
; Kernarg (80B):
;   +0x00: u64 Q_buf      (float[B, 4096], stride 16384 B)
;   +0x08: u64 K_buf      (float[B, 1024], stride 4096 B)
;   +0x10: u64 V_buf      (float[B, 1024], stride 4096 B)
;   +0x18: u64 K_cache    (fp16[16, 2048, 8, 128], slot_bytes = 4 MiB)
;   +0x20: u64 V_cache    (fp16[16, 2048, 8, 128], slot_bytes = 4 MiB)
;   +0x28: u64 q_norm     (float[128])
;   +0x30: u64 k_norm     (float[128])
;   +0x38: u64 rope_freq  (float[64])
;   +0x40: u64 row_meta   ({u32 pos, u32 slot}[B])
;   +0x48: u32 mode       (0 = inject, 1 = draft)
;   +0x4C: u32 pad
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_V_CVT_F16_F32_E32 2
    dd (0x7E001400 | (((%1) & 0xFF) << 17) | ((%2) & 0x1FF))
%endmacro

RDNA4_KERNEL_DESC 256, 80, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=Q, s[6:7]=K, s[8:9]=V, s[10:11]=Kc
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=Vc, s[14:15]=qn, s[16:17]=kn, s[18:19]=rope
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=row_meta, s22=mode
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .mode_inject

    ; --- MODE 1 (DRAFT): row = tgid >> 6, idx = tgid & 63 ---
    R4_S_LSHR_B32        24, 2, R_IMM(6)            ; s24 = row
    R4_S_AND_B32         25, 2, R_IMM(63)           ; s25 = idx
    R4_S_CMP_LT_U32      25, R_IMM(40)
    R4_S_CBRANCH_SCC1    .draft_ok
    R4_S_ENDPGM
.draft_ok:
    ; Load {pos (s26), slot (s27)}
    R4_S_LSHL_B32        28, 24, R_IMM(3)
    R4_S_ADD_CO_U32      20, 20, 28
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B64        26, 20, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      25, R_IMM(32)
    R4_S_CBRANCH_SCC0    .draft_k
    ; Q head: src = dst = Q_buf + row*16384 + idx*512, norm = q_norm
    R4_S_LSHL_B32        28, 24, R_IMM(14)
    R4_S_LSHL_B32        29, 25, R_IMM(9)
    R4_S_ADD_CO_U32      28, 28, 29
    R4_S_ADD_CO_U32      30, 4, 28
    R4_S_ADD_CO_CI_U32   31, 5, R_IMM(0)
    R4_S_MOV_B32         32, 14
    R4_S_MOV_B32         33, 15
    R4_S_BRANCH          .do_norm_rope_inplace

.draft_k:
    ; K head: h = idx - 32, src = dst = K_buf + row*4096 + h*512, norm = k_norm
    R4_S_SUB_CO_U32      25, 25, R_IMM(32)
    R4_S_LSHL_B32        28, 24, R_IMM(12)
    R4_S_LSHL_B32        29, 25, R_IMM(9)
    R4_S_ADD_CO_U32      28, 28, 29
    R4_S_ADD_CO_U32      30, 6, 28
    R4_S_ADD_CO_CI_U32   31, 7, R_IMM(0)
    R4_S_MOV_B32         32, 16
    R4_S_MOV_B32         33, 17
    R4_S_BRANCH          .do_norm_rope_inplace

    ; --- MODE 0 (INJECT): row = tgid >> 4, idx = tgid & 15 ---
.mode_inject:
    R4_S_LSHR_B32        24, 2, R_IMM(4)            ; s24 = row
    R4_S_AND_B32         25, 2, R_IMM(15)           ; s25 = idx (0..7=K, 8..15=V)
    R4_S_LSHL_B32        28, 24, R_IMM(3)
    R4_S_ADD_CO_U32      20, 20, 28
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LOAD_B64        26, 20, 0                  ; s26 = pos, s27 = slot
    R4_S_WAIT_KMCNT      0

    ; cache_off = slot * 4 MiB + (pos & 2047) * 2048 + kvh * 256
    R4_S_AND_B32         28, 25, R_IMM(7)           ; s28 = kvh (0..7)
    R4_S_LSHL_B32        29, 27, R_IMM(22)          ; slot * 4 MiB
    R4_S_MOV_B32_LIT     34, 2047
    R4_S_AND_B32         34, 26, 34                 ; pos & 2047
    R4_S_LSHL_B32        34, 34, R_IMM(11)          ; * 2048 B
    R4_S_ADD_CO_U32      29, 29, 34
    R4_S_LSHL_B32        34, 28, R_IMM(8)           ; kvh * 256 B
    R4_S_ADD_CO_U32      29, 29, 34                 ; s29 = cache byte offset

    R4_S_CMP_LT_U32      25, R_IMM(8)
    R4_S_CBRANCH_SCC0    .inject_v

    ; Inject K: src = K_buf + row*4096 + kvh*512, dst = K_cache + cache_off, norm = k_norm
    R4_S_LSHL_B32        34, 24, R_IMM(12)
    R4_S_LSHL_B32        35, 28, R_IMM(9)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_ADD_CO_U32      30, 6, 34
    R4_S_ADD_CO_CI_U32   31, 7, R_IMM(0)            ; s[30:31] = src
    R4_S_ADD_CO_U32      34, 10, 29
    R4_S_ADD_CO_CI_U32   35, 11, R_IMM(0)           ; s[34:35] = K_cache dst
    R4_S_MOV_B32         32, 16
    R4_S_MOV_B32         33, 17                     ; s[32:33] = k_norm
    R4_S_BRANCH          .do_norm_rope_f16

.inject_v:
    ; Inject V: src = V_buf + row*4096 + kvh*512 -> RNE FP16 store to V_cache + cache_off
    R4_S_LSHL_B32        34, 24, R_IMM(12)
    R4_S_LSHL_B32        35, 28, R_IMM(9)
    R4_S_ADD_CO_U32      34, 34, 35
    R4_S_ADD_CO_U32      30, 8, 34
    R4_S_ADD_CO_CI_U32   31, 9, R_IMM(0)
    R4_S_ADD_CO_U32      34, 12, 29
    R4_S_ADD_CO_CI_U32   35, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; lane * 8 (F32 pair)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; lane * 4 (F16 pair)
    R4_GLOBAL_LOAD_B64   4, 1, 30, 0
    R4_GLOBAL_LOAD_B64   6, 1, 30, 256
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32_LIT     36, 0xFFFF
    R4_V_CVT_F16_F32_E32 4, R_VSRC(4)
    R4_V_CVT_F16_F32_E32 5, R_VSRC(5)
    R4_V_AND_B32_E32     4, 36, 4
    R4_V_LSHLREV_B32_E32 5, R_IMM(16), 5
    R4_V_OR_B32_E32      4, R_VSRC(4), 5
    R4_V_CVT_F16_F32_E32 6, R_VSRC(6)
    R4_V_CVT_F16_F32_E32 7, R_VSRC(7)
    R4_V_AND_B32_E32     6, 36, 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 7
    R4_V_OR_B32_E32      6, R_VSRC(6), 7
    R4_GLOBAL_STORE_B32  2, 4, 34, 0
    R4_GLOBAL_STORE_B32  2, 6, 34, 128
    R4_S_ENDPGM

    ; Common RMSNorm + NEOX RoPE (s[30:31]=src, s[32:33]=norm_w, s26=pos)
    ; Muse Glimmer DFlash-2 uses LLAMA_ROPE_TYPE_NEOX (pairs (l, l+64) and (l+32, l+96))!
.do_norm_rope_inplace:
.do_norm_rope_f16:
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = lane * 4
    R4_GLOBAL_LOAD_B32   4,  2, 30, 0               ; x[l]
    R4_GLOBAL_LOAD_B32   6,  2, 30, 128             ; x[32+l]
    R4_GLOBAL_LOAD_B32   5,  2, 30, 256             ; x[64+l]
    R4_GLOBAL_LOAD_B32   7,  2, 30, 384             ; x[96+l]
    R4_GLOBAL_LOAD_B32   8,  2, 32, 0               ; w[l]
    R4_GLOBAL_LOAD_B32   10, 2, 32, 128             ; w[32+l]
    R4_GLOBAL_LOAD_B32   9,  2, 32, 256             ; w[64+l]
    R4_GLOBAL_LOAD_B32   11, 2, 32, 384             ; w[96+l]
    R4_GLOBAL_LOAD_B32   12, 2, 18, 0               ; freq[l]
    R4_GLOBAL_LOAD_B32   13, 2, 18, 128             ; freq[32+l]
    R4_S_WAIT_LOADCNT    0

    ; RMSNorm (eps = 1e-5)
    R4_V_MUL_F32_E32     14, R_VSRC(4), 4
    R4_V_FMAC_F32_E32    14, R_VSRC(5), 5
    R4_V_FMAC_F32_E32    14, R_VSRC(6), 6
    R4_V_FMAC_F32_E32    14, R_VSRC(7), 7
    R4_WAVE32_SUM_F32    14, 15
    R4_V_READFIRSTLANE_B32 36, 14
    R4_V_MOV_B32_E32     14, 36
    R4_V_MUL_F32_LIT     14, 0x3C000000, 14         ; * (1/128)
    R4_V_ADD_F32_LIT     14, 0x3727C5AC, 14         ; + 1e-5
    R4_V_RSQ_F32_E32     14, R_VSRC(14)

    R4_V_MUL_F32_E32     4, R_VSRC(4), 14
    R4_V_MUL_F32_E32     5, R_VSRC(5), 14
    R4_V_MUL_F32_E32     6, R_VSRC(6), 14
    R4_V_MUL_F32_E32     7, R_VSRC(7), 14
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 9
    R4_V_MUL_F32_E32     6, R_VSRC(6), 10
    R4_V_MUL_F32_E32     7, R_VSRC(7), 11

    ; NEOX RoPE: (v4=x[l], v5=x[64+l]) with freq[l], (v6=x[32+l], v7=x[96+l]) with freq[32+l]
    R4_V_CVT_F32_U32_E32 15, 26                     ; float(pos)
    R4_V_MUL_F32_E32     12, R_VSRC(15), 12         ; turns0
    R4_V_RNDNE_F32_E32   16, R_VSRC(12)
    R4_V_SUB_F32_E32     12, R_VSRC(12), 16
    R4_V_COS_F32_E32     16, R_VSRC(12)             ; c0
    R4_V_SIN_F32_E32     17, R_VSRC(12)             ; s0
    R4_V_MUL_F32_E32     18, R_VSRC(4), 16
    R4_V_MUL_F32_E32     19, R_VSRC(5), 17
    R4_V_SUB_F32_E32     20, R_VSRC(18), 19         ; new x[l]
    R4_V_MUL_F32_E32     18, R_VSRC(4), 17
    R4_V_FMAC_F32_E32    18, R_VSRC(5), 16          ; new x[64+l]
    R4_V_MOV_B32_E32     4, R_VSRC(20)
    R4_V_MOV_B32_E32     5, R_VSRC(18)

    R4_V_MUL_F32_E32     13, R_VSRC(15), 13         ; turns1
    R4_V_RNDNE_F32_E32   16, R_VSRC(13)
    R4_V_SUB_F32_E32     13, R_VSRC(13), 16
    R4_V_COS_F32_E32     16, R_VSRC(13)             ; c1
    R4_V_SIN_F32_E32     17, R_VSRC(13)             ; s1
    R4_V_MUL_F32_E32     18, R_VSRC(6), 16
    R4_V_MUL_F32_E32     19, R_VSRC(7), 17
    R4_V_SUB_F32_E32     20, R_VSRC(18), 19         ; new x[32+l]
    R4_V_MUL_F32_E32     18, R_VSRC(6), 17
    R4_V_FMAC_F32_E32    18, R_VSRC(7), 16          ; new x[96+l]
    R4_V_MOV_B32_E32     6, R_VSRC(20)
    R4_V_MOV_B32_E32     7, R_VSRC(18)

    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store_f16

    ; Mode 1 (DRAFT): store F32 in-place to s[30:31] (coalesced!)
    R4_GLOBAL_STORE_B32  2, 4, 30, 0
    R4_GLOBAL_STORE_B32  2, 6, 30, 128
    R4_GLOBAL_STORE_B32  2, 5, 30, 256
    R4_GLOBAL_STORE_B32  2, 7, 30, 384
    R4_S_ENDPGM

.store_f16:
    ; Mode 0 (INJECT): pack consecutive FP16 pairs via ds_bpermute -> K_cache (s[34:35])
    R4_S_MOV_B32_LIT     36, 0xFFFF
    R4_V_CVT_F16_F32_E32 4, R_VSRC(4)
    R4_V_CVT_F16_F32_E32 6, R_VSRC(6)
    R4_V_CVT_F16_F32_E32 5, R_VSRC(5)
    R4_V_CVT_F16_F32_E32 7, R_VSRC(7)
    R4_V_AND_B32_E32     4, 36, 4
    R4_V_AND_B32_E32     6, 36, 6
    R4_V_AND_B32_E32     5, 36, 5
    R4_V_AND_B32_E32     7, 36, 7

    R4_V_LSHLREV_B32_E32 20, R_IMM(3), 0            ; v20 = (2*l) * 4
    R4_V_ADD_NC_U32_E32  21, R_IMM(4), 20           ; v21 = (2*l + 1) * 4

    R4_DS_BPERMUTE_B32   10, 20, 4
    R4_DS_BPERMUTE_B32   8,  21, 4
    R4_DS_BPERMUTE_B32   11, 20, 6
    R4_DS_BPERMUTE_B32   9,  21, 6
    R4_DS_BPERMUTE_B32   12, 20, 5
    R4_DS_BPERMUTE_B32   14, 21, 5
    R4_DS_BPERMUTE_B32   13, 20, 7
    R4_DS_BPERMUTE_B32   15, 21, 7
    R4_S_WAIT_DSCNT      0

    R4_V_LSHLREV_B32_E32 8,  R_IMM(16), 8
    R4_V_OR_B32_E32      10, R_VSRC(10), 8          ; packed FP16 [0..31]
    R4_V_LSHLREV_B32_E32 9,  R_IMM(16), 9
    R4_V_OR_B32_E32      11, R_VSRC(11), 9          ; packed FP16 [32..63]
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 14
    R4_V_OR_B32_E32      12, R_VSRC(12), 14         ; packed FP16 [64..95]
    R4_V_LSHLREV_B32_E32 15, R_IMM(16), 15
    R4_V_OR_B32_E32      13, R_VSRC(13), 15         ; packed FP16 [96..127]

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0               ; lanes 0..15 write 16 B32s = 64 B each
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_GLOBAL_STORE_B32  2, 10, 34, 0
    R4_GLOBAL_STORE_B32  2, 11, 34, 64
    R4_GLOBAL_STORE_B32  2, 12, 34, 128
    R4_GLOBAL_STORE_B32  2, 13, 34, 192
    R4_S_ENDPGM
