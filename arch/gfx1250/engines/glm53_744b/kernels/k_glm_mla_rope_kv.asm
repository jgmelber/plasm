; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_mla_rope_kv.asm - gfx1250-strict MLA Interleaved RoPE + KV Cache
;
; For each local head h = tgid_x (0..7):
;   1. Applies interleaved RoPE (theta = 8000000.0, pairs (2i, 2i+1), i=0..31)
;      in-place to q_b[h, 192..255]
;   2. Applies interleaved RoPE to shared k_pe = kv_a[512..575]
;   3. Writes K_cache[pos, h, 0..255] = concat(kv_b[h, 0..191], k_pe_rot[0..63])
;   4. Writes V_cache[pos, h, 0..255] = kv_b[h, 192..447]
;
; 1 WG = 64 threads (2 Wave32s) per head h:
;   - Lanes 0..31 compute RoPE pair i = tid (0..31) for q_pe[h] and k_pe,
;     and store q_pe_rot -> q_b[h, 192+2i..+1] and k_pe_rot -> K_cache[pos, h, 192+2i..+1]
;   - All 64 lanes copy:
;       * k_nope: 3 F32s/lane (192 total) from kv_b[h, 0..191] -> K_cache[pos, h, 0..191]
;       * v:      4 F32s/lane (256 total) from kv_b[h, 192..447] -> V_cache[pos, h, 0..255]
;
; Kernarg (48B):
;   +0x00: u64 q_b_io       (f32[8, 256])
;   +0x08: u64 kv_a_in      (f32[576])
;   +0x10: u64 kv_b_in      (f32[8, 448])
;   +0x18: u64 kv_cache_k   (f32[max_seq, 8, 256])
;   +0x20: u64 kv_cache_v   (f32[max_seq, 8, 256])
;   +0x28: u32 pos
;   +0x2C: u32 n_heads      (8)
; Launch: block_x = 64, grid_x = n_heads * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

GFX1250_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = h (0..7)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=q_b, s[6:7]=kv_a, s[8:9]=kv_b, s[10:11]=kc_k
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=kc_v, s14=pos, s15=n_heads
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 15
    R4_S_CBRANCH_SCC1    .h_ok
    R4_S_ENDPGM
.h_ok:

    ; Advance q_b to head h: + h * 256 * 4 = h << 10
    R4_S_LSHL_B32        16, 2, R_IMM(10)
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance kv_b to head h: + h * 448 * 4 = h * 1792
    R4_S_MOV_B32_LIT     17, 1792
    R4_S_MUL_I32         16, 2, 17
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; Advance kc_k and kc_v to [pos, h, 0]: + (pos * n_heads + h) * 1024
    R4_S_MUL_I32         16, 14, 15
    R4_S_ADD_CO_U32      16, 16, 2
    R4_S_LSHL_B32        16, 16, R_IMM(10)
    R4_S_ADD_CO_U32      10, 10, 16
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; --- Part A (all 64 lanes): copy k_nope[0..191] (3 F32/lane) & v[0..255] (4 F32/lane) ---
    ; k_nope: lane l copies elements l, l+64, l+128 (byte off = l*4, +256, +512)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 8, 0
    G1250_GLOBAL_LOAD_B32_DEV 3, 1, 8, 256
    G1250_GLOBAL_LOAD_B32_DEV 4, 1, 8, 512

    ; v: lane l copies 4 F32s at byte off = tid*16 from kv_b + 768 (192*4) -> kc_v
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 0             ; v5 = tid * 16
    G1250_GLOBAL_LOAD_B128_DEV 6, 5, 8, 768         ; v[6:9] = v[4*tid..+3]
    R4_S_WAIT_LOADCNT    0

    G1250_GLOBAL_STORE_B32_DEV 1, 2, 10, 0
    G1250_GLOBAL_STORE_B32_DEV 1, 3, 10, 256
    G1250_GLOBAL_STORE_B32_DEV 1, 4, 10, 512

    G1250_GLOBAL_STORE_B32_DEV 5, 6, 12, 0
    G1250_GLOBAL_STORE_B32_DEV 5, 7, 12, 4
    G1250_GLOBAL_STORE_B32_DEV 5, 8, 12, 8
    G1250_GLOBAL_STORE_B32_DEV 5, 9, 12, 12

    ; --- Part B (lanes 0..31 only): interleaved RoPE on q_pe & k_pe ---
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0               ; vcc = (tid < 32)
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    ; Byte offset for pair i = tid: tid * 8
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    ; Load q_pe[h, 2i..2i+1] from q_b + 768 (192*4)
    G1250_GLOBAL_LOAD_B64_DEV 2, 1, 4, 768          ; v[2:3] = (qx0, qx1)
    ; Load k_pe[2i..2i+1] from kv_a + 2048 (512*4)
    G1250_GLOBAL_LOAD_B64_DEV 4, 1, 6, 2048         ; v[4:5] = (kx0, kx1)
    R4_S_WAIT_LOADCNT    0

    ; theta = pos * 2^(i * (-log2(8000000)/32)) * (1 / 2pi)
    R4_V_CVT_F32_U32_E32 10, 14                     ; v10 = (float)pos
    R4_V_CVT_F32_U32_E32 11, R_VSRC(0)              ; v11 = (float)i
    R4_V_MUL_F32_LIT     11, 0xBF3773DA, 11         ; i * -log2(8e6)/32
    R4_V_EXP_F32_E32     11, R_VSRC(11)             ; inv_freq[i]
    R4_V_MUL_F32_E32     11, R_VSRC(10), 11         ; pos * inv_freq[i]
    R4_V_MUL_F32_E32     11, R_INV2PI, 11           ; turns
    R4_V_COS_F32_E32     12, R_VSRC(11)             ; v12 = cos
    R4_V_SIN_F32_E32     13, R_VSRC(11)             ; v13 = sin

    ; Rotate q_pe
    R4_V_MUL_F32_E32     14, R_VSRC(2), 12
    R4_V_MUL_F32_E32     15, R_VSRC(3), 13
    R4_V_SUB_F32_E32     14, R_VSRC(14), 15         ; qy0 = qx0*cos - qx1*sin
    R4_V_MUL_F32_E32     15, R_VSRC(2), 13
    R4_V_FMAC_F32_E32    15, R_VSRC(3), 12          ; qy1 = qx0*sin + qx1*cos
    G1250_GLOBAL_STORE_B32_DEV 1, 14, 4, 768
    G1250_GLOBAL_STORE_B32_DEV 1, 15, 4, 772

    ; Rotate k_pe -> K_cache[pos, h, 192 + 2i..+1]
    R4_V_MUL_F32_E32     14, R_VSRC(4), 12
    R4_V_MUL_F32_E32     15, R_VSRC(5), 13
    R4_V_SUB_F32_E32     14, R_VSRC(14), 15         ; ky0
    R4_V_MUL_F32_E32     15, R_VSRC(4), 13
    R4_V_FMAC_F32_E32    15, R_VSRC(5), 12          ; ky1
    G1250_GLOBAL_STORE_B32_DEV 1, 14, 10, 768
    G1250_GLOBAL_STORE_B32_DEV 1, 15, 10, 772

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
