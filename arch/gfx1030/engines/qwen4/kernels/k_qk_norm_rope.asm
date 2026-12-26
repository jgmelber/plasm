; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_qk_norm_rope.asm - RDNA4 (gfx1201) Q/gate Split + QK RMSNorm + Partial RoPE + KV Store
;
; 18 workgroups (tgid 0..15 = Q heads, tgid 16..17 = KV heads 0..1), 256 threads/wg (d = 0..255):
;   - Q heads (0..15): splits Qcur_full[h, 0..511] into Q[h, 0..255] & gate[h, 0..255],
;     RMSNorm(Q, q_norm, 1e-6), partial NeoX RoPE on dims 0..63 (half=32, theta=1e7).
;   - KV heads (16..17): copies V[kvh] -> V_cache[pos, kvh], RMSNorm(K, k_norm, 1e-6),
;     partial NeoX RoPE on dims 0..63 -> K_cache[pos, kvh].
;
; Kernarg (80B):
;   +0x00: u64 Q_out       (float[16, 256])
;   +0x08: u64 gate_out    (float[16, 256])
;   +0x10: u64 Qcur_full   (float[16, 512])
;   +0x18: u64 K_in        (float[2, 256])
;   +0x20: u64 V_in        (float[2, 256])
;   +0x28: u64 K_cache     (float[max_seq, 2, 256])
;   +0x30: u64 V_cache     (float[max_seq, 2, 256])
;   +0x38: u64 q_norm      (float[256])
;   +0x40: u64 k_norm      (float[256])
;   +0x48: u32 pos
;   +0x4C: f32 log2_theta  (log2(10000000.0) = 0x41BA0727)
; Launch: block_x = 256, grid_x = 18 * 256, lds_bytes = 1024
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 80, 1024, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (B=1: 0..17; B=4: tok*32 + wg)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=Q_out, s[6:7]=gate_out, s[8:9]=Qfull, s[10:11]=K_in
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=V_in, s[14:15]=K_cache, s[16:17]=V_cache, s[18:19]=q_norm
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=k_norm, s22=pos, s23=log2_theta
    R4_S_WAIT_KMCNT      0

    ; Support B=1 (grid=18*256) and B=4 (grid=4*32*256): tok = tgid >> 5, wg = tgid & 31
    R4_S_LSHR_B32        24, 2, R_IMM(5)            ; tok (0..3)
    R4_S_AND_B32         2, 2, R_IMM(31)            ; wg (0..31)
    R4_S_CMP_LT_U32      2, R_IMM(18)
    R4_S_CBRANCH_SCC1    .wg_ok
    R4_S_ENDPGM
.wg_ok:
    R4_S_ADD_CO_U32      22, 22, 24                 ; pos += tok
    R4_S_LSHL_B32        25, 24, R_IMM(14)          ; tok * 16384
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        25, 24, R_IMM(15)          ; tok * 32768
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        25, 24, R_IMM(11)          ; tok * 2048
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 25
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = d * 4

    ; Branch: s2 < 16 => Q head, else KV head
    R4_S_CMP_LT_U32      2, R_IMM(16)
    R4_S_CBRANCH_SCC0    .kv_head

    ; --- Q head h = s2 ---
    R4_S_LSHL_B32        24, 2, R_IMM(11)           ; h * 2048 (512 floats)
    R4_S_ADD_CO_U32      8, 8, 24
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; Qfull + h*2048
    R4_S_LSHL_B32        25, 2, R_IMM(10)           ; h * 1024 (256 floats)
    R4_S_ADD_CO_U32      4, 4, 25
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)             ; dst_ptr = Q_out + h*1024
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; gate_out + h*1024

    R4_GLOBAL_LOAD_B32   2, 1, 8, 0                 ; v2 = Q[h, d]
    R4_GLOBAL_LOAD_B32   3, 1, 8, 1024              ; v3 = gate[h, d]
    R4_GLOBAL_LOAD_B32   4, 1, 18, 0                ; v4 = q_norm[d]
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 3, 6, 0                 ; gate_out[h, d] = gate
    R4_S_BRANCH          .do_norm_rope

.kv_head:
    ; --- KV head kvh = s2 - 16 (0 or 1) ---
    R4_S_SUB_CO_U32      24, 2, R_IMM(16)           ; kvh
    R4_S_LSHL_B32        25, 24, R_IMM(10)          ; kvh * 1024
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; K_in + kvh*1024
    R4_S_ADD_CO_U32      12, 12, 25
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)           ; V_in + kvh*1024

    ; Cache byte offset = (pos * 2 + kvh) * 1024 = (pos << 11) + kvh*1024
    R4_S_LSHL_B32        26, 22, R_IMM(11)
    R4_S_ADD_CO_U32      26, 26, 25
    R4_S_ADD_CO_U32      4, 14, 26                  ; dst_ptr = K_cache[pos, kvh]
    R4_S_ADD_CO_CI_U32   5, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 26                 ; V_cache[pos, kvh]
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_GLOBAL_LOAD_B32   2, 1, 10, 0                ; v2 = K[kvh, d]
    R4_GLOBAL_LOAD_B32   3, 1, 12, 0                ; v3 = V[kvh, d]
    R4_GLOBAL_LOAD_B32   4, 1, 20, 0                ; v4 = k_norm[d]
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 3, 16, 0                ; V_cache[pos, kvh, d] = V

.do_norm_rope:
    ; 256-thread LDS RMSNorm on v2 with weight v4 (eps = 1e-6)
    R4_V_MUL_F32_E32     5, R_VSRC(2), 2
    R4_DS_STORE_B32      1, 5, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_S_MOV_B32_LIT     27, 128
.red_lp:
    R4_V_CMP_GT_U32_E32  27, 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .red_skip
    R4_V_ADD_NC_U32_E32  6, 27, 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     5, R_VSRC(5), 7
    R4_DS_STORE_B32      1, 5, 0
    R4_S_WAIT_DSCNT      0
.red_skip:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER
    R4_S_LSHR_B32        27, 27, R_IMM(1)
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red_lp

    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER                                    ; all waves must read LDS[0] before wave 0 overwrites LDS[0]!
    R4_V_MUL_F32_LIT     7, 0x3B800000, 7           ; / 256.0f (1/256 = 0x3B800000)
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6f
    R4_V_RSQ_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 7
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4            ; v2 = normed[d]

    ; Store normed[d] to LDS so threads 0..31 can read pair (d, d+32)
    R4_DS_STORE_B32      1, 2, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Threads 64..255: pass through untouched!
    R4_V_CMP_LE_U32_E32  R_IMM(64), 0               ; vcc_lo = (64 <= d)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_pass
    R4_GLOBAL_STORE_B32  1, 2, 4, 0
.skip_pass:
    R4_S_MOV_B32         S_EXEC_LO, 28

    ; Threads 0..31: partial NeoX RoPE on (d, d+32), half = 32
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0               ; vcc_lo = (32 > d)
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_DS_LOAD_B32       8, 1, 128                  ; v8 = normed[d + 32] (offset 32*4 = 128)
    R4_S_WAIT_DSCNT      0

    ; turns = (pos * exp2((-d / 32.0) * log2_theta)) * (1/(2*pi))
    R4_V_CVT_F32_U32_E32 9, R_VSRC(0)
    R4_V_MUL_F32_LIT     9, 0xBD000000, 9           ; -1/32 = -0.03125f = 0xBD000000
    R4_V_MUL_F32_E32     9, 23, 9                   ; * log2_theta
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_CVT_F32_U32_E32 10, 22                     ; float(pos)
    R4_V_MUL_F32_E32     9, R_VSRC(9), 10           ; angle (rad)
    R4_V_MUL_F32_E32     9, R_INV2PI, 9             ; turns
    R4_V_COS_F32_E32     10, R_VSRC(9)              ; cos
    R4_V_SIN_F32_E32     11, R_VSRC(9)              ; sin

    ; y0 = x0*cos - x1*sin; y1 = x0*sin + x1*cos
    R4_V_MUL_F32_E32     12, R_VSRC(2), 10
    R4_V_MUL_F32_E32     13, R_VSRC(8), 11
    R4_V_SUB_F32_E32     12, R_VSRC(12), 13
    R4_V_MUL_F32_E32     13, R_VSRC(2), 11
    R4_V_FMAC_F32_E32    13, R_VSRC(8), 10

    R4_GLOBAL_STORE_B32  1, 12, 4, 0
    R4_GLOBAL_STORE_B32  1, 13, 4, 128

.done:
    R4_S_ENDPGM
