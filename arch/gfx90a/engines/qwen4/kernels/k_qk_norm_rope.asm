; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_qk_norm_rope.asm - CDNA2 (gfx90a) Q/gate Split + QK RMSNorm + Partial RoPE + KV Store
; Port of arch/gfx1201/engines/qwen4/kernels/k_qk_norm_rope.asm (same kernarg, same output).
;
; 18 workgroups per token (wg 0..15 = Q heads, 16..17 = KV heads), 256 threads (d = 0..255):
;   - Q heads: Q[h] = Qcur_full[h, 0..255], gate[h] = Qcur_full[h, 256..511],
;     RMSNorm(Q, q_norm, 1e-6), partial NeoX RoPE on dims 0..63 (half=32).
;   - KV heads: V[kvh] -> V_cache[pos, kvh], RMSNorm(K, k_norm, 1e-6) + RoPE -> K_cache[pos, kvh].
;     K / V cache: bf16 [pos][2][256], round to nearest even.
; B > 1: tgid = tok*32 + wg (wg >= 18 exit), pos += tok.
;
; Kernarg (80B):
;   +0x00: u64 Q_out  +0x08: u64 gate_out  +0x10: u64 Qcur_full  +0x18: u64 K_in
;   +0x20: u64 V_in   +0x28: u64 K_cache   +0x30: u64 V_cache    +0x38: u64 q_norm
;   +0x40: u64 k_norm +0x48: u32 pos       +0x4C: f32 log2_theta
; Launch: block_x = 256 (4 wave64), grid_x = 18 * 256 (B=1) or B*32*256,
;   lds_bytes = 1024 - unchanged.
; ============================================================================
bits 64
%include "cdna2_gfx90a.inc"

%macro C4_GLOBAL_STORE_SHORT_D16_HI 5   ; vaddr, vdata, saddr, offset, cpol: stores bits 31:16
    C4_GLOBAL 0x1B, 0, %1, %2, %3, %4, %5
%endmacro
%macro BF16_RNE 2                       ; v, tmp: bf16 round to nearest even in bits 31:16 (s26 = 0x7FFF)
    C4_V_BFE_U32         %2, R_VSRC(%1), R_IMM(16), R_IMM(1)
    C4_V_ADD3_U32        %1, R_VSRC(%1), R_VSRC(%2), 26
%endmacro

CDNA4_KERNEL_DESC 256, 80, 1024, 16, 30, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX8    4, 0, 0                    ; s[4:5]=Q_out, s[6:7]=gate_out, s[8:9]=Qfull, s[10:11]=K_in
    C4_S_LOAD_DWORDX8    12, 0, 32                  ; s[12:13]=V_in, s[14:15]=K_cache, s[16:17]=V_cache, s[18:19]=q_norm
    C4_S_LOAD_DWORDX4    20, 0, 64                  ; s[20:21]=k_norm, s22=pos, s23=log2_theta
    C4_V_LSHLREV_B32     1, R_IMM(2), 0             ; v1 = d * 4
    C4_S_WAITCNT_LGKMCNT 0

    ; tok = tgid >> 5, wg = tgid & 31
    C4_S_LSHR_B32        24, 2, R_IMM(5)
    C4_S_AND_B32         2, 2, R_IMM(31)
    C4_S_CMP_LT_U32      2, R_IMM(18)
    C4_S_CBRANCH_SCC1    .wg_ok
    C4_S_ENDPGM
.wg_ok:
    C4_S_ADD_U32         22, 22, 24                 ; pos += tok
%ifdef B8                            ; -DB8 (k_qk_norm_rope_b8.bin): tok 4..7 = half 1 (activations + ACT_H1_OFF)
    C4_S_CMP_LT_U32      24, R_IMM(4)
    C4_S_CBRANCH_SCC1    .b8_h0
    C4_S_SUB_U32         24, 24, R_IMM(4)
%assign _r 4
%rep 5
    C4_S_ADD_U32_LIT     _r, _r, 0x2A000000
    C4_S_ADDC_U32        (_r + 1), (_r + 1), R_IMM(0)
%assign _r (_r + 2)
%endrep
.b8_h0:
%endif
    C4_S_LSHL_B32        25, 24, R_IMM(14)          ; tok * 16384
    C4_S_ADD_U32         4, 4, 25
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_S_ADD_U32         6, 6, 25
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_LSHL_B32        25, 24, R_IMM(15)          ; tok * 32768
    C4_S_ADD_U32         8, 8, 25
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LSHL_B32        25, 24, R_IMM(11)          ; tok * 2048
    C4_S_ADD_U32         10, 10, 25
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 25
    C4_S_ADDC_U32        13, 13, R_IMM(0)

    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC0    .kv_head

    ; --- Q head h = s2 ---
    C4_S_LSHL_B32        24, 2, R_IMM(11)           ; h * 2048
    C4_S_ADD_U32         8, 8, 24
    C4_S_ADDC_U32        9, 9, R_IMM(0)
    C4_S_LSHL_B32        25, 2, R_IMM(10)           ; h * 1024
    C4_S_ADD_U32         4, 4, 25
    C4_S_ADDC_U32        5, 5, R_IMM(0)             ; dst = Q_out + h*1024
    C4_S_ADD_U32         6, 6, 25
    C4_S_ADDC_U32        7, 7, R_IMM(0)             ; gate_out + h*1024
    C4_GLOBAL_LOAD_DWORD 2, 1, 8, 0, 0              ; Q[h, d]
    C4_GLOBAL_LOAD_DWORD 3, 1, 8, 1024, 0           ; gate[h, d]
    C4_GLOBAL_LOAD_DWORD 4, 1, 18, 0, 0             ; q_norm[d]
    C4_S_WAITCNT_VMCNT   0
    C4_GLOBAL_STORE_DWORD 1, 3, 6, 0, 0
    C4_S_BRANCH          .do_norm_rope

.kv_head:
    C4_S_SUB_U32         24, 2, R_IMM(16)           ; kvh
    C4_S_LSHL_B32        25, 24, R_IMM(10)          ; kvh * 1024
    C4_S_ADD_U32         10, 10, 25
    C4_S_ADDC_U32        11, 11, R_IMM(0)
    C4_S_ADD_U32         12, 12, 25
    C4_S_ADDC_U32        13, 13, R_IMM(0)
    C4_S_LSHL_B32        26, 22, R_IMM(11)          ; cache offset = pos*2048 + kvh*1024
    C4_S_ADD_U32         26, 26, 25
    C4_S_LSHR_B32        26, 26, R_IMM(1)           ; bf16: pos*1024 + kvh*512
    C4_S_ADD_U32         4, 14, 26
    C4_S_ADDC_U32        5, 15, R_IMM(0)            ; dst = K_cache[pos, kvh]
    C4_S_ADD_U32         16, 16, 26
    C4_S_ADDC_U32        17, 17, R_IMM(0)           ; V_cache[pos, kvh]
    C4_GLOBAL_LOAD_DWORD 2, 1, 10, 0, 0             ; K[kvh, d]
    C4_GLOBAL_LOAD_DWORD 3, 1, 12, 0, 0             ; V[kvh, d]
    C4_GLOBAL_LOAD_DWORD 4, 1, 20, 0, 0             ; k_norm[d]
    C4_S_WAITCNT_VMCNT   0
    C4_S_MOV_B32_LIT     26, 0x7FFF
    C4_V_LSHLREV_B32     14, R_IMM(1), 0            ; v14 = d * 2
    BF16_RNE             3, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 3, 16, 0, 0

.do_norm_rope:
    ; 256-thread LDS tree sum of x^2
    C4_V_MUL_F32         5, R_VSRC(2), 2
    C4_DS_WRITE_B32      1, 5, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER
    C4_S_MOV_B32_LIT     27, 128
.red_lp:
    C4_V_CMP_GT_U32      27, 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .red_skip
    C4_V_ADD_U32         6, 27, 0
    C4_V_LSHLREV_B32     6, R_IMM(2), 6
    C4_DS_READ_B32       7, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_V_ADD_F32         5, R_VSRC(5), 7
    C4_DS_WRITE_B32      1, 5, 0
    C4_S_WAITCNT_LGKMCNT 0
.red_skip:
    C4_S_MOV_B64         S_EXEC, 28
    C4_S_BARRIER
    C4_S_LSHR_B32        27, 27, R_IMM(1)
    C4_S_CMP_EQ_U32      27, R_IMM(0)
    C4_S_CBRANCH_SCC0    .red_lp

    C4_V_MOV_B32         6, R_IMM(0)
    C4_DS_READ_B32       7, 6, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER                                    ; all waves read LDS[0] before it is overwritten
    C4_V_MUL_F32_LIT     7, 0x3B800000, 7           ; / 256
    C4_V_ADD_F32_LIT     7, 0x358637BD, 7
    C4_V_RSQ_F32         7, R_VSRC(7)
    C4_HAZ_TRANS
    C4_V_MUL_F32         2, R_VSRC(2), 7
    C4_V_MUL_F32         2, R_VSRC(2), 4            ; normed[d]

    C4_DS_WRITE_B32      1, 2, 0
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_BARRIER

    ; d >= 64: pass through
    C4_V_CMP_LE_U32      R_IMM(64), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .skip_pass
    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC1    .q_pass
    BF16_RNE             2, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 2, 4, 0, 0
    C4_S_BRANCH          .skip_pass
.q_pass:
    C4_GLOBAL_STORE_DWORD 1, 2, 4, 0, 0
.skip_pass:
    C4_S_MOV_B64         S_EXEC, 28

    ; d < 32: NeoX RoPE on (d, d+32)
    C4_V_CMP_GT_U32      R_IMM(32), 0
    C4_S_AND_SAVEEXEC_B64 28, S_VCC
    C4_S_CBRANCH_EXECZ   .done
    C4_DS_READ_B32       8, 1, 128                  ; normed[d + 32]
    C4_S_WAITCNT_LGKMCNT 0

    ; turns = pos * exp2((-d / 32) * log2_theta) / (2*pi)
    C4_V_CVT_F32_U32     9, R_VSRC(0)
    C4_V_MUL_F32_LIT     9, 0xBD000000, 9           ; * -1/32
    C4_V_MUL_F32         9, 23, 9                   ; * log2_theta
    C4_V_EXP_F32         9, R_VSRC(9)
    C4_HAZ_TRANS
    C4_V_CVT_F32_U32     10, 22                     ; float(pos)
    C4_V_MUL_F32         9, R_VSRC(9), 10
    C4_V_MUL_F32         9, R_INV2PI, 9
    C4_V_COS_F32         10, R_VSRC(9)
    C4_V_SIN_F32         11, R_VSRC(9)
    C4_HAZ_TRANS

    C4_V_MUL_F32         12, R_VSRC(2), 10
    C4_V_MUL_F32         13, R_VSRC(8), 11
    C4_V_SUB_F32         12, R_VSRC(12), 13         ; y0 = x0*cos - x1*sin
    C4_V_MUL_F32         13, R_VSRC(2), 11
    C4_V_FMAC_F32        13, R_VSRC(8), 10          ; y1 = x0*sin + x1*cos
    C4_S_CMP_LT_U32      2, R_IMM(16)
    C4_S_CBRANCH_SCC1    .q_rope
    BF16_RNE             12, 5
    BF16_RNE             13, 5
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 12, 4, 0, 0
    C4_GLOBAL_STORE_SHORT_D16_HI 14, 13, 4, 64, 0
    C4_S_ENDPGM
.q_rope:
    C4_GLOBAL_STORE_DWORD 1, 12, 4, 0, 0
    C4_GLOBAL_STORE_DWORD 1, 13, 4, 128, 0
.done:
    C4_S_ENDPGM
