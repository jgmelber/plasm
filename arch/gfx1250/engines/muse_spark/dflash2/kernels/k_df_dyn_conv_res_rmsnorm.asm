; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_dyn_conv_res_rmsnorm.asm
; GFX1250 Small-Grid (B WGs = 8 WGs at B=8) Super-Fused:
; k_df_dyn_conv(side=1) + in-place Residual Add (X_F32) + RMSNorm + RNE BF16 Pack!
;
; Eliminates 10 kernel dispatches + 10 barriers + 10x 512 KiB L2 round-trips/draft:
; - 5x attn_conv(side=1) + res + post_attn_layernorm (y_f32 != 0)
; - 4x mlp_conv(side=1) + res + next layer input_layernorm (y_f32 != 0)
; - 1x mlp_conv(side=1) + res + final_norm (y_f32 == 0)
;
; 100% BIT-EXACT with k_df_dyn_conv(side=1) + k_rmsnorm_bf16_fused:
; - Same block_x=256 (8 Wave32s), same 8x B128 chunk layout, same Wave32 DPP
; + 8-wave tree LDS reduction, same (w * y) * inv_rms order!
; - Keeps all 32 F32 outputs in v[32:63] across Pass 1 -> Pass 2 (ZERO re-read of X_F32!).
;
; Kernarg (64B):
; +0x00: u64 y_bf16 (bf16[B, 8192])
; +0x08: u64 y_f32 (f32[B, 8192], optional; 0 = skip F32 stores)
; +0x10: u64 x_ar (f32[B, 8192], DF_WS_AR_LOCAL)
; +0x18: u64 dyn (f32[B, 2, 2, 512], DF_WS_CONV_DYN)
; +0x20: u64 base_bf16 (bf16[2, 2, 8192])
; +0x28: u64 res_x (f32[B, 8192], DF_WS_X_F32, read & updated in-place!)
; +0x30: u64 w_bf16 (bf16[8192], RMSNorm weight)
; +0x38: u32 B (8 or 16)
; +0x3C: u32 eps (0x3727C5AC = 1e-5f)
;
; Launch: block_x = 256, grid_x = B * 256 (8 WGs at B=8), lds_bytes = 32, vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    G1250_S_WAIT_ALU 0x4f9f   ; gfx1250 hazard: va_vdst(4)
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64_DEV 4
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64 4         ; vaddr, vdata (2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Pass 1 chunk k (0..7): computes 4 contiguous elements into v[32+k*4 .. +3],
; stores in-place to res_x[t], and accumulates sum_sq into v2.
%macro DYN_CONV_CHUNK 1 ; k (0..7)
    %assign _dst   (32 + (%1) * 4)
    %assign _foff  ((%1) * 4096)
    %assign _boff  ((%1) * 2048)
    %assign _doff  ((%1) * 256)

    ; Load Tap 0: x_ar[t] (SCOPE_DEV for bar=0 AR->conv_norm coherence!), base_bf16[1,0], dyn[t,1,0], res_x[t]
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_LOAD_B128_DEV _dst, 1, 8,  _foff   ; x_t[0..3]
    R4_GLOBAL_LOAD_B64   6,    3, 12, _boff         ; base0[0..3] (2x packed bf16)
    R4_GLOBAL_LOAD_B32   8,    4, 10, _doff         ; dyn0[g]
    R4_GLOBAL_LOAD_B128  12,   1, 14, _foff         ; res[0..3]

    ; Overlap Tap 1 loads if t > 0
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC1    .dc_wait_%1
    G1250_GLOBAL_LOAD_B128_DEV 16,   1, 22, _foff   ; x_{t-1}[0..3]
    R4_GLOBAL_LOAD_B64   20,   3, 12, (_boff + 16384) ; base1[0..3]
    R4_GLOBAL_LOAD_B32   22,   4, 10, (_doff + 2048)  ; dyn1[g]
.dc_wait_%1:
    R4_S_WAIT_LOADCNT    0

    ; Tap 0: acc = (base0 + dyn0) * x_t
    R4_V_LSHLREV_B32_E32 24, R_IMM(16), 6
    R4_V_AND_B32_E32     25, 26, 6
    R4_V_LSHLREV_B32_E32 26, R_IMM(16), 7
    R4_V_AND_B32_E32     27, 26, 7
    R4_V_ADD_F32_E32     24, R_VSRC(24), 8
    R4_V_ADD_F32_E32     25, R_VSRC(25), 8
    R4_V_ADD_F32_E32     26, R_VSRC(26), 8
    R4_V_ADD_F32_E32     27, R_VSRC(27), 8
    R4_V_MUL_F32_E32     (_dst+0), R_VSRC(_dst+0), 24
    R4_V_MUL_F32_E32     (_dst+1), R_VSRC(_dst+1), 25
    R4_V_MUL_F32_E32     (_dst+2), R_VSRC(_dst+2), 26
    R4_V_MUL_F32_E32     (_dst+3), R_VSRC(_dst+3), 27

    ; Tap 1 if t > 0: acc += (base1 + dyn1) * x_{t-1}
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC1    .dc_res_%1
    R4_V_LSHLREV_B32_E32 24, R_IMM(16), 20
    R4_V_AND_B32_E32     25, 26, 20
    R4_V_LSHLREV_B32_E32 26, R_IMM(16), 21
    R4_V_AND_B32_E32     27, 26, 21
    R4_V_ADD_F32_E32     24, R_VSRC(24), 22
    R4_V_ADD_F32_E32     25, R_VSRC(25), 22
    R4_V_ADD_F32_E32     26, R_VSRC(26), 22
    R4_V_ADD_F32_E32     27, R_VSRC(27), 22
    R4_V_FMAC_F32_E32    (_dst+0), R_VSRC(16), 24
    R4_V_FMAC_F32_E32    (_dst+1), R_VSRC(17), 25
    R4_V_FMAC_F32_E32    (_dst+2), R_VSRC(18), 26
    R4_V_FMAC_F32_E32    (_dst+3), R_VSRC(19), 27

.dc_res_%1:
    ; Residual add + in-place store to res_x[t] + sum_sq accumulate
    R4_V_ADD_F32_E32     (_dst+0), R_VSRC(_dst+0), 12
    R4_V_ADD_F32_E32     (_dst+1), R_VSRC(_dst+1), 13
    R4_V_ADD_F32_E32     (_dst+2), R_VSRC(_dst+2), 14
    R4_V_ADD_F32_E32     (_dst+3), R_VSRC(_dst+3), 15

    G1250_GLOBAL_STORE_B128 1, _dst, 14, _foff

    R4_V_FMAC_F32_E32    2, R_VSRC(_dst+0), (_dst+0)
    R4_V_FMAC_F32_E32    2, R_VSRC(_dst+1), (_dst+1)
    R4_V_FMAC_F32_E32    2, R_VSRC(_dst+2), (_dst+2)
    R4_V_FMAC_F32_E32    2, R_VSRC(_dst+3), (_dst+3)
%endmacro

; Pass 2 chunk k (0..7): uses pre-loaded w_bf16 in v[12+k*2 : 13+k*2] (ZERO wait_loadcnt stalls!),
; computes (w * y) * inv_rms, stores optional y_f32 and RNE-packed y_bf16.
%macro NORM_OUT_CHUNK 1 ; k (0..7)
    %assign _src   (32 + (%1) * 4)
    %assign _wreg  (12 + (%1) * 2)
    %assign _foff  ((%1) * 4096)
    %assign _boff  ((%1) * 2048)

    R4_V_LSHLREV_B32_E32 6, R_IMM(16), (_wreg+0)
    R4_V_AND_B32_E32     7, 26, (_wreg+0)
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), (_wreg+1)
    R4_V_AND_B32_E32     9, 26, (_wreg+1)

    ; Exact k_rmsnorm_bf16_fused order: (w * y) * inv_rms
    R4_V_MUL_F32_E32     (_src+0), R_VSRC(_src+0), 6
    R4_V_MUL_F32_E32     (_src+1), R_VSRC(_src+1), 7
    R4_V_MUL_F32_E32     (_src+2), R_VSRC(_src+2), 8
    R4_V_MUL_F32_E32     (_src+3), R_VSRC(_src+3), 9
    R4_V_MUL_F32_E32     (_src+0), R_VSRC(_src+0), 2
    R4_V_MUL_F32_E32     (_src+1), R_VSRC(_src+1), 2
    R4_V_MUL_F32_E32     (_src+2), R_VSRC(_src+2), 2
    R4_V_MUL_F32_E32     (_src+3), R_VSRC(_src+3), 2

    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_f32_%1
    G1250_GLOBAL_STORE_B128 1, _src, 6, _foff
.no_f32_%1:
    ; Optional per-row dynamic FP8 output (s21 != 0): track abs-max in v28 (defer pack until after chunk 7!)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pack_bf16_%1
    R4_V_AND_B32_E32     6, 36, (_src+0)
    R4_V_AND_B32_E32     7, 36, (_src+1)
    R4_V_AND_B32_E32     8, 36, (_src+2)
    R4_V_AND_B32_E32     9, 36, (_src+3)
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 7
    R4_V_MAX_NUM_F32_E32 8, R_VSRC(8), 9
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 8
    G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 6
    R4_S_BRANCH          .out_done_%1
.pack_bf16_%1:
    ; RNE BF16 pack (_src+0, _src+1) -> v28, (_src+2, _src+3) -> v29
    R4_V_LSHRREV_B32_E32 10, R_IMM(16), (_src+0)
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  28, 27, (_src+0)
    R4_V_ADD_NC_U32_E32  28, R_VSRC(10), 28
    R4_V_LSHRREV_B32_E32 28, R_IMM(16), 28

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), (_src+1)
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  6,  27, (_src+1)
    R4_V_ADD_NC_U32_E32  6,  R_VSRC(11), 6
    R4_V_AND_B32_E32     6,  26, 6
    R4_V_OR_B32_E32      28, R_VSRC(28), 6

    R4_V_LSHRREV_B32_E32 10, R_IMM(16), (_src+2)
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  29, 27, (_src+2)
    R4_V_ADD_NC_U32_E32  29, R_VSRC(10), 29
    R4_V_LSHRREV_B32_E32 29, R_IMM(16), 29

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), (_src+3)
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  7,  27, (_src+3)
    R4_V_ADD_NC_U32_E32  7,  R_VSRC(11), 7
    R4_V_AND_B32_E32     7,  26, 7
    R4_V_OR_B32_E32      29, R_VSRC(29), 7

    G1250_GLOBAL_STORE_B64_DEV 3, 28, 4, _boff
.out_done_%1:
%endmacro

GFX1250_KERNEL_DESC 256, 88, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = t = tgid (0..B-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=y_bf16, s[6:7]=y_f32, s[8:9]=x_ar, s[10:11]=dyn
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=base_bf16, s[14:15]=res_x, s[16:17]=w_bf16, s18=B, s19=eps
    R4_S_LOAD_B128       32, 0, 64                  ; s[32:33]=done_flag_ptr, s34=target_cnt, s35=pad (4-aligned!)
    R4_S_WAIT_KMCNT      0

    ; Unpack out_fp8 flag (bit 31 of s18) -> s21, actual B -> s18
    R4_S_LSHR_B32        21, 18, R_IMM(31)          ; s21 = out_fp8 (0 or 1)
    R4_S_MOV_B32_LIT     26, 0x7FFFFFFF
    R4_S_AND_B32         18, 18, 26                 ; s18 = B

    R4_S_CMP_LT_U32      2, 18
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_ENDPGM
.tok_ok:

    ; Optional bar=0 atomic-flag wait on Lamport AR completion (if done_flag_ptr != 0)
    R4_S_OR_B32          35, 32, 33
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .cn_pipe_done
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 35, 1
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .cn_pipe_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     35, 0x04000000
.cn_pipe_spin:
    R4_S_MOV_B32         28, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 32, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_V_READFIRSTLANE_B32 28, 1
    R4_S_CMP_GE_U32      28, 34
    R4_S_CBRANCH_SCC1    .cn_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .cn_pipe_spin
.cn_pipe_bar:
    R4_S_BARRIER
.cn_pipe_done:

    R4_S_OR_B32          20, 6, 7                   ; s20 != 0 -> write y_f32
    R4_S_MOV_B32_LIT     26, 0xFFFF0000
    R4_S_MOV_B32_LIT     27, 0x00007FFF

    ; Per-token row byte offsets
    R4_S_LSHL_B32        28, 2, R_IMM(15)           ; s28 = t * 32768 (F32)
    R4_S_LSHL_B32        29, 2, R_IMM(14)           ; s29 = t * 16384 (BF16)
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .y_off_ok
    R4_S_LSHL_B32        29, 2, R_IMM(13)           ; s29 = t * 8192 (FP8!)
.y_off_ok:

    ; y_bf16/fp8[t], y_f32[t], res_x[t]
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  28
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 28
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; x_{t-1} if t > 0 -> s[22:23], x_t -> s[8:9]
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC1    .xt_off
    R4_S_SUB_CO_U32      30, 2, R_IMM(1)
    R4_S_LSHL_B32        30, 30, R_IMM(15)
    R4_S_ADD_CO_U32      22, 8, 30
    R4_S_ADD_CO_CI_U32   23, 9, R_IMM(0)
.xt_off:
    R4_S_ADD_CO_U32      8,  8,  28
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; base_bf16[side=1, 0, 0] = base_bf16 + 32768
    R4_S_MOV_B32_LIT     30, 32768
    R4_S_ADD_CO_U32      12, 12, 30
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; dyn[t, side=1, 0, 0] = dyn + (t << 13) + 4096
    R4_S_LSHL_B32        30, 2, R_IMM(13)
    R4_S_MOV_B32_LIT     31, 4096
    R4_S_ADD_CO_U32      30, 30, 31
    R4_S_ADD_CO_U32      10, 10, 30
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Thread byte offsets
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 B128 off)
    R4_V_LSHLREV_B32_E32 3, R_IMM(3), 0             ; v3 = tid * 8 (BF16 B64 off)
    R4_V_LSHRREV_B32_E32 4, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (tid >> 2) * 4 (dyn group off)
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f

    ; Pass 1: 8 chunks of 4 floats = 32 floats in v[32:63]
    DYN_CONV_CHUNK 0
    DYN_CONV_CHUNK 1
    DYN_CONV_CHUNK 2
    DYN_CONV_CHUNK 3
    DYN_CONV_CHUNK 4
    DYN_CONV_CHUNK 5
    DYN_CONV_CHUNK 6
    DYN_CONV_CHUNK 7

    ; Wave32 DPP reduction + 8-wave LDS tree reduction (exact match to k_rmsnorm_bf16_fused)
    R4_WAVE32_SUM_F32    2, 5
    R4_V_AND_B32_E32     6, R_IMM(31), 0            ; lane
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0             ; wave_id
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7             ; wave_id * 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
    R4_DS_STORE_B32      7, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    R4_V_MOV_B32_E32     10, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       2, 10, 0
    R4_DS_LOAD_B32       5, 10, 4
    R4_DS_LOAD_B32       6, 10, 8
    R4_DS_LOAD_B32       7, 10, 12
    R4_DS_LOAD_B32       8, 10, 16
    R4_DS_LOAD_B32       9, 10, 20
    R4_DS_LOAD_B32       11, 10, 24
    R4_DS_LOAD_B32       12, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2,  R_VSRC(2),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     11, R_VSRC(11), 12
    R4_V_ADD_F32_E32     2,  R_VSRC(2),  6
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  11
    R4_V_ADD_F32_E32     2,  R_VSRC(2),  8

    ; inv_rms = rsqrt(fma(sum_sq, 1.0f/8192.0f, eps))
    ; Overlap ALL 8 w_bf16 B64 loads into v[12:27] with inv_rms computation!
    G1250_S_WAIT_ALU 0x3f9f   ; gfx1250 hazard: va_vdst(3)
    R4_GLOBAL_LOAD_B64   12, 3, 16, 0
    R4_GLOBAL_LOAD_B64   14, 3, 16, 2048
    R4_GLOBAL_LOAD_B64   16, 3, 16, 4096
    R4_GLOBAL_LOAD_B64   18, 3, 16, 6144
    R4_GLOBAL_LOAD_B64   20, 3, 16, 8192
    R4_GLOBAL_LOAD_B64   22, 3, 16, 10240
    R4_GLOBAL_LOAD_B64   24, 3, 16, 12288
    R4_GLOBAL_LOAD_B64   26, 3, 16, 14336

    R4_V_MOV_B32_LIT     5, 0x39000000              ; exact 1.0f / 8192.0f
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(5), 19
    R4_V_RSQ_F32_E32     2, R_VSRC(2)               ; v2 = inv_rms
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0             ; v5 = tid * 4 (FP8 B32 off)
    R4_S_MOV_B32_LIT     36, 0x7FFFFFFF             ; abs mask for FP8 amax
    R4_V_MOV_B32_E32     28, R_IMM(0)               ; v28 = local amax = 0.0f
    R4_S_WAIT_LOADCNT    0

    ; Pass 2: normalize in-register v[32:63] (ZERO wait_loadcnt stalls!) + store y_f32 & y_bf16 (or amax for FP8)
    NORM_OUT_CHUNK 0
    NORM_OUT_CHUNK 1
    NORM_OUT_CHUNK 2
    NORM_OUT_CHUNK 3
    NORM_OUT_CHUNK 4
    NORM_OUT_CHUNK 5
    NORM_OUT_CHUNK 6
    NORM_OUT_CHUNK 7

    ; If out_fp8 (s21 != 0): reduce amax across 8 waves -> store scale_A[t] at (y_base + 0x20000 + t*4) -> pack & store FP8!
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC1    .stores_done

    ; Wave32 max reduction of v28
    R4_V_AND_B32_E32     6, R_IMM(31), 0            ; v6 = lane
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0             ; v7 = wave_id
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_xor), 6
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   9, 8, 28
    R4_S_WAIT_DSCNT      0
    G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 9
    %assign _xor _xor >> 1
    %endrep

    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7             ; wave_id * 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_amax_st
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
    R4_DS_STORE_B32      7, 28, 0
    R4_S_WAIT_DSCNT      0
.skip_amax_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER

    R4_V_MOV_B32_E32     10, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       28, 10, 0
    R4_DS_LOAD_B32       6,  10, 4
    R4_DS_LOAD_B32       7,  10, 8
    R4_DS_LOAD_B32       8,  10, 12
    R4_DS_LOAD_B32       9,  10, 16
    R4_DS_LOAD_B32       11, 10, 20
    R4_DS_LOAD_B32       12, 10, 24
    R4_DS_LOAD_B32       13, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 6
    R4_V_MAX_NUM_F32_E32 7,  R_VSRC(7),  8
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 7
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  12
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 9
    R4_V_READFIRSTLANE_B32 36, 28                   ; s36 = amax

    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .fp8_nz_amax
    R4_S_MOV_B32_LIT     36, 0x3F800000             ; scale = 1.0f
    R4_S_MOV_B32         37, R_IMM(0)               ; inv_scale = 0.0f
    R4_S_BRANCH          .fp8_st_sc
.fp8_nz_amax:
    R4_V_MOV_B32_E32     6, 36
    R4_V_MUL_F32_LIT     7, 0x3B124925, 6           ; scale = amax / 448.0f
    R4_V_RCP_F32_E32     8, R_VSRC(7)               ; inv_scale = 1.0f / scale
    R4_V_READFIRSTLANE_B32 36, 7
    R4_V_READFIRSTLANE_B32 37, 8

.fp8_st_sc:
    ; Thread 0 stores scale_A[t] at (y_base + 0x20000 + t*4)
    R4_S_LOAD_B64        24, 0, 0                   ; reload y_base
    R4_S_WAIT_KMCNT      0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_fp8_sc
    R4_S_MOV_B32_LIT     29, 0x20000
    R4_S_ADD_CO_U32      24, 24, 29
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_LSHL_B32        29, 2, R_IMM(2)            ; t * 4
    R4_V_MOV_B32_E32     6, 29
    R4_V_MOV_B32_E32     7, 36
    G1250_GLOBAL_STORE_B32_DEV 6, 7, 24, 0
.skip_fp8_sc:
    R4_S_MOV_B32         S_EXEC_LO, 28

    ; Scale & pack all 8 chunks (32 floats in v[32:63]) -> FP8!
    %assign _k 0
    %rep 8
    %assign _s (32 + _k * 4)
    R4_V_MUL_F32_E32     (_s+0), 37, (_s+0)
    R4_V_MUL_F32_E32     (_s+1), 37, (_s+1)
    R4_V_MUL_F32_E32     (_s+2), 37, (_s+2)
    R4_V_MUL_F32_E32     (_s+3), 37, (_s+3)
    G1250_V_CVT_PK_FP8_F32_LO 28, (_s+0), (_s+1)
    G1250_V_CVT_PK_FP8_F32_HI 28, (_s+2), (_s+3)
    G1250_GLOBAL_STORE_B32_DEV 5, 28, 4, (_k * 1024)
    %assign _k _k + 1
    %endrep

.stores_done:
    R4_S_WAIT_STORECNT   0
    ; Optional wave completion signal at kernarg+0x50 (for bar=0 pipelined conv_proj / lm_head!)
    R4_S_LOAD_B64        4, 0, 80
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .cn_no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.cn_no_sig:
    R4_S_ENDPGM
