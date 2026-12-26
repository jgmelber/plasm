; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_dyn_conv_res_rmsnorm_fp8.asm
; Fused Batched DFlash2 2-Tap Grouped Depthwise Conv + Residual + RMSNorm
; + Per-Row Dynamic OCP FP8 E4M3 Quantization!
; Eliminates 20+ dispatches and ~500 MB HBM4 traffic per draft step!
; Target: gfx1250, Wave32, 256 threads/WG = 1 token = 8192 dims
;
; Modes (via kernarg +0x40 `mode`):
; mode == 0: dyn_conv(side=0, x_in) -> direct FP8 (out_fp8, out_scale)
; mode == 1: y = dyn_conv(side=1, x_in) + x_hidden -> store x_hidden (F32)
; -> RMSNorm(y, norm_w_bf16, eps) -> store out_norm_f32 (if !=0)
; -> direct FP8 (out_fp8, out_scale)
; mode == 2: RMSNorm(x_in, norm_w_bf16, eps) -> store out_norm_f32 (if !=0)
; -> direct FP8 (out_fp8, out_scale)
;
; Kernarg (80B):
; +0x00: u64 out_fp8 (u8[M, 8192])
; +0x08: u64 out_scale (f32[M])
; +0x10: u64 x_in (f32[M, 8192])
; +0x18: u64 dyn (f32[M, 2048])
; +0x20: u64 base_bf16 (bf16[2, 2, 8192])
; +0x28: u64 x_hidden (f32[M, 8192], mode 1 residual in/out)
; +0x30: u64 out_norm_f32 (f32[M, 8192], optional; 0 = skip)
; +0x38: u64 norm_w_bf16 (bf16[8192], modes 1 & 2)
; +0x40: u32 mode (0, 1, or 2)
; +0x44: u32 M (1..512)
; +0x48: f32 eps (1e-5f)
; +0x4C: u32 _pad
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3 ; vdst, vsrc0, vsrc1
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3 ; vdst, vsrc0, vsrc1
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; WG sum reduction of v4 across 256 threads (v5=lane, v6=wave_id*4, v7=0, scratch v[8..15], s36)
%macro WG_REDUCE_SUM_V4 1 ; tag
    R4_WAVE32_SUM_F32    4, 8
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_sum_%1
    R4_DS_STORE_B32      6, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_sum_%1:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_BARRIER
    R4_DS_LOAD_B128 48,7,0
    R4_DS_LOAD_B128 52,7,16
    R4_S_WAIT_DSCNT 0
    R4_V_ADD_F32_E32 48, R_VSRC(48),49
    R4_V_ADD_F32_E32 50, R_VSRC(50),51
    R4_V_ADD_F32_E32 52, R_VSRC(52),53
    R4_V_ADD_F32_E32 54, R_VSRC(54),55
    R4_V_ADD_F32_E32 48, R_VSRC(48),50
    R4_V_ADD_F32_E32 52, R_VSRC(52),54
    R4_V_ADD_F32_E32 4, R_VSRC(48),52
%endmacro

; WG max reduction of v4 across 256 threads
%macro WG_REDUCE_MAX_V4 1 ; tag
    %assign _xor 16
    R4_V_XOR_B32_E32     8, R_IMM(_xor), 5
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_DS_BPERMUTE_B32   9, 8, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 9
    dd 0x7e1202fa, 0xff016804
    R4_V_MAX_NUM_F32_E32 4,R_VSRC(4),9
    dd 0x7e1202fa, 0xff016404
    R4_V_MAX_NUM_F32_E32 4,R_VSRC(4),9
    dd 0x7e1202fa, 0xff016204
    R4_V_MAX_NUM_F32_E32 4,R_VSRC(4),9
    dd 0x7e1202fa, 0xff016104
    R4_V_MAX_NUM_F32_E32 4,R_VSRC(4),9
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_max_%1
    R4_DS_STORE_B32      6, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_max_%1:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_BARRIER
    R4_DS_LOAD_B128 48,7,0
    R4_DS_LOAD_B128 52,7,16
    R4_S_WAIT_DSCNT 0
    R4_V_MAX_NUM_F32_E32 48, R_VSRC(48),49
    R4_V_MAX_NUM_F32_E32 50, R_VSRC(50),51
    R4_V_MAX_NUM_F32_E32 52, R_VSRC(52),53
    R4_V_MAX_NUM_F32_E32 54, R_VSRC(54),55
    R4_V_MAX_NUM_F32_E32 48, R_VSRC(48),50
    R4_V_MAX_NUM_F32_E32 52, R_VSRC(52),54
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(48),52
%endmacro

GFX1250_KERNEL_DESC 256, 80, 32, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..M-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_fp8, s[6:7]=out_scale, s[8:9]=x_in, s[10:11]=dyn
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=base_bf16, s[14:15]=x_hidden, s[16:17]=out_norm, s[18:19]=norm_w
    R4_S_LOAD_B128       20, 0, 64                  ; s20=mode, s21=M, s22=eps, s23=_pad
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 21
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Advance per-token pointers
    R4_S_LSHL_B32        24, 2, R_IMM(13)           ; tok * 8192 (FP8 & dyn stride)
    R4_S_ADD_CO_U32      4,  4, 24                  ; out_fp8 += tok * 8192
    R4_S_ADD_CO_CI_U32   5,  5, R_IMM(0)

    R4_S_LSHL_B32        25, 2, R_IMM(15)           ; tok * 32768 (F32 stride)
    R4_S_ADD_CO_U32      26, 8, 25                  ; s[26:27] = x_t = x_in + tok * 32768
    R4_S_ADD_CO_CI_U32   27, 9, R_IMM(0)

    R4_S_ADD_CO_U32      14, 14, 25                 ; x_hidden += tok * 32768
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_S_OR_B32          30, 16, 17                 ; s30 = has_out_norm
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_onorm_adv
    R4_S_ADD_CO_U32      16, 16, 25                 ; out_norm += tok * 32768
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
.no_onorm_adv:

    ; Per-thread offsets:
    ; v1 = tid * 16 (F32 B128)
    ; v2 = tid * 8 (BF16 B64)
    ; v3 = (tid >> 2) * 4 (dyn B32)
    ; v5 = lane (0..31), v6 = wave_id * 4, v7 = 0
    ; v15 = tid * 4 (FP8 B32 store)
    R4_V_LSHLREV_B32_E32 1,  R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 2,  R_IMM(3), 0
    R4_V_LSHRREV_B32_E32 3,  R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 3,  R_IMM(2), 3
    R4_V_AND_B32_E32     5,  R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 6,  R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 6,  R_IMM(2), 6
    R4_V_MOV_B32_E32     7,  R_IMM(0)
    R4_V_LSHLREV_B32_E32 15, R_IMM(2), 0

    ; Common constants
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     33, 0x39000000             ; 1.0f / 8192.0f
    R4_S_MOV_B32_LIT     34, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     35, 0x3B14F209             ; 1.0f / 440.0f

    ; Dispatch on mode (0, 1, or 2)
    R4_S_CMP_EQ_U32      20, R_IMM(2)
    R4_S_CBRANCH_SCC1    .mode2_load

    ; ========================================================================
    ; Modes 0 & 1: 2-Tap Depthwise Conv (side = mode & 1) into v[16..47]
    ; ========================================================================
    R4_S_AND_B32         28, 2, R_IMM(7)            ; s28 = pos_in_blk = tok & 7
    ; base_bf16 += side * 32768
    R4_S_LSHL_B32        29, 20, R_IMM(15)
    R4_S_ADD_CO_U32      12, 12, 29
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    ; dyn += tok * 8192 + side * 4096
    R4_S_LSHL_B32        29, 20, R_IMM(12)
    R4_S_ADD_CO_U32      29, 24, 29
    R4_S_ADD_CO_U32      10, 10, 29
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    ; x_{t-1} -> s[8:9] if pos_in_blk > 0
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .conv_start
    R4_S_SUB_CO_U32      29, 2, R_IMM(1)
    R4_S_LSHL_B32        29, 29, R_IMM(15)
    R4_S_ADD_CO_U32      8,  8,  29
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

.conv_start:
    %assign _c 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (16 + _c * 4), 1, 26, (_c * 4096)
    %assign _c _c + 1
    %endrep

    R4_GLOBAL_LOAD_B64 48,2,12,0
    R4_GLOBAL_LOAD_B32 64,3,10,0
    R4_GLOBAL_LOAD_B64 50,2,12,2048
    R4_GLOBAL_LOAD_B32 65,3,10,256
    R4_GLOBAL_LOAD_B64 52,2,12,4096
    R4_GLOBAL_LOAD_B32 66,3,10,512
    R4_GLOBAL_LOAD_B64 54,2,12,6144
    R4_GLOBAL_LOAD_B32 67,3,10,768
    R4_GLOBAL_LOAD_B64 56,2,12,8192
    R4_GLOBAL_LOAD_B32 68,3,10,1024
    R4_GLOBAL_LOAD_B64 58,2,12,10240
    R4_GLOBAL_LOAD_B32 69,3,10,1280
    R4_GLOBAL_LOAD_B64 60,2,12,12288
    R4_GLOBAL_LOAD_B32 70,3,10,1536
    R4_GLOBAL_LOAD_B64 62,2,12,14336
    R4_GLOBAL_LOAD_B32 71,3,10,1792
    R4_S_WAIT_LOADCNT 0
    R4_S_CMP_EQ_U32 28,R_IMM(0)
    R4_S_CBRANCH_SCC1 .current
    R4_GLOBAL_LOAD_B128 72,1,8,0
    R4_GLOBAL_LOAD_B64 104,2,12,16384
    R4_GLOBAL_LOAD_B32 120,3,10,2048
    R4_GLOBAL_LOAD_B128 76,1,8,4096
    R4_GLOBAL_LOAD_B64 106,2,12,18432
    R4_GLOBAL_LOAD_B32 121,3,10,2304
    R4_GLOBAL_LOAD_B128 80,1,8,8192
    R4_GLOBAL_LOAD_B64 108,2,12,20480
    R4_GLOBAL_LOAD_B32 122,3,10,2560
    R4_GLOBAL_LOAD_B128 84,1,8,12288
    R4_GLOBAL_LOAD_B64 110,2,12,22528
    R4_GLOBAL_LOAD_B32 123,3,10,2816
    R4_GLOBAL_LOAD_B128 88,1,8,16384
    R4_GLOBAL_LOAD_B64 112,2,12,24576
    R4_GLOBAL_LOAD_B32 124,3,10,3072
    R4_GLOBAL_LOAD_B128 92,1,8,20480
    R4_GLOBAL_LOAD_B64 114,2,12,26624
    R4_GLOBAL_LOAD_B32 125,3,10,3328
    R4_GLOBAL_LOAD_B128 96,1,8,24576
    R4_GLOBAL_LOAD_B64 116,2,12,28672
    R4_GLOBAL_LOAD_B32 126,3,10,3584
    R4_GLOBAL_LOAD_B128 100,1,8,28672
    R4_GLOBAL_LOAD_B64 118,2,12,30720
    R4_GLOBAL_LOAD_B32 127,3,10,3840
.current:
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),48
    R4_V_AND_B32_E32 9,31,48
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),49
    R4_V_AND_B32_E32 11,31,49
    R4_V_ADD_F32_E32 8,R_VSRC(8),64
    R4_V_ADD_F32_E32 9,R_VSRC(9),64
    R4_V_ADD_F32_E32 10,R_VSRC(10),64
    R4_V_ADD_F32_E32 11,R_VSRC(11),64
    R4_V_MUL_F32_E32 16,R_VSRC(16),8
    R4_V_MUL_F32_E32 17,R_VSRC(17),9
    R4_V_MUL_F32_E32 18,R_VSRC(18),10
    R4_V_MUL_F32_E32 19,R_VSRC(19),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),50
    R4_V_AND_B32_E32 9,31,50
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),51
    R4_V_AND_B32_E32 11,31,51
    R4_V_ADD_F32_E32 8,R_VSRC(8),65
    R4_V_ADD_F32_E32 9,R_VSRC(9),65
    R4_V_ADD_F32_E32 10,R_VSRC(10),65
    R4_V_ADD_F32_E32 11,R_VSRC(11),65
    R4_V_MUL_F32_E32 20,R_VSRC(20),8
    R4_V_MUL_F32_E32 21,R_VSRC(21),9
    R4_V_MUL_F32_E32 22,R_VSRC(22),10
    R4_V_MUL_F32_E32 23,R_VSRC(23),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),52
    R4_V_AND_B32_E32 9,31,52
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),53
    R4_V_AND_B32_E32 11,31,53
    R4_V_ADD_F32_E32 8,R_VSRC(8),66
    R4_V_ADD_F32_E32 9,R_VSRC(9),66
    R4_V_ADD_F32_E32 10,R_VSRC(10),66
    R4_V_ADD_F32_E32 11,R_VSRC(11),66
    R4_V_MUL_F32_E32 24,R_VSRC(24),8
    R4_V_MUL_F32_E32 25,R_VSRC(25),9
    R4_V_MUL_F32_E32 26,R_VSRC(26),10
    R4_V_MUL_F32_E32 27,R_VSRC(27),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),54
    R4_V_AND_B32_E32 9,31,54
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),55
    R4_V_AND_B32_E32 11,31,55
    R4_V_ADD_F32_E32 8,R_VSRC(8),67
    R4_V_ADD_F32_E32 9,R_VSRC(9),67
    R4_V_ADD_F32_E32 10,R_VSRC(10),67
    R4_V_ADD_F32_E32 11,R_VSRC(11),67
    R4_V_MUL_F32_E32 28,R_VSRC(28),8
    R4_V_MUL_F32_E32 29,R_VSRC(29),9
    R4_V_MUL_F32_E32 30,R_VSRC(30),10
    R4_V_MUL_F32_E32 31,R_VSRC(31),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),56
    R4_V_AND_B32_E32 9,31,56
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),57
    R4_V_AND_B32_E32 11,31,57
    R4_V_ADD_F32_E32 8,R_VSRC(8),68
    R4_V_ADD_F32_E32 9,R_VSRC(9),68
    R4_V_ADD_F32_E32 10,R_VSRC(10),68
    R4_V_ADD_F32_E32 11,R_VSRC(11),68
    R4_V_MUL_F32_E32 32,R_VSRC(32),8
    R4_V_MUL_F32_E32 33,R_VSRC(33),9
    R4_V_MUL_F32_E32 34,R_VSRC(34),10
    R4_V_MUL_F32_E32 35,R_VSRC(35),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),58
    R4_V_AND_B32_E32 9,31,58
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),59
    R4_V_AND_B32_E32 11,31,59
    R4_V_ADD_F32_E32 8,R_VSRC(8),69
    R4_V_ADD_F32_E32 9,R_VSRC(9),69
    R4_V_ADD_F32_E32 10,R_VSRC(10),69
    R4_V_ADD_F32_E32 11,R_VSRC(11),69
    R4_V_MUL_F32_E32 36,R_VSRC(36),8
    R4_V_MUL_F32_E32 37,R_VSRC(37),9
    R4_V_MUL_F32_E32 38,R_VSRC(38),10
    R4_V_MUL_F32_E32 39,R_VSRC(39),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),60
    R4_V_AND_B32_E32 9,31,60
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),61
    R4_V_AND_B32_E32 11,31,61
    R4_V_ADD_F32_E32 8,R_VSRC(8),70
    R4_V_ADD_F32_E32 9,R_VSRC(9),70
    R4_V_ADD_F32_E32 10,R_VSRC(10),70
    R4_V_ADD_F32_E32 11,R_VSRC(11),70
    R4_V_MUL_F32_E32 40,R_VSRC(40),8
    R4_V_MUL_F32_E32 41,R_VSRC(41),9
    R4_V_MUL_F32_E32 42,R_VSRC(42),10
    R4_V_MUL_F32_E32 43,R_VSRC(43),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),62
    R4_V_AND_B32_E32 9,31,62
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),63
    R4_V_AND_B32_E32 11,31,63
    R4_V_ADD_F32_E32 8,R_VSRC(8),71
    R4_V_ADD_F32_E32 9,R_VSRC(9),71
    R4_V_ADD_F32_E32 10,R_VSRC(10),71
    R4_V_ADD_F32_E32 11,R_VSRC(11),71
    R4_V_MUL_F32_E32 44,R_VSRC(44),8
    R4_V_MUL_F32_E32 45,R_VSRC(45),9
    R4_V_MUL_F32_E32 46,R_VSRC(46),10
    R4_V_MUL_F32_E32 47,R_VSRC(47),11
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .conv_done
    R4_S_WAIT_LOADCNT 0
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),104
    R4_V_AND_B32_E32 9,31,104
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),105
    R4_V_AND_B32_E32 11,31,105
    R4_V_ADD_F32_E32 8,R_VSRC(8),120
    R4_V_ADD_F32_E32 9,R_VSRC(9),120
    R4_V_ADD_F32_E32 10,R_VSRC(10),120
    R4_V_ADD_F32_E32 11,R_VSRC(11),120
    R4_V_FMAC_F32_E32 16,R_VSRC(72),8
    R4_V_FMAC_F32_E32 17,R_VSRC(73),9
    R4_V_FMAC_F32_E32 18,R_VSRC(74),10
    R4_V_FMAC_F32_E32 19,R_VSRC(75),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),106
    R4_V_AND_B32_E32 9,31,106
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),107
    R4_V_AND_B32_E32 11,31,107
    R4_V_ADD_F32_E32 8,R_VSRC(8),121
    R4_V_ADD_F32_E32 9,R_VSRC(9),121
    R4_V_ADD_F32_E32 10,R_VSRC(10),121
    R4_V_ADD_F32_E32 11,R_VSRC(11),121
    R4_V_FMAC_F32_E32 20,R_VSRC(76),8
    R4_V_FMAC_F32_E32 21,R_VSRC(77),9
    R4_V_FMAC_F32_E32 22,R_VSRC(78),10
    R4_V_FMAC_F32_E32 23,R_VSRC(79),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),108
    R4_V_AND_B32_E32 9,31,108
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),109
    R4_V_AND_B32_E32 11,31,109
    R4_V_ADD_F32_E32 8,R_VSRC(8),122
    R4_V_ADD_F32_E32 9,R_VSRC(9),122
    R4_V_ADD_F32_E32 10,R_VSRC(10),122
    R4_V_ADD_F32_E32 11,R_VSRC(11),122
    R4_V_FMAC_F32_E32 24,R_VSRC(80),8
    R4_V_FMAC_F32_E32 25,R_VSRC(81),9
    R4_V_FMAC_F32_E32 26,R_VSRC(82),10
    R4_V_FMAC_F32_E32 27,R_VSRC(83),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),110
    R4_V_AND_B32_E32 9,31,110
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),111
    R4_V_AND_B32_E32 11,31,111
    R4_V_ADD_F32_E32 8,R_VSRC(8),123
    R4_V_ADD_F32_E32 9,R_VSRC(9),123
    R4_V_ADD_F32_E32 10,R_VSRC(10),123
    R4_V_ADD_F32_E32 11,R_VSRC(11),123
    R4_V_FMAC_F32_E32 28,R_VSRC(84),8
    R4_V_FMAC_F32_E32 29,R_VSRC(85),9
    R4_V_FMAC_F32_E32 30,R_VSRC(86),10
    R4_V_FMAC_F32_E32 31,R_VSRC(87),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),112
    R4_V_AND_B32_E32 9,31,112
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),113
    R4_V_AND_B32_E32 11,31,113
    R4_V_ADD_F32_E32 8,R_VSRC(8),124
    R4_V_ADD_F32_E32 9,R_VSRC(9),124
    R4_V_ADD_F32_E32 10,R_VSRC(10),124
    R4_V_ADD_F32_E32 11,R_VSRC(11),124
    R4_V_FMAC_F32_E32 32,R_VSRC(88),8
    R4_V_FMAC_F32_E32 33,R_VSRC(89),9
    R4_V_FMAC_F32_E32 34,R_VSRC(90),10
    R4_V_FMAC_F32_E32 35,R_VSRC(91),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),114
    R4_V_AND_B32_E32 9,31,114
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),115
    R4_V_AND_B32_E32 11,31,115
    R4_V_ADD_F32_E32 8,R_VSRC(8),125
    R4_V_ADD_F32_E32 9,R_VSRC(9),125
    R4_V_ADD_F32_E32 10,R_VSRC(10),125
    R4_V_ADD_F32_E32 11,R_VSRC(11),125
    R4_V_FMAC_F32_E32 36,R_VSRC(92),8
    R4_V_FMAC_F32_E32 37,R_VSRC(93),9
    R4_V_FMAC_F32_E32 38,R_VSRC(94),10
    R4_V_FMAC_F32_E32 39,R_VSRC(95),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),116
    R4_V_AND_B32_E32 9,31,116
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),117
    R4_V_AND_B32_E32 11,31,117
    R4_V_ADD_F32_E32 8,R_VSRC(8),126
    R4_V_ADD_F32_E32 9,R_VSRC(9),126
    R4_V_ADD_F32_E32 10,R_VSRC(10),126
    R4_V_ADD_F32_E32 11,R_VSRC(11),126
    R4_V_FMAC_F32_E32 40,R_VSRC(96),8
    R4_V_FMAC_F32_E32 41,R_VSRC(97),9
    R4_V_FMAC_F32_E32 42,R_VSRC(98),10
    R4_V_FMAC_F32_E32 43,R_VSRC(99),11
    R4_V_LSHLREV_B32_E32 8,R_IMM(16),118
    R4_V_AND_B32_E32 9,31,118
    R4_V_LSHLREV_B32_E32 10,R_IMM(16),119
    R4_V_AND_B32_E32 11,31,119
    R4_V_ADD_F32_E32 8,R_VSRC(8),127
    R4_V_ADD_F32_E32 9,R_VSRC(9),127
    R4_V_ADD_F32_E32 10,R_VSRC(10),127
    R4_V_ADD_F32_E32 11,R_VSRC(11),127
    R4_V_FMAC_F32_E32 44,R_VSRC(100),8
    R4_V_FMAC_F32_E32 45,R_VSRC(101),9
    R4_V_FMAC_F32_E32 46,R_VSRC(102),10
    R4_V_FMAC_F32_E32 47,R_VSRC(103),11
.conv_done:
    ; If mode == 0: skip residual & RMSNorm -> go straight to FP8 quant!
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_fp8_quant

    ; Mode 1: Add residual x_hidden, store updated x_hidden, accumulate sum_sq in v4!
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_GLOBAL_LOAD_B128 48,1,14,0
    R4_GLOBAL_LOAD_B128 52,1,14,4096
    R4_GLOBAL_LOAD_B128 56,1,14,8192
    R4_GLOBAL_LOAD_B128 60,1,14,12288
    R4_GLOBAL_LOAD_B128 64,1,14,16384
    R4_GLOBAL_LOAD_B128 68,1,14,20480
    R4_GLOBAL_LOAD_B128 72,1,14,24576
    R4_GLOBAL_LOAD_B128 76,1,14,28672
    %assign _c 0
    %rep 8
    R4_GLOBAL_LOAD_B64   (80 + _c * 2), 2, 18, (_c * 2048)
    %assign _c _c + 1
    %endrep
    R4_S_WAIT_LOADCNT 0
        %assign _k 0
        %rep 8
        %assign _c _k
        R4_V_ADD_F32_E32     (16 + _c * 4 + 0), R_VSRC(16 + _c * 4 + 0), (48 + _k * 4 + 0)
        R4_V_ADD_F32_E32     (16 + _c * 4 + 1), R_VSRC(16 + _c * 4 + 1), (48 + _k * 4 + 1)
        R4_V_ADD_F32_E32     (16 + _c * 4 + 2), R_VSRC(16 + _c * 4 + 2), (48 + _k * 4 + 2)
        R4_V_ADD_F32_E32     (16 + _c * 4 + 3), R_VSRC(16 + _c * 4 + 3), (48 + _k * 4 + 3)
        G1250_GLOBAL_STORE_B128 1, (16 + _c * 4), 14, (_c * 4096)
        R4_V_FMAC_F32_E32    4, R_VSRC(16 + _c * 4 + 0), (16 + _c * 4 + 0)
        R4_V_FMAC_F32_E32    4, R_VSRC(16 + _c * 4 + 1), (16 + _c * 4 + 1)
        R4_V_FMAC_F32_E32    4, R_VSRC(16 + _c * 4 + 2), (16 + _c * 4 + 2)
        R4_V_FMAC_F32_E32    4, R_VSRC(16 + _c * 4 + 3), (16 + _c * 4 + 3)
        %assign _k _k + 1
        %endrep
    R4_S_BRANCH          .do_rmsnorm

.mode2_load:
    ; Mode 2: Load x_in -> v[16..47] and accumulate sum_sq in v4
    %assign _c 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (16 + _c * 4), 1, 26, (_c * 4096)
    %assign _c _c + 1
    %endrep
    %assign _c 0
    %rep 8
    R4_GLOBAL_LOAD_B64   (80 + _c * 2), 2, 18, (_c * 2048)
    %assign _c _c + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 16
    %rep 32
    R4_V_FMAC_F32_E32    4, R_VSRC(_i), _i
    %assign _i _i + 1
    %endrep

.do_rmsnorm:
    ; Reduce sum_sq -> inv_rms in v10
    WG_REDUCE_SUM_V4     rms
    R4_V_MUL_F32_E32     10, 33, 4                  ; / 8192.0f
    R4_V_ADD_F32_E32     10, 22, 10                 ; + eps
    R4_V_RSQ_F32_E32     10, R_VSRC(10)             ; inv_rms

    ; Multiply v[16..47] *= inv_rms * w (standard post-scaled RMSNorm!)
    %assign _c 0
    %rep 8
    R4_V_LSHLREV_B32_E32 11, R_IMM(16), (80 + _c * 2)
    R4_V_AND_B32_E32     12, 31,        (80 + _c * 2)
    R4_V_LSHLREV_B32_E32 13, R_IMM(16), (81 + _c * 2)
    R4_V_AND_B32_E32     14, 31,        (81 + _c * 2)
    R4_V_MUL_F32_E32     (16 + _c * 4 + 0), R_VSRC(16 + _c * 4 + 0), 10
    R4_V_MUL_F32_E32     (16 + _c * 4 + 1), R_VSRC(16 + _c * 4 + 1), 10
    R4_V_MUL_F32_E32     (16 + _c * 4 + 2), R_VSRC(16 + _c * 4 + 2), 10
    R4_V_MUL_F32_E32     (16 + _c * 4 + 3), R_VSRC(16 + _c * 4 + 3), 10
    R4_V_MUL_F32_E32     (16 + _c * 4 + 0), R_VSRC(16 + _c * 4 + 0), 11
    R4_V_MUL_F32_E32     (16 + _c * 4 + 1), R_VSRC(16 + _c * 4 + 1), 12
    R4_V_MUL_F32_E32     (16 + _c * 4 + 2), R_VSRC(16 + _c * 4 + 2), 13
    R4_V_MUL_F32_E32     (16 + _c * 4 + 3), R_VSRC(16 + _c * 4 + 3), 14
    %assign _c _c + 1
    %endrep

    ; Store F32 out_norm_f32 if non-null
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_fp8_quant
    %assign _c 0
    %rep 8
    G1250_GLOBAL_STORE_B128 1, (16 + _c * 4), 16, (_c * 4096)
    %assign _c _c + 1
    %endrep

.do_fp8_quant:
    ; Compute per-thread amax of v[16..47] into v4
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 16
    %rep 32
    dd 0xd5160204, (0x02000104 | ((256+_i)<<9)) ; v_max_num_f32 v4,v4,|v_i|
    %assign _i _i + 1
    %endrep

    ; Barrier before reusing 32B LDS if RMSNorm ran
    R4_S_BARRIER
    WG_REDUCE_MAX_V4     fp8

    ; scale = (amax == 0.0f) ? 1.0f : (amax / 440.0f), inv_scale = (amax == 0.0f) ? 1.0f : (440.0f / amax)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_MUL_F32_E32     10, 35, 4                  ; amax / 440.0f
    R4_V_MOV_B32_E32     11, R_F1
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 11         ; v10 = scale

    R4_V_RCP_F32_E32     12, R_VSRC(4)
    R4_V_MUL_F32_E32     12, 34, 12                 ; 440.0f / amax
    R4_V_CNDMASK_B32_E32 12, R_VSRC(12), 11         ; v12 = inv_scale

    ; Thread 0 stores out_scale[tok]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_sc
    R4_S_LSHL_B32        24, 2, R_IMM(2)
    R4_V_MOV_B32_E32     8, 24
    R4_GLOBAL_STORE_B32  8, 10, 6, 0
.sk_sc:
    R4_S_MOV_B32         S_EXEC_LO, 36

    ; Scale & pack 32 F32s -> 8 u32s (32 FP8 E4M3) -> 8x GLOBAL_STORE_B32
    %assign _c 0
    %rep 8
    R4_V_MUL_F32_E32     (16 + _c * 4 + 0), R_VSRC(16 + _c * 4 + 0), 12
    R4_V_MUL_F32_E32     (16 + _c * 4 + 1), R_VSRC(16 + _c * 4 + 1), 12
    R4_V_MUL_F32_E32     (16 + _c * 4 + 2), R_VSRC(16 + _c * 4 + 2), 12
    R4_V_MUL_F32_E32     (16 + _c * 4 + 3), R_VSRC(16 + _c * 4 + 3), 12
    G1250_V_CVT_PK_FP8_F32_LO 13, (16 + _c * 4 + 0), (16 + _c * 4 + 1)
    G1250_V_CVT_PK_FP8_F32_HI 13, (16 + _c * 4 + 2), (16 + _c * 4 + 3)
    R4_GLOBAL_STORE_B32  15, 13, 4, (_c * 1024)
    %assign _c _c + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
