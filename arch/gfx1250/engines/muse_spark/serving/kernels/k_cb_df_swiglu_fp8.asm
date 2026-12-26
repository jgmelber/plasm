; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_swiglu_fp8.asm
; Fused Batched DFlash2 SwiGLU + Per-Row Dynamic OCP FP8 E4M3 Quantization
; Consumes fused gate_up_proj output: gu_f32[M, 2 * inter_pg]
; gate[m, d] = gu_f32[m, d]
; up [m, d] = gu_f32[m, inter_pg + d]
; Computes:
; y[m, d] = silu(gate[m, d]) * up[m, d]
; amax[m] = max_d |y[m, d]|
; scale[m] = (amax == 0) ? 1.0f : (amax / 440.0f)
; out_fp8[m, d] = fp8_e4m3(y[m, d] * inv_scale)
;
; 1 WG = 1 token m, 256 threads/WG (8 Wave32s), 14 elements/thread for inter_pg=3584
; (generalized: loops in strides of 256*4 = 1024 elems -> 1-pass in registers for
; inter_pg <= 4096, storing up to 16 F32s in v[16..31]!)
; For inter_pg = 3584 (TP8): 3584 / 256 = 14 elems/thread!
; Chunk 0..2: 4 elems/thread (B128 load, 1024 elems/chunk -> 3072 elems)
; Chunk 3: 2 elems/thread (B64 load, 512 elems -> 3584 elems)
; Total: 14 F32s in v[16..29], ZERO second HBM4 read!
;
; Kernarg (40B):
; +0x00: u64 out_fp8 (u8[M, inter_pg])
; +0x08: u64 out_scale (f32[M])
; +0x10: u64 gu_f32 (f32[M, 2 * inter_pg])
; +0x18: u32 M (1..512)
; +0x1C: u32 inter_pg (3584 in TP8; must be multiple of 512, <= 4096)
; +0x20: u64 _pad
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 48
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_V_CVT_PK_FP8_F32_LO 3 ; vdst, vsrc0, vsrc1
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_HI 3 ; vdst, vsrc0, vsrc1 (op_sel:[0,0,1])
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Compute y = silu(g) * u = (g / (1 + exp(-g))) * u, update amax in v4
; Uses s20 = -log2(e) = 0xBFB8AA3B, s21 = 0x7FFFFFFF (abs mask), v14/v15 scratch
%macro SWIGLU_ONE 2 ; vg_dst_y, vu
    R4_V_MUL_F32_E32     14, 20, (%1)               ; -g * log2(e)
    R4_V_EXP_F32_E32     14, R_VSRC(14)             ; exp(-g)
    R4_V_ADD_F32_E32     14, R_F1, 14               ; 1 + exp(-g)
    R4_V_RCP_F32_E32     14, R_VSRC(14)             ; sigmoid(g)
    R4_V_MUL_F32_E32     (%1), R_VSRC(%1), 14       ; silu(g)
    R4_V_MUL_F32_E32     (%1), R_VSRC(%1), (%2)     ; y = silu(g) * u
    R4_V_AND_B32_E32     15, 21, (%1)               ; |y|
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 15           ; amax = max(amax, |y|)
%endmacro

%ifdef MS_SPX_TP4
GFX1250_KERNEL_DESC 256, 40, 64, 48, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 40, 32, 48, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (0..M-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_fp8, s[6:7]=out_scale, s[8:9]=gu_f32, s10=M, s11=inter_pg
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; out_fp8 += m * inter_pg
    R4_S_MUL_I32         12, 2, 11
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; gate_ptr = gu_f32 + m * (2 * inter_pg) * 4 = gu_f32 + m * inter_pg * 8
    R4_S_LSHL_B32        13, 12, R_IMM(3)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)             ; s[8:9] = gate_ptr

    ; up_ptr = gate_ptr + inter_pg * 4
    R4_S_LSHL_B32        14, 11, R_IMM(2)
    R4_S_ADD_CO_U32      16, 8, 14
    R4_S_ADD_CO_CI_U32   17, 9, R_IMM(0)            ; s[16:17] = up_ptr

    ; Constants
    R4_S_MOV_B32_LIT     20, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     21, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     22, 0x43DC0000             ; 440.0f
    R4_S_MOV_B32_LIT     23, 0x3B14F209             ; 1.0f / 440.0f

    ; Per-thread offsets
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 B128 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8 (F32 B64 off)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = tid * 4 (FP8 B32 store off)
    R4_V_LSHLREV_B32_E32 5, R_IMM(1), 0             ; v5 = tid * 2 (FP8 B16 store off)
    R4_V_AND_B32_E32     6, R_IMM(31), 0            ; v6 = lane (0..31)
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7             ; v7 = wave_id * 4
    R4_V_MOV_B32_E32     8, R_IMM(0)                ; v8 = 0 (LDS load base)
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = amax = 0.0f

%ifdef MS_SPX_TP4
    ; TP4: block_x = 512 (16 Wave32s), inter_pg = 7168 -> 3x 2048-elem chunks + 1x 1024-elem chunk = 14 elems/thread!
    R4_GLOBAL_LOAD_B128  16, 1, 8,  0
    R4_GLOBAL_LOAD_B128  32, 1, 16, 0
    R4_GLOBAL_LOAD_B128  20, 1, 8,  8192
    R4_GLOBAL_LOAD_B128  36, 1, 16, 8192
    R4_GLOBAL_LOAD_B128  24, 1, 8,  16384
    R4_GLOBAL_LOAD_B128  40, 1, 16, 16384
    R4_GLOBAL_LOAD_B64   28, 2, 8,  24576
    R4_GLOBAL_LOAD_B64   44, 2, 16, 24576
    R4_S_WAIT_LOADCNT    0
%else
    ; Load 3 full chunks of 1024 elems (4 F32s/thread each -> v[16..27]) + 1 half chunk of 512 elems (2 F32s/thread -> v[28..29])
    ; Total = 3584 elems (exact TP8 DF_INTER_PER_GPU!)
    ; Chunk 0 (off 0): gate -> v[16..19], up -> v[32..35]
    R4_GLOBAL_LOAD_B128  16, 1, 8,  0
    R4_GLOBAL_LOAD_B128  32, 1, 16, 0
    ; Chunk 1 (off 4096): gate -> v[20..23], up -> v[36..39]
    R4_GLOBAL_LOAD_B128  20, 1, 8,  4096
    R4_GLOBAL_LOAD_B128  36, 1, 16, 4096
    ; Chunk 2 (off 8192): gate -> v[24..27], up -> v[40..43]
    R4_GLOBAL_LOAD_B128  24, 1, 8,  8192
    R4_GLOBAL_LOAD_B128  40, 1, 16, 8192
    ; Chunk 3 (off 12288, 512 elems): gate -> v[28..29], up -> v[44..45]
    R4_GLOBAL_LOAD_B64   28, 2, 8,  12288
    R4_GLOBAL_LOAD_B64   44, 2, 16, 12288
    R4_S_WAIT_LOADCNT    0
%endif

    ; Compute SwiGLU on all 14 elements & accumulate per-thread amax in v4
    %assign _i 0
    %rep 14
    SWIGLU_ONE (16 + _i), (32 + _i)
    %assign _i _i + 1
    %endrep

    ; Wave32 max reduction of v4 across 32 lanes (v6 = lane 0..31)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     9, R_IMM(_xor), 6
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_BPERMUTE_B32   10, 9, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 10
    %assign _xor _xor >> 1
    %endrep
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st
    R4_DS_STORE_B32      7, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       4,  8, 0
    R4_DS_LOAD_B32       9,  8, 4
    R4_DS_LOAD_B32       10, 8, 8
    R4_DS_LOAD_B32       11, 8, 12
    R4_DS_LOAD_B32       12, 8, 16
    R4_DS_LOAD_B32       13, 8, 20
    R4_DS_LOAD_B32       14, 8, 24
    R4_DS_LOAD_B32       15, 8, 28
    R4_S_WAIT_DSCNT      0

    R4_V_MAX_NUM_F32_E32 4,  R_VSRC(4),  9
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 4,  R_VSRC(4),  10
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 14
    R4_V_MAX_NUM_F32_E32 4,  R_VSRC(4),  12         ; v4 = row amax (waves 0..7)
%ifdef MS_SPX_TP4
    R4_DS_LOAD_B32       9,  8, 32
    R4_DS_LOAD_B32       10, 8, 36
    R4_DS_LOAD_B32       11, 8, 40
    R4_DS_LOAD_B32       12, 8, 44
    R4_DS_LOAD_B32       13, 8, 48
    R4_DS_LOAD_B32       14, 8, 52
    R4_DS_LOAD_B32       15, 8, 56
    R4_DS_LOAD_B32       32, 8, 60
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 12
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(13), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 32
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  11
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(13), 15
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  13
    R4_V_MAX_NUM_F32_E32 4,  R_VSRC(4),  9          ; v4 = row amax across all 16 waves
%endif

    ; scale = (amax == 0) ? 1.0f : (amax / 440.0f) -> v9
    ; inv_scale = (amax == 0) ? 0.0f : (440.0f / amax) -> v10
    R4_V_MUL_F32_E32     9, 23, 4                   ; amax / 440.0f
    R4_V_RCP_F32_E32     10, R_VSRC(4)
    R4_V_MUL_F32_E32     10, 22, 10                 ; 440.0f / amax
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_MOV_B32_E32     11, R_F1
    R4_V_CNDMASK_B32_E32 9,  R_VSRC(9),  11
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_CNDMASK_B32_E32 10, R_VSRC(10), 11

    ; Thread 0 writes out_scale[m]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_sc
    R4_S_LSHL_B32        25, 2, R_IMM(2)
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_STORE_B32  8, 9, 6, 0
.sk_sc:
    R4_S_MOV_B32         S_EXEC_LO, 24

    ; Scale all 14 elements by inv_scale (v10)
    %assign _i 0
    %rep 14
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), 10
    %assign _i _i + 1
    %endrep

    ; Pack & store Chunk 0..2 (3x B32 = 4 FP8s each) + Chunk 3 (1x B16 = 2 FP8s)
%ifdef MS_SPX_TP4
    G1250_V_CVT_PK_FP8_F32_LO 32, 16, 17
    G1250_V_CVT_PK_FP8_F32_HI 32, 18, 19
    R4_GLOBAL_STORE_B32  3, 32, 4, 0

    G1250_V_CVT_PK_FP8_F32_LO 33, 20, 21
    G1250_V_CVT_PK_FP8_F32_HI 33, 22, 23
    R4_GLOBAL_STORE_B32  3, 33, 4, 2048

    G1250_V_CVT_PK_FP8_F32_LO 34, 24, 25
    G1250_V_CVT_PK_FP8_F32_HI 34, 26, 27
    R4_GLOBAL_STORE_B32  3, 34, 4, 4096

    G1250_V_CVT_PK_FP8_F32_LO 35, 28, 29
    G1250_GLOBAL_STORE_B16 5, 35, 4, 6144
%else
    G1250_V_CVT_PK_FP8_F32_LO 32, 16, 17
    G1250_V_CVT_PK_FP8_F32_HI 32, 18, 19
    R4_GLOBAL_STORE_B32  3, 32, 4, 0

    G1250_V_CVT_PK_FP8_F32_LO 33, 20, 21
    G1250_V_CVT_PK_FP8_F32_HI 33, 22, 23
    R4_GLOBAL_STORE_B32  3, 33, 4, 1024

    G1250_V_CVT_PK_FP8_F32_LO 34, 24, 25
    G1250_V_CVT_PK_FP8_F32_HI 34, 26, 27
    R4_GLOBAL_STORE_B32  3, 34, 4, 2048

    G1250_V_CVT_PK_FP8_F32_LO 35, 28, 29
    G1250_GLOBAL_STORE_B16 5, 35, 4, 3072
%endif

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
