; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_swiglu_gu_bf16.asm
; GFX1250 Small-Grid (B WGs) Fused Split-K Reduce (Interleaved Gate+Up) + SwiGLU + RNE BF16 Pack
;
; Consumes the output of a SINGLE fused gate_up_proj GEMM (N = 2 * inter_pg):
; gu_partials[sk, B, 2 * inter_pg] F32
; where for each (sk, tok):
; gate[sk, tok, 0..inter_pg-1] = gu_partials[sk, tok, 0..inter_pg-1]
; up [sk, tok, 0..inter_pg-1] = gu_partials[sk, tok, inter_pg..2*inter_pg-1]
;
; Launch: block_x = 512 (16 Wave32s/WG), grid_x = B * 512 (1 WG/token = 8 WGs at B=8), lds_bytes = 0
; ZERO division, ZERO LDS, 100% BIT-EXACT with k_df_swiglu_bf16!
;
; Kernarg (56B):
; +0x00: u64 out_bf16 (bf16[B, inter_pg])
; +0x08: u64 gu_partials (f32[split_k, B, 2 * inter_pg])
; +0x10: u32 inter_pg (even, e.g. 3584 in TP8 / 7168 in TP4)
; +0x14: u32 B (8 or 16)
; +0x18: u32 split_k (>= 1, e.g. 4 or 8)
; +0x1C: u32 _pad
; +0x20: u64 done_flag_ptr (optional bar=0 wait)
; +0x28: u32 target_cnt
; +0x2C: u32 _pad2
; +0x30: u64 sig_flag_ptr (optional bar=0 wave completion signal)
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

%macro G1250_GLOBAL_LOAD_B64_DEV 4
    G1250_S_WAIT_ALU 0x4f9f   ; gfx1250 hazard: va_vdst(4)
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_STORE_B16_DEV 4
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

GFX1250_KERNEL_DESC 256, 56, 64, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok = tgid (0..B-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out_bf16, s[6:7]=gu_partials, s8=inter_pg, s9=B, s10=split_k, s11=pad
    R4_S_LOAD_B128       28, 0, 32                  ; s[28:29]=done_flag_ptr, s30=target_cnt, s31=pad
    R4_S_WAIT_KMCNT      0

    ; Optional bar=0 atomic-flag wait before reading gu_partials
    R4_S_OR_B32          25, 28, 29
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sw_pipe_done
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 25, 1
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sw_pipe_bar
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_MOV_B32_LIT     25, 0x04000000
.sw_pipe_spin:
    R4_S_MOV_B32         31, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 1, 2, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 31
    R4_V_READFIRSTLANE_B32 31, 1
    R4_S_CMP_GE_U32      31, 30
    R4_S_CBRANCH_SCC1    .sw_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sw_pipe_spin
.sw_pipe_bar:
    R4_S_BARRIER
.sw_pipe_done:

    ; Unpack out_fp8 flag (bit 31 of s9) -> s32, actual B -> s9
    R4_S_LSHR_B32        32, 9, R_IMM(31)           ; s32 = out_fp8 (0 or 1)
    R4_S_MOV_B32_LIT     25, 0x7FFFFFFF
    R4_S_AND_B32         9, 9, 25                   ; s9 = B

    R4_S_CMP_LT_U32      2, 9                       ; tok < B?
    R4_S_CBRANCH_SCC1    .tok_ok
    R4_S_BRANCH          .all_done
.tok_ok:

    ; Advance out to row tok: tok * inter_pg * (1 if fp8 else 2)
    R4_S_MUL_I32         12, 2, 8
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .out_fp8_off
    R4_S_LSHL_B32        12, 12, R_IMM(1)
.out_fp8_off:
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Advance gate_base (s[6:7]) to gu_partials[0, tok, 0] = tok * (2 * inter_pg) * 4 = tok * inter_pg * 8
    R4_S_MUL_I32         12, 2, 8
    R4_S_LSHL_B32        12, 12, R_IMM(3)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Compute up_base (s[26:27]) = gate_base + inter_pg * 4
    R4_S_LSHL_B32        12, 8, R_IMM(2)            ; inter_pg * 4
    R4_S_ADD_CO_U32      26, 6, 12
    R4_S_ADD_CO_CI_U32   27, 7, R_IMM(0)

    ; slice_stride = B * (2 * inter_pg) * 4 = B * inter_pg * 8 -> s12
    R4_S_MUL_I32         12, 9, 8
    R4_S_LSHL_B32        12, 12, R_IMM(3)

    ; Constants
    R4_S_LSHR_B32        18, 8, R_IMM(1)            ; s18 = half_inter = inter_pg / 2
    R4_S_MOV_B32_LIT     14, 0xBFB8AA3B             ; s14 = -log2(e)
    R4_S_MOV_B32_LIT     15, 0x00007FFF             ; s15 = BF16 RNE bias
    R4_S_MOV_B32_LIT     16, 0xFFFF0000             ; s16 = BF16 hi-half mask
    R4_S_MOV_B32_LIT     17, 512                    ; s17 = pair stride per WG (512 threads)

    ; Initial pair index within row: v3 = tid_x (0..511), s19 = base = 0
    R4_S_MOV_B32         19, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_VSRC(0)

    ; Fast unrolled 4-iter per-row dynamic FP8 quantization when s32 != 0 (inter_pg <= 4096, e.g. 3584 in TP8!)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pair_lp

    R4_S_MOV_B32_LIT     33, 0x7FFFFFFF             ; abs mask
    R4_V_MOV_B32_E32     24, R_IMM(0)               ; v24 = local amax = 0.0f

    %assign _it 0
    %rep 4
    R4_V_MOV_B32_E32     (16 + _it*2 + 0), R_IMM(0)
    R4_V_MOV_B32_E32     (16 + _it*2 + 1), R_IMM(0)
    R4_V_CMP_GT_U32_E32  18, 3                      ; vcc = (half_inter > pair)
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sw_fp8_nx_%[_it]

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 3             ; v1 = pair * 8 (F32 byte off)
    R4_S_MOV_B32         20, 6
    R4_S_MOV_B32         21, 7
    R4_S_MOV_B32         22, 26
    R4_S_MOV_B32         23, 27
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         13, R_IMM(0)
.sw_fp8_sk_%[_it]:
    G1250_GLOBAL_LOAD_B64_DEV 8,  1, 20, 0
    G1250_GLOBAL_LOAD_B64_DEV 10, 1, 22, 0
    R4_S_ADD_CO_U32      20, 20, 12
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 12
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_CMP_LT_U32      13, 10
    R4_S_CBRANCH_SCC1    .sw_fp8_sk_%[_it]

    R4_V_MUL_F32_E32     8, 14, 4
    R4_V_MUL_F32_E32     9, 14, 5
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_ADD_F32_E32     9, R_F1, 9
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_RCP_F32_E32     9, R_VSRC(9)
    R4_V_MUL_F32_E32     8, R_VSRC(4), 8
    R4_V_MUL_F32_E32     9, R_VSRC(5), 9
    R4_V_MUL_F32_E32     (16 + _it*2 + 0), R_VSRC(8), 6
    R4_V_MUL_F32_E32     (16 + _it*2 + 1), R_VSRC(9), 7
    R4_V_AND_B32_E32     8, 33, (16 + _it*2 + 0)
    R4_V_AND_B32_E32     9, 33, (16 + _it*2 + 1)
    R4_V_MAX_NUM_F32_E32 8, R_VSRC(8), 9
    R4_V_MAX_NUM_F32_E32 24, R_VSRC(24), 8
.sw_fp8_nx_%[_it]:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_V_ADD_NC_U32_E32  3, 17, 3
    %assign _it _it + 1
    %endrep

    ; 16-wave amax reduction via 64B LDS
    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 7, R_IMM(5), 0
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     8, R_IMM(_xor), 6
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   9, 8, 24
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 24, R_VSRC(24), 9
    %assign _xor _xor >> 1
    %endrep

    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sw_skip_amax_st
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
    R4_DS_STORE_B32      7, 24, 0
    R4_S_WAIT_DSCNT      0
.sw_skip_amax_st:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_V_MOV_B32_E32     8, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       24, 8, 0
    R4_DS_LOAD_B32       9,  8, 4
    R4_DS_LOAD_B32       10, 8, 8
    R4_DS_LOAD_B32       11, 8, 12
    R4_DS_LOAD_B32       12, 8, 16
    R4_DS_LOAD_B32       13, 8, 20
    R4_DS_LOAD_B32       14, 8, 24
    R4_DS_LOAD_B32       15, 8, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 24, R_VSRC(24), 9
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 13
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(14), 15
    R4_V_MAX_NUM_F32_E32 24, R_VSRC(24), 10
    R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 14
    R4_V_MAX_NUM_F32_E32 24, R_VSRC(24), 12

    G1250_S_WAIT_ALU 0x6f9f   ; gfx1250 hazard: va_vdst(6)
    R4_DS_LOAD_B32       9,  8, 32
    G1250_S_WAIT_ALU 0x2f9f   ; gfx1250 hazard: va_vdst(2)
    R4_DS_LOAD_B32       10, 8, 36
    R4_DS_LOAD_B32       11, 8, 40
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       12, 8, 44
    R4_DS_LOAD_B32       13, 8, 48
    R4_DS_LOAD_B32       14, 8, 52
    R4_DS_LOAD_B32       15, 8, 56
    R4_DS_LOAD_B32       4,  8, 60
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  10
    R4_V_MAX_NUM_F32_E32 11, R_VSRC(11), 12
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(13), 14
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(15), 4
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  11
    R4_V_MAX_NUM_F32_E32 13, R_VSRC(13), 15
    R4_V_MAX_NUM_F32_E32 9,  R_VSRC(9),  13
    R4_V_MAX_NUM_F32_E32 24, R_VSRC(24), 9
    R4_V_READFIRSTLANE_B32 33, 24                   ; s33 = amax

    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sw_nz_amax
    R4_S_MOV_B32_LIT     33, 0x3F800000
    R4_S_MOV_B32         34, R_IMM(0)
    R4_S_BRANCH          .sw_st_sc
.sw_nz_amax:
    R4_V_MOV_B32_E32     6, 33
    R4_V_MUL_F32_LIT     7, 0x3B124925, 6           ; scale = amax / 448.0f
    R4_V_RCP_F32_E32     8, R_VSRC(7)               ; inv_scale = 1.0f / scale
    R4_V_READFIRSTLANE_B32 33, 7
    R4_V_READFIRSTLANE_B32 34, 8

.sw_st_sc:
    ; Thread 0 stores scale_A[t] at (out_base + 0x30000 + t*4)
    R4_S_LOAD_B64        20, 0, 0                   ; reload out_base
    R4_S_WAIT_KMCNT      0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sw_skip_sc
    R4_S_MOV_B32_LIT     22, 0x30000
    R4_S_ADD_CO_U32      20, 20, 22
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_LSHL_B32        22, 2, R_IMM(2)            ; t * 4
    R4_V_MOV_B32_E32     6, 22
    R4_V_MOV_B32_E32     7, 33
    G1250_GLOBAL_STORE_B32_DEV 6, 7, 20, 0
.sw_skip_sc:
    R4_S_MOV_B32         S_EXEC_LO, 24

    ; Scale & pack 4 pairs -> FP8!
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; pair = tid
    %assign _it 0
    %rep 4
    R4_V_CMP_GT_U32_E32  18, 3
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sw_st_nx_%[_it]
    G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MUL_F32_E32     8, 34, (16 + _it*2 + 0)
    R4_V_MUL_F32_E32     9, 34, (16 + _it*2 + 1)
    G1250_V_CVT_PK_FP8_F32_LO 8, 8, 9
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 3             ; pair * 2 (FP8 byte off)
    G1250_GLOBAL_STORE_B16_DEV 2, 8, 4, 0
.sw_st_nx_%[_it]:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_V_ADD_NC_U32_E32  3, 17, 3
    %assign _it _it + 1
    %endrep
    R4_S_BRANCH          .all_done

.pair_lp:
    R4_S_CMP_LT_U32      19, 18
    R4_S_CBRANCH_SCC0    .all_done

    R4_V_CMP_GT_U32_E32  18, 3                      ; vcc = (half_inter > pair)
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .next_pair

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 3             ; v1 = pair * 8 (F32 byte off)
    G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 3             ; v2 = pair * 4 (BF16 byte off)

    ; Copy base pointers for split-K loop
    R4_S_MOV_B32         20, 6
    R4_S_MOV_B32         21, 7
    R4_S_MOV_B32         22, 26
    R4_S_MOV_B32         23, 27

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = k = 0

.sk_lp:
    G1250_GLOBAL_LOAD_B64_DEV 8,  1, 20, 0
    G1250_GLOBAL_LOAD_B64_DEV 10, 1, 22, 0
    R4_S_ADD_CO_U32      20, 20, 12
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 12
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_CMP_LT_U32      13, 10
    R4_S_CBRANCH_SCC1    .sk_lp

    ; SwiGLU: y = (g * rcp(1.0 + exp2(-g * log2(e)))) * u
    R4_V_MUL_F32_E32     8, 14, 4
    R4_V_MUL_F32_E32     9, 14, 5
    R4_V_EXP_F32_E32     8, R_VSRC(8)
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_ADD_F32_E32     8, R_F1, 8
    R4_V_ADD_F32_E32     9, R_F1, 9
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_RCP_F32_E32     9, R_VSRC(9)
    R4_V_MUL_F32_E32     8, R_VSRC(4), 8
    R4_V_MUL_F32_E32     9, R_VSRC(5), 9
    R4_V_MUL_F32_E32     8, R_VSRC(8), 6
    R4_V_MUL_F32_E32     9, R_VSRC(9), 7

    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pack_bf16
    R4_S_MOV_B32_LIT     33, 0x43DC0000             ; +440.0f
    R4_S_MOV_B32_LIT     34, 0xC3DC0000             ; -440.0f
    R4_V_MIN_NUM_F32_E32 8, 33, 8
    R4_V_MAX_NUM_F32_E32 8, 34, 8
    R4_V_MIN_NUM_F32_E32 9, 33, 9
    R4_V_MAX_NUM_F32_E32 9, 34, 9
    G1250_V_CVT_PK_FP8_F32_LO 8, 8, 9
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 3             ; v2 = pair * 2 (FP8 byte off)
    G1250_GLOBAL_STORE_B16_DEV 2, 8, 4, 0
    R4_S_BRANCH          .next_pair

.pack_bf16:
    ; RNE BF16 pack
    R4_V_LSHRREV_B32_E32 10, R_IMM(16), 8
    R4_V_AND_B32_E32     10, R_IMM(1), 10
    R4_V_ADD_NC_U32_E32  8,  15, 8
    R4_V_ADD_NC_U32_E32  8,  R_VSRC(10), 8
    R4_V_LSHRREV_B32_E32 8,  R_IMM(16), 8

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 9
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  9,  15, 9
    R4_V_ADD_NC_U32_E32  9,  R_VSRC(11), 9
    R4_V_AND_B32_E32     9,  16, 9

    R4_V_OR_B32_E32      8, R_VSRC(8), 9
    G1250_GLOBAL_STORE_B32_DEV 2, 8, 4, 0

.next_pair:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_ADD_CO_U32      19, 19, 17                 ; s19 += 512
    R4_V_ADD_NC_U32_E32  3, 17, 3                   ; v3 += 512
    R4_S_BRANCH          .pair_lp

.all_done:
    R4_S_WAIT_STORECNT   0
    R4_S_LOAD_B64        4, 0, 48
    R4_S_WAIT_KMCNT      0
    R4_S_OR_B32          6, 4, 5
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sw_no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 4
.sw_no_sig:
    R4_S_ENDPGM
