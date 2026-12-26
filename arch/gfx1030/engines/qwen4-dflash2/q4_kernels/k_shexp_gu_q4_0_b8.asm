; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_shexp_gu_q4_0_b8.asm - RDNA4 (gfx1201) Fused Shared-Expert
;   Gate + Up + SwiGLU (Q4_0 x Q8_1, B=8, K=2048, ZERO K-loop!)
;
; Fuses ffn_gate_shexp + ffn_up_shexp + SwiGLU into ONE dispatch per layer:
;   - block_x = 64 (2 Wave32s): 64 lanes x 1 Q4_0 block (32 elems) = ALL K=2048 in 1 pass!
;   - Computes gate[0..7] -> saves 8 floats in LDS[32..63], then computes up[0..7],
;     then Wave 0 lane 0 computes silu(gate[t]) * up[t] and stores to out[t, row]!
;   - Eliminates 40 dispatches/step + ACT_SHEXP_U traffic, keeps ACT_CUR_Q8 hot in L0/L1!
;   - 48 VGPRs (max occupancy!), 64 bytes LDS.
;
; Kernarg (48B):
;   +0x00: u64 out_base   (ACT_SHEXP_G, stride 2048B per token)
;   +0x08: u64 W_gate     (Q4_0, M x 2048)
;   +0x10: u64 W_up       (Q4_0, M x 2048)
;   +0x18: u64 x_q8_base  (ACT_CUR_Q8, stride 2560B per token)
;   +0x20: u32 y_stride   (2048)
;   +0x24: u32 x_stride   (2560)
; Launch: block_x = 64, grid_x = 512 * 64, lds_bytes = 64
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 64, 48, 0, 0x80
times (256 - 64) db 0

; Single-pass 32-elem Q4_0 x Q8_1 dot for 1 token (writes directly to dst_v):
;   v14 = d_w, v16..v19 = q_lo, v20..v23 = q_hi, s27 = -8.0f
%macro Q4_B128_1PASS_TOK 4          ; dst_v, dxsx_base, qxlo_base, qxhi_base
    R4_V_DOT4_I32_I8     44, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     44, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(18), R_VSRC(%3 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(19), R_VSRC(%3 + 3), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(20), R_VSRC(%4 + 0), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(21), R_VSRC(%4 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(22), R_VSRC(%4 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(23), R_VSRC(%4 + 3), R_VSRC(44)
    R4_V_CVT_F32_I32_E32 44, R_VSRC(44)
    R4_V_MUL_F32_E32     44, R_VSRC(%2 + 0), 44
    R4_V_FMAC_F32_E32    44, 27, (%2 + 1)
    R4_V_MUL_F32_E32     %1, R_VSRC(14), 44
%endmacro

%macro DPP_RED4 4
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x00B1
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x00B1
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x00B1
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x00B1
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x004E
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x004E
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x004E
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x004E
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0164
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0164
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0164
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0164
    R4_V_ADD_F32_DPP     %1, %1, %1, 0x0168
    R4_V_ADD_F32_DPP     %2, %2, %2, 0x0168
    R4_V_ADD_F32_DPP     %3, %3, %3, 0x0168
    R4_V_ADD_F32_DPP     %4, %4, %4, 0x0168
%endmacro

; Compute 1-pass Q4_0 x Q8_1 for 8 tokens using weight pointer SGPR pair %1 -> v[1,2,4,5,6,7,8,9]
; Then intra-wave32 reduce + combine Wave 0 + Wave 1 into Wave 0 lane 0!
%macro SHEXP_PASS 1                 ; w_sbase
    R4_GLOBAL_LOAD_U16   14, 12, %1, 0
    R4_GLOBAL_LOAD_B128  16, 12, %1, 2
    R4_GLOBAL_LOAD_B64   24, 10, 16, 0              ; tok 0
    R4_GLOBAL_LOAD_B128  26, 10, 16, 8
    R4_GLOBAL_LOAD_B128  30, 10, 16, 24
    R4_GLOBAL_LOAD_B64   34, 10, 18, 0              ; tok 1
    R4_GLOBAL_LOAD_B128  36, 10, 18, 8
    R4_GLOBAL_LOAD_B128  40, 10, 18, 24
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    R4_V_LSHRREV_B32_E32 20, R_IMM(4), 16
    R4_V_LSHRREV_B32_E32 21, R_IMM(4), 17
    R4_V_LSHRREV_B32_E32 22, R_IMM(4), 18
    R4_V_LSHRREV_B32_E32 23, R_IMM(4), 19
    R4_V_AND_B32_E32     20, 26, 20
    R4_V_AND_B32_E32     21, 26, 21
    R4_V_AND_B32_E32     22, 26, 22
    R4_V_AND_B32_E32     23, 26, 23
    R4_V_AND_B32_E32     16, 26, 16
    R4_V_AND_B32_E32     17, 26, 17
    R4_V_AND_B32_E32     18, 26, 18
    R4_V_AND_B32_E32     19, 26, 19

    Q4_B128_1PASS_TOK    1, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 20, 0              ; tok 2
    R4_GLOBAL_LOAD_B128  26, 10, 20, 8
    R4_GLOBAL_LOAD_B128  30, 10, 20, 24

    Q4_B128_1PASS_TOK    2, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 22, 0              ; tok 3
    R4_GLOBAL_LOAD_B128  36, 10, 22, 8
    R4_GLOBAL_LOAD_B128  40, 10, 22, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_1PASS_TOK    4, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 28, 0              ; tok 4
    R4_GLOBAL_LOAD_B128  26, 10, 28, 8
    R4_GLOBAL_LOAD_B128  30, 10, 28, 24

    Q4_B128_1PASS_TOK    5, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 30, 0              ; tok 5
    R4_GLOBAL_LOAD_B128  36, 10, 30, 8
    R4_GLOBAL_LOAD_B128  40, 10, 30, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_1PASS_TOK    6, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 32, 0              ; tok 6
    R4_GLOBAL_LOAD_B128  26, 10, 32, 8
    R4_GLOBAL_LOAD_B128  30, 10, 32, 24

    Q4_B128_1PASS_TOK    7, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 34, 0              ; tok 7
    R4_GLOBAL_LOAD_B128  36, 10, 34, 8
    R4_GLOBAL_LOAD_B128  40, 10, 34, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_1PASS_TOK    8, 24, 26, 30
    Q4_B128_1PASS_TOK    9, 34, 36, 40

    DPP_RED4             1, 2, 4, 5
    DPP_RED4             6, 7, 8, 9
    R4_V_MOV_B32_E32     45, R_IMM(64)
    R4_DS_BPERMUTE_B32   11, 45, 1
    R4_DS_BPERMUTE_B32   13, 45, 2
    R4_DS_BPERMUTE_B32   14, 45, 4
    R4_DS_BPERMUTE_B32   15, 45, 5
    R4_DS_BPERMUTE_B32   16, 45, 6
    R4_DS_BPERMUTE_B32   17, 45, 7
    R4_DS_BPERMUTE_B32   18, 45, 8
    R4_DS_BPERMUTE_B32   19, 45, 9
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 13
    R4_V_ADD_F32_E32     4, R_VSRC(4), 14
    R4_V_ADD_F32_E32     5, R_VSRC(5), 15
    R4_V_ADD_F32_E32     6, R_VSRC(6), 16
    R4_V_ADD_F32_E32     7, R_VSRC(7), 17
    R4_V_ADD_F32_E32     8, R_VSRC(8), 18
    R4_V_ADD_F32_E32     9, R_VSRC(9), 19

    ; Wave 1 lane 0 (tid == 32) writes 8 sums to LDS[0..31]
    R4_V_CMP_EQ_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%skip_w1
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_DS_STORE_B32      45, 1, 0
    R4_DS_STORE_B32      45, 2, 4
    R4_DS_STORE_B32      45, 4, 8
    R4_DS_STORE_B32      45, 5, 12
    R4_DS_STORE_B32      45, 6, 16
    R4_DS_STORE_B32      45, 7, 20
    R4_DS_STORE_B32      45, 8, 24
    R4_DS_STORE_B32      45, 9, 28
    R4_S_WAIT_DSCNT      0
%%skip_w1:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER
%endmacro

%macro SWIGLU_OUT 2                 ; gate_v, up_v -> gate_v = silu(gate_v) * up_v
    R4_V_MUL_F32_LIT     44, 0xBFB8AA3B, %1
    R4_V_EXP_F32_E32     44, R_VSRC(44)
    R4_V_ADD_F32_E32     44, R_F1, 44
    R4_V_RCP_F32_E32     44, R_VSRC(44)
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), 44
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %2
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..511)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W_gate, s[8:9]=W_up, s[10:11]=x0
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride (2048), s25=x_stride (2560)
    R4_S_WAIT_KMCNT      0

    ; Move x0 to s[16:17] so s[6:7]=W_gate and s[8:9]=W_up stay clean
    R4_S_MOV_B32         16, 10
    R4_S_MOV_B32         17, 11

    ; W_gate += row * 1152, W_up += row * 1152 (K=2048 -> 64 blocks * 18B = 1152B/row)
    R4_S_MOV_B32_LIT     12, 1152
    R4_S_MUL_I32         13, 2, 12
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; 8 x_q8_1 pointers: s[16:17], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31], s[32:33], s[34:35]
    R4_S_ADD_CO_U32      18, 16, 25
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 25
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 25
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      28, 22, 25
    R4_S_ADD_CO_CI_U32   29, 23, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 25
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 25
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 25
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)

    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0xC1000000             ; -8.0f

    R4_V_MUL_LO_U32      10, R_VSRC(0), R_IMM(40)   ; v10 = tid * 40 (preserved across passes!)
    R4_V_MUL_LO_U32      12, R_VSRC(0), R_IMM(18)   ; v12 = tid * 18 (preserved across passes!)

    ; === PASS 1: Gate projection (W_gate in s[6:7]) ===
    SHEXP_PASS           6

    ; Wave 0 lane 0 combines Wave 0 + Wave 1 gate sums and saves to LDS[32..63]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_g0
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_DS_LOAD_B32       11, 45, 0
    R4_DS_LOAD_B32       13, 45, 4
    R4_DS_LOAD_B32       14, 45, 8
    R4_DS_LOAD_B32       15, 45, 12
    R4_DS_LOAD_B32       16, 45, 16
    R4_DS_LOAD_B32       17, 45, 20
    R4_DS_LOAD_B32       18, 45, 24
    R4_DS_LOAD_B32       19, 45, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 13
    R4_V_ADD_F32_E32     4, R_VSRC(4), 14
    R4_V_ADD_F32_E32     5, R_VSRC(5), 15
    R4_V_ADD_F32_E32     6, R_VSRC(6), 16
    R4_V_ADD_F32_E32     7, R_VSRC(7), 17
    R4_V_ADD_F32_E32     8, R_VSRC(8), 18
    R4_V_ADD_F32_E32     9, R_VSRC(9), 19
    R4_DS_STORE_B32      45, 1, 32
    R4_DS_STORE_B32      45, 2, 36
    R4_DS_STORE_B32      45, 4, 40
    R4_DS_STORE_B32      45, 5, 44
    R4_DS_STORE_B32      45, 6, 48
    R4_DS_STORE_B32      45, 7, 52
    R4_DS_STORE_B32      45, 8, 56
    R4_DS_STORE_B32      45, 9, 60
    R4_S_WAIT_DSCNT      0
.skip_g0:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER

    ; === PASS 2: Up projection (W_up in s[8:9]) ===
    SHEXP_PASS           8

    ; Wave 0 lane 0 combines up, loads gate from LDS[32..63], computes SwiGLU, stores out[0..7, row]!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_DS_LOAD_B32       11, 45, 0                  ; w1 up[0..7]
    R4_DS_LOAD_B32       13, 45, 4
    R4_DS_LOAD_B32       14, 45, 8
    R4_DS_LOAD_B32       15, 45, 12
    R4_DS_LOAD_B32       16, 45, 16
    R4_DS_LOAD_B32       17, 45, 20
    R4_DS_LOAD_B32       18, 45, 24
    R4_DS_LOAD_B32       19, 45, 28
    R4_DS_LOAD_B32       20, 45, 32                 ; gate[0..7]
    R4_DS_LOAD_B32       21, 45, 36
    R4_DS_LOAD_B32       22, 45, 40
    R4_DS_LOAD_B32       23, 45, 44
    R4_DS_LOAD_B32       24, 45, 48
    R4_DS_LOAD_B32       25, 45, 52
    R4_DS_LOAD_B32       26, 45, 56
    R4_DS_LOAD_B32       27, 45, 60
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     1, R_VSRC(1), 11           ; up[0]
    R4_V_ADD_F32_E32     2, R_VSRC(2), 13           ; up[1]
    R4_V_ADD_F32_E32     4, R_VSRC(4), 14           ; up[2]
    R4_V_ADD_F32_E32     5, R_VSRC(5), 15           ; up[3]
    R4_V_ADD_F32_E32     6, R_VSRC(6), 16           ; up[4]
    R4_V_ADD_F32_E32     7, R_VSRC(7), 17           ; up[5]
    R4_V_ADD_F32_E32     8, R_VSRC(8), 18           ; up[6]
    R4_V_ADD_F32_E32     9, R_VSRC(9), 19           ; up[7]

    SWIGLU_OUT           20, 1
    SWIGLU_OUT           21, 2
    SWIGLU_OUT           22, 4
    SWIGLU_OUT           23, 5
    SWIGLU_OUT           24, 6
    SWIGLU_OUT           25, 7
    SWIGLU_OUT           26, 8
    SWIGLU_OUT           27, 9

    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  45, 20, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  45, 21, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  45, 22, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  45, 23, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  45, 24, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  45, 25, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  45, 26, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  45, 27, 4, 0
.done:
    R4_S_ENDPGM
