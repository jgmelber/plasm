; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-dflash2/q4_kernels/k_gemv_q4_0_b8_fast.asm - RDNA4 (gfx1201) 2-Wave b128 B=8 Q4_0
; block_x = 64 (2 Wave32s): 64 lanes x 1 Q4_0 block (32 elems) = 2048 elems/iter!
;   - ZERO K-loop for K=2048 (GDN QKVZ, QSA Q/K/V, Shexp G/U)
;   - Only 2 iters for K=4096 (ssm_out, attn_out)
;   - Reads W_q4_0 ONCE from GDDR6 for all 8 tokens!
;   - global_load_b128 for weights & Q8_1 activations, 48 VGPRs (max occupancy!)
;   - 64 bytes LDS (1 barrier at end to combine Wave 0 + Wave 1 for all 8 tokens)
;
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_q4_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (K%2048==0), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 64
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 64, 48, 0, 0x80
times (256 - 64) db 0

; Compute 32-elem Q4_0 x Q8_1 dot for 1 token:
;   v14 = d_w, v16..v19 = q_lo, v20..v23 = q_hi, s27 = -8.0f
%macro Q4_B128_TOK 4                ; acc_v, dxsx_base, qxlo_base, qxhi_base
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
    R4_V_FMAC_F32_E32    44, 27, (%2 + 1)           ; - 8.0f * sx
    R4_V_FMAC_F32_E32    %1, R_VSRC(14), 44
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

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride, s25=x_stride
    R4_S_WAIT_KMCNT      0

    ; W_ptr += row * (K / 32) * 18
    R4_S_LSHR_B32        12, 11, R_IMM(5)
    R4_S_MUL_I32         13, 12, R_IMM(18)
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; n_iters = K >> 11 (1 for K=2048, 2 for K=4096)
    R4_S_LSHR_B32        12, 11, R_IMM(11)

    ; 8 x_q8_1 pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31], s[32:33], s[34:35]
    R4_S_ADD_CO_U32      18, 8, 25
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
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

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 1152                   ; 64 * 18 bytes/iter for W
    R4_S_MOV_B32_LIT     17, 2560                   ; 64 * 40 bytes/iter for x
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0xC1000000             ; -8.0f

    ; 8 accumulators in v[1, 2, 4, 5] (tok 0..3) and v[6, 7, 8, 9] (tok 4..7) -> 48 VGPRs!
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, R_IMM(0)
    R4_V_MOV_B32_E32     9, R_IMM(0)

    R4_V_MUL_LO_U32      10, R_VSRC(0), R_IMM(40)   ; v10 = tid * 40
    R4_V_MUL_LO_U32      12, R_VSRC(0), R_IMM(18)   ; v12 = tid * 18

.blk_loop:
    ; Load W ONCE + Token 0 + Token 1
    R4_GLOBAL_LOAD_U16   14, 12, 6, 0
    R4_GLOBAL_LOAD_B128  16, 12, 6, 2
    R4_GLOBAL_LOAD_B64   24, 10, 8, 0
    R4_GLOBAL_LOAD_B128  26, 10, 8, 8
    R4_GLOBAL_LOAD_B128  30, 10, 8, 24
    R4_GLOBAL_LOAD_B64   34, 10, 18, 0
    R4_GLOBAL_LOAD_B128  36, 10, 18, 8
    R4_GLOBAL_LOAD_B128  40, 10, 18, 24
    R4_S_WAIT_LOADCNT    0

    ; Unpack W ONCE -> v14 (d_w), v16..v19 (q_lo), v20..v23 (q_hi)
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

    ; Double-buffered 2-token streaming over unpacked W!
    Q4_B128_TOK          1, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 20, 0              ; tok 2
    R4_GLOBAL_LOAD_B128  26, 10, 20, 8
    R4_GLOBAL_LOAD_B128  30, 10, 20, 24

    Q4_B128_TOK          2, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 22, 0              ; tok 3
    R4_GLOBAL_LOAD_B128  36, 10, 22, 8
    R4_GLOBAL_LOAD_B128  40, 10, 22, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_TOK          4, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 28, 0              ; tok 4
    R4_GLOBAL_LOAD_B128  26, 10, 28, 8
    R4_GLOBAL_LOAD_B128  30, 10, 28, 24

    Q4_B128_TOK          5, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 30, 0              ; tok 5
    R4_GLOBAL_LOAD_B128  36, 10, 30, 8
    R4_GLOBAL_LOAD_B128  40, 10, 30, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_TOK          6, 24, 26, 30
    R4_GLOBAL_LOAD_B64   24, 10, 32, 0              ; tok 6
    R4_GLOBAL_LOAD_B128  26, 10, 32, 8
    R4_GLOBAL_LOAD_B128  30, 10, 32, 24

    Q4_B128_TOK          7, 34, 36, 40
    R4_GLOBAL_LOAD_B64   34, 10, 34, 0              ; tok 7
    R4_GLOBAL_LOAD_B128  36, 10, 34, 8
    R4_GLOBAL_LOAD_B128  40, 10, 34, 24
    R4_S_WAIT_LOADCNT    0

    Q4_B128_TOK          8, 24, 26, 30
    Q4_B128_TOK          9, 34, 36, 40

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC0    .reduce

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 17
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 17
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 17
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 17
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 17
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 17
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 17
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_BRANCH          .blk_loop

.reduce:
    DPP_RED4             1, 2, 4, 5
    DPP_RED4             6, 7, 8, 9
    R4_V_MOV_B32_E32     10, R_IMM(64)
    R4_DS_BPERMUTE_B32   11, 10, 1
    R4_DS_BPERMUTE_B32   12, 10, 2
    R4_DS_BPERMUTE_B32   13, 10, 4
    R4_DS_BPERMUTE_B32   14, 10, 5
    R4_DS_BPERMUTE_B32   15, 10, 6
    R4_DS_BPERMUTE_B32   16, 10, 7
    R4_DS_BPERMUTE_B32   17, 10, 8
    R4_DS_BPERMUTE_B32   18, 10, 9
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 12
    R4_V_ADD_F32_E32     4, R_VSRC(4), 13
    R4_V_ADD_F32_E32     5, R_VSRC(5), 14
    R4_V_ADD_F32_E32     6, R_VSRC(6), 15
    R4_V_ADD_F32_E32     7, R_VSRC(7), 16
    R4_V_ADD_F32_E32     8, R_VSRC(8), 17
    R4_V_ADD_F32_E32     9, R_VSRC(9), 18

    ; Wave 1 lane 0 (tid == 32) writes 8 sums to LDS[0..31]
    R4_V_CMP_EQ_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_w1
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_STORE_B32      10, 1, 0
    R4_DS_STORE_B32      10, 2, 4
    R4_DS_STORE_B32      10, 4, 8
    R4_DS_STORE_B32      10, 5, 12
    R4_DS_STORE_B32      10, 6, 16
    R4_DS_STORE_B32      10, 7, 20
    R4_DS_STORE_B32      10, 8, 24
    R4_DS_STORE_B32      10, 9, 28
    R4_S_WAIT_DSCNT      0
.skip_w1:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER

    ; Wave 0 lane 0 (tid == 0) reads LDS[0..31], adds, and stores y[0..7, row]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B32       11, 10, 0
    R4_DS_LOAD_B32       12, 10, 4
    R4_DS_LOAD_B32       13, 10, 8
    R4_DS_LOAD_B32       14, 10, 12
    R4_DS_LOAD_B32       15, 10, 16
    R4_DS_LOAD_B32       16, 10, 20
    R4_DS_LOAD_B32       17, 10, 24
    R4_DS_LOAD_B32       18, 10, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 12
    R4_V_ADD_F32_E32     4, R_VSRC(4), 13
    R4_V_ADD_F32_E32     5, R_VSRC(5), 14
    R4_V_ADD_F32_E32     6, R_VSRC(6), 15
    R4_V_ADD_F32_E32     7, R_VSRC(7), 16
    R4_V_ADD_F32_E32     8, R_VSRC(8), 17
    R4_V_ADD_F32_E32     9, R_VSRC(9), 18

    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 1, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 2, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 4, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 5, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 6, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 7, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 8, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 9, 4, 0
.done:
    R4_S_ENDPGM
