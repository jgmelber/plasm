; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_q8_b4_k8192.asm - RDNA4 (gfx1201) 8-Wave b128 K=8192 B=4 Q8_0
;
; Specialized for hc_dn (M=256/260, K=8192 = 256 Q8_0 blocks/row, 81 calls/step):
;   - block_x = 256 (8 Wave32s): 256 lanes x 1 Q8_0 block (32 elems) = ALL 8192 elems!
;   - ZERO K-loop! 256/260 WGs x 8 waves = 2,048/2,080 waves (~32 waves/CU!)
;   - 2x global_load_b128 for weights & Q8_1 activations, 48 VGPRs!
;   - 128 B LDS (1 barrier + 8-lane Wave0 DPP reduction across the 8 waves)
;
; Kernarg (48B, identical to k_gemv_q8_b4.asm):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (==8192), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 256, num_wg = M (grid_x = M * 256), lds_bytes = 128
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 128, 48, 0, 0x80
times (256 - 64) db 0

; Single-pass 32-elem Q8_0 x Q8_1 dot for 1 token (no K-loop -> MUL directly):
;   v14 = d_w, v16..v19 = qw_lo, v20..v23 = qw_hi
;   %1 = out_v, %2 = dx_v, %3 = qxlo_base (4 regs), %4 = qxhi_base (4 regs)
%macro Q8_B128_8W_TOK 4
    R4_V_DOT4_I32_I8     44, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     44, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(18), R_VSRC(%3 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(19), R_VSRC(%3 + 3), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(20), R_VSRC(%4 + 0), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(21), R_VSRC(%4 + 1), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(22), R_VSRC(%4 + 2), R_VSRC(44)
    R4_V_DOT4_I32_I8     44, R_VSRC(23), R_VSRC(%4 + 3), R_VSRC(44)
    R4_V_CVT_F32_I32_E32 44, R_VSRC(44)
    R4_V_MUL_F32_E32     45, R_VSRC(14), %2
    R4_V_MUL_F32_E32     %1, R_VSRC(45), 44
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride, s25=x_stride
    R4_S_WAIT_KMCNT      0

    ; W_ptr += row * (256 * 34) = row * 8704
    R4_S_MOV_B32_LIT     13, 8704
    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Token 1, 2, 3 x pointers
    R4_S_ADD_CO_U32      18, 8, 25
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 25
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 25
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)

    ; Each lane tid (0..255) owns 1 Q8_0 block (34B) & 1 Q8_1 block (40B)
    R4_V_MUL_LO_U32      10, R_VSRC(0), R_IMM(40)   ; v10 = tid * 40
    R4_V_MUL_LO_U32      12, R_VSRC(0), R_IMM(34)   ; v12 = tid * 34

    ; Load W + Token 0 + Token 1 (ALL 8192 elems in 1 pass!)
    R4_GLOBAL_LOAD_U16   14, 12, 6, 0               ; d_w
    R4_GLOBAL_LOAD_B128  16, 12, 6, 2               ; qw_lo[0..3]
    R4_GLOBAL_LOAD_B128  20, 12, 6, 18              ; qw_hi[0..3]
    R4_GLOBAL_LOAD_B32   24, 10, 8, 0               ; dx0
    R4_GLOBAL_LOAD_B128  26, 10, 8, 8               ; qx0_lo
    R4_GLOBAL_LOAD_B128  30, 10, 8, 24              ; qx0_hi
    R4_GLOBAL_LOAD_B32   34, 10, 18, 0              ; dx1
    R4_GLOBAL_LOAD_B128  36, 10, 18, 8              ; qx1_lo
    R4_GLOBAL_LOAD_B128  40, 10, 18, 24             ; qx1_hi
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)

    ; Compute Token 0, issue Token 2 loads while computing Token 1
    Q8_B128_8W_TOK       1, 24, 26, 30
    R4_GLOBAL_LOAD_B32   24, 10, 20, 0              ; dx2
    R4_GLOBAL_LOAD_B128  26, 10, 20, 8              ; qx2_lo
    R4_GLOBAL_LOAD_B128  30, 10, 20, 24             ; qx2_hi

    Q8_B128_8W_TOK       2, 34, 36, 40
    R4_GLOBAL_LOAD_B32   34, 10, 22, 0              ; dx3
    R4_GLOBAL_LOAD_B128  36, 10, 22, 8              ; qx3_lo
    R4_GLOBAL_LOAD_B128  40, 10, 22, 24             ; qx3_hi
    R4_S_WAIT_LOADCNT    0

    Q8_B128_8W_TOK       4, 24, 26, 30
    Q8_B128_8W_TOK       5, 34, 36, 40

    ; Interleaved Wave32 DPP reduction for all 4 tokens within each of the 8 waves
    R4_V_ADD_F32_DPP     1, 1, 1, 0x00B1
    R4_V_ADD_F32_DPP     2, 2, 2, 0x00B1
    R4_V_ADD_F32_DPP     4, 4, 4, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     1, 1, 1, 0x004E
    R4_V_ADD_F32_DPP     2, 2, 2, 0x004E
    R4_V_ADD_F32_DPP     4, 4, 4, 0x004E
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0164
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0164
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0164
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0164
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0168
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0168
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0168
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0168
    R4_V_MOV_B32_E32     10, R_IMM(64)
    R4_DS_BPERMUTE_B32   11, 10, 1
    R4_DS_BPERMUTE_B32   12, 10, 2
    R4_DS_BPERMUTE_B32   13, 10, 4
    R4_DS_BPERMUTE_B32   14, 10, 5
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 12
    R4_V_ADD_F32_E32     4, R_VSRC(4), 13
    R4_V_ADD_F32_E32     5, R_VSRC(5), 14

    ; Lane 0 of each wave ((tid & 31) == 0) writes its 4 token sums to LDS[wave_id*4 + tok*32]
    R4_V_AND_B32_E32     10, R_IMM(31), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 10
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_V_LSHRREV_B32_E32 10, R_IMM(5), 0            ; wave_id (0..7)
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10           ; wave_id * 4
    R4_DS_STORE_B32      10, 1, 0
    R4_DS_STORE_B32      10, 2, 32
    R4_DS_STORE_B32      10, 4, 64
    R4_DS_STORE_B32      10, 5, 96
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_S_BARRIER

    ; Wave 0 lanes 0..7 (tid < 8) load all 8 waves' sums, DPP-reduce, lane 0 stores!
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; vcc = (8 > v0) => tid < 8
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 0            ; tid * 4 (0..28)
    R4_DS_LOAD_B32       1, 10, 0
    R4_DS_LOAD_B32       2, 10, 32
    R4_DS_LOAD_B32       4, 10, 64
    R4_DS_LOAD_B32       5, 10, 96
    R4_S_WAIT_DSCNT      0

    ; 3-step DPP reduction across lanes 0..7
    R4_V_ADD_F32_DPP     1, 1, 1, 0x00B1
    R4_V_ADD_F32_DPP     2, 2, 2, 0x00B1
    R4_V_ADD_F32_DPP     4, 4, 4, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     1, 1, 1, 0x004E
    R4_V_ADD_F32_DPP     2, 2, 2, 0x004E
    R4_V_ADD_F32_DPP     4, 4, 4, 0x004E
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0164
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0164
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0164
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0164

    ; Lane 0 (tid == 0) stores y[0..3, row]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_S_LSHL_B32        17, 2, R_IMM(2)            ; row * 4
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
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
.done:
    R4_S_ENDPGM
