; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_q8_b4_k256.asm - RDNA4 (gfx1201) 4-Row/Wave32 b128 K=256 B=4 Q8_0
;
; Specialized for hc_up (M=8192, K=256 = 8 Q8_0 blocks/row, 81 calls/step):
;   - 4 rows per Wave32: row_in_wave = lane >> 3 (0..3), blk = lane & 7 (0..7)
;   - 32/32 active lanes (0% idle!), ZERO K-loop, 0 B LDS, 48 VGPRs!
;   - 2x global_load_b128 per Q8_0 block (32 int8s/lane), 4x x reuse per wave!
;   - 3-step DPP reduction (0x00B1 / 0x004E / 0x0164), NO ds_bpermute!
;   - 2,048 WGs for M=8192 (4x fewer waves than 1-row/wave!)
;
; Kernarg (48B, identical to k_gemv_q8_b4.asm):
;   +0x00: u64 y_base, +0x08: u64 W_q8_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M (M%4==0), +0x1C: u32 K (==256), +0x20: u32 y_stride, +0x24: u32 x_stride
; Launch: block_x = 32, num_wg = M / 4 (grid_x = M * 8), lds_bytes = 0
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 48, 0, 0x80
times (256 - 64) db 0

; Single-pass 32-elem Q8_0 x Q8_1 dot for 1 token (no K-loop -> MUL directly):
;   v14 = d_w, v16..v19 = qw_lo, v20..v23 = qw_hi
;   %1 = out_v, %2 = dx_v, %3 = qxlo_base (4 regs), %4 = qxhi_base (4 regs)
%macro Q8_B128_1P_TOK 4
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

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg_id (base_row = wg_id * 4)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B64        24, 0, 32                  ; s24=y_stride, s25=x_stride
    R4_S_WAIT_KMCNT      0

    ; W_ptr += wg_id * (4 * 8 * 34) = wg_id * 1088
    R4_S_MOV_B32_LIT     13, 1088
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

    ; row_in_wave = lane >> 3 (0..3), blk = lane & 7 (0..7)
    R4_V_LSHRREV_B32_E32 3, R_IMM(3), 0             ; v3  = row_in_wave (0..3)
    R4_V_AND_B32_E32     11, R_IMM(7), 0            ; v11 = blk (0..7)

    ; v10 = blk * 40 (Q8_1 offset), v12 = row_in_wave * 272 + blk * 34 (Q8_0 offset)
    R4_S_MOV_B32_LIT     14, 272                    ; 8 * 34 bytes per row
    R4_V_MUL_LO_U32      10, R_VSRC(11), R_IMM(40)
    R4_V_MUL_LO_U32      12, 14, R_VSRC(3)
    R4_V_MUL_LO_U32      13, R_VSRC(11), R_IMM(34)
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 13

    ; Load W + Token 0 + Token 1 (all 256 elems in 1 pass!)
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
    Q8_B128_1P_TOK       1, 24, 26, 30
    R4_GLOBAL_LOAD_B32   24, 10, 20, 0              ; dx2
    R4_GLOBAL_LOAD_B128  26, 10, 20, 8              ; qx2_lo
    R4_GLOBAL_LOAD_B128  30, 10, 20, 24             ; qx2_hi

    Q8_B128_1P_TOK       2, 34, 36, 40
    R4_GLOBAL_LOAD_B32   34, 10, 22, 0              ; dx3
    R4_GLOBAL_LOAD_B128  36, 10, 22, 8              ; qx3_lo
    R4_GLOBAL_LOAD_B128  40, 10, 22, 24             ; qx3_hi
    R4_S_WAIT_LOADCNT    0

    Q8_B128_1P_TOK       4, 24, 26, 30
    Q8_B128_1P_TOK       5, 34, 36, 40

    ; 3-step DPP reduction within each 8-lane row group ([0..7], [8..15], [16..23], [24..31])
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

    ; Lanes with blk == 0 (lanes 0, 8, 16, 24) store y[0..3, wg_id*4 + row_in_wave]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 11
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(4)            ; (wg_id * 4) * 4 bytes
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 3            ; row_in_wave * 4 bytes (0, 4, 8, 12)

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
    R4_S_ENDPGM
