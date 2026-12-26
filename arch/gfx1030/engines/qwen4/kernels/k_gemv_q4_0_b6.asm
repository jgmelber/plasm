; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_gemv_q4_0_b6.asm - RDNA4 (gfx1201) B64 4/5/6-Token DP4A Q4_0xQ8_1
; Reads Q4_0 weights ONCE for all n_tok (4..6) tokens! 3+3 overlapped x-loads
; keep VGPRs = 40 (strictly <= 48 VGPR occupancy cliff!).
;
; Kernarg (48B):
;   +0x00: u64 y_base, +0x08: u64 W_q4_0, +0x10: u64 x_q8_1_base
;   +0x18: u32 M, +0x1C: u32 K (K%512==0)
;   +0x20: u32 y_stride, +0x24: u32 x_stride, +0x28: u32 n_tok (4, 5, or 6)
; Launch: block_x = 32, grid_x = M * 32 (1 Wave32 per row, up to 6 tokens/wave)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 40, 0, 0x80
times (256 - 64) db 0

%macro Q4_B6_TOK 4                  ; acc_v, dxsx_base_v, qxlo_base_v, qxhi_base_v
    R4_V_DOT4_I32_I8     38, R_VSRC(16), R_VSRC(%3 + 0), R_IMM(0)
    R4_V_DOT4_I32_I8     38, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(38)
    R4_V_DOT4_I32_I8     38, R_VSRC(18), R_VSRC(%4 + 0), R_VSRC(38)
    R4_V_DOT4_I32_I8     38, R_VSRC(19), R_VSRC(%4 + 1), R_VSRC(38)
    R4_V_CVT_F32_I32_E32 38, R_VSRC(38)
    R4_V_MUL_F32_E32     38, R_VSRC(%2 + 0), 38
    R4_V_FMAC_F32_E32    38, R_FN4, (%2 + 1)
    R4_V_FMAC_F32_E32    %1, R_VSRC(14), 38
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    R4_S_LOAD_B128       24, 0, 32                  ; s24=y_stride, s25=x_stride, s26=n_tok
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         27, 26                     ; s27 = n_tok (4, 5, or 6)
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F             ; nibble mask

    R4_S_LSHR_B32        12, 11, R_IMM(5)           ; K / 32
    R4_S_MUL_I32         13, 12, R_IMM(18)          ; row_bytes
    R4_S_LSHR_B32        12, 11, R_IMM(9)           ; n_iters = K / 512

    R4_S_MUL_I32         14, 2, 13
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; 6 x_q8_1 pointers: s[8:9], s[18:19], s[20:21], s[22:23], s[28:29], s[30:31]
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

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 288
    R4_S_MOV_B32_LIT     17, 640

    ; Zero 6 token accumulators (v1..v6)
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(0)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)

    ; Per-lane offsets: sub_blk = lane >> 1 -> v38
    R4_V_LSHRREV_B32_E32 38, R_IMM(1), 0
    R4_V_MUL_LO_U32      10, R_VSRC(38), R_IMM(40)  ; dx_off
    R4_V_MUL_LO_U32      12, R_VSRC(38), R_IMM(18)  ; dw_off
    R4_V_AND_B32_E32     38, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 38, R_IMM(3), 38           ; sub_lane * 8
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 38
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11         ; qx_off
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 38
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13         ; qw_off

.blk_loop:
    ; Phase 1: Load W_q4_0 ONCE + tokens 0, 1, 2
    R4_GLOBAL_LOAD_U16   14, 12, 6, 0
    R4_GLOBAL_LOAD_B64   16, 13, 6, 0
    R4_GLOBAL_LOAD_B64   20, 10, 8, 0
    R4_GLOBAL_LOAD_B64   22, 11, 8, 0
    R4_GLOBAL_LOAD_B64   24, 11, 8, 16
    R4_GLOBAL_LOAD_B64   26, 10, 18, 0
    R4_GLOBAL_LOAD_B64   28, 11, 18, 0
    R4_GLOBAL_LOAD_B64   30, 11, 18, 16
    R4_GLOBAL_LOAD_B64   32, 10, 20, 0
    R4_GLOBAL_LOAD_B64   34, 11, 20, 0
    R4_GLOBAL_LOAD_B64   36, 11, 20, 16
    R4_S_WAIT_LOADCNT    0

    ; Unpack W nibbles ONCE
    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    R4_V_LSHRREV_B32_E32 18, R_IMM(4), 16
    R4_V_AND_B32_E32     18, 26, 18
    R4_V_LSHRREV_B32_E32 19, R_IMM(4), 17
    R4_V_AND_B32_E32     19, 26, 19
    R4_V_AND_B32_E32     16, 26, 16
    R4_V_AND_B32_E32     17, 26, 17

    ; Compute tok 0, then overlap-load tok 3 into v20..25!
    Q4_B6_TOK            1, 20, 22, 24
    R4_GLOBAL_LOAD_B64   20, 10, 22, 0
    R4_GLOBAL_LOAD_B64   22, 11, 22, 0
    R4_GLOBAL_LOAD_B64   24, 11, 22, 16

    ; Compute tok 1, then conditionally overlap-load tok 4 into v26..31!
    Q4_B6_TOK            2, 26, 28, 30
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .skip_ld4
    R4_GLOBAL_LOAD_B64   26, 10, 28, 0
    R4_GLOBAL_LOAD_B64   28, 11, 28, 0
    R4_GLOBAL_LOAD_B64   30, 11, 28, 16
.skip_ld4:

    ; Compute tok 2, then conditionally overlap-load tok 5 into v32..37!
    Q4_B6_TOK            3, 32, 34, 36
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .skip_ld5
    R4_GLOBAL_LOAD_B64   32, 10, 30, 0
    R4_GLOBAL_LOAD_B64   34, 11, 30, 0
    R4_GLOBAL_LOAD_B64   36, 11, 30, 16
.skip_ld5:

    R4_S_WAIT_LOADCNT    0

    ; Phase 2: Compute tok 3, (tok 4), (tok 5)
    Q4_B6_TOK            4, 20, 22, 24
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .skip_c45
    Q4_B6_TOK            5, 26, 28, 30
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .skip_c45
    Q4_B6_TOK            6, 32, 34, 36
.skip_c45:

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

    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .blk_loop

    ; Zero-LDS Wave32 DPP reduction across all 6 accumulators (1 DS wait!)
%assign _v 1
%rep 6
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     10, R_IMM(64)
    R4_DS_BPERMUTE_B32   11, 10, 1
    R4_DS_BPERMUTE_B32   12, 10, 2
    R4_DS_BPERMUTE_B32   13, 10, 3
    R4_DS_BPERMUTE_B32   14, 10, 4
    R4_DS_BPERMUTE_B32   15, 10, 5
    R4_DS_BPERMUTE_B32   16, 10, 6
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 11
    R4_V_ADD_F32_E32     2, R_VSRC(2), 12
    R4_V_ADD_F32_E32     3, R_VSRC(3), 13
    R4_V_ADD_F32_E32     4, R_VSRC(4), 14
    R4_V_ADD_F32_E32     5, R_VSRC(5), 15
    R4_V_ADD_F32_E32     6, R_VSRC(6), 16

    ; Lane 0 stores y[0..n_tok-1, row]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        17, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 1, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 2, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 3, 4, 0
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 4, 4, 0
    R4_S_CMP_GE_U32      27, R_IMM(5)
    R4_S_CBRANCH_SCC0    .done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 5, 4, 0
    R4_S_CMP_GE_U32      27, R_IMM(6)
    R4_S_CBRANCH_SCC0    .done
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  10, 6, 4, 0
.done:
    R4_S_ENDPGM
