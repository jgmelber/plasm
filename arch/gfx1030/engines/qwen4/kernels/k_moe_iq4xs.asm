; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_iq4xs.asm - RDNA4 (gfx1201) DP4A Batched 8-Expert IQ4_XS
; Uses hardware V_DOT4_I32_I8 (IQ4_XS x Q8_1) with 2 passes/super-block!
; GGML IQ4_XS super-block (256 elems, 136 bytes):
;   +0: fp16 d, +2: u16 scales_h, +4: u8 scales_l[4], +8: u8 qs[128]
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 56, 0, 32, 0, 0x80
times (256 - 64) db 0

; Process 4 sub-blocks (half 0 = sub 0..3, half 1 = sub 4..7) in 1 pass!
;   v15 = byte LUT (kvalues_iq4nl[lane] & 0xFF) in lanes 0..15
;   v21 = sb*16 + (l&3)*4        (qs4 offset within half's 64 bytes)
;   v22 = (l >> 2) * 4           (nibble shift: 0 for l=0..3, 4 for l=4..7)
;   v23 = sb * 40                (dx offset within half's 160 bytes)
;   v24 = sb * 40 + 8 + l * 4    (qx offset within half's 160 bytes)
;   v25 = sb * 4                 (scales_l nibble shift)
;   v26 = sb * 2                 (scales_h 2-bit shift)
;   v27 = 32                     (constant 32)
%macro IQ4XS_DP4A_HALF 1
    %assign _h (%1)
    %assign _qoff (8 + _h * 64)
    %assign _xoff (_h * 160)

    R4_GLOBAL_LOAD_B32   6, 21, 6, _qoff            ; v6 = qs4
    R4_GLOBAL_LOAD_B32   7, 23, 8, _xoff            ; v7 = dx (f32)
    R4_GLOBAL_LOAD_B32   8, 24, 8, _xoff            ; v8 = qx (i8x4)

    ; Compute dl = d * (ls - 32) while VMEM loads are in flight!
    %if _h == 0
        R4_V_MOV_B32_E32 9, 21                      ; scales_l
        R4_V_MOV_B32_E32 10, 20                     ; scales_h
    %else
        R4_S_LSHR_B32    24, 21, R_IMM(16)
        R4_S_LSHR_B32    25, 20, R_IMM(8)
        R4_V_MOV_B32_E32 9, 24
        R4_V_MOV_B32_E32 10, 25
    %endif
    R4_V_LSHRREV_B32_E32 9, R_VSRC(25), 9
    R4_V_AND_B32_E32     9, R_IMM(15), 9
    R4_V_LSHRREV_B32_E32 10, R_VSRC(26), 10
    R4_V_AND_B32_E32     10, R_IMM(3), 10
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 10
    R4_V_OR_B32_E32      9, R_VSRC(9), 10           ; ls (0..63)
    R4_V_SUB_NC_U32_E32  9, R_VSRC(9), 27           ; ls - 32
    R4_V_CVT_F32_I32_E32 9, R_VSRC(9)
    R4_V_MUL_F32_E32     9, R_VSRC(4), 9            ; v9 = dl = d * (ls - 32)

    R4_S_WAIT_LOADCNT    0

    ; Shift to low or high nibbles, then 4x ds_bpermute_b32 byte LUT lookup!
    R4_V_LSHRREV_B32_E32 6, R_VSRC(22), 6
    R4_V_AND_B32_E32     10, R_IMM(15), 6
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   11, 10, 15                 ; byte 0

    R4_V_BFE_U32         10, R_VSRC(6), R_IMM(8), R_IMM(4)
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   12, 10, 15                 ; byte 1

    R4_V_BFE_U32         10, R_VSRC(6), R_IMM(16), R_IMM(4)
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   13, 10, 15                 ; byte 2

    R4_V_BFE_U32         10, R_VSRC(6), R_IMM(24), R_IMM(4)
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   14, 10, 15                 ; byte 3

    R4_S_WAIT_DSCNT      0

    ; Pack 4 signed bytes into v11 (i8x4) and execute DP4A!
    R4_V_LSHLREV_B32_E32 12, R_IMM(8), 12
    R4_V_OR_B32_E32      11, R_VSRC(11), 12
    R4_V_LSHLREV_B32_E32 13, R_IMM(16), 13
    R4_V_OR_B32_E32      11, R_VSRC(11), 13
    R4_V_LSHLREV_B32_E32 14, R_IMM(24), 14
    R4_V_OR_B32_E32      11, R_VSRC(11), 14

    R4_V_DOT4_I32_I8     11, R_VSRC(11), R_VSRC(8), R_IMM(0)
    R4_V_CVT_F32_I32_E32 11, R_VSRC(11)
    R4_V_MUL_F32_E32     9, R_VSRC(9), 7            ; dl * dx
    R4_V_FMAC_F32_E32    1, R_VSRC(9), 11
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B128       28, 0, 32
    R4_S_LOAD_B64        32, 0, 48
    R4_S_WAIT_KMCNT      0

    ; Build 16-entry uint8 (signed int8 bit-pattern) kvalues_iq4nl LUT in v15!
    R4_S_MOV_B32_LIT     24, 0xBFAD9881
    R4_S_MOV_B32_LIT     25, 0xF6EADDCF
    R4_S_MOV_B32_LIT     26, 0x26190D01
    R4_S_MOV_B32_LIT     27, 0x71594535
    R4_V_LSHRREV_B32_E32 14, R_IMM(2), 0
    R4_V_MOV_B32_E32     11, 25
    R4_V_MOV_B32_E32     12, 26
    R4_V_MOV_B32_E32     13, 27
    R4_V_MOV_B32_E32     15, 24
    R4_V_CMP_EQ_U32_E32  R_IMM(1), 14
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 11
    R4_V_CMP_EQ_U32_E32  R_IMM(2), 14
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 12
    R4_V_CMP_EQ_U32_E32  R_IMM(3), 14
    R4_V_CNDMASK_B32_E32 15, R_VSRC(15), 13
    R4_V_AND_B32_E32     14, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 14
    R4_V_BFE_U32         15, R_VSRC(15), R_VSRC(14), R_IMM(8) ; low 8 bits (unsigned 0..255 = raw i8 byte!)

    R4_S_MOV_B32         40, 6
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32         42, 8
    R4_S_MOV_B32         43, 9

    R4_S_LSHR_B32        12, 31, R_IMM(8)
    R4_S_MOV_B32_LIT     16, 136
    R4_S_MOV_B32_LIT     17, 320
    R4_S_MUL_I32         13, 12, 16
    R4_S_MUL_I32         44, 12, 17

    ; Per-lane offsets (sb = lane >> 3 in 0..3, l = lane & 7 in 0..7)
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_LSHRREV_B32_E32 16, R_IMM(3), 0            ; sb = 0..3
    R4_V_AND_B32_E32     17, R_IMM(7), 0            ; l  = 0..7
    R4_V_LSHLREV_B32_E32 21, R_IMM(4), 16           ; sb * 16
    R4_V_AND_B32_E32     18, R_IMM(3), 17           ; l & 3
    R4_V_LSHLREV_B32_E32 18, R_IMM(2), 18           ; (l & 3) * 4
    R4_V_ADD_NC_U32_E32  21, R_VSRC(21), 18         ; v21 = sb*16 + (l&3)*4
    R4_V_LSHRREV_B32_E32 22, R_IMM(2), 17           ; l >> 2 (0 or 1)
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22           ; v22 = (l >> 2) * 4
    R4_V_MUL_LO_U32      23, R_VSRC(16), R_IMM(40)  ; v23 = sb * 40
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 17           ; l * 4
    R4_V_ADD_NC_U32_E32  24, R_IMM(8), 24           ; l * 4 + 8
    R4_V_ADD_NC_U32_E32  24, R_VSRC(23), 24         ; v24 = sb * 40 + 8 + l * 4
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 16           ; v25 = sb * 4
    R4_V_LSHLREV_B32_E32 26, R_IMM(1), 16           ; v26 = sb * 2
    R4_V_MOV_B32_E32     27, R_IMM(32)              ; v27 = 32
    R4_V_MOV_B32_E32     20, R_IMM(0)               ; v20 = total_acc

    R4_S_OR_B32          36, 28, 29
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_down

    R4_S_LSHR_B32        47, 2, R_IMM(12)
    R4_S_LSHL_B32        14, 47, R_IMM(5)
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_MUL_I32         14, 47, 44
    R4_S_ADD_CO_U32      42, 42, 14
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_LSHR_B32        34, 2, R_IMM(9)
    R4_S_AND_B32         34, 34, R_IMM(7)
    R4_S_MOV_B32_LIT     38, 511
    R4_S_AND_B32         38, 2, 38
    R4_S_MUL_I32         39, 38, 13
    R4_S_ADD_CO_U32      45, 34, R_IMM(1)
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_BRANCH          .exp_loop

.mode_down:
    R4_S_LSHR_B32        47, 2, R_IMM(11)
    R4_S_LSHL_B32        14, 47, R_IMM(5)
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 14
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_LSHL_B32        14, 44, R_IMM(3)
    R4_S_MUL_I32         14, 47, 14
    R4_S_ADD_CO_U32      42, 42, 14
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_MOV_B32_LIT     38, 2047
    R4_S_AND_B32         38, 2, 38
    R4_S_MOV_B32         34, R_IMM(0)
    R4_S_MUL_I32         39, 38, 13
    R4_S_MOV_B32         45, 32
    R4_S_MOV_B32         46, R_IMM(1)

.exp_loop:
    R4_S_LSHL_B32        36, 34, R_IMM(2)
    R4_S_ADD_CO_U32      48, 10, 36
    R4_S_ADD_CO_CI_U32   49, 11, R_IMM(0)
    R4_S_LOAD_B32        35, 48, 0

    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_w_load
    R4_S_ADD_CO_U32      48, 28, 36
    R4_S_ADD_CO_CI_U32   49, 29, R_IMM(0)
    R4_S_LOAD_B32        37, 48, 0
.no_w_load:
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         14, 35, 33
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         8, 42
    R4_S_MOV_B32         9, 43
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .x_ready
    R4_S_MUL_I32         14, 34, 44
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
.x_ready:

    R4_S_MOV_B32         15, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(0)

.sb_loop:
    R4_S_LOAD_B64        20, 6, 0
    R4_S_WAIT_KMCNT      0
    R4_V_CVT_F32_F16_E32 4, 20
    R4_S_LSHR_B32        20, 20, R_IMM(16)

    IQ4XS_DP4A_HALF 0
    IQ4XS_DP4A_HALF 1

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 17
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, 12
    R4_S_CBRANCH_SCC1    .sb_loop

    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_exps
    R4_V_FMAC_F32_E32    20, 37, 1

    R4_S_ADD_CO_U32      34, 34, R_IMM(1)
    R4_S_CMP_LT_U32      34, 45
    R4_S_CBRANCH_SCC1    .exp_loop

    R4_V_MOV_B32_E32     1, R_VSRC(20)

.done_exps:
    R4_WAVE32_SUM_F32    1, 7

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  2, 1, 4, 0
    R4_S_ENDPGM
