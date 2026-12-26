; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_gu_iq4xs_b128.asm - RDNA4 (gfx1201) R=1 b128 MoE IQ4_XS GU
; 8 lanes/SB (1 lane = 1 sub-block of 32 elems), 4 SBs/iter (2 iters for K=2048),
; global_load_b64 (header) + global_load_b128 (qs & x_q8), 40 VGPRs (<= 48 cliff!).
; Same 64-byte kernarg ABI as k_moe_gu_q4k_b128.asm.
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
RDNA4_KERNEL_DESC 256, 64, 0, 40, 0, 0x80
times (256 - 64) db 0

; Unpack 4 nibbles of a dword (at bit shift %2 = 0 or 4) via 16-entry LUT in v7 -> v32 (i8x4)
; Clobbers v31..v35
%macro IQ4_UNPACK4 2                ; qs_v, is_hi (0 or 1)
    %if (%2) == 0
        R4_V_AND_B32_E32     31, R_IMM(15), %1
        R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31
        R4_DS_BPERMUTE_B32   32, 31, 7
        R4_V_BFE_U32         31, R_VSRC(%1), R_IMM(8), R_IMM(4)
        R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31
        R4_DS_BPERMUTE_B32   33, 31, 7
        R4_V_BFE_U32         31, R_VSRC(%1), R_IMM(16), R_IMM(4)
        R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31
        R4_DS_BPERMUTE_B32   34, 31, 7
        R4_V_BFE_U32         31, R_VSRC(%1), R_IMM(24), R_IMM(4)
        R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31
        R4_DS_BPERMUTE_B32   35, 31, 7
    %else
        R4_V_BFE_U32         31, R_VSRC(%1), R_IMM(4), R_IMM(4)
        R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31
        R4_DS_BPERMUTE_B32   32, 31, 7
        R4_V_BFE_U32         31, R_VSRC(%1), R_IMM(12), R_IMM(4)
        R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31
        R4_DS_BPERMUTE_B32   33, 31, 7
        R4_V_BFE_U32         31, R_VSRC(%1), R_IMM(20), R_IMM(4)
        R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31
        R4_DS_BPERMUTE_B32   34, 31, 7
        R4_V_BFE_U32         31, R_VSRC(%1), R_IMM(28), R_IMM(4)
        R4_V_LSHLREV_B32_E32 31, R_IMM(2), 31
        R4_DS_BPERMUTE_B32   35, 31, 7
    %endif
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 33, R_IMM(8), 33
    R4_V_OR_B32_E32      32, R_VSRC(32), 33
    R4_V_LSHLREV_B32_E32 34, R_IMM(16), 34
    R4_V_OR_B32_E32      32, R_VSRC(32), 34
    R4_V_LSHLREV_B32_E32 35, R_IMM(24), 35
    R4_V_OR_B32_E32      32, R_VSRC(32), 35
%endmacro

%macro IQ4XS_COMP 3                 ; H_vbase(20), Q_vbase(24), acc_v
    ; Unpack d (f16) -> v30, scales_h (high 16 bits of H[0]), scales_l (H[1])
    R4_V_CVT_F32_F16_E32 30, R_VSRC(%1)
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), %1          ; scales_h
    R4_V_LSHRREV_B32_E32 32, R_VSRC(4), (%1 + 1)    ; scales_l >> (4*b)
    R4_V_AND_B32_E32     32, R_IMM(15), 32
    R4_V_LSHRREV_B32_E32 31, R_VSRC(5), 31          ; scales_h >> (2*b)
    R4_V_AND_B32_E32     31, R_IMM(3), 31
    R4_V_LSHLREV_B32_E32 31, R_IMM(4), 31
    R4_V_OR_B32_E32      32, R_VSRC(32), 31         ; ls (0..63)
    R4_V_SUB_NC_U32_E32  32, R_VSRC(32), 6          ; ls - 32
    R4_V_CVT_F32_I32_E32 32, R_VSRC(32)
    R4_V_MUL_F32_E32     30, R_VSRC(30), 32         ; v30 = dl = d * (ls - 32)
    R4_V_MUL_F32_E32     30, R_VSRC(30), 8          ; v30 = dl * dx

    ; 16 low-nibble elements -> qx_lo (v12..v15)
    IQ4_UNPACK4          (%2 + 0), 0
    R4_V_DOT4_I32_I8     36, R_VSRC(12), R_VSRC(32), R_IMM(0)
    IQ4_UNPACK4          (%2 + 1), 0
    R4_V_DOT4_I32_I8     36, R_VSRC(13), R_VSRC(32), R_VSRC(36)
    IQ4_UNPACK4          (%2 + 2), 0
    R4_V_DOT4_I32_I8     36, R_VSRC(14), R_VSRC(32), R_VSRC(36)
    IQ4_UNPACK4          (%2 + 3), 0
    R4_V_DOT4_I32_I8     36, R_VSRC(15), R_VSRC(32), R_VSRC(36)

    ; 16 high-nibble elements -> qx_hi (v16..v19)
    IQ4_UNPACK4          (%2 + 0), 1
    R4_V_DOT4_I32_I8     36, R_VSRC(16), R_VSRC(32), R_VSRC(36)
    IQ4_UNPACK4          (%2 + 1), 1
    R4_V_DOT4_I32_I8     36, R_VSRC(17), R_VSRC(32), R_VSRC(36)
    IQ4_UNPACK4          (%2 + 2), 1
    R4_V_DOT4_I32_I8     36, R_VSRC(18), R_VSRC(32), R_VSRC(36)
    IQ4_UNPACK4          (%2 + 3), 1
    R4_V_DOT4_I32_I8     36, R_VSRC(19), R_VSRC(32), R_VSRC(36)

    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_FMAC_F32_E32    %3, R_VSRC(30), 36
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       32, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        45, 2, R_IMM(9)            ; u = tgid_x >> 9
    R4_S_LSHL_B32        45, 45, R_IMM(2)
    R4_S_ADD_CO_U32      32, 32, 45
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 45
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      36, 36, 45
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_LOAD_B32        45, 32, 0
    R4_S_LOAD_B32        40, 34, 0
    R4_S_LOAD_B32        41, 36, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      45, R_NEG(1)
    R4_S_CBRANCH_SCC0    .active
    R4_S_ENDPGM

.active:
    ; Build 16-entry signed byte LUT in v7 (lanes 0..15)
    R4_S_MOV_B32_LIT     14, 0xBFAD9881
    R4_S_MOV_B32_LIT     15, 0xF6EADDCF
    R4_S_MOV_B32_LIT     18, 0x26190D01
    R4_S_MOV_B32_LIT     19, 0x71594535
    R4_V_LSHRREV_B32_E32 31, R_IMM(2), 0
    R4_V_MOV_B32_E32     32, 15
    R4_V_MOV_B32_E32     33, 18
    R4_V_MOV_B32_E32     34, 19
    R4_V_MOV_B32_E32     7, 14
    R4_V_CMP_EQ_U32_E32  R_IMM(1), 31
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 32
    R4_V_CMP_EQ_U32_E32  R_IMM(2), 31
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 33
    R4_V_CMP_EQ_U32_E32  R_IMM(3), 31
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 34
    R4_V_AND_B32_E32     31, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 31, R_IMM(3), 31
    R4_V_BFE_U32         7, R_VSRC(7), R_VSRC(31), R_IMM(8)

    R4_S_LSHR_B32        12, 38, R_IMM(8)           ; n_sb
    R4_S_LSHR_B32        42, 38, R_IMM(10)          ; n_grp (2 for K=2048)
    R4_S_MOV_B32_LIT     14, 136
    R4_S_MUL_I32         13, 12, 14                 ; row_bytes = n_sb * 136
    R4_S_MOV_B32_LIT     14, 320
    R4_S_MUL_I32         44, 12, 14                 ; tok_x_bytes = n_sb * 320

    R4_S_MOV_B32_LIT     43, 511
    R4_S_AND_B32         43, 2, 43                  ; row = tgid & 511
    R4_S_MUL_I32         14, 45, 39                 ; e * exp_stride
    R4_S_MUL_I32         15, 43, 13                 ; row * row_bytes
    R4_S_ADD_CO_U32      14, 14, 15
    R4_S_ADD_CO_U32      16, 6, 14
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)
    R4_S_ADD_CO_U32      24, 8, 14
    R4_S_ADD_CO_CI_U32   25, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     53, 544                    ; 4 * 136 bytes per 4-SB group
    R4_S_MOV_B32_LIT     54, 1280                   ; 4 * 320 bytes per 4-SB group
    R4_S_MUL_I32         55, 42, 53
    R4_S_SUB_CO_U32      55, R_IMM(0), 55
    R4_S_MUL_I32         56, 42, 54
    R4_S_SUB_CO_U32      56, R_IMM(0), 56

    ; Lane mapping: sb = lane>>3 (0..3), b = lane&7 (0..7)
    R4_V_LSHRREV_B32_E32 36, R_IMM(3), 0            ; sb
    R4_V_AND_B32_E32     37, R_IMM(7), 0            ; b
    R4_S_MOV_B32_LIT     14, 136
    R4_V_MUL_LO_U32      1, R_VSRC(36), 14          ; v1 = sb * 136 (header b64 off)
    R4_V_LSHLREV_B32_E32 38, R_IMM(4), 37           ; b * 16
    R4_V_ADD_NC_U32_E32  2, R_IMM(8), 38            ; 8 + b * 16
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2            ; v2 = sb*136 + 8 + b*16 (qs b128 off)
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      3, R_VSRC(36), 14          ; sb * 320
    R4_V_MUL_LO_U32      38, R_VSRC(37), R_IMM(40)  ; b * 40
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 38           ; v3 = sb*320 + b*40 (x_q8 off)
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 37            ; v4 = 4 * b
    R4_V_LSHLREV_B32_E32 5, R_IMM(1), 37            ; v5 = 2 * b
    R4_V_MOV_B32_E32     6, R_IMM(32)               ; v6 = 32

    R4_S_MOV_B32         46, R_IMM(0)
.tok_loop:
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_all
    R4_S_AND_B32         14, 40, R_IMM(1)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .next_tok

    R4_V_MOV_B32_E32     28, R_IMM(0)               ; acc_g
    R4_V_MOV_B32_E32     29, R_IMM(0)               ; acc_u
    R4_S_MOV_B32         47, R_IMM(0)
.grp_loop:
    R4_GLOBAL_LOAD_B32   8,  3, 10, 0               ; dx
    R4_GLOBAL_LOAD_B128  12, 3, 10, 8               ; qx_lo[0..3]
    R4_GLOBAL_LOAD_B128  16, 3, 10, 24              ; qx_hi[0..3]
    R4_GLOBAL_LOAD_B64   20, 1, 16, 0               ; gate header (d, sh, sl)
    R4_GLOBAL_LOAD_B128  24, 2, 16, 0               ; gate qs[0..3]
    R4_S_WAIT_LOADCNT    0
    IQ4XS_COMP           20, 24, 28
    R4_GLOBAL_LOAD_B64   20, 1, 24, 0               ; up header
    R4_GLOBAL_LOAD_B128  24, 2, 24, 0               ; up qs[0..3]
    R4_S_WAIT_LOADCNT    0
    IQ4XS_COMP           20, 24, 29

    R4_V_ADD_NC_U32_E32  1, 53, 1
    R4_V_ADD_NC_U32_E32  2, 53, 2
    R4_V_ADD_NC_U32_E32  3, 54, 3
    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 42
    R4_S_CBRANCH_SCC1    .grp_loop

    R4_V_ADD_NC_U32_E32  1, 55, 1
    R4_V_ADD_NC_U32_E32  2, 55, 2
    R4_V_ADD_NC_U32_E32  3, 56, 3

    R4_V_ADD_F32_DPP     28, 28, 28, 0x00B1
    R4_V_ADD_F32_DPP     28, 28, 28, 0x004E
    R4_V_ADD_F32_DPP     28, 28, 28, 0x0164
    R4_V_ADD_F32_DPP     28, 28, 28, 0x0168
    R4_V_ADD_F32_DPP     29, 29, 29, 0x00B1
    R4_V_ADD_F32_DPP     29, 29, 29, 0x004E
    R4_V_ADD_F32_DPP     29, 29, 29, 0x0164
    R4_V_ADD_F32_DPP     29, 29, 29, 0x0168
    R4_V_MOV_B32_E32     36, R_IMM(64)
    R4_DS_BPERMUTE_B32   20, 36, 28
    R4_DS_BPERMUTE_B32   21, 36, 29
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     28, R_VSRC(28), 20
    R4_V_ADD_F32_E32     29, R_VSRC(29), 21

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_MUL_F32_LIT     36, 0xBFB8AA3B, 28
    R4_V_EXP_F32_E32     36, R_VSRC(36)
    R4_V_ADD_F32_E32     36, R_F1, 36
    R4_V_RCP_F32_E32     36, R_VSRC(36)
    R4_V_MUL_F32_E32     36, R_VSRC(28), 36
    R4_V_MUL_F32_E32     36, R_VSRC(36), 29
    R4_S_AND_B32         48, 41, R_IMM(7)
    R4_S_LSHL_B32        48, 48, R_IMM(11)
    R4_S_LSHL_B32        49, 43, R_IMM(2)
    R4_S_ADD_CO_U32      48, 48, 49
    R4_S_LSHL_B32        49, 46, R_IMM(14)
    R4_S_ADD_CO_U32      48, 48, 49
    R4_S_ADD_CO_U32      48, 4, 48
    R4_S_ADD_CO_CI_U32   49, 5, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)
    R4_GLOBAL_STORE_B32  37, 36, 48, 0
    R4_S_MOV_B32         S_EXEC_LO, 14

.next_tok:
    R4_S_LSHR_B32        40, 40, R_IMM(1)
    R4_S_LSHR_B32        41, 41, R_IMM(4)
    R4_S_ADD_CO_U32      10, 10, 44
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, R_IMM(1)
    R4_S_BRANCH          .tok_loop
.done_all:
    R4_S_ENDPGM
