; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_dn_q6k.asm - RDNA4 (gfx1201) Deduplicated B=4 MoE Down Q6_K
; Same 64-byte kernarg ABI as k_moe_dn_q5k.asm (K=512 = 2 super-blocks!).
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 48, 0, 0x80
times (256 - 64) db 0

; Dot pre-unpacked Q6_K half (v10 = q6_i8x4, v7 = d*sc) against active token t
%macro Q6K_DN_TOK 2                 ; tok_idx (0..3), half_xoff (0 or 160)
    R4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_t

    %if (%1) == 0
        R4_S_AND_B32     46, 37, R_IMM(7)
    %else
        R4_S_LSHR_B32    46, 37, R_IMM((%1) * 4)
        R4_S_AND_B32     46, 46, R_IMM(7)
    %endif
    R4_S_LSHL_B32        14, 46, R_IMM(2)
    R4_S_ADD_CO_U32      48, 10, 14
    R4_S_ADD_CO_CI_U32   49, 11, R_IMM(0)
    R4_S_LOAD_B32        47, 48, ((%1) * 32)        ; s47 = topk_w[t, slot_t]

    R4_S_MOV_B32_LIT     14, 640
    R4_S_MUL_I32         14, 46, 14
    R4_S_ADD_CO_U32      14, 14, 43
    %if (%1) > 0
        R4_S_MOV_B32_LIT 46, ((%1) * 5120)
        R4_S_ADD_CO_U32  14, 14, 46
    %endif
    R4_S_ADD_CO_U32      48, 8, 14
    R4_S_ADD_CO_CI_U32   49, 9, R_IMM(0)

    R4_GLOBAL_LOAD_B32   8, 26, 48, %2              ; dx
    R4_GLOBAL_LOAD_B32   9, 27, 48, %2              ; qx
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_DOT4_I32_I8     11, R_VSRC(10), R_VSRC(9), R_IMM(0)
    R4_V_CVT_F32_I32_E32 11, R_VSRC(11)
    R4_V_MUL_F32_E32     12, R_VSRC(7), 8           ; d * sc * dx
    R4_V_MUL_F32_E32     12, 47, 12                 ; * topk_w
    R4_V_FMAC_F32_E32    (32 + %1), R_VSRC(12), 11
%%skip_t:
%endmacro

%macro Q6K_DN_HALF 1
    %assign _n (%1)
    %assign _ql_off (_n * 64)
    %assign _qh_off (128 + _n * 32)
    %assign _sc_off (192 + _n * 8)
    %assign _x_off  (_n * 160)

    %if _n == 0
        R4_GLOBAL_LOAD_U16 4, 2, 6, 208
    %endif
    R4_GLOBAL_LOAD_B32   5, 21, 6, _ql_off
    R4_GLOBAL_LOAD_B32   6, 22, 6, _qh_off
    R4_GLOBAL_LOAD_I8    7, 23, 6, _sc_off
    R4_S_WAIT_LOADCNT    0
    %if _n == 0
        R4_V_CVT_F32_F16_E32 4, R_VSRC(4)
    %endif

    R4_V_CVT_F32_I32_E32 7, R_VSRC(7)
    R4_V_MUL_F32_E32     7, R_VSRC(4), 7            ; v7 = d * sc

    ; Unpack q6_i8x4 into v10 ONCE for all active tokens!
    R4_V_LSHRREV_B32_E32 10, R_VSRC(24), 5
    R4_V_AND_B32_E32     10, 50, 10
    R4_V_LSHRREV_B32_E32 11, R_VSRC(25), 6
    R4_V_AND_B32_E32     11, 51, 11
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 11
    R4_V_OR_B32_E32      10, R_VSRC(10), 11

    R4_V_XOR_B32_E32     11, 52, 10
    R4_V_AND_B32_E32     11, 52, 11
    R4_V_LSHLREV_B32_E32 12, R_IMM(1), 11
    R4_V_OR_B32_E32      12, R_VSRC(11), 12
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 11
    R4_V_OR_B32_E32      11, R_VSRC(12), 11
    R4_V_AND_B32_E32     10, 53, 10
    R4_V_OR_B32_E32      10, R_VSRC(10), 11

    Q6K_DN_TOK           0, _x_off
    Q6K_DN_TOK           1, _x_off
    Q6K_DN_TOK           2, _x_off
    Q6K_DN_TOK           3, _x_off
    Q6K_DN_TOK           4, _x_off
    Q6K_DN_TOK           5, _x_off
%endmacro

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       28, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         55, 35                     ; s55 = n_tok (4, 5, or 6)
    R4_S_MOV_B32         40, 6
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32_LIT     16, 210
    R4_S_MOV_B32_LIT     17, 420
    R4_S_MUL_I32         39, 2, 17                  ; row * 420

    R4_S_MOV_B32_LIT     50, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     51, 0x03030303
    R4_S_MOV_B32_LIT     52, 0x20202020
    R4_S_MOV_B32_LIT     53, 0x1F1F1F1F

    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_V_MOV_B32_E32     34, R_IMM(0)
    R4_V_MOV_B32_E32     35, R_IMM(0)
    R4_V_MOV_B32_E32     36, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)

    R4_V_LSHRREV_B32_E32 14, R_IMM(3), 0
    R4_V_AND_B32_E32     15, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 15
    R4_V_AND_B32_E32     21, R_IMM(1), 14
    R4_V_LSHLREV_B32_E32 21, R_IMM(5), 21
    R4_V_ADD_NC_U32_E32  21, R_VSRC(21), 22
    R4_V_LSHLREV_B32_E32 23, R_IMM(1), 14
    R4_V_LSHRREV_B32_E32 16, R_IMM(2), 15
    R4_V_ADD_NC_U32_E32  23, R_VSRC(23), 16
    R4_V_LSHRREV_B32_E32 24, R_IMM(1), 14
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 24
    R4_V_LSHLREV_B32_E32 25, R_IMM(1), 14
    R4_V_MUL_LO_U32      26, R_VSRC(14), R_IMM(40)
    R4_V_ADD_NC_U32_E32  27, R_IMM(8), 22
    R4_V_ADD_NC_U32_E32  27, R_VSRC(26), 27

    R4_S_MOV_B32         38, R_IMM(0)

.u_loop:
    R4_S_LSHL_B32        14, 38, R_IMM(2)
    R4_S_ADD_CO_U32      48, 28, 14
    R4_S_ADD_CO_CI_U32   49, 29, R_IMM(0)
    R4_S_LOAD_B32        35, 48, 0
    R4_S_ADD_CO_U32      48, 30, 14
    R4_S_ADD_CO_CI_U32   49, 31, R_IMM(0)
    R4_S_LOAD_B32        36, 48, 0
    R4_S_ADD_CO_U32      48, 32, 14
    R4_S_ADD_CO_CI_U32   49, 33, R_IMM(0)
    R4_S_LOAD_B32        37, 48, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    R4_S_MUL_I32         14, 35, 34
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)
    R4_S_MOV_B32         43, R_IMM(0)

.sb_loop:
    Q6K_DN_HALF 0
    Q6K_DN_HALF 1

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     43, 320
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC1    .sb_loop

    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(48)
    R4_S_CBRANCH_SCC1    .u_loop

.done_u:
%assign _v 32
%rep 6
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     7, R_IMM(64)
    R4_DS_BPERMUTE_B32   8, 7, 32
    R4_DS_BPERMUTE_B32   9, 7, 33
    R4_DS_BPERMUTE_B32   10, 7, 34
    R4_DS_BPERMUTE_B32   11, 7, 35
    R4_DS_BPERMUTE_B32   12, 7, 36
    R4_DS_BPERMUTE_B32   13, 7, 37
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     32, R_VSRC(32), 8
    R4_V_ADD_F32_E32     33, R_VSRC(33), 9
    R4_V_ADD_F32_E32     34, R_VSRC(34), 10
    R4_V_ADD_F32_E32     35, R_VSRC(35), 11
    R4_V_ADD_F32_E32     36, R_VSRC(36), 12
    R4_V_ADD_F32_E32     37, R_VSRC(37), 13

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 32, 4, 0
    R4_GLOBAL_STORE_B32  6, 33, 4, 8192
    R4_GLOBAL_STORE_B32  6, 34, 4, 16384
    R4_GLOBAL_STORE_B32  6, 35, 4, 24576
    R4_S_CMP_GE_U32      55, R_IMM(5)
    R4_S_CBRANCH_SCC0    .done
    R4_GLOBAL_STORE_B32  6, 36, 4, 32768
    R4_S_CMP_GE_U32      55, R_IMM(6)
    R4_S_CBRANCH_SCC0    .done
    R4_GLOBAL_STORE_B32  6, 37, 4, 40960
.done:
    R4_S_ENDPGM
