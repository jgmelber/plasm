; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ergo_ag_consume.asm - hand-written gfx1250 ergo_ag_consume (CH=2048 BLOCK=256 NVEC=1)
bits 64
%include "gfx1250_ext.inc"
    dd 0  ; group_segment_fixed_size = 0
    dd 0, 40, 0
    dq 256
    times 20 db 0
    dd 0x000000b0  ; compute_pgm_rsrc3
    dd 0xc00f0003  ; compute_pgm_rsrc1: 64 VGPRs (max occupancy)
    dd 0x00000384  ; compute_pgm_rsrc2: 2 user SGPRs (kernarg ptr s[0:1])
    dw 0x0408
    dw 0  ; kernarg_preload: 0
    dd 0
    times (256 - 64) db 0
    G1250_S_LOAD_B256 4, 0, 0, S_NULL
    G1250_S_WAIT_KMCNT 0
    R4_S_MOV_B32 14, S_TTMP9
    R4_S_LSHR_B32 15, 14, R_IMM(2)
    R4_S_AND_B32 16, 14, R_IMM(3)
    R4_S_LSHL_B32 16, 16, R_IMM(11)
    R4_S_LSHR_B32 19, 15, R_IMM(18)
    R4_S_LSHL_B32 18, 15, R_IMM(14)
    R4_S_LSHL_B32 20, 16, R_IMM(1)
    R4_S_ADD_CO_U32 18, 18, 20
    R4_S_ADD_CO_CI_U32 19, 19, R_IMM(0)
    R4_S_ADD_CO_U32 4, 4, 18
    R4_S_ADD_CO_CI_U32 5, 5, 19
    R4_S_ADD_CO_U32 6, 6, 18
    R4_S_ADD_CO_CI_U32 7, 7, 19
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    G1250_V_MOV_B32_E32 4, S_LIT32, 0x80008000
    R4_V_MOV_B32_E32 5, R_VSRC(4)
    R4_V_MOV_B32_E32 6, R_VSRC(4)
    R4_V_MOV_B32_E32 7, R_VSRC(4)
    G1250_S_WAIT_ALU 0x0f9f   ; depctr_va_vdst(0)
.poll:
    G1250_GLOBAL_LOAD_B128 8, 1, 4, 0, M_SCOPE_SYS|M_TH(1)
    G1250_S_WAIT_LOADCNT 0
    R4_V_XOR_B32_E32 32, R_VSRC(4), 8
    G1250_V_AND_B32_E32 33, S_LIT32, 32, 0x0000FFFF
    R4_V_LSHRREV_B32_E32 32, R_IMM(16), 32
    G1250_V_MIN_U32_E32 34, R_VSRC(32), 33
    R4_V_XOR_B32_E32 32, R_VSRC(4), 9
    G1250_V_AND_B32_E32 33, S_LIT32, 32, 0x0000FFFF
    R4_V_LSHRREV_B32_E32 32, R_IMM(16), 32
    G1250_V_MIN_U32_E32 34, R_VSRC(34), 32
    G1250_V_MIN_U32_E32 34, R_VSRC(34), 33
    R4_V_XOR_B32_E32 32, R_VSRC(4), 10
    G1250_V_AND_B32_E32 33, S_LIT32, 32, 0x0000FFFF
    R4_V_LSHRREV_B32_E32 32, R_IMM(16), 32
    G1250_V_MIN_U32_E32 34, R_VSRC(34), 32
    G1250_V_MIN_U32_E32 34, R_VSRC(34), 33
    R4_V_XOR_B32_E32 32, R_VSRC(4), 11
    G1250_V_AND_B32_E32 33, S_LIT32, 32, 0x0000FFFF
    R4_V_LSHRREV_B32_E32 32, R_IMM(16), 32
    G1250_V_MIN_U32_E32 34, R_VSRC(34), 32
    G1250_V_MIN_U32_E32 34, R_VSRC(34), 33
    G1250_V_CMP_EQ_U32_E32 R_IMM(0), 34
    R4_S_CBRANCH_VCCNZ .poll
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0, M_SCOPE_DEV
    G1250_GLOBAL_STORE_B128 1, 8, 6, 0
    G1250_S_WAIT_STORECNT 0
    R4_S_ENDPGM
    times 4096 dd 0xBF800000
