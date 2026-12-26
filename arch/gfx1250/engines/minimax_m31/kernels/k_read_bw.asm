; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Streaming read reference for bench_gemv. One wave per aligned 8 KiB block.
; XOR every dword, then store a single 32-bit checksum per block (lane 0).
bits 64
%include "gfx1250_strict.inc"
GFX1250_KERNEL_DESC 256, 16, 0, 72, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B128 4, 0, 0              ; out, src
    R4_S_MOV_B32 2, S_TTMP9
    R4_S_LSHL_B32 8, 2, R_IMM(13)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32 1, 8, 1
    R4_S_WAIT_KMCNT 0
    %assign t 0
    %rep 16
        R4_GLOBAL_LOAD_B128 4+4*t, 1, 6, 512*t
        %assign t t+1
    %endrep
    %assign t 1
    %rep 15
        R4_S_WAIT_LOADCNT (15-t)
        %assign j 0
        %rep 4
            R4_V_XOR_B32_E32 4+j, R_VSRC(4+j), 4+4*t+j
            %assign j j+1
        %endrep
        %assign t t+1
    %endrep
    R4_V_XOR_B32_E32 4, R_VSRC(4), 5
    R4_V_XOR_B32_E32 6, R_VSRC(6), 7
    R4_V_XOR_B32_E32 4, R_VSRC(4), 6
    R4_V_CMP_EQ_U32_E32 R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 9, S_VCC_LO
    R4_S_LSHL_B32 8, 2, R_IMM(2)
    R4_V_MOV_B32_E32 1, 8
    R4_GLOBAL_STORE_B32 1, 4, 4, 0
    R4_S_ENDPGM
