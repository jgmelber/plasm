; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; k_cb_ergo_embed_gather_f32.asm
; gfx1250 F32 embedding row gather (dim = 8192): out[row, :] = table[ids[row], :]
; The table lives in VRAM; the host writes only the ids.
;
; Kernarg (32 B):
;   +0x00: u64 out_f32   (f32[M, 8192])
;   +0x08: u64 table_f32 (f32[vocab, 8192])
;   +0x10: u64 ids_u32   (u32[M], ids < vocab: validated by the host)
;   +0x18: u64 pad
; Launch: block_x = 256, grid_x = M * 256, lds 0, vgprs = 48. Thread t copies 16 B at 16 t + 4096 i, i < 8.
; ============================================================================
bits 64
%include "gfx1250_ext.inc"

%define WAIT_VA_VDST    G1250_S_WAIT_ALU 0x0f9f

; 48 VGPRs -> granule (3 - 1) = 2
G1250_KERNEL_DESC_FULL 0, 0, 32, 0xe00f0002, 0x00000084, 0x00000010, 0x0408, 0x0000

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=table, s[8:9]=ids
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32         2, S_TTMP9                 ; row
    R4_S_LSHL_B32        3, 2, R_IMM(2)             ; row * 4
    G1250_S_LOAD_B32     12, 8, 0, 3                ; s12 = ids[row]
    R4_S_LSHL_B32        13, 2, R_IMM(15)           ; row * 32768 (row < 4096)
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        14, 12, R_IMM(15)          ; id * 32768: low 32 bits
    R4_S_LSHR_B32        15, 12, R_IMM(17)          ;             high 32 bits
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, 15
    WAIT_VA_VDST
    G1250_S_WAIT_ALU     0xf19f                     ; SALU results (s[4:7]) before the VMEM ops

    %assign _i 0
    %rep 8
    R4_GLOBAL_LOAD_B128  (16 + 4*_i), 1, 6, (4096 * _i)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 8
    G1250_GLOBAL_STORE_B128 1, (16 + 4*_i), 4, (4096 * _i)
    %assign _i _i + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; 16 KB instruction-prefetch guard
    times 4096 dd 0xBF800000
