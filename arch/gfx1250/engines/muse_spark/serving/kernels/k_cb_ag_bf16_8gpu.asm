; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_ag_bf16_8gpu.asm
; Row-Strided 8-GPU XGMI P2P BF16 AllGather (64 threads/WG = 512 BF16s = 1024 B)
;
; Gathers p2p_in[0..7] (each bf16[M, 512]) -> dst_out (bf16[M, 4096])
; using B128 loads + B128 stores!
;
; Kernarg (96B):
; +0x00..+0x3F: u64 p2p_in[0..7] (bf16[M, 512])
; +0x40: u64 dst_out (bf16[M, 4096])
; +0x48: u32 M (1..1024)
; +0x4C..+0x5F: u32 _pad[5]
;
; Launch: block_x = 64, grid_x = 8 * M * 64, lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = m * 8 + peer
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=dst_out, s22=M
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         24, 2, R_IMM(7)            ; s24 = peer (0..7)
    R4_S_LSHR_B32        25, 2, R_IMM(3)            ; s25 = m (0..M-1)
    R4_S_CMP_LT_U32      25, 22
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Load p2p_in[peer]
    R4_S_LSHL_B32        26, 24, R_IMM(3)
    R4_S_ADD_CO_U32      28, 0, 26
    R4_S_ADD_CO_CI_U32   29, 1, R_IMM(0)
    R4_S_LOAD_B64        4, 28, 0                   ; s[4:5] = p2p_in[peer]
    R4_S_WAIT_KMCNT      0

    ; src_off = m * 1024, dst_off = m * 8192 + peer * 1024 = tgid * 1024
    R4_S_LSHL_B32        26, 25, R_IMM(10)
    R4_S_LSHL_B32        27, 2,  R_IMM(10)
    R4_S_ADD_CO_U32      4,  4,  26
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      20, 20, 27
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_GLOBAL_LOAD_B128  4, 1, 4, 0
    R4_S_WAIT_LOADCNT    0
    G1250_GLOBAL_STORE_B128 1, 4, 20, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
