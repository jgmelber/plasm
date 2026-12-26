; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_gather_rows.asm
; Row gather: dst[g, :] = src[idx[g], :] for g = 0..n-1 (row_bytes multiple of 16).
; Used to pack the LM-head rows of a mixed prefill + decode batch so that the
; multi-row LM head GEMM sees only the output rows.
;
; Kernarg (32B):
;   +0x00: u64 dst
;   +0x08: u64 src
;   +0x10: u64 idx          (u32[n] source row per destination row)
;   +0x18: u32 row_bytes    (multiple of 16, <= 256 * 16 * 4 = 16 KiB)
;   +0x1C: u32 pad
; Launch: block_x = 256, grid_x = n * 256, lds_bytes = 0 (one WG per row)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_COPY_STORE_B128 4                 ; vaddr, vdata(4), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

RDNA4_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = g
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=dst, s[6:7]=src, s[8:9]=idx, s10=row_bytes
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        12, 2, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        13, 8, 0                   ; s13 = idx[g]
    R4_S_WAIT_KMCNT      0
    R4_S_MUL_I32         12, 2, 10                  ; dst += g * row_bytes
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MUL_I32         12, 13, 10                 ; src += idx[g] * row_bytes
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_S_MOV_B32_LIT     15, 4096
%assign _k 0
%rep 4
    R4_V_CMP_GT_U32_E32  10, 1                      ; row_bytes > off ?
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_COPY_STORE_B128   1, 4, 4, 0
    R4_S_MOV_B32         S_EXEC_LO, 14
    R4_V_ADD_NC_U32_E32  1, 15, 1                   ; += 4096
%assign _k (_k + 1)
%endrep
    R4_S_ENDPGM
