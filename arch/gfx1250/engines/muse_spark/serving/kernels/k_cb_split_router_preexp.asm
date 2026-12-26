; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_split_router_preexp.asm
; Arbitrary-M Split of fused router_preexp_proj[M, 768] ->
; router_logits[M, 256] (F32) + preexp_local[M, 512] (F32)
; Target: gfx1250, Wave32
;
; 1 WG = 64 threads (2 Wave32) = 1 token t = tgid (0..M-1):
; - Each thread copies 4 F32s (16B) for router_logits [0..255]
; - Each thread copies 8 F32s (32B) for preexp_local [256..767]
; Zero LDS, zero barriers!
;
; Kernarg (32B):
; +0x00: u64 router_out (f32[M, 256])
; +0x08: u64 preexp_out (f32[M, 512])
; +0x10: u64 rp_in (f32[M, 768])
; +0x18: u32 M (1..2048)
; +0x1C: u32 _pad
;
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=rtr, s[6:7]=pre, s[8:9]=rp_in, s10=M
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:

    ; router_out += tok * 1024 (256 * 4)
    R4_S_LSHL_B32        12, 2, R_IMM(10)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; preexp_out += tok * 2048 (512 * 4)
    R4_S_LSHL_B32        13, 2, R_IMM(11)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; rp_in += tok * 3072 (768 * 4 = 1024 + 2048)
    R4_S_ADD_CO_U32      14, 12, 13
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..1008)

    ; Load router[0..255] + preexp[0..255] + preexp[256..511]
    R4_GLOBAL_LOAD_B128  4,  1, 8, 0
    R4_GLOBAL_LOAD_B128  8,  1, 8, 1024
    R4_GLOBAL_LOAD_B128  12, 1, 8, 2048
    R4_S_WAIT_LOADCNT    0

    G1250_GLOBAL_STORE_B128 1, 4,  4, 0
    G1250_GLOBAL_STORE_B128 1, 8,  6, 0
    G1250_GLOBAL_STORE_B128 1, 12, 6, 1024
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
