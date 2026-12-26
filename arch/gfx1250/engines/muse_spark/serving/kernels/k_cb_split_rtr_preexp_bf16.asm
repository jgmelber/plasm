; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_split_rtr_preexp_bf16.asm
; Split fused router_preexp_proj[M, 768] (F32) ->
; router_logits[M, 256] (F32) + preexp_local[M, 512] (BF16, 2x smaller XGMI!)
; Target: gfx1250, Wave32
;
; 1 WG = 64 threads (2 Wave32) = 1 token t = tgid (0..M-1):
; - Each thread copies 4 F32s (16B) for router_logits [0..255]
; - Each thread loads 8 F32s (32B) for preexp_local [256..767], RNE-packs to
; 8 BF16s (16B), and writes via 1x G1250_GLOBAL_STORE_B128!
;
; Kernarg (32B):
; +0x00: u64 router_out (f32[M, 256])
; +0x08: u64 preexp_bf16 (bf16[M, 512])
; +0x10: u64 rp_in (f32[M, 768])
; +0x18: u32 M (1..1024)
; +0x1C: u32 _pad
;
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; RNE pack 2 F32s (vlo, vhi) -> BF16 dword (vdst). Scratch: v20, v21. s16=0x7FFF, s17=0xFFFF0000
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%2)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  21, 16, (%2)
    R4_V_ADD_NC_U32_E32  21, R_VSRC(20), 21
    R4_V_LSHRREV_B32_E32 21, R_IMM(16), 21

    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%3)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  (%1), 16, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(20), (%1)
    R4_V_AND_B32_E32     (%1), 17, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 21
%endmacro

GFX1250_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=rtr, s[6:7]=pre_bf16, s[8:9]=rp_in, s10=M
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:

    ; router_out += tok * 1024 (256 * 4)
    R4_S_LSHL_B32        12, 2, R_IMM(10)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; preexp_bf16 += tok * 1024 (512 * 2)
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; rp_in += tok * 3072 (768 * 4 = 1024 + 2048)
    R4_S_LSHL_B32        13, 2, R_IMM(11)
    R4_S_ADD_CO_U32      14, 12, 13
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MOV_B32_LIT     16, 0x00007FFF
    R4_S_MOV_B32_LIT     17, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (router & pre_bf16 offset)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32 (8 contiguous F32s in rp_in+1024)

    R4_GLOBAL_LOAD_B128  4,  1, 8, 0                ; router[tid*4 .. +3]
    R4_GLOBAL_LOAD_B128  8,  2, 8, 1024             ; preexp[tid*8 .. +3]
    R4_GLOBAL_LOAD_B128  12, 2, 8, 1040             ; preexp[tid*8+4 .. +7]
    R4_S_WAIT_LOADCNT    0

    G1250_GLOBAL_STORE_B128 1, 4, 4, 0              ; store router_logits (F32)

    PACK_2F32_BF16 16, 8,  9
    PACK_2F32_BF16 17, 10, 11
    PACK_2F32_BF16 18, 12, 13
    PACK_2F32_BF16 19, 14, 15
    G1250_GLOBAL_STORE_B128 1, 16, 6, 0             ; store preexp_bf16 (BF16)

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
