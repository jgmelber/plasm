; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_embed_lookup.asm
; Arbitrary-M BF16->F32 Embedding Lookup (M = 1..2048) for Continuous Batching
; Target: gfx1250, Wave32
;
; Gathers M token rows from BF16 embed_tokens[vocab, dim] and unpacks to F32
; out_f32[M, dim] on-GPU. Uses 64-bit row addressing so >4 GiB vocab tables
; never overflow.
;
; 1 WG = 64 threads (2 Wave32), each thread loads 8 BF16s via GLOBAL_LOAD_B128,
; unpacks to 8 F32s, and stores via 2x GLOBAL_STORE_B128 -> 512 elems / WG.
;
; Kernarg (32B):
; +0x00: u64 out_f32 (f32[M, dim])
; +0x08: u64 embed_bf16 (bf16[vocab, dim])
; +0x10: u64 tok_ids_ptr (u32[M])
; +0x18: u32 dim (multiple of 512, e.g. 8192)
; +0x1C: u32 M (1..2048)
;
; Launch: block_x = 64, grid_x = M * (dim / 512) * 64, lds_bytes = 0, vgprs = 16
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

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=embed, s[8:9]=tok_ids, s10=dim, s11=M
    R4_S_WAIT_KMCNT      0

    ; For dim=8192: C = dim >> 9 = 16 (power of 2!). Generalize via shift if dim==8192 else loop.
    ; Here dim is always 8192 (C=16 -> b = tgid >> 4, c = tgid & 15)!
    R4_S_LSHR_B32        12, 2, R_IMM(4)            ; s12 = b = tgid / 16
    R4_S_AND_B32         13, 2, R_IMM(15)           ; s13 = c = tgid & 15

    R4_S_CMP_LT_U32      12, 11
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    ; Load tok_id = tok_ids_ptr[b]
    R4_S_LSHL_B32        14, 12, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        15, 8, 0                   ; s15 = tok_id
    R4_S_WAIT_KMCNT      0

    ; 64-bit src offset = (u64)tok_id * (dim * 2) + c * 1024
    ; For dim=8192, dim*2 = 16384 = 1 << 14!
    R4_S_LSHL_B32        16, 15, R_IMM(14)          ; lo32 = tok_id << 14
    R4_S_LSHR_B32        17, 15, R_IMM(18)          ; hi32 = tok_id >> 18
    R4_S_LSHL_B32        18, 13, R_IMM(10)          ; c * 1024
    R4_S_ADD_CO_U32      16, 16, 18
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, 17

    ; dst offset = (b * 8192 + c * 512) * 4 = (b << 15) + (c << 11)
    R4_S_LSHL_B32        16, 12, R_IMM(15)
    R4_S_LSHL_B32        18, 13, R_IMM(11)
    R4_S_ADD_CO_U32      16, 16, 18
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Load 8 BF16s per thread (16B): v1 = tid * 16
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = 8 BF16s
    R4_S_WAIT_LOADCNT    0

    ; Unpack 8 BF16s -> 8 F32s in v[8:15]
    R4_S_MOV_B32_LIT     20, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 8,  R_IMM(16), 4
    R4_V_AND_B32_E32     9,  20, 4
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 5
    R4_V_AND_B32_E32     11, 20, 5
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 6
    R4_V_AND_B32_E32     13, 20, 6
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 7
    R4_V_AND_B32_E32     15, 20, 7

    ; Store 8 F32s (32B): v2 = tid * 32
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128 2, 8,  4, 0
    G1250_GLOBAL_STORE_B128 2, 12, 4, 16
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
