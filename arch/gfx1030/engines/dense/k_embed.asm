; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1030/engines/dense/k_embed.asm - RDNA4 (gfx1201) Q8_0 Embedding Lookup
;
; Dequantizes row `tok_id` of a Q8_0 embedding table into FP32 `out[0..dim-1]`.
; Kernarg (24 bytes):
;   +0x00 : u64 out       (float[dim])
;   +0x08 : u64 table_q8  (rows of (dim/32) * 34 bytes: {fp16 d, int8 qs[32]})
;   +0x10 : u32 tok_id
;   +0x14 : u32 dim       (multiple of 32)
; Launch: block_x = 32, grid_x = dim (1 wave32 per 32-elem Q8_0 block)
; ============================================================================

bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 8, 0, 0x80
times (256 - 64) db 0

; Entry: s[0:1] = kernarg_ptr, ttmp9 = tgid_x (block index b), v0 = lane (0..31)
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = workgroup_id_x
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out, s[6:7]=table_q8
    R4_S_LOAD_B64        8, 0, 16                   ; s8=tok_id, s9=dim
    R4_S_WAIT_KMCNT      0

    ; row_bytes = (dim >> 5) * 34
    R4_S_LSHR_B32        10, 9, R_IMM(5)
    R4_S_MUL_I32         10, 10, R_IMM(34)
    ; block_off = tok_id * row_bytes + b * 34
    R4_S_MUL_I32         11, 8, 10
    R4_S_MUL_I32         12, 2, R_IMM(34)
    R4_S_ADD_CO_U32      11, 11, 12
    ; s[6:7] += block_off
    R4_S_ADD_CO_U32      6, 6, 11
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Load fp16 scale d at +0 and int8 qs[lane] at +2+lane
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_GLOBAL_LOAD_U16   2, 1, 6, 0                 ; v2 = d (fp16)
    R4_GLOBAL_LOAD_I8    3, 0, 6, 2                 ; v3 = qs[lane] (i8 -> i32)
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 2, R_VSRC(2)               ; v2 = float(d)
    R4_V_CVT_F32_I32_E32 3, R_VSRC(3)               ; v3 = float(qs[lane])
    R4_V_MUL_F32_E32     4, R_VSRC(2), 3            ; v4 = d * qs[lane]

    ; out_ptr += b * 128; store at lane * 4
    R4_S_LSHL_B32        13, 2, R_IMM(7)
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    R4_GLOBAL_STORE_B32  5, 4, 4, 0
    R4_S_ENDPGM
