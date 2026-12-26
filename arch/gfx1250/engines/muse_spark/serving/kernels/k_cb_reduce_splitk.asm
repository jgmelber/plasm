; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_reduce_splitk.asm
; High-BW Split-K Reduction (F32 partials[split_k, total_elems] -> F32 or BF16)
; Target: gfx1250, Wave32, 64 threads/WG = 256 elems/WG
;
; Kernarg (32B):
; +0x00: u64 out_ptr (f32[total_elems] if out_bf16==0; bf16[total_elems] if 1)
; +0x08: u64 partials_ptr (f32[split_k, total_elems])
; +0x10: u32 total_elems (multiple of 256)
; +0x14: u32 split_k (2..32)
; +0x18: u32 out_bf16 (0 = F32, 1 = BF16)
; +0x1C: u32 _pad
;
; Launch: block_x = 64, grid_x = ((total_elems + 255) / 256) * 64, lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64 4 ; vaddr, vdata (2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 32, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=partials, s8=total_elems, s9=split_k, s10=out_bf16
    R4_S_WAIT_KMCNT      0

    ; base_elem = tgid * 256; per-lane bounds guard (supports any total_elems % 4 == 0!)
    R4_S_LSHL_B32        12, 2, R_IMM(8)
    R4_S_CMP_LT_U32      12, 8
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = tid * 4
    R4_V_ADD_NC_U32_E32  3, 12, 3                   ; v3 = base_elem + tid * 4
    R4_V_CMP_GT_U32_E32  8, 3                       ; vcc = (total_elems > elem)
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done_ret

    ; partials += base_elem * 4; slice_stride = total_elems * 4
    R4_S_LSHL_B32        13, 12, R_IMM(2)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        14, 8, R_IMM(2)            ; s14 = slice_stride bytes

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 offset)

    ; Load slice 0 -> acc v[4..7]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32         15, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

.sk_lp:
    R4_S_CMP_LT_U32      15, 9
    R4_S_CBRANCH_SCC0    .sk_done
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  8, 1, 6, 0
    R4_S_ADD_CO_U32      6, 6, 14
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_BRANCH          .sk_lp
.sk_done:

    R4_S_CMP_EQ_U32      10, R_IMM(0)
    R4_S_CBRANCH_SCC0    .store_bf16

    ; F32 output: out += base_elem * 4
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.store_bf16:
    ; BF16 output: out += base_elem * 2, pack 4 F32s -> 2 dwords (8 bytes)
    R4_S_LSHL_B32        13, 12, R_IMM(1)
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MOV_B32_LIT     16, 0x00007FFF
    R4_S_MOV_B32_LIT     17, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8

    ; Pack (v4, v5) -> v8
    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 4
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  13, 16, 4
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13
    R4_V_LSHRREV_B32_E32 13, R_IMM(16), 13
    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 5
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  8, 16, 5
    R4_V_ADD_NC_U32_E32  8, R_VSRC(12), 8
    R4_V_AND_B32_E32     8, 17, 8
    R4_V_OR_B32_E32      8, R_VSRC(8), 13

    ; Pack (v6, v7) -> v9
    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 6
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  13, 16, 6
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13
    R4_V_LSHRREV_B32_E32 13, R_IMM(16), 13
    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 7
    R4_V_AND_B32_E32     12, R_IMM(1), 12
    R4_V_ADD_NC_U32_E32  9, 16, 7
    R4_V_ADD_NC_U32_E32  9, R_VSRC(12), 9
    R4_V_AND_B32_E32     9, 17, 9
    R4_V_OR_B32_E32      9, R_VSRC(9), 13

    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B64 2, 8, 4, 0
    R4_S_WAIT_STORECNT   0
.done_ret:
    R4_S_ENDPGM
