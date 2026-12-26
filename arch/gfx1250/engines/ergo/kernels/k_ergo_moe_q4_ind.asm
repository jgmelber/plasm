; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_moe_q4_ind.asm - Fast 32-WG GPU-Indirect Dynamic MXFP4 Quant
;
; Only 32 WGs (block_x = 128, 1 WG per 128 elems of 4096) — 8x fewer WGs!
; Each WG loops slot = 0..7 in scalar, skipping remote experts (-1) in 2 cycles!
;
; Kernarg (32B):
;   +0x00: u64 out_fp4    (u8[8, 2048])
;   +0x08: u64 out_scale  (u8[8, 128])
;   +0x10: u64 x_f32      (f32[8, 4096])
;   +0x18: u64 router_ids (i32[8])
; Launch: block_x = 128, grid_x = 4096, lds_bytes = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 16, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = blk_wg (0..31)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=fp4, s[6:7]=scale, s[8:9]=x, s[10:11]=rids
    R4_S_WAIT_KMCNT      0

    ; Load all 8 router_ids at once via 1 scalar B256 load -> s[20:27]!
    R4_S_LOAD_B256       20, 10, 0
    R4_S_WAIT_KMCNT      0

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; wave_id (0..3)
    R4_S_MOV_B32_LIT     14, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     15, 254

    ; Unrolled 8-slot scalar check (skips remote slots in 2 cycles, ZERO extra WGs!)
%assign _s 0
%rep 8
    R4_S_CMP_LT_U32      (20 + _s), R_IMM(64)
    R4_S_CBRANCH_SCC0    .skip_slot_%[_s]

    ; Compute slot-offset base pointers into s[12:13]=fp4, s[16:17]=scale, s[18:19]=x
    R4_S_MOV_B32_LIT     28, (_s * 2048)
    R4_S_ADD_CO_U32      12, 4, 28
    R4_S_ADD_CO_CI_U32   13, 5, R_IMM(0)

    R4_S_MOV_B32_LIT     28, (_s * 128)
    R4_S_ADD_CO_U32      16, 6, 28
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)

    R4_S_MOV_B32_LIT     28, (_s * 16384)
    R4_S_ADD_CO_U32      18, 8, 28
    R4_S_ADD_CO_CI_U32   19, 9, R_IMM(0)

    R4_S_LSHL_B32        28, 2, R_IMM(9)            ; blk_wg * 512B
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  3, 28, 3
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B32   3, 3, 18, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_AND_B32_E32     4, 14, 3

    %assign _xor 1
    %rep 5
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_XOR_B32_E32     7, R_IMM(_xor), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8
    %assign _xor _xor << 1
    %endrep

    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 10
    R4_V_CNDMASK_B32_E32 10, R_VSRC(7), 10
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_SUB_NC_U32_E32  10, R_VSRC(10), 7

    R4_V_SUB_NC_U32_E32  11, 15, 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11

    R4_V_MUL_F32_E32     5, R_VSRC(3), 11
    R4_S_MOV_B32_LIT     29, 0x80000000
    R4_V_AND_B32_E32     6, 29, 5
    R4_V_LSHRREV_B32_E32 6, R_IMM(28), 6
    R4_V_AND_B32_E32     5, 14, 5

    R4_V_MOV_B32_E32     9, R_IMM(0)
    R4_S_MOV_B32_LIT     29, 0x3E800000
    R4_V_CMP_LT_F32_E32  29, 5
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 7
    R4_S_MOV_B32_LIT     29, 0x3F400000
    R4_V_CMP_LT_F32_E32  29, 5
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 7
    R4_S_MOV_B32_LIT     29, 0x3FA00000
    R4_V_CMP_LT_F32_E32  29, 5
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 7
    R4_S_MOV_B32_LIT     29, 0x3FE00000
    R4_V_CMP_LT_F32_E32  29, 5
    R4_V_MOV_B32_E32     7, R_IMM(4)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 7
    R4_S_MOV_B32_LIT     29, 0x40200000
    R4_V_CMP_LT_F32_E32  29, 5
    R4_V_MOV_B32_E32     7, R_IMM(5)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 7
    R4_S_MOV_B32_LIT     29, 0x40600000
    R4_V_CMP_LT_F32_E32  29, 5
    R4_V_MOV_B32_E32     7, R_IMM(6)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 7
    R4_S_MOV_B32_LIT     29, 0x40A00000
    R4_V_CMP_LT_F32_E32  29, 5
    R4_V_MOV_B32_E32     7, R_IMM(7)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(9), 7

    R4_V_OR_B32_E32      9, R_VSRC(9), 6

    R4_V_ADD_NC_U32_E32  7, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 9
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8
    R4_V_OR_B32_E32      9, R_VSRC(9), 8

    R4_V_ADD_NC_U32_E32  7, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 9
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(8), 8
    R4_V_OR_B32_E32      9, R_VSRC(9), 8

    R4_V_ADD_NC_U32_E32  7, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_BPERMUTE_B32   8, 7, 9
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_OR_B32_E32      9, R_VSRC(9), 8

    R4_V_AND_B32_E32     7, R_IMM(7), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_fp4_%[_s]
    R4_S_LSHL_B32        28, 2, R_IMM(6)            ; blk_wg * 64B
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 0
    R4_V_ADD_NC_U32_E32  7, 28, 7
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  7, 9, 12, 0
.skip_fp4_%[_s]:
    R4_S_MOV_B32         S_EXEC_LO, 30

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_%[_s]
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 2
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_STORE_B32      7, 10, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_%[_s]:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_sc_%[_s]
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_DS_LOAD_B32       8,  7, 0
    R4_DS_LOAD_B32       9,  7, 4
    R4_DS_LOAD_B32       10, 7, 8
    R4_DS_LOAD_B32       11, 7, 12
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 9,  R_IMM(8), 9
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 10
    R4_V_LSHLREV_B32_E32 11, R_IMM(24), 11
    R4_V_OR_B32_E32      8, R_VSRC(8), 9
    R4_V_OR_B32_E32      10, R_VSRC(10), 11
    R4_V_OR_B32_E32      8, R_VSRC(8), 10
    R4_S_LSHL_B32        28, 2, R_IMM(2)
    R4_V_MOV_B32_E32     7, 28
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  7, 8, 16, 0
.skip_sc_%[_s]:
    R4_S_MOV_B32         S_EXEC_LO, 30
.skip_slot_%[_s]:
%assign _s _s + 1
%endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
