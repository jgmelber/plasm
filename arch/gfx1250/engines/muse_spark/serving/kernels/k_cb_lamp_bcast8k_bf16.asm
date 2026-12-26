; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_bcast8k_bf16.asm
; 1-Hop Direct 4-GPU Lamport BF16 8K Broadcast Push (M <= 64, ZERO Barriers!)
;
; Reads 1 local B128 from local_in[m, c*512 + tid*8], sanitizes -0.0 -> +0.0 ONCE,
; and fires 3 parallel remote B128_SYS stores to peers' rs_inbox[p][slot][my_rank][m, c]!
;
; Kernarg (96B, identical ABI to k_cb_lamp_push_rs_bf16.asm):
; +0x00..+0x3F: u64 rs_inbox[0..7]
; +0x40: u64 local_in (bf16[M, 8192] on my_rank)
; +0x48: u32 my_rank (0..3)
; +0x4C: u32 M (1..64)
; +0x50: u32 _unused
; +0x54: u32 rs_slot_off (slot << 26)
; +0x58..+0x5F: u32 _pad[2]
;
; Launch: block_x = 64, grid_x = (M * 16) * 64, lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro SANITIZE_B128_BF16 1 ; vbase
    %assign _d 0
    %rep 4
    R4_V_AND_B32_E32     2, 28, ((%1) + _d)
    R4_V_CMP_NE_U32_E32  30, 2
    R4_V_CNDMASK_B32_E32 2, R_IMM(0), 2
    R4_V_AND_B32_E32     3, 29, ((%1) + _d)
    R4_V_CMP_NE_U32_E32  31, 3
    R4_V_CNDMASK_B32_E32 3, R_IMM(0), 3
    R4_V_OR_B32_E32      ((%1) + _d), R_VSRC(2), 3
    %assign _d _d + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = (m << 4) | c
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=local_in, s22=my_rank, s23=M
    R4_S_LOAD_B64        24, 0, 80                  ; s24=_unused, s25=rs_slot_off
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        26, 2, R_IMM(4)            ; s26 = m (0..M-1)
    R4_S_AND_B32         27, 2, R_IMM(15)           ; s27 = c (0..15)
    R4_S_CMP_LT_U32      26, 23
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Compute 3 bijective remote peer ranks in s[56:58]
    R4_S_XOR_B32         56, 22, R_IMM(1)
    R4_S_ADD_CO_U32      57, 22, R_IMM(2)
    R4_S_AND_B32         57, 57, R_IMM(3)
    R4_S_ADD_CO_U32      58, 56, R_IMM(2)
    R4_S_AND_B32         58, 58, R_IMM(3)

    ; Load all 3 remote rs_inbox pointers into s[32:37]
    %assign _k 0
    %rep 3
    R4_S_LSHL_B32        46, (56 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      48, 0, 46
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 48, 0
    %assign _k _k + 1
    %endrep

    ; row_chunk_off = (m << 14) + (c << 10) -> s46
    R4_S_LSHL_B32        46, 26, R_IMM(14)
    R4_S_LSHL_B32        47, 27, R_IMM(10)
    R4_S_ADD_CO_U32      46, 46, 47

    ; Advance local_in += row_chunk_off
    R4_S_ADD_CO_U32      20, 20, 46
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; dst_base_off = rs_slot_off + (my_rank << 24) + row_chunk_off -> s50
    R4_S_LSHL_B32        50, 22, R_IMM(24)
    R4_S_ADD_CO_U32      50, 50, 25
    R4_S_ADD_CO_U32      50, 50, 46

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_ADD_NC_U32_E32  8, 50, 1                   ; v8 = dst_off

    ; Issue 1 local B128 load into v[4:7]
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_LOAD_B128  4, 1, 20, 0

    R4_S_MOV_B32_LIT     28, 0x0000FFFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000

    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    ; Sanitize ONCE and fire all 3 remote P2P stores in parallel!
    SANITIZE_B128_BF16   4
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS 8, 4, 32, 0
    G1250_GLOBAL_STORE_B128_SYS 8, 4, 34, 0
    G1250_GLOBAL_STORE_B128_SYS 8, 4, 36, 0

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
