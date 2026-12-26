; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_push_ag_bf16.asm
; Non-Blocking 7-Peer Lamport BF16 AllGather Push (ZERO Barriers!)
;
; Reads local_in (cb_p2p_a[my_rank], bf16[M, col_slice]), sanitizes -0.0 -> +0.0,
; and pushes to all 7 remote peers'
; ag_inbox[p] + ag_slot_off + (my_rank << 21) + (m << 11) + (c << 10)
; in bijective rotated order (twin first).
;
; Kernarg (96B):
; +0x00..+0x3F: u64 ag_inbox[0..7] (48 MiB/GPU P2P Lamport AG inbox)
; +0x40: u64 local_in (cb_p2p_a[my_rank], bf16[M, col_slice])
; +0x48: u32 my_rank (0..7)
; +0x4C: u32 M (1..1024)
; +0x50: u32 col_shift (0 = 512/4K, 1 = 1024/8K)
; +0x54: u32 ag_slot_off (ag_slot << 24)
; +0x58..+0x5F: u32 _pad[2]
;
; Launch: block_x = 64, grid_x = (M << col_shift) * 64, lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro SANITIZE_B128_BF16 1 ; vbase (s28=0x0000FFFF, s29=0xFFFF0000, s30=0x00008000, s31=0x80000000)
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

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B128       20, 0, 64                  ; s[20:21]=local_in, s22=my_rank, s23=M
    R4_S_LOAD_B64        24, 0, 80                  ; s24=col_shift, s25=ag_slot_off
    R4_S_WAIT_KMCNT      0

%ifdef MS_SPX_TP4
    R4_S_ADD_CO_U32      52, 24, R_IMM(1)           ; s52 = c_shift (1 for 4K, 2 for 8K)
    R4_S_LSHL_B32        53, R_IMM(1), 52
    R4_S_SUB_CO_U32      53, 53, R_IMM(1)           ; s53 = c_mask (1 or 3)
    R4_S_LSHR_B32        26, 2, 52                  ; s26 = m
    R4_S_AND_B32         27, 2, 53                  ; s27 = c (0..1 or 0..3)
%else
    R4_S_LSHR_B32        26, 2, 24                  ; s26 = m
    R4_S_AND_B32         27, 2, 24                  ; s27 = c (0 or 1)
%endif
    R4_S_CMP_LT_U32      26, 23
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

%ifdef MS_SPX_TP4
    ; Compute 3 bijective remote peer ranks in s[56:58]
    R4_S_XOR_B32         56, 22, R_IMM(1)
    R4_S_ADD_CO_U32      57, 22, R_IMM(2)
    R4_S_AND_B32         57, 57, R_IMM(3)
    R4_S_ADD_CO_U32      58, 56, R_IMM(2)
    R4_S_AND_B32         58, 58, R_IMM(3)

    ; Load all 3 remote ag_inbox pointers into s[32:37]
    %assign _k 0
    %rep 3
    R4_S_LSHL_B32        46, (56 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      48, 0, 46
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 48, 0
    %assign _k _k + 1
    %endrep

    ; Advance local_in by tgid * 1024
    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_ADD_CO_U32      20, 20, 46
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; dst_base_off = ag_slot_off + (my_rank << 24) + (m << 12) + (c << 10) -> s50
    R4_S_LSHL_B32        50, 22, R_IMM(24)
    R4_S_ADD_CO_U32      50, 50, 25
    R4_S_LSHL_B32        46, 26, R_IMM(12)
    R4_S_ADD_CO_U32      50, 50, 46
    R4_S_LSHL_B32        46, 27, R_IMM(10)
    R4_S_ADD_CO_U32      50, 50, 46
%else
    ; Compute 7 bijective remote peer ranks in s[56:62]
    R4_S_XOR_B32         56, 22, R_IMM(1)
    R4_S_ADD_CO_U32      57, 22, R_IMM(2)
    R4_S_AND_B32         57, 57, R_IMM(7)
    R4_S_ADD_CO_U32      58, 22, R_IMM(4)
    R4_S_AND_B32         58, 58, R_IMM(7)
    R4_S_ADD_CO_U32      59, 22, R_IMM(6)
    R4_S_AND_B32         59, 59, R_IMM(7)
    R4_S_ADD_CO_U32      60, 56, R_IMM(2)
    R4_S_AND_B32         60, 60, R_IMM(7)
    R4_S_ADD_CO_U32      61, 56, R_IMM(4)
    R4_S_AND_B32         61, 61, R_IMM(7)
    R4_S_ADD_CO_U32      62, 56, R_IMM(6)
    R4_S_AND_B32         62, 62, R_IMM(7)

    ; Load all 7 remote ag_inbox pointers into s[32:45]
    %assign _k 0
    %rep 7
    R4_S_LSHL_B32        46, (56 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      48, 0, 46
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 48, 0
    %assign _k _k + 1
    %endrep

    ; Advance local_in by tgid * 1024
    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_ADD_CO_U32      20, 20, 46
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; dst_base_off = ag_slot_off + (my_rank << 22) + (m << 11) + (c << 10) -> s50
    R4_S_LSHL_B32        50, 22, R_IMM(22)
    R4_S_ADD_CO_U32      50, 50, 25
    R4_S_LSHL_B32        46, 26, R_IMM(11)
    R4_S_ADD_CO_U32      50, 50, 46
    R4_S_LSHL_B32        46, 27, R_IMM(10)
    R4_S_ADD_CO_U32      50, 50, 46
%endif

    R4_S_MOV_B32_LIT     28, 0x0000FFFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_ADD_NC_U32_E32  8, 50, 1                   ; v8 = dst_base_off + tid * 16

    R4_GLOBAL_LOAD_B128  4, 1, 20, 0
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    SANITIZE_B128_BF16   4

%ifdef MS_SPX_TP4
    %define _LAMP_REM_PEERS 3
%else
    %define _LAMP_REM_PEERS 7
%endif
    %assign _k 0
    %rep _LAMP_REM_PEERS
    G1250_GLOBAL_STORE_B128_SYS 8, 4, (32 + _k * 2), 0
    %assign _k _k + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
