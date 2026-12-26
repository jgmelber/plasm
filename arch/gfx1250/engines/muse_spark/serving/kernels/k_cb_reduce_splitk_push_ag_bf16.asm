; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_reduce_splitk_push_ag_bf16.asm
; Fused Split-K Reduction (F32 partials[split_k, M, 1024]) -> Local BF16
; + Direct 7-Peer Lamport AG Push (B128_SYS, bijective rotated order)!
; Eliminates standalone k_cb_lamp_push_ag_bf16 for D2 post_expert_proj
; (-62 dispatches/step & -1 HBM4 round-trip/layer)!
;
; Kernarg (112B, 16B-aligned):
; +0x00..+0x3F: u64 ag_inbox[0..7]
; +0x40: u64 local_out (bf16[M, 1024], cb_p2p_a[my_rank])
; +0x48: u64 partials_ptr (f32[split_k, M, 1024])
; +0x50: u32 M (1..1024)
; +0x54: u32 split_k (2..32)
; +0x58: u32 my_rank (0..7)
; +0x5C: u32 ag_slot_off (ag_slot << 24)
; +0x60..+0x6F: u64 _pad[2]
;
; Launch: block_x = 64, grid_x = (M << 1) * 64, lds_bytes = 0, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PACK_2F32_BF16_SAN 3 ; vdst, vlo, vhi (scratch v24, v25; s28=0x7FFF, s29=0xFFFF0000, s30=0x8000, s31=0x80000000)
    R4_V_LSHRREV_B32_E32 24, R_IMM(16), (%2)
    R4_V_AND_B32_E32     24, R_IMM(1), 24
    R4_V_ADD_NC_U32_E32  25, 28, (%2)
    R4_V_ADD_NC_U32_E32  25, R_VSRC(24), 25
    R4_V_LSHRREV_B32_E32 25, R_IMM(16), 25
    R4_V_CMP_NE_U32_E32  30, 25
    R4_V_CNDMASK_B32_E32 25, R_IMM(0), 25

    R4_V_LSHRREV_B32_E32 24, R_IMM(16), (%3)
    R4_V_AND_B32_E32     24, R_IMM(1), 24
    R4_V_ADD_NC_U32_E32  (%1), 28, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(24), (%1)
    R4_V_AND_B32_E32     (%1), 29, (%1)
    R4_V_CMP_NE_U32_E32  31, (%1)
    R4_V_CNDMASK_B32_E32 (%1), R_IMM(0), (%1)

    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 25
%endmacro

GFX1250_KERNEL_DESC 256, 112, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = m*2 + c
    R4_S_LOAD_B256       16, 0, 64                  ; s[16:17]=local_out, s[18:19]=partials, s20=M, s21=split_k, s22=rank, s23=ag_slot
    R4_S_WAIT_KMCNT      0

%ifdef MS_SPX_TP4
    R4_S_LSHR_B32        24, 2, R_IMM(2)            ; s24 = m
    R4_S_AND_B32         25, 2, R_IMM(3)            ; s25 = c (0..3)
%else
    R4_S_LSHR_B32        24, 2, R_IMM(1)            ; s24 = m
    R4_S_AND_B32         25, 2, R_IMM(1)            ; s25 = c (0 or 1)
%endif
    R4_S_CMP_LT_U32      24, 20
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

    ; Async-load all 3 remote ag_inbox pointers into s[32:37]
    %assign _k 0
    %rep 3
    R4_S_LSHL_B32        46, (56 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      48, 0, 46
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 48, 0
    %assign _k _k + 1
    %endrep

    ; Advance local_out += tgid * 1024; partials += tgid * 2048; slice_stride = M * 8192 (s26)
    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_ADD_CO_U32      16, 16, 46
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_S_LSHL_B32        46, 2, R_IMM(11)
    R4_S_ADD_CO_U32      18, 18, 46
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LSHL_B32        26, 20, R_IMM(13)          ; s26 = M * 2048 * 4

    ; ag_dst_off = ag_slot_off + (my_rank << 24) + (m << 12) + (c << 10) -> s50
    R4_S_LSHL_B32        50, 22, R_IMM(24)
    R4_S_ADD_CO_U32      50, 50, 23
    R4_S_LSHL_B32        46, 24, R_IMM(12)
    R4_S_ADD_CO_U32      50, 50, 46
    R4_S_LSHL_B32        46, 25, R_IMM(10)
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

    ; Async-load all 7 remote ag_inbox pointers into s[32:45]
    %assign _k 0
    %rep 7
    R4_S_LSHL_B32        46, (56 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      48, 0, 46
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 48, 0
    %assign _k _k + 1
    %endrep

    ; Advance local_out += tgid * 1024; partials += tgid * 2048; slice_stride = M * 4096 (s26)
    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_ADD_CO_U32      16, 16, 46
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_S_LSHL_B32        46, 2, R_IMM(11)
    R4_S_ADD_CO_U32      18, 18, 46
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LSHL_B32        26, 20, R_IMM(12)          ; s26 = M * 1024 * 4

    ; ag_dst_off = ag_slot_off + (my_rank << 22) + (m << 11) + (c << 10) -> s50
    R4_S_LSHL_B32        50, 22, R_IMM(22)
    R4_S_ADD_CO_U32      50, 50, 23
    R4_S_LSHL_B32        46, 24, R_IMM(11)
    R4_S_ADD_CO_U32      50, 50, 46
    R4_S_LSHL_B32        46, 25, R_IMM(10)
    R4_S_ADD_CO_U32      50, 50, 46
%endif

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000

    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid * 32 (8 F32s)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = tid * 16 (8 BF16s)
    R4_V_ADD_NC_U32_E32  3, 50, 2                   ; v3 = ag_dst_off + tid * 16

    ; Load slice 0 -> v[4..11]
    R4_GLOBAL_LOAD_B128  4, 1, 18, 0
    R4_GLOBAL_LOAD_B128  8, 1, 18, 16
    R4_S_ADD_CO_U32      18, 18, 26
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_MOV_B32         27, R_IMM(1)

    ; Fast 3-slice burst (overlaps slices 1,2,3 behind slice 0's wait on first iter!)
    R4_S_CMP_GE_U32      21, R_IMM(4)
    R4_S_CBRANCH_SCC0    .sk_wait0
    %assign _bi 0
    %rep 3
    R4_GLOBAL_LOAD_B128  (16 + _bi * 8),     1, 18, 0
    R4_GLOBAL_LOAD_B128  (16 + _bi * 8 + 4), 1, 18, 16
    R4_S_ADD_CO_U32      18, 18, 26
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    %assign _bi _bi + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _bi 0
    %rep 3
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (4 + _j), R_VSRC(4 + _j), (16 + _bi * 8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _bi _bi + 1
    %endrep
    R4_S_MOV_B32         27, R_IMM(4)
.sk_b3_lp:
    R4_S_ADD_CO_U32      46, 27, R_IMM(2)
    R4_S_CMP_LT_U32      46, 21
    R4_S_CBRANCH_SCC0    .sk_lp
    %assign _bi 0
    %rep 3
    R4_GLOBAL_LOAD_B128  (16 + _bi * 8),     1, 18, 0
    R4_GLOBAL_LOAD_B128  (16 + _bi * 8 + 4), 1, 18, 16
    R4_S_ADD_CO_U32      18, 18, 26
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    %assign _bi _bi + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _bi 0
    %rep 3
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (4 + _j), R_VSRC(4 + _j), (16 + _bi * 8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _bi _bi + 1
    %endrep
    R4_S_ADD_CO_U32      27, 27, R_IMM(3)
    R4_S_BRANCH          .sk_b3_lp

.sk_wait0:
    R4_S_WAIT_LOADCNT    0

.sk_lp:
    R4_S_CMP_LT_U32      27, 21
    R4_S_CBRANCH_SCC0    .sk_done
    R4_GLOBAL_LOAD_B128  16, 1, 18, 0
    R4_GLOBAL_LOAD_B128  20, 1, 18, 16
    R4_S_ADD_CO_U32      18, 18, 26
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (4 + _j), R_VSRC(4 + _j), (16 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_BRANCH          .sk_lp
.sk_done:

    ; Pack 8 F32s -> 4 sanitized BF16 dwords v[12..15]
    PACK_2F32_BF16_SAN   12, 4,  5
    PACK_2F32_BF16_SAN   13, 6,  7
    PACK_2F32_BF16_SAN   14, 8,  9
    PACK_2F32_BF16_SAN   15, 10, 11

    R4_S_WAIT_KMCNT      0

    ; Store local BF16 + fire ALL remote AG B128_SYS pushes in parallel!
    G1250_GLOBAL_STORE_B128 2, 12, 16, 0
    %assign _k 0
%ifdef MS_SPX_TP4
    %define _LAMP_REM_PEERS 3
%else
    %define _LAMP_REM_PEERS 7
%endif
    %assign _k 0
    %rep _LAMP_REM_PEERS
    G1250_GLOBAL_STORE_B128_SYS 3, 12, (32 + _k * 2), 0
    %assign _k _k + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
