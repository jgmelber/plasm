; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_split_rtr_preexp_push_ag_bf16.asm
; Fused Split router_preexp_proj[M, 768] -> router_logits[M, 256] (F32)
; + preexp_local[M, 512] (BF16) + Direct 7-Peer Lamport AG Push (B128_SYS)!
; Eliminates k_cb_lamp_push_ag_bf16 (-62 dispatches/step & -1 HBM4 pass)!
; Target: gfx1250, Wave32, 64 threads/WG = 1 token
;
; Kernarg (112B):
; +0x00..+0x3F: u64 ag_inbox[0..7]
; +0x40: u64 router_out (f32[M, 256])
; +0x48: u64 preexp_bf16 (bf16[M, 512], local cb_p2p_a[my_rank])
; +0x50: u64 rp_in (f32[M, 768])
; +0x58: u32 my_rank (0..7)
; +0x5C: u32 M (1..1024)
; +0x60: u32 ag_slot_off (ag_slot << 24)
; +0x64..+0x6F: u32 _pad[3]
;
; Launch: block_x = 64, grid_x = M * 64, lds_bytes = 0, vgprs = 24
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

; RNE pack 2 F32s -> sanitized BF16 dword (-0.0 -> +0.0). Scratch: v20, v21.
; s28=0x7FFF, s29=0xFFFF0000, s30=0x00008000, s31=0x80000000
%macro PACK_2F32_BF16_SAN 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%2)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  21, 28, (%2)
    R4_V_ADD_NC_U32_E32  21, R_VSRC(20), 21
    R4_V_LSHRREV_B32_E32 21, R_IMM(16), 21
    R4_V_CMP_NE_U32_E32  30, 21
    R4_V_CNDMASK_B32_E32 21, R_IMM(0), 21

    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%3)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  (%1), 28, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(20), (%1)
    R4_V_AND_B32_E32     (%1), 29, (%1)
    R4_V_CMP_NE_U32_E32  31, (%1)
    R4_V_CNDMASK_B32_E32 (%1), R_IMM(0), (%1)

    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 21
%endmacro

GFX1250_KERNEL_DESC 256, 112, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..M-1)
    R4_S_LOAD_B256       16, 0, 64                  ; s[16:17]=rtr, s[18:19]=pre_bf16, s[20:21]=rp_in, s22=my_rank, s23=M
    R4_S_LOAD_B32        24, 0, 96                  ; s24 = ag_slot_off
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 23
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:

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

    ; Advance router_out (+= tok * 1024), preexp_bf16 (+= tok * 1024), rp_in (+= tok * 3072)
    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_ADD_CO_U32      16, 16, 46
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 46
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_LSHL_B32        47, 2, R_IMM(11)
    R4_S_ADD_CO_U32      48, 46, 47
    R4_S_ADD_CO_U32      20, 20, 48
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; ag_dst_off = ag_slot_off + (my_rank << 22) + (tok << 11) -> s50
    R4_S_LSHL_B32        50, 22, R_IMM(22)
    R4_S_ADD_CO_U32      50, 50, 24
    R4_S_ADD_CO_U32      50, 50, 47

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32
    R4_V_ADD_NC_U32_E32  3, 50, 1                   ; v3 = ag_dst_off + tid * 16

    R4_GLOBAL_LOAD_B128  4,  1, 20, 0               ; router[tid*4 .. +3]
    R4_GLOBAL_LOAD_B128  8,  2, 20, 1024            ; preexp[tid*8 .. +3]
    R4_GLOBAL_LOAD_B128  12, 2, 20, 1040            ; preexp[tid*8+4 .. +7]
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    G1250_GLOBAL_STORE_B128 1, 4, 16, 0             ; store router_logits (F32)

    PACK_2F32_BF16_SAN   16, 8,  9
    PACK_2F32_BF16_SAN   17, 10, 11
    PACK_2F32_BF16_SAN   18, 12, 13
    PACK_2F32_BF16_SAN   19, 14, 15

    ; Store local preexp_bf16 AND fire all 7 remote AG inbox B128_SYS pushes in parallel!
    G1250_GLOBAL_STORE_B128 1, 16, 18, 0
    %assign _k 0
    %rep 7
    G1250_GLOBAL_STORE_B128_SYS 3, 16, (32 + _k * 2), 0
    %assign _k _k + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
