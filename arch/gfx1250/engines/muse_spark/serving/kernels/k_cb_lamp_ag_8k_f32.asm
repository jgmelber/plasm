; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_ag_8k_f32.asm
; Zero-Barrier Lamport 8-GPU BF16 AllGather (1024 -> 8192) -> F32 + Self-Clear!
; Used by Batched DFlash2 (fc, o_proj, down_proj) to eliminate ALL 33 XGMI
; barriers and cut DFlash2 XGMI traffic in half!
;
; For peer == my_rank: loads local_in[m] (bf16[1024]), unpacks -> dst_out[m, peer*1024] (f32)
; For peer != my_rank: polls own_ag_inbox[ag_slot][peer][m], unpacks -> dst_out (f32),
; and clears own_ag_inbox[ag_slot][peer][m] to 0x80008000!
;
; Kernarg (48B):
; +0x00: u64 own_ag_inbox (cb_lamp_ag[my_rank])
; +0x08: u64 local_in (cb_p2p_b[my_rank], bf16[M, 1024])
; +0x10: u64 dst_out (f32[M, 8192])
; +0x18: u32 my_rank (0..7)
; +0x1C: u32 M (1..1024)
; +0x20: u32 ag_slot_off (ag_slot << 24)
; +0x24: u32 _pad
; +0x28: u64 lamp_err (NULL = no error word; see lamp_err.inc)
;
; Launch: block_x = 128, grid_x = 8 * M * 128, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/lamp_err.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = m * 8 + peer
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=own_ag, s[6:7]=local_in, s[8:9]=dst_out, s10=rank, s11=M
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = ag_slot_off
    LAMP_ERR_LOAD_PTR    0x28                       ; s[64:65] = lamp_err (+0x28, NULL = none)
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         14, 2, R_IMM(7)            ; s14 = peer (0..7)
    R4_S_LSHR_B32        15, 2, R_IMM(3)            ; s15 = m (0..M-1)
    R4_S_CMP_LT_U32      15, 11
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; dst_out += tgid * 4096 (m * 32768 + peer * 4096)
    R4_S_LSHL_B32        16, 2, R_IMM(12)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (BF16 in off)
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 0             ; v3 = tid * 32 (F32 out off)
    R4_S_MOV_B32_LIT     29, 0xFFFF0000

%ifdef MS_SPX_TP4
    R4_S_LSHR_B32        18, 14, R_IMM(1)           ; s18 = peer (0..3)
    R4_S_AND_B32         19, 14, R_IMM(1)           ; s19 = half (0..1)
    R4_S_CMP_EQ_U32      18, 10
    R4_S_CBRANCH_SCC0    .do_poll

    ; Local peer: load from local_in + (m << 12) + (half << 11)
    R4_S_LSHL_B32        16, 15, R_IMM(12)
    R4_S_LSHL_B32        17, 19, R_IMM(11)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .unpack_store

.do_poll:
    ; Remote peer: own_ag_inbox + ag_slot_off + (peer << 24) + (m << 12) + (half << 11)
    R4_S_LSHL_B32        16, 18, R_IMM(24)
    R4_S_ADD_CO_U32      16, 16, 12
    R4_S_LSHL_B32        17, 15, R_IMM(12)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_LSHL_B32        17, 19, R_IMM(11)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_V_ADD_NC_U32_E32  2, 16, 1                   ; v2 = inbox byte offset
%else
    R4_S_CMP_EQ_U32      14, 10
    R4_S_CBRANCH_SCC0    .do_poll

    ; Local peer: load from local_in + m * 2048
    R4_S_LSHL_B32        16, 15, R_IMM(11)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .unpack_store

.do_poll:
    ; Remote peer: own_ag_inbox + ag_slot_off + (peer << 22) + (m << 11)
    R4_S_LSHL_B32        16, 14, R_IMM(22)
    R4_S_ADD_CO_U32      16, 16, 12
    R4_S_LSHL_B32        17, 15, R_IMM(11)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_V_ADD_NC_U32_E32  2, 16, 1                   ; v2 = inbox byte offset
%endif

    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32_LIT     20, 0x04000000             ; spin-timeout guard

.spin:
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_LOAD_B128_SYS 4, 2, 4, 0
    R4_S_WAIT_LOADCNT    0
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), (4 + _d)
    R4_V_CMP_EQ_U32_E32  31, 10
    R4_S_CBRANCH_VCCNZ   .delay
    R4_V_AND_B32_E32     10, 29, (4 + _d)
    R4_V_CMP_EQ_U32_E32  31, 10
    R4_S_CBRANCH_VCCNZ   .delay
    %assign _d _d + 1
    %endrep

    ; Clear inbox slot to 0x80008000
    R4_V_MOV_B32_LIT     8,  0x80008000
    R4_V_MOV_B32_LIT     9,  0x80008000
    R4_V_MOV_B32_LIT     10, 0x80008000
    R4_V_MOV_B32_LIT     11, 0x80008000
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS 2, 8, 4, 0

.unpack_store:
    ; Unpack 8 BF16s in v[4..7] -> 8 F32s in v[12..19]
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (12 + _d*2 + 0), R_IMM(16), (4 + _d)
    R4_V_AND_B32_E32     (12 + _d*2 + 1), 29, (4 + _d)
    %assign _d _d + 1
    %endrep

    G1250_S_WAIT_ALU 0x4f9f  ; gfx1250 hazard: va_vdst(4)
    G1250_GLOBAL_STORE_B128 3, 12, 8, 0
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128 3, 16, 8, 16
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.delay:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      20, 20, R_IMM(1)
    LAMP_POLL_TAIL       20, .spin

    LAMP_ERR_EXITS       2, 10, 2, 20, 21
