; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_ag_bf16_8gpu.asm
; Zero-Barrier Lamport 8-GPU BF16 AllGather (512 -> 4096) + Self-Clear!
;
; For peer == my_rank: copies local_in[m] -> dst_out[m, peer*512]
; For peer != my_rank: polls own_ag_inbox[ag_slot][peer][m], stores to dst_out,
; and clears own_ag_inbox[ag_slot][peer][m] to 0x80008000!
;
; Kernarg (48B):
; +0x00: u64 own_ag_inbox (ag_inbox[my_rank])
; +0x08: u64 local_in (cb_p2p_b[my_rank], bf16[M, 512])
; +0x10: u64 dst_out (bf16[M, 4096])
; +0x18: u32 my_rank (0..7)
; +0x1C: u32 M (1..1024)
; +0x20: u32 ag_slot_off (ag_slot << 24)
; +0x24..+0x2F: u32 _pad[3]
;
; Launch: block_x = 64, grid_x = 8 * M * 64, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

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
    R4_S_WAIT_KMCNT      0

    R4_S_AND_B32         14, 2, R_IMM(7)            ; s14 = peer (0..7)
    R4_S_LSHR_B32        15, 2, R_IMM(3)            ; s15 = m (0..M-1)
    R4_S_CMP_LT_U32      15, 11
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; dst_out += tgid * 1024
    R4_S_LSHL_B32        16, 2, R_IMM(10)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16

%ifdef MS_SPX_TP4
    R4_S_AND_B32         19, 14, R_IMM(1)           ; s19 = sub (0..1)
    R4_S_LSHR_B32        18, 14, R_IMM(1)           ; s18 = peer (0..3)
    R4_S_CMP_EQ_U32      18, 10
    R4_S_CBRANCH_SCC0    .do_poll

    ; Local peer: load from local_in + (m << 11) + (sub << 10)
    R4_S_LSHL_B32        16, 15, R_IMM(11)
    R4_S_LSHL_B32        17, 19, R_IMM(10)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    G1250_GLOBAL_STORE_B128 1, 4, 8, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.do_poll:
    ; Remote peer: own_ag_inbox + ag_slot_off + (peer << 24) + (m << 12) + (sub << 10)
    R4_S_LSHL_B32        16, 18, R_IMM(24)
    R4_S_ADD_CO_U32      16, 16, 12
    R4_S_LSHL_B32        17, 15, R_IMM(12)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_LSHL_B32        17, 19, R_IMM(10)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_V_ADD_NC_U32_E32  2, 16, 1                   ; v2 = inbox byte offset
%else
    R4_S_CMP_EQ_U32      14, 10
    R4_S_CBRANCH_SCC0    .do_poll

    ; Local peer: load from local_in + m * 1024
    R4_S_LSHL_B32        16, 15, R_IMM(10)
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    G1250_GLOBAL_STORE_B128 1, 4, 8, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.do_poll:
    ; Remote peer: own_ag_inbox + ag_slot_off + (peer << 22) + (m << 11)
    R4_S_LSHL_B32        16, 14, R_IMM(22)
    R4_S_ADD_CO_U32      16, 16, 12
    R4_S_LSHL_B32        17, 15, R_IMM(11)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_V_ADD_NC_U32_E32  2, 16, 1                   ; v2 = inbox byte offset
%endif

    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32_LIT     20, 0x04000000             ; spin-timeout guard

.spin:
    G1250_GLOBAL_LOAD_B128_SYS 4, 2, 4, 0
    R4_S_WAIT_LOADCNT    0
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 3, R_IMM(16), (4 + _d)
    R4_V_CMP_EQ_U32_E32  31, 3
    R4_S_CBRANCH_VCCNZ   .delay
    R4_V_AND_B32_E32     3, 29, (4 + _d)
    R4_V_CMP_EQ_U32_E32  31, 3
    R4_S_CBRANCH_VCCNZ   .delay
    %assign _d _d + 1
    %endrep

    ; Store to dst_out AND clear inbox slot to 0x80008000
    G1250_GLOBAL_STORE_B128 1, 4, 8, 0
    R4_V_MOV_B32_LIT     8,  0x80008000
    R4_V_MOV_B32_LIT     9,  0x80008000
    R4_V_MOV_B32_LIT     10, 0x80008000
    R4_V_MOV_B32_LIT     11, 0x80008000
    G1250_GLOBAL_STORE_B128_SYS 2, 8, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.delay:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
