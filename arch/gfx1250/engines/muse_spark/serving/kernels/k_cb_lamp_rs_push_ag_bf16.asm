; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_rs_push_ag_bf16.asm
; Zero-Barrier Parallel-Poll Lamport BF16 Reduce-Scatter + Direct 7-Peer AG Push!
;
; Polls own rs_inbox[my_rank] in 2 parallel 4-peer batches (peers 0..3, then 4..7)
; with deterministic 0..7 F32 accumulation, immediately clears RS inbox slots to
; 0x80008000, RNE-packs to sanitized BF16, stores local_out (cb_p2p_b[my_rank]),
; and pushes to all 7 remote peers' ag_inbox[p][ag_slot][my_rank][m, c]!
;
; Kernarg (120B):
; +0x00..+0x3F: u64 ag_inbox[0..7]
; +0x40: u64 own_rs_inbox
; +0x48: u64 local_in
; +0x50: u64 local_out
; +0x58: u32 my_rank
; +0x5C: u32 M
; +0x60: u32 col_shift
; +0x64: u32 rs_slot_off
; +0x68: u32 ag_slot_off
; +0x6C: u32 _pad
; +0x70: u64 lamp_err (NULL = no error word; see lamp_err.inc)
;
; Launch: block_x = 64, grid_x = (M << col_shift) * 64, lds_bytes = 0, vgprs = 48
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

%macro PACK_2F32_BF16_SAN 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 36, R_IMM(16), (%2)
    R4_V_AND_B32_E32     36, R_IMM(1), 36
    R4_V_ADD_NC_U32_E32  37, 28, (%2)
    R4_V_ADD_NC_U32_E32  37, R_VSRC(36), 37
    R4_V_LSHRREV_B32_E32 37, R_IMM(16), 37
    R4_V_CMP_NE_U32_E32  30, 37
    R4_V_CNDMASK_B32_E32 37, R_IMM(0), 37

    R4_V_LSHRREV_B32_E32 36, R_IMM(16), (%3)
    R4_V_AND_B32_E32     36, R_IMM(1), 36
    R4_V_ADD_NC_U32_E32  (%1), 28, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(36), (%1)
    R4_V_AND_B32_E32     (%1), 29, (%1)
    R4_V_CMP_NE_U32_E32  31, (%1)
    R4_V_CNDMASK_B32_E32 (%1), R_IMM(0), (%1)

    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 37
%endmacro

; Poll 4 peers [base .. base+3] in PARALLEL into v[12..27] (4 B128s = 16 dwords)!
; If peer == my_rank, loads from local_in (s[18:19]); else polls own_rs_inbox (s[16:17])!
%macro POLL_4_PEERS_AND_ACC 1 ; base (0 or 4)
    ; Precompute the 4 inbox offsets in v[28..31]
    %assign _i 0
    %rep 4
%ifdef MS_SPX_TP4
    R4_S_MOV_B32_LIT     52, (((%1) + _i) << 24)
%else
    R4_S_MOV_B32_LIT     52, (((%1) + _i) << 22)
%endif
    R4_S_ADD_CO_U32      52, 50, 52
    R4_V_ADD_NC_U32_E32  (28 + _i), 52, 1
    %assign _i _i + 1
    %endrep

.spin_grp_%1:
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0): the check of the poll before
    ; Issue all 4 loads in parallel!
    %assign _i 0
    %rep 4
    R4_S_CMP_EQ_U32      22, R_IMM((%1) + _i)
    R4_S_CBRANCH_SCC0    .ld_rem_%1_%[_i]
    G1250_S_WAIT_ALU 0x9f9f  ; gfx1250 hazard: va_vdst(9)
    R4_GLOBAL_LOAD_B128  (12 + _i * 4), 1, 18, 0
    R4_S_BRANCH          .ld_done_%1_%[_i]
.ld_rem_%1_%[_i]:
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_LOAD_B128_SYS (12 + _i * 4), (28 + _i), 16, 0
.ld_done_%1_%[_i]:
    %assign _i _i + 1
    %endrep

    R4_S_WAIT_LOADCNT    0

    ; Check all received BF16 words for 0x8000 (-32768) sentinel via packed v_pk_min_i16
    R4_V_MOV_B32_E32     36, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)
    %assign _i 0
    %rep 4
    R4_S_CMP_EQ_U32      22, R_IMM((%1) + _i)
    R4_S_CBRANCH_SCC1    .chk_ok_%1_%[_i]
    dd 0xcc084000 | (36), 0x1a020100 | (36) | ((12 + _i * 4 + 0) << 9)
    dd 0xcc084000 | (37), 0x1a020100 | (37) | ((12 + _i * 4 + 1) << 9)
    dd 0xcc084000 | (36), 0x1a020100 | (36) | ((12 + _i * 4 + 2) << 9)
    dd 0xcc084000 | (37), 0x1a020100 | (37) | ((12 + _i * 4 + 3) << 9)
.chk_ok_%1_%[_i]:
    %assign _i _i + 1
    %endrep
    dd 0xcc084000 | (36), 0x1a020100 | (37) | ((36) << 9)
    R4_V_LSHLREV_B32_E32 37, R_IMM(16), 36
    R4_V_AND_B32_E32     36, 29, 36
    R4_V_CMP_EQ_U32_E32  31, 37
    R4_S_MOV_B32         54, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  31, 36
    R4_S_OR_B32          54, 54, S_VCC_LO
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dly_grp_%1

    ; All 4 peers arrived! Immediately clear remote peers' RS inbox slots in parallel!
    %assign _i 0
    %rep 4
    R4_S_CMP_EQ_U32      22, R_IMM((%1) + _i)
    R4_S_CBRANCH_SCC1    .clr_sk_%1_%[_i]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS (28 + _i), 40, 16, 0
.clr_sk_%1_%[_i]:
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .acc_grp_%1

.dly_grp_%1:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      53, 53, R_IMM(1)
    LAMP_POLL_TAIL       53, .spin_grp_%1

.acc_grp_%1:
    ; Accumulate all 4 peers in exact deterministic order!
    %assign _i 0
    %rep 4
    %if (%1) == 0 && _i == 0
        %assign _j 0
        %rep 4
        R4_V_LSHLREV_B32_E32 (4 + _j*2 + 0), R_IMM(16), (12 + _j)
        R4_V_AND_B32_E32     (4 + _j*2 + 1), 29, (12 + _j)
        %assign _j _j + 1
        %endrep
    %else
        %assign _j 0
        %rep 4
        R4_V_LSHLREV_B32_E32 36, R_IMM(16), (12 + _i * 4 + _j)
        R4_V_AND_B32_E32     37, 29, (12 + _i * 4 + _j)
        R4_V_ADD_F32_E32     (4 + _j*2 + 0), R_VSRC(4 + _j*2 + 0), 36
        R4_V_ADD_F32_E32     (4 + _j*2 + 1), R_VSRC(4 + _j*2 + 1), 37
        %assign _j _j + 1
        %endrep
    %endif
    %assign _i _i + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 120, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       16, 0, 64                  ; s[16:17]=own_rs, s[18:19]=local_in, s[20:21]=local_out, s22=rank, s23=M
    R4_S_LOAD_B128       12, 0, 96                  ; s12=col_shift, s13=rs_slot_off, s14=ag_slot_off, s15=_pad
    LAMP_ERR_LOAD_PTR    0x70
    R4_S_WAIT_KMCNT      0

%ifdef MS_SPX_TP4
    R4_S_ADD_CO_U32      55, 12, R_IMM(1)           ; s55 = c_shift (1 for 4K, 2 for 8K)
    R4_S_LSHL_B32        63, R_IMM(1), 55
    R4_S_SUB_CO_U32      63, 63, R_IMM(1)           ; s63 = c_mask (1 or 3)
    R4_S_LSHR_B32        26, 2, 55                  ; s26 = m
    R4_S_AND_B32         27, 2, 63                  ; s27 = c (0..1 or 0..3)
%else
    R4_S_LSHR_B32        26, 2, 12                  ; s26 = m
    R4_S_AND_B32         27, 2, 12                  ; s27 = c (0 or 1)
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

    ; Advance local_out by tgid * 1024
    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_ADD_CO_U32      20, 20, 46
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; Advance local_in to (((m << 2) + rank) << c_shift + c) * 1024
    R4_S_LSHL_B32        46, 26, R_IMM(2)
    R4_S_ADD_CO_U32      46, 46, 22
    R4_S_LSHL_B32        46, 46, 55
    R4_S_ADD_CO_U32      46, 46, 27
    R4_S_LSHL_B32        46, 46, R_IMM(10)
    R4_S_ADD_CO_U32      18, 18, 46
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_LSHL_B32        46, 26, R_IMM(12)
    R4_S_LSHL_B32        47, 27, R_IMM(10)
    R4_S_ADD_CO_U32      46, 46, 47
    R4_S_ADD_CO_U32      50, 13, 46                 ; s50 = rs_base_off
    R4_S_LSHL_B32        51, 22, R_IMM(24)
    R4_S_ADD_CO_U32      51, 51, 14
    R4_S_ADD_CO_U32      51, 51, 46                 ; s51 = ag_dst_off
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

    ; Advance local_out by tgid * 1024
    R4_S_LSHL_B32        46, 2, R_IMM(10)
    R4_S_ADD_CO_U32      20, 20, 46
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)

    ; Advance local_in to ((m << 3) + rank) * (1024 << col_shift) + (c << 10)
    R4_S_LSHL_B32        46, 26, R_IMM(3)
    R4_S_ADD_CO_U32      46, 46, 22
    R4_S_LSHL_B32        46, 46, 12
    R4_S_ADD_CO_U32      46, 46, 27
    R4_S_LSHL_B32        46, 46, R_IMM(10)
    R4_S_ADD_CO_U32      18, 18, 46
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    R4_S_LSHL_B32        46, 26, R_IMM(11)
    R4_S_LSHL_B32        47, 27, R_IMM(10)
    R4_S_ADD_CO_U32      46, 46, 47
    R4_S_ADD_CO_U32      50, 13, 46                 ; s50 = rs_base_off
    R4_S_LSHL_B32        51, 22, R_IMM(22)
    R4_S_ADD_CO_U32      51, 51, 14
    R4_S_ADD_CO_U32      51, 51, 46                 ; s51 = ag_dst_off
%endif

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32_LIT     53, 0x04000000

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_ADD_NC_U32_E32  3, 51, 1                   ; v3 = ag_dst_off + tid * 16

    R4_V_MOV_B32_LIT     40, 0x80008000
    R4_V_MOV_B32_LIT     41, 0x80008000
    R4_V_MOV_B32_LIT     42, 0x80008000
    R4_V_MOV_B32_LIT     43, 0x80008000

    R4_S_WAIT_KMCNT      0

    ; Parallel 4-peer poll & deterministic accumulation!
    POLL_4_PEERS_AND_ACC 0
%ifndef MS_SPX_TP4
    POLL_4_PEERS_AND_ACC 4
%endif

    ; RNE-pack v[4..11] -> sanitized BF16 v[12..15]
    PACK_2F32_BF16_SAN 12, 4,  5
    PACK_2F32_BF16_SAN 13, 6,  7
    PACK_2F32_BF16_SAN 14, 8,  9
    PACK_2F32_BF16_SAN 15, 10, 11

    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128     1, 12, 20, 0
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

    LAMP_ERR_EXITS       1, 22, 2, 44, 45
