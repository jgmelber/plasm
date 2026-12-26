; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; ============================================================================
; ergo/serve/kernels/k_cb_lamp_ar2_fused_tp4_ergo.asm
; One-dispatch 4-GPU Lamport two-hop all-reduce: BF16 [M, 8192] partials -> F32 [M, 8192].
;
; Replaces k_cb_lamp_push_rs_bf16 + k_cb_lamp_rs_push_ag_bf16 + k_cb_lamp_ag_8k_f32 with one
; persistent grid of nwg workgroups of 256 threads. Workgroup w owns rows m = w, w + nwg, ... on every GPU (same mapping on all ranks, so a
; workgroup only ever waits for the same-numbered workgroup on the peers, which pushed before it
; polls: no cross-workgroup dependency, deadlock-free when nwg workgroups are resident). A thread
; owns 16 B (8 BF16) of each 4 KiB quarter of a row.
;
;   Phase A (all my rows): push quarter r of my partial (sanitized: -0.0 -> +0.0) to peer r's
;            RS inbox [rs_slot][my_rank][m]                      (3 x 4 KiB a row, SYS stores)
;   Phase B (all my rows): poll my RS inbox [rs_slot][r][m] for the 3 peers, self-clear to
;            0x8000, add my own quarter, deterministic F32 sum in rank order 0..3, RNE-pack to
;            sanitized BF16, push to the 3 peers' AG inbox [ag_slot][my_rank][m] and write my
;            quarter of the F32 output
;   Phase C (all my rows): poll my AG inbox [ag_slot][r][m], self-clear, unpack to F32 output
;
; Bit-identical to the three-kernel path (same 0..3 F32 order, same RNE pack), on every GPU.
; Inbox layout and slot rotation as the old kernels: [slot << 26][rank << 24][m << 12], 3 slots.
;
; Kernarg (112 B):
; +0x00..+0x1F: u64 rs_inbox[0..3]   (cb_lamp_rs[r])
; +0x20..+0x3F: u64 ag_inbox[0..3]   (cb_lamp_ag[r])
; +0x40: u64 local_in  (cb_p2p_a[my_rank], bf16[M, 8192])
; +0x48: u64 dst_out   (f32[M, 8192])
; +0x50: u32 my_rank (0..3)
; +0x54: u32 M (1..4096)
; +0x58: u32 rs_slot_off (slot << 26)
; +0x5C: u32 ag_slot_off (slot << 26)
; +0x60: u64 lamp_err (NULL = no error word; see lamp_err.inc)
; +0x68: u32 nwg (grid size in workgroups)
; +0x6C: u32 spin limit (polls a row before timing out; 0 = 0x04000000)
;
; Launch: block_x = 256, grid_x = nwg * 256 (nwg <= M, all resident: <= 1024), lds 0, vgprs 112
;
; Transport experiments (tests/ar_bench.py --kernel): the -DAR2_EXP_* branches below, not built by the Makefile.
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "../../muse_spark/serving/kernels/lamp_err.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B128_SYS 4 ; vdst, vaddr, saddr, offset
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4 ; vaddr, vdata, saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro ST128 4 ; vaddr, vdata, saddr, offset (plain store)
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; ---- registers ---------------------------------------------------------------
; s[0:1] kernarg, s2 tgid
; s8 0xFFFF0000, s9 0x80000000, s10 0x0000FFFF, s11 0x00008000, s12 0x00007FFF
; s[16+2r] rs_inbox[r] + rs_slot + (rank << 24)   (RS push base, peer r)
; s[24+2r] ag_inbox[r] + ag_slot + (rank << 24)   (AG push base, peer r)
; s[32:33] local_in, s[34:35] dst_out, s36 rank, s37 M, s38 rs_slot, s39 ag_slot, s40 nwg, s41 spin
; s[42:43] own RS inbox + rs_slot, s[46:47] own AG inbox + ag_slot
; s[48:49] local_in + m*16K, s[50:51] dst_out + m*32K, s[52:53] own RS + m*4K, s[54:55] own AG + m*4K
; s56 m, s57 spin counter, s58/s60/s61 scratch, s59 not-arrived flag
; v0 tid, v1 tid*16, v2 tid*32, v3 (m << 12) + tid*16, v[4+r] (r << 24) + tid*16
; v[8+4r .. 11+4r] V[r] (16 B of rank r), v[24..31] F32 sum, v[32..35] packed BF16,
; v[36..39] 0x80008000, v40/v41 scratch, v[64+8r .. 71+8r] F32 out of rank r
%define S_HI   8
%define S_SIGN 9
%define S_LO   10
%define S_SENT 11
%define S_RND  12

; per-rank uniform skip: run the following block only when r != rank (or == rank)
%macro IF_PEER 2 ; r, label
    R4_S_CMP_EQ_U32      36, R_IMM(%1)
    R4_S_CBRANCH_SCC1    %2
%endmacro
%macro IF_SELF 2 ; r, label
    R4_S_CMP_EQ_U32      36, R_IMM(%1)
    R4_S_CBRANCH_SCC0    %2
%endmacro

; 64-bit SGPR pair dst = src + u32 sgpr
%macro SADD64 3 ; dst (even), src (even), u32 sgpr
    R4_S_ADD_CO_U32      (%1), (%2), (%3)
    R4_S_ADD_CO_CI_U32   ((%1) + 1), ((%2) + 1), R_IMM(0)
%endmacro

; sanitize 4 BF16 dwords in place (-0.0 -> +0.0). Scratch v40, v41.
%macro SANITIZE4 1 ; vbase
    %assign _d 0
    %rep 4
    R4_V_AND_B32_E32     40, S_LO, ((%1) + _d)
    R4_V_CMP_NE_U32_E32  S_SENT, 40
    R4_V_CNDMASK_B32_E32 40, R_IMM(0), 40
    R4_V_AND_B32_E32     41, S_HI, ((%1) + _d)
    R4_V_CMP_NE_U32_E32  S_SIGN, 41
    R4_V_CNDMASK_B32_E32 41, R_IMM(0), 41
    R4_V_OR_B32_E32      ((%1) + _d), R_VSRC(40), 41
    %assign _d _d + 1
    %endrep
%endmacro

; s59 |= lanes where any BF16 of the 4 dwords at vbase is the 0x8000 sentinel. Scratch v40.
%macro CHK4 1 ; vbase
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 40, R_IMM(16), ((%1) + _d)
    R4_V_CMP_EQ_U32_E32  S_SIGN, 40
    R4_S_OR_B32          59, 59, S_VCC_LO
    R4_V_AND_B32_E32     40, S_HI, ((%1) + _d)
    R4_V_CMP_EQ_U32_E32  S_SIGN, 40
    R4_S_OR_B32          59, 59, S_VCC_LO
    %assign _d _d + 1
    %endrep
%endmacro

; RNE-pack F32 (vlo, vhi) -> sanitized BF16x2 vdst. Scratch v40, v41.
%macro PACK2 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 41, R_IMM(16), (%2)
    R4_V_AND_B32_E32     41, R_IMM(1), 41
    R4_V_ADD_NC_U32_E32  40, S_RND, (%2)
    R4_V_ADD_NC_U32_E32  40, R_VSRC(41), 40
    R4_V_LSHRREV_B32_E32 40, R_IMM(16), 40
    R4_V_CMP_NE_U32_E32  S_SENT, 40
    R4_V_CNDMASK_B32_E32 40, R_IMM(0), 40
    R4_V_LSHRREV_B32_E32 41, R_IMM(16), (%3)
    R4_V_AND_B32_E32     41, R_IMM(1), 41
    R4_V_ADD_NC_U32_E32  (%1), S_RND, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(41), (%1)
    R4_V_AND_B32_E32     (%1), S_HI, (%1)
    R4_V_CMP_NE_U32_E32  S_SIGN, (%1)
    R4_V_CNDMASK_B32_E32 (%1), R_IMM(0), (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 40
%endmacro

; unpack 4 BF16 dwords at vsrc -> 8 F32 at vdst
%macro UNPACK4 2 ; vdst, vsrc
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 ((%1) + 2 * _d), R_IMM(16), ((%2) + _d)
    R4_V_AND_B32_E32     ((%1) + 2 * _d + 1), S_HI, ((%2) + _d)
    %assign _d _d + 1
    %endrep
%endmacro

; per-row SGPR bases from s56 = m
%macro ROW_BASES 0
    R4_S_LSHL_B32        58, 56, R_IMM(14)
    SADD64               48, 32, 58             ; local_in + m*16K
    R4_S_LSHL_B32        58, 56, R_IMM(15)
    SADD64               50, 34, 58             ; dst_out + m*32K
    R4_S_LSHL_B32        58, 56, R_IMM(12)
    SADD64               52, 42, 58             ; own RS + m*4K
    SADD64               54, 46, 58             ; own AG + m*4K
    G1250_S_WAIT_ALU     0xff83                 ; vm_vsrc(0): earlier stores have read v3 / data VGPRs
    R4_V_ADD_NC_U32_E32  3, 58, 1               ; v3 = (m << 12) + tid*16
%endmacro

; poll the 3 peers' 16 B at s[%1:%1+1] + v[4+r] into V[r] until none is the sentinel, then
; self-clear them. %2 = unique tag.
%macro POLL3_CLEAR 2
    R4_S_MOV_B32         57, 41
.spin_%2:
    %assign _r 0
    %rep 4
    IF_PEER              _r, .pl_sk_%2_%[_r]
    G1250_GLOBAL_LOAD_B128_SYS (8 + 4 * _r), (4 + _r), (%1), 0
.pl_sk_%2_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         59, R_IMM(0)
    %assign _r 0
    %rep 4
    IF_PEER              _r, .ck_sk_%2_%[_r]
    CHK4                 (8 + 4 * _r)
.ck_sk_%2_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .arrived_%2
    R4_S_NOP             15
    R4_S_SUB_CO_U32      57, 57, R_IMM(1)
    LAMP_POLL_TAIL       57, .spin_%2
.arrived_%2:
    %assign _r 0
    %rep 4
    IF_PEER              _r, .cl_sk_%2_%[_r]
    G1250_GLOBAL_STORE_B128_SYS (4 + _r), 36, (%1), 0
.cl_sk_%2_%[_r]:
    %assign _r _r + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 112, 0, 112, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       16, 0, 0x00                ; rs_inbox[0..3]
    R4_S_LOAD_B256       24, 0, 0x20                ; ag_inbox[0..3]
    R4_S_LOAD_B128       32, 0, 0x40                ; local_in, dst_out
    R4_S_LOAD_B128       36, 0, 0x50                ; rank, M, rs_slot, ag_slot
    R4_S_LOAD_B64        40, 0, 0x68                ; nwg, spin
    LAMP_ERR_LOAD_PTR    0x60
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 37
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_ok
    R4_S_MOV_B32_LIT     41, 0x04000000
.spin_ok:
    ; own inbox bases: kernarg[rank], kernarg[4 + rank]
    R4_S_LSHL_B32        58, 36, R_IMM(3)
    SADD64               44, 0, 58
    R4_S_LOAD_B64        42, 44, 0x00
    R4_S_LOAD_B64        46, 44, 0x20

    ; peer push bases += slot + (rank << 24)
    R4_S_LSHL_B32        60, 36, R_IMM(24)
    R4_S_ADD_CO_U32      61, 60, 39                 ; s61 = ag_slot + (rank << 24)
    R4_S_ADD_CO_U32      60, 60, 38                 ; s60 = rs_slot + (rank << 24)
    %assign _r 0
    %rep 4
    SADD64               (16 + 2 * _r), (16 + 2 * _r), 60
    SADD64               (24 + 2 * _r), (24 + 2 * _r), 61
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32_LIT     S_HI,   0xFFFF0000
    R4_S_MOV_B32_LIT     S_SIGN, 0x80000000
    R4_S_MOV_B32_LIT     S_LO,   0x0000FFFF
    R4_S_MOV_B32_LIT     S_SENT, 0x00008000
    R4_S_MOV_B32_LIT     S_RND,  0x00007FFF

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32
    %assign _r 0
    %rep 4
    R4_S_MOV_B32_LIT     58, (_r << 24)
    R4_V_ADD_NC_U32_E32  (4 + _r), 58, 1            ; v[4+r] = (r << 24) + tid*16
    %assign _r _r + 1
    %endrep
    R4_V_MOV_B32_LIT     36, 0x80008000
    R4_V_MOV_B32_LIT     37, 0x80008000
    R4_V_MOV_B32_LIT     38, 0x80008000
    R4_V_MOV_B32_LIT     39, 0x80008000

    R4_S_WAIT_KMCNT      0
    R4_S_ADD_CO_U32      42, 42, 38                 ; own RS + rs_slot
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_ADD_CO_U32      46, 46, 39                 ; own AG + ag_slot
    R4_S_ADD_CO_CI_U32   47, 47, R_IMM(0)

    ; ======================= Phase A: RS push ======================================
    R4_S_MOV_B32         56, 2
%ifdef AR2_EXP_MIX
.y_row:
    ROW_BASES
    R4_S_XOR_B32         60, 36, R_IMM(1)           ; push peer
    R4_S_ADD_CO_U32      61, 36, R_IMM(2)
    R4_S_AND_B32         61, 61, R_IMM(3)           ; pull peer
    G1250_S_WAIT_ALU     0x0f9f
    %assign _r 0
    %rep 4
    R4_S_CMP_EQ_U32      60, R_IMM(_r)
    R4_S_CBRANCH_SCC0    .y_l1_%[_r]
    R4_GLOBAL_LOAD_B128  (8 + 4 * _r), 1, 48, (_r * 4096)
.y_l1_%[_r]:
    R4_S_CMP_EQ_U32      61, R_IMM(_r)
    R4_S_CBRANCH_SCC0    .y_l2_%[_r]
    G1250_GLOBAL_LOAD_B128_SYS (8 + 4 * _r), 3, (16 + 2 * _r), 0
.y_l2_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _r 0
    %rep 4
    R4_S_CMP_EQ_U32      60, R_IMM(_r)
    R4_S_CBRANCH_SCC0    .y_s1_%[_r]
    G1250_GLOBAL_STORE_B128_SYS 3, (8 + 4 * _r), (16 + 2 * _r), 0
.y_s1_%[_r]:
    R4_S_CMP_EQ_U32      61, R_IMM(_r)
    R4_S_CBRANCH_SCC0    .y_s2_%[_r]
    ST128                1, (8 + 4 * _r), 50, (_r * 4096)
.y_s2_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_ADD_CO_U32      56, 56, 40
    R4_S_CMP_LT_U32      56, 37
    R4_S_CBRANCH_SCC1    .y_row
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%endif
%ifdef AR2_EXP_PULL
.x_row:
    ROW_BASES
    G1250_S_WAIT_ALU     0x0f9f
    %assign _r 0
    %rep 4
    IF_PEER              _r, .x_ld_sk_%[_r]
%ifdef AR2_EXP_ONE_PEER
    R4_S_XOR_B32         58, 36, R_IMM(1)
    R4_S_CMP_EQ_U32      58, R_IMM(_r)
    R4_S_CBRANCH_SCC0    .x_ld_sk_%[_r]
%endif
%ifdef AR2_EXP_PLAIN
    R4_GLOBAL_LOAD_B128  (8 + 4 * _r), 3, (16 + 2 * _r), 0
%else
    G1250_GLOBAL_LOAD_B128_SYS (8 + 4 * _r), 3, (16 + 2 * _r), 0
%endif
.x_ld_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _r 0
    %rep 4
    IF_PEER              _r, .x_st_sk_%[_r]
    ST128                1, (8 + 4 * _r), 50, (_r * 4096)
.x_st_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_ADD_CO_U32      56, 56, 40
    R4_S_CMP_LT_U32      56, 37
    R4_S_CBRANCH_SCC1    .x_row
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%endif
.a_row:
    ROW_BASES
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0)
    %assign _r 0
    %rep 4
    IF_PEER              _r, .a_ld_sk_%[_r]
    R4_GLOBAL_LOAD_B128  (8 + 4 * _r), 1, 48, (_r * 4096)
.a_ld_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _r 0
    %rep 4
    IF_PEER              _r, .a_st_sk_%[_r]
%ifdef AR2_EXP_ONE_PEER
    R4_S_XOR_B32         58, 36, R_IMM(1)
    R4_S_CMP_EQ_U32      58, R_IMM(_r)
    R4_S_CBRANCH_SCC0    .a_st_sk_%[_r]
%endif
    SANITIZE4            (8 + 4 * _r)
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0)
%ifdef AR2_EXP_PLAIN
    ST128                3, (8 + 4 * _r), (16 + 2 * _r), 0
%else
    G1250_GLOBAL_STORE_B128_SYS 3, (8 + 4 * _r), (16 + 2 * _r), 0
%endif
.a_st_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_ADD_CO_U32      56, 56, 40
    R4_S_CMP_LT_U32      56, 37
    R4_S_CBRANCH_SCC1    .a_row

%ifdef AR2_EXP_PUSH_ONLY
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%endif
    ; ======================= Phase B: RS reduce + AG push ==========================
    R4_S_MOV_B32         56, 2
.b_row:
    ROW_BASES
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0)
    %assign _r 0
    %rep 4
    IF_SELF              _r, .b_ld_sk_%[_r]
    R4_GLOBAL_LOAD_B128  (8 + 4 * _r), 1, 48, (_r * 4096)
.b_ld_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    POLL3_CLEAR          52, b
    ; deterministic F32 sum in rank order 0..3 (own quarter at V[rank], already loaded)
    UNPACK4              24, 8
    %assign _r 1
    %rep 3
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 40, R_IMM(16), (8 + 4 * _r + _d)
    R4_V_AND_B32_E32     41, S_HI, (8 + 4 * _r + _d)
    R4_V_ADD_F32_E32     (24 + 2 * _d), R_VSRC(24 + 2 * _d), 40
    R4_V_ADD_F32_E32     (25 + 2 * _d), R_VSRC(25 + 2 * _d), 41
    %assign _d _d + 1
    %endrep
    %assign _r _r + 1
    %endrep
    PACK2                32, 24, 25
    PACK2                33, 26, 27
    PACK2                34, 28, 29
    PACK2                35, 30, 31
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0)
    %assign _r 0
    %rep 4
    IF_PEER              _r, .b_st_sk_%[_r]
    G1250_GLOBAL_STORE_B128_SYS 3, 32, (24 + 2 * _r), 0
.b_st_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    ; own quarter of the F32 output (the rounded value, as the peers will see it)
    UNPACK4              64, 32
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0)
    %assign _r 0
    %rep 4
    IF_SELF              _r, .b_out_sk_%[_r]
    ST128 2, 64, 50, (_r * 8192)
    ST128 2, 68, 50, (_r * 8192 + 16)
.b_out_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_ADD_CO_U32      56, 56, 40
    R4_S_CMP_LT_U32      56, 37
    R4_S_CBRANCH_SCC1    .b_row

    ; ======================= Phase C: AG consume ===================================
    R4_S_MOV_B32         56, 2
.c_row:
    ROW_BASES
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0)
    POLL3_CLEAR          54, c
    %assign _r 0
    %rep 4
    IF_PEER              _r, .c_out_sk_%[_r]
    UNPACK4              (64 + 8 * _r), (8 + 4 * _r)
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0)
    ST128 2, (64 + 8 * _r), 50, (_r * 8192)
    ST128 2, (68 + 8 * _r), 50, (_r * 8192 + 16)
.c_out_sk_%[_r]:
    %assign _r _r + 1
    %endrep
    R4_S_ADD_CO_U32      56, 56, 40
    R4_S_CMP_LT_U32      56, 37
    R4_S_CBRANCH_SCC1    .c_row

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    LAMP_ERR_EXITS       5, 36, 2, 40, 41
