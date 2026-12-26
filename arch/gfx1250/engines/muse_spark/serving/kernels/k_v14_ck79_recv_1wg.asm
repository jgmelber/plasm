; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ck79_recv_1wg.asm — A2 Arm 2 Consumer: 1-WG/Token CK79 Receiver (ZERO L2 Barriers)
;
; Receives 3 remote peers' 128B-aligned 2048-col AG shards pushed directly by
; d3_post_push_n64.asm into own_ag_inbox[slot][p] + reads local rank's 2048-col
; shard from local_in, then executes:
;   - Single-loop parallel 3-peer AG poll (3x B128_SYS for p != my_rank) with
;     -0.0 (0x8000) sentinel + MSG_RTN_GET_REALTIME timeout (<= 5 ms = 500,000
;     ticks @ 100 MHz) + finite poll cap + peer-visible SCOPE_SYS sticky
;     health/abort word + uniform 8-wave exit around every s_barrier.
;   - Immediate same-round B128_SYS self-clear of active rows 0..M-1 (3 remote
;     peers only) back to 0x80008000.
;   - post_ffn_norm (ZC_INSCALED: z = ag * (1 + post_ffn_w), exact paired-quarter
;     (q0+q1)+(q2+q3) tree in 128B LDS, ZERO L2 barriers!).
;   - ffn_res_gate (in-place x_hidden update).
;   - Optional next_inorm (ZC, exact (q0+q1)+(q2+q3) tree in 128B LDS, ZERO
;     L2 barriers!) -> RNE BF16 pack -> out_bf16 (skipped when
;     next_inorm_w == 0 for L61!).
;
; Target: gfx1250-strict, Wave32, block_x=256 (8 waves/WG), grid_x=M*256
;         LDS=288 B (0..127 post_ffn, 128..255 next_inorm, 256..287 wg abort), 96 VGPRs
;
; Kernarg (96B, 16B-aligned):
;   +0x00: u64 own_ag_inbox   (P2P 3-slot Lamport AG inbox[my_rank])
;   +0x08: u64 local_in       (local bf16[M, 2048] written by d3_post_push_n64)
;   +0x10: u64 x_hidden       (f32[M, 8192], updated in-place)
;   +0x18: u64 out_bf16       (bf16[M, 8192], skipped if next_inorm_w == 0)
;   +0x20: u64 post_ffn_w     (bf16[8192], ZC_INSCALED)
;   +0x28: u64 res_gate_w     (bf16[8192])
;   +0x30: u64 next_inorm_w   (bf16[8192], or 0 for L61 skip)
;   +0x38: u64 health_ptr     (P2P 64B health/abort buffer, SCOPE_SYS)
;   +0x40: u32 M              (1..64)
;   +0x44: f32 eps_post       (1e-8f)
;   +0x48: f32 eps_next       (1e-5f)
;   +0x4C: f32 inv_temp       (1.0 / 0.3 = 3.3333333f)
;   +0x50: u32 my_rank        (0..3)
;   +0x54: u32 ag_slot_off    (ag_slot << 26)
;   +0x58: u32 timeout_ticks  (<= 500000 = 5 ms @ 100 MHz; 0 -> 500000)
;   +0x5C: u32 max_polls      (finite poll cap; 0 -> 0x00100000)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD     0x003C0000
%define MAX_TIMEOUT_TICK 500000
%define DEF_MAX_POLLS    0x00100000
%define LDS_BYTES        288

; s_sendmsg_rtn_b64 s[sdst:sdst+1], sendmsg(MSG_RTN_GET_REALTIME)
%macro G1250_S_GET_REALTIME 1 ; even sdst
    dd (0xBE804D83 | (((%1) & 0x7E) << 16))
%endmacro

; s_sub_co_ci_u32 sdst, ssrc0, ssrc1
%macro G1250_S_SUB_CO_CI_U32 3
    dd (0x82800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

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

%macro G1250_GLOBAL_LOAD_B32_SYS 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_SYS 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64_SYS 4
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFE) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Pack 2 F32s -> 1 u32 BF16 (lo, hi) with RNE rounding (uses v11, v12; s30=0x7FFF, s31=0xFFFF0000)
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 11, R_IMM(16), (%2)
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  12, 30, (%2)
    R4_V_ADD_NC_U32_E32  12, R_VSRC(11), 12
    R4_V_LSHRREV_B32_E32 12, R_IMM(16), 12

    R4_V_LSHRREV_B32_E32 11, R_IMM(16), (%3)
    R4_V_AND_B32_E32     11, R_IMM(1), 11
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(11), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 12
%endmacro

; Exact 4-quarter wave32 reduction of v[5..8] (batched 4x ds_bpermute + 1x wait_dscnt)
%macro WAVE32_SUM_4Q 0
    R4_V_MOV_B32_E32     13, R_IMM(64)
    %assign _q 0
    %rep 4
        R4_V_ADD_F32_DPP (5 + _q), (5 + _q), (5 + _q), 0x00B1 ; xor 1
        R4_V_ADD_F32_DPP (5 + _q), (5 + _q), (5 + _q), 0x004E ; xor 2
        R4_V_ADD_F32_DPP (5 + _q), (5 + _q), (5 + _q), 0x0164 ; xor 4
        R4_V_ADD_F32_DPP (5 + _q), (5 + _q), (5 + _q), 0x0168 ; xor 8
        R4_DS_BPERMUTE_B32 (9 + _q), 13, (5 + _q)
        %assign _q _q + 1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign _q 0
    %rep 4
        R4_V_ADD_F32_E32 (5 + _q), R_VSRC(5 + _q), (9 + _q)
        %assign _q _q + 1
    %endrep
%endmacro

; Reduce 8 wave sums of one quarter from LDS[lds_base + 0..31] into vdst + sign-bit clear
%macro REDUCE_QUARTER_LDS 2 ; vdst, lds_base
    R4_DS_LOAD_B128      6,  0, (%2)
    R4_DS_LOAD_B128      10, 0, ((%2) + 16)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  8
    R4_V_ADD_F32_E32     10, R_VSRC(10), 12
    R4_V_ADD_F32_E32     (%1), R_VSRC(6), 10
    R4_V_AND_B32_E32     (%1), 36, (%1)
%endmacro

; Exact paired-quarter LDS reduction: v14 = (q0 + q1) + (q2 + q3)
%macro REDUCE_4Q_TOTAL 1 ; base_off (0 or 128)
    REDUCE_QUARTER_LDS   14, ((%1) + 0)             ; v14 = q0
    REDUCE_QUARTER_LDS   15, ((%1) + 32)            ; v15 = q1
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15         ; v14 = q0 + q1
    REDUCE_QUARTER_LDS   15, ((%1) + 64)            ; v15 = q2
    REDUCE_QUARTER_LDS   5,  ((%1) + 96)            ; v5  = q3
    R4_V_ADD_F32_E32     15, R_VSRC(15), 5          ; v15 = q2 + q3
    R4_V_ADD_F32_E32     14, R_VSRC(14), 15         ; v14 = (q0 + q1) + (q2 + q3)
%endmacro

; ZC_INSCALED unpack + scale + sum_sq for one quarter
%macro ZC_INSCALED_Q 4
    R4_V_MOV_B32_E32     (%4), R_IMM(0)
    %assign _d 0
    %rep 4
        R4_V_LSHLREV_B32_E32 ((%1) + _d*2 + 0), R_IMM(16), ((%2) + _d)
        R4_V_AND_B32_E32     ((%1) + _d*2 + 1), 31, ((%2) + _d)
        R4_V_LSHLREV_B32_E32 11, R_IMM(16), ((%3) + _d)
        R4_V_ADD_F32_E32     11, R_F1, 11
        R4_V_MUL_F32_E32     ((%1) + _d*2 + 0), R_VSRC((%1) + _d*2 + 0), 11
        R4_V_FMAC_F32_E32    (%4), R_VSRC((%1) + _d*2 + 0), ((%1) + _d*2 + 0)
        R4_V_AND_B32_E32     12, 31, ((%3) + _d)
        R4_V_ADD_F32_E32     12, R_F1, 12
        R4_V_MUL_F32_E32     ((%1) + _d*2 + 1), R_VSRC((%1) + _d*2 + 1), 12
        R4_V_FMAC_F32_E32    (%4), R_VSRC((%1) + _d*2 + 1), ((%1) + _d*2 + 1)
        %assign _d _d + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 96, LDS_BYTES, 96, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (token 0..M-1)
    R4_S_LOAD_B256       4,  0, 0x00                ; s[4:5]=own_ag, s[6:7]=local_in, s[8:9]=x_hidden, s[10:11]=out_bf16
    R4_S_LOAD_B256       12, 0, 0x20                ; s[12:13]=post_ffn_w, s[14:15]=res_gate_w, s[16:17]=next_inorm_w, s[18:19]=health_ptr
    R4_S_LOAD_B256       20, 0, 0x40                ; s20=M, s21=eps_post, s22=eps_next, s23=inv_temp, s24=my_rank, s25=ag_slot_off, s26=timeout_ticks, s27=max_polls
    G1250_S_GET_REALTIME 60                         ; s[60:61] = t_start (100 MHz realtime)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 20
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Enforce bounded realtime timeout (<= 5 ms = 500,000 ticks) and finite poll cap
    R4_S_MOV_B32_LIT     28, MAX_TIMEOUT_TICK
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .set_def_to
    R4_S_CMP_LT_U32      28, 26
    R4_S_CBRANCH_SCC0    .to_ok
.set_def_to:
    R4_S_MOV_B32         26, 28
.to_ok:
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mp_ok
    R4_S_MOV_B32_LIT     27, DEF_MAX_POLLS
.mp_ok:

    ; Thread coordinates (tid = v0 in 0..255)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2             ; v2 = wave_id * 4 (0..28)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (BF16 offset in quarter)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 0             ; v4 = tid * 32 (F32 offset in quarter)
    R4_V_MOV_B32_E32     0, R_IMM(0)                ; v0 = 0 (LDS & health base offset)

    ; Advance token pointers
    R4_S_LSHL_B32        28, 2, R_IMM(12)           ; s28 = m * 4096 (local 2048 BF16)
    R4_S_LSHL_B32        29, 2, R_IMM(15)           ; s29 = m * 32768 (8192 F32)
    R4_S_ADD_CO_U32      6,  6,  28                 ; local_in += m * 4096
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  29                 ; x_hidden += m * 32768
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_LSHL_B32        29, 2, R_IMM(14)           ; m * 16384 (8192 BF16)
    R4_S_ADD_CO_U32      10, 10, 29                 ; out_bf16 += m * 16384
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39000000             ; 1.0f / 8192.0f
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F             ; 0.001f
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     36, 0x7FFFFFFF
    R4_S_OR_B32          55, 16, 17                 ; s55 = has_next_inorm (0 on L61!)

    ; Precompute 4 peer AG inbox offsets in v[5..8]: ag_slot_off + (p << 24) + m*4096 + tid*16
    R4_S_ADD_CO_U32      58, 25, 28                 ; ag_slot_off + m * 4096
    %assign _p 0
    %rep 4
        R4_S_MOV_B32_LIT 59, (_p << 24)
        R4_S_ADD_CO_U32  59, 58, 59
        R4_V_ADD_NC_U32_E32 (5 + _p), 59, 3
        %assign _p _p + 1
    %endrep

    ; --- Phase 1: Load local rank ONCE + prefetch post_ffn_w & x_hidden behind first peer poll! ---
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32  24, R_IMM(_p)
        R4_S_CBRANCH_SCC0 .ld_loc_sk_%[_p]
        R4_GLOBAL_LOAD_B128 (16 + _p*4), 3, 6, 0
    .ld_loc_sk_%[_p]:
        %assign _p _p + 1
    %endrep

    %assign _q 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (32 + _q*4),     3, 12, (_q * 4096)
        R4_GLOBAL_LOAD_B128 (48 + _q*8 + 0), 4, 8,  (_q * 8192 + 0)
        R4_GLOBAL_LOAD_B128 (48 + _q*8 + 4), 4, 8,  (_q * 8192 + 16)
        %assign _q _q + 1
    %endrep

    ; --- Single-loop parallel 3-peer AG poll with timeout + cap + peer abort ---
    R4_S_MOV_B32         37, 27                     ; s37 = remaining poll count
.spin_all:
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32  24, R_IMM(_p)
        R4_S_CBRANCH_SCC1 .ld_rem_sk_%[_p]
        G1250_GLOBAL_LOAD_B128_SYS (16 + _p*4), (5 + _p), 4, 0
    .ld_rem_sk_%[_p]:
        %assign _p _p + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; Check all 12 received remote dwords (24 BF16s/lane) via signed i16 minimum (-32768 = 0x8000)
    R4_V_MOV_B32_E32     13, R_IMM(0)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32  24, R_IMM(_p)
        R4_S_CBRANCH_SCC1 .min_sk_%[_p]
        dd 0xcc084000 | (13), 0x1a020100 | (13) | ((16 + _p*4 + 0) << 9)
        dd 0xcc084000 | (14), 0x1a020100 | (14) | ((16 + _p*4 + 1) << 9)
        dd 0xcc084000 | (13), 0x1a020100 | (13) | ((16 + _p*4 + 2) << 9)
        dd 0xcc084000 | (14), 0x1a020100 | (14) | ((16 + _p*4 + 3) << 9)
    .min_sk_%[_p]:
        %assign _p _p + 1
    %endrep
    dd 0xcc084000 | (13), 0x1a020100 | (14) | ((13) << 9)

    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 13
    R4_V_AND_B32_E32     13, 31, 13
    R4_V_CMP_EQ_U32_E32  35, 14
    R4_S_MOV_B32         38, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  35, 13
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .clr_all

    ; Poll miss: decrement finite poll cap, check realtime + peer abort every 64 misses
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC1    .abort_cap

    R4_S_AND_B32         39, 37, R_IMM(63)
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC0    .poll_nop

    G1250_S_GET_REALTIME 62
    R4_S_WAIT_KMCNT      0
    R4_S_SUB_CO_U32      64, 62, 60
    G1250_S_SUB_CO_CI_U32 65, 63, 61
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC0    .abort_rt
    R4_S_CMP_GE_U32      64, 26
    R4_S_CBRANCH_SCC1    .abort_rt

    G1250_GLOBAL_LOAD_B32_SYS 15, 0, 18, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 39, 15
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC0    .abort_peer

.poll_nop:
    R4_S_NOP             15
    R4_S_BRANCH          .spin_all

    ; --- Bounded timeout / peer-abort path (uniform 8-wave exit around .bar_post!) ---
.abort_rt:
    R4_S_MOV_B32         66, R_IMM(1)
    R4_S_BRANCH          .abort_record
.abort_cap:
    R4_S_MOV_B32         66, R_IMM(2)
    G1250_S_GET_REALTIME 62
    R4_S_WAIT_KMCNT      0
    R4_S_SUB_CO_U32      64, 62, 60
    G1250_S_SUB_CO_CI_U32 65, 63, 61
    R4_S_BRANCH          .abort_record
.abort_peer:
    R4_S_MOV_B32         66, R_IMM(3)
.abort_record:
    R4_S_MOV_B32         38, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_S_CMP_EQ_U32      66, R_IMM(3)
    R4_S_CBRANCH_SCC1    .ab_skip_flag
    R4_V_MOV_B32_E32     13, R_IMM(1)
    G1250_GLOBAL_STORE_B32_SYS 0, 13, 18, 0
.ab_skip_flag:
    R4_S_LSHL_B32        39, 24, R_IMM(2)
    R4_V_MOV_B32_E32     13, 39
    R4_V_MOV_B32_E32     14, 66
    G1250_GLOBAL_STORE_B32_SYS 13, 14, 18, 16
    R4_S_LSHL_B32        39, 24, R_IMM(3)
    R4_V_MOV_B32_E32     13, 39
    R4_V_MOV_B32_E32     14, 64
    R4_V_MOV_B32_E32     15, 65
    G1250_GLOBAL_STORE_B64_SYS 13, 14, 18, 32
    R4_V_MOV_B32_E32     14, 66
    R4_DS_STORE_B32      2, 14, 256
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_S_BRANCH          .bar_post

    ; --- Immediate Same-Round Self-Clear of 3 remote peers (p != my_rank) -> 0x80008000 ---
.clr_all:
    R4_V_MOV_B32_LIT     12, 0x80008000
    R4_V_MOV_B32_LIT     13, 0x80008000
    R4_V_MOV_B32_LIT     14, 0x80008000
    R4_V_MOV_B32_LIT     15, 0x80008000
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32  24, R_IMM(_p)
        R4_S_CBRANCH_SCC1 .clr_sk_%[_p]
        G1250_GLOBAL_STORE_B128_SYS (5 + _p), 12, 4, 0
    .clr_sk_%[_p]:
        %assign _p _p + 1
    %endrep

    ; --- Phase 3: post_ffn_norm (ZC_INSCALED) -> z_q2=v[80:87], z_q3=v[88:95], z_q1=v[24:31], z_q0=v[36:43] ---
    ZC_INSCALED_Q        80, 24, 40, 7
    ZC_INSCALED_Q        88, 28, 44, 8
    ZC_INSCALED_Q        24, 20, 36, 6
    ZC_INSCALED_Q        36, 16, 32, 5

    ; Prefetch res_gate_w into free 4-aligned slots behind post_ffn_norm reduction!
    R4_GLOBAL_LOAD_B128  16, 3, 14, (0 * 4096)
    R4_GLOBAL_LOAD_B128  20, 3, 14, (1 * 4096)
    R4_GLOBAL_LOAD_B128  32, 3, 14, (2 * 4096)
    R4_GLOBAL_LOAD_B128  44, 3, 14, (3 * 4096)

    WAVE32_SUM_4Q

    ; Lane 0 stores 4 quarter sums to LDS[0..127] + ok(0) to LDS[256 + w*4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_post
    R4_DS_STORE_B32      2, 5, 0
    R4_DS_STORE_B32      2, 6, 32
    R4_DS_STORE_B32      2, 7, 64
    R4_DS_STORE_B32      2, 8, 96
    R4_DS_STORE_B32      2, 0, 256
    R4_S_WAIT_DSCNT      0
.sk_st_post:
    R4_S_MOV_B32         S_EXEC_LO, 38

.bar_post:
    R4_S_BARRIER

    ; Uniform 8-wave WG abort check
    R4_DS_LOAD_B128      6,  0, 256
    R4_DS_LOAD_B128      10, 0, 272
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      6,  R_VSRC(6),  7
    R4_V_OR_B32_E32      8,  R_VSRC(8),  9
    R4_V_OR_B32_E32      10, R_VSRC(10), 11
    R4_V_OR_B32_E32      12, R_VSRC(12), 13
    R4_V_OR_B32_E32      6,  R_VSRC(6),  8
    R4_V_OR_B32_E32      10, R_VSRC(10), 12
    R4_V_OR_B32_E32      6,  R_VSRC(6),  10
    R4_V_READFIRSTLANE_B32 39, 6
    R4_S_CMP_EQ_U32      39, R_IMM(0)
    R4_S_CBRANCH_SCC0    .abort_exit

    ; Exact (q0+q1)+(q2+q3) paired-quarter post_ffn_norm inv_rms -> v14
    REDUCE_4Q_TOTAL      0
    R4_V_MUL_F32_E32     14, 32, 14
    R4_V_ADD_F32_E32     14, 21, 14                 ; + eps_post
    R4_V_RSQ_F32_E32     14, R_VSRC(14)

    R4_S_WAIT_LOADCNT    0                          ; drain res_gate_w

    ; --- Phase 4: ffn_res_gate + in-place x_hidden store + per-quarter sum_sq_next ---
    %assign _q 0
    %rep 4
        %if _q == 0
            %assign _zbase 36
            %assign _wbase 16
        %elif _q == 1
            %assign _zbase 24
            %assign _wbase 20
        %elif _q == 2
            %assign _zbase 80
            %assign _wbase 32
        %else
            %assign _zbase 88
            %assign _wbase 44
        %endif
        R4_V_MOV_B32_E32 (5 + _q), R_IMM(0)
        %assign _j 0
        %rep 8
            %assign _vz (_zbase + _j)
            %assign _vx (48 + _q*8 + _j)
            %assign _vw (_wbase + (_j / 2))
            %if (_j & 1) == 0
                R4_V_LSHLREV_B32_E32 11, R_IMM(16), _vw
            %else
                R4_V_AND_B32_E32     11, 31, _vw
            %endif
            R4_V_MUL_F32_E32     11, 23, 11         ; * inv_temp
            R4_V_MUL_F32_E32     11, 33, 11         ; * -log2(e)
            R4_V_EXP_F32_E32     11, R_VSRC(11)
            R4_V_ADD_F32_E32     11, R_F1, 11
            R4_V_RCP_F32_E32     11, R_VSRC(11)
            R4_V_MUL_F32_E32     12, R_VSRC(11), 11
            R4_V_SUB_F32_E32     12, R_F1, 12
            R4_V_MAX_NUM_F32_E32 12, 34, 12
            R4_V_RSQ_F32_E32     13, R_VSRC(12)
            R4_V_MUL_F32_E32     12, R_VSRC(12), 13
            R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 14
            R4_V_MUL_F32_E32     _vx, R_VSRC(12), _vx
            R4_V_FMAC_F32_E32    _vx, R_VSRC(11), _vz
            R4_V_FMAC_F32_E32    (5 + _q), R_VSRC(_vx), _vx
            %assign _j _j + 1
        %endrep
        G1250_GLOBAL_STORE_B128 4, (48 + _q*8 + 0), 8, (_q * 8192 + 0)
        G1250_GLOBAL_STORE_B128 4, (48 + _q*8 + 4), 8, (_q * 8192 + 16)
        %assign _q _q + 1
    %endrep

    ; L61 skip: if next_inorm_w == NULL (uniform SGPR s55 == 0), exit cleanly!
    R4_S_CMP_EQ_U32      55, R_IMM(0)
    R4_S_CBRANCH_SCC1    .abort_exit

    ; --- Phase 5 (L0..L60): ZC next_inorm (exact 4-quarter LDS[128..255], ZERO L2 barriers!) ---
    %assign _q 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (16 + _q*4), 3, 16, (_q * 4096)
        %assign _q _q + 1
    %endrep

    WAVE32_SUM_4Q

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_next
    R4_DS_STORE_B32      2, 5, 128
    R4_DS_STORE_B32      2, 6, 160
    R4_DS_STORE_B32      2, 7, 192
    R4_DS_STORE_B32      2, 8, 224
    R4_S_WAIT_DSCNT      0
.sk_st_next:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_S_BARRIER

    REDUCE_4Q_TOTAL      128
    R4_V_MUL_F32_E32     14, 32, 14
    R4_V_ADD_F32_E32     14, 22, 14                 ; + eps_next
    R4_V_RSQ_F32_E32     14, R_VSRC(14)

    R4_S_WAIT_LOADCNT    0                          ; drain next_inorm_w

    %assign _q 0
    %rep 4
        %assign _j 0
        %rep 8
            %assign _vx (48 + _q*8 + _j)
            %assign _vw (16 + _q*4 + (_j / 2))
            %if (_j & 1) == 0
                R4_V_LSHLREV_B32_E32 11, R_IMM(16), _vw
            %else
                R4_V_AND_B32_E32     11, 31, _vw
            %endif
            R4_V_ADD_F32_E32     11, R_F1, 11       ; 1.0 + next_inorm_w
            R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 14
            R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 11
            %assign _j _j + 1
        %endrep

        PACK_2F32_BF16   (80 + _q*4 + 0), (48 + _q*8 + 0), (48 + _q*8 + 1)
        PACK_2F32_BF16   (80 + _q*4 + 1), (48 + _q*8 + 2), (48 + _q*8 + 3)
        PACK_2F32_BF16   (80 + _q*4 + 2), (48 + _q*8 + 4), (48 + _q*8 + 5)
        PACK_2F32_BF16   (80 + _q*4 + 3), (48 + _q*8 + 6), (48 + _q*8 + 7)
        G1250_GLOBAL_STORE_B128 3, (80 + _q*4), 10, (_q * 4096)
        %assign _q _q + 1
    %endrep

.abort_exit:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
