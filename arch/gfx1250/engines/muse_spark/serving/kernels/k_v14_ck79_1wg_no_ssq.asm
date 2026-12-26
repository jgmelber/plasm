; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ck79_1wg_no_ssq.asm — A2 Arm 1 Consumer: 1-WG/Token CK79 (ZERO L2 SSQ Barriers)
;
; Isolates pure SSQ removal vs comb_v12_cand base_ck79 with ZERO change to
; baseline k_cb_d3_post_kg8.bin:
;   - Phase 1 (all 256 threads in WG m): reads sk_partials[0..split_k-1, m, tid*8..+7]
;     (single 16x B128 burst for split_k==8; generic fallback for split_k!=8),
;     reduces in exact sequential FP32 order (((((((s0+s1)+s2)+s3)+s4)+s5)+s6)+s7),
;     RNE BF16 packs + sanitizes -0.0 (0x8000 -> 0x0000), pushes 3x B128_SYS to
;     remote peers' ag_inbox[p][slot][my_rank], and keeps local rank's 8 BF16s
;     in registers (0 self-inbox traffic!).
;   - Phase 2: Single-loop parallel 3-peer AG poll (3x B128_SYS for p != my_rank)
;     with MSG_RTN_GET_REALTIME timeout (<= 5 ms = 500,000 ticks @ 100 MHz) +
;     finite poll cap + peer-visible SCOPE_SYS sticky health/abort word +
;     same-round B128_SYS self-clear of active rows 0..M-1 (3 remote peers only).
;   - Phase 3: post_ffn_norm (ZC_INSCALED: z = ag * (1 + post_ffn_w), exact
;     paired-quarter (q0+q1)+(q2+q3) tree in 128B LDS, ZERO L2 barriers!).
;   - Phase 4: ffn_res_gate (in-place x_hidden update).
;   - Phase 5: Optional next_inorm (ZC, exact (q0+q1)+(q2+q3) tree in 128B LDS,
;     ZERO L2 barriers!) -> RNE BF16 pack -> out_bf16 (skipped when
;     next_inorm_w == 0 for L61!).
;
; Target: gfx1250-strict, Wave32, block_x=256 (8 waves/WG), grid_x=M*256
;         LDS=288 B (0..127 post_ffn, 128..255 next_inorm, 256..287 wg abort), 96 VGPRs
;
; Kernarg (144B, 16B-aligned):
;   +0x00..+0x1F: u64 ag_inbox[0..3] (P2P 3-slot Lamport AG inbox[0..3])
;   +0x20: u64 sk_partials           (f32[split_k, M, 2048])
;   +0x28: u64 x_hidden              (f32[M, 8192], updated in-place)
;   +0x30: u64 out_bf16              (bf16[M, 8192], skipped if next_inorm_w == 0)
;   +0x38: u64 post_ffn_w            (bf16[8192], ZC_INSCALED)
;   +0x40: u64 res_gate_w            (bf16[8192])
;   +0x48: u64 next_inorm_w          (bf16[8192], or 0 for L61 skip)
;   +0x50: u64 health_ptr            (P2P 64B health/abort buffer, SCOPE_SYS)
;   +0x58: u32 M                     (1..64)
;   +0x5C: u32 split_k               (8 fast burst; 2..16 generic)
;   +0x60: f32 eps_post              (1e-8f)
;   +0x64: f32 eps_next              (1e-5f)
;   +0x68: f32 inv_temp              (1.0 / 0.3 = 3.3333333f)
;   +0x6C: u32 my_rank               (0..3)
;   +0x70: u32 ag_slot_off           (ag_slot << 26)
;   +0x74: u32 timeout_ticks         (<= 500000 = 5 ms @ 100 MHz; 0 -> 500000)
;   +0x78: u32 max_polls             (finite poll cap; 0 -> 0x00100000)
;   +0x7C..+0x8F: u32 _pad[5]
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

; Sanitize 4 dwords (8 BF16s) in v[vbase..vbase+3]: -0.0 (0x8000) -> +0.0 (0x0000)
; Uses v11, v12; s56=0x0000FFFF, s31=0xFFFF0000, s57=0x00008000, s35=0x80000000
%macro SANITIZE_B128_BF16 1
    %assign _sd 0
    %rep 4
    R4_V_AND_B32_E32     11, 56, ((%1) + _sd)
    R4_V_CMP_NE_U32_E32  57, 11
    R4_V_CNDMASK_B32_E32 11, R_IMM(0), 11
    R4_V_AND_B32_E32     12, 31, ((%1) + _sd)
    R4_V_CMP_NE_U32_E32  35, 12
    R4_V_CNDMASK_B32_E32 12, R_IMM(0), 12
    R4_V_OR_B32_E32      ((%1) + _sd), R_VSRC(11), 12
    %assign _sd _sd + 1
    %endrep
%endmacro

; Exact 4-quarter wave32 reduction of v[5..8] (batched 4x ds_bpermute + 1x wait_dscnt)
%macro WAVE32_SUM_4Q 0
    R4_V_MOV_B32_E32     13, R_IMM(64)              ; lane 16 * 4 = 64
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
; %1=z_dst (8 VGPRs), %2=ag_src (4 VGPRs BF16), %3=post_w_src (4 VGPRs BF16), %4=sum_sq_vreg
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

GFX1250_KERNEL_DESC 256, 144, LDS_BYTES, 96, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (token 0..M-1)
    R4_S_LOAD_B256       44, 0, 0x00                ; s[44:51] = ag_inbox[0..3]
    R4_S_LOAD_B256       4,  0, 0x20                ; s[4:5]=sk_partials, s[6:7]=x_hidden, s[8:9]=out_bf16, s[10:11]=post_ffn_w
    R4_S_LOAD_B256       12, 0, 0x40                ; s[12:13]=res_gate_w, s[14:15]=next_inorm_w, s[16:17]=health_ptr, s18=M, s19=split_k
    R4_S_LOAD_B256       20, 0, 0x60                ; s20=eps_post, s21=eps_next, s22=inv_temp, s23=my_rank, s24=ag_slot_off, s25=timeout_ticks, s26=max_polls
    G1250_S_GET_REALTIME 60                         ; s[60:61] = t_start (100 MHz realtime)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 18
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Enforce bounded realtime timeout (<= 5 ms = 500,000 ticks) and finite poll cap
    R4_S_MOV_B32_LIT     28, MAX_TIMEOUT_TICK
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC1    .set_def_to
    R4_S_CMP_LT_U32      28, 25
    R4_S_CBRANCH_SCC0    .to_ok
.set_def_to:
    R4_S_MOV_B32         25, 28
.to_ok:
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mp_ok
    R4_S_MOV_B32_LIT     26, DEF_MAX_POLLS
.mp_ok:

    ; Thread coordinates (tid = v0 in 0..255)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2             ; v2 = wave_id * 4 (0..28)
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tid * 16 (BF16 offset in quarter)
    R4_V_LSHLREV_B32_E32 4, R_IMM(5), 0             ; v4 = tid * 32 (F32 offset in quarter)
    R4_V_MOV_B32_E32     0, R_IMM(0)                ; v0 = 0 (LDS & health base offset)

    ; Shared constants
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39000000             ; 1.0f / 8192.0f
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F             ; 0.001f
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     36, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     56, 0x0000FFFF
    R4_S_MOV_B32_LIT     57, 0x00008000
    R4_S_OR_B32          55, 14, 15                 ; s55 = has_next_inorm (0 on L61!)

    ; --- Phase 1: Reduce local 2048 cols of sk_partials[split_k, M, 2048] + 3-peer AG push ---
    R4_S_LSHL_B32        54, 18, R_IMM(13)          ; slice stride = M * 2048 * 4
    R4_S_LSHL_B32        52, 2,  R_IMM(13)          ; m * 8192 (F32 row offset in sk_partials)
    R4_S_ADD_CO_U32      4,  4,  52
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_CMP_EQ_U32      19, R_IMM(8)
    R4_S_CBRANCH_SCC0    .p1_sk_gen

    ; Fast burst path (split_k == 8): 16x B128 loads -> v[16:79], 1x s_wait_loadcnt 0
    %assign _s 0
    %rep 8
        %if _s > 0
            R4_S_ADD_CO_U32    4, 4, 54
            R4_S_ADD_CO_CI_U32 5, 5, R_IMM(0)
        %endif
        R4_GLOBAL_LOAD_B128 (16 + _s * 8 + 0), 4, 4, 0
        R4_GLOBAL_LOAD_B128 (16 + _s * 8 + 4), 4, 4, 16
        %assign _s _s + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; Exact sequential FP32 accumulation: (((((((s0+s1)+s2)+s3)+s4)+s5)+s6)+s7)
    %assign _s 1
    %rep 7
        %assign _i 0
        %rep 8
            R4_V_ADD_F32_E32 (16 + _i), R_VSRC(16 + _i), (16 + _s * 8 + _i)
            %assign _i _i + 1
        %endrep
        %assign _s _s + 1
    %endrep
    R4_S_BRANCH          .p1_pack

.p1_sk_gen:
    ; Generic bit-exact fallback for split_k in {1..7, 9..16}
    R4_GLOBAL_LOAD_B128  16, 4, 4, 0
    R4_GLOBAL_LOAD_B128  20, 4, 4, 16
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         58, R_IMM(1)
.p1_gen_lp:
    R4_S_CMP_LT_U32      58, 19
    R4_S_CBRANCH_SCC0    .p1_pack
    R4_S_ADD_CO_U32      4,  4,  54
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B128  24, 4,  4, 0
    R4_GLOBAL_LOAD_B128  28, 4,  4, 16
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 8
        R4_V_ADD_F32_E32 (16 + _i), R_VSRC(16 + _i), (24 + _i)
        %assign _i _i + 1
    %endrep
    R4_S_ADD_CO_U32      58, 58, R_IMM(1)
    R4_S_BRANCH          .p1_gen_lp

.p1_pack:
    PACK_2F32_BF16       80, 16, 17
    PACK_2F32_BF16       81, 18, 19
    PACK_2F32_BF16       82, 20, 21
    PACK_2F32_BF16       83, 22, 23
    SANITIZE_B128_BF16   80

    ; Precompute 4 peer AG offsets in v[5..8]: ag_slot_off + (p << 24) + m*4096 + tid*16
    R4_S_LSHL_B32        28, 2,  R_IMM(12)          ; s28 = m * 4096
    R4_S_ADD_CO_U32      58, 24, 28                 ; ag_slot_off + m * 4096
    %assign _p 0
    %rep 4
        R4_S_MOV_B32_LIT 59, (_p << 24)
        R4_S_ADD_CO_U32  59, 58, 59
        R4_V_ADD_NC_U32_E32 (5 + _p), 59, 3
        %assign _p _p + 1
    %endrep

    ; Select my_rank's peer offset into v12 for push, and copy local BF16 v[80:83] -> v[16 + my_rank*4]
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32  23, R_IMM(_p)
        R4_S_CBRANCH_SCC0 .loc_sel_sk_%[_p]
        R4_V_MOV_B32_E32 12, R_VSRC(5 + _p)
        R4_V_MOV_B32_E32 (16 + _p*4 + 0), R_VSRC(80)
        R4_V_MOV_B32_E32 (16 + _p*4 + 1), R_VSRC(81)
        R4_V_MOV_B32_E32 (16 + _p*4 + 2), R_VSRC(82)
        R4_V_MOV_B32_E32 (16 + _p*4 + 3), R_VSRC(83)
        R4_S_MOV_B32     4, (44 + _p * 2)           ; own_ag_inbox_lo -> s4
        R4_S_MOV_B32     5, (45 + _p * 2)           ; own_ag_inbox_hi -> s5
    .loc_sel_sk_%[_p]:
        %assign _p _p + 1
    %endrep

    ; Fire 3 parallel B128_SYS pushes to remote peers (p != my_rank) ONLY
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32  23, R_IMM(_p)
        R4_S_CBRANCH_SCC1 .push_sk_%[_p]
        G1250_GLOBAL_STORE_B128_SYS 12, 80, (44 + _p * 2), 0
    .push_sk_%[_p]:
        %assign _p _p + 1
    %endrep

    ; Advance token pointers for x_hidden and out_bf16
    R4_S_LSHL_B32        29, 2, R_IMM(15)           ; m * 32768 (F32 row)
    R4_S_LSHL_B32        28, 2, R_IMM(14)           ; m * 16384 (BF16 row)
    R4_S_ADD_CO_U32      6,  6, 29                  ; x_hidden += m * 32768
    R4_S_ADD_CO_CI_U32   7,  7, R_IMM(0)
    R4_S_ADD_CO_U32      8,  8, 28                  ; out_bf16 += m * 16384
    R4_S_ADD_CO_CI_U32   9,  9, R_IMM(0)

    ; Prefetch post_ffn_w (v[32..47]) + x_hidden (v[48..79]) while XGMI push is in flight!
    %assign _q 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (32 + _q*4),     3, 10, (_q * 4096)
        R4_GLOBAL_LOAD_B128 (48 + _q*8 + 0), 4, 6,  (_q * 8192 + 0)
        R4_GLOBAL_LOAD_B128 (48 + _q*8 + 4), 4, 6,  (_q * 8192 + 16)
        %assign _q _q + 1
    %endrep

    ; --- Phase 2: Single-loop parallel 3-peer AG poll with timeout + cap + peer abort ---
    R4_S_MOV_B32         37, 26                     ; s37 = remaining poll count
.spin_all:
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32  23, R_IMM(_p)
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
        R4_S_CMP_EQ_U32  23, R_IMM(_p)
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
    R4_S_CMP_GE_U32      64, 25
    R4_S_CBRANCH_SCC1    .abort_rt

    G1250_GLOBAL_LOAD_B32_SYS 15, 0, 16, 0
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
    G1250_GLOBAL_STORE_B32_SYS 0, 13, 16, 0
.ab_skip_flag:
    R4_S_LSHL_B32        39, 23, R_IMM(2)
    R4_V_MOV_B32_E32     13, 39
    R4_V_MOV_B32_E32     14, 66
    G1250_GLOBAL_STORE_B32_SYS 13, 14, 16, 16
    R4_S_LSHL_B32        39, 23, R_IMM(3)
    R4_V_MOV_B32_E32     13, 39
    R4_V_MOV_B32_E32     14, 64
    R4_V_MOV_B32_E32     15, 65
    G1250_GLOBAL_STORE_B64_SYS 13, 14, 16, 32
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
        R4_S_CMP_EQ_U32  23, R_IMM(_p)
        R4_S_CBRANCH_SCC1 .clr_sk_%[_p]
        G1250_GLOBAL_STORE_B128_SYS (5 + _p), 12, 4, 0
    .clr_sk_%[_p]:
        %assign _p _p + 1
    %endrep

    ; --- Phase 3: post_ffn_norm (ZC_INSCALED) -> z_q2=v[80:87], z_q3=v[88:95], z_q1=v[24:31], z_q0=v[36:43] ---
    ZC_INSCALED_Q        80, 24, 40, 7              ; q=2 -> z=v[80:87], sum_sq[2]=v7
    ZC_INSCALED_Q        88, 28, 44, 8              ; q=3 -> z=v[88:95], sum_sq[3]=v8
    ZC_INSCALED_Q        24, 20, 36, 6              ; q=1 -> z=v[24:31], sum_sq[1]=v6
    ZC_INSCALED_Q        36, 16, 32, 5              ; q=0 -> z=v[36:43], sum_sq[0]=v5

    ; Prefetch res_gate_w into free 4-aligned slots behind post_ffn_norm reduction!
    R4_GLOBAL_LOAD_B128  16, 3, 12, (0 * 4096)      ; q=0 -> v[16:19]
    R4_GLOBAL_LOAD_B128  20, 3, 12, (1 * 4096)      ; q=1 -> v[20:23]
    R4_GLOBAL_LOAD_B128  32, 3, 12, (2 * 4096)      ; q=2 -> v[32:35]
    R4_GLOBAL_LOAD_B128  44, 3, 12, (3 * 4096)      ; q=3 -> v[44:47]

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
    R4_V_ADD_F32_E32     14, 20, 14                 ; + eps_post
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
            R4_V_MUL_F32_E32     11, 22, 11         ; * inv_temp
            R4_V_MUL_F32_E32     11, 33, 11         ; * -log2(e)
            R4_V_EXP_F32_E32     11, R_VSRC(11)
            R4_V_ADD_F32_E32     11, R_F1, 11
            R4_V_RCP_F32_E32     11, R_VSRC(11)     ; g = sigmoid(w * inv_temp)
            R4_V_MUL_F32_E32     12, R_VSRC(11), 11 ; g^2
            R4_V_SUB_F32_E32     12, R_F1, 12       ; 1 - g^2
            R4_V_MAX_NUM_F32_E32 12, 34, 12         ; max(0.001, 1 - g^2)
            R4_V_RSQ_F32_E32     13, R_VSRC(12)
            R4_V_MUL_F32_E32     12, R_VSRC(12), 13 ; sqrt(...)
            R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 14 ; y = z * inv_rms_post
            R4_V_MUL_F32_E32     _vx, R_VSRC(12), _vx ; sqrt * x_hidden
            R4_V_FMAC_F32_E32    _vx, R_VSRC(11), _vz ; x_new = sqrt*x + g*y
            R4_V_FMAC_F32_E32    (5 + _q), R_VSRC(_vx), _vx
            %assign _j _j + 1
        %endrep
        G1250_GLOBAL_STORE_B128 4, (48 + _q*8 + 0), 6, (_q * 8192 + 0)
        G1250_GLOBAL_STORE_B128 4, (48 + _q*8 + 4), 6, (_q * 8192 + 16)
        %assign _q _q + 1
    %endrep

    ; L61 skip: if next_inorm_w == NULL (uniform SGPR s55 == 0), exit cleanly!
    R4_S_CMP_EQ_U32      55, R_IMM(0)
    R4_S_CBRANCH_SCC1    .abort_exit

    ; --- Phase 5 (L0..L60): ZC next_inorm (exact 4-quarter LDS[128..255], ZERO L2 barriers!) ---
    %assign _q 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (16 + _q*4), 3, 14, (_q * 4096)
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
    R4_V_ADD_F32_E32     14, 21, 14                 ; + eps_next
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
        G1250_GLOBAL_STORE_B128 3, (80 + _q*4), 8, (_q * 4096)
        %assign _q _q + 1
    %endrep

.abort_exit:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
