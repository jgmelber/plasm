; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ck78_4wg_sg.asm — Original 4-WG/Token (4*M WGs) Fused 1-Hop TP4 Attention Tail
;   with Static Precomputed FP32 Residual Gate Table (4 coalesced B128 loads
;   into v[64..79], removing 88 VALU/wave incl. 24 special functions!)
;   and Optional 5-op Integer RNE BF16 Pack (-DINT_PACK=1, removing 48 VALU/wave
;   across BOTH split_k reduction pack AND pre_ffn_norm output pack = -136 VALU/wave!)
;
; Identical to comb_v12_cand k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst_min.asm
; (0dd745048627) on ALL split_k==4 burst / generic / split_k==1 paths,
; 1-hop 3-peer push/poll/self-clear, deterministic rank 0..3 FP32 reduction,
; 4-WG L2 Lamport ssq_scratch exchange, and live x_hidden/out_bf16 math!
;
; Target: gfx1250-strict, Wave32, block_x=256 (8 waves/WG), lds=32 B, vgprs=80
; Grid:   (4 * M) * 256  (M <= 64, 100% co-resident on 256 CUs!)
;
; Kernarg (160B, 16B-aligned — 100% ABI-compatible with base_ck78; +0x40 = table):
; +0x00..+0x1F: u64 rs_inbox[0..3] (cb_lamp_rs[0..3])
; +0x20: u64 sk_partials    (f32[split_k, M, 8192], used when split_k > 1)
; +0x28: u64 local_in       (bf16[M, 8192], used when split_k == 1)
; +0x30: u64 x_hidden       (f32[M, 8192], updated in-place)
; +0x38: u64 out_bf16       (bf16[M, 8192], pre_ffn_norm output -> ws.x_bf16)
; +0x40: u64 res_gate_table (65,536 B coalesced 16-plane FP32 [g,t] table!)
; +0x48: u64 pre_ffn_w      (bf16[8192], zero-centered)
; +0x50: u64 ssq_scratch    (u32[3, 64, 8] in local VRAM, init to 0x80000000)
; +0x58: u32 M              (1..64)
; +0x5C: u32 split_k        (1..16)
; +0x60: f32 eps_post       (1e-8f)
; +0x64: f32 eps_pre        (1e-5f)
; +0x68: f32 inv_temp       (unused when static table precomputed; kept for ABI)
; +0x6C: u32 my_rank        (0..3)
; +0x70: u32 rs_slot_off    (rs_slot << 26)
; +0x74: u32 cur_ssq_off    (ssq_slot * 2048)
; +0x78: u32 clr_ssq_off    (((ssq_slot + 2) % 3) * 2048)
; +0x7C..+0x9F: u32 _pad
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef INT_PACK
%define INT_PACK 0
%endif

%define LAMP_MEM_MOD 0x003C0000
%define SSQ_DEV_MOD  0x00080000

; v_add3_u32 vdst, src0, src1, src2 (VOP3 op=0x255)
%macro G1250_V_ADD3_U32 4
    dd (0xD6550000 | ((%1) & 0xFF))
    dd ((((%4) & 0x1FF) << 18) | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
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

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_DEV 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%if INT_PACK
; 5-op Integer RNE BF16 pack (uses v56, v57; s30=0x7FFF, s33=0x07060302)
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_BFE_U32         56, R_VSRC(%2), R_IMM(16), R_IMM(1)
    R4_V_BFE_U32         57, R_VSRC(%3), R_IMM(16), R_IMM(1)
    G1250_V_ADD3_U32     56, 30, R_VSRC(%2), R_VSRC(56)
    G1250_V_ADD3_U32     57, 30, R_VSRC(%3), R_VSRC(57)
    R4_V_PERM_B32        (%1), R_VSRC(57), R_VSRC(56), 33
%endmacro
%else
; Original 11-op BF16 RNE pack (uses v56, v57; s30=0x7FFF, s31=0xFFFF0000)
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 56, R_IMM(16), (%2)
    R4_V_AND_B32_E32     56, R_IMM(1), 56
    R4_V_ADD_NC_U32_E32  57, 30, (%2)
    R4_V_ADD_NC_U32_E32  57, R_VSRC(56), 57
    R4_V_LSHRREV_B32_E32 57, R_IMM(16), 57

    R4_V_LSHRREV_B32_E32 56, R_IMM(16), (%3)
    R4_V_AND_B32_E32     56, R_IMM(1), 56
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(56), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 57
%endmacro
%endif

; Sanitize 4 dwords (8 BF16s) in v[vbase..vbase+3]: -0.0 (0x8000) -> +0.0 (0x0000)
; Uses v56, v57; s56=0x0000FFFF, s31=0xFFFF0000, s57=0x00008000, s35=0x80000000
%macro SANITIZE_B128_BF16 1
    %assign _sd 0
    %rep 4
    R4_V_AND_B32_E32     56, 56, ((%1) + _sd)
    R4_V_CMP_NE_U32_E32  57, 56
    R4_V_CNDMASK_B32_E32 56, R_IMM(0), 56
    R4_V_AND_B32_E32     57, 31, ((%1) + _sd)
    R4_V_CMP_NE_U32_E32  35, 57
    R4_V_CNDMASK_B32_E32 57, R_IMM(0), 57
    R4_V_OR_B32_E32      ((%1) + _sd), R_VSRC(56), 57
    %assign _sd _sd + 1
    %endrep
%endmacro

; 4-WG Lock-Free L2 Lamport sum_sq Exchange via ssq_scratch (ZERO atomics!)
%macro EXCHANGE_4WG_SSQ 2
    R4_WAVE32_SUM_F32    4, 48
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%sk_lds_st
    R4_DS_STORE_B32      2, 4, 0
    R4_S_WAIT_DSCNT      0
%%sk_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_S_BARRIER

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   %%sk_exch

    R4_DS_LOAD_B32       48, 3, 0
    R4_DS_LOAD_B32       49, 3, 4
    R4_DS_LOAD_B32       50, 3, 8
    R4_DS_LOAD_B32       51, 3, 12
    R4_DS_LOAD_B32       52, 3, 16
    R4_DS_LOAD_B32       53, 3, 20
    R4_DS_LOAD_B32       54, 3, 24
    R4_DS_LOAD_B32       55, 3, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     48, R_VSRC(48), 49
    R4_V_ADD_F32_E32     50, R_VSRC(50), 51
    R4_V_ADD_F32_E32     52, R_VSRC(52), 53
    R4_V_ADD_F32_E32     54, R_VSRC(54), 55
    R4_V_ADD_F32_E32     48, R_VSRC(48), 50
    R4_V_ADD_F32_E32     52, R_VSRC(52), 54
    R4_V_ADD_F32_E32     48, R_VSRC(48), 52         ; quarter sum_sq

    R4_V_AND_B32_E32     48, 36, 48                 ; clear sign bit (never 0x80000000!)
    G1250_GLOBAL_STORE_B32_DEV 6, 48, 18, (%1)

    R4_S_MOV_B32_LIT     37, 0x04000000
%%ssq_spin:
    G1250_GLOBAL_LOAD_B128_DEV 48, 8, 18, (%1)
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_EQ_U32_E32  35, 48
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  35, 49
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  35, 50
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_V_CMP_EQ_U32_E32  35, 51
    R4_S_CBRANCH_VCCNZ   %%ssq_delay
    R4_S_BRANCH          %%ssq_ok
%%ssq_delay:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%ssq_spin
%%ssq_ok:
    R4_V_ADD_F32_E32     48, R_VSRC(48), 49
    R4_V_ADD_F32_E32     50, R_VSRC(50), 51
    R4_V_ADD_F32_E32     48, R_VSRC(48), 50
    R4_DS_STORE_B32      3, 48, 0
    R4_S_WAIT_DSCNT      0
%%sk_exch:
    R4_S_MOV_B32         S_EXEC_LO, 38
    R4_S_BARRIER
    R4_DS_LOAD_B32       4, 3, 0
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER
%endmacro

; 80 VGPRs -> RSRC1 = 0xE00F0004 (gran=4) after PATCH_KDESC!
GFX1250_KERNEL_DESC 256, 160, 32, 80, 0, 0x80
times (256 - 64) db 0

    ; tgid = m * 4 + q
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LSHR_B32        40, 2, R_IMM(2)            ; s40 = m (0..M-1)
    R4_S_AND_B32         41, 2, R_IMM(3)            ; s41 = q (0..3)

    ; All SMEM tuple loads strictly aligned!
    R4_S_LOAD_B256       4,  0, 0x20                ; s[4:5]=sk_partials, s[6:7]=local_in, s[8:9]=x_hidden, s[10:11]=out_bf16
    R4_S_LOAD_B256       12, 0, 0x40                ; s[12:13]=res_gate_table, s[14:15]=pre_ffn_w, s[16:17]=ssq_scratch, s18=M, s19=split_k
    R4_S_LOAD_B256       20, 0, 0x60                ; s20=eps_post, s21=eps_pre, s22=inv_temp, s23=my_rank, s24=rs_slot_off, s25=cur_ssq_off, s26=clr_ssq_off, s27=_pad
    R4_S_LOAD_B256       44, 0, 0x00                ; s[44:45]=rs[0], s[46:47]=rs[1], s[48:49]=rs[2], s[50:51]=rs[3]
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         42, 18                     ; s42 = M
    R4_S_MOV_B32         43, 19                     ; s43 = split_k
    R4_S_MOV_B32         18, 16                     ; s[18:19] = ssq_scratch
    R4_S_MOV_B32         19, 17

    R4_S_CMP_LT_U32      40, 42
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Full-slot clear of idle clr_ssq_off (all 64 tokens x 32 B = 2048 B) by WG 0 (tid 0..127)
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .clr_ssq_done
    R4_V_LSHRREV_B32_E32 48, R_IMM(7), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 48               ; vcc = (tid < 128)
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .clr_ssq_exec
    R4_V_LSHLREV_B32_E32 48, R_IMM(4), 0            ; v48 = tid * 16 (0..2032)
    R4_V_ADD_NC_U32_E32  48, 26, 48                 ; v48 = clr_ssq_off + tid * 16
    R4_V_MOV_B32_LIT     52, 0x80000000
    R4_V_MOV_B32_LIT     53, 0x80000000
    R4_V_MOV_B32_LIT     54, 0x80000000
    R4_V_MOV_B32_LIT     55, 0x80000000
    G1250_GLOBAL_STORE_B128_DEV 48, 52, 18, 0
    R4_S_WAIT_STORECNT   0
.clr_ssq_exec:
    R4_S_MOV_B32         S_EXEC_LO, 38
.clr_ssq_done:

    ; Thread coordinates (tid = v0 in 0..255)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2             ; v2 = wave_id * 4 (LDS offset)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 0            ; v10 = tid * 16 (BF16 & plane offset within quarter, 0..4080)
    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 0            ; v11 = tid * 32 (F32 offset within quarter, 0..8160)

    ; Precompute ssq_scratch byte offsets
    R4_S_LSHL_B32        28, 40, R_IMM(5)           ; m * 32
    R4_S_ADD_CO_U32      29, 25, 28                 ; cur_ssq_off + m * 32
    R4_V_MOV_B32_E32     8, 29                      ; v8 = cur_ssq_base_off
    R4_S_LSHL_B32        39, 41, R_IMM(2)           ; q * 4
    R4_S_ADD_CO_U32      29, 29, 39
    R4_V_MOV_B32_E32     6, 29                      ; v6 = cur_ssq_my_off
    R4_S_ADD_CO_U32      29, 26, 28
    R4_S_ADD_CO_U32      29, 29, 39
    R4_V_MOV_B32_E32     7, 29                      ; v7 = clr_ssq_my_off
    R4_V_MOV_B32_LIT     9, 0x80000000              ; v9 = sentinel for ssq clear

    ; Constants
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39000000             ; 1.0f / 8192.0f
%if INT_PACK
    R4_S_MOV_B32_LIT     33, 0x07060302             ; v_perm_b32 selector for 5-op RNE BF16 pack
%endif
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     36, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     56, 0x0000FFFF
    R4_S_MOV_B32_LIT     57, 0x00008000

    ; Advance pointers for token m and quarter q:
    ; bf16_q_off = m * 16384 + q * 4096 -> s52
    ; f32_q_off  = m * 32768 + q * 8192 -> s53
    ; w_q_off    = q * 4096             -> s54
    ; tbl_q_off  = q * 16384            -> s55 (4 planes x 4096 B)
    R4_S_LSHL_B32        54, 41, R_IMM(12)          ; q * 4096
    R4_S_LSHL_B32        55, 41, R_IMM(14)          ; q * 16384
    R4_S_LSHL_B32        52, 40, R_IMM(14)          ; m * 16384
    R4_S_ADD_CO_U32      52, 52, 54                 ; bf16_q_off
    R4_S_LSHL_B32        53, 52, R_IMM(1)           ; f32_q_off = 2 * bf16_q_off

    R4_S_ADD_CO_U32      4,  4,  53                 ; sk_partials += f32_q_off
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  52                 ; local_in += bf16_q_off
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      8,  8,  53                 ; x_hidden += f32_q_off
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 52                 ; out_bf16 += bf16_q_off
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 55                 ; res_gate_table += q * 16384
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 54                 ; pre_ffn_w += q * 4096
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; --- Step 1: Obtain local quarter BF16 in v[16:19] (split_k > 1 reduce OR split_k == 1 load) ---
    R4_S_CMP_GE_U32      43, R_IMM(2)
    R4_S_CBRANCH_SCC1    .do_sk_reduce

    R4_GLOBAL_LOAD_B128  16, 10, 6, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .do_push

.do_sk_reduce:
    ; slice_stride = M * 8192 * 4 = M << 15 -> s55
    R4_S_LSHL_B32        55, 42, R_IMM(15)
    ; split_k=4 fast burst (exact ordered FP32 adds)
    R4_S_CMP_EQ_U32      43, R_IMM(4)
    R4_S_CBRANCH_SCC0    .sk_generic
    %assign _slice 0
    %rep 4
    %if _slice > 0
    R4_S_ADD_CO_U32      4,  4,  55
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    %endif
    R4_GLOBAL_LOAD_B128  (20 + 8*_slice), 11, 4, 0
    R4_GLOBAL_LOAD_B128  (24 + 8*_slice), 11, 4, 16
    %assign _slice _slice + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _slice 1
    %rep 3
    %assign _i 0
    %rep 8
    R4_V_ADD_F32_E32     (20 + _i), R_VSRC(20 + _i), (20 + 8*_slice + _i)
    %assign _i _i + 1
    %endrep
    %assign _slice _slice + 1
    %endrep
    R4_S_BRANCH          .sk_done
.sk_generic:
    R4_GLOBAL_LOAD_B128  20, 11, 4, 0
    R4_GLOBAL_LOAD_B128  24, 11, 4, 16
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         58, R_IMM(1)
.sk_lp:
    R4_S_CMP_LT_U32      58, 43
    R4_S_CBRANCH_SCC0    .sk_done
    R4_S_ADD_CO_U32      4,  4,  55
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B128  48, 11, 4, 0
    R4_GLOBAL_LOAD_B128  52, 11, 4, 16
    R4_S_WAIT_LOADCNT    0
    %assign _i 0
    %rep 8
    R4_V_ADD_F32_E32     (20 + _i), R_VSRC(20 + _i), (48 + _i)
    %assign _i _i + 1
    %endrep
    R4_S_ADD_CO_U32      58, 58, R_IMM(1)
    R4_S_BRANCH          .sk_lp
.sk_done:
    PACK_2F32_BF16       16, 20, 21
    PACK_2F32_BF16       17, 22, 23
    PACK_2F32_BF16       18, 24, 25
    PACK_2F32_BF16       19, 26, 27

.do_push:
    SANITIZE_B128_BF16   16

    ; Push v[16:19] to the 3 remote peers at dst_off = rs_slot_off + (my_rank << 24) + bf16_q_off + tid*16
    R4_S_LSHL_B32        58, 23, R_IMM(24)
    R4_S_ADD_CO_U32      58, 58, 24
    R4_S_ADD_CO_U32      58, 58, 52
    R4_V_ADD_NC_U32_E32  12, 58, 10                 ; v12 = peer_dst_off

    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      23, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .sk_push_%[_p]
    G1250_GLOBAL_STORE_B128_SYS 12, 16, (44 + _p * 2), 0
.sk_push_%[_p]:
    %assign _p _p + 1
    %endrep

    ; Select own_rs_inbox -> s[4:5] while P2P pushes are in flight!
    R4_S_MOV_B32         4, 44
    R4_S_MOV_B32         5, 45
    R4_S_CMP_EQ_U32      23, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_o2
    R4_S_MOV_B32         4, 46
    R4_S_MOV_B32         5, 47
.chk_o2:
    R4_S_CMP_EQ_U32      23, R_IMM(2)
    R4_S_CBRANCH_SCC0    .chk_o3
    R4_S_MOV_B32         4, 48
    R4_S_MOV_B32         5, 49
.chk_o3:
    R4_S_CMP_EQ_U32      23, R_IMM(3)
    R4_S_CBRANCH_SCC0    .own_ok
    R4_S_MOV_B32         4, 50
    R4_S_MOV_B32         5, 51
.own_ok:

    ; Hide XGMI RTT behind x_hidden + 4-plane coalesced static gate table prefetches!
    R4_GLOBAL_LOAD_B128  28, 11, 8,  0              ; x_hidden[0..3]
    R4_GLOBAL_LOAD_B128  32, 11, 8,  16             ; x_hidden[4..7]
    R4_GLOBAL_LOAD_B128  64, 10, 12, 0              ; gate_tbl plane 0: [g0,t0,g1,t1]
    R4_GLOBAL_LOAD_B128  68, 10, 12, 4096           ; gate_tbl plane 1: [g2,t2,g3,t3]
    R4_GLOBAL_LOAD_B128  72, 10, 12, 8192           ; gate_tbl plane 2: [g4,t4,g5,t5]
    R4_GLOBAL_LOAD_B128  76, 10, 12, 12288          ; gate_tbl plane 3: [g6,t6,g7,t7]

    ; Sentinel clear payload in v[60:63]
    R4_V_MOV_B32_LIT     60, 0x80008000
    R4_V_MOV_B32_LIT     61, 0x80008000
    R4_V_MOV_B32_LIT     62, 0x80008000
    R4_V_MOV_B32_LIT     63, 0x80008000

    ; --- Step 2: PARALLEL 3-Peer Poll (1x XGMI RTT!) + Self-Clear + Deterministic 0..3 Sum into v[20:27] ---
    R4_S_ADD_CO_U32      58, 24, 52                 ; rs_slot_off + bf16_q_off
    %assign _p 0
    %rep 4
    R4_S_MOV_B32_LIT     59, (_p << 24)
    R4_S_ADD_CO_U32      59, 58, 59
    R4_V_ADD_NC_U32_E32  (20 + _p), 59, 10          ; v[20..23] = poll_off[0..3]
    %assign _p _p + 1
    %endrep

    ; Place local rank's BF16 v[16..19] into v[40 + my_rank*4]
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      23, R_IMM(_p)
    R4_S_CBRANCH_SCC0    .cp_loc_%[_p]
    R4_V_MOV_B32_E32     (40 + _p * 4 + 0), R_VSRC(16)
    R4_V_MOV_B32_E32     (40 + _p * 4 + 1), R_VSRC(17)
    R4_V_MOV_B32_E32     (40 + _p * 4 + 2), R_VSRC(18)
    R4_V_MOV_B32_E32     (40 + _p * 4 + 3), R_VSRC(19)
.cp_loc_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_MOV_B32_LIT     37, 0x04000000
.spin_all:
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      23, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .ld_sk_%[_p]
    G1250_GLOBAL_LOAD_B128_SYS (40 + _p * 4), (20 + _p), 4, 0
.ld_sk_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; Reduce only the received BF16 words. Signed minimum -32768 is the sentinel.
    R4_V_MOV_B32_E32 56, R_IMM(0)
    R4_V_MOV_B32_E32 57, R_IMM(0)
    R4_S_CMP_EQ_U32 23, R_IMM(0)
    R4_S_CBRANCH_SCC1 .skip_min0_0
    dd 0xcc084000 | (56), 0x1a020100 | (56) | ((40) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (57) | ((41) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (56), 0x1a020100 | (56) | ((42) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (57) | ((43) << 9)  ; v_pk_min_i16
.skip_min0_0:
    R4_S_CMP_EQ_U32 23, R_IMM(1)
    R4_S_CBRANCH_SCC1 .skip_min0_1
    dd 0xcc084000 | (56), 0x1a020100 | (56) | ((44) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (57) | ((45) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (56), 0x1a020100 | (56) | ((46) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (57) | ((47) << 9)  ; v_pk_min_i16
.skip_min0_1:
    R4_S_CMP_EQ_U32 23, R_IMM(2)
    R4_S_CBRANCH_SCC1 .skip_min0_2
    dd 0xcc084000 | (56), 0x1a020100 | (56) | ((48) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (57) | ((49) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (56), 0x1a020100 | (56) | ((50) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (57) | ((51) << 9)  ; v_pk_min_i16
.skip_min0_2:
    R4_S_CMP_EQ_U32 23, R_IMM(3)
    R4_S_CBRANCH_SCC1 .skip_min0_3
    dd 0xcc084000 | (56), 0x1a020100 | (56) | ((52) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (57) | ((53) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (56), 0x1a020100 | (56) | ((54) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (57) | ((55) << 9)  ; v_pk_min_i16
.skip_min0_3:
    dd 0xcc084000 | (56), 0x1a020100 | (57) | ((56) << 9)  ; v_pk_min_i16
    R4_V_LSHLREV_B32_E32 57, R_IMM(16), 56
    R4_V_AND_B32_E32     56, 31, 56
    R4_V_CMP_EQ_U32_E32  35, 57
    R4_S_MOV_B32         38, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  35, 56
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .clr_all
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_all

.clr_all:
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      23, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .clr_sk_%[_p]
    G1250_GLOBAL_STORE_B128_SYS (20 + _p), 60, 4, 0
.clr_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    ; Deterministic 0..3 F32 reduction -> v[20..27]
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (20 + _j*2 + 0), R_IMM(16), (40 + _j)
    R4_V_AND_B32_E32     (20 + _j*2 + 1), 31, (40 + _j)
    %assign _j _j + 1
    %endrep
    %assign _p 1
    %rep 3
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 56, R_IMM(16), (40 + _p * 4 + _j)
    R4_V_AND_B32_E32     57, 31, (40 + _p * 4 + _j)
    R4_V_ADD_F32_E32     (20 + _j*2 + 0), R_VSRC(20 + _j*2 + 0), 56
    R4_V_ADD_F32_E32     (20 + _j*2 + 1), R_VSRC(20 + _j*2 + 1), 57
    %assign _j _j + 1
    %endrep
    %assign _p _p + 1
    %endrep

    ; Prefetch pre_ffn_w into v[40..43] now (hides behind post_attn_norm + res_gate_attn!)
    R4_GLOBAL_LOAD_B128  40, 10, 14, 0              ; pre_ffn_w[0..7]

    ; --- Step 3: Weightless post_attn_norm (4-WG L2 ssq exchange!) ---
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 20
    %rep 8
    R4_V_FMAC_F32_E32    4, R_VSRC(_i), _i
    %assign _i _i + 1
    %endrep
    EXCHANGE_4WG_SSQ     0, 1
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 20, 5                   ; + eps_post
    R4_V_RSQ_F32_E32     5, R_VSRC(5)               ; v5 = inv_rms_post

    ; Ensure prefetched x_hidden / static gate table / pre_ffn_w arrived
    R4_S_WAIT_LOADCNT    0

    ; --- Step 4: Static res_gate_attn (ZERO gate exp/rcp/rsq!) + store x_hidden + sum_sq_pre ---
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _j 0
    %rep 8
    %assign _vy (20 + _j)
    %assign _vx (28 + _j)
    %assign _vg (64 + _j * 2)
    %assign _vt (64 + _j * 2 + 1)
    R4_V_MUL_F32_E32     _vy, R_VSRC(_vy), 5        ; y = ar * inv_rms_post
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vt), _vx      ; t * x_hidden
    R4_V_FMAC_F32_E32    _vx, R_VSRC(_vg), _vy      ; x_new = t*x + g*y
    R4_V_FMAC_F32_E32    4, R_VSRC(_vx), _vx        ; sum_sq_pre += x_new^2
    %assign _j _j + 1
    %endrep

    G1250_GLOBAL_STORE_B128 11, 28, 8, 0
    G1250_GLOBAL_STORE_B128 11, 32, 8, 16

    ; --- Step 5: ZC pre_ffn_norm (4-WG L2 ssq exchange!) -> out_bf16 ---
    EXCHANGE_4WG_SSQ     16, 0
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 21, 5                   ; + eps_pre
    R4_V_RSQ_F32_E32     5, R_VSRC(5)               ; v5 = inv_rms_pre

    %assign _j 0
    %rep 8
    %assign _vx (28 + _j)
    %assign _vw (40 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 56, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     56, 31, _vw
    %endif
    R4_V_ADD_F32_E32     56, R_F1, 56               ; 1.0 + pre_ffn_w
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 56
    %assign _j _j + 1
    %endrep

    PACK_2F32_BF16       44, 28, 29
    PACK_2F32_BF16       45, 30, 31
    PACK_2F32_BF16       46, 32, 33
    PACK_2F32_BF16       47, 34, 35
    G1250_GLOBAL_STORE_B128 10, 44, 10, 0

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
