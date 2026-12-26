; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_ag_postffn_tail_4wg_tp4.asm
; 4-WG/Token (4*M WGs) Fused 1-Hop 4-GPU TP4 Post-FFN Tail:
;   Fused Deterministic Split-K Reduction of local 2048-col slice (sk >= 1)
;     - Optimized split_k == 8 burst: all 8 partials issued in ONE burst
;       (16 x B128 loads, 1 x s_wait_loadcnt) with separate partial VGPRs
;       and EXACT sequential s=0..7 FP32 accumulation order!
;     - Bit-exact generic fallback preserved for split_k == 1 and sk != 8.
;   + 1-Hop Direct 4-Rank (3 Peers + Self) Lamport B128_SYS Push (4x XGMI BW!)
;   + 1-Hop Single-Rank Poll + Self-Clear (with next_inorm_w prefetch overlapped)
;   + post_ffn_norm (ZC_INSCALED, 32B LDS + 4-WG L2 Lamport sum_sq exchange)
;   + ffn_res_gate (in-place x_hidden update)
;   + Optional next-layer input_layernorm (ZC, 4-WG L2 sum_sq) -> out_bf16
;     (skipped on final layer when next_inorm_w == 0)
;
; Target: gfx1250, Wave32, block_x=256 (8 waves/WG), lds=32 B, vgprs=80
; Grid:   (4 * M) * 256  (M <= 64, 100% co-resident on 256 CUs!)
;         tgid = m * 4 + q  (m = token 0..M-1, q = quarter/rank 0..3)
;         Phase 1 (tid < 64): reduces local cols [q*512 .. q*512+511] (8 elems/thread)
;                             and pushes B128_SYS to ag_inbox[0..3][slot][my_rank][m*4096 + q*1024 + tid*16]
;         Phase 2 (all 256):  polls rank q's 2048 cols from ag_inbox[my_rank][slot][q][m*4096 + tid*16]
;                             and runs post_ffn_norm + ffn_res_gate + opt next_inorm!
;
; Kernarg (176B, 16B-aligned):
; +0x00..+0x1F: u64 ag_inbox[0..3] (cb_lamp_ag[0..3])
; +0x20: u64 sk_partials   (f32[split_k, M, 2048], used when split_k > 1)
; +0x28: u64 local_in      (bf16[M, 2048], used when split_k == 1)
; +0x30: u64 x_hidden      (f32[M, 8192], updated in-place)
; +0x38: u64 out_bf16      (bf16[M, 8192], next layer ws.x_bf16)
; +0x40: u64 post_ffn_w    (bf16[8192], ZC_INSCALED)
; +0x48: u64 res_gate_w    (bf16[8192])
; +0x50: u64 next_inorm_w  (bf16[8192], or 0 to skip next input_layernorm)
; +0x58: u64 ssq_scratch   (u32[3, 64, 8] in local VRAM, init to 0x80000000)
; +0x60: u32 M             (1..64)
; +0x64: u32 split_k       (1..16)
; +0x68: f32 eps_post      (1e-8f)
; +0x6C: f32 eps_next      (1e-5f)
; +0x70: f32 inv_temp      (1.0 / 0.3 = 3.3333333f)
; +0x74: u32 my_rank       (0..3)
; +0x78: u32 ag_slot_off   (ag_slot << 26)
; +0x7C: u32 cur_ssq_off   (ssq_slot * 2048)
; +0x80: u32 clr_ssq_off   (((ssq_slot + 2) % 3) * 2048)
; +0x84..+0xAF: u32 _pad
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000
%define SSQ_DEV_MOD  0x00080000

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

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi (uses v56, v57; s30=0x7FFF, s31=0xFFFF0000)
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

; 4-WG Lock-Free L2 Lamport sum_sq Exchange via ssq_scratch (s[18:19])
; %1 = ssq offset (0 or 16), %2 = emit tail barrier (1 if LDS reused later, 0 if final)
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
    R4_V_ADD_F32_E32     48, R_VSRC(48), 52

    R4_V_AND_B32_E32     48, 36, 48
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
%if (%2) != 0
    R4_S_BARRIER
%endif
%endmacro

GFX1250_KERNEL_DESC 256, 176, 32, 80, 0, 0x80
times (256 - 64) db 0

    ; tgid = m * 4 + q
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LSHR_B32        40, 2, R_IMM(2)            ; s40 = m (0..M-1)
    R4_S_AND_B32         41, 2, R_IMM(3)            ; s41 = q (0..3)

    ; Strictly aligned SMEM loads
    R4_S_LOAD_B256       4,  0, 0x20                ; s[4:5]=sk_partials, s[6:7]=local_in, s[8:9]=x_hidden, s[10:11]=out_bf16
    R4_S_LOAD_B256       12, 0, 0x40                ; s[12:13]=post_ffn_w, s[14:15]=res_gate_w, s[16:17]=next_inorm_w, s[18:19]=ssq_scratch
    R4_S_LOAD_B256       20, 0, 0x60                ; s20=M, s21=split_k, s22=eps_post, s23=eps_next, s24=inv_temp, s25=my_rank, s26=ag_slot_off, s27=cur_ssq_off
    R4_S_LOAD_B32        28, 0, 0x80                ; s28=clr_ssq_off
    R4_S_LOAD_B256       44, 0, 0x00                ; s[44:45]=ag[0], s[46:47]=ag[1], s[48:49]=ag[2], s[50:51]=ag[3]
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      40, 20
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Minimal thread coordinates before Phase 1 so sender waves issue loads immediately
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id (0..7)
    R4_V_READFIRSTLANE_B32 42, 2                    ; s42 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 0            ; v10 = tid * 16 (BF16 byte offset)
    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 0            ; v11 = tid * 32 (F32 byte offset)

    ; --- Step 1 (Waves 0..1 ONLY: tid < 64): Reduce & Push quarter q of local 2048 cols to ALL 4 ranks! ---
    ; Local slice: m * 2048 + q * 512 (BF16: m*4096 + q*1024; F32: m*8192 + q*2048)
    R4_S_CMP_LT_U32      42, R_IMM(2)
    R4_S_CBRANCH_SCC0    .p1_done

    R4_S_LSHL_B32        52, 40, R_IMM(12)          ; m * 4096
    R4_S_LSHL_B32        53, 41, R_IMM(10)          ; q * 1024
    R4_S_ADD_CO_U32      52, 52, 53                 ; bf16_sub_off
    R4_S_LSHL_B32        53, 52, R_IMM(1)           ; f32_sub_off

    R4_S_CMP_EQ_U32      21, R_IMM(8)
    R4_S_CBRANCH_SCC1    .p1_sk8
    R4_S_CMP_GE_U32      21, R_IMM(2)
    R4_S_CBRANCH_SCC1    .p1_sk_red

    ; split_k == 1: load local_in BF16 directly
    R4_S_ADD_CO_U32      6,  6,  52
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_GLOBAL_LOAD_B128  16, 10, 6, 0
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     56, 0x0000FFFF
    R4_S_MOV_B32_LIT     57, 0x00008000
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .p1_push

.p1_sk8:
    ; Fast path: split_k == 8 -> single 8-partial burst (16 x B128 loads, 1 x s_wait_loadcnt)!
    ; Separate VGPR blocks per split (all 4-VGPR aligned, max_v = v75 <= 80):
    ;   s0: v[20:27]  s1: v[12:19]  s2: v[28:35]  s3: v[36:43]
    ;   s4: v[44:51]  s5: v[52:59]  s6: v[60:67]  s7: v[68:75]
    R4_S_LSHL_B32        54, 20, R_IMM(13)          ; slice stride = M * 2048 * 4
    R4_S_ADD_CO_U32      4,  4,  53
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; Split 0 -> v[20:27]
    R4_GLOBAL_LOAD_B128  20, 11, 4, 0
    R4_GLOBAL_LOAD_B128  24, 11, 4, 16
    ; Split 1 -> v[12:19]
    R4_S_ADD_CO_U32      4,  4,  54
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B128  12, 11, 4, 0
    R4_GLOBAL_LOAD_B128  16, 11, 4, 16
    ; Splits 2..7 -> v[28:75]
    %assign _s 2
    %rep 6
    %assign _base (28 + (_s - 2) * 8)
    R4_S_ADD_CO_U32      4,  4,  54
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B128  _base,       11, 4, 0
    R4_GLOBAL_LOAD_B128  (_base + 4), 11, 4, 16
    %assign _s _s + 1
    %endrep

    ; Overlap constant setup with the 8-partial memory burst
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     56, 0x0000FFFF
    R4_S_MOV_B32_LIT     57, 0x00008000
    R4_S_WAIT_LOADCNT    0

    ; Exact sequential FP32 accumulation order: ((((((s0+s1)+s2)+s3)+s4)+s5)+s6)+s7
    %assign _i 0
    %rep 8
    R4_V_ADD_F32_E32     (20 + _i), R_VSRC(20 + _i), (12 + _i)
    %assign _i _i + 1
    %endrep
    %assign _s 2
    %rep 6
    %assign _base (28 + (_s - 2) * 8)
    %assign _i 0
    %rep 8
    R4_V_ADD_F32_E32     (20 + _i), R_VSRC(20 + _i), (_base + _i)
    %assign _i _i + 1
    %endrep
    %assign _s _s + 1
    %endrep
    R4_S_BRANCH          .p1_sk_done

.p1_sk_red:
    ; Generic bit-exact fallback for split_k in {2..7, 9..16}
    ; sk_partials slice stride = M * 2048 * 4 = M << 13 -> s54
    R4_S_LSHL_B32        54, 20, R_IMM(13)
    R4_S_ADD_CO_U32      4,  4,  53
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_GLOBAL_LOAD_B128  20, 11, 4, 0
    R4_GLOBAL_LOAD_B128  24, 11, 4, 16
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     56, 0x0000FFFF
    R4_S_MOV_B32_LIT     57, 0x00008000
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         58, R_IMM(1)
.p1_sk_lp:
    R4_S_CMP_LT_U32      58, 21
    R4_S_CBRANCH_SCC0    .p1_sk_done
    R4_S_ADD_CO_U32      4,  4,  54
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
    R4_S_BRANCH          .p1_sk_lp
.p1_sk_done:
    PACK_2F32_BF16       16, 20, 21
    PACK_2F32_BF16       17, 22, 23
    PACK_2F32_BF16       18, 24, 25
    PACK_2F32_BF16       19, 26, 27

.p1_push:
    SANITIZE_B128_BF16   16
    ; dst_off = ag_slot_off + (my_rank << 24) + m*4096 + q*1024 + tid*16
    R4_S_LSHL_B32        58, 25, R_IMM(24)
    R4_S_ADD_CO_U32      58, 58, 26
    R4_S_ADD_CO_U32      58, 58, 52
    R4_V_ADD_NC_U32_E32  12, 58, 10
    ; Push to ALL 4 ranks (3 peers + self) so Phase 2 polls uniformly!
    G1250_GLOBAL_STORE_B128_SYS 12, 16, 44, 0
    G1250_GLOBAL_STORE_B128_SYS 12, 16, 46, 0
    G1250_GLOBAL_STORE_B128_SYS 12, 16, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 12, 16, 50, 0

.p1_done:
    ; Setup Phase 2 thread coordinates, ssq offsets, and constants (all 8 waves)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2             ; v2 = wave_id * 4 (LDS offset)
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0

    R4_S_LSHL_B32        29, 40, R_IMM(5)           ; m * 32
    R4_S_ADD_CO_U32      39, 27, 29                 ; cur_ssq_off + m * 32
    R4_V_MOV_B32_E32     8, 39                      ; v8 = cur_ssq_base_off
    R4_S_LSHL_B32        43, 41, R_IMM(2)           ; q * 4
    R4_S_ADD_CO_U32      39, 39, 43
    R4_V_MOV_B32_E32     6, 39                      ; v6 = cur_ssq_my_off

    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39000000             ; 1.0f / 8192.0f
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F             ; 0.001f
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     36, 0x7FFFFFFF
    R4_S_OR_B32          55, 16, 17                 ; s55 = has_next_inorm (before ptr advance!)

    ; Full-slot clear of idle clr_ssq_off (all 64 tokens x 32 B = 2048 B) by WG 0 (tid 0..127)
    ; Issued after Phase 1 push so WG 0 never delays XGMI injection; drained by final s_wait_storecnt 0!
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .clr_ssq_done
    R4_V_LSHRREV_B32_E32 48, R_IMM(7), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 48               ; vcc = (tid < 128)
    R4_S_AND_SAVEEXEC_B32 38, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .clr_ssq_exec
    R4_V_ADD_NC_U32_E32  48, 28, 10                 ; v48 = clr_ssq_off + tid * 16 (0..2032)
    R4_V_MOV_B32_LIT     52, 0x80000000
    R4_V_MOV_B32_LIT     53, 0x80000000
    R4_V_MOV_B32_LIT     54, 0x80000000
    R4_V_MOV_B32_LIT     55, 0x80000000
    G1250_GLOBAL_STORE_B128_DEV 48, 52, 18, 0
.clr_ssq_exec:
    R4_S_MOV_B32         S_EXEC_LO, 38
.clr_ssq_done:

    ; Select own_ag_inbox -> s[4:5]
    R4_S_MOV_B32         4, 44
    R4_S_MOV_B32         5, 45
    R4_S_CMP_EQ_U32      25, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_a2
    R4_S_MOV_B32         4, 46
    R4_S_MOV_B32         5, 47
.chk_a2:
    R4_S_CMP_EQ_U32      25, R_IMM(2)
    R4_S_CBRANCH_SCC0    .chk_a3
    R4_S_MOV_B32         4, 48
    R4_S_MOV_B32         5, 49
.chk_a3:
    R4_S_CMP_EQ_U32      25, R_IMM(3)
    R4_S_CBRANCH_SCC0    .ag_own_ok
    R4_S_MOV_B32         4, 50
    R4_S_MOV_B32         5, 51
.ag_own_ok:

    ; Advance Phase 2 pointers for quarter q (= rank q's 2048-dim slice!)
    R4_S_LSHL_B32        54, 41, R_IMM(12)          ; q * 4096
    R4_S_LSHL_B32        52, 40, R_IMM(14)          ; m * 16384
    R4_S_ADD_CO_U32      52, 52, 54                 ; bf16_q_off
    R4_S_LSHL_B32        53, 52, R_IMM(1)           ; f32_q_off

    R4_S_ADD_CO_U32      8,  8,  53                 ; x_hidden
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 52                 ; out_bf16
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 54                 ; post_ffn_w
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 54                 ; res_gate_w
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 54                 ; next_inorm_w
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    ; Prefetch x_hidden, post_ffn_w, res_gate_w (+ optional next_inorm_w -> v[64:67]) while XGMI push is in flight!
    R4_GLOBAL_LOAD_B128  28, 11, 8,  0              ; x_hidden[0..3]
    R4_GLOBAL_LOAD_B128  32, 11, 8,  16             ; x_hidden[4..7]
    R4_GLOBAL_LOAD_B128  36, 10, 12, 0              ; post_ffn_w[0..7]
    R4_GLOBAL_LOAD_B128  40, 10, 14, 0              ; res_gate_w[0..7]
    R4_S_CMP_EQ_U32      55, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_pref_next
    R4_GLOBAL_LOAD_B128  64, 10, 16, 0              ; next_inorm_w[0..7] -> v[64:67]
.skip_pref_next:

    ; --- Step 2: Poll rank q's 2048-col slice from own_ag_inbox[slot][q][m*4096 + tid*16] + Self-Clear! ---
    R4_S_LSHL_B32        58, 41, R_IMM(24)          ; q << 24
    R4_S_ADD_CO_U32      58, 58, 26                 ; + ag_slot_off
    R4_S_LSHL_B32        59, 40, R_IMM(12)          ; + m * 4096
    R4_S_ADD_CO_U32      58, 58, 59
    R4_V_ADD_NC_U32_E32  13, 58, 10                 ; v13 = poll_off

    R4_S_MOV_B32_LIT     37, 0x04000000
.ag_spin:
    G1250_GLOBAL_LOAD_B128_SYS 44, 13, 4, 0
    R4_S_WAIT_LOADCNT    0
    ; Reduce only the received BF16 words. Signed minimum -32768 is the sentinel.
    dd 0xcc084000 | (56), 0x1a020100 | (44) | ((45) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (57), 0x1a020100 | (46) | ((47) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (56), 0x1a020100 | (57) | ((56) << 9)  ; v_pk_min_i16
    R4_V_LSHLREV_B32_E32 57, R_IMM(16), 56
    R4_V_AND_B32_E32     56, 31, 56
    R4_V_CMP_EQ_U32_E32  35, 57
    R4_S_MOV_B32         38, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  35, 56
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ag_clr
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_spin
.ag_clr:
    R4_V_MOV_B32_LIT     60, 0x80008000
    R4_V_MOV_B32_LIT     61, 0x80008000
    R4_V_MOV_B32_LIT     62, 0x80008000
    R4_V_MOV_B32_LIT     63, 0x80008000
    G1250_GLOBAL_STORE_B128_SYS 13, 60, 4, 0

    ; Unpack 4 dwords v[44:47] -> 8 F32s v[20:27]
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (20 + _d * 2 + 0), R_IMM(16), (44 + _d)
    R4_V_AND_B32_E32     (20 + _d * 2 + 1), 31, (44 + _d)
    %assign _d _d + 1
    %endrep

    ; --- Step 3: post_ffn_norm (ZC_INSCALED: z = ag * (1 + post_ffn_w), then RMSNorm) ---
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _j 0
    %rep 8
    %assign _vz (20 + _j)
    %assign _vw (36 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 56, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     56, 31, _vw
    %endif
    R4_V_ADD_F32_E32     56, R_F1, 56
    R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 56
    R4_V_FMAC_F32_E32    4, R_VSRC(_vz), _vz
    %assign _j _j + 1
    %endrep

    EXCHANGE_4WG_SSQ     0, 1
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 22, 5                   ; + eps_post
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; --- Step 4: ffn_res_gate + store x_hidden + sum_sq_next ---
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _j 0
    %rep 8
    %assign _vz (20 + _j)
    %assign _vx (28 + _j)
    %assign _vw (40 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 56, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     56, 31, _vw
    %endif
    R4_V_MUL_F32_E32     56, 24, 56                 ; * inv_temp
    R4_V_MUL_F32_E32     56, 33, 56                 ; * -log2(e)
    R4_V_EXP_F32_E32     56, R_VSRC(56)
    R4_V_ADD_F32_E32     56, R_F1, 56
    R4_V_RCP_F32_E32     56, R_VSRC(56)
    R4_V_MUL_F32_E32     57, R_VSRC(56), 56
    R4_V_SUB_F32_E32     57, R_F1, 57
    R4_V_MAX_NUM_F32_E32 57, 34, 57
    R4_V_RSQ_F32_E32     58, R_VSRC(57)
    R4_V_MUL_F32_E32     57, R_VSRC(57), 58
    R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(57), _vx
    R4_V_FMAC_F32_E32    _vx, R_VSRC(56), _vz
    R4_V_FMAC_F32_E32    4, R_VSRC(_vx), _vx
    %assign _j _j + 1
    %endrep

    G1250_GLOBAL_STORE_B128 11, 28, 8, 0
    G1250_GLOBAL_STORE_B128 11, 32, 8, 16

    R4_S_CMP_EQ_U32      55, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; --- Step 5: Optional next-layer input_layernorm (ZC, 4-WG L2 ssq exchange!) -> out_bf16 ---
    ; next_inorm_w already prefetched into v[64:67] and drained by .ag_spin s_wait_loadcnt 0!
    EXCHANGE_4WG_SSQ     16, 0
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 23, 5                   ; + eps_next
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    %assign _j 0
    %rep 8
    %assign _vx (28 + _j)
    %assign _vw (64 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 56, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     56, 31, _vw
    %endif
    R4_V_ADD_F32_E32     56, R_F1, 56
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 56
    %assign _j _j + 1
    %endrep

    PACK_2F32_BF16       44, 28, 29
    PACK_2F32_BF16       45, 30, 31
    PACK_2F32_BF16       46, 32, 33
    PACK_2F32_BF16       47, 34, 35
    G1250_GLOBAL_STORE_B128 10, 44, 10, 0

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
