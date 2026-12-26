; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_lamport_ag_norm_q4_1hop_b8.asm
; 1-Hop Direct 7-Peer Lamport 4-in-1 Super-Fused Pre-Expert Tail:
; Split-K Reduction (sk, pre_expert_proj slice [col_offset..+511])
; + 1-Hop Zero-Barrier 8-GPU Lamport B128 BF16 AllGather (512 -> 4096, 1 RTT!)
; + Zero-Centered pre_expert_norm (RMSNorm dim=4096, eps=1e-5, 32B LDS)
; + Dynamic OCP MXFP4 Quant (out_fp4 + out_scale, L1..60)
; AND/OR Optional RNE BF16 Output (out_bf16, L0/L61)
; Target: gfx1250, Wave32 on 1-hop full-mesh UALINK+DPX
;
; Exact same 144B kernarg ABI and g_lamp_ag512_inboxes layout as
; k_reduce_lamport_ag_norm_q4_b8.asm (ZERO extra VRAM, 100% bitwise parity!).
;
; Key Win vs 2-Level:
; - Eliminates Phase 2 DPX forwarding hop & storecnt barrier -> 1 SINGLE RTT!
; - Issues BOTH 16B loads (32B = 16 BF16s) in parallel inside a single spin loop!
; - Total payload per GPU at B=8 is only 8 KiB (48 KiB UALINK + 8 KiB DPX).
;
; Launch:
; block_x = 256 (8 Wave32s/WG)
; grid_x = B * 256 (e.g. 8 * 256 = 2048)
; lds_bytes = 32
; vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifndef LAMP_MEM_MOD
%define LAMP_MEM_MOD 0x003C0000
%endif

%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4    ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_PACK_2F32_TO_BF16_SANITIZED 9
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %2, %6, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_NE_U32_E32  %8, %2
    R4_V_CNDMASK_B32_E32 %2, R_IMM(0), %2

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %3, %6, %3
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_AND_B32_E32     %3, %7, %3
    R4_V_CMP_NE_U32_E32  %9, %3
    R4_V_CNDMASK_B32_E32 %3, R_IMM(0), %3

    R4_V_OR_B32_E32      %1, R_VSRC(%2), %3
%endmacro

%macro G1250_PACK_2F32_TO_BF16_RO 8
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
%endmacro

%macro G1250_QUANT_E2M1_PACK 3          ; v_in, v_acc, shift_bits
    R4_V_MUL_F32_E32     5, R_VSRC(25), %1
    R4_V_LSHRREV_B32_E32 6, R_IMM(28), 5
    R4_V_AND_B32_E32     6, R_IMM(8), 6
    R4_V_AND_B32_E32     7, 22, 5
    R4_V_MOV_B32_E32     8, R_IMM(0)

    R4_V_CMP_LT_F32_E32  57, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 56
    R4_V_CMP_LT_F32_E32  58, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 57
    R4_V_CMP_LT_F32_E32  59, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 58
    R4_V_CMP_LT_F32_E32  60, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 59
    R4_V_CMP_LT_F32_E32  61, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 60
    R4_V_CMP_LT_F32_E32  62, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 61
    R4_V_CMP_LT_F32_E32  63, 7
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 62

    R4_V_OR_B32_E32      8, R_VSRC(6), 8
%if %3 == 0
    R4_V_MOV_B32_E32     %2, R_VSRC(8)
%else
    R4_V_LSHLREV_B32_E32 8, R_IMM(%3), 8
    R4_V_OR_B32_E32      %2, R_VSRC(%2), 8
%endif
%endmacro

GFX1250_KERNEL_DESC 256, 144, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load first 72B of kernargs:
    ; s[4:5]=out_fp4, s[6:7]=out_scale, s[8:9]=out_bf16, s[10:11]=sk_partials
    ; s[12:13]=pre_norm_w, s14=B, s15=split_k, s16=row_stride, s17=col_offset,
    ; s18=my_rank, s19=cur_slot_bytes, s20=clr_slot_bytes, s21=eps
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B64        20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    R4_S_OR_B32          54, 12, 13                 ; run pre_expert_norm
    R4_S_OR_B32          55, 8,  9                  ; store out_bf16
    R4_S_OR_B32          56, 4,  5                  ; quantize & store out_fp4/out_scale

    ; Load own inbox pointer into s[48:49]
    R4_S_MOV_B32_LIT     25, 0x50
    R4_S_LSHL_B32        24, 18, R_IMM(3)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      26, 0, 24
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox[my_rank]

    ; Advance per-token pointers
    R4_S_LSHL_B32        24, 2, R_IMM(11)
    R4_S_LSHL_B32        25, 2, R_IMM(7)
    R4_S_LSHL_B32        26, 2, R_IMM(13)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 26
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    R4_S_MUL_I32         24, 2, 16
    R4_S_ADD_CO_U32      24, 24, 17
    R4_S_LSHL_B32        24, 24, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_LSHL_B32        50, 14, R_IMM(10)          ; s50 = msg_bytes = B * 1024
    R4_S_MUL_I32         53, 14, 16
    R4_S_LSHL_B32        53, 53, R_IMM(2)           ; s53 = sk_slice_bytes

    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000

    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 52, 12                   ; s52 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane
    R4_V_MOV_B32_LIT     14, 0x39800000             ; v14 = 1.0f / 4096.0f
    R4_V_MOV_B32_E32     15, R_IMM(0)

    ; ========================================================================
    ; Phase 1: Split-K Reduce (sk) + 1-Hop Direct 7-Peer + Self Push (Waves 0..1)
    ; ========================================================================
    R4_S_CMP_LT_U32      52, R_IMM(2)
    R4_S_CBRANCH_SCC0    .phase2

    %assign _r 32
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32         24, 15                     ; s24 = rem = split_k

.sk_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_lp1

    R4_S_ADD_CO_U32      26, 10, 53
    R4_S_ADD_CO_CI_U32   27, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B128  48, 1, 10, 0
    R4_GLOBAL_LOAD_B128  52, 1, 10, 16
    R4_GLOBAL_LOAD_B128  56, 1, 26, 0
    R4_GLOBAL_LOAD_B128  60, 1, 26, 16

    R4_S_ADD_CO_U32      10, 26, 53
    R4_S_ADD_CO_CI_U32   11, 27, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (48 + _j), R_VSRC(48 + _j), (56 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp2

.sk_lp1:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    R4_GLOBAL_LOAD_B128  48, 1, 10, 0
    R4_GLOBAL_LOAD_B128  52, 1, 10, 16
    R4_S_ADD_CO_U32      10, 10, 53
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp1

.sk_done:
    ; Load ALL 7 remote peer inbox pointers in bijective rotated order into s[32:45]
    R4_S_MOV_B32_LIT     24, 0x50
    R4_S_ADD_CO_U32      46, 0, 24
    R4_S_ADD_CO_CI_U32   47, 1, R_IMM(0)            ; s[46:47] = &kernarg.inbox_p0

    R4_S_XOR_B32         25, 18, R_IMM(1)           ; s25 = twin = my_rank ^ 1

    R4_S_LSHL_B32        24, 25, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        32, 26, 0                  ; inbox[twin]

    %assign _k 0
    %rep 3
    R4_S_ADD_CO_U32      24, 18, R_IMM((_k + 1) * 2)
    R4_S_AND_B32         24, 24, R_IMM(7)
    R4_S_LSHL_B32        24, 24, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        (34 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    %assign _k 0
    %rep 3
    R4_S_ADD_CO_U32      24, 25, R_IMM((_k + 1) * 2)
    R4_S_AND_B32         24, 24, R_IMM(7)
    R4_S_LSHL_B32        24, 24, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        (40 + _k * 2), 26, 0
    %assign _k _k + 1
    %endrep

    ; Pack 8 reduced F32s -> 4 sanitized BF16 dwords (v[16:19], RESERVED!)
    G1250_PACK_2F32_TO_BF16_SANITIZED 16, 32, 33, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 17, 34, 35, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 18, 36, 37, 4, 5, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 19, 38, 39, 4, 5, 28, 29, 30, 31

    ; Push offset: cur_slot_bytes + my_rank * msg_bytes + b * 1024 + tid * 16
    R4_S_MUL_I32         24, 18, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_S_LSHL_B32        25, 2, R_IMM(10)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_ADD_NC_U32_E32  3,  24, 11                 ; v3 = push_byte_off

    R4_S_WAIT_KMCNT      0

    ; 1-Hop Direct Push to ALL 7 remote peers + self (8 x B128_SYS in parallel!)
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 34, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 36, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 38, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 40, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 42, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 44, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 48, 0

    ; ========================================================================
    ; Phase 2: Single-RTT Spin-Wait on OWN local inbox (BOTH 16B halves in parallel!)
    ; ========================================================================
.phase2:
    R4_S_WAIT_KMCNT      0

    R4_S_MUL_I32         24, 52, 50                 ; wave_id * msg_bytes
    R4_S_LSHL_B32        25, 2, R_IMM(10)           ; b * 1024
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_LSHLREV_B32_E32 5, R_IMM(5), 13            ; lane * 32
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off (reused in Phase 3d)
    R4_V_ADD_NC_U32_E32  9,  19, 10                 ; v9 = cur_slot_bytes + base_rank_off

    R4_S_MOV_B32_LIT     51, 0x04000000

.ag_spin_both:
    G1250_GLOBAL_LOAD_B128_SYS 48, 9, 48, 0         ; elems [0..7]
    G1250_GLOBAL_LOAD_B128_SYS 52, 9, 48, 16        ; elems [8..15]
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (32 + _d * 2),     R_IMM(16), (48 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay
    R4_V_AND_B32_E32     (32 + _d * 2 + 1), 29, (48 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2 + 1)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .ag_got_both

.ag_spin_delay:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_spin_both
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ag_got_both:

    ; ========================================================================
    ; Phase 3a: Zero-Centered pre_expert_norm (dim=4096, eps=s21)
    ; ========================================================================
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_norm

    R4_GLOBAL_LOAD_B128  48, 1, 12, 0
    R4_GLOBAL_LOAD_B128  52, 1, 12, 16

    R4_V_MOV_B32_E32     2, R_IMM(0)
    %assign _j 0
    %rep 16
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _j), (32 + _j)
    %assign _j _j + 1
    %endrep

    R4_WAVE32_SUM_F32    2, 56
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       56, 15, 0
    R4_DS_LOAD_B32       57, 15, 4
    R4_DS_LOAD_B32       58, 15, 8
    R4_DS_LOAD_B32       59, 15, 12
    R4_DS_LOAD_B32       60, 15, 16
    R4_DS_LOAD_B32       61, 15, 20
    R4_DS_LOAD_B32       62, 15, 24
    R4_DS_LOAD_B32       63, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     56, R_VSRC(56), 57
    R4_V_ADD_F32_E32     58, R_VSRC(58), 59
    R4_V_ADD_F32_E32     60, R_VSRC(60), 61
    R4_V_ADD_F32_E32     62, R_VSRC(62), 63
    R4_V_ADD_F32_E32     56, R_VSRC(56), 58
    R4_V_ADD_F32_E32     60, R_VSRC(60), 62
    R4_V_ADD_F32_E32     2,  R_VSRC(56), 60

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (48 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     2
    R4_V_AND_B32_E32     4, 29, (48 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

.skip_norm:
    ; ========================================================================
    ; Phase 3b: Optional BF16 Store
    ; ========================================================================
    R4_S_CMP_EQ_U32      55, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_bf16

    %assign _p 0
    %rep 8
    G1250_PACK_2F32_TO_BF16_RO (48 + _p), (32 + _p * 2), (32 + _p * 2 + 1), 4, 5, 6, 28, 29
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, 48, 8, 0
    G1250_GLOBAL_STORE_B128 1, 52, 8, 16

.skip_bf16:
    ; ========================================================================
    ; Phase 3c: Optional OCP MXFP4 Quant + Store
    ; ========================================================================
    R4_S_CMP_EQ_U32      56, R_IMM(0)
    R4_S_CBRANCH_SCC1    .clr_slot

    R4_S_MOV_B32_LIT     22, 0x7FFFFFFF

    R4_V_AND_B32_E32     4, 22, 32
    %assign _j 1
    %rep 15
    R4_V_AND_B32_E32     5, 22, (32 + _j)
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 5
    %assign _j _j + 1
    %endrep

    R4_V_XOR_B32_E32     5, R_IMM(1), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 6

    R4_V_LSHRREV_B32_E32 24, R_IMM(23), 4
    R4_V_MOV_B32_E32     5, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(5), 24
    R4_V_MOV_B32_E32     5, R_IMM(2)
    R4_V_SUB_NC_U32_E32  24, R_VSRC(24), 5

    R4_S_MOV_B32_LIT     23, 254
    R4_V_SUB_NC_U32_E32  25, 23, 24
    R4_V_LSHLREV_B32_E32 25, R_IMM(23), 25

    R4_S_MOV_B32_LIT     57, 0x3E800000
    R4_S_MOV_B32_LIT     58, 0x3F400000
    R4_S_MOV_B32_LIT     59, 0x3FA00000
    R4_S_MOV_B32_LIT     60, 0x3FE00000
    R4_S_MOV_B32_LIT     61, 0x40200000
    R4_S_MOV_B32_LIT     62, 0x40600000
    R4_S_MOV_B32_LIT     63, 0x40A00000
    R4_V_MOV_B32_E32     56, R_IMM(1)
    R4_V_MOV_B32_E32     57, R_IMM(2)
    R4_V_MOV_B32_E32     58, R_IMM(3)
    R4_V_MOV_B32_E32     59, R_IMM(4)
    R4_V_MOV_B32_E32     60, R_IMM(5)
    R4_V_MOV_B32_E32     61, R_IMM(6)
    R4_V_MOV_B32_E32     62, R_IMM(7)

    %assign _j 0
    %rep 8
    G1250_QUANT_E2M1_PACK (32 + _j), 26, (_j * 4)
    %assign _j _j + 1
    %endrep

    %assign _j 0
    %rep 8
    G1250_QUANT_E2M1_PACK (40 + _j), 27, (_j * 4)
    %assign _j _j + 1
    %endrep

    R4_V_LSHLREV_B32_E32 5, R_IMM(3), 0
    R4_GLOBAL_STORE_B32  5, 26, 4, 0
    R4_GLOBAL_STORE_B32  5, 27, 4, 4

    R4_V_XOR_B32_E32     5, R_IMM(2), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 24
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 6, R_IMM(8), 6
    R4_V_OR_B32_E32      24, R_VSRC(24), 6

    R4_V_XOR_B32_E32     5, R_IMM(4), 13
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 5
    R4_DS_BPERMUTE_B32   6, 5, 24
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 6, R_IMM(16), 6
    R4_V_OR_B32_E32      24, R_VSRC(24), 6

    R4_V_AND_B32_E32     5, R_IMM(7), 13
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 5
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_scale_st
    R4_V_LSHRREV_B32_E32 5, R_IMM(1), 0
    R4_GLOBAL_STORE_B32  5, 24, 6, 0
.skip_scale_st:
    R4_S_MOV_B32         S_EXEC_LO, 24

    ; ========================================================================
    ; Phase 3d: Reset own inbox's clr_slot ((c + 2) % 3) for this thread's 32B
    ; ========================================================================
.clr_slot:
    R4_V_ADD_NC_U32_E32  9, 20, 10
    R4_V_MOV_B32_LIT     20, 0x80008000
    R4_V_MOV_B32_LIT     21, 0x80008000
    R4_V_MOV_B32_LIT     22, 0x80008000
    R4_V_MOV_B32_LIT     23, 0x80008000

    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 16

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
