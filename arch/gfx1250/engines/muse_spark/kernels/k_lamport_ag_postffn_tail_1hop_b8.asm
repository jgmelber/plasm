; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ag_postffn_tail_1hop_b8.asm
; 1-Hop Direct 7-Peer Lamport 5-in-1 Super-Fused Post-Expert Tail:
; Split-K Reduction (sk=8, post_expert_proj)
; + 1-Hop Zero-Barrier 8-GPU Lamport B128 BF16 AllGather (1024 -> 8192, 1 RTT!)
; + Input-Scaled Zero-Centered post_ffn_norm (32B LDS 8-wave sum_sq)
; + res_gate_ffn (in-place x_hidden update)
; + Optional Next-Layer input_layernorm (zero-centered -> out_bf16)
; Target: gfx1250, Wave32 on 1-hop full-mesh UALINK+DPX
;
; Exact same 144B kernarg ABI and g_lamp_ag1024_inboxes layout as
; k_lamport_ag_postffn_tail_b8.asm (ZERO extra VRAM, 100% bitwise parity!).
;
; Key Win vs 2-Level:
; - Eliminates the entire Phase 2 intra-package DPX forwarding hop & storecnt
; barrier -> collapses 2 sequential SCOPE_SYS RTTs into 1 SINGLE RTT!
; - Total payload per GPU at B=8 is only 16 KiB (96 KiB UALINK + 16 KiB DPX),
; and Phase 3d clear traffic is identical (128 KiB).
;
; Launch:
; block_x = 256 (8 Wave32s/WG)
; grid_x = B * 256 (e.g. 8 * 256 = 2048)
; lds_bytes = 32
; vgprs = 80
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

; 1-Hop Spin-wait & unpack 1 AG chunk (NO DPX forwarding!)
%macro G1250_AG_SPIN_CHUNK_1HOP 4       ; chunk_idx (0..3), vdst_base, vbuf_base, vaddr_reg
.ag_spin_load_%1:
    G1250_GLOBAL_LOAD_B128_SYS %3, %4, 48, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 (%2 + 0), R_IMM(16), (%3 + 0)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 0)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%2 + 1), 29, (%3 + 0)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 1)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%2 + 2), R_IMM(16), (%3 + 1)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 2)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%2 + 3), 29, (%3 + 1)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 3)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%2 + 4), R_IMM(16), (%3 + 2)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 4)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%2 + 5), 29, (%3 + 2)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 5)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1

    R4_V_LSHLREV_B32_E32 (%2 + 6), R_IMM(16), (%3 + 3)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 6)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_%1
    R4_V_AND_B32_E32     (%2 + 7), 29, (%3 + 3)
    R4_V_CMP_EQ_U32_E32  31, (%2 + 7)
    R4_S_CBRANCH_VCCZ    .ag_got_chunk_%1

.ag_spin_delay_%1:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_spin_load_%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ag_got_chunk_%1:
%endmacro

%macro G1250_RES_GATE_ELEM 2            ; v_x_old, v_y_inout
    R4_V_MUL_F32_E32     76, 23, 76
    R4_V_MUL_F32_E32     76, 53, 76
    R4_V_EXP_F32_E32     76, R_VSRC(76)
    R4_V_ADD_F32_E32     76, R_F1, 76
    R4_V_RCP_F32_E32     76, R_VSRC(76)

    R4_V_MUL_F32_E32     77, R_VSRC(76), 76
    R4_V_SUB_F32_E32     77, R_F1, 77
    R4_V_MAX_NUM_F32_E32 77, 55, 77
    R4_V_RSQ_F32_E32     78, R_VSRC(77)
    R4_V_MUL_F32_E32     77, R_VSRC(77), 78

    R4_V_MUL_F32_E32     77, R_VSRC(77), %1
    R4_V_FMAC_F32_E32    77, R_VSRC(76), %2
    R4_V_MOV_B32_E32     %2, R_VSRC(77)
    R4_V_FMAC_F32_E32    2,  R_VSRC(77), 77
%endmacro

GFX1250_KERNEL_DESC 256, 144, 32, 80, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = b = tgid (0..B-1)

    ; Load first 80B of kernargs:
    ; s[4:5]=x_hidden, s[6:7]=sk_partials, s[8:9]=out_bf16, s[10:11]=post_ffn_w
    ; s[12:13]=res_gate_w, s[14:15]=next_inorm_w, s16=B, s17=split_k
    ; s18=my_rank, s19=cur_slot_bytes, s20=clr_slot_bytes, s21=eps_post
    ; s22=eps_next, s23=inv_temp
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    R4_S_OR_B32          54, 14, 15                 ; next_inorm_w != 0 flag

    ; Load own inbox pointer into s[48:49]
    R4_S_MOV_B32_LIT     25, 0x50
    R4_S_LSHL_B32        24, 18, R_IMM(3)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_S_ADD_CO_U32      26, 0, 24
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        48, 26, 0                  ; s[48:49] = inbox[my_rank]

    ; Advance per-token pointers
    R4_S_LSHL_B32        24, 2, R_IMM(15)
    R4_S_LSHL_B32        25, 2, R_IMM(14)
    R4_S_LSHL_B32        26, 2, R_IMM(12)
    R4_S_ADD_CO_U32      4, 4, 24
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 26
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_LSHL_B32        50, 16, R_IMM(11)          ; s50 = msg_bytes = B * 2048
    R4_S_LSHL_B32        56, 50, R_IMM(1)           ; s56 = 2 * msg_bytes
    R4_S_LSHL_B32        57, 16, R_IMM(12)          ; s57 = sk_slice_bytes = B * 4096
    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_MOV_B32_LIT     53, 0xBFB8AA3B
    R4_S_MOV_B32_LIT     55, 0x3A83126F

    R4_V_LSHLREV_B32_E32 1,  R_IMM(5), 0            ; v1 = tid * 32
    R4_V_LSHLREV_B32_E32 11, R_IMM(4), 0            ; v11 = tid * 16
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane
    R4_V_MOV_B32_LIT     14, 0x39000000             ; v14 = 1.0f / 8192.0f
    R4_V_MOV_B32_E32     15, R_IMM(0)

    R4_V_LSHRREV_B32_E32 2, R_IMM(7), 0
    R4_V_READFIRSTLANE_B32 52, 2                    ; s52 = wave_half (0 or 1)

    ; ========================================================================
    ; Phase 1: Split-K Reduce (sk) + 1-Hop Direct 7-Peer + Self Push (Waves 0..3)
    ; ========================================================================
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .phase2

    %assign _r 32
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32         24, 17                     ; s24 = rem = split_k

.sk_lp2:
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_lp1

    R4_S_ADD_CO_U32      26, 6, 57
    R4_S_ADD_CO_CI_U32   27, 7, R_IMM(0)

    R4_GLOBAL_LOAD_B128  64, 1, 6,  0
    R4_GLOBAL_LOAD_B128  68, 1, 6,  16
    R4_GLOBAL_LOAD_B128  72, 1, 26, 0
    R4_GLOBAL_LOAD_B128  76, 1, 26, 16

    R4_S_ADD_CO_U32      6, 26, 57
    R4_S_ADD_CO_CI_U32   7, 27, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(2)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (64 + _j), R_VSRC(64 + _j), (72 + _j)
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (64 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp2

.sk_lp1:
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sk_done

    R4_GLOBAL_LOAD_B128  64, 1, 6, 0
    R4_GLOBAL_LOAD_B128  68, 1, 6, 16
    R4_S_ADD_CO_U32      6, 6, 57
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (32 + _j), R_VSRC(32 + _j), (64 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .sk_lp1

.sk_done:
    ; Load ALL 7 remote peer inbox pointers in bijective rotated order into s[32:45]
    ; overlapped with BF16 packing ALU!
    ; Order: twin, (r+2)&7, (r+4)&7, (r+6)&7, (twin+2)&7, (twin+4)&7, (twin+6)&7
    R4_S_MOV_B32_LIT     24, 0x50
    R4_S_ADD_CO_U32      46, 0, 24
    R4_S_ADD_CO_CI_U32   47, 1, R_IMM(0)            ; s[46:47] = &kernarg.inbox_p0

    R4_S_XOR_B32         25, 18, R_IMM(1)           ; s25 = twin = my_rank ^ 1

    ; s[32:33] = inbox[twin]
    R4_S_LSHL_B32        24, 25, R_IMM(3)
    R4_S_ADD_CO_U32      26, 46, 24
    R4_S_ADD_CO_CI_U32   27, 47, R_IMM(0)
    R4_S_LOAD_B64        32, 26, 0

    ; s[34:39] = inbox[(my_rank + 2,4,6) & 7]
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

    ; s[40:45] = inbox[(twin + 2,4,6) & 7]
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

    ; Pack 8 reduced F32s (v[32:39]) -> 4 sanitized BF16 dwords (v[16:19])
    G1250_PACK_2F32_TO_BF16_SANITIZED 16, 32, 33, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 17, 34, 35, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 18, 36, 37, 2, 4, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED 19, 38, 39, 2, 4, 28, 29, 30, 31

    ; Push offset: cur_slot_bytes + my_rank * msg_bytes + b * 2048 + tid * 16
    R4_S_MUL_I32         24, 18, 50
    R4_S_ADD_CO_U32      24, 19, 24
    R4_S_LSHL_B32        25, 2, R_IMM(11)
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_ADD_NC_U32_E32  3,  24, 11                 ; v3 = push_byte_off

    R4_S_WAIT_KMCNT      0

    ; 1-Hop Direct Push to ALL 7 remote peers + self (8 x B128_SYS in parallel!)
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 32, 0        ; twin
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 34, 0        ; (r+2)&7
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 36, 0        ; (r+4)&7
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 38, 0        ; (r+6)&7
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 40, 0        ; (twin+2)&7
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 42, 0        ; (twin+4)&7
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 44, 0        ; (twin+6)&7
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 48, 0        ; self

    ; ========================================================================
    ; Phase 2: Single-RTT Spin-Wait on OWN local inbox (NO DPX forwarding!)
    ; ========================================================================
.phase2:
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     25, 127
    R4_V_AND_B32_E32     5, 25, 0                   ; v5 = tid & 127
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 5             ; v5 = (tid & 127) * 16
    R4_S_LSHL_B32        24, 2, R_IMM(11)           ; s24 = b * 2048
    R4_S_MUL_I32         25, 52, 50                 ; s25 = wave_half * msg_bytes
    R4_S_ADD_CO_U32      24, 24, 25
    R4_V_ADD_NC_U32_E32  10, 24, 5                  ; v10 = base_rank_off (reused in Phase 3d)

    R4_V_ADD_NC_U32_E32  24, 19, 10                 ; chunk 0 off
    R4_V_ADD_NC_U32_E32  25, 56, 24                 ; chunk 1 off (+2 * msg_bytes)
    R4_V_ADD_NC_U32_E32  26, 56, 25                 ; chunk 2 off (+4 * msg_bytes)
    R4_V_ADD_NC_U32_E32  27, 56, 26                 ; chunk 3 off (+6 * msg_bytes)

    R4_S_MOV_B32_LIT     51, 0x04000000

    ; 1-Hop Parallel 4-Chunk Spin-Wait (ALL 4 B128_SYS loads in flight at once -> 1 WAIT_LOADCNT!)
.ag_spin_all:
    G1250_GLOBAL_LOAD_B128_SYS 64, 24, 48, 0        ; Chunk 0: rank 0/1
    G1250_GLOBAL_LOAD_B128_SYS 68, 25, 48, 0        ; Chunk 1: rank 2/3
    G1250_GLOBAL_LOAD_B128_SYS 72, 26, 48, 0        ; Chunk 2: rank 4/5
    G1250_GLOBAL_LOAD_B128_SYS 76, 27, 48, 0        ; Chunk 3: rank 6/7
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 (32 + _d * 2),     R_IMM(16), (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_all
    R4_V_AND_B32_E32     (32 + _d * 2 + 1), 29, (64 + _d)
    R4_V_CMP_EQ_U32_E32  31, (32 + _d * 2 + 1)
    R4_S_CBRANCH_VCCNZ   .ag_spin_delay_all
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .ag_got_all

.ag_spin_delay_all:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      51, 51, R_IMM(1)
    R4_S_CMP_EQ_U32      51, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ag_spin_all
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.ag_got_all:

    ; ========================================================================
    ; Phase 3a: Input-Scaled Zero-Centered post_ffn_norm (eps_post = s21)
    ; ========================================================================
    R4_GLOBAL_LOAD_B128  64, 11, 10, 0
    R4_GLOBAL_LOAD_B128  68, 11, 10, 4096
    R4_GLOBAL_LOAD_B128  72, 11, 10, 8192
    R4_GLOBAL_LOAD_B128  76, 11, 10, 12288
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2),     (32 + _d * 2)
    R4_V_AND_B32_E32     4, 29, (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_FMAC_F32_E32    2, R_VSRC(32 + _d * 2 + 1), (32 + _d * 2 + 1)
    %assign _d _d + 1
    %endrep

    R4_WAVE32_SUM_F32    2, 64
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st1
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st1:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       64, 15, 0
    R4_DS_LOAD_B32       65, 15, 4
    R4_DS_LOAD_B32       66, 15, 8
    R4_DS_LOAD_B32       67, 15, 12
    R4_DS_LOAD_B32       68, 15, 16
    R4_DS_LOAD_B32       69, 15, 20
    R4_DS_LOAD_B32       70, 15, 24
    R4_DS_LOAD_B32       71, 15, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_ADD_F32_E32     64, R_VSRC(64), 65
    R4_V_ADD_F32_E32     66, R_VSRC(66), 67
    R4_V_ADD_F32_E32     68, R_VSRC(68), 69
    R4_V_ADD_F32_E32     70, R_VSRC(70), 71
    R4_V_ADD_F32_E32     64, R_VSRC(64), 66
    R4_V_ADD_F32_E32     68, R_VSRC(68), 70
    R4_V_ADD_F32_E32     2,  R_VSRC(64), 68

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 21
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    %assign _j 0
    %rep 32
    R4_V_MUL_F32_E32     (32 + _j), R_VSRC(32 + _j), 2
    %assign _j _j + 1
    %endrep

    ; ========================================================================
    ; Phase 3b: res_gate_ffn updating x_hidden[b, :] in-place + sum_sq_next
    ; ========================================================================
    R4_V_MOV_B32_E32     2, R_IMM(0)

    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  64, 1,  4,  (_c * 8192)
    R4_GLOBAL_LOAD_B128  68, 1,  4,  (_c * 8192 + 16)
    R4_GLOBAL_LOAD_B128  72, 11, 12, (_c * 4096)
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    R4_V_LSHLREV_B32_E32 76, R_IMM(16), (72 + _p)
    G1250_RES_GATE_ELEM  (64 + _p * 2),     (32 + _c * 8 + _p * 2)
    R4_V_AND_B32_E32     76, 29, (72 + _p)
    G1250_RES_GATE_ELEM  (64 + _p * 2 + 1), (32 + _c * 8 + _p * 2 + 1)
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8),     4, (_c * 8192)
    G1250_GLOBAL_STORE_B128 1, (32 + _c * 8 + 4), 4, (_c * 8192 + 16)
    %assign _c _c + 1
    %endrep

    ; ========================================================================
    ; Phase 3c: Optional Next-Layer input_layernorm -> out_bf16[b, :]
    ; ========================================================================
    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .clr_slot

    R4_WAVE32_SUM_F32    2, 64
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st2
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st2:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER

    R4_DS_LOAD_B32       64, 15, 0
    R4_DS_LOAD_B32       65, 15, 4
    R4_DS_LOAD_B32       66, 15, 8
    R4_DS_LOAD_B32       67, 15, 12
    R4_DS_LOAD_B32       68, 15, 16
    R4_DS_LOAD_B32       69, 15, 20
    R4_DS_LOAD_B32       70, 15, 24
    R4_DS_LOAD_B32       71, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     64, R_VSRC(64), 65
    R4_V_ADD_F32_E32     66, R_VSRC(66), 67
    R4_V_ADD_F32_E32     68, R_VSRC(68), 69
    R4_V_ADD_F32_E32     70, R_VSRC(70), 71
    R4_V_ADD_F32_E32     64, R_VSRC(64), 66
    R4_V_ADD_F32_E32     68, R_VSRC(68), 70
    R4_V_ADD_F32_E32     2,  R_VSRC(64), 68

    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 22
    R4_V_RSQ_F32_E32     2, R_VSRC(2)

    R4_GLOBAL_LOAD_B128  64, 11, 14, 0
    R4_GLOBAL_LOAD_B128  68, 11, 14, 4096
    R4_GLOBAL_LOAD_B128  72, 11, 14, 8192
    R4_GLOBAL_LOAD_B128  76, 11, 14, 12288

    R4_S_WAIT_STORECNT   0
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 16
    R4_V_LSHLREV_B32_E32 4, R_IMM(16), (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     4
    R4_V_MUL_F32_E32     (32 + _d * 2),     R_VSRC(32 + _d * 2),     2
    R4_V_AND_B32_E32     4, 29, (64 + _d)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 4
    R4_V_MUL_F32_E32     (32 + _d * 2 + 1), R_VSRC(32 + _d * 2 + 1), 2
    %assign _d _d + 1
    %endrep

    %assign _p 0
    %rep 16
    G1250_PACK_2F32_TO_BF16_RO (64 + _p), (32 + _p * 2), (32 + _p * 2 + 1), 4, 5, 6, 28, 29
    %assign _p _p + 1
    %endrep

    G1250_GLOBAL_STORE_B128 11, 64, 8, 0
    G1250_GLOBAL_STORE_B128 11, 68, 8, 4096
    G1250_GLOBAL_STORE_B128 11, 72, 8, 8192
    G1250_GLOBAL_STORE_B128 11, 76, 8, 12288

    ; ========================================================================
    ; Phase 3d: Reset own inbox's clr_slot ((c + 2) % 3) for this thread's 4 ranks
    ; ========================================================================
.clr_slot:
    R4_V_ADD_NC_U32_E32  9, 20, 10
    R4_V_MOV_B32_LIT     20, 0x80008000
    R4_V_MOV_B32_LIT     21, 0x80008000
    R4_V_MOV_B32_LIT     22, 0x80008000
    R4_V_MOV_B32_LIT     23, 0x80008000

    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0
    R4_V_ADD_NC_U32_E32  9, 56, 9
    G1250_GLOBAL_STORE_B128_SYS 9, 20, 48, 0

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
