; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_lamport_ar_8gpu_w16g.asm
; GFX1250 Small-Grid (16 WGs at B=8, block_x=512) 2-Level DPX+XGMI
; Split-Half Lamport B128 BF16 AllReduce + Optional Fused Split-K Reduce
;
; Shrinks grid from 128 WGs -> 16 WGs (1-XCC
; ) while keeping 100% BIT-EXACT parity with k_lamport_ar_8gpu_b128
; AND 2-level DPX+XGMI exchange (one reduced half per inter-package push)
;
; Each WG has 512 threads (16 Wave32s) = 8 sub-blocks of 64 threads (2 waves).
; Sub-block parity (tid >> 6) & 1 is 100% uniform across every Wave32 and
; equals (old_wg & 1) where old_wg = tgid * 8 + (tid >> 6).
;
; Kernarg (96B — 100% ABI-compatible with k_lamport_ar_8gpu_b128):
; +0x00: u64 out_f32 (f32[N])
; +0x08: u64 in_local_f32 (f32[split_k, N])
; +0x10..+0x48: u64 inbox_p0..p7
; +0x50: u32 N_packed (bits[23:0] = N; bits[29:24] = split_k [0/1=none, >=2=fuse]; bit 31 = bf16_out)
; +0x54: u32 my_rank (0..7)
; +0x58: u32 cur_slot_bytes
; +0x5C: u32 clr_slot_bytes
;
; Launch: block_x = 512, grid_x = (N / 4096) * 512 = N >> 3 (16 WGs at B=8), lds_bytes = 0, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (0x003C0000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (0x003C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_DEV 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_LOAD_INBOX_PTR 4
    R4_S_LSHL_B32        %3, %2, R_IMM(3)
    R4_S_ADD_CO_U32      %3, %3, R_IMM(16)
    R4_S_ADD_CO_U32      %3, 0, %3
    R4_S_ADD_CO_CI_U32   %4, 1, R_IMM(0)
    R4_S_LOAD_B64        %1, %3, 0
%endmacro

%macro G1250_PACK_2F32_TO_BF16_ND 9
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %5, %6, %2
    R4_V_ADD_NC_U32_E32  %5, R_VSRC(%4), %5
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %5
    R4_V_CMP_NE_U32_E32  %8, %5
    R4_V_CNDMASK_B32_E32 %5, R_IMM(0), %5

    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %3
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %1, %6, %3
    R4_V_ADD_NC_U32_E32  %1, R_VSRC(%4), %1
    R4_V_AND_B32_E32     %1, %7, %1
    R4_V_CMP_NE_U32_E32  %9, %1
    R4_V_CNDMASK_B32_E32 %1, R_IMM(0), %1

    R4_V_OR_B32_E32      %1, R_VSRC(%5), %1
%endmacro

%macro G1250_SPIN_RECV_BF16 5
%%spin_load:
    G1250_GLOBAL_LOAD_B128_SYS 8, %1, %2, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 24, R_IMM(16), 8
    R4_V_CMP_EQ_U32_E32  %4, 24
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    R4_V_AND_B32_E32     25, %3, 8
    R4_V_CMP_EQ_U32_E32  %4, 25
    R4_S_CBRANCH_VCCNZ   %%spin_delay

    R4_V_LSHLREV_B32_E32 26, R_IMM(16), 9
    R4_V_CMP_EQ_U32_E32  %4, 26
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    R4_V_AND_B32_E32     27, %3, 9
    R4_V_CMP_EQ_U32_E32  %4, 27
    R4_S_CBRANCH_VCCNZ   %%spin_delay

    R4_V_LSHLREV_B32_E32 28, R_IMM(16), 10
    R4_V_CMP_EQ_U32_E32  %4, 28
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    R4_V_AND_B32_E32     29, %3, 10
    R4_V_CMP_EQ_U32_E32  %4, 29
    R4_S_CBRANCH_VCCNZ   %%spin_delay

    R4_V_LSHLREV_B32_E32 30, R_IMM(16), 11
    R4_V_CMP_EQ_U32_E32  %4, 30
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    R4_V_AND_B32_E32     31, %3, 11
    R4_V_CMP_EQ_U32_E32  %4, 31
    R4_S_CBRANCH_VCCZ    %%got
%%spin_delay:
    R4_S_NOP             3
    R4_S_SUB_CO_U32      %5, %5, R_IMM(1)
    R4_S_CMP_EQ_U32      %5, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%spin_load
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%%got:
%endmacro

%macro G1250_ACCUM_8F32 0
    R4_V_ADD_F32_E32     16, R_VSRC(16), 24
    R4_V_ADD_F32_E32     17, R_VSRC(17), 25
    R4_V_ADD_F32_E32     18, R_VSRC(18), 26
    R4_V_ADD_F32_E32     19, R_VSRC(19), 27
    R4_V_ADD_F32_E32     20, R_VSRC(20), 28
    R4_V_ADD_F32_E32     21, R_VSRC(21), 29
    R4_V_ADD_F32_E32     22, R_VSRC(22), 30
    R4_V_ADD_F32_E32     23, R_VSRC(23), 31
%endmacro

%macro G1250_CLR_SLOT 2
    R4_S_MUL_I32         35, %1, 28
    R4_S_ADD_CO_U32      35, 27, 35
    R4_V_ADD_NC_U32_E32  12, 35, 2
    G1250_GLOBAL_STORE_B128_SYS 12, %2, 16, 0
%endmacro

GFX1250_KERNEL_DESC 256, 120, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..15 for B=8)

    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=out, s[6:7]=in_local_f32
    R4_S_LOAD_B128       24, 0, 80                  ; s24=N_packed, s25=my_rank, s26=cur_slot, s27=clr_slot
    R4_S_LOAD_B128       44, 0, 96                  ; s[44:45]=done_flag_ptr, s46=target_cnt, s47=pad (4-aligned)
    R4_S_LOAD_B64        50, 0, 112                 ; s[50:51]=sig_flag_ptr (preloaded -> 0 stall at exit)
    R4_S_WAIT_KMCNT      0

    ; Unpack bf16_out (s30), split_k (s40), actual_N (s24)
    R4_S_LSHR_B32        30, 24, R_IMM(31)          ; s30 = bf16_out
    R4_S_LSHR_B32        40, 24, R_IMM(24)
    R4_S_AND_B32         40, 40, R_IMM(63)          ; s40 = split_k (inline imm <= 64)
    R4_S_MOV_B32_LIT     35, 0x00FFFFFF
    R4_S_AND_B32         24, 24, 35                 ; s24 = actual_N

    ; Bounds check: tgid * 4096 < actual_N (16 WGs at B=8, block_x=512)
    R4_S_LSHL_B32        35, 2, R_IMM(12)           ; s35 = tgid * 4096
    R4_S_CMP_LT_U32      35, 24
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_S_XOR_B32         18, 25, R_IMM(1)           ; s18 = twin
    R4_S_LSHL_B32        28, 24, R_IMM(1)           ; s28 = msg_bytes = N * 2

    G1250_LOAD_INBOX_PTR 16, 25, 36, 37             ; s[16:17] = inbox_p[my_rank]
    G1250_LOAD_INBOX_PTR 8,  18, 36, 37             ; s[8:9] = inbox_p[twin]

    ; Per-thread F32 byte offset: (tgid * 512 + tid) * 32 = (tgid << 14) + (tid << 5)
    R4_S_LSHL_B32        38, 2, R_IMM(14)           ; s38 = tgid * 16384
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid * 32
    R4_V_ADD_NC_U32_E32  1, 38, 1                   ; v1 = f32_byte_off

    ; Optional bar=0 atomic-flag wait before reading in_local_f32 (if done_flag_ptr != 0)
    R4_S_OR_B32          35, 44, 45
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ar_pipe_done
    R4_V_LSHRREV_B32_E32 13, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 35, 13
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_pipe_bar
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_S_MOV_B32_LIT     35, 0x04000000
.ar_pipe_spin:
    R4_S_MOV_B32         47, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 13, 14, 44, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 47
    R4_V_READFIRSTLANE_B32 47, 13
    R4_S_CMP_GE_U32      47, 46
    R4_S_CBRANCH_SCC1    .ar_pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ar_pipe_spin
.ar_pipe_bar:
    R4_S_BARRIER
.ar_pipe_done:

    ; Load slice 0 of 8 local F32 partials -> v[16:23] (SCOPE_DEV for bar=0 coherence)
    G1250_GLOBAL_LOAD_B128_DEV 16, 1, 6, 0
    G1250_GLOBAL_LOAD_B128_DEV 20, 1, 6, 16

    ; Per-thread BF16 byte offset: (tgid * 512 + tid) * 16 = (tgid << 13) + (tid << 4)
    R4_S_LSHL_B32        39, 2, R_IMM(13)           ; s39 = tgid * 8192
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = tid * 16
    R4_V_ADD_NC_U32_E32  2, 39, 2                   ; v2 = bf16_byte_off

    ; Push slot base: cur_slot_bytes + my_rank * msg_bytes
    R4_S_MUL_I32         22, 25, 28
    R4_S_ADD_CO_U32      22, 26, 22

    ; Constants
    R4_S_MOV_B32_LIT     31, 0x00007FFF
    R4_S_MOV_B32_LIT     32, 0xFFFF0000
    R4_S_MOV_B32_LIT     33, 0x00008000
    R4_S_MOV_B32_LIT     34, 0x80000000
    R4_S_MOV_B32_LIT     29, 0x04000000

    ; Optional fused Split-K reduction when split_k >= 2
    ; Fast exact 4-way tree ((s0+s1) + (s2+s3)) when split_k == 4 -> 100% bit-exact with k_df_reduce_splitk_w8g
    R4_S_CMP_GE_U32      40, R_IMM(2)
    R4_S_CBRANCH_SCC0    .sk_done
    R4_S_LSHL_B32        41, 24, R_IMM(2)           ; s41 = sk_slice_bytes = N * 4
    R4_S_CMP_EQ_U32      40, R_IMM(4)
    R4_S_CBRANCH_SCC0    .sk_lin
    ; Tree reduction for split_k == 4: s0 in v[16:23] already in flight
    R4_S_ADD_CO_U32      6, 6, 41
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    G1250_GLOBAL_LOAD_B128_DEV 24, 1, 6, 0          ; s1[0..3]
    G1250_GLOBAL_LOAD_B128_DEV 28, 1, 6, 16         ; s1[4..7]
    R4_S_ADD_CO_U32      6, 6, 41
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    G1250_GLOBAL_LOAD_B128_DEV 4,  1, 6, 0          ; s2[0..3]
    G1250_GLOBAL_LOAD_B128_DEV 8,  1, 6, 16         ; s2[4..7]
    R4_S_WAIT_LOADCNT    2                          ; wait for s0 + s1
    G1250_ACCUM_8F32                                ; v[16:23] = s0 + s1
    R4_S_ADD_CO_U32      6, 6, 41
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    G1250_GLOBAL_LOAD_B128_DEV 24, 1, 6, 0          ; s3[0..3]
    G1250_GLOBAL_LOAD_B128_DEV 28, 1, 6, 16         ; s3[4..7]
    R4_S_WAIT_LOADCNT    0                          ; wait for s2 + s3
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  24
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  25
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  26
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  27
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  28
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  29
    R4_V_ADD_F32_E32     10, R_VSRC(10), 30
    R4_V_ADD_F32_E32     11, R_VSRC(11), 31
    R4_V_ADD_F32_E32     16, R_VSRC(16), 4
    R4_V_ADD_F32_E32     17, R_VSRC(17), 5
    R4_V_ADD_F32_E32     18, R_VSRC(18), 6
    R4_V_ADD_F32_E32     19, R_VSRC(19), 7
    R4_V_ADD_F32_E32     20, R_VSRC(20), 8
    R4_V_ADD_F32_E32     21, R_VSRC(21), 9
    R4_V_ADD_F32_E32     22, R_VSRC(22), 10
    R4_V_ADD_F32_E32     23, R_VSRC(23), 11
    R4_S_BRANCH          .sk_done
.sk_lin:
    R4_S_SUB_CO_U32      40, 40, R_IMM(1)
    R4_S_WAIT_LOADCNT    0
.sk_lp:
    R4_S_ADD_CO_U32      6, 6, 41
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  24, 1, 6, 0
    R4_GLOBAL_LOAD_B128  28, 1, 6, 16
    R4_S_SUB_CO_U32      40, 40, R_IMM(1)
    R4_S_WAIT_LOADCNT    0
    G1250_ACCUM_8F32
    R4_S_CMP_EQ_U32      40, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sk_lp
.sk_done:

    ; Uniform wave-parity split matching 128-WG k_lamport_ar_8gpu_b128 BIT-exactly:
    ; old_wg = tgid * 8 + (tid >> 6) -> (old_wg & 1) == ((tid >> 6) & 1)
    ; Constant across every Wave32 -> zero wave divergence
    R4_V_LSHRREV_B32_E32 13, R_IMM(6), 0
    R4_V_READFIRSTLANE_B32 35, 13
    R4_S_XOR_B32         35, 35, 25
    R4_S_AND_B32         35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .owner_wg

    ; NON-OWNER WAVE
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_KMCNT      0

    G1250_PACK_2F32_TO_BF16_ND 4, 16, 17, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 5, 18, 19, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 6, 20, 21, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 7, 22, 23, 13, 14, 31, 32, 33, 34

    R4_V_ADD_NC_U32_E32  3, 22, 2
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 8, 0

    ; Hide NON-OWNER clr_slot (v[16:19] dead after Step 1 pack) behind DPX wait
    R4_V_MOV_B32_LIT     16, 0x80008000
    R4_V_MOV_B32_LIT     17, 0x80008000
    R4_V_MOV_B32_LIT     18, 0x80008000
    R4_V_MOV_B32_LIT     19, 0x80008000
    G1250_CLR_SLOT       25, 16

    G1250_SPIN_RECV_BF16 3, 16, 32, 34, 29

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .non_owner_bf16_out
    G1250_GLOBAL_STORE_B128_DEV 1, 24, 4, 0
    G1250_GLOBAL_STORE_B128_DEV 1, 28, 4, 16
    R4_S_BRANCH          .non_owner_clr
.non_owner_bf16_out:
    G1250_GLOBAL_STORE_B128_DEV 2, 8, 4, 0
.non_owner_clr:

    R4_S_WAIT_STORECNT   0
    R4_S_BRANCH          .ar_sig_and_exit

    ; OWNER WAVE
.owner_wg:
    R4_S_ADD_CO_U32      19, 25, R_IMM(2)
    R4_S_AND_B32         19, 19, R_IMM(7)
    R4_S_ADD_CO_U32      20, 25, R_IMM(4)
    R4_S_AND_B32         20, 20, R_IMM(7)
    R4_S_ADD_CO_U32      21, 25, R_IMM(6)
    R4_S_AND_B32         21, 21, R_IMM(7)

    G1250_LOAD_INBOX_PTR 10, 19, 36, 37
    G1250_LOAD_INBOX_PTR 12, 20, 36, 37
    G1250_LOAD_INBOX_PTR 14, 21, 36, 37

    R4_S_MUL_I32         23, 18, 28
    R4_S_ADD_CO_U32      23, 26, 23
    R4_V_ADD_NC_U32_E32  12, 23, 2

    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    G1250_SPIN_RECV_BF16 12, 16, 32, 34, 29
    G1250_ACCUM_8F32

    G1250_PACK_2F32_TO_BF16_ND 4, 16, 17, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 5, 18, 19, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 6, 20, 21, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 7, 22, 23, 13, 14, 31, 32, 33, 34

    R4_V_ADD_NC_U32_E32  3, 22, 2
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 10, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 12, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 14, 0

    ; Hide OWNER 4x clr_slot (v[44:47] disjoint) behind Step 2 XGMI RTT
    R4_V_MOV_B32_LIT     44, 0x80008000
    R4_V_MOV_B32_LIT     45, 0x80008000
    R4_V_MOV_B32_LIT     46, 0x80008000
    R4_V_MOV_B32_LIT     47, 0x80008000
    G1250_CLR_SLOT       18, 44
    G1250_CLR_SLOT       19, 44
    G1250_CLR_SLOT       20, 44
    G1250_CLR_SLOT       21, 44

    ; Parallel 3-peer poll on my_inbox at rotated slots p1, p2, p3 (1 RTT instead of 3)
    R4_S_MUL_I32         35, 19, 28
    R4_S_ADD_CO_U32      35, 26, 35
    R4_V_ADD_NC_U32_E32  32, 35, 2                  ; v32 = p1 recv off
    R4_S_MUL_I32         35, 20, 28
    R4_S_ADD_CO_U32      35, 26, 35
    R4_V_ADD_NC_U32_E32  33, 35, 2                  ; v33 = p2 recv off
    R4_S_MUL_I32         35, 21, 28
    R4_S_ADD_CO_U32      35, 26, 35
    R4_V_ADD_NC_U32_E32  34, 35, 2                  ; v34 = p3 recv off

.p123_spin:
    G1250_GLOBAL_LOAD_B128_SYS 8,  32, 16, 0        ; p1 -> v[8:11]
    G1250_GLOBAL_LOAD_B128_SYS 36, 33, 16, 0        ; p2 -> v[36:39]
    G1250_GLOBAL_LOAD_B128_SYS 40, 34, 16, 0        ; p3 -> v[40:43]
    R4_S_WAIT_LOADCNT    0

    ; Check all 12 BF16 dwords != 0x8000 sentinel
    %assign _r 0
    %rep 4
    R4_V_LSHLREV_B32_E32 24, R_IMM(16), (8 + _r)
    R4_V_CMP_EQ_U32_E32  34, 24
    R4_S_CBRANCH_VCCNZ   .p123_delay
    R4_V_AND_B32_E32     25, 32, (8 + _r)
    R4_V_CMP_EQ_U32_E32  34, 25
    R4_S_CBRANCH_VCCNZ   .p123_delay
    R4_V_LSHLREV_B32_E32 26, R_IMM(16), (36 + _r)
    R4_V_CMP_EQ_U32_E32  34, 26
    R4_S_CBRANCH_VCCNZ   .p123_delay
    R4_V_AND_B32_E32     27, 32, (36 + _r)
    R4_V_CMP_EQ_U32_E32  34, 27
    R4_S_CBRANCH_VCCNZ   .p123_delay
    R4_V_LSHLREV_B32_E32 28, R_IMM(16), (40 + _r)
    R4_V_CMP_EQ_U32_E32  34, 28
    R4_S_CBRANCH_VCCNZ   .p123_delay
    R4_V_AND_B32_E32     29, 32, (40 + _r)
    R4_V_CMP_EQ_U32_E32  34, 29
    R4_S_CBRANCH_VCCNZ   .p123_delay
    %assign _r _r + 1
    %endrep
    R4_S_BRANCH          .p123_got
.p123_delay:
    R4_S_NOP             3
    R4_S_SUB_CO_U32      29, 29, R_IMM(1)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .p123_spin
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.p123_got:
    ; Accumulate p1, then p2, then p3 in exact original order (100% bit-exact)
    %assign _r 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (24 + _r*2),     R_IMM(16), (8 + _r)
    R4_V_AND_B32_E32     (24 + _r*2 + 1), 32,        (8 + _r)
    %assign _r _r + 1
    %endrep
    G1250_ACCUM_8F32

    %assign _r 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (24 + _r*2),     R_IMM(16), (36 + _r)
    R4_V_AND_B32_E32     (24 + _r*2 + 1), 32,        (36 + _r)
    %assign _r _r + 1
    %endrep
    G1250_ACCUM_8F32

    %assign _r 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (24 + _r*2),     R_IMM(16), (40 + _r)
    R4_V_AND_B32_E32     (24 + _r*2 + 1), 32,        (40 + _r)
    %assign _r _r + 1
    %endrep
    G1250_ACCUM_8F32

    G1250_PACK_2F32_TO_BF16_ND 4, 16, 17, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 5, 18, 19, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 6, 20, 21, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 7, 22, 23, 13, 14, 31, 32, 33, 34

    R4_V_ADD_NC_U32_E32  3, 23, 2
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 8, 0

    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .owner_bf16_out
    G1250_GLOBAL_STORE_B128_DEV 1, 16, 4, 0
    G1250_GLOBAL_STORE_B128_DEV 1, 20, 4, 16
    R4_S_BRANCH          .owner_clr
.owner_bf16_out:
    G1250_GLOBAL_STORE_B128_DEV 2, 4, 4, 0
.owner_clr:

    R4_S_WAIT_STORECNT   0

.ar_sig_and_exit:
    ; Optional wave completion signal preloaded into s[50:51] (0 KMCNT stall)
    R4_S_OR_B32          6, 50, 51
    R4_S_CMP_EQ_U32      6, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ar_no_sig
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     0, R_IMM(0)
    R4_V_MOV_B32_E32     1, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 0, 1, 50
.ar_no_sig:
    R4_S_ENDPGM
