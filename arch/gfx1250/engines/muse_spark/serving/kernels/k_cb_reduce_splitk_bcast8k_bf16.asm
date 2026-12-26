; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_reduce_splitk_bcast8k_bf16.asm
; Fused Split-K Reduction (F32[split_k, M, 8192] -> BF16) + Local Write +
; Direct 1-Hop 4-GPU Lamport 8K Broadcast Push (B128_SYS, ZERO Barriers!)
;
; Eliminates separate k_cb_reduce_splitk + k_cb_lamp_bcast8k_bf16 launches
; on small-M o_proj and DFlash2 o_proj/down_proj (M <= 64).
;
; Kernarg (112B):
; +0x00..+0x3F: u64 rs_inbox[0..7]
; +0x40: u64 local_out (bf16[M, 8192] on my_rank, e.g. cb_p2p_a)
; +0x48: u64 partials_ptr (f32[split_k, M, 8192])
; +0x50: u32 M (1..64)
; +0x54: u32 split_k (2..16)
; +0x58: u32 my_rank (0..3)
; +0x5C: u32 rs_slot_off (slot << 26)
; +0x60..+0x6F: u64 _pad[2]
;
; Launch: block_x = 64, grid_x = (M * 16) * 64, lds_bytes = 0, vgprs = 24
; Each WG = 1 (m, c) chunk of 512 elems (64 threads x 8 elems/thread = 1 B128 BF16)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000
%define DEV_SCOPE_MOD 0x00080000

%macro G1250_GLOBAL_STORE_B128_DEV 4 ; vaddr, vdata, saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (DEV_SCOPE_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4 ; vaddr, vdata, saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi (scratch v20, v21; s28=0x7FFF, s29=0xFFFF0000)
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%2)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  21, 28, (%2)
    R4_V_ADD_NC_U32_E32  21, R_VSRC(20), 21
    R4_V_LSHRREV_B32_E32 21, R_IMM(16), 21
    R4_V_LSHRREV_B32_E32 20, R_IMM(16), (%3)
    R4_V_AND_B32_E32     20, R_IMM(1), 20
    R4_V_ADD_NC_U32_E32  (%1), 28, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(20), (%1)
    R4_V_AND_B32_E32     (%1), 29, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 21
%endmacro

%macro SANITIZE_B128_BF16 1 ; vbase (s28=0x0000FFFF, s29=0xFFFF0000, s30=0x00008000, s31=0x80000000)
    %assign _d 0
    %rep 4
    R4_V_AND_B32_E32     20, 28, ((%1) + _d)
    R4_V_CMP_NE_U32_E32  30, 20
    R4_V_CNDMASK_B32_E32 20, R_IMM(0), 20
    R4_V_AND_B32_E32     21, 29, ((%1) + _d)
    R4_V_CMP_NE_U32_E32  31, 21
    R4_V_CNDMASK_B32_E32 21, R_IMM(0), 21
    R4_V_OR_B32_E32      ((%1) + _d), R_VSRC(20), 21
    %assign _d _d + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 112, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = (m << 4) | c
    R4_S_LOAD_B128       16, 0, 64                  ; s[16:17]=local_out, s[18:19]=partials
    R4_S_LOAD_B128       20, 0, 80                  ; s20=M, s21=split_k, s22=my_rank, s23=rs_slot_off
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        24, 2, R_IMM(4)            ; s24 = m (0..M-1)
    R4_S_AND_B32         25, 2, R_IMM(15)           ; s25 = c (0..15)
    R4_S_CMP_LT_U32      24, 20
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Compute 3 bijective remote peer ranks in s[56:58]
    R4_S_XOR_B32         56, 22, R_IMM(1)
    R4_S_ADD_CO_U32      57, 22, R_IMM(2)
    R4_S_AND_B32         57, 57, R_IMM(3)
    R4_S_ADD_CO_U32      58, 56, R_IMM(2)
    R4_S_AND_B32         58, 58, R_IMM(3)

    ; Async load all 3 remote rs_inbox pointers into s[32:37]
    %assign _k 0
    %rep 3
    R4_S_LSHL_B32        46, (56 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      48, 0, 46
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        (32 + _k * 2), 48, 0
    %assign _k _k + 1
    %endrep

    ; F32 chunk offset = (m << 15) + (c << 11) -> s44; slice_stride = M << 15 -> s45
    R4_S_LSHL_B32        44, 24, R_IMM(15)
    R4_S_LSHL_B32        46, 25, R_IMM(11)
    R4_S_ADD_CO_U32      44, 44, 46
    R4_S_LSHL_B32        45, 20, R_IMM(15)          ; slice_stride_f32 = M * 8192 * 4

    ; Advance partials += f32_chunk_off
    R4_S_ADD_CO_U32      18, 18, 44
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)

    ; Thread offsets: F32 v1 = tid * 32 (8 F32s = 2x B128); BF16 v2 = tid * 16 (8 BF16s = 1x B128)
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0

    ; Load slice 0 -> acc v[12:19]
    R4_GLOBAL_LOAD_B128  12, 1, 18, 0
    R4_GLOBAL_LOAD_B128  16, 1, 18, 16
    R4_S_ADD_CO_U32      18, 18, 45
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_MOV_B32         26, R_IMM(1)
    R4_S_WAIT_LOADCNT    0

.sk_lp:
    R4_S_CMP_LT_U32      26, 21
    R4_S_CBRANCH_SCC0    .sk_done
    R4_GLOBAL_LOAD_B128  4, 1, 18, 0
    R4_GLOBAL_LOAD_B128  8, 1, 18, 16
    R4_S_ADD_CO_U32      18, 18, 45
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     12, R_VSRC(12), 4
    R4_V_ADD_F32_E32     13, R_VSRC(13), 5
    R4_V_ADD_F32_E32     14, R_VSRC(14), 6
    R4_V_ADD_F32_E32     15, R_VSRC(15), 7
    R4_V_ADD_F32_E32     16, R_VSRC(16), 8
    R4_V_ADD_F32_E32     17, R_VSRC(17), 9
    R4_V_ADD_F32_E32     18, R_VSRC(18), 10
    R4_V_ADD_F32_E32     19, R_VSRC(19), 11
    R4_S_ADD_CO_U32      26, 26, R_IMM(1)
    R4_S_BRANCH          .sk_lp
.sk_done:

    ; Pack 8 F32 (v[12:19]) -> 4 dwords BF16 (v[4:7]) with RNE
    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    PACK_2F32_BF16       4, 12, 13
    PACK_2F32_BF16       5, 14, 15
    PACK_2F32_BF16       6, 16, 17
    PACK_2F32_BF16       7, 18, 19

    ; BF16 chunk offset = (m << 14) + (c << 10) -> s46
    R4_S_LSHL_B32        46, 24, R_IMM(14)
    R4_S_LSHL_B32        47, 25, R_IMM(10)
    R4_S_ADD_CO_U32      46, 46, 47

    ; Advance local_out += bf16_chunk_off and write local B128 with SCOPE_DEV
    ; (required because caller launches with kfd_mgpu_enqueue_norel / release=NONE!)
    R4_S_ADD_CO_U32      16, 16, 46
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    G1250_GLOBAL_STORE_B128_DEV 2, 4, 16, 0

    ; dst_base_off = rs_slot_off + (my_rank << 24) + bf16_chunk_off -> s50
    R4_S_LSHL_B32        50, 22, R_IMM(24)
    R4_S_ADD_CO_U32      50, 50, 23
    R4_S_ADD_CO_U32      50, 50, 46
    R4_V_ADD_NC_U32_E32  3, 50, 2                   ; v3 = dst_off

    ; Sanitize -0.0 -> +0.0 ONCE and fire all 3 remote P2P stores in parallel!
    R4_S_MOV_B32_LIT     28, 0x0000FFFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_S_MOV_B32_LIT     30, 0x00008000
    R4_S_MOV_B32_LIT     31, 0x80000000
    R4_S_WAIT_KMCNT      0

    SANITIZE_B128_BF16   4
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 32, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 34, 0
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 36, 0

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
