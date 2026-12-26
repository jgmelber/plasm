; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_moe_finalize_32wg_b8.asm
; Lever #3 — Single-Kernel 32-WG (4 WGs/token) Fused Post-Expert RMSNorm +
; Dynamic-B (B<=16) MoE Scatter-Accumulate (with optional dn_sk split-K) +
; Zero-Barrier 8-GPU WG-Parity 2-Level DPX+UALoE Lamport B64 BF16 AllReduce
; Target: 8x gfx1250, Wave32, 4 Dual-Die Packages
;
; Optimizations (exact 160B kernarg ABI & 100% bit-exact parity):
; 1. Early prefetch of w_norm_bf16 (v[56:57]) overlapped with prologue pointer math.
; 2. Preload all 5 inbox pointers (s[60:67] & s[48:49]) before Phase 0 -> ZERO
; S_LOAD_B64 / S_WAIT_KMCNT stall between Phase 0 and Phase 1-2!
; 3. Hide clr_ssq (all 32 expert slots, Wave 0 lanes 0..31) at .slot_done:
; , and
; issue OWNER clr_slot right at .ar_done: before out_f32/out_bf16 pack+store
; -> ZERO interference with XGMI Step 2 RTT and minimal epilogue wait!
; 4. Single final S_WAIT_STORECNT 0 before s_endpgm.
;
; Launch:
; block_x = 256 (8 Wave32s/WG)
; grid_x = B * 4 * 256 (e.g. 32 * 256 = 8192 at B=8, 64 * 256 = 16384 at B=16)
; lds_bytes = 32
; vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

; GFX1250 device-coherent L2 global load/store (3-XCC coherent, hits L2 instead of bypassing to HBM4/GMI!):
; dw1[21:20] = TH_DEFAULT (0), dw1[19:18] = SCOPE_DEV (2) -> 0x00080000
%define SSQ_DEV_MOD 0x00080000

%macro G1250_GLOBAL_STORE_B32_DEV 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (SSQ_DEV_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_SYS 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B64_SYS 4      ; vdst (2 regs), vaddr, saddr, offset
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64_SYS 4     ; vaddr, vdata (2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64 4         ; vaddr, vdata (2 regs), saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_PACK_2F32_TO_BF16_SANITIZED_RO 10
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %2
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %4, %7, %2
    R4_V_ADD_NC_U32_E32  %4, R_VSRC(%5), %4
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %4
    R4_V_CMP_NE_U32_E32  %9, %4
    R4_V_CNDMASK_B32_E32 %4, R_IMM(0), %4

    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %6, %7, %3
    R4_V_ADD_NC_U32_E32  %6, R_VSRC(%5), %6
    R4_V_AND_B32_E32     %6, %8, %6
    R4_V_CMP_NE_U32_E32  %10, %6
    R4_V_CNDMASK_B32_E32 %6, R_IMM(0), %6

    R4_V_OR_B32_E32      %1, R_VSRC(%4), %6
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

%macro G1250_SPIN_RECV_4BF16 2
%%spin_load:
    G1250_GLOBAL_LOAD_B64_SYS 16, %1, 48, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 (%2 + 0), R_IMM(16), 16
    R4_V_CMP_EQ_U32_E32  31, (%2 + 0)
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    R4_V_AND_B32_E32     (%2 + 1), 29,        16
    R4_V_CMP_EQ_U32_E32  31, (%2 + 1)
    R4_S_CBRANCH_VCCNZ   %%spin_delay

    R4_V_LSHLREV_B32_E32 (%2 + 2), R_IMM(16), 17
    R4_V_CMP_EQ_U32_E32  31, (%2 + 2)
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    R4_V_AND_B32_E32     (%2 + 3), 29,        17
    R4_V_CMP_EQ_U32_E32  31, (%2 + 3)
    R4_S_CBRANCH_VCCNZ   %%spin_delay
    R4_S_BRANCH          %%got

%%spin_delay:
    R4_S_NOP             7
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%spin_load
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%%got:
%endmacro

GFX1250_KERNEL_DESC 256, 160, 64, 64, 0, 0x80
times (256 - 64) db 0

    ; Decompose tgid = b * 4 + q: s2 = b (0..B-1), s3 = q (0..3)
    R4_S_LSHR_B32        2, S_TTMP9, R_IMM(2)       ; s2 = b = tgid >> 2
    R4_S_AND_B32         3, S_TTMP9, R_IMM(3)       ; s3 = q = tgid & 3

    ; Load first 80B + last 16B (+0x90..+0x9F) of kernargs:
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B128       20, 0, 64
    R4_S_LOAD_B128       56, 0, 0x90
    R4_S_WAIT_KMCNT      0

    ; Guard b < B
    R4_S_CMP_LT_U32      2, 18
    R4_S_CBRANCH_SCC1    .b_ok
    R4_S_ENDPGM
.b_ok:

    ; Record optional output non-null flags BEFORE advancing pointers
    R4_S_OR_B32          53, 4,  5                  ; s53 != 0 -> write out_f32
    R4_S_OR_B32          54, 14, 15                 ; s54 != 0 -> write out_bf16

    ; Compute WG-parity ownership: s46 = (q ^ my_rank) & 1 (0 = OWNER, 1 = NON-OWNER)
    R4_S_XOR_B32         46, 3, 21
    R4_S_AND_B32         46, 46, R_IMM(1)

    ; Extract bit 31 of num_slots (s19) -> s32 = bf16_in
    R4_S_LSHR_B32        32, 19, R_IMM(31)          ; s32 = bf16_in
    R4_S_MOV_B32_LIT     34, 0x7FFFFFFF             ; s34 = 0x7FFFFFFF
    R4_S_AND_B32         19, 19, 34                 ; s19 = actual_num_slots
    R4_S_MOV_B32_LIT     35, 0x80000000             ; s35 = ssq sentinel

    ; Extract optional dn_sk = (flags >> 8) & 0xFF into s24
    R4_S_LSHR_B32        24, 20, R_IMM(8)
    R4_S_MOV_B32_LIT     28, 0x000000FF
    R4_S_AND_B32         24, 24, 28                 ; s24 = dn_sk

    ; Compute strides & advance w_norm_bf16 FIRST so we can prefetch it immediately!
    R4_S_LSHL_B32        50, 16, R_IMM(1)           ; s50 = dim * 2 (8192)
    R4_S_LSHR_B32        28, 16, R_IMM(1)           ; s28 = dim / 2 (2048)
    R4_S_MUL_I32         47, 3,  28                 ; s47 = q * (dim / 2) = q_bf16_off
    R4_V_LSHLREV_B32_E32 11, R_IMM(3), 0            ; v11 = tid * 8

    R4_S_ADD_CO_U32      8,  8,  47
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)           ; s[8:9] = &w_norm_bf16[q*1024]
    R4_S_AND_B32         28, 20, R_IMM(2)           ; flags & WEIGHTLESS
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_w_prefetch
    R4_GLOBAL_LOAD_B64   56, 11, 8, 0               ; prefetch w_norm_bf16 -> v[56:57]
.skip_w_prefetch:

    ; Preload inbox pointers into s[60:67] & s[48:49] (overlaps Phase 0, NO extra wait!)
    R4_S_XOR_B32         40, 21, R_IMM(1)
    R4_S_ADD_CO_U32      41, 21, R_IMM(2)
    R4_S_AND_B32         41, 41, R_IMM(7)
    R4_S_ADD_CO_U32      42, 21, R_IMM(4)
    R4_S_AND_B32         42, 42, R_IMM(7)
    R4_S_ADD_CO_U32      43, 21, R_IMM(6)
    R4_S_AND_B32         43, 43, R_IMM(7)

    R4_S_MOV_B32_LIT     27, 0x50
    R4_S_ADD_CO_U32      44, 0, 27
    R4_S_ADD_CO_CI_U32   45, 1, R_IMM(0)

    R4_S_LSHL_B32        27, 40, R_IMM(3)
    R4_S_ADD_CO_U32      28, 44, 27
    R4_S_ADD_CO_CI_U32   29, 45, R_IMM(0)
    R4_S_LOAD_B64        60, 28, 0                  ; s[60:61] = inbox[twin]

    R4_S_LSHL_B32        27, 21, R_IMM(3)
    R4_S_ADD_CO_U32      28, 44, 27
    R4_S_ADD_CO_CI_U32   29, 45, R_IMM(0)
    R4_S_LOAD_B64        48, 28, 0                  ; s[48:49] = inbox[my_rank]

    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_remote_ptrs
    %assign _k 1
    %rep 3
    R4_S_LSHL_B32        27, (40 + _k), R_IMM(3)
    R4_S_ADD_CO_U32      28, 44, 27
    R4_S_ADD_CO_CI_U32   29, 45, R_IMM(0)
    R4_S_LOAD_B64        (60 + _k * 2), 28, 0
    %assign _k _k + 1
    %endrep
.skip_remote_ptrs:

    ; Advance out_f32 += b * (dim * 4) + q * dim
    R4_S_LSHL_B32        28, 16, R_IMM(2)           ; s28 = dim * 4
    R4_S_MUL_I32         27, 2,  28                 ; s27 = b * dim * 4
    R4_S_MUL_I32         29, 3,  16                 ; s29 = q * dim
    R4_S_ADD_CO_U32      27, 27, 29
    R4_S_ADD_CO_U32      4,  4,  27
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)           ; s[4:5] = &out_f32[b, q*1024]

    ; Advance out_bf16 += b * (dim * 2) + q * (dim / 2)
    R4_S_MUL_I32         27, 2,  50                 ; s27 = b * dim * 2
    R4_S_ADD_CO_U32      27, 27, 47                 ; s27 = b * dim * 2 + q * (dim / 2)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)           ; s[14:15] = &out_bf16[b, q*1024]

    ; Advance dn_base += b * dn_row_bytes + q * (dn_row_bytes >> 2)
    R4_S_SUB_CO_U32      28, R_IMM(2), 32           ; s28 = 2 (F32) or 1 (BF16)
    R4_S_LSHL_B32        28, 16, 28                 ; s28 = dn_row_bytes = dim * (4 or 2)
    R4_S_MUL_I32         25, 18, 28                 ; s25 = e_stride = B * dn_row_bytes
    R4_S_MUL_I32         33, 19, 25                 ; s33 = sk_stride = actual_num_slots * e_stride
    R4_S_MUL_I32         27, 2,  28                 ; s27 = b * dn_row_bytes
    R4_S_LSHR_B32        29, 28, R_IMM(2)           ; s29 = dn_q_bytes = dn_row_bytes / 4
    R4_S_MUL_I32         29, 3,  29                 ; s29 = q * dn_q_bytes
    R4_S_ADD_CO_U32      27, 27, 29
    R4_S_ADD_CO_U32      6,  6,  27
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)           ; s[6:7] = &dn_base[0, 0, b, q*1024]

    ; Advance w_table += b * 4
    R4_S_LSHL_B32        26, 18, R_IMM(2)           ; s26 = w_row_bytes = B * 4
    R4_S_LSHL_B32        27, 2,  R_IMM(2)           ; s27 = b * 4
    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)           ; s[12:13] = &w_table[0, b]

    ; Precompute s55 = b * 16, thread offsets, wave reduction helpers
    R4_S_LSHL_B32        55, 2,  R_IMM(4)           ; s55 = b * 16
    R4_S_MOV_B32_LIT     52, 0x04000000             ; s52 = spin-timeout guard (~1-2s)

    R4_V_LSHLREV_B32_E32 1,  R_IMM(4), 0            ; v1 = tid * 16
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0            ; v12 = wave_id (0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_AND_B32_E32     13, R_IMM(31), 0           ; v13 = lane (0..31)
    R4_V_CVT_F32_U32_E32 14, 16                     ; v14 = (float)dim
    R4_V_RCP_F32_E32     14, R_VSRC(14)             ; v14 = 1.0f / dim
    R4_V_MOV_B32_E32     15, R_IMM(0)               ; v15 = 0 (LDS load base)

    ; Zero 4 F32 accumulators v[32:35]
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_V_MOV_B32_E32     34, R_IMM(0)
    R4_V_MOV_B32_E32     35, R_IMM(0)

    ; ========================================================================
    ; Phase 0: Unpack prefetched post_expert_norm weights (v[16:19]) & fused norm+scatter
    ; ========================================================================
    R4_S_MOV_B32_LIT     31, 0xFFFF0000             ; s31 = BF16 hi-half mask
    R4_S_AND_B32         28, 20, R_IMM(2)           ; flags & WEIGHTLESS
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .load_w_bf16

    ; WEIGHTLESS: eff_w[0..3] = 1.0f
    R4_V_MOV_B32_E32     16, R_F1
    R4_V_MOV_B32_E32     17, R_F1
    R4_V_MOV_B32_E32     18, R_F1
    R4_V_MOV_B32_E32     19, R_F1
    R4_S_BRANCH          .w_ready

.load_w_bf16:
    ; Wait for prefetched w_norm_bf16 in v[56:57]
    R4_S_WAIT_LOADCNT    0

    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 56
    R4_V_AND_B32_E32     17, 31,        56
    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 57
    R4_V_AND_B32_E32     19, 31,        57

    ; If ZERO_CENTER (flags & 1): eff_w[j] += 1.0f
    R4_S_AND_B32         28, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .w_ready
    R4_V_ADD_F32_E32     16, R_F1, 16
    R4_V_ADD_F32_E32     17, R_F1, 17
    R4_V_ADD_F32_E32     18, R_F1, 18
    R4_V_ADD_F32_E32     19, R_F1, 19

.w_ready:
    ; Loop over slot = 0 .. actual_num_slots - 1
    ; Fast 4-slot skip: when slot + 4 <= actual_num_slots, load 4 active_ids at once via B128
    ; and skip all 4 slots in 1 step if all 4 have bit 31 set (-1)!
    R4_S_MOV_B32         27, R_IMM(0)               ; s27 = slot
.slot_lp:
    R4_S_CMP_LT_U32      27, 19
    R4_S_CBRANCH_SCC0    .slot_done

    R4_S_ADD_CO_U32      28, 27, R_IMM(4)
    R4_S_CMP_LT_U32      19, 28
    R4_S_CBRANCH_SCC1    .slot_single
    R4_S_LOAD_B128       72, 10, 0                  ; s[72:75] = active_ids[slot .. slot+3]
    R4_S_WAIT_KMCNT      0
    R4_S_AND_B32         28, 72, 73
    R4_S_AND_B32         29, 74, 75
    R4_S_AND_B32         28, 28, 29
    R4_S_LSHR_B32        28, 28, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_have_id0             ; at least 1 of the 4 is active; s72 is id[slot]!
    ; All 4 slots are inactive (-1): advance pointers by 4 slots in one shot!
    R4_S_ADD_CO_U32      10, 10, R_IMM(16)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        28, 26, R_IMM(2)           ; 4 * w_row_bytes
    R4_S_ADD_CO_U32      12, 12, 28
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        28, 25, R_IMM(2)           ; 4 * e_stride
    R4_S_ADD_CO_U32      6,  6,  28
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(4)
    R4_S_BRANCH          .slot_lp

.slot_single:
    ; Check active_ids[slot] >= 0 (skip w_table load when inactive!)
    R4_S_LOAD_B32        72, 10, 0
    R4_S_WAIT_KMCNT      0
.slot_have_id0:
    R4_S_LSHR_B32        28, 72, R_IMM(31)
    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC0    .slot_done

    ; Load routing weight w_table[slot, b]; skip if == 0.0f
    R4_S_LOAD_B32        29, 12, 0                  ; s29 = route_w (f32)
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_next

    ; Load slice 0 of dn[0, slot, b, q*1024 + tid*4 .. +3] into v[48:51]
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .load_dn_bf16

    R4_GLOBAL_LOAD_B128  48, 1, 6, 0                ; F32: 4 floats
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .dn_sk_check

.load_dn_bf16:
    R4_GLOBAL_LOAD_B64   2, 11, 6, 0                ; BF16: 4 bf16s -> 2 dwords
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 48, R_IMM(16), 2
    R4_V_AND_B32_E32     49, 31,        2
    R4_V_LSHLREV_B32_E32 50, R_IMM(16), 3
    R4_V_AND_B32_E32     51, 31,        3

.dn_sk_check:
    ; Optional fused dn_sk >= 2 split-K reduction over slices k = 1..dn_sk-1
    R4_S_CMP_GE_U32      24, R_IMM(2)
    R4_S_CBRANCH_SCC0    .dn_ready

    R4_S_MOV_B32         38, 6                      ; s[38:39] = temp dn slice ptr
    R4_S_MOV_B32         39, 7
    R4_S_SUB_CO_U32      37, 24, R_IMM(1)           ; s37 = dn_sk - 1
.dn_sk_lp:
    R4_S_ADD_CO_U32      38, 38, 33
    R4_S_ADD_CO_CI_U32   39, 39, R_IMM(0)           ; s[38:39] += sk_stride
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dn_sk_bf16

    R4_GLOBAL_LOAD_B128  52, 1, 38, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .dn_sk_add

.dn_sk_bf16:
    R4_GLOBAL_LOAD_B64   2, 11, 38, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 52, R_IMM(16), 2
    R4_V_AND_B32_E32     53, 31,        2
    R4_V_LSHLREV_B32_E32 54, R_IMM(16), 3
    R4_V_AND_B32_E32     55, 31,        3

.dn_sk_add:
    R4_V_ADD_F32_E32     48, R_VSRC(48), 52
    R4_V_ADD_F32_E32     49, R_VSRC(49), 53
    R4_V_ADD_F32_E32     50, R_VSRC(50), 54
    R4_V_ADD_F32_E32     51, R_VSRC(51), 55
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dn_sk_lp

.dn_ready:
    ; z[j] = eff_w[j] * dn[j]; sum_sq_local += z[j]^2
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq_local = 0.0f
    %assign _j 0
    %rep 4
    R4_V_MUL_F32_E32     (48 + _j), R_VSRC(16 + _j), (48 + _j)
    R4_V_FMAC_F32_E32    2, R_VSRC(48 + _j), (48 + _j)
    %assign _j _j + 1
    %endrep

    ; Reduce sum_sq_local across 8 Wave32s -> 32B LDS
    R4_WAVE32_SUM_F32    2, 40
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 13
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_DS_STORE_B32      12, 2, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    ; Thread 0 (Wave 0, Lane 0) reduces 8 waves & exchanges 4 floats via ssq_scratch:
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                ; tid == 0
    R4_S_AND_SAVEEXEC_B32 30, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_ssq_exch

    R4_DS_LOAD_B32       40, 15, 0
    R4_DS_LOAD_B32       41, 15, 4
    R4_DS_LOAD_B32       42, 15, 8
    R4_DS_LOAD_B32       43, 15, 12
    R4_DS_LOAD_B32       44, 15, 16
    R4_DS_LOAD_B32       45, 15, 20
    R4_DS_LOAD_B32       46, 15, 24
    R4_DS_LOAD_B32       47, 15, 28
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     40, R_VSRC(40), 41
    R4_V_ADD_F32_E32     42, R_VSRC(42), 43
    R4_V_ADD_F32_E32     44, R_VSRC(44), 45
    R4_V_ADD_F32_E32     46, R_VSRC(46), 47
    R4_V_ADD_F32_E32     40, R_VSRC(40), 42
    R4_V_ADD_F32_E32     44, R_VSRC(44), 46
    R4_V_ADD_F32_E32     40, R_VSRC(40), 44         ; v40 = sum_sq_local
    R4_V_AND_B32_E32     40, 34, 40                 ; clear sign bit -> never 0x80000000

    ; Compute ssq_scratch offsets for (slot, b, q)
    R4_S_LSHL_B32        28, 27, R_IMM(8)           ; s28 = slot * 256
    R4_S_ADD_CO_U32      28, 28, 55                 ; s28 = slot * 256 + b * 16
    R4_S_ADD_CO_U32      28, 58, 28                 ; s28 = cur_ssq_off + (slot*16 + b)*16
    R4_V_MOV_B32_E32     7,  28                     ; v7 = B128_SYS read base
    R4_S_LSHL_B32        36, 3,  R_IMM(2)           ; s36 = q * 4
    R4_S_ADD_CO_U32      28, 28, 36                 ; s28 = cur_ssq_off + (slot*16 + b)*16 + q*4
    R4_V_MOV_B32_E32     6,  28                     ; v6 = B32_SYS publish addr

    G1250_GLOBAL_STORE_B32_DEV 6, 40, 56, 0

.ssq_spin:
    G1250_GLOBAL_LOAD_B128_DEV 20, 7, 56, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_EQ_U32_E32  35, 20
    R4_S_CBRANCH_VCCNZ   .ssq_delay
    R4_V_CMP_EQ_U32_E32  35, 21
    R4_S_CBRANCH_VCCNZ   .ssq_delay
    R4_V_CMP_EQ_U32_E32  35, 22
    R4_S_CBRANCH_VCCNZ   .ssq_delay
    R4_V_CMP_EQ_U32_E32  35, 23
    R4_S_CBRANCH_VCCNZ   .ssq_delay
    R4_S_BRANCH          .ssq_got

.ssq_delay:
    R4_S_NOP             7
    R4_S_SUB_CO_U32      52, 52, R_IMM(1)
    R4_S_CMP_EQ_U32      52, R_IMM(0)
    R4_S_CBRANCH_SCC0    .ssq_spin
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_S_BRANCH          .ssq_bcast

.ssq_got:
    R4_V_ADD_F32_E32     20, R_VSRC(20), 21
    R4_V_ADD_F32_E32     22, R_VSRC(22), 23
    R4_V_ADD_F32_E32     20, R_VSRC(20), 22         ; v20 = total sum_sq across q=0..3

.ssq_bcast:
    R4_DS_STORE_B32      15, 20, 32
    R4_S_WAIT_DSCNT      0

.skip_ssq_exch:
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_BARRIER

    ; All 256 threads load total sum_sq from LDS[0]
    R4_DS_LOAD_B32       2, 15, 32
    R4_S_WAIT_DSCNT      0

    ; inv_rms = rsqrt(sum_sq / dim + eps); scale = route_w * inv_rms
    R4_V_FMA_F32         2, R_VSRC(2), R_VSRC(14), 17
    R4_V_RSQ_F32_E32     2, R_VSRC(2)
    R4_V_MUL_F32_E32     2, 29, 2                   ; v2 = route_w * inv_rms

    ; acc[0..3] += scale * z[0..3]
    R4_V_FMAC_F32_E32    32, R_VSRC(2), 48
    R4_V_FMAC_F32_E32    33, R_VSRC(2), 49
    R4_V_FMAC_F32_E32    34, R_VSRC(2), 50
    R4_V_FMAC_F32_E32    35, R_VSRC(2), 51

.slot_next:
    R4_S_ADD_CO_U32      10, 10, R_IMM(4)
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      27, 27, R_IMM(1)
    R4_S_BRANCH          .slot_lp

.slot_done:
    ; ========================================================================
    ; Phase 1-2: 32-WG WG-Parity 2-Level DPX+UALoE Lamport B64 AllReduce (dim=4096)
    ; Inbox ptrs s[60:67] & s[48:49] ALREADY loaded before Phase 0!
    ; ========================================================================
    R4_S_MUL_I32         51, 18, 50                 ; s51 = msg_bytes = B * dim * 2
    R4_S_MUL_I32         24, 2,  50                 ; s24 = b * dim * 2
    R4_S_ADD_CO_U32      24, 24, 47                 ; s24 = b * dim * 2 + q * (dim / 2)
    R4_V_ADD_NC_U32_E32  10, 24, 11                 ; v10 = bf16_msg_off

    R4_S_MUL_I32         25, 21, 51                 ; s25 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      25, 22, 25                 ; s25 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  3,  25, 10                 ; v3 = push_byte_off

    R4_S_MOV_B32_LIT     28, 0x00007FFF             ; s28 = RNE rounding bias
    R4_S_MOV_B32_LIT     29, 0xFFFF0000             ; s29 = hi16 mask
    R4_S_MOV_B32_LIT     30, 0x00008000             ; s30 = lo16 -0.0 sentinel
    R4_S_MOV_B32_LIT     31, 0x80000000             ; s31 = hi16 -0.0 / ssq sentinel
    R4_S_MOV_B32_LIT     52, 0x04000000             ; s52 = spin-timeout guard (~1-2s)

    ; Branch on WG-parity ownership (uniform scalar branch -> ZERO divergence!)
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ar_owner

    ; --- NON-OWNER WG ---
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 4, 32, 33, 2, 6, 7, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 5, 34, 35, 2, 6, 7, 28, 29, 30, 31

    ; Step 1: Push local 4 BF16s -> inbox[twin][slot=my_rank]
    G1250_GLOBAL_STORE_B64_SYS 3, 4, 60, 0

    ; Hide NON-OWNER clr_slot (1x B64_SYS) + clr_ssq (32 slots) behind Step 2+3 wait!
    R4_V_MOV_B32_LIT     24, 0x80008000
    R4_V_MOV_B32_LIT     25, 0x80008000
    R4_S_MUL_I32         24, 21, 51
    R4_S_ADD_CO_U32      24, 23, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B64_SYS 9, 24, 48, 0

    R4_S_LSHL_B32        24, 3,  R_IMM(2)
    R4_S_ADD_CO_U32      24, 55, 24
    R4_S_ADD_CO_U32      24, 59, 24
    R4_V_LSHLREV_B32_E32 27, R_IMM(8), 0
    R4_V_ADD_NC_U32_E32  27, 24, 27
    R4_V_MOV_B32_E32     26, 31
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .no_skip_ssq_clr
    G1250_GLOBAL_STORE_B32_DEV 27, 26, 56, 0
.no_skip_ssq_clr:
    R4_S_MOV_B32         S_EXEC_LO, 25

    ; Step 3: Spin-wait on inbox[my_rank][slot=my_rank] (v3) for twin's final 8-GPU sum
    G1250_SPIN_RECV_4BF16 3, 32
    R4_S_BRANCH          .ar_done_no

    ; --- OWNER WG (Step 1 DPX recv -> Step 2 4-pkg UALoE -> Step 3 DPX bcast) ---
.ar_owner:
    ; Step 1: Spin-wait on inbox[my_rank][slot=twin] and accumulate local + twin in F32
    R4_S_MUL_I32         24, 40, 51
    R4_S_ADD_CO_U32      24, 22, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = twin slot off
    G1250_SPIN_RECV_4BF16 9, 48
    R4_V_ADD_F32_E32     32, R_VSRC(32), 48
    R4_V_ADD_F32_E32     33, R_VSRC(33), 49
    R4_V_ADD_F32_E32     34, R_VSRC(34), 50
    R4_V_ADD_F32_E32     35, R_VSRC(35), 51

    ; Step 2: Pack intra-package sum -> v[12:13] (disjoint from Step 3 v[4:5]) & push p1, p2, p3
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 12, 32, 33, 2, 6, 7, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 13, 34, 35, 2, 6, 7, 28, 29, 30, 31

    G1250_GLOBAL_STORE_B64_SYS 3, 12, 62, 0         ; inbox[p1][slot=my_rank]
    G1250_GLOBAL_STORE_B64_SYS 3, 12, 64, 0         ; inbox[p2][slot=my_rank]
    G1250_GLOBAL_STORE_B64_SYS 3, 12, 66, 0         ; inbox[p3][slot=my_rank]

    ; OPT: Hide OWNER clr_slot (4x B64_SYS) + clr_ssq (32 slots) behind Step 2 XGMI RTT!
    R4_V_MOV_B32_LIT     24, 0x80008000
    R4_V_MOV_B32_LIT     25, 0x80008000
    %assign _s 40
    %rep 4
    R4_S_MUL_I32         24, _s, 51
    R4_S_ADD_CO_U32      24, 23, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10
    G1250_GLOBAL_STORE_B64_SYS 9, 24, 48, 0
    %assign _s _s + 1
    %endrep

    R4_S_LSHL_B32        24, 3,  R_IMM(2)
    R4_S_ADD_CO_U32      24, 55, 24
    R4_S_ADD_CO_U32      24, 59, 24
    R4_V_LSHLREV_B32_E32 27, R_IMM(8), 0
    R4_V_ADD_NC_U32_E32  27, 24, 27
    R4_V_MOV_B32_E32     26, 31
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ow_skip_ssq_clr
    G1250_GLOBAL_STORE_B32_DEV 27, 26, 56, 0
.ow_skip_ssq_clr:
    R4_S_MOV_B32         S_EXEC_LO, 25

    ; Spin-wait on inbox[my_rank] at rotated slots p1, p2, p3 and accumulate in F32
    R4_S_MOV_B32         26, 41                     ; s26 = peer_rank = p1
    R4_S_MOV_B32         25, R_IMM(3)               ; s25 = 3 same-parity peers
.s2_peer_lp:
    R4_S_MUL_I32         24, 26, 51
    R4_S_ADD_CO_U32      24, 22, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = cur_slot + peer * msg_bytes + bf16_msg_off
    G1250_SPIN_RECV_4BF16 9, 48
    R4_V_ADD_F32_E32     32, R_VSRC(32), 48
    R4_V_ADD_F32_E32     33, R_VSRC(33), 49
    R4_V_ADD_F32_E32     34, R_VSRC(34), 50
    R4_V_ADD_F32_E32     35, R_VSRC(35), 51

    R4_S_ADD_CO_U32      26, 26, R_IMM(2)
    R4_S_AND_B32         26, 26, R_IMM(7)
    R4_S_SUB_CO_U32      25, 25, R_IMM(1)
    R4_S_CMP_EQ_U32      25, R_IMM(0)
    R4_S_CBRANCH_SCC0    .s2_peer_lp

    ; Step 3: Pack final 8-GPU sum -> v[4:5] and DPX broadcast to inbox[twin][slot=twin]
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 4, 32, 33, 2, 6, 7, 28, 29, 30, 31
    G1250_PACK_2F32_TO_BF16_SANITIZED_RO 5, 34, 35, 2, 6, 7, 28, 29, 30, 31

    R4_S_MUL_I32         24, 40, 51
    R4_S_ADD_CO_U32      24, 22, 24
    R4_V_ADD_NC_U32_E32  9,  24, 10                 ; v9 = twin slot off
    G1250_GLOBAL_STORE_B64_SYS 9, 4, 60, 0          ; inbox[twin][slot=twin] = final_bf16

.ar_done_no:
    ; ========================================================================
    ; Phase 3: Write optional out_f32 + optional out_bf16
    ; ========================================================================
    R4_S_CMP_EQ_U32      53, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_f32
    G1250_GLOBAL_STORE_B128 1, 32, 4, 0             ; out_f32[b, q*1024 + tid*4 + 0..3]
.skip_f32:

    R4_S_CMP_EQ_U32      54, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_bf16
    G1250_PACK_2F32_TO_BF16_RO 48, 32, 33, 2, 6, 7, 28, 29
    G1250_PACK_2F32_TO_BF16_RO 49, 34, 35, 2, 6, 7, 28, 29
    G1250_GLOBAL_STORE_B64 11, 48, 14, 0            ; out_bf16[b, q*1024 + tid*4 + 0..3]
.skip_bf16:

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
