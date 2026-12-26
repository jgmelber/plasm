; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ar_8gpu_bf16.asm
; Zero-Barrier 8-GPU Lamport Data-as-Flag Push-Memory AllReduce (BF16 Wire)
; Target: gfx1250, Wave32
;
; Protocol (3-slot Lamport inbox ring per GPU, ZERO k_xgmi_barrier_8gpu!):
; Each GPU r = 0..7 owns a 3-slot inbox ring of size 3 * 8 * (N * 2) bytes
; in XGMI P2P VRAM (kfd_mgpu_alloc_vram_p2p), pre-initialized to SENT2 =
; 0x80008000 (two BF16 -0.0 sentinels per dword).
; 1. Push phase:
; Each thread loads 2 local F32 partials (lo, hi), converts both to
; RNE BF16, sanitizes -0.0 (0x8000 -> 0x0000) branchlessly on each
; 16-bit half, packs into 1 dword, and pushes directly into ALL 8 peer
; inboxes at:
; inbox_p[dst_r] + cur_slot_bytes + my_rank * (N * 2) + off
; using GLOBAL_STORE_B32 with th:TH_STORE_BYPASS scope:SCOPE_SYS.
; 2. Spin-Wait + Reduce phase:
; Each thread polls its OWN local inbox (inbox_p[my_rank]) for all 8
; source ranks src_r = 0..7 using GLOBAL_LOAD_B32 with
; th:TH_LOAD_BYPASS scope:SCOPE_SYS, spinning with s_nop 15 until
; neither 16-bit half equals 0x8000, unpacks BF16 -> F32, and sums.
; 3. Output + Clean (c + 2) % 3 slot:
; Writes the 2 reduced F32 values to out_f32, resets its OWN local
; inbox's clr_slot ((c + 2) % 3) for all 8 ranks back to 0x80008000
; (th:TH_STORE_BYPASS scope:SCOPE_SYS), and waits for storecnt 0.
;
; Kernarg (96B):
; +0x00: u64 out_f32 (f32[N])
; +0x08: u64 in_local_f32 (f32[N])
; +0x10: u64 inbox_p0 (GPU 0 3-slot Lamport inbox base)
; +0x18: u64 inbox_p1 (GPU 1 3-slot Lamport inbox base)
; +0x20: u64 inbox_p2 (GPU 2 3-slot Lamport inbox base)
; +0x28: u64 inbox_p3 (GPU 3 3-slot Lamport inbox base)
; +0x30: u64 inbox_p4 (GPU 4 3-slot Lamport inbox base)
; +0x38: u64 inbox_p5 (GPU 5 3-slot Lamport inbox base)
; +0x40: u64 inbox_p6 (GPU 6 3-slot Lamport inbox base)
; +0x48: u64 inbox_p7 (GPU 7 3-slot Lamport inbox base)
; +0x50: u32 N (multiple of 128, e.g. 65536 for B=8, dim=8192)
; +0x54: u32 my_rank (0..7)
; +0x58: u32 cur_slot_bytes ((call_idx % 3) * 8 * (N * 2))
; +0x5C: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (N * 2))
;
; Launch: block_x = 64, grid_x = (N / 128) * 64, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; GFX1250 coherent system-bypass global load/store (verified via llvm-mc --mcpu=gfx1250):
; dw1[21:20] = TH_BYPASS (3), dw1[19:18] = SCOPE_SYS (3) -> 0x003C0000
%macro G1250_GLOBAL_LOAD_B32_SYS 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (0x003C0000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_SYS 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (0x003C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    ; Load all 96B kernargs:
    ; s[4:5]=out_f32, s[6:7]=in_local_f32, s[8:9]=p0, s[10:11]=p1
    ; s[12:13]=p2, s[14:15]=p3, s[16:17]=p4, s[18:19]=p5
    ; s[20:21]=p6, s[22:23]=p7, s24=N, s25=my_rank, s26=cur_slot_bytes, s27=clr_slot_bytes
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tgid * 128 < N
    R4_S_LSHL_B32        35, 2, R_IMM(7)            ; s35 = tgid * 128
    R4_S_CMP_LT_U32      35, 24
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Select own local inbox pointer: s[28:29] = *(u64 *)(kernarg + 16 + my_rank * 8)
    R4_S_LSHL_B32        35, 25, R_IMM(3)           ; s35 = my_rank * 8
    R4_S_ADD_CO_U32      35, 35, R_IMM(16)          ; s35 = 16 + my_rank * 8
    R4_S_ADD_CO_U32      36, 0, 35                  ; s36 = kernarg_lo + off
    R4_S_ADD_CO_CI_U32   37, 1, R_IMM(0)            ; s37 = kernarg_hi + carry
    R4_S_LOAD_B64        28, 36, 0                  ; s[28:29] = inbox_p[my_rank]

    ; Per-thread F32 byte offset: (tgid * 64 + tid) * 8 = (tgid << 9) + (tid << 3)
    R4_S_LSHL_B32        38, 2, R_IMM(9)            ; s38 = tgid * 512
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = tid * 8
    R4_V_ADD_NC_U32_E32  1, 38, 1                   ; v1 = f32_byte_off

    ; Load 2 local F32 partials (lo, hi) into v[4:5]
    R4_GLOBAL_LOAD_B64   4, 1, 6, 0                 ; v4 = lo_f32, v5 = hi_f32

    ; Per-thread BF16 byte offset: (tgid * 64 + tid) * 4 = (tgid << 8) + (tid << 2)
    R4_S_LSHL_B32        39, 2, R_IMM(8)            ; s39 = tgid * 256
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = tid * 4
    R4_V_ADD_NC_U32_E32  2, 39, 2                   ; v2 = bf16_byte_off

    ; Push offset into every peer inbox: cur_slot_bytes + my_rank * msg_bytes + bf16_byte_off
    R4_S_LSHL_B32        30, 24, R_IMM(1)           ; s30 = msg_bytes = N * 2
    R4_S_MUL_I32         35, 25, 30                 ; s35 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      35, 26, 35                 ; s35 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  3, 35, 2                   ; v3 = push_byte_off

    ; Constants for RNE BF16 conversion, -0.0 sanitization, and sentinel checks
    R4_S_MOV_B32_LIT     31, 0x00007FFF             ; s31 = RNE rounding bias
    R4_S_MOV_B32_LIT     32, 0xFFFF0000             ; s32 = hi16 mask
    R4_S_MOV_B32_LIT     33, 0x00008000             ; s33 = lo16 -0.0 sentinel
    R4_S_MOV_B32_LIT     34, 0x80000000             ; s34 = hi16 -0.0 sentinel
    R4_S_WAIT_LOADCNT    0

    ; ------------------------------------------------------------------------
    ; Phase 1: RNE F32 -> BF16, branchless -0.0 sanitize, push to ALL 8 peers
    ; ------------------------------------------------------------------------
    ; lo: RNE -> bits [15:0], sanitize 0x00008000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 6, R_IMM(16), 4            ; v6 = lo >> 16
    R4_V_AND_B32_E32     6, R_IMM(1), 6             ; v6 = (lo >> 16) & 1
    R4_V_ADD_NC_U32_E32  4, 31, 4                   ; v4 = lo + 0x7FFF
    R4_V_ADD_NC_U32_E32  4, R_VSRC(6), 4            ; v4 += ((lo >> 16) & 1)
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 4            ; v4 = bf16_lo (zero-extended)
    R4_V_CMP_NE_U32_E32  33, 4                      ; vcc = (0x00008000 != bf16_lo)
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4             ; if bf16_lo == 0x8000 -> 0x0000

    ; hi: RNE -> bits [31:16], sanitize 0x80000000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 7, R_IMM(16), 5            ; v7 = hi >> 16
    R4_V_AND_B32_E32     7, R_IMM(1), 7             ; v7 = (hi >> 16) & 1
    R4_V_ADD_NC_U32_E32  5, 31, 5                   ; v5 = hi + 0x7FFF
    R4_V_ADD_NC_U32_E32  5, R_VSRC(7), 5            ; v5 += ((hi >> 16) & 1)
    R4_V_AND_B32_E32     5, 32, 5                   ; v5 = bf16_hi << 16
    R4_V_CMP_NE_U32_E32  34, 5                      ; vcc = (0x80000000 != (bf16_hi << 16))
    R4_V_CNDMASK_B32_E32 5, R_IMM(0), 5             ; if bf16_hi == 0x8000 -> 0x0000

    ; Pack (bf16_hi << 16) | bf16_lo
    R4_V_OR_B32_E32      4, R_VSRC(4), 5            ; v4 = packed non-sentinel BF16 pair

    ; Push directly into all 8 peer inboxes (bypass + SCOPE_SYS)
    G1250_GLOBAL_STORE_B32_SYS 3, 4, 8, 0           ; inbox_p0
    G1250_GLOBAL_STORE_B32_SYS 3, 4, 10, 0          ; inbox_p1
    G1250_GLOBAL_STORE_B32_SYS 3, 4, 12, 0          ; inbox_p2
    G1250_GLOBAL_STORE_B32_SYS 3, 4, 14, 0          ; inbox_p3
    G1250_GLOBAL_STORE_B32_SYS 3, 4, 16, 0          ; inbox_p4
    G1250_GLOBAL_STORE_B32_SYS 3, 4, 18, 0          ; inbox_p5
    G1250_GLOBAL_STORE_B32_SYS 3, 4, 20, 0          ; inbox_p6
    G1250_GLOBAL_STORE_B32_SYS 3, 4, 22, 0          ; inbox_p7

    ; ------------------------------------------------------------------------
    ; Phase 2: Spin-wait on OWN local inbox for src_r = 0..7 and F32-reduce
    ; ------------------------------------------------------------------------
    R4_S_WAIT_KMCNT      0                          ; ensure s[28:29] = my_inbox is valid
    R4_V_ADD_NC_U32_E32  9, 26, 2                   ; v9 = cur_slot_bytes + bf16_byte_off
    R4_V_MOV_B32_E32     10, R_IMM(0)               ; v10 = acc_lo = 0.0f
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = acc_hi = 0.0f
    R4_S_MOV_B32         35, R_IMM(8)               ; s35 = 8 ranks

.rank_lp:
.spin_load:
    G1250_GLOBAL_LOAD_B32_SYS 6, 9, 28, 0           ; v6 = my_inbox[v9] (bypass + SYS)
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 6            ; v7 = lo_f32 (bf16_lo << 16)
    R4_V_CMP_EQ_U32_E32  34, 7                      ; vcc = (0x80000000 == lo_f32)
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     8, 32, 6                   ; v8 = hi_f32 (bf16_hi << 16)
    R4_V_CMP_EQ_U32_E32  34, 8                      ; vcc = (0x80000000 == hi_f32)
    R4_S_CBRANCH_VCCZ    .got_rank
.spin_delay:
    R4_S_NOP             15
    R4_S_BRANCH          .spin_load
.got_rank:
    R4_V_ADD_F32_E32     10, R_VSRC(10), 7          ; acc_lo += lo_f32
    R4_V_ADD_F32_E32     11, R_VSRC(11), 8          ; acc_hi += hi_f32
    R4_V_ADD_NC_U32_E32  9, 30, 9                   ; v9 += msg_bytes
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rank_lp

    ; ------------------------------------------------------------------------
    ; Phase 3: Write reduced F32 output + reset (c + 2) % 3 slot to SENT2
    ; ------------------------------------------------------------------------
    R4_GLOBAL_STORE_B32  1, 10, 4, 0                ; out_f32[elem_lo] = acc_lo
    R4_GLOBAL_STORE_B32  1, 11, 4, 4                ; out_f32[elem_hi] = acc_hi

    R4_V_ADD_NC_U32_E32  12, 27, 2                  ; v12 = clr_slot_bytes + bf16_byte_off
    R4_V_MOV_B32_LIT     13, 0x80008000             ; v13 = SENT2 (-0.0, -0.0)
    R4_S_MOV_B32         35, R_IMM(8)               ; s35 = 8 ranks to clear
.clr_lp:
    G1250_GLOBAL_STORE_B32_SYS 12, 13, 28, 0        ; my_inbox[clr_slot + r*msg_bytes + off] = SENT2
    R4_V_ADD_NC_U32_E32  12, 30, 12                 ; v12 += msg_bytes
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .clr_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
