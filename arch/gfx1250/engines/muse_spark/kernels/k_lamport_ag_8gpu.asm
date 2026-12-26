; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ag_8gpu.asm
; Zero-Barrier 8-GPU Lamport Data-as-Flag Push-Memory AllGather (BF16 Wire)
; Target: gfx1250, Wave32
;
; Protocol (3-slot Lamport inbox ring per GPU, ZERO k_xgmi_barrier_8gpu!):
; Each GPU r = 0..7 owns a 3-slot inbox ring of size 3 * 8 * (B*slice_dim*2)
; bytes in XGMI P2P VRAM (kfd_mgpu_alloc_vram_p2p), pre-initialized to
; SENT2 = 0x80008000 (two BF16 -0.0 sentinels per dword).
; 1. Push phase:
; Each thread loads 2 local F32 elements from in_local_f32[b, d..d+1],
; converts to RNE BF16, sanitizes -0.0 (0x8000 -> 0x0000) branchlessly
; on each 16-bit half, packs into 1 dword, and pushes into ALL 8 peer
; inboxes at:
; inbox_p[dst_r] + cur_slot_bytes + my_rank * msg_bytes + off
; using GLOBAL_STORE_B32 with th:TH_STORE_BYPASS scope:SCOPE_SYS.
; 2. Spin-Wait + Gather phase:
; Each thread polls its OWN local inbox (inbox_p[my_rank]) for all 8
; source ranks src_r = 0..7 using GLOBAL_LOAD_B32 with
; th:TH_LOAD_BYPASS scope:SCOPE_SYS, spinning with s_nop 15 until
; neither 16-bit half equals 0x8000, unpacks BF16 -> F32, and stores:
; out_f32[b, src_r * slice_dim + d..d+1] = (lo_f32, hi_f32)
; 3. Clean (c + 2) % 3 slot:
; Resets its OWN local inbox's clr_slot ((c + 2) % 3) for all 8 ranks
; back to 0x80008000 (th:TH_STORE_BYPASS scope:SCOPE_SYS), then waits
; for storecnt 0.
;
; Designed for TP8 column-split pre_expert_proj (slice_dim=512 -> 4096) and
; post_expert_proj (slice_dim=1024 -> 8192) on 8x gfx1250.
;
; Kernarg (112B):
; +0x00: u64 out_f32 (f32[B, 8 * slice_dim])
; +0x08: u64 in_local_f32 (f32[B, slice_dim])
; +0x10: u64 inbox_p0 (GPU 0 3-slot Lamport inbox base)
; +0x18: u64 inbox_p1 (GPU 1 3-slot Lamport inbox base)
; +0x20: u64 inbox_p2 (GPU 2 3-slot Lamport inbox base)
; +0x28: u64 inbox_p3 (GPU 3 3-slot Lamport inbox base)
; +0x30: u64 inbox_p4 (GPU 4 3-slot Lamport inbox base)
; +0x38: u64 inbox_p5 (GPU 5 3-slot Lamport inbox base)
; +0x40: u64 inbox_p6 (GPU 6 3-slot Lamport inbox base)
; +0x48: u64 inbox_p7 (GPU 7 3-slot Lamport inbox base)
; +0x50: u32 B (batch size, e.g. 1..8)
; +0x54: u32 slice_dim (multiple of 128, e.g. 512 or 1024)
; +0x58: u32 my_rank (0..7)
; +0x5C: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * slice_dim * 2))
; +0x60: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * slice_dim * 2))
; +0x64..+0x6F: 12B _pad
;
; Launch: block_x = 64, grid_x = B * (slice_dim / 128) * 64, lds_bytes = 0, vgprs = 24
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

GFX1250_KERNEL_DESC 256, 112, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    ; Load all 112B kernargs:
    ; s[4:5]=out_f32, s[6:7]=in_local_f32, s[8:9]=p0, s[10:11]=p1
    ; s[12:13]=p2, s[14:15]=p3, s[16:17]=p4, s[18:19]=p5
    ; s[20:21]=p6, s[22:23]=p7, s24=B, s25=slice_dim, s26=my_rank, s27=cur_slot_bytes
    ; s28=clr_slot_bytes
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_LOAD_B32        28, 0, 96
    R4_S_WAIT_KMCNT      0

    ; chunks_per_slice C = slice_dim >> 7 (128 elems/WG)
    R4_S_LSHR_B32        33, 25, R_IMM(7)           ; s33 = C
    R4_S_CMP_EQ_U32      33, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Decompose tgid = b * C + c
    R4_S_MOV_B32         34, 2                      ; s34 = rem = tgid
    R4_S_MOV_B32         35, R_IMM(0)               ; s35 = b = 0
.div_lp:
    R4_S_CMP_LT_U32      34, 33                     ; rem < C ?
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      34, 34, 33                 ; rem -= C
    R4_S_ADD_CO_U32      35, 35, R_IMM(1)           ; b += 1
    R4_S_BRANCH          .div_lp
.div_done:

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      35, 24
    R4_S_CBRANCH_SCC1    .in_bounds
.exit:
    R4_S_ENDPGM
.in_bounds:

    ; Select own local inbox pointer: s[30:31] = *(u64 *)(kernarg + 16 + my_rank * 8)
    R4_S_LSHL_B32        44, 26, R_IMM(3)           ; s44 = my_rank * 8
    R4_S_ADD_CO_U32      44, 44, R_IMM(16)          ; s44 = 16 + my_rank * 8
    R4_S_ADD_CO_U32      38, 0, 44                  ; s38 = kernarg_lo + off
    R4_S_ADD_CO_CI_U32   39, 1, R_IMM(0)            ; s39 = kernarg_hi + carry
    R4_S_LOAD_B64        30, 38, 0                  ; s[30:31] = inbox_p[my_rank]

    ; Local F32 byte offset: (tgid * 128 + tid * 2) * 4 = (tgid << 9) + (tid << 3)
    ; (Since tgid = b * (slice_dim/128) + c, tgid * 128 == b * slice_dim + c * 128.)
    R4_S_LSHL_B32        45, 2, R_IMM(9)            ; s45 = tgid * 512
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = tid * 8
    R4_V_ADD_NC_U32_E32  1, 45, 1                   ; v1 = in_f32_byte_off

    ; Load 2 local F32 elements (lo, hi) into v[4:5]
    R4_GLOBAL_LOAD_B64   4, 1, 6, 0                 ; v4 = lo_f32, v5 = hi_f32

    ; BF16 inbox element offset: (tgid * 128 + tid * 2) * 2 = (tgid << 8) + (tid << 2)
    R4_S_LSHL_B32        45, 2, R_IMM(8)            ; s45 = tgid * 256
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0             ; v2 = tid * 4
    R4_V_ADD_NC_U32_E32  2, 45, 2                   ; v2 = bf16_byte_off

    ; msg_bytes = B * slice_dim * 2
    R4_S_MUL_I32         32, 24, 25                 ; s32 = B * slice_dim
    R4_S_LSHL_B32        32, 32, R_IMM(1)           ; s32 = msg_bytes = B * slice_dim * 2

    ; Push offset into every peer inbox: cur_slot_bytes + my_rank * msg_bytes + bf16_byte_off
    R4_S_MUL_I32         44, 26, 32                 ; s44 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      44, 27, 44                 ; s44 = cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  3, 44, 2                   ; v3 = push_byte_off

    ; Output base byte offset for src_r = 0:
    ; slice_f32_bytes = slice_dim * 4
    ; out_wg_base = b * (8 * slice_f32_bytes) + c * 512
    R4_S_LSHL_B32        36, 25, R_IMM(2)           ; s36 = slice_f32_bytes
    R4_S_MUL_I32         37, 35, 36                 ; s37 = b * slice_f32_bytes
    R4_S_LSHL_B32        37, 37, R_IMM(3)           ; s37 = b * 8 * slice_f32_bytes
    R4_S_LSHL_B32        45, 34, R_IMM(9)           ; s45 = c * 512
    R4_S_ADD_CO_U32      37, 37, 45                 ; s37 = out_wg_base
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 0            ; v10 = tid * 8
    R4_V_ADD_NC_U32_E32  10, 37, 10                 ; v10 = out_f32_byte_off (src_r = 0)

    ; Constants for RNE BF16 conversion, -0.0 sanitization, and sentinel checks
    R4_S_MOV_B32_LIT     40, 0x00007FFF             ; s40 = RNE rounding bias
    R4_S_MOV_B32_LIT     41, 0xFFFF0000             ; s41 = hi16 mask
    R4_S_MOV_B32_LIT     42, 0x00008000             ; s42 = lo16 -0.0 sentinel
    R4_S_MOV_B32_LIT     43, 0x80000000             ; s43 = hi16 -0.0 sentinel
    R4_S_WAIT_LOADCNT    0

    ; ------------------------------------------------------------------------
    ; Phase 1: RNE F32 -> BF16, branchless -0.0 sanitize, push to ALL 8 peers
    ; ------------------------------------------------------------------------
    ; lo: RNE -> bits [15:0], sanitize 0x00008000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 6, R_IMM(16), 4            ; v6 = lo >> 16
    R4_V_AND_B32_E32     6, R_IMM(1), 6             ; v6 = (lo >> 16) & 1
    R4_V_ADD_NC_U32_E32  4, 40, 4                   ; v4 = lo + 0x7FFF
    R4_V_ADD_NC_U32_E32  4, R_VSRC(6), 4            ; v4 += ((lo >> 16) & 1)
    R4_V_LSHRREV_B32_E32 4, R_IMM(16), 4            ; v4 = bf16_lo (zero-extended)
    R4_V_CMP_NE_U32_E32  42, 4                      ; vcc = (0x00008000 != bf16_lo)
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4             ; if bf16_lo == 0x8000 -> 0x0000

    ; hi: RNE -> bits [31:16], sanitize 0x80000000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 7, R_IMM(16), 5            ; v7 = hi >> 16
    R4_V_AND_B32_E32     7, R_IMM(1), 7             ; v7 = (hi >> 16) & 1
    R4_V_ADD_NC_U32_E32  5, 40, 5                   ; v5 = hi + 0x7FFF
    R4_V_ADD_NC_U32_E32  5, R_VSRC(7), 5            ; v5 += ((hi >> 16) & 1)
    R4_V_AND_B32_E32     5, 41, 5                   ; v5 = bf16_hi << 16
    R4_V_CMP_NE_U32_E32  43, 5                      ; vcc = (0x80000000 != (bf16_hi << 16))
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
    ; Phase 2: Spin-wait on OWN local inbox for src_r = 0..7 & store F32 slice
    ; ------------------------------------------------------------------------
    R4_S_WAIT_KMCNT      0                          ; ensure s[30:31] = my_inbox is valid
    R4_V_ADD_NC_U32_E32  9, 27, 2                   ; v9 = cur_slot_bytes + bf16_byte_off
    R4_S_MOV_B32         44, R_IMM(8)               ; s44 = 8 ranks

.rank_lp:
.spin_load:
    G1250_GLOBAL_LOAD_B32_SYS 6, 9, 30, 0           ; v6 = my_inbox[v9] (bypass + SYS)
    R4_S_WAIT_LOADCNT    0
    R4_V_LSHLREV_B32_E32 7, R_IMM(16), 6            ; v7 = lo_f32 (bf16_lo << 16)
    R4_V_CMP_EQ_U32_E32  43, 7                      ; vcc = (0x80000000 == lo_f32)
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     8, 41, 6                   ; v8 = hi_f32 (bf16_hi << 16)
    R4_V_CMP_EQ_U32_E32  43, 8                      ; vcc = (0x80000000 == hi_f32)
    R4_S_CBRANCH_VCCZ    .got_rank
.spin_delay:
    R4_S_NOP             15
    R4_S_BRANCH          .spin_load
.got_rank:
    R4_GLOBAL_STORE_B32  10, 7, 4, 0                ; out_f32[b, src_r*slice_dim + d] = lo_f32
    R4_GLOBAL_STORE_B32  10, 8, 4, 4                ; out_f32[b, src_r*slice_dim + d+1] = hi_f32
    R4_V_ADD_NC_U32_E32  9, 32, 9                   ; v9 += msg_bytes (next src_r in inbox)
    R4_V_ADD_NC_U32_E32  10, 36, 10                 ; v10 += slice_f32_bytes (next src_r in out)
    R4_S_SUB_CO_U32      44, 44, R_IMM(1)
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rank_lp

    ; ------------------------------------------------------------------------
    ; Phase 3: Reset (c + 2) % 3 slot of OWN local inbox to SENT2 (0x80008000)
    ; ------------------------------------------------------------------------
    R4_V_ADD_NC_U32_E32  11, 28, 2                  ; v11 = clr_slot_bytes + bf16_byte_off
    R4_V_MOV_B32_LIT     12, 0x80008000             ; v12 = SENT2 (-0.0, -0.0)
    R4_S_MOV_B32         44, R_IMM(8)               ; s44 = 8 ranks to clear
.clr_lp:
    G1250_GLOBAL_STORE_B32_SYS 11, 12, 30, 0        ; my_inbox[clr_slot + r*msg_bytes + off] = SENT2
    R4_V_ADD_NC_U32_E32  11, 32, 11                 ; v11 += msg_bytes
    R4_S_SUB_CO_U32      44, 44, R_IMM(1)
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .clr_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
