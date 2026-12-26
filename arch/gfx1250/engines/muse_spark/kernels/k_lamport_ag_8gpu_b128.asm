; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ag_8gpu_b128.asm
; Zero-Barrier 8-GPU Lamport Data-as-Flag Push-Memory AllGather (Wide B128 BF16)
; Target: gfx1250, Wave32
;
; Protocol (3-slot Lamport inbox ring per GPU, ZERO k_xgmi_barrier_8gpu!):
; Each GPU r = 0..7 owns a 3-slot inbox ring of size 3 * 8 * (B*slice_dim*2)
; bytes in XGMI P2P VRAM (kfd_mgpu_alloc_vram_p2p), pre-initialized to
; SENT2 = 0x80008000 (two BF16 -0.0 sentinels per dword).
; 1. Push phase:
; Each thread loads 8 local F32 elements from in_local_f32[b, d..d+7]
; via 2 x GLOBAL_LOAD_B128, converts all 8 to RNE BF16, sanitizes -0.0
; (0x8000 -> 0x0000) branchlessly on every 16-bit half, packs into
; 4 dwords (16B = v[4:7]), and pushes into ALL 8 peer inboxes at:
; inbox_p[dst_r] + cur_slot_bytes + my_rank * msg_bytes + off
; using GLOBAL_STORE_B128 with th:TH_STORE_BYPASS scope:SCOPE_SYS
; (4x fewer XGMI transactions than B32!).
; 2. Spin-Wait + Gather phase:
; Each thread polls its OWN local inbox (inbox_p[my_rank]) for all 8
; source ranks src_r = 0..7 using GLOBAL_LOAD_B128 with
; th:TH_LOAD_BYPASS scope:SCOPE_SYS, spinning with s_nop 15 until
; none of the 8 BF16 halves equals 0x8000, unpacks BF16 -> F32 into
; v[16:23], and stores via 2 x GLOBAL_STORE_B128:
; out_f32[b, src_r * slice_dim + d..d+7] = f32[0..7]
; 3. Clean (c + 2) % 3 slot:
; Resets its OWN local inbox's clr_slot ((c + 2) % 3) for all 8 ranks
; back to {0x80008000 x 4} via GLOBAL_STORE_B128 (bypass + SCOPE_SYS),
; then waits for storecnt 0.
;
; Designed for TP8 column-split pre_expert_proj (slice_dim=512 -> 4096) and
; post_expert_proj (slice_dim=1024 -> 8192) on 8x gfx1250.
;
; Kernarg (112B — identical ABI to k_lamport_ag_8gpu.asm):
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
; +0x54: u32 slice_dim (multiple of 512, e.g. 512 or 1024)
; +0x58: u32 my_rank (0..7)
; +0x5C: u32 cur_slot_bytes ((call_idx % 3) * 8 * (B * slice_dim * 2))
; +0x60: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (B * slice_dim * 2))
; +0x64..+0x6F: 12B _pad
;
; Launch: block_x = 64, grid_x = B * (slice_dim / 512) * 64, lds_bytes = 0, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; GFX1250 coherent system-bypass 128-bit global load/store:
; dw1[21:20] = TH_BYPASS (3), dw1[19:18] = SCOPE_SYS (3) -> 0x003C0000
%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst (4 regs), vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (0x003C0000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4    ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (0x003C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Normal cached 128-bit global store (verified via llvm-mc --mcpu=gfx1250):
%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Convert 2 F32s (vlo, vhi) -> RNE BF16, sanitize -0.0 (0x8000 -> 0x0000), pack -> vdst.
; Args: vdst, vlo, vhi, vtmp0, vtmp1, s_bias(0x7FFF), s_himask(0xFFFF0000), s_losent(0x8000), s_hisent(0x80000000)
%macro G1250_PACK_2F32_TO_BF16_SANITIZED 9
    ; lo: RNE -> bits [15:0], sanitize 0x00008000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %2, %6, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(%4), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_NE_U32_E32  %8, %2
    R4_V_CNDMASK_B32_E32 %2, R_IMM(0), %2

    ; hi: RNE -> bits [31:16], sanitize 0x80000000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %3
    R4_V_AND_B32_E32     %5, R_IMM(1), %5
    R4_V_ADD_NC_U32_E32  %3, %6, %3
    R4_V_ADD_NC_U32_E32  %3, R_VSRC(%5), %3
    R4_V_AND_B32_E32     %3, %7, %3
    R4_V_CMP_NE_U32_E32  %9, %3
    R4_V_CNDMASK_B32_E32 %3, R_IMM(0), %3

    ; Pack (bf16_hi << 16) | bf16_lo
    R4_V_OR_B32_E32      %1, R_VSRC(%2), %3
%endmacro

GFX1250_KERNEL_DESC 256, 112, 0, 32, 0, 0x80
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

    ; chunks_per_slice C = slice_dim >> 9 (512 elems/WG)
    R4_S_LSHR_B32        33, 25, R_IMM(9)           ; s33 = C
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

    ; Local F32 byte offset: (tgid * 512 + tid * 8) * 4 = (tgid << 11) + (tid << 5)
    ; (Since tgid = b * (slice_dim/512) + c, tgid * 512 == b * slice_dim + c * 512.)
    R4_S_LSHL_B32        45, 2, R_IMM(11)           ; s45 = tgid * 2048
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid * 32
    R4_V_ADD_NC_U32_E32  1, 45, 1                   ; v1 = in_f32_byte_off

    ; Load 8 local F32 elements into v[4:7] and v[8:11]
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = f32[0..3]
    R4_GLOBAL_LOAD_B128  8, 1, 6, 16                ; v[8:11] = f32[4..7]

    ; BF16 inbox element offset: (tgid * 512 + tid * 8) * 2 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        45, 2, R_IMM(10)           ; s45 = tgid * 1024
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = tid * 16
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
    ; out_wg_base = b * (8 * slice_f32_bytes) + c * 2048
    R4_S_LSHL_B32        36, 25, R_IMM(2)           ; s36 = slice_f32_bytes
    R4_S_MUL_I32         37, 35, 36                 ; s37 = b * slice_f32_bytes
    R4_S_LSHL_B32        37, 37, R_IMM(3)           ; s37 = b * 8 * slice_f32_bytes
    R4_S_LSHL_B32        45, 34, R_IMM(11)          ; s45 = c * 2048
    R4_S_ADD_CO_U32      37, 37, 45                 ; s37 = out_wg_base
    R4_V_LSHLREV_B32_E32 14, R_IMM(5), 0            ; v14 = tid * 32
    R4_V_ADD_NC_U32_E32  14, 37, 14                 ; v14 = out_f32_byte_off (src_r = 0)

    ; Constants for RNE BF16 conversion, -0.0 sanitization, and sentinel checks
    R4_S_MOV_B32_LIT     40, 0x00007FFF             ; s40 = RNE rounding bias
    R4_S_MOV_B32_LIT     41, 0xFFFF0000             ; s41 = hi16 mask
    R4_S_MOV_B32_LIT     42, 0x00008000             ; s42 = lo16 -0.0 sentinel
    R4_S_MOV_B32_LIT     43, 0x80000000             ; s43 = hi16 -0.0 sentinel
    R4_S_WAIT_LOADCNT    0

    ; ------------------------------------------------------------------------
    ; Phase 1: RNE 8x F32 -> 4x packed sanitized BF16 (v[4:7]), push to 8 peers
    ; ------------------------------------------------------------------------
    G1250_PACK_2F32_TO_BF16_SANITIZED 4,  4,  5, 12, 13, 40, 41, 42, 43
    G1250_PACK_2F32_TO_BF16_SANITIZED 5,  6,  7, 12, 13, 40, 41, 42, 43
    G1250_PACK_2F32_TO_BF16_SANITIZED 6,  8,  9, 12, 13, 40, 41, 42, 43
    G1250_PACK_2F32_TO_BF16_SANITIZED 7, 10, 11, 12, 13, 40, 41, 42, 43

    ; Push 16B directly into all 8 peer inboxes (bypass + SCOPE_SYS)
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 8, 0          ; inbox_p0
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 10, 0         ; inbox_p1
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 12, 0         ; inbox_p2
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 14, 0         ; inbox_p3
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 16, 0         ; inbox_p4
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 18, 0         ; inbox_p5
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 20, 0         ; inbox_p6
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 22, 0         ; inbox_p7

    ; ------------------------------------------------------------------------
    ; Phase 2: Spin-wait on OWN local inbox for src_r = 0..7 & store F32 slice
    ; ------------------------------------------------------------------------
    R4_S_WAIT_KMCNT      0                          ; ensure s[30:31] = my_inbox is valid
    R4_V_ADD_NC_U32_E32  12, 27, 2                  ; v12 = cur_slot_bytes + bf16_byte_off
    R4_S_MOV_B32         44, R_IMM(8)               ; s44 = 8 ranks
    R4_S_MOV_B32_LIT     45, 0x04000000             ; s45 = spin-timeout guard (~1-2s)

.rank_lp:
.spin_load:
    G1250_GLOBAL_LOAD_B128_SYS 8, 12, 30, 0         ; v[8:11] = my_inbox[v12] (bypass + SYS)
    R4_S_WAIT_LOADCNT    0

    ; Unpack all 8 BF16 halves -> v[16:23] and reject if ANY lane has 0x80000000
    R4_V_LSHLREV_B32_E32 16, R_IMM(16), 8           ; v16 = f32[0]
    R4_V_CMP_EQ_U32_E32  43, 16
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     17, 41, 8                  ; v17 = f32[1]
    R4_V_CMP_EQ_U32_E32  43, 17
    R4_S_CBRANCH_VCCNZ   .spin_delay

    R4_V_LSHLREV_B32_E32 18, R_IMM(16), 9           ; v18 = f32[2]
    R4_V_CMP_EQ_U32_E32  43, 18
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     19, 41, 9                  ; v19 = f32[3]
    R4_V_CMP_EQ_U32_E32  43, 19
    R4_S_CBRANCH_VCCNZ   .spin_delay

    R4_V_LSHLREV_B32_E32 20, R_IMM(16), 10          ; v20 = f32[4]
    R4_V_CMP_EQ_U32_E32  43, 20
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     21, 41, 10                 ; v21 = f32[5]
    R4_V_CMP_EQ_U32_E32  43, 21
    R4_S_CBRANCH_VCCNZ   .spin_delay

    R4_V_LSHLREV_B32_E32 22, R_IMM(16), 11          ; v22 = f32[6]
    R4_V_CMP_EQ_U32_E32  43, 22
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_AND_B32_E32     23, 41, 11                 ; v23 = f32[7]
    R4_V_CMP_EQ_U32_E32  43, 23
    R4_S_CBRANCH_VCCZ    .got_rank
.spin_delay:
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      45, 45, R_IMM(1)
    R4_S_CMP_EQ_U32      45, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_load
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.got_rank:
    G1250_GLOBAL_STORE_B128 14, 16, 4, 0            ; out_f32[b, src_r*slice_dim + d..d+3]
    G1250_GLOBAL_STORE_B128 14, 20, 4, 16           ; out_f32[b, src_r*slice_dim + d+4..d+7]
    R4_V_ADD_NC_U32_E32  12, 32, 12                 ; v12 += msg_bytes (next src_r in inbox)
    R4_V_ADD_NC_U32_E32  14, 36, 14                 ; v14 += slice_f32_bytes (next src_r in out)
    R4_S_SUB_CO_U32      44, 44, R_IMM(1)
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rank_lp

    ; ------------------------------------------------------------------------
    ; Phase 3: Reset (c + 2) % 3 slot of OWN local inbox to {SENT2 x 4}
    ; ------------------------------------------------------------------------
    R4_V_ADD_NC_U32_E32  12, 28, 2                  ; v12 = clr_slot_bytes + bf16_byte_off
    R4_V_MOV_B32_LIT     24, 0x80008000             ; v[24:27] = {SENT2 x 4}
    R4_V_MOV_B32_LIT     25, 0x80008000
    R4_V_MOV_B32_LIT     26, 0x80008000
    R4_V_MOV_B32_LIT     27, 0x80008000
    R4_S_MOV_B32         44, R_IMM(8)               ; s44 = 8 ranks to clear
.clr_lp:
    G1250_GLOBAL_STORE_B128_SYS 12, 24, 30, 0       ; my_inbox[clr_slot + r*msg_bytes + off] = SENT2x4
    R4_V_ADD_NC_U32_E32  12, 32, 12                 ; v12 += msg_bytes
    R4_S_SUB_CO_U32      44, 44, R_IMM(1)
    R4_S_CMP_EQ_U32      44, R_IMM(0)
    R4_S_CBRANCH_SCC0    .clr_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
