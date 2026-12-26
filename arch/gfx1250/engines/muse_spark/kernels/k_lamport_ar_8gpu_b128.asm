; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_lamport_ar_8gpu_b128.asm
; Zero-Barrier 8-GPU 2-Level DPX+XGMI WG-Parity Split-Half Lamport AllReduce
; Target: 8x gfx1250, Wave32, 4 Dual-Die Packages: {0,1},{2,3},{4,5},{6,7}
;
; Protocol (3-slot Lamport inbox ring per GPU, ZERO k_xgmi_barrier_8gpu!):
; Each GPU r = 0..7 owns a 3-slot inbox ring of size 3 * 8 * (N * 2) bytes
; in XGMI P2P VRAM (kfd_mgpu_alloc_vram_p2p), pre-initialized to SENT2 =
; 0x80008000 (two BF16 -0.0 sentinels per dword).
;
; 2-Level Hierarchical Split-Half by WG Parity ((tgid & 1) == (my_rank & 1)):
; Every WG tgid owns 512 contiguous F32 elements (64 threads x 8 F32 = 16B BF16/thread).
; Within each dual-die package {2k, 2k+1} (intra-package DPX):
; - twin = my_rank ^ 1
; - OWNER WG ((tgid & 1) == (my_rank & 1)): owns inter-package XGMI for tgid
; - NON-OWNER WG ((tgid & 1) != (my_rank & 1)): delegates inter-package XGMI to twin
; Uniform scalar branch on (tgid ^ my_rank) & 1 -> ZERO wave divergence!
;
; NON-OWNER WG:
; Step 1 (DPX Push): Pack local 8x F32 -> sanitized BF16 (16B) and push to
; inbox[twin] at slot = my_rank.
; Step 3 (DPX Recv): Spin-wait on inbox[my_rank] at slot = my_rank (written by
; twin in Step 3), unpack 8x F32 -> out_f32, clear 1 slot
; (clr_slot[my_rank]), wait storecnt 0.
; -> ZERO inter-package XGMI traffic!
;
; OWNER WG:
; Step 1 (DPX Reduce): Load local 8x F32, spin-wait on inbox[my_rank] at slot = twin
; (written by twin's non-owner WG), accumulate local + twin in F32.
; Step 2 (XGMI 4-Pkg): Pack intra-package sum -> sanitized BF16 (16B) and push to
; the 3 rotated same-parity remote-package peers:
; p1 = (my_rank + 2) & 7
; p2 = (my_rank + 4) & 7
; p3 = (my_rank + 6) & 7
; at slot = my_rank. Spin-wait on inbox[my_rank] at slots
; p1, p2, p3 (rotated order) and accumulate in F32.
; Step 3 (DPX Bcast): Pack final 8-GPU sum -> sanitized BF16 (16B), push to
; inbox[twin] at slot = twin, store final F32 -> out_f32,
; clear 4 slots (clr_slot[{twin, p1, p2, p3}]), wait storecnt 0.
;
; Traffic & Disjointness Proof:
; - Inter-package XGMI: Only half the WGs send, and only to 3 peers instead of 6
; -> 0.5 * (3/6) = 1/4 .
; - Clear traffic: (4 + 1) / 2 = 2.5 slots/WG vs 8 -> less clear traffic!
; - Slot-disjointness: For any (tgid, r), non-owner inbox[r] receives ONLY from twin
; at slot r; owner inbox[r] receives from {twin, p1, p2, p3} at their own distinct
; slot indices {twin, p1, p2, p3}. All writers are 100% pairwise disjoint.
;
; Kernarg (96B — 100% identical ABI to flat k_lamport_ar_8gpu_b128):
; +0x00: u64 out_ptr (f32[N] if N bit 31 == 0; bf16[N] if N bit 31 == 1)
; +0x08: u64 in_local_f32 (f32[N])
; +0x10: u64 inbox_p0 (GPU 0 3-slot Lamport inbox base)
; +0x18: u64 inbox_p1 (GPU 1 3-slot Lamport inbox base)
; +0x20: u64 inbox_p2 (GPU 2 3-slot Lamport inbox base)
; +0x28: u64 inbox_p3 (GPU 3 3-slot Lamport inbox base)
; +0x30: u64 inbox_p4 (GPU 4 3-slot Lamport inbox base)
; +0x38: u64 inbox_p5 (GPU 5 3-slot Lamport inbox base)
; +0x40: u64 inbox_p6 (GPU 6 3-slot Lamport inbox base)
; +0x48: u64 inbox_p7 (GPU 7 3-slot Lamport inbox base)
; +0x50: u32 N (bits [30:0]: multiple of 512; bit 31: 0=F32 out, 1=BF16 out)
; +0x54: u32 my_rank (0..7)
; +0x58: u32 cur_slot_bytes ((call_idx % 3) * 8 * (actual_N * 2))
; +0x5C: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (actual_N * 2))
;
; Launch: block_x = 64, grid_x = (N / 512) * 64, lds_bytes = 0, vgprs = 32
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

; Load inbox_p[srank] from *(u64 *)(kernarg + 16 + srank * 8) -> s[sdst_even : sdst_even+1]
; Args: sdst_even, srank, stmp_lo (even), stmp_hi (stmp_lo + 1)
%macro G1250_LOAD_INBOX_PTR 4
    R4_S_LSHL_B32        %3, %2, R_IMM(3)
    R4_S_ADD_CO_U32      %3, %3, R_IMM(16)
    R4_S_ADD_CO_U32      %3, 0, %3
    R4_S_ADD_CO_CI_U32   %4, 1, R_IMM(0)
    R4_S_LOAD_B64        %1, %3, 0
%endmacro

; Non-destructive RNE 2x F32 (vlo, vhi) -> sanitized BF16 packed in vdst (preserves vlo, vhi!).
; Requires vdst != vlo and vdst != vhi.
; Args: vdst, vlo, vhi, vtmp0, vtmp1, s_bias(0x7FFF), s_himask(0xFFFF0000), s_losent(0x8000), s_hisent(0x80000000)
%macro G1250_PACK_2F32_TO_BF16_ND 9
    ; lo: RNE -> bits [15:0] in vtmp1, sanitize 0x00008000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %2
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %5, %6, %2
    R4_V_ADD_NC_U32_E32  %5, R_VSRC(%4), %5
    R4_V_LSHRREV_B32_E32 %5, R_IMM(16), %5
    R4_V_CMP_NE_U32_E32  %8, %5
    R4_V_CNDMASK_B32_E32 %5, R_IMM(0), %5

    ; hi: RNE -> bits [31:16] in vdst, sanitize 0x80000000 -> 0x00000000
    R4_V_LSHRREV_B32_E32 %4, R_IMM(16), %3
    R4_V_AND_B32_E32     %4, R_IMM(1), %4
    R4_V_ADD_NC_U32_E32  %1, %6, %3
    R4_V_ADD_NC_U32_E32  %1, R_VSRC(%4), %1
    R4_V_AND_B32_E32     %1, %7, %1
    R4_V_CMP_NE_U32_E32  %9, %1
    R4_V_CNDMASK_B32_E32 %1, R_IMM(0), %1

    ; Pack (bf16_hi << 16) | bf16_lo
    R4_V_OR_B32_E32      %1, R_VSRC(%5), %1
%endmacro

; Spin-wait on my_inbox[vaddr] until none of the 8 BF16 halves == 0x8000.
; Unpacks all 8 BF16 halves -> v[24:31] (F32). Clobbers v[8:11], s_timeout.
; Args: vaddr, s_my_inbox(even), s_himask(s32), s_hisent(s34), s_timeout(s29)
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
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      %5, %5, R_IMM(1)
    R4_S_CMP_EQ_U32      %5, R_IMM(0)
    R4_S_CBRANCH_SCC0    %%spin_load
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%%got:
%endmacro

; Accumulate v[24:31] into v[16:23] in F32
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

; Clear my_inbox[clr_slot_bytes + srank * msg_bytes + bf16_byte_off] = {SENT2 x 4} (v[vdata : vdata+3])
%macro G1250_CLR_SLOT 2                 ; srank, vdata_base
    R4_S_MUL_I32         35, %1, 28
    R4_S_ADD_CO_U32      35, 27, 35
    R4_V_ADD_NC_U32_E32  12, 35, 2
    G1250_GLOBAL_STORE_B128_SYS 12, %2, 16, 0
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    ; Load out_f32/in_local_f32 (s[4:7]) and N/my_rank/cur_slot_bytes/clr_slot_bytes (s[24:27])
    R4_S_LOAD_B128       4, 0, 0
    R4_S_LOAD_B128       24, 0, 80
    R4_S_WAIT_KMCNT      0

    ; Extract bf16_out = N >> 31 (s30) and actual_N = N & 0x7FFFFFFF (s24)
    R4_S_LSHR_B32        30, 24, R_IMM(31)          ; s30 = bf16_out (0=F32, 1=BF16)
    R4_S_MOV_B32_LIT     35, 0x7FFFFFFF
    R4_S_AND_B32         24, 24, 35                 ; s24 = actual_N

    ; Bounds check: tgid * 512 < actual_N
    R4_S_LSHL_B32        35, 2, R_IMM(9)            ; s35 = tgid * 512
    R4_S_CMP_LT_U32      35, 24
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Compute twin = my_rank ^ 1 (intra-package DPX partner) and msg_bytes = N * 2
    R4_S_XOR_B32         18, 25, R_IMM(1)           ; s18 = twin
    R4_S_LSHL_B32        28, 24, R_IMM(1)           ; s28 = msg_bytes = N * 2

    ; Issue loads for my_inbox (s[16:17]) and twin_inbox (s[8:9])
    G1250_LOAD_INBOX_PTR 16, 25, 36, 37             ; s[16:17] = inbox_p[my_rank]
    G1250_LOAD_INBOX_PTR 8,  18, 36, 37             ; s[8:9] = inbox_p[twin]

    ; Per-thread F32 byte offset: (tgid * 64 + tid) * 32 = (tgid << 11) + (tid << 5)
    R4_S_LSHL_B32        38, 2, R_IMM(11)           ; s38 = tgid * 2048
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0             ; v1 = tid * 32
    R4_V_ADD_NC_U32_E32  1, 38, 1                   ; v1 = f32_byte_off

    ; Load 8 local F32 partials directly into v[16:23]
    R4_GLOBAL_LOAD_B128  16, 1, 6, 0                ; v[16:19] = local f32[0..3]
    R4_GLOBAL_LOAD_B128  20, 1, 6, 16               ; v[20:23] = local f32[4..7]

    ; Per-thread BF16 byte offset: (tgid * 64 + tid) * 16 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        39, 2, R_IMM(10)           ; s39 = tgid * 1024
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = tid * 16
    R4_V_ADD_NC_U32_E32  2, 39, 2                   ; v2 = bf16_byte_off

    ; Push slot base: cur_slot_bytes + my_rank * msg_bytes
    R4_S_MUL_I32         22, 25, 28                 ; s22 = my_rank * msg_bytes
    R4_S_ADD_CO_U32      22, 26, 22                 ; s22 = cur_slot_bytes + my_rank * msg_bytes

    ; Constants for RNE BF16 conversion, -0.0 sanitization, and sentinel checks
    R4_S_MOV_B32_LIT     31, 0x00007FFF             ; s31 = RNE rounding bias
    R4_S_MOV_B32_LIT     32, 0xFFFF0000             ; s32 = hi16 mask
    R4_S_MOV_B32_LIT     33, 0x00008000             ; s33 = lo16 -0.0 sentinel
    R4_S_MOV_B32_LIT     34, 0x80000000             ; s34 = hi16 -0.0 sentinel
    R4_S_MOV_B32_LIT     29, 0x04000000             ; s29 = spin-timeout guard (~1-2s)

    ; Uniform scalar WG-parity split: OWNER if (tgid & 1) == (my_rank & 1), else NON-OWNER
    R4_S_XOR_B32         35, 2, 25
    R4_S_AND_B32         35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC1    .owner_wg

    ; ========================================================================
    ; NON-OWNER WG: DPX-only (1 push to twin, 1 recv from twin, 1 clear!)
    ; ========================================================================
    R4_S_WAIT_LOADCNT    0
    R4_S_WAIT_KMCNT      0

    ; Step 1: Pack local 8x F32 -> sanitized BF16 (v[4:7]) and push to twin_inbox[my_rank]
    G1250_PACK_2F32_TO_BF16_ND 4, 16, 17, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 5, 18, 19, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 6, 20, 21, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 7, 22, 23, 13, 14, 31, 32, 33, 34

    R4_V_ADD_NC_U32_E32  3, 22, 2                   ; v3 = cur_slot + my_rank*msg_bytes + off
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 8, 0          ; twin_inbox[slot=my_rank] = local_bf16

    ; Step 3: Spin-wait on my_inbox[slot=my_rank] for twin's final 8-GPU broadcast
    G1250_SPIN_RECV_BF16 3, 16, 32, 34, 29

    ; Write output: BF16 (1x B128 at tid_global*16) if bf16_out==1, else F32 (2x B128 at tid_global*32)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .non_owner_bf16_out
    G1250_GLOBAL_STORE_B128 1, 24, 4, 0
    G1250_GLOBAL_STORE_B128 1, 28, 4, 16
    R4_S_BRANCH          .non_owner_clr
.non_owner_bf16_out:
    G1250_GLOBAL_STORE_B128 2, 8, 4, 0
.non_owner_clr:

    ; Clear 1 slot: my_inbox[clr_slot + my_rank*msg_bytes + off] = {SENT2 x 4}
    ; Uses v[16:19] (free since Step 1) to avoid clobbering in-flight v[8:11] or v[24:31]
    R4_V_MOV_B32_LIT     16, 0x80008000
    R4_V_MOV_B32_LIT     17, 0x80008000
    R4_V_MOV_B32_LIT     18, 0x80008000
    R4_V_MOV_B32_LIT     19, 0x80008000
    G1250_CLR_SLOT       25, 16

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ========================================================================
    ; OWNER WG: Step 1 DPX reduce -> Step 2 4-pkg XGMI -> Step 3 DPX broadcast
    ; ========================================================================
.owner_wg:
    ; Compute rotated same-parity remote-package peers: p1=(r+2)&7, p2=(r+4)&7, p3=(r+6)&7
    R4_S_ADD_CO_U32      19, 25, R_IMM(2)
    R4_S_AND_B32         19, 19, R_IMM(7)           ; s19 = p1
    R4_S_ADD_CO_U32      20, 25, R_IMM(4)
    R4_S_AND_B32         20, 20, R_IMM(7)           ; s20 = p2
    R4_S_ADD_CO_U32      21, 25, R_IMM(6)
    R4_S_AND_B32         21, 21, R_IMM(7)           ; s21 = p3

    ; Load remote-package peer inbox pointers
    G1250_LOAD_INBOX_PTR 10, 19, 36, 37             ; s[10:11] = inbox_p[p1]
    G1250_LOAD_INBOX_PTR 12, 20, 36, 37             ; s[12:13] = inbox_p[p2]
    G1250_LOAD_INBOX_PTR 14, 21, 36, 37             ; s[14:15] = inbox_p[p3]

    ; Twin slot base: cur_slot_bytes + twin * msg_bytes
    R4_S_MUL_I32         23, 18, 28                 ; s23 = twin * msg_bytes
    R4_S_ADD_CO_U32      23, 26, 23                 ; s23 = cur_slot_bytes + twin * msg_bytes
    R4_V_ADD_NC_U32_E32  12, 23, 2                  ; v12 = cur_slot + twin*msg_bytes + off

    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    ; --- Step 1: Spin-wait on my_inbox[slot=twin] (DPX) and accumulate local + twin in F32 ---
    G1250_SPIN_RECV_BF16 12, 16, 32, 34, 29
    G1250_ACCUM_8F32

    ; --- Step 2: Pack intra-package sum -> BF16 (v[4:7]) and push to 3 rotated peers p1, p2, p3 ---
    G1250_PACK_2F32_TO_BF16_ND 4, 16, 17, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 5, 18, 19, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 6, 20, 21, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 7, 22, 23, 13, 14, 31, 32, 33, 34

    R4_V_ADD_NC_U32_E32  3, 22, 2                   ; v3 = cur_slot + my_rank*msg_bytes + off
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 10, 0         ; p1_inbox[slot=my_rank]
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 12, 0         ; p2_inbox[slot=my_rank]
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 14, 0         ; p3_inbox[slot=my_rank]

    ; Spin-wait on my_inbox at rotated slots p1, p2, p3 and accumulate in F32
    R4_S_MUL_I32         35, 19, 28
    R4_S_ADD_CO_U32      35, 26, 35
    R4_V_ADD_NC_U32_E32  12, 35, 2                  ; v12 = cur_slot + p1*msg_bytes + off
    G1250_SPIN_RECV_BF16 12, 16, 32, 34, 29
    G1250_ACCUM_8F32

    R4_S_MUL_I32         35, 20, 28
    R4_S_ADD_CO_U32      35, 26, 35
    R4_V_ADD_NC_U32_E32  12, 35, 2                  ; v12 = cur_slot + p2*msg_bytes + off
    G1250_SPIN_RECV_BF16 12, 16, 32, 34, 29
    G1250_ACCUM_8F32

    R4_S_MUL_I32         35, 21, 28
    R4_S_ADD_CO_U32      35, 26, 35
    R4_V_ADD_NC_U32_E32  12, 35, 2                  ; v12 = cur_slot + p3*msg_bytes + off
    G1250_SPIN_RECV_BF16 12, 16, 32, 34, 29
    G1250_ACCUM_8F32

    ; --- Step 3: Pack final 8-GPU sum -> BF16 (v[4:7]) and DPX broadcast to twin_inbox[slot=twin] ---
    G1250_PACK_2F32_TO_BF16_ND 4, 16, 17, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 5, 18, 19, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 6, 20, 21, 13, 14, 31, 32, 33, 34
    G1250_PACK_2F32_TO_BF16_ND 7, 22, 23, 13, 14, 31, 32, 33, 34

    R4_V_ADD_NC_U32_E32  3, 23, 2                   ; v3 = cur_slot + twin*msg_bytes + off
    G1250_GLOBAL_STORE_B128_SYS 3, 4, 8, 0          ; twin_inbox[slot=twin] = final_bf16

    ; Write output: BF16 (1x B128 at tid_global*16) if bf16_out==1, else F32 (2x B128 at tid_global*32)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .owner_bf16_out
    G1250_GLOBAL_STORE_B128 1, 16, 4, 0
    G1250_GLOBAL_STORE_B128 1, 20, 4, 16
    R4_S_BRANCH          .owner_clr
.owner_bf16_out:
    G1250_GLOBAL_STORE_B128 2, 4, 4, 0
.owner_clr:

    ; Clear 4 slots: my_inbox[clr_slot + {twin, p1, p2, p3}*msg_bytes + off] = {SENT2 x 4}
    R4_V_MOV_B32_LIT     8,  0x80008000
    R4_V_MOV_B32_LIT     9,  0x80008000
    R4_V_MOV_B32_LIT     10, 0x80008000
    R4_V_MOV_B32_LIT     11, 0x80008000
    G1250_CLR_SLOT       18, 8                      ; twin
    G1250_CLR_SLOT       19, 8                      ; p1
    G1250_CLR_SLOT       20, 8                      ; p2
    G1250_CLR_SLOT       21, 8                      ; p3

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
