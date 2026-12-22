; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/lamp_err.inc - sticky Lamport collective timeout word (gfx1250)
;
; Without it, a Lamport poll that hits its 0x04000000-iteration limit does s_endpgm without
; writing its output, its AG publication or any report: the peers then time out in
; turn on the next collective (cascading across every layer), and a drained queue
; looks successful with stale output.
;
; The polling kernels take one more kernarg, `u64 lamp_err` (NULL = no report):
; the VA of one u32 in coherent GTT, mapped to the host and every GPU, zeroed at init
; and never cleared by the GPU. On a poll timeout every lane of the wave stores
;     code = 0x80000000 | kernel_id << 24 | (rank & 0xFF) << 16 | (tgid & 0xFFFF)
; with a system-scope store (plain store, not cmpswap: atomics to host memory depend on
; PCIe AtomicOp routing; racing timeouts leave one of the codes, always non-zero).
; Every 1024 failed polls a waiting wave invalidates the scalar cache and reads the
; word (scope SYS); non-zero -> it exits at once (same exit as the timeout), so after
; the first timeout every later collective on every GPU drains in bounded time. Inbox
; slots are left as they are on both exits: the host treats a non-zero word as a GPU
; failure (no slot reuse).
;
; kernel_id: 1 k_cb_lamp_rs_push_ag_bf16, 2 k_cb_lamp_ag_8k_f32,
;            3 k_cb_lamp_ar1hop_8k_f32,   4 k_cb_lamp_ar1hop_8k_f32_fused_tp4,
;            5 k_cb_lamp_ar2_fused_tp4_ergo (ergo/serve/kernels)
;            6 / 7 k_cb_ar_tail_tp4_ergo with one / two hops, 8 / 9 its norm-only build (AR_NORM)
;            10 / 11 k_cb_ar1w_tail_tp4_ergo / its AR_NORM build, 12 / 13 / 14 k_cb_ar1p_tail_tp4_ergo / its SCAT / AR_NORM build,
;            15 k_cb_ar2p_tail_tp4_ergo
; SGPRs used: s[64:65] = lamp_err (loaded with the other kernargs), s68/s69 scratch
; (slow path only). The fast (arrived) path costs one extra kernarg load.
; ============================================================================
%ifndef LAMP_ERR_INC
%define LAMP_ERR_INC

; s_load_b32 sdst, s[sbase:sbase+1], offset scope:SCOPE_SYS   (llvm-mc gfx1250)
%macro G1250_S_LOAD_B32_SYS 3 ; sdst, sbase (even), offset
    dd (0xF4600000 | (((%1) & 0x7F) << 6) | (((%2) >> 1) & 0x3F))
    dd (0xF8000000 | ((%3) & 0xFFFFFF))
%endmacro

; s_dcache_inv
%macro G1250_S_DCACHE_INV 0
    dd 0xF4042000
    dd 0x00000000
%endmacro

; global_store_b32 vaddr, vdata, s[saddr:saddr+1] offset scope:SCOPE_SYS   (llvm-mc gfx1250)
%macro G1250_GLOBAL_STORE_B32_SYS 4 ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (0x000C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; LAMP_ERR_LOAD_PTR kernarg_offset: s[64:65] = lamp_err (before the kernel's s_wait_kmcnt)
%macro LAMP_ERR_LOAD_PTR 1
    R4_S_LOAD_B64        64, 0, (%1)
%endmacro

; LAMP_POLL_TAIL counter_sgpr, spin_label
; Replaces the poll's "cmp counter, 0 / cbranch_scc0 spin / wait_storecnt / endpgm" tail
; (the counter is already decremented): timeout -> .lamp_tmo; every 1024 polls check the
; error word and leave through .lamp_bail when it is set; otherwise poll again.
%macro LAMP_POLL_TAIL 2
    R4_S_CMP_EQ_U32      (%1), R_IMM(0)
    R4_S_CBRANCH_SCC1    .lamp_tmo
    R4_S_MOV_B32_LIT     69, 0x000003FF
    R4_S_AND_B32         68, (%1), 69
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC0    %2
    R4_S_OR_B32          68, 64, 65
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC1    %2                         ; lamp_err NULL: old behaviour
    G1250_S_DCACHE_INV
    G1250_S_LOAD_B32_SYS 68, 64, 0
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC1    %2
    R4_S_BRANCH          .lamp_bail
%endmacro

; LAMP_ERR_EXITS kernel_id, rank_sgpr, tgid_sgpr, vdata, vaddr
; The two exits (once per kernel, after its last s_endpgm). vdata / vaddr are clobbered
; (the wave is exiting).
%macro LAMP_ERR_EXITS 5
.lamp_tmo:
    R4_S_OR_B32          68, 64, 65
    R4_S_CMP_EQ_U32      68, R_IMM(0)
    R4_S_CBRANCH_SCC1    .lamp_bail
    R4_S_MOV_B32_LIT     69, 0x0000FFFF
    R4_S_AND_B32         68, (%3), 69
    R4_S_LSHL_B32        69, (%2), R_IMM(16)
    R4_S_OR_B32          68, 68, 69
    R4_S_MOV_B32_LIT     69, (0x80000000 | ((%1) << 24))
    R4_S_OR_B32          68, 68, 69
    G1250_S_WAIT_ALU     0xff83                     ; vm_vsrc(0): vdata / vaddr may feed an in-flight store
    R4_V_MOV_B32_E32     (%4), 68
    R4_V_MOV_B32_E32     (%5), R_IMM(0)
    G1250_S_WAIT_ALU     0x0f9f                     ; va_vdst(0) before the store reads them
    G1250_GLOBAL_STORE_B32_SYS (%5), (%4), 64, 0
.lamp_bail:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
%endmacro

%endif
