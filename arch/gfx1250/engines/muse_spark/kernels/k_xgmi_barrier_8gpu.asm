; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_xgmi_barrier_8gpu.asm - Device-Side 8-GPU XGMI Barrier
;
; Zero-host-round-trip multi-GPU barrier in coherent uncached GTT (`flags_va`).
; Lane 0 writes `flags_va[my_rank] = step_id` with `th:TH_STORE_BYPASS
; scope:SCOPE_SYS`, waits for store completion (`s_wait_storecnt 0`), then
; lanes 0..n_gpus-1 spin reading `flags_va[tid]` with `th:TH_LOAD_BYPASS
; scope:SCOPE_SYS` until every active GPU's entry is `>= step_id`.
;
; Caller MUST enqueue this kernel via `kfd_mgpu_enqueue_sys` (which emits
; CS_PARTIAL_FLUSH + ACQUIRE_MEM(SYS: GL2_WB|GL2_INV)) so all prior HBM4 writes
; are flushed globally before signaling, and MUST enqueue subsequent peer-reading
; kernels via `kfd_mgpu_enqueue_sys` to invalidate L2 before peer HBM4 loads.
;
; Kernarg (24B):
; +0x00: u64 flags_va (u32[8] in coherent uncached GTT via kfd_mgpu_alloc_shared)
; +0x08: u32 my_rank (0..n_gpus-1)
; +0x0C: u32 step_id (monotonic 1, 2, 3, ...)
; +0x10: u32 n_gpus (1..8; supports both 4-GPU and 8-GPU)
; +0x14: u32 _pad
; Launch: block_x = 32, grid_x = 32 (1 Wave32), lds_bytes = 0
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

GFX1250_KERNEL_DESC 256, 24, 0, 8, 0, 0x80
times (256 - 64) db 0

    ; Load kernargs: s[4:5]=flags_va, s6=my_rank, s7=step_id, s8=n_gpus
    R4_S_LOAD_B128       4, 0, 0
    R4_S_LOAD_B32        8, 0, 16
    R4_S_WAIT_KMCNT      0

    ; Lane 0 writes flags_va[my_rank] = step_id (bypass + SYS) and waits
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                ; vcc = (0 == tid)
    R4_S_AND_SAVEEXEC_B32 9, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .after_store

    R4_S_LSHL_B32        10, 6, R_IMM(2)            ; s10 = my_rank * 4
    R4_V_MOV_B32_E32     1, 10                      ; v1 = byte offset
    R4_V_MOV_B32_E32     2, 7                       ; v2 = step_id
    G1250_GLOBAL_STORE_B32_SYS 1, 2, 4, 0           ; flags_va[my_rank] = step_id
    R4_S_WAIT_STORECNT   0

.after_store:
    R4_S_MOV_B32         S_EXEC_LO, 9               ; restore full Wave32 EXEC

    ; Mask EXEC to lanes 0..n_gpus-1 so each lane polls flags_va[tid]
    R4_V_CMP_GT_U32_E32  8, 0                       ; vcc = (n_gpus > tid)
    R4_S_AND_SAVEEXEC_B32 9, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4

.spin:
    G1250_GLOBAL_LOAD_B32_SYS 2, 1, 4, 0            ; v2 = flags_va[tid] (bypass + SYS)
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_GT_U32_E32  7, 2                       ; vcc = (step_id > flags_va[tid])
    R4_S_CBRANCH_VCCZ    .done                      ; all lanes >= step_id
    R4_S_NOP             15
    R4_S_BRANCH          .spin

.done:
    R4_S_ENDPGM
