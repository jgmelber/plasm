; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_cb_ergo_tstamp.asm - GPU realtime timestamp for sampled per-kernel timing
;
; The runtime's stamp mode (kfd_mgpu.asm, kfd_mgpu_stamp_*) enqueues one of these
; after every kernel dispatch of a sampled step, with the AQL barrier bit set: it
; starts only when the previous dispatch has completed, reads the GPU realtime
; counter and stores it to the stamp slot named by its kernarg. stamp[i] - stamp[i-1]
; = launch + execution of the kernel before it + this stamp's launch (the queue is
; serialized while stamping).
;
; Kernarg (16 B):
;   +0x00: u64 dst   (u64 stamp slot, coherent GTT; written at system scope)
;   +0x08: u64 _pad
; Launch: block_x = 32, grid_x = 32 (one wave), lds_bytes = 0
;
; Instructions (llvm-mc --mcpu=gfx1250 encodings below). Every lane stores the same
; 8 bytes to the same address, so no exec masking is needed.
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 16, 0, 16, 0, 0
times (256 - 64) db 0

    dd 0xF4002100, 0xF8000000       ; s_load_b64 s[4:5], s[0:1], 0x0        (dst)
    dd 0xBE824D83                   ; s_sendmsg_rtn_b64 s[2:3], sendmsg(MSG_RTN_GET_REALTIME)
    dd 0xBFC70000                   ; s_wait_kmcnt 0x0
    dd 0x7E000280                   ; v_mov_b32_e32 v0, 0
    dd 0x7E040202                   ; v_mov_b32_e32 v2, s2
    dd 0x7E060203                   ; v_mov_b32_e32 v3, s3
    dd 0xBF880F9F                   ; s_wait_alu depctr_va_vdst(0): v0/v2/v3 feed the store
    dd 0xEE06C004, 0x010C0000, 0x00000000 ; global_store_b64 v0, v[2:3], s[4:5] scope:SCOPE_SYS
    dd 0xBFC10000                   ; s_wait_storecnt 0x0
    dd 0xBFB00000                   ; s_endpgm

    times 4096 dd 0xBF800000        ; 16 KiB s_nop: instruction prefetch reads past s_endpgm
