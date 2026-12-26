; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/dsv41_flash/tests/check_consts.asm
; Dual-NASM (2.16.03 & 3.01) assemble-time invariant check for dsv41_consts.inc
; ============================================================================
bits 64
default rel

%include "dsv41_consts.inc"

%if Dsv41Layer_size != 512
    %error "Dsv41Layer_size must equal 512 bytes"
%endif

%if (DSV41_MASK_WINDOW | DSV41_MASK_KV_OWNER | DSV41_MASK_REINDEX | DSV41_MASK_REUSE) != ((1 << DSV41_N_LAYER) - 1)
    %error "Backbone layer masks must partition L0..L39"
%endif

%if DSV41_KV_PAGE128_FP4_BYTES != (DSV41_KV_BLOCK_SIZE * DSV41_KV_PAGE_FP4_BPT)
    %error "KV page128 size mismatch"
%endif

%if DSV41_SWA_RING_BYTES != (DSV41_TOTAL_LAYERS * DSV41_SWA_RING_SLOTS * DSV41_KV_WIN_ROW_BYTES)
    %error "SWA ring size mismatch"
%endif

section .rodata
global dsv41_consts_sentinel
dsv41_consts_sentinel:
    dq DSV41_CKPT_TOTAL_BYTES
    dd DSV41_CKPT_N_TENSORS
    dd Dsv41Layer_size
