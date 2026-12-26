; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; arch/gfx1151/tests/qwen4ctx/lmh_screen_c.asm - the engine's load-time LM-head screen builder
; (arch/gfx1201/engines/qwen4/lmh_screen.inc) as a C function for gpu_test_lmh:
;   void build_lmh_screen(void *dst, const void *src_q4_0, uint32_t n_chunks);
bits 64
default rel
global build_lmh_screen
%include "lmh_screen.inc"
section .note.GNU-stack noalloc noexec nowrite progbits
