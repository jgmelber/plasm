; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; gfx1201 prefill: k_ar_batch with independent RMSNorm and Q8_1 per row.
; 96-byte kernarg: k_ar_res_norm_q8_1's production 80-byte prefix, then
;   +0x50 u32 B (1..32), +0x54 u32 byte stride, +0x58 u64 zero (test: stamps).
; x, part and out use this same stride; weight and eps are common to all rows.
; Each output row is H/32 * 40 bytes. Same buffers, alignment, slot lifecycle,
; order, call counter, timeout and status checks as k_ar_batch.
; Launch grid_x = B*1024, block_x = 1024, lds_bytes = 32768.
%define AR_BATCH_NORM_Q8 1
%include "k_ar_batch.asm"
