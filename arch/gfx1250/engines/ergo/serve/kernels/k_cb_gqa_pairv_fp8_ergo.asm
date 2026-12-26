; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Packed-head split-KV GQA, tiles of up to 8 rows (prefill, verify, mixed).
; 4 waves (block_x 128), LDS 18432, same 112 B kernarg as k_cb_gqa_mixed_splitkv_fp8_ergo.
; Source: k_cb_gqa_pair_fp8_ergo.inc (cdx, 12-18), next V tile loaded early.
%define LOG_TOK 3
%define EARLY_V 1
%include "k_cb_gqa_pair_fp8_ergo.inc"
