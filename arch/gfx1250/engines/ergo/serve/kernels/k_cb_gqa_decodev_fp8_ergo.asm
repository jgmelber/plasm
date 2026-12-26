; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Packed-head split-KV GQA, tiles of at most 2 rows (decode batches).
; 1 wave (block_x 32), LDS 4608, same 112 B kernarg as k_cb_gqa_mixed_splitkv_fp8_ergo.
; Source: k_cb_gqa_pair_fp8_ergo.inc (cdx, 12-18), next V tile loaded early.
%define LOG_TOK 1
%define EARLY_V 1
%include "k_cb_gqa_pair_fp8_ergo.inc"
