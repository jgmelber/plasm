; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Shared by the SPX host and prefill kernels. Each stride is in bytes.
%ifdef MM_BATCH
    %ifndef MM_CHUNK_ROWS
        %define MM_ROW_BITS 6
    %elif MM_CHUNK_ROWS = 64
        %define MM_ROW_BITS 6
    %elif MM_CHUNK_ROWS = 256
        %define MM_ROW_BITS 8
    %elif MM_CHUNK_ROWS = 1024
        %define MM_ROW_BITS 10
    %else
        %error Unsupported chunk size
    %endif
%elifdef MM_TILE64
    %define MM_ROW_BITS 6
%else
    %define MM_ROW_BITS 3
%endif
%define MM_ROWS (1 << MM_ROW_BITS)
%ifdef MM_BF16_ACT
%define ACT_SHIFT 1
%else
%define ACT_SHIFT 2
%endif
%define ACT_BYTES (1 << ACT_SHIFT)
%define MM_ROW_BYTES (6144 * ACT_BYTES)
%define MM_RES_BYTES (6144 * 4)
%define MM_ROUTE_BYTES 64
%define MM_LOGIT_BYTES (128 * 4)
%define MM_MOE_BYTES (4 * 3072 * ACT_BYTES)
%define MM_PARTIAL_BYTES (528 * 16 * (2048 / 32))
%define MM_SCORE_BYTES (8192 * 4)
