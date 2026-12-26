; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; The first word of padding after the HSA descriptor identifies the
; expert layout and launch geometry. It is not part of the on-disk checkpoint.
%define MM_EXPERT_TAG_OFFSET 64
%ifdef MM_TP_EXPERTS
%define MM_EXPERT_LAYOUT 'W4T2'
%else
%define MM_EXPERT_LAYOUT 'W4P1'
%endif
