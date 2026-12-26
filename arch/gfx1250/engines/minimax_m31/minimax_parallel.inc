; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Build with SPX_TP4=1 for four ranks. DPX uses eight ranks by default.
%ifdef MM_SPX_TP4
%define MM_TP_SIZE              4
%else
%define MM_TP_SIZE              8
%endif
%define MM_EP_SIZE              MM_TP_SIZE

%define MM_N_EXPERT             128
%define MM_EXPERTS_PER_GPU      (MM_N_EXPERT / MM_EP_SIZE)
