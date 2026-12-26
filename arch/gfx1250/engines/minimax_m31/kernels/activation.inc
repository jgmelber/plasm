; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

%ifndef MM_ACTIVATION_INC
%define MM_ACTIVATION_INC 1
; act[] is packed BF16 with MM_BF16_ACT and FP32 otherwise.
; Activation storage is independent of accumulator precision. A load of
; four elements always consumes one VMEM request. Widen after wait_loadcnt.
%include "prefill_layout.inc"

%macro ACT_LOAD4 4             ; dst, vaddr, saddr, byte offset
%ifdef MM_BF16_ACT
    R4_GLOBAL_LOAD_B64 %1, %2, %3, %4
%else
    R4_GLOBAL_LOAD_B128 %1, %2, %3, %4
%endif
%endmacro

%macro ACT_WIDEN4 1
%ifdef MM_BF16_ACT
    ; v_cvt_f32_bf16_e32, high halves first to allow in-place expansion.
    %assign %%i 3
    %rep 4
        dd 0x7e00e500 | (((%1)+%%i) << 17) | ((%%i & 1) << 7) | ((%1)+%%i/2)
        %assign %%i %%i-1
    %endrep
%endif
%endmacro

%macro ACT_PACK 3
    ; v_cvt_pk_bf16_f32 rounds both FP32 values to nearest, ties to even.
    dd 0xd76d0000 | (%1), 0x02020100 | (%2) | ((%3) << 9)
%endmacro

; Destructive stores. The scalar form is used by one-wave-per-row GEMVs.
%macro ACT_STORE 4
%ifdef MM_BF16_ACT
    ACT_PACK %2, %2, %2
    ; global_store_b16
    dd 0xee064000 | (%3), (%2) << 23, ((%4) << 8) | (%1)
%else
    R4_GLOBAL_STORE_B32 %1, %2, %3, %4
%endif
%endmacro

%macro ACT_STORE4 3
%ifdef MM_BF16_ACT
    ACT_PACK %2, %2, %2+1
    ACT_PACK %2+1, %2+2, %2+3
    ; global_store_b64
    dd 0xee06c000 | (%3), (%2) << 23, (%1)
%else
    %assign %%i 0
    %rep 4
        R4_GLOBAL_STORE_B32 %1, %2+%%i, %3, 4*%%i
        %assign %%i %%i+1
    %endrep
%endif
%endmacro

%macro ACT_LOAD 4
%ifdef MM_BF16_ACT
    R4_GLOBAL_LOAD_U16 %1, %2, %3, %4
%else
    R4_GLOBAL_LOAD_B32 %1, %2, %3, %4
%endif
%endmacro

%macro ACT_WIDEN 1
%ifdef MM_BF16_ACT
    R4_V_LSHLREV_B32_E32 %1, R_IMM(16), %1
%endif
%endmacro
%endif
