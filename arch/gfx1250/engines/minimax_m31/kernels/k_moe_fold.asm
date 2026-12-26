; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; Fold rank-local down projections in route-slot order, adding the shared
; expert once. All intermediate arithmetic is FP32. One thread owns
; four contiguous BF16 channels. 12 blocks of 128 threads per row.
; Args {shared_inout, down, plan, local_weights}.
bits 64
%include "gfx1250_strict.inc"
%include "kernels/activation.inc"
%ifndef MM_BF16_ACT
    %error "Grouped expert projections require BF16 activations"
%endif
GFX1250_KERNEL_DESC 256, 32, 0, 32, 0, 0x80
times (256-64) db 0
    R4_S_LOAD_B256 4, 0, 0
    R4_S_MOV_B32 2, S_TTMP9
    ; 12 workgroups per row, 0 <= group < 12288.
    R4_S_MOV_B32_LIT 3, 43691
    R4_S_MUL_I32 3, 2, 3
    R4_S_LSHR_B32 3, 3, R_IMM(19)
    R4_S_LSHL_B32 12, 3, R_IMM(4)
    R4_S_LSHL_B32 13, 3, R_IMM(6)
    R4_S_WAIT_KMCNT 0
    R4_S_ADD_CO_U32 8, 8, 12
    R4_S_ADD_CO_CI_U32 9, 9, R_IMM(0)
    R4_S_ADD_CO_U32 10, 10, 13
    R4_S_ADD_CO_CI_U32 11, 11, R_IMM(0)
%ifdef MM_CHUNK_MOE
%ifdef MM_TP_EXPERTS
    R4_S_LOAD_B128 16, 8, 0x6000
%else
    R4_S_LOAD_B128 16, 8, 0x5000
%endif
    R4_S_MOV_B32_LIT 25, 4096
    %define PAIR_LIMIT 25
%else
    R4_S_LOAD_B128 16, 8, 0x840
    %define PAIR_LIMIT R_IMM(32)
%endif
    R4_S_LOAD_B128 20, 10, 0
    R4_S_MUL_I32 13, 3, R_IMM(12)
    R4_S_SUB_CO_U32 13, 2, 13
    R4_S_LSHL_B32 2, 2, R_IMM(10)
    R4_S_LSHL_B32 13, 13, R_IMM(10)
    R4_S_MOV_B32_LIT 14, MM_ROW_BYTES
    R4_V_LSHLREV_B32_E32 0, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32 1, 2, 0
    R4_V_ADD_NC_U32_E32 2, 13, 0
    R4_S_WAIT_KMCNT 0
    R4_S_AND_B32 15, 16, 17
    R4_S_AND_B32 15, 15, 18
    R4_S_AND_B32 15, 15, 19
    R4_S_CMP_EQ_U32 15, R_NEG(1)
    R4_S_CBRANCH_SCC1 .end
    ACT_LOAD4 4, 1, 4, 0
    %assign slot 0
    %rep 4
        R4_S_CMP_LT_U32 16+slot, PAIR_LIMIT
        R4_S_CBRANCH_SCC0 .skip_load_%[slot]
        R4_S_MUL_I32 24, 16+slot, 14
        R4_V_ADD_NC_U32_E32 3, 24, 2
        ACT_LOAD4 8+4*slot, 3, 6, 0
.skip_load_%[slot]:
        %assign slot slot+1
    %endrep
    %assign i 0
    %rep 4
        R4_V_MOV_B32_E32 24+i, R_IMM(0)
        %assign i i+1
    %endrep
    R4_S_WAIT_LOADCNT 0
    ACT_WIDEN4 4
    %assign slot 0
    %rep 4
        R4_S_CMP_LT_U32 16+slot, PAIR_LIMIT
        R4_S_CBRANCH_SCC0 .skip_fma_%[slot]
        ACT_WIDEN4 8+4*slot
        %assign i 0
        %rep 4
            R4_V_FMAC_F32_E32 24+i, 20+slot, 8+4*slot+i
            %assign i i+1
        %endrep
.skip_fma_%[slot]:
        %assign slot slot+1
    %endrep
    %assign i 0
    %rep 4
        R4_V_ADD_F32_E32 4+i, R_VSRC(24+i), 4+i
        %assign i i+1
    %endrep
    ACT_STORE4 1, 4, 4
.end:
    R4_S_ENDPGM
