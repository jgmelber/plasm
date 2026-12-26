; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; llama3/kernels/k_ar_batch.asm - strided prefill, one AR per projection
;
; k_ar_two_shot's 64-byte kernarg through +0x34 inclusive (H per row), then
;   +0x38 u32 B (1..32), +0x3C u32 byte stride between rows of x and part.
; Stride is a multiple of 16 >= 4*H, (B-1)*stride fits in u32. Buffers are
; distinct and 16-byte aligned. Launch grid_x = B*H/4, block_x = 256, LDS = 0.
; Both batch kernels use a 96-byte test-only timed ABI with stamps at +0x58.
;
; Slots are coherent GTT f32[max_B][3][n][H], initially -0 throughout.
; Each row uses an independent three-slot ring with exactly the single-row
; ownership and clear rule. The pitch does NOT depend on B. Ordered queues,
; one common call number per batch (start at zero, wrap after 0xfffffffe),
; same B on every rank. A shorter final batch leaves inactive rings untouched.
; Before reactivating dropped rows, sync, check status and reinitialize those
; rings to -0. Use a separate counter and slots for decode. The 32-byte sticky
; status, timeout and TP1 local path are unchanged. WG IDs span the whole grid.
; ============================================================================
%define AR_BATCH 1

%macro AR_BATCH_DESC 0
%ifdef AR_NORM_Q8
RDNA4_KERNEL_DESC 256, 96, 32768, 112, 0, 0x80
%elifdef AR_TIMESTAMPS
RDNA4_KERNEL_DESC 256, 96, 0, 56, 0, 0x80
%else
RDNA4_KERNEL_DESC 256, 64, 0, 56, 0, 0x80
%endif
%endmacro

; s46 = row; v1 is local to that row (4 or 8 WGs, or one fused WG).
; Rebase the three activation pointers, not the shared RMSNorm weight.
%macro AR_BATCH_ROW 0
%ifdef AR_TIMESTAMPS
    R4_S_LOAD_B64               30, 0, 88
%endif
%ifdef AR_NORM_Q8
    R4_S_LOAD_B128              36, 0, 64
    R4_S_LOAD_B64               40, 0, 80
    R4_V_LSHLREV_B32_E32        1, R_IMM(4), 0
    R4_S_MOV_B32                46, 2
    R4_S_WAIT_KMCNT             0
%else
    R4_S_LSHL_B32               24, 2, R_IMM(8)
    R4_V_ADD_NC_U32_E32         1, 24, 0
    R4_V_LSHLREV_B32_E32        1, R_IMM(4), 1
    R4_S_WAIT_KMCNT             0
    R4_S_MOV_B32                40, 18
    R4_S_MOV_B32                41, 19
    R4_S_LSHR_B32               24, 12, R_IMM(13)
    R4_S_ADD_CO_U32             24, 24, R_IMM(2)
    R4_S_LSHR_B32               46, 2, 24
    R4_S_LSHL_B32               25, 12, R_IMM(2)
    R4_S_SUB_CO_U32             25, 25, R_IMM(1)
    R4_V_AND_B32_E32            1, 25, 1
%endif
    R4_S_CMP_LT_U32             46, 40
    R4_S_CBRANCH_SCC1           %%valid
    R4_S_ENDPGM
%%valid:
    R4_S_MUL_I32                24, 46, 41
    R4_S_ADD_CO_U32             4, 4, 24
    R4_S_ADD_CO_CI_U32          5, 5, R_IMM(0)
    R4_S_ADD_CO_U32             6, 6, 24
    R4_S_ADD_CO_CI_U32          7, 7, R_IMM(0)
%ifdef AR_NORM_Q8
    R4_S_ADD_CO_U32             36, 36, 24
    R4_S_ADD_CO_CI_U32          37, 37, R_IMM(0)
%endif
    R4_S_MUL_I32                25, 46, 13
    R4_S_MUL_I32                25, 25, 12
    R4_S_MUL_I32                25, 25, R_IMM(12)
    R4_S_ADD_CO_U32             8, 8, 25
    R4_S_ADD_CO_CI_U32          9, 9, R_IMM(0)
%endmacro

%ifdef AR_BATCH_NORM_Q8
%include "k_ar_res_norm_q8_1.asm"
%else
%include "k_ar_two_shot.asm"
%endif
