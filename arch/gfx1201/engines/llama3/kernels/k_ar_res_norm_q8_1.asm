; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; llama3/kernels/k_ar_res_norm_q8_1.asm - gfx1201 two-shot residual + RMSNorm
;
; x += rank_sum(part); out = Q8_1(x * rsqrt(mean(x*x) + eps) * weight).
; 80-byte kernarg: the k_ar_two_shot prefix through flags at +0x34, then
;   +0x38 u64 weight (local f32[H]), +0x40 u64 out (local H/32 * 40 bytes),
;   +0x48 f32 eps, +0x4C zero. Test-only timed build: 96 bytes including a
;   u64 timestamp pair VA at +0x50. Use distinct, 16-byte-aligned buffers.
; H = 4096 or 8192, n = 1..8. Same slot initialization, ordered dispatches,
; call counter, timeout and mandatory check of status after sync as two-shot.
; Launch: grid_x = block_x = 1024, lds_bytes = 32768. Even on timeout every
; wave passes the LDS barriers, with zero contributions from failed waves.
;
; v8:11 (also v64:67 at H=8192) hold four updated residuals per lane per
; 4096-float stripe, v68:75 the matching weights. s34 = eps, s35 = H>>13,
; s38:39 = out. The first 256 lanes accumulate the same strided FMAs as
; dense/k_rmsnorm. The first wave folds the 256 partials at strides 128,
; 64, ..., 1. Each octet packs a qwen4/k_quant_q8_1 block: d, d*sum(q),
; and 32 signed bytes. No global store of the normalized FP32 vector.
; ============================================================================
%define AR_NORM_Q8 1
%include "k_ar_two_shot.asm"

%macro AR_PACK_Q8 3
%assign elem 0
%rep 4
    R4_V_MUL_F32_E32            24+elem, R_VSRC(%1+elem), 17
    R4_V_MUL_F32_E32            24+elem, R_VSRC(24+elem), %2+elem
    R4_V_AND_B32_E32            28+elem, 41, 24+elem
%assign elem elem+1
%endrep
    R4_V_MAX_NUM_F32_E32        28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32        30, R_VSRC(30), 31
    R4_V_MAX_NUM_F32_E32        28, R_VSRC(28), 30
    R4_COLL_V_MAX_NUM_F32_DPP   28, 28, 28, 0x00B1
    R4_COLL_V_MAX_NUM_F32_DPP   28, 28, 28, 0x004E
    R4_COLL_V_MAX_NUM_F32_DPP   28, 28, 28, 0x0164
    R4_V_RCP_F32_E32            29, R_VSRC(28)
    R4_V_MUL_F32_LIT            34, 0x3C010204, 28
    R4_V_CMP_LT_F32_E32         R_IMM(0), 28
    R4_V_MUL_F32_E32            29, 42, 29
    R4_V_CNDMASK_B32_E32        29, R_IMM(0), 29
%assign elem 0
%rep 4
    R4_V_MUL_F32_E32            24+elem, R_VSRC(24+elem), 29
    R4_V_RNDNE_F32_E32          24+elem, R_VSRC(24+elem)
    R4_V_MIN_NUM_F32_E32        24+elem, 42, 24+elem
    R4_V_MAX_NUM_F32_E32        24+elem, 43, 24+elem
    R4_V_CVT_I32_F32_E32        30+elem, R_VSRC(24+elem)
%assign elem elem+1
%endrep
    R4_V_ADD_F32_E32            24, R_VSRC(24), 25
    R4_V_ADD_F32_E32            26, R_VSRC(26), 27
    R4_V_ADD_F32_E32            24, R_VSRC(24), 26
    R4_V_ADD_F32_DPP            24, 24, 24, 0x00B1
    R4_V_ADD_F32_DPP            24, 24, 24, 0x004E
    R4_V_ADD_F32_DPP            24, 24, 24, 0x0164
    R4_V_MUL_F32_E32            35, R_VSRC(34), 24
    R4_V_PERM_B32               30, R_VSRC(31), R_VSRC(30), 44
    R4_V_PERM_B32               32, R_VSRC(33), R_VSRC(32), 44
    R4_V_PERM_B32               30, R_VSRC(32), R_VSRC(30), 45
    R4_GLOBAL_STORE_B32         23, 30, 38, 8+%3
    R4_V_CMP_EQ_U32_E32         R_IMM(0), 21
    R4_S_AND_SAVEEXEC_B32       40, S_VCC_LO
    R4_COLL_GLOBAL_STORE_B64    22, 34, 38, %3
    R4_S_MOV_B32                S_EXEC_LO, 40
%endmacro

.norm:
    R4_COLL_DS_STORE_B128       1, 8, 0
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .partials
    R4_COLL_DS_STORE_B128       1, 64, 16384
.partials:
    R4_S_MOV_B32_LIT            42, 256
    R4_V_LSHLREV_B32_E32        12, R_IMM(2), 0
    R4_S_WAIT_DSCNT             0
    R4_S_BARRIER
    R4_V_CMP_GT_U32_E32         42, 0
    R4_S_AND_SAVEEXEC_B32       40, S_VCC_LO
    R4_S_CBRANCH_EXECZ          .finish_partial
    R4_V_MOV_B32_E32            16, R_IMM(0)
%assign base 0
%rep 4
%if base = 16
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .store_partial
%endif
%assign elem 0
%rep 8
    R4_DS_LOAD_B32              24+elem, 12, 1024*(base+elem)
%assign elem elem+1
%endrep
    R4_S_WAIT_DSCNT             0
%assign elem 0
%rep 8
    R4_V_FMAC_F32_E32           16, R_VSRC(24+elem), 24+elem
%assign elem elem+1
%endrep
%assign base base+8
%endrep
.store_partial:
    R4_DS_STORE_B32             12, 16, 0
    R4_S_WAIT_DSCNT             0
.finish_partial:
    R4_S_MOV_B32                S_EXEC_LO, 40
    R4_S_BARRIER
    R4_V_CMP_GT_U32_E32         R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32       40, S_VCC_LO
    R4_S_CBRANCH_EXECZ          .finish_rms
%assign elem 0
%rep 8
    R4_DS_LOAD_B32              24+elem, 12, 128*elem
%assign elem elem+1
%endrep
    R4_V_XOR_B32_E32            18, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32        18, R_IMM(2), 18
    R4_S_WAIT_DSCNT             0
%assign stride 4
%rep 3
%assign elem 0
%rep stride
    R4_V_ADD_F32_E32            24+elem, R_VSRC(24+elem), 24+elem+stride
%assign elem elem+1
%endrep
%assign stride (stride >> 1)
%endrep
    R4_DS_BPERMUTE_B32          19, 18, 24
    R4_V_CVT_F32_U32_E32        20, 12
    R4_V_RCP_F32_E32            20, R_VSRC(20)
    R4_S_WAIT_DSCNT             0
    R4_V_ADD_F32_E32            24, R_VSRC(24), 19
    R4_V_ADD_F32_DPP            24, 24, 24, 0x0168
    R4_V_ADD_F32_DPP            24, 24, 24, 0x0164
    R4_V_ADD_F32_DPP            24, 24, 24, 0x004E
    R4_V_ADD_F32_DPP            24, 24, 24, 0x00B1
    R4_V_MUL_F32_E32            24, R_VSRC(24), 20
    R4_V_ADD_F32_E32            24, 34, 24
    R4_V_RSQ_F32_E32            24, R_VSRC(24)
    R4_DS_STORE_B32             12, 24, 0
    R4_S_WAIT_DSCNT             0
.finish_rms:
    R4_S_MOV_B32                S_EXEC_LO, 40
    R4_S_BARRIER
    R4_V_MOV_B32_E32            16, R_IMM(0)
    R4_DS_LOAD_B32              17, 16, 0
    R4_S_MOV_B32_LIT            41, 0x7FFFFFFF
    R4_S_MOV_B32_LIT            42, 0x42FE0000
    R4_S_MOV_B32_LIT            43, 0xC2FE0000
    R4_S_MOV_B32_LIT            44, 0x0C0C0400
    R4_S_MOV_B32_LIT            45, 0x05040100
    R4_V_AND_B32_E32            21, R_IMM(7), 0
    R4_V_LSHRREV_B32_E32        22, R_IMM(3), 0
    R4_V_MUL_LO_U32             22, R_VSRC(22), R_IMM(40)
    R4_V_LSHLREV_B32_E32        23, R_IMM(2), 21
    R4_V_ADD_NC_U32_E32         23, R_VSRC(22), 23
    R4_S_WAIT_DSCNT             0
    AR_PACK_Q8                  8, 68, 0
    R4_S_CMP_EQ_U32             35, R_IMM(0)
    R4_S_CBRANCH_SCC1           .done
    AR_PACK_Q8                  64, 72, 5120
.done:
    R4_S_WAIT_STORECNT          0
    R4_S_ENDPGM
