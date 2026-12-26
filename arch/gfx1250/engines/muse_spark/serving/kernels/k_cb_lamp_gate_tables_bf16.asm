; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_gate_tables.asm - per-layer gate tables for the Lamport AG tails (TEST/PREP, not in production)
;   g60[e], g61[e] (f32[8192]) from res_gate_w (bf16[8192]) with the IDENTICAL instruction sequence the tails use per element
;   (serving/kernels/k_cb_lamp_ag_attn_tail_bf16.asm phase 2 / k_cb_lamp_ag_postffn_tail_bf16.asm): same v_exp_f32 / v_rcp_f32 / v_rsq_f32
;   on the same operands -> bit-identical f32, no CPU math.   element e = tid_global*8 + j  (same mapping as the tail: p*1024 + c*256 + lane*8 + j)
; Kernarg (32B): +0 u64 res_gate_w, +8 u64 g60_out, +16 u64 g61_out, +24 f32 inv_temp (3.3333333f)
; Launch: 4 WGs x 256 threads (1024 threads x 8 elements = 8192), lds 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 32, 0, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=w, s[6:7]=g60, s[8:9]=g61, s10=inv_temp
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F             ; 0.001f
    R4_S_LSHL_B32        12, 2, R_IMM(12)           ; tgid * 4096 (w bytes: 256 thr x 16 B)
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        13, 2, R_IMM(13)           ; tgid * 8192 (table bytes: 256 thr x 32 B)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      8, 8, 13
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = tid * 16
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 0             ; v3 = tid * 32
    R4_GLOBAL_LOAD_B128  56, 2, 4, 0                ; 8 bf16 weights -> v56..v59
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    %assign _vw (56 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_MUL_F32_E32     60, 10, 60
    R4_V_MUL_F32_E32     60, 33, 60
    R4_V_EXP_F32_E32     60, R_VSRC(60)
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_RCP_F32_E32     60, R_VSRC(60)
    R4_V_MUL_F32_E32     61, R_VSRC(60), 60
    R4_V_SUB_F32_E32     61, R_F1, 61
    R4_V_MAX_NUM_F32_E32 61, 34, 61
    R4_V_RSQ_F32_E32     62, R_VSRC(61)
    R4_V_MUL_F32_E32     61, R_VSRC(61), 62
    R4_V_MOV_B32_E32     (16 + _j), R_VSRC(60)      ; g60[j]
    R4_V_MOV_B32_E32     (24 + _j), R_VSRC(61)      ; g61[j]
    %assign _j _j + 1
    %endrep

    G1250_GLOBAL_STORE_B128 3, 16, 6, 0
    G1250_GLOBAL_STORE_B128 3, 20, 6, 16
    G1250_GLOBAL_STORE_B128 3, 24, 8, 0
    G1250_GLOBAL_STORE_B128 3, 28, 8, 16
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
