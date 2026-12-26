; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
;
; DSpark Markov head, one draft step, this GPU's 65536 vocab columns:
;   logits[r][v] += sum_k W1[prev_ids[r]][k] * W2[v][k]      r < c, k < 256
; BF16 inputs, F32 accumulation. The result of k_dsp_markov_bias up to the order of the sums.
;
; Kernarg (288 B):
;   +0x00 u64 logits   f32, row of request 0 for this step
;   +0x08 u64 w2       bf16[65536, 256]
;   +0x10 u64 w1       bf16[262144, 256]
;   +0x18 u32 c        1..64
;   +0x1C u32 stride   bytes between the logit rows of two requests
;   +0x20 u32 prev_ids[64]   entries >= c hold a valid id (0)
; Launch: block 32 * WG_WAVES, grid 4096 / WG_WAVES workgroups, no LDS, 256 VGPRs
;
; One wave has 16 columns (W2 rows) and all requests, two tiles of 16 requests at a time.
; Operand layout of v_wmma_f32_16x16x32_bf16: lane = 16 h + r holds bytes 32h .. 32h+31 of the
; 32-element block of row r. Result: lane 16 h + n, register i = request 8h + i, column n.
bits 64
%include "gfx1250_ext.inc"

%ifndef WG_WAVES
%define WG_WAVES        8
%endif
%if WG_WAVES > 16
%error "a CU holds 16 waves of 256 VGPRs: a larger workgroup never starts"
%endif
%define WAIT_VA         G1250_S_WAIT_ALU 0x019f     ; va_vdst(0) va_sdst(0)
%define WAIT_VM         G1250_S_WAIT_ALU 0xff83     ; vm_vsrc(0)

%define V_NOP           0x7E000000

%define V_R4            1                           ; r * 4
%define V_H32           2                           ; h * 32
%define V_BOFF          3
%define V_H8            4                           ; h * 8
%define V_LOFF          5                           ; h * 8 * stride + n * 4
%define V_PREV          6                           ; [2]
%define V_B             8                           ; [8 blocks][8]
%define V_A             72                          ; [2 tiles][8 blocks][8]
%define V_ACC           200                         ; [2 tiles][8]
%define V_LOG           216                         ; [2 tiles][8]
%define V_T             232

%define S_ROWP          32                          ; [16] pairs: logit row pointers
%define S_MASK          64                          ; [16] lanes whose request is < c

%macro LOAD_PREV 1 ; request base
    G1250_GLOBAL_LOAD_B32 V_PREV, V_R4, 0, 0x20 + 4 * (%1)
    G1250_GLOBAL_LOAD_B32 V_PREV + 1, V_R4, 0, 0x60 + 4 * (%1)
%endmacro

; row pointers, lane masks and old logits of requests %1 + 16 * %2 .. + 15
%macro LOAD_LOGITS 2
    %assign _q 0
    %rep 8
    %assign _i 8 * (%2) + _q
    R4_S_MOV_B32_LIT     20, (%1) + 16 * (%2) + _q
    R4_S_MUL_I32         20, 20, 11
    R4_S_ADD_CO_U32      S_ROWP + 2 * _i, 4, 20
    R4_S_ADD_CO_CI_U32   S_ROWP + 2 * _i + 1, 5, R_IMM(0)
    R4_V_ADD_NC_U32_E32  V_T, R_IMM((%1) + 16 * (%2) + _q), V_H8
    G1250_V_CMP_GT_U32_E64 S_MASK + _i, 10, R_VSRC(V_T)
    %assign _q _q + 1
    %endrep
    WAIT_VA
    %assign _q 0
    %rep 8
    %assign _i 8 * (%2) + _q
    R4_S_MOV_B32         S_EXEC_LO, S_MASK + _i
    G1250_GLOBAL_LOAD_B32 V_LOG + _i, V_LOFF, S_ROWP + 2 * _i, 0
    %assign _q _q + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%endmacro

%macro LOAD_A 1 ; tile
    WAIT_VM
    R4_V_LSHLREV_B32_E32 V_PREV + (%1), R_IMM(9), V_PREV + (%1)
    R4_V_ADD_NC_U32_E32  V_PREV + (%1), R_VSRC(V_H32), V_PREV + (%1)
    WAIT_VA
    %assign _k 0
    %rep 8
    G1250_GLOBAL_LOAD_B128 V_A + 64 * (%1) + 8 * _k, V_PREV + (%1), 8, 64 * _k
    G1250_GLOBAL_LOAD_B128 V_A + 64 * (%1) + 8 * _k + 4, V_PREV + (%1), 8, 64 * _k + 16
    %assign _k _k + 1
    %endrep
%endmacro

%macro ZERO_ACC 1
    %assign _i 0
    %rep 8
    R4_V_MOV_B32_E32     V_ACC + 8 * (%1) + _i, R_IMM(0)
    %assign _i _i + 1
    %endrep
%endmacro

%macro DOT 2 ; tile, block
    G1250_V_WMMA_F32_16X16X32_BF16 V_ACC + 8 * (%1), V_A + 64 * (%1) + 8 * (%2), V_B + 8 * (%2), V_ACC + 8 * (%1)
%endmacro

%macro STORE_LOGITS 1 ; tile
    %assign _i 8 * (%1)
    %rep 8
    R4_V_ADD_F32_E32     V_LOG + _i, R_VSRC(V_ACC + _i), V_LOG + _i
    %assign _i _i + 1
    %endrep
    WAIT_VA
    %assign _i 8 * (%1)
    %rep 8
    R4_S_MOV_B32         S_EXEC_LO, S_MASK + _i
    R4_GLOBAL_STORE_B32  V_LOFF, V_LOG + _i, S_ROWP + 2 * _i, 0
    %assign _i _i + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, R_NEG(1)
%endmacro

; requests %1 .. %1 + 31. The loads of V_PREV are outstanding, followed by %2 loads of V_B. Loads
; with a partial exec mask come after the wait that counts them. s12 = requests left.
%macro PASS 2
    R4_S_SUB_CO_U32      12, 10, R_IMM(%1)
    R4_S_WAIT_LOADCNT    %2
    LOAD_A               0
    R4_S_CMP_GE_U32      12, R_IMM(17)
    R4_S_CBRANCH_SCC1    %%two
    LOAD_LOGITS          %1, 0
    ZERO_ACC             0
    R4_S_WAIT_LOADCNT    0
    %assign _b 0
    %rep 8
    DOT                  0, _b
    %assign _b _b + 1
    %endrep
    times 4 dd V_NOP
    STORE_LOGITS         0
    R4_S_BRANCH          %%done
%%two:
    LOAD_A               1
    LOAD_LOGITS          %1, 0
    LOAD_LOGITS          %1, 1
    ZERO_ACC             0
    ZERO_ACC             1
    R4_S_WAIT_LOADCNT    0
    %assign _b 0
    %rep 8
    DOT                  0, _b
    DOT                  1, _b
    %assign _b _b + 1
    %endrep
    times 4 dd V_NOP
    STORE_LOGITS         0
    STORE_LOGITS         1
%%done:
%endmacro

GFX1250_KERNEL_DESC 256, 288, 0, 256, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s4:5 logits, s6:7 w2, s8:9 w1, s10 c, s11 stride
    R4_S_MOV_B32_LIT     3, 0x3FF
    R4_V_AND_B32_E32     0, 3, 0
    R4_V_AND_B32_E32     V_R4, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 V_R4, R_IMM(2), V_R4
    WAIT_VA
    LOAD_PREV            0
    R4_V_LSHRREV_B32_E32 V_T, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 3, V_T
    G1250_V_BFE_U32      V_H8, R_VSRC(0), R_IMM(4), R_IMM(1)
    R4_V_LSHLREV_B32_E32 V_H32, R_IMM(5), V_H8
    R4_V_LSHLREV_B32_E32 V_BOFF, R_IMM(7), V_R4     ; r * 512
    R4_V_ADD_NC_U32_E32  V_BOFF, R_VSRC(V_H32), V_BOFF
    R4_V_LSHLREV_B32_E32 V_H8, R_IMM(3), V_H8
    WAIT_VA
    R4_S_MUL_I32         2, S_TTMP9, R_IMM(WG_WAVES)
    R4_S_ADD_CO_U32      2, 2, 3                    ; column tile
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        20, 2, R_IMM(13)           ; 16 rows of 512 B
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    %assign _k 0
    %rep 8
    G1250_GLOBAL_LOAD_B128 V_B + 8 * _k, V_BOFF, 6, 64 * _k
    G1250_GLOBAL_LOAD_B128 V_B + 8 * _k + 4, V_BOFF, 6, 64 * _k + 16
    %assign _k _k + 1
    %endrep
    R4_S_LSHL_B32        20, 2, R_IMM(6)
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MUL_LO_U32      V_LOFF, R_VSRC(V_H8), 11
    R4_V_ADD_NC_U32_E32  V_LOFF, R_VSRC(V_R4), V_LOFF
    PASS                 0, 16
    R4_S_CMP_GE_U32      10, R_IMM(33)
    R4_S_CBRANCH_SCC1    .more
    R4_S_ENDPGM
.more:
    LOAD_PREV            32
    PASS                 32, 0
    R4_S_ENDPGM

    times 4096 dd 0xBF800000
