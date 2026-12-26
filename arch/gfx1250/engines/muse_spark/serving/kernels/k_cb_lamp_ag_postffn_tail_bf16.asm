; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_ag_postffn_tail_bf16.asm
; Zero-Barrier Lamport 8-GPU BF16 AllGather (1024 -> 8192) + Self-Clear
; + post_ffn_norm (ZC_INSCALED, eps=1e-8)
; + ffn_res_gate (in-place x_hidden)
; + OPTIONAL next-layer input_layernorm (ZC, eps=1e-5) -> out_bf16
; Target: gfx1250, Wave32, 256 threads/WG = 1 token = 8192 dims
;
; Kernarg (96B):
; +0x00: u64 own_ag_inbox (ag_inbox[my_rank])
; +0x08: u64 local_in (cb_p2p_a[my_rank], bf16[M, 1024])
; +0x10: u64 x_hidden (f32[M, 8192], updated in-place)
; +0x18: u64 out_bf16 (bf16[M, 8192], next layer's ws.x_bf16)
; +0x20: u64 post_ffn_w (bf16[8192], ZC_INSCALED)
; +0x28: u64 res_gate_w (bf16[8192])
; +0x30: u64 next_inorm_w (bf16[8192] or 0 to skip next-layer input_layernorm)
; +0x38: u32 M (1..1024)
; +0x3C: f32 eps_post (1e-8f)
; +0x40: f32 eps_next (1e-5f)
; +0x44: f32 inv_temp (1.0 / 0.3 = 3.3333333f)
; +0x48: u32 my_rank (0..7)
; +0x4C: u32 ag_slot_off (ag_slot << 24)
; +0x50..+0x5F: u32 _pad[4]
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 60, R_IMM(16), (%2)
    R4_V_AND_B32_E32     60, R_IMM(1), 60
    R4_V_ADD_NC_U32_E32  61, 30, (%2)
    R4_V_ADD_NC_U32_E32  61, R_VSRC(60), 61
    R4_V_LSHRREV_B32_E32 61, R_IMM(16), 61

    R4_V_LSHRREV_B32_E32 60, R_IMM(16), (%3)
    R4_V_AND_B32_E32     60, R_IMM(1), 60
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(60), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 61
%endmacro

%macro WG_REDUCE_SUM_V4 1 ; label_suffix
    R4_WAVE32_SUM_F32    4, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_%1
    R4_V_MOV_B32_E32     6, 24
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_STORE_B32      6, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st_%1:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_BARRIER
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       4,  6, 0
    R4_DS_LOAD_B32       7,  6, 4
    R4_DS_LOAD_B32       8,  6, 8
    R4_DS_LOAD_B32       9,  6, 12
    R4_DS_LOAD_B32       10, 6, 16
    R4_DS_LOAD_B32       11, 6, 20
    R4_DS_LOAD_B32       12, 6, 24
    R4_DS_LOAD_B32       13, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     10, R_VSRC(10), 12
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  10
%endmacro

GFX1250_KERNEL_DESC 256, 96, 32, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=own_ag, s[6:7]=local_in, s[8:9]=x_hidden, s[10:11]=out_bf16
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=post_ffn_w, s[14:15]=res_gate_w, s[16:17]=next_inorm_w, s18=M, s19=eps_post
    R4_S_LOAD_B128       20, 0, 64                  ; s20=eps_next, s21=inv_temp, s22=my_rank, s23=ag_slot_off
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 18
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 6                    ; s24 = p (0..7)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (BF16)
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 1             ; v3 = lane * 32 (F32)

    R4_S_OR_B32          28, 16, 17                 ; s28 = has_next_inorm

    ; Advance pointers
%ifdef MS_SPX_TP4
    R4_S_LSHR_B32        29, 24, R_IMM(1)           ; s29 = peer (0..3)
    R4_S_AND_B32         39, 24, R_IMM(1)           ; s39 = half (0..1)
    R4_S_LSHL_B32        25, 2,  R_IMM(12)          ; s25 = m * 4096
    R4_S_LSHL_B32        26, 39, R_IMM(11)          ; half * 2048
    R4_S_ADD_CO_U32      26, 25, 26
    R4_S_ADD_CO_U32      6,  6,  26                 ; local_in += m * 4096 + half * 2048
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
%else
    R4_S_LSHL_B32        25, 2,  R_IMM(11)          ; m * 2048
    R4_S_ADD_CO_U32      6,  6,  25                 ; local_in += m * 2048
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
%endif

    R4_S_LSHL_B32        26, 2,  R_IMM(15)          ; m * 32768
    R4_S_LSHL_B32        27, 24, R_IMM(12)          ; p * 4096
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_LSHL_B32        26, 2,  R_IMM(14)          ; m * 16384
    R4_S_LSHL_B32        27, 24, R_IMM(11)          ; p * 2048
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 27
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)

    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39000000             ; 1/8192
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F             ; 0.001f

    ; --- Phase 1: Load 4x B128 BF16 (local_in or poll own_ag_inbox + self-clear) ---
%ifdef MS_SPX_TP4
    R4_S_CMP_EQ_U32      29, 22
%else
    R4_S_CMP_EQ_U32      24, 22
%endif
    ; Prefetch post_ffn_w (v[64..79]) + x_hidden (v[80..111]) + res_gate_w (v[112..127]) behind AG load/poll!
    %assign _pc 0
    %rep 4
    R4_GLOBAL_LOAD_B128  (64 + _pc * 4),      2, 12, (_pc * 512)
    R4_GLOBAL_LOAD_B128  (80 + _pc * 8 + 0),  3, 8,  (_pc * 1024 + 0)
    R4_GLOBAL_LOAD_B128  (80 + _pc * 8 + 4),  3, 8,  (_pc * 1024 + 16)
    R4_GLOBAL_LOAD_B128  (112 + _pc * 4),     2, 14, (_pc * 512)
    %assign _pc _pc + 1
    %endrep

    R4_S_CBRANCH_SCC0    .poll_remote

    R4_GLOBAL_LOAD_B128  16, 2, 6, 0
    R4_GLOBAL_LOAD_B128  20, 2, 6, 512
    R4_GLOBAL_LOAD_B128  24, 2, 6, 1024
    R4_GLOBAL_LOAD_B128  28, 2, 6, 1536
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .do_post_norm

.poll_remote:
%ifdef MS_SPX_TP4
    R4_S_LSHL_B32        26, 29, R_IMM(24)
    R4_S_ADD_CO_U32      26, 26, 23
    R4_S_ADD_CO_U32      26, 26, 25
    R4_S_LSHL_B32        27, 39, R_IMM(11)
    R4_S_ADD_CO_U32      26, 26, 27
%else
    R4_S_LSHL_B32        26, 24, R_IMM(22)
    R4_S_ADD_CO_U32      26, 26, 23
    R4_S_ADD_CO_U32      26, 26, 25
%endif
    R4_S_ADD_CO_U32      4,  4,  26
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     37, 0x04000000

.spin:
    G1250_GLOBAL_LOAD_B128_SYS 16, 2, 4, 0
    G1250_GLOBAL_LOAD_B128_SYS 20, 2, 4, 512
    G1250_GLOBAL_LOAD_B128_SYS 24, 2, 4, 1024
    G1250_GLOBAL_LOAD_B128_SYS 28, 2, 4, 1536
    R4_S_WAIT_LOADCNT    0

    ; Packed v_pk_min_i16 sentinel check over v[16..31] (0x8000 = -32768)
    dd 0xcc084000 | (60), 0x1a020100 | (16) | ((17) << 9)
    dd 0xcc084000 | (61), 0x1a020100 | (18) | ((19) << 9)
    %assign _d 4
    %rep 6
    dd 0xcc084000 | (60), 0x1a020100 | (60) | ((16 + _d) << 9)
    dd 0xcc084000 | (61), 0x1a020100 | (61) | ((16 + _d + 1) << 9)
    %assign _d _d + 2
    %endrep
    dd 0xcc084000 | (60), 0x1a020100 | (60) | ((61) << 9)
    R4_V_LSHLREV_B32_E32 61, R_IMM(16), 60
    R4_V_AND_B32_E32     60, 31, 60
    R4_V_CMP_EQ_U32_E32  35, 61
    R4_S_MOV_B32         38, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  35, 60
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC0    .delay

    R4_V_MOV_B32_LIT     56, 0x80008000
    R4_V_MOV_B32_LIT     57, 0x80008000
    R4_V_MOV_B32_LIT     58, 0x80008000
    R4_V_MOV_B32_LIT     59, 0x80008000
    G1250_GLOBAL_STORE_B128_SYS 2, 56, 4, 0
    G1250_GLOBAL_STORE_B128_SYS 2, 56, 4, 512
    G1250_GLOBAL_STORE_B128_SYS 2, 56, 4, 1024
    G1250_GLOBAL_STORE_B128_SYS 2, 56, 4, 1536
    R4_S_BRANCH          .do_post_norm

.delay:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.do_post_norm:
    ; Unpack 16 dwords v[16..31] backwards -> 32 F32s in v[16..47]
    %assign _d 15
    %rep 16
    R4_V_AND_B32_E32     (16 + _d*2 + 1), 31, (16 + _d)
    R4_V_LSHLREV_B32_E32 (16 + _d*2 + 0), R_IMM(16), (16 + _d)
    %assign _d _d - 1
    %endrep

    ; Multiply by (1 + post_ffn_w) and compute sum_sq_post into v4 (post_ffn_w prefetched in v[64..79]!)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _c 0
    %rep 4
    %assign _j 0
    %rep 8
    %assign _vz (16 + _c*8 + _j)
    %assign _vw (64 + _c*4 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 60
    R4_V_FMAC_F32_E32    4, R_VSRC(_vz), _vz
    %assign _j _j + 1
    %endrep
    %assign _c _c + 1
    %endrep

    WG_REDUCE_SUM_V4     post
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 19, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; --- Phase 2: ffn_res_gate + store x_hidden + sum_sq_next ---
    ; (x_hidden in v[80..111] and res_gate_w in v[112..127] already prefetched behind AG poll!)
    R4_V_MOV_B32_E32     4, R_IMM(0)

    %assign _c 0
    %rep 4
    %assign _j 0
    %rep 8
    %assign _vz (16 + _c*8 + _j)
    %assign _vx (80 + _c*8 + _j)
    %assign _vw (112 + _c*4 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_MUL_F32_E32     60, 21, 60
    R4_V_MUL_F32_E32     60, 33, 60
    R4_V_EXP_F32_E32     60, R_VSRC(60)
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_RCP_F32_E32     60, R_VSRC(60)
    R4_V_MUL_F32_E32     61, R_VSRC(60), 60
    R4_V_SUB_F32_E32     61, R_F1, 61
    R4_V_MAX_NUM_F32_E32 61, 34, 61
    R4_V_RSQ_F32_E32     62, R_VSRC(61)
    R4_V_MUL_F32_E32     61, R_VSRC(61), 62
    R4_V_MUL_F32_E32     _vz, R_VSRC(_vz), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(61), _vx
    R4_V_FMAC_F32_E32    _vx, R_VSRC(60), _vz
    R4_V_MOV_B32_E32     _vz, R_VSRC(_vx)
    R4_V_FMAC_F32_E32    4, R_VSRC(_vz), _vz
    %assign _j _j + 1
    %endrep

    G1250_GLOBAL_STORE_B128 3, (16 + _c*8 + 0), 8, (_c * 1024 + 0)
    G1250_GLOBAL_STORE_B128 3, (16 + _c*8 + 4), 8, (_c * 1024 + 16)
    %assign _c _c + 1
    %endrep

    R4_S_CMP_EQ_U32      28, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_BARRIER
    WG_REDUCE_SUM_V4     next
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 20, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    %assign _b 0
    %rep 2
    R4_GLOBAL_LOAD_B128  48, 2, 16, ((_b * 2 + 0) * 512)
    R4_GLOBAL_LOAD_B128  52, 2, 16, ((_b * 2 + 1) * 512)
    R4_S_WAIT_LOADCNT    0

    %assign _k 0
    %rep 2
    %assign _c (_b * 2 + _k)
    %assign _j 0
    %rep 8
    %assign _vx (16 + _c*8 + _j)
    %assign _vw (48 + _k*4 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 60
    %assign _j _j + 1
    %endrep

    PACK_2F32_BF16 56, (16 + _c*8 + 0), (16 + _c*8 + 1)
    PACK_2F32_BF16 57, (16 + _c*8 + 2), (16 + _c*8 + 3)
    PACK_2F32_BF16 58, (16 + _c*8 + 4), (16 + _c*8 + 5)
    PACK_2F32_BF16 59, (16 + _c*8 + 6), (16 + _c*8 + 7)
    G1250_GLOBAL_STORE_B128 2, 56, 10, (_c * 512)
    %assign _k _k + 1
    %endrep
    %assign _b _b + 1
    %endrep

.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
