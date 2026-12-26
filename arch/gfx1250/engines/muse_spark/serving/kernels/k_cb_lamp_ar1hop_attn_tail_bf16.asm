; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_ar1hop_attn_tail_bf16.asm
; 1-Hop Direct 4-GPU Lamport BF16 AllReduce + Self-Clear
; + post_attn_norm (weightless, eps=1e-8)
; + res_gate_attn (in-place x_hidden)
; + pre_ffn_norm (ZC, eps=1e-5) -> x_bf16
; Target: gfx1250, Wave32, 256 threads/WG = 1 token = 8192 dims (M <= 64)
;
; Kernarg (80B, identical ABI to k_cb_lamp_ag_attn_tail_bf16.asm):
; +0x00: u64 own_rs_inbox (cb_lamp_rs[my_rank])
; +0x08: u64 local_in (cb_p2p_a[my_rank], full bf16[M, 8192])
; +0x10: u64 x_hidden (f32[M, 8192], updated in-place)
; +0x18: u64 out_bf16 (bf16[M, 8192], pre_ffn_norm output -> ws.x_bf16)
; +0x20: u64 res_gate_w (bf16[8192])
; +0x28: u64 pre_ffn_w (bf16[8192], zero-centered)
; +0x30: u32 M (1..64)
; +0x34: f32 eps_post (1e-8f)
; +0x38: f32 eps_pre (1e-5f)
; +0x3C: f32 inv_temp (1.0 / 0.3 = 3.3333333f)
; +0x40: u32 my_rank (0..3)
; +0x44: u32 rs_slot_off (rs_slot << 26)
; +0x48..+0x4F: u32 _pad[2]
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 80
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

; Poll 4 peers for chunk _c (0..3, byte offset _c * 512), clear remote slots, det-reduce 0..3 -> v[16+_c*8..23+_c*8]
%macro POLL_REDUCE_CHUNK 1 ; _c (0..3)
    R4_S_MOV_B32_LIT     37, 0x04000000
.spin_c%1:
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      20, R_IMM(_p)
    R4_S_CBRANCH_SCC0    .ld_r_%1_%[_p]
    R4_GLOBAL_LOAD_B128  (48 + _p * 4), 2, 6, ((%1) * 512)
    R4_S_BRANCH          .ld_d_%1_%[_p]
.ld_r_%1_%[_p]:
    G1250_GLOBAL_LOAD_B128_SYS (48 + _p * 4), (68 + _p), 4, ((%1) * 512)
.ld_d_%1_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32         38, R_IMM(0)
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      20, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .chk_ok_%1_%[_p]
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 72, R_IMM(16), (48 + _p * 4 + _d)
    R4_V_CMP_EQ_U32_E32  35, 72
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_V_AND_B32_E32     72, 31, (48 + _p * 4 + _d)
    R4_V_CMP_EQ_U32_E32  35, 72
    R4_S_OR_B32          38, 38, S_VCC_LO
    %assign _d _d + 1
    %endrep
.chk_ok_%1_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dly_c%1

    ; Immediately clear all 3 remote peers' RS inbox slots back to 0x80008000!
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      20, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .clr_sk_%1_%[_p]
    G1250_GLOBAL_STORE_B128_SYS (68 + _p), 64, 4, ((%1) * 512)
.clr_sk_%1_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_BRANCH          .acc_c%1

.dly_c%1:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_c%1
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.acc_c%1:
    ; Deterministic 0..3 F32 reduction directly into v[16 + _c*8 .. 23 + _c*8]
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (16 + (%1)*8 + _j*2 + 0), R_IMM(16), (48 + _j)
    R4_V_AND_B32_E32     (16 + (%1)*8 + _j*2 + 1), 31, (48 + _j)
    %assign _j _j + 1
    %endrep
    %assign _p 1
    %rep 3
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 72, R_IMM(16), (48 + _p * 4 + _j)
    R4_V_AND_B32_E32     73, 31, (48 + _p * 4 + _j)
    R4_V_ADD_F32_E32     (16 + (%1)*8 + _j*2 + 0), R_VSRC(16 + (%1)*8 + _j*2 + 0), 72
    R4_V_ADD_F32_E32     (16 + (%1)*8 + _j*2 + 1), R_VSRC(16 + (%1)*8 + _j*2 + 1), 73
    %assign _j _j + 1
    %endrep
    %assign _p _p + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 80, 32, 80, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (0..M-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=own_rs, s[6:7]=local_in, s[8:9]=x_hidden, s[10:11]=out_bf16
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=res_gate_w, s[14:15]=pre_ffn_w, s16=M, s17=eps_post, s18=eps_pre, s19=inv_temp
    R4_S_LOAD_B64        20, 0, 64                  ; s20=my_rank, s21=rs_slot_off
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 6                    ; s24 = wave w (0..7)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (BF16 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 1             ; v3 = lane * 32 (F32 offset)

    ; Advance local_in, x_hidden, out_bf16, weights for token m and wave w (0..7)
    R4_S_LSHL_B32        25, 2,  R_IMM(14)          ; m * 16384
    R4_S_LSHL_B32        27, 24, R_IMM(11)          ; w * 2048
    R4_S_ADD_CO_U32      26, 25, 27                 ; s26 = m*16384 + w*2048
    R4_S_ADD_CO_U32      6,  6,  26                 ; local_in += m*16384 + w*2048
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 26                 ; out_bf16 += m*16384 + w*2048
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      12, 12, 27                 ; res_gate_w += w*2048
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 27                 ; pre_ffn_w += w*2048
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    R4_S_LSHL_B32        28, 2,  R_IMM(15)          ; m * 32768
    R4_S_LSHL_B32        29, 24, R_IMM(12)          ; w * 4096
    R4_S_ADD_CO_U32      28, 28, 29
    R4_S_ADD_CO_U32      8,  8,  28                 ; x_hidden += m*32768 + w*4096
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; Precompute 4 peer RS inbox offsets in v[68..71]: rs_slot_off + (p << 24) + m*16384 + w*2048 + lane*16
    R4_S_ADD_CO_U32      25, 21, 26                 ; s25 = rs_slot_off + m*16384 + w*2048
    %assign _p 0
    %rep 4
    R4_S_MOV_B32_LIT     28, (_p << 24)
    R4_S_ADD_CO_U32      28, 25, 28
    R4_V_ADD_NC_U32_E32  (68 + _p), 28, 2
    %assign _p _p + 1
    %endrep

    ; Constants + sentinel clear payload in v[64..67]
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39000000             ; 1.0f / 8192.0f
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F             ; 0.001f
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_V_MOV_B32_LIT     64, 0x80008000
    R4_V_MOV_B32_LIT     65, 0x80008000
    R4_V_MOV_B32_LIT     66, 0x80008000
    R4_V_MOV_B32_LIT     67, 0x80008000

    ; --- Phase 1: 1-Hop Poll + Clear + Deterministic 0..3 Reduction -> F32 v[16..47] ---
    POLL_REDUCE_CHUNK    0
    POLL_REDUCE_CHUNK    1
    POLL_REDUCE_CHUNK    2
    POLL_REDUCE_CHUNK    3

    ; Compute sum_sq_post into v4
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 16
    %rep 32
    R4_V_FMAC_F32_E32    4, R_VSRC(_i), _i
    %assign _i _i + 1
    %endrep

    WG_REDUCE_SUM_V4     post
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 17, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; --- Phase 2: post_attn_norm + res_gate_attn + store x_hidden + sum_sq_pre ---
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_WAIT_STORECNT   0

    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  48, 3, 8,  (_c * 1024 + 0)
    R4_GLOBAL_LOAD_B128  52, 3, 8,  (_c * 1024 + 16)
    R4_GLOBAL_LOAD_B128  56, 2, 12, (_c * 512)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    %assign _vy (16 + _c*8 + _j)
    %assign _vx (48 + _j)
    %assign _vw (56 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_MUL_F32_E32     60, 19, 60
    R4_V_MUL_F32_E32     60, 33, 60
    R4_V_EXP_F32_E32     60, R_VSRC(60)
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_RCP_F32_E32     60, R_VSRC(60)
    R4_V_MUL_F32_E32     61, R_VSRC(60), 60
    R4_V_SUB_F32_E32     61, R_F1, 61
    R4_V_MAX_NUM_F32_E32 61, 34, 61
    R4_V_RSQ_F32_E32     62, R_VSRC(61)
    R4_V_MUL_F32_E32     61, R_VSRC(61), 62
    R4_V_MUL_F32_E32     _vy, R_VSRC(_vy), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(61), _vx
    R4_V_FMAC_F32_E32    _vx, R_VSRC(60), _vy
    R4_V_MOV_B32_E32     _vy, R_VSRC(_vx)
    R4_V_FMAC_F32_E32    4, R_VSRC(_vy), _vy
    %assign _j _j + 1
    %endrep

    G1250_GLOBAL_STORE_B128 3, (16 + _c*8 + 0), 8, (_c * 1024 + 0)
    G1250_GLOBAL_STORE_B128 3, (16 + _c*8 + 4), 8, (_c * 1024 + 16)
    %assign _c _c + 1
    %endrep

    R4_S_BARRIER
    WG_REDUCE_SUM_V4     pre
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 18, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; --- Phase 3: pre_ffn_norm (ZC) -> RNE BF16 -> out_bf16 ---
    %assign _b 0
    %rep 2
    R4_GLOBAL_LOAD_B128  48, 2, 14, ((_b * 2 + 0) * 512)
    R4_GLOBAL_LOAD_B128  52, 2, 14, ((_b * 2 + 1) * 512)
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

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
