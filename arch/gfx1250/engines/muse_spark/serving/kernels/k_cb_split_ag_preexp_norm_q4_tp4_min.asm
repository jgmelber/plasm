; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_split_ag_preexp_norm_q4_tp4.asm
; Single-Dispatch Fused PreExp F32->BF16 Split + 1-Hop 4-GPU Lamport AG Push
; + Poll + Self-Clear + pre_expert_norm (ZC, eps=1e-5, dim=4096)
; + Mode 0: OCP MXFP4 Quant -> moe_pre_q4[M, 2048] + moe_pre_sc[M, 128]
; + Mode 1: RNE BF16 Pack -> moe_pre_bf16[M, 4096]
;
; Paired with k_cb_router_bucket_fused_tp4.asm (launched nobar in parallel!),
; replaces B5+B6 -> bar -> B7 || B8 with (B5+B8) || (B6+B7):
; eliminates cb_p2p_a traffic, eliminates 62 launches & 62 AQL barriers/step!
;
; Kernarg (128B, 16B-aligned):
; +0x00..+0x1F: u64 ag_inbox[0..3]
; +0x20..+0x3F: u64 _pad_peers[4..7]
; +0x40: u64 rp_in   (f32[M, 1280], ws.rtr_preexp_out)
; +0x48: u64 dst_a   (u8[M, 2048] if mode==0; bf16[M, 4096] if mode==1)
; +0x50: u64 dst_s   (u8[M, 128] if mode==0; unused if mode==1)
; +0x58: u64 norm_w  (bf16[4096], pre_expert_norm, zero-centered)
; +0x60: u32 M       (1..64, works up to 256)
; +0x64: f32 eps     (1e-5f)
; +0x68: u32 mode    (0 = MXFP4, 1 = BF16)
; +0x6C: u32 my_rank (0..3)
; +0x70: u32 ag_slot_off (ag_slot << 26)
; +0x74..+0x7F: u32 _pad[3]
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

; RNE pack 2 F32s -> sanitized BF16 dword (-0.0 -> +0.0). Scratch: v48, v49.
; s30=0x7FFF, s31=0xFFFF0000, s44=0x00008000, s45=0x80000000
%macro PACK_2F32_BF16_SAN 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 48, R_IMM(16), (%2)
    R4_V_AND_B32_E32     48, R_IMM(1), 48
    R4_V_ADD_NC_U32_E32  49, 30, (%2)
    R4_V_ADD_NC_U32_E32  49, R_VSRC(48), 49
    R4_V_LSHRREV_B32_E32 49, R_IMM(16), 49
    R4_V_CMP_NE_U32_E32  44, 49
    R4_V_CNDMASK_B32_E32 49, R_IMM(0), 49

    R4_V_LSHRREV_B32_E32 48, R_IMM(16), (%3)
    R4_V_AND_B32_E32     48, R_IMM(1), 48
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(48), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_CMP_NE_U32_E32  45, (%1)
    R4_V_CNDMASK_B32_E32 (%1), R_IMM(0), (%1)

    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 49
%endmacro

; RNE pack 2 F32s -> BF16 dword. Scratch: v44, v45. s30=0x7FFF, s31=0xFFFF0000
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 44, R_IMM(16), (%2)
    R4_V_AND_B32_E32     44, R_IMM(1), 44
    R4_V_ADD_NC_U32_E32  45, 30, (%2)
    R4_V_ADD_NC_U32_E32  45, R_VSRC(44), 45
    R4_V_LSHRREV_B32_E32 45, R_IMM(16), 45

    R4_V_LSHRREV_B32_E32 44, R_IMM(16), (%3)
    R4_V_AND_B32_E32     44, R_IMM(1), 44
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(44), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 45
%endmacro

GFX1250_KERNEL_DESC 256, 128, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (0..M-1)
    R4_S_LOAD_B256       48, 0, 0                   ; s[48:55] = ag_inbox[0..3]
    R4_S_LOAD_B256       4,  0, 64                  ; s[4:5]=rp_in, s[6:7]=dst_a, s[8:9]=dst_s, s[10:11]=norm_w
    R4_S_LOAD_B256       12, 0, 96                  ; s12=M, s13=eps, s14=mode, s15=my_rank, s16=ag_slot_off
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 12
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 6                    ; s24 = p (wave_id 0..7)
    R4_S_LSHR_B32        20, 24, R_IMM(1)           ; s20 = peer (0..3)
    R4_S_AND_B32         21, 24, R_IMM(1)           ; s21 = half (0..1)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (BF16 offset)

    ; Advance norm_w += p * 1024 and preload into v[32..39]
    R4_S_LSHL_B32        26, 24, R_IMM(10)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_GLOBAL_LOAD_B128  32, 2, 10, 0
    R4_GLOBAL_LOAD_B128  36, 2, 10, 512

    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39800000             ; 1.0f / 4096.0f
    R4_S_MOV_B32_LIT     44, 0x00008000
    R4_S_MOV_B32_LIT     45, 0x80000000

    R4_S_CMP_EQ_U32      20, 15
    R4_S_CBRANCH_SCC0    .poll_remote

    ; ========================================================================
    ; Local waves (peer == my_rank, half = 0 or 1):
    ; Load rp_in[m, 256 + half*512 .. +511], pack -> sanitized BF16 v[40..47],
    ; push to 3 remote peers' ag_inbox, unpack v[40..47] -> F32 v[16..31]!
    ; ========================================================================
    ; rp_in += m * 5120 + 1024 + half * 2048
    R4_S_LSHL_B32        25, 2,  R_IMM(10)          ; m * 1024
    R4_S_LSHL_B32        26, 2,  R_IMM(12)          ; m * 4096
    R4_S_ADD_CO_U32      25, 25, 26                 ; m * 5120
    R4_S_LSHL_B32        26, 21, R_IMM(11)          ; half * 2048
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_MOV_B32_LIT     27, 1024
    R4_S_ADD_CO_U32      25, 25, 27
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 1             ; v3 = lane * 32 (F32 offset)
    R4_GLOBAL_LOAD_B128  16, 3, 4, 0
    R4_GLOBAL_LOAD_B128  20, 3, 4, 16
    R4_GLOBAL_LOAD_B128  24, 3, 4, 1024
    R4_GLOBAL_LOAD_B128  28, 3, 4, 1040
    R4_S_WAIT_LOADCNT    0

    PACK_2F32_BF16_SAN   40, 16, 17
    PACK_2F32_BF16_SAN   41, 18, 19
    PACK_2F32_BF16_SAN   42, 20, 21
    PACK_2F32_BF16_SAN   43, 22, 23
    PACK_2F32_BF16_SAN   44, 24, 25
    PACK_2F32_BF16_SAN   45, 26, 27
    PACK_2F32_BF16_SAN   46, 28, 29
    PACK_2F32_BF16_SAN   47, 30, 31

    ; Push v[40..43] (+0) & v[44..47] (+512) to 3 remote peers
    ; dst_off = ag_slot_off + (my_rank << 24) + (m << 12) + (half << 10) + lane*16
    R4_S_LSHL_B32        25, 15, R_IMM(24)
    R4_S_ADD_CO_U32      25, 25, 16
    R4_S_LSHL_B32        26, 2,  R_IMM(12)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_LSHL_B32        26, 21, R_IMM(10)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_V_ADD_NC_U32_E32  50, 25, 2

    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      15, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .push_sk_%[_p]
    G1250_GLOBAL_STORE_B128_SYS 50, 40, (48 + _p * 2), 0
    G1250_GLOBAL_STORE_B128_SYS 50, 44, (48 + _p * 2), 512
.push_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    ; Unpack v[40..47] -> F32 v[16..31] (bit-exact with 2-kernel BF16 round-trip!)
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (16 + _d*2 + 0), R_IMM(16), (40 + _d)
    R4_V_AND_B32_E32     (16 + _d*2 + 1), 31, (40 + _d)
    %assign _d _d + 1
    %endrep
    R4_S_BRANCH          .sum_sq

    ; ========================================================================
    ; Remote waves (peer != my_rank): Poll own_ag_inbox + Self-Clear
    ; ========================================================================
.poll_remote:
    ; Select own_ag_inbox -> s[4:5]
    R4_S_MOV_B32         4, 48
    R4_S_MOV_B32         5, 49
    R4_S_CMP_EQ_U32      15, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_o2
    R4_S_MOV_B32         4, 50
    R4_S_MOV_B32         5, 51
.chk_o2:
    R4_S_CMP_EQ_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC0    .chk_o3
    R4_S_MOV_B32         4, 52
    R4_S_MOV_B32         5, 53
.chk_o3:
    R4_S_CMP_EQ_U32      15, R_IMM(3)
    R4_S_CBRANCH_SCC0    .own_ok
    R4_S_MOV_B32         4, 54
    R4_S_MOV_B32         5, 55
.own_ok:

    ; own_ag_inbox += ag_slot_off + (peer << 24) + (m << 12) + (half << 10)
    R4_S_LSHL_B32        26, 20, R_IMM(24)
    R4_S_ADD_CO_U32      26, 26, 16
    R4_S_LSHL_B32        27, 2,  R_IMM(12)
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_LSHL_B32        27, 21, R_IMM(10)
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      4,  4,  26
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_MOV_B32_LIT     37, 0x04000000
.spin:
    G1250_GLOBAL_LOAD_B128_SYS 16, 2, 4, 0
    G1250_GLOBAL_LOAD_B128_SYS 20, 2, 4, 512
    R4_S_WAIT_LOADCNT    0

    ; Reduce only the received BF16 words. Signed minimum -32768 is the sentinel.
    dd 0xcc084000 | (48), 0x1a020100 | (16) | ((17) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (49), 0x1a020100 | (18) | ((19) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (48), 0x1a020100 | (48) | ((20) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (49), 0x1a020100 | (49) | ((21) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (48), 0x1a020100 | (48) | ((22) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (49), 0x1a020100 | (49) | ((23) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (48), 0x1a020100 | (49) | ((48) << 9)  ; v_pk_min_i16
    R4_V_LSHLREV_B32_E32 49, R_IMM(16), 48
    R4_V_AND_B32_E32     48, 31, 48
    R4_V_CMP_EQ_U32_E32  45, 49
    R4_S_MOV_B32         38, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  45, 48
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC0    .delay

    ; Self-clear own AG inbox slot back to 0x80008000
    R4_V_MOV_B32_LIT     40, 0x80008000
    R4_V_MOV_B32_LIT     41, 0x80008000
    R4_V_MOV_B32_LIT     42, 0x80008000
    R4_V_MOV_B32_LIT     43, 0x80008000
    G1250_GLOBAL_STORE_B128_SYS 2, 40, 4, 0
    G1250_GLOBAL_STORE_B128_SYS 2, 40, 4, 512

    ; Unpack 8 dwords v[16..23] backwards -> 16 F32s in v[16..31]
    %assign _d 7
    %rep 8
    R4_V_AND_B32_E32     (16 + _d*2 + 1), 31, (16 + _d)
    R4_V_LSHLREV_B32_E32 (16 + _d*2 + 0), R_IMM(16), (16 + _d)
    %assign _d _d - 1
    %endrep
    R4_S_BRANCH          .sum_sq

.delay:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ========================================================================
    ; All 8 waves: ZC pre_expert_norm (dim=4096) + MXFP4 / BF16 Output
    ; ========================================================================
.sum_sq:
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 16
    %rep 16
    R4_V_FMAC_F32_E32    4, R_VSRC(_i), _i
    %assign _i _i + 1
    %endrep

    R4_WAVE32_SUM_F32    4, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st
    R4_V_MOV_B32_E32     6, 24
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_STORE_B32      6, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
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

    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 13, 5                   ; + eps (s13)
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; Drain in-flight push / inbox-clear stores before reusing v[40..47]!
    R4_S_WAIT_STORECNT   0

    %assign _j 0
    %rep 16
    %assign _vw (32 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 44, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     44, 31, _vw
    %endif
    R4_V_ADD_F32_E32     44, R_F1, 44
    R4_V_MUL_F32_E32     (16 + _j), R_VSRC(16 + _j), 5
    R4_V_MUL_F32_E32     (16 + _j), R_VSRC(16 + _j), 44
    %assign _j _j + 1
    %endrep

    R4_S_CMP_EQ_U32      14, R_IMM(0)               ; mode == 0 -> MXFP4
    R4_S_CBRANCH_SCC0    .bf16_out

    ; --- Mode 0: OCP MXFP4 Quant ---
    R4_S_LSHL_B32        25, 2,  R_IMM(11)
    R4_S_LSHL_B32        26, 24, R_IMM(8)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      6,  6,  25                 ; dst_a += m*2048 + p*256
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_S_LSHL_B32        25, 2,  R_IMM(7)
    R4_S_LSHL_B32        26, 24, R_IMM(4)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      8,  8,  25                 ; dst_s += m*128 + p*16
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_MOV_B32_LIT     33, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     34, 0x3E800000
    R4_S_MOV_B32_LIT     35, 0x3F400000
    R4_S_MOV_B32_LIT     36, 0x3FA00000
    R4_S_MOV_B32_LIT     37, 0x3FE00000
    R4_S_MOV_B32_LIT     38, 0x40200000
    R4_S_MOV_B32_LIT     39, 0x40600000
    R4_S_MOV_B32_LIT     40, 0x40A00000
    R4_S_MOV_B32_LIT     41, 254

    R4_V_MOV_B32_E32     50, R_IMM(1)
    R4_V_MOV_B32_E32     51, R_IMM(2)
    R4_V_MOV_B32_E32     52, R_IMM(3)
    R4_V_MOV_B32_E32     53, R_IMM(4)
    R4_V_MOV_B32_E32     54, R_IMM(5)
    R4_V_MOV_B32_E32     55, R_IMM(6)
    R4_V_MOV_B32_E32     56, R_IMM(7)
    R4_V_ADD_NC_U32_E32  57, R_IMM(4), 1
    R4_V_AND_B32_E32     57, R_IMM(31), 57
    R4_V_LSHLREV_B32_E32 57, R_IMM(2), 57
    R4_V_ADD_NC_U32_E32  58, R_IMM(8), 1
    R4_V_AND_B32_E32     58, R_IMM(31), 58
    R4_V_LSHLREV_B32_E32 58, R_IMM(2), 58
    R4_V_ADD_NC_U32_E32  59, R_IMM(12), 1
    R4_V_AND_B32_E32     59, R_IMM(31), 59
    R4_V_LSHLREV_B32_E32 59, R_IMM(2), 59

    R4_V_XOR_B32_E32     6, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_V_XOR_B32_E32     7, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_V_LSHRREV_B32_E32 8, R_IMM(2), 1
    R4_V_AND_B32_E32     9, R_IMM(15), 1

    %assign _c 0
    %rep 2
    R4_V_AND_B32_E32     10, 33, (16 + _c*8 + 0)
    %assign _k 1
    %rep 7
    R4_V_AND_B32_E32     11, 33, (16 + _c*8 + _k)
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    %assign _k _k + 1
    %endrep

    R4_DS_BPERMUTE_B32   11, 6, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_DS_BPERMUTE_B32   11, 7, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11

    R4_V_LSHRREV_B32_E32 12, R_IMM(23), 10
    R4_V_CMP_LT_U32_E32  R_IMM(2), 12
    R4_V_CNDMASK_B32_E32 12, R_VSRC(52), 12
    R4_V_SUB_NC_U32_E32  12, R_VSRC(12), 51
    R4_V_SUB_NC_U32_E32  13, 41, 12
    R4_V_LSHLREV_B32_E32 13, R_IMM(23), 13

    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _k 0
    %rep 8
    R4_V_MUL_F32_E32     44, R_VSRC(13), (16 + _c*8 + _k)
    R4_V_LSHRREV_B32_E32 46, R_IMM(28), 44
    R4_V_AND_B32_E32     46, R_IMM(8), 46
    R4_V_AND_B32_E32     44, 33, 44
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_V_CMP_LT_F32_E32  34, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 50
    R4_V_CMP_LT_F32_E32  35, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 51
    R4_V_CMP_LT_F32_E32  36, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 52
    R4_V_CMP_LT_F32_E32  37, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 53
    R4_V_CMP_LT_F32_E32  38, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 54
    R4_V_CMP_LT_F32_E32  39, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 55
    R4_V_CMP_LT_F32_E32  40, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 56
    R4_V_OR_B32_E32      45, R_VSRC(46), 45
    %if _k > 0
    R4_V_LSHLREV_B32_E32 45, R_IMM(_k * 4), 45
    %endif
    R4_V_OR_B32_E32      14, R_VSRC(14), 45
    %assign _k _k + 1
    %endrep

    R4_GLOBAL_STORE_B32  3, 14, 6, (_c * 128)

    R4_DS_BPERMUTE_B32   45, 57, 12
    R4_DS_BPERMUTE_B32   46, 58, 12
    R4_DS_BPERMUTE_B32   47, 59, 12
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 45, R_IMM(8), 45
    R4_V_LSHLREV_B32_E32 46, R_IMM(16), 46
    R4_V_LSHLREV_B32_E32 47, R_IMM(24), 47
    R4_V_OR_B32_E32      12, R_VSRC(12), 45
    R4_V_OR_B32_E32      12, R_VSRC(12), 46
    R4_V_OR_B32_E32      12, R_VSRC(12), 47

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_STORE_B32  8, 12, 8, (_c * 8)
    R4_S_MOV_B32         S_EXEC_LO, 28
    %assign _c _c + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.bf16_out:
    R4_S_LSHL_B32        25, 2,  R_IMM(13)
    R4_S_LSHL_B32        26, 24, R_IMM(10)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      6,  6,  25                 ; dst_a += m*8192 + p*1024
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    PACK_2F32_BF16 40, 16, 17
    PACK_2F32_BF16 41, 18, 19
    PACK_2F32_BF16 42, 20, 21
    PACK_2F32_BF16 43, 22, 23
    G1250_GLOBAL_STORE_B128 2, 40, 6, 0

    PACK_2F32_BF16 40, 24, 25
    PACK_2F32_BF16 41, 26, 27
    PACK_2F32_BF16 42, 28, 29
    PACK_2F32_BF16 43, 30, 31
    G1250_GLOBAL_STORE_B128 2, 40, 6, 512

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
