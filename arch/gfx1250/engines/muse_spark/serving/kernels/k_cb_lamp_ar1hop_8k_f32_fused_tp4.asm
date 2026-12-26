; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_ar1hop_8k_f32_fused_tp4.asm
; Fused 1-Hop Direct 4-GPU Lamport BF16 8K Broadcast + Parallel 3-Peer Poll
; + Parallel Self-Clear + Deterministic 0..3 AllReduce -> F32[M, 8192]
;
; Replaces k_cb_lamp_bcast8k_bf16 + k_cb_lamp_ar1hop_8k_f32 in DFlash2
; small-batch (c=1..4): 1x XGMI RTT (parallel 3-peer poll), -11 launches/step!
;
; Kernarg (104B):
; +0x00..+0x1F: u64 rs_inbox[0..3]
; +0x20..+0x3F: u64 _pad_peers[4..7]
; +0x40: u64 local_in (cb_p2p_a[my_rank], full bf16[M, 8192])
; +0x48: u64 dst_out (f32[M, 8192], ws.x_norm)
; +0x50: u32 my_rank (0..3)
; +0x54: u32 M (1..64)
; +0x58: u32 rs_slot_off (rs_slot << 26)
; +0x5C: u32 _pad
; +0x60: u64 lamp_err (NULL = no error word; see lamp_err.inc)
;
; Launch: block_x = 128, grid_x = (M * 8) * 128, lds_bytes = 0, vgprs = 48
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/lamp_err.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    G1250_S_WAIT_ALU 0x1f9f   ; gfx1250 hazard: va_vdst(1)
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

; Sanitize -0.0 -> +0.0 across 4 BF16 dwords. Scratch: v36, v37.
; s24=0x0000FFFF, s20=0xFFFF0000, s25=0x00008000, s21=0x80000000
%macro SANITIZE_B128_BF16 1 ; vbase
    %assign _d 0
    %rep 4
    R4_V_AND_B32_E32     36, 24, ((%1) + _d)
    R4_V_CMP_NE_U32_E32  25, 36
    R4_V_CNDMASK_B32_E32 36, R_IMM(0), 36
    R4_V_AND_B32_E32     37, 20, ((%1) + _d)
    R4_V_CMP_NE_U32_E32  21, 37
    R4_V_CNDMASK_B32_E32 37, R_IMM(0), 37
    R4_V_OR_B32_E32      ((%1) + _d), R_VSRC(36), 37
    %assign _d _d + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 104, 0, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = (m << 3) | w
    R4_S_LOAD_B256       48, 0, 0                   ; s[48:55] = rs_inbox[0..3]
    R4_S_LOAD_B128       4,  0, 64                  ; s[4:5]=local_in, s[6:7]=dst_out
    R4_S_LOAD_B128       8,  0, 80                  ; s8=my_rank, s9=M, s10=rs_slot_off, s11=_pad
    LAMP_ERR_LOAD_PTR    0x60                       ; s[64:65] = lamp_err (+0x60, NULL = none)
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        14, 2, R_IMM(3)            ; s14 = m (0..M-1)
    R4_S_AND_B32         15, 2, R_IMM(7)            ; s15 = w (0..7)
    R4_S_CMP_LT_U32      14, 9
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; bf16_chunk_off = (m << 14) + (w << 11) -> s16
    R4_S_LSHL_B32        16, 14, R_IMM(14)
    R4_S_LSHL_B32        17, 15, R_IMM(11)
    R4_S_ADD_CO_U32      16, 16, 17                 ; s16 = m*16384 + w*2048
    R4_S_ADD_CO_U32      4,  4,  16                 ; local_in += bf16_chunk_off
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_LSHL_B32        18, 16, R_IMM(1)           ; f32_chunk_off = m*32768 + w*4096
    R4_S_ADD_CO_U32      6,  6,  18                 ; dst_out += f32_chunk_off
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (BF16 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32 (F32 off)

    ; Step 1: Load local B128 -> v[40..43] (kept intact for entire kernel -> zero WAR hazard!)
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_LOAD_B128  40, 1, 4, 0

    R4_S_MOV_B32_LIT     20, 0xFFFF0000
    R4_S_MOV_B32_LIT     21, 0x80000000
    R4_S_MOV_B32_LIT     24, 0x0000FFFF
    R4_S_MOV_B32_LIT     25, 0x00008000

    ; Precompute all 4 peer inbox offsets in v[28..31] while local_in load is in flight!
    R4_S_ADD_CO_U32      18, 10, 16                 ; rs_slot_off + bf16_chunk_off
    %assign _p 0
    %rep 4
    R4_S_MOV_B32_LIT     19, (_p << 24)
    R4_S_ADD_CO_U32      19, 18, 19
    R4_V_ADD_NC_U32_E32  (28 + _p), 19, 1
    %assign _p _p + 1
    %endrep

    ; Select my_rank push offset into v3
    R4_S_LSHL_B32        19, 8, R_IMM(24)
    R4_S_ADD_CO_U32      19, 18, 19
    R4_V_ADD_NC_U32_E32  3,  19, 1

    R4_S_WAIT_LOADCNT    0
    SANITIZE_B128_BF16   40

    ; Step 2: Push v[40..43] to all 3 remote peers in parallel (B128_SYS)
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      8, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .bcast_skip_%[_p]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS 3, 40, (48 + _p * 2), 0
.bcast_skip_%[_p]:
    %assign _p _p + 1
    %endrep

    ; Step 3: Select own_rs_inbox -> s[4:5] and place local v[40..43] into v[12 + my_rank*4]
    R4_S_MOV_B32         4, 48
    R4_S_MOV_B32         5, 49
    R4_S_CMP_EQ_U32      8, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_o2
    R4_S_MOV_B32         4, 50
    R4_S_MOV_B32         5, 51
.chk_o2:
    R4_S_CMP_EQ_U32      8, R_IMM(2)
    R4_S_CBRANCH_SCC0    .chk_o3
    R4_S_MOV_B32         4, 52
    R4_S_MOV_B32         5, 53
.chk_o3:
    R4_S_CMP_EQ_U32      8, R_IMM(3)
    R4_S_CBRANCH_SCC0    .own_ok
    R4_S_MOV_B32         4, 54
    R4_S_MOV_B32         5, 55
.own_ok:

    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      8, R_IMM(_p)
    R4_S_CBRANCH_SCC0    .cp_sk_%[_p]
    R4_V_MOV_B32_E32     (12 + _p * 4 + 0), R_VSRC(40)
    R4_V_MOV_B32_E32     (12 + _p * 4 + 1), R_VSRC(41)
    R4_V_MOV_B32_E32     (12 + _p * 4 + 2), R_VSRC(42)
    R4_V_MOV_B32_E32     (12 + _p * 4 + 3), R_VSRC(43)
.cp_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_MOV_B32_LIT     22, 0x04000000
    R4_V_MOV_B32_LIT     32, 0x80008000
    R4_V_MOV_B32_LIT     33, 0x80008000
    R4_V_MOV_B32_LIT     34, 0x80008000
    R4_V_MOV_B32_LIT     35, 0x80008000

    ; Step 4: PARALLEL 3-Peer Poll (1x XGMI RTT!) + Parallel Self-Clear!
.spin:
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      8, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .ld_sk_%[_p]
    G1250_GLOBAL_LOAD_B128_SYS (12 + _p * 4), (28 + _p), 4, 0
.ld_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32         23, R_IMM(0)
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      8, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .chk_sk_%[_p]
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 36, R_IMM(16), (12 + _p * 4 + _d)
    R4_V_CMP_EQ_U32_E32  21, 36
    R4_S_OR_B32          23, 23, S_VCC_LO
    R4_V_AND_B32_E32     36, 20, (12 + _p * 4 + _d)
    R4_V_CMP_EQ_U32_E32  21, 36
    R4_S_OR_B32          23, 23, S_VCC_LO
    %assign _d _d + 1
    %endrep
.chk_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_CMP_EQ_U32      23, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dly

    ; Parallel clear of all 3 remote peers' inbox slots
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      8, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .clr_sk_%[_p]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS (28 + _p), 32, 4, 0
.clr_sk_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_BRANCH          .acc

.dly:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      22, 22, R_IMM(1)
    LAMP_POLL_TAIL       22, .spin

.acc:
    ; Deterministic 0..3 F32 reduction -> v[4..11]
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (4 + _j*2 + 0), R_IMM(16), (12 + _j)
    R4_V_AND_B32_E32     (4 + _j*2 + 1), 20, (12 + _j)
    %assign _j _j + 1
    %endrep
    %assign _p 1
    %rep 3
    %assign _j 0
    %rep 4
    R4_V_LSHLREV_B32_E32 36, R_IMM(16), (12 + _p * 4 + _j)
    R4_V_AND_B32_E32     37, 20, (12 + _p * 4 + _j)
    R4_V_ADD_F32_E32     (4 + _j*2 + 0), R_VSRC(4 + _j*2 + 0), 36
    R4_V_ADD_F32_E32     (4 + _j*2 + 1), R_VSRC(4 + _j*2 + 1), 37
    %assign _j _j + 1
    %endrep
    %assign _p _p + 1
    %endrep

    G1250_S_WAIT_ALU 0x8f9f  ; gfx1250 hazard: va_vdst(8)
    G1250_GLOBAL_STORE_B128 2, 4, 6, 0
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128 2, 8, 6, 16
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    LAMP_ERR_EXITS       4, 8, 2, 44, 45
