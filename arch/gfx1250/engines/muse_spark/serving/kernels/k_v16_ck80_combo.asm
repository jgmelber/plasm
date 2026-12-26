; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_norm_scatter_ar1hop_4k_bf16.asm
; Fused Post-Expert ZC_INSCALED RMSNorm + Deterministic Weighted MoE Scatter
; + 1-Hop Direct 4-GPU 4K Broadcast Push + Poll + Self-Clear + AllReduce!
;
; Batches all active local routes (up to 8):
;   Phase 1: Issue 4x B128 loads for ALL local routes into v[64..191], ONE WAIT_LOADCNT 0
;   Phase 2: Multiply by eff_w, wave-reduce squares, DS_STORE all routes, ONE S_BARRIER
;   Phase 3: DS_LOAD wave sums, normalize & fmac in exact ascending k=0..7 order (bit-exact!)
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 256, vgprs = 192
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PACK_2F32_BF16_SAN 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%2)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 38, (%2)
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15
    R4_V_CMP_NE_U32_E32  44, 15
    R4_V_CNDMASK_B32_E32 15, R_IMM(0), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%3)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  (%1), 38, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(14), (%1)
    R4_V_AND_B32_E32     (%1), 39, (%1)
    R4_V_CMP_NE_U32_E32  45, (%1)
    R4_V_CNDMASK_B32_E32 (%1), R_IMM(0), (%1)

    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 15
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%2)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 38, (%2)
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%3)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  (%1), 38, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(14), (%1)
    R4_V_AND_B32_E32     (%1), 39, (%1)

    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 15
%endmacro

    dd 256                                          ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                            ; +0x04: private_segment_fixed_size
    dd 128                                          ; +0x08: kernarg_size
    dd 0                                            ; +0x0C: reserved
    dq 256                                          ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                                   ; +0x18..+0x2B: reserved
    dd ((((_code_end - _code_start) + 127) / 128) << 4) ; +0x2C: compute_pgm_rsrc3 (inst_pref_size)
    dd (0xE00F0000 | ((192 - 1) / 16))              ; +0x30: compute_pgm_rsrc1 (gfx1250 gran=16)
    dd (0x00000004 | 0x80)                          ; +0x34: compute_pgm_rsrc2
    dw 0x0408                                       ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                                    ; +0x3A..+0x3F: reserved
times (256 - 64) db 0
_code_start:

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (0..M-1)
    R4_S_LOAD_B256       48, 0, 0                   ; s[48:55] = rs_inbox[0..3]
    R4_S_LOAD_B256       4,  0, 64                  ; s[4:5]=dst_out, s[6:7]=tile_dn, s[8:9]=slots, s[10:11]=weights
    R4_S_LOAD_B256       12, 0, 96                  ; s[12:13]=w_bf16, s14=M, s15=eps, s16=my_rank, s17=rs_slot_off
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_S_MOV_B32         42, 16                     ; s42 = my_rank
    R4_S_MOV_B32         43, 17                     ; s43 = rs_slot_off

    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 46, 12                   ; s46 = p (wave_id 0..7)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = p * 4 (LDS store off)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = 0

    R4_S_LSHL_B32        32, 2, R_IMM(5)
    R4_S_ADD_CO_U32      8,  8,  32
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B256       16, 8,  0
    R4_S_LOAD_B256       24, 10, 0

    R4_S_LSHL_B32        32, 2,  R_IMM(13)
    R4_S_LSHL_B32        33, 46, R_IMM(10)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      4,  4,  32
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_LSHL_B32        33, 46, R_IMM(11)
    R4_S_ADD_CO_U32      6,  6,  33
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 3             ; v1 = lane * 32 (F32)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 3             ; v2 = lane * 16 (BF16)

    R4_S_MOV_B32_LIT     38, 0x00007FFF
    R4_S_MOV_B32_LIT     39, 0xFFFF0000
    R4_S_MOV_B32_LIT     40, 0x39800000             ; 1.0f / 4096.0f
    R4_S_MOV_B32_LIT     44, 0x00008000
    R4_S_MOV_B32_LIT     45, 0x80000000

    ; Zero accumulators v[48..63]
    %assign _a 48
    %rep 16
    R4_V_MOV_B32_E32     _a, R_IMM(0)
    %assign _a _a + 1
    %endrep
    R4_S_WAIT_KMCNT      0

    ; A half has no local slot iff the sign bit survives an AND (s45 == 0x80000000).
    R4_S_AND_B32         32, 16, 17
    R4_S_AND_B32         33, 20, 21
    R4_S_AND_B32         34, 18, 19
    R4_S_AND_B32         35, 22, 23
    R4_S_AND_B32         32, 32, 34
    R4_S_AND_B32         33, 33, 35
    R4_S_AND_B32         34, 32, 33
    R4_S_CMP_LT_U32      34, 45
    R4_S_CBRANCH_SCC0    .do_ar

    ; Phase 1: Issue w_bf16 AND ALL active local routes' 4x B128 loads IN FLIGHT TOGETHER!
    R4_GLOBAL_LOAD_B128  16, 2, 12, 0               ; half 0 (8 BF16s)
    R4_GLOBAL_LOAD_B128  20, 2, 12, 512             ; half 1 (8 BF16s)

    %assign _k 0
    %rep 8
    R4_S_CMP_LT_U32      (16 + _k), 45
    R4_S_CBRANCH_SCC0    .ld_skip_%+_k
    R4_S_LSHL_B32        35, (16 + _k), R_IMM(14)   ; slot * 16384
    R4_S_ADD_CO_U32      36, 6, 35
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  (64 + _k*16 + 0),  1, 36, 0
    R4_GLOBAL_LOAD_B128  (64 + _k*16 + 4),  1, 36, 16
    R4_GLOBAL_LOAD_B128  (64 + _k*16 + 8),  1, 36, 1024
    R4_GLOBAL_LOAD_B128  (64 + _k*16 + 12), 1, 36, 1040
.ld_skip_%+_k:
    %assign _k _k + 1
    %endrep

    ; ONE SINGLE HBM/L2 WAIT for w_bf16 + ALL local routes!
    R4_S_WAIT_LOADCNT    0

    ; Unpack 16 eff_w = (1.0f + w_bf16) into v[32..47]
    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (32 + _d*2 + 0), R_IMM(16), (16 + _d)
    R4_V_AND_B32_E32     (32 + _d*2 + 1), 39, (16 + _d)
    R4_V_ADD_F32_E32     (32 + _d*2 + 0), R_F1, (32 + _d*2 + 0)
    R4_V_ADD_F32_E32     (32 + _d*2 + 1), R_F1, (32 + _d*2 + 1)
    %assign _d _d + 1
    %endrep

    ; Phase 2: Multiply by eff_w, compute sum-of-squares + 4x DPP + issue ALL DS_BPERMUTE_B32
    ; Uses v[4..11] for per-route partial sums, v[16..23] for bpermute results, v14=64 (lane 16*4)
    R4_V_MOV_B32_E32     14, R_IMM(64)
    %assign _k 0
    %rep 8
    R4_S_CMP_LT_U32      (16 + _k), 45
    R4_S_CBRANCH_SCC0    .sq_skip_%+_k
    R4_V_MOV_B32_E32     (4 + _k), R_IMM(0)
    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (64 + _k*16 + _i), R_VSRC(64 + _k*16 + _i), (32 + _i)
    R4_V_FMAC_F32_E32    (4 + _k), R_VSRC(64 + _k*16 + _i), (64 + _k*16 + _i)
    %assign _i _i + 1
    %endrep
    R4_V_ADD_F32_DPP     (4 + _k), (4 + _k), (4 + _k), 0x00B1
    R4_V_ADD_F32_DPP     (4 + _k), (4 + _k), (4 + _k), 0x004E
    R4_V_ADD_F32_DPP     (4 + _k), (4 + _k), (4 + _k), 0x0164
    R4_V_ADD_F32_DPP     (4 + _k), (4 + _k), (4 + _k), 0x0168
    R4_DS_BPERMUTE_B32   (16 + _k), 14, (4 + _k)
.sq_skip_%+_k:
    %assign _k _k + 1
    %endrep

    ; ONE SINGLE DS WAIT for ALL active routes' bpermutes!
    R4_S_WAIT_DSCNT      0

    ; ONE SINGLE lane==0 mask to add cross-half subtotals and DS_STORE ALL active routes' wave sums!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_all
    %assign _k 0
    %rep 8
    R4_S_CMP_LT_U32      (16 + _k), 45
    R4_S_CBRANCH_SCC0    .st_skip_%+_k
    R4_V_ADD_F32_E32     (4 + _k), R_VSRC(4 + _k), (16 + _k)
    R4_DS_STORE_B32      12, (4 + _k), (_k * 32)
.st_skip_%+_k:
    %assign _k _k + 1
    %endrep
.sk_st_all:
    R4_S_MOV_B32         S_EXEC_LO, 41

    ; ONE SINGLE LDS WAIT + ONE SINGLE WORKGROUP BARRIER for ALL local routes!
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Phase 3: Batched DS_LOAD of wave sums in two halves (k=0..3, then k=4..7) into v[16..47]
    ; (eff_w in v[32..47] is dead!). Strict ascending k=0..7 fmac order -> 100% bit-exact!
    R4_S_CMP_LT_U32      32, 45
    R4_S_CBRANCH_SCC0    .p3_hi

    %assign _k 0
    %rep 4
    R4_S_CMP_LT_U32      (16 + _k), 45
    R4_S_CBRANCH_SCC0    .ldlo_skip_%+_k
    R4_DS_LOAD_B128      (16 + _k*8 + 0), 13, (_k * 32)
    R4_DS_LOAD_B128      (16 + _k*8 + 4), 13, (_k * 32 + 16)
.ldlo_skip_%+_k:
    %assign _k _k + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    %assign _k 0
    %rep 4
    R4_S_CMP_LT_U32      (16 + _k), 45
    R4_S_CBRANCH_SCC0    .acclo_skip_%+_k
    %assign _b (16 + _k*8)
    R4_V_ADD_F32_E32     (_b+0), R_VSRC(_b+0), (_b+1)
    R4_V_ADD_F32_E32     (_b+2), R_VSRC(_b+2), (_b+3)
    R4_V_ADD_F32_E32     (_b+4), R_VSRC(_b+4), (_b+5)
    R4_V_ADD_F32_E32     (_b+6), R_VSRC(_b+6), (_b+7)
    R4_V_ADD_F32_E32     (_b+0), R_VSRC(_b+0), (_b+2)
    R4_V_ADD_F32_E32     (_b+4), R_VSRC(_b+4), (_b+6)
    R4_V_ADD_F32_E32     (_b+0), R_VSRC(_b+0), (_b+4)
    R4_V_MUL_F32_E32     5, 40, (_b+0)
    R4_V_ADD_F32_E32     5, 15, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)
    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (64 + _k*16 + _i), R_VSRC(64 + _k*16 + _i), 5
    R4_V_FMAC_F32_E32    (48 + _i), (24 + _k), (64 + _k*16 + _i)
    %assign _i _i + 1
    %endrep
.acclo_skip_%+_k:
    %assign _k _k + 1
    %endrep

.p3_hi:
    R4_S_CMP_LT_U32      33, 45
    R4_S_CBRANCH_SCC0    .do_ar

    %assign _k 4
    %rep 4
    R4_S_CMP_LT_U32      (16 + _k), 45
    R4_S_CBRANCH_SCC0    .ldhi_skip_%+_k
    R4_DS_LOAD_B128      (16 + (_k-4)*8 + 0), 13, (_k * 32)
    R4_DS_LOAD_B128      (16 + (_k-4)*8 + 4), 13, (_k * 32 + 16)
.ldhi_skip_%+_k:
    %assign _k _k + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    %assign _k 4
    %rep 4
    R4_S_CMP_LT_U32      (16 + _k), 45
    R4_S_CBRANCH_SCC0    .acchi_skip_%+_k
    %assign _b (16 + (_k-4)*8)
    R4_V_ADD_F32_E32     (_b+0), R_VSRC(_b+0), (_b+1)
    R4_V_ADD_F32_E32     (_b+2), R_VSRC(_b+2), (_b+3)
    R4_V_ADD_F32_E32     (_b+4), R_VSRC(_b+4), (_b+5)
    R4_V_ADD_F32_E32     (_b+6), R_VSRC(_b+6), (_b+7)
    R4_V_ADD_F32_E32     (_b+0), R_VSRC(_b+0), (_b+2)
    R4_V_ADD_F32_E32     (_b+4), R_VSRC(_b+4), (_b+6)
    R4_V_ADD_F32_E32     (_b+0), R_VSRC(_b+0), (_b+4)
    R4_V_MUL_F32_E32     5, 40, (_b+0)
    R4_V_ADD_F32_E32     5, 15, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)
    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (64 + _k*16 + _i), R_VSRC(64 + _k*16 + _i), 5
    R4_V_FMAC_F32_E32    (48 + _i), (24 + _k), (64 + _k*16 + _i)
    %assign _i _i + 1
    %endrep
.acchi_skip_%+_k:
    %assign _k _k + 1
    %endrep

.do_ar:
    ; 1-hop 4-GPU Lamport AllReduce with packed-min sentinel polling
    PACK_2F32_BF16_SAN 16, 48, 49
    PACK_2F32_BF16_SAN 17, 50, 51
    PACK_2F32_BF16_SAN 18, 52, 53
    PACK_2F32_BF16_SAN 19, 54, 55
    PACK_2F32_BF16_SAN 20, 56, 57
    PACK_2F32_BF16_SAN 21, 58, 59
    PACK_2F32_BF16_SAN 22, 60, 61
    PACK_2F32_BF16_SAN 23, 62, 63

    R4_S_LSHL_B32        32, 2,  R_IMM(13)
    R4_S_LSHL_B32        33, 46, R_IMM(10)
    R4_S_ADD_CO_U32      33, 32, 33
    R4_S_ADD_CO_U32      33, 33, 43

    R4_S_LSHL_B32        32, 42, R_IMM(24)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_V_ADD_NC_U32_E32  24, 32, 2

    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      42, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .bcast_skip_%[_p]
    G1250_GLOBAL_STORE_B128_SYS 24, 16, (48 + _p * 2), 0
    G1250_GLOBAL_STORE_B128_SYS 24, 20, (48 + _p * 2), 512
.bcast_skip_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_MOV_B32         6, 48
    R4_S_MOV_B32         7, 49
    R4_S_CMP_EQ_U32      42, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_o2
    R4_S_MOV_B32         6, 50
    R4_S_MOV_B32         7, 51
.chk_o2:
    R4_S_CMP_EQ_U32      42, R_IMM(2)
    R4_S_CBRANCH_SCC0    .chk_o3
    R4_S_MOV_B32         6, 52
    R4_S_MOV_B32         7, 53
.chk_o3:
    R4_S_CMP_EQ_U32      42, R_IMM(3)
    R4_S_CBRANCH_SCC0    .own_ok
    R4_S_MOV_B32         6, 54
    R4_S_MOV_B32         7, 55
.own_ok:

    R4_V_MOV_B32_LIT     28, 0x80008000
    R4_V_MOV_B32_LIT     29, 0x80008000
    R4_V_MOV_B32_LIT     30, 0x80008000
    R4_V_MOV_B32_LIT     31, 0x80008000

    %assign _p 0
    %rep 4
    R4_S_MOV_B32_LIT     34, (_p << 24)
    R4_S_ADD_CO_U32      34, 33, 34
    R4_V_ADD_NC_U32_E32  (4 + _p), 34, 2
    %assign _p _p + 1
    %endrep

    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      42, R_IMM(_p)
    R4_S_CBRANCH_SCC0    .cp0_sk_%[_p]
    R4_V_MOV_B32_E32     (32 + _p * 4 + 0), R_VSRC(16)
    R4_V_MOV_B32_E32     (32 + _p * 4 + 1), R_VSRC(17)
    R4_V_MOV_B32_E32     (32 + _p * 4 + 2), R_VSRC(18)
    R4_V_MOV_B32_E32     (32 + _p * 4 + 3), R_VSRC(19)
.cp0_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_MOV_B32_LIT     35, 0x04000000
.spin_h0:
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      42, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .ld0_sk_%[_p]
    G1250_GLOBAL_LOAD_B128_SYS (32 + _p * 4), (4 + _p), 6, 0
.ld0_sk_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; Reduce only the received BF16 words. Signed minimum -32768 is the sentinel.
    R4_V_MOV_B32_E32 14, R_IMM(0)
    R4_V_MOV_B32_E32 15, R_IMM(0)
    R4_S_CMP_EQ_U32 42, R_IMM(0)
    R4_S_CBRANCH_SCC1 .skip_min0_0
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((32) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((33) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((34) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((35) << 9)  ; v_pk_min_i16
.skip_min0_0:
    R4_S_CMP_EQ_U32 42, R_IMM(1)
    R4_S_CBRANCH_SCC1 .skip_min0_1
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((36) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((37) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((38) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((39) << 9)  ; v_pk_min_i16
.skip_min0_1:
    R4_S_CMP_EQ_U32 42, R_IMM(2)
    R4_S_CBRANCH_SCC1 .skip_min0_2
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((40) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((41) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((42) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((43) << 9)  ; v_pk_min_i16
.skip_min0_2:
    R4_S_CMP_EQ_U32 42, R_IMM(3)
    R4_S_CBRANCH_SCC1 .skip_min0_3
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((44) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((45) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((46) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((47) << 9)  ; v_pk_min_i16
.skip_min0_3:
    dd 0xcc084000 | (14), 0x1a020100 | (15) | ((14) << 9)  ; v_pk_min_i16
    R4_V_LSHLREV_B32_E32 15, R_IMM(16), 14
    R4_V_AND_B32_E32     14, 39, 14
    R4_V_CMP_EQ_U32_E32  45, 15
    R4_S_MOV_B32         36, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  45, 14
    R4_S_OR_B32          36, 36, S_VCC_LO
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .clr_h0
    R4_S_NOP             15
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_h0
    R4_S_BRANCH          .timeout_exit

.clr_h0:
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      42, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .clr0_sk_%[_p]
    G1250_GLOBAL_STORE_B128_SYS (4 + _p), 28, 6, 0
.clr0_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (48 + _d*2 + 0), R_IMM(16), (32 + _d)
    R4_V_AND_B32_E32     (48 + _d*2 + 1), 39, (32 + _d)
    %assign _d _d + 1
    %endrep
    %assign _p 1
    %rep 3
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), (32 + _p * 4 + _d)
    R4_V_AND_B32_E32     15, 39, (32 + _p * 4 + _d)
    R4_V_ADD_F32_E32     (48 + _d*2 + 0), R_VSRC(48 + _d*2 + 0), 14
    R4_V_ADD_F32_E32     (48 + _d*2 + 1), R_VSRC(48 + _d*2 + 1), 15
    %assign _d _d + 1
    %endrep
    %assign _p _p + 1
    %endrep

    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      42, R_IMM(_p)
    R4_S_CBRANCH_SCC0    .cp1_sk_%[_p]
    R4_V_MOV_B32_E32     (32 + _p * 4 + 0), R_VSRC(20)
    R4_V_MOV_B32_E32     (32 + _p * 4 + 1), R_VSRC(21)
    R4_V_MOV_B32_E32     (32 + _p * 4 + 2), R_VSRC(22)
    R4_V_MOV_B32_E32     (32 + _p * 4 + 3), R_VSRC(23)
.cp1_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    R4_S_MOV_B32_LIT     35, 0x04000000
.spin_h1:
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      42, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .ld1_sk_%[_p]
    G1250_GLOBAL_LOAD_B128_SYS (32 + _p * 4), (4 + _p), 6, 512
.ld1_sk_%[_p]:
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; Reduce only the received BF16 words. Signed minimum -32768 is the sentinel.
    R4_V_MOV_B32_E32 14, R_IMM(0)
    R4_V_MOV_B32_E32 15, R_IMM(0)
    R4_S_CMP_EQ_U32 42, R_IMM(0)
    R4_S_CBRANCH_SCC1 .skip_min1_0
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((32) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((33) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((34) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((35) << 9)  ; v_pk_min_i16
.skip_min1_0:
    R4_S_CMP_EQ_U32 42, R_IMM(1)
    R4_S_CBRANCH_SCC1 .skip_min1_1
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((36) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((37) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((38) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((39) << 9)  ; v_pk_min_i16
.skip_min1_1:
    R4_S_CMP_EQ_U32 42, R_IMM(2)
    R4_S_CBRANCH_SCC1 .skip_min1_2
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((40) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((41) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((42) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((43) << 9)  ; v_pk_min_i16
.skip_min1_2:
    R4_S_CMP_EQ_U32 42, R_IMM(3)
    R4_S_CBRANCH_SCC1 .skip_min1_3
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((44) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((45) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (14), 0x1a020100 | (14) | ((46) << 9)  ; v_pk_min_i16
    dd 0xcc084000 | (15), 0x1a020100 | (15) | ((47) << 9)  ; v_pk_min_i16
.skip_min1_3:
    dd 0xcc084000 | (14), 0x1a020100 | (15) | ((14) << 9)  ; v_pk_min_i16
    R4_V_LSHLREV_B32_E32 15, R_IMM(16), 14
    R4_V_AND_B32_E32     14, 39, 14
    R4_V_CMP_EQ_U32_E32  45, 15
    R4_S_MOV_B32         36, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  45, 14
    R4_S_OR_B32          36, 36, S_VCC_LO
    R4_S_CMP_EQ_U32      36, R_IMM(0)
    R4_S_CBRANCH_SCC1    .clr_h1
    R4_S_NOP             15
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin_h1
    R4_S_BRANCH          .timeout_exit

.clr_h1:
    %assign _p 0
    %rep 4
    R4_S_CMP_EQ_U32      42, R_IMM(_p)
    R4_S_CBRANCH_SCC1    .clr1_sk_%[_p]
    G1250_GLOBAL_STORE_B128_SYS (4 + _p), 28, 6, 512
.clr1_sk_%[_p]:
    %assign _p _p + 1
    %endrep

    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 (56 + _d*2 + 0), R_IMM(16), (32 + _d)
    R4_V_AND_B32_E32     (56 + _d*2 + 1), 39, (32 + _d)
    %assign _d _d + 1
    %endrep
    %assign _p 1
    %rep 3
    %assign _d 0
    %rep 4
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), (32 + _p * 4 + _d)
    R4_V_AND_B32_E32     15, 39, (32 + _p * 4 + _d)
    R4_V_ADD_F32_E32     (56 + _d*2 + 0), R_VSRC(56 + _d*2 + 0), 14
    R4_V_ADD_F32_E32     (56 + _d*2 + 1), R_VSRC(56 + _d*2 + 1), 15
    %assign _d _d + 1
    %endrep
    %assign _p _p + 1
    %endrep

    PACK_2F32_BF16       32, 48, 49
    PACK_2F32_BF16       33, 50, 51
    PACK_2F32_BF16       34, 52, 53
    PACK_2F32_BF16       35, 54, 55
    PACK_2F32_BF16       36, 56, 57
    PACK_2F32_BF16       37, 58, 59
    PACK_2F32_BF16       38, 60, 61
    PACK_2F32_BF16       39, 62, 63

    G1250_GLOBAL_STORE_B128 2, 32, 4, 0
    G1250_GLOBAL_STORE_B128 2, 36, 4, 512

.timeout_exit:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
_code_end:
