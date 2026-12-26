; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; d3_o_push_n64.asm — P1 / A1: N64 (128B-aligned) D3_O Direct-Push Kernel
;
; Fuses D3_O (M=1..8, N=8192, K=2048, SPLITS=4) + exact-order FP32 Split-K
; reduction ((((s0 + s1) + s2) + s3)) + RNE BF16 pack + -0.0 (0x8000) sentinel
; sanitization + 128B-aligned 3-peer B128_SYS push to rs_inbox[p] + local write
; to local_out[my_rank]. Eliminates 1.0 MiB sk_partials global write/read!
;
; Bit-exactness invariants:
;   1. Every (subtile t=0..3, split s=0..3) wave runs the exact same 8-step
;      TDM + G1250_V_WMMA_F32_16X16X32_BF16 K-loop as baseline k_cb_d3_o.bin.
;   2. Split-K FP32 sum is strictly sequential: (((s0 + s1) + s2) + s3).
;   3. RNE BF16 pack (PACK_2F32_BF16) and -0.0 sanitize (0x8000 -> 0x0000)
;      match baseline k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst_min.bin identically.
;   4. Each active row wave uses lanes 0..7 (8 x 16B = 128B contiguous,
;      128B-aligned) to issue 3x B128_SYS remote stores (TH_BYPASS|SCOPE_SYS)
;      and 1x B128 local store.
;
; Target: gfx1250-strict, Wave32, block_x=512 (16 waves/WG), grid_x=128*512
;         LDS=118,784 B (110,592 B TDM ring + 8,192 B reduction staging), 96 VGPRs
;
; Kernarg (96B, 16B-aligned):
;   +0x00..+0x1F: u64 rs_inbox[0..3] (P2P 3-slot Lamport RS inbox[0..3])
;   +0x20: u64 local_out             (local bf16[M, 8192], sanitized)
;   +0x28: u64 A                     (bf16[M, 2048])
;   +0x30: u64 B                     (bf16[8192, 2048])
;   +0x38: u32 M                     (1..8)
;   +0x3C: u32 N                     (8192)
;   +0x40: u32 K                     (2048)
;   +0x44: u32 split_k               (4)
;   +0x48: u32 my_rank               (0..3)
;   +0x4C: u32 rs_slot_off           (rs_slot << 26)
;   +0x50: u32 flags                 (0)
;   +0x54..+0x5F: u32 _pad[3]
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define SPLITS       4
%define INNER        2048
%define KSTEPS       (INNER / SPLITS / 64)
%define PANEL        (16 * 144)
%define RING         (3 * PANEL)
%define SCRATCH      (16 * RING)
%define STAGE_BYTES  (8 * SPLITS * 64 * 4)
%define LDS_BYTES    (SCRATCH + STAGE_BYTES)
%define ACC          80
%define NREG         96
%define LAMP_MEM_MOD 0x003C0000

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

; Pack 2 F32s -> 1 u32 BF16 (lo, hi) with RNE rounding (v56, v57 scratch; s30=0x7FFF, s31=0xFFFF0000)
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 56, R_IMM(16), (%2)
    R4_V_AND_B32_E32     56, R_IMM(1), 56
    R4_V_ADD_NC_U32_E32  57, 30, (%2)
    R4_V_ADD_NC_U32_E32  57, R_VSRC(56), 57
    R4_V_LSHRREV_B32_E32 57, R_IMM(16), 57

    R4_V_LSHRREV_B32_E32 56, R_IMM(16), (%3)
    R4_V_AND_B32_E32     56, R_IMM(1), 56
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(56), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 57
%endmacro

; Sanitize 4 dwords (8 BF16s) in v[vbase..vbase+3]: -0.0 (0x8000) -> +0.0 (0x0000)
; Uses v56, v57; s56=0x0000FFFF, s31=0xFFFF0000, s57=0x00008000, s35=0x80000000
%macro SANITIZE_B128_BF16 1
    %assign _sd 0
    %rep 4
    R4_V_AND_B32_E32     56, 56, ((%1) + _sd)
    R4_V_CMP_NE_U32_E32  57, 56
    R4_V_CNDMASK_B32_E32 56, R_IMM(0), 56
    R4_V_AND_B32_E32     57, 31, ((%1) + _sd)
    R4_V_CMP_NE_U32_E32  35, 57
    R4_V_CNDMASK_B32_E32 57, R_IMM(0), 57
    R4_V_OR_B32_E32      ((%1) + _sd), R_VSRC(56), 57
    %assign _sd _sd + 1
    %endrep
%endmacro

; Exact D3 TDM + activation load for K64 strip %1
%macro ISSUE 1
    R4_S_MOV_B32 33, (56 + (%1 % 3))
    G1250_TENSOR_LOAD_TO_LDS 32, 40
    R4_S_ADD_CO_U32 34, 34, 51
    R4_S_ADD_CO_CI_U32 35, 35, R_IMM(0)
    %assign t 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (16 + 16*(%1 % 3) + 4*t), 4, 6, (128*%1 + 16*(t&1) + 64*(t>>1))
        %assign t t + 1
    %endrep
%endmacro

; Exact D3 WMMA step accumulating into v80..87 in increasing K order
%macro STEP 2
    G1250_S_WAIT_TENSORCNT %2
    R4_DS_LOAD_B128 64, 5, (PANEL*(%1 % 3))
    R4_DS_LOAD_B128 68, 5, (PANEL*(%1 % 3) + 16)
    R4_DS_LOAD_B128 72, 5, (PANEL*(%1 % 3) + 64)
    R4_DS_LOAD_B128 76, 5, (PANEL*(%1 % 3) + 80)
    R4_S_WAIT_LOADCNT (4*%2)
    R4_S_WAIT_DSCNT 2
    G1250_V_WMMA_F32_16X16X32_BF16 ACC, (16 + 16*(%1 % 3)), 64, ACC
    R4_S_WAIT_DSCNT 0
    G1250_V_WMMA_F32_16X16X32_BF16 ACC, (24 + 16*(%1 % 3)), 72, ACC
%endmacro

GFX1250_KERNEL_DESC 256, 96, LDS_BYTES, NREG, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tile (0..127, N64 tile)
    R4_S_LOAD_B256       64, 0, 0x00                ; s[64:71] = rs_inbox[0..3]
    R4_S_LOAD_B256       4,  0, 0x20                ; s[4:5]=local_out, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B256       12, 0, 0x40                ; s12=K, s13=split_k, s14=my_rank, s15=rs_slot_off, s16=flags

    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 60, 1                    ; s60 = wave_id (0..15)
    R4_S_LSHR_B32        61, 60, R_IMM(2)           ; s61 = subtile t (0..3)
    R4_S_AND_B32         3,  60, R_IMM(3)           ; s3  = split s (0..3)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0  = lane (0..31)
    R4_V_AND_B32_E32     2, R_IMM(15), 0            ; v2  = lane & 15
    R4_V_AND_B32_E32     3, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3             ; v3  = (lane & 16) ? 32 : 0
    R4_S_WAIT_KMCNT      0

    ; Argument validation
    R4_S_SUB_CO_U32      17, 10, R_IMM(1)
    R4_S_CMP_GE_U32      17, R_IMM(8)
    R4_S_CBRANCH_SCC1    .bad
    R4_S_MOV_B32_LIT     19, INNER
    R4_S_CMP_EQ_U32      12, 19
    R4_S_CBRANCH_SCC0    .bad
    R4_S_CMP_EQ_U32      13, R_IMM(SPLITS)
    R4_S_CBRANCH_SCC0    .bad
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .bad
    R4_S_CMP_LT_U32      14, R_IMM(4)
    R4_S_CBRANCH_SCC0    .bad
    R4_S_LSHR_B32        17, 11, R_IMM(6)           ; N / 64
    R4_S_CMP_LT_U32      2,  17
    R4_S_CBRANCH_SCC1    .ok
.bad:
    R4_S_ENDPGM

.ok:
    ; nbase_sub = tile * 64 + subtile * 16 -> s18
    R4_S_LSHL_B32        18, 2,  R_IMM(6)
    R4_S_LSHL_B32        17, 61, R_IMM(4)
    R4_S_ADD_CO_U32      18, 18, 17
    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = K * 2 = 4096
    R4_S_MOV_B32_LIT     20, (2 * INNER / SPLITS)   ; 1024
    R4_S_MUL_I32         24, 3,  20                 ; s24 = split * 1024
    R4_S_MUL_I32         20, 18, 19                 ; nbase_sub * 4096
    R4_S_ADD_CO_U32      20, 20, 24
    R4_S_ADD_CO_U32      34, 8,  20
    R4_S_ADD_CO_CI_U32   35, 9,  R_IMM(0)
    R4_S_MOV_B32_LIT     51, 0x01ffffff
    R4_S_MOV_B32_LIT     52, 0x80000000
    R4_S_AND_B32         35, 35, 51
    R4_S_OR_B32          35, 35, 52

    ; TDM descriptor D0/D1 (exact match to d3.asm)
    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32_LIT     40, 0x07100000
    R4_S_MOV_B32_LIT     41, (128 << 16)
    R4_S_MOV_B32_LIT     42, (16 << 16)
    R4_S_MOV_B32_LIT     43, (128 << 16)
    R4_S_MOV_B32         44, R_IMM(16)
    R4_S_MOV_B32         45, 19
    R4_S_MOV_B32         46, R_IMM(0)
    R4_S_MOV_B32         47, R_IMM(0)

    ; Per-wave 3-panel TDM ring in LDS: wave_id * RING (0..15 * 6912)
    R4_S_MOV_B32_LIT     50, RING
    R4_S_MUL_I32         56, 60, 50
    R4_S_MOV_B32_LIT     50, PANEL
    R4_S_ADD_CO_U32      57, 56, 50
    R4_S_ADD_CO_U32      58, 57, 50
    R4_S_MOV_B32_LIT     51, 128
    R4_S_MOV_B32_LIT     52, 144

    ; Activation load offset v4 (exact match to d3.asm)
    R4_V_AND_B32_E32     4, R_IMM(7), 0
    R4_V_CMP_GT_U32_E32  10, 4
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4
    R4_V_MUL_LO_U32      4, R_VSRC(4), 19
    R4_V_ADD_NC_U32_E32  4, 24, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(3), 4
    ISSUE 0

    ; LDS B panel read offset v5
    R4_V_MUL_LO_U32      5, R_VSRC(2), 52
    R4_V_ADD_NC_U32_E32  5, 56, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(3), 5
    ISSUE 1

    %assign i 0
    %rep 8
        R4_V_MOV_B32_E32 (ACC + i), R_IMM(0)
        %assign i i + 1
    %endrep
    ISSUE 2

    ; Main 8-step K-loop (identical WMMA sequence to baseline d3_o)
    %assign i 0
    %rep KSTEPS - 3
        STEP i, 2
        ISSUE (i + 3)
        %assign i i + 1
    %endrep
    STEP i, 2
    STEP (i + 1), 1
    STEP (i + 2), 0

    ; --- Epilogue: Stage v80..v87 into LDS[SCRATCH + row*1024 + s*256 + t*64 + col*4] ---
    ; >= 5 intervening VALU ops after final WMMA before reading ACC (0 WMMA hazards)
    R4_S_MOV_B32_LIT     21, SCRATCH
    R4_S_LSHL_B32        22, 3,  R_IMM(8)           ; s * 256
    R4_S_LSHL_B32        23, 61, R_IMM(6)           ; t * 64
    R4_S_ADD_CO_U32      22, 21, 22
    R4_S_ADD_CO_U32      22, 22, 23
    R4_V_LSHLREV_B32_E32 6,  R_IMM(2), 2            ; VALU 1: (lane&15)*4
    R4_V_ADD_NC_U32_E32  8,  22, 6                  ; VALU 2: LDS stage addr
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 0            ; VALU 3: lane*16 (BF16 offset)
    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 0            ; VALU 4: lane*32 (F32 offset)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0               ; VALU 5: lanes 0..15

    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    %assign j 0
    %rep 8
        R4_DS_STORE_B32  8, (ACC + j), (1024 * j)
        %assign j j + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Waves 0..M-1 each reduce 1 row (64 cols = 128B BF16) using lanes 0..7 (8 x 16B = 128B!)
    R4_S_CMP_LT_U32      60, 10
    R4_S_CBRANCH_SCC0    .exit

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lanes 0..7 active (128B full line)
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO

    ; LDS read address for row m = s60: SCRATCH + m*1024 + l*32
    R4_S_LSHL_B32        22, 60, R_IMM(10)
    R4_S_ADD_CO_U32      22, 21, 22
    R4_V_ADD_NC_U32_E32  8,  22, 11

    ; Load all 4 splits (s=0..3) for 8 contiguous columns l*8..l*8+7 (0 bank conflicts)
    %assign _s 0
    %rep 4
        R4_DS_LOAD_B128  (20 + 8*_s), 8, (256 * _s + 0)
        R4_DS_LOAD_B128  (24 + 8*_s), 8, (256 * _s + 16)
        %assign _s _s + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    ; Exact sequential FP32 split-K sum: (((s0 + s1) + s2) + s3)
    %assign _s 1
    %rep 3
        %assign _i 0
        %rep 8
            R4_V_ADD_F32_E32 (20 + _i), R_VSRC(20 + _i), (20 + 8*_s + _i)
            %assign _i _i + 1
        %endrep
        %assign _s _s + 1
    %endrep

    ; RNE BF16 pack + -0.0 (0x8000 -> 0x0000) sanitization into v[16:19]
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     56, 0x0000FFFF
    R4_S_MOV_B32_LIT     57, 0x00008000

    PACK_2F32_BF16       16, 20, 21
    PACK_2F32_BF16       17, 22, 23
    PACK_2F32_BF16       18, 24, 25
    PACK_2F32_BF16       19, 26, 27
    SANITIZE_B128_BF16   16

    ; Compute 128B-aligned row+tile offsets:
    ;   base_off  = m * 16384 + tile * 128  (multiple of 128B)
    ;   peer_off  = rs_slot_off + (my_rank << 24) + base_off + l * 16
    ;   local_off = base_off + l * 16
    R4_S_LSHL_B32        22, 60, R_IMM(14)          ; m * 16384
    R4_S_LSHL_B32        23, 2,  R_IMM(7)           ; tile * 128
    R4_S_ADD_CO_U32      22, 22, 23                 ; base_off
    R4_S_LSHL_B32        24, 14, R_IMM(24)          ; my_rank << 24
    R4_S_ADD_CO_U32      24, 24, 15                 ; + rs_slot_off
    R4_S_ADD_CO_U32      24, 24, 22                 ; + base_off
    R4_V_ADD_NC_U32_E32  12, 24, 10                 ; v12 = peer_off
    R4_V_ADD_NC_U32_E32  10, 22, 10                 ; v10 = local_off

    ; Fire 3 parallel 128B-aligned B128_SYS direct pushes to remote peers FIRST
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32      14, R_IMM(_p)
        R4_S_CBRANCH_SCC1    .sk_push_%[_p]
        G1250_GLOBAL_STORE_B128_SYS 12, 16, (64 + _p * 2), 0
    .sk_push_%[_p]:
        %assign _p _p + 1
    %endrep

    ; Store sanitized local BF16 slice to local_out (L2-cached for ck78_recv_1wg)
    G1250_GLOBAL_STORE_B128 10, 16, 4, 0

    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_STORECNT   0
.exit:
    R4_S_ENDPGM
