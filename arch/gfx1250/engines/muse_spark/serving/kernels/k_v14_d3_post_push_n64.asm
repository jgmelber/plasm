; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; d3_post_push_n64.asm — A2 Arm 2 Producer: N64 (128B-aligned) D3_POST Direct-Push
;
; Fuses D3_POST (M=1..8, N=2048/rank, K=4096, SPLITS=8) + exact sequential FP32
; Split-K reduction (((((((s0+s1)+s2)+s3)+s4)+s5)+s6)+s7) + RNE BF16 pack +
; -0.0 (0x8000 -> 0x0000) sentinel sanitization + 128B-aligned 3-peer B128_SYS
; direct push to ag_inbox[p][slot][my_rank] + local write to local_out.
; Eliminates 512 KiB sk_partials global write/read, ZERO atomics, ZERO L2 flush!
;
; Geometry & 2x Activation Reuse:
;   - Grid: 32 N64 WGs (N/64 = 32) x 512 threads (16 waves/WG)
;   - wave_id (0..15) = tg * 8 + split  (tg in 0..1, split s in 0..7)
;   - Each wave computes 2 N16 subtiles (t0 = 2*tg, t1 = 2*tg+1) for split s:
;       * ACC0 = v[80:87] (subtile t0), ACC1 = v[88:95] (subtile t1)
;       * Interleaved (kstep, t0) / (kstep, t1) across 3-panel TDM ring (6912B/wave)
;       * Each A strip (k=0..7) loaded ONCE into 3-stage A ring v[16:63] and reused
;         across BOTH t0 and t1 (2x fewer A global loads!)
;   - After K-loop + s_barrier, dead TDM scratch LDS[0..16383] is reused to stage
;     8 rows x 8 splits x 64 cols x 4B = 16,384 B (total LDS = 110,592 B!).
;   - Waves 0..M-1 (lanes 0..7 = 8 x 16B = 128B full cache line) load all 8 splits
;     in one burst (16 x ds_load_b128 -> v[16:79]), reduce in strictly sequential
;     s0..s7 FP32 order, RNE BF16 pack + sanitize, push 3x B128_SYS to remote peers
;     (p != my_rank), store 1x B128 to local_out, and drain s_wait_storecnt 0.
;
; Bit-exactness invariants vs comb_v12_cand k_cb_d3_post_kg8.bin + base_ck79:
;   1. Every (subtile t=0..3, split s=0..7) executes the exact same 8-step
;      TDM + G1250_V_WMMA_F32_16X16X32_BF16 K-loop in strictly increasing K order.
;   2. Split-K FP32 reduction order is strictly (((((((s0+s1)+s2)+s3)+s4)+s5)+s6)+s7).
;   3. RNE BF16 pack (PACK_2F32_BF16) and -0.0 sanitize (0x8000 -> 0x0000) match
;      k_cb_lamp_ag_postffn_tail_4wg_tp4_min.bin identically.
;   4. Zero self-inbox write (only remote peers p != my_rank receive B128_SYS).
;
; Target: gfx1250-strict, Wave32, block_x=512 (16 waves/WG), grid_x=32*512
;         LDS=110,592 B (16 x 6912 B TDM ring; LDS[0..16383] reused for stage), 96 VGPRs
;
; Kernarg (96B, 16B-aligned):
;   +0x00..+0x1F: u64 ag_inbox[0..3] (P2P 3-slot Lamport AG inbox[0..3])
;   +0x20: u64 local_out             (local bf16[M, 2048], sanitized)
;   +0x28: u64 A                     (bf16[M, 4096])
;   +0x30: u64 B                     (bf16[2048, 4096])
;   +0x38: u32 M                     (1..8)
;   +0x3C: u32 N                     (2048)
;   +0x40: u32 K                     (4096)
;   +0x44: u32 split_k               (8)
;   +0x48: u32 my_rank               (0..3)
;   +0x4C: u32 ag_slot_off           (ag_slot << 26)
;   +0x50: u32 flags                 (0)
;   +0x54..+0x5F: u32 _pad[3]
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define SPLITS       8
%define INNER        4096
%define KSTEPS       (INNER / SPLITS / 64)   ; 8
%define TOTAL_STEPS  (KSTEPS * 2)            ; 16 (interleaved t0, t1)
%define PANEL        (16 * 144)              ; 2304
%define RING         (3 * PANEL)             ; 6912
%define LDS_BYTES    (16 * RING)             ; 110,592 (>= 16,384 stage reuse)
%define ACC0         80
%define ACC1         88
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

; Issue interleaved step p (0..15): k = p >> 1, sub = p & 1
;   sub == 0 (t0): TDM B(k, t0) via s[32:35] -> panel(p%3), plus 4x A(k) -> v[16 + 16*(k%3)]
;   sub == 1 (t1): TDM B(k, t1) via s[72:75] -> panel(p%3) ONLY (reuses A(k)!)
%macro ISSUE_P 1
    %assign _ip (%1)
    %assign _ik (_ip >> 1)
    %assign _isub (_ip & 1)
    %if _isub == 0
        R4_S_MOV_B32     33, (56 + (_ip % 3))
        G1250_TENSOR_LOAD_TO_LDS 32, 40
        R4_S_ADD_CO_U32  34, 34, 51
        R4_S_ADD_CO_CI_U32 35, 35, R_IMM(0)
        %assign _it 0
        %rep 4
            R4_GLOBAL_LOAD_B128 (16 + 16*(_ik % 3) + 4*_it), 4, 6, (128*_ik + 16*(_it & 1) + 64*(_it >> 1))
            %assign _it _it + 1
        %endrep
    %else
        R4_S_MOV_B32     73, (56 + (_ip % 3))
        G1250_TENSOR_LOAD_TO_LDS 72, 40
        R4_S_ADD_CO_U32  74, 74, 51
        R4_S_ADD_CO_CI_U32 75, 75, R_IMM(0)
    %endif
%endmacro

; Consume interleaved step p (0..15): %1=p, %2=tensorcnt_wait, %3=loadcnt_wait (-1 = none)
%macro STEP_P 3
    %assign _sp (%1)
    %assign _sk (_sp >> 1)
    %assign _ssub (_sp & 1)
    %if _ssub == 0
        %assign _sacc ACC0
    %else
        %assign _sacc ACC1
    %endif
    G1250_S_WAIT_TENSORCNT (%2)
    R4_DS_LOAD_B128      64, 5, (PANEL * (_sp % 3))
    R4_DS_LOAD_B128      68, 5, (PANEL * (_sp % 3) + 16)
    R4_DS_LOAD_B128      72, 5, (PANEL * (_sp % 3) + 64)
    R4_DS_LOAD_B128      76, 5, (PANEL * (_sp % 3) + 80)
    %if (%3) >= 0
        R4_S_WAIT_LOADCNT (%3)
    %endif
    R4_S_WAIT_DSCNT      2
    G1250_V_WMMA_F32_16X16X32_BF16 _sacc, (16 + 16*(_sk % 3)), 64, _sacc
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 _sacc, (24 + 16*(_sk % 3)), 72, _sacc
%endmacro

GFX1250_KERNEL_DESC 256, 96, LDS_BYTES, NREG, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tile (0..31, N64 tile)
    R4_S_LOAD_B256       64, 0, 0x00                ; s[64:71] = ag_inbox[0..3]
    R4_S_LOAD_B256       4,  0, 0x20                ; s[4:5]=local_out, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B256       12, 0, 0x40                ; s12=K, s13=split_k, s14=my_rank, s15=ag_slot_off, s16=flags

    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 60, 1                    ; s60 = wave_id (0..15)
    R4_S_LSHR_B32        61, 60, R_IMM(3)           ; s61 = tg (0..1, pair of N16 subtiles)
    R4_S_AND_B32         3,  60, R_IMM(7)           ; s3  = split s (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0  = lane (0..31)
    R4_V_AND_B32_E32     2, R_IMM(15), 0            ; v2  = lane & 15
    R4_V_AND_B32_E32     3, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(1), 3             ; v3  = (lane & 16) ? 32 : 0
    R4_S_WAIT_KMCNT      0

    ; Strict argument validation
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
    R4_S_LSHR_B32        17, 11, R_IMM(6)           ; N / 64 (= 32)
    R4_S_CMP_LT_U32      2,  17
    R4_S_CBRANCH_SCC1    .ok
.bad:
    R4_S_ENDPGM

.ok:
    ; nbase_t0 = tile * 64 + tg * 32 -> s18
    R4_S_LSHL_B32        18, 2,  R_IMM(6)
    R4_S_LSHL_B32        17, 61, R_IMM(5)
    R4_S_ADD_CO_U32      18, 18, 17
    R4_S_LSHL_B32        19, 12, R_IMM(1)           ; s19 = K * 2 = 8192
    R4_S_MOV_B32_LIT     20, (2 * INNER / SPLITS)   ; 1024
    R4_S_MUL_I32         24, 3,  20                 ; s24 = split * 1024

    ; B pointer for t0 -> s[34:35], B pointer for t1 (+ 16 * 8192 = +131072) -> s[74:75]
    R4_S_MUL_I32         20, 18, 19                 ; nbase_t0 * 8192
    R4_S_ADD_CO_U32      20, 20, 24                 ; + split * 1024
    R4_S_ADD_CO_U32      34, 8,  20
    R4_S_ADD_CO_CI_U32   35, 9,  R_IMM(0)
    R4_S_MOV_B32_LIT     21, (16 * 2 * INNER)       ; 131072 (16 rows of B)
    R4_S_ADD_CO_U32      74, 34, 21
    R4_S_ADD_CO_CI_U32   75, 35, R_IMM(0)

    R4_S_MOV_B32_LIT     51, 0x01ffffff
    R4_S_MOV_B32_LIT     52, 0x80000000
    R4_S_AND_B32         35, 35, 51
    R4_S_OR_B32          35, 35, 52
    R4_S_AND_B32         75, 75, 51
    R4_S_OR_B32          75, 75, 52

    ; TDM descriptors D0 (s[32:35] for t0, s[72:75] for t1) & shared D1 (s[40:47])
    R4_S_MOV_B32         32, R_IMM(1)
    R4_S_MOV_B32         72, R_IMM(1)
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

    ; Activation load offset v4 (exact match to d3_opt.asm)
    R4_V_AND_B32_E32     4, R_IMM(7), 0
    R4_V_CMP_GT_U32_E32  10, 4
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4
    R4_V_MUL_LO_U32      4, R_VSRC(4), 19
    R4_V_ADD_NC_U32_E32  4, 24, 4
    R4_V_ADD_NC_U32_E32  4, R_VSRC(3), 4
    ISSUE_P              0

    ; LDS B panel read offset v5
    R4_V_MUL_LO_U32      5, R_VSRC(2), 52
    R4_V_ADD_NC_U32_E32  5, 56, 5
    R4_V_ADD_NC_U32_E32  5, R_VSRC(3), 5
    ISSUE_P              1

    ; Zero both accumulators ACC0 (v80..87) and ACC1 (v88..95)
    %assign _i 0
    %rep 16
        R4_V_MOV_B32_E32 (ACC0 + _i), R_IMM(0)
        %assign _i _i + 1
    %endrep
    ISSUE_P              2

    ; Interleaved 16-step K-loop (t0 & t1 reuse each A strip; strictly increasing K=0..7)
    %assign _lp 0
    %rep TOTAL_STEPS - 3
        %if (_lp & 1) == 0
            STEP_P       _lp, 2, 4
        %else
            STEP_P       _lp, 2, -1
        %endif
        ISSUE_P          (_lp + 3)
        %assign _lp _lp + 1
    %endrep
    ; Drain tail steps p=13 (k=6, t1), p=14 (k=7, t0), p=15 (k=7, t1)
    STEP_P               13, 2, -1
    STEP_P               14, 1, 0
    STEP_P               15, 0, -1

    ; --- Epilogue: Reuse dead LDS[0..16383] to stage row*2048 + s*256 + t*64 + col*4 ---
    ; >= 5 intervening VALU ops after final WMMA before reading ACC0/ACC1 (0 WMMA hazards)
    R4_S_LSHL_B32        22, 3,  R_IMM(8)           ; s * 256
    R4_S_LSHL_B32        23, 61, R_IMM(7)           ; tg * 128 (= t0 * 64)
    R4_S_ADD_CO_U32      22, 22, 23
    R4_V_LSHLREV_B32_E32 6,  R_IMM(2), 2            ; VALU 1: (lane & 15) * 4
    R4_V_ADD_NC_U32_E32  8,  22, 6                  ; VALU 2: LDS stage addr
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 0            ; VALU 3: lane * 16 (BF16 offset)
    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 0            ; VALU 4: lane * 32 (F32 offset)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0               ; VALU 5: lanes 0..15

    ; Synchronize before reusing TDM ring LDS[0..16383]
    R4_S_BARRIER

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    %assign _j 0
    %rep 8
        R4_DS_STORE_B32  8, (ACC0 + _j), (2048 * _j + 0)
        R4_DS_STORE_B32  8, (ACC1 + _j), (2048 * _j + 64)
        %assign _j _j + 1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Waves 0..M-1 each reduce 1 row (64 cols = 128B BF16) using lanes 0..7 (8 x 16B = 128B!)
    R4_S_CMP_LT_U32      60, 10
    R4_S_CBRANCH_SCC0    .exit

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lanes 0..7 active (128B full cache line)
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO

    ; LDS read address for row m = s60: m * 2048 + lane * 32
    R4_S_LSHL_B32        22, 60, R_IMM(11)          ; m * 2048
    R4_V_ADD_NC_U32_E32  8,  22, 11

    ; Load all 8 splits (s=0..7) for 8 contiguous cols in ONE burst into v[16..79]
    %assign _s 0
    %rep 8
        R4_DS_LOAD_B128  (16 + 8*_s + 0), 8, (256 * _s + 0)
        R4_DS_LOAD_B128  (16 + 8*_s + 4), 8, (256 * _s + 16)
        %assign _s _s + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    ; Exact sequential FP32 split-K sum: (((((((s0+s1)+s2)+s3)+s4)+s5)+s6)+s7)
    %assign _s 1
    %rep 7
        %assign _i 0
        %rep 8
            R4_V_ADD_F32_E32 (16 + _i), R_VSRC(16 + _i), (16 + 8*_s + _i)
            %assign _i _i + 1
        %endrep
        %assign _s _s + 1
    %endrep

    ; RNE BF16 pack + -0.0 (0x8000 -> 0x0000) sanitization into v[80:83] (4-aligned)
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     56, 0x0000FFFF
    R4_S_MOV_B32_LIT     57, 0x00008000

    PACK_2F32_BF16       80, 16, 17
    PACK_2F32_BF16       81, 18, 19
    PACK_2F32_BF16       82, 20, 21
    PACK_2F32_BF16       83, 22, 23
    SANITIZE_B128_BF16   80

    ; Compute 128B-aligned AG row+tile offsets (N=2048 -> 4096 B/row):
    ;   base_off  = m * 4096 + tile * 128  (multiple of 128B)
    ;   peer_off  = ag_slot_off + (my_rank << 24) + base_off + lane * 16
    ;   local_off = base_off + lane * 16
    R4_S_LSHL_B32        22, 60, R_IMM(12)          ; m * 4096
    R4_S_LSHL_B32        23, 2,  R_IMM(7)           ; tile * 128
    R4_S_ADD_CO_U32      22, 22, 23                 ; base_off
    R4_S_LSHL_B32        24, 14, R_IMM(24)          ; my_rank << 24
    R4_S_ADD_CO_U32      24, 24, 15                 ; + ag_slot_off
    R4_S_ADD_CO_U32      24, 24, 22                 ; + base_off
    R4_V_ADD_NC_U32_E32  12, 24, 10                 ; v12 = peer_off
    R4_V_ADD_NC_U32_E32  10, 22, 10                 ; v10 = local_off

    ; Fire 3 parallel 128B-aligned B128_SYS direct pushes to remote peers (p != my_rank) FIRST
    %assign _p 0
    %rep 4
        R4_S_CMP_EQ_U32      14, R_IMM(_p)
        R4_S_CBRANCH_SCC1    .sk_push_%[_p]
        G1250_GLOBAL_STORE_B128_SYS 12, 80, (64 + _p * 2), 0
    .sk_push_%[_p]:
        %assign _p _p + 1
    %endrep

    ; Store sanitized local BF16 slice to local_out (L2-cached for ck79_recv_1wg)
    G1250_GLOBAL_STORE_B128 10, 80, 4, 0

    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_WAIT_STORECNT   0
.exit:
    R4_S_ENDPGM
