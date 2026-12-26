; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_gqa_128_wmma_merge.asm
;   Ultra-Fast Parallel FlashDecoding LSE Merge for c=1 DFlash2 WMMA Split-KV GQA
;   - Pass 1: ALL lanes load ml_part[0..n_splits-1] in 1 single parallel batch
;     (1 WAIT_LOADCNT instead of 32!) + 5-step bpermute wave max & l_tot sum!
;   - Pass 2: Double-buffered 2x parallel O_part B128 loads + bpermute w_s broadcast
;     (zero ml_part reloads, 2x hidden L2 latency)!
;   - Outputs exact RNE BF16 [8, 1024] into DF_WS_ATT_BF16 + bar=0 wait & signal!
;
; Kernarg (64B):
;   +0x00: u64 out_bf16      (bf16[8, 1024])
;   +0x08: u64 O_part        (f32[n_splits, 8, 8, 128])
;   +0x10: u64 ml_part       (f32[n_splits, 8, 8, 2])
;   +0x18: u32 B             (8)
;   +0x1C: u32 n_splits      (power of 2: 2..32)
;   +0x20: u64 done_flag_ptr (optional bar=0 wait on splitkv)
;   +0x28: u32 target_cnt    (n_splits * 8)
;   +0x2C: u32 _pad
;   +0x30: u64 sig_ptr       (optional bar=0 signal for o_proj: 8 waves/WG = B*8 waves)
;   +0x38: u64 _pad2
;
; Launch: block_x = 256, grid_x = B * 256 (8 WGs at B=8), lds_bytes = 0, vgprs = 28
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B64_DEV 4
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_DEV 3
    dd (0xEE0D4000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((%1) & 0xFF)
%endmacro

%macro G1250_S_SLEEP 1
    dd (0xBF830000 | ((%1) & 0xFFFF))
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi (scratch v14, v15; s28=0x7FFF, s29=0xFFFF0000)
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%2)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 28, (%2)
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%3)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  (%1), 28, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(14), (%1)
    R4_V_AND_B32_E32     (%1), 29, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 15
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 28, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..7)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_bf16, s[6:7]=O_part, s[8:9]=ml_part, s10=B, s11=n_splits
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=done_flag_ptr, s14=target_cnt, s15=pad, s[16:17]=sig_ptr
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_V_LSHRREV_B32_E32 3, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 18, 3                    ; s18 = h (0..7)

    ; Optional bar=0 atomic-flag wait (Wave 0 polls -> s_barrier)
    R4_S_OR_B32          20, 12, 13
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pipe_done
    R4_S_CMP_EQ_U32      18, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_bar
    R4_V_MOV_B32_E32     1, R_IMM(0)
    R4_S_MOV_B32_LIT     20, 0x04000000
.pipe_spin:
    R4_S_MOV_B32         21, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 12, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 21
    R4_V_READFIRSTLANE_B32 21, 2
    R4_S_CMP_GE_U32      21, 14
    R4_S_CBRANCH_SCC1    .pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      20, 20, R_IMM(1)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_spin
.pipe_bar:
    R4_S_BARRIER
.pipe_done:

    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (F32 B128 off within head)

    ; O_part base = O_part + (tok << 12) + (h << 9)
    R4_S_LSHL_B32        20, 2, R_IMM(12)
    R4_S_LSHL_B32        21, 18, R_IMM(9)
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_ADD_CO_U32      6,  6,  20
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    ; ml_part base = ml_part + (tok << 6) + (h << 3)
    R4_S_LSHL_B32        20, 2, R_IMM(6)
    R4_S_LSHL_B32        21, 18, R_IMM(3)
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_ADD_CO_U32      8,  8,  20
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    ; Pass 1: ALL lanes load ml_part[lane] in ONE parallel batch (1 WAIT_LOADCNT!)
    R4_V_MOV_B32_LIT     10, 0xFF800000             ; v10 = m_s = -inf
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = l_s = 0.0f
    R4_V_CMP_GT_U32_E32  11, 1                      ; lane < n_splits?
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 1            ; lane * 512 (ml_part split stride)
    G1250_GLOBAL_LOAD_B64_DEV 10, 12, 8, 0          ; v10=m_lane, v11=l_lane
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 23

    ; Wave-wide m_max across all 32 lanes -> v3
    R4_V_MOV_B32_E32     3, R_VSRC(10)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     12, R_IMM(_xor), 1
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_DS_BPERMUTE_B32   13, 12, 3
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 3, R_VSRC(3), 13
    %assign _xor _xor >> 1
    %endrep

    ; Per-split weight w_s = (lane < n_splits && l_s != 0) ? exp2(m_s - m_max) : 0.0f -> v9
    R4_V_SUB_F32_E32     9, R_VSRC(10), 3
    R4_V_EXP_F32_E32     9, R_VSRC(9)
    R4_V_CMP_NE_U32_E32  R_IMM(0), 11               ; l_s != 0?
    R4_V_MOV_B32_E32     12, R_IMM(0)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(12), 9           ; v9 = w_lane (0 for empty/OOB splits!)

    ; Wave-wide l_tot = sum(w_lane * l_lane) -> v8
    R4_V_MUL_F32_E32     8, R_VSRC(9), 11
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     12, R_IMM(_xor), 1
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12
    R4_DS_BPERMUTE_B32   13, 12, 8
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     8, R_VSRC(8), 13
    %assign _xor _xor >> 1
    %endrep

    ; Pass 2: Accumulate O_acc in v[4..7] with 2x-pipelined O_part loads (zero ml_part reloads!)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_MOV_B32_LIT     24, 32768                  ; O_part split stride
    R4_S_MOV_B32         18, 6                      ; s[18:19] = O_part_ptr (split s)
    R4_S_MOV_B32         19, 7
    R4_S_MOV_B32         22, R_IMM(0)               ; s22 = s (0, 2, 4, ...)
.p2_lp:
    R4_S_CMP_LT_U32      22, 11
    R4_S_CBRANCH_SCC0    .p2_done

    ; Issue split s and split s+1 O_part B128 loads in parallel!
    G1250_GLOBAL_LOAD_B128_DEV 12, 2, 18, 0
    R4_S_ADD_CO_U32      20, 18, 24
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    G1250_GLOBAL_LOAD_B128_DEV 16, 2, 20, 0
    R4_S_ADD_CO_U32      18, 20, 24
    R4_S_ADD_CO_CI_U32   19, 21, R_IMM(0)

    ; Broadcast w_s -> v20, w_{s+1} -> v21 via bpermute while O_part loads are in flight!
    R4_S_LSHL_B32        25, 22, R_IMM(2)
    R4_V_MOV_B32_E32     22, 25
    R4_DS_BPERMUTE_B32   20, 22, 9
    R4_S_ADD_CO_U32      25, 25, R_IMM(4)
    R4_V_MOV_B32_E32     22, 25
    R4_DS_BPERMUTE_B32   21, 22, 9
    R4_S_WAIT_DSCNT      0

    R4_S_WAIT_LOADCNT    1
    R4_V_CMP_NE_U32_E32  R_IMM(0), 20
    R4_V_MOV_B32_E32     23, R_IMM(0)
    R4_V_CNDMASK_B32_E32 12, R_VSRC(23), 12
    R4_V_CNDMASK_B32_E32 13, R_VSRC(23), 13
    R4_V_CNDMASK_B32_E32 14, R_VSRC(23), 14
    R4_V_CNDMASK_B32_E32 15, R_VSRC(23), 15
    R4_V_FMAC_F32_E32    4, R_VSRC(20), 12
    R4_V_FMAC_F32_E32    5, R_VSRC(20), 13
    R4_V_FMAC_F32_E32    6, R_VSRC(20), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(20), 15

    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_NE_U32_E32  R_IMM(0), 21
    R4_V_CNDMASK_B32_E32 16, R_VSRC(23), 16
    R4_V_CNDMASK_B32_E32 17, R_VSRC(23), 17
    R4_V_CNDMASK_B32_E32 18, R_VSRC(23), 18
    R4_V_CNDMASK_B32_E32 19, R_VSRC(23), 19
    R4_V_FMAC_F32_E32    4, R_VSRC(21), 16
    R4_V_FMAC_F32_E32    5, R_VSRC(21), 17
    R4_V_FMAC_F32_E32    6, R_VSRC(21), 18
    R4_V_FMAC_F32_E32    7, R_VSRC(21), 19

    R4_S_ADD_CO_U32      22, 22, R_IMM(2)
    R4_S_BRANCH          .p2_lp
.p2_done:

    ; Normalize O_acc *= rcp(l_tot)
    R4_V_RCP_F32_E32     8, R_VSRC(8)
    R4_V_MUL_F32_E32     4, R_VSRC(4), 8
    R4_V_MUL_F32_E32     5, R_VSRC(5), 8
    R4_V_MUL_F32_E32     6, R_VSRC(6), 8
    R4_V_MUL_F32_E32     7, R_VSRC(7), 8

    ; out_bf16 += tok * 2048; store 4 BF16s (8B) at tid * 8 (DEV-scope!)
    R4_S_LSHL_B32        28, 2, R_IMM(11)
    R4_S_ADD_CO_U32      4, 4, 28
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_MOV_B32_LIT     28, 0x00007FFF
    R4_S_MOV_B32_LIT     29, 0xFFFF0000
    R4_V_LSHLREV_B32_E32 10, R_IMM(3), 0
    PACK_2F32_BF16       12, 4, 5
    PACK_2F32_BF16       13, 6, 7
    G1250_GLOBAL_STORE_B32_DEV 10, 12, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 10, 13, 4, 4
    R4_S_WAIT_STORECNT   0

    ; Optional bar=0 signal (8 waves/WG -> B*8 total)
    R4_S_OR_B32          20, 16, 17
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 10, 11, 16
.exit:
    R4_S_ENDPGM
