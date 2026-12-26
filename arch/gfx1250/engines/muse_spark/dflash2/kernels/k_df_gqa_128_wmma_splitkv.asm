; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/dflash2/kernels/k_df_gqa_128_wmma_splitkv.asm
;   Split-KV WMMA 16x16x32 BF16 FlashAttention for c=1 DFlash2 GQA (B=8, n_q=8, n_kv=1, d=128)
;   8 Wave32s/WG (1 wave per Q head h=0..7, all 8 waves share 16-key K/V LDS tile!)
;   Reads K_ring/V_ring ONCE per split instead of 64x redundantly!
;   Supports arbitrary power-of-2 n_splits (1..32) + bar=0 wait/signal + DEV stores!
;
; Kernarg (96B):
;   +0x00: u64 O_part           (f32[n_splits, 8, 8, 128], 32 KiB/split)
;   +0x08: u64 Q                (f32[8, 8, 128])
;   +0x10: u64 K_blk            (f32[8, 1, 128])
;   +0x18: u64 V_blk            (f32[8, 1, 128])
;   +0x20: u64 K_ring           (f32[2048, 1, 128])
;   +0x28: u64 V_ring           (f32[2048, 1, 128])
;   +0x30: u64 ml_part          (f32[n_splits, 8, 8, 2], 512 B/split)
;   +0x38: u32 ring_end         (ctx_pos)
;   +0x3C: u32 splits_packed    (bits[15:0]=n_splits, bits[31:16]=log2(n_splits))
;   +0x40: u64 done_flag_ptr    (optional bar=0 wait on QKV norm+rope)
;   +0x48: u32 target_cnt
;   +0x4C: u32 _pad
;   +0x50: u64 sig_ptr          (optional bar=0 split completion signal for merge)
;   +0x58: u64 _pad2
;
; Launch: block_x = 256, grid_x = n_splits * 256, lds_bytes = 12800, vgprs = 128
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define G1250_SCOPE_DEV 0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4
    dd (0xEE050000 | ((%3) & 0x7F))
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

%define KV_ROW_STRIDE   272
%define K_LDS_BASE      0
%define V_LDS_BASE      4352
%define P_LDS_BASE      8704
%define LDS_TOTAL_BYTES 12800

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%2)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 36, (%2)
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%3)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  (%1), 36, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(14), (%1)
    R4_V_AND_B32_E32     (%1), 37, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 15
%endmacro

GFX1250_KERNEL_DESC 256, 96, LDS_TOTAL_BYTES, 128, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         3,  S_TTMP9                ; s3 = split_id (0..n_splits-1)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=O_part, s[6:7]=Q, s[8:9]=K_blk, s[10:11]=V_blk
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=K_ring, s[14:15]=V_ring, s[16:17]=ml_part, s18=ring_end, s19=splits_packed
    R4_S_LOAD_B256       20, 0, 64                  ; s[20:21]=done_flag_ptr, s22=target_cnt, s23=pad, s[24:25]=sig_ptr
    R4_S_WAIT_KMCNT      0

    ; Save ml_part -> s[64:65], sig_ptr -> s[68:69], ring_end -> s28
    R4_S_MOV_B32         64, 16
    R4_S_MOV_B32         65, 17
    R4_S_MOV_B32         68, 24
    R4_S_MOV_B32         69, 25
    R4_S_MOV_B32         28, 18                     ; s28 = ring_end (ctx_pos)
    R4_S_MOV_B32_LIT     29, 0xFFFF
    R4_S_AND_B32         66, 19, 29                 ; s66 = n_splits
    R4_S_LSHR_B32        67, 19, R_IMM(16)          ; s67 = log2(n_splits)

    R4_S_CMP_LT_U32      3, 66
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Thread & wave coordinates
    R4_V_LSHRREV_B32_E32 9, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 26, 9                    ; s26 = wave_id = h (0..7)

    ; Optional bar=0 atomic-flag wait (Wave 0 polls -> s_barrier)
    R4_S_OR_B32          29, 20, 21
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .pipe_done
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_bar
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_S_MOV_B32_LIT     29, 0x04000000
.pipe_spin:
    R4_S_MOV_B32         30, S_EXEC_LO
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_LOAD_B32_DEV 9, 10, 20, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_V_READFIRSTLANE_B32 30, 9
    R4_S_CMP_GE_U32      30, 22
    R4_S_CBRANCH_SCC1    .pipe_bar
    G1250_S_SLEEP        1
    R4_S_SUB_CO_U32      29, 29, R_IMM(1)
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pipe_spin
.pipe_bar:
    R4_S_BARRIER
.pipe_done:

    R4_V_AND_B32_E32     1, R_IMM(15), 0            ; v1 = lane_row (0..15)
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 2             ; v2 = lane_half (0..1)
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0             ; v3 = k_row (0..15)
    R4_V_AND_B32_E32     4, R_IMM(15), 0            ; v4 = k_col_grp (0..15)

    R4_S_MOV_B32_LIT     29, KV_ROW_STRIDE
    R4_V_MUL_LO_U32      5, R_VSRC(3), 29
    R4_V_LSHLREV_B32_E32 9, R_IMM(4), 4
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 9

    R4_V_MUL_LO_U32      6, R_VSRC(1), 29
    R4_V_LSHLREV_B32_E32 9, R_IMM(5), 2
    R4_V_ADD_NC_U32_E32  6, R_VSRC(6), 9

    R4_V_AND_B32_E32     9, R_IMM(1), 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_V_MOV_B32_LIT     7, 0x07060302
    R4_V_MOV_B32_LIT     9, 0x05040100
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 9

    R4_V_LSHRREV_B32_E32 8, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8
    R4_S_MOV_B32_LIT     29, V_LDS_BASE
    R4_V_ADD_NC_U32_E32  8, 29, 8

    R4_S_LSHL_B32        38, 26, R_IMM(9)
    R4_S_MOV_B32_LIT     29, P_LDS_BASE
    R4_S_ADD_CO_U32      38, 38, 29

    R4_S_MOV_B32_LIT     36, 0x00007FFF
    R4_S_MOV_B32_LIT     37, 0xFFFF0000

    ; Ring bounds: ring_begin = max(0, ring_end - 2048), n_ring = ring_end - ring_begin
    R4_S_MOV_B32_LIT     31, 2048
    R4_S_MOV_B32         32, R_IMM(0)               ; s32 = ring_begin
    R4_S_CMP_GE_U32      28, 31
    R4_S_CBRANCH_SCC0    .rb_ok
    R4_S_SUB_CO_U32      32, 28, 31
.rb_ok:
    R4_S_SUB_CO_U32      33, 28, 32                 ; s33 = n_ring
    R4_S_ADD_CO_U32      34, 33, R_IMM(8)           ; s34 = total_keys = n_ring + 8

    ; n_tiles = (total_keys + 15) >> 4 -> s29
    ; tiles_per_split = (n_tiles + n_splits - 1) >> log2_splits -> s30
    R4_S_ADD_CO_U32      29, 34, R_IMM(15)
    R4_S_LSHR_B32        29, 29, R_IMM(4)
    R4_S_SUB_CO_U32      30, 66, R_IMM(1)
    R4_S_ADD_CO_U32      30, 29, 30
    R4_S_LSHR_B32        30, 30, 67                 ; s30 = tiles_per_split

    R4_S_MUL_I32         35, 3, 30
    R4_S_LSHL_B32        35, 35, R_IMM(4)           ; s35 = k_start
    R4_S_ADD_CO_U32      29, 3, R_IMM(1)
    R4_S_MUL_I32         29, 29, 30
    R4_S_LSHL_B32        29, 29, R_IMM(4)           ; s29 = k_end_cand
    R4_S_CMP_LT_U32      29, 34
    R4_S_CBRANCH_SCC0    .kend_ok
    R4_S_MOV_B32         34, 29                     ; s34 = k_end = min(total_keys, k_end_cand)
.kend_ok:

    ; Initialize m[0..7]=-1e30f, l[0..7]=0.0f
    %assign _m 0
    %rep 8
    R4_S_MOV_B32_LIT     (48 + _m), 0xF1800000
    R4_S_MOV_B32         (56 + _m), R_IMM(0)
    %assign _m _m + 1
    %endrep

    ; Early exit for empty split (k_start >= k_end): write l=0 to ml_part + signal!
    R4_S_CMP_LT_U32      35, 34
    R4_S_CBRANCH_SCC1    .split_active
    R4_S_BRANCH          .store_ml_only

.split_active:
    ; Preload Q[0..7, h, 0..127] -> BF16 WMMA A-layout in v[16..47] (DEV loads for bar=0 coherence!)
    R4_S_LSHL_B32        30, 26, R_IMM(9)           ; h * 512
    R4_S_ADD_CO_U32      6,  6,  30
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    %assign _r 16
    %rep 32
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_S_MOV_B32_LIT     30, 0x3E0293EE             ; log2(e) / sqrt(128)
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .q_ld_done

    R4_V_LSHLREV_B32_E32 9,  R_IMM(12), 1           ; row * 4096 (8 heads * 128 * 4)
    R4_V_LSHLREV_B32_E32 10, R_IMM(6),  2           ; lane_half * 64
    R4_V_ADD_NC_U32_E32  9,  R_VSRC(9), 10

    %assign _kc 0
    %rep 4
        G1250_GLOBAL_LOAD_B128_DEV 48, 9, 6, (_kc * 128 + 0)
        G1250_GLOBAL_LOAD_B128_DEV 52, 9, 6, (_kc * 128 + 16)
        G1250_GLOBAL_LOAD_B128_DEV 56, 9, 6, (_kc * 128 + 32)
        G1250_GLOBAL_LOAD_B128_DEV 60, 9, 6, (_kc * 128 + 48)
        R4_S_WAIT_LOADCNT    0
        %assign _j 0
        %rep 16
        R4_V_MUL_F32_E32     (48 + _j), 30, (48 + _j)
        %assign _j _j + 1
        %endrep
        %assign _p 0
        %rep 8
        PACK_2F32_BF16       (16 + _kc * 8 + _p), (48 + _p * 2), (48 + _p * 2 + 1)
        %assign _p _p + 1
        %endrep
        %assign _kc _kc + 1
    %endrep
.q_ld_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    %assign _r 64
    %rep 64
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; ========================================================================
    ; Main 16-Key Tile Loop (k_base = k_start, +16, ... < k_end)
    ; ========================================================================
.tile_lp:
    R4_S_CMP_LT_U32      35, 34
    R4_S_CBRANCH_SCC0    .tiles_done

    R4_V_ADD_NC_U32_E32  9, 35, 3
    R4_V_LSHLREV_B32_E32 10, R_IMM(5), 4

    %assign _r 48
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Case A: k_idx < n_ring
    R4_V_CMP_GT_U32_E32  33, 9
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .kv_ring_done

    R4_V_ADD_NC_U32_E32  11, 32, 9
    R4_S_MOV_B32_LIT     29, 2047
    R4_V_AND_B32_E32     12, 29, 11
    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 12
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 10
    G1250_GLOBAL_LOAD_B128_DEV 48, 12, 12, 0
    G1250_GLOBAL_LOAD_B128_DEV 52, 12, 12, 16
    G1250_GLOBAL_LOAD_B128_DEV 56, 12, 14, 0
    G1250_GLOBAL_LOAD_B128_DEV 60, 12, 14, 16
.kv_ring_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; Case B: n_ring <= k_idx < k_end (block keys)
    R4_V_CMP_LE_U32_E32  33, 9
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_CMP_GT_U32_E32  34, 9
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .kv_ld_wait

    R4_S_SUB_CO_U32      29, R_IMM(0), 33
    R4_V_ADD_NC_U32_E32  11, 29, 9
    R4_V_LSHLREV_B32_E32 12, R_IMM(9), 11
    R4_V_ADD_NC_U32_E32  12, R_VSRC(12), 10
    G1250_GLOBAL_LOAD_B128_DEV 48, 12, 8,  0
    G1250_GLOBAL_LOAD_B128_DEV 52, 12, 8,  16
    G1250_GLOBAL_LOAD_B128_DEV 56, 12, 10, 0
    G1250_GLOBAL_LOAD_B128_DEV 60, 12, 10, 16
.kv_ld_wait:
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_WAIT_LOADCNT    0

    %assign _p 0
    %rep 4
    PACK_2F32_BF16       (48 + _p), (48 + _p * 2), (48 + _p * 2 + 1)
    PACK_2F32_BF16       (56 + _p), (56 + _p * 2), (56 + _p * 2 + 1)
    %assign _p _p + 1
    %endrep

    R4_DS_STORE_B128     5, 48, K_LDS_BASE
    R4_DS_STORE_B128     5, 56, V_LDS_BASE
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Step 2: S = Q * K^T
    %assign _r 48
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    %assign _kc 0
    %rep 4
    R4_DS_LOAD_B128      56, 6, (_kc * 64 + 0)
    R4_DS_LOAD_B128      60, 6, (_kc * 64 + 16)
    R4_S_WAIT_DSCNT      0
    G1250_V_WMMA_F32_16X16X32_BF16 48, (16 + _kc * 8), 56, 48
    %assign _kc _kc + 1
    %endrep

    ; Step 3: Online Softmax
    R4_V_ADD_NC_U32_E32  9, 35, 1
    R4_V_CMP_LE_U32_E32  34, 9
    R4_V_MOV_B32_LIT     10, 0xF1800000
    times 1 dd 0x7e000000    ; v_nop. Fourth VALU slot before the mask reads WMMA result v48.
    %assign _m 0
    %rep 8
    R4_V_CNDMASK_B32_E32 (48 + _m), R_VSRC(48 + _m), 10
    %assign _m _m + 1
    %endrep

    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 1
    R4_V_ADD_NC_U32_E32  11, 38, 11

    %assign _m 0
    %rep 8
        R4_V_MOV_B32_E32     12, R_VSRC(48 + _m)
        %assign _xor 8
        %rep 4
        R4_V_XOR_B32_E32     13, R_IMM(_xor), 1
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
        R4_DS_BPERMUTE_B32   14, 13, 12
        R4_S_WAIT_DSCNT      0
        R4_V_MAX_NUM_F32_E32 12, R_VSRC(12), 14
        %assign _xor _xor >> 1
        %endrep
        R4_V_READFIRSTLANE_B32 40, 12

        R4_V_MOV_B32_E32     12, (48 + _m)
        R4_V_MAX_NUM_F32_E32 13, 40, 12
        R4_V_SUB_F32_E32     15, (48 + _m), 13
        R4_V_EXP_F32_E32     15, R_VSRC(15)
        R4_V_READFIRSTLANE_B32 (48 + _m), 13
        R4_V_READFIRSTLANE_B32 42, 15

        R4_V_SUB_F32_E32     12, R_VSRC(48 + _m), 13
        R4_V_EXP_F32_E32     (48 + _m), R_VSRC(12)

        R4_V_MOV_B32_E32     12, R_VSRC(48 + _m)
        %assign _xor 8
        %rep 4
        R4_V_XOR_B32_E32     13, R_IMM(_xor), 1
        R4_V_LSHLREV_B32_E32 13, R_IMM(2), 13
        R4_DS_BPERMUTE_B32   14, 13, 12
        R4_S_WAIT_DSCNT      0
        R4_V_ADD_F32_E32     12, R_VSRC(12), 14
        %assign _xor _xor >> 1
        %endrep
        R4_V_FMA_F32         12, (56 + _m), R_VSRC(15), R_VSRC(12)
        R4_V_READFIRSTLANE_B32 (56 + _m), 12

        %assign _dt 0
        %rep 8
        R4_V_MUL_F32_E32     (64 + _dt * 8 + _m), 42, (64 + _dt * 8 + _m)
        %assign _dt _dt + 1
        %endrep

        R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
        R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
        R4_DS_STORE_B32      11, (48 + _m), (_m * 64)
        R4_S_MOV_B32         S_EXEC_LO, 45

        %assign _m _m + 1
    %endrep
    R4_S_WAIT_DSCNT      0

    ; Step 4: Load P -> WMMA A-layout
    %assign _r 48
    %rep 8
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_V_CMP_GT_U32_E32  R_IMM(8), 1
    R4_S_AND_B32         S_EXEC_LO, S_EXEC_LO, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p_a_done

    R4_V_LSHLREV_B32_E32 11, R_IMM(6), 1
    R4_V_ADD_NC_U32_E32  11, 38, 11
    R4_DS_LOAD_B128      56, 11, 0
    R4_DS_LOAD_B128      60, 11, 16
    R4_S_WAIT_DSCNT      0
    PACK_2F32_BF16       48, 56, 57
    PACK_2F32_BF16       49, 58, 59
    PACK_2F32_BF16       50, 60, 61
    PACK_2F32_BF16       51, 62, 63

    R4_DS_LOAD_B128      56, 11, 32
    R4_DS_LOAD_B128      60, 11, 48
    R4_S_WAIT_DSCNT      0
    PACK_2F32_BF16       52, 56, 57
    PACK_2F32_BF16       53, 58, 59
    PACK_2F32_BF16       54, 60, 61
    PACK_2F32_BF16       55, 62, 63
.p_a_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

    ; Step 5: O += P * V
    %assign _dt 0
    %rep 8
        %assign _r 56
        %rep 8
        R4_V_MOV_B32_E32     _r, R_IMM(0)
        %assign _r _r + 1
        %endrep

        R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
        R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
        %assign _k 0
        %rep 8
        R4_DS_LOAD_B32       (56 + _k), 8, (_k * KV_ROW_STRIDE + _dt * 32)
        %assign _k _k + 1
        %endrep
        R4_S_WAIT_DSCNT      0
        R4_V_PERM_B32        56, R_VSRC(57), R_VSRC(56), R_VSRC(7)
        R4_V_PERM_B32        57, R_VSRC(59), R_VSRC(58), R_VSRC(7)
        R4_V_PERM_B32        58, R_VSRC(61), R_VSRC(60), R_VSRC(7)
        R4_V_PERM_B32        59, R_VSRC(63), R_VSRC(62), R_VSRC(7)

        R4_DS_LOAD_B32       60, 8, (8  * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       61, 8, (9  * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       62, 8, (10 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       63, 8, (11 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       12, 8, (12 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       13, 8, (13 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       14, 8, (14 * KV_ROW_STRIDE + _dt * 32)
        R4_DS_LOAD_B32       15, 8, (15 * KV_ROW_STRIDE + _dt * 32)
        R4_S_WAIT_DSCNT      0
        R4_V_PERM_B32        60, R_VSRC(61), R_VSRC(60), R_VSRC(7)
        R4_V_PERM_B32        61, R_VSRC(63), R_VSRC(62), R_VSRC(7)
        R4_V_PERM_B32        62, R_VSRC(13), R_VSRC(12), R_VSRC(7)
        R4_V_PERM_B32        63, R_VSRC(15), R_VSRC(14), R_VSRC(7)
        R4_S_MOV_B32         S_EXEC_LO, 45

        G1250_V_WMMA_F32_16X16X32_BF16 (64 + _dt * 8), 48, 56, (64 + _dt * 8)
        %if _dt < 7
            times 4 dd 0x7e000000    ; v_nop. Protect v56 before the next V tile.
        %else
            times 2 dd 0x7e000000    ; v_nop. Two more VALU slots precede v48 reuse on the loop edge.
        %endif
        %assign _dt _dt + 1
    %endrep

    R4_S_BARRIER
    R4_S_ADD_CO_U32      35, 35, R_IMM(16)
    R4_S_BRANCH          .tile_lp

.tiles_done:
    ; Store O_part[split_id, m=0..7, h, d=0..127] (DEV-scope for bar=0 merge!)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .o_st_done

    R4_S_LSHL_B32        29, 3,  R_IMM(15)          ; split_id * 32768
    R4_S_LSHL_B32        30, 26, R_IMM(9)           ; h * 512
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_ADD_CO_U32      4,  4,  29
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 1            ; v10 = lane_row * 4 (F32 offset)

    %assign _m 0
    %rep 8
        %assign _dt 0
        %rep 8
        G1250_GLOBAL_STORE_B32_DEV 10, (64 + _dt * 8 + _m), 4, (_m * 4096 + _dt * 64)
        %assign _dt _dt + 1
        %endrep
        %assign _m _m + 1
    %endrep
.o_st_done:
    R4_S_MOV_B32         S_EXEC_LO, 45

.store_ml_only:
    ; Lane 0 of each wave h stores ml_part[split_id, m=0..7, h, 0..1] (DEV-scope!)
    R4_V_AND_B32_E32     9, R_IMM(31), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 45, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ml_done

    R4_S_LSHL_B32        29, 3,  R_IMM(9)           ; split_id * 512
    R4_S_LSHL_B32        30, 26, R_IMM(3)           ; h * 8
    R4_S_ADD_CO_U32      29, 29, 30
    R4_S_ADD_CO_U32      64, 64, 29
    R4_S_ADD_CO_CI_U32   65, 65, R_IMM(0)

    R4_V_MOV_B32_E32     10, R_IMM(0)
    %assign _m 0
    %rep 8
    R4_V_MOV_B32_E32     12, (48 + _m)
    R4_V_MOV_B32_E32     13, (56 + _m)
    G1250_GLOBAL_STORE_B32_DEV 10, 12, 64, (_m * 64 + 0)
    G1250_GLOBAL_STORE_B32_DEV 10, 13, 64, (_m * 64 + 4)
    %assign _m _m + 1
    %endrep
.ml_done:
    R4_S_MOV_B32         S_EXEC_LO, 45
    R4_S_WAIT_STORECNT   0

    ; Optional bar=0 completion signal (every wave signals -> total = n_splits * 8 waves)
    R4_S_OR_B32          29, 68, 69
    R4_S_CMP_EQ_U32      29, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(1)
    G1250_GLOBAL_ATOMIC_ADD_U32_DEV 10, 11, 68
.exit:
    R4_S_ENDPGM
