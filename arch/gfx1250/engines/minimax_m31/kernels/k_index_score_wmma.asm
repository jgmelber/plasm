; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_index_score_wmma.asm - 8-Wave Zero-Serial-Loop BF16 WMMA Indexer Score
;
; All 8 key tiles (8 x 16 = 128 keys) of a completed 128-token block execute
; in parallel across the 8 waves (256 threads) of one workgroup, with direct
; global-to-VGPR key loads overlapped with 4x v_wmma_f32_16x16x32_bf16.
; Zero serial key loop, zero LDS key staging, and only ONE barrier at the end
; to max-reduce the 8 wave partials per query row.
;
; Modes (same assembly, parameterized at assemble time):
;   1. -DMM_SCORE_GQA_ABI (M=1 scalar, or -DMM_PREFILL M=8 verify/prefill):
;      Uses the 88-byte GQA kernarg (+32 pos, +64 iq, +72 ik_cache, +80 scores).
;      Q_TILES_PER_WG = 1 (up to 16 queries/WG), 88 VGPRs, 512 B LDS.
;      grid_x = max_blocks * 256, block_x = 256, lds = 512.
;   2. Default chunk ABI (M=64/256/1024, -DQ_TILES_PER_WG=2 -> 32 queries/WG):
;      Uses the 64-byte chunk kernarg (+0 iq, +8 ik_cache, +16 scores, +24 meta,
;      +32 block_table, +40 M, +44 iq_stride, +48 score_stride_b, +52 max_blocks,
;      +56 bt_stride). 128 VGPRs, 1024 B LDS.
;      grid_x = ceil(M / 32) * max_blocks * 256, block_x = 256, lds = 1024.
; ============================================================================
bits 64
%include "kernels/chunk_attention.inc"
%ifdef MM_SCORE_GQA_ABI
%include "prefill_layout.inc"
%define Q_TILES_PER_WG 1
%define ARG_BYTES 88
%ifdef MM_PREFILL
%define GQA_ROWS MM_ROWS
%else
%define GQA_ROWS 1
%endif
%elifdef MM_T4_PAGED
%define Q_TILES_PER_WG 1
%define ARG_BYTES 72
%else
%ifndef Q_TILES_PER_WG
%define Q_TILES_PER_WG 2
%endif
%define ARG_BYTES 64
%endif

%if Q_TILES_PER_WG == 1
%define LDS_WAVE_STRIDE 64
%define LDS_BYTES       512
%define VGPR_COUNT      88
%define A_BASE          48
%define C0_BASE         80
%elif Q_TILES_PER_WG == 2
%define LDS_WAVE_STRIDE 128
%define LDS_BYTES       1024
%define VGPR_COUNT      128
%define A_BASE          80
%define C0_BASE         112
%define C1_BASE         120
%else
%error "Q_TILES_PER_WG must be 1 or 2"
%endif

GFX1250_KERNEL_DESC 256, ARG_BYTES, LDS_BYTES, VGPR_COUNT, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
%ifdef MM_SCORE_GQA_ABI
    R4_S_LOAD_B32        26, 0, 32                  ; s26 = start_pos
    R4_S_LOAD_B128       4,  0, 64                  ; s[4:5]=iq, s[6:7]=ik_cache
    R4_S_LOAD_B64        8,  0, 80                  ; s[8:9]=scores
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         21, 2                      ; s21 = blk = tgid
    R4_S_MOV_B32         25, R_IMM(0)               ; s25 = q_base = 0
    R4_S_MOV_B32         14, R_IMM(GQA_ROWS)        ; s14 = M
    R4_S_MOV_B32_LIT     15, MM_ROW_BYTES           ; s15 = iq_stride
    R4_S_MOV_B32_LIT     16, MM_SCORE_BYTES         ; s16 = score_stride_b

    ; Early exit if last row has < 16 completed blocks or blk >= last_sb
    R4_S_ADD_CO_U32      17, 26, R_IMM(GQA_ROWS - 1)
    R4_S_LSHR_B32        17, 17, R_IMM(7)           ; s17 = last_sb
    R4_S_CMP_LT_U32      17, R_IMM(16)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_LT_U32      21, 17
    R4_S_CBRANCH_SCC0    .done

    ; Thread coordinates: v1=wave (0..7), s24=wave, v2=lane (0..31), v3=l_col (0..15), v4=l_half (0..1)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 1
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_AND_B32_E32     3, R_IMM(15), 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(4), 2

    ; Per-row need bitmask in s27: bit r set iff r < GQA_ROWS && sb_r >= 16 && blk < sb_r
    R4_V_ADD_NC_U32_E32  8, 26, 2                   ; start_pos + lane
    R4_V_LSHRREV_B32_E32 8, R_IMM(7), 8             ; v8 = sb_r
    R4_V_CMP_GT_U32_E32  14, 2                      ; lane < GQA_ROWS
    R4_S_MOV_B32         27, S_VCC_LO
    R4_V_CMP_LE_U32_E32  R_IMM(16), 8               ; sb_r >= 16
    R4_S_AND_B32         27, 27, S_VCC_LO
    R4_V_CMP_LT_U32_E32  21, 8                      ; blk < sb_r
    R4_S_AND_B32         27, 27, S_VCC_LO
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_S_MOV_B32         29, 21                     ; phys_blk = blk (contiguous)
%elifdef MM_T4_PAGED
    ; T4 per-sequence ScoreTileDesc mode:
    ; +0..+31: iq, ik_cache, scores, meta
    ; +32..+59: bt, n_tiles, iq_stride, score_stride_b, max_blocks, bt_stride
    ; +64: tile_descs (T4ScoreTileDesc[n_tiles]: {q_base, q_len, seq_slot, tile_max_blocks})
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=iq, s[6:7]=ik_cache, s[8:9]=scores, s[10:11]=meta
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=bt, s14=n_tiles, s15=iq_stride, s16=score_stride_b, s17=max_blocks, s18=bt_stride
    R4_S_LOAD_B64        36, 0, 64                  ; s[36:37]=tile_descs
    R4_S_WAIT_KMCNT      0

    ; Fast path for single-tile steps (n_tiles == 1): skip CHUNK_UDIV_MOD completely.
    R4_S_CMP_EQ_U32      14, R_IMM(1)
    R4_S_CBRANCH_SCC0    .t4_div_tiles
    R4_S_MOV_B32         21, 2                      ; s21 = blk = tgid
    R4_S_CMP_LT_U32      21, 17
    R4_S_CBRANCH_SCC0    .done
    R4_S_LOAD_B128       40, 36, 0                  ; issue tile_descs[0] load early
    R4_S_BRANCH          .t4_tile_issued
.t4_div_tiles:
    ; blk (s21) = tgid / n_tiles, q_tile (s22) = tgid % n_tiles
    CHUNK_UDIV_MOD       2, 14, 21, 22, 23, 2, 3
    R4_S_CMP_LT_U32      21, 17
    R4_S_CBRANCH_SCC0    .done
    ; Load ScoreTileDesc[q_tile] -> s40=q_base, s41=q_len, s42=seq_slot, s43=tile_max_blocks
    R4_S_LSHL_B32        32, 22, R_IMM(4)
    CHUNK_ADD_U64_U32    36, 32
    R4_S_LOAD_B128       40, 36, 0
.t4_tile_issued:
    ; Thread coordinates (runs while tile_descs load is in flight):
    ; v1=wave (0..7), s24=wave, v2=lane (0..31), v3=l_col (0..15), v4=l_half (0..1)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 1
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_AND_B32_E32     3, R_IMM(15), 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(4), 2
    R4_S_WAIT_KMCNT      0

    ; Guard BEFORE any block_table or RowMeta reads!
    R4_S_CMP_EQ_U32      42, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_EQ_U32      41, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_LT_U32      43, R_IMM(16)
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_LT_U32      21, 43
    R4_S_CBRANCH_SCC0    .done

    R4_S_MOV_B32         25, 40                     ; s25 = q_base
    R4_S_ADD_CO_U32      14, 40, 41                 ; s14 = q_base + q_len (bounds Q0 loads strictly to q_len!)
    R4_S_MOV_B32         28, 42                     ; s28 = seq_slot (single sequence per tile!)

    ; Issue uniform scalar block_table load (cached in K$, overlaps with RowMeta vector load)
    R4_S_MOV_B32         29, 21                     ; default phys_blk = blk when bt == NULL
    R4_S_OR_B32          34, 12, 13
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .t4_bt_contig
    R4_S_MUL_I32         34, 28, 18                 ; seq_slot * bt_stride
    R4_S_ADD_CO_U32      34, 34, 21                 ; + blk
    R4_S_LSHL_B32        32, 34, R_IMM(2)
    R4_S_LSHR_B32        33, 34, R_IMM(30)
    R4_S_ADD_CO_U32      32, 12, 32
    R4_S_ADD_CO_CI_U32   33, 13, 33
    R4_S_LOAD_B32        29, 32, 0                  ; s29 = bt[seq_slot * bt_stride + blk] (KMCNT)
.t4_bt_contig:

    ; Load per-row score_blocks ONLY for lane < q_len (<= 16) while block_table S_LOAD is in flight
    R4_V_ADD_NC_U32_E32  5, 25, 2                   ; v5 = q_base + lane
    R4_V_MOV_B32_E32     8, R_IMM(0)                ; v8 = sb_r
    R4_V_CMP_GT_U32_E32  41, 2                      ; lane < q_len
    R4_S_MOV_B32         30, S_VCC_LO
    R4_S_AND_SAVEEXEC_B32 31, 30
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 5            ; q_row * 16
    R4_GLOBAL_LOAD_B32   8, 10, 10, 8               ; score_blocks (+8) (LOADCNT)
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 31

    ; Build 16-bit need mask s27: lane < q_len && sb_r >= 16 && blk < sb_r
    R4_V_CMP_LE_U32_E32  R_IMM(16), 8
    R4_S_AND_B32         27, 30, S_VCC_LO
    R4_V_CMP_LT_U32_E32  21, 8
    R4_S_AND_B32         27, 27, S_VCC_LO
    R4_S_WAIT_KMCNT      0                          ; drain s29 before potential early exit or ik_cache use
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
%else
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=iq, s[6:7]=ik_cache, s[8:9]=scores, s[10:11]=meta
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=bt, s14=M, s15=iq_stride, s16=score_stride_b, s17=max_blocks, s18=bt_stride
    R4_S_WAIT_KMCNT      0

    ; n_qtiles (s20) = ceil(M / (16 * Q_TILES_PER_WG))
%if Q_TILES_PER_WG == 2
    R4_S_ADD_CO_U32      20, 14, R_IMM(31)
    R4_S_LSHR_B32        20, 20, R_IMM(5)
%else
    R4_S_ADD_CO_U32      20, 14, R_IMM(15)
    R4_S_LSHR_B32        20, 20, R_IMM(4)
%endif

    ; blk (s21) = tgid / n_qtiles, q_tile (s22) = tgid % n_qtiles
    CHUNK_UDIV_MOD       2, 20, 21, 22, 23, 2, 3
    R4_S_CMP_LT_U32      21, 17
    R4_S_CBRANCH_SCC0    .done

    ; Thread coordinates: v1=wave (0..7), s24=wave, v2=lane (0..31), v3=l_col (0..15), v4=l_half (0..1)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 1
    R4_V_AND_B32_E32     2, R_IMM(31), 0
    R4_V_AND_B32_E32     3, R_IMM(15), 2
    R4_V_LSHRREV_B32_E32 4, R_IMM(4), 2

    ; q_base (s25) = q_tile * (16 * Q_TILES_PER_WG)
%if Q_TILES_PER_WG == 2
    R4_S_LSHL_B32        25, 22, R_IMM(5)
%else
    R4_S_LSHL_B32        25, 22, R_IMM(4)
%endif

    ; Every wave checks all 16*Q_TILES_PER_WG queries directly from RowMeta (zero LDS barriers!)
    R4_V_ADD_NC_U32_E32  5, 25, 2                   ; v5 = q_base + lane
    R4_V_MOV_B32_E32     8, R_IMM(0)                ; v8 = sb
    R4_V_MOV_B32_E32     9, R_IMM(0)                ; v9 = seq_slot
    R4_V_CMP_GT_U32_E32  14, 5                      ; q_row < M
    R4_S_MOV_B32         30, S_VCC_LO
%if Q_TILES_PER_WG == 1
    R4_V_CMP_GT_U32_E32  R_IMM(16), 2               ; lane < 16
    R4_S_AND_B32         30, 30, S_VCC_LO
%endif
    R4_S_AND_SAVEEXEC_B32 31, 30
    R4_V_LSHLREV_B32_E32 10, R_IMM(4), 5            ; q_row * 16
    R4_GLOBAL_LOAD_B32   9, 10, 10, 4               ; seq_slot (+4)
    R4_GLOBAL_LOAD_B32   8, 10, 10, 8               ; score_blocks (+8)
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 31

    ; Build 32-bit need mask s27 (bits 0..15 = Q0, bits 16..31 = Q1)
    R4_V_CMP_LE_U32_E32  R_IMM(16), 8               ; sb >= 16
    R4_S_AND_B32         27, 30, S_VCC_LO
    R4_V_CMP_LT_U32_E32  21, 8                      ; blk < sb
    R4_S_AND_B32         27, 27, S_VCC_LO
    R4_S_CMP_EQ_U32      27, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_V_READFIRSTLANE_B32 28, 9                    ; s28 = seq_slot of tile
    CHUNK_RESOLVE_BLK    29, 21, 28, 12, 18, 32, 34, 10, 11
%endif

    ; Advance index_cache base (s[6:7]) += (u64)phys_blk * 32768 + wave * 4096
    R4_S_LSHL_B32        32, 29, R_IMM(15)
    R4_S_LSHR_B32        33, 29, R_IMM(17)
    R4_S_ADD_CO_U32      6, 6, 32
    R4_S_ADD_CO_CI_U32   7, 7, 33
    R4_S_LSHL_B32        32, 24, R_IMM(12)          ; wave * 4096 (16 keys x 256 B)
    CHUNK_ADD_U64_U32    6, 32

    ; Advance iq base (s[4:5]) += (u64)q_base * iq_stride
    CHUNK_ADD_MUL_U64    4, 25, 15, 32, 33

    ; Load Q0 (v[16:47], rows q_base + 0..15) and optionally Q1 (v[48:79], rows q_base + 16..31)
    %assign i 0
    %rep 32 * Q_TILES_PER_WG
        R4_V_MOV_B32_E32 16+i, R_IMM(0)
        %assign i i+1
    %endrep

    R4_V_MUL_LO_U32      13, R_VSRC(3), 15          ; l_col * iq_stride
    R4_V_LSHLREV_B32_E32 11, R_IMM(5), 4            ; l_half * 32
    R4_V_ADD_NC_U32_E32  13, R_VSRC(11), 13         ; v13 = l_col * iq_stride + l_half * 32

    ; Load Q0 guarded by (q_base + l_col < M)
    R4_V_ADD_NC_U32_E32  5, 25, 3
    R4_V_CMP_GT_U32_E32  14, 5
    R4_S_AND_SAVEEXEC_B32 34, S_VCC_LO
    %assign ks 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (16 + 8*ks),     13, 4, (64*ks)
        R4_GLOBAL_LOAD_B128 (16 + 8*ks + 4), 13, 4, (64*ks + 16)
        %assign ks ks+1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 34

%if Q_TILES_PER_WG == 2
    ; Load Q1 guarded by (q_base + 16 + l_col < M)
    R4_S_LSHL_B32        32, 15, R_IMM(4)           ; 16 * iq_stride
    R4_V_ADD_NC_U32_E32  13, 32, 13                 ; v13 = (16 + l_col) * iq_stride + l_half * 32
    R4_V_ADD_NC_U32_E32  5, R_IMM(16), 5            ; q_base + 16 + l_col
    R4_V_CMP_GT_U32_E32  14, 5
    R4_S_AND_SAVEEXEC_B32 34, S_VCC_LO
    %assign ks 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (48 + 8*ks),     13, 4, (64*ks)
        R4_GLOBAL_LOAD_B128 (48 + 8*ks + 4), 13, 4, (64*ks + 16)
        %assign ks ks+1
    %endrep
    R4_S_MOV_B32         S_EXEC_LO, 34
%endif
    R4_S_WAIT_LOADCNT    0

    ; Direct global-to-VGPR load of this wave's 16 keys (4096 B) into v[A_BASE .. A_BASE+31]
    ; v12 = l_col * 256 + l_half * 32
    R4_V_LSHLREV_B32_E32 12, R_IMM(8), 3
    R4_V_ADD_NC_U32_E32  12, R_VSRC(11), 12
    %assign ks 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (A_BASE + 8*ks),     12, 6, (64*ks)
        R4_GLOBAL_LOAD_B128 (A_BASE + 8*ks + 4), 12, 6, (64*ks + 16)
        %assign ks ks+1
    %endrep

    ; Zero WMMA accumulator(s) while K loads are in flight
    %assign i 0
    %rep 8
        R4_V_MOV_B32_E32 C0_BASE+i, R_IMM(0)
%if Q_TILES_PER_WG == 2
        R4_V_MOV_B32_E32 C1_BASE+i, R_IMM(0)
%endif
        %assign i i+1
    %endrep

    ; Pipelined 4x WMMA (K = 128 = 4 x 32): wait only for the current ks's 2 loads!
    %assign ks 0
    %rep 4
        R4_S_WAIT_LOADCNT (6 - 2*ks)
        G1250_V_WMMA_F32_16X16X32_BF16 C0_BASE, (A_BASE + 8*ks), (16 + 8*ks), C0_BASE
%if Q_TILES_PER_WG == 2
        G1250_V_WMMA_F32_16X16X32_BF16 C1_BASE, (A_BASE + 8*ks), (48 + 8*ks), C1_BASE
%endif
        %assign ks ks+1
    %endrep
    G1250_WMMA_WAIT_VALU_BF16

    ; Per-lane max over 8 keys (half-wave), then combine l_half=0 and l_half=1 via ds_bpermute
    R4_V_MOV_B32_E32     14, R_VSRC(C0_BASE)
    %assign i 1
    %rep 7
        R4_V_MAX_NUM_F32_E32 14, R_VSRC(C0_BASE+i), 14
        %assign i i+1
    %endrep
%if Q_TILES_PER_WG == 2
    R4_V_MOV_B32_E32     15, R_VSRC(C1_BASE)
    %assign i 1
    %rep 7
        R4_V_MAX_NUM_F32_E32 15, R_VSRC(C1_BASE+i), 15
        %assign i i+1
    %endrep
%endif

    R4_V_XOR_B32_E32     10, R_IMM(16), 2
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 10
    R4_DS_BPERMUTE_B32   11, 10, 14
%if Q_TILES_PER_WG == 2
    R4_DS_BPERMUTE_B32   12, 10, 15
%endif
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 14, R_VSRC(11), 14
%if Q_TILES_PER_WG == 2
    R4_V_MAX_NUM_F32_E32 15, R_VSRC(12), 15
%endif

    ; Publish wave's 16 (or 32) per-query maxima to LDS (lanes 0..15 only), then ONE barrier!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4                ; l_half == 0 (lanes 0..15)
    R4_S_AND_SAVEEXEC_B32 34, S_VCC_LO
%if Q_TILES_PER_WG == 2
    R4_S_LSHL_B32        32, 24, R_IMM(7)           ; wave * 128
%else
    R4_S_LSHL_B32        32, 24, R_IMM(6)           ; wave * 64
%endif
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 3            ; l_col * 4
    R4_V_ADD_NC_U32_E32  10, 32, 10
    R4_DS_STORE_B32      10, 14, 0
%if Q_TILES_PER_WG == 2
    R4_DS_STORE_B32      10, 15, 64
%endif
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 34
    R4_S_BARRIER

    ; Wave 0 reduces Q0 (q_base + 0..15); wave 1 reduces Q1 (q_base + 16..31) in parallel!
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC1    .red_q0
%if Q_TILES_PER_WG == 2
    R4_S_CMP_EQ_U32      24, R_IMM(1)
    R4_S_CBRANCH_SCC1    .red_q1
%endif
    R4_S_ENDPGM

.red_q0:
    ; Activate only lanes 0..15 with need bit set (s30 = s27 & 0xFFFF)
    R4_S_LSHL_B32        30, 27, R_IMM(16)
    R4_S_LSHR_B32        30, 30, R_IMM(16)
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 3            ; l_col * 4
    %assign w 0
    %rep 8
        R4_DS_LOAD_B32   16+w, 10, (w * LDS_WAVE_STRIDE)
        %assign w w+1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign w 1
    %rep 7
        R4_V_MAX_NUM_F32_E32 16, R_VSRC(16+w), 16
        %assign w w+1
    %endrep
    ; scores base += q_base * score_stride_b + blk * 4
    CHUNK_ADD_MUL_U64    8, 25, 16, 32, 33
    R4_S_LSHL_B32        32, 21, R_IMM(2)
    CHUNK_ADD_U64_U32    8, 32
    R4_V_MUL_LO_U32      10, R_VSRC(3), 16          ; l_col * score_stride_b
    R4_GLOBAL_STORE_B32  10, 16, 8, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

%if Q_TILES_PER_WG == 2
.red_q1:
    ; Activate only lanes 0..15 for Q1 (s30 = s27 >> 16)
    R4_S_LSHR_B32        30, 27, R_IMM(16)
    R4_S_MOV_B32         S_EXEC_LO, 30
    R4_S_CBRANCH_EXECZ   .done
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 3            ; l_col * 4
    %assign w 0
    %rep 8
        R4_DS_LOAD_B32   16+w, 10, (w * LDS_WAVE_STRIDE + 64)
        %assign w w+1
    %endrep
    R4_S_WAIT_DSCNT      0
    %assign w 1
    %rep 7
        R4_V_MAX_NUM_F32_E32 16, R_VSRC(16+w), 16
        %assign w w+1
    %endrep
    ; scores base += (q_base + 16) * score_stride_b + blk * 4
    R4_S_ADD_CO_U32      25, 25, R_IMM(16)
    CHUNK_ADD_MUL_U64    8, 25, 16, 32, 33
    R4_S_LSHL_B32        32, 21, R_IMM(2)
    CHUNK_ADD_U64_U32    8, 32
    R4_V_MUL_LO_U32      10, R_VSRC(3), 16          ; l_col * score_stride_b
    R4_GLOBAL_STORE_B32  10, 16, 8, 0
    R4_S_WAIT_STORECNT   0
%endif
.done:
    R4_S_ENDPGM
