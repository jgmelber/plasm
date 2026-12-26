; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_router_bucket_fused_tp4.asm
; Single-WG (8 Wave32s, 4096 B LDS, 32 VGPRs) Fused Top-8 MoE Router + EP4 Remap
; + Deterministic In-LDS M16 Bucketing for M <= 64 (TP4)!
;
; Launched `nobar` in parallel with k_cb_split_ag_preexp_norm_q4_tp4.asm:
; - Phase 1 (8 waves in parallel): computes Top-8 router + EP4 remap for tokens
;   m = wave_id, wave_id+8, ... < M; writes global topk_ids & topk_weights AND
;   stashes local_ids[m, 0..7] in LDS[2048 + m*32].
; - Intra-WG s_barrier (~10 ns, ZERO global memory traffic for topk_ids!).
; - Phase 2 (8 waves in parallel): counts all 64 local experts from LDS, prefix-
;   sums tile offsets, writes meta_out & tile_local_e (with optional pack_valid),
;   and scatters tile_tok_ids & tok_tile_slot in exact deterministic order!
;
; Kernarg (112B, 16B-aligned):
; +0x00: u64 rp_in          (f32[M, 1280], ws.rtr_preexp_out)
; +0x08: u64 topk_ids       (i32[M, 8])
; +0x10: u64 topk_weights   (f32[M, 8])
; +0x18: u64 router_bias    (f32[256] or 0)
; +0x20: u64 ep_remap_layer (u8[256] or 0)
; +0x28: u64 tile_local_e   (i32[max_tiles])
; +0x30: u64 tile_tok_ids   (i32[max_tiles * 16])
; +0x38: u64 tok_tile_slot  (i32[M, 8])
; +0x40: u64 meta_out       (u32[4])
; +0x48: u32 my_rank        (0..3)
; +0x4C: u32 M              (1..64)
; +0x50: f32 out_mult       (MS_OUT_MULT_F32)
; +0x54: u32 experts_per_gpu (64)
; +0x58: u32 max_tiles      (CB_MAX_TILES)
; +0x5C: u32 pack_valid     (0 = plain e, 1 = e | (valid << 8))
; +0x60..+0x6F: u64 _pad[2]
;
; Launch: block_x = 256, grid_x = 256 (1 WG!), lds_bytes = 4096, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro LDS_COUNT_TOK_64 0 ; uses v[24..31]=8 ids, v12=lane(0..31), v10=lane+32, acc v1(lo), v11(hi), scratch v2
    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  R_VSRC(24 + _k), 12
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 1
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 2
    R4_V_CMP_EQ_U32_E32  R_VSRC(24 + _k), 10
    R4_V_ADD_NC_U32_E32  2, R_IMM(1), 11
    R4_V_CNDMASK_B32_E32 11, R_VSRC(11), 2
    %assign _k _k + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 112, 4096, 32, 0, 0x80
times (256 - 64) db 0

    ; Save wave_id (s64 = 0..7) and lane (v0 = 0..31; keep original tid in v29? No, rebuild tid = wave*32 + lane!)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 64, 1                    ; s64 = wave_id (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane (0..31)

    ; Load Phase 1 kernargs (strictly aligned!)
    R4_S_LOAD_B256       32, 0, 0                   ; s[32:33]=rp_in, s[34:35]=ids, s[36:37]=weights, s[38:39]=bias
    R4_S_LOAD_B64        28, 0, 32                  ; s[28:29]=ep_remap
    R4_S_LOAD_B128       40, 0, 72                  ; s40=rank, s41=M, s42=out_mult, s43=epg
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         10, 40                     ; s10 = rank
    R4_S_MOV_B32         13, 41                     ; s13 = M
    R4_S_MOV_B32         12, 42                     ; s12 = out_mult
    R4_S_MOV_B32         11, 43                     ; s11 = epg (64)
    R4_S_MUL_I32         14, 10, 11                 ; s14 = rank * epg
    R4_S_ADD_CO_U32      15, 14, 11                 ; s15 = (rank + 1) * epg
    R4_S_MOV_B32_LIT     16, 0xBFB8AA3B             ; -log2(e)

    ; ========================================================================
    ; Phase 1: 8-Wave Parallel Top-8 Router + EP4 Remap + LDS Stash
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4
    R4_S_MOV_B32         2, 64                      ; s2 = m = wave_id
.rtr_tok_lp:
    R4_S_CMP_LT_U32      2, 13
    R4_S_CBRANCH_SCC0    .rtr_all_done

    ; rp_ptr (s[8:9]) = rp_in + m * 5120
    R4_S_LSHL_B32        44, 2, R_IMM(10)
    R4_S_LSHL_B32        45, 2, R_IMM(12)
    R4_S_ADD_CO_U32      44, 44, 45
    R4_S_ADD_CO_U32      8,  32, 44
    R4_S_ADD_CO_CI_U32   9,  33, R_IMM(0)

    ; ids_ptr (s[4:5]) = topk_ids + m * 32; w_ptr (s[6:7]) = topk_weights + m * 32
    R4_S_LSHL_B32        44, 2, R_IMM(5)
    R4_S_ADD_CO_U32      4,  34, 44
    R4_S_ADD_CO_CI_U32   5,  35, R_IMM(0)
    R4_S_ADD_CO_U32      6,  36, 44
    R4_S_ADD_CO_CI_U32   7,  37, R_IMM(0)

    R4_GLOBAL_LOAD_B32   8,  1, 8, 0
    R4_GLOBAL_LOAD_B32   9,  1, 8, 128
    R4_GLOBAL_LOAD_B32   10, 1, 8, 256
    R4_GLOBAL_LOAD_B32   11, 1, 8, 384
    R4_GLOBAL_LOAD_B32   12, 1, 8, 512
    R4_GLOBAL_LOAD_B32   13, 1, 8, 640
    R4_GLOBAL_LOAD_B32   14, 1, 8, 768
    R4_GLOBAL_LOAD_B32   15, 1, 8, 896
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (8 + _j), 12, (8 + _j)
    R4_V_MUL_F32_E32     (8 + _j), 16, (8 + _j)
    R4_V_EXP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    R4_V_ADD_F32_E32     (8 + _j), R_F1, (8 + _j)
    R4_V_RCP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep

    R4_S_OR_B32          26, 38, 39
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_bias

    R4_GLOBAL_LOAD_B32   24, 1, 38, 0
    R4_GLOBAL_LOAD_B32   25, 1, 38, 128
    R4_GLOBAL_LOAD_B32   26, 1, 38, 256
    R4_GLOBAL_LOAD_B32   27, 1, 38, 384
    R4_GLOBAL_LOAD_B32   28, 1, 38, 512
    R4_GLOBAL_LOAD_B32   29, 1, 38, 640
    R4_GLOBAL_LOAD_B32   30, 1, 38, 768
    R4_GLOBAL_LOAD_B32   31, 1, 38, 896
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (24 + _j), R_VSRC(8 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .bias_done

.no_bias:
    %assign _j 0
    %rep 8
    R4_V_MOV_B32_E32     (24 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep

.bias_done:
    R4_S_MOV_B32         18, R_IMM(0)
    R4_S_MOV_B32         19, R_IMM(8)
    R4_V_MOV_B32_LIT     19, 0xFF7FFFFF
    R4_V_MOV_B32_LIT     20, 0xFFFFFFFF
    R4_V_MOV_B32_E32     21, R_IMM(0)
    R4_V_MOV_B32_E32     22, R_IMM(0)
.top8_lp:
    R4_V_MOV_B32_E32     4, R_VSRC(24)
    R4_V_MOV_B32_E32     5, R_VSRC(0)
    R4_V_MOV_B32_E32     6, R_VSRC(8)
    R4_V_MOV_B32_E32     16, R_VSRC(0)

    %assign _j 1
    %rep 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    R4_V_CMP_GT_F32_E32  R_VSRC(24 + _j), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), (24 + _j)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 16
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     16, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 16
    R4_DS_BPERMUTE_B32   17, 16, 4
    R4_DS_BPERMUTE_B32   18, 16, 5
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 18
    %assign _xor _xor >> 1
    %endrep

    R4_V_READFIRSTLANE_B32 20, 5
    R4_S_AND_B32         24, 20, R_IMM(31)
    R4_S_LSHL_B32        24, 24, R_IMM(2)
    R4_V_MOV_B32_E32     16, 24
    R4_DS_BPERMUTE_B32   6,  16, 6
    R4_V_MOV_B32_E32     17, 20

    R4_V_MOV_B32_E32     16, R_VSRC(0)
    %assign _j 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  R_VSRC(16), 17
    R4_V_CNDMASK_B32_E32 (24 + _j), R_VSRC(24 + _j), 19
    %if _j < 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    %endif
    %assign _j _j + 1
    %endrep

    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     22, R_VSRC(22), 6

    R4_S_MOV_B32_LIT     21, 0xFFFFFFFF
    R4_V_MOV_B32_E32     7, R_IMM(0)

    R4_S_OR_B32          26, 28, 29
    R4_S_CMP_EQ_U32      26, R_IMM(0)
    R4_S_CBRANCH_SCC1    .contig_ep

    R4_S_LSHR_B32        26, 20, R_IMM(2)
    R4_S_LSHL_B32        26, 26, R_IMM(2)
    R4_S_ADD_CO_U32      24, 28, 26
    R4_S_ADD_CO_CI_U32   25, 29, R_IMM(0)
    R4_S_LOAD_B32        26, 24, 0
    R4_S_AND_B32         24, 20, R_IMM(3)
    R4_S_LSHL_B32        24, 24, R_IMM(3)
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        26, 26, 24
    R4_S_LSHR_B32        24, 26, R_IMM(5)
    R4_S_AND_B32         24, 24, R_IMM(7)
    R4_S_CMP_EQ_U32      24, 10
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_AND_B32         21, 26, R_IMM(31)
    R4_V_MOV_B32_E32     7, R_VSRC(6)
    R4_S_BRANCH          .record_slot

.contig_ep:
    R4_S_CMP_GE_U32      20, 14
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_CMP_LT_U32      20, 15
    R4_S_CBRANCH_SCC0    .record_slot
    R4_S_SUB_CO_U32      21, 20, 14
    R4_V_MOV_B32_E32     7, R_VSRC(6)

.record_slot:
    R4_V_MOV_B32_E32     23, 21
    R4_V_CMP_EQ_U32_E32  18, 0
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 23
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 7

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC1    .top8_lp

    R4_V_ADD_F32_LIT     22, 0x26901D7D, 22
    R4_V_RCP_F32_E32     22, R_VSRC(22)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22

    ; Write global topk_ids & topk_weights AND stash local_ids into LDS[2048 + m*32 + lane*4]
    R4_S_LSHL_B32        44, 2, R_IMM(5)            ; m * 32
    R4_V_ADD_NC_U32_E32  16, 44, 1                  ; m*32 + lane*4
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .rtr_st_sk
    R4_GLOBAL_STORE_B32  1, 20, 4, 0
    R4_GLOBAL_STORE_B32  1, 21, 6, 0
    R4_DS_STORE_B32      16, 20, 2048
.rtr_st_sk:
    R4_S_MOV_B32         S_EXEC_LO, 22

    R4_S_ADD_CO_U32      2, 2, R_IMM(8)
    R4_S_BRANCH          .rtr_tok_lp

.rtr_all_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Phase 2: In-LDS Deterministic 64-Expert M16 Bucketing (0 global reads!)
    ; ========================================================================
    R4_S_LOAD_B64        6,  0, 40                  ; s[6:7]=tile_local_e
    R4_S_LOAD_B128       8,  0, 48                  ; s[8:9]=tile_tok_ids, s[10:11]=tok_tile_slot
    R4_S_LOAD_B128       12, 0, 64                  ; s[12:13]=meta_out, s14=my_rank, s15=M
    R4_S_LOAD_B64        68, 0, 88                  ; s68=max_tiles, s69=pack_valid
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         14, 15                     ; s14 = M
    R4_S_MOV_B32         15, 68                     ; s15 = max_tiles
    R4_S_MOV_B32         70, 69                     ; s70 = pack_valid
    R4_S_MOV_B32         16, 64                     ; s16 = wave_id (0..7)

    R4_V_MOV_B32_E32     12, R_VSRC(0)              ; v12 = lane (0..31)
    R4_V_ADD_NC_U32_E32  10, R_IMM(32), 12          ; v10 = lane + 32 (32..63)
    ; Reconstruct tid in v0 = wave_id * 32 + lane
    R4_S_LSHL_B32        22, 16, R_IMM(5)
    R4_V_ADD_NC_U32_E32  0, 22, 12                  ; v0 = tid (0..255)

    ; Contiguous eighth [m_start..m_end) per wave (matches k_cb_moe_bucket_fast.asm!)
    R4_S_ADD_CO_U32      17, 14, R_IMM(7)
    R4_S_LSHR_B32        17, 17, R_IMM(3)           ; chunk = (M+7)>>3
    R4_S_MUL_I32         18, 16, 17                 ; m_start
    R4_S_ADD_CO_U32      19, 18, 17                 ; m_end
    R4_S_CMP_LT_U32      19, 14
    R4_S_CBRANCH_SCC1    .mend_ok
    R4_S_MOV_B32         19, 14
.mend_ok:
    R4_S_CMP_LT_U32      18, 19
    R4_S_CBRANCH_SCC1    .mstart_ok
    R4_S_MOV_B32         18, 19
.mstart_ok:

    ; --- Pass 1: count all 64 local experts directly from LDS[2048 + m*32] ---
    R4_V_MOV_B32_E32     1,  R_IMM(0)               ; v1 = cnt_lo[0..31]
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; v11 = cnt_hi[32..63]
    R4_S_MOV_B32         24, 18
.p1_lp:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .p1_done
    R4_S_LSHL_B32        22, 24, R_IMM(5)           ; m * 32
    R4_V_MOV_B32_E32     15, 22
    R4_DS_LOAD_B128      24, 15, 2048
    R4_DS_LOAD_B128      28, 15, 2064
    R4_S_WAIT_DSCNT      0
    LDS_COUNT_TOK_64
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .p1_lp
.p1_done:

    ; Store wave counts -> LDS[wave_id * 256 + lane*4 + {0, 128}]
    R4_S_LSHL_B32        22, 16, R_IMM(8)
    R4_V_LSHLREV_B32_E32 14, R_IMM(2), 12
    R4_V_ADD_NC_U32_E32  15, 22, 14
    R4_DS_STORE_B32      15, 1,  0
    R4_DS_STORE_B32      15, 11, 128
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Reduce across 8 waves -> v1 (cnt_lo), v16 (wave_off_lo), v11 (cnt_hi), v18 (wave_off_hi)
    R4_V_MOV_B32_E32     1,  R_IMM(0)
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_MOV_B32_E32     18, R_IMM(0)
    %assign _w 0
    %rep 8
    R4_DS_LOAD_B32       17, 14, (_w * 256)
    R4_DS_LOAD_B32       19, 14, (_w * 256 + 128)
    R4_S_WAIT_DSCNT      0
    R4_S_CMP_LT_U32      R_IMM(_w), 16
    R4_S_CBRANCH_SCC0    .no_wo_%[_w]
    R4_V_ADD_NC_U32_E32  16, R_VSRC(16), 17
    R4_V_ADD_NC_U32_E32  18, R_VSRC(18), 19
.no_wo_%[_w]:
    R4_V_ADD_NC_U32_E32  1,  R_VSRC(1),  17
    R4_V_ADD_NC_U32_E32  11, R_VSRC(11), 19
    %assign _w _w + 1
    %endrep

    ; Prefix sum n_tiles_lo = (v1 + 15) >> 4 -> v6 (saved), v3 (tile_off_lo), s26 (lo_total)
    R4_V_ADD_NC_U32_E32  6, R_IMM(15), 1
    R4_V_LSHRREV_B32_E32 6, R_IMM(4), 6
    R4_V_MOV_B32_E32     2, R_VSRC(6)

    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  3, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CNDMASK_B32_E32 3, R_VSRC(4), 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_DS_BPERMUTE_B32   4, 3, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(2), 4
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 2, R_VSRC(2), 5
    %assign _step (_step * 2)
    %endrep

    R4_V_SUB_NC_U32_E32  3, R_VSRC(2), 6            ; v3 = tile_off_lo[0..31]
    G1250_V_READLANE_B32_IMM 26, 2, 31              ; s26 = lo_total_tiles

    ; Prefix sum n_tiles_hi = (v11 + 15) >> 4 -> v7 (saved), v9 (tile_off_hi), s25 (total_tiles)
    R4_V_ADD_NC_U32_E32  7, R_IMM(15), 11
    R4_V_LSHRREV_B32_E32 7, R_IMM(4), 7
    R4_V_MOV_B32_E32     8, R_VSRC(7)

    %assign _step 1
    %rep 5
    R4_S_MOV_B32_LIT     29, (0x100000000 - _step)
    R4_V_ADD_NC_U32_E32  9, 29, 12
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_CNDMASK_B32_E32 9, R_VSRC(4), 9
    R4_V_LSHLREV_B32_E32 9, R_IMM(2), 9
    R4_DS_BPERMUTE_B32   4, 9, 8
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  5, R_VSRC(8), 4
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 12
    R4_V_CNDMASK_B32_E32 8, R_VSRC(8), 5
    %assign _step (_step * 2)
    %endrep

    R4_V_SUB_NC_U32_E32  9, R_VSRC(8), 7
    R4_V_ADD_NC_U32_E32  9, 26, 9                   ; v9 = tile_off_hi[32..63]
    G1250_V_READLANE_B32_IMM 25, 8, 31
    R4_S_ADD_CO_U32      25, 25, 26                 ; s25 = total_tiles

    ; Wave 0 lane 0 writes meta_out[0] = total_tiles
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_meta
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, 25
    R4_GLOBAL_STORE_B32  4, 5, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
.skip_meta:

    ; Parallel -1 init across all 256 threads
    R4_S_MOV_B32_LIT     29, 0xFFFFFFFF
    R4_S_MOV_B32_LIT     30, 256
    R4_V_MOV_B32_E32     15, 29

    ; 1. tile_local_e[total_tiles..max_tiles-1] = -1 (Wave 0 & 1 will overwrite [0..total_tiles-1])
    R4_S_MOV_B32         24, 25
.init_le_lp:
    R4_S_CMP_LT_U32      24, 15
    R4_S_CBRANCH_SCC0    .init_le_done
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  15, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 15, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_BRANCH          .init_le_lp
.init_le_done:

    ; 2. tile_tok_ids[0..total_tiles*16-1] = -1
    R4_S_LSHL_B32        26, 25, R_IMM(4)
    R4_S_MOV_B32         24, R_IMM(0)
.init_tt_lp:
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .init_tt_done
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 15, 8, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_BRANCH          .init_tt_lp
.init_tt_done:

    ; 3. tok_tile_slot[0..M*8-1] = -1
    R4_S_LSHL_B32        26, 14, R_IMM(3)
    R4_S_MOV_B32         24, R_IMM(0)
.init_ts_lp:
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .init_ts_done
    R4_V_ADD_NC_U32_E32  4, 24, 0
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 15, 10, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_BRANCH          .init_ts_lp
.init_ts_done:

    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER

    ; Fill tile_local_e: Wave 0 fills e=0..31 (cnt=v1, n_tiles=v6, off=v3), Wave 1 fills e=32..63 (cnt=v11, n_tiles=v7, off=v9)
    R4_V_MOV_B32_E32     22, R_IMM(16)              ; v22 = 16
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chk_fill_hi
    R4_S_MOV_B32         24, R_IMM(0)
.fill_lo_lp:
    R4_V_CMP_LT_U32_E32  24, 6
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .fill_lo_done
    R4_V_MOV_B32_E32     5, R_VSRC(12)              ; plain e (0..31)
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    R4_S_CBRANCH_SCC1    .lo_plain
    R4_S_LSHL_B32        27, 24, R_IMM(4)           ; 16 * t
    R4_V_MOV_B32_E32     4, 27
    R4_V_SUB_NC_U32_E32  5, R_VSRC(1), 4            ; rem = cnt_lo - 16*t
    R4_V_CMP_LT_U32_E32  R_IMM(16), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 22           ; valid = min(16, rem)
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 5
    R4_V_OR_B32_E32      5, R_VSRC(12), 5
.lo_plain:
    R4_V_ADD_NC_U32_E32  4, 24, 3
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  4, 5, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .fill_lo_lp
.fill_lo_done:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BRANCH          .fill_e_done

.chk_fill_hi:
    R4_S_CMP_EQ_U32      16, R_IMM(1)
    R4_S_CBRANCH_SCC0    .fill_e_done
    R4_S_MOV_B32         24, R_IMM(0)
.fill_hi_lp:
    R4_V_CMP_LT_U32_E32  24, 7
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .fill_hi_done
    R4_V_MOV_B32_E32     5, R_VSRC(10)              ; plain e (32..63)
    R4_S_CMP_EQ_U32      70, R_IMM(0)
    R4_S_CBRANCH_SCC1    .hi_plain
    R4_S_LSHL_B32        27, 24, R_IMM(4)
    R4_V_MOV_B32_E32     4, 27
    R4_V_SUB_NC_U32_E32  5, R_VSRC(11), 4           ; rem = cnt_hi - 16*t
    R4_V_CMP_LT_U32_E32  R_IMM(16), 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 22           ; valid = min(16, rem)
    R4_V_LSHLREV_B32_E32 5, R_IMM(8), 5
    R4_V_OR_B32_E32      5, R_VSRC(10), 5
.hi_plain:
    R4_V_ADD_NC_U32_E32  4, 24, 9
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  4, 5, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .fill_hi_lp
.fill_hi_done:
    R4_S_MOV_B32         S_EXEC_LO, 28
.fill_e_done:

    ; --- Pass 2 (All 8 waves): Scatter tokens from LDS[2048 + m*32] ---
    R4_V_LSHLREV_B32_E32 20, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  20, R_VSRC(20), 16         ; v20 = cur_slot_lo[0..31]
    R4_V_LSHLREV_B32_E32 21, R_IMM(4), 9
    R4_V_ADD_NC_U32_E32  21, R_VSRC(21), 18         ; v21 = cur_slot_hi[32..63]

    R4_S_MOV_B32         24, 18
.p2_lp:
    R4_S_CMP_LT_U32      24, 19
    R4_S_CBRANCH_SCC0    .p2_done
    R4_S_LSHL_B32        27, 24, R_IMM(5)           ; m * 32
    R4_V_MOV_B32_E32     15, 27
    R4_DS_LOAD_B128      24, 15, 2048
    R4_DS_LOAD_B128      28, 15, 2064
    R4_S_WAIT_DSCNT      0

    R4_V_MOV_B32_E32     13, 24                     ; v13 = m
    R4_V_MOV_B32_E32     14, 27                     ; v14 = m * 32
    %assign _k 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  R_VSRC(24 + _k), 12
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_lo_sk_%[_k]
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 20
    R4_GLOBAL_STORE_B32  4, 13, 8, 0                ; tile_tok_ids[slot] = m
    R4_GLOBAL_STORE_B32  14, 20, 10, (_k * 4)       ; tok_tile_slot[m*8+k] = slot
    R4_V_ADD_NC_U32_E32  20, R_IMM(1), 20
.p2_lo_sk_%[_k]:
    R4_S_MOV_B32         S_EXEC_LO, 28

    R4_V_CMP_EQ_U32_E32  R_VSRC(24 + _k), 10
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p2_hi_sk_%[_k]
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 21
    R4_GLOBAL_STORE_B32  4, 13, 8, 0                ; tile_tok_ids[slot] = m
    R4_GLOBAL_STORE_B32  14, 21, 10, (_k * 4)       ; tok_tile_slot[m*8+k] = slot
    R4_V_ADD_NC_U32_E32  21, R_IMM(1), 21
.p2_hi_sk_%[_k]:
    R4_S_MOV_B32         S_EXEC_LO, 28
    %assign _k _k + 1
    %endrep

    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_BRANCH          .p2_lp
.p2_done:

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
