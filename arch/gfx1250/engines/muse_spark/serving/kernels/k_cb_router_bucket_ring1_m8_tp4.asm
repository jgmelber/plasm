; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_cb_router_bucket_ring1_m8_tp4.asm
; Single-WG (8 Wave32s, 12288 B LDS, 32 VGPRs) Specialized EP Ring-1 M<=8
; Fused Top-8 MoE Router + Exact 3-Pass Ring-1 Integer Load Balancer
; + Deterministic Dense M16 Bucketing (TP4, E_total=256, 64 experts/rank,
; contiguous EP).
;
; SOTA Reference: vLLM #73204 (084a8d1b), RING.md & ringcheck.py:
; - Each GPU rank r in {0,1,2,3} holds:
;     * Primary 64 experts (global 64*r .. 64*r+63) at physical IDs 0..63
;     * Replicated previous rank's 64 experts (prev = (r+3)&3) at physical
;       IDs 64..127.
; - Zero-message deterministic router:
;     1. Computes exact baseline FP32 sigmoid + optional router_bias + Top-8
;        selection (exact baseline XOR 16->8->4->2->1 strict-GT tie-break,
;        PR #32 canonical lane-0 winner broadcast, zero ds_bpermute) and
;        FP32 weight normalization WITHOUT masking foreign experts.
;     2. Writes K_mat[m][global_e] = orig_k (0..7) into -1-initialized LDS
;        [0..8191] and top8_w[m][orig_k] into LDS [8192..8447].
;     3. 256 threads (1 thread per global expert e = 0..255) read all 8 rows
;        of K_mat[0..7][e] conflict-free, ballot active experts per wave into
;        8 u32 masks at LDS [8448..8479].
;     4. Exact SALU Ring-1 solver:
;          n[i] = popcnt64(mask[2*i..2*i+1])
;          L    = max(ceil(sum(n)/4), ceil(max(n)/2), ceil(max_adj_pair/3))
;          x    = [0,0,0,0]; 3 simultaneous passes:
;                 x_next[i] = max(0, n[i] + x[(i+3)&3] - L)
;     5. Each active expert e (primary i = e>>6, loc = e&63, ordinal j via
;        v_mbcnt_lo_u32_b32):
;          - If j < x[i]: moved to successor (i+1)&3, phys_id = 64 + loc,
;            tile = (n[(i+1)&3] - x[(i+1)&3]) + j
;          - Else: stays on primary i, phys_id = loc, tile = j - x[i]
;     6. Executing rank my_rank writes exact baseline ABI outputs:
;          meta_out[0]       = my_total_tiles = (n[my_rank]-x[my_rank]) + x[prev]
;          tile_local_e[t]   = pack_valid ? (phys_id | (valid_cnt<<8)) : phys_id
;                              (-1 for [my_total_tiles .. max_tiles-1])
;          tile_tok_ids[16*t + ord] = ascending m (-1 for unused slots)
;          tok_tile_slot[m*8 + k]   = 16*t + ord (-1 for non-owned)
;          topk_ids[m*8 + k]        = phys_id (-1 for non-owned)
;          topk_weights[m*8 + k]    = norm_w (0.0f for non-owned)
;
; Kernarg (112B, 16B-aligned — 100% identical ABI to k_cb_router_bucket_fused_tp4):
; +0x00: u64 rp_in           (f32[M, 1280], ws.rtr_preexp_out)
; +0x08: u64 topk_ids        (i32[M, 8])
; +0x10: u64 topk_weights    (f32[M, 8])
; +0x18: u64 router_bias     (f32[256] or 0)
; +0x20: u64 ep_remap_layer  (unused; contiguous EP specialized)
; +0x28: u64 tile_local_e    (i32[max_tiles])
; +0x30: u64 tile_tok_ids    (i32[max_tiles * 16])
; +0x38: u64 tok_tile_slot   (i32[M, 8])
; +0x40: u64 meta_out        (u32[4])
; +0x48: u32 my_rank         (0..3)
; +0x4C: u32 M               (1..8)
; +0x50: f32 out_mult        (MS_OUT_MULT_F32)
; +0x54: u32 experts_per_gpu (64)
; +0x58: u32 max_tiles       (CB_MAX_TILES)
; +0x5C: u32 pack_valid      (0 = plain phys_id, 1 = phys_id | (valid_cnt << 8))
; +0x60..+0x6F: u64 _pad[2]
;
; Disjoint LDS Layout (12288 B = 12 KiB, zero overlap):
;   [   0 ..  8191] (8192 B): K_mat[8][256] of i32 (m*1024 + e*4)
;   [8192 ..  8447] ( 256 B): top8_w[8][8]  of f32 (8192 + m*32 + k*4)
;   [8448 ..  8479] (  32 B): active_mask[8] of u32 (8448 + wave_id*4)
;   [8480 .. 12287] (3808 B): reserved padding
;
; Launch: grid_x = 256, block_x = 256 (1 WG!), lds_bytes = 12288, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; --- Verified GFX1250-STRICT ISA Macros (all verified via llvm-mc --mcpu=gfx1250-strict) ---

%macro G1250_V_READLANE_B32_IMM 3 ; sdst, vsrc, lane_imm (0..31)
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_READLANE_B32_SGPR 3 ; sdst, vsrc, ssrc_lane
    dd (0xD7600000 | ((%1) & 0x7F))
    dd (0x02000000 | (((%3) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_PERMLANE16_SWAP_B32 2 ; vdst (vgpr), vsrc (vgpr)
    dd (0x7E009300 | (((%1) & 0xFF) << 17) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_MOV_B32_DPP 3 ; vdst, vsrc0, dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_BCNT1_I32_B32 2 ; sdst, ssrc0
    dd (0xBE801800 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_BCNT1_I32_B64 2 ; sdst, ssrc0_even
    dd (0xBE801900 | (((%1) & 0x7F) << 16) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_MAX_U32 3 ; sdst, ssrc0, ssrc1
    dd (0x8A800000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_MAX_I32 3 ; sdst, ssrc0, ssrc1
    dd (0x8A000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_S_CSELECT_B32 3 ; sdst, ssrc0 (if scc=1), ssrc1 (if scc=0)
    dd (0x98000000 | (((%1) & 0x7F) << 16) | (((%3) & 0xFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_MBCNT_LO_U32_B32 3 ; vdst, src0 (9-bit), src1 (9-bit)
    dd (0xD71F0000 | ((%1) & 0xFF))
    dd (0x02000000 | (((%3) & 0x1FF) << 9) | ((%2) & 0x1FF))
%endmacro

%macro G1250_V_SUBREV_NC_U32_E32 3 ; vdst, src0 (9-bit), vsrc1 (8-bit vgpr): vdst = vsrc1 - src0
    dd ((0x27 << 25) | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
%endmacro

; Grouped 8x sigmoid on v[8..15]: s60 = out_mult, s16 = -log2(e)
; Exact baseline FP32 op sequence per element: rcp(1.0f + exp2((-log2(e)) * (out_mult * x)))
%macro SIGMOID_8X 0
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (8 + _j), 60, (8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (8 + _j), 16, (8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_EXP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (8 + _j), R_F1, (8 + _j)
    %assign _j _j + 1
    %endrep
    %assign _j 0
    %rep 8
    R4_V_RCP_F32_E32     (8 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep
%endmacro

GFX1250_KERNEL_DESC 256, 112, 12288, 32, 0, 0x80
times (256 - 64) db 0

    ; ========================================================================
    ; Prologue: Preserve tid (v3), wave_id (s64), lane (v0), lane*4 (v1);
    ; issue ALL kernarg SMEM loads + parallel 8192 B K_mat = -1 LDS init!
    ; ========================================================================
    R4_V_MOV_B32_E32     3, R_VSRC(0)               ; v3  = tid (0..255)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 64, 1                    ; s64 = wave_id (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0  = lane (0..31)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1  = lane * 4 (constant throughout)

    ; Strictly aligned SMEM loads for entire 112B kernarg struct
    R4_S_LOAD_B256       32, 0, 0                   ; s[32:33]=rp_in, s[34:35]=ids, s[36:37]=weights, s[38:39]=bias
    R4_S_LOAD_B64        56, 0, 40                  ; s[56:57]=tile_local_e
    R4_S_LOAD_B128       48, 0, 48                  ; s[48:49]=tile_tok_ids, s[50:51]=tok_tile_slot
    R4_S_LOAD_B128       52, 0, 64                  ; s[52:53]=meta_out, s54=my_rank, s55=M
    R4_S_LOAD_B128       60, 0, 80                  ; s60=out_mult, s61=epg, s62=max_tiles, s63=pack_valid

    ; Initialize K_mat[8][256] (LDS [0..8191]) to -1 (0xFFFFFFFF) in parallel
    ; across all 256 threads (2x ds_store_b128 per thread, hidden behind SMEM!)
    R4_S_MOV_B32_LIT     19, 0xFFFFFFFF             ; s19 = -1 (constant throughout kernel)
    R4_V_MOV_B32_E32     24, 19
    R4_V_MOV_B32_E32     25, 19
    R4_V_MOV_B32_E32     26, 19
    R4_V_MOV_B32_E32     27, 19
    R4_V_LSHLREV_B32_E32 28, R_IMM(4), 3            ; v28 = tid * 16 (0..4080)
    R4_DS_STORE_B128     28, 24, 0                  ; K_mat bytes [0..4095]    = -1
    R4_DS_STORE_B128     28, 24, 4096               ; K_mat bytes [4096..8191] = -1

    ; Pre-init v20/v21 unconditionally so all CFG paths define them cleanly
    R4_V_MOV_B32_E32     20, R_IMM(0)
    R4_V_MOV_B32_E32     21, R_IMM(0)

    R4_S_WAIT_KMCNT      0

    ; ========================================================================
    ; Phase 1: 8-Wave Parallel Top-8 Router (m = wave_id < M, NO foreign mask!)
    ; ========================================================================
    R4_S_CMP_LT_U32      64, 55                     ; wave_id < M?
    R4_S_CBRANCH_SCC0    .p1_barrier

    ; rp_ptr (s[8:9]) = rp_in + m * 5120
    R4_S_LSHL_B32        44, 64, R_IMM(10)
    R4_S_LSHL_B32        45, 64, R_IMM(12)
    R4_S_ADD_CO_U32      44, 44, 45
    R4_S_ADD_CO_U32      8,  32, 44
    R4_S_ADD_CO_CI_U32   9,  33, R_IMM(0)

    R4_S_MOV_B32_LIT     16, 0xBFB8AA3B             ; -log2(e)
    R4_S_OR_B32          17, 38, 39                 ; router_bias != 0?

    ; Issue 8 coalesced global_load_b32 for rp_in[m, 0..255] -> v[8..15]
    R4_GLOBAL_LOAD_B32   8,  1, 8, 0
    R4_GLOBAL_LOAD_B32   9,  1, 8, 128
    R4_GLOBAL_LOAD_B32   10, 1, 8, 256
    R4_GLOBAL_LOAD_B32   11, 1, 8, 384
    R4_GLOBAL_LOAD_B32   12, 1, 8, 512
    R4_GLOBAL_LOAD_B32   13, 1, 8, 640
    R4_GLOBAL_LOAD_B32   14, 1, 8, 768
    R4_GLOBAL_LOAD_B32   15, 1, 8, 896

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .p1_nobias

    ; --- Path 1A: router_bias != 0 (overlapped behind 40 sigmoid VALU ops) ---
    R4_GLOBAL_LOAD_B32   24, 1, 38, 0
    R4_GLOBAL_LOAD_B32   25, 1, 38, 128
    R4_GLOBAL_LOAD_B32   26, 1, 38, 256
    R4_GLOBAL_LOAD_B32   27, 1, 38, 384
    R4_GLOBAL_LOAD_B32   28, 1, 38, 512
    R4_GLOBAL_LOAD_B32   29, 1, 38, 640
    R4_GLOBAL_LOAD_B32   30, 1, 38, 768
    R4_GLOBAL_LOAD_B32   31, 1, 38, 896
    R4_S_WAIT_LOADCNT    8                          ; wait ONLY for rp_in loads!
    SIGMOID_8X
    R4_S_WAIT_LOADCNT    0                          ; bias loads returned during sigmoid!
    %assign _j 0
    %rep 8
    R4_V_ADD_F32_E32     (24 + _j), R_VSRC(8 + _j), (24 + _j)
    %assign _j _j + 1
    %endrep
    R4_S_BRANCH          .p1_top8

    ; --- Path 1B: router_bias == 0 (disjoint CFG, zero UNDEF-PATH!) ---
.p1_nobias:
    R4_S_WAIT_LOADCNT    0
    SIGMOID_8X
    %assign _j 0
    %rep 8
    R4_V_MOV_B32_E32     (24 + _j), R_VSRC(8 + _j)
    %assign _j _j + 1
    %endrep

.p1_top8:
    R4_S_MOV_B32         18, R_IMM(0)               ; s18 = k (0..7)
    R4_S_MOV_B32         15, R_IMM(8)               ; s15 = 8
    R4_V_MOV_B32_LIT     19, 0xFF7FFFFF             ; v19 = -FLT_MAX
    R4_V_MOV_B32_E32     22, R_IMM(0)               ; v22 = sum8 = 0.0f
.top8_lp:
    ; In-lane 8-slot strict-GT argmax (j = 0..7, lower slot wins ties)
    R4_V_MOV_B32_E32     4,  R_VSRC(24)             ; v4  = best sel score
    R4_V_MOV_B32_E32     5,  R_VSRC(0)              ; v5  = best global_e
    R4_V_MOV_B32_E32     6,  R_VSRC(8)              ; v6  = best unbiased prob
    R4_V_MOV_B32_E32     16, R_VSRC(0)              ; v16 = lane + 32*j

    %assign _j 1
    %rep 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    R4_V_CMP_GT_F32_E32  R_VSRC(24 + _j), 4
    R4_V_CNDMASK_B32_E32 4, R_VSRC(4), (24 + _j)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 16
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), (8 + _j)
    %assign _j _j + 1
    %endrep

    ; Cross-lane 32-way strict-GT argmax in EXACT baseline XOR order 16->8->4->2->1
    ; (zero ds_bpermute, zero s_wait_dscnt, 100% bit-exact ties on lane 0!)
    R4_V_MOV_B32_E32            17, R_VSRC(4)
    R4_V_MOV_B32_E32            18, R_VSRC(5)
    G1250_V_PERMLANE16_SWAP_B32 4, 17
    G1250_V_PERMLANE16_SWAP_B32 5, 18
    R4_V_CMP_GT_F32_E32         R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32        4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32        5, R_VSRC(5), 18

    G1250_V_MOV_B32_DPP         17, 4, 0x0168       ; row_xmask:8
    G1250_V_MOV_B32_DPP         18, 5, 0x0168
    R4_V_CMP_GT_F32_E32         R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32        4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32        5, R_VSRC(5), 18

    G1250_V_MOV_B32_DPP         17, 4, 0x0164       ; row_xmask:4
    G1250_V_MOV_B32_DPP         18, 5, 0x0164
    R4_V_CMP_GT_F32_E32         R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32        4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32        5, R_VSRC(5), 18

    G1250_V_MOV_B32_DPP         17, 4, 0x004E       ; quad_perm:[2,3,0,1] (xor 2)
    G1250_V_MOV_B32_DPP         18, 5, 0x004E
    R4_V_CMP_GT_F32_E32         R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32        4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32        5, R_VSRC(5), 18

    G1250_V_MOV_B32_DPP         17, 4, 0x00B1       ; quad_perm:[1,0,3,2] (xor 1)
    G1250_V_MOV_B32_DPP         18, 5, 0x00B1
    R4_V_CMP_GT_F32_E32         R_VSRC(17), 4
    R4_V_CNDMASK_B32_E32        4, R_VSRC(4), 17
    R4_V_CNDMASK_B32_E32        5, R_VSRC(5), 18

    ; PR #32 canonical lane-0 winner broadcast BEFORE masking
    R4_V_READFIRSTLANE_B32      20, 5               ; s20 = canonical global_e (0..255)
    R4_S_AND_B32                24, 20, R_IMM(31)   ; s24 = global_e & 31
    G1250_V_READLANE_B32_SGPR   23, 6, 24           ; s23 = canonical unbiased win_prob
    R4_V_MOV_B32_E32            6, 23               ; v6  = canonical unbiased win_prob

    ; Mask ONLY the single canonical winning slot to -FLT_MAX
    R4_V_MOV_B32_E32     16, R_VSRC(0)
    %assign _j 0
    %rep 8
    R4_V_CMP_EQ_U32_E32  20, 16
    R4_V_CNDMASK_B32_E32 (24 + _j), R_VSRC(24 + _j), 19
    %if _j < 7
    R4_V_ADD_NC_U32_E32  16, R_IMM(32), 16
    %endif
    %assign _j _j + 1
    %endrep

    R4_V_ADD_F32_E32     22, R_VSRC(22), 6          ; sum8 += canonical win_prob

    ; Retain GLOBAL expert ID (s20) and FULL unbiased prob (v6) in original k order!
    R4_V_MOV_B32_E32     23, 20
    R4_V_CMP_EQ_U32_E32  18, 0                      ; lane == k?
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 23         ; v20[k] = global_e (0..255)
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 6          ; v21[k] = win_prob

    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_CMP_LT_U32      18, 15
    R4_S_CBRANCH_SCC1    .top8_lp

    ; Exact baseline FP32 weight normalization: norm_w = win_prob * rcp(sum8 + 1e-15f)
    R4_V_ADD_F32_LIT     22, 0x26901D7D, 22
    R4_V_RCP_F32_E32     22, R_VSRC(22)
    R4_V_MUL_F32_E32     21, R_VSRC(21), 22

    ; --- Barrier 1: Ensure K_mat[0..8191] = -1 init is globally visible in WG ---
.p1_barrier:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Each active token wave m = wave_id < M writes K_mat[m][global_e] = k & top8_w[m][k] = norm_w
    R4_S_CMP_LT_U32      64, 55
    R4_S_CBRANCH_SCC0    .p1_write_done

    R4_V_CMP_GT_U32_E32  R_IMM(8), 0                ; lane < 8?
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .p1_st_sk
    R4_S_LSHL_B32        44, 64, R_IMM(10)          ; m * 1024
    R4_V_LSHLREV_B32_E32 16, R_IMM(2), 20           ; global_e * 4
    R4_V_ADD_NC_U32_E32  16, 44, 16                 ; m * 1024 + global_e * 4
    R4_DS_STORE_B32      16, 0,  0                  ; K_mat[m][global_e] = k (lane)

    R4_S_LSHL_B32        45, 64, R_IMM(5)           ; m * 32
    R4_V_ADD_NC_U32_E32  17, 45, 1                  ; m * 32 + k * 4
    R4_DS_STORE_B32      17, 21, 8192               ; top8_w[m][k] = norm_w
.p1_st_sk:
    R4_S_MOV_B32         S_EXEC_LO, 22

    ; --- Barrier 2: Ensure K_mat & top8_w writes are visible to all 256 expert lanes ---
.p1_write_done:
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Phase 2: 256-Thread Expert-Parallel Read & Wave Ballot (1 thread = expert e)
    ; ========================================================================
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 3             ; v2 = e * 4 (0..1020, 32-way conflict-free!)
    R4_DS_LOAD_B32       8,  2, 0                   ; K_mat[0][e]
    R4_DS_LOAD_B32       9,  2, 1024                ; K_mat[1][e]
    R4_DS_LOAD_B32       10, 2, 2048                ; K_mat[2][e]
    R4_DS_LOAD_B32       11, 2, 3072                ; K_mat[3][e]
    R4_DS_LOAD_B32       12, 2, 4096                ; K_mat[4][e]
    R4_DS_LOAD_B32       13, 2, 5120                ; K_mat[5][e]
    R4_DS_LOAD_B32       14, 2, 6144                ; K_mat[6][e]
    R4_DS_LOAD_B32       15, 2, 7168                ; K_mat[7][e]
    R4_S_WAIT_DSCNT      0

    ; active(e) <=> (K_mat[0..7][e] not all -1) <=> (AND_{m=0..7} K_mat[m][e]) != 0xFFFFFFFF
    R4_V_AND_B32_E32     16, R_VSRC(8),  9
    R4_V_AND_B32_E32     17, R_VSRC(10), 11
    R4_V_AND_B32_E32     18, R_VSRC(12), 13
    R4_V_AND_B32_E32     24, R_VSRC(14), 15
    R4_V_AND_B32_E32     16, R_VSRC(16), 17
    R4_V_AND_B32_E32     18, R_VSRC(18), 24
    R4_V_AND_B32_E32     16, R_VSRC(16), 18

    ; Ballot directly into vcc_lo -> s65 = 32-bit active mask of this wave!
    R4_V_CMP_NE_U32_E32  19, 16                     ; vcc_lo = (v16 != 0xFFFFFFFF)
    R4_S_MOV_B32         65, S_VCC_LO               ; s65 = own wave active mask

    ; Lane 0 of each wave stores active_mask[wave_id] to LDS[8448 + wave_id*4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_S_LSHL_B32        44, 64, R_IMM(2)           ; wave_id * 4
    R4_V_MOV_B32_E32     17, 44
    R4_V_MOV_B32_E32     18, 65
    R4_DS_STORE_B32      17, 18, 8448
    R4_S_MOV_B32         S_EXEC_LO, 22

    ; --- Barrier 3: Share all 8 wave active masks across all 8 waves ---
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; ========================================================================
    ; Phase 3: Exact SALU Ring-1 Integer Solver (RING.md & ringcheck.py)
    ; ========================================================================
    ; Load active_mask[0..7] via lanes 0..7 (lanes 8..31 read safe padding < 12288)
    R4_DS_LOAD_B32       18, 1, 8448
    R4_S_WAIT_DSCNT      0
    G1250_V_READLANE_B32_IMM 4,  18, 0              ; s4  = m0_lo (rank 0, e=0..31)
    G1250_V_READLANE_B32_IMM 5,  18, 1              ; s5  = m0_hi (rank 0, e=32..63)
    G1250_V_READLANE_B32_IMM 6,  18, 2              ; s6  = m1_lo (rank 1, e=0..31)
    G1250_V_READLANE_B32_IMM 7,  18, 3              ; s7  = m1_hi (rank 1, e=32..63)
    G1250_V_READLANE_B32_IMM 8,  18, 4              ; s8  = m2_lo (rank 2, e=0..31)
    G1250_V_READLANE_B32_IMM 9,  18, 5              ; s9  = m2_hi (rank 2, e=32..63)
    G1250_V_READLANE_B32_IMM 10, 18, 6              ; s10 = m3_lo (rank 3, e=0..31)
    G1250_V_READLANE_B32_IMM 11, 18, 7              ; s11 = m3_hi (rank 3, e=32..63)

    ; n[0..3] in s[12..15] via 64-bit popcount
    G1250_S_BCNT1_I32_B64 12, 4                     ; s12 = n[0]
    G1250_S_BCNT1_I32_B64 13, 6                     ; s13 = n[1]
    G1250_S_BCNT1_I32_B64 14, 8                     ; s14 = n[2]
    G1250_S_BCNT1_I32_B64 15, 10                    ; s15 = n[3]

    ; Bound 1: b4 = ceil((n0 + n1 + n2 + n3) / 4) -> s20
    R4_S_ADD_CO_U32      20, 12, 13
    R4_S_ADD_CO_U32      21, 14, 15
    R4_S_ADD_CO_U32      20, 20, 21                 ; total
    R4_S_ADD_CO_U32      20, 20, R_IMM(3)
    R4_S_LSHR_B32        20, 20, R_IMM(2)           ; s20 = b4

    ; Bound 2: b2 = ceil(max(n0, n1, n2, n3) / 2) -> s21
    G1250_S_MAX_U32      21, 12, 13
    G1250_S_MAX_U32      22, 14, 15
    G1250_S_MAX_U32      21, 21, 22                 ; max_n
    R4_S_ADD_CO_U32      21, 21, R_IMM(1)
    R4_S_LSHR_B32        21, 21, R_IMM(1)           ; s21 = b2

    ; Bound 3: b3 = ceil(max(n0+n1, n1+n2, n2+n3, n3+n0) / 3) -> s22
    ; Exact for all 0 <= a <= 32765: ((a + 2) * 21846) >> 16
    R4_S_ADD_CO_U32      22, 12, 13                 ; n0 + n1
    R4_S_ADD_CO_U32      23, 13, 14                 ; n1 + n2
    G1250_S_MAX_U32      22, 22, 23
    R4_S_ADD_CO_U32      23, 14, 15                 ; n2 + n3
    G1250_S_MAX_U32      22, 22, 23
    R4_S_ADD_CO_U32      23, 15, 12                 ; n3 + n0
    G1250_S_MAX_U32      22, 22, 23                 ; max_adj
    R4_S_ADD_CO_U32      22, 22, R_IMM(2)
    R4_S_MOV_B32_LIT     23, 21846                  ; 0x5556
    R4_S_MUL_I32         22, 22, 23
    R4_S_LSHR_B32        22, 22, R_IMM(16)          ; s22 = b3

    ; L = max(b4, b2, b3) -> s20
    G1250_S_MAX_U32      20, 20, 21
    G1250_S_MAX_U32      20, 20, 22                 ; s20 = L

    ; 3 Simultaneous Passes: x_next[i] = max(0, n[i] + x[(i+3)&3] - L)
    ; Pass 1 (from x = [0,0,0,0]) -> s[24..27]
    R4_S_SUB_CO_U32      24, 12, 20
    G1250_S_MAX_I32      24, 24, R_IMM(0)
    R4_S_SUB_CO_U32      25, 13, 20
    G1250_S_MAX_I32      25, 25, R_IMM(0)
    R4_S_SUB_CO_U32      26, 14, 20
    G1250_S_MAX_I32      26, 26, R_IMM(0)
    R4_S_SUB_CO_U32      27, 15, 20
    G1250_S_MAX_I32      27, 27, R_IMM(0)

    ; Pass 2 (s[24..27] -> s[28..31])
    R4_S_ADD_CO_U32      28, 12, 27
    R4_S_SUB_CO_U32      28, 28, 20
    G1250_S_MAX_I32      28, 28, R_IMM(0)
    R4_S_ADD_CO_U32      29, 13, 24
    R4_S_SUB_CO_U32      29, 29, 20
    G1250_S_MAX_I32      29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 14, 25
    R4_S_SUB_CO_U32      30, 30, 20
    G1250_S_MAX_I32      30, 30, R_IMM(0)
    R4_S_ADD_CO_U32      31, 15, 26
    R4_S_SUB_CO_U32      31, 31, 20
    G1250_S_MAX_I32      31, 31, R_IMM(0)

    ; Pass 3 (s[28..31] -> s[24..27], exact fixed point!)
    R4_S_ADD_CO_U32      24, 12, 31
    R4_S_SUB_CO_U32      24, 24, 20
    G1250_S_MAX_I32      24, 24, R_IMM(0)           ; s24 = x[0]
    R4_S_ADD_CO_U32      25, 13, 28
    R4_S_SUB_CO_U32      25, 25, 20
    G1250_S_MAX_I32      25, 25, R_IMM(0)           ; s25 = x[1]
    R4_S_ADD_CO_U32      26, 14, 29
    R4_S_SUB_CO_U32      26, 26, 20
    G1250_S_MAX_I32      26, 26, R_IMM(0)           ; s26 = x[2]
    R4_S_ADD_CO_U32      27, 15, 30
    R4_S_SUB_CO_U32      27, 27, 20
    G1250_S_MAX_I32      27, 27, R_IMM(0)           ; s27 = x[3]

    ; prev_rank = (my_rank + 3) & 3 -> s66
    R4_S_ADD_CO_U32      66, 54, R_IMM(3)
    R4_S_AND_B32         66, 66, R_IMM(3)           ; s66 = prev_rank

    ; Branchless select n_my (s67), x_my (s68), x_prev (s69) for my_rank (s54)
    R4_S_MOV_B32         67, 12                     ; rank 0 default: n0, x0, x3
    R4_S_MOV_B32         68, 24
    R4_S_MOV_B32         69, 27
    R4_S_CMP_EQ_U32      54, R_IMM(1)
    G1250_S_CSELECT_B32  67, 13, 67
    G1250_S_CSELECT_B32  68, 25, 68
    G1250_S_CSELECT_B32  69, 24, 69
    R4_S_CMP_EQ_U32      54, R_IMM(2)
    G1250_S_CSELECT_B32  67, 14, 67
    G1250_S_CSELECT_B32  68, 26, 68
    G1250_S_CSELECT_B32  69, 25, 69
    R4_S_CMP_EQ_U32      54, R_IMM(3)
    G1250_S_CSELECT_B32  67, 15, 67
    G1250_S_CSELECT_B32  68, 27, 68
    G1250_S_CSELECT_B32  69, 26, 69

    R4_S_SUB_CO_U32      70, 67, 68                 ; s70 = stay_my = n[my_rank] - x[my_rank]
    R4_S_ADD_CO_U32      71, 70, 69                 ; s71 = my_total_tiles = stay_my + x[prev_rank]

    ; ========================================================================
    ; Phase 4A: Write meta_out[0] & Parallel Sentinel Init (100% baseline ABI)
    ; ========================================================================
    ; Wave 0, lane 0 writes meta_out[0] = my_total_tiles (s71)
    R4_S_CMP_EQ_U32      64, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_meta
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, 71
    R4_GLOBAL_STORE_B32  4, 5, 52, 0                ; meta_out[0] = my_total_tiles
    R4_S_MOV_B32         S_EXEC_LO, 28
.skip_meta:

    R4_S_MOV_B32_LIT     30, 256
    R4_V_MOV_B32_E32     19, 19                     ; v19 = 0xFFFFFFFF (-1)
    R4_V_MOV_B32_E32     20, R_IMM(0)               ; v20 = 0x00000000 (0.0f)

    ; 1. tile_local_e[my_total_tiles .. max_tiles-1] = -1 (GU/DN speculative-read guard!)
    R4_S_MOV_B32         24, 71
.init_le_lp:
    R4_S_CMP_LT_U32      24, 62
    R4_S_CBRANCH_SCC0    .init_le_done
    R4_V_ADD_NC_U32_E32  4, 24, 3
    R4_V_CMP_GT_U32_E32  62, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 19, 56, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_BRANCH          .init_le_lp
.init_le_done:

    ; 2. tile_tok_ids[0 .. my_total_tiles*16 - 1] = -1
    R4_S_LSHL_B32        26, 71, R_IMM(4)
    R4_S_MOV_B32         24, R_IMM(0)
.init_tt_lp:
    R4_S_CMP_LT_U32      24, 26
    R4_S_CBRANCH_SCC0    .init_tt_done
    R4_V_ADD_NC_U32_E32  4, 24, 3
    R4_V_CMP_GT_U32_E32  26, 4
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 4
    R4_GLOBAL_STORE_B32  5, 19, 48, 0
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_ADD_CO_U32      24, 24, 30
    R4_S_BRANCH          .init_tt_lp
.init_tt_done:

    ; 3. tok_tile_slot[0..M*8-1] = -1, topk_ids[0..M*8-1] = -1, topk_weights[0..M*8-1] = 0.0f
    ; (For M <= 8, M*8 <= 64 <= 256 -> single predicated pass, zero loop!)
    R4_S_LSHL_B32        26, 55, R_IMM(3)           ; M * 8
    R4_V_CMP_GT_U32_E32  26, 3                      ; tid < M * 8?
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .init_mk_sk
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 3             ; tid * 4
    R4_GLOBAL_STORE_B32  5, 19, 50, 0               ; tok_tile_slot[tid] = -1
    R4_GLOBAL_STORE_B32  5, 19, 34, 0               ; topk_ids[tid]      = -1
    R4_GLOBAL_STORE_B32  5, 20, 36, 0               ; topk_weights[tid]  = 0.0f
.init_mk_sk:
    R4_S_MOV_B32         S_EXEC_LO, 28

    ; --- Barrier 4: Ensure all sentinel init stores complete before owned scatter ---
    R4_S_WAIT_STORECNT   0
    R4_S_BARRIER

    ; ========================================================================
    ; Phase 4B: Ring-1 Ownership Assignment & Sparse Expert-Parallel Scatter
    ; ========================================================================
    R4_S_LSHR_B32        21, 64, R_IMM(1)           ; s21 = primary rank i = wave_id >> 1 (0..3)
    R4_S_AND_B32         22, 64, R_IMM(1)           ; s22 = half h = wave_id & 1 (0 or 1)

    ; Only waves with primary rank i == my_rank or i == prev_rank can own experts on my_rank!
    R4_S_CMP_EQ_U32      21, 54                     ; i == my_rank?
    R4_S_CBRANCH_SCC1    .own_compute_j
    R4_S_CMP_EQ_U32      21, 66                     ; i == prev_rank?
    R4_S_CBRANCH_SCC0    .all_done                  ; other 4 waves exit immediately!

.own_compute_j:
    ; Select lo_mask of primary rank i (s21) -> lo_cnt if h==1, else 0 -> s23
    R4_S_MOV_B32         23, 4                      ; m0_lo
    R4_S_CMP_EQ_U32      21, R_IMM(1)
    G1250_S_CSELECT_B32  23, 6, 23                  ; m1_lo
    R4_S_CMP_EQ_U32      21, R_IMM(2)
    G1250_S_CSELECT_B32  23, 8, 23                  ; m2_lo
    R4_S_CMP_EQ_U32      21, R_IMM(3)
    G1250_S_CSELECT_B32  23, 10, 23                 ; m3_lo
    G1250_S_BCNT1_I32_B32 23, 23                    ; popcnt(lo_mask_i)
    R4_S_CMP_EQ_U32      22, R_IMM(0)               ; h == 0?
    G1250_S_CSELECT_B32  23, R_IMM(0), 23           ; s23 = (h==0) ? 0 : popcnt(lo_mask_i)

    ; Exact ordinal j within rank i's 64 experts in 1 instruction!
    G1250_V_MBCNT_LO_U32_B32 4, 65, 23              ; v4 = j (0..63)

    ; Local offset loc = (h << 5) + lane (0..63) -> v5
    R4_S_LSHL_B32        24, 22, R_IMM(5)
    R4_V_ADD_NC_U32_E32  5, 24, 0                   ; v5 = loc (0..63)

    ; Split primary (i == my_rank) vs stolen (i == prev_rank)
    R4_S_CMP_EQ_U32      21, 54
    R4_S_CBRANCH_SCC0    .case_stolen

    ; --- Case A: Primary (i == my_rank): active & (j >= x_my) ---
    R4_V_CMP_LE_U32_E32  68, 4                      ; vcc_lo = (x_my <= j) <=> (j >= x_my)
    R4_S_AND_B32         25, 65, S_VCC_LO           ; s25 = owned active mask
    R4_V_MOV_B32_E32     6, R_VSRC(5)               ; v6  = phys_id = loc (0..63)
    G1250_V_SUBREV_NC_U32_E32 7, 68, 4              ; v7  = tile = j - x_my
    R4_S_BRANCH          .do_scatter

.case_stolen:
    ; --- Case B: Stolen from prev_rank (i == prev_rank): active & (j < x_prev) ---
    R4_V_CMP_GT_U32_E32  69, 4                      ; vcc_lo = (x_prev > j) <=> (j < x_prev)
    R4_S_AND_B32         25, 65, S_VCC_LO           ; s25 = owned active mask
    R4_V_ADD_NC_U32_E32  6, R_IMM(64), 5            ; v6  = phys_id = 64 + loc (64..127)
    R4_V_ADD_NC_U32_E32  7, 70, 4                   ; v7  = tile = stay_my + j

.do_scatter:
    R4_S_AND_SAVEEXEC_B32 26, 25                    ; activate ONLY owned active experts!
    R4_S_CBRANCH_EXECZ   .scatter_done

    R4_V_MOV_B32_E32     21, R_IMM(0)               ; v21 = ord (0..7) -> becomes valid_cnt
    R4_V_LSHLREV_B32_E32 22, R_IMM(4), 7            ; v22 = tile * 16

    ; Scatter in strictly ascending token order m = 0..7
    %assign _m 0
    %rep 8
    R4_V_CMP_NE_U32_E32  19, (8 + _m)               ; K_mat[_m][e] != -1?
    R4_S_AND_SAVEEXEC_B32 27, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sc_sk_%[_m]
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), (8 + _m)     ; v26 = orig_k * 4
    R4_DS_LOAD_B32       27, 26, (8192 + _m * 32)   ; async load norm_w = top8_w[_m][orig_k]
    R4_V_ADD_NC_U32_E32  23, R_VSRC(22), 21         ; v23 = slot = tile*16 + ord
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 23           ; v24 = slot * 4
    R4_V_MOV_B32_E32     25, R_IMM(_m)              ; v25 = m
    R4_GLOBAL_STORE_B32  24, 25, 48, 0              ; tile_tok_ids[slot]         = m
    R4_GLOBAL_STORE_B32  26, 23, 50, (_m * 32)      ; tok_tile_slot[m*8 + orig_k] = slot
    R4_GLOBAL_STORE_B32  26, 6,  34, (_m * 32)      ; topk_ids[m*8 + orig_k]      = phys_id
    R4_S_WAIT_DSCNT      0
    R4_GLOBAL_STORE_B32  26, 27, 36, (_m * 32)      ; topk_weights[m*8 + orig_k]  = norm_w
    R4_V_ADD_NC_U32_E32  21, R_IMM(1), 21           ; ord += 1
.sc_sk_%[_m]:
    R4_S_MOV_B32         S_EXEC_LO, 27
    %assign _m _m + 1
    %endrep

    ; Write tile_local_e[tile] = pack_valid ? (phys_id | (valid_cnt << 8)) : phys_id
    R4_V_MOV_B32_E32     28, R_VSRC(6)
    R4_S_CMP_EQ_U32      63, R_IMM(0)
    R4_S_CBRANCH_SCC1    .le_plain
    R4_V_LSHLREV_B32_E32 29, R_IMM(8), 21           ; valid_cnt << 8
    R4_V_OR_B32_E32      28, R_VSRC(6), 29          ; phys_id | (valid_cnt << 8)
.le_plain:
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 7            ; tile * 4
    R4_GLOBAL_STORE_B32  24, 28, 56, 0              ; tile_local_e[tile] = v28

.scatter_done:
    R4_S_MOV_B32         S_EXEC_LO, 26

.all_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
