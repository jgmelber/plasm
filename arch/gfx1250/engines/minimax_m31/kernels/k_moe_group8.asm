; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

%ifdef MM_TP_EXPERTS
; A single Wave32 ranks up to 32 global route slots by (expert, slot).
; Emit one record per distinct expert and a reverse index per slot.
bits 64
%include "gfx1250_strict.inc"
GFX1250_KERNEL_DESC 256, 32, 0, 20, 0, 0x80
times (256 - 64) db 0
    R4_S_LOAD_B128 4, 0, 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_S_WAIT_KMCNT 0
%ifdef SINGLE_ROW
    ; Top-4 winners are distinct. Each has one pair on every rank.
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(15)
    R4_GLOBAL_LOAD_B32 2, 1, 6, 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 0
    R4_V_MOV_B32_E32 4, R_IMM(1)
    R4_V_MOV_B32_E32 5, R_IMM(0)
    R4_GLOBAL_STORE_B32 1, 0, 4, 0x840
    R4_GLOBAL_STORE_B32 3, 0, 4, 84
    R4_GLOBAL_STORE_B32 3, 4, 4, 68
    R4_GLOBAL_STORE_B32 3, 5, 4, 76
    R4_GLOBAL_STORE_B32 3, 5, 4, 80
    R4_S_WAIT_LOADCNT 0
    R4_GLOBAL_STORE_B32 3, 2, 4, 64
    R4_V_MOV_B32_E32 8, R_IMM(4)
    R4_V_MOV_B32_E32 9, R_IMM(4)
%else
    R4_V_AND_B32_E32 2, R_IMM(15), 1
    R4_V_LSHRREV_B32_E32 3, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(6), 3
    R4_V_OR_B32_E32 2, R_VSRC(3), 2
    R4_GLOBAL_LOAD_B32 3, 2, 6, 0
    R4_V_MOV_B32_E32 4, R_IMM(0)
    R4_V_MOV_B32_E32 5, R_IMM(1)
    R4_S_WAIT_LOADCNT 0
    ; Sort by (expert, slot) so every key has a unique rank.
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 3
    R4_V_OR_B32_E32 3, R_VSRC(0), 3
%assign i 0
%rep 32
    dd 0xd760000f, 0x02000103 | (R_IMM(i)<<9) ; v_readlane_b32 s15, v3, i
    R4_V_CMP_LT_U32_E32 15, 3
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 5
    R4_V_ADD_NC_U32_E32 4, R_VSRC(6), 4
%assign i i+1
%endrep
    R4_GLOBAL_STORE_B32 1, 4, 4, 0x840
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 4
    dd 0xdac80000, 0x06000307 ; ds_permute_b32 v6, v7, v3
    R4_V_ADD_NC_U32_E32 2, R_NEG(4), 1
    R4_V_MOV_B32_E32 10, R_NEG(1)
    R4_V_SUB_NC_U32_E32 11, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 10, R_VSRC(11), 10
    R4_S_WAIT_DSCNT 0
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 6
    R4_DS_BPERMUTE_B32 13, 2, 12
    R4_V_BFE_U32 14, R_VSRC(6), R_IMM(2), R_IMM(3)
    R4_S_WAIT_DSCNT 0
    ; s14 marks the first pair of each expert. The shifted mask
    ; gives the last pair, which writes the complete tile header.
    R4_V_CMP_NE_U32_E32 R_VSRC(12), 13
    R4_S_OR_B32 14, S_VCC_LO, R_IMM(1)
    R4_S_LSHR_B32 15, 14, R_IMM(1)
    dd 0xd71f0008, 0x0201000f ; v_mbcnt_lo_u32_b32 v8, s15, 0
    R4_V_AND_B32_E32 6, 14, 10
    dd 0x7e0e7306 ; v_clz_i32_u32_e32 v7, v6
    R4_V_SUB_NC_U32_E32 7, R_IMM(31), 7
    R4_V_SUB_NC_U32_E32 9, R_VSRC(0), 7
    R4_V_LSHLREV_B32_E32 8, R_IMM(6), 8
    R4_V_ADD_NC_U32_E32 15, R_VSRC(8), 9
    dd 0xee060004, (14<<23), (76<<8)|15 ; global_store_b8 v15, v14, s[4:5] offset:76
    R4_V_ADD_NC_U32_E32 9, R_IMM(1), 9
    R4_S_MOV_B32_LIT 16, 0x80000000
    R4_S_OR_B32 S_EXEC_LO, 15, 16
    R4_GLOBAL_STORE_B32 8, 12, 4, 64
    R4_GLOBAL_STORE_B32 8, 9, 4, 68
    R4_GLOBAL_STORE_B32 8, 7, 4, 84
    dd 0xbe8f180e ; s_bcnt1_i32_b32 s15, s14
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)
    R4_V_MOV_B32_E32 8, 15
    R4_V_MOV_B32_E32 9, R_IMM(32)
%endif
    R4_S_MOV_B32 S_EXEC_LO, R_IMM(1)
    R4_GLOBAL_STORE_B32 1, 8, 4, 0
    R4_GLOBAL_STORE_B32 1, 9, 4, 4
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
%else
; ============================================================================
; k_moe_group8.asm - gfx1250 Zero-Host-Wait 8-Row EP4 Expert Grouping Kernel
;
; Groups 8 rows x Top-4 local routed experts (from k_router_topk4_prefill)
; into a compact, deterministic active-expert plan in rank-local VRAM with
; ZERO host synchronization, ZERO LDS, ZERO barriers, and ZERO atomics.
;
; Input (from k_router_topk4_prefill, MM_ROUTE_BYTES = 64B stride per row):
;   local_ids[row * 16 + slot] : i32 in [0..31] if local to EP4 rank, else -1
;   local_w[row * 16 + slot]   : f32 routing weight if local, else 0.0f
;
; Output (MoeGroup8, 2240 bytes in rank-local VRAM, 64B-aligned):
;   Header (+0x000, 64B):
;     +0x00: u32 n_active        (0..32 distinct active local experts)
;     +0x04: u32 total_pairs     (0..32 total active (row, slot) pairs)
;     +0x08: u32 active_mask     (bit e == 1 iff local expert e is active)
;   Active Expert Records (+0x040 + idx * 64, idx = 0..n_active-1, ascending expert_id):
;     +0x00: u32 expert_id       (0..31)
;     +0x04: u32 n_rows          (1..8)
;     +0x08: u32 row_mask        (bit r == 1 iff row r in 0..7 uses expert_id)
;     +0x0C: u32 row_ids_lo      (u8[4]: row[0..3], unused padded with row[0])
;     +0x10: u32 row_ids_hi      (u8[4]: row[4..7], unused padded with row[0])
;     +0x14: u32 pair_offset     (exclusive prefix sum of n_rows, 0..31)
;     +0x20: f32 weights[8]      (weights[0..n_rows-1], unused == 0.0f)
;   Reverse Map (+0x840, 128B):
;     row_pairs[row * 4 + slot]  : u32 = pair_offset + k (0..31) if local, else -1
;
; Kernarg (32B):
;   +0x00: u64 plan_out          (MoeGroup8, 2240B)
;   +0x08: u64 local_ids         (i32[8, 16], 64B row stride)
;   +0x10: u64 local_w           (f32[8, 16], 64B row stride)
;   +0x18: u64 _pad
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0, vgprs = 28
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 28, 0, 0x80
times (256 - 64) db 0

    ; Load kernargs: s[4:5]=plan_out, s[6:7]=local_ids, s[8:9]=local_w
    R4_S_LOAD_B256       4, 0, 0
    R4_S_WAIT_KMCNT      0

    ; ------------------------------------------------------------------------
    ; Phase 1: Coalesced VMEM load of all 32 (row, slot) routing entries.
    ; Lane tid = 0..31 owns row = tid >> 2 (0..7), slot = tid & 3 (0..3).
    ; Byte offset = row * 64 + slot * 4 = ((tid & ~3) << 4) | ((tid & 3) << 2).
    ; ------------------------------------------------------------------------
    R4_V_AND_B32_E32     1, R_IMM(3), 0             ; slot = tid & 3
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 1             ; slot * 4
    R4_V_LSHRREV_B32_E32 2, R_IMM(2), 0             ; row = tid >> 2
    R4_V_LSHLREV_B32_E32 2, R_IMM(6), 2             ; row * 64
    R4_V_OR_B32_E32      1, R_VSRC(2), 1            ; v1 = row*64 + slot*4

%ifdef SINGLE_ROW
    ; Rows 1..7 must not read stale routes after prefill.
    R4_V_MOV_B32_E32 2, R_NEG(1)
    R4_V_MOV_B32_E32 3, R_IMM(0)
    R4_V_CMP_GT_U32_E32 R_IMM(4), 0
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
%endif
    R4_GLOBAL_LOAD_B32   2, 1, 6, 0                 ; v2 = my_id (0..31 or -1)
    R4_GLOBAL_LOAD_B32   3, 1, 8, 0                 ; v3 = my_w  (f32)

    ; Initialize per-expert accumulators in lane e = v0 (0..31)
%ifdef SINGLE_ROW
    R4_S_MOV_B32 S_EXEC_LO, 24
%endif
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; v4 = n_rows (0..8)
    R4_V_MOV_B32_E32     5, R_IMM(0)                ; v5 = row_mask
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = row_ids_lo
    R4_V_MOV_B32_E32     7, R_IMM(0)                ; v7 = row_ids_hi
    %assign _j 0
    %rep 8
    R4_V_MOV_B32_E32     (8 + _j), R_IMM(0)         ; v[8..15] = weights[0..7]
    %assign _j _j + 1
    %endrep
    R4_V_MOV_B32_LIT     16, 0xFFFFFFFF             ; v16 = my_k (reverse map pos)

    R4_S_WAIT_LOADCNT    0

    ; ------------------------------------------------------------------------
    ; Phase 2: Scatter active (row, slot) pairs into expert lane e = id.
    ; On EP4, ~75% of entries have id == -1 and skip in 3 scalar ops.
    ; ------------------------------------------------------------------------
    R4_S_MOV_B32         10, R_IMM(0)               ; s10 = k (0..31)
    R4_S_MOV_B32_LIT     22, 0x01010101             ; byte-splat multiplier
    R4_S_MOV_B32_LIT     23, 0xFF                   ; byte mask

.scatter_lp:
    R4_S_LSHL_B32        11, 10, R_IMM(2)           ; k * 4
    R4_V_MOV_B32_E32     17, 11                     ; uniform lane byte offset
    R4_DS_BPERMUTE_B32   18, 17, 2                  ; v18 = id[k]
    R4_DS_BPERMUTE_B32   19, 17, 3                  ; v19 = w[k]
    R4_S_WAIT_DSCNT      0

    R4_V_READFIRSTLANE_B32 12, 18                   ; s12 = id[k]
    R4_S_CMP_LT_U32      12, R_IMM(32)
    R4_S_CBRANCH_SCC0    .scatter_next

    R4_V_READFIRSTLANE_B32 13, 19                   ; s13 = w[k]
    R4_S_LSHR_B32        15, 10, R_IMM(2)           ; s15 = row = k >> 2 (0..7)

    ; Activate ONLY expert lane e == s12
    R4_V_CMP_EQ_U32_E32  12, 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_V_READFIRSTLANE_B32 16, 4                    ; s16 = cur cnt (0..7)

    ; row_mask |= (1 << row)
    R4_S_MOV_B32         17, R_IMM(1)
    R4_S_LSHL_B32        17, 17, 15
    R4_V_OR_B32_E32      5, 17, 5

    ; Pack row into row_ids_lo (cnt 0..3) or row_ids_hi (cnt 4..7).
    ; On cnt == 0, splat row[0] across all 8 bytes so unused lanes stay valid.
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .pack_subsequent
    R4_S_MUL_I32         18, 15, 22                 ; row * 0x01010101
    R4_V_MOV_B32_E32     6, 18
    R4_V_MOV_B32_E32     7, 18
    R4_S_BRANCH          .store_weight

.pack_subsequent:
    R4_S_AND_B32         18, 16, R_IMM(3)           ; byte_idx = cnt & 3
    R4_S_LSHL_B32        18, 18, R_IMM(3)           ; shift = byte_idx * 8
    R4_S_LSHL_B32        19, 23, 18                 ; 0xFF << shift
    R4_S_XOR_B32         19, 19, R_NEG(1)           ; ~(0xFF << shift)
    R4_S_LSHL_B32        20, 15, 18                 ; row << shift
    R4_S_CMP_LT_U32      16, R_IMM(4)
    R4_S_CBRANCH_SCC0    .pack_hi
    R4_V_AND_B32_E32     6, 19, 6
    R4_V_OR_B32_E32      6, 20, 6
    R4_S_BRANCH          .store_weight
.pack_hi:
    R4_V_AND_B32_E32     7, 19, 7
    R4_V_OR_B32_E32      7, 20, 7

.store_weight:
    ; Write weight s13 into v[8 + s16] (cnt in 0..7)
    %assign _w 0
    %rep 8
    R4_S_CMP_EQ_U32      16, R_IMM(_w)
    R4_S_CBRANCH_SCC0    .skip_w %+ _w
    R4_V_MOV_B32_E32     (8 + _w), 13
.skip_w %+ _w:
    %assign _w _w + 1
    %endrep

    ; n_rows++
    R4_V_ADD_NC_U32_E32  4, R_IMM(1), 4
    R4_S_MOV_B32         S_EXEC_LO, 14

    ; Record my_k = s16 in input lane tid == k (for reverse map row_pairs)
    R4_V_CMP_EQ_U32_E32  10, 0
    R4_V_MOV_B32_E32     17, 16
    R4_V_CNDMASK_B32_E32 16, R_VSRC(16), 17

.scatter_next:
    R4_S_ADD_CO_U32      10, 10, R_IMM(1)
    R4_S_CMP_LT_U32      10, R_IMM(32)
    R4_S_CBRANCH_SCC1    .scatter_lp

    ; ------------------------------------------------------------------------
    ; Phase 3: Wave32 prefix sums over experts 0..31 -> compact_idx & pair_offset.
    ; ------------------------------------------------------------------------
    R4_V_CMP_LT_U32_E32  R_IMM(0), 4                ; vcc_lo = (0 < n_rows)
    R4_S_MOV_B32         12, S_VCC_LO               ; s12 = active_mask
    R4_V_MOV_B32_E32     17, R_IMM(1)
    R4_V_CNDMASK_B32_E32 20, R_IMM(0), 17           ; v20 = active_bit (0 or 1)
    R4_V_MOV_B32_E32     27, R_VSRC(20)             ; save active_bit
    R4_V_MOV_B32_E32     21, R_VSRC(4)              ; v21 = n_rows (0..8)

    ; 5-step Hillis-Steele inclusive scan across 32 lanes
    %assign _step 1
    %rep 5
    R4_V_ADD_NC_U32_E32  22, R_NEG(_step), 0        ; lane - _step
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 0            ; vcc = (_step <= lane)
    R4_V_CNDMASK_B32_E32 22, R_IMM(0), 22           ; clamp to 0 for inactive lanes
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22
    R4_DS_BPERMUTE_B32   23, 22, 20
    R4_DS_BPERMUTE_B32   24, 22, 21
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  25, R_VSRC(20), 23
    R4_V_ADD_NC_U32_E32  26, R_VSRC(21), 24
    R4_V_CMP_LE_U32_E32  R_IMM(_step), 0            ; vcc = (_step <= lane)
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 25
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 26
    %assign _step _step * 2
    %endrep

    ; Lane 31 holds totals: n_active (v20) and total_pairs (v21)
    R4_S_MOV_B32_LIT     15, 31 * 4
    R4_V_MOV_B32_E32     22, 15
    R4_DS_BPERMUTE_B32   23, 22, 20
    R4_DS_BPERMUTE_B32   24, 22, 21
    R4_S_WAIT_DSCNT      0
    R4_V_READFIRSTLANE_B32 13, 23                   ; s13 = n_active (0..32)
    R4_V_READFIRSTLANE_B32 14, 24                   ; s14 = total_pairs (0..32)

    ; Exclusive prefix sums per expert lane e:
    ; v20 = compact_idx (0..n_active-1), v21 = pair_offset (0..total_pairs-1)
    R4_V_SUB_NC_U32_E32  20, R_VSRC(20), 27
    R4_V_SUB_NC_U32_E32  21, R_VSRC(21), 4

    ; ------------------------------------------------------------------------
    ; Phase 4: Build & store reverse map row_pairs[8][4] at plan_out + 0x840.
    ; Lane tid fetches pair_offset[my_id] and adds my_k; -1 if my_id >= 32.
    ; ------------------------------------------------------------------------
    R4_V_AND_B32_E32     25, R_IMM(31), 2           ; safe lane index 0..31
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 25
    R4_DS_BPERMUTE_B32   26, 25, 21                 ; v26 = pair_offset[my_id]
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  26, R_VSRC(26), 16         ; pair_offset + my_k
    R4_V_MOV_B32_LIT     25, 0xFFFFFFFF
    R4_V_CMP_GT_U32_E32  R_IMM(32), 2               ; vcc = (32 > my_id) == (my_id < 32)
    R4_V_CNDMASK_B32_E32 26, R_VSRC(25), 26

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; tid * 4
    R4_GLOBAL_STORE_B32  1, 26, 4, 0x840

    ; ------------------------------------------------------------------------
    ; Phase 5: Store 64B header (lane 0) and compact 64B expert records.
    ; ------------------------------------------------------------------------
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_V_MOV_B32_E32     22, 13                     ; n_active
    R4_V_MOV_B32_E32     23, 14                     ; total_pairs
    R4_V_MOV_B32_E32     24, 12                     ; active_mask
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_GLOBAL_STORE_B32  25, 22, 4, 0x00
    R4_GLOBAL_STORE_B32  25, 23, 4, 0x04
    R4_GLOBAL_STORE_B32  25, 24, 4, 0x08
    R4_S_MOV_B32         S_EXEC_LO, 16

    ; Active lanes only (EXEC = active_mask) write entry[compact_idx] at +64*(idx+1)
    R4_S_AND_SAVEEXEC_B32 16, 12
    R4_S_CBRANCH_EXECZ   .done
    R4_V_ADD_NC_U32_E32  22, R_IMM(1), 20           ; idx + 1
    R4_V_LSHLREV_B32_E32 22, R_IMM(6), 22           ; byte_off = 64 * (idx + 1)
    R4_GLOBAL_STORE_B32  22, 0,  4, 0x00            ; expert_id
    R4_GLOBAL_STORE_B32  22, 4,  4, 0x04            ; n_rows
    R4_GLOBAL_STORE_B32  22, 5,  4, 0x08            ; row_mask
    R4_GLOBAL_STORE_B32  22, 6,  4, 0x0C            ; row_ids_lo
    R4_GLOBAL_STORE_B32  22, 7,  4, 0x10            ; row_ids_hi
    R4_GLOBAL_STORE_B32  22, 21, 4, 0x14            ; pair_offset
    %assign _w 0
    %rep 8
    R4_GLOBAL_STORE_B32  22, (8 + _w), 4, (0x20 + 4 * _w)
    %assign _w _w + 1
    %endrep
.done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

%endif
