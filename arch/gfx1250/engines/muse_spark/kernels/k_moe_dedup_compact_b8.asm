; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_dedup_compact_b8.asm
; B=8 Local Expert Deduplicator + Dense Prefix Compaction (EP8, gfx1250)
;
; Scans local_ids[8, 8] and topk_w[8, 8] for a B=8 batch in a SINGLE Wave32
; and densely packs all active
; local experts into slots 0..u_cnt-1 (preserving ascending expert-ID order)
; while filling slots u_cnt..31 with -1 and 0.0f:
; - Lane e (0..31) owns local expert e (EP8: 32 experts per GPU).
; - Scans all 64 (b, k) pairs via 16 scalar S_LOAD_B256 loads:
; if local_ids[b*8 + k] == e:
; w_tok[b] = topk_w[b*8 + k]
; active_id = e
; - 5-step Wave32 Hillis-Steele inclusive prefix sum via DS_BPERMUTE_B32:
; active_rank = excl_sum(is_act)
; u_cnt = total active experts (broadcast from lane 31)
; dst_slot = is_act ? active_rank : (u_cnt + e - active_rank)
; This is a branchless bijection [0..31] -> [0..31] mapping:
; - active experts (in ascending e order) -> slots 0 .. u_cnt - 1
; - inactive entries (-1, 0.0f) -> slots u_cnt .. 31
; - Downstream k_moe_grouped_gu_swiglu_n64_q4, k_moe_grouped_dn_n64, and
; k_moe_b8_norm_scatter can launch with num_slots = 16 (or 12) instead of
; 32 (2x fewer WGs, zero changes to downstream kernels!).
;
; Kernarg (32B — 100% drop-in compatible with k_moe_dedup_b8.asm):
; +0x00: u64 compact_ids_out (i32[32]: e in 0..u_cnt-1, -1 in u_cnt..31)
; +0x08: u64 compact_w_out (f32[32, 8]: weights in 0..u_cnt-1, 0 in u_cnt..31)
; +0x10: u64 local_ids_in (i32[8, 8])
; +0x18: u64 topk_w_in (f32[8, 8])
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0 (or 512)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=compact_ids, s[6:7]=compact_w, s[8:9]=local_ids, s[10:11]=topk_w
    R4_S_WAIT_KMCNT      0

    ; Initialize per-lane state: w_tok[0..7] = 0.0f in v[16:23], active_id = -1 in v24
%assign _b 0
%rep 8
    R4_V_MOV_B32_E32     (16 + _b), R_IMM(0)
%assign _b _b + 1
%endrep
    R4_V_MOV_B32_LIT     24, 0xFFFFFFFF             ; v24 = -1 (inactive)

    ; Scan all 8 tokens x 8 top-k slots using scalar L0/L1 broadcasts
%assign _b 0
%rep 8
    R4_S_LOAD_B256       16, 8,  (_b * 32)          ; s[16:23] = local_ids[b, 0..7]
    R4_S_LOAD_B256       24, 10, (_b * 32)          ; s[24:31] = topk_w[b, 0..7]
    R4_S_WAIT_KMCNT      0
%assign _k 0
%rep 8
    R4_V_CMP_EQ_U32_E32  (16 + _k), 0               ; vcc = (local_ids[b, k] == lane)
    R4_V_MOV_B32_E32     1, (24 + _k)               ; v1 = topk_w[b, k]
    R4_V_CNDMASK_B32_E32 (16 + _b), R_VSRC(16 + _b), 1
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 0
%assign _k _k + 1
%endrep
%assign _b _b + 1
%endrep

    ; ========================================================================
    ; Branchless Wave32 Prefix Compaction (DS_BPERMUTE_B32, 5 steps, 0 LDS)
    ; ========================================================================
    R4_V_MOV_B32_LIT     2, 0xFFFFFFFF              ; v2 = -1
    R4_V_CMP_NE_U32_E32  R_VSRC(2), 24              ; vcc = (v24 != -1) = is_act
    R4_V_MOV_B32_E32     3, R_IMM(1)                ; v3 = 1
    R4_V_CNDMASK_B32_E32 25, R_IMM(0), 3            ; v25 = is_act (0 or 1)
    R4_V_MOV_B32_E32     1, R_VSRC(25)              ; v1 = incl_sum = is_act

    ; 5-step Hillis-Steele inclusive prefix sum across 32 lanes (strides 1, 2, 4, 8, 16)
%assign _s 1
%rep 5
    R4_V_MOV_B32_E32     3, R_IMM(_s)
    R4_V_SUB_NC_U32_E32  3, R_VSRC(0), 3            ; v3 = e - _s
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3             ; v3 = (e - _s) * 4
    R4_DS_BPERMUTE_B32   4, 3, 1                    ; v4 = v1[e - _s]
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_NC_U32_E32  4, R_VSRC(1), 4            ; v4 = v1 + v1[e - _s]
    R4_V_CMP_LE_U32_E32  R_IMM(_s), 0               ; vcc = (_s <= e) <=> (e >= _s)
    R4_V_CNDMASK_B32_E32 1, R_VSRC(1), 4            ; if e >= _s: v1 = v4
%assign _s _s * 2
%endrep

    ; Broadcast u_cnt = v1[lane 31] to all 32 lanes -> v5
    R4_V_MOV_B32_LIT     3, 124                     ; 31 * 4 = 124
    R4_DS_BPERMUTE_B32   5, 3, 1                    ; v5 = u_cnt
    R4_S_WAIT_DSCNT      0

    ; dst_slot = is_act ? active_rank : (u_cnt + (e - active_rank)) -> v6
    R4_V_SUB_NC_U32_E32  6, R_VSRC(1), 25           ; v6 = active_rank = incl_sum - is_act
    R4_V_SUB_NC_U32_E32  7, R_VSRC(0), 6            ; v7 = inactive_rank = e - active_rank
    R4_V_ADD_NC_U32_E32  7, R_VSRC(5), 7            ; v7 = u_cnt + inactive_rank
    R4_V_CMP_NE_U32_E32  R_VSRC(2), 24              ; vcc = is_act
    R4_V_CNDMASK_B32_E32 6, R_VSRC(7), 6            ; v6 = dst_slot

    ; Store compact_ids_out[dst_slot] (dst_slot * 4)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 6             ; v1 = dst_slot * 4
    R4_GLOBAL_STORE_B32  1, 24, 4, 0

    ; Store compact_w_out[dst_slot*8 + 0..7] (dst_slot * 32 + b * 4)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 6             ; v2 = dst_slot * 32
%assign _b 0
%rep 8
    R4_GLOBAL_STORE_B32  2, (16 + _b), 6, (_b * 4)
%assign _b _b + 1
%endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
