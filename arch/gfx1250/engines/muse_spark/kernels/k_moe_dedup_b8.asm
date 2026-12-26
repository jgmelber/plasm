; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_moe_dedup_b8.asm - B=8 Local Expert Deduplicator (EP8)
;
; Scans local_ids[8, 8] and topk_w[8, 8] for a B=8 batch in a SINGLE Wave32
; :
; - Lane e (0..31) owns local expert e (EP8: 32 experts per GPU).
; - Scans all 64 (b, k) pairs via 16 scalar S_LOAD_B256 loads:
; if local_ids[b*8 + k] == e:
; w_tok[b] = topk_w[b*8 + k]
; active_id = e
; - Writes:
; active_ids_out[e] = active_id (e if active for any token, else -1)
; w_table_out[e*8 + b] = w_tok[b] (0.0f if token b did not select e)
;
; Kernarg (32B):
; +0x00: u64 active_ids_out (i32[32])
; +0x08: u64 w_table_out (f32[32, 8])
; +0x10: u64 local_ids_in (i32[8, 8])
; +0x18: u64 topk_w_in (f32[8, 8])
; Launch: block_x = 32, grid_x = 32, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=active_ids, s[6:7]=w_table, s[8:9]=local_ids, s[10:11]=topk_w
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

    ; Store active_ids_out[e] (e * 4)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = e * 4
    R4_GLOBAL_STORE_B32  1, 24, 4, 0

    ; Store w_table_out[e*8 + 0..7] (e * 32 + b * 4)
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = e * 32
%assign _b 0
%rep 8
    R4_GLOBAL_STORE_B32  2, (16 + _b), 6, (_b * 4)
%assign _b _b + 1
%endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
