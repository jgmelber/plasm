; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_split_qkvg_b8.asm - Fused Q|K|V|AttnGate F32 Demuxer
;
; Demuxes fused qkvg_in[B, 2304] F32 (TP8: Q[1024]||K[128]||V[128]||Gate[1024])
; into contiguous qkv_out[B, 1280] (Q[1024]||K[128]||V[128]) and
; gate_out[B, 1024] in a single dispatch.
;
; 1 WG = 64 threads, 4 F32s/thread via R4_GLOBAL_LOAD_B128 (256 F32s/WG).
; 9 WGs per token (9 * 256 = 2304 F32s):
; chunk 0..4 -> qkv_out[b, chunk*256 .. +255] (5 * 256 = 1280 F32s)
; chunk 5..8 -> gate_out[b, (chunk-5)*256 .. +255] (4 * 256 = 1024 F32s)
;
; Kernarg (32B):
; +0x00: u64 qkv_out (f32[B, 1280])
; +0x08: u64 gate_out (f32[B, 1024])
; +0x10: u64 qkvg_in (f32[B, 2304])
; +0x18: u32 B (batch size, e.g. 1..8)
; +0x1C: u32 _pad
; Launch: block_x = 64, grid_x = B * 9 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=qkv_out, s[6:7]=gate_out, s[8:9]=qkvg_in, s10=B
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid into b = tgid / 9, chunk = tgid % 9 (0..8)
    R4_S_MOV_B32         12, R_IMM(0)               ; s12 = b = 0
    R4_S_MOV_B32         13, 2                      ; s13 = chunk = tgid
.div9_lp:
    R4_S_CMP_LT_U32      13, R_IMM(9)               ; chunk < 9 ?
    R4_S_CBRANCH_SCC1    .div9_done
    R4_S_SUB_CO_U32      13, 13, R_IMM(9)           ; chunk -= 9
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)           ; b += 1
    R4_S_BRANCH          .div9_lp
.div9_done:

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Source byte offset in qkvg_in[B, 2304]: (b*9 + chunk)*1024 + tid*16 = (tgid<<10) + (tid<<4)
    R4_S_LSHL_B32        14, 2, R_IMM(10)           ; s14 = tgid * 1024
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_ADD_NC_U32_E32  2, 14, 1                   ; v2 = src_byte_off

    ; Issue global load early to hide latency behind dst address calculation
    R4_GLOBAL_LOAD_B128  4, 2, 8, 0                 ; v[4:7] = qkvg_in[b, chunk*256 + tid*4 .. +3]

    ; Route chunk 0..4 -> qkv_out, chunk 5..8 -> gate_out
    R4_S_CMP_LT_U32      13, R_IMM(5)
    R4_S_CBRANCH_SCC1    .is_qkv

    ; --- Gate slice (chunk 5..8 -> gate_out[b, (chunk-5)*256 + tid*4]) ---
    R4_S_SUB_CO_U32      15, 13, R_IMM(5)           ; s15 = gchunk (0..3)
    R4_S_LSHL_B32        16, 12, R_IMM(12)          ; s16 = b * 4096 (1024 F32s)
    R4_S_LSHL_B32        15, 15, R_IMM(10)          ; s15 = gchunk * 1024
    R4_S_ADD_CO_U32      16, 16, 15                 ; s16 = dst_wg_off
    R4_V_ADD_NC_U32_E32  3, 16, 1                   ; v3 = dst_byte_off
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  3, 4, 6, 0
    R4_GLOBAL_STORE_B32  3, 5, 6, 4
    R4_GLOBAL_STORE_B32  3, 6, 6, 8
    R4_GLOBAL_STORE_B32  3, 7, 6, 12
    R4_S_ENDPGM

.is_qkv:
    ; --- QKV slice (chunk 0..4 -> qkv_out[b, chunk*256 + tid*4]) ---
    R4_S_MOV_B32_LIT     15, 5120                   ; 1280 * 4 bytes/row
    R4_S_MUL_I32         16, 12, 15                 ; s16 = b * 5120
    R4_S_LSHL_B32        15, 13, R_IMM(10)          ; s15 = chunk * 1024
    R4_S_ADD_CO_U32      16, 16, 15                 ; s16 = dst_wg_off
    R4_V_ADD_NC_U32_E32  3, 16, 1                   ; v3 = dst_byte_off
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_GLOBAL_STORE_B32  3, 5, 4, 4
    R4_GLOBAL_STORE_B32  3, 6, 4, 8
    R4_GLOBAL_STORE_B32  3, 7, 4, 12
    R4_S_ENDPGM
