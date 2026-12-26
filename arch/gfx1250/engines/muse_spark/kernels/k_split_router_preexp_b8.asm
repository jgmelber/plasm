; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_split_router_preexp_b8.asm - Fused Router|PreExp F32 Demuxer
;
; Demuxes fused rp_in[B, 768] F32 (TP8: Router[256]||PreExp[512], output of a
; single [B, 768, 8192] BF16 WMMA) into contiguous router_out[B, 256] F32 and
; preexp_out[B, 512] F32 (in g_ag_partials[g]) in a single dispatch.
;
; 1 WG = 64 threads, 4 F32s/thread via R4_GLOBAL_LOAD_B128 (256 F32s/WG).
; 3 WGs per token (3 * 256 = 768 F32s):
; chunk 0 -> router_out[b, 0..255] (1 * 256 = 256 F32s)
; chunk 1..2 -> preexp_out[b, (chunk-1)*256 .. +255] (2 * 256 = 512 F32s)
;
; Kernarg (32B):
; +0x00: u64 router_out (f32[B, 256])
; +0x08: u64 preexp_out (f32[B, 512])
; +0x10: u64 rp_in (f32[B, 768])
; +0x18: u32 B (batch size, e.g. 1..8)
; +0x1C: u32 _pad
; Launch: block_x = 64, grid_x = B * 3 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 32, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=router_out, s[6:7]=preexp_out, s[8:9]=rp_in, s10=B
    R4_S_WAIT_KMCNT      0

    ; Decompose tgid into b = tgid / 3, chunk = tgid % 3 (0..2)
    R4_S_MOV_B32         12, R_IMM(0)               ; s12 = b = 0
    R4_S_MOV_B32         13, 2                      ; s13 = chunk = tgid
.div3_lp:
    R4_S_CMP_LT_U32      13, R_IMM(3)               ; chunk < 3 ?
    R4_S_CBRANCH_SCC1    .div3_done
    R4_S_SUB_CO_U32      13, 13, R_IMM(3)           ; chunk -= 3
    R4_S_ADD_CO_U32      12, 12, R_IMM(1)           ; b += 1
    R4_S_BRANCH          .div3_lp
.div3_done:

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      12, 10
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Source byte offset in rp_in[B, 768]: (b*3 + chunk)*1024 + tid*16 = (tgid<<10) + (tid<<4)
    R4_S_LSHL_B32        14, 2, R_IMM(10)           ; s14 = tgid * 1024
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_ADD_NC_U32_E32  2, 14, 1                   ; v2 = src_byte_off

    ; Issue global load early to hide latency behind dst address calculation
    R4_GLOBAL_LOAD_B128  4, 2, 8, 0                 ; v[4:7] = rp_in[b, chunk*256 + tid*4 .. +3]

    ; Route chunk 0 -> router_out, chunk 1..2 -> preexp_out
    R4_S_CMP_LT_U32      13, R_IMM(1)
    R4_S_CBRANCH_SCC1    .is_router

    ; --- Pre-expert slice (chunk 1..2 -> preexp_out[b, (chunk-1)*256 + tid*4]) ---
    R4_S_SUB_CO_U32      15, 13, R_IMM(1)           ; s15 = pchunk (0..1)
    R4_S_LSHL_B32        16, 12, R_IMM(11)          ; s16 = b * 2048 (512 F32s)
    R4_S_LSHL_B32        15, 15, R_IMM(10)          ; s15 = pchunk * 1024
    R4_S_ADD_CO_U32      16, 16, 15                 ; s16 = dst_wg_off
    R4_V_ADD_NC_U32_E32  3, 16, 1                   ; v3 = dst_byte_off
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  3, 4, 6, 0
    R4_GLOBAL_STORE_B32  3, 5, 6, 4
    R4_GLOBAL_STORE_B32  3, 6, 6, 8
    R4_GLOBAL_STORE_B32  3, 7, 6, 12
    R4_S_ENDPGM

.is_router:
    ; --- Router slice (chunk 0 -> router_out[b, tid*4]) ---
    R4_S_LSHL_B32        16, 12, R_IMM(10)          ; s16 = b * 1024 (256 F32s)
    R4_V_ADD_NC_U32_E32  3, 16, 1                   ; v3 = dst_byte_off
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  3, 4, 4, 0
    R4_GLOBAL_STORE_B32  3, 5, 4, 4
    R4_GLOBAL_STORE_B32  3, 6, 4, 8
    R4_GLOBAL_STORE_B32  3, 7, 4, 12
    R4_S_ENDPGM
