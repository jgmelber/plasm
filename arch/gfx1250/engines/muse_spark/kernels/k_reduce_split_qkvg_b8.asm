; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_reduce_split_qkvg_b8.asm
; Stage-8c Fused Split-K Reduction + Q|K|V|AttnGate F32 Demuxer (gfx1250)
;
; Fuses k_reduce_splitk(sk, B*2304) + k_split_qkvg_b8 into a single dispatch,
; eliminating 1 barrier and 1 intermediate HBM4 round-trip per layer (62/step).
;
; Reads `split_k` contiguous F32 partial buffers from fused qkvg_proj GEMM:
; sk_partials[k, b, 0..2303] (TP8: Q[1024]||K[128]||V[128]||Gate[1024])
; Reduces across k = 0..split_k-1 in registers (4x-unrolled GLOBAL_LOAD_B128
; tree reduction + 1x tail loop) and writes directly via GLOBAL_STORE_B128 to:
; - qkv_out[b, 0..1279] (chunks 0..4: Q[1024]||K[128]||V[128])
; - gate_out[b, 0..1023] (chunks 5..8: AttnGate[1024])
;
; 1 WG = 64 threads (2 Wave32s), 4 F32s/thread (= 256 F32s/WG).
; 9 WGs per token (9 * 256 = 2304 F32s).
;
; Kernarg (32B):
; +0x00: u64 qkv_out (f32[B, 1280])
; +0x08: u64 gate_out (f32[B, 1024])
; +0x10: u64 sk_partials (f32[split_k, B, 2304])
; +0x18: u32 B (batch size, e.g. 1..8)
; +0x1C: u32 split_k (>= 1, e.g. 8)
; Launch: block_x = 64, grid_x = B * 9 * 64, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Normal cached 128-bit global store (verified via llvm-mc --mcpu=gfx1250):
%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 32, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=qkv_out, s[6:7]=gate_out, s[8:9]=sk_partials, s10=B, s11=split_k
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

    ; slice_bytes = B * 2304 * 4 = B * 9216
    R4_S_MOV_B32_LIT     14, 9216
    R4_S_MUL_I32         14, 10, 14                 ; s14 = slice_bytes

    ; Source byte offset within each slice: (tgid * 256 + tid * 4) * 4 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        15, 2, R_IMM(10)           ; s15 = tgid * 1024
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_ADD_NC_U32_E32  2, 15, 1                   ; v2 = src_byte_off

    ; Zero F32 accumulators v[4:7]
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    ; 4x-unrolled split-K reduction loop (4 in-flight GLOBAL_LOAD_B128s per iter)
.lp4:
    R4_S_CMP_GE_U32      11, R_IMM(4)
    R4_S_CBRANCH_SCC0    .lp1

    R4_S_ADD_CO_U32      16, 8, 14
    R4_S_ADD_CO_CI_U32   17, 9, R_IMM(0)            ; s[16:17] = p + 1*slice_bytes
    R4_S_ADD_CO_U32      18, 16, 14
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)           ; s[18:19] = p + 2*slice_bytes
    R4_S_ADD_CO_U32      20, 18, 14
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)           ; s[20:21] = p + 3*slice_bytes

    R4_GLOBAL_LOAD_B128  8,  2, 8,  0               ; v[8:11] = slice +0
    R4_GLOBAL_LOAD_B128  12, 2, 16, 0               ; v[12:15] = slice +1
    R4_GLOBAL_LOAD_B128  16, 2, 18, 0               ; v[16:19] = slice +2
    R4_GLOBAL_LOAD_B128  20, 2, 20, 0               ; v[20:23] = slice +3

    ; Advance p = p + 4*slice_bytes while loads are in flight
    R4_S_ADD_CO_U32      8, 20, 14
    R4_S_ADD_CO_CI_U32   9, 21, R_IMM(0)
    R4_S_SUB_CO_U32      11, 11, R_IMM(4)

    R4_S_WAIT_LOADCNT    0

    ; Tree-reduce 4 slices and accumulate into v[4:7]
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  12
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  13
    R4_V_ADD_F32_E32     10, R_VSRC(10), 14
    R4_V_ADD_F32_E32     11, R_VSRC(11), 15

    R4_V_ADD_F32_E32     16, R_VSRC(16), 20
    R4_V_ADD_F32_E32     17, R_VSRC(17), 21
    R4_V_ADD_F32_E32     18, R_VSRC(18), 22
    R4_V_ADD_F32_E32     19, R_VSRC(19), 23

    R4_V_ADD_F32_E32     8,  R_VSRC(8),  16
    R4_V_ADD_F32_E32     9,  R_VSRC(9),  17
    R4_V_ADD_F32_E32     10, R_VSRC(10), 18
    R4_V_ADD_F32_E32     11, R_VSRC(11), 19

    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     5,  R_VSRC(5),  9
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  10
    R4_V_ADD_F32_E32     7,  R_VSRC(7),  11

    R4_S_BRANCH          .lp4

    ; 1x tail loop for remaining slices (0..3)
.lp1:
    R4_S_CMP_EQ_U32      11, R_IMM(0)
    R4_S_CBRANCH_SCC1    .store

    R4_GLOBAL_LOAD_B128  8, 2, 8, 0
    R4_S_ADD_CO_U32      8, 8, 14
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_SUB_CO_U32      11, 11, R_IMM(1)

    R4_S_WAIT_LOADCNT    0

    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

    R4_S_BRANCH          .lp1

.store:
    ; Route chunk 0..4 -> qkv_out, chunk 5..8 -> gate_out
    R4_S_CMP_LT_U32      13, R_IMM(5)
    R4_S_CBRANCH_SCC1    .is_qkv

    ; --- Gate slice (chunk 5..8 -> gate_out[b, (chunk-5)*256 + tid*4]) ---
    R4_S_SUB_CO_U32      15, 13, R_IMM(5)           ; s15 = gchunk (0..3)
    R4_S_LSHL_B32        16, 12, R_IMM(12)          ; s16 = b * 4096 (1024 F32s)
    R4_S_LSHL_B32        15, 15, R_IMM(10)          ; s15 = gchunk * 1024
    R4_S_ADD_CO_U32      16, 16, 15                 ; s16 = dst_wg_off
    R4_V_ADD_NC_U32_E32  3, 16, 1                   ; v3 = dst_byte_off
    G1250_GLOBAL_STORE_B128 3, 4, 6, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.is_qkv:
    ; --- QKV slice (chunk 0..4 -> qkv_out[b, chunk*256 + tid*4]) ---
    R4_S_MOV_B32_LIT     15, 5120                   ; 1280 * 4 bytes/row
    R4_S_MUL_I32         16, 12, 15                 ; s16 = b * 5120
    R4_S_LSHL_B32        15, 13, R_IMM(10)          ; s15 = chunk * 1024
    R4_S_ADD_CO_U32      16, 16, 15                 ; s16 = dst_wg_off
    R4_V_ADD_NC_U32_E32  3, 16, 1                   ; v3 = dst_byte_off
    G1250_GLOBAL_STORE_B128 3, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
