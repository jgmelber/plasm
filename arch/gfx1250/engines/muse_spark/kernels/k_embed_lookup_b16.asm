; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_embed_lookup_b16.asm - gfx1250-strict BF16->F32 Embedding Lookup (B <= 16)
;
; Gathers up to 16 token rows from BF16 embed_tokens[vocab, hidden] in HBM4 and
; unpacks them directly to F32 x_hidden[B, hidden] in HBM4 on-GPU, eliminating
; uncached scalar CPU PCIe BAR reads in B=16 Muse Spark + DFlash-2 decode.
;
; Zero-copy / zero-sync ABI: tok_ids[16] are passed inline inside the 96B kernarg.
; Uses 64-bit row addressing ((u64)tok_id * (hidden >> 9) << 10) so vocab tables
; exceeding 4 GiB (e.g. vocab >= 262144 at hidden=8192) never overflow 32-bit offsets.
;
; 1 WG = 64 threads (2 Wave32), each thread loads 8 BF16s via 1x GLOBAL_LOAD_B128,
; unpacks to 8 F32s (V_LSHLREV_B32 16 / V_AND_B32 0xFFFF0000), and stores via
; 2x GLOBAL_STORE_B128 -> 512 elements / WG.
;
; Kernarg (96B, 16B-aligned):
; +0x00: u64 x_hidden (f32[B, hidden], contiguous)
; +0x08: u64 embed_tokens (bf16[vocab, hidden], contiguous)
; +0x10: u32 hidden (multiple of 512, e.g. 8192)
; +0x14: u32 B (batch size, 1..16, e.g. 16)
; +0x18..+0x57: u32 tok_ids[16] (16 inline token IDs = 64B)
; +0x58..+0x5F: u64 _pad (0)
;
; Launch: block_x = 64, grid_x = B * (hidden / 512) * 64 (= B * 1024 for hidden=8192),
; lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

; Normal cached 128-bit global store (verified via llvm-mc --mcpu=gfx1250):
%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0 .. B*(hidden/512)-1)

    ; Load kernarg header (+0x00..+0x17):
    ; s[4:5] = x_hidden, s[6:7] = embed_tokens, s8 = hidden, s9 = B
    R4_S_LOAD_B128       4, 0, 0
    R4_S_LOAD_B64        8, 0, 16
    R4_S_WAIT_KMCNT      0

    ; chunks_per_row C = hidden >> 9 (512 elems/WG)
    R4_S_LSHR_B32        10, 8, R_IMM(9)            ; s10 = C = hidden / 512
    R4_S_CMP_EQ_U32      10, R_IMM(0)
    R4_S_CBRANCH_SCC1    .exit

    ; Decompose tgid = b * C + c (at most B <= 16 iterations)
    R4_S_MOV_B32         12, 2                      ; s12 = c = tgid
    R4_S_MOV_B32         11, R_IMM(0)               ; s11 = b = 0
.div_lp:
    R4_S_CMP_LT_U32      12, 10                     ; c < C ?
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      12, 12, 10                 ; c -= C
    R4_S_ADD_CO_U32      11, 11, R_IMM(1)           ; b += 1
    R4_S_BRANCH          .div_lp
.div_done:

    ; Bounds check: b < B
    R4_S_CMP_LT_U32      11, 9
    R4_S_CBRANCH_SCC1    .in_bounds
.exit:
    R4_S_ENDPGM
.in_bounds:

    ; Load inline tok_id = *(u32 *)(kernarg + 0x18 + b * 4)
    R4_S_LSHL_B32        14, 11, R_IMM(2)           ; s14 = b * 4
    R4_S_ADD_CO_U32      14, 14, R_IMM(24)          ; s14 = 0x18 + b * 4
    R4_S_ADD_CO_U32      16, 0, 14                  ; s16 = kernarg_lo + off
    R4_S_ADD_CO_CI_U32   17, 1, R_IMM(0)            ; s17 = kernarg_hi + carry
    R4_S_LOAD_B32        18, 16, 0                  ; s18 = tok_id = tok_ids[b]

    ; Compute thread byte offsets while tok_id SMEM load is in flight:
    ; in_byte_off = (c * 512 + tid * 8) * 2 = (c << 10) + (tid << 4)
    ; out_byte_off = (tgid * 512 + tid * 8) * 4 = (tgid << 11) + (tid << 5)
    ; (Since tgid = b * (hidden/512) + c, tgid * 512 == b * hidden + c * 512.)
    R4_S_LSHL_B32        13, 12, R_IMM(10)          ; s13 = c * 1024
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_ADD_NC_U32_E32  1, 13, 1                   ; v1 = in_byte_off

    R4_S_LSHL_B32        13, 2, R_IMM(11)           ; s13 = tgid * 2048
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 0             ; v2 = tid * 32
    R4_V_ADD_NC_U32_E32  2, 13, 2                   ; v2 = out_byte_off

    R4_S_MOV_B32_LIT     22, 0xFFFF0000             ; s22 = hi16 BF16->F32 mask
    R4_S_WAIT_KMCNT      0

    ; 64-bit embedding row pointer:
    ; row_bytes = (u64)tok_id * (u64)(hidden * 2) = ((u64)tok_id * (u64)C) << 10
    R4_S_MUL_I32         19, 18, 10                 ; s19 = tok_id * C
    R4_S_LSHL_B32        20, 19, R_IMM(10)          ; s20 = row_bytes_lo
    R4_S_LSHR_B32        21, 19, R_IMM(22)          ; s21 = row_bytes_hi
    R4_S_ADD_CO_U32      6, 6, 20                   ; s6 = embed_row_lo
    R4_S_ADD_CO_CI_U32   7, 7, 21                   ; s7 = embed_row_hi

    ; Load 8 packed BF16s (16 bytes) -> v[4:7]
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0                 ; v[4:7] = embed_tokens[tok_id, c*512 + tid*8 + 0..7]
    R4_S_WAIT_LOADCNT    0

    ; Unpack 8 BF16 -> 8 F32 in v[8:15]
    R4_V_LSHLREV_B32_E32 8,  R_IMM(16), 4           ; v8 = f32[0]
    R4_V_AND_B32_E32     9,  22, 4                  ; v9 = f32[1]
    R4_V_LSHLREV_B32_E32 10, R_IMM(16), 5           ; v10 = f32[2]
    R4_V_AND_B32_E32     11, 22, 5                  ; v11 = f32[3]
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 6           ; v12 = f32[4]
    R4_V_AND_B32_E32     13, 22, 6                  ; v13 = f32[5]
    R4_V_LSHLREV_B32_E32 14, R_IMM(16), 7           ; v14 = f32[6]
    R4_V_AND_B32_E32     15, 22, 7                  ; v15 = f32[7]

    ; Store 8 F32s (32 bytes) -> x_hidden[b, c*512 + tid*8 + 0..7]
    G1250_GLOBAL_STORE_B128 2, 8,  4, 0             ; f32[0..3]
    G1250_GLOBAL_STORE_B128 2, 12, 4, 16            ; f32[4..7]
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
