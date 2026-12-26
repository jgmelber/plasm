; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_kv_cow_copy.asm - T4 Partial-Page CoW KV/IK Copy
;
; Copies the first n_tokens (1..127) of K, V, and IK caches from src_page to
; dst_page across all n_layers (60) in a single dispatch when a sequence forks
; from a shared Radix prefix at a non-128-aligned token position.
;
; Each page per layer holds 128 tokens x 128 BF16 dims = 32768 bytes (256 B/tok).
; 1 Wave32 (32 lanes x 8 B = 256 B) copies 1 full token of K, V, and IK per iter.
;
; Kernarg (48 B):
;   +0x00: u64 k_base         (layer 0 K cache base, stride layer_stride_b)
;   +0x08: u64 v_base         (layer 0 V cache base, stride layer_stride_b)
;   +0x10: u64 ik_base        (layer 0 IK cache base, stride layer_stride_b)
;   +0x18: u64 cow_ops        (T4CowCopyOp[n_ops], 16 B: {src_page, dst_page, n_tokens, seq_slot})
;   +0x20: u64 layer_stride_b (bytes between layers, full 64-bit)
;   +0x28: u32 n_ops
;   +0x2C: u32 n_layers       (e.g. 60)
;
; Launch: block_x = 32, grid_x = n_ops * n_layers * 32, lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "kernels/chunk_attention.inc"

%macro COW_ADD64 4 ; dst_lo (even), a_lo, b_lo, tmp
    R4_S_ADD_CO_U32    %1, %2, %3
    R4_S_ADD_CO_CI_U32 (%1)+1, (%2)+1, (%3)+1
%endmacro

%macro COW_STORE_B64 3 ; vaddr, vdata_pair, saddr_pair
    dd (0xEE06C000 | ((%3) & 0x7F)), (((%2) & 0xFF) << 23), ((%1) & 0xFF)
%endmacro

GFX1250_KERNEL_DESC 256, 48, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=k, s[6:7]=v, s[8:9]=ik, s[10:11]=cow_ops
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=layer_stride_b, s14=n_ops, s15=n_layers
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done
    CHUNK_UDIV_MOD       2, 15, 16, 17, 18, 2, 3    ; s16 = op_idx, s17 = layer
    R4_S_CMP_LT_U32      16, 14
    R4_S_CBRANCH_SCC0    .done

    ; Load cow_ops[op_idx]: s20=src_page, s21=dst_page, s22=n_tokens, s23=seq_slot
    R4_S_LSHL_B32        18, 16, R_IMM(4)
    R4_S_ADD_CO_U32      18, 10, 18
    R4_S_ADD_CO_CI_U32   19, 11, R_IMM(0)
    R4_S_LOAD_B128       20, 18, 0
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; layer_off (s[24:25]) = (u64)layer * layer_stride_b (full 64-bit)
    R4_S_MUL_I32         24, 17, 12
    CHUNK_S_MUL_HI_U32   25, 17, 12
    R4_S_MUL_I32         26, 17, 13
    R4_S_ADD_CO_U32      25, 25, 26

    ; src_off (s[26:27]) = (u64)src_page << 15 (32768 B/page)
    R4_S_LSHL_B32        26, 20, R_IMM(15)
    R4_S_LSHR_B32        27, 20, R_IMM(17)
    ; dst_off (s[28:29]) = (u64)dst_page << 15 (32768 B/page)
    R4_S_LSHL_B32        28, 21, R_IMM(15)
    R4_S_LSHR_B32        29, 21, R_IMM(17)

    ; Add layer_off to k_base (s[4:5]), v_base (s[6:7]), ik_base (s[8:9])
    COW_ADD64            4, 4, 24, 0
    COW_ADD64            6, 6, 24, 0
    COW_ADD64            8, 8, 24, 0

    ; Build src/dst pointers for K (s[30:31]/s[32:33]), V (s[34:35]/s[36:37]), IK (s[38:39]/s[40:41])
    COW_ADD64            30, 4, 26, 0
    COW_ADD64            32, 4, 28, 0
    COW_ADD64            34, 6, 26, 0
    COW_ADD64            36, 6, 28, 0
    COW_ADD64            38, 8, 26, 0
    COW_ADD64            40, 8, 28, 0

    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0             ; v1 = lane * 8 B (32 lanes = 256 B = 1 token)
    R4_S_MOV_B32         42, R_IMM(0)               ; t = 0
    R4_S_MOV_B32_LIT     43, 256                    ; token stride = 256 B

.tok_lp:
    R4_GLOBAL_LOAD_B64   2, 1, 30, 0                ; K[t]
    R4_GLOBAL_LOAD_B64   4, 1, 34, 0                ; V[t]
    R4_GLOBAL_LOAD_B64   6, 1, 38, 0                ; IK[t]
    R4_S_WAIT_LOADCNT    0
    COW_STORE_B64        1, 2, 32
    COW_STORE_B64        1, 4, 36
    COW_STORE_B64        1, 6, 40
    R4_V_ADD_NC_U32_E32  1, 43, 1                   ; v1 += 256
    R4_S_ADD_CO_U32      42, 42, R_IMM(1)
    R4_S_CMP_LT_U32      42, 22
    R4_S_CBRANCH_SCC1    .tok_lp

    R4_S_WAIT_STORECNT   0
.done:
    R4_S_ENDPGM
