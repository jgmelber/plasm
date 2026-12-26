; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_gather_persist.asm
; Active-Only Persistent (384 WGs) Vectorized B128 MoE Token Gather!
; Eliminates ~4,000+ empty WG launches/layer AND upgrades 4x B32 -> true B128 stores!
;
; Identical 64B kernarg ABI to k_prefill_moe_gather.asm:
; +0x00: u64 dst_a
; +0x08: u64 dst_s
; +0x10: u64 src_a
; +0x18: u64 src_s
; +0x20: u64 tile_tok_ids
; +0x28: u64 meta_ptr (&total_tiles)
; +0x30: u32 mode (0 = MXFP4 2048B+128B, 1 = BF16 8192B)
; +0x34: u32 tile_shift (0 -> 4, else 4 or 5)
; +0x38: u32 grid_wgs (0 -> PERSIST_WGS, else dynamic WG stride)
; +0x3C: u32 _pad
; Launch: block_x = 64, grid_x = grid_wgs * 64, lds_bytes = 0, vgprs = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%ifdef MS_SPX_TP4
%define PERSIST_WGS 1024
%else
%define PERSIST_WGS 384
%endif

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B16 4
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = flat_slot
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=dst_a, s[6:7]=dst_s, s[8:9]=src_a, s[10:11]=src_s
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=tile_tok_ids, s[14:15]=meta_ptr
    R4_S_LOAD_B128       16, 0, 48                  ; s16 = mode, s17 = tile_shift (0 -> 4), s18 = grid_wgs (0 -> PERSIST_WGS)
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         3, 17
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sh_ok
    R4_S_MOV_B32         3, R_IMM(4)
.sh_ok:
    R4_S_MOV_B32         30, 18
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gw_ok
    R4_S_MOV_B32_LIT     30, PERSIST_WGS
.gw_ok:
    R4_S_LOAD_B32        17, 14, 0                  ; s17 = total_tiles
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        17, 17, 3                  ; s17 = total_rows = total_tiles << tile_shift

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; v2 = tid * 2
    R4_S_MOV_B32_LIT     31, 0x00007F7F

.row_lp:
    R4_S_CMP_LT_U32      2, 17
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
.row_ok:

    ; Load m = tile_tok_ids[flat_slot]
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      20, 12, 18
    R4_S_ADD_CO_CI_U32   21, 13, R_IMM(0)
    R4_S_LOAD_B32        19, 20, 0                  ; s19 = m (or -1)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .bf16_mode

    ; --- Mode 0: MXFP4 ---
    R4_S_LSHL_B32        20, 2, R_IMM(11)
    R4_S_ADD_CO_U32      22, 4, 20
    R4_S_ADD_CO_CI_U32   23, 5, R_IMM(0)            ; s[22:23] = dst_a[flat_slot]
    R4_S_LSHL_B32        21, 2, R_IMM(7)
    R4_S_ADD_CO_U32      24, 6, 21
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)            ; s[24:25] = dst_s[flat_slot]

    R4_S_LSHR_B32        20, 19, R_IMM(31)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fp4_copy

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_V_MOV_B32_E32     8, 31
    G1250_GLOBAL_STORE_B128 1, 4, 22, 0
    G1250_GLOBAL_STORE_B128 1, 4, 22, 1024
    G1250_GLOBAL_STORE_B16  2, 8, 24, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ADD_CO_U32      2, 2, 30
    R4_S_BRANCH          .row_lp

.fp4_copy:
    R4_S_LSHL_B32        20, 19, R_IMM(11)
    R4_S_ADD_CO_U32      26, 8, 20
    R4_S_ADD_CO_CI_U32   27, 9, R_IMM(0)
    R4_S_LSHL_B32        21, 19, R_IMM(7)
    R4_S_ADD_CO_U32      28, 10, 21
    R4_S_ADD_CO_CI_U32   29, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B128  4,  1, 26, 0
    R4_GLOBAL_LOAD_B128  8,  1, 26, 1024
    R4_GLOBAL_LOAD_U16   12, 2, 28, 0
    R4_S_WAIT_LOADCNT    0

    G1250_GLOBAL_STORE_B128 1, 4,  22, 0
    G1250_GLOBAL_STORE_B128 1, 8,  22, 1024
    G1250_GLOBAL_STORE_B16  2, 12, 24, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ADD_CO_U32      2, 2, 30
    R4_S_BRANCH          .row_lp

.bf16_mode:
    R4_S_LSHL_B32        20, 2, R_IMM(13)
    R4_S_ADD_CO_U32      22, 4, 20
    R4_S_ADD_CO_CI_U32   23, 5, R_IMM(0)

    R4_S_LSHR_B32        20, 19, R_IMM(31)
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bf16_copy

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    %assign _p 0
    %rep 8
    G1250_GLOBAL_STORE_B128 1, 4, 22, (_p * 1024)
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ADD_CO_U32      2, 2, 30
    R4_S_BRANCH          .row_lp

.bf16_copy:
    R4_S_LSHL_B32        20, 19, R_IMM(13)
    R4_S_ADD_CO_U32      26, 8, 20
    R4_S_ADD_CO_CI_U32   27, 9, R_IMM(0)

    %assign _p 0
    %rep 4
    R4_GLOBAL_LOAD_B128  4, 1, 26, ((_p * 2) * 1024)
    R4_GLOBAL_LOAD_B128  8, 1, 26, ((_p * 2 + 1) * 1024)
    R4_S_WAIT_LOADCNT    0
    G1250_GLOBAL_STORE_B128 1, 4, 22, ((_p * 2) * 1024)
    G1250_GLOBAL_STORE_B128 1, 8, 22, ((_p * 2 + 1) * 1024)
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ADD_CO_U32      2, 2, 30
    R4_S_BRANCH          .row_lp
