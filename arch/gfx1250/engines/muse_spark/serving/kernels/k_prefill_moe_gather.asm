; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_prefill_moe_gather.asm
; Gathers moe_pre_q4/sc (mode=0, MXFP4) or moe_pre_bf16 (mode=1, BF16)
; into contiguous tile_A_*[0..total_tiles*16 - 1] rows (zero-padded for m<0).
;
; Kernarg (64B):
; +0x00: u64 dst_a (u8[max_tiles*16, 2048] or bf16[max_tiles*16, 4096])
; +0x08: u64 dst_s (u8[max_tiles*16, 128], unused when mode==1)
; +0x10: u64 src_a (u8[M, 2048] or bf16[M, 4096])
; +0x18: u64 src_s (u8[M, 128], unused when mode==1)
; +0x20: u64 tile_tok_ids (i32[max_tiles * 16])
; +0x28: u64 meta_ptr (&total_tiles)
; +0x30: u32 mode (0 = MXFP4 2048B+128B, 1 = BF16 8192B)
; +0x34: u32 _pad[3]
; Launch: block_x = 64, grid_x = max_tiles * 16 * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro STORE_B128 4 ; vaddr, vdata_base, saddr, off
    R4_GLOBAL_STORE_B32  (%1), ((%2) + 0), (%3), ((%4) + 0)
    R4_GLOBAL_STORE_B32  (%1), ((%2) + 1), (%3), ((%4) + 4)
    R4_GLOBAL_STORE_B32  (%1), ((%2) + 2), (%3), ((%4) + 8)
    R4_GLOBAL_STORE_B32  (%1), ((%2) + 3), (%3), ((%4) + 12)
%endmacro

%macro G1250_GLOBAL_STORE_B16 4 ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = flat_slot
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=dst_a, s[6:7]=dst_s, s[8:9]=src_a, s[10:11]=src_s
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=tile_tok_ids, s[14:15]=meta_ptr
    R4_S_LOAD_B32        16, 0, 48                  ; s16 = mode
    R4_S_WAIT_KMCNT      0

    R4_S_LOAD_B32        17, 14, 0                  ; s17 = total_tiles
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        17, 17, R_IMM(4)           ; total_rows = total_tiles * 16
    R4_S_CMP_LT_U32      2, 17
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:

    ; Load m = tile_tok_ids[flat_slot]
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 18
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        19, 12, 0                  ; s19 = m (or -1)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .bf16_mode

    ; --- Mode 0: MXFP4 (2048 B data + 128 B scale per row, 64 threads) ---
    ; dst_a += flat_slot * 2048, dst_s += flat_slot * 128
    R4_S_LSHL_B32        20, 2, R_IMM(11)
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        21, 2, R_IMM(7)
    R4_S_ADD_CO_U32      6, 6, 21
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (1024B per pass)
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; v2 = tid * 2 (128B scale)

    ; Check if m < 0 (padding row)
    R4_S_LSHR_B32        22, 19, R_IMM(31)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fp4_copy

    ; Zero-pad MXFP4 row (0 data, 0x7F7F scale)
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32_LIT     23, 0x00007F7F
    R4_V_MOV_B32_E32     8, 23
    STORE_B128 1, 4, 4, 0
    STORE_B128 1, 4, 4, 1024
    G1250_GLOBAL_STORE_B16 2, 8, 6, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.fp4_copy:
    R4_S_LSHL_B32        20, 19, R_IMM(11)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        21, 19, R_IMM(7)
    R4_S_ADD_CO_U32      10, 10, 21
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B128  4, 1, 8, 0
    R4_GLOBAL_LOAD_B128  8, 1, 8, 1024
    R4_GLOBAL_LOAD_U16   12, 2, 10, 0
    R4_S_WAIT_LOADCNT    0

    STORE_B128 1, 4, 4, 0
    STORE_B128 1, 8, 4, 1024
    G1250_GLOBAL_STORE_B16 2, 12, 6, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.bf16_mode:
    ; --- Mode 1: BF16 (8192 B per row, 64 threads x 8 passes of 16B = 8192B) ---
    R4_S_LSHL_B32        20, 2, R_IMM(13)
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16

    R4_S_LSHR_B32        22, 19, R_IMM(31)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC1    .bf16_copy

    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    %assign _p 0
    %rep 8
    STORE_B128 1, 4, 4, (_p * 1024)
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.bf16_copy:
    R4_S_LSHL_B32        20, 19, R_IMM(13)
    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    %assign _p 0
    %rep 4
    R4_GLOBAL_LOAD_B128  4,  1, 8, ((_p * 2) * 1024)
    R4_GLOBAL_LOAD_B128  8,  1, 8, ((_p * 2 + 1) * 1024)
    R4_S_WAIT_LOADCNT    0
    STORE_B128 1,  4, 4, ((_p * 2) * 1024)
    STORE_B128 1,  8, 4, ((_p * 2 + 1) * 1024)
    %assign _p _p + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
