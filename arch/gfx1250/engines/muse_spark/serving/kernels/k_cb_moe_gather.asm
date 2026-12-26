; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_gather.asm
; Gathers moe_pre rows (MXFP4 + E8M0 scales, OR BF16 for L0/L61) into
; contiguous 16-token expert tiles using tile_tok_idx[max_tiles, 16].
; Target: gfx1250, Wave32
;
; 1 WG = 64 threads = 1 row (t, r) where tgid = t * 16 + r:
; - If tile_exp_id[t] < 0 -> immediate early exit!
; - If tile_tok_idx[tgid] < 0 -> zero destination row (padded row) or skip!
; (Zeroing padded rows guarantees zero NaN in WMMA!)
; - Mode 0 (MXFP4, dim=4096):
; src_fp4: 2048 B/row -> 64 threads * 32 B (2x B128) = 2048 B!
; src_sc : 128 B/row -> lanes 0..31 * 4 B (1x B32) = 128 B!
; - Mode 1 (BF16, dim=4096):
; src_bf16: 8192 B/row -> 64 threads * 128 B (8x B128) = 8192 B!
;
; Kernarg (48B):
; +0x00: u64 dst_data (u8[max_tiles, 16, 2048] or bf16[max_tiles, 16, 4096])
; +0x08: u64 dst_scale (u8[max_tiles, 16, 128], ignored if mode==1)
; +0x10: u64 src_data (u8[M, 2048] or bf16[M, 4096])
; +0x18: u64 src_scale (u8[M, 128], ignored if mode==1)
; +0x20: u64 tile_exp_id (i32[max_tiles])
; +0x28: u64 tile_tok_idx (i32[max_tiles * 16])
; +0x30: u32 max_tiles (e.g. 160)
; +0x34: u32 mode (0 = MXFP4+scale, 1 = BF16)
;
; Launch: block_x = 64, grid_x = max_tiles * 16 * 64, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 56, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row_flat = t * 16 + r
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=dst_d, s[6:7]=dst_s, s[8:9]=src_d, s[10:11]=src_s
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=tile_exp, s[14:15]=tile_tok
    R4_S_LOAD_B64        16, 0, 48                  ; s16=max_tiles, s17=mode
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        18, 2, R_IMM(4)            ; s18 = t = row_flat >> 4
    R4_S_CMP_LT_U32      18, 16
    R4_S_CBRANCH_SCC1    .t_ok
    R4_S_ENDPGM
.t_ok:

    ; Check tile_exp_id[t] >= 0
    R4_S_LSHL_B32        19, 18, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        20, 12, 0                  ; s20 = e_id
    ; Also load tok_idx = tile_tok_idx[row_flat]
    R4_S_LSHL_B32        21, 2, R_IMM(2)
    R4_S_ADD_CO_U32      14, 14, 21
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_LOAD_B32        22, 14, 0                  ; s22 = tok_idx
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     28, 0x80000000
    R4_S_CMP_LT_U32      20, 28
    R4_S_CBRANCH_SCC1    .active_tile
    R4_S_ENDPGM
.active_tile:

    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode_bf16

    ; --- Mode 0: MXFP4 (2048 B/row) + E8M0 scale (128 B/row) ---
    R4_S_LSHL_B32        23, 2, R_IMM(11)           ; dst_d += row_flat * 2048
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_LSHL_B32        24, 2, R_IMM(7)            ; dst_s += row_flat * 128
    R4_S_ADD_CO_U32      6, 6, 24
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..1008)

    R4_S_CMP_LT_U32      22, 28
    R4_S_CBRANCH_SCC0    .fp4_zero

    ; Valid tok_idx -> copy 2048 B data + 128 B scale
    R4_S_LSHL_B32        25, 22, R_IMM(11)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        26, 22, R_IMM(7)
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_GLOBAL_LOAD_B128  4, 1, 8, 0
    R4_GLOBAL_LOAD_B128  8, 1, 8, 1024
    R4_S_WAIT_LOADCNT    0
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
    G1250_GLOBAL_STORE_B128 1, 8, 4, 1024

    ; Scale: threads 0..31 copy 4 B each = 128 B
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0               ; tid < 32
    R4_S_AND_SAVEEXEC_B32 27, S_VCC_LO
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0
    R4_GLOBAL_LOAD_B32   12, 2, 10, 0
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  2, 12, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 27
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.fp4_zero:
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
    G1250_GLOBAL_STORE_B128 1, 4, 4, 1024
    R4_V_CMP_GT_U32_E32  R_IMM(32), 0
    R4_S_AND_SAVEEXEC_B32 27, S_VCC_LO
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 0
    R4_GLOBAL_STORE_B32  2, 4, 6, 0
    R4_S_MOV_B32         S_EXEC_LO, 27
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.mode_bf16:
    ; --- Mode 1: BF16 (8192 B/row) ---
    R4_S_LSHL_B32        23, 2, R_IMM(13)           ; dst_d += row_flat * 8192
    R4_S_ADD_CO_U32      4, 4, 23
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (0..1008)

    R4_S_CMP_LT_U32      22, 28
    R4_S_CBRANCH_SCC0    .bf16_zero

    R4_S_LSHL_B32        25, 22, R_IMM(13)
    R4_S_ADD_CO_U32      8, 8, 25
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    %assign _off 0
    %rep 4
    R4_GLOBAL_LOAD_B128  4, 1, 8, _off
    R4_GLOBAL_LOAD_B128  8, 1, 8, (_off + 1024)
    R4_S_WAIT_LOADCNT    0
    G1250_GLOBAL_STORE_B128 1, 4, 4, _off
    G1250_GLOBAL_STORE_B128 1, 8, 4, (_off + 1024)
    %assign _off _off + 2048
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.bf16_zero:
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    %assign _off 0
    %rep 8
    G1250_GLOBAL_STORE_B128 1, 4, 4, _off
    %assign _off _off + 1024
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
