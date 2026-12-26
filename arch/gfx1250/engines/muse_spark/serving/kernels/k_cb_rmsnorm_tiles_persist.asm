; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_rmsnorm_tiles_persist.asm
; Active-Only Persistent (384 WGs) 1-Pass In-Register ZC_INSCALED RMSNorm
; for MoE post_expert_norm (dim=4096, eps=1e-8, 256 threads/WG = 16 F32/lane)!
;
; Cuts HBM4 reads of tile_dn_f32 in HALF (1 pass instead of 2!), preloads w_bf16
; ONCE across all persistent rows, and eliminates ~4,000+ empty WG launches/layer!
;
; Identical 48B kernarg ABI to k_prefill_rmsnorm_tiles.asm:
; +0x00: u64 y_out (f32[n_tiles*16, 4096])
; +0x08: u64 x_in (f32[n_tiles*16, 4096])
; +0x10: u64 w_bf16 (bf16[4096], ZC_INSCALED)
; +0x18: u32 dim (4096)
; +0x1C: f32 eps (1e-8f)
; +0x20: u32 flags (MS_NORM_ZC_INSCALED)
; +0x24: u32 _pad
; +0x28: u64 meta_ptr (&n_tiles)
;
; Launch: block_x = 256, grid_x = 384 * 256, lds_bytes = 32, vgprs = 48
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define PERSIST_WGS 384

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 48, 32, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=y, s[6:7]=x, s[8:9]=w, s10=dim, s11=eps
    R4_S_LOAD_B64        26, 0, 40                  ; s[26:27] = meta_ptr
    R4_S_WAIT_KMCNT      0
    R4_S_LOAD_B32        28, 26, 0                  ; s28 = n_tiles
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        28, 28, R_IMM(4)           ; s28 = total_rows = n_tiles * 16

    R4_S_CMP_LT_U32      2, 28
    R4_S_CBRANCH_SCC1    .has_work
    R4_S_ENDPGM
.has_work:

    ; Precompute offsets & preload all 16 eff_w = (1.0f + w_bf16) into v[32..47] ONCE!
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 B128 off)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8 (BF16 B64 off)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = wave_id * 4 (LDS store off)
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = 0 (LDS load base)

    R4_S_MOV_B32_LIT     21, 0xFFFF0000
    R4_S_MOV_B32_LIT     22, 0x39800000             ; 1.0f / 4096.0f
    R4_S_MOV_B32_LIT     30, PERSIST_WGS

    ; Load 4x B64 of w_bf16 (16 BF16s/lane) -> unpack + add 1.0f into v[32..47]
    R4_GLOBAL_LOAD_B64   16, 2, 8, 0
    R4_GLOBAL_LOAD_B64   18, 2, 8, 2048
    R4_GLOBAL_LOAD_B64   20, 2, 8, 4096
    R4_GLOBAL_LOAD_B64   22, 2, 8, 6144
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (32 + _d*2 + 0), R_IMM(16), (16 + _d)
    R4_V_AND_B32_E32     (32 + _d*2 + 1), 21, (16 + _d)
    R4_V_ADD_F32_E32     (32 + _d*2 + 0), R_F1, (32 + _d*2 + 0)
    R4_V_ADD_F32_E32     (32 + _d*2 + 1), R_F1, (32 + _d*2 + 1)
    %assign _d _d + 1
    %endrep

.row_lp:
    R4_S_CMP_LT_U32      2, 28
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
.row_ok:

    ; row_off = row * 16384 = row << 14
    R4_S_LSHL_B32        13, 2, R_IMM(14)
    R4_S_ADD_CO_U32      14, 4, 13
    R4_S_ADD_CO_CI_U32   15, 5, R_IMM(0)            ; s[14:15] = &y[row]
    R4_S_ADD_CO_U32      16, 6, 13
    R4_S_ADD_CO_CI_U32   17, 7, R_IMM(0)            ; s[16:17] = &x[row]

    ; Load all 16 F32s into v[16..31] in ONE parallel burst!
    R4_GLOBAL_LOAD_B128  16, 1, 16, 0
    R4_GLOBAL_LOAD_B128  20, 1, 16, 4096
    R4_GLOBAL_LOAD_B128  24, 1, 16, 8192
    R4_GLOBAL_LOAD_B128  28, 1, 16, 12288
    R4_S_WAIT_LOADCNT    0

    ; z = eff_w * x; sum_sq = sum(z^2) -> v4
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), (32 + _i)
    R4_V_FMAC_F32_E32    4, R_VSRC(16 + _i), (16 + _i)
    %assign _i _i + 1
    %endrep

    ; Reduce sum_sq across 256 threads via 32B LDS
    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 24, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st
    R4_DS_STORE_B32      12, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st:
    R4_S_MOV_B32         S_EXEC_LO, 24
    R4_S_BARRIER
    R4_DS_LOAD_B32       4,  13, 0
    R4_DS_LOAD_B32       5,  13, 4
    R4_DS_LOAD_B32       6,  13, 8
    R4_DS_LOAD_B32       7,  13, 12
    R4_DS_LOAD_B32       8,  13, 16
    R4_DS_LOAD_B32       9,  13, 20
    R4_DS_LOAD_B32       10, 13, 24
    R4_DS_LOAD_B32       11, 13, 28
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_ADD_F32_E32     4, R_VSRC(4),  5
    R4_V_ADD_F32_E32     6, R_VSRC(6),  7
    R4_V_ADD_F32_E32     8, R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4, R_VSRC(4),  6
    R4_V_ADD_F32_E32     8, R_VSRC(8),  10
    R4_V_ADD_F32_E32     4, R_VSRC(4),  8

    ; inv_rms = rsqrt(sum_sq / 4096 + eps) -> v5
    R4_V_MUL_F32_E32     5, 22, 4
    R4_V_ADD_F32_E32     5, 11, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), 5
    %assign _i _i + 1
    %endrep

    G1250_GLOBAL_STORE_B128 1, 16, 14, 0
    G1250_GLOBAL_STORE_B128 1, 20, 14, 4096
    G1250_GLOBAL_STORE_B128 1, 24, 14, 8192
    G1250_GLOBAL_STORE_B128 1, 28, 14, 12288
    R4_S_WAIT_STORECNT   0

    R4_S_ADD_CO_U32      2, 2, 30
    R4_S_BRANCH          .row_lp
