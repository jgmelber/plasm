; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_unpermute_accum.asm
; Atomic-Free Gather-Accumulate of Tile Down-Proj Outputs -> ar_partial[M, 4096]
; Target: gfx1250, Wave32
;
; For each token m = 0..M-1 and chunk c = 0..15 (256 F32s/WG = 64 threads * 4 F32s):
; acc[0..3] = 0
; for k = 0..7:
; sf = tok_slot_map[m * 8 + k]
; if sf != 0xFFFFFFFF:
; acc += local_w[m * 8 + k] * tile_dn_out[sf, c*256 + tid*4 .. +3]
; out_f32[m, c*256 + tid*4 .. +3] = acc
;
; 100% race-free, zero atomics, zero LDS, zero barriers, coalesced B128 loads & stores!
;
; Kernarg (40B):
; +0x00: u64 out_f32 (f32[M, 4096])
; +0x08: u64 tile_dn_out (f32[max_tiles * 16, 4096])
; +0x10: u64 tok_slot_map (u32[M * 8])
; +0x18: u64 local_w (f32[M * 8])
; +0x20: u32 M (1..2048)
; +0x24: u32 _pad
;
; Launch: block_x = 64, grid_x = M * 16 * 64, lds_bytes = 0, vgprs = 20
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 40, 0, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = m * 16 + c
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=tile_dn, s[8:9]=tok_map, s[10:11]=local_w
    R4_S_LOAD_B64        12, 0, 32                  ; s12=M
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        14, 2, R_IMM(4)            ; s14 = m = tgid >> 4
    R4_S_AND_B32         15, 2, R_IMM(15)           ; s15 = c = tgid & 15
    R4_S_CMP_LT_U32      14, 12
    R4_S_CBRANCH_SCC1    .ok
    R4_S_ENDPGM
.ok:

    ; Load all 8 tok_slot_map[m, 0..7] -> s[16:23] and all 8 local_w[m, 0..7] -> s[24:31]
    R4_S_LSHL_B32        32, 14, R_IMM(5)           ; m * 32 bytes
    R4_S_ADD_CO_U32      8,  8,  32
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B256       16, 8,  0                  ; s[16:23] = tok_slot_map[m, 0..7]
    R4_S_LOAD_B256       24, 10, 0                  ; s[24:31] = local_w[m, 0..7]
    R4_S_WAIT_KMCNT      0

    ; Initialize accumulator v[4:7] = 0.0f
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_V_MOV_B32_E32     5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_V_MOV_B32_E32     7, R_IMM(0)

    ; v1 = c * 1024 + tid * 16 (byte offset within 16384B row)
    R4_S_LSHL_B32        33, 15, R_IMM(10)          ; c * 1024
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; tid * 16
    R4_V_ADD_NC_U32_E32  1, 33, 1

    R4_S_MOV_B32_LIT     34, 0xFFFFFFFF

    %assign _k 0
    %rep 8
    R4_S_CMP_EQ_U32      (16 + _k), 34
    R4_S_CBRANCH_SCC1    .skip_%[_k]
    ; Row byte offset = slot_flat * 16384 (<< 14)
    R4_S_LSHL_B32        35, (16 + _k), R_IMM(14)
    R4_S_ADD_CO_U32      36, 6, 35
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  8, 1, 36, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_FMAC_F32_E32    4, (24 + _k), 8
    R4_V_FMAC_F32_E32    5, (24 + _k), 9
    R4_V_FMAC_F32_E32    6, (24 + _k), 10
    R4_V_FMAC_F32_E32    7, (24 + _k), 11
.skip_%[_k]:
    %assign _k _k + 1
    %endrep

    ; Store out_f32[m, c*256 + tid*4 .. +3]
    R4_S_LSHL_B32        35, 14, R_IMM(14)          ; m * 16384
    R4_S_ADD_CO_U32      4, 4, 35
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
