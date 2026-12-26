; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_spark/kernels/k_quant_mxfp4_active.asm - Active-Only Dynamic FP32 -> OCP MXFP4
;
; Identical math/layout to k_quant_mxfp4.asm (block_x=128, 4 Wave32s/WG,
; lds_bytes=16), PLUS an active_ids early-exit guard for B=8 deduplicated EP8
; MoE slots:
; slot = tgid >> wgs_per_slot_shift
; if active_ids[slot] < 0: immediately s_endpgm!
;
; Skips ~80% of the 4 MiB HBM4 quantization traffic across all 60 MXFP4 layers.
;
; Kernarg (40B):
; +0x00: u64 out_fp4 (u8[N_total/2])
; +0x08: u64 out_scale (u8[N_total/32])
; +0x10: u64 in_f32 (f32[N_total])
; +0x18: u64 active_ids (i32[32]: e if active, -1 if inactive)
; +0x20: u32 N_total (multiple of 128, e.g. 32 * 8 * 4096 = 1048576)
; +0x24: u32 wgs_per_slot_shift (e.g. 8 since 8 * 4096 / 128 = 256 WGs/slot)
; Launch: block_x = 128, grid_x = N_total, lds_bytes = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 16, 16, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (1 WG = 128 elems = 4 MXFP4 blocks)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_fp4, s[6:7]=out_scale, s[8:9]=in_f32, s[10:11]=active_ids
    R4_S_LOAD_B64        12, 0, 32                  ; s12=N_total, s13=wgs_per_slot_shift
    R4_S_WAIT_KMCNT      0

    ; Bounds check: tgid * 128 < N_total
    R4_S_LSHL_B32        19, 2, R_IMM(7)            ; s19 = tgid * 128
    R4_S_CMP_LT_U32      19, 12
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Active-slot early-exit: slot = tgid >> wgs_per_slot_shift; if active_ids[slot] < 0 -> endpgm
    R4_S_LSHR_B32        14, 2, 13                  ; s14 = slot = tgid >> wgs_per_slot_shift
    R4_S_LSHL_B32        14, 14, R_IMM(2)           ; s14 = slot * 4
    R4_S_ADD_CO_U32      10, 10, 14
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)           ; s[10:11] = &active_ids[slot]
    R4_S_LOAD_B32        15, 10, 0                  ; s15 = active_ids[slot] (s32)
    R4_S_WAIT_KMCNT      0
    R4_S_LSHR_B32        15, 15, R_IMM(31)          ; s15 = sign bit (1 if < 0, 0 if >= 0)
    R4_S_CMP_EQ_U32      15, R_IMM(0)
    R4_S_CBRANCH_SCC1    .slot_active
    R4_S_ENDPGM
.slot_active:

    ; Decompose tid (0..127) -> lane (0..31) and wave_id (0..3)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHRREV_B32_E32 2, R_IMM(5), 0             ; v2 = wave_id (0..3)

    ; Load x[tgid * 128 + tid]
    R4_S_LSHL_B32        13, 19, R_IMM(2)           ; s13 = tgid * 512 (F32 byte offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = tid * 4
    R4_V_ADD_NC_U32_E32  3, 13, 3                   ; v3 = byte offset in in_f32
    R4_GLOBAL_LOAD_B32   3, 3, 8, 0                 ; v3 = x[i]
    R4_S_MOV_B32_LIT     14, 0x7FFFFFFF             ; s14 = abs mask
    R4_S_WAIT_LOADCNT    0

    ; v4 = abs(x[i])
    R4_V_AND_B32_E32     4, 14, 3

    ; 5-step Wave32 XOR bpermute max-abs reduction (all 32 lanes get block max_abs in v4)
    R4_V_XOR_B32_E32     7, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(8), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    R4_V_XOR_B32_E32     7, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(4), 8

    ; Compute OCP MXFP4 E8M0 shared exponent:
    ; exp_biased = bits(max_abs) >> 23
    ; e8m0 = clamp(exp_biased, 3, 255) - 2 (in [1, 253])
    ; inv_scale_f32 = (254 - e8m0) << 23 (exact power-of-2 reciprocal)
    R4_V_LSHRREV_B32_E32 10, R_IMM(23), 4           ; v10 = biased exp (0..255)
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 10               ; vcc = (v10 >= 3)
    R4_V_CNDMASK_B32_E32 10, R_VSRC(7), 10          ; v10 = max(v10, 3)
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_SUB_NC_U32_E32  10, R_VSRC(10), 7          ; v10 = e8m0 (1..253)

    R4_S_MOV_B32_LIT     15, 254
    R4_V_SUB_NC_U32_E32  11, 15, 10                 ; v11 = 254 - e8m0 (1..253)
    R4_V_LSHLREV_B32_E32 11, R_IMM(23), 11          ; v11 = inv_scale_f32

    ; Scale lane's element: v3 = x[i] * inv_scale
    R4_V_MUL_F32_E32     3, R_VSRC(11), 3

    ; Extract sign bit (0 or 8) in v5, magnitude abs(v3) in v4
    R4_V_LSHRREV_B32_E32 5, R_IMM(28), 3
    R4_V_AND_B32_E32     5, R_IMM(8), 5             ; v5 = sign bit in bit 3
    R4_V_AND_B32_E32     4, 14, 3                   ; v4 = |x * inv_scale|

    ; Branchless nearest-E2M1 quantization ({0, 0.5, 1, 1.5, 2, 3, 4, 6})
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = mag code (0..7)

    R4_S_MOV_B32_LIT     16, 0x3E800000             ; 0.25f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(1)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x3F400000             ; 0.75f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(2)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x3FA00000             ; 1.25f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(3)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x3FE00000             ; 1.75f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(4)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x40200000             ; 2.50f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(5)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x40600000             ; 3.50f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(6)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    R4_S_MOV_B32_LIT     16, 0x40A00000             ; 5.00f
    R4_V_CMP_LT_F32_E32  16, 4
    R4_V_MOV_B32_E32     7, R_IMM(7)
    R4_V_CNDMASK_B32_E32 6, R_VSRC(6), 7

    ; v6 = 4-bit E2M1 nibble (sign | mag)
    R4_V_OR_B32_E32      6, R_VSRC(5), 6

    ; Pack 8 consecutive lanes' nibbles -> 1 u32 in lanes 0, 8, 16, 24:
    ; Step 1: pair (2j, 2j+1) -> byte in even lanes (low nibble = even)
    R4_V_XOR_B32_E32     7, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(4), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    ; Step 2: pair (4m, 4m+2) -> u16 in lanes 0,4,8,12,16,20,24,28
    R4_V_XOR_B32_E32     7, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(8), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    ; Step 3: pair (8w, 8w+4) -> u32 in lanes 0, 8, 16, 24
    R4_V_XOR_B32_E32     7, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 6
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 8, R_IMM(16), 8
    R4_V_OR_B32_E32      6, R_VSRC(6), 8

    ; Lanes 0, 8, 16, 24 write 4 dwords (= 16 bytes packed FP4) per Wave32
    R4_V_AND_B32_E32     7, R_IMM(7), 1             ; lane & 7
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 7
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_fp4_st

    ; out_fp4 byte_off = tgid * 64 + wave_id * 16 + (lane >> 3) * 4
    R4_S_LSHL_B32        18, 2, R_IMM(6)            ; s18 = tgid * 64
    R4_V_LSHLREV_B32_E32 7, R_IMM(4), 2             ; v7 = wave_id * 16
    R4_V_LSHRREV_B32_E32 8, R_IMM(3), 1             ; v8 = lane >> 3 (0..3)
    R4_V_LSHLREV_B32_E32 8, R_IMM(2), 8             ; v8 = (lane >> 3) * 4
    R4_V_ADD_NC_U32_E32  7, R_VSRC(7), 8
    R4_V_ADD_NC_U32_E32  7, 18, 7
    R4_GLOBAL_STORE_B32  7, 6, 4, 0
.skip_fp4_st:
    R4_S_MOV_B32         S_EXEC_LO, 17

    ; Each Wave32's lane 0 writes its E8M0 scale byte to LDS[wave_id * 4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 2             ; wave_id * 4
    R4_DS_STORE_B32      7, 10, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_BARRIER

    ; Thread 0 packs the 4 E8M0 bytes into 1 dword and stores to out_scale[tgid * 4]
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 17, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_DS_LOAD_B32       8,  7, 0                   ; e8m0[0]
    R4_DS_LOAD_B32       9,  7, 4                   ; e8m0[1]
    R4_DS_LOAD_B32       12, 7, 8                   ; e8m0[2]
    R4_DS_LOAD_B32       13, 7, 12                  ; e8m0[3]
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 9,  R_IMM(8),  9
    R4_V_LSHLREV_B32_E32 12, R_IMM(16), 12
    R4_V_LSHLREV_B32_E32 13, R_IMM(24), 13
    R4_V_OR_B32_E32      8, R_VSRC(8), 9
    R4_V_OR_B32_E32      8, R_VSRC(8), 12
    R4_V_OR_B32_E32      8, R_VSRC(8), 13
    R4_S_LSHL_B32        18, 2, R_IMM(2)            ; s18 = tgid * 4
    R4_V_MOV_B32_E32     7, 18                      ; v7 = tgid * 4
    R4_GLOBAL_STORE_B32  7, 8, 6, 0                 ; out_scale[tgid*4 .. +3]
.done:
    R4_S_MOV_B32         S_EXEC_LO, 17
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
