; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_mtp_pack_eh.asm - RDNA4 (gfx1201) Pack [e_q8, h_q8[c]] x 4
; Kernarg (24B): { u64 eh_q8 (20480B), u64 e_q8 (2560B), u64 h_q8 (10240B) }
; Launch: block_x = 256, grid_x = 4 * 1280 = 5120 (4 streams * 1280 dwords)
;   Stream c (0..3) at eh_q8 + c*5120:
;     dwords 0..639   <- e_q8[0..639]
;     dwords 640..1279 <- h_q8[c*640 .. c*640 + 639]
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 24, 0, 8, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = wg (0..19)
    R4_S_LOAD_B128       4, 0, 0                    ; s[4:5]=eh_q8, s[6:7]=e_q8
    R4_S_LOAD_B64        8, 0, 16                   ; s[8:9]=h_q8
    R4_S_WAIT_KMCNT      0

    ; 5 workgroups per stream (5 * 256 = 1280 dwords = 5120 bytes):
    ; Wait: easier! Launch block_x = 256, grid_x = 4 * 640? No, 640 isn't multiple of 256!
    ; Launch block_x = 64, grid_x = 4 * 1280 = 5120! Wait: 640 = 10 * 64!
    ; Even simpler: launch block_x = 256, grid_x = 4 * 5 * 256 = 5120, and use
    ; each thread copies 1 dword for stream c (20 workgroups, 5 wgs per stream):
    ;   c = wg / 5? Avoid division! Just launch 4 * 1024? No, use 64-thread wgs?
    ;   OR: launch block_x = 128, grid_x = 4 * 640 = 2560 -> each thread copies
    ;   BOTH e_q8[j] -> eh_q8[c*5120 + j*4] AND h_q8[c*2560 + j*4] -> eh_q8[c*5120 + 2560 + j*4]!
    ;   640 = 5 * 128! Still needs /5. What about block_x = 64, grid_x = 2560?
    ;   BEST: launch block_x = 256, grid_x = 768 (3 wgs = 768 threads >= 640)!
    ;   Each thread j = gid (0..639) loads e_q8[j] ONCE, and loops c = 0..3!
    R4_S_LSHL_B32        10, 2, R_IMM(8)            ; wg * 256
    R4_V_ADD_NC_U32_E32  1, 10, 0                   ; v1 = j (0..767)
    R4_S_MOV_B32_LIT     11, 640
    R4_V_CMP_GT_U32_E32  11, 1                      ; j < 640
    R4_S_AND_SAVEEXEC_B32 12, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 1             ; v2 = j * 4
    R4_GLOBAL_LOAD_B32   3, 2, 6, 0                 ; v3 = e_q8[j]
    R4_GLOBAL_LOAD_B32   4, 2, 8, 0                 ; v4 = h_q8[0, j]
    R4_GLOBAL_LOAD_B32   5, 2, 8, 2560              ; v5 = h_q8[1, j]
    R4_GLOBAL_LOAD_B32   6, 2, 8, 5120              ; v6 = h_q8[2, j]
    R4_GLOBAL_LOAD_B32   7, 2, 8, 7680              ; v7 = h_q8[3, j]
    R4_S_WAIT_LOADCNT    0

    R4_GLOBAL_STORE_B32  2, 3, 4, 0                 ; eh_q8[0, 0..2559]
    R4_GLOBAL_STORE_B32  2, 4, 4, 2560              ; eh_q8[0, 2560..5119]
    R4_GLOBAL_STORE_B32  2, 3, 4, 5120              ; eh_q8[1, 0..2559]
    R4_GLOBAL_STORE_B32  2, 5, 4, 7680              ; eh_q8[1, 2560..5119]
    R4_GLOBAL_STORE_B32  2, 3, 4, 10240             ; eh_q8[2, 0..2559]
    R4_GLOBAL_STORE_B32  2, 6, 4, 12800             ; eh_q8[2, 2560..5119]
    R4_GLOBAL_STORE_B32  2, 3, 4, 15360             ; eh_q8[3, 0..2559]
    R4_GLOBAL_STORE_B32  2, 7, 4, 17920             ; eh_q8[3, 2560..5119]
.done:
    R4_S_ENDPGM
