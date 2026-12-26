; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_744b/kernels/k_glm_lamport_ar_res.asm
; Zero-Host-Sync 1-Hop 8-GPU Lamport AllReduce (Exact F32 Wire) + Fused ResAdd
; Target: gfx1250, Wave32 (block_x = 64 = 2 Wave32s, 2 F32s/thread = 128 F32s/WG)
;
; Protocol (3-slot Lamport inbox ring per GPU in XGMI P2P VRAM):
;   Each GPU r = 0..7 owns a 3-slot inbox ring of size 3 * 8 * (N * 4) bytes
;   allocated via kfd_mgpu_alloc_vram_p2p, pre-initialized to SENT = 0x80000000
;   (IEEE-754 F32 -0.0f).
;
; Kernarg (96B):
;   +0x00: u64 res_io_f32     (f32[N], read-modify-write: res += AllReduce(in))
;   +0x08: u64 in_local_f32   (f32[N], local GPU partial in HBM)
;   +0x10..+0x48: u64 inbox_p0..inbox_p7
;   +0x50: u32 N              (multiple of 128, e.g. 6144)
;   +0x54: u32 my_rank        (0..7)
;   +0x58: u32 cur_slot_bytes ((call_idx % 3) * 8 * (N * 4))
;   +0x5C: u32 clr_slot_bytes (((call_idx + 2) % 3) * 8 * (N * 4))
;
; Launch: block_x = 64, grid_x = (N / 128) * 64, lds_bytes = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/glm_dev_mem.inc"

%macro G1250_GLOBAL_LOAD_B32_SYS 4      ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (0x003C0000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_SYS 4     ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (0x003C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 96, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9
    R4_S_LOAD_B256       4,  0, 0
    R4_S_LOAD_B256       12, 0, 32
    R4_S_LOAD_B256       20, 0, 64
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        35, 2, R_IMM(7)
    R4_S_CMP_LT_U32      35, 24
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_S_LSHL_B32        35, 25, R_IMM(3)
    R4_S_ADD_CO_U32      35, 35, R_IMM(16)
    R4_S_ADD_CO_U32      36, 0, 35
    R4_S_ADD_CO_CI_U32   37, 1, R_IMM(0)
    R4_S_LOAD_B64        28, 36, 0

    R4_S_LSHL_B32        38, 2, R_IMM(9)
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  1, 38, 1

    G1250_GLOBAL_LOAD_B64_DEV 4,  1, 6, 0
    G1250_GLOBAL_LOAD_B64_DEV 10, 1, 4, 0

    R4_S_LSHL_B32        30, 24, R_IMM(2)
    R4_S_MUL_I32         35, 25, 30
    R4_S_ADD_CO_U32      35, 26, 35
    R4_V_ADD_NC_U32_E32  3, 35, 1

    R4_S_MOV_B32_LIT     34, 0x80000000
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_NE_U32_E32  34, 4
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4
    R4_V_CMP_NE_U32_E32  34, 5
    R4_V_CNDMASK_B32_E32 5, R_IMM(0), 5

    %assign _r 0
    %rep 8
    G1250_GLOBAL_STORE_B32_SYS 3, 4, (8 + _r*2), 0
    G1250_GLOBAL_STORE_B32_SYS 3, 5, (8 + _r*2), 4
    %assign _r _r + 1
    %endrep

    R4_S_WAIT_KMCNT      0
    R4_V_ADD_NC_U32_E32  9, 26, 1
    R4_S_MOV_B32         35, R_IMM(8)

.rank_lp:
.spin_load:
    G1250_GLOBAL_LOAD_B32_SYS 6, 9, 28, 0
    G1250_GLOBAL_LOAD_B32_SYS 7, 9, 28, 4
    R4_S_WAIT_LOADCNT    0
    R4_V_CMP_EQ_U32_E32  34, 6
    R4_S_CBRANCH_VCCNZ   .spin_delay
    R4_V_CMP_EQ_U32_E32  34, 7
    R4_S_CBRANCH_VCCZ    .got_rank
.spin_delay:
    R4_S_NOP             15
    R4_S_BRANCH          .spin_load
.got_rank:
    R4_V_ADD_F32_E32     10, R_VSRC(10), 6
    R4_V_ADD_F32_E32     11, R_VSRC(11), 7
    R4_V_ADD_NC_U32_E32  9, 30, 9
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .rank_lp

    G1250_GLOBAL_STORE_B32_DEV 1, 10, 4, 0
    G1250_GLOBAL_STORE_B32_DEV 1, 11, 4, 4

    R4_V_ADD_NC_U32_E32  12, 27, 1
    R4_V_MOV_B32_LIT     13, 0x80000000
    R4_S_MOV_B32         35, R_IMM(8)
.clr_lp:
    G1250_GLOBAL_STORE_B32_SYS 12, 13, 28, 0
    G1250_GLOBAL_STORE_B32_SYS 12, 13, 28, 4
    R4_V_ADD_NC_U32_E32  12, 30, 12
    R4_S_SUB_CO_U32      35, 35, R_IMM(1)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .clr_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
