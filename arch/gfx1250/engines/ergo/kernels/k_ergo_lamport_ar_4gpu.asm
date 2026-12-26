; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; ergo/kernels/k_ergo_lamport_ar_4gpu.asm
;   1-Hop Zero-Host-Sync 4-GPU FP32 Lamport AllReduce (gfx1250 SPX Full-Mesh XGMI)
;
; Sums 4 local F32 partial buffers (N = 8192 or 16384) across 4 SPX GPUs
; in a SINGLE XGMI RTT with ZERO host synchronization and 100% bit-exact FP32!
;
; 3-slot rotating inbox per GPU (each inbox = 3 * 4 * 64 KiB = 768 KiB P2P HBM4):
;   slot_off = slot * 262144 (0x40000)
;   peer_off = src_rank * 65536 (0x10000)
;   sentinel = 0x80000000 (-0.0f; sanitized to +0.0f before push)
;
; Kernarg (64B):
;   +0x00: u64 out_ptr     (f32[N])
;   +0x08: u64 in_ptr      (f32[N])
;   +0x10: u64 inbox_0     (P2P VA of GPU 0's 3-slot inbox)
;   +0x18: u64 inbox_1     (P2P VA of GPU 1's 3-slot inbox)
;   +0x20: u64 inbox_2     (P2P VA of GPU 2's 3-slot inbox)
;   +0x28: u64 inbox_3     (P2P VA of GPU 3's 3-slot inbox)
;   +0x30: u32 my_rank     (0..3)
;   +0x34: u32 cur_slot    (0..2)
;   +0x38: u32 clr_slot    ((cur_slot + 2) % 3)
;   +0x3C: u32 N           (8192 or 16384, multiple of 256)
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000         ; TH_BYPASS(3) | SCOPE_SYS(3)

%macro G1250_GLOBAL_LOAD_B128_SYS 4
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=in, s[8:9]=ib0, s[10:11]=ib1
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=ib2, s[14:15]=ib3, s16=rank, s17=cur, s18=clr, s19=N
    R4_S_WAIT_KMCNT      0

    ; byte_off = (tgid * 64 + tid) * 16 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        20, 2, R_IMM(10)
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32  1, 20, 1                   ; v1 = byte_off (0..65520)

    ; Load local F32 partial -> v[4:7]
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_MOV_B32_LIT     21, 0x80000000             ; s21 = -0.0f sentinel
    R4_S_WAIT_LOADCNT    0

    ; Sanitize -0.0f (0x80000000) -> +0.0f (0x00000000)
    R4_V_CMP_NE_U32_E32  21, 4
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4
    R4_V_CMP_NE_U32_E32  21, 5
    R4_V_CNDMASK_B32_E32 5, R_IMM(0), 5
    R4_V_CMP_NE_U32_E32  21, 6
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 6
    R4_V_CMP_NE_U32_E32  21, 7
    R4_V_CNDMASK_B32_E32 7, R_IMM(0), 7

    ; Compute cur_slot_off = cur_slot << 18 (256 KiB), my_peer_off = my_rank << 16 (64 KiB)
    R4_S_LSHL_B32        22, 17, R_IMM(18)          ; s22 = cur_slot * 262144
    R4_S_LSHL_B32        23, 16, R_IMM(16)          ; s23 = my_rank * 65536
    R4_S_ADD_CO_U32      24, 22, 23                 ; s24 = push_base_off = cur_slot_off + my_rank_off
    R4_V_ADD_NC_U32_E32  2, 24, 1                   ; v2  = push_vaddr_off

    ; Phase 1: Push sanitized v[4:7] to all 3 remote peers (skip self!)
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_push_0
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS 2, 4, 8, 0
.skip_push_0:
    R4_S_CMP_EQ_U32      16, R_IMM(1)
    R4_S_CBRANCH_SCC1    .skip_push_1
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS 2, 4, 10, 0
.skip_push_1:
    R4_S_CMP_EQ_U32      16, R_IMM(2)
    R4_S_CBRANCH_SCC1    .skip_push_2
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS 2, 4, 12, 0
.skip_push_2:
    R4_S_CMP_EQ_U32      16, R_IMM(3)
    R4_S_CBRANCH_SCC1    .skip_push_3
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS 2, 4, 14, 0
.skip_push_3:

    ; Select my_inbox -> s[26:27]
    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chk_ib1
    R4_S_MOV_B32         26, 8
    R4_S_MOV_B32         27, 9
    R4_S_BRANCH          .got_my_ib
.chk_ib1:
    R4_S_CMP_EQ_U32      16, R_IMM(1)
    R4_S_CBRANCH_SCC0    .chk_ib2
    R4_S_MOV_B32         26, 10
    R4_S_MOV_B32         27, 11
    R4_S_BRANCH          .got_my_ib
.chk_ib2:
    R4_S_CMP_EQ_U32      16, R_IMM(2)
    R4_S_CBRANCH_SCC0    .use_ib3
    R4_S_MOV_B32         26, 12
    R4_S_MOV_B32         27, 13
    R4_S_BRANCH          .got_my_ib
.use_ib3:
    R4_S_MOV_B32         26, 14
    R4_S_MOV_B32         27, 15
.got_my_ib:

    ; Phase 2: Poll own inbox for all 3 remote peers p = 0..3 (skip my_rank)
    ; s28 = p (0..3), s29 = 4
    R4_S_MOV_B32         28, R_IMM(0)
    R4_S_MOV_B32         29, R_IMM(4)
.peer_lp:
    R4_S_CMP_EQ_U32      28, 16
    R4_S_CBRANCH_SCC1    .peer_next

    ; poll_off = cur_slot_off + p * 65536 + byte_off -> v3
    R4_S_LSHL_B32        30, 28, R_IMM(16)
    R4_S_ADD_CO_U32      30, 22, 30
    R4_V_ADD_NC_U32_E32  3, 30, 1

.poll_lp:
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_LOAD_B128_SYS 8, 3, 26, 0
    R4_S_WAIT_LOADCNT    0

    R4_V_CMP_EQ_U32_E32  21, 8
    R4_S_MOV_B32         31, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  21, 9
    R4_S_OR_B32          31, 31, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  21, 10
    R4_S_OR_B32          31, 31, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  21, 11
    R4_S_OR_B32          31, 31, S_VCC_LO
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .poll_lp

    ; Accumulate v[4:7] += v[8:11]
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 11

.peer_next:
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .peer_lp

    ; Phase 3a: Store final summed result to out_ptr
    G1250_S_WAIT_ALU 0x3f9f  ; gfx1250 hazard: va_vdst(3)
    R4_GLOBAL_STORE_B32  1, 4, 4, 0
    G1250_S_WAIT_ALU 0x2f9f  ; gfx1250 hazard: va_vdst(2)
    R4_GLOBAL_STORE_B32  1, 5, 4, 4
    G1250_S_WAIT_ALU 0x1f9f  ; gfx1250 hazard: va_vdst(1)
    R4_GLOBAL_STORE_B32  1, 6, 4, 8
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_STORE_B32  1, 7, 4, 12

    ; Phase 3b: Clear clr_slot = (cur_slot + 2) % 3 in own inbox back to 0x80000000
    R4_V_MOV_B32_E32     12, 21
    R4_V_MOV_B32_E32     13, 21
    R4_V_MOV_B32_E32     14, 21
    R4_V_MOV_B32_E32     15, 21

    R4_S_LSHL_B32        22, 18, R_IMM(18)          ; clr_slot * 262144
    R4_S_MOV_B32         28, R_IMM(0)
.clr_lp:
    R4_S_CMP_EQ_U32      28, 16
    R4_S_CBRANCH_SCC1    .clr_next
    R4_S_LSHL_B32        30, 28, R_IMM(16)
    R4_S_ADD_CO_U32      30, 22, 30
    G1250_S_WAIT_ALU 0xff83  ; gfx1250 hazard: vm_vsrc(0)
    R4_V_ADD_NC_U32_E32  3, 30, 1
    G1250_S_WAIT_ALU 0x0f9f  ; gfx1250 hazard: va_vdst(0)
    G1250_GLOBAL_STORE_B128_SYS 3, 12, 26, 0
.clr_next:
    R4_S_ADD_CO_U32      28, 28, R_IMM(1)
    R4_S_CMP_LT_U32      28, 29
    R4_S_CBRANCH_SCC1    .clr_lp

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
