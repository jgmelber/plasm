; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_v16_check_16l_gtt.asm
; Ultra-Lean Single-Wave32 (1 WG, block_x=32, lds=0, 0 WMMA) HBM4 -> Coherent GTT
; 16-Full-Layer ATOM Q8 Status & Counter Verifier for comb_v16b_cand.
;
; Exact lane-ownership map (only 3 vector loads/lane at c=1):
;   - Lane j (0..31):
;     * 1 x global_load_b64  status[8*j]                           (256 B total = 16L x 16 B)
;     * For r = 0..batch-1:
;       2 x global_load_b128 counters[512*(j>>1) + 64*r + 16*(j&1) + {0, 32}]
;         (covers all 64 B = 16 dwords per active request across all 16 full layers!)
;   - Wave32 cross-lane bitwise-OR reduction -> separate status_or & counter_or
;   - Lane 0 writes 1 x global_store_b128 scope:SCOPE_SYS:
;     {u32 status_or, u32 counter_or, u32 step_tag, u32 step_tag_inv (~step_tag)}
;
; Kernarg (48 B, 16B aligned):
; +0x00: u64 status_base    (16 full layers x 16 B = 256 B in HBM4 VRAM)
; +0x08: u64 counters_base  (16 full layers x 512 B = 8,192 B in HBM4 VRAM)
; +0x10: u64 gtt_out        (64 B coherent host-cacheable GTT slot for this GPU)
; +0x18: u32 batch          (active batch size 1..8)
; +0x1C: u32 _pad
; +0x20: u32 step_tag       (fresh nonzero monotonic tag)
; +0x24: u32 step_tag_inv   (~step_tag complement)
; +0x28: u64 _pad2
;
; Launch: grid_x = 32, block_x = 32 (1 Wave32 wave), lds = 0, vgprs = 24
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_LOAD_B64_DEV 4  ; vdst, vaddr, saddr, offset
    dd (0xEE054000 | ((%3) & 0x7F))
    dd (0x00080000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B128_DEV 4 ; vdst, vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (0x00080000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4 ; vaddr, vdata, saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (0x000C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_V_OR_B32_E32 3         ; vdst, vsrc0, vsrc1
    dd (0x38000000 | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9) | (256 + ((%2) & 0xFF)))
%endmacro

GFX1250_KERNEL_DESC 256, 48, 0, 24, 0, 0x80
times (256 - 64) db 0

    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane j (0..31)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=status, s[6:7]=counters, s[8:9]=gtt_out, s10=batch, s11=pad
    R4_S_LOAD_B64        12, 0, 32                  ; s12=step_tag, s13=step_tag_inv
    R4_S_WAIT_KMCNT      0

    ; Clamp invalid batch (0 or >8) defensively to 8 (matches atom_v16_check_clean_16l)
    R4_S_CMP_EQ_U32      10, R_IMM(0)
    R4_S_CBRANCH_SCC0    .batch_nz
    R4_S_MOV_B32         10, R_IMM(8)
.batch_nz:
    R4_S_CMP_LT_U32      R_IMM(8), 10
    R4_S_CBRANCH_SCC0    .batch_ok
    R4_S_MOV_B32         10, R_IMM(8)
.batch_ok:

    ; v1 = 8 * j (status b64 byte offset: 0..248 -> 256 B total)
    R4_V_LSHLREV_B32_E32 1, R_IMM(3), 0
    ; v2 = 512 * (j >> 1) + 16 * (j & 1) (counters b128 byte offset for request r=0)
    R4_V_LSHRREV_B32_E32 2, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(9), 2
    R4_V_AND_B32_E32     3, R_IMM(1), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = 0 (Lane-0 gtt_out vaddr)
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = running counter_or

    ; Issue 1 x b64 status load (overlaps with r=0 counter loads!)
    G1250_GLOBAL_LOAD_B64_DEV 4, 1, 4, 0

    ; Loop r = 0 .. batch - 1: 2 x b128 counter loads per active request (offset 0 and +32)
    R4_S_MOV_B32         14, R_IMM(0)               ; r = 0
.req_lp:
    G1250_GLOBAL_LOAD_B128_DEV 8,  2, 6, 0
    G1250_GLOBAL_LOAD_B128_DEV 12, 2, 6, 32
    R4_S_WAIT_LOADCNT    0

    G1250_V_OR_B32_E32   8,  8,  9
    G1250_V_OR_B32_E32   10, 10, 11
    G1250_V_OR_B32_E32   12, 12, 13
    G1250_V_OR_B32_E32   14, 14, 15
    G1250_V_OR_B32_E32   8,  8,  10
    G1250_V_OR_B32_E32   12, 12, 14
    G1250_V_OR_B32_E32   8,  8,  12
    G1250_V_OR_B32_E32   6,  6,  8

    ; Advance counters_base += 64 (next request slot)
    R4_S_ADD_CO_U32      6, 6, R_IMM(64)
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, R_IMM(1)
    R4_S_CMP_LT_U32      14, 10
    R4_S_CBRANCH_SCC1    .req_lp

    ; Combine both 32-bit halves of b64 status load (already completed behind s_wait_loadcnt 0!)
    G1250_V_OR_B32_E32   4, 4, 5

    ; Wave32 cross-lane bitwise-OR reduction on v4 (status_or) and v6 (counter_or)
    %assign _xor 16
    %rep 5
    R4_V_XOR_B32_E32     7, R_IMM(_xor), 0
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_DS_BPERMUTE_B32   8, 7, 4
    R4_DS_BPERMUTE_B32   9, 7, 6
    R4_S_WAIT_DSCNT      0
    G1250_V_OR_B32_E32   4, 4, 8
    G1250_V_OR_B32_E32   6, 6, 9
    %assign _xor (_xor >> 1)
    %endrep

    ; Pack {status_or, counter_or, step_tag, step_tag_inv} -> v[16:19], store SCOPE_SYS on Lane 0
    R4_V_MOV_B32_E32     16, R_VSRC(4)
    R4_V_MOV_B32_E32     17, R_VSRC(6)
    R4_V_MOV_B32_E32     18, 12
    R4_V_MOV_B32_E32     19, 13

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 16, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done
    G1250_GLOBAL_STORE_B128_SYS 3, 16, 8, 0
.done:
    R4_S_MOV_B32         S_EXEC_LO, 16
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
