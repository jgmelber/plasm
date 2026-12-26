; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_moe_norm_scatter_push_rs_bf16.asm
; Fused Post-Expert ZC_INSCALED RMSNorm + Deterministic Weighted MoE Scatter
; + Direct 7-Peer Lamport RS Push (B128_SYS)!
; Eliminates k_cb_lamp_push_rs_bf16 for MoE AllReduce (-62 dispatches/step &
; -8 MiB HBM4 traffic/layer = -496 MiB/step)!
; Target: gfx1250, Wave32, 256 threads/WG = 8 waves = 8 peer slices
;
; Wave p (0..7) owns contiguous dims [p*512 .. p*512+511] (16 dims/lane):
; - Wave p == my_rank: stores 2x B128 to local_out (cb_p2p_a[my_rank])
; - Wave p != my_rank: sanitizes -0.0 -> +0.0 & stores 2x B128_SYS directly
; to rs_inbox[p] + rs_slot_off + (my_rank << 21) + (m << 11)!
;
; Kernarg (128B):
; +0x00..+0x3F: u64 rs_inbox[0..7]
; +0x40: u64 local_out (bf16[M, 4096], cb_p2p_a[my_rank])
; +0x48: u64 tile_dn_f32 (f32[max_tiles*M_TILE, 4096])
; +0x50: u64 tok_tile_slot (i32[M, 8])
; +0x58: u64 topk_weights (f32[M, 8])
; +0x60: u64 w_bf16 (bf16[4096] post_expert_norm, ZC_INSCALED)
; +0x68: u32 M
; +0x6C: f32 eps (1e-8f)
; +0x70: u32 my_rank (0..7)
; +0x74: u32 rs_slot_off (rs_slot << 24)
; +0x78..+0x7F: u32 _pad[2]
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define LAMP_MEM_MOD 0x003C0000

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (LAMP_MEM_MOD | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; RNE pack 2 F32s -> sanitized BF16 dword (-0.0 -> +0.0). Scratch: v14, v15.
; s38=0x7FFF, s39=0xFFFF0000, s44=0x00008000, s45=0x80000000
%macro PACK_2F32_BF16_SAN 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%2)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  15, 38, (%2)
    R4_V_ADD_NC_U32_E32  15, R_VSRC(14), 15
    R4_V_LSHRREV_B32_E32 15, R_IMM(16), 15
    R4_V_CMP_NE_U32_E32  44, 15
    R4_V_CNDMASK_B32_E32 15, R_IMM(0), 15

    R4_V_LSHRREV_B32_E32 14, R_IMM(16), (%3)
    R4_V_AND_B32_E32     14, R_IMM(1), 14
    R4_V_ADD_NC_U32_E32  (%1), 38, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(14), (%1)
    R4_V_AND_B32_E32     (%1), 39, (%1)
    R4_V_CMP_NE_U32_E32  45, (%1)
    R4_V_CNDMASK_B32_E32 (%1), R_IMM(0), (%1)

    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 15
%endmacro

GFX1250_KERNEL_DESC 256, 128, 256, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (0..M-1)
    R4_S_LOAD_B256       4,  0, 64                  ; s[4:5]=local_out, s[6:7]=tile_dn, s[8:9]=slots, s[10:11]=weights
    R4_S_LOAD_B256       12, 0, 96                  ; s[12:13]=w_bf16, s14=M, s15=eps, s42=my_rank(16), s43=rs_slot(17)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Save my_rank (s42) and rs_slot_off (s43) before loading slots into s[16:23]
    R4_S_MOV_B32         42, 16
    R4_S_MOV_B32         43, 17

    ; Decompose tid -> wave p (s46 = 0..7) and lane (v3 = 0..31)
    R4_V_LSHRREV_B32_E32 12, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 46, 12                   ; s46 = p (peer = wave_id)
    R4_V_LSHLREV_B32_E32 12, R_IMM(2), 12           ; v12 = p * 4 (LDS store off)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3 = lane (0..31)
    R4_V_MOV_B32_E32     13, R_IMM(0)               ; v13 = 0

    ; Load rs_inbox[peer] -> s[48:49] (async with slots/weights!)
%ifdef MS_SPX_TP4
    R4_S_LSHR_B32        50, 46, R_IMM(1)           ; s50 = peer (0..3)
    R4_S_AND_B32         51, 46, R_IMM(1)           ; s51 = half (0..1)
    R4_S_LSHL_B32        32, 50, R_IMM(3)
%else
    R4_S_LSHL_B32        32, 46, R_IMM(3)
%endif
    R4_S_ADD_CO_U32      48, 0, 32
    R4_S_ADD_CO_CI_U32   49, 1, R_IMM(0)
    R4_S_LOAD_B64        48, 48, 0

    ; Load tok_tile_slot[m, 0..7] -> s[16:23] and topk_weights[m, 0..7] -> s[24:31]
    R4_S_LSHL_B32        32, 2, R_IMM(5)
    R4_S_ADD_CO_U32      8,  8,  32
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B256       16, 8,  0
    R4_S_LOAD_B256       24, 10, 0
    R4_S_WAIT_KMCNT      0

    ; Advance local_out += m * 8192 + p * 1024
    R4_S_LSHL_B32        32, 2,  R_IMM(13)
    R4_S_LSHL_B32        33, 46, R_IMM(10)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      4,  4,  32
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    ; Advance w_bf16 += p * 1024
    R4_S_ADD_CO_U32      12, 12, 33
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Advance tile_dn_f32 base by p * 2048 (512 F32s per peer)
    R4_S_LSHL_B32        33, 46, R_IMM(11)
    R4_S_ADD_CO_U32      6,  6,  33
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)

    ; Per-lane contiguous offsets within wave p's 512-element slice:
    ; Half 0 (elems 0..255): F32 at lane*32 (+0, +16), BF16 at lane*16 (+0)
    ; Half 1 (elems 256..511): F32 at lane*32 (+1024, +1040), BF16 at lane*16 (+512)
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 3             ; v1 = lane * 32 (F32)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 3             ; v2 = lane * 16 (BF16)

    R4_S_MOV_B32_LIT     38, 0x00007FFF
    R4_S_MOV_B32_LIT     39, 0xFFFF0000
    R4_S_MOV_B32_LIT     40, 0x39800000             ; 1.0f / 4096.0f
    R4_S_MOV_B32_LIT     44, 0x00008000
    R4_S_MOV_B32_LIT     45, 0x80000000

    ; Zero accumulators v[48..63]
    %assign _a 48
    %rep 16
    R4_V_MOV_B32_E32     _a, R_IMM(0)
    %assign _a _a + 1
    %endrep

    ; Check if this token has ANY local expert slots
    R4_S_MOV_B32         34, R_IMM(0)
    %assign _k 0
    %rep 8
    R4_S_LSHR_B32        35, (16 + _k), R_IMM(31)
    R4_S_CMP_EQ_U32      35, R_IMM(0)
    R4_S_CBRANCH_SCC0    .chk_next_%+_k
    R4_S_MOV_B32         34, R_IMM(1)
.chk_next_%+_k:
    %assign _k _k + 1
    %endrep
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_store

    ; Preload 16 eff_w = (1.0f + w_bf16) into v[32..47] via 2x B128!
    R4_GLOBAL_LOAD_B128  16, 2, 12, 0               ; half 0 (8 BF16s)
    R4_GLOBAL_LOAD_B128  20, 2, 12, 512             ; half 1 (8 BF16s)
    R4_S_WAIT_LOADCNT    0

    %assign _d 0
    %rep 8
    R4_V_LSHLREV_B32_E32 (32 + _d*2 + 0), R_IMM(16), (16 + _d)
    R4_V_AND_B32_E32     (32 + _d*2 + 1), 39, (16 + _d)
    R4_V_ADD_F32_E32     (32 + _d*2 + 0), R_F1, (32 + _d*2 + 0)
    R4_V_ADD_F32_E32     (32 + _d*2 + 1), R_F1, (32 + _d*2 + 1)
    %assign _d _d + 1
    %endrep

    ; Loop over 8 expert slots
    %assign _k 0
    %rep 8
    R4_S_LSHR_B32        34, (16 + _k), R_IMM(31)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_%+_k

    R4_S_LSHL_B32        35, (16 + _k), R_IMM(14)   ; slot * 16384
    R4_S_ADD_CO_U32      36, 6, 35
    R4_S_ADD_CO_CI_U32   37, 7, R_IMM(0)

    R4_GLOBAL_LOAD_B128  16, 1, 36, 0
    R4_GLOBAL_LOAD_B128  20, 1, 36, 16
    R4_GLOBAL_LOAD_B128  24, 1, 36, 1024
    R4_GLOBAL_LOAD_B128  28, 1, 36, 1040
    R4_S_WAIT_LOADCNT    0

    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), (32 + _i)
    R4_V_FMAC_F32_E32    4, R_VSRC(16 + _i), (16 + _i)
    %assign _i _i + 1
    %endrep

    R4_WAVE32_SUM_F32    4, 5
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3
    R4_S_AND_SAVEEXEC_B32 41, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_%+_k
    R4_DS_STORE_B32      12, 4, (_k * 32)
    R4_S_WAIT_DSCNT      0
.sk_st_%+_k:
    R4_S_MOV_B32         S_EXEC_LO, 41
    R4_S_BARRIER
    R4_DS_LOAD_B128      4,  13, (_k * 32)
    R4_DS_LOAD_B128      8,  13, (_k * 32 + 16)
    R4_S_WAIT_DSCNT      0

    R4_V_ADD_F32_E32     4,  R_VSRC(4),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  6
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8

    R4_V_MUL_F32_E32     5, 40, 4
    R4_V_ADD_F32_E32     5, 15, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    %assign _i 0
    %rep 16
    R4_V_MUL_F32_E32     (16 + _i), R_VSRC(16 + _i), 5
    R4_V_FMAC_F32_E32    (48 + _i), (24 + _k), (16 + _i)
    %assign _i _i + 1
    %endrep

.skip_%+_k:
    %assign _k _k + 1
    %endrep

.do_store:
    ; Pack 16 F32s (v[48..63]) -> 8 sanitized BF16 dwords (v[16..23])
    PACK_2F32_BF16_SAN 16, 48, 49
    PACK_2F32_BF16_SAN 17, 50, 51
    PACK_2F32_BF16_SAN 18, 52, 53
    PACK_2F32_BF16_SAN 19, 54, 55
    PACK_2F32_BF16_SAN 20, 56, 57
    PACK_2F32_BF16_SAN 21, 58, 59
    PACK_2F32_BF16_SAN 22, 60, 61
    PACK_2F32_BF16_SAN 23, 62, 63

    ; Wave peer == my_rank stores to local_out; remote pushes DIRECTLY to rs_inbox[peer]!
%ifdef MS_SPX_TP4
    R4_S_CMP_EQ_U32      50, 42
%else
    R4_S_CMP_EQ_U32      46, 42
%endif
    R4_S_CBRANCH_SCC0    .push_remote

    G1250_GLOBAL_STORE_B128 2, 16, 4, 0
    G1250_GLOBAL_STORE_B128 2, 20, 4, 512
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.push_remote:
%ifdef MS_SPX_TP4
    ; dst_off = rs_slot_off + (my_rank << 24) + (m << 12) + (half << 10) + lane*16
    R4_S_LSHL_B32        32, 42, R_IMM(24)
    R4_S_ADD_CO_U32      32, 32, 43
    R4_S_LSHL_B32        33, 2,  R_IMM(12)
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_LSHL_B32        33, 51, R_IMM(10)
    R4_S_ADD_CO_U32      32, 32, 33
%else
    ; dst_off = rs_slot_off + (my_rank << 22) + (m << 11) + lane*16
    R4_S_LSHL_B32        32, 42, R_IMM(22)
    R4_S_ADD_CO_U32      32, 32, 43
    R4_S_LSHL_B32        33, 2,  R_IMM(11)
    R4_S_ADD_CO_U32      32, 32, 33
%endif
    R4_V_ADD_NC_U32_E32  24, 32, 2

    G1250_GLOBAL_STORE_B128_SYS 24, 16, 48, 0
    G1250_GLOBAL_STORE_B128_SYS 24, 20, 48, 512
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
