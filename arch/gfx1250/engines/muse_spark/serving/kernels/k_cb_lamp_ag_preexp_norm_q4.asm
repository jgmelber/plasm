; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_lamp_ag_preexp_norm_q4.asm
; Zero-Barrier Lamport 8-GPU BF16 AllGather (512 -> 4096) + Self-Clear
; + pre_expert_norm (ZC, eps=1e-5, dim=4096)
; + mode 0: OCP MXFP4 Quant -> moe_pre_q4[M, 2048] + moe_pre_sc[M, 128]
; + mode 1: RNE BF16 Pack -> moe_pre_bf16[M, 4096]
; Target: gfx1250, Wave32, 256 threads/WG = 1 token = 4096 dims
;
; Kernarg (64B):
; +0x00: u64 own_ag_inbox (ag_inbox[my_rank])
; +0x08: u64 local_in (cb_p2p_a[my_rank], bf16[M, 512])
; +0x10: u64 dst_a (u8[M, 2048] if mode==0; bf16[M, 4096] if mode==1)
; +0x18: u64 dst_s (u8[M, 128] if mode==0; unused if mode==1)
; +0x20: u64 norm_w (bf16[4096], pre_expert_norm, zero-centered)
; +0x28: u32 M (1..1024)
; +0x2C: f32 eps (1e-5f)
; +0x30: u32 mode (0 = MXFP4, 1 = BF16)
; +0x34: u32 my_rank (0..7)
; +0x38: u32 ag_slot_off (ag_slot << 24)
; +0x3C: u32 _pad
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 48
;
; -DGFOLD (k_cb_lamp_ag_preexp_norm_q4_gf.bin, [GFOLD], itl/GFOLD_PROPOSAL.md), mode 0 only, M_TILE = 16 only:
;   the k_cb_moe_gather_persist work folded in. Kernarg grows to 128 B:
;   +0x40: u64 tile_a_q4     (u8[slots, 2048], the gather's dst_a)
;   +0x48: u64 tile_a_sc     (u8[slots, 128],  the gather's dst_s)
;   +0x50: u64 tok_tile_slot (i32[M, 8], from k_cb_moe_bucket_fast_gf)
;   +0x58: u64 tok_tile_pad  (i32[M, 8], from k_cb_moe_bucket_fast_gf: padding slots of the tile, for a tile's first slot)
;   +0x60: u64 done_flag     (u32*, released by k_cb_moe_bucket_fast_gf with SCOPE_DEV)
;   +0x68: u32 seq           (this call's value, never 0)
;   +0x6C: u32 _pad
;   +0x70: u32[2] LAMP_DBG timeout record (kid 105 = CK_LAMP_AG_PREEXP_Q4_GF), +0x78: u64 _pad
;   moe_pre_q4 / moe_pre_sc rows are still written exactly as in the stock build. Acquire (all loads SCOPE_DEV: this packet
;   has no acquire fence): flag read A is issued once the AG data is in; before the quant, if A == seq the slot loads are issued
;   (they overlap the quant), else flag read B is issued; after the quant, if B == seq the slot loads are issued, else the
;   bounded poll *done_flag == seq runs (LAMP_SPIN_BOUND, the Lamp polls' error path: LAMP_DBG_TIMEOUT kid 105, then end).
;   The slot loads are issued only after a read returned seq, so they see the bucket's stores (released before the flag).
;   The bucket packet precedes this one on the same AQL queue and has the barrier bit, so its single WG is dispatched
;   before any WG of this (barrier-free) packet and never waits on it: the poll always terminates.
;   WG m reads tok_tile_slot[m*8 .. m*8+7] and tok_tile_pad[m*8 .. m*8+7] and, for each slot >= 0, writes its row (the same
;   q4 dwords and scale bytes it wrote to moe_pre) to the tile slot; when the slot is the first of its 16-slot tile it also
;   writes the tile's last tok_tile_pad slots as padding: q4 0, scales 0x7F, exactly what the gather writes there. Every slot
;   < total_tiles * 16 is written once (bucket invariants: tile_tok_ids[s] = m <=> s is in tok_tile_slot[m]; a tile's tokens
;   fill its first min(16, end_e - first slot) slots, so slot 0 of every tile is a token and the rest are -1); slots beyond are
;   untouched, as with the gather.
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/lamp_dbg.inc"

%ifdef GFOLD
%define KA_SIZE 128
%define G1250_SCOPE_DEV     0x00080000

%macro G1250_GLOBAL_LOAD_B32_DEV 4      ; vdst, vaddr, saddr, offset (R4_GLOBAL_LOAD_B32 + scope:SCOPE_DEV)
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_READLANE_B32_S 3         ; sdst, vsrc, lane_sgpr
    dd (0xD7600000 | ((%1) & 0x7F))
    dd ((((%3) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; GF_ROW slot_sgpr, vq0, vq1, vsc0, vsc1: this wave's part of tile row `slot` (same lanes / offsets as the moe_pre row stores)
;   q4:    tile_a_q4 + slot*2048 + p*256 + lane*4 + {0, 128}
;   scale: tile_a_sc + slot*128  + p*16  + (lane >> 2) + {0, 8}, lanes 0 and 16 only (s46 mask)
%macro GF_ROW 5
    R4_S_LSHL_B32        60, %1, R_IMM(11)
    R4_S_ADD_CO_U32      60, 60, 45
    R4_S_ADD_CO_U32      60, 48, 60
    R4_S_ADD_CO_CI_U32   61, 49, R_IMM(0)
    R4_GLOBAL_STORE_B32  3, %2, 60, 0
    R4_GLOBAL_STORE_B32  3, %3, 60, 128
    R4_S_LSHL_B32        62, %1, R_IMM(7)
    R4_S_ADD_CO_U32      62, 62, 44
    R4_S_ADD_CO_U32      62, 50, 62
    R4_S_ADD_CO_CI_U32   63, 51, R_IMM(0)
    R4_S_AND_SAVEEXEC_B32 28, 46
    R4_GLOBAL_STORE_B32  8, %4, 62, 0
    R4_GLOBAL_STORE_B32  8, %5, 62, 8
    R4_S_MOV_B32         S_EXEC_LO, 28
%endmacro

; GF_LOAD_SLOTS: v48 = tok_tile_slot[m*8 + (lane & 7)], v5 = tok_tile_pad[m*8 + (lane & 7)] (v49 = (lane & 7) * 4, bases += m*32)
%macro GF_LOAD_SLOTS 0
    G1250_GLOBAL_LOAD_B32_DEV 48, 49, 52, 0
    G1250_GLOBAL_LOAD_B32_DEV 5, 49, 54, 0
%endmacro
%else
%define KA_SIZE 64
%endif

%define LAMP_MEM_MOD 0x003C0000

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

%macro G1250_GLOBAL_STORE_B128 4
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B8 4
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 44, R_IMM(16), (%2)
    R4_V_AND_B32_E32     44, R_IMM(1), 44
    R4_V_ADD_NC_U32_E32  45, 30, (%2)
    R4_V_ADD_NC_U32_E32  45, R_VSRC(44), 45
    R4_V_LSHRREV_B32_E32 45, R_IMM(16), 45

    R4_V_LSHRREV_B32_E32 44, R_IMM(16), (%3)
    R4_V_AND_B32_E32     44, R_IMM(1), 44
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(44), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 45
%endmacro

GFX1250_KERNEL_DESC 256, KA_SIZE, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=own_ag, s[6:7]=local_in, s[8:9]=dst_a, s[10:11]=dst_s
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=norm_w, s14=M, s15=eps, s16=mode, s17=my_rank, s18=ag_slot_off, s19=_pad
    R4_S_WAIT_KMCNT      0
%ifdef GFOLD
    R4_S_LOAD_B256       48, 0, 0x40                ; s[48:49]=tile_a_q4, s[50:51]=tile_a_sc, s[52:53]=tok_tile_slot, s[54:55]=tok_tile_pad
    R4_S_LOAD_B128       56, 0, 0x60                ; s[56:57]=done_flag, s58=seq (waited for after the quant)
%endif

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 6                    ; s24 = p (0..7)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (BF16 offset)

    ; local_in += m * slice_bytes (+ half*1024 in TP4); norm_w += p * 1024
%ifdef MS_SPX_TP4
    R4_S_LSHR_B32        20, 24, R_IMM(1)           ; s20 = peer (0..3)
    R4_S_AND_B32         21, 24, R_IMM(1)           ; s21 = half (0..1)
    R4_S_LSHL_B32        25, 2,  R_IMM(11)          ; m * 2048
    R4_S_LSHL_B32        26, 21, R_IMM(10)          ; half * 1024
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
%else
    R4_S_LSHL_B32        25, 2,  R_IMM(10)
    R4_S_ADD_CO_U32      6,  6,  25
    R4_S_ADD_CO_CI_U32   7,  7,  R_IMM(0)
%endif
    R4_S_LSHL_B32        26, 24, R_IMM(10)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39800000             ; 1.0f / 4096.0f

    ; Preload norm_w (v[32:39])
    R4_GLOBAL_LOAD_B128  32, 2, 12, 0
    R4_GLOBAL_LOAD_B128  36, 2, 12, 512

%ifdef MS_SPX_TP4
    R4_S_CMP_EQ_U32      20, 17
%else
    R4_S_CMP_EQ_U32      24, 17
%endif
    R4_S_CBRANCH_SCC0    .poll_remote

    R4_GLOBAL_LOAD_B128  16, 2, 6, 0
    R4_GLOBAL_LOAD_B128  20, 2, 6, 512
    R4_S_WAIT_LOADCNT    0
    R4_S_BRANCH          .unpack_y

.poll_remote:
%ifdef MS_SPX_TP4
    ; own_ag_inbox += ag_slot_off + (peer << 24) + (m << 12) + (half << 10)
    R4_S_LSHL_B32        26, 20, R_IMM(24)
    R4_S_ADD_CO_U32      26, 26, 18
    R4_S_LSHL_B32        27, 2,  R_IMM(12)
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_LSHL_B32        27, 21, R_IMM(10)
    R4_S_ADD_CO_U32      26, 26, 27
%else
    ; own_ag_inbox += ag_slot_off + (p << 22) + (m << 11)
    R4_S_LSHL_B32        26, 24, R_IMM(22)
    R4_S_ADD_CO_U32      26, 26, 18
    R4_S_LSHL_B32        27, 2,  R_IMM(11)
    R4_S_ADD_CO_U32      26, 26, 27
%endif
    R4_S_ADD_CO_U32      4,  4,  26
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_MOV_B32_LIT     35, 0x80000000
    R4_S_MOV_B32_LIT     37, 0x04000000

.spin:
    G1250_GLOBAL_LOAD_B128_SYS 16, 2, 4, 0
    G1250_GLOBAL_LOAD_B128_SYS 20, 2, 4, 512
    R4_S_WAIT_LOADCNT    0

    ; Packed v_pk_min_i16 sentinel check over v[16..23] (0x8000 = -32768)
    dd 0xcc084000 | (44), 0x1a020100 | (16) | ((17) << 9)
    dd 0xcc084000 | (45), 0x1a020100 | (18) | ((19) << 9)
    dd 0xcc084000 | (44), 0x1a020100 | (44) | ((20) << 9)
    dd 0xcc084000 | (45), 0x1a020100 | (45) | ((21) << 9)
    dd 0xcc084000 | (44), 0x1a020100 | (44) | ((22) << 9)
    dd 0xcc084000 | (45), 0x1a020100 | (45) | ((23) << 9)
    dd 0xcc084000 | (44), 0x1a020100 | (44) | ((45) << 9)
    R4_V_LSHLREV_B32_E32 45, R_IMM(16), 44
    R4_V_AND_B32_E32     44, 31, 44
    R4_V_CMP_EQ_U32_E32  35, 45
    R4_S_MOV_B32         38, S_VCC_LO
    R4_V_CMP_EQ_U32_E32  35, 44
    R4_S_OR_B32          38, 38, S_VCC_LO
    R4_S_CMP_EQ_U32      38, R_IMM(0)
    R4_S_CBRANCH_SCC0    .delay

    ; Clear own AG inbox slot back to 0x80008000 immediately
    R4_V_MOV_B32_LIT     40, 0x80008000
    R4_V_MOV_B32_LIT     41, 0x80008000
    R4_V_MOV_B32_LIT     42, 0x80008000
    R4_V_MOV_B32_LIT     43, 0x80008000
    G1250_GLOBAL_STORE_B128_SYS 2, 40, 4, 0
    G1250_GLOBAL_STORE_B128_SYS 2, 40, 4, 512
    R4_S_BRANCH          .unpack_y

.delay:
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .spin
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.unpack_y:
%ifdef GFOLD
    R4_S_WAIT_KMCNT      0
    R4_V_MOV_B32_E32     49, R_IMM(0)
    G1250_GLOBAL_LOAD_B32_DEV 48, 49, 56, 0         ; [GFOLD] flag read A (in flight during the norm)
%endif
    ; Unpack 8 dwords v[16..23] backwards -> 16 F32s in v[16..31]
    %assign _d 7
    %rep 8
    R4_V_AND_B32_E32     (16 + _d*2 + 1), 31, (16 + _d)
    R4_V_LSHLREV_B32_E32 (16 + _d*2 + 0), R_IMM(16), (16 + _d)
    %assign _d _d - 1
    %endrep

    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 16
    %rep 16
    R4_V_FMAC_F32_E32    4, R_VSRC(_i), _i
    %assign _i _i + 1
    %endrep

    R4_WAVE32_SUM_F32    4, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st
    R4_V_MOV_B32_E32     6, 24
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_STORE_B32      6, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
    R4_S_BARRIER
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       4,  6, 0
    R4_DS_LOAD_B32       7,  6, 4
    R4_DS_LOAD_B32       8,  6, 8
    R4_DS_LOAD_B32       9,  6, 12
    R4_DS_LOAD_B32       10, 6, 16
    R4_DS_LOAD_B32       11, 6, 20
    R4_DS_LOAD_B32       12, 6, 24
    R4_DS_LOAD_B32       13, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     10, R_VSRC(10), 12
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  10

    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 15, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    %assign _j 0
    %rep 16
    %assign _vw (32 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 44, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     44, 31, _vw
    %endif
    R4_V_ADD_F32_E32     44, R_F1, 44
    R4_V_MUL_F32_E32     (16 + _j), R_VSRC(16 + _j), 5
    R4_V_MUL_F32_E32     (16 + _j), R_VSRC(16 + _j), 44
    %assign _j _j + 1
    %endrep

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .bf16_out

    ; --- Mode 0: OCP MXFP4 Quant ---
%ifdef GFOLD
    ; [GFOLD] slot-load addressing, then check flag read A: == seq -> issue the slot loads now (they overlap the quant),
    ; else issue flag read B (checked after the quant). s42 = 1 once the slot loads are issued.
    R4_S_MOV_B32         42, R_IMM(0)
    R4_S_LSHL_B32        43, 2, R_IMM(5)
    R4_S_ADD_CO_U32      52, 52, 43
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)           ; s[52:53] = &tok_tile_slot[m*8]
    R4_S_ADD_CO_U32      54, 54, 43
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)           ; s[54:55] = &tok_tile_pad[m*8]
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 43, 48
    R4_V_AND_B32_E32     49, R_IMM(7), 1
    R4_V_LSHLREV_B32_E32 49, R_IMM(2), 49           ; v49 = (lane & 7) * 4
    R4_S_CMP_EQ_U32      43, 58
    R4_S_CBRANCH_SCC0    .gf_a_no
    GF_LOAD_SLOTS
    R4_S_MOV_B32         42, R_IMM(1)
    R4_S_BRANCH          .gf_a_done
.gf_a_no:
    R4_V_MOV_B32_E32     4, R_IMM(0)
    G1250_GLOBAL_LOAD_B32_DEV 48, 4, 56, 0          ; flag read B
.gf_a_done:
%endif
    R4_S_LSHL_B32        25, 2,  R_IMM(11)
    R4_S_LSHL_B32        26, 24, R_IMM(8)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_LSHL_B32        25, 2,  R_IMM(7)
    R4_S_LSHL_B32        26, 24, R_IMM(4)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_MOV_B32_LIT     33, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     34, 0x3E800000
    R4_S_MOV_B32_LIT     35, 0x3F400000
    R4_S_MOV_B32_LIT     36, 0x3FA00000
    R4_S_MOV_B32_LIT     37, 0x3FE00000
    R4_S_MOV_B32_LIT     38, 0x40200000
    R4_S_MOV_B32_LIT     39, 0x40600000
    R4_S_MOV_B32_LIT     40, 0x40A00000
    R4_S_MOV_B32_LIT     41, 254

    ; Hoist MXFP4 quant constants 1..7 into v[50..56] & B32 scale gather permute addrs into v[57..59]
    R4_V_MOV_B32_E32     50, R_IMM(1)
    R4_V_MOV_B32_E32     51, R_IMM(2)
    R4_V_MOV_B32_E32     52, R_IMM(3)
    R4_V_MOV_B32_E32     53, R_IMM(4)
    R4_V_MOV_B32_E32     54, R_IMM(5)
    R4_V_MOV_B32_E32     55, R_IMM(6)
    R4_V_MOV_B32_E32     56, R_IMM(7)
    R4_V_ADD_NC_U32_E32  57, R_IMM(4), 1
    R4_V_AND_B32_E32     57, R_IMM(31), 57
    R4_V_LSHLREV_B32_E32 57, R_IMM(2), 57           ; v57 = ((lane + 4) & 31) * 4
    R4_V_ADD_NC_U32_E32  58, R_IMM(8), 1
    R4_V_AND_B32_E32     58, R_IMM(31), 58
    R4_V_LSHLREV_B32_E32 58, R_IMM(2), 58           ; v58 = ((lane + 8) & 31) * 4
    R4_V_ADD_NC_U32_E32  59, R_IMM(12), 1
    R4_V_AND_B32_E32     59, R_IMM(31), 59
    R4_V_LSHLREV_B32_E32 59, R_IMM(2), 59           ; v59 = ((lane + 12) & 31) * 4

    R4_V_XOR_B32_E32     6, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_V_XOR_B32_E32     7, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1
    R4_V_LSHRREV_B32_E32 8, R_IMM(2), 1             ; v8 = lane >> 2 (0 or 4 for lane 0, 16)
    R4_V_AND_B32_E32     9, R_IMM(15), 1            ; v9 = lane & 15 (0 for lane 0, 16)

    %assign _c 0
    %rep 2
    R4_V_AND_B32_E32     10, 33, (16 + _c*8 + 0)
    %assign _k 1
    %rep 7
    R4_V_AND_B32_E32     11, 33, (16 + _c*8 + _k)
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    %assign _k _k + 1
    %endrep

    R4_DS_BPERMUTE_B32   11, 6, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_DS_BPERMUTE_B32   11, 7, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11

    R4_V_LSHRREV_B32_E32 12, R_IMM(23), 10
    R4_V_CMP_LT_U32_E32  R_IMM(2), 12
    R4_V_CNDMASK_B32_E32 12, R_VSRC(52), 12
    R4_V_SUB_NC_U32_E32  12, R_VSRC(12), 51
    R4_V_SUB_NC_U32_E32  13, 41, 12
    R4_V_LSHLREV_B32_E32 13, R_IMM(23), 13

    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _k 0
    %rep 8
    R4_V_MUL_F32_E32     44, R_VSRC(13), (16 + _c*8 + _k)
    R4_V_LSHRREV_B32_E32 46, R_IMM(28), 44
    R4_V_AND_B32_E32     46, R_IMM(8), 46
    R4_V_AND_B32_E32     44, 33, 44
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_V_CMP_LT_F32_E32  34, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 50
    R4_V_CMP_LT_F32_E32  35, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 51
    R4_V_CMP_LT_F32_E32  36, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 52
    R4_V_CMP_LT_F32_E32  37, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 53
    R4_V_CMP_LT_F32_E32  38, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 54
    R4_V_CMP_LT_F32_E32  39, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 55
    R4_V_CMP_LT_F32_E32  40, 44
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 56
    R4_V_OR_B32_E32      45, R_VSRC(46), 45
    %if _k > 0
    R4_V_LSHLREV_B32_E32 45, R_IMM(_k * 4), 45
    %endif
    R4_V_OR_B32_E32      14, R_VSRC(14), 45
    %assign _k _k + 1
    %endrep

    R4_GLOBAL_STORE_B32  3, 14, 8, (_c * 128)
%ifdef GFOLD
    R4_V_MOV_B32_E32     (60 + _c), R_VSRC(14)      ; keep the q4 dword for the tile row(s)
%endif

    ; Coalesce 4 scale bytes (lanes +0, +4, +8, +12) -> 1x B32 store on lanes 0 and 16!
    R4_DS_BPERMUTE_B32   45, 57, 12
    R4_DS_BPERMUTE_B32   46, 58, 12
    R4_DS_BPERMUTE_B32   47, 59, 12
    R4_S_WAIT_DSCNT      0
    R4_V_LSHLREV_B32_E32 45, R_IMM(8), 45
    R4_V_LSHLREV_B32_E32 46, R_IMM(16), 46
    R4_V_LSHLREV_B32_E32 47, R_IMM(24), 47
    R4_V_OR_B32_E32      12, R_VSRC(12), 45
    R4_V_OR_B32_E32      12, R_VSRC(12), 46
    R4_V_OR_B32_E32      12, R_VSRC(12), 47
%ifdef GFOLD
    R4_V_MOV_B32_E32     (62 + _c), R_VSRC(12)      ; keep the scale dword for the tile row(s)
%endif

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_GLOBAL_STORE_B32  8, 12, 10, (_c * 8)
    R4_S_MOV_B32         S_EXEC_LO, 28
    %assign _c _c + 1
    %endrep

%ifdef GFOLD
    ; ---- [GFOLD] acquire (if not done before the quant): flag read B, else the bounded poll; then the slot loads ----
    R4_S_CMP_EQ_U32      42, R_IMM(1)
    R4_S_CBRANCH_SCC1    .gf_have
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 38, 48
    R4_S_CMP_EQ_U32      38, 58
    R4_S_CBRANCH_SCC1    .gf_go
    R4_V_MOV_B32_E32     4, R_IMM(0)
    R4_S_MOV_B32_LIT     37, LAMP_SPIN_BOUND
.gf_spin:
    G1250_GLOBAL_LOAD_B32_DEV 6, 4, 56, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_READFIRSTLANE_B32 38, 6
    R4_S_CMP_EQ_U32      38, 58
    R4_S_CBRANCH_SCC1    .gf_go
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_NOP             15
    R4_S_SUB_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_EQ_U32      37, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gf_spin
    R4_S_MOV_B32         39, R_IMM(0)
    LAMP_DBG_TIMEOUT 105, 0x70, 24, 39, 2, 4
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.gf_go:
    GF_LOAD_SLOTS
.gf_have:
    ; ---- [GFOLD] tile rows: v48 lanes 0..7 = slot of k, v5 lanes 0..7 = padding count of that slot's tile ----
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_MOV_B32         46, S_VCC_LO               ; s46 = lanes 0, 16 (scale writers)
    R4_S_LSHL_B32        45, 24, R_IMM(8)           ; s45 = p * 256
    R4_S_LSHL_B32        44, 24, R_IMM(4)           ; s44 = p * 16
    R4_S_MOV_B32         41, R_IMM(0)               ; k
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     49, R_IMM(0)               ; padding q4
    R4_V_MOV_B32_LIT     4, 0x7F7F7F7F              ; padding scales
.gf_k:
    G1250_V_READLANE_B32_S 40, 48, 41               ; s40 = slot k
    R4_S_LSHR_B32        38, 40, R_IMM(31)
    R4_S_CBRANCH_SCC1    .gf_k_next                 ; -1: expert k is not local
    GF_ROW               40, 60, 61, 62, 63         ; the token row
    R4_S_AND_B32         38, 40, R_IMM(15)
    R4_S_CBRANCH_SCC1    .gf_k_next                 ; not slot 0 of its tile
    G1250_V_READLANE_B32_S 39, 5, 41                ; s39 = padding slots at the tail of this tile
    R4_S_SUB_CO_U32      38, R_IMM(16), 39          ; j = 16 - pad .. 15
.gf_pad:
    R4_S_CMP_LT_U32      38, R_IMM(16)
    R4_S_CBRANCH_SCC0    .gf_k_next
    R4_S_ADD_CO_U32      59, 40, 38                 ; slot + j
    GF_ROW               59, 49, 49, 4, 4
    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_BRANCH          .gf_pad
.gf_k_next:
    R4_S_ADD_CO_U32      41, 41, R_IMM(1)
    R4_S_CMP_LT_U32      41, R_IMM(8)
    R4_S_CBRANCH_SCC1    .gf_k
%endif

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.bf16_out:
    ; Drain inbox clear stores before reusing v[40:43]
    R4_S_WAIT_STORECNT   0
    R4_S_LSHL_B32        25, 2,  R_IMM(13)
    R4_S_LSHL_B32        26, 24, R_IMM(10)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    PACK_2F32_BF16 40, 16, 17
    PACK_2F32_BF16 41, 18, 19
    PACK_2F32_BF16 42, 20, 21
    PACK_2F32_BF16 43, 22, 23
    G1250_GLOBAL_STORE_B128 2, 40, 8, 0

    PACK_2F32_BF16 40, 24, 25
    PACK_2F32_BF16 41, 26, 27
    PACK_2F32_BF16 42, 28, 29
    PACK_2F32_BF16 43, 30, 31
    G1250_GLOBAL_STORE_B128 2, 40, 8, 512

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
