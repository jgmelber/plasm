; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_embed_q4k.asm
; Pure-NASM GPU Q4_K Token Embedding Dequant + Optional Weightless RMSNorm
;
; Replaces scalar x86 CPU muse_embed_tokens (255 ms @ 16K -> < 1 ms GPU!).
; Auto-translates cleanly to gfx1151 (uses only standard RDNA4 ISA + bpermute).
;
; Geometry:
;   - 1 WG per token (grid_x = B * 256, block_x = 256 = 8 Wave32s/WG)
;   - D_MODEL = 6656 = 26 Q4_K superblocks x 256 elements
;   - Wave w (0..7) == Q4_K sub-block j (0..7)!
;       * grp   = w >> 1 (0..3) -> qs[grp*32 .. grp*32+31]
;       * is_hi = w &  1 (0=lo nibble, 1=hi nibble)
;       * lane  = tid & 31 (0..31)
;
; Kernarg (32B):
;   +0x00: u64 dst_f32       (float[B, 6656], stride 26624 B)
;   +0x08: u64 tok_embd_q4k  (Q4_K[202048, 26], row stride 3744 B in VRAM)
;   +0x10: u64 tok_ids_u32   (u32[B] in g_arena + ARENA_TOK_IDS)
;   +0x18: u32 do_norm       (1 => weightless RMSNorm eps=1e-5; 0 => raw F32)
;   +0x1C: u32 pad
; Launch: block_x = 256, grid_x = B * 256, lds_bytes = 26656
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 32, 26656, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tok (0..B-1)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=dst, s[6:7]=embd, s[8:9]=ids, s10=do_norm
    R4_S_WAIT_KMCNT      0

    ; Load tok_id = tok_ids_u32[tok] -> s12 (clamp >= 202048 -> 0)
    R4_S_LSHL_B32        12, 2, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 12
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        12, 8, 0
    R4_S_WAIT_KMCNT      0
    R4_S_MOV_B32_LIT     13, 202048
    R4_S_CMP_LT_U32      12, 13
    R4_S_CBRANCH_SCC1    .id_ok
    R4_S_MOV_B32         12, R_IMM(0)
.id_ok:

    ; row_ptr (s[6:7]) += tok_id * 3744 (max 202047*3744 = 756,463,968 < 2^30)
    R4_S_MOV_B32_LIT     13, 3744
    R4_S_MUL_I32         12, 12, 13
    R4_S_ADD_CO_U32      6, 6, 12
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; dst_ptr (s[4:5]) += tok * 26624
    R4_S_MOV_B32_LIT     13, 26624
    R4_S_MUL_I32         12, 2, 13
    R4_S_ADD_CO_U32      4, 4, 12
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Per-lane geometry: wave_id = tid >> 5 (0..7), lane = tid & 31
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0             ; v1 = wave_id (0..7 = sub-block j!)
    R4_V_AND_B32_E32     2, R_IMM(31), 0            ; v2 = lane (0..31)
    R4_V_READFIRSTLANE_B32 14, 1                    ; s14 = wave_id (0..7, uniform!)

    ; v3 = qs_voff = 16 + (wave_id >> 1)*32 + (lane & ~3) (4B-aligned coalesced load!)
    R4_S_LSHR_B32        15, 14, R_IMM(1)           ; grp (0..3)
    R4_S_LSHL_B32        15, 15, R_IMM(5)           ; grp * 32
    R4_S_ADD_CO_U32      15, 15, R_IMM(16)          ; 16 + grp * 32
    R4_S_MOV_B32_LIT     24, 0xFFFFFFFC
    R4_V_AND_B32_E32     3, 24, 2                   ; lane & ~3
    R4_V_ADD_NC_U32_E32  3, 15, 3                   ; v3 = qs_voff!

    ; v4 = bit_shift = (lane & 3)*8 + (wave_id & 1)*4 (0,4,8,12,16,20,24,28)
    R4_V_AND_B32_E32     4, R_IMM(3), 2
    R4_V_LSHLREV_B32_E32 4, R_IMM(3), 4
    R4_S_AND_B32         15, 14, R_IMM(1)           ; is_hi (0 or 1)
    R4_S_LSHL_B32        15, 15, R_IMM(2)           ; is_hi * 4
    R4_V_ADD_NC_U32_E32  4, 15, 4                   ; v4 = bit_shift!

    ; s15 = byte_shift_sm = (wave_id & 3) * 8 (0, 8, 16, 24)
    R4_S_AND_B32         15, 14, R_IMM(3)
    R4_S_LSHL_B32        15, 15, R_IMM(3)

    ; v5 = running LDS/dst byte offset = tid * 4 (advances by +1024 per sb)
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    R4_V_MOV_B32_E32     6, R_IMM(0)                ; v6 = sum of squares (ss)

    R4_S_MOV_B32_LIT     25, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     26, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     27, 0x30303030
    R4_S_MOV_B32_LIT     28, 144
    R4_S_MOV_B32_LIT     29, 1024
    R4_S_MOV_B32         13, R_IMM(0)               ; s13 = sb (0..25)

.sb_lp:
    ; Load 16B Q4_K header into s[16..19] + 4B qs word into v8
    R4_S_LOAD_B128       16, 6, 0
    R4_GLOBAL_LOAD_B32   8, 3, 6, 0
    R4_S_WAIT_KMCNT      0

    ; Unpack d (v9) and dmin (v10) from s16
    R4_V_CVT_F32_F16_E32 9, 16
    R4_S_LSHR_B32        20, 16, R_IMM(16)
    R4_V_CVT_F32_F16_E32 10, 20

    ; Unpack 6-bit (sc, m) for wave_id (s14 = 0..7) from s[17..19] -> s20=sc, s21=m
    R4_S_CMP_LT_U32      14, R_IMM(4)
    R4_S_CBRANCH_SCC0    .sm_hi
    R4_S_AND_B32         20, 17, 25                 ; sc03
    R4_S_AND_B32         21, 18, 25                 ; m03
    R4_S_BRANCH          .sm_ext
.sm_hi:
    R4_S_AND_B32         20, 19, 26                 ; lo4 of sc47
    R4_S_LSHR_B32        22, 17, R_IMM(2)
    R4_S_AND_B32         22, 22, 27                 ; hi2 of sc47
    R4_S_OR_B32          20, 20, 22
    R4_S_LSHR_B32        21, 19, R_IMM(4)
    R4_S_AND_B32         21, 21, 26                 ; lo4 of m47
    R4_S_LSHR_B32        22, 18, R_IMM(2)
    R4_S_AND_B32         22, 22, 27                 ; hi2 of m47
    R4_S_OR_B32          21, 21, 22
.sm_ext:
    R4_S_LSHR_B32        20, 20, 15
    R4_S_AND_B32         20, 20, R_IMM(63)          ; s20 = sc (0..63)
    R4_S_LSHR_B32        21, 21, 15
    R4_S_AND_B32         21, 21, R_IMM(63)          ; s21 = m  (0..63)

    ; dsc = d * float(sc) -> v9; dm = dmin * float(m) -> v10
    R4_V_CVT_F32_U32_E32 11, 20
    R4_V_MUL_F32_E32     9, R_VSRC(9), 11
    R4_V_CVT_F32_U32_E32 11, 21
    R4_V_MUL_F32_E32     10, R_VSRC(10), 11

    ; Wait for qs word, extract 4-bit nibble -> val = float(q)*dsc - dm -> v11
    R4_S_WAIT_LOADCNT    0
    R4_V_BFE_U32         11, R_VSRC(8), R_VSRC(4), R_IMM(4)
    R4_V_CVT_F32_U32_E32 11, R_VSRC(11)
    R4_V_MUL_F32_E32     11, R_VSRC(11), 9
    R4_V_SUB_F32_E32     11, R_VSRC(11), 10

    R4_S_CMP_EQ_U32      10, R_IMM(0)
    R4_S_CBRANCH_SCC1    .raw_st
    R4_DS_STORE_B32      5, 11, 0                   ; store raw float into LDS[sb*1024 + tid*4]
    R4_V_FMAC_F32_E32    6, R_VSRC(11), 11          ; ss += val * val
    R4_S_BRANCH          .sb_next
.raw_st:
    R4_GLOBAL_STORE_B32  5, 11, 4, 0

.sb_next:
    R4_S_ADD_CO_U32      6, 6, 28                   ; row_ptr += 144
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_V_ADD_NC_U32_E32  5, 29, 5                   ; v5 += 1024
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_CMP_LT_U32      13, R_IMM(26)
    R4_S_CBRANCH_SCC1    .sb_lp

    ; Raw embed (do_norm == 0): done!
    R4_S_CMP_EQ_U32      10, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    ; Weightless RMSNorm: reduce ss across 8 waves via LDS[26624..26652]
    R4_WAVE32_SUM_F32    6, 11
    R4_V_LSHLREV_B32_E32 11, R_IMM(2), 1            ; wave_id * 4
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; lane == 0
    R4_S_AND_SAVEEXEC_B32 18, S_VCC_LO
    R4_DS_STORE_B32      11, 6, 26624
    R4_S_MOV_B32         S_EXEC_LO, 18
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    R4_V_MOV_B32_E32     12, R_IMM(0)
    R4_DS_LOAD_B32       6,  12, 26624
    R4_DS_LOAD_B32       7,  12, 26628
    R4_DS_LOAD_B32       8,  12, 26632
    R4_DS_LOAD_B32       9,  12, 26636
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7
    R4_V_ADD_F32_E32     8, R_VSRC(8), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 8
    R4_DS_LOAD_B32       7,  12, 26640
    R4_DS_LOAD_B32       8,  12, 26644
    R4_DS_LOAD_B32       9,  12, 26648
    R4_DS_LOAD_B32       10, 12, 26652
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     7, R_VSRC(7), 8
    R4_V_ADD_F32_E32     9, R_VSRC(9), 10
    R4_V_ADD_F32_E32     7, R_VSRC(7), 9
    R4_V_ADD_F32_E32     6, R_VSRC(6), 7            ; v6 = total ss

    ; rstd = rsq(ss * (1/6656) + 1e-5) -> v6
    R4_V_MUL_F32_LIT     6, 0x391D89D9, 6           ; ss / 6656.0f
    R4_S_MOV_B32_LIT     20, 0x3727C5AC             ; 1e-5f
    R4_V_ADD_F32_E32     6, 20, 6
    R4_V_RSQ_F32_E32     6, R_VSRC(6)               ; v6 = rstd!

    ; Scale LDS[0..26620] by rstd and write coalesced F32 to dst_ptr
    R4_V_LSHLREV_B32_E32 5, R_IMM(2), 0
    R4_S_MOV_B32         13, R_IMM(0)
.norm_lp:
    R4_DS_LOAD_B32       11, 5, 0
    R4_S_WAIT_DSCNT      0
    R4_V_MUL_F32_E32     11, R_VSRC(11), 6
    R4_GLOBAL_STORE_B32  5, 11, 4, 0
    R4_V_ADD_NC_U32_E32  5, 29, 5
    R4_S_ADD_CO_U32      13, 13, R_IMM(1)
    R4_S_CMP_LT_U32      13, R_IMM(26)
    R4_S_CBRANCH_SCC1    .norm_lp

.done:
    R4_S_ENDPGM
