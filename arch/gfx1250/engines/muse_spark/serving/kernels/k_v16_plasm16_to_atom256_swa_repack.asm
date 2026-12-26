; ============================================================================
; serving/kernels/k_v16_plasm16_to_atom256_swa_repack.asm
; Single-Dispatch 46-SWA-Layer GPU Repack (16-Page/Slot Injective Ring):
;   Plasm 16-token OCP FP8 E4M3 + F32 per-(tok,head) scales (bt_swa)
;     -> ATOM 256-token Head-Major T3b-i Preshuffled OCP FP8 E4M3 (unit scale 1.0)
;
; SPDX-License-Identifier: MIT
; Note: ATOM T3b-i 256-token KV page swizzle geometry adapted from AITER
;       (Copyright (C) 2024-2026, Advanced Micro Devices, Inc., MIT License).
;
; Zero-RMW Boundary & Ring-Injectivity Invariants:
;   - Every 16-token Plasm page maps to a strictly disjoint 16B-aligned K slice
;     and 8B-aligned V slice.
;   - count_p16 <= 128 (<= 2048 tokens) < 16 * 256 = 4096 tokens/slot ring,
;     so all repacked pages in [start_p16, start_p16 + count_p16) map to
;     strictly disjoint slots in the 16-page/slot ring (zero write-write race).
;
; Kernarg (64 B, 16B aligned):
; +0x00: u64 cb_kv_swa_base       (Plasm 46-SWA-layer contiguous FP8 KV region base)
; +0x08: u64 cb_kv_scale_swa_base (Plasm 46-SWA-layer contiguous FP8 KV scale region base)
; +0x10: u64 atom_swa_kv_base     (ATOM 46-SWA-layer 256-tok FP8 KV ring base)
; +0x18: u64 bt_swa_row           (const u32[66560] for this req_slot)
; +0x20: u64 atom_swa_bt_row      (const u32[4160]  for this req_slot: 16*slot+(j&15))
; +0x28: u32 count_p16            (1..128: number of 16-tok Plasm pages to repack)
; +0x2C: u32 swa_pool_pages       (1024 = 64 slots * 16 pages/slot)
; +0x30: u32 start_p16            (starting logical 16-tok page index: max(0, H-128))
; +0x34: u32 kv_pool_pages        (Plasm SWA pool page capacity per plane, e.g. 65536)
; +0x38: u64 _pad1
;
; Launch: block_x = 256 (8 Wave32 waves: w=0..3 K heads, w=4..7 V heads),
;         grid_x  = 62 * 128 * 256 (wg_id = il*128 + p_rel; skips il%4 == 1),
;         lds     = 0, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "muse_batch_consts.inc"
%include "../muse_consts.inc"

%if MS_FULL_ATTN_MASK != 0x2222222222222222
    %error "k_v16_plasm16_to_atom256_swa_repack assumes MS_FULL_ATTN_MASK == 0x2222222222222222 ((il & 3) == 1)"
%endif

%ifdef MS_SPX_TP4
%define RP_KV_PAGE_SH    12                         ; 4096 B/page (16 toks * 4 KV heads * 64 * 1B)
%define RP_SC_PAGE_SH    8                          ;  256 B/page (16 toks * 4 KV heads * 4B)
%else
%define RP_KV_PAGE_SH    11                         ; 2048 B/page (16 toks * 2 KV heads * 64 * 1B)
%define RP_SC_PAGE_SH    7                          ;  128 B/page (16 toks * 2 KV heads * 4B)
%endif

; v_cvt_pk_f32_fp8_e32 v[dst:dst+1], vsrc (bytes 0 & 1 -> F32 pair)
%macro G1250_V_CVT_PK_F32_FP8_LO 2
    dd (0x7E00DD00 | (((%1) & 0xFF) << 17) | ((%2) & 0xFF))
%endmacro

; v_cvt_pk_f32_fp8_e64 v[dst:dst+1], vsrc op_sel:[1,0] (bytes 2 & 3 -> F32 pair)
%macro G1250_V_CVT_PK_F32_FP8_HI 2
    dd (0xD5EE0800 | ((%1) & 0xFF))
    dd (0x02010100 | ((%2) & 0xFF))
%endmacro

; v_cvt_pk_fp8_f32 vdst, vsrc0, vsrc1 (lo16 = {fp8(src0), fp8(src1)})
%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; v_cvt_pk_fp8_f32 vdst, vsrc0, vsrc1 op_sel:[0,0,1] (hi16 = {fp8(src0), fp8(src1)})
%macro G1250_V_CVT_PK_FP8_F32_HI 3
    dd (0xD7694000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

; global_store_b64 vaddr, v[data:data+1], s[saddr:saddr+1] offset:imm
%macro G1250_GLOBAL_STORE_B64 4
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; v_lshl_or_b32 vdst, vsrc0, imm_shift, vsrc2 (VOP3 op=0x256 -> 0xD656)
%macro G1250_V_LSHL_OR_B32_IMM 4
    dd (0xD6560000 | ((%1) & 0xFF))
    dd ((((256 + (%4)) & 0x1FF) << 18) | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         20, S_TTMP9                ; s20 = wg_id = il*128 + p_rel
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 21, 1                    ; s21 = wave_id (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane (0..31)

    ; Load all 64 B of kernargs into s[4..19]
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=cb_kv_swa, s[6:7]=cb_sc_swa, s[8:9]=atom_swa_kv, s[10:11]=bt_swa_row
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=atom_swa_bt_row, s14=count_p16, s15=swa_pool_pages, s16=start_p16, s17=kv_pool_pages
    R4_S_WAIT_KMCNT      0

    ; Decompose wg_id -> il = wg_id >> 7 (0..61), p_rel = wg_id & 127 (0..127)
    R4_S_LSHR_B32        28, 20, R_IMM(7)           ; s28 = il (0..61)
    R4_S_MOV_B32_LIT     24, 127
    R4_S_AND_B32         23, 20, 24                 ; s23 = p_rel (0..127)

    ; Bounds check: il < 62 && p_rel < count_p16
    R4_S_CMP_LT_U32      28, R_IMM(62)
    R4_S_CBRANCH_SCC0    .early_exit
    R4_S_CMP_LT_U32      23, 14
    R4_S_CBRANCH_SCC0    .early_exit

    ; Skip the 16 full-attention layers (il % 4 == 1: layers 1, 5, 9, ..., 61)
    R4_S_AND_B32         22, 28, R_IMM(3)
    R4_S_CMP_EQ_U32      22, R_IMM(1)
    R4_S_CBRANCH_SCC1    .early_exit

    ; Dense SWA layer ordinal: s22 = il - ((il + 2) >> 2) in [0..45]
    R4_S_ADD_CO_U32      22, 28, R_IMM(2)
    R4_S_LSHR_B32        22, 22, R_IMM(2)
    R4_S_SUB_CO_U32      22, 28, 22                 ; s22 = sl (0..45)

    ; Logical 16-token page p16 = start_p16 + p_rel
    R4_S_ADD_CO_U32      23, 23, 16                 ; s23 = p16

    ; Issue bt_swa_row[p16] and atom_swa_bt_row[p16 >> 4] loads
    R4_S_LSHL_B32        24, 23, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 24
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LOAD_B32        26, 10, 0                  ; s26 = phys16

    R4_S_LSHR_B32        25, 23, R_IMM(4)           ; logical_page_256 = p16 >> 4
    R4_S_LSHL_B32        25, 25, R_IMM(2)
    R4_S_ADD_CO_U32      12, 12, 25
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        27, 12, 0                  ; s27 = phys256
    R4_S_WAIT_KMCNT      0

    ; Guard RADIX_NULL (0xFFFFFFFF) and pool bounds (phys16 < kv_pool_pages && phys256 < swa_pool_pages)
    R4_S_CMP_LT_U32      26, 17                     ; phys16 < kv_pool_pages (also rejects 0xFFFFFFFF)
    R4_S_CBRANCH_SCC0    .early_exit
    R4_S_CMP_LT_U32      27, 15                     ; phys256 < swa_pool_pages (also rejects 0xFFFFFFFF)
    R4_S_CBRANCH_SCC1    .pages_ok
.early_exit:
    R4_S_ENDPGM
.pages_ok:

    ; kv_h = w & 3 (0..3); is_v = w >> 2 (0=K, 1=V)
    R4_S_AND_B32         29, 21, R_IMM(3)           ; s29 = kv_h (0..3)
    R4_S_LSHR_B32        30, 21, R_IMM(2)           ; s30 = is_v (0 or 1)

    ; --- Compute global page index inside contiguous 46-SWA-layer region ---
    ; global_page = (2 * sl + is_v) * kv_pool_pages + phys16
    ; Bounded by 92 * 1,048,575 < 2^27 -> exact u32 with zero overflow
    R4_S_LSHL_B32        28, 22, R_IMM(1)           ; 2 * sl (0..90)
    R4_S_ADD_CO_U32      28, 28, 30                 ; 2 * sl + is_v (0..91)
    R4_S_MUL_I32         28, 28, 17                 ; * kv_pool_pages
    R4_S_ADD_CO_U32      28, 28, 26                 ; + phys16

    ; --- Compute Plasm source KV base: s[32:33] ---
    ; cb_kv_swa_base + ((u64)global_page << RP_KV_PAGE_SH) + (kv_h << 6)
    R4_S_LSHL_B32        34, 28, R_IMM(RP_KV_PAGE_SH)
    R4_S_LSHR_B32        35, 28, R_IMM(32 - RP_KV_PAGE_SH)
    R4_S_LSHL_B32        36, 29, R_IMM(6)
    R4_S_ADD_CO_U32      34, 34, 36
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      32, 4, 34
    R4_S_ADD_CO_CI_U32   33, 5, 35                  ; s[32:33] = src_kv

    ; --- Compute Plasm source scale base: s[34:35] ---
    ; cb_kv_scale_swa_base + ((u64)global_page << RP_SC_PAGE_SH) + (kv_h << 6)
    R4_S_LSHL_B32        36, 28, R_IMM(RP_SC_PAGE_SH)
    R4_S_LSHR_B32        37, 28, R_IMM(32 - RP_SC_PAGE_SH)
    R4_S_LSHL_B32        38, 29, R_IMM(6)
    R4_S_ADD_CO_U32      36, 36, 38
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_ADD_CO_U32      34, 6, 36
    R4_S_ADD_CO_CI_U32   35, 7, 37                  ; s[34:35] = src_sc

    ; Issue all 16 F32 scale loads into s[48..63] immediately
    R4_S_LOAD_B256       48, 34, 0
    R4_S_LOAD_B256       56, 34, 32

    ; --- Compute ATOM SWA destination base: s[40:41] ---
    ; page_idx_global = sl * swa_pool_pages + phys256 (<= 46 * 1024 = 47104)
    R4_S_MUL_I32         36, 22, 15                 ; sl * 1024
    R4_S_ADD_CO_U32      36, 36, 27                 ; + phys256
    R4_S_LSHL_B32        37, 36, R_IMM(17)          ; lo32
    R4_S_LSHR_B32        38, 36, R_IMM(15)          ; hi32
    R4_S_ADD_CO_U32      40, 8, 37
    R4_S_ADD_CO_CI_U32   41, 9, 38

    ; Add (is_v << 16) + (kv_h << 14) + (j << 12)
    R4_S_LSHL_B32        36, 30, R_IMM(16)          ; is_v * 65536
    R4_S_LSHL_B32        37, 29, R_IMM(14)          ; kv_h * 16384
    R4_S_ADD_CO_U32      36, 36, 37
    R4_S_AND_B32         38, 23, R_IMM(15)          ; s38 = p16 & 15
    R4_S_LSHR_B32        39, 38, R_IMM(2)           ; j = (p16 & 15) >> 2
    R4_S_LSHL_B32        37, 39, R_IMM(12)          ; j * 4096
    R4_S_ADD_CO_U32      36, 36, 37
    R4_S_ADD_CO_U32      40, 40, 36
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_AND_B32         38, 38, R_IMM(3)           ; s38 = ch = tt = p16 & 3

    ; Wait for all 16 F32 scales s[48..63]
    R4_S_WAIT_KMCNT      0

    ; Branch K waves (is_v == 0) vs V waves (is_v == 1)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .repack_v

    ; ========================================================================
    ; K WAVES (w = 0..3): 16 tokens x 64 dims
    ; ========================================================================
    R4_S_LSHL_B32        36, 38, R_IMM(10)          ; tt * 1024
    R4_S_ADD_CO_U32      40, 40, 36
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), 2
    R4_V_AND_B32_E32     3, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 42, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .k_done

    %assign _lt 0
    %rep 16
    R4_GLOBAL_LOAD_B32   (8 + _lt), 1, 32, (_lt * 256)
    %assign _lt _lt + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    %assign _lt 0
    %rep 16
    G1250_V_CVT_PK_F32_FP8_LO 4, (8 + _lt)
    G1250_V_CVT_PK_F32_FP8_HI 6, (8 + _lt)
    R4_V_MUL_F32_E32     4, (48 + _lt), 4
    R4_V_MUL_F32_E32     5, (48 + _lt), 5
    R4_V_MUL_F32_E32     6, (48 + _lt), 6
    R4_V_MUL_F32_E32     7, (48 + _lt), 7
    G1250_V_CVT_PK_FP8_F32_LO 3, 4, 5
    G1250_V_CVT_PK_FP8_F32_HI 3, 6, 7
    R4_GLOBAL_STORE_B32  2, 3, 40, (_lt * 16)
    %assign _lt _lt + 1
    %endrep

.k_done:
    R4_S_MOV_B32         S_EXEC_LO, 42
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ========================================================================
    ; V WAVES (w = 4..7): 16 tokens x 64 dims -> 4 coalesced GLOBAL_STORE_B64
    ; ========================================================================
.repack_v:
    R4_S_LSHR_B32        36, 38, R_IMM(1)           ; c2 = ch >> 1
    R4_S_LSHL_B32        36, 36, R_IMM(9)           ; c2 * 512
    R4_S_AND_B32         37, 38, R_IMM(1)           ; ch & 1
    R4_S_LSHL_B32        37, 37, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      36, 36, 37
    R4_S_ADD_CO_U32      40, 40, 36
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(1), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(10), 2
    R4_V_AND_B32_E32     3, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3

    %assign _lt 0
    %rep 16
    R4_GLOBAL_LOAD_U16   (12 + _lt), 1, 32, (_lt * 256)
    %assign _lt _lt + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32_LIT     43, 0xFF
    R4_V_MOV_B32_E32     6,  R_IMM(0)               ; clear v6[31:16] before V_CVT_PK_FP8_F32_LO
    %assign _hv 0
    %rep 2
    R4_V_MOV_B32_E32     8,  R_IMM(0)
    R4_V_MOV_B32_E32     9,  R_IMM(0)
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    %assign _kk 0
    %rep 8
    %assign _lt (_hv * 8 + _kk)
    G1250_V_CVT_PK_F32_FP8_LO 4, (12 + _lt)
    R4_V_MUL_F32_E32     4, (48 + _lt), 4
    R4_V_MUL_F32_E32     5, (48 + _lt), 5
    G1250_V_CVT_PK_FP8_F32_LO 6, 4, 5
    R4_V_LSHRREV_B32_E32 7, R_IMM(8), 6
    R4_V_AND_B32_E32     7, 43, 7
    R4_V_AND_B32_E32     6, 43, 6
    %if _kk < 4
    G1250_V_LSHL_OR_B32_IMM 8,  6, (_kk * 8), 8
    G1250_V_LSHL_OR_B32_IMM 10, 7, (_kk * 8), 10
    %else
    G1250_V_LSHL_OR_B32_IMM 9,  6, ((_kk - 4) * 8), 9
    G1250_V_LSHL_OR_B32_IMM 11, 7, ((_kk - 4) * 8), 11
    %endif
    %assign _kk _kk + 1
    %endrep
    G1250_GLOBAL_STORE_B64 2, 8,  40, (_hv * 256)
    G1250_GLOBAL_STORE_B64 2, 10, 40, (_hv * 256 + 16)
    %assign _hv _hv + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
