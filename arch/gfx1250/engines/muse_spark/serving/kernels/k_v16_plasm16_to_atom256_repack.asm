; ============================================================================
; serving/kernels/k_v16_plasm16_to_atom256_repack.asm
; Single-Dispatch 16-Full-Layer GPU Repack:
;   Plasm 16-token OCP FP8 E4M3 + F32 per-(tok,head) scales
;     -> ATOM 256-token Head-Major T3b-i Preshuffled OCP FP8 E4M3 (unit scale 1.0)
;
; SPDX-License-Identifier: MIT
; Note: ATOM T3b-i 256-token KV page swizzle geometry adapted from AITER
;       (Copyright (C) 2024-2026, Advanced Micro Devices, Inc., MIT License).
;
; Zero-RMW Boundary Invariant:
;   Every 16-token Plasm page (t = 16*m .. 16*m+15) maps to a strictly disjoint:
;     - 16-byte-aligned K slice (4 d-quarters x 16 tokens x 16 B)
;     - 8-byte-aligned  V slice (both hv=0 [kk=0..7] and hv=1 [kk=0..7] complete)
;   Zero read-modify-write hazard with partial Radix hits or tail prefill
;
; Kernarg (64 B, 16B aligned):
; +0x00: u64 cb_kv_full_base       (Plasm 16-full-layer contiguous FP8 KV region base)
; +0x08: u64 cb_kv_scale_full_base (Plasm 16-full-layer contiguous FP8 KV scale region base)
; +0x10: u64 atom_kv_base          (ATOM 16-full-layer 256-tok FP8 KV pool base)
; +0x18: u64 bt_full_row           (const u32[max_pages_req] for this req_slot)
; +0x20: u64 atom_bt_row           (const u32[4160]          for this req_slot)
; +0x28: u32 hit_p16               (1..66560: number of 16-tok Plasm pages to repack)
; +0x2C: u32 atom_pool_pages       (total 256-tok pages per full layer in atom_kv_base)
; +0x30: u32 start_p16             (starting logical 16-tok page index, usually 0)
; +0x34: u32 kv_pool_pages         (Plasm FULL pool page capacity per plane, e.g. 827392)
; +0x38: u64 _pad1
;
; Launch: block_x = 256 (8 Wave32 waves: w=0..3 K heads, w=4..7 V heads),
;         grid_x  = hit_p16 * 16 * 256 (wg_id = p16_rel*16 + fl),
;         lds     = 0, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "muse_batch_consts.inc"
%include "../muse_consts.inc"

%if MS_FULL_ATTN_MASK != 0x2222222222222222
    %error "k_v16_plasm16_to_atom256_repack assumes MS_FULL_ATTN_MASK == 0x2222222222222222 ((il & 3) == 1)"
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
; Verified via llvm-mc --triple=amdgcn --mcpu=gfx1250 --show-encoding
%macro G1250_V_LSHL_OR_B32_IMM 4    ; vdst, vsrc0, shift_imm(0..31), vsrc2
    dd (0xD6560000 | ((%1) & 0xFF))
    dd ((((256 + (%4)) & 0x1FF) << 18) | (((128 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

GFX1250_KERNEL_DESC 256, 64, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         20, S_TTMP9                ; s20 = wg_id = p16_rel*16 + fl
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 21, 1                    ; s21 = wave_id (0..7)
    R4_V_AND_B32_E32     0, R_IMM(31), 0            ; v0 = lane (0..31)

    ; Load all 64 B of kernargs into s[4..19]
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=cb_kv_full, s[6:7]=cb_sc_full, s[8:9]=atom_kv, s[10:11]=bt_full_row
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=atom_bt_row, s14=hit_p16, s15=atom_pool_pages, s16=start_p16, s17=kv_pool_pages
    R4_S_WAIT_KMCNT      0

    ; Decompose wg_id -> fl = wg_id & 15 (0..15), p16_rel = wg_id >> 4
    R4_S_AND_B32         22, 20, R_IMM(15)          ; s22 = fl (0..15)
    R4_S_LSHR_B32        23, 20, R_IMM(4)           ; s23 = p16_rel
    R4_S_CMP_LT_U32      23, 14
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:
    R4_S_ADD_CO_U32      23, 23, 16                 ; s23 = p16 = p16_rel + start_p16

    ; Issue bt_full_row[p16] and atom_bt_row[p16 >> 4] loads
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

    ; Guard RADIX_NULL (0xFFFFFFFF) and FULL pool bounds (phys16 < kv_pool_pages)
    R4_S_CMP_LT_U32      26, 17                     ; phys16 < kv_pool_pages (also rejects 0xFFFFFFFF)
    R4_S_CBRANCH_SCC0    .early_exit
    R4_S_MOV_B32_LIT     28, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      27, 28
    R4_S_CBRANCH_SCC0    .pages_ok
.early_exit:
    R4_S_ENDPGM
.pages_ok:

    ; kv_h = w & 3 (0..3); is_v = w >> 2 (0=K, 1=V)
    R4_S_AND_B32         29, 21, R_IMM(3)           ; s29 = kv_h (0..3)
    R4_S_LSHR_B32        30, 21, R_IMM(2)           ; s30 = is_v (0 or 1)

    ; --- Compute global page index inside contiguous 16-FULL-layer region ---
    ; global_page = (2 * fl + is_v) * kv_pool_pages + phys16
    ; Bounded by 32 * 1,048,575 < 2^25 -> exact u32 with zero overflow
    R4_S_LSHL_B32        28, 22, R_IMM(1)           ; 2 * fl (0..30)
    R4_S_ADD_CO_U32      28, 28, 30                 ; 2 * fl + is_v (0..31)
    R4_S_MUL_I32         28, 28, 17                 ; * kv_pool_pages
    R4_S_ADD_CO_U32      28, 28, 26                 ; + phys16

    ; --- Compute Plasm source KV base: s[32:33] ---
    ; cb_kv_full_base + ((u64)global_page << RP_KV_PAGE_SH) + (kv_h << 6)
    R4_S_LSHL_B32        34, 28, R_IMM(RP_KV_PAGE_SH)
    R4_S_LSHR_B32        35, 28, R_IMM(32 - RP_KV_PAGE_SH)
    R4_S_LSHL_B32        36, 29, R_IMM(6)
    R4_S_ADD_CO_U32      34, 34, 36
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)
    R4_S_ADD_CO_U32      32, 4, 34
    R4_S_ADD_CO_CI_U32   33, 5, 35                  ; s[32:33] = src_kv (tok 0 of phys16, kv_h)

    ; --- Compute Plasm source scale base: s[34:35] ---
    ; cb_kv_scale_full_base + ((u64)global_page << RP_SC_PAGE_SH) + (kv_h << 6)
    R4_S_LSHL_B32        36, 28, R_IMM(RP_SC_PAGE_SH)
    R4_S_LSHR_B32        37, 28, R_IMM(32 - RP_SC_PAGE_SH)
    R4_S_LSHL_B32        38, 29, R_IMM(6)
    R4_S_ADD_CO_U32      36, 36, 38
    R4_S_ADD_CO_CI_U32   37, 37, R_IMM(0)
    R4_S_ADD_CO_U32      34, 6, 36
    R4_S_ADD_CO_CI_U32   35, 7, 37                  ; s[34:35] = src_sc (16 F32s contiguous)

    ; Issue all 16 F32 scale loads into s[48..63] immediately
    R4_S_LOAD_B256       48, 34, 0                  ; s[48..55] = scale[0..7]
    R4_S_LOAD_B256       56, 34, 32                 ; s[56..63] = scale[8..15]

    ; --- Compute ATOM destination base: s[40:41] ---
    ; page_idx_global = fl * atom_pool_pages + phys256 (u32, <= 16*32768 = 524288)
    R4_S_MUL_I32         36, 22, 15                 ; fl * atom_pool_pages
    R4_S_ADD_CO_U32      36, 36, 27                 ; + phys256
    ; byte_off = (u64)page_idx_global << 17 (128 KiB/page)
    R4_S_LSHL_B32        37, 36, R_IMM(17)          ; lo32
    R4_S_LSHR_B32        38, 36, R_IMM(15)          ; hi32
    R4_S_ADD_CO_U32      40, 8, 37
    R4_S_ADD_CO_CI_U32   41, 9, 38

    ; Add (is_v << 16) + (kv_h << 14) + (j << 12)
    ; where p16_in_256 = p16 & 15 (0..15): j = p16_in_256 >> 2 (0..3), ch = p16_in_256 & 3 (0..3)
    R4_S_LSHL_B32        36, 30, R_IMM(16)          ; is_v * 65536
    R4_S_LSHL_B32        37, 29, R_IMM(14)          ; kv_h * 16384
    R4_S_ADD_CO_U32      36, 36, 37
    R4_S_AND_B32         38, 23, R_IMM(15)          ; s38 = p16 & 15 (0..15)
    R4_S_LSHR_B32        39, 38, R_IMM(2)           ; j = (p16 & 15) >> 2 (0..3)
    R4_S_LSHL_B32        37, 39, R_IMM(12)          ; j * 4096
    R4_S_ADD_CO_U32      36, 36, 37
    R4_S_ADD_CO_U32      40, 40, 36
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_AND_B32         38, 38, R_IMM(3)           ; s38 = ch = tt = (p16 & 15) & 3 (0..3)

    ; Wait for all 16 F32 scales s[48..63]
    R4_S_WAIT_KMCNT      0

    ; Branch K waves (is_v == 0) vs V waves (is_v == 1)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC0    .repack_v

    ; ========================================================================
    ; K WAVES (w = 0..3): 16 tokens x 64 dims
    ;   dst_kv += tt * 1024; token lt (0..15) stored at offset lt * 16
    ;   Lanes 0..15 each load 4 FP8 bytes (d=4*l..4*l+3), scale, repack, store
    ; ========================================================================
    R4_S_LSHL_B32        36, 38, R_IMM(10)          ; tt * 1024
    R4_S_ADD_CO_U32      40, 40, 36
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)

    ; v1 = lane * 4 (src byte offset), v2 = ((lane >> 2) << 8) + ((lane & 3) << 2) (dst K swizzle)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(8), 2
    R4_V_AND_B32_E32     3, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3

    ; Restrict EXEC to lanes 0..15 for all 16 tokens (64 B/token)
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 42, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .k_done

    ; Burst-load all 16 tokens into v[8..23] behind ONE s_wait_loadcnt 0
    %assign _lt 0
    %rep 16
    R4_GLOBAL_LOAD_B32   (8 + _lt), 1, 32, (_lt * 256)
    %assign _lt _lt + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    ; Dequantize -> scale[lt] -> unit-scale OCP FP8 -> T3b-i K store
    %assign _lt 0
    %rep 16
    G1250_V_CVT_PK_F32_FP8_LO 4, (8 + _lt)          ; v4=f32(b0), v5=f32(b1)
    G1250_V_CVT_PK_F32_FP8_HI 6, (8 + _lt)          ; v6=f32(b2), v7=f32(b3)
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
    ;   dst_kv += c2 * 512 + (ch & 1) * 8
    ;   Lanes 0..31 each load 2 FP8 bytes (d0=2*l, d1=2*l+1), pack 8 consecutive
    ;   tokens (kk=0..7) into 64-bit words v[8:9] (d0) & v[10:11] (d1), store B64
    ; ========================================================================
.repack_v:
    R4_S_LSHR_B32        36, 38, R_IMM(1)           ; c2 = ch >> 1 (0..1)
    R4_S_LSHL_B32        36, 36, R_IMM(9)           ; c2 * 512
    R4_S_AND_B32         37, 38, R_IMM(1)           ; ch & 1
    R4_S_LSHL_B32        37, 37, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      36, 36, 37
    R4_S_ADD_CO_U32      40, 40, 36
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)

    ; v1 = lane * 2 (src byte offset for u16 load)
    ; v2 = ((lane >> 3) << 10) + ((lane & 7) << 5) (dst V swizzle for d0=2*l; d1=d0+1 is +16)
    R4_V_LSHLREV_B32_E32 1, R_IMM(1), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 2, R_IMM(10), 2
    R4_V_AND_B32_E32     3, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 3
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 3

    ; Burst-load all 16 tokens' u16 pairs into v[12..27] behind ONE s_wait_loadcnt 0
    %assign _lt 0
    %rep 16
    R4_GLOBAL_LOAD_U16   (12 + _lt), 1, 32, (_lt * 256)
    %assign _lt _lt + 1
    %endrep
    R4_S_WAIT_LOADCNT    0

    R4_S_MOV_B32_LIT     43, 0xFF                   ; low-byte mask
    R4_V_MOV_B32_E32     6,  R_IMM(0)               ; clear v6[31:16] before V_CVT_PK_FP8_F32_LO
    ; Process hv = 0 (lt = 0..7 -> dst offset +0 / +16) and hv = 1 (lt = 8..15 -> +256 / +272)
    %assign _hv 0
    %rep 2
    R4_V_MOV_B32_E32     8,  R_IMM(0)               ; d0 kk=0..3
    R4_V_MOV_B32_E32     9,  R_IMM(0)               ; d0 kk=4..7
    R4_V_MOV_B32_E32     10, R_IMM(0)               ; d1 kk=0..3
    R4_V_MOV_B32_E32     11, R_IMM(0)               ; d1 kk=4..7
    %assign _kk 0
    %rep 8
    %assign _lt (_hv * 8 + _kk)
    G1250_V_CVT_PK_F32_FP8_LO 4, (12 + _lt)         ; v4=f32(d0), v5=f32(d1)
    R4_V_MUL_F32_E32     4, (48 + _lt), 4
    R4_V_MUL_F32_E32     5, (48 + _lt), 5
    G1250_V_CVT_PK_FP8_F32_LO 6, 4, 5               ; lo8=fp8(d0), byte1=fp8(d1)
    R4_V_LSHRREV_B32_E32 7, R_IMM(8), 6             ; v7 lo8 = fp8(d1)
    R4_V_AND_B32_E32     7, 43, 7                   ; explicit mask v7 &= 0xFF (zero upper 24b)
    R4_V_AND_B32_E32     6, 43, 6                   ; explicit mask v6 &= 0xFF (zero upper 24b)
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
