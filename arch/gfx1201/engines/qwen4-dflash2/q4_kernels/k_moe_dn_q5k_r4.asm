; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_dn_q5k_r4.asm - RDNA4 (gfx1201) R=4 MoE Down Q5_K (B=4)
; High-throughput B=4 kernel (K=512 = 2 super-blocks):
;   - R=4 rows/WG -> 512 WGs (8 WGs/CU across 64 CUs)
;   - 16 lanes/SB -> BOTH super-blocks (K=512) processed in ONE pass (0 sb_loop!)
;   - global_load_b128 for hdr, global_load_b64 for qh, qs, and x_q8
;   - x_q8 & topk_w preloaded ONCE per expert, reused across all 4 rows
;   - Double-buffered staggered s_wait_loadcnt 3 across rows R0, R1, R2, R3
;   - 64 VGPRs (16 waves/SIMD max occupancy, 0 LDS)
;
; Kernarg (64B) - identical ABI to k_moe_dn_q5k.asm:
;   +0x00: u64 out_f32      (ACT_MOE_OUT[4, 2048], stride 8192B/tok)
;   +0x08: u64 W_down_base
;   +0x10: u64 x_q8_1_base  (ACT_EXP_G_Q8[4, 8, 512], stride 5120B/tok, 640B/slot)
;   +0x18: u64 topk_w       (ACT_TOPK_W[4, 8], stride 32B/tok)
;   +0x20: u64 uniq_ids     (u32[32], terminated by 0xFFFFFFFF)
;   +0x28: u64 uniq_mask    (u32[32], 4-bit token mask)
;   +0x30: u64 uniq_slots   (u32[32], 4 packed 4-bit slot nibbles)
;   +0x38: u32 exp_stride   (bytes per expert)
; Launch: block_x = 32, grid_x = 512 * 32
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 64, 0, 0x80
times (256 - 64) db 0

; Compute 1 Q5_K row (K=512, 2 SBs in wave) from hdr(H..H+3), qh(QH..QH+1), qs(QS..QS+1)
; against preloaded x_q8: dx0=v12, sx0=v13, dx1=v14, sx1=v15, qx0=v16..17, qx1=v18..19
; Accumulates acc_v += s47(topk_w) * row_dot. Clobbers H..H+3 and v36..v41.
%macro Q5K_DN_R4_COMPUTE 4          ; H_vbase, QH_vbase, QS_vbase, acc_v
    ; 1. Unpack f16 d -> v36, dmin -> v37
    R4_V_CVT_F32_F16_E32 36, R_VSRC(%1)
    R4_V_LSHRREV_B32_E32 %1, R_IMM(16), %1
    R4_V_CVT_F32_F16_E32 37, R_VSRC(%1)

    ; 2. Unpack 6-bit scales & mins for g=0..3 (v8=g, v6=sh0, v7=sh1)
    R4_V_AND_B32_E32     38, 50, (%1 + 1)
    R4_V_AND_B32_E32     39, 51, (%1 + 3)
    R4_V_LSHRREV_B32_E32 %1, R_IMM(2), (%1 + 1)
    R4_V_AND_B32_E32     %1, 52, %1
    R4_V_OR_B32_E32      39, R_VSRC(39), %1
    R4_V_CMP_LE_U32_E32  R_IMM(2), 8
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(38), 39         ; H+0 = sc_word

    R4_V_AND_B32_E32     38, 50, (%1 + 2)
    R4_V_LSHRREV_B32_E32 39, R_IMM(4), (%1 + 3)
    R4_V_AND_B32_E32     39, 51, 39
    R4_V_LSHRREV_B32_E32 (%1 + 1), R_IMM(2), (%1 + 2)
    R4_V_AND_B32_E32     (%1 + 1), 52, (%1 + 1)
    R4_V_OR_B32_E32      39, R_VSRC(39), (%1 + 1)
    R4_V_CNDMASK_B32_E32 (%1 + 3), R_VSRC(38), 39   ; H+3 = m_word

    R4_V_BFE_U32         (%1 + 1), R_VSRC(%1), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         (%1 + 2), R_VSRC(%1 + 3), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         38, R_VSRC(%1), R_VSRC(7), R_IMM(8)
    R4_V_BFE_U32         39, R_VSRC(%1 + 3), R_VSRC(7), R_IMM(8)
    R4_V_CVT_F32_U32_E32 (%1 + 1), R_VSRC(%1 + 1)
    R4_V_CVT_F32_U32_E32 (%1 + 2), R_VSRC(%1 + 2)
    R4_V_CVT_F32_U32_E32 38, R_VSRC(38)
    R4_V_CVT_F32_U32_E32 39, R_VSRC(39)
    R4_V_MUL_F32_E32     (%1 + 1), R_VSRC(36), (%1 + 1) ; d * sc0
    R4_V_MUL_F32_E32     (%1 + 2), R_VSRC(37), (%1 + 2) ; dmin * m0
    R4_V_MUL_F32_E32     38, R_VSRC(36), 38         ; d * sc1
    R4_V_MUL_F32_E32     39, R_VSRC(37), 39         ; dmin * m1

    ; 3. Low 5-bit nibbles (2 dwords -> 8 elems) against qx0 (v16..v17)
    R4_V_AND_B32_E32     37, 51, (%3 + 0)
    R4_V_LSHRREV_B32_E32 40, R_VSRC(9), (%2 + 0)
    R4_V_AND_B32_E32     40, 54, 40
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 40
    R4_V_OR_B32_E32      37, R_VSRC(37), 40
    R4_V_DOT4_I32_I8     36, R_VSRC(16), R_VSRC(37), R_IMM(0)

    R4_V_AND_B32_E32     37, 51, (%3 + 1)
    R4_V_LSHRREV_B32_E32 40, R_VSRC(9), (%2 + 1)
    R4_V_AND_B32_E32     40, 54, 40
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 40
    R4_V_OR_B32_E32      37, R_VSRC(37), 40
    R4_V_DOT4_I32_I8     36, R_VSRC(17), R_VSRC(37), R_VSRC(36)

    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_MUL_F32_E32     37, R_VSRC(%1 + 1), 12     ; d * sc0 * dx0
    R4_V_MUL_F32_E32     41, R_VSRC(37), 36         ; v41 = row_dot
    R4_V_MUL_F32_E32     37, R_VSRC(%1 + 2), 13     ; dmin * m0 * sx0
    R4_V_FMAC_F32_E32    41, 53, 37                 ; -0.25 * dmin * m0 * sx0 (4 lanes/subblk)

    ; 4. High 5-bit nibbles (2 dwords -> 8 elems) against qx1 (v18..v19)
    R4_V_LSHRREV_B32_E32 37, R_IMM(4), (%3 + 0)
    R4_V_AND_B32_E32     37, 51, 37
    R4_V_LSHRREV_B32_E32 40, R_VSRC(10), (%2 + 0)
    R4_V_AND_B32_E32     40, 54, 40
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 40
    R4_V_OR_B32_E32      37, R_VSRC(37), 40
    R4_V_DOT4_I32_I8     36, R_VSRC(18), R_VSRC(37), R_IMM(0)

    R4_V_LSHRREV_B32_E32 37, R_IMM(4), (%3 + 1)
    R4_V_AND_B32_E32     37, 51, 37
    R4_V_LSHRREV_B32_E32 40, R_VSRC(10), (%2 + 1)
    R4_V_AND_B32_E32     40, 54, 40
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 40
    R4_V_OR_B32_E32      37, R_VSRC(37), 40
    R4_V_DOT4_I32_I8     36, R_VSRC(19), R_VSRC(37), R_VSRC(36)

    R4_V_CVT_F32_I32_E32 36, R_VSRC(36)
    R4_V_MUL_F32_E32     37, R_VSRC(38), 14         ; d * sc1 * dx1
    R4_V_FMAC_F32_E32    41, R_VSRC(37), 36
    R4_V_MUL_F32_E32     37, R_VSRC(39), 15         ; dmin * m1 * sx1
    R4_V_FMAC_F32_E32    41, 53, 37

    ; Accumulate weighted by topk_w (s47)
    R4_V_FMAC_F32_E32    %4, 47, 41
%endmacro

; Process 1 active token t (0..3) across ALL 4 rows R0..R3 (s[16:23])
%macro Q5K_DN_R4_TOK 1              ; tok_idx (0..3)
    R4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_t

    %if (%1) == 0
        R4_S_AND_B32     46, 37, R_IMM(7)
    %else
        R4_S_LSHR_B32    46, 37, R_IMM((%1) * 4)
        R4_S_AND_B32     46, 46, R_IMM(7)
    %endif
    ; Load topk_w[t, slot_t] -> s47
    R4_S_LSHL_B32        14, 46, R_IMM(2)
    R4_S_ADD_CO_U32      48, 10, 14
    R4_S_ADD_CO_CI_U32   49, 11, R_IMM(0)
    R4_S_LOAD_B32        47, 48, ((%1) * 32)

    ; x_ptr = x_base + t * 5120 + slot_t * 640
    R4_S_MOV_B32_LIT     14, 640
    R4_S_MUL_I32         14, 46, 14
    %if (%1) > 0
        R4_S_MOV_B32_LIT 46, ((%1) * 5120)
        R4_S_ADD_CO_U32  14, 14, 46
    %endif
    R4_S_ADD_CO_U32      48, 8, 14
    R4_S_ADD_CO_CI_U32   49, 9, R_IMM(0)

    ; Issue x_q8 loads + R0 + R1 simultaneously!
    R4_GLOBAL_LOAD_B64   12, 4, 48, 0               ; dx0, sx0
    R4_GLOBAL_LOAD_B64   16, 5, 48, 0               ; qx0[0..1]
    R4_GLOBAL_LOAD_B64   14, 4, 48, 40              ; dx1, sx1
    R4_GLOBAL_LOAD_B64   18, 5, 48, 40              ; qx1[0..1]

    R4_GLOBAL_LOAD_B128  20, 1, 16, 0               ; R0 hdr -> A
    R4_GLOBAL_LOAD_B64   24, 2, 16, 0               ; R0 qh  -> A
    R4_GLOBAL_LOAD_B64   26, 3, 16, 0               ; R0 qs  -> A
    R4_GLOBAL_LOAD_B128  28, 1, 18, 0               ; R1 hdr -> B
    R4_GLOBAL_LOAD_B64   32, 2, 18, 0               ; R1 qh  -> B
    R4_GLOBAL_LOAD_B64   34, 3, 18, 0               ; R1 qs  -> B
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    3                          ; topk_w + x_q8 + R0 ready!

    Q5K_DN_R4_COMPUTE    20, 24, 26, (48 + (%1) * 4 + 0)

    R4_GLOBAL_LOAD_B128  20, 1, 20, 0               ; R2 -> A
    R4_GLOBAL_LOAD_B64   24, 2, 20, 0
    R4_GLOBAL_LOAD_B64   26, 3, 20, 0
    R4_S_WAIT_LOADCNT    3                          ; R1 ready!

    Q5K_DN_R4_COMPUTE    28, 32, 34, (48 + (%1) * 4 + 1)

    R4_GLOBAL_LOAD_B128  28, 1, 22, 0               ; R3 -> B
    R4_GLOBAL_LOAD_B64   32, 2, 22, 0
    R4_GLOBAL_LOAD_B64   34, 3, 22, 0
    R4_S_WAIT_LOADCNT    3                          ; R2 ready!

    Q5K_DN_R4_COMPUTE    20, 24, 26, (48 + (%1) * 4 + 2)

    R4_S_WAIT_LOADCNT    0                          ; R3 ready!

    Q5K_DN_R4_COMPUTE    28, 32, 34, (48 + (%1) * 4 + 3)
%%skip_t:
%endmacro

    ; --- Prologue & Kernarg Load ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row_grp (0..511)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W_base, s[8:9]=x_base, s[10:11]=topk_w
    R4_S_LOAD_B256       28, 0, 32                  ; s[28:29]=u_ids, s[30:31]=u_mask, s[32:33]=u_slots, s34=exp_stride
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         40, 6                      ; save W_base in s[40:41]
    R4_S_MOV_B32         41, 7
    R4_S_LSHL_B32        42, 2, R_IMM(2)            ; s42 = row_base (0,4,..,2044)
    R4_S_MOV_B32_LIT     13, 352                    ; s13 = row_bytes (2 * 176)
    R4_S_MUL_I32         39, 42, 13                 ; s39 = row_base * 352

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 0xBE800000             ; -0.25f (4 lanes share 32-elem sub-block)
    R4_S_MOV_B32_LIT     54, 0x01010101

    ; Zero 16 accumulators (v48..v63: 4 tokens x 4 rows)
%assign _v 48
%rep 16
    R4_V_MOV_B32_E32     _v, R_IMM(0)
%assign _v (_v + 1)
%endrep

    ; Per-lane static offsets (16 lanes/SB -> 2 SBs = K=512 in 1 pass!)
    ;   sb = lane >> 4 (0..1), l = lane & 15 (0..15), g = l >> 2 (0..3), p = l & 3 (0..3)
    R4_V_LSHRREV_B32_E32 36, R_IMM(4), 0            ; sb (0..1)
    R4_V_AND_B32_E32     37, R_IMM(15), 0           ; l (0..15)
    R4_V_LSHRREV_B32_E32 8, R_IMM(2), 37            ; v8 = g (0..3)
    R4_V_AND_B32_E32     38, R_IMM(3), 37           ; p (0..3)

    ; v1 = v_w_hdr = sb * 176
    R4_S_MOV_B32_LIT     14, 176
    R4_V_MUL_LO_U32      1, R_VSRC(36), 14
    ; v2 = v_w_qh = v1 + 16 + p * 8
    R4_V_LSHLREV_B32_E32 39, R_IMM(3), 38
    R4_V_ADD_NC_U32_E32  2, R_IMM(16), 39
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2
    ; v3 = v_w_qs = v1 + 48 + l * 8
    R4_V_LSHLREV_B32_E32 39, R_IMM(3), 37
    R4_V_ADD_NC_U32_E32  3, R_IMM(48), 39
    R4_V_ADD_NC_U32_E32  3, R_VSRC(1), 3

    ; v4 = v_x_hdr0 = sb * 320 + g * 80
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      4, R_VSRC(36), 14
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      39, R_VSRC(8), 14
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 39
    ; v5 = v_x_q0 = v4 + 8 + p * 8
    R4_V_LSHLREV_B32_E32 39, R_IMM(3), 38
    R4_V_ADD_NC_U32_E32  5, R_IMM(8), 39
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 5

    ; v6 = sh0, v7 = sh1, v9 = 2*g, v10 = 2*g+1
    R4_V_AND_B32_E32     6, R_IMM(1), 8
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 6
    R4_V_ADD_NC_U32_E32  7, R_IMM(8), 6
    R4_V_LSHLREV_B32_E32 9, R_IMM(1), 8
    R4_V_ADD_NC_U32_E32  10, R_IMM(1), 9

    R4_S_MOV_B32         38, R_IMM(0)               ; u = 0..31

.u_loop:
    R4_S_LSHL_B32        14, 38, R_IMM(2)
    R4_S_ADD_CO_U32      48, 28, 14
    R4_S_ADD_CO_CI_U32   49, 29, R_IMM(0)
    R4_S_LOAD_B32        35, 48, 0                  ; s35 = uniq_ids[u]
    R4_S_ADD_CO_U32      48, 30, 14
    R4_S_ADD_CO_CI_U32   49, 31, R_IMM(0)
    R4_S_LOAD_B32        36, 48, 0                  ; s36 = uniq_mask[u]
    R4_S_ADD_CO_U32      48, 32, 14
    R4_S_ADD_CO_CI_U32   49, 33, R_IMM(0)
    R4_S_LOAD_B32        37, 48, 0                  ; s37 = uniq_slots[u]
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    ; Compute 4 row pointers R0..R3 in s[16:23]
    R4_S_MUL_I32         14, 35, 34
    R4_S_ADD_CO_U32      14, 14, 39
    R4_S_ADD_CO_U32      16, 40, 14                 ; R0
    R4_S_ADD_CO_CI_U32   17, 41, R_IMM(0)
    R4_S_ADD_CO_U32      18, 16, 13                 ; R1
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 13                 ; R2
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 13                 ; R3
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)

    Q5K_DN_R4_TOK        0
    Q5K_DN_R4_TOK        1
    Q5K_DN_R4_TOK        2
    Q5K_DN_R4_TOK        3

    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(32)
    R4_S_CBRANCH_SCC1    .u_loop

.done_u:
    ; Zero-LDS Wave32 DPP reduction across all 16 accumulators (v48..v63)
%assign _v 48
%rep 16
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     36, R_IMM(64)
%assign _i 0
%rep 16
    R4_DS_BPERMUTE_B32   (20 + _i), 36, (48 + _i)
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _i 0
%rep 16
    R4_V_ADD_F32_E32     (48 + _i), R_VSRC(48 + _i), (20 + _i)
%assign _i (_i + 1)
%endrep

    ; Lane 0 stores ACT_MOE_OUT[t=0..3, row_base + 0..3] (stride 8192B/tok)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 42, R_IMM(2)           ; row_base * 4
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)
%assign _t 0
%rep 4
    R4_GLOBAL_STORE_B32  37, (48 + _t * 4 + 0), 4, (_t * 8192 + 0)
    R4_GLOBAL_STORE_B32  37, (48 + _t * 4 + 1), 4, (_t * 8192 + 4)
    R4_GLOBAL_STORE_B32  37, (48 + _t * 4 + 2), 4, (_t * 8192 + 8)
    R4_GLOBAL_STORE_B32  37, (48 + _t * 4 + 3), 4, (_t * 8192 + 12)
%assign _t (_t + 1)
%endrep
    R4_S_ENDPGM
