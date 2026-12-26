; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_dn_q5k_b128.asm - RDNA4 (gfx1201) Zero-K-Loop MoE Down Q5_K
; 16 lanes/SB x 2 SBs = ALL K=512 elements in parallel (ZERO K-loop!).
; Uses global_load_b128 (header) + global_load_b64 (qs, qh, x_q8), 44 VGPRs (<= 48).
; Same 64-byte kernarg ABI as k_moe_dn_q5k.asm (B=4).
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 44, 0, 0x80
times (256 - 64) db 0

; Process active token t (0..3) against pre-unpacked Q5_K weights:
;   v16..v19 = (d*sc0, dmin*m0, d*sc1, dmin*m1)
;   v24..v25 = q_lo[0..1], v26..v27 = q_hi[0..1]
%macro Q5K_DN_B128_TOK 1            ; tok_idx (0..3)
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

    R4_GLOBAL_LOAD_B64   28, 4, 48, 0               ; dx0, sx0
    R4_GLOBAL_LOAD_B64   36, 5, 48, 0               ; qx0[0..1]
    R4_GLOBAL_LOAD_B64   30, 4, 48, 40              ; dx1, sx1
    R4_GLOBAL_LOAD_B64   38, 5, 48, 40              ; qx1[0..1]
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    ; Low-nibble 8-elem dot (2x DOT4)
    R4_V_DOT4_I32_I8     40, R_VSRC(36), R_VSRC(24), R_IMM(0)
    R4_V_DOT4_I32_I8     40, R_VSRC(37), R_VSRC(25), R_VSRC(40)
    R4_V_CVT_F32_I32_E32 40, R_VSRC(40)
    R4_V_MUL_F32_E32     41, R_VSRC(16), 28         ; d*sc0 * dx0
    R4_V_MUL_F32_E32     42, R_VSRC(41), 40         ; sb_dot = d*sc0*dx0*dot_lo
    R4_V_MUL_F32_E32     41, R_VSRC(17), 29         ; dmin*m0 * sx0
    R4_V_FMAC_F32_E32    42, 53, 41                 ; - 0.25 * dmin*m0*sx0 (4 lanes/sub-blk)

    ; High-nibble 8-elem dot (2x DOT4)
    R4_V_DOT4_I32_I8     40, R_VSRC(38), R_VSRC(26), R_IMM(0)
    R4_V_DOT4_I32_I8     40, R_VSRC(39), R_VSRC(27), R_VSRC(40)
    R4_V_CVT_F32_I32_E32 40, R_VSRC(40)
    R4_V_MUL_F32_E32     41, R_VSRC(18), 30         ; d*sc1 * dx1
    R4_V_FMAC_F32_E32    42, R_VSRC(41), 40
    R4_V_MUL_F32_E32     41, R_VSRC(19), 31         ; dmin*m1 * sx1
    R4_V_FMAC_F32_E32    42, 53, 41

    R4_V_FMAC_F32_E32    (32 + %1), 47, 42          ; acc[t] += topk_w * sb_dot
%%skip_t:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..2047)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W_base, s[8:9]=x_base, s[10:11]=topk_w
    R4_S_LOAD_B256       28, 0, 32                  ; s[28:29]=u_ids, s[30:31]=u_mask, s[32:33]=u_slots, s34=exp_stride
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         40, 6                      ; W_base
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32_LIT     17, 352                    ; 2 * 176 bytes per row
    R4_S_MUL_I32         39, 2, 17                  ; s39 = row * 352

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 0xBE800000             ; -0.25f (4 lanes per 32-elem sub-block!)
    R4_S_MOV_B32_LIT     54, 0x01010101

    ; Zero 4 token accumulators (v32..v35)
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_V_MOV_B32_E32     34, R_IMM(0)
    R4_V_MOV_B32_E32     35, R_IMM(0)

    ; Lane mapping: sb = lane>>4 (0..1), sub = lane&15 (0..15), g = sub>>2 (0..3), q = sub&3 (0..3)
    R4_V_LSHRREV_B32_E32 40, R_IMM(4), 0            ; sb (0..1)
    R4_V_AND_B32_E32     41, R_IMM(15), 0           ; sub (0..15)
    R4_V_LSHRREV_B32_E32 8, R_IMM(2), 41            ; v8 = g (0..3)
    R4_V_AND_B32_E32     42, R_IMM(3), 41           ; q (0..3)

    R4_S_MOV_B32_LIT     14, 176
    R4_V_MUL_LO_U32      1, R_VSRC(40), 14          ; v1 = sb * 176 (header b128 off)
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 41           ; sub * 8
    R4_V_ADD_NC_U32_E32  2, R_IMM(48), 43
    R4_V_ADD_NC_U32_E32  2, R_VSRC(1), 2            ; v2 = sb*176 + 48 + sub*8 (qs b64 off)
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 42           ; q * 8
    R4_V_ADD_NC_U32_E32  3, R_IMM(16), 43
    R4_V_ADD_NC_U32_E32  3, R_VSRC(1), 3            ; v3 = sb*176 + 16 + q*8 (qh b64 off)

    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      4, R_VSRC(40), 14          ; sb * 320
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      43, R_VSRC(8), 14          ; g * 80
    R4_V_ADD_NC_U32_E32  4, R_VSRC(4), 43           ; v4 = sb*320 + g*80 (x_ds b64 off)
    R4_V_LSHLREV_B32_E32 43, R_IMM(3), 42           ; q * 8
    R4_V_ADD_NC_U32_E32  5, R_IMM(8), 43
    R4_V_ADD_NC_U32_E32  5, R_VSRC(4), 5            ; v5 = sb*320 + g*80 + 8 + q*8 (x_q b64 off)

    R4_V_AND_B32_E32     6, R_IMM(1), 8
    R4_V_LSHLREV_B32_E32 6, R_IMM(4), 6             ; v6 = (g & 1) * 16
    R4_V_ADD_NC_U32_E32  7, R_IMM(8), 6             ; v7 = (g & 1) * 16 + 8
    R4_V_LSHLREV_B32_E32 9, R_IMM(1), 8             ; v9 = 2 * g
    R4_V_ADD_NC_U32_E32  10, R_IMM(1), 9            ; v10 = 2 * g + 1

    R4_S_MOV_B32         38, R_IMM(0)               ; u = 0..31

.u_loop:
    R4_S_LSHL_B32        14, 38, R_IMM(2)
    R4_S_ADD_CO_U32      48, 28, 14
    R4_S_ADD_CO_CI_U32   49, 29, R_IMM(0)
    R4_S_LOAD_B32        35, 48, 0                  ; uniq_ids[u]
    R4_S_ADD_CO_U32      48, 30, 14
    R4_S_ADD_CO_CI_U32   49, 31, R_IMM(0)
    R4_S_LOAD_B32        36, 48, 0                  ; uniq_mask[u]
    R4_S_ADD_CO_U32      48, 32, 14
    R4_S_ADD_CO_CI_U32   49, 33, R_IMM(0)
    R4_S_LOAD_B32        37, 48, 0                  ; uniq_slots[u]
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    ; W_ptr = W_base + e * exp_stride + row * 352
    R4_S_MUL_I32         14, 35, 34
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Load BOTH super-blocks in parallel (ZERO K-loop!)
    R4_GLOBAL_LOAD_B128  11, 1, 6, 0                ; v11..v14 = header (d, dmin, scales[12])
    R4_GLOBAL_LOAD_B64   20, 2, 6, 0                ; v20..v21 = qs[0..1]
    R4_GLOBAL_LOAD_B64   22, 3, 6, 0                ; v22..v23 = qh[0..1]
    R4_S_WAIT_LOADCNT    0

    ; Unpack scales/mins -> v16..v19 (d*sc0, dmin*m0, d*sc1, dmin*m1)
    R4_V_CVT_F32_F16_E32 40, R_VSRC(11)             ; d
    R4_V_LSHRREV_B32_E32 11, R_IMM(16), 11
    R4_V_CVT_F32_F16_E32 41, R_VSRC(11)             ; dmin

    R4_V_AND_B32_E32     42, 50, 12
    R4_V_AND_B32_E32     43, 51, 14
    R4_V_LSHRREV_B32_E32 11, R_IMM(2), 12
    R4_V_AND_B32_E32     11, 52, 11
    R4_V_OR_B32_E32      43, R_VSRC(43), 11
    R4_V_CMP_LE_U32_E32  R_IMM(2), 8
    R4_V_CNDMASK_B32_E32 11, R_VSRC(42), 43         ; sc_word

    R4_V_AND_B32_E32     42, 50, 13
    R4_V_LSHRREV_B32_E32 43, R_IMM(4), 14
    R4_V_AND_B32_E32     43, 51, 43
    R4_V_LSHRREV_B32_E32 12, R_IMM(2), 13
    R4_V_AND_B32_E32     12, 52, 12
    R4_V_OR_B32_E32      43, R_VSRC(43), 12
    R4_V_CNDMASK_B32_E32 14, R_VSRC(42), 43         ; m_word

    R4_V_BFE_U32         16, R_VSRC(11), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         17, R_VSRC(14), R_VSRC(6), R_IMM(8)
    R4_V_BFE_U32         18, R_VSRC(11), R_VSRC(7), R_IMM(8)
    R4_V_BFE_U32         19, R_VSRC(14), R_VSRC(7), R_IMM(8)
    R4_V_CVT_F32_U32_E32 16, R_VSRC(16)
    R4_V_CVT_F32_U32_E32 17, R_VSRC(17)
    R4_V_CVT_F32_U32_E32 18, R_VSRC(18)
    R4_V_CVT_F32_U32_E32 19, R_VSRC(19)
    R4_V_MUL_F32_E32     16, R_VSRC(40), 16
    R4_V_MUL_F32_E32     17, R_VSRC(41), 17
    R4_V_MUL_F32_E32     18, R_VSRC(40), 18
    R4_V_MUL_F32_E32     19, R_VSRC(41), 19

    ; Unpack 5-bit q_lo[0..1] (v24..v25) and q_hi[0..1] (v26..v27) ONCE!
%assign _j 0
%rep 2
    R4_V_AND_B32_E32     (24 + _j), 51, (20 + _j)
    R4_V_LSHRREV_B32_E32 40, R_VSRC(9), (22 + _j)
    R4_V_AND_B32_E32     40, 54, 40
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 40
    R4_V_OR_B32_E32      (24 + _j), R_VSRC(24 + _j), 40

    R4_V_LSHRREV_B32_E32 (26 + _j), R_IMM(4), (20 + _j)
    R4_V_AND_B32_E32     (26 + _j), 51, (26 + _j)
    R4_V_LSHRREV_B32_E32 40, R_VSRC(10), (22 + _j)
    R4_V_AND_B32_E32     40, 54, 40
    R4_V_LSHLREV_B32_E32 40, R_IMM(4), 40
    R4_V_OR_B32_E32      (26 + _j), R_VSRC(26 + _j), 40
%assign _j (_j + 1)
%endrep

    Q5K_DN_B128_TOK      0
    Q5K_DN_B128_TOK      1
    Q5K_DN_B128_TOK      2
    Q5K_DN_B128_TOK      3

    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(32)
    R4_S_CBRANCH_SCC1    .u_loop

.done_u:
%assign _v 32
%rep 4
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     40, R_IMM(64)
    R4_DS_BPERMUTE_B32   28, 40, 32
    R4_DS_BPERMUTE_B32   29, 40, 33
    R4_DS_BPERMUTE_B32   30, 40, 34
    R4_DS_BPERMUTE_B32   31, 40, 35
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     32, R_VSRC(32), 28
    R4_V_ADD_F32_E32     33, R_VSRC(33), 29
    R4_V_ADD_F32_E32     34, R_VSRC(34), 30
    R4_V_ADD_F32_E32     35, R_VSRC(35), 31

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     40, R_IMM(0)
    R4_GLOBAL_STORE_B32  40, 32, 4, 0
    R4_GLOBAL_STORE_B32  40, 33, 4, 8192
    R4_GLOBAL_STORE_B32  40, 34, 4, 16384
    R4_GLOBAL_STORE_B32  40, 35, 4, 24576
    R4_S_ENDPGM
