; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_dn_q6k_b128.asm - RDNA4 (gfx1201) Zero-K-Loop MoE Down Q6_K
; 16 lanes/SB x 2 SBs = ALL K=512 elements in parallel (ZERO K-loop!).
; Each lane owns 1 exact 16-element Q6_K scale-block -> 2x global_load_b128
; (ql, qh) + 1x i8 (sc) + 1x u16 (d), SWAR unpack ONCE, 36 VGPRs (<= 48 cliff!).
; Same 64-byte kernarg ABI as k_moe_dn_q6k.asm (B=4).
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 36, 0, 0x80
times (256 - 64) db 0

; Process active token t (0..3) against pre-unpacked Q6_K weights:
;   v9 = d * sc, v12..v15 = q6_i8x4[0..3]
%macro Q6K_DN_B128_TOK 1            ; tok_idx (0..3)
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

    R4_GLOBAL_LOAD_B32   10, 5, 48, 0               ; dx
    R4_GLOBAL_LOAD_B128  20, 8, 48, 0               ; qx[0..3] (16 int8s!)
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    R4_V_DOT4_I32_I8     24, R_VSRC(12), R_VSRC(20), R_IMM(0)
    R4_V_DOT4_I32_I8     24, R_VSRC(13), R_VSRC(21), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(14), R_VSRC(22), R_VSRC(24)
    R4_V_DOT4_I32_I8     24, R_VSRC(15), R_VSRC(23), R_VSRC(24)
    R4_V_CVT_F32_I32_E32 24, R_VSRC(24)
    R4_V_MUL_F32_E32     25, R_VSRC(9), 10          ; d * sc * dx
    R4_V_MUL_F32_E32     25, 47, 25                 ; * topk_w
    R4_V_FMAC_F32_E32    (32 + %1), R_VSRC(25), 24
%%skip_t:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..2047)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W_base, s[8:9]=x_base, s[10:11]=topk_w
    R4_S_LOAD_B256       28, 0, 32                  ; s[28:29]=u_ids, s[30:31]=u_mask, s[32:33]=u_slots, s34=exp_stride
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         40, 6                      ; W_base
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32_LIT     17, 420                    ; 2 * 210 bytes per row
    R4_S_MUL_I32         39, 2, 17                  ; s39 = row * 420

    R4_S_MOV_B32_LIT     50, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     51, 0x03030303
    R4_S_MOV_B32_LIT     52, 0x20202020
    R4_S_MOV_B32_LIT     53, 0x1F1F1F1F

    ; Zero 4 token accumulators (v32..v35)
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_V_MOV_B32_E32     34, R_IMM(0)
    R4_V_MOV_B32_E32     35, R_IMM(0)

    ; Lane mapping: sb = lane>>4 (0..1), sub = lane&15 (0..15)
    ;   n = sub>>3 (0..1), c = (sub>>1)&3 (0..3), h = sub&1 (0..1)
    R4_V_LSHRREV_B32_E32 24, R_IMM(4), 0            ; sb (0..1)
    R4_V_AND_B32_E32     25, R_IMM(15), 0           ; sub (0..15)
    R4_V_LSHRREV_B32_E32 26, R_IMM(3), 25           ; n (0..1)
    R4_V_LSHRREV_B32_E32 27, R_IMM(1), 25
    R4_V_AND_B32_E32     27, R_IMM(3), 27           ; c (0..3)
    R4_V_AND_B32_E32     28, R_IMM(1), 25           ; h (0..1)

    ; sb_base = sb * 210 -> v29
    R4_S_MOV_B32_LIT     14, 210
    R4_V_MUL_LO_U32      29, R_VSRC(24), 14

    ; v4 = d off = sb*210 + 208
    R4_S_MOV_B32_LIT     14, 208
    R4_V_ADD_NC_U32_E32  4, 14, 29
    ; v3 = sc off = sb*210 + 192 + sub
    R4_S_MOV_B32_LIT     14, 192
    R4_V_ADD_NC_U32_E32  3, 14, 29
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 25
    ; v2 = qh off = sb*210 + 128 + n*32 + h*16
    R4_V_LSHLREV_B32_E32 30, R_IMM(5), 26           ; n * 32
    R4_V_LSHLREV_B32_E32 31, R_IMM(4), 28           ; h * 16
    R4_S_MOV_B32_LIT     14, 128
    R4_V_ADD_NC_U32_E32  2, 14, 29
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 30
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 31
    ; v1 = ql off = sb*210 + n*64 + (c&1)*32 + h*16
    R4_V_LSHLREV_B32_E32 1, R_IMM(6), 26            ; n * 64
    R4_V_AND_B32_E32     30, R_IMM(1), 27
    R4_V_LSHLREV_B32_E32 30, R_IMM(5), 30           ; (c&1) * 32
    R4_V_ADD_NC_U32_E32  1, R_VSRC(29), 1
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 30
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 31

    ; v6 = ql_shift = (c>>1)*4, v7 = qh_shift = c*2
    R4_V_LSHRREV_B32_E32 6, R_IMM(1), 27
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_V_LSHLREV_B32_E32 7, R_IMM(1), 27

    ; v5 = x_dx off = sb*320 + (n*4 + c)*40; v8 = x_q off = v5 + 8 + h*16
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      5, R_VSRC(24), 14          ; sb * 320
    R4_V_LSHLREV_B32_E32 30, R_IMM(2), 26           ; n * 4
    R4_V_ADD_NC_U32_E32  30, R_VSRC(30), 27         ; n*4 + c (0..7)
    R4_V_MUL_LO_U32      30, R_VSRC(30), R_IMM(40)
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 30           ; v5 = x_dx off
    R4_V_ADD_NC_U32_E32  8, R_IMM(8), 31            ; 8 + h*16
    R4_V_ADD_NC_U32_E32  8, R_VSRC(5), 8            ; v8 = x_q off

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

    ; W_ptr = W_base + e * exp_stride + row * 420
    R4_S_MUL_I32         14, 35, 34
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Load BOTH super-blocks in parallel (ZERO K-loop!)
    R4_GLOBAL_LOAD_B128  12, 1, 6, 0                ; ql[0..3] (16B)
    R4_GLOBAL_LOAD_B128  16, 2, 6, 0                ; qh[0..3] (16B)
    R4_GLOBAL_LOAD_I8    9,  3, 6, 0                ; sc (i8)
    R4_GLOBAL_LOAD_U16   10, 4, 6, 0                ; d (f16)
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 10, R_VSRC(10)             ; d
    R4_V_CVT_F32_I32_E32 9,  R_VSRC(9)              ; float(sc)
    R4_V_MUL_F32_E32     9,  R_VSRC(10), 9          ; v9 = d * sc

    ; SWAR unpack 16 signed 6-bit weights in-place into v12..v15 ONCE!
%assign _j 0
%rep 4
    R4_V_LSHRREV_B32_E32 (12 + _j), R_VSRC(6), (12 + _j)
    R4_V_AND_B32_E32     (12 + _j), 50, (12 + _j)
    R4_V_LSHRREV_B32_E32 24, R_VSRC(7), (16 + _j)
    R4_V_AND_B32_E32     24, 51, 24
    R4_V_LSHLREV_B32_E32 24, R_IMM(4), 24
    R4_V_OR_B32_E32      (12 + _j), R_VSRC(12 + _j), 24

    R4_V_XOR_B32_E32     24, 52, (12 + _j)
    R4_V_AND_B32_E32     24, 52, 24
    R4_V_LSHLREV_B32_E32 25, R_IMM(1), 24
    R4_V_OR_B32_E32      25, R_VSRC(24), 25
    R4_V_LSHLREV_B32_E32 24, R_IMM(2), 24
    R4_V_OR_B32_E32      24, R_VSRC(25), 24
    R4_V_AND_B32_E32     (12 + _j), 53, (12 + _j)
    R4_V_OR_B32_E32      (12 + _j), R_VSRC(12 + _j), 24
%assign _j (_j + 1)
%endrep

    Q6K_DN_B128_TOK      0
    Q6K_DN_B128_TOK      1
    Q6K_DN_B128_TOK      2
    Q6K_DN_B128_TOK      3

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
    R4_V_MOV_B32_E32     24, R_IMM(64)
    R4_DS_BPERMUTE_B32   20, 24, 32
    R4_DS_BPERMUTE_B32   21, 24, 33
    R4_DS_BPERMUTE_B32   22, 24, 34
    R4_DS_BPERMUTE_B32   23, 24, 35
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     32, R_VSRC(32), 20
    R4_V_ADD_F32_E32     33, R_VSRC(33), 21
    R4_V_ADD_F32_E32     34, R_VSRC(34), 22
    R4_V_ADD_F32_E32     35, R_VSRC(35), 23

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_GLOBAL_STORE_B32  24, 32, 4, 0
    R4_GLOBAL_STORE_B32  24, 33, 4, 8192
    R4_GLOBAL_STORE_B32  24, 34, 4, 16384
    R4_GLOBAL_STORE_B32  24, 35, 4, 24576
    R4_S_ENDPGM
