; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_dn_q5k.asm - RDNA4 (gfx1201) Deduplicated B=4 MoE Down Q5_K
; Each Wave32 computes row r (0..2047) across ALL 4 tokens, looping over unique
; experts u=0..31 (breaking at 0xFFFFFFFF) and reading W_down[e, r] ONCE!
;
; Kernarg (64B):
;   +0x00: u64 out_f32      (ACT_MOE_OUT[4, 2048], stride 8192B)
;   +0x08: u64 W_down_base
;   +0x10: u64 x_q8_1_base  (ACT_EXP_G_Q8[4, 8, 512], stride 5120B/tok, 640B/slot)
;   +0x18: u64 topk_w       (ACT_TOPK_W[4, 8], stride 32B/tok)
;   +0x20: u64 uniq_ids     (u32[32], terminated by 0xFFFFFFFF)
;   +0x28: u64 uniq_mask    (u32[32], 4-bit token mask)
;   +0x30: u64 uniq_slots   (u32[32], 4 packed slot bytes)
;   +0x38: u32 exp_stride   (bytes per expert; K=512 = 2 super-blocks!)
; Launch: block_x = 32, grid_x = 2048 * 32
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 48, 0, 0x80
times (256 - 64) db 0

; Process 1 active token t (0..3) against pre-unpacked Q5_K super-block
;   v15..18 = (d*sc0, dmin*m0, d*sc1, dmin*m1), v40/v41 = (q_lo, q_hi)
;   s[48:49] = x_ptr for (t, slot_t, sb), s47 = topk_w[t, slot_t]
%macro Q5K_DN_TOK 1                 ; tok_idx (0..3)
    R4_S_AND_B32         14, 36, R_IMM(1 << (%1))
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    %%skip_t

    ; slot_t = (s37 >> (t*4)) & 7 (4-bit nibbles!)
    %if (%1) == 0
        R4_S_AND_B32     46, 37, R_IMM(7)
    %else
        R4_S_LSHR_B32    46, 37, R_IMM((%1) * 4)
        R4_S_AND_B32     46, 46, R_IMM(7)
    %endif
    ; Load topk_w[t * 8 + slot_t] -> s47
    R4_S_LSHL_B32        14, 46, R_IMM(2)
    R4_S_ADD_CO_U32      48, 10, 14
    R4_S_ADD_CO_CI_U32   49, 11, R_IMM(0)
    R4_S_LOAD_B32        47, 48, ((%1) * 32)        ; s47 = topk_w[t, slot_t]

    ; x_ptr = x_base + t * 5120 + slot_t * 640 + sb_xoff (s43)
    R4_S_MOV_B32_LIT     14, 640
    R4_S_MUL_I32         14, 46, 14                 ; slot_t * 640
    R4_S_ADD_CO_U32      14, 14, 43                 ; + sb * 320
    %if (%1) > 0
        R4_S_MOV_B32_LIT 46, ((%1) * 5120)
        R4_S_ADD_CO_U32  14, 14, 46
    %endif
    R4_S_ADD_CO_U32      48, 8, 14
    R4_S_ADD_CO_CI_U32   49, 9, R_IMM(0)

    R4_GLOBAL_LOAD_B64   8, 21, 48, 0               ; dx0, sx0
    R4_GLOBAL_LOAD_B32   7, 22, 48, 0               ; qx0
    R4_GLOBAL_LOAD_B64   10, 21, 48, 40             ; dx1, sx1
    R4_GLOBAL_LOAD_B32   12, 22, 48, 40             ; qx1
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    0

    ; Per-superblock dot -> v1, then acc[t] += w_t * v1
    R4_V_DOT4_I32_I8     13, R_VSRC(7), R_VSRC(40), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     14, R_VSRC(15), 8
    R4_V_MUL_F32_E32     1, R_VSRC(14), 13
    R4_V_MUL_F32_E32     14, R_VSRC(16), 9
    R4_V_FMAC_F32_E32    1, 53, 14

    R4_V_DOT4_I32_I8     13, R_VSRC(12), R_VSRC(41), R_IMM(0)
    R4_V_CVT_F32_I32_E32 13, R_VSRC(13)
    R4_V_MUL_F32_E32     14, R_VSRC(17), 10
    R4_V_FMAC_F32_E32    1, R_VSRC(14), 13
    R4_V_MUL_F32_E32     14, R_VSRC(18), 11
    R4_V_FMAC_F32_E32    1, 53, 14

    R4_V_FMAC_F32_E32    (32 + %1), 47, 1           ; acc[t] += topk_w * sb_dot
%%skip_t:
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..2047)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out, s[6:7]=W_base, s[8:9]=x_base, s[10:11]=topk_w
    R4_S_LOAD_B256       28, 0, 32                  ; s[28:29]=u_ids, s[30:31]=u_mask, s[32:33]=u_slots, s34=exp_stride
    R4_S_WAIT_KMCNT      0

    ; Save W_base in s[40:41], n_tok in s55, row_off = row * (2 * 176 = 352) in s39
    R4_S_MOV_B32         55, 35                     ; s55 = n_tok (4, 5, or 6)
    R4_S_MOV_B32         40, 6
    R4_S_MOV_B32         41, 7
    R4_S_MOV_B32_LIT     16, 176
    R4_S_MOV_B32_LIT     17, 352
    R4_S_MUL_I32         39, 2, 17                  ; s39 = row * 352

    R4_S_MOV_B32_LIT     50, 0x3F3F3F3F
    R4_S_MOV_B32_LIT     51, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     52, 0x30303030
    R4_S_MOV_B32_LIT     53, 0xBE000000
    R4_S_MOV_B32_LIT     54, 0x01010101

    ; Zero 6 token accumulators (v32..v37)
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_V_MOV_B32_E32     34, R_IMM(0)
    R4_V_MOV_B32_E32     35, R_IMM(0)
    R4_V_MOV_B32_E32     36, R_IMM(0)
    R4_V_MOV_B32_E32     37, R_IMM(0)

    ; Per-lane offsets
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 0             ; v3 = lane * 4
    R4_V_LSHRREV_B32_E32 25, R_IMM(3), 0            ; v25 = g
    R4_S_MOV_B32_LIT     14, 80
    R4_V_MUL_LO_U32      21, R_VSRC(25), 14
    R4_V_AND_B32_E32     26, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 26           ; v26 = l * 4 (qh offset)
    R4_V_ADD_NC_U32_E32  22, R_IMM(8), 26
    R4_V_ADD_NC_U32_E32  22, R_VSRC(21), 22
    R4_V_AND_B32_E32     23, R_IMM(1), 25
    R4_V_LSHLREV_B32_E32 23, R_IMM(4), 23
    R4_V_ADD_NC_U32_E32  24, R_IMM(8), 23
    R4_V_LSHLREV_B32_E32 27, R_IMM(1), 25           ; v27 = 2*g
    R4_V_ADD_NC_U32_E32  28, R_IMM(1), 27           ; v28 = 2*g + 1

    R4_S_MOV_B32         38, R_IMM(0)               ; s38 = u = 0..31

.u_loop:
    R4_S_LSHL_B32        14, 38, R_IMM(2)           ; u * 4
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

    ; Break as soon as uniq_ids[u] == 0xFFFFFFFF!
    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    ; W_ptr = W_base + e * exp_stride + row_off
    R4_S_MUL_I32         14, 35, 34
    R4_S_ADD_CO_U32      6, 40, 14
    R4_S_ADD_CO_CI_U32   7, 41, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 39
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         15, R_IMM(0)               ; sb = 0..1
    R4_S_MOV_B32         43, R_IMM(0)               ; s43 = sb * 320

.sb_loop:
    R4_S_LOAD_B128       20, 6, 0
    R4_GLOBAL_LOAD_B32   19, 26, 6, 16              ; qh
    R4_GLOBAL_LOAD_B32   6, 3, 6, 48                ; qs
    R4_S_WAIT_KMCNT      0

    R4_V_CVT_F32_F16_E32 4, 20
    R4_S_LSHR_B32        20, 20, R_IMM(16)
    R4_V_CVT_F32_F16_E32 5, 20

    R4_S_AND_B32         24, 21, 50
    R4_S_AND_B32         25, 22, 50
    R4_S_AND_B32         26, 23, 51
    R4_S_LSHR_B32        14, 21, R_IMM(2)
    R4_S_AND_B32         14, 14, 52
    R4_S_OR_B32          26, 26, 14
    R4_S_LSHR_B32        27, 23, R_IMM(4)
    R4_S_AND_B32         27, 27, 51
    R4_S_LSHR_B32        14, 22, R_IMM(2)
    R4_S_AND_B32         14, 14, 52
    R4_S_OR_B32          27, 27, 14

    R4_V_MOV_B32_E32     1, 26
    R4_V_MOV_B32_E32     2, 27
    R4_V_CMP_LE_U32_E32  R_IMM(2), 25
    R4_V_CNDMASK_B32_E32 13, 24, 1
    R4_V_CNDMASK_B32_E32 14, 25, 2

    R4_V_BFE_U32         15, R_VSRC(13), R_VSRC(23), R_IMM(8)
    R4_V_BFE_U32         16, R_VSRC(14), R_VSRC(23), R_IMM(8)
    R4_V_BFE_U32         17, R_VSRC(13), R_VSRC(24), R_IMM(8)
    R4_V_BFE_U32         18, R_VSRC(14), R_VSRC(24), R_IMM(8)
    R4_V_CVT_F32_U32_E32 15, R_VSRC(15)
    R4_V_CVT_F32_U32_E32 16, R_VSRC(16)
    R4_V_CVT_F32_U32_E32 17, R_VSRC(17)
    R4_V_CVT_F32_U32_E32 18, R_VSRC(18)
    R4_V_MUL_F32_E32     15, R_VSRC(4), 15
    R4_V_MUL_F32_E32     16, R_VSRC(5), 16
    R4_V_MUL_F32_E32     17, R_VSRC(4), 17
    R4_V_MUL_F32_E32     18, R_VSRC(5), 18

    R4_S_WAIT_LOADCNT    0

    ; Unpack 5-bit q_lo (v40) and q_hi (v41) ONCE for all active tokens!
    R4_V_AND_B32_E32     40, 51, 6
    R4_V_LSHRREV_B32_E32 29, R_VSRC(27), 19
    R4_V_AND_B32_E32     29, 54, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 29
    R4_V_OR_B32_E32      40, R_VSRC(40), 29

    R4_V_LSHRREV_B32_E32 41, R_IMM(4), 6
    R4_V_AND_B32_E32     41, 51, 41
    R4_V_LSHRREV_B32_E32 29, R_VSRC(28), 19
    R4_V_AND_B32_E32     29, 54, 29
    R4_V_LSHLREV_B32_E32 29, R_IMM(4), 29
    R4_V_OR_B32_E32      41, R_VSRC(41), 29

    Q5K_DN_TOK           0
    Q5K_DN_TOK           1
    Q5K_DN_TOK           2
    Q5K_DN_TOK           3
    Q5K_DN_TOK           4
    Q5K_DN_TOK           5

    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     43, 320
    R4_S_ADD_CO_U32      15, 15, R_IMM(1)
    R4_S_CMP_LT_U32      15, R_IMM(2)
    R4_S_CBRANCH_SCC1    .sb_loop

    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(48)
    R4_S_CBRANCH_SCC1    .u_loop

.done_u:
    ; Zero-LDS Wave32 DPP reduction across all 6 token accumulators (1 wait!)
%assign _v 32
%rep 6
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     7, R_IMM(64)
    R4_DS_BPERMUTE_B32   8, 7, 32
    R4_DS_BPERMUTE_B32   9, 7, 33
    R4_DS_BPERMUTE_B32   10, 7, 34
    R4_DS_BPERMUTE_B32   11, 7, 35
    R4_DS_BPERMUTE_B32   12, 7, 36
    R4_DS_BPERMUTE_B32   13, 7, 37
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     32, R_VSRC(32), 8
    R4_V_ADD_F32_E32     33, R_VSRC(33), 9
    R4_V_ADD_F32_E32     34, R_VSRC(34), 10
    R4_V_ADD_F32_E32     35, R_VSRC(35), 11
    R4_V_ADD_F32_E32     36, R_VSRC(36), 12
    R4_V_ADD_F32_E32     37, R_VSRC(37), 13

    ; Lane 0 stores ACT_MOE_OUT[0..n_tok-1, row] (stride 8192B)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 2, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 32, 4, 0
    R4_GLOBAL_STORE_B32  6, 33, 4, 8192
    R4_GLOBAL_STORE_B32  6, 34, 4, 16384
    R4_GLOBAL_STORE_B32  6, 35, 4, 24576
    R4_S_CMP_GE_U32      55, R_IMM(5)
    R4_S_CBRANCH_SCC0    .done
    R4_GLOBAL_STORE_B32  6, 36, 4, 32768
    R4_S_CMP_GE_U32      55, R_IMM(6)
    R4_S_CBRANCH_SCC0    .done
    R4_GLOBAL_STORE_B32  6, 37, 4, 40960
.done:
    R4_S_ENDPGM
