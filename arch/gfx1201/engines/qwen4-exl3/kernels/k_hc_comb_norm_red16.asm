; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_hc_comb_norm_red16.asm - RDNA4 (gfx1201) Fused
;   16-Split FP32 Reduction + HC Combine + Next Grouped RMSNorm + Q8_1 Quant!
;
; Eliminates 79 dispatches + 79 full CS_PARTIAL_FLUSH+ACQUIRE_MEM barriers per
; B=8 verify step (30 GDN out_proj + 10 QSA o_proj + 39 MoE DN layers 1..39)!
;
; Kernarg (64B, identical ABI to k_hc_comb_norm.asm):
;   +0x00: u64 res_hc       (float[8, 4, 2048], updated in-place)
;   +0x08: u64 partials     (float[16, 8, 2048], split stride 65536B, tok stride 8192B)
;   +0x10: u64 inject       (float[8, 512]: inject[0..3] at +0, stride 2048B)
;   +0x18: u64 shexp_out    (0 => skip; else float[8, 2048])
;   +0x20: u64 shexp_gate   (float[8, 4], stride 16B)
;   +0x28: u64 next_norm_w  (float[4, 2048])
;   +0x30: u64 out_xn       (float[8, 4, 2048])
;   +0x38: u64 out_xn_q8    (Q8_1[8, 4, 2048], stride 2560B/stream)
; Launch: block_x = 256, grid_x = 32 * 256 (8 * 4 WGs), lds_bytes = 1024
; VGPRs: 40 (v0..v39)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "../../qwen4-dflash2/q4_kernels/q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 64, 1024, 40, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..31)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=res_hc, s[6:7]=partials, s[8:9]=inj, s[10:11]=shexp_out
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=shexp_gate, s[14:15]=norm_w, s[16:17]=out_xn, s[18:19]=out_q8
    R4_S_WAIT_KMCNT      0

    ; tok = tgid >> 2, c = tgid & 3
    R4_S_LSHR_B32        20, 2, R_IMM(2)            ; s20 = tok (0..7)
    R4_S_AND_B32         21, 2, R_IMM(3)            ; s21 = c   (0..3)

    ; Offset res_hc & out_xn by tgid * 8192; out_q8 by tgid * 2560; norm_w by c * 8192
    R4_S_LSHL_B32        22, 2, R_IMM(13)           ; tgid * 8192
    R4_S_ADD_CO_U32      4, 4, 22
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 22
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_MOV_B32_LIT     22, 2560
    R4_S_MUL_I32         22, 2, 22                  ; tgid * 2560
    R4_S_ADD_CO_U32      18, 18, 22
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
    R4_S_LSHL_B32        22, 21, R_IMM(13)          ; c * 8192
    R4_S_ADD_CO_U32      14, 14, 22
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Offset partials by tok * 8192; inject by tok * 2048 + c * 4
    R4_S_LSHL_B32        22, 20, R_IMM(13)          ; tok * 8192
    R4_S_ADD_CO_U32      6, 6, 22
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        22, 20, R_IMM(11)          ; tok * 2048
    R4_S_LSHL_B32        23, 21, R_IMM(2)           ; c * 4
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_ADD_CO_U32      8, 8, 22
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        23, 8, 0                   ; s23 = inject[tok, c]

    ; Check optional shexp_out != 0 -> s30 != 0
    R4_S_OR_B32          30, 10, 11
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sh_setup
    R4_S_LSHL_B32        22, 20, R_IMM(13)          ; tok * 8192
    R4_S_ADD_CO_U32      10, 10, 22
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_LSHL_B32        22, 20, R_IMM(4)           ; tok * 16
    R4_S_ADD_CO_U32      12, 12, 22
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        31, 12, 0                  ; s31 = shexp_gate[tok]
.no_sh_setup:
    R4_S_WAIT_KMCNT      0

    ; v3 = w_inj = 2.0 * sigmoid(inject * 0.25)
    R4_V_MOV_B32_E32     3, 23
    R4_V_MUL_F32_LIT     3, 0x3E800000, 3
    R4_V_MUL_F32_LIT     3, 0xBFB8AA3B, 3
    R4_V_EXP_F32_E32     3, R_VSRC(3)
    R4_V_ADD_F32_E32     3, R_F1, 3
    R4_V_RCP_F32_E32     3, R_VSRC(3)
    R4_V_MUL_F32_E32     3, R_F2, 3

    ; v4 = w_shexp = sigmoid(shexp_gate) (if s30 != 0)
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_sh_sig
    R4_V_MOV_B32_E32     4, 31
    R4_V_MUL_F32_LIT     4, 0xBFB8AA3B, 4
    R4_V_EXP_F32_E32     4, R_VSRC(4)
    R4_V_ADD_F32_E32     4, R_F1, 4
    R4_V_RCP_F32_E32     4, R_VSRC(4)
.no_sh_sig:

    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = tid * 4
    R4_V_MOV_B32_E32     2, R_IMM(0)                ; v2 = sum_sq = 0.0f

    ; Prefetch all 8 res_hc elements into v24..v31
%assign _k 0
%rep 8
    R4_GLOBAL_LOAD_B32   (24 + _k), 1, 4, (_k * 1024)
%assign _k (_k + 1)
%endrep

    ; Zero 8 split-reduction accumulators v8..v15
%assign _k 0
%rep 8
    R4_V_MOV_B32_E32     (8 + _k), R_IMM(0)
%assign _k (_k + 1)
%endrep

    ; Continuous double-buffered 16-split reduction (zero WAIT_LOADCNT 0 stalls inside loop!)
    R4_S_MOV_B32         24, R_IMM(7)               ; 7 full pairs + 1 epilogue pair = 16 splits
    R4_S_MOV_B32_LIT     25, 65536                  ; s25 = split stride (8 * 2048 * 4)

    ; Prime split 0 -> v16..v23
%assign _k 0
%rep 8
    R4_GLOBAL_LOAD_B32   (16 + _k), 1, 6, (_k * 1024)
%assign _k (_k + 1)
%endrep
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

.red16_lp:
    ; Issue odd split -> v32..v39 while waiting for even split (v16..v23)
%assign _k 0
%rep 8
    R4_GLOBAL_LOAD_B32   (32 + _k), 1, 6, (_k * 1024)
%assign _k (_k + 1)
%endrep
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_WAIT_LOADCNT    8
%assign _k 0
%rep 8
    R4_V_ADD_F32_E32     (8 + _k), R_VSRC(8 + _k), (16 + _k)
%assign _k (_k + 1)
%endrep
    ; Issue next even split -> v16..v23 while waiting for odd split (v32..v39)
%assign _k 0
%rep 8
    R4_GLOBAL_LOAD_B32   (16 + _k), 1, 6, (_k * 1024)
%assign _k (_k + 1)
%endrep
    R4_S_ADD_CO_U32      6, 6, 25
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_WAIT_LOADCNT    8
%assign _k 0
%rep 8
    R4_V_ADD_F32_E32     (8 + _k), R_VSRC(8 + _k), (32 + _k)
%assign _k (_k + 1)
%endrep
    R4_S_SUB_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_EQ_U32      24, R_IMM(0)
    R4_S_CBRANCH_SCC0    .red16_lp

    ; Final pair: split 14 (in v16..v23) + split 15 (-> v32..v39)
%assign _k 0
%rep 8
    R4_GLOBAL_LOAD_B32   (32 + _k), 1, 6, (_k * 1024)
%assign _k (_k + 1)
%endrep
    R4_S_WAIT_LOADCNT    8
%assign _k 0
%rep 8
    R4_V_ADD_F32_E32     (8 + _k), R_VSRC(8 + _k), (16 + _k)
%assign _k (_k + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 8
    R4_V_ADD_F32_E32     (8 + _k), R_VSRC(8 + _k), (32 + _k)
%assign _k (_k + 1)
%endrep

    ; Optional shared expert add: blk[k] += shexp_out[k] * w_shexp
    R4_S_CMP_EQ_U32      30, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_shexp_add
%assign _k 0
%rep 8
    R4_GLOBAL_LOAD_B32   (16 + _k), 1, 10, (_k * 1024)
%assign _k (_k + 1)
%endrep
    R4_S_WAIT_LOADCNT    0
%assign _k 0
%rep 8
    R4_V_FMAC_F32_E32    (8 + _k), R_VSRC(16 + _k), 4
%assign _k (_k + 1)
%endrep
.no_shexp_add:

    ; Update res_hc[k] += blk[k] * w_inj, store res_hc[k], accumulate sum_sq
%assign _k 0
%rep 8
    R4_V_FMAC_F32_E32    (24 + _k), R_VSRC(8 + _k), 3
    R4_GLOBAL_STORE_B32  1, (24 + _k), 4, (_k * 1024)
    R4_V_FMAC_F32_E32    2, R_VSRC(24 + _k), (24 + _k)
%assign _k (_k + 1)
%endrep

    ; --- Fast 256-thread DPP + 1-barrier sum reduction + prefetch next_norm_w ---
%assign _k 0
%rep 8
    R4_GLOBAL_LOAD_B32   (32 + _k), 1, 14, (_k * 1024)
%assign _k (_k + 1)
%endrep

    R4_V_ADD_F32_DPP     2, 2, 2, 0x00B1
    R4_V_ADD_F32_DPP     2, 2, 2, 0x004E
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0164
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0168
    R4_V_MOV_B32_E32     6, R_IMM(64)
    R4_DS_BPERMUTE_B32   7, 6, 2
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     2, R_VSRC(2), 7

    R4_V_AND_B32_E32     6, R_IMM(31), 0
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 6
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_STORE_B32      6, 2, 0
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 23
    R4_S_BARRIER

    R4_V_AND_B32_E32     6, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_LOAD_B32       7, 6, 0
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_DPP     7, 7, 7, 0x00B1
    R4_V_ADD_F32_DPP     7, 7, 7, 0x004E
    R4_V_ADD_F32_DPP     7, 7, 7, 0x0164
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_BPERMUTE_B32   7, 6, 7
    R4_S_WAIT_LOADCNT_DSCNT 0
    R4_V_MUL_F32_LIT     7, 0x3A000000, 7           ; / 2048.0f
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6f
    R4_V_RSQ_F32_E32     7, R_VSRC(7)               ; v7 = inv_rms

    ; --- Pass 2: Normalize cached v24..v31 * v32..v39 -> out_xn (F32) + out_xn_q8 (Q8_1)! ---
%assign _k 0
%rep 8
    %assign _off (_k * 1024)
    R4_V_MUL_F32_E32     5, R_VSRC(24 + _k), (32 + _k)
    R4_V_MUL_F32_E32     5, R_VSRC(5), 7
    R4_GLOBAL_STORE_B32  1, 5, 16, _off
    %if _k == 0
        R4_V_MOV_B32_E32 6, R_VSRC(0)
    %else
        R4_S_MOV_B32_LIT 22, (_k * 256)
        R4_V_ADD_NC_U32_E32 6, 22, 0
    %endif
    WAVE32_QUANT_Q8_1    5, 6, 18, 8, 24
%assign _k (_k + 1)
%endrep

    R4_S_ENDPGM
