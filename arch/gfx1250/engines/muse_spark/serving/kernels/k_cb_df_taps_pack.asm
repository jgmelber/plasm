; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_df_taps_pack.asm
; Mode 0: Captures 1 tap layer x_hidden[M, 8192] (F32) -> RNE BF16 into
; taps_bf16[m, tap_idx, 0..8191] (stride 40960 BF16 = 81920 B/tok)
; Mode 1: Gathers n_ctx accepted rows from taps_bf16[src_idx[i], 0..40959] ->
; ctx_taps_bf16[i, 0..40959] (contiguous for batched DFlash2 `fc`!)
; Mode 2: Gathers GPU tp_rank's 5120-BF16 TP8 column slice directly:
; taps_bf16[src_idx[i], tp_rank*5120 .. +5119] -> dst_bf16[i, 0..5119]
; (10 chunks of 1024 B/tok, 8x less BW, exact layout for g_df_fc[g]!)
; Target: gfx1250, Wave32
;
; Kernarg (40B):
; +0x00: u64 dst_bf16 (bf16[M, 40960] or bf16[n_ctx, 40960] or bf16[n_ctx, 5120])
; +0x08: u64 src_ptr (f32[M, 8192] if mode==0; bf16[M, 40960] if mode>=1)
; +0x10: u64 src_idx_ptr (u32[n_ctx], ignored if mode==0)
; +0x18: u32 count (M if mode==0; n_ctx if mode>=1)
; +0x1C: u32 tap_idx (0..4 if mode==0; tp_rank 0..7 if mode==2)
; +0x20: u32 mode (0=capture F32->BF16; 1=gather 40960; 2=gather 5120 TP8 slice)
; +0x24: u32 _pad
;
; Launch:
; Mode 0: block_x = 64, grid_x = M * 16 * 64 (16 WGs/tok = 512 elems/WG)
; Mode 1: block_x = 64, grid_x = n_ctx * 80 * 64 (80 WGs/tok = 512 BF16 = 1024 B/WG)
; Mode 2: block_x = 64, grid_x = n_ctx * 10 * 64 (10 WGs/tok = 512 BF16 = 1024 B/WG)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

GFX1250_KERNEL_DESC 256, 40, 0, 20, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=dst, s[6:7]=src, s[8:9]=src_idx, s10=count, s11=tap_idx
    R4_S_LOAD_B64        12, 0, 32                  ; s12=mode
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      12, R_IMM(0)
    R4_S_CBRANCH_SCC0    .mode1

    ; --- Mode 0: F32[M, 8192] -> BF16[M, 5, 8192] at tap_idx ---
    R4_S_LSHR_B32        14, 2, R_IMM(4)            ; m = tgid >> 4
    R4_S_AND_B32         15, 2, R_IMM(15)           ; c = tgid & 15 (512 elems/WG)
    R4_S_CMP_LT_U32      14, 10
    R4_S_CBRANCH_SCC1    .m0_ok
    R4_S_ENDPGM
.m0_ok:
    ; src += m * 32768 + c * 2048
    R4_S_LSHL_B32        16, 14, R_IMM(15)
    R4_S_LSHL_B32        17, 15, R_IMM(11)
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; dst += m * 81920 + tap_idx * 16384 + c * 1024
    R4_S_MOV_B32_LIT     18, 81920
    R4_S_MUL_I32         16, 14, 18
    R4_S_LSHL_B32        17, 11, R_IMM(14)          ; tap_idx * 16384
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_LSHL_B32        17, 15, R_IMM(10)          ; c * 1024
    R4_S_ADD_CO_U32      16, 16, 17
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Load 8 F32s (32B) per thread
    R4_V_LSHLREV_B32_E32 1, R_IMM(5), 0
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_GLOBAL_LOAD_B128  8, 1, 6, 16
    R4_S_WAIT_LOADCNT    0

    ; Pack 8 F32s -> 4 u32 (8 RNE BF16s) in v[12:15]
    R4_S_MOV_B32_LIT     20, 0x00007FFF
    R4_S_MOV_B32_LIT     21, 0xFFFF0000
    %assign _p 0
    %rep 4
    R4_V_LSHRREV_B32_E32 16, R_IMM(16), (4 + _p*2)
    R4_V_AND_B32_E32     16, R_IMM(1), 16
    R4_V_ADD_NC_U32_E32  17, 20, (4 + _p*2)
    R4_V_ADD_NC_U32_E32  17, R_VSRC(16), 17
    R4_V_LSHRREV_B32_E32 17, R_IMM(16), 17

    R4_V_LSHRREV_B32_E32 16, R_IMM(16), (5 + _p*2)
    R4_V_AND_B32_E32     16, R_IMM(1), 16
    R4_V_ADD_NC_U32_E32  18, 20, (5 + _p*2)
    R4_V_ADD_NC_U32_E32  18, R_VSRC(16), 18
    R4_V_AND_B32_E32     18, 21, 18
    R4_V_OR_B32_E32      (12 + _p), R_VSRC(17), 18
    %assign _p _p + 1
    %endrep

    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0
    G1250_GLOBAL_STORE_B128 2, 12, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.mode1:
    R4_S_CMP_EQ_U32      12, R_IMM(2)
    R4_S_CBRANCH_SCC1    .mode2

    ; --- Mode 1: Gather 40960 BF16 (81920 B = 80 chunks of 1024 B) per ctx token ---
    ; Exact binary division tgid / 80 -> s14 = i (0..n_ctx-1), s15 = c (0..79)
    R4_S_MOV_B32         14, R_IMM(0)
    R4_S_MOV_B32         15, 2
    R4_S_MOV_B32_LIT     18, 80
    %assign _bit 12
    %rep 13
    R4_S_LSHL_B32        19, 18, R_IMM(_bit)
    R4_S_CMP_GE_U32      15, 19
    R4_S_CBRANCH_SCC0    .m1_d_%[_bit]
    R4_S_SUB_CO_U32      15, 15, 19
    %if _bit <= 6
    R4_S_OR_B32          14, 14, R_IMM(1 << _bit)
    %else
    R4_S_MOV_B32_LIT     19, (1 << _bit)
    R4_S_OR_B32          14, 14, 19
    %endif
.m1_d_%[_bit]:
    %assign _bit _bit - 1
    %endrep

    R4_S_CMP_LT_U32      14, 10
    R4_S_CBRANCH_SCC1    .m1_ok
    R4_S_ENDPGM
.m1_ok:
    ; Load src_tok = src_idx_ptr[i]
    R4_S_LSHL_B32        16, 14, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        20, 8, 0                   ; s20 = src_tok
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     21, 81920
    R4_S_LSHL_B32        22, 15, R_IMM(10)          ; c * 1024
    ; src += src_tok * 81920 + c * 1024
    R4_S_MUL_I32         16, 20, 21
    R4_S_ADD_CO_U32      16, 16, 22
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    ; dst += i * 81920 + c * 1024
    R4_S_MUL_I32         17, 14, 21
    R4_S_ADD_CO_U32      17, 17, 22
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; tid * 16
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.mode2:
%ifdef MS_SPX_TP4
    ; --- Mode 2 (TP4): Gather 10240-BF16 slice (20480 B = 20 chunks of 1024 B) per ctx token ---
    ; Exact binary division tgid / 20 -> s14 = i (0..n_ctx-1), s15 = c (0..19)
    R4_S_MOV_B32         14, R_IMM(0)
    R4_S_MOV_B32         15, 2
    R4_S_MOV_B32         18, R_IMM(20)
%else
    ; --- Mode 2 (TP8): Gather 5120-BF16 slice (10240 B = 10 chunks of 1024 B) per ctx token ---
    ; Exact binary division tgid / 10 -> s14 = i (0..n_ctx-1), s15 = c (0..9)
    R4_S_MOV_B32         14, R_IMM(0)
    R4_S_MOV_B32         15, 2
    R4_S_MOV_B32         18, R_IMM(10)
%endif
    %assign _bit 12
    %rep 13
    R4_S_LSHL_B32        19, 18, R_IMM(_bit)
    R4_S_CMP_GE_U32      15, 19
    R4_S_CBRANCH_SCC0    .m2_d_%[_bit]
    R4_S_SUB_CO_U32      15, 15, 19
    %if _bit <= 6
    R4_S_OR_B32          14, 14, R_IMM(1 << _bit)
    %else
    R4_S_MOV_B32_LIT     19, (1 << _bit)
    R4_S_OR_B32          14, 14, 19
    %endif
.m2_d_%[_bit]:
    %assign _bit _bit - 1
    %endrep

    R4_S_CMP_LT_U32      14, 10
    R4_S_CBRANCH_SCC1    .m2_ok
    R4_S_ENDPGM
.m2_ok:
    ; Load src_tok = src_idx_ptr[i]
    R4_S_LSHL_B32        16, 14, R_IMM(2)
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LOAD_B32        20, 8, 0                   ; s20 = src_tok
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     21, 81920
%ifdef MS_SPX_TP4
    R4_S_MOV_B32_LIT     23, 20480
%else
    R4_S_MOV_B32_LIT     23, 10240
%endif
    R4_S_LSHL_B32        22, 15, R_IMM(10)          ; c * 1024
    ; src += src_tok * 81920 + tp_rank * 10240 + c * 1024
    R4_S_MUL_I32         16, 20, 21
    R4_S_MUL_I32         19, 11, 23                 ; tp_rank * 10240
    R4_S_ADD_CO_U32      16, 16, 19
    R4_S_ADD_CO_U32      16, 16, 22
    R4_S_ADD_CO_U32      6, 6, 16
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    ; dst += i * 10240 + c * 1024
    R4_S_MUL_I32         17, 14, 23
    R4_S_ADD_CO_U32      17, 17, 22
    R4_S_ADD_CO_U32      4, 4, 17
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; tid * 16
    G1250_S_WAIT_ALU 0x0f9f   ; gfx1250 hazard: va_vdst(0)
    R4_GLOBAL_LOAD_B128  4, 1, 6, 0
    R4_S_WAIT_LOADCNT    0
    G1250_GLOBAL_STORE_B128 1, 4, 4, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
