; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_hc_up_mix_b4.asm - RDNA4 (gfx1201) 100% Coalesced Fused
;   HC Up (8192x256 Q8_0) + Pre-Mix + Inline Wave32 Q8_1!
;
; 64 workgroups of 1024 threads (32 Wave32s/WG = 32 cols = 1 Q8_1 block!):
;   - Each Wave32 owns 1 col = tgid*32 + wave_id (0..2047) across ALL 4 tokens.
;   - Loads lo_q8[0..3] ONCE into registers (shared across all 4 streams c=0..3).
;   - Loads W_up[c*2048 + col] 100% COALESCED (256B/wave B64) ONCE for all 4 tokens!
;   - Wave 0 quantizes all 4 tokens' 32-elem cur blocks from LDS (512B) -> ACT_CUR_Q8!
;
; Kernarg (48B):
;   +0x00: u64 cur, +0x08: u64 cur_q8, +0x10: u64 W_up_q8_0, +0x18: u64 lo_q8, +0x20: u64 xn
; Launch: block_x = 1024, grid_x = 64 * 1024, lds_bytes = 512
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"
%include "q8_1_inline.inc"

RDNA4_KERNEL_DESC 256, 48, 512, 48, 0, 0x80
times (256 - 64) db 0

%macro HC_UP_TOK 3                  ; g_acc_v, dx_v, qx_lo_v
    R4_V_DOT4_I32_I8     40, R_VSRC(16), R_VSRC(%3),     R_IMM(0)
    R4_V_DOT4_I32_I8     40, R_VSRC(17), R_VSRC(%3 + 1), R_VSRC(40)
    R4_V_CVT_F32_I32_E32 40, R_VSRC(40)
    R4_V_MUL_F32_E32     41, R_VSRC(14), %2
    R4_V_MUL_F32_E32     %1, R_VSRC(41), 40
%endmacro

%macro HC_SIG_ACC 3                 ; cur_acc_v, g_v, xn_v
    R4_V_MUL_F32_LIT     40, 0xBFB8AA3B, %2
    R4_V_EXP_F32_E32     40, R_VSRC(40)
    R4_V_ADD_F32_E32     40, R_F1, 40
    R4_V_RCP_F32_E32     40, R_VSRC(40)
    R4_V_FMAC_F32_E32    %1, R_VSRC(%3), 40
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = blk (0..63)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=cur, s[6:7]=cur_q8, s[8:9]=W_up, s[10:11]=lo_q8
    R4_S_LOAD_B64        12, 0, 32                  ; s[12:13]=xn
    R4_S_WAIT_KMCNT      0

    ; wave_id = tid >> 5 (0..31, uniform per wave!), lane = tid & 31 (v3)
    R4_V_LSHRREV_B32_E32 1, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 14, 1                    ; s14 = wave_id (0..31)
    R4_V_AND_B32_E32     3, R_IMM(31), 0            ; v3  = lane (0..31)

    ; col = blk * 32 + wave_id (0..2047)
    R4_S_LSHL_B32        15, 2, R_IMM(5)            ; blk * 32
    R4_S_ADD_CO_U32      15, 15, 14                 ; s15 = col (0..2047)

    ; W_up += col * 272; xn += col * 4
    R4_S_MOV_B32_LIT     16, 272
    R4_S_MUL_I32         16, 15, 16
    R4_S_ADD_CO_U32      8, 8, 16
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_LSHL_B32        16, 15, R_IMM(2)           ; col * 4
    R4_S_ADD_CO_U32      12, 12, 16
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    ; Load lo_q8[0..3] ONCE (sub_blk = lane >> 2 in 0..7, sub_lane = lane & 3 in 0..3)
    R4_V_LSHRREV_B32_E32 1, R_IMM(2), 3             ; sub_blk = 0..7
    R4_V_MUL_LO_U32      10, R_VSRC(1), R_IMM(40)   ; dx_off
    R4_V_MUL_LO_U32      12, R_VSRC(1), R_IMM(34)   ; dw_off
    R4_V_AND_B32_E32     2, R_IMM(3), 3             ; sub_lane = 0..3
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 2             ; sub_lane * 8
    R4_V_ADD_NC_U32_E32  11, R_IMM(8), 2
    R4_V_ADD_NC_U32_E32  11, R_VSRC(10), 11         ; qx_off
    R4_V_ADD_NC_U32_E32  13, R_IMM(2), 2
    R4_V_ADD_NC_U32_E32  13, R_VSRC(12), 13         ; qw_off

    ; Load ALL 4 tokens of lo_q8 (stride 320B) ONCE into v20..v31!
    R4_GLOBAL_LOAD_B32   20, 10, 10, 0              ; dx0
    R4_GLOBAL_LOAD_B64   24, 11, 10, 0              ; qx0
    R4_GLOBAL_LOAD_B32   21, 10, 10, 320            ; dx1
    R4_GLOBAL_LOAD_B64   26, 11, 10, 320            ; qx1
    R4_GLOBAL_LOAD_B32   22, 10, 10, 640            ; dx2
    R4_GLOBAL_LOAD_B64   28, 11, 10, 640            ; qx2
    R4_GLOBAL_LOAD_B32   23, 10, 10, 960            ; dx3
    R4_GLOBAL_LOAD_B64   30, 11, 10, 960            ; qx3
    R4_S_WAIT_LOADCNT    0

    ; Zero 4 token cur accumulators: v32..v35
    R4_V_MOV_B32_E32     32, R_IMM(0)
    R4_V_MOV_B32_E32     33, R_IMM(0)
    R4_V_MOV_B32_E32     34, R_IMM(0)
    R4_V_MOV_B32_E32     35, R_IMM(0)
    R4_V_MOV_B32_E32     42, R_IMM(0)               ; v42 = 0 (for scalar loads/stores)

    R4_S_MOV_B32         19, R_IMM(0)               ; c = 0..3
    R4_S_MOV_B32_LIT     20, 557056                 ; W_up stream stride (2048 * 272)
    R4_S_MOV_B32_LIT     21, 8192                   ; xn stream stride

.stream_lp:
    ; 100% COALESCED load of W_up[c*2048 + col] + xn[0..3, c, col]!
    R4_GLOBAL_LOAD_U16   14, 12, 8, 0               ; dw
    R4_GLOBAL_LOAD_B64   16, 13, 8, 0               ; qw[0:1] (256B coalesced!)
    R4_GLOBAL_LOAD_B32   36, 42, 12, 0              ; xn[0, c, col]
    R4_GLOBAL_LOAD_B32   37, 42, 12, 32768          ; xn[1, c, col]
    R4_GLOBAL_LOAD_B32   38, 42, 12, 65536          ; xn[2, c, col]
    R4_GLOBAL_LOAD_B32   39, 42, 12, 98304          ; xn[3, c, col]
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 14, R_VSRC(14)
    HC_UP_TOK            1, 20, 24
    HC_UP_TOK            2, 21, 26
    HC_UP_TOK            4, 22, 28
    HC_UP_TOK            5, 23, 30

    ; Zero-LDS Wave32 DPP reduction across all 4 gate values (1 wait!)
    R4_V_ADD_F32_DPP     1, 1, 1, 0x00B1
    R4_V_ADD_F32_DPP     1, 1, 1, 0x004E
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0164
    R4_V_ADD_F32_DPP     1, 1, 1, 0x0168
    R4_V_ADD_F32_DPP     2, 2, 2, 0x00B1
    R4_V_ADD_F32_DPP     2, 2, 2, 0x004E
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0164
    R4_V_ADD_F32_DPP     2, 2, 2, 0x0168
    R4_V_ADD_F32_DPP     4, 4, 4, 0x00B1
    R4_V_ADD_F32_DPP     4, 4, 4, 0x004E
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0164
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0168
    R4_V_ADD_F32_DPP     5, 5, 5, 0x00B1
    R4_V_ADD_F32_DPP     5, 5, 5, 0x004E
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0164
    R4_V_ADD_F32_DPP     5, 5, 5, 0x0168
    R4_V_MOV_B32_E32     40, R_IMM(64)
    R4_DS_BPERMUTE_B32   6, 40, 1
    R4_DS_BPERMUTE_B32   7, 40, 2
    R4_DS_BPERMUTE_B32   8, 40, 4
    R4_DS_BPERMUTE_B32   9, 40, 5
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     1, R_VSRC(1), 6
    R4_V_ADD_F32_E32     2, R_VSRC(2), 7
    R4_V_ADD_F32_E32     4, R_VSRC(4), 8
    R4_V_ADD_F32_E32     5, R_VSRC(5), 9

    HC_SIG_ACC           32, 1, 36
    HC_SIG_ACC           33, 2, 37
    HC_SIG_ACC           34, 4, 38
    HC_SIG_ACC           35, 5, 39

    R4_S_ADD_CO_U32      8, 8, 20
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 21
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      19, 19, R_IMM(1)
    R4_S_CMP_LT_U32      19, R_IMM(4)
    R4_S_CBRANCH_SCC1    .stream_lp

    ; Lane 0 of each Wave32 stores 0.25*cur[0..3] to ACT_CUR AND LDS[t*128 + wave_id*4]!
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 3                ; lane == 0
    R4_S_AND_SAVEEXEC_B32 22, S_VCC_LO
    R4_V_MUL_F32_LIT     32, 0x3E800000, 32
    R4_V_MUL_F32_LIT     33, 0x3E800000, 33
    R4_V_MUL_F32_LIT     34, 0x3E800000, 34
    R4_V_MUL_F32_LIT     35, 0x3E800000, 35

    R4_S_LSHL_B32        16, 15, R_IMM(2)           ; col * 4
    R4_S_ADD_CO_U32      4, 4, 16
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_GLOBAL_STORE_B32  42, 32, 4, 0
    R4_GLOBAL_STORE_B32  42, 33, 4, 8192
    R4_GLOBAL_STORE_B32  42, 34, 4, 16384
    R4_GLOBAL_STORE_B32  42, 35, 4, 24576

    R4_S_LSHL_B32        16, 14, R_IMM(2)           ; wave_id * 4
    R4_V_MOV_B32_E32     40, 16
    R4_DS_STORE_B32      40, 32, 0
    R4_DS_STORE_B32      40, 33, 128
    R4_DS_STORE_B32      40, 34, 256
    R4_DS_STORE_B32      40, 35, 384
    R4_S_WAIT_DSCNT      0
    R4_S_MOV_B32         S_EXEC_LO, 22
    R4_S_BARRIER

    ; Wave 0 (s14 == 0) quantizes all 4 tokens' 32-elem blocks -> ACT_CUR_Q8[0..3]!
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .do_quant
    R4_S_ENDPGM

.do_quant:
    ; In Wave 0, v0 == 0..31 == lane!
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; lane * 4
    R4_DS_LOAD_B32       32, 1, 0
    R4_DS_LOAD_B32       33, 1, 128
    R4_DS_LOAD_B32       34, 1, 256
    R4_DS_LOAD_B32       35, 1, 384
    R4_S_WAIT_DSCNT      0

    ; gid for Q8_1 block = blk * 32 + lane (v2)
    R4_S_LSHL_B32        16, 2, R_IMM(5)
    R4_V_ADD_NC_U32_E32  2, 16, 0

    R4_S_MOV_B32_LIT     20, 2560                   ; cur_q8 stride per token
    WAVE32_QUANT_Q8_1    32, 2, 6, 8, 22
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    WAVE32_QUANT_Q8_1    33, 2, 6, 8, 22
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    WAVE32_QUANT_Q8_1    34, 2, 6, 8, 22
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    WAVE32_QUANT_Q8_1    35, 2, 6, 8, 22
    R4_S_ENDPGM
