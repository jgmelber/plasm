; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_head_screen_2bit_b8.asm - RDNA4 (gfx1201) 1-Lane-Per-Row
; SMEM-Broadcast 2-Bit LM Head Screen (B=8 tokens, K=2048, R=128 rows/WG)
;
; 1,940 WGs (R=128), block_x = 128 (4 Wave32s), 32 VGPRs (MAX OCCUPANCY!), 2048 B LDS:
;   - 1 lane = 1 vocab row! ZERO DPP reductions, ZERO ds_bpermute, ZERO LDS in K-loop!
;   - x_q8_1 blocks are 100% uniform across all 128 lanes -> loaded via SMEM
;     (R4_S_LOAD_B256 + R4_S_LOAD_B64 into SGPRs, ZERO VGPRs/VMEM for x!) and
;     fed directly to 2-way interleaved R4_V_DOT4_I32_I8 (VGPR x SGPR)!
;   - W_2bit chunk-transposed layout (69,632 B/chunk = 544 B/row = 135.1 MB total):
;       16 groups g=0..15 of 128 elems per chunk (4,352 B/group, 64B-aligned):
;         +0..+255:     scales[128]   (f16, coalesced u16 load per lane)
;         +256..+2303:  codes_lo[128] (u32x4 per lane = 64 2-bit codes, coalesced b128)
;         +2304..+4351: codes_hi[128] (u32x4 per lane = 64 2-bit codes, coalesced b128)
;
; Kernarg (48B):
;   +0x00: u64 partials_val  (f32[8 * n_chunks], stride n_chunks*4)
;   +0x08: u64 partials_idx  (u32[8 * n_chunks], stride n_chunks*4)
;   +0x10: u64 W_2bit        (n_chunks * 69632 bytes)
;   +0x18: u64 x_q8_1_base   (8 tokens, stride x_stride = 2560B)
;   +0x20: u32 M             (248320)
;   +0x24: u32 n_chunks      (1940)
;   +0x28: u32 x_stride      (2560)
;   +0x2C: u32 reserved
;
; Launch: block_x = 128, grid_x = n_chunks * 128, lds_bytes = 2048
; VGPRs: 32 (v0..v31)
; ============================================================================
bits 64
%include "rdna2_gfx1030.inc"

RDNA4_KERNEL_DESC 256, 48, 2048, 32, 0, 0x80
times (256 - 64) db 0

; Unpack 64-bit packed 2-bit codes (v_lo, v_hi) -> v16..v23 (8 x i8x4 in {0,1,2,3})
; Uses s19 = 0x03030303
%macro UNPACK_64B_TO_8 2            ; v_lo, v_hi
    R4_V_AND_B32_E32     16, 19, %1
    R4_V_LSHRREV_B32_E32 17, R_IMM(2), %1
    R4_V_LSHRREV_B32_E32 18, R_IMM(4), %1
    R4_V_LSHRREV_B32_E32 19, R_IMM(6), %1
    R4_V_AND_B32_E32     17, 19, 17
    R4_V_AND_B32_E32     18, 19, 18
    R4_V_AND_B32_E32     19, 19, 19

    R4_V_AND_B32_E32     20, 19, %2
    R4_V_LSHRREV_B32_E32 21, R_IMM(2), %2
    R4_V_LSHRREV_B32_E32 22, R_IMM(4), %2
    R4_V_LSHRREV_B32_E32 23, R_IMM(6), %2
    R4_V_AND_B32_E32     21, 19, 21
    R4_V_AND_B32_E32     22, 19, 22
    R4_V_AND_B32_E32     23, 19, 23
%endmacro

%macro SLOAD_X_BLK 4                ; s_ptr_even, byte_off, s_dxsx, s_qx
    R4_S_LOAD_B64        %3, %1, (%2 + 0)
    R4_S_LOAD_B256       %4, %1, (%2 + 8)
%endmacro

; 2-way interleaved DP4A for tokA (s_dA, s_qA..+7 -> v_accA) and tokB (s_dB, s_qB..+7 -> v_accB)
; Parameterized by SMEM bank (Bank A: 40,44,52,56; Bank B: 64,68,76,80) for zero-stall double-buffering!
%macro Q2_SMEM_2TOK_BANK 6          ; v_accA, v_accB, s_dA, s_qA, s_dB, s_qB
    R4_V_DOT4_I32_I8     24, R_VSRC(16), (%4+0), R_IMM(0)
    R4_V_DOT4_I32_I8     25, R_VSRC(16), (%6+0), R_IMM(0)
    R4_V_DOT4_I32_I8     24, R_VSRC(17), (%4+1), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(17), (%6+1), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(18), (%4+2), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(18), (%6+2), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(19), (%4+3), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(19), (%6+3), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(20), (%4+4), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(20), (%6+4), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(21), (%4+5), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(21), (%6+5), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(22), (%4+6), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(22), (%6+6), R_VSRC(25)
    R4_V_DOT4_I32_I8     24, R_VSRC(23), (%4+7), R_VSRC(24)
    R4_V_DOT4_I32_I8     25, R_VSRC(23), (%6+7), R_VSRC(25)

    R4_V_CVT_F32_I32_E32 24, R_VSRC(24)
    R4_V_CVT_F32_I32_E32 25, R_VSRC(25)
    R4_V_MUL_F32_E32     24, (%3+0), 24             ; dxA * dotA
    R4_V_MUL_F32_E32     25, (%5+0), 25             ; dxB * dotB
    R4_V_FMAC_F32_E32    24, (%3+1), 26             ; + sxA * (-1.5f)
    R4_V_FMAC_F32_E32    25, (%5+1), 26             ; + sxB * (-1.5f)
    R4_V_FMAC_F32_E32    %1, R_VSRC(3), 24
    R4_V_FMAC_F32_E32    %2, R_VSRC(3), 25
%endmacro

; Double-buffered SMEM evaluation of all 8 tokens (hides 100% of SMEM latency!)
%macro EVAL_8TOK_BLK 1
    SLOAD_X_BLK          20, %1, 40, 44             ; Bank A: tok 0
    SLOAD_X_BLK          22, %1, 52, 56             ; Bank A: tok 1
    SLOAD_X_BLK          24, %1, 64, 68             ; Bank B: tok 2 (in flight!)
    SLOAD_X_BLK          26, %1, 76, 80             ; Bank B: tok 3 (in flight!)
    R4_S_WAIT_KMCNT      4                          ; wait for Bank A only
    Q2_SMEM_2TOK_BANK    8, 9, 40, 44, 52, 56

    SLOAD_X_BLK          28, %1, 40, 44             ; Bank A: tok 4 (in flight!)
    SLOAD_X_BLK          30, %1, 52, 56             ; Bank A: tok 5 (in flight!)
    R4_S_WAIT_KMCNT      4                          ; wait for Bank B only
    Q2_SMEM_2TOK_BANK    10, 11, 64, 68, 76, 80

    SLOAD_X_BLK          32, %1, 64, 68             ; Bank B: tok 6 (in flight!)
    SLOAD_X_BLK          34, %1, 76, 80             ; Bank B: tok 7 (in flight!)
    R4_S_WAIT_KMCNT      4                          ; wait for Bank A only
    Q2_SMEM_2TOK_BANK    12, 13, 40, 44, 52, 56

    R4_S_WAIT_KMCNT      0                          ; wait for Bank B
    Q2_SMEM_2TOK_BANK    14, 15, 64, 68, 76, 80
%endmacro

    ; --- Load kernargs ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (chunk id)
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=p_val, s[6:7]=p_idx, s[8:9]=W_2bit, s[10:11]=x0
    R4_S_LOAD_B128       12, 0, 32                  ; s12=M, s13=n_chunks, s14=x_stride, s15=res
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        16, 2, R_IMM(7)            ; row_base = tgid * 128
    R4_S_CMP_GE_U32      16, 12
    R4_S_CBRANCH_SCC1    .done

    R4_S_MOV_B32_LIT     17, 69632
    R4_S_MUL_I32         18, 2, 17
    R4_S_ADD_CO_U32      8, 8, 18
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)

    ; 8 token x_q8_1 pointers in s[20:21] .. s[34:35]
    R4_S_MOV_B32         20, 10
    R4_S_MOV_B32         21, 11
    R4_S_ADD_CO_U32      22, 20, 14
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)
    R4_S_ADD_CO_U32      24, 22, 14
    R4_S_ADD_CO_CI_U32   25, 23, R_IMM(0)
    R4_S_ADD_CO_U32      26, 24, 14
    R4_S_ADD_CO_CI_U32   27, 25, R_IMM(0)
    R4_S_ADD_CO_U32      28, 26, 14
    R4_S_ADD_CO_CI_U32   29, 27, R_IMM(0)
    R4_S_ADD_CO_U32      30, 28, 14
    R4_S_ADD_CO_CI_U32   31, 29, R_IMM(0)
    R4_S_ADD_CO_U32      32, 30, 14
    R4_S_ADD_CO_CI_U32   33, 31, R_IMM(0)
    R4_S_ADD_CO_U32      34, 32, 14
    R4_S_ADD_CO_CI_U32   35, 33, R_IMM(0)

    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(1), 0             ; v2 = tid * 2
    R4_V_MOV_B32_LIT     26, 0xBFC00000             ; v26 = -1.5f

%assign _t 0
%rep 8
    R4_V_MOV_B32_E32     (8 + _t), R_IMM(0)
%assign _t (_t + 1)
%endrep

    ; Prefetch group 0: scale -> v27, codes_lo -> v4..v7, codes_hi -> v28..v31
    R4_GLOBAL_LOAD_U16   27, 2, 8, 0
    R4_GLOBAL_LOAD_B128  4,  1, 8, 256
    R4_GLOBAL_LOAD_B128  28, 1, 8, 2304

    R4_S_MOV_B32_LIT     19, 0x03030303
    R4_S_MOV_B32_LIT     36, 4352
    R4_S_MOV_B32_LIT     37, 160
    R4_S_MOV_B32         38, R_IMM(0)               ; g = 0

.g_loop:
    R4_S_WAIT_LOADCNT    0
    R4_V_CVT_F32_F16_E32 3, R_VSRC(27)              ; scale from v27 -> v3 (AFTER wait!)

    UNPACK_64B_TO_8      4, 5
    EVAL_8TOK_BLK        0

    UNPACK_64B_TO_8      6, 7
    EVAL_8TOK_BLK        40

    UNPACK_64B_TO_8      28, 29
    EVAL_8TOK_BLK        80

    UNPACK_64B_TO_8      30, 31

    ; Prefetch group g+1 into v27, v4..v7, v28..v31 (v3 & v16..v23 stay intact!)
    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(16)
    R4_S_CBRANCH_SCC0    .no_gpf
    R4_S_ADD_CO_U32      8, 8, 36
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_GLOBAL_LOAD_U16   27, 2, 8, 0
    R4_GLOBAL_LOAD_B128  4,  1, 8, 256
    R4_GLOBAL_LOAD_B128  28, 1, 8, 2304
.no_gpf:

    EVAL_8TOK_BLK        120

    R4_S_ADD_CO_U32      20, 20, 37
    R4_S_ADD_CO_CI_U32   21, 21, R_IMM(0)
    R4_S_ADD_CO_U32      22, 22, 37
    R4_S_ADD_CO_CI_U32   23, 23, R_IMM(0)
    R4_S_ADD_CO_U32      24, 24, 37
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_ADD_CO_U32      26, 26, 37
    R4_S_ADD_CO_CI_U32   27, 27, R_IMM(0)
    R4_S_ADD_CO_U32      28, 28, 37
    R4_S_ADD_CO_CI_U32   29, 29, R_IMM(0)
    R4_S_ADD_CO_U32      30, 30, 37
    R4_S_ADD_CO_CI_U32   31, 31, R_IMM(0)
    R4_S_ADD_CO_U32      32, 32, 37
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_S_ADD_CO_U32      34, 34, 37
    R4_S_ADD_CO_CI_U32   35, 35, R_IMM(0)

    R4_S_CMP_LT_U32      38, R_IMM(16)
    R4_S_CBRANCH_SCC1    .g_loop

    ; --- 1-Barrier Wave32 DPP Argmax for all 8 tokens (replaces 28-barrier LDS tree!) ---
    R4_V_ADD_NC_U32_E32  16, 16, 0                  ; v16 = global row idx = row_base + tid
    R4_V_MOV_B32_LIT     17, 0xF1000000             ; -inf sentinel for OOB rows
    R4_V_CMP_GT_U32_E32  12, 16
%assign _t 0
%rep 8
    R4_V_CNDMASK_B32_E32 (8 + _t), R_VSRC(17), (8 + _t)
%assign _t (_t + 1)
%endrep

    ; v1 = lane (0..31), v2 = wave (0..3), v3 = wave * 4 (LDS byte offset for lane 0)
    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_LSHLREV_B32_E32 3, R_IMM(2),  2

    ; Precompute 5 ds_bpermute lane-xor addresses in v24..v28
    R4_V_XOR_B32_E32     24, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 24, R_IMM(2),  24
    R4_V_XOR_B32_E32     25, R_IMM(8),  1
    R4_V_LSHLREV_B32_E32 25, R_IMM(2),  25
    R4_V_XOR_B32_E32     26, R_IMM(4),  1
    R4_V_LSHLREV_B32_E32 26, R_IMM(2),  26
    R4_V_XOR_B32_E32     27, R_IMM(2),  1
    R4_V_LSHLREV_B32_E32 27, R_IMM(2),  27
    R4_V_XOR_B32_E32     28, R_IMM(1),  1
    R4_V_LSHLREV_B32_E32 28, R_IMM(2),  28

    ; Reduce each of the 8 tokens across Wave32 (5 steps) and store wave winner to LDS
    ; LDS layout: val[t * 4 + wave] at offset t*16, idx[t * 4 + wave] at offset 128 + t*16
%assign _t 0
%rep 8
    R4_V_MOV_B32_E32     20, R_VSRC(8 + _t)
    R4_V_MOV_B32_E32     21, R_VSRC(16)
%assign _s 0
%rep 5
    R4_DS_BPERMUTE_B32   22, (24 + _s), 20
    R4_DS_BPERMUTE_B32   23, (24 + _s), 21
    R4_S_WAIT_DSCNT      0
    R4_V_CMP_GT_F32_E32  R_VSRC(22), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 22
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 23
%assign _s (_s + 1)
%endrep
    ; Lane 0 of each wave stores (max_val, max_idx) to LDS
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_DS_STORE_B32      3, 20, (_t * 16)
    R4_DS_STORE_B32      3, 21, (128 + _t * 16)
    R4_S_MOV_B32         S_EXEC_LO, 28
%assign _t (_t + 1)
%endrep

    ; SINGLE barrier across all 4 waves for ALL 8 tokens!
    R4_S_WAIT_DSCNT      0
    R4_S_BARRIER

    ; Lanes 0..7 (1 lane per token) reduce the 4 wave winners and write global partials!
    R4_V_CMP_GT_U32_E32  R_IMM(8), 0
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .done

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 0             ; v3 = tok * 16 (LDS offset)
    R4_DS_LOAD_B32       20, 3, 0                   ; wave 0 val
    R4_DS_LOAD_B32       21, 3, 128                 ; wave 0 idx
    R4_DS_LOAD_B32       22, 3, 4                   ; wave 1 val
    R4_DS_LOAD_B32       23, 3, 132                 ; wave 1 idx
    R4_DS_LOAD_B32       24, 3, 8                   ; wave 2 val
    R4_DS_LOAD_B32       25, 3, 136                 ; wave 2 idx
    R4_DS_LOAD_B32       26, 3, 12                  ; wave 3 val
    R4_DS_LOAD_B32       27, 3, 140                 ; wave 3 idx
    R4_S_WAIT_DSCNT      0

    R4_V_CMP_GT_F32_E32  R_VSRC(22), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 22
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 23

    R4_V_CMP_GT_F32_E32  R_VSRC(26), 24
    R4_V_CNDMASK_B32_E32 24, R_VSRC(24), 26
    R4_V_CNDMASK_B32_E32 25, R_VSRC(25), 27

    R4_V_CMP_GT_F32_E32  R_VSRC(24), 20
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 24
    R4_V_CNDMASK_B32_E32 21, R_VSRC(21), 25

    ; Global store offset = (tok * n_chunks + tgid) * 4
    R4_V_MUL_LO_U32      22, R_VSRC(0), 13          ; tok * n_chunks
    R4_V_ADD_NC_U32_E32  22, 2, 22                  ; + tgid
    R4_V_LSHLREV_B32_E32 22, R_IMM(2), 22           ; * 4
    R4_GLOBAL_STORE_B32  22, 20, 4, 0
    R4_GLOBAL_STORE_B32  22, 21, 6, 0

.done:
    R4_S_ENDPGM
