; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4-exl3/kernels/k_exl3_moe_fwht_q8_b8.asm - RDNA4 (gfx1201) 512-WG
;   Double-Buffered Pre-Transform FWHT128(x_f32 * exp_suh) -> INT8 + FP32 amax
;   for Deduplicated MoE Gate & Up!
;
; Launch: block_x = 256, grid_x = 512 * 256, lds_bytes = 0
;   tgid = (u << 3) | (pass << 2) | kb_grp  (u=0..63, pass=0..1, kb_grp=0..3)
;   Each WG processes 4 kb blocks (kb = kb_grp*4 .. kb_grp*4+3) with prefetched loads!
; VGPRs: 44 (v0..v43)
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "exl3_isa.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 44, 0, 0x80
times (256 - 64) db 0

%macro FWHT_DPP_SCRATCH 2
    R4_V_LSHLREV_B32_E32 34, R_IMM(%2), 1
%if %2 != 31
    R4_V_AND_B32_E32     34, 24, 34
%endif
    R4_V_XOR_B32_E32     28, R_VSRC(34), 24
    R4_V_XOR_B32_E32     29, R_VSRC(34), 25
    R4_V_XOR_B32_E32     30, R_VSRC(34), 26
    R4_V_XOR_B32_E32     31, R_VSRC(34), 27
    R4_V_ADD_F32_DPP     24, 24, 28, %1
    R4_V_ADD_F32_DPP     25, 25, 29, %1
    R4_V_ADD_F32_DPP     26, 26, 30, %1
    R4_V_ADD_F32_DPP     27, 27, 31, %1
%endmacro

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid (0..511)
    R4_S_LSHR_B32        3, 2, R_IMM(3)             ; s3 = u (0..63)
    R4_S_LSHR_B32        19, 2, R_IMM(2)
    R4_S_AND_B32         19, 19, R_IMM(1)           ; s19 = pass (0=gate, 1=up)
    R4_S_AND_B32         33, 2, R_IMM(3)            ; s33 = kb_grp (0..3)

    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=x, s[6:7]=g_suh, s[8:9]=u_suh, s[10:11]=uniq_ids
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=uniq_mask, s[14:15]=out_preq
    R4_S_WAIT_KMCNT      0

    R4_S_LSHL_B32        20, 3, R_IMM(2)
    R4_S_ADD_CO_U32      10, 10, 20
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 20
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B32        16, 10, 0                  ; s16 = e
    R4_S_LOAD_B32        17, 12, 0                  ; s17 = mask
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     20, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      16, 20
    R4_S_CBRANCH_SCC1    .done
    R4_S_CMP_EQ_U32      17, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done

    R4_V_AND_B32_E32     1, R_IMM(31), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(5),  0
    R4_V_READFIRSTLANE_B32 18, 2                    ; s18 = wave (0..7)

    R4_S_BITCMP1_B32     17, 18
    R4_S_CBRANCH_SCC0    .done

    ; Select gate_suh or up_suh -> s[6:7], advance by e * 4096 + kb_grp * 1024
    R4_S_CMP_EQ_U32      19, R_IMM(0)
    R4_S_CBRANCH_SCC1    .suh_g
    R4_S_MOV_B32         6, 8
    R4_S_MOV_B32         7, 9
.suh_g:
    R4_S_LSHL_B32        20, 16, R_IMM(12)          ; e * 4096
    R4_S_LSHL_B32        21, 33, R_IMM(10)          ; kb_grp * 1024 (4 * 256)
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_ADD_CO_U32      6, 6, 20
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Advance x_f32 by wave * 8192 + kb_grp * 2048
    R4_S_LSHL_B32        20, 18, R_IMM(13)
    R4_S_LSHL_B32        21, 33, R_IMM(11)          ; kb_grp * 2048 (4 * 512)
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_ADD_CO_U32      4, 4, 20
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; idx = (u << 1) | pass = tgid >> 2
    R4_S_LSHR_B32        34, 2, R_IMM(2)            ; s34 = idx (0..127)

    ; out_q8 base -> s[10:11] = out_preq + idx * 16384 + kb_grp * 4096
    R4_S_LSHL_B32        20, 34, R_IMM(14)
    R4_S_LSHL_B32        21, 33, R_IMM(12)          ; kb_grp * 4096 (4 * 1024)
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_ADD_CO_U32      10, 14, 20
    R4_S_ADD_CO_CI_U32   11, 15, R_IMM(0)

    ; out_amax base -> s[12:13] = out_preq + 0x200000 + idx * 512 + kb_grp * 128 + wave * 4
    R4_S_MOV_B32_LIT     20, 0x200000
    R4_S_LSHL_B32        21, 34, R_IMM(9)
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_LSHL_B32        21, 33, R_IMM(7)           ; kb_grp * 128 (4 * 32)
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_LSHL_B32        21, 18, R_IMM(2)           ; wave * 4
    R4_S_ADD_CO_U32      20, 20, 21
    R4_S_ADD_CO_U32      12, 14, 20
    R4_S_ADD_CO_CI_U32   13, 15, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     24, 0x80000000
    R4_S_MOV_B32_LIT     25, 0x7FFFFFFF
    R4_S_MOV_B32_LIT     26, 0x42FDFF7D
    R4_S_MOV_B32_LIT     27, 0x2B8CBCCC
    R4_S_MOV_B32_LIT     28, 0x00000400
    R4_S_MOV_B32_LIT     29, 0x05040100
    R4_S_MOV_B32_LIT     30, 512
    R4_S_MOV_B32_LIT     31, 256
    R4_S_MOV_B32_LIT     32, 1024

    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 1
    R4_V_LSHLREV_B32_E32 4, R_IMM(3), 1
    R4_V_XOR_B32_E32     35, R_IMM(16), 1
    R4_V_LSHLREV_B32_E32 35, R_IMM(2), 35

    R4_V_LSHRREV_B32_E32 36, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 36, R_IMM(7), 36
    R4_S_LSHL_B32        21, 18, R_IMM(4)
    R4_V_ADD_NC_U32_E32  36, 21, 36
    R4_V_AND_B32_E32     37, R_IMM(3), 1
    R4_V_LSHLREV_B32_E32 37, R_IMM(2), 37
    R4_V_ADD_NC_U32_E32  36, R_VSRC(36), 37
    R4_V_MOV_B32_E32     37, R_IMM(0)

    ; Prefetch kb 0 into v38..v41 (x_f32) and v42..v43 (suh)
    R4_GLOBAL_LOAD_B128  38, 3, 4, 0
    R4_GLOBAL_LOAD_B64   42, 4, 6, 0
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 31
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    R4_S_MOV_B32         22, R_IMM(4)               ; 4 kb blocks per WG

.kb_lp:
    R4_S_WAIT_LOADCNT    0
    R4_V_MOV_B32_E32     24, R_VSRC(38)
    R4_V_MOV_B32_E32     25, R_VSRC(39)
    R4_V_MOV_B32_E32     26, R_VSRC(40)
    R4_V_MOV_B32_E32     27, R_VSRC(41)
    R4_V_MOV_B32_E32     28, R_VSRC(42)
    R4_V_MOV_B32_E32     29, R_VSRC(43)

    ; Prefetch next kb while doing FWHT128 + quantize!
    R4_S_CMP_EQ_U32      22, R_IMM(1)
    R4_S_CBRANCH_SCC1    .no_pf
    R4_GLOBAL_LOAD_B128  38, 3, 4, 0
    R4_GLOBAL_LOAD_B64   42, 4, 6, 0
    R4_S_ADD_CO_U32      4, 4, 30
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 31
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
.no_pf:

    R4_V_LSHRREV_B32_E32 30, R_IMM(16), 28
    R4_V_LSHRREV_B32_E32 31, R_IMM(16), 29
    R4_V_CVT_F32_F16_E32 28, R_VSRC(28)
    R4_V_CVT_F32_F16_E32 30, R_VSRC(30)
    R4_V_CVT_F32_F16_E32 29, R_VSRC(29)
    R4_V_CVT_F32_F16_E32 31, R_VSRC(31)

    R4_V_MUL_F32_E32     24, R_VSRC(28), 24
    R4_V_MUL_F32_E32     25, R_VSRC(30), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(31), 27

    R4_V_ADD_F32_E32     28, R_VSRC(24), 25
    R4_V_SUB_F32_E32     29, R_VSRC(24), 25
    R4_V_ADD_F32_E32     30, R_VSRC(26), 27
    R4_V_SUB_F32_E32     31, R_VSRC(26), 27
    R4_V_ADD_F32_E32     24, R_VSRC(28), 30
    R4_V_ADD_F32_E32     25, R_VSRC(29), 31
    R4_V_SUB_F32_E32     26, R_VSRC(28), 30
    R4_V_SUB_F32_E32     27, R_VSRC(29), 31
    FWHT_DPP_SCRATCH     0x00B1, 31
    FWHT_DPP_SCRATCH     0x004E, 30
    FWHT_DPP_SCRATCH     0x0164, 29
    FWHT_DPP_SCRATCH     0x0168, 28
    R4_DS_BPERMUTE_B32   28, 35, 24
    R4_DS_BPERMUTE_B32   29, 35, 25
    R4_DS_BPERMUTE_B32   30, 35, 26
    R4_DS_BPERMUTE_B32   31, 35, 27
    R4_V_LSHLREV_B32_E32 34, R_IMM(27), 1
    R4_V_AND_B32_E32     34, 24, 34
    R4_V_XOR_B32_E32     24, R_VSRC(34), 24
    R4_V_XOR_B32_E32     25, R_VSRC(34), 25
    R4_V_XOR_B32_E32     26, R_VSRC(34), 26
    R4_V_XOR_B32_E32     27, R_VSRC(34), 27
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     24, R_VSRC(28), 24
    R4_V_ADD_F32_E32     25, R_VSRC(29), 25
    R4_V_ADD_F32_E32     26, R_VSRC(30), 26
    R4_V_ADD_F32_E32     27, R_VSRC(31), 27

    R4_V_AND_B32_E32     28, 25, 24
    R4_V_AND_B32_E32     29, 25, 25
    R4_V_AND_B32_E32     30, 25, 26
    R4_V_AND_B32_E32     31, 25, 27
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 30, R_VSRC(30), 31
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 30
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x00B1
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x004E
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x0164
    R4_V_MAX_NUM_F32_DPP 28, 28, 28, 0x0168
    R4_DS_BPERMUTE_B32   29, 35, 28
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 28, R_VSRC(28), 29
    R4_V_MAX_NUM_F32_E32 28, 27, 28

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 23, S_VCC_LO
    R4_GLOBAL_STORE_B32  37, 28, 12, 0
    R4_S_MOV_B32         S_EXEC_LO, 23

    R4_V_RCP_F32_E32     29, R_VSRC(28)
    R4_V_MUL_F32_E32     29, 26, 29
    R4_V_MUL_F32_E32     24, R_VSRC(29), 24
    R4_V_MUL_F32_E32     25, R_VSRC(29), 25
    R4_V_MUL_F32_E32     26, R_VSRC(29), 26
    R4_V_MUL_F32_E32     27, R_VSRC(29), 27
    R4_V_RNDNE_F32_E32   24, R_VSRC(24)
    R4_V_RNDNE_F32_E32   25, R_VSRC(25)
    R4_V_RNDNE_F32_E32   26, R_VSRC(26)
    R4_V_RNDNE_F32_E32   27, R_VSRC(27)
    R4_V_CVT_I32_F32_E32 24, R_VSRC(24)
    R4_V_CVT_I32_F32_E32 25, R_VSRC(25)
    R4_V_CVT_I32_F32_E32 26, R_VSRC(26)
    R4_V_CVT_I32_F32_E32 27, R_VSRC(27)
    R4_V_PERM_B32        30, R_VSRC(25), R_VSRC(24), 28
    R4_V_PERM_B32        31, R_VSRC(27), R_VSRC(26), 28
    R4_V_PERM_B32        30, R_VSRC(31), R_VSRC(30), 29
    R4_GLOBAL_STORE_B32  36, 30, 10, 0

    R4_S_ADD_CO_U32      10, 10, 32
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, R_IMM(32)
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_SUB_CO_U32      22, 22, R_IMM(1)
    R4_S_CMP_EQ_U32      22, R_IMM(0)
    R4_S_CBRANCH_SCC0    .kb_lp

.done:
    R4_S_ENDPGM
