; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT
; k_cb_kv_dequant_bf16_ergo.asm: FP8 KV pages -> bf16(e4m3 * scale) scratch pages + bt2 for k_cb_attn_bf16kv_* (red-team
; agy's 32-VGPR version, 12-22). Generated: python3 gen/agy/gen_kv_dequant_bf16_v2.py <dir> k_cb_kv_dequant_bf16_ergo.
; k_cb_kv_dequant_bf16_ergo.asm - Optimized 32-VGPR K/V-overlapped FP8->BF16 KV dequant
bits 64
%include "gfx1250_ext.inc"
    G1250_KERNEL_DESC_FULL 0, 0, 80, 0xe00f0001, 0x00000084, 0x00000010, 0x0408, 0x0000
    R4_S_LOAD_B256 4, 0, 0
    R4_S_LOAD_B256 12, 0, 32
    R4_S_LOAD_B128 20, 0, 64
    R4_S_WAIT_KMCNT 0
    R4_S_MOV_B32 24, S_TTMP9
    R4_S_MOV_B32 32, 6
    R4_S_MOV_B32 33, 7
.find:
    R4_S_LOAD_B128 28, 32, 0
    R4_S_WAIT_KMCNT 0
    R4_S_ADD_CO_U32 34, 30, 29
    R4_S_CMP_LT_U32 24, 34
    R4_S_CBRANCH_SCC1 .found
    R4_S_ADD_CO_U32    32, 32, R_IMM(16)
    R4_S_ADD_CO_CI_U32 33, 33, R_IMM(0)
    R4_S_BRANCH .find
.found:
    R4_S_SUB_CO_U32 35, 24, 30
    R4_S_MUL_I32 37, 28, 23
    R4_S_ADD_CO_U32 37, 37, 35
    R4_S_LSHL_B32 37, 37, R_IMM(2)
    R4_S_ADD_CO_U32    32, 4, 37
    R4_S_ADD_CO_CI_U32 33, 5, R_IMM(0)
    R4_S_LOAD_B32 36, 32, 0
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(3), 0
    R4_V_AND_B32_E32 2, R_IMM(1), 2
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 2
    R4_V_LSHRREV_B32_E32 3, R_IMM(4), 0
    R4_V_ADD_NC_U32_E32 2, R_VSRC(2), 3
    R4_V_LSHLREV_B32_E32 2, R_IMM(2), 2
    R4_S_LSHL_B32 32, 24, R_IMM(13)
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 0
    R4_V_ADD_NC_U32_E32 3, 32, 3
    R4_S_WAIT_KMCNT 0
    R4_S_LSHL_B32 32, 36, R_IMM(12)
    R4_S_LSHR_B32 33, 36, R_IMM(20)
    R4_S_ADD_CO_U32    8, 8, 32
    R4_S_ADD_CO_CI_U32 9, 9, 33
    R4_S_ADD_CO_U32    10, 10, 32
    R4_S_ADD_CO_CI_U32 11, 11, 33
    R4_S_LSHL_B32 32, 36, R_IMM(7)
    R4_S_LSHR_B32 33, 36, R_IMM(25)
    R4_S_ADD_CO_U32    12, 12, 32
    R4_S_ADD_CO_CI_U32 13, 13, 33
    R4_S_ADD_CO_U32    14, 14, 32
    R4_S_ADD_CO_CI_U32 15, 15, 33
    G1250_S_WAIT_ALU 0x0f9f
    G1250_GLOBAL_LOAD_B128 4, 1, 8, 0, 0x08
    G1250_GLOBAL_LOAD_B32 12, 2, 12, 0
    G1250_GLOBAL_LOAD_B128 8, 1, 10, 0, 0x08
    G1250_GLOBAL_LOAD_B32 14, 2, 14, 0
    R4_V_CMP_EQ_U32_E32 R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ .skip_bt2
    R4_V_MOV_B32_E32 16, 37
    R4_V_MOV_B32_E32 17, 24
    G1250_S_WAIT_ALU 0x0f9f
    G1250_GLOBAL_STORE_B32 16, 17, 20, 0
    G1250_S_WAIT_ALU 0xff83
.skip_bt2:
    R4_S_MOV_B32 S_EXEC_LO, 35
    G1250_S_WAIT_LOADCNT 2
    dd 0xd5ee0010, 0x02010104
    dd 0xd5ee0812, 0x02010104
    dd 0xd5ee0014, 0x02010105
    dd 0xd5ee0816, 0x02010105
    dd 0xd5ee0018, 0x02010106
    dd 0xd5ee081a, 0x02010106
    dd 0xd5ee001c, 0x02010107
    dd 0xd5ee081e, 0x02010107
    dd 0xcc284010, 0x1202210c
    dd 0xcc284012, 0x1202250c
    dd 0xcc284014, 0x1202290c
    dd 0xcc284016, 0x12022d0c
    dd 0xcc284018, 0x1202310c
    dd 0xcc28401a, 0x1202350c
    dd 0xcc28401c, 0x1202390c
    dd 0xcc28401e, 0x12023d0c
    dd 0xd76d0010, 0x02022310
    dd 0xd76d0011, 0x02022712
    dd 0xd76d0012, 0x02022b14
    dd 0xd76d0013, 0x02022f16
    dd 0xd76d0014, 0x02023318
    dd 0xd76d0015, 0x0202371a
    dd 0xd76d0016, 0x02023b1c
    dd 0xd76d0017, 0x02023f1e
    G1250_S_WAIT_ALU 0x0f9f
    G1250_GLOBAL_STORE_B128 3, 16, 16, 0, 0x1e
    G1250_GLOBAL_STORE_B128 3, 20, 16, 16, 0x1e
    G1250_S_WAIT_LOADCNT 0
    G1250_S_WAIT_ALU 0xff83
    dd 0xd5ee0010, 0x02010108
    dd 0xd5ee0812, 0x02010108
    dd 0xd5ee0014, 0x02010109
    dd 0xd5ee0816, 0x02010109
    dd 0xd5ee0018, 0x0201010a
    dd 0xd5ee081a, 0x0201010a
    dd 0xd5ee001c, 0x0201010b
    dd 0xd5ee081e, 0x0201010b
    dd 0xcc284010, 0x1202210e
    dd 0xcc284012, 0x1202250e
    dd 0xcc284014, 0x1202290e
    dd 0xcc284016, 0x12022d0e
    dd 0xcc284018, 0x1202310e
    dd 0xcc28401a, 0x1202350e
    dd 0xcc28401c, 0x1202390e
    dd 0xcc28401e, 0x12023d0e
    dd 0xd76d0010, 0x02022310
    dd 0xd76d0011, 0x02022712
    dd 0xd76d0012, 0x02022b14
    dd 0xd76d0013, 0x02022f16
    dd 0xd76d0014, 0x02023318
    dd 0xd76d0015, 0x0202371a
    dd 0xd76d0016, 0x02023b1c
    dd 0xd76d0017, 0x02023f1e
    G1250_S_WAIT_ALU 0x0f9f
    G1250_GLOBAL_STORE_B128 3, 16, 18, 0, 0x1e
    G1250_GLOBAL_STORE_B128 3, 20, 18, 16, 0x1e
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
    times 4096 dd 0xBF800000
