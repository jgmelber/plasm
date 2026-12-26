; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; muse_glimmer/kernels/k_gqa_gate_q8.asm
; Continuous-Batching Multi-Slot GQA SDPA (32 Q / 2 KV, HD=128, F16 KV!)
; + SWA-2048 Ring / Global Full Causal + Sigmoid Output Gate + inline Q8_1!
;
; 1 Wave32 (32 lanes, 0 LDS, 0 barriers!) per (row, h):
;   - row = tgid >> 5, h = tgid & 31, kvh = h >> 4 (0 or 1)
;   - Reads {cur_pos, slot_id} from row_meta[row]
;   - Loads FP16 K & V from slot_id's KV cache (64B coalesced U16 loads!)
;   - 100% batch-invariant across parallel requests & prefill chunks!
;
; Kernarg (48B):
;   +0x00: u64 out_q8       (Q8_1[B, 128], stride 5120 B)
;   +0x08: u64 qkvg         (float[B, 8704], Q at +0, Gate at +18432, stride 34816 B)
;   +0x10: u64 K_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x18: u64 V_cache      (fp16[MAX_SLOTS, cap, 2, 128])
;   +0x20: u64 row_meta     ({u32 pos, u32 slot}[B])
;   +0x28: u32 is_swa
;   +0x2C: u32 slot_bytes   (bytes per slot in K_cache/V_cache)
; Launch: block_x = 32, grid_x = B * 32 * 32, lds_bytes = 0
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"
%include "q8_1_inline.inc"
%include "mg_tp.inc"

RDNA4_KERNEL_DESC 256, 48, 0, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkvg, s[8:9]=Kc, s[10:11]=Vc
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=row_meta, s14=is_swa, s15=slot_bytes
    R4_S_WAIT_KMCNT      0

    R4_S_LSHR_B32        16, 2, R_IMM(MG_L_QSH)     ; s16 = row = tgid >> 5
    R4_S_AND_B32         17, 2, R_IMM(MG_LNQ - 1)   ; s17 = h = tgid & 31
    R4_S_LSHR_B32        18, 17, R_IMM(4)           ; s18 = kvh = h >> 4 (0 or 1)

    ; Load {cur_pos (s20), slot_id (s21)} from row_meta + row * 8
    R4_S_LSHL_B32        19, 16, R_IMM(3)
    R4_S_ADD_CO_U32      12, 12, 19
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LOAD_B64        20, 12, 0                  ; s20 = cur_pos, s21 = slot_id
    R4_S_WAIT_KMCNT      0

    ; Offset out_q8 += row * 5120
    R4_S_MOV_B32_LIT     19, MG_L_ATTN_Q8_STRIDE
    R4_S_MUL_I32         19, 16, 19
    R4_S_ADD_CO_U32      4, 4, 19
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)

    ; Offset qkvg += row * 34816 + h * 512 -> Q_ptr in s[6:7], Gate_ptr in s[22:23]
    R4_S_MOV_B32_LIT     19, MG_L_QKVG_STRIDE
    R4_S_MUL_I32         19, 16, 19
    R4_S_LSHL_B32        24, 17, R_IMM(9)           ; h * 512
    R4_S_ADD_CO_U32      19, 19, 24
    R4_S_ADD_CO_U32      6, 6, 19
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)             ; s[6:7] = Q[row, h]
    R4_S_MOV_B32_LIT     19, MG_L_G_OFF             ; 4608 * 4
    R4_S_ADD_CO_U32      22, 6, 19
    R4_S_ADD_CO_CI_U32   23, 7, R_IMM(0)            ; s[22:23] = Gate[row, h]

    ; Offset K_cache, V_cache by slot_id * slot_bytes + kvh * 256 (FP16!)
    R4_S_MUL_I32         19, 21, 15                 ; slot_id * slot_bytes
    R4_S_LSHL_B32        24, 18, R_IMM(8)           ; kvh * 256
    R4_S_ADD_CO_U32      19, 19, 24
    R4_S_ADD_CO_U32      8, 8, 19
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; v1 = lane * 4 (F32 Q/Gate offset), v24 = lane * 2 (F16 KV offset!)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 24, R_IMM(1), 0

    ; Load Q[row, h, l + {0,32,64,96}] -> v10..v13
    R4_GLOBAL_LOAD_B32   10, 1, 6, 0
    R4_GLOBAL_LOAD_B32   11, 1, 6, 128
    R4_GLOBAL_LOAD_B32   12, 1, 6, 256
    R4_GLOBAL_LOAD_B32   13, 1, 6, 384

    ; Compute t_start (s24) and t_end_incl = cur_pos (s20)
    R4_S_MOV_B32         24, R_IMM(0)
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .t_init_done
    R4_S_MOV_B32_LIT     19, 2048
    R4_S_CMP_GE_U32      20, 19
    R4_S_CBRANCH_SCC0    .t_init_done
    R4_S_MOV_B32_LIT     19, 2047
    R4_S_SUB_CO_U32      24, 20, 19                 ; t_start = cur_pos - 2047
.t_init_done:

    ; Initialize O[0..3] = 0 (v14..v17), m = -2^99 (v18), l_sum = 0 (v19)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    R4_V_MOV_B32_E32     15, R_IMM(0)
    R4_V_MOV_B32_E32     16, R_IMM(0)
    R4_V_MOV_B32_E32     17, R_IMM(0)
    R4_V_MOV_B32_LIT     18, 0xF1000000
    R4_V_MOV_B32_E32     19, R_IMM(0)
    R4_S_MOV_B32_LIT     25, 4095                   ; SWA 4096-entry ring mask (strict 2048 window!)
    R4_S_WAIT_LOADCNT    0

.t_loop:
    ; cache_slot = is_swa ? (t & 4095) : t; byte_off = cache_slot * 512
    R4_S_MOV_B32         26, 24
    R4_S_CMP_EQ_U32      14, R_IMM(0)
    R4_S_CBRANCH_SCC1    .no_wrap
    R4_S_AND_B32         26, 26, 25
.no_wrap:
    R4_S_LSHL_B32        26, 26, R_IMM(MG_L_KV_SH)  ; cache_slot * 512 (FP16!)
    R4_S_ADD_CO_U32      28, 8, 26                  ; K_ptr
    R4_S_ADD_CO_CI_U32   29, 9, R_IMM(0)
    R4_S_ADD_CO_U32      30, 10, 26                 ; V_ptr
    R4_S_ADD_CO_CI_U32   31, 11, R_IMM(0)

    ; Coalesced 64B U16 loads of FP16 K[0..3] and V[0..3]
    R4_GLOBAL_LOAD_U16   2, 24, 28, 0
    R4_GLOBAL_LOAD_U16   3, 24, 28, 64
    R4_GLOBAL_LOAD_U16   4, 24, 28, 128
    R4_GLOBAL_LOAD_U16   5, 24, 28, 192
    R4_GLOBAL_LOAD_U16   6, 24, 30, 0
    R4_GLOBAL_LOAD_U16   7, 24, 30, 64
    R4_GLOBAL_LOAD_U16   8, 24, 30, 128
    R4_GLOBAL_LOAD_U16   9, 24, 30, 192
    R4_S_WAIT_LOADCNT    0

    R4_V_CVT_F32_F16_E32 2, R_VSRC(2)
    R4_V_CVT_F32_F16_E32 3, R_VSRC(3)
    R4_V_CVT_F32_F16_E32 4, R_VSRC(4)
    R4_V_CVT_F32_F16_E32 5, R_VSRC(5)
    R4_V_CVT_F32_F16_E32 6, R_VSRC(6)
    R4_V_CVT_F32_F16_E32 7, R_VSRC(7)
    R4_V_CVT_F32_F16_E32 8, R_VSRC(8)
    R4_V_CVT_F32_F16_E32 9, R_VSRC(9)

    ; dot = sum(Q * K)
    R4_V_MUL_F32_E32     20, R_VSRC(10), 2
    R4_V_FMAC_F32_E32    20, R_VSRC(11), 3
    R4_V_FMAC_F32_E32    20, R_VSRC(12), 4
    R4_V_FMAC_F32_E32    20, R_VSRC(13), 5
    R4_WAVE32_SUM_F32    20, 21
    R4_V_READFIRSTLANE_B32 27, 20
    R4_V_MOV_B32_E32     20, 27
    R4_V_MUL_F32_LIT     20, 0x3DB504F3, 20

    ; Online softmax
    R4_V_MAX_NUM_F32_E32 21, R_VSRC(18), 20
    R4_V_SUB_F32_E32     22, R_VSRC(18), 21
    R4_V_MUL_F32_LIT     22, 0x3FB8AA3B, 22
    R4_V_EXP_F32_E32     22, R_VSRC(22)             ; alpha
    R4_V_SUB_F32_E32     23, R_VSRC(20), 21
    R4_V_MUL_F32_LIT     23, 0x3FB8AA3B, 23
    R4_V_EXP_F32_E32     23, R_VSRC(23)             ; p
    R4_V_MUL_F32_E32     19, R_VSRC(19), 22
    R4_V_ADD_F32_E32     19, R_VSRC(19), 23
    R4_V_MOV_B32_E32     18, R_VSRC(21)

    ; O[0..3] = O[0..3] * alpha + p * V[0..3]
    R4_V_MUL_F32_E32     14, R_VSRC(14), 22
    R4_V_FMAC_F32_E32    14, R_VSRC(23), 6
    R4_V_MUL_F32_E32     15, R_VSRC(15), 22
    R4_V_FMAC_F32_E32    15, R_VSRC(23), 7
    R4_V_MUL_F32_E32     16, R_VSRC(16), 22
    R4_V_FMAC_F32_E32    16, R_VSRC(23), 8
    R4_V_MUL_F32_E32     17, R_VSRC(17), 22
    R4_V_FMAC_F32_E32    17, R_VSRC(23), 9

    R4_S_ADD_CO_U32      24, 24, R_IMM(1)
    R4_S_CMP_GE_U32      20, 24
    R4_S_CBRANCH_SCC1    .t_loop

    ; Normalize O[0..3], multiply by sigmoid(Gate[0..3]), inline Q8_1 quantize!
    R4_V_RCP_F32_E32     19, R_VSRC(19)
    R4_GLOBAL_LOAD_B32   2, 1, 22, 0
    R4_GLOBAL_LOAD_B32   3, 1, 22, 128
    R4_GLOBAL_LOAD_B32   4, 1, 22, 256
    R4_GLOBAL_LOAD_B32   5, 1, 22, 384
    R4_S_WAIT_LOADCNT    0

    R4_S_LSHL_B32        19, 17, R_IMM(7)           ; h * 128
    R4_V_ADD_NC_U32_E32  6, 19, 0                   ; v6 = gid = h*128 + lane

%macro GATE_QUANT_J 2
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), 19
    R4_V_MUL_F32_LIT     %2, 0xBFB8AA3B, %2
    R4_V_EXP_F32_E32     %2, R_VSRC(%2)
    R4_V_ADD_F32_E32     %2, R_F1, %2
    R4_V_RCP_F32_E32     %2, R_VSRC(%2)
    R4_V_MUL_F32_E32     %1, R_VSRC(%1), %2
    WAVE32_QUANT_Q8_1    %1, 6, 4, 20, 24
    R4_V_ADD_NC_U32_E32  6, R_IMM(32), 6
%endmacro

    GATE_QUANT_J         14, 2
    GATE_QUANT_J         15, 3
    GATE_QUANT_J         16, 4
    GATE_QUANT_J         17, 5

    R4_S_ENDPGM
