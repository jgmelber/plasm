; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_moe_dn_q6k_r4.asm - RDNA4 (gfx1201) R=4 MoE Down Q6_K (B=4)
; High-throughput B=4 kernel (K=512 = 2 super-blocks):
;   - R=4 rows/WG -> 512 WGs (8 WGs/CU across 64 CUs)
;   - 16 lanes/SB -> each lane maps to ONE exact 16-elem scale sub-block!
;   - ZERO sb_loop AND ZERO half_loop: entire K=512 in ONE pass!
;   - global_load_b128 for Q6_K ql, Q6_K qh, and Q8_1 qx
;   - x_q8 & topk_w preloaded ONCE per expert, reused across all 4 rows
;   - Double-buffered staggered s_wait_loadcnt 4 across rows R0, R1, R2, R3
;   - 64 VGPRs (16 waves/SIMD max occupancy, 0 LDS)
;
; Kernarg (64B) - identical ABI to k_moe_dn_q6k.asm.
; Launch: block_x = 32, grid_x = 512 * 32
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

RDNA4_KERNEL_DESC 256, 64, 0, 64, 0, 0x80
times (256 - 64) db 0

; Compute 1 Q6_K row (K=512, 2 SBs in wave) from ql(QL..QL+3), qh(QH..QH+3), sc(SC), d(D)
; against preloaded x_q8: dx=v10, qx=v11..v14, topk_w=s47.
; Accumulates into acc_v. Clobbers SC, D, v42..v45.
%macro Q6K_DN_R4_COMPUTE 5          ; QL_vbase, QH_vbase, SC_v, D_v, acc_v
    R4_V_CVT_F32_F16_E32 %4, R_VSRC(%4)             ; d (f32)
    R4_V_CVT_F32_I32_E32 %3, R_VSRC(%3)             ; sc (f32)
    R4_V_MUL_F32_E32     %3, R_VSRC(%4), %3         ; d * sc
    R4_V_MUL_F32_E32     %3, R_VSRC(%3), 10         ; d * sc * dx
    R4_V_MUL_F32_E32     %3, 47, %3                 ; d * sc * dx * topk_w

    ; Unpack 4 dwords (16 elements) -> 4x dot4 into ONE i32 acc v45
%assign _i 0
%rep 4
    R4_V_LSHRREV_B32_E32 42, R_VSRC(7), (%1 + _i)
    R4_V_AND_B32_E32     42, 50, 42
    R4_V_LSHRREV_B32_E32 43, R_VSRC(8), (%2 + _i)
    R4_V_AND_B32_E32     43, 51, 43
    R4_V_LSHLREV_B32_E32 43, R_IMM(4), 43
    R4_V_OR_B32_E32      42, R_VSRC(42), 43

    R4_V_XOR_B32_E32     43, 52, 42
    R4_V_AND_B32_E32     43, 52, 43
    R4_V_LSHLREV_B32_E32 44, R_IMM(1), 43
    R4_V_OR_B32_E32      44, R_VSRC(43), 44
    R4_V_LSHLREV_B32_E32 43, R_IMM(2), 43
    R4_V_OR_B32_E32      43, R_VSRC(44), 43
    R4_V_AND_B32_E32     42, 53, 42
    R4_V_OR_B32_E32      42, R_VSRC(42), 43

    %if _i == 0
        R4_V_DOT4_I32_I8 45, R_VSRC(42), R_VSRC(11 + _i), R_IMM(0)
    %else
        R4_V_DOT4_I32_I8 45, R_VSRC(42), R_VSRC(11 + _i), R_VSRC(45)
    %endif
%assign _i (_i + 1)
%endrep

    R4_V_CVT_F32_I32_E32 45, R_VSRC(45)
    R4_V_FMAC_F32_E32    %5, R_VSRC(%3), 45
%endmacro

; Process 1 active token t (0..3) across ALL 4 rows R0..R3 (s[16:23])
%macro Q6K_DN_R4_TOK 1              ; tok_idx (0..3)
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

    ; Issue x_q8 (2 loads) + R0 (4 loads) + R1 (4 loads) simultaneously!
    R4_GLOBAL_LOAD_B32   10, 5, 48, 0               ; dx
    R4_GLOBAL_LOAD_B128  11, 6, 48, 0               ; qx[0..3]

    R4_GLOBAL_LOAD_B128  16, 1, 16, 0               ; R0 ql -> A
    R4_GLOBAL_LOAD_B128  20, 2, 16, 0               ; R0 qh -> A
    R4_GLOBAL_LOAD_I8    24, 3, 16, 0               ; R0 sc -> A
    R4_GLOBAL_LOAD_U16   25, 4, 16, 0               ; R0 d  -> A

    R4_GLOBAL_LOAD_B128  28, 1, 18, 0               ; R1 ql -> B
    R4_GLOBAL_LOAD_B128  32, 2, 18, 0               ; R1 qh -> B
    R4_GLOBAL_LOAD_I8    36, 3, 18, 0               ; R1 sc -> B
    R4_GLOBAL_LOAD_U16   37, 4, 18, 0               ; R1 d  -> B
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_LOADCNT    4                          ; topk_w + x_q8 + R0 ready!

    Q6K_DN_R4_COMPUTE    16, 20, 24, 25, (48 + (%1) * 4 + 0)

    R4_GLOBAL_LOAD_B128  16, 1, 20, 0               ; R2 -> A
    R4_GLOBAL_LOAD_B128  20, 2, 20, 0
    R4_GLOBAL_LOAD_I8    24, 3, 20, 0
    R4_GLOBAL_LOAD_U16   25, 4, 20, 0
    R4_S_WAIT_LOADCNT    4                          ; R1 ready!

    Q6K_DN_R4_COMPUTE    28, 32, 36, 37, (48 + (%1) * 4 + 1)

    R4_GLOBAL_LOAD_B128  28, 1, 22, 0               ; R3 -> B
    R4_GLOBAL_LOAD_B128  32, 2, 22, 0
    R4_GLOBAL_LOAD_I8    36, 3, 22, 0
    R4_GLOBAL_LOAD_U16   37, 4, 22, 0
    R4_S_WAIT_LOADCNT    4                          ; R2 ready!

    Q6K_DN_R4_COMPUTE    16, 20, 24, 25, (48 + (%1) * 4 + 2)

    R4_S_WAIT_LOADCNT    0                          ; R3 ready!

    Q6K_DN_R4_COMPUTE    28, 32, 36, 37, (48 + (%1) * 4 + 3)
%%skip_t:
%endmacro

    ; --- Prologue & Kernarg Load ---
    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row_grp (0..511)
    R4_S_LOAD_B256       4, 0, 0
    R4_S_LOAD_B256       28, 0, 32
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         40, 6                      ; save W_base
    R4_S_MOV_B32         41, 7
    R4_S_LSHL_B32        42, 2, R_IMM(2)            ; row_base
    R4_S_MOV_B32_LIT     13, 420                    ; row_bytes (2 * 210)
    R4_S_MUL_I32         39, 42, 13                 ; row_base * 420

    R4_S_MOV_B32_LIT     50, 0x0F0F0F0F
    R4_S_MOV_B32_LIT     51, 0x03030303
    R4_S_MOV_B32_LIT     52, 0x20202020
    R4_S_MOV_B32_LIT     53, 0x1F1F1F1F

    ; Zero 16 accumulators (v48..v63)
%assign _v 48
%rep 16
    R4_V_MOV_B32_E32     _v, R_IMM(0)
%assign _v (_v + 1)
%endrep

    ; Per-lane static offsets (16 lanes/SB -> each lane = 1 exact 16-elem scale sub-block!)
    ;   sb = lane >> 4 (0..1), s_idx = lane & 15 (0..15)
    ;   half = s_idx >> 3 (0..1), q_quad = (s_idx >> 1) & 3 (0..3), p = s_idx & 1 (0..1)
    R4_V_LSHRREV_B32_E32 42, R_IMM(4), 0            ; sb (0..1)
    R4_V_AND_B32_E32     43, R_IMM(15), 0           ; s_idx (0..15)
    R4_V_LSHRREV_B32_E32 44, R_IMM(3), 43           ; half (0..1)
    R4_V_LSHRREV_B32_E32 45, R_IMM(1), 43           ; blk = s_idx >> 1 (0..7)
    R4_V_AND_B32_E32     16, R_IMM(3), 45           ; q_quad (0..3)
    R4_V_AND_B32_E32     17, R_IMM(1), 43           ; p (0..1)

    ; sb_w_off = sb * 210 -> v18
    R4_S_MOV_B32_LIT     14, 210
    R4_V_MUL_LO_U32      18, R_VSRC(42), 14

    ; v1 = v_w_ql = sb*210 + half*64 + (q_quad & 1)*32 + p*16
    R4_V_LSHLREV_B32_E32 1, R_IMM(6), 44            ; half * 64
    R4_V_AND_B32_E32     19, R_IMM(1), 16           ; q_quad & 1
    R4_V_LSHLREV_B32_E32 19, R_IMM(5), 19           ; * 32
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 17           ; p * 16
    R4_V_ADD_NC_U32_E32  1, R_VSRC(1), 19
    R4_V_ADD_NC_U32_E32  1, R_VSRC(18), 1

    ; v2 = v_w_qh = sb*210 + 128 + half*32 + p*16
    R4_V_LSHLREV_B32_E32 2, R_IMM(5), 44            ; half * 32
    R4_V_ADD_NC_U32_E32  2, R_VSRC(2), 19           ; + p * 16
    R4_S_MOV_B32_LIT     14, 128
    R4_V_ADD_NC_U32_E32  2, 14, 2
    R4_V_ADD_NC_U32_E32  2, R_VSRC(18), 2

    ; v3 = v_w_sc = sb*210 + 192 + s_idx
    R4_S_MOV_B32_LIT     14, 192
    R4_V_ADD_NC_U32_E32  3, 14, 43
    R4_V_ADD_NC_U32_E32  3, R_VSRC(18), 3

    ; v4 = v_w_d = sb*210 + 208
    R4_S_MOV_B32_LIT     14, 208
    R4_V_ADD_NC_U32_E32  4, 14, 18

    ; v5 = v_x_dx = sb*320 + blk*40, v6 = v_x_qx = v5 + 8 + p*16
    R4_S_MOV_B32_LIT     14, 320
    R4_V_MUL_LO_U32      5, R_VSRC(42), 14
    R4_V_MUL_LO_U32      19, R_VSRC(45), R_IMM(40)
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 19
    R4_V_LSHLREV_B32_E32 19, R_IMM(4), 17           ; p * 16
    R4_V_ADD_NC_U32_E32  6, R_IMM(8), 19
    R4_V_ADD_NC_U32_E32  6, R_VSRC(5), 6

    ; v7 = ql_sh = (q_quad >> 1) * 4, v8 = qh_sh = q_quad * 2
    R4_V_LSHRREV_B32_E32 7, R_IMM(1), 16
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_V_LSHLREV_B32_E32 8, R_IMM(1), 16

    R4_S_MOV_B32         38, R_IMM(0)               ; u = 0..31

.u_loop:
    R4_S_LSHL_B32        14, 38, R_IMM(2)
    R4_S_ADD_CO_U32      48, 28, 14
    R4_S_ADD_CO_CI_U32   49, 29, R_IMM(0)
    R4_S_LOAD_B32        35, 48, 0
    R4_S_ADD_CO_U32      48, 30, 14
    R4_S_ADD_CO_CI_U32   49, 31, R_IMM(0)
    R4_S_LOAD_B32        36, 48, 0
    R4_S_ADD_CO_U32      48, 32, 14
    R4_S_ADD_CO_CI_U32   49, 33, R_IMM(0)
    R4_S_LOAD_B32        37, 48, 0
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC1    .done_u

    ; Compute 4 row pointers R0..R3 in s[16:23]
    R4_S_MUL_I32         14, 35, 34
    R4_S_ADD_CO_U32      14, 14, 39
    R4_S_ADD_CO_U32      16, 40, 14                 ; R0
    R4_S_ADD_CO_CI_U32   17, 41, R_IMM(0)
    R4_S_ADD_CO_U32      18, 16, 13                 ; R1
    R4_S_ADD_CO_CI_U32   19, 17, R_IMM(0)
    R4_S_ADD_CO_U32      20, 18, 13                 ; R2
    R4_S_ADD_CO_CI_U32   21, 19, R_IMM(0)
    R4_S_ADD_CO_U32      22, 20, 13                 ; R3
    R4_S_ADD_CO_CI_U32   23, 21, R_IMM(0)

    Q6K_DN_R4_TOK        0
    Q6K_DN_R4_TOK        1
    Q6K_DN_R4_TOK        2
    Q6K_DN_R4_TOK        3

    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(32)
    R4_S_CBRANCH_SCC1    .u_loop

.done_u:
    ; Zero-LDS Wave32 DPP reduction across all 16 accumulators (v48..v63)
%assign _v 48
%rep 16
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x00B1
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x004E
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0164
    R4_V_ADD_F32_DPP     _v, _v, _v, 0x0168
%assign _v (_v + 1)
%endrep
    R4_V_MOV_B32_E32     42, R_IMM(64)
%assign _i 0
%rep 16
    R4_DS_BPERMUTE_B32   (16 + _i), 42, (48 + _i)
%assign _i (_i + 1)
%endrep
    R4_S_WAIT_DSCNT      0
%assign _i 0
%rep 16
    R4_V_ADD_F32_E32     (48 + _i), R_VSRC(48 + _i), (16 + _i)
%assign _i (_i + 1)
%endrep

    ; Lane 0 stores ACT_MOE_OUT[t=0..3, row_base + 0..3] (stride 8192B/tok)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 14, S_VCC_LO
    R4_S_LSHL_B32        18, 42, R_IMM(2)
    R4_S_ADD_CO_U32      4, 4, 18
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_MOV_B32_E32     43, R_IMM(0)
%assign _t 0
%rep 4
    R4_GLOBAL_STORE_B32  43, (48 + _t * 4 + 0), 4, (_t * 8192 + 0)
    R4_GLOBAL_STORE_B32  43, (48 + _t * 4 + 1), 4, (_t * 8192 + 4)
    R4_GLOBAL_STORE_B32  43, (48 + _t * 4 + 2), 4, (_t * 8192 + 8)
    R4_GLOBAL_STORE_B32  43, (48 + _t * 4 + 3), 4, (_t * 8192 + 12)
%assign _t (_t + 1)
%endrep
    R4_S_ENDPGM
