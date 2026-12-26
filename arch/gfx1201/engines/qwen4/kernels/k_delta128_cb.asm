; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_delta128_cb.asm - RDNA4 (gfx1201) Parallel Multi-Slot GDN Step
;
; Continuous-batching twin of k_delta128_b4_fast.asm:
;   - Processes B (1..4) INDEPENDENT slots simultaneously in ONE dispatch!
;   - Grid: B * 256 WGs (tgid = t * 256 + hv * 8 + tile), block_x = 32
;   - Each slot t reads & updates its OWN S_slot[t] in-place using the EXACT
;     same VOPD / DPP / REDUCE_8K_4V floating-point math as k_delta128_b4_fast
;     -> 100% bit-exact batch invariance vs solo N=1 MTP verify!
;
; Exact same 96B kernarg ABI as k_delta128_b4_fast.asm & k_gdn_norm_gate_q8.asm:
;   +0x00: u64 gdn_out_q8_base (stride 5120B per token; consumed by epilogue)
;   +0x08: u64 qkv_conv_base   (stride 32768B per token; pre-norm out[t,hv,j]
;                               written in-place over v at +16384+hv*512+j*4)
;   +0x10: u64 z_base          (stride 49152B per token; consumed by epilogue)
;   +0x18: u64 ba_base         (stride 256B per token)
;   +0x20: u64 unused
;   +0x28: u64 dt_bias         (float[32])
;   +0x30: u64 ssm_a           (float[32])
;   +0x38: u64 ssm_norm        (float[128]; consumed by epilogue)
;   +0x40: u64 S_slot[0]       (slot 0 GDN state, updated in-place)
;   +0x48: u64 S_slot[1]       (slot 1 GDN state, updated in-place)
;   +0x50: u64 S_slot[2]       (slot 2 GDN state, updated in-place)
;   +0x58: u64 S_slot[3]       (slot 3 GDN state, updated in-place)
;
; Launch: block_x = 32, grid_x = B * 256 * 32, lds_bytes = 0
; Followed by k_gdn_norm_gate_q8 (grid_x = B * 32 * 32) with the same kernarg!
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

%macro R4_GLOBAL_STORE_B128 4       ; vaddr, vdata(4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_V_MOV_B32_DPP 3           ; vdst, vsrc0, dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro R4_V_DUAL_FMAC_F32 6         ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6          ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro REDUCE_8K_4V 1
    R4_V_ADD_F32_DPP     (%1+0), (%1+0), (%1+0), 0x0164
    R4_V_ADD_F32_DPP     (%1+1), (%1+1), (%1+1), 0x0164
    R4_V_ADD_F32_DPP     (%1+2), (%1+2), (%1+2), 0x0164
    R4_V_ADD_F32_DPP     (%1+3), (%1+3), (%1+3), 0x0164
    R4_V_ADD_F32_DPP     (%1+0), (%1+0), (%1+0), 0x0168
    R4_V_ADD_F32_DPP     (%1+1), (%1+1), (%1+1), 0x0168
    R4_V_ADD_F32_DPP     (%1+2), (%1+2), (%1+2), 0x0168
    R4_V_ADD_F32_DPP     (%1+3), (%1+3), (%1+3), 0x0168
    R4_DS_BPERMUTE_B32   28, 4, (%1+0)
    R4_DS_BPERMUTE_B32   29, 4, (%1+1)
    R4_DS_BPERMUTE_B32   30, 4, (%1+2)
    R4_DS_BPERMUTE_B32   31, 4, (%1+3)
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     (%1+0), R_VSRC(%1+0), 28
    R4_V_ADD_F32_E32     (%1+1), R_VSRC(%1+1), 29
    R4_V_ADD_F32_E32     (%1+2), R_VSRC(%1+2), 30
    R4_V_ADD_F32_E32     (%1+3), R_VSRC(%1+3), 31
%endmacro

RDNA4_KERNEL_DESC 256, 128, 0, 96, 0, 0x80
times (256 - 64) db 0

    ; --- Decode workgroup ID: tgid = t * 256 + hv * 8 + tile (t = 0..7) ---
    R4_S_LSHR_B32        47, S_TTMP9, R_IMM(8)      ; s47 = t (0..7)
    R4_S_LSHR_B32        2, S_TTMP9, R_IMM(3)
    R4_S_AND_B32         2, 2, R_IMM(31)            ; s2 = hv (0..31)
    R4_S_AND_B32         3, S_TTMP9, R_IMM(7)       ; s3 = tile (0..7)

    ; Load 64B header + S_slot[t] at kernarg + 64 + t*8 (128B kernarg holds S_slot[0..7])
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkv, s[8:9]=z, s[10:11]=ba
    R4_S_LOAD_B256       12, 0, 32                  ; s[14:15]=dt_bias, s[16:17]=ssm_a, s[18:19]=ssm_norm
    R4_S_LSHL_B32        52, 47, R_IMM(3)           ; t * 8
    R4_S_ADD_CO_U32      52, 52, R_IMM(64)          ; 64 + t * 8
    R4_S_ADD_CO_U32      52, 0, 52
    R4_S_ADD_CO_CI_U32   53, 1, R_IMM(0)
    R4_S_LOAD_B64        54, 52, 0                  ; s[54:55] = S_slot[t]
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         12, 54
    R4_S_MOV_B32         13, 55

    ; Advance qkv_conv_base += t * 32768, ba_base += t * 256
    R4_S_LSHL_B32        31, 47, R_IMM(15)          ; t * 32768
    R4_S_ADD_CO_U32      6, 6, 31
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_LSHL_B32        31, 47, R_IMM(8)           ; t * 256
    R4_S_ADD_CO_U32      10, 10, 31
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; --- Precompute per-lane VGPR address offsets (v0 = lane 0..31) ---
    R4_V_LSHRREV_B32_E32 1, R_IMM(2), 0             ; lane_k
    R4_V_LSHLREV_B32_E32 1, R_IMM(13), 1            ; lane_k * 8192
    R4_V_AND_B32_E32     3, R_IMM(3), 0             ; lane_v = lane & 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3             ; v3 = v_vaddr = lane_v * 16
    R4_V_OR_B32_E32      1, R_VSRC(1), 3            ; v1 = v_saddr
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0             ; v2 = lane * 16
    R4_V_XOR_B32_E32     4, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4             ; v4 = (lane ^ 16) * 4

    ; --- Advance S_slot[t] to (hv, tile): += hv*65536 + tile*64 ---
    R4_S_LSHL_B32        32, 2, R_IMM(16)           ; hv * 65536
    R4_S_LSHL_B32        33, 3, R_IMM(6)            ; tile * 64
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_MOV_B32         44, 12                     ; S_out = S_in (in-place!)
    R4_S_MOV_B32         45, 13

    ; --- Load per-head dt_bias[hv] (s29) and ssm_a[hv] (s30) ---
    R4_S_LSHL_B32        26, 2, R_IMM(2)            ; hv * 4
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        29, 14, 0                  ; s29 = dt_bias[hv]
    R4_S_LOAD_B32        30, 16, 0                  ; s30 = ssm_a[hv]
    R4_S_ADD_CO_U32      10, 10, 26                 ; ba_base += hv * 4
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_AND_B32         22, 2, R_IMM(15)
    R4_S_LSHL_B32        50, 22, R_IMM(9)           ; (hv & 15) * 512
    R4_S_LSHL_B32        23, 2, R_IMM(9)            ; hv * 512
    R4_S_MOV_B32_LIT     31, 16384
    R4_S_ADD_CO_U32      51, 31, 23
    R4_S_ADD_CO_U32      51, 51, 33                 ; 16384 + hv*512 + tile*64
    R4_S_WAIT_KMCNT      0

    ; --- Issue ENTIRE 16-row x 4-col S_in tile load (16x b128) ---
%assign _r 0
%rep 16
    R4_GLOBAL_LOAD_B128  (32 + _r*4), 1, 12, (_r * 512)
%assign _r (_r + 1)
%endrep

    ; 1. Load b_raw, a_raw (overlapped with S_in loads!)
    R4_S_LOAD_B32        27, 10, 0
    R4_S_LOAD_B32        28, 10, 128
    R4_S_WAIT_KMCNT      0

    R4_V_MOV_B32_E32     6, 27
    R4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6
    R4_V_EXP_F32_E32     6, R_VSRC(6)
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_RCP_F32_E32     6, R_VSRC(6)               ; v6 = b = sigmoid(b_raw)

    R4_V_MOV_B32_E32     5, 28
    R4_V_ADD_F32_E32     5, 29, 5
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 5
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_LOG_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_LIT     7, 0x3F317218, 7
    R4_S_MOV_B32_LIT     31, 0x41A00000
    R4_V_CMP_LT_F32_E32  31, 5
    R4_V_CNDMASK_B32_E32 5, R_VSRC(7), 5
    R4_V_MUL_F32_E32     5, 30, 5
    R4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; v5 = g

    R4_S_WAIT_LOADCNT    0

    ; Issue q, k, v loads overlapped with S *= g
    R4_S_ADD_CO_U32      24, 6, 50
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  12, 2, 24, 0
    R4_GLOBAL_LOAD_B128  16, 2, 24, 8192

    R4_S_ADD_CO_U32      34, 6, 51
    R4_S_ADD_CO_CI_U32   35, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  20, 3, 34, 0

%assign _r 0
%rep 16
    R4_V_DUAL_MUL_F32    (32+_r*4+0), R_VSRC(5), (32+_r*4+0), (32+_r*4+1), R_VSRC(5), (32+_r*4+1)
    R4_V_DUAL_MUL_F32    (32+_r*4+2), R_VSRC(5), (32+_r*4+2), (32+_r*4+3), R_VSRC(5), (32+_r*4+3)
%assign _r (_r + 1)
%endrep

    R4_S_WAIT_LOADCNT    0

    ; 2. L2-normalize q and k
    R4_V_MUL_F32_E32     7, R_VSRC(12), 12
    R4_V_FMAC_F32_E32    7, R_VSRC(13), 13
    R4_V_FMAC_F32_E32    7, R_VSRC(14), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(15), 15
    R4_WAVE32_SUM_F32    7, 10
    R4_V_READFIRSTLANE_B32 31, 7
    R4_V_MOV_B32_E32     7, 31
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7
    R4_V_RSQ_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_LIT     7, 0x3DB504F3, 7
    R4_V_DUAL_MUL_F32    12, R_VSRC(7), 12, 13, R_VSRC(7), 13
    R4_V_DUAL_MUL_F32    14, R_VSRC(7), 14, 15, R_VSRC(7), 15

    R4_V_MUL_F32_E32     7, R_VSRC(16), 16
    R4_V_FMAC_F32_E32    7, R_VSRC(17), 17
    R4_V_FMAC_F32_E32    7, R_VSRC(18), 18
    R4_V_FMAC_F32_E32    7, R_VSRC(19), 19
    R4_WAVE32_SUM_F32    7, 10
    R4_V_READFIRSTLANE_B32 31, 7
    R4_V_MOV_B32_E32     7, 31
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7
    R4_V_RSQ_F32_E32     7, R_VSRC(7)
    R4_V_DUAL_MUL_F32    16, R_VSRC(7), 16, 17, R_VSRC(7), 17
    R4_V_DUAL_MUL_F32    18, R_VSRC(7), 18, 19, R_VSRC(7), 19

    ; 3. Pass A: kv_mem[0..3]
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    R4_V_MOV_B32_DPP     8, 16, 0x0000
%assign _r 0
%rep 16
    %assign _cur_k ((_r & 1) == 0 ? 8 : 10)
    %assign _nxt_k ((_r & 1) == 0 ? 10 : 8)
    %if _r < 15
        %assign _nql ((_r + 1) >> 2)
        %assign _nqp ((_nql == 0) ? 0x0000 : ((_nql == 1) ? 0x0055 : ((_nql == 2) ? 0x00AA : 0x00FF)))
        %assign _nkreg (16 + ((_r + 1) & 3))
        R4_V_MOV_B32_DPP _nxt_k, _nkreg, _nqp
    %endif
    R4_V_DUAL_FMAC_F32   24, R_VSRC(_cur_k), (32+_r*4+0), 25, R_VSRC(_cur_k), (32+_r*4+1)
    R4_V_DUAL_FMAC_F32   26, R_VSRC(_cur_k), (32+_r*4+2), 27, R_VSRC(_cur_k), (32+_r*4+3)
%assign _r (_r + 1)
%endrep

    REDUCE_8K_4V         24

    R4_V_SUB_F32_E32     20, R_VSRC(20), 24
    R4_V_SUB_F32_E32     21, R_VSRC(21), 25
    R4_V_SUB_F32_E32     22, R_VSRC(22), 26
    R4_V_SUB_F32_E32     23, R_VSRC(23), 27
    R4_V_DUAL_MUL_F32    20, R_VSRC(6), 20, 21, R_VSRC(6), 21
    R4_V_DUAL_MUL_F32    22, R_VSRC(6), 22, 23, R_VSRC(6), 23

    ; 4. Pass B: S += k_norm * delta; store S_slot[t] in-place; out += S * q_norm
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    R4_V_MOV_B32_DPP     8, 16, 0x0000
    R4_V_MOV_B32_DPP     9, 12, 0x0000
%assign _r 0
%rep 16
    %assign _cur_k ((_r & 1) == 0 ? 8 : 10)
    %assign _cur_q ((_r & 1) == 0 ? 9 : 11)
    %assign _nxt_k ((_r & 1) == 0 ? 10 : 8)
    %assign _nxt_q ((_r & 1) == 0 ? 11 : 9)
    R4_V_DUAL_FMAC_F32   (32+_r*4+0), R_VSRC(_cur_k), 20, (32+_r*4+1), R_VSRC(_cur_k), 21
    R4_V_DUAL_FMAC_F32   (32+_r*4+2), R_VSRC(_cur_k), 22, (32+_r*4+3), R_VSRC(_cur_k), 23
    %if _r < 15
        %assign _nql ((_r + 1) >> 2)
        %assign _nqp ((_nql == 0) ? 0x0000 : ((_nql == 1) ? 0x0055 : ((_nql == 2) ? 0x00AA : 0x00FF)))
        %assign _nkreg (16 + ((_r + 1) & 3))
        %assign _nqreg (12 + ((_r + 1) & 3))
        R4_V_MOV_B32_DPP _nxt_k, _nkreg, _nqp
        R4_V_MOV_B32_DPP _nxt_q, _nqreg, _nqp
    %endif
    R4_GLOBAL_STORE_B128 1, (32+_r*4), 44, (_r * 512)
    R4_V_DUAL_FMAC_F32   24, R_VSRC(_cur_q), (32+_r*4+0), 25, R_VSRC(_cur_q), (32+_r*4+1)
    R4_V_DUAL_FMAC_F32   26, R_VSRC(_cur_q), (32+_r*4+2), 27, R_VSRC(_cur_q), (32+_r*4+3)
%assign _r (_r + 1)
%endrep

    REDUCE_8K_4V         24

    ; Lanes 0..3 write pre-norm out[t, hv, tile*16..+15] in-place over v!
    R4_V_CMP_GT_U32_E32  R_IMM(4), 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_GLOBAL_STORE_B128 3, 24, 34, 0
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_ENDPGM
