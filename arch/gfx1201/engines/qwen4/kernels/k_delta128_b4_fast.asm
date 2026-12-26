; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; qwen4/kernels/k_delta128_b4_fast.asm - RDNA4 (gfx1201) 256-WG GDN Recurrence
;
; Part B2 optimization over k_delta128_b4.asm:
;   - 256 WGs (32 heads x 8 V-tiles), block_x = 32 (1 Wave32/WG) -> 100% of
;     all 64 CUs active (4 WGs/CU) vs 50% idle GPU in k_delta128_b4 (32 WGs).
;   - 0 B LDS & 0 s_barrier (pure Wave32 DPP quad-broadcast + cross-lane sum).
;   - 16x global_load_b128 + 16x global_store_b128/tok.
;   - VOPD dual-issue (v_dual_mul_f32 + v_dual_fmac_f32) in Pass A & Pass B.
;   - 96 VGPRs (vs 168 VGPRs -> 2x occupancy), 4 checkpoints S_out[0..3] kept.
;
; Exact same 96B kernarg ABI as k_delta128_b4.asm:
;   +0x00: u64 gdn_out_q8_base (stride 5120B per token; consumed by epilogue)
;   +0x08: u64 qkv_conv_base   (stride 32768B per token; pre-norm out[t,hv,j]
;                               written in-place over v at +16384+hv*512+j*4)
;   +0x10: u64 z_base          (stride 49152B per token; consumed by epilogue)
;   +0x18: u64 ba_base         (stride 256B per token)
;   +0x20: u64 S_in            (float[32, 128, 128])
;   +0x28: u64 dt_bias         (float[32])
;   +0x30: u64 ssm_a           (float[32])
;   +0x38: u64 ssm_norm        (float[128]; consumed by epilogue)
;   +0x40: u64 S_out[0]        (post-t0 state)
;   +0x48: u64 S_out[1]        (post-t1 state)
;   +0x50: u64 S_out[2]        (post-t2 state)
;   +0x58: u64 S_out[3]        (post-t3 state)
;
; Launch: block_x = 32, grid_x = 256 * 32 (8192), lds_bytes = 0
; Followed by 128-WG epilogue k_gdn_norm_gate_q8 with the exact same kernarg
; ============================================================================
bits 64
%include "rdna4_gfx12.inc"

; --- Local GFX12 ISA encoders (verified via llvm-mc --mcpu=gfx1201) ---
%macro R4_GLOBAL_STORE_B128 4       ; vaddr, vdata(4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro R4_V_MOV_B32_DPP 3           ; vdst, vsrc0, dpp_ctrl16
    dd (0x7E0002FA | (((%1) & 0xFF) << 17))
    dd (0xFF000000 | (((%3) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

; VOPD dual-issue (vdstX & vdstY must have opposite parity)
%macro R4_V_DUAL_FMAC_F32 6         ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
    dd (0xC8000000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

%macro R4_V_DUAL_MUL_F32 6          ; vdstX, srcX0, vsrcX1, vdstY, srcY0, vsrcY1
    dd (0xC8C60000 | (((%3) & 0xFF) << 9) | ((%2) & 0x1FF))
    dd ((((%1) & 0xFF) << 24) | ((((%4) >> 1) & 0x7F) << 17) | (((%6) & 0xFF) << 9) | ((%5) & 0x1FF))
%endmacro

; Reduce 4 VGPRs (v_base..v_base+3) across 8 lane_k values (bits 2,3,4 of lane)
; using row_xmask:4, row_xmask:8, and ds_bpermute(v4=(lane^16)*4).
; Clobbers v28..v31. Result broadcast to all 8 lane_k lanes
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

RDNA4_KERNEL_DESC 256, 96, 0, 96, 0, 0x80
times (256 - 64) db 0

    ; --- Decode workgroup ID: tgid = hv * 8 + tile ---
    R4_S_LSHR_B32        2, S_TTMP9, R_IMM(3)       ; s2 = hv (0..31)
    R4_S_AND_B32         3, S_TTMP9, R_IMM(7)       ; s3 = tile (0..7)

    ; Load 96B kernarg
    R4_S_LOAD_B256       4, 0, 0                    ; s[4:5]=out_q8, s[6:7]=qkv, s[8:9]=z, s[10:11]=ba
    R4_S_LOAD_B256       12, 0, 32                  ; s[12:13]=S_in, s[14:15]=dt_bias, s[16:17]=ssm_a, s[18:19]=ssm_norm
    R4_S_LOAD_B256       52, 0, 64                  ; s[52:53]=S_out0 .. s[58:59]=S_out3
    R4_S_WAIT_KMCNT      0

    ; --- Precompute per-lane VGPR address offsets (v0 = lane 0..31) ---
    ; v1 = v_saddr = ((lane >> 2) << 13) | ((lane & 3) << 4)
    R4_V_LSHRREV_B32_E32 1, R_IMM(2), 0             ; lane_k
    R4_V_LSHLREV_B32_E32 1, R_IMM(13), 1            ; lane_k * 8192
    R4_V_AND_B32_E32     3, R_IMM(3), 0             ; lane_v = lane & 3
    R4_V_LSHLREV_B32_E32 3, R_IMM(4), 3             ; v3 = v_vaddr = lane_v * 16
    R4_V_OR_B32_E32      1, R_VSRC(1), 3            ; v1 = v_saddr
    ; v2 = v_qkaddr = lane * 16
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 0
    ; v4 = v_xor16_x4 = (lane ^ 16) * 4
    R4_V_XOR_B32_E32     4, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 4, R_IMM(2), 4

    ; --- Advance S_in and S_out[0..3] to (hv, tile): += hv*65536 + tile*64 ---
    R4_S_LSHL_B32        32, 2, R_IMM(16)           ; hv * 65536
    R4_S_LSHL_B32        33, 3, R_IMM(6)            ; tile * 64
    R4_S_ADD_CO_U32      32, 32, 33
    R4_S_ADD_CO_U32      12, 12, 32
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      52, 52, 32
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)
    R4_S_ADD_CO_U32      54, 54, 32
    R4_S_ADD_CO_CI_U32   55, 55, R_IMM(0)
    R4_S_ADD_CO_U32      56, 56, 32
    R4_S_ADD_CO_CI_U32   57, 57, R_IMM(0)
    R4_S_ADD_CO_U32      58, 58, 32
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_S_MOV_B32         44, 52                     ; s[44:45] = current S_out
    R4_S_MOV_B32         45, 53
    R4_S_MOV_B32         46, R_IMM(4)               ; n_tok = 4

    ; --- Load per-head dt_bias[hv] (s29) and ssm_a[hv] (s30) once ---
    R4_S_LSHL_B32        26, 2, R_IMM(2)            ; hv * 4
    R4_S_ADD_CO_U32      14, 14, 26
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
    R4_S_ADD_CO_U32      16, 16, 26
    R4_S_ADD_CO_CI_U32   17, 17, R_IMM(0)
    R4_S_LOAD_B32        29, 14, 0                  ; s29 = dt_bias[hv]
    R4_S_LOAD_B32        30, 16, 0                  ; s30 = ssm_a[hv]
    R4_S_ADD_CO_U32      10, 10, 26                 ; ba_base += hv * 4
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Precompute q/k head byte offset s50 = (hv & 15) * 512
    R4_S_AND_B32         22, 2, R_IMM(15)
    R4_S_LSHL_B32        50, 22, R_IMM(9)
    ; Precompute v tile byte offset s51 = 16384 + hv * 512 + tile * 64
    R4_S_LSHL_B32        23, 2, R_IMM(9)            ; hv * 512
    R4_S_MOV_B32_LIT     31, 16384
    R4_S_ADD_CO_U32      51, 31, 23
    R4_S_ADD_CO_U32      51, 51, 33                 ; + tile * 64
    R4_S_WAIT_KMCNT      0

    ; --- Issue ENTIRE 16-row x 4-col S_in tile load (16x b128) — overlapped with t=0 b/g ---
%assign _r 0
%rep 16
    R4_GLOBAL_LOAD_B128  (32 + _r*4), 1, 12, (_r * 512)
%assign _r (_r + 1)
%endrep

    R4_S_MOV_B32         47, R_IMM(0)               ; t = 0..3

.tok_loop:
    ; 1. Load b_raw, a_raw (overlapped with S_in loads on t=0)
    R4_S_LOAD_B32        27, 10, 0                  ; s27 = b_raw[hv]
    R4_S_LOAD_B32        28, 10, 128                ; s28 = a_raw[hv]
    R4_S_WAIT_KMCNT      0

    ; Compute b (v6) and g (v5) while S_in loads are in flight on t=0
    R4_V_MOV_B32_E32     6, 27
    R4_V_MUL_F32_LIT     6, 0xBFB8AA3B, 6           ; -log2(e)
    R4_V_EXP_F32_E32     6, R_VSRC(6)
    R4_V_ADD_F32_E32     6, R_F1, 6
    R4_V_RCP_F32_E32     6, R_VSRC(6)               ; v6 = b = sigmoid(b_raw)

    R4_V_MOV_B32_E32     5, 28
    R4_V_ADD_F32_E32     5, 29, 5                   ; x = a_raw + dt_bias
    R4_V_MUL_F32_LIT     7, 0x3FB8AA3B, 5           ; x * log2(e)
    R4_V_EXP_F32_E32     7, R_VSRC(7)
    R4_V_ADD_F32_E32     7, R_F1, 7
    R4_V_LOG_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_LIT     7, 0x3F317218, 7           ; ln(1 + exp(x))
    R4_S_MOV_B32_LIT     31, 0x41A00000             ; 20.0f
    R4_V_CMP_LT_F32_E32  31, 5                      ; vcc = (20.0f < x)
    R4_V_CNDMASK_B32_E32 5, R_VSRC(7), 5            ; softplus(x)
    R4_V_MUL_F32_E32     5, 30, 5                   ; * ssm_a
    R4_V_MUL_F32_LIT     5, 0x3FB8AA3B, 5           ; * log2(e)
    R4_V_EXP_F32_E32     5, R_VSRC(5)               ; v5 = g

    ; Wait for ALL S_in loads to complete (safe against OOO L2-hit returns)
    R4_S_WAIT_LOADCNT    0

    ; Issue q[hk, 0..127], k[hk, 0..127], v[hv, tile*16..+15] loads now ->
    ; overlaps completely with the 32 VOPD S *= g instructions below
    R4_S_ADD_CO_U32      24, 6, 50                  ; s[24:25] = q_head
    R4_S_ADD_CO_CI_U32   25, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  12, 2, 24, 0               ; v[12:15] = q[l*4 .. +3]
    R4_GLOBAL_LOAD_B128  16, 2, 24, 8192            ; v[16:19] = k[l*4 .. +3]

    R4_S_ADD_CO_U32      34, 6, 51                  ; s[34:35] = v_tile_base
    R4_S_ADD_CO_CI_U32   35, 7, R_IMM(0)
    R4_GLOBAL_LOAD_B128  20, 3, 34, 0               ; v[20:23] = v[j0..j3]

    ; Scale ALL 64 S VGPRs by g right now (VOPD, zero hazards) while q/k/v arrive
%assign _r 0
%rep 16
    R4_V_DUAL_MUL_F32    (32+_r*4+0), R_VSRC(5), (32+_r*4+0), (32+_r*4+1), R_VSRC(5), (32+_r*4+1)
    R4_V_DUAL_MUL_F32    (32+_r*4+2), R_VSRC(5), (32+_r*4+2), (32+_r*4+3), R_VSRC(5), (32+_r*4+3)
%assign _r (_r + 1)
%endrep

    ; Wait for q, k, v loads
    R4_S_WAIT_LOADCNT    0

    ; 2. L2-normalize q (v12..v15, scaled by 1/sqrt(128)) and k (v16..v19) via Wave32 DPP
    R4_V_MUL_F32_E32     7, R_VSRC(12), 12
    R4_V_FMAC_F32_E32    7, R_VSRC(13), 13
    R4_V_FMAC_F32_E32    7, R_VSRC(14), 14
    R4_V_FMAC_F32_E32    7, R_VSRC(15), 15
    R4_WAVE32_SUM_F32    7, 10
    R4_V_READFIRSTLANE_B32 31, 7
    R4_V_MOV_B32_E32     7, 31
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6f
    R4_V_RSQ_F32_E32     7, R_VSRC(7)
    R4_V_MUL_F32_LIT     7, 0x3DB504F3, 7           ; * (1 / sqrt(128))
    R4_V_DUAL_MUL_F32    12, R_VSRC(7), 12, 13, R_VSRC(7), 13
    R4_V_DUAL_MUL_F32    14, R_VSRC(7), 14, 15, R_VSRC(7), 15

    R4_V_MUL_F32_E32     7, R_VSRC(16), 16
    R4_V_FMAC_F32_E32    7, R_VSRC(17), 17
    R4_V_FMAC_F32_E32    7, R_VSRC(18), 18
    R4_V_FMAC_F32_E32    7, R_VSRC(19), 19
    R4_WAVE32_SUM_F32    7, 10
    R4_V_READFIRSTLANE_B32 31, 7
    R4_V_MOV_B32_E32     7, 31
    R4_V_ADD_F32_LIT     7, 0x358637BD, 7           ; + 1e-6f
    R4_V_RSQ_F32_E32     7, R_VSRC(7)
    R4_V_DUAL_MUL_F32    16, R_VSRC(7), 16, 17, R_VSRC(7), 17
    R4_V_DUAL_MUL_F32    18, R_VSRC(7), 18, 19, R_VSRC(7), 19

    ; 3. Pass A: kv_mem[0..3] (v24..v27) = sum_{r=0..15} S[r, 0..3] * k_norm[i]
    ; Ping-pong k_i across v8 / v10 (DPP writes one while the VOPD reads the other)
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    R4_V_MOV_B32_DPP     8, 16, 0x0000              ; prefetch k[0] into v8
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

    ; Reduce kv_mem[0..3] across 8 lane_k values (zero LDS)
    REDUCE_8K_4V         24

    ; delta[0..3] = (v[0..3] - kv_mem[0..3]) * b -> v20..v23
    R4_V_SUB_F32_E32     20, R_VSRC(20), 24
    R4_V_SUB_F32_E32     21, R_VSRC(21), 25
    R4_V_SUB_F32_E32     22, R_VSRC(22), 26
    R4_V_SUB_F32_E32     23, R_VSRC(23), 27
    R4_V_DUAL_MUL_F32    20, R_VSRC(6), 20, 21, R_VSRC(6), 21
    R4_V_DUAL_MUL_F32    22, R_VSRC(6), 22, 23, R_VSRC(6), 23

    ; 4. Pass B: S[r] += k_norm[i] * delta; store S_out[t] (b128); out += S[r] * q_norm[i]
    ; Ping-pong k_i (v8/v10) and q_i (v9/v11) (DPP writes one while the VOPD reads the other)
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)
    R4_V_MOV_B32_E32     26, R_IMM(0)
    R4_V_MOV_B32_E32     27, R_IMM(0)
    R4_V_MOV_B32_DPP     8, 16, 0x0000              ; prefetch k[0]
    R4_V_MOV_B32_DPP     9, 12, 0x0000              ; prefetch q[0]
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

    ; Reduce out[0..3] across 8 lane_k values (zero LDS)
    REDUCE_8K_4V         24

    ; Lanes 0..3 (lane_k == 0) write pre-norm out[t, hv, tile*16..+15] in-place over v
    R4_V_CMP_GT_U32_E32  R_IMM(4), 0                ; vcc = (4 > lane) -> lanes 0..3
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_GLOBAL_STORE_B128 3, 24, 34, 0
    R4_S_MOV_B32         S_EXEC_LO, 36

    ; Rotate S_out[0..3] and advance token pointers
    R4_S_MOV_B32         44, 54
    R4_S_MOV_B32         45, 55
    R4_S_MOV_B32         54, 56
    R4_S_MOV_B32         55, 57
    R4_S_MOV_B32         56, 58
    R4_S_MOV_B32         57, 59
    R4_S_MOV_B32_LIT     31, 32768
    R4_S_ADD_CO_U32      6, 6, 31
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MOV_B32_LIT     31, 256
    R4_S_ADD_CO_U32      10, 10, 31
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      47, 47, R_IMM(1)
    R4_S_CMP_LT_U32      47, 46
    R4_S_CBRANCH_SCC1    .tok_loop
    R4_S_ENDPGM
