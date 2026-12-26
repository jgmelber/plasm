; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_ag_attn_tail_bf16.asm
; Fused 8-GPU BF16 AllGather + post_attn_norm (weightless, eps=1e-8)
; + res_gate_attn (in-place x_hidden) + pre_ffn_norm (ZC, eps=1e-5) -> x_bf16
; Target: gfx1250, Wave32, 256 threads/WG = 1 token = 8192 dims
;
; Kernarg (128B):
; +0x00..+0x3F: u64 p2p_in[0..7] (bf16[M, 1024] per peer from k_cb_rs_bf16_8gpu)
; +0x40: u64 x_hidden (f32[M, 8192], updated in-place)
; +0x48: u64 out_bf16 (bf16[M, 8192], pre_ffn_norm output -> ws.x_bf16)
; +0x50: u64 res_gate_w (bf16[8192])
; +0x58: u64 pre_ffn_w (bf16[8192], zero-centered)
; +0x60: u32 M (1..1024)
; +0x64: f32 eps_post (1e-8f)
; +0x68: f32 eps_pre (1e-5f)
; +0x6C: f32 inv_temp (1.0 / 0.3 = 3.3333333f)
; +0x70..+0x7F: u32 _pad[4]
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 64
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; RNE pack 2 F32s (vlo, vhi) -> BF16 dword (vdst). Scratch: v60, v61. s30=0x7FFF, s31=0xFFFF0000
%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 60, R_IMM(16), (%2)
    R4_V_AND_B32_E32     60, R_IMM(1), 60
    R4_V_ADD_NC_U32_E32  61, 30, (%2)
    R4_V_ADD_NC_U32_E32  61, R_VSRC(60), 61
    R4_V_LSHRREV_B32_E32 61, R_IMM(16), 61

    R4_V_LSHRREV_B32_E32 60, R_IMM(16), (%3)
    R4_V_AND_B32_E32     60, R_IMM(1), 60
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(60), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 61
%endmacro

; Reduce v4 across 256 threads via 32B LDS -> v4 = total sum_sq. Scratch: v6..v13, s36
%macro WG_REDUCE_SUM_V4 1 ; label_suffix
    R4_WAVE32_SUM_F32    4, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1                ; lane == 0
    R4_S_AND_SAVEEXEC_B32 36, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st_%1
    R4_V_MOV_B32_E32     6, 24                      ; wave_id (0..7)
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_STORE_B32      6, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st_%1:
    R4_S_MOV_B32         S_EXEC_LO, 36
    R4_S_BARRIER
    R4_V_MOV_B32_E32     6, R_IMM(0)
    R4_DS_LOAD_B32       4,  6, 0
    R4_DS_LOAD_B32       7,  6, 4
    R4_DS_LOAD_B32       8,  6, 8
    R4_DS_LOAD_B32       9,  6, 12
    R4_DS_LOAD_B32       10, 6, 16
    R4_DS_LOAD_B32       11, 6, 20
    R4_DS_LOAD_B32       12, 6, 24
    R4_DS_LOAD_B32       13, 6, 28
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     12, R_VSRC(12), 13
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8
    R4_V_ADD_F32_E32     10, R_VSRC(10), 12
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  10
%endmacro

GFX1250_KERNEL_DESC 256, 128, 32, 64, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m (0..M-1)
    R4_S_LOAD_B256       8,  0, 64                  ; s[8:9]=x_hidden, s[10:11]=out_bf16, s[12:13]=res_gate_w, s[14:15]=pre_ffn_w
    R4_S_LOAD_B128       16, 0, 96                  ; s16=M, s17=eps_post, s18=eps_pre, s19=inv_temp
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 16
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; wave_id p = tid >> 5 (uniform per Wave32 -> s24), lane = tid & 31 -> v1
    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 6                    ; s24 = p (0..7)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (BF16 offset)
    R4_V_LSHLREV_B32_E32 3, R_IMM(5), 1             ; v3 = lane * 32 (F32 offset)

    ; Load p2p_in[p] -> s[4:5]
    R4_S_LSHL_B32        25, 24, R_IMM(3)
    R4_S_ADD_CO_U32      26, 0, 25
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        4, 26, 0
    R4_S_WAIT_KMCNT      0

    ; Advance pointers for token m and peer p:
    ; p2p_in[p] += m * 2048
    ; x_hidden += m * 32768 + p * 4096
    ; out_bf16 += m * 16384 + p * 2048
    ; res_gate_w += p * 2048
    ; pre_ffn_w += p * 2048
    R4_S_LSHL_B32        25, 2,  R_IMM(11)          ; m * 2048
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)

    R4_S_LSHL_B32        26, 2,  R_IMM(15)          ; m * 32768
    R4_S_LSHL_B32        27, 24, R_IMM(12)          ; p * 4096
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      8,  8,  26
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_LSHL_B32        26, 2,  R_IMM(14)          ; m * 16384
    R4_S_LSHL_B32        27, 24, R_IMM(11)          ; p * 2048
    R4_S_ADD_CO_U32      26, 26, 27
    R4_S_ADD_CO_U32      10, 10, 26
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    R4_S_ADD_CO_U32      12, 12, 27
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 27
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Constants
    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39000000             ; 1.0f / 8192.0f
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B             ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F             ; 0.001f

    ; --- Phase 1: Load 4x B128 BF16 from p2p_in[p] -> unpack 32 F32s into v[16..47] ---
    R4_GLOBAL_LOAD_B128  16, 2, 4, 0
    R4_GLOBAL_LOAD_B128  20, 2, 4, 512
    R4_GLOBAL_LOAD_B128  24, 2, 4, 1024
    R4_GLOBAL_LOAD_B128  28, 2, 4, 1536
    R4_S_WAIT_LOADCNT    0

    ; Unpack backwards (dwords 15..0 -> F32 pairs 30..0 in v[16..47])
    %assign _d 15
    %rep 16
    R4_V_AND_B32_E32     (16 + _d*2 + 1), 31, (16 + _d)
    R4_V_LSHLREV_B32_E32 (16 + _d*2 + 0), R_IMM(16), (16 + _d)
    %assign _d _d - 1
    %endrep

    ; Compute sum_sq_post into v4
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 16
    %rep 32
    R4_V_FMAC_F32_E32    4, R_VSRC(_i), _i
    %assign _i _i + 1
    %endrep

    WG_REDUCE_SUM_V4     post
    ; inv_rms_post = rsqrt(sum_sq / 8192 + eps_post) -> v5
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 17, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; --- Phase 2: post_attn_norm + res_gate_attn + store x_hidden + sum_sq_pre ---
    R4_V_MOV_B32_E32     4, R_IMM(0)                ; sum_sq_pre = 0

    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  48, 3, 8,  (_c * 1024 + 0)
    R4_GLOBAL_LOAD_B128  52, 3, 8,  (_c * 1024 + 16)
    R4_GLOBAL_LOAD_B128  56, 2, 12, (_c * 512)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    %assign _vy (16 + _c*8 + _j)
    %assign _vx (48 + _j)
    %assign _vw (56 + (_j / 2))
    ; Unpack gate_w -> v60
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    ; beta = sigmoid(w * inv_temp) -> v60
    R4_V_MUL_F32_E32     60, 19, 60
    R4_V_MUL_F32_E32     60, 33, 60
    R4_V_EXP_F32_E32     60, R_VSRC(60)
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_RCP_F32_E32     60, R_VSRC(60)
    ; alpha = sqrt(max(1 - beta^2, 0.001f)) -> v61
    R4_V_MUL_F32_E32     61, R_VSRC(60), 60
    R4_V_SUB_F32_E32     61, R_F1, 61
    R4_V_MAX_NUM_F32_E32 61, 34, 61
    R4_V_RSQ_F32_E32     62, R_VSRC(61)
    R4_V_MUL_F32_E32     61, R_VSRC(61), 62
    ; y_norm = y * inv_rms_post; x_new = alpha * x + beta * y_norm
    R4_V_MUL_F32_E32     _vy, R_VSRC(_vy), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(61), _vx
    R4_V_FMAC_F32_E32    _vx, R_VSRC(60), _vy
    R4_V_MOV_B32_E32     _vy, R_VSRC(_vx)
    R4_V_FMAC_F32_E32    4, R_VSRC(_vy), _vy
    %assign _j _j + 1
    %endrep

    G1250_GLOBAL_STORE_B128 3, (16 + _c*8 + 0), 8, (_c * 1024 + 0)
    G1250_GLOBAL_STORE_B128 3, (16 + _c*8 + 4), 8, (_c * 1024 + 16)
    %assign _c _c + 1
    %endrep

    ; Barrier before reusing 32B LDS for sum_sq_pre
    R4_S_BARRIER
    WG_REDUCE_SUM_V4     pre
    ; inv_rms_pre = rsqrt(sum_sq_pre / 8192 + eps_pre) -> v5
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 18, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; --- Phase 3: pre_ffn_norm (ZC) -> RNE BF16 -> out_bf16 ---
    %assign _c 0
    %rep 4
    R4_GLOBAL_LOAD_B128  48, 2, 14, (_c * 512)
    R4_S_WAIT_LOADCNT    0

    %assign _j 0
    %rep 8
    %assign _vx (16 + _c*8 + _j)
    %assign _vw (48 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 60, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     60, 31, _vw
    %endif
    R4_V_ADD_F32_E32     60, R_F1, 60
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 5
    R4_V_MUL_F32_E32     _vx, R_VSRC(_vx), 60
    %assign _j _j + 1
    %endrep

    PACK_2F32_BF16 56, (16 + _c*8 + 0), (16 + _c*8 + 1)
    PACK_2F32_BF16 57, (16 + _c*8 + 2), (16 + _c*8 + 3)
    PACK_2F32_BF16 58, (16 + _c*8 + 4), (16 + _c*8 + 5)
    PACK_2F32_BF16 59, (16 + _c*8 + 6), (16 + _c*8 + 7)
    G1250_GLOBAL_STORE_B128 2, 56, 10, (_c * 512)
    %assign _c _c + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
