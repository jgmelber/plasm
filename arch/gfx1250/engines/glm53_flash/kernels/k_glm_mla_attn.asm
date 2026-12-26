; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; glm53_flash/kernels/k_glm_mla_attn.asm - gfx1250-strict MLA Latent Attention
;
; 1. Head 0 appends c_kv_cur[0..511] into kv_cache[pos, 0..511]
; 2. Every head h = 0..63 computes exact causal online-softmax attention:
;      score[t] = dot(q_abs[h, 0..511], kv_cache[t, 0..511]) * 0.0625f
;      o_lat[h, 0..511] = sum_{t=0..pos} softmax(score)[t] * kv_cache[t, 0..511]
;    (Note: for t == pos, reads c_kv_cur directly so no cross-WG race!)
;
; 1 WG = 64 threads (2 Wave32s) per head h = tgid_x (0..63).
; Each thread owns 8 latent dims: r = tid + 64*j (j=0..7) in v[16..23] (o_lat)
; and q_abs[h, r] cached in v[8..15]!
;
; Kernarg (40B):
;   +0x00: u64 o_lat_out   (f32[64, 512])
;   +0x08: u64 q_abs_in    (f32[64, 512])
;   +0x10: u64 c_kv_cur    (f32[512])
;   +0x18: u64 kv_cache    (f32[GLM_MAX_SEQ, 512])
;   +0x20: u32 pos         (current token position 0..GLM_MAX_SEQ-1)
;   +0x24: u32 _pad
; Launch: block_x = 64, grid_x = 64 * 64 (4096), lds_bytes = 16
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

GFX1250_KERNEL_DESC 256, 40, 16, 32, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = head h (0..63)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=o_lat, s[6:7]=q_abs, s[8:9]=ckv_cur, s[10:11]=cache
    R4_S_LOAD_B32        12, 0, 32                  ; s12 = pos
    R4_S_WAIT_KMCNT      0

    ; v1 = tid * 4 (0..252)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0

    ; If h == 0, copy c_kv_cur[0..511] -> kv_cache[pos, 0..511]
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC0    .skip_cache_wr
    R4_S_LSHL_B32        13, 12, R_IMM(11)          ; pos * 2048
    R4_S_ADD_CO_U32      14, 10, 13
    R4_S_ADD_CO_CI_U32   15, 11, R_IMM(0)
    %assign _j 0
    %rep 8
    R4_GLOBAL_LOAD_B32   4, 1, 8, (_j * 256)
    R4_S_WAIT_LOADCNT    0
    R4_GLOBAL_STORE_B32  1, 4, 14, (_j * 256)
    %assign _j _j + 1
    %endrep
    R4_S_WAIT_STORECNT   0
.skip_cache_wr:

    ; Advance q_abs and o_lat to head h (h * 512 * 4 = h << 11)
    R4_S_LSHL_B32        13, 2, R_IMM(11)
    R4_S_ADD_CO_U32      4, 4, 13
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 13
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)

    ; Load q_abs[h, tid + 64*j] * 0.0625f into v[8..15] and zero o_lat in v[16..23]
    R4_S_MOV_B32_LIT     14, 0x3D800000             ; 1/sqrt(256) = 0.0625f
    %assign _j 0
    %rep 8
    R4_GLOBAL_LOAD_B32   (8 + _j), 1, 6, (_j * 256)
    R4_V_MOV_B32_E32     (16 + _j), R_IMM(0)
    %assign _j _j + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (8 + _j), 14, (8 + _j)
    %assign _j _j + 1
    %endrep

    ; Online softmax state in s16=m (-FLT_MAX), s17=l (0.0f)
    R4_S_MOV_B32_LIT     16, 0xFF7FFFFF             ; m = -FLT_MAX
    R4_S_MOV_B32         17, R_IMM(0)               ; l = 0.0f
    R4_S_MOV_B32         18, R_IMM(0)               ; t = 0
    R4_S_MOV_B32_LIT     19, 2048                   ; cache row stride = 512 * 4 B
    R4_S_MOV_B32_LIT     20, 0x3FB8AA3B             ; +log2(e)

    R4_V_AND_B32_E32     24, R_IMM(31), 0           ; lane_in_wave
    R4_V_LSHRREV_B32_E32 25, R_IMM(5), 0            ; wave_id (0 or 1)
    R4_V_LSHLREV_B32_E32 26, R_IMM(2), 25           ; wave_id * 4

.t_lp:
    ; Select pointer: if t == pos use c_kv_cur (s[8:9]), else kv_cache (s[10:11])
    R4_S_CMP_EQ_U32      18, 12
    R4_S_CBRANCH_SCC1    .use_cur
    R4_S_MOV_B32         22, 10
    R4_S_MOV_B32         23, 11
    R4_S_BRANCH          .do_load
.use_cur:
    R4_S_MOV_B32         22, 8
    R4_S_MOV_B32         23, 9
.do_load:
    ; Load c_kv[t, tid + 64*j] -> v[0? NO, v0 is tid!] use v[2..7] + v27, v28?
    ; Even cleaner: load into v[2..7], v27, v28 (8 regs!)
    R4_GLOBAL_LOAD_B32   2,  1, 22, 0
    R4_GLOBAL_LOAD_B32   3,  1, 22, 256
    R4_GLOBAL_LOAD_B32   4,  1, 22, 512
    R4_GLOBAL_LOAD_B32   5,  1, 22, 768
    R4_GLOBAL_LOAD_B32   6,  1, 22, 1024
    R4_GLOBAL_LOAD_B32   7,  1, 22, 1280
    R4_GLOBAL_LOAD_B32   27, 1, 22, 1536
    R4_GLOBAL_LOAD_B32   28, 1, 22, 1792
    R4_S_WAIT_LOADCNT    0

    ; Partial dot product -> v29
    R4_V_MUL_F32_E32     29, R_VSRC(8),  2
    R4_V_FMAC_F32_E32    29, R_VSRC(9),  3
    R4_V_FMAC_F32_E32    29, R_VSRC(10), 4
    R4_V_FMAC_F32_E32    29, R_VSRC(11), 5
    R4_V_FMAC_F32_E32    29, R_VSRC(12), 6
    R4_V_FMAC_F32_E32    29, R_VSRC(13), 7
    R4_V_FMAC_F32_E32    29, R_VSRC(14), 27
    R4_V_FMAC_F32_E32    29, R_VSRC(15), 28

    ; 2-wave sum -> s24 = score
    R4_WAVE32_SUM_F32    29, 30
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 24
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sc_skip
    R4_DS_STORE_B32      26, 29, 0
    R4_S_WAIT_DSCNT      0
.sc_skip:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_BARRIER
    R4_V_MOV_B32_E32     30, R_IMM(0)
    R4_DS_LOAD_B32       29, 30, 0
    R4_DS_LOAD_B32       31, 30, 4
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     29, R_VSRC(29), 31         ; v29 = score

    ; Online softmax update:
    ;   m_new = max(m, score)
    ;   alpha = exp(m - m_new)
    ;   p     = exp(score - m_new)
    ;   l     = l * alpha + p
    ;   o_lat = o_lat * alpha + p * c_kv
    R4_V_MOV_B32_E32     30, 16                     ; v30 = old m
    R4_V_MAX_NUM_F32_E32 31, R_VSRC(30), 29         ; v31 = m_new
    R4_V_SUB_F32_E32     30, R_VSRC(30), 31         ; m - m_new
    R4_V_MUL_F32_E32     30, 20, 30
    R4_V_EXP_F32_E32     30, R_VSRC(30)             ; v30 = alpha
    R4_V_SUB_F32_E32     29, R_VSRC(29), 31         ; score - m_new
    R4_V_MUL_F32_E32     29, 20, 29
    R4_V_EXP_F32_E32     29, R_VSRC(29)             ; v29 = p

    R4_V_READFIRSTLANE_B32 16, 31                   ; s16 = m_new
    R4_V_READFIRSTLANE_B32 26, 30                   ; s26 = alpha
    R4_V_READFIRSTLANE_B32 27, 29                   ; s27 = p

    ; l = l * alpha + p
    R4_V_MOV_B32_E32     31, 17
    R4_V_MUL_F32_E32     31, 26, 31
    R4_V_ADD_F32_E32     31, 27, 31
    R4_V_READFIRSTLANE_B32 17, 31

    ; Update o_lat[0..7]
    R4_V_MUL_F32_E32     16, 26, 16
    R4_V_FMAC_F32_E32    16, 27, 2
    R4_V_MUL_F32_E32     17, 26, 17
    R4_V_FMAC_F32_E32    17, 27, 3
    R4_V_MUL_F32_E32     18, 26, 18
    R4_V_FMAC_F32_E32    18, 27, 4
    R4_V_MUL_F32_E32     19, 26, 19
    R4_V_FMAC_F32_E32    19, 27, 5
    R4_V_MUL_F32_E32     20, 26, 20
    R4_V_FMAC_F32_E32    20, 27, 6
    R4_V_MUL_F32_E32     21, 26, 21
    R4_V_FMAC_F32_E32    21, 27, 7
    R4_V_MUL_F32_E32     22, 26, 22
    R4_V_FMAC_F32_E32    22, 27, 27
    R4_V_MUL_F32_E32     23, 26, 23
    R4_V_FMAC_F32_E32    23, 27, 28

    ; Advance cache ptr & t
    R4_S_ADD_CO_U32      10, 10, 19
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, R_IMM(1)
    R4_S_ADD_CO_U32      13, 12, R_IMM(1)           ; pos + 1
    R4_S_CMP_LT_U32      18, 13                     ; t < pos + 1 (t <= pos)
    R4_S_CBRANCH_SCC1    .t_lp

    ; Normalize o_lat by 1/l and store
    R4_V_MOV_B32_E32     30, 17
    R4_V_RCP_F32_E32     30, R_VSRC(30)
    R4_V_READFIRSTLANE_B32 28, 30
    %assign _j 0
    %rep 8
    R4_V_MUL_F32_E32     (16 + _j), 28, (16 + _j)
    R4_GLOBAL_STORE_B32  1, (16 + _j), 4, (_j * 256)
    %assign _j _j + 1
    %endrep
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
