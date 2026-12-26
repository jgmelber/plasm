; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_static_gate_init.asm — Precompute 65,536 B Coalesced 16-Plane FP32 Gate Table
;
; Evaluates the EXACT unmodified 11-instruction residual-gate sequence from
; ck78_recv_1wg.asm (L491-505) and ck79_recv_1wg.asm (L454-468) on the same
; gfx1250-strict ISA and identical FP/denorm control mode (RSRC1 upper 0xE00F0000):
;   w = x << 16 (even i) or x & 0xFFFF0000 (odd i)
;   w = mul_f32(inv_temp, w)           ; inv_temp = 0x40555555 (1.0 / 0.3)
;   w = mul_f32(-log2(e), w)           ; 0xBFB8AA3B
;   w = v_exp_f32(w)                   ; base-2 hardware exp
;   w = add_f32(1.0, w)
;   g = v_rcp_f32(w)                   ; hardware rcp
;   a = mul_f32(g, g)
;   a = sub_f32(1.0, a)
;   a = v_max_num_f32(0.001, a)        ; 0x3A83126F
;   r = v_rsq_f32(a)                   ; hardware rsq
;   t = mul_f32(a, r)                  ; exact rounded a * rsq(a)
;
; Coalesced 16-plane output layout (65,536 B total, exact gate.py:30-41 bijection):
;   q = tgid_x in 0..3, tid = v0 in 0..255, j in 0..3 (pair 2*j, 2*j+1):
;     d      = 2048*q + 8*tid + 2*j  (+0 for even, +1 for odd)
;     offset = 16384*q + 4096*j + 16*tid
;     table_out[offset : offset+16] = [g[d], t[d], g[d+1], t[d+1]]
;
; Target: gfx1250-strict, Wave32, grid_x = 4 * 256 (4 WGs x 256t), LDS = 0, 64 VGPRs
;
; Kernarg (32 B, 16B-aligned):
;   +0x00: u64 table_out     (65,536 B, >=128 B aligned)
;   +0x08: u64 gate_w_bf16   (16,384 B, bf16[8192])
;   +0x10: u32 inv_temp_bits (0 -> default 0x40555555; or explicit 0x40555555)
;   +0x14..+0x1F: u32 pad[3] (0)
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata(4-aligned), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

; Exact 11-instruction residual gate evaluation matching CK78 L491-505 & CK79 L454-468
; Inputs: %1 = source VGPR containing packed BF16 pair, %2 = parity (0=even lo16, 1=odd hi16)
; Uses: v11 (g out), v12 (t out), v13 (rsq tmp), s8=inv_temp, s31=0xFFFF0000, s33=-log2(e), s34=0.001f
%macro EVAL_GATE_11OP 2 ; vsrc_bf16, parity_0_or_1
    %if (%2) == 0
        R4_V_LSHLREV_B32_E32 11, R_IMM(16), (%1)
    %else
        R4_V_AND_B32_E32     11, 31, (%1)
    %endif
    R4_V_MUL_F32_E32     11, 8,  11             ; * inv_temp (0x40555555)
    R4_V_MUL_F32_E32     11, 33, 11             ; * -log2(e) (0xBFB8AA3B)
    R4_V_EXP_F32_E32     11, R_VSRC(11)
    R4_V_ADD_F32_E32     11, R_F1, 11
    R4_V_RCP_F32_E32     11, R_VSRC(11)         ; g = sigmoid(w * inv_temp)
    R4_V_MUL_F32_E32     12, R_VSRC(11), 11     ; g^2
    R4_V_SUB_F32_E32     12, R_F1, 12           ; 1 - g^2
    R4_V_MAX_NUM_F32_E32 12, 34, 12             ; max(0.001, 1 - g^2)
    R4_V_RSQ_F32_E32     13, R_VSRC(12)
    R4_V_MUL_F32_E32     12, R_VSRC(12), 13     ; t = a * rsq(a)
%endmacro

    dd 0                                            ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                            ; +0x04: private_segment_fixed_size
    dd 32                                           ; +0x08: kernarg_size
    dd 0                                            ; +0x0C: reserved
    dq 256                                          ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                                   ; +0x18..+0x2B: reserved
    dd ((((_code_end - _code_start) + 127) / 128) << 4) ; +0x2C: compute_pgm_rsrc3 (inst_pref_size)
    dd (0xE00F0000 | ((64 - 1) / 16))              ; +0x30: compute_pgm_rsrc1 (gfx1250 gran=16)
    dd (0x00000004 | 0x80)                          ; +0x34: compute_pgm_rsrc2
    dw 0x0408                                       ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                                    ; +0x3A..+0x3F: reserved
times (256 - 64) db 0
_code_start:

    R4_S_MOV_B32         2, S_TTMP9             ; s2 = q = tgid_x (0..3)
    R4_S_LOAD_B256       4, 0, 0x00             ; s[4:5]=table_out, s[6:7]=gate_w_bf16, s8=inv_temp
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, R_IMM(4)
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Default inv_temp = 0x40555555 when KA +0x10 == 0
    R4_S_CMP_EQ_U32      8, R_IMM(0)
    R4_S_CBRANCH_SCC0    .inv_ok
    R4_S_MOV_B32_LIT     8, 0x40555555
.inv_ok:

    ; Identical gate constants to CK78 / CK79
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     33, 0xBFB8AA3B         ; -log2(e)
    R4_S_MOV_B32_LIT     34, 0x3A83126F         ; 0.001f

    ; Byte offsets for q in 0..3, tid = v0 in 0..255
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0         ; v1 = tid * 16
    R4_S_LSHL_B32        12, 2, R_IMM(12)       ; s12 = q * 4096
    R4_S_LSHL_B32        13, 2, R_IMM(14)       ; s13 = q * 16384
    R4_V_ADD_NC_U32_E32  2, 12, 1               ; v2 = q * 4096 + tid * 16 (src)
    R4_V_ADD_NC_U32_E32  3, 13, 1               ; v3 = q * 16384 + tid * 16 (dst base)

    ; Load 8 BF16 weights (16 B) into v[4:7]
    R4_GLOBAL_LOAD_B128  4, 2, 6, 0
    R4_S_WAIT_LOADCNT    0

    ; Evaluate 8 exact gate factors and store 4 coalesced planes into v[16..31] -> table_out
    %assign _j 0
    %rep 4
        EVAL_GATE_11OP   (4 + _j), 0
        R4_V_MOV_B32_E32 (16 + _j*4 + 0), R_VSRC(11) ; g[2*_j]
        R4_V_MOV_B32_E32 (16 + _j*4 + 1), R_VSRC(12) ; t[2*_j]

        EVAL_GATE_11OP   (4 + _j), 1
        R4_V_MOV_B32_E32 (16 + _j*4 + 2), R_VSRC(11) ; g[2*_j + 1]
        R4_V_MOV_B32_E32 (16 + _j*4 + 3), R_VSRC(12) ; t[2*_j + 1]

        G1250_GLOBAL_STORE_B128 3, (16 + _j*4), 4, (_j * 4096)
        %assign _j _j + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
_code_end:
