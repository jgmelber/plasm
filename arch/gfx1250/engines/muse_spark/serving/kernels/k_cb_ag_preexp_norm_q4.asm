; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; serving/kernels/k_cb_ag_preexp_norm_q4.asm
; Fused 8-GPU BF16 AllGather (preexp_local [M, 512]/GPU)
; + pre_expert_norm (ZC, eps=1e-5, dim=4096)
; + mode 0: OCP MXFP4 Quant -> moe_pre_q4[M, 2048] + moe_pre_sc[M, 128]
; + mode 1: RNE BF16 Pack -> moe_pre_bf16[M, 4096]
; Target: gfx1250, Wave32, 256 threads/WG = 1 token = 4096 dims
;
; Mapping:
; - WG m = tgid (0..M-1), Wave p = tid >> 5 (0..7), Lane l = tid & 31 (0..31)
; - Wave p reads p2p_in[p][m, 0..511] (512 BF16s = 1024 B) in 2 coalesced chunks:
; chunk 0: d_local = l * 8 .. l * 8 + 7 (256 elems = 8 groups of 32)
; chunk 1: d_local = 256 + l * 8 .. + 7 (256 elems = 8 groups of 32)
; - Every 4 consecutive lanes (4g .. 4g+3) own 32 consecutive elements =
; 1 exact OCP MXFP4 block! 2-step ds_bpermute XOR (xor 1, xor 2) finds
; block max_abs with ZERO LDS and ZERO barriers!
;
; Kernarg (112B):
; +0x00..+0x3F: u64 p2p_in[0..7] (bf16[M, 512] per peer)
; +0x40: u64 dst_a (u8[M, 2048] if mode==0; bf16[M, 4096] if mode==1)
; +0x48: u64 dst_s (u8[M, 128] if mode==0; unused if mode==1)
; +0x50: u64 norm_w (bf16[4096], pre_expert_norm, zero-centered)
; +0x58: u32 M (1..1024)
; +0x5C: f32 eps (1e-5f)
; +0x60: u32 mode (0 = MXFP4, 1 = BF16)
; +0x64..+0x6F: u32 _pad[3]
;
; Launch: block_x = 256, grid_x = M * 256, lds_bytes = 32, vgprs = 48
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%macro G1250_GLOBAL_STORE_B128 4 ; vaddr, vdata (4 regs), saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B8 4 ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro PACK_2F32_BF16 3 ; vdst, vlo, vhi
    R4_V_LSHRREV_B32_E32 44, R_IMM(16), (%2)
    R4_V_AND_B32_E32     44, R_IMM(1), 44
    R4_V_ADD_NC_U32_E32  45, 30, (%2)
    R4_V_ADD_NC_U32_E32  45, R_VSRC(44), 45
    R4_V_LSHRREV_B32_E32 45, R_IMM(16), 45

    R4_V_LSHRREV_B32_E32 44, R_IMM(16), (%3)
    R4_V_AND_B32_E32     44, R_IMM(1), 44
    R4_V_ADD_NC_U32_E32  (%1), 30, (%3)
    R4_V_ADD_NC_U32_E32  (%1), R_VSRC(44), (%1)
    R4_V_AND_B32_E32     (%1), 31, (%1)
    R4_V_OR_B32_E32      (%1), R_VSRC(%1), 45
%endmacro

; Quantize 1 F32 (v_in) * v_inv_scale -> 4-bit E2M1 nibble in v_nib (uses v44, v45; s33=0x7FFFFFFF)
%macro QUANT_1_E2M1 3 ; v_nib, v_in, v_inv_scale
    R4_V_MUL_F32_E32     44, R_VSRC(%3), (%2)
    R4_V_LSHRREV_B32_E32 (%1), R_IMM(28), 44
    R4_V_AND_B32_E32     (%1), R_IMM(8), (%1)       ; sign bit in bit 3
    R4_V_AND_B32_E32     44, 33, 44                 ; |scaled|
    R4_V_MOV_B32_E32     45, R_IMM(0)               ; mag = 0
    R4_V_CMP_LT_F32_E32  34, 44                     ; > 0.25f
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 40         ; 1 (Wait: use lit? No, s34..s40 hold thresholds!)
%endmacro

GFX1250_KERNEL_DESC 256, 112, 32, 48, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = m
    R4_S_LOAD_B256       8,  0, 64                  ; s[8:9]=dst_a, s[10:11]=dst_s, s[12:13]=norm_w, s14=M, s15=eps
    R4_S_LOAD_B32        16, 0, 96                  ; s16 = mode (0=MXFP4, 1=BF16)
    R4_S_WAIT_KMCNT      0

    R4_S_CMP_LT_U32      2, 14
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    R4_V_LSHRREV_B32_E32 6, R_IMM(5), 0
    R4_V_READFIRSTLANE_B32 24, 6                    ; s24 = p (0..7)
    R4_V_AND_B32_E32     1, R_IMM(31), 0            ; v1 = lane (0..31)
    R4_V_LSHLREV_B32_E32 2, R_IMM(4), 1             ; v2 = lane * 16 (BF16 offset)

    ; Load p2p_in[p] -> s[4:5]
    R4_S_LSHL_B32        25, 24, R_IMM(3)
    R4_S_ADD_CO_U32      26, 0, 25
    R4_S_ADD_CO_CI_U32   27, 1, R_IMM(0)
    R4_S_LOAD_B64        4, 26, 0
    R4_S_WAIT_KMCNT      0

    ; p2p_in[p] += m * 1024; norm_w += p * 1024
    R4_S_LSHL_B32        25, 2,  R_IMM(10)
    R4_S_ADD_CO_U32      4,  4,  25
    R4_S_ADD_CO_CI_U32   5,  5,  R_IMM(0)
    R4_S_LSHL_B32        26, 24, R_IMM(10)
    R4_S_ADD_CO_U32      12, 12, 26
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)

    R4_S_MOV_B32_LIT     30, 0x00007FFF
    R4_S_MOV_B32_LIT     31, 0xFFFF0000
    R4_S_MOV_B32_LIT     32, 0x39800000             ; 1.0f / 4096.0f

    ; Load 2x B128 BF16 from p2p_in[p] (16 elems/lane) -> unpack to v[16..31]
    R4_GLOBAL_LOAD_B128  16, 2, 4, 0
    R4_GLOBAL_LOAD_B128  20, 2, 4, 512
    R4_GLOBAL_LOAD_B128  32, 2, 12, 0               ; norm_w chunk 0
    R4_GLOBAL_LOAD_B128  36, 2, 12, 512             ; norm_w chunk 1
    R4_S_WAIT_LOADCNT    0

    ; Unpack 8 dwords v[16..23] backwards -> 16 F32s in v[16..31]
    %assign _d 7
    %rep 8
    R4_V_AND_B32_E32     (16 + _d*2 + 1), 31, (16 + _d)
    R4_V_LSHLREV_B32_E32 (16 + _d*2 + 0), R_IMM(16), (16 + _d)
    %assign _d _d - 1
    %endrep

    ; sum_sq across 16 elems -> v4
    R4_V_MOV_B32_E32     4, R_IMM(0)
    %assign _i 16
    %rep 16
    R4_V_FMAC_F32_E32    4, R_VSRC(_i), _i
    %assign _i _i + 1
    %endrep

    ; Reduce v4 across 256 threads via 32B LDS
    R4_WAVE32_SUM_F32    4, 6
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 1
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_st
    R4_V_MOV_B32_E32     6, 24
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_DS_STORE_B32      6, 4, 0
    R4_S_WAIT_DSCNT      0
.sk_st:
    R4_S_MOV_B32         S_EXEC_LO, 28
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

    ; inv_rms = rsqrt(sum_sq / 4096 + eps) -> v5
    R4_V_MUL_F32_E32     5, 32, 4
    R4_V_ADD_F32_E32     5, 15, 5
    R4_V_RSQ_F32_E32     5, R_VSRC(5)

    ; Apply pre_expert_norm: v[16..31] *= inv_rms * (1.0f + norm_w)
    %assign _j 0
    %rep 16
    %assign _vw (32 + (_j / 2))
    %if (_j & 1) == 0
    R4_V_LSHLREV_B32_E32 44, R_IMM(16), _vw
    %else
    R4_V_AND_B32_E32     44, 31, _vw
    %endif
    R4_V_ADD_F32_E32     44, R_F1, 44
    R4_V_MUL_F32_E32     (16 + _j), R_VSRC(16 + _j), 5
    R4_V_MUL_F32_E32     (16 + _j), R_VSRC(16 + _j), 44
    %assign _j _j + 1
    %endrep

    R4_S_CMP_EQ_U32      16, R_IMM(0)
    R4_S_CBRANCH_SCC0    .bf16_out

    ; --- Mode 0: OCP MXFP4 Quant (2 chunks x 8 elems/lane, 4 lanes = 32-elem block) ---
    ; dst_a += m * 2048 + p * 256; dst_s += m * 128 + p * 16
    R4_S_LSHL_B32        25, 2,  R_IMM(11)          ; m * 2048
    R4_S_LSHL_B32        26, 24, R_IMM(8)           ; p * 256
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    R4_S_LSHL_B32        25, 2,  R_IMM(7)           ; m * 128
    R4_S_LSHL_B32        26, 24, R_IMM(4)           ; p * 16
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      10, 10, 25
    R4_S_ADD_CO_CI_U32   11, 11, R_IMM(0)

    ; Thresholds in SGPRs s33..s41
    R4_S_MOV_B32_LIT     33, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     34, 0x3E800000             ; 0.25f
    R4_S_MOV_B32_LIT     35, 0x3F400000             ; 0.75f
    R4_S_MOV_B32_LIT     36, 0x3FA00000             ; 1.25f
    R4_S_MOV_B32_LIT     37, 0x3FE00000             ; 1.75f
    R4_S_MOV_B32_LIT     38, 0x40200000             ; 2.50f
    R4_S_MOV_B32_LIT     39, 0x40600000             ; 3.50f
    R4_S_MOV_B32_LIT     40, 0x40A00000             ; 5.00f
    R4_S_MOV_B32_LIT     41, 254

    ; Precompute bpermute addresses for xor 1 (v6) and xor 2 (v7), and byte offsets
    R4_V_XOR_B32_E32     6, R_IMM(1), 1
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 6
    R4_V_XOR_B32_E32     7, R_IMM(2), 1
    R4_V_LSHLREV_B32_E32 7, R_IMM(2), 7
    R4_V_LSHLREV_B32_E32 3, R_IMM(2), 1             ; v3 = lane * 4 (4 bytes = 8 nibbles)
    R4_V_LSHRREV_B32_E32 8, R_IMM(2), 1             ; v8 = lane >> 2 (scale byte idx 0..7)
    R4_V_AND_B32_E32     9, R_IMM(3), 1             ; v9 = lane & 3

    %assign _c 0
    %rep 2
    ; 1. Local max_abs across 8 elements of chunk _c -> v10
    R4_V_AND_B32_E32     10, 33, (16 + _c*8 + 0)
    %assign _k 1
    %rep 7
    R4_V_AND_B32_E32     11, 33, (16 + _c*8 + _k)
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    %assign _k _k + 1
    %endrep

    ; 2. 4-lane XOR reduction (xor 1, xor 2) -> v10 = 32-elem block max_abs
    R4_DS_BPERMUTE_B32   11, 6, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11
    R4_DS_BPERMUTE_B32   11, 7, 10
    R4_S_WAIT_DSCNT      0
    R4_V_MAX_NUM_F32_E32 10, R_VSRC(10), 11

    ; 3. OCP E8M0 scale -> v12, inv_scale_f32 -> v13
    R4_V_LSHRREV_B32_E32 12, R_IMM(23), 10
    R4_V_MOV_B32_E32     11, R_IMM(3)
    R4_V_CMP_LT_U32_E32  R_IMM(2), 12
    R4_V_CNDMASK_B32_E32 12, R_VSRC(11), 12
    R4_V_MOV_B32_E32     11, R_IMM(2)
    R4_V_SUB_NC_U32_E32  12, R_VSRC(12), 11         ; v12 = e8m0 (1..253)
    R4_V_SUB_NC_U32_E32  13, 41, 12                 ; 254 - e8m0
    R4_V_LSHLREV_B32_E32 13, R_IMM(23), 13          ; inv_scale_f32

    ; 4. Quantize 8 elements -> pack 8 nibbles into v14 (u32)
    R4_V_MOV_B32_E32     14, R_IMM(0)
    %assign _k 0
    %rep 8
    R4_V_MUL_F32_E32     44, R_VSRC(13), (16 + _c*8 + _k)
    R4_V_LSHRREV_B32_E32 46, R_IMM(28), 44
    R4_V_AND_B32_E32     46, R_IMM(8), 46           ; sign bit
    R4_V_AND_B32_E32     44, 33, 44                 ; |scaled|
    R4_V_MOV_B32_E32     45, R_IMM(0)
    R4_V_CMP_LT_F32_E32  34, 44
    R4_V_MOV_B32_E32     47, R_IMM(1)
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 47
    R4_V_CMP_LT_F32_E32  35, 44
    R4_V_MOV_B32_E32     47, R_IMM(2)
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 47
    R4_V_CMP_LT_F32_E32  36, 44
    R4_V_MOV_B32_E32     47, R_IMM(3)
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 47
    R4_V_CMP_LT_F32_E32  37, 44
    R4_V_MOV_B32_E32     47, R_IMM(4)
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 47
    R4_V_CMP_LT_F32_E32  38, 44
    R4_V_MOV_B32_E32     47, R_IMM(5)
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 47
    R4_V_CMP_LT_F32_E32  39, 44
    R4_V_MOV_B32_E32     47, R_IMM(6)
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 47
    R4_V_CMP_LT_F32_E32  40, 44
    R4_V_MOV_B32_E32     47, R_IMM(7)
    R4_V_CNDMASK_B32_E32 45, R_VSRC(45), 47
    R4_V_OR_B32_E32      45, R_VSRC(46), 45         ; 4-bit nibble
    %if _k > 0
    R4_V_LSHLREV_B32_E32 45, R_IMM(_k * 4), 45
    %endif
    R4_V_OR_B32_E32      14, R_VSRC(14), 45
    %assign _k _k + 1
    %endrep

    ; Store 4 bytes of FP4 nibbles (coalesced 128B transaction!)
    R4_GLOBAL_STORE_B32  3, 14, 8, (_c * 128)

    ; Lane (l & 3) == 0 stores 1 byte E8M0 scale
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 28, S_VCC_LO
    G1250_GLOBAL_STORE_B8 8, 12, 10, (_c * 8)
    R4_S_MOV_B32         S_EXEC_LO, 28
    %assign _c _c + 1
    %endrep

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.bf16_out:
    ; --- Mode 1: RNE BF16 Pack -> dst_a[m, 4096] ---
    ; dst_a += m * 8192 + p * 1024
    R4_S_LSHL_B32        25, 2,  R_IMM(13)
    R4_S_LSHL_B32        26, 24, R_IMM(10)
    R4_S_ADD_CO_U32      25, 25, 26
    R4_S_ADD_CO_U32      8,  8,  25
    R4_S_ADD_CO_CI_U32   9,  9,  R_IMM(0)

    PACK_2F32_BF16 40, 16, 17
    PACK_2F32_BF16 41, 18, 19
    PACK_2F32_BF16 42, 20, 21
    PACK_2F32_BF16 43, 22, 23
    G1250_GLOBAL_STORE_B128 2, 40, 8, 0

    PACK_2F32_BF16 40, 24, 25
    PACK_2F32_BF16 41, 26, 27
    PACK_2F32_BF16 42, 28, 29
    PACK_2F32_BF16 43, 30, 31
    G1250_GLOBAL_STORE_B128 2, 40, 8, 512

    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM
