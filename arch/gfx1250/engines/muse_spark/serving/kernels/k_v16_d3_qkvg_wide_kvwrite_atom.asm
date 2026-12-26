; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; k_v16_d3_qkvg_wide_kvwrite_atom.asm
; Small Fusion Pair #3: D3 QKVG wide (TP4, M=1..8, N=4608, K=8192, SK=8)
;                    +  v16c Dual Paged FP8 KV Writer (Plasm 16-tok + ATOM 256-tok)
;                    +  QK-RMSNorm + RoPE/NoPE + FP8 Q + Direct Gate Epilogue
;
; Architecture (Zero-Spinning, Zero-Occupancy-Drop):
;   - Exact D3 QKVG wide TDM/WMMA GEMM loop (288 WGs x 256 threads = 8 Wave32,
;     108,544 B LDS, 96 VGPRs, max_v = 87, N16 tile per WG).
;   - After the existing 8-split LDS fold (wave s3 owns row tok = s3 < M,
;     lanes 0..15 hold final FP32 columns [tile*16 .. tile*16+15] in v16):
;     * Gate tiles (tile 160..287, 128 WGs, 32 Gate heads):
;         Convert/write BF16 gate directly to atom_gate_bf16_out (and legacy
;         FP32 attn_gate_out when s65==0) right in the GEMM epilogue!
;         ZERO staging writes, ZERO atomics, ZERO gate round-trip traffic!
;     * Q/K/V tiles (tile 0..159, 160 WGs = 40 heads x 4 N16 tiles/head):
;         - Head mapping: head = tile >> 2:
;             0..31  -> Q heads (q_h = head)
;             32..35 -> K heads (kv_h = head - 32)
;             36..39 -> V heads (kv_h = head - 36)
;         - Per-(row, head) arrival counters: head_done[tok * 40 + head]
;           (320 dwords = 1280 B, zeroed once at init, self-resetting!).
;           Per-wave counters require ZERO extra WG barriers, so waves s3 >= M
;           can exit immediately with zero barrier-divergence risk!
;         - Exact gfx1250 release/acquire protocol (matching d1_ck77_batched.asm):
;             1. Store 16 F32 columns to qkvg_stage with SCOPE_DEV
;             2. s_wait_storecnt 0
;             3. Lane 0: global_atomic_add_u32_rtn(+1, SCOPE_DEV) on head_done[tok*40+head]
;             4. s_wait_loadcnt 0, restore full 32-lane EXEC
;             5. If old < 3: s_endpgm immediately (ZERO SPINNING!)
;             6. Last arriver (old == 3):
;                  - Lane 0 self-reset head_done[tok*40+head] = 0 (SCOPE_DEV) + s_wait_storecnt 0
;                  - Restore full 32-lane EXEC
;                  - global_inv scope:SCOPE_DEV + s_wait_loadcnt 0
;                  - Load all 64 F32 elements (v2=d[0..31], v3=d[32..63]) via SCOPE_DEV
;                  - Run exact bit-identical QK-RMSNorm + RoPE/NoPE + FP8 Q /
;                    canonical Plasm 16-tok FP8 KV (+ F32 scale) +
;                    ATOM 256-tok T3b-i Preshuffled FP8 KV (SWA ring or Full)!
;
; Kernarg (160 B = 0xA0, 16B aligned):
;   +0x00: u64 qkvg_stage         (f32[M, 4608] Q/K/V staging; Gate cols never touched)
;   +0x08: u64 A                  (bf16[M, 8192])
;   +0x10: u64 B                  (bf16[4608, 8192])
;   +0x18: u32 M                  (1..8)
;   +0x1C: u32 N                  (must be 4608)
;   +0x20: u32 K                  (must be 8192)
;   +0x24: u32 split_k            (must be 8)
;   +0x28: u32 flags              (must be 0)
;   +0x2C: u32 is_full_attn       (0 = SWA + RoPE, 1 = Full + NoPE)
;   +0x30: u64 head_done          (u32[320] = 1280 B, zeroed once at init, self-resetting)
;   +0x38: u32 max_pages_req      (Plasm 16-tok block_table row stride)
;   +0x3C: f32 qk_scale           (0x40AF230E = 5.473029136657715f, muse_consts.inc:84)
;   +0x40: u64 q_out              (f32[M, 32, 64] legacy FP32 Q; skipped when s65==1)
;   +0x48: u64 attn_gate_out      (f32[M, 32, 64] legacy FP32 Gate; skipped when s65==1)
;   +0x50: u64 k_pool             (e4m3[N_pages, 16, 4, 64])
;   +0x58: u64 v_pool             (e4m3[N_pages, 16, 4, 64])
;   +0x60: u64 tok_meta_ptr       (u64[M]: lo32 = seq_pos, hi32 = req_slot)
;   +0x68: u64 block_table_ptr    (u32[MAX_REQS, max_pages_req])
;   +0x70: u64 k_scale_pool       (f32[N_pages, 4, 16])
;   +0x78: u64 v_scale_pool       (f32[N_pages, 4, 16])
;   +0x80: u64 atom_kv_layer_base (0 = skip ATOM KV; else [N_p256, 2, 4, 16384] fp8)
;   +0x88: u64 atom_bt_ptr        (0 = skip ATOM KV; else i32[MAX_REQS, 4160])
;   +0x90: u64 atom_q_fp8_out     (0 = skip FP8 Q;   else e4m3[M, 32, 64])
;   +0x98: u64 atom_gate_bf16_out (0 = skip BF16 G;  else bf16[M, 32, 64])
;
; Launch: grid_x = 288 * 256 = 73728, block_x = 256, lds_bytes = 108544, vgprs = 96
; ============================================================================
bits 64
%include "gfx1250_strict.inc"

%define SPLITS      8
%define INNER       8192
%define REDUCE      1
%define KSTEPS      (INNER / SPLITS / 64)   ; 16
%define TSTEPS      (KSTEPS / 2)            ; 8
%define ROW_BYTES   256
%define ROW_STRIDE  272
%define TDM_DESC0   0x07500000
%define PANEL       (16 * ROW_STRIDE)       ; 4352
%define RING        (3 * PANEL)             ; 13056
%define SCRATCH     (SPLITS * RING)         ; 104448
%define LDS_BYTES   (SCRATCH + REDUCE * SPLITS * 512) ; 108544
%define ACC         80
%define NREG        96
%define KA_SIZE     160

%define G1250_SCOPE_DEV 0x00080000

; --- GFX1250-strict vector conversion, DPP, global scope & atomic macros ---

%macro G1250_V_CVT_PK_F32_FP8_LO 2
    dd (0x7E00DD00 | (((%1) & 0xFF) << 17) | ((%2) & 0xFF))
%endmacro

%macro G1250_V_CVT_PK_FP8_F32_LO 3
    dd (0xD7690000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_CVT_PK_BF16_F32 3
    dd (0xD76D0000 | ((%1) & 0xFF))
    dd (0x02000000 | (((256 + (%3)) & 0x1FF) << 9) | ((256 + (%2)) & 0x1FF))
%endmacro

%macro G1250_V_MAX_NUM_F32_DPP 4    ; vdst, vsrc0, vsrc1, dpp_ctrl16
    dd (0x2C0000FA | (((%1) & 0xFF) << 17) | (((%3) & 0xFF) << 9))
    dd (0xFF000000 | (((%4) & 0xFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B8 4      ; vaddr, vdata, saddr, offset
    dd (0xEE060000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B16 4     ; vaddr, vdata, saddr, offset
    dd (0xEE064000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B32_DEV 4 ; vaddr, vdata, saddr, offset
    dd (0xEE068000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_LOAD_B32_DEV 4  ; vdst, vaddr, saddr, offset
    dd (0xEE050000 | ((%3) & 0x7F))
    dd (G1250_SCOPE_DEV | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 5 ; vdst, vaddr, vdata, saddr, offset
    dd (0xEE0D4000 | ((%4) & 0x7F))
    dd (0x00180000 | (((%3) & 0xFF) << 23) | ((%1) & 0xFF))
    dd ((((%5) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_INV_DEV 0
    dd 0xEE0AC07C
    dd 0x00080000
    dd 0x00000000
%endmacro

; --- D3 Wide Kernel Descriptor (exact gfx1250 gran=16 + inst_pref_size) ---
%macro D3_FUSED_DESC 6
    dd (%3)                                 ; +0x00: group_segment_fixed_size (LDS)
    dd 0                                    ; +0x04: private_segment_fixed_size
    dd (%2)                                 ; +0x08: kernarg_size
    dd 0                                    ; +0x0C: reserved
    dq (%1)                                 ; +0x10: kernel_code_entry_byte_offset
    times 20 db 0                           ; +0x18..+0x2B: reserved
    dd ((((d3_end - d3_entry) + 127) / 128) << 4) ; +0x2C: compute_pgm_rsrc3 (inst_pref_size)
    dd (0xE00F0000 | (((%4) - 1) / 16))     ; +0x30: compute_pgm_rsrc1 (gfx1250 gran=16)
    dd (0x00000004 | (%6))                  ; +0x34: compute_pgm_rsrc2
    dw 0x0408                               ; +0x38: kernel_code_properties (kernarg+wave32)
    times 6 db 0                            ; +0x3A..+0x3F: reserved
%endmacro

; --- Exact D3 Wide TDM + WMMA Macros (bit-identical to k_v15_qkv_wide.bin) ---
%macro ISSUE_TDM 1
    R4_S_MOV_B32 33, (56 + (%1 % 3))
    G1250_TENSOR_LOAD_TO_LDS 32,40
    R4_S_ADD_CO_U32 34, 34, 51
    R4_S_ADD_CO_CI_U32 35, 35, R_IMM(0)
%endmacro

%macro ISSUE_A 1
    %assign t 0
    %rep 4
        R4_GLOBAL_LOAD_B128 (16+16*(%1 % 3)+4*t), 4, 6, (128*%1+16*(t&1)+64*(t>>1))
        %assign t t+1
    %endrep
%endmacro

%macro STEP_HALF 4
    R4_DS_LOAD_B128 64, 5, (PANEL*(%1 % 3) + %2)
    R4_DS_LOAD_B128 68, 5, (PANEL*(%1 % 3) + %2 + 16)
    R4_DS_LOAD_B128 72, 5, (PANEL*(%1 % 3) + %2 + 64)
    R4_DS_LOAD_B128 76, 5, (PANEL*(%1 % 3) + %2 + 80)
    R4_S_WAIT_LOADCNT %4
    R4_S_WAIT_DSCNT 2
    G1250_V_WMMA_F32_16X16X32_BF16 ACC,(16+16*(%3 % 3)),64,ACC
    R4_S_WAIT_DSCNT 0
    G1250_V_WMMA_F32_16X16X32_BF16 ACC,(24+16*(%3 % 3)),72,ACC
%endmacro

D3_FUSED_DESC 256, KA_SIZE, LDS_BYTES, NREG, 0, 0x80
times (256 - 64) db 0

d3_entry:
    ; ========================================================================
    ; PART 1: EXACT D3 QKVG WIDE GEMM + 8-SPLIT LDS FOLD
    ; ========================================================================
    R4_S_MOV_B32 2, S_TTMP9                         ; s2 = tile (0..287)
    R4_S_LOAD_B256 4,0,0                            ; s[4:5]=qkvg_stage, s[6:7]=A, s[8:9]=B, s10=M, s11=N
    R4_S_LOAD_B128 12,0,32                          ; s12=K, s13=SK, s14=flags, s15=is_full
    R4_V_LSHRREV_B32_E32 1,R_IMM(5),0
    R4_V_READFIRSTLANE_B32 3,1                      ; s3 = split / wave_id (0..7)
    R4_V_AND_B32_E32 0,R_IMM(31),0                  ; v0 = lane (0..31)
    R4_V_AND_B32_E32 2,R_IMM(15),0                  ; v2 = col16 (lane & 15)
    R4_V_AND_B32_E32 3,R_IMM(16),0
    R4_V_LSHLREV_B32_E32 3,R_IMM(1),3               ; v3 = (lane & 16) << 1
    R4_S_WAIT_KMCNT 0

    ; Validate M in 1..8, N == 4608, K == 8192, SK == 8, flags == 0, tile < 288
    R4_S_SUB_CO_U32 15,10,R_IMM(1)
    R4_S_CMP_GE_U32 15,R_IMM(8)
    R4_S_CBRANCH_SCC1 .bad
    R4_S_MOV_B32_LIT 19,4608
    R4_S_CMP_EQ_U32 11,19
    R4_S_CBRANCH_SCC0 .bad
    R4_S_MOV_B32_LIT 19,INNER
    R4_S_CMP_EQ_U32 12,19
    R4_S_CBRANCH_SCC0 .bad
    R4_S_CMP_EQ_U32 13,R_IMM(SPLITS)
    R4_S_CBRANCH_SCC0 .bad
    R4_S_CMP_EQ_U32 14,R_IMM(0)
    R4_S_CBRANCH_SCC0 .bad
    R4_S_LSHR_B32 16,11,R_IMM(4)
    R4_S_CMP_LT_U32 2,16
    R4_S_CBRANCH_SCC1 .ok
.bad:
    R4_S_ENDPGM

.ok:
    R4_S_LSHL_B32 18,2,R_IMM(4)                     ; s18 = nbase = tile * 16
    R4_S_LSHL_B32 19,12,R_IMM(1)                    ; s19 = K * 2 = 16384
    R4_S_MOV_B32_LIT 20,(2 * INNER / SPLITS)        ; 2048
    R4_S_MUL_I32 24,3,20                            ; s24 = split * 2048
    R4_S_MUL_I32 20,18,19                           ; nbase * (K * 2)
    R4_S_ADD_CO_U32 20,20,24
    R4_S_ADD_CO_U32 34,8,20
    R4_S_ADD_CO_CI_U32 35,9,R_IMM(0)
    R4_S_MOV_B32_LIT 51,0x01ffffff
    R4_S_MOV_B32_LIT 52,0x80000000
    R4_S_AND_B32 35,35,51
    R4_S_OR_B32 35,35,52
    R4_S_MOV_B32 32,R_IMM(1)
    R4_S_MOV_B32_LIT 40,TDM_DESC0
    R4_S_MOV_B32_LIT 41,(ROW_BYTES<<16)
    R4_S_MOV_B32_LIT 42,(16<<16)
    R4_S_MOV_B32_LIT 43,(ROW_BYTES<<16)
    R4_S_MOV_B32 44,R_IMM(16)
    R4_S_MOV_B32 45,19
    R4_S_MOV_B32 46,R_IMM(0)
    R4_S_MOV_B32 47,R_IMM(0)
    R4_S_MOV_B32_LIT 50,RING
    R4_S_MUL_I32 56,3,50
    R4_S_MOV_B32_LIT 50,PANEL
    R4_S_ADD_CO_U32 57,56,50
    R4_S_ADD_CO_U32 58,57,50
    R4_S_MOV_B32_LIT 51,ROW_BYTES
    R4_S_MOV_B32_LIT 52,ROW_STRIDE
    R4_V_AND_B32_E32 4,R_IMM(7),0
    R4_V_CMP_GT_U32_E32 10,4
    R4_V_CNDMASK_B32_E32 4,R_IMM(0),4
    R4_V_MUL_LO_U32 4,R_VSRC(4),19
    R4_V_ADD_NC_U32_E32 4,24,4
    R4_V_ADD_NC_U32_E32 4,R_VSRC(3),4

    ISSUE_TDM 0
    ISSUE_A 0
    R4_V_MUL_LO_U32 5,R_VSRC(2),52
    R4_V_ADD_NC_U32_E32 5,56,5
    R4_V_ADD_NC_U32_E32 5,R_VSRC(3),5
    ISSUE_TDM 1
    ISSUE_A 1
    %assign i 0
    %rep 8
        R4_V_MOV_B32_E32 (ACC+i),R_IMM(0)
        %assign i i+1
    %endrep
    ISSUE_TDM 2
    ISSUE_A 2

    %assign w 0
    %rep TSTEPS
        %assign k0 (2 * w)
        %assign k1 (2 * w + 1)
        %if w < TSTEPS - 2
            %assign twait 2
        %elif w == TSTEPS - 2
            %assign twait 1
        %else
            %assign twait 0
        %endif
        %assign rem0 (KSTEPS - 1 - k0)
        %if rem0 > 2
            %assign rem0 2
        %endif
        %assign rem1 (KSTEPS - 1 - k1)
        %if rem1 > 2
            %assign rem1 2
        %endif
        G1250_S_WAIT_TENSORCNT twait
        STEP_HALF w, 0, k0, (4 * rem0)
        %if (k0 + 3) < KSTEPS
            ISSUE_A (k0 + 3)
        %endif
        STEP_HALF w, 128, k1, (4 * rem1)
        %if (w + 3) < TSTEPS
            ISSUE_TDM (w + 3)
        %endif
        %if (k1 + 3) < KSTEPS
            ISSUE_A (k1 + 3)
        %endif
        %assign w w+1
    %endrep

    ; --- Exact D3 8-split LDS fold ---
    R4_S_LSHL_B32 20,11,R_IMM(2)                    ; s20 = N * 4 = 18432
    R4_V_ADD_NC_U32_E32 7,18,2                      ; v7 = tile*16 + col16
    R4_V_LSHLREV_B32_E32 7,R_IMM(2),7               ; v7 = (tile*16 + col16) * 4
    R4_V_LSHLREV_B32_E32 6,R_IMM(2),2               ; v6 = col16 * 4
    R4_V_CMP_GT_U32_E32 R_IMM(16),0
    R4_S_AND_SAVEEXEC_B32 25,S_VCC_LO
    R4_S_MOV_B32_LIT 21,SCRATCH
    R4_S_LSHL_B32 22,3,R_IMM(9)
    R4_S_ADD_CO_U32 22,21,22
    R4_V_ADD_NC_U32_E32 8,22,6
    %assign j 0
    %rep 8
        R4_DS_STORE_B32 8,(ACC+j),(64*j)
        %assign j j+1
    %endrep
    R4_S_MOV_B32 S_EXEC_LO,25
    R4_S_WAIT_DSCNT 0
    R4_S_BARRIER
    ; No further s_barrier anywhere after this point: waves s3 >= M exit safely!
    R4_S_CMP_GE_U32 3,10
    R4_S_CBRANCH_SCC1 .exit
    R4_V_CMP_GT_U32_E32 R_IMM(16),0
    R4_S_AND_SAVEEXEC_B32 25,S_VCC_LO               ; s25 = 0xFFFFFFFF, EXEC = lanes 0..15
    R4_S_LSHL_B32 22,3,R_IMM(6)
    R4_S_ADD_CO_U32 22,21,22
    R4_V_ADD_NC_U32_E32 8,22,6
    %assign j 0
    %rep SPLITS
        R4_DS_LOAD_B32 (16+j),8,(512*j)
        %assign j j+1
    %endrep
    R4_S_MUL_I32 23,3,20                            ; s23 = tok * 18432
    R4_V_ADD_NC_U32_E32 7,23,7                      ; v7 = (tok*4608 + tile*16 + col16)*4
    R4_S_WAIT_DSCNT 0
    %assign j 1
    %rep SPLITS-1
        R4_V_ADD_F32_E32 16,R_VSRC(16),(16+j)
        %assign j j+1
    %endrep

    ; ========================================================================
    ; PART 2: FUSED EPILOGUE (v16[0..15] = exact final FP32 for row tok=s3)
    ;   - tile >= 160 -> DIRECT GATE EPILOGUE (0 staging, 0 atomics!)
    ;   - tile <  160 -> Q/K/V PUBLISH + ZERO-SPIN LAST-ARRIVER KV WRITER
    ; ========================================================================
    R4_S_MOV_B32_LIT     27, 160
    R4_S_CMP_GE_U32      2, 27
    R4_S_CBRANCH_SCC0    .qkv_publish

    ; ------------------------------------------------------------------------
    ; PATH A: DIRECT GATE EPILOGUE (tiles 160..287, heads 40..71 -> g_h 0..31)
    ;   EXEC = 0x0000FFFF (lanes 0..15), v16 = final FP32 gate, v6 = col16*4
    ; ------------------------------------------------------------------------
    R4_S_LOAD_B64        40, 0, 0x48                ; s[40:41] = attn_gate_out
    R4_S_LOAD_B128       56, 0, 0x90                ; s[56:57] = atom_q_fp8_out, s[58:59] = atom_gate_bf16_out
    R4_S_SUB_CO_U32      26, 2, 27                  ; s26 = gtile = tile - 160 (0..127)
    R4_S_WAIT_KMCNT      0

    ; s65 = (atom_q_fp8_out != 0 && atom_gate_bf16_out != 0) ? 1 : 0
    R4_S_MOV_B32         65, R_IMM(0)
    R4_S_OR_B32          62, 56, 57
    R4_S_CBRANCH_SCC0    .gate_s65_done
    R4_S_OR_B32          62, 58, 59
    R4_S_CBRANCH_SCC0    .gate_s65_done
    R4_S_MOV_B32         65, R_IMM(1)
.gate_s65_done:

    ; Legacy FP32 attn_gate_out (only when s65 == 0 && attn_gate_out != 0)
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC0    .gate_skip_legacy
    R4_S_OR_B32          62, 40, 41
    R4_S_CBRANCH_SCC0    .gate_skip_legacy
    R4_S_LSHL_B32        27, 3, R_IMM(13)           ; tok * 8192
    R4_S_LSHL_B32        28, 26, R_IMM(6)           ; gtile * 64
    R4_S_ADD_CO_U32      27, 27, 28
    R4_S_ADD_CO_U32      40, 40, 27
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_GLOBAL_STORE_B32  6, 16, 40, 0
.gate_skip_legacy:

    ; ATOM BF16 atom_gate_bf16_out (when atom_gate_bf16_out != 0)
    R4_S_OR_B32          62, 58, 59
    R4_S_CBRANCH_SCC0    .gate_done
    R4_S_LSHL_B32        27, 3, R_IMM(12)           ; tok * 4096
    R4_S_LSHL_B32        28, 26, R_IMM(5)           ; gtile * 32
    R4_S_ADD_CO_U32      27, 27, 28
    R4_S_ADD_CO_U32      58, 58, 27
    R4_S_ADD_CO_CI_U32   59, 59, R_IMM(0)
    R4_V_LSHLREV_B32_E32 18, R_IMM(1), 2            ; v18 = col16 * 2 (0..30)
    G1250_V_CVT_PK_BF16_F32 17, 16, 16              ; v17[15:0] = HW RNE BF16(v16)
    G1250_GLOBAL_STORE_B16  18, 17, 58, 0           ; 16 lanes x 2B = 32B coalesced
.gate_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ------------------------------------------------------------------------
    ; PATH B: Q/K/V PUBLISH + ZERO-SPIN LAST-ARRIVER (tiles 0..159, heads 0..39)
    ;   Exact d1_ck77_batched.asm:394-421 release/acquire protocol!
    ; ------------------------------------------------------------------------
.qkv_publish:
    R4_S_LOAD_B128       28, 0, 0x30                ; s[28:29]=head_done, s30=max_pages_req, s31=qk_scale
    G1250_GLOBAL_STORE_B32_DEV 7, 16, 4, 0          ; release-store 16 F32 cols to qkvg_stage (SCOPE_DEV)
    R4_S_LSHR_B32        26, 2, R_IMM(2)            ; s26 = head (0..39)
    R4_S_MOV_B32         27, R_IMM(40)
    R4_S_MUL_I32         27, 3, 27                  ; tok * 40
    R4_S_ADD_CO_U32      27, 27, 26                 ; tok * 40 + head
    R4_S_LSHL_B32        27, 27, R_IMM(2)           ; byte offset = (tok * 40 + head) * 4
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_STORECNT   0                          ; drain all 16 SCOPE_DEV stores BEFORE atomic

    ; Lane 0 atomic arrival on head_done[tok * 40 + head]
    R4_V_MOV_B32_E32     6, 27                      ; v6 = counter byte offset
    R4_V_MOV_B32_E32     7, R_IMM(1)                ; v7 = 1
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)        ; Lane 0 ONLY
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 8, 6, 7, 28, 0
    R4_S_WAIT_LOADCNT    0
    R4_S_MOV_B32         S_EXEC_LO, 25              ; Restore full 32-lane EXEC (0xFFFFFFFF)
    R4_V_READFIRSTLANE_B32 27, 8                    ; s27 = old count (0..3)

    R4_S_CMP_EQ_U32      27, R_IMM(3)
    R4_S_CBRANCH_SCC1    .last_arriver
    R4_S_ENDPGM                                     ; Non-last tiles exit immediately (ZERO SPIN!)

.last_arriver:
    ; Self-reset head_done[tok * 40 + head] = 0 (race-free: all 4 tiles arrived!)
    R4_V_MOV_B32_E32     7, R_IMM(0)
    R4_S_MOV_B32         S_EXEC_LO, R_IMM(1)
    G1250_GLOBAL_STORE_B32_DEV 6, 7, 28, 0
    R4_S_WAIT_STORECNT   0
    R4_S_MOV_B32         S_EXEC_LO, 25              ; Restore full 32-lane EXEC (0xFFFFFFFF)

    ; Device-scope acquire invalidate so peer SCOPE_DEV staging stores are visible
    G1250_GLOBAL_INV_DEV
    R4_S_WAIT_LOADCNT    0

    ; Load remaining KV-writer kernargs while issuing 64-col staging load
    R4_S_LOAD_B32        21, 0, 0x2C                ; s21 = is_full_attn
    R4_S_LOAD_B256       32, 0, 0x40                ; s[32:33]=q_out, s[34:35]=attn_gate_out, s[36:37]=k_pool, s[38:39]=v_pool
    R4_S_LOAD_B256       40, 0, 0x60                ; s[40:41]=tok_meta, s[42:43]=block_table, s[44:45]=k_scale, s[46:47]=v_scale
    R4_S_LOAD_B256       48, 0, 0x80                ; s[48:49]=atom_kv, s[50:51]=atom_bt, s[52:53]=atom_q_fp8, s[54:55]=atom_gate_bf16

    ; Load all 64 F32 elements of (tok, head): v2 = head[lane], v3 = head[lane + 32]
    R4_S_MOV_B32_LIT     22, 18432                  ; 4608 * 4
    R4_S_MUL_I32         22, 3, 22                  ; tok * 18432
    R4_S_LSHL_B32        23, 26, R_IMM(8)           ; head * 256
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_ADD_CO_U32      4, 4, 22
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_V_LSHLREV_B32_E32 1, R_IMM(2), 0             ; v1 = lane * 4 (0..124)
    G1250_GLOBAL_LOAD_B32_DEV 2, 1, 4, 0
    G1250_GLOBAL_LOAD_B32_DEV 3, 1, 4, 128

    ; Wait for kernargs, then issue tok_meta[tok] load
    R4_S_WAIT_KMCNT      0
    R4_S_LSHL_B32        22, 3, R_IMM(3)            ; tok * 8
    R4_S_ADD_CO_U32      40, 40, 22
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_LOAD_B64        56, 40, 0                  ; s56 = seq_pos, s57 = req_slot (in flight)

    ; Precompute bpermute & packing tables while tok_meta + staging loads are in flight
    R4_V_AND_B32_E32     16, R_IMM(7), 0
    R4_V_LSHLREV_B32_E32 16, R_IMM(4), 16           ; v16 = (lane & 7) << 4
    R4_V_ADD_NC_U32_E32  17, R_IMM(4), 16
    R4_V_ADD_NC_U32_E32  18, R_IMM(8), 16
    R4_V_ADD_NC_U32_E32  19, R_IMM(12), 16
    R4_V_CMP_LT_U32_E32  R_IMM(7), 0                ; lane >= 8
    R4_V_MOV_B32_LIT     20, 0x00000400
    R4_V_MOV_B32_LIT     12, 0x00000501
    R4_V_CNDMASK_B32_E32 20, R_VSRC(20), 12
    R4_V_MOV_B32_E32     21, R_IMM(0)               ; v21 = 0 (lane-0 scale store vaddr)
    R4_V_MOV_B32_E32     22, R_IMM(64)              ; v22 = 64 (lane 16 * 4 for wave32 sum)
    R4_V_XOR_B32_E32     23, R_IMM(16), 0
    R4_V_LSHLREV_B32_E32 23, R_IMM(2), 23           ; v23 = (lane ^ 16) * 4 for amax bperm
    R4_S_MOV_B32_LIT     66, 0x05040100             ; perm sel

    ; s65 = (atom_q_fp8_out != 0 && atom_gate_bf16_out != 0) ? 1 : 0
    R4_S_MOV_B32         65, R_IMM(0)
    R4_S_OR_B32          62, 52, 53
    R4_S_CBRANCH_SCC0    .qkv_s65_done
    R4_S_OR_B32          62, 54, 55
    R4_S_CBRANCH_SCC0    .qkv_s65_done
    R4_S_MOV_B32         65, R_IMM(1)
.qkv_s65_done:

    R4_S_WAIT_KMCNT      0                          ; s56 = seq_pos, s57 = req_slot ready
    R4_S_WAIT_LOADCNT    0                          ; v2, v3 ready

    ; V heads (head 36..39) skip QK-RMSNorm and RoPE!
    R4_S_CMP_GE_U32      26, R_IMM(36)
    R4_S_CBRANCH_SCC1    .do_v_head

    ; --- Exact QK-RMSNorm (identical FP32 sequence to k_v16_qkvg_rope_paged_kv_fp8_atom) ---
    R4_V_MUL_F32_E32     4, R_VSRC(2), 2
    R4_V_FMAC_F32_E32    4, R_VSRC(3), 3
    R4_V_ADD_F32_DPP     4, 4, 4, 0x00B1
    R4_V_ADD_F32_DPP     4, 4, 4, 0x004E
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0164
    R4_V_ADD_F32_DPP     4, 4, 4, 0x0168
    R4_DS_BPERMUTE_B32   5, 22, 4
    R4_S_WAIT_DSCNT      0
    R4_V_ADD_F32_E32     4, R_VSRC(4), 5
    R4_V_READFIRSTLANE_B32 22, 4
    R4_V_MOV_B32_E32     4, 22
    R4_V_MUL_F32_LIT     4, 0x3C800000, 4           ; * (1/64)
    R4_V_ADD_F32_LIT     4, 0x3727C5AC, 4           ; + 1e-5
    R4_V_RSQ_F32_E32     4, R_VSRC(4)
    R4_V_MUL_F32_E32     2, R_VSRC(2), 4
    R4_V_MUL_F32_E32     3, R_VSRC(3), 4

    ; --- Exact RoPE if is_full_attn == 0 ---
    R4_S_CMP_EQ_U32      21, R_IMM(0)
    R4_S_CBRANCH_SCC0    .qk_rope_done
    R4_V_CVT_F32_U32_E32 12, R_VSRC(0)
    R4_V_MUL_F32_LIT     12, 0xBF1773DA, 12         ; -log2(500000)/32
    R4_V_EXP_F32_E32     12, R_VSRC(12)             ; inv_freq
    R4_V_CVT_F32_U32_E32 13, 56                     ; (float)seq_pos
    R4_V_MUL_F32_E32     13, R_VSRC(13), 12
    R4_V_MUL_F32_E32     13, R_INV2PI, 13
    R4_V_COS_F32_E32     14, R_VSRC(13)             ; cos
    R4_V_SIN_F32_E32     15, R_VSRC(13)             ; sin
    R4_V_MUL_F32_E32     12, R_VSRC(2), 14
    R4_V_MUL_F32_E32     13, R_VSRC(3), 15
    R4_V_SUB_F32_E32     12, R_VSRC(12), 13
    R4_V_MUL_F32_E32     13, R_VSRC(2), 15
    R4_V_FMAC_F32_E32    13, R_VSRC(3), 14
    R4_V_MOV_B32_E32     2, R_VSRC(12)
    R4_V_MOV_B32_E32     3, R_VSRC(13)
.qk_rope_done:

    ; Branch K heads (head 32..35) vs Q heads (head 0..31)
    R4_S_CMP_GE_U32      26, R_IMM(32)
    R4_S_CBRANCH_SCC1    .do_k_head

    ; ------------------------------------------------------------------------
    ; Q HEAD OUTPUT (head 0..31): qk_scale + optional legacy F32 + optional ATOM FP8 Q
    ; ------------------------------------------------------------------------
    R4_V_MUL_F32_E32     2, 31, 2
    R4_V_MUL_F32_E32     3, 31, 3

    ; Legacy FP32 q_out (only when s65 == 0 && q_out != 0)
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC0    .q_skip_legacy
    R4_S_OR_B32          62, 32, 33
    R4_S_CBRANCH_SCC0    .q_skip_legacy
    R4_S_LSHL_B32        22, 3, R_IMM(5)            ; tok * 32
    R4_S_ADD_CO_U32      22, 22, 26                 ; + head
    R4_S_LSHL_B32        22, 22, R_IMM(8)           ; * 256 B/head
    R4_S_ADD_CO_U32      32, 32, 22
    R4_S_ADD_CO_CI_U32   33, 33, R_IMM(0)
    R4_GLOBAL_STORE_B32  1, 2, 32, 0
    R4_GLOBAL_STORE_B32  1, 3, 32, 128
.q_skip_legacy:

    ; Optional ATOM FP8 Q write (atom_q_fp8_out != 0): e4m3[M, 32, 64]
    R4_S_OR_B32          62, 52, 53
    R4_S_CBRANCH_SCC0    .q_done
    R4_S_LSHL_B32        22, 3, R_IMM(5)            ; tok * 32
    R4_S_ADD_CO_U32      22, 22, 26                 ; + head
    R4_S_LSHL_B32        22, 22, R_IMM(6)           ; * 64 B/head
    R4_S_ADD_CO_U32      52, 52, 22
    R4_S_ADD_CO_CI_U32   53, 53, R_IMM(0)

    G1250_V_CVT_PK_FP8_F32_LO 4, 2, 3
    R4_DS_BPERMUTE_B32   8,  16, 4
    R4_DS_BPERMUTE_B32   9,  17, 4
    R4_DS_BPERMUTE_B32   10, 18, 4
    R4_DS_BPERMUTE_B32   11, 19, 4
    R4_S_WAIT_DSCNT      0
    R4_V_PERM_B32        8,  R_VSRC(9),  R_VSRC(8),  R_VSRC(20)
    R4_V_PERM_B32        10, R_VSRC(11), R_VSRC(10), R_VSRC(20)
    R4_V_PERM_B32        8,  R_VSRC(10), R_VSRC(8),  66
    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .q_aq_sk
    R4_GLOBAL_STORE_B32  1, 8, 52, 0
.q_aq_sk:
    R4_S_MOV_B32         S_EXEC_LO, 25
.q_done:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

    ; ------------------------------------------------------------------------
    ; K / V HEAD DUAL KV WRITER (Plasm 16-tok FP8 + ATOM 256-tok T3b-i FP8)
    ; ------------------------------------------------------------------------
.do_k_head:
    R4_S_SUB_CO_U32      58, 26, R_IMM(32)          ; s58 = kv_h (0..3)
    R4_S_MOV_B32         59, R_IMM(0)               ; s59 = is_v = 0
    R4_S_MOV_B32         60, 36                     ; s[60:61] = k_pool
    R4_S_MOV_B32         61, 37
    R4_S_MOV_B32         62, 44                     ; s[62:63] = k_scale_pool
    R4_S_MOV_B32         63, 45
    R4_S_BRANCH          .do_kv_common

.do_v_head:
    R4_S_SUB_CO_U32      58, 26, R_IMM(36)          ; s58 = kv_h (0..3)
    R4_S_MOV_B32         59, R_IMM(1)               ; s59 = is_v = 1
    R4_S_MOV_B32         60, 38                     ; s[60:61] = v_pool
    R4_S_MOV_B32         61, 39
    R4_S_MOV_B32         62, 46                     ; s[62:63] = v_scale_pool
    R4_S_MOV_B32         63, 47

.do_kv_common:
    ; Issue Plasm 16-tok block_table lookup: phys16 = bt[req_slot * max_pages_req + (seq_pos >> 4)]
    R4_S_LSHR_B32        22, 56, R_IMM(4)           ; logical_page_16
    R4_S_MUL_I32         23, 57, 30                 ; req_slot * max_pages_req
    R4_S_ADD_CO_U32      23, 23, 22
    R4_S_LSHL_B32        23, 23, R_IMM(2)
    R4_S_ADD_CO_U32      42, 42, 23
    R4_S_ADD_CO_CI_U32   43, 43, R_IMM(0)
    R4_S_LOAD_B32        64, 42, 0                  ; s64 = phys16 (in flight)

    ; Overlap amax reduction on (v2, v3) while phys16 load is in flight!
    R4_S_MOV_B32_LIT     67, 0x7FFFFFFF             ; abs mask
    R4_S_MOV_B32_LIT     68, 0x43DC0000             ; 440.0f (safe OCP E4M3 max)
    R4_S_MOV_B32_LIT     69, 0x3B14F209             ; 1.0f / 440.0f
    R4_V_AND_B32_E32     6, 67, 2
    R4_V_AND_B32_E32     12, 67, 3
    R4_V_MAX_NUM_F32_E32 6, R_VSRC(6), 12
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x00B1
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x004E
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x0164
    G1250_V_MAX_NUM_F32_DPP 6, 6, 6, 0x0168
    R4_DS_BPERMUTE_B32   11, 23, 6

    R4_S_WAIT_KMCNT      0                          ; phys16 ready in s64
    R4_S_WAIT_DSCNT      0                          ; v11 ready

    R4_S_MOV_B32_LIT     22, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      64, 22
    R4_S_CBRANCH_SCC1    .after_plasm_kv

    ; 1. Exact Plasm per-(tok,head) OCP FP8 E4M3 KV + F32 scale store
    R4_V_MAX_NUM_F32_E32 4, R_VSRC(6), 11           ; v4 = amax across all 64 elems
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 4
    R4_V_MUL_F32_E32     5, 69, 4
    R4_V_MOV_B32_E32     6, R_F1
    R4_V_CNDMASK_B32_E32 5, R_VSRC(5), 6            ; v5 = scale
    R4_V_RCP_F32_E32     7, R_VSRC(4)
    R4_V_MUL_F32_E32     7, 68, 7
    R4_V_CNDMASK_B32_E32 7, R_VSRC(7), 6            ; v7 = inv_scale

    R4_V_MUL_F32_E32     12, R_VSRC(2), 7
    R4_V_MUL_F32_E32     13, R_VSRC(3), 7
    G1250_V_CVT_PK_FP8_F32_LO 4, 12, 13

    ; Canonical decode of just-packed Plasm FP8 * exact stored F32 scale into v[2:3]:
    ; guarantees 100% bit-identical ATOM KV bytes with k_v16_qkvg_rope_paged_kv_fp8_atom!
    G1250_V_CVT_PK_F32_FP8_LO 2, 4
    R4_V_MUL_F32_E32     2, R_VSRC(5), 2
    R4_V_MUL_F32_E32     3, R_VSRC(5), 3

    R4_DS_BPERMUTE_B32   8,  16, 4
    R4_DS_BPERMUTE_B32   9,  17, 4
    R4_DS_BPERMUTE_B32   10, 18, 4
    R4_DS_BPERMUTE_B32   11, 19, 4

    ; Store F32 scale at scale_pool[((phys16 * 4 + kv_h) * 16 + (seq_pos & 15)) * 4]
    R4_S_LSHL_B32        22, 64, R_IMM(2)           ; phys16 * 4 (n_kv = 4 in TP4)
    R4_S_ADD_CO_U32      22, 22, 58                 ; + kv_h
    R4_S_LSHL_B32        22, 22, R_IMM(4)           ; * 16
    R4_S_AND_B32         23, 56, R_IMM(15)          ; seq_pos & 15
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_LSHL_B32        22, 22, R_IMM(2)           ; * 4 B
    R4_S_ADD_CO_U32      62, 62, 22
    R4_S_ADD_CO_CI_U32   63, 63, R_IMM(0)

    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_sc_st
    R4_GLOBAL_STORE_B32  21, 5, 62, 0
.sk_sc_st:
    R4_S_MOV_B32         S_EXEC_LO, 25

    ; Store Plasm 16-tok FP8 KV at kv_pool[((phys16 * 16 + (seq_pos & 15)) * 4 + kv_h) * 64]
    R4_S_LSHL_B32        22, 64, R_IMM(4)           ; phys16 * 16
    R4_S_ADD_CO_U32      22, 22, 23                 ; + (seq_pos & 15)
    R4_S_LSHL_B32        22, 22, R_IMM(2)           ; * 4
    R4_S_ADD_CO_U32      22, 22, 58                 ; + kv_h
    R4_S_LSHL_B32        22, 22, R_IMM(6)           ; * 64 B
    R4_S_ADD_CO_U32      60, 60, 22
    R4_S_ADD_CO_CI_U32   61, 61, R_IMM(0)

    R4_S_WAIT_DSCNT      0
    R4_V_PERM_B32        8,  R_VSRC(9),  R_VSRC(8),  R_VSRC(20)
    R4_V_PERM_B32        10, R_VSRC(11), R_VSRC(10), R_VSRC(20)
    R4_V_PERM_B32        8,  R_VSRC(10), R_VSRC(8),  66

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .sk_kv_st
    R4_GLOBAL_STORE_B32  1, 8, 60, 0
.sk_kv_st:
    R4_S_MOV_B32         S_EXEC_LO, 25

.after_plasm_kv:
    ; 2. Optional ATOM 256-token T3b-i Preshuffled FP8 KV write (unit scale 1.0)
    ;    Requires atom_kv_layer_base != 0 && atom_bt_ptr != 0
    R4_S_OR_B32          22, 48, 49
    R4_S_CBRANCH_SCC0    .kv_done
    R4_S_OR_B32          22, 50, 51
    R4_S_CBRANCH_SCC0    .kv_done

    ; Lookup phys256 = atom_bt_ptr[req_slot * 4160 + (seq_pos >> 8)]
    R4_S_MOV_B32_LIT     22, 4160
    R4_S_MUL_I32         22, 57, 22                 ; req_slot * 4160
    R4_S_LSHR_B32        23, 56, R_IMM(8)           ; logical_page_256 = seq_pos >> 8
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_LSHL_B32        22, 22, R_IMM(2)           ; * 4 B
    R4_S_ADD_CO_U32      50, 50, 22
    R4_S_ADD_CO_CI_U32   51, 51, R_IMM(0)
    R4_S_LOAD_B32        64, 50, 0                  ; s64 = phys256
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32_LIT     22, 0xFFFFFFFF
    R4_S_CMP_EQ_U32      64, 22
    R4_S_CBRANCH_SCC1    .kv_done                   ; RADIX_NULL

    ; 64-bit page base: s[60:61] = atom_kv_layer_base + ((u64)phys256 << 17)
    R4_S_LSHL_B32        22, 64, R_IMM(17)          ; lo32
    R4_S_LSHR_B32        23, 64, R_IMM(15)          ; hi32
    R4_S_ADD_CO_U32      60, 48, 22
    R4_S_ADD_CO_CI_U32   61, 49, 23

    ; Add kv_h * 16384 + (j * 4096) where t = seq_pos & 255, j = t >> 6, tau = t & 63
    R4_S_MOV_B32_LIT     22, 255
    R4_S_AND_B32         64, 56, 22                 ; s64 = t = seq_pos & 255
    R4_S_LSHL_B32        22, 58, R_IMM(14)          ; kv_h * 16384
    R4_S_LSHR_B32        23, 64, R_IMM(6)           ; j = t >> 6 (0..3)
    R4_S_LSHL_B32        23, 23, R_IMM(12)          ; j * 4096
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_ADD_CO_U32      60, 60, 22
    R4_S_ADD_CO_CI_U32   61, 61, R_IMM(0)
    R4_S_AND_B32         64, 64, R_IMM(63)          ; s64 = tau = t & 63

    ; Unit-scale OCP FP8 E4M3FN pack from canonically-decoded v[2:3]
    G1250_V_CVT_PK_FP8_F32_LO 4, 2, 3

    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC0    .atom_v_write

    ; --- ATOM K T3b-i write:
    ;     k_off(t, d) = 4096*j + 1024*tt + 16*r + (d>>4)*256 + (d&15) ---
    R4_S_LSHR_B32        22, 64, R_IMM(4)           ; tt = tau >> 4 (0..3)
    R4_S_LSHL_B32        22, 22, R_IMM(10)          ; tt * 1024
    R4_S_AND_B32         23, 64, R_IMM(15)          ; r = tau & 15
    R4_S_LSHL_B32        23, 23, R_IMM(4)           ; r * 16
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_ADD_CO_U32      60, 60, 22
    R4_S_ADD_CO_CI_U32   61, 61, R_IMM(0)

    R4_DS_BPERMUTE_B32   8,  16, 4
    R4_DS_BPERMUTE_B32   9,  17, 4
    R4_DS_BPERMUTE_B32   10, 18, 4
    R4_DS_BPERMUTE_B32   11, 19, 4
    ; Per-lane K swizzle offset v24 = ((l >> 2) << 8) + ((l & 3) << 2)
    R4_V_LSHRREV_B32_E32 24, R_IMM(2), 0
    R4_V_LSHLREV_B32_E32 24, R_IMM(8), 24
    R4_V_AND_B32_E32     25, R_IMM(3), 0
    R4_V_LSHLREV_B32_E32 25, R_IMM(2), 25
    R4_V_ADD_NC_U32_E32  24, R_VSRC(24), 25
    R4_S_WAIT_DSCNT      0

    R4_V_PERM_B32        8,  R_VSRC(9),  R_VSRC(8),  R_VSRC(20)
    R4_V_PERM_B32        10, R_VSRC(11), R_VSRC(10), R_VSRC(20)
    R4_V_PERM_B32        8,  R_VSRC(10), R_VSRC(8),  66

    R4_V_CMP_GT_U32_E32  R_IMM(16), 0
    R4_S_AND_SAVEEXEC_B32 25, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .ak_sk
    R4_GLOBAL_STORE_B32  24, 8, 60, 0
.ak_sk:
    R4_S_MOV_B32         S_EXEC_LO, 25
    R4_S_BRANCH          .kv_done

.atom_v_write:
    ; --- ATOM V T3b-i write:
    ;     v_off(t, d) = 65536 + 4096*j + 512*c2 + 256*hv + 8*(ch&1) + kk
    ;                 + (d>>4)*1024 + (d&15)*16 ---
    R4_S_MOV_B32_LIT     22, 65536
    R4_S_LSHR_B32        23, 64, R_IMM(5)           ; c2 = tau >> 5 (0..1)
    R4_S_LSHL_B32        23, 23, R_IMM(9)           ; c2 * 512
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_LSHR_B32        23, 64, R_IMM(4)           ; ch = tau >> 4 (0..3)
    R4_S_AND_B32         23, 23, R_IMM(1)           ; ch & 1
    R4_S_LSHL_B32        23, 23, R_IMM(3)           ; * 8
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_AND_B32         23, 64, R_IMM(15)          ; tau & 15
    R4_S_LSHR_B32        23, 23, R_IMM(3)           ; hv = (tau & 15) >> 3 (0..1)
    R4_S_LSHL_B32        23, 23, R_IMM(8)           ; hv * 256
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_AND_B32         23, 64, R_IMM(7)           ; kk = tau & 7
    R4_S_ADD_CO_U32      22, 22, 23
    R4_S_ADD_CO_U32      60, 60, 22
    R4_S_ADD_CO_CI_U32   61, 61, R_IMM(0)

    ; Per-lane V swizzle offset: d0 = lane (0..31), d1 = lane + 32 (+2048)
    R4_V_LSHRREV_B32_E32 24, R_IMM(4), 0
    R4_V_LSHLREV_B32_E32 24, R_IMM(10), 24
    R4_V_AND_B32_E32     25, R_IMM(15), 0
    R4_V_LSHLREV_B32_E32 25, R_IMM(4), 25
    R4_V_ADD_NC_U32_E32  24, R_VSRC(24), 25
    R4_V_LSHRREV_B32_E32 5, R_IMM(8), 4             ; v5 lo8 = fp8(d = lane + 32)

    G1250_GLOBAL_STORE_B8 24, 4, 60, 0
    G1250_GLOBAL_STORE_B8 24, 5, 60, 2048

.kv_done:
    R4_S_WAIT_STORECNT   0
.exit:
    R4_S_ENDPGM
    times 64 dd 0xbf9f0000
d3_end:
