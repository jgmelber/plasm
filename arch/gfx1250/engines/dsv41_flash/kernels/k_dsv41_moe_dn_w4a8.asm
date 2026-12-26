; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/dsv41_flash/kernels/k_dsv41_moe_dn_w4a8.asm
; DeepSeek-V4.1-Flash TP4 Routed MoE Stage-2 (W4A8 Small-M, M <= 96):
;   Down Projection (MXFP8 MID x MXFP4 W2) + Deterministic / Atomic Accumulation
;
; Compile-time mode selector:
;   -DDSV41_DN_K640=0 (default): Unpadded K=576 (4 full K=128 tiles + 1 half K=64
;       tile with zeroed upper-half FP8/FP4 registers & neutral UE8M0=127 scales;
;       reads exact 288 B/row of w2_fp4 and 18 B/row of w2_scale -> saves 10% W2 BW!)
;   -DDSV41_DN_K640=1          : Padded K=640 (5 full K=128 tiles; reads 320 B/row
;       of w2_fp4 and 20 B/row of w2_scale; bit-identical 0.0 diff to K=576!)
;
; Micro-architecture (gfx1250 Wave32):
;   - 1 Wave32 per WG owns one (task_id, n_blk) = 16 tokens x 64 output cols
;     (2 passes x 32 cols = 4 x 16x16 WMMA output tiles).
;   - VGPR-resident MID (A): ALL 5 K-steps of active tokens' MXFP8 MID
;     (80 VGPRs + 5 scale VGPRs = 85 VGPRs) are loaded ONCE into VGPRs per WG
;     and reused across all 4 N-tiles with ZERO LDS or global reload!
;   - Non-temporal (th:TH_LOAD_NT) W2_fp4 & W2_scale streaming loads,
;     double-buffered across K-steps, V_PERM_B32(..., 0x03010200) applied ONCE.
;   - Supports 4 output modes via kernarg `out_mode`:
;       0 = deterministic per-pick F32 partial [M * top_k, H]
;       1 = deterministic per-pick BF16 partial [M * top_k, H]
;       2 = direct global_atomic_add_f32 (SCOPE_DEV) into [M, H]
;       3 = atomic_add_f32 + fused last-arriver Lamport AR push (E2-1 v3)
;
; Launch:
;   block_x = 32, grid_x = n_tasks * (H / 64) * 32
;   lds_bytes = 0, vgprs = 160 (10 x 16-VGPR granules), kernarg_size = 176
; ============================================================================

bits 64
%include "dsv41_w4a8_isa.inc"
%include "dsv41_moe_abi.inc"

%ifndef DSV41_DN_K640
%define DSV41_DN_K640   0
%endif

%ifndef DSV41_MOE_SHARED_FP8
%define DSV41_MOE_SHARED_FP8 0
%endif

%ifndef DSV41_MOE_PIPE
%define DSV41_MOE_PIPE 0
%endif

%ifndef DSV41_MOE_SH_FIRST
%define DSV41_MOE_SH_FIRST 0
%endif

%ifndef DSV41_MOE_DN_FAST
%define DSV41_MOE_DN_FAST 0
%endif

%ifndef DSV41_MOE_W2_TILE
%define DSV41_MOE_W2_TILE 0
%endif

%ifndef DSV41_MOE_DN_NOWB
%define DSV41_MOE_DN_NOWB 0
%endif

%if DSV41_MOE_SHARED_FP8 != 0 && DSV41_DN_K640 == 0
    %error "k_dsv41_moe_dn_w4a8.asm: DSV41_MOE_SHARED_FP8=1 requires DSV41_DN_K640=1"
%endif

%if DSV41_MOE_W2_TILE != 0 && DSV41_DN_K640 == 0
    %error "k_dsv41_moe_dn_w4a8.asm: DSV41_MOE_W2_TILE=1 requires DSV41_DN_K640=1"
%endif

%define DN_LDS_BYTES    0
%define DN_VGPR_COUNT   160                         ; v0..v159 (10 x 16-VGPR granules)

; ============================================================================
; Helper Macros for VGPR-Resident MID & Streaming NT W2_fp4
; ============================================================================

; Load full K=128 step `ks` of MID (FP8) into v[16 + 16*ks .. +15] and scale into v[8 + ks]
%macro DN_LOAD_MID_FULL 1 ; ks (0..4)
    %assign _va (16 + 16 * (%1))
    %assign _vs (8 + (%1))
    %assign _ko (128 * (%1))
    %assign _so (4 * (%1))
    R4_GLOBAL_LOAD_B128  (_va + 0),  3, 8,  (_ko + 0)   ; G0
    R4_GLOBAL_LOAD_B128  (_va + 4),  3, 8,  (_ko + 64)  ; G2
    R4_GLOBAL_LOAD_B128  (_va + 8),  3, 8,  (_ko + 32)  ; G1
    R4_GLOBAL_LOAD_B128  (_va + 12), 3, 8,  (_ko + 96)  ; G3
    R4_GLOBAL_LOAD_B32   _vs,        4, 10, _so         ; [s0, s1, s2, s3]
%endmacro

; Load half K=64 step (ks = 4, k = 512..575) of MID (unpadded K=576):
;   G0 (512..543) -> v[80..83], G2 -> 0 (v[84..87]),
;   G1 (544..575) -> v[88..91], G3 -> 0 (v[92..95]),
;   scale u16 [s0, s1] -> v12 (OR'd with 0x7F7F0000 after wait!).
%macro DN_LOAD_MID_HALF4 0
    R4_GLOBAL_LOAD_B128  80, 3, 8,  512             ; G0: k=512..543
    R4_GLOBAL_LOAD_B128  88, 3, 8,  544             ; G1: k=544..575
    R4_GLOBAL_LOAD_U16   12, 4, 10, 16              ; [s0, s1, 0, 0]
    %assign _z 0
    %rep 4
    R4_V_MOV_B32_E32     (84 + _z), R_IMM(0)        ; G2 = 0
    R4_V_MOV_B32_E32     (92 + _z), R_IMM(0)        ; G3 = 0
    %assign _z _z + 1
    %endrep
%endmacro

; Issue 6 NT loads for W2 sub0 + sub1 at full K-step `ks` into bank (%2=0 -> v96..111,v128..129; %2=1 -> v112..127,v130..131)
; When DSV41_MOE_W2_TILE=1, routed W2 uses 16xK128 tiles (1024 B data / 64 B scale per tile;
; two contiguous 512 B planes per tile, so second load is at _bo + 512).
%macro DN_LOAD_W2_FULL 2 ; ks (0..4), bank (0 or 1)
%if DSV41_MOE_W2_TILE != 0
    %assign _bo (1024 * (%1))
    %assign _bo2 (_bo + 512)
    %assign _so (64 * (%1))
%else
    %assign _bo (64 * (%1))
    %assign _bo2 (_bo + 16)
    %assign _so (4 * (%1))
%endif
    %if (%2) == 0
        %assign _b0 96
        %assign _b1 104
        %assign _sb0 128
        %assign _sb1 129
    %else
        %assign _b0 112
        %assign _b1 120
        %assign _sb0 130
        %assign _sb1 131
    %endif
    G1250_GLOBAL_LOAD_B128_NT (_b0 + 0), 5, 38, _bo
    G1250_GLOBAL_LOAD_B128_NT (_b0 + 4), 5, 38, _bo2
    G1250_GLOBAL_LOAD_B32_NT  _sb0,      6, 40, _so
    G1250_GLOBAL_LOAD_B128_NT (_b1 + 0), 5, 42, _bo
    G1250_GLOBAL_LOAD_B128_NT (_b1 + 4), 5, 42, _bo2
    G1250_GLOBAL_LOAD_B32_NT  _sb1,      6, 44, _so
%endmacro

; Issue NT loads for unpadded half K=64 step (ks = 4, bytes 256..287, scales 16..17) into bank 0:
;   - Zeroes v[96..111] first (so lh=1 holds exact 0s for G2/G3 -> zero contribution)
;   - Loads u16 scales [s0, s1] into v128, v129 (100% in-bounds of w2_s_row_bytes=18)
;   - Predicates FP4 loads on lane_half == 0 (100% in-bounds of w2_row_bytes=288)
%macro DN_LOAD_W2_HALF4 0
    %assign _z 96
    %rep 16
    R4_V_MOV_B32_E32     _z, R_IMM(0)
    %assign _z _z + 1
    %endrep
    R4_V_CMP_EQ_U32_E32       R_IMM(0), 2           ; vcc = (lane_half == 0)
    R4_S_AND_SAVEEXEC_B32     68, S_VCC_LO
    G1250_GLOBAL_LOAD_B128_NT 96,  5, 38, 256       ; lh=0: G0 (bytes 256..271)
    G1250_GLOBAL_LOAD_B128_NT 100, 5, 38, 272       ; lh=0: G1 (bytes 272..287)
    G1250_GLOBAL_LOAD_B128_NT 104, 5, 42, 256       ; lh=0: G0
    G1250_GLOBAL_LOAD_B128_NT 108, 5, 42, 272       ; lh=0: G1
    G1250_S_WAIT_XCNT         0                     ; VMEM WAR: EXEC/v5/s[38:45] consumed before restore
    R4_S_MOV_B32              S_EXEC_LO, 68
    G1250_GLOBAL_LOAD_U16_NT  128, 6, 40, 16        ; all 32 lanes read 2B scale under full EXEC
    G1250_GLOBAL_LOAD_U16_NT  129, 6, 44, 16
%endmacro

%if DSV41_MOE_SHARED_FP8 != 0
; ============================================================================
; E2-1 v4 (PL_FUSE_SHARED) FP8 x FP8 Shared-Expert DN Macros (K=640 padded)
;   - Raw row-major FP8 sh_w2 [5120, 640] in [G0, G2, G1, G3]
;   - Raw 32x32 UE8M0 sh_w2s [160, 20]: 1 scale row per 32-col pass (sub0 & sub1 share!)
;   - Reuses v[96..111] (sub0) and v[112..127] (sub1) -> 160 VGPRs UNCHANGED!
; ============================================================================
%macro DN_SH_LOAD_W2_S0 1 ; ks (0..4)
    %assign _ko (128 * (%1))
    G1250_GLOBAL_LOAD_B128_NT 96,  5, 38, (_ko + 0)
    G1250_GLOBAL_LOAD_B128_NT 100, 5, 38, (_ko + 64)
    G1250_GLOBAL_LOAD_B128_NT 104, 5, 38, (_ko + 32)
    G1250_GLOBAL_LOAD_B128_NT 108, 5, 38, (_ko + 96)
%endmacro

%macro DN_SH_LOAD_W2_S1 1 ; ks (0..4)
    %assign _ko (128 * (%1))
    G1250_GLOBAL_LOAD_B128_NT 112, 5, 42, (_ko + 0)
    G1250_GLOBAL_LOAD_B128_NT 116, 5, 42, (_ko + 64)
    G1250_GLOBAL_LOAD_B128_NT 120, 5, 42, (_ko + 32)
    G1250_GLOBAL_LOAD_B128_NT 124, 5, 42, (_ko + 96)
%endmacro

%macro DN_SH_LOAD_W2_STEP 1 ; ks (0..4)
    DN_SH_LOAD_W2_S0     %1
    DN_SH_LOAD_W2_S1     %1
%endmacro

%macro DN_SH_EXEC_K 3 ; ks (0..4), v_sb, load_next (0 or 1)
    %assign _va (16 + 16 * (%1))
    %assign _sa (8 + (%1))
    R4_S_WAIT_LOADCNT    4
    G1250_WMMA_F8F8_16x16x128 132, _va, 96,  132, _sa, (%2)
    R4_S_WAIT_LOADCNT    0
    G1250_WMMA_F8F8_16x16x128 140, _va, 112, 140, _sa, (%2)
%if (%3) != 0
    G1250_WMMA_WAIT_VALU_MIXED
    DN_SH_LOAD_W2_STEP   ((%1) + 1)
%endif
%endmacro

%if DSV41_MOE_DN_FAST != 0
%macro DN_SH_EXEC_K_FAST 3 ; ks (0..4), v_sb, load_next (0 or 1)
    %assign _va (16 + 16 * (%1))
    %assign _sa (8 + (%1))
    R4_S_WAIT_LOADCNT    4
    G1250_WMMA_F8F8_16x16x128 132, _va, 96,  132, _sa, (%2)
%if (%3) != 0
    G1250_WMMA_WAIT_VALU_MIXED
    DN_SH_LOAD_W2_S0     ((%1) + 1)
    R4_S_WAIT_LOADCNT    4
%else
    R4_S_WAIT_LOADCNT    0
%endif
    G1250_WMMA_F8F8_16x16x128 140, _va, 112, 140, _sa, (%2)
%if (%3) != 0
    G1250_WMMA_WAIT_VALU_MIXED
    DN_SH_LOAD_W2_S1     ((%1) + 1)
%endif
%endmacro
%endif
%endif ; DSV41_MOE_SHARED_FP8 != 0

; ============================================================================
; 256-Byte AMDHSA Kernel Descriptor
; ============================================================================
%if DSV41_MOE_SHARED_FP8 != 0
DSV41_GFX1250_KDESC DSV41_DN_SH_KERNARG_SIZE, DN_LDS_BYTES, DN_VGPR_COUNT, _dn_code_start, _dn_code_end
%else
DSV41_GFX1250_KDESC DSV41_DN_KERNARG_SIZE, DN_LDS_BYTES, DN_VGPR_COUNT, _dn_code_start, _dn_code_end
%endif

_dn_code_start:
    ; LLVM 24 gfx1250 HSA kernel entry sequence (dedicated scratch pair s[80:81])
    G1250_ENTRY_PREFETCH_SE 80

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid = task_id * n_nblks + n_blk

    ; Load base 96-byte Dsv41MoeDnArgs from s[0:1] (Mode 3 loads +0x60..+0xA7 on demand)
    R4_S_LOAD_B256       8,  0, 0x00                ; s[8:15]  = mid_fp8, mid_scale, w2_fp4, w2_scale
    R4_S_LOAD_B256       16, 0, 0x20                ; s[16:23] = task_list, out_ptr, n_tasks, H, I_local, mid_k_stride
    R4_S_LOAD_B128       24, 0, 0x40                ; s[24:27] = mid_s_stride, exp_w_stride, exp_s_stride, out_mode
    R4_S_LOAD_B128       28, 0, 0x50                ; s[28:31] = w2_row_bytes, w2_s_row_bytes, n_tasks_ptr (u64)
    G1250_S_WAIT_XCNT    0                          ; drain entry prefetch XCNT under SMEM latency
    R4_S_WAIT_KMCNT      0

    ; Zero-host-sync device n_tasks override: if n_tasks_ptr != 0, load *n_tasks_ptr (SCOPE_DEV)
    G1250_S_CMP_EQ_U64_ZERO 30
    R4_S_CBRANCH_SCC1    .ntasks_ready
    G1250_S_LOAD_B32_DEV 20, 30, 0x0                ; s20 = *n_tasks_ptr (device-coherent L2)
    R4_S_WAIT_KMCNT      0
.ntasks_ready:
    ; n_nblks = H >> 6 (80 for H = 5120)
    R4_S_LSHR_B32        32, 21, R_IMM(6)
    R4_S_CMP_EQ_U32      32, R_IMM(0)
    R4_S_CBRANCH_SCC1    .early_exit

    ; Decompose tgid -> (task_id = s30, n_blk = s31): fast reciprocal for n_nblks==80, fallback loop otherwise
    R4_S_MOV_B32_LIT     64, 80
    R4_S_CMP_EQ_U32      32, 64
    R4_S_CBRANCH_SCC0    .div_general
    R4_S_MOV_B32_LIT     64, 0xCCCCCCCD             ; ceil(2^35 / 10) -> (tgid >> 3) / 10
    R4_S_LSHR_B32        65, 2, R_IMM(3)
    G1250_S_MUL_HI_U32   30, 65, 64
    R4_S_LSHR_B32        30, 30, R_IMM(3)           ; s30 = tgid / 80
    R4_S_MUL_I32         64, 30, 32
    R4_S_SUB_CO_U32      31, 2, 64                  ; s31 = tgid % 80
    R4_S_BRANCH          .div_done
.div_general:
    R4_S_MOV_B32         30, R_IMM(0)
    R4_S_MOV_B32         31, 2
.div_lp:
    R4_S_CMP_LT_U32      31, 32
    R4_S_CBRANCH_SCC1    .div_done
    R4_S_SUB_CO_U32      31, 31, 32
    R4_S_ADD_CO_U32      30, 30, R_IMM(1)
    R4_S_BRANCH          .div_lp
.div_done:

    ; Router overflow sentinel (0xFFFFFFFF) or zero tasks:
    ;   - Modes 0..2: clean early exit before touching memory
    ;   - Mode 3: task_id==0 waves execute canonical-zero Lamport push + sticky error!
    R4_S_CMP_EQ_U32      20, R_NEG(1)
    R4_S_CBRANCH_SCC1    .ntasks_zero_or_ovf
    R4_S_CMP_EQ_U32      20, R_IMM(0)
    R4_S_CBRANCH_SCC1    .ntasks_zero_or_ovf

%if DSV41_MOE_SHARED_FP8 != 0
    ; Implicit shared chunks (E2-1 v4): load sh_M (+0xC0), n_sh = (sh_M + 15) >> 4
    R4_S_LOAD_B32        4, 0, DSV41_DN_SH_M        ; s4 = sh_M (0 = disabled, 1..96)
    R4_S_WAIT_KMCNT      0
    R4_S_ADD_CO_U32      5, 4, R_IMM(15)
    R4_S_LSHR_B32        5, 5, R_IMM(4)             ; s5 = n_sh = (sh_M + 15) >> 4
    R4_S_MOV_B32         6, 20                      ; s6 = n_tasks (routed count)
    R4_S_ADD_CO_U32      20, 20, 5                  ; s20 = total_tasks = n_tasks + n_sh (Mode 3 arrival!)
    R4_S_CMP_LT_U32      30, 20                     ; task_id < total_tasks?
    R4_S_CBRANCH_SCC0    .early_exit
    R4_S_MOV_B32         3, R_IMM(0)                ; s3 = 0 (routed)
%if DSV41_MOE_SH_FIRST != 0
    R4_S_CMP_LT_U32      30, 5                      ; task_id < n_sh?
    R4_S_CBRANCH_SCC1    .dn_sh_task_init           ; 0..n_sh-1 -> implicit shared FIRST!
    R4_S_SUB_CO_U32      30, 30, 5                  ; routed task_id = task_id - n_sh (0..n_tasks-1)
%else
    R4_S_CMP_LT_U32      30, 6                      ; task_id < n_tasks?
    R4_S_CBRANCH_SCC0    .dn_sh_task_init           ; n_tasks <= task_id < total_tasks -> implicit shared!
%endif
%else
    ; Bounds check task_id < n_tasks
    R4_S_CMP_LT_U32      30, 20
    R4_S_CBRANCH_SCC0    .early_exit
%endif

    ; Advance task_list ptr s[16:17] to &task_list[task_id] (stride = 208 B)
    R4_S_MOV_B32_LIT     64, DSV41_TASK_SIZE
    R4_S_MUL_I32         65, 30, 64
    G1250_S_MUL_HI_U32   66, 30, 64
    R4_S_ADD_CO_U32      16, 16, 65
    R4_S_ADD_CO_CI_U32   17, 17, 66

    ; Load task header into s[64:67] (expert_id, n_toks, slot_id, flags)
    R4_S_LOAD_B128       64, 16, DSV41_TASK_EXPERT_ID
    ; Load 16 output row indices into s[48:63]:
    ;   out_mode >= 2 (ATOMIC_F32 / ATOMIC_F32_PUSH) -> tok_indices; else -> pick_indices!
    R4_S_CMP_GE_U32      27, R_IMM(DSV41_MOE_DN_OUT_ATOMIC_F32)
    R4_S_CBRANCH_SCC1    .load_tok_ids
    G1250_S_LOAD_B512    48, 16, DSV41_TASK_PICK_INDICES
    R4_S_BRANCH          .hdr_wait
.load_tok_ids:
    G1250_S_LOAD_B512    48, 16, DSV41_TASK_TOK_INDICES
.hdr_wait:
    R4_S_WAIT_KMCNT      0

    R4_S_MOV_B32         33, 64                     ; s33 = expert_id
    R4_S_MOV_B32         34, 65                     ; s34 = n_toks (1..16)
    R4_S_MOV_B32         35, 66                     ; s35 = slot_id

    ; n_base = n_blk * 64 (computed before n_toks==0 check so Mode 3 .dn_done has n_base)
    R4_S_LSHL_B32        36, 31, R_IMM(6)
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .dn_done

.dn_stage_a:
    ; Lane decomposition: v1 = lane_row (0..15), v2 = lane_half (0..1)
    R4_V_AND_B32_E32     1, R_IMM(15), 0
    R4_V_LSHRREV_B32_E32 2, R_IMM(4), 0

    ; Advance mid_fp8 (s[8:9]) and mid_scale (s[10:11]) to slot_id row 0
    R4_S_LSHL_B32        64, 35, R_IMM(4)           ; slot_id * 16
    R4_S_MUL_I32         65, 64, 23                 ; (slot_id * 16) * mid_k_stride
    G1250_S_MUL_HI_U32   66, 64, 23
    R4_S_ADD_CO_U32      8,  8,  65
    R4_S_ADD_CO_CI_U32   9,  9,  66

    R4_S_MUL_I32         65, 64, 24                 ; (slot_id * 16) * mid_s_stride
    G1250_S_MUL_HI_U32   66, 64, 24
    R4_S_ADD_CO_U32      10, 10, 65
    R4_S_ADD_CO_CI_U32   11, 11, 66

    ; Clamped MID row index = min(lane_row, n_toks - 1) so inactive lanes never OOB
    R4_S_SUB_CO_U32      64, 34, R_IMM(1)
    R4_V_MOV_B32_E32     7, 64
    R4_V_CMP_LT_U32_E32  64, 1                      ; vcc = (n_toks - 1 < lane_row)
    R4_V_CNDMASK_B32_E32 7, R_VSRC(1), 7            ; v7 = min(lane_row, n_toks - 1)

    ; Per-lane MID offsets: v3 (data), v4 (scale)
    R4_V_LSHLREV_B32_E32 148, R_IMM(4), 2           ; lane_half * 16
    R4_V_MUL_LO_U32      3, R_VSRC(7), 23           ; row_clamped * mid_k_stride
    R4_V_ADD_NC_U32_E32  3, R_VSRC(3), 148
    R4_V_MUL_LO_U32      4, R_VSRC(7), 24           ; row_clamped * mid_s_stride

    ; Constants
    R4_S_MOV_B32_LIT     46, DSV41_WMMA_SCALE_PERM  ; 0x03010200
    R4_S_MOV_B32_LIT     47, 0x7F7F0000             ; neutral UE8M0 = 127 for K=576 upper half

    ; ========================================================================
    ; Stage A: Load ALL 5 K-Steps of MID (A) ONCE into VGPRs v[16..95] + v[8..12]
    ; ========================================================================
    DN_LOAD_MID_FULL     0
    DN_LOAD_MID_FULL     1
    DN_LOAD_MID_FULL     2
    DN_LOAD_MID_FULL     3
%if DSV41_DN_K640 != 0
    DN_LOAD_MID_FULL     4
%else
    DN_LOAD_MID_HALF4
%endif

%if DSV41_MOE_SHARED_FP8 != 0
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dn_sh_setup
%endif

    ; Compute W2 base pointers for (expert_id, n_base) while MID loads are in flight!
    ; w2_fp4 += expert_id * exp_w_stride + n_base * w2_row_bytes
    R4_S_MUL_I32         64, 33, 25
    G1250_S_MUL_HI_U32   65, 33, 25
    R4_S_MUL_I32         66, 36, 28
    R4_S_ADD_CO_U32      64, 64, 66
    R4_S_ADD_CO_CI_U32   65, 65, R_IMM(0)
    R4_S_ADD_CO_U32      12, 12, 64
    R4_S_ADD_CO_CI_U32   13, 13, 65

    ; w2_scale += expert_id * exp_s_stride + n_base * w2_s_row_bytes
    R4_S_MUL_I32         64, 33, 26
    G1250_S_MUL_HI_U32   65, 33, 26
    R4_S_MUL_I32         66, 36, 29
    R4_S_ADD_CO_U32      64, 64, 66
    R4_S_ADD_CO_CI_U32   65, 65, R_IMM(0)
    R4_S_ADD_CO_U32      14, 14, 64
    R4_S_ADD_CO_CI_U32   15, 15, 65

%if DSV41_MOE_W2_TILE != 0
    ; 16xK128 tiled routed W2 offsets: v5 = lane_id * 16, v6 = lane_row * 4
    ; (Each 16-row block occupies 5 * 1024 = 5120 B data == 16 * 320 B and
    ;  5 * 64 = 320 B scale == 16 * 20 B, so base/sub1/pass1 pointers are unchanged!)
    R4_V_LSHLREV_B32_E32 5, R_IMM(4), 0             ; lane_id * 16
    R4_V_LSHLREV_B32_E32 6, R_IMM(2), 1             ; lane_row * 4
%else
    ; Per-lane W2 offsets: v5 (data = lane_row * w2_row_bytes + lane_half * 32), v6 (scale)
    R4_V_LSHLREV_B32_E32 148, R_IMM(5), 2           ; lane_half * 32
    R4_V_MUL_LO_U32      5, R_VSRC(1), 28
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 148
    R4_V_MUL_LO_U32      6, R_VSRC(1), 29
%endif

.dn_mid_wait:
    ; Wait for ALL MID loads & apply V_PERM_B32(..., 0x03010200) ONCE on sA[0..4]!
    R4_S_WAIT_LOADCNT    0
%if DSV41_DN_K640 == 0
    R4_V_OR_B32_E32      12, 47, 12                 ; [s0, s1, 127, 127]
%endif
    R4_V_PERM_B32        8,  R_VSRC(8),  R_VSRC(8),  46
    R4_V_PERM_B32        9,  R_VSRC(9),  R_VSRC(9),  46
    R4_V_PERM_B32        10, R_VSRC(10), R_VSRC(10), 46
    R4_V_PERM_B32        11, R_VSRC(11), R_VSRC(11), 46
    R4_V_PERM_B32        12, R_VSRC(12), R_VSRC(12), 46

    ; ========================================================================
    ; Stage B: 2-Pass N-Loop (Pass 0: cols n_base+0..31, Pass 1: cols n_base+32..63)
    ; Reuses VGPR-resident MID v[16..95] + v[8..12] with ZERO reloads!
    ; ========================================================================
    R4_S_MOV_B32         37, R_IMM(0)               ; s37 = pass_idx (0, 1)
%if DSV41_MOE_SHARED_FP8 != 0
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .dn_sh_pass_init
%endif
    R4_S_LSHL_B32        70, 28, R_IMM(4)           ; s70 = 16 * w2_row_bytes
    R4_S_LSHL_B32        71, 29, R_IMM(4)           ; s71 = 16 * w2_s_row_bytes

.n_pass_lp:
    ; Set sub0 = current w2 ptrs (s[12:15]), sub1 = sub0 + 16 rows
    R4_S_MOV_B32         38, 12
    R4_S_MOV_B32         39, 13
    R4_S_MOV_B32         40, 14
    R4_S_MOV_B32         41, 15
    R4_S_ADD_CO_U32      42, 38, 70
    R4_S_ADD_CO_CI_U32   43, 39, R_IMM(0)
    R4_S_ADD_CO_U32      44, 40, 71
    R4_S_ADD_CO_CI_U32   45, 41, R_IMM(0)

    ; Prefetch K-steps 0 & 1 of W2 (12 NT loads in flight)
    DN_LOAD_W2_FULL      0, 0
    DN_LOAD_W2_FULL      1, 1

    ; Zero 16 F32 accumulators (Acc0 = v[132..139], Acc1 = v[140..147])
    %assign _r 132
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; --- K-step 0 (bank 0) ---
    R4_S_WAIT_LOADCNT    6                          ; ks=0 ready, ks=1 [6] in flight
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 16, 96,  132, 8, 128
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 16, 104, 140, 8, 129

%if DSV41_MOE_PIPE != 0 && DSV41_DN_K640 != 0 && DSV41_MOE_DN_FAST != 0
    ; 2-step-ahead overlapping W2 prefetch (keeps 12 loads in flight across ks=0..3!)
    G1250_WMMA_WAIT_VALU_MIXED                      ; 4 VALUs since WMMA(0, sub1) -> bank 0 WAR-free!
    DN_LOAD_W2_FULL      2, 0                       ; ks=1[6] + ks=2[6] = 12 in flight

    ; --- K-step 1 (bank 1) ---
    R4_S_WAIT_LOADCNT    6                          ; ks=1 ready, ks=2[6] in flight
    R4_V_PERM_B32        130, R_VSRC(130), R_VSRC(130), 46
    R4_V_PERM_B32        131, R_VSRC(131), R_VSRC(131), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 32, 112, 132, 9, 130
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 32, 120, 140, 9, 131
    G1250_WMMA_WAIT_VALU_MIXED                      ; bank 1 WAR-free!
    DN_LOAD_W2_FULL      3, 1                       ; ks=2[6] + ks=3[6] = 12 in flight

    ; --- K-step 2 (bank 0) ---
    R4_S_WAIT_LOADCNT    6                          ; ks=2 ready, ks=3[6] in flight
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 48, 96,  132, 10, 128
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 48, 104, 140, 10, 129
    G1250_WMMA_WAIT_VALU_MIXED                      ; bank 0 WAR-free!
    DN_LOAD_W2_FULL      4, 0                       ; ks=3[6] + ks=4[6] = 12 in flight

    ; --- K-step 3 (bank 1) ---
    R4_S_WAIT_LOADCNT    6                          ; ks=3 ready, ks=4[6] in flight
    R4_V_PERM_B32        130, R_VSRC(130), R_VSRC(130), 46
    R4_V_PERM_B32        131, R_VSRC(131), R_VSRC(131), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 64, 112, 132, 11, 130
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 64, 120, 140, 11, 131

    ; --- K-step 4 (bank 0) ---
    R4_S_WAIT_LOADCNT    0                          ; ks=4 ready
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 80, 96,  132, 12, 128
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 80, 104, 140, 12, 129
%elif DSV41_MOE_PIPE != 0 && DSV41_DN_K640 != 0
    ; --- K-step 1 (bank 1), overlaps DN_LOAD_W2_FULL 2, 0 with WMMA(1) ---
    R4_S_WAIT_LOADCNT    0                          ; ks=1 ready
    R4_V_PERM_B32        130, R_VSRC(130), R_VSRC(130), 46
    R4_V_PERM_B32        131, R_VSRC(131), R_VSRC(131), 46
    R4_V_NOP
    R4_V_NOP                                        ; 4 VALUs since WMMA(0, sub1) -> bank 0 WAR-free!
    DN_LOAD_W2_FULL      2, 0
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 32, 112, 132, 9, 130
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 32, 120, 140, 9, 131

    ; --- K-step 2 (bank 0), overlaps DN_LOAD_W2_FULL 3, 1 with WMMA(2) ---
    R4_S_WAIT_LOADCNT    0                          ; ks=2 ready
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
    R4_V_NOP
    R4_V_NOP                                        ; 4 VALUs since WMMA(1, sub1) -> bank 1 WAR-free!
    DN_LOAD_W2_FULL      3, 1
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 48, 96,  132, 10, 128
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 48, 104, 140, 10, 129

    ; --- K-step 3 (bank 1), overlaps DN_LOAD_W2_FULL 4, 0 with WMMA(3) ---
    R4_S_WAIT_LOADCNT    0                          ; ks=3 ready
    R4_V_PERM_B32        130, R_VSRC(130), R_VSRC(130), 46
    R4_V_PERM_B32        131, R_VSRC(131), R_VSRC(131), 46
    R4_V_NOP
    R4_V_NOP                                        ; 4 VALUs since WMMA(2, sub1) -> bank 0 WAR-free!
    DN_LOAD_W2_FULL      4, 0
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 64, 112, 132, 11, 130
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 64, 120, 140, 11, 131

    ; --- K-step 4 (bank 0) ---
    R4_S_WAIT_LOADCNT    0                          ; ks=4 ready
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 80, 96,  132, 12, 128
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 80, 104, 140, 12, 129
%else
    ; --- K-step 1 (bank 1) ---
    R4_S_WAIT_LOADCNT    0                          ; ks=1 ready
    R4_V_PERM_B32        130, R_VSRC(130), R_VSRC(130), 46
    R4_V_PERM_B32        131, R_VSRC(131), R_VSRC(131), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 32, 112, 132, 9, 130
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 32, 120, 140, 9, 131

    ; --- K-step 2 (bank 0; 4+ VALUs elapsed since ks=0 WMMAs!) ---
    DN_LOAD_W2_FULL      2, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 48, 96,  132, 10, 128
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 48, 104, 140, 10, 129

    ; --- K-step 3 (bank 1; 4+ VALUs elapsed since ks=1 WMMAs!) ---
    DN_LOAD_W2_FULL      3, 1
    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        130, R_VSRC(130), R_VSRC(130), 46
    R4_V_PERM_B32        131, R_VSRC(131), R_VSRC(131), 46
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 64, 112, 132, 11, 130
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 64, 120, 140, 11, 131

    ; --- K-step 4 (bank 0; 4+ VALUs elapsed since ks=2 WMMAs!) ---
%if DSV41_DN_K640 != 0
    DN_LOAD_W2_FULL      4, 0
    R4_S_WAIT_LOADCNT    0
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
%else
    DN_LOAD_W2_HALF4
    R4_S_WAIT_LOADCNT    0
    R4_V_OR_B32_E32      128, 47, 128               ; [s0, s1, 127, 127]
    R4_V_OR_B32_E32      129, 47, 129
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
%endif
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 132, 80, 96,  132, 12, 128
    G1250_V_WMMA_SCALE_F32_16X16X128_FP8_FP4 140, 80, 104, 140, 12, 129
%endif

    ; Category-0 WMMA -> VALU wait (4 v_nop) before epilogue reads Acc0/Acc1
    G1250_WMMA_WAIT_VALU_MIXED

.dn_epilogue:
    ; ========================================================================
    ; Stage C: Epilogue — Store 2 x (16x16) output tiles for current pass
    ;   out_mode == 0: deterministic F32 partial [pick * H + col]
    ;   out_mode == 1: deterministic BF16 partial [pick * H + col]
    ;   out_mode == 2: atomic F32 accumulate [tok * H + col]
    ; ========================================================================
    ; col_sub0 = n_base + pass_idx * 32 + lane_row
    R4_S_LSHL_B32        64, 37, R_IMM(5)           ; pass_idx * 32
    R4_S_ADD_CO_U32      64, 36, 64                 ; pass_col_base
    R4_V_ADD_NC_U32_E32  148, 64, 1                 ; v148 = col_sub0
    R4_V_ADD_NC_U32_E32  149, R_IMM(16), 148        ; v149 = col_sub1
    R4_V_LSHLREV_B32_E32 150, R_IMM(3), 2           ; v150 = tok0 = 8 * lane_half

    R4_S_CMP_EQ_U32      27, R_IMM(DSV41_MOE_DN_OUT_PICK_BF16)
    R4_S_CBRANCH_SCC1    .ep_bf16
    R4_S_CMP_GE_U32      27, R_IMM(DSV41_MOE_DN_OUT_ATOMIC_F32)
    R4_S_CBRANCH_SCC1    .ep_atomic_f32

    ; --- Mode 0: Deterministic per-pick F32 store ---
    %assign _i 0
    %rep 8
    R4_V_ADD_NC_U32_E32  151, R_IMM(_i), 150        ; tok = 8*lh + i
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2                ; vcc = (lh == 0)
    R4_V_MOV_B32_E32     152, (48 + _i)             ; pick[i]
    R4_V_CNDMASK_B32_E32 152, (56 + _i), 152        ; pick[8+i] if lh==1
    R4_V_CMP_GT_U32_E32  34, 151                    ; vcc = (n_toks > tok)
    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m0_skip_%[_i]
    R4_V_MUL_LO_U32      153, R_VSRC(152), 21       ; pick * H
    R4_V_ADD_NC_U32_E32  154, R_VSRC(153), 148      ; + col_sub0
    R4_V_LSHLREV_B32_E32 154, R_IMM(2), 154         ; * 4
    R4_V_ADD_NC_U32_E32  155, R_VSRC(153), 149      ; + col_sub1 (disjoint vaddr!)
    R4_V_LSHLREV_B32_E32 155, R_IMM(2), 155         ; * 4
    R4_GLOBAL_STORE_B32  154, (132 + _i), 18, 0
    R4_GLOBAL_STORE_B32  155, (140 + _i), 18, 0
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v154/v155/vdata/EXEC consumed
.m0_skip_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 68
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .pass_next

.ep_bf16:
    ; --- Mode 1: Deterministic per-pick BF16 RNE store ---
    R4_S_MOV_B32_LIT     69, DSV41_BF16_RND_BIAS    ; 0x00007FFF
    %assign _i 0
    %rep 8
    R4_V_ADD_NC_U32_E32  151, R_IMM(_i), 150
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_V_MOV_B32_E32     152, (48 + _i)
    R4_V_CNDMASK_B32_E32 152, (56 + _i), 152
    R4_V_CMP_GT_U32_E32  34, 151
    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m1_skip_%[_i]
    R4_V_MUL_LO_U32      153, R_VSRC(152), 21       ; pick * H
    ; Subtile 0 BF16 RNE
    R4_V_LSHRREV_B32_E32 155, R_IMM(16), (132 + _i)
    R4_V_AND_B32_E32     155, R_IMM(1), 155
    R4_V_ADD_NC_U32_E32  (132 + _i), 69, (132 + _i)
    R4_V_ADD_NC_U32_E32  (132 + _i), R_VSRC(155), (132 + _i)
    R4_V_LSHRREV_B32_E32 (132 + _i), R_IMM(16), (132 + _i)
    R4_V_ADD_NC_U32_E32  154, R_VSRC(153), 148
    R4_V_LSHLREV_B32_E32 154, R_IMM(1), 154         ; * 2
    ; Subtile 1 BF16 RNE (disjoint vaddr v156!)
    R4_V_LSHRREV_B32_E32 155, R_IMM(16), (140 + _i)
    R4_V_AND_B32_E32     155, R_IMM(1), 155
    R4_V_ADD_NC_U32_E32  (140 + _i), 69, (140 + _i)
    R4_V_ADD_NC_U32_E32  (140 + _i), R_VSRC(155), (140 + _i)
    R4_V_LSHRREV_B32_E32 (140 + _i), R_IMM(16), (140 + _i)
    R4_V_ADD_NC_U32_E32  156, R_VSRC(153), 149
    R4_V_LSHLREV_B32_E32 156, R_IMM(1), 156         ; * 2
    G1250_GLOBAL_STORE_B16 154, (132 + _i), 18, 0
    G1250_GLOBAL_STORE_B16 156, (140 + _i), 18, 0
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v154/v156/vdata/EXEC consumed
.m1_skip_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 68
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .pass_next

.ep_atomic_f32:
    ; --- Modes 2 & 3: Device-coherent Atomic F32 route-sum accumulation into [M, H] ---
    %assign _i 0
    %rep 8
%if DSV41_MOE_DN_FAST != 0 && _i > 0
    R4_S_CMP_LT_U32      R_IMM(_i), 34              ; _i < n_toks?
    R4_S_CBRANCH_SCC0    .pass_next                 ; n_toks <= _i -> all remaining rows inactive!
%endif
    R4_V_ADD_NC_U32_E32  151, R_IMM(_i), 150
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 2
    R4_V_MOV_B32_E32     152, (48 + _i)             ; tok_indices[i]
    R4_V_CNDMASK_B32_E32 152, (56 + _i), 152
    R4_V_CMP_GT_U32_E32  34, 151
    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .m2_skip_%[_i]
    R4_V_MUL_LO_U32      153, R_VSRC(152), 21       ; tok_idx * H
    R4_V_ADD_NC_U32_E32  154, R_VSRC(153), 148
    R4_V_LSHLREV_B32_E32 154, R_IMM(2), 154
    R4_V_ADD_NC_U32_E32  155, R_VSRC(153), 149      ; disjoint vaddr!
    R4_V_LSHLREV_B32_E32 155, R_IMM(2), 155
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV 154, (132 + _i), 18, 0
    G1250_GLOBAL_ATOMIC_ADD_F32_DEV 155, (140 + _i), 18, 0
    G1250_S_WAIT_XCNT    0                          ; VMEM WAR: v154/v155/vdata/EXEC consumed
.m2_skip_%[_i]:
    R4_S_MOV_B32         S_EXEC_LO, 68
    %assign _i _i + 1
    %endrep

.pass_next:
    ; Advance W2 base pointers by 32 rows (2 * 16 rows) for Pass 1
    R4_S_ADD_CO_U32      37, 37, R_IMM(1)
    R4_S_CMP_LT_U32      37, R_IMM(2)
    R4_S_CBRANCH_SCC0    .dn_done
    R4_S_LSHL_B32        64, 70, R_IMM(1)           ; 32 * w2_row_bytes
    R4_S_ADD_CO_U32      12, 12, 64
    R4_S_ADD_CO_CI_U32   13, 13, R_IMM(0)
    R4_S_LSHL_B32        65, 71, R_IMM(1)           ; 32 * w2_s_row_bytes (or 20 B for shared!)
    R4_S_ADD_CO_U32      14, 14, 65
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)
%if DSV41_MOE_SHARED_FP8 != 0
    R4_S_CMP_EQ_U32      3, R_IMM(0)
    R4_S_CBRANCH_SCC0    .sh_n_pass_lp
%endif
    R4_S_BRANCH          .n_pass_lp

.dn_done:
    R4_S_WAIT_STORECNT   0
    R4_S_CMP_EQ_U32      27, R_IMM(DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH)
    R4_S_CBRANCH_SCC1    .ep_mode3_push
.early_exit:
    G1250_S_SENDMSG_DEALLOC_VGPRS
    R4_S_ENDPGM

; ============================================================================
; Stage D (Mode 3 ONLY): Silicon-Safe gfx1250 Last-Arriver Fused Lamport AR Push
;   - 1 Wave32 owns 64 cols (n_base .. n_base+63); each lane owns 2 cols (c, c+1)
;   - Live inputs: s[0:1]=kernarg, s[18:19]=out_f32, s20=n_tasks, s21=H,
;                  s31=n_tile, s36=n_base, v0=lane (0..31)
; ============================================================================
.ep_mode3_push:
    ; Load Mode 3 kernargs (+0x60..+0xA7) while flushing atomic_f32 stores
    R4_S_LOAD_B256       40, 0, DSV41_DN_PUSH_ADD2_PTR  ; s[40:47] = add2, counters, err, dst[0]
    R4_S_LOAD_B256       48, 0, DSV41_DN_PUSH_DST1      ; s[48:55] = dst[1], dst[2], dst[3], n_dst, flags
    R4_S_LOAD_B64        56, 0, DSV41_DN_PUSH_M         ; s[56:57] = push_M, push_dst_ld

    ; Release before arrival counter: global_wb scope:SCOPE_DEV + wait storecnt/xcnt
%if DSV41_MOE_DN_NOWB == 0
    G1250_GLOBAL_WB_DEV
%endif
    R4_S_WAIT_KMCNT      0
    R4_S_WAIT_STORECNT   0
    G1250_S_WAIT_XCNT    0

    ; Per-n_tile atomic arrival from lane 0 (Wave32 = 1 WG, no WG barrier needed)
    R4_S_LSHL_B32        58, 31, R_IMM(2)               ; s58 = n_tile * 4
    R4_V_MOV_B32_E32     10, 58                         ; v10 = counter byte offset
    R4_V_MOV_B32_E32     11, R_IMM(1)                   ; v11 = 1
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                    ; vcc = (lane == 0)
    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO
    G1250_GLOBAL_ATOMIC_ADD_U32_RTN_DEV 12, 10, 11, 42, 0
    R4_S_WAIT_LOADCNT    0
    G1250_S_WAIT_XCNT    0                              ; VMEM WAR: v10/v11/s[42:43]/EXEC consumed
    R4_V_READFIRSTLANE_B32 59, 12                       ; s59 = old counter value
    R4_S_MOV_B32         S_EXEC_LO, 68

    ; Only the last arriver (s_old == n_tasks - 1) resets counter and pushes
    R4_S_SUB_CO_U32      60, 20, R_IMM(1)               ; s60 = n_tasks - 1
    R4_S_CMP_EQ_U32      59, 60
    R4_S_CBRANCH_SCC0    .early_exit

    ; Last arriver: self-reset counters[n_tile] = 0 (SCOPE_DEV)
    R4_V_MOV_B32_E32     11, R_IMM(0)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                    ; vcc = (lane == 0)
    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO
    G1250_GLOBAL_STORE_B32_DEV 10, 11, 42, 0
    G1250_S_WAIT_XCNT    0                              ; VMEM WAR: v10/v11/s[42:43]/EXEC consumed
    R4_S_MOV_B32         S_EXEC_LO, 68

    ; Acquire: invalidate L1 before reading cross-WG out_f32 & add2_f32
    G1250_GLOBAL_INV_DEV
    R4_S_WAIT_LOADCNT    0

    ; Early out if push_M == 0
    R4_S_CMP_EQ_U32      56, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_finish

    ; Resolve dst_ld (0 -> H) and row strides in bytes
    R4_S_CMP_EQ_U32      57, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m3_dst_ld_ok
    R4_S_MOV_B32         57, 21                         ; dst_ld = H
.m3_dst_ld_ok:
    R4_S_LSHL_B32        60, 21, R_IMM(2)               ; s60 = H * 4 (F32 row stride)
    R4_S_LSHL_B32        61, 57, R_IMM(1)               ; s61 = dst_ld * 2 (BF16 row stride)
    R4_S_MOV_B32_LIT     62, DSV41_BF16_RND_BIAS        ; s62 = 0x00007FFF
    R4_S_MOV_B32_LIT     63, 0x00008000                 ; s63 = BF16 -0.0 marker

    ; s64 = (push_add2_ptr != 0), s65 = (push_flags & ZERO_AFTER)
    R4_S_MOV_B32         64, R_IMM(0)
    G1250_S_CMP_EQ_U64_ZERO 40
    R4_S_CBRANCH_SCC1    .m3_has_add2_done
    R4_S_MOV_B32         64, R_IMM(1)
.m3_has_add2_done:
    R4_S_AND_B32         65, 55, R_IMM(DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER)

    ; Zero pair v[24:25] = 0 for canonical zero & ZERO_AFTER stores
    R4_V_MOV_B32_E32     24, R_IMM(0)
    R4_V_MOV_B32_E32     25, R_IMM(0)

; Helper macro for Mode 3 batched BF16 RNE + canonicalize -0.0 (0x8000) -> +0.0 (0x0000)
;   Inputs : %1 = v_lo (F32 col c), %2 = v_hi (F32 col c+1), v24 = 0,
;            s62 = DSV41_BF16_RND_BIAS (0x00007FFF), s63 = 0x00008000
;   Scratch: v88, clobbers %1 and %2
;   Output : %3 = c0 | (c1 << 16)
%macro M3_CVT_PACK_ROW 3 ; v_lo, v_hi, v_pk
    R4_V_LSHRREV_B32_E32 88, R_IMM(16), %1
    R4_V_AND_B32_E32     88, R_IMM(1), 88
    R4_V_ADD_NC_U32_E32  %1, 62, %1
    R4_V_ADD_NC_U32_E32  %1, R_VSRC(88), %1
    R4_V_LSHRREV_B32_E32 %1, R_IMM(16), %1
    R4_V_CMP_EQ_U32_E32  63, %1
    R4_V_CNDMASK_B32_E32 %1, R_VSRC(%1), 24             ; c0 = (h0 == 0x8000) ? 0 : h0

    R4_V_LSHRREV_B32_E32 88, R_IMM(16), %2
    R4_V_AND_B32_E32     88, R_IMM(1), 88
    R4_V_ADD_NC_U32_E32  %2, 62, %2
    R4_V_ADD_NC_U32_E32  %2, R_VSRC(88), %2
    R4_V_LSHRREV_B32_E32 %2, R_IMM(16), %2
    R4_V_CMP_EQ_U32_E32  63, %2
    R4_V_CNDMASK_B32_E32 %2, R_VSRC(%2), 24             ; c1 = (h1 == 0x8000) ? 0 : h1

    R4_V_LSHLREV_B32_E32 %2, R_IMM(16), %2
    R4_V_OR_B32_E32      %3, R_VSRC(%1), %2             ; v_pk = c0 | (c1 << 16)
%endmacro

    ; Per-lane byte offsets for rows 0..7:
    ;   v[30..37] (src F32 pair) = (n_base + 2*lane) * 4 + k * (H * 4)
    ;   v[38..45] (dst BF16 dw)  = (n_base + 2*lane) * 2 + k * (dst_ld * 2)
    ;   v[48..63] = out_f32[0..7] pairs, v[64..79] = add2_f32[0..7] pairs
    ;   v[80..87] = packed canonical BF16[0..7], v88 = RNE scratch (max VGPR = v88 <= 159)
    R4_S_LSHL_B32        66, 36, R_IMM(2)
    R4_V_LSHLREV_B32_E32 30, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  30, 66, 30
    R4_S_LSHL_B32        66, 36, R_IMM(1)
    R4_V_LSHLREV_B32_E32 38, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  38, 66, 38

    %assign _k 1
    %rep 7
    R4_V_ADD_NC_U32_E32  (30 + _k), 60, (29 + _k)
    R4_V_ADD_NC_U32_E32  (38 + _k), 61, (37 + _k)
    %assign _k _k + 1
    %endrep

    R4_S_LSHL_B32        67, 60, R_IMM(3)               ; s67 = 8 * H * 4
    R4_S_LSHL_B32        68, 61, R_IMM(3)               ; s68 = 8 * dst_ld * 2
    R4_S_MOV_B32         66, 56                         ; s66 = rem = push_M (>= 1)
    R4_S_CMP_LT_U32      66, R_IMM(8)
    R4_S_CBRANCH_SCC1    .m3_tail                       ; 1 <= rem <= 7 -> single batched tail!

    ; --- Pipelined 8-row batch loop (1 loadcnt wait + 1 xcnt wait per 8 rows) ---
.m3_batch8_lp:
    %assign _k 0
    %rep 8
    R4_GLOBAL_LOAD_B64   (48 + 2 * _k), (30 + _k), 18, 0 ; out_f32[m+_k, c..c+1]
    %assign _k _k + 1
    %endrep
    R4_S_CMP_EQ_U32      64, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_b8_no_add2
    %assign _k 0
    %rep 8
    R4_GLOBAL_LOAD_B64   (64 + 2 * _k), (30 + _k), 40, 0 ; add2_f32[m+_k, c..c+1]
    %assign _k _k + 1
    %endrep
    R4_S_WAIT_LOADCNT    0
    %assign _k 0
    %rep 8
    R4_V_ADD_F32_E32     (48 + 2 * _k), R_VSRC(48 + 2 * _k), (64 + 2 * _k)
    R4_V_ADD_F32_E32     (49 + 2 * _k), R_VSRC(49 + 2 * _k), (65 + 2 * _k)
    %assign _k _k + 1
    %endrep
    R4_S_BRANCH          .m3_b8_have_vals
.m3_b8_no_add2:
    R4_S_WAIT_LOADCNT    0
.m3_b8_have_vals:
    ; Exact BF16 RNE + canonicalize -0.0 -> +0.0 across all 8 rows
    %assign _k 0
    %rep 8
    M3_CVT_PACK_ROW      (48 + 2 * _k), (49 + 2 * _k), (80 + _k)
    %assign _k _k + 1
    %endrep

    ; System-scope Lamport inbox stores: all 8 rows per dst in flight concurrently
    %assign _d 0
    %rep 4
    R4_S_CMP_LT_U32      54, R_IMM(_d + 1)
    R4_S_CBRANCH_SCC1    .m3_b8_dst_done
    %assign _k 0
    %rep 8
    G1250_GLOBAL_STORE_B32_SYS (38 + _k), (80 + _k), (46 + 2 * _d), 0
    %assign _k _k + 1
    %endrep
    %assign _d _d + 1
    %endrep
.m3_b8_dst_done:
    ; Optional ZERO_AFTER: clear all 8 rows of out_f32 and non-null add2_f32
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_b8_zero_done
    %assign _k 0
    %rep 8
    G1250_GLOBAL_STORE_B64 (30 + _k), 24, 18, 0
    %assign _k _k + 1
    %endrep
    R4_S_CMP_EQ_U32      64, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_b8_zero_done
    %assign _k 0
    %rep 8
    G1250_GLOBAL_STORE_B64 (30 + _k), 24, 40, 0
    %assign _k _k + 1
    %endrep
.m3_b8_zero_done:
    R4_S_SUB_CO_U32      66, 66, R_IMM(8)               ; rem -= 8
    R4_S_CMP_EQ_U32      66, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_finish
    G1250_S_WAIT_XCNT    0                              ; VMEM WAR: v30..45, v80..87, v24..25 consumed
    %assign _k 0
    %rep 8
    R4_V_ADD_NC_U32_E32  (30 + _k), 67, (30 + _k)       ; v_src[_k] += 8 * H * 4
    R4_V_ADD_NC_U32_E32  (38 + _k), 68, (38 + _k)       ; v_dst[_k] += 8 * dst_ld * 2
    %assign _k _k + 1
    %endrep
    R4_S_CMP_LT_U32      66, R_IMM(8)
    R4_S_CBRANCH_SCC0    .m3_batch8_lp                  ; rem >= 8 -> next 8-row batch

    ; --- Single batched tail for 1 <= rem <= 7 (e.g. M=5, M=6 in ONE round-trip!) ---
.m3_tail:
    R4_GLOBAL_LOAD_B64   48, 30, 18, 0                  ; row 0 (rem >= 1)
    %assign _k 1
    %rep 6
    R4_S_CMP_LT_U32      66, R_IMM(_k + 1)
    R4_S_CBRANCH_SCC1    .m3_t_ld_out_done
    R4_GLOBAL_LOAD_B64   (48 + 2 * _k), (30 + _k), 18, 0
    %assign _k _k + 1
    %endrep
.m3_t_ld_out_done:
    R4_S_CMP_EQ_U32      64, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_t_no_add2
    R4_GLOBAL_LOAD_B64   64, 30, 40, 0                  ; row 0 add2
    %assign _k 1
    %rep 6
    R4_S_CMP_LT_U32      66, R_IMM(_k + 1)
    R4_S_CBRANCH_SCC1    .m3_t_ld_add2_done
    R4_GLOBAL_LOAD_B64   (64 + 2 * _k), (30 + _k), 40, 0
    %assign _k _k + 1
    %endrep
.m3_t_ld_add2_done:
    R4_S_WAIT_LOADCNT    0
    R4_V_ADD_F32_E32     48, R_VSRC(48), 64
    R4_V_ADD_F32_E32     49, R_VSRC(49), 65
    %assign _k 1
    %rep 6
    R4_S_CMP_LT_U32      66, R_IMM(_k + 1)
    R4_S_CBRANCH_SCC1    .m3_t_have_vals
    R4_V_ADD_F32_E32     (48 + 2 * _k), R_VSRC(48 + 2 * _k), (64 + 2 * _k)
    R4_V_ADD_F32_E32     (49 + 2 * _k), R_VSRC(49 + 2 * _k), (65 + 2 * _k)
    %assign _k _k + 1
    %endrep
    R4_S_BRANCH          .m3_t_have_vals
.m3_t_no_add2:
    R4_S_WAIT_LOADCNT    0
.m3_t_have_vals:
    M3_CVT_PACK_ROW      48, 49, 80
    %assign _k 1
    %rep 6
    R4_S_CMP_LT_U32      66, R_IMM(_k + 1)
    R4_S_CBRANCH_SCC1    .m3_t_cvt_done
    M3_CVT_PACK_ROW      (48 + 2 * _k), (49 + 2 * _k), (80 + _k)
    %assign _k _k + 1
    %endrep
.m3_t_cvt_done:
    %assign _d 0
    %rep 4
    R4_S_CMP_LT_U32      54, R_IMM(_d + 1)
    R4_S_CBRANCH_SCC1    .m3_t_dst_done
    G1250_GLOBAL_STORE_B32_SYS 38, 80, (46 + 2 * _d), 0
    %assign _k 1
    %rep 6
    R4_S_CMP_LT_U32      66, R_IMM(_k + 1)
    R4_S_CBRANCH_SCC1    .m3_t_dst_%[_d]_done
    G1250_GLOBAL_STORE_B32_SYS (38 + _k), (80 + _k), (46 + 2 * _d), 0
    %assign _k _k + 1
    %endrep
.m3_t_dst_%[_d]_done:
    %assign _d _d + 1
    %endrep
.m3_t_dst_done:
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_finish
    G1250_GLOBAL_STORE_B64 30, 24, 18, 0
    %assign _k 1
    %rep 6
    R4_S_CMP_LT_U32      66, R_IMM(_k + 1)
    R4_S_CBRANCH_SCC1    .m3_t_zout_done
    G1250_GLOBAL_STORE_B64 (30 + _k), 24, 18, 0
    %assign _k _k + 1
    %endrep
.m3_t_zout_done:
    R4_S_CMP_EQ_U32      64, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_finish
    G1250_GLOBAL_STORE_B64 30, 24, 40, 0
    %assign _k 1
    %rep 6
    R4_S_CMP_LT_U32      66, R_IMM(_k + 1)
    R4_S_CBRANCH_SCC1    .m3_finish
    G1250_GLOBAL_STORE_B64 (30 + _k), 24, 40, 0
    %assign _k _k + 1
    %endrep

.m3_finish:
    R4_S_WAIT_STORECNT   0
    G1250_S_WAIT_XCNT    0
    R4_S_BRANCH          .early_exit

; ============================================================================
; Mode 3 Router Overflow / Zero-Task Error-Guard Path (n_tasks == 0 || 0xFFFFFFFF)
;   - Modes 0..2 exit cleanly without touching memory
;   - Mode 3: only task_id == 0 (1 wave per n_tile) writes *push_err_ptr = 1
;     (n_tile == 0, lane == 0, SCOPE_SYS), pushes canonical 0x00000000 to all
;     push_dst[0..push_n_dst-1] (SCOPE_SYS), and zeroes out_f32/add2 if ZERO_AFTER.
; ============================================================================
.ntasks_zero_or_ovf:
    R4_S_CMP_EQ_U32      27, R_IMM(DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH)
    R4_S_CBRANCH_SCC0    .early_exit
    R4_S_CMP_EQ_U32      30, R_IMM(0)                   ; only task_id == 0 proceeds
    R4_S_CBRANCH_SCC0    .early_exit

    ; n_base = n_tile * 64
    R4_S_LSHL_B32        36, 31, R_IMM(6)

    ; Load Mode 3 kernargs (+0x60..+0xA7)
    R4_S_LOAD_B256       40, 0, DSV41_DN_PUSH_ADD2_PTR
    R4_S_LOAD_B256       48, 0, DSV41_DN_PUSH_DST1
    R4_S_LOAD_B64        56, 0, DSV41_DN_PUSH_M
    R4_S_WAIT_KMCNT      0

    ; Sticky error write: if push_err_ptr != 0 && n_tile == 0 && lane == 0 -> *err = 1 (SCOPE_SYS)
    G1250_S_CMP_EQ_U64_ZERO 44
    R4_S_CBRANCH_SCC1    .m3_ovf_err_done
    R4_S_CMP_EQ_U32      31, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m3_ovf_err_done
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_V_MOV_B32_E32     11, R_IMM(1)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 0                    ; vcc = (lane == 0)
    R4_S_AND_SAVEEXEC_B32 68, S_VCC_LO
    G1250_GLOBAL_STORE_B32_SYS 10, 11, 44, 0
    G1250_S_WAIT_XCNT    0                              ; VMEM WAR: v10/v11/s[44:45]/EXEC consumed
    R4_S_MOV_B32         S_EXEC_LO, 68
.m3_ovf_err_done:
    R4_S_CMP_EQ_U32      56, R_IMM(0)                   ; push_M == 0?
    R4_S_CBRANCH_SCC1    .m3_finish

    R4_S_CMP_EQ_U32      57, R_IMM(0)
    R4_S_CBRANCH_SCC0    .m3_ovf_dst_ld_ok
    R4_S_MOV_B32         57, 21                         ; dst_ld = H
.m3_ovf_dst_ld_ok:
    R4_S_LSHL_B32        60, 21, R_IMM(2)               ; H * 4
    R4_S_LSHL_B32        61, 57, R_IMM(1)               ; dst_ld * 2
    R4_S_MOV_B32         64, R_IMM(0)
    G1250_S_CMP_EQ_U64_ZERO 40
    R4_S_CBRANCH_SCC1    .m3_ovf_add2_done
    R4_S_MOV_B32         64, R_IMM(1)
.m3_ovf_add2_done:
    R4_S_AND_B32         65, 55, R_IMM(DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER)

    R4_V_MOV_B32_E32     24, R_IMM(0)                   ; canonical +0.0 BF16 pair = 0x00000000
    R4_V_MOV_B32_E32     25, R_IMM(0)

    R4_S_LSHL_B32        66, 36, R_IMM(2)
    R4_V_LSHLREV_B32_E32 14, R_IMM(3), 0
    R4_V_ADD_NC_U32_E32  14, 66, 14
    R4_S_LSHL_B32        66, 36, R_IMM(1)
    R4_V_LSHLREV_B32_E32 15, R_IMM(2), 0
    R4_V_ADD_NC_U32_E32  15, 66, 15

    R4_S_MOV_B32         66, R_IMM(0)                   ; s66 = m = 0
.m3_ovf_lp:
    R4_S_CMP_LT_U32      54, R_IMM(1)
    R4_S_CBRANCH_SCC1    .m3_ovf_dst_done
    G1250_GLOBAL_STORE_B32_SYS 15, 24, 46, 0            ; push_dst[0] = 0x00000000
    R4_S_CMP_LT_U32      54, R_IMM(2)
    R4_S_CBRANCH_SCC1    .m3_ovf_dst_done
    G1250_GLOBAL_STORE_B32_SYS 15, 24, 48, 0            ; push_dst[1] = 0x00000000
    R4_S_CMP_LT_U32      54, R_IMM(3)
    R4_S_CBRANCH_SCC1    .m3_ovf_dst_done
    G1250_GLOBAL_STORE_B32_SYS 15, 24, 50, 0            ; push_dst[2] = 0x00000000
    R4_S_CMP_LT_U32      54, R_IMM(4)
    R4_S_CBRANCH_SCC1    .m3_ovf_dst_done
    G1250_GLOBAL_STORE_B32_SYS 15, 24, 52, 0            ; push_dst[3] = 0x00000000
.m3_ovf_dst_done:
    R4_S_CMP_EQ_U32      65, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_ovf_zero_done
    G1250_GLOBAL_STORE_B64 14, 24, 18, 0                ; zero out_f32
    R4_S_CMP_EQ_U32      64, R_IMM(0)
    R4_S_CBRANCH_SCC1    .m3_ovf_zero_done
    G1250_GLOBAL_STORE_B64 14, 24, 40, 0                ; zero add2_f32
.m3_ovf_zero_done:
    G1250_S_WAIT_XCNT    0                              ; VMEM WAR: v14/v15/v[24:25] consumed
    R4_V_ADD_NC_U32_E32  14, 60, 14
    R4_V_ADD_NC_U32_E32  15, 61, 15
    R4_S_ADD_CO_U32      66, 66, R_IMM(1)
    R4_S_CMP_LT_U32      66, 56
    R4_S_CBRANCH_SCC1    .m3_ovf_lp
    R4_S_BRANCH          .m3_finish

%if DSV41_MOE_SHARED_FP8 != 0
; ============================================================================
; E2-1 v4 (PL_FUSE_SHARED) FP8 x FP8 Shared-Expert DN Path (K=640 padded)
;   ZERO read of tasks[]! Reuses Stage A MID, Stage C epilogue & Stage D Mode 3!
; ============================================================================
.dn_sh_task_init:
    R4_S_MOV_B32         3, R_IMM(1)                ; s3 = 1 (implicit shared FP8)
%if DSV41_MOE_SH_FIRST != 0
    R4_S_MOV_B32         64, 30                     ; c = task_id (0..n_sh-1)
    R4_S_LSHL_B32        65, 64, R_IMM(4)           ; s65 = tok_base = c * 16
    R4_S_SUB_CO_U32      34, 4, 65                  ; rem = sh_M - tok_base
    R4_S_CMP_LT_U32      34, R_IMM(16)
    G1250_S_CSELECT_B32  34, 34, R_IMM(16)          ; s34 = n_toks = min(16, rem)
    R4_S_ADD_CO_U32      35, 6, 30                  ; s35 = slot_id = n_tasks + c (matches GU_SH!)
%else
    R4_S_SUB_CO_U32      64, 30, 6                  ; c = task_id - n_tasks
    R4_S_LSHL_B32        65, 64, R_IMM(4)           ; s65 = tok_base = c * 16
    R4_S_SUB_CO_U32      34, 4, 65                  ; rem = sh_M - tok_base
    R4_S_CMP_LT_U32      34, R_IMM(16)
    G1250_S_CSELECT_B32  34, 34, R_IMM(16)          ; s34 = n_toks = min(16, rem)
    R4_S_MOV_B32         35, 30                     ; s35 = slot_id = task_id
%endif
    R4_S_LSHL_B32        36, 31, R_IMM(6)           ; s36 = n_base = n_blk * 64
    ; Populate s[48:63] = tok_indices[0..15] = (row < n_toks) ? (tok_base + row) : tok_base
    %assign _i 0
    %rep 16
    R4_S_ADD_CO_U32      (48 + _i), 65, R_IMM(_i)
    R4_S_CMP_LT_U32      R_IMM(_i), 34
    G1250_S_CSELECT_B32  (48 + _i), (48 + _i), 65
    %assign _i _i + 1
    %endrep
    R4_S_BRANCH          .dn_stage_a

.dn_sh_setup:
    ; Load sh_w2_ptr (s[12:13]) and sh_w2s_ptr (s[14:15]) from kernarg +0xB0
    R4_S_LOAD_B128       12, 0, DSV41_DN_SH_W2_PTR
    R4_S_WAIT_KMCNT      0

    ; sh_w2_ptr += n_base * 640 (64-bit)
    R4_S_MOV_B32_LIT     64, 640
    R4_S_MUL_I32         65, 36, 64
    G1250_S_MUL_HI_U32   66, 36, 64
    R4_S_ADD_CO_U32      12, 12, 65
    R4_S_ADD_CO_CI_U32   13, 13, 66

    ; sh_w2s_ptr += (2 * n_blk) * 20 = n_blk * 40
    R4_S_MOV_B32_LIT     65, 40
    R4_S_MUL_I32         66, 31, 65
    R4_S_ADD_CO_U32      14, 14, 66
    R4_S_ADD_CO_CI_U32   15, 15, R_IMM(0)

    ; Per-lane FP8 W2 byte offset: v5 = lane_row * 640 + lane_half * 16
    R4_V_LSHLREV_B32_E32 148, R_IMM(4), 2
    R4_V_MUL_LO_U32      5, R_VSRC(1), 64
    R4_V_ADD_NC_U32_E32  5, R_VSRC(5), 148
    R4_S_BRANCH          .dn_mid_wait

.dn_sh_pass_init:
    R4_S_MOV_B32_LIT     70, 10240                  ; 16 * 640 (.pass_next << 1 -> 32 * 640)
    R4_S_MOV_B32         71, R_IMM(10)              ; .pass_next << 1 -> 20 B (1 scale row)

.sh_n_pass_lp:
    ; Set sub0 = s[12:13], sub1 = s[12:13] + 16 * 640
    R4_S_MOV_B32         38, 12
    R4_S_MOV_B32         39, 13
    R4_S_ADD_CO_U32      42, 38, 70
    R4_S_ADD_CO_CI_U32   43, 39, R_IMM(0)

    ; Load all 5 UE8M0 scale dwords for this 32-row block (20 B = 5 x s_load_b32)
    R4_S_LOAD_B32        72, 14, 0
    R4_S_LOAD_B32        73, 14, 4
    R4_S_LOAD_B32        74, 14, 8
    R4_S_LOAD_B32        75, 14, 12
    R4_S_LOAD_B32        76, 14, 16

    ; Prefetch ks=0 FP8 W2 sub0 (v[96..111]) + sub1 (v[112..127])
    DN_SH_LOAD_W2_STEP   0

    ; Zero 16 F32 accumulators (Acc0 = v[132..139], Acc1 = v[140..147])
    %assign _r 132
    %rep 16
    R4_V_MOV_B32_E32     _r, R_IMM(0)
    %assign _r _r + 1
    %endrep

    ; Move & permute all 5 shared W2 scales ONCE into v128, v129, v130, v131, v13
    R4_S_WAIT_KMCNT      0
    R4_V_MOV_B32_E32     128, 72
    R4_V_PERM_B32        128, R_VSRC(128), R_VSRC(128), 46
    R4_V_MOV_B32_E32     129, 73
    R4_V_PERM_B32        129, R_VSRC(129), R_VSRC(129), 46
    R4_V_MOV_B32_E32     130, 74
    R4_V_PERM_B32        130, R_VSRC(130), R_VSRC(130), 46
    R4_V_MOV_B32_E32     131, 75
    R4_V_PERM_B32        131, R_VSRC(131), R_VSRC(131), 46
    R4_V_MOV_B32_E32     13,  76
    R4_V_PERM_B32        13,  R_VSRC(13),  R_VSRC(13),  46

    ; Unrolled 5 K-steps (K=640): sub0 & sub1 share exact same 32x32 scale row!
%if DSV41_MOE_DN_FAST != 0
    DN_SH_EXEC_K_FAST    0, 128, 1
    DN_SH_EXEC_K_FAST    1, 129, 1
    DN_SH_EXEC_K_FAST    2, 130, 1
    DN_SH_EXEC_K_FAST    3, 131, 1
    DN_SH_EXEC_K_FAST    4, 13,  0
%else
    DN_SH_EXEC_K         0, 128, 1
    DN_SH_EXEC_K         1, 129, 1
    DN_SH_EXEC_K         2, 130, 1
    DN_SH_EXEC_K         3, 131, 1
    DN_SH_EXEC_K         4, 13,  0
%endif

    G1250_WMMA_WAIT_VALU_MIXED
    R4_S_BRANCH          .dn_epilogue
%endif ; DSV41_MOE_SHARED_FP8 != 0

_dn_code_end:
