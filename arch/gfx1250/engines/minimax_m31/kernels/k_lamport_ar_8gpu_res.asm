; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; minimax_m31/kernels/k_lamport_ar_8gpu_res.asm
; Zero-Barrier TP4/TP8 Lamport Push-Memory AllReduce (F32 Wire) + Residual Add
; Target: gfx1250, Wave32
;
; Computes: out_f32[i] = res_f32[i] + sum_{rank} in_local_r[i]
; Exact F32 precision (ZERO BF16 wire rounding loss) using 3-slot Lamport
; inbox ring in XGMI P2P VRAM (kfd_mgpu_alloc_vram_p2p), pre-initialized to
; SENT = 0x80000000 (-0.0f).
;
; 1 WG = 64 threads, each thread processes 4 F32s (16B via B128 SYS bypass).
; 256 F32/WG -> 6144 = 24 WGs (grid_x = (N / 256) * 64).
;
; Kernarg (112B SPX, 104B DPX):
;   +0x00: u64 out_f32        (f32[N], local VRAM)
;   +0x08: u64 res_f32        (f32[N], local VRAM; may alias out_f32)
;   +0x10: u64 in_local       (act[N], local VRAM)
;   +0x18: u64 inbox_p0       (GPU 0 3-slot Lamport inbox base, P2P VRAM)
;   +0x20: u64 inbox_p1
;   +0x28: u64 inbox_p2
;   +0x30: u64 inbox_p3
;   +0x38: u64 inbox_p4 (p4..p7 unused on TP4)
;   +0x40: u64 inbox_p5
;   +0x48: u64 inbox_p6
;   +0x50: u64 inbox_p7
;   +0x58: u32 N              (multiple of 256, e.g. 6144)
;   +0x5C: u32 my_rank        (0..MM_TP_SIZE-1)
;   +0x60: u32 cur_slot_bytes ((call_idx % 3) * MM_TP_SIZE * N * 4)
;   +0x64: u32 clr_slot_bytes (((call_idx + 2) % 3) * MM_TP_SIZE * N * 4)
;   +0x68: u64 timeout record in coherent host memory (SPX only)
; Launch: block_x = 64, grid_x = (N / 256) * 64, lds_bytes = 0, vgprs = 32
; ============================================================================
bits 64
%include "gfx1250_strict.inc"
%include "kernels/prefill.inc"
%include "minimax_parallel.inc"

; GFX1250 coherent system-bypass global_load_b128 / global_store_b128
; Verified for gfx1250 ISA encoding
%macro G1250_GLOBAL_LOAD_B128_SYS 4     ; vdst4, vaddr, saddr, offset
    dd (0xEE05C000 | ((%3) & 0x7F))
    dd (0x003C0000 | ((%1) & 0xFF))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%2) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128_SYS 4    ; vaddr, vdata4, saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (0x003C0000 | (((%2) & 0xFF) << 23))
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B128 4        ; vaddr, vdata4, saddr, offset
    dd (0xEE074000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%macro G1250_GLOBAL_STORE_B64 4         ; vaddr, vdata2, saddr, offset
    dd (0xEE06C000 | ((%3) & 0x7F))
    dd (((%2) & 0xFF) << 23)
    dd ((((%4) & 0xFFFFFF) << 8) | ((%1) & 0xFF))
%endmacro

%ifndef MM_T4_UNFUSED_AR
%ifdef MM_SPX_TP4
%ifdef MM_BF16_ACT
%ifdef MM_T4_PAGED
%define MM_FUSED_AR 1
%elifdef MM_BATCH
%if MM_CHUNK_ROWS = 256
%define MM_FUSED_AR 1
%endif
%endif
%endif
%endif
%endif

%ifdef MM_FUSED_AR
; ============================================================================
; Fused SPX BF16 path:
;   [Optional MoE Fold] + 4-rank Lamport AllReduce + Residual + [Optional GemmaRMSNorm]
;
; 1 WG = 256 threads (8 Wave32s) owns 1 row (6144 dims = 6 iters x 256 thr x 4 elems).
; LDS = 32 B (8-wave sum_sq reduction), VGPRs = 72.
; Kernarg (176 B, 192 B aligned alloc):
;   +0x00..+0x6F: standard SPX Lamport AR fields (out, res, in_local, p0..p3, N, my_rank, cur_slot, clr_slot, timeout)
;   +0x70: u64 norm_out   (bf16[M, 6144], or 0 to skip RMSNorm)
;   +0x78: u64 norm_w     (bf16[6144], or 0 to skip RMSNorm)
;   +0x80: u64 moe_down   (bf16[pairs, 6144], or 0 to skip MoE fold)
;   +0x88: u64 moe_plan   (plan buffer, or 0 to skip MoE fold)
;   +0x90: u64 moe_w      (f32[M, 16] stride 64 B, or 0 to skip MoE fold)
;   +0x98: f32 norm_eps   (1e-6f = 0x358637BD)
;   +0x9C: u32 pair_limit (32 for M=1/8, 4096 for chunk M=64/256)
;   +0xA0: u32 plan_off   (0x840 for M=1/8, 0x5000 for chunk M=64/256)
; Launch: block_x = 256, grid_x = rows * 256, lds_bytes = 32
; ============================================================================
GFX1250_KERNEL_DESC 256, 176, 32, 72, 0, 0x80
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = row (0..MM_ROWS-1)

    ; Load kernargs (all naturally aligned, no overlapping destination SGPRs)
    R4_S_LOAD_B256       4,  0, 0                   ; s[4:5]=out, s[6:7]=res, s[8:9]=in_local, s[10:11]=p0
    R4_S_LOAD_B128       12, 0, 32                  ; s[12:13]=p1, s[14:15]=p2
    R4_S_LOAD_B64        16, 0, 48                  ; s[16:17]=p3 (s[18:19] holds norm_out)
    R4_S_LOAD_B64        26, 0, 88                  ; s26=N (6144), s27=my_rank
    R4_S_LOAD_B64        28, 0, 96                  ; s28=cur_slot_bytes, s29=clr_slot_bytes
    R4_S_LOAD_B64        18, 0, 112                 ; s[18:19]=norm_out
    R4_S_LOAD_B64        20, 0, 120                 ; s[20:21]=norm_w
    R4_S_LOAD_B64        22, 0, 128                 ; s[22:23]=moe_down
    R4_S_LOAD_B64        24, 0, 136                 ; s[24:25]=moe_plan
    R4_S_LOAD_B128       40, 0, 144                 ; s[40:41]=moe_w, s42=norm_eps, s43=pair_limit
    R4_S_LOAD_B32        44, 0, 160                 ; s44=plan_off
%ifdef MM_T4_PAGED
    R4_S_LOAD_B32        58, 0, 164                 ; s58=M_pad (runtime row count)
%endif
    R4_S_WAIT_KMCNT      0

    ; Check optional RMSNorm BEFORE advancing norm_out by row offset!
    R4_S_OR_B32          46, 18, 19

%ifdef MM_T4_PAGED
    R4_S_CMP_LT_U32      2, 58
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:
    R4_S_MUL_I32         26, 26, 58                 ; N_total = 6144 * M_pad
    R4_S_MOV_B32_LIT     47, MM_ROW_BYTES           ; 12288
    R4_S_LSHL_B32        35, 47, R_IMM(1)           ; 24576 (MM_RES_BYTES)
    R4_S_MUL_I32         45, 2, 35                  ; s45 = row * 24576 (F32 row offset)
    R4_S_ADD_CO_U32      4, 4, 45
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 45
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MUL_I32         35, 2, 47                  ; row * 12288 (BF16 row offset)
    R4_S_ADD_CO_U32      8, 8, 35
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 35
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
%elifdef MM_PREFILL
    R4_S_MOV_B32_LIT     35, MM_ROWS
    R4_S_CMP_LT_U32      2, 35
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:
    R4_S_LSHL_B32        26, 26, R_IMM(MM_ROW_BITS) ; N_total = 6144 * MM_ROWS
    R4_S_MOV_B32_LIT     47, MM_ROW_BYTES           ; 12288
    R4_S_LSHL_B32        35, 47, R_IMM(1)           ; 24576 (MM_RES_BYTES)
    R4_S_MUL_I32         45, 2, 35                  ; s45 = row * 24576 (F32 row offset)
    R4_S_ADD_CO_U32      4, 4, 45
    R4_S_ADD_CO_CI_U32   5, 5, R_IMM(0)
    R4_S_ADD_CO_U32      6, 6, 45
    R4_S_ADD_CO_CI_U32   7, 7, R_IMM(0)
    R4_S_MUL_I32         35, 2, 47                  ; row * 12288 (BF16 row offset)
    R4_S_ADD_CO_U32      8, 8, 35
    R4_S_ADD_CO_CI_U32   9, 9, R_IMM(0)
    R4_S_ADD_CO_U32      18, 18, 35
    R4_S_ADD_CO_CI_U32   19, 19, R_IMM(0)
%else
    R4_S_CMP_EQ_U32      2, R_IMM(0)
    R4_S_CBRANCH_SCC1    .row_ok
    R4_S_ENDPGM
.row_ok:
    R4_S_MOV_B32         45, R_IMM(0)               ; row_f32_off = 0
    R4_S_MOV_B32_LIT     47, MM_ROW_BYTES           ; 12288
%endif

    ; Select own local inbox pointer: s[30:31] = *(u64 *)(kernarg + 24 + my_rank * 8)
    R4_S_LSHL_B32        35, 27, R_IMM(3)
    R4_S_ADD_CO_U32      35, 35, R_IMM(24)
    R4_S_ADD_CO_U32      36, 0, 35
    R4_S_ADD_CO_CI_U32   37, 1, R_IMM(0)
    R4_S_LOAD_B64        30, 36, 0                  ; s[30:31] = my_inbox

    ; Check optional MoE fold (s34 = 1 if moe_plan != 0 and any slot != -1)
    R4_S_OR_B32          34, 24, 25
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fold_init_done
    ; Keep the three scalar load bases distinct until the wait for replay safety.
    ; Load 4 plan pair IDs -> s[48:51] and 4 local weights -> s[52:55] for this row
    R4_S_LSHL_B32        35, 2, R_IMM(4)            ; row * 16
    R4_S_ADD_CO_U32      35, 35, 44                 ; + plan_off
    R4_S_ADD_CO_U32      24, 24, 35
    R4_S_ADD_CO_CI_U32   25, 25, R_IMM(0)
    R4_S_LOAD_B128       48, 24, 0
    R4_S_LSHL_B32        35, 2, R_IMM(6)            ; row * 64
    R4_S_ADD_CO_U32      40, 40, 35
    R4_S_ADD_CO_CI_U32   41, 41, R_IMM(0)
    R4_S_LOAD_B128       52, 40, 0
.fold_init_done:

    R4_S_LSHL_B32        33, 26, R_IMM(2)           ; s33 = msg_bytes = N_total * 4
    R4_S_MOV_B32_LIT     32, 0x80000000             ; s32 = SENT (-0.0f)
    R4_S_MOV_B32_LIT     56, 4096                   ; F32 iter stride
    R4_S_MOV_B32_LIT     57, 2048                   ; BF16 iter stride
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; v1 = tid * 16 (F32 B128 offset)
    R4_V_LSHLREV_B32_E32 2, R_IMM(3), 0             ; v2 = tid * 8  (BF16 B64 offset)

    ; Wait for my_inbox and optional MoE plan/weights
    R4_S_WAIT_KMCNT      0
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .fold_ready
    R4_S_AND_B32         35, 48, 49
    R4_S_AND_B32         35, 35, 50
    R4_S_AND_B32         35, 35, 51
    R4_S_CMP_EQ_U32      35, R_NEG(1)
    R4_S_CBRANCH_SCC0    .fold_ready
    R4_S_MOV_B32         34, R_IMM(0)               ; all 4 slots inactive -> fast path
.fold_ready:

    ; ------------------------------------------------------------------------
    ; Phase 1: Push all 6 iterations (0..5) to all 4 peer inboxes immediately
    ; ------------------------------------------------------------------------
    R4_S_MUL_I32         35, 27, 33                 ; my_rank * msg_bytes
    R4_S_ADD_CO_U32      35, 28, 35                 ; cur_slot_bytes + my_rank * msg_bytes
    R4_S_ADD_CO_U32      35, 35, 45                 ; + row_f32_off
    R4_V_ADD_NC_U32_E32  28, 35, 1                  ; v28 = push_off
    R4_V_MOV_B32_E32     29, R_VSRC(2)              ; v29 = c_bf16 = tid * 8
    R4_S_MOV_B32         38, R_IMM(0)               ; iter = 0
.push_lp:
    ACT_LOAD4            4, 29, 8, 0                ; shared / in_local BF16 -> v[4:5]
    R4_S_CMP_EQ_U32      34, R_IMM(0)
    R4_S_CBRANCH_SCC1    .push_no_fold
    %assign _fslot 0
    %rep 4
        R4_S_CMP_LT_U32  48+_fslot, 43
        R4_S_CBRANCH_SCC0 .pf_skip_ld_%[_fslot]
        R4_S_MUL_I32     35, 48+_fslot, 47          ; pair_id * 12288
        R4_V_ADD_NC_U32_E32 30, 35, 29
        ACT_LOAD4        (8 + 4*_fslot), 30, 22, 0
    .pf_skip_ld_%[_fslot]:
        %assign _fslot _fslot+1
    %endrep
    %assign _fi 0
    %rep 4
        R4_V_MOV_B32_E32 24+_fi, R_IMM(0)
        %assign _fi _fi+1
    %endrep
    R4_S_WAIT_LOADCNT    0
    ACT_WIDEN4           4
    %assign _fslot 0
    %rep 4
        R4_S_CMP_LT_U32  48+_fslot, 43
        R4_S_CBRANCH_SCC0 .pf_skip_fma_%[_fslot]
        ACT_WIDEN4       (8 + 4*_fslot)
        %assign _fi 0
        %rep 4
            R4_V_FMAC_F32_E32 24+_fi, 52+_fslot, (8 + 4*_fslot + _fi)
            %assign _fi _fi+1
        %endrep
    .pf_skip_fma_%[_fslot]:
        %assign _fslot _fslot+1
    %endrep
    %assign _fi 0
    %rep 4
        R4_V_ADD_F32_E32 4+_fi, R_VSRC(24+_fi), 4+_fi
        %assign _fi _fi+1
    %endrep
    ; Match unfused k_moe_fold BF16 store + k_lamport_ar BF16 load bit-for-bit.
    ACT_PACK             4, 4, 5
    ACT_PACK             5, 6, 7
    ACT_WIDEN4           4
    R4_S_BRANCH          .push_san
.push_no_fold:
    R4_S_WAIT_LOADCNT    0
    ACT_WIDEN4           4
.push_san:
    %assign _si 0
    %rep 4
        R4_V_CMP_NE_U32_E32  32, 4+_si
        R4_V_CNDMASK_B32_E32 4+_si, R_IMM(0), 4+_si
        %assign _si _si+1
    %endrep
    %assign _peer 0
    %rep MM_TP_SIZE
        G1250_GLOBAL_STORE_B128_SYS 28, 4, (10 + 2*_peer), 0
        %assign _peer _peer+1
    %endrep
    R4_V_ADD_NC_U32_E32  28, 56, 28                 ; push_off += 4096
    R4_V_ADD_NC_U32_E32  29, 57, 29                 ; c_bf16 += 2048
    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(6)
    R4_S_CBRANCH_SCC1    .push_lp

    ; ------------------------------------------------------------------------
    ; Phase 2: Hide previous-slot clear + res/norm_w preloads behind XGMI flight
    ; ------------------------------------------------------------------------
    R4_S_ADD_CO_U32      35, 29, 45                 ; clr_slot_bytes + row_f32_off
    R4_V_ADD_NC_U32_E32  28, 35, 1                  ; v28 = clr_off
    %assign _ci 0
    %rep 4
        R4_V_MOV_B32_E32 24+_ci, 32                 ; v[24:27] = SENT
        %assign _ci _ci+1
    %endrep
    R4_S_MOV_B32         38, R_IMM(0)
.clr_lp:
    R4_V_MOV_B32_E32     29, R_VSRC(28)
    %rep MM_TP_SIZE
        G1250_GLOBAL_STORE_B128_SYS 29, 24, 30, 0
        R4_V_ADD_NC_U32_E32 29, 33, 29
    %endrep
    R4_V_ADD_NC_U32_E32  28, 56, 28
    R4_S_ADD_CO_U32      38, 38, R_IMM(1)
    R4_S_CMP_LT_U32      38, R_IMM(6)
    R4_S_CBRANCH_SCC1    .clr_lp

    ; Preload all 6 iterations of residual g_hidden -> v[32..55]
    %assign _ri 0
    %rep 6
        R4_GLOBAL_LOAD_B128 (32 + 4*_ri), 1, 6, (_ri * 4096)
        %assign _ri _ri+1
    %endrep
    ; Preload all 6 iterations of norm_w -> v[56..67] if norm enabled
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC1    .skip_nw_pre
    %assign _wi 0
    %rep 6
        R4_GLOBAL_LOAD_B64  (56 + 2*_wi), 2, 20, (_wi * 2048)
        %assign _wi _wi+1
    %endrep
.skip_nw_pre:

    ; ------------------------------------------------------------------------
    ; Phase 3: Poll 4 peers + residual add + store g_hidden + sum_sq (6 iters)
    ; ------------------------------------------------------------------------
    R4_S_MOV_B32         59, R_IMM(0)               ; s59 = per-wave timeout flag
    R4_V_MOV_B32_E32     3, R_IMM(0)                ; v3 = sum_sq
    R4_S_ADD_CO_U32      35, 28, 45                 ; cur_slot_bytes + row_f32_off
    R4_V_ADD_NC_U32_E32  4, 35, 1                   ; v4 = peer 0 offset
    R4_V_ADD_NC_U32_E32  5, 33, 4                   ; v5 = peer 1 offset
    R4_V_ADD_NC_U32_E32  6, 33, 5                   ; v6 = peer 2 offset
    R4_V_ADD_NC_U32_E32  7, 33, 6                   ; v7 = peer 3 offset

    %assign _pi 0
    %rep 6
        R4_S_MOV_B32_LIT 39, 98304
    .poll_%[_pi]:
        R4_S_SUB_CO_U32  39, 39, R_IMM(1)
        R4_S_CBRANCH_SCC1 .poll_timed_out
        %assign _pj 0
        %rep 4
            G1250_GLOBAL_LOAD_B128_SYS (8 + 4*_pj), (4 + _pj), 30, (_pi * 4096)
            %assign _pj _pj+1
        %endrep
        R4_S_WAIT_LOADCNT 0
        %assign _pj 0
        %rep 16
            R4_V_CMP_EQ_U32_E32 32, 8+_pj
            R4_S_CBRANCH_VCCNZ .poll_%[_pi]
            %assign _pj _pj+1
        %endrep
        %assign _pj 0
        %rep 16
            R4_V_ADD_F32_E32 (32 + 4*_pi + (_pj % 4)), R_VSRC(32 + 4*_pi + (_pj % 4)), 8+_pj
            %assign _pj _pj+1
        %endrep
        G1250_GLOBAL_STORE_B128 1, (32 + 4*_pi), 4, (_pi * 4096)
        %assign _pk 0
        %rep 4
            R4_V_FMAC_F32_E32 3, R_VSRC(32 + 4*_pi + _pk), (32 + 4*_pi + _pk)
            %assign _pk _pk+1
        %endrep
        %assign _pi _pi+1
    %endrep
    R4_S_BRANCH          .after_poll
.poll_timed_out:
    R4_S_MOV_B32         59, R_IMM(1)
.after_poll:

    ; ------------------------------------------------------------------------
    ; Phase 4: Optional GemmaRMSNorm directly from VGPRs v[32..55] & v[56..67]
    ; ------------------------------------------------------------------------
    R4_S_CMP_EQ_U32      46, R_IMM(0)
    R4_S_CBRANCH_SCC0    .norm_phase
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .done_no_norm
    R4_S_BRANCH          .timed_out

.norm_phase:
    ; Reduce sum_sq across Wave32 -> LDS[wave_id*4]. Any timed-out wave encodes bit 31
    ; (s32 = 0x80000000) so all 8 waves meet at R4_S_BARRIER and exit uniformly if any timed out.
    R4_WAVE32_SUM_F32    3, 4
    R4_S_ADD_CO_U32      36, 32, R_NEG(1)           ; 0x80000000 - 1 = 0x7FFFFFFF
    R4_V_AND_B32_E32     3, 36, 3                   ; non-timeout sum_sq always has bit 31 = 0
    R4_S_CMP_EQ_U32      59, R_IMM(0)
    R4_S_CBRANCH_SCC1    .sum_ok
    R4_V_MOV_B32_E32     3, 32                      ; timed-out wave marks bit 31 = 1
.sum_ok:
    R4_V_LSHRREV_B32_E32 8, R_IMM(5), 0             ; wave_id (0..7)
    R4_V_AND_B32_E32     9, R_IMM(31), 0            ; lane (0..31)
    R4_V_CMP_EQ_U32_E32  R_IMM(0), 9
    R4_S_AND_SAVEEXEC_B32 35, S_VCC_LO
    R4_S_CBRANCH_EXECZ   .skip_lds_st
    R4_V_LSHLREV_B32_E32 10, R_IMM(2), 8
    R4_DS_STORE_B32      10, 3, 0
    R4_S_WAIT_DSCNT      0
.skip_lds_st:
    R4_S_MOV_B32         S_EXEC_LO, 35
    R4_S_BARRIER

    ; Load all 8 wave partials via two B128 loads; check bit 31 across all 8 waves uniformly!
    R4_V_MOV_B32_E32     10, R_IMM(0)
    R4_DS_LOAD_B128      4,  10, 0
    R4_DS_LOAD_B128      8,  10, 16
    R4_S_WAIT_DSCNT      0
    R4_V_OR_B32_E32      12, R_VSRC(4),  5
    R4_V_OR_B32_E32      13, R_VSRC(6),  7
    R4_V_OR_B32_E32      14, R_VSRC(8),  9
    R4_V_OR_B32_E32      15, R_VSRC(10), 11
    R4_V_OR_B32_E32      12, R_VSRC(12), 13
    R4_V_OR_B32_E32      14, R_VSRC(14), 15
    R4_V_OR_B32_E32      12, R_VSRC(12), 14
    R4_V_READFIRSTLANE_B32 35, 12
    R4_S_AND_B32         35, 35, 32
    R4_S_CBRANCH_SCC1    .timed_out

    ; Sum 8 wave partials in identical balanced tree order
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  5
    R4_V_ADD_F32_E32     6,  R_VSRC(6),  7
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  9
    R4_V_ADD_F32_E32     10, R_VSRC(10), 11
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  6
    R4_V_ADD_F32_E32     8,  R_VSRC(8),  10
    R4_V_ADD_F32_E32     4,  R_VSRC(4),  8

    ; inv_rms = rsqrt(sum_sq * rcp(6144.0f) + eps) -> v3
    R4_S_MOV_B32_LIT     35, 6144
    R4_V_CVT_F32_U32_E32 5, 35
    R4_V_RCP_F32_E32     5, R_VSRC(5)
    R4_V_FMA_F32         3, R_VSRC(4), R_VSRC(5), 42
    R4_V_RSQ_F32_E32     3, R_VSRC(3)

    ; Normalize all 6 iterations from VGPRs (ZERO global loads!) -> BF16 norm_out
    R4_S_MOV_B32_LIT     36, 0xFFFF0000
    %assign _ni 0
    %rep 6
        R4_V_LSHLREV_B32_E32 8,  R_IMM(16), (56 + 2*_ni)
        R4_V_AND_B32_E32     9,  36,        (56 + 2*_ni)
        R4_V_LSHLREV_B32_E32 10, R_IMM(16), (57 + 2*_ni)
        R4_V_AND_B32_E32     11, 36,        (57 + 2*_ni)
        R4_V_ADD_F32_E32     8,  R_F1, 8
        R4_V_ADD_F32_E32     9,  R_F1, 9
        R4_V_ADD_F32_E32     10, R_F1, 10
        R4_V_ADD_F32_E32     11, R_F1, 11
        R4_V_MUL_F32_E32     4,  R_VSRC(32 + 4*_ni + 0), 3
        R4_V_MUL_F32_E32     5,  R_VSRC(32 + 4*_ni + 1), 3
        R4_V_MUL_F32_E32     6,  R_VSRC(32 + 4*_ni + 2), 3
        R4_V_MUL_F32_E32     7,  R_VSRC(32 + 4*_ni + 3), 3
        R4_V_MUL_F32_E32     4,  R_VSRC(4),  8
        R4_V_MUL_F32_E32     5,  R_VSRC(5),  9
        R4_V_MUL_F32_E32     6,  R_VSRC(6),  10
        R4_V_MUL_F32_E32     7,  R_VSRC(7),  11
        ACT_PACK             4, 4, 5
        ACT_PACK             5, 6, 7
        G1250_GLOBAL_STORE_B64 2, 4, 18, (_ni * 2048)
        %assign _ni _ni+1
    %endrep

.done_no_norm:
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

.timed_out:
    R4_S_LOAD_B64        40, 0, 104
    R4_V_MOV_B32_E32     2, R_IMM(0)
    R4_V_MOV_B32_E32     3, R_IMM(1)
    R4_S_WAIT_KMCNT      0
    R4_GLOBAL_STORE_B32  2, 3, 40, 0
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

%else
%ifdef MM_SPX_TP4
GFX1250_KERNEL_DESC 256, 112, 0, 32, 0, 0x80
%else
GFX1250_KERNEL_DESC 256, 104, 0, 32, 0, 0x80
%endif
times (256 - 64) db 0

    R4_S_MOV_B32         2, S_TTMP9                 ; s2 = tgid

    ; Load kernargs:
    ; s[4:5]=out, s[6:7]=res, s[8:9]=in_local, s[10:11]=p0
    ; s[12:13]=p1, s[14:15]=p2, s[16:17]=p3, s[18:19]=p4
    ; s[20:21]=p5, s[22:23]=p6, s[24:25]=p7, s26=N, s27=my_rank
    ; s28=cur_slot_bytes, s29=clr_slot_bytes
    R4_S_LOAD_B256       4,  0, 0                   ; +0x00..+0x1F
    R4_S_LOAD_B256       12, 0, 32                  ; +0x20..+0x3F
    R4_S_LOAD_B256       20, 0, 64                  ; +0x40..+0x5F
    R4_S_LOAD_B64        28, 0, 96                  ; +0x60..+0x67
    R4_S_WAIT_KMCNT      0
%ifdef MM_PREFILL
    ; All rows form a single contiguous reduction. Slot sizes on the
    ; host reserve the full batch for both prefill and decode.
    R4_S_LSHL_B32 26, 26, R_IMM(MM_ROW_BITS)
%endif

    ; Bounds check: tgid * 256 < N
    R4_S_LSHL_B32        35, 2, R_IMM(8)
    R4_S_CMP_LT_U32      35, 26
    R4_S_CBRANCH_SCC1    .in_bounds
    R4_S_ENDPGM
.in_bounds:

    ; Select own local inbox pointer: s[30:31] = *(u64 *)(kernarg + 24 + my_rank * 8)
    R4_S_LSHL_B32        35, 27, R_IMM(3)
    R4_S_ADD_CO_U32      35, 35, R_IMM(24)
    R4_S_ADD_CO_U32      36, 0, 35
    R4_S_ADD_CO_CI_U32   37, 1, R_IMM(0)
    R4_S_LOAD_B64        30, 36, 0                  ; s[30:31] = my_inbox

    ; Per-thread F32 byte offset: (tgid * 64 + tid) * 16 = (tgid << 10) + (tid << 4)
    R4_S_LSHL_B32        38, 2, R_IMM(10)           ; tgid * 1024 B
    R4_V_LSHLREV_B32_E32 1, R_IMM(4), 0             ; tid * 16 B
    R4_V_ADD_NC_U32_E32  1, 38, 1                   ; v1 = f32_byte_off

    ; Load 4 local partials -> v[4:7] and 4 residuals -> v[8:11]
    ; Only the local projection is packed. The residual and peer sums stay FP32.
%ifdef MM_BF16_ACT
    R4_V_LSHRREV_B32_E32 2, R_IMM(1), 1
    ACT_LOAD4 4, 2, 8, 0
%else
    ACT_LOAD4 4, 1, 8, 0
%endif
    R4_GLOBAL_LOAD_B128  8, 1, 6, 0                 ; v[8:11] = res (acc init!)

    ; msg_bytes = N * 4; push_off = cur_slot_bytes + my_rank * msg_bytes + f32_byte_off
    R4_S_LSHL_B32        33, 26, R_IMM(2)           ; s33 = msg_bytes = N * 4
    R4_S_MUL_I32         35, 27, 33                 ; my_rank * msg_bytes
    R4_S_ADD_CO_U32      35, 28, 35                 ; cur_slot_bytes + my_rank * msg_bytes
    R4_V_ADD_NC_U32_E32  2, 35, 1                   ; v2 = push_byte_off

    R4_S_MOV_B32_LIT     32, 0x80000000             ; s32 = SENT (-0.0f)
    R4_S_WAIT_LOADCNT    0
    ACT_WIDEN4 4

    ; ------------------------------------------------------------------------
    ; Phase 1: Sanitize -0.0f -> +0.0f on v[4:7], push B128 to all peer inboxes
    ; ------------------------------------------------------------------------
    R4_V_CMP_NE_U32_E32  32, 4
    R4_V_CNDMASK_B32_E32 4, R_IMM(0), 4
    R4_V_CMP_NE_U32_E32  32, 5
    R4_V_CNDMASK_B32_E32 5, R_IMM(0), 5
    R4_V_CMP_NE_U32_E32  32, 6
    R4_V_CNDMASK_B32_E32 6, R_IMM(0), 6
    R4_V_CMP_NE_U32_E32  32, 7
    R4_V_CNDMASK_B32_E32 7, R_IMM(0), 7

    %assign peer 0
    %rep MM_TP_SIZE
        G1250_GLOBAL_STORE_B128_SYS 2, 4, (10 + 2*peer), 0
        %assign peer peer+1
    %endrep

    ; ------------------------------------------------------------------------
    ; Clear the previous slot while waiting for the current round. No
    ; sender can reuse it until this rank has participated in the next
    ; reduction. Each replay has 120 calls, a multiple of three.
    R4_S_WAIT_KMCNT      0
    R4_V_ADD_NC_U32_E32  2, 29, 1
    %assign j 0
    %rep 4
        R4_V_MOV_B32_E32 28+j, 32
        %assign j j+1
    %endrep
    %rep MM_TP_SIZE
        G1250_GLOBAL_STORE_B128_SYS 2, 28, 30, 0
        R4_V_ADD_NC_U32_E32 2, 33, 2
    %endrep

    ; Fetch four rank contributions together. Poll every word because
    ; peer writes need not become visible across a full vector at once.
    R4_V_ADD_NC_U32_E32 3, 28, 1
    %assign batch 0
    %rep MM_TP_SIZE / 4
        %assign j 0
        %rep 4
            R4_V_MOV_B32_E32 4+j, R_VSRC(3)
            R4_V_ADD_NC_U32_E32 3, 33, 3
            %assign j j+1
        %endrep
        %assign batch batch+1
%ifdef MM_SPX_TP4
        ; Bound peer skew in poll iterations. A missing peer must report
        ; an error and release the queue even if no further writes arrive.
        R4_S_MOV_B32_LIT 39, 98304
%endif
        .poll %+ batch:
%ifdef MM_SPX_TP4
        R4_S_SUB_CO_U32 39, 39, R_IMM(1)
        R4_S_CMP_EQ_U32 39, R_IMM(0)
        R4_S_CBRANCH_SCC1 .timed_out
%endif
        %assign j 0
        %rep 4
            G1250_GLOBAL_LOAD_B128_SYS (12+4*j), (4+j), 30, 0
            %assign j j+1
        %endrep
        R4_S_WAIT_LOADCNT 0
        %assign j 0
        %rep 16
            R4_V_CMP_EQ_U32_E32 32, 12+j
            R4_S_CBRANCH_VCCNZ .poll %+ batch
            %assign j j+1
        %endrep
        %assign j 0
        %rep 16
            R4_V_ADD_F32_E32 (8 + (j % 4)), R_VSRC(8 + (j % 4)), 12+j
            %assign j j+1
        %endrep
    %endrep
    R4_GLOBAL_STORE_B32  1, 8,  4, 0
    R4_GLOBAL_STORE_B32  1, 9,  4, 4
    R4_GLOBAL_STORE_B32  1, 10, 4, 8
    R4_GLOBAL_STORE_B32  1, 11, 4, 12
    R4_S_WAIT_STORECNT   0
    R4_S_ENDPGM

%ifdef MM_SPX_TP4
.timed_out:
    ; Host rejects this replay before returning any output. Finishing the
    ; wave lets the remaining dispatches drain and the queue be destroyed.
    R4_S_LOAD_B64 40, 0, 104
    R4_V_MOV_B32_E32 2, R_IMM(0)
    R4_V_MOV_B32_E32 3, R_IMM(1)
    R4_S_WAIT_KMCNT 0
    R4_GLOBAL_STORE_B32 2, 3, 40, 0
    R4_S_WAIT_STORECNT 0
    R4_S_ENDPGM
%endif
%endif
