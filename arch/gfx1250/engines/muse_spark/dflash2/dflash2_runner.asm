; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/dflash2/dflash2_runner.asm
; Pure x86-64 NASM Zero-Libc DFlash2 (B=8 / Native B=16, BF16) 5-Layer Drafter Runner
;
; Target: RadixArk/Muse-Spark-Open-DFlash2 on 8x gfx1250 DPX TP8
; - Also supports TP4 / TP2 / TP1 dynamically from n_gpus
; - Zero host syncs inside all 5 layers via k_xgmi_barrier_8gpu + k_allreduce_8gpu
; - Strictly `alignb`-only in `section .bss` (NASM -Wall -Werror clean)
; - Strictly zero 3-operand memory `imul` instructions
;
; Exports:
; df_init(rdi=model_dir, esi=n_gpus, rdx=muse_kern_dir, rcx=df_kern_dir) -> rax (0 ok, <0 err)
; df_draft_b8(edi=last_tok_id, esi=ctx_pos, rdx=out_draft_ids_8) -> rax (0 ok, <0 err)
; df_draft_b16(edi=cur_tok, esi=pos, rdx=out_draft_ids_16) -> rax (0 ok, <0 err)
; df_set_lm_head(edi=gpu, rsi=lm_head_va) -> void
; df_set_embed_tokens(edi=gpu, rsi=embed_va) -> void
; df_get_taps_ctx(edi=gpu) -> rax (per-GPU df_ws + DF_WS_TAPS_CTX VA, [8, 5, 8192] F32)
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "dflash2_consts.inc"

extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_enqueue_nobar
extern kfd_mgpu_enqueue_norel
extern kfd_mgpu_enqueue_nobar_norel
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all
extern kfd_mgpu_ib_alloc
extern kfd_mgpu_ib_begin
extern kfd_mgpu_ib_end
extern kfd_mgpu_enqueue_ib
extern kfd_mgpu_enqueue_ib_all_split
extern g_early_kick_head

extern df_st_load_model_dir
extern df_st_get_layer
extern df_st_print_stats
extern g_df_fc
extern g_df_hidden_norm
extern g_df_final_norm
extern g_df_sel_hproj
extern g_df_sel_pred
extern g_df_sel_succ
extern g_df_n_gpus
extern g_df_dry_run

; --- Local constants ---
%define SYS_fstat               5
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

%define DF_MAX_GPUS             8
%define DF_KERNARG_POOL_SZ      524288          ; 512 KiB/GPU (8192 x 64B slots)
%define DF_IB_SLOTS             6               ; lcm(3 Lamport slots, 2 AR ping-pong slots) = 6
%define DF_IB_MAX_BYTES         131072          ; 128 KiB/GPU/slot PM4 IB (~26 KiB used)
%define DF_IB_KA_SLOT_SZ        32768           ; 32 KiB/GPU/slot persistent kernargs (~13 KiB used)
%define DF_IB_CTXKV_CAP         128             ; >= 5 layers * 2 (K,V) * 8 GPUs = 80 ctx K/V kernargs
%define DF_IB_CTXPOS_CAP        128             ; >= 5*2*8 (Block Q/K) + 5*8 (GQA) = 120 ctx_pos u32 ptrs
%define DF_SK_PARTIALS_SZ       0x800000        ; 8 MiB/GPU (covers B=16 sk=2 lm_head TP4 & sk=8 gate+up TP4)
%define DF_AR_BYTES             (DF_MAX_BLOCK * DF_HIDDEN * 4)   ; 512 KiB (f32[16, 8192])
%define DF_AR_ELEMS             (DF_MAX_BLOCK * DF_HIDDEN)       ; 131072 F32s (B=16 max)
%define DF_PATH_MAX             512
%define DF_WS_TAPS_CTX          DF_WS_TOTAL_BYTES                ; +0x8AC000: f32[8, 5, 8192]
%define DF_WS_TAPS_CTX_BYTES    (DF_BLOCK_SIZE * DF_N_TAPS * DF_HIDDEN * 4) ; 0x140000 (1,310,720 B)
%define DF_WS_ALLOC_BYTES       (DF_WS_TAPS_CTX + DF_WS_TAPS_CTX_BYTES)     ; 0x9EC000
%define DF_WS_AR_LOCAL          DF_WS_PARTIAL_F32                ; +0x510000: local f32[16, 8192] (512 KiB)

; Disjoint sk_partials byte offsets for concurrent nobar Split-K GEMMs (within 8 MiB DF_SK_PARTIALS_SZ)
%define DF_SK_OFF_Q             0x000000        ; sk=16, B<=16, q_dim_pg<=2048 -> <= 2 MiB
%define DF_SK_OFF_K             0x200000        ; sk=16, B<=16, kv_dim_pg<=256 -> <= 256 KiB (512 KiB reserved)
%define DF_SK_OFF_V             0x280000        ; sk=16, B<=16, kv_dim_pg<=256 -> <= 256 KiB (512 KiB reserved)
%define DF_SK_OFF_CONV          0x300000        ; sk=16, B<=16, 2048 -> <= 2 MiB (disjoint from K/V)
%define DF_SK_OFF_GATE          0x000000        ; sk=4/8, B<=16, inter_pg<=7168 -> <= 3.5 MiB
%define DF_SK_OFF_UP            0x400000        ; sk=4/8, B<=16, inter_pg<=7168 -> <= 3.5 MiB
%define DF_SK_OFF_MLP_CONV      0x600000        ; sk=16, B<=16, 2048 -> <= 2 MiB (disjoint from GATE/UP/DOWN!)

; Separate 3-slot Lamport rings per GPU so mixed B=8 (fc) and B=16 (layers) never collide:
; B=8 ring: +0x000000 (3 MiB = 3 slots * 8 ranks * 65536 * 2B, 1 MiB/slot)
; B=16 ring: +0x300000 (6 MiB = 3 slots * 8 ranks * 131072 * 2B, 2 MiB/slot)
%define DF_LAMP_B8_RING_SZ      0x300000
%define DF_LAMP_B16_RING_SZ     0x600000
%define DF_LAMP_AR_INBOX_SZ     (DF_LAMP_B8_RING_SZ + DF_LAMP_B16_RING_SZ) ; 0x900000 (9 MiB/GPU)

; Kernel table IDs (14 shared muse_spark kernels + 4 dflash2 kernels = 18)
%define DF_KID_RMSNORM          0
%define DF_KID_F32_TO_BF16      1
%define DF_KID_GEMM_BF16_SK     2
%define DF_KID_REDUCE_SPLITK    3
%define DF_KID_SWIGLU           4
%define DF_KID_ALLREDUCE_8GPU   5
%define DF_KID_ALLREDUCE_4GPU   6
%define DF_KID_XGMI_BARRIER     7
%define DF_KID_LMHEAD_ARGMAX    8
%define DF_KID_GEMM_BF16_N64    9
%define DF_KID_GEMM_BF16_N128_TDM 10
%define DF_KID_LAMPORT_AR_8GPU_B128 11
%define DF_KID_EMBED_LOOKUP_B8  12
%define DF_KID_RMSNORM_BF16_FUSED 13
%define DF_KID_GEMM_BF16_N64_TDM3 14
%define DF_KID_MUSE_COUNT       15

%define DF_KID_GQA_128          15
%define DF_KID_DYN_CONV         16
%define DF_KID_QK_NORM_ROPE_128 17
%define DF_KID_SWIGLU_BF16      18
%define DF_KID_GQA_MERGE_128    19
%define DF_KID_REDUCE_SPLITK_W8G 20
%define DF_KID_LAMPORT_AR_1HOP_W8G 21
%define DF_KID_DYN_CONV_RES_RMSNORM 22
%define DF_KID_GQA_128_W8G      23
%define DF_KID_LMHEAD_ARGMAX_W8G 24
%define DF_KID_GEMM_BF16_N128_TDM_SIG 25
%define DF_KID_QKV_NORM_ROPE_128 26
%define DF_KID_SWIGLU_GU_BF16   27
%define DF_KID_QUANT_BF16_TO_FP8 28
%define DF_KID_GEMM_FP8_N128_TDM_SIG 29
%define DF_KID_BF16_TO_FP8      30
%define DF_KID_RMSNORM_FP8      31
%define DF_KID_TAPS_F32_TO_FP8  32
%define DF_KID_GQA_128_WMMA_SPLITKV 33
%define DF_KID_GQA_128_WMMA_MERGE   34
%define DF_KID_COUNT            35

; Per-GPU DFlash2 workspace descriptor (64 bytes, 1<<6)
struc DfGpuWs
    .ws_base:           resq 1          ; +0x00 DF_WS_TOTAL_BYTES public VRAM
    .sk_partials:       resq 1          ; +0x08 DF_SK_PARTIALS_SZ public VRAM
    .kernargs:          resq 1          ; +0x10 DF_KERNARG_POOL_SZ coherent GTT
    .ka_cursor:         resq 1          ; +0x18 byte cursor into kernargs
    ._pad:              resq 4          ; +0x20..+0x3F
endstruc

section .rodata
; Shared muse_spark kernel filenames (indices 0..11)
df_kn_rmsnorm:          db '/k_rmsnorm_muse.bin',0
df_kn_f32_to_bf16:      db '/k_f32_to_bf16.bin',0
df_kn_gemm_bf16_sk:     db '/k_gemm_bf16_wmma_sk.bin',0
df_kn_reduce_sk:        db '/k_reduce_splitk.bin',0
df_kn_swiglu:           db '/k_swiglu_muse.bin',0
df_kn_ar8:              db '/k_allreduce_8gpu.bin',0
df_kn_ar4:              db '/k_allreduce_4gpu.bin',0
df_kn_xgmi_bar:         db '/k_xgmi_barrier_8gpu.bin',0
df_kn_lmhead_argmax:    db '/k_lmhead_softcap_argmax.bin',0
df_kn_gemm_bf16_n64:    db '/k_gemm_bf16_wmma_n64.bin',0
df_kn_gemm_bf16_tdm:    db '/k_gemm_bf16_wmma_n128_tdm.bin',0
df_kn_lamport_ar8_b128: db '/k_lamport_ar_8gpu_b128.bin',0
df_kn_embed_lookup_b8:  db '/k_embed_lookup_b8.bin',0
df_kn_rmsnorm_bf16:     db '/k_rmsnorm_bf16_fused.bin',0
df_kn_gemm_bf16_n64_tdm3: db '/k_gemm_bf16_wmma_n64_tdm3.bin',0

; DFlash2-specific kernel filenames (indices 14..17)
df_kn_gqa_128:          db '/k_df_gqa_128.bin',0
df_kn_dyn_conv:         db '/k_df_dyn_conv.bin',0
df_kn_qk_norm_rope_128: db '/k_df_qk_norm_rope_128.bin',0
df_kn_swiglu_bf16:      db '/k_df_swiglu_bf16.bin',0
df_kn_gqa_merge_128:    db '/k_df_gqa_merge_128.bin',0
df_kn_reduce_sk_w8g:    db '/k_df_reduce_splitk_w8g.bin',0
df_kn_lamp_ar_1hop_w8g: db '/k_df_lamport_ar_8gpu_w16g.bin',0
df_kn_dyn_conv_res_rms: db '/k_df_dyn_conv_res_rmsnorm.bin',0
df_kn_gqa_128_w8g:      db '/k_df_gqa_128_w8g.bin',0
df_kn_lmhead_argmax_w8g: db '/k_df_lmhead_argmax_w8g.bin',0
df_kn_gemm_n128_tdm_sig: db '/k_df_gemm_bf16_n128_tdm_sig.bin',0
df_kn_qkv_norm_rope_128: db '/k_df_qkv_norm_rope_128.bin',0
df_kn_swiglu_gu_bf16:    db '/k_df_swiglu_gu_bf16.bin',0
df_kn_quant_bf16_to_fp8: db '/k_df_quant_bf16_to_fp8.bin',0
df_kn_gemm_fp8_tdm_sig:  db '/k_df_gemm_fp8_wmma_n128_tdm_sig.bin',0
df_kn_bf16_to_fp8:       db '/k_df_quant_act_bf16_to_fp8.bin',0
df_kn_rmsnorm_fp8:       db '/k_df_rmsnorm_fp8.bin',0
df_kn_taps_f32_to_fp8:   db '/k_df_taps_f32_to_fp8.bin',0
df_kn_gqa_wmma_splitkv:  db '/k_df_gqa_128_wmma_splitkv.bin',0
df_kn_gqa_wmma_merge:    db '/k_df_gqa_128_wmma_merge.bin',0

align 8
df_kern_names:
    dq df_kn_rmsnorm
    dq df_kn_f32_to_bf16
    dq df_kn_gemm_bf16_sk
    dq df_kn_reduce_sk
    dq df_kn_swiglu
    dq df_kn_ar8
    dq df_kn_ar4
    dq df_kn_xgmi_bar
    dq df_kn_lmhead_argmax
    dq df_kn_gemm_bf16_n64
    dq df_kn_gemm_bf16_tdm
    dq df_kn_lamport_ar8_b128
    dq df_kn_embed_lookup_b8
    dq df_kn_rmsnorm_bf16
    dq df_kn_gemm_bf16_n64_tdm3
    dq df_kn_gqa_128
    dq df_kn_dyn_conv
    dq df_kn_qk_norm_rope_128
    dq df_kn_swiglu_bf16
    dq df_kn_gqa_merge_128
    dq df_kn_reduce_sk_w8g
    dq df_kn_lamp_ar_1hop_w8g
    dq df_kn_dyn_conv_res_rms
    dq df_kn_gqa_128_w8g
    dq df_kn_lmhead_argmax_w8g
    dq df_kn_gemm_n128_tdm_sig
    dq df_kn_qkv_norm_rope_128
    dq df_kn_swiglu_gu_bf16
    dq df_kn_quant_bf16_to_fp8
    dq df_kn_gemm_fp8_tdm_sig
    dq df_kn_bf16_to_fp8
    dq df_kn_rmsnorm_fp8
    dq df_kn_taps_f32_to_fp8
    dq df_kn_gqa_wmma_splitkv
    dq df_kn_gqa_wmma_merge

section .bss
alignb 64
global g_df_ws
global g_df_lm_head
global g_df_embed_tokens
global g_df_ar_partials
global g_df_ar_out

g_df_ws:                resb (DF_MAX_GPUS * DfGpuWs_size)
alignb 64
g_df_kern_va:           resq (DF_MAX_GPUS * DF_KID_COUNT)
alignb 64
g_df_lm_head:           resq DF_MAX_GPUS
g_df_embed_tokens:      resq DF_MAX_GPUS
g_df_ar_partials:       resq DF_MAX_GPUS
g_df_lamp_inboxes:      resq DF_MAX_GPUS
g_df_ar_out:            resq 1
g_df_barrier_flags:     resq 1
g_df_argmax_vals:       resq 1
g_df_argmax_ids:        resq 1
g_df_pipe_flags:        resq DF_MAX_GPUS
g_df_pipe_cnt:          resd 128
g_df_pipe_active:       resd 1
alignb 8
g_df_sig_ptr:           resq 1
g_df_wait_ptr:          resq 1
g_df_fp8_scale_ptr:     resq 1
g_df_fp8_scale_a_ptr:   resq 1
g_df_wait_cnt:          resd 1

; Load-time FP8 E4M3 quantized draft weights + per-row F32 scales (2x HBM4 reduction!)
; Layer matrix indices: 0=attn_conv_proj, 1=qkv_proj, 2=o_proj, 3=mlp_conv_proj, 4=gate_up_proj, 5=down_proj
alignb 64
g_df_fc_fp8:            resq DF_MAX_GPUS
g_df_fc_sc:             resq DF_MAX_GPUS
g_df_lm_fp8:            resq DF_MAX_GPUS
g_df_lm_sc:             resq DF_MAX_GPUS
g_df_lm_fp8_src:        resq DF_MAX_GPUS
g_df_l_fp8:             resq (DF_MAX_GPUS * DF_N_LAYER * 6)
g_df_l_sc:              resq (DF_MAX_GPUS * DF_N_LAYER * 6)
g_df_ar_pipe_stage:     resd 1
g_df_ar_pipe_waves:     resd 1
g_df_ar_sig_stage:      resd 1
g_df_barrier_step:      resd 1
g_df_committed_pos:     resd 1
g_df_ar_slot:           resd 1
g_df_lamp_slot:         resd 1
g_df_lamp_slot_b16:     resd 1
g_df_cur_M:             resd 1

; Derived TP shard geometry (computed in df_init from n_gpus)
g_df_q_per_gpu:         resd 1
g_df_kv_per_gpu:        resd 1
g_df_q_dim_pg:          resd 1
g_df_kv_dim_pg:         resd 1
g_df_inter_pg:          resd 1
g_df_vocab_pg:          resd 1
g_df_fc_k_pg:           resd 1
g_df_conv_k_pg:         resd 1

; 6-slot PM4 INDIRECT_BUFFER replay state (hot path: B=8, target-integrated, n_new>0, 8-GPU)
alignb 64
g_df_ib_ka_base:        resq DF_MAX_GPUS
g_df_ib_saved_ka:       resq DF_MAX_GPUS
g_df_ib_va:             resq (DF_IB_SLOTS * DF_MAX_GPUS)
g_df_ib_dw:             resd (DF_IB_SLOTS * DF_MAX_GPUS)
g_df_ib_ready:          resd DF_IB_SLOTS
g_df_ib_recording:      resd 1
g_df_ib_rec_slot:       resd 1
g_df_ib_ctxkv_cnt:      resd DF_IB_SLOTS
g_df_ib_ctxpos_cnt:     resd DF_IB_SLOTS
alignb 64
g_df_ib_tok_ptrs:       resq (DF_IB_SLOTS * DF_MAX_GPUS)
g_df_ib_ctxkv_ptrs:     resq (DF_IB_SLOTS * DF_IB_CTXKV_CAP)
g_df_ib_ctxpos_ptrs:    resq (DF_IB_SLOTS * DF_IB_CTXPOS_CAP)

alignb 64
df_r_stat_buf:          resb STAT_BUF_SIZE
alignb 16
df_r_kpath_buf:         resb DF_PATH_MAX

section .text
global df_init
global df_draft_b8
global df_draft_b16
global df_set_lm_head
global df_set_embed_tokens
global df_get_taps_ctx
global df_get_lm_fp8
global df_get_lm_sc
global df_get_fp8_quant_kern
global df_get_fp8_gemm_kern
global df_get_fc_fp8
global df_get_fc_sc
global df_get_l_fp8
global df_get_l_sc

; ============================================================================
; Internal helpers
; ============================================================================

; df_r_strcpy(rdi=dst, rsi=src) -> rax (end ptr at NUL)
df_r_strcpy:
.lp:
    mov al,[rsi]
    test al,al
    jz .done
    mov [rdi],al
    inc rdi
    inc rsi
    jmp .lp
.done:
    mov byte [rdi],0
    mov rax,rdi
    ret

; df_r_get_ws(edi=gpu) -> rax (&g_df_ws[gpu])
df_r_get_ws:
    mov eax,edi
    shl eax,6                   ; * 64 (DfGpuWs_size)
    lea rdx,[g_df_ws]
    add rax,rdx
    ret

; df_r_get_kern(edi=gpu, esi=kid) -> rax (desc_va or 0)
df_r_get_kern:
    imul eax,edi,DF_KID_COUNT
    add eax,esi
    lea rdx,[g_df_kern_va]
    mov rax,[rdx + rax*8]
    ret

; df_pipe_set_sig(edi=gpu, esi=stage_id): arms g_df_sig_ptr for next GEMM
df_pipe_set_sig:
    cmp dword [g_df_pipe_active],0
    je .off
    lea rdx,[g_df_pipe_flags]
    mov rax,[rdx + rdi*8]
    test rax,rax
    jz .off
    mov edx,esi
    shl edx,6                   ; stage_id * 64B (64 stages in 4 KiB slab!)
    add rax,rdx
    mov [g_df_sig_ptr],rax
    ret
.off:
    mov qword [g_df_sig_ptr],0
    ret

; df_pipe_set_wait(edi=gpu, esi=stage_id, edx=waves): arms g_df_wait_ptr/cnt for next consumer
df_pipe_set_wait:
    cmp dword [g_df_pipe_active],0
    je .off
    lea rcx,[g_df_pipe_flags]
    mov rax,[rcx + rdi*8]
    test rax,rax
    jz .off
    mov ecx,esi
    shl ecx,6
    add rax,rcx
    mov [g_df_wait_ptr],rax
    lea rcx,[g_df_pipe_cnt]
    test edi,edi
    jnz .rd_cnt
    add [rcx + rsi*4],edx
.rd_cnt:
    mov eax,[rcx + rsi*4]
    mov [g_df_wait_cnt],eax
    ret
.off:
    mov qword [g_df_wait_ptr],0
    mov dword [g_df_wait_cnt],0
    ret

; df_r_alloc_ka(edi=gpu, esi=size_bytes) -> rax (64B-aligned kernarg VA)
df_r_alloc_ka:
    call df_r_get_ws
    mov rcx,[rax + DfGpuWs.ka_cursor]
    add esi,63
    and esi,~63
    mov rdx,rcx
    add rdx,rsi
    cmp rdx,DF_KERNARG_POOL_SZ
    jbe .ok
    xor ecx,ecx                 ; wrap ring cursor
    mov rdx,rsi
.ok:
    mov [rax + DfGpuWs.ka_cursor],rdx
    mov rax,[rax + DfGpuWs.kernargs]
    add rax,rcx
    ret

; ============================================================================
; df_set_lm_head(edi = gpu, rsi = lm_head_va) -> void
; Optional hook for Muse Spark target-model integration to share g_lm_head[].
; ============================================================================
df_set_lm_head:
    cmp edi,DF_MAX_GPUS
    jae .done
    lea rdx,[g_df_lm_head]
    mov [rdx + rdi*8],rsi
    ; Invalidate recorded IB slots in case lm_head VA changed
    lea rdx,[g_df_ib_ready]
    mov qword [rdx + 0],0
    mov qword [rdx + 8],0
    mov qword [rdx + 16],0
.done:
    ret

; ============================================================================
; df_set_embed_tokens(edi = gpu, rsi = embed_va) -> void
; Hook for Muse Spark target-model integration to share g_embed_tokens_vram[].
; ============================================================================
df_set_embed_tokens:
    cmp edi,DF_MAX_GPUS
    jae .done
    lea rdx,[g_df_embed_tokens]
    mov [rdx + rdi*8],rsi
    ; Invalidate recorded IB slots in case embed_tokens VA changed
    lea rdx,[g_df_ib_ready]
    mov qword [rdx + 0],0
    mov qword [rdx + 8],0
    mov qword [rdx + 16],0
.done:
    ret

; ============================================================================
; df_get_taps_ctx(edi = gpu) -> rax (per-GPU df_ws + DF_WS_TAPS_CTX VA, or 0)
; Returns VRAM VA for target tap capture buffer: layout f32[8, 5, 8192].
; ============================================================================
df_get_taps_ctx:
    cmp edi,DF_MAX_GPUS
    jae .null
    call df_r_get_ws
    mov rax,[rax + DfGpuWs.ws_base]
    test rax,rax
    jz .null
    add rax,DF_WS_TAPS_CTX
    ret
.null:
    xor eax,eax
    ret

df_get_lm_fp8:
    cmp edi,DF_MAX_GPUS
    jae .null_lm1
    lea rdx,[g_df_lm_fp8]
    mov rax,[rdx + rdi*8]
    ret
.null_lm1:
    xor eax,eax
    ret

df_get_lm_sc:
    cmp edi,DF_MAX_GPUS
    jae .null_lm2
    lea rdx,[g_df_lm_sc]
    mov rax,[rdx + rdi*8]
    ret
.null_lm2:
    xor eax,eax
    ret

df_get_fp8_quant_kern:
    cmp edi,DF_MAX_GPUS
    jae .null_lm3
    mov esi,DF_KID_BF16_TO_FP8
    jmp df_r_get_kern
.null_lm3:
    xor eax,eax
    ret

df_get_fp8_gemm_kern:
    cmp edi,DF_MAX_GPUS
    jae .null_lm4
    mov esi,DF_KID_GEMM_FP8_N128_TDM_SIG
    jmp df_r_get_kern
.null_lm4:
    xor eax,eax
    ret

df_get_fc_fp8:
    cmp edi,DF_MAX_GPUS
    jae .null_fc1
    lea rdx,[g_df_fc_fp8]
    mov rax,[rdx + rdi*8]
    ret
.null_fc1:
    xor eax,eax
    ret

df_get_fc_sc:
    cmp edi,DF_MAX_GPUS
    jae .null_fc2
    lea rdx,[g_df_fc_sc]
    mov rax,[rdx + rdi*8]
    ret
.null_fc2:
    xor eax,eax
    ret

df_get_l_fp8:
    cmp edi,DF_MAX_GPUS
    jae .null_l1
    cmp esi,DF_N_LAYER
    jae .null_l1
    cmp edx,6
    jae .null_l1
    imul eax,edi,DF_N_LAYER
    add eax,esi
    imul eax,eax,6
    add eax,edx
    lea rcx,[g_df_l_fp8]
    mov rax,[rcx + rax*8]
    ret
.null_l1:
    xor eax,eax
    ret

df_get_l_sc:
    cmp edi,DF_MAX_GPUS
    jae .null_l2
    cmp esi,DF_N_LAYER
    jae .null_l2
    cmp edx,6
    jae .null_l2
    imul eax,edi,DF_N_LAYER
    add eax,esi
    imul eax,eax,6
    add eax,edx
    lea rcx,[g_df_l_sc]
    mov rax,[rcx + rax*8]
    ret
.null_l2:
    xor eax,eax
    ret

; ============================================================================
; Internal: df_r_load_one_kernel(edi=kid, rsi=dir_cstr, edx=n_gpus) -> rax (0 ok, <0 err)
; Loads a single gfx1250 kernel binary and replicates it into KFD_ALLOC_GTT_EXEC
; across all n_gpus.
; ============================================================================
df_r_load_one_kernel:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov ebx,edi                 ; kid
    mov r12,rsi                 ; dir_cstr
    mov r13d,edx                ; n_gpus

    ; Build path: dir_cstr + df_kern_names[kid]
    lea rdi,[df_r_kpath_buf]
    mov rsi,r12
    call df_r_strcpy
    mov rdi,rax
    lea r8,[df_kern_names]
    mov rsi,[r8 + rbx*8]
    call df_r_strcpy

    ; openat(AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0)
    mov edi,AT_FDCWD
    lea rsi,[df_r_kpath_buf]
    mov edx,O_RDONLY | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err_open
    mov r15,rax                 ; fd

    ; fstat(fd, &df_r_stat_buf)
    mov edi,r15d
    lea rsi,[df_r_stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .err_close
    mov rbp,[df_r_stat_buf + STAT_ST_SIZE_OFF]
    cmp rbp,256
    jb .err_close

    ; Allocate exec VRAM on GPU 0 (+4096 B guard pad for gfx1250 I-cache prefetcher) and read binary
    xor edi,edi
    lea rsi,[rbp + 4096]
    mov edx,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_close
    mov r14,rax                 ; gpu0_va

    mov edi,r15d
    mov rsi,r14
    mov rdx,rbp
    mov eax,SYS_read
    syscall
    cmp rax,rbp
    jne .err_close

    ; Close fd
    mov edi,r15d
    mov eax,SYS_close
    syscall

    ; Save GPU 0 desc_va
    lea r9,[g_df_kern_va]
    mov [r9 + rbx*8],r14

    ; Replicate binary to GPUs 1..n_gpus-1
    mov r15d,1
.rep_lp:
    cmp r15d,r13d
    jge .ok
    mov edi,r15d
    lea rsi,[rbp + 4096]
    mov edx,(KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_alloc

    mov rdi,rax
    mov rsi,r14
    mov rcx,rbp
    rep movsb

    imul edx,r15d,DF_KID_COUNT
    add edx,ebx
    lea r9,[g_df_kern_va]
    mov [r9 + rdx*8],rax
    inc r15d
    jmp .rep_lp

.ok:
    xor eax,eax
    jmp .ret
.err_close:
    mov edi,r15d
    mov eax,SYS_close
    syscall
.err_open:
.err_alloc:
    mov rax,-2
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; df_init(rdi = model_dir, esi = n_gpus, rdx = muse_kern_dir, rcx = df_kern_dir)
; -> rax (0 ok, <0 error)
; ============================================================================
df_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40

    mov [rsp+0],rdi             ; model_dir
    mov [rsp+8],rdx             ; muse_kern_dir
    mov [rsp+16],rcx            ; df_kern_dir

    ; Validate n_gpus in [1..8]
    cmp esi,1
    jl .err_inval
    cmp esi,DF_MAX_GPUS
    jg .err_inval
    mov r12d,esi                ; r12d = n_gpus
    mov [g_df_n_gpus],r12d

    ; Compute derived TP shard geometry
    mov eax,DF_N_HEAD
    xor edx,edx
    div r12d
    mov [g_df_q_per_gpu],eax
    shl eax,7                   ; * 128
    mov [g_df_q_dim_pg],eax

    mov eax,DF_N_KV_HEAD
    xor edx,edx
    div r12d
    mov [g_df_kv_per_gpu],eax
    shl eax,7                   ; * 128
    mov [g_df_kv_dim_pg],eax

    mov eax,DF_INTER
    xor edx,edx
    div r12d
    mov [g_df_inter_pg],eax

    mov eax,DF_VOCAB
    xor edx,edx
    div r12d
    mov [g_df_vocab_pg],eax

    mov eax,DF_FC_IN
    xor edx,edx
    div r12d
    mov [g_df_fc_k_pg],eax

    mov eax,DF_HIDDEN
    xor edx,edx
    div r12d
    mov [g_df_conv_k_pg],eax

    ; 1. Load TP-sharded BF16 DFlash2 safetensors (4 shards, ~9.2 GiB -> ~1.15 GiB/GPU)
    mov rdi,[rsp+0]
    mov esi,r12d
    mov edx,DF_N_SHARDS
    call df_st_load_model_dir
    test rax,rax
    js .ret

    ; Print safetensors summary
    mov edi,r12d
    call df_st_print_stats

    ; In --dry-run mode, skip KFD VRAM/P2P & kernel uploads
    cmp dword [g_df_dry_run],0
    jne .ok

    ; 2. Load shared muse_spark kernels (0..11) from muse_kern_dir
    xor ebx,ebx
.ld_muse:
    cmp ebx,DF_KID_MUSE_COUNT
    jge .ld_df
    mov edi,ebx
    mov rsi,[rsp+8]
    mov edx,r12d
    call df_r_load_one_kernel
    test rax,rax
    jns .ld_muse_next
    ; Allow k_allreduce_4gpu to be missing if n_gpus != 4, and k_allreduce_8gpu if n_gpus != 8.
    ; Allow optional fast-path kernels (n128_tdm, lamport_ar8_b128) to fall back gracefully.
    cmp ebx,DF_KID_ALLREDUCE_4GPU
    je .ld_muse_chk4
    cmp ebx,DF_KID_ALLREDUCE_8GPU
    je .ld_muse_chk8
    cmp ebx,DF_KID_GEMM_BF16_N128_TDM
    je .ld_muse_next
    cmp ebx,DF_KID_LAMPORT_AR_8GPU_B128
    je .ld_muse_next
    cmp ebx,DF_KID_EMBED_LOOKUP_B8
    je .ld_muse_next
    cmp ebx,DF_KID_RMSNORM_BF16_FUSED
    je .ld_muse_next
    cmp ebx,DF_KID_GEMM_BF16_N64_TDM3
    je .ld_muse_next
    jmp .err_kern
.ld_muse_chk4:
    cmp r12d,4
    je .err_kern
    jmp .ld_muse_next
.ld_muse_chk8:
    cmp r12d,8
    je .err_kern
.ld_muse_next:
    inc ebx
    jmp .ld_muse

    ; 3. Load DFlash2 kernels (k_df_gqa_128, k_df_dyn_conv, k_df_qk_norm_rope_128, optional k_df_swiglu_bf16)
.ld_df:
    mov ebx,DF_KID_MUSE_COUNT
.ld_df_lp:
    cmp ebx,DF_KID_COUNT
    jge .alloc_p2p
    mov edi,ebx
    mov rsi,[rsp+16]
    mov edx,r12d
    call df_r_load_one_kernel
    test rax,rax
    jns .ld_df_next
    cmp ebx,DF_KID_SWIGLU_BF16
    je .ld_df_next
    cmp ebx,DF_KID_GQA_MERGE_128
    je .ld_df_next
    cmp ebx,DF_KID_REDUCE_SPLITK_W8G
    je .ld_df_next
    cmp ebx,DF_KID_LAMPORT_AR_1HOP_W8G
    je .ld_df_next
    cmp ebx,DF_KID_DYN_CONV_RES_RMSNORM
    je .ld_df_next
    cmp ebx,DF_KID_GQA_128_W8G
    je .ld_df_next
    cmp ebx,DF_KID_LMHEAD_ARGMAX_W8G
    je .ld_df_next
    cmp ebx,DF_KID_GEMM_BF16_N128_TDM_SIG
    je .ld_df_next
    cmp ebx,DF_KID_QKV_NORM_ROPE_128
    je .ld_df_next
    cmp ebx,DF_KID_SWIGLU_GU_BF16
    je .ld_df_next
    cmp ebx,DF_KID_QUANT_BF16_TO_FP8
    je .ld_df_next
    cmp ebx,DF_KID_GEMM_FP8_N128_TDM_SIG
    je .ld_df_next
    cmp ebx,DF_KID_BF16_TO_FP8
    je .ld_df_next
    cmp ebx,DF_KID_RMSNORM_FP8
    je .ld_df_next
    cmp ebx,DF_KID_TAPS_F32_TO_FP8
    je .ld_df_next
    jmp .err_kern
.ld_df_next:
    inc ebx
    jmp .ld_df_lp

    ; 4. Allocate XGMI P2P AllReduce partial buffers (n_gpus * 2 * 256 KiB ping-pong)
    ; + 3-slot Lamport P2P inboxes (3 MiB/GPU on 8-GPU when k_lamport_ar_8gpu_b128 loaded)
    ; + GPU0 out
.alloc_p2p:
    xor ebx,ebx
.ar_lp:
    cmp ebx,r12d
    jge .ar_out
    mov edi,ebx
    mov rsi,(DF_AR_BYTES * 2)
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .err_oom
    lea rdx,[g_df_ar_partials]
    mov [rdx + rbx*8],rax

    cmp r12d,8
    jne .ar_lp_next
    cmp qword [g_df_kern_va + DF_KID_LAMPORT_AR_8GPU_B128 * 8],0
    je .ar_lp_next
    mov edi,ebx
    mov rsi,DF_LAMP_AR_INBOX_SZ
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .err_oom
    mov r8,rax
    mov rdi,r8
    mov eax,0x80008000
    mov ecx,(DF_LAMP_AR_INBOX_SZ / 4)
    rep stosd
    sfence
    lea rdx,[g_df_lamp_inboxes]
    mov [rdx + rbx*8],r8
.ar_lp_next:
    inc ebx
    jmp .ar_lp

.ar_out:
    xor edi,edi
    mov rsi,DF_AR_BYTES
    call kfd_mgpu_alloc_vram_p2p
    test rax,rax
    jz .err_oom
    mov [g_df_ar_out],rax

    ; 5. Allocate coherent uncached GTT barrier flags & argmax buffers
    mov rdi,4096
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .err_oom
    mov [g_df_barrier_flags],rax
    mov rdi,rax
    xor eax,eax
    mov ecx,8
    rep stosq
    sfence
    mov dword [g_df_barrier_step],0
    mov dword [g_df_committed_pos],0
    mov dword [g_df_ar_slot],0
    mov dword [g_df_lamp_slot],0
    mov dword [g_df_lamp_slot_b16],0
    mov dword [g_df_cur_M],DF_BLOCK_SIZE
    mov dword [g_df_ib_recording],0
    mov dword [g_df_ib_rec_slot],0
    lea rdi,[g_df_ib_ready]
    mov qword [rdi + 0],0
    mov qword [rdi + 8],0
    mov qword [rdi + 16],0

    mov rdi,4096
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .err_oom
    mov [g_df_argmax_vals],rax
    add rax,512
    mov [g_df_argmax_ids],rax

    ; Zero bar=0 pipelining state
    lea rdi,[g_df_pipe_cnt]
    xor eax,eax
    mov ecx,128
    rep stosd
    mov dword [g_df_pipe_active],0
    mov qword [g_df_sig_ptr],0
    mov qword [g_df_wait_ptr],0
    mov dword [g_df_wait_cnt],0
    mov dword [g_df_ar_pipe_stage],-1
    mov dword [g_df_ar_pipe_waves],0
    mov dword [g_df_ar_sig_stage],-1

    ; Compute per-layer KV ring plane bytes = 2048 * kv_per_gpu * 128 * 4
    mov r15d,[g_df_kv_per_gpu]
    shl r15,9                   ; * 512 (128 F32s/head)
    shl r15,11                  ; * 2048 (DF_SLIDING_WINDOW) -> 1 MiB (TP8) / 2 MiB (TP4)

    ; 6. Per-GPU workspace + Split-K partials + kernarg ring + 5-layer KV rings + lm_head
    xor ebx,ebx
.gpu_lp:
    cmp ebx,r12d
    jge .ok

    mov edi,ebx
    call df_r_get_ws
    mov rbp,rax                 ; DfGpuWs*

    ; 6a. Workspace slab (DF_WS_ALLOC_BYTES public VRAM, includes DF_WS_TAPS_CTX)
    mov edi,ebx
    mov rsi,DF_WS_ALLOC_BYTES
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_oom
    mov [rbp + DfGpuWs.ws_base],rax

    ; 6a2. Allocate 8 KiB per-GPU bar=0 atomic completion counter slab (128 stages x 64B)
    mov edi,ebx
    mov rsi,8192
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_oom
    lea rdx,[g_df_pipe_flags]
    mov [rdx + rbx*8],rax
    mov rdi,rax
    xor eax,eax
    mov ecx,(8192 / 8)
    rep stosq
    mov rax,[rbp + DfGpuWs.ws_base]

    ; Zero DF_WS_TAPS_BF16 (16 rows), DF_WS_CONV_DYN (128 KiB), and DF_WS_TAPS_CTX (1.25 MiB)
    mov rdi,rax
    add rdi,DF_WS_CONV_DYN
    xor eax,eax
    mov ecx,(131072 / 8)
    rep stosq

    mov rdi,[rbp + DfGpuWs.ws_base]
    add rdi,DF_WS_TAPS_CTX
    xor eax,eax
    mov ecx,(DF_WS_TAPS_CTX_BYTES / 8)
    rep stosq

    mov rdi,[rbp + DfGpuWs.ws_base]
    mov ecx,[g_df_fc_k_pg]
    shl ecx,2                   ; * 16 * 2 / 8 = fc_k_pg * 4 qwords
    xor eax,eax
    rep stosq

    ; 6b. Split-K partials scratch (DF_SK_PARTIALS_SZ)
    mov edi,ebx
    mov rsi,DF_SK_PARTIALS_SZ
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_oom
    mov [rbp + DfGpuWs.sk_partials],rax

    ; 6c. VRAM kernarg ring (DF_KERNARG_POOL_SZ, HIP_FORCE_DEV_KERNARG=1!)
    mov edi,ebx
    mov rsi,DF_KERNARG_POOL_SZ
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_oom
    mov [rbp + DfGpuWs.kernargs],rax
    mov qword [rbp + DfGpuWs.ka_cursor],0

    ; 6c2. 6-slot PM4 IB replay slabs (8-GPU production path: 192 KiB kernargs + 768 KiB IBs / GPU)
    cmp r12d,8
    jne .skip_ib_alloc
    mov edi,ebx
    mov rsi,(DF_IB_SLOTS * DF_IB_KA_SLOT_SZ)
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_oom
    lea rdx,[g_df_ib_ka_base]
    mov [rdx + rbx*8],rax

    xor r13d,r13d               ; slot = 0..5
.ib_alloc_lp:
    cmp r13d,DF_IB_SLOTS
    jge .skip_ib_alloc
    mov edi,ebx
    mov rsi,DF_IB_MAX_BYTES
    call kfd_mgpu_ib_alloc
    test rax,rax
    jz .err_oom
    mov ecx,r13d
    shl ecx,3                   ; slot * 8
    add ecx,ebx                 ; slot * 8 + g
    lea rdx,[g_df_ib_va]
    mov [rdx + rcx*8],rax
    lea rdx,[g_df_ib_dw]
    mov dword [rdx + rcx*4],0
    inc r13d
    jmp .ib_alloc_lp
.skip_ib_alloc:

    ; 6d. 5-layer sliding-window F32 K/V ring buffers (5 * 2 * r15 bytes)
    mov rsi,r15
    imul rsi,rsi,(DF_N_LAYER * 2)
    mov edi,ebx
    mov edx,KFD_ALLOC_VRAM
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_oom
    mov r13,rax                 ; kv_base
    xor r14d,r14d               ; il = 0..4
.kv_lp:
    cmp r14d,DF_N_LAYER
    jge .chk_lmhead
    mov edi,ebx
    mov esi,r14d
    call df_st_get_layer
    mov [rax + DFlashLayer.k_ring],r13
    add r13,r15
    mov [rax + DFlashLayer.v_ring],r13
    add r13,r15
    inc r14d
    jmp .kv_lp

    ; 6e. Standalone fallback: if g_df_lm_head[g] not bound by target model,
    ; allocate real-sized TP-sharded BF16 lm_head [vocab_pg, 8192] in VRAM.
.chk_lmhead:
    lea r8,[g_df_lm_head]
    cmp qword [r8 + rbx*8],0
    jne .next_gpu
    mov eax,[g_df_vocab_pg]
    shl rax,14                  ; * 8192 * 2 bytes (BF16)
    mov edi,ebx
    mov rsi,rax
    mov edx,KFD_ALLOC_VRAM
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err_oom
    lea r8,[g_df_lm_head]
    mov [r8 + rbx*8],rax

.next_gpu:
    inc ebx
    jmp .gpu_lp

.ok:
    ; Quantize DFlash2 draft weights (fc + 5 layers) + shared lm_head BF16 -> OCP FP8 E4M3 on GPU
    cmp dword [g_df_dry_run],0
    jne .ok_ret
    mov edi,r12d
    call df_quant_all_weights
    test rax,rax
    js .ret
    call df_ensure_lm_fp8
    test rax,rax
    js .ret
.ok_ret:
    xor eax,eax
    jmp .ret
.err_inval:
    mov rax,-22
    jmp .ret
.err_kern:
    mov rax,-2
    jmp .ret
.err_oom:
    mov rax,-12
.ret:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: Load-time GPU BF16 -> OCP FP8 E4M3 Weight Quantization Helpers
; ============================================================================

; df_quant_mat_fp8(edi=gpu, rsi=in_bf16, edx=N, ecx=K) -> rax=fp8_va (0 on err/skip), rdx=scale_va
df_quant_mat_fp8:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov ebx,edi                 ; gpu
    mov r12,rsi                 ; in_bf16
    mov r13d,edx                ; N
    mov r14d,ecx                ; K
    xor eax,eax
    xor edx,edx
    test r12,r12
    jz .ret

    mov edi,ebx
    mov esi,DF_KID_QUANT_BF16_TO_FP8
    call df_r_get_kern
    test rax,rax
    jz .ret
    mov r15,rax                 ; quant kern_va

    ; Alloc single VRAM slab: fp8_bytes (64B aligned) + N*4 scale bytes
    mov rax,r13
    imul rax,r14                ; N * K
    add rax,63
    and rax,~63
    mov rbp,rax                 ; scale_off = align64(N * K)
    mov rcx,r13
    shl rcx,2                   ; N * 4
    add rcx,63
    and rcx,~63
    mov edi,ebx                 ; FP8 drafter arena (df_fp8_arena.asm, on unless PLASM_DF_FP8_ARENA=0): carve W + scales
    mov rsi,rbp
    mov rdx,rcx
    call df_arena_carve         ; rax = 0: arena off/closed/full -> original path (rcx, rbp preserved)
    test rax,rax
    jz .fp8_alloc
    push rax                    ; save fp8_va (arena)
    mov rbp,rdx                 ; rbp = scale_va (scale BO)
    jmp .fp8_have
.fp8_alloc:
    lea rsi,[rbp + rcx]         ; total_bytes
    mov edi,ebx
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .ret_zero
    push rax                    ; save fp8_va
    add rbp,rax                 ; rbp = scale_va
.fp8_have:

    mov edi,ebx
    mov esi,32
    call df_r_alloc_ka
    pop r8                      ; r8 = fp8_va
    mov [rax + 0x00],r8         ; out_fp8
    mov [rax + 0x08],rbp        ; out_scale
    mov [rax + 0x10],r12        ; in_bf16
    mov [rax + 0x18],r13d       ; N
    mov [rax + 0x1C],r14d       ; K

    push r8
    mov ecx,r13d
    shl ecx,5                   ; grid_x = N * 32
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar
    pop rax                     ; rax = fp8_va
    mov rdx,rbp                 ; rdx = scale_va
    jmp .ret

.ret_zero:
    xor eax,eax
    xor edx,edx
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; df_quant_all_weights(edi = n_gpus) -> rax (0 ok/no-op, KFD_ERR_WAIT_TIMEOUT on sync failure)
; Quantizes fc + all 5 layers' 6 GEMM weight matrices BF16 -> OCP FP8 E4M3 on all GPUs.
df_quant_all_weights:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; n_gpus
    ; Require quant kernel, fp8 WMMA GEMM kernel, AND bf16_to_fp8 kernel
    cmp qword [g_df_kern_va + DF_KID_QUANT_BF16_TO_FP8 * 8],0
    je .done_ok
    cmp qword [g_df_kern_va + DF_KID_GEMM_FP8_N128_TDM_SIG * 8],0
    je .done_ok
    cmp qword [g_df_kern_va + DF_KID_BF16_TO_FP8 * 8],0
    je .done_ok

    ; Zero tables
    lea rdi,[g_df_fc_fp8]
    xor eax,eax
    mov ecx,(DF_MAX_GPUS * 5 + DF_MAX_GPUS * DF_N_LAYER * 12)
    rep stosq

    xor ebx,ebx                 ; g = 0..n_gpus-1
.q_gpu:
    cmp ebx,r12d
    jge .q_sync
    mov edi,ebx                 ; open this GPU's FP8 drafter arena (df_fp8_arena.asm)
    call df_arena_begin

    ; 1. Quantize fc.weight [DF_HIDDEN, fc_k_pg]
    lea r8,[g_df_fc]
    mov rsi,[r8 + rbx*8]
    mov edi,ebx
    mov edx,DF_HIDDEN
    mov ecx,[g_df_fc_k_pg]
    call df_quant_mat_fp8
    lea r8,[g_df_fc_fp8]
    mov [r8 + rbx*8],rax
    lea r8,[g_df_fc_sc]
    mov [r8 + rbx*8],rdx

    ; 2. Quantize 5 layers x 6 matrices
    xor r14d,r14d               ; il = 0..4
.q_layer:
    cmp r14d,DF_N_LAYER
    jge .q_next_gpu

    mov edi,ebx
    mov esi,r14d
    call df_st_get_layer
    mov r15,rax                 ; DFlashLayer*

    ; Base slot index = (g * 5 + il) * 6 -> r13
    imul r13d,ebx,DF_N_LAYER
    add r13d,r14d
    imul r13d,r13d,6

    ; idx 0: attn_conv_proj [2048, 8192]
    mov edi,ebx
    mov rsi,[r15 + DFlashLayer.attn_conv_proj]
    mov edx,DF_CONV_PROJ_OUT
    mov ecx,DF_HIDDEN
    call df_quant_mat_fp8
    lea r8,[g_df_l_fp8]
    mov [r8 + r13*8 + 0*8],rax
    lea r8,[g_df_l_sc]
    mov [r8 + r13*8 + 0*8],rdx

    ; idx 1: qkv_proj [q_dim_pg + 2*kv_dim_pg, 8192]
    mov edi,ebx
    mov rsi,[r15 + DFlashLayer.qkv_proj]
    mov edx,[g_df_kv_dim_pg]
    shl edx,1
    add edx,[g_df_q_dim_pg]
    mov ecx,DF_HIDDEN
    call df_quant_mat_fp8
    lea r8,[g_df_l_fp8]
    mov [r8 + r13*8 + 1*8],rax
    lea r8,[g_df_l_sc]
    mov [r8 + r13*8 + 1*8],rdx

    ; idx 2: o_proj [8192, q_dim_pg]
    mov edi,ebx
    mov rsi,[r15 + DFlashLayer.o_proj]
    mov edx,DF_HIDDEN
    mov ecx,[g_df_q_dim_pg]
    call df_quant_mat_fp8
    lea r8,[g_df_l_fp8]
    mov [r8 + r13*8 + 2*8],rax
    lea r8,[g_df_l_sc]
    mov [r8 + r13*8 + 2*8],rdx

    ; idx 3: mlp_conv_proj [2048, 8192]
    mov edi,ebx
    mov rsi,[r15 + DFlashLayer.mlp_conv_proj]
    mov edx,DF_CONV_PROJ_OUT
    mov ecx,DF_HIDDEN
    call df_quant_mat_fp8
    lea r8,[g_df_l_fp8]
    mov [r8 + r13*8 + 3*8],rax
    lea r8,[g_df_l_sc]
    mov [r8 + r13*8 + 3*8],rdx

    ; idx 4: gate_up_proj [2*inter_pg, 8192]
    mov edi,ebx
    mov rsi,[r15 + DFlashLayer.gate_up_proj]
    mov edx,[g_df_inter_pg]
    shl edx,1
    mov ecx,DF_HIDDEN
    call df_quant_mat_fp8
    lea r8,[g_df_l_fp8]
    mov [r8 + r13*8 + 4*8],rax
    lea r8,[g_df_l_sc]
    mov [r8 + r13*8 + 4*8],rdx

    ; idx 5: down_proj [8192, inter_pg]
    mov edi,ebx
    mov rsi,[r15 + DFlashLayer.down_proj]
    mov edx,DF_HIDDEN
    mov ecx,[g_df_inter_pg]
    call df_quant_mat_fp8
    lea r8,[g_df_l_fp8]
    mov [r8 + r13*8 + 5*8],rax
    lea r8,[g_df_l_sc]
    mov [r8 + r13*8 + 5*8],rdx

    inc r14d
    jmp .q_layer

.q_next_gpu:
    mov edi,ebx                 ; close it and log "[df] FP8 arena: ..."
    call df_arena_end
    inc ebx
    jmp .q_gpu

.q_sync:
    call kfd_mgpu_sync_all
    test rax,rax
    js .err_wait
.done_ok:
    xor eax,eax
    jmp .done
.err_wait:
    ; Do not expose uncompleted FP8 weight pointers (and do not reuse/free VRAM buffers)
    lea rdi,[g_df_fc_fp8]
    xor eax,eax
    mov ecx,(DF_MAX_GPUS * 5 + DF_MAX_GPUS * DF_N_LAYER * 12)
    rep stosq
    mov rax,KFD_ERR_WAIT_TIMEOUT
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; df_ensure_lm_fp8 -> rax (0 ok/already-ready/no-op, KFD_ERR_WAIT_TIMEOUT on sync failure)
; Lazily quantizes g_df_lm_head[0..n_gpus-1] -> g_df_lm_fp8[] / g_df_lm_sc[] ONCE whenever
; g_df_lm_head[0] changes (covers both standalone init and target df_set_lm_head!).
df_ensure_lm_fp8:
    push rbx
    push r12
    sub rsp,136                 ; [rsp+0..63]=tmp_fp8[8], [rsp+64..127]=tmp_sc[8], 16B aligned
    cmp qword [g_df_kern_va + DF_KID_QUANT_BF16_TO_FP8 * 8],0
    je .done_ok
    cmp qword [g_df_kern_va + DF_KID_GEMM_FP8_N128_TDM_SIG * 8],0
    je .done_ok
    mov rax,[g_df_lm_head]
    test rax,rax
    jz .done_ok
    cmp rax,[g_df_lm_fp8_src]
    je .done_ok

    mov r12d,[g_df_n_gpus]
    cmp r12d,1
    jl .done_ok
    cmp r12d,DF_MAX_GPUS
    jg .done_ok
    xor ebx,ebx
.lmq_lp:
    cmp ebx,r12d
    jge .lmq_sync
    lea r8,[g_df_lm_head]
    mov rsi,[r8 + rbx*8]
    mov edi,ebx
    mov edx,[g_df_vocab_pg]
    mov ecx,DF_HIDDEN
    call df_quant_mat_fp8
    mov [rsp + rbx*8],rax
    mov [rsp + 64 + rbx*8],rdx
    inc ebx
    jmp .lmq_lp
.lmq_sync:
    call kfd_mgpu_sync_all
    test rax,rax
    js .err_wait
    ; Publish LM-head FP8 cache and mark ready ONLY AFTER sync succeeds
    xor ebx,ebx
.lmq_pub:
    cmp ebx,r12d
    jge .done_ok
    mov rax,[rsp + rbx*8]
    lea r8,[g_df_lm_fp8]
    mov [r8 + rbx*8],rax
    mov rdx,[rsp + 64 + rbx*8]
    lea r8,[g_df_lm_sc]
    mov [r8 + rbx*8],rdx
    lea r8,[g_df_lm_head]
    mov rsi,[r8 + rbx*8]
    lea r9,[g_df_lm_fp8_src]
    mov [r9 + rbx*8],rsi
    inc ebx
    jmp .lmq_pub
.done_ok:
    xor eax,eax
    jmp .done
.err_wait:
    mov rax,KFD_ERR_WAIT_TIMEOUT
.done:
    add rsp,136
    pop r12
    pop rbx
    ret

; df_disp_quant_act_fp8(edi=gpu, rsi=out_fp8, rdx=out_scale, rcx=in_bf16, r8d=M, r9d=K) -> void
df_disp_bf16_to_fp8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],edi
    mov [rsp+8],rsi
    mov [rsp+16],rdx
    mov r12,rcx
    mov r14d,r8d                ; M
    mov r15d,r9d                ; K

    mov edi,[rsp+0]
    mov esi,DF_KID_BF16_TO_FP8
    call df_r_get_kern
    test rax,rax
    jz .done
    mov r13,rax

    mov edi,[rsp+0]
    mov esi,32
    call df_r_alloc_ka
    mov rdx,[rsp+8]
    mov [rax + 0x00],rdx        ; out_fp8
    mov rdx,[rsp+16]
    mov [rax + 0x08],rdx        ; out_scale
    mov [rax + 0x10],r12        ; in_bf16
    mov [rax + 0x18],r14d       ; M
    mov [rax + 0x1C],r15d       ; K

    mov ecx,r14d
    shl ecx,8                   ; grid_x = M * 256
    mov edi,[rsp+0]
    mov rsi,r13
    mov rdx,rax
    mov r8d,256
    mov r9d,32
    call kfd_mgpu_enqueue
.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; df_sel_layer_w(edi=gpu, esi=il, edx=mat_idx, rcx=bf16_fb) -> rcx=w_ptr (arms g_df_fp8_scale_ptr)
df_sel_layer_w:
    imul eax,edi,DF_N_LAYER
    add eax,esi
    imul eax,eax,6
    add eax,edx
    lea r8,[g_df_l_fp8]
    mov r9,[r8 + rax*8]
    test r9,r9
    jz .bf16
    lea r8,[g_df_l_sc]
    mov r8,[r8 + rax*8]
    mov [g_df_fp8_scale_ptr],r8
    mov rcx,r9
    ret
.bf16:
    mov qword [g_df_fp8_scale_ptr],0
    ret

; ============================================================================
; Internal: df_xgmi_barrier_all -> rax (0 ok, <0 err)
; Zero-host-sync device-side XGMI barrier across all active GPUs.
; ============================================================================
df_xgmi_barrier_all:
    push rbx
    push r12
    push r13

    mov r12d,[g_df_barrier_step]
    inc r12d
    mov [g_df_barrier_step],r12d

    xor ebx,ebx
.lp:
    cmp ebx,[g_df_n_gpus]
    jge .kick

    mov edi,ebx
    mov esi,DF_KID_XGMI_BARRIER
    call df_r_get_kern
    test rax,rax
    jz .err
    mov r13,rax

    ; 24B kernarg: +00 flags_va, +08 my_rank, +0C step_id, +10 n_gpus, +14 pad
    mov edi,ebx
    mov esi,24
    call df_r_alloc_ka
    mov rdx,[g_df_barrier_flags]
    mov [rax + 0x00],rdx
    mov [rax + 0x08],ebx
    mov [rax + 0x0C],r12d
    mov ecx,[g_df_n_gpus]
    mov [rax + 0x10],ecx
    mov dword [rax + 0x14],0

    mov edi,ebx
    mov rsi,r13
    mov rdx,rax
    mov ecx,32
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue_sys

    inc ebx
    jmp .lp

.kick:
    ; Deferred kick: df_draft_block enqueues all GPUs symmetrically and kicks once at .lm_sync
    xor eax,eax
    jmp .ret
.err:
    mov rax,-1
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_allreduce(edi = n_elems) -> rax (0 ok, <0 err)
; Zero-host-sync Symmetric Local-Dest XGMI AllReduce:
; 1. 1x df_xgmi_barrier_all (flushes L2 on all GPUs + syncs partials ready)
; 2. On ALL n_gpus GPUs, enqueues 256-WG k_allreduce_8gpu / k_allreduce_4gpu
; via kfd_mgpu_enqueue_sys into each GPU's LOCAL ws_base + DF_WS_AR_LOCAL
; 3. Flips ping-pong slot g_df_ar_slot ^= 1 (zero WAR hazard, ZERO Barrier #2!)
; Subsequent local consumers (hidden_norm, k_df_dyn_conv) read DF_WS_AR_LOCAL
; with use_sys=0 (standard kfd_mgpu_enqueue, 100% local L2/HBM4).
; ============================================================================
df_allreduce:
    mov esi,1                   ; split_k = 1 (read g_df_ar_partials[g] + ping-pong)
df_allreduce_sk:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24

    mov r12d,edi                ; n_elems (65536 for B=8, hidden=8192)
    mov [rsp+8],esi             ; split_k (1 = normal ar_partials, >=2 = ws.sk_partials)
    xor r13d,r13d               ; ping-pong byte offset into g_df_ar_partials[]
    cmp dword [g_df_ar_slot],0
    je .ar_off_ok
    mov r13d,DF_AR_BYTES
.ar_off_ok:

    cmp dword [g_df_n_gpus],8
    je .ar8
    cmp dword [g_df_n_gpus],4
    je .ar4
    jmp .cpu_fb

.ar8:
    ; Fast path: Zero-Barrier 8-GPU Lamport B128 Push-Memory AllReduce
    ; Prefer 8-WG 1-Hop Direct 7-Peer Lamport AR (+ optional fused Split-K),
    ; fallback to 128-WG 2-level k_lamport_ar_8gpu_b128.
    cmp qword [g_df_lamp_inboxes],0
    je .ar8_legacy
    mov dword [rsp+12],0        ; use_1hop_w8g = 0
    xor edi,edi
    mov esi,DF_KID_LAMPORT_AR_1HOP_W8G
    call df_r_get_kern
    test rax,rax
    jz .ar8_try_b128
    mov dword [rsp+12],1        ; use_1hop_w8g = 1
    jmp .ar8_chk_n
.ar8_try_b128:
    cmp dword [rsp+8],1
    jg .ar8_legacy
    xor edi,edi
    mov esi,DF_KID_LAMPORT_AR_8GPU_B128
    call df_r_get_kern
    test rax,rax
    jz .ar8_legacy
.ar8_chk_n:

    cmp r12d,(DF_BLOCK_SIZE * DF_HIDDEN)
    je .ar8_lamp_b8
    cmp r12d,(DF_MAX_BLOCK * DF_HIDDEN)
    je .ar8_lamp_b16
    jmp .ar8_legacy

.ar8_lamp_b8:
    lea r10,[g_df_lamp_slot]
    xor r11d,r11d               ; ring_base_off = 0x000000
    mov r9d,0x100000            ; slot_stride = 8 * 65536 * 2 = 1 MiB
    jmp .ar8_lamp_go

.ar8_lamp_b16:
    lea r10,[g_df_lamp_slot_b16]
    mov r11d,DF_LAMP_B8_RING_SZ ; ring_base_off = 0x300000 (after 3 MiB B=8 ring)
    mov r9d,0x200000            ; slot_stride = 8 * 131072 * 2 = 2 MiB

.ar8_lamp_go:
    ; Advance 3-slot Lamport ring: cur = *r10, clr = (cur + 2) % 3, next = (cur + 1) % 3
    mov eax,[r10]
    mov ecx,eax
    inc ecx
    cmp ecx,3
    jb .lamp_next_ok
    xor ecx,ecx
.lamp_next_ok:
    mov [r10],ecx
    lea edx,[rax - 1]
    test eax,eax
    jnz .lamp_clr_ok
    mov edx,2
.lamp_clr_ok:
    imul eax,r9d                ; cur * slot_stride
    add eax,r11d                ; cur_slot_bytes
    imul edx,r9d                ; clr * slot_stride
    add edx,r11d                ; clr_slot_bytes
    mov [rsp+0],eax
    mov [rsp+4],edx

    xor ebx,ebx                 ; g = 0..7
.ar8_lamp_lp:
    cmp ebx,8
    jge .ar8_done

    mov edi,ebx
    mov esi,DF_KID_LAMPORT_AR_8GPU_B128
    cmp dword [rsp+12],0
    je .ar8_get_k
    mov esi,DF_KID_LAMPORT_AR_1HOP_W8G
.ar8_get_k:
    call df_r_get_kern
    test rax,rax
    jz .cpu_fb
    mov r14,rax

    mov edi,ebx
    call df_r_get_ws
    mov r15,[rax + DfGpuWs.ws_base]
    add r15,DF_WS_AR_LOCAL
    mov rbp,[rax + DfGpuWs.sk_partials]

    ; 120B kernarg: +00..+5C base, +60 wait_ptr, +68 wait_cnt, +70 sig_flag_ptr
    mov edi,ebx
    mov esi,120
    call df_r_alloc_ka
    mov qword [rax + 0x60],0
    mov qword [rax + 0x68],0
    mov qword [rax + 0x70],0
    mov [rsp+16],rax            ; save ka ptr
    cmp dword [rsp+12],0
    je .ar8_ka_pipe_done
    mov esi,[g_df_ar_pipe_stage]
    cmp esi,0
    jl .ar8_ka_sig_chk
    mov edi,ebx
    mov edx,[g_df_ar_pipe_waves]
    call df_pipe_set_wait
    mov rax,[rsp+16]
    mov rdx,[g_df_wait_ptr]
    mov [rax + 0x60],rdx
    mov edx,[g_df_wait_cnt]
    mov [rax + 0x68],edx
    mov qword [g_df_wait_ptr],0
.ar8_ka_sig_chk:
    mov esi,[g_df_ar_sig_stage]
    cmp esi,0
    jl .ar8_ka_pipe_done
    mov edi,ebx
    call df_pipe_set_sig
    mov rax,[rsp+16]
    mov rdx,[g_df_sig_ptr]
    mov [rax + 0x70],rdx
    mov qword [g_df_sig_ptr],0
.ar8_ka_pipe_done:
    mov rax,[rsp+16]
    mov [rax + 0x00],r15
    cmp dword [rsp+8],2
    jae .ar8_in_sk
    lea r8,[g_df_ar_partials]
    mov r9,[r8 + rbx*8]
    add r9,r13
    jmp .ar8_in_ok
.ar8_in_sk:
    mov r9,rbp                  ; fused Split-K: read ws.sk_partials[g] directly!
.ar8_in_ok:
    mov [rax + 0x08],r9
    lea r8,[g_df_lamp_inboxes]
    mov r9,[r8 + 0*8]
    mov [rax + 0x10],r9
    mov r9,[r8 + 1*8]
    mov [rax + 0x18],r9
    mov r9,[r8 + 2*8]
    mov [rax + 0x20],r9
    mov r9,[r8 + 3*8]
    mov [rax + 0x28],r9
    mov r9,[r8 + 4*8]
    mov [rax + 0x30],r9
    mov r9,[r8 + 5*8]
    mov [rax + 0x38],r9
    mov r9,[r8 + 6*8]
    mov [rax + 0x40],r9
    mov r9,[r8 + 7*8]
    mov [rax + 0x48],r9
    mov ecx,r12d
    mov edx,[rsp+8]
    cmp edx,2
    jb .ar8_n_ok
    shl edx,24
    or ecx,edx
.ar8_n_ok:
    mov [rax + 0x50],ecx
    mov [rax + 0x54],ebx
    mov edx,[rsp+0]
    mov [rax + 0x58],edx
    mov edx,[rsp+4]
    mov [rax + 0x5C],edx

    cmp dword [rsp+12],0
    je .ar8_enq_b128
    ; 16-WG 2-Level Launch: block_x = 512, grid_x = (N / 4096) * 512 = N >> 3, lds_bytes = 0
    mov ecx,r12d
    shr ecx,3
    mov r8d,512
    jmp .ar8_do_enq
.ar8_enq_b128:
    ; Legacy 128-WG Launch: block_x = 64, grid_x = (N / 512) * 64 = N >> 3, lds_bytes = 0
    mov ecx,r12d
    shr ecx,3
    mov r8d,64
.ar8_do_enq:
    mov edi,ebx
    mov rsi,r14
    mov rdx,rax
    xor r9d,r9d
    cmp qword [rax + 0x60],0
    jne .ar8_enq_nb
    cmp qword [rax + 0x70],0
    jne .ar8_enq_norel
    call kfd_mgpu_enqueue
    jmp .ar8_enq_done
.ar8_enq_norel:
    call kfd_mgpu_enqueue_norel
    jmp .ar8_enq_done
.ar8_enq_nb:
    cmp qword [rax + 0x70],0
    jne .ar8_enq_nb_norel
    call kfd_mgpu_enqueue_nobar
    jmp .ar8_enq_done
.ar8_enq_nb_norel:
    call kfd_mgpu_enqueue_nobar_norel
.ar8_enq_done:

    inc ebx
    jmp .ar8_lamp_lp

.ar8_legacy:
    xor edi,edi
    mov esi,DF_KID_ALLREDUCE_8GPU
    call df_r_get_kern
    test rax,rax
    jz .cpu_fb

    ; Barrier #1: ensure all 8 GPUs flushed their partial sums to XGMI HBM4
    call df_xgmi_barrier_all
    test rax,rax
    js .cpu_fb

    ; Symmetric 256-WG local-dest k_allreduce_8gpu on ALL 8 GPUs (ZERO Barrier #2!)
    xor ebx,ebx                 ; g = 0..7
.ar8_lp:
    cmp ebx,8
    jge .ar8_done

    mov edi,ebx
    mov esi,DF_KID_ALLREDUCE_8GPU
    call df_r_get_kern
    test rax,rax
    jz .cpu_fb
    mov r14,rax                 ; desc_va on GPU g

    mov edi,ebx
    call df_r_get_ws
    mov r15,[rax + DfGpuWs.ws_base]
    add r15,DF_WS_AR_LOCAL      ; local dest on GPU g

    ; 80B kernarg: +00 out (local), +08..+40 p0..p7 (+r13), +48 N, +4C pad
    mov edi,ebx
    mov esi,80
    call df_r_alloc_ka
    mov [rax + 0x00],r15
    lea r8,[g_df_ar_partials]
    mov r9,[r8 + 0*8]
    add r9,r13
    mov [rax + 0x08],r9
    mov r9,[r8 + 1*8]
    add r9,r13
    mov [rax + 0x10],r9
    mov r9,[r8 + 2*8]
    add r9,r13
    mov [rax + 0x18],r9
    mov r9,[r8 + 3*8]
    add r9,r13
    mov [rax + 0x20],r9
    mov r9,[r8 + 4*8]
    add r9,r13
    mov [rax + 0x28],r9
    mov r9,[r8 + 5*8]
    add r9,r13
    mov [rax + 0x30],r9
    mov r9,[r8 + 6*8]
    add r9,r13
    mov [rax + 0x38],r9
    mov r9,[r8 + 7*8]
    add r9,r13
    mov [rax + 0x40],r9
    mov [rax + 0x48],r12d
    mov dword [rax + 0x4C],0

    ; grid_x = (N / 256) * 64 = N >> 2 (256 WGs for N=65536), block_x = 64
    mov ecx,r12d
    shr ecx,2
    mov edi,ebx
    mov rsi,r14
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue_sys

    inc ebx
    jmp .ar8_lp

.ar8_done:
    xor dword [g_df_ar_slot],1
    ; Deferred kick: all 8 GPUs are kicked once at .lm_sync (saves 11x8 = 88 MMIO doorbells/draft!)
    xor eax,eax
    jmp .ret

.ar4:
    xor edi,edi
    mov esi,DF_KID_ALLREDUCE_4GPU
    call df_r_get_kern
    test rax,rax
    jz .cpu_fb

    ; Barrier #1: ensure all 4 GPUs flushed their partial sums to XGMI HBM4
    call df_xgmi_barrier_all
    test rax,rax
    js .cpu_fb

    ; Symmetric 256-WG local-dest k_allreduce_4gpu on ALL 4 GPUs (ZERO Barrier #2!)
    xor ebx,ebx                 ; g = 0..3
.ar4_lp:
    cmp ebx,4
    jge .ar4_done

    mov edi,ebx
    mov esi,DF_KID_ALLREDUCE_4GPU
    call df_r_get_kern
    test rax,rax
    jz .cpu_fb
    mov r14,rax

    mov edi,ebx
    call df_r_get_ws
    mov r15,[rax + DfGpuWs.ws_base]
    add r15,DF_WS_AR_LOCAL

    ; 48B kernarg: +00 out (local), +08..+20 p0..p3 (+r13), +28 N, +2C pad
    mov edi,ebx
    mov esi,48
    call df_r_alloc_ka
    mov [rax + 0x00],r15
    lea r8,[g_df_ar_partials]
    mov r9,[r8 + 0*8]
    add r9,r13
    mov [rax + 0x08],r9
    mov r9,[r8 + 1*8]
    add r9,r13
    mov [rax + 0x10],r9
    mov r9,[r8 + 2*8]
    add r9,r13
    mov [rax + 0x18],r9
    mov r9,[r8 + 3*8]
    add r9,r13
    mov [rax + 0x20],r9
    mov [rax + 0x28],r12d
    mov dword [rax + 0x2C],0

    mov ecx,r12d
    shr ecx,2
    mov edi,ebx
    mov rsi,r14
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue_sys

    inc ebx
    jmp .ar4_lp

.ar4_done:
    xor dword [g_df_ar_slot],1
    ; Deferred kick: all 4 GPUs are kicked once at .lm_sync
    xor eax,eax
    jmp .ret

.cpu_fb:
    call kfd_mgpu_sync_all
    test rax,rax
    js .ret
    mov r8,[g_df_ar_out]
    lea r9,[g_df_ar_partials]
    xor ecx,ecx
.fb_lp:
    cmp ecx,r12d
    jge .fb_bcast
    vxorps xmm0,xmm0,xmm0
    xor edx,edx
.fb_g:
    cmp edx,[g_df_n_gpus]
    jge .fb_st
    mov r10,[r9 + rdx*8]
    add r10,r13
    vaddss xmm0,xmm0,dword [r10 + rcx*4]
    inc edx
    jmp .fb_g
.fb_st:
    vmovss dword [r8 + rcx*4],xmm0
    inc ecx
    jmp .fb_lp
.fb_bcast:
    ; Copy reduced output into each GPU's local DF_WS_AR_LOCAL
    xor ebx,ebx
.fb_cp:
    cmp ebx,[g_df_n_gpus]
    jge .fb_ok
    mov edi,ebx
    call df_r_get_ws
    mov rdi,[rax + DfGpuWs.ws_base]
    add rdi,DF_WS_AR_LOCAL
    mov rsi,[g_df_ar_out]
    mov ecx,r12d
    rep movsd
    inc ebx
    jmp .fb_cp
.fb_ok:
    sfence
    xor dword [g_df_ar_slot],1
    xor eax,eax
.ret:
    mov dword [g_df_ar_pipe_stage],-1
    mov dword [g_df_ar_pipe_waves],0
    mov dword [g_df_ar_sig_stage],-1
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_rmsnorm(edi=gpu, rsi=y_out, rdx=x_in, rcx=w_bf16,
; r8d=flags, r9d=use_sys)
; Dispatches k_rmsnorm_muse for B=8, dim=8192, eps=1e-5.
; ============================================================================
df_disp_rmsnorm:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,24
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; y_out
    mov [rsp+16],rdx            ; x_in
    mov r12,rcx                 ; w_bf16
    mov r13d,r8d                ; flags
    mov r14d,r9d                ; use_sys

    test r12,r12
    jnz .have_w
    or r13d,2                   ; WEIGHTLESS if w_bf16 == NULL
.have_w:
    mov edi,[rsp+0]
    mov esi,DF_KID_RMSNORM
    call df_r_get_kern
    test rax,rax
    jz .done
    mov rbx,rax

    ; 40B kernarg: +00 y, +08 x, +10 w, +18 dim, +1C eps, +20 flags, +24 pad
    mov edi,[rsp+0]
    mov esi,40
    call df_r_alloc_ka
    mov rdx,[rsp+8]
    mov [rax + 0x00],rdx
    mov rdx,[rsp+16]
    mov [rax + 0x08],rdx
    mov [rax + 0x10],r12
    mov dword [rax + 0x18],DF_HIDDEN
    mov dword [rax + 0x1C],DF_RMS_EPS_F32
    mov [rax + 0x20],r13d
    mov dword [rax + 0x24],0

    ; grid_x = M * 256, block_x = 256, lds_bytes = 32
    mov edi,[rsp+0]
    mov rsi,rbx
    mov rdx,rax
    mov ecx,[g_df_cur_M]
    shl ecx,8
    mov r8d,256
    mov r9d,32
    test r14d,r14d
    jnz .enq_sys
    call kfd_mgpu_enqueue
    jmp .done
.enq_sys:
    call kfd_mgpu_enqueue_sys
.done:
    add rsp,24
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_rmsnorm_bf16(edi=gpu, rsi=y_bf16, rdx=y_f32, rcx=x_in,
; r8=w_bf16, r9d=(use_sys << 16) | flags)
; Dispatches fused k_rmsnorm_bf16_fused (B=8, dim=8192, eps=1e-5) writing
; packed BF16 to y_bf16 AND optionally F32 to y_f32 (if y_f32 != 0).
; Falls back gracefully to df_disp_rmsnorm + df_disp_f32_to_bf16 if missing.
; ============================================================================
df_disp_rmsnorm_bf16:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; y_bf16
    mov [rsp+16],rdx            ; y_f32 (optional)
    mov [rsp+24],rcx            ; x_in
    mov r12,r8                  ; w_bf16
    mov r13d,r9d
    and r13d,0xFFFF             ; flags
    mov r14d,r9d
    shr r14d,16                 ; use_sys

    test r12,r12
    jnz .have_w
    or r13d,2                   ; WEIGHTLESS if w_bf16 == NULL
.have_w:
    mov edi,[rsp+0]
    mov esi,DF_KID_RMSNORM_BF16_FUSED
    call df_r_get_kern
    test rax,rax
    jz .fallback
    mov r15,rax

    ; 48B kernarg: +00 y_bf16, +08 y_f32, +10 x_in, +18 w_bf16,
    ; +20 dim=8192, +24 eps=1e-5, +28 flags, +2C pad
    mov edi,[rsp+0]
    mov esi,48
    call df_r_alloc_ka
    mov rdx,[rsp+8]
    mov [rax + 0x00],rdx
    mov rdx,[rsp+16]
    mov [rax + 0x08],rdx
    mov rdx,[rsp+24]
    mov [rax + 0x10],rdx
    mov [rax + 0x18],r12
    mov dword [rax + 0x20],DF_HIDDEN
    mov dword [rax + 0x24],DF_RMS_EPS_F32
    mov [rax + 0x28],r13d
    mov dword [rax + 0x2C],0

    ; grid_x = M * 256, block_x = 256, lds_bytes = 32
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rax
    mov ecx,[g_df_cur_M]
    shl ecx,8
    mov r8d,256
    mov r9d,32
    test r14d,r14d
    jnz .enq_sys
    call kfd_mgpu_enqueue
    jmp .done
.enq_sys:
    call kfd_mgpu_enqueue_sys
    jmp .done

.fallback:
    ; Fallback: df_disp_rmsnorm -> y_f32 (or ws.NORM_F32) + df_disp_f32_to_bf16 -> y_bf16
    mov rbx,[rsp+16]
    test rbx,rbx
    jnz .fb_have_f32
    mov edi,[rsp+0]
    call df_r_get_ws
    mov rbx,[rax + DfGpuWs.ws_base]
    add rbx,DF_WS_NORM_F32
.fb_have_f32:
    mov edi,[rsp+0]
    mov rsi,rbx
    mov rdx,[rsp+24]
    mov rcx,r12
    mov r8d,r13d
    mov r9d,r14d
    call df_disp_rmsnorm

    mov edi,[rsp+0]
    mov rsi,[rsp+8]
    mov rdx,rbx
    mov ecx,[g_df_cur_M]
    shl ecx,13                  ; M * DF_HIDDEN (8192)
    call df_disp_f32_to_bf16
.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_f32_to_bf16(edi=gpu, rsi=out_bf16, rdx=in_f32, ecx=N)
; df_disp_f32_to_bf16_nb(edi=gpu, rsi=out_bf16, rdx=in_f32, ecx=N, r8d=nobar)
; Dispatches k_f32_to_bf16 (N must be multiple of 128).
; ============================================================================
df_disp_f32_to_bf16:
    xor r8d,r8d
df_disp_f32_to_bf16_nb:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,24
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; out_bf16
    mov [rsp+16],rdx            ; in_f32
    mov r12d,ecx                ; N
    mov r14d,r8d                ; nobar

    mov edi,[rsp+0]
    mov esi,DF_KID_F32_TO_BF16
    call df_r_get_kern
    test rax,rax
    jz .done
    mov r13,rax

    ; 24B kernarg: +00 out_bf16, +08 in_f32, +10 N, +14 pad
    mov edi,[rsp+0]
    mov esi,24
    call df_r_alloc_ka
    mov rdx,[rsp+8]
    mov [rax + 0x00],rdx
    mov rdx,[rsp+16]
    mov [rax + 0x08],rdx
    mov [rax + 0x10],r12d
    mov dword [rax + 0x14],0

    ; grid_x = (N / 128) * 64 = N >> 1, block_x = 64, lds_bytes = 0
    mov ecx,r12d
    shr ecx,1
    mov edi,[rsp+0]
    mov rsi,r13
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    test r14d,r14d
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar
.done:
    add rsp,24
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_rmsnorm_fp8(edi=gpu, rsi=y_fp8, rdx=y_scale, rcx=y_f32,
; r8=x_f32, r9=w_bf16) -> eax (1 ok, 0 missing)
; Dispatches fused 8-WG k_df_rmsnorm_fp8 (consumes g_df_wait_ptr/cnt & g_df_sig_ptr).
; ============================================================================
df_disp_rmsnorm_fp8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,48
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; y_fp8
    mov [rsp+16],rdx            ; y_scale
    mov [rsp+24],rcx            ; y_f32
    mov r12,r8                  ; x_f32
    mov r14,r9                  ; w_bf16

    mov edi,[rsp+0]
    mov esi,DF_KID_RMSNORM_FP8
    call df_r_get_kern
    test rax,rax
    jz .missing
    mov r15,rax

    mov edi,[rsp+0]
    mov esi,72
    call df_r_alloc_ka
    mov rdx,[rsp+8]
    mov [rax + 0x00],rdx        ; y_fp8
    mov rdx,[rsp+16]
    mov [rax + 0x08],rdx        ; y_scale
    mov rdx,[rsp+24]
    mov [rax + 0x10],rdx        ; y_f32
    mov [rax + 0x18],r12        ; x_f32
    mov [rax + 0x20],r14        ; w_bf16
    mov ecx,[g_df_cur_M]
    mov [rax + 0x28],ecx        ; M
    mov dword [rax + 0x2C],DF_RMS_EPS_F32
    mov rdx,[g_df_wait_ptr]
    mov [rax + 0x30],rdx        ; wait_ptr
    mov edx,[g_df_wait_cnt]
    mov [rax + 0x38],edx        ; wait_cnt
    mov dword [rax + 0x3C],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rax + 0x40],rdx        ; sig_ptr
    mov qword [g_df_sig_ptr],0

    shl ecx,8                   ; grid_x = M * 256
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    mov r9d,32
    cmp qword [rax + 0x30],0
    jne .nb
    cmp qword [rax + 0x40],0
    jne .enq_norel
    call kfd_mgpu_enqueue
    jmp .ok
.enq_norel:
    call kfd_mgpu_enqueue_norel
    jmp .ok
.nb:
    cmp qword [rax + 0x40],0
    jne .nb_norel
    call kfd_mgpu_enqueue_nobar
    jmp .ok
.nb_norel:
    call kfd_mgpu_enqueue_nobar_norel
.ok:
    mov eax,1
    jmp .ret
.missing:
    mov qword [g_df_wait_ptr],0
    mov qword [g_df_sig_ptr],0
    xor eax,eax
.ret:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_taps_f32_to_fp8(edi=gpu, rsi=out_fp8, rdx=out_scale,
; rcx=in_f32_col, r8d=M, r9d=K) -> eax (1/0)
; Dispatches fused 8-WG k_df_taps_f32_to_fp8 (nobar=1, consumes g_df_sig_ptr).
; ============================================================================
df_disp_taps_f32_to_fp8:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    mov [rsp+0],edi
    mov [rsp+8],rsi
    mov [rsp+16],rdx
    mov r12,rcx
    mov r14d,r8d                ; M
    mov r15d,r9d                ; K

    mov edi,[rsp+0]
    mov esi,DF_KID_TAPS_F32_TO_FP8
    call df_r_get_kern
    test rax,rax
    jz .missing
    mov r13,rax

    mov edi,[rsp+0]
    mov esi,48
    call df_r_alloc_ka
    mov rdx,[rsp+8]
    mov [rax + 0x00],rdx        ; out_fp8
    mov rdx,[rsp+16]
    mov [rax + 0x08],rdx        ; out_scale
    mov [rax + 0x10],r12        ; in_f32_col
    mov [rax + 0x18],r14d       ; M
    mov [rax + 0x1C],r15d       ; K
    mov dword [rax + 0x20],(DF_FC_IN * 4)
    mov dword [rax + 0x24],0
    mov rdx,[g_df_sig_ptr]
    mov [rax + 0x28],rdx        ; sig_ptr
    mov qword [g_df_sig_ptr],0

    mov ecx,r14d
    shl ecx,8                   ; grid_x = M * 256
    mov edi,[rsp+0]
    mov rsi,r13
    mov rdx,rax
    mov r8d,256
    mov r9d,32
    cmp qword [rax + 0x28],0
    jne .taps_nb_norel
    call kfd_mgpu_enqueue_nobar
    jmp .taps_enq_ok
.taps_nb_norel:
    call kfd_mgpu_enqueue_nobar_norel
.taps_enq_ok:
    mov eax,1
    jmp .ret
.missing:
    mov qword [g_df_sig_ptr],0
    xor eax,eax
.ret:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_gemm_bf16_raw(edi=gpu, rsi=C_out, rdx=A_bf16, rcx=B_bf16,
; r8d=N, r9d=K, r10d=split_k, r11d=nobar)
; Dispatches GFX1250 3-stage hardware TDM kernel k_gemm_bf16_wmma_n128_tdm
; (M = DF_BLOCK_SIZE = 8 <= 16, arbitrary N, K multiple of 64 * split_k,
; power-of-2 split_k) with automatic fallback to k_gemm_bf16_wmma_n64.
; Writes directly to C_out (final output if split_k==1, or sk_partials slice).
; If nobar != 0, uses kfd_mgpu_enqueue_nobar for concurrent execution.
; ============================================================================
df_disp_gemm_bf16_raw:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,72

    mov [rsp+0],edi             ; gpu
    mov rbp,rsi                 ; C_out
    mov [rsp+8],rdx             ; A_bf16
    mov r12,rcx                 ; B_bf16
    mov r13d,r8d                ; N
    mov r14d,r9d                ; K
    mov [rsp+16],r10d           ; split_k (bits[15:0]) | flags (bit 16: prefer n64_tdm3)
    mov [rsp+20],r11d           ; nobar

    ; Consume optional bar=0 sig_ptr, wait_ptr/cnt, and optional FP8 scale_B & scale_A ptrs
    mov rax,[g_df_sig_ptr]
    mov [rsp+32],rax            ; sig_ptr (0 if none)
    mov qword [g_df_sig_ptr],0
    mov rax,[g_df_fp8_scale_ptr]
    mov [rsp+40],rax            ; fp8_scale_B (0 = BF16 mode, !=0 = FP8 W8A8 mode!)
    mov qword [g_df_fp8_scale_ptr],0
    mov rax,[g_df_fp8_scale_a_ptr]
    mov [rsp+48],rax            ; fp8_scale_A (0 = auto-quant, 1 = unscaled FP8 A ready, >1 = scale_A ptr)
    mov qword [g_df_fp8_scale_a_ptr],0
    mov rax,[g_df_wait_ptr]
    mov [rsp+56],rax            ; wait_ptr (0 if none)
    mov eax,[g_df_wait_cnt]
    mov [rsp+64],eax            ; wait_cnt
    mov qword [g_df_wait_ptr],0

    test r12,r12
    jz .done

    ; Extract actual split_k (bits[15:0]) and prefer_n64_tdm3 (bit 16)
    mov eax,[rsp+16]
    mov edx,eax
    shr edx,16
    mov [rsp+28],edx            ; prefer_n64_tdm3 (0 or 1)
    and eax,0xFFFF
    mov [rsp+16],eax            ; clean split_k

    ; Check FP8 W8A8 TDM eligibility: scale_B != 0, split_k pow2 >= 1, K % (128*split_k) == 0
    cmp qword [rsp+40],0
    je .chk_bf16_tdm
    test eax,eax
    jz .chk_bf16_tdm
    lea ecx,[rax - 1]
    test eax,ecx
    jnz .chk_bf16_tdm
    mov edx,eax
    shl edx,7                   ; 128 * split_k
    cmp r14d,edx
    jb .chk_bf16_tdm
    dec edx
    test r14d,edx
    jnz .chk_bf16_tdm
    mov edi,[rsp+0]
    mov esi,DF_KID_GEMM_FP8_N128_TDM_SIG
    call df_r_get_kern
    test rax,rax
    jz .chk_bf16_tdm
    mov r15,rax
    ; If scale_A == 1: A is already unscaled FP8 -> pass scale_A = 0 without auto-quantizing!
    ; If scale_A == 0: auto-quantize A_bf16 -> DF_WS_CONV_OUT (FP8) + DF_WS_SEL_PROJ (scale_A)!
    cmp qword [rsp+48],1
    jne .fp8_chk_zero
    mov qword [rsp+48],0
    jmp .fp8_a_ready
.fp8_chk_zero:
    cmp qword [rsp+48],0
    jne .fp8_a_ready
    mov edi,[rsp+0]
    call df_r_get_ws
    mov rdx,[rax + DfGpuWs.ws_base]
    lea rsi,[rdx + DF_WS_CONV_OUT]
    lea rdx,[rdx + DF_WS_SEL_PROJ]
    mov rcx,[rsp+8]             ; in_bf16
    mov [rsp+8],rsi             ; A_fp8 = DF_WS_CONV_OUT
    mov [rsp+48],rdx            ; scale_A = DF_WS_SEL_PROJ
    mov edi,[rsp+0]
    mov r8d,[g_df_cur_M]
    mov r9d,r14d                ; K
    call df_disp_bf16_to_fp8
    mov qword [rsp+56],0        ; auto-quantize used bar=1; clear wait_ptr
    mov dword [rsp+20],0        ; GEMM must barrier after auto-quantize!
.fp8_a_ready:
    mov dword [rsp+24],1        ; use_tdm = 1 (N128 TDM, 54 KiB LDS)
    jmp .alloc_ka

.chk_bf16_tdm:
    mov qword [rsp+40],0        ; ensure BF16 path
    mov qword [rsp+48],0
    ; Check TDM eligibility: split_k power-of-2 >= 1, K >= 64*split_k, K % (64*split_k) == 0
    test eax,eax
    jz .use_n64
    lea ecx,[rax - 1]
    test eax,ecx
    jnz .use_n64
    mov edx,eax
    shl edx,6                   ; 64 * split_k
    cmp r14d,edx
    jb .use_n64
    dec edx                     ; (64 * split_k) - 1
    test r14d,edx
    jnz .use_n64

    cmp dword [rsp+28],0
    je .try_n128_tdm
    mov edi,[rsp+0]
    mov esi,DF_KID_GEMM_BF16_N64_TDM3
    call df_r_get_kern
    test rax,rax
    jz .try_n128_tdm
    mov r15,rax
    mov dword [rsp+24],2        ; use_tdm = 2 (n64_tdm3)
    jmp .alloc_ka

.try_n128_tdm:
    ; Prefer signaling/waiting variant when sig_ptr != 0 OR wait_ptr != 0
    mov rax,[rsp+32]
    or rax,[rsp+40]
    test rax,rax
    jz .try_n128_nosig
    mov edi,[rsp+0]
    mov esi,DF_KID_GEMM_BF16_N128_TDM_SIG
    call df_r_get_kern
    test rax,rax
    jz .try_n128_nosig
    mov r15,rax
    mov dword [rsp+24],1
    jmp .alloc_ka
.try_n128_nosig:
    mov qword [rsp+32],0
    mov qword [rsp+40],0
    mov edi,[rsp+0]
    mov esi,DF_KID_GEMM_BF16_N128_TDM
    call df_r_get_kern
    test rax,rax
    jz .use_n64
    mov r15,rax
    mov dword [rsp+24],1        ; use_tdm = 1 (n128_tdm)
    jmp .alloc_ka

.use_n64:
    mov edi,[rsp+0]
    mov esi,DF_KID_GEMM_BF16_N64
    call df_r_get_kern
    test rax,rax
    jz .done
    mov r15,rax
    mov dword [rsp+24],0        ; use_tdm = 0

.alloc_ka:
    ; 64B kernarg: +00 C, +08 A, +10 B, +18 M, +1C N, +20 K, +24 split_k, +28 sig_ptr, +30 scale_B, +38 scale_A
    mov edi,[rsp+0]
    mov esi,64
    call df_r_alloc_ka
    mov rbx,rax

    mov [rbx + 0x00],rbp
    mov rax,[rsp+8]
    mov [rbx + 0x08],rax
    mov [rbx + 0x10],r12
    mov eax,[g_df_cur_M]
    mov [rbx + 0x18],eax
    mov [rbx + 0x1C],r13d
    mov [rbx + 0x20],r14d
    mov eax,[rsp+16]
    mov [rbx + 0x24],eax
    mov rdx,[rsp+32]            ; done_flag_ptr (0 if none; preserve eax = split_k!)
    mov [rbx + 0x28],rdx
    mov rdx,[rsp+40]            ; scale_B (or 0 in BF16 mode)
    mov [rbx + 0x30],rdx
    mov rdx,[rsp+48]            ; scale_A (or 0 in BF16 mode / unscaled FP8)
    mov [rbx + 0x38],rdx

    cmp dword [rsp+24],0
    je .cfg_n64
    cmp dword [rsp+24],2
    je .cfg_n64_tdm3
    ; N128 TDM: grid_x = ((M+15)/16) * ((N+127)/128) * split_k * 128, block_x = 128, lds_bytes = 55296
    mov ecx,r13d
    add ecx,127
    shr ecx,7
    imul ecx,eax
    mov edx,[g_df_cur_M]
    add edx,15
    shr edx,4
    imul ecx,edx
    shl ecx,7
    mov r9d,55296
    jmp .do_enq

.cfg_n64_tdm3:
    ; N64 TDM3: grid_x = ((M+15)/16) * ((N+63)/64) * split_k * 128, block_x = 128, lds_bytes = 27648
    mov ecx,r13d
    add ecx,63
    shr ecx,6
    imul ecx,eax
    mov edx,[g_df_cur_M]
    add edx,15
    shr edx,4
    imul ecx,edx
    shl ecx,7
    mov r9d,27648
    jmp .do_enq

.cfg_n64:
    ; N64: grid_x = ((M+15)/16) * ((N+63)/64) * split_k * 128, block_x = 128, lds_bytes = 1024
    mov ecx,r13d
    add ecx,63
    shr ecx,6
    imul ecx,eax
    mov edx,[g_df_cur_M]
    add edx,15
    shr edx,4
    imul ecx,edx
    shl ecx,7
    mov r9d,1024

.do_enq:
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov r8d,128
    cmp dword [rsp+20],0
    jne .enq_nobar
    cmp qword [rbx + 0x28],0
    jne .enq_norel
    call kfd_mgpu_enqueue
    jmp .done
.enq_norel:
    call kfd_mgpu_enqueue_norel
    jmp .done
.enq_nobar:
    cmp qword [rbx + 0x28],0
    jne .enq_nobar_norel
    call kfd_mgpu_enqueue_nobar
    jmp .done
.enq_nobar_norel:
    call kfd_mgpu_enqueue_nobar_norel
.done:
    add rsp,72
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_reduce_splitk(edi=gpu, rsi=C_out, rdx=partials, ecx=N,
; r8d=split_k, r9d=nobar)
; Dispatches k_reduce_splitk for total_elems = DF_BLOCK_SIZE * N (8 * N).
; If nobar != 0, uses kfd_mgpu_enqueue_nobar for concurrent execution.
; ============================================================================
df_disp_reduce_splitk:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,32

    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; C_out
    mov [rsp+16],rdx            ; partials
    mov r12d,ecx                ; N
    mov r13d,r8d                ; split_k
    mov r14d,r9d                ; nobar

    ; Prefer 8-WG k_df_reduce_splitk_w8g (block_x=512, grid_x=4096); fallback to k_reduce_splitk
    mov edi,[rsp+0]
    mov esi,DF_KID_REDUCE_SPLITK_W8G
    call df_r_get_kern
    test rax,rax
    jnz .have_w8g
    mov edi,[rsp+0]
    mov esi,DF_KID_REDUCE_SPLITK
    call df_r_get_kern
    test rax,rax
    jz .done
    mov r15,rax
    mov dword [rsp+24],0        ; legacy path
    jmp .alloc_ka
.have_w8g:
    mov r15,rax
    mov dword [rsp+24],1        ; 8-WG fast path

.alloc_ka:
    ; 32B kernarg: +00 C_out, +08 partials, +10 total_elems, +14 split_k, +18 pad
    mov edi,[rsp+0]
    mov esi,32
    call df_r_alloc_ka
    mov rbx,rax

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax
    mov ecx,r12d
    mov edx,[g_df_cur_M]
    imul ecx,edx                ; total_elems = M * N
    mov [rbx + 0x10],ecx
    mov [rbx + 0x14],r13d
    mov qword [rbx + 0x18],0

    cmp dword [rsp+24],0
    je .legacy_grid
    ; 8-WG fast path: grid_x = 8 * 512 = 4096, block_x = 512, lds_bytes = 0
    mov ecx,4096
    mov r8d,512
    jmp .do_enq
.legacy_grid:
    ; grid_x = ((total_elems + 255) / 256) * 64, block_x = 64, lds_bytes = 0
    add ecx,255
    shr ecx,8
    shl ecx,6
    mov r8d,64
.do_enq:
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    xor r9d,r9d
    test r14d,r14d
    jnz .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar
.done:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_gemm_bf16(edi=gpu, rsi=C_out, rdx=A_bf16, rcx=B_bf16,
; r8d=N, r9d=K, r10d=split_k)
; Dispatches k_gemm_bf16_wmma_n64 for M = DF_BLOCK_SIZE (8).
; If split_k > 1, writes into ws.sk_partials and follows with k_reduce_splitk.
; ============================================================================
df_disp_gemm_bf16:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    sub rsp,32

    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; C_out
    mov [rsp+16],rdx            ; A_bf16
    mov r12,rcx                 ; B_bf16
    mov r13d,r8d                ; N
    mov r14d,r9d                ; K
    mov [rsp+24],r10d           ; split_k

    test r12,r12
    jz .done

    ; Choose GEMM output ptr: C_out if (split_k & 0xFFFF)==1, else ws.sk_partials
    mov rbp,[rsp+8]
    mov eax,[rsp+24]
    and eax,0xFFFF
    cmp eax,1
    jle .disp_gemm
    mov edi,[rsp+0]
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.sk_partials]
.disp_gemm:
    mov edi,[rsp+0]
    mov rsi,rbp
    mov rdx,[rsp+16]
    mov rcx,r12
    mov r8d,r13d
    mov r9d,r14d
    mov r10d,[rsp+24]
    xor r11d,r11d               ; nobar = 0
    call df_disp_gemm_bf16_raw

    mov eax,[rsp+24]
    and eax,0xFFFF
    cmp eax,1
    jle .done

    mov edi,[rsp+0]
    mov rsi,[rsp+8]             ; C_out
    mov rdx,rbp                 ; partials = ws.sk_partials
    mov ecx,r13d                ; N
    mov r8d,eax                 ; clean split_k
    xor r9d,r9d                 ; nobar = 0
    call df_disp_reduce_splitk

.done:
    add rsp,32
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_dyn_conv_side1(edi=gpu, rsi=out_f32, rdx=x_f32, rcx=dyn_f32,
; r8=base_bf16, r9=res_f32, r10d=split_k)
; Dispatches k_df_dyn_conv (side=1, B=8/16, optional fused split-K dyn reduce)
; via standard kfd_mgpu_enqueue (use_sys=0). Fuses residual add into out_f32.
; ============================================================================
df_disp_dyn_conv_side1:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; out_f32
    mov [rsp+16],rdx            ; x_f32
    mov [rsp+24],r10d           ; split_k
    mov r12,rcx                 ; dyn_f32
    mov r13,r8                  ; base_bf16
    mov r14,r9                  ; res_f32

    test r13,r13
    jz .done

    mov edi,[rsp+0]
    mov esi,DF_KID_DYN_CONV
    call df_r_get_kern
    test rax,rax
    jz .done
    mov r15,rax

    ; 72B kernarg: +00..+2C base, +30..+47 pipe(0)
    mov edi,[rsp+0]
    mov esi,72
    call df_r_alloc_ka
    mov rbx,rax
    mov qword [rbx + 0x30],0
    mov qword [rbx + 0x38],0
    mov qword [rbx + 0x40],0

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax
    mov [rbx + 0x10],r12
    mov [rbx + 0x18],r13
    mov [rbx + 0x20],r14
    mov eax,[rsp+24]            ; split_k
    shl eax,8
    or eax,1                    ; side = 1 | (split_k << 8)
    mov [rbx + 0x28],eax
    mov eax,[g_df_cur_M]
    mov [rbx + 0x2C],eax

    ; Small-grid: grid_x = M * 512 (M WGs = 8 WGs at B=8), block_x = 512, lds_bytes = 4096
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov ecx,eax
    shl ecx,9                   ; M * 512
    mov r8d,512
    mov r9d,4096
    call kfd_mgpu_enqueue

.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_dyn_conv_res_rmsnorm(edi=gpu, rsi=y_bf16, rdx=y_f32,
; rcx=x_ar, r8=dyn, r9=base_bf16, r10=res_x, r11=w_bf16) -> rax (1=used, 0=missing)
; Dispatches super-fused 8-WG k_df_dyn_conv(side=1) + in-place res + RMSNorm + BF16.
; ============================================================================
df_disp_dyn_conv_res_rmsnorm:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,56
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; y_bf16
    mov [rsp+16],rdx            ; y_f32
    mov [rsp+24],rcx            ; x_ar
    mov r12,r8                  ; dyn
    mov r13,r9                  ; base_bf16
    mov r14,r10                 ; res_x
    mov r15,r11                 ; w_bf16

    test r13,r13
    jz .not_used
    test r15,r15
    jz .not_used

    mov edi,[rsp+0]
    mov esi,DF_KID_DYN_CONV_RES_RMSNORM
    call df_r_get_kern
    test rax,rax
    jz .not_used
    mov [rsp+32],rax            ; kern_va

    ; 88B kernarg: +00..+3C base, +40 done_flag_ptr, +48 target_cnt, +4C pad, +50 sig_flag_ptr
    mov edi,[rsp+0]
    mov esi,88
    call df_r_alloc_ka
    mov rbx,rax
    mov rax,[rsp+8]
    mov [rbx + 0x00],rax
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax
    mov rax,[rsp+24]
    mov [rbx + 0x10],rax
    mov [rbx + 0x18],r12
    mov [rbx + 0x20],r13
    mov [rbx + 0x28],r14
    mov [rbx + 0x30],r15
    mov eax,[g_df_cur_M]
    mov edx,eax
    cmp qword [g_df_l_fp8],0
    je .cn_b_ok
    or edx,0x80000000           ; fused per-row dynamic FP8 + scale_A at y_base+0x20000!
.cn_b_ok:
    mov [rbx + 0x38],edx
    mov dword [rbx + 0x3C],DF_RMS_EPS_F32
    mov rdx,[g_df_wait_ptr]
    mov [rbx + 0x40],rdx
    mov ecx,[g_df_wait_cnt]
    mov [rbx + 0x48],ecx
    mov dword [rbx + 0x4C],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rbx + 0x50],rdx
    mov qword [g_df_sig_ptr],0

    ; grid_x = M * 256 (8 WGs at B=8), block_x = 256, lds_bytes = 32
    mov edi,[rsp+0]
    mov rsi,[rsp+32]
    mov rdx,rbx
    mov ecx,eax
    shl ecx,8
    mov r8d,256
    mov r9d,32
    cmp qword [rbx + 0x40],0
    jne .cn_enq_nb
    cmp qword [rbx + 0x50],0
    jne .cn_enq_norel
    call kfd_mgpu_enqueue
    jmp .cn_ok
.cn_enq_norel:
    call kfd_mgpu_enqueue_norel
    jmp .cn_ok
.cn_enq_nb:
    cmp qword [rbx + 0x50],0
    jne .cn_enq_nb_norel
    call kfd_mgpu_enqueue_nobar
    jmp .cn_ok
.cn_enq_nb_norel:
    call kfd_mgpu_enqueue_nobar_norel
.cn_ok:
    mov eax,1
    jmp .ret_fn
.not_used:
    xor eax,eax
.ret_fn:
    add rsp,56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
; r8=base_bf16, r9d=split_k)
; Dispatches k_df_dyn_conv (side_flags=2|(split_k<<8): side=0 + RNE BF16 output)
; for DFlashGroupedConv.prepare, writing BF16 directly (eliminates f32_to_bf16!).
; ============================================================================
df_disp_dyn_conv_side0:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; out_bf16
    mov [rsp+16],rdx            ; x_f32
    mov [rsp+24],r9d            ; split_k
    mov r12,rcx                 ; dyn_f32 (or sk_partials when split_k > 1)
    mov r13,r8                  ; base_bf16
    mov r14,r10                 ; save_dyn_dst (DF_WS_CONV_DYN when split_k > 1, else ignored)

    test r13,r13
    jz .done

    mov edi,[rsp+0]
    mov esi,DF_KID_DYN_CONV
    call df_r_get_kern
    test rax,rax
    jz .done
    mov r15,rax

    ; 72B kernarg: +00..+2C base, +30 done_flag_ptr, +38 target_cnt, +3C pad, +40 sig_flag_ptr
    mov edi,[rsp+0]
    mov esi,72
    call df_r_alloc_ka
    mov rbx,rax

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax
    mov [rbx + 0x10],r12
    mov [rbx + 0x18],r13
    mov eax,[rsp+24]            ; split_k
    cmp eax,1
    jbe .s0_no_save
    mov [rbx + 0x20],r14        ; save_dyn_dst = DF_WS_CONV_DYN
    shl eax,8
    or eax,6                    ; side=0 | out_bf16=2 | save_dyn_to_res=4 | (split_k << 8)
    jmp .s0_flg_ok
.s0_no_save:
    mov qword [rbx + 0x20],0
    shl eax,8
    or eax,2                    ; side=0 | out_bf16=2 | (split_k << 8)
.s0_flg_ok:
    cmp qword [g_df_l_fp8],0
    je .s0_fp8_ok
    or eax,8                    ; fused per-row dynamic FP8 + scale_A at out_base+0x20000!
.s0_fp8_ok:
    mov [rbx + 0x28],eax
    mov eax,[g_df_cur_M]
    mov [rbx + 0x2C],eax
    mov rdx,[g_df_wait_ptr]
    mov [rbx + 0x30],rdx
    mov ecx,[g_df_wait_cnt]
    mov [rbx + 0x38],ecx
    mov dword [rbx + 0x3C],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rbx + 0x40],rdx
    mov qword [g_df_sig_ptr],0

    ; Small-grid: grid_x = M * 512 (M WGs = 8 WGs at B=8), block_x = 512, lds_bytes = 4096
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov ecx,eax
    shl ecx,9                   ; M * 512
    mov r8d,512
    mov r9d,4096
    cmp qword [rbx + 0x30],0
    jne .s0_enq_nb
    cmp qword [rbx + 0x40],0
    jne .s0_enq_norel
    call kfd_mgpu_enqueue
    jmp .done
.s0_enq_norel:
    call kfd_mgpu_enqueue_norel
    jmp .done
.s0_enq_nb:
    cmp qword [rbx + 0x40],0
    jne .s0_enq_nb_norel
    call kfd_mgpu_enqueue_nobar
    jmp .done
.s0_enq_nb_norel:
    call kfd_mgpu_enqueue_nobar_norel

.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: df_disp_qk_norm_rope_128(edi=gpu, rsi=out_f32, rdx=in_f32, rcx=w_bf16,
; r8d=n_tok, r9d=n_heads, r10d=base_pos,
; r11d=(ring_mask | (flags << 16)), eax=sk_packed)
; Dispatches k_df_qk_norm_rope_128: optional fused Split-K reduce + per-head RMSNorm
; (d=128, eps=1e-5) + NeoX RoPE (theta=500000) or copy-only V scatter (flags=4).
; ============================================================================
df_disp_qk_norm_rope_128:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    mov [rsp+0],edi             ; gpu
    mov [rsp+8],rsi             ; out_f32
    mov [rsp+16],rdx            ; in_f32
    mov r12,rcx                 ; w_bf16
    mov r13d,r8d                ; n_tok
    mov r14d,r9d                ; n_heads
    mov [rsp+24],r10d           ; base_pos
    mov [rsp+28],r11d           ; ring_mask | (flags << 16)
    mov [rsp+32],eax            ; sk_packed (split_k | (slice_M << 16))

    test r13d,r13d
    jz .done

    mov edi,[rsp+0]
    mov esi,DF_KID_QK_NORM_ROPE_128
    call df_r_get_kern
    test rax,rax
    jz .done
    mov r15,rax

    ; 72B kernarg: +00..+2C base, +30 done_flag_ptr, +38 target_cnt, +3C pad, +40 sig_flag_ptr
    mov edi,[rsp+0]
    mov esi,72
    call df_r_alloc_ka
    mov rbx,rax
    mov rdx,[g_df_wait_ptr]
    mov [rbx + 0x30],rdx
    mov ecx,[g_df_wait_cnt]
    mov [rbx + 0x38],ecx
    mov dword [rbx + 0x3C],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rbx + 0x40],rdx
    mov qword [g_df_sig_ptr],0

    mov rax,[rsp+8]
    mov [rbx + 0x00],rax
    mov rax,[rsp+16]
    mov [rbx + 0x08],rax
    mov [rbx + 0x10],r12
    mov [rbx + 0x18],r13d
    mov [rbx + 0x1C],r14d
    mov eax,[rsp+24]
    mov [rbx + 0x20],eax        ; base_pos
    mov eax,[rsp+28]
    mov ecx,eax
    and ecx,0xFFFF
    mov [rbx + 0x24],ecx        ; ring_mask
    mov edx,eax
    shr edx,16
    and edx,0x7FFF
    mov [rbx + 0x28],edx        ; flags (bits 16..30; bit 31 = nobar)
    mov eax,[rsp+32]
    mov [rbx + 0x2C],eax        ; sk_packed (split_k | (slice_M << 16))

    ; If recording a 6-slot PM4 IB, capture dynamic patch pointers:
    ; - ring_mask != 0 (Context K/V): store ka base ptr (patches +0x18 n_tok & +0x20 start_pos)
    ; - ring_mask == 0 (Block Q/K): store &ka[0x20] (patches +0x20 ctx_pos; skip copy-only V)
    cmp dword [g_df_ib_recording],0
    je .qk_no_rec
    mov edx,[g_df_ib_rec_slot]
    test ecx,ecx                ; ecx = ring_mask
    jz .qk_rec_blk
    lea r8,[g_df_ib_ctxkv_cnt]
    mov esi,[r8 + rdx*4]
    cmp esi,DF_IB_CTXKV_CAP
    jae .qk_no_rec
    mov r9d,edx
    shl r9d,7                   ; slot * 128
    add r9d,esi
    lea r10,[g_df_ib_ctxkv_ptrs]
    mov [r10 + r9*8],rbx
    inc esi
    mov [r8 + rdx*4],esi
    jmp .qk_no_rec
.qk_rec_blk:
    test dword [rbx + 0x28],4   ; skip copy-only Block V (does not use base_pos)
    jnz .qk_no_rec
    lea r8,[g_df_ib_ctxpos_cnt]
    mov esi,[r8 + rdx*4]
    cmp esi,DF_IB_CTXPOS_CAP
    jae .qk_no_rec
    mov r9d,edx
    shl r9d,7                   ; slot * 128
    add r9d,esi
    lea r10,[rbx + 0x20]        ; &ka.base_pos (ctx_pos)
    lea r11,[g_df_ib_ctxpos_ptrs]
    mov [r11 + r9*8],r10
    inc esi
    mov [r8 + rdx*4],esi
.qk_no_rec:

    ; grid_x = (eff_n_tok * n_heads) * 128, block_x = 128, lds_bytes = 512
    ; For Context K/V ring scatter (ring_mask != 0, n_tok <= 8), launch fixed
    ; DF_BLOCK_SIZE (8) token WGs so recorded PM4 IB is 100% static for all n_new in 1..8
    ; (k_df_qk_norm_rope_128 guards tok < n_tok before any memory access!).
    mov ecx,r13d
    test dword [rsp+28],0xFFFF
    jz .qk_grid_ok
    cmp ecx,DF_BLOCK_SIZE
    ja .qk_grid_ok
    mov ecx,DF_BLOCK_SIZE
.qk_grid_ok:
    ; Small-grid zero-LDS: grid_x = ((eff_n_tok * n_heads + 7) / 8) * 256, block_x = 256, lds_bytes = 0
    imul ecx,r14d
    add ecx,7
    shr ecx,3
    shl ecx,8
    mov edi,[rsp+0]
    mov rsi,r15
    mov rdx,rbx
    mov r8d,256
    xor r9d,r9d
    test dword [rsp+28],0x80000000
    jnz .enq_nobar
    cmp qword [rbx + 0x30],0
    jne .enq_nobar
    call kfd_mgpu_enqueue
    jmp .done
.enq_nobar:
    call kfd_mgpu_enqueue_nobar

.done:
    add rsp,40
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; df_draft_b8(edi = last_tok_id, esi = ctx_pos, rdx = out_draft_ids_8)
; -> rax (0 ok, <0 error)
; df_draft_b16(edi = cur_tok, esi = pos, rdx = out_draft_ids_16)
; -> rax (0 ok, <0 error)
;
; Both delegate to single-pass parameterized df_draft_block(..., ecx=B):
; - df_draft_b8: B = 8 (100% backward-compatible 5-layer + lm_head pass)
; - df_draft_b16: B = 16 (single-pass native B=16 parallel draft, filling
; gfx1250 M_TILE=16 WMMA at 100% utilization!)
; ============================================================================
df_draft_b8:
    mov ecx,DF_BLOCK_SIZE
    jmp df_draft_block

df_draft_b16:
    mov ecx,DF_MAX_BLOCK
    jmp df_draft_block

; ============================================================================
; Internal: df_draft_block(edi = cur_tok, esi = ctx_pos, rdx = out_draft_ids,
; ecx = B [8 or 16]) -> rax (0 ok, <0 error)
;
; Executes a single-pass 5-layer BF16 DFlash2 parallel block draft of size B
; across all active GPUs with zero host syncs inside the 5 layers:
; fc (40960->8192) + XGMI AR + hidden_norm
; 5x [input_ln -> Q/K/V -> k_df_gqa_128 -> O-proj -> XGMI AR -> k_df_dyn_conv
; -> post_attn_ln -> gate/up -> k_df_swiglu_bf16 -> down -> XGMI AR -> dyn_conv+res]
; final_norm -> TP8 lm_head (sk=2) -> k_lmhead_softcap_argmax (B) -> out_draft_ids[0..B-1]
; ============================================================================
df_draft_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,48

    mov [rsp+0],edi             ; cur_tok (last_tok_id)
    mov [rsp+4],esi             ; ctx_pos (ring_end)
    mov [rsp+8],rdx             ; out_draft_ids
    mov [rsp+16],ecx            ; B (8 or 16)

    ; Dry-run fast path: fill deterministic placeholder IDs without KFD dispatch
    cmp dword [g_df_dry_run],0
    je .live_start
    test rdx,rdx
    jz .ret_ok
    xor ecx,ecx
.dry_lp:
    cmp ecx,[rsp+16]
    jge .ret_ok
    lea eax,[edi + ecx + 1]
    mov [rdx + rcx*4],eax
    inc ecx
    jmp .dry_lp

.live_start:
    ; Ensure lm_head FP8 cache is up-to-date
    call df_ensure_lm_fp8
    test rax,rax
    js .ret

    ; Compute newly verified context count: n_new = ctx_pos - g_df_committed_pos (clamped 0..8)
    ; Reset committed_pos if ctx_pos < committed_pos (new sequence)
    mov dword [rsp+24],0        ; n_new = 0
    mov dword [rsp+28],0        ; start_pos = 0
    cmp qword [g_df_embed_tokens],0
    je .live_rst_ka
    mov eax,[rsp+4]             ; ctx_pos
    mov ecx,[g_df_committed_pos]
    cmp eax,ecx
    jae .ctx_diff
    xor ecx,ecx
    mov [g_df_committed_pos],ecx
.ctx_diff:
    sub eax,ecx                 ; eax = ctx_pos - committed_pos
    cmp eax,DF_BLOCK_SIZE
    jle .ctx_clamped
    mov eax,DF_BLOCK_SIZE
    mov ecx,[rsp+4]
    sub ecx,eax                 ; start_pos = ctx_pos - 8
.ctx_clamped:
    mov [rsp+24],eax            ; n_new (0..8)
    mov [rsp+28],ecx            ; start_pos

    ; ========================================================================
    ; 6-Slot PM4 INDIRECT_BUFFER Replay Gate:
    ; DISABLED so DFlash2 always uses its live-ring bar=0 atomic-counter
    ; pipelined path + early GPU kicks .
    ; ========================================================================
    jmp .live_rst_ka
    cmp dword [rsp+16],DF_BLOCK_SIZE
    jne .live_rst_ka
    cmp dword [rsp+24],0
    jle .live_rst_ka
    cmp dword [g_df_n_gpus],8
    jne .live_rst_ka
    cmp qword [g_df_ib_ka_base],0
    je .live_rst_ka
    cmp qword [g_df_lamp_inboxes],0
    je .live_rst_ka
    cmp qword [g_df_kern_va + DF_KID_EMBED_LOOKUP_B8 * 8],0
    je .live_rst_ka
    cmp qword [g_df_kern_va + DF_KID_LAMPORT_AR_8GPU_B128 * 8],0
    je .live_rst_ka

    mov eax,[g_df_ar_slot]
    imul eax,eax,3
    add eax,[g_df_lamp_slot]
    mov [rsp+32],eax            ; ib_slot (0..5)
    lea r8,[g_df_ib_ready]
    cmp dword [r8 + rax*4],0
    jne .ib_replay

    ; --- IB Record Path: swap kernargs -> persistent slot slab & begin PM4 IB capture ---
    mov dword [g_df_ib_recording],1
    mov [g_df_ib_rec_slot],eax
    lea r8,[g_df_ib_ctxkv_cnt]
    mov dword [r8 + rax*4],0
    lea r8,[g_df_ib_ctxpos_cnt]
    mov dword [r8 + rax*4],0
    mov r12d,eax                ; slot (0..5)
    mov r14,rax
    shl r14,15                  ; slot * DF_IB_KA_SLOT_SZ (32768)
    xor ebx,ebx
.ib_rec_init_lp:
    cmp ebx,8
    jge .chk_embed
    mov eax,r12d
    shl eax,3
    add eax,ebx
    lea r8,[g_df_ib_tok_ptrs]
    mov qword [r8 + rax*8],0
    mov edi,ebx
    call df_r_get_ws
    mov rdx,[rax + DfGpuWs.kernargs]
    lea r8,[g_df_ib_saved_ka]
    mov [r8 + rbx*8],rdx
    lea r8,[g_df_ib_ka_base]
    mov rdx,[r8 + rbx*8]
    add rdx,r14
    mov [rax + DfGpuWs.kernargs],rdx
    mov qword [rax + DfGpuWs.ka_cursor],0
    mov eax,r12d
    shl eax,3
    add eax,ebx
    lea r8,[g_df_ib_va]
    mov rsi,[r8 + rax*8]
    mov edi,ebx
    mov edx,DF_IB_MAX_BYTES
    call kfd_mgpu_ib_begin
    inc ebx
    jmp .ib_rec_init_lp

.ib_replay:
    ; --- 6-Slot PM4 IB Fast Replay Path ---
    mov r12d,[rsp+32]           ; slot (0..5)

    ; 1. Patch cur_tok (+0x18) in k_embed_lookup_b8 kernargs (8 GPUs)
    mov r13d,[rsp+0]            ; cur_tok
    mov eax,r12d
    shl eax,3                   ; slot * 8
    lea r15,[g_df_ib_tok_ptrs]
    lea r15,[r15 + rax*8]
    xor ebx,ebx
.ib_rp_tok:
    cmp ebx,8
    jge .ib_rp_ctxkv_init
    mov rdi,[r15 + rbx*8]
    test rdi,rdi
    jz .ib_rp_tok_ng
    mov [rdi],r13d
.ib_rp_tok_ng:
    inc ebx
    jmp .ib_rp_tok

.ib_rp_ctxkv_init:
    ; 2. Patch Context K/V kernargs: +0x18 n_tok = n_new, +0x20 base_pos = start_pos (80 ptrs)
    lea r8,[g_df_ib_ctxkv_cnt]
    mov ecx,[r8 + r12*4]
    test ecx,ecx
    jz .ib_rp_ctxpos_init
    mov r13d,[rsp+24]           ; n_new
    mov r14d,[rsp+28]           ; start_pos
    mov eax,r12d
    shl eax,7                   ; slot * 128
    lea r15,[g_df_ib_ctxkv_ptrs]
    lea r15,[r15 + rax*8]
    xor ebx,ebx
.ib_rp_ctxkv_lp:
    cmp ebx,ecx
    jge .ib_rp_ctxpos_init
    mov rdi,[r15 + rbx*8]
    mov [rdi + 0x18],r13d       ; n_tok = n_new
    mov [rdi + 0x20],r14d       ; base_pos = start_pos
    inc ebx
    jmp .ib_rp_ctxkv_lp

.ib_rp_ctxpos_init:
    ; 3. Patch Block Q/K (+0x20) & GQA (+0x34) kernargs with ctx_pos (120 ptrs)
    lea r8,[g_df_ib_ctxpos_cnt]
    mov ecx,[r8 + r12*4]
    test ecx,ecx
    jz .ib_rp_commit
    mov r13d,[rsp+4]            ; ctx_pos
    mov eax,r12d
    shl eax,7                   ; slot * 128
    lea r15,[g_df_ib_ctxpos_ptrs]
    lea r15,[r15 + rax*8]
    xor ebx,ebx
.ib_rp_ctxpos_lp:
    cmp ebx,ecx
    jge .ib_rp_commit
    mov rdi,[r15 + rbx*8]
    mov [rdi],r13d
    inc ebx
    jmp .ib_rp_ctxpos_lp

.ib_rp_commit:
    ; 4. Flush GTT kernarg patches & advance committed_pos, Lamport slot, AR ping-pong slot
    ; 11 df_allreduce calls per draft:
    ; g_df_lamp_slot = (g_df_lamp_slot + 11) % 3 = (g_df_lamp_slot + 2) % 3
    ; g_df_ar_slot ^= (11 & 1) = 1
    sfence
    mov eax,[rsp+4]
    mov [g_df_committed_pos],eax
    mov eax,[g_df_lamp_slot]
    add eax,2
    cmp eax,3
    jb .ib_rp_lamp_ok
    sub eax,3
.ib_rp_lamp_ok:
    mov [g_df_lamp_slot],eax
    xor dword [g_df_ar_slot],1

    ; 5. Replay recorded AQL packets per GPU (with optional P1 early doorbell) -> .lm_sync kicks tail!
.ib_rp_enq:
    mov eax,r12d
    shl eax,3
    lea rdi,[g_df_ib_va]
    lea rdi,[rdi + rax*8]
    lea rsi,[g_df_ib_dw]
    lea rsi,[rsi + rax*4]
    mov edx,8
    mov ecx,[g_early_kick_head]
    call kfd_mgpu_enqueue_ib_all_split
    jmp .lm_sync

.live_rst_ka:
    ; Enable bar=0 atomic-counter pipelining in live-ring mode when TDM_SIG + pipe_flags loaded
    mov dword [g_df_pipe_active],0
    cmp qword [g_df_pipe_flags],0
    je .pipe_init_done
    cmp qword [g_df_kern_va + DF_KID_GEMM_BF16_N128_TDM_SIG * 8],0
    je .pipe_init_done
    mov dword [g_df_pipe_active],1
.pipe_init_done:
    ; Reset kernarg ring cursor on all active GPUs (live-ring path)
    xor ebx,ebx
.rst_ka:
    cmp ebx,[g_df_n_gpus]
    jge .chk_embed
    mov edi,ebx
    call df_r_get_ws
    mov qword [rax + DfGpuWs.ka_cursor],0
    inc ebx
    jmp .rst_ka

    ; ========================================================================
    ; Stage 0a (target-integrated): Embed [last_tok_id, MASK x7] -> DF_WS_X_F32
    ; + weightless RMSNorm (eps=1e-5) + slice F32 TAPS_CTX -> BF16 TAPS_BF16
    ; ========================================================================
.chk_embed:
    cmp qword [g_df_embed_tokens],0
    je .stage_fc

    xor ebx,ebx                 ; g = 0..n_gpus-1
.emb_gpu:
    cmp ebx,[g_df_n_gpus]
    jge .emb_fence
    lea r8,[g_df_embed_tokens]
    mov r12,[r8 + rbx*8]        ; embed_va
    test r12,r12
    jz .emb_next_g

    mov edi,ebx
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.ws_base]
    lea r13,[rbp + DF_WS_X_F32] ; dst_base = x_f32[8, 8192]

    ; Fast GPU path: k_embed_lookup_b8 (zero CPU PCIe BAR reads!)
    ; For B <= 8: 1 dispatch [cur_tok, MASK x (B-1)].
    ; For B > 8 (B=16): 2 concurrent dispatches (rows 0..7 + nobar rows 8..B-1).
    mov edi,ebx
    mov esi,DF_KID_EMBED_LOOKUP_B8
    call df_r_get_kern
    test rax,rax
    jz .emb_cpu_fb
    mov r15,rax

    mov r14d,[rsp+16]           ; r14d = B (8 or 16)
    mov edi,ebx
    mov esi,64
    call df_r_alloc_ka          ; note: clobbers rcx/rdx; compute batch 0 count after!
    cmp dword [g_df_ib_recording],0
    je .emb_no_rec
    mov edx,[g_df_ib_rec_slot]
    shl edx,3
    add edx,ebx
    lea r8,[rax + 0x18]         ; &ka.cur_tok
    lea r9,[g_df_ib_tok_ptrs]
    mov [r9 + rdx*8],r8
.emb_no_rec:
    mov ecx,r14d
    cmp ecx,8
    jbe .emb_b1_ok
    mov ecx,8                   ; batch 0 count = min(B, 8)
.emb_b1_ok:
    mov [rax + 0x00],r13        ; out_f32 = ws.x_f32
    mov [rax + 0x08],r12        ; embed_bf16 = g_df_embed_tokens[g]
    mov dword [rax + 0x10],DF_HIDDEN
    mov [rax + 0x14],ecx
    mov edx,[rsp+0]             ; slot 0 = cur_tok
    mov [rax + 0x18],edx
    mov dword [rax + 0x1C],DF_MASK_TOKEN_ID
    mov dword [rax + 0x20],DF_MASK_TOKEN_ID
    mov dword [rax + 0x24],DF_MASK_TOKEN_ID
    mov dword [rax + 0x28],DF_MASK_TOKEN_ID
    mov dword [rax + 0x2C],DF_MASK_TOKEN_ID
    mov dword [rax + 0x30],DF_MASK_TOKEN_ID
    mov dword [rax + 0x34],DF_MASK_TOKEN_ID
    mov qword [rax + 0x38],0

    ; grid_x = batch * (DF_HIDDEN / 512) * 64 = batch << 10
    shl ecx,10
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue

    ; Batch 1 (concurrent nobar) for rows 8..B-1 when B > 8 (all MASK_TOKEN_ID)
    cmp r14d,8
    jbe .emb_next_g
    sub r14d,8                  ; r14d = B - 8 (8 for B=16)

    mov edi,ebx
    mov esi,64
    call df_r_alloc_ka
    lea rdx,[r13 + (8 * DF_HIDDEN * 4)] ; ws.x_f32 + 256 KiB (row 8)
    mov [rax + 0x00],rdx
    mov [rax + 0x08],r12
    mov dword [rax + 0x10],DF_HIDDEN
    mov [rax + 0x14],r14d
    mov dword [rax + 0x18],DF_MASK_TOKEN_ID
    mov dword [rax + 0x1C],DF_MASK_TOKEN_ID
    mov dword [rax + 0x20],DF_MASK_TOKEN_ID
    mov dword [rax + 0x24],DF_MASK_TOKEN_ID
    mov dword [rax + 0x28],DF_MASK_TOKEN_ID
    mov dword [rax + 0x2C],DF_MASK_TOKEN_ID
    mov dword [rax + 0x30],DF_MASK_TOKEN_ID
    mov dword [rax + 0x34],DF_MASK_TOKEN_ID
    mov qword [rax + 0x38],0

    mov ecx,r14d
    shl ecx,10                  ; (B - 8) * 1024
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar
    jmp .emb_next_g

.emb_cpu_fb:
    xor r14d,r14d               ; slot b = 0..B-1
.emb_slot:
    cmp r14d,[rsp+16]
    jge .emb_next_g
    mov eax,DF_MASK_TOKEN_ID
    test r14d,r14d
    jnz .emb_have_tok
    mov eax,[rsp+0]             ; slot 0 = last_tok_id
.emb_have_tok:
    ; src = embed_va + tok * 8192 * 2
    mov r8,rax
    shl r8,14                   ; * 16384
    add r8,r12
    ; dst = x_f32 + b * 8192 * 4
    mov r9,r14
    shl r9,15                   ; * 32768
    add r9,r13
    xor ecx,ecx
.emb_elem:
    cmp ecx,DF_HIDDEN
    jge .emb_next_slot
    movzx eax,word [r8 + rcx*2]
    shl eax,16
    mov [r9 + rcx*4],eax
    inc ecx
    jmp .emb_elem
.emb_next_slot:
    inc r14d
    jmp .emb_slot
.emb_next_g:
    inc ebx
    jmp .emb_gpu

.emb_fence:
    sfence

    ; Convert TAPS_CTX[8, 40960] slice -> TAPS_BF16[8, fc_k_pg] when n_new > 0
    ; (Note: DFlash2 uses raw target embed_tokens WITHOUT embed_norm!)
    cmp dword [rsp+24],0
    jle .stage_fc

    xor ebx,ebx
.taps_gpu:
    cmp ebx,[g_df_n_gpus]
    jge .stage_fc

    mov edi,ebx
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.ws_base]

    ; Convert GPU g's column slice [g*fc_k_pg .. (g+1)*fc_k_pg) for all 8 slots.
    ; Fast fused FP8 path: 1 single k_df_taps_f32_to_fp8 dispatch (nobar=1, signals stage 78)
    ; replaces 8x k_f32_to_bf16 + 1x k_df_quant_act_bf16_to_fp8 + 1x bar=1!
    mov eax,[g_df_fc_k_pg]
    imul eax,ebx
    shl eax,2                   ; col_off_bytes = g * fc_k_pg * 4
    mov r12d,eax
    cmp qword [g_df_fc_fp8],0
    je .taps_bf16_fb
    cmp qword [g_df_kern_va + DF_KID_TAPS_F32_TO_FP8 * 8],0
    je .taps_bf16_fb
    mov edi,ebx
    mov esi,78                  ; stage 78: taps_f32_to_fp8 -> fc (64 waves)
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[rbp + DF_WS_TAPS_BF16]
    lea rdx,[rbp + DF_WS_SEL_PROJ]
    lea rcx,[rbp + DF_WS_TAPS_CTX]
    add rcx,r12
    mov r8d,DF_BLOCK_SIZE
    mov r9d,[g_df_fc_k_pg]
    call df_disp_taps_f32_to_fp8
    jmp .taps_next_g
.taps_bf16_fb:
    xor r14d,r14d               ; b = 0..7
.taps_slot:
    cmp r14d,DF_BLOCK_SIZE
    jge .taps_next_g
    ; src = ws_base + DF_WS_TAPS_CTX + b * (DF_FC_IN * 4) + col_off_bytes
    mov eax,r14d
    imul eax,eax,(DF_FC_IN * 4)
    add eax,r12d
    lea rdx,[rbp + DF_WS_TAPS_CTX]
    add rdx,rax
    ; dst = ws_base + DF_WS_TAPS_BF16 + b * (fc_k_pg * 2)
    mov ecx,[g_df_fc_k_pg]
    mov eax,ecx
    shl eax,1
    imul eax,r14d
    lea rsi,[rbp + DF_WS_TAPS_BF16]
    add rsi,rax
    mov edi,ebx
    mov r8d,1                   ; nobar = 1 for ALL slots b=0..7 (disjoint from k_embed_lookup_b8 -> X_F32!)
    call df_disp_f32_to_bf16_nb
    inc r14d
    jmp .taps_slot
.taps_next_g:
    inc ebx
    jmp .taps_gpu

    ; ========================================================================
    ; Stage 0: fc (B=8, 40960 -> 8192) + XGMI AR + hidden_norm -> CTX_F32 / X_F32
    ; (Skip in target-integrated mode if n_new == 0)
    ; ========================================================================
.stage_fc:
    cmp qword [g_df_embed_tokens],0
    je .fc_run_standalone
    cmp dword [rsp+24],0
    jle .layers_start
    ; Target-integrated mode: DF_WS_TAPS_CTX is [8, 5, 8192] (n_new <= 8), so fc uses M = 8
    mov dword [g_df_cur_M],DF_BLOCK_SIZE
    jmp .fc_run
.fc_run_standalone:
    ; Standalone benchmark mode: fc produces X_F32[B, 8192], so fc uses M = B (8 or 16)
    mov eax,[rsp+16]
    mov [g_df_cur_M],eax
.fc_run:
    ; Check if 8-WG 1-hop Lamport AR can fuse fc Split-K reduction (eliminates reduce_splitk + barrier!)
    mov r14d,0
    cmp dword [g_df_n_gpus],8
    jne .fc_gpu_init
    cmp qword [g_df_lamp_inboxes],0
    je .fc_gpu_init
    cmp qword [g_df_kern_va + DF_KID_LAMPORT_AR_1HOP_W8G * 8],0
    je .fc_gpu_init
    mov r14d,1                  ; r14d = fuse_sk_ar
.fc_gpu_init:
    xor ebx,ebx
.fc_gpu:
    cmp ebx,[g_df_n_gpus]
    jge .fc_ar
    mov edi,ebx
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.ws_base]
    mov r13,[rax + DfGpuWs.sk_partials]

    test r14d,r14d
    jz .fc_gpu_unfused
    cmp qword [g_df_embed_tokens],0
    je .fc_no_taps_wait
    cmp qword [g_df_fc_fp8],0
    je .fc_no_taps_wait
    cmp qword [g_df_kern_va + DF_KID_TAPS_F32_TO_FP8 * 8],0
    je .fc_no_taps_wait
    mov edi,ebx
    mov esi,78                  ; bar=0 wait on k_df_taps_f32_to_fp8 (64 waves!)
    mov edx,(DF_BLOCK_SIZE * 8)
    call df_pipe_set_wait
    lea rax,[rbp + DF_WS_SEL_PROJ]
    mov [g_df_fp8_scale_a_ptr],rax
.fc_no_taps_wait:
    mov edi,ebx
    xor esi,esi                 ; stage 0: fc -> fc_ar
    call df_pipe_set_sig
    mov edi,ebx
    mov rsi,r13                 ; C_out = ws.sk_partials (reduced inside 1-hop Lamport AR!)
    lea rdx,[rbp + DF_WS_TAPS_BF16]
    lea r9,[g_df_fc]
    mov rcx,[r9 + rbx*8]
    lea r9,[g_df_fc_fp8]
    mov rax,[r9 + rbx*8]
    test rax,rax
    jz .fc_w_ok
    mov rcx,rax
    lea r9,[g_df_fc_sc]
    mov rax,[r9 + rbx*8]
    mov [g_df_fp8_scale_ptr],rax
.fc_w_ok:
    mov r8d,DF_HIDDEN
    mov r9d,[g_df_fc_k_pg]
    mov r10d,4
    xor r11d,r11d
    call df_disp_gemm_bf16_raw
    jmp .fc_gpu_next
.fc_gpu_unfused:
    lea r8,[g_df_ar_partials]
    mov rsi,[r8 + rbx*8]        ; C_out = g_df_ar_partials[g] + ping-pong slot
    cmp dword [g_df_ar_slot],0
    je .fc_ar_off_ok
    add rsi,DF_AR_BYTES
.fc_ar_off_ok:
    lea rdx,[rbp + DF_WS_TAPS_BF16]
    lea r9,[g_df_fc]
    mov rcx,[r9 + rbx*8]        ; B_bf16 = g_df_fc[g]
    mov edi,ebx
    mov r8d,DF_HIDDEN           ; N = 8192
    mov r9d,[g_df_fc_k_pg]      ; K = 40960 / n_gpus (5120 in TP8)
    mov r10d,4                  ; split_k = 4 -> 256 WGs (100% CU saturation!)
    call df_disp_gemm_bf16
.fc_gpu_next:
    inc ebx
    jmp .fc_gpu

.fc_ar:
    mov edi,[g_df_cur_M]
    shl edi,13                  ; M * DF_HIDDEN (65536 for B=8, 131072 for standalone B=16)
    mov esi,1
    test r14d,r14d
    jz .fc_ar_call
    mov esi,4                   ; fused split_k = 4!
    mov dword [g_df_ar_pipe_stage],0
    mov eax,[g_df_cur_M]
    add eax,15
    shr eax,4
    shl eax,10                  ; m_tiles * 64 * 4 * 4 = m_tiles * 1024 waves
    mov [g_df_ar_pipe_waves],eax
    cmp qword [g_df_l_fp8],0
    je .fc_ar_call
    cmp qword [g_df_kern_va + DF_KID_RMSNORM_FP8 * 8],0
    je .fc_ar_call
    mov dword [g_df_ar_sig_stage],79 ; stage 79: fc_ar -> hidden_norm (k_df_rmsnorm_fp8)
.fc_ar_call:
    call df_allreduce_sk
    test rax,rax
    js .ret_err
    ; Kick GPUs early in live-ring mode so Stage 0 runs while CPU enqueues layers 0..4!
    cmp dword [g_df_ib_recording],0
    jne .fc_no_kick
    call kfd_mgpu_kick_all
.fc_no_kick:

    ; Fused hidden_norm: read 100% local DF_WS_AR_LOCAL (use_sys=0) ->
    ; FP8 fast path: k_df_rmsnorm_fp8 writes CTX_FP8 (+0x40000) + CTX_SCALE_A (SEL_PROJ+256) + CTX_F32/X_F32
    ; with ZERO standalone k_df_quant_act_bf16_to_fp8 and bar=0 wait on fc_ar stage 79!
    xor ebx,ebx
.hnorm_gpu:
    cmp ebx,[g_df_n_gpus]
    jge .layers_start
    mov edi,ebx
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.ws_base]

    cmp qword [g_df_l_fp8],0
    je .hnorm_bf16
    cmp qword [g_df_kern_va + DF_KID_RMSNORM_FP8 * 8],0
    je .hnorm_bf16
    test r14d,r14d
    jz .hnorm_fp8_nw
    mov edi,ebx
    mov esi,79                  ; bar=0 wait on fc_ar (M_fc * 32 waves)
    mov edx,[g_df_cur_M]
    shl edx,5
    call df_pipe_set_wait
.hnorm_fp8_nw:
    cmp qword [g_df_embed_tokens],0
    jne .hnorm_fp8_ns
    mov edi,ebx
    mov esi,86                  ; standalone: signal stage 86 for il=0 input_layernorm
    call df_pipe_set_sig
.hnorm_fp8_ns:
    mov edi,ebx
    lea rsi,[rbp + DF_WS_TAPS_BF16 + 0x40000] ; y_fp8 = CTX_FP8
    lea rdx,[rbp + DF_WS_SEL_PROJ + 256]      ; y_scale = CTX_SCALE_A
    lea rcx,[rbp + DF_WS_X_F32]
    cmp qword [g_df_embed_tokens],0
    je .hnorm_fp8_yf_ok
    lea rcx,[rbp + DF_WS_CTX_F32]
.hnorm_fp8_yf_ok:
    lea r8,[rbp + DF_WS_AR_LOCAL]
    lea r9,[g_df_hidden_norm]
    mov r9,[r9 + rbx*8]
    call df_disp_rmsnorm_fp8
    jmp .hnorm_next

.hnorm_bf16:
    mov edi,ebx
    lea rsi,[rbp + DF_WS_TAPS_BF16] ; y_bf16 = persistent CTX_BF16 (dead after fc!)
    lea rdx,[rbp + DF_WS_X_F32]
    cmp qword [g_df_embed_tokens],0
    je .hnorm_dst_ok
    lea rdx,[rbp + DF_WS_CTX_F32]
.hnorm_dst_ok:
    lea rcx,[rbp + DF_WS_AR_LOCAL]
    lea r8,[g_df_hidden_norm]
    mov r8,[r8 + rbx*8]
    xor r9d,r9d                 ; use_sys = 0, flags = 0
    call df_disp_rmsnorm_bf16

    ; If FP8 WMMA active, pre-quantize CTX_BF16 -> CTX_FP8 (+0x40000) + CTX_SCALE_A (SEL_PROJ+256) ONCE!
    cmp qword [g_df_l_fp8],0
    je .hnorm_next
    mov edi,ebx
    lea rsi,[rbp + DF_WS_TAPS_BF16 + 0x40000]
    lea rdx,[rbp + DF_WS_SEL_PROJ + 256]
    lea rcx,[rbp + DF_WS_TAPS_BF16]
    mov r8d,[g_df_cur_M]
    mov r9d,DF_HIDDEN
    call df_disp_bf16_to_fp8
.hnorm_next:
    inc ebx
    jmp .hnorm_gpu

    ; ========================================================================
    ; Stage 1: 5 DFlash2 Layers (ZERO host syncs across all 5 layers!)
    ; ========================================================================
.layers_start:
    mov eax,[rsp+16]
    mov [g_df_cur_M],eax        ; All draft-block ops run at M = B (8 or 16)
    xor r14d,r14d               ; r14d = il (0..4)
.layer_lp:
    cmp r14d,DF_N_LAYER
    jge .stage_final

    ; --- 1a. Attention block per GPU: input_ln || ctx K/V -> attn_conv -> Q/K/V -> GQA -> O-proj ---
    xor ebx,ebx                 ; g = 0..n_gpus-1
.attn_gpu:
    cmp ebx,[g_df_n_gpus]
    jge .attn_ar

    mov edi,ebx
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.ws_base]     ; rbp = ws_base[g]
    mov r13,[rax + DfGpuWs.sk_partials] ; r13 = sk_partials[g]

    mov edi,ebx
    mov esi,r14d
    call df_st_get_layer
    mov r12,rax                 ; r12 = DFlashLayer*

    ; Wave 1: Fused input_layernorm (X_F32 -> NORM_BF16 + NORM_F32, 0 extra f32_to_bf16!)
    ; For il > 0, if k_df_dyn_conv_res_rmsnorm is loaded, previous layer's .mlp_res_gpu ALREADY
    ; computed NORM_BF16 + NORM_F32 — skip input_layernorm completely!
    test r14d,r14d
    jz .attn_ln_go
    cmp qword [g_df_kern_va + DF_KID_DYN_CONV_RES_RMSNORM * 8],0
    jne .attn_ctx_kv
.attn_ln_go:
    ; Fast fused FP8 RMSNorm for il == 0 (eliminates standalone quant + bar=1 before attn_conv_proj!)
    test r14d,r14d
    jnz .attn_ln_bf16
    cmp qword [g_df_l_fp8],0
    je .attn_ln_bf16
    cmp qword [g_df_kern_va + DF_KID_RMSNORM_FP8 * 8],0
    je .attn_ln_bf16
    cmp qword [g_df_embed_tokens],0
    je .attn_ln_fp8_st
    cmp qword [g_df_kern_va + DF_KID_EMBED_LOOKUP_B8 * 8],0
    je .attn_ln_bf16            ; CPU embed fallback needs use_sys=1
    ; Live E2E il=0: bar=1 ensures both k_embed_lookup_b8 and hidden_norm completed!
    jmp .attn_ln_fp8_sig
.attn_ln_fp8_st:
    ; Standalone il=0: bar=0 wait on hidden_norm stage 86 (M * 8 waves)
    mov edi,ebx
    mov esi,86
    mov edx,[g_df_cur_M]
    shl edx,3
    call df_pipe_set_wait
.attn_ln_fp8_sig:
    mov edi,ebx
    mov esi,85                  ; signal stage 85 for bar=0 il=0 attn_conv_proj!
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[rbp + DF_WS_NORM_BF16]
    lea rdx,[rbp + DF_WS_NORM_BF16 + 0x20000]
    lea rcx,[rbp + DF_WS_NORM_F32]
    lea r8,[rbp + DF_WS_X_F32]
    mov r9,[r12 + DFlashLayer.input_layernorm]
    call df_disp_rmsnorm_fp8
    jmp .attn_ctx_kv
.attn_ln_bf16:
    mov edi,ebx
    lea rsi,[rbp + DF_WS_NORM_BF16]
    lea rdx,[rbp + DF_WS_NORM_F32]
    lea rcx,[rbp + DF_WS_X_F32]
    mov r8,[r12 + DFlashLayer.input_layernorm]
    xor r9d,r9d                 ; use_sys = 0, flags = 0
    test r14d,r14d
    jnz .attn_ln_disp
    cmp qword [g_df_embed_tokens],0
    je .attn_ln_disp
    cmp qword [g_df_kern_va + DF_KID_EMBED_LOOKUP_B8 * 8],0
    jne .attn_ln_disp
    mov r9d,(1 << 16)           ; CPU embed fallback: use_sys = 1 for PCIe-BAR L2 coherence
.attn_ln_disp:
    call df_disp_rmsnorm_bf16

.attn_ctx_kv:

    ; Wave 1 (concurrent nobar): if target-integrated and n_new > 0, launch Context K || V
    ; reading persistent CTX_BF16 (DF_WS_TAPS_BF16, written once by hidden_norm with M=8!)
    ; into disjoint sk_partials slices DF_SK_OFF_K / DF_SK_OFF_V (sk=16).
    ; When k_df_qkv_norm_rope_128 & kv_proj are loaded, fuse ctx_k + ctx_v into 1 GEMM!
    cmp qword [g_df_embed_tokens],0
    je .attn_conv_gemm
    cmp dword [rsp+24],0
    jle .attn_conv_gemm

    mov dword [g_df_cur_M],DF_BLOCK_SIZE
    cmp qword [g_df_kern_va + DF_KID_QKV_NORM_ROPE_128 * 8],0
    je .ctx_kv_unfused
    cmp qword [r12 + DFlashLayer.kv_proj],0
    je .ctx_kv_unfused
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_K]
    lea rdx,[rbp + DF_WS_TAPS_BF16]
    mov rcx,[r12 + DFlashLayer.kv_proj]
    imul eax,ebx,DF_N_LAYER
    add eax,r14d
    imul eax,eax,6
    inc eax                     ; mat_idx = 1 (qkv_proj)
    lea r8,[g_df_l_fp8]
    mov r9,[r8 + rax*8]
    test r9,r9
    jz .ctx_kv_w_ok
    lea rdx,[rbp + DF_WS_TAPS_BF16 + 0x40000] ; CTX_FP8!
    lea r10,[rbp + DF_WS_SEL_PROJ + 256]      ; CTX_SCALE_A!
    mov [g_df_fp8_scale_a_ptr],r10
    mov r10d,[g_df_q_dim_pg]
    mov r11,r10
    shl r11,13                  ; q_dim_pg * DF_HIDDEN (8192)
    lea rcx,[r9 + r11]          ; kv_fp8 = qkv_fp8 + q_dim_pg * 8192
    lea r8,[g_df_l_sc]
    mov r9,[r8 + rax*8]
    shl r10,2                   ; q_dim_pg * 4
    add r9,r10                  ; kv_sc = qkv_sc + q_dim_pg * 4
    mov [g_df_fp8_scale_ptr],r9
.ctx_kv_w_ok:
    push rdx
    mov edi,ebx
    lea esi,[r14d + 80]         ; stage (80 + il): ctx_kv_proj -> ctx qkv_norm_rope (bar=0!)
    call df_pipe_set_sig
    pop rdx
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_K]
    mov r8d,[g_df_kv_dim_pg]
    shl r8d,1                   ; N = 2 * kv_dim_pg (256 in TP8)
    mov r9d,DF_HIDDEN
    mov r10d,16
    mov r11d,1                  ; nobar = 1 (concurrent with input_layernorm / prev mlp_res!)
    call df_disp_gemm_bf16_raw
    jmp .ctx_kv_gemm_done
.ctx_kv_unfused:
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_K]
    lea rdx,[rbp + DF_WS_TAPS_BF16]
    mov rcx,[r12 + DFlashLayer.k_proj]
    mov r8d,[g_df_kv_dim_pg]
    mov r9d,DF_HIDDEN
    mov r10d,16
    mov r11d,1                  ; nobar = 1 (concurrent with input_layernorm!)
    call df_disp_gemm_bf16_raw

    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_V]
    lea rdx,[rbp + DF_WS_TAPS_BF16]
    mov rcx,[r12 + DFlashLayer.v_proj]
    mov r8d,[g_df_kv_dim_pg]
    mov r9d,DF_HIDDEN
    mov r10d,16
    mov r11d,1                  ; nobar = 1 (concurrent with input_layernorm || Context K!)
    call df_disp_gemm_bf16_raw
.ctx_kv_gemm_done:
    mov eax,[rsp+16]
    mov [g_df_cur_M],eax

.attn_conv_gemm:
    ; Wave 2: attn_conv_proj (replicated [2048, 8192], sk=16 -> DF_SK_OFF_CONV), signal stage (1 + il*6)
    ; il == 0: bar=0 wait on k_df_rmsnorm_fp8 (stage 85) when active!
    ; il > 0: bar=0 wait on previous layer's mlp_conv_res_rmsnorm (stage 53+(il-1)*6) even in live E2E!
    test r14d,r14d
    jnz .acg_wait_prev
    cmp qword [g_df_l_fp8],0
    je .acg_no_wait
    cmp qword [g_df_kern_va + DF_KID_RMSNORM_FP8 * 8],0
    je .acg_no_wait
    cmp qword [g_df_embed_tokens],0
    je .acg_wait_il0
    cmp qword [g_df_kern_va + DF_KID_EMBED_LOOKUP_B8 * 8],0
    je .acg_no_wait
.acg_wait_il0:
    mov esi,85
    mov edx,[g_df_cur_M]
    shl edx,3                   ; M * 8 waves
    mov edi,ebx
    call df_pipe_set_wait
    jmp .acg_no_wait
.acg_wait_prev:
    cmp dword [rsp+24],0
    jle .acg_do_wait_prev
    ; In live E2E (n_new>0), only need bar=1 if ctx_kv fell back to unfused path
    cmp qword [g_df_kern_va + DF_KID_QKV_NORM_ROPE_128 * 8],0
    je .acg_no_wait
    cmp qword [r12 + DFlashLayer.kv_proj],0
    je .acg_no_wait
.acg_do_wait_prev:
    lea esi,[r14d - 1]
    imul esi,esi,6
    add esi,53                  ; 48 + (il-1)*6 + 5
    mov edx,[g_df_cur_M]
    shl edx,3                   ; M * 8 waves
    mov edi,ebx
    call df_pipe_set_wait
.acg_no_wait:
    imul esi,r14d,6
    inc esi
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov esi,r14d
    xor edx,edx                 ; mat_idx = 0 (attn_conv_proj)
    mov rcx,[r12 + DFlashLayer.attn_conv_proj]
    call df_sel_layer_w
    ; DF_WS_NORM_BF16 is ALREADY per-row FP8 for il>0 (dyn_conv_res_rmsnorm) AND il==0 (k_df_rmsnorm_fp8)!
    cmp qword [g_df_fp8_scale_ptr],0
    je .acg_sc_ok
    test r14d,r14d
    jnz .acg_sc_gt0
    cmp qword [g_df_kern_va + DF_KID_RMSNORM_FP8 * 8],0
    je .acg_sc_ok
    cmp qword [g_df_embed_tokens],0
    je .acg_sc_set
    cmp qword [g_df_kern_va + DF_KID_EMBED_LOOKUP_B8 * 8],0
    je .acg_sc_ok
    jmp .acg_sc_set
.acg_sc_gt0:
    cmp qword [g_df_kern_va + DF_KID_DYN_CONV_RES_RMSNORM * 8],0
    je .acg_sc_ok
.acg_sc_set:
    lea rax,[rbp + DF_WS_NORM_BF16 + 0x20000]
    mov [g_df_fp8_scale_a_ptr],rax
.acg_sc_ok:
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_CONV]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov r8d,DF_CONV_PROJ_OUT
    mov r9d,DF_HIDDEN
    mov r10d,16
    xor r11d,r11d               ; nobar = 0
    call df_disp_gemm_bf16_raw

    ; Wave 2 (concurrent nobar): Fused Split-K Reduce + Context K norm+RoPE -> k_ring
    ; & Fused Split-K Reduce + Context V copy -> v_ring!
    cmp qword [g_df_embed_tokens],0
    je .attn_conv_red
    cmp dword [rsp+24],0
    jle .attn_conv_red

    cmp qword [g_df_kern_va + DF_KID_QKV_NORM_ROPE_128 * 8],0
    je .ctx_rope_unfused
    cmp qword [r12 + DFlashLayer.kv_proj],0
    je .ctx_rope_unfused

    ; Single fused k_df_qkv_norm_rope_128 dispatch for BOTH Context K and Context V!
    ; bar=0 wait on ctx_kv_proj stage (80 + il) -> waves = ceil(2*kv_dim_pg / 128) * 16 * 4!
    mov edx,[g_df_kv_dim_pg]
    shl edx,1
    add edx,127
    shr edx,7
    shl edx,6                   ; * 16 (sk) * 4 (waves/WG)
    lea esi,[r14d + 80]
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    inc esi
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov esi,DF_KID_QKV_NORM_ROPE_128
    call df_r_get_kern
    mov r15,rax
    mov edi,ebx
    mov esi,96
    call df_r_alloc_ka
    mov qword [rax + 0x00],0    ; out_q = NULL
    mov rdx,[r12 + DFlashLayer.k_ring]
    mov [rax + 0x08],rdx        ; out_k = k_ring
    mov rdx,[r12 + DFlashLayer.v_ring]
    mov [rax + 0x10],rdx        ; out_v = v_ring
    lea rdx,[r13 + DF_SK_OFF_K]
    mov [rax + 0x18],rdx        ; in_partials
    mov qword [rax + 0x20],0    ; q_norm = NULL
    mov rdx,[r12 + DFlashLayer.k_norm]
    mov [rax + 0x28],rdx        ; k_norm
    mov edx,[rsp+24]
    mov [rax + 0x30],edx        ; n_tok = n_new (1..8)
    mov dword [rax + 0x34],0    ; n_q_heads = 0
    mov ecx,[g_df_kv_per_gpu]
    mov [rax + 0x38],ecx        ; n_kv_heads = kv_per_gpu
    mov edx,[rsp+28]
    mov [rax + 0x3C],edx        ; base_pos = start_pos
    mov dword [rax + 0x40],2047 ; ring_mask = 2047
    mov dword [rax + 0x44],(16 | (DF_BLOCK_SIZE << 16)) ; split_k=16, slice_M=8
    mov rdx,[g_df_wait_ptr]
    mov [rax + 0x48],rdx        ; done_flag_ptr = ctx_kv_proj stage (80+il)
    mov edx,[g_df_wait_cnt]
    mov [rax + 0x50],edx        ; target_cnt
    mov dword [rax + 0x54],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rax + 0x58],rdx        ; sig_flag_ptr
    mov qword [g_df_sig_ptr],0
    ; grid_x = ((8 * 2 * kv_per_gpu + 7) / 8) * 256 = (kv_per_gpu * 2) * 256 (2 WGs in TP8 -> 16 waves!)
    shl ecx,1                   ; 2 * kv_per_gpu
    shl ecx,8                   ; * 256 (eff_n_tok=8 cancels /8!)
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar
    jmp .attn_conv_red

.ctx_rope_unfused:
    imul esi,r14d,6
    inc esi
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov rsi,[r12 + DFlashLayer.k_ring]
    lea rdx,[r13 + DF_SK_OFF_K]
    mov rcx,[r12 + DFlashLayer.k_norm]
    mov r8d,[rsp+24]            ; n_tok = n_new (1..8)
    mov r9d,[g_df_kv_per_gpu]   ; n_heads = kv_per_gpu
    mov r10d,[rsp+28]           ; base_pos = start_pos
    mov r11d,(2047 | 0x80000000) ; ring_mask = 2047, flags = 0, nobar = 1
    mov eax,(16 | (DF_BLOCK_SIZE << 16)) ; split_k=16, slice_M=8
    call df_disp_qk_norm_rope_128

    imul esi,r14d,6
    inc esi
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov rsi,[r12 + DFlashLayer.v_ring]
    lea rdx,[r13 + DF_SK_OFF_V]
    xor ecx,ecx
    mov r8d,[rsp+24]            ; n_tok = n_new (1..8)
    mov r9d,[g_df_kv_per_gpu]   ; n_heads = kv_per_gpu
    mov r10d,[rsp+28]           ; base_pos = start_pos
    mov r11d,(2047 | (4 << 16) | 0x80000000) ; ring_mask=2047, flags=4, nobar=1
    mov eax,(16 | (DF_BLOCK_SIZE << 16)) ; split_k=16, slice_M=8
    call df_disp_qk_norm_rope_128

.attn_conv_red:
.attn_conv_prep:
    ; Wave 3 (fused + bar=0 pipelined!): wait stage (1 + il*6), signal stage (48 + il*6) for Q||K||V!
    imul esi,r14d,6
    inc esi
    mov edx,[g_df_cur_M]
    add edx,15
    shr edx,4
    shl edx,10
    cmp qword [g_df_embed_tokens],0
    je .ac_wait_go
    cmp dword [rsp+24],0
    jle .ac_wait_go
    mov eax,[g_df_kv_per_gpu]
    shl eax,4                   ; 2 * ceil(8 * kv_per_gpu / 8) * 8 = kv_per_gpu * 16 waves
    add edx,eax
.ac_wait_go:
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,48
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[rbp + DF_WS_NORM_BF16]
    lea rdx,[rbp + DF_WS_NORM_F32]
    lea rcx,[r13 + DF_SK_OFF_CONV]
    mov r8,[r12 + DFlashLayer.attn_conv_base]
    mov r9d,16
    lea r10,[rbp + DF_WS_CONV_DYN]
    call df_disp_dyn_conv_side0

    ; Q || K || V projections -> fused single qkv_proj GEMM + single k_df_qkv_norm_rope_128!
    cmp qword [g_df_kern_va + DF_KID_QKV_NORM_ROPE_128 * 8],0
    je .blk_qkv_unfused
    cmp qword [r12 + DFlashLayer.qkv_proj],0
    je .blk_qkv_unfused

    ; 1. Fused QKV GEMM: N = q_dim_pg + 2 * kv_dim_pg (1280 in TP8, 2560 in TP4), sk = 16 -> DF_SK_OFF_Q
    imul esi,r14d,6
    add esi,48
    mov edx,[g_df_cur_M]
    shl edx,4                   ; M * 16 waves (128 at B=8)
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,2
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov esi,r14d
    mov edx,1                   ; mat_idx = 1 (qkv_proj)
    mov rcx,[r12 + DFlashLayer.qkv_proj]
    call df_sel_layer_w
    cmp qword [g_df_fp8_scale_ptr],0
    je .qkv_sc_ok
    lea rax,[rbp + DF_WS_NORM_BF16 + 0x20000]
    mov [g_df_fp8_scale_a_ptr],rax
.qkv_sc_ok:
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_Q]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov r8d,[g_df_kv_dim_pg]
    shl r8d,1
    add r8d,[g_df_q_dim_pg]     ; N = q_dim_pg + 2 * kv_dim_pg
    mov r9d,DF_HIDDEN
    mov r10d,16
    xor r11d,r11d
    call df_disp_gemm_bf16_raw

    ; 2. Fused Block Q+K+V Split-K Reduce + Norm + RoPE (1 dispatch instead of 3!)
    mov edx,[g_df_kv_dim_pg]
    shl edx,1
    add edx,[g_df_q_dim_pg]     ; N_qkv = q_dim_pg + 2 * kv_dim_pg
    add edx,127
    shr edx,7                   ; wg_tiles_n = ceil(N_qkv / 128)
    shl edx,6                   ; * 16 (sk) * 4 (waves/WG) = * 64
    mov eax,[g_df_cur_M]
    add eax,15
    shr eax,4
    imul edx,eax
    imul esi,r14d,6
    add esi,2
    mov edi,ebx
    call df_pipe_set_wait
    lea esi,[r14d + 42]         ; signal stage (42 + il) for bar=0 GQA!
    mov edi,ebx
    call df_pipe_set_sig

    mov edi,ebx
    mov esi,DF_KID_QKV_NORM_ROPE_128
    call df_r_get_kern
    mov r15,rax
    mov edi,ebx
    mov esi,96
    call df_r_alloc_ka
    lea rdx,[rbp + DF_WS_Q_F32]
    mov [rax + 0x00],rdx
    lea rdx,[rbp + DF_WS_K_BLK]
    mov [rax + 0x08],rdx
    lea rdx,[rbp + DF_WS_V_BLK]
    mov [rax + 0x10],rdx
    lea rdx,[r13 + DF_SK_OFF_Q]
    mov [rax + 0x18],rdx
    mov rdx,[r12 + DFlashLayer.q_norm]
    mov [rax + 0x20],rdx
    mov rdx,[r12 + DFlashLayer.k_norm]
    mov [rax + 0x28],rdx
    mov ecx,[rsp+16]            ; B (8 or 16)
    mov [rax + 0x30],ecx
    mov edx,[g_df_q_per_gpu]
    mov [rax + 0x34],edx
    mov r8d,[g_df_kv_per_gpu]
    mov [rax + 0x38],r8d
    mov r9d,[rsp+4]             ; base_pos = ctx_pos
    mov [rax + 0x3C],r9d
    mov dword [rax + 0x40],0    ; ring_mask = 0
    mov dword [rax + 0x44],16   ; split_k = 16, slice_M = n_tok
    mov rdx,[g_df_wait_ptr]
    mov [rax + 0x48],rdx
    mov r9d,[g_df_wait_cnt]
    mov [rax + 0x50],r9d
    mov dword [rax + 0x54],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rax + 0x58],rdx
    mov qword [g_df_sig_ptr],0

    ; grid_x = ((B * (q_per_gpu + 2 * kv_per_gpu) + 7) / 8) * 256 (10 WGs at B=8 TP8 = 80 waves!)
    mov edx,[g_df_kv_per_gpu]
    shl edx,1
    add edx,[g_df_q_per_gpu]    ; H_tot = q_per_gpu + 2 * kv_per_gpu
    imul ecx,edx                ; B * H_tot
    add ecx,7
    shr ecx,3
    shl ecx,8
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    xor r9d,r9d
    cmp qword [rax + 0x48],0
    jne .blk_qkv_nb
    cmp qword [rax + 0x58],0
    jne .blk_qkv_norel
    call kfd_mgpu_enqueue
    jmp .blk_qkv_done
.blk_qkv_norel:
    call kfd_mgpu_enqueue_norel
    jmp .blk_qkv_done
.blk_qkv_nb:
    cmp qword [rax + 0x58],0
    jne .blk_qkv_nb_norel
    call kfd_mgpu_enqueue_nobar
    jmp .blk_qkv_done
.blk_qkv_nb_norel:
    call kfd_mgpu_enqueue_nobar_norel
    jmp .blk_qkv_done

.blk_qkv_unfused:
    ; Q || K || V concurrent projections (sk=16, bar=0 wait on 48 + il*6, all signal stage 2 + il*6!)
    imul esi,r14d,6
    add esi,48
    mov edx,[g_df_cur_M]
    shl edx,4                   ; M * 16 waves (128 at B=8)
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,2
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_Q]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov rcx,[r12 + DFlashLayer.q_proj]
    mov r8d,[g_df_q_dim_pg]
    mov r9d,DF_HIDDEN
    mov r10d,16
    xor r11d,r11d               ; bar=0 automatic via wait_ptr!
    call df_disp_gemm_bf16_raw

    imul esi,r14d,6
    add esi,48
    xor edx,edx
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,2
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_K]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov rcx,[r12 + DFlashLayer.k_proj]
    mov r8d,[g_df_kv_dim_pg]
    mov r9d,DF_HIDDEN
    mov r10d,16
    mov r11d,1                  ; nobar = 1 (concurrent with Q)
    call df_disp_gemm_bf16_raw

    imul esi,r14d,6
    add esi,48
    xor edx,edx
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,2
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_V]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov rcx,[r12 + DFlashLayer.v_proj]
    mov r8d,[g_df_kv_dim_pg]
    mov r9d,DF_HIDDEN
    mov r10d,16
    mov r11d,1                  ; nobar = 1 (concurrent with Q || K)
    call df_disp_gemm_bf16_raw

    ; Fused Split-K Reduce + Block Q || K || V norm+RoPE (bar=0 pipelined on stage 2 + il*6!)
    mov edx,[g_df_q_dim_pg]
    add edx,127
    shr edx,7
    mov eax,[g_df_kv_dim_pg]
    add eax,127
    shr eax,7
    shl eax,1
    add edx,eax
    shl edx,6                   ; * 16 (sk) * 4 (waves/WG) = * 64
    mov eax,[g_df_cur_M]
    add eax,15
    shr eax,4
    imul edx,eax
    imul esi,r14d,6
    add esi,2
    mov edi,ebx
    call df_pipe_set_wait
    lea esi,[r14d + 42]         ; signal stage (42 + il) for bar=0 GQA!
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[rbp + DF_WS_Q_F32]
    lea rdx,[r13 + DF_SK_OFF_Q]
    mov rcx,[r12 + DFlashLayer.q_norm]
    mov r8d,[rsp+16]            ; n_tok = B (8 or 16)
    mov r9d,[g_df_q_per_gpu]
    mov r10d,[rsp+4]            ; base_pos = ctx_pos
    xor r11d,r11d               ; ring_mask = 0, flags = 0 (nobar automatic when wait_ptr != 0!)
    mov eax,16                  ; split_k = 16, slice_M = n_tok
    call df_disp_qk_norm_rope_128

    imul esi,r14d,6
    add esi,2
    xor edx,edx                 ; waves = 0 (reuse same target_cnt as Block Q!)
    mov edi,ebx
    call df_pipe_set_wait
    lea esi,[r14d + 42]
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[rbp + DF_WS_K_BLK]
    lea rdx,[r13 + DF_SK_OFF_K]
    mov rcx,[r12 + DFlashLayer.k_norm]
    mov r8d,[rsp+16]            ; n_tok = B (8 or 16)
    mov r9d,[g_df_kv_per_gpu]
    mov r10d,[rsp+4]            ; base_pos = ctx_pos
    mov r11d,0x80000000         ; ring_mask = 0, flags = 0, nobar = 1 (concurrent with Block Q)
    mov eax,16                  ; split_k = 16, slice_M = n_tok
    call df_disp_qk_norm_rope_128

    imul esi,r14d,6
    add esi,2
    xor edx,edx                 ; waves = 0 (reuse same target_cnt!)
    mov edi,ebx
    call df_pipe_set_wait
    lea esi,[r14d + 42]
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[rbp + DF_WS_V_BLK]
    lea rdx,[r13 + DF_SK_OFF_V]
    xor ecx,ecx
    mov r8d,[rsp+16]            ; n_tok = B (8 or 16)
    mov r9d,[g_df_kv_per_gpu]
    xor r10d,r10d
    mov r11d,((4 << 16) | 0x80000000) ; ring_mask = 0, flags = 4 (copy-only), nobar = 1 (concurrent with Q||K)
    mov eax,16                  ; split_k = 16, slice_M = n_tok
    call df_disp_qk_norm_rope_128
.blk_qkv_done:

    ; GQA: Prefer WMMA 16x16x32 BF16 Split-KV GQA (k_df_gqa_128_wmma_splitkv + parallel merge)
    ; for B=8 TP8 at ctx > 256 (64x less KV traffic across B=8 x n_q=8 sharing 1 KV head!).
    cmp dword [rsp+4],256
    jbe .gqa_try_w8g
    cmp dword [rsp+16],DF_BLOCK_SIZE
    jne .gqa_try_w8g
    cmp dword [g_df_q_per_gpu],8
    jne .gqa_try_w8g
    cmp dword [g_df_kv_per_gpu],1
    jne .gqa_try_w8g
    mov edi,ebx
    mov esi,DF_KID_GQA_128_WMMA_SPLITKV
    call df_r_get_kern
    test rax,rax
    jz .gqa_try_w8g
    mov r15,rax
    mov edi,ebx
    mov esi,DF_KID_GQA_128_WMMA_MERGE
    call df_r_get_kern
    test rax,rax
    jz .gqa_try_w8g
    mov [rsp+40],rax            ; save merge kern_va

    ; Wait on stage (42 + il): blk_qkv_norm_rope waves (80 at B=8 TP8)
    mov edx,80
    lea esi,[r14d + 42]
    mov edi,ebx
    call df_pipe_set_wait
    lea esi,[r14d + 90]         ; stage (90 + il): splitkv -> merge
    mov edi,ebx
    call df_pipe_set_sig

    ; Dynamic n_splits (r8d) & log2 (r9d) from ctx_pos ([rsp+4])
    mov ecx,[rsp+4]
    mov r8d,8
    mov r9d,3
    cmp ecx,512
    jbe .wmma_sp_ok
    mov r8d,16
    mov r9d,4
    cmp ecx,1024
    jbe .wmma_sp_ok
    mov r8d,32
    mov r9d,5
.wmma_sp_ok:
    mov [rsp+36],r8d            ; save n_splits
    shl r9d,16
    or r9d,r8d                  ; splits_packed = n_splits | (log2 << 16)
    push r9

    mov edi,ebx
    mov esi,96
    call df_r_alloc_ka
    pop r9
    mov [rax + 0x00],r13        ; O_part = ws.sk_partials + 0 (<= 1 MiB)
    lea rdx,[rbp + DF_WS_Q_F32]
    mov [rax + 0x08],rdx
    lea rdx,[rbp + DF_WS_K_BLK]
    mov [rax + 0x10],rdx
    lea rdx,[rbp + DF_WS_V_BLK]
    mov [rax + 0x18],rdx
    mov rdx,[r12 + DFlashLayer.k_ring]
    mov [rax + 0x20],rdx
    mov rdx,[r12 + DFlashLayer.v_ring]
    mov [rax + 0x28],rdx
    lea rdx,[r13 + 0x100000]    ; ml_part = ws.sk_partials + 1 MiB (16 KiB)
    mov [rax + 0x30],rdx
    mov ecx,[rsp+4]             ; ctx_pos
    mov [rax + 0x38],ecx
    mov [rax + 0x3C],r9d        ; splits_packed
    mov rdx,[g_df_wait_ptr]
    mov [rax + 0x40],rdx
    mov edx,[g_df_wait_cnt]
    mov [rax + 0x48],edx
    mov dword [rax + 0x4C],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rax + 0x50],rdx
    mov qword [g_df_sig_ptr],0
    mov qword [rax + 0x58],0

    mov ecx,[rsp+36]            ; n_splits
    shl ecx,8                   ; grid_x = n_splits * 256
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,256
    mov r9d,12800
    call kfd_mgpu_enqueue_nobar_norel

    ; Pass 2: k_df_gqa_128_wmma_merge (bar=0 wait stage 90+il, signal stage 49+il*6 for o_proj!)
    mov edx,[rsp+36]
    shl edx,3                   ; n_splits * 8 waves
    lea esi,[r14d + 90]
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,49                  ; stage (49 + il*6): merge -> o_proj (64 waves!)
    mov edi,ebx
    call df_pipe_set_sig

    mov edi,ebx
    mov esi,64
    call df_r_alloc_ka
    lea rdx,[rbp + DF_WS_ATT_BF16]
    mov [rax + 0x00],rdx
    mov [rax + 0x08],r13        ; O_part
    lea rdx,[r13 + 0x100000]
    mov [rax + 0x10],rdx        ; ml_part
    mov dword [rax + 0x18],DF_BLOCK_SIZE
    mov ecx,[rsp+36]
    mov [rax + 0x1C],ecx        ; n_splits
    mov rdx,[g_df_wait_ptr]
    mov [rax + 0x20],rdx
    mov edx,[g_df_wait_cnt]
    mov [rax + 0x28],edx
    mov dword [rax + 0x2C],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rax + 0x30],rdx
    mov qword [g_df_sig_ptr],0
    mov qword [rax + 0x38],0

    mov ecx,(DF_BLOCK_SIZE * 256) ; 8 WGs x 256 threads
    mov edi,ebx
    mov rsi,[rsp+40]            ; merge kern_va
    mov rdx,rax
    mov r8d,256
    xor r9d,r9d
    call kfd_mgpu_enqueue_nobar_norel
    jmp .gqa_done

.gqa_try_w8g:
    ; GQA: prefer 16-WG Fused 8-Way Split-KV + 16.5 KiB LDS Merge k_df_gqa_128_w8g!
    ; (ZERO 512 KiB global partials, ZERO k_df_gqa_merge_128 launch, ZERO merge barrier, 16 WGs < 32!)
    mov edi,ebx
    mov esi,DF_KID_GQA_128_W8G
    call df_r_get_kern
    test rax,rax
    jz .gqa_legacy
    mov r15,rax

    ; Compute Block Q||K||V total waves = (ceil(B*q_pg/8) + 2*ceil(B*kv_pg/8)) * 8
    mov edx,[rsp+16]
    imul edx,[g_df_q_per_gpu]
    add edx,7
    shr edx,3
    mov eax,[rsp+16]
    imul eax,[g_df_kv_per_gpu]
    add eax,7
    shr eax,3
    shl eax,1
    add edx,eax
    shl edx,3                   ; * 8 waves/WG
    lea esi,[r14d + 42]
    mov edi,ebx
    call df_pipe_set_wait

    mov edi,ebx
    mov esi,88
    call df_r_alloc_ka
    lea rdx,[rbp + DF_WS_ATT_BF16]
    mov [rax + 0x00],rdx        ; out_bf16 directly (fused LDS merge!)
    lea rdx,[rbp + DF_WS_Q_F32]
    mov [rax + 0x08],rdx
    lea rdx,[rbp + DF_WS_K_BLK]
    mov [rax + 0x10],rdx
    lea rdx,[rbp + DF_WS_V_BLK]
    mov [rax + 0x18],rdx
    mov rdx,[r12 + DFlashLayer.k_ring]
    mov [rax + 0x20],rdx
    mov rdx,[r12 + DFlashLayer.v_ring]
    mov [rax + 0x28],rdx
    mov dword [rax + 0x30],0
    mov ecx,[rsp+4]             ; ctx_pos
    mov [rax + 0x34],ecx
    mov edx,[rsp+16]            ; B (8 or 16)
    mov [rax + 0x38],edx
    mov ecx,[g_df_q_per_gpu]
    mov [rax + 0x3C],ecx
    mov r8,[g_df_wait_ptr]
    mov [rax + 0x40],r8
    mov r8d,[g_df_wait_cnt]
    mov [rax + 0x48],r8d
    mov dword [rax + 0x4C],0
    mov qword [g_df_wait_ptr],0
    push rax
    imul esi,r14d,6
    add esi,49                  ; signal stage (49 + il*6) for bar=0 o_proj!
    mov edi,ebx
    call df_pipe_set_sig
    pop rax
    mov r8,[g_df_sig_ptr]
    mov [rax + 0x50],r8
    mov qword [g_df_sig_ptr],0
    mov ecx,[g_df_q_per_gpu]

    cmp dword [g_df_ib_recording],0
    je .gqa_w8g_no_rec
    mov edx,[g_df_ib_rec_slot]
    lea r8,[g_df_ib_ctxpos_cnt]
    mov esi,[r8 + rdx*4]
    cmp esi,DF_IB_CTXPOS_CAP
    jae .gqa_w8g_no_rec
    mov r9d,edx
    shl r9d,7
    add r9d,esi
    lea r10,[rax + 0x34]
    lea r11,[g_df_ib_ctxpos_ptrs]
    mov [r11 + r9*8],r10
    inc esi
    mov [r8 + rdx*4],esi
.gqa_w8g_no_rec:
    ; Launch k_df_gqa_128_w8g: block_x = 1024 (32 Wave32s/WG), lds_bytes = 16896 (16.5 KiB), 64 WGs at B=8 TP8 (1 head/WG x 32 splits)!
    mov edx,[rsp+16]
    imul ecx,edx                ; total_heads
    shl ecx,10                  ; * 1024 threads (1 head/WG -> 64 WGs at B=8 TP8, 128 WGs at B=16)
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,1024
    mov r9d,16896
    cmp qword [rax + 0x40],0
    jne .gqa_w8g_nb
    cmp qword [rax + 0x50],0
    jne .gqa_w8g_norel
    call kfd_mgpu_enqueue
    jmp .gqa_done
.gqa_w8g_norel:
    call kfd_mgpu_enqueue_norel
    jmp .gqa_done
.gqa_w8g_nb:
    cmp qword [rax + 0x50],0
    jne .gqa_w8g_nb_norel
    call kfd_mgpu_enqueue_nobar
    jmp .gqa_done
.gqa_w8g_nb_norel:
    call kfd_mgpu_enqueue_nobar_norel
    jmp .gqa_done

.gqa_legacy:
    ; k_df_gqa_128: 8-way Split-KV (when k_df_gqa_merge_128 loaded) + k_df_gqa_merge_128 -> DF_WS_ATT_BF16
    ; (Falls back seamlessly to single-pass 1-Wave32 k_df_gqa_128 if merge kernel missing)
    mov edi,ebx
    mov esi,DF_KID_GQA_128
    call df_r_get_kern
    test rax,rax
    jz .ret_err
    mov r15,rax

    mov edi,ebx
    mov esi,DF_KID_GQA_MERGE_128
    call df_r_get_kern
    mov [rsp+40],rax            ; merge_kern_va (or 0)

    ; 64B kernarg: +00 out (partials if split-kv else DF_WS_ATT_BF16), +08 Q, +10 K_blk, +18 V_blk,
    ; +20 K_ring, +28 V_ring, +30 ring_begin=0, +34 ring_end=ctx_pos,
    ; +38 B_flags, +3C n_q_heads
    mov edi,ebx
    mov esi,64
    call df_r_alloc_ka
    cmp qword [rsp+40],0
    je .gqa_single_out
    mov [rax + 0x00],r13        ; sk_partials + 0x000000 (512 KiB for B=8 TP8, 100% L2-resident)
    jmp .gqa_out_ok
.gqa_single_out:
    lea rdx,[rbp + DF_WS_ATT_BF16]
    mov [rax + 0x00],rdx
.gqa_out_ok:
    lea rdx,[rbp + DF_WS_Q_F32]
    mov [rax + 0x08],rdx
    lea rdx,[rbp + DF_WS_K_BLK]
    mov [rax + 0x10],rdx
    lea rdx,[rbp + DF_WS_V_BLK]
    mov [rax + 0x18],rdx
    mov rdx,[r12 + DFlashLayer.k_ring]
    mov [rax + 0x20],rdx
    mov rdx,[r12 + DFlashLayer.v_ring]
    mov [rax + 0x28],rdx
    mov dword [rax + 0x30],0
    mov ecx,[rsp+4]             ; ctx_pos
    mov [rax + 0x34],ecx
    mov edx,[rsp+16]            ; B (8 or 16)
    cmp qword [rsp+40],0
    je .gqa_single_flg
    or edx,0x40000000           ; 8-way Split-KV mode
    jmp .gqa_flg_ok
.gqa_single_flg:
    or edx,0x80000000           ; single-pass fused RNE BF16 output
.gqa_flg_ok:
    mov [rax + 0x38],edx
    mov ecx,[g_df_q_per_gpu]
    mov [rax + 0x3C],ecx

    cmp dword [g_df_ib_recording],0
    je .gqa_no_rec
    mov edx,[g_df_ib_rec_slot]
    lea r8,[g_df_ib_ctxpos_cnt]
    mov esi,[r8 + rdx*4]
    cmp esi,DF_IB_CTXPOS_CAP
    jae .gqa_no_rec
    mov r9d,edx
    shl r9d,7                   ; slot * 128
    add r9d,esi
    lea r10,[rax + 0x34]        ; &ka.ring_end (ctx_pos)
    lea r11,[g_df_ib_ctxpos_ptrs]
    mov [r11 + r9*8],r10
    inc esi
    mov [r8 + rdx*4],esi
.gqa_no_rec:

    ; Launch k_df_gqa_128: block_x = 32, lds_bytes = 0
    ; Split-KV: grid_x = (B * n_q_heads * 8) * 32 = (B * n_q_heads) << 8
    ; Single-pass: grid_x = (B * n_q_heads) * 32 = (B * n_q_heads) << 5
    mov edx,[rsp+16]
    imul ecx,edx                ; ecx = total_heads = B * n_q_heads
    cmp qword [rsp+40],0
    je .gqa_single_grid
    shl ecx,8                   ; * 8 splits * 32 threads
    jmp .gqa_enq
.gqa_single_grid:
    shl ecx,5                   ; * 32 threads
.gqa_enq:
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue

    ; Pass 2: k_df_gqa_merge_128 (when Split-KV active) -> DF_WS_ATT_BF16
    mov r15,[rsp+40]
    test r15,r15
    jz .gqa_done
    mov edi,ebx
    mov esi,32
    call df_r_alloc_ka
    lea rdx,[rbp + DF_WS_ATT_BF16]
    mov [rax + 0x00],rdx        ; out_bf16
    mov [rax + 0x08],r13        ; partials = sk_partials + 0x000000
    mov ecx,[g_df_q_per_gpu]
    mov edx,[rsp+16]
    imul ecx,edx                ; total_heads = B * n_q_heads
    mov [rax + 0x10],ecx
    mov dword [rax + 0x14],1    ; out_bf16 = 1
    mov dword [rax + 0x18],8    ; n_splits = 8
    mov dword [rax + 0x1C],0
    ; Small-grid: grid_x = ((total_heads + 15) / 16) * 512 (4 WGs at B=8 TP8, 8 WGs at B=16), block_x = 512
    add ecx,15
    shr ecx,4
    shl ecx,9
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,512
    xor r9d,r9d
    call kfd_mgpu_enqueue
.gqa_done:

    ; O-proj: [B, q_dim_pg] x [8192, q_dim_pg]^T -> ws.sk_partials (BF16 sk=4, 256 WGs, fused into attn_ar!)
    ; Keeps exact BF16 parity (avg_AL=4.37, 29 steps) while saturating all 256 CUs (vs 64 WGs at sk=1)!
    cmp dword [g_df_n_gpus],8
    jne .oproj_sk1_fb
    cmp qword [g_df_lamp_inboxes],0
    je .oproj_sk1_fb
    cmp qword [g_df_kern_va + DF_KID_LAMPORT_AR_1HOP_W8G * 8],0
    je .oproj_sk1_fb
    imul esi,r14d,6
    add esi,49
    mov edx,[rsp+16]
    imul edx,[g_df_q_per_gpu]
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,3
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov rsi,r13                 ; C_out = ws.sk_partials (reduced inside 1-hop Lamport attn_ar!)
    lea rdx,[rbp + DF_WS_ATT_BF16]
    mov rcx,[r12 + DFlashLayer.o_proj] ; Exact BF16 for full avg_AL=4.37 parity!
    mov r8d,DF_HIDDEN
    mov r9d,[g_df_q_dim_pg]
    mov r10d,4                  ; sk = 4 -> 256 WGs (100% CU saturation!)
    xor r11d,r11d
    call df_disp_gemm_bf16_raw
    jmp .oproj_done

.oproj_sk1_fb:
    lea r8,[g_df_ar_partials]
    mov rsi,[r8 + rbx*8]
    cmp dword [g_df_ar_slot],0
    je .oproj_ar_off_ok
    add rsi,DF_AR_BYTES
.oproj_ar_off_ok:
    ; Wait stage (49 + il*6) from GQA (B * q_per_gpu split0-waves) & signal stage (3 + il*6) for attn_ar!
    push rsi
    imul esi,r14d,6
    add esi,49
    mov edx,[rsp+24]            ; [rsp+16] + 8 (1 push) = B
    imul edx,[g_df_q_per_gpu]
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,3
    mov edi,ebx
    call df_pipe_set_sig
    pop rsi
    mov edi,ebx
    lea rdx,[rbp + DF_WS_ATT_BF16]
    mov rcx,[r12 + DFlashLayer.o_proj]
    mov r8d,DF_HIDDEN
    mov r9d,[g_df_q_dim_pg]
    mov r10d,1
    call df_disp_gemm_bf16
.oproj_done:

    inc ebx
    jmp .attn_gpu

    ; --- 1b. Attention XGMI AllReduce (bar=0 pipelined on stage 3 + il*6, fused sk=4, signals 32 + il*2!) ---
.attn_ar:
    mov edi,[rsp+16]
    shl edi,13                  ; B * DF_HIDDEN (65536 for B=8, 131072 for B=16)
    mov esi,1
    cmp dword [g_df_n_gpus],8
    jne .attn_ar_call
    cmp qword [g_df_lamp_inboxes],0
    je .attn_ar_call
    cmp qword [g_df_kern_va + DF_KID_LAMPORT_AR_1HOP_W8G * 8],0
    je .attn_ar_call
    mov esi,4                   ; fused split_k = 4!
    imul eax,r14d,6
    add eax,3
    mov [g_df_ar_pipe_stage],eax
    mov eax,[rsp+16]
    add eax,15
    shr eax,4
    shl eax,10                  ; m_tiles * 64 * 4 * 4 = m_tiles * 1024 waves
    mov [g_df_ar_pipe_waves],eax
    lea eax,[r14d*2 + 32]
    mov [g_df_ar_sig_stage],eax
.attn_ar_call:
    call df_allreduce_sk
    test rax,rax
    js .ret_err
    cmp dword [g_df_ib_recording],0
    jne .attn_no_kick
    call kfd_mgpu_kick_all
.attn_no_kick:

    ; --- 1c. Per-GPU Attn dyn_conv+res -> post_attn_ln -> gate||up -> SwiGLU -> down ---
    xor ebx,ebx
.mlp_gpu:
    cmp ebx,[g_df_n_gpus]
    jge .mlp_ar

    mov edi,ebx
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.ws_base]
    mov r13,[rax + DfGpuWs.sk_partials]

    mov edi,ebx
    mov esi,r14d
    call df_st_get_layer
    mov r12,rax

    ; Super-fused attn_conv(side=1) + res + post_attn_layernorm (bar=0 wait 32+il*2, signal 50+il*6!)
    lea esi,[r14d*2 + 32]
    mov edx,[rsp+16]
    shl edx,5                   ; B * 32 waves (256 waves at B=8, 512 at B=16)
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,50
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[rbp + DF_WS_NORM_BF16]
    lea rdx,[rbp + DF_WS_NORM_F32]
    lea rcx,[rbp + DF_WS_AR_LOCAL]
    lea r8,[rbp + DF_WS_CONV_DYN]
    mov r9,[r12 + DFlashLayer.attn_conv_base]
    lea r10,[rbp + DF_WS_X_F32]
    mov r11,[r12 + DFlashLayer.post_attn_layernorm]
    call df_disp_dyn_conv_res_rmsnorm
    test eax,eax
    jnz .mlp_conv_proj

    ; Fallback: unfused k_df_dyn_conv(side=1) + post_attn_layernorm
    mov edi,ebx
    lea rsi,[rbp + DF_WS_X_F32]
    lea rdx,[rbp + DF_WS_AR_LOCAL]
    lea rcx,[rbp + DF_WS_CONV_DYN]
    mov r8,[r12 + DFlashLayer.attn_conv_base]
    lea r9,[rbp + DF_WS_X_F32]
    xor r10d,r10d
    call df_disp_dyn_conv_side1

    mov edi,ebx
    lea rsi,[rbp + DF_WS_NORM_BF16]
    lea rdx,[rbp + DF_WS_NORM_F32]
    lea rcx,[rbp + DF_WS_X_F32]
    mov r8,[r12 + DFlashLayer.post_attn_layernorm]
    xor r9d,r9d                 ; use_sys = 0, flags = 0
    call df_disp_rmsnorm_bf16

.mlp_conv_proj:
    ; mlp_conv_proj (sk=16 -> ws.sk_partials): bar=0 wait stage (50 + il*6), signal stage (4 + il*6)
    imul esi,r14d,6
    add esi,50
    mov edx,[g_df_cur_M]
    shl edx,3                   ; M * 8 waves
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,4
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov esi,r14d
    mov edx,3                   ; mat_idx = 3 (mlp_conv_proj)
    mov rcx,[r12 + DFlashLayer.mlp_conv_proj]
    call df_sel_layer_w
    cmp qword [g_df_kern_va + DF_KID_DYN_CONV_RES_RMSNORM * 8],0
    je .mcp_sc_ok
    cmp qword [g_df_fp8_scale_ptr],0
    je .mcp_sc_ok
    lea rax,[rbp + DF_WS_NORM_BF16 + 0x20000]
    mov [g_df_fp8_scale_a_ptr],rax
.mcp_sc_ok:
    mov edi,ebx
    mov rsi,r13
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov r8d,DF_CONV_PROJ_OUT
    mov r9d,DF_HIDDEN
    mov r10d,16
    xor r11d,r11d
    call df_disp_gemm_bf16_raw

    ; Fused Split-K=16 reduce + save side=1 + mlp_conv.prepare (wait 4+il*6, signal 51+il*6!)
    imul esi,r14d,6
    add esi,4
    mov edx,[g_df_cur_M]
    add edx,15
    shr edx,4
    shl edx,10
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,51
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[rbp + DF_WS_NORM_BF16]
    lea rdx,[rbp + DF_WS_NORM_F32]
    mov rcx,r13
    mov r8,[r12 + DFlashLayer.mlp_conv_base]
    mov r9d,16
    lea r10,[rbp + DF_WS_CONV_DYN]
    call df_disp_dyn_conv_side0

    ; gate_proj + up_proj -> fused single gate_up_proj GEMM + k_df_swiglu_gu_bf16!
    cmp qword [g_df_kern_va + DF_KID_SWIGLU_GU_BF16 * 8],0
    je .mlp_gu_unfused
    cmp qword [r12 + DFlashLayer.gate_up_proj],0
    je .mlp_gu_unfused

    ; 1. Fused gate_up_proj GEMM: N = 2 * inter_pg (7168 in TP8), sk = 4 -> DF_SK_OFF_GATE
    imul esi,r14d,6
    add esi,51
    mov edx,[g_df_cur_M]
    shl edx,4                   ; M * 16 waves
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,5
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov esi,r14d
    mov edx,4                   ; mat_idx = 4 (gate_up_proj)
    mov rcx,[r12 + DFlashLayer.gate_up_proj]
    call df_sel_layer_w
    cmp qword [g_df_fp8_scale_ptr],0
    je .gu_sc_ok
    lea rax,[rbp + DF_WS_NORM_BF16 + 0x20000]
    mov [g_df_fp8_scale_a_ptr],rax
.gu_sc_ok:
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_GATE]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov r8d,[g_df_inter_pg]
    shl r8d,1                   ; N = 2 * inter_pg
    mov r9d,DF_HIDDEN
    mov r10d,4
    xor r11d,r11d
    call df_disp_gemm_bf16_raw

    ; 2. Fused Split-K Reduce (interleaved Gate+Up) + SwiGLU + RNE BF16 Pack (B WGs, 1 WG/token!)
    mov edi,ebx
    mov esi,DF_KID_SWIGLU_GU_BF16
    call df_r_get_kern
    mov r15,rax

    mov edx,[g_df_inter_pg]
    shl edx,1                   ; 2 * inter_pg
    add edx,127
    shr edx,7                   ; ceil(2*inter_pg / 128)
    shl edx,4                   ; * 4 (sk) * 4 (waves/WG) = * 16
    mov eax,[g_df_cur_M]
    add eax,15
    shr eax,4
    imul edx,eax
    imul esi,r14d,6
    add esi,5
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,52                  ; signal stage (52 + il*6) for bar=0 down_proj!
    mov edi,ebx
    call df_pipe_set_sig

    mov edi,ebx
    mov esi,56
    call df_r_alloc_ka
    lea rdx,[rbp + DF_WS_MLP_BF16]
    mov [rax + 0x00],rdx
    lea rdx,[r13 + DF_SK_OFF_GATE]
    mov [rax + 0x08],rdx
    mov ecx,[g_df_inter_pg]
    mov [rax + 0x10],ecx
    mov edx,[rsp+16]            ; B (8 or 16)
    mov r8d,edx
    cmp qword [g_df_l_fp8],0
    je .swgu_b_ok
    cmp dword [g_df_inter_pg],4096
    ja .swgu_b_ok
    or r8d,0x80000000           ; fused per-row dynamic FP8 + scale_A at MLP_BF16+0x30000!
.swgu_b_ok:
    mov [rax + 0x14],r8d
    mov dword [rax + 0x18],4    ; split_k = 4
    mov dword [rax + 0x1C],0
    mov rcx,[g_df_wait_ptr]
    mov [rax + 0x20],rcx
    mov ecx,[g_df_wait_cnt]
    mov [rax + 0x28],ecx
    mov dword [rax + 0x2C],0
    mov qword [g_df_wait_ptr],0
    mov rcx,[g_df_sig_ptr]
    mov [rax + 0x30],rcx
    mov qword [g_df_sig_ptr],0

    ; grid_x = B * 512 (8 WGs at B=8 -> 128 waves), block_x = 512, lds_bytes = 64
    mov ecx,edx
    shl ecx,9
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,512
    mov r9d,64
    cmp qword [rax + 0x20],0
    jne .swgu_enq_nb
    cmp qword [rax + 0x30],0
    jne .swgu_enq_norel
    call kfd_mgpu_enqueue
    jmp .mlp_down_proj
.swgu_enq_norel:
    call kfd_mgpu_enqueue_norel
    jmp .mlp_down_proj
.swgu_enq_nb:
    cmp qword [rax + 0x30],0
    jne .swgu_enq_nb_norel
    call kfd_mgpu_enqueue_nobar
    jmp .mlp_down_proj
.swgu_enq_nb_norel:
    call kfd_mgpu_enqueue_nobar_norel
    jmp .mlp_down_proj

.mlp_gu_unfused:
    ; gate_proj || up_proj concurrent projections (sk=4, bar=0 wait 51+il*6, signal 5+il*6!)
    imul esi,r14d,6
    add esi,51
    mov edx,[g_df_cur_M]
    shl edx,4                   ; M * 16 waves
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,5
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_GATE]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov rcx,[r12 + DFlashLayer.gate_proj]
    mov r8d,[g_df_inter_pg]
    mov r9d,DF_HIDDEN
    mov r10d,4
    xor r11d,r11d               ; bar=0 automatic via wait_ptr!
    call df_disp_gemm_bf16_raw

    imul esi,r14d,6
    add esi,51
    xor edx,edx
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,5
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    lea rsi,[r13 + DF_SK_OFF_UP]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov rcx,[r12 + DFlashLayer.up_proj]
    mov r8d,[g_df_inter_pg]
    mov r9d,DF_HIDDEN
    mov r10d,4
    mov r11d,1                  ; nobar = 1 (concurrent with gate_proj)
    call df_disp_gemm_bf16_raw

    ; Fused Split-K Reduce(gate, up) + SwiGLU + RNE BF16 Pack (bar=0 pipelined on stage 5 + il*6!)
    mov edi,ebx
    mov esi,DF_KID_SWIGLU_BF16
    call df_r_get_kern
    test rax,rax
    jz .mlp_swiglu_fb
    mov r15,rax

    mov edx,[g_df_inter_pg]
    add edx,127
    shr edx,7
    shl edx,5                   ; * 2 (gate+up) * 4 (sk) * 4 (waves/WG) = * 32
    mov eax,[g_df_cur_M]
    add eax,15
    shr eax,4
    imul edx,eax
    imul esi,r14d,6
    add esi,5
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,52                  ; signal stage (52 + il*6) for bar=0 down_proj!
    mov edi,ebx
    call df_pipe_set_sig

    ; 56B kernarg: +00..+1C base, +20 done_flag_ptr, +28 target_cnt, +30 sig_flag_ptr
    mov edi,ebx
    mov esi,56
    call df_r_alloc_ka
    lea rdx,[rbp + DF_WS_MLP_BF16]
    mov [rax + 0x00],rdx
    lea rdx,[r13 + DF_SK_OFF_GATE]
    mov [rax + 0x08],rdx
    lea rdx,[r13 + DF_SK_OFF_UP]
    mov [rax + 0x10],rdx
    mov ecx,[g_df_inter_pg]
    mov edx,[rsp+16]
    imul ecx,edx
    mov [rax + 0x18],ecx
    mov dword [rax + 0x1C],4
    mov rdx,[g_df_wait_ptr]
    mov [rax + 0x20],rdx
    mov ecx,[g_df_wait_cnt]
    mov [rax + 0x28],ecx
    mov dword [rax + 0x2C],0
    mov qword [g_df_wait_ptr],0
    mov rdx,[g_df_sig_ptr]
    mov [rax + 0x30],rdx
    mov qword [g_df_sig_ptr],0

    ; Small-grid: grid_x = 8 * 512 = 4096 (8 WGs), block_x = 512, lds_bytes = 0
    mov ecx,4096
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,512
    xor r9d,r9d
    cmp qword [rax + 0x20],0
    jne .sw_enq_nb
    call kfd_mgpu_enqueue
    jmp .mlp_down_proj
.sw_enq_nb:
    call kfd_mgpu_enqueue_nobar
    jmp .mlp_down_proj

.mlp_swiglu_fb:
    ; Fallback: gate || up split-K reductions + k_swiglu_muse + f32_to_bf16
    mov edi,ebx
    lea rsi,[rbp + DF_WS_GATE_F32]
    lea rdx,[r13 + DF_SK_OFF_GATE]
    mov ecx,[g_df_inter_pg]
    mov r8d,4
    xor r9d,r9d                 ; nobar = 0 (barriers against gate||up GEMMs)
    call df_disp_reduce_splitk

    mov edi,ebx
    lea rsi,[rbp + DF_WS_UP_F32]
    lea rdx,[r13 + DF_SK_OFF_UP]
    mov ecx,[g_df_inter_pg]
    mov r8d,4
    mov r9d,1                   ; nobar = 1 (concurrent with gate reduce)
    call df_disp_reduce_splitk

    mov edi,ebx
    mov esi,DF_KID_SWIGLU
    call df_r_get_kern
    test rax,rax
    jz .ret_err
    mov r15,rax

    mov edi,ebx
    mov esi,32
    call df_r_alloc_ka
    lea rdx,[rbp + DF_WS_GATE_F32]
    mov [rax + 0x00],rdx
    mov [rax + 0x08],rdx
    lea rdx,[rbp + DF_WS_UP_F32]
    mov [rax + 0x10],rdx
    mov ecx,[g_df_inter_pg]
    mov edx,[rsp+16]
    imul ecx,edx
    mov [rax + 0x18],ecx
    mov dword [rax + 0x1C],0

    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,64
    xor r9d,r9d
    call kfd_mgpu_enqueue

    mov edi,ebx
    lea rsi,[rbp + DF_WS_MLP_BF16]
    lea rdx,[rbp + DF_WS_GATE_F32]
    mov ecx,[g_df_inter_pg]
    mov edx,[rsp+16]
    imul ecx,edx
    call df_disp_f32_to_bf16

.mlp_down_proj:
    ; down_proj: [8, inter_pg] x [8192, inter_pg]^T
    ; split_k = 4 -> 256 WGs with n128_tdm. When 8-WG 1-hop Lamport AR is available,
    ; write directly into ws.sk_partials (eliminating 5x reduce_splitk + 5x barriers!).
    cmp dword [g_df_n_gpus],8
    jne .down_unfused
    cmp qword [g_df_lamp_inboxes],0
    je .down_unfused
    cmp qword [g_df_kern_va + DF_KID_LAMPORT_AR_1HOP_W8G * 8],0
    je .down_unfused
    imul esi,r14d,6
    add esi,52                  ; bar=0 wait on k_df_swiglu_gu_bf16 (B * 16 waves)!
    mov edx,[rsp+16]
    shl edx,4
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,6                   ; stage (6 + il*6): down_proj -> mlp_ar
    mov edi,ebx
    call df_pipe_set_sig
    mov edi,ebx
    mov esi,r14d
    mov edx,5                   ; mat_idx = 5 (down_proj)
    mov rcx,[r12 + DFlashLayer.down_proj]
    call df_sel_layer_w
    cmp qword [g_df_fp8_scale_ptr],0
    je .dn_sc_ok
    cmp dword [g_df_inter_pg],4096
    ja .dn_sc_ok
    lea rax,[rbp + DF_WS_MLP_BF16 + 0x30000]
    mov [g_df_fp8_scale_a_ptr],rax
.dn_sc_ok:
    mov edi,ebx
    mov rsi,r13                 ; ws.sk_partials
    lea rdx,[rbp + DF_WS_MLP_BF16]
    mov r8d,DF_HIDDEN
    mov r9d,[g_df_inter_pg]
    mov r10d,4
    xor r11d,r11d
    call df_disp_gemm_bf16_raw
    jmp .mlp_gpu_next
.down_unfused:
    lea r8,[g_df_ar_partials]
    mov rsi,[r8 + rbx*8]
    cmp dword [g_df_ar_slot],0
    je .down_ar_off_ok
    add rsi,DF_AR_BYTES
.down_ar_off_ok:
    mov edi,ebx
    lea rdx,[rbp + DF_WS_MLP_BF16]
    mov rcx,[r12 + DFlashLayer.down_proj]
    mov r8d,DF_HIDDEN
    mov r9d,[g_df_inter_pg]
    mov r10d,4
    call df_disp_gemm_bf16
.mlp_gpu_next:
    inc ebx
    jmp .mlp_gpu

    ; --- 1d. MLP XGMI AllReduce (8-WG 1-Hop Lamport + fused Split-K=4) ---
.mlp_ar:
    mov edi,[rsp+16]
    shl edi,13                  ; B * DF_HIDDEN (65536 for B=8, 131072 for B=16)
    mov esi,1
    cmp dword [g_df_n_gpus],8
    jne .mlp_ar_call
    cmp qword [g_df_lamp_inboxes],0
    je .mlp_ar_call
    cmp qword [g_df_kern_va + DF_KID_LAMPORT_AR_1HOP_W8G * 8],0
    je .mlp_ar_call
    mov esi,4
    imul eax,r14d,6
    add eax,6
    mov [g_df_ar_pipe_stage],eax
    mov eax,[rsp+16]
    add eax,15
    shr eax,4
    shl eax,10                  ; m_tiles * 64 * 4 * 4 = m_tiles * 1024 waves
    mov [g_df_ar_pipe_waves],eax
    lea eax,[r14d*2 + 33]
    mov [g_df_ar_sig_stage],eax
.mlp_ar_call:
    call df_allreduce_sk
    test rax,rax
    js .ret_err
    cmp dword [g_df_ib_recording],0
    jne .mlp_no_kick
    call kfd_mgpu_kick_all
.mlp_no_kick:

    ; --- 1e. Per-GPU MLP dyn_conv + Residual add into DF_WS_X_F32 (local, use_sys=0) ---
    xor ebx,ebx
.mlp_res_gpu:
    cmp ebx,[g_df_n_gpus]
    jge .next_layer

    mov edi,ebx
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.ws_base]
    mov r13,[rax + DfGpuWs.sk_partials]

    mov edi,ebx
    mov esi,r14d
    call df_st_get_layer
    mov r12,rax

    ; Super-fused mlp_conv(side=1) + res + next_layer.input_layernorm (il<4) / final_norm (il==4)!
    cmp qword [g_df_kern_va + DF_KID_DYN_CONV_RES_RMSNORM * 8],0
    je .mlp_res_unfused
    lea eax,[r14d + 1]
    cmp eax,DF_N_LAYER
    jge .mlp_res_final_norm
    ; il < 4: fuse next layer's input_layernorm (y_f32 = DF_WS_NORM_F32)
    mov edi,ebx
    mov esi,eax
    call df_st_get_layer
    mov r11,[rax + DFlashLayer.input_layernorm]
    lea rdx,[rbp + DF_WS_NORM_F32]
    jmp .mlp_res_fused_go
.mlp_res_final_norm:
    ; il == 4: fuse final_norm (y_f32 = NULL)
    lea r8,[g_df_final_norm]
    mov r11,[r8 + rbx*8]
    xor edx,edx
.mlp_res_fused_go:
    push rdx
    push r11
    lea esi,[r14d*2 + 33]
    mov edx,[rsp+32]            ; [rsp+16] shifted by 2 pushes (+16) = B!
    shl edx,5                   ; B * 32 waves (256 at B=8, 512 at B=16)
    mov edi,ebx
    call df_pipe_set_wait
    imul esi,r14d,6
    add esi,53                  ; signal stage (53 + il*6) for next attn_conv / lm_head!
    mov edi,ebx
    call df_pipe_set_sig
    pop r11
    pop rdx
    mov edi,ebx
    lea rsi,[rbp + DF_WS_NORM_BF16]
    lea rcx,[rbp + DF_WS_AR_LOCAL]
    lea r8,[rbp + DF_WS_CONV_DYN]
    mov r9,[r12 + DFlashLayer.mlp_conv_base]
    lea r10,[rbp + DF_WS_X_F32]
    call df_disp_dyn_conv_res_rmsnorm
    test eax,eax
    jnz .mlp_res_next
.mlp_res_unfused:
    mov edi,ebx
    lea rsi,[rbp + DF_WS_X_F32]
    lea rdx,[rbp + DF_WS_AR_LOCAL]
    lea rcx,[rbp + DF_WS_CONV_DYN]
    mov r8,[r12 + DFlashLayer.mlp_conv_base]
    lea r9,[rbp + DF_WS_X_F32]
    xor r10d,r10d
    call df_disp_dyn_conv_side1
.mlp_res_next:
    inc ebx
    jmp .mlp_res_gpu

.next_layer:
    inc r14d
    jmp .layer_lp

    ; ========================================================================
    ; Stage 2: Update committed_pos + Final Norm + TP8 LM Head (sk=2) + Argmax
    ; ========================================================================
.stage_final:
    cmp qword [g_df_embed_tokens],0
    je .stage_final_lm
    cmp dword [rsp+24],0
    jle .stage_final_lm
    mov eax,[rsp+4]
    mov [g_df_committed_pos],eax
.stage_final_lm:
    xor ebx,ebx
.lm_gpu:
    cmp ebx,[g_df_n_gpus]
    jge .ib_rec_finish

    mov edi,ebx
    call df_r_get_ws
    mov rbp,[rax + DfGpuWs.ws_base]

    ; Fused final_norm: skip if layer 4's .mlp_res_gpu already fused final_norm!
    cmp qword [g_df_kern_va + DF_KID_DYN_CONV_RES_RMSNORM * 8],0
    jne .lm_head_gemm
    mov edi,ebx
    lea rsi,[rbp + DF_WS_NORM_BF16]
    xor edx,edx                 ; y_f32 = NULL
    lea rcx,[rbp + DF_WS_X_F32]
    lea r8,[g_df_final_norm]
    mov r8,[r8 + rbx*8]
    xor r9d,r9d                 ; use_sys = 0, flags = 0
    call df_disp_rmsnorm_bf16

.lm_head_gemm:
    ; TP8 LM head: [B, 8192] x [vocab_pg, 8192]^T (sk=2)
    ; When k_df_lmhead_argmax_w8g is loaded, write sk=2 partials directly into ws.sk_partials
    ; and fuse sk=2 reduction + 16-wave argmax .
    mov edi,ebx
    call df_r_get_ws
    mov r13,[rax + DfGpuWs.sk_partials]

    mov edi,ebx
    mov esi,DF_KID_LMHEAD_ARGMAX_W8G
    call df_r_get_kern
    test rax,rax
    jz .lm_legacy
    mov r15,rax

    mov edi,ebx
    mov esi,77                  ; bar=0 wait on layer 4's mlp_conv_res_rmsnorm (stage 48+4*6+5 = 77)!
    mov edx,[rsp+16]
    shl edx,3                   ; B * 8 waves
    call df_pipe_set_wait
    mov edi,ebx
    mov esi,31                  ; stage 31: lm_head -> argmax
    call df_pipe_set_sig
    lea r8,[g_df_lm_head]
    mov rcx,[r8 + rbx*8]
    lea r8,[g_df_lm_fp8]
    mov rax,[r8 + rbx*8]
    test rax,rax
    jz .lm_w_ok
    mov rcx,rax
    lea r8,[g_df_lm_sc]
    mov rax,[r8 + rbx*8]
    mov [g_df_fp8_scale_ptr],rax
    cmp qword [g_df_kern_va + DF_KID_DYN_CONV_RES_RMSNORM * 8],0
    je .lm_w_ok
    lea rax,[rbp + DF_WS_NORM_BF16 + 0x20000]
    mov [g_df_fp8_scale_a_ptr],rax
.lm_w_ok:
    mov edi,ebx
    mov rsi,r13                 ; C_out = ws.sk_partials (reduced inside k_df_lmhead_argmax_w8g!)
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov r8d,[g_df_vocab_pg]
    mov r9d,DF_HIDDEN
    mov r10d,2                  ; sk = 2
    xor r11d,r11d
    call df_disp_gemm_bf16_raw

    mov edx,[g_df_vocab_pg]
    add edx,127
    shr edx,7
    shl edx,3                   ; * 2 (sk) * 4 (waves/WG) = * 8
    mov eax,[rsp+16]
    add eax,15
    shr eax,4
    imul edx,eax
    mov edi,ebx
    mov esi,31
    call df_pipe_set_wait

    ; 56B kernarg: +00 out_val, +08 out_idx, +10 logits=sk_partials, +18 vloc, +1C voff, +20 B, +24 sk=2, +28 flag, +30 cnt
    mov edi,ebx
    mov esi,56
    call df_r_alloc_ka
    mov r8,rbx
    shl r8,6
    mov rdx,[g_df_argmax_vals]
    add rdx,r8
    mov [rax + 0x00],rdx
    mov rdx,[g_df_argmax_ids]
    add rdx,r8
    mov [rax + 0x08],rdx
    mov [rax + 0x10],r13
    mov ecx,[g_df_vocab_pg]
    mov [rax + 0x18],ecx
    mov edx,ebx
    imul edx,ecx
    mov [rax + 0x1C],edx
    mov edx,[rsp+16]
    mov [rax + 0x20],edx
    mov dword [rax + 0x24],2    ; fused split_k = 2!
    mov r8,[g_df_wait_ptr]
    mov [rax + 0x28],r8
    mov r8d,[g_df_wait_cnt]
    mov [rax + 0x30],r8d
    mov dword [rax + 0x34],0
    mov qword [g_df_wait_ptr],0

    ; grid_x = B * 512 (8 WGs at B=8), block_x = 512, lds_bytes = 128
    mov ecx,edx
    shl ecx,9
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,512
    mov r9d,128
    cmp qword [rax + 0x28],0
    jne .lm_enq_nb
    call kfd_mgpu_enqueue
    jmp .lm_gpu_next
.lm_enq_nb:
    call kfd_mgpu_enqueue_nobar
    jmp .lm_gpu_next

.lm_legacy:
    ; TP8 LM head: [B, 8192] x [vocab_pg, 8192]^T -> DF_WS_LOGITS
    ; split_k = 2 -> 396 WGs
    lea r8,[g_df_lm_head]
    mov rcx,[r8 + rbx*8]
    mov edi,ebx
    lea rsi,[rbp + DF_WS_LOGITS]
    lea rdx,[rbp + DF_WS_NORM_BF16]
    mov r8d,[g_df_vocab_pg]
    mov r9d,DF_HIDDEN
    mov r10d,2                  ; sk = 2
    call df_disp_gemm_bf16

    ; k_lmhead_softcap_argmax for all B=8 draft slots
    mov edi,ebx
    mov esi,DF_KID_LMHEAD_ARGMAX
    call df_r_get_kern
    test rax,rax
    jz .ret_err
    mov r15,rax

    ; 40B kernarg: +00 out_val, +08 out_idx, +10 logits, +18 vloc, +1C voff, +20 B, +24 write=0
    mov edi,ebx
    mov esi,40
    call df_r_alloc_ka
    mov r8,rbx
    shl r8,6                    ; g * 64 bytes (DF_MAX_BLOCK=16 floats / u32s stride per GPU)
    mov rdx,[g_df_argmax_vals]
    add rdx,r8
    mov [rax + 0x00],rdx
    mov rdx,[g_df_argmax_ids]
    add rdx,r8
    mov [rax + 0x08],rdx
    lea rdx,[rbp + DF_WS_LOGITS]
    mov [rax + 0x10],rdx
    mov ecx,[g_df_vocab_pg]
    mov [rax + 0x18],ecx
    mov edx,ebx
    imul edx,ecx                ; vocab_offset = g * vocab_pg
    mov [rax + 0x1C],edx
    mov edx,[rsp+16]            ; B (8 or 16)
    mov [rax + 0x20],edx
    mov dword [rax + 0x24],0

    ; grid_x = B * 32, block_x = 32, lds_bytes = 0
    mov ecx,edx
    shl ecx,5
    mov edi,ebx
    mov rsi,r15
    mov rdx,rax
    mov r8d,32
    xor r9d,r9d
    call kfd_mgpu_enqueue

.lm_gpu_next:
    inc ebx
    jmp .lm_gpu

    ; Finalize 6-slot PM4 IB recording if active, restore DfGpuWs.kernargs, and enqueue IBs
.ib_rec_finish:
    cmp dword [g_df_ib_recording],0
    je .lm_sync
    mov dword [g_df_ib_recording],0
    mov r12d,[rsp+32]           ; slot (0..5)
    xor ebx,ebx
.ib_rec_end_lp:
    cmp ebx,8
    jge .ib_rec_mark_ready
    mov edi,ebx
    call kfd_mgpu_ib_end        ; eax = recorded ib_dw_count
    mov r14d,eax
    mov ecx,r12d
    shl ecx,3
    add ecx,ebx
    lea r8,[g_df_ib_dw]
    mov [r8 + rcx*4],r14d
    ; Restore original DfGpuWs.kernargs for non-IB live-ring calls
    mov edi,ebx
    call df_r_get_ws
    lea r8,[g_df_ib_saved_ka]
    mov rdx,[r8 + rbx*8]
    mov [rax + DfGpuWs.kernargs],rdx
    mov qword [rax + DfGpuWs.ka_cursor],0
    ; Enqueue newly recorded IB onto GPU ebx's live ring
    mov ecx,r12d
    shl ecx,3
    add ecx,ebx
    lea r8,[g_df_ib_va]
    mov rsi,[r8 + rcx*8]
    mov edi,ebx
    mov edx,r14d
    call kfd_mgpu_enqueue_ib
    inc ebx
    jmp .ib_rec_end_lp
.ib_rec_mark_ready:
    lea r8,[g_df_ib_ready]
    mov dword [r8 + r12*4],1

    ; ========================================================================
    ; Stage 3: Single host sync + B-slot cross-GPU global argmax
    ; ========================================================================
.lm_sync:
    call kfd_mgpu_sync_all
    test rax,rax
    js .ret_err

    mov r12,[rsp+8]             ; out_draft_ids
    test r12,r12
    jz .ret_ok

    mov r8,[g_df_argmax_vals]
    mov r9,[g_df_argmax_ids]
    xor ecx,ecx                 ; tok = 0..B-1
.slot_lp:
    cmp ecx,[rsp+16]
    jge .ret_ok

    vmovss xmm0,dword [r8 + rcx*4] ; best_val = gpu0[tok]
    mov eax,[r9 + rcx*4]           ; best_id = gpu0[tok]
    mov edx,1                      ; g = 1..n_gpus-1
.gpu_ag:
    cmp edx,[g_df_n_gpus]
    jge .slot_st
    mov esi,edx
    shl esi,4                   ; g * 16 (DF_MAX_BLOCK stride)
    add esi,ecx                 ; g * 16 + tok
    vmovss xmm1,dword [r8 + rsi*4]
    vucomiss xmm1,xmm0
    jbe .gpu_ag_next
    vmovaps xmm0,xmm1
    mov eax,[r9 + rsi*4]
.gpu_ag_next:
    inc edx
    jmp .gpu_ag
.slot_st:
    mov [r12 + rcx*4],eax
    inc ecx
    jmp .slot_lp

.ret_ok:
    ; When target-integrated, slot 0 is always the conditioning token cur_tok
    cmp qword [g_df_embed_tokens],0
    je .ret_ok_done
    mov r12,[rsp+8]
    test r12,r12
    jz .ret_ok_done
    mov eax,[rsp+0]
    mov [r12],eax
.ret_ok_done:
    xor eax,eax
    jmp .ret
.ret_err:
    cmp dword [g_df_ib_recording],0
    je .ret_err_go
    mov dword [g_df_ib_recording],0
    xor ebx,ebx
.err_rec_lp:
    cmp ebx,[g_df_n_gpus]
    jge .ret_err_go
    mov edi,ebx
    call kfd_mgpu_ib_end
    mov edi,ebx
    call df_r_get_ws
    lea r8,[g_df_ib_saved_ka]
    mov rdx,[r8 + rbx*8]
    mov [rax + DfGpuWs.kernargs],rdx
    mov qword [rax + DfGpuWs.ka_cursor],0
    inc ebx
    jmp .err_rec_lp
.ret_err_go:
    mov rax,-1
.ret:
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

%include "df_fp8_arena.asm"                ; FP8 drafter arena (on unless PLASM_DF_FP8_ARENA=0)
