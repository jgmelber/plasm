; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/muse_prefill_chunked.asm
; Live 62-Layer Muse-Spark-Open-816B-A42B Chunked Causal Prefill Engine
; (100% Zero-Libc x86-64 NASM, 8x gfx1250 TP8/EP8, M_CHUNK = 1024)
;
; Exported ABI:
; i32 muse_prefill_chunked_816b(
; rdi = const u32 *tok_ids, ; full prompt token buffer (from pos 0)
; esi = u32 start_pos, ; starting seq_pos (skip_toks)
; edx = u32 count, ; number of tokens to prefill (>= 1)
; ecx = u32 is_fsm ; 0 = normal, 1 = FSM (writes logits_local)
; ) -> eax = next_token_id (0..202047) or < 0 on error
;
; Features:
; - Lazy one-time init on first call: loads 13 prefill + 10 shared kernels
; with +4096 B executable guard padding, allocates per-GPU VRAM + P2P slabs.
; - Zero host syncs across all 62 layers per chunk (1024-token chunks).
; - Uses verified Phase 2 k_gqa_chunked_prefill_wmma_bf16.bin reading/writing
; directly into MuseLayer.kv_cache_k/v via identity block_table [0..639].
; - Full 8-GPU XGMI P2P Reduce-Scatter + AllGather collectives (4x less BW).
; - Tile-driven zero-sync Grouped TDM MoE (MXFP4 L1..60, BF16 L0/L61) with
; 1-Wave32 atomic-free bucketing + deterministic k=0..7 scatter-accumulate.
; - Captures DFlash2 tap layers [1, 16, 30, 44, 59] for last min(count, 8)
; tokens into df_get_taps_ctx(g) so DFlash2 B=8 decode starts seamlessly.
; - Writes final-token logits into muse_serve_get_logits_local(g) so both
; greedy argmax and in-kernel GPU FSM bitmasking work identically.
; ============================================================================
bits 64
default rel

%include "../muse_consts.inc"
%include "../dflash2/dflash2_consts.inc"
%include "kfd_consts.inc"

%define SYS_open                2
%define SYS_read                0
%define SYS_close               3
%define SYS_fstat               5
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

%define PF_MAX_GPUS             8
%define PF_MAX_CHUNK            4096
%define PF_MAX_TILES            768             ; covers M=4096 EP8 (avg 256 tiles/GPU, 3x skew headroom!)
%define PF_MAX_PAGES            640             ; 640 * 16 = 10240 tokens
%define PF_KA_POOL_SZ           4194304         ; 4 MiB/GPU VRAM kernarg ring
%define KFD_ALLOC_VRAM_EXEC     (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)

%define MS_INV_RES_TEMP_F32     0x40555555      ; 1.0 / 0.3 = 3.3333333f

; Kernel indices (23 total: 13 from serving/build/, 10 from g_kern_dir/)
%define PK_EMBED                0
%define PK_RS_8GPU              1
%define PK_AG_8GPU              2
%define PK_SPLIT_RTR            3
%define PK_MOE_BUCKET           4
%define PK_MOE_GATHER           5
%define PK_RMSNORM_TILES        6
%define PK_MOE_SCATTER          7
%define PK_MOE_GU_MXFP4         8
%define PK_MOE_DN_MXFP4         9
%define PK_MOE_GU_BF16          10
%define PK_MOE_DN_BF16          11
%define PK_GQA_PREFILL          12
; Shared kernels from g_kern_dir (build/)
%define PK_RMSNORM              13
%define PK_RMSNORM_BF16         14
%define PK_GEMM_BF16_N128       15
%define PK_REDUCE_QKVG_ROPE     16
%define PK_RES_GATE_B8          17
%define PK_MOE_ROUTER           18
%define PK_QUANT_MXFP4          19
%define PK_F32_TO_BF16          20
%define PK_XGMI_BARRIER         21
%define PK_REDUCE_SPLITK        22
%define PK_LMHEAD_ARGMAX        23
%define PK_GEMM_BF16_M64        24
%define PK_DF_TAPS_PACK         25
%define PK_DF_QKV_ROPE_RING     26
%define PK_COUNT                27

; Per-GPU prefill workspace pointers (256 bytes)
struc PfGpuWs
    .x_hidden:          resq 1          ; +0x00 f32[1024, 8192] (32 MiB)
    .x_norm:            resq 1          ; +0x08 f32[1024, 8192] (32 MiB)
    .x_bf16:            resq 1          ; +0x10 bf16[1024, 8192] (16 MiB)
    .qkvg_out:          resq 1          ; +0x18 f32[1024, 2304] ( 9 MiB)
    .q_rot:             resq 1          ; +0x20 f32[1024, 1024] ( 4 MiB)
    .attn_gate:         resq 1          ; +0x28 f32[1024, 1024] ( 4 MiB)
    .attn_out_bf16:     resq 1          ; +0x30 bf16[1024, 1024] ( 2 MiB)
    .rtr_preexp_out:    resq 1          ; +0x38 f32[1024, 768] ( 3 MiB)
    .router_logits:     resq 1          ; +0x40 f32[1024, 256] ( 1 MiB)
    .topk_ids:          resq 1          ; +0x48 i32[1024, 8] (32 KiB)
    .topk_weights:      resq 1          ; +0x50 f32[1024, 8] (32 KiB)
    .moe_pre:           resq 1          ; +0x58 f32[1024, 4096] (16 MiB)
    .moe_pre_q4:        resq 1          ; +0x60 u8[1024, 2048] ( 2 MiB)
    .moe_pre_sc:        resq 1          ; +0x68 u8[1024, 128] (128 KiB)
    .moe_pre_bf16:      resq 1          ; +0x70 bf16[1024, 4096] ( 8 MiB)
    .tile_local_e:      resq 1          ; +0x78 i32[576] ( 4 KiB)
    .tile_tok_ids:      resq 1          ; +0x80 i32[576 * 16] (40 KiB)
    .tok_tile_slot:     resq 1          ; +0x88 i32[1024 * 8] (32 KiB)
    .meta:              resq 1          ; +0x90 u32[16] (64 B)
    .tile_a_q4:         resq 1          ; +0x98 u8[576*16, 2048] (18 MiB)
    .tile_a_sc:         resq 1          ; +0xA0 u8[576*16, 128] (1.125 MiB)
    .tile_mid_q4:       resq 1          ; +0xA8 u8[576*16, 2048] (18 MiB)
    .tile_mid_sc:       resq 1          ; +0xB0 u8[576*16, 128] (1.125 MiB)
    .tile_a_bf16:       resq 1          ; +0xB8 bf16[576*16, 4096] (72 MiB)
    .tile_mid_bf16:     resq 1          ; +0xC0 bf16[576*16, 4096] (72 MiB)
    .tile_dn_f32:       resq 1          ; +0xC8 f32[576*16, 4096] (144 MiB)
    .tok_ids_vram:      resq 1          ; +0xD0 u32[1024] ( 4 KiB)
    .bt_identity:       resq 1          ; +0xD8 u32[640] ( 4 KiB)
    .kernargs:          resq 1          ; +0xE0 4 MiB VRAM kernargs
    .ka_cursor:         resq 1          ; +0xE8 current offset
    .df_taps_bf16:      resq 1          ; +0xF0 bf16[2048, 40960] (160 MiB)
    .df_ctx_taps:       resq 1          ; +0xF8 bf16[1024, 5120]  (10 MiB)
endstruc

; --- Externs ---
extern g_n_gpus
extern g_dflash2_dir
extern g_kern_dir
extern g_vocab_per_gpu
extern g_argmax_vals
extern g_argmax_ids
extern g_embed_tokens_vram
extern g_final_norm
extern g_lm_head
extern g_ep_remap_host
extern st_get_layer
extern df_get_taps_ctx
extern g_df_fc
extern g_df_hidden_norm
extern df_st_get_layer
extern muse_serve_get_logits_local
extern muse_print_str
extern muse_print_dec

extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all

section .rodata
m_pf_init_ok:       db 'PLASM-PREFILL-816B: chunked causal prefill engine READY (M_CHUNK=4096, 27 kernels, 2048-tok DFlash2 ring)',10,0
m_pf_init_err:      db 'PLASM-PREFILL-816B FATAL: init failed err=',0
m_pf_kern_err:      db 'PLASM-PREFILL-816B FATAL: missing kernel: ',0
m_pf_nl:            db 10,0

s_pf_dir1:          db 'serving/build/',0
s_pf_dir2:          db 'build/',0

; Serving prefill kernel filenames (PK_EMBED..PK_RES_GATE_B8)
kn_pf_0:            db 'k_prefill_embed.bin',0
kn_pf_1:            db 'k_prefill_rs_8gpu.bin',0
kn_pf_2:            db 'k_prefill_ag_8gpu.bin',0
kn_pf_3:            db 'k_prefill_split_rtr_preexp.bin',0
kn_pf_4:            db 'k_prefill_moe_bucket.bin',0
kn_pf_5:            db 'k_prefill_moe_gather.bin',0
kn_pf_6:            db 'k_prefill_rmsnorm_tiles.bin',0
kn_pf_7:            db 'k_prefill_moe_scatter.bin',0
kn_pf_8:            db 'k_prefill_moe_gu_mxfp4.bin',0
kn_pf_9:            db 'k_prefill_moe_dn_mxfp4.bin',0
kn_pf_10:           db 'k_prefill_moe_gu_bf16.bin',0
kn_pf_11:           db 'k_prefill_moe_dn_bf16.bin',0
kn_pf_12:           db 'k_gqa_chunked_prefill_wmma_bf16.bin',0

; Shared kernel filenames from g_kern_dir (PK_RMSNORM..PK_LMHEAD_ARGMAX)
kn_pf_13:           db 'k_rmsnorm_muse.bin',0
kn_pf_14:           db 'k_rmsnorm_bf16_fused.bin',0
kn_pf_15:           db 'k_gemm_bf16_wmma_n128_tdm.bin',0
kn_pf_16:           db 'k_prefill_qkvg_rope_kv.bin',0
kn_pf_17:           db 'k_prefill_res_gate.bin',0
kn_pf_18:           db 'k_moe_router_muse.bin',0
kn_pf_18_remap:     db 'k_moe_router_muse_remap.bin',0
kn_pf_19:           db 'k_quant_mxfp4.bin',0
kn_pf_20:           db 'k_f32_to_bf16.bin',0
kn_pf_21:           db 'k_xgmi_barrier_8gpu.bin',0
kn_pf_22:           db 'k_reduce_splitk.bin',0
kn_pf_23:           db 'k_lmhead_softcap_argmax.bin',0

kn_pf_24:           db 'k_cb_gemm_bf16_m64_n128_tdm.bin',0
kn_pf_25:           db 'k_cb_df_taps_pack.bin',0
kn_pf_26:           db 'k_cb_df_qkv_rope_ring.bin',0

pf_kname_tbl:
    dq kn_pf_0,  kn_pf_1,  kn_pf_2,  kn_pf_3
    dq kn_pf_4,  kn_pf_5,  kn_pf_6,  kn_pf_7
    dq kn_pf_8,  kn_pf_9,  kn_pf_10, kn_pf_11
    dq kn_pf_12, kn_pf_13, kn_pf_14, kn_pf_15
    dq kn_pf_16, kn_pf_17, kn_pf_18, kn_pf_19
    dq kn_pf_20, kn_pf_21, kn_pf_22, kn_pf_23
    dq kn_pf_24, kn_pf_25, kn_pf_26

section .bss
alignb 64
pf_inited:          resd 1
pf_barrier_step:    resd 1
pf_barrier_flags:   resq 1                  ; coherent GTT u32[8]
pf_ep_remap_gpu:    resq 1                  ; coherent GTT u8[62][256] if --ep-remap active
pf_df_meta_gtt:     resq 1                  ; 32 KiB coherent GTT: +0=u32 idx[2048], +8K=u64 meta[2048]
pf_df_prev_comm:    resd 1                  ; previous c=1 DFlash2 committed_pos
pf_df_total_end:    resd 1                  ; prompt_len = start_pos + total_count
pf_df_win_lo:       resd 1                  ; max(0, total_end - 2048)
pf_df_is_fsm:       resd 1                  ; 1 if FSM mode (skip DFlash2 ring)
pf_cur_cap_row0:    resd 1                  ; starting row in chunk x_hidden for ring capture
pf_cur_cap_n:       resd 1                  ; number of rows in this chunk overlapping 2048-tok window
pf_cur_cap_pos:     resd 1                  ; starting seq_pos of captured rows
pf_kern_va:         resq (PF_MAX_GPUS * PK_COUNT)
pf_p2p_a:           resq PF_MAX_GPUS        ; 32 MiB/GPU P2P VRAM (AR/AG input)
pf_p2p_b:           resq PF_MAX_GPUS        ; 4 MiB/GPU P2P VRAM (RS output)
pf_ws:              resb (PF_MAX_GPUS * PfGpuWs_size)
pf_path_buf:        resb 512
pf_stat_buf:        resb STAT_BUF_SIZE

section .text
global muse_prefill_init
global muse_prefill_chunked_816b
global muse_prefill_set_df_committed_pos

muse_prefill_set_df_committed_pos:
    mov     [pf_df_prev_comm], edi
    ret

; ============================================================================
; Internal Helpers
; ============================================================================

; pf_get_ws(edi = gpu) -> rax = &pf_ws[gpu]
pf_get_ws:
    mov     eax, edi
    shl     rax, 8                  ; PfGpuWs_size = 256
    lea     rcx, [pf_ws]
    add     rax, rcx
    ret

; pf_get_kern(edi = gpu, esi = pkid) -> rax = desc_va
pf_get_kern:
    imul    eax, edi, PK_COUNT
    add     eax, esi
    lea     rcx, [pf_kern_va]
    mov     rax, [rcx + rax*8]
    ret

; pf_alloc_ka(edi = gpu, esi = bytes) -> rax = kernarg_va (64B aligned)
pf_alloc_ka:
    call    pf_get_ws
    mov     rcx, [rax + PfGpuWs.ka_cursor]
    lea     edx, [esi + 63]
    and     edx, -64
    mov     r8, rcx
    add     r8, rdx
    cmp     r8, PF_KA_POOL_SZ
    jbe     .ok
    xor     ecx, ecx
    mov     r8, rdx
.ok:
    mov     [rax + PfGpuWs.ka_cursor], r8
    mov     rax, [rax + PfGpuWs.kernargs]
    add     rax, rcx
    ret

; pf_layer_to_tap_idx(edi = il) -> eax = 0..4 or -1
pf_layer_to_tap_idx:
    cmp     edi, 1
    je      .t0
    cmp     edi, 16
    je      .t1
    cmp     edi, 30
    je      .t2
    cmp     edi, 44
    je      .t3
    cmp     edi, 59
    je      .t4
    mov     eax, -1
    ret
.t0: xor    eax, eax
     ret
.t1: mov    eax, 1
     ret
.t2: mov    eax, 2
     ret
.t3: mov    eax, 3
     ret
.t4: mov    eax, 4
     ret

; pf_build_path(rdi = dir, rsi = slash_flag, rdx = fname) -> pf_path_buf
pf_build_path:
    lea     rax, [pf_path_buf]
.d_lp:
    mov     cl, [rdi]
    test    cl, cl
    jz      .d_done
    mov     [rax], cl
    inc     rdi
    inc     rax
    jmp     .d_lp
.d_done:
    test    esi, esi
    jz      .f_lp
    mov     byte [rax], '/'
    inc     rax
.f_lp:
    mov     cl, [rdx]
    mov     [rax], cl
    test    cl, cl
    jz      .done
    inc     rdx
    inc     rax
    jmp     .f_lp
.done:
    ret

; pf_load_bin_all_gpus(edi = pkid, rsi = path) -> eax (0 ok, <0 err)
; Loads binary into all active GPUs with +4096 B executable guard padding!
pf_load_bin_all_gpus:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     r12d, edi               ; pkid
    mov     r13, rsi                ; path

    ; open(path, O_RDONLY, 0)
    mov     eax, SYS_open
    mov     rdi, r13
    xor     esi, esi
    xor     edx, edx
    syscall
    cmp     rax, 0
    jl      .err
    mov     r14d, eax               ; fd

    ; fstat(fd, &pf_stat_buf)
    mov     eax, SYS_fstat
    mov     edi, r14d
    lea     rsi, [pf_stat_buf]
    syscall
    cmp     rax, 0
    jl      .close_err
    mov     r15, [pf_stat_buf + STAT_ST_SIZE_OFF]
    cmp     r15, 256
    jb      .close_err

    ; Alloc size = (file_size + 4095) & ~4095 + 4096 (hardware-safe guard padding!)
    lea     rbp, [r15 + 8191]
    and     rbp, -4096

    ; Load into GPU 0 first, then copy to GPUs 1..n_gpus-1
    xor     edi, edi
    mov     rsi, rbp
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .close_err
    mov     [rsp + 0], rax          ; gpu0_va

    ; Zero guard tail (last 4096 B)
    mov     rdi, rax
    add     rdi, r15
    mov     rcx, rbp
    sub     rcx, r15
    xor     eax, eax
    rep     stosb

    ; read(fd, gpu0_va, file_size)
    mov     r8, [rsp + 0]
    mov     r9, r15
.rd_lp:
    test    r9, r9
    jz      .rd_done
    mov     eax, SYS_read
    mov     edi, r14d
    mov     rsi, r8
    mov     rdx, r9
    syscall
    cmp     rax, 0
    jle     .close_err
    add     r8, rax
    sub     r9, rax
    jmp     .rd_lp
.rd_done:
    mov     eax, SYS_close
    mov     edi, r14d
    syscall

    ; Store GPU 0 VA
    mov     rax, [rsp + 0]
    lea     rcx, [pf_kern_va]
    mov     [rcx + r12*8], rax

    ; Replicate to GPUs 1..n_gpus-1
    mov     ebx, 1
.rep_g:
    cmp     ebx, [g_n_gpus]
    jge     .ok
    mov     edi, ebx
    mov     rsi, rbp
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err
    mov     rdi, rax
    mov     rsi, [rsp + 0]
    mov     rcx, rbp
    rep     movsb
    imul    edx, ebx, PK_COUNT
    add     edx, r12d
    lea     rcx, [pf_kern_va]
    mov     [rcx + rdx*8], rax
    inc     ebx
    jmp     .rep_g

.ok:
    sfence
    xor     eax, eax
    jmp     .ret
.close_err:
    mov     eax, SYS_close
    mov     edi, r14d
    syscall
.err:
    mov     eax, -1
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; muse_prefill_init / pf_lazy_init -> eax (0 ok, <0 err)
; ============================================================================
muse_prefill_init:
pf_lazy_init:
    cmp     dword [pf_inited], 1
    jne     .do_init
    xor     eax, eax
    ret

.do_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    ; 1. Load prefill kernels
    xor     ebx, ebx                ; pkid = 0..PK_COUNT-1
.load_k_lp:
    cmp     ebx, PK_COUNT
    jge     .alloc_mem

    lea     r8, [pf_kname_tbl]
    mov     r12, [r8 + rbx*8]       ; fname

    cmp     ebx, PK_GEMM_BF16_M64
    jae     .load_serving
    cmp     ebx, PK_REDUCE_QKVG_ROPE
    je      .load_serving
    cmp     ebx, PK_RES_GATE_B8
    je      .load_serving
    cmp     ebx, PK_RMSNORM
    jae     .load_shared

.load_serving:

    ; Prefill kernel: try serving/build/<fname>, fallback build/<fname>
    lea     rdi, [s_pf_dir1]
    xor     esi, esi
    mov     rdx, r12
    call    pf_build_path
    mov     edi, ebx
    lea     rsi, [pf_path_buf]
    call    pf_load_bin_all_gpus
    test    eax, eax
    jns     .load_k_next

    lea     rdi, [s_pf_dir2]
    xor     esi, esi
    mov     rdx, r12
    call    pf_build_path
    mov     edi, ebx
    lea     rsi, [pf_path_buf]
    call    pf_load_bin_all_gpus
    test    eax, eax
    jns     .load_k_next
    jmp     .kern_fail

.load_shared:
    cmp     ebx, PK_MOE_ROUTER
    jne     .load_sh_go
    cmp     qword [g_ep_remap_host], 0
    je      .load_sh_go
    lea     r12, [kn_pf_18_remap]
.load_sh_go:
    mov     rdi, [g_kern_dir]
    mov     esi, 1                  ; insert '/'
    mov     rdx, r12
    call    pf_build_path
    mov     edi, ebx
    lea     rsi, [pf_path_buf]
    call    pf_load_bin_all_gpus
    test    eax, eax
    js      .kern_fail

.load_k_next:
    inc     ebx
    jmp     .load_k_lp

.kern_fail:
    lea     rdi, [m_pf_kern_err]
    call    muse_print_str
    lea     rdi, [pf_path_buf]
    call    muse_print_str
    lea     rdi, [m_pf_nl]
    call    muse_print_str
    mov     eax, -2
    jmp     .ret

.alloc_mem:
    ; 2. Coherent GTT XGMI barrier flags (64 B, zeroed)
    mov     edi, 64
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .oom
    mov     [pf_barrier_flags], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, 16
    rep     stosd
    mov     dword [pf_barrier_step], 0

    ; 2b. If --ep-remap is active (g_ep_remap_host != 0), mirror 15872B table to shared GTT
    mov     qword [pf_ep_remap_gpu], 0
    cmp     qword [g_ep_remap_host], 0
    je      .no_ep_rm
    mov     edi, 16384
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .oom
    mov     [pf_ep_remap_gpu], rax
    mov     rdi, rax
    mov     rsi, [g_ep_remap_host]
    mov     ecx, (15872 / 4)
    rep     movsd
.no_ep_rm:

    ; 2c. Allocate 32 KiB coherent GTT for DFlash2 context ring indices & tok_meta
    mov     edi, 32768
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .oom
    mov     [pf_df_meta_gtt], rax

    ; 3. Per-GPU P2P buffers + private activation slab + VRAM kernargs
    xor     ebx, ebx                ; g = 0..n_gpus-1
.alloc_g:
    cmp     ebx, [g_n_gpus]
    jge     .init_done

    ; P2P buf A: 128 MiB (f32[4096, 8192])
    mov     edi, ebx
    mov     rsi, 0x8000000
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .oom
    lea     rcx, [pf_p2p_a]
    mov     [rcx + rbx*8], rax

    ; P2P buf B: 16 MiB (f32[4096, 1024] RS reduced slice)
    mov     edi, ebx
    mov     rsi, 0x1000000
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .oom
    lea     rcx, [pf_p2p_b]
    mov     [rcx + rbx*8], rax

    ; Private activation slab: 1136 MiB (0x47000000) VRAM_PUBLIC (M_CHUNK=4096, 768 tiles + 2048-tok DFlash2 taps)
    mov     edi, ebx
    mov     rsi, 0x47000000
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .oom
    mov     r12, rax

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    mov     [rbp + PfGpuWs.x_hidden], r12
    add     r12, 0x8000000          ; +128 MiB
    mov     [rbp + PfGpuWs.x_norm], r12
    add     r12, 0x8000000          ; +128 MiB
    mov     [rbp + PfGpuWs.x_bf16], r12
    add     r12, 0x4000000          ; +64 MiB
    mov     [rbp + PfGpuWs.qkvg_out], r12
    add     r12, 0x2400000          ; +36 MiB
    mov     [rbp + PfGpuWs.q_rot], r12
    add     r12, 0x1000000          ; +16 MiB
    mov     [rbp + PfGpuWs.attn_gate], r12
    add     r12, 0x1000000          ; +16 MiB
    mov     [rbp + PfGpuWs.attn_out_bf16], r12
    add     r12, 0x800000           ; +8 MiB
    mov     [rbp + PfGpuWs.rtr_preexp_out], r12
    add     r12, 0xC00000           ; +12 MiB
    mov     [rbp + PfGpuWs.router_logits], r12
    add     r12, 0x400000           ; +4 MiB
    mov     [rbp + PfGpuWs.topk_ids], r12
    add     r12, 0x20000            ; +128 KiB
    mov     [rbp + PfGpuWs.topk_weights], r12
    add     r12, 0x20000            ; +128 KiB
    mov     [rbp + PfGpuWs.moe_pre], r12
    add     r12, 0x4000000          ; +64 MiB
    mov     [rbp + PfGpuWs.moe_pre_q4], r12
    add     r12, 0x800000           ; +8 MiB
    mov     [rbp + PfGpuWs.moe_pre_sc], r12
    add     r12, 0x80000            ; +512 KiB
    mov     [rbp + PfGpuWs.moe_pre_bf16], r12
    add     r12, 0x2000000          ; +32 MiB
    mov     [rbp + PfGpuWs.tile_local_e], r12
    add     r12, 0x1000             ; +4 KiB
    mov     [rbp + PfGpuWs.tile_tok_ids], r12
    add     r12, 0x10000            ; +64 KiB
    mov     [rbp + PfGpuWs.tok_tile_slot], r12
    add     r12, 0x20000            ; +128 KiB
    mov     [rbp + PfGpuWs.meta], r12
    add     r12, 0x1000             ; +4 KiB
    mov     [rbp + PfGpuWs.tile_a_q4], r12
    add     r12, 0x1800000          ; +24 MiB
    mov     [rbp + PfGpuWs.tile_a_sc], r12
    add     r12, 0x200000           ; +2 MiB
    mov     [rbp + PfGpuWs.tile_mid_q4], r12
    add     r12, 0x1800000          ; +24 MiB
    mov     [rbp + PfGpuWs.tile_mid_sc], r12
    add     r12, 0x200000           ; +2 MiB
    mov     [rbp + PfGpuWs.tile_a_bf16], r12
    add     r12, 0x6000000          ; +96 MiB
    mov     [rbp + PfGpuWs.tile_mid_bf16], r12
    add     r12, 0x6000000          ; +96 MiB
    mov     [rbp + PfGpuWs.tile_dn_f32], r12
    add     r12, 0xC000000          ; +192 MiB
    mov     [rbp + PfGpuWs.tok_ids_vram], r12
    add     r12, 0x4000             ; +16 KiB
    mov     [rbp + PfGpuWs.df_taps_bf16], r12
    add     r12, 0xA000000          ; +160 MiB (bf16[2048, 40960])
    mov     [rbp + PfGpuWs.df_ctx_taps], r12
    add     r12, 0xA00000           ; +10 MiB (bf16[1024, 5120])
    mov     [rbp + PfGpuWs.bt_identity], r12

    ; Initialize identity block_table [0, 1, 2, ..., PF_MAX_PAGES - 1]
    xor     ecx, ecx
.bt_init:
    cmp     ecx, PF_MAX_PAGES
    jge     .bt_done
    mov     [r12 + rcx*4], ecx
    inc     ecx
    jmp     .bt_init
.bt_done:

    ; VRAM kernarg ring (4 MiB/GPU)
    mov     edi, ebx
    mov     rsi, PF_KA_POOL_SZ
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .oom
    mov     [rbp + PfGpuWs.kernargs], rax
    mov     qword [rbp + PfGpuWs.ka_cursor], 0

    inc     ebx
    jmp     .alloc_g

.init_done:
    sfence
    mov     dword [pf_inited], 1
    lea     rdi, [m_pf_init_ok]
    call    muse_print_str
    xor     eax, eax
    jmp     .ret

.oom:
    lea     rdi, [m_pf_init_err]
    call    muse_print_str
    mov     rdi, 12
    call    muse_print_dec
    lea     rdi, [m_pf_nl]
    call    muse_print_str
    mov     eax, -12
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Device-side XGMI Barrier across all 8 GPUs (ZERO host sync!)
; ============================================================================
pf_xgmi_barrier_all:
    push    rbx
    push    r12
    push    r13

    mov     r12d, [pf_barrier_step]
    inc     r12d
    mov     [pf_barrier_step], r12d

    xor     ebx, ebx
.lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, PK_XGMI_BARRIER
    call    pf_get_kern
    mov     r13, rax

    mov     edi, ebx
    mov     esi, 32
    call    pf_alloc_ka
    mov     rdx, [pf_barrier_flags]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], ebx       ; my_rank
    mov     [rax + 0x0C], r12d      ; step_id
    mov     ecx, [g_n_gpus]
    mov     [rax + 0x10], ecx
    mov     dword [rax + 0x14], 0

    mov     edi, ebx
    mov     rsi, r13
    mov     rdx, rax
    mov     ecx, 32
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys

    inc     ebx
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 8-GPU XGMI P2P Reduce-Scatter + AllGather (pf_p2p_a[0..7] -> dst_field_off)
; edi = total_elems (M * 8192 or M * 4096)
; esi = dst_field_off (offset inside PfGpuWs, e.g. PfGpuWs.x_norm or PfGpuWs.moe_pre)
; ============================================================================
pf_allreduce_rs_ag:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi
    shr     r12d, 3                 ; r12d = slice_elems = total_elems / 8
    mov     r13d, esi               ; dst_field_off

    ; Barrier #1: ensure all peers finished writing pf_p2p_a[g]
    call    pf_xgmi_barrier_all

    ; Phase 1: Reduce-Scatter (pf_p2p_a[0..7] -> pf_p2p_b[g])
    xor     ebx, ebx
.rs_lp:
    cmp     ebx, [g_n_gpus]
    jge     .bar2
    mov     edi, ebx
    mov     esi, PK_RS_8GPU
    call    pf_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    pf_alloc_ka
    lea     r8, [pf_p2p_a]
    xor     ecx, ecx
.cp_a:
    mov     rdx, [r8 + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp_a
    lea     r8, [pf_p2p_b]
    mov     rdx, [r8 + rbx*8]
    mov     [rax + 0x40], rdx       ; p2p_out = pf_p2p_b[g]
    mov     [rax + 0x48], ebx       ; rank = g
    mov     [rax + 0x4C], r12d      ; slice_elems
    mov     qword [rax + 0x50], 0
    mov     qword [rax + 0x58], 0

    ; grid_x = (slice_elems / 512) * 128 = slice_elems >> 2
    mov     ecx, r12d
    shr     ecx, 2
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .rs_lp

.bar2:
    ; Barrier #2: ensure all peers finished writing pf_p2p_b[g]
    call    pf_xgmi_barrier_all

    ; Phase 2: AllGather flat mode (pf_p2p_b[0..7] -> ws[g].<dst_field_off>)
    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, PK_AG_8GPU
    call    pf_get_kern
    mov     r14, rax

    mov     edi, ebx
    call    pf_get_ws
    mov     r15, [rax + r13]        ; dst_out

    mov     edi, ebx
    mov     esi, 96
    call    pf_alloc_ka
    lea     r8, [pf_p2p_b]
    xor     ecx, ecx
.cp_b:
    mov     rdx, [r8 + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp_b
    mov     [rax + 0x40], r15       ; dst_out
    mov     dword [rax + 0x48], 1   ; M = 1 (flat)
    mov     [rax + 0x4C], r12d      ; col_slice = slice_elems
    mov     dword [rax + 0x50], 0xFF ; flat mode
    mov     dword [rax + 0x54], 0
    mov     qword [rax + 0x58], 0

    ; grid_x = 8 * ((slice_elems + 2047) / 2048) * 128
    lea     ecx, [r12d + 2047]
    shr     ecx, 11
    shl     ecx, 10                 ; * 8 * 128
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .ag_lp

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 8-GPU XGMI P2P Column-Split AllGather (pf_p2p_a[0..7] -> ws[g].<dst_field_off>)
; edi = M
; esi = col_slice (512 or 1024)
; edx = col_shift (0 for 512, 1 for 1024)
; ecx = dst_field_off
; ============================================================================
pf_allgather_col:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12d, edi               ; M
    mov     r13d, esi               ; col_slice
    mov     ebp, edx                ; col_shift
    mov     r15d, ecx               ; dst_field_off

    call    pf_xgmi_barrier_all

    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, PK_AG_8GPU
    call    pf_get_kern
    mov     r14, rax

    mov     edi, ebx
    call    pf_get_ws
    mov     r9, [rax + r15]         ; dst_out

    push    r9
    mov     edi, ebx
    mov     esi, 96
    call    pf_alloc_ka
    pop     r9
    lea     r8, [pf_p2p_a]
    xor     ecx, ecx
.cp_a:
    mov     rdx, [r8 + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp_a
    mov     [rax + 0x40], r9        ; dst_out
    mov     [rax + 0x48], r12d      ; M
    mov     [rax + 0x4C], r13d      ; col_slice
    mov     [rax + 0x50], ebp       ; col_shift
    mov     dword [rax + 0x54], 0
    mov     qword [rax + 0x58], 0

    ; grid_x = 8 * M * 128 = M << 10 (both mode 512 and 2x-unrolled mode 1024 use 1 WG/row/peer!)
    mov     ecx, r12d
    shl     ecx, 10
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .ag_lp

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: pf_run_chunk(
; rdi = const u32 *chunk_toks,
; esi = prefix_len,
; edx = chunk_m (1..1024),
; ecx = is_last_chunk (0 or 1)
; ) -> eax (next_token_id if is_last_chunk, else 0; <0 on err)
; ============================================================================
pf_run_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    ; Stack locals:
    ; [rsp+0] = chunk_toks (u64)
    ; [rsp+8] = prefix_len (u32)
    ; [rsp+12] = chunk_m (u32)
    ; [rsp+16] = is_last_chunk (u32)
    ; [rsp+20] = num_slots (u32 = min(PF_MAX_TILES, ceil(chunk_m*8/16) + 32))
    ; [rsp+24] = saved MuseLayer* (u64)
    ; [rsp+32] = saved tap_idx (u32)

    mov     [rsp + 0], rdi
    mov     [rsp + 8], esi
    mov     [rsp + 12], edx
    mov     [rsp + 16], ecx

    ; [P2 / G1] Compute overlap of [prefix_len, prefix_len + chunk_m) with last 2048 prompt tokens!
    mov     dword [pf_cur_cap_n], 0
    mov     dword [pf_cur_cap_row0], 0
    mov     dword [pf_cur_cap_pos], 0
    cmp     qword [g_dflash2_dir], 0
    je      .cap_done
    cmp     dword [pf_df_is_fsm], 0
    jne     .cap_done
    mov     eax, esi                ; cap_start_pos = max(prefix_len, pf_df_win_lo)
    cmp     eax, [pf_df_win_lo]
    jge     .cap_s_ok
    mov     eax, [pf_df_win_lo]
.cap_s_ok:
    lea     r8d, [esi + edx]        ; cap_end_pos = prefix_len + chunk_m
    sub     r8d, eax                ; cap_n = cap_end_pos - cap_start_pos
    jle     .cap_done
    cmp     r8d, 2048
    jle     .cap_n_ok
    ; Clamp to last 2048 rows of chunk
    mov     r9d, r8d
    sub     r9d, 2048
    add     eax, r9d
    mov     r8d, 2048
.cap_n_ok:
    mov     [pf_cur_cap_pos], eax
    mov     [pf_cur_cap_n], r8d
    sub     eax, esi                ; cap_row0 = cap_start_pos - prefix_len
    mov     [pf_cur_cap_row0], eax
.cap_done:

    ; All four dense projections have N divisible by 128, split_k=1,
    ; FP32 output and identical block / LDS geometry. Pick the row tile once.
    mov     eax, PK_GEMM_BF16_N128
    lea     ecx, [rdx + 15]
    shr     ecx, 4
    cmp     edx, 512
    jb      .dense_ready
    mov     eax, PK_GEMM_BF16_M64
    lea     ecx, [rdx + 63]
    shr     ecx, 6
.dense_ready:
    mov     [rsp + 48], eax         ; dense kernel index
    mov     [rsp + 52], ecx         ; number of row tiles

    ; num_slots = min(PF_MAX_TILES, (chunk_m >= 256) ? ((chunk_m >> 3) + 64) : (((chunk_m * 8 + 15) >> 4) + 32))
    ; For M=1024 with EP8 (avg ~80 tiles/GPU), 192 tiles gives skew headroom with fewer dead WGs!
    cmp     edx, 256
    jl      .ns_small
    mov     eax, edx
    shr     eax, 3
    add     eax, 64
    jmp     .ns_clamp
.ns_small:
    mov     eax, edx
    shl     eax, 3
    add     eax, 15
    shr     eax, 4
    add     eax, 32
.ns_clamp:
    cmp     eax, PF_MAX_TILES
    jle     .ns_ok
    mov     eax, PF_MAX_TILES
.ns_ok:
    mov     [rsp + 20], eax

    ; 0. Reset ka_cursor, copy chunk_toks -> tok_ids_vram, run embed + embed_norm on all GPUs
    xor     ebx, ebx
.emb_g:
    cmp     ebx, [g_n_gpus]
    jge     .start_layers

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax
    mov     qword [rbp + PfGpuWs.ka_cursor], 0

    ; Copy chunk_toks[0..chunk_m-1] -> ws.tok_ids_vram
    mov     rdi, [rbp + PfGpuWs.tok_ids_vram]
    mov     rsi, [rsp + 0]
    mov     ecx, [rsp + 12]
    rep     movsd

    ; k_prefill_embed
    mov     edi, ebx
    mov     esi, PK_EMBED
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    lea     r8, [g_embed_tokens_vram]
    mov     rdx, [r8 + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.tok_ids_vram]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 12]
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], MS_HIDDEN

    ; grid_x = chunk_m * 128 * 64 = chunk_m << 13
    mov     ecx, [rsp + 12]
    shl     ecx, 13
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; k_rmsnorm_muse (weightless embed_norm, dim=8192, eps=1e-5, B=chunk_m)
    mov     edi, ebx
    mov     esi, PK_RMSNORM
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], rdx
    mov     qword [rax + 0x10], 0
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     dword [rax + 0x1C], MS_RMS_EPS_F32
    mov     dword [rax + 0x20], MS_NORM_WEIGHTLESS
    mov     dword [rax + 0x24], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 8                  ; chunk_m * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .emb_g

.start_layers:
    sfence
    xor     r14d, r14d              ; il = 0..61

.layer_lp:
    cmp     r14d, MS_N_LAYER
    jge     .final_stage

    ; ========================================================================
    ; STAGE A: Input RMSNorm -> qkvg_proj -> RoPE/KV -> Chunked GQA -> o_proj
    ; ========================================================================
    xor     ebx, ebx
.attn_g:
    cmp     ebx, [g_n_gpus]
    jge     .attn_ar

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax         ; MuseLayer*

    ; A1. k_rmsnorm_bf16_fused (ZERO_CENTER, eps=1e-5, y_f32=0): x_hidden -> x_bf16
    mov     edi, ebx
    mov     esi, PK_RMSNORM_BF16
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + PfGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.input_layernorm]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], MS_RMS_EPS_F32
    mov     dword [rax + 0x28], MS_NORM_ZERO_CENTER
    mov     dword [rax + 0x2C], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; A2. qkvg_proj: BF16 N128 TDM (M=chunk_m, N=2304, K=8192, sk=1) -> qkvg_out
    mov     edi, ebx
    mov     esi, [rsp + 48]
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.qkvg_out]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.qkvg_proj]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 12]
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], MS_QKVG_DIM_PER_GPU
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], 1
    mov     qword [rax + 0x28], 0

    mov     ecx, [rsp + 52]         ; grid_x = row_tiles * N
    imul    ecx, ecx, (18 * 128)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    ; A3. k_reduce_qkvg_rope_kv_bf16 (B=chunk_m, sk=1) -> q_rot, kv_cache_k/v, attn_gate
    mov     edi, ebx
    mov     esi, PK_REDUCE_QKVG_ROPE
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.q_rot]
    mov     [rax + 0x00], rdx
    mov     rdx, [r8 + MuseLayer.kv_cache_k]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.kv_cache_v]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + PfGpuWs.attn_gate]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + PfGpuWs.qkvg_out]
    mov     [rax + 0x20], rdx
    mov     ecx, [rsp + 8]          ; base_pos = prefix_len
    mov     [rax + 0x28], ecx
    mov     dword [rax + 0x2C], MS_Q_PER_GPU
    mov     dword [rax + 0x30], MS_KV_PER_GPU
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    mov     [rax + 0x34], ecx
    mov     dword [rax + 0x38], MS_QK_SCALE_F32
    mov     ecx, [rsp + 12]
    or      ecx, (1 << 16)          ; B = chunk_m, sk = 1
    mov     [rax + 0x3C], ecx

    ; grid_x = chunk_m * 64 * 32 (O(1) bit-shift decomposition!)
    mov     ecx, [rsp + 12]
    shl     ecx, 11
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; A4. k_gqa_chunked_prefill_wmma_bf16 (identity block_table -> direct linear KV!)
    mov     edi, ebx
    mov     esi, PK_GQA_PREFILL
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 96
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.q_rot]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.kv_cache_k]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.kv_cache_v]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + PfGpuWs.attn_gate]
    mov     [rax + 0x20], rdx
    mov     ecx, [rsp + 8]          ; prefix_len
    mov     [rax + 0x28], ecx
    mov     ecx, [rsp + 12]         ; M = chunk_m
    mov     [rax + 0x2C], ecx
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    mov     [rax + 0x30], ecx
    mov     dword [rax + 0x34], MS_Q_PER_GPU
    mov     dword [rax + 0x38], MS_KV_PER_GPU
    mov     dword [rax + 0x3C], 0xFFFFFFFF
    mov     qword [rax + 0x40], 0   ; out_f32 = 0 (BF16 only)
    mov     rdx, [rbp + PfGpuWs.bt_identity]
    mov     [rax + 0x48], rdx
    mov     qword [rax + 0x50], 0
    mov     qword [rax + 0x58], 0

    ; grid_x = (((chunk_m + 7) / 8) * 2) * 256
    mov     ecx, [rsp + 12]
    add     ecx, 7
    shr     ecx, 3
    shl     ecx, 9                  ; * 2 * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 18432
    call    kfd_mgpu_enqueue

    ; A5. o_proj: BF16 N128 TDM (M=chunk_m, N=8192, K=1024, sk=1) -> pf_p2p_a[g]
    mov     edi, ebx
    mov     esi, [rsp + 48]
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    lea     r9, [pf_p2p_a]
    mov     rdx, [r9 + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.attn_out_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.o_proj]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 12]
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], MS_HIDDEN
    mov     dword [rax + 0x20], MS_Q_DIM_PER_GPU
    mov     dword [rax + 0x24], 1
    mov     qword [rax + 0x28], 0

    mov     ecx, [rsp + 52]         ; grid_x = row_tiles * N
    shl     ecx, 13
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .attn_g

.attn_ar:
    ; A6. 8-GPU RS+AG AllReduce of o_proj (chunk_m * 8192) -> x_norm
    mov     edi, [rsp + 12]
    shl     edi, 13                 ; chunk_m * 8192
    mov     esi, PfGpuWs.x_norm
    call    pf_allreduce_rs_ag

    ; ========================================================================
    ; STAGE B: post_attn_norm + res_gate_attn + pre_ffn_norm + router_preexp
    ; ========================================================================
    xor     ebx, ebx
.ffn_pre_g:
    cmp     ebx, [g_n_gpus]
    jge     .preexp_ag

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    ; B1. post_attn_norm (weightless, eps=1e-8) in-place on x_norm
    mov     edi, ebx
    mov     esi, PK_RMSNORM
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.x_norm]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], rdx
    mov     qword [rax + 0x10], 0
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     dword [rax + 0x1C], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x20], MS_NORM_WEIGHTLESS
    mov     dword [rax + 0x24], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; B2. res_gate_attn: k_res_gate_b8 (x_hidden += res_gate(x_norm))
    mov     edi, ebx
    mov     esi, PK_RES_GATE_B8
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.res_gate_attn]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     dword [rax + 0x1C], MS_INV_RES_TEMP_F32

    mov     ecx, [rsp + 12]
    shl     ecx, 13                 ; chunk_m * 8192
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; B3. pre_ffn_norm -> x_bf16 (ZERO_CENTER, eps=1e-5)
    mov     edi, ebx
    mov     esi, PK_RMSNORM_BF16
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + PfGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.pre_ffn_norm]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], MS_RMS_EPS_F32
    mov     dword [rax + 0x28], MS_NORM_ZERO_CENTER
    mov     dword [rax + 0x2C], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; B4. router_preexp_proj: BF16 N128 TDM (M=chunk_m, N=768, K=8192, sk=1)
    mov     edi, ebx
    mov     esi, [rsp + 48]
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.rtr_preexp_out]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.router_preexp_proj]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 12]
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], MS_ROUTER_PREEXP_PER_GPU
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], 1
    mov     qword [rax + 0x28], 0

    mov     ecx, [rsp + 52]         ; grid_x = row_tiles * N
    imul    ecx, ecx, 768
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    ; B5. split rtr_preexp_out -> router_logits[M, 256] + pf_p2p_a[g][M, 512]
    mov     edi, ebx
    mov     esi, PK_SPLIT_RTR
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.router_logits]
    mov     [rax + 0x00], rdx
    lea     r9, [pf_p2p_a]
    mov     rdx, [r9 + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.rtr_preexp_out]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 12]
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; B6. k_moe_router_muse (B=chunk_m) -> topk_ids, topk_weights
    mov     edi, ebx
    mov     esi, PK_MOE_ROUTER
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.topk_ids]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.topk_weights]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.router_logits]
    mov     [rax + 0x10], rdx
    mov     [rax + 0x18], ebx       ; ep_rank = g
    mov     dword [rax + 0x1C], MS_EXPERTS_PER_GPU
    mov     dword [rax + 0x20], MS_OUT_MULT_F32
    mov     ecx, [rsp + 12]
    mov     [rax + 0x24], ecx
    mov     rdx, [r8 + MuseLayer.router_bias]
    mov     [rax + 0x28], rdx
    mov     rdx, [pf_ep_remap_gpu]
    test    rdx, rdx
    jz      .rtr_no_rm
    mov     ecx, r14d
    shl     ecx, 8                  ; il * 256
    add     rdx, rcx
.rtr_no_rm:
    mov     [rax + 0x30], rdx
    mov     qword [rax + 0x38], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 5                  ; chunk_m * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; B7. k_prefill_moe_bucket (1 Wave32) -> tile_local_e, tile_tok_ids, tok_tile_slot, meta
    mov     edi, ebx
    mov     esi, PK_MOE_BUCKET
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.topk_ids]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.tile_local_e]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.tile_tok_ids]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + PfGpuWs.tok_tile_slot]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + PfGpuWs.meta]
    mov     [rax + 0x20], rdx
    mov     ecx, [rsp + 12]
    mov     [rax + 0x28], ecx
    mov     ecx, [rsp + 20]         ; max_tiles = num_slots
    mov     [rax + 0x2C], ecx
    mov     qword [rax + 0x30], 0
    mov     qword [rax + 0x38], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, 32
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .ffn_pre_g

.preexp_ag:
    ; B8. AllGather pre_expert_proj ([M, 512]/GPU -> moe_pre[M, 4096])
    mov     edi, [rsp + 12]
    mov     esi, MS_PRE_EXP_PER_GPU ; 512
    xor     edx, edx                ; col_shift = 0
    mov     ecx, PfGpuWs.moe_pre
    call    pf_allgather_col

    ; ========================================================================
    ; STAGE C: Pre-Expert Norm + Gather + Grouped TDM MoE (MXFP4 or BF16) + Scatter
    ; ========================================================================
    xor     ebx, ebx
.moe_g:
    cmp     ebx, [g_n_gpus]
    jge     .moe_ar

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    cmp     dword [rax + MuseLayer.quant_type], MS_QUANT_BF16
    je      .moe_bf16

    ; --- MXFP4 MoE Path (L1..60) ---
    ; C1. pre_expert_norm (dim=4096, eps=1e-5, ZERO_CENTER) in-place on moe_pre
    mov     edi, ebx
    mov     esi, PK_RMSNORM
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.moe_pre]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.pre_expert_norm]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_MOE_HIDDEN
    mov     dword [rax + 0x1C], MS_RMS_EPS_F32
    mov     dword [rax + 0x20], MS_NORM_ZERO_CENTER
    mov     dword [rax + 0x24], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; C2. k_quant_mxfp4 (N = chunk_m * 4096): moe_pre -> moe_pre_q4, moe_pre_sc
    mov     edi, ebx
    mov     esi, PK_QUANT_MXFP4
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.moe_pre_q4]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.moe_pre_sc]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.moe_pre]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 12]
    shl     ecx, 12                 ; chunk_m * 4096
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 16
    call    kfd_mgpu_enqueue

    ; C3. k_prefill_moe_gather (mode=0 MXFP4): moe_pre_q4/sc -> tile_a_q4/sc
    mov     edi, ebx
    mov     esi, PK_MOE_GATHER
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.tile_a_q4]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.tile_a_sc]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.moe_pre_q4]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + PfGpuWs.moe_pre_sc]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + PfGpuWs.tile_tok_ids]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + PfGpuWs.meta]
    mov     [rax + 0x28], rdx
    mov     dword [rax + 0x30], 0   ; mode = 0 (MXFP4)
    mov     dword [rax + 0x34], 0
    mov     qword [rax + 0x38], 0

    ; grid_x = num_slots * 16 * 64 = num_slots << 10
    mov     ecx, [rsp + 20]
    shl     ecx, 10
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; C4. k_prefill_moe_gu_mxfp4 (M=16, N=4096, K=4096): tile_a_q4/sc -> tile_mid_q4/sc
    mov     edi, ebx
    mov     esi, PK_MOE_GU_MXFP4
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 128
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.tile_mid_q4]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.tile_mid_sc]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.tile_a_q4]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + PfGpuWs.tile_a_sc]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + MuseLayer.exp_gate_w]
    mov     [rax + 0x20], rdx
    mov     rdx, [r8 + MuseLayer.exp_gate_s]
    mov     [rax + 0x28], rdx
    mov     rdx, [r8 + MuseLayer.exp_up_w]
    mov     [rax + 0x30], rdx
    mov     rdx, [r8 + MuseLayer.exp_up_s]
    mov     [rax + 0x38], rdx
    mov     rdx, [rbp + PfGpuWs.tile_local_e]
    mov     [rax + 0x40], rdx
    mov     dword [rax + 0x48], 16
    mov     dword [rax + 0x4C], MS_MOE_INTER
    mov     dword [rax + 0x50], MS_MOE_HIDDEN
    mov     dword [rax + 0x54], (MS_MOE_INTER * (MS_MOE_HIDDEN / 2))
    mov     dword [rax + 0x58], (MS_MOE_INTER * (MS_MOE_HIDDEN / 32))
    mov     dword [rax + 0x5C], 0   ; w_table_off = 0

    ; grid_x = num_slots * (4096 / 64) * 64 = num_slots * 4096
    mov     ecx, [rsp + 20]
    shl     ecx, 12
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    mov     r9d, 53248
    call    kfd_mgpu_enqueue

    ; C5. k_prefill_moe_dn_mxfp4 (M=16, N=4096, K=4096): tile_mid_q4/sc -> tile_dn_f32
    mov     edi, ebx
    mov     esi, PK_MOE_DN_MXFP4
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 128
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.tile_dn_f32]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.tile_mid_q4]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.tile_mid_sc]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.exp_dn_w]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + MuseLayer.exp_dn_s]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + PfGpuWs.tile_local_e]
    mov     [rax + 0x28], rdx
    mov     dword [rax + 0x30], 16
    mov     dword [rax + 0x34], MS_MOE_HIDDEN
    mov     dword [rax + 0x38], MS_MOE_INTER
    mov     dword [rax + 0x3C], (16 * (MS_MOE_INTER / 2))
    mov     dword [rax + 0x40], (16 * (MS_MOE_INTER / 32))
    mov     dword [rax + 0x44], (MS_MOE_HIDDEN * (MS_MOE_INTER / 2))
    mov     dword [rax + 0x48], (MS_MOE_HIDDEN * (MS_MOE_INTER / 32))
    mov     dword [rax + 0x4C], 0   ; w_table_off = 0, F32 output

    ; grid_x = num_slots * (4096 / 128) * 128 = num_slots * 4096
    mov     ecx, [rsp + 20]
    shl     ecx, 12
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 73728
    call    kfd_mgpu_enqueue
    jmp     .moe_post_exp

.moe_bf16:
    ; --- BF16 MoE Path (L0 & L61) ---
    ; C1b. pre_expert_norm -> moe_pre_bf16
    mov     edi, ebx
    mov     esi, PK_RMSNORM_BF16
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.moe_pre_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + PfGpuWs.moe_pre]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.pre_expert_norm]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], MS_MOE_HIDDEN
    mov     dword [rax + 0x24], MS_RMS_EPS_F32
    mov     dword [rax + 0x28], MS_NORM_ZERO_CENTER
    mov     dword [rax + 0x2C], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; C2b. k_prefill_moe_gather (mode=1 BF16): moe_pre_bf16 -> tile_a_bf16
    mov     edi, ebx
    mov     esi, PK_MOE_GATHER
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.tile_a_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + PfGpuWs.moe_pre_bf16]
    mov     [rax + 0x10], rdx
    mov     qword [rax + 0x18], 0
    mov     rdx, [rbp + PfGpuWs.tile_tok_ids]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + PfGpuWs.meta]
    mov     [rax + 0x28], rdx
    mov     dword [rax + 0x30], 1   ; mode = 1 (BF16)
    mov     dword [rax + 0x34], 0
    mov     qword [rax + 0x38], 0

    mov     ecx, [rsp + 20]
    shl     ecx, 10
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; C3b. k_prefill_moe_gu_bf16: tile_a_bf16 -> tile_mid_bf16
    mov     edi, ebx
    mov     esi, PK_MOE_GU_BF16
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.tile_mid_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.tile_a_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.exp_gate_w]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.exp_up_w]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + PfGpuWs.tile_local_e]
    mov     [rax + 0x20], rdx
    mov     dword [rax + 0x28], 16
    mov     dword [rax + 0x2C], MS_MOE_INTER
    mov     dword [rax + 0x30], MS_MOE_HIDDEN
    mov     dword [rax + 0x34], (16 * MS_MOE_HIDDEN * 2)
    mov     dword [rax + 0x38], (MS_MOE_INTER * MS_MOE_HIDDEN * 2)
    mov     dword [rax + 0x3C], 0

    mov     ecx, [rsp + 20]
    shl     ecx, 12
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 73728
    call    kfd_mgpu_enqueue

    ; C4b. k_prefill_moe_dn_bf16: tile_mid_bf16 -> tile_dn_f32 (F32 output)
    mov     edi, ebx
    mov     esi, PK_MOE_DN_BF16
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.tile_dn_f32]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.tile_mid_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.exp_dn_w]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + PfGpuWs.tile_local_e]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], 16
    mov     dword [rax + 0x24], MS_MOE_HIDDEN
    mov     dword [rax + 0x28], MS_MOE_INTER
    mov     dword [rax + 0x2C], (16 * MS_MOE_INTER * 2)
    mov     dword [rax + 0x30], (MS_MOE_HIDDEN * MS_MOE_INTER * 2)
    mov     dword [rax + 0x34], 0   ; F32 output, w_table_off = 0
    mov     qword [rax + 0x38], 0

    mov     ecx, [rsp + 20]
    shl     ecx, 12
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

.moe_post_exp:
    ; C6. post_expert_norm (dim=4096, eps=1e-8, ZC_INSCALED) in-place on tile_dn_f32
    mov     edi, ebx
    mov     esi, PK_RMSNORM_TILES
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.tile_dn_f32]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.post_expert_norm]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_MOE_HIDDEN
    mov     dword [rax + 0x1C], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x20], MS_NORM_ZC_INSCALED
    mov     dword [rax + 0x24], 0
    mov     rdx, [rbp + PfGpuWs.meta]
    mov     [rax + 0x28], rdx

    ; grid_x = num_slots * 16 * 256 = num_slots << 12
    mov     ecx, [rsp + 20]
    shl     ecx, 12
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; C7. k_prefill_moe_scatter (deterministic k=0..7 weighted sum) -> pf_p2p_a[g][M, 4096]
    mov     edi, ebx
    mov     esi, PK_MOE_SCATTER
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    lea     r9, [pf_p2p_a]
    mov     rdx, [r9 + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.tile_dn_f32]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + PfGpuWs.tok_tile_slot]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + PfGpuWs.topk_weights]
    mov     [rax + 0x18], rdx
    mov     ecx, [rsp + 12]
    mov     [rax + 0x20], ecx
    mov     dword [rax + 0x24], MS_MOE_HIDDEN
    mov     qword [rax + 0x28], 0

    ; grid_x = chunk_m * 16 * 64 = chunk_m << 10
    mov     ecx, [rsp + 12]
    shl     ecx, 10
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .moe_g

.moe_ar:
    ; C8. 8-GPU RS+AG AllReduce of MoE output (chunk_m * 4096) -> moe_pre
    mov     edi, [rsp + 12]
    shl     edi, 12                 ; chunk_m * 4096
    mov     esi, PfGpuWs.moe_pre
    call    pf_allreduce_rs_ag

    ; ========================================================================
    ; STAGE D: f32_to_bf16 -> post_expert_proj -> AG -> post_ffn_norm -> res_gate_ffn
    ; ========================================================================
    xor     ebx, ebx
.post_exp_g:
    cmp     ebx, [g_n_gpus]
    jge     .postexp_ag

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    ; D1. k_f32_to_bf16: moe_pre[chunk_m * 4096] -> x_bf16
    mov     edi, ebx
    mov     esi, PK_F32_TO_BF16
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.moe_pre]
    mov     [rax + 0x08], rdx
    mov     ecx, [rsp + 12]
    shl     ecx, 12                 ; chunk_m * 4096
    mov     [rax + 0x10], ecx
    mov     dword [rax + 0x14], 0

    ; grid_x = (N / 128) * 64 = N >> 1
    shr     ecx, 1
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; D2. post_expert_proj: BF16 N128 TDM (M=chunk_m, N=1024, K=4096, sk=1) -> pf_p2p_a[g]
    mov     edi, ebx
    mov     esi, [rsp + 48]
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    lea     r9, [pf_p2p_a]
    mov     rdx, [r9 + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.post_expert_proj]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 12]
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], MS_POST_EXP_PER_GPU
    mov     dword [rax + 0x20], MS_MOE_HIDDEN
    mov     dword [rax + 0x24], 1
    mov     qword [rax + 0x28], 0

    mov     ecx, [rsp + 52]         ; grid_x = row_tiles * N
    shl     ecx, 10
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .post_exp_g

.postexp_ag:
    ; D3. AllGather post_expert_proj ([M, 1024]/GPU -> x_norm[M, 8192])
    mov     edi, [rsp + 12]
    mov     esi, MS_POST_EXP_PER_GPU ; 1024
    mov     edx, 1                  ; col_shift = 1
    mov     ecx, PfGpuWs.x_norm
    call    pf_allgather_col

    ; D4. post_ffn_norm + res_gate_ffn on all GPUs
    xor     ebx, ebx
.post_ffn_g:
    cmp     ebx, [g_n_gpus]
    jge     .chk_taps

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    ; post_ffn_norm (dim=8192, eps=1e-8, ZC_INSCALED) in-place on x_norm
    mov     edi, ebx
    mov     esi, PK_RMSNORM
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.x_norm]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.post_ffn_norm]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     dword [rax + 0x1C], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x20], MS_NORM_ZC_INSCALED
    mov     dword [rax + 0x24], 0

    mov     ecx, [rsp + 12]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; res_gate_ffn: k_res_gate_b8
    mov     edi, ebx
    mov     esi, PK_RES_GATE_B8
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    pf_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + PfGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.res_gate_ffn]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     dword [rax + 0x1C], MS_INV_RES_TEMP_F32

    mov     ecx, [rsp + 12]
    shl     ecx, 13
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .post_ffn_g

.chk_taps:
    ; D5. [P2 / G1] If DFlash2 active & il in {1,16,30,44,59}:
    ;   (a) Capture all `pf_cur_cap_n` rows overlapping last <=2048 prompt tokens into df_taps_bf16
    ;   (b) If last chunk, also copy exact `n_tail` rows into df_get_taps_ctx(g) for df_draft_b8!
    cmp     qword [g_dflash2_dir], 0
    je      .next_layer
    cmp     dword [pf_cur_cap_n], 0
    jle     .next_layer
    mov     edi, r14d
    call    pf_layer_to_tap_idx
    test    eax, eax
    js      .next_layer
    mov     [rsp + 32], eax         ; tap_idx (0..4)

    ; (a) Batched F32->BF16 tap pack for all cap_n rows into ws[g].df_taps_bf16
    xor     ebx, ebx
.tap_pack_g:
    cmp     ebx, [g_n_gpus]
    jge     .tap_chk_tail
    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, PK_DF_TAPS_PACK
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 40
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.df_taps_bf16]
    mov     [rax + 0x00], rdx
    mov     ecx, [pf_cur_cap_row0]
    shl     rcx, 15                 ; cap_row0 * 32768
    add     rcx, [rbp + PfGpuWs.x_hidden]
    mov     [rax + 0x08], rcx
    mov     qword [rax + 0x10], 0
    mov     ecx, [pf_cur_cap_n]
    mov     [rax + 0x18], ecx       ; count = cap_n
    mov     edx, [rsp + 32]
    mov     [rax + 0x1C], edx       ; tap_idx (0..4)
    mov     dword [rax + 0x20], 0   ; mode = 0 (F32 -> BF16)
    mov     dword [rax + 0x24], 0

    shl     ecx, 10                 ; cap_n * 16 * 64
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .tap_pack_g

.tap_chk_tail:
    ; (b) If last chunk, copy exact n_tail rows into df_get_taps_ctx(g) matching df_draft_b8's n_new!
    cmp     dword [rsp + 16], 0
    je      .next_layer
    mov     eax, [pf_df_total_end]
    mov     ecx, [pf_df_prev_comm]
    cmp     eax, ecx
    jae     .nt_diff
    xor     ecx, ecx
.nt_diff:
    sub     eax, ecx                ; n_new that df_draft_b8 will compute
    cmp     eax, 8
    jle     .nt_c1
    mov     eax, 8
.nt_c1:
    test    eax, eax
    jle     .next_layer             ; n_new == 0 -> df_draft_b8 won't read taps_ctx; ring already filled!
    mov     r12d, eax
    cmp     r12d, [rsp + 12]
    jle     .nt_ok
    mov     r12d, [rsp + 12]
.nt_ok:
    mov     r13d, [rsp + 12]
    sub     r13d, r12d              ; start_row

    xor     ebx, ebx
.tap_g:
    cmp     ebx, [g_n_gpus]
    jge     .next_layer
    mov     edi, ebx
    call    df_get_taps_ctx
    test    rax, rax
    jz      .tap_next_g
    mov     r15, rax                ; taps_ctx[g] base
    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    ; b = 0..n_tail-1
    xor     eax, eax
    mov     [rsp + 36], eax
.tap_b:
    mov     ecx, [rsp + 36]
    cmp     ecx, r12d
    jge     .tap_next_g

    mov     edi, ebx
    mov     esi, PK_REDUCE_SPLITK
    call    pf_get_kern
    mov     [rsp + 40], rax

    mov     edi, ebx
    mov     esi, 32
    call    pf_alloc_ka
    ; dst = taps_ctx + (b * 5 + tap_idx) * 32768
    mov     ecx, [rsp + 36]
    imul    ecx, ecx, 5
    add     ecx, [rsp + 32]
    shl     rcx, 15
    add     rcx, r15
    mov     [rax + 0x00], rcx
    ; src = x_hidden + (start_row + b) * 32768
    mov     ecx, r13d
    add     ecx, [rsp + 36]
    shl     rcx, 15
    add     rcx, [rbp + PfGpuWs.x_hidden]
    mov     [rax + 0x08], rcx
    mov     dword [rax + 0x10], MS_HIDDEN
    mov     dword [rax + 0x14], 1   ; split_k = 1 (GPU memcpy)
    mov     qword [rax + 0x18], 0

    mov     edi, ebx
    mov     rsi, [rsp + 40]
    mov     rdx, rax
    mov     ecx, ((MS_HIDDEN / 256) * 64)
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     dword [rsp + 36]
    jmp     .tap_b

.tap_next_g:
    inc     ebx
    jmp     .tap_g

.next_layer:
    inc     r14d
    jmp     .layer_lp

.final_stage:
    ; [P2 / G1] Commit captured <=2048 prompt rows into c=1 DFlash2 5-layer K/V ring!
    cmp     dword [pf_cur_cap_n], 0
    jle     .after_df_ring
    call    pf_commit_df_ring
.after_df_ring:
    ; If NOT last chunk, just kick & sync and return 0!
    cmp     dword [rsp + 16], 0
    je      .kick_only

    ; Last chunk: run final_norm + lm_head + softcap_argmax on LAST token (m = chunk_m - 1)
    ; Writes logits into muse_serve_get_logits_local(g) so FSM mode works identically!
    mov     r12d, [rsp + 12]
    dec     r12d
    shl     r12, 15                 ; (chunk_m - 1) * 32768 byte offset

    xor     ebx, ebx
.lm_g:
    cmp     ebx, [g_n_gpus]
    jge     .lm_sync

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    ; 1. final_norm (B=1, STANDARD, eps=1e-5): x_hidden[last] -> x_bf16
    mov     edi, ebx
    mov     esi, PK_RMSNORM_BF16
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + PfGpuWs.x_hidden]
    add     rdx, r12
    mov     [rax + 0x10], rdx
    lea     r8, [g_final_norm]
    mov     rdx, [r8 + rbx*8]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], MS_RMS_EPS_F32
    mov     dword [rax + 0x28], MS_NORM_STANDARD
    mov     dword [rax + 0x2C], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, 256
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; 2. lm_head: k_gemm_bf16_wmma_n128_tdm (M=1, N=vocab_per_gpu, K=8192, sk=1) -> logits_local[g]
    mov     edi, ebx
    call    muse_serve_get_logits_local
    mov     r13, rax                ; logits_local[g]

    mov     edi, ebx
    mov     esi, PK_GEMM_BF16_N128
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     [rax + 0x00], r13
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x08], rdx
    lea     r8, [g_lm_head]
    mov     rdx, [r8 + rbx*8]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], 1
    mov     ecx, [g_vocab_per_gpu]
    mov     [rax + 0x1C], ecx
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], 1
    mov     qword [rax + 0x28], 0

    ; grid_x = ((vocab_per_gpu + 127) / 128) * 128
    mov     ecx, [g_vocab_per_gpu]
    add     ecx, 127
    and     ecx, -128
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    ; 3. k_lmhead_softcap_argmax (B=1) -> g_argmax_vals[g], g_argmax_ids[g]
    mov     edi, ebx
    mov     esi, PK_LMHEAD_ARGMAX
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     rdx, [g_argmax_vals]
    lea     rdx, [rdx + rbx*4]
    mov     [rax + 0x00], rdx
    mov     rdx, [g_argmax_ids]
    lea     rdx, [rdx + rbx*4]
    mov     [rax + 0x08], rdx
    mov     [rax + 0x10], r13
    mov     ecx, [g_vocab_per_gpu]
    mov     [rax + 0x18], ecx
    mov     edx, ebx
    imul    edx, ecx
    mov     [rax + 0x1C], edx       ; vocab_offset = g * vocab_per_gpu
    mov     dword [rax + 0x20], 1   ; B = 1
    mov     dword [rax + 0x24], 0   ; write_capped = 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, 32
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .lm_g

.lm_sync:
    call    kfd_mgpu_kick_all
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret_err

    ; Reduce 8 GPUs' (g_argmax_vals[g], g_argmax_ids[g]) on host
    mov     r8, [g_argmax_vals]
    mov     r9, [g_argmax_ids]
    movss   xmm0, [r8]
    mov     eax, [r9]
    mov     ecx, 1
.red_am:
    cmp     ecx, [g_n_gpus]
    jge     .ret_ok
    movss   xmm1, [r8 + rcx*4]
    ucomiss xmm1, xmm0
    jbe     .red_next
    movaps  xmm0, xmm1
    mov     eax, [r9 + rcx*4]
.red_next:
    inc     ecx
    jmp     .red_am

.kick_only:
    call    kfd_mgpu_kick_all
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret_err
    xor     eax, eax
    jmp     .ret_ok

.ret_err:
    mov     eax, -1
.ret_ok:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: pf_commit_df_ring()
;   Populates the c=1 DFlash2 5-layer K/V ring (DFlashLayer.k_ring / v_ring)
;   from ws[g].df_taps_bf16[0..pf_cur_cap_n-1] in <=2 batched sub-chunks of 1024!
;   Uses ONLY x_norm, x_bf16, qkvg_out, pf_p2p_a/b (leaves x_hidden untouched!).
; ============================================================================
pf_commit_df_ring:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    ; Stack locals:
    ;   [rsp+0]  = sub_off (u32)
    ;   [rsp+4]  = sub_m (u32, 1..1024)
    ;   [rsp+8]  = gemm_pkid (u32)
    ;   [rsp+12] = row_tiles (u32)
    ;   [rsp+16] = DFlashLayer* (u64)

    mov     r12d, [pf_cur_cap_n]    ; total cap_n (1..2048)
    test    r12d, r12d
    jle     .dfr_ret
    mov     r13d, [pf_cur_cap_pos]  ; starting seq_pos

    ; Populate coherent GTT pf_df_meta_gtt:
    ;   +0x0000: u32 ctx_idx[k] = k
    ;   +0x2000: u64 ctx_meta[k] = {lo32 = cap_pos + k, hi32 = 0}
    mov     r8, [pf_df_meta_gtt]
    lea     r9, [r8 + 0x2000]
    xor     ecx, ecx
.dfr_meta_lp:
    cmp     ecx, r12d
    jge     .dfr_meta_done
    mov     [r8 + rcx*4], ecx
    lea     eax, [r13d + ecx]
    mov     qword [r9 + rcx*8], rax ; zero-extended u32 -> lo32=seq_pos, hi32=0!
    inc     ecx
    jmp     .dfr_meta_lp
.dfr_meta_done:
    sfence

    mov     dword [rsp + 0], 0      ; sub_off = 0
.dfr_sub_lp:
    mov     eax, [rsp + 0]
    cmp     eax, r12d
    jge     .dfr_ret
    mov     ecx, r12d
    sub     ecx, eax
    cmp     ecx, 1024
    jle     .dfr_sm_ok
    mov     ecx, 1024
.dfr_sm_ok:
    mov     [rsp + 4], ecx          ; sub_m (1..1024)

    ; Pick GEMM kernel & row_tiles for sub_m
    mov     eax, PK_GEMM_BF16_N128
    lea     edx, [ecx + 15]
    shr     edx, 4
    cmp     ecx, 64
    jb      .dfr_gk_ok
    mov     eax, PK_GEMM_BF16_M64
    lea     edx, [ecx + 63]
    shr     edx, 6
.dfr_gk_ok:
    mov     [rsp + 8], eax
    mov     [rsp + 12], edx

    ; 1. Gather 5120-BF16 TP8 tap slice + fc GEMM -> F32 pf_p2p_a[g]
    xor     ebx, ebx
.dfr_fc_g:
    cmp     ebx, [g_n_gpus]
    jge     .dfr_fc_ar

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    ; k_cb_df_taps_pack (mode=2, tp_rank=g) -> ws[g].df_ctx_taps[sub_m, 5120]
    mov     edi, ebx
    mov     esi, PK_DF_TAPS_PACK
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 40
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.df_taps_bf16]
    mov     [rax + 0x08], rdx
    mov     ecx, [rsp + 0]          ; sub_off
    mov     rdx, [pf_df_meta_gtt]
    lea     rdx, [rdx + rcx*4]
    mov     [rax + 0x10], rdx       ; src_idx_ptr
    mov     ecx, [rsp + 4]          ; sub_m
    mov     [rax + 0x18], ecx
    mov     [rax + 0x1C], ebx       ; tp_rank = g
    mov     dword [rax + 0x20], 2   ; mode = 2
    mov     dword [rax + 0x24], 0

    imul    ecx, ecx, 640           ; sub_m * 10 * 64
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys

    ; fc GEMM: [sub_m, 5120] x [8192, 5120]^T -> F32 pf_p2p_a[g]
    mov     edi, ebx
    mov     esi, [rsp + 8]
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    lea     r8, [pf_p2p_a]
    mov     rdx, [r8 + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.df_ctx_taps]
    mov     [rax + 0x08], rdx
    lea     r8, [g_df_fc]
    mov     rdx, [r8 + rbx*8]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 4]
    mov     [rax + 0x18], ecx       ; M = sub_m
    mov     dword [rax + 0x1C], DF_HIDDEN
    mov     dword [rax + 0x20], (DF_FC_IN / 8)
    mov     dword [rax + 0x24], 1   ; split_k = 1
    mov     qword [rax + 0x28], 0   ; out_bf16 = 0 (F32)

    mov     ecx, [rsp + 12]
    shl     ecx, 13                 ; row_tiles * 8192
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .dfr_fc_g

.dfr_fc_ar:
    ; 2. 8-GPU XGMI RS+AG -> ws[g].x_norm[sub_m, 8192] (F32)
    mov     edi, [rsp + 4]
    shl     edi, 13                 ; sub_m * 8192
    mov     esi, PfGpuWs.x_norm
    call    pf_allreduce_rs_ag

    ; 3. hidden_norm -> ws[g].x_bf16 + 5-layer kv_proj + k_cb_df_qkv_rope_ring -> DFlashLayer.k_ring/v_ring
    xor     ebx, ebx
.dfr_kv_g:
    cmp     ebx, [g_n_gpus]
    jge     .dfr_sub_next

    mov     edi, ebx
    call    pf_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, PK_RMSNORM_BF16
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + PfGpuWs.x_norm]
    mov     [rax + 0x10], rdx
    lea     r8, [g_df_hidden_norm]
    mov     rdx, [r8 + rbx*8]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], DF_HIDDEN
    mov     dword [rax + 0x24], DF_RMS_EPS_F32
    mov     dword [rax + 0x28], 0   ; MS_NORM_STANDARD
    mov     dword [rax + 0x2C], 0

    mov     ecx, [rsp + 4]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    xor     r14d, r14d              ; il = 0..DF_N_LAYER-1
.dfr_l:
    cmp     r14d, DF_N_LAYER
    jge     .dfr_kv_ng

    mov     edi, ebx
    mov     esi, r14d
    call    df_st_get_layer
    mov     [rsp + 16], rax

    ; kv_proj GEMM: [sub_m, 8192] x [256, 8192]^T -> F32 ws[g].qkvg_out
    mov     edi, ebx
    mov     esi, [rsp + 8]
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    pf_alloc_ka
    mov     r8, [rsp + 16]
    mov     rdx, [rbp + PfGpuWs.qkvg_out]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + PfGpuWs.x_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + DFlashLayer.kv_proj]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 4]
    mov     [rax + 0x18], ecx       ; M = sub_m
    mov     dword [rax + 0x1C], (2 * DF_KV_DIM_PER_GPU)
    mov     dword [rax + 0x20], DF_HIDDEN
    mov     dword [rax + 0x24], 1   ; split_k = 1
    mov     qword [rax + 0x28], 0   ; out_bf16 = 0 (F32)

    mov     ecx, [rsp + 12]
    shl     ecx, 8                  ; row_tiles * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    ; k_cb_df_qkv_rope_ring (mode=0, n_q=0, n_kv=1, ring_stride=0) -> DFlashLayer.k_ring/v_ring!
    mov     edi, ebx
    mov     esi, PK_DF_QKV_ROPE_RING
    call    pf_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    pf_alloc_ka
    mov     r8, [rsp + 16]
    mov     qword [rax + 0x00], 0   ; out_q = NULL
    mov     rdx, [r8 + DFlashLayer.k_ring]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + DFlashLayer.v_ring]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + PfGpuWs.qkvg_out]
    mov     [rax + 0x18], rdx
    mov     qword [rax + 0x20], 0   ; q_norm = NULL
    mov     rdx, [r8 + DFlashLayer.k_norm]
    mov     [rax + 0x28], rdx
    mov     ecx, [rsp + 0]          ; sub_off
    mov     rdx, [pf_df_meta_gtt]
    add     rdx, 0x2000
    lea     rdx, [rdx + rcx*8]
    mov     [rax + 0x30], rdx       ; meta_ptr
    mov     ecx, [rsp + 4]
    mov     [rax + 0x38], ecx       ; M = sub_m
    mov     dword [rax + 0x3C], 0   ; n_q = 0 (mode 0)
    mov     dword [rax + 0x40], DF_KV_PER_GPU
    mov     dword [rax + 0x44], 0   ; ring_stride_b = 0 (single slot 0)
    mov     qword [rax + 0x48], 0

    shl     ecx, 6                  ; sub_m * 2 * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     r14d
    jmp     .dfr_l

.dfr_kv_ng:
    inc     ebx
    jmp     .dfr_kv_g

.dfr_sub_next:
    mov     eax, [rsp + 4]
    add     [rsp + 0], eax
    jmp     .dfr_sub_lp

.dfr_ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Public Entry: muse_prefill_chunked_816b(tok_ids, start_pos, count, is_fsm)
; ============================================================================
muse_prefill_chunked_816b:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     r12, rdi                ; tok_ids (base of full prompt)
    mov     r13d, esi               ; start_pos
    mov     r14d, edx               ; remaining count
    mov     r15d, ecx               ; is_fsm

    test    r14d, r14d
    jle     .bad_arg

    ; Save DFlash2 2048-token sliding-window bounds for this prompt
    lea     eax, [r13d + r14d]
    mov     [pf_df_total_end], eax
    sub     eax, 2048
    jns     .win_ok
    xor     eax, eax
.win_ok:
    mov     [pf_df_win_lo], eax
    mov     [pf_df_is_fsm], r15d

    call    pf_lazy_init
    test    eax, eax
    js      .ret

    xor     ebx, ebx                ; offset = 0
    xor     ebp, ebp                ; last_pred = 0

.chunk_lp:
    cmp     r14d, 0
    jle     .done

    mov     edx, r14d
    cmp     edx, PF_MAX_CHUNK
    jle     .cm_ok
    mov     edx, PF_MAX_CHUNK
.cm_ok:
    mov     [rsp + 0], edx          ; chunk_m

    xor     ecx, ecx                ; is_last_chunk = 0
    cmp     edx, r14d
    jne     .not_last
    mov     ecx, 1
.not_last:
    lea     esi, [r13d + ebx]       ; prefix_len = start_pos + offset
    mov     eax, esi
    lea     rdi, [r12 + rax*4]      ; &tok_ids[prefix_len]
    call    pf_run_chunk
    test    eax, eax
    js      .ret
    mov     ebp, eax

    mov     edx, [rsp + 0]
    add     ebx, edx
    sub     r14d, edx
    jmp     .chunk_lp

.done:
    mov     eax, ebp
    jmp     .ret

.bad_arg:
    mov     eax, -22
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
