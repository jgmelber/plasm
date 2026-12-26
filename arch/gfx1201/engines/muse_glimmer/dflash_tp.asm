; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/muse_glimmer/dflash_tp.asm
; DFlash-2 drafter for the tensor-parallel engine. dflash_inject_taps and
; dflash_draft_block are the single-GPU driver from main.asm, run on every rank
; with that rank's activations (the main.asm ACT_* layout) and weights: the
; drafter's attention, conv and norms are replicated, its FFN and the LM head
; are sharded like the target's. The FFN down partial sums are reduced with a
; sum-only k_ar_sandwich_q8 call per layer; the ranks' per-row top-16 of their
; vocab rows are merged on the host before the selector walk. The target
; forward saves the five taps on every rank.
;
;   dft_setup() -> 0 / <0
;   dflash_inject_taps(edi = B)    rows in g_df_arena + ARENA_ROW_META
;   dflash_draft_block(edi = anchor_tok, esi = base_pos, edx = slot_id)
;                                  -> df_draft_ids[0 .. DF_N_DRAFT-1]
; Inject is not synchronized: rank 0's queue orders it before the next
; dispatch; it uses its own kernarg region and a snapshot of the row meta.
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "muse_glimmer_consts.inc"

%define DFT_KA_STRIDE   128
%include "muse_tp.inc"
%define DFT_KA_DRAFT    ARENA_KA_BASE               ; + rank * 0x10000
%define DFT_KA_INJECT   0xE0000                     ; + rank * 0x8000
%define DFT_TOPK        0x180000                    ; + rank * 0x2000: f32 val[64][16], u32 idx
%define DFT_SEL_ROWS    (DF_N_DRAFT)
%define DFT_INJ_META    0x1C0000                    ; inject's own copy of the row meta
%define DFT_ARENA_BYTES 0x200000

extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_upload
extern kfd_mgpu_load_code
extern kfd_mgpu_enqueue
extern kfd_mgpu_enqueue_nobar
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync
extern kfd_print_str
extern kfd_print_hex64
extern kfd_mgpu_fini
extern dflash_select_walk
extern kfd_mgpu_sync_all
extern tp_ranks
extern tp_ar_bases
extern g_sh
extern g_ar_slots
extern g_ar_flags
extern g_df_layers_r
extern g_df_fc_r
extern g_df_enc_norm_r
extern g_df_out_norm_r
extern g_df_layers
extern g_df_fc
extern g_df_enc_norm
extern g_df_out_norm
extern g_df_sel_hidden

global dft_setup
global dflash_inject_taps
global dflash_draft_block
global g_df_act
global dft_act_r
global g_df_arena
global df_draft_ids

section .rodata
m_dft_fail:     db 'MUSE-TP DFlash-2 FAIL code=0x',0
m_dft_nl:       db 10,0
align 16
dft_rope_freq:
    dd 0x3E22F983, 0x3E04C310, 0x3DD84CE5, 0x3DB033B7, 0x3D8F8986, 0x3D69DB12, 0x3D3E80C0, 0x3D1B2FDD
    dd 0x3CFCD601, 0x3CCDF6EB, 0x3CA7C841, 0x3C88ADA6, 0x3C5EAE57, 0x3C356659, 0x3C13C57A, 0x3BF0C117
    dd 0x3BC41F60, 0x3B9FC3CB, 0x3B8225AD, 0x3B540A4F, 0x3B2CBB4E, 0x3B0CB5CF, 0x3AE53FF8, 0x3ABAC03B
    dd 0x3A982169, 0x3A77DB34, 0x3A49E872, 0x3A247A4C, 0x3A05FC84, 0x39DA4B95, 0x39B1D3BB, 0x3990DC6A
    dd 0x396C0335, 0x39404287, 0x391C9E42, 0x38FF2AF3, 0x38CFDD33, 0x38A95464, 0x3889F058, 0x3860BC17
    dd 0x383712A2, 0x3815225E, 0x37F2F983, 0x37C5EE6C, 0x37A13D00, 0x378358F5, 0x3755FEF0, 0x372E5320
    dd 0x370E0206, 0x36E75D3B, 0x36BC7927, 0x36998897, 0x367A2464, 0x364BC526, 0x3625FEA1, 0x360738DB
    dd 0x35DC4EFA, 0x35B37794, 0x3592326E, 0x356E306E, 0x35420874, 0x351E1009, 0x3500C2B3, 0x34D1C7F8

%macro KERNEL 2
    align 256
    %1:
    incbin %2
%endmacro
%defstr DFT_NSTR MG_TP
%strcat DFT_K_SWIGLU "build/tp", DFT_NSTR, "/k_swiglu_q8.bin"
align 256
dft_code:
    KERNEL dk_rmsnorm,   "build/k_rmsnorm_q8.bin"
    KERNEL dk_mm_b16,    "build/k_q4k_wmma_b16.bin"
    KERNEL dk_mm_pf,     "build/k_q4k_wmma_pf.bin"
    KERNEL dk_mm_sk,     "build/k_q4k_wmma_sk.bin"
    KERNEL dk_swiglu,    "build/k_swiglu_q8.bin"
    KERNEL dk_embed,     "build/k_embed_q4k.bin"
    KERNEL dk_concat,    "build/k_df_concat_q8.bin"
    KERNEL dk_bf16_mm,   "build/k_df_bf16_mm.bin"
    KERNEL dk_dyn_conv,  "build/k_df_dyn_conv_q8.bin"
    KERNEL dk_qk_rope,   "build/k_df_qk_rope_kv.bin"
    KERNEL dk_gqa,       "build/k_df_noncausal_gqa_q8.bin"
    KERNEL dk_topk_s1,   "build/k_df_topk16_s1.bin"
    KERNEL dk_topk_s2,   "build/k_df_topk16_s2.bin"
    KERNEL dk_ar,        "build/k_ar_sandwich_q8.bin"
    KERNEL dk_swiglu_tp, DFT_K_SWIGLU
align 256
dft_code_end:

section .bss
alignb 16
g_df_act:       resq 1
dft_act_r:      resq 8
dft_rank:       resd 1
dft_lm_rows:    resd 1
dft_rowcalls:   resq 1
g_df_arena:     resq 1
dft_ka:         resq 1
dft_tok_embd:   resq 1
dft_output_w:   resq 1
df_inp_ids:     resd DF_BLOCK_SIZE
df_draft_ids:   resd DF_N_DRAFT
dft_taken:      resd 4

section .text

%macro DKA 1
    mov %1,[dft_ka]
    add qword [dft_ka],DFT_KA_STRIDE
%endmacro

; DENQ kernel, grid, block, lds (r9 = kernarg), barrier dispatch on GPU 0
%macro DENQ 4
    mov ecx,%2
    mov edi,[dft_rank]
    lea rsi,[%1]
    mov rdx,r9
    mov r8d,%3
    mov r9d,%4
    call kfd_mgpu_enqueue
    test rax,rax
    js dft_fatal
%endmacro

dft_fatal:
    push rdi
    lea rdi,[m_dft_fail]
    call kfd_print_str
    mov edi,0xDF70
    call kfd_print_hex64
    lea rdi,[m_dft_nl]
    call kfd_print_str
    pop rdi
    and rsp,-16
    call kfd_mgpu_fini
    mov edi,1
    mov eax,SYS_exit
    syscall

; dft_setup(): code, GTT arena and one activation slab per rank
dft_setup:
    push rbx
    lea rdi,[dft_code]
    mov esi,dft_code_end - dft_code
    call kfd_mgpu_load_code
    test rax,rax
    js .fail
    mov rdi,DFT_ARENA_BYTES
    call kfd_mgpu_alloc_shared
    test rax,rax
    jz .fail
    mov [g_df_arena],rax
    xor ebx,ebx
.rk:
    mov edi,ebx
    mov rsi,ACT_TOTAL_BYTES
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .fail
    lea rcx,[dft_act_r]
    mov [rcx+rbx*8],rax
    mov edi,ebx
    lea rsi,[rax+ACT_ROPE_FREQ]
    lea rdx,[dft_rope_freq]
    mov ecx,256
    call kfd_mgpu_upload
    test rax,rax
    js .fail
    inc ebx
    cmp ebx,TP_N
    jb .rk
    mov rax,[dft_act_r]
    mov [g_df_act],rax
    xor eax,eax
    pop rbx
    ret
.fail:
    mov rax,-1
    pop rbx
    ret

; dft_switch(edi = rank, esi = 0 draft / 1 inject): point the driver's globals at
; this rank's activations, weights and kernarg region
dft_switch:
    push rsi
    mov [dft_rank],edi
    mov eax,edi
    lea rcx,[dft_act_r]
    mov rcx,[rcx+rax*8]
    mov [g_df_act],rcx
    lea rcx,[g_df_fc_r]
    mov rcx,[rcx+rax*8]
    mov [g_df_fc],rcx
    lea rcx,[g_df_enc_norm_r]
    mov rcx,[rcx+rax*8]
    mov [g_df_enc_norm],rcx
    lea rcx,[g_df_out_norm_r]
    mov rcx,[rcx+rax*8]
    mov [g_df_out_norm],rcx
    imul rcx,rax,TPRank_size
    lea rdx,[tp_ranks]
    add rcx,rdx
    mov rdx,[rcx+TPRank.tok_embd]
    mov [dft_tok_embd],rdx
    mov rdx,[rcx+TPRank.output_w]
    mov [dft_output_w],rdx
    mov edx,[rcx+TPRank.lm_groups]
    shl edx,6
    mov [dft_lm_rows],edx
    imul rsi,rax,DF_N_LAYER * DFLayer_size
    lea rcx,[g_df_layers_r]
    add rsi,rcx
    lea rdi,[g_df_layers]
    mov ecx,DF_N_LAYER * DFLayer_size
    rep movsb
    pop rsi
    mov eax,[dft_rank]
    mov rcx,[g_df_arena]
    test esi,esi
    jnz .inj
    shl eax,16
    lea rax,[rcx+rax+DFT_KA_DRAFT]
    jmp .ka
.inj:
    shl eax,15
    lea rax,[rcx+rax+DFT_KA_INJECT]
.ka:
    mov [dft_ka],rax
    ret

; dft_mm(rdi = y, rsi = W, rdx = x_q8, ecx = M, r8d = K, r10d = B) on GPU 0
; dft_mm_nb: same without a barrier (independent of the previous GEMM)
dft_mm_nb:
    push rbx
    xor ebx,ebx
    jmp dft_mm_common
dft_mm:
    push rbx
    mov ebx,1
dft_mm_common:
    push r12
    mov r12d,ecx
    DKA r9
    mov [r9+0x00],rdi
    mov [r9+0x08],rsi
    mov [r9+0x10],rdx
    mov [r9+0x18],ecx
    mov [r9+0x1C],r8d
    mov [r9+0x20],r10d
    mov eax,r12d
    shl eax,2
    mov [r9+0x24],eax
    mov eax,r8d
    shr eax,5
    imul eax,eax,40
    mov [r9+0x28],eax
    mov dword [r9+0x2C],0
    lea rsi,[dk_mm_b16]
    mov ecx,r12d
    shl ecx,1
    mov r8d,128
    mov eax,5120
    cmp r10d,MG_MAX_B
    ja .pf
    cmp r12d,4096               ; B <= 16, M >= 4096: single-tile kernel (bit-identical)
    jb .go
    mov dword [r9+0x30],0
    lea ecx,[r12d+127]
    shr ecx,7
    shl ecx,8
    lea rsi,[dk_mm_sk]
    mov r8d,256
    mov eax,21504
    jmp .go
.pf:
    lea eax,[r10d+63]
    shr eax,6
    lea ecx,[r12d+127]
    shr ecx,7
    shl ecx,8
    imul ecx,eax
    lea rsi,[dk_mm_pf]
    mov r8d,256
    mov eax,21504
.go:
    mov edi,[dft_rank]
    mov rdx,r9
    mov r9d,eax
    test ebx,ebx
    jz .nobar
    call kfd_mgpu_enqueue
    jmp .chk
.nobar:
    call kfd_mgpu_enqueue_nobar
.chk:
    test rax,rax
    js dft_fatal
    pop r12
    pop rbx
    ret

; dft_merge_topk: per draft row, top-16 of the ranks' top-16 (global ids, value
; descending, ties to the lower id) -> ARENA_DF_UNARY / ARENA_DF_CAND
dft_merge_topk:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r15,[g_df_arena]
    xor ebp,ebp                 ; row
.row:
    xor r12d,r12d               ; k (output slot)
    xor eax,eax
    mov [dft_taken],rax
    mov [dft_taken+8],rax
.slot:
    ; pick the best untaken candidate over ranks x 16
    mov eax,0xFF800000
    movd xmm0,eax
    mov r13d,-1                 ; best id
    mov r14d,-1                 ; best flat index
    xor ebx,ebx                 ; flat index = rank*16 + j
.cand:
    cmp ebx,TP_N * 16
    jae .picked
    bt dword [dft_taken],ebx
    jc .next
    mov eax,ebx
    shr eax,4                   ; rank
    mov ecx,ebx
    and ecx,15
    mov edx,eax
    shl edx,13
    lea rdx,[r15+DFT_TOPK+rdx]
    mov r8d,ebp
    shl r8d,6
    lea r8,[r8+rcx*4]
    movss xmm1,[rdx+r8]
    mov r9d,[rdx+r8+0x1000]
    imul rax,rax,TPRank_size
    lea r10,[tp_ranks]
    add r9d,[r10+rax+TPRank.lm_first]
    ucomiss xmm1,xmm0
    ja .better
    jb .next
    jp .next
    cmp r9d,r13d
    jae .next
.better:
    movaps xmm0,xmm1
    mov r13d,r9d
    mov r14d,ebx
.next:
    inc ebx
    jmp .cand
.picked:
    bts dword [dft_taken],r14d
    mov eax,ebp
    shl eax,6
    lea eax,[rax+r12*4]
    movss [r15+ARENA_DF_UNARY+rax],xmm0
    mov [r15+ARENA_DF_CAND+rax],r13d
    inc r12d
    cmp r12d,16
    jb .slot
    inc ebp
    cmp ebp,DF_N_DRAFT
    jb .row
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; DFlash-2 GPU driver (from main.asm)
; ============================================================================
dflash_inject_taps:
    push rbx
    push rbp
    push r12
    push r15
    push r13
    sub rsp,8
    mov r12d,edi                ; B
    ; snapshot the rows: the host rewrites ARENA_ROW_META before this runs
    mov rsi,[g_df_arena]
    lea rdi,[rsi+DFT_INJ_META]
    add rsi,ARENA_ROW_META
    mov ecx,r12d
    rep movsq
    xor r13d,r13d
.inj_rank:
    mov edi,r13d
    mov esi,1
    call dft_switch
    mov r15,[g_df_act]

    ; 1. Concat 5 target taps [5, 16, 6656] -> Q8_1 [B, 33280]
    DKA r9
    lea rax,[r15 + ACT_DF_FC_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_TAPS]
    mov [r9+0x08],rax
    mov [r9+0x10],r12d
    mov dword [r9+0x14],0
    mov eax,r12d
    shl eax,16                  ; B * 2048 * 32
    DENQ dk_concat, eax, 32, 0

    ; 2. fc.weight (6656 x 33280 Q4_K) -> ACT_DF_X
    lea rdi,[r15 + ACT_DF_X]
    mov rsi,[g_df_fc]
    lea rdx,[r15 + ACT_DF_FC_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,(MG_D_MODEL * 5)
    mov r10d,r12d
    call dft_mm

    ; 3. enc.output_norm (eps=1e-5) -> ACT_X_Q8
    DKA r9
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[g_df_enc_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    mov qword [r9+0x20],0
    mov eax,r12d
    shl eax,8
    DENQ dk_rmsnorm, eax, 256, 32

    ; 4. For each of 5 draft layers: K_ctx, V_ctx -> k_norm + RoPE -> F16 KV cache
    xor ebx,ebx
    lea rbp,[g_df_layers]
.inj_lp:
    cmp ebx,DF_N_LAYER
    jae .inj_sync

    lea rdi,[r15 + ACT_DF_K]
    mov rsi,[rbp + DFLayer.attn_k]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r12d
    call dft_mm

    lea rdi,[r15 + ACT_DF_V]
    mov rsi,[rbp + DFLayer.attn_v]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,r12d
    call dft_mm_nb     ; concurrent with K_ctx!

    DKA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_K]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_V]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.k_cache]
    mov [r9+0x18],rax
    mov rax,[rbp + DFLayer.v_cache]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov rax,[rbp + DFLayer.attn_k_norm]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_ROPE_FREQ]
    mov [r9+0x38],rax
    mov rax,[g_df_arena]
    add rax,DFT_INJ_META
    mov [r9+0x40],rax
    mov dword [r9+0x48],0       ; mode = 0 (inject)
    mov dword [r9+0x4C],0
    mov eax,r12d
    shl eax,9                   ; B * 16 * 32
    DENQ dk_qk_rope, eax, 32, 0

    add rbp,DFLayer_size
    inc ebx
    jmp .inj_lp

.inj_sync:
    call kfd_mgpu_kick_all     ; no sync: each queue runs inject before its next dispatch
    inc r13d
    cmp r13d,TP_N
    jb .inj_rank
    add rsp,8
    pop r13
    pop r15
    pop r12
    pop rbp
    pop rbx
    ret

; dflash_draft_block(edi = anchor_tok, esi = base_pos, edx = slot_id)
; Produces 15 draft tokens in df_draft_ids[0..14].
dflash_draft_block:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                ; anchor_tok
    mov r13d,esi                ; base_pos
    mov r14d,edx                ; slot_id
    mov r15,[g_df_act]

    ; 1. Build df_inp_ids = [anchor_tok, MASK, ..., MASK] and ARENA_ROW_META
    mov [df_inp_ids],r12d
    mov rbp,[g_df_arena]
    add rbp,ARENA_ROW_META
    xor ecx,ecx
.init_b:
    cmp ecx,DF_BLOCK_SIZE
    jae .init_b_done
    test ecx,ecx
    jz .set_rm
    mov dword [df_inp_ids + rcx*4],MG_TOK_MASK
.set_rm:
    lea eax,[r13d + ecx]
    mov [rbp + rcx*8 + 0],eax
    mov [rbp + rcx*8 + 4],r14d
    inc ecx
    jmp .init_b
.init_b_done:
    mov edi,DF_BLOCK_SIZE
    mov esi,DF_N_LAYER
    call tp_ar_bases
    mov [dft_rowcalls],rax
    mov dword [dft_rank],0
.draft_rank:
    mov edi,[dft_rank]
    xor esi,esi
    call dft_switch
    mov r15,[g_df_act]

    ; 2. GPU raw Q4_K embedding (NO weightless RMSNorm!) -> ACT_DF_X

    mov rdi,[g_df_arena]
    add rdi,ARENA_TOK_IDS
    lea rsi,[df_inp_ids]
    mov ecx,DF_BLOCK_SIZE
    rep movsd
    DKA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    mov rax,[dft_tok_embd]
    mov [r9+0x08],rax
    mov rax,[g_df_arena]
    add rax,ARENA_TOK_IDS
    mov [r9+0x10],rax
    mov dword [r9+0x18],0       ; do_norm = 0 (raw!)
    mov dword [r9+0x1C],0
    DENQ dk_embed, (DF_BLOCK_SIZE * 256), 256, 26656

    ; 3. 5 DFlash-2 layers (all B = 16)
    xor ebx,ebx
    lea rbp,[g_df_layers]
.df_lp:
    cmp ebx,DF_N_LAYER
    jae .df_layers_done

    ; 3a. attn_norm (F32 only -> ACT_DF_NORM)
    DKA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[rbp + DFLayer.attn_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,DF_BLOCK_SIZE * 256
    DENQ dk_rmsnorm, eax, 256, 32

    ; 3b. attn_conv_proj (BF16 1664 x 6656) -> ACT_DF_DYN
    DKA r9
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x00],rax
    mov rax,[rbp + DFLayer.attn_conv_proj]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_CONV_PROJ_DIM
    mov dword [r9+0x1C],DF_BLOCK_SIZE
    mov eax,(DF_CONV_PROJ_DIM / 8) * ((DF_BLOCK_SIZE + 7) >> 3) * 32
    DENQ dk_bf16_mm, eax, 32, 0

    ; 3c. attn_conv side=0 + inline Q8_1 -> ACT_X_Q8
    DKA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.attn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0       ; side = 0
    mov dword [r9+0x34],DF_BLOCK_SIZE
    mov eax,DF_BLOCK_SIZE * 256 * 32
    DENQ dk_dyn_conv, eax, 32, 0

    ; 3d. Q (4096), K (1024), V (1024) via hardware WMMA
    lea rdi,[r15 + ACT_DF_Q]
    mov rsi,[rbp + DFLayer.attn_q]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,MG_Q_DIM
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dft_mm

    lea rdi,[r15 + ACT_DF_K]
    mov rsi,[rbp + DFLayer.attn_k]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dft_mm_nb     ; concurrent with Q_proj!

    lea rdi,[r15 + ACT_DF_V]
    mov rsi,[rbp + DFLayer.attn_v]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,DF_KV_DIM
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dft_mm_nb     ; concurrent with Q_proj & K_proj!

    ; 3e. QK-norm + RoPE in-place (mode = 1)
    DKA r9
    lea rax,[r15 + ACT_DF_Q]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_K]
    mov [r9+0x08],rax
    mov qword [r9+0x10],0
    mov qword [r9+0x18],0
    mov qword [r9+0x20],0
    mov rax,[rbp + DFLayer.attn_q_norm]
    mov [r9+0x28],rax
    mov rax,[rbp + DFLayer.attn_k_norm]
    mov [r9+0x30],rax
    lea rax,[r15 + ACT_ROPE_FREQ]
    mov [r9+0x38],rax
    mov rax,[g_df_arena]
    add rax,ARENA_ROW_META
    mov [r9+0x40],rax
    mov dword [r9+0x48],1       ; mode = 1 (draft)
    mov dword [r9+0x4C],0
    mov eax,DF_BLOCK_SIZE * 64 * 32
    DENQ dk_qk_rope, eax, 32, 0

    ; 3f. Non-causal SWA-2048 GQA (32 Q / 8 KV) + inline Q8_1 -> ACT_ATTN_Q8
    DKA r9
    lea rax,[r15 + ACT_ATTN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_Q]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_K]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_V]
    mov [r9+0x18],rax
    mov rax,[rbp + DFLayer.k_cache]
    mov [r9+0x20],rax
    mov rax,[rbp + DFLayer.v_cache]
    mov [r9+0x28],rax
    mov [r9+0x30],r13d          ; base_pos
    mov [r9+0x34],r14d          ; slot_id
    mov dword [r9+0x38],DF_BLOCK_SIZE
    mov dword [r9+0x3C],0
    mov eax,((DF_BLOCK_SIZE + 1) >> 1) * 8 * 256  ; 64 WGs x 8 waves (cooperative LDS GQA!)
    DENQ dk_gqa, eax, 256, 8192

    ; 3g. O_proj (6656 x 4096) -> ACT_SUB
    lea rdi,[r15 + ACT_SUB]
    mov rsi,[rbp + DFLayer.attn_o]
    lea rdx,[r15 + ACT_ATTN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,MG_Q_DIM
    mov r10d,DF_BLOCK_SIZE
    call dft_mm

    ; 3h. attn_conv side=1 + residual (ACT_DF_X += conv(ACT_SUB))
    DKA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_SUB]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.attn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1       ; side = 1
    mov dword [r9+0x34],DF_BLOCK_SIZE
    mov eax,DF_BLOCK_SIZE * 256 * 32
    DENQ dk_dyn_conv, eax, 32, 0

    ; 3i. ffn_norm (F32 -> ACT_DF_NORM)
    DKA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[rbp + DFLayer.ffn_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,DF_BLOCK_SIZE * 256
    DENQ dk_rmsnorm, eax, 256, 32

    ; 3j. ffn_conv_proj (BF16 1664 x 6656) -> ACT_DF_DYN
    DKA r9
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x00],rax
    mov rax,[rbp + DFLayer.ffn_conv_proj]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_CONV_PROJ_DIM
    mov dword [r9+0x1C],DF_BLOCK_SIZE
    mov eax,(DF_CONV_PROJ_DIM / 8) * ((DF_BLOCK_SIZE + 7) >> 3) * 32
    DENQ dk_bf16_mm, eax, 32, 0

    ; 3k. ffn_conv side=0 + inline Q8_1 -> ACT_X_Q8
    DKA r9
    mov qword [r9+0x00],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.ffn_conv_base]
    mov [r9+0x18],rax
    mov qword [r9+0x20],0
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x28],rax
    mov dword [r9+0x30],0
    mov dword [r9+0x34],DF_BLOCK_SIZE
    mov eax,DF_BLOCK_SIZE * 256 * 32
    DENQ dk_dyn_conv, eax, 32, 0

    ; 3l. FFN Gate+Up (39936 x 6656) -> ACT_FFN_GU
    lea rdi,[r15 + ACT_FFN_GU]
    mov rsi,[rbp + DFLayer.ffn_gu]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,TP_GU
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dft_mm

    ; 3m. SwiGLU + inline Q8_1 -> ACT_FFN_Q8
    DKA r9
    lea rax,[r15 + ACT_FFN_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_FFN_GU]
    mov [r9+0x08],rax
    mov eax,DF_BLOCK_SIZE * TP_FSB * 256
    DENQ dk_swiglu_tp, eax, 256, 0

    ; 3n. FFN Down (6656 x 19968) -> ACT_SUB
    lea rdi,[r15 + ACT_SUB]
    mov rsi,[rbp + DFLayer.ffn_down]
    lea rdx,[r15 + ACT_FFN_Q8]
    mov ecx,MG_D_MODEL
    mov r8d,TP_FL
    mov r10d,DF_BLOCK_SIZE
    call dft_mm

    ; 3n'. sum the ranks' down partials in place (sum-only all-reduce)
    DKA r9
    lea rax,[r15 + ACT_SUB]
    mov [r9+0x00],rax
    mov [r9+0x08],rax
    mov rcx,[g_ar_slots]
    mov [r9+0x10],rcx
    mov rax,[g_sh]
    lea rcx,[rax+SH_AR_STATUS]
    mov [r9+0x18],rcx
    mov dword [r9+0x20],MG_D_MODEL
    mov dword [r9+0x24],TP_N
    mov eax,[dft_rank]
    mov [r9+0x28],eax
    mov [r9+0x2C],ebx           ; call offset = drafter layer
    mov dword [r9+0x30],0
    mov eax,[g_ar_flags]
    mov [r9+0x34],eax
    xor eax,eax
    mov [r9+0x38],rax
    mov [r9+0x40],rax
    mov [r9+0x48],rax
    mov [r9+0x50],rax
    mov rax,[dft_rowcalls]
    mov [r9+0x58],rax
    mov dword [r9+0x60],DF_BLOCK_SIZE
    mov dword [r9+0x64],0
    mov qword [r9+0x68],0
    DENQ dk_ar, DF_BLOCK_SIZE * 832, 832, 26656

    ; 3o. ffn_conv side=1 + residual (ACT_DF_X += conv(ACT_SUB))
    DKA r9
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_SUB]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_DYN]
    mov [r9+0x10],rax
    mov rax,[rbp + DFLayer.ffn_conv_base]
    mov [r9+0x18],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x20],rax
    mov qword [r9+0x28],0
    mov dword [r9+0x30],1
    mov dword [r9+0x34],DF_BLOCK_SIZE
    mov eax,DF_BLOCK_SIZE * 256 * 32
    DENQ dk_dyn_conv, eax, 32, 0

    add rbp,DFLayer_size
    inc ebx
    jmp .df_lp

.df_layers_done:
    ; 4. Final output_norm -> BOTH Q8_1 (ACT_X_Q8) AND F32 (ACT_DF_NORM)
    DKA r9
    lea rax,[r15 + ACT_X_Q8]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_X]
    mov [r9+0x08],rax
    mov rax,[g_df_out_norm]
    mov [r9+0x10],rax
    mov dword [r9+0x18],F32_EPS_1E5
    mov dword [r9+0x1C],0
    lea rax,[r15 + ACT_DF_NORM]
    mov [r9+0x20],rax
    mov eax,DF_BLOCK_SIZE * 256
    DENQ dk_rmsnorm, eax, 256, 32

    ; 5. selector_hidden (BF16 256 x 6656) on rows 1..15 -> ARENA_DF_GATES (rank 0)
    cmp dword [dft_rank],0
    jne .no_sel
    DKA r9
    mov rax,[g_df_arena]
    add rax,ARENA_DF_GATES
    mov [r9+0x00],rax
    mov rax,[g_df_sel_hidden]
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_NORM + MG_D_MODEL * 4]
    mov [r9+0x10],rax
    mov dword [r9+0x18],DF_SEL_RANK
    mov dword [r9+0x1C],DF_N_DRAFT
    mov eax,(DF_SEL_RANK / 8) * ((DF_N_DRAFT + 7) >> 3) * 32
    DENQ dk_bf16_mm, eax, 32, 0
.no_sel:

    ; 6. Shared target LM head shard (this rank's vocab rows) -> ACT_DF_LOGITS
    lea rdi,[r15 + ACT_DF_LOGITS]
    mov rsi,[dft_output_w]
    lea rdx,[r15 + ACT_X_Q8]
    mov ecx,[dft_lm_rows]
    mov r8d,MG_D_MODEL
    mov r10d,DF_BLOCK_SIZE
    call dft_mm

    ; 7. Top-16 on draft rows 1..15 -> ARENA_DF_UNARY + ARENA_DF_CAND
    DKA r9
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x00],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x08],rax
    mov eax,[dft_lm_rows]
    lea rax,[r15 + ACT_DF_LOGITS + rax*4]
    mov [r9+0x10],rax
    mov eax,[dft_lm_rows]
    mov [r9+0x18],eax
    mov dword [r9+0x1C],0
    mov eax,DF_N_DRAFT * 64 * 256
    DENQ dk_topk_s1, eax, 256, 6144

    DKA r9
    mov eax,[dft_rank]
    shl eax,13
    mov rbx,[g_df_arena]
    lea rax,[rbx + DFT_TOPK + rax]
    mov [r9+0x00],rax
    add rax,0x1000
    mov [r9+0x08],rax
    lea rax,[r15 + ACT_DF_TOPK_PV]
    mov [r9+0x10],rax
    lea rax,[r15 + ACT_DF_TOPK_PI]
    mov [r9+0x18],rax
    mov eax,DF_N_DRAFT * 256
    DENQ dk_topk_s2, eax, 256, 10240

    inc dword [dft_rank]
    cmp dword [dft_rank],TP_N
    jb .draft_rank
    ; This kick is redundant: kfd_mgpu_sync_all kicks every queue itself. It
    ; does not start the ranks together either: kfd_mgpu_enqueue kicks a queue
    ; on its own as it fills (at 16 queued dispatches and at every multiple of
    ; 64), so a rank enqueued earlier can already be running; it then waits at
    ; its first all-reduce, within the kernel's timeout, for the peers
    ; enqueued after it.
    call kfd_mgpu_kick_all
    call kfd_mgpu_sync_all
    test rax,rax
    js dft_fatal
    mov rax,[g_sh]
    cmp dword [rax+SH_AR_STATUS],0
    jne dft_fatal
    call dft_merge_topk

    ; 8. CPU 15-step greedy selector walk (~6 us) -> df_draft_ids[0..14]
    mov edi,r12d
    mov rbx,[g_df_arena]
    lea rsi,[rbx + ARENA_DF_CAND]
    lea rdx,[rbx + ARENA_DF_UNARY]
    lea rcx,[rbx + ARENA_DF_GATES]
    lea r8,[df_draft_ids]
    call dflash_select_walk

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
