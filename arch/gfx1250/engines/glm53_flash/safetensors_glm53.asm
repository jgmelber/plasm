; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/glm53_flash/safetensors_glm53.asm
; Zero-libc x86-64 NASM 62-Shard Safetensors Loader for GLM-5.3-Flash
; Target: 2x gfx1250 DPX (EP2: GPU 0 owns experts 0..143, GPU 1 owns 144..287)
;
; Exports:
;   glm53_load_model(rdi=dir_path) -> rax (0 ok, <0 error)
;   glm53_get_layer(edi=gpu, esi=layer_idx) -> rax (&g_glm_layers[gpu][layer_idx])
;
; Exported Globals:
;   g_glm_layers[2][45]    Glm53Layer
;   g_glm_lm_head[2]       u64 (BF16 [154880, 4096])
;   g_glm_final_norm[2]    u64 (BF16 [4096])
;   g_glm_embed_host       u64 (host mmap ptr to BF16 [154880, 4096])
;   g_glm_vram_per_gpu[2]  u64
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "glm53_consts.inc"

extern kfd_mgpu_alloc_vram

%define SYS_open            2
%define SYS_fstat           5
%define MAP_PRIVATE         0x02
%define STAT_BUF_SIZE       144
%define STAT_ST_SIZE_OFF    48

%define EXP_W_BYTES         (2048 * 2048)           ; 4,194,304 B per expert weight
%define EXP_S_BYTES         (2048 * 128)            ; 262,144 B per expert scale (same for dn: 4096*64!)

global glm53_load_model
global glm53_get_layer
global g_glm_layers
global g_glm_lm_head
global g_glm_final_norm
global g_glm_embed_host
global g_glm_vram_per_gpu

section .rodata
s_model_pfx:        db '/model-',0
s_model_sfx:        db '-of-00062.safetensors',0
s_data_offsets:     db '"data_offsets"',0

n_embed:            db 'model.language_model.embed_tokens.weight',0
n_lm_head:          db 'lm_head.weight',0
n_final_norm:       db 'model.language_model.norm.weight',0
n_layers_pfx:       db 'model.language_model.layers.',0
n_experts_pfx:      db 'mlp.experts.',0

; Expert sub-suffixes (after "mlp.experts.<E>.")
ne_gw:              db 'gate_proj.weight',0
ne_gs:              db 'gate_proj.weight_scale',0
ne_uw:              db 'up_proj.weight',0
ne_us:              db 'up_proj.weight_scale',0
ne_dw:              db 'down_proj.weight',0
ne_ds:              db 'down_proj.weight_scale',0

; Per-layer suffix -> (Glm53Layer field offset, shard_mode: 0=repl, 1=row_split_2gpu)
%macro LMAP 3
    dq %1, %2, %3
%endmacro

ns_hc_afn:          db 'hc_attn_fn',0
ns_hc_abase:        db 'hc_attn_base',0
ns_hc_ascale:       db 'hc_attn_scale',0
ns_hc_ffn:          db 'hc_ffn_fn',0
ns_hc_fbase:        db 'hc_ffn_base',0
ns_hc_fscale:       db 'hc_ffn_scale',0
ns_in_norm:         db 'input_layernorm.weight',0
ns_post_norm:       db 'post_attention_layernorm.weight',0
; KDA
ns_kda_q:           db 'self_attn.q_proj.weight',0
ns_kda_k:           db 'self_attn.k_proj.weight',0
ns_kda_v:           db 'self_attn.v_proj.weight',0
ns_kda_o:           db 'self_attn.o_proj.weight',0
ns_kda_qc:          db 'self_attn.q_conv1d.weight',0
ns_kda_kc:          db 'self_attn.k_conv1d.weight',0
ns_kda_vc:          db 'self_attn.v_conv1d.weight',0
ns_kda_fa:          db 'self_attn.f_a_proj.weight',0
ns_kda_fb:          db 'self_attn.f_b_proj.weight',0
ns_kda_ga:          db 'self_attn.g_a_proj.weight',0
ns_kda_gb:          db 'self_attn.g_b_proj.weight',0
ns_kda_b:           db 'self_attn.b_proj.weight',0
ns_kda_alog:        db 'self_attn.A_log',0
ns_kda_dt:          db 'self_attn.dt_bias',0
ns_kda_onorm:       db 'self_attn.o_norm.weight',0
; MLA
ns_mla_qaw:         db 'self_attn.q_a_proj.weight',0
ns_mla_qas:         db 'self_attn.q_a_proj.weight_scale',0
ns_mla_qan:         db 'self_attn.q_a_layernorm.weight',0
ns_mla_qbw:         db 'self_attn.q_b_proj.weight',0
ns_mla_qbs:         db 'self_attn.q_b_proj.weight_scale',0
ns_mla_kvaw:        db 'self_attn.kv_a_proj_with_mqa.weight',0
ns_mla_kvas:        db 'self_attn.kv_a_proj_with_mqa.weight_scale',0
ns_mla_kvan:        db 'self_attn.kv_a_layernorm.weight',0
ns_mla_kvbw:        db 'self_attn.kv_b_proj.weight',0
ns_mla_os:          db 'self_attn.o_proj.weight_scale',0
; Dense MLP (L0..L2)
ns_dg_w:            db 'mlp.gate_proj.weight',0
ns_dg_s:            db 'mlp.gate_proj.weight_scale',0
ns_du_w:            db 'mlp.up_proj.weight',0
ns_du_s:            db 'mlp.up_proj.weight_scale',0
ns_dd_w:            db 'mlp.down_proj.weight',0
ns_dd_s:            db 'mlp.down_proj.weight_scale',0
; MoE Router & Shared Expert
ns_mg_w:            db 'mlp.gate.weight',0
ns_mg_b:            db 'mlp.gate.e_score_correction_bias',0
ns_sh_gw:           db 'mlp.shared_experts.gate_proj.weight',0
ns_sh_gs:           db 'mlp.shared_experts.gate_proj.weight_scale',0
ns_sh_uw:           db 'mlp.shared_experts.up_proj.weight',0
ns_sh_us:           db 'mlp.shared_experts.up_proj.weight_scale',0
ns_sh_dw:           db 'mlp.shared_experts.down_proj.weight',0
ns_sh_ds:           db 'mlp.shared_experts.down_proj.weight_scale',0

align 8
layer_suffix_table:
    LMAP ns_hc_afn,     Glm53Layer.hc_attn_fn,    0
    LMAP ns_hc_abase,   Glm53Layer.hc_attn_base,  0
    LMAP ns_hc_ascale,  Glm53Layer.hc_attn_scale, 0
    LMAP ns_hc_ffn,     Glm53Layer.hc_ffn_fn,     0
    LMAP ns_hc_fbase,   Glm53Layer.hc_ffn_base,   0
    LMAP ns_hc_fscale,  Glm53Layer.hc_ffn_scale,  0
    LMAP ns_in_norm,    Glm53Layer.in_norm,       0
    LMAP ns_post_norm,  Glm53Layer.post_norm,     0
    ; KDA TP2 row-sharded (32 heads/GPU)
    LMAP ns_kda_q,      Glm53Layer.kda_q_proj,    1
    LMAP ns_kda_k,      Glm53Layer.kda_k_proj,    1
    LMAP ns_kda_v,      Glm53Layer.kda_v_proj,    1
    LMAP ns_kda_qc,     Glm53Layer.kda_q_conv,    1
    LMAP ns_kda_kc,     Glm53Layer.kda_k_conv,    1
    LMAP ns_kda_vc,     Glm53Layer.kda_v_conv,    1
    LMAP ns_kda_fa,     Glm53Layer.kda_f_a,       0
    LMAP ns_kda_fb,     Glm53Layer.kda_f_b,       1
    LMAP ns_kda_ga,     Glm53Layer.kda_g_a,       0
    LMAP ns_kda_gb,     Glm53Layer.kda_g_b,       1
    LMAP ns_kda_b,      Glm53Layer.kda_b_proj,    1
    LMAP ns_kda_alog,   Glm53Layer.kda_a_log,     1
    LMAP ns_kda_dt,     Glm53Layer.kda_dt_bias,   1
    LMAP ns_kda_onorm,  Glm53Layer.kda_o_norm,    0
    ; MLA TP2 (q_b & kv_b row-sharded; q_a & kv_a replicated)
    LMAP ns_mla_qaw,    Glm53Layer.mla_qa_w,      0
    LMAP ns_mla_qas,    Glm53Layer.mla_qa_s,      0
    LMAP ns_mla_qan,    Glm53Layer.mla_qa_norm,   0
    LMAP ns_mla_qbw,    Glm53Layer.mla_qb_w,      1
    LMAP ns_mla_qbs,    Glm53Layer.mla_qb_s,      1
    LMAP ns_mla_kvaw,   Glm53Layer.mla_kva_w,     0
    LMAP ns_mla_kvas,   Glm53Layer.mla_kva_s,     0
    LMAP ns_mla_kvan,   Glm53Layer.mla_kva_norm,  0
    LMAP ns_mla_kvbw,   Glm53Layer.mla_kvb_w,     1
    ; Dense MLP TP2 (gate & up row-sharded; down handled as col-split below)
    LMAP ns_dg_w,       Glm53Layer.dense_g_w,     1
    LMAP ns_dg_s,       Glm53Layer.dense_g_s,     1
    LMAP ns_du_w,       Glm53Layer.dense_u_w,     1
    LMAP ns_du_s,       Glm53Layer.dense_u_s,     1
    ; MoE Router & Shared Expert (replicated)
    LMAP ns_mg_w,       Glm53Layer.moe_gate_w,    0
    LMAP ns_mg_b,       Glm53Layer.moe_gate_bias, 0
    LMAP ns_sh_gw,      Glm53Layer.sh_g_w,        0
    LMAP ns_sh_gs,      Glm53Layer.sh_g_s,        0
    LMAP ns_sh_uw,      Glm53Layer.sh_u_w,        0
    LMAP ns_sh_us,      Glm53Layer.sh_u_s,        0
    LMAP ns_sh_dw,      Glm53Layer.sh_d_w,        0
    LMAP ns_sh_ds,      Glm53Layer.sh_d_s,        0
    dq 0, 0, 0

msg_shard:          db '[GLM53] Loaded shard ',0
msg_of62:           db '/62',10,0
msg_open_err:       db '[GLM53] ERR: failed to open shard: ',0
msg_nl:             db 10,0

section .bss
alignb 64
g_glm_layers:       resb (GLM_EP_SIZE * GLM_N_LAYER * Glm53Layer_size)
alignb 8
g_glm_lm_head:      resq GLM_EP_SIZE
g_glm_final_norm:   resq GLM_EP_SIZE
g_glm_embed_host:   resq 1
g_glm_vram_per_gpu: resq GLM_EP_SIZE
g_embed_shard_keep: resq 1

alignb 16
g_path_buf:         resb 512
g_stat_buf:         resb STAT_BUF_SIZE
g_name_buf:         resb 256
g_num_buf:          resb 32

section .text

; --- Minimal helpers ---
write_str:
    push    rsi
    push    rdx
    mov     rsi, rdi
    xor     rdx, rdx
.l: cmp     byte [rsi + rdx], 0
    je      .d
    inc     rdx
    jmp     .l
.d: mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdx
    pop     rsi
    ret

write_u64:
    push    rbx
    push    rcx
    push    rdx
    lea     rbx, [g_num_buf + 31]
    mov     byte [rbx], 0
    mov     rax, rdi
    test    rax, rax
    jnz     .l
    dec     rbx
    mov     byte [rbx], '0'
    jmp     .p
.l: xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .l
.p: mov     rdi, rbx
    call    write_str
    pop     rdx
    pop     rcx
    pop     rbx
    ret

streq:
.l: mov     al, [rdi]
    mov     dl, [rsi]
    cmp     al, dl
    jne     .n
    test    al, al
    jz      .y
    inc     rdi
    inc     rsi
    jmp     .l
.y: mov     eax, 1
    ret
.n: xor     eax, eax
    ret

str_startswith:
.l: mov     al, [rsi]
    test    al, al
    jz      .y
    cmp     al, [rdi]
    jne     .n
    inc     rdi
    inc     rsi
    jmp     .l
.y: mov     rax, rdi
    ret
.n: xor     eax, eax
    ret

; parse_uint(rdi=ptr) -> rax=val, rdx=end_ptr
parse_uint:
    xor     eax, eax
    mov     rdx, rdi
.l: movzx   ecx, byte [rdx]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .d
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdx
    jmp     .l
.d: ret

; Fast SSE2 64B memcpy(rdi=dst, rsi=src, rdx=len)
fast_memcpy:
    mov     rcx, rdx
    shr     rcx, 6
    jz      .tail
.l64:
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    movdqu  xmm2, [rsi + 32]
    movdqu  xmm3, [rsi + 48]
    movdqu  [rdi],      xmm0
    movdqu  [rdi + 16], xmm1
    movdqu  [rdi + 32], xmm2
    movdqu  [rdi + 48], xmm3
    add     rsi, 64
    add     rdi, 64
    dec     rcx
    jnz     .l64
.tail:
    mov     rcx, rdx
    and     rcx, 63
    rep     movsb
    ret

; alloc_vram(edi=gpu, rsi=bytes) -> rax=va
alloc_vram_track:
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12, rsi
    add     rsi, 4095
    and     rsi, -4096
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail
    lea     rcx, [g_glm_vram_per_gpu]
    add     [rcx + rbx*8], r12
.fail:
    pop     r12
    pop     rbx
    ret

; replicate_tensor(rdi=src, rsi=len) -> rax=va_gpu0, rdx=va_gpu1
replicate_tensor:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    xor     edi, edi
    mov     rsi, r13
    call    alloc_vram_track
    test    rax, rax
    jz      .err
    mov     rbx, rax
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    fast_memcpy

    mov     edi, 1
    mov     rsi, r13
    call    alloc_vram_track
    test    rax, rax
    jz      .err
    mov     r14, rax
    mov     rdi, r14
    mov     rsi, r12
    mov     rdx, r13
    call    fast_memcpy

    mov     rax, rbx
    mov     rdx, r14
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    xor     eax, eax
    xor     edx, edx
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; split_row_2gpu(rdi=src, rsi=len) -> rax=va_gpu0, rdx=va_gpu1
; GPU 0 gets [0 .. len/2), GPU 1 gets [len/2 .. len)
split_row_2gpu:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    shr     r13, 1                                  ; half = len / 2

    xor     edi, edi
    mov     rsi, r13
    call    alloc_vram_track
    test    rax, rax
    jz      .err
    mov     rbx, rax
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    fast_memcpy

    mov     edi, 1
    mov     rsi, r13
    call    alloc_vram_track
    test    rax, rax
    jz      .err
    mov     r14, rax
    mov     rdi, r14
    lea     rsi, [r12 + r13]
    mov     rdx, r13
    call    fast_memcpy

    mov     rax, rbx
    mov     rdx, r14
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    xor     eax, eax
    xor     edx, edx
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; split_col_2gpu(rdi=src, rsi=rows, rdx=full_row_bytes) -> rax=va_gpu0, rdx=va_gpu1
; For each row r in 0..rows-1: GPU 0 gets [0..half_row), GPU 1 gets [half_row..full_row)
split_col_2gpu:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                                 ; [rsp]=va0, [rsp+8]=va1, [rsp+16]=half_row
    mov     r12, rdi                                ; src
    mov     r13, rsi                                ; rows
    mov     r14, rdx                                ; full_row_bytes
    mov     r15, rdx
    shr     r15, 1                                  ; half_row
    mov     [rsp + 16], r15

    mov     rax, r13
    imul    rax, r15                                ; total_half = rows * half_row
    mov     rbx, rax

    xor     edi, edi
    mov     rsi, rbx
    call    alloc_vram_track
    test    rax, rax
    jz      .err
    mov     [rsp], rax

    mov     edi, 1
    mov     rsi, rbx
    call    alloc_vram_track
    test    rax, rax
    jz      .err
    mov     [rsp + 8], rax

    ; Copy row-by-row to GPU 0 and GPU 1
    xor     rbx, rbx                                ; row idx r = 0
.rlp:
    cmp     rbx, r13
    jae     .done
    mov     rax, rbx
    imul    rax, r14
    lea     rsi, [r12 + rax]                        ; src + r * full_row_bytes
    mov     rax, rbx
    imul    rax, r15
    mov     rdi, [rsp]
    add     rdi, rax                                ; va0 + r * half_row
    mov     rdx, r15
    push    rsi
    call    fast_memcpy
    pop     rsi
    add     rsi, r15                                ; src + r * full_row_bytes + half_row
    mov     rax, rbx
    imul    rax, r15
    mov     rdi, [rsp + 8]
    add     rdi, rax                                ; va1 + r * half_row
    mov     rdx, r15
    call    fast_memcpy
    inc     rbx
    jmp     .rlp
.done:
    mov     rax, [rsp]
    mov     rdx, [rsp + 8]
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.err:
    xor     eax, eax
    xor     edx, edx
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; glm53_get_layer(edi=gpu, esi=layer_idx) -> rax
glm53_get_layer:
    imul    edi, edi, GLM_N_LAYER
    add     edi, esi
    movsxd  rax, edi
    shl     rax, 9                                  ; * 512 (Glm53Layer_size)
    lea     rcx, [g_glm_layers]
    add     rax, rcx
    ret

; Pre-allocate EP2 expert slabs (144 experts/GPU) + KDA/MLA states for layers 0..44
prealloc_layers:
    push    rbx
    push    r12
    push    r13
    xor     r12d, r12d                              ; gpu = 0..1
.gpu_lp:
    xor     r13d, r13d                              ; il = 0..44
.lay_lp:
    mov     edi, r12d
    mov     esi, r13d
    call    glm53_get_layer
    mov     rbx, rax

    ; is_dense = (il < 3), is_mla = ((il & 3) == 3)
    xor     eax, eax
    cmp     r13d, 3
    setb    al
    mov     [rbx + Glm53Layer.is_dense], eax

    mov     eax, r13d
    and     eax, 3
    cmp     eax, 3
    sete    al
    movzx   eax, al
    mov     [rbx + Glm53Layer.is_mla], eax

    test    eax, eax
    jnz     .alloc_mla

    ; KDA TP2 states: conv (3 x 4096*4*4 = 65536 B) + state (32*128*128*4 = 2097152 B)
    mov     edi, r12d
    mov     rsi, 65536
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.kda_conv_q_st], rax
    mov     edi, r12d
    mov     rsi, 65536
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.kda_conv_k_st], rax
    mov     edi, r12d
    mov     rsi, 65536
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.kda_conv_v_st], rax
    mov     edi, r12d
    mov     rsi, 2097152
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.kda_state], rax
    jmp     .alloc_moe

.alloc_mla:
    ; MLA KV cache: GLM_MAX_SEQ * 512 * 4 = 4,194,304 B
    mov     edi, r12d
    mov     rsi, (GLM_MAX_SEQ * 512 * 4)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.mla_kv_cache], rax

.alloc_moe:
    cmp     dword [rbx + Glm53Layer.is_dense], 0
    jne     .next_lay
    ; 6 contiguous expert slabs for 144 local experts
    mov     edi, r12d
    mov     rsi, (GLM_EXPERTS_PER_GPU * EXP_W_BYTES)
    call    alloc_vram_track
    test    rax, rax
    jz      .fail
    mov     [rbx + Glm53Layer.exp_g_w], rax

    mov     edi, r12d
    mov     rsi, (GLM_EXPERTS_PER_GPU * EXP_S_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_g_s], rax

    mov     edi, r12d
    mov     rsi, (GLM_EXPERTS_PER_GPU * EXP_W_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_u_w], rax

    mov     edi, r12d
    mov     rsi, (GLM_EXPERTS_PER_GPU * EXP_S_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_u_s], rax

    mov     edi, r12d
    mov     rsi, (GLM_EXPERTS_PER_GPU * EXP_W_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_d_w], rax

    mov     edi, r12d
    mov     rsi, (GLM_EXPERTS_PER_GPU * EXP_S_BYTES)
    call    alloc_vram_track
    mov     [rbx + Glm53Layer.exp_d_s], rax

.next_lay:
    inc     r13d
    cmp     r13d, GLM_N_LAYER
    jl      .lay_lp
    inc     r12d
    cmp     r12d, GLM_EP_SIZE
    jl      .gpu_lp
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret
.fail:
    mov     rax, -10
    pop     r13
    pop     r12
    pop     rbx
    ret

; Build path: "<dir>/model-000XX-of-00062.safetensors" into g_path_buf
build_shard_path:
    push    rbx
    lea     rbx, [g_path_buf]
.c1:
    mov     al, [rdi]
    test    al, al
    jz      .c2
    mov     [rbx], al
    inc     rdi
    inc     rbx
    jmp     .c1
.c2:
    lea     rdi, [s_model_pfx]
.c3:
    mov     al, [rdi]
    test    al, al
    jz      .c4
    mov     [rbx], al
    inc     rdi
    inc     rbx
    jmp     .c3
.c4:
    ; 5-digit shard index in esi (1..62)
    mov     byte [rbx],     '0'
    mov     byte [rbx + 1], '0'
    mov     byte [rbx + 2], '0'
    mov     eax, esi
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    add     dl, '0'
    mov     [rbx + 3], al
    mov     [rbx + 4], dl
    add     rbx, 5
    lea     rdi, [s_model_sfx]
.c5:
    mov     al, [rdi]
    mov     [rbx], al
    test    al, al
    jz      .done
    inc     rdi
    inc     rbx
    jmp     .c5
.done:
    pop     rbx
    ret

; Handle one tensor(rdi=name, rsi=data_ptr, rdx=byte_len) -> eax (1 if embed shard must stay mmap'd)
handle_tensor:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                                ; name
    mov     r13, rsi                                ; data_ptr
    mov     r14, rdx                                ; byte_len

    ; Global tensors
    lea     rsi, [n_embed]
    call    streq
    test    eax, eax
    jz      .chk_lm
    mov     [g_glm_embed_host], r13
    mov     eax, 1                                  ; keep this shard mmap'd!
    jmp     .ret

.chk_lm:
    mov     rdi, r12
    lea     rsi, [n_lm_head]
    call    streq
    test    eax, eax
    jz      .chk_fn
    mov     rdi, r13
    mov     rsi, r14
    call    replicate_tensor
    mov     [g_glm_lm_head], rax
    mov     [g_glm_lm_head + 8], rdx
    xor     eax, eax
    jmp     .ret

.chk_fn:
    mov     rdi, r12
    lea     rsi, [n_final_norm]
    call    streq
    test    eax, eax
    jz      .chk_lay
    mov     rdi, r13
    mov     rsi, r14
    call    replicate_tensor
    mov     [g_glm_final_norm], rax
    mov     [g_glm_final_norm + 8], rdx
    xor     eax, eax
    jmp     .ret

.chk_lay:
    mov     rdi, r12
    lea     rsi, [n_layers_pfx]
    call    str_startswith
    test    rax, rax
    jz      .skip
    mov     rdi, rax
    call    parse_uint                              ; rax = il, rdx = after digits
    cmp     rax, GLM_N_LAYER
    jae     .skip                                   ; skip layer 45 MTP!
    cmp     byte [rdx], '.'
    jne     .skip
    mov     r15, rax                                ; r15 = layer idx (0..44)
    lea     rbx, [rdx + 1]                          ; rbx = suffix after "layers.<il>."

    ; Check if routed expert: "mlp.experts.<E>.<sub_sfx>"
    mov     rdi, rbx
    lea     rsi, [n_experts_pfx]
    call    str_startswith
    test    rax, rax
    jz      .not_exp
    mov     rdi, rax
    call    parse_uint                              ; rax = expert E (0..287)
    cmp     rax, GLM_N_EXPERT
    jae     .skip
    cmp     byte [rdx], '.'
    jne     .skip
    push    rax                                     ; save E
    lea     rbx, [rdx + 1]                          ; sub-suffix

    ; Determine field offset & per-expert stride
    mov     rdi, rbx
    lea     rsi, [ne_gw]
    call    streq
    test    eax, eax
    jnz     .egw
    mov     rdi, rbx
    lea     rsi, [ne_gs]
    call    streq
    test    eax, eax
    jnz     .egs
    mov     rdi, rbx
    lea     rsi, [ne_uw]
    call    streq
    test    eax, eax
    jnz     .euw
    mov     rdi, rbx
    lea     rsi, [ne_us]
    call    streq
    test    eax, eax
    jnz     .eus
    mov     rdi, rbx
    lea     rsi, [ne_dw]
    call    streq
    test    eax, eax
    jnz     .edw
    mov     rdi, rbx
    lea     rsi, [ne_ds]
    call    streq
    test    eax, eax
    jnz     .eds
    pop     rax
    jmp     .skip

.egw: mov   rcx, Glm53Layer.exp_g_w
      mov   r8,  EXP_W_BYTES
      jmp   .copy_exp
.egs: mov   rcx, Glm53Layer.exp_g_s
      mov   r8,  EXP_S_BYTES
      jmp   .copy_exp
.euw: mov   rcx, Glm53Layer.exp_u_w
      mov   r8,  EXP_W_BYTES
      jmp   .copy_exp
.eus: mov   rcx, Glm53Layer.exp_u_s
      mov   r8,  EXP_S_BYTES
      jmp   .copy_exp
.edw: mov   rcx, Glm53Layer.exp_d_w
      mov   r8,  EXP_W_BYTES
      jmp   .copy_exp
.eds: mov   rcx, Glm53Layer.exp_d_s
      mov   r8,  EXP_S_BYTES

.copy_exp:
    pop     rax                                     ; rax = E (0..287)
    xor     edi, edi                                ; gpu = 0
    cmp     rax, GLM_EXPERTS_PER_GPU
    jb      .ep_ok
    mov     edi, 1                                  ; gpu = 1
    sub     rax, GLM_EXPERTS_PER_GPU                ; local_e = E - 144
.ep_ok:
    push    rax
    push    rcx
    push    r8
    mov     esi, r15d
    call    glm53_get_layer
    pop     r8
    pop     rcx
    pop     r9                                      ; local_e
    mov     rdi, [rax + rcx]                        ; slab base
    imul    r9, r8
    add     rdi, r9
    mov     rsi, r13
    mov     rdx, r14
    call    fast_memcpy
    xor     eax, eax
    jmp     .ret

.not_exp:
    ; Column-sharded TP2 tensors:
    ;   1. self_attn.o_proj.weight -> kda_o_proj [4096, 8192 BF16] or mla_o_w [4096, 16384 FP8]
    ;      (both have rows=4096, full_row_bytes=16384!)
    mov     rdi, rbx
    lea     rsi, [ns_kda_o]
    call    streq
    test    eax, eax
    jz      .chk_mla_os
    mov     eax, r15d
    and     eax, 3
    cmp     eax, 3
    je      .is_mla_o
    mov     rbx, Glm53Layer.kda_o_proj
    jmp     .do_col_4096_16k
.is_mla_o:
    mov     rbx, Glm53Layer.mla_o_w
.do_col_4096_16k:
    mov     rdi, r13
    mov     rsi, 4096
    mov     rdx, 16384
    call    split_col_2gpu
    jmp     .store_2gpu

.chk_mla_os:
    ;   2. self_attn.o_proj.weight_scale -> mla_o_s [32, 128 F32] (rows=32, row_bytes=512)
    mov     rdi, rbx
    lea     rsi, [ns_mla_os]
    call    streq
    test    eax, eax
    jz      .chk_dd_w
    mov     rbx, Glm53Layer.mla_o_s
    mov     rdi, r13
    mov     rsi, 32
    mov     rdx, 512
    call    split_col_2gpu
    jmp     .store_2gpu

.chk_dd_w:
    ;   3. mlp.down_proj.weight -> dense_d_w [4096, 12288 FP8] (rows=4096, row_bytes=12288)
    mov     rdi, rbx
    lea     rsi, [ns_dd_w]
    call    streq
    test    eax, eax
    jz      .chk_dd_s
    mov     rbx, Glm53Layer.dense_d_w
    mov     rdi, r13
    mov     rsi, 4096
    mov     rdx, 12288
    call    split_col_2gpu
    jmp     .store_2gpu

.chk_dd_s:
    ;   4. mlp.down_proj.weight_scale -> dense_d_s [32, 96 F32] (rows=32, row_bytes=384)
    mov     rdi, rbx
    lea     rsi, [ns_dd_s]
    call    streq
    test    eax, eax
    jz      .tbl_scan
    mov     rbx, Glm53Layer.dense_d_s
    mov     rdi, r13
    mov     rsi, 32
    mov     rdx, 384
    call    split_col_2gpu
    jmp     .store_2gpu

.tbl_scan:
    lea     r8, [layer_suffix_table]
.tlp:
    mov     rsi, [r8]
    test    rsi, rsi
    jz      .skip
    mov     rdi, rbx
    push    r8
    call    streq
    pop     r8
    test    eax, eax
    jnz     .found
    add     r8, 24
    jmp     .tlp
.found:
    mov     rbx, [r8 + 8]                           ; field offset in Glm53Layer
    mov     rax, [r8 + 16]                          ; shard mode (0=repl, 1=row_split)
    mov     rdi, r13
    mov     rsi, r14
    test    rax, rax
    jnz     .do_row_split
    call    replicate_tensor
    jmp     .store_2gpu
.do_row_split:
    call    split_row_2gpu

.store_2gpu:
    push    rdx
    push    rax
    xor     edi, edi
    mov     esi, r15d
    call    glm53_get_layer
    pop     rcx
    mov     [rax + rbx], rcx                        ; GPU 0
    mov     edi, 1
    mov     esi, r15d
    call    glm53_get_layer
    pop     rcx
    mov     [rax + rbx], rcx                        ; GPU 1

.skip:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Load one safetensors shard (rdi=path) -> rax (0 ok, <0 err)
load_one_shard:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32                                 ; [rsp]=fd, [rsp+8]=mmap_base, [rsp+16]=file_sz, [rsp+24]=keep

    mov     eax, SYS_open
    xor     esi, esi                                ; O_RDONLY
    xor     edx, edx
    syscall
    test    rax, rax
    js      .open_err
    mov     [rsp], rax

    ; fstat
    mov     edi, eax
    lea     rsi, [g_stat_buf]
    mov     eax, SYS_fstat
    syscall
    mov     r12, [g_stat_buf + STAT_ST_SIZE_OFF]
    mov     [rsp + 16], r12

    ; mmap(0, size, PROT_READ, MAP_PRIVATE, fd, 0)
    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, r12
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    mov     r8, [rsp]
    xor     r9d, r9d
    syscall
    cmp     rax, -4096
    ja      .mmap_err
    mov     [rsp + 8], rax
    mov     qword [rsp + 24], 0

    ; Header JSON starts at base + 8, length = *(u64*)base, data starts at base + 8 + hdr_len
    mov     r13, [rax]                              ; hdr_len
    lea     r14, [rax + 8]                          ; cursor in JSON
    lea     r15, [r14 + r13]                        ; json_end == data_base!

    ; Scan JSON top-level keys: find '"', read key into g_name_buf, find '"data_offsets"'
.scan:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    inc     r14
    cmp     al, '"'
    jne     .scan

    ; Copy key name until '"'
    lea     rbx, [g_name_buf]
    xor     ecx, ecx
.kcpy:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    inc     r14
    cmp     al, '"'
    je      .kend
    cmp     ecx, 250
    jae     .kcpy
    mov     [rbx + rcx], al
    inc     ecx
    jmp     .kcpy
.kend:
    mov     byte [rbx + rcx], 0

    ; Skip whitespace + ':' + whitespace; only top-level tensor entries have '{'
.ws1:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    cmp     al, ' '
    je      .ws1n
    cmp     al, ':'
    je      .ws1n
    cmp     al, 10
    je      .ws1n
    cmp     al, 13
    je      .ws1n
    cmp     al, 9
    je      .ws1n
    jmp     .chk_obj
.ws1n:
    inc     r14
    jmp     .ws1

.chk_obj:
    cmp     al, '{'
    jne     .scan
    ; Check if "__metadata__" -> skip until matching '}'
    cmp     byte [g_name_buf], '_'
    jne     .find_off
    cmp     byte [g_name_buf + 1], '_'
    jne     .find_off
    ; Skip balanced braces
    xor     ecx, ecx
.sk_meta:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    inc     r14
    cmp     al, '{'
    jne     .sm1
    inc     ecx
    jmp     .sk_meta
.sm1:
    cmp     al, '}'
    jne     .sk_meta
    dec     ecx
    jnz     .sk_meta
    jmp     .scan

.find_off:
    ; Search for "data_offsets" inside this tensor's {...}
.fo_lp:
    cmp     r14, r15
    jae     .done_scan
    mov     al, [r14]
    cmp     al, '}'
    je      .after_obj
    cmp     al, '"'
    jne     .fo_next
    mov     rdi, r14
    lea     rsi, [s_data_offsets]
    call    str_startswith
    test    rax, rax
    jnz     .parse_offs
.fo_next:
    inc     r14
    jmp     .fo_lp

.parse_offs:
    mov     r14, rax
    ; Find '['
.fbr:
    cmp     r14, r15
    jae     .done_scan
    cmp     byte [r14], '['
    je      .got_br
    inc     r14
    jmp     .fbr
.got_br:
    inc     r14
.sp1:
    cmp     byte [r14], ' '
    jne     .p1
    inc     r14
    jmp     .sp1
.p1:
    mov     rdi, r14
    call    parse_uint                              ; rax = start_off
    push    rax
    mov     r14, rdx
.fcm:
    cmp     byte [r14], ','
    je      .got_cm
    inc     r14
    jmp     .fcm
.got_cm:
    inc     r14
.sp2:
    cmp     byte [r14], ' '
    jne     .p2
    inc     r14
    jmp     .sp2
.p2:
    mov     rdi, r14
    call    parse_uint                              ; rax = end_off
    mov     r14, rdx
    pop     rcx                                     ; rcx = start_off
    sub     rax, rcx                                ; rax = byte_len

    ; Dispatch tensor!
    lea     rdi, [g_name_buf]
    lea     rsi, [r15 + rcx]                        ; data_base + start_off
    mov     rdx, rax
    call    handle_tensor
    test    eax, eax
    jz      .skip_to_rb
    mov     qword [rsp + 24], 1                     ; keep mmap alive for embed_tokens!

.skip_to_rb:
    cmp     r14, r15
    jae     .done_scan
    cmp     byte [r14], '}'
    je      .after_obj
    inc     r14
    jmp     .skip_to_rb
.after_obj:
    inc     r14
    jmp     .scan

.done_scan:
    ; Close fd; munmap unless keep==1
    mov     eax, SYS_close
    mov     rdi, [rsp]
    syscall
    cmp     qword [rsp + 24], 0
    jne     .keep_it
    mov     eax, SYS_munmap
    mov     rdi, [rsp + 8]
    mov     rsi, [rsp + 16]
    syscall
.keep_it:
    xor     eax, eax
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.open_err:
    lea     rdi, [msg_open_err]
    call    write_str
    lea     rdi, [g_path_buf]
    call    write_str
    lea     rdi, [msg_nl]
    call    write_str
    mov     rax, -2
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

.mmap_err:
    mov     eax, SYS_close
    mov     rdi, [rsp]
    syscall
    mov     rax, -3
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; glm53_load_model(rdi=dir_path) -> rax (0 ok, <0 err)
glm53_load_model:
    push    rbx
    push    r12
    mov     r12, rdi

    call    prealloc_layers
    test    rax, rax
    js      .err

    mov     ebx, 1                                  ; shard 1..62
.sh_lp:
    mov     rdi, r12
    mov     esi, ebx
    call    build_shard_path
    lea     rdi, [g_path_buf]
    call    load_one_shard
    test    rax, rax
    js      .err

    ; Progress every 10 shards and on shard 62
    cmp     ebx, 62
    je      .pr
    mov     eax, ebx
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    test    edx, edx
    jnz     .nx
.pr:
    lea     rdi, [msg_shard]
    call    write_str
    mov     edi, ebx
    call    write_u64
    lea     rdi, [msg_of62]
    call    write_str
.nx:
    inc     ebx
    cmp     ebx, 62
    jle     .sh_lp

    xor     eax, eax
.err:
    pop     r12
    pop     rbx
    ret
