; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/glm53_744b/safetensors_glm53.asm
; Zero-libc x86-64 NASM 141-Shard Safetensors Loader for GLM-5.3 744B
; Target: 8x gfx1250 DPX TP8 / EP8
;
; Exports:
;   glm_load_model(rdi=dir_path) -> rax (0 ok, <0 err)
;   glm_get_layer(edi=gpu, esi=layer_idx) -> rax (&g_glm_layers[gpu][layer_idx])
;
; Exported Globals:
;   g_glm_layers[8][78]      GlmLayer
;   g_glm_embed_w[8]         u64 (BF16 [154880, 6144] replicated)
;   g_glm_final_norm[8]      u64 (BF16 [6144] replicated)
;   g_glm_lm_head[8]         u64 (BF16 [19360, 6144] TP8 row-sharded)
;   g_glm_vram_per_gpu[8]    u64
; ============================================================================
bits 64
default rel

%include "kfd_consts.inc"
%include "glm53_consts.inc"

extern kfd_mgpu_alloc_vram

%define SYS_fstat           5
%define MAP_PRIVATE         0x02
%define STAT_BUF_SIZE       144
%define STAT_ST_SIZE_OFF    48
%define GLM_N_SHARDS        141

; Tensor classification IDs
%define GK_SKIP             0
%define GK_EMBED            1
%define GK_FINAL_NORM       2
%define GK_LM_HEAD          3

; Replicated layer tensors (field_off in GlmLayer)
%define GK_REP_START        10
%define GK_INPUT_NORM       10
%define GK_POST_ATTN_NORM   11
%define GK_Q_A_NORM         12
%define GK_KV_A_NORM        13
%define GK_Q_A_W            14
%define GK_Q_A_S            15
%define GK_KV_A_W           16
%define GK_KV_A_S           17
%define GK_GATE_W           18
%define GK_GATE_BIAS        19

; TP8 row-sharded layer tensors
%define GK_ROW_START        30
%define GK_Q_B_W            30
%define GK_Q_B_S            31
%define GK_KV_B_W           32
%define GK_KV_B_S           33
%define GK_MLP_GATE_W       34
%define GK_MLP_GATE_S       35
%define GK_MLP_UP_W         36
%define GK_MLP_UP_S         37

; TP8 col-sharded layer tensors
%define GK_COL_START        50
%define GK_O_W              50
%define GK_O_S              51
%define GK_DENSE_DN_W       52
%define GK_DENSE_DN_S       53
%define GK_SH_DN_W          54
%define GK_SH_DN_S          55

; EP8 routed expert tensors
%define GK_EXP_START        70
%define GK_EXP_GATE_W       70
%define GK_EXP_GATE_S       71
%define GK_EXP_UP_W         72
%define GK_EXP_UP_S         73
%define GK_EXP_DN_W         74
%define GK_EXP_DN_S         75

global glm_load_model
global glm_get_layer
global g_glm_layers
global g_glm_embed_w
global g_glm_final_norm
global g_glm_lm_head
global g_glm_vram_per_gpu

section .rodata
s_model_pfx:        db '/model-',0
s_model_sfx:        db '-of-00141.safetensors',0
s_data_offsets:     db '"data_offsets"',0

n_embed:            db 'model.embed_tokens.weight',0
n_final_norm:       db 'model.norm.weight',0
n_lm_head:          db 'lm_head.weight',0
n_layers_pfx:       db 'model.layers.',0
n_experts_pfx:      db 'mlp.experts.',0

; Layer suffixes
n_input_norm:       db 'input_layernorm.weight',0
n_post_attn_norm:   db 'post_attention_layernorm.weight',0
n_q_a_norm:         db 'self_attn.q_a_layernorm.weight',0
n_kv_a_norm:        db 'self_attn.kv_a_layernorm.weight',0
n_q_a_w:            db 'self_attn.q_a_proj.weight',0
n_q_a_s:            db 'self_attn.q_a_proj.weight_scale',0
n_q_b_w:            db 'self_attn.q_b_proj.weight',0
n_q_b_s:            db 'self_attn.q_b_proj.weight_scale',0
n_kv_a_w:           db 'self_attn.kv_a_proj_with_mqa.weight',0
n_kv_a_s:           db 'self_attn.kv_a_proj_with_mqa.weight_scale',0
n_kv_b_w:           db 'self_attn.kv_b_proj.weight',0
n_kv_b_s:           db 'self_attn.kv_b_proj.weight_scale',0
n_o_w:              db 'self_attn.o_proj.weight',0
n_o_s:              db 'self_attn.o_proj.weight_scale',0

n_dense_gate_w:     db 'mlp.gate_proj.weight',0
n_dense_gate_s:     db 'mlp.gate_proj.weight_scale',0
n_dense_up_w:       db 'mlp.up_proj.weight',0
n_dense_up_s:       db 'mlp.up_proj.weight_scale',0
n_dense_dn_w:       db 'mlp.down_proj.weight',0
n_dense_dn_s:       db 'mlp.down_proj.weight_scale',0

n_sh_gate_w:        db 'mlp.shared_experts.gate_proj.weight',0
n_sh_gate_s:        db 'mlp.shared_experts.gate_proj.weight_scale',0
n_sh_up_w:          db 'mlp.shared_experts.up_proj.weight',0
n_sh_up_s:          db 'mlp.shared_experts.up_proj.weight_scale',0
n_sh_dn_w:          db 'mlp.shared_experts.down_proj.weight',0
n_sh_dn_s:          db 'mlp.shared_experts.down_proj.weight_scale',0

n_gate_w:           db 'mlp.gate.weight',0
n_gate_bias:        db 'mlp.gate.e_score_correction_bias',0

; Expert suffixes (after "mlp.experts.<E>.")
n_eg_w:             db 'gate_proj.weight',0
n_eg_s:             db 'gate_proj.weight_scale',0
n_eu_w:             db 'up_proj.weight',0
n_eu_s:             db 'up_proj.weight_scale',0
n_ed_w:             db 'down_proj.weight',0
n_ed_s:             db 'down_proj.weight_scale',0

msg_shard:          db '[GLM53] Loaded shard ',0
msg_of141:          db '/141',10,0
msg_open_err:       db '[GLM53] ERR: failed to open shard: ',0
msg_nl:             db 10,0

section .bss
alignb 64
g_glm_layers:       resb (GLM_TP_SIZE * GLM_N_LAYER * GlmLayer_size)
alignb 8
g_glm_embed_w:      resq GLM_TP_SIZE
g_glm_final_norm:   resq GLM_TP_SIZE
g_glm_lm_head:      resq GLM_TP_SIZE
g_glm_vram_per_gpu: resq GLM_TP_SIZE

g_path_buf:         resb 512
g_name_buf:         resb 256
g_stat_buf:         resb STAT_BUF_SIZE
g_num_buf:          resb 32

section .text

st_puts:
    push    rsi
    push    rdx
    mov     rsi, rdi
    xor     rdx, rdx
.lp:
    cmp     byte [rsi + rdx], 0
    je      .wr
    inc     rdx
    jmp     .lp
.wr:
    mov     eax, SYS_write
    mov     edi, 1
    syscall
    pop     rdx
    pop     rsi
    ret

st_put_u64:
    push    rbx
    push    rcx
    push    rdx
    lea     rbx, [g_num_buf + 31]
    mov     byte [rbx], 0
    mov     rax, rdi
    test    rax, rax
    jnz     .lp
    dec     rbx
    mov     byte [rbx], '0'
    jmp     .pr
.lp:
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     dl, '0'
    dec     rbx
    mov     [rbx], dl
    test    rax, rax
    jnz     .lp
.pr:
    mov     rdi, rbx
    call    st_puts
    pop     rdx
    pop     rcx
    pop     rbx
    ret

streq:
.lp:
    mov     al, [rdi]
    mov     dl, [rsi]
    cmp     al, dl
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

str_startswith:
.lp:
    mov     dl, [rsi]
    test    dl, dl
    jz      .ok
    cmp     [rdi], dl
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.ok:
    mov     rax, rdi
    ret
.no:
    xor     eax, eax
    ret

; 64-byte unrolled SSE2 copy
memcpy_fast:
    push    rcx
    mov     rcx, rdx
    shr     rcx, 6
    jz      .tail
.lp64:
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
    jnz     .lp64
.tail:
    mov     rcx, rdx
    and     rcx, 63
    rep     movsb
    pop     rcx
    ret

glm_get_layer:
    ; edi = gpu (0..7), esi = layer (0..77)
    mov     eax, edi
    imul    eax, GLM_N_LAYER
    add     eax, esi
    imul    eax, GlmLayer_size
    lea     rcx, [g_glm_layers]
    add     rax, rcx
    ret

; alloc_vram_tracked(edi=gpu, rsi=bytes) -> rax (VA)
alloc_vram_tracked:
    push    rbx
    push    r12
    mov     ebx, edi
    mov     r12, rsi
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    lea     rcx, [g_glm_vram_per_gpu]
    add     [rcx + rbx*8], r12
    pop     r12
    pop     rbx
    ret

; load_replicated_field(rdi=src, rsi=bytes, edx=layer, ecx=field_off)
load_replicated_field:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx
    mov     r15d, ecx
    xor     ebx, ebx
.lp:
    mov     edi, ebx
    mov     rsi, r13
    call    alloc_vram_tracked
    push    rax
    mov     edi, ebx
    mov     esi, r14d
    call    glm_get_layer
    pop     rcx
    mov     [rax + r15], rcx
    mov     rdi, rcx
    mov     rsi, r12
    mov     rdx, r13
    call    memcpy_fast
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .lp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; load_row_sharded_field(rdi=src, rsi=total_bytes, edx=layer, ecx=field_off)
load_row_sharded_field:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    shr     r13, 3                          ; total_bytes / 8
    mov     r14d, edx
    mov     r15d, ecx
    xor     ebx, ebx
.lp:
    mov     edi, ebx
    mov     rsi, r13
    call    alloc_vram_tracked
    push    rax
    mov     edi, ebx
    mov     esi, r14d
    call    glm_get_layer
    pop     rcx
    mov     [rax + r15], rcx
    mov     rdi, rcx
    mov     rax, rbx
    imul    rax, r13
    lea     rsi, [r12 + rax]
    mov     rdx, r13
    call    memcpy_fast
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .lp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; load_col_sharded_field(rdi=src, esi=n_rows, edx=row_stride, ecx=layer, r8d=field_off)
; Each GPU gets chunk = row_stride / 8 bytes per row, for n_rows rows.
load_col_sharded_field:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     [rsp + 0], rdi                  ; src
    mov     [rsp + 8], rsi                  ; n_rows
    mov     [rsp + 16], rdx                 ; row_stride
    mov     r14d, ecx                       ; layer
    mov     r15d, r8d                       ; field_off
    mov     r13, rdx
    shr     r13, 3                          ; chunk = row_stride / 8

    xor     ebx, ebx
.gpu_lp:
    mov     rax, [rsp + 8]
    imul    rax, r13                        ; shard_bytes = n_rows * chunk
    mov     edi, ebx
    mov     rsi, rax
    call    alloc_vram_tracked
    mov     r12, rax                        ; dst_base
    mov     edi, ebx
    mov     esi, r14d
    call    glm_get_layer
    mov     [rax + r15], r12

    ; Copy n_rows chunks
    mov     rbp, [rsp + 8]                  ; row counter
    mov     rsi, [rsp + 0]
    mov     rax, rbx
    imul    rax, r13
    add     rsi, rax                        ; src + gpu * chunk
    mov     rdi, r12
.row_lp:
    push    rdi
    push    rsi
    mov     rdx, r13
    call    memcpy_fast
    pop     rsi
    pop     rdi
    add     rsi, [rsp + 16]                 ; + row_stride
    add     rdi, r13                        ; + chunk
    dec     rbp
    jnz     .row_lp

    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .gpu_lp

    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; load_ep8_expert_slice(rdi=src, rsi=exp_bytes, edx=layer, ecx=expert_id, r8d=field_off)
load_ep8_expert_slice:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; src
    mov     r13, rsi                        ; exp_bytes (0x600000 or 0x060000)
    mov     r14d, edx                       ; layer
    mov     r15d, r8d                       ; field_off
    mov     ebx, ecx
    shr     ebx, 5                          ; gpu = expert_id / 32 (0..7)
    and     ecx, 31                         ; local_e = expert_id & 31
    push    rcx

    mov     edi, ebx
    mov     esi, r14d
    call    glm_get_layer
    mov     rcx, [rax + r15]
    test    rcx, rcx
    jnz     .has_buf

    ; Lazy-allocate contiguous [32, exp_bytes] on this GPU
    push    rax
    mov     edi, ebx
    mov     rsi, r13
    shl     rsi, 5                          ; * 32
    call    alloc_vram_tracked
    mov     rcx, rax
    pop     rax
    mov     [rax + r15], rcx

.has_buf:
    pop     rax                             ; local_e
    imul    rax, r13
    lea     rdi, [rcx + rax]
    mov     rsi, r12
    mov     rdx, r13
    call    memcpy_fast

    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; classify_tensor(rdi=name) -> eax=kind, edx=layer, ecx=expert_id
classify_tensor:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi

    lea     rsi, [n_embed]
    call    streq
    test    eax, eax
    jnz     .ret_embed

    mov     rdi, r12
    lea     rsi, [n_final_norm]
    call    streq
    test    eax, eax
    jnz     .ret_fnorm

    mov     rdi, r12
    lea     rsi, [n_lm_head]
    call    streq
    test    eax, eax
    jnz     .ret_lmhead

    mov     rdi, r12
    lea     rsi, [n_layers_pfx]
    call    str_startswith
    test    rax, rax
    jz      .ret_skip

    ; Parse layer number
    xor     ebx, ebx
.lnum:
    movzx   edx, byte [rax]
    cmp     dl, '.'
    je      .lnum_done
    cmp     dl, '0'
    jb      .ret_skip
    cmp     dl, '9'
    ja      .ret_skip
    imul    ebx, ebx, 10
    sub     edx, '0'
    add     ebx, edx
    inc     rax
    jmp     .lnum
.lnum_done:
    inc     rax                             ; skip '.'
    cmp     ebx, GLM_N_LAYER                ; skip MTP layer 78+
    jge     .ret_skip
    mov     r13, rax                        ; r13 = suffix after "model.layers.<L>."

    ; Check routed expert prefix "mlp.experts."
    mov     rdi, r13
    lea     rsi, [n_experts_pfx]
    call    str_startswith
    test    rax, rax
    jz      .check_non_exp

    ; Parse expert id
    xor     ecx, ecx
.enum:
    movzx   edx, byte [rax]
    cmp     dl, '.'
    je      .enum_done
    cmp     dl, '0'
    jb      .ret_skip
    cmp     dl, '9'
    ja      .ret_skip
    imul    ecx, ecx, 10
    sub     edx, '0'
    add     ecx, edx
    inc     rax
    jmp     .enum
.enum_done:
    inc     rax
    cmp     ecx, GLM_N_EXPERT
    jge     .ret_skip
    mov     r12, rax                        ; suffix after "mlp.experts.<E>."
    push    rcx

%macro CHK_EXP 2
    mov     rdi, r12
    lea     rsi, [%1]
    call    streq
    test    eax, eax
    jz      %%next
    pop     rcx
    mov     eax, %2
    mov     edx, ebx
    jmp     .done
%%next:
%endmacro

    CHK_EXP n_eg_w, GK_EXP_GATE_W
    CHK_EXP n_eg_s, GK_EXP_GATE_S
    CHK_EXP n_eu_w, GK_EXP_UP_W
    CHK_EXP n_eu_s, GK_EXP_UP_S
    CHK_EXP n_ed_w, GK_EXP_DN_W
    CHK_EXP n_ed_s, GK_EXP_DN_S
    pop     rcx
    jmp     .ret_skip

.check_non_exp:
%macro CHK_SFX 2
    mov     rdi, r13
    lea     rsi, [%1]
    call    streq
    test    eax, eax
    jz      %%next
    mov     eax, %2
    mov     edx, ebx
    xor     ecx, ecx
    jmp     .done
%%next:
%endmacro

    CHK_SFX n_input_norm,     GK_INPUT_NORM
    CHK_SFX n_post_attn_norm, GK_POST_ATTN_NORM
    CHK_SFX n_q_a_norm,       GK_Q_A_NORM
    CHK_SFX n_kv_a_norm,      GK_KV_A_NORM
    CHK_SFX n_q_a_w,          GK_Q_A_W
    CHK_SFX n_q_a_s,          GK_Q_A_S
    CHK_SFX n_q_b_w,          GK_Q_B_W
    CHK_SFX n_q_b_s,          GK_Q_B_S
    CHK_SFX n_kv_a_w,         GK_KV_A_W
    CHK_SFX n_kv_a_s,         GK_KV_A_S
    CHK_SFX n_kv_b_w,         GK_KV_B_W
    CHK_SFX n_kv_b_s,         GK_KV_B_S
    CHK_SFX n_o_w,            GK_O_W
    CHK_SFX n_o_s,            GK_O_S
    CHK_SFX n_dense_gate_w,   GK_MLP_GATE_W
    CHK_SFX n_dense_gate_s,   GK_MLP_GATE_S
    CHK_SFX n_dense_up_w,     GK_MLP_UP_W
    CHK_SFX n_dense_up_s,     GK_MLP_UP_S
    CHK_SFX n_dense_dn_w,     GK_DENSE_DN_W
    CHK_SFX n_dense_dn_s,     GK_DENSE_DN_S
    CHK_SFX n_sh_gate_w,      GK_MLP_GATE_W
    CHK_SFX n_sh_gate_s,      GK_MLP_GATE_S
    CHK_SFX n_sh_up_w,        GK_MLP_UP_W
    CHK_SFX n_sh_up_s,        GK_MLP_UP_S
    CHK_SFX n_sh_dn_w,        GK_SH_DN_W
    CHK_SFX n_sh_dn_s,        GK_SH_DN_S
    CHK_SFX n_gate_w,         GK_GATE_W
    CHK_SFX n_gate_bias,      GK_GATE_BIAS
    jmp     .ret_skip

.ret_embed:
    mov     eax, GK_EMBED
    jmp     .done_g
.ret_fnorm:
    mov     eax, GK_FINAL_NORM
    jmp     .done_g
.ret_lmhead:
    mov     eax, GK_LM_HEAD
    jmp     .done_g
.ret_skip:
    xor     eax, eax
.done_g:
    xor     edx, edx
    xor     ecx, ecx
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; dispatch_tensor(eax=kind, edx=layer, ecx=exp_id, rdi=src_ptr, rsi=nbytes)
dispatch_tensor:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; src
    mov     r13, rsi                        ; nbytes
    mov     r14d, edx                       ; layer
    mov     r15d, ecx                       ; exp_id

    cmp     eax, GK_EMBED
    je      .do_embed
    cmp     eax, GK_FINAL_NORM
    je      .do_fnorm
    cmp     eax, GK_LM_HEAD
    je      .do_lmhead

    ; Replicated layer fields
    cmp     eax, GK_INPUT_NORM
    je      .r_in_norm
    cmp     eax, GK_POST_ATTN_NORM
    je      .r_pa_norm
    cmp     eax, GK_Q_A_NORM
    je      .r_qa_norm
    cmp     eax, GK_KV_A_NORM
    je      .r_kva_norm
    cmp     eax, GK_Q_A_W
    je      .r_qa_w
    cmp     eax, GK_Q_A_S
    je      .r_qa_s
    cmp     eax, GK_KV_A_W
    je      .r_kva_w
    cmp     eax, GK_KV_A_S
    je      .r_kva_s
    cmp     eax, GK_GATE_W
    je      .r_gate_w
    cmp     eax, GK_GATE_BIAS
    je      .r_gate_b

    ; Row-sharded layer fields
    cmp     eax, GK_Q_B_W
    je      .s_qb_w
    cmp     eax, GK_Q_B_S
    je      .s_qb_s
    cmp     eax, GK_KV_B_W
    je      .s_kvb_w
    cmp     eax, GK_KV_B_S
    je      .s_kvb_s
    cmp     eax, GK_MLP_GATE_W
    je      .s_mg_w
    cmp     eax, GK_MLP_GATE_S
    je      .s_mg_s
    cmp     eax, GK_MLP_UP_W
    je      .s_mu_w
    cmp     eax, GK_MLP_UP_S
    je      .s_mu_s

    ; Col-sharded layer fields
    cmp     eax, GK_O_W
    je      .c_o_w
    cmp     eax, GK_O_S
    je      .c_o_s
    cmp     eax, GK_DENSE_DN_W
    je      .c_dd_w
    cmp     eax, GK_DENSE_DN_S
    je      .c_dd_s
    cmp     eax, GK_SH_DN_W
    je      .c_sd_w
    cmp     eax, GK_SH_DN_S
    je      .c_sd_s

    ; EP8 routed experts
    cmp     eax, GK_EXP_GATE_W
    je      .e_gw
    cmp     eax, GK_EXP_GATE_S
    je      .e_gs
    cmp     eax, GK_EXP_UP_W
    je      .e_uw
    cmp     eax, GK_EXP_UP_S
    je      .e_us
    cmp     eax, GK_EXP_DN_W
    je      .e_dw
    cmp     eax, GK_EXP_DN_S
    je      .e_ds
    jmp     .ret

.do_embed:
    xor     ebx, ebx
.emb_lp:
    mov     edi, ebx
    mov     rsi, r13
    call    alloc_vram_tracked
    lea     rcx, [g_glm_embed_w]
    mov     [rcx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, r12
    mov     rdx, r13
    call    memcpy_fast
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .emb_lp
    jmp     .ret

.do_fnorm:
    xor     ebx, ebx
.fn_lp:
    mov     edi, ebx
    mov     rsi, r13
    call    alloc_vram_tracked
    lea     rcx, [g_glm_final_norm]
    mov     [rcx + rbx*8], rax
    mov     rdi, rax
    mov     rsi, r12
    mov     rdx, r13
    call    memcpy_fast
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .fn_lp
    jmp     .ret

.do_lmhead:
    mov     rax, r13
    shr     rax, 3
    mov     r13, rax                        ; shard_bytes = total / 8
    xor     ebx, ebx
.lm_lp:
    mov     edi, ebx
    mov     rsi, r13
    call    alloc_vram_tracked
    lea     rcx, [g_glm_lm_head]
    mov     [rcx + rbx*8], rax
    mov     rdi, rax
    mov     rax, rbx
    imul    rax, r13
    lea     rsi, [r12 + rax]
    mov     rdx, r13
    call    memcpy_fast
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .lm_lp
    jmp     .ret

.r_in_norm:  mov ecx, GlmLayer.input_norm     ; jmp .call_rep
    jmp .call_rep
.r_pa_norm:  mov ecx, GlmLayer.post_attn_norm ; jmp .call_rep
    jmp .call_rep
.r_qa_norm:  mov ecx, GlmLayer.q_a_norm       ; jmp .call_rep
    jmp .call_rep
.r_kva_norm: mov ecx, GlmLayer.kv_a_norm      ; jmp .call_rep
    jmp .call_rep
.r_qa_w:     mov ecx, GlmLayer.q_a_w          ; jmp .call_rep
    jmp .call_rep
.r_qa_s:     mov ecx, GlmLayer.q_a_s          ; jmp .call_rep
    jmp .call_rep
.r_kva_w:    mov ecx, GlmLayer.kv_a_w         ; jmp .call_rep
    jmp .call_rep
.r_kva_s:    mov ecx, GlmLayer.kv_a_s         ; jmp .call_rep
    jmp .call_rep
.r_gate_w:   mov ecx, GlmLayer.gate_w         ; jmp .call_rep
    jmp .call_rep
.r_gate_b:   mov ecx, GlmLayer.gate_bias
.call_rep:
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, r14d
    call    load_replicated_field
    jmp     .ret

.s_qb_w:     mov ecx, GlmLayer.q_b_w          ; jmp .call_row
    jmp .call_row
.s_qb_s:     mov ecx, GlmLayer.q_b_s          ; jmp .call_row
    jmp .call_row
.s_kvb_w:    mov ecx, GlmLayer.kv_b_w         ; jmp .call_row
    jmp .call_row
.s_kvb_s:    mov ecx, GlmLayer.kv_b_s         ; jmp .call_row
    jmp .call_row
.s_mg_w:     mov ecx, GlmLayer.mlp_gate_w     ; jmp .call_row
    jmp .call_row
.s_mg_s:     mov ecx, GlmLayer.mlp_gate_s     ; jmp .call_row
    jmp .call_row
.s_mu_w:     mov ecx, GlmLayer.mlp_up_w       ; jmp .call_row
    jmp .call_row
.s_mu_s:     mov ecx, GlmLayer.mlp_up_s
.call_row:
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, r14d
    call    load_row_sharded_field
    jmp     .ret

.c_o_w:
    mov     esi, 6144
    mov     edx, 16384
    mov     r8d, GlmLayer.o_w
    jmp     .call_col
.c_o_s:
    mov     esi, 48
    mov     edx, 512                        ; 128 * 4B
    mov     r8d, GlmLayer.o_s
    jmp     .call_col
.c_dd_w:
    mov     esi, 6144
    mov     edx, 6144
    mov     r8d, GlmLayer.mlp_dn_w
    jmp     .call_col
.c_dd_s:
    mov     esi, 6144
    mov     edx, 384
    mov     r8d, GlmLayer.mlp_dn_s
    jmp     .call_col
.c_sd_w:
    mov     esi, 6144
    mov     edx, 1024
    mov     r8d, GlmLayer.mlp_dn_w
    jmp     .call_col
.c_sd_s:
    mov     esi, 6144
    mov     edx, 64
    mov     r8d, GlmLayer.mlp_dn_s
.call_col:
    mov     rdi, r12
    mov     ecx, r14d
    call    load_col_sharded_field
    jmp     .ret

.e_gw: mov r8d, GlmLayer.exp_gate_w ; jmp .call_exp
    jmp .call_exp
.e_gs: mov r8d, GlmLayer.exp_gate_s ; jmp .call_exp
    jmp .call_exp
.e_uw: mov r8d, GlmLayer.exp_up_w   ; jmp .call_exp
    jmp .call_exp
.e_us: mov r8d, GlmLayer.exp_up_s   ; jmp .call_exp
    jmp .call_exp
.e_dw: mov r8d, GlmLayer.exp_dn_w   ; jmp .call_exp
    jmp .call_exp
.e_ds: mov r8d, GlmLayer.exp_dn_s
.call_exp:
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, r14d
    mov     ecx, r15d
    call    load_ep8_expert_slice

.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; parse_shard(rdi=mmap_base, rsi=file_size)
parse_shard:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; base
    mov     r13, [rdi]                      ; header_len
    lea     r14, [rdi + 8]                  ; cur = json start
    lea     r15, [r14 + r13]                ; end = data_base = base + 8 + header_len

.skip_ws:
    cmp     r14, r15
    jge     .done
    mov     al, [r14]
    cmp     al, '{'
    je      .adv_ws
    cmp     al, ','
    je      .adv_ws
    cmp     al, ' '
    je      .adv_ws
    cmp     al, 10
    je      .adv_ws
    cmp     al, 13
    je      .adv_ws
    cmp     al, 9
    je      .adv_ws
    cmp     al, '}'
    je      .done
    cmp     al, '"'
    jne     .adv_ws

    ; Read tensor key name into g_name_buf
    inc     r14
    lea     rdi, [g_name_buf]
    xor     ecx, ecx
.key_lp:
    cmp     r14, r15
    jge     .done
    mov     al, [r14]
    inc     r14
    cmp     al, '"'
    je      .key_done
    cmp     ecx, 254
    jge     .key_lp
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .key_lp
.key_done:
    mov     byte [rdi + rcx], 0

    ; Find '{' starting tensor metadata object
.find_obj:
    cmp     r14, r15
    jge     .done
    mov     al, [r14]
    inc     r14
    cmp     al, '{'
    jne     .find_obj

    ; Save object start and find matching '}' (depth tracking)
    mov     rbx, r14                        ; obj_start
    mov     ecx, 1
.find_end:
    cmp     r14, r15
    jge     .done
    mov     al, [r14]
    inc     r14
    cmp     al, '"'
    jne     .not_str
.str_lp:
    cmp     r14, r15
    jge     .done
    mov     al, [r14]
    inc     r14
    cmp     al, '\'
    jne     .not_esc
    inc     r14
    jmp     .str_lp
.not_esc:
    cmp     al, '"'
    jne     .str_lp
    jmp     .find_end
.not_str:
    cmp     al, '{'
    jne     .not_open
    inc     ecx
    jmp     .find_end
.not_open:
    cmp     al, '}'
    jne     .find_end
    dec     ecx
    jnz     .find_end
    mov     rbp, r14                        ; obj_end

    ; Classify tensor name
    lea     rdi, [g_name_buf]
    call    classify_tensor
    test    eax, eax
    jz      .skip_ws
    push    rax                             ; kind
    push    rdx                             ; layer
    push    rcx                             ; exp_id

    ; Find "data_offsets" inside [rbx .. rbp]
.find_do:
    cmp     rbx, rbp
    jge     .bad_obj
    mov     rdi, rbx
    lea     rsi, [s_data_offsets]
    call    str_startswith
    test    rax, rax
    jnz     .found_do
    inc     rbx
    jmp     .find_do
.found_do:
    mov     rbx, rax
.find_br:
    cmp     rbx, rbp
    jge     .bad_obj
    mov     al, [rbx]
    inc     rbx
    cmp     al, '['
    jne     .find_br

    ; Parse start offset (u64)
    xor     r8, r8
.p_s0:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .p_s0_adv
    cmp     al, '0'
    jb      .p_s0_done
    cmp     al, '9'
    ja      .p_s0_done
    imul    r8, r8, 10
    sub     eax, '0'
    add     r8, rax
.p_s0_adv:
    inc     rbx
    jmp     .p_s0
.p_s0_done:
    ; Skip to ',' then parse end offset
.find_comma:
    cmp     rbx, rbp
    jge     .bad_obj
    mov     al, [rbx]
    inc     rbx
    cmp     al, ','
    jne     .find_comma
    xor     r9, r9
.p_s1:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .p_s1_adv
    cmp     al, '0'
    jb      .p_s1_done
    cmp     al, '9'
    ja      .p_s1_done
    imul    r9, r9, 10
    sub     eax, '0'
    add     r9, rax
.p_s1_adv:
    inc     rbx
    jmp     .p_s1
.p_s1_done:

    pop     rcx                             ; exp_id
    pop     rdx                             ; layer
    pop     rax                             ; kind
    lea     rdi, [r15 + r8]                 ; src_ptr = data_base + start
    mov     rsi, r9
    sub     rsi, r8                         ; nbytes = end - start
    call    dispatch_tensor
    jmp     .skip_ws

.bad_obj:
    add     rsp, 24
    jmp     .skip_ws

.adv_ws:
    inc     r14
    jmp     .skip_ws

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; format_shard_path(rdi=dir, esi=shard_1based) -> g_path_buf
format_shard_path:
    push    rbx
    lea     rbx, [g_path_buf]
.cp_dir:
    mov     al, [rdi]
    test    al, al
    jz      .cp_pfx
    mov     [rbx], al
    inc     rdi
    inc     rbx
    jmp     .cp_dir
.cp_pfx:
    lea     rdi, [s_model_pfx]
.pfx_lp:
    mov     al, [rdi]
    test    al, al
    jz      .digits
    mov     [rbx], al
    inc     rdi
    inc     rbx
    jmp     .pfx_lp
.digits:
    ; 5-digit zero-padded shard number
    mov     eax, esi
    mov     ecx, 10000
    xor     edx, edx
    div     ecx
    add     al, '0'
    mov     [rbx + 0], al
    mov     eax, edx
    mov     ecx, 1000
    xor     edx, edx
    div     ecx
    add     al, '0'
    mov     [rbx + 1], al
    mov     eax, edx
    mov     ecx, 100
    xor     edx, edx
    div     ecx
    add     al, '0'
    mov     [rbx + 2], al
    mov     eax, edx
    mov     ecx, 10
    xor     edx, edx
    div     ecx
    add     al, '0'
    mov     [rbx + 3], al
    add     dl, '0'
    mov     [rbx + 4], dl
    add     rbx, 5
    lea     rdi, [s_model_sfx]
.sfx_lp:
    mov     al, [rdi]
    mov     [rbx], al
    inc     rdi
    inc     rbx
    test    al, al
    jnz     .sfx_lp
    pop     rbx
    ret

; glm_load_model(rdi=dir_path) -> rax (0 ok, <0 err)
glm_load_model:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                        ; dir_path

    ; Mark is_dense=1 for layers 0..2 on all 8 GPUs
    xor     ebx, ebx
.init_g:
    xor     r13d, r13d
.init_l:
    mov     edi, ebx
    mov     esi, r13d
    call    glm_get_layer
    cmp     r13d, GLM_FIRST_MOE_LAYER
    setl    dl
    movzx   edx, dl
    mov     [rax + GlmLayer.is_dense], edx
    inc     r13d
    cmp     r13d, GLM_N_LAYER
    jl      .init_l
    inc     ebx
    cmp     ebx, GLM_TP_SIZE
    jl      .init_g

    mov     ebx, 1                          ; shard 1..141
.shard_lp:
    mov     rdi, r12
    mov     esi, ebx
    call    format_shard_path

    ; openat(AT_FDCWD, g_path_buf, O_RDONLY, 0)
    mov     eax, SYS_openat
    mov     edi, AT_FDCWD
    lea     rsi, [g_path_buf]
    xor     edx, edx
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .open_fail
    mov     r13, rax                        ; fd

    ; fstat(fd, g_stat_buf)
    mov     eax, SYS_fstat
    mov     rdi, r13
    lea     rsi, [g_stat_buf]
    syscall
    mov     r14, [g_stat_buf + STAT_ST_SIZE_OFF]

    ; mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0)
    mov     eax, SYS_mmap
    xor     edi, edi
    mov     rsi, r14
    mov     edx, PROT_READ
    mov     r10d, MAP_PRIVATE
    mov     r8, r13
    xor     r9d, r9d
    syscall
    test    rax, rax
    js      .mmap_fail
    mov     r15, rax                        ; mmap_base

    mov     rdi, r15
    mov     rsi, r14
    call    parse_shard

    ; munmap + close
    mov     eax, SYS_munmap
    mov     rdi, r15
    mov     rsi, r14
    syscall
    mov     eax, SYS_close
    mov     rdi, r13
    syscall

    ; Print progress every 20 shards or on last shard
    mov     eax, ebx
    cmp     eax, GLM_N_SHARDS
    je      .pr_prog
    xor     edx, edx
    mov     ecx, 20
    div     ecx
    test    edx, edx
    jnz     .next_shard
.pr_prog:
    lea     rdi, [msg_shard]
    call    st_puts
    mov     rdi, rbx
    call    st_put_u64
    lea     rdi, [msg_of141]
    call    st_puts

.next_shard:
    inc     ebx
    cmp     ebx, GLM_N_SHARDS
    jle     .shard_lp

    xor     eax, eax
    jmp     .ret

.mmap_fail:
    push    rax
    mov     eax, SYS_close
    mov     rdi, r13
    syscall
    pop     rax
    jmp     .ret

.open_fail:
    push    rax
    lea     rdi, [msg_open_err]
    call    st_puts
    lea     rdi, [g_path_buf]
    call    st_puts
    lea     rdi, [msg_nl]
    call    st_puts
    pop     rax

.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
