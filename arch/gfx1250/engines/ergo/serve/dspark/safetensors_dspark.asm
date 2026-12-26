; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/ergo/serve/dspark/safetensors_dspark.asm
; Zero-libc x86-64 NASM safetensors loader for the Ergo DSpark drafter
; (/mnt/data/models/Ergo-dspark/model.safetensors: 1 shard, 62 tensors, pure BF16, ~6.1 GiB).
; Mechanical fork of muse_spark/dflash2/safetensors_dflash2.asm (df_ -> dsp_): same parser,
; mmap, upload helpers and TP layout; the DFlash2-only tensors are replaced.
;
; Per GPU (TP4, -DMS_SPX_TP4):
; * Replicated: input_layernorm, post_attention_layernorm, q_norm, k_norm, hidden_norm, norm,
;   markov_head.markov_w1.weight [262144, 256] (gathered by the previous token on every rank:
;   128 MiB), confidence_head.proj.weight [1, 8448] + .bias [1]
; * TP column-sharded (contiguous output-row slices):
;   q_proj (2048 rows/GPU = 16 heads), k_proj / v_proj (256 rows = 2 kv heads), packed Q;K;V
;   contiguously (DSparkLayer.qkv_proj, N = 2560); gate_proj / up_proj (4096 rows each) packed
;   STACKED [Gate(4096); Up(4096)] (DSparkLayer.gate_up_proj, N = 8192), NOT interleaved:
;   the runner's SwiGLU (k_dsp_swiglu_gu, from k_df_swiglu_gu_bf16) reads gate at column j and up
;   at column inter_pg + j. The tep4 gluon ergo_dense_draft_gateup kernel expects its own
;   preshuffled layout and is not used by this loader.
;   markov_head.markov_w2.weight: vocab rows [g*65536, (g+1)*65536): the same vocab shard as
;   the target LM head (output.weight), so the Markov bias adds into the local logits shard.
; * TP row-sharded (strided input-column slices for the all-reduce):
;   fc.weight (10240 input columns/GPU = tap slice g, the layout of k_cb_df_taps_pack mode 2
;   built with -DMS_SPX_TP4), o_proj (2048 columns), down_proj (4096 columns)
; LM head and embedding are the target's (g_ergo_output_w, the F32 tok_embeddings): not here.
; DFlash2 conv tensors are still classified (dead code: the DSpark checkpoint has none).
;
; Exports (dsp_ = df_ of the original):
; dsp_st_load_model_dir(rdi=dir_path, esi=n_gpus, edx=n_shards=1) -> rax (total or <0)
; dsp_st_get_layer(edi=gpu, esi=layer_idx) -> rax (&g_dsp_layers[gpu][layer_idx])
; dsp_st_print_stats(edi=n_gpus)
; g_dsp_fc / g_dsp_hidden_norm / g_dsp_final_norm / g_dsp_markov_w1 / g_dsp_markov_w2 /
; g_dsp_conf_w / g_dsp_conf_b: dq [gpu]
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "dspark_consts.inc"

extern kfd_mgpu_alloc_vram

; --- Extra Linux x86-64 syscall & stat constants ---
%define SYS_fstat               5
%define MAP_PRIVATE             0x02
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

; --- Loader capacity constants ---
%define DSP_ST_MAX_GPUS          8
%define DSP_ST_MAX_PATH_LEN      512

; --- Safetensors dtype codes ---
%define DSP_DT_UNKNOWN           0
%define DSP_DT_BF16              1
%define DSP_DT_F32               2
%define DSP_DT_F16               3

; --- Tensor classification IDs ---
%define DSP_TK_SKIP              0

; Global tensors
%define DSP_TK_FC                1
%define DSP_TK_HIDDEN_NORM       2
%define DSP_TK_FINAL_NORM        3
%define DSP_TK_CONF_W         4
%define DSP_TK_MARKOV_W2          5
%define DSP_TK_MARKOV_W1          6
%define DSP_TK_CONF_B           7

; Per-layer replicated tensors
%define DSP_TK_INPUT_NORM        10
%define DSP_TK_POST_ATTN_NORM    11
%define DSP_TK_Q_NORM            12
%define DSP_TK_K_NORM            13
%define DSP_TK_ATTN_CONV_BASE    14
%define DSP_TK_MLP_CONV_BASE     15

; Per-layer TP column-sharded tensors
%define DSP_TK_Q_PROJ            20
%define DSP_TK_K_PROJ            21
%define DSP_TK_V_PROJ            22
%define DSP_TK_GATE_PROJ         23
%define DSP_TK_UP_PROJ           24

; Per-layer TP row-sharded tensors
%define DSP_TK_O_PROJ            30
%define DSP_TK_DOWN_PROJ         31
%define DSP_TK_ATTN_CONV_PROJ    32
%define DSP_TK_MLP_CONV_PROJ     33

; --- Open shard descriptor (64 bytes) ---
struc DspShard
    .base:          resq 1      ; +0x00 mmap base address
    .file_size:     resq 1      ; +0x08 total file size in bytes
    .header_ptr:    resq 1      ; +0x10 base + 8
    .header_len:    resq 1      ; +0x18 JSON header length in bytes
    .data_base:     resq 1      ; +0x20 base + 8 + header_len
    .n_tensors:     resq 1      ; +0x28 tensors parsed in this shard
    ._pad:          resq 2      ; +0x30..+0x3F
endstruc

; --- Parsed tensor entry scratch record (128 bytes) ---
struc DspEntry
    .name_ptr:      resq 1      ; +0x00 ptr into header JSON
    .name_len:      resq 1      ; +0x08
    .dtype:         resd 1      ; +0x10 DSP_DT_*
    .ndim:          resd 1      ; +0x14
    .shape:         resq 4      ; +0x18..+0x37 [d0, d1, d2, d3]
    .off_start:     resq 1      ; +0x38
    .off_end:       resq 1      ; +0x40
    .byte_len:      resq 1      ; +0x48
    .kind:          resd 1      ; +0x50 DSP_TK_*
    .layer_idx:     resd 1      ; +0x54 0..4 or -1
    .src_ptr:       resq 1      ; +0x58 data_base + off_start
    ._pad:          resq 4      ; +0x60..+0x7F
endstruc

section .rodata
; JSON keys
dsp_k_metadata:      db '__metadata__',0
dsp_k_dtype:         db 'dtype',0
dsp_k_shape:         db 'shape',0
dsp_k_data_offsets:  db 'data_offsets',0

; Dtype strings
dsp_dt_bf16:         db 'BF16',0
dsp_dt_f32:          db 'F32',0
dsp_dt_f16:          db 'F16',0

; Layer prefixes
dsp_p_m_layers:      db 'model.layers.',0            ; len 13
dsp_p_layers:        db 'layers.',0                  ; len 7

; Global tensor exact names (bare & model.-prefixed)
dsp_s_fc:            db 'fc.weight',0
dsp_s_m_fc:          db 'model.fc.weight',0
dsp_s_hnorm:         db 'hidden_norm.weight',0
dsp_s_m_hnorm:       db 'model.hidden_norm.weight',0
dsp_s_fnorm:         db 'norm.weight',0
dsp_s_m_fnorm:       db 'model.norm.weight',0
dsp_s_sel_hp:        db 'confidence_head.proj.weight',0
dsp_s_m_sel_hp:      db 'model.confidence_head.proj.weight',0
dsp_s_sel_pred:      db 'markov_head.markov_w2.weight',0
dsp_s_m_sel_pred:    db 'model.markov_head.markov_w2.weight',0
dsp_s_sel_succ:      db 'markov_head.markov_w1.weight',0
dsp_s_m_sel_succ:    db 'model.markov_head.markov_w1.weight',0
dsp_s_conf_b:        db 'confidence_head.proj.bias',0
dsp_s_m_conf_b:      db 'model.confidence_head.proj.bias',0

; Per-layer tensor exact suffixes
dsp_s_input_ln:      db '.input_layernorm.weight',0
dsp_s_post_attn_ln:  db '.post_attention_layernorm.weight',0
dsp_s_q_norm:        db '.self_attn.q_norm.weight',0
dsp_s_k_norm:        db '.self_attn.k_norm.weight',0
dsp_s_q_proj:        db '.self_attn.q_proj.weight',0
dsp_s_k_proj:        db '.self_attn.k_proj.weight',0
dsp_s_v_proj:        db '.self_attn.v_proj.weight',0
dsp_s_o_proj:        db '.self_attn.o_proj.weight',0
dsp_s_gate_proj:     db '.mlp.gate_proj.weight',0
dsp_s_up_proj:       db '.mlp.up_proj.weight',0
dsp_s_down_proj:     db '.mlp.down_proj.weight',0
dsp_s_attn_cb:       db '.attention_conv.base_kernel',0
dsp_s_attn_cp:       db '.attention_conv.kernel_projection.weight',0
dsp_s_mlp_cb:        db '.mlp_conv.base_kernel',0
dsp_s_mlp_cp:        db '.mlp_conv.kernel_projection.weight',0

; Shard filename pattern parts
dsp_s_model_single:  db '/model.safetensors',0
dsp_s_model_pfx:     db '/model-',0
dsp_s_of_mid:        db '-of-',0
dsp_s_st_ext:        db '.safetensors',0

; Stats printout strings
dsp_st_s_hdr:        db 'SAFETENSORS-DSPARK: loaded=',0
dsp_st_s_skip:       db ' skipped=',0
dsp_st_s_vtot:       db ' total_vram_bytes=',0
dsp_st_s_dry:        db ' [DRY-RUN]',0
dsp_st_s_gpu:        db '  GPU ',0
dsp_st_s_vram:       db ' vram_bytes=',0
dsp_st_s_mib:        db ' (',0
dsp_st_s_mib_end:    db ' MiB)',10,0
dsp_st_s_nl:         db 10,0

section .bss
alignb 64
global g_dsp_layers
global g_dsp_fc
global g_dsp_hidden_norm
global g_dsp_final_norm
global g_dsp_conf_w
global g_dsp_markov_w2
global g_dsp_markov_w1
global g_dsp_conf_b
global g_dsp_n_gpus
global g_dsp_dry_run
global g_dsp_stats_loaded
global g_dsp_stats_skipped
global g_dsp_vram_bytes
global g_dsp_vram_per_gpu

g_dsp_layers:            resb (DSP_ST_MAX_GPUS * DSP_N_LAYER * DSparkLayer_size)
alignb 64
g_dsp_fc:                resq DSP_ST_MAX_GPUS
g_dsp_hidden_norm:       resq DSP_ST_MAX_GPUS
g_dsp_final_norm:        resq DSP_ST_MAX_GPUS
g_dsp_conf_w:         resq DSP_ST_MAX_GPUS
g_dsp_markov_w2:          resq DSP_ST_MAX_GPUS
g_dsp_markov_w1:          resq DSP_ST_MAX_GPUS
g_dsp_conf_b:            resq DSP_ST_MAX_GPUS
g_dsp_n_gpus:            resd 1
g_dsp_dry_run:           resd 1
g_dsp_stats_loaded:      resq 1
g_dsp_stats_skipped:     resq 1
g_dsp_vram_bytes:        resq 1
g_dsp_vram_per_gpu:      resq DSP_ST_MAX_GPUS

alignb 64
dsp_stat_buf:            resb STAT_BUF_SIZE
alignb 64
dsp_cur_entry:           resb DspEntry_size
alignb 64
dsp_dir_shard:           resb DspShard_size
alignb 16
dsp_path_buf:            resb DSP_ST_MAX_PATH_LEN
alignb 16
dsp_num_buf:             resb 32

section .text
global dsp_st_open_shard
global dsp_st_close_shard
global dsp_st_parse_and_load_shard
global dsp_st_load_model_dir
global dsp_st_get_layer
global dsp_st_print_stats

; ============================================================================
; Internal string & JSON parsing helpers
; ============================================================================

; dsp_eq_cstr(rdi=ptr, rsi=len, rdx=cstr) -> eax (1 if equal, 0 else)
dsp_eq_cstr:
    xor ecx,ecx
.lp:
    cmp rcx,rsi
    je .check_end
    movzx eax,byte [rdx + rcx]
    test al,al
    jz .no
    cmp al,byte [rdi + rcx]
    jne .no
    inc rcx
    jmp .lp
.check_end:
    cmp byte [rdx + rcx],0
    jne .no
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; dsp_startswith(rdi=ptr, rsi=len, rdx=cstr_prefix) -> eax (1 if prefix match)
dsp_startswith:
    xor ecx,ecx
.lp:
    movzx eax,byte [rdx + rcx]
    test al,al
    jz .yes
    cmp rcx,rsi
    jae .no
    cmp al,byte [rdi + rcx]
    jne .no
    inc rcx
    jmp .lp
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; dsp_endswith(rdi=ptr, rsi=len, rdx=cstr_suffix) -> eax (1 if suffix match)
dsp_endswith:
    xor ecx,ecx
.slen:
    cmp byte [rdx + rcx],0
    je .slen_done
    inc rcx
    jmp .slen
.slen_done:
    cmp rcx,rsi
    ja .no
    mov rax,rsi
    sub rax,rcx
    add rdi,rax
    xor r8d,r8d
.cmp:
    cmp r8,rcx
    je .yes
    movzx eax,byte [rdi + r8]
    cmp al,byte [rdx + r8]
    jne .no
    inc r8
    jmp .cmp
.yes:
    mov eax,1
    ret
.no:
    xor eax,eax
    ret

; dsp_skip_ws(rdi=cur, rsi=end) -> rax (new cur)
dsp_skip_ws:
    mov rax,rdi
.lp:
    cmp rax,rsi
    jae .done
    movzx ecx,byte [rax]
    cmp cl,' '
    je .adv
    cmp cl,9
    je .adv
    cmp cl,10
    je .adv
    cmp cl,13
    je .adv
    jmp .done
.adv:
    inc rax
    jmp .lp
.done:
    ret

; dsp_parse_json_str(rdi=cur, rsi=end) -> rax=next_cur (or 0), rdx=str_ptr, rcx=str_len
dsp_parse_json_str:
    cmp rdi,rsi
    jae .err
    cmp byte [rdi],'"'
    jne .err
    inc rdi
    mov rdx,rdi
.lp:
    cmp rdi,rsi
    jae .err
    movzx eax,byte [rdi]
    cmp al,'\'
    je .esc
    cmp al,'"'
    je .done
    inc rdi
    jmp .lp
.esc:
    add rdi,2
    jmp .lp
.done:
    mov rcx,rdi
    sub rcx,rdx
    lea rax,[rdi + 1]
    ret
.err:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    ret

; dsp_parse_u64(rdi=cur, rsi=end) -> rax=next_cur, rdx=value
dsp_parse_u64:
    xor edx,edx
    mov rax,rdi
.lp:
    cmp rax,rsi
    jae .done
    movzx ecx,byte [rax]
    sub ecx,'0'
    cmp ecx,9
    ja .done
    imul rdx,rdx,10
    add rdx,rcx
    inc rax
    jmp .lp
.done:
    ret

; dsp_skip_json_value(rdi=cur, rsi=end) -> rax=next_cur (or 0 on err)
dsp_skip_json_value:
    call dsp_skip_ws
    mov rdi,rax
    cmp rdi,rsi
    jae .err
    movzx eax,byte [rdi]
    cmp al,'"'
    je .skip_str
    cmp al,'{'
    je .skip_nested
    cmp al,'['
    je .skip_nested
.prim_lp:
    cmp rdi,rsi
    jae .ret_ok
    movzx eax,byte [rdi]
    cmp al,','
    je .ret_ok
    cmp al,'}'
    je .ret_ok
    cmp al,']'
    je .ret_ok
    cmp al,' '
    je .ret_ok
    cmp al,10
    je .ret_ok
    cmp al,13
    je .ret_ok
    cmp al,9
    je .ret_ok
    inc rdi
    jmp .prim_lp
.skip_str:
    call dsp_parse_json_str
    ret
.skip_nested:
    xor ecx,ecx
.nest_lp:
    cmp rdi,rsi
    jae .err
    movzx eax,byte [rdi]
    cmp al,'"'
    je .nest_str
    cmp al,'{'
    je .nest_inc
    cmp al,'['
    je .nest_inc
    cmp al,'}'
    je .nest_dec
    cmp al,']'
    je .nest_dec
    inc rdi
    jmp .nest_lp
.nest_str:
    inc rdi
.nstr_lp:
    cmp rdi,rsi
    jae .err
    movzx eax,byte [rdi]
    cmp al,'\'
    je .nstr_esc
    cmp al,'"'
    je .nstr_end
    inc rdi
    jmp .nstr_lp
.nstr_esc:
    add rdi,2
    jmp .nstr_lp
.nstr_end:
    inc rdi
    jmp .nest_lp
.nest_inc:
    inc ecx
    inc rdi
    jmp .nest_lp
.nest_dec:
    dec ecx
    inc rdi
    test ecx,ecx
    jnz .nest_lp
.ret_ok:
    mov rax,rdi
    ret
.err:
    xor eax,eax
    ret

; ============================================================================
; dsp_st_open_shard(rdi = path_cstr, rsi = DspShard* out) -> rax (0 ok, <0 errno)
; ============================================================================
dsp_st_open_shard:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi

    mov rdi,r13
    xor eax,eax
    mov ecx,8
    rep stosq

    mov edi,AT_FDCWD
    mov rsi,r12
    mov edx,O_RDONLY | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .fail
    mov rbx,rax

    mov edi,ebx
    lea rsi,[dsp_stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .fail_close

    mov r12,[dsp_stat_buf + STAT_ST_SIZE_OFF]
    cmp r12,16
    jb .fail_einval

    xor edi,edi
    mov rsi,r12
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8d,ebx
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .fail_close

    mov [r13 + DspShard.base],rax
    mov [r13 + DspShard.file_size],r12
    push rax
    mov edi,ebx
    mov eax,SYS_close
    syscall
    pop rax

    mov rcx,[rax]
    lea rdx,[rcx + 8]
    cmp rdx,r12
    ja .fail_unmap

    lea r8,[rax + 8]
    mov [r13 + DspShard.header_ptr],r8
    mov [r13 + DspShard.header_len],rcx
    lea r9,[rax + rdx]
    mov [r13 + DspShard.data_base],r9
    xor eax,eax
    jmp .ret

.fail_unmap:
    mov rdi,[r13 + DspShard.base]
    mov rsi,[r13 + DspShard.file_size]
    mov eax,SYS_munmap
    syscall
    mov rax,-22
    jmp .ret
.fail_einval:
    mov rax,-22
.fail_close:
    push rax
    mov edi,ebx
    mov eax,SYS_close
    syscall
    pop rax
.fail:
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; dsp_st_close_shard(rdi = DspShard*) -> rax (0 ok, <0 errno)
; ============================================================================
dsp_st_close_shard:
    push rbx
    mov rbx,rdi
    mov rdi,[rbx + DspShard.base]
    test rdi,rdi
    jz .zero_only
    mov rsi,[rbx + DspShard.file_size]
    mov eax,SYS_munmap
    syscall
    push rax
    mov rdi,rbx
    xor eax,eax
    mov ecx,8
    rep stosq
    pop rax
    pop rbx
    ret
.zero_only:
    xor eax,eax
    pop rbx
    ret

; ============================================================================
; dsp_st_get_layer(edi = gpu, esi = layer_idx) -> rax (&g_dsp_layers[gpu][layer_idx])
; ============================================================================
dsp_st_get_layer:
    imul eax,edi,DSP_N_LAYER
    add eax,esi
    imul rax,rax,DSparkLayer_size
    lea rdx,[g_dsp_layers]
    add rax,rdx
    ret

; ============================================================================
; Internal: dsp_classify_tensor(rdi = DspEntry*) -> fills .kind and .layer_idx
; ============================================================================
dsp_classify_tensor:
    push rbx
    push r12
    push r13
    mov rbx,rdi
    mov dword [rbx + DspEntry.kind],DSP_TK_SKIP
    mov dword [rbx + DspEntry.layer_idx],-1

    mov r12,[rbx + DspEntry.name_ptr]
    mov r13,[rbx + DspEntry.name_len]

    ; Check layer prefixes: "model.layers." (13B) or "layers." (7B)
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_p_m_layers]
    call dsp_startswith
    test eax,eax
    jz .chk_bare_layers
    lea rdi,[r12 + 13]
    jmp .parse_layer_idx

.chk_bare_layers:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_p_layers]
    call dsp_startswith
    test eax,eax
    jz .chk_global
    lea rdi,[r12 + 7]
    jmp .parse_layer_idx

.chk_global:
    ; fc.weight / model.fc.weight
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_fc]
    call dsp_eq_cstr
    test eax,eax
    jnz .set_fc
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_m_fc]
    call dsp_eq_cstr
    test eax,eax
    jz .chk_hnorm
.set_fc:
    mov dword [rbx + DspEntry.kind],DSP_TK_FC
    jmp .done

.chk_hnorm:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_hnorm]
    call dsp_eq_cstr
    test eax,eax
    jnz .set_hnorm
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_m_hnorm]
    call dsp_eq_cstr
    test eax,eax
    jz .chk_fnorm
.set_hnorm:
    mov dword [rbx + DspEntry.kind],DSP_TK_HIDDEN_NORM
    jmp .done

.chk_fnorm:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_fnorm]
    call dsp_eq_cstr
    test eax,eax
    jnz .set_fnorm
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_m_fnorm]
    call dsp_eq_cstr
    test eax,eax
    jz .chk_sel_hp
.set_fnorm:
    mov dword [rbx + DspEntry.kind],DSP_TK_FINAL_NORM
    jmp .done

.chk_sel_hp:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_sel_hp]
    call dsp_eq_cstr
    test eax,eax
    jnz .set_sel_hp
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_m_sel_hp]
    call dsp_eq_cstr
    test eax,eax
    jz .chk_sel_pred
.set_sel_hp:
    mov dword [rbx + DspEntry.kind],DSP_TK_CONF_W
    jmp .done

.chk_sel_pred:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_sel_pred]
    call dsp_eq_cstr
    test eax,eax
    jnz .set_sel_pred
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_m_sel_pred]
    call dsp_eq_cstr
    test eax,eax
    jz .chk_sel_succ
.set_sel_pred:
    mov dword [rbx + DspEntry.kind],DSP_TK_MARKOV_W2
    jmp .done

.chk_sel_succ:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_sel_succ]
    call dsp_eq_cstr
    test eax,eax
    jnz .set_sel_succ
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_m_sel_succ]
    call dsp_eq_cstr
    test eax,eax
    jz .chk_conf_b
.set_sel_succ:
    mov dword [rbx + DspEntry.kind],DSP_TK_MARKOV_W1
    jmp .done

.chk_conf_b:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_conf_b]
    call dsp_eq_cstr
    test eax,eax
    jnz .set_conf_b
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_m_conf_b]
    call dsp_eq_cstr
    test eax,eax
    jz .done
.set_conf_b:
    mov dword [rbx + DspEntry.kind],DSP_TK_CONF_B
    jmp .done

.parse_layer_idx:
    lea rsi,[r12 + r13]
    call dsp_parse_u64
    cmp rax,rsi
    jae .done
    cmp byte [rax],'.'
    jne .done
    cmp rdx,DSP_N_LAYER
    jae .done
    mov [rbx + DspEntry.layer_idx],edx

    ; Match per-layer suffixes
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_input_ln]
    call dsp_endswith
    test eax,eax
    jz .c_post_ln
    mov dword [rbx + DspEntry.kind],DSP_TK_INPUT_NORM
    jmp .done

.c_post_ln:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_post_attn_ln]
    call dsp_endswith
    test eax,eax
    jz .c_q_norm
    mov dword [rbx + DspEntry.kind],DSP_TK_POST_ATTN_NORM
    jmp .done

.c_q_norm:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_q_norm]
    call dsp_endswith
    test eax,eax
    jz .c_k_norm
    mov dword [rbx + DspEntry.kind],DSP_TK_Q_NORM
    jmp .done

.c_k_norm:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_k_norm]
    call dsp_endswith
    test eax,eax
    jz .c_q_proj
    mov dword [rbx + DspEntry.kind],DSP_TK_K_NORM
    jmp .done

.c_q_proj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_q_proj]
    call dsp_endswith
    test eax,eax
    jz .c_k_proj
    mov dword [rbx + DspEntry.kind],DSP_TK_Q_PROJ
    jmp .done

.c_k_proj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_k_proj]
    call dsp_endswith
    test eax,eax
    jz .c_v_proj
    mov dword [rbx + DspEntry.kind],DSP_TK_K_PROJ
    jmp .done

.c_v_proj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_v_proj]
    call dsp_endswith
    test eax,eax
    jz .c_o_proj
    mov dword [rbx + DspEntry.kind],DSP_TK_V_PROJ
    jmp .done

.c_o_proj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_o_proj]
    call dsp_endswith
    test eax,eax
    jz .c_gate_proj
    mov dword [rbx + DspEntry.kind],DSP_TK_O_PROJ
    jmp .done

.c_gate_proj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_gate_proj]
    call dsp_endswith
    test eax,eax
    jz .c_up_proj
    mov dword [rbx + DspEntry.kind],DSP_TK_GATE_PROJ
    jmp .done

.c_up_proj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_up_proj]
    call dsp_endswith
    test eax,eax
    jz .c_down_proj
    mov dword [rbx + DspEntry.kind],DSP_TK_UP_PROJ
    jmp .done

.c_down_proj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_down_proj]
    call dsp_endswith
    test eax,eax
    jz .c_attn_cb
    mov dword [rbx + DspEntry.kind],DSP_TK_DOWN_PROJ
    jmp .done

.c_attn_cb:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_attn_cb]
    call dsp_endswith
    test eax,eax
    jz .c_attn_cp
    mov dword [rbx + DspEntry.kind],DSP_TK_ATTN_CONV_BASE
    jmp .done

.c_attn_cp:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_attn_cp]
    call dsp_endswith
    test eax,eax
    jz .c_mlp_cb
    mov dword [rbx + DspEntry.kind],DSP_TK_ATTN_CONV_PROJ
    jmp .done

.c_mlp_cb:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_mlp_cb]
    call dsp_endswith
    test eax,eax
    jz .c_mlp_cp
    mov dword [rbx + DspEntry.kind],DSP_TK_MLP_CONV_BASE
    jmp .done

.c_mlp_cp:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[dsp_s_mlp_cp]
    call dsp_endswith
    test eax,eax
    jz .done
    mov dword [rbx + DspEntry.kind],DSP_TK_MLP_CONV_PROJ

.done:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: VRAM upload helpers (replicated, TP col-sharded, TP row-sharded)
; ============================================================================

; dsp_upload_replicated(rdi=src, rsi=byte_len, edx=n_gpus, rcx=out_arr, r8d=layer_idx, r9d=field_off)
dsp_upload_replicated:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14d,edx
    mov r15,rcx
    mov ebx,r8d
    mov ebp,r9d

    xor ecx,ecx
.lp:
    cmp ecx,r14d
    jge .ok
    cmp dword [g_dsp_dry_run],0
    jne .dry
    push rcx
    mov edi,ecx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err

    push rcx
    push rax
    mov rdi,rax
    mov rsi,r12
    mov rcx,r13
    rep movsb
    pop rax
    pop rcx
    jmp .acct
.dry:
    mov eax,1
.acct:
    add [g_dsp_vram_bytes],r13
    lea r8,[g_dsp_vram_per_gpu]
    add [r8 + rcx*8],r13

    test ebx,ebx
    js .store_global
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    call dsp_st_get_layer
    pop rdx
    pop rcx
    mov [rax + rbp],rdx
    jmp .next
.store_global:
    mov [r15 + rcx*8],rax
.next:
    inc ecx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; dsp_upload_tp_col(rdi=src, rsi=total_bytes, edx=n_gpus, rcx=out_arr, r8d=layer_idx, r9d=field_off)
; Contiguous equal slice per GPU along outer dimension (output rows).
dsp_upload_tp_col:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r14d,edx
    mov r15,rcx
    mov ebx,r8d
    mov ebp,r9d

    mov rax,rsi
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov r13,rax                 ; chunk_bytes = total_bytes / n_gpus

    xor ecx,ecx
.lp:
    cmp ecx,r14d
    jge .ok
    cmp dword [g_dsp_dry_run],0
    jne .dry
    push rcx
    mov edi,ecx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err

    push rcx
    push rax
    mov rdi,rax
    mov rax,rcx
    imul rax,r13
    lea rsi,[r12 + rax]
    mov rcx,r13
    rep movsb
    pop rax
    pop rcx
    jmp .acct
.dry:
    mov eax,1
.acct:
    add [g_dsp_vram_bytes],r13
    lea r8,[g_dsp_vram_per_gpu]
    add [r8 + rcx*8],r13

    test ebx,ebx
    js .store_global
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    call dsp_st_get_layer
    pop rdx
    pop rcx
    mov [rax + rbp],rdx
    jmp .next
.store_global:
    mov [r15 + rcx*8],rax
.next:
    inc ecx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; dsp_upload_tp_col_qkv(rdi=src, rsi=total_bytes, edx=n_gpus, r8d=layer_idx, r9d=field_off)
; Packs q_proj, k_proj, v_proj contiguously into DSparkLayer.qkv_proj (and .kv_proj = .k_proj)
; with ZERO extra VRAM!
dsp_upload_tp_col_qkv:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    ; [rsp+0] = q_bytes
    ; [rsp+8] = kv_bytes
    ; [rsp+16] = total_qkv

    mov r12,rdi                 ; src
    mov r14d,edx                ; n_gpus
    mov ebx,r8d                 ; layer_idx
    mov ebp,r9d                 ; field_off (q_proj / k_proj / v_proj)

    mov rax,rsi
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov r13,rax                 ; chunk_bytes = total_bytes / n_gpus

    mov rax,(DSP_Q_DIM * DSP_HIDDEN * 2)
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov [rsp+0],rax             ; q_bytes
    mov r15,rax

    mov rax,(DSP_KV_DIM * DSP_HIDDEN * 2)
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov [rsp+8],rax             ; kv_bytes
    shl rax,1
    add rax,r15
    mov [rsp+16],rax            ; total_qkv = q_bytes + 2 * kv_bytes

    xor ecx,ecx
.lp:
    cmp ecx,r14d
    jge .ok

    push rcx
    mov edi,ecx
    mov esi,ebx
    call dsp_st_get_layer
    pop rcx
    mov r15,rax                 ; DSparkLayer*

    cmp qword [r15 + DSparkLayer.qkv_proj],0
    jne .have_buf

    cmp dword [g_dsp_dry_run],0
    jne .dry_alloc
    push rcx
    mov edi,ecx
    mov rsi,[rsp+24]            ; [rsp+16] + 8 (1 push) = total_qkv
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err
    jmp .init_ptrs
.dry_alloc:
    mov eax,1
.init_ptrs:
    mov [r15 + DSparkLayer.qkv_proj],rax
    mov [r15 + DSparkLayer.q_proj],rax
    add rax,[rsp+0]             ; + q_bytes
    mov [r15 + DSparkLayer.k_proj],rax
    mov [r15 + DSparkLayer.kv_proj],rax
    add rax,[rsp+8]             ; + kv_bytes
    mov [r15 + DSparkLayer.v_proj],rax

.have_buf:
    cmp dword [g_dsp_dry_run],0
    jne .acct
    push rcx
    mov rdi,[r15 + rbp]         ; dst = layer.<field_off>
    mov rax,rcx
    imul rax,r13
    lea rsi,[r12 + rax]
    mov rcx,r13
    rep movsb
    pop rcx
.acct:
    add [g_dsp_vram_bytes],r13
    lea r8,[g_dsp_vram_per_gpu]
    add [r8 + rcx*8],r13

    inc ecx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; dsp_upload_tp_col_gu(rdi=src, rsi=total_bytes, edx=n_gpus, r8d=layer_idx, r9d=field_off)
; Packs gate_proj and up_proj contiguously into DSparkLayer.gate_up_proj with ZERO extra VRAM!
dsp_upload_tp_col_gu:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; src
    mov r14d,edx                ; n_gpus
    mov ebx,r8d                 ; layer_idx
    mov ebp,r9d                 ; field_off (gate_proj / up_proj)

    mov rax,rsi
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov r13,rax                 ; inter_bytes = total_bytes / n_gpus

    xor ecx,ecx
.lp:
    cmp ecx,r14d
    jge .ok

    push rcx
    mov edi,ecx
    mov esi,ebx
    call dsp_st_get_layer
    pop rcx
    mov r15,rax                 ; DSparkLayer*

    cmp qword [r15 + DSparkLayer.gate_up_proj],0
    jne .have_buf

    cmp dword [g_dsp_dry_run],0
    jne .dry_alloc
    push rcx
    mov edi,ecx
    lea rsi,[r13 + r13]         ; total_gu = 2 * inter_bytes
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err
    jmp .init_ptrs
.dry_alloc:
    mov eax,1
.init_ptrs:
    mov [r15 + DSparkLayer.gate_up_proj],rax
    mov [r15 + DSparkLayer.gate_proj],rax
    add rax,r13
    mov [r15 + DSparkLayer.up_proj],rax

.have_buf:
    cmp dword [g_dsp_dry_run],0
    jne .acct
    push rcx
    mov rdi,[r15 + rbp]         ; dst = layer.<field_off>
    mov rax,rcx
    imul rax,r13
    lea rsi,[r12 + rax]
    mov rcx,r13
    rep movsb
    pop rcx
.acct:
    add [g_dsp_vram_bytes],r13
    lea r8,[g_dsp_vram_per_gpu]
    add [r8 + rcx*8],r13

    inc ecx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; dsp_upload_tp_row(rdi=DspEntry*, esi=n_gpus, rdx=out_arr_or_0, ecx=field_off)
; Row-parallel (input-column sharded) 2D matrix [rows, cols]:
; GPU g gets all `rows`, columns [g*cols_per_gpu .. (g+1)*cols_per_gpu).
; If DspEntry.layer_idx >= 0, stores VA into g_dsp_layers[g][layer_idx] + field_off;
; otherwise stores VA into out_arr[g].
dsp_upload_tp_row:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,40
    ; [rsp+0] = rows
    ; [rsp+8] = full_row_bytes
    ; [rsp+16] = shard_row_bytes
    ; [rsp+24] = out_arr_or_0
    ; [rsp+32] = field_off

    mov r12,rdi
    mov r14d,esi
    mov [rsp+24],rdx
    mov [rsp+32],rcx

    mov rax,[r12 + DspEntry.shape + 0]
    test rax,rax
    jz .ok
    mov [rsp+0],rax
    mov rcx,rax
    mov rax,[r12 + DspEntry.byte_len]
    xor edx,edx
    div rcx                     ; full_row_bytes = byte_len / rows
    mov [rsp+8],rax
    xor edx,edx
    mov ecx,r14d
    div rcx                     ; shard_row_bytes = full_row_bytes / n_gpus
    mov [rsp+16],rax

    mov r13,rax
    mov rcx,[rsp+0]
    imul r13,rcx                ; per_gpu_bytes = rows * shard_row_bytes

    xor ebx,ebx
.gpu_lp:
    cmp ebx,r14d
    jge .ok

    cmp dword [g_dsp_dry_run],0
    jne .dry
    mov edi,ebx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov r15,rax
    jmp .acct
.dry:
    mov r15d,1
.acct:
    add [g_dsp_vram_bytes],r13
    lea r8,[g_dsp_vram_per_gpu]
    add [r8 + rbx*8],r13

    mov esi,[r12 + DspEntry.layer_idx]
    test esi,esi
    js .store_global
    mov edi,ebx
    call dsp_st_get_layer
    mov rdx,[rsp+32]
    mov [rax + rdx],r15
    jmp .do_copy
.store_global:
    mov rdx,[rsp+24]
    mov [rdx + rbx*8],r15

.do_copy:
    cmp dword [g_dsp_dry_run],0
    jne .row_done

    mov rbp,[rsp+0]
    mov r8,[r12 + DspEntry.src_ptr]
    mov rax,rbx
    mov rcx,[rsp+16]
    imul rax,rcx
    add r8,rax
    mov r9,r15
.row_lp:
    mov rdi,r9
    mov rsi,r8
    mov rcx,[rsp+16]
    rep movsb
    add r8,[rsp+8]
    add r9,[rsp+16]
    dec rbp
    jnz .row_lp

.row_done:
    inc ebx
    jmp .gpu_lp
.ok:
    xor eax,eax
    jmp .ret
.err:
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
; Internal: dsp_dispatch_entry(rdi = DspEntry*, esi = n_gpus) -> rax (0 ok, <0 err)
; ============================================================================
dsp_dispatch_entry:
    push rbx
    push r12
    mov r12,rdi
    mov ebx,esi

    mov eax,[r12 + DspEntry.kind]
    cmp eax,DSP_TK_SKIP
    jne .not_skip
    inc qword [g_dsp_stats_skipped]
    xor eax,eax
    jmp .ret

.not_skip:
    ; Global tensors
    cmp eax,DSP_TK_FC
    je .do_fc
    cmp eax,DSP_TK_HIDDEN_NORM
    je .do_hnorm
    cmp eax,DSP_TK_FINAL_NORM
    je .do_fnorm
    cmp eax,DSP_TK_CONF_W
    je .do_sel_hp
    cmp eax,DSP_TK_MARKOV_W2
    je .do_sel_pred
    cmp eax,DSP_TK_MARKOV_W1
    je .do_sel_succ
    cmp eax,DSP_TK_CONF_B
    je .do_conf_b

    ; Replicated layer tensors
    cmp eax,DSP_TK_INPUT_NORM
    je .do_input_ln
    cmp eax,DSP_TK_POST_ATTN_NORM
    je .do_post_attn_ln
    cmp eax,DSP_TK_Q_NORM
    je .do_q_norm
    cmp eax,DSP_TK_K_NORM
    je .do_k_norm
    cmp eax,DSP_TK_ATTN_CONV_BASE
    je .do_attn_cb
    cmp eax,DSP_TK_MLP_CONV_BASE
    je .do_mlp_cb

    ; TP column-sharded layer tensors
    cmp eax,DSP_TK_Q_PROJ
    je .do_q_proj
    cmp eax,DSP_TK_K_PROJ
    je .do_k_proj
    cmp eax,DSP_TK_V_PROJ
    je .do_v_proj
    cmp eax,DSP_TK_GATE_PROJ
    je .do_gate_proj
    cmp eax,DSP_TK_UP_PROJ
    je .do_up_proj

    ; TP row-sharded layer tensors
    cmp eax,DSP_TK_O_PROJ
    je .do_o_proj
    cmp eax,DSP_TK_DOWN_PROJ
    je .do_down_proj
    cmp eax,DSP_TK_ATTN_CONV_PROJ
    je .do_attn_cp
    cmp eax,DSP_TK_MLP_CONV_PROJ
    je .do_mlp_cp

    xor eax,eax
    jmp .ret

.do_fc:
    mov rdi,r12
    mov esi,ebx
    lea rdx,[g_dsp_fc]
    xor ecx,ecx
    call dsp_upload_tp_row
    jmp .done_loaded

.do_hnorm:
    lea rcx,[g_dsp_hidden_norm]
    jmp .rep_global
.do_fnorm:
    lea rcx,[g_dsp_final_norm]
    jmp .rep_global
.do_sel_hp:
    lea rcx,[g_dsp_conf_w]
    jmp .rep_global
.do_conf_b:
    lea rcx,[g_dsp_conf_b]
    jmp .rep_global
.do_sel_succ:
    lea rcx,[g_dsp_markov_w1]       ; replicated: gathered by any previous token
.rep_global:
    mov rdi,[r12 + DspEntry.src_ptr]
    mov rsi,[r12 + DspEntry.byte_len]
    mov edx,ebx
    mov r8d,-1
    xor r9d,r9d
    call dsp_upload_replicated
    jmp .done_loaded

.do_sel_pred:
    lea rcx,[g_dsp_markov_w2]       ; vocab rows of this GPU's LM-head shard
.col_global:
    mov rdi,[r12 + DspEntry.src_ptr]
    mov rsi,[r12 + DspEntry.byte_len]
    mov edx,ebx
    mov r8d,-1
    xor r9d,r9d
    call dsp_upload_tp_col
    jmp .done_loaded

.do_input_ln:
    mov r9d,DSparkLayer.input_layernorm
    jmp .rep_layer
.do_post_attn_ln:
    mov r9d,DSparkLayer.post_attn_layernorm
    jmp .rep_layer
.do_q_norm:
    mov r9d,DSparkLayer.q_norm
    jmp .rep_layer
.do_k_norm:
    mov r9d,DSparkLayer.k_norm
    jmp .rep_layer
.do_attn_cb:
    mov r9d,DSparkLayer.attn_conv_base
    jmp .rep_layer
.do_attn_cp:
    mov r9d,DSparkLayer.attn_conv_proj
    jmp .rep_layer
.do_mlp_cb:
    mov r9d,DSparkLayer.mlp_conv_base
    jmp .rep_layer
.do_mlp_cp:
    mov r9d,DSparkLayer.mlp_conv_proj
.rep_layer:
    mov rdi,[r12 + DspEntry.src_ptr]
    mov rsi,[r12 + DspEntry.byte_len]
    mov edx,ebx
    xor ecx,ecx
    mov r8d,[r12 + DspEntry.layer_idx]
    call dsp_upload_replicated
    jmp .done_loaded

.do_q_proj:
    mov r9d,DSparkLayer.q_proj
    jmp .col_qkv
.do_k_proj:
    mov r9d,DSparkLayer.k_proj
    jmp .col_qkv
.do_v_proj:
    mov r9d,DSparkLayer.v_proj
.col_qkv:
    mov rdi,[r12 + DspEntry.src_ptr]
    mov rsi,[r12 + DspEntry.byte_len]
    mov edx,ebx
    mov r8d,[r12 + DspEntry.layer_idx]
    call dsp_upload_tp_col_qkv
    jmp .done_loaded
.do_gate_proj:
    mov r9d,DSparkLayer.gate_proj
    jmp .col_gu
.do_up_proj:
    mov r9d,DSparkLayer.up_proj
.col_gu:
    mov rdi,[r12 + DspEntry.src_ptr]
    mov rsi,[r12 + DspEntry.byte_len]
    mov edx,ebx
    mov r8d,[r12 + DspEntry.layer_idx]
    call dsp_upload_tp_col_gu
    jmp .done_loaded

.do_o_proj:
    mov ecx,DSparkLayer.o_proj
    jmp .row_layer
.do_down_proj:
    mov ecx,DSparkLayer.down_proj
.row_layer:
    mov rdi,r12
    mov esi,ebx
    xor edx,edx
    call dsp_upload_tp_row

.done_loaded:
    test rax,rax
    js .ret
    inc qword [g_dsp_stats_loaded]
.ret:
    pop r12
    pop rbx
    ret

; ============================================================================
; dsp_st_parse_and_load_shard(rdi = DspShard*, esi = n_gpus) -> rax (loaded or <0)
; ============================================================================
dsp_st_parse_and_load_shard:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi
    mov r15d,esi
    cmp r15d,1
    jl .err_inval
    cmp r15d,DSP_ST_MAX_GPUS
    jg .err_inval
    mov [g_dsp_n_gpus],r15d

    mov rbx,[r12 + DspShard.header_ptr]
    mov r13,rbx
    add r13,[r12 + DspShard.header_len]
    xor r14d,r14d

    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],'{'
    jne .err_inval
    inc rbx

.top_lp:
    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .done_ok
    cmp byte [rbx],'}'
    je .done_ok
    cmp byte [rbx],','
    jne .parse_key
    inc rbx
    jmp .top_lp

.parse_key:
    mov rdi,rbx
    mov rsi,r13
    call dsp_parse_json_str
    test rax,rax
    jz .err_inval
    mov rbx,rax

    push rdx
    push rcx
    lea rdi,[dsp_cur_entry]
    xor eax,eax
    mov ecx,(DspEntry_size / 8)
    rep stosq
    pop rcx
    pop rdx
    mov [dsp_cur_entry + DspEntry.name_ptr],rdx
    mov [dsp_cur_entry + DspEntry.name_len],rcx

    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],':'
    jne .err_inval
    inc rbx

    ; Skip "__metadata__"
    mov rdi,[dsp_cur_entry + DspEntry.name_ptr]
    mov rsi,[dsp_cur_entry + DspEntry.name_len]
    lea rdx,[dsp_k_metadata]
    call dsp_eq_cstr
    test eax,eax
    jz .chk_classify
    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_json_value
    test rax,rax
    jz .err_inval
    mov rbx,rax
    jmp .top_lp

.chk_classify:
    lea rdi,[dsp_cur_entry]
    call dsp_classify_tensor
    cmp dword [dsp_cur_entry + DspEntry.kind],DSP_TK_SKIP
    jne .parse_obj
    inc qword [g_dsp_stats_skipped]
    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_json_value
    test rax,rax
    jz .err_inval
    mov rbx,rax
    jmp .top_lp

.parse_obj:
    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],'{'
    jne .err_inval
    inc rbx

.inner_lp:
    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],'}'
    je .inner_done
    cmp byte [rbx],','
    jne .inner_key
    inc rbx
    jmp .inner_lp

.inner_key:
    mov rdi,rbx
    mov rsi,r13
    call dsp_parse_json_str
    test rax,rax
    jz .err_inval
    mov rbx,rax
    mov rbp,rdx
    push rcx

    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_pop
    cmp byte [rbx],':'
    jne .err_pop
    inc rbx

    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    pop rcx

    push rcx
    mov rdi,rbp
    mov rsi,rcx
    lea rdx,[dsp_k_dtype]
    call dsp_eq_cstr
    pop rcx
    test eax,eax
    jnz .val_dtype

    push rcx
    mov rdi,rbp
    mov rsi,rcx
    lea rdx,[dsp_k_shape]
    call dsp_eq_cstr
    pop rcx
    test eax,eax
    jnz .val_shape

    mov rdi,rbp
    mov rsi,rcx
    lea rdx,[dsp_k_data_offsets]
    call dsp_eq_cstr
    test eax,eax
    jnz .val_offsets

    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_json_value
    test rax,rax
    jz .err_inval
    mov rbx,rax
    jmp .inner_lp

.val_dtype:
    mov rdi,rbx
    mov rsi,r13
    call dsp_parse_json_str
    test rax,rax
    jz .err_inval
    mov rbx,rax
    mov rbp,rdx
    mov r8,rcx

    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dsp_dt_bf16]
    call dsp_eq_cstr
    test eax,eax
    jz .dt_c1
    mov dword [dsp_cur_entry + DspEntry.dtype],DSP_DT_BF16
    jmp .inner_lp
.dt_c1:
    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dsp_dt_f32]
    call dsp_eq_cstr
    test eax,eax
    jz .dt_c2
    mov dword [dsp_cur_entry + DspEntry.dtype],DSP_DT_F32
    jmp .inner_lp
.dt_c2:
    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dsp_dt_f16]
    call dsp_eq_cstr
    test eax,eax
    jz .inner_lp
    mov dword [dsp_cur_entry + DspEntry.dtype],DSP_DT_F16
    jmp .inner_lp

.val_shape:
    cmp byte [rbx],'['
    jne .err_inval
    inc rbx
    xor ebp,ebp
.sh_lp:
    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],']'
    je .sh_end
    cmp byte [rbx],','
    jne .sh_num
    inc rbx
    jmp .sh_lp
.sh_num:
    mov rdi,rbx
    mov rsi,r13
    call dsp_parse_u64
    mov rbx,rax
    cmp ebp,4
    jae .sh_lp
    lea r8,[dsp_cur_entry + DspEntry.shape]
    mov [r8 + rbp*8],rdx
    inc ebp
    jmp .sh_lp
.sh_end:
    inc rbx
    mov [dsp_cur_entry + DspEntry.ndim],ebp
    jmp .inner_lp

.val_offsets:
    cmp byte [rbx],'['
    jne .err_inval
    inc rbx
    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rdi,rax
    mov rsi,r13
    call dsp_parse_u64
    mov rbx,rax
    mov [dsp_cur_entry + DspEntry.off_start],rdx

    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],','
    jne .err_inval
    inc rbx

    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rdi,rax
    mov rsi,r13
    call dsp_parse_u64
    mov rbx,rax
    mov [dsp_cur_entry + DspEntry.off_end],rdx

    mov rdi,rbx
    mov rsi,r13
    call dsp_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],']'
    jne .err_inval
    inc rbx
    jmp .inner_lp

.inner_done:
    inc rbx

    mov rax,[dsp_cur_entry + DspEntry.off_end]
    mov rdx,[dsp_cur_entry + DspEntry.off_start]
    cmp rax,rdx
    jb .err_inval
    sub rax,rdx
    mov [dsp_cur_entry + DspEntry.byte_len],rax
    mov rcx,[r12 + DspShard.data_base]
    add rcx,rdx
    mov [dsp_cur_entry + DspEntry.src_ptr],rcx

    lea rdi,[dsp_cur_entry]
    mov esi,r15d
    call dsp_dispatch_entry
    test rax,rax
    js .ret
    inc r14
    inc qword [r12 + DspShard.n_tensors]
    jmp .top_lp

.done_ok:
    mov rax,r14
    jmp .ret
.err_pop:
    pop rcx
.err_inval:
    mov rax,-22
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Internal path formatting helpers
; ============================================================================
dsp_write_u5:
    mov eax,esi
    mov ecx,10
    lea r8,[rdi + 4]
    mov r9d,5
.lp:
    xor edx,edx
    div ecx
    add dl,'0'
    mov [r8],dl
    dec r8
    dec r9d
    jnz .lp
    lea rax,[rdi + 5]
    ret

dsp_append_cstr:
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

; ============================================================================
; dsp_st_load_model_dir(rdi=dir_path, esi=n_gpus, edx=n_shards) -> rax (total or <0)
; Loads "<dir_path>/model-00001-of-00004.safetensors" .. 00004 (or model.safetensors if n_shards==1).
; ============================================================================
dsp_st_load_model_dir:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi
    mov r13d,esi
    mov r14d,edx
    test r14d,r14d
    jg .nsh_ok
    mov r14d,DSP_N_SHARDS
.nsh_ok:
    xor r15d,r15d

    ; Reset loader stats
    mov qword [g_dsp_stats_loaded],0
    mov qword [g_dsp_stats_skipped],0
    mov qword [g_dsp_vram_bytes],0
    lea rdi,[g_dsp_vram_per_gpu]
    xor eax,eax
    mov ecx,DSP_ST_MAX_GPUS
    rep stosq

    mov ebx,1
.shard_lp:
    cmp ebx,r14d
    jg .done_ok

    lea rdi,[dsp_path_buf]
    mov rsi,r12
    call dsp_append_cstr
    mov rdi,rax
    cmp r14d,1
    jne .fmt_multi
    lea rsi,[dsp_s_model_single]
    call dsp_append_cstr
    jmp .do_open
.fmt_multi:
    lea rsi,[dsp_s_model_pfx]
    call dsp_append_cstr
    mov rdi,rax
    mov esi,ebx
    call dsp_write_u5
    mov rdi,rax
    lea rsi,[dsp_s_of_mid]
    call dsp_append_cstr
    mov rdi,rax
    mov esi,r14d
    call dsp_write_u5
    mov rdi,rax
    lea rsi,[dsp_s_st_ext]
    call dsp_append_cstr

.do_open:
    lea rdi,[dsp_path_buf]
    lea rsi,[dsp_dir_shard]
    call dsp_st_open_shard
    test rax,rax
    js .fail

    lea rdi,[dsp_dir_shard]
    mov esi,r13d
    call dsp_st_parse_and_load_shard
    mov rbp,rax

    lea rdi,[dsp_dir_shard]
    call dsp_st_close_shard

    test rbp,rbp
    js .fail_rbp
    add r15,rbp
    inc ebx
    jmp .shard_lp

.done_ok:
    mov rax,r15
    jmp .ret
.fail_rbp:
    mov rax,rbp
.fail:
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Zero-libc print helpers & dsp_st_print_stats(edi = n_gpus)
; ============================================================================
dsp_wr_str:
    push rbx
    mov rbx,rdi
    xor edx,edx
.len:
    cmp byte [rbx + rdx],0
    je .go
    inc rdx
    jmp .len
.go:
    mov edi,1
    mov rsi,rbx
    mov eax,SYS_write
    syscall
    pop rbx
    ret

dsp_wr_u64:
    push rbx
    mov rax,rdi
    lea rbx,[dsp_num_buf + 31]
    mov byte [rbx],0
    mov ecx,10
    test rax,rax
    jnz .lp
    dec rbx
    mov byte [rbx],'0'
    jmp .pr
.lp:
    test rax,rax
    jz .pr
    xor edx,edx
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    jmp .lp
.pr:
    mov rdi,rbx
    call dsp_wr_str
    pop rbx
    ret

dsp_st_print_stats:
    push rbx
    push r12
    push r13
    mov r12d,edi
    cmp r12d,DSP_ST_MAX_GPUS
    jle .ng_ok
    mov r12d,DSP_ST_MAX_GPUS
.ng_ok:
    lea rdi,[dsp_st_s_hdr]
    call dsp_wr_str
    mov rdi,[g_dsp_stats_loaded]
    call dsp_wr_u64

    lea rdi,[dsp_st_s_skip]
    call dsp_wr_str
    mov rdi,[g_dsp_stats_skipped]
    call dsp_wr_u64

    lea rdi,[dsp_st_s_vtot]
    call dsp_wr_str
    mov rdi,[g_dsp_vram_bytes]
    call dsp_wr_u64

    cmp dword [g_dsp_dry_run],0
    je .no_dry
    lea rdi,[dsp_st_s_dry]
    call dsp_wr_str
.no_dry:
    lea rdi,[dsp_st_s_nl]
    call dsp_wr_str

    xor ebx,ebx
    lea r13,[g_dsp_vram_per_gpu]
.gpu_lp:
    cmp ebx,r12d
    jge .done
    lea rdi,[dsp_st_s_gpu]
    call dsp_wr_str
    mov edi,ebx
    call dsp_wr_u64
    lea rdi,[dsp_st_s_vram]
    call dsp_wr_str
    mov rdi,[r13 + rbx*8]
    call dsp_wr_u64
    lea rdi,[dsp_st_s_mib]
    call dsp_wr_str
    mov rdi,[r13 + rbx*8]
    shr rdi,20
    call dsp_wr_u64
    lea rdi,[dsp_st_s_mib_end]
    call dsp_wr_str
    inc ebx
    jmp .gpu_lp
.done:
    pop r13
    pop r12
    pop rbx
    ret
