; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/safetensors_muse.asm
; Zero-libc x86-64 NASM Multi-Shard HuggingFace Safetensors Loader
; Target: Meta Muse-Spark-Open-816B-A42B (Quark-MXFP4 & NVFP4) on 8x gfx1250
;
; Features:
; - Zero-libc syscalls: openat + fstat + mmap + munmap + close
; - Parses 8-byte little-endian JSON header length and scans tensor entries
; (name, dtype, shape, data_offsets) with full string-escape & nesting skip
; - Filters out vision_tower.* / audio_tower.* / multimodal projectors
; (text-only serving)
; - Identifies layer index 0..61 and populates g_layers[gpu][layer] via
; kfd_mgpu_alloc_vram (matching real Muse-Spark-Open-816B-A42B-Quark-MXFP4):
; * Global: lm_head.weight (TP8), model.language_model.embed_tokens.weight,
; model.language_model.norm.weight
; * Replicated norms, residual gates, router weight/bias
; * TP8 column-sharded fused Q|K|V|AttnGate (.qkvg_proj + legacy sub-slice VAs),
; TP8 column-sharded pre_expert_proj & post_expert_proj, TP8 row-sharded o_proj
; * EP8 sharded experts (32 experts/GPU for n_gpus=8, 64 for n_gpus=4)
; with separate gate_proj/up_proj/down_proj into contiguous [32, ...]
; buffers, supporting BF16 (L0/L61), OCP MXFP4 (weight + weight_scale),
; and optional NVFP4 (weight + weight_scale + weight_scale_2)
; - Supports dry-run accounting (g_st_dry_run=1) & per-GPU VRAM stats printout
; - Strictly uses `alignb` in `section .bss` (NASM 2.16 -Wall -Werror clean)
;
; Exports:
; st_open_shard(rdi=path, rsi=out_shard_ptr) -> rax (0 ok, <0 errno)
; st_close_shard(rdi=shard_ptr) -> rax (0 ok, <0 errno)
; st_parse_and_load_shard(rdi=shard_ptr, esi=n_gpus) -> rax (loaded count or <0)
; st_load_model_dir(rdi=dir_path, esi=n_gpus, edx=n_shards) -> rax (total or <0)
; st_get_layer(edi=gpu, esi=layer_idx) -> rax (&g_layers[gpu][layer_idx])
; st_print_stats(edi=n_gpus) -> void
;
; Exported Globals (.bss):
; g_layers [8][62] MuseLayer
; g_embed_tokens_vram [8] u64
; g_final_norm [8] u64
; g_lm_head [8] u64
; g_st_n_gpus u32
; g_st_dry_run u32
; g_st_stats_loaded u64
; g_st_stats_skipped u64
; g_st_vram_bytes u64
; g_st_vram_per_gpu [8] u64
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "muse_consts.inc"

extern kfd_mgpu_alloc_vram

; --- Extra Linux x86-64 syscall & stat constants ---
%define SYS_fstat               5
%define MAP_PRIVATE             0x02
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48

; --- Loader capacity constants ---
%define ST_MAX_GPUS             8
%define ST_MAX_NAME_LEN         256
%define ST_MAX_PATH_LEN         512
%define ST_RING_EXP_W_BYTES     (MS_MOE_INTER * (MS_MOE_HIDDEN / 2))   ; 8,388,608 B (8 MiB)
%define ST_RING_EXP_S_BYTES     (MS_MOE_INTER * (MS_MOE_HIDDEN / 32))  ; 524,288 B (512 KiB)
%ifdef MS_SPX_TP4
%define ST_KV_POOL_PAGES        262144
%else
%define ST_KV_POOL_PAGES        40960
%endif

; --- Safetensors dtype codes ---
%define ST_DTYPE_UNKNOWN        0
%define ST_DTYPE_BF16           1
%define ST_DTYPE_F32            2
%define ST_DTYPE_F16            3
%define ST_DTYPE_U8             4       ; FP4 packed u8 or E8M0 scale u8
%define ST_DTYPE_F8_E4M3        5       ; NVFP4 E4M3 block scale

; --- Tensor classification IDs ---
%define TK_SKIP                 0
%define TK_EMBED_TOKENS         1
%define TK_FINAL_NORM           2
%define TK_LM_HEAD              3

%define TK_INPUT_NORM           10
%define TK_PRE_FFN_NORM         11
%define TK_POST_FFN_NORM        12
%define TK_PRE_EXP_NORM         13
%define TK_RES_GATE_ATTN        14
%define TK_RES_GATE_FFN         15
%define TK_POST_EXP_NORM        16

%define TK_Q_PROJ               20
%define TK_K_PROJ               21
%define TK_V_PROJ               22
%define TK_ATTN_GATE_PROJ       23
%define TK_O_PROJ               24

%define TK_ROUTER_W             30
%define TK_ROUTER_BIAS          31
%define TK_PRE_EXP_PROJ         32
%define TK_POST_EXP_PROJ        33

%define TK_EXP_GATE_W           40
%define TK_EXP_GATE_S           41
%define TK_EXP_GATE_GS          42
%define TK_EXP_UP_W             43
%define TK_EXP_UP_S             44
%define TK_EXP_UP_GS            45
%define TK_EXP_DN_W             46
%define TK_EXP_DN_S             47
%define TK_EXP_DN_GS            48

; --- Open shard descriptor (64 bytes) ---
struc StShard
    .base:          resq 1      ; +0x00 mmap base address
    .file_size:     resq 1      ; +0x08 total file size in bytes
    .header_ptr:    resq 1      ; +0x10 base + 8
    .header_len:    resq 1      ; +0x18 JSON header length in bytes
    .data_base:     resq 1      ; +0x20 base + 8 + header_len
    .n_tensors:     resq 1      ; +0x28 tensors parsed in this shard
    ._pad:          resq 2      ; +0x30..+0x3F
endstruc

; --- Parsed tensor entry scratch record (128 bytes) ---
struc StEntry
    .name_ptr:      resq 1      ; +0x00 ptr into header JSON
    .name_len:      resq 1      ; +0x08
    .dtype:         resd 1      ; +0x10 ST_DTYPE_*
    .ndim:          resd 1      ; +0x14
    .shape:         resq 4      ; +0x18..+0x37 [d0, d1, d2, d3]
    .off_start:     resq 1      ; +0x38
    .off_end:       resq 1      ; +0x40
    .byte_len:      resq 1      ; +0x48
    .kind:          resd 1      ; +0x50 TK_*
    .layer_idx:     resd 1      ; +0x54 0..61 or -1
    .expert_idx:    resd 1      ; +0x58 0..255 or -1 (fused)
    ._pad0:         resd 1      ; +0x5C
    .src_ptr:       resq 1      ; +0x60 data_base + off_start
    ._pad1:         resq 3      ; +0x68..+0x7F
endstruc

section .rodata
; JSON keys
k_metadata:         db '__metadata__',0
k_dtype:            db 'dtype',0
k_shape:            db 'shape',0
k_data_offsets:     db 'data_offsets',0

; Dtype strings
dt_bf16:            db 'BF16',0
dt_f32:             db 'F32',0
dt_f16:             db 'F16',0
dt_u8:              db 'U8',0
dt_f8_e4m3:         db 'F8_E4M3',0
dt_f8_e4m3fn:       db 'F8_E4M3FN',0
dt_e8m0:            db 'F8_E8M0',0

; Skipped multimodal prefixes
p_vision_tower:     db 'vision_tower.',0
p_audio_tower:      db 'audio_tower.',0
p_mm_proj:          db 'multi_modal_projector.',0
p_audio_proj:       db 'audio_projector.',0
p_vision_proj:      db 'vision_projector.',0
p_model_vision:     db 'model.vision_',0
p_model_audio:      db 'model.audio_',0
p_model_mm:         db 'model.multi_modal_',0

; Language-model layer prefixes (exact prefix matching avoids multimodal layers)
p_lm_layers:        db 'model.language_model.layers.',0     ; len 28
p_m_layers:         db 'model.layers.',0                    ; len 13
p_layers_dot:       db 'layers.',0                          ; len 7
p_experts_dot:      db 'experts.',0                         ; len 8

; Global text tensor exact names
s_lm_embed:         db 'model.language_model.embed_tokens.weight',0
s_m_embed:          db 'model.embed_tokens.weight',0
s_lm_head:          db 'lm_head.weight',0
s_lm_lm_head:       db 'model.language_model.lm_head.weight',0
s_lm_norm:          db 'model.language_model.norm.weight',0
s_m_norm:           db 'model.norm.weight',0

; Per-layer non-expert tensor exact suffixes
s_input_ln:         db '.input_layernorm.weight',0
s_pre_ffn_ln:       db '.pre_feedforward_layernorm.weight',0
s_post_ffn_ln:      db '.post_feedforward_layernorm.weight',0
s_pre_exp_ln:       db '.pre_expert_norm.weight',0
s_post_exp_ln:      db '.post_expert_norm.weight',0
s_res_gate_attn:    db '.post_attention_residual_gate.gate',0
s_res_gate_ffn:     db '.post_feedforward_residual_gate.gate',0
s_q_proj:           db '.self_attn.q_proj.weight',0
s_k_proj:           db '.self_attn.k_proj.weight',0
s_v_proj:           db '.self_attn.v_proj.weight',0
s_attn_gate_proj:   db '.self_attn.gate_proj.weight',0
s_o_proj:           db '.self_attn.o_proj.weight',0
s_router_w:         db '.mlp.gate.weight',0
s_router_bias:      db '.mlp.gate.e_score_correction_bias',0
s_pre_exp_proj:     db '.mlp.pre_expert_proj.weight',0
s_post_exp_proj:    db '.mlp.post_expert_proj.weight',0

; Expert tensor substrings & suffixes
s_gate_proj:        db '.gate_proj.',0
s_up_proj:          db '.up_proj.',0
s_down_proj:        db '.down_proj.',0
s_weight_scale_2:   db '.weight_scale_2',0
s_weight_scale:     db '.weight_scale',0
s_dot_weight:       db '.weight',0

; Shard filename pattern parts: "/model-00001-of-00065.safetensors"
s_model_pfx:        db '/model-',0
s_of_mid:           db '-of-',0
s_st_ext:           db '.safetensors',0

; Stats printout strings
st_s_hdr:           db 'SAFETENSORS-MUSE: loaded=',0
st_s_skip:          db ' skipped=',0
st_s_vtot:          db ' total_vram_bytes=',0
st_s_dry:           db ' [DRY-RUN]',0
st_s_gpu:           db '  GPU ',0
st_s_vram:          db ' vram_bytes=',0
st_s_mib:           db ' (',0
st_s_mib_end:       db ' MiB)',10,0
st_s_nl:            db 10,0
st_s_proc_env:      db '/proc/self/environ',0
st_s_env_ring:      db 'PLASM_V19_EP_RING=',0
st_s_v19_mem_hdr:   db '[V19_RING_MEM] gpu=',0
st_s_v19_mem_rl:    db ' ring_layers=',0
st_s_v19_mem_ab:    db ' added_bytes=',0
st_s_v19_mem_kv:    db ' kv_pool_pages=',0
st_s_v19_mem_tv:    db ' total_vram_bytes=',0

section .bss
alignb 64
global g_layers
global g_embed_tokens_vram
global g_final_norm
global g_lm_head
global g_st_n_gpus
global g_st_dry_run
global g_st_stats_loaded
global g_st_stats_skipped
global g_st_vram_bytes
global g_st_vram_per_gpu
global g_ep_remap_host
global g_st_ep_ring_mode
global g_st_ep_ring_ready
global g_st_ep_ring_layers
global g_st_ep_ring_layer_mask
global g_st_ep_ring_added_bytes
global st_ep_ring_prim_cnt
global st_ep_ring_repl_cnt
global st_ep_ring_prim_mask
global st_ep_ring_repl_mask
global st_ep_ring_exp_bytes

g_layers:               resb (ST_MAX_GPUS * MS_N_LAYER * MuseLayer_size)
alignb 64
g_embed_tokens_vram:    resq ST_MAX_GPUS
g_final_norm:           resq ST_MAX_GPUS
g_lm_head:              resq ST_MAX_GPUS
g_st_n_gpus:            resd 1
g_st_dry_run:           resd 1
g_st_stats_loaded:      resq 1
g_st_stats_skipped:     resq 1
g_st_vram_bytes:        resq 1
g_st_vram_per_gpu:      resq ST_MAX_GPUS
g_ep_remap_host:        resq 1                  ; optional u8[62][256] EP8 remap table (0 = contiguous)
g_st_ep_ring_mode:      resd 1                  ; 0=OFF (default), 1=EP Ring-1 128-expert loader (PLASM_V19_EP_RING=1)
g_st_ep_ring_ready:     resd 1                  ; 1 iff all 60 interior MXFP4 layers loaded with 128-expert ring replicas
g_st_ep_ring_layers:    resd 1                  ; count of complete ring-replicated interior layers (0..60)
g_st_ep_ring_pad:       resd 1
g_st_ep_ring_layer_mask: resq 1                 ; bit il set iff L<il> has all 4 GPUs x 6 tensors x (64 prim + 64 repl)
g_st_ep_ring_added_bytes: resq ST_MAX_GPUS      ; extra replica VRAM bytes per GPU (+95.625 GiB/rank across L1..60)
alignb 64
st_ep_ring_prim_cnt:    resw (4 * MS_N_LAYER * 6)
alignb 64
st_ep_ring_repl_cnt:    resw (4 * MS_N_LAYER * 6)
alignb 64
st_ep_ring_prim_mask:   resq (4 * MS_N_LAYER * 6)
alignb 64
st_ep_ring_repl_mask:   resq (4 * MS_N_LAYER * 6)
alignb 64
st_ep_ring_exp_bytes:   resq (4 * MS_N_LAYER * 6)
alignb 64
st_env_buf:             resb 65536

alignb 64
st_stat_buf:            resb STAT_BUF_SIZE
alignb 64
st_cur_entry:           resb StEntry_size
alignb 64
st_dir_shard:           resb StShard_size
alignb 16
st_path_buf:            resb ST_MAX_PATH_LEN
alignb 16
st_num_buf:             resb 32

section .text
global st_open_shard
global st_close_shard
global st_parse_and_load_shard
global st_load_model_dir
global st_get_layer
global st_print_stats
global st_set_ep_remap
global st_parse_v19_ep_ring_env
global st_set_ep_ring_mode
global st_reset_ep_ring_state
global st_finalize_ep_ring

; ============================================================================
; Internal string & parsing helpers
; ============================================================================

; st_eq_cstr(rdi=ptr, rsi=len, rdx=cstr) -> eax (1 if equal, 0 else)
st_eq_cstr:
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

; st_startswith(rdi=ptr, rsi=len, rdx=cstr_prefix) -> eax (1 if prefix match)
st_startswith:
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

; st_endswith(rdi=ptr, rsi=len, rdx=cstr_suffix) -> eax (1 if suffix match)
st_endswith:
    ; compute len(rdx) -> rcx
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

; st_find_substr(rdi=hay, rsi=hay_len, rdx=needle_cstr) -> rax (ptr to match or 0)
st_find_substr:
    push rbx
    ; compute needle len -> rcx
    xor ecx,ecx
.nlen:
    cmp byte [rdx + rcx],0
    je .nlen_done
    inc rcx
    jmp .nlen
.nlen_done:
    test rcx,rcx
    jz .not_found
    cmp rcx,rsi
    ja .not_found
    mov r8,rsi
    sub r8,rcx                  ; max start index
    xor r9d,r9d                 ; i = 0
.outer:
    cmp r9,r8
    ja .not_found
    xor r10d,r10d               ; j = 0
.inner:
    cmp r10,rcx
    je .found
    mov rax,r9
    add rax,r10
    movzx ebx,byte [rdi + rax]
    cmp bl,byte [rdx + r10]
    jne .next_i
    inc r10
    jmp .inner
.next_i:
    inc r9
    jmp .outer
.found:
    lea rax,[rdi + r9]
    pop rbx
    ret
.not_found:
    xor eax,eax
    pop rbx
    ret

; st_skip_ws(rdi=cur, rsi=end) -> rax (new cur)
st_skip_ws:
    mov rax,rdi
.lp:
    cmp rax,rsi
    jae .done
    movzx ecx,byte [rax]
    cmp cl,' '
    je .adv
    cmp cl,9                    ; \t
    je .adv
    cmp cl,10                   ; \n
    je .adv
    cmp cl,13                   ; \r
    je .adv
    jmp .done
.adv:
    inc rax
    jmp .lp
.done:
    ret

; st_parse_json_str(rdi=cur, rsi=end) -> rax=next_cur (or 0 on err), rdx=str_ptr, rcx=str_len
; Expects byte [rdi] == '"'
st_parse_json_str:
    cmp rdi,rsi
    jae .err
    cmp byte [rdi],'"'
    jne .err
    inc rdi
    mov rdx,rdi                 ; str_ptr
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
    sub rcx,rdx                 ; str_len
    lea rax,[rdi + 1]           ; past closing '"'
    ret
.err:
    xor eax,eax
    xor edx,edx
    xor ecx,ecx
    ret

; st_parse_u64(rdi=cur, rsi=end) -> rax=next_cur, rdx=value (unsigned decimal)
st_parse_u64:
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

; st_skip_json_value(rdi=cur, rsi=end) -> rax=next_cur (or 0 on err)
; Skips any JSON value: object {...}, array [...], string "...", or primitive.
st_skip_json_value:
    call st_skip_ws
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
    ; primitive (number, true, false, null): scan until delimiter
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
    call st_parse_json_str
    ret
.skip_nested:
    xor ecx,ecx                 ; brace/bracket depth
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
; st_open_shard(rdi = path_cstr, rsi = StShard* out) -> rax (0 ok, <0 errno)
; ============================================================================
st_open_shard:
    push rbx
    push r12
    push r13
    mov r12,rdi                 ; path
    mov r13,rsi                 ; StShard*

    ; Zero out StShard
    mov rdi,r13
    xor eax,eax
    mov ecx,8
    rep stosq

    ; openat(AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0)
    mov edi,AT_FDCWD
    mov rsi,r12
    mov edx,O_RDONLY | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .fail
    mov rbx,rax                 ; fd

    ; fstat(fd, &st_stat_buf)
    mov edi,ebx
    lea rsi,[st_stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .fail_close

    mov r12,[st_stat_buf + STAT_ST_SIZE_OFF]
    cmp r12,16
    jb .fail_einval

    ; mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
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

    ; Save mmap base & close fd (mapping persists after close)
    mov [r13 + StShard.base],rax
    mov [r13 + StShard.file_size],r12
    push rax
    mov edi,ebx
    mov eax,SYS_close
    syscall
    pop rax

    ; Read 8-byte little-endian header_len
    mov rcx,[rax]
    lea rdx,[rcx + 8]
    cmp rdx,r12
    ja .fail_unmap

    lea r8,[rax + 8]
    mov [r13 + StShard.header_ptr],r8
    mov [r13 + StShard.header_len],rcx
    lea r9,[rax + rdx]
    mov [r13 + StShard.data_base],r9
    xor eax,eax
    jmp .ret

.fail_unmap:
    mov rdi,[r13 + StShard.base]
    mov rsi,[r13 + StShard.file_size]
    mov eax,SYS_munmap
    syscall
    mov rax,-22                 ; -EINVAL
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
; st_close_shard(rdi = StShard*) -> rax (0 ok, <0 errno)
; ============================================================================
st_close_shard:
    push rbx
    mov rbx,rdi
    mov rdi,[rbx + StShard.base]
    test rdi,rdi
    jz .zero_only
    mov rsi,[rbx + StShard.file_size]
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
; st_get_layer(edi = gpu, esi = layer_idx) -> rax (&g_layers[gpu][layer_idx])
; ============================================================================
st_get_layer:
    imul eax,edi,MS_N_LAYER
    add eax,esi
    imul rax,rax,MuseLayer_size
    lea rdx,[g_layers]
    add rax,rdx
    ret

; st_set_ep_remap(rdi = ptr to u8[62][256] (15872 B), or 0 for contiguous EP8)
st_set_ep_remap:
    mov [g_ep_remap_host],rdi
    ret

; st_set_ep_ring_mode(edi = 0|1|2) -> strict setter (anything > 2 becomes 0)
st_set_ep_ring_mode:
    xor eax,eax
    cmp edi,2
    ja .zero
    mov eax,edi
.zero:
    mov [g_st_ep_ring_mode],eax
    ret

; st_reset_ep_ring_state(void) -> clears ring readiness, layer mask, added bytes, and counts
st_reset_ep_ring_state:
    mov dword [g_st_ep_ring_ready],0
    mov dword [g_st_ep_ring_layers],0
    mov qword [g_st_ep_ring_layer_mask],0
    lea rdi,[g_st_ep_ring_added_bytes]
    xor eax,eax
    mov ecx,ST_MAX_GPUS
    rep stosq
    lea rdi,[st_ep_ring_prim_cnt]
    mov ecx,(4 * MS_N_LAYER * 6 * 2 / 8)
    rep stosq
    lea rdi,[st_ep_ring_repl_cnt]
    mov ecx,(4 * MS_N_LAYER * 6 * 2 / 8)
    rep stosq
    lea rdi,[st_ep_ring_prim_mask]
    mov ecx,(4 * MS_N_LAYER * 6)
    rep stosq
    lea rdi,[st_ep_ring_repl_mask]
    mov ecx,(4 * MS_N_LAYER * 6)
    rep stosq
    lea rdi,[st_ep_ring_exp_bytes]
    mov ecx,(4 * MS_N_LAYER * 6)
    rep stosq
    ret

; st_parse_v19_ep_ring_env(void) -> eax (0 or 1); strictly parses PLASM_V19_EP_RING=0|1
; Invalid values fail closed to 0.
st_parse_v19_ep_ring_env:
    push rbx
    push r12
    mov dword [g_st_ep_ring_mode],0
    mov edi,AT_FDCWD
    lea rsi,[st_s_proc_env]
    mov edx,O_RDONLY | O_CLOEXEC
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .env_ret
    mov ebx,eax
    xor r12d,r12d
.env_rd:
    cmp r12,65534
    jae .env_rd_done
    mov edi,ebx
    lea rsi,[st_env_buf + r12]
    mov edx,65534
    sub rdx,r12
    mov eax,SYS_read
    syscall
    test rax,rax
    jle .env_rd_done
    add r12,rax
    jmp .env_rd
.env_rd_done:
    mov edi,ebx
    mov eax,SYS_close
    syscall
    lea rdi,[st_env_buf]
    mov byte [rdi + r12],0
    mov byte [rdi + r12 + 1],0
    xor ecx,ecx
.env_scan:
    cmp rcx,r12
    jae .env_ret
    cmp byte [rdi + rcx],0
    je .env_adv
    ; Compare prefix "PLASM_V19_EP_RING=" (18 bytes)
    xor edx,edx
.env_cmp:
    movzx eax,byte [st_s_env_ring + rdx]
    test al,al
    jz .env_matched
    mov r8,rcx
    add r8,rdx
    cmp r8,r12
    jae .env_next
    cmp al,byte [rdi + r8]
    jne .env_next
    inc edx
    jmp .env_cmp
.env_matched:
    lea rax,[rdi + rcx]
    add rax,rdx                 ; pointer to value after '='
    ; Strict single-char '0', '1', or '2' followed by NUL; anything else fails closed to 0
    cmp byte [rax],0
    je .env_bad
    cmp byte [rax + 1],0
    jne .env_bad
    movzx edx,byte [rax]
    sub edx,'0'
    cmp edx,2
    ja .env_bad
    mov [g_st_ep_ring_mode],edx
    jmp .env_next
.env_bad:
    mov dword [g_st_ep_ring_mode],0
.env_next:
    cmp rcx,r12
    jae .env_ret
    cmp byte [rdi + rcx],0
    je .env_adv
    inc rcx
    jmp .env_next
.env_adv:
    inc rcx
    jmp .env_scan
.env_ret:
    mov eax,[g_st_ep_ring_mode]
    pop r12
    pop rbx
    ret

; Internal: st_field_to_ring_idx(edi = MuseLayer field_off) -> eax (0..5 or -1)
st_field_to_ring_idx:
    cmp edi,MuseLayer.exp_gate_w
    je .f0
    cmp edi,MuseLayer.exp_gate_s
    je .f1
    cmp edi,MuseLayer.exp_up_w
    je .f2
    cmp edi,MuseLayer.exp_up_s
    je .f3
    cmp edi,MuseLayer.exp_dn_w
    je .f4
    cmp edi,MuseLayer.exp_dn_s
    je .f5
    mov eax,-1
    ret
.f0:
    xor eax,eax
    ret
.f1:
    mov eax,1
    ret
.f2:
    mov eax,2
    ret
.f3:
    mov eax,3
    ret
.f4:
    mov eax,4
    ret
.f5:
    mov eax,5
    ret

; Internal: st_is_ring1_eligible(edi=layer_idx, esi=n_gpus, edx=quant_hint, ecx=field_off)
; Returns eax = field_idx (0..5) if EP Ring-1 128-expert loading applies (mode 1 or 2), else -1.
st_is_ring1_eligible:
    cmp dword [g_st_ep_ring_mode],0
    je .no
    cmp dword [g_st_ep_ring_mode],2
    ja .no
    cmp esi,4
    jne .no
    cmp qword [g_ep_remap_host],0
    jne .no
    cmp edi,1
    jl .no
    cmp edi,60
    jg .no
    cmp edx,MS_QUANT_MXFP4
    jne .no
    mov edi,ecx
    jmp st_field_to_ring_idx
.no:
    mov eax,-1
    ret

; st_finalize_ep_ring(void) -> eax (g_st_ep_ring_ready: 1 iff all 60 L1..60 layers complete)
st_finalize_ep_ring:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov dword [g_st_ep_ring_ready],0
    mov dword [g_st_ep_ring_layers],0
    mov qword [g_st_ep_ring_layer_mask],0

    cmp dword [g_st_ep_ring_mode],0
    je .done
    cmp dword [g_st_ep_ring_mode],2
    ja .done
    cmp dword [g_st_n_gpus],4
    jne .done
    cmp qword [g_ep_remap_host],0
    jne .done

    xor r14d,r14d               ; ring_layers count
    xor r15d,r15d               ; ring_layer_mask (u64)
    mov r12d,1                  ; il = 1..60
.layer_lp:
    cmp r12d,60
    jg .layers_done
    xor ebx,ebx                 ; g = 0..3
.gpu_lp:
    cmp ebx,4
    jge .layer_complete
    mov edi,ebx
    mov esi,r12d
    call st_get_layer
    mov r8,rax                  ; MuseLayer*
    ; Check all 6 MXFP4 pointers non-zero
    cmp qword [r8 + MuseLayer.exp_gate_w],0
    je .layer_next
    cmp qword [r8 + MuseLayer.exp_gate_s],0
    je .layer_next
    cmp qword [r8 + MuseLayer.exp_up_w],0
    je .layer_next
    cmp qword [r8 + MuseLayer.exp_up_s],0
    je .layer_next
    cmp qword [r8 + MuseLayer.exp_dn_w],0
    je .layer_next
    cmp qword [r8 + MuseLayer.exp_dn_s],0
    je .layer_next
    ; Check prim_cnt == 64, repl_cnt == 64, prim_mask == all-1s, repl_mask == all-1s,
    ; AND exact expected MXFP4 per-expert byte lengths (8 MiB weight, 512 KiB scale)
    imul eax,ebx,MS_N_LAYER
    add eax,r12d
    imul eax,eax,6
    xor r13d,r13d               ; f = 0..5
.f_lp:
    cmp r13d,6
    jge .gpu_next
    lea rcx,[rax + r13]
    lea r9,[st_ep_ring_prim_cnt]
    cmp word [r9 + rcx*2],64
    jne .layer_next
    lea r9,[st_ep_ring_repl_cnt]
    cmp word [r9 + rcx*2],64
    jne .layer_next
    lea r9,[st_ep_ring_prim_mask]
    cmp qword [r9 + rcx*8],-1
    jne .layer_next
    lea r9,[st_ep_ring_repl_mask]
    cmp qword [r9 + rcx*8],-1
    jne .layer_next
    mov rdx,ST_RING_EXP_W_BYTES
    test r13d,1
    jz .f_sz_ok
    mov rdx,ST_RING_EXP_S_BYTES
.f_sz_ok:
    lea r9,[st_ep_ring_exp_bytes]
    cmp qword [r9 + rcx*8],rdx
    jne .layer_next
    inc r13d
    jmp .f_lp
.gpu_next:
    inc ebx
    jmp .gpu_lp
.layer_complete:
    inc r14d
    bts r15,r12
.layer_next:
    inc r12d
    jmp .layer_lp
.layers_done:
    mov [g_st_ep_ring_layers],r14d
    mov [g_st_ep_ring_layer_mask],r15
    cmp r14d,60
    jne .done
    mov dword [g_st_ep_ring_ready],1
.done:
    mov eax,[g_st_ep_ring_ready]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: st_classify_tensor(rdi = StEntry*) -> fills .kind, .layer_idx, .expert_idx
; Filters out vision_tower.* / audio_tower.* / multimodal projectors.
; Matches exact /mnt/model/Muse-Spark-Open-816B-A42B-Quark-MXFP4 tensor names.
; ============================================================================
st_classify_tensor:
    push rbx
    push r12
    push r13
    push r14
    mov rbx,rdi
    mov dword [rbx + StEntry.kind],TK_SKIP
    mov dword [rbx + StEntry.layer_idx],-1
    mov dword [rbx + StEntry.expert_idx],-1

    mov r12,[rbx + StEntry.name_ptr]
    mov r13,[rbx + StEntry.name_len]

    ; Filter out multimodal vision/audio towers immediately
    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_vision_tower]
    call st_startswith
    test eax,eax
    jnz .done

    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_audio_tower]
    call st_startswith
    test eax,eax
    jnz .done

    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_model_vision]
    call st_startswith
    test eax,eax
    jnz .done

    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_model_audio]
    call st_startswith
    test eax,eax
    jnz .done

    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_model_mm]
    call st_startswith
    test eax,eax
    jnz .done

    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_mm_proj]
    call st_startswith
    test eax,eax
    jnz .done

    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_audio_proj]
    call st_startswith
    test eax,eax
    jnz .done

    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_vision_proj]
    call st_startswith
    test eax,eax
    jnz .done

    ; Check language-model layer prefixes:
    ; "model.language_model.layers." (28B), "model.layers." (13B), "layers." (7B)
    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_lm_layers]
    call st_startswith
    test eax,eax
    jz .chk_m_layers
    lea rdi,[r12 + 28]
    jmp .parse_layer_idx

.chk_m_layers:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_m_layers]
    call st_startswith
    test eax,eax
    jz .chk_bare_layers
    lea rdi,[r12 + 13]
    jmp .parse_layer_idx

.chk_bare_layers:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_layers_dot]
    call st_startswith
    test eax,eax
    jz .chk_global
    lea rdi,[r12 + 7]
    jmp .parse_layer_idx

.chk_global:
    ; --- Global text tensors (exact match) ---
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_lm_embed]
    call st_eq_cstr
    test eax,eax
    jnz .set_embed
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_m_embed]
    call st_eq_cstr
    test eax,eax
    jz .chk_lm
.set_embed:
    mov dword [rbx + StEntry.kind],TK_EMBED_TOKENS
    jmp .done

.chk_lm:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_lm_head]
    call st_eq_cstr
    test eax,eax
    jnz .set_lm
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_lm_lm_head]
    call st_eq_cstr
    test eax,eax
    jz .chk_fnorm
.set_lm:
    mov dword [rbx + StEntry.kind],TK_LM_HEAD
    jmp .done

.chk_fnorm:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_lm_norm]
    call st_eq_cstr
    test eax,eax
    jnz .set_fnorm
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_m_norm]
    call st_eq_cstr
    test eax,eax
    jz .done
.set_fnorm:
    mov dword [rbx + StEntry.kind],TK_FINAL_NORM
    jmp .done

.parse_layer_idx:
    ; Parse layer index right after layers. prefix; require trailing '.'
    lea rsi,[r12 + r13]
    call st_parse_u64
    cmp rax,rsi
    jae .done
    cmp byte [rax],'.'
    jne .done
    cmp rdx,MS_N_LAYER
    jae .done
    mov [rbx + StEntry.layer_idx],edx

    ; Match mlp.experts.post_expert_norm.weight BEFORE the mlp.experts.<E>. digit parser
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_post_exp_ln]
    call st_endswith
    test eax,eax
    jz .chk_is_expert
    mov dword [rbx + StEntry.kind],TK_POST_EXP_NORM
    jmp .done

.chk_is_expert:
    ; Check if this is an expert tensor ("experts.")
    mov rdi,r12
    mov rsi,r13
    lea rdx,[p_experts_dot]
    call st_find_substr
    test rax,rax
    jnz .is_expert

    ; --- Per-layer non-expert tensors ---
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_input_ln]
    call st_endswith
    test eax,eax
    jz .c_pre_ffn
    mov dword [rbx + StEntry.kind],TK_INPUT_NORM
    jmp .done

.c_pre_ffn:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_pre_ffn_ln]
    call st_endswith
    test eax,eax
    jz .c_post_ffn
    mov dword [rbx + StEntry.kind],TK_PRE_FFN_NORM
    jmp .done

.c_post_ffn:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_post_ffn_ln]
    call st_endswith
    test eax,eax
    jz .c_pre_exp_ln
    mov dword [rbx + StEntry.kind],TK_POST_FFN_NORM
    jmp .done

.c_pre_exp_ln:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_pre_exp_ln]
    call st_endswith
    test eax,eax
    jz .c_rga
    mov dword [rbx + StEntry.kind],TK_PRE_EXP_NORM
    jmp .done

.c_rga:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_res_gate_attn]
    call st_endswith
    test eax,eax
    jz .c_rgf
    mov dword [rbx + StEntry.kind],TK_RES_GATE_ATTN
    jmp .done

.c_rgf:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_res_gate_ffn]
    call st_endswith
    test eax,eax
    jz .c_qproj
    mov dword [rbx + StEntry.kind],TK_RES_GATE_FFN
    jmp .done

.c_qproj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_q_proj]
    call st_endswith
    test eax,eax
    jz .c_kproj
    mov dword [rbx + StEntry.kind],TK_Q_PROJ
    jmp .done

.c_kproj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_k_proj]
    call st_endswith
    test eax,eax
    jz .c_vproj
    mov dword [rbx + StEntry.kind],TK_K_PROJ
    jmp .done

.c_vproj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_v_proj]
    call st_endswith
    test eax,eax
    jz .c_agproj
    mov dword [rbx + StEntry.kind],TK_V_PROJ
    jmp .done

.c_agproj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_attn_gate_proj]
    call st_endswith
    test eax,eax
    jz .c_oproj
    mov dword [rbx + StEntry.kind],TK_ATTN_GATE_PROJ
    jmp .done

.c_oproj:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_o_proj]
    call st_endswith
    test eax,eax
    jz .c_router_w
    mov dword [rbx + StEntry.kind],TK_O_PROJ
    jmp .done

.c_router_w:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_router_w]
    call st_endswith
    test eax,eax
    jz .c_router_b
    mov dword [rbx + StEntry.kind],TK_ROUTER_W
    jmp .done

.c_router_b:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_router_bias]
    call st_endswith
    test eax,eax
    jz .c_pre_ep
    mov dword [rbx + StEntry.kind],TK_ROUTER_BIAS
    jmp .done

.c_pre_ep:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_pre_exp_proj]
    call st_endswith
    test eax,eax
    jz .c_post_ep
    mov dword [rbx + StEntry.kind],TK_PRE_EXP_PROJ
    jmp .done

.c_post_ep:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_post_exp_proj]
    call st_endswith
    test eax,eax
    jz .done
    mov dword [rbx + StEntry.kind],TK_POST_EXP_PROJ
    jmp .done

.is_expert:
    ; Check if right after "experts." (8 bytes) is a digit (per-expert) or letter (fused)
    lea rdi,[rax + 8]
    lea rsi,[r12 + r13]
    cmp rdi,rsi
    jae .done
    movzx ecx,byte [rdi]
    sub ecx,'0'
    cmp ecx,9
    ja .exp_fused
    call st_parse_u64
    cmp rdx,MS_N_EXPERT
    jae .done
    mov [rbx + StEntry.expert_idx],edx
.exp_fused:
    ; Distinguish gate_proj (0) vs up_proj (1) vs down_proj (2)
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_gate_proj]
    call st_find_substr
    test rax,rax
    jnz .exp_is_gate

    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_up_proj]
    call st_find_substr
    test rax,rax
    jnz .exp_is_up

    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_down_proj]
    call st_find_substr
    test rax,rax
    jz .done
    mov r14d,2                  ; 2 = down_proj
    jmp .exp_chk_suffix

.exp_is_gate:
    xor r14d,r14d               ; 0 = gate_proj
    jmp .exp_chk_suffix
.exp_is_up:
    mov r14d,1                  ; 1 = up_proj

.exp_chk_suffix:
    ; Check .weight_scale_2 first (NVFP4 global scale)
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_weight_scale_2]
    call st_endswith
    test eax,eax
    jz .exp_chk_s1
    cmp r14d,0
    je .set_gate_gs
    cmp r14d,1
    je .set_up_gs
    mov dword [rbx + StEntry.kind],TK_EXP_DN_GS
    jmp .done
.set_gate_gs:
    mov dword [rbx + StEntry.kind],TK_EXP_GATE_GS
    jmp .done
.set_up_gs:
    mov dword [rbx + StEntry.kind],TK_EXP_UP_GS
    jmp .done

.exp_chk_s1:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_weight_scale]
    call st_endswith
    test eax,eax
    jz .exp_chk_w
    cmp r14d,0
    je .set_gate_s
    cmp r14d,1
    je .set_up_s
    mov dword [rbx + StEntry.kind],TK_EXP_DN_S
    jmp .done
.set_gate_s:
    mov dword [rbx + StEntry.kind],TK_EXP_GATE_S
    jmp .done
.set_up_s:
    mov dword [rbx + StEntry.kind],TK_EXP_UP_S
    jmp .done

.exp_chk_w:
    mov rdi,r12
    mov rsi,r13
    lea rdx,[s_dot_weight]
    call st_endswith
    test eax,eax
    jz .done
    cmp r14d,0
    je .set_gate_w
    cmp r14d,1
    je .set_up_w
    mov dword [rbx + StEntry.kind],TK_EXP_DN_W
    jmp .done
.set_gate_w:
    mov dword [rbx + StEntry.kind],TK_EXP_GATE_W
    jmp .done
.set_up_w:
    mov dword [rbx + StEntry.kind],TK_EXP_UP_W

.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Internal: VRAM upload helpers
; ============================================================================

; st_upload_replicated(rdi=src, rsi=byte_len, edx=n_gpus, rcx=out_va_array_or_0, r8d=layer_idx, r9d=field_off)
; If layer_idx >= 0, writes VA into g_layers[g][layer_idx] + field_off.
; Otherwise writes VA into out_va_array[g].
st_upload_replicated:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; src
    mov r13,rsi                 ; byte_len
    mov r14d,edx                ; n_gpus
    mov r15,rcx                 ; out_va_array
    mov ebx,r8d                 ; layer_idx
    mov ebp,r9d                 ; field_off

    xor ecx,ecx                 ; g = 0
.lp:
    cmp ecx,r14d
    jge .ok
    cmp dword [g_st_dry_run],0
    jne .dry_rep
    push rcx
    mov edi,ecx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err

    ; Copy src -> VRAM VA
    push rcx
    push rax
    mov rdi,rax
    mov rsi,r12
    mov rcx,r13
    rep movsb
    pop rax
    pop rcx
    jmp .acct_rep
.dry_rep:
    mov eax,1
.acct_rep:
    add [g_st_vram_bytes],r13
    lea r8,[g_st_vram_per_gpu]
    add [r8 + rcx*8],r13

    test ebx,ebx
    js .store_global
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    call st_get_layer
    pop rdx                     ; va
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

; st_upload_tp_col(rdi=src, rsi=total_bytes, edx=n_gpus, rcx=out_arr, r8d=layer_idx, r9d=field_off)
; Contiguous equal slice per GPU: GPU g gets [g * chunk .. (g+1) * chunk).
; Used for QKV proj, LM head, and fused EP8 experts!
st_upload_tp_col:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; src
    mov eax,edx                 ; n_gpus
    mov r14d,edx
    mov r15,rcx                 ; out_arr
    mov ebx,r8d                 ; layer_idx
    mov ebp,r9d                 ; field_off

    ; chunk_bytes = total_bytes / n_gpus
    mov rax,rsi
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov r13,rax                 ; chunk_bytes

    xor ecx,ecx                 ; g = 0
.lp:
    cmp ecx,r14d
    jge .ok
    cmp dword [g_st_dry_run],0
    jne .dry_col
    push rcx
    mov edi,ecx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rcx
    test rax,rax
    jz .err

    ; Copy src + g*chunk_bytes -> VRAM VA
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
    jmp .acct_col
.dry_col:
    mov eax,1
.acct_col:
    add [g_st_vram_bytes],r13
    lea r8,[g_st_vram_per_gpu]
    add [r8 + rcx*8],r13

    test ebx,ebx
    js .store_global
    push rcx
    push rax
    mov edi,ecx
    mov esi,ebx
    call st_get_layer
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

; st_upload_qkvg_slice(rdi=src, rsi=total_bytes, edx=n_gpus, rcx=full_slice_off, r8d=layer_idx, r9d=field_off)
; Packs TP-sharded Q|K|V|AttnGate projections into a single contiguous per-GPU
; MuseLayer.qkvg_proj ([2304, 8192] BF16 in TP8; [4608, 8192] BF16 in TP4) allocated
; lazily on whichever of {q_proj, k_proj, v_proj, attn_gate_proj} arrives first,
; while also storing the exact sub-slice VA into MuseLayer.<field_off> for zero-extra-VRAM
; backwards compatibility.
st_upload_qkvg_slice:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    ; [rsp+0] = sub_off (per-GPU byte offset inside qkvg_proj)
    ; [rsp+8] = fused_per_gpu (total per-GPU bytes of qkvg_proj)
    ; [rsp+16] = layer_idx (qword)
    ; [rsp+24] = field_off (qword)

    mov r12,rdi                 ; src
    mov r14d,edx                ; n_gpus
    mov [rsp+16],r8             ; layer_idx
    mov [rsp+24],r9             ; field_off

    ; chunk_bytes = total_bytes / n_gpus
    mov rax,rsi
    xor edx,edx
    mov r15d,r14d
    div r15
    mov r13,rax                 ; chunk_bytes

    ; sub_off = full_slice_off / n_gpus
    mov rax,rcx
    xor edx,edx
    div r15
    mov [rsp+0],rax

    ; fused_per_gpu = ((8192 + 1024 + 1024 + 8192) * MS_HIDDEN * 2) / n_gpus
    mov rax,(18432 * MS_HIDDEN * 2)
    xor edx,edx
    div r15
    mov [rsp+8],rax

    xor ebx,ebx                 ; g = 0
.lp:
    cmp ebx,r14d
    jge .ok

    mov edi,ebx
    mov esi,[rsp+16]
    call st_get_layer
    mov rbp,rax                 ; MuseLayer*
    mov r15,[rbp + MuseLayer.qkvg_proj]
    test r15,r15
    jnz .have_fused

    ; Lazy-allocate contiguous [QKVG_PER_GPU, 8192] BF16 buffer on GPU g
    cmp dword [g_st_dry_run],0
    jne .dry_qkvg
    mov edi,ebx
    mov rsi,[rsp+8]
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov r15,rax
    jmp .acct_qkvg
.dry_qkvg:
    mov r15d,1
.acct_qkvg:
    mov [rbp + MuseLayer.qkvg_proj],r15
    mov rax,[rsp+8]
    add [g_st_vram_bytes],rax
    lea r8,[g_st_vram_per_gpu]
    add [r8 + rbx*8],rax

.have_fused:
    ; Sub-slice VA = qkvg_proj + sub_off; store into legacy MuseLayer.<field_off>
    mov rdi,r15
    add rdi,[rsp+0]
    mov rdx,[rsp+24]
    mov [rbp + rdx],rdi

    cmp dword [g_st_dry_run],0
    jne .next

    ; Copy src + g*chunk_bytes -> qkvg_proj + sub_off
    mov rax,rbx
    imul rax,r13
    lea rsi,[r12 + rax]
    mov rcx,r13
    rep movsb

.next:
    inc ebx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; st_upload_router_preexp_slice(rdi=src, rsi=total_bytes, edx=n_gpus, ecx=is_router, r8d=layer_idx)
; Packs replicated Router (BF16 [256, 8192], converted F32 -> RNE BF16) and
; REPLICATED Pre-Expert projection (BF16 [4096, 8192]) into a single
; contiguous per-GPU MuseLayer.router_preexp_proj ([4352, 8192] BF16 = 68 MiB)
; allocated lazily on whichever of {router_w, pre_expert_proj} arrives first.
; Eliminates AllGather #9 completely!
; is_router = 1: converts F32 src -> RNE BF16 into rows 0..255 (+0) on every GPU.
; is_router = 0: copies full BF16 [4096, 8192] into rows 256..4351 (+256*8192*2) on
; every GPU and stores that exact sub-slice VA into
; MuseLayer.pre_expert_proj (zero extra VRAM for pre_expert_proj).
st_upload_router_preexp_slice:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    ; [rsp+0] = total_bytes (router_w F32 or pre_expert_proj BF16)
    ; [rsp+8] = fused_per_gpu (total per-GPU bytes of router_preexp_proj)
    ; [rsp+16] = layer_idx (qword)
    ; [rsp+24] = is_router (qword)

    mov r12,rdi                 ; src
    mov r13,rsi                 ; total_bytes
    mov r14d,edx                ; n_gpus
    mov [rsp+16],r8             ; layer_idx
    mov [rsp+24],rcx            ; is_router

    test ecx,ecx
    jnz .rp_router_len
    mov rax,r13
    xor edx,edx
    mov r15d,r14d
    div r15
    mov r13,rax                 ; chunk_bytes = total_bytes / n_gpus
    jmp .rp_calc_fused
.rp_router_len:
    mov r13,rsi                 ; total_bytes of router_w (F32 [256, 8192])
.rp_calc_fused:
    mov [rsp+0],r13

    ; fused_per_gpu = (MS_N_EXPERT * MS_HIDDEN * 2) + (MS_MOE_HIDDEN * MS_HIDDEN * 2) / n_gpus
    mov rax,(MS_MOE_HIDDEN * MS_HIDDEN * 2)
    xor edx,edx
    mov r15d,r14d
    div r15
    add rax,(MS_N_EXPERT * MS_HIDDEN * 2)
    mov [rsp+8],rax

    xor ebx,ebx                 ; g = 0
.lp:
    cmp ebx,r14d
    jge .ok

    mov edi,ebx
    mov esi,[rsp+16]
    call st_get_layer
    mov rbp,rax                 ; MuseLayer*
    mov r15,[rbp + MuseLayer.router_preexp_proj]
    test r15,r15
    jnz .have_fused

    ; Lazy-allocate contiguous [256 + pre_exp_per_gpu, 8192] BF16 buffer on GPU g
    cmp dword [g_st_dry_run],0
    jne .dry_rp
    mov edi,ebx
    mov rsi,[rsp+8]
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov r15,rax
    jmp .acct_rp
.dry_rp:
    mov r15d,1
.acct_rp:
    mov [rbp + MuseLayer.router_preexp_proj],r15
    mov rax,[rsp+8]
    add [g_st_vram_bytes],rax
    lea r8,[g_st_vram_per_gpu]
    add [r8 + rbx*8],rax

.have_fused:
    cmp qword [rsp+24],0
    jne .do_router_copy

    ; --- Pre-expert slice: dst = router_preexp_proj + 256 * MS_HIDDEN * 2 ---
    mov rdi,r15
    add rdi,(MS_N_EXPERT * MS_HIDDEN * 2)
    mov [rbp + MuseLayer.pre_expert_proj],rdi

    cmp dword [g_st_dry_run],0
    jne .next

    ; Copy TP-sharded slice g * chunk_bytes -> router_preexp_proj + 256*8192*2
    mov rsi,rbx
    imul rsi,r13
    add rsi,r12
    mov rcx,r13
    rep movsb
    jmp .next

.do_router_copy:
    cmp dword [g_st_dry_run],0
    jne .next

    ; If source is already BF16 (256*8192*2 bytes), copy directly; otherwise F32 -> RNE BF16
    mov rdi,r15
    mov rsi,r12
    cmp r13,(MS_N_EXPERT * MS_HIDDEN * 2)
    jne .cvt_f32_bf16
    mov rcx,r13
    rep movsb
    jmp .next

.cvt_f32_bf16:
    ; Convert rcx = total_bytes / 4 IEEE-754 F32 elements -> RNE BF16 into [rdi]
    mov rcx,r13
    shr rcx,2
    test rcx,rcx
    jz .next
.cvt_lp:
    mov eax,[rsi]
    mov edx,eax
    shr edx,16
    and edx,1
    add edx,0x7FFF
    add eax,edx
    shr eax,16
    mov [rdi],ax
    add rsi,4
    add rdi,2
    dec rcx
    jnz .cvt_lp

.next:
    inc ebx
    jmp .lp
.ok:
    xor eax,eax
    jmp .ret
.err:
    mov rax,-12
.ret:
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; st_upload_tp_row(rdi=StEntry*, esi=n_gpus, edx=field_off)
; Row-parallel (column-sharded) 2D matrix [rows, cols]:
; GPU g gets all `rows`, columns [g*cols_per_gpu .. (g+1)*cols_per_gpu).
; Used for self_attn.o_proj.weight [8192, 8192] -> [8192, 1024] per GPU (TP8).
st_upload_tp_row:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,32
    ; [rsp+0] = rows
    ; [rsp+8] = full_row_bytes
    ; [rsp+16] = shard_row_bytes
    ; [rsp+24] = field_off

    mov r12,rdi                 ; StEntry*
    mov r14d,esi                ; n_gpus
    mov [rsp+24],rdx            ; field_off

    mov rax,[r12 + StEntry.shape + 0]   ; rows
    test rax,rax
    jz .ok
    mov [rsp+0],rax
    mov rcx,rax
    mov rax,[r12 + StEntry.byte_len]
    xor edx,edx
    div rcx                     ; full_row_bytes = byte_len / rows
    mov [rsp+8],rax
    xor edx,edx
    mov ecx,r14d
    div rcx                     ; shard_row_bytes = full_row_bytes / n_gpus
    mov [rsp+16],rax

    mov r13,rax
    imul r13,[rsp+0]            ; per_gpu_bytes = rows * shard_row_bytes

    xor ebx,ebx                 ; g = 0
.gpu_lp:
    cmp ebx,r14d
    jge .ok

    cmp dword [g_st_dry_run],0
    jne .dry_row
    mov edi,ebx
    mov rsi,r13
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax,rax
    jz .err
    mov r15,rax                 ; dst_base
    jmp .acct_row
.dry_row:
    mov r15d,1
.acct_row:
    add [g_st_vram_bytes],r13
    lea r8,[g_st_vram_per_gpu]
    add [r8 + rbx*8],r13

    ; Store VA into g_layers[g][layer_idx] + field_off
    mov edi,ebx
    mov esi,[r12 + StEntry.layer_idx]
    call st_get_layer
    mov rdx,[rsp+24]
    mov [rax + rdx],r15

    cmp dword [g_st_dry_run],0
    jne .row_done

    ; Copy rows strided: for r in 0..rows-1
    mov rbp,[rsp+0]             ; remaining rows
    mov r8,[r12 + StEntry.src_ptr]
    mov rax,rbx
    imul rax,[rsp+16]
    add r8,rax                  ; src_row_ptr = src + g * shard_row_bytes
    mov r9,r15                  ; dst_row_ptr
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
    add rsp,32
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; st_upload_ep_expert(rdi=StEntry*, esi=n_gpus, edx=field_off, ecx=quant_hint)
; Handles BOTH fused [256, ...] and per-expert experts.<E>.* tensors!
st_upload_ep_expert:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24                  ; [rsp+0]=ring_fidx (d), [rsp+8]=owner_gpu (d), [rsp+12]=local_e (d), [rsp+16]=base_va (q)
    mov r12,rdi                 ; StEntry*
    mov r14d,esi                ; n_gpus
    mov ebp,edx                 ; field_off
    mov r15d,ecx                ; quant_hint (MS_QUANT_*)

    ; Check EP Ring-1 eligibility (TP4, contiguous EP, L1..60, MXFP4, 6 gate/up/dn w/s tensors)
    mov edi,[r12 + StEntry.layer_idx]
    mov esi,r14d
    mov edx,r15d
    mov ecx,ebp
    call st_is_ring1_eligible
    mov [rsp + 0],eax           ; -1 if baseline 64-expert, else 0..5

    ; Update quant_type metadata across GPUs (upgrade BF16->MXFP4->NVFP4)
    xor ebx,ebx
.qt_lp:
    cmp ebx,r14d
    jge .qt_done
    mov edi,ebx
    mov esi,[r12 + StEntry.layer_idx]
    call st_get_layer
    cmp r15d,[rax + MuseLayer.quant_type]
    jbe .qt_next
    mov [rax + MuseLayer.quant_type],r15d
.qt_next:
    inc ebx
    jmp .qt_lp
.qt_done:

    mov eax,[r12 + StEntry.expert_idx]
    test eax,eax
    js .fused_all

    ; --- Per-expert EP sharding (Profile-Guided EP8 remap if g_ep_remap_host!=0 & n_gpus==8, else Contiguous) ---
    cmp eax,MS_N_EXPERT
    jae .err_inval
    mov ecx,MS_N_EXPERT
    mov eax,ecx
    xor edx,edx
    div r14d
    mov r13d,eax                ; exp_per_gpu (32 for EP8, 64 for EP4)

    ; EP Ring-1 128-expert host-read-at-load-time path (TP4, contiguous EP, L1..60 MXFP4)
    cmp dword [rsp + 0],0
    jge .per_exp_ring1

    mov rax,[g_ep_remap_host]
    test rax,rax
    jz .per_exp_contig
    cmp r14d,8
    jne .per_exp_contig
    mov ecx,[r12 + StEntry.layer_idx]
    shl ecx,8
    add ecx,[r12 + StEntry.expert_idx]
    movzx eax,byte [rax + rcx]  ; entry = (owner_gpu << 5) | local_e
    mov ebx,eax
    shr ebx,5                   ; owner_gpu (0..7)
    mov r15d,eax
    and r15d,31                 ; local_e (0..31)
    jmp .per_exp_have_dest
.per_exp_contig:
    mov eax,[r12 + StEntry.expert_idx]
    xor edx,edx
    div r13d
    mov ebx,eax                 ; owner_gpu = E / exp_per_gpu
    mov r15d,edx                ; local_e = E % exp_per_gpu
.per_exp_have_dest:

    mov edi,ebx
    mov esi,[r12 + StEntry.layer_idx]
    call st_get_layer
    mov r8,rax                  ; MuseLayer*
    mov rax,[r8 + rbp]          ; existing VRAM base?
    test rax,rax
    jnz .have_buf

    ; Lazy-allocate contiguous [exp_per_gpu, byte_len] buffer on owner_gpu
    mov rsi,[r12 + StEntry.byte_len]
    mov eax,r13d
    imul rsi,rax
    cmp dword [g_st_dry_run],0
    jne .dry_ep
    push r8
    push rsi
    mov edi,ebx
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rsi
    pop r8
    test rax,rax
    jz .err
    jmp .acct_ep
.dry_ep:
    mov eax,1
.acct_ep:
    mov [r8 + rbp],rax
    add [g_st_vram_bytes],rsi
    lea r9,[g_st_vram_per_gpu]
    add [r9 + rbx*8],rsi

.have_buf:
    cmp dword [g_st_dry_run],0
    jne .ep_done
    ; Copy single expert into base + local_e * byte_len
    mov rcx,[r12 + StEntry.byte_len]
    mov rdx,r15
    imul rdx,rcx
    lea rdi,[rax + rdx]
    mov rsi,[r12 + StEntry.src_ptr]
    rep movsb
.ep_done:
    xor eax,eax
    jmp .ret

.per_exp_ring1:
    ; Validate non-zero expert tensor byte_len
    cmp qword [r12 + StEntry.byte_len],0
    je .err_inval
    ; owner_gpu = E / 64 (0..3), local_e = E % 64 (0..63)
    mov eax,[r12 + StEntry.expert_idx]
    mov ebx,eax
    shr ebx,6                   ; owner_gpu (0..3)
    and eax,63                  ; local_e (0..63)
    mov [rsp + 8],ebx           ; save owner_gpu
    mov [rsp + 12],eax          ; save local_e

    ; Pass 0: primary dest_gpu = owner_gpu, phys_id = local_e (0..63)
    ; Pass 1: replica dest_gpu = (owner_gpu + 1) & 3, phys_id = 64 + local_e (64..127)
    xor r13d,r13d               ; pass = 0 (primary), 1 (replica)
.ring_per_pass:
    cmp r13d,2
    jge .ep_done
    mov ebx,[rsp + 8]           ; owner_gpu
    mov r15d,[rsp + 12]         ; local_e
    test r13d,r13d
    jz .ring_per_dest_ok
    inc ebx
    and ebx,3                   ; next_gpu = (owner_gpu + 1) & 3
    add r15d,64                 ; phys_id = 64 + local_e (64..127)
.ring_per_dest_ok:
    mov edi,ebx
    mov esi,[r12 + StEntry.layer_idx]
    call st_get_layer
    mov r8,rax                  ; MuseLayer*
    mov rax,[r8 + rbp]          ; existing 128-expert VRAM base?
    test rax,rax
    jnz .ring_per_have_buf

    ; Lazy-allocate contiguous [128, byte_len] buffer on dest_gpu (64 primary + 64 replica)
    mov rsi,[r12 + StEntry.byte_len]
    shl rsi,7                   ; 128 * byte_len (u64)
    cmp dword [g_st_dry_run],0
    jne .ring_per_dry
    push r8
    push rsi
    mov edi,ebx
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rsi
    pop r8
    test rax,rax
    jz .err
    jmp .ring_per_acct
.ring_per_dry:
    mov eax,1
.ring_per_acct:
    mov [r8 + rbp],rax
    add [g_st_vram_bytes],rsi
    lea r9,[g_st_vram_per_gpu]
    add [r9 + rbx*8],rsi
    mov rdx,rsi
    shr rdx,1                   ; added_bytes = 64 * byte_len
    lea r9,[g_st_ep_ring_added_bytes]
    add [r9 + rbx*8],rdx
    ; Record allocated per-expert byte_len for consistency & finalize verification
    imul ecx,ebx,MS_N_LAYER
    add ecx,[r12 + StEntry.layer_idx]
    imul ecx,ecx,6
    add ecx,[rsp + 0]
    mov rdx,[r12 + StEntry.byte_len]
    lea r9,[st_ep_ring_exp_bytes]
    mov [r9 + rcx*8],rdx

.ring_per_have_buf:
    ; Verify per-expert byte_len matches allocated slot stride (prevents OOB on corrupt shards!)
    imul ecx,ebx,MS_N_LAYER
    add ecx,[r12 + StEntry.layer_idx]
    imul ecx,ecx,6
    add ecx,[rsp + 0]
    mov rdx,[r12 + StEntry.byte_len]
    lea r9,[st_ep_ring_exp_bytes]
    cmp [r9 + rcx*8],rdx
    jne .err_inval
    ; Update primary/replica count AND 64-bit slot bitmask bit (local_e = id & 63)
    mov edx,[rsp + 12]          ; local_e in 0..63 (zero-extended in rdx)
    test r13d,r13d
    jnz .ring_per_inc_repl
    lea r9,[st_ep_ring_prim_cnt]
    inc word [r9 + rcx*2]
    lea r9,[st_ep_ring_prim_mask]
    bts qword [r9 + rcx*8],rdx
    jmp .ring_per_copy
.ring_per_inc_repl:
    lea r9,[st_ep_ring_repl_cnt]
    inc word [r9 + rcx*2]
    lea r9,[st_ep_ring_repl_mask]
    bts qword [r9 + rcx*8],rdx
.ring_per_copy:
    cmp dword [g_st_dry_run],0
    jne .ring_per_next
    ; Direct host-to-VRAM write: base + phys_id * byte_len (64-bit exact!)
    mov rcx,[r12 + StEntry.byte_len]
    mov edx,r15d
    imul rdx,rcx
    lea rdi,[rax + rdx]
    mov rsi,[r12 + StEntry.src_ptr]
    rep movsb
.ring_per_next:
    inc r13d
    jmp .ring_per_pass

.fused_all:
    ; Fused [256, ...] tensor -> Contiguous EP sharding per GPU:
    ; GPU g gets global experts [g * exp_per_gpu .. (g+1) * exp_per_gpu - 1]
    cmp dword [rsp + 0],0
    jge .fused_ring1

    mov rax,[r12 + StEntry.byte_len]
    xor edx,edx
    mov ecx,r14d
    div rcx
    mov r15,rax                 ; r15 = chunk_bytes = total_bytes / n_gpus

    xor ebx,ebx                 ; g = 0..n_gpus-1
.fused_gpu_lp:
    cmp ebx,r14d
    jge .fused_gpu_done

    mov edi,ebx
    mov esi,[r12 + StEntry.layer_idx]
    call st_get_layer
    mov r8,rax                  ; MuseLayer*

    mov rsi,r15                 ; chunk_bytes
    cmp dword [g_st_dry_run],0
    jne .fused_dry
    push r8
    push rsi
    mov edi,ebx
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rsi
    pop r8
    test rax,rax
    jz .err
    jmp .fused_acct
.fused_dry:
    mov eax,1
.fused_acct:
    mov [r8 + rbp],rax
    add [g_st_vram_bytes],rsi
    lea r9,[g_st_vram_per_gpu]
    add [r9 + rbx*8],rsi

    cmp dword [g_st_dry_run],0
    jne .fused_next_gpu

    ; If EP8 remap is active (g_ep_remap_host != 0 && n_gpus == 8), defer copy until all 8 GPU buffers exist
    cmp qword [g_ep_remap_host],0
    je .fused_copy_contig
    cmp r14d,8
    je .fused_next_gpu

.fused_copy_contig:
    ; Copy contiguous chunk g * chunk_bytes
    mov rdi,rax
    mov rsi,rbx
    imul rsi,r15
    add rsi,[r12 + StEntry.src_ptr]
    mov rcx,r15
    rep movsb

.fused_next_gpu:
    inc ebx
    jmp .fused_gpu_lp

.fused_ring1:
    ; Fused [256, ...] EP Ring-1 host-read-at-load-time (TP4, L1..60 MXFP4):
    ; GPU g allocates 2*chunk_bytes (128 experts):
    ;   [0..63]   <- host src_ptr + g * chunk_bytes
    ;   [64..127] <- host src_ptr + ((g + 3) & 3) * chunk_bytes
    mov rax,[r12 + StEntry.byte_len]
    test rax,rax
    jz .err_inval
    test rax,255
    jnz .err_inval
    shr rax,2
    mov r15,rax                 ; r15 = chunk_bytes (64 experts)

    xor ebx,ebx                 ; g = 0..3
.fring_gpu_lp:
    cmp ebx,4
    jge .ep_done

    mov edi,ebx
    mov esi,[r12 + StEntry.layer_idx]
    call st_get_layer
    mov r8,rax                  ; MuseLayer*

    lea rsi,[r15 + r15]         ; alloc_bytes = 2 * chunk_bytes (128 experts)
    cmp dword [g_st_dry_run],0
    jne .fring_dry
    push r8
    push rsi
    mov edi,ebx
    mov edx,KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    pop rsi
    pop r8
    test rax,rax
    jz .err
    jmp .fring_acct
.fring_dry:
    mov eax,1
.fring_acct:
    mov [r8 + rbp],rax
    mov [rsp + 16],rax          ; save base_va
    add [g_st_vram_bytes],rsi
    lea r9,[g_st_vram_per_gpu]
    add [r9 + rbx*8],rsi
    lea r9,[g_st_ep_ring_added_bytes]
    add [r9 + rbx*8],r15        ; added_bytes = chunk_bytes (64 replica experts)

    ; Record 64 primary + 64 replica experts, all-ones 64-bit masks, and per-expert byte_len
    imul ecx,ebx,MS_N_LAYER
    add ecx,[r12 + StEntry.layer_idx]
    imul ecx,ecx,6
    add ecx,[rsp + 0]
    lea r9,[st_ep_ring_prim_cnt]
    add word [r9 + rcx*2],64
    lea r9,[st_ep_ring_repl_cnt]
    add word [r9 + rcx*2],64
    lea r9,[st_ep_ring_prim_mask]
    mov qword [r9 + rcx*8],-1
    lea r9,[st_ep_ring_repl_mask]
    mov qword [r9 + rcx*8],-1
    mov rdx,r15
    shr rdx,6                   ; exp_bytes = chunk_bytes / 64 = total_bytes / 256
    lea r9,[st_ep_ring_exp_bytes]
    mov [r9 + rcx*8],rdx

    cmp dword [g_st_dry_run],0
    jne .fring_next

    ; 1. Primary half [0..63]: host src_ptr + g * chunk_bytes -> base_va + 0
    mov rdi,[rsp + 16]
    mov rsi,rbx
    imul rsi,r15
    add rsi,[r12 + StEntry.src_ptr]
    mov rcx,r15
    rep movsb

    ; 2. Replica half [64..127]: host src_ptr + prev * chunk_bytes -> base_va + chunk_bytes
    mov rdi,[rsp + 16]
    add rdi,r15
    lea edx,[ebx + 3]
    and edx,3                   ; prev = (g + 3) & 3
    mov rsi,rdx
    imul rsi,r15
    add rsi,[r12 + StEntry.src_ptr]
    mov rcx,r15
    rep movsb

.fring_next:
    inc ebx
    jmp .fring_gpu_lp

.fused_gpu_done:
    cmp dword [g_st_dry_run],0
    jne .ep_done
    cmp qword [g_ep_remap_host],0
    je .ep_done
    cmp r14d,8
    jne .ep_done

.fused_remap_scatter:
    ; All 8 GPU buffers are now allocated; scatter each global expert e=0..255 via ep_remap[il][e]
    mov r13,[r12 + StEntry.byte_len]
    shr r13,8                   ; r13 = exp_bytes = total_bytes / 256
    xor ebx,ebx                 ; e = 0..255
.fused_remap_lp:
    cmp ebx,MS_N_EXPERT
    jge .ep_done
    mov rax,[g_ep_remap_host]
    mov ecx,[r12 + StEntry.layer_idx]
    shl ecx,8
    add ecx,ebx
    movzx eax,byte [rax + rcx]  ; entry = (owner_gpu << 5) | local_e
    mov edi,eax
    shr edi,5                   ; owner_gpu (0..7)
    and eax,31
    mov r15d,eax                ; local_e (0..31)
    mov esi,[r12 + StEntry.layer_idx]
    call st_get_layer
    mov rdi,[rax + rbp]         ; base VA on owner_gpu
    mov rdx,r15
    imul rdx,r13
    add rdi,rdx                 ; dst = base + local_e * exp_bytes
    mov rsi,rbx
    imul rsi,r13
    add rsi,[r12 + StEntry.src_ptr] ; src = src_ptr + e * exp_bytes
    mov rcx,r13
    rep movsb
    inc ebx
    jmp .fused_remap_lp

.err_inval:
    mov rax,-22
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

; ============================================================================
; Internal: st_dispatch_entry(rdi = StEntry*, esi = n_gpus) -> rax (0 ok, <0 err)
; ============================================================================
st_dispatch_entry:
    push rbx
    push r12
    mov r12,rdi                 ; StEntry*
    mov ebx,esi                 ; n_gpus

    mov eax,[r12 + StEntry.kind]
    cmp eax,TK_SKIP
    jne .not_skip
    inc qword [g_st_stats_skipped]
    xor eax,eax
    jmp .ret

.not_skip:
    ; If layer tensor, stamp is_full_attn from MS_FULL_ATTN_MASK
    mov ecx,[r12 + StEntry.layer_idx]
    test ecx,ecx
    js .dispatch_kind
    mov rdx,MS_FULL_ATTN_MASK
    bt rdx,rcx
    setc r8b
    movzx r8d,r8b
    xor r9d,r9d
.fa_lp:
    cmp r9d,ebx
    jge .dispatch_kind
    push r8
    push r9
    push rcx
    mov edi,r9d
    mov esi,ecx
    call st_get_layer
    pop rcx
    pop r9
    pop r8
    mov [rax + MuseLayer.is_full_attn],r8d
    inc r9d
    jmp .fa_lp

.dispatch_kind:
    mov eax,[r12 + StEntry.kind]

    ; --- Global tensors ---
    cmp eax,TK_EMBED_TOKENS
    je .do_embed
    cmp eax,TK_FINAL_NORM
    je .do_fnorm
    cmp eax,TK_LM_HEAD
    je .do_lmhead

    ; --- Replicated layer tensors ---
    cmp eax,TK_INPUT_NORM
    je .do_input_ln
    cmp eax,TK_PRE_FFN_NORM
    je .do_pre_ffn_ln
    cmp eax,TK_POST_FFN_NORM
    je .do_post_ffn_ln
    cmp eax,TK_PRE_EXP_NORM
    je .do_pre_exp_ln
    cmp eax,TK_POST_EXP_NORM
    je .do_post_exp_ln
    cmp eax,TK_RES_GATE_ATTN
    je .do_rga
    cmp eax,TK_RES_GATE_FFN
    je .do_rgf
    cmp eax,TK_ROUTER_W
    je .do_router_w
    cmp eax,TK_ROUTER_BIAS
    je .do_router_b
    cmp eax,TK_PRE_EXP_PROJ
    je .do_pre_ep
    cmp eax,TK_POST_EXP_PROJ
    je .do_post_ep

    ; --- TP8 Attention tensors (5 separate BF16 projections) ---
    cmp eax,TK_Q_PROJ
    je .do_qproj
    cmp eax,TK_K_PROJ
    je .do_kproj
    cmp eax,TK_V_PROJ
    je .do_vproj
    cmp eax,TK_ATTN_GATE_PROJ
    je .do_agproj
    cmp eax,TK_O_PROJ
    je .do_oproj

    ; --- EP8 Expert tensors (separate gate_proj, up_proj, down_proj) ---
    cmp eax,TK_EXP_GATE_W
    je .do_exp_gate_w
    cmp eax,TK_EXP_GATE_S
    je .do_exp_gate_s
    cmp eax,TK_EXP_GATE_GS
    je .do_exp_gate_gs
    cmp eax,TK_EXP_UP_W
    je .do_exp_up_w
    cmp eax,TK_EXP_UP_S
    je .do_exp_up_s
    cmp eax,TK_EXP_UP_GS
    je .do_exp_up_gs
    cmp eax,TK_EXP_DN_W
    je .do_exp_dn_w
    cmp eax,TK_EXP_DN_S
    je .do_exp_dn_s
    cmp eax,TK_EXP_DN_GS
    je .do_exp_dn_gs

    xor eax,eax
    jmp .ret

.do_embed:
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    lea rcx,[g_embed_tokens_vram]
    mov r8d,-1
    xor r9d,r9d
    call st_upload_replicated
    jmp .done_loaded

.do_fnorm:
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    lea rcx,[g_final_norm]
    mov r8d,-1
    xor r9d,r9d
    call st_upload_replicated
    jmp .done_loaded

.do_lmhead:
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    lea rcx,[g_lm_head]
    mov r8d,-1
    xor r9d,r9d
    call st_upload_tp_col
    jmp .done_loaded

.do_input_ln:
    mov r9d,MuseLayer.input_layernorm
    jmp .rep_layer
.do_pre_ffn_ln:
    mov r9d,MuseLayer.pre_ffn_norm
    jmp .rep_layer
.do_post_ffn_ln:
    mov r9d,MuseLayer.post_ffn_norm
    jmp .rep_layer
.do_pre_exp_ln:
    mov r9d,MuseLayer.pre_expert_norm
    jmp .rep_layer
.do_post_exp_ln:
    mov r9d,MuseLayer.post_expert_norm
    jmp .rep_layer
.do_rga:
    mov r9d,MuseLayer.res_gate_attn
    jmp .rep_layer
.do_rgf:
    mov r9d,MuseLayer.res_gate_ffn
    jmp .rep_layer
.do_router_w:
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    xor ecx,ecx
    mov r8d,[r12 + StEntry.layer_idx]
    mov r9d,MuseLayer.router_w
    call st_upload_replicated
    test rax,rax
    js .done_loaded
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    mov ecx,1
    mov r8d,[r12 + StEntry.layer_idx]
    call st_upload_router_preexp_slice
    jmp .done_loaded
.do_router_b:
    mov r9d,MuseLayer.router_bias
.rep_layer:
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    xor ecx,ecx
    mov r8d,[r12 + StEntry.layer_idx]
    call st_upload_replicated
    jmp .done_loaded

.do_pre_ep:
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    xor ecx,ecx
    mov r8d,[r12 + StEntry.layer_idx]
    call st_upload_router_preexp_slice
    jmp .done_loaded
.do_post_ep:
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    xor ecx,ecx
    mov r8d,[r12 + StEntry.layer_idx]
    mov r9d,MuseLayer.post_expert_proj
    call st_upload_tp_col
    jmp .done_loaded

.do_qproj:
    xor ecx,ecx
    mov r9d,MuseLayer.q_proj
    jmp .qkvg_layer
.do_kproj:
    mov rcx,(8192 * MS_HIDDEN * 2)
    mov r9d,MuseLayer.k_proj
    jmp .qkvg_layer
.do_vproj:
    mov rcx,(9216 * MS_HIDDEN * 2)
    mov r9d,MuseLayer.v_proj
    jmp .qkvg_layer
.do_agproj:
    mov rcx,(10240 * MS_HIDDEN * 2)
    mov r9d,MuseLayer.attn_gate_proj
.qkvg_layer:
    mov rdi,[r12 + StEntry.src_ptr]
    mov rsi,[r12 + StEntry.byte_len]
    mov edx,ebx
    mov r8d,[r12 + StEntry.layer_idx]
    call st_upload_qkvg_slice
    jmp .done_loaded

.do_oproj:
    mov rdi,r12
    mov esi,ebx
    mov edx,MuseLayer.o_proj
    call st_upload_tp_row
    jmp .done_loaded

.do_exp_gate_w:
    mov edx,MuseLayer.exp_gate_w
    jmp .exp_w_common
.do_exp_up_w:
    mov edx,MuseLayer.exp_up_w
    jmp .exp_w_common
.do_exp_dn_w:
    mov edx,MuseLayer.exp_dn_w
.exp_w_common:
    mov ecx,MS_QUANT_BF16
    cmp dword [r12 + StEntry.dtype],ST_DTYPE_U8
    jne .exp_w_go
    mov ecx,MS_QUANT_MXFP4
.exp_w_go:
    mov rdi,r12
    mov esi,ebx
    call st_upload_ep_expert
    jmp .done_loaded

.do_exp_gate_s:
    mov edx,MuseLayer.exp_gate_s
    jmp .exp_s_common
.do_exp_up_s:
    mov edx,MuseLayer.exp_up_s
    jmp .exp_s_common
.do_exp_dn_s:
    mov edx,MuseLayer.exp_dn_s
.exp_s_common:
    mov ecx,MS_QUANT_MXFP4
    cmp dword [r12 + StEntry.dtype],ST_DTYPE_F8_E4M3
    jne .exp_s_go
    mov ecx,MS_QUANT_NVFP4
.exp_s_go:
    mov rdi,r12
    mov esi,ebx
    call st_upload_ep_expert
    jmp .done_loaded

.do_exp_gate_gs:
    mov edx,MuseLayer.exp_gate_gs
    jmp .exp_gs_common
.do_exp_up_gs:
    mov edx,MuseLayer.exp_up_gs
    jmp .exp_gs_common
.do_exp_dn_gs:
    mov edx,MuseLayer.exp_dn_gs
.exp_gs_common:
    mov rdi,r12
    mov esi,ebx
    mov ecx,MS_QUANT_NVFP4
    call st_upload_ep_expert

.done_loaded:
    test rax,rax
    js .ret
    inc qword [g_st_stats_loaded]
.ret:
    pop r12
    pop rbx
    ret

; ============================================================================
; st_parse_and_load_shard(rdi = StShard*, esi = n_gpus) -> rax (loaded count or <0)
; ============================================================================
st_parse_and_load_shard:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; StShard*
    mov r15d,esi                ; n_gpus
    cmp r15d,1
    jl .err_inval
    cmp r15d,ST_MAX_GPUS
    jg .err_inval
    mov [g_st_n_gpus],r15d

    mov rbx,[r12 + StShard.header_ptr]  ; cur
    mov r13,rbx
    add r13,[r12 + StShard.header_len]  ; end
    xor r14d,r14d                       ; shard loaded count

    ; Expect opening '{'
    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],'{'
    jne .err_inval
    inc rbx

.top_lp:
    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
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
    ; Parse top-level tensor name string
    mov rdi,rbx
    mov rsi,r13
    call st_parse_json_str
    test rax,rax
    jz .err_inval
    mov rbx,rax                 ; past key string
    ; rdx = name_ptr, rcx = name_len

    ; Reset st_cur_entry
    push rdx
    push rcx
    lea rdi,[st_cur_entry]
    xor eax,eax
    mov ecx,(StEntry_size / 8)
    rep stosq
    pop rcx
    pop rdx
    mov [st_cur_entry + StEntry.name_ptr],rdx
    mov [st_cur_entry + StEntry.name_len],rcx

    ; Expect ':'
    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],':'
    jne .err_inval
    inc rbx

    ; Skip "__metadata__" completely
    mov rdi,[st_cur_entry + StEntry.name_ptr]
    mov rsi,[st_cur_entry + StEntry.name_len]
    lea rdx,[k_metadata]
    call st_eq_cstr
    test eax,eax
    jz .chk_classify
    mov rdi,rbx
    mov rsi,r13
    call st_skip_json_value
    test rax,rax
    jz .err_inval
    mov rbx,rax
    jmp .top_lp

.chk_classify:
    ; Classify tensor name early; if TK_SKIP (e.g. vision_tower/audio_tower), skip object fast!
    lea rdi,[st_cur_entry]
    call st_classify_tensor
    cmp dword [st_cur_entry + StEntry.kind],TK_SKIP
    jne .parse_obj
    inc qword [g_st_stats_skipped]
    mov rdi,rbx
    mov rsi,r13
    call st_skip_json_value
    test rax,rax
    jz .err_inval
    mov rbx,rax
    jmp .top_lp

.parse_obj:
    ; Expect '{' for tensor descriptor object
    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],'{'
    jne .err_inval
    inc rbx

.inner_lp:
    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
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
    call st_parse_json_str
    test rax,rax
    jz .err_inval
    mov rbx,rax
    mov rbp,rdx                 ; field key ptr
    push rcx                    ; field key len

    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_pop
    cmp byte [rbx],':'
    jne .err_pop
    inc rbx

    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rbx,rax
    pop rcx                     ; field key len

    ; Match "dtype"
    push rcx
    mov rdi,rbp
    mov rsi,rcx
    lea rdx,[k_dtype]
    call st_eq_cstr
    pop rcx
    test eax,eax
    jnz .val_dtype

    ; Match "shape"
    push rcx
    mov rdi,rbp
    mov rsi,rcx
    lea rdx,[k_shape]
    call st_eq_cstr
    pop rcx
    test eax,eax
    jnz .val_shape

    ; Match "data_offsets"
    mov rdi,rbp
    mov rsi,rcx
    lea rdx,[k_data_offsets]
    call st_eq_cstr
    test eax,eax
    jnz .val_offsets

    ; Unknown inner field -> skip
    mov rdi,rbx
    mov rsi,r13
    call st_skip_json_value
    test rax,rax
    jz .err_inval
    mov rbx,rax
    jmp .inner_lp

.val_dtype:
    mov rdi,rbx
    mov rsi,r13
    call st_parse_json_str
    test rax,rax
    jz .err_inval
    mov rbx,rax
    mov rbp,rdx                 ; dtype str ptr
    mov r8,rcx                  ; dtype str len

    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dt_bf16]
    call st_eq_cstr
    test eax,eax
    jz .dt_c1
    mov dword [st_cur_entry + StEntry.dtype],ST_DTYPE_BF16
    jmp .inner_lp
.dt_c1:
    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dt_f32]
    call st_eq_cstr
    test eax,eax
    jz .dt_c2
    mov dword [st_cur_entry + StEntry.dtype],ST_DTYPE_F32
    jmp .inner_lp
.dt_c2:
    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dt_f16]
    call st_eq_cstr
    test eax,eax
    jz .dt_c3
    mov dword [st_cur_entry + StEntry.dtype],ST_DTYPE_F16
    jmp .inner_lp
.dt_c3:
    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dt_u8]
    call st_eq_cstr
    test eax,eax
    jnz .dt_is_u8
    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dt_e8m0]
    call st_eq_cstr
    test eax,eax
    jz .dt_c4
.dt_is_u8:
    mov dword [st_cur_entry + StEntry.dtype],ST_DTYPE_U8
    jmp .inner_lp
.dt_c4:
    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dt_f8_e4m3]
    call st_eq_cstr
    test eax,eax
    jnz .dt_is_f8
    mov rdi,rbp
    mov rsi,r8
    lea rdx,[dt_f8_e4m3fn]
    call st_eq_cstr
    test eax,eax
    jz .inner_lp
.dt_is_f8:
    mov dword [st_cur_entry + StEntry.dtype],ST_DTYPE_F8_E4M3
    jmp .inner_lp

.val_shape:
    cmp byte [rbx],'['
    jne .err_inval
    inc rbx
    xor ebp,ebp                 ; dim idx 0..3
.sh_lp:
    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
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
    call st_parse_u64
    mov rbx,rax
    cmp ebp,4
    jae .sh_lp
    lea r8,[st_cur_entry + StEntry.shape]
    mov [r8 + rbp*8],rdx
    inc ebp
    jmp .sh_lp
.sh_end:
    inc rbx
    mov [st_cur_entry + StEntry.ndim],ebp
    jmp .inner_lp

.val_offsets:
    cmp byte [rbx],'['
    jne .err_inval
    inc rbx
    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rdi,rax
    mov rsi,r13
    call st_parse_u64
    mov rbx,rax
    mov [st_cur_entry + StEntry.off_start],rdx

    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],','
    jne .err_inval
    inc rbx

    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rdi,rax
    mov rsi,r13
    call st_parse_u64
    mov rbx,rax
    mov [st_cur_entry + StEntry.off_end],rdx

    mov rdi,rbx
    mov rsi,r13
    call st_skip_ws
    mov rbx,rax
    cmp rbx,r13
    jae .err_inval
    cmp byte [rbx],']'
    jne .err_inval
    inc rbx
    jmp .inner_lp

.inner_done:
    inc rbx                     ; past '}'

    ; Compute byte_len & src_ptr
    mov rax,[st_cur_entry + StEntry.off_end]
    mov rdx,[st_cur_entry + StEntry.off_start]
    cmp rax,rdx
    jb .err_inval
    sub rax,rdx
    mov [st_cur_entry + StEntry.byte_len],rax
    mov rcx,[r12 + StShard.data_base]
    add rcx,rdx
    mov [st_cur_entry + StEntry.src_ptr],rcx

    ; Dispatch upload to GPUs
    lea rdi,[st_cur_entry]
    mov esi,r15d
    call st_dispatch_entry
    test rax,rax
    js .ret
    inc r14
    inc qword [r12 + StShard.n_tensors]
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
; Internal: st_write_u5(rdi=dst, esi=val) -> rax (dst + 5)
; Formats 5-digit zero-padded decimal (e.g. 00001..00160).
; ============================================================================
st_write_u5:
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

; Internal: st_append_cstr(rdi=dst, rsi=src_cstr) -> rax (new dst)
st_append_cstr:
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
; st_load_model_dir(rdi=dir_path, esi=n_gpus, edx=n_shards) -> rax (total loaded or <0)
; Loads "<dir_path>/model-00001-of-000NN.safetensors" .. NN sequentially.
; ============================================================================
st_load_model_dir:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    mov r12,rdi                 ; dir_path
    mov r13d,esi                ; n_gpus
    mov r14d,edx                ; n_shards
    xor r15d,r15d               ; total loaded

    ; Reset loader stats & parse PLASM_V19_EP_RING=0|1 from /proc/self/environ
    mov qword [g_st_stats_loaded],0
    mov qword [g_st_stats_skipped],0
    mov qword [g_st_vram_bytes],0
    lea rdi,[g_st_vram_per_gpu]
    xor eax,eax
    mov ecx,ST_MAX_GPUS
    rep stosq
    call st_reset_ep_ring_state
    call st_parse_v19_ep_ring_env

    mov ebx,1                   ; shard_idx = 1..n_shards

.shard_lp:
    cmp ebx,r14d
    jg .done_ok

    ; Format path into st_path_buf
    lea rdi,[st_path_buf]
    mov rsi,r12
    call st_append_cstr
    mov rdi,rax
    lea rsi,[s_model_pfx]
    call st_append_cstr
    mov rdi,rax
    mov esi,ebx
    call st_write_u5
    mov rdi,rax
    lea rsi,[s_of_mid]
    call st_append_cstr
    mov rdi,rax
    mov esi,r14d
    call st_write_u5
    mov rdi,rax
    lea rsi,[s_st_ext]
    call st_append_cstr

    ; Open shard
    lea rdi,[st_path_buf]
    lea rsi,[st_dir_shard]
    call st_open_shard
    test rax,rax
    js .fail

    ; Parse & load shard into GPUs
    lea rdi,[st_dir_shard]
    mov esi,r13d
    call st_parse_and_load_shard
    mov rbp,rax

    ; Always unmap shard
    lea rdi,[st_dir_shard]
    call st_close_shard

    test rbp,rbp
    js .fail_rbp
    add r15,rbp
    inc ebx
    jmp .shard_lp

.done_ok:
    call st_finalize_ep_ring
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
; Internal zero-libc print helpers for st_print_stats
; ============================================================================
st_wr_str:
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

st_wr_u64:
    push rbx
    mov rax,rdi
    lea rbx,[st_num_buf + 31]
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
    call st_wr_str
    pop rbx
    ret

; ============================================================================
; st_print_stats(edi = n_gpus) -> void
; Prints loaded, skipped, total_vram_bytes, and per-GPU vram_bytes (bytes & MiB).
; ============================================================================
st_print_stats:
    push rbx
    push r12
    push r13
    mov r12d,edi                ; n_gpus
    cmp r12d,ST_MAX_GPUS
    jle .ng_ok
    mov r12d,ST_MAX_GPUS
.ng_ok:
    lea rdi,[st_s_hdr]
    call st_wr_str
    mov rdi,[g_st_stats_loaded]
    call st_wr_u64

    lea rdi,[st_s_skip]
    call st_wr_str
    mov rdi,[g_st_stats_skipped]
    call st_wr_u64

    lea rdi,[st_s_vtot]
    call st_wr_str
    mov rdi,[g_st_vram_bytes]
    call st_wr_u64

    cmp dword [g_st_dry_run],0
    je .no_dry
    lea rdi,[st_s_dry]
    call st_wr_str
.no_dry:
    lea rdi,[st_s_nl]
    call st_wr_str

    xor ebx,ebx                 ; g = 0..n_gpus-1
    lea r13,[g_st_vram_per_gpu]
.gpu_lp:
    cmp ebx,r12d
    jge .done
    lea rdi,[st_s_gpu]
    call st_wr_str
    mov edi,ebx
    call st_wr_u64
    lea rdi,[st_s_vram]
    call st_wr_str
    mov rdi,[r13 + rbx*8]
    call st_wr_u64
    lea rdi,[st_s_mib]
    call st_wr_str
    mov rdi,[r13 + rbx*8]
    shr rdi,20                  ; / 1 MiB
    call st_wr_u64
    lea rdi,[st_s_mib_end]
    call st_wr_str
    inc ebx
    jmp .gpu_lp

.done:
    ; Emit per-GPU [V19_RING_MEM] startup VRAM accounting
    xor ebx,ebx
.ring_mem_lp:
    cmp ebx,r12d
    jge .ring_mem_done
    lea rdi,[st_s_v19_mem_hdr]
    call st_wr_str
    mov edi,ebx
    call st_wr_u64
    lea rdi,[st_s_v19_mem_rl]
    call st_wr_str
    mov edi,[g_st_ep_ring_layers]
    call st_wr_u64
    lea rdi,[st_s_v19_mem_ab]
    call st_wr_str
    lea r8,[g_st_ep_ring_added_bytes]
    mov rdi,[r8 + rbx*8]
    call st_wr_u64
    lea rdi,[st_s_v19_mem_kv]
    call st_wr_str
    mov edi,ST_KV_POOL_PAGES
    call st_wr_u64
    lea rdi,[st_s_v19_mem_tv]
    call st_wr_str
    mov rdi,[r13 + rbx*8]
    call st_wr_u64
    lea rdi,[st_s_nl]
    call st_wr_str
    inc ebx
    jmp .ring_mem_lp

.ring_mem_done:
    pop r13
    pop r12
    pop rbx
    ret
