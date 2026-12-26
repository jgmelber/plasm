; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1201/engines/qwen4/gguf_qwen4.asm - Multi-Shard GGUF v3 Loader + Engram
;
; Zero-libc x86-64 NASM:
;   - mmap()s Shard 1 (22 GiB weights + metadata) & Shard 2 (11.5 GiB Engram)
;   - Parses GGUF v3 metadata & tensor index (all 911 tensors)
;   - Uploads Shard 1 active weights (0..token_embd.offset, ~21.7 GiB) into
;     contiguous 1 GiB KFD_ALLOC_VRAM_PUBLIC chunks on Navi 48 (32 GiB VRAM)
;   - Keeps token_embd.weight (Q5_K) and per_layer_token_embd.weight (IQ4_NL)
;     in host mmap for ~us per-token lookup
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "qwen4_consts.inc"
%ifdef QSA_CTX
%include "qwen4_ctx.inc"
%endif

extern kfd_alloc
extern kfd_print_str
extern kfd_print_hex64

%define MAX_TENSORS     1024
%define MAX_META        128

struc GGTensor
    .name:      resq 1          ; ptr to {u64 len, bytes}
    .k:         resd 1
    .n:         resd 1
    .experts:   resd 1
    .type:      resd 1
    .offset:    resq 1
    .bytes:     resq 1
endstruc

section .rodata
meta_width:     db 1,1,2,2,4,4,4,1,0,0,8,8,8
align 16
kvalues_iq4nl:  db -127, -104, -83, -65, -49, -35, -22, -10
                db    1,   13,  25,  38,  53,  69,  89, 113

k_align:        db 'general.alignment',0
k_ple_mult:     db 'qwen4exp.ple.layer_multipliers',0
k_ple_off:      db 'qwen4exp.ple.head_offsets',0
k_ple_voc:      db 'qwen4exp.ple.head_vocab_sizes',0

; Global tensor names
t_tok_embd:     db 'token_embd.weight',0
t_output:       db 'output.weight',0
t_out_hc_norm:  db 'output_hc_norm.weight',0
t_out_hc_down:  db 'output_hc_down.weight',0
t_out_hc_up:    db 'output_hc_up.weight',0

; Layer 1 PLE tensor names
t_ple_key:      db 'blk.1.ple_key.weight',0
t_ple_val:      db 'blk.1.ple_value.weight',0
t_ple_nk:       db 'blk.1.ple_norm_key.weight',0
t_ple_nq:       db 'blk.1.ple_norm_query.weight',0
t_ple_nc:       db 'blk.1.ple_norm_conv.weight',0
t_ple_conv:     db 'blk.1.ple_conv1d.weight',0

; Layer 40 MTP (NextN) tensor names
t_mtp_enorm:    db 'blk.40.nextn.enorm.weight',0
t_mtp_hnorm:    db 'blk.40.nextn.hnorm.weight',0
t_mtp_eh_proj:  db 'blk.40.nextn.eh_proj.weight',0
t_mtp_hc_norm:  db 'blk.40.nextn.hc_head_norm.weight',0
t_mtp_hc_down:  db 'blk.40.nextn.hc_head_down.weight',0
t_mtp_hc_up:    db 'blk.40.nextn.hc_head_up.weight',0

; Per-layer suffixes
s_hc_an:        db '.hc_attn_norm.weight',0
s_hc_adi:       db '.hc_attn_down_inject.weight',0
s_hc_au:        db '.hc_attn_up.weight',0
s_hc_fn:        db '.hc_ffn_norm.weight',0
s_hc_fdi:       db '.hc_ffn_down_inject.weight',0
s_hc_fu:        db '.hc_ffn_up.weight',0
s_attn_q:       db '.attn_q.weight',0
s_attn_k:       db '.attn_k.weight',0
s_attn_v:       db '.attn_v.weight',0
s_attn_o:       db '.attn_output.weight',0
s_attn_qn:      db '.attn_q_norm.weight',0
s_attn_kn:      db '.attn_k_norm.weight',0
s_qkv_gate:     db '.attn_qkv_gate.weight',0
s_ssm_ba:       db '.ssm_beta_alpha.weight',0
s_ssm_conv:     db '.ssm_conv1d.weight',0
s_ssm_out:      db '.ssm_out.weight',0
s_ssm_dt:       db '.ssm_dt.bias',0
s_ssm_a:        db '.ssm_a',0
s_ssm_norm:     db '.ssm_norm.weight',0
s_ffn_ginp:     db '.ffn_gate_inp.weight',0
s_ffn_gexp:     db '.ffn_gate_exps.weight',0
s_ffn_uexp:     db '.ffn_up_exps.weight',0
s_ffn_dexp:     db '.ffn_down_exps.weight',0
s_ffn_shinp:    db '.ffn_gate_inp_shexp.weight',0
s_ffn_shg:      db '.ffn_gate_shexp.weight',0
s_ffn_shu:      db '.ffn_up_shexp.weight',0
s_ffn_shd:      db '.ffn_down_shexp.weight',0
%ifdef QSA_CTX
; QSA indexer (full-attention layers and blk.40)
s_idx_qp:       db '.indexer.q_proj.weight',0
s_idx_kp:       db '.indexer.k_proj.weight',0
s_idx_qn:       db '.indexer.q_norm.weight',0
s_idx_kn:       db '.indexer.k_norm.weight',0
%endif

m_uploading:    db 'QWEN4-KFD: uploading 21.7 GiB weights to Navi 48 VRAM...',10,0
m_uploaded:     db 'QWEN4-KFD: VRAM upload complete! Shard 2 Engram (11.5 GiB) mmap-ed in host RAM.',10,0
%ifdef PLE_RESIDENT
m_tok_notlast:  db 'QWEN4-KFD WARNING: PLE_RESIDENT: token_embd.weight is not the last tensor of shard 1; not copied (pre-faulted, not pinned)',10,0
m_ple_warn:     db 'QWEN4-KFD WARNING: PLE_RESIDENT could not mlock a host table copy (RLIMIT_MEMLOCK; LimitMEMLOCK=infinity under systemd): pre-faulted, not pinned, decode may page-fault',10,0
m_ple_nomap:    db 'QWEN4-KFD WARNING: PLE_RESIDENT could not map memory for a host table copy: pre-faulted, not pinned, decode may page-fault',10,0
m_ple_nopop:    db 'QWEN4-KFD WARNING: MADV_POPULATE_READ refused (Linux < 5.14?): host table rows fault in on first use',10,0
m_ple_read:     db 'QWEN4-KFD FATAL: read error copying a host table from the model file (I/O error or truncated GGUF)',10,0
%endif
m_err_gguf:     db 'QWEN4-KFD FATAL: GGUF load error code=0x',0
m_nl:           db 10,0
align 4
f_7_0:          dd 0x40E00000   ; 7.0f
f_inv_7:        dd 0x3E124925   ; 1.0f / 7.0f

section .bss
align 16
global g_layers
global g_vram_weights
global g_tok_embd_host
global g_ple_table_host
global g_output_w
global g_out_hc_norm
global g_out_hc_down
global g_out_hc_up
global g_ple_key
global g_ple_val
global g_ple_nk
global g_ple_nq
global g_ple_nc
global g_ple_conv
global g_mtp_enorm
global g_mtp_hnorm
global g_mtp_eh_proj
global g_mtp_hc_norm
global g_mtp_hc_down
global g_mtp_hc_up
global g_draft_output_q4
%ifdef LMH_SCREEN
global g_lmh_screen
%endif

g_layers:           resb (Q4_N_LAYER + 1) * Q4Layer_size
g_vram_weights:     resq 1
g_tok_embd_host:    resq 1
g_ple_table_host:   resq 1
g_output_w:         resq 1
g_draft_output_q4:  resq 1
%ifdef LMH_SCREEN
g_lmh_screen:       resq 1      ; 2-bit screen of the draft head (lmh_screen.inc), 512 chunks x 576 B per row
%endif
g_out_hc_norm:      resq 1
g_out_hc_down:      resq 1
g_out_hc_up:        resq 1
g_ple_key:          resq 1
g_ple_val:          resq 1
g_ple_nk:           resq 1
g_ple_nq:           resq 1
g_ple_nc:           resq 1
g_ple_conv:         resq 1
g_mtp_enorm:        resq 1
g_mtp_hnorm:        resq 1
g_mtp_eh_proj:      resq 1
g_mtp_hc_norm:      resq 1
g_mtp_hc_down:      resq 1
g_mtp_hc_up:        resq 1

s1_base:            resq 1
s1_end:             resq 1
s1_data:            resq 1
s2_base:            resq 1
s2_size:            resq 1

tensor_count:       resq 1
meta_count:         resq 1
tensors:            resb MAX_TENSORS * GGTensor_size
meta_tbl:           resq MAX_META * 2

ple_mult:           resq 4
ple_off:            resq 16
ple_voc:            resq 16

name_buf:           resb 128
stat_buf:           resb 144
alignb 16
q5k_tmp_f32:        resd 256

section .text
global qwen4_load_models
global gg_meta
global qwen4_embed_token
global qwen4_ple_lookup

gg_fatal:
    push rdi
    lea rdi,[m_err_gguf]
    call kfd_print_str
    pop rdi
    call kfd_print_hex64
    lea rdi,[m_nl]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

%ifdef PLE_RESIDENT
; resident_copy(rdi = path, rsi = file offset, rdx = bytes) -> rax = an mlock-ed, read-only anonymous copy of the
; file range, or a negative code (nothing is left mapped then): -1 the anonymous mapping failed, -2 mlock failed
; (RLIMIT_MEMLOCK), -3 the file could not be opened or read (an I/O error or a short file: a read error, not the
; SIGBUS a copy from the mapping would take). The range is read with pread in 1 GiB pieces; each piece's page cache
; is dropped (POSIX_FADV_DONTNEED) right after, so the load never holds a table twice.
resident_copy:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; path
    mov r13,rsi                 ; file offset
    mov r14,rdx                 ; bytes
    xor edi,edi
    mov rsi,r14
    mov edx,PROT_READ | PROT_WRITE
    mov r10d,MAP_PRIVATE | MAP_ANONYMOUS
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    cmp rax,-4095
    jae .e_map
    mov r15,rax                 ; the copy
    mov rdi,rax
    mov rsi,r14
    mov eax,149                 ; SYS_mlock: allocates and pins every page now
    syscall
    test rax,rax
    jnz .e_lock
    mov rsi,r12
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .e_read
    mov rbx,rax                 ; fd
    xor ecx,ecx                 ; bytes done
.rd:
    cmp rcx,r14
    jae .rd_done
    push rcx
    mov edi,ebx
    lea rsi,[r15+rcx]
    mov rdx,r14
    sub rdx,rcx
    mov eax,1 << 30
    cmp rdx,rax
    cmova rdx,rax               ; at most 1 GiB per pread
    lea r10,[r13+rcx]
    mov eax,17                  ; SYS_pread64
    syscall
    pop rcx
    cmp rax,-4                  ; EINTR: again
    je .rd
    test rax,rax
    jle .e_read_fd              ; error, or end of file before the range ends
    push rax
    push rcx
    mov edi,ebx                 ; drop this piece's page cache now (best effort: the copy holds the data)
    lea rsi,[r13+rcx]
    mov rdx,rax
    mov r10d,4                  ; POSIX_FADV_DONTNEED
    mov eax,221                 ; SYS_fadvise64
    syscall
    pop rcx
    pop rax
    add rcx,rax
    jmp .rd
.rd_done:
    mov edi,ebx
    mov eax,SYS_close
    syscall
    mov rdi,r15
    mov rsi,r14
    mov edx,PROT_READ
    mov eax,10                  ; SYS_mprotect: the tables are never written. If it fails the copy only stays
    syscall                     ; writable, so the result is not checked.
    mov rax,r15
    jmp .ret
.e_read_fd:
    mov edi,ebx
    mov eax,SYS_close
    syscall
.e_read:
    mov rbx,-3
    jmp .unmap
.e_lock:
    mov rbx,-2
.unmap:
    mov rdi,r15
    mov rsi,r14
    mov eax,SYS_munmap
    syscall
    mov rax,rbx
    jmp .ret
.e_map:
    mov rax,-1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ple_copy_fail(rdi = resident_copy's negative code): -3 is fatal (the model file cannot be read), -1 and -2 print
; their warning and return, and the caller pre-faults the file mapping instead (not pinned).
ple_copy_fail:
    cmp rdi,-3
    je .fatal
    cmp rdi,-2
    je .lock
    lea rdi,[m_ple_nomap]
    jmp kfd_print_str
.lock:
    lea rdi,[m_ple_warn]
    jmp kfd_print_str
.fatal:
    lea rdi,[m_ple_read]
    call kfd_print_str
    mov edi,1
    mov eax,SYS_exit
    syscall

; ple_populate(rdi = addr, rsi = bytes): MADV_POPULATE_READ on a file mapping, with a warning when the kernel refuses
; it (EINVAL before Linux 5.14): the rows then fault in on first use.
ple_populate:
    mov edx,22                  ; MADV_POPULATE_READ
    mov eax,28                  ; SYS_madvise
    syscall
    test rax,rax
    jz .ok
    lea rdi,[m_ple_nopop]
    jmp kfd_print_str
.ok:
    ret

; tok_embd_is_last() -> eax = 1 when no tensor of shard 1 starts after token_embd.weight (so [token_embd, s1_end)
; holds token_embd only and may be copied and unmapped), else 0.
tok_embd_is_last:
    push rbx
    lea rdi,[t_tok_embd]
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    mov rcx,[tensor_count]
    lea rbx,[tensors]
.lp:
    test rcx,rcx
    jz .yes
    cmp [rbx+GGTensor.offset],rdx
    ja .no
    add rbx,GGTensor_size
    dec rcx
    jmp .lp
.yes:
    mov eax,1
    pop rbx
    ret
.no:
    xor eax,eax
    pop rbx
    ret

%endif

; mmap_ro_file(rdi = path) -> rax = base, rdx = size
mmap_ro_file:
    push r12
    push r13
    mov rsi,rdi
    mov edi,AT_FDCWD
    mov edx,O_RDONLY
    xor r10d,r10d
    mov eax,SYS_openat
    syscall
    test rax,rax
    js .err
    mov r12,rax                 ; fd

    mov edi,r12d
    lea rsi,[stat_buf]
    mov eax,SYS_fstat
    syscall
    test rax,rax
    js .err
    mov r13,[stat_buf+48]       ; st_size

    xor edi,edi
    mov rsi,r13
    mov edx,PROT_READ
    mov r10d,MAP_PRIVATE
    mov r8d,r12d
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .err
    push rax
    mov edi,r12d
    mov eax,SYS_close
    syscall
    pop rax
    mov rdx,r13
    pop r13
    pop r12
    ret
.err:
    mov rdi,rax
    jmp gg_fatal

; gg_skip_str(rsi = ptr) -> rsi advanced
gg_skip_str:
    lodsq
    add rsi,rax
    ret

; gg_equal(rdi = cstr, rsi = gg_str {u64 len, bytes}) -> ZF=1 if equal
gg_equal:
    xor ecx,ecx
.lp:
    cmp rcx,[rsi]
    je .end
    mov al,[rdi+rcx]
    test al,al
    jz .ne
    cmp al,[rsi+8+rcx]
    jne .ne
    inc rcx
    jmp .lp
.end:
    cmp byte [rdi+rcx],0
    ret
.ne:
    or eax,1
    ret

; gg_meta(rdi = key_cstr) -> rax = ptr to u32 value_type (0 if not found)
gg_meta:
    push rbx
    push rsi
    mov rcx,[meta_count]
    lea rbx,[meta_tbl]
.lp:
    test rcx,rcx
    jz .none
    mov rsi,[rbx]
    push rcx
    call gg_equal
    pop rcx
    je .found
    add rbx,16
    dec rcx
    jmp .lp
.found:
    mov rax,[rbx+8]
    pop rsi
    pop rbx
    ret
.none:
    xor eax,eax
    pop rsi
    pop rbx
    ret

; gg_find_tensor(rdi = name_cstr) -> rax = ptr to GGTensor (0 if not found)
gg_find_tensor:
    push rbx
    push rsi
    mov rcx,[tensor_count]
    lea rbx,[tensors]
.lp:
    test rcx,rcx
    jz .none
    mov rsi,[rbx+GGTensor.name]
    push rcx
    call gg_equal
    pop rcx
    je .found
    add rbx,GGTensor_size
    dec rcx
    jmp .lp
.found:
    mov rax,rbx
    pop rsi
    pop rbx
    ret
.none:
    xor eax,eax
    pop rsi
    pop rbx
    ret

; gg_find_tensor_req(rdi = name_cstr) -> rax = ptr to GGTensor (fatals if missing)
gg_find_tensor_req:
    push rdi
    call gg_find_tensor
    test rax,rax
    jz .miss
    add rsp,8
    ret
.miss:
    pop rdi
    call kfd_print_str
    lea rdi,[m_nl]
    call kfd_print_str
    mov rdi,0xDEAD0001
    jmp gg_fatal

; build_blk_name(edi = layer_idx, rsi = suffix_cstr) -> rdi = name_buf
build_blk_name:
    mov eax,edi
    lea rdi,[name_buf]
    mov dword [rdi],'blk.'
    add rdi,4
    cmp eax,10
    jb .one
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.one:
    add al,'0'
    stosb
.cp:
    lodsb
    stosb
    test al,al
    jnz .cp
    lea rdi,[name_buf]
    ret

; helper: bytes per row for (eax = type, ecx = k) -> rax = row_bytes
calc_row_bytes:
    cmp eax,GGML_TYPE_F32
    je .f32
    cmp eax,GGML_TYPE_F16
    je .f16
    cmp eax,GGML_TYPE_BF16
    je .f16
    cmp eax,GGML_TYPE_Q8_0
    je .q8
    cmp eax,GGML_TYPE_Q4_K
    je .q4k
    cmp eax,GGML_TYPE_Q5_K
    je .q5k
    cmp eax,GGML_TYPE_Q6_K
    je .q6k
    cmp eax,GGML_TYPE_IQ4_XS
    je .iq4xs
    mov rdi,0xDEAD0002
    jmp gg_fatal
.f32:
    mov eax,ecx
    shl rax,2
    ret
.f16:
    mov eax,ecx
    shl rax,1
    ret
.q8:
    mov eax,ecx
    shr eax,5
    imul rax,rax,34
    ret
.q4k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,144
    ret
.q5k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,176
    ret
.q6k:
    mov eax,ecx
    shr eax,8
    imul rax,rax,210
    ret
.iq4xs:
    mov eax,ecx
    shr eax,8
    imul rax,rax,136
    ret

; ============================================================================
; qwen4_load_models(rdi = shard1_path, rsi = shard2_path) -> rax = 0
; ============================================================================
qwen4_load_models:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi                 ; shard1_path
    mov r13,rsi                 ; shard2_path

    ; 1. mmap Shard 1
    mov rdi,r12
    call mmap_ro_file
    mov [s1_base],rax
    add rdx,rax
    mov [s1_end],rdx

    ; Parse GGUF v3 header
    mov rsi,[s1_base]
    lodsd
    cmp eax,0x46554747          ; 'GGUF'
    jne .bad
    lodsd
    cmp eax,3
    jne .bad
    lodsq
    cmp rax,MAX_TENSORS
    ja .bad
    mov [tensor_count],rax
    lodsq
    cmp rax,MAX_META
    ja .bad
    mov [meta_count],rax

    ; Parse metadata KV entries
    mov r14,rax
    lea r15,[meta_tbl]
.meta_lp:
    test r14,r14
    jz .tensors_go
    mov [r15],rsi               ; key str ptr
    call gg_skip_str
    mov [r15+8],rsi             ; value type tag ptr
    lodsd                       ; vt
    mov rcx,1
    cmp eax,9
    jne .m_val
    lodsd                       ; elem_type
    mov rcx,[rsi]               ; count
    add rsi,8
.m_val:
    cmp eax,8
    je .m_strs
    lea rdi,[meta_width]
    movzx eax,byte [rdi+rax]
    imul rax,rcx
    add rsi,rax
    jmp .m_next
.m_strs:
    test rcx,rcx
    jz .m_next
    call gg_skip_str
    dec rcx
    jmp .m_strs
.m_next:
    add r15,16
    dec r14
    jmp .meta_lp

.tensors_go:
    mov r14,[tensor_count]
    lea r15,[tensors]
.t_lp:
    test r14,r14
    jz .data_align
    mov [r15+GGTensor.name],rsi
    call gg_skip_str
    lodsd                       ; ndim
    mov ecx,eax
    mov dword [r15+GGTensor.n],1
    mov dword [r15+GGTensor.experts],1
    xor edi,edi
.t_dim:
    lodsq
    mov [r15+GGTensor.k+rdi*4],eax
    inc edi
    dec ecx
    jnz .t_dim
    lodsd
    mov [r15+GGTensor.type],eax
    lodsq
    mov [r15+GGTensor.offset],rax
    add r15,GGTensor_size
    dec r14
    jmp .t_lp

.data_align:
    ; Align rsi up to 32 bytes relative to s1_base
    mov rax,rsi
    sub rax,[s1_base]
    add rax,31
    and rax,-32
    add rax,[s1_base]
    mov [s1_data],rax

    ; Extract PLE metadata arrays
    lea rdi,[k_ple_mult]
    call gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[ple_mult]
    mov ecx,3
    rep movsq

    lea rdi,[k_ple_off]
    call gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[ple_off]
    mov ecx,16
    rep movsq

    lea rdi,[k_ple_voc]
    call gg_meta
    test rax,rax
    jz .bad
    lea rsi,[rax+16]
    lea rdi,[ple_voc]
    mov ecx,16
    rep movsq

    ; 2. Determine upload size = offset of token_embd.weight (~21.70 GiB)
    lea rdi,[t_tok_embd]
    call gg_find_tensor_req
    mov rbx,[rax+GGTensor.offset]
    mov rdx,[s1_data]
    add rdx,rbx
    mov [g_tok_embd_host],rdx

    ; Allocate contiguous KFD_ALLOC_VRAM_PUBLIC chunks covering rbx bytes
    ; (1 GiB chunks plus an exact 64 KiB-aligned final chunk to avoid ~304 MiB tail waste)
    lea rdi,[m_uploading]
    call kfd_print_str

    mov r14,rbx                 ; upload_bytes (exact bytes to copy)
    mov r15,rbx
    add r15,0xFFFF
    and r15,-0x10000            ; bytes remaining to allocate (64 KiB aligned)
    xor ebx,ebx                 ; expected next VA (0 = first chunk)
.alloc_vram:
    mov rdi,0x40000000          ; 1 GiB chunk (or exact aligned final chunk)
    cmp r15,rdi
    cmovb rdi,r15
    push rdi
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    pop rdi
    test rax,rax
    jz .bad_vram
    test rbx,rbx
    jnz .check_contig
    mov [g_vram_weights],rax
    mov rbx,rax
    jmp .next_chunk
.check_contig:
    cmp rax,rbx                 ; chunks must be contiguous (r12 holds shard1_path)
    jne .bad_vram
.next_chunk:
    add rbx,rdi
    sub r15,rdi
    jnz .alloc_vram

    ; Copy shard 1 data [0..r14) into contiguous VRAM window
    mov rdi,[g_vram_weights]
    mov rsi,[s1_data]
    mov rcx,r14
    shr rcx,3
    rep movsq

    ; 3. mmap Shard 2 (per_layer_token_embd.weight at data_start=0xc0)
    mov rdi,r13
    call mmap_ro_file
    mov [s2_base],rax
    mov [s2_size],rdx
    add rax,0xc0                ; verified data_start of shard 2
    mov [g_ple_table_host],rax
%ifdef PLE_RESIDENT
    ; Decode reads one per_layer_token_embd row (shard 2) and one token_embd row (the ~0.33 GiB tail of shard 1,
    ; not uploaded) per prompt and generated token. Copy both tables into mlock-ed anonymous memory, so a cold
    ; or evicted page cache (or a network filesystem) never puts a page fault on the decode path. mlock on the
    ; file mappings themselves returned 0 but did not hold under memory pressure (Linux 7.0: up to 20% of the
    ; locked pages left again), while mlock-ed anonymous memory stayed resident. When the copy cannot be locked
    ; (RLIMIT_MEMLOCK), print a warning and pre-fault the file mapping instead (MADV_POPULATE_READ, not pinned).
    mov rdi,r13                 ; shard2_path, the whole file
    xor esi,esi
    mov rdx,[s2_size]
    call resident_copy
    test rax,rax
    js .ple_file
    add rax,0xc0                ; same data_start in the copy
    mov [g_ple_table_host],rax
    mov rdi,[s2_base]           ; the file mapping is no longer read (a failed munmap only leaves it mapped)
    mov rsi,[s2_size]
    mov eax,SYS_munmap
    syscall
    jmp .tok_copy
.ple_file:
    mov rdi,rax
    call ple_copy_fail
    mov rdi,[s2_base]
    mov rsi,[s2_size]
    call ple_populate
.tok_copy:
    call tok_embd_is_last       ; a GGUF with a tensor after token_embd: keep the file mapping (never unmap it)
    test eax,eax
    jnz .tok_last
    lea rdi,[m_tok_notlast]
    call kfd_print_str
    jmp .tok_populate
.tok_last:
    mov rsi,[g_tok_embd_host]
    and rsi,-4096
    mov rdx,[s1_end]
    sub rdx,rsi                 ; bytes: the page holding token_embd's start to the end of the file
    sub rsi,[s1_base]           ; file offset (page aligned)
    mov rdi,r12                 ; shard1_path
    call resident_copy
    test rax,rax
    js .tok_file
    mov rdx,[g_tok_embd_host]
    and edx,4095
    add rax,rdx
    xchg rax,[g_tok_embd_host]  ; rax = the old pointer into the shard-1 mapping
    add rax,4095                ; first page holding only token_embd (the page before may hold output.weight)
    and rax,-4096
    mov rdi,rax                 ; unmap the tail so its pages are not mapped twice (no tensor follows token_embd)
    mov rsi,[s1_end]
    sub rsi,rdi
    mov eax,SYS_munmap
    syscall
    jmp .tok_done
.tok_file:
    mov rdi,rax
    call ple_copy_fail
.tok_populate:
    mov rdi,[g_tok_embd_host]
    and rdi,-4096
    mov rsi,[s1_end]
    sub rsi,rdi
    call ple_populate
.tok_done:
%endif

    lea rdi,[m_uploaded]
    call kfd_print_str

    ; 4. Resolve global tensor GPU VAs
    mov r12,[g_vram_weights]

%macro RESOLVE_GLOBAL 2
    lea rdi,[%1]
    call gg_find_tensor_req
    mov rax,[rax+GGTensor.offset]
    add rax,r12
    mov [%2],rax
%endmacro

    RESOLVE_GLOBAL t_output,      g_output_w
    RESOLVE_GLOBAL t_out_hc_norm, g_out_hc_norm
    RESOLVE_GLOBAL t_out_hc_down, g_out_hc_down
    RESOLVE_GLOBAL t_out_hc_up,   g_out_hc_up
    RESOLVE_GLOBAL t_ple_key,     g_ple_key
    RESOLVE_GLOBAL t_ple_val,     g_ple_val
    RESOLVE_GLOBAL t_ple_nk,      g_ple_nk
    RESOLVE_GLOBAL t_ple_nq,      g_ple_nq
    RESOLVE_GLOBAL t_ple_nc,      g_ple_nc
    RESOLVE_GLOBAL t_ple_conv,    g_ple_conv
    RESOLVE_GLOBAL t_mtp_enorm,   g_mtp_enorm
    RESOLVE_GLOBAL t_mtp_hnorm,   g_mtp_hnorm
    RESOLVE_GLOBAL t_mtp_eh_proj, g_mtp_eh_proj
    RESOLVE_GLOBAL t_mtp_hc_norm, g_mtp_hc_norm
    RESOLVE_GLOBAL t_mtp_hc_down, g_mtp_hc_down
    RESOLVE_GLOBAL t_mtp_hc_up,   g_mtp_hc_up

    ; 5. Resolve all 40 trunk layers + layer 40 (MTP)
    xor r13d,r13d               ; il = 0..40
    xor r14d,r14d               ; gdn_idx = 0..29
    xor r15d,r15d               ; attn_idx = 0..9
    lea rbx,[g_layers]

.layer_lp:
%macro RESOLVE_BLK 2
    mov edi,r13d
    lea rsi,[%1]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    mov [rbx+%2],rdx
%endmacro

    RESOLVE_BLK s_hc_an,     Q4Layer.hc_attn_norm
    RESOLVE_BLK s_hc_adi,    Q4Layer.hc_attn_down_inject
    RESOLVE_BLK s_hc_au,     Q4Layer.hc_attn_up
    RESOLVE_BLK s_hc_fn,     Q4Layer.hc_ffn_norm
    RESOLVE_BLK s_hc_fdi,    Q4Layer.hc_ffn_down_inject
    RESOLVE_BLK s_hc_fu,     Q4Layer.hc_ffn_up

    ; Check if full attention: (il & 3) == 3 OR il == 40 (MTP layer!)
    cmp r13d,40
    je .is_full
    mov eax,r13d
    and eax,3
    cmp eax,3
    je .is_full

    ; Gated DeltaNet layer
    mov dword [rbx+Q4Layer.is_full_attn],0
    mov [rbx+Q4Layer.state_idx],r14d
    inc r14d
    RESOLVE_BLK s_qkv_gate,  Q4Layer.attn_q
    RESOLVE_BLK s_ssm_ba,    Q4Layer.attn_k
    RESOLVE_BLK s_ssm_conv,  Q4Layer.attn_v
    RESOLVE_BLK s_ssm_out,   Q4Layer.attn_out
    RESOLVE_BLK s_ssm_dt,    Q4Layer.attn_q_norm
    RESOLVE_BLK s_ssm_a,     Q4Layer.attn_k_norm
    RESOLVE_BLK s_ssm_norm,  Q4Layer.ssm_norm
    jmp .do_moe

.is_full:
    mov dword [rbx+Q4Layer.is_full_attn],1
    mov [rbx+Q4Layer.state_idx],r15d
    inc r15d
    RESOLVE_BLK s_attn_q,    Q4Layer.attn_q
    RESOLVE_BLK s_attn_k,    Q4Layer.attn_k
    RESOLVE_BLK s_attn_v,    Q4Layer.attn_v
    RESOLVE_BLK s_attn_o,    Q4Layer.attn_out
    RESOLVE_BLK s_attn_qn,   Q4Layer.attn_q_norm
    RESOLVE_BLK s_attn_kn,   Q4Layer.attn_k_norm
%ifdef QSA_CTX
    RESOLVE_BLK s_idx_qn,    Q4Layer.idx_q_norm
    RESOLVE_BLK s_idx_kn,    Q4Layer.idx_k_norm
%endif

.do_moe:
    RESOLVE_BLK s_ffn_ginp,  Q4Layer.ffn_gate_inp
    RESOLVE_BLK s_ffn_shinp, Q4Layer.ffn_gate_inp_shexp
    RESOLVE_BLK s_ffn_shg,   Q4Layer.ffn_gate_shexp
    RESOLVE_BLK s_ffn_shu,   Q4Layer.ffn_up_shexp
    RESOLVE_BLK s_ffn_shd,   Q4Layer.ffn_down_shexp

    ; Resolve 3D MoE experts + record quant type & per-expert byte stride
    mov edi,r13d
    lea rsi,[s_ffn_gexp]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_gate_exps],rdx
    mov ecx,[rax+GGTensor.k]
    mov edx,[rax+GGTensor.n]
    mov eax,[rax+GGTensor.type]
    mov [rbx+Q4Layer.t_gate_exps],eax
    push rdx
    call calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_gate_exp],rax

    mov edi,r13d
    lea rsi,[s_ffn_uexp]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_up_exps],rdx
    mov ecx,[rax+GGTensor.k]
    mov edx,[rax+GGTensor.n]
    mov eax,[rax+GGTensor.type]
    mov [rbx+Q4Layer.t_up_exps],eax
    push rdx
    call calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_up_exp],rax

    mov edi,r13d
    lea rsi,[s_ffn_dexp]
    call build_blk_name
    call gg_find_tensor_req
    mov rdx,[rax+GGTensor.offset]
    add rdx,r12
    mov [rbx+Q4Layer.ffn_down_exps],rdx
    mov ecx,[rax+GGTensor.k]
    mov edx,[rax+GGTensor.n]
    mov eax,[rax+GGTensor.type]
    mov [rbx+Q4Layer.t_down_exps],eax
    push rdx
    call calc_row_bytes
    pop rdx
    imul rax,rdx
    mov [rbx+Q4Layer.stride_down_exp],rax

    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,(Q4_N_LAYER + 1)
    jb .layer_lp

    ; 6. Repack heavy Q8_0 trunk projections + full 248K output.weight -> Q4_0 IN-PLACE inside
    ;    [g_vram_weights] (reading Q8_0 source from host mmap [s1_data]). Because Q4_0 (18 B/32)
    ;    is strictly smaller than Q8_0 (34 B/32), each tensor fits within its own original GGUF
    ;    VRAM slice (32 B aligned), saving 1,104 MiB vs a separate BO.
    ;    Keep hc_* at Q8_0 for peak MTP=3 draft acceptance!
    xor r13d,r13d               ; il = 0..39
    lea rbx,[g_layers]
.rp_lp:
%macro REPACK_FIELD 2           ; Q4Layer.field, n_blocks
    mov rdi,[rbx+%1]            ; dst VA inside [g_vram_weights] (in-place)
    mov rsi,rdi
    sub rsi,[g_vram_weights]
    add rsi,[s1_data]           ; src Q8_0 in host mmap
    mov rcx,(%2)
    call repack_q8_to_q4
%endmacro

    cmp dword [rbx+Q4Layer.is_full_attn],0
    jne .rp_full

    ; GDN layer: attn_q (12288x2048), attn_out (2048x4096)
    REPACK_FIELD Q4Layer.attn_q,   (12288 * 64)
    REPACK_FIELD Q4Layer.attn_out, (2048 * 128)
    jmp .rp_shexp

.rp_full:
    ; Full Attn layer: attn_q (8192x2048), attn_k (512x2048), attn_v (512x2048), attn_out (2048x4096)
    REPACK_FIELD Q4Layer.attn_q,   (8192 * 64)
    REPACK_FIELD Q4Layer.attn_k,   (512 * 64)
    REPACK_FIELD Q4Layer.attn_v,   (512 * 64)
    REPACK_FIELD Q4Layer.attn_out, (2048 * 128)

.rp_shexp:
    REPACK_FIELD Q4Layer.ffn_gate_shexp, (512 * 64)
    REPACK_FIELD Q4Layer.ffn_up_shexp,   (512 * 64)
    REPACK_FIELD Q4Layer.ffn_down_shexp, (2048 * 16)

    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,Q4_N_LAYER
    jb .rp_lp

    ; Repack full 248K output.weight -> Q4_0 in-place inside [g_vram_weights], and alias the
    ; 64K draft head g_draft_output_q4 to its first 65,536 rows (identical bytes, saves 72 MiB!)
    mov rdi,[g_output_w]
    mov rsi,rdi
    sub rsi,[g_vram_weights]
    add rsi,[s1_data]
    mov rcx,(Q4_N_VOCAB * 64)
    call repack_q8_to_q4
    mov rax,[g_output_w]
    mov [g_draft_output_q4],rax

%ifdef LMH_SCREEN
    ; 6c. 2-bit screen of the 64K-row Q4_0 draft head (36 MiB; run_draft_lmh in main.asm)
    mov rdi,((LMH_DRAFT_ROWS / 128) * 73728)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_vram
    mov [g_lmh_screen],rax
    mov rdi,rax
    mov rsi,[g_draft_output_q4]
    mov edx,(LMH_DRAFT_ROWS / 128)
    call build_lmh_screen
%endif

    ; 7. Convert all 41 MoE routers (blk.0..40.ffn_gate_inp.weight: 256x2048 F32 -> BF16) IN-PLACE
    ;    inside [g_vram_weights] (BF16 is half the size of F32, saves 41 MiB).
    xor r13d,r13d               ; il = 0..40
    lea rbx,[g_layers]
.rtr_lp:
    mov rdi,[rbx+Q4Layer.ffn_gate_inp]  ; dst VA inside [g_vram_weights] (in-place)
    mov rsi,rdi
    sub rsi,[g_vram_weights]
    add rsi,[s1_data]                   ; src F32 in host RAM!
    mov ecx,(256 * 2048)
.rtr_cvt:
    mov eax,[rsi]
    add eax,0x8000              ; round to nearest BF16
    shr eax,16
    mov [rdi],ax
    add rsi,4
    add rdi,2
    dec ecx
    jnz .rtr_cvt
    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,(Q4_N_LAYER + 1)
    jb .rtr_lp

%ifdef QSA_CTX
    ; 8. QSA indexer projections (BF16, kept as stored): one [640 x 2048] buffer per attention layer,
    ;    index_q_proj rows 0..511 then index_k_proj rows 512..639, so one GEMV launch reads both (27.5 MiB).
    mov rdi,(QSA_CTX_LAYERS * QSA_IDX_ROWS * Q4_N_EMBD * 2)
    mov rsi,KFD_ALLOC_VRAM_PUBLIC
    call kfd_alloc
    test rax,rax
    jz .bad_vram
    mov r14,rax                 ; dst bump pointer
    xor r13d,r13d               ; il = 0..40
    lea rbx,[g_layers]
.idx_lp:
    cmp dword [rbx+Q4Layer.is_full_attn],0
    je .idx_next
    mov [rbx+Q4Layer.idx_qk],r14
    mov edi,r13d
    lea rsi,[s_idx_qp]
    mov edx,(QSA_IDX_HEADS * QSA_IDX_DIM)
    call idx_copy_bf16
    mov edi,r13d
    lea rsi,[s_idx_kp]
    mov edx,QSA_IDX_DIM
    call idx_copy_bf16
.idx_next:
    add rbx,Q4Layer_size
    inc r13d
    cmp r13d,(Q4_N_LAYER + 1)
    jb .idx_lp
%endif

    xor eax,eax
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.bad:
    mov rdi,0xDEAD0003
    jmp gg_fatal
.bad_vram:
    mov rdi,0xDEAD0004
    jmp gg_fatal

%ifdef QSA_CTX
; ============================================================================
; idx_copy_bf16(edi = layer, rsi = suffix, edx = rows; r14 = dst) -> r14 += rows * 4096
; Copies blk.<layer><suffix> (BF16 [2048 x rows], checked) from the shard 1 mmap to r14 unchanged.
; Preserves rbx, r12, r13, r15. A wrong type or shape fatals with 0xDEAD0005.
; ============================================================================
idx_copy_bf16:
    push rdx
    call build_blk_name
    call gg_find_tensor_req
    pop rdx
    cmp dword [rax+GGTensor.type],GGML_TYPE_BF16
    jne .bad_idx
    cmp dword [rax+GGTensor.k],Q4_N_EMBD
    jne .bad_idx
    cmp dword [rax+GGTensor.n],edx
    jne .bad_idx
    cmp dword [rax+GGTensor.experts],1
    jne .bad_idx
    mov rsi,[rax+GGTensor.offset]
    add rsi,[s1_data]
    mov rdi,r14
    mov ecx,edx
    shl rcx,9                   ; rows * 4096 B / 8
    rep movsq
    mov r14,rdi
    ret
.bad_idx:
    mov rdi,0xDEAD0005
    jmp gg_fatal
%endif

; ============================================================================
; repack_q8_to_q4(rsi = src_q8_0, rdi = dst_q4_0, rcx = n_blocks)
; Quantizes n_blocks of 34-byte Q8_0 -> 18-byte Q4_0 (preserves rbx, r12..r15)
; ============================================================================
repack_q8_to_q4:
.q4_blk:
    xor eax,eax
    xor r8d,r8d
.q4_amax:
    movsx edx,byte [rsi+2+r8]
    mov r9d,edx
    sar r9d,31
    xor edx,r9d
    sub edx,r9d
    cmp edx,eax
    cmova eax,edx
    inc r8d
    cmp r8d,32
    jb .q4_amax

    test eax,eax
    jz .q4_zero

    movzx edx,word [rsi]
    vmovd xmm0,edx
    vcvtph2ps xmm0,xmm0
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm0,xmm0,xmm2
    vmulss xmm0,xmm0,[f_inv_7]
    vcvtps2ph xmm0,xmm0,0
    vmovd edx,xmm0
    mov [rdi],dx

    vmovss xmm1,[f_7_0]
    vdivss xmm1,xmm1,xmm2

    xor r8d,r8d
.q4_pack:
    movsx edx,byte [rsi+2+r8]
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1
    vcvtss2si edx,xmm3
    add edx,8
    xor r9d,r9d
    cmp edx,0
    cmovl edx,r9d
    mov r9d,15
    cmp edx,15
    cmovg edx,r9d

    movsx r10d,byte [rsi+18+r8]
    vcvtsi2ss xmm3,xmm3,r10d
    vmulss xmm3,xmm3,xmm1
    vcvtss2si r10d,xmm3
    add r10d,8
    xor r9d,r9d
    cmp r10d,0
    cmovl r10d,r9d
    mov r9d,15
    cmp r10d,15
    cmovg r10d,r9d

    shl r10d,4
    or edx,r10d
    mov [rdi+2+r8],dl
    inc r8d
    cmp r8d,16
    jb .q4_pack
    jmp .q4_next

.q4_zero:
    mov word [rdi],0
    mov rax,0x8888888888888888
    mov [rdi+2],rax
    mov [rdi+10],rax

.q4_next:
    add rsi,34
    add rdi,18
    dec rcx
    jnz .q4_blk
    ret

; ============================================================================
; repack_q5k_to_q4(rsi = src_q5k, rdi = dst_q4_0, rcx = n_sblks)
; Dequantizes each 176B Q5_K super-block (256 elems) -> 8 x 18B Q4_0 blocks.
; Preserves rbx, r12..r15.
; ============================================================================
repack_q5k_to_q4:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi                 ; src Q5_K ptr
    mov r13,rdi                 ; dst Q4_0 ptr
    mov r14,rcx                 ; remaining super-blocks

.sb_lp:
    ; 1. Dequantize 1 Q5_K super-block (256 floats) -> q5k_tmp_f32
    movzx eax,word [r12+0]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0         ; d
    movzx eax,word [r12+2]
    vmovd xmm1,eax
    vcvtph2ps xmm1,xmm1         ; dmin

    lea rbx,[q5k_tmp_f32]
    xor r15d,r15d               ; g = 0..3
.g_lp:
    lea ecx,[r15d*2]
    call .get_sm
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm2,xmm2,xmm0       ; d * sc0
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1       ; dmin * m0

    lea ecx,[r15d*2+1]
    call .get_sm
    vcvtsi2ss xmm4,xmm4,eax
    vmulss xmm4,xmm4,xmm0       ; d * sc1
    vcvtsi2ss xmm5,xmm5,edx
    vmulss xmm5,xmm5,xmm1       ; dmin * m1

    mov eax,r15d
    shl eax,5
    lea r8,[r12+48+rax]         ; qs + g*32
    lea r9,[r12+16]             ; qh
    lea ecx,[r15d*2]            ; bit shift for lo
    mov r10d,1
    shl r10d,cl                 ; mask_lo
    lea r11d,[r10d*2]           ; mask_hi
    xor edx,edx                 ; l = 0..31
.l_lp:
    movzx eax,byte [r8+rdx]
    mov esi,eax
    and eax,15
    test byte [r9+rdx],r10b
    jz .nl
    or eax,16
.nl:
    vcvtsi2ss xmm6,xmm6,eax
    vmulss xmm6,xmm6,xmm2
    vsubss xmm6,xmm6,xmm3
    vmovss [rbx+rdx*4],xmm6

    shr esi,4
    test byte [r9+rdx],r11b
    jz .nh
    or esi,16
.nh:
    vcvtsi2ss xmm6,xmm6,esi
    vmulss xmm6,xmm6,xmm4
    vsubss xmm6,xmm6,xmm5
    vmovss [rbx+rdx*4+128],xmm6

    inc edx
    cmp edx,32
    jb .l_lp

    add rbx,256
    inc r15d
    cmp r15d,4
    jb .g_lp

    ; 2. Quantize 8 x 32-float blocks in q5k_tmp_f32 -> 8 x 18B Q4_0 at r13
    lea rsi,[q5k_tmp_f32]
    mov r15d,8
.q4f_blk:
    vxorps xmm0,xmm0,xmm0       ; amax = 0.0f
    xor edx,edx
.q4f_amax:
    mov eax,[rsi+rdx*4]
    and eax,0x7FFFFFFF
    vmovd xmm1,eax
    vmaxss xmm0,xmm0,xmm1
    inc edx
    cmp edx,32
    jb .q4f_amax

    vmovd eax,xmm0
    test eax,eax
    jz .q4f_zero

    vmulss xmm1,xmm0,[f_inv_7]  ; d4 = amax / 7.0f
    vcvtps2ph xmm2,xmm1,0
    vmovd edx,xmm2
    mov [r13],dx

    vmovss xmm1,[f_7_0]
    vdivss xmm1,xmm1,xmm0       ; inv_s = 7.0f / amax

    xor edx,edx
.q4f_pack:
    vmovss xmm2,[rsi+rdx*4]
    vmulss xmm2,xmm2,xmm1
    vcvtss2si eax,xmm2
    add eax,8
    xor r8d,r8d
    cmp eax,0
    cmovl eax,r8d
    mov r8d,15
    cmp eax,15
    cmovg eax,r8d

    vmovss xmm2,[rsi+rdx*4+64]
    vmulss xmm2,xmm2,xmm1
    vcvtss2si r9d,xmm2
    add r9d,8
    xor r8d,r8d
    cmp r9d,0
    cmovl r9d,r8d
    mov r8d,15
    cmp r9d,15
    cmovg r9d,r8d

    shl r9d,4
    or eax,r9d
    mov [r13+2+rdx],al
    inc edx
    cmp edx,16
    jb .q4f_pack
    jmp .q4f_next

.q4f_zero:
    mov word [r13],0
    mov rax,0x8888888888888888
    mov [r13+2],rax
    mov [r13+10],rax

.q4f_next:
    add rsi,128
    add r13,18
    dec r15d
    jnz .q4f_blk

    add r12,176
    dec r14
    jnz .sb_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.get_sm:
    cmp ecx,4
    jae .sm_hi
    movzx eax,byte [r12+4+rcx]
    and eax,63
    movzx edx,byte [r12+8+rcx]
    and edx,63
    ret
.sm_hi:
    mov r8d,ecx
    sub r8d,4
    movzx eax,byte [r12+12+r8]
    mov edx,eax
    and eax,15
    movzx esi,byte [r12+4+r8]
    shr esi,6
    shl esi,4
    or eax,esi
    shr edx,4
    movzx esi,byte [r12+8+r8]
    shr esi,6
    shl esi,4
    or edx,esi
    ret

; ============================================================================
; qwen4_embed_token(edi = tok_id, rsi = dst_f32_2048)
; Dequantizes row `tok_id` of Q5_K token_embd.weight (8 super-blocks = 1408B)
; ============================================================================
qwen4_embed_token:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov eax,edi
    imul rax,rax,1408
    add rax,[g_tok_embd_host]
    mov r12,rax                 ; src super-block ptr
    mov r13,rsi                 ; dst f32 ptr
    mov r14d,8                  ; 8 super-blocks (2048 elems)

.sb_lp:
    ; Load fp16 d (+0) and dmin (+2) via F16C vcvtph2ps
    movzx eax,word [r12+0]
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0         ; xmm0 = d
    movzx eax,word [r12+2]
    vmovd xmm1,eax
    vcvtph2ps xmm1,xmm1         ; xmm1 = dmin

    ; Loop g = 0..3 (4 groups of 64 elems)
    xor r15d,r15d
.g_lp:
    ; Unpack (sc0, m0) for j0 = 2*g and (sc1, m1) for j1 = 2*g + 1
    lea ecx,[r15d*2]            ; j0
    call .get_sm                ; eax = sc0, edx = m0
    vcvtsi2ss xmm2,xmm2,eax
    vmulss xmm2,xmm2,xmm0       ; xmm2 = d * sc0
    vcvtsi2ss xmm3,xmm3,edx
    vmulss xmm3,xmm3,xmm1       ; xmm3 = dmin * m0

    lea ecx,[r15d*2+1]          ; j1
    call .get_sm                ; eax = sc1, edx = m1
    vcvtsi2ss xmm4,xmm4,eax
    vmulss xmm4,xmm4,xmm0       ; xmm4 = d * sc1
    vcvtsi2ss xmm5,xmm5,edx
    vmulss xmm5,xmm5,xmm1       ; xmm5 = dmin * m1

    ; Bit shifts in qh[l] for lo (2*g) and hi (2*g+1)
    lea r8d,[r15d*2]            ; shift_lo
    lea r9d,[r15d*2+1]          ; shift_hi
    mov eax,r15d
    shl eax,5                   ; g * 32
    lea r10,[r12+48+rax]        ; qs + g*32
    lea r11,[r12+16]            ; qh[0..31]

    xor ebx,ebx                 ; l = 0..31
.l_lp:
    movzx eax,byte [r10+rbx]    ; qs[g*32 + l]
    movzx edx,byte [r11+rbx]    ; qh[l]

    ; Low nibble -> dst[l]
    mov ecx,r8d
    mov edi,edx
    shr edi,cl
    and edi,1
    shl edi,4
    mov esi,eax
    and esi,15
    or esi,edi
    vcvtsi2ss xmm6,xmm6,esi
    vmulss xmm6,xmm6,xmm2
    vsubss xmm6,xmm6,xmm3
    vmovss [r13+rbx*4],xmm6

    ; High nibble -> dst[32 + l]
    mov ecx,r9d
    mov edi,edx
    shr edi,cl
    and edi,1
    shl edi,4
    shr eax,4
    or eax,edi
    vcvtsi2ss xmm6,xmm6,eax
    vmulss xmm6,xmm6,xmm4
    vsubss xmm6,xmm6,xmm5
    vmovss [r13+rbx*4+128],xmm6

    inc ebx
    cmp ebx,32
    jb .l_lp

    add r13,256                 ; 64 floats
    inc r15d
    cmp r15d,4
    jb .g_lp

    add r12,176                 ; next Q5_K super-block
    dec r14d
    jnz .sb_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: ecx = j (0..7), r12 = sb ptr -> eax = sc, edx = m
.get_sm:
    cmp ecx,4
    jae .sm_hi
    movzx eax,byte [r12+4+rcx]
    and eax,63
    movzx edx,byte [r12+8+rcx]
    and edx,63
    ret
.sm_hi:
    movzx eax,byte [r12+8+rcx]  ; scales[j+4]
    mov edx,eax
    and eax,15
    movzx esi,byte [r12+rcx]    ; scales[j-4]
    shr esi,6
    shl esi,4
    or eax,esi

    shr edx,4
    movzx esi,byte [r12+4+rcx]  ; scales[j]
    shr esi,6
    shl esi,4
    or edx,esi
    ret

; ============================================================================
; qwen4_ple_lookup(rdi = tok_history_u32_ptr, esi = pos, rdx = dst_f32_2048)
; Exact 64-bit n-gram hash + 16-row IQ4_NL host-RAM dequantization
; ============================================================================
qwen4_ple_lookup:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,rdx                 ; dst_f32_2048
    ; Build ctx[0], ctx[1], ctx[2] with EOS=248044 window reset
    mov eax,[rdi+rsi*4]
    mov r8d,eax                 ; ctx[0] (current token)
    mov r9d,Q4_PLE_EOS_ID       ; ctx[1] default EOS
    mov r10d,Q4_PLE_EOS_ID      ; ctx[2] default EOS

    test esi,esi
    jz .ctx_ready
    mov eax,[rdi+rsi*4-4]       ; prev 1
    cmp eax,Q4_PLE_EOS_ID
    je .ctx_ready
    mov r9d,eax
    cmp esi,1
    jbe .ctx_ready
    mov eax,[rdi+rsi*4-8]       ; prev 2
    cmp eax,Q4_PLE_EOS_ID
    je .ctx_ready
    mov r10d,eax

.ctx_ready:
    ; mixed2 = (ctx[0] * mult[0]) ^ (ctx[1] * mult[1])
    mov eax,r8d
    imul rax,[ple_mult+0]
    mov edx,r9d
    imul rdx,[ple_mult+8]
    xor rax,rdx
    mov r13,rax                 ; r13 = mixed2

    ; mixed3 = mixed2 ^ (ctx[2] * mult[2])
    mov edx,r10d
    imul rdx,[ple_mult+16]
    xor rax,rdx
    mov r14,rax                 ; r14 = mixed3

    ; Dequantize 16 heads (h = 0..7 use mixed2, h = 8..15 use mixed3)
    xor r15d,r15d               ; h = 0..15
    lea r11,[kvalues_iq4nl]
.h_lp:
    mov rax,r13
    cmp r15d,8
    jb .use_m2
    mov rax,r14
.use_m2:
    xor edx,edx
    div qword [ple_voc+r15*8]   ; rdx = mixed % vocab[h]
    add rdx,[ple_off+r15*8]     ; rdx = row_idx
    imul rdx,rdx,72             ; 72 bytes per IQ4_NL row (4 blocks * 18B)
    add rdx,[g_ple_table_host]  ; rdx = src row ptr

    ; Dequantize 4 IQ4_NL blocks (128 floats) into r12
    mov ecx,4
.blk_lp:
    movzx eax,word [rdx]        ; fp16 d
    vmovd xmm0,eax
    vcvtph2ps xmm0,xmm0         ; xmm0 = d
    add rdx,2
    xor ebx,ebx                 ; j = 0..15
.j_lp:
    movzx eax,byte [rdx+rbx]
    mov esi,eax
    and esi,15
    movsx esi,byte [r11+rsi]
    vcvtsi2ss xmm1,xmm1,esi
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4],xmm1     ; dst[j]

    shr eax,4
    movsx eax,byte [r11+rax]
    vcvtsi2ss xmm1,xmm1,eax
    vmulss xmm1,xmm1,xmm0
    vmovss [r12+rbx*4+64],xmm1  ; dst[j + 16]

    inc ebx
    cmp ebx,16
    jb .j_lp

    add rdx,16
    add r12,128                 ; 32 floats
    dec ecx
    jnz .blk_lp

    inc r15d
    cmp r15d,16
    jb .h_lp

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

%ifdef LMH_SCREEN
%include "lmh_screen.inc"
%endif
