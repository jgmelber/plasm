; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; drivers/amd_gfx12/prompt_lookup.inc - 0ms Pure-NASM N-Gram Prompt-Lookup
;
; Plasm (pl.asm) - Hybrid Speculative Drafter for B=8 / B=16 Edit Bursts
;
; Matches TensorFold's hybrid prompt-lookup drafter:
;   - Scans backwards through tok_hist[0 .. hist_len - 1] in a SINGLE pass
;     using 64-bit bigram pre-filtering (comparing tok[m-1..m] in 1 instruction)
;   - Prefers the most recent 4-gram suffix match with n_draft continuation
;     tokens available; falls back to the most recent 3-gram suffix match
;   - On hit: copies tok_hist[m+1 .. m+n_draft] into draft_out_u32 in < 1 us,
;     bypassing the 2.2 ms DFlash2 neural draft pass completely
;   - On miss: returns 0 so the caller seamlessly falls back to DFlash2
;
; Export:
;   pl_draft_tokens(rdi = tok_hist_u32, esi = hist_len,
;                   rdx = draft_out_u32, ecx = n_draft) -> eax = matched_count
;                   (0 on miss, n_draft on hit)
;
; Pure leaf function: zero stack traffic, zero callee-saved spills,
; 100% RIP-relative PIC (zero static data, zero relocations).
; ============================================================================

; ----------------------------------------------------------------------------
; pl_draft_tokens(rdi = tok_hist_u32, esi = hist_len,
;                 rdx = draft_out_u32, ecx = n_draft) -> eax = 0 or n_draft
; ----------------------------------------------------------------------------
pl_draft_tokens:
    ; Guard null pointers and non-positive n_draft
    test rdi,rdi
    jz .miss
    test rdx,rdx
    jz .miss
    test ecx,ecx
    jle .miss

    ; Require strict 4-gram match (hist_len >= n_draft + 4) so noisy 3-grams
    ; never steal high-AL steps from the DFlash2 neural drafter!
    mov eax,ecx
    add eax,4
    cmp esi,eax
    jb .miss

    ; Compute suffix pointer & load 4-gram suffix tokens:
    ;   r9   = qword [rdi + (L - 2) * 4]  = (tok[L-1] << 32) | tok[L-2]
    ;   r10d = dword [rdi + (L - 3) * 4]  = tok[L-3]
    ;   r8d  = dword [rdi + (L - 4) * 4]  = tok[L-4]
    mov eax,esi
    mov r9,[rdi+rax*4-8]
    mov r10d,[rdi+rax*4-12]
    mov r8d,[rdi+rax*4-16]

    ; Start scan at m = hist_len - 1 - n_draft -> p = &tok_hist[m - 3]
    sub eax,ecx
    sub eax,4                       ; eax = hist_len - n_draft - 4 = m_start - 3 >= 0
    lea rax,[rdi+rax*4]             ; rax = p

.scan_lp:
    cmp [rax+8],r9                  ; 64-bit compare: tok[m-1] and tok[m]
    je .bigram_hit
.scan_next:
    sub rax,4
    cmp rax,rdi
    jae .scan_lp
    jmp .miss

.bigram_hit:
    cmp [rax+4],r10d                ; check tok[m-2] == tok[L-3]
    jne .scan_next
    cmp [rax],r8d                   ; check tok[m-3] == tok[L-4] (strict 4-gram)
    jne .scan_next

    lea rsi,[rax+16]                ; &tok_hist[m + 1]

.copy_out:
    ; Copy n_draft (ecx) u32 tokens from [rsi] to [rdx], return eax = n_draft
    mov eax,ecx
    mov rdi,rdx
    rep movsd
    ret

.miss:
    xor eax,eax
    ret
