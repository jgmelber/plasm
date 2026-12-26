# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import sys
from pathlib import Path

root = Path(sys.argv[1])
s = (root / "serving/muse_batch_816b.asm").read_text()
m = (root / "muse_main.asm").read_text()


def between(x, a, b):
    i = x.index(a)
    return x[i : x.index(b, i)]


test = s[: s.index("endstruc") + 8].replace("extern cb_s3_mode", "").replace('%include "plasm_prof.inc"', "")
test += """
%define SYS_exit 60
section .bss
global cb_s3_plan, cb_max_seq_pos, packets, argcalls
cb_s3_plan: resq 1
cb_s3_part: resd 1
cb_max_seq_pos: resd 1
cb_kv_base: resq 4
cb_kv_scale_base: resq 4
ws: resb CbGpuWs_size
layer: resb MuseLayer_size
packets: resb 4*128
argcalls: resd 1
section .data
cb_cur_bt_full: dq 101
cb_cur_bt_swa: dq 102
section .text
global cb_partition_s3, test_issue, s3_env
"""
test += between(m, "section .data\nalign 4\nglobal cb_s3_mode", "%endif")
test += between(s, "cb_partition_s3:", "%endif")
test += """
cb_alloc_ka:
    mov eax, [argcalls]
    cmp eax,3
    jae abort_fixture
    shl eax,7
    lea rax,[packets+rax+16]
    ret
cb_get_kern:
    mov eax, esi
    ret
kfd_mgpu_enqueue:
    mov [rdx-16],esi
    mov [rdx-12],ecx
    mov [rdx-8],r8d
    mov [rdx-4],r9d
    inc dword [argcalls]
    xor eax,eax
    xor ecx,ecx
    xor edx,edx
    xor r8d,r8d
    xor r9d,r9d
    xor r10d,r10d
    xor r11d,r11d
    ret
abort_fixture:
    ud2
test_issue:
    push rbx
    push rbp
    push r13
    push r14
    push r15
    sub rsp,48
    mov dword [argcalls],0
    mov ebx,ecx
    mov [rsp+8],edi
    mov [rsp+12],esi
    mov dword [rsp+20],66560
    mov [layer+MuseLayer.is_full_attn],edx
    lea rax,[layer]
    mov [rsp+24],rax
    mov qword [rsp+40],0x10000000
    lea rbp,[ws]
    mov qword [rbp+CbGpuWs.sk_partials],11
    mov qword [rbp+CbGpuWs.attn_gate],22
    mov qword [rbp+CbGpuWs.attn_out_bf16],33
    mov qword [rbp+CbGpuWs.q_rot],44
    mov r14d,7
    jmp .gqa_dispatch_fp8
"""
test += between(s, ".gqa_splitkv_merge:", ".gqa_use_nosplit:")
test += """
.gqa_done:
    mov eax,r13d
    add rsp,48
    pop r15
    pop r14
    pop r13
    pop rbp
    pop rbx
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
"""
Path("fixture.asm").write_text(test)
