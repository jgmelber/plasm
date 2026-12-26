# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests of toolchain/verify/x86_call_clobber.py: a register read after a call clobbered it.

CPU-only; needs nasm (NASM=<path>, default: nasm on PATH) and GNU objdump. Every case is a few lines of
host code assembled to an object, with the registers the checker must report and no others:

  * an address kept in r10 / r11 across kfd_enqueue (the dense attention of qwen4_verify_b8 did that:
    the engine queued the second kernel with what kfd_enqueue left in the two registers);
  * the ways the engines keep such a value: worked out again, saved on the stack, a callee-saved register;
  * the clobber through a helper of the object, and a helper that restores what it clobbered;
  * a helper that returns its result in a register of its own;
  * a call on one of two paths; rax / rdx as results; syscall; the zeroing idiom; implicit operands;
  * a function that ends in exit, which does not fall into the one behind it;
  * an instruction the table does not know is an error, not a pass.
"""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "toolchain" / "verify"))
import x86_call_clobber

NASM = os.environ.get("NASM") or shutil.which("nasm")
HEAD = """
bits 64
default rel
extern kfd_enqueue
extern kfd_alloc
section .bss
g_ptr: resq 4
section .text
"""

# name, source, the registers reported (by address, then by name)
CASES = (
    (
        "kept across kfd_enqueue",
        """
f:  mov r10,[g_ptr]
    mov r11,[g_ptr+8]
    mov r9,[g_ptr+16]
    mov [r9+0x28],r10
    mov [r9+0x30],r11
    call kfd_enqueue
    mov r9,[g_ptr+16]
    mov [r9+0x10],r10
    mov [r9+0x18],r11
    call kfd_enqueue
    ret
""",
        ["r10", "r11"],
    ),
    (
        "worked out again",
        """
f:  mov r10,[g_ptr]
    call kfd_enqueue
    mov r9,[g_ptr+16]
    mov r10,[g_ptr]
    mov [r9+0x10],r10
    ret
""",
        [],
    ),
    (
        "saved on the stack",
        """
f:  mov r10,[g_ptr]
    push r10
    call kfd_enqueue
    mov r9,[g_ptr+16]
    mov rdx,[rsp]
    mov [r9+0x10],rdx
    pop r10
    mov [r9+0x18],r10
    ret
""",
        [],
    ),
    (
        "callee-saved register",
        """
f:  mov r12,[g_ptr]
    mov rbp,[g_ptr+8]
    call kfd_enqueue
    mov [r12],rbp
    ret
""",
        [],
    ),
    (
        "through a helper",
        """
enq:
    mov rdi,[g_ptr]
    jmp kfd_enqueue
f:  mov r10,[g_ptr]
    mov r8,[g_ptr+8]
    call enq
    mov [rbx],r10
    mov [rbx+8],r8
    ret
""",
        ["r10", "r8"],
    ),
    (
        "a helper that restores",
        """
enq:
    push rcx
    push r10
    call kfd_enqueue
    pop r10
    pop rcx
    ret
f:  mov r10,[g_ptr]
    mov ecx,5
    mov r11,[g_ptr+8]
    call enq
    mov [rbx],r10
    mov [rbx+8],rcx
    mov [rbx+16],r11
    ret
""",
        ["r11"],
    ),
    (
        "a helper with a result register of its own",
        """
pick:
    lea rdi,[g_ptr]
    ret
f:  call kfd_enqueue
    call pick
    mov rax,[rdi]
    mov [rbx],rsi
    ret
""",
        ["rsi"],
    ),
    (
        "a call on one of two paths",
        """
f:  mov r10,[g_ptr]
    test eax,eax
    jz .skip
    call kfd_enqueue
.skip:
    mov [rbx],r10
    ret
""",
        ["r10"],
    ),
    (
        "rax and rdx are results, but not rdx of kfd_enqueue",
        """
f:  call kfd_alloc
    mov [rbx],rax
    mov [rbx+8],rdx
    call kfd_enqueue
    mov [rbx],rax
    mov [rbx+8],rdx
    ret
""",
        ["rdx"],
    ),
    (
        "syscall",
        """
f:  mov ecx,5
    mov r11,[g_ptr]
    mov rdi,[g_ptr+8]
    mov eax,228
    syscall
    mov [rbx],rdi
    mov [rbx+8],rcx
    mov [rbx+16],r11
    ret
""",
        ["rcx", "r11"],
    ),
    (
        "zeroing idiom and implicit operands",
        """
f:  call kfd_enqueue
    xor r9d,r9d
    mov [rbx],r9
    mov rdi,[g_ptr]
    xor eax,eax
    rep stosq
    mov rax,[g_ptr]
    div r8
    ret
""",
        ["rcx", "r8", "rdx"],
    ),
    (
        "exit does not return",
        """
pick:
    test eax,eax
    jz .ok
    jmp fatal
.ok:
    ret
fatal:
    mov edi,1
    mov eax,60
    syscall
behind:
    jmp kfd_enqueue
f:  mov r10,[g_ptr]
    call pick
    mov [rbx],r10
    ret
""",
        [],
    ),
)


def build(tmp, name, body):
    src = Path(tmp) / f"{name}.asm"
    src.write_text(HEAD + body)
    obj = src.with_suffix(".o")
    subprocess.check_call([NASM, "-f", "elf64", str(src), "-o", str(obj)])
    return obj


def main():
    if not NASM or not shutil.which("objdump"):
        sys.exit("test_x86_call_clobber.py needs nasm (NASM=<path>) and GNU objdump")
    checks = 0
    with tempfile.TemporaryDirectory() as tmp:
        for n, (name, body, want) in enumerate(CASES):
            obj = x86_call_clobber.Obj(str(build(tmp, f"case{n}", body)))
            found = obj.check()
            got = [line.split(" reads ")[1].split(",")[0] for line in found]
            assert got == want, f"{name}: reported {got}, expected {want}\n" + "\n".join(found)
            checks += 1
        # a finding names the instruction, the callee and the call
        text = x86_call_clobber.Obj(str(build(tmp, "msg", CASES[0][1]))).check()[0]
        assert "`mov QWORD PTR [r9+0x10],r10` reads r10, which the call to kfd_enqueue at f+0x" in text, text
        checks += 1
        # the command line: 0 clean, 1 finding, 2 for an instruction that is not in the table or a bad file
        clean, bad = build(tmp, "clean", CASES[1][1]), build(tmp, "bad", CASES[0][1])
        unknown = build(tmp, "unknown", "f:  call kfd_enqueue\n    xlatb\n    ret\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rcs = [x86_call_clobber.main([str(p)]) for p in (clean, bad, unknown, Path(tmp) / "missing.o")]
            rc_both = x86_call_clobber.main([str(clean), str(bad)])
        assert rcs == [0, 1, 2, 2] and rc_both == 1, (rcs, rc_both, out.getvalue())
        assert "xlat" in out.getvalue() and ": OK" in out.getvalue(), out.getvalue()
        checks += 2
    print(f"x86_call_clobber.py test PASS ({checks} checks, {len(CASES)} cases)")


if __name__ == "__main__":
    main()
