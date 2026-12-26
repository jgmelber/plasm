# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the x86 descriptor-cache lookup with synthetic addresses, CPU only."""

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import pytest

RUNTIME = Path(__file__).resolve().parents[1] / "runtime/kfd_mgpu.asm"


def test_rank_local_descriptor_cache(tmp_path):
    for tool in ("nasm", "ld"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    source = RUNTIME.read_text()
    count = re.search(r"(?m)^%define MGPU_MAX_GPUS .*$", source)[0]
    table = re.search(r"(?m)^g_desc_cache:.*$", source)[0]
    clear = re.search(r"(?s)    lea rdi,\[g_desc_cache\].*?rep stosq", source)[0]
    lookup = source.split("; Host-cached lookup of desc", 1)[1].split("\n", 1)[1]
    lookup = lookup.split(".desc_ready:", 1)[0]
    # Replace just the descriptor read. Return the tag as the synthetic payload.
    lookup, changed = re.subn(r"(?m)^    mov rax,\[rsi\].*$", "    inc qword [misses]\n    mov rax,rsi", lookup)
    assert changed == 1
    asm = tmp_path / "probe.asm"
    asm.write_text(f"""bits 64
default rel
{count}
section .bss
{table}
global misses
misses: resq 1
section .text
global clear_table, lookup
clear_table:
{clear}
    ret
lookup:
{lookup}
.desc_ready:
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
""")
    subprocess.run(["nasm", "-f", "elf64", "probe.asm", "-o", "probe.o"], cwd=tmp_path, check=True)
    subprocess.run(["ld", "-shared", "-Bsymbolic", "probe.o", "-o", "probe.so"], cwd=tmp_path, check=True)
    lib = ctypes.CDLL(str(tmp_path / "probe.so"))
    lib.lookup.argtypes = [ctypes.c_uint32, ctypes.c_uint64]
    lib.lookup.restype = ctypes.c_uint64
    lib.clear_table.restype = None
    misses = ctypes.c_uint64.in_dll(lib, "misses")

    # Four ranks with identical lower addresses. Each descriptor should miss
    # once per rank, even when all four ranks alternate at every dispatch.
    for _ in range(2):
        lib.clear_table()
        misses.value = 0
        for _ in range(8):
            for kernel in range(32):
                for rank in range(4):
                    va = (1 << 40) + (rank << 39) + (kernel << 16)
                    assert lib.lookup(rank, va) == va
        assert misses.value == 4 * 32

    # Aliases within one rank still require a full tag comparison.
    a = 1 << 40
    b = a + (1 << 32)
    before = misses.value
    for va in (a, b, b, a):
        assert lib.lookup(0, va) == va
    assert misses.value - before == 2
