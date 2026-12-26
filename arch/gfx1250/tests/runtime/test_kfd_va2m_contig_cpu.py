# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for gfx1250 2 MiB VA alignment and contiguous VRAM allocation.

Tests the live assembly in arch/gfx1250/runtime/kfd_mgpu.asm and kfd_consts.inc
with zero GPU or /dev/kfd access:
  1. Standalone NASM assembly with -Wall -Werror and zero external libc symbols.
  2. Live execution of m_va_alloc_step across 64 KiB and 2 MiB boundaries,
     interleaved small/large allocations, monotonicity, and PLASM_VA_2M=0 fallback.
  3. Live execution of m_vram_contig_flags across exact [2 MiB, 512 MiB] bounds,
     VRAM vs GTT flags, flag preservation, and PLASM_VRAM_CONTIG=0 disable.
  4. Live execution of m_init_vram_opts against synthetic /proc/self/environ blobs
     (unset, "0", "1", "01", combined env strings).
  5. Verification of KFD_MEM_CONTIGUOUS bit value (1 << 23) and non-contiguous
     ioctl retry fallback in both m_alloc_one and kfd_mgpu_alloc_vram_p2p.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
RUNTIME_DIR = REPO_ROOT / "arch/gfx1250/runtime"
KFD_MGPU_ASM = RUNTIME_DIR / "kfd_mgpu.asm"
KFD_CONSTS_INC = RUNTIME_DIR / "kfd_consts.inc"

NASM_FLAGS = [
    "-f",
    "elf64",
    "-Wall",
    "-Werror",
    "-w-unknown-warning",
    "-w-reloc-rel",
    "-w-reloc-abs",
    f"-I{REPO_ROOT / 'toolchain/isa'}/",
    f"-I{REPO_ROOT / 'tools/prof'}/",
    f"-I{RUNTIME_DIR}/",
]

SHIM_ASM = r"""
%include "kfd_mgpu.asm"

section .text
global test_va_step
global test_contig_flags
global test_init_vram_opts

; uint64_t test_va_step(uint64_t *cursor_inout [rdi], uint64_t size [rsi], uint32_t va_2m_en [edx])
test_va_step:
    push rbx
    push rbp
    push r12
    mov [g_va_2m], edx
    lea rbp, [g_gpus]
    mov rax, [rdi]
    mov [rbp + GpuCtx.va_cursor], rax
    mov r12, rsi
    add r12, 4095
    and r12, -4096
    call m_va_alloc_step
    mov rax, [rbp + GpuCtx.va_cursor]
    mov [rdi], rax
    mov rax, rbx
    pop r12
    pop rbp
    pop rbx
    ret

; uint32_t test_contig_flags(uint32_t flags [edi], uint64_t size [rsi], uint32_t contig_en [edx])
test_contig_flags:
    push r12
    mov [g_vram_contig], edx
    mov r12, rsi
    add r12, 4095
    and r12, -4096
    mov eax, edi
    call m_vram_contig_flags
    pop r12
    ret

; void test_init_vram_opts(const char *env_blob [rdi], uint32_t len [esi],
;                          uint32_t *out_va_2m [rdx], uint32_t *out_contig [rcx])
test_init_vram_opts:
    push rbx
    push r12
    push r13
    mov r12, rdx
    mov r13, rcx
    ; Copy env_blob[0..len) into pp_env and double-NUL terminate
    lea r8, [pp_env]
    xor eax, eax
    mov ecx, esi
.cp:
    cmp eax, ecx
    jae .cp_done
    mov bl, [rdi + rax]
    mov [r8 + rax], bl
    inc eax
    jmp .cp
.cp_done:
    mov byte [r8 + rax], 0
    mov byte [r8 + rax + 1], 0
    call m_init_vram_opts
    mov eax, [g_va_2m]
    mov [r12], eax
    mov eax, [g_vram_contig]
    mov [r13], eax
    pop r13
    pop r12
    pop rbx
    ret
"""

DRIVER_C = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define KFD_MEM_VRAM          0x00000001u
#define KFD_MEM_GTT           0x00000002u
#define KFD_MEM_CONTIGUOUS    0x00800000u
#define KFD_MEM_UNCACHED      0x02000000u
#define KFD_MEM_COHERENT      0x04000000u
#define KFD_MEM_NO_SUBSTITUTE 0x10000000u
#define KFD_MEM_PUBLIC        0x20000000u
#define KFD_MEM_EXECUTABLE    0x40000000u
#define KFD_MEM_WRITABLE      0x80000000u

#define KFD_ALLOC_VRAM        (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_NO_SUBSTITUTE)
#define KFD_ALLOC_VRAM_PUBLIC (KFD_ALLOC_VRAM | KFD_MEM_PUBLIC)
#define KFD_ALLOC_VRAM_EXEC   (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
#define KFD_ALLOC_GTT_COH     (KFD_MEM_GTT | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_COHERENT | KFD_MEM_UNCACHED)

#define KIB(x) ((uint64_t)(x) * 1024ULL)
#define MIB(x) ((uint64_t)(x) * 1024ULL * 1024ULL)
#define GIB(x) ((uint64_t)(x) * 1024ULL * 1024ULL * 1024ULL)

extern uint64_t test_va_step(uint64_t *cursor_inout, uint64_t size, uint32_t va_2m_en);
extern uint32_t test_contig_flags(uint32_t flags, uint64_t size, uint32_t contig_en);
extern void test_init_vram_opts(const char *env_blob, uint32_t len,
                                uint32_t *out_va_2m, uint32_t *out_contig);

static uint64_t
align_up(uint64_t x, uint64_t a)
{
    return (x + a - 1ULL) & ~(a - 1ULL);
}

static void
check_va_alignment(void)
{
    /* 1. VA_2M enabled: small allocs stay 64 KiB strided; >=2 MiB snap to 2 MiB */
    uint64_t cur = 0x0000010000010000ULL; /* 64 KiB aligned, NOT 2 MiB aligned */
    uint64_t va;

    /* 4 KiB alloc -> stays at 64 KiB boundary, advances by 64 KiB */
    va = test_va_step(&cur, KIB(4), 1);
    assert(va == 0x0000010000010000ULL);
    assert(cur == 0x0000010000020000ULL);

    /* Just below 2 MiB (2 MiB - 4 KiB) -> stays 64 KiB strided */
    va = test_va_step(&cur, MIB(2) - KIB(4), 1);
    assert(va == 0x0000010000020000ULL);
    assert(cur == 0x0000010000220000ULL);

    /* Exactly 2 MiB from unaligned cursor -> snaps up to next 2 MiB boundary */
    va = test_va_step(&cur, MIB(2), 1);
    assert(va == 0x0000010000400000ULL);
    assert((va & (MIB(2) - 1ULL)) == 0);
    assert(cur == 0x0000010000600000ULL);

    /* Consecutive 2 MiB + 1 byte -> packed cleanly at current 2 MiB boundary, advances by 4 MiB */
    va = test_va_step(&cur, MIB(2) + 1ULL, 1);
    assert(va == 0x0000010000600000ULL);
    assert((va & (MIB(2) - 1ULL)) == 0);
    assert(cur == 0x0000010000A00000ULL);

    /* Interleaved small + large + huge (3 GiB) preserves monotonicity and no overlap */
    const uint64_t seq[] = {
        1ULL, KIB(64), KIB(128), MIB(2), MIB(16), KIB(4), MIB(512), KIB(12), GIB(3)
    };
    uint64_t prev_end = cur;
    for (size_t i = 0; i < sizeof(seq) / sizeof(seq[0]); i++) {
        uint64_t sz4k = align_up(seq[i], KIB(4));
        va = test_va_step(&cur, seq[i], 1);
        assert(va >= prev_end);
        assert(cur >= va + sz4k);
        if (sz4k >= MIB(2)) {
            assert((va & (MIB(2) - 1ULL)) == 0);
            assert((cur & (MIB(2) - 1ULL)) == 0);
            assert(cur == va + align_up(sz4k, MIB(2)));
        } else {
            assert(va == prev_end);
            assert(cur == va + align_up(sz4k, KIB(64)));
        }
        prev_end = cur;
    }

    /* 2. VA_2M disabled: preserves legacy 64 KiB cursor stride even for >= 2 MiB */
    cur = 0x0000010000010000ULL;
    va = test_va_step(&cur, MIB(2), 0);
    assert(va == 0x0000010000010000ULL);
    assert(cur == 0x0000010000210000ULL);

    va = test_va_step(&cur, MIB(2) + KIB(4), 0);
    assert(va == 0x0000010000210000ULL);
    assert(cur == 0x0000010000420000ULL);
}

static void
check_contig_flags(void)
{
    /* Exact boundary checks with contig enabled */
    assert(test_contig_flags(KFD_ALLOC_VRAM, KIB(4), 1) == KFD_ALLOC_VRAM);
    assert(test_contig_flags(KFD_ALLOC_VRAM, MIB(2) - KIB(4), 1) == KFD_ALLOC_VRAM);
    assert(test_contig_flags(KFD_ALLOC_VRAM, MIB(2), 1) == (KFD_ALLOC_VRAM | KFD_MEM_CONTIGUOUS));
    assert(test_contig_flags(KFD_ALLOC_VRAM_PUBLIC, MIB(2), 1) == (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_CONTIGUOUS));
    assert(test_contig_flags(KFD_ALLOC_VRAM_EXEC, MIB(128), 1) == (KFD_ALLOC_VRAM_EXEC | KFD_MEM_CONTIGUOUS));
    assert(test_contig_flags(KFD_ALLOC_VRAM_PUBLIC, MIB(512), 1) == (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_CONTIGUOUS));
    assert(test_contig_flags(KFD_ALLOC_VRAM_PUBLIC, MIB(512) + KIB(4), 1) == KFD_ALLOC_VRAM_PUBLIC);
    assert(test_contig_flags(KFD_ALLOC_VRAM_PUBLIC, GIB(3), 1) == KFD_ALLOC_VRAM_PUBLIC);

    /* Non-VRAM (GTT) must never get KFD_MEM_CONTIGUOUS */
    assert(test_contig_flags(KFD_ALLOC_GTT_COH, MIB(4), 1) == KFD_ALLOC_GTT_COH);
    assert(test_contig_flags(KFD_ALLOC_GTT_COH, MIB(64), 1) == KFD_ALLOC_GTT_COH);

    /* Disabled via PLASM_VRAM_CONTIG=0: never sets KFD_MEM_CONTIGUOUS */
    assert(test_contig_flags(KFD_ALLOC_VRAM, MIB(2), 0) == KFD_ALLOC_VRAM);
    assert(test_contig_flags(KFD_ALLOC_VRAM_PUBLIC, MIB(64), 0) == KFD_ALLOC_VRAM_PUBLIC);
    assert(test_contig_flags(KFD_ALLOC_VRAM_PUBLIC, MIB(512), 0) == KFD_ALLOC_VRAM_PUBLIC);
}

static void
check_env_parsing(void)
{
    uint32_t va2m = 99, contig = 99;

    /* Empty environment -> both default to 1 */
    test_init_vram_opts("", 0, &va2m, &contig);
    assert(va2m == 1 && contig == 1);

    /* PLASM_VA_2M=0 disables only va2m */
    const char e1[] = "FOO=bar\0PLASM_VA_2M=0\0BAZ=1\0";
    test_init_vram_opts(e1, (uint32_t)(sizeof(e1) - 1), &va2m, &contig);
    assert(va2m == 0 && contig == 1);

    /* PLASM_VRAM_CONTIG=0 disables only contig */
    const char e2[] = "PLASM_VRAM_CONTIG=0\0";
    test_init_vram_opts(e2, (uint32_t)(sizeof(e2) - 1), &va2m, &contig);
    assert(va2m == 1 && contig == 0);

    /* Both set to 0 */
    const char e3[] = "PLASM_VA_2M=0\0PLASM_VRAM_CONTIG=0\0";
    test_init_vram_opts(e3, (uint32_t)(sizeof(e3) - 1), &va2m, &contig);
    assert(va2m == 0 && contig == 0);

    /* Non-"0" values ("1", "01", "") keep enabled */
    const char e4[] = "PLASM_VA_2M=1\0PLASM_VRAM_CONTIG=01\0";
    test_init_vram_opts(e4, (uint32_t)(sizeof(e4) - 1), &va2m, &contig);
    assert(va2m == 1 && contig == 1);

    const char e5[] = "PLASM_VA_2M=01\0PLASM_VRAM_CONTIG=\0";
    test_init_vram_opts(e5, (uint32_t)(sizeof(e5) - 1), &va2m, &contig);
    assert(va2m == 1 && contig == 1);
}

int
main(void)
{
    check_va_alignment();
    check_contig_flags();
    check_env_parsing();
    printf("PASS kfd_mgpu va2m + contig CPU tests\n");
    return 0;
}
"""


def _require_tools():
    for tool in ("nasm", "gcc", "nm"):
        if shutil.which(tool) is None:
            pytest.skip(f"requires {tool}")


def test_kfd_mgpu_assembles_clean_and_zero_libc(tmp_path: Path) -> None:
    _require_tools()
    obj = tmp_path / "kfd_mgpu.o"
    subprocess.run(
        ["nasm", *NASM_FLAGS, str(KFD_MGPU_ASM), "-o", str(obj)],
        check=True,
    )
    nm_undef = subprocess.run(["nm", "-u", str(obj)], capture_output=True, text=True, check=True)
    assert nm_undef.stdout.strip() == "", f"unexpected external symbols:\n{nm_undef.stdout}"

    nm_def = subprocess.run(["nm", "--defined-only", "-g", str(obj)], capture_output=True, text=True, check=True)
    globals_set = {line.split()[-1] for line in nm_def.stdout.splitlines() if line.strip()}
    for expected in ("kfd_mgpu_init", "kfd_mgpu_alloc_vram", "kfd_mgpu_alloc_vram_p2p"):
        assert expected in globals_set


def test_kfd_consts_and_fallback_structure() -> None:
    consts = KFD_CONSTS_INC.read_text()
    m = re.search(r"%define\s+KFD_MEM_CONTIGUOUS\s+(0x[0-9a-fA-F]+)", consts)
    assert m is not None, "KFD_MEM_CONTIGUOUS missing from kfd_consts.inc"
    assert int(m.group(1), 16) == (1 << 23)

    src = KFD_MGPU_ASM.read_text()
    # Both m_alloc_one and kfd_mgpu_alloc_vram_p2p strip KFD_MEM_CONTIGUOUS and retry once on failure
    assert src.count("~KFD_MEM_CONTIGUOUS") == 2


def test_kfd_va2m_and_contig_live_helpers(tmp_path: Path) -> None:
    _require_tools()
    shim_asm = tmp_path / "shim.asm"
    shim_asm.write_text(SHIM_ASM)
    shim_o = tmp_path / "shim.o"
    subprocess.run(
        ["nasm", *NASM_FLAGS, str(shim_asm), "-o", str(shim_o)],
        check=True,
    )

    driver_c = tmp_path / "driver.c"
    driver_c.write_text(DRIVER_C)
    exe = tmp_path / "test_va2m_contig"
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c11",
            "-no-pie",
            str(driver_c),
            str(shim_o),
            "-o",
            str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "PASS kfd_mgpu va2m + contig CPU tests" in res.stdout
