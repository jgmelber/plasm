// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Thin glibc CRT trampoline for linking glibc/pthread-backed cpu_drafter
// into pure-NASM qwen4_dflash2_kfd (whose _start is redefined to dflash2_asm_start).
// Ensures glibc TLS/pthreads are fully initialized before entering dflash2_asm_start
// with the exact raw Linux startup stack layout ([rsp]=argc, [rsp+8]=argv[0], ...).
#include <stdint.h>

extern void dflash2_asm_start(void) __attribute__((noreturn));

int main(int argc, char **argv) {
    // Place [argc, argv[0..n-1], NULL] near the TOP of a 256 KiB downward-growing stack!
    static uint64_t raw_stack[32768] __attribute__((aligned(16)));
    uint64_t *sp = &raw_stack[32768 - 64]; // 16B aligned, ~255.5 KiB headroom below
    int n = (argc > 60) ? 60 : argc;
    sp[0] = (uint64_t)n;
    for (int i = 0; i < n; ++i) {
        sp[1 + i] = (uint64_t)(uintptr_t)argv[i];
    }
    sp[1 + n] = 0;

    __asm__ __volatile__(
        "mov %0, %%rsp\n\t"
        "jmp dflash2_asm_start\n\t"
        :
        : "r"(sp)
        : "memory"
    );
    __builtin_unreachable();
}
