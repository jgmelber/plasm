/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT */

/* ============================================================================
 * dflash2_cpu_bm.ld - Flat RIP-relative PIC Linker Script for DFlash2 CPU Drafter
 *
 * Produces a 100% self-contained flat binary (via objcopy -O binary) with:
 *   - .text.entry at exact offset 0x00 (8-byte-aligned jmp trampoline table)
 *   - 64-byte aligned .rodata and .data (for AVX-512 constant pools)
 *   - ZERO .bss, ZERO .got, ZERO .plt, ZERO dynamic relocations
 * ============================================================================ */

OUTPUT_FORMAT("elf64-x86-64")
OUTPUT_ARCH(i386:x86-64)
ENTRY(_df_bm_entry_table)

SECTIONS
{
    . = 0x0;

    .text : {
        KEEP(*(.text.entry))
        . = ALIGN(16);
        *(.text .text.*)
    }

    . = ALIGN(64);
    .rodata : {
        *(.rodata .rodata.*)
    }

    . = ALIGN(64);
    .data : {
        *(.data .data.*)
    }

    .bss (NOLOAD) : {
        *(.bss .bss.* COMMON)
    }

    .got : {
        *(.got .got.* .got.plt)
    }

    .plt : {
        *(.plt .plt.*)
    }

    .rela : {
        *(.rela.*)
    }

    /DISCARD/ : {
        *(.eh_frame .eh_frame_hdr)
        *(.comment)
        *(.note .note.*)
        *(.interp)
        *(.dynamic)
        *(.dynsym .dynstr .hash .gnu.hash .gnu.version*)
    }
}

ASSERT(SIZEOF(.bss) == 0,  "ERROR: .bss must be empty for flat PIC binary")
ASSERT(SIZEOF(.got) == 0,  "ERROR: .got must be empty (zero GOT required)")
ASSERT(SIZEOF(.plt) == 0,  "ERROR: .plt must be empty (zero PLT required)")
ASSERT(SIZEOF(.rela) == 0, "ERROR: .rela must be empty (zero relocations required)")
