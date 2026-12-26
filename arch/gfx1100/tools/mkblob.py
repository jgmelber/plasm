#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""mkblob.py - turn a linked gfx11 AMDGPU code object into a Plasm kernel blob.

Plasm loads each kernel as one flat blob (arch/gfx1201/engines/qwen4/main.asm incbin): a 64-byte
HSA kernel descriptor at offset 0, zero padding, the machine code at offset 256, and
kernel_code_entry_byte_offset (descriptor +0x10) = 256. kfd_enqueue computes the code address
as desc_va + [desc_va + 0x10] and writes it >> 8 to COMPUTE_PGM_LO, so the code must be
256-byte aligned relative to a 256-byte aligned descriptor.

Usage: mkblob.py <linked.so> <kernel_name> <out.bin>
The input object must already have passed build_kernels.sh's native gfx11.0 stage.
Keep the assembler's descriptor (.amdhsa_kernel), except for the entry offset.
"""

import struct
import sys
from pathlib import Path

ENTRY_OFF = 256


def symbols(elf):
    (e_shoff,) = struct.unpack_from("<Q", elf, 0x28)
    e_shentsize, e_shnum = struct.unpack_from("<HH", elf, 0x3A)
    secs = []
    for i in range(e_shnum):
        sh = struct.unpack_from("<IIQQQQIIQQ", elf, e_shoff + i * e_shentsize)
        secs.append(sh)
    out = {}
    for sh in secs:
        if sh[1] not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        strtab = secs[sh[6]]
        for j in range(sh[5] // 24):
            st_name, _st_info, _st_other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", elf, sh[4] + j * 24
            )
            if st_shndx == 0 or st_shndx >= len(secs):
                continue
            nb = elf[strtab[4] + st_name : elf.index(b"\0", strtab[4] + st_name)]
            sec = secs[st_shndx]
            out[nb.decode()] = (sec[4] + (st_value - sec[3]), st_size)
    return out


def main():
    so, name, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    elf = Path(so).read_bytes()
    assert elf[:4] == b"\x7fELF" and struct.unpack_from("<H", elf, 0x12)[0] == 224, "not AMDGPU ELF"
    syms = symbols(elf)
    kd_off, kd_size = syms[name + ".kd"]
    code_off, code_size = syms[name]
    assert kd_size == 64, kd_size
    assert code_size > 0 and code_size % 4 == 0, code_size
    kd = bytearray(elf[kd_off : kd_off + 64])
    struct.pack_into("<q", kd, 0x10, ENTRY_OFF)
    blob = bytes(kd) + b"\0" * (ENTRY_OFF - 64) + elf[code_off : code_off + code_size]
    rsrc1, rsrc2 = struct.unpack_from("<II", kd, 0x30)
    if ((rsrc2 >> 1) & 31) + ((rsrc2 >> 7) & 15).bit_count() != 16:
        sys.exit(f"{name}: unpadded SGPR inputs; use build_kernels.sh --native")
    Path(dst).write_bytes(blob)
    print(
        f"{name}: code {code_size} B, rsrc1 0x{rsrc1:08x} rsrc2 0x{rsrc2:08x} "
        f"rsrc3 0x{struct.unpack_from('<I', kd, 0x2C)[0]:08x} props 0x{struct.unpack_from('<H', kd, 0x38)[0]:04x}"
    )


if __name__ == "__main__":
    main()
