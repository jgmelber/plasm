#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""hsaco2plasm.py - turn a compiled gfx1250 code object into a plasm flat kernel.

Input : <tag>.hsaco and <tag>.json from compile_util.compile_kernel().
Output: <out>/<name>.bin  plasm flat image (64 B descriptor, pad to 256, code)
        <out>/<name>.asm  NASM source that assembles to the same bytes:
                          descriptor and code as dd words, each code line
                          commented with its llvm-objdump disassembly
        <out>/<name>.inc  NASM %defines: launch geometry and kernarg offsets

Checks: one kernel, no relocations, kernel at the start of .text, no private
segment, no dynamic stack, no VGPR spills, wave32, LDS <= 320 KiB, s_endpgm present,
no legacy s_waitcnt. The descriptor is copied verbatim except
kernel_code_entry_byte_offset (set to 256) and group_segment_fixed_size (set to
the Triton dynamic LDS size, so the image carries its own LDS need).

The flat image needs a 1-D grid of num_programs * block_x work-items and
kernarg_size bytes of kernargs, with the trailing Triton scratch pointers 0.
"""

import argparse
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

ENTRY = 256
MAX_LDS = 320 * 1024
KCP_WAVE32 = 0x0400


def elf_sections(raw):
    (e_shoff,) = struct.unpack_from("<Q", raw, 0x28)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 0x3A)
    secs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, typ, _flags, addr, offset, size, link, _info, _align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", raw, off
        )
        secs.append(
            {
                "name_off": name,
                "type": typ,
                "addr": addr,
                "offset": offset,
                "size": size,
                "link": link,
                "entsize": entsize,
            }
        )
    strtab = secs[e_shstrndx]
    for s in secs:
        end = raw.index(b"\0", strtab["offset"] + s["name_off"])
        s["name"] = raw[strtab["offset"] + s["name_off"] : end].decode()
    return secs


def elf_symbols(raw, secs):
    out = []
    for s in secs:
        if s["type"] != 2:  # SHT_SYMTAB
            continue
        strs = secs[s["link"]]
        for i in range(s["size"] // 24):
            st_name, st_info, _, st_shndx, st_value, st_size = struct.unpack_from("<IBBHQQ", raw, s["offset"] + i * 24)
            end = raw.index(b"\0", strs["offset"] + st_name)
            out.append(
                {
                    "name": raw[strs["offset"] + st_name : end].decode(),
                    "type": st_info & 0xF,
                    "shndx": st_shndx,
                    "value": st_value,
                    "size": st_size,
                }
            )
    return out


def va_to_off(secs, va):
    for s in secs:
        if s["addr"] and s["addr"] <= va < s["addr"] + s["size"] and s["type"] != 8:
            return s["offset"] + va - s["addr"]
    raise ValueError(f"VA 0x{va:x} not in a loaded section")


def disassemble(objdump, hsaco):
    """Map .text VA -> instruction text from llvm-objdump."""
    out = subprocess.check_output([objdump, "-d", "--mcpu=gfx1250", "--no-show-raw-insn", str(hsaco)], text=True)
    insts = {}
    labels = {}
    n_inst_lines = 0
    for ln in out.splitlines():
        if re.search(r"//\s*[0-9A-Fa-f]{6,}:", ln):
            n_inst_lines += 1
        # branches end with a "<sym+0x...>" target annotation
        m = re.match(r"^\s+(\S.*?)\s*//\s*([0-9A-Fa-f]+):(?:\s+[0-9A-Fa-f]{8})*(?:\s+<[^>]*>)?\s*$", ln)
        if m:
            insts[int(m.group(2), 16)] = m.group(1).strip()
            continue
        m = re.match(r"^([0-9a-f]+) <([^>]+)>:", ln)
        if m:
            labels[int(m.group(1), 16)] = m.group(2)
    if len(insts) != n_inst_lines:
        raise SystemExit(f"objdump parse: matched {len(insts)} of {n_inst_lines} instruction lines")
    return insts, labels


def import_kernel(hsaco, meta, out_dir, name, objdump):
    raw = Path(hsaco).read_bytes()
    md = json.loads(Path(meta).read_text())
    secs = elf_sections(raw)
    errs = []
    for s in secs:
        if s["type"] in (4, 9) and s["size"]:
            errs.append(f"relocation section {s['name']} ({s['size']} B)")
    syms = elf_symbols(raw, secs)
    kds = [s for s in syms if s["name"].endswith(".kd") and s["type"] == 1]
    if len(kds) != 1:
        raise SystemExit(f"expected one kernel descriptor, found {len(kds)}")
    kname = kds[0]["name"][:-3]
    fn = next(s for s in syms if s["name"] == kname and s["type"] == 2)
    text = next(s for s in secs if s["name"] == ".text")
    if fn["value"] != text["addr"]:
        errs.append(f"kernel not at start of .text (0x{fn['value']:x} vs 0x{text['addr']:x})")
    funcs = [s for s in syms if s["type"] == 2 and s["name"] != kname]
    if funcs:
        errs.append(f"extra functions in .text: {[f['name'] for f in funcs]}")

    kd = bytearray(raw[va_to_off(secs, kds[0]["value"]) :][:64])
    grp, priv, kargs = struct.unpack_from("<III", kd, 0)
    kcp, preload = struct.unpack_from("<HH", kd, 56)
    rsrc3, rsrc1, rsrc2 = struct.unpack_from("<III", kd, 44)
    lds = max(grp, int(md.get("shared", 0)))
    m = md["meta"]
    # Kernarg preload (descriptor +0x3A) is supported: the CP's fetch unit copies the kernarg dwords into user SGPRs
    # when the kernarg segment is mapped executable (KFD_ALLOC_KERNARG; krun and the Ergo engine do). A preload
    # kernel dispatched with kernargs in non-executable memory takes a CPF permission fault and hangs the queue.
    if priv or m.get("private_segment_fixed_size", "0") != "0":
        errs.append(f"private segment {priv} B (kernel spills or uses scratch)")
    if m.get("uses_dynamic_stack") == "true":
        errs.append("dynamic stack")
    if m.get("vgpr_spill_count", "0") != "0":
        errs.append(f"VGPR spills {m.get('vgpr_spill_count')}")
    # SGPR spills go to VGPR lanes when there is no private segment (checked above).
    if not kcp & KCP_WAVE32:
        errs.append("descriptor lacks wave32")
    if lds > MAX_LDS:
        errs.append(f"LDS {lds} > {MAX_LDS}")
    if md.get("global_scratch_size") or md.get("profile_scratch_size"):
        errs.append("kernel needs Triton global/profile scratch")
    struct.pack_into("<I", kd, 0, lds)
    struct.pack_into("<q", kd, 16, ENTRY)

    # Code: the function bytes, padded to 4 B (s_code_end padding dropped).
    code = raw[va_to_off(secs, fn["value"]) :][: fn["size"]]
    code += b"\0" * (-len(code) % 4)
    image = bytes(kd) + b"\0" * (ENTRY - 64) + code

    insts, _ = disassemble(objdump, hsaco)
    body = "\n".join(insts[a] for a in sorted(insts))
    if "s_endpgm" not in body:
        errs.append("no s_endpgm")
    if re.search(r"^s_waitcnt\b", body, re.MULTILINE):
        errs.append("legacy s_waitcnt")
    if errs:
        raise SystemExit(f"{name}: import refused:\n  " + "\n  ".join(errs))

    # Kernarg names: non-constexpr signature entries in order, then Triton scratch.
    names = [k for k, v in md["signature"].items() if v != "constexpr"] + ["global_scratch", "profile_scratch"]
    ka = md["kernargs"]
    if len(ka) != len(names):
        raise SystemExit(f"kernarg count {len(ka)} != signature count {len(names)}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.bin").write_bytes(image)

    up = name.upper()
    inc = [
        f"; {name}.inc - generated by hsaco2plasm.py from {Path(hsaco).name}",
        f"%define {up}_BLOCK_X {md['block_size']}",
        f"%define {up}_LDS {lds}",
        f"%define {up}_KARG_SIZE {kargs}",
        f"%define {up}_VGPRS {m.get('vgpr_count')}",
    ]
    for (_, off, size, kind), n in zip(ka, names):
        inc.append(f"%define {up}_KA_{n.upper()} {off:<4}  ; {size} B {kind} {md['signature'].get(n, '*')}")
    (out / f"{name}.inc").write_text("\n".join(inc) + "\n")

    asm = [
        f"; {name}.asm - generated by hsaco2plasm.py; do not edit by hand.",
        f"; Source kernel : {kname}",
        f"; Compiled from : Gluon/Triton for gfx1250 wave32 (tag {md.get('tag')})",
        "; Constexprs    : " + ", ".join(f"{k}={v}" for k, v in md.get("constexprs", {}).items()),
        (
            f"; Launch        : block_x={md['block_size']}, grid_x=num_programs*{md['block_size']}, "
            f"lds_bytes={lds}, kernarg={kargs} B"
        ),
        (
            f"; Registers     : vgpr={m.get('vgpr_count')} sgpr={m.get('sgpr_count')} "
            f"sgpr_spills_to_vgpr_lanes={m.get('sgpr_spill_count', '0')}"
        ),
        "; Kernargs:",
    ]
    for (_, off, size, kind), n in zip(ka, names):
        asm.append(f";   +0x{off:03x} {size} {n}")
    asm += [
        "bits 64",
        "",
        "; amd_kernel_descriptor_t (verbatim from the code object; entry offset and LDS patched)",
        f"    dd 0x{struct.unpack_from('<I', kd, 0)[0]:08x}  ; group_segment_fixed_size = {lds}",
        f"    dd 0x{priv:08x}  ; private_segment_fixed_size",
        f"    dd 0x{kargs:08x}  ; kernarg_size",
        "    dd 0x00000000  ; reserved",
        f"    dq {ENTRY}  ; kernel_code_entry_byte_offset",
        "    times 20 db 0  ; reserved",
        f"    dd 0x{rsrc3:08x}  ; compute_pgm_rsrc3",
        f"    dd 0x{rsrc1:08x}  ; compute_pgm_rsrc1",
        f"    dd 0x{rsrc2:08x}  ; compute_pgm_rsrc2",
        f"    dw 0x{kcp:04x}  ; kernel_code_properties",
        f"    dw 0x{preload:04x}  ; kernarg_preload",
        f"    dd 0x{struct.unpack_from('<I', kd, 60)[0]:08x}  ; reserved",
        f"    times ({ENTRY} - 64) db 0",
        "",
        "; code",
    ]
    addrs = sorted(a for a in insts if fn["value"] <= a < fn["value"] + fn["size"])
    for i, a in enumerate(addrs):
        end = addrs[i + 1] if i + 1 < len(addrs) else fn["value"] + len(code)
        o = a - fn["value"]
        words = struct.unpack_from(f"<{(end - a) // 4}I", code, o)
        asm.append(f"    dd {', '.join(f'0x{w:08x}' for w in words):<46} ; {o:05x}: {insts[a]}")
    (out / f"{name}.asm").write_text("\n".join(asm) + "\n")
    return out / f"{name}.bin", out / f"{name}.asm", len(code), lds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", help="compile_util tag: reads <build>/<tag>.hsaco and .json")
    ap.add_argument("--build", required=True, help="compile_util output directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", help="plasm kernel name (default: tag)")
    ap.add_argument("--objdump", default="llvm-objdump")
    a = ap.parse_args()
    name = a.name or a.tag
    b = Path(a.build)
    binp, asmp, n, lds = import_kernel(b / f"{a.tag}.hsaco", b / f"{a.tag}.json", a.out, name, a.objdump)
    print(f"{name}: {n} B code, lds={lds} -> {binp}, {asmp}")


if __name__ == "__main__":
    sys.exit(main())
