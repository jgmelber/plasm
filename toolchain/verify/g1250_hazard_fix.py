#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Insert the s_wait_alu waits g1250_alu_hazards.py asks for into a kernel's NASM source.

    g1250_hazard_fix.py --nasm NASM --objdump OBJDUMP [--dry-run] SRC.asm -- <nasm flags>

Assembles SRC with a listing (nasm -f bin -l), runs the checker on that image, maps every hazard's
code offset (+256 for the descriptor) to the top-level SRC line whose expansion emitted it, and inserts
`G1250_S_WAIT_ALU imm  ; gfx1250 hazard` before that line (RAW, LOAD: depctr_va_vdst(k) = 0x0f9f | k << 12;
WAR: depctr_vm_vsrc(0) = 0xff83). Waits are SALU-side instructions, so inserting them all from one
checker run is safe: the VALU counts k do not change. A hazard whose instruction is not the first one
its source line emits (inside a multi-instruction macro) is reported and left alone: fix it by hand.
Then rebuild and rerun the checker; iterate until clean (an inserted wait can expose nothing new, but a
manual case may remain).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RX_LST = re.compile(r"^\s*(\d+)\s+(?:([0-9A-F]{8})\s+([0-9A-F()\[\]]+)\s*)?(<\d+>)?\s?(.*)$")


def assemble(nasm, src, flags, out, lst):
    subprocess.run([nasm, "-f", "bin", *flags, src, "-o", out, "-l", lst], check=True)


def map_offsets(lst_path, src_path):
    """-> {offset: (src_line_index, first_offset_of_that_line)} for every emitted byte run."""
    src_lines = open(src_path).read().split("\n")  # noqa: SIM115
    out = {}
    src_i = -1
    cur_first = None
    for ln in open(lst_path, errors="replace"):  # noqa: SIM115
        ln = ln.rstrip("\n")
        m = RX_LST.match(ln)
        if not m:
            continue
        num, off, data, depth, text = m.groups()  # noqa: RUF059
        if True:  # any depth: %rep bodies and macros defined in SRC list with their SRC line numbers
            # the first field is the line number in its own file: a main-file line has the same text
            # at that line of SRC (lines of %include files, also depth 0, do not)
            n = int(num) - 1
            if 0 <= n < len(src_lines) and src_lines[n].strip() == text.strip():
                src_i = n
                cur_first = None
        if off is not None and data and not data.startswith("("):
            o = int(off, 16)
            if cur_first is None:
                cur_first = o
            out.setdefault(o, (src_i, cur_first))
    return out, src_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nasm", default="nasm")
    ap.add_argument("--objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("src")
    ap.add_argument("flags", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    flags = [f for f in a.flags if f != "--"]
    with tempfile.TemporaryDirectory() as td:
        img, lst = os.path.join(td, "k.bin"), os.path.join(td, "k.lst")
        assemble(a.nasm, a.src, flags, img, lst)
        r = subprocess.run(  # noqa: PLW1510
            [sys.executable, os.path.join(HERE, "g1250_alu_hazards.py"), "--objdump", a.objdump, "--json", img],
            capture_output=True,
            text=True,
        )
        hits = json.loads(r.stdout)[img]
        offs, src = map_offsets(lst, a.src)
    ins = {}
    manual = []
    for h in hits:
        o = h["off"] + 256
        if o not in offs:
            manual.append((h, "offset not in listing"))
            continue
        li, first = offs[o]
        if first != o:
            manual.append((h, f"inside line {li + 1}: {src[li].strip()}"))
            continue
        # several hazards on one line: va_vdst wants the smallest k (strictest); a WAR wait is separate
        ins.setdefault(li, set()).add(0xFF83 if h["kind"] == "WAR" else ("VA", h["k"]))
    n = 0
    for li in sorted(ins, reverse=True):
        kinds = ins[li]
        raws = [k for t in kinds if isinstance(t, tuple) for k in [t[1]]]
        lines = []
        indent = re.match(r"^(\s*)", src[li]).group(1) or "    "
        if raws:
            k = min(raws)
            lines.append(f"{indent}G1250_S_WAIT_ALU 0x{0x0F9F | (k << 12):04x}   ; gfx1250 hazard: va_vdst({k})")
        if 0xFF83 in kinds:
            lines.append(f"{indent}G1250_S_WAIT_ALU 0xff83   ; gfx1250 hazard: vm_vsrc(0)")
        src[li:li] = lines
        n += len(lines)
    print(
        f"{os.path.basename(a.src)}: {len(hits)} hazards, {n} waits inserted at {len(ins)} lines, {len(manual)} manual"
    )
    for h, why in manual:
        print(f"  MANUAL {h['kind']} 0x{h['off']:x} {h['ins']}: {why}")
    if not a.dry_run and n:
        open(a.src, "w").write("\n".join(src))  # noqa: SIM115


if __name__ == "__main__":
    main()
