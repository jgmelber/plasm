# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Find and fix gfx1250 WMMA hazards the compiler leaves: one VALU slot too few.

After a BF16 or FP8 16x16x128 WMMA, the next 4 VALU slots may not read or write its result nor write its operands; v_nop fills a
slot, s_nop does not. In the Ergo MoE down kernels the compiler gets this right on the way into the loop, but the first VALU
instruction of the loop body overwrites an operand of the last WMMA of the body after 3 slots (over the back edge).

Reads plasm macro asm like xcnt_fix.py. --fix inserts the missing G1250_V_NOP. regen.sh runs it with --fix after the import.

usage: wmma_fix.py [--fix] kernel.asm...
"""

import re
import sys
from pathlib import Path

from xcnt_fix import RX_LABEL, RX_MSB, RX_TXT, dst_regs, operands, regs

SLOTS = 4
RX_WMMA = re.compile(r"v_wmma\w*(_bf16$|16x16x128_f8)")
FIX = "    G1250_V_NOP                                                                ; plasm: WMMA hazard fix"


def sources(op, args, msb):
    """registers a VALU instruction reads; msb bits 1:0, 3:2, 5:4 = banks of its sources"""
    out = set()
    for half in args.split("::"):
        ops = operands(re.sub(r"^\s*v_dual_\w+\s+", "", half))
        for k, o in enumerate(ops[1:4]):
            out |= regs(o.strip("-|"), msb >> 2 * k & 3)
    return out


def check(path, fix):
    lines = Path(path).read_text().split("\n")
    label, msb, mode = {}, [], 0
    for n, l in enumerate(lines):
        if m := RX_LABEL.match(l):
            label[m[1]] = n
        msb.append(mode)
        if m := RX_MSB.search(l.split(";")[0]):
            mode = int(m[1], 0) & 255
    need = {}  # line -> (slots missing before it, the WMMA)
    for i, l in enumerate(lines):
        t = RX_TXT.search(l)
        if not t or not RX_WMMA.match(t[1]):
            continue
        d, abc = dst_regs(t[1], t[2], msb[i]), sources(t[1], t[2], msb[i])
        todo, seen = [(i + 1, 0)], set()
        while todo:
            j, n = todo.pop()
            if (j, n) in seen or j >= len(lines) or n >= SLOTS:
                continue
            seen.add((j, n))
            c, t = lines[j].split(";")[0], RX_TXT.search(lines[j])
            op = t[1] if t else "v_nop" if "V_NOP" in c else ""
            if op.startswith("v_") and not op.startswith(
                "v_wmma"
            ):  # WMMA after WMMA: the compiler and waitcheck.py look at those
                w = dst_regs(op, t[2] if t else "", msb[j])
                if w & (d | abc) or t and sources(op, t[2], msb[j]) & d:
                    need[j] = max(need.get(j, (0, 0)), (SLOTS - n, i))
            if "BRANCH" in c and c.split()[-1] in label:
                todo.append((label[c.split()[-1]], n))
            if "S_ENDPGM" not in c and ("BRANCH" not in c or "CBRANCH" in c):
                todo.append((j + 1, n + op.startswith("v_")))
    for j, (k, i) in sorted(need.items(), reverse=True):
        print(
            f"{path}:{j + 1}: {k} VALU slots too early after the WMMA of line {i + 1}: {lines[j].split(';')[-1].strip()}"
        )
        lines[j:j] = [FIX] * k
    if fix and need:
        Path(path).write_text("\n".join(lines))
    return len(need)


if __name__ == "__main__":
    fix = "--fix" in sys.argv
    n = sum(check(p, fix) for p in sys.argv[1:] if p != "--fix")
    print(f"{n} WMMA hazards" + (" fixed" if fix and n else ""))
    sys.exit(1 if n and not fix else 0)
