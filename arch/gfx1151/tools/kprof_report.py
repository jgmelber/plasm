#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""arch/gfx1151/tools/kprof_report.py - per-kernel GPU time table from a KPROF=1 engine run.

Usage: kprof_report.py STDERR_LOG [qwen4_consts.inc] [--mhz 100] [--top N]

Reads the "KPROF <desc_va> <dispatches> <gpu_ticks>" lines that arch/gfx1151/runtime/kfd_kprof.inc
prints at exit, names each descriptor from the KSLOT_* offsets of the engine's code BO
(arch/gfx1201/engines/qwen4/qwen4_consts.inc), and prints the kernels by total GPU time.
The code BO base is the one that puts the most descriptors exactly on a KSLOT_* offset; descriptors
outside it (QSA, prefill blobs) are listed by address. Ticks are the gfx11 GPU clock counter (100 MHz).
"""

import argparse
import collections
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_CONSTS = HERE.parents[1] / "gfx1201" / "engines" / "qwen4" / "qwen4_consts.inc"


def read_slots(path):
    slots = {}
    for m in re.finditer(r"^%define\s+KSLOT_(\w+)\s+(0x[0-9A-Fa-f]+)\b", path.read_text(), re.MULTILINE):
        name, off = m.group(1), int(m.group(2), 16)
        if name.endswith(("_SIZE", "_SLOT_SIZE")):
            continue
        slots.setdefault(off, name.lower())
    return slots


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("consts", nargs="?", default=str(DEFAULT_CONSTS))
    ap.add_argument("--mhz", type=float, default=100.0, help="GPU clock counter frequency (MHz)")
    ap.add_argument("--top", type=int, default=0, help="print only the N most expensive kernels")
    a = ap.parse_args()

    rows, dropped = [], 0
    for line in pathlib.Path(a.log).read_text(errors="replace").splitlines():
        f = line.split()
        if len(f) == 4 and f[0] == "KPROF":
            rows.append((int(f[1], 16), int(f[2], 16), int(f[3], 16)))
        elif len(f) == 2 and f[0] == "KPROF_DROPPED":
            dropped = int(f[1], 16)
    if not rows:
        sys.exit(f"no KPROF lines in {a.log} (engine built with KPROF=1?)")

    slots = read_slots(pathlib.Path(a.consts))
    votes = collections.Counter(d - off for d, _, _ in rows for off in slots if d >= off)
    base = votes.most_common(1)[0][0]

    total = sum(t for _, _, t in rows)
    out = []
    for d, n, t in rows:
        name = slots.get(d - base) or f"desc@{d:#x}"
        out.append((t, n, name))
    out.sort(reverse=True)
    if a.top:
        out = out[: a.top]
    us = 1.0 / a.mhz
    print(f"{'kernel':28s} {'dispatches':>10s} {'total ms':>10s} {'avg us':>9s} {'share':>6s}")
    for t, n, name in out:
        print(f"{name:28s} {n:10d} {t * us / 1e3:10.1f} {t * us / n:9.2f} {100.0 * t / total:5.1f}%")
    print(f"{'TOTAL':28s} {sum(n for _, n, _ in rows):10d} {total * us / 1e3:10.1f}")
    if dropped:
        print(f"dropped dispatches (slot buffer full or table full): {dropped}")


if __name__ == "__main__":
    main()
