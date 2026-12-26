# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Require a zero DS count on all incoming paths of each workgroup barrier."""

import argparse
import subprocess
from pathlib import Path


def parse(dump):
    steps = {}
    for line in dump.splitlines():
        if "//" not in line:
            continue
        text, raw = line.split("//", 1)
        pc = int(raw.split(":")[0], 16)
        tokens = text.strip().split()
        opcode, operand = tokens[0], tokens[1] if len(tokens) > 1 else ""
        steps[pc] = (opcode, operand)
    if not steps:
        raise ValueError("no instructions")
    return steps


def check(program, expected=None):
    pcs = sorted(program)
    following = dict(zip(pcs, pcs[1:]))  # noqa: RUF007
    pending = [(pcs[0], False)]
    visited = set()
    barriers = set()
    while pending:
        pc, busy = pending.pop()
        if (pc, busy) in visited:
            continue
        visited.add((pc, busy))
        opcode, arg = program[pc]
        if opcode == "s_endpgm":
            continue
        if opcode.startswith("ds_"):
            busy = True
        if opcode in ("s_wait_dscnt", "s_wait_storecnt_dscnt", "s_wait_loadcnt_dscnt") and int(arg, 0) == 0:
            busy = False
        if opcode == "s_barrier_signal":
            if busy:
                raise ValueError(f"undrained DS path to barrier at {pc:#x}")
            barriers.add(pc)
        if opcode.startswith(("s_cbranch_", "s_branch")):
            displacement = (int(arg, 0) + 32768) % 65536 - 32768
            pending.append((following[pc] + 4 * displacement, busy))
            if opcode == "s_branch":
                continue
        if opcode.startswith(("s_setpc", "s_swappc", "s_call")) or opcode == "<unknown>":
            raise ValueError(f"unsupported control flow at {pc:#x}")
        pending.append((following[pc], busy))
    if expected is not None and len(barriers) != expected:
        raise ValueError(f"expected {expected} barriers, visited {len(barriers)}")
    return barriers


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("--objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    ap.add_argument("--count", type=int, default=5)
    opts = ap.parse_args()
    instructions = parse(subprocess.check_output([opts.objdump, "-d", "--mcpu=gfx1250", opts.file], text=True))
    barriers = check(instructions, opts.count)
    prior = {b: a for a, b in zip(sorted(instructions), sorted(instructions)[1:])}
    caught = 0
    for pc in barriers:
        prev = prior[pc]
        if instructions[prev][0] not in ("s_wait_dscnt", "s_wait_storecnt_dscnt", "s_wait_loadcnt_dscnt"):
            continue
        altered = instructions.copy()
        altered[prev] = ("s_nop", "0")
        try:
            check(altered, opts.count)
        except ValueError:
            caught += 1
        else:
            raise ValueError(f"missing wait mutation survived at {pc:#x}")
    print("DS PASS", len(barriers), "barriers,", caught, "missing waits detected in mutations")


if __name__ == "__main__":
    main()
