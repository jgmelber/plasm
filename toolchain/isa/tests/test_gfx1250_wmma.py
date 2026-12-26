# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Static gfx1250 WMMA checks for Plasm flat kernel images (256-byte header)."""

import re
import subprocess
from pathlib import Path

REG = re.compile(r"\bv(?:\[(\d+):(\d+)\]|(\d+)\b)")


def regs(operand):
    result = set()
    for lo, hi, single in REG.findall(operand):
        if single:
            result.add(int(single))
        else:
            result.update(range(int(lo), int(hi) + 1))
    return result


def operands(op):
    if "::" in op:
        raise ValueError("Unsupported dual instruction: " + op)
    dst, _, src = op.partition(",")
    writes = regs(dst)
    reads = regs(src)
    if op.startswith(("v_fmac_", "v_mac_", "v_cvt_pk_fp8_f32")):
        reads.update(writes)
    return reads, writes


def decode(path, llvm_mc):
    code = path.read_bytes()[256:]
    proc = subprocess.run(
        [llvm_mc, "-triple=amdgcn", "-mcpu=gfx1250", "-show-encoding", "-disassemble"],
        input="0x" + code.hex(" ").replace(" ", " 0x"),
        text=True,
        capture_output=True,
        check=True,
    )
    if proc.stderr or not code:
        raise ValueError(f"{path}: decode error {proc.stderr[:150]}")
    ins = {}
    pc = 256
    for line in proc.stdout.splitlines():
        if "; encoding: [" in line:
            op, data = line.split("; encoding: [")
            ins[pc] = op.strip()
            pc += len(data.partition("]")[0].split(","))
    if pc != len(code) + 256:
        raise ValueError(f"{path}: incomplete decode")
    return ins


def successors(ins):
    graph = {}
    end = None
    for pc in reversed(sorted(ins)):  # noqa: C413
        op = ins[pc]
        if op.startswith(("s_setpc", "s_swappc", "s_call", "s_rfe")):
            raise ValueError("Unsupported control flow: " + op)
        edges = []
        if end is not None and not op.startswith(("s_endpgm", "s_branch ")):
            edges.append(end)
        if op.startswith(("s_branch ", "s_cbranch_")):
            offset = int(op.split()[-1], 0)
            if offset >= 32768:
                offset -= 65536
            target = pc + 4 + 4 * offset
            if target not in ins:
                raise ValueError(f"Invalid branch at {pc:x}")
            edges.append(target)
        graph[pc] = edges
        end = pc
    return graph


def scan(ins, depth=4):
    """Count intervening VALU instructions on every path, including loop edges."""
    graph = successors(ins)
    for start, producer in ins.items():
        if not producer.startswith("v_wmma"):
            continue
        reads, writes = operands(producer)
        # The accumulator often has the same register as the result.
        # Mark overlaps with this register as RAW or WAW.
        reads -= writes
        seen = set()
        stack = [(pc, 0) for pc in graph[start]]
        while stack:
            pc, gap = stack.pop()
            if pc == start or (pc, gap) in seen or gap >= depth:
                continue
            seen.add((pc, gap))
            op = ins[pc]
            if op.startswith("v_"):
                r, w = operands(op)
                for kind, affected in [
                    ("RAW", writes & r),
                    ("WAW", writes & w),
                    ("WAR", reads & w),
                    ("RAR", reads & r),
                ]:
                    if affected:
                        yield start, pc, gap, kind, sorted(affected)
                gap += 1
            stack.extend((next_pc, gap) for next_pc in graph[pc])


def violations(ins):
    """Conservative gfx1250 compiler spacing for the WMMA forms used by Muse."""
    minimum = {
        "v_wmma_f32_16x16x32_bf16": 4,
        "v_wmma_f32_16x16x64_fp8_fp8": 1,
        "v_wmma_scale_f32_16x16x128_f8f6f4": 1,
    }
    for op in ins.values():
        if op.startswith("v_wmma") and op.split()[0] not in minimum:
            raise ValueError("Unknown WMMA form: " + op)
    for a, b, gap, kind, affected in scan(ins):
        needed = minimum[ins[a].split()[0]]
        if gap >= needed or kind == "RAR":
            continue
        # Clang can directly chain WMMA D -> C for the same accumulator.
        if ins[b].startswith("v_wmma"):
            parts = ins[b].split(",")
            d = operands(ins[a])[1]
            if (
                d == regs(parts[0]) == regs(parts[3])
                and not d.intersection(regs(",".join(parts[1:3] + parts[4:])))
                and kind in ("RAW", "WAW")
            ):
                continue
        yield a, b, gap, needed, kind, affected


def test_taken_path():
    producer = "v_wmma_f32_16x16x64_fp8_fp8 v[72:79], v[64:71], v[80:87], v[72:79]"
    code = {
        256: producer,
        264: "s_cbranch_scc0 2",
        268: "v_nop",
        272: "s_branch 1",
        276: "s_nop 7",
        280: "v_fmac_f32_e32 v56, s32, v72",
    }
    assert list(violations(code)) == [(256, 280, 0, 1, "RAW", [72])]
    code[276] = "v_nop"
    assert not list(violations(code))


def test_loop():
    code = {
        256: "v_mov_b32_e32 v10, 0",
        260: "v_wmma_f32_16x16x32_bf16 v[32:39], v[8:15], v[16:23], v[32:39]",
        268: "s_cbranch_scc0 65532",
        272: "s_endpgm",
    }
    assert list(violations(code)) == [(260, 256, 0, 4, "WAR", [10])]
    code[268] = "s_branch 65535"  # no VALU in this loop
    assert not list(violations(code))


def test_spacing():
    w = "v_wmma_f32_16x16x32_bf16 v[32:39], v[8:15], v[16:23], v[32:39]"
    code = {256: w, 264: w, 272: "v_nop", 276: "v_nop", 280: "v_nop", 284: "v_mov_b32_e32 v39, 0"}
    assert list(violations(code)) == [(264, 284, 3, 4, "WAW", [39])]
    code[284] = "v_nop"
    code[288] = "v_mov_b32_e32 v39, 0"
    assert not list(violations(code))
    scale = "v_wmma_scale_f32_16x16x128_f8f6f4 v[24:31], v[8:15], v[16:23], v[24:31], v4, v5"
    code = {256: scale, 272: "ds_load_b128 v[40:43], v2", 280: "v_mul_f32_e32 v24, s18, v24"}
    assert list(violations(code)) == [(256, 280, 0, 1, "RAW", [24]), (256, 280, 0, 1, "WAW", [24])]


def test_wmma_wait_macros(tmp_path=None):
    import struct
    import tempfile

    isa_dir = Path(__file__).resolve().parent.parent
    src = """\
bits 64
%include "gfx1250_strict.inc"
G1250_WMMA_WAIT_VALU_BF16
G1250_WMMA_WAIT_WMMA_BF16
G1250_WMMA_WAIT_VALU_FP4
G1250_WMMA_WAIT_WMMA_FP4
G1250_WMMA_WAIT_VALU_FP8_64
G1250_WMMA_WAIT_WMMA_FP8_64
"""
    with tempfile.TemporaryDirectory() as td:
        asm = Path(td) / "wait_macros.asm"
        out = Path(td) / "wait_macros.bin"
        asm.write_text(src)
        subprocess.run(["nasm", f"-I{isa_dir}/", "-Wall", "-Werror", "-f", "bin", str(asm), "-o", str(out)], check=True)
        raw = out.read_bytes()
    expected_nops = 4 + 5 + 1 + 2 + 1 + 2
    assert len(raw) == expected_nops * 4
    words = struct.unpack(f"<{expected_nops}I", raw)
    assert all(w == 0x7E000000 for w in words)


def main():
    import argparse
    import csv
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="flat .bin file(s)")
    parser.add_argument("--llvm-mc", default="/opt/rocm/llvm/bin/llvm-mc")
    args = parser.parse_args()
    test_taken_path()
    test_loop()
    test_spacing()
    out = csv.writer(sys.stdout)
    out.writerow(["image", "producer", "consumer", "gap", "required", "access", "registers", "op"])
    count = 0
    matrices = 0
    for path in args.images:
        ins = decode(path, args.llvm_mc)
        matrices += sum(op.startswith("v_wmma") for op in ins.values())
        for a, b, g, want, k, regs_used in violations(ins):
            count += 1
            out.writerow([str(path), hex(a), hex(b), g, want, k, " ".join(map(str, regs_used)), ins[b]])
    print(f"{len(args.images)} images, {matrices} WMMA, {count} short accesses", file=sys.stderr)
    if not matrices:
        raise SystemExit("No WMMA in selected images")
    return int(count != 0)


if __name__ == "__main__":
    raise SystemExit(main())
