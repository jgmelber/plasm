# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check the real TP4 loop bounds without dispatching any kernels."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SERVING = Path(__file__).resolve().parents[2] / "engines/muse_spark/serving"


def disassemble(path):
    for name in (os.getenv("LLVM_MC"), "/opt/rocm/llvm/bin/llvm-mc", "llvm-mc"):
        if name and shutil.which(name):
            info = subprocess.run([name, "-triple=amdgcn", "-mcpu=help"], input="", capture_output=True, text=True)  # noqa: PLW1510
            if "gfx1250" in info.stderr + info.stdout:
                break
    else:
        pytest.skip("requires llvm-mc with gfx1250 support (set LLVM_MC)")
    code = path.read_bytes()[256:]
    proc = subprocess.run(
        [name, "-triple=amdgcn", "-mcpu=gfx1250", "-show-encoding", "-disassemble"],
        input="0x" + code.hex(" ").replace(" ", " 0x"),
        text=True,
        capture_output=True,
        check=True,
    )
    assert not proc.stderr
    ins = {}
    pc = 256
    for line in proc.stdout.splitlines():
        if "; encoding: [" in line:
            op, data = line.split("; encoding: [")
            ins[pc] = op.strip()
            pc += len(data.partition("]")[0].split(","))
    assert pc == len(code) + 256
    return ins


@pytest.mark.parametrize(
    "variant,width,grid",
    [
        ("gu_mxfp4", 32, 2560),
        ("dn_mxfp4", 64, 1024),
        ("gu_mxfp4_m32", 64, 1536),
        ("dn_mxfp4_m32", 128, 1024),
    ],
)
def test_persistent_tasks(tmp_path, variant, width, grid):
    for tool in ("make", "nasm"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    path = tmp_path / f"k_cb_moe_{variant}_persist.bin"
    subprocess.run(
        ["make", "-s", "ARCH=gfx1250-strict", "SPX_TP4=1", f"BUILD={tmp_path}", str(path)], cwd=SERVING, check=True
    )
    ins = disassemble(path)
    shifts = [
        (pc, match[1], int(match[2]))
        for pc, op in ins.items()
        if (match := re.fullmatch(r"s_lshr_b32 (s\d+), s2, (\d+)", op))
    ]
    (entry, slot, first), (end, dest, repeat) = shifts
    assert 1 << first == 4096 // width
    assert dest == "s4"
    assert ins[end - 12].startswith("s_mov_b32 s4, ")
    assert int(ins[end - 12].split(", ")[1], 0) == grid
    assert ins[end - 4] == "s_add_co_u32 s2, s2, s4"
    assert ins[end + 4].startswith("s_cmp_lt_u32 s4, ")
    bound = ins[end + 4].split(", ")[1]
    assert any(op == f"s_cmp_lt_u32 {slot}, {bound}" for pc, op in ins.items() if entry < pc <= entry + 20)
    assert ins[end + 8].startswith("s_cbranch_scc1 ")
    offset = int(ins[end + 8].split()[-1], 0)
    if offset >= 32768:
        offset -= 65536
    assert end + 12 + offset * 4 <= entry

    # A workgroup visits one residue modulo grid. Entry checks slot < live.
    # A second check can cut that progression short before re-entry.
    for live in range(2113):
        tasks = live * (4096 // width)
        marks = bytearray(tasks)
        for start in range(min(tasks, grid)):
            marks[start] = 1
            stop = min(tasks, live << repeat)
            if start + grid < stop:
                count = (stop - 1 - start) // grid
                marks[start + grid : stop : grid] = b"\x01" * count
        missing = marks.count(0)
        assert not missing, f"{live} live tiles: {missing} of {tasks} tasks skipped"


def test_gu_mxfp4_host_grid_matches_kernel():
    batch_asm = (SERVING / "muse_batch_816b.asm").read_text()
    assert "mov     ecx, (2560 * 32)" in batch_asm
    tp4_test = (SERVING / "test_tp4_kernels.c").read_text()
    assert tp4_test.count("kfd_mgpu_enqueue(0, k_gu[0], ka") == 4
    assert tp4_test.count("2560 * 32, 32, 26624)") == 4
