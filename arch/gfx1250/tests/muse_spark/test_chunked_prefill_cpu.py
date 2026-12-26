# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check the four BF16 dependency sites in the single-request prefill image."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SERVING = Path(__file__).resolve().parents[2] / "engines/muse_spark/serving"


def decoder():
    for name in (os.getenv("LLVM_MC"), "/opt/rocm/llvm/bin/llvm-mc", "llvm-mc"):
        if name and shutil.which(name):
            info = subprocess.run([name, "-triple=amdgcn", "-mcpu=help"], input="", capture_output=True, text=True)  # noqa: PLW1510
            if "gfx1250" in info.stderr + info.stdout:
                return name
    pytest.skip("requires llvm-mc with gfx1250 support (set LLVM_MC)")


@pytest.mark.parametrize("tp", [4, 8])
def test_chunked_wmma_spacing(tmp_path, tp):
    for name in ("make", "nasm"):
        if not shutil.which(name):
            pytest.skip(f"requires {name}")
    image = tmp_path / "k_gqa_chunked_prefill_wmma_bf16.bin"
    subprocess.run(
        ["make", "-s", "ARCH=gfx1250-strict", f"SPX_TP4={int(tp == 4)}", f"BUILD={tmp_path}", image],
        cwd=SERVING,
        check=True,
    )
    code = image.read_bytes()[256:]
    proc = subprocess.run(
        [decoder(), "-triple=amdgcn", "-mcpu=gfx1250", "-disassemble"],
        input="0x" + code.hex(" ").replace(" ", " 0x"),
        text=True,
        capture_output=True,
        check=True,
    )
    assert not proc.stderr
    # Only vector instructions count as spacing. Check both QK chains,
    # each handoff between PV panels and the return to the tile header.
    ops = [line.strip() for line in proc.stdout.splitlines() if line.strip().startswith("v_")]
    matrices = [i for i, op in enumerate(ops) if op.startswith("v_wmma_")]
    assert [ops[i].split()[1] for i in matrices] == [
        "v[64:71],",
        "v[64:71],",
        "v[72:79],",
        "v[72:79],",
        "v[32:39],",
        "v[40:47],",
        "v[48:55],",
        "v[56:63],",
        "v[56:63],",
    ]
    qk = matrices[0]
    assert all(ops[qk - 8 + j].startswith(f"v_mov_b32_e32 v{64 + j},") for j in range(8))
    # The last PV uses v64:71. Protect them before clearing for the next tile.
    assert ops[qk - 12 : qk - 8] == ["v_nop"] * 4
    # The second QK occupies one of the four slots before v72 is cleared.
    assert ops[qk + 2 : qk + 5] == ["v_nop"] * 3
    for producer in matrices[3:7]:
        assert ops[producer + 1 : producer + 5] == ["v_nop"] * 4
