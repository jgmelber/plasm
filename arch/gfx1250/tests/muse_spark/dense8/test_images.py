# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check the four descriptors and the three-stage tensor pipeline offline."""

import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
KERNEL = ROOT / "arch/gfx1250/engines/muse_spark/serving/kernels"


@pytest.mark.parametrize(
    "mode,k,split,reduce",
    [
        (0, 8192, 16, True),
        (1, 8192, 8, True),
        (2, 2048, 4, False),
        (3, 4096, 8, False),
    ],
)
def test_image(tmp_path, mode, k, split, reduce):
    if not shutil.which("nasm"):
        pytest.skip("requires nasm")
    image = tmp_path / "projection.bin"
    subprocess.run(
        [
            "nasm",
            "-f",
            "bin",
            "-Wall",
            "-Werror",
            f"-I{ROOT}/toolchain/isa/",
            f"-I{KERNEL}/",
            "-DGFX1250_STRICT=1",
            f"-DD3_MODE={mode}",
            KERNEL / "d3.asm",
            "-o",
            image,
        ],
        check=True,
    )
    raw = image.read_bytes()
    lds, private, ka, _, entry = struct.unpack_from("<4IQ", raw)
    assert private == 0 and entry == 256
    assert lds == split * (3 * 16 * 144 + 512 * reduce)
    assert ka == (64 if reduce else 48)
    assert struct.unpack_from("<IIH", raw, 48) == (0xE00F0005, 0x84, 0x408)

    mc = Path("/opt/rocm/llvm/bin/llvm-mc")
    if not mc.exists():
        pytest.skip("pipeline inspection needs ROCm llvm-mc with gfx1250 support")
    code = " ".join(f"0x{v:02x}" for v in raw[entry:])
    decoded = subprocess.run(
        [mc, "-triple=amdgcn", "-mcpu=gfx1250", "-disassemble"], input=code, text=True, capture_output=True, check=True
    )
    assert not decoded.stderr
    body = decoded.stdout
    steps = k // split // 64
    outstanding = 0
    waits = []
    for line in body.splitlines():
        if "tensor_load_to_lds " in line:
            outstanding += 1
            assert outstanding <= 3
        if "s_wait_tensorcnt " in line:
            limit = int(line.split()[-1], 0)
            assert limit == outstanding - 1
            outstanding = limit
            waits.append(limit)
    assert outstanding == 0 and waits == [2] * (steps - 2) + [1, 0]
    limits = re.findall(r"s_wait_loadcnt\s+(\S+)", body)
    assert [int(x, 0) for x in limits] == [4 * x for x in waits]
    assert body.count("global_load_b128") == 4 * steps
    assert body.count("v_wmma_f32_16x16x32_bf16") == 2 * steps
