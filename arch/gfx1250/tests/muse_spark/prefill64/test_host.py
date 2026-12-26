# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU coverage for the TP4 dispatch and the partition of mixed batches."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"


def test_host(tmp_path):
    subprocess.run([sys.executable, "-IB", HERE / "fixture.py", ENGINE], cwd=tmp_path, check=True)
    includes = [
        ROOT / "toolchain/isa",
        ROOT / "arch/gfx1250/runtime",
        ROOT / "tools/prof",
        ROOT / "serving",
        ENGINE / "serving",
    ]
    subprocess.run(
        [
            "nasm",
            "-felf64",
            "-DMS_SPX_TP4",
            "-DCB_S3",
            "-w-reloc-rel",
            "-w-reloc-abs",
            *["-I" + str(i) + "/" for i in includes],
            "fixture.asm",
            "-o",
            "fixture.o",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        ["cc", "-O2", "-Wall", "-Werror", "-no-pie", HERE / "checks.c", "fixture.o", "-o", "checks"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([tmp_path / "checks"], cwd=tmp_path, check=True)
