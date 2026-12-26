# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Opt in with PLASM_RUN_GFX1250_TP4=1 on a dedicated four-device host."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[2] / "engines/muse_spark"


def build_suite(out):
    for tool in ("gcc", "make", "nasm"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    serving = out / "serving"
    serving.mkdir()
    obj = out / "build/kfd_mgpu.o"
    ref = out / "build/k_lmhead_softcap_argmax.bin"
    make = ["make", "-s", "-j4", "ARCH=gfx1250-strict", "SPX_TP4=1"]
    subprocess.run([*make, f"BUILD={out}/build", obj, ref], cwd=ENGINE, check=True)
    subprocess.run([*make, f"BUILD={serving}/build", "kernels"], cwd=ENGINE / "serving", check=True)
    binary = serving / "test_tp4_kernels"
    subprocess.run(
        ["gcc", "-O2", "-no-pie", "-o", binary, ENGINE / "serving/test_tp4_kernels.c", obj, "-lm"], check=True
    )
    return binary


def test_tp4_kernels(tmp_path):
    if os.getenv("PLASM_RUN_GFX1250_TP4") != "1":
        pytest.skip("requires dedicated four-device host and PLASM_RUN_GFX1250_TP4=1")
    if not os.access("/dev/kfd", os.R_OK | os.W_OK):
        pytest.skip("requires KFD access")
    nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    versions = [
        line.split()[1]
        for p in nodes.glob("*/properties")
        for line in p.read_text().splitlines()
        if line.startswith("gfx_target_version ") and line.split()[1] != "0"
    ]
    if versions != ["120500"] * 4:
        pytest.skip("requires four gfx1250 devices in SPX mode")
    binary = build_suite(tmp_path)
    subprocess.run([binary], cwd=binary.parent, check=True)
