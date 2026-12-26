# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build real gfx1250 images in fresh directories to avoid stale TP flags."""

import hashlib
import os
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"
SCANNER = ROOT / "toolchain/isa/tests/test_gfx1250_wmma.py"
CHUNKED = "k_gqa_chunked_prefill_wmma_bf16.bin"
CHUNKED_SHA = "e256f4697dcaf9e93dc3dfa25f11bc2a65b9969d0d08b47b559c9dd960244913"


def llvm_mc():
    for name in (os.getenv("LLVM_MC"), "/opt/rocm/llvm/bin/llvm-mc", "llvm-mc"):
        if name and shutil.which(name):
            result = subprocess.run([name, "-triple=amdgcn", "-mcpu=help"], capture_output=True, text=True, input="")  # noqa: PLW1510
            if "gfx1250" in result.stderr + result.stdout:
                return name
    pytest.skip("requires llvm-mc with gfx1250 support (set LLVM_MC)")


@pytest.fixture(scope="module", params=[1, 0], ids=["tp4", "tp8"])
def images(request, tmp_path_factory):
    for tool in ("make", "nasm"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    mc = llvm_mc()
    check = runpy.run_path(str(SCANNER))
    out = tmp_path_factory.mktemp("wmma")
    files = []
    for subdir, target in [("serving", "kernels"), ("dflash2", "kernel-bins"), (".", "k_gemm_bf16_wmma_n128_tdm.bin")]:
        dest = out / subdir
        subprocess.run(
            [
                "make",
                "-s",
                "-j4",
                "ARCH=gfx1250-strict",
                f"SPX_TP4={request.param}",
                f"BUILD={dest}",
                str(dest / target) if subdir == "." else target,
            ],
            cwd=ENGINE / subdir,
            check=True,
        )
        batch = sorted(dest.glob("*.bin"))
        assert batch, subdir
        files.extend(batch)
    assert CHUNKED in {p.name for p in files}
    return {p: list(check["violations"](check["decode"](p, mc))) for p in files}


def test_serving_and_draft(images):
    failures = {p.name: hits for p, hits in images.items() if hits and p.name != CHUNKED}
    assert not failures


def test_chunked_prefill(images):
    # Track this separate legacy path explicitly. Any changed binary is checked
    # normally and a clean replacement passes without updating this fixture.
    (path,) = (p for p in images if p.name == CHUNKED)
    hits = images[path]
    if len(hits) == 33 and hashlib.sha256(path.read_bytes()).hexdigest() == CHUNKED_SHA:
        pytest.xfail("known short BF16 dependencies in legacy chunked prefill")
    assert not hits
