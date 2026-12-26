# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the split-KV probability quantizer using its assembled scale guard."""

import ctypes
import math
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
KERNEL = ROOT / "arch/gfx1250/engines/muse_spark/serving/kernels/k_cb_gqa_mixed_splitkv_fp8.asm"
# v_cmp_eq_u32 0,v11 through the existing v_cndmask for a zero maximum.
SCALE = bytes.fromhex("8016947c 1b161410 f2021e7e 0a1f1402 0b551c7e 1a1c1c10 0e1f1c02")
CONSTANTS = bytes.fromhex("ff009abe 0000dc43 ff009bbe")  # s26=440, followed by s27


def f32(x):
    return ctypes.c_float(x).value


def scale_factor(image):
    assert image.count(CONSTANTS) == 1
    return struct.unpack_from("<f", image, image.index(CONSTANTS) + len(CONSTANTS))[0]


def scales(image, peak):
    # Model the scale pair in v10,v14. Use round-to-nearest for the
    # reciprocal. The overflow example is well away from the threshold.
    s = f32(peak * scale_factor(image)) if peak else 1.0
    inv = f32(440 * f32(1 / peak)) if peak else 1.0
    assert image.count(SCALE) == 1
    pc = image.index(SCALE) + len(SCALE)
    # Read the actual compare and both literal selects, if present.
    cmp_op, limit, inv_op, inv_alt, s_op, s_alt = struct.unpack_from("<IfIfIf", image, pc)
    if cmp_op == 0x7C9A1CFF:  # v_cmp_ne_u32 literal,v14
        assert (inv_op, s_op) == (0x021C1CFF, 0x021414FF)
        if struct.pack("<f", inv) == struct.pack("<f", limit):
            return s_alt, inv_alt
    return s, inv


@pytest.mark.parametrize("tp4", [False, True])
def test_small_positive_probability(tmp_path, tp4):
    if not shutil.which("nasm"):
        pytest.skip("requires nasm")
    out = tmp_path / "split.bin"
    flags = ["-DMS_SPX_TP4"] if tp4 else []
    subprocess.run(
        [
            "nasm",
            "-f",
            "bin",
            "-Wall",
            "-Werror",
            "-DGFX1250_STRICT=1",
            f"-I{ROOT}/toolchain/isa/",
            *flags,
            KERNEL,
            "-o",
            out,
        ],
        check=True,
    )
    image = out.read_bytes()
    # Two blocks, each with 32 equal scores. The first sets the running
    # maximum. A gap of 120 bits leaves a normal, nonzero second peak.
    for peak in (2.0**-120, f32(2.0**-114.6 / 440), 2.0**-126):
        s, inv = scales(image, peak)
        packed_input = f32(peak * inv)
        assert 0 < packed_input <= 448
        assert math.isfinite(0.0 * inv)  # masked element
        assert s * inv == 1
        assert f32(packed_input * s) == peak
    assert scales(image, 0.0) == (1.0, 1.0)
    for peak in (2.0**-119, 0.001953125, 1.0, 2.0):
        assert scales(image, peak) == (f32(peak * scale_factor(image)), f32(440 / peak))
