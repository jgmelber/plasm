# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Verify the FP8 dynamic scale in source and freshly assembled kernel images."""

import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"
KERNELS = ENGINE / "serving/kernels"
OLD = 0x3B14E5E1
EXPECTED = struct.pack("<f", 1.0 / 440.0)
NAMES = (
    "k_cb_df_dyn_conv_res_rmsnorm_fp8",
    "k_cb_df_gqa_splitkv_merge_fp8",
    "k_cb_df_swiglu_fp8",
    "k_cb_gqa_decode_shkv_fp8",
    "k_cb_gqa_extend_fp8",
    "k_cb_gqa_mixed_splitkv_fp8",
    "k_cb_qkvg_rope_paged_kv_fp8",
)
IMAGE_VARIANTS = (
    *((name, ()) for name in NAMES),
    ("k_cb_gqa_extend_fp8", ("-DP7X_NO_K64",)),
)


def test_no_stale_scale():
    bad = [
        p.relative_to(ENGINE)
        for p in ENGINE.rglob("*")
        if p.suffix in {".asm", ".inc"} and f"{OLD:08x}" in p.read_text().lower()
    ]
    assert not bad


@pytest.mark.parametrize("name", NAMES)
def test_fp8_scale_roundtrip(name):
    text = (KERNELS / f"{name}.asm").read_text()
    literals = re.findall(r"R4_S_MOV_B32_LIT\s+\d+,\s*(0x[0-9a-fA-F]+)", text)
    words = [int(x, 16) for x in literals]
    # The two consecutive scalar literals are the quantizer and its reciprocal.
    literal = words[words.index(0x43DC0000) + 1]
    (inv440,) = struct.unpack("<f", struct.pack("<I", literal))
    # 440 is not representable in E4M3. Use an exactly representable interior
    # sample from a row with amax 220 to isolate the scale from FP8 rounding.
    peak, x = 220.0, 128.0

    def decode(code):
        e, m = divmod(code, 8)
        return (1 + m / 8) * 2 ** (e - 7) if e else m * 2**-9

    scaled = x * (440.0 / peak)
    code = min(range(127), key=lambda i: abs(decode(i) - scaled))
    assert code == 0x78
    encoded = decode(code)
    restored = encoded * (peak * inv440)
    assert abs(restored / x - 1) < 1e-6


@pytest.mark.parametrize("tp4", [False, True])
def test_fp8_scale_images(tmp_path, tp4):
    if not shutil.which("nasm"):
        pytest.skip("requires nasm")
    for idx, (name, extra) in enumerate(IMAGE_VARIANTS):
        out = tmp_path / f"{name}_{idx}.bin"
        flags = [*extra, *(["-DMS_SPX_TP4"] if tp4 else [])]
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
                KERNELS / f"{name}.asm",
                "-o",
                out,
            ],
            check=True,
        )
        image = out.read_bytes()[256:]
        assert struct.pack("<I", OLD) not in image, (name, extra)
        assert EXPECTED in image, (name, extra)
