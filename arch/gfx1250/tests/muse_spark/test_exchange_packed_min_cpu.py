# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-only build, descriptor, and gfx1250 disassembly checks for packed-min exchange kernels."""

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ISA = ROOT / "toolchain/isa"
KERNELS = ROOT / "arch/gfx1250/engines/muse_spark/serving/kernels"


def find_llvm_mc():
    for cand in (
        os.getenv("LLVM_MC"),
        "/opt/rocm/lib/llvm/bin/llvm-mc",
        "/opt/rocm/llvm/bin/llvm-mc",
        "llvm-mc",
    ):
        if cand and shutil.which(cand):
            info = subprocess.run(  # noqa: PLW1510
                [cand, "--triple=amdgcn", "--mcpu=help"],
                input="",
                capture_output=True,
                text=True,
            )
            if "gfx1250" in info.stderr + info.stdout:
                return cand
    return None


def check_kdesc(data: bytes, exp_lds: int, exp_ka: int, exp_vgprs: int):
    assert len(data) > 256
    assert (len(data) - 256) % 4 == 0
    w = struct.unpack("<16I", data[:64])
    assert w[0] == exp_lds, f"LDS mismatch: {w[0]} != {exp_lds}"
    assert w[1] == 0, f"private_segment_fixed_size != 0: {w[1]}"
    assert w[2] == exp_ka, f"kernarg_size mismatch: {w[2]} != {exp_ka}"
    assert w[4] == 256 and w[5] == 0, f"entry offset mismatch: {w[4]}, {w[5]}"
    assert w[13] == 0x84 and (w[14] & 0xFFFF) == 0x0408
    gran = w[12] & 0x3F
    assert (gran + 1) * 8 == exp_vgprs, f"VGPR gran mismatch: {(gran + 1) * 8} != {exp_vgprs}"


# (filename, expected_lds, expected_ka, expected_vgprs, min_pk_min_i16_count)
# Test the optimized sources selected by the serving dispatch.
CASES = [
    ("k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst_min.asm", 32, 160, 64, 17),
    ("k_cb_lamp_ag_postffn_tail_4wg_tp4_min.asm", 32, 176, 80, 3),
    ("k_cb_moe_norm_scatter_ar1hop_4k_bf16_min.asm", 256, 128, 192, 34),
    ("k_cb_split_ag_preexp_norm_q4_tp4_min.asm", 32, 128, 64, 7),
]


@pytest.mark.parametrize("name,exp_lds,exp_ka,exp_vgprs,min_pk_min", CASES)
def test_exchange_packed_min_kernel(tmp_path, name, exp_lds, exp_ka, exp_vgprs, min_pk_min):
    nasm = shutil.which("nasm")
    if not nasm:
        pytest.skip("requires nasm")
    src = KERNELS / name
    out = tmp_path / f"{src.stem}.bin"
    res = subprocess.run(
        [
            nasm,
            "-f",
            "bin",
            "-Wall",
            "-Werror",
            "-w-unknown-warning",
            f"-I{ISA}/",
            "-DGFX1250_STRICT=1",
            "-DMS_SPX_TP4",
            str(src),
            "-o",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not res.stderr.strip(), f"NASM emitted warnings: {res.stderr}"

    data = out.read_bytes()
    check_kdesc(data, exp_lds, exp_ka, exp_vgprs)

    llvm_mc = find_llvm_mc()
    if not llvm_mc:
        pytest.skip("requires llvm-mc with gfx1250 support")

    body = data[256:]
    hex_in = " ".join(f"0x{b:02x}" for b in body)
    proc = subprocess.run(
        [llvm_mc, "--triple=amdgcn", "--mcpu=gfx1250", "--disassemble", "--show-encoding"],
        input=hex_in,
        text=True,
        capture_output=True,
        check=True,
    )
    assert not proc.stderr.strip(), f"llvm-mc errors: {proc.stderr}"

    encodings = re.findall(r"encoding: \[([^]]+)\]", proc.stdout)
    decoded_bytes = sum(enc.count(",") + 1 for enc in encodings)
    assert decoded_bytes == len(body), f"decoded {decoded_bytes} != {len(body)}"

    pk_min_count = len(re.findall(r"\bv_pk_min_i16\b", proc.stdout))
    assert pk_min_count >= min_pk_min, f"expected >= {min_pk_min} v_pk_min_i16, got {pk_min_count}"

    vs = [int(x) for x in re.findall(r"\bv(\d+)\b", proc.stdout)]
    for lo, hi in re.findall(r"\bv\[(\d+):(\d+)\]", proc.stdout):
        vs.extend([int(lo), int(hi)])
    assert max(vs) < exp_vgprs, f"max VGPR v{max(vs)} >= declared {exp_vgprs}"
