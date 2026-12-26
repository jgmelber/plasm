# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-only build, descriptor, gfx1250 disassembly, and WMMA hazard checks
for the optimized draft and SWA attention kernels.
"""

import os
import re
import runpy
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ISA = ROOT / "toolchain/isa"
KERNELS = ROOT / "arch/gfx1250/engines/muse_spark/serving/kernels"
SCANNER = ROOT / "toolchain/isa/tests/test_gfx1250_wmma.py"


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


# (filename, expected_lds, expected_ka, expected_vgprs, required_patterns)
# Test the optimized sources selected by the serving dispatch.
CASES = [
    (
        "k_cb_df_gqa_128_wmma_splitkv_df9_keep.asm",
        12800,
        96,
        128,
        [
            (r"\bds_load_tr\w*\b", 16),
            (r"\bv_add3_u32\b", 8),
            (r"\brow_xmask:", 8),
            (r"\bv_wmma_f32_16x16x32_bf16\b", 8),
        ],
    ),
    (
        "k_cb_df_dyn_conv_res_rmsnorm_fp8_dyn9_lean.asm",
        32,
        80,
        128,
        [
            (r"\bds_load_b128\b", 4),
            (r"\brow_xmask:", 4),
        ],
    ),
    (
        "k_cb_gqa_mixed_splitkv_fp8_swa9_tr.asm",
        17408,
        112,
        112,
        [
            (r"\bds_load_tr8_b64\b", 16),
            (r"\bv_max3_num_f32\b", 8),
            (r"\bv_permlanex16_b32\b", 2),
            (r"\bv_pk_mul_f32\b", 8),
            (r"\bv_wmma_f32_16x16x64_fp8_fp8\b", 6),
        ],
    ),
]


@pytest.mark.parametrize("tp4", [True, False], ids=["tp4", "tp8"])
@pytest.mark.parametrize(
    "name,exp_lds,exp_ka,exp_vgprs,req_patterns",
    CASES,
    ids=[c[0] for c in CASES],
)
def test_draft_swa_attn_kernel(tmp_path, tp4, name, exp_lds, exp_ka, exp_vgprs, req_patterns):
    nasm = shutil.which("nasm")
    if not nasm:
        pytest.skip("requires nasm")
    src = KERNELS / name
    out = tmp_path / f"{src.stem}_{'tp4' if tp4 else 'tp8'}.bin"
    cmd = [
        nasm,
        "-f",
        "bin",
        "-Wall",
        "-Werror",
        "-w-unknown-warning",
        f"-I{ISA}/",
        "-DGFX1250_STRICT=1",
    ]
    if tp4:
        cmd.append("-DMS_SPX_TP4")
    cmd.extend([str(src), "-o", str(out)])

    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert not res.stderr.strip(), f"NASM emitted warnings: {res.stderr}"

    data = out.read_bytes()
    check_kdesc(data, exp_lds, exp_ka, exp_vgprs)

    llvm_mc = find_llvm_mc()
    if not llvm_mc:
        pytest.skip("requires llvm-mc with gfx1250 support")

    body = data[256:]
    hex_in = " ".join(f"0x{b:02x}" for b in body)
    proc = subprocess.run(
        [
            llvm_mc,
            "--triple=amdgcn",
            "--mcpu=gfx1250",
            "--disassemble",
            "--show-encoding",
        ],
        input=hex_in,
        text=True,
        capture_output=True,
        check=True,
    )
    assert not proc.stderr.strip(), f"llvm-mc errors: {proc.stderr}"

    encodings = re.findall(r"encoding: \[([^]]+)\]", proc.stdout)
    decoded_bytes = sum(enc.count(",") + 1 for enc in encodings)
    assert decoded_bytes == len(body), f"decoded {decoded_bytes} != {len(body)}"

    for pattern, min_count in req_patterns:
        hits = len(re.findall(pattern, proc.stdout))
        assert hits >= min_count, f"{name}: expected >= {min_count} matches for {pattern}, got {hits}"

    vs = [int(x) for x in re.findall(r"\bv(\d+)\b", proc.stdout)]
    for lo, hi in re.findall(r"\bv\[(\d+):(\d+)\]", proc.stdout):
        vs.extend([int(lo), int(hi)])
    assert max(vs) < exp_vgprs, f"max VGPR v{max(vs)} >= declared {exp_vgprs}"

    check = runpy.run_path(str(SCANNER))
    hazards = list(check["violations"](check["decode"](out, llvm_mc)))
    assert not hazards, f"{name}: WMMA hazards found: {hazards}"
