# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU-only build and descriptor checks for batched-serial-load Muse serving kernels."""

import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ISA = ROOT / "toolchain/isa"
KERNELS = ROOT / "arch/gfx1250/engines/muse_spark/serving/kernels"
LLVM_MC = shutil.which("llvm-mc") or (
    "/opt/rocm/lib/llvm/bin/llvm-mc" if Path("/opt/rocm/lib/llvm/bin/llvm-mc").exists() else None
)

# (filename, extra_defines, expected_lds, expected_ka, expected_max_vgprs_g8)
CASES = [
    ("k_cb_qkvg_rope_paged_kv_fp8.asm", ["-DMS_SPX_TP4"], 0, 112, 64),
    ("k_cb_lamp_ag_postffn_tail_4wg_tp4.asm", ["-DMS_SPX_TP4"], 32, 176, 80),
    ("k_cb_gqa_splitkv_merge_bf16.asm", ["-DMS_SPX_TP4"], 0, 48, 80),
    ("k_cb_df_gqa_splitkv_merge_fp8.asm", ["-DMS_SPX_TP4"], 64, 48, 64),
    ("k_cb_moe_norm_scatter_ar1hop_4k_bf16.asm", ["-DMS_SPX_TP4"], 256, 128, 192),
    ("k_cb_qkvg_rope_paged_kv_fp8.asm", [], 0, 112, 64),
    ("k_cb_gqa_splitkv_merge_bf16.asm", [], 0, 48, 80),
    ("k_cb_df_gqa_splitkv_merge_fp8.asm", [], 32, 48, 64),
]


@pytest.mark.parametrize("name,defs,exp_lds,exp_ka,exp_vgprs", CASES)
def test_serial_load_batch_kernel_desc(tmp_path, name, defs, exp_lds, exp_ka, exp_vgprs):
    nasm = shutil.which("nasm")
    if not nasm:
        pytest.skip("requires nasm")
    src = KERNELS / name
    out = tmp_path / f"{name}.bin"
    subprocess.run(
        [nasm, "-f", "bin", "-Wall", "-Werror", f"-I{ISA}/", *defs, str(src), "-o", str(out)],
        check=True,
    )
    data = out.read_bytes()
    assert len(data) > 256
    w = struct.unpack("<16I", data[:64])
    assert w[0] == exp_lds
    assert w[1] == 0
    assert w[2] == exp_ka
    assert w[4] == 256 and w[5] == 0
    assert w[13] == 0x84 and (w[14] & 0xFFFF) == 0x0408
    gran = w[12] & 0x3F
    assert (gran + 1) * 8 == exp_vgprs

    if LLVM_MC:
        hex_in = " ".join(f"0x{b:02x}" for b in data[256:])
        proc = subprocess.run(
            [LLVM_MC, "--triple=amdgcn", "--mcpu=gfx1250", "--disassemble"],
            input=hex_in,
            text=True,
            capture_output=True,
            check=True,
        )
        assert not proc.stderr.strip()
        vs = [int(x) for x in re.findall(r"\bv(\d+)\b", proc.stdout)]
        for lo, hi in re.findall(r"\bv\[(\d+):(\d+)\]", proc.stdout):
            vs.extend([int(lo), int(hi)])
        assert max(vs) < exp_vgprs
