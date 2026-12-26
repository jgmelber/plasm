# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Inspect host dispatch with synthetic data and link-time queue stubs."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"
SERVING = ENGINE / "serving"


def test_dispatch(tmp_path):
    for tool in ("nasm", "gcc"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    # Exercise the actual option parser. Keep its initial data but no startup code.
    entry = (ENGINE / "muse_main.asm").read_text()
    start = entry.index("section .rodata", entry.index("%ifdef CB_S7\nsection .rodata"))
    parser = entry[start : entry.index("%endif", start)]
    source = tmp_path / "wrapper.asm"
    source.write_text(WRAPPER)
    env = tmp_path / "env.asm"
    env.write_text(
        "bits 64\ndefault rel\n%define SYS_exit 60\nglobal s7_env\n"
        + parser
        + "section .note.GNU-stack noalloc noexec nowrite progbits\n"
    )
    env_obj = tmp_path / "env.o"
    subprocess.run(["nasm", "-felf64", env, "-o", env_obj], check=True)
    obj = tmp_path / "wrapper.o"
    inc = [ROOT / "toolchain/isa", ROOT / "arch/gfx1250/runtime", ROOT / "tools/prof", ROOT / "serving"]
    subprocess.run(
        ["nasm", "-felf64", "-DMS_SPX_TP4", "-DCB_S7", *(f"-I{p}/" for p in inc), source, "-o", obj],
        check=True,
        cwd=SERVING,
    )
    exe = tmp_path / "dispatch"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-no-pie",
            obj,
            env_obj,
            HERE / "dispatch.c",
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True, timeout=20)
    for value in ("", "-1", "1x", "01", "3", "4294967297"):
        assert subprocess.run([exe, f"PLASM_S7={value}"]).returncode == 64  # noqa: PLW1510
    assert subprocess.run([exe, "PLASM_S7=1", "PLASM_S7=0"]).returncode == 64  # noqa: PLW1510
    for value in range(3):
        assert subprocess.run([exe, "X=1", f"PLASM_S7={value}"]).returncode == value  # noqa: PLW1510


WRAPPER = """
%include "muse_batch_816b.asm"
section .rodata
global sizes
sizes: dd CbGpuWs_size, CbGpuWs.kernargs, CK_COUNT
       dd MuseLayer_size, MuseLayer.quant_type, MuseLayer.is_full_attn
global cb_inited, cb_ws, cb_kern_va, cb_shared_meta, cb_fp8_kv_enabled
global cb_4wg_enabled, cb_ep_remap_gpu, cb_lamp_ag_slot, cb_lamp_rs_slot
global cb_ssq_slot, cb_kv_base, cb_kv_scale_base, cb_lamp_ag, cb_lamp_rs
global cb_plan_s7, cb_s7_dec, cb_s7_pass, offsets
offsets: dd CbGpuWs.q_rot, CbGpuWs.attn_out_bf16, CbGpuWs.attn_gate, CbGpuWs.sk_partials, CbGpuWs.ka_cursor
"""
