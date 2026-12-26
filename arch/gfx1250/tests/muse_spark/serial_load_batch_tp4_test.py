# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Opt-in four-device TP4 bit-exact parity suite for batched-serial-load kernels.

Opt in with PLASM_RUN_GFX1250_TP4=1 on a dedicated four-device gfx1250 SPX host.
Compiles baseline images from `git show <base>` (default 5e19227) and current
images from the working tree, then runs all five parity harnesses.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ISA = ROOT / "toolchain/isa"
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"
KERNELS = ENGINE / "serving/kernels"
HARNESS_DIR = Path(__file__).resolve().parent / "serial_batch"

SUITES = [
    ("ck63_unit", "ck63_unit.c", "k_cb_qkvg_rope_paged_kv_fp8.asm", ["-DMS_SPX_TP4"]),
    ("ck79_unit", "ck79_unit.c", "k_cb_lamp_ag_postffn_tail_4wg_tp4.asm", ["-DMS_SPX_TP4"]),
    ("tgt_merge_unit", "tgt_merge_unit.c", "k_cb_gqa_splitkv_merge_bf16.asm", ["-DMS_SPX_TP4"]),
    ("df_merge_unit", "df_merge_unit.c", "k_cb_df_gqa_splitkv_merge_fp8.asm", ["-DMS_SPX_TP4"]),
    ("ck80_batch_unit", "ck80_batch_unit.c", "k_cb_moe_norm_scatter_ar1hop_4k_bf16.asm", ["-DMS_SPX_TP4"]),
]

IMAGES_ASM = """\
section .rodata
global orig, orig_len, fast, fast_len
align 64
orig: incbin "orig.bin"
orig_end:
orig_len: dq orig_end - orig
align 64
fast: incbin "fast.bin"
fast_end:
fast_len: dq fast_end - fast
"""


def _build_kfd_obj(out: Path) -> Path:
    obj = out / "build/kfd_mgpu.o"
    subprocess.run(
        ["make", "-s", "-j4", "ARCH=gfx1250-strict", "SPX_TP4=1", f"BUILD={out}/build", str(obj)],
        cwd=ENGINE,
        check=True,
    )
    return obj


@pytest.mark.parametrize("name,src_c,kern_asm,defs", SUITES, ids=[s[0] for s in SUITES])
def test_serial_load_batch_tp4_parity(tmp_path, name, src_c, kern_asm, defs):
    if os.getenv("PLASM_RUN_GFX1250_TP4") != "1":
        pytest.skip("requires dedicated four-device host and PLASM_RUN_GFX1250_TP4=1")
    for tool in ("gcc", "make", "nasm", "git"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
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

    base_ref = os.getenv("PLASM_PARITY_BASE_REF", "5e19227")
    rel_kern = f"arch/gfx1250/engines/muse_spark/serving/kernels/{kern_asm}"
    orig_src = subprocess.check_output(["git", "show", f"{base_ref}:{rel_kern}"], cwd=ROOT)
    (tmp_path / "orig.asm").write_bytes(orig_src)
    (tmp_path / "images.asm").write_text(IMAGES_ASM)

    subprocess.run(
        [
            "nasm",
            "-f",
            "bin",
            "-Wall",
            "-Werror",
            f"-I{ISA}/",
            *defs,
            str(tmp_path / "orig.asm"),
            "-o",
            str(tmp_path / "orig.bin"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "nasm",
            "-f",
            "bin",
            "-Wall",
            "-Werror",
            f"-I{ISA}/",
            *defs,
            str(KERNELS / kern_asm),
            "-o",
            str(tmp_path / "fast.bin"),
        ],
        check=True,
    )
    subprocess.run(
        ["nasm", "-f", "elf64", str(tmp_path / "images.asm"), "-o", str(tmp_path / "images.o")],
        cwd=tmp_path,
        check=True,
    )
    kfd_obj = _build_kfd_obj(tmp_path)
    exe = tmp_path / name
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-no-pie",
            f"-I{HARNESS_DIR}",
            str(HARNESS_DIR / src_c),
            str(tmp_path / "images.o"),
            str(kfd_obj),
            "-lm",
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe), "--benchmark"], check=True)
