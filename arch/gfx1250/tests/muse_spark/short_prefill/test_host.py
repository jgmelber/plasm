# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host scheduler comparison with no model or device dependencies."""

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SERVING = ROOT / "serving"
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"


def test_prefill(tmp_path):
    for tool in ("gcc", "nasm", "objcopy", "nm"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    flags = ["nasm", "-felf64", "-DMS_SPX_TP4", f"-I{ROOT}/toolchain/isa/", f"-I{ROOT}/tools/prof/", f"-I{SERVING}/"]

    def assemble(name, src, *extra):
        obj = tmp_path / f"{name}.o"
        subprocess.run([*flags, *extra, src, "-o", obj], check=True, cwd=SERVING)
        return obj

    main = (ENGINE / "muse_main.asm").read_text()
    start = main.index("extern sched_h1, sched_mixed_cap")
    data = main[start : main.index("%endif", start)]
    start = main.index("h1_env:")
    code = main[start : main.index("%endif", start)]
    parser = tmp_path / "parser.asm"
    parser.write_text(
        "bits 64\ndefault rel\n%define SYS_exit 60\nsection .rodata\n"
        + data
        + "section .text\nglobal h1_env\n"
        + code
        + "section .note.GNU-stack noalloc noexec nowrite progbits\n"
    )
    entry = assemble("entry", parser)
    sched = assemble("sched", "scheduler.asm", "-DCB_H1")
    stock = assemble("stock", "scheduler.asm")
    # Only rename scheduler symbols. Keep the real pager and radix calls.
    names = subprocess.check_output(["nm", "-g", "--defined-only", stock], text=True)
    rename = [f"--redefine-sym={name}=old_{name}" for name in (line.split()[-1] for line in names.splitlines())]
    subprocess.run(["objcopy", *rename, stock], check=True)
    exe = tmp_path / "scheduler"
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-no-pie",
            HERE / "check.c",
            sched,
            stock,
            entry,
            assemble("radix", "radix_tree.asm"),
            assemble("kv", "paged_kv.asm"),
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True, timeout=10)
    for enabled in (0, 1):
        for cap in (256, 512, 1024):
            cmd = [exe, f"PLASM_H1={enabled}", f"PLASM_MIXED_CAP={cap}"]
            assert subprocess.run(cmd).returncode == 10 * enabled + cap // 256  # noqa: PLW1510
    for pair in (
        ["PLASM_H1=1"] * 2,
        ["PLASM_MIXED_CAP=256"] * 2,
        ["PLASM_H1=2"],
        ["PLASM_H1="],
        ["PLASM_MIXED_CAP=0256"],
        ["PLASM_MIXED_CAP=128"],
        ["PLASM_MIXED_CAP=512x"],
        ["PLASM_MIXED_CAP=4294967552"],
    ):
        assert subprocess.run([exe, *pair]).returncode == 64  # noqa: PLW1510
