# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compare a preempted single-request stream with an uninterrupted control."""

import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HOST = ROOT / "serving"
SERVING = ROOT / "arch/gfx1250/engines/muse_spark/serving"


def host_code():
    source = (SERVING / "muse_serve_816b.asm").read_text()
    data = source[: source.index("section .text")]
    data = re.sub("^extern .*$", "", data, flags=re.MULTILINE)
    start = source.index(".cb_has_work:")
    inputs = source[start : source.index(".sel_lm_done:", start) + len(".sel_lm_done:")]
    start = source.index("    mov     dword [rsp + 8], 0", source.index("call    muse_cb_forward_816b", start))
    outputs = source[start : source.index(".do_dflash2:", start) + len(".do_dflash2:")]
    stubs = (HERE / "serve_replay_stubs.asm").read_text()
    return data + stubs.replace("; INSERT_INPUT_AND_LM", inputs).replace("; INSERT_OUTPUT", outputs)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("requires Linux x86-64")
    for tool in ("gcc", "nasm"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    out = tmp_path_factory.mktemp("replay")
    src = out / "driver.asm"
    src.write_text(host_code())
    sources = [src] + [HOST / f"{name}.asm" for name in ("paged_kv", "radix_tree", "scheduler")]
    objects = []
    for path in sources:
        obj = out / path.with_suffix(".o").name
        subprocess.run(
            [
                "nasm",
                "-f",
                "elf64",
                "-DMS_SPX_TP4",
                "-I.",
                f"-I{ROOT}/toolchain/isa/",
                f"-I{ROOT}/tools/prof/",
                f"-I{ROOT}/arch/gfx1250/runtime/",
                f"-I{HOST}/",
                path,
                "-o",
                obj,
            ],
            cwd=SERVING if path == src else HOST,
            check=True,
        )
        objects.append(obj)
    binary = out / "replay"
    subprocess.run(
        ["gcc", "-O2", "-Wall", "-Werror", "-no-pie", HERE / "serve_replay.c", *objects, "-o", binary],
        cwd=out,
        check=True,
    )
    return binary


@pytest.mark.parametrize(
    "prompt,after,mode",
    [
        (16, 1, "decode"),
        (16, 8, "decode"),
        (24, 9, "decode"),
        (31, 8, "decode"),
        (40, 0, "first"),
        (31, 8, "twice"),
    ],
)
@pytest.mark.parametrize("draft", [0, 1])
@pytest.mark.parametrize("evict", [0, 1])
def test_resume(driver, tmp_path, prompt, after, mode, draft, evict):
    def stream(kind):
        result = subprocess.run(  # noqa: PLW1510
            [driver, str(prompt), str(after), str(draft), str(evict), kind],
            cwd=tmp_path,
            timeout=10,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        return list(map(int, result.stdout.split()))

    expected = stream("control")
    assert len(expected) == 17
    assert stream(mode) == expected
