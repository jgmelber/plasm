# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Link the TP4 host code against memory-backed token and stream fixtures."""

import json
import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HOST = ROOT / "serving"
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"
SERVING = ENGINE / "serving"
SOURCE = (SERVING / "muse_serve_816b.asm").read_text()


@pytest.fixture(scope="module", autouse=True)
def tools():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("requires Linux x86-64")
    for tool in ("nasm", "gcc"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")


def between(text, start, end):
    i = text.index(start)
    return text[i : text.index(end, i)]


def assemble(src, out, cwd):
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
            src,
            "-o",
            out,
        ],
        cwd=cwd,
        check=True,
    )
    return out


def probe(tmp, name, objects, *args):
    exe = tmp / name
    subprocess.run(
        ["gcc", "-Wall", "-Werror", "-O2", "-no-pie", HERE / f"{name}.c", *objects, "-o", exe], cwd=tmp, check=True
    )
    result = subprocess.run([exe, *args], cwd=tmp, capture_output=True, text=True, timeout=120)  # noqa: PLW1510
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module")
def scheduler(tmp_path_factory):
    out = tmp_path_factory.mktemp("scheduler")
    return [assemble(HOST / f"{n}.asm", out / f"{n}.o", HOST) for n in ("scheduler", "paged_kv", "radix_tree")]


def test_capacity(tmp_path, scheduler):
    # The last speculative block can straddle the end of the page table.
    probe(tmp_path, "serve_boundary", scheduler)


def test_parser_and_response(tmp_path):
    data = SOURCE[: SOURCE.index("global muse_serve_loop")]
    asm = re.sub("^extern .*$", "", data, flags=re.MULTILINE)
    for start, end in [
        ("sv_append_str", "sv_load_fsm_kernel"),
        ("sv_append_tok_text", "sv_fmt_sse_chunk"),
        ("sv_parse_request_json", "sv_poll_epoll"),
        ("sv_cb_finish_slot", "sv_df_ring_on_write"),
    ]:
        asm += between(SOURCE, f"\n{start}:", f"\n{end}:")
    asm += "\n" + (HERE / "serve_parser_stubs.asm").read_text()
    src = tmp_path / "parser.asm"
    src.write_text(asm)
    obj = assemble(src, tmp_path / "parser.o", SERVING)
    probe(tmp_path, "serve_parser", [obj])
    for n in [16384, 16385, 26571, 59903, 65536]:
        data = json.loads((tmp_path / f"reply{n}.json").read_text())
        assert data["usage"]["completion_tokens"] == n
        choice = data["choices"][0]
        assert choice["text"].split() == ["202047"] * n
        assert choice.get("token_ids", data.get("token_ids")) == [202047] * n


def test_error_responses():
    errors = re.findall(r"^s_err_\w+:.*Content-Length: (\d+)',13,10,13,10,'([^']+)'", SOURCE, re.MULTILINE)
    assert len(errors) == 4
    for length, body in errors:
        assert len(body.encode()) == int(length)
        assert json.loads(body)["error"]


@pytest.mark.parametrize("mode", ["cache", "stop_ids"])
def test_final_step(tmp_path, scheduler, mode):
    # Use the actual verifier and prefill stop decisions, including the values
    # passed to sched_step_complete. The C driver checks the committed prefix
    # against the input token IDs, independently of the generated output.
    header = (HOST / "scheduler_consts.inc").read_text()
    constants = (ENGINE / "muse_consts.inc").read_text() + "\n" + SOURCE
    asm = "bits 64\ndefault rel\n"
    for name in ["MS_EOS_ID", "SV_EOT_ID", "SV_DEF_MAX", "SV_DEF_SZ"]:
        match = re.search(rf"^%define\s+{name}\s+.*$", constants, re.MULTILINE)
        if match:
            asm += match[0] + "\n"
    for text, name in [(header, "SchedReq"), (SOURCE, "ConnMeta"), (SOURCE, "CbReqState")]:
        asm += between(text, "struc " + name, "endstruc") + "endstruc\n"
    asm += (HERE / "serve_commit_stubs.asm").read_text()
    asm = asm.replace("; INSERT_DECODE", between(SOURCE, ".proc_decode:", "    call    sched_step_complete"))
    asm = asm.replace("; INSERT_PREFILL", between(SOURCE, ".pf_chk_eos:", ".pf_step_comp:"))
    src = tmp_path / "commit.asm"
    src.write_text(asm)
    obj = assemble(src, tmp_path / "commit.o", SERVING)
    probe(tmp_path, "serve_commit", [obj, *scheduler], mode)
