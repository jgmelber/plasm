# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise Linux signal delivery, serving control flow and shutdown on CPU."""

import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
ENGINE = ROOT / "arch/gfx1250/engines/muse_spark"


def harness():
    serve = (ENGINE / "serving/muse_serve_816b.asm").read_text()
    main = (ENGINE / "muse_main.asm").read_text()
    stubs = Path(__file__).with_name("serve_signal_stubs.asm").read_text()

    # Retain the real connection table, signal setup, queue selection and drain.
    data = serve[: serve.index("section .text")]
    data = re.sub(r"^extern .*$", "", data, flags=re.MULTILINE)
    data = data.replace('%include "plasm_prof.inc"', "%macro PROF_HOST 2\n%endmacro")
    start = "sv_sig_handler:" if "sv_sig_handler:" in serve else "muse_serve_loop:"
    loop = serve[serve.index(start) : serve.index("section .note.GNU-stack")]

    # Replace batch preparation and output processing, keeping the actual
    # forward call, return check, loop exit and fault propagation.
    cb = serve[serve.index("sv_cb_run_engine:") :]
    prefix = cb[: cb.index("    PROF_HOST prof_host_begin, kps_sched")]
    step = cb[cb.index("    call    muse_cb_forward_816b") :]
    step = step[: step.index("    mov     dword [rsp + 8], 0")]
    tail = cb[cb.index(".cb_gpu_fault:" if ".cb_gpu_fault:" in cb else ".cb_done:") :]
    batch = prefix + step + "    jmp .cb_step\n" + tail[: tail.index("    ret\n") + 8]

    # Complete a successful legacy response through its normal close path.
    req = serve[serve.index("sv_execute_request:") :]
    close = req.index(".req_abort:")
    last = req.rindex("    lea     rdi, [m_sv_nl]", 0, close)
    legacy = (
        req[: req.index("    mov     r15d, edi")]
        + "    trace 'L'\n    mov byte [scenario], 'i'\n"
        + req[last : req.index("    ret\n", close) + 8]
    )

    # Exit with a sentinel at entry to the indefinite fault hold. All normal
    # exits, including teardown, still execute the production instructions.
    caller = main[main.index(".chk_smoke_max:") : main.index(".chk_smoke_max_orig:")]
    caller = caller.replace(".serve_fault_hold:", ".serve_fault_hold:\n    jmp test_hold")
    exit_code = main[main.index(".shutdown:") : main.index("muse_serve_reset_lamport:")]
    return "\n".join(  # noqa: FLY002
        [data, "%define SYS_exit 60", stubs, caller, ".chk_smoke_max_orig:", exit_code, loop, batch, legacy]
    )


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("requires Linux x86-64 signal ABI")
    for tool in ("nasm", "ld"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    out = tmp_path_factory.mktemp("signal")
    src = out / "signal.asm"
    src.write_text(harness())
    binaries = {}
    for tp, flags in [(4, ["-DMS_SPX_TP4"]), (8, [])]:
        obj, binary = out / f"tp{tp}.o", out / f"tp{tp}"
        subprocess.run(
            [
                "nasm",
                "-f",
                "elf64",
                "-I.",
                f"-I{ROOT}/serving/",
                f"-I{ROOT}/tools/prof/",
                f"-I{ROOT}/arch/gfx1250/runtime/",
                f"-I{ROOT}/toolchain/isa/",
                *flags,
                src,
                "-o",
                obj,
            ],
            cwd=ENGINE / "serving",
            check=True,
        )
        subprocess.run(["ld", "-z", "noexecstack", "-o", binary, obj], check=True)
        binaries[tp] = binary
    return binaries


@pytest.mark.parametrize("sig", ["2", "15"], ids=["SIGINT", "SIGTERM"])
@pytest.mark.parametrize(
    "mode,tp,events,status",
    [
        ("i", 4, b"ST", 0),
        ("s", 4, b"BEST", 0),
        ("w", 4, b"BEH", 42),
        ("f", 4, b"SH", 42),
        ("l", 8, b"LST", 0),
    ],
    ids=["idle", "active", "failed_wait", "failed_sync", "legacy_success"],
)
def test_shutdown(build, mode, tp, events, status, sig):
    proc = subprocess.run([build[tp], mode + sig], capture_output=True, timeout=3)  # noqa: PLW1510
    assert (proc.returncode, proc.stdout) == (status, events)
