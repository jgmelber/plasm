# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check ownership after the service watchdog drops a blocked request."""

import platform
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SERVING = ROOT / "serving"


@pytest.mark.parametrize(
    "mode,mirror",
    [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1)],
    ids=["waiting", "partial", "preempted", "decode", "mirror_wait", "mirror_partial"],
)
def test_watchdog(tmp_path, mode, mirror):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("requires Linux x86-64")
    if not shutil.which("nasm") or not shutil.which("gcc"):
        pytest.skip("requires nasm and gcc")
    source = (ROOT / "arch/gfx1250/engines/muse_spark/serving/muse_serve_816b.asm").read_text()
    cb = source[source.index("struc CbReqState") :].split("endstruc", 1)[0] + "endstruc"
    loop = source[source.index(".wd_abort_lp:") : source.index(".wd_abort_done:")]
    mirror_body = source[source.index(".mir_lp:") : source.index(".mir_ret:")]
    branch = next(line for line in mirror_body.splitlines() if "jle     .mir_" in line)
    cleanup = mirror_body[mirror_body.index(".mir_abort:") :]
    # One connection. Replace the response writer with the real reap and detach actions.
    driver = f"""
bits 64
default rel
%include "scheduler_consts.inc"
%include "{ROOT}/arch/gfx1250/runtime/kfd_consts.inc"
%define SV_SCHED_MAX_REQS 1
{cb}
extern sched_step_complete, sched_reap_finished, sched_cancel_req
global mirror_stall, watchdog, sv_cb_sched, sv_cb_req_st, closed
section .bss
sv_cb_sched: resb Scheduler_size
sv_cb_req_st: resb CbReqState_size
closed: resd 1
sv_gpu_fault: resd 1
section .text
watchdog:
    push r12
    xor r12d, r12d
{loop}
.wd_abort_done:
    pop r12
    ret
sv_cb_finish_slot:
    inc dword [closed]
    mov dword [sv_cb_req_st + CbReqState.conn_idx], -1
    mov esi, edi
    lea rdi, [sv_cb_sched]
    jmp sched_reap_finished
mirror_stall:
    push r14
    xor r14d, r14d
    test r14d, r14d
{branch}
    ud2
{cleanup}
.mir_ret:
    pop r14
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
"""
    stub = tmp_path / "watchdog.asm"
    stub.write_text(driver)
    objects = []
    for path in [stub] + [SERVING / f"{n}.asm" for n in ("scheduler", "radix_tree", "paged_kv")]:
        obj = tmp_path / (path.stem + ".o")
        subprocess.run(["nasm", "-DMS_SPX_TP4", "-felf64", path, "-o", obj], cwd=SERVING, check=True)
        objects.append(obj)
    out = tmp_path / "fixture"
    subprocess.run(
        ["gcc", "-O2", "-Wall", "-Werror", "-no-pie", HERE / "serve_watchdog.c", *objects, "-o", out],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([out, str(mode), str(mirror)], cwd=tmp_path, check=True, timeout=5)
