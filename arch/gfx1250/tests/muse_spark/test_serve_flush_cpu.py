# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the actual flush handler with in-memory connections and a reset spy."""

import json
import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "arch/gfx1250/engines/muse_spark/serving/muse_serve_816b.asm"


@pytest.mark.parametrize(
    "state,index,active,busy",
    [
        ("CONN_FREE", 0, 0, False),
        ("CONN_READING", 0, 0, False),
        ("CONN_QUEUED", 0, 0, True),
        ("CONN_QUEUED", -1, 0, True),
        ("CONN_CB_ACTIVE", -1, 0, True),
        ("CONN_CB_ACTIVE", 0, 1, True),
        ("CONN_FREE", 0, 1, True),
        ("CONN_FREE", 0, 2, False),
        ("CONN_FREE", 0, 3, False),
        ("CONN_FREE", 0, 4, False),
        ("CONN_FREE", 0, 5, False),
        ("CONN_FREE", 0, 6, False),  # EPIPE on the final stream write
    ],
)
def test_flush(tmp_path, state, index, active, busy):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("requires Linux x86-64")
    if not shutil.which("nasm") or not shutil.which("ld"):
        pytest.skip("requires nasm and ld")
    source = SOURCE.read_text()
    header = (ROOT / "serving/scheduler_consts.inc").read_text()
    sched = header[header.index("struc Scheduler\n") :].split("endstruc", 1)[0] + "endstruc"
    constants = "\n".join(re.findall(r"^%define (?:SV_MAX_CONNS|EPOLL_CTL_DEL|CONN_\w+)\s+.+$", source, re.MULTILINE))
    conn = source[source.index("struc ConnMeta") :].split("endstruc", 1)[0] + "endstruc"
    strings = "\n".join(re.findall(r"^s_(?:route_flush|http_flush_\w+):.*$", source, re.MULTILINE))
    handler = source[source.index(".chk_flush:") : source.index(".chk_shutdown_real:")]
    slot = "SV_MAX_CONNS - 1" if index == -1 else str(index)
    field = [
        "sv_cb_active_cnt",
        "sv_cb_active_cnt",
        "sv_cb_sched + Scheduler.n_active",
        "sv_cb_sched + Scheduler.n_waiting",
        "sv_sched + Scheduler.n_active",
        "sv_sched + Scheduler.n_waiting",
        "sv_cb_sched + Scheduler.n_waiting",
    ][active]
    cb = source[source.index("struc CbReqState") :].split("endstruc", 1)[0] + "endstruc"
    close = source[source.index("\nsv_close_conn:") :].split("\nsv_write_cstr:", 1)[0]
    finish = source[source.index("\nsv_cb_finish_slot:") :]
    send = finish[finish.index("    call    plasm_http_write_all") : finish.index("\n.non_stream:")]
    release = finish[finish.index("\n.close_it:") : finish.index("\n.ret:")]
    asm = f"""
bits 64
default rel
{constants}
{conn}
{sched}
{cb}
section .rodata
{strings}
section .bss
sv_conns: resb SV_MAX_CONNS * ConnMeta_size
sv_cb_active_cnt: resd 1
sv_sched: resb Scheduler_size
sv_cb_sched: resb Scheduler_size
sv_cb_req_st: resb CbReqState_size
sv_cb_reserved_pages: resd 1
sv_cb_reserved_swa_pages: resd 1
sv_epfd: resd 1
closed_other: resd 1
resets: resd 1
replies: resd 1
closes: resd 1
section .text
global _start
_start:
    mov dword [{field}], {int(bool(active))}
    mov dword [sv_conns + ({slot})*ConnMeta_size + ConnMeta.state], {state}
%if {active} = 6
    mov dword [sv_conns + ConnMeta.state], CONN_CB_ACTIVE
    mov dword [sv_conns + ConnMeta.fd], 43
    mov dword [sv_cb_active_cnt], 1
    mov dword [sv_cb_reserved_pages], 2
    mov dword [sv_cb_req_st + CbReqState.reserved_pages], 2
    mov dword [sv_cb_reserved_swa_pages], 1
    mov dword [sv_cb_req_st + CbReqState.reserved_swa_pages], 1
    lea r13, [sv_cb_req_st]
    xor r14d, r14d
    call finish_broken
    cmp dword [closed_other], 1
    jne fail
    cmp dword [sv_cb_reserved_swa_pages], 0
    jne fail
    cmp dword [sv_cb_reserved_pages], 0
    jne fail
    cmp dword [sv_cb_active_cnt], 0
    jne fail
%endif
    mov r15d, 1
    lea rbx, [sv_conns + ConnMeta_size]
    mov dword [rbx + ConnMeta.fd], 42
    mov dword [rbx + ConnMeta.state], CONN_READING
    lea rbp, [s_route_flush]
{handler}
.chk_shutdown_real:
    ud2
.ev_next:
    cmp dword [replies], 1
    jne fail
    cmp dword [closes], 1
    jne fail
    cmp dword [sv_conns + ({slot})*ConnMeta_size + ConnMeta.state], {state}
    jne fail
    mov edi, [resets]
    mov eax, 60
    syscall
sv_startswith:
    mov eax, 1
    ret
sv_reset_cache:
    inc dword [resets]
    ret
finish_broken:
{send}
{release}
.ret:
    ret
plasm_http_write_all:
    mov eax, -32
    ret
{close}
plasm_sys_epoll_ctl:
    ret
plasm_sys_close:
    cmp edi, 43
    jne .flush
    inc dword [closed_other]
    ret
.flush:
    cmp edi, 42
    jne fail
    inc dword [closes]
    ret
sv_write_cstr:
    cmp edi, 42
    jne fail
    inc dword [replies]
    xor edx, edx
.length:
    cmp byte [rsi + rdx], 0
    je .output
    inc edx
    jmp .length
.output:
    mov edi, 1
    mov eax, 1
    syscall
    ret
fail:
    mov edi, 127
    mov eax, 60
    syscall
"""
    (tmp_path / "probe.asm").write_text(asm)
    subprocess.run(["nasm", "-felf64", "probe.asm", "-o", "probe.o"], cwd=tmp_path, check=True)
    subprocess.run(["ld", "probe.o", "-o", "probe"], cwd=tmp_path, check=True)
    proc = subprocess.run([tmp_path / "probe"], cwd=tmp_path, capture_output=True, timeout=5)  # noqa: PLW1510
    head, body = proc.stdout.split(b"\r\n\r\n")
    assert proc.returncode == int(not busy), "unexpected number of scheduler resets"
    assert int(head.split()[1]) == (409 if busy else 200)
    assert int(head.split(b"Content-Length: ")[1].splitlines()[0]) == len(body)
    assert json.loads(body) == ({"error": "requests pending"} if busy else {"status": "ok"})


def test_proxy_forwards_busy(monkeypatch):
    import http.client
    import io
    import runpy
    from types import SimpleNamespace

    pytest.importorskip("jinja2")
    proxy = runpy.run_path(str(ROOT / "serving/openai_proxy.py"))
    body = b'{"error":"requests pending"}'
    response = SimpleNamespace(status=409, read=lambda: body, getheader=lambda *args: "application/json")
    calls, status = [], []
    backend = SimpleNamespace(
        request=lambda *args, **kw: calls.append(args), getresponse=lambda: response, close=lambda: None
    )
    monkeypatch.setattr(http.client, "HTTPConnection", lambda *args, **kw: backend)
    handler = object.__new__(proxy["ProxyHandler"])
    handler.path = "/flush_cache"
    handler.headers = {}
    handler.server = SimpleNamespace(backend_host="localhost", backend_port=1)
    handler.wfile = io.BytesIO()
    handler.send_response = status.append
    handler.send_header = lambda *args: None
    handler.end_headers = lambda: None
    handler.do_POST()
    assert calls == [("POST", "/flush_cache")]
    assert status == [409]
    assert handler.wfile.getvalue() == body
