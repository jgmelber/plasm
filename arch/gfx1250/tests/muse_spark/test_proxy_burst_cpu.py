# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the proxy over loopback and inspect the assembled server banners."""

import concurrent.futures
import contextlib
import http.client
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]
SERVING = ROOT / "arch/gfx1250/engines/muse_spark/serving"
HOST = "127.0.0.1"


class Backend(ThreadingHTTPServer):
    request_queue_size = 256


class Echo(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        (token,) = data["prompt_token_ids"]
        content = json.dumps({"choices": [{"text": str(token)}]})
        body = f"data: {content}\n\ndata: [DONE]\n\n".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def accepting(server):
    thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        thread.join()


def exchange(pair):
    token, client = pair
    body = {"stream": True, "prompt_token_ids": [token], "max_tokens": 1}
    client.request(
        "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json", "Connection": "close"}
    )
    response = client.getresponse()
    assert response.status == 200
    first, last, done = (s[6:] for s in response.read().decode().splitlines() if s.startswith("data: "))
    assert done == "[DONE]"
    assert json.loads(first)["choices"][0]["delta"]["content"] == f"token{token}"
    usage = json.loads(last)["usage"]
    assert usage["prompt_tokens"] == usage["completion_tokens"] == 1
    return token


def test_proxy_burst():
    pytest.importorskip("jinja2", reason="required by openai_proxy")
    spec = importlib.util.spec_from_file_location("proxy", ROOT / "serving/openai_proxy.py")
    proxy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proxy)
    ids = range(1, 65)
    tok = SimpleNamespace(eos_ids=set(), special_ids=set(), id_to_bytes={i: f"token{i}".encode() for i in ids})
    with Backend((HOST, 0), Echo) as backend, accepting(backend), contextlib.ExitStack() as stack:
        front = stack.enter_context(
            proxy.ProxyServer((HOST, 0), proxy.ProxyHandler, tok, "test", *backend.server_address)
        )
        # Keep accept paused until all 64 connections are pending. Otherwise
        # even a five-entry queue can pass if the server happens to run first.
        clients = []
        for i in ids:
            conn = http.client.HTTPConnection(*front.server_address, timeout=2)
            stack.callback(conn.close)
            conn.connect()
            conn.sock.settimeout(10)
            clients.append((i, conn))
        assert len({c.sock.getsockname() for _, c in clients}) == 64
        with accepting(front), concurrent.futures.ThreadPoolExecutor(64) as pool:
            assert list(pool.map(exchange, clients)) == list(ids)
        assert proxy.ProxyServer.__dict__.get("request_queue_size", 0) >= 64


@pytest.mark.parametrize("tp", [4, 8])
def test_banner_capacity(tmp_path, tp):
    if not shutil.which("nasm"):
        pytest.skip("requires nasm")
    args = [
        "nasm",
        "-I.",
        f"-I{ROOT}/toolchain/isa/",
        f"-I{ROOT}/tools/prof/",
        f"-I{ROOT}/arch/gfx1250/runtime/",
        f"-I{ROOT}/serving/",
    ]
    if tp == 4:
        args.append("-DMS_SPX_TP4")
    src = tmp_path / "config.asm"
    src.write_text('%include "muse_batch_consts.inc"\ndd CB_KV_POOL_PAGES, CB_MAX_REQS\n')
    cfg, obj = tmp_path / "constants.bin", tmp_path / "batch.o"
    subprocess.run([*args, "-f", "bin", src, "-o", cfg], cwd=SERVING, check=True)
    subprocess.run([*args, "-f", "elf64", "muse_batch_816b.asm", "-o", obj], cwd=SERVING, check=True)
    pages, requests = struct.unpack("<II", cfg.read_bytes())
    data = obj.read_bytes()
    ready = re.search(rb"READY \(c=1\.\.(\d+), (\d+) KV pages", data)
    fp8 = re.search(rb"Split-KV ENABLED \((\d+) pages", data)
    assert ready and fp8
    assert tuple(map(int, ready.groups())) == (requests, pages)
    assert int(fp8[1]) == pages
