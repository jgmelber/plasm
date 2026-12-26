#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mock of the Ergo engine's token-id backend protocol, for testing the proxy and AgentX client plumbing
without GPUs (docs/AGENTX_PLAN.md, gap 2).

    python3 mock_engine.py --port 18080 [--tok-per-s 50]

GET /health -> 200. POST /v1/completions {prompt_token_ids, max_tokens, stream, ignore_eos, temperature, top_p}
-> SSE: `data: {"choices":[{"text":"<space-separated token ids>"}]}` lines, then `data: [DONE]`; header
X-Plasm-Radix-Hit-Tokens. Emits max_tokens ids drawn from a plain-text id range (no EOS), at --tok-per-s.
"""

import argparse
import json
import random
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        body = b'{"status":"ok","engine":"ergo-mock"}'
        self.send_response(200 if self.path.startswith("/health") else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        n = int(req.get("max_tokens", 16))
        rng = random.Random(len(req.get("prompt_token_ids", [])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("X-Plasm-Radix-Hit-Tokens", "0")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        dt = 1.0 / self.server.tps
        for _ in range(n):
            tid = rng.randrange(1000, 30000)
            chunk = b"data: " + json.dumps({"choices": [{"text": f" {tid}"}]}).encode() + b"\n\n"
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
            time.sleep(dt)
        chunk = b"data: [DONE]\n\n"
        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n0\r\n\r\n")
        self.wfile.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--tok-per-s", type=float, default=50.0)
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), H)
    srv.tps = a.tok_per_s
    srv.serve_forever()


if __name__ == "__main__":
    main()
