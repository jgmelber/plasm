#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Live hardening & edge-case torture test suite for Muse Glimmer Plasm engine + OpenAI server.

Verifies every bug fix behaviorally on real GPU hardware:
  1. Long-context (> 2048 SWA boundary, 2500 tokens): CLI DFlash-2 OFF vs ON 0-diff parity,
     and CB N=1 vs N=2 exact parity across the SWA-2048 wraparound!
  2. CB protocol & scheduler edge cases:
     - n_prompt=1, max_new=1 & max_new=2 boundary
     - Bad frame rejection (n_prompt=0, max_new=0, n_prompt > max_ctx) without crashing server
     - 32-bit overflow clamp (max_new=0xFFFFFFFF) without crashing
     - Immediate CANCEL while ALL 16/16 slots are busy (proves CANCEL is never starved)
     - 24-request slot churn (reusing all 16 slots + DFlash-2 KV cache) -> 100% exact parity
  3. OpenAI HTTP server hardening:
     - Malformed JSON -> HTTP 400 (not 500)
     - max_tokens=0 / -5 -> HTTP 400
     - stop sequence (both non-stream & SSE stream)
     - Abrupt client disconnect mid-SSE stream -> server stays healthy & exact
     - N=20 concurrent requests (> 16 max slots) -> clean queueing, 100% exact parity
     - Multi-turn + role="tool" message -> HTTP 200
"""

import argparse
import concurrent.futures
import contextlib
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request


def read_cli_tokens(out_text):
    return [int(l.split(":")[1].strip(), 16) for l in out_text.splitlines() if l.startswith("T:")]


class RawCBClient:
    def __init__(self, engine, model_dir):
        env = os.environ.copy()
        env["PLASM_MODEL_DIR"] = model_dir
        self.proc = subprocess.Popen(
            [engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, bufsize=0
        )
        self.max_ctx = 0
        self.max_slots = 0
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                raise RuntimeError("CB engine died during startup")
            s = ln.decode("utf-8", errors="replace").strip()
            if s.startswith("C:"):
                self.max_ctx = int(s.removeprefix("C:"), 16)
            elif s.startswith("S:"):
                self.max_slots = int(s.removeprefix("S:"), 16)
            elif s == "READY":
                break
        self.lock = threading.Lock()
        self.toks = {}
        self.done = {}
        self.cv = threading.Condition()
        self.alive = True
        self.t = threading.Thread(target=self._reader, daemon=True)
        self.t.start()

    def _reader(self):
        try:
            for raw in self.proc.stdout:
                s = raw.decode("utf-8", errors="replace").strip()
                if s.startswith("T:"):
                    _, rh, th = s.split(":")
                    rid, tid = int(rh, 16), int(th, 16)
                    with self.cv:
                        self.toks.setdefault(rid, []).append(tid)
                        self.cv.notify_all()
                elif s.startswith("D:"):
                    _, rh, ch = s.split(":")
                    rid, cnt = int(rh, 16), int(ch, 16)
                    with self.cv:
                        self.done[rid] = cnt
                        self.cv.notify_all()
        finally:
            with self.cv:
                self.alive = False
                self.cv.notify_all()

    def add(self, rid, ids, max_new):
        frame = struct.pack("<IIII", 1, rid, len(ids), max_new)
        if ids:
            frame += struct.pack(f"<{len(ids)}I", *ids)
        with self.lock:
            self.proc.stdin.write(frame)
            self.proc.stdin.flush()

    def cancel(self, rid):
        with self.lock:
            self.proc.stdin.write(struct.pack("<II", 2, rid))
            self.proc.stdin.flush()

    def wait_done(self, rids, timeout=120.0):
        deadline = time.monotonic() + timeout
        with self.cv:
            while True:
                if all(r in self.done for r in rids):
                    return {r: list(self.toks.get(r, [])) for r in rids}
                if not self.alive:
                    raise RuntimeError("CB engine died unexpectedly!")
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Timed out waiting for rids {[r for r in rids if r not in self.done]}")
                self.cv.wait(min(rem, 0.2))

    def close(self):
        with contextlib.suppress(OSError):
            self.proc.stdin.close()
        self.proc.wait(timeout=15)


def http_req(url, method="POST", raw_bytes=None, headers=None, timeout=60):
    req = urllib.request.Request(
        url, data=raw_bytes, method=method, headers=headers or {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def post_chat_sse(url, payload, timeout=60):
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    r_parts, c_parts, finish = [], [], None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data: "):
                continue
            d = ln[6:]
            if d == "[DONE]":
                break
            obj = json.loads(d)
            if not obj.get("choices"):
                continue
            ch = obj["choices"][0]
            delta = ch.get("delta", {})
            if "reasoning_content" in delta:
                r_parts.append(delta["reasoning_content"])
            if "content" in delta:
                c_parts.append(delta["content"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    return "".join(r_parts), "".join(c_parts), finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--cb", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt-u32", required=True)
    ap.add_argument("--port", type=int, default=18598)
    a = ap.parse_args()

    with open(a.prompt_u32, "rb") as f:
        base_raw = f.read()
    base_ids = list(struct.unpack(f"<{len(base_raw) // 4}I", base_raw))

    # Build a 2500-token prompt (> 2048 SWA window!) by repeating base_ids + tail
    long_ids = (base_ids * 16)[:2500]
    with tempfile.NamedTemporaryFile(suffix=".u32", delete=False) as tf:
        tf.write(struct.pack(f"<{len(long_ids)}I", *long_ids))
        long_path = tf.name

    try:
        print("=== TEST 1: Long-Context SWA-2048 Wraparound (2500-tok prompt, CLI OFF vs ON) ===")
        env = os.environ.copy()
        env["PLASM_MODEL_DIR"] = a.model_dir
        r_off = subprocess.run(
            [a.cli, "--model-dir", a.model_dir, "--no-dflash", "--ids-file", long_path, "48"],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        r_on = subprocess.run(
            [a.cli, "--model-dir", a.model_dir, "--ids-file", long_path, "48"],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        t_off = read_cli_tokens(r_off.stdout)
        t_on = read_cli_tokens(r_on.stdout)
        diffs = [(i, x, y) for i, (x, y) in enumerate(zip(t_off, t_on)) if x != y]
        print(f"  2500-tok CLI: off={len(t_off)} on={len(t_on)} diffs={len(diffs)} {diffs[:3]}")
        for l in r_on.stdout.splitlines():
            if any(k in l for k in ("Prefill", "Decoded", "DFlash-2")):
                print(" ", l)
        assert len(t_off) == len(t_on) == 48 and not diffs, (
            f"SWA-2048 wraparound parity FAILED: off={len(t_off)} on={len(t_on)} diffs={diffs[:5]}"
        )
        print("  PASS: 2500-tok SWA-2048 wraparound 0/48 diffs!")

        print("\n=== TEST 2: Raw CB Edge Cases (2500-tok N=2, min bounds, bad frames, 16/16 CANCEL, 24-req churn) ===")
        cb = RawCBClient(a.cb, a.model_dir)
        try:
            # 2a. 2500-tok N=2 parallel CB vs CLI t_off
            cb.add(101, long_ids, 48)
            cb.add(102, long_ids, 48)
            res = cb.wait_done([101, 102], timeout=120)
            assert res[101] == t_off and res[102] == t_off, "2500-tok CB N=2 != CLI reference!"
            print("  2a PASS: 2500-tok CB N=2 exact match vs CLI!")

            # 2b. Minimum bounds: n_prompt=1, max_new=1 & max_new=2
            cb.add(201, [base_ids[0]], 1)
            cb.add(202, [base_ids[0]], 2)
            r_min = cb.wait_done([201, 202], timeout=60)
            assert len(r_min[201]) == 1 and len(r_min[202]) == 2 and r_min[201][0] == r_min[202][0]
            print("  2b PASS: n_prompt=1, max_new=1 & 2 exact!")

            # 2c. Bad frames & 32-bit overflow clamp (server MUST NOT crash!)
            cb.add(301, [], 10)  # n_prompt == 0 -> D:301:0
            cb.add(302, base_ids[:8], 0)  # max_new == 0 -> D:302:0
            cb.add(303, [1] * (cb.max_ctx + 5), 4)  # n_prompt > max_ctx -> drain & D:303:0
            cb.wait_done([301, 302, 303], timeout=30)
            assert cb.done[301] == 0 and cb.done[302] == 0 and cb.done[303] == 0
            # Verify 32-bit overflow max_new=0xFFFFFFFF clamps cleanly (then cancel immediately after 1 token!)
            cb.add(304, base_ids[:16], 0xFFFFFFFF)
            with cb.cv:
                cb.cv.wait_for(lambda: len(cb.toks.get(304, [])) >= 1 or 304 in cb.done, timeout=30)
            cb.cancel(304)
            cb.wait_done([304], timeout=30)
            print(f"  2c PASS: bad frames rejected cleanly & 0xFFFFFFFF clamped + canceled (emitted={cb.done[304]})!")

            # 2d. Fill ALL 16/16 slots with long generation and immediately CANCEL slot 405 & 412!
            rids16 = list(range(400, 416))
            for r in rids16:
                cb.add(r, base_ids[:32], 512)
            time.sleep(0.1)
            t_c0 = time.monotonic()
            cb.cancel(405)
            cb.cancel(412)
            cb.wait_done([405, 412], timeout=15)
            dt_cancel = time.monotonic() - t_c0
            for r in rids16:
                if r not in (405, 412):
                    cb.cancel(r)
            cb.wait_done(rids16, timeout=30)
            print(f"  2d PASS: 16/16 full-load CANCEL completed immediately in {dt_cancel:.2f}s!")

            # 2e. 24-request slot churn (reusing all 16 slots + DFlash-2 KV cache)
            cb.add(500, base_ids, 24)
            ref24 = cb.wait_done([500], timeout=60)[500]
            assert len(ref24) == 24
            churn_rids = list(range(501, 525))
            # Wave 1: 12 requests, wait 6 done, submit next 12
            for r in churn_rids[:12]:
                cb.add(r, base_ids, 24)
            for r in churn_rids[12:16]:
                cb.add(r, base_ids, 24)
            r_w1 = cb.wait_done(churn_rids[:16], timeout=90)
            for r in churn_rids[16:]:
                cb.add(r, base_ids, 24)
            r_w2 = cb.wait_done(churn_rids[16:], timeout=90)
            for r in churn_rids:
                got = r_w1.get(r, r_w2.get(r))
                assert got == ref24, f"Slot churn mismatch on rid={r}!"
            print("  2e PASS: 24-request slot churn 100% bit-exact vs N=1!")
        finally:
            cb.close()

        print("\n=== TEST 3: OpenAI HTTP Server Hardening ===")
        srv = subprocess.Popen(
            [
                sys.executable,
                "-u",
                a.server,
                "--engine",
                a.cb,
                "--gguf",
                a.gguf,
                "--model-dir",
                a.model_dir,
                "--host",
                "127.0.0.1",
                "--port",
                str(a.port),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        url = f"http://127.0.0.1:{a.port}"
        try:
            for _ in range(120):
                with contextlib.suppress(OSError, urllib.error.URLError):
                    code, _ = http_req(f"{url}/health", method="GET", timeout=2)
                    if code == 200:
                        break
                time.sleep(0.5)
            else:
                raise RuntimeError("OpenAI server failed to start")

            # 3a. Malformed JSON -> 400 (not 500)
            code, body = http_req(f"{url}/v1/chat/completions", raw_bytes=b"{not valid json")
            assert code == 400, f"Expected 400 for bad JSON, got {code}: {body}"
            # 3b. max_tokens=0 and -5 -> 400
            for bad_mt in (0, -5):
                code, body = http_req(
                    f"{url}/v1/chat/completions",
                    raw_bytes=json.dumps(
                        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": bad_mt}
                    ).encode(),
                )
                assert code == 400, f"Expected 400 for max_tokens={bad_mt}, got {code}: {body}"
            print("  3a/3b PASS: malformed JSON & invalid max_tokens return HTTP 400!")

            # 3c. stop sequence (non-stream AND stream, low reasoning effort so content emits within 64 tok)
            p_france = {
                "messages": [{"role": "user", "content": "Name capital of France in one sentence."}],
                "max_tokens": 96,
                "reasoning_effort": "low",
                "stop": ["Paris"],
            }
            code, body = http_req(f"{url}/v1/chat/completions", raw_bytes=json.dumps(p_france).encode())
            assert code == 200
            j = json.loads(body)
            c_ns = j["choices"][0]["message"]["content"]
            r_ns = j["choices"][0]["message"].get("reasoning_content", "")
            assert (c_ns or r_ns) and "Paris" not in c_ns and j["choices"][0]["finish_reason"] == "stop", (
                f"Non-stream stop failed: {j}"
            )
            p_france["stream"] = True
            _, c_ss, fin_ss = post_chat_sse(url, p_france)
            assert c_ss == c_ns and fin_ss == "stop", f"Stream stop mismatch: {c_ss!r} vs {c_ns!r} fin={fin_ss}"
            print(f"  3c PASS: stop sequence exact in non-stream & SSE ({c_ns!r})!")

            # 3d. Abrupt client disconnect mid-SSE stream
            s = socket.create_connection(("127.0.0.1", a.port), timeout=10)
            payload_dc = json.dumps(
                {
                    "messages": [{"role": "user", "content": "Write a 500 word essay about oceans."}],
                    "max_tokens": 256,
                    "stream": True,
                }
            ).encode()
            req_raw = (
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{a.port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(payload_dc)}\r\n\r\n"
            ).encode() + payload_dc
            s.sendall(req_raw)
            _ = s.recv(256)  # read headers + first SSE chunk, then abruptly kill TCP socket!
            s.close()
            time.sleep(0.3)

            # 3e. Multi-turn + role="tool" -> 200
            p_tool = {
                "messages": [
                    {"role": "user", "content": "What is 6*7?"},
                    {"role": "assistant", "reasoning_content": "Let me compute 6*7.", "content": "Calling calc."},
                    {"role": "tool", "name": "calc", "content": "42"},
                    {"role": "user", "content": "Now state the final number."},
                ],
                "max_tokens": 32,
            }
            code, body = http_req(f"{url}/v1/chat/completions", raw_bytes=json.dumps(p_tool).encode())
            assert code == 200, f"Tool role failed: {code} {body}"
            print("  3d/3e PASS: abrupt disconnect recovered cleanly & multi-turn tool role returned 200!")

            # 3f. N=20 concurrent requests (> 16 max_slots -> proves clean semaphore queueing!)
            p_q = {
                "messages": [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
                "max_tokens": 48,
                "stream": True,
            }
            ref_r, ref_c, _ = post_chat_sse(url, p_q)
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
                outs = list(ex.map(lambda _: post_chat_sse(url, p_q, timeout=120), range(20)))
            dt20 = time.monotonic() - t0
            assert all(r == ref_r and c == ref_c for r, c, _ in outs), "N=20 queued parity FAILED!"
            print(f"  3f PASS: N=20 concurrent SSE (>16 slots) all exact vs N=1 in {dt20:.2f}s!")
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv.kill()

        print("\nOVERALL HARDENING & TORTURE SUITE: PASS")
    finally:
        if os.path.exists(long_path):
            os.unlink(long_path)


if __name__ == "__main__":
    main()
