#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""End-to-end live concurrent OpenAI HTTP server test for plasm_openai.py (Muse Glimmer profile)."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request


def call_chat(base, prompt, stream=False, max_tokens=48):
    t0 = time.monotonic()
    body = {
        "model": "muse-glimmer-1.5-30b-plasm",
        "messages": [{"role": "user", "content": prompt}],
        "reasoning_effort": "low",
        "max_tokens": max_tokens,
        "stream": stream,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    if not stream:
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read())
        msg = d["choices"][0]["message"]
        return msg.get("reasoning_content", ""), msg.get("content", ""), d["usage"], time.monotonic() - t0
    r_acc, c_acc = [], []
    usage = None
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            dat = line[6:]
            if dat == "[DONE]":
                break
            obj = json.loads(dat)
            if "usage" in obj:
                usage = obj["usage"]
            if obj.get("choices"):
                delta = obj["choices"][0].get("delta", {})
                if "reasoning_content" in delta:
                    r_acc.append(delta["reasoning_content"])
                if "content" in delta:
                    c_acc.append(delta["content"])
    return "".join(r_acc), "".join(c_acc), usage, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, default=18575)
    a = ap.parse_args()

    srv = subprocess.Popen(
        [
            sys.executable,
            a.server,
            "--engine",
            a.engine,
            "--gguf",
            a.gguf,
            "--model-dir",
            a.model_dir,
            "--port",
            str(a.port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(120):
            if srv.poll() is not None:
                out = srv.stdout.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Server exited early ({srv.returncode}):\n{out}")
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        print("HEALTH:", r.read().decode(), flush=True)
                        break
            except (OSError, urllib.error.URLError):
                time.sleep(0.5)
        else:
            raise RuntimeError("Server timed out waiting for /health")

        with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
            print("MODELS:", r.read().decode(), flush=True)

        # Verify MuseTokenizer roundtrip directly (no extra HTTP routes)
        sys.path.insert(0, os.path.dirname(os.path.abspath(a.server)))
        import muse_glimmer_profile as mgp

        tok = mgp.MuseTokenizer(a.gguf)
        toks = tok.encode("Hello, Muse Glimmer 1.5!")
        back = tok.decode(toks).decode("utf-8")
        assert back == "Hello, Muse Glimmer 1.5!", f"roundtrip failed: {back!r}"
        print(f"TOKENIZER ROUNDTRIP OK: {len(toks)} tokens -> {back!r}", flush=True)

        prompts = [
            "What is 17 * 23? Answer briefly.",
            "Name the capital of France in one sentence.",
            "Write a Python one-liner to reverse a string.",
            "List 3 prime numbers greater than 10.",
        ]

        refs = []
        for i, p in enumerate(prompts):
            rc, ct, u, dt = call_chat(base, p, stream=False)
            refs.append((rc, ct))
            print(
                f"N=1[{i}]: ct={u['completion_tokens']} dt={dt:.2f}s content={ct[:70]!r} reasoning={rc[:40]!r}",
                flush=True,
            )

        # Concurrent N=4 SSE streaming
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            outs = [f.result() for f in [ex.submit(call_chat, base, p, True) for p in prompts]]
        wall = time.monotonic() - t0
        exact = all((outs[i][0], outs[i][1]) == refs[i] for i in range(4))
        tot_ct = sum(o[2]["completion_tokens"] for o in outs)
        print(f"CONCURRENT N=4 SSE: wall={wall:.2f}s total_ct={tot_ct} exact_vs_N1={exact}", flush=True)
        assert exact, "Concurrent N=4 SSE output mismatch vs N=1!"

        # Concurrent N=8 SSE streaming (2 copies of the 4 prompts)
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            outs8 = [f.result() for f in [ex.submit(call_chat, base, prompts[i % 4], True) for i in range(8)]]
        wall8 = time.monotonic() - t0
        exact8 = all((outs8[i][0], outs8[i][1]) == refs[i % 4] for i in range(8))
        tot_ct8 = sum(o[2]["completion_tokens"] for o in outs8)
        print(f"CONCURRENT N=8 SSE: wall={wall8:.2f}s total_ct={tot_ct8} exact_vs_N1={exact8}", flush=True)
        assert exact8, "Concurrent N=8 SSE output mismatch vs N=1!"

        print("OPENAI CONCURRENT LIVE TEST: PASS", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()


if __name__ == "__main__":
    main()
