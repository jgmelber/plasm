#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Comprehensive hardening, real-prompt prefill, and CB scaling suite for Qwen4-35B-A3B.

Covers:
  1. Real-prompt prefill benchmark & parity on 34-tok, 1024-tok, and 4096-tok prompts
     (measured on loaded server: Prefill tok/s, Decode tok/s, TTFT, Wall, Spec-decode %, Peak mem)
  2. N = 1, 2, 4, 6, 8 concurrent CB decode scaling + 100% EXACT token-for-token batch invariance
  3. Immediate CANCEL with every slot occupied, with exact tokens for the surviving requests
  4. Bad binary frames (n_prompt=0, max_new=0, n_prompt>max_ctx, bad vocab id) + 0xFFFFFFFF clamp
  5. 24-request slot churn (100% exact vs N=1)
  6. State-migration transitions: Solo-MTP (N=1) -> N=2 RR-MTP -> N=4 CB -> N=8 CB (100% exact;
     the N=8 stage runs on builds with 8 slots)
  7. OpenAI HTTP server hardening (plasm_openai.py + qwen4_kfd_cb):
     - malformed JSON -> 400, invalid max_tokens -> 400
     - abrupt SSE client disconnect recovery
     - N = 12 (> 8 slots) concurrent queued SSE -> exact_vs_N1=True
"""

import argparse
import concurrent.futures
import glob
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TOKDIR = os.path.abspath(os.path.join(HERE, "..", "..", "tests", "tok"))
SYSTEM_OFF = "Reasoning effort is set to off."


def render_qwen4_chat(user_prompt):
    return (
        "<|im_start|>system\n"
        + SYSTEM_OFF
        + "<|im_end|>\n"
        + "<|im_start|>user\n"
        + user_prompt
        + "<|im_end|>\n"
        + "<|im_start|>assistant\n<think></think>"
    )


def read_gpu_mem_gib(pid):
    """Returns (vram_gib, gtt_gib, rss_gib) sampled from sysfs + /proc/<pid>/status."""
    vram = gtt = 0
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        try:
            with open(p) as f:
                vram = max(vram, int(f.read().strip()))
        except OSError:
            pass
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used")):
        try:
            with open(p) as f:
                gtt = max(gtt, int(f.read().strip()))
        except OSError:
            pass
    rss_kb = 0
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                    break
    except OSError:
        pass
    return vram / (1024**3), gtt / (1024**3), rss_kb / (1024**2)


def make_sized_prompt(ref, target_tokens):
    """Build a realistic technical prompt tokenized to exact target_tokens (within +-2)."""
    header = (
        "You are reviewing a systems architecture document. Read the notes below and "
        "produce a concise 3-bullet engineering summary.\n\n"
    )
    paras = [
        (
            "Section A: Memory hierarchy analysis for high-throughput inference engines on discrete and unified-memory "
            "AMD GPUs. Coalesced 128-bit vector loads saturate GDDR6 and LPDDR5X channels when workgroup grids cover "
            "all compute units with at least four active waves per SIMD."
        ),
        (
            "Section B: Chunked prefill uses WMMA 16x16x16 matrix instructions on Q8_1 activations and block-quantized "
            "weights (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) decoded in registers with zero intermediate global roundtrips."
        ),
        (
            "Section C: Gated DeltaNet layers maintain a 128x128 FP32 state per value head resident in VGPRs across the "
            "prefill chunk, avoiding repeated global state traffic while keeping FP32 recurrence exact."
        ),
        (
            "Section D: Continuous batching multiplexes up to eight concurrent requests with solo/dual round-robin MTP=3 "
            "speculative decoding at low concurrency and fused single-read B=4/B=8 passes at higher concurrency."
        ),
    ]
    base_ids = ref.tokenize(render_qwen4_chat(header).encode("utf-8"))
    body_parts = []
    idx = 0
    while True:
        candidate = header + "\n".join(body_parts)
        ids = ref.tokenize(render_qwen4_chat(candidate).encode("utf-8"))
        if len(ids) >= target_tokens:
            # Trim user text words if needed to land close to target_tokens
            if len(ids) > target_tokens + 8 and body_parts:
                last_words = body_parts[-1].split()
                while len(ids) > target_tokens and len(last_words) > 1:
                    last_words.pop()
                    body_parts[-1] = " ".join(last_words)
                    ids = ref.tokenize(render_qwen4_chat(header + "\n".join(body_parts)).encode("utf-8"))
            return header + "\n".join(body_parts), ids
        body_parts.append(f"[Note {idx + 1}] {paras[idx % len(paras)]}")
        idx += 1
        if idx > 500:
            return header + "\n".join(body_parts), base_ids


class CBClient:
    def __init__(self, engine_path, model_dir):
        env = os.environ.copy()
        env["PLASM_MODEL_DIR"] = model_dir
        self.proc = subprocess.Popen(
            [engine_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            bufsize=0,
        )
        t0 = time.monotonic()
        self.max_ctx = None
        self.max_slots = None
        while True:
            line = self.proc.stdout.readline().decode("utf-8", errors="replace").strip()
            if not line:
                raise RuntimeError(f"CB engine exited before READY (rc={self.proc.poll()})")
            if line.startswith("C:"):
                self.max_ctx = int(line.removeprefix("C:"), 16)
            elif line.startswith("S:"):
                self.max_slots = int(line.removeprefix("S:"), 16)
            elif line == "READY":
                break
        self.load_s = time.monotonic() - t0
        v, g, r = read_gpu_mem_gib(self.proc.pid)
        self.peak_vram = v
        self.peak_gtt = g
        self.peak_rss = r

    def sample_mem(self):
        v, g, r = read_gpu_mem_gib(self.proc.pid)
        self.peak_vram = max(self.peak_vram, v)
        self.peak_gtt = max(self.peak_gtt, g)
        self.peak_rss = max(self.peak_rss, r)
        return v, g, r

    def send_add(self, rid, ids, max_new):
        frame = struct.pack("<IIII", 1, rid, len(ids), max_new)
        if ids:
            frame += struct.pack(f"<{len(ids)}I", *ids)
        self.proc.stdin.write(frame)
        self.proc.stdin.flush()

    def send_cancel(self, rid):
        self.proc.stdin.write(struct.pack("<II", 2, rid))
        self.proc.stdin.flush()

    def readline(self):
        raw = self.proc.stdout.readline()
        if not raw:
            raise RuntimeError(f"CB engine exited unexpectedly (rc={self.proc.poll()})")
        line = raw.decode("utf-8", errors="replace").strip()
        if "FAIL" in line:
            raise RuntimeError(f"CB engine FAIL: {line}")
        return line

    def run_batch(self, reqs):
        t_start = time.monotonic()
        buf = bytearray()
        for rid, ids, mn in reqs:
            buf += struct.pack("<IIII", 1, rid, len(ids), mn)
            if ids:
                buf += struct.pack(f"<{len(ids)}I", *ids)
        self.proc.stdin.write(buf)
        self.proc.stdin.flush()

        pending = {rid for rid, _, _ in reqs}
        toks = {rid: [] for rid, _, _ in reqs}
        t_first = {}
        t_last = {}
        step = 0
        while pending:
            line = self.readline()
            now = time.monotonic()
            if line.startswith("T:"):
                _, rhex, thex = line.split(":")
                rid, tid = int(rhex, 16), int(thex, 16)
                if rid not in t_first:
                    t_first[rid] = now
                t_last[rid] = now
                toks[rid].append(tid)
                step += 1
                if (step & 31) == 0:
                    self.sample_mem()
            elif line.startswith("D:"):
                _, rhex, _ = line.split(":")
                pending.discard(int(rhex, 16))
        self.sample_mem()
        t_wall = time.monotonic() - t_start
        out = {}
        for rid, _, _ in reqs:
            tf = t_first.get(rid, t_start)
            tl = t_last.get(rid, tf)
            out[rid] = (toks[rid], tf - t_start, tl - t_start, tf, tl)
        return out, t_wall

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait(timeout=15)
        if rc != 0:
            raise RuntimeError(f"CB engine exited with rc={rc}")


def check_prefill_scheduling(cb, long_ids, long_ref, short_ids, short_ref):
    mixed, _ = cb.run_batch([(1, long_ids, 1), (2, short_ids, 2)])
    long_tokens, _, _, long_first, _ = mixed[1]
    short_tokens, _, _, _, short_last = mixed[2]
    assert long_tokens == long_ref[:1] and short_tokens == short_ref[:2]
    assert len(short_tokens) == 2 and short_last < long_first, "short stream queued behind long prefill"

    # Keep refilling the lower slots with strictly shorter prompts until the last slot gets a turn.
    cb.send_cancel(1)  # Discard the long prompt's checkpoint so it needs multiple fairness turns.
    last = cb.max_slots - 1
    pending = set(range(cb.max_slots))
    for rid in range(cb.max_slots):
        cb.send_add(rid, long_ids if rid == last else short_ids, 1)
    seen = set()
    next_id = cb.max_slots
    # Even the per-token prefill build consumes up to 32 prompt tokens per turn.
    limit = 8 * cb.max_slots * ((len(long_ids) + 31) // 32)
    while pending:
        parts = cb.readline().split(":")
        if parts[0] not in ("T", "D"):
            continue
        rid, value = (int(field, 16) for field in parts[1:])
        assert rid in pending
        if parts[0] == "T":
            assert rid not in seen and value == (long_ref if rid == last else short_ref)[0]
            seen.add(rid)
            continue
        assert rid in seen and value == 1
        pending.remove(rid)
        if last in pending:
            assert next_id - cb.max_slots < limit, "prefill starved by slot reuse"
            cb.send_add(next_id, short_ids, 1)
            pending.add(next_id)
            next_id += 1


def run_cli_spec_stats(cli_path, model_dir, prompt_text, max_new):
    """Run CLI binary once to get exact MTP spec-decode hit rate & output text."""
    env = os.environ.copy()
    env["PLASM_MODEL_DIR"] = model_dir
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(prompt_text)
        pfile = tf.name
    try:
        r = subprocess.run(
            [cli_path, "@" + pfile, str(max_new)],
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        if r.returncode != 0:
            raise RuntimeError(f"CLI failed rc={r.returncode}: {r.stdout[-300:]} {r.stderr[-300:]}")
        decoded = steps = df_steps = df_accepts = 0
        df_b = 6
        for line in r.stdout.splitlines():
            if "Decoded tokens:" in line:
                parts = line.split()
                for i, tok in enumerate(parts):
                    if tok == "tokens:" and i + 1 < len(parts):
                        decoded = int(parts[i + 1])
                    elif tok == "DF_B:" and i + 1 < len(parts):
                        df_b = int(parts[i + 1])
                    elif tok == "steps:" and i + 1 < len(parts):
                        if i > 0 and parts[i - 1] == "DFlash2":
                            df_steps = int(parts[i + 1])
                        else:
                            steps = int(parts[i + 1])
                    elif tok == "accepts:" and i + 1 < len(parts):
                        df_accepts = int(parts[i + 1])
        if df_steps > 0:
            drafted = max(1, df_b - 1) * df_steps
            hit_pct = (100.0 * df_accepts / drafted) if drafted > 0 else 0.0
            return hit_pct, decoded, df_steps
        # Each MTP=3 verify step drafts 3 tokens and emits 1 bonus + accepted drafts.
        # First token came from prefill, so verified tokens = max(0, decoded - 1).
        verified = max(0, decoded - 1)
        accepted = max(0, verified - steps)
        drafted = 3 * steps
        hit_pct = (100.0 * accepted / drafted) if drafted > 0 else 0.0
        return hit_pct, decoded, steps
    finally:
        os.unlink(pfile)


def run_http_hardening(server_py, cb_path, gguf, udata, model_dir, port, short_prompts, ref_texts):
    print("\n=== Suite 7: OpenAI HTTP Server Hardening (plasm_openai.py + qwen4_kfd_cb) ===", flush=True)
    env = os.environ.copy()
    env["PLASM_MODEL_DIR"] = model_dir
    srv = subprocess.Popen(
        [
            sys.executable,
            "-I",
            server_py,
            "--engine",
            cb_path,
            "--gguf",
            gguf,
            "--udata",
            udata,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--model-id",
            "qwen4-35b-a3b-plasm",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        t0 = time.monotonic()
        while True:
            if srv.poll() is not None:
                out = srv.stdout.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP server exited early rc={srv.returncode}: {out[-500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                    h = json.loads(resp.read().decode())
                    if resp.status == 200 and h.get("status") == "ok":
                        print(f"  /health OK in {time.monotonic() - t0:.1f}s: {h}", flush=True)
                        break
            except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError):
                time.sleep(0.5)
            if time.monotonic() - t0 > 120:
                raise RuntimeError("HTTP server /health timeout")

        # 7a. Malformed JSON -> 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(
            "POST", "/v1/chat/completions", body=b"{not valid json", headers={"Content-Type": "application/json"}
        )
        r = conn.getresponse()
        r.read()
        assert r.status == 400, f"expected 400 for malformed JSON, got {r.status}"
        conn.close()

        # 7b. Invalid max_tokens -> 400 (0, -5, "abc", True)
        for bad_mt in (0, -5, "abc", True):
            body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": bad_mt}).encode()
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            assert r.status == 400, f"expected 400 for max_tokens={bad_mt!r}, got {r.status}"
            conn.close()
        print("  Malformed JSON & invalid max_tokens -> 400: PASS", flush=True)

        # 7c. Abrupt SSE client disconnect recovery
        s = socket.create_connection(("127.0.0.1", port), timeout=15)
        body = json.dumps(
            {"messages": [{"role": "user", "content": short_prompts[0]}], "max_tokens": 128, "stream": True}
        ).encode()
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode() + body
        s.sendall(req)
        got = s.recv(512)
        assert b"200" in got, f"expected 200 SSE start, got {got[:120]!r}"
        s.close()  # abrupt disconnect mid-stream!
        time.sleep(0.5)
        # Verify healthy request works cleanly immediately after disconnect
        probe_body = json.dumps(
            {"messages": [{"role": "user", "content": short_prompts[0]}], "max_tokens": 32, "stream": False}
        ).encode()
        req_u = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=probe_body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_u, timeout=30) as resp:
            j = json.loads(resp.read().decode())
            assert j["choices"][0]["message"]["content"] == ref_texts[0], "post-disconnect text mismatch!"
        print("  Abrupt SSE disconnect recovery: PASS", flush=True)

        # 7d. N = 12 (> 8 slots) concurrent queued SSE -> exact_vs_N1=True
        def one_sse(i):
            pidx = i % len(short_prompts)
            b = json.dumps(
                {"messages": [{"role": "user", "content": short_prompts[pidx]}], "max_tokens": 32, "stream": True}
            ).encode()
            rq = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=b,
                headers={"Content-Type": "application/json"},
            )
            chunks = []
            with urllib.request.urlopen(rq, timeout=90) as resp:
                assert resp.status == 200
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    obj = json.loads(payload)
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if "content" in delta:
                            chunks.append(delta["content"])
            return pidx, "".join(chunks)

        t_sse = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            results = list(ex.map(one_sse, range(12)))
        exact = all(txt == ref_texts[pidx] for pidx, txt in results)
        print(
            f"  N=12 (>8 slots) concurrent queued SSE: exact_vs_N1={exact} (wall={time.monotonic() - t_sse:.2f}s)",
            flush=True,
        )
        assert exact, "N=12 SSE output did not match N=1 reference!"
        return True
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cb", required=True, help="path to qwen4_kfd_cb binary")
    ap.add_argument("--cli", default="", help="optional path to qwen4_kfd CLI binary for spec-decode hit rate")
    ap.add_argument("--server", default="", help="optional path to plasm_openai.py for HTTP hardening")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--udata", required=True)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--port", type=int, default=18596)
    a = ap.parse_args()

    sys.path.insert(0, TOKDIR)
    import tokref

    ref = tokref.Ref(a.gguf, a.udata)
    u2b = {v.decode("utf-8"): b for b, v in ref.b2u.items()}
    pieces = []
    for t, ty in zip(ref.tokens, ref.ttype):
        if ty in (1, 4, 6):
            try:
                pieces.append(bytes(u2b[ch] for ch in t.decode("utf-8")))
            except (KeyError, UnicodeDecodeError):
                pieces.append(t)
        else:
            pieces.append(b"")

    def decode_ids(ids):
        return b"".join(pieces[i] for i in ids).decode("utf-8", errors="replace")

    short_prompts = [
        "Explain in two short sentences what a GPU is.",
        "Write a concise Python function to compute the nth Fibonacci number iteratively.",
        "List five prime numbers greater than 20 and explain why 29 is prime.",
        "Describe how a hash table resolves collisions using open addressing.",
        "Compare TCP and UDP in three bullet points.",
        "Explain what virtual memory paging is and why operating systems use it.",
        "Write a SQL query to find the top 3 customers by total order amount.",
        "Summarize the difference between stack allocation and heap allocation in C.",
    ]
    short_ids = [ref.tokenize(render_qwen4_chat(p).encode("utf-8")) for p in short_prompts]

    p1k_text, p1k_ids = make_sized_prompt(ref, 1024)
    p4k_text, p4k_ids = make_sized_prompt(ref, 4096)

    cli_hits = {}
    if a.cli:
        print("=== Measuring CLI MTP=3 Spec-Decode Hit Rates (34 / 1024 / 4096 tok) ===", flush=True)
        for label, txt in (("34-tok", short_prompts[0]), ("1024-tok", p1k_text), ("4096-tok", p4k_text)):
            hit, dec, st = run_cli_spec_stats(a.cli, a.model_dir, txt, a.max_new)
            cli_hits[label] = hit
            print(f"  CLI {label:8s}: decoded={dec} steps={st} spec_hit={hit:.1f}%", flush=True)

    cb = CBClient(a.cb, a.model_dir)
    print(
        f"\nCB Engine READY in {cb.load_s:.2f}s (max_ctx={cb.max_ctx}, max_slots={cb.max_slots}, "
        f"VRAM={cb.peak_vram:.2f} GiB, GTT={cb.peak_gtt:.2f} GiB, RSS={cb.peak_rss:.2f} GiB)",
        flush=True,
    )
    rid_gen = 1

    # --- Suite 1: Real-Prompt Prefill Speed & Six-Column Table (34, 1024, 4096 tok) ---
    print("\n=== Suite 1: Real-Prompt Prefill & Decode (6-Column Table, loaded server) ===", flush=True)
    print(
        f"{'Prompt':>10s} | {'Prefill tok/s':>13s} | {'Decode tok/s':>12s} | {'TTFT (s)':>8s} | "
        f"{'Wall (s)':>8s} | {'Spec hit (%)':>12s} | {'Peak mem (GiB)':>14s}",
        flush=True,
    )
    print("-" * 92, flush=True)
    # Warm-up 1 short request (unmeasured)
    cb.run_batch([(rid_gen, short_ids[0], 8)])
    rid_gen += 1
    pf_samples = {}
    for label, ids in (("34-tok", short_ids[0]), ("1024-tok", p1k_ids), ("4096-tok", p4k_ids)):
        res, _ = cb.run_batch([(rid_gen, ids, a.max_new)])
        toks, ttft, rwall, tf, tl = res[rid_gen]
        rid_gen += 1
        pf_tps = len(ids) / ttft if ttft > 0 else 0.0
        dec_tps = (len(toks) - 1) / (tl - tf) if len(toks) > 1 and tl > tf else 0.0
        v, g, _ = cb.sample_mem()
        hit_s = f"{cli_hits[label]:11.1f}%" if label in cli_hits else "           -"
        print(
            f"{f'{label}({len(ids)})':>10s} | {pf_tps:13.1f} | {dec_tps:12.2f} | {ttft:8.3f} | "
            f"{rwall:8.3f} | {hit_s} | {v + g:14.2f}",
            flush=True,
        )
        pf_samples[label] = (toks, decode_ids(toks[:24]))
    for label, (toks, preview) in pf_samples.items():
        print(f"  [{label}] first 8 ids={toks[:8]} text={preview!r}", flush=True)

    # Establish N=1 ground truth for all 8 prompts
    n1_ref = {}
    n1_ref32 = {}
    for i, ids in enumerate(short_ids):
        res, _ = cb.run_batch([(rid_gen, ids, max(64, a.max_new))])
        n1_ref[i] = res[rid_gen][0]
        n1_ref32[i] = decode_ids(n1_ref[i][:32])
        rid_gen += 1

    if cb.max_slots >= 2:
        check_prefill_scheduling(cb, p1k_ids, pf_samples["1024-tok"][0], short_ids[0], n1_ref[0])
        print("  Mixed prefill, decode interleaving and progress under slot churn: PASS", flush=True)

    # --- Suite 2: N = 1, 2, 4, 6, 8 CB Parallel Decode Scaling & 100% Exact Parity ---
    print(f"\n=== Suite 2: CB Parallel Decode Scaling N=1,2,4,6,8 (max_new={a.max_new}) ===", flush=True)
    print(
        f"{'N':>3s} | {'Prefill tok/s':>13s} | {'Decode tok/s':>12s} | {'Decode/req':>10s} | "
        f"{'TTFT (s)':>8s} | {'Wall (s)':>8s} | {'Peak mem (GiB)':>14s} | {'Parity':>8s}",
        flush=True,
    )
    print("-" * 92, flush=True)
    for N in (1, 2, 4, 6, 8):
        if N > cb.max_slots:
            continue
        reqs = []
        rid_to_p = {}
        for k in range(N):
            pidx = k % len(short_ids)
            reqs.append((rid_gen, short_ids[pidx], a.max_new))
            rid_to_p[rid_gen] = pidx
            rid_gen += 1
        res, batch_wall = cb.run_batch(reqs)
        mismatches = 0
        total_pt = sum(len(ids) for _, ids, _ in reqs)
        total_dt = 0
        t_pf_done = max(v[3] for v in res.values())
        t_dec_end = max(v[4] for v in res.values())
        max_ttft = max(v[1] for v in res.values())
        for rid, (toks, _ttft, _rw, _tf, _tl) in res.items():
            pidx = rid_to_p[rid]
            if toks != n1_ref[pidx][: a.max_new]:
                mismatches += 1
                print(f"    MISMATCH N={N} pidx={pidx}: got={toks[:8]} ref={n1_ref[pidx][:8]}", flush=True)
            total_dt += max(0, len(toks) - 1)
        agg_pf = total_pt / max_ttft if max_ttft > 0 else 0.0
        agg_dec = total_dt / (t_dec_end - t_pf_done) if t_dec_end > t_pf_done else 0.0
        v, g, _ = cb.sample_mem()
        st = "EXACT" if mismatches == 0 else f"FAIL({mismatches})"
        print(
            f"{N:3d} | {agg_pf:13.1f} | {agg_dec:12.2f} | {agg_dec / N:10.2f} | "
            f"{max_ttft:8.3f} | {batch_wall:8.3f} | {v + g:14.2f} | {st:>8s}",
            flush=True,
        )
        assert mismatches == 0, f"Batch invariance failed at N={N}"

    print(f"\n=== Suite 3: Immediate CANCEL at capacity (N={cb.max_slots}) ===", flush=True)
    full_batch = [(rid_gen + k, short_ids[k % len(short_ids)], 64) for k in range(cb.max_slots)]
    cancel_rid = full_batch[-1][0]
    rid_gen += cb.max_slots
    t0 = time.monotonic()
    for rid, ids, mn in full_batch:
        cb.send_add(rid, ids, mn)
    cb.send_cancel(cancel_rid)
    pending = {r[0] for r in full_batch}
    full_tokens = {r[0]: [] for r in full_batch}
    cancel_done_t = None
    while pending:
        line = cb.readline()
        if line.startswith("T:"):
            _, rh, th = line.split(":")
            full_tokens[int(rh, 16)].append(int(th, 16))
        elif line.startswith("D:"):
            _, rh, _ = line.split(":")
            drid = int(rh, 16)
            pending.discard(drid)
            if drid == cancel_rid:
                cancel_done_t = time.monotonic() - t0
    assert cancel_done_t is not None and cancel_done_t < 5.0, f"CANCEL starved or slow: {cancel_done_t}"
    for k, (rid, _, mn) in enumerate(full_batch):
        if rid == cancel_rid:
            assert len(full_tokens[rid]) < mn, f"cancelled req emitted all {mn} tokens!"
        else:
            assert full_tokens[rid] == n1_ref[k % len(short_ids)][:mn], f"survivor {rid} parity mismatch"
    print(
        f"  CANCEL completed in {cancel_done_t:.3f}s (emitted={len(full_tokens[cancel_rid])}), "
        f"survivors with exact tokens={len(full_batch) - 1}: PASS",
        flush=True,
    )

    # --- Suite 4: Bad Frames & 0xFFFFFFFF Overflow Clamp ---
    print("\n=== Suite 4: Bad Frames & 0xFFFFFFFF Overflow Clamp ===", flush=True)
    bad_cases = [
        ("n_prompt=0", [], 16),
        ("max_new=0", short_ids[0], 0),
        ("n_prompt>max_ctx", [100] * (cb.max_ctx + 4), 4),
        ("bad_vocab_id", [short_ids[0][0], 300000], 4),
    ]
    for name, ids, mn in bad_cases:
        rid = rid_gen
        rid_gen += 1
        cb.send_add(rid, ids, mn)
        line = cb.readline()
        assert line == f"D:{rid:08X}:00000000", f"bad frame {name}: expected D:{rid:08X}:00000000, got {line!r}"
    # 0xFFFFFFFF overflow clamp: submit, verify it emits valid tokens matching N=1, then cancel
    ovf_rid = rid_gen
    rid_gen += 1
    cb.send_add(ovf_rid, short_ids[0], 0xFFFFFFFF)
    ovf_toks = []
    cancelled = False
    while True:
        line = cb.readline()
        if line.startswith("T:"):
            _, rh, th = line.split(":")
            if int(rh, 16) == ovf_rid:
                ovf_toks.append(int(th, 16))
                if len(ovf_toks) >= 4 and not cancelled:
                    cb.send_cancel(ovf_rid)
                    cancelled = True
        elif line.startswith("D:"):
            _, rh, _ = line.split(":")
            if int(rh, 16) == ovf_rid:
                break
    assert len(ovf_toks) >= 4 and ovf_toks == n1_ref[0][: len(ovf_toks)], "0xFFFFFFFF clamp token mismatch!"
    print(
        f"  All 4 bad frames rejected cleanly + 0xFFFFFFFF clamped & cancelled ({len(ovf_toks)} exact toks): PASS",
        flush=True,
    )

    # --- Suite 5: 24-Request Slot Churn (100% exact vs N=1) ---
    print("\n=== Suite 5: 24-Request Slot Churn ===", flush=True)
    t0 = time.monotonic()
    total_reqs = 24
    in_flight = {}
    toks_churn = {}
    next_q = 0
    done_cnt = 0
    while done_cnt < total_reqs:
        while len(in_flight) < cb.max_slots and next_q < total_reqs:
            rid = rid_gen
            rid_gen += 1
            pidx = next_q % len(short_ids)
            mn = 16 + (next_q % 4) * 12
            cb.send_add(rid, short_ids[pidx], mn)
            in_flight[rid] = (pidx, mn)
            toks_churn[rid] = []
            next_q += 1
        line = cb.readline()
        if line.startswith("T:"):
            _, rh, th = line.split(":")
            toks_churn[int(rh, 16)].append(int(th, 16))
        elif line.startswith("D:"):
            _, rh, _ = line.split(":")
            drid = int(rh, 16)
            pidx, mn = in_flight.pop(drid)
            assert toks_churn[drid] == n1_ref[pidx][:mn], f"churn req {drid} mismatch!"
            done_cnt += 1
    print(
        f"  24-request churn across {cb.max_slots} slots: 24/24 EXACT in {time.monotonic() - t0:.2f}s: PASS", flush=True
    )

    # --- Suite 6: Solo-MTP (N=1) -> N=2 RR-MTP -> N=4 CB -> N=8 CB Transitions ---
    print("\n=== Suite 6: Mid-decode joins ===", flush=True)
    r0 = rid_gen
    rid_gen += 1
    cb.send_add(r0, short_ids[0], 64)
    pending = {r0}
    toks_tr = {r0: []}
    exp_tr = {r0: n1_ref[0][:64]}
    # Map the first stream's token count to the target batch size and output budget for new requests.
    joins = {8: (2, 48), 20: (4, 36), 32: (8, 24)}
    while pending:
        line = cb.readline()
        if line.startswith("T:"):
            _, rh, th = line.split(":")
            rid, tid = int(rh, 16), int(th, 16)
            toks_tr[rid].append(tid)
            if rid == r0 and len(toks_tr[r0]) in joins:
                target, max_new = joins[len(toks_tr[r0])]
                for k in range(len(toks_tr), min(target, cb.max_slots)):
                    rk = rid_gen
                    rid_gen += 1
                    cb.send_add(rk, short_ids[k], max_new)
                    pending.add(rk)
                    toks_tr[rk] = []
                    exp_tr[rk] = n1_ref[k][:max_new]
        elif line.startswith("D:"):
            _, rh, _ = line.split(":")
            pending.discard(int(rh, 16))
    for rid, exp in exp_tr.items():
        assert toks_tr[rid] == exp, f"transition parity mismatch for rid={rid}"
    assert len(exp_tr) == min(8, cb.max_slots)
    print(f"  Stream parity at N={len(exp_tr)}: EXACT", flush=True)

    cb.close()

    # --- Suite 7: OpenAI HTTP Server Hardening ---
    if a.server:
        run_http_hardening(a.server, a.cb, a.gguf, a.udata, a.model_dir, a.port, short_prompts, n1_ref32)

    print(
        f"\nALL QWEN4 HARDENING SUITES PASSED! "
        f"(Peak VRAM={cb.peak_vram:.2f} GiB, GTT={cb.peak_gtt:.2f} GiB, Total GPU={cb.peak_vram + cb.peak_gtt:.2f} GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
