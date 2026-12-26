#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""arch/gfx1151/tools/bench/bench_qwen4.py - Qwen4-35B-A3B on Strix Halo: Plasm vs llama.cpp, same prompt ids.

  python3 -I bench_qwen4.py --engine <serve qwen4_kfd> --ll <llama.cpp bin dir> --models <dir> [--out DIR]
         [--lens 128,1024,4096,16384] [--new 256] [--configs plasm,vk,vk-mtp,rocm,rocm-mtp] [--reps 1]

Prompts are built as in arch/gfx1151/tests/p3/p3_ctx.sh: a chat turn around the first tokens of a text file
(default CPython's argparse.py), tokenized by llama.cpp's llama-server on the same GGUF, cut to exactly N ids.
Every engine gets the same ids and decodes greedily up to --new tokens.

  plasm      Plasm's serve build (SERVE=1 PF=1 MAX_SEQ >= N + new + 4; MTP=3 is built in), timed by
             arch/gfx1151/tests/ctx/timed_serve.py from the client side. A start that exits 3 (the known
             queue-start fault, arch/gfx1151/README.md) is retried.
  vk, rocm   llama-server -dev Vulkan0 / ROCm0, -fa on, no speculation (default -b / -ub: pass --ll-args to tune).
  *-mtp      the same with --spec-type draft-mtp --spec-draft-n-max 3 (the GGUF's MTP head).

Method (what the numbers mean, so that the two engines compare like for like):
  - Warmup: every measured request follows --warmup untimed requests (default 1) of the same prompt length (the
    prompt ids reversed, so no prefix is shared with the measured request) on the same process: for Plasm on the
    same engine instance (timed_serve.py --warmup), for llama.cpp on the server, once per length. Each Plasm point
    is otherwise a fresh engine start (load time is reported separately).
  - Prefill tok/s: Plasm = n_prompt / time to first token, measured by the client (request written -> first token
    line), so it includes the first decode step and the pipe; llama.cpp = its prompt_per_second (prompt evaluation
    only). The Plasm figure is therefore the more conservative of the two.
  - Decode tok/s: Plasm = (n_generated - 1) / (last token - first token), client side, MTP=3 (tokens arrive in
    bursts of up to 4 per step); llama.cpp = predicted_per_second (its own timer over the generated tokens).
  - Every configuration decodes greedily from the same prompt ids up to --new tokens. A row that failed (rc != 0) or
    stopped early (fewer than --new tokens, e.g. at an end-of-text token) is kept in results.jsonl but left out of
    the table's mean; the table shows mean and min..max over the remaining reps and how many were dropped.
  - Prompt ids are cached in DIR as pN.ids.json together with prompts.meta.json (text file, its sha256, GGUF);
    they are regenerated when the text or model changes.
The whole run holds the GPU lock (GPU_LOCK, default /tmp/qwen4-gpu.lock; waits up to --lock-wait s). Output: DIR/results.jsonl and DIR/results.md;
per-run Plasm logs DIR/plasm.pN.rK.log.
"""

import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
PORT = HERE.parents[3]
TIMED = PORT / "arch/gfx1151/tests/ctx/timed_serve.py"
GGUF = "qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LL_PORT = 18095
LLAMA = {
    "vk": ["-dev", "Vulkan0"],
    "vk-mtp": ["-dev", "Vulkan0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
    "rocm": ["-dev", "ROCm0"],
    "rocm-mtp": ["-dev", "ROCm0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
}


def post(path, req, timeout=7200):
    r = urllib.request.Request(
        f"http://127.0.0.1:{LL_PORT}{path}", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}
    )
    return json.load(urllib.request.urlopen(r, timeout=timeout))


class LlamaServer:
    def __init__(self, ll, model, ctx, extra, log):
        try:  # a server already answering on the port would be measured instead of ours
            urllib.request.urlopen(f"http://127.0.0.1:{LL_PORT}/health", timeout=2)
            raise RuntimeError(f"port {LL_PORT} is already in use (another llama-server?)")
        except OSError:
            pass
        self.log = open(log, "w")  # noqa: SIM115
        self.p = subprocess.Popen(
            [
                str(pathlib.Path(ll) / "llama-server"),
                "-m",
                model,
                "-ngl",
                "99",
                "-fa",
                "on",
                "-c",
                str(ctx),
                "-np",
                "1",
                "--host",
                "127.0.0.1",
                "--port",
                str(LL_PORT),
            ]
            + extra,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        for _ in range(900):
            if self.p.poll() is not None:
                self.close()
                raise RuntimeError(f"llama-server exited rc={self.p.returncode}, see {log}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{LL_PORT}/health", timeout=2)
                return
            except OSError:
                time.sleep(1)
        self.close()
        raise RuntimeError("llama-server did not become ready")

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.log.close()


def make_prompts(a, model, out, dev):
    text = pathlib.Path(a.text).read_bytes()
    meta = {
        "text": str(pathlib.Path(a.text).resolve()),
        "sha256": hashlib.sha256(text).hexdigest(),
        "gguf": str(pathlib.Path(model).name),
    }
    mf = out / "prompts.meta.json"
    old = json.loads(mf.read_text()) if mf.exists() else None
    stale = old is not None and old != meta
    need = [n for n in a.lens if stale or not (out / f"p{n}.ids.json").exists()]
    if old is None and not need:
        print(f"note: {out} has prompt ids without prompts.meta.json; reusing them", file=sys.stderr)
    if need:
        srv = LlamaServer(a.ll, model, 4096, dev, out / "tokenize.server.log")
        try:
            tok = lambda s: post("/tokenize", {"content": s, "add_special": False, "parse_special": True})["tokens"]
            head = tok("<|im_start|>user\nRead this Python source file.\n\n")
            tail = tok("\n\nExplain in detail what the code above does.<|im_end|>\n<|im_start|>assistant\n")
            body = tok(pathlib.Path(a.text).read_text(encoding="utf-8", errors="replace"))
            for n in need:
                k = n - len(head) - len(tail)
                if not 0 < k <= len(body):
                    sys.exit(f"text too short for {n} ids ({len(body)} body tokens)")
                ids = head + body[:k] + tail
                (out / f"p{n}.ids.json").write_text(json.dumps({"prompt": ids}))
        finally:
            srv.close()
        mf.write_text(json.dumps(meta))
    return {n: json.loads((out / f"p{n}.ids.json").read_text())["prompt"] for n in a.lens}


def run_plasm(a, n, out, rep):
    res = out / f"plasm.p{n}.r{rep}.json"
    log = out / f"plasm.p{n}.r{rep}.log"
    env = dict(os.environ, PLASM_MODEL_DIR=a.models)
    for attempt in range(1, 5):
        res.unlink(missing_ok=True)  # never read a previous run's result back as this one's
        with open(log, "w") as lf:
            cp = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(TIMED),
                    a.engine,
                    str(out / f"p{n}.ids.json"),
                    str(a.new),
                    str(res),
                    "--warmup",
                    str(a.warmup),
                ],
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                check=False,
            )
        r = json.loads(res.read_text()) if res.exists() else {"rc": cp.returncode or -1}
        if r.get("rc") != 3:
            break
    if r.get("rc") != 0:
        print(f"plasm p{n} r{rep}: rc={r.get('rc')} (see {log})", file=sys.stderr)
    stats = next((l for l in r.get("engine_lines", []) if "MTP steps" in l), "")
    tps = None
    if "Avg tok/step (x100):" in stats:
        tps = int(stats.rsplit(":", 1)[1]) / 100.0
    return {
        "engine": "plasm",
        "n_prompt": n,
        "rep": rep,
        "rc": r.get("rc"),
        "starts": attempt,
        "n_gen": len(r.get("plasm", [])),
        "load_s": r.get("load_s"),
        "prefill_tok_s": r.get("prefill_tok_s"),
        "decode_tok_s": r.get("decode_tok_s"),
        "tok_per_step": tps,
    }


def run_llama(cfg, n, ids, a, rep):
    if rep == 0:
        for _ in range(a.warmup):  # warm the server at this prompt length (graphs, buffers, kernels for this shape)
            post("/completion", {"prompt": ids[::-1], "n_predict": 16, "temperature": 0, "cache_prompt": False})
    req = {
        "prompt": ids,
        "n_predict": a.new,
        "temperature": 0,
        "top_k": 1,
        "samplers": ["top_k"],
        "cache_prompt": False,
        "seed": 1234,
    }
    t = post("/completion", req)["timings"]
    acc = None
    if t.get("draft_n"):
        acc = t["draft_n_accepted"] / t["draft_n"]
    return {
        "engine": cfg,
        "n_prompt": n,
        "rep": rep,
        "rc": 0,
        "n_gen": t.get("predicted_n"),
        "prefill_tok_s": t.get("prompt_per_second"),
        "decode_tok_s": t.get("predicted_per_second"),
        "draft_accept": acc,
    }


def table(rows, lens, configs, new):
    def cell(cfg, n, key):
        rs = [r for r in rows if r["engine"] == cfg and r["n_prompt"] == n]
        v = [r[key] for r in rs if r.get("rc") == 0 and (r.get("n_gen") or 0) >= new and r.get(key)]
        drop = len(rs) - len(v)
        if not v:
            return f"- ({drop} dropped)" if drop else "-"
        c = f"{sum(v) / len(v):.1f}"
        if len(v) > 1:
            c += f" ({min(v):.1f}..{max(v):.1f})"
        return c + (f" [{drop} dropped]" if drop else "")

    lines = []
    for key, title in (("decode_tok_s", "Decode tok/s"), ("prefill_tok_s", "Prefill tok/s")):
        lines += [
            f"### {title}",
            "",
            "| engine | " + " | ".join(f"{n} ctx" for n in lens) + " |",
            "| :--- |" + " ---: |" * len(lens),
        ]
        for cfg in configs:
            lines.append(f"| {cfg} | " + " | ".join(cell(cfg, n, key) for n in lens) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, help="Plasm serve build (SERVE=1 PF=1) qwen4_kfd")
    ap.add_argument("--ll", required=True, help="directory with llama.cpp's llama-server")
    ap.add_argument("--models", default=os.environ.get("PLASM_MODEL_DIR", str(PORT / "models")))
    ap.add_argument("--out", default=str(PORT / "arch/gfx1151/build/bench"))
    ap.add_argument("--lens", default="128,1024,4096,16384")
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--configs", default="plasm,vk,vk-mtp,rocm,rocm-mtp")
    ap.add_argument(
        "--text",
        default=argparse.__file__,
        help="prompt text (default: this Python's argparse.py, which differs between Python versions)",
    )
    ap.add_argument("--warmup", type=int, default=1, help="untimed requests before each measured one (see Method)")
    ap.add_argument("--lock-wait", type=int, default=3600, help="seconds to wait for the GPU lock")
    ap.add_argument("--ll-args", default="", help="extra llama-server arguments, e.g. '-b 2048 -ub 512'")
    a = ap.parse_args()
    a.lens = [int(x) for x in a.lens.split(",")]
    configs = a.configs.split(",")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = str(pathlib.Path(a.models) / GGUF)

    lockf = os.environ.get("GPU_LOCK", "/tmp/qwen4-gpu.lock")
    lock = open(lockf, "a")  # noqa: SIM115
    t_lock = time.monotonic()
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() - t_lock > a.lock_wait:
                sys.exit(f"GPU lock {lockf} still held after {a.lock_wait} s")
            if int(time.monotonic() - t_lock) % 300 == 0:
                print(f"waiting for {lockf} ...", file=sys.stderr)
            time.sleep(1)
    dev = next((LLAMA[c][:2] for c in configs if c in LLAMA), [])  # tokenize on a device the run uses
    prompts = make_prompts(a, model, out, dev)
    rows = []
    with open(out / "results.jsonl", "a") as jl:
        for cfg in configs:
            srv = None
            if cfg != "plasm":
                srv = LlamaServer(
                    a.ll, model, max(a.lens) + a.new + 512, LLAMA[cfg] + a.ll_args.split(), out / f"{cfg}.server.log"
                )
            try:
                for n in a.lens:
                    for rep in range(a.reps):
                        r = run_plasm(a, n, out, rep) if cfg == "plasm" else run_llama(cfg, n, prompts[n], a, rep)
                        r["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                        rows.append(r)
                        jl.write(json.dumps(r) + "\n")
                        jl.flush()
                        print(json.dumps(r), flush=True)
            finally:
                if srv:
                    srv.close()
    md = table(rows, a.lens, configs, a.new)
    md = (
        f"Method: see the header of {pathlib.Path(__file__).name}; warmup {a.warmup} request(s) per point; "
        f"{a.reps} rep(s), mean (min..max); failed or early-stopped rows dropped.\n\n"
    ) + md
    (out / "results.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
