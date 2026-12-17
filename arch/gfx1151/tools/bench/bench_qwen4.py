#!/usr/bin/env python3
"""arch/gfx1151/tools/bench/bench_qwen4.py - Qwen4-35B-A3B on Strix Halo: Plasm vs llama.cpp, same prompt ids.

  python3 -I bench_qwen4.py --engine <serve qwen4_kfd> --ll <llama.cpp bin dir> --models <dir> [--out DIR]
         [--lens 128,1024,4096,16384] [--new 256] [--configs plasm,vk,vk-mtp,rocm,rocm-mtp] [--reps 1]

Prompts are built as in arch/gfx1151/tests/p3/p3_ctx.sh: a chat turn around the first tokens of a text file
(default CPython's argparse.py), tokenized by llama.cpp's llama-server on the same GGUF, cut to exactly N ids.
Every engine gets the same ids and decodes greedily up to --new tokens.

  plasm      Plasm's serve build (SERVE=1 PF=1 MAX_SEQ >= N + new + 4; MTP=3 is built in), timed by
             arch/gfx1151/tests/ctx/timed_serve.py from the client side. A start that exits 3 (the known
             queue-start fault, arch/gfx1151/README.md) is retried.
  vk, rocm   llama-server -dev Vulkan0 / ROCm0, -fa on, no speculation.
  *-mtp      the same with --spec-type draft-mtp --spec-draft-n-max 3 (the GGUF's MTP head).
llama.cpp numbers are its own timings (prompt_per_second, predicted_per_second) after one warmup request.
The whole run holds /tmp/qwen4-gpu.lock. Output: DIR/results.jsonl and DIR/results.md.
"""
import argparse
import fcntl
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
    r = urllib.request.Request(f"http://127.0.0.1:{LL_PORT}{path}", data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


class LlamaServer:
    def __init__(self, ll, model, ctx, extra, log):
        self.log = open(log, "w")
        self.p = subprocess.Popen([str(pathlib.Path(ll) / "llama-server"), "-m", model, "-ngl", "99", "-fa", "on",
                                   "-c", str(ctx), "-np", "1", "--host", "127.0.0.1", "--port", str(LL_PORT)]
                                  + extra, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(900):
            if self.p.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={self.p.returncode}, see {log}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{LL_PORT}/health", timeout=2)
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError("llama-server did not become ready")

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.log.close()


def make_prompts(a, model, out):
    need = [n for n in a.lens if not (out / f"p{n}.ids.json").exists()]
    if need:
        srv = LlamaServer(a.ll, model, 4096, ["-dev", "Vulkan0"], out / "tokenize.server.log")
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
    return {n: json.loads((out / f"p{n}.ids.json").read_text())["prompt"] for n in a.lens}


def run_plasm(a, n, out, rep):
    res = out / f"plasm.p{n}.r{rep}.json"
    env = dict(os.environ, PLASM_MODEL_DIR=a.models)
    for attempt in range(1, 5):
        subprocess.run([sys.executable, "-I", str(TIMED), a.engine, str(out / f"p{n}.ids.json"), str(a.new),
                        str(res)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        r = json.loads(res.read_text()) if res.exists() else {"rc": -1}
        if r.get("rc") != 3:
            break
    stats = next((l for l in r.get("engine_lines", []) if "MTP steps" in l), "")
    tps = None
    if "Avg tok/step (x100):" in stats:
        tps = int(stats.rsplit(":", 1)[1]) / 100.0
    return {"engine": "plasm", "n_prompt": n, "rep": rep, "rc": r.get("rc"), "starts": attempt,
            "n_gen": len(r.get("plasm", [])), "load_s": r.get("load_s"), "prefill_tok_s": r.get("prefill_tok_s"),
            "decode_tok_s": r.get("decode_tok_s"), "tok_per_step": tps}


def run_llama(cfg, n, ids, a, rep):
    req = {"prompt": ids, "n_predict": a.new, "temperature": 0, "top_k": 1, "samplers": ["top_k"],
           "cache_prompt": False, "seed": 1234}
    t = post("/completion", req)["timings"]
    acc = None
    if t.get("draft_n"):
        acc = t["draft_n_accepted"] / t["draft_n"]
    return {"engine": cfg, "n_prompt": n, "rep": rep, "rc": 0, "n_gen": t.get("predicted_n"),
            "prefill_tok_s": t.get("prompt_per_second"), "decode_tok_s": t.get("predicted_per_second"),
            "draft_accept": acc}


def table(rows, lens, configs):
    def cell(cfg, n, key):
        v = [r[key] for r in rows if r["engine"] == cfg and r["n_prompt"] == n and r.get(key)]
        return f"{sum(v) / len(v):.1f}" if v else "-"
    lines = []
    for key, title in (("decode_tok_s", "Decode tok/s"), ("prefill_tok_s", "Prefill tok/s")):
        lines += [f"### {title}", "", "| engine | " + " | ".join(f"{n} ctx" for n in lens) + " |",
                  "| :--- |" + " ---: |" * len(lens)]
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
    ap.add_argument("--text", default=argparse.__file__)
    a = ap.parse_args()
    a.lens = [int(x) for x in a.lens.split(",")]
    configs = a.configs.split(",")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = str(pathlib.Path(a.models) / GGUF)

    lock = open("/tmp/qwen4-gpu.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    prompts = make_prompts(a, model, out)
    rows = []
    with open(out / "results.jsonl", "a") as jl:
        for cfg in configs:
            srv = None
            if cfg != "plasm":
                srv = LlamaServer(a.ll, model, max(a.lens) + a.new + 512, LLAMA[cfg], out / f"{cfg}.server.log")
                post("/completion", {"prompt": prompts[min(a.lens)], "n_predict": 16, "temperature": 0,
                                     "cache_prompt": False})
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
    md = table(rows, a.lens, configs)
    (out / "results.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
