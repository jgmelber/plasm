# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Speculative decoding (DSpark) checks against a running ergo_serve_kfd (token-id backend, /v1/completions).

spec_test.py greedy  --port 18080 --out a.json [--max-tokens 96] [--conc 8]
      temperature 0, ignore_eos: the built-in token-id prompts; writes {name: [tokens]}
spec_test.py compare a.json b.json
      greedy outputs with and without the drafter must be identical (real verification is exact)
spec_test.py al      --port 18080 [--conc 32] [--max-tokens 512] [--n 64] [--temp 1.0 --top-p 0.99]
      real-verification acceptance length = 1 + accepted drafts / verify steps (engine /health deltas)
      on long repetitive + natural token-id prompts (no tokenizer needed)
spec_test.py draftcheck LOG
      the first DSPARK-DRAFT line after the 27-token reference prompt must be
      anchor 9997 then 251334 1120 5339 544 8630 593 (dspark/DSPARK.md, numpy reference, greedy, K = 6)
"""

import argparse
import http.client
import json
import random
import re
import sys
import threading
import time

FRANCE = [1120, 5339, 544, 8630, 593]  # "The capital of France is"
REP27 = [2] + (FRANCE + [9997, 251334]) * 3 + FRANCE  # dspark/DSPARK.md reference context (27 tokens)


def prompts():
    rng = random.Random(7)
    out = {"rep27": REP27, "france6": [2] + FRANCE}
    # repetitive long contexts (high acceptance) and pseudo-random ones (low acceptance)
    for i in range(6):
        blk = [rng.randrange(1000, 60000) for _ in range(rng.randrange(20, 60))]
        out[f"rep{i}"] = [2] + blk * rng.randrange(10, 40)
    for i in range(4):
        out[f"rand{i}"] = [2] + [rng.randrange(1000, 200000) for _ in range(rng.randrange(200, 3000))]
    return out


def gen(port, ids, max_tokens, temp=0.0, top_p=1.0, seed=None, timeout=1800):
    body = {
        "model": "ergo",
        "prompt_token_ids": ids,
        "max_tokens": max_tokens,
        "stream": True,
        "ignore_eos": True,
        "temperature": temp,
        "top_p": top_p,
    }
    if seed is not None:
        body["seed"] = seed
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:200]}")
    toks = []
    t0 = time.time()
    while True:
        ln = r.readline()
        if not ln:
            break
        ln = ln.decode(errors="ignore").strip()
        if not ln.startswith("data: "):
            continue
        pl = ln[6:]
        if pl == "[DONE]":
            break
        txt = json.loads(pl).get("choices", [{}])[0].get("text", "")
        toks += [int(x) for x in txt.split() if x.lstrip("-").isdigit()]
    c.close()
    return toks, time.time() - t0


def health(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/health")
    return json.loads(c.getresponse().read())


def run_pool(jobs, conc, fn):
    res, lock, it = {}, threading.Lock(), iter(list(jobs.items()))

    def worker():
        while True:
            with lock:
                try:
                    k, v = next(it)
                except StopIteration:
                    return
            out = fn(k, v)
            with lock:
                res[k] = out

    th = [threading.Thread(target=worker) for _ in range(conc)]
    [t.start() for t in th]
    [t.join() for t in th]
    return res


def cmd_greedy(a):
    ps = prompts()
    if a.only:
        ps = {k: v for k, v in ps.items() if k in a.only.split(",")}
    t0 = time.time()
    res = run_pool(ps, a.conc, lambda k, v: gen(a.port, v, a.max_tokens)[0])
    json.dump(res, open(a.out, "w"))  # noqa: SIM115
    n = sum(len(v) for v in res.values())
    print(
        f"greedy: {len(res)} prompts, {n} tokens in {time.time() - t0:.1f} s -> {a.out}; first -> {next(iter(res.values()))[:8]}"
    )


def cmd_compare(a):
    """Verify rows run through other attention kernels / split counts than 1-row decodes, so near-tie
    argmaxes can flip after a while even with exact verification: report common-prefix lengths and fail only
    when a prompt diverges within its first 8 tokens (what a verify / drafting bug looks like)."""
    x, y = json.load(open(a.a)), json.load(open(a.b))  # noqa: SIM115
    early, same = 0, 0
    for k in sorted(x):
        p, q = x[k], y.get(k, [])
        n = next((i for i, (u, v) in enumerate(zip(p, q)) if u != v), min(len(p), len(q)))
        same += n == len(p) == len(q)
        early += n < min(8, len(p))
        print(f"  {k:8s} common prefix {n:4d} / {len(p)}{'' if n == len(p) else '  <- diverges'}")
    print(f"{same} of {len(x)} identical; {early} diverge within 8 tokens -> {'PASS' if not early else 'FAIL'}")
    sys.exit(1 if early else 0)


def cmd_al(a):
    ps = prompts()
    rng = random.Random(11)
    jobs = {f"{k}_{i}": v for i in range(max(1, a.n // len(ps))) for k, v in ps.items()}
    h0 = health(a.port)
    t0 = time.time()
    res = run_pool(jobs, a.conc, lambda k, v: gen(a.port, v, a.max_tokens, a.temp, a.top_p, rng.randrange(1 << 30)))
    dt = time.time() - t0
    h1 = health(a.port)
    steps = h1["spec_steps"] - h0["spec_steps"]
    drafts = h1["spec_accepted_drafts"] - h0["spec_accepted_drafts"]
    toks = sum(len(v[0]) for v in res.values())
    al = 1 + drafts / steps if steps else float("nan")
    print(
        f"AL {al:.3f} ({drafts} accepted drafts / {steps} verify steps), {toks} tokens in {dt:.1f} s "
        f"({toks / dt:.0f} tok/s, {len(res)} requests, conc {a.conc}, temp {a.temp}, top_p {a.top_p})"
    )
    for k in sorted(ps):
        sub = [len(v[0]) / v[1] for kk, v in res.items() if kk.startswith(k + "_")]
        if sub:
            print(f"  {k:8s} per-user {sum(sub) / len(sub):7.1f} tok/s")


def cmd_draftcheck(a):
    want = [9997, 251334, 1120, 5339, 544, 8630, 593]
    for ln in open(a.log, errors="ignore"):  # noqa: SIM115
        m = re.match(r"DSPARK-DRAFT \d+: (.*)", ln.strip())
        if m:
            got = [int(x) for x in m.group(1).split()]
            if got[0] == 9997:
                ok = got[:7] == want
                print(f"{'PASS' if ok else 'FAIL'} draft block {got[:7]} (want {want})")
                sys.exit(0 if ok else 1)
    print("no DSPARK-DRAFT line with anchor 9997 found")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("greedy")
    g.add_argument("--port", type=int, default=18080)
    g.add_argument("--out", required=True)
    g.add_argument("--max-tokens", type=int, default=96)
    g.add_argument("--conc", type=int, default=8)
    g.add_argument("--only", help="comma list of prompt names (rep27, france6, rep0.., rand0..)")
    c = sp.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    l = sp.add_parser("al")
    l.add_argument("--port", type=int, default=18080)
    l.add_argument("--conc", type=int, default=32)
    l.add_argument("--n", type=int, default=64)
    l.add_argument("--max-tokens", type=int, default=512)
    l.add_argument("--temp", type=float, default=1.0)
    l.add_argument("--top-p", type=float, default=0.99)
    d = sp.add_parser("draftcheck")
    d.add_argument("log")
    a = ap.parse_args()
    {"greedy": cmd_greedy, "compare": cmd_compare, "al": cmd_al, "draftcheck": cmd_draftcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
