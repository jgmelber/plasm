# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""soak.py <engine> <ids.json> [--n 200] [--seed 1] [--probe ids.json] [--out DIR]
   soak.py <engine> --whole a.ids.json,b.ids.json,... [--new 512] [--n 200] [--out DIR]
Serve soak: ONE serve engine (SERVE=1 PF=1 build), --n sequential greedy requests, holding /tmp/qwen4-gpu.lock for
the whole run.

--whole (decode-heavy): the requests cycle through the given whole prompts, each with --new tokens (capped by the
context), so every prompt is repeated n / len(prompts) times: each repeat must give the first run's ids, and drift is
checked per prompt (decode tok/s, last quarter of the run vs the first quarter).
Default (prefill-heavy mix):
Requests (seeded): prompts are the first n_ids ids of ids.json (>= 16K ids, e.g. gates.sh's p3ctx/g16384.ids.json),
n_ids log-uniform in 8 .. 16384 and max_new log-uniform in 1 .. 512 (capped so prompt + max_new fits the engine's
context, its "C:" line); every 10th request repeats an earlier one; every 20th (from the first) is the probe
that measures drift: --probe's prompt (default: the first 1024 ids of ids.json), 128 new tokens. Prefixes of a chat
turn often end early at <|im_end|>, so give --probe a whole prompt that decodes all 128 (gates.sh: g1024).
Checks:
  hang       every request has a deadline (120 s + n_ids/100 s + max_new/5 s); a miss kills the engine, ends the run
  form       every reply: T: lines of 16 hex digits with ids < vocab, at most max_new of them, the engine's
             "Decoded tokens: N" equal to their count, then READY; the engine exits 0 on EOF at the end
  determinism  a repeated request gives the same ids as its first run (engine state carried across requests)
  drift      probe decode tok/s, mean of the last quarter of the run >= 0.95 x mean of the first quarter
  memory     engine anonymous RSS and GTT (drm-memory-gtt in fdinfo, when reported) after request 10 vs the largest value
             in the last quarter: growth <= 64 MiB
Output: DIR/soak.jsonl (one line per request), a summary line "SOAK PASS|FAIL ...". Exit 0 pass, 1 fail, 2 hang."""

import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_client as sc

GROW_KIB = 64 * 1024


def plan_whole(n, lens, new, max_total):
    return [
        {
            "kind": "whole",
            "src": i % len(lens),
            "n_ids": lens[i % len(lens)],
            "new": max(1, min(new, max_total - lens[i % len(lens)])),
        }
        for i in range(n)
    ]


def plan(n, seed, n_avail, n_probe, max_total):
    rng = random.Random(seed)
    reqs = []
    for i in range(n):
        if i % 20 == 0:
            reqs.append({"kind": "probe", "n_ids": n_probe, "new": 128})
        elif i % 10 == 9:
            src = rng.choice([j for j in range(i) if reqs[j]["kind"] == "mix"] or [0])
            reqs.append(dict(reqs[src], kind="repeat", of=src))
        else:
            n_ids = int(round(math.exp(rng.uniform(math.log(8), math.log(16384)))))  # noqa: RUF046
            new = int(round(math.exp(rng.uniform(0, math.log(512)))))  # noqa: RUF046
            n_ids = max(8, min(n_ids, n_avail, max_total - 1))
            new = max(1, min(new, max_total - n_ids))
            reqs.append({"kind": "mix", "n_ids": n_ids, "new": new})
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("ids", nargs="?")
    ap.add_argument("--whole", help="comma-separated whole-prompt ids files (decode-heavy mode)")
    ap.add_argument("--new", type=int, default=512)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--probe")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    whole = [sc.load_ids(f) for f in a.whole.split(",")] if a.whole else None
    if not whole and not a.ids:
        ap.error("give ids.json or --whole")
    ids = sc.load_ids(a.ids) if a.ids else []
    probe = sc.load_ids(a.probe) if a.probe else ids[:1024]
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "soak.jsonl"), "w")  # noqa: SIM115
    errs, rows, first = [], [], {}
    hang = False
    with sc.gpu_lock():
        e = None
        for attempt in range(3):  # the known queue-start fault (exit 3): retry the start
            try:
                e = sc.Engine(a.engine, load_timeout=900)
                break
            except sc.EngineDied as x:
                if x.rc != 3:
                    print("SOAK FAIL: engine start: %s" % x)
                    return 1
        if e is None:
            print("SOAK FAIL: three starts exited 3")
            return 1
        if whole:
            reqs = plan_whole(a.n, [len(w) for w in whole], a.new, e.max_total or 32764)
        else:
            reqs = plan(a.n, a.seed, len(ids), len(probe), e.max_total or 32764)
        t_run = time.monotonic()
        for i, q in enumerate(reqs):
            deadline = 120 + q["n_ids"] / 100.0 + q["new"] / 5.0
            try:
                prompt = (
                    whole[q["src"]] if q["kind"] == "whole" else probe if q["kind"] == "probe" else ids[: q["n_ids"]]
                )
                r = e.request(prompt, q["new"], timeout=deadline)
            except sc.Hang:
                errs.append(
                    "request %d (%d ids, %d new): no reply in %.0f s: HANG" % (i, q["n_ids"], q["new"], deadline)
                )
                e.kill()
                hang = True
                break
            except sc.EngineDied as x:
                errs.append("request %d: %s" % (i, x))
                break
            rss, gtt = e.mem()
            row = dict(
                q,
                i=i,
                n_tok=len(r["ids"]),
                ttft_s=r.get("ttft_s"),
                dec=r.get("decode_tok_s"),
                wall_s=r["wall_s"],
                rss_kib=rss,
                gtt_kib=gtt,
                stats=r["stats"],
            )
            dec_line = next((l for l in r["stats"] if "Decoded tokens:" in l), None)
            if r["bad"]:
                errs.append("request %d: malformed lines %s" % (i, r["bad"][:2]))
            if len(r["ids"]) > q["new"]:
                errs.append("request %d: %d tokens > max_new %d" % (i, len(r["ids"]), q["new"]))
            if dec_line is None:
                errs.append("request %d: no stats line" % i)
            elif int(dec_line.split("Decoded tokens:")[1].split()[0]) != len(r["ids"]):
                errs.append("request %d: stats %r vs %d T: lines" % (i, dec_line, len(r["ids"])))
            key = (q["kind"], q.get("src"), q["n_ids"], q["new"])
            if key in first and first[key] != r["ids"]:
                k = next(
                    (j for j in range(min(len(first[key]), len(r["ids"]))) if first[key][j] != r["ids"][j]),
                    min(len(first[key]), len(r["ids"])),
                )
                errs.append("request %d (%s of %s): ids differ from the first run at %d" % (i, q["kind"], key, k))
                row["determinism"] = "DIFF@%d" % k
            first.setdefault(key, r["ids"])
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(
                "%3d %-6s %5d ids %3d new -> %3d tok  ttft %6.2f s  dec %6.1f tok/s  rss %d MiB%s"
                % (
                    i,
                    q["kind"],
                    q["n_ids"],
                    q["new"],
                    len(r["ids"]),
                    r.get("ttft_s") or 0,
                    r.get("decode_tok_s") or 0,
                    (rss or 0) // 1024,
                    "" if gtt is None else "  gtt %d MiB" % (gtt // 1024),
                ),
                flush=True,
            )
        if not hang:
            try:
                rc = e.close()
                if rc != 0:
                    errs.append("engine exit status %d after EOF" % rc)
            except sc.Hang:
                errs.append("engine did not exit after EOF")
        run_s = time.monotonic() - t_run
    n = len(rows)
    quarter = max(1, n // 4)

    def drift_of(sel):
        sel = [r for r in sel if r["dec"]]
        f = [r["dec"] for r in sel if r["i"] < quarter] or [r["dec"] for r in sel[:1]]
        l = [r["dec"] for r in sel if r["i"] >= n - quarter] or [r["dec"] for r in sel[-1:]]
        return f, l, ((sum(l) / len(l)) / (sum(f) / len(f)) if f and l else float("nan"))

    if whole:  # per prompt; report the worst
        per = {k: drift_of([r for r in rows if r.get("src") == k]) for k in range(len(whole))}
        wk = min(per, key=lambda k: per[k][2] if per[k][2] == per[k][2] else 9)
        p_first, p_last, drift = per[wk]
        for k, (f, l, d) in sorted(per.items()):
            print(
                "  prompt %d (%d ids): decode first/last quarter %.1f / %.1f tok/s (x%.3f)"
                % (k, len(whole[k]), sum(f) / max(len(f), 1), sum(l) / max(len(l), 1), d)
            )
    else:
        p_first, p_last, drift = drift_of([r for r in rows if r["kind"] == "probe"])
    if p_first and p_last and drift < 0.95:
        errs.append("decode drift: last quarter / first quarter = %.3f" % drift)
    mem = ""
    if n > 10:
        base = rows[min(9, n - 1)]
        for k in ("rss_kib", "gtt_kib"):
            if base[k] is None:
                continue
            top = max(r[k] for r in rows[n - quarter :])
            mem += " %s %+d MiB" % (k[:3], (top - base[k]) // 1024)
            if top - base[k] > GROW_KIB:
                errs.append("%s grew %d MiB (after request 10: %d MiB)" % (k, (top - base[k]) // 1024, base[k] // 1024))
    reps = sum(1 for r in rows if r["kind"] == "repeat") if not whole else max(0, n - len(whole))
    ntok = sum(r["n_tok"] for r in rows)
    for x in errs[:20]:
        print("  " + x)
    print(
        "SOAK %s: %d/%d requests in %.0f s, %d decoded tokens, %d repeats%s, %s decode first/last quarter %.1f / %.1f "
        "tok/s (x%.3f), memory growth:%s"
        % (
            "FAIL" if errs else "PASS",
            n,
            a.n,
            run_s,
            ntok,
            reps,
            "" if not any("determinism" in r for r in rows) else " (DIFFERENT)",
            "worst-prompt" if whole else "probe",
            sum(p_first) / max(len(p_first), 1),
            sum(p_last) / max(len(p_last), 1),
            drift,
            mem or " n/a",
        )
    )
    return 2 if hang else (1 if errs else 0)


if __name__ == "__main__":
    sys.exit(main())
