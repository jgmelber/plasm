# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""idcheck.py <engine> <ref dir> [--lens 128,1024,4096,16384] [--new 256] [--out DIR] - greedy-id regression check of
a serve build (SERVE=1 PF=1) against reference ids: for each length N, a fresh engine start runs <ref dir>/pN.ids.json
({"prompt": [...]}) for --new tokens, and its ids must equal the "plasm" list of <ref dir>/plasm.pN.r0.json (the
bench_qwen4.py output of the reference build on the same prompts). A start that exits 3 (the known queue-start
fault) is retried twice. Holds /tmp/qwen4-gpu.lock for the whole check.
Prints one line per length (identical prefix, decode tok/s, major faults during the request) and
"IDCHECK PASS|FAIL". Exit 0 pass, 1 fail. Only valid when the change does not alter the arithmetic; otherwise report
the per-length identical prefix."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_client as sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("ref")
    ap.add_argument("--lens", default="128,1024,4096,16384")
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--out")
    a = ap.parse_args()
    ok, res = True, {}
    with sc.gpu_lock():
        for n in [int(x) for x in a.lens.split(",")]:
            want = json.load(open(os.path.join(a.ref, "plasm.p%d.r0.json" % n)))["plasm"][: a.new]  # noqa: SIM115
            for _ in range(3):
                r = sc.run_child(a.engine, os.path.join(a.ref, "p%d.ids.json" % n), a.new)
                if r["status"] != "exit3":
                    break
            got = r.get("ids", [])
            k = next((i for i in range(min(len(got), len(want))) if got[i] != want[i]), min(len(got), len(want)))
            same = r["status"] == "ok" and got == want
            ok &= same
            res[n] = dict(r, ref_len=len(want), prefix=k)
            print(
                "p%-5d %s: %s, identical prefix %d of %d, decode %.1f tok/s, majflt %s during the request%s"
                % (
                    n,
                    "same" if same else "DIFF",
                    r["status"],
                    k,
                    len(want),
                    r.get("dec") or 0,
                    r.get("majflt_req"),
                    "" if same or "err" not in r else "\n  " + r["err"].strip().replace("\n", " | "),
                ),
                flush=True,
            )
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "idcheck.json"), "w"))  # noqa: SIM115
    print(
        "IDCHECK %s: %s"
        % ("PASS" if ok else "FAIL", " ".join("p%d=%d/%d" % (n, r["prefix"], r["ref_len"]) for n, r in res.items()))
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
