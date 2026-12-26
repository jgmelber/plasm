# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""dflash2_ids.py <engine> [<ids.json> ...] [--cli] [--df-b 4,6,8,12,16] [--new 200] [--long 3000] [--out DIR] -
check that the optional DFlash-2 drafter leaves the greedy ids unchanged. Every draft is verified by the main model,
so a request must give the ids of the default MTP=3 decode whatever PLASM_DF_B is; that holds only while a token's
verify step gives the same bits in the 4-token pass (MTP=3, PLASM_DF_B=4) and in the 8-token pass (the other
PLASM_DF_B), whichever row it lands in.
<engine>: a serve build (SERVE=1: requests on stdin), a continuous-batching build (SERVE_CB=1: one request at a
time) or, with --cli, the plain build (prompt text on the command line; the output text is compared).
One engine start for MTP=3 and one per PLASM_DF_B (with PLASM_DFLASH2=1). Each start runs the 8 chat prompts below,
one prompt of about --long ids built from them (a context beyond the dense attention range; 0 = none; not with
--cli) and the "prompt" of every <ids.json>. Prompts that do not fit the engine's context with --new are skipped.
A DFlash-2 start that does not report the drafter as enabled, or that ran no DFlash-2 step, fails: the drafter
files must be in $PLASM_MODEL_DIR/qwen4-dflash2/. A start that exits 3 (the known queue-start fault) is retried
twice. Holds /tmp/qwen4-gpu.lock for the whole check.
Prints one line per PLASM_DF_B (the prompts whose output differs and the first differing index) and
"DFLASH2 IDS PASS|FAIL". Exit 0 pass, 1 fail."""

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_client as sc

# The chat prompts of arch/gfx1201/engines/qwen4/test_parallel_cb.py: the text for --cli, its ids for the serve
# builds (Qwen4 chat template, reasoning off: HEAD + user ids + TAIL).
HEAD = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198]
TAIL = [248046, 198, 248045, 74455, 198, 248068, 248069]
PROMPTS = [
    ("Explain in two short sentences what a GPU is.", [814, 20139, 303, 1330, 2716, 22157, 1092, 264, 21966, 369, 13]),
    (
        "Write a concise Python function to compute the nth Fibonacci number iteratively.",
        [7734, 264, 61446, 12654, 709, 310, 12204, 279, 53277, 76938, 1324, 5199, 7638, 13],
    ),
    (
        "List five prime numbers greater than 20 and explain why 29 is prime.",
        [826, 4097, 9944, 4947, 6826, 1056, 220, 17, 15, 321, 10033, 3069, 220, 17, 24, 369, 9944, 13],
    ),
    (
        "Describe how a hash table resolves collisions using open addressing.",
        [72240, 1204, 264, 5010, 1898, 61161, 45776, 1608, 1724, 26153, 13],
    ),
    ("Compare TCP and UDP in three bullet points.", [26487, 25804, 321, 40986, 303, 2250, 16916, 3387, 13]),
    (
        "Explain what virtual memory paging is and why operating systems use it.",
        [814, 20139, 1092, 3972, 4779, 54395, 369, 321, 3069, 10042, 5757, 958, 424, 13],
    ),
    (
        "Write a SQL query to find the top 3 customers by total order amount.",
        [7734, 264, 7622, 3134, 310, 1423, 279, 1844, 220, 18, 6112, 539, 2702, 1906, 3202, 13],
    ),
    (
        "Summarize the difference between stack allocation and heap allocation in C.",
        [8917, 5437, 537, 279, 6463, 1881, 5436, 23014, 321, 16853, 23014, 303, 351, 13],
    ),
]
ENABLED = "[DFlash2] Enabled"


class Engine(sc.Engine):
    """serve_client.Engine that also drives a continuous-batching build (it prints "S:<slots>" before READY)."""

    def run(self, rid, ids, max_new, timeout=1800.0):
        """One request -> (ids, True when it ran DFlash-2 steps)."""
        if not any(line.startswith("S:") for line in self.lines):
            r = self.request(ids, max_new, timeout)
            return r["ids"], any("DFlash2 steps:" in s for s in r["stats"])
        # frame: u32 cmd = 1 (add), req_id, n_prompt, max_new, ids; reply: T:<req>:<tok>, F:<req>:<DFlash-2 steps>:..
        # or M:<req>:<MTP steps>:.., then D:<req>:<n> (hex fields)
        deadline = time.monotonic() + timeout
        self.p.stdin.write(struct.pack("<IIII", 1, rid, len(ids), max_new) + struct.pack("<%dI" % len(ids), *ids))
        self.p.stdin.flush()
        toks, df = [], False
        while True:
            f = self._line(deadline).split(":")
            if len(f) < 3 or f[0] not in ("T", "F", "D") or int(f[1], 16) != rid:
                continue
            if f[0] == "T":
                toks.append(int(f[2], 16))
            elif f[0] == "F":
                df = int(f[2], 16) > 0
            else:
                return toks, df


def run_serve(engine, env, prompts, new):
    """One engine start -> ({name: ids}, drafter enabled, some request ran DFlash-2 steps, engine exit status)."""
    for attempt in range(3):
        try:
            eng = Engine(engine, env=env)
            break
        except sc.EngineDied as e:
            if e.rc != 3 or attempt == 2:
                raise
    out, steps = {}, False
    try:
        enabled = any(ENABLED in line for line in eng.lines)
        for rid, (name, ids) in enumerate(prompts, 1):
            if eng.max_total and len(ids) + new > eng.max_total:
                continue
            out[name], df = eng.run(rid, ids, new)
            steps |= df
        return out, enabled, steps, eng.close()
    except BaseException:
        eng.kill()
        raise


def run_cli(engine, env, prompts, new):
    """The plain build, one start per prompt -> ({name: output text}, enabled, ran DFlash-2 steps, exit status)."""
    out, enabled, steps, rc = {}, True, False, 0
    for name, text in prompts:
        for _ in range(3):
            p = subprocess.run([engine, text, str(new)], env=env, capture_output=True, timeout=1800, check=False)
            if p.returncode != 3:
                break
        s = p.stdout.decode("utf-8", "replace")
        m = re.search(r"--- Output ---\n(.*?)\n--------------", s, re.DOTALL)
        if p.returncode != 0 or not m:
            raise RuntimeError("engine exit %d on %s: %s" % (p.returncode, name, s[-300:].strip()))
        out[name] = m.group(1)
        enabled &= ENABLED in s
        steps |= "DFlash2 steps:" in s
    return out, enabled, steps, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--df-b", default="4,6,8,12,16")
    ap.add_argument("--new", type=int, default=200)
    ap.add_argument("--long", type=int, default=3000)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cli:
        prompts = [("p%d" % i, text) for i, (text, _) in enumerate(PROMPTS)]
    else:
        prompts = [("p%d" % i, HEAD + ids + TAIL) for i, (_, ids) in enumerate(PROMPTS)]
        body = [t for _, ids in PROMPTS for t in ids]
        if a.long:
            prompts.append(("long", HEAD + body * max(1, a.long // len(body)) + TAIL))
        prompts += [(os.path.basename(f), sc.load_ids(f)) for f in a.ids]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PLASM_DF")}

    def run(env):
        """-> (outputs, drafter enabled, DFlash-2 steps ran, None or what went wrong)."""
        try:
            out, enabled, steps, rc = (run_cli if a.cli else run_serve)(a.engine, env, prompts, a.new)
        except (sc.Hang, sc.EngineDied, RuntimeError, subprocess.TimeoutExpired) as e:
            return {}, False, False, "%s: %s" % (type(e).__name__, e)
        return out, enabled, steps, None if rc == 0 else "engine exit %s" % rc

    ok, res = True, {}
    with sc.gpu_lock():
        ref, enabled, _, err = run(env)
        res["mtp"] = ref
        print("MTP=3: %d prompts, %s" % (len(ref), " ".join("%s=%d" % (k, len(v)) for k, v in ref.items())), flush=True)
        if err or enabled or not ref:
            print("MTP=3 run failed: %s" % (err or ("DFlash-2 is enabled" if enabled else "no prompt fits")))
            ok = False
        for b in [int(x) for x in a.df_b.split(",")] if ok else []:
            got, enabled, steps, err = run(dict(env, PLASM_DFLASH2="1", PLASM_DF_B=str(b)))
            res["df%d" % b] = got
            diff = []
            for name, want in ref.items():
                have = got.get(name, [])
                if have != want:
                    n = min(len(have), len(want))
                    diff.append("%s@%d" % (name, next((i for i in range(n) if have[i] != want[i]), n)))
            if not err and not (enabled and steps):
                err = "no DFlash-2 step ran" if enabled else "the drafter is not enabled: no files in qwen4-dflash2/?"
            same = not diff and not err
            ok &= same
            print(
                "PLASM_DF_B=%-2d %s: %d of %d prompts identical to MTP=3%s%s"
                % (
                    b,
                    "same" if same else "DIFF" if diff else "FAIL",
                    len(ref) - len(diff),
                    len(ref),
                    (", first difference at " + " ".join(diff)) if diff else "",
                    (" (%s)" % err) if err else "",
                ),
                flush=True,
            )
            if err and not enabled:
                break  # no drafter, or the engine failed: the other PLASM_DF_B would not tell more
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "dflash2_ids.json"), "w") as f:
            json.dump(res, f)
    print("DFLASH2 IDS %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
