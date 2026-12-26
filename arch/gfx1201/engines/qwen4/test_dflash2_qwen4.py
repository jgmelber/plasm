# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DFlash-2 against MTP=3 on the three Qwen4 engines of one build (qwen4_kfd, qwen4_kfd_serve, qwen4_kfd_cb).

GPU test. DFlash-2 is opt-in and exact: with it an engine must emit the tokens it emits without it. For every
engine given and every PLASM_DF_B asked for:

  1. the engine starts with --dflash2, says so, decodes every prompt with DFlash-2 and exits 0;
  2. its tokens (the CLI: its text) equal those of the same engine without DFlash-2;
  3. SERVE_CB drafts from the drafter state SERVE_STDIN has: per prompt the two take the same DFlash-2 steps
     and accept the same drafts, up to the one step SERVE_CB leaves to its batch pass at the end of a request
     (PLASM_DF_B up to 8). It fails when the SERVE_CB prefill does not put the prompt into the drafter's KV ring;
  4. SERVE_CB with DFlash-2 loaded: a batch, and a solo request after it, equal their solo MTP=3 tokens.

Run it on a PF=0 build (dense attention, 2044 tokens) as well as on the default one:

  make PF=0 BUILD=build_pf0 all cb serve
  python3 test_dflash2_qwen4.py --cli build_pf0/qwen4_kfd --serve build_pf0/qwen4_kfd_serve \\
      --cb build_pf0/qwen4_kfd_cb --model-dir <dir> --gguf <shard 1> --udata <unicode-data.cpp>

The drafter files are taken from <model-dir>/qwen4-dflash2/ unless --dflash2-dir names another directory.
"""

import argparse
import collections
import os
import select
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOKDIR = os.path.abspath(os.path.join(HERE, "..", "..", "tests", "tok"))
SYSTEM_OFF = "Reasoning effort is set to off."
DF_ON = "[DFlash2] Enabled"
# the loader's code for weights that do not fit: the engine that ran before has exited, its VRAM is not free yet
VRAM_BUSY = "dead0004"
PROMPTS = [
    "Explain in two short sentences what a GPU is.",
    "Write a concise Python function to compute the nth Fibonacci number iteratively.",
    "List five prime numbers greater than 20 and explain why 29 is prime.",
    "Describe how a hash table resolves collisions using open addressing.",
]
# a prompt of a few hundred tokens: what the drafter knows of the prompt shows in what it gets accepted
LONG_NOTE = (
    "Section {n}: a ring buffer of {n}4 slots keeps the newest samples of sensor {n}; the writer advances the head, "
    "the reader follows the tail, and a full ring drops the oldest sample before it stores the next one."
)
LONG_PROMPT = (
    "Read the notes and summarize them in three short bullet points.\n\n"
    + "\n".join(LONG_NOTE.format(n=n) for n in range(1, 13))
    + "\n\nKeep every bullet under twenty words."
)


class EngineError(RuntimeError):
    pass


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


def engine_env(model_dir, df_b=None):
    env = {k: v for k, v in os.environ.items() if k not in ("PLASM_DFLASH2", "PLASM_DF_B")}
    env["PLASM_MODEL_DIR"] = model_dir
    if df_b:
        env["PLASM_DF_B"] = str(df_b)
    return env


def when_vram_is_free(start):
    """start() again while the engine cannot load its weights because the one before it still holds the VRAM."""
    for attempt in range(6):
        try:
            return start()
        except EngineError as e:
            if VRAM_BUSY not in str(e).lower() or attempt == 5:
                raise
            time.sleep(3)
    return None


class Engine:
    """A SERVE_STDIN or SERVE_CB engine. Every read has a deadline: a stalled engine fails the test."""

    def __init__(self, path, args, env, timeout):
        self.timeout = timeout
        self.proc = subprocess.Popen(
            [path, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, bufsize=0
        )
        self.buf = b""
        self.seen = collections.deque(maxlen=3)
        self.df_on = False
        self.df_multi = False
        self.max_slots = 1
        while True:
            line = self.readline()
            if line.startswith(DF_ON):
                self.df_on = True
                self.df_multi = "batched per-slot rings" in line
            elif line.startswith("S:"):
                self.max_slots = int(line.removeprefix("S:"), 16)
            elif line == "READY":
                break

    def readline(self):
        deadline = time.monotonic() + self.timeout
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.proc.stdout], [], [], left)[0]:
                self.proc.kill()
                raise EngineError(f"no output for {self.timeout} s")
            chunk = os.read(self.proc.stdout.fileno(), 65536)
            if not chunk:
                tail = " | ".join([*self.seen, self.buf.decode("utf-8", "replace").strip()])
                raise EngineError(f"engine exited rc={self.proc.wait()}: {tail}")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("T:"):
            self.seen.append(line)
        return line

    def serve_request(self, ids, max_new):
        """SERVE_STDIN: -> (tokens, DFlash-2 steps, accepted drafts); steps is 0 for an MTP=3 request."""
        self.proc.stdin.write(struct.pack("<II", len(ids), max_new) + struct.pack(f"<{len(ids)}I", *ids))
        self.proc.stdin.flush()
        toks, steps, accepts = [], 0, 0
        while True:
            line = self.readline()
            if line == "READY":
                return toks, steps, accepts
            if line.startswith("T:"):
                toks.append(int(line.removeprefix("T:"), 16))
            elif "DFlash2 steps:" in line:
                words = line.split()
                steps = int(words[words.index("steps:") + 1])
                accepts = int(words[words.index("accepts:") + 1])

    def cb_requests(self, reqs):
        """SERVE_CB: reqs = [(rid, ids, max_new)] sent together -> {rid: (tokens, DFlash-2 steps, accepted drafts)}."""
        frames = b""
        for rid, ids, max_new in reqs:
            frames += struct.pack("<IIII", 1, rid, len(ids), max_new) + struct.pack(f"<{len(ids)}I", *ids)
        self.proc.stdin.write(frames)
        self.proc.stdin.flush()
        out = {rid: [[], 0, 0] for rid, _, _ in reqs}
        pending = set(out)
        while pending:
            parts = self.readline().split(":")
            if parts[0] == "T" and len(parts) == 3:
                out[int(parts[1], 16)][0].append(int(parts[2], 16))
            elif parts[0] == "F" and len(parts) == 5:
                out[int(parts[1], 16)][1:] = [int(parts[2], 16), int(parts[3], 16)]
            elif parts[0] == "D" and len(parts) == 3:
                pending.discard(int(parts[1], 16))
        return {rid: tuple(v) for rid, v in out.items()}

    def close(self):
        self.proc.stdin.close()
        try:
            return self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            raise EngineError("engine did not exit at the end of its input") from None


def run_cli(path, args, prompt, max_new, env, timeout):
    """-> (text, the engine said DFlash-2 is on, DFlash-2 steps)"""
    try:
        r = subprocess.run(
            [path, *args, prompt, str(max_new)], env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        raise EngineError(f"no exit within {timeout} s") from None
    out = r.stdout
    if r.returncode != 0 or "--- Output ---\n" not in out or "\n--------------\n" not in out:
        raise EngineError(f"rc={r.returncode}: {out.strip()[-160:]}")
    text, stats = out.split("--- Output ---\n", 1)[1].split("\n--------------\n", 1)
    words = stats.split()
    steps = int(words[words.index("DFlash2") + 2]) if "DFlash2 steps:" in stats else 0
    return text, DF_ON in out, steps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", default="", help="path to qwen4_kfd")
    ap.add_argument("--serve", default="", help="path to qwen4_kfd_serve")
    ap.add_argument("--cb", default="", help="path to qwen4_kfd_cb")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--dflash2-dir", default="", help="directory of the drafter files (default: in --model-dir)")
    ap.add_argument("--gguf", default="", help="shard 1 GGUF for tokref tokenization (with --serve or --cb)")
    ap.add_argument("--udata", default="", help="unicode-data.cpp for tokref tokenization")
    ap.add_argument("--df-b", default="6,4", help="PLASM_DF_B values to run, comma separated (default 6,4)")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds an engine may stay silent")
    a = ap.parse_args()
    if not (a.cli or a.serve or a.cb):
        ap.error("give at least one of --cli, --serve, --cb")
    blocks = [int(b) for b in a.df_b.split(",")]
    df_on_args = ["--dflash2", a.dflash2_dir] if a.dflash2_dir else ["--dflash2"]

    prompt_ids = []
    if a.serve or a.cb:
        if not (a.gguf and a.udata):
            ap.error("--serve and --cb need --gguf and --udata")
        sys.path.insert(0, TOKDIR)
        import tokref

        ref = tokref.Ref(a.gguf, a.udata)
        prompt_ids = [ref.tokenize(render_qwen4_chat(p).encode("utf-8")) for p in [*PROMPTS, LONG_PROMPT]]
        print(f"prompts: {[len(ids) for ids in prompt_ids]} tokens, max_new={a.max_new}", flush=True)

    failures = []

    def check(name, ok, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
        if not ok:
            failures.append(name)

    def case(name, fn):
        """One engine per case: an engine that dies fails its case, and the next case starts a new one."""
        try:
            return when_vram_is_free(fn)
        except EngineError as e:
            check(name, False, f"engine failure: {e}")
            return None

    # ---- CLI: text with DFlash-2 == text without
    if a.cli:
        print("=== qwen4_kfd (CLI) ===", flush=True)

        def cli(args, df_b=None):
            return run_cli(a.cli, args, PROMPTS[0], a.max_new, engine_env(a.model_dir, df_b), a.timeout)

        off = case("cli.off", lambda: cli([]))
        if off:
            check("cli.off", not off[1] and off[2] == 0, f"MTP=3 by default, {len(off[0])} characters")
        for b in blocks:
            name = f"cli.dflash2.DF_B={b}"
            on = case(name, lambda b=b: cli(df_on_args, b))
            if on and off:
                ok = on[1] and on[2] > 0 and on[0] == off[0]
                check(name, ok, f"enabled={on[1]} DFlash-2 steps={on[2]} text equal={on[0] == off[0]}")

    # ---- SERVE_STDIN and SERVE_CB: tokens with DFlash-2 == tokens without
    def serve_all(path, args, df_b, cb):
        """-> (DFlash-2 on, [(tokens, DFlash-2 steps, accepted drafts)] per prompt, exit status)"""
        e = Engine(path, args, engine_env(a.model_dir, df_b), a.timeout)
        if cb:
            res = [e.cb_requests([(i + 1, ids, a.max_new)])[i + 1] for i, ids in enumerate(prompt_ids)]
        else:
            res = [e.serve_request(ids, a.max_new) for ids in prompt_ids]
        return e.df_on, res, e.close()

    stats = {}  # (engine, B) -> [(steps, accepts)] per prompt
    cb_solo = None
    for kind, path in (("serve", a.serve), ("cb", a.cb)):
        if not path:
            continue
        print(f"=== {os.path.basename(path)} ===", flush=True)
        off = case(f"{kind}.off", lambda path=path, kind=kind: serve_all(path, [], None, kind == "cb"))
        if not off:
            continue
        ok = not off[0] and off[2] == 0 and all(r[1] == 0 for r in off[1])
        check(f"{kind}.off", ok, f"MTP=3 by default, {[len(r[0]) for r in off[1]]} tokens, rc={off[2]}")
        if kind == "cb":
            cb_solo = [r[0] for r in off[1]]
        for b in blocks:
            name = f"{kind}.dflash2.DF_B={b}"
            on = case(name, lambda path=path, kind=kind, b=b: serve_all(path, df_on_args, b, kind == "cb"))
            if not on:
                continue
            equal = [r[0] == o[0] for r, o in zip(on[1], off[1])]
            stats[kind, b] = [(r[1], r[2]) for r in on[1]]
            ok = on[0] and all(equal) and all(r[1] > 0 for r in on[1]) and on[2] == 0
            detail = f"enabled={on[0]} tokens equal={equal} (steps, accepts)={stats[kind, b]} rc={on[2]}"
            check(name, ok, detail if on[0] else detail + " (are the drafter files there? --dflash2-dir)")

    # ---- SERVE_CB drafts from the drafter state SERVE_STDIN has
    for b in blocks:
        if b <= 8 and ("serve", b) in stats and ("cb", b) in stats:
            pairs = list(zip(stats["serve", b], stats["cb", b]))
            near = [0 <= s[0] - c[0] <= 1 and abs(s[1] - c[1]) <= b - 1 for s, c in pairs]
            detail = f"steps and accepts per prompt as SERVE_STDIN (SERVE_CB may leave the last step out): {near}"
            check(f"cb.drafts_as_serve.DF_B={b}", all(near), detail)

    # ---- SERVE_CB with DFlash-2 loaded: a batch, then a solo request again
    if a.cb and cb_solo:

        def batch():
            e = Engine(a.cb, df_on_args, engine_env(a.model_dir, blocks[0]), a.timeout)
            n = min(4, e.max_slots, len(PROMPTS))
            if n >= 2:
                # On turn eight the long prompt starts in slot zero. The short one runs
                # before the long one resumes alone; per-slot rings stay isolated while a
                # single shared ring must invalidate DFlash-2 on the interrupted prompt.
                for _ in range(7):
                    e.cb_requests([(1, prompt_ids[0][:1], 1)])
                mixed = e.cb_requests([(1, prompt_ids[-1], a.max_new), (2, prompt_ids[0], 1)])
                tokens, steps, _ = mixed[1]
                equal = tokens == cb_solo[-1] and mixed[2][0] == cb_solo[0][:1]
                steps_ok = steps > 0 if e.df_multi else steps == 0
                check(
                    "cb.interrupted_prefill",
                    equal and steps_ok,
                    f"tokens equal={equal}, DFlash-2 steps={steps}, multi={e.df_multi}",
                )
            first = e.cb_requests([(1, prompt_ids[0], a.max_new)])[1]
            together = e.cb_requests([(10 + i, prompt_ids[i], a.max_new) for i in range(n)])
            again = e.cb_requests([(20, prompt_ids[1], a.max_new)])[20]
            return n, e.df_multi, first, together, again, e.close()

        got = case("cb.batch", batch)
        if got:
            n, df_multi, first, together, again, rc = got
            equal = [together[10 + i][0] == cb_solo[i] for i in range(n)]
            batch_steps = [together[10 + i][1] for i in range(n)]
            batch_df_ok = (not df_multi) or all(s > 0 for s in batch_steps)
            ok = (
                first[0] == cb_solo[0]
                and first[1] > 0
                and all(equal)
                and batch_df_ok
                and again[0] == cb_solo[1]
                and again[1] > 0
            )
            detail = (
                f"solo equal={first[0] == cb_solo[0]} (DFlash-2 steps={first[1]}), {n} together equal={equal} "
                f"(steps={batch_steps}, multi={df_multi}), "
                f"solo after the batch equal={again[0] == cb_solo[1]} (DFlash-2 steps={again[1]}), rc={rc}"
            )
            check("cb.batch", ok and rc == 0, detail)

    print(f"\nOVERALL QWEN4 DFLASH-2 TEST: {'PASS' if not failures else 'FAIL: ' + ', '.join(failures)}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
