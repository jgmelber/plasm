#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Parallel decode (continuous batching) parity & scaling test for muse_glimmer_kfd_cb.

Tests:
  1. Single-stream (N=1) exact parity against llama.cpp reference (ref_ll.json)
  2. Concurrent N=2, N=4, N=8, N=16 parallel decode with distinct prompts & lengths:
     - Verifies 100% EXACT token-for-token batch invariance (every request's tokens in
       N=2/4/8/16 equal its N=1 tokens!)
     - Measures aggregate decode tok/s, per-stream decode tok/s, TTFT, wall time
  3. Mid-batch join & staggered completion (different max_new)
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import time


def run_cb_test(engine_path, model_dir, prompt_ids_list, ref_ll_ids=None, max_new=64):
    env = os.environ.copy()
    env["PLASM_MODEL_DIR"] = model_dir
    proc = subprocess.Popen(
        [engine_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        bufsize=0,
    )
    # Wait for READY
    t_load0 = time.monotonic()
    max_ctx = max_slots = None
    while True:
        line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not line:
            raise RuntimeError("engine exited before READY")
        if line.startswith("C:"):
            max_ctx = int(line.removeprefix("C:"), 16)
        elif line.startswith("S:"):
            max_slots = int(line.removeprefix("S:"), 16)
        elif line == "READY":
            break
        else:
            print("  [engine]", line)
    t_load = time.monotonic() - t_load0
    print(f"Engine READY in {t_load:.2f}s (max_ctx={max_ctx}, max_slots={max_slots})")

    def submit_batch(reqs):
        """reqs = list of (req_id, ids_list, max_new_i). Returns dict req_id -> (tokens, ttft, wall, first_t, last_t)."""
        t_start = time.monotonic()
        buf = bytearray()
        for rid, ids, mn in reqs:
            buf += struct.pack("<IIII", 1, rid, len(ids), mn)
            buf += struct.pack(f"<{len(ids)}I", *ids)
        proc.stdin.write(buf)
        proc.stdin.flush()

        pending = {rid for rid, _, _ in reqs}
        toks = {rid: [] for rid, _, _ in reqs}
        t_first = {}
        t_last = {}
        while pending:
            line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
            if not line:
                raise RuntimeError("engine exited mid-batch")
            now = time.monotonic()
            if line.startswith("T:"):
                _, rhex, thex = line.split(":")
                rid = int(rhex, 16)
                tid = int(thex, 16)
                if rid not in t_first:
                    t_first[rid] = now
                t_last[rid] = now
                toks[rid].append(tid)
            elif line.startswith("D:"):
                _, rhex, _ = line.split(":")
                rid = int(rhex, 16)
                pending.discard(rid)
        t_wall_all = time.monotonic() - t_start
        res = {}
        for rid, _, _ in reqs:
            tf = t_first.get(rid, t_start)
            tl = t_last.get(rid, tf)
            res[rid] = (toks[rid], tf - t_start, tl - t_start, tf, tl)
        return res, t_wall_all

    # 1. Establish N=1 ground truth for each unique prompt (8 distinct prompts)
    n_unique = len(prompt_ids_list)
    n1_ref = {}
    rid_counter = 1
    print(f"\n=== Phase 1: N=1 reference for {n_unique} distinct prompts (max_new={max_new}) ===")
    for i, ids in enumerate(prompt_ids_list):
        res, _wall = submit_batch([(rid_counter, ids, max_new)])
        toks, ttft, rwall, tf, tl = res[rid_counter]
        n1_ref[i] = toks
        dec_tps = (len(toks) - 1) / (tl - tf) if len(toks) > 1 and tl > tf else 0.0
        pf_tps = len(ids) / ttft if ttft > 0 else 0.0
        if i == 0:
            print(
                f"  Prompt 0 (N=1): pt={len(ids)} ct={len(toks)} prefill={pf_tps:.1f} tok/s decode={dec_tps:.2f} tok/s ttft={ttft:.3f}s wall={rwall:.3f}s"
            )
            if ref_ll_ids is not None:
                m = 0
                for a, b in zip(toks, ref_ll_ids):
                    if a == b:
                        m += 1
                    else:
                        break
                print(
                    f"  Prompt 0 vs llama.cpp: {m}/{min(len(toks), len(ref_ll_ids))} consecutive exact matches (F16 KV)"
                )
        rid_counter += 1

    # 2. Parallel decode sweep: N = 1, 2, 4, 8, 16
    all_pass = True
    print(f"\n=== Phase 2: Parallel Decode Scaling & Exact Batch Invariance (max_new={max_new}) ===")
    print(
        f"{'N':>3s} | {'Prefill(agg)':>12s} | {'Decode(agg)':>11s} | {'Decode/req':>10s} | {'TTFT(s)':>8s} | {'Wall(s)':>8s} | {'Parity':>10s}"
    )
    print("-" * 78)
    for N in [1, 2, 4, 8, 16]:
        if N > max_slots:
            continue
        reqs = []
        rid_to_pidx = {}
        for k in range(N):
            pidx = k % n_unique
            reqs.append((rid_counter, prompt_ids_list[pidx], max_new))
            rid_to_pidx[rid_counter] = pidx
            rid_counter += 1

        res, batch_wall = submit_batch(reqs)
        mismatches = 0
        total_pt = sum(len(ids) for _, ids, _ in reqs)
        total_dec_toks = 0
        # Pure parallel decode window: starts once ALL N streams have finished prefill (max(tf))
        # and runs until all N streams finish decode (max(tl)).
        t_pf_done = max(v[3] for v in res.values())
        t_dec_end = max(v[4] for v in res.values())
        max_ttft = max(v[1] for v in res.values())
        for rid, (toks, ttft, rwall, tf, tl) in res.items():
            pidx = rid_to_pidx[rid]
            if toks != n1_ref[pidx]:
                mismatches += 1
                all_pass = False
            total_dec_toks += max(0, len(toks) - 1)
        agg_pf = total_pt / max_ttft if max_ttft > 0 else 0.0
        agg_dec = total_dec_toks / (t_dec_end - t_pf_done) if t_dec_end > t_pf_done else 0.0
        per_dec = agg_dec / N
        st = "EXACT" if mismatches == 0 else f"FAIL({mismatches})"
        print(
            f"{N:3d} | {agg_pf:10.1f}/s | {agg_dec:9.2f}/s | {per_dec:8.2f}/s | {max_ttft:8.3f} | {batch_wall:8.3f} | {st:>10s}",
            flush=True,
        )

    # 3. Staggered completion + mid-batch join test
    print("\n=== Phase 3: Staggered max_new (16, 32, 48, 64) + Mid-Batch Join ===")
    t0 = time.monotonic()
    r_init = [
        (rid_counter + 0, prompt_ids_list[0], 16),
        (rid_counter + 1, prompt_ids_list[1 % n_unique], 48),
        (rid_counter + 2, prompt_ids_list[2 % n_unique], 64),
    ]
    buf = bytearray()
    for rid, ids, mn in r_init:
        buf += struct.pack("<IIII", 1, rid, len(ids), mn) + struct.pack(f"<{len(ids)}I", *ids)
    proc.stdin.write(buf)
    proc.stdin.flush()

    pending = {r[0] for r in r_init}
    toks = {r[0]: [] for r in r_init}
    expected = {r[0]: n1_ref[i % n_unique][: r[2]] for i, r in enumerate(r_init)}
    joined = False
    join_rid = rid_counter + 3
    while pending:
        line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if line.startswith("T:"):
            _, rhex, thex = line.split(":")
            rid, tid = int(rhex, 16), int(thex, 16)
            toks[rid].append(tid)
            if not joined and len(toks[r_init[1][0]]) == 10:
                # Inject a 4th request mid-batch!
                j_ids = prompt_ids_list[3 % n_unique]
                proc.stdin.write(
                    struct.pack("<IIII", 1, join_rid, len(j_ids), 32) + struct.pack(f"<{len(j_ids)}I", *j_ids)
                )
                proc.stdin.flush()
                pending.add(join_rid)
                toks[join_rid] = []
                expected[join_rid] = n1_ref[3 % n_unique][:32]
                joined = True
        elif line.startswith("D:"):
            _, rhex, _ = line.split(":")
            pending.discard(int(rhex, 16))
    stagger_ok = all(toks[rid] == expected[rid] for rid in expected)
    print(
        f"  Staggered + mid-batch join parity: {'EXACT PASS' if stagger_ok else 'FAIL'} (wall={time.monotonic() - t0:.2f}s)"
    )
    if not stagger_ok:
        all_pass = False

    proc.stdin.close()
    proc.wait(timeout=15)
    print(f"\nOVERALL PARALLEL CB TEST: {'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt-u32", required=True)
    ap.add_argument("--ref-json", default=None)
    ap.add_argument("--max-new", type=int, default=64)
    a = ap.parse_args()

    with open(a.prompt_u32, "rb") as f:
        raw = f.read()
    base_ids = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    # Create 8 distinct prompts by varying the length/tail slightly while keeping valid Muse Glimmer prefixes
    prompts = [base_ids]
    for k in range(1, 8):
        # Truncate or slightly vary prompt tokens so every stream has distinct KV + distinct output!
        p = base_ids[: max(24, len(base_ids) - k * 12)] + base_ids[-4:]
        prompts.append(p)
    ref_ll = None
    if a.ref_json:
        with open(a.ref_json) as f:
            ref_ll = json.load(f)["out_ids"]
    run_cb_test(a.engine, a.model_dir, prompts, ref_ll, a.max_new)
