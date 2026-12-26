#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root.

"""Parallel decode (continuous batching) parity & scaling test for Qwen4-35B-A3B (qwen4_kfd_cb).

Tests:
  1. Single-stream (N=1, solo MTP=3) ground truth for 8 distinct Qwen4 chat prompts
  2. Concurrent N=1, 2, 4, 8 (up to max_slots) parallel decode:
     - Verifies 100% EXACT token-for-token batch invariance (every request's tokens in
       N=2/4/8 equal its N=1 solo-MTP tokens!)
     - Measures Prefill tok/s, Decode tok/s (aggregate & per-req), TTFT, Wall time, Peak memory (GiB)
  3. Staggered completion (max_new = 16, 48, 64) + mid-batch join (4th request injected mid-decode)
  4. Solo-MTP -> mid-batch join -> parallel CB transition (1 request starts solo MTP=3, a 2nd joins mid-decode!)
  5. Mixed context lengths across the 512-position boundary (needs 3 slots):
     - streams that stay at or below 512 positions decode next to a stream past 512
     - streams pass position 512 while they decode in one batch
     Every stream must still equal its N=1 solo-MTP tokens.
"""

import argparse
import glob
import os
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOKDIR = os.path.abspath(os.path.join(HERE, "..", "..", "tests", "tok"))
SYSTEM_OFF = "Reasoning effort is set to off."
# Phase 5. A decode row at pos + 1 <= SHORT_CELLS takes the dense short-context attention kernel, any other row
# split-K (QSA_SHORT_CELLS in qwen4_ctx.inc). The two round differently, so a stream equals its solo run only if
# the kernel of a row depends on that row's position alone, not on the other streams of the pass.
SHORT_CELLS = 512
MIXED_NEW = 200  # tokens per stream of the short-next-to-long batch: the short streams stay below SHORT_CELLS
CROSS_NEW = 600  # tokens per stream of the crossing batch: every stream ends past SHORT_CELLS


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
                v = int(f.read().strip())
            vram = max(vram, v)
        except OSError:
            pass
    for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used")):
        try:
            with open(p) as f:
                v = int(f.read().strip())
            gtt = max(gtt, v)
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


def run_cb_test(engine_path, model_dir, prompt_ids_list, max_new=64, boundary=None):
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

    t_load0 = time.monotonic()
    max_ctx = max_slots = None
    while True:
        line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not line:
            raise RuntimeError(f"engine exited before READY (rc={proc.poll()})")
        if line.startswith("C:"):
            max_ctx = int(line.removeprefix("C:"), 16)
        elif line.startswith("S:"):
            max_slots = int(line.removeprefix("S:"), 16)
        elif line == "READY":
            break
        else:
            print("  [engine]", line, flush=True)
    t_load = time.monotonic() - t_load0
    vram0, gtt0, rss0 = read_gpu_mem_gib(proc.pid)
    print(
        f"Engine READY in {t_load:.2f}s (max_ctx={max_ctx}, max_slots={max_slots}, "
        f"VRAM={vram0:.2f} GiB, GTT={gtt0:.2f} GiB, RSS={rss0:.2f} GiB)",
        flush=True,
    )

    peak_vram, peak_gtt, peak_rss = vram0, gtt0, rss0

    def sample_mem():
        nonlocal peak_vram, peak_gtt, peak_rss
        v, g, r = read_gpu_mem_gib(proc.pid)
        peak_vram = max(peak_vram, v)
        peak_gtt = max(peak_gtt, g)
        peak_rss = max(peak_rss, r)

    def submit_batch(reqs):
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
        step_cnt = 0
        while pending:
            line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
            if not line:
                raise RuntimeError(f"engine exited mid-batch (rc={proc.poll()})")
            now = time.monotonic()
            if line.startswith("T:"):
                _, rhex, thex = line.split(":")
                rid = int(rhex, 16)
                tid = int(thex, 16)
                if rid not in t_first:
                    t_first[rid] = now
                t_last[rid] = now
                toks[rid].append(tid)
                step_cnt += 1
                if (step_cnt & 31) == 0:
                    sample_mem()
            elif line.startswith("D:"):
                _, rhex, _ = line.split(":")
                rid = int(rhex, 16)
                pending.discard(rid)
            elif "FAIL" in line:
                raise RuntimeError(f"engine FAIL: {line}")
        sample_mem()
        t_wall_all = time.monotonic() - t_start
        res = {}
        for rid, _, _ in reqs:
            tf = t_first.get(rid, t_start)
            tl = t_last.get(rid, tf)
            res[rid] = (toks[rid], tf - t_start, tl - t_start, tf, tl)
        return res, t_wall_all

    # 1. Establish N=1 solo-MTP ground truth for all unique prompts
    n_unique = len(prompt_ids_list)
    n1_ref = {}
    rid_counter = 1
    print(f"\n=== Phase 1: N=1 solo-MTP reference for {n_unique} distinct prompts (max_new={max_new}) ===", flush=True)
    for i, ids in enumerate(prompt_ids_list):
        res, _ = submit_batch([(rid_counter, ids, max_new)])
        toks, ttft, rwall, tf, tl = res[rid_counter]
        n1_ref[i] = toks
        dec_tps = (len(toks) - 1) / (tl - tf) if len(toks) > 1 and tl > tf else 0.0
        pf_tps = len(ids) / ttft if ttft > 0 else 0.0
        print(
            f"  Prompt {i} (N=1): pt={len(ids):4d} ct={len(toks):3d} prefill={pf_tps:7.1f} tok/s "
            f"decode={dec_tps:6.2f} tok/s ttft={ttft:.3f}s wall={rwall:.3f}s",
            flush=True,
        )
        rid_counter += 1

    # 2. Parallel decode scaling & exact batch invariance
    all_pass = True
    print(f"\n=== Phase 2: Parallel Decode Scaling & Exact Batch Invariance (max_new={max_new}) ===", flush=True)
    print(
        f"{'N':>3s} | {'Prefill tok/s':>13s} | {'Decode tok/s':>12s} | {'Decode/req':>10s} | "
        f"{'TTFT (s)':>8s} | {'Wall (s)':>8s} | {'Peak Mem(GiB)':>13s} | {'Parity':>8s}",
        flush=True,
    )
    print("-" * 92, flush=True)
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
        t_pf_done = max(v[3] for v in res.values())
        t_dec_end = max(v[4] for v in res.values())
        max_ttft = max(v[1] for v in res.values())
        for rid, (toks, ttft, rwall, tf, tl) in res.items():
            pidx = rid_to_pidx[rid]
            if toks != n1_ref[pidx]:
                mismatches += 1
                all_pass = False
                for pos_i, (a, b) in enumerate(zip(toks, n1_ref[pidx])):
                    if a != b:
                        print(f"    MISMATCH N={N} pidx={pidx} at out[{pos_i}]: got={a} ref={b}", flush=True)
                        break
                else:
                    print(f"    MISMATCH N={N} pidx={pidx} len={len(toks)} ref_len={len(n1_ref[pidx])}", flush=True)
            total_dec_toks += max(0, len(toks) - 1)
        agg_pf = total_pt / max_ttft if max_ttft > 0 else 0.0
        agg_dec = total_dec_toks / (t_dec_end - t_pf_done) if t_dec_end > t_pf_done else 0.0
        per_dec = agg_dec / N
        v, g, _r = read_gpu_mem_gib(proc.pid)
        st = "EXACT" if mismatches == 0 else f"FAIL({mismatches})"
        print(
            f"{N:3d} | {agg_pf:13.1f} | {agg_dec:12.2f} | {per_dec:10.2f} | "
            f"{max_ttft:8.3f} | {batch_wall:8.3f} | {v + g:6.2f}({v:.1f}V+{g:.1f}G) | {st:>8s}",
            flush=True,
        )

    # 3. Staggered max_new + mid-batch join
    print("\n=== Phase 3: Staggered max_new (16, 48, 64) + Mid-Batch Join ===", flush=True)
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
    rid_counter += 4
    while pending:
        line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not line:
            raise RuntimeError("engine exited during Phase 3")
        if line.startswith("T:"):
            _, rhex, thex = line.split(":")
            rid, tid = int(rhex, 16), int(thex, 16)
            toks[rid].append(tid)
            if not joined and len(toks[r_init[1][0]]) == 10:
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
        f"  Staggered + mid-batch join parity: {'EXACT PASS' if stagger_ok else 'FAIL'} (wall={time.monotonic() - t0:.2f}s)",
        flush=True,
    )
    if not stagger_ok:
        all_pass = False

    # 4. Solo-MTP -> mid-stream 2nd request join (tests g_state MTP ring -> home_state_va copy!)
    print("\n=== Phase 4: Solo MTP=3 -> Mid-Stream Join -> Parallel CB Transition ===", flush=True)
    t0 = time.monotonic()
    r_solo = rid_counter
    r_join2 = rid_counter + 1
    rid_counter += 2
    ids0 = prompt_ids_list[0]
    proc.stdin.write(struct.pack("<IIII", 1, r_solo, len(ids0), 48) + struct.pack(f"<{len(ids0)}I", *ids0))
    proc.stdin.flush()
    pending = {r_solo}
    toks = {r_solo: []}
    expected = {r_solo: n1_ref[0][:48]}
    joined2 = False
    while pending:
        line = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not line:
            raise RuntimeError("engine exited during Phase 4")
        if line.startswith("T:"):
            _, rhex, thex = line.split(":")
            rid, tid = int(rhex, 16), int(thex, 16)
            toks[rid].append(tid)
            if not joined2 and len(toks[r_solo]) >= 12:
                ids1 = prompt_ids_list[4 % n_unique]
                proc.stdin.write(struct.pack("<IIII", 1, r_join2, len(ids1), 32) + struct.pack(f"<{len(ids1)}I", *ids1))
                proc.stdin.flush()
                pending.add(r_join2)
                toks[r_join2] = []
                expected[r_join2] = n1_ref[4 % n_unique][:32]
                joined2 = True
        elif line.startswith("D:"):
            _, rhex, _ = line.split(":")
            pending.discard(int(rhex, 16))
    solo_join_ok = all(toks[rid] == expected[rid] for rid in expected)
    print(
        f"  Solo-MTP -> mid-stream join parity: {'EXACT PASS' if solo_join_ok else 'FAIL'} (wall={time.monotonic() - t0:.2f}s)",
        flush=True,
    )
    if not solo_join_ok:
        all_pass = False

    # 5. Mixed context lengths across the 512-position boundary
    if boundary is not None:
        print("\n=== Phase 5: Mixed Context Lengths Across the 512-Position Boundary ===", flush=True)
    if boundary is not None and max_slots < 3:
        # 2 active slots normally decode with per-slot MTP steps: a 3rd stream makes every pass a fused one
        print("  SKIPPED: needs 3 slots", flush=True)
    elif boundary is not None:
        short_ids, long_ids = boundary

        def solo_ref(ids, mn):
            nonlocal rid_counter
            res, _ = submit_batch([(rid_counter, ids, mn)])
            rid_counter += 1
            return res[rid_counter - 1][0]

        def mixed_batch(label, streams):
            """streams: [(prompt ids, max_new, solo reference)] submitted together, each compared with its reference."""
            nonlocal rid_counter, all_pass
            t0 = time.monotonic()
            reqs = [(rid_counter + k, ids, mn) for k, (ids, mn, _) in enumerate(streams)]
            rid_counter += len(reqs)
            res, _ = submit_batch(reqs)
            ok = True
            for (rid, ids, _), (_, _, want) in zip(reqs, streams):
                got = res[rid][0]
                if got == want:
                    continue
                ok = False
                for pos_i, (x, y) in enumerate(zip(got, want)):
                    if x != y:
                        print(f"    MISMATCH pt={len(ids)} at out[{pos_i}]: got={x} ref={y}", flush=True)
                        break
                else:
                    print(f"    MISMATCH pt={len(ids)} len={len(got)} ref_len={len(want)}", flush=True)
            print(f"  {label}: {'EXACT PASS' if ok else 'FAIL'} (wall={time.monotonic() - t0:.2f}s)", flush=True)
            if not ok:
                all_pass = False

        # The crossing references are the solo runs of the short prompts; their first MIXED_NEW tokens are the
        # references of the short-next-to-long batch.
        cross_ref = [solo_ref(ids, CROSS_NEW) for ids in short_ids]
        long_ref = solo_ref(long_ids, MIXED_NEW)
        # A stream that stops early would leave the batch before it tests anything
        setup_ok = len(long_ref) == MIXED_NEW and all(len(r) == CROSS_NEW for r in cross_ref)
        if not setup_ok:
            print(
                f"  FAIL: a solo stream stopped early (long {len(long_ref)}/{MIXED_NEW}, "
                f"short {[len(r) for r in cross_ref]}/{CROSS_NEW})",
                flush=True,
            )
            all_pass = False
        else:
            mixed_batch(
                f"2 streams at <= {SHORT_CELLS} positions next to a {len(long_ids)}-token prompt",
                [(ids, MIXED_NEW, ref[:MIXED_NEW]) for ids, ref in zip(short_ids[:2], cross_ref)]
                + [(long_ids, MIXED_NEW, long_ref)],
            )
            mixed_batch(
                f"3 streams passing position {SHORT_CELLS} mid-decode",
                [(ids, CROSS_NEW, ref) for ids, ref in zip(short_ids, cross_ref)],
            )

    print(
        f"\nPeak Memory: VRAM={peak_vram:.2f} GiB, GTT={peak_gtt:.2f} GiB, Total GPU={peak_vram + peak_gtt:.2f} GiB, RSS={peak_rss:.2f} GiB",
        flush=True,
    )
    proc.stdin.close()
    proc.wait(timeout=15)
    print(f"\nOVERALL QWEN4 PARALLEL CB TEST: {'PASS' if all_pass else 'FAIL'}", flush=True)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--gguf", required=True, help="shard 1 GGUF for tokref tokenization")
    ap.add_argument("--udata", required=True, help="unicode-data.cpp for tokref tokenization")
    ap.add_argument("--max-new", type=int, default=64)
    a = ap.parse_args()

    sys.path.insert(0, TOKDIR)
    import tokref

    ref = tokref.Ref(a.gguf, a.udata)
    user_prompts = [
        "Explain in two short sentences what a GPU is.",
        "Write a concise Python function to compute the nth Fibonacci number iteratively.",
        "List five prime numbers greater than 20 and explain why 29 is prime.",
        "Describe how a hash table resolves collisions using open addressing.",
        "Compare TCP and UDP in three bullet points.",
        "Explain what virtual memory paging is and why operating systems use it.",
        "Write a SQL query to find the top 3 customers by total order amount.",
        "Summarize the difference between stack allocation and heap allocation in C.",
    ]
    prompt_ids_list = [ref.tokenize(render_qwen4_chat(p).encode("utf-8")) for p in user_prompts]
    # Phase 5: three short prompts whose answers run past 512 positions, and one prompt longer than that
    long_answer_prompts = [
        (
            "Write a detailed essay of at least 1500 words on the history of computing, from mechanical "
            "calculators to modern GPUs. Do not stop early."
        ),
        (
            "Write a long, detailed tutorial (at least 1500 words) explaining how TCP congestion control works, "
            "covering slow start, congestion avoidance, fast retransmit and fast recovery."
        ),
        (
            "Write a 1500-word short story about a lighthouse keeper who discovers a message in a bottle. "
            "Include dialogue."
        ),
    ]
    log_lines = "\n".join(
        f"Log entry {i:04d}: station {i % 17} reported {3 * i + 5} units inspected and {i % 9} units returned "
        f"on day {i % 365}."
        for i in range(40)
    )
    long_prompt = (
        f"Below is an operations log.\n\n{log_lines}\n\nSummarize the log above in detail in at least 400 words."
    )
    short_ids = [ref.tokenize(render_qwen4_chat(p).encode("utf-8")) for p in long_answer_prompts]
    long_ids = ref.tokenize(render_qwen4_chat(long_prompt).encode("utf-8"))
    assert all(len(ids) + MIXED_NEW <= SHORT_CELLS for ids in short_ids), [len(ids) for ids in short_ids]
    assert len(long_ids) > SHORT_CELLS, len(long_ids)
    run_cb_test(a.engine, a.model_dir, prompt_ids_list, a.max_new, boundary=(short_ids, long_ids))
