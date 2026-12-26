#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
build_ep_remap.py — Profile-Guided EP8 Expert Load Balancing Table Generator (pure stdlib)
Reads per-layer expert activation dumps from calibration runs
(calib_162.bin, calib_1k.bin), computes bijective u8 ep_remap[62][256]
(byte = (owner_gpu << 5) | local_id, 32 experts per GPU) via greedy LPT
bin-packing (and compares LPT vs LPT + co-activation swap), evaluates exact
BEFORE vs AFTER straggler skew across all 60 MXFP4 layers (L1..60) both
in-sample and cross-prompt held-out, and saves ep_remap_62x256.bin (15,872 B).
"""

import argparse
import struct

MAGIC = 0x45504331
N_LAYERS = 62
N_EXPERTS = 256
N_GPUS = 8
EPG = 32


def load_calib(path: str):
    with open(path, "rb") as f:
        data = f.read()
    magic, n_tok, n_b8, _ = struct.unpack_from("<4I", data, 0)
    assert magic == MAGIC, f"Bad magic 0x{magic:08x} in {path}"
    off = 16
    tok_hits_flat = struct.unpack_from(f"<{N_LAYERS * N_EXPERTS}I", data, off)
    tok_hits = [list(tok_hits_flat[il * 256 : (il + 1) * 256]) for il in range(N_LAYERS)]
    off += N_LAYERS * N_EXPERTS * 4

    b8_hits_flat = struct.unpack_from(f"<{N_LAYERS * N_EXPERTS}I", data, off)
    b8_hits = [list(b8_hits_flat[il * 256 : (il + 1) * 256]) for il in range(N_LAYERS)]
    off += N_LAYERS * N_EXPERTS * 4

    n_b8_cap = min(n_b8, 256)
    # b8_active[step][il] = list of active expert indices
    b8_active = []
    for st in range(n_b8_cap):
        step_layers = []
        base = off + st * N_LAYERS * 32
        for il in range(N_LAYERS):
            m = data[base + il * 32 : base + (il + 1) * 32]
            exps = []
            for bi, byte in enumerate(m):
                if byte:
                    b0 = bi * 8
                    for bit in range(8):
                        if byte & (1 << bit):
                            exps.append(b0 + bit)
            step_layers.append(exps)
        b8_active.append(step_layers)
    off += 256 * N_LAYERS * 32

    n_tok_cap = min(n_tok, 1280)
    # tok_e[tok][il] = tuple of up to 8 expert IDs
    tok_e = []
    for t in range(n_tok_cap):
        t_layers = []
        base = off + t * N_LAYERS * 8
        for il in range(N_LAYERS):
            chunk = data[base + il * 8 : base + (il + 1) * 8]
            t_layers.append([x for x in chunk if x < N_EXPERTS])
        tok_e.append(t_layers)

    return {
        "n_tok": n_tok,
        "n_b8": n_b8,
        "tok_hits": tok_hits,
        "b8_hits": b8_hits,
        "b8_active": b8_active,
        "tok_e": tok_e,
    }


def make_contiguous_remap():
    return [[((e >> 5) << 5) | (e & 31) for e in range(N_EXPERTS)] for _ in range(N_LAYERS)]


def build_lpt_remap(freq):
    remap = [[0] * N_EXPERTS for _ in range(N_LAYERS)]
    for il in range(N_LAYERS):
        order = sorted(range(N_EXPERTS), key=lambda e: (-freq[il][e], e))
        gpu_load = [0.0] * N_GPUS
        gpu_cnt = [0] * N_GPUS
        for e in order:
            best_g = -1
            best_l = 1e30
            for g in range(N_GPUS):
                if gpu_cnt[g] < EPG and gpu_load[g] < best_l:
                    best_l = gpu_load[g]
                    best_g = g
            lid = gpu_cnt[best_g]
            gpu_cnt[best_g] += 1
            gpu_load[best_g] += freq[il][e]
            remap[il][e] = (best_g << 5) | lid
    return remap


def refine_coact_swaps(remap_init, b8_active, n_passes=2):
    remap = [row[:] for row in remap_init]
    n_steps = len(b8_active)
    if n_steps == 0:
        return remap
    for il in range(N_LAYERS):
        # Build per-expert bitmask of steps where active, and per-step GPU counts
        owner = [remap[il][e] >> 5 for e in range(N_EXPERTS)]
        counts = [[0] * N_GPUS for _ in range(n_steps)]
        exp_steps = [[] for _ in range(N_EXPERTS)]
        for st in range(n_steps):
            for e in b8_active[st][il]:
                counts[st][owner[e]] += 1
                exp_steps[e].append(st)
        cur_obj = sum(max(c) for c in counts)
        hot = sorted(range(N_EXPERTS), key=lambda e: (-len(exp_steps[e]), e))[:64]
        for _ in range(n_passes):
            improved = False
            for i in range(len(hot)):
                ea = hot[i]
                ga = owner[ea]
                sa = set(exp_steps[ea])
                for j in range(i + 1, len(hot)):
                    eb = hot[j]
                    gb = owner[eb]
                    if ga == gb:
                        continue
                    sb = set(exp_steps[eb])
                    # Only steps in sa ^ sb change!
                    a_only = sa - sb
                    b_only = sb - sa
                    if not a_only and not b_only:
                        continue
                    delta = 0
                    for st in a_only:
                        c = counts[st]
                        old_m = max(c)
                        c[ga] -= 1
                        c[gb] += 1
                        delta += max(c) - old_m
                        c[ga] += 1
                        c[gb] -= 1
                    for st in b_only:
                        c = counts[st]
                        old_m = max(c)
                        c[ga] += 1
                        c[gb] -= 1
                        delta += max(c) - old_m
                        c[ga] -= 1
                        c[gb] += 1
                    if delta < 0:
                        for st in a_only:
                            counts[st][ga] -= 1
                            counts[st][gb] += 1
                        for st in b_only:
                            counts[st][ga] += 1
                            counts[st][gb] -= 1
                        cur_obj += delta
                        owner[ea], owner[eb] = gb, ga
                        ga = gb
                        improved = True
            if not improved:
                break
        cnt = [0] * N_GPUS
        for e in range(N_EXPERTS):
            g = owner[e]
            remap[il][e] = (g << 5) | cnt[g]
            cnt[g] += 1
        assert all(x == EPG for x in cnt)
    return remap


def verify_bijection(remap):
    assert len(remap) == N_LAYERS
    for il in range(N_LAYERS):
        assert len(remap[il]) == N_EXPERTS
        assert len(set(remap[il])) == N_EXPERTS, f"Layer {il} not bijective"
        cnt = [0] * N_GPUS
        for b in remap[il]:
            assert 0 <= b < 256
            cnt[b >> 5] += 1
        assert all(x == EPG for x in cnt), f"Layer {il} uneven GPU counts: {cnt}"


def eval_b8_skew(remap, b8_active, layers=range(1, 61)):
    n_steps = len(b8_active)
    layer_mean_act = []
    layer_mean_max = []
    layer_p90_max = []
    layer_ratio = []
    for il in layers:
        owner = [b >> 5 for b in remap[il]]
        max_per_step = []
        tot_act = 0
        for st in range(n_steps):
            c = [0] * N_GPUS
            for e in b8_active[st][il]:
                c[owner[e]] += 1
            tot_act += sum(c)
            max_per_step.append(max(c))
        m_act = tot_act / (n_steps * N_GPUS)
        m_max = sum(max_per_step) / n_steps
        s_max = sorted(max_per_step)
        p90 = s_max[min(n_steps - 1, int(0.9 * n_steps))]
        layer_mean_act.append(m_act)
        layer_mean_max.append(m_max)
        layer_p90_max.append(p90)
        layer_ratio.append(m_max / m_act if m_act > 0 else 1.0)
    mean_act = sum(layer_mean_act) / len(layer_mean_act)
    mean_max = sum(layer_mean_max) / len(layer_mean_max)
    p90_max = sum(layer_p90_max) / len(layer_p90_max)
    worst_i = max(range(len(layer_ratio)), key=lambda i: layer_ratio[i])
    return {
        "mean_act": mean_act,
        "mean_max": mean_max,
        "p90_max": p90_max,
        "ratio": mean_max / mean_act if mean_act > 0 else 1.0,
        "worst_layer_ratio": layer_ratio[worst_i],
        "worst_layer_idx": list(layers)[worst_i],
        "per_layer_max": layer_mean_max,
        "per_layer_ratio": layer_ratio,
    }


def eval_rank_hit_skew(remap, hits, layers=range(1, 61)):
    ratios = []
    for il in layers:
        owner = [b >> 5 for b in remap[il]]
        g_hits = [0.0] * N_GPUS
        for e in range(N_EXPERTS):
            g_hits[owner[e]] += hits[il][e]
        mean_h = sum(g_hits) / N_GPUS
        ratios.append(max(g_hits) / mean_h if mean_h > 0 else 1.0)
    return sum(ratios) / len(ratios), max(ratios)


def build_prefill_b8_chunks(tok_e):
    n_chunks = len(tok_e) // 8
    chunks = []
    for c in range(n_chunks):
        step_layers = []
        for il in range(N_LAYERS):
            s = set()
            for k in range(8):
                s.update(tok_e[c * 8 + k][il])
            step_layers.append(sorted(s))
        chunks.append(step_layers)
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c162", required=True)
    ap.add_argument("--c1k", required=True)
    ap.add_argument("--out", default="ep_remap_62x256.bin")
    args = ap.parse_args()

    d162 = load_calib(args.c162)
    d1k = load_calib(args.c1k)
    print(f"Loaded calib_162: n_tok={d162['n_tok']}, n_b8_steps={d162['n_b8']}")
    print(f"Loaded calib_1k : n_tok={d1k['n_tok']}, n_b8_steps={d1k['n_b8']}")

    contig = make_contiguous_remap()
    verify_bijection(contig)

    freq_162 = [[d162["tok_hits"][il][e] + 4.0 * d162["b8_hits"][il][e] for e in range(256)] for il in range(62)]
    freq_1k = [[d1k["tok_hits"][il][e] + 4.0 * d1k["b8_hits"][il][e] for e in range(256)] for il in range(62)]
    freq_all = [[freq_162[il][e] + freq_1k[il][e] for e in range(256)] for il in range(62)]

    remap_lpt_all = build_lpt_remap(freq_all)
    remap_lpt_1k = build_lpt_remap(freq_1k)
    remap_lpt_162 = build_lpt_remap(freq_162)
    verify_bijection(remap_lpt_all)
    verify_bijection(remap_lpt_1k)
    verify_bijection(remap_lpt_162)

    b8_all = d162["b8_active"] + d1k["b8_active"]
    pf_b8_1k = build_prefill_b8_chunks(d1k["tok_e"])

    remap_swap_all = refine_coact_swaps(remap_lpt_all, b8_all, n_passes=2)
    remap_swap_1k = refine_coact_swaps(remap_lpt_1k, d1k["b8_active"], n_passes=2)
    verify_bijection(remap_swap_all)
    verify_bijection(remap_swap_1k)

    print("\n=== 60 MXFP4 Layers (L1..60) Static Rank Hit Skew (max_g / mean_g) ===")
    for name, rm in [
        ("Contiguous EP8", contig),
        ("LPT (combined)", remap_lpt_all),
        ("LPT (1k->eval all)", remap_lpt_1k),
        ("LPT+Swap (combined)", remap_swap_all),
    ]:
        avg_r, max_r = eval_rank_hit_skew(rm, freq_all)
        print(f"  {name:22s}: mean_layer_skew={avg_r:.4f}x, worst_layer_skew={max_r:.4f}x")

    print("\n=== 60 MXFP4 Layers (L1..60) Real B=8 Decode Straggler Skew (max_g(n_active) / mean_g(n_active)) ===")

    def report(label, rm, eval_set):
        st = eval_b8_skew(rm, eval_set)
        print(
            f"  {label:32s} | mean(n_act)={st['mean_act']:5.2f} | mean(max_g)={st['mean_max']:5.2f} "
            f"| P90(max_g)={st['p90_max']:5.2f} | ratio={st['ratio']:.4f}x | worstL=L{st['worst_layer_idx']:02d}({st['worst_layer_ratio']:.3f}x)"
        )
        return st

    print(f"  -- Eval on Combined Real B=8 Decode Steps (n={len(b8_all)} steps) --")
    st_base_all = report("Contiguous EP8 (baseline)", contig, b8_all)
    st_lpt_all = report("LPT (combined)", remap_lpt_all, b8_all)
    st_swap_all = report("LPT+Swap (combined)", remap_swap_all, b8_all)

    print(f"  -- Cross-Prompt Held-Out: Train on 1k -> Eval on 162-tok Real B=8 Steps (n={len(d162['b8_active'])}) --")
    st_base_162 = report("Contiguous EP8 (baseline)", contig, d162["b8_active"])
    st_lpt_x162 = report("LPT (trained on 1k)", remap_lpt_1k, d162["b8_active"])
    st_swp_x162 = report("LPT+Swap (trained on 1k)", remap_swap_1k, d162["b8_active"])

    print(f"  -- Cross-Prompt Held-Out: Train on 162 -> Eval on 1k Real B=8 Steps (n={len(d1k['b8_active'])}) --")
    report("Contiguous EP8 (baseline)", contig, d1k["b8_active"])
    report("LPT (trained on 162)", remap_lpt_162, d1k["b8_active"])

    print(f"  -- Eval on 1k Prefill 8-tok Chunks (n={len(pf_b8_1k)} chunks) --")
    report("Contiguous EP8 (baseline)", contig, pf_b8_1k)
    report("LPT (combined)", remap_lpt_all, pf_b8_1k)

    # Pick LPT vs LPT+Swap based on cross-prompt held-out generalization
    if st_swp_x162["mean_max"] < st_lpt_x162["mean_max"] - 0.02:
        chosen = remap_swap_all
        chosen_name = "LPT+Swap (combined)"
        st_chosen = st_swap_all
    else:
        chosen = remap_lpt_all
        chosen_name = "LPT (combined)"
        st_chosen = st_lpt_all

    raw = bytes(b for row in chosen for b in row)
    assert len(raw) == N_LAYERS * N_EXPERTS
    with open(args.out, "wb") as f:
        f.write(raw)
    print(f"\nSaved {args.out} ({len(raw)} bytes, method={chosen_name}, bijective 32 experts/GPU verified!)")

    delta_max = st_base_all["mean_max"] - st_chosen["mean_max"]
    pct_red = 100.0 * delta_max / st_base_all["mean_max"]
    print("\n=== 60L MXFP4 MoE Load-Balance Reduction (Combined B=8) ===")
    print(
        f"  mean(max_g) reduction: {st_base_all['mean_max']:.3f} -> {st_chosen['mean_max']:.3f} (delta = -{delta_max:.3f} experts/L, -{pct_red:.2f}%)"
    )

    # Held-out generalization (1k -> 162)
    delta_ho = st_base_162["mean_max"] - st_lpt_x162["mean_max"]
    pct_ho = 100.0 * delta_ho / st_base_162["mean_max"]
    print("\n=== Held-Out Generalization (Train 1k -> Test 162) ===")
    print(
        f"  mean(max_g) reduction: {st_base_162['mean_max']:.3f} -> {st_lpt_x162['mean_max']:.3f} (delta = -{delta_ho:.3f} experts/L, -{pct_ho:.2f}%)"
    )

    diffs = [
        (
            st_base_all["per_layer_max"][i] - st_chosen["per_layer_max"][i],
            i + 1,
            st_base_all["per_layer_max"][i],
            st_chosen["per_layer_max"][i],
            st_base_all["per_layer_ratio"][i],
            st_chosen["per_layer_ratio"][i],
        )
        for i in range(60)
    ]
    diffs.sort(reverse=True)
    print("\n=== Top-10 Most Improved MXFP4 Layers ===")
    for d, il, b_m, a_m, b_r, a_r in diffs[:10]:
        print(f"  L{il:02d}: max_g {b_m:.2f} -> {a_m:.2f} (delta -{d:.2f} exp), ratio {b_r:.3f}x -> {a_r:.3f}x")


if __name__ == "__main__":
    main()
