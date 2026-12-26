#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Summarise an Ergo serve step log (--step-log <file>): which steps take the wall time in a real run.

Record (96 B, little endian), see ergo_serve.asm sv_slog_*:
  u64 t_start, t_fwd0, t_fwd1, t_end (host CLOCK_MONOTONIC ns)
  u32 M, n_decode_reqs, n_prefill_reqs, n_decode_toks, n_prefill_toks, n_attn_tiles, n_lmhead_toks,
      n_active, max_seq_len, fwd_rc
  u64 sum_seq_len, step, radix_swa_cut_pages
Usage: steplog_report.py steps.bin [--skip-s 120] [--csv out.csv]
"""

import argparse

import numpy as np

DT = np.dtype(
    [
        ("t0", "<u8"),
        ("tf0", "<u8"),
        ("tf1", "<u8"),
        ("t1", "<u8"),
        ("M", "<u4"),
        ("ndr", "<u4"),
        ("npr", "<u4"),
        ("ndt", "<u4"),
        ("npt", "<u4"),
        ("tiles", "<u4"),
        ("lm", "<u4"),
        ("act", "<u4"),
        ("maxs", "<u4"),
        ("rc", "<i4"),
        ("sums", "<u8"),
        ("step", "<u8"),
        ("cut", "<u8"),
    ]
)


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--skip-s", type=float, default=0.0, help="drop steps in the first N seconds (warmup)")
    ap.add_argument("--csv")
    a = ap.parse_args()
    r = np.fromfile(a.log, dtype=DT)
    r = r[r["t1"] > 0]
    t_first = r["t0"][0]
    r = r[(r["t0"] - t_first) >= a.skip_s * 1e9]
    wall = (r["t1"] - r["t0"]) / 1e6  # ms, whole step incl. host
    fwd = (r["tf1"] - r["tf0"]) / 1e6  # ms, forward (enqueue + GPU + sync)
    host = wall - fwd
    span = (r["t1"][-1] - r["t0"][0]) / 1e9
    busy = wall.sum() / 1e3
    print(
        f"steps {len(r)}  span {span:.1f} s  step wall sum {busy:.1f} s ({100 * busy / span:.1f}% of span; rest = idle loop)"
    )
    print(f"output-producing rows (LM rows) {int(r['lm'].sum())}  -> {r['lm'].sum() / span:.1f} rows/s")
    dec = r["npt"] == 0
    classes = [("decode-only", dec), ("mixed (prefill > 0)", ~dec)]
    print(
        "\nclass                  steps   share_wall  step_ms p50/p90   fwd_ms p50  host_ms p50   M p50/p90    prefill_tok p50/p90  decode_reqs p50"
    )
    for name, m in classes:
        if not m.any():
            continue
        w = wall[m]
        print(
            f"{name:20s} {m.sum():7d}   {100 * w.sum() / wall.sum():6.1f}%   {pct(w, 50):7.1f}/{pct(w, 90):7.1f}"
            f"   {pct(fwd[m], 50):8.1f}   {pct(host[m], 50):8.2f}   {pct(r['M'][m], 50):5.0f}/{pct(r['M'][m], 90):5.0f}"
            f"   {pct(r['npt'][m], 50):7.0f}/{pct(r['npt'][m], 90):7.0f}   {pct(r['ndr'][m], 50):5.0f}"
        )
    print("\nprefill tokens per mixed step (bucketed): count, share of wall, step ms p50")
    mm = ~dec
    edges = [1, 64, 256, 512, 1024, 2048, 4096, 1 << 30]
    for lo, hi in zip(edges[:-1], edges[1:]):  # noqa: RUF007
        m = mm & (r["npt"] >= lo) & (r["npt"] < hi)
        if m.any():
            print(
                f"  [{lo:5d},{hi if hi < 1 << 30 else 'inf':>5}) {m.sum():6d}  {100 * wall[m].sum() / wall.sum():5.1f}%  {pct(wall[m], 50):7.1f} ms"
            )
    print("\ndecode-only steps by decode requests: count, step ms p50/p90, context max p50 (tokens)")
    for lo, hi in [(1, 9), (9, 17), (17, 25), (25, 33), (33, 65)]:
        m = dec & (r["ndr"] >= lo) & (r["ndr"] < hi)
        if m.any():
            print(
                f"  reqs [{lo:2d},{hi:2d})  {m.sum():6d}  {pct(wall[m], 50):6.1f}/{pct(wall[m], 90):6.1f}  ctx_max {pct(r['maxs'][m], 50):8.0f}  ctx_mean {pct(r['sums'][m] / np.maximum(r['ndr'][m], 1), 50):8.0f}"
            )
    print(f"\nradix SWA cut pages (cumulative at end): {int(r['cut'][-1])}")
    nz = (r["rc"] != 0).sum()
    if nz:
        print(f"steps with nonzero forward rc: {nz}")
    if a.csv:
        import csv

        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "t_s",
                    "wall_ms",
                    "fwd_ms",
                    "M",
                    "decode_reqs",
                    "prefill_reqs",
                    "decode_toks",
                    "prefill_toks",
                    "tiles",
                    "lm",
                    "active",
                    "max_seq",
                    "mean_seq",
                ]
            )
            for i in range(len(r)):
                w.writerow(
                    [
                        f"{(r['t0'][i] - t_first) / 1e9:.3f}",
                        f"{wall[i]:.3f}",
                        f"{fwd[i]:.3f}",
                        r["M"][i],
                        r["ndr"][i],
                        r["npr"][i],
                        r["ndt"][i],
                        r["npt"][i],
                        r["tiles"][i],
                        r["lm"][i],
                        r["act"][i],
                        r["maxs"][i],
                        int(r["sums"][i] // max(1, r["ndr"][i] + r["npr"][i])),
                    ]
                )


if __name__ == "__main__":
    main()
