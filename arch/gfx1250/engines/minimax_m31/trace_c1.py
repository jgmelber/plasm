# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""C1 capacity and prefix estimates from Weka block IDs. No model execution."""

import argparse
import bisect
import json
import re
from pathlib import Path

import numpy as np

try:
    from orjson import loads
except ImportError:
    from json import loads


def requests(items):
    for item in items:
        if "requests" in item:
            yield from requests(item["requests"])
        else:
            yield item


def lcp(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def collect(file):
    for line in file:
        trace = loads(line)
        size = trace["block_size"]
        history = []
        previous = []
        for row in sorted(requests(trace["requests"]), key=lambda r: r["t"]):
            blocks = row["hash_ids"]
            if len(blocks) * size != row["in"]:
                raise ValueError("Weka block count does not match reported input length")
            i = bisect.bisect_left(history, blocks)
            # A best match must be adjacent in lexicographic order.
            best = max((lcp(blocks, other) for other in history[max(0, i - 1) : i + 1]), default=0)
            yield row["in"], row["out"], size * lcp(previous, blocks), size * best
            history.insert(i, blocks)
            previous = blocks


def describe(values):
    return dict(
        zip(
            ("total", "p50", "p90", "p99", "max"),
            map(int, (values.sum(), *np.percentile(values, [50, 90, 99], method="higher"), values.max())),
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=argparse.FileType("rb"))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--read-tbs", type=float, help="Measured per-rank read TB/s")
    source.add_argument("--calibration", type=Path, help="bench_gemv log including math rate checks")
    a = p.parse_args()
    if a.calibration:
        log = a.calibration.read_text()
        bandwidth = re.search(r"512 MiB read median .*? us, ([0-9.]+) TB/s/rank", log)
        rates = {
            int(w): float(r) for w, r in re.findall(r"Compute (\d+)-bit median .*? us, ([0-9.]+) TFLOP/s/rank", log)
        }
        if bandwidth is None or set(rates) != {4, 8, 16, 32} or min(rates.values()) <= 0:
            p.error("Expected one streaming read and all four compute checks")
        a.read_tbs = float(bandwidth[1])
    if not 0 < a.read_tbs < float("inf"):
        p.error("Positive finite per-rank read bandwidth required")
    x, y, last, all_hits = np.array(list(collect(a.dataset)), dtype=np.int64).T
    # Per-rank matrix weights for one TP4 greedy forward, assuming an even
    # split of the four active experts. Includes one E8M0 per 32 MX weights.
    hidden = 6144
    mx8 = hidden * (60 * (2048 + 128 + 128 + 2048) + 3 * (3 * 3072 + 57 * 768))
    mx4 = 57 * 3 * hidden * 3072
    head = hidden * 50016
    router = 57 * hidden * 128
    read = (mx8 * 33 + mx4 * 17) // 32 + 2 * head + 4 * router
    flops = 2 * (mx8 + mx4 + head + router)
    # Only the last prefill row requires the LM head. Recompute at least one row.
    median_new = max(1, describe(x - all_hits)["p50"])
    results = {
        "rank_read_TB_per_s": a.read_tbs,
        "requests": len(x),
        "input": describe(x),
        "output": describe(y),
        "fit_2048_including_output": int((x + y <= 2048).sum()),
        "prev_prefix_ratio": float(last.sum() / x.sum()),
        "all_prefix_ratio": float(all_hits.sum() / x.sum()),
        "new_input_previous": describe(x - last),
        "new_input_all": describe(x - all_hits),
        "rank_greedy_weight_GB": read / 1e9,
        "rank_greedy_weight_stream_ms": read / 1e9 / a.read_tbs,
        "rank_matmul_GFLOP_per_token": flops / 1e9,
        "rank_prefill_TFLOP_median_all": (median_new * (flops - 2 * head) + 2 * head) / 1e12,
        "rank_dense_fp32_KV_GB": {
            key: len_ * 60 * 2 * 128 * 4 / 1e9 for key, len_ in describe(x).items() if key != "total"
        },
    }
    if a.calibration:
        # Optimistic matrix-only model. For a single prefill chunk assume all
        # 32 experts local to each rank are touched, but read only once. Assume
        # perfect balance in FLOPs and no activation, KV or collective traffic.
        results["compute_TFLOPs"] = rates
        results["ridge_FLOPs_per_byte"] = {w: v / a.read_tbs for w, v in rates.items()}
        for name, rows, unique in [("greedy", 1, 1), ("median_prefill", median_new, min(median_new, 32))]:
            stages = {}
            for matrix, bits, weights, loads, work in [
                ("attention_and_shared", 8, mx8, 1, rows),
                ("experts", 4, mx4, unique, rows),
                ("router", 32, router, 1, rows),
                ("head", 16, head, 1, 1),
            ]:
                size = weights * loads * (bits / 8 + (1 / 32 if bits < 16 else 0))
                mem_ms = size / a.read_tbs / 1e9
                compute_ms = 2 * weights * work / rates[bits] / 1e9
                stages[matrix] = {"read_ms": mem_ms, "math_ms": compute_ms, "roofline_ms": max(mem_ms, compute_ms)}
            results[name] = {
                "rows": rows,
                "stages": stages,
                "matrix_ms": sum(x["roofline_ms"] for x in stages.values()),
            }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
