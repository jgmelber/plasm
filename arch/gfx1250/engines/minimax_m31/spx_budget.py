# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Estimate routed projection costs for an eight-token block from measured kernel curves."""

import argparse
import json
import re
from pathlib import Path

import numpy as np


def timings(path):
    entries = re.findall(r"W4A4 M8 N(\d+) K(\d+) experts (\d+) max rel L2 (\S+) median (\S+) us", path.read_text())
    times = {}
    for n, k, count, error, us in entries:
        if not float(error) < 1e-5 or not 0 < float(us) < float("inf"):
            raise ValueError(f"Invalid measurement in {path}")
        times[int(n), int(k), int(count)] = float(us)
    if len(times) != 88:
        raise ValueError(f"Expected a complete projection sweep in {path}")
    return times


def trace_lengths(path):
    """Include inner subagent requests, excluding group envelopes."""

    def requests(rows):
        for row in rows:
            if "requests" in row:
                yield from requests(row["requests"])
            else:
                yield row["in"], row["out"]

    with path.open("rb") as f:
        lengths = np.array([pair for line in f for pair in requests(json.loads(line)["requests"])])
    inputs, outputs = lengths.T
    print(f"{len(lengths)} requests, {inputs.sum()} input tokens, {outputs.sum()} output tokens")
    print("Request input tokens p50/p90/p99", *np.percentile(inputs, [50, 90, 99], method="higher"))
    for limit in (512, 2048):
        print(f"Inputs <= {limit}: {(inputs <= limit).sum()}/{len(inputs)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("routes", type=Path)
    p.add_argument("bandwidth_log", type=Path)
    p.add_argument("sweeps", type=Path, nargs="+")
    p.add_argument("--end", type=int, help="Exclusive end position, defaults to last eight tokens")
    p.add_argument("--traces", type=Path, help="Optional Weka traces.jsonl for input length coverage")
    args = p.parse_args()
    if args.traces:
        trace_lengths(args.traces)
    routes = np.load(args.routes)
    end = len(routes) if args.end is None else args.end
    if routes.shape[1:] != (57, 4) or not 8 <= end <= len(routes):
        p.error("Need eight positions with 57 top-4 MoE layers each")
    block = routes[end - 8 : end].transpose(1, 0, 2)
    if block.max() >= 128 or block.min() < 0 or np.any(np.diff(np.sort(block), axis=-1) == 0):
        p.error("Invalid expert IDs")
    counts = np.array([np.bincount(np.unique(layer) // 32, minlength=4) for layer in block])
    peak = counts.max(axis=1)
    total = counts.sum(axis=1)
    if peak.max() > 12:
        p.error("Busiest rank exceeds the EP4 sweep range")
    rate = float(re.search(r"read median .*? us, ([\d.]+) TB/s/rank", args.bandwidth_log.read_text())[1])
    curves = [timings(path) for path in args.sweeps]
    median = {key: np.median([curve[key] for curve in curves]) for key in curves[0]}
    expert_bytes = 3 * 6144 * 3072 * (0.5 + 1 / 32)
    print(f"Positions [{end - 8}, {end}), {rate:.3f} TB/s per rank")
    print(
        f"Mean distinct experts {total.mean():.3f}, per rank {counts.mean():.3f}, "
        f"busiest rank {peak.mean():.3f}, max {peak.max()}"
    )
    for mode, groups, fraction, gate, down in [
        ("EP4", peak, 1, (6144, 6144), (6144, 3072)),
        ("TP4", total, 0.25, (1536, 6144), (6144, 768)),
    ]:
        gb = groups.sum() * fraction * expert_bytes / 1e9
        times = [sum(median[n, k, count] for count in groups) / 1000 for n, k in (gate, down)]
        print(
            f"{mode} critical reads {gb:.3f} GB, streaming estimate {gb / rate:.3f} ms, "
            f"projected gate/up {times[0]:.3f} + down {times[1]:.3f} = {sum(times):.3f} ms"
        )


if __name__ == "__main__":
    main()
