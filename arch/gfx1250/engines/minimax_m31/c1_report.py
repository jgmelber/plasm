# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Join single-engine timings with the C1 harness export by request order and token counts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def profile(directory):
    with (directory / "profile/profile_export.jsonl").open() as stream:
        records = list(map(json.loads, stream))
    if any(r.get("error") or r["metadata"].get("context_overflow_skip") for r in records):
        raise ValueError("Warmup or profile request failed")
    with (directory / "engine.log").open() as stream:
        engine = [json.loads(line) for line in stream if line.startswith("{")]
    if not records or len(engine) < len(records):
        raise ValueError("Missing data")
    # Discard preflight checks before matching. A lane can have multiple
    # nearly simultaneous arrivals, so match by size and cache metadata too.
    engine = engine[-len(records) :]
    for r in sorted(records, key=lambda item: item["metadata"]["request_start_ns"]):
        meta = r["metadata"]
        if meta["phase_kind"] == "warmup":
            engine.pop(0)
            continue
        metrics = {k: v["value"] for k, v in r["metrics"].items()}
        key = (
            metrics["usage_prompt_tokens"],
            metrics["usage_completion_tokens"],
            metrics["usage_prompt_cache_read_tokens"],
        )
        i = next((j for j, e in enumerate(engine) if (e["prompt"], e["sent"], e["cached"]) == key), None)
        if i is None:
            raise ValueError(f"Unmatched request {key}")
        e = engine.pop(i)
        steps = e["decode_steps"]
        if steps <= 0 or steps + 1 != e["sent"]:
            raise ValueError("Invalid number of timed decode steps")
        row = {
            "trace": meta["source_trace_id"],
            "turn": meta["source_outer_idx"],
            "prompt": e["prompt"],
            "reused": e["cached"],
            "output": e["sent"],
            "prefill_ms": e["prefill_ns"] / 1e6,
            "step_ms": e["decode_ns"] / 1e6 / steps,
            "client_ttft_ms": metrics["time_to_first_token"],
            "client_itl_ms": metrics["inter_token_latency"],
            "client_e2e_ms": metrics["request_latency"],
        }
        if not any(e["phase_ns"]):
            yield row
            continue
        for phase, ns in zip(("attention", "shared_router", "routed", "debug", "head"), e["phase_ns"], strict=True):
            row[phase + "_ms"] = ns / steps / 1e6
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    directory = p.parse_args().directory
    rows = list(profile(directory))
    if not rows:
        p.error("No profile records")
    with (directory / "timings.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for turn in [None, *sorted({r["turn"] for r in rows})]:
        selected = [r for r in rows if turn is None or r["turn"] == turn]
        print(
            f"turn={turn} count={len(selected)}",
            {k: round(median(r[k] for r in selected), 3) for k in list(rows[0])[2:]},
        )


if __name__ == "__main__":
    main()
