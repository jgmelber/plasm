# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Opt-in four-device gfx1250 hardware regression test for BF16 MoE slot limit.

Exercises M=3072, M=4096, and a concentrated M=3073 repeated-token prompt whose
layer 0 and layer 61 active M16 tile counts exceed the old 576-slot kernel cap
on TP4, verifies the built BF16 MoE kernels enforce a guard >= CB_MAX_TILES
(catching stable wrong outputs such as M=3072 where layer 61 overflows 576),
and verifies repeatable, nonzero, non-constant 16-token outputs across 3 cold
trials per prompt.

Opt in on a dedicated four-device gfx1250 host with:
  PLASM_RUN_GFX1250_TP4=1
  PLASM_MUSE_MODEL_DIR=/path/to/Muse-Spark-Open-816B-A42B-Quark-MXFP4

Optional:
  PLASM_MUSE_ENGINE_DIR=/path/to/prebuilt/muse_spark  (skip temporary TP4 build)
"""

import json
import urllib.request

from repeatability_test import (
    _flush_cache,
    _require_model_dir,
    _run_server,
    tp4_engine_dir,  # noqa: F401
)
from test_moe_slot_limit_cpu import (
    find_const_slot_exit_guards,
    parse_serving_consts,
)

PROMPTS = {
    "m3072_norm": [1500 + ((i * 29) % 15000) for i in range(3072)],
    "m4096_norm": [1500 + ((i * 29) % 15000) for i in range(4096)],
    "m3073_dense": [1500] * 3073,
}
MAX_TOKENS = 16
TRIALS = 3


def _complete_16(url: str, prompt_ids: list[int]) -> tuple[list[int], dict]:
    payload = json.dumps(
        {
            "prompt_token_ids": prompt_ids,
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "stream": False,
            "ignore_eos": True,
        }
    ).encode()
    req = urllib.request.Request(
        f"{url}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    choice = (obj.get("choices") or [{}])[0]
    usage = obj.get("usage") or {}
    toks = [int(t) for t in (choice.get("token_ids") or [])]
    return toks, {
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "prefill_skipped_tokens": usage.get("prefill_skipped_tokens"),
    }


def test_bf16_moe_slot_limit_tp4(tp4_engine_dir, tmp_path):  # noqa: F811
    limit = parse_serving_consts(tp4=True)["CB_MAX_TILES"]
    for kname in ("k_prefill_moe_gu_bf16.bin", "k_prefill_moe_dn_bf16.bin"):
        img = (tp4_engine_dir / "serving/build" / kname).read_bytes()
        guards = find_const_slot_exit_guards(img)
        assert guards and all(b >= limit for _, b in guards), f"{kname} slot guard < CB_MAX_TILES ({limit}): {guards}"

    model_dir = _require_model_dir()
    log_path = tmp_path / "srv_moe_slot_limit.log"
    results = {}
    with _run_server(tp4_engine_dir, model_dir, None, log_path) as url:
        for name, prompt in PROMPTS.items():
            trials = []
            for _ in range(TRIALS):
                _flush_cache(url)
                trials.append(_complete_16(url, prompt))
            results[name] = trials

    # Validate after clean server drain so failures still verify rc and drain.
    for name, prompt in PROMPTS.items():
        runs = []
        for toks, meta in results[name]:
            assert meta["finish_reason"] == "length", f"{name}: finish_reason={meta['finish_reason']!r}"
            assert meta["prompt_tokens"] == len(prompt), f"{name}: prompt_tokens={meta['prompt_tokens']!r}"
            assert meta["prefill_skipped_tokens"] == 0, f"{name}: skip={meta['prefill_skipped_tokens']!r}"
            assert len(toks) == MAX_TOKENS, f"{name}: len={len(toks)}"
            assert not all(t == 0 for t in toks), f"{name}: all-zero output {toks}"
            if name != "m3073_dense":
                assert len(set(toks)) > 1, f"{name}: constant output {toks}"
            runs.append(tuple(toks))
        assert len(set(runs)) == 1, f"{name}: cold outputs diverged across {TRIALS} trials: {runs}"
