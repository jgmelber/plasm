# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Opt-in four-device gfx1250 hardware regression test for FP8 probability rcp overflow.

Reproduces the all-zero token collapse observed on unpatched main for a 2,048-token
prompt in FP8 split-KV attention and verifies nonzero, non-constant, repeatable
16-token output with the reciprocal overflow guard applied.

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

PROMPT_2048 = [1500 + ((i * 29) % 15000) for i in range(2048)]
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


def test_fp8_prob_rcp_overflow_2048_tp4(tp4_engine_dir, tmp_path):  # noqa: F811
    model_dir = _require_model_dir()
    log_path = tmp_path / "srv_fp8_rcp_2048.log"
    trials = []
    with _run_server(tp4_engine_dir, model_dir, None, log_path) as url:
        for _ in range(TRIALS):
            _flush_cache(url)
            trials.append(_complete_16(url, PROMPT_2048))

    # Validate outputs after clean server drain so expected failures on unpatched main still verify rc/drain.
    runs = []
    for toks, meta in trials:
        assert meta["finish_reason"] == "length", f"unexpected finish_reason: {meta['finish_reason']!r}"
        assert meta["prompt_tokens"] == len(PROMPT_2048), f"unexpected prompt_tokens: {meta['prompt_tokens']!r}"
        assert meta["prefill_skipped_tokens"] == 0, f"expected cold trial, got skip={meta['prefill_skipped_tokens']!r}"
        assert len(toks) == MAX_TOKENS, f"expected {MAX_TOKENS} tokens, got {len(toks)}"
        assert not all(t == 0 for t in toks), f"degenerate all-zero output: {toks}"
        assert len(set(toks)) > 1, f"degenerate constant output: {toks}"
        runs.append(tuple(toks))
    assert len(set(runs)) == 1, f"cold 2048 outputs diverged across {TRIALS} trials: {runs}"
