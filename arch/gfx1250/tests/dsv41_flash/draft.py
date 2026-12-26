# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""DSpark CPU oracle. State is separate from the backbone Cache."""

import argparse
from dataclasses import dataclass, field

import numpy as np
from golden import MODES, D, Golden, Trace
from golden_math import bf


@dataclass
class DraftCache:
    position: int = 0
    # Physical order, as in get_dspark_topk_idxs. Each stage has a distinct ring.
    windows: dict = field(default_factory=dict)

    def append(self, stage, rows):
        if stage not in self.windows:
            if self.position:
                raise ValueError("missing draft history")
            self.windows[stage] = np.zeros((128, 512), np.float32)
        ring = self.windows[stage]
        n = min(128, len(rows))
        end = self.position + len(rows)
        ring[np.arange(end - n, end) % 128] = rows[-n:]
        return ring[: min(128, end)]


def draft_ids(seed):
    return np.array([seed] + [128799] * 4, np.int64)


class Draft(Golden):
    def forward_spec(self, seed, taps, state):
        if taps.ndim != 2 or taps.shape[1] != 3 * D or not len(taps):
            raise ValueError("expected [sequence,15360] from layers 37, 38 and 39")
        start = state.position
        if start and len(taps) != 1:
            raise ValueError("draft expects one new main row after prefill")
        pos = np.arange(start, start + len(taps))
        noise_pos = np.arange(start + len(taps), start + len(taps) + 5)
        main = self.norm("draft.main_norm", self.linear("draft.main_proj", taps, D))
        ids = draft_ids(seed)
        emb = self.embedding("embed", ids, D)
        h = np.repeat(emb[:, None], 4, axis=1)
        pre = np.zeros((5, 4), np.float32)
        pre[:, 0] = 1
        self.trace("draft.expand", ids=ids, x=emb, y=h, pre=pre)

        for stage in range(40, 43):
            main_kv = self.window_kv(stage, main, pos, False)
            window = state.append(stage, main_kv)
            self.trace(f"l{stage}.main_window", positions=pos, kv=main_kv, y=window)
            if not start:
                continue

            def attend(x):
                _, q, kv = self.qkv(stage, x, noise_pos, False)  # noqa: B023
                # All queries see the entire noise block. Noise never enters the main ring.
                rows = np.concatenate([window, kv])  # noqa: B023
                valid = np.ones(len(rows), bool)
                self.trace(f"l{stage}.draft_gather", window=window, noise=kv, y=rows)  # noqa: B023
                return self.output_projection(stage, q, [(rows, valid)] * len(q), noise_pos, False)  # noqa: B023

            h, pre = self.block(stage, h, pre, attend)
        state.position += len(taps)
        if not start:
            return None
        hidden = self.collapse("draft.out", h, pre)
        base = self.head(self.norm("draft.norm", hidden))
        logits = base.copy()
        output = np.empty(6, np.int64)
        output[0] = seed
        markov = []
        for j in range(5):
            e = self.embedding("draft.markov.embed", output[j : j + 1], 256)
            bias = self.head(e, "draft.markov.head")
            logits[j] += bias[0]
            output[j + 1] = logits[j].argmax()
            markov.append(e)
            self.trace(
                f"draft.sample{j}", prev=output[j], base=base[j], bias=bias[0], logits=logits[j], y=output[j + 1]
            )
        features = np.concatenate([hidden, np.concatenate(markov)], axis=-1)
        scores = self.linear("draft.confidence", features, 1, "bf16", output_bf=False)[:, 0]
        self.trace("draft.output", hidden=hidden, ids=output, logits=logits, confidence=scores)
        return output, logits, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dump")
    p.add_argument("--match", default=r"^draft\.(sample|output)|\.draft_gather")
    p.add_argument("--mode", choices=MODES, default="ref")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--prompt-length", type=int, default=130)
    args = p.parse_args()
    if args.prompt_length < 1:
        p.error("prompt length must be positive")
    m = Draft(args.seed, Trace(args.dump, args.match), mode=args.mode)
    taps = bf(m.rand("taps", (args.prompt_length + 1, 3 * D)))
    s = DraftCache()
    initial = m.forward_spec(5, taps[:-1], s)
    assert initial is None and s.position == args.prompt_length
    saved = {i: v.copy() for i, v in s.windows.items()}
    out, logits, scores = m.forward_spec(81, taps[-1:], s)
    assert out.shape == (6,) and out[0] == 81 and s.position == len(taps)
    assert scores.shape == (5,) and logits.shape == (5, 129280)
    assert np.isfinite(logits).all() and np.isfinite(scores).all()
    np.testing.assert_array_equal(logits.argmax(-1), out[1:])
    for i in range(40, 43):
        changed = (s.windows[i] != saved[i]).any(-1)
        np.testing.assert_array_equal(np.flatnonzero(changed), [args.prompt_length % 128])
    print("PASS DSpark", s.position, "IDs", out, "confidence", scores, "trace count", m.trace.count)


if __name__ == "__main__":
    main()
