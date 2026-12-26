# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Verify rollback and all five noncausal attention rows on shuffled pages."""

import ctypes as ct

import numpy as np


class Advance(ct.Structure):
    _fields_ = [
        (k, ct.c_void_p)
        for k in ["runs", "candidates", "target", "ptr", "ids", "take", "nxt", "dest", "pos", "pp", "pi", "ep", "ei"]
    ]
    _fields_ += [("batch", ct.c_uint), ("rows", ct.c_uint)]


def advance(sim, cases=None):
    rng = np.random.default_rng(391)
    guard = np.uint32(0xEEEEEEEE)
    total = 0
    standard = cases is None
    if standard:
        cases = [1, 2, 7, 16] * 9
    for repetition, batch in enumerate(cases):
        width = rng.integers(1, 7, batch)
        if standard:
            if repetition < 12 or repetition % 4 == 3:
                width.fill(6)
        elif repetition % 4 < 2:
            width.fill(6)
            if batch == 192:
                width[64:] = 5
        assert sum(width) <= 1024
        m = int(sum(width))
        lengths = rng.choice([0, 1, 15, 124, 127, 128, 129, 4095, 1048555], batch)
        if not standard and repetition % 4 == 1:
            lengths.fill(1048555)
        target = rng.integers(0, 129280, m, dtype=np.uint32)
        drafts = np.empty(m, np.uint32)
        runs = []
        accepted, nxt, dest, pos, pp, pi, ep, ei = [], [], [], [], [0], [], [0], []
        slots = rng.permutation(10 * batch).reshape(batch, 10)
        swa, ptr = [], [0]
        for b, (w, start) in enumerate(zip(width, lengths)):
            first = len(dest)
            cut = 1 + (b + repetition // 2) % w
            forced = cut if repetition % 2 else 0
            runs.append((first, start, w, forced))
            drafts[first] = 128799
            drafts[first + 1 : first + w] = target[first : first + w - 1]
            if forced and w > 1:
                drafts[first + 1] ^= 1
            elif cut < w:
                drafts[first + cut] ^= 1

            def physical(j):
                return 16 * slots[b, (j // 16) % 10] + j % 16  # noqa: B023

            for j in range(w):
                end = start + j + 1
                swa.extend(physical(t) for t in range(max(0, end - 128), end))
                ptr.append(len(swa))
                dest.append(physical(end - 1) if j < cut else 0xFFFFFFFF)
            accepted.append(cut)
            nxt.extend([target[first + cut - 1]] + [128799] * 5)
            end = start + cut
            for j in range(5):
                pos.append(end + j)
                pi.extend(physical(t) for t in range(max(0, end - 128), end))
                pp.append(len(pi))
                ei.extend(range(b * 5, b * 5 + 5))
                ep.append(len(ei))
            total += 1
        arrays = [np.array(v, np.uint32) for v in (runs, drafts, target, ptr, swa)]
        refs = [np.array(v, np.uint32) for v in (accepted, nxt, dest, pos, pp, pi, ep, ei)]
        out = [np.full(len(v) + 1, guard, np.uint32) for v in refs]
        args = Advance(*(v.ctypes.data for v in arrays + out), batch, m)
        sim(4, ct.byref(args), batch + 1)
        for got, expected in zip(out, refs):
            np.testing.assert_array_equal(got[:-1], expected)
            assert got[-1] == guard
    return total
