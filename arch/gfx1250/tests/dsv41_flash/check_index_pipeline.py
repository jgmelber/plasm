# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU integration of layer 20 H32 -> block selection -> reindex -> top 512.
Compares native score arithmetic and BF16 rounding separately.
"""

import argparse
import struct
import tempfile
from pathlib import Path

import numpy as np
from check_h32_isa import Storage, build, wave
from golden_math import bf, candidate_mask, quant, select
from test_index_pages import Mapping, view
from test_select_cpu import BLOCKS, LIFT, compile_cpu, tree


def reference(q, k, w):
    dot = q @ k.T
    fp32 = (np.maximum(dot, 0) * w[:, None]).sum(axis=0)
    tp4 = bf(bf(np.maximum(bf(dot), 0) * w[:, None]).sum(axis=0))
    return fp32, tp4


def missing(a, b):
    return len(a) - len(np.intersect1d(a, b, assume_unique=True))


def stage(program, mem, records, max_tiles):
    bits = (max_tiles - 1).bit_length()
    args = mem.add(struct.pack("<QII", mem.add(b"".join(records)), bits, (1 << bits) - 1))
    for g in range(len(records) << bits):
        wave(program, mem, args, g)


def pipeline(program, mapping, run, prefix, rows, seed):
    rng = np.random.default_rng(seed)
    ends = np.arange(prefix + 1, prefix + rows + 1, dtype=np.uint32)
    n = int(ends[-1])
    pages = (n + 15) // 16
    capacity = pages + 37
    pids = rng.permutation(capacity).astype(np.uint32)[:pages]
    pool = view(pids, n, 1, capacity)
    dense, _ = mapping.tiles(pool)

    def draw(shape):
        return quant(bf(rng.standard_normal((*shape, 128), dtype=np.float32)), "index")

    k, kd, ks = draw((n,))
    data = np.zeros((capacity * 16, 64), np.uint8)
    scale = np.full((capacity * 16, 4), 127, np.uint8)
    rid = np.arange(n)
    pos = 16 * pids[rid >> 4] + (rid & 15)
    data[pos], scale[pos] = kd, ks
    q, qd, qs = draw((rows, 32))
    weight = bf(rng.standard_normal((rows, 32), dtype=np.float32) / 64)
    score = np.full((rows, len(dense) * 64), np.nan, np.float32)
    maxima = np.full((rows, len(dense) * 8), np.nan, np.float32)
    mem = Storage()
    record = struct.pack(
        "<9Q4IQ",
        *(mem.add(x) for x in (qd, qs, weight, data, scale, dense, score, ends)),
        0,
        rows,
        score.strides[0],
        (n + 7) // 8,
        maxima.strides[0],
        mem.add(maxima),
    )
    stage(program, mem, [record], len(dense))
    np.testing.assert_array_equal(maxima, score.reshape(rows, -1, 8).max(-1))
    assert len(mem.writes) == score.size + maxima.size
    q2, q2d, q2s = draw((rows, 32))
    w2 = bf(rng.standard_normal((rows, 32), dtype=np.float32) / 64)
    mem = Storage()
    key_ptr, scale_ptr = mem.add(data), mem.add(scale)
    work = []
    tasks = []
    for j, end in enumerate(map(int, ends)):
        assert np.isneginf(score[j, end:]).all()
        actual = score[j, :end]
        fp, tp4 = reference(q[j], k[:end], weight[j])
        np.testing.assert_allclose(actual, fp, atol=6e-6, rtol=2e-5)
        wins = tree(run, actual)[0]
        np.testing.assert_array_equal(wins, np.sort(select(actual, 512)))
        blocks, _, groups, _ = tree(run, maxima[j, : (end + 7) // 8], k=2048, flags=BLOCKS, pids=pids, from_maxima=True)
        mask = candidate_mask(actual)
        expected = np.flatnonzero(mask[::8])
        np.testing.assert_array_equal(blocks, expected)
        assert blocks[-1] == (end - 1) // 8
        nlive = (len(blocks) - 1) * 8 + (end - 1) % 8 + 1
        assert nlive == mask.sum()
        # Only padding can differ between device group emission and the C mapper.
        tiled = mapping.gather(pool, blocks)
        np.testing.assert_array_equal(groups[: len(blocks)], tiled.ravel()[: len(blocks)])
        logits = np.full(len(tiled) * 64, np.nan, np.float32)
        # Consume the device-produced groups directly. Use -1 for padded logical blocks.
        ids = np.pad(blocks, (0, -len(blocks) % 8), constant_values=-1)
        tasks.append(
            struct.pack(
                "<9Q4IQ",
                mem.add(q2d[j]),
                mem.add(q2s[j]),
                mem.add(w2[j]),
                key_ptr,
                scale_ptr,
                mem.add(groups),
                mem.add(logits),
                mem.add(ends[j : j + 1]),
                mem.add(ids),
                1,
                logits.nbytes,
                len(blocks),
                0,
                0,
            )
        )
        exact_mask = candidate_mask(tp4)
        work.append(
            (
                logits,
                mask,
                nlive,
                blocks,
                exact_mask,
                missing(wins, np.sort(select(tp4, 512))),
                missing(blocks, np.flatnonzero(exact_mask[::8])),
            )
        )
    stage(program, mem, tasks, max(len(item[0]) // 64 for item in work))
    assert len(mem.writes) == sum(item[0].size for item in work)
    for j, (logits, mask, nlive, blocks, exact_mask, d_key, d_block) in enumerate(work):
        assert np.isneginf(logits[nlive:]).all()
        ref, tp4 = reference(q2[j], k[: len(mask)], w2[j])
        np.testing.assert_allclose(logits[:nlive], ref[mask], atol=6e-6, rtol=2e-5)
        top = tree(run, logits[:nlive], blocks, flags=LIFT)[0]
        expected = np.flatnonzero(mask)[np.sort(select(logits[:nlive], 512))]
        np.testing.assert_array_equal(top, expected)
        exact = np.sort(select(np.where(exact_mask, tp4, -np.inf), 512))
        print(
            "PASS",
            len(mask),
            "visible,",
            nlive,
            "compacted, BF16 TP4 replacement counts",
            d_key,
            "/ 512 keys,",
            d_block,
            "/",
            len(blocks),
            "blocks,",
            missing(top, exact),
            "/ 512 reindex",
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", type=int, default=17021)
    ap.add_argument("--rows", type=int, default=2, choices=range(1, 7))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        p = build(Path(folder))
        m = Mapping(folder)
        run = compile_cpu(folder)
        pipeline(p, m, run, 510, 6, 4631)
        pipeline(p, m, run, a.prefix, a.rows, 675)


if __name__ == "__main__":
    main()
