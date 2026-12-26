#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_attn_cpu.py - CPU-only checks of the QSA attention reference and of k_qsa_attn's cell walk, chunk split
and merge (float64), each with a planted failure that the check must catch. Runs anywhere (stdlib)."""

import math
import operator
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_attn as R
from qsa_common import ATTN_SCALE, kept_cells, nv_of

fails = []


def expect(name, ok, plant_ok):
    """ok: the real check passes; plant_ok: the same check on planted bad data passes (must be False)"""
    status = "PASS" if ok and not plant_ok else "FAIL"
    print(f"{status} {name} (check {'ok' if ok else 'BAD'}, planted failure {'NOT caught' if plant_ok else 'caught'})")
    if status != "PASS":
        fails.append(name)


def close(a, b, tol):
    return max(abs(x - y) for x, y in zip(a, b)) <= tol


rnd = random.Random(7)


def rand_blocks(nv):
    return sorted(rnd.sample(range(nv), 512))


def synth(seed):
    return lambda c, g: R.kv_row(seed, c, g)


# 1. reference vs brute force: all cells 0..r, -inf mask on the cells not kept
def brute_head(q, r, keep, kf, vf, g, scale):
    logits = []
    for c in range(r + 1):
        logits.append(scale * sum(map(operator.mul, q, kf(c, g))) if c in keep else -math.inf)
    m = max(logits)
    w = [math.exp(x - m) if x != -math.inf else 0.0 for x in logits]
    s = sum(w)
    o = [0.0] * 256
    for c in range(r + 1):
        if w[c]:
            v = vf(c, g)
            o = [a + w[c] * b for a, b in zip(o, v)]
    return [a / s for a in o]


kf, vf = synth(11), synth(12)
q = [rnd.uniform(-4, 4) for _ in range(256)]
for r in (300, 2054):
    blocks = rand_blocks(nv_of(r)) if nv_of(r) > 512 else []
    cells = kept_cells(r, blocks)
    kr = {c: kf(c, 1) for c in cells}
    vr = {c: vf(c, 1) for c in cells}
    ref = R.attn_head(q, cells, kr, vr, ATTN_SCALE)
    keep = set(cells)
    bf = brute_head(q, r, keep, kf, vf, 1, ATTN_SCALE)
    keep_bad = set(cells[:-1])  # planted: one kept cell dropped from the mask
    bf_bad = brute_head(q, r, keep_bad, kf, vf, 1, ATTN_SCALE)
    expect(f"reference == brute-force masked softmax, r={r}", close(ref, bf, 1e-12), close(ref, bf_bad, 1e-12))


# 2. dense rows: every r <= 2050 keeps all cells 0..r; r = 2051 is the first sparse row
def dense_ok(rule):
    for r in range(2060):
        nv = nv_of(r)
        is_dense = rule(nv)
        want = r <= 2050
        if is_dense != want:
            return False
        if is_dense and kept_cells(r, []) != list(range(r + 1)):
            return False
    return True


expect("dense iff r <= 2050, all cells kept", dense_ok(lambda nv: nv <= 512), dense_ok(lambda nv: nv <= 511))


# 3. sparse lists: 2048 block cells + the tail 4*nv..r, distinct, blocks below 4*nv
def sparse_ok(cells, r, blocks):
    nv = nv_of(r)
    tail = (r + 1) & 3
    return (
        len(cells) == 2048 + tail
        and len(set(cells)) == len(cells)
        and cells[2048:] == list(range(4 * nv, r + 1))
        and all(c < 4 * nv for c in cells[:2048])
        and sorted({c >> 2 for c in cells[:2048]}) == blocks
    )


ok = bad = True
for r in (2051, 2052, 2053, 2054, 4095, 16383, 131071, 1048575):
    blocks = rand_blocks(nv_of(r))
    cells = kept_cells(r, blocks)
    ok &= sparse_ok(cells, r, blocks)
    bad &= sparse_ok(
        cells[:2048] + [c + 1 for c in cells[2048:]] + ([4 * nv_of(r) + 7] if (r + 1) & 3 == 0 else []), r, blocks
    )
expect("sparse kept cells = 512 blocks + tail (r = 2051..2054, 4095, 16383, 131071, 1048575)", ok, bad)


# 4. the kernel's walk (chunk, group of 4, modes) gives exactly kept_cells, with ceil(n/64) <= 33 chunks
def kernel_cells_bad(r, blocks):
    c = R.kernel_cells(r, blocks)
    nv = nv_of(r)
    return [x + 1 if x >= 4 * nv and nv > 512 else x for x in c] if nv > 512 and (r + 1) & 3 else c[:-1]


ok = bad = True
rs = list(range(70)) + list(range(2040, 2070)) + [4095, 4096, 16383, 131071, 1048575]
for r in rs:
    blocks = rand_blocks(nv_of(r)) if nv_of(r) > 512 else []
    want = kept_cells(r, blocks)
    nch = R.n_chunks_of(r)
    ok &= R.kernel_cells(r, blocks) == want and nch == (len(want) + 63) // 64 and nch <= R.NCH
    bad &= kernel_cells_bad(r, blocks) == want
expect(f"kernel cell walk == kept cells, chunks <= 33 ({len(rs)} rows)", ok, bad)

# 5. chunked split + log2-domain merge (float64) == the direct formula
for r in (200, 2054):
    blocks = rand_blocks(nv_of(r)) if nv_of(r) > 512 else []
    cells = kept_cells(r, blocks)
    kr = {c: kf(c, 0) for c in cells}
    vr = {c: vf(c, 0) for c in cells}
    d = R.attn_head(q, cells, kr, vr, ATTN_SCALE)
    ch = R.chunked_head(q, cells, kr, vr, ATTN_SCALE)
    chb = R.chunked_head(q, cells, kr, vr, ATTN_SCALE, rescale=False)  # planted: no alpha rescale
    expect(f"chunked online softmax + merge == direct, r={r}", close(d, ch, 1e-12), close(d, chb, 1e-12))

# 6. f32 model of the kernel vs float64: the error that sizes check_attn's bound
r = 2054
blocks = rand_blocks(nv_of(r))
cells = kept_cells(r, blocks)
kr = {c: kf(c, 0) for c in cells}
vr = {c: vf(c, 0) for c in cells}
d = R.attn_head(q, cells, kr, vr, ATTN_SCALE)
e = R.f32_head(q, cells, kr, vr, ATTN_SCALE)
err = max(abs(a - b) for a, b in zip(d, e))
mag = max(abs(a) for a in d)
print(f"INFO f32 model vs float64, r={r} ({len(cells)} cells): max abs err {err:.3e}, max |out| {mag:.3e}")
eb = R.f32_head(q, cells[:-1], kr, vr, ATTN_SCALE)  # planted: the last tail cell missing
errb = max(abs(a - b) for a, b in zip(d, eb))
print(f"INFO planted (one cell dropped) error {errb:.3e}")
expect(
    "f32 model error within check_attn's bound (abs 2e-6 + rel 1e-5)", err < 2e-6 + 1e-5 * mag, errb < 2e-6 + 1e-5 * mag
)

print("ALL CPU ATTN CHECKS PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
