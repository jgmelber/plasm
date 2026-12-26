# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ref_select.py - float64 / exact references for k_qsa_score and k_qsa_topk (stdlib only).

llama.cpp v1.1.1 (1579b025) semantics, HIP backend (the one llama-server runs on the Halo):
  scores  : ggml_lightning_indexer (ggml-cpu/ops.cpp ggml_compute_forward_lightning_indexer and
            ggml-cuda/lightning-indexer.cu): sum_h max(q_h . k, 0) * w + mask, w = f32(1/sqrt(128)),
            mask 0 for visible pools (c < nv of the row) and -inf otherwise.
  top-k   : ggml_cuda_op_top_k (ggml-cuda/top-k.cu): HIP has no CUB, so ncols <= 1024 -> bitonic argsort
            (argsort.cu k_argsort_f32_i32, DESC) and the first k entries; ncols > 1024 -> top_k_radix_*.
  live    : build_qsa_sel keeps a picked pool when its score is finite (clamp(score + 1, 0, 1)).
"""

import struct

from qsa_common import IDX_SCALE, nv_of

NEG_INF = float("-inf")
TOPB = 512


def okey(v):
    """top_k_float_to_ordered: bits ^ (sign ? 0xffffffff : 0x80000000) of the f32 value v"""
    b = struct.unpack("<I", struct.pack("<f", v))[0]
    return b ^ (0xFFFFFFFF if b >> 31 else 0x80000000)


# ---------------------------------------------------------------- scores
def score_ref(q, keys, pos0, nrows, nv_max):
    """float64 scores. q[b][h] = 128 floats (f32 values), keys[c] = 128 floats (f16 values).
    Returns (scores[b][c], bound[b][c]): bound is the worst-case f32 error of the kernel's arithmetic
    (sequential fma over 128 dims: |err| <= 129 u sum|q k| per head, then 4 fmas with w, u = 2^-24)."""
    u = 2.0**-24
    sc, bd = [], []
    for b in range(nrows):
        nvb = nv_of(pos0 + b)
        row, brow = [], []
        for c in range(nv_max):
            k = keys[c]
            if c >= nvb:
                row.append(NEG_INF)
                brow.append(0.0)
                continue
            s = 0.0
            e = 0.0
            for h in range(4):
                prods = list(map(float.__mul__, q[b][h], k))
                d = sum(prods)
                s += max(d, 0.0) * IDX_SCALE
                e += 130 * u * sum(map(abs, prods)) * IDX_SCALE
            row.append(s)
            brow.append(e + 8 * u * s + 1e-30)
        sc.append(row)
        bd.append(brow)
    return sc, bd


# ---------------------------------------------------------------- top-k, llama transliterations
def next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


def bitonic_llama(x, ncols):
    """argsort.cu k_argsort_f32_i32<DESC> for one row: x[c] for c < ncols; returns dst_row[0:ncols]"""
    pad = next_pow2(ncols)
    dst = list(range(pad))
    k = 2
    while k <= pad:
        j = k // 2
        while j > 0:
            for col in range(pad):  # bitonic_step, owner = lower index
                ixj = col ^ j
                if ixj <= col:
                    continue
                if (col & k) == 0:
                    if dst[col] >= ncols or (dst[ixj] < ncols and x[dst[col]] < x[dst[ixj]]):
                        dst[col], dst[ixj] = dst[ixj], dst[col]
                else:
                    if dst[ixj] >= ncols or (dst[col] < ncols and x[dst[col]] > x[dst[ixj]]):
                        dst[col], dst[ixj] = dst[ixj], dst[col]
            j //= 2
        k *= 2
    return dst[:ncols]


def radix_llama(x, k):
    """top_k_radix_init/histogram/select/gather over all columns of x: returns (threshold, rank, ids)"""
    keys = [okey(v) for v in x]
    prefix, mask, rank = 0, 0, k
    for shift in (24, 16, 8, 0):
        hist = [0] * 256
        for key in keys:
            if (key & mask) == prefix:
                hist[(key >> shift) & 255] += 1
        b = 255
        while b > 0 and hist[b] < rank:
            rank -= hist[b]
            b -= 1
        prefix |= b << shift
        mask |= 255 << shift
    greater = [c for c, key in enumerate(keys) if key > prefix]
    ties = [c for c, key in enumerate(keys) if key == prefix][:rank]
    assert len(greater) == k - rank, (len(greater), k, rank)
    return prefix, rank, sorted(greater + ties)


def row_values(srow, nv, ncols):
    """llama's score row as top-k sees it: the score for visible pools, -inf for the masked and padded ones"""
    return [srow[c] if c < nv else NEG_INF for c in range(ncols)]


def select_ref(srow, r, ncols):
    """selection header and ids for row position r from its scores (exact, given the scores):
    returns (n_live, nv, mode, thr_key, ids ascending)"""
    nv = nv_of(r)
    if nv <= TOPB:
        return nv, nv, 0, 0, []
    x = row_values(srow, nv, ncols)
    ntop = min(ncols, TOPB)
    if ncols <= 1024:
        dst = bitonic_llama(x, ncols)
        ids = sorted(i for i in dst[:ntop] if x[i] != NEG_INF)
        return len(ids), nv, 1, 0, ids
    thr, _rank, ids = radix_llama(x, ntop)
    ids = [i for i in ids if x[i] != NEG_INF]
    return len(ids), nv, 2, thr, ids
