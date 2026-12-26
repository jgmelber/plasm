#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_qsa_seq_cpu.py - CPU check of the QSA host invariant (qwen4_ctx.inc section 2), stdlib only.

Plasm keeps the indexer state append-only and position-indexed: raw key IK[p] is written when position p is
(re)computed, and the pooled key of block j is recomputed whenever position 4j+3 is (re)written. MTP verify
writes B positions at once and a rejection rolls the sequence back by simply rewriting later positions; there is
no checkpoint of IK/IP. This simulates random decode/verify/rollback histories and checks, for every row the
engine computes, that its visible blocks, pooled keys, selection and kept cells equal llama.cpp's semantics
computed from scratch on the accepted sequence (llama re-pools stale blocks after seq_rm, see
llama-memory-hybrid-idx.cpp kpool_build_state). Small shapes (key dim 8, top blocks 8) so sparse rows appear
early; the rules do not depend on the sizes. A planted defect (pool a block only the first time it completes) must be caught."""

import random
import sys

DIM = 8
TOPB = 8  # stands in for 512
KPOOL = 4


def raw_key(tok, p):
    """deterministic raw key of the token at position p (depends on the token, so a rejected draft differs)"""
    r = random.Random(tok * 1000003 + p)
    return [round(r.uniform(-1, 1), 3) for _ in range(DIM)]


def pooled(keys4, j):
    s = [sum(c) / 4.0 for c in zip(*keys4)]
    return [v * (1 + j % 3) for v in s]  # stands in for norm + rope at 4j (any fixed function of j)


def select(q, pools, nv):
    sc = [(max(sum(a * b for a, b in zip(q, pools[j])), 0.0), j) for j in range(nv)]
    if nv <= TOPB:
        return list(range(nv))
    sc.sort(key=lambda t: (-t[0], t[1]))  # radix rule: larger first, ties by lower block
    return sorted(j for _, j in sc[:TOPB])


def kept(r, blocks):
    nv = (r + 1) >> 2
    if nv <= TOPB:
        return list(range(r + 1))
    return [4 * j + i for j in blocks for i in range(4)] + list(range(4 * nv, r + 1))


def llama_row(seq, r):
    """llama.cpp from scratch: keys of the accepted tokens seq[0..r], pools of complete blocks"""
    keys = [raw_key(seq[p], p) for p in range(r + 1)]
    nv = (r + 1) >> 2
    pools = [pooled(keys[4 * j : 4 * j + 4], j) for j in range(nv)]
    q = raw_key(seq[r] + 7, r)
    return kept(r, select(q, pools, nv))


class Plasm:
    def __init__(self, n, plant=False):
        self.ik = [None] * n
        self.ip = [None] * (n // 4)
        self.plant = plant

    def launch(self, toks, p0):
        """one k_qsa_iprep launch for rows p0.., then the per-row selection"""
        for b, t in enumerate(toks):
            self.ik[p0 + b] = raw_key(t, p0 + b)
        for b in range(len(toks)):
            p = p0 + b
            if (p & 3) == 3 and not (self.plant and self.ip[p >> 2] is not None):
                j = p >> 2
                self.ip[j] = pooled(self.ik[4 * j : 4 * j + 4], j)
        rows = []
        for b, t in enumerate(toks):
            r = p0 + b
            nv = (r + 1) >> 2
            q = raw_key(t + 7, r)
            rows.append(kept(r, select(q, self.ip, nv)))
        return rows


def run(seed, plant):
    rnd = random.Random(seed)
    n = 400
    eng = Plasm(n + 8, plant)
    seq = []  # accepted tokens
    checked = 0
    while len(seq) < n:
        p0 = len(seq)
        B = rnd.choice([1, 4, 4, 6])
        toks = [rnd.randrange(50) for _ in range(B)]
        rows = eng.launch(toks, p0)
        # the verify accepts the first k+1 rows (row 0 always); only accepted rows' results are used
        k = rnd.randrange(B) if B > 1 else 0
        for b in range(k + 1):
            want = llama_row(seq + toks[: b + 1], p0 + b)
            if rows[b] != want:
                return False, checked, p0 + b
            checked += 1
        seq += toks[: k + 1]
    return True, checked, None


def main():
    ok_all = True
    total = 0
    for seed in range(40):
        ok, n, where = run(seed, plant=False)
        total += n
        if not ok:
            print(f"FAIL seed {seed}: row at position {where} differs from llama's selection")
            ok_all = False
    caught = sum(1 for seed in range(40) if not run(seed, plant=True)[0])
    print(
        f"rows checked {total}, all equal llama's from-scratch selection: {ok_all}; "
        f"planted defect (pool a block only once) caught in {caught}/40 histories"
    )
    if not ok_all or caught == 0:
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
