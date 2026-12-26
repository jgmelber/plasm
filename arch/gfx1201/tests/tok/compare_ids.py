# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""compare_ids.py EXPECT.ids GOT.ids -> prints "equal/total first_diff"; exit 0 only on an exact match.
Equal = ids equal position by position; total = max(len(expect), len(got)). --plant: also checks that a copy of
EXPECT with one id changed is reported as a mismatch (the comparison's planted failure)."""

import sys


def load(p):
    return [int(x) for x in open(p).read().split()]


def cmp(a, b):
    n = max(len(a), len(b))
    eq = sum(1 for x, y in zip(a, b) if x == y)
    first = next((i for i in range(n) if i >= len(a) or i >= len(b) or a[i] != b[i]), -1)
    return eq, n, first


if __name__ == "__main__":
    a, b = load(sys.argv[1]), load(sys.argv[2])
    if "--plant" in sys.argv[3:]:
        bad = list(a)
        bad[len(bad) // 2] ^= 1
        assert cmp(a, bad)[2] >= 0, "planted mismatch not caught"
    eq, n, first = cmp(a, b)
    print("%d/%d %s" % (eq, n, "exact" if first < 0 else "first_diff=%d" % first))
    sys.exit(0 if first < 0 else 1)
