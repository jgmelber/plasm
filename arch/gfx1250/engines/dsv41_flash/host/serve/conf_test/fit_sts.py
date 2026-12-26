# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Fit DSpark STS temperatures (one per draft position) from a --conf-log file.
# Record (28 B): 5 float32 confidence logits of a draft, uint32 width (verify rows incl. the anchor),
# uint32 kept (inputs kept incl. the anchor). Draft position j was verified iff j < width - 1; it was
# accepted iff j < kept - 1; positions after the first rejection are not observed.
# c_j = sigmoid(z_j / T_j) is the probability that position j is accepted given all earlier ones were
# (survival = cumprod(c)). Each T_j minimizes the Bernoulli NLL of its observed events (grid search,
# order preserving). Usage: fit_sts.py LOG  -> prints "--conf-temps a,b,c,d,e" and a table.
#        fit_sts.py --selftest
import sys

import numpy as np

REC = np.dtype([("z", "<f4", 5), ("width", "<u4"), ("kept", "<u4")])
GRID = np.exp(np.linspace(np.log(0.05), np.log(20.0), 801))


def events(rec):
    z, w, k = rec["z"].astype(np.float64), rec["width"].astype(np.int64), rec["kept"].astype(np.int64)
    out = []
    for j in range(5):
        seen = (j < w - 1) & (j <= k - 1)  # verified and not past the first rejection
        acc = j < k - 1
        out.append((z[seen, j], acc[seen].astype(np.float64)))
    return out


def nll(zj, yj, t):
    x = zj / t
    return float(np.sum(np.logaddexp(0, -x) * yj + np.logaddexp(0, x) * (1 - yj)))


def ece(p, y, bins=10):
    if not len(p):
        return float("nan")
    b = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for i in range(bins):
        m = b == i
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def fit(rec):
    temps, rows = [], []
    for j, (zj, yj) in enumerate(events(rec)):
        if len(yj) < 50 or yj.min() == yj.max():
            temps.append(1.0)  # too few events, or no rejections / no accepts: keep T = 1
            rows.append((j, len(yj), float(yj.mean()) if len(yj) else float("nan"), 1.0, float("nan"), float("nan")))
            continue
        t = float(GRID[int(np.argmin([nll(zj, yj, g) for g in GRID]))])
        temps.append(t)
        rows.append(
            (j, len(yj), float(yj.mean()), t, ece(1 / (1 + np.exp(-zj)), yj), ece(1 / (1 + np.exp(-zj / t)), yj))
        )
    return temps, rows


def selftest():
    rng = np.random.default_rng(7)
    true_t = np.array([0.5, 0.8, 1.0, 1.7, 3.0])
    n = 160000
    rec = np.zeros(n, REC)
    rec["z"] = rng.normal(1.0, 2.0, (n, 5)).astype(np.float32)
    rec["width"] = rng.integers(1, 7, n)
    p = 1 / (1 + np.exp(-rec["z"].astype(np.float64) / true_t))
    acc = rng.uniform(size=(n, 5)) < p
    first_rej = np.where(acc.all(axis=1), 5, np.argmin(acc, axis=1))  # first rejected position (5 = none)
    rec["kept"] = np.minimum(first_rej, rec["width"].astype(np.int64) - 1) + 1
    temps, _ = fit(rec)
    err = np.abs(np.array(temps) / true_t - 1)
    if err.max() > 0.12:
        print("FAIL fit", np.round(temps, 3), "want", true_t)
        sys.exit(1)
    rec["kept"] = rec["width"]  # mutant: no rejections ever -> must not pass silently
    t2, _ = fit(rec)
    if t2 != [1.0] * 5:
        print("FAIL degenerate data not detected", t2)
        sys.exit(1)
    print("FIT_STS_OK recovered", np.round(temps, 3), "true", true_t.tolist())


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
        sys.exit(0)
    rec = np.fromfile(sys.argv[1], REC)
    temps, rows = fit(rec)
    print("records %d" % len(rec))
    print("pos  events  accept   T     ECE(T=1)  ECE(T)")
    for j, n, a, t, e0, e1 in rows:
        print("%3d %7d  %6.3f  %5.2f   %6.3f   %6.3f" % (j, n, a, t, e0, e1))
    print("--conf-temps " + ",".join("%.3f" % t for t in temps))
