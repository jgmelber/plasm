# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Differential test: C cs_schedule_probs vs a numpy reference of the DSpark prefix scheduler
# (early_stop=True, no STS).
import struct
import subprocess
import sys

import numpy as np

f32 = np.float32


def atom_ref(conf, sps):
    R, gamma = conf.shape
    c = np.clip(conf.astype(f32), f32(1e-6), f32(1 - 1e-6))
    a = np.cumprod(c, axis=1, dtype=f32)
    flat = a.reshape(-1)
    N = R * gamma
    req = np.repeat(np.arange(R), gamma)
    order = np.lexsort((np.arange(N), -flat))  # descending, ties by index (torch.sort is unstable)
    sv = flat[order]
    sreq = req[order]
    last = sps.shape[0] - 1
    m = np.arange(N + 1)
    tau = f32(R) + np.concatenate([np.zeros(1, f32), np.cumsum(sv, dtype=f32)]).astype(f32)
    B = np.minimum(R + m, last)
    theta = (tau * sps[B]).astype(f32)
    noninc = theta[1:] <= theta[:-1]
    m_star = int(np.argmax(noninc)) if noninc.any() else N
    ell = np.zeros(R, np.int64)
    np.add.at(ell, sreq, (np.arange(N) < m_star).astype(np.int64))
    return ell


def sps_model(n, fixed_us, expert_us):
    b = np.arange(n, dtype=np.float64)
    return (1e6 / (fixed_us + expert_us * 384 * (1 - (1 - 6 / 384) ** b))).astype(f32)


rng = np.random.default_rng(1219)
cases, refs = [], []
for t in range(6000):
    R = int(rng.integers(1, 65))
    kind = t % 4
    if kind == 0:
        conf = rng.uniform(0, 1, (R, 5))
    elif kind == 1:
        conf = rng.beta(5, 1.5, (R, 5))  # mostly confident drafts
    elif kind == 2:
        conf = 1 / (1 + np.exp(-rng.normal(1.5, 2.5, (R, 5))))  # logits
    else:
        conf = rng.uniform(0, 1, (R, 5))
        conf[rng.uniform(size=(R, 5)) < 0.1] = rng.choice([0.0, 1.0, np.nan])
    conf = conf.astype(f32)
    n = int(rng.choice([1025, 64, 7]))
    if t % 3 == 0:
        sps = sps_model(n, 380.0, 10.83)
    elif t % 3 == 1:
        sps = sps_model(n, float(rng.uniform(50, 3000)), float(rng.uniform(1, 30)))
    else:
        sps = np.sort(rng.uniform(0.1, 1, n)).astype(f32)[::-1].copy()
    base = 0 if t % 2 == 0 else int(rng.integers(0, 400))  # odd cases: prefill rows already in the step
    # B = base + R + m equals the plain schedule with the table shifted by base (clamped to its last entry)
    shifted = sps[np.minimum(np.arange(n) + base, n - 1)]
    ref = atom_ref(np.nan_to_num(conf, nan=0.0) if kind == 3 else conf, shifted)  # C maps NaN to 1e-6 like 0
    cases.append(struct.pack("<II", R, base) + conf.tobytes() + struct.pack("<I", n) + sps.tobytes())
    refs.append(ref)
out = subprocess.run([sys.argv[1]], input=b"".join(cases), capture_output=True)  # noqa: PLW1510
if out.returncode:
    print("FAIL cli rc", out.returncode)
    sys.exit(1)
got = np.frombuffer(out.stdout, np.uint32)
pos = 0
bad = 0
hist = np.zeros(6, np.int64)
for i, ref in enumerate(refs):
    g = got[pos : pos + len(ref)]
    pos += len(ref)
    if len(g) != len(ref) or (g != ref).any():
        bad += 1
        if bad <= 3:
            print("FAIL case", i, "C", g[:12], "ref", ref[:12])
    hist += np.bincount(ref, minlength=6)
if pos != len(got) or bad:
    print("FAIL", bad, "cases differ")
    sys.exit(1)
# behaviour: with the c16 model, confident drafts get full width, weak ones are cut
sps = sps_model(1025, 380.0, 10.83)
hi = atom_ref(np.full((16, 5), 0.95, f32), sps)
lo = atom_ref(np.full((16, 5), 0.2, f32), sps)
if hi.min() != 5 or lo.max() > 1:
    print("FAIL behaviour", hi, lo)
    sys.exit(1)
# with ~256 prefill rows in the step nearly every expert is read anyway: weak drafts get longer widths
lo_mixed = atom_ref(np.full((16, 5), 0.2, f32), sps[np.minimum(np.arange(1025) + 256, 1024)])
if lo_mixed.min() <= lo.max():
    print("FAIL mixed-step behaviour", lo_mixed, lo)
    sys.exit(1)
print("CONF_SCHED_OK %d cases, ell histogram %s" % (len(refs), hist.tolist()))
