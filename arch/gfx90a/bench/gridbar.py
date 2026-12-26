# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gridbar.py build|check <job_dir> - grid barriers on MI250 / MI210 (gfx90a).

    make build/k_gridbar.bin
    python3 gridbar.py build jobs/gb
    KTEST_VRAM=1 PLASM_PROF=1 ../tests/ktest/ktest_remote.sh jobs/gb
    python3 gridbar.py check jobs/gb

Prints microseconds per barrier ((t(200 rounds) - t(0 rounds)) / 200, median
of 5 repeats) at 1, 2 and 4 wave64 workgroups per CU on one 104-CU GCD.
Checks the final counters / flags, payloads, stale reads and spin timeouts.
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg
from ktime import read_profile

HERE = Path(__file__).resolve().parent
MODES = [0, 3, 8, 11, 75, 139, 1024, 1091]
NWG = (104, 2 * 104, 4 * 104)
ROUNDS = 200
NAMES = {
    1: "rel",
    2: "acq",
    4: "sleep",
    8: "2lvl",
    64: "data-glc",
    128: "data-plain",
    1024: "flagbar",
}


def counters(nwg, mode, rounds):
    image = np.zeros(2048 + 512, np.uint32)
    image[2048 + nwg :] = 0xFFFFFFFF
    if mode & 1024:
        image[2048 : 2048 + nwg] = rounds
    elif mode & 8:
        image[:512:64] = rounds * (nwg // 8)
        image[512] = rounds * 8
    else:
        image[0] = rounds * nwg
    if mode & 192:
        image[1024 : 1024 + nwg] = rounds
    return image


def build(d):
    if int(os.environ.get("KTEST_REPS", "1")) != 1:
        raise ValueError("unset KTEST_REPS; each launch needs fresh counters")
    j = Job()
    k = j.blob((HERE / "build/k_gridbar.bin").read_bytes())
    cases = []
    for _ in range(5):
        for nwg in NWG:
            for mode in MODES:
                for nr in (0, ROUNDS):
                    c = j.buf(counters(nwg, mode, 0))
                    j.launch(k, Kernarg().ptr(c).u32(nr).u32(nwg).u32(mode), grid_x=nwg * 64, block_x=64, lds=0)
                    cases.append((nwg, mode, nr, c))
    j.write(f"{d}/job.bin")
    Path(f"{d}/cases.pkl").write_bytes(pickle.dumps(cases))


def check(d):
    cases = pickle.loads(Path(f"{d}/cases.pkl").read_bytes())
    out = Job.read(f"{d}/out.bin")
    records, dur = read_profile(f"{d}/plasm_prof.bin")
    if len(dur) != len(cases) or np.any(dur <= 0):
        raise ValueError("expected one positive CP duration per barrier test")
    t, ok, errors = {}, {}, {}
    for i, (nwg, mode, nr, c) in enumerate(cases):
        if records[i]["grid"] != nwg * 64 or records[i]["block"] != 64:
            raise ValueError("unexpected launch geometry in grid barrier profile")
        expected = counters(nwg, mode, nr)
        got = Job.view(out, c, np.uint32, len(expected))
        key = (nwg, mode)
        errors[key] = errors.get(key, 0) + int(got[768])
        ok[key] = ok.get(key, True) and np.array_equal(got, expected)
        t.setdefault((nwg, mode, nr), []).append(dur[i])
    for (nwg, mode), good in ok.items():
        us = (np.median(t[(nwg, mode, ROUNDS)]) - np.median(t[(nwg, mode, 0)])) / ROUNDS
        name = "+".join(v for b, v in NAMES.items() if mode & b) or "plain"
        extra = f"  errors {errors[(nwg, mode)]}"
        print(f"nwg {nwg:5d} mode {mode:4d} {name:22s} {us:7.3f} us/barrier  {'ok' if good else 'MISMATCH'}{extra}")
    if not all(ok.values()):
        raise SystemExit("grid barrier mismatch, stale data or timeout")


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]](sys.argv[2])
