#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""time_bf16x.py - VRAM timing of k_gemv_bf16 at the router shape.

  python3 time_bf16x.py build <job> [old_router]
  (host) KTEST_VRAM=1 PLASM_PROF=1 arch/gfx90a/tests/ktest/ktest_remote.sh test/dense/jobs/<job>
  python3 ../../../ktest/ktime.py test/dense/jobs/<job>/plasm_prof.bin

Each launch reads a disjoint region of the VRAM scratch pool.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ktest"))
from ktest import Job, Kernarg

BUILD = HERE.parents[2] / "engines" / "qwen4" / "build"
REPS = 6


def main():
    if sys.argv[3:] not in ([], ["old_router"]):
        raise SystemExit("expected old_router")
    rows, depth = 256, 2048
    job = Job()
    kernel = job.blob((BUILD / "k_gemv_bf16.bin").read_bytes())
    rng = np.random.default_rng(1)
    inputs = job.buf((rng.standard_normal(4 * depth) * 0.1).astype(np.float32))
    output = job.buf(4 * rows * 4)
    for _ in range(REPS):
        weights = job.scratch(rows * depth * 2)
        args = Kernarg().ptr(output).ptr(weights).ptr(inputs).u32(rows).u32(depth).u32(1024).u32(8192).u32(4)
        job.launch(kernel, args, grid_x=rows * 64, block_x=64)
    out = HERE / "jobs" / sys.argv[2]
    job.write(out / "job.bin")
    print(f"wrote {out}/job.bin: {len(job.launches)} launches; rows: old_router")


if __name__ == "__main__":
    main()
