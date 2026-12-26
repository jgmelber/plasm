# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile Ergo serve dense BF16 GEMM images from the TEP4 Gluon core (tep4/gluon/dense_gemm.py).

    python3 build_dense.py OUT_DIR SHAPE:BM:BN:BK:NB:WARPS:SPLIT:WN:EPI[:PF] ...     (in a Triton 3.9 container)

SHAPE is qkv | wo | shup | shdn | router | l0up | l0dn | lmhead (per-GPU TP4 N, K of tep4/gluon/build_dense.py).
Writes OUT_DIR/<tag>.{hsaco,json,...}, then the plasm flat image OUT_DIR/plasm/<tag>.{bin,asm,inc}
(hsaco2plasm; needs an llvm-objdump that knows gfx1250, LLVM env, default /opt/rocm/llvm/bin).
The macro-asm import (plasm_asm.py, xcnt_fix.py) runs on the host: dense_import.py.
Runtime ints get odd example values so Triton does not specialize them.

Regenerating the engine's images (2026-12-21: rocm/fw-bringup-mlperf:gfx1250-atom-dsv41-pd-20261217, Triton 3.9.0;
no GPU needed, run it with --network none -e TRITON_ALWAYS_COMPILE=1):
  1. python3 build_dense.py OUT <every tag of dense_sel.json, as SHAPE:BM:BN:BK:NB:WARPS:SPLIT:WN:EPI>
  2. host: python3 dense_import.py OUT dense_sel.json   (kernels/k_cb_dense_*_ergo.asm, ergo_dense_sel.inc)
  3. make && make verify; time / check with tests/dense_gemm_bench.py --impl sel (and --impl cur for the old path)
"""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
TOOLS = ROOT / "arch" / "gfx1250" / "tools" / "gluon2plasm"
TEP4G = ROOT / "arch" / "gfx1250" / "engines" / "ergo" / "tep4" / "gluon"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TEP4G))

SHAPES = {
    "qkv": (2560, 8192),
    "wo": (8192, 2048),
    "shup": (2048, 8192),
    "shdn": (8192, 2048),
    "router": (256, 8192),
    "l0up": (8192, 8192),
    "l0dn": (8192, 8192),
    "lmhead": (65536, 8192),
}


def tag_of(shape, bm, bn, bk, nb, w, split, wn, epi, pf=0):
    return (
        f"ergo_sd_{shape}_e{epi}_m{bm}_n{bn}_k{bk}_b{nb}_w{w}_s{split}"
        + (f"_wn{wn}" if wn != 1 else "")
        + (f"_pf{pf}" if pf else "")
    )


def main():
    from compile_util import Ptr, compile_kernel, print_summary
    from dense_gemm import _ergo_dense_gemm

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    objdump = os.path.join(os.environ.get("LLVM", "/opt/rocm/llvm/bin"), "llvm-objdump")
    for c in sys.argv[2:]:
        f = c.split(":")
        shape = f[0]
        bm, bn, bk, nb, w, split, wn, epi = map(int, f[1:9])
        pf = int(f[9]) if len(f) > 9 else 0
        N, K = SHAPES[shape]
        o = {2: "fp32"}.get(epi, "bf16")
        args = {
            "Y": Ptr(o),
            "X": Ptr("bf16"),
            "W": Ptr("bf16"),
            "Inbox0": Ptr("bf16"),
            "Inbox1": Ptr("bf16"),
            "Inbox2": Ptr("bf16"),
            "Inbox3": Ptr("bf16"),
            "Part": Ptr("fp32"),
            "Cnt": Ptr("i32"),
            "M": 449,
            "rows_per_rank": 113,
            "N": N,
            "K": K,
            "EPI": epi,
            "BLOCK_M": bm,
            "BLOCK_N": bn,
            "BLOCK_K": bk,
            "NUM_BUFFERS": nb,
            "SPLIT_K": split,
            "GROUP_XCD": 1,
            "num_warps": w,
            "WARP_N_BITS": wn,
            "PF_DIST": pf,
        }
        tag = tag_of(shape, bm, bn, bk, nb, w, split, wn, epi, pf)
        try:
            _, s = compile_kernel(_ergo_dense_gemm, args, num_warps=w, out_dir=str(out), tag=tag)
            print_summary(s)
            print(f"    shared={s['shared']}", flush=True)
        except Exception as ex:  # noqa: BLE001
            print(f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:600]}", flush=True)
            continue
        subprocess.run(
            [
                sys.executable,
                str(TOOLS / "hsaco2plasm.py"),
                tag,
                "--build",
                str(out),
                "--out",
                str(out / "plasm"),
                "--objdump",
                objdump,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        print(f"IMPORTED {tag}", flush=True)


if __name__ == "__main__":
    main()
