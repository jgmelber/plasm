# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compile the Ergo serve prefill attention (attn_pf.py) for gfx1250 and import it as a plasm image.

    python3 build_attn_pf.py [BQ:TILE_N:BUFS:WARPS ...]      (default: the production config)

Writes <serve>/build/gluon/<tag>.{hsaco,s,json,...}; then, with --import (needs nasm and an llvm-objdump
that knows gfx1250), <serve>/build/<tag>.bin + .inc. Example values for the runtime ints are odd so Triton
does not specialize them (1 -> constexpr, multiples of 16 -> divisibility hints).
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE = HERE.parent
ROOT = HERE.parents[5]
TOOLS = ROOT / "arch" / "gfx1250" / "tools" / "gluon2plasm"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(HERE))

PROD = ["16:64:2:4"]


import os

DEBUG = int(os.environ.get("PF_DEBUG", "0"))
PAD = int(os.environ.get("PF_PAD", "1"))
FASTP = int(os.environ.get("PF_FASTP", "0"))


def tag_of(bq, tn, nb, nw):
    return (
        f"ergo_attn_pf_fp8_q{bq}_n{tn}_b{nb}_w{nw}"
        + ("" if PAD else "_nopad")
        + ("_fp" if FASTP else "")
        + (f"_dbg{DEBUG}" if DEBUG else "")
    )


def compile_one(bq, tn, nb, nw, out):
    from attn_pf import ergo_attn_pf_fp8
    from compile_util import Ptr, compile_kernel, print_summary

    args = {
        "O_ptr": Ptr("fp32", big=True),
        "ml_ptr": Ptr("fp32"),
        "q_ptr": Ptr("fp32"),
        "k_ptr": Ptr("fp8e4nv", big=True),
        "v_ptr": Ptr("fp8e4nv", big=True),
        "ks_ptr": Ptr("fp32", big=True),
        "vs_ptr": Ptr("fp32", big=True),
        "bt_ptr": Ptr("i32"),
        "tiles_ptr": Ptr("i32"),
        "n_pages": 1001,
        "mpr": 1001,
        "window": 3,
        "M_total": 1001,
        "n_splits": 3,
        "NQ": 16,
        "NKV": 2,
        "D": 128,
        "BLOCK_Q": bq,
        "TILE_N": tn,
        "NUM_BUFFERS": nb,
        "num_warps": nw,
        "DEBUG": DEBUG,
        "PAD_LDS": PAD,
        "FASTP": FASTP,
    }
    tag = tag_of(bq, tn, nb, nw)
    _, s = compile_kernel(ergo_attn_pf_fp8, args, num_warps=nw, out_dir=str(out), tag=tag, waves_per_eu=1)
    print_summary(s)
    print("    kernargs:", [(n, o, sz) for n, o, sz, _ in s["kernargs"]])
    return tag


def import_one(tag, out, objdump):
    subprocess.run(
        [
            sys.executable,
            str(TOOLS / "hsaco2plasm.py"),
            tag,
            "--build",
            str(out),
            "--out",
            str(SERVE / "build"),
            "--objdump",
            objdump,
        ],
        check=True,
    )


if __name__ == "__main__":
    av = sys.argv[1:]
    do_import = "--import" in av
    objdump = "/opt/rocm/llvm/bin/llvm-objdump"
    if "--objdump" in av:
        objdump = av[av.index("--objdump") + 1]
        av = [a for a in av if a not in ("--objdump", objdump)]
    only_import = "--import-only" in av
    cfgs = [a for a in av if not a.startswith("--")] or PROD
    out = SERVE / "build" / "gluon"
    for c in cfgs:
        bq, tn, nb, nw = map(int, c.split(":"))
        tag = tag_of(bq, tn, nb, nw)
        if not only_import:
            try:
                compile_one(bq, tn, nb, nw, out)
            except Exception as ex:  # noqa: BLE001
                e = ex
                while e.__cause__ is not None or e.__context__ is not None:
                    e = e.__cause__ or e.__context__
                print(
                    f"== {tag}: FAILED {type(ex).__name__}: {str(ex)[:1500]}\n   root: {type(e).__name__}: {str(e)[:800]}"
                )
                continue
        if do_import or only_import:
            import_one(tag, out, objdump)
