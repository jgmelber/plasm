# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ergo serve dense BF16 GEMMs on krun: correctness vs numpy + cold-weight timing, per shape and M.

  dense_gemm_bench.py --impl cur|tep4|var:<image> --shapes qkv,oproj,... --M 8,47,64,448,1024,4096 \
      [--gpu k] [--check] [--notime]

cur        : what cb_disp_gemm_bf16_opt dispatches today (GEMM + split-K reduce / f32->bf16), plus the
             relu2 + f32->bf16 flat passes after shared-up / layer-0 up (the engine's call sites).
tep4       : the Gluon dense images (tep4/kernels/ergo_dense_*), EPI per image.
var:<name> : an image <name>.bin + .inc + .asm from --vdir (Gluon variants).
sel        : the selection ergo_batch.asm makes (cb_disp_dense) per M.

Timing: krun 'time' with the weight pointer rotated over >= 300 MB of copies (beats the 256 MB MALL),
activations warm (as in the engine: written by the previous kernel). Per-dispatch wall time
(back-to-back dispatches: includes launch overhead), summed over the dispatches of one GEMM.
Every GPU command runs under flock ~/plasm_work/ops/gpu.lock.
"""

import argparse
import json
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SERVE_B = HERE.parent / "build"
TEP4 = HERE.parents[1] / "tep4"
KRUN = TEP4 / "build/krun"
WORK = Path(os.environ.get("GEMM_WORK", str(Path.home() / "plasm_work/exp/gemm_harness/work")))
LOCK = str(Path.home() / "plasm_work/ops/gpu.lock")

# name: (N, K, out)  out: f32 | bf16 | relu2bf16 (GEMM -> relu(y)^2 -> bf16, the engine's sequence)
SHAPES = {
    "qkv": (2560, 8192, "f32"),
    "oproj": (8192, 2048, "bf16"),
    "shup": (2048, 8192, "relu2bf16"),
    "shdn": (8192, 2048, "bf16"),
    "router": (256, 8192, "f32"),
    "l0up": (8192, 8192, "relu2bf16"),
    "l0dn": (8192, 8192, "bf16"),
}
TEP4_IMG = {
    "qkv": "ergo_dense_qkv",
    "oproj": "ergo_dense_wo",
    "shup": "ergo_dense_shup",
    "shdn": "ergo_dense_shdn",
    "router": "ergo_dense_router",
    "l0up": "ergo_dense_l0up",
    "l0dn": "ergo_dense_l0dn",
}


def bf16_encode(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)


def bf16_decode(u):
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)


def floor_us(M, N, K, out):
    """max(HBM bytes / 16.5 TB/s, FLOPs / 2400 TF) + 1.5 us launch."""
    byt = N * K * 2 + M * K * 2 + M * N * (4 if out == "f32" else 2)
    return max(byt / 16.5e12, 2 * M * N * K / 2.4e15) * 1e6 + 1.5


def cd(a, b):
    return -(-a // b)


# ------------------------------------------------------------------ today's dispatcher, emulated
def cur_plan(M, N, K, ob):
    """cb_disp_gemm_bf16_opt (MS_SPX_TP4) -> (mode, sk, dispatches)."""
    if N % 64 == 0 and (M < 17 or (N <= 1280 and M <= 64)):
        mode = 5
    elif N % 64 == 0 and K >= 128 and (ob == 0 or (M <= 192 and N == 8192)):
        mode = 4
    elif M < 17:
        mode = 0
    elif N >= 8192 or (N == 2048 and M >= 256):
        mode = 2
    else:
        mode = 3
    base = {
        5: cd(M, 16) * cd(N, 64),
        4: cd(M, 64) * cd(N, 64),
        3: cd(M, 64) * cd(N, 64),
        2: cd(M, 64) * cd(N, 128),
        0: cd(M, 16) * cd(N, 128),
    }[mode]
    sk = 1
    if (M * N) % 256 == 0:
        while True:
            if base * sk >= 512:
                break
            if sk >= 8 and (sk >= 16 or mode != 5 or base * sk >= 256):
                break
            if K % (128 * sk):
                break
            if mode >= 4 and K < 256 * sk:
                break
            if M * N * sk * 8 > 96 * 1024 * 1024:
                break
            sk *= 2
    kn = {
        0: "k_gemm_bf16_wmma_n128_tdm",
        1: "k_cb_gemm_bf16_m32_n128_tdm",
        2: "k_cb_gemm_bf16_m64_n128_tdm",
        3: "k_cb_gemm_bf16_m64_n64_tdm",
        4: "k_cb_gemm_bf16_m64_n64_ab",
        5: "k_cb_gemm_bf16_m16_n64_ab",
    }[mode]
    if mode == 5 and sk > 1:
        return (
            mode,
            sk,
            [
                dict(  # noqa: C408
                    k="k_cb_gemm_bf16_m16_n64_ab_sk",
                    block=32,
                    grid=base * sk,
                    lds=34560,
                    kargs=64,
                    gemm=True,
                    args=[
                        (0, "ptr", "C"),
                        (8, "ptr", "A"),
                        (16, "ptr", "B"),
                        (24, "u32", M),
                        (28, "u32", N),
                        (32, "u32", K),
                        (36, "u32", sk),
                        (40, "u32", ob),
                        (44, "u32", 0),
                        (48, "ptr", "part"),
                        (56, "ptr", "tdone"),
                    ],
                )
            ],
        )
    block, lds = {5: (32, 34560), 4: (32, 55296), 3: (64, 27648)}.get(mode, (128, 55296))
    if sk == 1 and mode != 0:
        c, fl = "C", ob
    elif sk == 1 and ob == 0:
        c, fl = "C", 0
    else:
        c, fl = "part", 0
    d = [
        dict(  # noqa: C408
            k=kn,
            block=block,
            grid=base * sk,
            lds=lds,
            kargs=48,
            gemm=True,
            args=[
                (0, "ptr", c),
                (8, "ptr", "A"),
                (16, "ptr", "B"),
                (24, "u32", M),
                (28, "u32", N),
                (32, "u32", K),
                (36, "u32", sk),
                (40, "u32", fl),
                (44, "u32", 0),
            ],
        )
    ]
    if sk > 1:
        d.append(
            dict(  # noqa: C408
                k="k_cb_reduce_splitk",
                block=64,
                grid=cd(M * N, 256),
                lds=0,
                kargs=32,
                args=[
                    (0, "ptr", "C"),
                    (8, "ptr", "part"),
                    (16, "u32", M * N),
                    (20, "u32", sk),
                    (24, "u32", ob),
                    (28, "u32", 0),
                ],
            )
        )
    elif mode == 0 and ob:
        d.append(
            dict(  # noqa: C408
                k="k_f32_to_bf16",
                block=64,
                grid=M * N // 128,
                lds=0,
                kargs=32,
                args=[(0, "ptr", "C"), (8, "ptr", "part"), (16, "u32", M * N), (20, "u32", 0), (24, "u64", 0)],
            )
        )
    return mode, sk, d


def flat(kn, out, inp, n):
    """cb_disp_flat: relu2 (n/256 WGs of 64 threads), f32_to_bf16 (n/128 WGs of 64)."""
    g = n // 256 if kn == "k_ergo_relu2" else n // 128
    return dict(  # noqa: C408
        k=kn,
        block=64,
        grid=g,
        lds=0,
        kargs=32,
        args=[(0, "ptr", out), (8, "ptr", inp), (16, "u32", n), (20, "u32", 0), (24, "u64", 0)],
    )


# ------------------------------------------------------------------ Gluon images
def iface(incpath):
    txt = Path(incpath).read_text()
    pre = Path(incpath).stem.upper() + "_"
    return {
        m.group(1)[len(pre) :]: int(m.group(2))
        for m in re.finditer(r"^%define\s+(\w+)\s+(\d+)", txt, re.MULTILINE)
        if m.group(1).startswith(pre)
    }


def geom(asmpath):
    txt = Path(asmpath).read_text(errors="replace")[:4000]
    return {k: int(re.search(rf"\b{k}=(\d+)", txt).group(1)) for k in ("BLOCK_M", "BLOCK_N", "SPLIT_K", "EPI")}


def gluon_plan(img_dir, bin_dir, name, M, N):
    """One Gluon dense dispatch into C; EPI 3 gets Inbox0..3 = C and rows_per_rank = M (every row owner 0)."""
    k = iface(Path(img_dir) / f"{name}.inc")
    g = geom(Path(img_dir) / f"{name}.asm")
    tiles = cd(M, g["BLOCK_M"]) * (N // g["BLOCK_N"])
    a = {
        "Y": ("ptr", "C"),
        "X": ("ptr", "A"),
        "W": ("ptr", "B"),
        "PART": ("ptr", "part"),
        "CNT": ("ptr", "tdone"),
        "M": ("i32", M),
        "ROWS_PER_RANK": ("i32", M),
    }
    for i in range(4):
        a[f"INBOX{i}"] = ("ptr", "C")
    args = []
    for key, off in k.items():
        if key.startswith("KA_"):
            nm = key[3:]
            if nm in a:
                args.append((off, *a[nm]))
            elif nm in ("GLOBAL_SCRATCH", "PROFILE_SCRATCH"):
                args.append((off, "null", None))
            else:
                raise KeyError(nm)
    return g["EPI"], [
        dict(  # noqa: C408
            k=str(Path(bin_dir) / f"{name}.bin"),
            block=k["BLOCK_X"],
            grid=tiles * g["SPLIT_K"],
            lds=k["LDS"],
            kargs=k["KARG_SIZE"],
            args=args,
            gemm=True,
        )
    ]


SITE_OF = {
    "qkv": "QKV",
    "oproj": "WO",
    "shup": "SHUP",
    "shdn": "SHDN",
    "router": "ROUTER",
    "l0up": "L0UP",
    "l0dn": "L0DN",
}


def sel_tables():
    """ergo_dense_sel.inc -> (geometry per CK_DG index, {site: [(M_max, dg index or None)]}, kernel names)."""
    txt = (HERE.parent / "ergo_dense_sel.inc").read_text()
    names = re.findall(r"^kn_dg_\d+: db '(\w+)\.bin'", txt, re.MULTILINE)
    geo = [
        tuple(int(v) for v in m.group(1).split(",")[:5])
        for m in re.finditer(r"^    dd ([\d, ]+?)\s+; \d+: k_cb_dense", txt, re.MULTILINE)
    ]
    sel, cur = {}, None
    for ln in txt.splitlines():
        m = re.match(r"cb_dg_sel_(\w+):", ln)
        if m:
            cur = m.group(1).upper()
            sel[cur] = []
            continue
        m = re.match(r"    dd (0x[0-9a-f]+), (CK_DG_(\d+)|-1)", ln)
        if m and cur:
            sel[cur].append((int(m.group(1), 16), int(m.group(3)) if m.group(3) else None))
    return geo, sel, names


def sel_plan(shape, M):
    """cb_disp_dense: the site's M range -> one Gluon dispatch (fixed 96 B kernarg layout), or the fallback."""
    geo, sel, names = sel_tables()
    i = next(k for mmax, k in sel[SITE_OF[shape]] if M <= mmax)
    if i is None:
        return None
    bm, nt, sk, lds, block = geo[i]
    args = (
        [(0, "ptr", "C"), (8, "ptr", "A"), (16, "ptr", "B")]
        + [(24 + 8 * j, "ptr", "C") for j in range(4)]
        + [
            (56, "ptr", "part"),
            (64, "ptr", "tdone"),
            (72, "i32", M),
            (76, "i32", M),
            (80, "null", None),
            (88, "null", None),
        ]
    )
    return names[i], [dict(k=names[i], block=block, grid=cd(M, bm) * nt * sk, lds=lds, kargs=96, args=args, gemm=True)]  # noqa: C408


def plan_for(impl, shape, M, vdir):
    N, K, out = SHAPES[shape]
    if impl == "sel":
        p = sel_plan(shape, M)
        if p is not None:
            return p[0], p[1], "C", "f32" if out == "f32" else "bf16"
        impl = "cur"
    if impl == "cur":
        mode, sk, d = cur_plan(M, N, K, 1 if out == "bf16" else 0)
        if out == "relu2bf16":
            d += [flat("k_ergo_relu2", "C", "C", M * N), flat("k_f32_to_bf16", "C2", "C", M * N)]
            return f"mode{mode} sk{sk}", d, "C2", "bf16"
        return f"mode{mode} sk{sk}", d, "C", out
    if impl == "tep4":
        name, idir, bdir = TEP4_IMG[shape], TEP4 / "kernels", TEP4 / "build"
    else:
        name, idir, bdir = impl.split(":", 1)[1], Path(vdir), Path(vdir)
    epi, d = gluon_plan(idir, bdir, name, M, N)
    return f"{name}", d, "C", "f32" if epi == 2 else "bf16"


def emit(lines, disp, rot=None):
    kp = disp["k"] if disp["k"].startswith("/") else str(SERVE_B / (disp["k"] + ".bin"))
    lines += [
        f"kernel {kp}",
        f"block {disp['block']}",
        f"grid {disp['grid']}",
        f"lds {disp['lds']}",
        f"kargs {disp['kargs']}",
    ]
    for off, t, v in disp["args"]:
        lines.append(f"arg {off} null" if t == "null" else f"arg {off} {t} {v}")
    if rot:
        boff = [off for off, t, v in disp["args"] if t == "ptr" and v == "B"][0]  # noqa: RUF015
        lines.append(f"rotate {boff} " + " ".join(rot))


def run_spec(tag, lines, gpu):
    d = WORK / tag
    spec = d / "spec.txt"
    spec.write_text("\n".join([f"gpu {gpu}"] + lines) + "\n")
    r = subprocess.run(["flock", LOCK, str(KRUN), str(spec)], capture_output=True, text=True, check=False, timeout=1200)
    (d / "krun.out").write_text(r.stdout + r.stderr)
    if r.returncode:
        print(r.stdout[-3000:] + r.stderr[-3000:])
        raise RuntimeError(f"krun rc={r.returncode} on {spec}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="cur")
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--M", default="8,47,64,448,1024,4096")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--notime", action="store_true")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--vdir", default=str(Path.home() / "plasm_work/exp/gemm_harness/var/plasm"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    Ms = [int(x) for x in a.M.split(",")]
    rng = np.random.default_rng(1234)
    for shape in a.shapes.split(","):
        N, K, out = SHAPES[shape]
        Mmax = max(Ms)
        tag = f"{a.impl.replace(':', '_')}_{shape}"
        d = WORK / tag
        d.mkdir(parents=True, exist_ok=True)
        xa = bf16_encode(rng.standard_normal((Mmax, K)).astype(np.float32) * 0.5)
        xa.tofile(d / "A.in")
        lines = [f"buf A {xa.nbytes} file {d / 'A.in'}"]
        if a.check:
            w = bf16_encode((rng.standard_normal((N, K)) / math.sqrt(K)).astype(np.float32))
            w.tofile(d / "B.in")
            lines.append(f"buf B {w.nbytes} file {d / 'B.in'}")
        else:
            lines.append(f"buf B {N * K * 2} u16 0x3c00")
        lines += [
            f"buf C {Mmax * N * 4} zero",
            f"buf C2 {Mmax * N * 2} zero",
            f"buf part {640 << 20} zero",
            f"buf tdone {64 << 10} zero",
        ]
        copies = min(64, max(2, cd(300_000_000, N * K * 2)))  # krun: <= 64 rotate buffers
        if not a.notime:
            lines += [f"buf B{c} {N * K * 2} u16 0x3c00" for c in range(1, copies)]
        meta = []
        for M in Ms:
            desc, disp, fin, fdt = plan_for(a.impl, shape, M, a.vdir)
            if a.check:
                for x in disp:
                    emit(lines, x)
                    lines.append("run")
                lines.append(f"dump {fin} {d / f'out_M{M}.bin'}")
            tl = []
            if not a.notime:
                for x in disp:
                    rot = ["B"] + [f"B{c}" for c in range(1, copies)] if x.get("gemm") else None
                    emit(lines, x, rot)
                    lines.append(f"time {copies + 3 if rot else 3} {a.iters}")
                    tl.append(len(lines) + 1)  # spec line number ("gpu" is line 1)
            meta.append((M, desc, fin, fdt, tl, len(disp)))
        so = run_spec(tag, lines, a.gpu)
        tmap = {int(m.group(1)): float(m.group(2)) for m in re.finditer(r"time line (\d+): ([\d.]+) us", so)}
        if a.check:
            wref = bf16_decode(np.fromfile(d / "B.in", np.uint16).reshape(N, K)).astype(np.float64)
            xref = bf16_decode(xa).astype(np.float64)
        for M, desc, fin, fdt, tl, nd in meta:
            ts = [tmap.get(li, float("nan")) for li in tl]
            rec = dict(  # noqa: C408
                impl=a.impl,
                shape=shape,
                M=M,
                desc=desc,
                n_disp=nd,
                us=round(sum(ts), 2) if ts else None,
                parts=ts,
                floor=round(floor_us(M, N, K, "f32" if out == "f32" else "bf16"), 2),
            )
            if a.check:
                ref = xref[:M] @ wref.T
                if out == "relu2bf16":
                    ref = np.maximum(ref, 0) ** 2
                raw = np.fromfile(d / f"out_M{M}.bin", np.float32 if fdt == "f32" else np.uint16)[: M * N]
                got = (
                    raw.reshape(M, N).astype(np.float64)
                    if fdt == "f32"
                    else bf16_decode(raw.reshape(M, N)).astype(np.float64)
                )
                err = np.abs(got - ref)
                tol = 8e-3 * np.abs(ref) + 1e-3 * np.abs(ref).max()  # bf16 output rounding is 2^-9 relative
                rec.update(maxrel=float(err.max() / np.abs(ref).max()), bad=int((err > tol).sum()), out=fdt)
            print(json.dumps(rec), flush=True)
            if a.json:
                with open(a.json, "a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
