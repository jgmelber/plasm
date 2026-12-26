# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""4-GPU all-reduce micro-benchmark + numpy check for the Ergo serve Lamport collectives.

  flock ~/plasm_work/ops/gpu.lock python3 tests/ar_bench.py --variant {base2,base1,new} --M 47

Inputs: per GPU g a random BF16 [M, 8192] partial (cb_p2p_a[g], some -0.0). Output: f32 [M, 8192]
on every GPU. Each timed iteration runs `nslots` all-reduces (rotating RS/AG slots, as the engine
does), so the time an all-reduce = iteration time / nslots (dispatch gaps included, host enqueue
overlapped). Correctness: GPU outputs vs numpy (2-hop: bf16 RNE of ((x0+x1)+x2)+x3 in f32;
1-hop: the f32 sum), all 4 GPUs bit-identical, and every inbox back to the 0x8000 sentinel.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SB = Path(os.environ.get("AR_KDIR", HERE.parent / "build"))
KRUN = Path(os.environ.get("AR_KRUN", HERE.parent.parent / "tep4/build/krun"))
H = 8192
INBOX = 192 << 20


def bf16_to_f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_rne_san(x):
    u = x.view(np.uint32).astype(np.uint64)
    r = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)
    r[r == 0x8000] = 0
    return r


def san(u):
    u = u.copy()
    u[u == 0x8000] = 0
    return u


def new_mode(M, onehop_max):
    return 2


def new_wg(M, mode, wg):
    if wg:
        return wg
    return min(M, 512) if mode == 2 else min(M * 4, 512)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=("base2", "base1", "new"))
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--nslots", type=int, default=3)
    ap.add_argument("--mode", type=int, default=0, help="new: 1 = one-hop, 2 = two-hop (0 = by M)")
    ap.add_argument("--onehop-max", type=int, default=64)
    ap.add_argument("--wg", type=int, default=0, help="new: workgroups (0 = default)")
    ap.add_argument("--kernel", default="k_cb_lamp_ar2_fused_tp4_ergo.bin")
    ap.add_argument("--spin", type=int, default=1 << 18, help="new: polls a row before the timeout exit")
    ap.add_argument("--work", default=os.path.expanduser("~/plasm_work/exp/ar_work"))
    ap.add_argument("--empty", action="store_true", help="new: pass M = 0 (dispatch-cost floor)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    M = a.M
    mode = a.mode or new_mode(M, a.onehop_max)
    tag = a.variant if a.variant != "new" else f"new{mode}"
    wd = Path(a.work) / f"{tag}_M{M}"
    wd.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed + M)
    X = []
    for g in range(4):
        x = (rng.standard_normal((M, H)) * (0.5 + g)).astype(np.float32)
        x[rng.random((M, H)) < 0.01] = 0.0
        u = (x.view(np.uint32) >> 16).astype(np.uint16)
        u[rng.random((M, H)) < 0.002] = 0x8000
        X.append(u)
        u.tofile(wd / f"a{g}.bin")
    xs = [bf16_to_f32(san(u)) for u in X]
    acc = ((xs[0] + xs[1]) + xs[2]) + xs[3]
    two_hop = a.variant == "base2" or (a.variant == "new" and mode == 2)
    ref = bf16_to_f32(f32_to_bf16_rne_san(acc)) if two_hop else acc

    L = ["gpus 4"]
    for g in range(4):
        L += [
            f"on {g}",
            f"bufp2p rs{g} {INBOX} u16 0x8000",
            f"bufp2p ag{g} {INBOX} u16 0x8000",
            f"buf a{g} {M * H * 2} file {wd / f'a{g}.bin'}",
            f"buf b{g} {M * 4096 * 2} zero",
            f"buf out{g} {M * H * 4} zero",
        ]
    stages = []

    def disp(g, kern, block, grid, kargs, args):
        s = [f"on {g}", f"kernel {SB / kern}", f"block {block}", f"grid {grid}", f"kargs {kargs}"]
        for off, kind, val in args:
            s.append(f"arg {off:#x} null" if kind == "null" else f"arg {off:#x} {kind} {val}")
        s.append("stage")
        stages.extend(s)

    ndisp = 0
    for it in range(a.nslots):
        slot = (it % 3) << 26
        if a.variant == "base2":
            for g in range(4):
                args = [(8 * p, "ptr", f"rs{p}") for p in range(4)] + [(8 * p, "null", 0) for p in range(4, 8)]
                args += [
                    (0x40, "ptr", f"a{g}"),
                    (0x48, "u32", g),
                    (0x4C, "u32", M),
                    (0x50, "u32", 1),
                    (0x54, "u32", slot),
                    (0x58, "null", 0),
                ]
                disp(g, "k_cb_lamp_push_rs_bf16.bin", 64, 4 * M, 96, args)
            for g in range(4):
                args = [(8 * p, "ptr", f"ag{p}") for p in range(4)] + [(8 * p, "null", 0) for p in range(4, 8)]
                args += [
                    (0x40, "ptr", f"rs{g}"),
                    (0x48, "ptr", f"a{g}"),
                    (0x50, "ptr", f"b{g}"),
                    (0x58, "u32", g),
                    (0x5C, "u32", M),
                    (0x60, "u32", 1),
                    (0x64, "u32", slot),
                    (0x68, "u32", slot),
                    (0x6C, "u32", 0),
                    (0x70, "null", 0),
                ]
                disp(g, "k_cb_lamp_rs_push_ag_bf16.bin", 64, 4 * M, 128, args)
            for g in range(4):
                args = [
                    (0x00, "ptr", f"ag{g}"),
                    (0x08, "ptr", f"b{g}"),
                    (0x10, "ptr", f"out{g}"),
                    (0x18, "u32", g),
                    (0x1C, "u32", M),
                    (0x20, "u32", slot),
                    (0x24, "u32", 0),
                    (0x28, "null", 0),
                ]
                disp(g, "k_cb_lamp_ag_8k_f32.bin", 128, 8 * M, 48, args)
            ndisp += 3
        elif a.variant == "base1":
            for g in range(4):
                args = [(8 * p, "ptr", f"rs{p}") for p in range(4)] + [(8 * p, "null", 0) for p in range(4, 8)]
                args += [
                    (0x40, "ptr", f"a{g}"),
                    (0x48, "ptr", f"out{g}"),
                    (0x50, "u32", g),
                    (0x54, "u32", M),
                    (0x58, "u32", slot),
                    (0x5C, "u32", 0),
                    (0x60, "null", 0),
                ]
                disp(g, "k_cb_lamp_ar1hop_8k_f32_fused_tp4.bin", 128, 8 * M, 112, args)
            ndisp += 1
        else:
            wg = new_wg(M, mode, a.wg)
            for g in range(4):
                args = [(8 * p, "ptr", f"rs{p}") for p in range(4)] + [
                    (0x20 + 8 * p, "ptr", f"ag{p}") for p in range(4)
                ]
                args += [
                    (0x40, "ptr", f"a{g}"),
                    (0x48, "ptr", f"out{g}"),
                    (0x50, "u32", g),
                    (0x54, "u32", 0 if a.empty else M),
                    (0x58, "u32", slot),
                    (0x5C, "u32", slot),
                    (0x60, "null", 0),
                    (0x68, "u32", wg),
                    (0x6C, "u32", a.spin),
                ]
                disp(g, a.kernel, 256, wg, 112, args)
            ndisp += 1
    L += stages
    L.append(f"timestaged {a.warm} {a.iters}")
    for g in range(4):
        L.append(f"dump out{g} {wd / f'out{g}.bin'}")
    rngs = [((sl << 26) + (r << 24), M * 4096) for sl in range(min(a.nslots, 3)) for r in range(4)]
    for g in range(4):
        for nm in ("rs", "ag"):
            for i, (off, n) in enumerate(rngs):
                L.append(f"dump {nm}{g} {wd / f'{nm}{g}_{i}.bin'} {off} {n}")
    spec = wd / "spec.txt"
    spec.write_text("\n".join(L) + "\n")
    if a.dry:
        print(spec)
        return
    p = subprocess.run([str(KRUN), str(spec)], capture_output=True, text=True, timeout=900)  # noqa: PLW1510
    out = p.stdout + p.stderr
    if p.returncode != 0:
        print(out[-3000:])
        sys.exit(f"krun rc={p.returncode}")
    tl = [ln for ln in out.splitlines() if "timestaged" in ln]
    us_ar = float(tl[-1].split(":")[1].split("us")[0]) / a.nslots
    outs = [np.fromfile(wd / f"out{g}.bin", dtype=np.float32).reshape(M, H) for g in range(4)]
    ident = all(np.array_equal(outs[0].view(np.uint32), o.view(np.uint32)) for o in outs[1:])
    err = np.abs(outs[0].astype(np.float64) - ref)
    rel = err / np.maximum(np.abs(ref), 1e-3)
    exact = np.array_equal(outs[0].view(np.uint32), ref.view(np.uint32))
    within = bool(np.all(err <= np.abs(ref) * 2.0**-8 * 1.0001 + 1e-30))
    clean = True
    for g in range(4):
        for nm in ("rs", "ag"):
            for i, (off, n) in enumerate(rngs):
                f = wd / f"{nm}{g}_{i}.bin"
                d = np.fromfile(f, dtype=np.uint16)
                f.unlink()
                if not np.all(d == 0x8000):
                    clean = False
                    bad = np.nonzero(d != 0x8000)[0]
                    print(f"  inbox {nm}{g} not clean: {bad.size} halfwords, first at byte {off + bad[0] * 2:#x}")
    gbps = (M * H * 2) / (us_ar * 1e-6) / 1e9
    print(
        f"{tag} M={M} wg={new_wg(M, mode, a.wg) if a.variant == 'new' else '-'} us_per_AR={us_ar:.2f} "
        f"algbw={gbps:.1f}GB/s exact={exact} within_halfulp={within} max_abs={err.max():.3g} "
        f"max_rel={rel.max():.3g} gpus_identical={ident} inboxes_clean={clean}"
    )
    for g in range(4):
        (wd / f"out{g}.bin").unlink()


if __name__ == "__main__":
    main()
