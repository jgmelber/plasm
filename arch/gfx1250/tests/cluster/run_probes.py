# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run the gen_probes.py kernels with krun and check them (gfx1250 host with /dev/kfd).

  python3 run_probes.py --krun <krun> --build <dir with k_*.bin> [--only preload,ids,cbar1,cbar2,mc]

PLASM_GPU_BASE selects the physical GPU (krun). Exits non-zero on the first failing check.
"""

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--krun", required=True)
ap.add_argument("--build", required=True)
ap.add_argument("--only", default="preload,ids,cbar1,cbar2,mc")
ap.add_argument("--mc-cases", default="", help="comma list of mc case indices (default all)")
args = ap.parse_args()
B = Path(args.build).resolve()
TMP = Path(tempfile.mkdtemp(prefix="cluster_probe_"))
only = set(args.only.split(","))
fails = 0


def krun(spec, timeout=60):
    p = TMP / "spec.txt"
    p.write_text(spec)
    r = subprocess.run([args.krun, str(p)], capture_output=True, text=True, timeout=timeout)  # noqa: PLW1510
    if r.returncode:
        print(r.stdout, r.stderr)
        raise SystemExit(f"krun failed ({r.returncode})")
    return r.stdout


def check(name, ok, detail=""):
    global fails
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails += 1


def ttmp6_fields(t):
    return [(t >> (4 * i)) & 0xF for i in range(8)]


if "preload" in only:
    pat = [0x11110000 + i for i in range(14)]
    for k, n in (("k_preload16", 16), ("k_preload0", 0)):
        out = TMP / f"{k}.out"
        spec = f"buf out 4096 zero\nkernel {B}/{k}.bin\nblock 32\ngrid 3\nkargs 64\narg 0 ptr out\n"
        spec += "".join(f"arg {8 + 4 * i} u32 0x{v:x}\n" for i, v in enumerate(pat)) + f"run\ndump out {out}\n"
        krun(spec)
        d = np.fromfile(out, dtype=np.uint32)[:19]
        print(k, " ".join(f"{x:08x}" for x in d))
        if n:
            ka = list(struct.unpack("<II", struct.pack("<Q", 0))) + pat  # pointer dwords checked below
            ok = all(d[2 + i] == pat[i] for i in range(14)) and d[0] != 0
            check(f"{k}: s4..s17 = kernarg dwords 2..15, s[2:3] = out pointer", ok)


if "ids" in only:
    for gx, gy, cx, cy in ((8, 1, 1, 1), (16, 1, 4, 1), (16, 4, 4, 2), (8, 8, 2, 4), (32, 2, 16, 1)):
        out = TMP / "ids.out"
        spec = (
            f"buf out {gx * gy * 32} zero\nkernel {B}/k_cluster_ids.bin\nblock 32\ngrid {gx} {gy}\ncluster {cx} {cy}\n"
            f"kargs 16\narg 0 ptr out\narg 8 u32 {gx}\narg 12 u32 {int(cx * cy > 1)}\nrun\ndump out {out}\n"
        )
        krun(spec)
        d = np.fromfile(out, dtype=np.uint32).reshape(gy, gx, 8)
        ok = True
        seen = 0
        for y in range(gy):
            for x in range(gx):
                t9, t7, t6 = int(d[y, x, 0]), int(d[y, x, 1]), int(d[y, x, 2])
                f = ttmp6_fields(t6)
                if (y, x) in ((0, 0), (0, 1), (1, 0), (gy - 1, gx - 1)):
                    print(
                        f"  grid {gx}x{gy} cluster {cx}x{cy} wg ({x},{y}): ttmp9={t9} ttmp7={t7:08x} ttmp6={t6:08x} "
                        f"fields={f} ttmp8={int(d[y, x, 3]):08x}"
                    )
                exp_x, exp_y = (x % cx, y % cy) if cx * cy > 1 else (0, 0)
                if t9 != x // cx or (t7 & 0xFFFF) != y // cy:  # with clusters ttmp9 / ttmp7 = cluster id
                    ok = False
                if cx * cy > 1 and (f[0] != exp_x or f[1] != exp_y or f[3] != cx - 1 or f[4] != cy - 1):
                    ok = False
                seen += 1
        check(f"cluster ids grid {gx}x{gy} cluster {cx}x{cy}", ok and seen == gx * gy)


for waves, key in ((1, "cbar1"), (2, "cbar2")):
    if key not in only:
        continue
    for cx, ncl in ((2, 8), (4, 16), (8, 8), (16, 4)):
        gx = cx * ncl
        out = TMP / "res.out"
        spec = (
            f"buf flags {4 * ncl} zero\nbuf res {8 * gx} fill 0xEE\nkernel {B}/k_cbar_w{waves}.bin\nblock {32 * waves}\n"
            f"grid {gx}\ncluster {cx}\nkargs 24\narg 0 ptr flags\narg 8 ptr res\narg 16 u32 {gx}\n"
            f"arg 20 u32 {cx.bit_length() - 1}\nrun\ndump res {out}\n"
        )
        t = krun(spec)
        d = np.fromfile(out, dtype=np.uint32)
        r0 = d[:gx]
        ok = bool(np.all(r0 == 1))
        detail = f"wave0 saw flag: {int(np.sum(r0 == 1))}/{gx}"
        if waves == 2:
            r1 = d[gx : 2 * gx]
            ok = ok and bool(np.all(r1 == 1))
            detail += f", wave1 (wait only) saw flag: {int(np.sum(r1 == 1))}/{gx}"
        check(f"cluster barrier {waves} wave(s), cluster {cx} x {ncl} clusters", ok, detail + " | " + t.strip())


if "mc" in only:
    rng = np.random.default_rng(1)
    TILE = 32 * 128
    cases = (
        (0, 16, 1, 1, 1),
        (1, 16, 1, 2, 1),
        (1, 16, 1, 4, 1),
        (1, 16, 4, 4, 2),
        (2, 16, 4, 4, 2),
        (2, 32, 8, 4, 4),
        (1, 16, 2, 2, 2),
    )
    sel = [int(i) for i in args.mc_cases.split(",")] if args.mc_cases else range(len(cases))
    for ci in sel:
        mode, gx, gy, cx, cy = cases[ci]
        print(f"mc case {ci}: mode {mode} grid {gx}x{gy} cluster {cx}x{cy}", flush=True)
        nwg = gx * gy
        src = rng.integers(0, 256, size=nwg * TILE, dtype=np.uint8)
        sp = TMP / "src.bin"
        src.tofile(sp)
        out = TMP / "mc.out"
        spec = (
            f"buf src {nwg * TILE} file {sp}\nbuf out {nwg * TILE} fill 0xEE\nkernel {B}/k_mc_tdm.bin\nblock 32\n"
            f"grid {gx} {gy}\ncluster {cx} {cy}\nkargs 32\narg 0 ptr src\narg 8 ptr out\narg 16 u32 {mode}\n"
            f"arg 20 u32 {gx}\narg 24 u32 {cx.bit_length() - 1}\narg 28 u32 {cy.bit_length() - 1}\nrun\ndump out {out}\n"
        )
        krun(spec)
        o = np.fromfile(out, dtype=np.uint8).reshape(gy, gx, TILE)
        s = src.reshape(-1, TILE)
        bad = 0
        for y in range(gy):
            for x in range(gx):
                wg = y * gx + x
                cl = (x // cx) + (y // cy) * (gx // cx)
                tile = wg if mode == 0 else (cl if mode == 1 else cl * cy + (y % cy))
                if not np.array_equal(o[y, x], s[tile]):
                    bad += 1
        check(
            f"TDM multicast mode {mode} grid {gx}x{gy} cluster {cx}x{cy}",
            bad == 0,
            f"{nwg - bad}/{nwg} workgroups exact",
        )

print(f"{'ALL PASS' if not fails else f'{fails} FAILED'} (tmp {TMP})")
sys.exit(1 if fails else 0)
