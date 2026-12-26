#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Summarize an Ergo serve kstamp file (sampled per-kernel GPU timing; format in ergo_batch.asm).

Each dispatch's duration = stamp after it - stamp before it: the kernel's launch + execution +
the stamp kernel's launch, with the GPU queue serialized while stamping (every stamp has the AQL
barrier bit). A dispatch whose packet had not been published (kicked) by the host when the
previous one finished also includes that wait, so host-bound gaps show up as inflated durations
of the first dispatch after a kick. Stamped steps run slower than unstamped ones: use the
absolute numbers for attribution and the unstamped AgentX run for throughput.

usage: kstamp_report.py FILE [--top N] [--layers] [--min-steps K]
"""

import argparse
import collections
import struct
import sys

import numpy as np

PHASES = {
    0: "embed/upload",
    1: "a1_norm",
    2: "qkv_gemm",
    3: "rope_kv_write",
    4: "attention",
    5: "attn_merge",
    6: "o_proj",
    7: "ar_attn",
    8: "blend_norm",
    9: "dense_ffn",
    10: "router_gemm",
    11: "router_topk",
    12: "moe_quant",
    13: "moe_bucket",
    14: "moe_up",
    15: "moe_down",
    16: "moe_scatter",
    17: "ar_ffn",
    18: "shared_up",
    19: "shared_down",
    20: "ar_shared",
    21: "norm_acc",
    22: "ffn_tail",
    23: "attn_dec",
    30: "lm_head",
    31: "sampler",
}
DISP = np.dtype(
    [
        ("type", "<u4"),
        ("gpu", "<u2"),
        ("ck", "<u2"),
        ("idx", "<u4"),
        ("tag", "<u4"),
        ("grid", "<u4"),
        ("block", "<u4"),
        ("t0", "<u8"),
        ("t1", "<u8"),
        ("desc", "<u8"),
    ]
)
assert DISP.itemsize == 48


def read(path):
    b = open(path, "rb").read()  # noqa: SIM115
    if b[:8] != b"KSTAMP01":
        sys.exit("not a kstamp file")
    ver, n_gpus, tps, n_k, period, srec, drec = struct.unpack_from("<IIQIIII", b, 8)  # noqa: RUF059
    off = 64
    names = {}
    for _ in range(n_k):
        ck = struct.unpack_from("<I", b, off)[0]
        names[ck] = b[off + 4 : off + 64].split(b"\0")[0].decode().replace(".bin", "")
        off += 64
    steps = []
    while off + srec <= len(b):
        (typ, step, M, tiles, ndec, nlm, lmst, ng, h0, h1, drops, nd, _) = struct.unpack_from("<IIIIIIIIQQIIQ", b, off)
        if typ != 1:
            sys.exit(f"bad step record at {off}")
        off += srec
        if off + nd * drec > len(b):
            break  # truncated tail (writer still running)
        d = np.frombuffer(b, DISP, nd, off)
        off += nd * drec
        steps.append(
            dict(  # noqa: C408
                step=step,
                M=M,
                tiles=tiles,
                ndec=ndec,
                nlm=nlm,
                lmst=lmst,
                ngpu=ng,
                host_ms=(h1 - h0) / 1e6,
                drops=drops,
                d=d,
            )
        )
    return dict(n_gpus=n_gpus, tps=tps, period=period, names=names, steps=steps)  # noqa: C408


def bucket(st):
    M, ndec = st["M"], st["ndec"]
    kind = "decode" if M == ndec else "mixed"
    for hi in (1, 8, 16, 32, 64, 128, 512, 1024, 2048, 4096):
        if M <= hi:
            return f"{kind:6s} M<={hi:<5d}"
    return f"{kind:6s} M>4096"


def phase_name(tag):
    ph, layer = tag & 0xFF, (tag >> 8) & 0xFFFF
    n = PHASES.get(ph, f"ph{ph}")
    if ph in (3, 4, 5, 23):  # attention phases: SWA vs global layers  # noqa: SIM102
        if layer != 255:
            n += "_global" if (layer + 1) % 4 == 0 else "_swa"
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--layers", action="store_true", help="per-layer totals for the largest group")
    ap.add_argument("--min-steps", type=int, default=1)
    a = ap.parse_args()
    f = read(a.file)
    tps, names = f["tps"], f["names"]
    us = 1e6 / tps
    print(
        f"{a.file}: {len(f['steps'])} stamped steps (every {f['period']}th forward), "
        f"{f['n_gpus']} GPUs, GPU clock {tps / 1e6:.3f} MHz"
    )
    print(
        "durations include launch latency and any wait for the host to publish the next packet;"
        " stamped steps are serialized (slower than unstamped)\n"
    )
    groups = collections.defaultdict(list)
    for st in f["steps"]:
        groups[bucket(st)].append(st)
    print(
        f"{'step type':18s} {'steps':>5s} {'M avg':>7s} {'dec':>5s} {'disp/GPU':>8s} "
        f"{'GPU ms (mean)':>13s} {'GPU ms (max)':>12s} {'host ms':>8s}"
    )
    for k in sorted(groups):
        g = groups[k]
        per = []
        for st in g:
            d = st["d"]
            per.append([(d["t1"][d["gpu"] == q] - d["t0"][d["gpu"] == q]).sum() * us / 1e3 for q in range(st["ngpu"])])
        per = np.array(per)
        nd = np.mean([len(st["d"]) / st["ngpu"] for st in g])
        print(
            f"{k:18s} {len(g):5d} {np.mean([s['M'] for s in g]):7.1f} "
            f"{np.mean([s['ndec'] for s in g]):5.1f} {nd:8.0f} {per.mean():13.2f} "
            f"{per.max(1).mean():12.2f} {np.mean([s['host_ms'] for s in g]):8.2f}"
        )
    for k in sorted(groups, key=lambda k: -len(groups[k])):
        g = groups[k]
        if len(g) < a.min_steps:
            continue
        ph_t = collections.defaultdict(float)
        ph_n = collections.defaultdict(float)
        kern = collections.defaultdict(float)
        kern_n = collections.defaultdict(float)
        layer_t = collections.defaultdict(float)
        tot = 0.0
        for st in g:
            d = st["d"]
            dur = (d["t1"] - d["t0"]).astype(np.float64) * us / st["ngpu"]  # mean over GPUs
            tot += dur.sum()
            for t, tag, ck in zip(dur, d["tag"], d["ck"]):
                pn = phase_name(int(tag))
                ph_t[pn] += t
                ph_n[pn] += 1.0 / st["ngpu"]
                kn = names.get(int(ck), "other") if ck != 0xFFFF else "other"
                kern[(kn, pn)] += t
                kern_n[(kn, pn)] += 1.0 / st["ngpu"]
                layer_t[(int(tag) >> 8) & 0xFFFF] += t
        n = len(g)
        print(
            f"\n== {k}: {n} steps, mean GPU time per step {tot / n / 1e3:.2f} ms "
            f"(per-GPU mean; M avg {np.mean([s['M'] for s in g]):.1f})"
        )
        print(f"   {'phase':24s} {'us/step':>9s} {'share':>6s} {'disp/step':>9s} {'us/disp':>8s}")
        for pn, t in sorted(ph_t.items(), key=lambda x: -x[1]):
            print(f"   {pn:24s} {t / n:9.1f} {100 * t / tot:5.1f}% {ph_n[pn] / n:9.1f} {t / max(ph_n[pn], 1e-9):8.2f}")
        print("   top kernels (kernel, phase): us/step, dispatches/step, us/dispatch")
        for (kn, pn), t in sorted(kern.items(), key=lambda x: -x[1])[: a.top]:
            print(
                f"   {kn[:44]:44s} {pn:18s} {t / n:9.1f} {kern_n[(kn, pn)] / n:7.1f} "
                f"{t / max(kern_n[(kn, pn)], 1e-9):8.2f}"
            )
        if a.layers:
            print("   per layer (us/step): " + " ".join(f"{l}:{t / n:.0f}" for l, t in sorted(layer_t.items())))
        a.layers = False


if __name__ == "__main__":
    main()
