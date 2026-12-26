#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""plasm_prof_report.py - post-process a Plasm per-dispatch profile (stdlib only).

Input: the record file written by tools/prof/plasm_prof.asm (PLASM_KPROF=1,
PLASM_KPROF_OUT=<file>), optionally the counter CSV of plasm_prof_sampler.py.

Output directory:
  trace.json        Chrome Trace Event JSON (opens in ui.perfetto.dev / chrome://tracing)
  hotspots.md       per-kernel / per-layer-phase / per-step tables, idle-gap analysis
  kernels.csv, phases.csv, layers.csv, steps.csv, gaps.csv
  kernel_trace.csv  rocprofv3-style kernel trace (one row per dispatch)
  summary.json      machine-readable totals + clock fit

Usage:
  plasm_prof_report.py PROFILE.bin -o OUTDIR [--bins DIR ...] [--counters C.csv]
      [--skip-steps N] [--trace-steps A:B | --trace-all] [--flows none|first|all]
      [--bytes BYTES.json] [--meta key=value ...]
"""

import argparse
import bisect
import collections
import csv
import hashlib
import json
import math
import os
import struct
from pathlib import Path

K_DISPATCH, K_HOST, K_STRING, K_KNAME, K_BLOB, K_CALIB, K_HEADER, K_STATS, K_BACKEND = range(1, 10)
F_BARRIER, F_INCOMPLETE, F_REPLAY = 1, 2, 4
PHASES = {0: "none", 1: "prefill", 2: "draft", 3: "verify", 4: "verify_lm", 8: "cb_fwd", 9: "cb_lm", 10: "cb_draft"}
COLLECTIVE_KEYS = (
    "lamport",
    "allreduce",
    "allgather",
    "xgmi",
    "_ar_",
    "_ag_",
    "_rs_",
    "push_rs",
    "push_ag",
    "rs_bf16",
    "ag_bf16",
    "_ag.",
    "_rs.",
    "ar8",
    "ar_8gpu",
    "ag_8gpu",
)


# ----------------------------------------------------------------------------- parsing
class Profile:
    def __init__(self):
        self.header = {}
        self.backend = None
        self.ticks_hz = 0
        self.disp = []  # tuples, see parse()
        self.host = []  # (tsc, flag, name_ptr, step, tag)
        self.strings = {}
        self.knames = {}
        self.blobs = {}  # va -> bytes
        self.calib = collections.defaultdict(list)  # q -> [(ticks, raw, boot, freq, m0, m1, t0, t1)]
        self.stats = []
        self.truncated = False


def parse(path):
    p = Profile()
    data = Path(path).read_bytes()
    n, off = len(data), 0
    u = struct.Struct("<Q")

    def q(i):
        return u.unpack_from(data, off + 8 * i)[0]

    fixed = {K_DISPATCH: 7, K_HOST: 4, K_CALIB: 9, K_HEADER: 8, K_STATS: 4}
    while off + 8 <= n:
        h = q(0)
        kind, queue, flags, aux = h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF, h >> 32
        if kind in fixed:
            size = 8 * fixed[kind]
            if off + size > n:
                p.truncated = True
                break
            if kind == K_DISPATCH:
                s5 = q(5)
                p.disp.append((queue, q(1), q(2), q(3), q(4), s5 & 0xFFFFFFFF, s5 >> 32, q(6) & 0xFFFF, aux, flags))
            elif kind == K_HOST:
                p.host.append((q(1), flags, q(2), q(3) & 0xFFFFFFFF, aux))
            elif kind == K_CALIB:
                p.calib[queue].append(tuple(q(i) for i in range(1, 9)))
            elif kind == K_HEADER:
                p.header = {
                    "magic": data[off + 8 : off + 16].decode("ascii", "replace"),
                    "version": q(2),
                    "n_queues": q(3),
                    "ring": q(4),
                    "blob_bytes": q(5),
                    "pid": q(6),
                    "mode": q(7),
                }
            elif kind == K_STATS:
                p.stats.append((q(1), q(2), q(3)))
            off += size
            continue
        if kind in (K_STRING, K_KNAME, K_BLOB, K_BACKEND):
            if off + 24 > n:
                p.truncated = True
                break
            key, nb = q(1), q(2)
            size = 24 + ((nb + 7) & ~7)
            if nb > (1 << 24) or off + size > n:
                p.truncated = True
                break
            payload = data[off + 24 : off + 24 + nb]
            if kind == K_STRING:
                p.strings[key] = payload.decode("utf-8", "replace")
            elif kind == K_KNAME:
                p.knames[key] = os.path.basename(payload.decode("utf-8", "replace"))
            elif kind == K_BLOB:
                p.blobs.setdefault(key, payload)
            else:
                p.backend, p.ticks_hz = payload.decode("utf-8", "replace"), key
            off += size
            continue
        raise SystemExit(f"bad record kind {kind} at offset {off} (file corrupt?)")
    return p


# ----------------------------------------------------------------------------- clocks
def linfit(xs, ys):
    """least squares y = a + b*x (x, y large ints -> centre first)."""
    x0, y0 = xs[0], ys[0]
    X = [x - x0 for x in xs]
    Y = [y - y0 for y in ys]
    m = len(X)
    if m == 1:
        return None
    sx, sy = sum(X), sum(Y)
    sxx = sum(x * x for x in X)
    sxy = sum(x * y for x, y in zip(X, Y))
    den = m * sxx - sx * sx
    if den == 0:
        return None
    b = (m * sxy - sx * sy) / den
    a = (sy - b * sx) / m
    return x0, y0, a, b


class Clock:
    """maps device ticks (per queue) and host TSC to CLOCK_MONOTONIC ns."""

    def __init__(self, prof):
        self.dev = {}
        self.info = {}
        tsc_x, tsc_y = [], []
        for qid, samples in sorted(prof.calib.items()):
            samples = sorted(samples)
            xs = [s[0] for s in samples]
            ys = [(s[4] + s[5]) / 2.0 for s in samples]
            unc = [(s[5] - s[4]) / 2.0 for s in samples]
            for s in samples:
                tsc_x.append((s[6] + s[7]) / 2.0)
                tsc_y.append((s[4] + s[5]) / 2.0)
            fit = linfit(xs, ys)
            if fit is None:
                if prof.ticks_hz:
                    fit = (xs[0], ys[0], 0.0, 1e9 / prof.ticks_hz)
                else:
                    raise SystemExit(f"queue {qid}: need >=2 calibration samples to fit the device clock")
            x0, y0, a, b = fit
            res = [y - (y0 + a + b * (x - x0)) for x, y in zip(xs, ys)]
            self.dev[qid] = fit
            self.info[qid] = {
                "samples": len(xs),
                "ticks_hz": 1e9 / b if b else 0,
                "span_s": (ys[-1] - ys[0]) / 1e9,
                "resid_rms_ns": math.sqrt(sum(r * r for r in res) / len(res)),
                "resid_max_ns": max(abs(r) for r in res),
                "bracket_mean_ns": sum(unc) / len(unc),
                "boot_minus_mono_ns": samples[0][2] - ys[0],
            }
        fit = linfit(tsc_x, tsc_y) if len(tsc_x) > 1 else None
        if fit is None:
            raise SystemExit("need >=2 calibration samples for host TSC")
        self.tsc = fit
        x0, y0, a, b = fit
        res = [y - (y0 + a + b * (x - x0)) for x, y in zip(tsc_x, tsc_y)]
        self.tsc_info = {"tsc_hz": 1e9 / b, "resid_rms_ns": math.sqrt(sum(r * r for r in res) / len(res))}

    def dev_ns(self, qid, ticks):
        x0, y0, a, b = self.dev[qid]
        return y0 + a + b * (ticks - x0)

    def tsc_ns(self, t):
        x0, y0, a, b = self.tsc
        return y0 + a + b * (t - x0)


# ----------------------------------------------------------------------------- kernel names
def load_bins(dirs):
    out = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".bin"):
                b = Path(os.path.join(d, f)).read_bytes()
                out.append((f, b, hashlib.sha256(b).hexdigest()))
    return out


def resolve_names(prof, bins):
    names = dict(prof.knames)
    by_blob = collections.defaultdict(set)
    for va, nm in prof.knames.items():
        if va in prof.blobs:
            by_blob[prof.blobs[va]].add(nm)
    bin_hash = {}
    for f, b, h in bins:
        bin_hash.setdefault(f, h)
    unresolved = 0
    for va, blob in prof.blobs.items():
        if va in names:
            continue
        cand = set(by_blob.get(blob, ()))
        if not cand:
            for f, b, _ in bins:
                k = min(len(b), len(blob))
                if blob[:k] == b[:k]:
                    cand.add(f)
        if cand:
            names[va] = "|".join(sorted(cand))
        else:
            unresolved += 1
    return names, bin_hash, unresolved


def short(nm):
    return nm.removesuffix(".bin")


def is_collective(nm):
    n = nm.lower()
    return any(k in n for k in COLLECTIVE_KEYS)


# ----------------------------------------------------------------------------- stats helpers
def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def union_len(iv):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def fmt(v, d=1):
    return f"{v:.{d}f}"


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5 if sxx > 0 and syy > 0 else float("nan")


CSTEP_METRICS = (
    "sclk_MHz",
    "gfxclk_xcc_min_MHz",
    "gfxclk_xcc_max_MHz",
    "mclk_MHz",
    "uclk_MHz",
    "fclk_MHz",
    "power_W",
    "socket_power_W",
    "temp_junction_C",
    "temp_hotspot_C",
    "gfx_busy_pct",
    "thr_ppt_res_frac",
    "thr_socket_thm_res_frac",
    "thr_hbm_thm_res_frac",
    "thr_prochot_res_frac",
    "thr_vr_thm_res_frac",
    "thr_gfx_below_host_limit_ppt_frac",
    "thr_gfx_below_host_limit_thm_frac",
    "thr_gfx_below_host_limit_total_frac",
)


def counter_steps(path, step_win, gpu_compute):
    """Counters vs step time. step_win: {step: (t0_ns, t1_ns, wall_ms)} on CLOCK_MONOTONIC;
    gpu_compute: {(step, gpu): non-collective kernel ms}. Returns (csv rows, markdown lines)."""
    ser = collections.defaultdict(list)  # (dev_index, metric) -> [(ns, v)]
    devgpus = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["device"].startswith("cpu"):
                continue
            try:
                v = float(row["value"])
            except ValueError:
                continue
            di = int(row.get("dev_index", 0))
            devgpus[di] = row.get("gpus", "")
            ser[(di, row["metric"])].append((float(row["t_mono_ns"]), v))
    if not ser or not step_win:
        return [], []
    for k in ser:
        ser[k].sort()
    g2dev = {}
    for di, gs in devgpus.items():
        for tok in gs.replace("+", " ").split():
            if tok.startswith("GPU") and tok[3:].isdigit():
                g2dev[int(tok[3:])] = di

    def mean_in(series, t0, t1):
        ts = [x[0] for x in series]
        i, j = bisect.bisect_left(ts, t0), bisect.bisect_right(ts, t1)
        if j > i:
            vals = [x[1] for x in series[i:j]]
        else:  # no sample inside: nearest preceding sample
            if i == 0:
                return None
            vals = [series[i - 1][1]]
        return sum(vals) / len(vals)

    rows = []
    tcache = {k: v for k, v in ser.items()}
    for st in sorted(step_win):
        t0, t1, wall = step_win[st]
        row = {"step": st, "wall_ms": wall}
        for m in CSTEP_METRICS:
            vals = [mean_in(tcache[(di, m)], t0, t1) for di in sorted(devgpus) if (di, m) in tcache]
            vals = [v for v in vals if v is not None]
            if vals:
                row[f"{m}_mean"] = sum(vals) / len(vals)
                row[f"{m}_min"] = min(vals)
        rows.append(row)
    L = ["## Counters vs step time\n"]
    L.append(
        f"{len(rows)} steps; counters averaged over the samples inside each step window (all GPUs), "
        "`_min` = lowest device. Throttle `_frac` = residency fraction from gpu_metrics accumulators.\n"
    )
    L.append("| metric | mean | min (any device, any step) | max | corr(step wall) |\n|---|---|---|---|---|")
    walls = [r["wall_ms"] for r in rows]
    for m in CSTEP_METRICS:
        k = f"{m}_mean"
        pts = [(r[k], r["wall_ms"]) for r in rows if k in r]
        if not pts:
            continue
        mins = [r[f"{m}_min"] for r in rows if f"{m}_min" in r]
        c = pearson([p[0] for p in pts], [p[1] for p in pts])
        L.append(
            f"| {m} | {sum(p[0] for p in pts) / len(pts):.3f} | {min(mins):.3f} | "
            f"{max(p[0] for p in pts):.3f} | {'n/a' if math.isnan(c) else f'{c:+.2f}'} |"
        )
    # per-GPU compute time vs its device clock
    L.append("\nPer GPU: exclusive non-collective kernel time per step vs the device's sclk during the step.\n")
    L.append("| GPU | device | compute ms/step | sclk MHz mean | sclk min | power W mean | corr(compute, sclk) |")
    L.append("|---|---|---|---|---|---|---|")
    for g in sorted({g for (_, g) in gpu_compute}):
        di = g2dev.get(g)
        if di is None or (di, "sclk_MHz") not in tcache:
            continue
        xs, ys, pw = [], [], []
        for st in sorted(step_win):
            if (st, g) not in gpu_compute:
                continue
            t0, t1, _ = step_win[st]
            v = mean_in(tcache[(di, "sclk_MHz")], t0, t1)
            if v is None:
                continue
            xs.append(v)
            ys.append(gpu_compute[(st, g)])
            if (di, "power_W") in tcache:
                pv = mean_in(tcache[(di, "power_W")], t0, t1)
                if pv is not None:
                    pw.append(pv)
        if not xs:
            continue
        L.append(
            f"| {g} | {devgpus.get(di, di)} | {sum(ys) / len(ys):.3f} | {sum(xs) / len(xs):.0f} | {min(xs):.0f} | "
            f"{(sum(pw) / len(pw)) if pw else float('nan'):.0f} | {pearson(xs, ys):+.2f} |".replace("+nan", "n/a")
        )
    if walls:
        q = sorted(rows, key=lambda r: r.get("sclk_MHz_mean", 0))
        n4 = max(1, len(q) // 4)
        lo, hi = q[:n4], q[-n4:]
        f = lambda rs, k: sum(r.get(k, 0) for r in rs) / len(rs)
        L.append(
            f"\nSteps in the lowest sclk quartile: mean sclk {f(lo, 'sclk_MHz_mean'):.0f} MHz, wall "
            f"{f(lo, 'wall_ms'):.3f} ms; highest quartile: {f(hi, 'sclk_MHz_mean'):.0f} MHz, wall "
            f"{f(hi, 'wall_ms'):.3f} ms.\n"
        )
    return rows, L


# ----------------------------------------------------------------------------- main analysis
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--bins", nargs="*", default=[], help="directories with kernel .bin files (name fallback)")
    ap.add_argument("--counters", help="CSV from plasm_prof_sampler.py")
    ap.add_argument("--skip-steps", type=int, default=3, help="steps excluded from statistics (IB record / warmup)")
    ap.add_argument("--trace-steps", default=None, help="A:B step window for trace.json (default: 12 steps after skip)")
    ap.add_argument("--trace-all", action="store_true")
    ap.add_argument("--flows", choices=("none", "first", "all"), default="first")
    ap.add_argument("--bytes", help="JSON {kernel_name: bytes_per_call} for achieved TB/s")
    ap.add_argument("--meta", nargs="*", default=[], help="key=value pairs for trace metadata")
    ap.add_argument("--meta-json", help="JSON object merged into trace metadata (see plasm_prof_meta.sh)")
    ap.add_argument(
        "--step-phases",
        default="",
        help="comma list (e.g. cb_fwd): statistics only over steps that contain these phases",
    )
    ap.add_argument(
        "--drop-step-phases",
        default="",
        help="comma list (e.g. verify): drop steps that contain any of these phases from statistics",
    )
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    prof = parse(a.profile)
    if not prof.disp:
        raise SystemExit("no dispatch records")
    clk = Clock(prof)
    bins = load_bins(a.bins)
    names, bin_hash, unresolved = resolve_names(prof, bins)
    nbytes = json.loads(Path(a.bytes).read_text()) if a.bytes else {}

    # dispatch rows: (gpu, s_ns, e_ns, name, layer, phase, aux, step, grid, wg, flags, enq_ns, code)
    D = []
    bad_ts = 0
    for qid, st, en, code, tsc, step, grid, wg, tag, flags in prof.disp:
        if flags & F_INCOMPLETE or st == 0 or en == 0 or en < st:
            bad_ts += 1
            continue
        nm = short(names.get(code, f"code@{code:#x}"))
        D.append(
            (
                qid,
                clk.dev_ns(qid, st),
                clk.dev_ns(qid, en),
                nm,
                tag & 0xFF,
                (tag >> 8) & 0xFF,
                tag >> 16,
                step,
                grid,
                wg,
                flags,
                clk.tsc_ns(tsc),
                code,
            )
        )
    if not D:
        raise SystemExit(f"no usable dispatch timestamps (records={len(prof.disp)}, unusable={bad_ts})")
    D.sort(key=lambda r: (r[0], r[1]))
    # exclusive time: the part of [start, end] not already covered by an earlier dispatch on the same GPU.
    # Packets without the barrier bit start while their predecessor still runs (in-kernel signal pipelines),
    # so inclusive durations overlap; exclusive times sum to the busy time.
    EXCL = {}
    cov_g, cov_e = None, 0.0
    for r in D:
        if r[0] != cov_g:
            cov_g, cov_e = r[0], 0.0
        EXCL[id(r)] = max(0.0, r[2] - max(r[1], cov_e))
        cov_e = max(cov_e, r[2])
    t0 = min(r[1] for r in D)
    gpus = sorted({r[0] for r in D})

    # host ranges
    H = []  # (name, b_ns, e_ns, step)
    marks = []  # (name, ns)
    stacks = collections.defaultdict(list)
    for tsc, flag, ptr, step, tag in prof.host:  # file order = emission order
        nm = prof.strings.get(ptr, f"host@{ptr:#x}")
        ns = clk.tsc_ns(tsc)
        if flag == 0:
            stacks[nm].append((ns, step))
        elif flag == 1:
            if stacks[nm]:
                b, st = stacks[nm].pop()
                H.append((nm, b, ns, st))
        else:
            marks.append((nm, ns))
    H.sort(key=lambda r: r[1])
    t0 = min([t0] + [h[1] for h in H])
    doorbells = sorted(ns for nm, ns in marks if nm == "doorbell")

    # causality check: device start must follow host enqueue (clock alignment sanity)
    slack = [r[1] - r[11] for r in D]
    viol = [s for s in slack if s < 0]

    steps_all = sorted({r[7] for r in D})
    stat_steps = [s for s in steps_all if s > a.skip_steps] or steps_all
    if a.step_phases:
        want = set(a.step_phases.split(","))
        has = {r[7] for r in D if PHASES.get(r[5], str(r[5])) in want}
        stat_steps = [s for s in stat_steps if s in has] or stat_steps
    if a.drop_step_phases:
        drop = set(a.drop_step_phases.split(","))
        bad = {r[7] for r in D if PHASES.get(r[5], str(r[5])) in drop}
        stat_steps = [s for s in stat_steps if s not in bad] or stat_steps
    S = set(stat_steps)
    DS = [r for r in D if r[7] in S]

    # ---------------- per step (per GPU) ----------------
    by_step_gpu = collections.defaultdict(list)
    for r in DS:
        by_step_gpu[(r[7], r[0])].append(r)
    host_by_step = collections.defaultdict(lambda: collections.defaultdict(float))
    for nm, b, e, st in H:
        host_by_step[st][nm] += (e - b) / 1e6
    step_rows = []
    step_win, gpu_compute = {}, {}
    for st in stat_steps:
        per = []
        for g in gpus:
            rs = by_step_gpu.get((st, g), [])
            if not rs:
                continue
            span = max(r[2] for r in rs) - min(r[1] for r in rs)
            busy = union_len([(r[1], r[2]) for r in rs])
            coll = union_len([(r[1], r[2]) for r in rs if is_collective(r[3])])
            ph = collections.defaultdict(list)
            for r in rs:
                ph[PHASES.get(r[5], str(r[5]))].append(r)
            ph_span = {k: max(x[2] for x in v) - min(x[1] for x in v) for k, v in ph.items()}
            per.append((g, span, busy, coll, ph_span, len(rs)))
        if not per:
            continue
        rs_all = [r for g in gpus for r in by_step_gpu.get((st, g), [])]
        wall = max(r[2] for r in rs_all) - min(r[1] for r in rs_all)
        step_win[st] = (min(r[1] for r in rs_all), max(r[2] for r in rs_all), wall / 1e6)
        for g in gpus:
            gpu_compute[(st, g)] = (
                sum(EXCL[id(r)] for r in by_step_gpu.get((st, g), []) if not is_collective(r[3])) / 1e6
            )
        m = lambda f, per=per: sum(f(p) for p in per) / len(per)
        row = {
            "step": st,
            "gpus": len(per),
            "dispatches_per_gpu": m(lambda p: p[5]),
            "span_ms": m(lambda p: p[1]) / 1e6,
            "wall_ms": wall / 1e6,
            "busy_ms": m(lambda p: p[2]) / 1e6,
            "idle_ms": m(lambda p: p[1] - p[2]) / 1e6,
            "collective_ms": m(lambda p: p[3]) / 1e6,
        }
        for k in sorted({k for p in per for k in p[4]}):
            row[f"{k}_span_ms"] = m(lambda p, k=k: p[4].get(k, 0.0)) / 1e6
        for k, v in host_by_step.get(st, {}).items():
            row[f"host_{k}_ms"] = v
        step_rows.append(row)

    # ---------------- per kernel ----------------
    total_span_ns = sum(r["span_ms"] for r in step_rows) * 1e6
    wall_ns = (max(r[2] for r in DS) - min(r[1] for r in DS)) if DS else 1
    ng = len(gpus)
    kern = collections.defaultdict(list)
    kexcl = collections.defaultdict(float)
    kphase = collections.defaultdict(set)
    for r in DS:
        kern[r[3]].append(r[2] - r[1])
        kexcl[r[3]] += EXCL[id(r)]
        kphase[r[3]].add(PHASES.get(r[5], str(r[5])))
    nst = max(1, len(stat_steps))
    krows = []
    for nm, ds in kern.items():
        tot = sum(ds)
        row = {
            "kernel": nm,
            "phases": "/".join(sorted(kphase[nm])),
            "calls": len(ds),
            "calls_per_step_gpu": len(ds) / nst / ng,
            "total_ms_per_step_gpu": tot / nst / ng / 1e6,
            "excl_ms_per_step_gpu": kexcl[nm] / nst / ng / 1e6,
            "pct_step_excl": 100.0 * kexcl[nm] / ng / total_span_ns if total_span_ns else 0.0,
            "mean_us": tot / len(ds) / 1e3,
            "p50_us": pct(ds, 50) / 1e3,
            "p90_us": pct(ds, 90) / 1e3,
            "p99_us": pct(ds, 99) / 1e3,
            "min_us": min(ds) / 1e3,
            "max_us": max(ds) / 1e3,
            "pct_step": 100.0 * tot / ng / total_span_ns if total_span_ns else 0.0,
            "pct_wall": 100.0 * tot / ng / (wall_ns * 1.0) if wall_ns else 0.0,
            "collective": is_collective(nm),
        }
        b = nbytes.get(nm) or nbytes.get(nm + ".bin")
        row["tb_s"] = (b / (tot / len(ds))) / 1e3 if b else ""
        krows.append(row)
    krows.sort(key=lambda r: -r["total_ms_per_step_gpu"])

    # ---------------- per phase / layer ----------------
    def group_rows(keyf):
        g = collections.defaultdict(list)
        gx = collections.defaultdict(float)
        for r in DS:
            g[keyf(r)].append(r[2] - r[1])
            gx[keyf(r)] += EXCL[id(r)]
        out = []
        for k, ds in g.items():
            tot = sum(ds)
            out.append(
                {
                    "key": k,
                    "calls": len(ds),
                    "total_ms_per_step_gpu": tot / nst / ng / 1e6,
                    "excl_ms_per_step_gpu": gx[k] / nst / ng / 1e6,
                    "pct_step_excl": 100.0 * gx[k] / ng / total_span_ns if total_span_ns else 0.0,
                    "mean_us": tot / len(ds) / 1e3,
                    "p50_us": pct(ds, 50) / 1e3,
                    "p90_us": pct(ds, 90) / 1e3,
                    "p99_us": pct(ds, 99) / 1e3,
                    "pct_step": 100.0 * tot / ng / total_span_ns if total_span_ns else 0.0,
                    "pct_wall": 100.0 * tot / ng / wall_ns if wall_ns else 0.0,
                }
            )
        return out

    prow = group_rows(lambda r: PHASES.get(r[5], str(r[5])))
    prow.sort(key=lambda r: -r["total_ms_per_step_gpu"])
    lrow = group_rows(lambda r: (PHASES.get(r[5], str(r[5])), r[4] if r[4] != 0xFF else -1))
    lrow.sort(key=lambda r: (r["key"][0], r["key"][1]))

    # ---------------- idle gaps ----------------
    gap_rows = []
    gap_cls = collections.defaultdict(float)
    gap_pairs = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for g in gpus:
        rs = [r for r in DS if r[0] == g]
        rs.sort(key=lambda r: r[1])
        cur_end, prev = None, None
        for r in rs:
            if cur_end is not None and r[1] > cur_end:
                gap = r[1] - cur_end
                i = bisect.bisect_left(doorbells, r[11])
                avail = doorbells[i] if i < len(doorbells) else r[11]
                cls = "host" if avail > cur_end else "device"
                if r[7] != prev[7]:
                    # non-consecutive stat steps (a step was dropped in between) or > 1 s of idle: the engine
                    # was waiting for work, not a per-step cost
                    cls = "idle_no_work" if (r[7] != prev[7] + 1 or gap > 1e9) else "step_boundary_" + cls
                gap_cls[cls] += gap
                k = (prev[3], r[3], cls)
                gp = gap_pairs[k]
                gp[0] += 1
                gp[1] += gap
                gp[2] = max(gp[2], gap)
                gp[3] += max(0.0, min(gap, avail - cur_end)) if cls == "host" else 0.0
            if cur_end is None or r[2] > cur_end:
                cur_end, prev = r[2], r
    for (pa, pb, cls), (cnt, tot, mx, hostpart) in gap_pairs.items():
        gap_rows.append(
            {
                "after": pa,
                "before": pb,
                "cls": cls,
                "count": cnt,
                "total_ms_per_step_gpu": tot / nst / ng / 1e6,
                "mean_us": tot / cnt / 1e3,
                "max_us": mx / 1e3,
            }
        )
    gap_rows.sort(key=lambda r: -r["total_ms_per_step_gpu"])

    # ---------------- write CSVs ----------------
    def wcsv(name, rows, cols=None):
        if not rows:
            return
        cols = cols or list(rows[0].keys())
        allc = list(cols) + [c for r in rows for c in r if c not in cols]
        seen, ordered = set(), []
        for c in allc:
            if c not in seen:
                seen.add(c)
                ordered.append(c)
        with open(os.path.join(a.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ordered)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    wcsv("kernels.csv", krows)
    wcsv("phases.csv", [dict(phase=r["key"], **{k: v for k, v in r.items() if k != "key"}) for r in prow])
    wcsv(
        "layers.csv",
        [dict(phase=r["key"][0], layer=r["key"][1], **{k: v for k, v in r.items() if k != "key"}) for r in lrow],
    )
    wcsv("steps.csv", step_rows)
    wcsv("gaps.csv", gap_rows)

    # rocprofv3-compatible kernel trace. Columns and value formats match `rocprofv3 --kernel-trace
    # --output-format csv` (rocprofiler-sdk 1.5.1, checked against a real run on gfx1250):
    # Agent_Id "Agent <KFD node id>" (GPU g = node g + 2 on this machine's KFD topology), timestamps in ns.
    # Plasm timestamps are CLOCK_MONOTONIC ns. LDS/scratch come from the kernel descriptor captured in
    # the profile (group/private_segment_fixed_size); VGPR/SGPR counts are not decoded (0).
    roc_cols = [
        "Kind",
        "Agent_Id",
        "Queue_Id",
        "Stream_Id",
        "Thread_Id",
        "Dispatch_Id",
        "Kernel_Id",
        "Kernel_Name",
        "Correlation_Id",
        "Start_Timestamp",
        "End_Timestamp",
        "LDS_Block_Size",
        "Scratch_Size",
        "VGPR_Count",
        "Accum_VGPR_Count",
        "SGPR_Count",
        "Workgroup_Size_X",
        "Workgroup_Size_Y",
        "Workgroup_Size_Z",
        "Grid_Size_X",
        "Grid_Size_Y",
        "Grid_Size_Z",
    ]
    kd = {}
    for va, blob in prof.blobs.items():
        if len(blob) >= 8:
            kd[va] = struct.unpack_from("<II", blob, 0)
    kid = {}
    with open(os.path.join(a.out, "kernel_trace.csv"), "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_NONNUMERIC)
        w.writerow(roc_cols)
        for i, r in enumerate(sorted(D, key=lambda r: r[1])):
            k = kid.setdefault(r[3], len(kid) + 1)
            lds, scratch = kd.get(r[12], (0, 0))
            w.writerow(
                [
                    "KERNEL_DISPATCH",
                    f"Agent {r[0] + 2}",
                    r[0] + 1,
                    0,
                    prof.header.get("pid", 0),
                    i + 1,
                    k,
                    r[3],
                    i + 1,
                    int(r[1]),
                    int(r[2]),
                    lds,
                    scratch,
                    0,
                    0,
                    0,
                    r[9],
                    1,
                    1,
                    r[8],
                    1,
                    1,
                ]
            )

    # ---------------- trace.json ----------------
    if a.trace_all:
        win = (min(steps_all), max(steps_all))
    elif a.trace_steps:
        lo, hi = a.trace_steps.split(":")
        win = (int(lo), int(hi))
    else:
        lo = stat_steps[0]
        win = (lo, lo + 11)
    TD = [r for r in D if win[0] <= r[7] <= win[1]]
    if TD:
        w0 = min(r[1] for r in TD) - 2e5
        w1 = max(r[2] for r in TD) + 2e5
    else:
        w0, w1 = t0, t0
    us = lambda ns: round((ns - t0) / 1e3, 3)
    ev = []
    HOST_PID = 100
    meta = json.loads(Path(a.meta_json).read_text()) if a.meta_json else {}
    meta.update(dict(kv.split("=", 1) for kv in a.meta if "=" in kv))
    meta.update(
        backend=prof.backend,
        profile=os.path.basename(a.profile),
        mode=prof.header.get("mode"),
        pid=prof.header.get("pid"),
        t0_monotonic_ns=int(t0),
        trace_steps=list(win),
        clock={str(k): v for k, v in clk.info.items()},
        tsc=clk.tsc_info,
        kernel_bin_sha256={short(f): h[:16] for f, h in sorted(bin_hash.items())},
    )
    ev.append({"ph": "M", "pid": HOST_PID, "name": "process_name", "args": {"name": "Host: muse_spark_kfd"}})
    ev.append({"ph": "M", "pid": HOST_PID, "name": "process_sort_index", "args": {"sort_index": 0}})
    ev.append({"ph": "M", "pid": HOST_PID, "tid": 1, "name": "thread_name", "args": {"name": "engine main thread"}})
    for g in gpus:
        ev.append({"ph": "M", "pid": g + 1, "name": "process_name", "args": {"name": f"GPU {g} (KFD node {g + 2})"}})
        ev.append({"ph": "M", "pid": g + 1, "name": "process_sort_index", "args": {"sort_index": g + 1}})
        ev.append({"ph": "M", "pid": g + 1, "tid": 1, "name": "thread_name", "args": {"name": "phase / layer"}})
        ev.append({"ph": "M", "pid": g + 1, "tid": 2, "name": "thread_name", "args": {"name": "AQL queue 0"}})
    # host ranges and doorbells in window
    for nm, b, e, st in H:
        if e < w0 or b > w1:
            continue
        ev.append(
            {
                "ph": "X",
                "pid": HOST_PID,
                "tid": 1,
                "name": nm,
                "cat": "host",
                "ts": us(b),
                "dur": round(us(e) - us(b), 3),
                "args": {"step": st},
            }
        )
    for nm, ns in marks:
        if w0 <= ns <= w1:
            ev.append({"ph": "i", "s": "t", "pid": HOST_PID, "tid": 1, "name": nm, "cat": "host", "ts": us(ns)})
    # step markers (global instants at the first dispatch of each step)
    first_of_step = {}
    for r in TD:
        if r[7] not in first_of_step or r[1] < first_of_step[r[7]]:
            first_of_step[r[7]] = r[1]
    for st, ns in sorted(first_of_step.items()):
        ev.append({"ph": "i", "s": "g", "pid": HOST_PID, "tid": 1, "name": f"step {st}", "cat": "step", "ts": us(ns)})
    # GPU dispatches: lane assignment for overlapping (barrier=0) packets
    flow_id = 0
    for g in gpus:
        rs = sorted([r for r in TD if r[0] == g], key=lambda r: r[1])
        lanes = []
        for r in rs:
            lane = next((i for i, le in enumerate(lanes) if le <= r[1]), None)
            if lane is None:
                lane = len(lanes)
                lanes.append(0)
                if lane:
                    ev.append(
                        {
                            "ph": "M",
                            "pid": g + 1,
                            "tid": 2 + lane,
                            "name": "thread_name",
                            "args": {"name": f"AQL queue 0 (overlap {lane})"},
                        }
                    )
            lanes[lane] = r[2]
            ph = PHASES.get(r[5], str(r[5]))
            ev.append(
                {
                    "ph": "X",
                    "pid": g + 1,
                    "tid": 2 + lane,
                    "name": r[3],
                    "cat": ph,
                    "ts": us(r[1]),
                    "dur": round(us(r[2]) - us(r[1]), 3),
                    "args": {
                        "layer": (r[4] if r[4] != 0xFF else None),
                        "phase": ph,
                        "aux": r[6],
                        "step": r[7],
                        "grid_x": r[8],
                        "wg_x": r[9],
                        "barrier": bool(r[10] & F_BARRIER),
                        "ib_replay": bool(r[10] & F_REPLAY),
                        "enqueue_to_start_us": round((r[1] - r[11]) / 1e3, 3),
                    },
                }
            )
        # phase / layer track
        cur = None
        segs = []
        for r in rs:
            key = (r[7], r[5])
            if cur is None or cur[0] != key:
                cur = [key, r[1], r[2], []]
                segs.append(cur)
            cur[2] = max(cur[2], r[2])
            cur[3].append(r)
        for i, (key, b, e, rr) in enumerate(segs):
            if i + 1 < len(segs):
                e = min(e, segs[i + 1][1])
            ph = PHASES.get(key[1], str(key[1]))
            ev.append(
                {
                    "ph": "X",
                    "pid": g + 1,
                    "tid": 1,
                    "name": ph,
                    "cat": "phase",
                    "ts": us(b),
                    "dur": round(us(e) - us(b), 3),
                    "args": {"step": key[0]},
                }
            )
            lay = []
            for r in rr:
                if r[4] == 0xFF:
                    continue
                if lay and lay[-1][0] == r[4]:
                    lay[-1][2] = max(lay[-1][2], r[2])
                else:
                    lay.append([r[4], r[1], r[2]])
            for j, (L, lb, le) in enumerate(lay):
                if j + 1 < len(lay):
                    le = min(le, lay[j + 1][1])
                le = min(le, e)
                if le > lb:
                    ev.append(
                        {
                            "ph": "X",
                            "pid": g + 1,
                            "tid": 1,
                            "name": f"L{L}",
                            "cat": "layer",
                            "ts": us(lb),
                            "dur": round(us(le) - us(lb), 3),
                            "args": {"step": key[0], "layer": L},
                        }
                    )
        # flows host enqueue -> dispatch
        if a.flows != "none":
            seen = set()
            for r in rs:
                if a.flows == "first":
                    key = (r[7], r[5])
                    if key in seen:
                        continue
                    seen.add(key)
                flow_id += 1
                ev.append(
                    {
                        "ph": "s",
                        "id": flow_id,
                        "pid": HOST_PID,
                        "tid": 1,
                        "name": "enqueue",
                        "cat": "flow",
                        "ts": us(r[11]),
                    }
                )
                ev.append(
                    {
                        "ph": "f",
                        "bp": "e",
                        "id": flow_id,
                        "pid": g + 1,
                        "tid": 2,
                        "name": "enqueue",
                        "cat": "flow",
                        "ts": us(r[1]),
                    }
                )
    # counters
    ncount = 0
    if a.counters and os.path.exists(a.counters):
        with open(a.counters) as f:
            for row in csv.DictReader(f):
                ns = float(row["t_mono_ns"])
                if not (w0 <= ns <= w1):
                    continue
                dev = row["device"]
                if dev.startswith("cpu"):
                    pid = HOST_PID
                    name = f"{dev} {row['metric']}"
                else:
                    pid = 200 + int(row.get("dev_index", 0))
                    name = row["metric"]
                try:
                    val = float(row["value"])
                except ValueError:
                    continue
                ev.append({"ph": "C", "pid": pid, "name": name, "ts": us(ns), "args": {"value": val}})
                ncount += 1
        devs = {}
        with open(a.counters) as f:
            for row in csv.DictReader(f):
                if not row["device"].startswith("cpu"):
                    devs[int(row.get("dev_index", 0))] = row["device"] + " (" + row.get("gpus", "") + ")"
        for i, nm in devs.items():
            ev.append({"ph": "M", "pid": 200 + i, "name": "process_name", "args": {"name": f"Device {nm} counters"}})
            ev.append({"ph": "M", "pid": 200 + i, "name": "process_sort_index", "args": {"sort_index": 50 + i}})
    trace = {"traceEvents": ev, "displayTimeUnit": "ns", "otherData": {"plasm": meta}}
    with open(os.path.join(a.out, "trace.json"), "w") as f:
        json.dump(trace, f, separators=(",", ":"))

    # ---------------- summary + markdown ----------------
    summ = {
        "label": a.label,
        "records": len(prof.disp),
        "usable": len(D),
        "unusable_ts": bad_ts,
        "dropped": (prof.stats[-1][0] if prof.stats else 0),
        "truncated": prof.truncated,
        "unresolved_code_objects": unresolved,
        "steps_total": len(steps_all),
        "steps_stats": len(stat_steps),
        "skip_steps": a.skip_steps,
        "gpus": gpus,
        "clock": clk.info,
        "tsc": clk.tsc_info,
        "causality": {
            "dispatches": len(slack),
            "violations": len(viol),
            "min_enqueue_to_start_us": min(slack) / 1e3 if slack else 0,
            "p01_enqueue_to_start_us": pct(slack, 1) / 1e3 if slack else 0,
        },
        "mean_step": (
            {k: sum(r.get(k, 0) for r in step_rows) / len(step_rows) for k in step_rows[0]} if step_rows else {}
        ),
        "idle_gap_ms_per_step_gpu": {k: v / nst / ng / 1e6 for k, v in gap_cls.items()},
        "trace_window": win,
        "trace_events": len(ev),
        "counter_events": ncount,
        "meta": meta,
    }
    Path(os.path.join(a.out, "summary.json")).write_text(json.dumps(summ, indent=1, default=str))

    L = []
    L.append(f"# Plasm kernel profile {a.label}\n")
    L.append(
        f"profile `{os.path.basename(a.profile)}`, backend `{prof.backend}`, mode {prof.header.get('mode')}, "
        f"{len(D)} dispatches with timestamps ({bad_ts} without, {summ['dropped']} dropped), "
        f"{len(gpus)} GPUs, steps {stat_steps[0]}..{stat_steps[-1]} used for statistics "
        f"(first {a.skip_steps} skipped"
        + (f"; only steps with phases {a.step_phases}" if a.step_phases else "")
        + (f"; steps with phases {a.drop_step_phases} dropped" if a.drop_step_phases else "")
        + ").\n"
    )
    ci = clk.info.get(gpus[0], {})
    L.append(
        f"Device clock: {ci.get('ticks_hz', 0) / 1e6:.3f} MHz fitted over {ci.get('samples')} KFD clock-counter "
        f"samples ({ci.get('span_s', 0):.1f} s); fit residual rms {ci.get('resid_rms_ns', 0):.0f} ns, max "
        f"{ci.get('resid_max_ns', 0):.0f} ns; ioctl bracket {ci.get('bracket_mean_ns', 0):.0f} ns. "
        f"Host TSC {clk.tsc_info['tsc_hz'] / 1e6:.1f} MHz. Causality: {len(viol)} of {len(slack)} dispatches "
        f"start before their host enqueue (min slack {summ['causality']['min_enqueue_to_start_us']:.2f} us).\n"
    )
    if step_rows:
        ms = summ["mean_step"]
        L.append("## Mean step (per GPU, averaged over GPUs)\n")
        L.append("| metric | ms |\n|---|---|")
        for k, v in ms.items():
            if k.endswith("_ms"):
                L.append(f"| {k} | {v:.3f} |")
        L.append(f"| dispatches per GPU | {ms.get('dispatches_per_gpu', 0):.0f} |\n")
        L.append(
            "`span` = first dispatch start to last dispatch end on a GPU within the step; `busy` = union of "
            "dispatch intervals; `idle` = span - busy; `collective` = union of collective kernels; "
            "`<phase>_span` = first-to-last dispatch of that phase; `host_*` = host ranges.\n"
        )
    if a.counters and os.path.exists(a.counters):
        crow, cmd = counter_steps(a.counters, step_win, gpu_compute)
        wcsv("counters_steps.csv", crow)
        L.extend(cmd)
    L.append("## Idle gaps between dispatches (ms per step per GPU)\n")
    L.append("| class | ms |\n|---|---|")
    for k, v in sorted(summ["idle_gap_ms_per_step_gpu"].items()):
        L.append(f"| {k if k.startswith('idle') else k + '-bound'} | {v:.3f} |")
    L.append(
        "\n`host`-bound: the next packet's doorbell (or its enqueue) came after the GPU went idle. "
        "`device`-bound: the packet was already visible to the CP (launch latency, barrier/acquire fence, "
        "dependency wait). `step_boundary_*`: the gap between the last dispatch of one step and the first of "
        "the next (host argmax read-back, accept/emit, next step's enqueue). `idle_no_work`: gaps across a dropped "
        "step or longer than 1 s (server waiting for requests); not a per-step cost.\n"
    )
    L.append(
        "Top gaps:\n\n| after | before | class | count | ms/step/GPU | mean us | max us |\n|---|---|---|---|---|---|---|"
    )
    for r in gap_rows[:15]:
        L.append(
            f"| {r['after']} | {r['before']} | {r['cls']} | {r['count']} | {r['total_ms_per_step_gpu']:.3f} | "
            f"{r['mean_us']:.1f} | {r['max_us']:.1f} |"
        )
    L.append("\n## Kernels (sorted by time per step per GPU)\n")
    L.append(
        "`ms/step/GPU` and the percentiles use inclusive durations (CP start to end). Packets without the "
        "barrier bit start while their predecessor still runs (signal-pipelined kernels), so inclusive times "
        "overlap and can sum past 100 %. `excl` = time not overlapped by an earlier dispatch on the same GPU; "
        "exclusive times add up to the busy time.\n"
    )
    L.append(
        "| kernel | phase | calls/step/GPU | ms/step/GPU | excl ms | mean us | p50 | p90 | p99 | % step | excl % step | % wall | TB/s |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in krows[:40]:
        tb = f"{r['tb_s']:.2f}" if r["tb_s"] != "" else ""
        L.append(
            f"| {r['kernel']} | {r['phases']} | {r['calls_per_step_gpu']:.1f} | {r['total_ms_per_step_gpu']:.3f} | "
            f"{r['excl_ms_per_step_gpu']:.3f} | {r['mean_us']:.1f} | {r['p50_us']:.1f} | {r['p90_us']:.1f} | "
            f"{r['p99_us']:.1f} | {r['pct_step']:.1f} | {r['pct_step_excl']:.1f} | {r['pct_wall']:.1f} | {tb} |"
        )
    L.append("\n## Phases\n")
    L.append(
        "| phase | calls | ms/step/GPU | excl ms | mean us | p50 | p90 | p99 | % step | excl % step | % wall |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for r in prow:
        L.append(
            f"| {r['key']} | {r['calls']} | {r['total_ms_per_step_gpu']:.3f} | {r['excl_ms_per_step_gpu']:.3f} | "
            f"{r['mean_us']:.1f} | {r['p50_us']:.1f} | {r['p90_us']:.1f} | {r['p99_us']:.1f} | {r['pct_step']:.1f} | "
            f"{r['pct_step_excl']:.1f} | {r['pct_wall']:.1f} |"
        )
    L.append("\n## Layers (phase, layer; -1 = outside the layer loop)\n")
    L.append(
        "| phase | layer | calls | ms/step/GPU | excl ms | mean us | p50 | p90 | p99 |\n|---|---|---|---|---|---|---|---|---|"
    )
    for r in lrow:
        L.append(
            f"| {r['key'][0]} | {r['key'][1]} | {r['calls']} | {r['total_ms_per_step_gpu']:.3f} | "
            f"{r['excl_ms_per_step_gpu']:.3f} | {r['mean_us']:.1f} | {r['p50_us']:.1f} | {r['p90_us']:.1f} | "
            f"{r['p99_us']:.1f} |"
        )
    L.append(
        "\nPer-step rows: `steps.csv`. Note ms/step/GPU sums kernel durations; overlapping (barrier=0) "
        "dispatches can make the sum exceed the busy time.\n"
    )
    Path(os.path.join(a.out, "hotspots.md")).write_text("\n".join(L) + "\n")
    print(
        json.dumps(
            {
                k: summ[k]
                for k in (
                    "records",
                    "usable",
                    "unusable_ts",
                    "dropped",
                    "steps_stats",
                    "causality",
                    "idle_gap_ms_per_step_gpu",
                )
            },
            default=str,
        )
    )
    print("mean_step:", json.dumps({k: round(v, 3) for k, v in summ["mean_step"].items()}))


if __name__ == "__main__":
    main()
