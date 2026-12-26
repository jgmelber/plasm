# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Benchmark & verify Ergo elementwise kernels (ag_consume, ag_consume_mx, boundary_attn,
boundary_moe, moe_combine_m32, moe_combine_m32_ns) across small, med, and large M on gfx1250.

Rooflines: HBM = 17 TB/s, launch = 1.5 us.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

H = 8192
SENT = np.uint16(0x8000)
HBM_TB_S = 17.0
LAUNCH_US = 1.5


def bf16_encode(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_decode(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def bf16_round(a):
    return bf16_decode(bf16_encode(a))


def bf16_sanitize(u16):
    return np.where(u16 == SENT, np.uint16(0), u16)


def mx_scale_e(amax):
    u = (amax.astype(np.float32) * np.float32(1.0 / 448.0)).view(np.uint32)
    e = (u >> 23) & 0xFF
    e = np.where(((u & 0x7FFFFF) != 0) & (e < 254), e + 1, e)
    return np.maximum(e, 1).astype(np.uint8)


def e4m3_encode(x):
    # Exact IEEE/OCP E4M3FN RNE matching gfx1250 v_cvt_pk_fp8_f32
    x = np.asarray(x, dtype=np.float32)
    sign = (x.view(np.uint32) >> 31) & 1
    ax = np.abs(x)
    ax = np.minimum(ax, np.float32(448.0))
    # Build LUT of all 128 positive E4M3FN values (0..126, 127=NaN)
    codes = np.arange(127, dtype=np.uint32)
    exp = (codes >> 3) & 0xF
    man = codes & 0x7
    vals = np.where(exp == 0, man * (2.0**-9), (1.0 + man / 8.0) * (2.0 ** (exp.astype(np.float64) - 7)))
    vals = vals.astype(np.float32)
    # Find nearest with ties to even
    idx = np.searchsorted(vals, ax, side="left")
    idx = np.clip(idx, 0, 126)
    lo = np.maximum(idx - 1, 0)
    hi = idx
    d_lo = ax - vals[lo]
    d_hi = vals[hi] - ax
    pick = np.where(d_hi < d_lo, hi, np.where(d_lo < d_hi, lo, np.where((lo & 1) == 0, lo, hi)))
    return ((sign << 7) | pick.astype(np.uint32)).astype(np.uint8)


def mxfp8_quant(v):
    r, c = v.shape
    g = v.reshape(r, c // 32, 32)
    e = mx_scale_e(np.abs(g).max(-1))
    inv = ((254 - e.astype(np.uint32)) << 23).view(np.float32)
    q = e4m3_encode(g * inv[..., None])
    return q.reshape(r, c), e


def run_krun(krun, spec_txt, tmpdir):
    p = tmpdir / "spec.txt"
    p.write_text(spec_txt)
    r = subprocess.run([str(krun), str(p)], capture_output=True, text=True)  # noqa: PLW1510
    if r.returncode != 0:
        print(r.stdout, r.stderr, file=sys.stderr)
        raise SystemExit(f"krun failed ({r.returncode})")
    times = []
    for ln in r.stdout.splitlines():
        m = re.match(r"time line \d+:\s+([0-9.]+)\s+us", ln)
        if m:
            times.append(float(m.group(1)))
    return times


def report(label, M, us, nbytes):
    tb_s = (nbytes / (us * 1e-6)) / 1e12
    floor_us = max(nbytes / (HBM_TB_S * 1e12) * 1e6, 0.0) + LAUNCH_US
    pct = 100.0 * floor_us / us
    print(
        f"  {label:28s} M={M:4d}: {us:7.2f} us  {tb_s:5.2f} TB/s  (floor {floor_us:5.2f} us, {pct:5.1f}%)", flush=True
    )


def bench_ag(args, mx):
    tmpdir = Path(tempfile.mkdtemp(prefix="ew_ag_"))
    rng = np.random.default_rng(0)
    kargs_sz = 56 if mx else 40
    # Check accuracy at M=64
    if args.check:
        S = 64
        xb = bf16_sanitize(bf16_encode(rng.standard_normal((S, H)) * np.exp(rng.standard_normal((S, 1)))))
        xp = tmpdir / "xg.in"
        xb.tofile(xp)
        gx = S * (H // args.ch)
        lines = [
            f"buf xg {xb.nbytes} file {xp}",
            f"buf xo {S * H * 2} fill 0x7F",
        ]
        if mx:
            lines += [f"buf xq {S * H} fill 0x7F", f"buf xs {S * H // 32} fill 0x7F"]
        lines += [
            f"kernel {Path(args.bin).resolve()}",
            f"block {args.block}",
            f"grid {gx}",
            f"lds {args.lds}",
            f"kargs {kargs_sz}",
            "arg 0 ptr xg",
            "arg 8 ptr xo",
        ]
        if mx:
            lines += ["arg 16 ptr xq", "arg 24 ptr xs", f"arg 32 i32 {S}", "arg 40 null", "arg 48 null"]
        else:
            lines += [f"arg 16 i32 {S}", "arg 24 null", "arg 32 null"]
        lines += ["run", f"dump xg {tmpdir}/xg.out", f"dump xo {tmpdir}/xo.out"]
        if mx:
            lines += [f"dump xq {tmpdir}/xq.out", f"dump xs {tmpdir}/xs.out"]
        run_krun(args.krun, "\n".join(lines) + "\n", tmpdir)
        xg_out = np.fromfile(tmpdir / "xg.out", dtype=np.uint16).reshape(S, H)
        xo_out = np.fromfile(tmpdir / "xo.out", dtype=np.uint16).reshape(S, H)
        ok = bool(np.array_equal(xo_out, xb)) and bool((xg_out == SENT).all())
        if mx:
            xq_out = np.fromfile(tmpdir / "xq.out", dtype=np.uint8).reshape(S, H)
            xs_out = np.fromfile(tmpdir / "xs.out", dtype=np.uint8).reshape(S, H // 32)
            q_ref, e_ref = mxfp8_quant(bf16_decode(xb))
            okq = bool(np.array_equal(xs_out, e_ref)) and bool(np.array_equal(xq_out, q_ref))
            print(
                f"  CHECK {'PASS' if (ok and okq) else 'FAIL'} copy={ok} scales={np.mean(xs_out == e_ref):.6f} codes={np.mean(xq_out == q_ref):.6f}",
                flush=True,
            )
            if not (ok and okq):
                sys.exit(1)
        else:
            print(f"  CHECK {'PASS' if ok else 'FAIL'} copy={ok} reset={(xg_out == SENT).all()}", flush=True)
            if not ok:
                sys.exit(1)

    for S in args.ms:
        nc = 28 if S <= 448 else (16 if S <= 1024 else 8)
        gx = S * (H // args.ch)
        lines = [f"buf xg{c} {S * H * 2} u16 0x3c00" for c in range(nc)]
        lines += [f"buf xo {S * H * 2} zero"]
        if mx:
            lines += [f"buf xq {S * H} zero", f"buf xs {S * H // 32} zero"]
        lines += [
            f"kernel {Path(args.bin).resolve()}",
            f"block {args.block}",
            f"grid {gx}",
            f"lds {args.lds}",
            f"kargs {kargs_sz}",
            "arg 0 ptr xg0",
            "arg 8 ptr xo",
        ]
        if mx:
            lines += ["arg 16 ptr xq", "arg 24 ptr xs", f"arg 32 i32 {S}", "arg 40 null", "arg 48 null"]
        else:
            lines += [f"arg 16 i32 {S}", "arg 24 null", "arg 32 null"]
        lines += ["rotate 0 " + " ".join(f"xg{c}" for c in range(nc))]
        warm = 12 if nc >= 28 else (4 if nc >= 16 else 2)
        lines += [f"time {warm} {nc - warm}"]
        us = run_krun(args.krun, "\n".join(lines) + "\n", tmpdir)[0]
        # Bytes: read XG (2B) + reset XG (2B) + write XOut (2B) [+ write XQ (1B) + write XS (1/32 B)]
        bpe = 6.0 + (1.03125 if mx else 0.0)
        report(args.label, S, us, S * H * bpe)


def bench_boundary(args, has_shared):
    tmpdir = Path(tempfile.mkdtemp(prefix="ew_bnd_"))
    rng = np.random.default_rng(1)
    eps = 1e-12
    kargs_sz = 128 if has_shared else 112
    if args.check:
        R = 16
        my_rank = 1
        parts = bf16_sanitize(bf16_encode(rng.standard_normal((4, R, H))))
        sparts = bf16_sanitize(bf16_encode(rng.standard_normal((4, R, H))))
        res = rng.standard_normal((R, H)).astype(np.float32)
        w = [(rng.random(H) + 0.5).astype(np.float32) for _ in range(5)]
        for nm, arr in [
            ("inbox", parts),
            ("sinbox", sparts),
            ("res", res),
            ("sscale", w[0]),
            ("postw", w[1]),
            ("bc", w[2]),
            ("rc", w[3]),
            ("nextw", w[4]),
        ]:
            arr.tofile(tmpdir / f"{nm}.in")
        lines = [
            f"buf inbox {parts.nbytes} file {tmpdir}/inbox.in",
            f"buf sinbox {sparts.nbytes} file {tmpdir}/sinbox.in",
            f"buf res {res.nbytes} file {tmpdir}/res.in",
            f"buf sscale {w[0].nbytes} file {tmpdir}/sscale.in",
            f"buf postw {w[1].nbytes} file {tmpdir}/postw.in",
            f"buf bc {w[2].nbytes} file {tmpdir}/bc.in",
            f"buf rc {w[3].nbytes} file {tmpdir}/rc.in",
            f"buf nextw {w[4].nbytes} file {tmpdir}/nextw.in",
        ] + [f"buf xg{i} {4 * R * H * 2} fill 0x80" for i in range(4)]
        lines += [
            f"kernel {Path(args.bin).resolve()}",
            f"block {args.block}",
            f"grid {R}",
            f"lds {args.lds}",
            f"kargs {kargs_sz}",
        ]
        if has_shared:
            lines += [
                "arg 0 ptr inbox",
                "arg 8 ptr sinbox",
                "arg 16 ptr res",
                "arg 24 ptr sscale",
                "arg 32 ptr postw",
                "arg 40 ptr bc",
                "arg 48 ptr rc",
                "arg 56 ptr nextw",
                "arg 64 ptr xg0",
                "arg 72 ptr xg1",
                "arg 80 ptr xg2",
                "arg 88 ptr xg3",
                f"arg 96 i32 {R}",
                f"arg 100 i32 {my_rank}",
                f"arg 104 f32 {eps!r}",
                "arg 112 null",
                "arg 120 null",
            ]
        else:
            lines += [
                "arg 0 ptr inbox",
                "arg 8 ptr res",
                "arg 16 ptr postw",
                "arg 24 ptr bc",
                "arg 32 ptr rc",
                "arg 40 ptr nextw",
                "arg 48 ptr xg0",
                "arg 56 ptr xg1",
                "arg 64 ptr xg2",
                "arg 72 ptr xg3",
                f"arg 80 i32 {R}",
                f"arg 84 i32 {my_rank}",
                f"arg 88 f32 {eps!r}",
                "arg 96 null",
                "arg 104 null",
            ]
        lines += [
            "run",
            f"dump inbox {tmpdir}/inbox.out",
            f"dump res {tmpdir}/res.out",
            f"dump xg0 {tmpdir}/xg0.out",
            f"dump xg3 {tmpdir}/xg3.out",
        ]
        if has_shared:
            lines.append(f"dump sinbox {tmpdir}/sinbox.out")
        run_krun(args.krun, "\n".join(lines) + "\n", tmpdir)
        # Reference
        branch = bf16_round(bf16_decode(parts).sum(axis=0))
        if has_shared:
            sh = bf16_round(bf16_decode(sparts).sum(axis=0))
            sh = bf16_round(sh / np.sqrt((sh * sh).mean(-1, keepdims=True) + eps) * w[0])
            branch = bf16_round(branch + sh)
        branch = branch / np.sqrt((branch * branch).mean(-1, keepdims=True) + eps) * w[1]
        res_ref = w[2] * branch + w[3] * res
        x_ref = bf16_sanitize(bf16_encode(res_ref / np.sqrt((res_ref * res_ref).mean(-1, keepdims=True) + eps) * w[4]))
        res_got = np.fromfile(tmpdir / "res.out", dtype=np.float32).reshape(R, H)
        xg0_got = np.fromfile(tmpdir / "xg0.out", dtype=np.uint16).reshape(4 * R, H)[my_rank * R : (my_rank + 1) * R]
        xg3_got = np.fromfile(tmpdir / "xg3.out", dtype=np.uint16).reshape(4 * R, H)[my_rank * R : (my_rank + 1) * R]
        inb_got = np.fromfile(tmpdir / "inbox.out", dtype=np.uint16)
        rel_res = float(np.linalg.norm(res_got - res_ref) / np.linalg.norm(res_ref))
        rel_x = float(np.linalg.norm(bf16_decode(xg0_got) - bf16_decode(x_ref)) / np.linalg.norm(bf16_decode(x_ref)))
        ok = (
            (rel_res < 1e-4)
            and (rel_x < 5e-3)
            and bool(np.array_equal(xg0_got, xg3_got))
            and bool((inb_got == SENT).all())
            and bool((xg0_got != SENT).all())
        )
        if has_shared:
            sinb_got = np.fromfile(tmpdir / "sinbox.out", dtype=np.uint16)
            ok &= bool((sinb_got == SENT).all())
        print(
            f"  CHECK {'PASS' if ok else 'FAIL'} rel_res={rel_res:.2e} rel_x={rel_x:.2e} reset={(inb_got == SENT).all()}",
            flush=True,
        )
        if not ok:
            sys.exit(1)

    for M in args.ms:
        R = max(1, M // 4)
        nc = 28 if R <= 112 else (16 if R <= 256 else 8)
        lines = [f"buf inb{c} {4 * R * H * 2} u16 0x3c00" for c in range(nc)]
        if has_shared:
            lines += [f"buf sinb{c} {4 * R * H * 2} u16 0x3c00" for c in range(nc)]
        lines += [f"buf res {R * H * 4} zero"]
        for nm in ("sscale", "postw", "bc", "rc", "nextw"):
            lines += [f"buf {nm} {H * 4} zero"]
        lines += [f"buf xg{i} {4 * R * H * 2} zero" for i in range(4)]
        lines += [
            f"kernel {Path(args.bin).resolve()}",
            f"block {args.block}",
            f"grid {R}",
            f"lds {args.lds}",
            f"kargs {kargs_sz}",
        ]
        if has_shared:
            lines += [
                "arg 0 ptr inb0",
                "arg 8 ptr sinb0",
                "arg 16 ptr res",
                "arg 24 ptr sscale",
                "arg 32 ptr postw",
                "arg 40 ptr bc",
                "arg 48 ptr rc",
                "arg 56 ptr nextw",
                "arg 64 ptr xg0",
                "arg 72 ptr xg1",
                "arg 80 ptr xg2",
                "arg 88 ptr xg3",
                f"arg 96 i32 {R}",
                "arg 100 i32 0",
                f"arg 104 f32 {eps!r}",
                "arg 112 null",
                "arg 120 null",
                "rotate 0 " + " ".join(f"inb{c}" for c in range(nc)),
                "rotate 8 " + " ".join(f"sinb{c}" for c in range(nc)),
            ]
        else:
            lines += [
                "arg 0 ptr inb0",
                "arg 8 ptr res",
                "arg 16 ptr postw",
                "arg 24 ptr bc",
                "arg 32 ptr rc",
                "arg 40 ptr nextw",
                "arg 48 ptr xg0",
                "arg 56 ptr xg1",
                "arg 64 ptr xg2",
                "arg 72 ptr xg3",
                f"arg 80 i32 {R}",
                "arg 84 i32 0",
                f"arg 88 f32 {eps!r}",
                "arg 96 null",
                "arg 104 null",
                "rotate 0 " + " ".join(f"inb{c}" for c in range(nc)),
            ]
        warm = 12 if nc >= 28 else (4 if nc >= 16 else 2)
        lines += [f"time {warm} {nc - warm}"]
        us = run_krun(args.krun, "\n".join(lines) + "\n", tmpdir)[0]
        # Bytes per owned row R:
        #   attn: read 4*2B inbox + reset 4*2B inbox + read 4B res + write 4B res + write 4*2B xg = 32 B/elem + 4*H*4 weights
        #   moe:  + read 4*2B sinbox + reset 4*2B sinbox = 48 B/elem + 5*H*4 weights
        bpe = 48.0 if has_shared else 32.0
        nbytes = R * H * bpe + (5 if has_shared else 4) * H * 4
        report(args.label, M, us, nbytes)


def bench_combine(args, has_shared):
    tmpdir = Path(tempfile.mkdtemp(prefix="ew_cmb_"))
    rng = np.random.default_rng(2)
    eps = 1e-12
    BM, TOPK, E = 32, 8, 64
    kargs_sz = 136

    def make_routing(S):
        # Fast vectorized EP4 routing: each token picks 8 distinct experts out of 256, ~2 land on rank 0 (0..63)
        tok_slot = np.full((S, TOPK), -1, dtype=np.int32)
        topk_w = rng.uniform(0.05, 0.25, size=(S, TOPK)).astype(np.float32)
        picks = np.argpartition(rng.random((S, 256)), TOPK, axis=1)[:, :TOPK]
        exp_toks = [[] for _ in range(E)]
        ts, ks = np.nonzero(picks < E)
        for t, k in zip(ts.tolist(), ks.tolist()):
            exp_toks[int(picks[t, k])].append((t, k))
        tile_e = []
        slot = 0
        for ex in range(E):
            lst = exp_toks[ex]
            if not lst:
                continue
            nt = (len(lst) + BM - 1) // BM
            for ti in range(nt):
                tile_e.append(ex)
                for idx, (t, k) in enumerate(lst[ti * BM : (ti + 1) * BM]):
                    tok_slot[t, k] = slot + idx
                slot += BM
        if slot == 0:
            tile_e = [0]
            slot = BM
            tok_slot[0, 0] = 0
        return tok_slot, topk_w, np.array(tile_e, dtype=np.int32), slot

    if args.check:
        S = 64
        R = S // 4
        tok_slot, topk_w, tile_e, nslots = make_routing(S)
        y = bf16_encode(rng.standard_normal((nslots, H)))
        escale = (rng.random((E, H)) + 0.5).astype(np.float32)
        shared = bf16_sanitize(bf16_encode(rng.standard_normal((S, H))))
        for nm, arr in [
            ("y", y),
            ("tile_e", tile_e),
            ("tok_slot", tok_slot),
            ("topk_w", topk_w),
            ("escale", escale),
            ("shared", shared),
        ]:
            arr.tofile(tmpdir / f"{nm}.in")
        lines = (
            [
                f"buf y {y.nbytes} file {tmpdir}/y.in",
                f"buf tile_e {tile_e.nbytes} file {tmpdir}/tile_e.in",
                f"buf tok_slot {tok_slot.nbytes} file {tmpdir}/tok_slot.in",
                f"buf topk_w {topk_w.nbytes} file {tmpdir}/topk_w.in",
                f"buf escale {escale.nbytes} file {tmpdir}/escale.in",
                f"buf shared {shared.nbytes} file {tmpdir}/shared.in",
            ]
            + [f"buf inb{i} {R * H * 2} fill 0x80" for i in range(4)]
            + [f"buf sinb{i} {R * H * 2} fill 0x80" for i in range(4)]
        )
        lines += [
            f"kernel {Path(args.bin).resolve()}",
            f"block {args.block}",
            f"grid {S}",
            f"lds {args.lds}",
            f"kargs {kargs_sz}",
            "arg 0 ptr y",
            "arg 8 ptr tile_e",
            "arg 16 ptr tok_slot",
            "arg 24 ptr topk_w",
            "arg 32 ptr escale",
        ]
        lines += [
            "arg 40 ptr shared",
            "arg 48 ptr inb0",
            "arg 56 ptr inb1",
            "arg 64 ptr inb2",
            "arg 72 ptr inb3",
            "arg 80 ptr sinb0",
            "arg 88 ptr sinb1",
            "arg 96 ptr sinb2",
            "arg 104 ptr sinb3",
            f"arg 112 i32 {R}",
            f"arg 116 f32 {eps!r}",
            "arg 120 null",
            "arg 128 null",
        ]
        lines += ["run"] + [f"dump inb{i} {tmpdir}/inb{i}.out" for i in range(4)]
        if has_shared:
            lines += [f"dump sinb{i} {tmpdir}/sinb{i}.out" for i in range(4)]
        run_krun(args.krun, "\n".join(lines) + "\n", tmpdir)
        yf = bf16_decode(y)
        ref = np.zeros((S, H), dtype=np.float32)
        for t in range(S):
            for k in range(TOPK):
                s = tok_slot[t, k]
                if s < 0:
                    continue
                xr = yf[s]
                yr = bf16_round(xr / np.sqrt((xr * xr).mean() + eps) * escale[tile_e[s // BM]])
                ref[t] += yr * float(topk_w[t, k])
        ref_u16 = bf16_sanitize(bf16_encode(ref))
        got_u16 = np.concatenate(
            [np.fromfile(tmpdir / f"inb{i}.out", dtype=np.uint16).reshape(R, H) for i in range(4)], axis=0
        )
        rel = float(
            np.linalg.norm(bf16_decode(got_u16) - bf16_decode(ref_u16)) / (np.linalg.norm(bf16_decode(ref_u16)) + 1e-12)
        )
        ok = (rel < 5e-3) and bool((got_u16 != SENT).all())
        if has_shared:
            sgot = np.concatenate(
                [np.fromfile(tmpdir / f"sinb{i}.out", dtype=np.uint16).reshape(R, H) for i in range(4)], axis=0
            )
            ok &= bool(np.array_equal(sgot, shared))
        print(f"  CHECK {'PASS' if ok else 'FAIL'} rel={rel:.2e} no_sent={(got_u16 != SENT).all()}", flush=True)
        if not ok:
            sys.exit(1)

    for S in args.ms:
        R = max(1, S // 4)
        tok_slot, topk_w, tile_e, nslots = make_routing(S)
        for nm, arr in [("tile_e", tile_e), ("tok_slot", tok_slot), ("topk_w", topk_w)]:
            arr.tofile(tmpdir / f"{nm}_{S}.in")
        lines = (
            [
                f"buf y {nslots * H * 2} u16 0x3c00",
                f"buf tile_e {tile_e.nbytes} file {tmpdir}/tile_e_{S}.in",
                f"buf tok_slot {tok_slot.nbytes} file {tmpdir}/tok_slot_{S}.in",
                f"buf topk_w {topk_w.nbytes} file {tmpdir}/topk_w_{S}.in",
                f"buf escale {E * H * 4} zero",
                f"buf shared {S * H * 2} u16 0x3c00",
            ]
            + [f"buf inb{i} {R * H * 2} zero" for i in range(4)]
            + [f"buf sinb{i} {R * H * 2} zero" for i in range(4)]
        )
        lines += [
            f"kernel {Path(args.bin).resolve()}",
            f"block {args.block}",
            f"grid {S}",
            f"lds {args.lds}",
            f"kargs {kargs_sz}",
            "arg 0 ptr y",
            "arg 8 ptr tile_e",
            "arg 16 ptr tok_slot",
            "arg 24 ptr topk_w",
            "arg 32 ptr escale",
        ]
        lines += [
            "arg 40 ptr shared",
            "arg 48 ptr inb0",
            "arg 56 ptr inb1",
            "arg 64 ptr inb2",
            "arg 72 ptr inb3",
            "arg 80 ptr sinb0",
            "arg 88 ptr sinb1",
            "arg 96 ptr sinb2",
            "arg 104 ptr sinb3",
            f"arg 112 i32 {R}",
            f"arg 116 f32 {eps!r}",
            "arg 120 null",
            "arg 128 null",
        ]
        lines += ["time 20 30"]
        us = run_krun(args.krun, "\n".join(lines) + "\n", tmpdir)[0]
        # Effective bytes: ~2 local picks * S * H * 2B (Y) + active EScale + S * H * 2B (inbox) [+ 2*S*H*2B shared]
        n_active = int((tok_slot >= 0).sum())
        n_uniq_e = len(np.unique(tile_e))
        nbytes = n_active * H * 2 + n_uniq_e * H * 4 + S * H * 2 + (S * H * 4 if has_shared else 0)
        report(args.label, S, us, nbytes)


ap = argparse.ArgumentParser()
ap.add_argument("--krun", required=True)
ap.add_argument("--kind", required=True, choices=["ag", "ag_mx", "bnd_attn", "bnd_moe", "cmb", "cmb_ns"])
ap.add_argument("--bin", required=True)
ap.add_argument("--label", default="kernel")
ap.add_argument("--block", type=int, default=256)
ap.add_argument("--lds", type=int, default=0)
ap.add_argument("--ch", type=int, default=2048)
ap.add_argument("--check", action="store_true")
ap.add_argument("--ms", type=int, nargs="+", default=[16, 64, 256, 448, 1024, 4096])
args = ap.parse_args()

if args.kind == "ag":
    bench_ag(args, False)
elif args.kind == "ag_mx":
    bench_ag(args, True)
elif args.kind == "bnd_attn":
    bench_boundary(args, False)
elif args.kind == "bnd_moe":
    bench_boundary(args, True)
elif args.kind == "cmb":
    bench_combine(args, True)
elif args.kind == "cmb_ns":
    bench_combine(args, False)
