#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""On-device tests of the Ergo TEP4 plasm kernels (one gfx1250 GPU, /dev/kfd), numpy references.

    make hwtest                                  (builds build/*.bin and build/krun first)
    python3 hwtest/ergo_hwtest.py --build build [--only moe,combine,boundary,attn] [--time]
                                  [--moe m16_n128_k512_b2,...] [--keep DIR] [--dry-run]

Each test writes its inputs and a krun spec to a work directory, runs build/krun (the kernels
exactly as assembled from kernels/*.asm), reads the outputs back and compares them with the vLLM
Ergo math in numpy. Single GPU: every inbox / x-buffer pointer is local. --time adds back-to-back
timing of the kernels that can be re-run on the same inputs (not the boundary, which consumes its
inbox). --dry-run builds inputs, references and specs without running anything (no GPU needed).

Compile-time facts the inputs must respect (see README.md): the attention kernels assume num_seqs,
num_blocks and max_num_blocks_per_seq are multiples of 16; the expert GEMMs are compiled for
N=4096/K=8192 (up) and N=8192/K=4096 (down); every kernel ignores its trailing Triton scratch
pointers (passed as null).
"""

import argparse
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

TEP4 = Path(__file__).resolve().parents[1]
H, I_DIM, TOPK = 8192, 4096, 8
SENT = 0x8000  # bf16 -0.0: the Lamport "not yet written" value

# ------------------------------------------------------------------ number formats
FP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _e4m3_table():
    v = np.zeros(256)
    for c in range(256):
        s, e, m = c >> 7, (c >> 3) & 15, c & 7
        x = m * 2.0**-9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        v[c] = np.nan if (e == 15 and m == 7) else (-x if s else x)
    return v


E4M3 = _e4m3_table()
E4M3_POS = E4M3[:127]  # codes 0x00..0x7e, increasing


def e4m3_decode(b):
    return E4M3[b]


def e4m3_encode(x):
    """fp32 -> e4m3fn codes, round to nearest even, saturating at 448."""
    x = np.asarray(x, np.float64)
    a = np.minimum(np.abs(x), 448.0)
    ex = np.floor(np.log2(np.maximum(a, 2.0**-6))).clip(-6, 8)
    ulp = 2.0 ** (ex - 3)
    q = np.minimum(np.round(a / ulp) * ulp, 448.0)  # np.round: half to even
    code = np.searchsorted(E4M3_POS, q).astype(np.uint8)
    assert np.array_equal(E4M3_POS[code], q)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def e8m0(s):
    return np.exp2(s.astype(np.float64) - 127.0)


def bf16_encode(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_decode(h):
    return (np.asarray(h, np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def bf16_round(x):
    return bf16_decode(bf16_encode(x))


def bf16_sanitize(h):
    h = h.copy()
    h[h == SENT] = 0
    return h


def mx_scale_e(amax):
    """vLLM Ergo MXFP8 rule: scale = ceil_pow2(amax / 448), exponent code >= 1."""
    u = (np.asarray(amax, np.float32) * np.float32(1.0 / 448.0)).view(np.uint32)
    e = (u >> 23) & 255
    e = np.where(((u & 0x7FFFFF) != 0) & (e < 254), e + 1, e)
    return np.maximum(e, 1).astype(np.uint8)


def mxfp8_quant(v):
    r, c = v.shape
    g = v.reshape(r, c // 32, 32)
    e = mx_scale_e(np.abs(g).max(-1))
    q = e4m3_encode(g * np.exp2(127.0 - e.astype(np.float64))[..., None])
    return q.reshape(r, c), e


def mxfp8_dequant(q, e):
    r, c = q.shape
    return (e4m3_decode(q).reshape(r, c // 32, 32) * e8m0(e)[..., None]).reshape(r, c)


def fp4_dequant(wb, ws):
    """wb [N, K/2] uint8 (low nibble = even k), ws [N, K/32] e8m0 -> [N, K]."""
    w = np.stack([FP4_LUT[wb & 15], FP4_LUT[wb >> 4]], -1).reshape(wb.shape[0], -1)
    return w * np.repeat(e8m0(ws), 32, -1)


def shuffle_w(wb):
    """[E, N, K/2] -> the kernel's TDM view [E, N/16, K/2*16] (16x16 preshuffle)."""
    E, N, KB = wb.shape
    return np.ascontiguousarray(wb.reshape(E, N // 16, 16, KB // 16, 16).transpose(0, 1, 3, 2, 4))


def shuffle_ws(ws):
    """[E, N, K/32] -> the kernel's GFX1250_SCALE view [E, N/32, K/32*32] (n32k4)."""
    E, N, KS = ws.shape
    return np.ascontiguousarray(ws.reshape(E, N // 32, 32, KS // 4, 4).transpose(0, 1, 3, 2, 4))


# ------------------------------------------------------------------ kernel interface + runner
def kernel_iface(name):
    """Launch geometry and kernarg offsets from kernels/<name>.inc."""
    txt = (TEP4 / "kernels" / f"{name}.inc").read_text()
    pre = name.upper() + "_"
    d = {}
    for m in re.finditer(r"^%define\s+(\w+)\s+(\d+)", txt, re.MULTILINE):
        if m.group(1).startswith(pre):
            d[m.group(1)[len(pre) :]] = int(m.group(2))
    return d


class Spec:
    """Builds a krun spec: buffers (written to files), dispatches, dumps."""

    def __init__(self, work, tag):
        self.dir = Path(work) / tag
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lines, self.dumps, self.timed = [], {}, {}

    def buf(self, name, arr=None, nbytes=None, fill=None, u16=None):
        if arr is not None:
            arr = np.ascontiguousarray(arr)
            path = self.dir / f"{name}.in"
            arr.tofile(path)
            self.lines.append(f"buf {name} {arr.nbytes} file {path}")
        elif u16 is not None:
            self.lines.append(f"buf {name} {nbytes} u16 {u16:#x}")
        elif fill is not None:
            self.lines.append(f"buf {name} {nbytes} fill {fill:#x}")
        else:
            self.lines.append(f"buf {name} {nbytes} zero")

    def dispatch(self, kname, bins, grid, args, time=None, rotate=None, consumes=False):
        """consumes: the kernel resets the buffers it reads (Lamport inboxes); with time, skip the untimed run
        so rotation slot 0 is still fresh for the first warmup dispatch."""
        k = kernel_iface(kname)
        self.lines += [
            f"kernel {Path(bins) / (kname + '.bin')}",
            f"block {k['BLOCK_X']}",
            "grid " + " ".join(str(g) for g in grid),
            f"lds {k['LDS']}",
            f"kargs {k['KARG_SIZE']}",
        ]
        seen = set()
        for a, v in args.items():
            off = k[f"KA_{a.upper()}"]
            seen.add(a.upper())
            if isinstance(v, str):
                self.lines.append(f"arg {off} ptr {v}")
            elif isinstance(v, float):
                self.lines.append(f"arg {off} f32 {v!r}")
            elif isinstance(v, tuple) and v[0] in ("i32", "u32", "i64", "u64", "f32"):  # ("i64", value)
                self.lines.append(f"arg {off} {v[0]} {v[1]}")
            elif isinstance(v, tuple):  # (buffer, byte offset)
                self.lines.append(f"arg {off} ptr {v[0]} {v[1]}")
            else:
                self.lines.append(f"arg {off} i32 {int(v)}")
        for key in k:
            if key.startswith("KA_") and key[3:] not in seen:
                if key[3:] not in ("GLOBAL_SCRATCH", "PROFILE_SCRATCH"):
                    raise KeyError(f"{kname}: no value for kernarg {key[3:]}")
                self.lines.append(f"arg {k[key]} null")
        for a, names in (rotate or {}).items():  # ptr arg cycles through buffers, one per timed dispatch
            self.lines.append(f"rotate {k[f'KA_{a.upper()}']} " + " ".join(names))
        if not (time and consumes):
            self.lines.append("run")
        if time:
            self.lines.append(f"time {time[0]} {time[1]}")
            self.timed[len(self.lines)] = kname

    def dump(self, name, dtype, shape):
        path = self.dir / f"{name}.out"
        self.lines.append(f"dump {name} {path}")
        self.dumps[name] = (path, dtype, shape)

    def run(self, krun, dry):
        spec = self.dir / "spec.txt"
        spec.write_text("\n".join(self.lines) + "\n")
        if dry:
            print(f"  (dry run) spec: {spec}")
            return None
        r = subprocess.run([str(krun), str(spec)], capture_output=True, text=True, check=False)
        for ln in r.stdout.splitlines():
            m = re.match(r"time line (\d+): (.*)", ln)
            if m:
                print(f"  time {self.timed.get(int(m.group(1)), '?')}: {m.group(2)}")
        if r.returncode:
            print(r.stdout + r.stderr)
            raise RuntimeError(f"krun failed ({r.returncode}) on {spec}")
        out = {}
        for name, (path, dtype, shape) in self.dumps.items():
            out[name] = np.fromfile(path, dtype=dtype)[: int(np.prod(shape))].reshape(shape)
        return out


def check(name, got, ref, atol, rtol, flips=None):
    """flips = (n, atol2): also pass when at most n elements miss atol but stay within atol2 (bf16 rounding-tie
    flips of an intermediate: the GPU's approximate sqrt/rcp moves a value across a bf16 rounding boundary)."""
    got = np.asarray(got, np.float64)
    ref = np.asarray(ref, np.float64)
    err = np.abs(got - ref)
    bad = ~(err <= atol + rtol * np.abs(ref))  # NaN counts as bad
    ok = not bad.any()
    note = ""
    if not ok and flips is not None:
        far = ~(err <= flips[1] + rtol * np.abs(ref))
        if int(bad.sum()) <= flips[0] and not far.any():
            ok, note = True, f" ({int(bad.sum())} bf16 rounding-tie flips within {flips[1]:g})"
    print(f"  {'PASS' if ok else 'FAIL'} {name}: max_abs={np.nanmax(err):.4g} bad={int(bad.sum())}/{bad.size}{note}")
    return ok


# ------------------------------------------------------------------ routing (muse_spark tile format)
def make_routing(S, n_local, block_m, rng):
    """Top-8 picks over 4 * n_local experts; tiles of this rank's n_local local experts."""
    ids = np.stack([rng.permutation(4 * n_local)[:TOPK] for _ in range(S)])
    tile_e, tile_tok = [], []
    tok_slot = np.full((S, TOPK), -1, np.int32)
    for e in range(n_local):
        rows = [(t, k) for t in range(S) for k in range(TOPK) if ids[t, k] == e]
        for i in range(0, len(rows), block_m):
            chunk = rows[i : i + block_m]
            tile = len(tile_e)
            tile_e.append(e)
            tile_tok += [t for t, _ in chunk] + [-1] * (block_m - len(chunk))
            for r, (t, k) in enumerate(chunk):
                tok_slot[t, k] = tile * block_m + r
    return tile_e, tile_tok, tok_slot


# ------------------------------------------------------------------ tests
def test_moe(a, cfg, rng, S=128, n_local=8):
    """Expert up (gather, relu^2, MXFP8 out) -> down (bf16 out) -> combine, chained on the GPU."""
    bm = int(re.match(r"m(\d+)_", cfg).group(1))
    bn = int(re.match(r"m\d+_n(\d+)_", cfg).group(1))
    tile_e, tile_tok, tok_slot = make_routing(S, n_local, bm, rng)
    n_tiles = len(tile_e)
    max_tiles = n_tiles + 3  # programs past Meta[0] must exit
    # x: MXFP8 of randn * 2; weights: random FP4 nibbles, scales 2^-9 .. 2^-4
    xq, xs = mxfp8_quant(rng.standard_normal((S, H)) * 2.0)
    wu = rng.integers(0, 256, (n_local, I_DIM, H // 2), dtype=np.uint8)
    wus = rng.integers(118, 124, (n_local, I_DIM, H // 32), dtype=np.uint8)
    wd = rng.integers(0, 256, (n_local, H, I_DIM // 2), dtype=np.uint8)
    wds = rng.integers(118, 124, (n_local, H, I_DIM // 32), dtype=np.uint8)
    topk_w = (rng.random((S, TOPK)) * 0.5).astype(np.float32)
    escale = (rng.random((n_local, H)) + 0.5).astype(np.float32)
    shared = bf16_sanitize(bf16_encode(rng.standard_normal((S, H))))
    rows = max_tiles * bm

    sp = Spec(a.work, f"moe_{cfg}")
    sp.buf("x", xq)
    sp.buf("xs", xs)
    sp.buf("wu", shuffle_w(wu))
    sp.buf("wus", shuffle_ws(wus))
    sp.buf("wd", shuffle_w(wd))
    sp.buf("wds", shuffle_ws(wds))
    sp.buf("tile_e", np.array(tile_e + [-1] * 3, np.int32))
    sp.buf("tile_tok", np.array(tile_tok + [-1] * (3 * bm), np.int32))
    sp.buf("meta", np.array([n_tiles, 0, 0, 0], np.int32))
    sp.buf("inter", nbytes=rows * I_DIM, fill=0x7F)  # e4m3 NaN: unwritten rows show
    sp.buf("inter_s", nbytes=rows * I_DIM // 32, fill=0xFF)
    sp.buf("y", nbytes=rows * H * 2, fill=0xFF)
    sp.buf("tok_slot", tok_slot)
    sp.buf("topk_w", topk_w)
    sp.buf("escale", escale)
    sp.buf("shared", shared)
    sp.buf("inbox", nbytes=S * H * 2, u16=SENT)
    sp.buf("sinbox", nbytes=S * H * 2, u16=SENT)
    tm = (3, 50) if a.time else None
    common = {"tilee": "tile_e", "tiletok": "tile_tok", "meta": "meta", "max_tiles": max_tiles, "n_x_rows": S}
    sp.dispatch(
        f"ergo_moe_up_{cfg}",
        a.build,
        [max_tiles * (I_DIM // bn)],
        dict(y="inter", ys="inter_s", x="x", xs="xs", w="wu", ws="wus", **common),
        tm,
    )
    sp.dispatch(
        f"ergo_moe_dn_{cfg}",
        a.build,
        [max_tiles * (H // bn)],
        dict(y="y", x="inter", xs="inter_s", w="wd", ws="wds", **common),
        tm,
    )
    inb = {f"inbox{i}": "inbox" for i in range(4)} | {f"sinbox{i}": "sinbox" for i in range(4)}
    sp.dispatch(
        f"ergo_moe_combine_m{bm}",
        a.build,
        [S],
        dict(
            y="y",
            tilee="tile_e",
            tokslot="tok_slot",
            topkw="topk_w",
            escale="escale",
            sharedpart="shared",
            rows_per_rank=S,
            eps=1e-12,
            **inb,
        ),
        None,
    )
    for n, dt, sh in (
        ("inter", np.uint8, (rows, I_DIM)),
        ("inter_s", np.uint8, (rows, I_DIM // 32)),
        ("y", np.uint16, (rows, H)),
        ("inbox", np.uint16, (S, H)),
        ("sinbox", np.uint16, (S, H)),
    ):
        sp.dump(n, dt, sh)
    out = sp.run(a.krun, a.dry_run)

    xd = mxfp8_dequant(xq, xs)
    ok = True
    cache = {}
    for t in range(n_tiles):
        e = tile_e[t]
        if e not in cache:  # the tiles of an expert are consecutive: keep one expert dequantized
            cache = {e: (fp4_dequant(wu[e], wus[e]).astype(np.float32), fp4_dequant(wd[e], wds[e]).astype(np.float32))}
        w_up, w_dn = cache[e]
        toks = [v for v in tile_tok[t * bm : (t + 1) * bm] if v >= 0]
        r0, r1 = t * bm, t * bm + len(toks)
        ref_up = np.maximum(xd[toks] @ w_up.T.astype(np.float64), 0.0) ** 2
        if out is None:
            print(f"  (dry run) tile 0 up ref rms {np.sqrt((ref_up**2).mean()):.4g}")
            break
        got_s = out["inter_s"][r0:r1]
        got_up = mxfp8_dequant(out["inter"][r0:r1], got_s)
        # e4m3 rounding is <= 1/16 relative; values far below the block max go subnormal (2^-9 * scale)
        sub = np.repeat(e8m0(got_s), 32, -1) * 2.0**-10
        ok &= check(f"{cfg} up tile {t} (expert {e}, {len(toks)} rows)", got_up, ref_up, sub * 1.01, 0.0626)
        ref_s = mx_scale_e(np.abs(ref_up.reshape(len(toks), -1, 32)).max(-1))
        # a block max within rounding of a power of two may pick the next binade: allow one step
        ok &= check(f"{cfg} up tile {t} scales (+-1 binade)", got_s.astype(np.int32), ref_s.astype(np.int32), 1, 0)
        ref_dn = got_up @ w_dn.T.astype(np.float64)
        rms = np.sqrt((ref_dn**2).mean())
        ok &= check(f"{cfg} down tile {t}", bf16_decode(out["y"][r0:r1]), ref_dn, 1e-3 * rms, 0.01)
        if not ok:
            break
    if out is None or not ok:
        return ok if out is not None else True
    # combine: per-expert norm, route weight, top-k sum (fp32) -> bf16 routed partial; shared pushed as is
    y = bf16_decode(out["y"])
    ref = np.zeros((S, H))
    for t in range(S):
        for k in range(TOPK):
            s = tok_slot[t, k]
            if s < 0:
                continue
            xr = y[s]
            yr = bf16_round(xr / np.sqrt((xr * xr).mean() + 1e-12) * escale[tile_e[s // bm]])
            ref[t] += yr * float(topk_w[t, k])
    ok &= check(f"combine m{bm} routed", bf16_decode(out["inbox"]), bf16_round(ref), 1e-2, 0.02)
    ok &= check(f"combine m{bm} shared push", out["sinbox"], shared, 0, 0)
    ok &= bool((out["inbox"] != SENT).all())
    return ok


def test_boundary(a, rng, has_shared, my_rank, R=112, capture=False):
    """Poll 4 partials (+4 shared), residual norm mix, push the next input to 4 x buffers (+ the DSpark
    capture of bf16(residual) with ergo_boundary_moe_cap)."""
    eps = 1e-12
    name = ("ergo_boundary_moe_cap" if capture else "ergo_boundary_moe") if has_shared else "ergo_boundary_attn"
    parts = bf16_sanitize(bf16_encode(rng.standard_normal((4, R, H))))
    sparts = bf16_sanitize(bf16_encode(rng.standard_normal((4, R, H))))
    res = rng.standard_normal((R, H)).astype(np.float32)
    w = [(rng.random(H) + 0.5).astype(np.float32) for _ in range(5)]
    sp = Spec(a.work, f"{name}_rank{my_rank}")
    sp.buf("inbox", parts)
    sp.buf("res", res)
    for i, n in enumerate(("sscale", "postw", "bc", "rc", "nextw")):
        sp.buf(n, w[i])
    args = {
        "inbox": "inbox",
        "residual": "res",
        "postw": "postw",
        "branchc": "bc",
        "residc": "rc",
        "nextw": "nextw",
        "rows_per_rank": R,
        "my_rank": my_rank,
        "eps": eps,
    }
    if has_shared:
        sp.buf("sinbox", sparts)
        args.update(sinbox="sinbox", sharedscale="sscale")
    for i in range(4):
        sp.buf(f"xg{i}", nbytes=4 * R * H * 2, u16=SENT)
        args[f"xg{i}"] = f"xg{i}"
    if capture:
        sp.buf("cap", nbytes=R * H * 2, fill=0x7F)
        args["capture"] = "cap"
    sp.dispatch(name, a.build, [R], args, None)
    if capture:
        sp.dump("cap", np.uint16, (R, H))
    sp.dump("inbox", np.uint16, (4, R, H))
    sp.dump("res", np.float32, (R, H))
    for i in range(4):
        sp.dump(f"xg{i}", np.uint16, (4 * R, H))
    if has_shared:
        sp.dump("sinbox", np.uint16, (4, R, H))
    if a.time:  # each dispatch resets the inbox it read: rotate fresh copies (non -0.0 fill: no wait)
        nc = 24
        rot = {"inbox": [f"inbox{c}" for c in range(nc)]}
        for c in range(nc):
            sp.buf(f"inbox{c}", nbytes=parts.nbytes, u16=0x3C00)
        if has_shared:
            rot["sinbox"] = [f"sinbox{c}" for c in range(nc)]
            for c in range(nc):
                sp.buf(f"sinbox{c}", nbytes=sparts.nbytes, u16=0x3C00)
        sp.dispatch(name, a.build, [R], args, (4, nc - 4), rot, consumes=True)
    out = sp.run(a.krun, a.dry_run)

    branch = bf16_round(bf16_decode(parts).sum(0))
    if has_shared:
        sh = bf16_round(bf16_decode(sparts).sum(0))
        sh = bf16_round(sh / np.sqrt((sh * sh).mean(-1, keepdims=True) + eps) * w[0])
        branch = bf16_round(branch + sh)
    branch = branch / np.sqrt((branch * branch).mean(-1, keepdims=True) + eps) * w[1]
    rr = w[2] * branch + w[3] * res
    xr = bf16_round(rr / np.sqrt((rr * rr).mean(-1, keepdims=True) + eps) * w[4])
    if out is None:
        return True
    tag = f"{name} rank {my_rank}"
    ok = check(
        f"{tag} residual", out["res"], rr, 1e-4, 1e-4, flips=(16, 2e-2) if has_shared else None
    )  # bf16 ties: one bf16 step at |x| ~ 3
    rows = slice(my_rank * R, (my_rank + 1) * R)
    for i in range(4):
        ok &= check(f"{tag} next input -> x buffer {i}", bf16_decode(out[f"xg{i}"][rows]), xr, 1e-2, 0.01)
        other = np.delete(out[f"xg{i}"], np.arange(my_rank * R, (my_rank + 1) * R), axis=0)
        ok &= bool((other == SENT).all())
    if capture:
        ok &= check(f"{tag} capture bf16(residual)", bf16_decode(out["cap"]), bf16_round(rr), 1e-2, 1e-2)
    reset = (out["inbox"] == SENT).all() and (not has_shared or (out["sinbox"] == SENT).all())
    print(f"  {'PASS' if reset else 'FAIL'} {tag} inboxes reset to -0.0, other rows untouched")
    return ok and bool(reset)


def test_attn(a, rng, page, nseq=16, ctx=(3000, 9000), nseg=64):
    """Global-layer verify attention (BF16 Q, FP8 KV, 7 query rows a sequence) from a host work
    list, then the split-KV reduce; compared with softmax attention in float64."""
    HQ, HK, D, Q = 16, 2, 128, 7
    scale, k_scale, v_scale = 1.0 / math.sqrt(D), 0.5, 2.0
    lens = rng.integers(ctx[0], ctx[1], nseq).astype(np.int32)  # context + the 7 new tokens
    nblk_seq = -(-int(lens.max()) // page)
    mnb = -(-nblk_seq // 16) * 16  # max_num_blocks_per_seq: a multiple of 16 (compile-time fact)
    nb = -(-(nseq * nblk_seq) // 16) * 16
    kc_code = e4m3_encode(rng.standard_normal((nb, page, HK, D)) * 0.5)
    vc_code = e4m3_encode(rng.standard_normal((nb, page, HK, D)) * 0.5)
    # shuffled caches: K [nb, HK, D/16, page, 16], V [nb, HK, page/16, D, 16]
    k_sh = kc_code.reshape(nb, page, HK, D // 16, 16).transpose(0, 2, 3, 1, 4)
    v_sh = vc_code.reshape(nb, page // 16, 16, HK, D).transpose(0, 3, 1, 4, 2)
    bt = np.zeros((nseq, mnb), np.int32)
    bt[:, :nblk_seq] = rng.permutation(nseq * nblk_seq).reshape(nseq, nblk_seq)
    q = bf16_encode(rng.standard_normal((nseq * Q, HQ, D)))
    tiles = -(-lens // page)
    segm_tiles = max(16, -(-int(tiles.max()) // nseg))
    work = np.array(
        [
            b | (h << 16) | (s << 20)
            for b in range(nseq)
            for h in range(HK)
            for s in range(-(-int(tiles[b]) // segm_tiles))
        ],
        np.int32,
    )
    ntok = nseq * Q
    k_str = (HK * D * page, D * page, page * 16, 16)
    v_str = (HK * D * page, D * page, D * 16, 16)

    sp = Spec(a.work, f"attn_p{page}")
    sp.buf("q", q)
    sp.buf("kc", k_sh)
    sp.buf("vc", v_sh)
    sp.buf("bt", bt)
    sp.buf("lens", lens)
    sp.buf("cu", (np.arange(nseq + 1) * Q).astype(np.int32))
    sp.buf("kscale", np.array([k_scale], np.float32))
    sp.buf("vscale", np.array([v_scale], np.float32))
    sp.buf("segm_tiles", np.array([segm_tiles], np.int32))
    sp.buf("work", work)
    sp.buf("so", nbytes=ntok * HQ * nseg * D * 4, fill=0xFF)  # NaN: dead segments must not be read
    sp.buf("sm", nbytes=ntok * HQ * nseg * 4, fill=0xFF)
    sp.buf("se", nbytes=ntok * HQ * nseg * 4, fill=0xFF)
    sp.buf("out", nbytes=ntok * HQ * D * 2, u16=0x7FC0)
    tm = (3, 50) if a.time else None
    sp.dispatch(
        f"ergo_attn_verify_fp8kv_p{page}",
        a.build,
        [len(work)],
        {
            "segm_output_ptr": "so",
            "segm_max_ptr": "sm",
            "segm_expsum_ptr": "se",
            "query_ptr": "q",
            "key_cache_ptr": "kc",
            "value_cache_ptr": "vc",
            "block_tables_ptr": "bt",
            "seq_lens_ptr": "lens",
            "k_scale_ptr": "kscale",
            "v_scale_ptr": "vscale",
            "segm_tiles_ptr": "segm_tiles",
            "softcap": 0.0,
            "num_seqs": nseq,
            "num_blocks": nb,
            "query_stride_0": HQ * D,
            "query_stride_1": D,
            "query_scales_stride_0": 0,
            "query_scales_stride_1": 0,
            "qq_bias_stride_0": 0,
            "stride_k_cache_0": k_str[0],
            "stride_k_cache_1": k_str[1],
            "stride_k_cache_2": k_str[2],
            "stride_k_cache_3": k_str[3],
            "stride_v_cache_0": v_str[0],
            "stride_v_cache_1": v_str[1],
            "stride_v_cache_2": v_str[2],
            "stride_v_cache_3": v_str[3],
            "block_table_stride": ("i64", mnb),
            "max_num_blocks_per_seq": mnb,
            "query_start_len_ptr": "cu",
            "work_list": "work",
        },
        tm,
    )
    sp.dispatch(
        f"ergo_attn_reduce_s{nseg}_p{page}",
        a.build,
        [ntok, HQ],
        {
            "output_ptr": "out",
            "segm_output_ptr": "so",
            "segm_max_ptr": "sm",
            "segm_expsum_ptr": "se",
            "seq_lens_ptr": "lens",
            "num_seqs": nseq,
            "segm_tiles_ptr": "segm_tiles",
            "output_stride_0": HQ * D,
            "output_stride_1": D,
        },
        tm,
    )
    sp.dump("out", np.uint16, (ntok, HQ, D))
    out = sp.run(a.krun, a.dry_run)

    print(f"  {len(work)} work items ({nseq} seqs x {HK} kv heads, segments of {segm_tiles} tiles of {page})")
    qf = bf16_decode(q)
    kf = e4m3_decode(kc_code) * k_scale
    vf = e4m3_decode(vc_code) * v_scale
    ref = np.zeros((ntok, HQ, D))
    check_seqs = range(nseq) if out is not None else range(1)
    for b in check_seqs:
        L = int(lens[b])
        blocks = bt[b, : -(-L // page)]
        kb = kf[blocks].reshape(-1, HK, D)[:L]  # [L, HK, D]
        vb = vf[blocks].reshape(-1, HK, D)[:L]
        for i in range(Q):
            t = b * Q + i
            n = L - Q + i + 1  # causal: context plus query rows 0..i
            for h in range(HQ):
                kv = h // (HQ // HK)
                s = kb[:n, kv] @ qf[t, h] * scale
                p = np.exp(s - s.max())
                ref[t, h] = (p @ vb[:n, kv]) / p.sum()
    if out is None:
        return True
    return check(f"attention p{page} + reduce (bf16 out)", bf16_decode(out["out"]), ref, 1e-2, 0.02)


def perf_moe(a, cfg, rng, S, n_local=64):
    """Timing only, at the production shape: S rows a step (448 = c 64 x 7), 64 local experts (EP4),
    uniform top-8 over 256 experts. Weights are byte fills (timing does not depend on values)."""
    bm = int(re.match(r"m(\d+)_", cfg).group(1))
    bn = int(re.match(r"m\d+_n(\d+)_", cfg).group(1))
    tile_e, tile_tok, tok_slot = make_routing(S, n_local, bm, rng)
    n_tiles = len(tile_e)
    max_tiles = -(-(n_tiles + 1) // 16) * 16
    live = len(set(tile_e))
    rows = max_tiles * bm
    sp = Spec(a.work, f"perf_moe_{cfg}")
    sp.buf("x", nbytes=S * H, fill=0x38)  # e4m3 1.0
    sp.buf("xs", nbytes=S * H // 32, fill=0x7F)
    for n, nn, kk in (("wu", I_DIM, H), ("wd", H, I_DIM)):
        if a.rand_weights:  # random bits: constant fills may be compressed by the memory system
            sp.buf(n, rng.integers(0, 256, n_local * nn * kk // 2, dtype=np.uint8))
            sp.buf(n + "s", rng.integers(0x76, 0x7F, n_local * nn * kk // 32, dtype=np.uint8))
            for c in range(1, a.wcopies):  # same bytes at other addresses (MALL is address-tagged)
                for nm, nb in ((n, n_local * nn * kk // 2), (n + "s", n_local * nn * kk // 32)):
                    sp.lines.append(f"buf {nm}{c} {nb} file {sp.dir / (nm + '.in')}")
        else:
            for c in range(a.wcopies):
                sfx = str(c) if c else ""
                sp.buf(n + sfx, nbytes=n_local * nn * kk // 2, fill=0x22)  # e2m1 1.0, 1.0
                sp.buf(n + "s" + sfx, nbytes=n_local * nn * kk // 32, fill=0x7A)
    rot = (
        (
            lambda n: {
                "w": [n] + [f"{n}{c}" for c in range(1, a.wcopies)],
                "ws": [n + "s"] + [f"{n}s{c}" for c in range(1, a.wcopies)],
            }
        )
        if a.wcopies > 1
        else (lambda n: None)
    )
    sp.buf("tile_e", np.array(tile_e + [-1] * (max_tiles - n_tiles), np.int32))
    sp.buf("tile_tok", np.array(tile_tok + [-1] * ((max_tiles - n_tiles) * bm), np.int32))
    sp.buf("meta", np.array([n_tiles, 0, 0, 0], np.int32))
    sp.buf("inter", nbytes=rows * I_DIM)
    sp.buf("inter_s", nbytes=rows * I_DIM // 32)
    sp.buf("y", nbytes=rows * H * 2)
    sp.buf("tok_slot", tok_slot)
    sp.buf("topk_w", np.full((S, TOPK), 0.125, np.float32))
    sp.buf("escale", nbytes=n_local * H * 4)
    sp.buf("shared", nbytes=S * H * 2)
    sp.buf("inbox", nbytes=S * H * 2)
    common = {"tilee": "tile_e", "tiletok": "tile_tok", "meta": "meta", "max_tiles": max_tiles, "n_x_rows": S}
    sp.dispatch(
        f"ergo_moe_up_{cfg}",
        a.build,
        [max_tiles * (I_DIM // bn)],
        dict(y="inter", ys="inter_s", x="x", xs="xs", w="wu", ws="wus", **common),
        (5, 100),
        rot("wu"),
    )
    sp.dispatch(
        f"ergo_moe_dn_{cfg}",
        a.build,
        [max_tiles * (H // bn)],
        dict(y="y", x="inter", xs="inter_s", w="wd", ws="wds", **common),
        (5, 100),
        rot("wd"),
    )
    inb = {f"inbox{i}": "inbox" for i in range(4)} | {f"sinbox{i}": "inbox" for i in range(4)}
    sp.dispatch(
        f"ergo_moe_combine_m{bm}",
        a.build,
        [S],
        dict(
            y="y",
            tilee="tile_e",
            tokslot="tok_slot",
            topkw="topk_w",
            escale="escale",
            sharedpart="shared",
            rows_per_rank=S // 4,
            eps=1e-12,
            **inb,
        ),
        (5, 100),
    )
    # production variant: ergo_dense_shdn pushes the shared partials itself
    ns = f"ergo_moe_combine_m{bm}_ns"
    nsargs = {"y": "y", "tilee": "tile_e", "tokslot": "tok_slot", "topkw": "topk_w", "escale": "escale"}
    nsargs |= {"sharedpart": "shared", "rows_per_rank": S // 4, "eps": 1e-12, **inb}
    ki = kernel_iface(ns)
    sp.dispatch(ns, a.build, [S], {k: v for k, v in nsargs.items() if f"KA_{k.upper()}" in ki}, (5, 100))
    wbytes = live * I_DIM * H * (1 / 2 + 1 / 32)
    print(
        f"  S={S}, {n_tiles} tiles over {live} live experts: {wbytes / 1e9:.2f} GB of weights a GEMM; "
        f"at 11.73 TB/s that is {wbytes / 11.73e12 * 1e6:.0f} us (the floor each GEMM's time compares to)"
    )
    sp.run(a.krun, a.dry_run)
    return True


def perf_attn(a, rng, page, nseq, ctx, nseg=64):
    """Timing only: global-layer verify attention + reduce at nseq sequences of about ctx tokens
    (per GPU: 16 Q heads, 2 KV heads). KV caches are byte fills."""
    HQ, HK, D, Q = 16, 2, 128, 7
    lens = rng.integers(int(ctx * 0.9), int(ctx * 1.1), nseq).astype(np.int32)
    nblk_seq = -(-int(lens.max()) // page)
    mnb = -(-nblk_seq // 16) * 16
    nb = -(-(nseq * nblk_seq) // 16) * 16
    bt = np.zeros((nseq, mnb), np.int32)
    bt[:, :nblk_seq] = rng.permutation(nseq * nblk_seq).reshape(nseq, nblk_seq)
    tiles = -(-lens // page)
    segm_tiles = max(16, -(-int(tiles.max()) // nseg))
    work = np.array(
        [
            b | (h << 16) | (s << 20)
            for b in range(nseq)
            for h in range(HK)
            for s in range(-(-int(tiles[b]) // segm_tiles))
        ],
        np.int32,
    )
    ntok = nseq * Q
    k_str = (HK * D * page, D * page, page * 16, 16)
    v_str = (HK * D * page, D * page, D * 16, 16)
    sp = Spec(a.work, f"perf_attn_p{page}")
    sp.buf("q", nbytes=ntok * HQ * D * 2, u16=0x3F80)
    sp.buf("kc", nbytes=nb * HK * D * page, fill=0x30)
    sp.buf("vc", nbytes=nb * HK * D * page, fill=0x30)
    sp.buf("bt", bt)
    sp.buf("lens", lens)
    sp.buf("cu", (np.arange(nseq + 1) * Q).astype(np.int32))
    sp.buf("kscale", np.array([1.0], np.float32))
    sp.buf("vscale", np.array([1.0], np.float32))
    sp.buf("segm_tiles", np.array([segm_tiles], np.int32))
    sp.buf("work", work)
    sp.buf("so", nbytes=ntok * HQ * nseg * D * 4)
    sp.buf("sm", nbytes=ntok * HQ * nseg * 4)
    sp.buf("se", nbytes=ntok * HQ * nseg * 4)
    sp.buf("out", nbytes=ntok * HQ * D * 2)
    sp.dispatch(
        f"ergo_attn_verify_fp8kv_p{page}",
        a.build,
        [len(work)],
        {
            "segm_output_ptr": "so",
            "segm_max_ptr": "sm",
            "segm_expsum_ptr": "se",
            "query_ptr": "q",
            "key_cache_ptr": "kc",
            "value_cache_ptr": "vc",
            "block_tables_ptr": "bt",
            "seq_lens_ptr": "lens",
            "k_scale_ptr": "kscale",
            "v_scale_ptr": "vscale",
            "segm_tiles_ptr": "segm_tiles",
            "softcap": 0.0,
            "num_seqs": nseq,
            "num_blocks": nb,
            "query_stride_0": HQ * D,
            "query_stride_1": D,
            "query_scales_stride_0": 0,
            "query_scales_stride_1": 0,
            "qq_bias_stride_0": 0,
            "stride_k_cache_0": k_str[0],
            "stride_k_cache_1": k_str[1],
            "stride_k_cache_2": k_str[2],
            "stride_k_cache_3": k_str[3],
            "stride_v_cache_0": v_str[0],
            "stride_v_cache_1": v_str[1],
            "stride_v_cache_2": v_str[2],
            "stride_v_cache_3": v_str[3],
            "block_table_stride": ("i64", mnb),
            "max_num_blocks_per_seq": mnb,
            "query_start_len_ptr": "cu",
            "work_list": "work",
        },
        (3, 20),
    )
    sp.dispatch(
        f"ergo_attn_reduce_s{nseg}_p{page}",
        a.build,
        [ntok, HQ],
        {
            "output_ptr": "out",
            "segm_output_ptr": "so",
            "segm_max_ptr": "sm",
            "segm_expsum_ptr": "se",
            "seq_lens_ptr": "lens",
            "num_seqs": nseq,
            "segm_tiles_ptr": "segm_tiles",
            "output_stride_0": HQ * D,
            "output_stride_1": D,
        },
        (5, 100),
    )
    kv = int(lens.sum()) * HK * D * 2
    print(
        f"  {nseq} seqs x ~{ctx} tokens, {len(work)} work items: {kv / 1e9:.2f} GB of KV; "
        f"at 11.73 TB/s that is {kv / 11.73e12 * 1e6:.0f} us"
    )
    sp.run(a.krun, a.dry_run)
    return True


MOE_CFGS = (
    "m16_n128_k512_b2",
    "m16_n128_k512_b3",
    "m16_n256_k512_b2",
    "m16_n256_k256_b3",
    "m32_n128_k512_b2",
    "m32_n128_k512_b3",
    "m32_n256_k512_b2",
    "m32_n256_k256_b3",
)


DENSE = {  # kernel -> (N, K, epilogue): 0 bf16, 1 relu^2 bf16, 2 fp32, 3 reduce-scatter push, 4 SwiGLU (N / 2 out)
    "ergo_dense_qkv": (2560, 8192, 0),
    "ergo_dense_wo": (8192, 2048, 3),
    "ergo_dense_shup": (2048, 8192, 1),
    "ergo_dense_shdn": (8192, 2048, 3),
    "ergo_dense_l0up": (8192, 8192, 1),
    "ergo_dense_l0dn": (8192, 8192, 3),
    "ergo_dense_lmhead": (65536, 8192, 2),
    "ergo_dense_router": (256, 8192, 2),
    "ergo_dense_draft_gateup": (8192, 8192, 4),
    "ergo_dense_draft_down": (8192, 4096, 3),
}


def dense_geom(kname):
    """BLOCK_M, BLOCK_N, SPLIT_K of a dense GEMM image, from its source kernel name in the .asm header."""
    txt = (TEP4 / "kernels" / f"{kname}.asm").read_text(errors="replace")[:4000]
    g = {k: int(re.search(rf"\b{k}=(\d+)", txt).group(1)) for k in ("BLOCK_M", "BLOCK_N", "SPLIT_K")}
    return g["BLOCK_M"], g["BLOCK_N"], g["SPLIT_K"]


def test_dense(a, kname, rng, M=448, check_out=True):
    """Dense BF16 GEMM Y = X W^T (fp32 accumulate) with its epilogue; split-K images also test the
    fixup (fp32 partials + arrival counters the last workgroup resets). --time rotates the weights over
    enough copies to beat the 256 MB MALL and warms every copy first (a first touch costs ~15 us)."""
    N, K, epi = DENSE[kname]
    bm, bn, split = dense_geom(kname)
    R = M // 4
    x = bf16_encode(rng.standard_normal((M, K)) * 0.5)
    sp = Spec(a.work, kname)
    sp.buf("x", x)
    if check_out:
        w = bf16_encode(rng.standard_normal((N, K)) / math.sqrt(K))
        sp.buf("w", w)
    else:
        sp.buf("w", nbytes=N * K * 2, u16=0x3C00)
    osz = M * N * (4 if epi == 2 else 2) // (2 if epi == 4 else 1)
    sp.buf("y", nbytes=osz, u16=SENT)
    for i in range(4):
        sp.buf(f"ib{i}", nbytes=R * N * 2, u16=SENT)
    tiles = -(-M // bm) * (N // bn)
    sp.buf("part", nbytes=tiles * split * bm * bn * 4)
    sp.buf("cnt", nbytes=tiles * 4)
    args = {"Y": "y", "X": "x", "W": "w", "Part": "part", "Cnt": "cnt", "M": M, "rows_per_rank": R}
    args.update({f"Inbox{i}": f"ib{i}" for i in range(4)})
    sp.dispatch(kname, a.build, [tiles * split], args)
    if epi == 3:
        for i in range(4):
            sp.dump(f"ib{i}", np.uint16, (R, N))
    else:
        sp.dump("y", np.float32 if epi == 2 else np.uint16, (M, N // 2 if epi == 4 else N))
    if a.time:
        copies = max(2, -(-300_000_000 // (N * K * 2)))
        for c in range(1, copies):
            sp.buf(f"w{c}", nbytes=N * K * 2, u16=0x3C00)
        sp.dispatch(
            kname, a.build, [tiles * split], args, (copies + 5, 50), {"W": ["w"] + [f"w{c}" for c in range(1, copies)]}
        )
    out = sp.run(a.krun, a.dry_run)
    fl = 2 * M * N * K
    print(
        f"  floor at 3000 TF BF16 / 18 TB/s: {max(fl / 3e15, (N * K * 2 + M * K * 2 + osz) / 18e12) * 1e6 + 1.5:.1f} us"
    )
    if out is None or not check_out:
        return True
    ref = bf16_decode(x) @ bf16_decode(w).T
    if epi == 1:
        ref = np.maximum(ref, 0) ** 2
    if epi == 4:  # interleaved gate (even rows of W) / up (odd rows)
        g, u = ref[:, 0::2], ref[:, 1::2]
        ref = g / (1 + np.exp(-g)) * u
    if epi == 3:
        got = np.concatenate([bf16_decode(out[f"ib{i}"]) for i in range(4)])
    elif epi == 2:
        got = out["y"].astype(np.float64)
    else:
        got = bf16_decode(out["y"])
    return check(f"{kname} (M={M})", got, ref, 2e-2, 2e-2)


def test_swa(a, rng, page=64, nseq=64, ctx=(300, 5000), window=512):
    """Sliding-window verify attention (window 512, BF16 Q and BF16 shuffled KV, 7 causal rows a
    request) against float64 softmax attention over the window. Only the pages under the window are
    mapped. --time rotates the KV over 12 copies (cold HBM)."""
    kname = f"ergo_attn_swa_bf16kv_p{page}"
    HQ, HK, D, Q = 16, 2, 128, 7
    txt = (TEP4 / "kernels" / f"{kname}.asm").read_text(errors="replace")[:4000]
    bq = int(re.search(r"\bBLOCK_Q=(\d+)", txt).group(1))
    lens = rng.integers(ctx[0], ctx[1], nseq).astype(np.int32)  # context + the 7 new tokens
    nblk = -(-lens // page)
    first = np.maximum(0, lens - Q - window + 1) // page
    live = nblk - first
    mnb = -(-int(nblk.max()) // 16) * 16
    nb = int(live.sum())
    kc = bf16_encode(rng.standard_normal((nb, page, HK, D)) * 0.5)
    vc = bf16_encode(rng.standard_normal((nb, page, HK, D)) * 0.5)
    # shuffled caches: K [nb, HK, D/8, page, 8], V [nb, HK, page/8, D, 8]
    k_sh = np.ascontiguousarray(kc.reshape(nb, page, HK, D // 8, 8).transpose(0, 2, 3, 1, 4))
    v_sh = np.ascontiguousarray(vc.reshape(nb, page // 8, 8, HK, D).transpose(0, 3, 1, 4, 2))
    bt = np.zeros((nseq, mnb), np.int32)
    perm, o = rng.permutation(nb), 0
    for b in range(nseq):
        bt[b, first[b] : nblk[b]] = perm[o : o + live[b]]
        o += live[b]
    q = bf16_encode(rng.standard_normal((nseq * Q, HQ, D)))
    ntok = nseq * Q
    sp = Spec(a.work, kname)
    sp.buf("q", q)
    sp.buf("kc", k_sh)
    sp.buf("vc", v_sh)
    sp.buf("bt", bt)
    sp.buf("lens", lens)
    sp.buf("cu", (np.arange(nseq + 1) * Q).astype(np.int32))
    sp.buf("out", nbytes=ntok * HQ * D * 2, u16=0x7FC0)
    args = {
        "query_ptr": "q",
        "key_cache_ptr": "kc",
        "value_cache_ptr": "vc",
        "output_ptr": "out",
        "block_tables_ptr": "bt",
        "seq_lens_ptr": "lens",
        "query_start_len_ptr": "cu",
        "query_stride_0": HQ * D,
        "output_stride_0": HQ * D,
        "block_table_stride": ("i64", mnb),
        "num_seqs": nseq,
        "query_scales_stride_0": 0,
        "query_scales_stride_1": 0,
    }
    grid = [HK, nseq * -(-Q // bq)]
    sp.dispatch(kname, a.build, grid, args)
    sp.dump("out", np.uint16, (ntok, HQ, D))
    if a.time:
        for c in range(1, 12):
            sp.buf(f"kc{c}", nbytes=k_sh.nbytes, u16=0x3C00)
            sp.buf(f"vc{c}", nbytes=v_sh.nbytes, u16=0x3C00)
        rot = {
            n: [b] + [f"{b}{c}" for c in range(1, 12)] for n, b in (("key_cache_ptr", "kc"), ("value_cache_ptr", "vc"))
        }
        sp.dispatch(kname, a.build, grid, args, (17, 50), rot)
    out = sp.run(a.krun, a.dry_run)
    kvb = int(np.minimum(lens, window + Q - 1).sum()) * HK * D * 4
    print(f"  {nseq} requests, KV under the windows {kvb / 1e6:.1f} MB: floor {kvb / 18e12 * 1e6 + 1.5:.1f} us")
    if out is None:
        return True
    kf, vf, qf = bf16_decode(kc), bf16_decode(vc), bf16_decode(q)
    ref = np.zeros((ntok, HQ, D))
    for b in range(nseq):
        for i in range(Q):
            t, p = b * Q + i, int(lens[b]) - Q + i  # absolute position of query row i
            pos = np.arange(max(0, p - window + 1), p + 1)
            blk, off = bt[b, pos // page], pos % page
            kk, vv = kf[blk, off], vf[blk, off]
            for h in range(HQ):
                kv = h // (HQ // HK)
                s = kk[:, kv] @ qf[t, h] / math.sqrt(D)
                pr = np.exp(s - s.max())
                ref[t, h] = pr @ vv[:, kv] / pr.sum()
    return check(f"swa attention p{page} (window {window})", bf16_decode(out["out"]), ref, 1e-2, 0.02)


def route_ref(logits, bias, scale, rank, block_m, n_local=64):
    """Sigmoid top-k with a selection bias (ties: lowest id), renormalized weights, and this rank's tiles."""
    s = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    sel = s + bias[None, :]
    ids = np.argsort(-sel, axis=1, kind="stable")[:, :TOPK].astype(np.int32)
    w = np.take_along_axis(s, ids, 1)
    w = bf16_round(w / (w.sum(1, keepdims=True) + 1e-20) * scale)
    local = np.where((ids >= rank * n_local) & (ids < (rank + 1) * n_local), ids - rank * n_local, -1)
    tile_e, tile_tok, tok_slot = [], [], np.full(ids.shape, -1, np.int32)
    for e in range(n_local):
        rows = [(t, k) for t in range(ids.shape[0]) for k in range(TOPK) if local[t, k] == e]
        for i in range(0, len(rows), block_m):
            chunk = rows[i : i + block_m]
            tile = len(tile_e)
            tile_e.append(e)
            tile_tok += [t for t, _ in chunk] + [-1] * (block_m - len(chunk))
            for r, (t, k) in enumerate(chunk):
                tok_slot[t, k] = tile * block_m + r
    return ids, w, tok_slot, np.array(tile_e, np.int32), np.array(tile_tok, np.int32)


def test_router(a, rng, block_m=32, S=448, rank=1, fused=False):
    """Router logits (dense GEMM, fp32) -> top-8 (ergo_route_topk) -> this rank's expert-tile tables
    (ergo_route_bucket_m*), chained on the GPU; ids and tables must equal the numpy routing exactly."""
    gk = "ergo_dense_router"
    RB, MAXB = 16, 64
    H_, E, MAXT = 8192, 256, 256
    bm, bn, split = dense_geom(gk)
    x = bf16_encode(rng.standard_normal((S, H_)) * 0.5)
    g = bf16_encode(rng.standard_normal((E, H_)) / math.sqrt(H_) * 2)
    bias = (rng.standard_normal(E) * 0.1).astype(np.float32)
    scale = 2.8284271247461903
    sp = Spec(a.work, f"router_m{block_m}")
    sp.buf("x", x)
    sp.buf("g", g)
    sp.buf("bias", bias)
    sp.buf("logits", nbytes=S * E * 4, fill=0xFF)
    tiles = -(-S // bm) * (E // bn)
    sp.buf("part", nbytes=tiles * split * bm * bn * 4)
    sp.buf("cnt", nbytes=tiles * 4)
    sp.buf("nul", nbytes=256)
    for n_, sz in (("tid", S * TOPK * 4), ("tw", S * TOPK * 4), ("slot", S * TOPK * 4), ("te", MAXT * 4)):
        sp.buf(n_, nbytes=sz, fill=0x7F)
    sp.buf("tt", nbytes=MAXT * block_m * 4, fill=0x7F)
    sp.buf("meta", nbytes=4)
    sp.buf("rank", nbytes=S * TOPK * 4)
    sp.buf("hist", nbytes=MAXB * 64 * 4)
    sp.buf("off", nbytes=MAXB * 64 * 4)
    tm = (5, 50) if a.time else None
    if fused:  # one launch: logits GEMM (64 x 64 tiles, split-K 8) + top-k + bucketing
        sp.buf("fpart", nbytes=-(-S // 64) * (E // 64) * 8 * 64 * 64 * 4)
        sp.buf("fcnt", nbytes=4097 * 4)
        fargs = {"X": "x", "W": "g", "Bias": "bias", "TopkId": "tid", "TopkW": "tw", "Rank": "rank", "Hist": "hist"}
        fargs.update({"Off": "off", "TokSlot": "slot", "TileE": "te", "TileTok": "tt", "Meta": "meta", "Part": "fpart"})
        fargs.update({"Cnt": "fcnt", "Logits": "logits", "M": S, "my_rank": rank, "scale": scale})
        sp.dispatch(f"ergo_router_fused_m{block_m}", a.build, [-(-S // 64) * (E // 64) * 8], fargs, tm)
    else:
        gargs = {"Y": "logits", "X": "x", "W": "g", "Part": "part", "Cnt": "cnt", "M": S, "rows_per_rank": S // 4}
        gargs.update({f"Inbox{i}": "nul" for i in range(4)})
        sp.dispatch(gk, a.build, [tiles * split], gargs, tm)
        targs = {"Logits": "logits", "Bias": "bias", "TopkId": "tid", "TopkW": "tw", "Rank": "rank", "Hist": "hist"}
        targs.update({"S": S, "my_rank": rank, "scale": scale})
        sp.dispatch("ergo_route_topk", a.build, [-(-S // RB)], targs, tm)
        bargs = {"TopkId": "tid", "Rank": "rank", "Hist": "hist", "Off": "off", "TokSlot": "slot", "TileE": "te"}
        bargs.update({"TileTok": "tt", "Meta": "meta", "S": S, "my_rank": rank})
        sp.dispatch(f"ergo_route_bucket_m{block_m}", a.build, [1], bargs, tm)
    for n_, dt, sh in (
        ("logits", np.float32, (S, E)),
        ("tid", np.int32, (S, TOPK)),
        ("tw", np.float32, (S, TOPK)),
        ("slot", np.int32, (S, TOPK)),
        ("te", np.int32, (MAXT,)),
        ("tt", np.int32, (MAXT * block_m,)),
        ("meta", np.int32, (1,)),
    ):
        sp.dump(n_, dt, sh)
    out = sp.run(a.krun, a.dry_run)
    if out is None:
        return True
    lref = bf16_decode(x) @ bf16_decode(g).T
    if fused:
        ok = True
        ids, w, slot, te, tt = route_ref(lref.astype(np.float32), bias.astype(np.float64), scale, rank, block_m)
    else:
        ok = check("router logits (fp32)", out["logits"], lref, 1e-3, 1e-3)
        ids, w, slot, te, tt = route_ref(out["logits"], bias.astype(np.float64), scale, rank, block_m)
    nt = len(te)
    ok_ids = np.array_equal(out["tid"], ids)
    ok_tab = (
        int(out["meta"][0]) == nt
        and np.array_equal(out["slot"], slot)
        and np.array_equal(out["te"][:nt], te)
        and np.array_equal(out["tt"][: nt * block_m], tt)
    )
    print(
        f"  {'PASS' if ok_ids else 'FAIL'} top-8 ids; {'PASS' if ok_tab else 'FAIL'} tile tables ({nt} tiles of {block_m})"
    )
    ok &= check("route weights", out["tw"].astype(np.float64), w, 1e-5, 1e-5)
    return bool(ok and ok_ids and ok_tab)


QKV = {  # kernel -> (page, rope, fp8 KV[, neox RoPE])
    "ergo_qkv_global_fp8kv_p128": (128, False, True),
    "ergo_qkv_swa_bf16kv_p64": (64, True, False),
    "ergo_qkv_draft_bf16kv_p64": (64, True, False, True),
}


QKV_STAGED = True  # ergo_qkv_* write staged k/v rows that ergo_kv_scatter puts into the paged caches


def test_qkv(a, kname, rng, M=448, nb=64):
    """QKV projection + q/k RMSNorm (+ RoPE) -> Q and staged k/v rows, then ergo_kv_scatter into the shuffled
    paged caches; against numpy (HF modeling_ergo math): Q, every written K/V element, untouched cache rows."""
    page, rope, fp8, *nx = QKV[kname]
    neox = bool(nx and nx[0])
    HQ, HK, D, K_ = 16, 2, 128, 8192
    N = (HQ + 2 * HK) * D
    bm, bn, split = dense_geom(kname)
    x = bf16_encode(rng.standard_normal((M, K_)) * 0.5)
    w = bf16_encode(rng.standard_normal((N, K_)) / math.sqrt(K_))
    qn = (1 + 0.2 * rng.standard_normal(D)).astype(np.float32)
    kn = (1 + 0.2 * rng.standard_normal(D)).astype(np.float32)
    pos = rng.integers(0, 200_000, M)
    inv = 1e6 ** (-np.arange(0, D, 2) / D)
    ang = pos[:, None].astype(np.float64) * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    slot = rng.permutation(nb * page)[:M].astype(np.int32)
    slot[5] = -1  # a padding row: no KV write
    kinv, vinv = 1.0 / 0.25, 1.0 / 0.5
    edt, esz = (np.uint8, 1) if fp8 else (np.uint16, 2)
    csz = nb * HK * D * page * esz
    sp = Spec(a.work, kname)
    for n_, arr in (("x", x), ("w", w), ("qn", qn), ("kn", kn), ("cos", cos), ("sin", sin), ("slot", slot)):
        sp.buf(n_, arr)
    sp.buf("q", nbytes=M * HQ * D * 2, u16=0x7FC0)
    sp.buf("kc", nbytes=csz, fill=0x5A)
    sp.buf("vc", nbytes=csz, fill=0x5A)
    tiles = -(-M // bm) * (N // bn)
    sp.buf("part", nbytes=tiles * split * bm * bn * 4)
    sp.buf("cnt", nbytes=tiles * 4)
    sp.buf("kvs", nbytes=M * 2 * HK * D * 2, fill=0x7F)  # staged k, v rows [M, 2 HK, D] bf16
    args = {"QOut": "q", "KCache": "kvs", "VCache": "vc", "X": "x", "W": "w", "QNormW": "qn", "KNormW": "kn"}
    args.update({"Cos": "cos", "Sin": "sin", "Slot": "slot", "Part": "part", "Cnt": "cnt", "M": M})
    args.update({"k_inv_scale": kinv, "v_inv_scale": vinv})
    if not QKV_STAGED:
        args["KCache"] = "kc"
    sp.dispatch(kname, a.build, [tiles * split], args)
    scat = f"ergo_kv_scatter_{'fp8' if fp8 else 'bf16'}_p{page}"
    sargs = {
        "KVStage": "kvs",
        "KCache": "kc",
        "VCache": "vc",
        "Slot": "slot",
        "S": M,
        "k_inv_scale": kinv,
        "v_inv_scale": vinv,
    }
    if QKV_STAGED:
        sp.dispatch(scat, a.build, [M], sargs)
    sp.dump("q", np.uint16, (M, HQ, D))
    sp.dump("kc", edt, (nb, HK, D * page))
    sp.dump("vc", edt, (nb, HK, D * page))
    if a.time:
        copies = 8
        for c in range(1, copies):
            sp.buf(f"w{c}", nbytes=N * K_ * 2, u16=0x3C00)
        sp.dispatch(
            kname, a.build, [tiles * split], args, (copies + 5, 50), {"W": ["w"] + [f"w{c}" for c in range(1, copies)]}
        )
        if QKV_STAGED:
            sp.dispatch(scat, a.build, [M], sargs, (5, 50))
    out = sp.run(a.krun, a.dry_run)
    if out is None:
        return True
    y = bf16_round(bf16_decode(x) @ bf16_decode(w).T).reshape(M, HQ + 2 * HK, D)

    def norm(v, wt):
        return bf16_round(v / np.sqrt((v * v).mean(-1, keepdims=True) + 1e-12) * wt)

    def rot(v):
        if not rope:
            return v
        c, s_ = cos.astype(np.float64)[:, None, :], sin.astype(np.float64)[:, None, :]
        r = np.empty_like(v)
        if neox:  # pairs (i, i + D/2)
            e, o = v[..., : D // 2], v[..., D // 2 :]
            r[..., : D // 2], r[..., D // 2 :] = e * c - o * s_, o * c + e * s_
        else:  # GPT-J pairs (2i, 2i + 1)
            e, o = v[..., 0::2], v[..., 1::2]
            r[..., 0::2], r[..., 1::2] = e * c - o * s_, o * c + e * s_
        return bf16_round(r)

    q_ref = rot(norm(y[:, :HQ], qn))
    k_ref = rot(norm(y[:, HQ : HQ + HK], kn))
    v_ref = y[:, HQ + HK :]
    ok = check(f"{kname} q", bf16_decode(out["q"]), q_ref, 2e-2, 2e-2)
    X_ = 16 if fp8 else 8
    dec = (lambda c: e4m3_decode(c)) if fp8 else bf16_decode
    kc = out["kc"].reshape(nb, HK, D // X_, page, X_)
    vc = out["vc"].reshape(nb, HK, page // X_, D, X_)
    live = slot >= 0
    b_, r_ = slot[live] // page, slot[live] % page
    got_k = dec(kc[b_, :, :, r_, :].reshape(-1, HK, D))
    got_v = dec(vc[b_, :, r_ // X_, :, r_ % X_].reshape(-1, HK, D))
    ks, vs = (1 / kinv, 1 / vinv) if fp8 else (1.0, 1.0)
    tol = (0.07, 0.07) if fp8 else (2e-2, 2e-2)
    ok &= check(f"{kname} K cache", got_k * ks, k_ref[live], tol[0] * 4 * ks, tol[1])
    ok &= check(f"{kname} V cache", got_v * vs, v_ref[live], tol[0] * 4 * vs, tol[1])
    untouched = np.ones(nb * page, bool)
    untouched[slot[live]] = False
    ub, ur = np.nonzero(untouched.reshape(nb, page))
    keep = np.array_equal(kc[ub, :, :, ur, :], np.full_like(kc[ub, :, :, ur, :], 0x5A if fp8 else 0x5A5A))
    print(f"  {'PASS' if keep else 'FAIL'} untouched cache rows unchanged ({len(ub)} rows)")
    return bool(ok and keep)


def test_ag(a, rng, mx, S=448):
    """All-gather consume: an inbox whose rows have all arrived (no -0.0) -> clean bf16 rows (+ MXFP8 with
    e8m0 block scales), and the inbox reset to -0.0. Single GPU, so the poll finds every row on its first
    read; the cross-GPU path is the 4-GPU transport test's job."""
    kname = "ergo_ag_consume_mx" if mx else "ergo_ag_consume"
    xb = bf16_sanitize(bf16_encode(rng.standard_normal((S, H)) * np.exp(rng.standard_normal((S, 1)))))
    sp = Spec(a.work, kname)
    sp.buf("xg", xb)
    sp.buf("xo", nbytes=S * H * 2, fill=0x7F)
    args = {"XG": "xg", "XOut": "xo", "S": S}
    if mx:
        sp.buf("xq", nbytes=S * H, fill=0x7F)
        sp.buf("xs", nbytes=S * H // 32, fill=0x7F)
        args.update({"XQ": "xq", "XS": "xs"})
    sp.dispatch(kname, a.build, [S * (H // 2048)], args)
    for n_, dt, sh in (("xg", np.uint16, (S, H)), ("xo", np.uint16, (S, H))) + (
        (("xq", np.uint8, (S, H)), ("xs", np.uint8, (S, H // 32))) if mx else ()
    ):
        sp.dump(n_, dt, sh)
    if a.time:  # each dispatch resets the inbox it read: rotate fresh copies (non -0.0 fill: no wait)
        nc = 24
        for c in range(nc):
            sp.buf(f"xg{c}", nbytes=xb.nbytes, u16=0x3C00)
        sp.dispatch(
            kname, a.build, [S * (H // 2048)], args, (4, nc - 4), {"XG": [f"xg{c}" for c in range(nc)]}, consumes=True
        )
    out = sp.run(a.krun, a.dry_run)
    if out is None:
        return True
    ok = bool(np.array_equal(out["xo"], xb)) and bool((out["xg"] == SENT).all())
    print(f"  {'PASS' if ok else 'FAIL'} {kname}: bf16 rows copied bit-exact, inbox reset to -0.0")
    if mx:
        q, e = mxfp8_quant(bf16_decode(xb))
        okq = bool(np.array_equal(out["xs"], e)) and bool(np.array_equal(out["xq"], q))
        if not okq:
            print(f"    scales equal {np.mean(out['xs'] == e):.6f}, codes equal {np.mean(out['xq'] == q):.6f}")
        print(f"  {'PASS' if okq else 'FAIL'} {kname}: MXFP8 codes and scales equal numpy's")
        ok &= okq
    return ok


def test_embed(a, rng, my_rank=2, R=112, vocab=4096):
    """Embedding gather of this rank's owned rows + layer-0 attention_norm + push to the 4 x inboxes (local
    here): residual = fp32 row, x = bf16(rmsnorm(residual) * w), -0.0 sanitized. A small table (the kernel
    does not depend on the vocabulary size)."""
    S = 4 * R
    tok = rng.integers(0, vocab, S).astype(np.int32)
    emb = bf16_encode(rng.standard_normal((vocab, H)) * 0.02)
    w = (1 + 0.1 * rng.standard_normal(H)).astype(np.float32)
    sp = Spec(a.work, "embed")
    sp.buf("tok", tok)
    sp.buf("emb", emb)
    sp.buf("w", w)
    sp.buf("res", nbytes=R * H * 4, fill=0xFF)
    for i in range(4):
        sp.buf(f"xg{i}", nbytes=S * H * 2, u16=SENT)
    args = {"Tok": "tok", "Emb": "emb", "Residual": "res", "NextW": "w", "rows_per_rank": R, "my_rank": my_rank}
    args.update({"eps": 1e-12, **{f"XG{i}": f"xg{i}" for i in range(4)}})
    sp.dispatch("ergo_embed", a.build, [R], args)
    sp.dump("res", np.float32, (R, H))
    for i in range(4):
        sp.dump(f"xg{i}", np.uint16, (S, H))
    if a.time:  # re-runnable: pushes only
        sp.dispatch("ergo_embed", a.build, [R], args, (3, 50))
    out = sp.run(a.krun, a.dry_run)
    if out is None:
        return True
    rows = slice(my_rank * R, (my_rank + 1) * R)
    res_ref = bf16_decode(emb[tok[rows]])
    ok = check("embed residual (fp32)", out["res"].astype(np.float64), res_ref, 0, 0)
    x_ref = bf16_round(res_ref / np.sqrt((res_ref**2).mean(1, keepdims=True) + 1e-12) * w)
    for i in range(4):
        ok &= check(f"embed x push to inbox {i}", bf16_decode(out[f"xg{i}"][rows]), x_ref, 1e-2, 1e-2)
        ok &= bool((np.delete(out[f"xg{i}"], np.r_[rows], 0) == SENT).all())
    return bool(ok)


def _hash_u01_np(seed, row, tok):
    m = 0xFFFFFFFF
    h = (
        np.int64(seed) * 0x27D4EB2F + np.asarray(row, np.int64) * 0x165667B1 + np.asarray(tok, np.int64) * 0x9E3779B1
    ) & m
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & m
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & m
    h = h ^ (h >> 16)
    return ((h >> 8).astype(np.float32) + np.float32(0.5)) * np.float32(1.0 / 16777216.0)


def test_spec(a, rng, n_req=16, gamma=8, seed=4242):
    """DSpark verify sampling over 4 vocab shards, all 4 ranks simulated on one GPU: stats of every shard ->
    every rank's inbox, accept + Gumbel-max candidate on each rank, final pick on each rank. Accept lengths
    and tokens must equal numpy's (same hash) and be identical on every rank."""
    V, NR = 65536, 4
    nt, nd = n_req * (gamma + 1), n_req * gamma
    n_rows = nt + nd
    tl = rng.standard_normal((nt, NR * V)).astype(np.float32) * 3
    dl = np.empty((nd, NR * V), np.float32)
    for b in range(n_req):  # draft rows near the target's: realistic acceptance
        dl[b * gamma : (b + 1) * gamma] = (
            tl[b * (gamma + 1) : b * (gamma + 1) + gamma]
            + rng.standard_normal((gamma, NR * V)).astype(np.float32) * 0.7
        )
    dt = np.argmax(dl.reshape(n_req, gamma, -1), -1).astype(np.int32)
    sp = Spec(a.work, "spec")
    for r in range(NR):
        sp.buf(f"tl{r}", np.ascontiguousarray(tl[:, r * V : (r + 1) * V]))
        sp.buf(f"dl{r}", np.ascontiguousarray(dl[:, r * V : (r + 1) * V]))
        sp.buf(f"st{r}", nbytes=NR * n_rows * 16, u16=SENT)  # rank r's stats inbox [src][row][4] int32 bits
        sp.buf(f"cd{r}", nbytes=NR * n_req * 8, u16=SENT)
        for n_ in ("acc", "olen"):
            sp.buf(f"{n_}{r}", nbytes=n_req * 4, fill=0x7F)
        sp.buf(f"out{r}", nbytes=n_req * (gamma + 1) * 4, fill=0x7F)
    sp.buf("dt", dt)
    for s_ in range(NR):  # rank s_'s stats push into slot s_ of every rank's inbox
        args = {
            "TL": f"tl{s_}",
            "DL": f"dl{s_}",
            "DT": "dt",
            "n_req": n_req,
            "gamma": gamma,
            "v0": s_ * V,
            "inv_t": 1.0,
        }
        args.update({f"Stats{o}": (f"st{o}", s_ * n_rows * 16) for o in range(NR)})
        sp.dispatch("ergo_spec_stats", a.build, [n_rows], args)
    for r in range(NR):
        args = {"TL": f"tl{r}", "DL": f"dl{r}", "Stats": f"st{r}", "AccLen": f"acc{r}", "n_req": n_req, "gamma": gamma}
        args.update(
            {"v0": r * V, "seed": seed, "inv_t": 1.0, **{f"Cand{o}": (f"cd{o}", r * n_req * 8) for o in range(NR)}}
        )
        sp.dispatch("ergo_spec_accept", a.build, [n_req], args)
    for r in range(NR):
        args = {
            "Cand": f"cd{r}",
            "DT": "dt",
            "AccLen": f"acc{r}",
            "Out": f"out{r}",
            "OutLen": f"olen{r}",
            "n_req": n_req,
            "gamma": gamma,
        }
        sp.dispatch("ergo_spec_final", a.build, [n_req], args)
    for r in range(NR):
        sp.dump(f"out{r}", np.int32, (n_req, gamma + 1))
        sp.dump(f"olen{r}", np.int32, (n_req,))
        sp.dump(f"st{r}", np.int32, (NR * n_rows * 4,))
        sp.dump(f"cd{r}", np.int32, (NR * n_req * 2,))
    out = sp.run(a.krun, a.dry_run)
    if out is None:
        return True

    # numpy reference with the kernels' hash
    def lsm(x):
        m = x.max(-1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))

    ok = True
    ref_tok, ref_len = np.zeros((n_req, gamma + 1), np.int32), np.zeros(n_req, np.int32)
    for b in range(n_req):
        acc = 0
        for i in range(gamma):
            rt, rd = b * (gamma + 1) + i, b * gamma + i
            x = dt[b, i]
            p = np.exp(lsm(tl[rt].astype(np.float64))[x])
            q = np.exp(lsm(dl[rd].astype(np.float64))[x])
            u = _hash_u01_np(seed, rt, -1)
            if u * q < p:
                acc += 1
            else:
                break
        rt = b * (gamma + 1) + acc
        pv = np.exp(lsm(tl[rt].astype(np.float64)))
        qv = np.exp(lsm(dl[b * gamma + min(acc, gamma - 1)].astype(np.float64))) if acc < gamma else 0.0
        w = np.maximum(pv - qv, 0)
        g = -np.log(-np.log(_hash_u01_np(seed, rt, np.arange(NR * V)).astype(np.float64)))
        sc = np.where(w > 0, np.log(np.maximum(w, 1e-300)) + g, -np.inf)
        ref_tok[b, :acc] = dt[b, :acc]
        ref_tok[b, acc] = int(np.argmax(sc))
        ref_len[b] = acc + 1
    for r in range(NR):
        lens = out[f"olen{r}"]
        toks = out[f"out{r}"]
        same_len = np.array_equal(lens, ref_len)
        same_tok = all(np.array_equal(toks[b, : ref_len[b]], ref_tok[b, : ref_len[b]]) for b in range(n_req))
        rearmed = bool((out[f"st{r}"] == -2147483648).all() and (out[f"cd{r}"] == -2147483648).all())
        print(
            f"  {'PASS' if same_len and same_tok else 'FAIL'} rank {r}: accepted lengths {lens.tolist()} "
            f"{'= numpy' if same_len else '!= numpy ' + str(ref_len.tolist())}; tokens {'equal' if same_tok else 'differ'}; "
            f"{'inboxes re-armed' if rearmed else 'inboxes NOT re-armed'}"
        )
        ok &= same_len and same_tok and rearmed
    return bool(ok)


def test_moe_front(a, rng, block_m=32, S=448, rank=2, nwg=256):
    """MoE sublayer front end in one persistent launch (moe_front.py): all-gather consume + MXFP8, router GEMM,
    top-k, bucketing, phases separated by grid barriers. Checks every output against numpy (bit-exact x / MXFP8,
    exact routing tables) and that the inbox is re-armed."""
    kname = f"ergo_moe_front_m{block_m}"
    E, MAXT = 256, 256
    xb = bf16_sanitize(bf16_encode(rng.standard_normal((S, H))))
    g = bf16_encode(rng.standard_normal((E, H)) / math.sqrt(H) * 2)
    bias = (rng.standard_normal(E) * 0.1).astype(np.float32)
    scale = 2.8284271247461903
    sp = Spec(a.work, kname)
    sp.buf("xg", xb)
    sp.buf("xo", nbytes=S * H * 2, fill=0x7F)
    sp.buf("xq", nbytes=S * H, fill=0x7F)
    sp.buf("xs", nbytes=S * H // 32, fill=0x7F)
    sp.buf("g", g)
    sp.buf("bias", bias)
    for n_, sz in (
        ("tid", S * TOPK * 4),
        ("tw", S * TOPK * 4),
        ("slot", S * TOPK * 4),
        ("te", MAXT * 4),
        ("rank", S * TOPK * 4),
    ):
        sp.buf(n_, nbytes=sz, fill=0x7F)
    sp.buf("tt", nbytes=MAXT * block_m * 4, fill=0x7F)
    sp.buf("meta", nbytes=4)
    sp.buf("hist", nbytes=64 * 64 * 4)
    sp.buf("off", nbytes=64 * 64 * 4)
    sp.buf("part", nbytes=-(-S // 64) * 4 * 8 * 64 * 64 * 4)
    sp.buf("bar", nbytes=128)
    args = {"XG": "xg", "XOut": "xo", "XQ": "xq", "XS": "xs", "W": "g", "Bias": "bias", "TopkId": "tid", "TopkW": "tw"}
    args.update({"Rank": "rank", "Hist": "hist", "Off": "off", "TokSlot": "slot", "TileE": "te", "TileTok": "tt"})
    args.update({"Meta": "meta", "Part": "part", "Bar": "bar", "M": S, "my_rank": rank, "scale": scale})
    sp.dispatch(kname, a.build, [nwg], args)
    for n_, dt, sh in (
        ("xg", np.uint16, (S, H)),
        ("xo", np.uint16, (S, H)),
        ("xq", np.uint8, (S, H)),
        ("xs", np.uint8, (S, H // 32)),
        ("tid", np.int32, (S, TOPK)),
        ("tw", np.float32, (S, TOPK)),
        ("slot", np.int32, (S, TOPK)),
        ("te", np.int32, (MAXT,)),
        ("tt", np.int32, (MAXT * block_m,)),
        ("meta", np.int32, (1,)),
        ("bar", np.int32, (32,)),
    ):
        sp.dump(n_, dt, sh)
    out = sp.run(a.krun, a.dry_run)
    if out is None:
        return True
    q, e = mxfp8_quant(bf16_decode(xb))
    okx = (
        np.array_equal(out["xo"], xb)
        and bool((out["xg"] == SENT).all())
        and np.array_equal(out["xq"], q)
        and np.array_equal(out["xs"], e)
    )
    print(f"  {'PASS' if okx else 'FAIL'} P0: clean bf16 x, MXFP8 codes and scales bit-exact, inbox re-armed")
    ids, w, slot, te, tt = route_ref(
        (bf16_decode(xb) @ bf16_decode(g).T).astype(np.float32), bias.astype(np.float64), scale, rank, block_m
    )
    nt = len(te)
    ok_ids = np.array_equal(out["tid"], ids) and np.array_equal(out["tw"].astype(np.float64), w)
    ok_tab = (
        int(out["meta"][0]) == nt
        and np.array_equal(out["slot"], slot)
        and np.array_equal(out["te"][:nt], te)
        and np.array_equal(out["tt"][: nt * block_m], tt)
    )
    print(
        f"  {'PASS' if ok_ids else 'FAIL'} P1-P2: top-8 ids and weights; {'PASS' if ok_tab else 'FAIL'} P3: tile tables ({nt} tiles of {block_m}); barrier generation {out['bar'][0]}, counters left {int(out['bar'][1:10].sum())}"
    )
    return bool(okx and ok_ids and ok_tab)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", default=str(TEP4 / "build"), help="directory with <kernel>.bin and krun")
    ap.add_argument("--krun", help="runner (default: <build>/krun)")
    ap.add_argument(
        "--only",
        default="moe,boundary,attn,swa,dense,router,qkv,ag,embed,spec",
        help="comma list of moe, boundary, attn, swa, dense, router, qkv, ag, embed, spec (checks; front: the experimental persistent MoE front end, build_route.py --front) and perf_moe, perf_attn, perf_dense (timing only)",
    )
    ap.add_argument("--rows", type=int, default=448, help="perf_moe: verify rows a step (c x 7)")
    ap.add_argument("--seqs", type=int, default=64, help="perf_attn: sequences (a multiple of 16)")
    ap.add_argument("--ctx", type=int, default=162000, help="perf_attn: mean context length")
    ap.add_argument("--moe", default=",".join(MOE_CFGS), help="expert GEMM configs to test")
    ap.add_argument("--time", action="store_true", help="also time re-runnable kernels (50 dispatches)")
    ap.add_argument("--keep", help="work directory to keep (default: a temporary one, removed)")
    ap.add_argument("--dry-run", action="store_true", help="inputs, references and specs only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--wcopies", type=int, default=1, help="perf_moe: weight copies rotated per dispatch (4 beats the 256 MB MALL)"
    )
    ap.add_argument("--rand-weights", action="store_true", help="perf_moe: random weight bytes, not fills")
    a = ap.parse_args()
    a.krun = Path(a.krun or Path(a.build) / "krun")
    a.work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="ergo_hwtest_"))
    rng = np.random.default_rng(a.seed)
    want = set(a.only.split(","))
    results = {}
    if "moe" in want:
        for cfg in a.moe.split(","):
            print(f"[moe {cfg}] up -> down -> combine")
            results[f"moe_{cfg}"] = test_moe(a, cfg, rng)
    if "boundary" in want:
        for has_shared, rank in ((False, 0), (True, 0), (True, 3)):
            print(f"[boundary {'moe' if has_shared else 'attn'} rank {rank}]")
            results[f"boundary_{'moe' if has_shared else 'attn'}_r{rank}"] = test_boundary(a, rng, has_shared, rank)
        print("[boundary moe rank 1 + DSpark capture]")
        results["boundary_moe_cap_r1"] = test_boundary(a, rng, True, 1, capture=True)
    if "attn" in want:
        for page in (64, 128):
            print(f"[attention page {page}]")
            results[f"attn_p{page}"] = test_attn(a, rng, page)
    if "router" in want:
        for bmr in (16, 32):
            print(f"[router + route m{bmr}]")
            results[f"router_m{bmr}"] = test_router(a, rng, bmr)
    if "front" in want:
        for bmf in (16, 32):
            print(f"[MoE front end, one persistent launch, m{bmf}]")
            results[f"front_m{bmf}"] = test_moe_front(a, rng, bmf)
    if "spec" in want:
        print("[DSpark verify sampling, 4 vocab shards]")
        results["spec"] = test_spec(a, rng)
    if "embed" in want:
        print("[embedding + attention_norm + all-gather push]")
        results["embed"] = test_embed(a, rng)
    if "ag" in want:
        for mx in (False, True):
            print(f"[all-gather consume{' + MXFP8' if mx else ''}]")
            results[f"ag{'_mx' if mx else ''}"] = test_ag(a, rng, mx)
    if "qkv" in want:
        for kname in QKV:
            print(f"[{kname}]")
            results[kname] = test_qkv(a, kname, rng)
    if "swa" in want:
        print("[sliding-window attention page 64]")
        results["swa_p64"] = test_swa(a, rng)
    if "dense" in want or "perf_dense" in want:
        for kname in DENSE:
            if kname == "ergo_dense_router" or (kname == "ergo_dense_lmhead" and "perf_dense" not in want):
                continue  # 0.5 TFLOP float64 reference: timing only
            print(f"[{kname}]")
            results[kname] = test_dense(a, kname, rng, check_out="dense" in want and kname != "ergo_dense_lmhead")
    if "perf_moe" in want:
        for cfg in a.moe.split(","):
            print(f"[perf moe {cfg}]")
            results[f"perf_moe_{cfg}"] = perf_moe(a, cfg, rng, a.rows)
    if "perf_attn" in want:
        for page in (64, 128):
            print(f"[perf attention page {page}]")
            results[f"perf_attn_p{page}"] = perf_attn(a, rng, page, a.seqs, a.ctx)
    if not a.keep:
        shutil.rmtree(a.work, ignore_errors=True)
    if a.dry_run:
        print(f"DRY RUN: {len(results)} specs written, nothing executed")
        return 0
    bad = [k for k, v in results.items() if not v]
    print(f"SUMMARY: {len(results) - len(bad)}/{len(results)} passed" + (f"; failed: {', '.join(bad)}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
