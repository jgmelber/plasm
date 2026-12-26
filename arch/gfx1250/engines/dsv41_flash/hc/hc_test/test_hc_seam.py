# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU check of the DSv4.1 hc seam kernel (dsv41_hc_seam.cpp built with -DHC_CPU)
against a numpy port of the reference inference code (model.py Block.hc_mixes /
hc_pre / hc_post / RMSNorm, kernel.py hc_split_sinkhorn and act_quant with
ue8m0 round_scale). The kernel source runs unchanged in a workgroup simulator:
every phase for tid 0..255, workgroups in several orders (the last arriver,
which does the reduction, changes), counters must come back to zero."""

import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D, H, MIX, FLAT = 5120, 4, 24, 20480
f32 = np.float32


def bf16(x):
    a = np.ascontiguousarray(x, np.float32)
    b = a.view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
    return r


def bf2f(h):
    return (h.astype(np.uint32) << 16).view(np.float32)


def bfr(x):
    return bf2f(bf16(x))


# e4m3fn codebook (positive), RNE on code index
E4 = np.array([i / 512 if i < 8 else (1 + (i % 8) / 8) * 2.0 ** (i // 8 - 7) for i in range(127)], np.float64)


def enc_e4m3(x):
    a = np.minimum(np.abs(x.astype(np.float64)), 448.0)
    hi = np.minimum(np.searchsorted(E4, a), 126)
    lo = np.maximum(hi - 1, 0)
    dh, dl = E4[hi] - a, a - E4[lo]
    idx = np.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo)
    return (idx + np.signbit(x) * 128).astype(np.uint8)


def reference(src, R, coef, fn, base, scale, w, eps=1e-20, hc_eps=1e-6, iters=20):
    """src [n_src][M][D] f32, R [M][4][D] bf16 codes, coef [M][24]."""
    M = R.shape[0]
    o = bfr(src.sum(0, dtype=f32)) if len(src) else np.zeros((M, D), f32)  # sequential f32 sum
    r = bf2f(R)
    pre_b, post_a, comb_a = coef[:, 0:4], coef[:, 4:8], coef[:, 8:24].reshape(M, 4, 4)
    mix = np.zeros((M, 4, D), f32)
    for j in range(4):
        mix += comb_a[:, j, :, None] * r[:, j, None, :]
    S = bf16(post_a[:, :, None] * o[:, None, :] + mix)
    s = bf2f(S)
    xb = s[:, 0] * pre_b[:, 0:1]
    for k in range(1, 4):
        xb = xb + s[:, k] * pre_b[:, k : k + 1]
    XB = bf16(xb)
    out = dict(S=S, XB=XB)  # noqa: C408
    if fn is not None:
        sf = s.reshape(M, FLAT).astype(np.float64)
        rs = 1.0 / np.sqrt((sf * sf).mean(-1, keepdims=True) + eps)
        mixes = (sf @ fn.astype(np.float64).T) * rs
        sig = lambda v: 1 / (1 + np.exp(-v))
        pre = sig(mixes[:, :4] * scale[0] + base[:4]) + hc_eps
        post = 2 * sig(mixes[:, 4:8] * scale[1] + base[4:8])
        cm = (mixes[:, 8:] * scale[2] + base[8:]).reshape(M, 4, 4)
        cm = np.exp(cm - cm.max(-1, keepdims=True))
        cm = cm / cm.sum(-1, keepdims=True) + hc_eps
        cm = cm / (cm.sum(-2, keepdims=True) + hc_eps)
        for _ in range(iters - 1):
            cm = cm / (cm.sum(-1, keepdims=True) + hc_eps)
            cm = cm / (cm.sum(-2, keepdims=True) + hc_eps)
        out["coef"] = np.concatenate([pre, post, cm.reshape(M, 16)], 1)
    x = bf2f(XB).astype(np.float64)
    rms = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    xn = bfr((bf2f(w)[None, :] * (x * rms)).astype(f32))
    out["XN"] = bf16(xn)
    g = xn.reshape(M, D // 32, 32)
    amax = np.maximum(np.abs(g).max(-1), 1e-4).astype(f32) * f32(1 / 448)
    e = np.ceil(np.log2(amax.astype(np.float64))).astype(np.int64)
    q = np.clip(g / np.ldexp(1.0, e)[..., None], -448, 448)
    out["XQ"] = enc_e4m3(q).reshape(M, D)
    out["XS"] = (e + 127).astype(np.uint8)
    return out


class Args(ctypes.Structure):
    P = ctypes.c_void_p
    _fields_ = [
        ("src", P * 8),
        ("R", P),
        ("S", P),
        ("coef_in", P),
        ("coef_out", P),
        ("fn", P),
        ("base", P),
        ("scale", P),
        ("norm_w", P),
        ("xb", P),
        ("part", P),
        ("counters", P),
        ("xq", P),
        ("xs", P),
        ("xn", P),
        ("src_ld", ctypes.c_longlong),
        ("n_src", ctypes.c_int),
        ("M", ctypes.c_int),
        ("norm_eps", ctypes.c_float),
        ("hc_eps", ctypes.c_float),
        ("sinkhorn_iters", ctypes.c_int),
        ("src_kind", ctypes.c_int),
        ("lamport_err", P),
    ]


assert ctypes.sizeof(Args) == 216
# HC_TG=1 tests the 1-token-per-group build (libhcseam_cpu_tg1.so); every output must match the TG=4 one
TG = int(os.environ.get("HC_TG", "4"))
lib = ctypes.CDLL(os.path.join(HERE, "libhcseam_cpu.so" if TG == 4 else f"libhcseam_cpu_tg{TG}.so"))
lib.dsv41_hc_seam_cpu.argtypes = [ctypes.POINTER(Args), ctypes.c_int]


def ptr(a):
    return a.ctypes.data if a is not None else None


def run_kernel(src, R, coef, fn, base, scale, w, seed=0, with_xn=True, src_kind=0, no_S=False):
    M = R.shape[0]
    groups = (M + TG - 1) // TG
    b = dict(  # noqa: C408
        S=np.zeros_like(R),
        coef_out=np.full((M, 24), np.nan, f32),
        xb=np.zeros((M, D), np.uint16),
        part=np.zeros((M, 10, 26), f32),
        counters=np.zeros(groups, np.uint32),
        xq=np.zeros((M, D), np.uint8),
        xs=np.zeros((M, D // 32), np.uint8),
        xn=np.zeros((M, D), np.uint16) if with_xn else None,
    )
    a = Args()
    for i in range(len(src)):
        a.src[i] = ptr(src[i])
    a.R, a.S, a.coef_in, a.coef_out = ptr(R), None if no_S else ptr(b["S"]), ptr(coef), ptr(b["coef_out"])
    a.fn, a.base, a.scale, a.norm_w = ptr(fn), ptr(base), ptr(scale), ptr(w)
    a.xb, a.part, a.counters, a.xq, a.xs, a.xn = (ptr(b[k]) for k in ("xb", "part", "counters", "xq", "xs", "xn"))
    a.src_ld, a.n_src, a.M = D, len(src), M
    a.norm_eps, a.hc_eps, a.sinkhorn_iters, a.src_kind = 1e-20, 1e-6, 20, src_kind
    b["err"] = np.zeros(1, np.uint32)
    a.lamport_err = b["err"].ctypes.data
    lib.dsv41_hc_seam_cpu(ctypes.byref(a), seed)
    b["reductions"] = ctypes.c_int.in_dll(lib, "dsv41_hc_seam_cpu_reductions").value
    b["groups"] = groups
    return b


def make(rng, M, n_src, first=False):
    if first:
        e = (rng.standard_normal((M, D)) * 0.02).astype(f32)
        R = np.repeat(bf16(e)[:, None, :], 4, 1)
        coef = np.zeros((M, 24), f32)
        coef[:, 0] = 1
        coef[:, 8:24] = np.eye(4, dtype=f32).reshape(16)
        src = []
    else:
        R = bf16(rng.standard_normal((M, 4, D)).astype(f32) * (0.5 + rng.random((M, 4, 1))).astype(f32))
        pre = (1 / (1 + np.exp(-rng.standard_normal((M, 4)))) + 1e-6).astype(f32)
        post = (2 / (1 + np.exp(-rng.standard_normal((M, 4))))).astype(f32)
        cm = rng.random((M, 4, 4)) + 0.1
        for _ in range(20):
            cm /= cm.sum(-1, keepdims=True)
            cm /= cm.sum(-2, keepdims=True)
        coef = np.concatenate([pre, post, cm.reshape(M, 16)], 1).astype(f32)
        src = [(rng.standard_normal((M, D)) * 0.3).astype(f32) for _ in range(n_src)]
    fn = (rng.standard_normal((24, FLAT)) * 0.01).astype(f32)
    base = (rng.standard_normal(24) * 0.5).astype(f32)
    scale = np.array([1.0, 0.8, 1.2], f32) * f32(rng.uniform(0.5, 2))
    w = bf16((1 + 0.1 * rng.standard_normal(D)).astype(f32))
    return np.array(src, f32).reshape(n_src, M, D) if src else np.zeros((0, M, D), f32), R, coef, fn, base, scale, w


def compare(name, k, ref, fn_present=True):
    fails = []
    if not np.array_equal(k["S"], ref["S"]):
        fails.append(f"S mismatches {np.count_nonzero(k['S'] != ref['S'])}")
    if not np.array_equal(k["xb"], ref["XB"]):
        fails.append(f"xB mismatches {np.count_nonzero(k['xb'] != ref['XB'])}")
    if fn_present:
        rel = np.abs(k["coef_out"] - ref["coef"]).max() / np.abs(ref["coef"]).max()
        if not rel < 2e-5:
            fails.append(f"coef rel {rel:.2e}")
    # xn: bf16, allow rare 1-ulp ties from the rsqrt / product order
    dx = np.abs(k["xn"].astype(np.int32) - ref["XN"].astype(np.int32))
    if dx.max() > 1 or np.count_nonzero(dx) > 1e-3 * dx.size:
        fails.append(f"xn ulp max {dx.max()} count {np.count_nonzero(dx)}")
    dq = np.abs(k["xq"].astype(np.int32) - ref["XQ"].astype(np.int32))
    ds = np.count_nonzero(k["xs"] != ref["XS"])
    if ds or np.count_nonzero(dq) > 1e-3 * dq.size:
        fails.append(f"xq codes off {np.count_nonzero(dq)} scales off {ds}")
    if np.any(k["counters"]):
        fails.append("counters not reset")
    if k["reductions"] != k["groups"]:
        fails.append(f"{k['reductions']} reductions for {k['groups']} token groups")
    print(f"{name:28s} {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
    return not fails


class PushArgs(ctypes.Structure):
    P = ctypes.c_void_p
    _fields_ = [
        ("a", P),
        ("b", P),
        ("dst", P * 4),
        ("ld", ctypes.c_longlong),
        ("M", ctypes.c_int),
        ("n_dst", ctypes.c_int),
        ("zero_src", ctypes.c_int),
        ("_pad", ctypes.c_int),
    ]


EMPTY = np.uint32(0x80008000)


def test_lamport(rng):
    """TP4 all-reduce fused into the seam: 4 simulated ranks."""
    push = ctypes.CDLL(os.path.join(HERE, "libarpush_cpu.so"))
    push.dsv41_ar_push_cpu.argtypes = [ctypes.POINTER(PushArgs)]
    unf = ctypes.c_int.in_dll(lib, "lamport_unfilled")
    ok = True
    M = 6
    _, R, coef, fn, base, scale, w = make(rng, M, 1)
    part_a = (rng.standard_normal((4, M, D)) * 0.3).astype(f32)
    part_b = (rng.standard_normal((4, M, D)) * 0.1).astype(f32)
    part_a[1, 0, :8] = -0.0  # -0 + -0 = -0
    part_b[1, 0, :8] = -0.0
    part_a[2, 1, :8] = -1e-45  # f32 denormal: rounds to bf16 -0.0
    part_b[2, 1, :8] = -0.0
    for r, v in enumerate((2.0**25, 1.0, -(2.0**25), 1.0)):  # rank order matters in f32
        part_a[r, 2, 16:24] = v
        part_b[r, 2, 16:24] = 0.0
    inbox = np.full((4, 4, M, D // 2), EMPTY, np.uint32)  # [dest rank][src rank][M][D/2] dwords
    for r in range(4):
        pa = PushArgs(part_a[r].ctypes.data, part_b[r].ctypes.data)
        for d in range(4):
            pa.dst[d] = inbox[d, r].ctypes.data
        pa.ld, pa.M, pa.n_dst, pa.zero_src = D, M, 4, int(r == 3)
        keep_a, keep_b = part_a[r].copy(), part_b[r].copy()
        push.dsv41_ar_push_cpu(ctypes.byref(pa))
        if r == 3:  # zero_src: inputs zeroed after the push (then restored for the reference)
            zs = not np.any(part_a[r]) and not np.any(part_b[r])
            print(f"{'push zero_src zeroes inputs':28s} {'PASS' if zs else 'FAIL'}")
            ok &= zs
            part_a[r], part_b[r] = keep_a, keep_b
        else:
            ok &= bool(np.array_equal(part_a[r], keep_a, equal_nan=True))
    halves = inbox.view(np.uint16)
    canon = not np.any(halves == 0x8000)
    assert np.signbit(bf2f(bf16(part_a + part_b))[1, 0, 0]) and np.signbit(bf2f(bf16(part_a + part_b))[2, 1, 0])
    print(f"{'lamport push canonical':28s} {'PASS' if canon else 'FAIL'} (no 0x8000 pushed)")
    ok &= canon
    # reference: o = bf16( sum_s bf16(a_s + b_s) ) in rank order
    pb = bf2f(bf16(part_a + part_b))
    pb[pb == 0] = 0.0
    ref = reference(pb, R, coef, fn, base, scale, w)
    outs = []
    for d in range(4):
        unf.value = 0
        srcs = [inbox[d, s] for s in range(4)]
        k = run_kernel(srcs, R, coef, fn, base, scale, w, seed=d, src_kind=1)
        ok &= compare(f"lamport rank{d}", k, ref)
        re = bool(np.all(inbox[d] == EMPTY)) and unf.value == 0 and k["err"][0] == 0
        print(f"{'lamport rank' + str(d) + ' inbox re-armed':28s} {'PASS' if re else 'FAIL'}")
        ok &= re
        outs.append(k)
    same = all(np.array_equal(outs[0][f], o[f]) for o in outs[1:] for f in ("S", "coef_out", "xq", "xs", "xn"))
    print(f"{'lamport ranks bit-identical':28s} {'PASS' if same else 'FAIL'}")
    ok &= same
    # an unfilled slot is detected (the GPU would keep polling)
    unf.value = 0
    empty = [np.full((M, D // 2), EMPTY, np.uint32) for _ in range(4)]
    ke = run_kernel(empty, R, coef, fn, base, scale, w, src_kind=1)
    det = unf.value == 1 and ke["err"][0] == 1
    print(f"{'lamport unfilled detected':28s} {'PASS' if det else 'FAIL'}")
    return ok and det


def test_engram_split(rng):
    """Engram layers: HC_POST (norm_w = fn = null: S only) then HC_MIX (src_kind HC_SRC_IDENTITY, S = null)."""
    ok = True
    for M in (6, 13, 96):
        src, R, coef, fn, base, scale, w = make(rng, M, 4)
        ref = reference(src, R, coef, fn, base, scale, w)
        post = run_kernel(list(src), R, coef, None, base, scale, None)
        s_ok = np.array_equal(post["S"], ref["S"])
        quiet = (
            not post["xb"].any()
            and not post["xq"].any()
            and not post["xs"].any()
            and not post["xn"].any()
            and np.isnan(post["coef_out"]).all()
        )
        # the gated stream (stand-in for the Engram gate output): S + a bf16 update
        R2 = bf16(bf2f(post["S"]) + (rng.standard_normal(post["S"].shape) * 0.05).astype(f32))
        eye = coef.copy()
        eye[:, 4:8] = 0
        eye[:, 8:24] = np.eye(4, dtype=f32).reshape(16)  # S = R exactly
        want = run_kernel([], R2, eye, fn, base, scale, w)
        mix = run_kernel([], R2, coef, fn, base, scale, w, src_kind=2, no_S=True)  # post/comb must be ignored
        same = all(np.array_equal(mix[f], want[f]) for f in ("xb", "xn", "xq", "xs", "coef_out")) and np.array_equal(
            want["S"], R2
        )
        no_s = not mix["S"].any()
        good = s_ok and quiet and same and no_s
        print(
            f"{'engram split M=%d' % M:28s} post S {s_ok} post quiet {quiet} mix == seam(S=R) {same} S untouched {no_s} "
            f"-> {'PASS' if good else 'FAIL'}"
        )
        ok &= good
    return ok


def main():
    # e4m3 encoder used by the kernel's reference matches the codebook RNE
    rng = np.random.default_rng(7)
    ok = True
    cases = [
        ("m6_src4", 6, 4, False),
        ("m1_src1", 1, 1, False),
        ("m12_src8", 12, 8, False),
        ("m13_partial_group", 13, 2, False),
        ("m28_grid70", 28, 4, False),
        ("m96_src4", 96, 4, False),
        ("first_seam_m6", 6, 0, True),
    ]
    for name, M, ns, first in cases:
        src, R, coef, fn, base, scale, w = make(rng, M, ns, first)
        ref = reference(src, R, coef, fn, base, scale, w)
        outs = []
        for seed in (0, 3, 5):
            k = run_kernel(list(src), R, coef, fn, base, scale, w, seed=seed)
            ok &= compare(f"{name} order{seed}", k, ref)
            outs.append(k)
        same = all(
            np.array_equal(outs[0][f], o[f]) for o in outs[1:] for f in ("S", "xb", "coef_out", "xq", "xs", "xn")
        )
        print(f"{name:28s} workgroup-order determinism {'PASS' if same else 'FAIL'}")
        ok &= same
        if first:
            exact = np.array_equal(outs[0]["S"], R) and np.array_equal(outs[0]["xb"], R[:, 0])
            print(f"{name:28s} identity seam keeps the stream {'PASS' if exact else 'FAIL'}")
            ok &= exact
    # final seam: no mixes
    src, R, coef, fn, base, scale, w = make(rng, 6, 4)
    ref = reference(src, R, coef, None, base, scale, w)
    k = run_kernel(list(src), R, coef, None, base, scale, w)
    untouched = np.isnan(k["coef_out"]).all()
    ok &= compare("final_seam_no_mixes", k, ref, fn_present=False) and untouched
    print(f"{'final_seam coef_out untouched':28s} {'PASS' if untouched else 'FAIL'}")
    ok &= test_lamport(rng)
    ok &= test_engram_split(rng)
    print("HC_SEAM_CPU_OK" if ok else "HC_SEAM_CPU_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
