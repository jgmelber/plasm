# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""CPU check of the DSv4.1 router kernel (dsv41_router.cpp built with -DRT_CPU) against
a numpy port of model.py Gate.forward (sqrtsoftplus, bias picks, unbiased weights,
norm_topk_prob, route_scale), with the task list compared byte for byte against
dsv41_moe_build_tasks run on the
kernel's own ids and weights."""

import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_hc_seam import bf2f, bf16

D = 5120


class Args(ctypes.Structure):
    P = ctypes.c_void_p
    _fields_ = [
        ("xn", P),
        ("w", P),
        ("bias", P),
        ("part", P),
        ("counter", P),
        ("topk_ids", P),
        ("topk_w", P),
        ("tasks", P),
        ("n_tasks", P),
        ("M", ctypes.c_int),
        ("E", ctypes.c_int),
        ("top_k", ctypes.c_int),
        ("max_tasks", ctypes.c_int),
        ("gate_temp", ctypes.c_float),
        ("route_scale", ctypes.c_float),
    ]


assert ctypes.sizeof(Args) == 96
TASK = np.dtype(
    [
        ("expert_id", "<u4"),
        ("n_toks", "<u4"),
        ("slot_id", "<u4"),
        ("flags", "<u4"),
        ("tok", "<u4", 16),
        ("wt", "<f4", 16),
        ("pick", "<u4", 16),
    ]
)
assert TASK.itemsize == 208
# RT_M16=1: the m16 build (RT_MAX_M 16, librouter_cpu_m16.so): cases with M <= 16, no big kernel
M16 = os.environ.get("RT_M16") == "1"
lib = ctypes.CDLL(os.path.join(HERE, "librouter_cpu_m16.so" if M16 else "librouter_cpu.so"))
lib.dsv41_router_cpu.argtypes = [ctypes.POINTER(Args), ctypes.c_int]
if not M16:
    lib.dsv41_router_big_cpu.argtypes = [ctypes.POINTER(Args), ctypes.c_int]
TILE = 96  # RT_MAX_M: rows per tile of the big kernel
moe = ctypes.CDLL(os.path.join(HERE, "libmoetasks.so"))
moe.dsv41_moe_build_tasks.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_void_p,
]
moe.dsv41_moe_build_tasks.restype = ctypes.c_int


def reference(xn, w, bias, top_k, gate_temp=1.0, route_scale=1.5):
    s = (bf2f(xn).astype(np.float64) @ bf2f(w).astype(np.float64).T) / gate_temp
    sp = np.where(s > 20, s, np.log1p(np.exp(np.minimum(s, 20))))
    sc = np.sqrt(sp)
    v = sc + bias.astype(np.float64)
    E = w.shape[0]
    order = np.lexsort((np.broadcast_to(np.arange(E), v.shape), -v), axis=-1)  # desc value, then low id
    ids = order[:, :top_k]
    wt = np.take_along_axis(sc, ids, 1)
    if top_k > 1:
        wt = wt / (wt.sum(1, keepdims=True) + 1e-20)
    return ids.astype(np.int32), (wt * route_scale), v


def run(xn, w, bias, top_k, max_tasks, seed, E=None, big=False):
    M, E = xn.shape[0], (w.shape[0] if E is None else E)
    T = -(-M // TILE)
    # big: part [8][M][E] f32, then cnt [T][E] u32, then rank [M * top_k] u32; counter [1 + T]; small: [0] + 3 tile counters (96 build)
    part = np.zeros(8 * M * E + (T * E + M * top_k if big else 0), np.float32)
    b = dict(  # noqa: C408
        part=part,
        counter=np.zeros(1 + T if big else 4, np.uint32),
        ids=np.full((M, top_k), -7, np.int32),
        wt=np.zeros((M, top_k), np.float32),
        tasks=np.zeros(max_tasks + 2, TASK),
        n=np.zeros(1, np.uint32),
    )
    b["tasks"].view(np.uint8)[:] = 0xCD
    a = Args(
        xn.ctypes.data,
        w.ctypes.data,
        bias.ctypes.data,
        b["part"].ctypes.data,
        b["counter"].ctypes.data,
        b["ids"].ctypes.data,
        b["wt"].ctypes.data,
        b["tasks"].ctypes.data,
        b["n"].ctypes.data,
        M,
        E,
        top_k,
        max_tasks,
        1.0,
        1.5,
    )
    (lib.dsv41_router_big_cpu if big else lib.dsv41_router_cpu)(ctypes.byref(a), seed)
    b["red"] = ctypes.c_int.in_dll(lib, "dsv41_router_cpu_reductions").value
    return b


def agy_tasks(ids, wt, E, top_k, max_tasks):
    M = ids.shape[0]
    out = np.zeros(max_tasks, TASK)
    act = ctypes.c_uint32()
    n = moe.dsv41_moe_build_tasks(
        np.ascontiguousarray(ids).ctypes.data,
        np.ascontiguousarray(wt).ctypes.data,
        M,
        top_k,
        E,
        out.ctypes.data,
        max_tasks,
        ctypes.byref(act),
    )
    return n, out


def max_tasks_bound(M, E, top_k):
    """Tight task bound: U used experts cost 1 pick each, every further task 16 more."""
    P = M * top_k
    U = min(E, P)
    return U + (P - U) // 16


def bad_shape(name, M, E, top_k, max_tasks=8, big=False):
    """Out-of-limit shapes: n_tasks = 0xFFFFFFFF, nothing else written, no reduction."""
    xn = np.zeros((M, D), np.uint16)
    w = np.zeros((max(E, 1), D), np.uint16)
    bias = np.zeros(max(E, 1), np.float32)
    k = run(xn, w, bias, top_k, max_tasks, 0, E=E, big=big)
    ok = (
        k["n"][0] == 0xFFFFFFFF
        and k["red"] == 0
        and np.all(k["ids"] == -7)
        and np.all(k["wt"] == 0)
        and np.all(k["tasks"].view(np.uint8) == 0xCD)
        and not k["counter"].any()
    )
    print(f"{name:22s} rejected {'PASS' if ok else 'FAIL'}")
    return ok


def case(name, M, E, top_k, rng, hot=False, tie=False, max_tasks=None, expect_overflow=False, big=False):
    xn = bf16((rng.standard_normal((M, D)) * (0.5 + rng.random((M, 1)))).astype(np.float32))
    w = bf16((rng.standard_normal((E, D)) * 0.02).astype(np.float32))
    bias = (rng.standard_normal(E) * 0.05).astype(np.float32)
    if hot:
        bias[7] = 100.0  # every token picks expert 7 -> ceil(M/16) chunks
        bias[200 % E] = 50.0
        if big:
            # expert 77 wins on every 5th row only (rank r/5): its 16-pick chunks straddle the tile edges
            # at rows 80..160 etc., which the all-rows hot experts (chunk edges = multiples of 16) never do
            v = rng.standard_normal(D).astype(np.float32)
            v /= np.linalg.norm(v)
            x = bf2f(xn).astype(np.float32)
            x -= np.outer(x @ v, v)
            x[::5] += 10.0 * v
            xn = bf16(x)
            w[77] = bf16((20.0 * v).astype(np.float32))
    if tie:
        # fast tail: lane l owns experts 12l..12l+11 (E384), so test ties in one lane and across lanes
        w[23] = w[5]  # experts 5, 9 (lane 0), 23 (lane 1): equal scores, all
        w[9] = w[5]  # selected (order test)
        bias[5] = bias[9] = bias[23] = 100.0
        bias[[40, 41]] = (60.0, 61.0)  # slots 4, 5
        w[330] = w[300]  # 300 (lane 25) and 330 (lane 27) tie for the last slot
        w[310] = w[300]  # after the list is full; 310 (lane 25) too: 300 must win
        bias[300] = bias[310] = bias[330] = 30.0
    if max_tasks is None:
        max_tasks = max_tasks_bound(M, E, top_k)
    ref_ids, ref_wt, v = reference(xn, w, bias, top_k)
    ok = True
    outs = []
    for seed in (0, 1, 4):
        k = run(xn, w, bias, top_k, max_tasks, seed, big=big)
        outs.append(k)
        fails = []
        if k["red"] != 1:
            fails.append(f"{k['red']} reductions")
        if k["counter"].any():
            fails.append("counter not reset")
        if not np.array_equal(k["ids"], ref_ids):
            fails.append(f"ids differ in {np.count_nonzero(k['ids'] != ref_ids)}")
        rel = np.abs(k["wt"] - ref_wt).max() / np.abs(ref_wt).max()
        if not rel < 1e-5:
            fails.append(f"weights rel {rel:.1e}")
        n_ref, t_ref = agy_tasks(k["ids"], k["wt"], E, top_k, max_tasks)
        if expect_overflow:
            if k["n"][0] != 0xFFFFFFFF or n_ref != -1:
                fails.append(f"overflow: kernel n={k['n'][0]:#x} builder={n_ref}")
            if not (k["tasks"].view(np.uint8) == 0xCD).all():
                fails.append("tasks written on overflow")
        else:
            if k["n"][0] != n_ref:
                fails.append(f"n_tasks {k['n'][0]} vs builder {n_ref}")
            elif k["tasks"][:n_ref].tobytes() != t_ref[:n_ref].tobytes():
                bad = [i for i in range(n_ref) if k["tasks"][i].tobytes() != t_ref[i].tobytes()]
                fails.append(f"tasks differ from task-list builder at {bad[:4]}")
            if not (k["tasks"][n_ref:].view(np.uint8) == 0xCD).all():
                fails.append("wrote past n_tasks")
        print(
            f"{name:22s} order{seed} n_tasks={k['n'][0] if k['n'][0] != 0xFFFFFFFF else 'OVF':>4} "
            f"{'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}"
        )
        ok &= not fails
    same = all(
        o["ids"].tobytes() == outs[0]["ids"].tobytes()
        and o["wt"].tobytes() == outs[0]["wt"].tobytes()
        and o["tasks"].tobytes() == outs[0]["tasks"].tobytes()
        for o in outs[1:]
    )
    print(f"{name:22s} workgroup-order determinism {'PASS' if same else 'FAIL'}")
    if tie:
        t0 = [int(i) for i in outs[0]["ids"][0]]
        good = t0[:3] == [5, 9, 23] and t0[5] == 300 and 310 not in t0 and 330 not in t0
        print(f"{name:22s} equal scores -> lower id first {t0} {'PASS' if good else 'FAIL'}")
        ok &= good
    return ok and same


def main():
    rng = np.random.default_rng(11)
    ok = True
    if M16:
        global case, bad_shape
        case_all, bad_all = case, bad_shape

        def case(name, M, E, top_k, rng, big=False, **kw):
            return True if big or M > 16 else case_all(name, M, E, top_k, rng, **kw)

        def bad_shape(name, M, E, top_k, big=False, **kw):
            return True if big else bad_all(name, M, E, top_k, **kw)

        ok &= case_all("m16_e384_hot", 16, 384, 6, rng, hot=True)
        ok &= case_all("m16_dspark_hot", 16, 128, 3, rng, hot=True)
        ok &= case_all("m16_ties", 16, 384, 6, rng, tie=True)
        ok &= case_all("m16_bound_exact", 16, 384, 6, rng, hot=True, max_tasks=max_tasks_bound(16, 384, 6))
        ok &= case_all("m16_overflow", 16, 384, 6, rng, hot=True, max_tasks=2, expect_overflow=True)
        ok &= case_all("m16_e256_top4_generic", 16, 256, 4, rng)
        ok &= bad_all("bad_m17", 17, 384, 6)
    ok &= case("m6_e384_top6", 6, 384, 6, rng)
    ok &= case("m1_e384_top6", 1, 384, 6, rng)
    ok &= case("m12_e384_top6", 12, 384, 6, rng)
    ok &= case("m96_e384_hot", 96, 384, 6, rng, hot=True)
    ok &= case("m48_e384", 48, 384, 6, rng)
    ok &= case("m5_dspark_e128_top3", 5, 128, 3, rng)
    ok &= case("m80_dspark_hot", 80, 128, 3, rng, hot=True)
    ok &= case("m77_dspark_hot_partial", 77, 128, 3, rng, hot=True)  # 77 = 4 x 16 + 13: padded chunk
    ok &= case("m40_e384_hot_partial", 40, 384, 6, rng, hot=True)
    ok &= case("m6_ties", 6, 384, 6, rng, tie=True)
    ok &= case("m96_overflow", 96, 384, 6, rng, hot=True, max_tasks=8, expect_overflow=True)
    # generic phases 5/6b (pairs other than E384/top6 and E128/top3)
    ok &= case("m12_e256_top4_generic", 12, 256, 4, rng)
    ok &= case("m40_e384_top3_hot_gen", 40, 384, 3, rng, hot=True)
    ok &= case("m9_e128_top6_generic", 9, 128, 6, rng, tie=False)
    # tight bound: all-hot shapes reach it exactly; bound - 1 overflows
    for M, E, k in ((96, 384, 6), (96, 128, 3)):
        ok &= case(f"m{M}_e{E}_bound_exact", M, E, k, rng, hot=True, max_tasks=max_tasks_bound(M, E, k))
    ok &= bad_shape("bad_m97", 97, 384, 6)
    ok &= bad_shape("bad_e100", 6, 100, 6)
    ok &= bad_shape("bad_top7", 6, 384, 7)
    ok &= bad_shape("bad_m0", 0, 384, 6)
    # big kernel (prefill / large batches): row tiles of 96, task chunks across tile edges
    ok &= case("big_m6_one_tile", 6, 384, 6, rng, big=True)
    ok &= case("big_m96_hot_one_tile", 96, 384, 6, rng, hot=True, big=True)
    ok &= case("big_m97_two_tiles", 97, 384, 6, rng, big=True)
    ok &= case("big_m300_hot", 300, 384, 6, rng, hot=True, big=True)
    ok &= case("big_m1024_e384", 1024, 384, 6, rng, big=True)
    ok &= case("big_m1024_hot_bound", 1024, 384, 6, rng, hot=True, big=True, max_tasks=max_tasks_bound(1024, 384, 6))
    ok &= case("big_m500_dspark_hot", 500, 128, 3, rng, hot=True, big=True)
    ok &= case("big_m200_e256_top4_gen", 200, 256, 4, rng, hot=True, big=True)
    ok &= case("big_m150_ties", 150, 384, 6, rng, tie=True, big=True)
    ok &= case("big_m400_overflow", 400, 384, 6, rng, hot=True, max_tasks=40, expect_overflow=True, big=True)
    ok &= bad_shape("big_bad_m4097", 4097, 384, 6, big=True)
    ok &= bad_shape("big_bad_m0", 0, 384, 6, big=True)
    ok &= bad_shape("big_bad_top7", 200, 384, 7, big=True)
    print("ROUTER_CPU_OK" if ok else "ROUTER_CPU_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
