# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Generate binary 1-GPU test fixtures (.bin) for DeepSeek-V4.1-Flash E2-1 TP4
Routed MoE W4A8 small-M kernels:
  - k_dsv41_moe_gu_w4a8.bin
  - k_dsv41_moe_dn_w4a8_k576.bin
  - k_dsv41_moe_dn_w4a8_k640.bin

Uses @cdx's E1 --mode tp4 exact math (Fixture/golden_math) and cross-checks
against our kernel-exact C reference (libdsv41_moe.so). Explicitly asserts
ZERO 0xFF (E8M0 NaN) scale bytes across every input, weight, and MID tensor.

Cases generated into <outdir>:
  1. tp4_m6_main.bin       : M=6,  top_k=6, H=5120, I_local=576, E=384 (packed + sparse E=384, all 3 DN modes)
  2. tp4_m12_main.bin      : M=12, top_k=6, H=5120, I_local=576, E=384 (c16 B=2 verify, all 3 DN modes)
  3. tp4_m48_main.bin      : M=48, top_k=6, H=5120, I_local=576, E=384 (multi-batch verify, all 3 DN modes)
  4. tp4_m96_main.bin      : M=96, top_k=6, H=5120, I_local=576, E=384 (stress: >16-tok multi-slot + 1-tok experts)
  5. dspark_m5.bin         : M=5,  top_k=3, H=5120, I_local=576, E=128 (DSpark drafter L40, all 3 DN modes)
  6. edge_clamp_empty.bin  : M=6,  top_k=6, H=5120, I_local=576, E=384 (SwiGLU +/-10 clamp, neg/zero rows, exact MID)
"""

import argparse
import ctypes
import struct
import sys
import time
from pathlib import Path

import numpy as np

E1_DIR = Path(__file__).resolve().parents[3] / "tests" / "dsv41_flash"
sys.path.insert(0, str(E1_DIR))

from fixture import Fixture, Trace
from golden_math import FP4, FP8, bf, quant, route, sigmoid

MOE_CASE_MAGIC = b"DSV4MOE1"
MOE_CASE_VERSION = 1

MOE_CASE_FLAG_SPARSE_E = 1 << 0
MOE_CASE_FLAG_ALL_DN_MODES = 1 << 1
MOE_CASE_FLAG_EXACT_MID = 1 << 2
MOE_CASE_FLAG_PAD_K640 = 1 << 3

H_DIM = 5120
I_FULL = 2304
I_LOCAL = 576
MID_K_STRIDE = 640
MID_S_STRIDE = 20
SWIGLU_LIMIT = 10.0


class Dsv41MoeTask(ctypes.Structure):
    _fields_ = [
        ("expert_id", ctypes.c_uint32),
        ("n_toks", ctypes.c_uint32),
        ("slot_id", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("tok_indices", ctypes.c_uint32 * 16),
        ("tok_weights", ctypes.c_float * 16),
        ("pick_indices", ctypes.c_uint32 * 16),
    ]


class Dsv41MoeGuArgs(ctypes.Structure):
    _fields_ = [
        ("x_fp8", ctypes.c_uint64),
        ("x_scale", ctypes.c_uint64),
        ("w1_fp4", ctypes.c_uint64),
        ("w1_scale", ctypes.c_uint64),
        ("w3_fp4", ctypes.c_uint64),
        ("w3_scale", ctypes.c_uint64),
        ("task_list", ctypes.c_uint64),
        ("out_mid_fp8", ctypes.c_uint64),
        ("out_mid_scale", ctypes.c_uint64),
        ("n_tasks", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("I_local", ctypes.c_uint32),
        ("mid_k_stride", ctypes.c_uint32),
        ("mid_s_stride", ctypes.c_uint32),
        ("exp_w_stride", ctypes.c_uint32),
        ("exp_s_stride", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n_tasks_ptr", ctypes.c_uint64),
    ]


class Dsv41MoeDnArgs(ctypes.Structure):
    _fields_ = [
        ("mid_fp8", ctypes.c_uint64),
        ("mid_scale", ctypes.c_uint64),
        ("w2_fp4", ctypes.c_uint64),
        ("w2_scale", ctypes.c_uint64),
        ("task_list", ctypes.c_uint64),
        ("out_ptr", ctypes.c_uint64),
        ("n_tasks", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("I_local", ctypes.c_uint32),
        ("mid_k_stride", ctypes.c_uint32),
        ("mid_s_stride", ctypes.c_uint32),
        ("exp_w_stride", ctypes.c_uint32),
        ("exp_s_stride", ctypes.c_uint32),
        ("out_mode", ctypes.c_uint32),
        ("w2_row_bytes", ctypes.c_uint32),
        ("w2_s_row_bytes", ctypes.c_uint32),
        ("n_tasks_ptr", ctypes.c_uint64),
        ("push_add2_ptr", ctypes.c_uint64),
        ("push_counters_ptr", ctypes.c_uint64),
        ("push_err_ptr", ctypes.c_uint64),
        ("push_dst", ctypes.c_uint64 * 4),
        ("push_n_dst", ctypes.c_uint32),
        ("push_flags", ctypes.c_uint32),
        ("push_M", ctypes.c_uint32),
        ("push_dst_ld", ctypes.c_uint32),
        ("_push_pad", ctypes.c_uint64),
    ]


assert ctypes.sizeof(Dsv41MoeDnArgs) == 176


def align64k(n: int) -> int:
    return ((n + 65535) // 65536) * 65536


def load_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.dsv41_moe_build_tasks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.dsv41_moe_build_tasks.restype = ctypes.c_int
    lib.dsv41_mxfp8_quant_rows_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.dsv41_mxfp8_quant_rows_cpu.restype = None
    lib.dsv41_moe_gu_w4a8_cpu_ref.argtypes = [ctypes.POINTER(Dsv41MoeGuArgs)]
    lib.dsv41_moe_gu_w4a8_cpu_ref.restype = ctypes.c_int
    lib.dsv41_moe_dn_w4a8_cpu_ref.argtypes = [ctypes.POINTER(Dsv41MoeDnArgs), ctypes.c_int]
    lib.dsv41_moe_dn_w4a8_cpu_ref.restype = ctypes.c_int
    lib.dsv41_moe_reduce_picks_cpu.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.dsv41_moe_reduce_picks_cpu.restype = None
    return lib


def assert_no_nan_scales(arr: np.ndarray, label: str) -> None:
    arr_u8 = np.asarray(arr, dtype=np.uint8)
    n_ff = int(np.sum(arr_u8 == 0xFF))
    if n_ff != 0:
        raise AssertionError(f"{label}: found {n_ff} illegal 0xFF (E8M0 NaN) scale bytes!")


def gen_tp4_rank0_expert_weights(fix: Fixture, layer: int, expert_id: int, scale_boost: int = 0):
    """Generate exact E1 TP4 rank-0 W1, W3 ([576, 2560] FP4 + [576, 160] UE8M0)
    and W2 ([5120, 288] FP4 + [5120, 18] UE8M0) for one active expert."""
    tag = f"l{layer}.moe.expert{expert_id}"

    def load_gu_rank0(mat_name: str):
        # Rows 0..575 span tile 0 (0..511) and first 64 rows of tile 512 (512..1023)
        w0, a0 = fix.weight_tile(f"{tag}.{mat_name}", H_DIM, 512, 0, "fp4")
        w1, a1 = fix.weight_tile(f"{tag}.{mat_name}", H_DIM, 512, 512, "fp4")
        codes = np.ascontiguousarray(np.concatenate([a0["codes"], a1["codes"][:64]], axis=0))
        scales = np.ascontiguousarray(np.concatenate([a0["scales"], a1["scales"][:64]], axis=0))
        w_deq = np.ascontiguousarray(np.concatenate([w0, w1[:64]], axis=0))
        if scale_boost != 0:
            # Clamp boosted UE8M0 scales strictly to [1, 254] (NEVER 0xFF!)
            scales = np.clip(scales.astype(np.int32) + scale_boost, 1, 254).astype(np.uint8)
            w_deq = dequant_fp4(codes, scales)
        assert_no_nan_scales(scales, f"{tag}.{mat_name}.scales")
        return codes, scales, w_deq

    def load_w2_rank0():
        c_parts, s_parts, w_parts = [], [], []
        for start in range(0, H_DIM, 512):
            wt, aux = fix.weight_tile(f"{tag}.w2", I_FULL, 512, start, "fp4")
            c_parts.append(aux["codes"][:, : I_LOCAL // 2])
            s_parts.append(aux["scales"][:, : I_LOCAL // 32])
            w_parts.append(wt[:, :I_LOCAL])
        codes = np.ascontiguousarray(np.concatenate(c_parts, axis=0))
        scales = np.ascontiguousarray(np.concatenate(s_parts, axis=0))
        w_deq = np.ascontiguousarray(np.concatenate(w_parts, axis=0))
        assert_no_nan_scales(scales, f"{tag}.w2.scales")
        return codes, scales, w_deq

    w1_c, w1_s, w1_d = load_gu_rank0("w1")
    w3_c, w3_s, w3_d = load_gu_rank0("w3")
    w2_c, w2_s, w2_d = load_w2_rank0()
    return (w1_c, w1_s, w1_d), (w3_c, w3_s, w3_d), (w2_c, w2_s, w2_d)


FP4_BOOK = np.concatenate((FP4, -FP4)).astype(np.float32)
FP8_BOOK = np.concatenate((FP8, np.array([0.0], np.float32), -FP8, np.array([0.0], np.float32)))


def dequant_fp4(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    lo = codes & 0x0F
    hi = (codes >> 4) & 0x0F
    unpacked = np.empty((codes.shape[0], codes.shape[1] * 2), dtype=np.uint8)
    unpacked[:, 0::2] = lo
    unpacked[:, 1::2] = hi
    vals = FP4_BOOK[unpacked]
    sc = np.ldexp(np.ones_like(scales, dtype=np.float32), scales.astype(np.int32) - 127)
    return (vals.reshape(codes.shape[0], scales.shape[1], 32) * sc[:, :, None]).reshape(codes.shape[0], -1)


def dequant_fp8(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    vals = FP8_BOOK[codes]
    sc = np.ldexp(np.ones_like(scales, dtype=np.float32), scales.astype(np.int32) - 127)
    return (vals.reshape(codes.shape[0], scales.shape[1], 32) * sc[:, :, None]).reshape(codes.shape[0], -1)


def build_routing(fix: Fixture, layer: int, x: np.ndarray, E: int, top_k: int, kind: str, seed: int):
    """Compute realistic sparse E1 routing IDs [M, top_k] in [0..E-1] and weights [M, top_k]."""
    M = x.shape[0]
    rng = np.random.default_rng(seed + 9001)
    name = f"l{layer}.moe"

    if kind in ("e1_natural",):
        # Exact E1 Fixture router: logits = x @ w_gate.T + bias -> route()
        w_gate_parts = []
        for start in range(0, E, 512):
            wt, _ = fix.weight_tile(name + ".gate", H_DIM, min(E - start, 512), start, "bf16")
            w_gate_parts.append(wt)
        w_gate = np.concatenate(w_gate_parts, axis=0)
        logits = x @ w_gate.T
        bias = fix.rand(name + ".bias", E)
        ids, weights = route(logits, bias, top_k)
        return np.ascontiguousarray(ids.astype(np.int32)), np.ascontiguousarray(weights.astype(np.float32))

    if kind == "e1_clustered_48":
        # Realistic load-skewed routing over sparse E=384 (~40 active experts across 0..383)
        pool = np.sort(rng.choice(E, size=40, replace=False))
        pool[-1] = E - 1  # exercise high expert ID = 383
        logits = rng.standard_normal((M, E), dtype=np.float32) * np.float32(0.5)
        bias = np.full(E, -20.0, dtype=np.float32)
        bias[pool] = rng.uniform(-0.3, 0.8, size=len(pool)).astype(np.float32)
        ids, weights = route(logits, bias, top_k)
        return np.ascontiguousarray(ids.astype(np.int32)), np.ascontiguousarray(weights.astype(np.float32))

    if kind == "stress_m96":
        # Stress routing for M=96, top_k=6:
        #   - Hot expert A (id=7):   52 tokens -> 4 tasks (16, 16, 16, 4)
        #   - Hot expert B (id=199): 27 tokens -> 2 tasks (16, 11)
        #   - Hot expert C (id=383): 17 tokens -> 2 tasks (16, 1)  [16+1 boundary!]
        #   - Exact-16 expert (id=64): 16 tokens -> 1 task (16)
        #   - Cold 1-token experts: >= 12 distinct experts with count == 1
        #   - Medium experts (2..15 tokens) fill remaining picks (~48 total active experts)
        ids = np.full((M, top_k), -1, dtype=np.int32)
        weights = np.zeros((M, top_k), dtype=np.float32)

        hot_specs = [(7, 52), (199, 27), (383, 17), (64, 16)]
        # Assign hot experts across distinct tokens
        tok_used = [set() for _ in range(M)]
        tok_slot = [0] * M
        for eid, cnt in hot_specs:
            chosen_toks = np.sort(rng.choice(M, size=cnt, replace=False))
            for t in chosen_toks:
                s = tok_slot[t]
                ids[t, s] = eid
                tok_used[t].add(eid)
                tok_slot[t] += 1

        # Assign 12 guaranteed 1-token cold experts spread across 0..383
        cold_ids = [0, 3, 19, 45, 88, 127, 155, 211, 256, 301, 340, 381]
        for idx, eid in enumerate(cold_ids):
            t = (idx * 7) % M
            while tok_slot[t] >= top_k or eid in tok_used[t]:
                t = (t + 1) % M
            ids[t, tok_slot[t]] = eid
            tok_used[t].add(eid)
            tok_slot[t] += 1

        # Medium pool (~32 experts) for remaining slots (capped at 15 tokens each)
        forbidden = {e for e, _ in hot_specs} | set(cold_ids)
        med_candidates = [e for e in range(E) if e not in forbidden]
        med_pool = sorted(rng.choice(med_candidates, size=34, replace=False).tolist())
        med_cnt = {e: 0 for e in med_pool}
        for t in range(M):
            while tok_slot[t] < top_k:
                avail = [e for e in med_pool if e not in tok_used[t] and med_cnt[e] < 15]
                eid = int(rng.choice(avail))
                ids[t, tok_slot[t]] = eid
                tok_used[t].add(eid)
                med_cnt[eid] += 1
                tok_slot[t] += 1

        # Generate E1-like normalized routing weights (sum * 1.5, matching golden_math.route)
        raw_scores = rng.uniform(0.3, 1.5, size=(M, top_k)).astype(np.float32)
        weights = raw_scores / (raw_scores.sum(axis=-1, keepdims=True) + np.float32(1e-20)) * np.float32(1.5)

        # Assert stress structural invariants
        uniq, counts = np.unique(ids, return_counts=True)
        cnt_map = dict(zip(uniq.tolist(), counts.tolist()))
        assert cnt_map[7] == 52 and cnt_map[199] == 27 and cnt_map[383] == 17 and cnt_map[64] == 16
        assert sum(1 for c in counts if c == 1) >= 12
        assert max(uniq) == 383
        return np.ascontiguousarray(ids), np.ascontiguousarray(weights.astype(np.float32))

    if kind == "edge_clamp":
        # M=6, top_k=6 over 12 active experts (out of 384 -> 372 empty/idle experts!):
        #   - expert 5:   all 6 tokens (n_toks = 6, includes zero row + clamped rows)
        #   - expert 383: 5 tokens (high expert ID)
        #   - experts with n_toks = 1, 2, 3, 4
        pool = [0, 5, 17, 42, 99, 128, 191, 255, 300, 350, 382, 383]
        ids = np.array(
            [
                [5, 383, 0, 17, 42, 99],
                [5, 383, 17, 42, 128, 191],
                [5, 383, 42, 128, 255, 300],
                [5, 383, 128, 255, 350, 382],
                [5, 383, 0, 17, 191, 300],
                [5, 0, 42, 128, 255, 382],
            ],
            dtype=np.int32,
        )
        assert ids.shape == (M, top_k)
        raw_scores = rng.uniform(0.5, 1.5, size=(M, top_k)).astype(np.float32)
        weights = raw_scores / (raw_scores.sum(axis=-1, keepdims=True) + np.float32(1e-20)) * np.float32(1.5)
        return np.ascontiguousarray(ids), np.ascontiguousarray(weights.astype(np.float32))

    raise ValueError(f"Unknown routing kind: {kind}")


def generate_case(lib, outdir: Path, spec: dict) -> dict:
    t0 = time.perf_counter()
    name = spec["name"]
    layer = spec["layer"]
    M = spec["M"]
    top_k = spec["top_k"]
    E_full = spec["E_full"]
    seed = spec["seed"]
    flags = spec["flags"]
    routing_kind = spec["routing"]
    scale_boost = spec.get("scale_boost", 0)

    trace = Trace(include_weights=True)
    fix = Fixture(seed=seed, trace=trace)
    rng = np.random.default_rng(seed + M * 17 + layer)

    # 1. Build input activations x [M, H] (BF16-rounded F32, matching E1)
    if spec.get("edge_clamp", False):
        # Mix large positive/negative activations (to trigger SwiGLU +/-10 clamp) + exact all-zero row!
        x = rng.standard_normal((M, H_DIM), dtype=np.float32) * np.float32(18.0)
        x[0] = np.abs(x[0]) * np.float32(1.5)  # large positive
        x[1] = -np.abs(x[1]) * np.float32(1.5)  # large negative
        x[2] = np.float32(0.0)  # exact all-zero row (exercises 1e-4 amax floor)
        x = bf(x)
    else:
        x = bf(rng.standard_normal((M, H_DIM), dtype=np.float32) * np.float32(0.15))

    # 2. Build routing [M, top_k]
    ids_full, weights = build_routing(fix, layer, x, E_full, top_k, routing_kind, seed)
    active_ids = np.ascontiguousarray(np.unique(ids_full).astype(np.uint32))
    n_active_e = len(active_ids)
    id_to_compact = {int(e): i for i, e in enumerate(active_ids)}
    ids_compact = np.ascontiguousarray(np.vectorize(id_to_compact.get)(ids_full).astype(np.int32))

    # 3. Quantize x -> MXFP8 via E1 golden_math.quant AND cross-check vs C quantizer
    x_deq, x_fp8_e1, x_sc_e1 = quant(x, "window")
    x_fp8 = np.zeros((M, H_DIM), dtype=np.uint8)
    x_sc = np.zeros((M, H_DIM // 32), dtype=np.uint8)
    lib.dsv41_mxfp8_quant_rows_cpu(
        np.ascontiguousarray(x, dtype=np.float32).ctypes.data,
        M,
        H_DIM,
        x_fp8.ctypes.data,
        x_sc.ctypes.data,
    )
    assert np.array_equal(x_fp8, x_fp8_e1), f"{name}: x_fp8 mismatch vs E1 quant!"
    assert np.array_equal(x_sc, x_sc_e1), f"{name}: x_scale mismatch vs E1 quant!"
    assert_no_nan_scales(x_sc, f"{name}.x_scale")

    # 4. Build compact active-expert task list via C dsv41_moe_build_tasks
    #    and cross-check sparse full E_full task count == compact task count
    max_tasks = M * top_k + 32
    tasks = (Dsv41MoeTask * max_tasks)()
    c_act_e = ctypes.c_uint32(0)
    n_tasks = lib.dsv41_moe_build_tasks(
        ids_compact.ctypes.data,
        weights.ctypes.data,
        M,
        top_k,
        n_active_e,
        ctypes.byref(tasks),
        max_tasks,
        ctypes.byref(c_act_e),
    )
    assert n_tasks > 0 and c_act_e.value == n_active_e

    tasks_full = (Dsv41MoeTask * max_tasks)()
    c_act_full = ctypes.c_uint32(0)
    n_tasks_full = lib.dsv41_moe_build_tasks(
        ids_full.ctypes.data,
        weights.ctypes.data,
        M,
        top_k,
        E_full,
        ctypes.byref(tasks_full),
        max_tasks,
        ctypes.byref(c_act_full),
    )
    assert n_tasks_full == n_tasks and c_act_full.value == n_active_e

    # 5. Generate exact E1 TP4 rank-0 weights for all active experts
    exp_gu_w_stride = align64k(I_LOCAL * (H_DIM // 2))
    exp_gu_s_stride = align64k(I_LOCAL * (H_DIM // 32))
    exp_dn_w576_stride = align64k(H_DIM * 288)
    exp_dn_s576_stride = align64k(H_DIM * 18)
    exp_dn_w640_stride = align64k(H_DIM * 320)
    exp_dn_s640_stride = align64k(H_DIM * 20)

    # Tightly packed disk arrays
    w1_c_pack = np.empty((n_active_e, I_LOCAL, H_DIM // 2), dtype=np.uint8)
    w1_s_pack = np.empty((n_active_e, I_LOCAL, H_DIM // 32), dtype=np.uint8)
    w3_c_pack = np.empty((n_active_e, I_LOCAL, H_DIM // 2), dtype=np.uint8)
    w3_s_pack = np.empty((n_active_e, I_LOCAL, H_DIM // 32), dtype=np.uint8)
    w2_c_pack = np.empty((n_active_e, H_DIM, 288), dtype=np.uint8)
    w2_s_pack = np.empty((n_active_e, H_DIM, 18), dtype=np.uint8)

    # 64 KiB-strided buffers for C kernel-exact reference
    w1_w_buf = np.zeros((n_active_e, exp_gu_w_stride), dtype=np.uint8)
    w1_s_buf = np.zeros((n_active_e, exp_gu_s_stride), dtype=np.uint8)
    w3_w_buf = np.zeros((n_active_e, exp_gu_w_stride), dtype=np.uint8)
    w3_s_buf = np.zeros((n_active_e, exp_gu_s_stride), dtype=np.uint8)
    w2_w576_buf = np.zeros((n_active_e, exp_dn_w576_stride), dtype=np.uint8)
    w2_s576_buf = np.zeros((n_active_e, exp_dn_s576_stride), dtype=np.uint8)
    w2_w640_buf = np.zeros((n_active_e, exp_dn_w640_stride), dtype=np.uint8)
    w2_s640_buf = np.zeros((n_active_e, exp_dn_s640_stride), dtype=np.uint8)

    # Vectorized E1 cross-check accumulator + clamp counter
    n_clamped_elems = 0
    e1_partial_f32 = np.zeros((M, H_DIM), dtype=np.float32)

    for idx, eid in enumerate(active_ids):
        (w1c, w1s, w1d), (w3c, w3s, w3d), (w2c, w2s, w2d) = gen_tp4_rank0_expert_weights(
            fix, layer, int(eid), scale_boost=scale_boost
        )
        w1_c_pack[idx] = w1c
        w1_s_pack[idx] = w1s
        w3_c_pack[idx] = w3c
        w3_s_pack[idx] = w3s
        w2_c_pack[idx] = w2c
        w2_s_pack[idx] = w2s

        w1_w_buf[idx, : w1c.size] = w1c.reshape(-1)
        w1_s_buf[idx, : w1s.size] = w1s.reshape(-1)
        w3_w_buf[idx, : w3c.size] = w3c.reshape(-1)
        w3_s_buf[idx, : w3s.size] = w3s.reshape(-1)

        w2_w576_buf[idx, : w2c.size] = w2c.reshape(-1)
        w2_s576_buf[idx, : w2s.size] = w2s.reshape(-1)

        w2_pad_c = np.zeros((H_DIM, 320), dtype=np.uint8)
        w2_pad_c[:, :288] = w2c
        w2_pad_s = np.full((H_DIM, 20), 127, dtype=np.uint8)
        w2_pad_s[:, :18] = w2s
        w2_w640_buf[idx, : w2_pad_c.size] = w2_pad_c.reshape(-1)
        w2_s640_buf[idx, : w2_pad_s.size] = w2_pad_s.reshape(-1)

        # E1 --mode tp4 math cross-check for this active expert
        rows, slots = np.where(ids_full == int(eid))
        g_e1 = x_deq[rows] @ w1d.T
        u_e1 = x_deq[rows] @ w3d.T
        n_clamped_elems += int(np.sum(g_e1 > SWIGLU_LIMIT))
        n_clamped_elems += int(np.sum((u_e1 > SWIGLU_LIMIT) | (u_e1 < -SWIGLU_LIMIT)))
        gc = np.minimum(g_e1, np.float32(SWIGLU_LIMIT))
        uc = np.clip(u_e1, np.float32(-SWIGLU_LIMIT), np.float32(SWIGLU_LIMIT))
        y_e1 = bf((gc * sigmoid(gc)) * uc * weights[rows, slots, None])
        mid_deq_e1, _, mid_sc_e1 = quant(y_e1, "window")
        assert_no_nan_scales(mid_sc_e1, f"{name}.e1_mid_sc[{eid}]")
        dn_e1 = bf(mid_deq_e1 @ w2d.T)
        np.add.at(e1_partial_f32, rows, dn_e1)

    if spec.get("edge_clamp", False):
        assert n_clamped_elems >= 100, f"{name}: expected >=100 clamped elems, got {n_clamped_elems}"

    # Final zero-0xFF scale assertion over full packed arrays
    assert_no_nan_scales(w1_s_pack, f"{name}.w1_scale")
    assert_no_nan_scales(w3_s_pack, f"{name}.w3_scale")
    assert_no_nan_scales(w2_s_pack, f"{name}.w2_scale_k576")
    assert_no_nan_scales(w2_s640_buf, f"{name}.w2_scale_k640")

    # 6. Run kernel-exact C reference (GU + DN K576 & K640 across all 3 out_modes)
    ref_mid_fp8 = np.full((n_tasks * 16, MID_K_STRIDE), 0xFE, dtype=np.uint8)
    ref_mid_sc = np.full((n_tasks * 16, MID_S_STRIDE), 0xFF, dtype=np.uint8)
    gu_flags = 1 if (flags & MOE_CASE_FLAG_PAD_K640) else 0
    gu_args = Dsv41MoeGuArgs(
        x_fp8=x_fp8.ctypes.data,
        x_scale=x_sc.ctypes.data,
        w1_fp4=w1_w_buf.ctypes.data,
        w1_scale=w1_s_buf.ctypes.data,
        w3_fp4=w3_w_buf.ctypes.data,
        w3_scale=w3_s_buf.ctypes.data,
        task_list=ctypes.addressof(tasks),
        out_mid_fp8=ref_mid_fp8.ctypes.data,
        out_mid_scale=ref_mid_sc.ctypes.data,
        n_tasks=n_tasks,
        H=H_DIM,
        I_local=I_LOCAL,
        mid_k_stride=MID_K_STRIDE,
        mid_s_stride=MID_S_STRIDE,
        exp_w_stride=exp_gu_w_stride,
        exp_s_stride=exp_gu_s_stride,
        flags=gu_flags,
        n_tasks_ptr=0,
    )
    assert lib.dsv41_moe_gu_w4a8_cpu_ref(ctypes.byref(gu_args)) == 0

    # Verify active MID rows have zero 0xFF scales and exact K640 pad bytes/scales
    exact_zero_rows = 0
    for ti in range(n_tasks):
        nt = int(tasks[ti].n_toks)
        r0 = ti * 16
        assert_no_nan_scales(ref_mid_sc[r0 : r0 + nt, :18], f"{name}.ref_mid_sc[t={ti}]")
        for r in range(nt):
            if np.all((ref_mid_fp8[r0 + r, :I_LOCAL] & 0x7F) == 0):
                exact_zero_rows += 1
        if gu_flags:
            assert np.all(ref_mid_fp8[r0 : r0 + nt, I_LOCAL:MID_K_STRIDE] == 0), "pad fp8 != 0"
            assert np.all(ref_mid_sc[r0 : r0 + nt, 18:20] == 127), "pad sc != 127"
        if nt < 16:
            assert np.all(ref_mid_fp8[r0 + nt : r0 + 16] == 0xFE), "inactive MID fp8 overwritten"
            assert np.all(ref_mid_sc[r0 + nt : r0 + 16] == 0xFF), "inactive MID sc overwritten"
    if flags & MOE_CASE_FLAG_EXACT_MID:
        assert exact_zero_rows > 0, f"{name}: MOE_CASE_FLAG_EXACT_MID requires >=1 exact-zero active MID row!"

    ref_pick_f32_576 = np.zeros((M * top_k, H_DIM), dtype=np.float32)
    ref_pick_f32_640 = np.zeros((M * top_k, H_DIM), dtype=np.float32)
    ref_pick_bf16_576 = np.zeros((M * top_k, H_DIM), dtype=np.uint16)
    ref_pick_bf16_640 = np.zeros((M * top_k, H_DIM), dtype=np.uint16)
    ref_atomic_f32_576 = np.zeros((M, H_DIM), dtype=np.float32)
    ref_atomic_f32_640 = np.zeros((M, H_DIM), dtype=np.float32)

    def make_dn_args(is_k640: bool, out_mode: int, out_arr: np.ndarray) -> Dsv41MoeDnArgs:
        return Dsv41MoeDnArgs(
            mid_fp8=ref_mid_fp8.ctypes.data,
            mid_scale=ref_mid_sc.ctypes.data,
            w2_fp4=(w2_w640_buf if is_k640 else w2_w576_buf).ctypes.data,
            w2_scale=(w2_s640_buf if is_k640 else w2_s576_buf).ctypes.data,
            task_list=ctypes.addressof(tasks),
            out_ptr=out_arr.ctypes.data,
            n_tasks=n_tasks,
            H=H_DIM,
            I_local=I_LOCAL,
            mid_k_stride=MID_K_STRIDE,
            mid_s_stride=MID_S_STRIDE,
            exp_w_stride=exp_dn_w640_stride if is_k640 else exp_dn_w576_stride,
            exp_s_stride=exp_dn_s640_stride if is_k640 else exp_dn_s576_stride,
            out_mode=out_mode,
            w2_row_bytes=320 if is_k640 else 288,
            w2_s_row_bytes=20 if is_k640 else 18,
            n_tasks_ptr=0,
        )

    a_f32_576 = make_dn_args(False, 0, ref_pick_f32_576)
    a_f32_640 = make_dn_args(True, 0, ref_pick_f32_640)
    a_bf16_576 = make_dn_args(False, 1, ref_pick_bf16_576)
    a_bf16_640 = make_dn_args(True, 1, ref_pick_bf16_640)
    a_atom_576 = make_dn_args(False, 2, ref_atomic_f32_576)
    a_atom_640 = make_dn_args(True, 2, ref_atomic_f32_640)

    assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(a_f32_576), 0) == 0
    assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(a_f32_640), 1) == 0
    assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(a_bf16_576), 0) == 0
    assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(a_bf16_640), 1) == 0
    assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(a_atom_576), 0) == 0
    assert lib.dsv41_moe_dn_w4a8_cpu_ref(ctypes.byref(a_atom_640), 1) == 0

    # Assert CPU ref K576 == K640 BIT-IDENTICAL across all 3 modes!
    assert np.array_equal(ref_pick_f32_576.view(np.uint32), ref_pick_f32_640.view(np.uint32)), (
        f"{name}: CPU ref F32 K576 != K640!"
    )
    assert np.array_equal(ref_pick_bf16_576, ref_pick_bf16_640), f"{name}: CPU ref BF16 K576 != K640!"
    assert np.array_equal(ref_atomic_f32_576.view(np.uint32), ref_atomic_f32_640.view(np.uint32)), (
        f"{name}: CPU ref ATOMIC K576 != K640!"
    )
    assert np.all(np.isfinite(ref_pick_f32_576))
    assert np.all(np.isfinite(ref_atomic_f32_576))

    # Cross-check C reference reduced BF16 partial against E1 NumPy math
    c_red_bf16 = np.zeros((M, H_DIM), dtype=np.float32)
    lib.dsv41_moe_reduce_picks_cpu(ref_pick_bf16_576.ctypes.data, 1, M, top_k, H_DIM, c_red_bf16.ctypes.data)
    e1_rel_l2 = float(np.linalg.norm(c_red_bf16 - e1_partial_f32) / max(float(np.linalg.norm(e1_partial_f32)), 1e-12))
    assert e1_rel_l2 <= 2e-2, f"{name}: C ref vs E1 math rel_l2={e1_rel_l2:.3e} > 2e-2!"

    # 7. Write binary fixture file (128-byte header + tightly packed sections)
    name_bytes = name.encode("ascii")[:31]
    name_padded = name_bytes + b"\x00" * (32 - len(name_bytes))
    hdr = struct.pack(
        "<8s12IfI32s8I",
        MOE_CASE_MAGIC,
        MOE_CASE_VERSION,
        flags,
        M,
        top_k,
        H_DIM,
        I_LOCAL,
        E_full,
        n_active_e,
        n_tasks,
        MID_K_STRIDE,
        MID_S_STRIDE,
        seed,
        float(SWIGLU_LIMIT),
        n_clamped_elems,
        name_padded,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(hdr) == 128

    out_path = outdir / f"{name}.bin"
    with out_path.open("wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(active_ids, dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(ids_full, dtype="<i4").tobytes())
        f.write(np.ascontiguousarray(ids_compact, dtype="<i4").tobytes())
        f.write(np.ascontiguousarray(weights, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(x_fp8, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(x_sc, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(w1_c_pack, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(w1_s_pack, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(w3_c_pack, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(w3_s_pack, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(w2_c_pack, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(w2_s_pack, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(ref_mid_fp8, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(ref_mid_sc, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(ref_pick_f32_576, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(ref_pick_bf16_576, dtype="<u2").tobytes())
        f.write(np.ascontiguousarray(ref_atomic_f32_576, dtype="<f4").tobytes())

    dt = time.perf_counter() - t0
    sz_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "name": name,
        "path": str(out_path),
        "M": M,
        "top_k": top_k,
        "E_full": E_full,
        "n_active_e": n_active_e,
        "n_tasks": n_tasks,
        "clamped": n_clamped_elems,
        "e1_rel_l2": e1_rel_l2,
        "sz_mb": sz_mb,
        "sec": dt,
    }


CASE_SPECS = [
    {
        "name": "tp4_m6_main",
        "layer": 0,
        "M": 6,
        "top_k": 6,
        "E_full": 384,
        "seed": 101,
        "routing": "e1_natural",
        "flags": MOE_CASE_FLAG_SPARSE_E | MOE_CASE_FLAG_ALL_DN_MODES | MOE_CASE_FLAG_PAD_K640,
    },
    {
        "name": "tp4_m12_main",
        "layer": 0,
        "M": 12,
        "top_k": 6,
        "E_full": 384,
        "seed": 102,
        "routing": "e1_natural",
        "flags": MOE_CASE_FLAG_ALL_DN_MODES | MOE_CASE_FLAG_PAD_K640,
    },
    {
        "name": "tp4_m48_main",
        "layer": 0,
        "M": 48,
        "top_k": 6,
        "E_full": 384,
        "seed": 103,
        "routing": "e1_clustered_48",
        "flags": MOE_CASE_FLAG_ALL_DN_MODES | MOE_CASE_FLAG_PAD_K640,
    },
    {
        "name": "tp4_m96_main",
        "layer": 0,
        "M": 96,
        "top_k": 6,
        "E_full": 384,
        "seed": 104,
        "routing": "stress_m96",
        "flags": MOE_CASE_FLAG_ALL_DN_MODES | MOE_CASE_FLAG_PAD_K640,
    },
    {
        "name": "dspark_m5",
        "layer": 40,
        "M": 5,
        "top_k": 3,
        "E_full": 128,
        "seed": 105,
        "routing": "e1_natural",
        "flags": MOE_CASE_FLAG_ALL_DN_MODES | MOE_CASE_FLAG_PAD_K640,
    },
    {
        "name": "edge_clamp_empty",
        "layer": 0,
        "M": 6,
        "top_k": 6,
        "E_full": 384,
        "seed": 106,
        "routing": "edge_clamp",
        "edge_clamp": True,
        "scale_boost": 2,
        "flags": MOE_CASE_FLAG_ALL_DN_MODES | MOE_CASE_FLAG_EXACT_MID | MOE_CASE_FLAG_PAD_K640,
    },
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, required=True, help="Path to libdsv41_moe.so")
    ap.add_argument("--outdir", type=Path, required=True, help="Output directory for .bin fixtures")
    ap.add_argument("--cases", nargs="*", default=None, help="Optional subset of case names to generate")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    lib = load_lib(args.lib)

    selected = CASE_SPECS
    if args.cases:
        want = set(args.cases)
        selected = [s for s in CASE_SPECS if s["name"] in want]
        if len(selected) != len(want):
            known = {s["name"] for s in CASE_SPECS}
            raise SystemExit(f"Unknown case(s): {sorted(want - known)}")

    total_mb = 0.0
    for spec in selected:
        info = generate_case(lib, args.outdir, spec)
        total_mb += info["sz_mb"]
        print(
            f"[GEN] {info['name']:18s} M={info['M']:2d} k={info['top_k']} E={info['E_full']:3d} "
            f"act_e={info['n_active_e']:2d} tasks={info['n_tasks']:2d} "
            f"clamped={info['clamped']:5d} e1_rel={info['e1_rel_l2']:.2e} "
            f"size={info['sz_mb']:6.1f} MB ({info['sec']:.1f}s)"
        )

    print(
        f"[OK] Generated {len(selected)} MoE GPU fixtures ({total_mb:.1f} MB total) in {args.outdir} (zero 0xFF scales)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
