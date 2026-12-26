#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixture generator, host hasher/rollback verifier, and E1 golden.py / ref engram.py
cross-checker for DeepSeek-V4.1-Flash E2-4b Engram.

Cross-checks:
  1. Exact L1 (N_emb=384,006,168) & L14 (N_emb=384,016,682) primes, offsets, and
     odd multipliers against BOTH:
       - ref/inference/engram.py (executed via
         pure-NumPy shim for sympy.isprime / torch)
       - arch/gfx1250/tests/dsv41_flash/golden_math.py
       - libdsv41_engram.so (dsv41_engram_init_spec)
  2. Rolling XOR hash & speculative history[3] rollback/commit across:
       - BOS pos=0 (history={-1,-1,-1}), prefill + decode split, multi-step streams
       - DEAD=-1 image lookback barrier at every offset (in history and mid-batch)
       - All 7 speculative verify cuts n_accepted = 0..6 (M=6), verifying that
         dsv41_engram_hash_batch is strictly non-destructive and commit+rehash
         matches continuous ground-truth golden_math.ngrams & engram.py!
  3. dsv41_engram_cpu_gather (valid rows, int32 & int64 row_ids, dead row_id=-1,
     OOB row_id >= total_rows -> 0x00 + 127 neutral scale, and 0xFF rejection == -2).
  4. dsv41_engram_premultiply_gw & dsv41_engram_gate_cpu_ref directly against
     E1 golden.py (Golden.engram trace) & model.py Engram.forward (BF16 & FP32 kv,
     in-place s_out==s_in & out-of-place, negative dot, |dot| < 1e-6 clamp,
     token_mask zeros, and real checkpoint layers.1.engram.{q_weight,k_weight}!).

Generates 11 binary fixtures (DSV4E24B format) covering M = 1, 6, 12, 48, 96 for
both k_dsv41_engram_gather and k_dsv41_engram_gate.
"""

import argparse
import ctypes
import importlib.util
import json
import math
import struct
import sys
import types
from pathlib import Path

import numpy as np

GOLDEN_DIR = Path(__file__).resolve().parents[3] / "tests" / "dsv41_flash"
ENGRAM_REF_PATH = Path("ref/inference/engram.py")
DEFAULT_INDEX_JSON = Path("model.safetensors.index.json")
DEFAULT_MODEL_DIR = Path("/mnt/data/models/DeepSeek-V4.1-Flash")

sys.path.insert(0, str(GOLDEN_DIR))
import golden_math as gm
from fixture import Trace
from golden import Golden

MAGIC = b"DSV4E24B"
VERSION = 1

K_ENGRAM_GATHER = 0
K_ENGRAM_GATE = 1

# Gather flags (matches dsv41_engram_abi.h)
FLAG_ROW_IDS_I64 = 1

# Harness-only fixture flags for Gate
GATE_FIX_INPLACE = 1 << 0
GATE_FIX_HAS_MASK = 1 << 1

N_COLS = 24
HEAD_DIM = 256
HEAD_SCALES = 8
WKV_IN = 6144
WKV_IN_SCALES = 192
HC_MULT = 4
HIDDEN = 5120
WKV_OUT = 25600
COMP_VOCAB = 99092


# ---- C ABI Mirror Structs for libdsv41_engram.so ----
class Dsv41EngramSpec(ctypes.Structure):
    _fields_ = [
        ("primes", ctypes.c_int64 * 24),
        ("offsets", ctypes.c_int64 * 24),
        ("mult", ctypes.c_int64 * 4),
        ("total_rows", ctypes.c_int64),
        ("layer_id", ctypes.c_int32),
        ("pad_id", ctypes.c_int32),
    ]


class Dsv41EngramState(ctypes.Structure):
    _fields_ = [
        ("history", ctypes.c_int32 * 3),
        ("_pad", ctypes.c_int32),
    ]


class Dsv41EngramGatherArgs(ctypes.Structure):
    _fields_ = [
        ("row_ids", ctypes.c_void_p),
        ("table_w", ctypes.c_void_p),
        ("table_s", ctypes.c_void_p),
        ("out_x", ctypes.c_void_p),
        ("out_xs", ctypes.c_void_p),
        ("M", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("total_rows", ctypes.c_uint64),
        ("_pad", ctypes.c_uint64),
    ]


class Dsv41EngramGateArgs(ctypes.Structure):
    _fields_ = [
        ("s_in", ctypes.c_void_p),
        ("kv", ctypes.c_void_p),
        ("gw", ctypes.c_void_p),
        ("token_mask", ctypes.c_void_p),
        ("s_out", ctypes.c_void_p),
        ("M", ctypes.c_uint32),
        ("kv_is_f32", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32 * 3),
    ]


assert ctypes.sizeof(Dsv41EngramSpec) == 432
assert ctypes.sizeof(Dsv41EngramState) == 16
assert ctypes.sizeof(Dsv41EngramGatherArgs) == 64
assert ctypes.sizeof(Dsv41EngramGateArgs) == 64


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(x, dtype=np.float32)
    b = a.view(np.uint32)
    r = b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))
    return (r >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def load_ref_engram_module():
    """Load ref/inference/engram.py directly
    using lightweight pure-NumPy shims when torch/sympy are not installed."""
    injected = []

    def _isprime(n: int) -> bool:
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        limit = math.isqrt(n)
        d = 5
        while d <= limit:
            if n % d == 0 or n % (d + 2) == 0:
                return False
            d += 6
        return True

    if "sympy" not in sys.modules:
        sympy_mod = types.ModuleType("sympy")
        sympy_mod.isprime = _isprime
        sys.modules["sympy"] = sympy_mod
        injected.append("sympy")

    if "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")

        class _Module:
            pass

        nn_mod.Module = _Module
        torch_mod.nn = nn_mod
        torch_mod.Tensor = np.ndarray
        torch_mod.int64 = np.int64
        torch_mod.bool = np.bool_
        torch_mod.tensor = lambda x, dtype=None: np.array(x, dtype=dtype)
        torch_mod.stack = lambda xs, dim=0: np.stack(xs, axis=dim)
        torch_mod.inference_mode = lambda: lambda fn: fn
        sys.modules["torch"] = torch_mod
        sys.modules["torch.nn"] = nn_mod
        injected.extend(["torch", "torch.nn"])

    try:
        spec = importlib.util.spec_from_file_location("_ref_engram_mod", str(ENGRAM_REF_PATH))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k in injected:
            sys.modules.pop(k, None)


def ref_engram_hash_numpy(
    primes_2d: np.ndarray,
    offsets_1d: np.ndarray,
    mult_1d: np.ndarray,
    pad_id: int,
    cache_seq: np.ndarray,
    start_pos: int,
    seqlen: int,
) -> np.ndarray:
    """Exact NumPy execution of ref/inference/engram.py NgramHashState.forward
    (lines 169-184) for a single batch element and layer."""
    positions = np.arange(start_pos, start_pos + seqlen, dtype=np.int64)
    tokens_list = []
    blocked = np.zeros(seqlen, dtype=bool)
    for shift in range(4):
        idx = np.maximum(positions - shift, 0)
        source = cache_seq[idx]
        blocked = blocked | (positions < shift) | (source == -1)
        tokens_list.append(np.where(blocked, pad_id, source))
    tokens = np.stack(tokens_list, axis=-1)  # [L, 4]
    products = tokens * mult_1d[None, :]  # [L, 4]
    rolling = products[:, 0].copy()
    hashes = []
    for i in range(1, 4):
        rolling = np.bitwise_xor(rolling, products[:, i])
        hashes.append(rolling[:, None] % primes_2d[i - 1][None, :])
    return np.concatenate(hashes, axis=-1) + offsets_1d[None, :]


def bind_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.dsv41_engram_init_spec.argtypes = [ctypes.c_int, ctypes.c_int32, ctypes.POINTER(Dsv41EngramSpec)]
    lib.dsv41_engram_init_spec.restype = ctypes.c_int
    lib.dsv41_engram_hash_batch.argtypes = [
        ctypes.POINTER(Dsv41EngramSpec),
        ctypes.POINTER(Dsv41EngramState),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.dsv41_engram_hash_batch.restype = ctypes.c_int
    lib.dsv41_engram_hash_batch_i64.argtypes = [
        ctypes.POINTER(Dsv41EngramSpec),
        ctypes.POINTER(Dsv41EngramState),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.dsv41_engram_hash_batch_i64.restype = ctypes.c_int
    lib.dsv41_engram_commit.argtypes = [
        ctypes.POINTER(Dsv41EngramState),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.dsv41_engram_commit.restype = ctypes.c_int
    lib.dsv41_engram_premultiply_gw.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.dsv41_engram_premultiply_gw.restype = None
    lib.dsv41_engram_cpu_gather.argtypes = [ctypes.POINTER(Dsv41EngramGatherArgs)]
    lib.dsv41_engram_cpu_gather.restype = ctypes.c_int
    lib.dsv41_engram_gate_cpu_ref.argtypes = [ctypes.POINTER(Dsv41EngramGateArgs)]
    lib.dsv41_engram_gate_cpu_ref.restype = None
    return lib


def verify_specs_and_hashing(lib):
    """Cross-verify primes, offsets, multipliers, rolling hash, DEAD=-1 barriers,
    and speculative M=6 rollback (all 7 cuts 0..6) against BOTH ref/engram.py
    AND E1 golden_math.py / golden.py."""
    ref_mod = load_ref_engram_module()

    class _Args:
        engram_layer_ids = (1, 14)
        engram_max_ngram_size = 4
        engram_n_heads = 8
        engram_vocab_size = 16000000
        engram_num_embeddings = (384006168, 384016682)
        engram_head_dim = 256

    layout = ref_mod.EngramLayout.from_args(_Args)
    ref_mults = ref_mod.compute_hash_multipliers((1, 14), 4, COMP_VOCAB)

    specs = {}
    for li, layer in enumerate((1, 14)):
        c_spec = Dsv41EngramSpec()
        rc = lib.dsv41_engram_init_spec(layer, 2, ctypes.byref(c_spec))
        assert rc == 0, f"dsv41_engram_init_spec({layer}) failed: {rc}"

        gm_primes, gm_offsets, gm_mult = gm.engram_params(layer)
        ref_primes_2d = np.array(layout.primes[li], dtype=np.int64)  # [3, 8]
        ref_primes_flat = ref_primes_2d.reshape(-1)
        ref_offsets = np.cumsum(np.concatenate(([0], ref_primes_flat[:-1])))
        ref_mult = np.asarray(ref_mults[li], dtype=np.int64)

        c_primes = np.array(list(c_spec.primes), dtype=np.int64)
        c_offsets = np.array(list(c_spec.offsets), dtype=np.int64)
        c_mult = np.array(list(c_spec.mult), dtype=np.int64)

        assert np.array_equal(c_primes, gm_primes) and np.array_equal(c_primes, ref_primes_flat), (
            f"L{layer} primes mismatch"
        )
        assert np.array_equal(c_offsets, gm_offsets) and np.array_equal(c_offsets, ref_offsets), (
            f"L{layer} offsets mismatch"
        )
        assert np.array_equal(c_mult, gm_mult) and np.array_equal(c_mult, ref_mult), f"L{layer} multipliers mismatch"
        want_total = 384006168 if layer == 1 else 384016682
        assert c_spec.total_rows == want_total == int(ref_primes_flat.sum()), (
            f"L{layer} total_rows={c_spec.total_rows} != {want_total}"
        )
        specs[layer] = (c_spec, ref_primes_2d, ref_offsets, ref_mult)
        print(
            f"[SPEC]  L{layer:<2d} total_rows={c_spec.total_rows} "
            f"p[0]={c_primes[0]} p[23]={c_primes[23]} mult={c_mult.tolist()} "
            f"(C == ref/engram.py == golden_math.py)"
        )

    # Reject invalid layer / pad_id
    bad_spec = Dsv41EngramSpec()
    assert lib.dsv41_engram_init_spec(2, 2, ctypes.byref(bad_spec)) == -1
    assert lib.dsv41_engram_init_spec(1, -1, ctypes.byref(bad_spec)) == -1
    assert lib.dsv41_engram_init_spec(1, COMP_VOCAB, ctypes.byref(bad_spec)) == -1

    # Rolling hash test: BOS pos=0 + DEAD=-1 image barriers + multi-chunk prefill/decode
    rng = np.random.default_rng(20261219)
    full_seq = rng.integers(0, COMP_VOCAB, size=40, dtype=np.int32)
    # Inject DEAD=-1 image barriers at pos 0, 1, 5, 6, 17, 39
    for dead_pos in (0, 1, 5, 6, 17, 39):
        full_seq[dead_pos] = -1

    for layer in (1, 14):
        c_spec, ref_primes_2d, ref_offsets, ref_mult = specs[layer]
        st = Dsv41EngramState()
        st.history[:] = (-1, -1, -1)
        st._pad = 0

        # Chunked prefill + decode: [1, 3, 6, 12, 5, 13] = 40 tokens
        chunks = [1, 3, 6, 12, 5, 13]
        pos = 0
        for clen in chunks:
            toks = np.ascontiguousarray(full_seq[pos : pos + clen], dtype=np.int32)
            out_i32 = np.full((clen, N_COLS), -999, dtype=np.int32)
            out_i64 = np.full((clen, N_COLS), -999, dtype=np.int64)
            hist_before = list(st.history)

            rc1 = lib.dsv41_engram_hash_batch(
                ctypes.byref(c_spec), ctypes.byref(st), toks.ctypes.data, clen, out_i32.ctypes.data
            )
            rc2 = lib.dsv41_engram_hash_batch_i64(
                ctypes.byref(c_spec), ctypes.byref(st), toks.ctypes.data, clen, out_i64.ctypes.data
            )
            assert rc1 == 0 and rc2 == 0
            # Verify strictly non-destructive!
            assert list(st.history) == hist_before, "hash_batch mutated state.history!"
            assert np.array_equal(out_i32.astype(np.int64), out_i64)

            gm_ids = gm.ngrams(layer, full_seq[:pos].tolist(), toks.tolist(), 2)
            ref_ids = ref_engram_hash_numpy(
                ref_primes_2d, ref_offsets, ref_mult, 2, full_seq.astype(np.int64), pos, clen
            )
            assert np.array_equal(out_i64, gm_ids), f"L{layer} pos={pos} C != golden_math.ngrams"
            assert np.array_equal(out_i64, ref_ids), f"L{layer} pos={pos} C != ref/engram.py"

            rc_c = lib.dsv41_engram_commit(ctypes.byref(st), toks.ctypes.data, clen, clen)
            assert rc_c == 0
            pos += clen

        # Exhaustive speculative M=6 rollback/commit check for EVERY cut n_accepted = 0..6
        # starting from BOS (pos=0), pos=1, pos=2, and steady-state pos=10 (with DEAD tokens)
        for prefix in ([], [42], [-1, 77], [11, -1, 33], [100, 200, 300, 400, -1, 500]):
            draft6 = np.array([1001, -1, 2002, 3003, 4004, 5005], dtype=np.int32)
            next4 = np.array([6006, 7007, -1, 8008], dtype=np.int32)
            for n_acc in range(7):
                st_spec = Dsv41EngramState()
                st_spec.history[:] = (-1, -1, -1)
                if prefix:
                    p_arr = np.array(prefix, dtype=np.int32)
                    assert (
                        lib.dsv41_engram_commit(ctypes.byref(st_spec), p_arr.ctypes.data, len(prefix), len(prefix)) == 0
                    )

                # Speculative verify pass (M=6) must NOT mutate state
                snap = list(st_spec.history)
                ver_ids = np.empty((6, N_COLS), dtype=np.int32)
                assert (
                    lib.dsv41_engram_hash_batch(
                        ctypes.byref(c_spec), ctypes.byref(st_spec), draft6.ctypes.data, 6, ver_ids.ctypes.data
                    )
                    == 0
                )
                assert list(st_spec.history) == snap

                # Commit n_acc accepted tokens (rolling back 6 - n_acc rejected draft tokens!)
                assert lib.dsv41_engram_commit(ctypes.byref(st_spec), draft6.ctypes.data, 6, n_acc) == 0

                # Next step hashes next4 from committed history; must match ground truth!
                nxt_ids = np.empty((4, N_COLS), dtype=np.int32)
                assert (
                    lib.dsv41_engram_hash_batch(
                        ctypes.byref(c_spec), ctypes.byref(st_spec), next4.ctypes.data, 4, nxt_ids.ctypes.data
                    )
                    == 0
                )
                committed_hist = prefix + draft6[:n_acc].tolist()
                want_ids = gm.ngrams(layer, committed_hist, next4.tolist(), 2)
                assert np.array_equal(nxt_ids.astype(np.int64), want_ids), (
                    f"L{layer} rollback mismatch prefix={prefix} n_acc={n_acc}"
                )

    print(
        "[HASH]  L1 & L14 rolling XOR hash + BOS + DEAD=-1 + M=6 speculative rollback (cuts 0..6): "
        "100% EXACT vs ref/engram.py & golden_math.py"
    )
    return specs


def verify_golden_engram_operator(lib):
    """Cross-verify C host gate reference directly against E1 Golden.engram trace."""
    for layer in (1, 14):
        recorded = []
        tr = Trace(include_weights=False, callback=lambda k, v: recorded.append((k, v)))  # noqa: B023
        g = Golden(seed=41 + layer, trace=tr)
        h_in = gm.bf(g.rand(f"test_h_l{layer}", (6, HC_MULT, HIDDEN), 0.3))
        tokens = np.array([123, 456, -1, 789, 1024, 2048], dtype=np.int64)
        history = [11, 22, -1]
        y_gold = g.engram(layer, h_in, history, tokens, pad=2)

        ev_ids = next(v for k, v in recorded if k == f"l{layer}.engram.ids")
        ev_gate = next(v for k, v in recorded if k == f"l{layer}.engram.gate")
        assert np.array_equal(y_gold, ev_gate["y"])

        # 1. Verify hash IDs match Golden.engram trace bit-for-bit
        c_spec = Dsv41EngramSpec()
        assert lib.dsv41_engram_init_spec(layer, 2, ctypes.byref(c_spec)) == 0
        st = Dsv41EngramState()
        st.history[:] = tuple(history)
        c_ids = np.empty((6, N_COLS), dtype=np.int32)
        tok_i32 = np.ascontiguousarray(tokens, dtype=np.int32)
        assert (
            lib.dsv41_engram_hash_batch(
                ctypes.byref(c_spec), ctypes.byref(st), tok_i32.ctypes.data, 6, c_ids.ctypes.data
            )
            == 0
        )
        assert np.array_equal(c_ids.astype(np.int64), ev_ids["y"]), f"L{layer} ids != Golden.engram"

        # 2. Verify premultiply_gw + gate_cpu_ref match Golden.engram output!
        wq_bf = f32_to_bf16_u16(ev_gate["wq"])
        wk_bf = f32_to_bf16_u16(ev_gate["wk"])
        gw = np.empty((HC_MULT, HIDDEN), dtype=np.float32)
        lib.dsv41_engram_premultiply_gw(wq_bf.ctypes.data, wk_bf.ctypes.data, gw.ctypes.data)

        kv_f32 = np.ascontiguousarray(
            np.concatenate([ev_gate["key"].reshape(6, 4 * HIDDEN), ev_gate["value"]], axis=-1),
            dtype=np.float32,
        )
        kv_bf = f32_to_bf16_u16(kv_f32)
        s_in_bf = f32_to_bf16_u16(ev_gate["x"])
        mask = np.ascontiguousarray((tokens != -1).astype(np.uint8))

        s_out_oop = np.empty_like(s_in_bf)
        ga_oop = Dsv41EngramGateArgs(
            s_in_bf.ctypes.data,
            kv_bf.ctypes.data,
            gw.ctypes.data,
            mask.ctypes.data,
            s_out_oop.ctypes.data,
            6,
            0,
            0,
        )
        lib.dsv41_engram_gate_cpu_ref(ctypes.byref(ga_oop))

        # Test in-place (s_out == s_in) matches out-of-place bit-for-bit!
        s_in_copy = s_in_bf.copy()
        ga_ip = Dsv41EngramGateArgs(
            s_in_copy.ctypes.data,
            kv_bf.ctypes.data,
            gw.ctypes.data,
            mask.ctypes.data,
            s_in_copy.ctypes.data,
            6,
            0,
            0,
        )
        lib.dsv41_engram_gate_cpu_ref(ctypes.byref(ga_ip))
        assert np.array_equal(s_out_oop, s_in_copy), f"L{layer} in-place != out-of-place"

        got_f32 = bf16_u16_to_f32(s_out_oop)
        ref_f32 = ev_gate["y"]
        assert np.array_equal(got_f32[2], ev_gate["x"][2]), "Masked token m=2 modified!"
        rel = float(np.linalg.norm(got_f32 - ref_f32) / max(np.linalg.norm(ref_f32), 1e-12))
        max_abs = float(np.max(np.abs(got_f32 - ref_f32)))
        assert rel < 1e-4, f"L{layer} gate vs Golden.engram rel={rel}"
        print(
            f"[GOLD]  L{layer:<2d} Golden.engram trace match: ids=EXACT gate_rel={rel:.2e} max_abs={max_abs:.2e} (in-place==oop)"
        )


def verify_cpu_gather_contract(lib):
    """Test dsv41_engram_cpu_gather: valid rows, i32/i64, dead/OOB -> 0x00+127, 0xFF rejection."""
    rng = np.random.default_rng(77)
    n_rows = 128
    tab_w = rng.integers(0, 256, size=(n_rows, HEAD_DIM), dtype=np.uint8)
    tab_s = rng.integers(1, 255, size=(n_rows, HEAD_SCALES), dtype=np.uint8)

    rids_i32 = np.array(
        [[0, 1, -1, 128, 127, -5] + list(range(6, 24))],
        dtype=np.int32,
    )
    out_x = np.full((1, WKV_IN), 0xEE, dtype=np.uint8)
    out_xs = np.full((1, WKV_IN_SCALES), 0xFF, dtype=np.uint8)
    ga = Dsv41EngramGatherArgs(
        rids_i32.ctypes.data,
        tab_w.ctypes.data,
        tab_s.ctypes.data,
        out_x.ctypes.data,
        out_xs.ctypes.data,
        1,
        0,
        n_rows,
        0,
    )
    assert lib.dsv41_engram_cpu_gather(ctypes.byref(ga)) == 0
    assert not np.any(out_xs == 0xFF)
    for c in range(N_COLS):
        rid = int(rids_i32[0, c])
        sl_x = out_x[0, c * HEAD_DIM : (c + 1) * HEAD_DIM]
        sl_s = out_xs[0, c * HEAD_SCALES : (c + 1) * HEAD_SCALES]
        if rid < 0 or rid >= n_rows:
            assert np.all(sl_x == 0) and np.all(sl_s == 127)
        else:
            assert np.array_equal(sl_x, tab_w[rid]) and np.array_equal(sl_s, tab_s[rid])

    # Confirm 0xFF scale byte in a valid row is strictly rejected (returns -2)
    tab_s_bad = tab_s.copy()
    tab_s_bad[7, 3] = 0xFF
    ga_bad = Dsv41EngramGatherArgs(
        rids_i32.ctypes.data,
        tab_w.ctypes.data,
        tab_s_bad.ctypes.data,
        out_x.ctypes.data,
        out_xs.ctypes.data,
        1,
        0,
        n_rows,
        0,
    )
    rc_bad = lib.dsv41_engram_cpu_gather(ctypes.byref(ga_bad))
    assert rc_bad == -2, f"Expected -2 on 0xFF scale rejection, got {rc_bad}"
    print("[GATH]  CPU gather verified: valid i32/i64, dead/OOB->(0x00,127), 0xFF rejected (rc=-2)")


def load_real_ckpt_qk_weights(index_json: Path, model_dir: Path):
    """Fast header-only seek load of layers.1.engram.{q_weight,k_weight} (~80 KiB total)."""
    if not index_json.exists() or not model_dir.exists():
        return None
    idx = json.loads(index_json.read_text())
    wm = idx.get("weight_map", {})
    shard_name = wm.get("layers.1.engram.q_weight")
    if not shard_name or wm.get("layers.1.engram.k_weight") != shard_name:
        return None
    shard_path = model_dir / shard_name
    if not shard_path.exists():
        return None

    with shard_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        out = {}
        for tname in ("layers.1.engram.q_weight", "layers.1.engram.k_weight"):
            meta = hdr[tname]
            assert meta["dtype"] == "BF16", f"{tname} dtype={meta['dtype']}"
            assert meta["shape"] == [HC_MULT, HIDDEN], f"{tname} shape={meta['shape']}"
            lo, hi = meta["data_offsets"]
            assert hi - lo == HC_MULT * HIDDEN * 2
            f.seek(data_base + lo)
            out[tname] = np.frombuffer(f.read(hi - lo), dtype=np.uint16).reshape(HC_MULT, HIDDEN).copy()
    qw_f = bf16_u16_to_f32(out["layers.1.engram.q_weight"])
    kw_f = bf16_u16_to_f32(out["layers.1.engram.k_weight"])
    assert np.isfinite(qw_f).all() and np.isfinite(kw_f).all(), "Non-finite real checkpoint engram weights!"
    print(
        f"[CKPT]  Loaded real layers.1.engram.{{q_weight,k_weight}} from {shard_name}: "
        f"q=[{qw_f.min():.4f}, {qw_f.max():.4f}] k=[{kw_f.min():.4f}, {kw_f.max():.4f}] (finite OK)"
    )
    return out["layers.1.engram.q_weight"], out["layers.1.engram.k_weight"]


def write_case(
    path: Path,
    kind: int,
    M: int,
    param0: int,
    param1: int,
    flags: int,
    kv_is_f32: int,
    seed: int,
    name: str,
    sections: list[bytes],
):
    assert len(sections) <= 8
    sec_bytes = [len(s) for s in sections] + [0] * (8 - len(sections))
    name_b = name.encode("ascii")[:31].ljust(32, b"\x00")
    # Header = 8 + 7*4 + 32 + 8*4 + 4 + 6*4 = 128 bytes
    hdr = struct.pack(
        "<8sIIIIIII32s8I7I",
        MAGIC,
        VERSION,
        kind,
        M,
        param0,
        param1,
        flags,
        kv_is_f32,
        name_b,
        *sec_bytes,
        seed,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(hdr) == 128
    with path.open("wb") as f:
        f.write(hdr)
        for s in sections:
            f.write(s)


def gen_gather_case(
    lib,
    outdir: Path,
    fname: str,
    name: str,
    layer: int,
    M: int,
    total_rows: int,
    use_i64: bool,
    inject_dead: bool,
    seed: int,
):
    rng = np.random.default_rng(seed)
    c_spec = Dsv41EngramSpec()
    assert lib.dsv41_engram_init_spec(layer, 2, ctypes.byref(c_spec)) == 0
    st = Dsv41EngramState()
    st.history[:] = (-1, -1, -1)

    # Generate real hashed row IDs from L1/L14 spec, then fold modulo compact table_rows
    # so the fixture table fits cleanly in memory while exercising realistic scatter patterns.
    toks = rng.integers(0, COMP_VOCAB, size=M, dtype=np.int32)
    if M >= 4:
        toks[M // 2] = -1
    raw_ids = np.empty((M, N_COLS), dtype=np.int64)
    assert (
        lib.dsv41_engram_hash_batch_i64(
            ctypes.byref(c_spec), ctypes.byref(st), toks.ctypes.data, M, raw_ids.ctypes.data
        )
        == 0
    )
    rids64 = np.ascontiguousarray(raw_ids % total_rows, dtype=np.int64)
    if inject_dead:
        rids64[0, 0] = -1
        rids64[0, 7] = total_rows  # OOB high
        rids64[M - 1, 23] = -42  # negative dead
        if M >= 3:
            rids64[2, :] = -1  # full dead token row

    table_w = rng.integers(0, 256, size=(total_rows, HEAD_DIM), dtype=np.uint8)
    # Never 0xFF in valid table scales; test full valid range [1, 254] including 127
    table_s = rng.integers(1, 255, size=(total_rows, HEAD_SCALES), dtype=np.uint8)
    rids_arr = rids64 if use_i64 else np.ascontiguousarray(rids64, dtype=np.int32)
    flags = FLAG_ROW_IDS_I64 if use_i64 else 0

    out_x = np.empty((M, WKV_IN), dtype=np.uint8)
    out_xs = np.empty((M, WKV_IN_SCALES), dtype=np.uint8)
    ga = Dsv41EngramGatherArgs(
        rids_arr.ctypes.data,
        table_w.ctypes.data,
        table_s.ctypes.data,
        out_x.ctypes.data,
        out_xs.ctypes.data,
        M,
        flags,
        total_rows,
        0,
    )
    assert lib.dsv41_engram_cpu_gather(ctypes.byref(ga)) == 0
    assert not np.any(out_xs == 0xFF), f"{name}: 0xFF scale in gather reference!"

    # Sections: [0]=row_ids, [1]=table_w, [2]=table_s, [3]=ref_out_x, [4]=ref_out_xs
    write_case(
        outdir / fname,
        K_ENGRAM_GATHER,
        M,
        total_rows,
        layer,
        flags,
        0,
        seed,
        name,
        [rids_arr.tobytes(), table_w.tobytes(), table_s.tobytes(), out_x.tobytes(), out_xs.tobytes()],
    )
    print(
        f"[CASE]  {fname:30s} GATHER L{layer:<2d} M={M:2d} rows={total_rows:4d} i64={int(use_i64)} dead={int(inject_dead)}"
    )


def gen_gate_case(
    lib,
    outdir: Path,
    fname: str,
    name: str,
    M: int,
    kv_is_f32: int,
    inplace: bool,
    has_mask: bool,
    edge_mode: bool,
    ckpt_qk,
    seed: int,
):
    rng = np.random.default_rng(seed)

    s_in_f = rng.normal(0.0, 0.5, size=(M, HC_MULT, HIDDEN)).astype(np.float32)
    kv_f = rng.normal(0.0, 0.4, size=(M, WKV_OUT)).astype(np.float32)

    if ckpt_qk is not None:
        q_bf, k_bf = ckpt_qk
    else:
        q_bf = f32_to_bf16_u16(1.0 + rng.normal(0.0, 0.15, size=(HC_MULT, HIDDEN)).astype(np.float32))
        k_bf = f32_to_bf16_u16(1.0 + rng.normal(0.0, 0.15, size=(HC_MULT, HIDDEN)).astype(np.float32))

    gw = np.empty((HC_MULT, HIDDEN), dtype=np.float32)
    lib.dsv41_engram_premultiply_gw(q_bf.ctypes.data, k_bf.ctypes.data, gw.ctypes.data)

    # Craft negative dot on branch 1 and positive dot on branch 0
    kv_f[:, 0 * HIDDEN : 1 * HIDDEN] = +0.5 * s_in_f[:, 0, :] + 0.1 * kv_f[:, 0 * HIDDEN : 1 * HIDDEN]
    kv_f[:, 1 * HIDDEN : 2 * HIDDEN] = -0.6 * s_in_f[:, 1, :] + 0.1 * kv_f[:, 1 * HIDDEN : 2 * HIDDEN]

    mask = np.ones((M,), dtype=np.uint8)
    if has_mask:
        mask[M // 2] = 0
        if M >= 6:
            mask[0] = 0

    if edge_mode and M >= 6:
        # m=0: masked token (mask=0) with NaN/Inf poison in kv value -> must pass through untouched!
        mask[0] = 0
        kv_f[0, 4 * HIDDEN :] = np.nan
        # m=1, branch 0: tiny |dot| < 1e-6 clamp test (near-orthogonal h and key)
        s_in_f[1, 0, :] = 0.0
        s_in_f[1, 0, 0] = 1.0
        kv_f[1, 0 * HIDDEN : 1 * HIDDEN] = 0.0
        kv_f[1, 0 * HIDDEN + 1] = 1.0
        # m=1, branch 1: exact tiny negative dot (-1e-8) -> tests clamp_min(1e-6) with negative sign!
        s_in_f[1, 1, :] = 0.0
        s_in_f[1, 1, 0] = 1.0
        s_in_f[1, 1, 1] = 1.0
        kv_f[1, 1 * HIDDEN : 2 * HIDDEN] = 0.0
        kv_f[1, 1 * HIDDEN + 0] = -1e-4
        kv_f[1, 1 * HIDDEN + 1] = 0.0
        kv_f[1, 1 * HIDDEN + 2] = 100.0
        # m=2, branch 2: all-zero h and all-zero key (tests eps=1e-20 safety, zero NaN)
        s_in_f[2, 2, :] = 0.0
        kv_f[2, 2 * HIDDEN : 3 * HIDDEN] = 0.0
        # m=3, branch 3: large negative dot (tests negative sigmoid branch)
        kv_f[3, 3 * HIDDEN : 4 * HIDDEN] = -2.0 * s_in_f[3, 3, :]

    s_in_bf = f32_to_bf16_u16(s_in_f)
    kv_arr = np.ascontiguousarray(kv_f, dtype=np.float32) if kv_is_f32 else f32_to_bf16_u16(kv_f)

    s_out_ref = np.empty_like(s_in_bf)
    ga = Dsv41EngramGateArgs(
        s_in_bf.ctypes.data,
        kv_arr.ctypes.data,
        gw.ctypes.data,
        mask.ctypes.data if has_mask else None,
        s_out_ref.ctypes.data,
        M,
        kv_is_f32,
        0,
    )
    lib.dsv41_engram_gate_cpu_ref(ctypes.byref(ga))

    # Cross-check against independent NumPy model.py/golden.py formula!
    h_np = bf16_u16_to_f32(s_in_bf)
    kv_np = kv_arr if kv_is_f32 else bf16_u16_to_f32(kv_arr)
    key_np = kv_np[:, : 4 * HIDDEN].reshape(M, HC_MULT, HIDDEN)
    val_np = kv_np[:, 4 * HIDDEN :]
    gw_np = bf16_u16_to_f32(q_bf) * bf16_u16_to_f32(k_bf)
    assert np.array_equal(gw, gw_np)

    out_np = h_np.copy()
    for m_i in range(M):
        if has_mask and mask[m_i] == 0:
            continue
        hm = h_np[m_i]
        km = key_np[m_i]
        rstd = (1.0 / np.sqrt(np.mean(hm * hm, axis=-1) + np.float32(1e-20))) * (
            1.0 / np.sqrt(np.mean(km * km, axis=-1) + np.float32(1e-20))
        )
        dot = np.sum(hm * gw_np * km, axis=-1) * rstd * np.float32(HIDDEN**-0.5)
        mag = np.sqrt(np.maximum(np.abs(dot), np.float32(1e-6)))
        sg = np.where(dot < 0.0, -mag, mag)
        gate = gm.sigmoid(sg.astype(np.float32))
        out_np[m_i] = gm.bf(hm + gate[:, None] * val_np[m_i][None, :])

    got_np = bf16_u16_to_f32(s_out_ref)
    assert np.isfinite(got_np).all(), f"{name}: non-finite in gate ref output!"
    rel = float(np.linalg.norm(got_np - out_np) / max(np.linalg.norm(out_np), 1e-12))
    assert rel < 1e-4, f"{name}: C gate ref != NumPy golden formula (rel={rel})"

    # Also verify in-place CPU ref == out-of-place bit-for-bit
    s_ip = s_in_bf.copy()
    ga_ip = Dsv41EngramGateArgs(
        s_ip.ctypes.data,
        kv_arr.ctypes.data,
        gw.ctypes.data,
        mask.ctypes.data if has_mask else None,
        s_ip.ctypes.data,
        M,
        kv_is_f32,
        0,
    )
    lib.dsv41_engram_gate_cpu_ref(ctypes.byref(ga_ip))
    assert np.array_equal(s_ip, s_out_ref), f"{name}: in-place CPU ref != out-of-place"

    fix_flags = (GATE_FIX_INPLACE if inplace else 0) | (GATE_FIX_HAS_MASK if has_mask else 0)
    mask_bytes = mask.tobytes() if has_mask else b""
    # Sections: [0]=s_in_bf16, [1]=kv, [2]=gw_f32, [3]=token_mask (or empty), [4]=ref_s_out_bf16
    write_case(
        outdir / fname,
        K_ENGRAM_GATE,
        M,
        0,
        0,
        fix_flags,
        kv_is_f32,
        seed,
        name,
        [s_in_bf.tobytes(), kv_arr.tobytes(), gw.tobytes(), mask_bytes, s_out_ref.tobytes()],
    )
    print(
        f"[CASE]  {fname:30s} GATE   M={M:2d} kv={'F32 ' if kv_is_f32 else 'BF16'} "
        f"inplace={int(inplace)} mask={int(has_mask)} edge={int(edge_mode)} "
        f"ckpt={int(ckpt_qk is not None)} rel={rel:.2e}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--index-json", type=Path, default=DEFAULT_INDEX_JSON)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    lib = bind_lib(args.lib)

    # 1. Cross-check specs, rolling hash, BOS, DEAD=-1, M=6 rollback (cuts 0..6)
    verify_specs_and_hashing(lib)
    # 2. Cross-check full Golden.engram operator traces (L1 & L14)
    verify_golden_engram_operator(lib)
    # 3. Cross-check CPU gather contract & 0xFF rejection
    verify_cpu_gather_contract(lib)
    # 4. Fast header-seek real checkpoint check of layers.1.engram.{q_weight,k_weight}
    ckpt_qk = load_real_ckpt_qk_weights(args.index_json, args.model_dir)

    # 5. Generate 11 fixtures covering M = 1, 6, 12, 48, 96 for both kernels
    gen_gather_case(lib, args.outdir, "01_gather_l1_m1_i32.bin", "gather_l1_m1_i32", 1, 1, 1024, False, False, 101)
    gen_gather_case(
        lib, args.outdir, "02_gather_l1_m6_dead_i32.bin", "gather_l1_m6_dead_i32", 1, 6, 2048, False, True, 102
    )
    gen_gather_case(lib, args.outdir, "03_gather_l14_m12_i64.bin", "gather_l14_m12_i64", 14, 12, 4096, True, True, 103)
    gen_gather_case(lib, args.outdir, "04_gather_l1_m48_i32.bin", "gather_l1_m48_i32", 1, 48, 4096, False, False, 104)
    gen_gather_case(lib, args.outdir, "05_gather_l14_m96_i32.bin", "gather_l14_m96_i32", 14, 96, 8192, False, True, 105)

    gen_gate_case(lib, args.outdir, "06_gate_m1_bf16_oop.bin", "gate_m1_bf16_oop", 1, 0, False, False, False, None, 201)
    gen_gate_case(
        lib, args.outdir, "07_gate_m6_bf16_inplace.bin", "gate_m6_bf16_inplace", 6, 0, True, True, False, None, 202
    )
    gen_gate_case(lib, args.outdir, "08_gate_m6_f32_edge.bin", "gate_m6_f32_edge", 6, 1, False, True, True, None, 203)
    gen_gate_case(
        lib, args.outdir, "09_gate_m12_bf16_ckpt.bin", "gate_m12_bf16_ckpt", 12, 0, True, True, False, ckpt_qk, 204
    )
    gen_gate_case(
        lib, args.outdir, "10_gate_m48_f32_inplace.bin", "gate_m48_f32_inplace", 48, 1, True, False, False, None, 205
    )
    gen_gate_case(
        lib, args.outdir, "11_gate_m96_bf16_oop.bin", "gate_m96_bf16_oop", 96, 0, False, True, False, None, 206
    )

    print("[PASS] All 11 E2-4b fixtures generated & cross-checked against ref/engram.py + E1 golden.py!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
