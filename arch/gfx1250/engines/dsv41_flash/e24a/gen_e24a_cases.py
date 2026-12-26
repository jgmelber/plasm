#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixture generator and E1 golden_math.py cross-checker for DSv4.1-Flash E2-4a.

Generates 24 binary fixtures (DSV4E24A format) covering all 6 kernels across
M = 1, 6, 12, 48, 96 plus edge cases:
  - Window RoPE (theta=10000) & YaRN RoPE (theta=160000, orig=65536, factor=16)
    with FP64 trig verification up to 1M context (pos = 1,048,575)
  - Odd-token CSA2 carry-over (idx0 < 0), tail-only emit (n_emit=0, n_tails=1),
    simultaneous carry-over + tail-save, Ratio-2 (L2/L8/L14) & Ratio-1 (L20)
  - Shared SwiGLU clamping at +/-10.0 + negative saturation + K=576->640 pad
  - All-zero active rows -> unified 1e-4 floor scale 105 + 0x00 FP8 bytes
    (matching act_quant & E1 golden_math.py, ZERO 0xFF scales anywhere!);
    K-tail padded columns -> neutral scale 127 + 0x00 FP8 bytes
  - Plane-separated 16-tok SWA & compressed KV pool scatter
  - Generic bf16_to_mxfp8 for wo_a [M, 2048] & K->Kp neutral-127 padding
  - PL_FUSE_ZERO (DSV41_E24A_FLAG_ZERO_SRC) across all 4 split-K consumer kernels
    (dual_qkv_prep, q_rope_pack, shared_swiglu_pad, bf16_to_mxfp8) + BF16 guard

Cross-checks every fixture directly against BOTH:
  1. C host library (libdsv41_e24a.so: dsv41_e24a_gen_rot_table + *_cpu)
  2. @cdx E1 golden_math.py (rms, rotation_table, rotate, bf, quant, sigmoid)
"""

import argparse
import ctypes
import struct
import sys
from pathlib import Path

import numpy as np

# Import @cdx E1 golden_math.py (read-only)
GOLDEN_DIR = Path(__file__).resolve().parents[3] / "tests" / "dsv41_flash"
sys.path.insert(0, str(GOLDEN_DIR))
import golden_math as gm

MAGIC = b"DSV4E24A"
VERSION = 1

K_DUAL_QKV_PREP = 0
K_Q_ROPE_PACK = 1
K_CSA2_COMPRESS = 2
K_INV_ROPE_PACK = 3
K_SHARED_SWIGLU_PAD = 4
K_BF16_TO_MXFP8 = 5

FLAG_DIRECT_PHYS_ROW = 1
FLAG_ROUND_BF16 = 1
FLAG_ZERO_SRC = 2

E8M0_FLOOR_CODE = 105
E8M0_PAD_CODE = 127


# ---- C ABI Mirror Structs for ctypes verification against libdsv41_e24a.so ----
class Dsv41DualQkvPrepArgs(ctypes.Structure):
    _fields_ = [
        ("wqkv_a_out", ctypes.c_void_p),
        ("q_norm_w", ctypes.c_void_p),
        ("kv_norm_w", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("pos", ctypes.c_void_p),
        ("swa_pids", ctypes.c_void_p),
        ("qr_x", ctypes.c_void_p),
        ("qr_xs", ctypes.c_void_p),
        ("swa_kv_ptr", ctypes.c_void_p),
        ("swa_kv_sc_ptr", ctypes.c_void_p),
        ("M", ctypes.c_uint32),
        ("ld_in", ctypes.c_uint32),
        ("in_bf16", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class Dsv41QRopePackArgs(ctypes.Structure):
    _fields_ = [
        ("q_in", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("pos", ctypes.c_void_p),
        ("q_ptr", ctypes.c_void_p),
        ("q_sc_ptr", ctypes.c_void_p),
        ("M", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("ld_in_m", ctypes.c_uint32),
        ("in_bf16", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class Dsv41Csa2CompressArgs(ctypes.Structure):
    _fields_ = [
        ("v_in", ctypes.c_void_p),
        ("g_in", ctypes.c_void_p),
        ("prev_v_in", ctypes.c_void_p),
        ("prev_g_in", ctypes.c_void_p),
        ("prev_v_out", ctypes.c_void_p),
        ("prev_g_out", ctypes.c_void_p),
        ("comp_norm_w", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("emit_table", ctypes.c_void_p),
        ("tail_table", ctypes.c_void_p),
        ("latent_bf16", ctypes.c_void_p),
        ("comp_kv_ptr", ctypes.c_void_p),
        ("comp_kv_sc_ptr", ctypes.c_void_p),
        ("n_emit", ctypes.c_uint32),
        ("n_tails", ctypes.c_uint32),
        ("ratio", ctypes.c_uint32),
        ("v_in_bf16", ctypes.c_uint32),
        ("g_in_bf16", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class Dsv41InvRopePackArgs(ctypes.Structure):
    _fields_ = [
        ("attn_out", ctypes.c_void_p),
        ("rot", ctypes.c_void_p),
        ("pos", ctypes.c_void_p),
        ("wo_a_x", ctypes.c_void_p),
        ("wo_a_xs", ctypes.c_void_p),
        ("M", ctypes.c_uint32),
        ("H", ctypes.c_uint32),
        ("ld_in_m", ctypes.c_uint32),
        ("in_f32", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class Dsv41SharedSwigluPadArgs(ctypes.Structure):
    _fields_ = [
        ("in_ptr", ctypes.c_void_p),
        ("up_ptr", ctypes.c_void_p),
        ("out_fp8", ctypes.c_void_p),
        ("out_sc", ctypes.c_void_p),
        ("M", ctypes.c_uint32),
        ("ld_in", ctypes.c_uint32),
        ("up_offset", ctypes.c_uint32),
        ("in_bf16", ctypes.c_uint32),
        ("swiglu_limit", ctypes.c_float),
        ("flags", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32),
    ]


class Dsv41Bf16ToMxfp8Args(ctypes.Structure):
    _fields_ = [
        ("in_ptr", ctypes.c_void_p),
        ("out_fp8", ctypes.c_void_p),
        ("out_sc", ctypes.c_void_p),
        ("M", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("Kp", ctypes.c_uint32),
        ("ld_in", ctypes.c_uint32),
        ("ld_out", ctypes.c_uint32),
        ("ld_sc", ctypes.c_uint32),
        ("in_bf16", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad0", ctypes.c_uint32),
        ("_pad1", ctypes.c_uint32),
    ]


# ---- Exact BF16 & E4M3FN/UE8M0 helpers ----
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(x, np.float32)
    b = a.view(np.uint32)
    r = b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))
    return (r >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(h: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(h, np.uint16).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


def decode_mxfp8(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    assert not np.any(scales == 0xFF), "FATAL: 0xFF UE8M0 NaN scale detected!"
    assert not np.any((codes & 0x7F) == 0x7F), "FATAL: E4M3FN NaN byte detected!"
    mag = codes & 0x7F
    sign = np.where((codes & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    vals = sign * gm.FP8[mag]
    exp = scales.astype(np.int32) - 127
    sc = np.ldexp(np.ones_like(exp, dtype=np.float32), exp)
    v = vals.reshape(*scales.shape, 32) * sc[..., None]
    return v.reshape(codes.shape)


def quant_mxfp8_exact(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy implementation of the unified 1e-4f floor 1x32 MXFP8 quant formula."""
    x = np.ascontiguousarray(x, np.float32)
    assert x.shape[-1] % 32 == 0
    v = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    amax = np.max(np.abs(v), axis=-1)
    vd = np.maximum(amax, np.float32(1e-4)) / np.float32(448.0)
    bits = vd.view(np.uint32)
    e = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) + ((bits & np.uint32(0x7FFFFF)) != 0).astype(
        np.int32
    )
    code = np.clip(e, 1, 254).astype(np.uint8)
    inv_bits = np.where(code == 254, np.uint32(0x00400000), (np.uint32(254) - code.astype(np.uint32)) << np.uint32(23))
    inv = inv_bits.view(np.float32)
    scaled = np.clip(v * inv[..., None], np.float32(-448.0), np.float32(448.0))
    q = gm.encode(scaled, gm.FP8)
    assert not np.any(code == 0xFF)
    return q.reshape(x.shape), code


def rotate_with_table(x: np.ndarray, rot_sel: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Apply GPT-J interleaved RoPE on trailing 64 dims using an explicit [..., 32, 2] (cos, sin) table."""
    if x.ndim == 3:
        rot_sel = rot_sel[:, None, :, :]
    co = rot_sel[..., 0]
    si = rot_sel[..., 1]
    r = x[..., -64::2]
    i = x[..., -63::2]
    y = x.copy()
    if inverse:
        y[..., -64::2] = gm.bf(r * co + i * si)
        y[..., -63::2] = gm.bf(-r * si + i * co)
    else:
        y[..., -64::2] = gm.bf(r * co - i * si)
        y[..., -63::2] = gm.bf(r * si + i * co)
    return y


def assert_close_e1(
    tag: str, got_deq: np.ndarray, ref_e1: np.ndarray, tol: float = 4e-2, l2_tol: float = 1e-3
) -> tuple[float, float]:
    diff = got_deq.astype(np.float64) - ref_e1.astype(np.float64)
    max_ref = float(np.max(np.abs(ref_e1)))
    max_err = float(np.max(np.abs(diff)))
    rel_max = max_err / max_ref if max_ref > 1e-12 else max_err
    ref_norm = float(np.linalg.norm(ref_e1.astype(np.float64)))
    rel_l2 = float(np.linalg.norm(diff)) / ref_norm if ref_norm > 1e-12 else float(np.linalg.norm(diff))
    assert np.all(np.isfinite(got_deq)), f"{tag}: non-finite values!"
    assert rel_max <= tol and rel_l2 <= l2_tol, (
        f"{tag}: rel_max={rel_max:.3e} (tol {tol:.1e}), rel_l2={rel_l2:.3e} (tol {l2_tol:.1e})"
    )
    return rel_max, rel_l2


def write_fixture(
    path: Path,
    kind: int,
    M: int,
    param0: int,
    param1: int,
    param2: int,
    param3: int,
    in_bf16: int,
    flags: int,
    fparam: float,
    seed: int,
    name: str,
    sections: list[bytes],
) -> None:
    assert len(sections) <= 11
    sec_lens = [len(s) for s in sections] + [0] * (11 - len(sections))
    nm = name.encode("ascii")[:31]
    nm = nm + b"\x00" * (32 - len(nm))
    hdr = struct.pack(
        "<8s9IfI32s11I",
        MAGIC,
        VERSION,
        kind,
        M,
        param0,
        param1,
        param2,
        param3,
        in_bf16,
        flags,
        fparam,
        seed,
        nm,
        *sec_lens,
    )
    assert len(hdr) == 128
    with open(path, "wb") as f:
        f.write(hdr)
        for s in sections:
            if s:
                f.write(s)


def rot_table_fp64_ref(positions: np.ndarray, compressed: bool) -> np.ndarray:
    """Reference FP64 RoPE table (inv_freq, YaRN ramp, cos/sin in float64 -> float32)."""
    base = 160000.0 if compressed else 10000.0
    j = np.arange(32, dtype=np.float64)
    omega = 1.0 / np.power(base, j / 32.0)
    if compressed:
        b_fast = 32.0 * np.log(65536.0 / (32.0 * 2.0 * np.pi)) / np.log(base)
        b_slow = 32.0 * np.log(65536.0 / (1.0 * 2.0 * np.pi)) / np.log(base)
        low = max(0.0, float(np.floor(b_fast)))
        high = min(63.0, float(np.ceil(b_slow)))
        ramp = np.clip((j - low) / max(0.001, high - low), 0.0, 1.0)
        omega = (omega / 16.0) * ramp + omega * (1.0 - ramp)
    ang = np.outer(np.asarray(positions, dtype=np.float64), omega)
    return np.stack([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)


def gen_rot_and_verify(lib, max_pos: int, compressed: bool) -> np.ndarray:
    c_rot = np.empty((max_pos, 32, 2), dtype=np.float32)
    lib.dsv41_e24a_gen_rot_table(c_rot.ctypes.data, max_pos, int(compressed))
    ref64 = rot_table_fp64_ref(np.arange(max_pos, dtype=np.int64), compressed)
    diff_fp64 = float(np.max(np.abs(c_rot - ref64)))
    assert diff_fp64 < 2e-7, f"rot table FP64 mismatch (compressed={compressed}): max_abs={diff_fp64:.3e}"
    gm_rot = gm.rotation_table(np.arange(max_pos, dtype=np.float32), compressed, inverse=False)
    diff_lo = float(np.max(np.abs(c_rot[: min(128, max_pos)] - gm_rot[: min(128, max_pos)])))
    diff_all = float(np.max(np.abs(c_rot - gm_rot)))
    assert diff_lo < 1e-5, f"rot table mismatch pos<128 (compressed={compressed}): max_abs={diff_lo:.3e}"
    assert diff_all < 5e-4, f"rot table mismatch (compressed={compressed}): max_abs={diff_all:.3e}"
    return c_rot


def verify_rot_1m(lib) -> None:
    """Verify FP64 trig accuracy of dsv41_e24a_gen_rot_table up to 1M context (pos=1,048,575)."""
    max_pos_1m = 1048576
    probe = np.array([0, 1, 127, 4096, 65536, 262144, 524288, 1000000, 1048575], dtype=np.int64)
    for compressed in (False, True):
        c_rot = np.empty((max_pos_1m, 32, 2), dtype=np.float32)
        lib.dsv41_e24a_gen_rot_table(c_rot.ctypes.data, max_pos_1m, int(compressed))
        ref64 = rot_table_fp64_ref(probe, compressed)
        diff_fp64_1m = float(np.max(np.abs(c_rot[probe] - ref64)))
        assert diff_fp64_1m < 2e-7, f"1M FP64 rot mismatch (compressed={compressed}): {diff_fp64_1m:.3e}"
        gm_lo = gm.rotation_table(probe[:4].astype(np.float32), compressed, inverse=False)
        diff_gm_lo = float(np.max(np.abs(c_rot[probe[:4]] - gm_lo)))
        gm_1m = gm.rotation_table(probe.astype(np.float32), compressed, inverse=False)
        diff_gm_1m = float(np.max(np.abs(c_rot[probe] - gm_1m)))
        tag = "YaRN(160k)" if compressed else "Win(10k)  "
        print(
            f"[ROPE-1M] {tag} max_pos={max_pos_1m}: vs_FP64_ref={diff_fp64_1m:.3e} (<2e-7 OK), "
            f"vs_E1_gm(<=4096)={diff_gm_lo:.3e}, vs_E1_gm_f32(1M)={diff_gm_1m:.3e}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", type=Path, required=True, help="Path to libdsv41_e24a.so")
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    lib = ctypes.CDLL(str(args.lib))
    lib.dsv41_e24a_gen_rot_table.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
    lib.dsv41_e24a_dual_qkv_prep_cpu.argtypes = [ctypes.POINTER(Dsv41DualQkvPrepArgs)]
    lib.dsv41_e24a_q_rope_pack_cpu.argtypes = [ctypes.POINTER(Dsv41QRopePackArgs)]
    lib.dsv41_e24a_csa2_compress_cpu.argtypes = [ctypes.POINTER(Dsv41Csa2CompressArgs)]
    lib.dsv41_e24a_inv_rope_pack_cpu.argtypes = [ctypes.POINTER(Dsv41InvRopePackArgs)]
    lib.dsv41_e24a_shared_swiglu_pad_cpu.argtypes = [ctypes.POINTER(Dsv41SharedSwigluPadArgs)]
    lib.dsv41_e24a_bf16_to_mxfp8_cpu.argtypes = [ctypes.POINTER(Dsv41Bf16ToMxfp8Args)]

    # Verify rot tables for both window (theta=10000) and YaRN (theta=160000) up to 4200 + 1M context
    rot_win = gen_rot_and_verify(lib, 4200, False)
    rot_yarn = gen_rot_and_verify(lib, 4200, True)
    verify_rot_1m(lib)
    print("[OK] dsv41_e24a_gen_rot_table FP64 trig verified (max_pos=4200 & 1,048,576, window & YaRN)")

    worst_e1_max = 0.0
    worst_e1_l2 = 0.0
    n_cases = 0

    # ========================================================================
    # 1. k_dsv41_dual_qkv_prep fixtures
    # ========================================================================
    for name, seed, M, compressed, in_bf16, flags, base_pos, zero_row in [
        ("dual_qkv_m1_win_f32", 101, 1, False, 0, 0, 0, -1),
        ("dual_qkv_m6_yarn_bf16", 102, 6, True, 1, 0, 13, 2),
        ("dual_qkv_m48_yarn_f32", 103, 48, True, 0, 0, 120, -1),
        ("dual_qkv_m12_yarn_f32_zsrc", 104, 12, True, 0, FLAG_ZERO_SRC, 64, 5),
    ]:
        rng = np.random.default_rng(seed)
        inp_f32 = (rng.standard_normal((M, 1792)) * 1.5).astype(np.float32)
        if zero_row >= 0:
            inp_f32[zero_row] = 0.0
        inp_arr = f32_to_bf16_u16(inp_f32) if in_bf16 else inp_f32
        inp_eff = bf16_u16_to_f32(inp_arr) if in_bf16 else inp_f32

        qw = f32_to_bf16_u16((0.8 + 0.4 * rng.random(1280)).astype(np.float32))
        kvw = f32_to_bf16_u16((0.8 + 0.4 * rng.random(512)).astype(np.float32))
        pos = (base_pos + np.arange(M, dtype=np.uint32)).astype(np.uint32)
        max_pos = int(pos.max()) + 16
        rot = np.ascontiguousarray((rot_yarn if compressed else rot_win)[:max_pos])

        n_pages = (max_pos + 15) // 16 + 2
        # Permuted SWA physical page IDs to prove scatter indexing
        perm = rng.permutation(n_pages + 4).astype(np.uint32)
        swa_pids = np.ascontiguousarray(perm[:n_pages])
        total_swa_rows = int(swa_pids.max() + 1) * 16

        qr_x = np.full((M, 1280), 0xFE, dtype=np.uint8)
        qr_xs = np.full((M, 40), 0xFF, dtype=np.uint8)
        swa_kv = np.full((total_swa_rows, 512), 0xFE, dtype=np.uint8)
        swa_sc = np.full((total_swa_rows, 16), 0xFF, dtype=np.uint8)

        inp_work = inp_arr.copy()
        ka = Dsv41DualQkvPrepArgs(
            inp_work.ctypes.data,
            qw.ctypes.data,
            kvw.ctypes.data,
            rot.ctypes.data,
            pos.ctypes.data,
            swa_pids.ctypes.data,
            qr_x.ctypes.data,
            qr_xs.ctypes.data,
            swa_kv.ctypes.data,
            swa_sc.ctypes.data,
            M,
            1792,
            in_bf16,
            flags,
        )
        lib.dsv41_e24a_dual_qkv_prep_cpu(ctypes.byref(ka))

        if (flags & FLAG_ZERO_SRC) and not in_bf16:
            assert np.all(inp_work.view(np.uint32) == 0), f"{name}: ZERO_SRC did not zero all F32 inputs!"
            # Verify bit-identical outputs vs non-ZERO_SRC run
            inp_chk = inp_arr.copy()
            qr_x2 = np.full_like(qr_x, 0xFE)
            qr_xs2 = np.full_like(qr_xs, 0xFF)
            swa_kv2 = np.full_like(swa_kv, 0xFE)
            swa_sc2 = np.full_like(swa_sc, 0xFF)
            ka2 = Dsv41DualQkvPrepArgs(
                inp_chk.ctypes.data,
                qw.ctypes.data,
                kvw.ctypes.data,
                rot.ctypes.data,
                pos.ctypes.data,
                swa_pids.ctypes.data,
                qr_x2.ctypes.data,
                qr_xs2.ctypes.data,
                swa_kv2.ctypes.data,
                swa_sc2.ctypes.data,
                M,
                1792,
                in_bf16,
                flags & ~FLAG_ZERO_SRC,
            )
            lib.dsv41_e24a_dual_qkv_prep_cpu(ctypes.byref(ka2))
            assert np.array_equal(inp_chk, inp_arr)
            assert np.array_equal(qr_x, qr_x2) and np.array_equal(qr_xs, qr_xs2)
            assert np.array_equal(swa_kv, swa_kv2) and np.array_equal(swa_sc, swa_sc2)
        else:
            assert np.array_equal(inp_work, inp_arr)
            if in_bf16:
                # Verify BF16 + ZERO_SRC guard never corrupts BF16 inputs
                inp_bf_z = inp_arr.copy()
                qr_x2 = np.full_like(qr_x, 0xFE)
                qr_xs2 = np.full_like(qr_xs, 0xFF)
                swa_kv2 = np.full_like(swa_kv, 0xFE)
                swa_sc2 = np.full_like(swa_sc, 0xFF)
                ka2 = Dsv41DualQkvPrepArgs(
                    inp_bf_z.ctypes.data,
                    qw.ctypes.data,
                    kvw.ctypes.data,
                    rot.ctypes.data,
                    pos.ctypes.data,
                    swa_pids.ctypes.data,
                    qr_x2.ctypes.data,
                    qr_xs2.ctypes.data,
                    swa_kv2.ctypes.data,
                    swa_sc2.ctypes.data,
                    M,
                    1792,
                    1,
                    flags | FLAG_ZERO_SRC,
                )
                lib.dsv41_e24a_dual_qkv_prep_cpu(ctypes.byref(ka2))
                assert np.array_equal(inp_bf_z, inp_arr)
                assert np.array_equal(qr_x, qr_x2) and np.array_equal(qr_xs, qr_xs2)

        # Cross-check against E1 golden_math.py
        q_e1 = gm.rms(inp_eff[:, :1280], bf16_u16_to_f32(qw))
        q_q_py, q_s_py = quant_mxfp8_exact(q_e1)
        assert np.array_equal(qr_x, q_q_py) and np.array_equal(qr_xs, q_s_py)
        if zero_row >= 0:
            assert np.all(qr_xs[zero_row] == E8M0_FLOOR_CODE) and np.all(qr_x[zero_row] == 0)
        q_e1_deq, q_gm_q, q_gm_s = gm.quant(q_e1, "window")
        assert np.array_equal(qr_x, q_gm_q) and np.array_equal(qr_xs, q_gm_s)
        rel_q, l2_q = assert_close_e1(f"{name}.q", decode_mxfp8(qr_x, qr_xs), q_e1_deq)

        kv_norm_e1 = gm.rms(inp_eff[:, 1280:], bf16_u16_to_f32(kvw))
        kv_exact = rotate_with_table(kv_norm_e1, rot[pos], inverse=False)
        kv_q_py, kv_s_py = quant_mxfp8_exact(kv_exact)
        kv_e1 = gm.rotate(kv_norm_e1, pos, compressed, inverse=False)
        kv_e1_deq, _, _ = gm.quant(kv_e1, "window")
        rel_kv, l2_kv = 0.0, 0.0
        for m in range(M):
            pr = int(swa_pids[int(pos[m]) >> 4]) * 16 + (int(pos[m]) & 15)
            assert np.array_equal(swa_kv[pr], kv_q_py[m]) and np.array_equal(swa_sc[pr], kv_s_py[m])
            if m == zero_row:
                assert np.all(swa_sc[pr] == E8M0_FLOOR_CODE) and np.all((swa_kv[pr] & 0x7F) == 0)
            rm, rl = assert_close_e1(f"{name}.kv[{m}]", decode_mxfp8(swa_kv[pr], swa_sc[pr]), kv_e1_deq[m])
            rel_kv = max(rel_kv, rm)
            l2_kv = max(l2_kv, rl)

        worst_e1_max = max(worst_e1_max, rel_q, rel_kv)
        worst_e1_l2 = max(worst_e1_l2, l2_q, l2_kv)
        write_fixture(
            args.outdir / f"{name}.bin",
            K_DUAL_QKV_PREP,
            M,
            n_pages,
            total_swa_rows,
            int(compressed),
            max_pos,
            in_bf16,
            flags,
            0.0,
            seed,
            name,
            [
                inp_arr.tobytes(),
                qw.tobytes(),
                kvw.tobytes(),
                rot.tobytes(),
                pos.tobytes(),
                swa_pids.tobytes(),
                qr_x.tobytes(),
                qr_xs.tobytes(),
                swa_kv.tobytes(),
                swa_sc.tobytes(),
            ],
        )
        print(
            f"[CASE] {name:28s} M={M:2d} comp={int(compressed)} bf16={in_bf16} zsrc={int(bool(flags & FLAG_ZERO_SRC))} E1_l2=({l2_q:.2e},{l2_kv:.2e}) max=({rel_q:.2e},{rel_kv:.2e}) OK"
        )
        n_cases += 1

    # ========================================================================
    # 2. k_dsv41_q_rope_pack fixtures
    # ========================================================================
    for name, seed, M, compressed, in_bf16, flags, base_pos, zero_mh in [
        ("q_rope_m1_win_f32", 201, 1, False, 0, 0, 5, None),
        ("q_rope_m12_yarn_bf16", 202, 12, True, 1, 0, 64, (3, 7)),
        ("q_rope_m96_yarn_f32", 203, 96, True, 0, 0, 512, None),
        ("q_rope_m12_yarn_f32_zsrc", 204, 12, True, 0, FLAG_ZERO_SRC, 128, (4, 9)),
    ]:
        H = 16
        rng = np.random.default_rng(seed)
        inp_f32 = (rng.standard_normal((M, H, 512)) * 1.2).astype(np.float32)
        if zero_mh is not None:
            inp_f32[zero_mh[0], zero_mh[1]] = 0.0
        inp_arr = f32_to_bf16_u16(inp_f32) if in_bf16 else inp_f32
        inp_bf = bf16_u16_to_f32(inp_arr) if in_bf16 else gm.bf(inp_f32)
        pos = (base_pos + np.arange(M, dtype=np.uint32)).astype(np.uint32)
        max_pos = int(pos.max()) + 8
        rot = np.ascontiguousarray((rot_yarn if compressed else rot_win)[:max_pos])

        q_out = np.full((M, H, 512), 0xFE, dtype=np.uint8)
        q_sc = np.full((M, H, 16), 0xFF, dtype=np.uint8)
        inp_work = inp_arr.copy()
        ka = Dsv41QRopePackArgs(
            inp_work.ctypes.data,
            rot.ctypes.data,
            pos.ctypes.data,
            q_out.ctypes.data,
            q_sc.ctypes.data,
            M,
            H,
            H * 512,
            in_bf16,
            flags,
            0,
        )
        lib.dsv41_e24a_q_rope_pack_cpu(ctypes.byref(ka))

        if (flags & FLAG_ZERO_SRC) and not in_bf16:
            assert np.all(inp_work.view(np.uint32) == 0), f"{name}: ZERO_SRC did not zero all F32 inputs!"
            inp_chk = inp_arr.copy()
            q_out2 = np.full_like(q_out, 0xFE)
            q_sc2 = np.full_like(q_sc, 0xFF)
            ka2 = Dsv41QRopePackArgs(
                inp_chk.ctypes.data,
                rot.ctypes.data,
                pos.ctypes.data,
                q_out2.ctypes.data,
                q_sc2.ctypes.data,
                M,
                H,
                H * 512,
                in_bf16,
                flags & ~FLAG_ZERO_SRC,
                0,
            )
            lib.dsv41_e24a_q_rope_pack_cpu(ctypes.byref(ka2))
            assert np.array_equal(inp_chk, inp_arr)
            assert np.array_equal(q_out, q_out2) and np.array_equal(q_sc, q_sc2)
        else:
            assert np.array_equal(inp_work, inp_arr)
            if in_bf16:
                inp_bf_z = inp_arr.copy()
                q_out2 = np.full_like(q_out, 0xFE)
                q_sc2 = np.full_like(q_sc, 0xFF)
                ka2 = Dsv41QRopePackArgs(
                    inp_bf_z.ctypes.data,
                    rot.ctypes.data,
                    pos.ctypes.data,
                    q_out2.ctypes.data,
                    q_sc2.ctypes.data,
                    M,
                    H,
                    H * 512,
                    1,
                    flags | FLAG_ZERO_SRC,
                    0,
                )
                lib.dsv41_e24a_q_rope_pack_cpu(ctypes.byref(ka2))
                assert np.array_equal(inp_bf_z, inp_arr)
                assert np.array_equal(q_out, q_out2) and np.array_equal(q_sc, q_sc2)

        q_exact = rotate_with_table(inp_bf, rot[pos], inverse=False)
        q_py, s_py = quant_mxfp8_exact(q_exact)
        assert np.array_equal(q_out, q_py) and np.array_equal(q_sc, s_py)
        if zero_mh is not None:
            assert np.all(q_sc[zero_mh[0], zero_mh[1]] == E8M0_FLOOR_CODE) and np.all(
                (q_out[zero_mh[0], zero_mh[1]] & 0x7F) == 0
            )
        e1 = gm.rotate(inp_bf, pos, compressed, inverse=False)
        e1_deq, _, _ = gm.quant(e1, "window")
        rel, rl2 = assert_close_e1(name, decode_mxfp8(q_out, q_sc), e1_deq)
        worst_e1_max = max(worst_e1_max, rel)
        worst_e1_l2 = max(worst_e1_l2, rl2)

        write_fixture(
            args.outdir / f"{name}.bin",
            K_Q_ROPE_PACK,
            M,
            H,
            0,
            int(compressed),
            max_pos,
            in_bf16,
            flags,
            0.0,
            seed,
            name,
            [inp_arr.tobytes(), rot.tobytes(), pos.tobytes(), q_out.tobytes(), q_sc.tobytes()],
        )
        print(
            f"[CASE] {name:28s} M={M:2d} H={H} comp={int(compressed)} bf16={in_bf16} zsrc={int(bool(flags & FLAG_ZERO_SRC))} E1_l2={rl2:.2e} max={rel:.2e} OK"
        )
        n_cases += 1

    # ========================================================================
    # 3. k_dsv41_csa2_compress fixtures (Ratio-2 carry-over/tail + Ratio-1 L20)
    # ========================================================================
    csa2_specs = [
        # (name, seed, M, ratio, v_bf16, g_bf16, n_slots, emit_list, tail_list, total_comp_rows, zero_emit)
        ("csa2_r2_m1_tailonly", 301, 1, 2, 0, 0, 2, [], [(0, 0)], 16, -1),
        (
            "csa2_r2_m6_carry_tail",
            302,
            6,
            2,
            0,
            0,
            3,
            # req0: had prev slot 0 + tok 0 -> emit (idx0=-1, idx1=0, cpos=10, pr=5); then tok 1 saved to slot 0
            # req1: tok 2 + tok 3 -> emit (2, 3, cpos=40, pr=19); tok 4 saved to slot 1
            # req2: had prev slot 2 + tok 5 -> emit (-3, 5, cpos=128, pr=33)
            [(-1, 0, 10, 5), (2, 3, 40, 19), (-3, 5, 128, 33)],
            [(1, 0), (4, 1)],
            48,
            1,
        ),
        (
            "csa2_r2_m48_even",
            303,
            48,
            2,
            0,
            0,
            1,
            [(2 * i, 2 * i + 1, 4096 + 2 * i, 10 + 3 * i) for i in range(24)],
            [],
            128,
            -1,
        ),
        ("csa2_r1_m12_l20", 304, 12, 1, 1, 0, 0, [(i, 0, 200 + i, 5 + 2 * i) for i in range(12)], [], 64, 4),
    ]
    for name, seed, M, ratio, v_bf16, g_bf16, n_slots, emit_list, tail_list, total_comp_rows, zero_emit in csa2_specs:
        rng = np.random.default_rng(seed)
        v_f32 = (rng.standard_normal((M, 512)) * 1.4).astype(np.float32)
        g_f32 = (
            (rng.standard_normal((M, 512)) * 2.0).astype(np.float32) if ratio == 2 else np.zeros((0, 512), np.float32)
        )
        prev_v = (
            (rng.standard_normal((n_slots, 512)) * 1.4).astype(np.float32)
            if n_slots > 0
            else np.zeros((0, 512), np.float32)
        )
        prev_g = (
            (rng.standard_normal((n_slots, 512)) * 2.0).astype(np.float32)
            if n_slots > 0
            else np.zeros((0, 512), np.float32)
        )

        if zero_emit >= 0:
            i0, i1, _, _ = emit_list[zero_emit]
            if i0 >= 0:
                v_f32[i0] = 0.0
            if ratio == 2 and i1 >= 0:
                v_f32[i1] = 0.0

        v_arr = f32_to_bf16_u16(v_f32) if v_bf16 else v_f32
        g_arr = (f32_to_bf16_u16(g_f32) if g_bf16 else g_f32) if ratio == 2 else np.zeros(0, np.uint8)
        v_eff = bf16_u16_to_f32(v_arr) if v_bf16 else v_f32
        g_eff = (bf16_u16_to_f32(g_arr) if g_bf16 else g_f32) if ratio == 2 else g_f32

        cw = f32_to_bf16_u16((0.8 + 0.4 * rng.random(512)).astype(np.float32))
        max_pos = max([em[2] for em in emit_list], default=0) + 16
        rot = np.ascontiguousarray(rot_yarn[:max_pos])

        n_emit = len(emit_list)
        n_tails = len(tail_list)
        emit_arr = np.zeros(n_emit, dtype=np.dtype([("i0", "<i4"), ("i1", "<i4"), ("cpos", "<u4"), ("pr", "<u4")]))
        for idx, (i0, i1, cpos, pr) in enumerate(emit_list):
            emit_arr[idx] = (i0, i1, cpos, pr)
        tail_arr = np.zeros(n_tails, dtype=np.dtype([("src", "<u4"), ("dst", "<u4")]))
        for idx, (src, dst) in enumerate(tail_list):
            tail_arr[idx] = (src, dst)

        prev_v_out = np.full((max(n_slots, 1), 512), np.nan, dtype=np.float32)
        prev_g_out = np.full((max(n_slots, 1), 512), np.nan, dtype=np.float32)
        lat_out = np.full((max(n_emit, 1), 512), 0x7FC0, dtype=np.uint16)
        kv_out = np.full((total_comp_rows, 512), 0xFE, dtype=np.uint8)
        sc_out = np.full((total_comp_rows, 16), 0xFF, dtype=np.uint8)

        ka = Dsv41Csa2CompressArgs(
            v_arr.ctypes.data,
            g_arr.ctypes.data if ratio == 2 else 0,
            prev_v.ctypes.data if n_slots > 0 else 0,
            prev_g.ctypes.data if n_slots > 0 else 0,
            prev_v_out.ctypes.data if n_tails > 0 else 0,
            prev_g_out.ctypes.data if n_tails > 0 else 0,
            cw.ctypes.data,
            rot.ctypes.data,
            emit_arr.ctypes.data if n_emit > 0 else 0,
            tail_arr.ctypes.data if n_tails > 0 else 0,
            lat_out.ctypes.data if n_emit > 0 else 0,
            kv_out.ctypes.data,
            sc_out.ctypes.data,
            n_emit,
            n_tails,
            ratio,
            v_bf16,
            g_bf16,
            0,
        )
        lib.dsv41_e24a_csa2_compress_cpu(ctypes.byref(ka))

        # Cross-check against E1 golden.py:177-188 math
        rel_lat, l2_lat = 0.0, 0.0
        rel_kv, l2_kv = 0.0, 0.0
        for r, (i0, i1, cpos, pr) in enumerate(emit_list):
            if ratio == 2:
                v0 = prev_v[-i0 - 1] if i0 < 0 else v_eff[i0]
                g0 = prev_g[-i0 - 1] if i0 < 0 else g_eff[i0]
                v1, g1 = v_eff[i1], g_eff[i1]
                mx = np.maximum(g0, g1)
                e0, e1 = np.exp(g0 - mx), np.exp(g1 - mx)
                pooled = gm.bf((v0 * e0 + v1 * e1) / (e0 + e1))
            else:
                pooled = gm.bf(v_eff[i0])
            lat_e1 = gm.rms(pooled[None, :], bf16_u16_to_f32(cw))[0]
            rm, rl = assert_close_e1(f"{name}.lat[{r}]", bf16_u16_to_f32(lat_out[r]), lat_e1)
            rel_lat, l2_lat = max(rel_lat, rm), max(l2_lat, rl)
            rot_exact = rotate_with_table(lat_e1[None, :], rot[np.array([cpos])], inverse=False)[0]
            q_py, s_py = quant_mxfp8_exact(rot_exact)
            assert np.array_equal(kv_out[pr], q_py) and np.array_equal(sc_out[pr], s_py)
            if r == zero_emit:
                assert np.all(sc_out[pr] == E8M0_FLOOR_CODE) and np.all((kv_out[pr] & 0x7F) == 0)
            rot_e1 = gm.rotate(lat_e1[None, :], np.array([cpos], np.float32), True, False)[0]
            rot_e1_deq, _, _ = gm.quant(rot_e1, "window")
            rm, rl = assert_close_e1(f"{name}.kv[{r}]", decode_mxfp8(kv_out[pr], sc_out[pr]), rot_e1_deq)
            rel_kv, l2_kv = max(rel_kv, rm), max(l2_kv, rl)

        for src, dst in tail_list:
            assert np.array_equal(prev_v_out[dst], v_eff[src])
            assert np.array_equal(prev_g_out[dst], g_eff[src])

        worst_e1_max = max(worst_e1_max, rel_lat, rel_kv)
        worst_e1_l2 = max(worst_e1_l2, l2_lat, l2_kv)
        lat_bytes = lat_out[:n_emit].tobytes() if n_emit > 0 else b""
        write_fixture(
            args.outdir / f"{name}.bin",
            K_CSA2_COMPRESS,
            M,
            ratio,
            n_emit,
            n_tails,
            max_pos,
            (v_bf16 | (g_bf16 << 1)),
            0,
            0.0,
            seed,
            name,
            [
                v_arr.tobytes(),
                g_arr.tobytes(),
                prev_v.tobytes(),
                prev_g.tobytes(),
                cw.tobytes(),
                rot.tobytes(),
                emit_arr.tobytes(),
                tail_arr.tobytes(),
                lat_bytes,
                kv_out.tobytes(),
                sc_out.tobytes(),
            ],
        )
        print(
            f"[CASE] {name:28s} M={M:2d} R={ratio} emit={n_emit:2d} tail={n_tails} E1_l2=({l2_lat:.2e},{l2_kv:.2e}) max=({rel_lat:.2e},{rel_kv:.2e}) OK"
        )
        n_cases += 1

    # ========================================================================
    # 4. k_dsv41_inv_rope_pack fixtures
    # ========================================================================
    for name, seed, M, compressed, base_pos, zero_mh in [
        ("inv_rope_m6_win_bf16", 401, 6, False, 10, None),
        ("inv_rope_m48_yarn_bf16", 402, 48, True, 250, (7, 11)),
        ("inv_rope_m96_yarn_bf16", 403, 96, True, 1024, None),
    ]:
        H = 16
        rng = np.random.default_rng(seed)
        inp_f32 = (rng.standard_normal((M, H, 512)) * 1.1).astype(np.float32)
        if zero_mh is not None:
            inp_f32[zero_mh[0], zero_mh[1]] = 0.0
        inp_bf16 = f32_to_bf16_u16(inp_f32)
        inp_eff = bf16_u16_to_f32(inp_bf16)
        pos = (base_pos + np.arange(M, dtype=np.uint32)).astype(np.uint32)
        max_pos = int(pos.max()) + 8
        rot = np.ascontiguousarray((rot_yarn if compressed else rot_win)[:max_pos])

        wo_x = np.full((M, 2, 4096), 0xFE, dtype=np.uint8)
        wo_xs = np.full((M, 2, 128), 0xFF, dtype=np.uint8)
        ka = Dsv41InvRopePackArgs(
            inp_bf16.ctypes.data,
            rot.ctypes.data,
            pos.ctypes.data,
            wo_x.ctypes.data,
            wo_xs.ctypes.data,
            M,
            H,
            H * 512,
            0,
            0,
            0,
        )
        lib.dsv41_e24a_inv_rope_pack_cpu(ctypes.byref(ka))

        inv_exact = rotate_with_table(inp_eff, rot[pos], inverse=True).reshape(M, 2, 4096)
        q_py, s_py = quant_mxfp8_exact(inv_exact)
        assert np.array_equal(wo_x, q_py) and np.array_equal(wo_xs, s_py)
        if zero_mh is not None:
            g, hg = zero_mh[1] >> 3, zero_mh[1] & 7
            assert np.all(wo_xs[zero_mh[0], g, hg * 16 : (hg + 1) * 16] == E8M0_FLOOR_CODE)
            assert np.all((wo_x[zero_mh[0], g, hg * 512 : (hg + 1) * 512] & 0x7F) == 0)
        e1 = gm.rotate(inp_eff, pos, compressed, inverse=True).reshape(M, 2, 4096)
        e1_deq, _, _ = gm.quant(e1, "window")
        rel, rl2 = assert_close_e1(name, decode_mxfp8(wo_x, wo_xs), e1_deq)
        worst_e1_max = max(worst_e1_max, rel)
        worst_e1_l2 = max(worst_e1_l2, rl2)

        write_fixture(
            args.outdir / f"{name}.bin",
            K_INV_ROPE_PACK,
            M,
            H,
            0,
            int(compressed),
            max_pos,
            0,
            0,
            0.0,
            seed,
            name,
            [inp_bf16.tobytes(), rot.tobytes(), pos.tobytes(), wo_x.tobytes(), wo_xs.tobytes()],
        )
        print(f"[CASE] {name:28s} M={M:2d} H={H} comp={int(compressed)} E1_l2={rl2:.2e} max={rel:.2e} OK")
        n_cases += 1

    # ========================================================================
    # 5. k_dsv41_shared_swiglu_pad fixtures
    # ========================================================================
    for name, seed, M, in_bf16, flags, extreme in [
        ("swiglu_pad_m6_f32_clamp", 501, 6, 0, 0, True),
        ("swiglu_pad_m48_bf16", 502, 48, 1, 0, False),
        ("swiglu_pad_m96_f32", 503, 96, 0, 0, False),
        ("swiglu_pad_m12_f32_zsrc", 504, 12, 0, FLAG_ZERO_SRC, True),
    ]:
        rng = np.random.default_rng(seed)
        inp_f32 = (rng.standard_normal((M, 1152)) * (6.0 if extreme else 2.5)).astype(np.float32)
        if extreme:
            # Explicit saturation + extreme negative + all-zero token row
            inp_f32[0, :64] = 25.0
            inp_f32[0, 64:128] = -100.0
            inp_f32[0, 576:640] = 20.0
            inp_f32[0, 640:704] = -20.0
            inp_f32[1, :] = 0.0
        inp_arr = f32_to_bf16_u16(inp_f32) if in_bf16 else inp_f32
        inp_eff = bf16_u16_to_f32(inp_arr) if in_bf16 else inp_f32

        out_fp8 = np.full((M, 640), 0xFE, dtype=np.uint8)
        out_sc = np.full((M, 20), 0xFF, dtype=np.uint8)
        inp_work = inp_arr.copy()
        ka = Dsv41SharedSwigluPadArgs(
            inp_work.ctypes.data,
            0,
            out_fp8.ctypes.data,
            out_sc.ctypes.data,
            M,
            1152,
            576,
            in_bf16,
            10.0,
            flags,
            0,
            0,
        )
        lib.dsv41_e24a_shared_swiglu_pad_cpu(ctypes.byref(ka))

        if (flags & FLAG_ZERO_SRC) and not in_bf16:
            assert np.all(inp_work.view(np.uint32) == 0), f"{name}: ZERO_SRC did not zero all F32 inputs!"
            inp_chk = inp_arr.copy()
            out_fp8_2 = np.full_like(out_fp8, 0xFE)
            out_sc_2 = np.full_like(out_sc, 0xFF)
            ka2 = Dsv41SharedSwigluPadArgs(
                inp_chk.ctypes.data,
                0,
                out_fp8_2.ctypes.data,
                out_sc_2.ctypes.data,
                M,
                1152,
                576,
                in_bf16,
                10.0,
                flags & ~FLAG_ZERO_SRC,
                0,
                0,
            )
            lib.dsv41_e24a_shared_swiglu_pad_cpu(ctypes.byref(ka2))
            assert np.array_equal(inp_chk, inp_arr)
            assert np.array_equal(out_fp8, out_fp8_2) and np.array_equal(out_sc, out_sc_2)
        else:
            assert np.array_equal(inp_work, inp_arr)
            if in_bf16:
                inp_bf_z = inp_arr.copy()
                out_fp8_2 = np.full_like(out_fp8, 0xFE)
                out_sc_2 = np.full_like(out_sc, 0xFF)
                ka2 = Dsv41SharedSwigluPadArgs(
                    inp_bf_z.ctypes.data,
                    0,
                    out_fp8_2.ctypes.data,
                    out_sc_2.ctypes.data,
                    M,
                    1152,
                    576,
                    1,
                    10.0,
                    flags | FLAG_ZERO_SRC,
                    0,
                    0,
                )
                lib.dsv41_e24a_shared_swiglu_pad_cpu(ctypes.byref(ka2))
                assert np.array_equal(inp_bf_z, inp_arr)
                assert np.array_equal(out_fp8, out_fp8_2) and np.array_equal(out_sc, out_sc_2)

        # Verify neutral K=576..639 padding (127) vs active zero row (105)
        assert np.all(out_fp8[:, 576:] == 0)
        assert np.all(out_sc[:, 18:] == E8M0_PAD_CODE)
        if extreme:
            assert np.all(out_fp8[1, :] == 0)
            assert np.all(out_sc[1, :18] == E8M0_FLOOR_CODE)
            assert np.all(out_sc[1, 18:] == E8M0_PAD_CODE)

        # Cross-check against golden.py:141-145
        g = inp_eff[:, :576]
        u = inp_eff[:, 576:]
        gc = np.minimum(g, np.float32(10.0))
        uc = np.clip(u, np.float32(-10.0), np.float32(10.0))
        y_e1 = gm.bf((gc * gm.sigmoid(gc)) * uc)
        q_py, s_py = quant_mxfp8_exact(y_e1)
        assert np.array_equal(out_fp8[:, :576], q_py) and np.array_equal(out_sc[:, :18], s_py)
        y_e1_deq, y_gm_q, y_gm_s = gm.quant(y_e1, "window")
        assert np.array_equal(out_fp8[:, :576], y_gm_q) and np.array_equal(out_sc[:, :18], y_gm_s)
        rel, rl2 = assert_close_e1(name, decode_mxfp8(out_fp8[:, :576], out_sc[:, :18]), y_e1_deq)
        worst_e1_max = max(worst_e1_max, rel)
        worst_e1_l2 = max(worst_e1_l2, rl2)

        write_fixture(
            args.outdir / f"{name}.bin",
            K_SHARED_SWIGLU_PAD,
            M,
            576,
            640,
            0,
            0,
            in_bf16,
            flags,
            10.0,
            seed,
            name,
            [inp_arr.tobytes(), out_fp8.tobytes(), out_sc.tobytes()],
        )
        print(
            f"[CASE] {name:28s} M={M:2d} bf16={in_bf16} zsrc={int(bool(flags & FLAG_ZERO_SRC))} pad=576->640 E1_l2={rl2:.2e} max={rel:.2e} OK"
        )
        n_cases += 1

    # ========================================================================
    # 6. k_dsv41_bf16_to_mxfp8 fixtures
    # ========================================================================
    for name, seed, M, K, Kp, in_bf16, flags, zero_row in [
        ("bf16_mxfp8_m6_woa_k2048", 601, 6, 2048, 2048, 1, 0, 2),
        ("bf16_mxfp8_m12_pad_k576_640", 602, 12, 576, 640, 1, 0, 5),
        ("bf16_mxfp8_m96_f32_k2048", 603, 96, 2048, 2048, 0, FLAG_ROUND_BF16, -1),
        ("bf16_mxfp8_m12_f32_k2048_zsrc", 604, 12, 2048, 2048, 0, FLAG_ROUND_BF16 | FLAG_ZERO_SRC, 3),
        ("bf16_mxfp8_m6_pad_f32_zsrc", 605, 6, 576, 640, 0, FLAG_ZERO_SRC, 1),
    ]:
        rng = np.random.default_rng(seed)
        inp_f32 = (rng.standard_normal((M, K)) * 1.8).astype(np.float32)
        if zero_row >= 0:
            inp_f32[zero_row] = 0.0
        inp_arr = f32_to_bf16_u16(inp_f32) if in_bf16 else inp_f32
        inp_eff = bf16_u16_to_f32(inp_arr) if in_bf16 else (gm.bf(inp_f32) if (flags & FLAG_ROUND_BF16) else inp_f32)

        out_fp8 = np.full((M, Kp), 0xFE, dtype=np.uint8)
        out_sc = np.full((M, Kp // 32), 0xFF, dtype=np.uint8)
        inp_work = inp_arr.copy()
        ka = Dsv41Bf16ToMxfp8Args(
            inp_work.ctypes.data,
            out_fp8.ctypes.data,
            out_sc.ctypes.data,
            M,
            K,
            Kp,
            K,
            Kp,
            Kp // 32,
            in_bf16,
            flags,
            0,
            0,
        )
        lib.dsv41_e24a_bf16_to_mxfp8_cpu(ctypes.byref(ka))

        if (flags & FLAG_ZERO_SRC) and not in_bf16:
            assert np.all(inp_work.view(np.uint32) == 0), f"{name}: ZERO_SRC did not zero all F32 inputs!"
            inp_chk = inp_arr.copy()
            out_fp8_2 = np.full_like(out_fp8, 0xFE)
            out_sc_2 = np.full_like(out_sc, 0xFF)
            ka2 = Dsv41Bf16ToMxfp8Args(
                inp_chk.ctypes.data,
                out_fp8_2.ctypes.data,
                out_sc_2.ctypes.data,
                M,
                K,
                Kp,
                K,
                Kp,
                Kp // 32,
                in_bf16,
                flags & ~FLAG_ZERO_SRC,
                0,
                0,
            )
            lib.dsv41_e24a_bf16_to_mxfp8_cpu(ctypes.byref(ka2))
            assert np.array_equal(inp_chk, inp_arr)
            assert np.array_equal(out_fp8, out_fp8_2) and np.array_equal(out_sc, out_sc_2)
        else:
            assert np.array_equal(inp_work, inp_arr)
            if in_bf16:
                inp_bf_z = inp_arr.copy()
                out_fp8_2 = np.full_like(out_fp8, 0xFE)
                out_sc_2 = np.full_like(out_sc, 0xFF)
                ka2 = Dsv41Bf16ToMxfp8Args(
                    inp_bf_z.ctypes.data,
                    out_fp8_2.ctypes.data,
                    out_sc_2.ctypes.data,
                    M,
                    K,
                    Kp,
                    K,
                    Kp,
                    Kp // 32,
                    1,
                    flags | FLAG_ZERO_SRC,
                    0,
                    0,
                )
                lib.dsv41_e24a_bf16_to_mxfp8_cpu(ctypes.byref(ka2))
                assert np.array_equal(inp_bf_z, inp_arr)
                assert np.array_equal(out_fp8, out_fp8_2) and np.array_equal(out_sc, out_sc_2)

        if Kp > K:
            assert np.all(out_fp8[:, K:] == 0)
            assert np.all(out_sc[:, K // 32 :] == E8M0_PAD_CODE)
        if zero_row >= 0:
            assert np.all(out_fp8[zero_row, :] == 0)
            assert np.all(out_sc[zero_row, : K // 32] == E8M0_FLOOR_CODE)
            if Kp > K:
                assert np.all(out_sc[zero_row, K // 32 :] == E8M0_PAD_CODE)
        q_py, s_py = quant_mxfp8_exact(inp_eff)
        assert np.array_equal(out_fp8[:, :K], q_py) and np.array_equal(out_sc[:, : K // 32], s_py)
        e1_deq, e1_q, e1_s = gm.quant(inp_eff, "window")
        assert np.array_equal(out_fp8[:, :K], e1_q) and np.array_equal(out_sc[:, : K // 32], e1_s)
        rel, rl2 = assert_close_e1(name, decode_mxfp8(out_fp8[:, :K], out_sc[:, : K // 32]), e1_deq)
        worst_e1_max = max(worst_e1_max, rel)
        worst_e1_l2 = max(worst_e1_l2, rl2)

        write_fixture(
            args.outdir / f"{name}.bin",
            K_BF16_TO_MXFP8,
            M,
            K,
            Kp,
            0,
            0,
            in_bf16,
            flags,
            0.0,
            seed,
            name,
            [inp_arr.tobytes(), out_fp8.tobytes(), out_sc.tobytes()],
        )
        print(
            f"[CASE] {name:28s} M={M:2d} K={K:4d}->Kp={Kp:4d} bf16={in_bf16} zsrc={int(bool(flags & FLAG_ZERO_SRC))} E1_l2={rl2:.2e} max={rel:.2e} OK"
        )
        n_cases += 1

    print(
        f"[PASS] Generated & E1-verified {n_cases}/24 fixtures in {args.outdir} "
        f"(bit-exact C==NumPy==E1_quant=100%, ZERO_SRC+BF16_guard=OK, "
        f"worst_E1_l2={worst_e1_l2:.2e}, worst_E1_max={worst_e1_max:.2e}, 0xFF_scales=0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
