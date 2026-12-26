# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU loader panel-packing and Mirage ROCjitsu tests for MXFP8 split-K GEMM kernels."""

import ctypes
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD, in_mirage_session

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
T4_BUILD = BUILD / "t4"


def _f32_to_bf16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def _load_packer_lib(td: Path):
    asm = td / "pack_wrap.asm"
    obj = td / "pack_wrap.o"
    so = td / "libpack.so"
    asm.write_text(
        "bits 64\nsection .text\n"
        "%define MM_CHUNK_PREFILL 1\n"
        '%include "moe_pack.inc"\n'
        "global pack_dense_weights_strided, pack_expert_scales_strided\n"
    )
    subprocess.run(
        ["nasm", "-f", "elf64", "-Wall", "-Werror", f"-I{HERE}/", str(asm), "-o", str(obj)],
        check=True,
    )
    subprocess.run(["cc", "-shared", "-o", str(so), str(obj)], check=True)
    lib = ctypes.CDLL(str(so))
    for name in ("pack_dense_weights_strided", "pack_expert_scales_strided"):
        fn = getattr(lib, name)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        fn.restype = None
    return lib


def test_loader_mxfp8_panel_packer_layout():
    """Verify moe_pack.inc pack_dense_weights_strided and pack_expert_scales_strided match target panels."""
    rng = np.random.default_rng(202601)
    N, K_full, K_shard = 64, 2048, 512
    w_full = rng.integers(0, 255, size=(N, K_full), dtype=np.uint8)
    s_full = rng.integers(120, 134, size=(N, K_full // 32), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as td:
        lib = _load_packer_lib(Path(td))
        for rank in range(4):
            w_sub = np.ascontiguousarray(w_full[:, rank * K_shard : (rank + 1) * K_shard])
            s_sub = np.ascontiguousarray(s_full[:, rank * (K_shard // 32) : (rank + 1) * (K_shard // 32)])
            w_out = np.zeros(N * K_shard, dtype=np.uint8)
            s_out = np.zeros(N * (K_shard // 32), dtype=np.uint8)
            lib.pack_dense_weights_strided(
                w_out.ctypes.data,
                w_full.ctypes.data + rank * K_shard,
                K_shard,
                N,
                K_full,
            )
            lib.pack_expert_scales_strided(
                s_out.ctypes.data,
                s_full.ctypes.data + rank * (K_shard // 32),
                K_shard // 32,
                N,
                K_full // 32,
            )
            w_ref = w_sub.reshape(N // 16, 16, K_shard // 32, 32).transpose(0, 2, 1, 3).reshape(-1)
            s_ref = s_sub.reshape(N // 16, 16, K_shard // 128, 4).transpose(0, 2, 1, 3).reshape(-1)
            np.testing.assert_array_equal(w_out, w_ref)
            np.testing.assert_array_equal(s_out, s_ref)


def test_rocjitsu_test_skips_without_mirage(monkeypatch):
    """Ensure the ROCjitsu test skips outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    with pytest.raises(pytest.skip.Exception):
        test_mxfp8_split_packed_wide_and_guards_rocjitsu()


def test_mxfp8_split_packed_wide_and_guards_rocjitsu():
    """Verify loader-packed 32-col wide linear, 16-col M=8 verify, SwiGLU gate+up,
    UNROLL=2 K=6144 guard + parity, and row-major non-multiple-of-16 M=28 tail guard."""
    if not in_mirage_session():
        pytest.skip("Requires a Mirage ROCjitsu session")

    rng = np.random.default_rng(202602)
    M_pad, N_g, K_g = 48, 64, 2048
    x_g = np.zeros((M_pad, 6144), dtype=np.uint16)
    x_g[:, :K_g] = _f32_to_bf16(rng.standard_normal((M_pad, K_g)).astype(np.float32) * 0.25)
    w1 = rng.integers(0, 127, size=(N_g, K_g), dtype=np.uint8)
    s1 = rng.integers(124, 130, size=(N_g, K_g // 32), dtype=np.uint8)
    w2 = rng.integers(0, 127, size=(N_g, K_g), dtype=np.uint8)
    s2 = rng.integers(124, 130, size=(N_g, K_g // 32), dtype=np.uint8)

    w1_pk = np.zeros_like(w1).reshape(-1)
    s1_pk = np.zeros_like(s1).reshape(-1)
    w2_pk = np.zeros_like(w2).reshape(-1)
    s2_pk = np.zeros_like(s2).reshape(-1)
    with tempfile.TemporaryDirectory() as td:
        lib = _load_packer_lib(Path(td))
        lib.pack_dense_weights_strided(w1_pk.ctypes.data, w1.ctypes.data, K_g, N_g, K_g)
        lib.pack_expert_scales_strided(s1_pk.ctypes.data, s1.ctypes.data, K_g // 32, N_g, K_g // 32)
        lib.pack_dense_weights_strided(w2_pk.ctypes.data, w2.ctypes.data, K_g, N_g, K_g)
        lib.pack_expert_scales_strided(s2_pk.ctypes.data, s2.ctypes.data, K_g // 32, N_g, K_g // 32)

    with RocjitsuKFD() as kfd:
        k_lin_t4 = kfd.load_kernel(T4_BUILD / "k_gemm_mxfp8_linear_t4.bin")
        k_lin8_t4 = kfd.load_kernel(T4_BUILD / "k_gemm_mxfp8_linear8_t4.bin")
        k_gate_t4 = kfd.load_kernel(T4_BUILD / "k_gemm_mxfp8_gate_t4.bin")
        k_gate8_t4 = kfd.load_kernel(T4_BUILD / "k_gemm_mxfp8_gate8_t4.bin")
        k_lin_rm = kfd.load_kernel(T4_BUILD / "k_gemm_mxfp8_linear_packed_t4.bin")

        b_x = kfd.alloc(x_g.nbytes)
        b_w1, b_s1 = kfd.alloc(w1.nbytes), kfd.alloc(s1.nbytes)
        b_w2, b_s2 = kfd.alloc(w2.nbytes), kfd.alloc(s2.nbytes)
        b_y48 = kfd.alloc(M_pad * 6144 * 2)
        b_y16 = kfd.alloc(16 * 6144 * 2)
        b_y8 = kfd.alloc(8 * 6144 * 2)

        b_x.write_bytes(x_g.tobytes())
        b_w1.write_bytes(w1_pk.tobytes())
        b_s1.write_bytes(s1_pk.tobytes())
        b_w2.write_bytes(w2_pk.tobytes())
        b_s2.write_bytes(s2_pk.tobytes())

        # 32-column wide packed linear at non-pow2 M=48 vs M=16 slices
        ka_l48 = struct.pack("<QQQQIIII", b_y48.va, b_w1.va, b_s1.va, b_x.va, N_g, K_g, M_pad, 0)
        kfd.dispatch(k_lin_t4, ka_l48, grid_x=(N_g // 32) * (M_pad // 16) * 256, block_x=256, lds_bytes=16384)
        got_l48 = np.frombuffer(b_y48.read_bytes(M_pad * 6144 * 2), dtype=np.uint16).reshape(M_pad, 6144)[:, :N_g]
        for blk in range(3):
            ka_l16 = struct.pack("<QQQQIIII", b_y16.va, b_w1.va, b_s1.va, b_x.va + blk * 16 * 6144 * 2, N_g, K_g, 16, 0)
            kfd.dispatch(k_lin_t4, ka_l16, grid_x=(N_g // 32) * 256, block_x=256, lds_bytes=16384)
            ref_l16 = np.frombuffer(b_y16.read_bytes(16 * 6144 * 2), dtype=np.uint16).reshape(16, 6144)[:, :N_g]
            np.testing.assert_array_equal(got_l48[blk * 16 : (blk + 1) * 16], ref_l16)

        # Exact M=8 packed verify linear matches rows 0..7 of M=48 wide linear
        ka_l8 = struct.pack("<QQQQIIII", b_y8.va, b_w1.va, b_s1.va, b_x.va, N_g, K_g, 8, 0)
        kfd.dispatch(k_lin8_t4, ka_l8, grid_x=(N_g // 16) * 256, block_x=256, lds_bytes=8192)
        got_l8 = np.frombuffer(b_y8.read_bytes(8 * 6144 * 2), dtype=np.uint16).reshape(8, 6144)[:, :N_g]
        np.testing.assert_array_equal(got_l8, got_l48[:8])

        # Packed SwiGLU gate+up at M=48 vs M=16 slices
        ka_g48 = struct.pack("<QQQQQQIIII", b_y48.va, b_w1.va, b_s1.va, b_w2.va, b_s2.va, b_x.va, N_g, K_g, M_pad, 0)
        kfd.dispatch(k_gate_t4, ka_g48, grid_x=(N_g // 16) * (M_pad // 16) * 256, block_x=256, lds_bytes=16384)
        got_g48 = np.frombuffer(b_y48.read_bytes(M_pad * 6144 * 2), dtype=np.uint16).reshape(M_pad, 6144)[:, :N_g]
        ka_g16 = struct.pack("<QQQQQQIIII", b_y16.va, b_w1.va, b_s1.va, b_w2.va, b_s2.va, b_x.va, N_g, K_g, 16, 0)
        kfd.dispatch(k_gate_t4, ka_g16, grid_x=(N_g // 16) * 256, block_x=256, lds_bytes=16384)
        ref_g16 = np.frombuffer(b_y16.read_bytes(16 * 6144 * 2), dtype=np.uint16).reshape(16, 6144)[:, :N_g]
        np.testing.assert_array_equal(got_g48[:16], ref_g16)

        # gate8 (UNROLL=2) rejects K!=6144 without writing, and matches gate_t4 bit-exact at K=6144
        b_y8.write_bytes(np.full((8, 6144), 0xBEEF, dtype=np.uint16).tobytes())
        ka_g8_bad = struct.pack("<QQQQQQIIII", b_y8.va, b_w1.va, b_s1.va, b_w2.va, b_s2.va, b_x.va, N_g, K_g, 8, 0)
        kfd.dispatch(k_gate8_t4, ka_g8_bad, grid_x=(N_g // 16) * 256, block_x=256, lds_bytes=16384)
        assert np.all(np.frombuffer(b_y8.read_bytes(8 * 6144 * 2), dtype=np.uint16) == 0xBEEF)

        N_g6, K_g6 = 32, 6144
        x_g6 = _f32_to_bf16(rng.standard_normal((16, K_g6)).astype(np.float32) * 0.25)
        w1_6 = rng.integers(0, 127, size=(N_g6, K_g6), dtype=np.uint8)
        s1_6 = rng.integers(124, 130, size=(N_g6, K_g6 // 32), dtype=np.uint8)
        w2_6 = rng.integers(0, 127, size=(N_g6, K_g6), dtype=np.uint8)
        s2_6 = rng.integers(124, 130, size=(N_g6, K_g6 // 32), dtype=np.uint8)
        w1_6pk, s1_6pk = np.zeros(N_g6 * K_g6, dtype=np.uint8), np.zeros(N_g6 * (K_g6 // 32), dtype=np.uint8)
        w2_6pk, s2_6pk = np.zeros(N_g6 * K_g6, dtype=np.uint8), np.zeros(N_g6 * (K_g6 // 32), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            lib = _load_packer_lib(Path(td))
            lib.pack_dense_weights_strided(w1_6pk.ctypes.data, w1_6.ctypes.data, K_g6, N_g6, K_g6)
            lib.pack_expert_scales_strided(s1_6pk.ctypes.data, s1_6.ctypes.data, K_g6 // 32, N_g6, K_g6 // 32)
            lib.pack_dense_weights_strided(w2_6pk.ctypes.data, w2_6.ctypes.data, K_g6, N_g6, K_g6)
            lib.pack_expert_scales_strided(s2_6pk.ctypes.data, s2_6.ctypes.data, K_g6 // 32, N_g6, K_g6 // 32)
        b_xg6 = kfd.alloc(x_g6.nbytes)
        b_w16, b_s16 = kfd.alloc(w1_6pk.nbytes), kfd.alloc(s1_6pk.nbytes)
        b_w26, b_s26 = kfd.alloc(w2_6pk.nbytes), kfd.alloc(s2_6pk.nbytes)
        b_xg6.write_bytes(x_g6.tobytes())
        b_w16.write_bytes(w1_6pk.tobytes())
        b_s16.write_bytes(s1_6pk.tobytes())
        b_w26.write_bytes(w2_6pk.tobytes())
        b_s26.write_bytes(s2_6pk.tobytes())
        ka_g16_6 = struct.pack(
            "<QQQQQQIIII", b_y16.va, b_w16.va, b_s16.va, b_w26.va, b_s26.va, b_xg6.va, N_g6, K_g6, 16, 0
        )
        kfd.dispatch(k_gate_t4, ka_g16_6, grid_x=(N_g6 // 16) * 256, block_x=256, lds_bytes=16384)
        ref_g6 = np.frombuffer(b_y16.read_bytes(16 * 6144 * 2), dtype=np.uint16).reshape(16, 6144)[:8, :N_g6]
        ka_g8_6 = struct.pack(
            "<QQQQQQIIII", b_y8.va, b_w16.va, b_s16.va, b_w26.va, b_s26.va, b_xg6.va, N_g6, K_g6, 8, 0
        )
        kfd.dispatch(k_gate8_t4, ka_g8_6, grid_x=(N_g6 // 16) * 256, block_x=256, lds_bytes=16384)
        got_g8 = np.frombuffer(b_y8.read_bytes(8 * 6144 * 2), dtype=np.uint16).reshape(8, 6144)[:, :N_g6]
        np.testing.assert_array_equal(got_g8, ref_g6)

        # Compare packed wide linear against unpacked row-major reference
        b_w1.write_bytes(w1.tobytes())
        b_s1.write_bytes(s1.tobytes())
        b_x.write_bytes(x_g[:, :K_g].tobytes())
        ka_rm = struct.pack("<QQQQIIII", b_y48.va, b_w1.va, b_s1.va, b_x.va, N_g, K_g, M_pad, 0)
        kfd.dispatch(k_lin_rm, ka_rm, grid_x=(N_g // 16) * (M_pad // 16) * 256, block_x=256, lds_bytes=8192)
        ref_rm = np.frombuffer(b_y48.read_bytes(M_pad * N_g * 2), dtype=np.uint16).reshape(M_pad, N_g)
        np.testing.assert_array_equal(got_l48, ref_rm)

        # Non-multiple-of-16 M=28 guard: rows 28..31 must remain untouched (0xBEEF)
        M_pk = 28
        x_pk = np.full((32, K_g), 0x7FC0, dtype=np.uint16)
        x_pk[:M_pk] = _f32_to_bf16(rng.standard_normal((M_pk, K_g)).astype(np.float32) * 0.25)
        y_init = np.full((32, N_g), 0xBEEF, dtype=np.uint16)
        b_xpk, b_ypk = kfd.alloc(x_pk.nbytes), kfd.alloc(y_init.nbytes)
        b_xpk.write_bytes(x_pk.tobytes())
        b_ypk.write_bytes(y_init.tobytes())
        ka_pk28 = struct.pack("<QQQQIIII", b_ypk.va, b_w1.va, b_s1.va, b_xpk.va, N_g, K_g, M_pk, 0)
        kfd.dispatch(k_lin_rm, ka_pk28, grid_x=(N_g // 16) * 2 * 256, block_x=256, lds_bytes=8192)
        got_pk = np.frombuffer(b_ypk.read_bytes(32 * N_g * 2), dtype=np.uint16).reshape(32, N_g)
        assert np.all(got_pk[M_pk:] == 0xBEEF)
