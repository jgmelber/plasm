# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Run the actual query projection source in a CPU workgroup simulator."""

import ctypes as ct
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from golden_math import FP4, FP8, bf, encode, quant, rms, rotate, rotation_table

ROOT = Path(__file__).resolve().parent


class Record(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ["x", "xs", "w", "ws", "rot", "q", "qs"]] + [
        ("rows", ct.c_uint),
        ("reserved", ct.c_uint),
    ]


def decode(x, scales):
    mag = FP8[x & 127]
    return np.ldexp(np.where(x >= 128, -mag, mag), np.repeat(scales.astype(np.int32) - 127, 32, axis=-1))


class Key(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ["latent", "w", "norm", "rot", "dest", "key", "scale"]] + [
        ("rows", ct.c_uint),
        ("capacity", ct.c_uint),
    ]


class Combined(ct.Structure):
    _fields_ = [
        ("query", Record),
        ("x", ct.c_void_p),
        ("w", ct.c_void_p),
        ("out", ct.c_void_p),
        ("reserved", ct.c_uint64),
    ]


def pack_bf(values):
    buf = np.empty(values.size + 16, dtype=np.uint16)
    off = (-buf.ctypes.data % 32) // 2
    out = buf[off : off + values.size].reshape(values.shape)
    out[...] = bf(values).view(np.uint32) >> 16
    return out


class Fixture:
    def __init__(self, rng, rows):
        # All sums are dyadic and fit in float32 without rounding. This
        # makes any packing, operand, sign, or group error observable.
        codes = np.array([0, 48, 56, 60, 64, 128, 176, 184, 188, 192], np.uint8)
        x = rng.choice(codes, (rows, 1280))
        xs = rng.integers(126, 129, (rows, 40), dtype=np.uint8)
        w = rng.choice(codes, (4096, 1280))
        ws = rng.integers(126, 129, (128, 40), dtype=np.uint8)
        w[128:160] = 0  # Check the scale floor for a zero group.
        if rows == 16:
            x[-1] = 0
        positions = np.array([0, 128, 65535, 65536, 999999, 1048575] + list(range(32601, 32611)))[:rows]
        rot = rotation_table(positions, True)
        raw = bf(decode(x, xs) @ decode(w, np.repeat(ws, 32, axis=0)).T)
        rotated = rotate(raw.reshape(rows, 32, 128), positions, True)
        _, self.q_ref, self.qs_ref = quant(rotated, "index")
        wpack = w.reshape(256, 16, 10, 4, 2, 16).transpose(0, 2, 4, 1, 3, 5).copy()
        self.q = np.full((rows + 2, 32, 64), 0xAD, np.uint8)
        self.qs = np.full((rows + 2, 32, 4), 0xCE, np.uint8)
        self.buf = [x, xs, wpack, ws, rot, self.q[1:-1], self.qs[1:-1]]
        assert all(b.flags.c_contiguous and b.ctypes.data % 16 == 0 for b in self.buf)
        self.record = Record(*(b.ctypes.data for b in self.buf), rows, 0)

    def attach_weights(self, rng):
        rows = self.record.rows
        x = rng.integers(-8, 9, (rows, 5120)).astype(np.float32) / 16
        w = rng.integers(-8, 9, (32, 5120)).astype(np.float32) / 64
        self.weights_ref = bf(x @ w.T) / 64
        self.ax = pack_bf(x)
        self.iww = pack_bf(w)
        self.out = np.full((rows + 2, 32), -321.0, np.float32)
        return Combined(self.record, self.ax.ctypes.data, self.iww.ctypes.data, self.out[1:].ctypes.data, 0)

    def check(self):
        np.testing.assert_array_equal(self.qs[1:-1], self.qs_ref)
        np.testing.assert_array_equal(self.q[1:-1], self.q_ref)
        np.testing.assert_array_equal(self.q[[0, -1]], 0xAD)
        np.testing.assert_array_equal(self.qs[[0, -1]], 0xCE)


class Query(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.lib = cls.build(tmp.name, Record)
        cls.combined = cls.build(tmp.name, Combined)
        cls.keys = cls.build(tmp.name, Key)

    @staticmethod
    def build(directory, record):
        output = Path(directory) / (record.__name__ + ".so")
        flags = {Key: ["-DTEST_IK"], Combined: ["-DTEST_IQW"], Record: []}[record]
        cc = Path(os.environ.get("LLVM_BIN", "/opt/rocm/llvm/bin")) / "clang++"
        subprocess.run(
            [
                cc,
                *flags,
                "-O3",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-psabi",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                ROOT / "index_q_cpu.cpp",
                "-o",
                output,
            ],
            check=True,
        )
        lib = ct.CDLL(str(output))
        lib.simulate.argtypes = [ct.POINTER(record), ct.c_uint, ct.c_uint]
        lib.convert.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint]
        lib.simulate.restype = lib.convert.restype = None
        return lib

    def test_e2m1(self):
        v = (np.arange(0x7F80, dtype=np.uint32) << 16).view(np.float32)
        mid = (FP4[1:] + FP4[:-1]) / 2
        vals = np.concatenate(
            [
                v,
                mid,
                np.nextafter(mid, np.float32(0)),
                np.nextafter(mid, np.float32(8)),
                np.arange(0, 8, 2.0**-14, dtype=np.float32),
            ]
        )
        vals = np.concatenate([vals, -vals])
        out = np.empty(len(vals), np.uint8)
        self.lib.convert(vals.ctypes.data, out.ctypes.data, len(vals))
        np.testing.assert_array_equal(out, encode(vals, FP4))

    def test_projection(self):
        rng = np.random.default_rng(1652)
        cases = [Fixture(rng, r) for r in (1, 6, 12, 16)]
        args = (Record * len(cases))(*(f.record for f in cases))
        self.assertEqual(ct.sizeof(Record), 64)
        self.lib.simulate(args, 0, 128 * len(cases))
        for case in cases:
            with self.subTest(rows=case.record.rows):
                case.check()

    def test_keys(self):
        rng = np.random.default_rng(311)
        rows_list = [1, 2, 3, 6, 7, 8]
        cap = 47
        data = np.full((cap + 2, 64), 0x9E, np.uint8)
        scale = np.full((cap + 2, 4), 0xAB, np.uint8)
        expected, scales = data.copy(), scale.copy()
        destinations = rng.permutation(cap).astype(np.uint32)
        destinations[3] = cap
        destinations[8] = 0xFFFFFFFF
        args = (Key * (len(rows_list) + 2))()
        self.assertEqual(ct.sizeof(Key), 64)
        keep = []
        offset = 0
        for g, rows in enumerate(rows_list):
            x = rng.integers(-4, 5, (rows, 512)).astype(np.float32) / 8
            w = rng.integers(-4, 5, (128, 512)).astype(np.float32) / 32
            norm = rng.integers(-16, 17, 128).astype(np.float32) / 16
            if rows == 8:
                x[0] = 0
            positions = (np.arange(rows) + (0, 7, 63, 65534, 32765, 500000)[g]) * (1 + g % 2)
            dest = destinations[offset : offset + rows]
            offset += rows
            rotated = rotate(rms(bf(x @ w.T), norm), positions, True)
            _, packed, raw = quant(rotated, "index")
            for i, idx in enumerate(dest):
                if idx < cap:
                    expected[1 + idx], scales[1 + idx] = packed[i], raw[i]
            buffers = [
                pack_bf(x),
                pack_bf(w),
                pack_bf(norm),
                rotation_table(positions, True),
                dest,
                data[1:],
                scale[1:],
            ]
            keep.extend(buffers)
            args[g] = Key(*(b.ctypes.data for b in buffers), rows, cap)
        args[-1].rows = 9
        self.keys.simulate(args, 0, len(args))
        np.testing.assert_array_equal(scale, scales)
        np.testing.assert_array_equal(data, expected)

    def test_combined(self):
        rng = np.random.default_rng(5243)
        cases = [Fixture(rng, r) for r in (1, 3, 6, 12, 15, 16)]
        args = (Combined * len(cases))(*(f.attach_weights(rng) for f in cases))
        self.assertEqual(ct.sizeof(Combined), 96)
        self.combined.simulate(args, 0, 160 * len(cases))
        for case in cases:
            with self.subTest(rows=case.record.rows):
                case.check()
                np.testing.assert_array_equal(case.out[1:-1], case.weights_ref)
                np.testing.assert_array_equal(case.out[[0, -1]], -321.0)
        # Invalid row counts must return before touching any data pointer.
        invalid = (Combined * 2)()
        invalid[1].query.rows = 17
        self.combined.simulate(invalid, 0, 320)


if __name__ == "__main__":
    unittest.main()
