# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Generate and check the Llama-3 kernel harness buffers."""

import argparse
import struct
from pathlib import Path

import numpy as np

BASE = 500_000.0
DIM = 128
POSITIONS = [0, 19, 127, 255]
SLICES = [(0, 128256, 0), (6000, 122256, 6000), (18000, 110256, 18000), (0, 7, 498), (7, 31, 30100), (4095, 2, 124001)]
ROWS = 8
BLOCKS = 14336 // 32
RANKS = [1, 2, 4, 8]
WEIGHT = np.dtype([("scale", "<f2"), ("qs", "i1", 32)])
ACTIVATION = np.dtype([("scale", "<f4"), ("sum", "<f4"), ("qs", "i1", 32)])


def generate(path):
    rng = np.random.default_rng(1201)
    header = bytearray(1536)
    factors = np.linspace(1, 8, DIM // 2, dtype="<f4")
    header[: factors.nbytes] = factors.tobytes()
    for index, position in enumerate(POSITIONS):
        angles = np.full(DIM // 2, BASE ** (-2 / DIM), dtype="<f4")
        angles[0] = position
        start = 512 + index * angles.nbytes
        header[start : start + angles.nbytes] = np.multiply.accumulate(angles).tobytes()
    qkv = rng.normal(size=(12, DIM)).astype("<f4")
    logits = rng.normal(size=128256).astype("<f4")
    logits[:7] = -np.inf
    logits[7:38] = -1e35
    logits[[63, 95, 8192, 16384]] = 21
    logits[4095:4097] = [-0.0, 0.0]
    logits[-1] = 19
    weights = np.empty((ROWS, BLOCKS), dtype=WEIGHT)
    activation = np.zeros(BLOCKS, dtype=ACTIVATION)
    for data in (weights, activation):
        data["scale"] = rng.uniform(0.001, 0.05, data.shape)
        data["qs"] = rng.integers(-127, 128, data["qs"].shape, dtype=np.int8)
    activation["sum"] = activation["scale"] * activation["qs"].sum(-1)
    matrices = [weights.reshape(ROWS, ranks, -1).transpose(1, 0, 2) for ranks in RANKS]
    path.write_bytes(
        header
        + qkv.tobytes()
        + logits.tobytes()
        + activation.tobytes()
        + b"".join(matrix.tobytes() for matrix in matrices)
    )


def rotate(pairs, position, factors):
    theta = position * BASE ** (-np.arange(0, DIM, 2) / DIM) / factors
    cosine, sine = np.cos(theta), np.sin(theta)
    even, odd = pairs[:, ::2], pairs[:, 1::2]
    result = np.empty_like(pairs)
    result[:, ::2] = even * cosine - odd * sine
    result[:, 1::2] = even * sine + odd * cosine
    return result


def tree_sum(values):
    while values.shape[-1] > 1:
        values = values[..., ::2] + values[..., 1::2]
    return values[..., 0]


def check_projection(inputs, outputs):
    activation = np.frombuffer(inputs, ACTIVATION, BLOCKS)
    weights = np.frombuffer(inputs, WEIGHT, ROWS * BLOCKS, activation.nbytes).reshape(ROWS, BLOCKS)
    scales = weights["scale"].astype(np.float32) * activation["scale"]
    products = weights["qs"].astype(np.int32) * activation["qs"]
    terms = (products.sum(-1) * scales).reshape(ROWS, 8, -1)
    lanes = np.zeros((ROWS, 8, 32), dtype=np.float32)
    for offset in range(0, terms.shape[2], 32):
        step = terms[:, :, offset : offset + 32]
        lanes[:, :, : step.shape[2]] += step
    leaves = tree_sum(lanes)
    all_rows = np.frombuffer(outputs, "<f4").reshape(sum(RANKS), ROWS)
    for ranks in RANKS:
        actual = all_rows[ranks - 1 : 2 * ranks - 1].T
        expected = tree_sum(leaves.reshape(ROWS, ranks, -1))
        np.testing.assert_array_equal(actual.view("<u4"), expected.view("<u4"))
        np.testing.assert_array_equal(tree_sum(actual).view("<u4"), all_rows[0].view("<u4"))
        print(f"PASS projection ranks={ranks} rows={ROWS} partials and sum exact")


def check(inputs, outputs):
    factors = np.frombuffer(inputs, "<f4", DIM // 2)
    qkv = np.frombuffer(inputs, "<f4", 12 * DIM, 1536).reshape(12, DIM)
    logits = np.frombuffer(inputs, "<f4", 128256, 1536 + qkv.nbytes)
    queries = np.frombuffer(outputs, "<f4", 4 * qkv.size).reshape(4, 12, DIM)
    cache = np.frombuffer(outputs, "<f4", 2 * 257 * 2 * DIM, queries.nbytes).reshape(2, 257, 2, DIM)
    unused = np.ones(257, dtype=bool)
    unused[POSITIONS] = False
    np.testing.assert_array_equal(cache[:, unused].view("<u4"), 0x7FC00000)
    for index, position in enumerate(POSITIONS):
        ref = rotate(qkv[:10], position, factors)
        got = np.concatenate((queries[index, :8], cache[0, position]))
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-4)
        np.testing.assert_array_equal(cache[1, position], qkv[10:])
        np.testing.assert_array_equal(queries[index, 8:], qkv[8:])
        print(f"PASS rope_kv pos={position} max_abs={np.max(np.abs(got - ref)):.3e}, V exact")

    start_pairs = queries.nbytes + cache.nbytes
    end_pairs = start_pairs + 8 * len(SLICES)
    pairs = outputs[start_pairs:end_pairs]
    for index, (start, count, first_id) in enumerate(SLICES):
        winner = int(np.argmax(logits[start : start + count]))
        expected = struct.pack("<fI", logits[start + winner], first_id + winner)
        actual = pairs[index * 8 : index * 8 + 8]
        if actual != expected:
            raise ValueError(f"argmax {index}: {actual.hex()} != {expected.hex()}")
        print(f"PASS argmax n={count} id={first_id + winner}, value exact")
    check_projection(inputs[1536 + qkv.nbytes + logits.nbytes :], outputs[end_pairs:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gen", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = args.build_dir / "test_inputs.bin"
    if args.gen:
        args.build_dir.mkdir(exist_ok=True, parents=True)
        generate(inputs)
    else:
        check(inputs.read_bytes(), (args.build_dir / "test_outputs.bin").read_bytes())


if __name__ == "__main__":
    main()
