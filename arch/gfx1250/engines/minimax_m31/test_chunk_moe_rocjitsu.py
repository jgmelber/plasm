# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU ROCjitsu checks for variable-row routed expert tiles."""

import os
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD, in_mirage_session

BUILD = Path(os.environ.get("MINIMAX_DSPARK_BUILD", Path(__file__).resolve().parent / "build")) / "large"
_tp_flag = BUILD.parent / ".tp_experts"
TP_EXPERTS = _tp_flag.exists() and _tp_flag.read_text().strip() == "1"
EXPERTS = 128 if TP_EXPERTS else 32
INTER = 768 if TP_EXPERTS else 3072
REVERSE = (0x6000 if TP_EXPERTS else 0x5000) // 4


def _require_mirage():
    if not in_mirage_session() or "librocjitsu" not in os.environ.get("LD_PRELOAD", ""):
        pytest.skip("Run in the in-process ROCjitsu emulator")


def test_rocjitsu_tests_skip_without_mirage(monkeypatch):
    """Ensure chunk-MoE ROCjitsu tests skip outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    with pytest.raises(pytest.skip.Exception):
        _require_mirage()


@pytest.fixture(scope="module")
def kfd():
    _require_mirage()
    if not (BUILD / "k_moe_group_chunk.bin").exists():
        pytest.skip("Build the chunk kernels first")
    with RocjitsuKFD(expected_arch="gfx1250") as emulator:
        yield emulator


def make_routes(rows, case):
    rng = np.random.default_rng(rows)
    ids = np.full((rows, 16), -1, np.int32)
    if case == "all":
        ids[:, :4] = [31, 0, 7, 29]
    elif case == "random":
        x = np.stack([rng.choice(128, 4, replace=False) for _ in range(rows)])
        ids[:, :4] = np.where(x >= 32, -1, x)
    elif case == "dense":
        ids[:, :4] = np.stack([rng.choice(EXPERTS, 4, replace=False) for _ in range(rows)])
    return ids


def check_plan(kfd, ids):
    rows = len(ids)
    waves = (rows + 31) // 32
    k = kfd.load_kernel(BUILD / "k_moe_group_chunk.bin")
    xb = kfd.alloc(ids.nbytes)
    xb.write_array(ids)
    sentinel = np.uint32(0xABCDDCBA)
    out = kfd.alloc(40960)
    out.write_array(np.full(10240, sentinel, dtype=np.uint32))
    kfd.dispatch(
        k,
        struct.pack("<2Q2IQ", out.va, xb.va, rows, waves, 0),
        grid_x=waves * 32,
        block_x=waves * 32,
        lds_bytes=17408 if TP_EXPERTS else 4096,
    )
    result = out.read_array(np.uint32, 10240)
    rev = np.full((rows, 4), -1, np.int32)
    pairs = tiles = 0
    for e in range(EXPERTS):
        r, s = np.where(ids[:, :4] == e)
        for first in range(0, len(r), 16):
            idx = r[first : first + 16]
            slots = s[first : first + 16]
            tile = result[16 * (tiles + 1) : 16 * (tiles + 2)]
            assert (tile[0], tile[1], tile[5]) == (e, len(idx), pairs)
            np.testing.assert_array_equal(tile[8:].view(np.uint16)[: len(idx)], idx)
            rev[idx, slots] = pairs + np.arange(len(idx))
            pairs += len(idx)
            tiles += 1
    assert tuple(result[:2]) == (tiles, pairs)
    assert tiles <= (4 * rows + EXPERTS * 15) // 16
    np.testing.assert_array_equal(result[REVERSE : REVERSE + 4 * rows].view(np.int32).reshape(rows, 4), rev)
    assert np.all(result[REVERSE + 4 * rows :] == sentinel)
    assert np.all(result[16 * (tiles + 1) : REVERSE] == sentinel)
    return out, rev


@pytest.mark.parametrize("rows", [1, 8, 17, 31, 32, 33, 64, 73, 128, 255, 256, 511, 1024])
@pytest.mark.parametrize("case", ["random", "all", "dense", "empty"])
def test_chunk_plan(kfd, rows, case):
    check_plan(kfd, make_routes(rows, case))


def test_chunk_expert_chain(kfd):
    """Two full tiles plus a tail with wide source IDs and compact destinations."""
    from test_grouped_moe_rocjitsu import (
        _bf16_to_f32,
        _f32_to_bf16,
        _make_mxfp4_expert,
        _swiglu_oai_ref,
    )

    def upload(arr):
        b = kfd.alloc(arr.nbytes)
        b.write_array(arr)
        return b

    def check_close(actual, expected):
        x = _bf16_to_f32(actual)
        assert np.linalg.norm(x - expected) < 0.003 * np.linalg.norm(expected)

    rng = np.random.default_rng(303)
    rows = 1024
    sel = np.linspace(0, rows - 1, num=33, dtype=int)
    slots = np.arange(len(sel)) % 4
    ids = make_routes(rows, "empty")
    ids[sel, slots] = 0
    plan, _ = check_plan(kfd, ids)
    x = np.zeros((rows, 6144), np.uint16)
    x[sel] = _f32_to_bf16(rng.normal(0, 0.3, (len(sel), 6144)))
    xb = upload(x)
    gate, sg, wg = _make_mxfp4_expert(rng, INTER, 6144, 113, 121)
    up, su, wu = _make_mxfp4_expert(rng, INTER, 6144, 113, 121)
    down, sd, wd = _make_mxfp4_expert(rng, 6144, INTER, 113, 121)
    g, gs, u, us, d, ds = map(upload, (gate, sg, up, su, down, sd))
    guard = np.uint16(0xA5A5)
    gub = upload(np.full((len(sel) + 1, INTER), guard, np.uint16))
    db = upload(np.full((len(sel) + 1, 6144), guard, np.uint16))
    for name, cols, block, lds, ptrs in [
        ("k_moe_w4a16", INTER, 128, 8192, (gub.va, g.va, gs.va, u.va, us.va, xb.va)),
        (
            "k_moe_w4a16_dn",
            6144,
            64 if TP_EXPERTS else 128,
            0 if TP_EXPERTS else 4096,
            (db.va, d.va, ds.va, 0, 0, gub.va),
        ),
    ]:
        kfd.dispatch(
            kfd.load_kernel(BUILD / (name + ".bin")),
            struct.pack("<8Q", *ptrs, plan.va, 0),
            grid_x=4 * (cols // 16) * (32 if lds == 0 else 128),
            block_x=block,
            lds_bytes=lds,
        )
    gu = gub.read_array(np.uint16, (len(sel) + 1, INTER))
    partial = db.read_array(np.uint16, (len(sel) + 1, 6144))
    assert np.all(gu[-1] == guard) and np.all(partial[-1] == guard)
    xf = _bf16_to_f32(x[sel])
    check_close(gu[:-1], _swiglu_oai_ref(xf @ wg.T, xf @ wu.T))
    check_close(partial[:-1], _bf16_to_f32(gu[:-1]) @ wd.T)
    weights = np.zeros((rows, 16), np.float32)
    weights[sel, slots] = 0.5
    wb = upload(weights)
    out = upload(x)
    kfd.dispatch(
        kfd.load_kernel(BUILD / "k_moe_fold.bin"),
        struct.pack("<4Q", out.va, db.va, plan.va, wb.va),
        grid_x=rows * 12 * 128,
        block_x=128,
    )
    x[sel] = _f32_to_bf16(xf + 0.5 * _bf16_to_f32(partial[:-1]))
    np.testing.assert_array_equal(out.read_array(np.uint16, x.shape), x)


def test_chunk_saturated_plan(kfd):
    """Every expert wastes 15 slots. Check the last reverse index and the entire fold grid."""
    ids = make_routes(1024, "empty")
    # Give each expert 1 mod 16 pairs while keeping each row's winners distinct.
    repeats, extra = divmod((4096 - EXPERTS) // 16, EXPERTS)
    slots = np.concatenate((np.tile(np.arange(EXPERTS), 16 * repeats + 1), np.tile(np.arange(extra), 16)))
    ids[:, :4] = slots.reshape(-1, 4)
    plan, rev = check_plan(kfd, ids)
    assert tuple(plan.read_array(np.uint32, 2)) == ((4096 + 15 * EXPERTS) // 16, 4096)
    assert rev.max() == 4095
    # Each local pair contributes two random values. Check both ends of each row.
    partial = kfd.alloc(4096 * 6144 * 2, zero=True)
    from test_grouped_moe_rocjitsu import _bf16_to_f32, _f32_to_bf16

    values = _f32_to_bf16(np.random.default_rng(42).normal(size=(4096, 2)))
    packed = np.zeros((4096, 6144), np.uint16)
    packed[:, [0, -1]] = values
    partial.write_array(packed)
    weights = kfd.alloc(1024 * 16 * 4)
    weights.write_array(np.ones((1024, 16), np.float32))
    out = kfd.alloc(1024 * 6144 * 2, zero=True)
    kfd.dispatch(
        kfd.load_kernel(BUILD / "k_moe_fold.bin"),
        struct.pack("<4Q", out.va, partial.va, plan.va, weights.va),
        grid_x=1024 * 12 * 128,
        block_x=128,
    )
    actual = out.read_array(np.uint16, (1024, 6144))
    expected = _f32_to_bf16(_bf16_to_f32(values[rev]).sum(axis=1))
    np.testing.assert_array_equal(actual[:, [0, -1]], expected)
    assert np.all(actual[:, 1:-1] == 0)


@pytest.mark.parametrize("name", ["group_chunk", "w4a16", "w4a16_dn", "fold"])
def test_chunk_scalar_loads(name):
    """Check the straight-line argument and plan loads, including write-after-write hazards."""
    listing = BUILD / f"k_moe_{name}.bin.verify"
    if not listing.is_file():
        pytest.skip("Run make chunk-kernels to generate the disassembly")

    def registers(text):
        result = set()
        for first, last, single in re.findall(r"\bs(?:\[(\d+):(\d+)\]|(\d+))", text):
            if single:
                result.add(int(single))
            else:
                result.update(range(int(first), int(last) + 1))
        return result

    # These kernels drain KMCNT completely before using a load result.
    # The planner also recycles two registers from the argument load.
    pending = set()
    loads = 0
    for line in listing.read_text().splitlines():
        op = line.split("//", 1)[0].strip()
        if op.startswith("s_wait_kmcnt ") and int(op.split()[1], 0) == 0:
            pending.clear()
        assert not pending.intersection(registers(op)), op
        if op.startswith("s_load_"):
            dest = registers(op.split(",", 1)[0])
            assert dest
            pending.update(dest)
            loads += 1
    assert loads and not pending
