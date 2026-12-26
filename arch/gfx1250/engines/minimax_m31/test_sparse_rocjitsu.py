# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run SPX sparse attention in the CPU ROCjitsu emulator with wait checking."""

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from tests.rocjitsu.harness import RocjitsuKFD, in_mirage_session

BUILD = Path(os.environ.get("MINIMAX_VERIFY8_BUILD", Path(__file__).resolve().parent / "build"))


def _require_mirage():
    if not in_mirage_session() or "librocjitsu" not in os.environ.get("LD_PRELOAD", ""):
        pytest.skip("Run inside Mirage with the in-process ROCjitsu emulator")


def test_rocjitsu_tests_skip_without_mirage(monkeypatch):
    """Ensure sparse attention ROCjitsu tests skip outside a Mirage session without opening /dev/kfd."""
    monkeypatch.delenv("MIRAGE_SESSION", raising=False)
    with pytest.raises(pytest.skip.Exception):
        _require_mirage()


def test_gqa_heads_vgpr_allocation_bounds():
    """Ensure k_gqa_heads.bin RSRC1 allocates 192..256 VGPRs across descriptor granule changes."""
    path = BUILD / "k_gqa_heads.bin"
    if not path.exists():
        pytest.skip("Build with make SPX_TP4=1 BF16_ACT=1 sparse-gqa-kernels")
    (rsrc1,) = struct.unpack_from("<I", path.read_bytes(), 48)
    allocated = ((rsrc1 & 0x3F) + 1) * 16
    assert 192 <= allocated <= 256, (
        f"k_gqa_heads.bin RSRC1 allocates {allocated} VGPRs (expected 192..256; "
        "update GFX1250_KERNEL_DESC VGPR argument when descriptor granule changes)"
    )


@pytest.fixture(scope="module")
def emulator():
    _require_mirage()
    if not (BUILD / ".spx_tp4").exists() or (BUILD / ".spx_tp4").read_text().strip() != "1":
        pytest.skip("Build with SPX_TP4=1")
    with RocjitsuKFD(expected_arch="gfx1250") as kfd:
        yield kfd


def unpack(x):
    return (x.astype(np.uint32) << 16).view(np.float32) if x.dtype == np.uint16 else x


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("chunk_gqa", [False, True])
def test_sparse_transition(emulator, rows, chunk_gqa):
    """Compare cold, forward and backward transitions with a direct NumPy oracle."""
    kfd = emulator
    bf16 = (BUILD / ".bf16_act").read_text().strip() == "1"
    if chunk_gqa and not (
        bf16 and (BUILD / ".chunk_gqa").exists() and (BUILD / ".chunk_gqa").read_text().strip() == "1"
    ):
        pytest.skip("Build with SPX_TP4=1 CHUNK_GQA=1")
    dtype = np.dtype(np.uint16 if bf16 else np.float32)
    rng = np.random.default_rng(42)

    def upload(shape):
        x = rng.standard_normal(shape).astype(np.float32)
        if bf16:
            x = (x.view(np.uint32) >> 16).astype(np.uint16)
        buf = kfd.alloc(x.nbytes)
        buf.write_array(x)
        return buf, unpack(x)

    q, qr = upload((rows, 6144))
    k, kr = upload((2176, 128))
    v, vr = upload((2176, 128))
    iq, iqr = upload((rows, 6144))
    ik, ikr = upload((2176, 128))
    out = kfd.alloc(rows * 6144 * dtype.itemsize)
    partial = kfd.alloc(rows * 64 * 16 * 528)
    scores = kfd.alloc(rows * 8192 * 4)
    ids = kfd.alloc(rows * 16 * 4)
    status = kfd.alloc(4)
    status.zero()
    suffix = "_prefill" if rows == 8 else ""
    score, select, decode, merge = [
        kfd.load_kernel(BUILD / f"k_{name}{suffix}.bin")
        for name in ("index_score", "index_topk", "gqa_decode", "gqa_merge")
    ]
    if chunk_gqa:
        decode = kfd.load_kernel(BUILD / "k_gqa_heads.bin")
        merge = kfd.load_kernel(BUILD / "k_gqa_merge_chunk.bin")
        meta = kfd.alloc(rows * 16)
    # Reuse the same argument storage and partials on both sides of position 2048.
    for pos in [2048 - rows, 2048, 2080, 2176 - rows, 2048 - rows]:
        completed = pos // 128
        splits = pos // 32 + 1 if completed < 16 else 61 + pos % 128 // 32
        args = struct.pack(
            "<4Q4I6Q",
            out.va,
            q.va,
            k.va,
            v.va,
            pos,
            16,
            1,
            splits,
            partial.va,
            ids.va,
            iq.va,
            ik.va,
            scores.va,
            status.va,
        )
        groups = completed if completed >= 16 else 1
        if bf16:
            kfd.dispatch(score, args, grid_x=groups * 256, block_x=256, lds_bytes=512)
            kfd.dispatch(select, args, grid_x=rows * 512, block_x=512, lds_bytes=29696)
        else:
            kfd.dispatch(score, args, grid_x=rows * groups * 256, block_x=256, lds_bytes=32)
            kfd.dispatch(select, args, grid_x=rows * 256, block_x=256, lds_bytes=64)
        if chunk_gqa:
            meta.write_array(np.array([[pos + r, 0, completed, splits] for r in range(rows)], dtype=np.uint32))
            args = struct.pack(
                "<9Q6I",
                out.va,
                q.va,
                k.va,
                v.va,
                partial.va,
                ids.va,
                meta.va,
                0,
                status.va,
                8,
                16,
                1,
                splits,
                6144 * 2,
                0,
            )
        kfd.dispatch(
            decode,
            args,
            grid_x=rows * splits * (1 if chunk_gqa else 16) * 32,
            block_x=32,
            lds_bytes=8192 if chunk_gqa else 0,
        )
        kfd.dispatch(merge, args, grid_x=rows * 16 * 32, block_x=32)
        assert status.read_array(np.uint32, 1)[0] == 0
        result = unpack(out.read_array(dtype, rows * 6144)).reshape(rows, -1)
        for row in range(rows):
            idx = np.arange(pos + row + 1)
            if completed >= 16:
                ref = (ikr[:2048] @ iqr[row, :128]).reshape(16, 128).max(1)
                got = scores.read_array(np.float32, rows * 8192).reshape(rows, -1)
                np.testing.assert_allclose(got[row, :16], ref, atol=1e-4)
                expected = np.r_[np.argsort(-ref)[:15], 16]
                np.testing.assert_array_equal(ids.read_array(np.uint32, rows * 16).reshape(rows, -1)[row], expected)
                idx = idx[np.isin(idx // 128, expected)]
            z = qr[row, :2048].reshape(16, 128).astype(np.float64) @ kr[idx].T / np.sqrt(128)
            prob = np.exp(z - z.max(axis=1, keepdims=True))
            ref = prob @ vr[idx] / prob.sum(axis=1, keepdims=True)
            err = np.linalg.norm(ref.ravel() - result[row, :2048]) / np.linalg.norm(ref)
            assert err < (0.003 if bf16 else 1e-5)


def test_gqa_heads_causal_tails(emulator):
    """Exercise all split lengths and verify FP32 partials before the merge."""
    if not (BUILD / "k_gqa_heads.bin").exists():
        pytest.skip("Build with SPX_TP4=1 CHUNK_GQA=1")
    kfd = emulator
    rng = np.random.default_rng(22)
    positions = np.arange(64, dtype=np.uint32)
    rows, heads, grid = len(positions), 16, 3
    stride = 6144

    def upload(values):
        buf = kfd.alloc(values.nbytes)
        buf.write_array(values)
        return buf

    def bf16(shape):
        x = rng.standard_normal(shape, dtype=np.float32)
        return (x.view(np.uint32) >> 16).astype(np.uint16)

    q = bf16((rows, stride))
    keys = bf16((256, 128))
    values = bf16((256, 128))
    # Map logical block zero to the second physical page. Poison the first.
    keys[:128] = values[:128] = 0x7FC0
    page = upload(np.array([1], dtype=np.uint32))
    meta = np.zeros((rows, 4), dtype=np.uint32)
    meta[:, 0] = positions
    meta[:, 3] = positions // 32 + 1
    qbuf, kbuf, vbuf, metadata = map(upload, (q, keys, values, meta))
    sentry = np.uint16(0xDEAD)
    out = upload(np.full_like(q, sentry))
    shape = (rows, grid, heads, 132)
    partial = upload(np.full(shape, np.nan, dtype=np.float32))
    args = struct.pack(
        "<9Q6I",
        out.va,
        qbuf.va,
        kbuf.va,
        vbuf.va,
        partial.va,
        0,
        metadata.va,
        page.va,
        0,
        rows,
        heads,
        1,
        grid,
        2 * stride,
        1,
    )
    kfd.dispatch(
        kfd.load_kernel(BUILD / "k_gqa_heads.bin"),
        args,
        grid_x=rows * grid * 32,
        block_x=32,
        lds_bytes=8192,
    )
    states = partial.read_array(np.float32, shape)
    kfd.dispatch(kfd.load_kernel(BUILD / "k_gqa_merge_chunk.bin"), args, grid_x=rows * heads * 32, block_x=32)
    got = out.read_array(np.uint16, q.shape)
    assert np.all(got[:, heads * 128 :] == sentry)
    k, v = unpack(keys[128:]), unpack(values[128:])
    for row in range(rows):
        qrow = unpack(q[row, : heads * 128]).reshape(heads, 128)
        scores = qrow @ k[: row + 1].T * np.float32(128**-0.5)
        prob = np.exp(scores - scores.max(1, keepdims=True))
        ref = prob @ v[: row + 1] / prob.sum(1, keepdims=True)
        result = unpack(got[row, : heads * 128]).reshape(heads, 128)
        assert np.linalg.norm(result - ref) < 0.003 * np.linalg.norm(ref)
        if row < 32:
            # Single-split rows bypass the partial buffer.
            assert np.isnan(states[row]).all()
            continue
        for split in range(2):
            span = slice(32 * split, min(row + 1, 32 * (split + 1)))
            local = scores[:, span]
            maximum = local.max(1)
            weight = np.exp(local - maximum[:, None])
            state = states[row, split]
            np.testing.assert_allclose(state[:, 128], maximum, atol=2e-6)
            np.testing.assert_allclose(state[:, 129], weight.sum(1), atol=1e-5)
            np.testing.assert_allclose(state[:, :128], weight @ v[span], atol=4e-5)
        assert np.all(states[row, 2, :, :128] == 0)
        assert np.all(states[row, 2, :, 128] < -1e28)
        assert np.all(states[row, 2, :, 129] == 0)


def test_chunk_merge_split_counts(emulator):
    """Exercise every refill and tail length, with NaNs beyond the active splits."""
    if not (BUILD / ".chunk_gqa").exists() or (BUILD / ".chunk_gqa").read_text().strip() != "1":
        pytest.skip("Build with CHUNK_GQA=1")
    if (BUILD / ".bf16_act").read_text().strip() != "1":
        pytest.skip("Chunk merge uses BF16 outputs")
    rows = splits = 64
    meta = np.zeros((rows, 4), dtype=np.uint32)
    meta[:, 3] = np.arange(1, splits + 1)
    rng = np.random.default_rng(34)
    states = rng.standard_normal((rows, splits, 132)).astype(np.float32)
    states[:, :, 129] = 1 + np.abs(states[:, :, 129])
    expected = np.empty((rows, 128), dtype=np.float32)
    for row, n in enumerate(meta[:, 3]):
        states[row, n:] = np.nan
        active = states[row, :n]
        weights = np.exp(active[:, 128] - active[:, 128].max())
        expected[row] = (weights @ active[:, :128]) / (weights @ active[:, 129])

    partial = emulator.alloc(states.nbytes)
    partial.write_array(states)
    metadata = emulator.alloc(meta.nbytes)
    metadata.write_array(meta)
    sentinel = np.full((rows, 128), 0xA5A5, dtype=np.uint16)
    out = emulator.alloc(sentinel.nbytes)
    out.write_array(sentinel)
    kernel = emulator.load_kernel(BUILD / "k_gqa_merge_chunk.bin")
    args = struct.pack("<9Q6I", out.va, 0, 0, 0, partial.va, 0, metadata.va, 0, 0, rows, 1, 1, splits, 256, 0)
    emulator.dispatch(kernel, args, grid_x=rows * 32, block_x=32, lds_bytes=0)
    actual = out.read_array(np.uint16, rows * 128).reshape(rows, 128)
    # With one split, attention has already written the final output.
    np.testing.assert_array_equal(actual[0], sentinel[0])
    np.testing.assert_allclose(unpack(actual[1:]), expected[1:], rtol=0.004, atol=2e-6)


def test_gqa_heads_and_merge_padded_slot_guard(emulator):
    """Verify k_gqa_heads.bin + k_gqa_merge_chunk.bin match NumPy FP32 softmax on contiguous
    layout (block_table == 0, seq_slot == 0) and preserve inactive padded rows (seq_slot == -1)."""
    if not (BUILD / "k_gqa_heads.bin").exists():
        pytest.skip("Build with SPX_TP4=1 CHUNK_GQA=1")
    kfd = emulator
    rng = np.random.default_rng(877502)
    pos, n_q, head_dim = 127, 16, 128

    def bf16(shape):
        x = rng.standard_normal(shape, dtype=np.float32) * 0.2
        return (x.view(np.uint32) >> 16).astype(np.uint16)

    q_bf16 = bf16((2, 6144))
    k_bf16 = bf16((pos + 1, head_dim))
    v_bf16 = bf16((pos + 1, head_dim))

    q_f32 = unpack(q_bf16[0, : n_q * head_dim]).reshape(n_q, head_dim)
    k_f32 = unpack(k_bf16)
    v_f32 = unpack(v_bf16)
    logits = (q_f32 @ k_f32.T) * (1.0 / np.sqrt(128.0))
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=-1, keepdims=True)
    ref_f32 = probs @ v_f32

    n_splits = (pos >> 5) + 1
    b_q = kfd.alloc(q_bf16.nbytes)
    b_q.write_array(q_bf16)
    b_k = kfd.alloc(k_bf16.nbytes)
    b_k.write_array(k_bf16)
    b_v = kfd.alloc(v_bf16.nbytes)
    b_v.write_array(v_bf16)
    b_blk = kfd.alloc(2 * 64)
    b_blk.write_array(np.zeros(32, dtype=np.uint32))
    b_part = kfd.alloc(2 * n_q * n_splits * 528)
    b_status = kfd.alloc(64)
    b_status.zero()
    b_out = kfd.alloc(q_bf16.nbytes)
    b_out.write_array(np.full(q_bf16.shape, 0xBEEF, dtype=np.uint16))

    meta = np.array([[pos, 0, 0, n_splits], [0xFFFFFFFF, 0xFFFFFFFF, 0, 1]], dtype=np.uint32)
    b_meta = kfd.alloc(meta.nbytes)
    b_meta.write_array(meta)

    ka = struct.pack(
        "<9Q6I",
        b_out.va,
        b_q.va,
        b_k.va,
        b_v.va,
        b_part.va,
        b_blk.va,
        b_meta.va,
        0,
        b_status.va,
        2,
        n_q,
        1,
        n_splits,
        6144 * 2,
        0,
    )
    kfd.dispatch(kfd.load_kernel(BUILD / "k_gqa_heads.bin"), ka, grid_x=2 * n_splits * 32, block_x=32, lds_bytes=8192)
    kfd.dispatch(kfd.load_kernel(BUILD / "k_gqa_merge_chunk.bin"), ka, grid_x=2 * n_q * 32, block_x=32, lds_bytes=0)

    out_bf16 = b_out.read_array(np.uint16, q_bf16.shape)
    out_f32 = unpack(out_bf16[0, : n_q * head_dim]).reshape(n_q, head_dim)
    assert float(np.max(np.abs(out_f32 - ref_f32))) < 1.5e-2
    assert np.all(out_bf16[1, : n_q * head_dim] == 0xBEEF)
