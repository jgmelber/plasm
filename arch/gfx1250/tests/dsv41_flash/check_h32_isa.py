# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Assemble and model the H32 score wave on the CPU. No device access."""

import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from golden_math import bf, quant
from test_index_pages import ROOT, Mapping, view

LLVM = Path(os.environ.get("LLVM_BIN", "/opt/rocm/llvm/bin"))
BASE = "k_dsv41_index_h32"
MASK = 0xFFFFFFFF


def build(tmp):
    src = ROOT / "kernels"
    obj = tmp / "score.o"
    raw = tmp / (BASE + ".text")
    cmds = [
        [
            LLVM / "llvm-mc",
            "-triple=amdgcn-amd-amdhsa",
            "-mcpu=gfx1250",
            "-filetype=obj",
            src / (BASE + ".s"),
            "-o",
            obj,
        ],
        [LLVM / "llvm-objcopy", "-O", "binary", "--only-section=.text", obj, raw],
        [LLVM / "llvm-objcopy", "-O", "binary", "--only-section=.rodata", obj, tmp / (BASE + ".kd")],
        [os.environ.get("NASM", "nasm"), "-f", "bin", src / (BASE + ".asm"), "-o", tmp / "score.bin"],
    ]
    for cmd in cmds:
        subprocess.run(cmd, cwd=tmp, check=True)
    code = (tmp / "score.bin").read_bytes()
    assert code[256:] == raw.read_bytes()
    kd = (tmp / (BASE + ".kd")).read_bytes()
    assert len(kd) == 64 and code[:64] == kd[:16] + struct.pack("<Q", 256) + kd[24:]
    assert struct.unpack_from("<I", code, 44)[0] == ((len(code) - 256 + 127) // 128) << 4
    assert struct.unpack_from("<III", code) == (0, 0, 16)
    assert struct.unpack_from("<Q", code, 16)[0] == 256
    assert struct.unpack_from("<IIH", code, 48) == (0xC00F0007, 0x84, 0x408)
    listing = subprocess.check_output([LLVM / "llvm-objdump", "--mcpu=gfx1250", "-d", obj], text=True)
    program = {}
    for line in listing.splitlines():
        if "//" not in line:
            continue
        text, addr = line.strip().split("//")
        pc = int(addr.split(":")[0], 16)
        fields = text.strip().split(None, 1)
        rest = fields[1] if len(fields) > 1 else ""
        fields2 = rest.split(" offset:")
        ops = fields2[0].split(", ")
        delta = int(fields2[1], 0) if len(fields2) == 2 else 0
        words = len(addr.split(":")[1].split("<")[0].split())
        program[pc] = (fields[0], ops, delta, pc + 4 * words)
    assert max(program) + 4 == len(code) - 256
    assert len([1 for op, *_ in program.values() if op.startswith("v_wmma")]) == 4
    print("text", len(code) - 256, "bytes", len(program), "instructions")
    check_schedule(program)
    return program


def check_schedule(program):
    """Conservative local scheduling rules for this particular wave.

    Track both paths of conditional branches, including the second row.
    This checks source reuse and minimum spacing, not hardware latency.
    """

    def regs(op):
        if op == "exec_lo":
            return {"exec"}
        if not re.match(r"^[vs](?:\[|[0-9])", op):
            return set()
        a = [int(x) for x in re.findall(r"[0-9]+", op)]
        return {(op[0], n) for n in range(a[0], a[-1] + 1)}

    seen = set()
    paths = [(0, frozenset(), ())]
    while paths:
        key = paths.pop()
        if key in seen:
            continue
        seen.add(key)
        pc, busy, recent = key
        op, a, _, next_pc = program[pc]
        if op == "s_endpgm":
            continue
        if op.startswith(("s_branch", "s_cbranch")):
            distance = ((int(a[0], 0) + 32768) % 65536 - 32768) * 4
            paths.append((next_pc + distance, busy, recent))
            if op == "s_branch":
                continue
        if op == "s_wait_xcnt" and int(a[0], 0) == 0:
            busy = frozenset()
        if op.startswith(("global_load", "global_store")):
            sources = a[1:] if op.startswith("global_load") else a
            busy = busy.union({"exec"}, *(regs(x) for x in sources))
        if op.startswith(("v_", "s_add", "s_mov", "s_sub")):
            writes = regs(a[0])
            if op.startswith("v_permlane16_swap"):
                writes |= regs(a[1])
            assert not busy.intersection(writes), ("VMEM source reuse", hex(pc), op, busy.intersection(writes))
        if op.startswith("v_"):
            consumed = set().union(*(regs(x) for x in a[1:]))
            for product in recent:
                assert not product.intersection(consumed), ("WMMA spacing", hex(pc), op)
            dst = frozenset(regs(a[0])) if op.startswith("v_wmma") else frozenset()
            recent = (*recent[-3:], dst)
        paths.append((next_pc, busy, recent))


def reg(x):
    return int(re.search("[0-9]+", x)[0])


def unpack(rows, scales):
    """Independent E2M1 unpack. Input is [rows,4,4] raw dwords."""
    a = rows.copy().view(np.uint8).reshape(len(rows), 4, 16)
    codes = np.stack([a & 15, a >> 4], -1).reshape(len(rows), 4, 32)
    table = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    exps = scales.copy().view(np.uint8).reshape(len(rows), 4).astype(np.int32) - 127
    assert np.all(exps < 128)
    return np.ldexp(table[codes], exps[..., None]).reshape(len(rows), 128)


def wmma(v, ops):
    # Recover fragments by the matrix instruction's lane map, independent of address generation.
    d, a, b, c, sa, sb = map(reg, ops)
    x = v[a : a + 16].T.copy().reshape(2, 16, 2, 2, 4).transpose(2, 1, 3, 0, 4).reshape(32, 4, 4)
    y = v[b : b + 8].T.copy().reshape(2, 16, 2, 4).transpose(1, 2, 0, 3).reshape(16, 4, 4)
    q = unpack(x, v[sa])
    k = unpack(y, v[sb, :16])
    dots = q @ k.T
    # In a wave, lane L and L+16 own the lower and upper eight heads of each bank.
    out = dots.reshape(2, 2, 8, 16).transpose(0, 2, 1, 3).reshape(16, 32)
    if ops[3] != "0":
        out = out + v[c : c + 16].view(np.float32)
    v[d : d + 16] = out.view(np.uint32)


class Storage:
    def __init__(self):
        self.planes = {}
        self.writes = set()

    def add(self, arr):
        # Each array spans a different simulated address range. Some cross a 32-bit carry.
        base = (len(self.planes) + 1) * 0x400000000 - 128
        if isinstance(arr, bytes):
            buf = np.frombuffer(arr, np.uint32)
        else:
            buf = arr.view(np.uint32).reshape(-1)
        self.planes[base] = buf
        return base

    def access(self, addr, n, store=None):
        for base, buf in self.planes.items():
            if np.all(addr >= base) and np.all(addr <= base + buf.nbytes - n * 4):
                assert np.all((addr - base) % 4 == 0)
                idx = ((addr - base) // 4).astype(np.int64)
                if store is not None:
                    assert len(set(idx.tolist())) == len(idx)
                    for a in addr:
                        assert int(a) not in self.writes
                        self.writes.add(int(a))
                    buf[idx] = store
                    return
                return buf[np.arange(n)[:, None] + idx[None, :]]
        raise AssertionError(("unmapped", addr, n))


def wave(program, memory, args, group):
    # Interpret the subset used by this kernel. Memory operations finish immediately.
    s = [0] * 128
    s[0], s[1], s[117] = args & MASK, args >> 32, group
    v = np.full((128, 32), 0x7FC00000, np.uint32)
    v[0] = np.arange(32, dtype=np.uint32)
    active = np.ones(32, bool)
    vcc = np.zeros(32, bool)
    carry = 0

    def scalar(x):
        if x == "ttmp9":
            return s[117]
        if x.startswith("s"):
            return s[reg(x)]
        return int(x, 0) & MASK

    def pair(x):
        i = reg(x)
        return s[i] + (s[i + 1] << 32)

    def src(x):
        return v[reg(x)] if x.startswith("v") else np.uint32(scalar(x))

    def put(dst, result):
        row = v[reg(dst)]
        np.copyto(row, np.asarray(result, dtype=np.uint32), where=active)

    pc = 0
    for _ in range(8192):
        op, a, off, pc = program[pc]
        d = a[0]
        if op == "s_endpgm":
            return
        if op.startswith("s_wait_") or op in ("s_nop", "v_nop"):
            continue
        if op == "s_mov_b64":
            assert scalar(a[1]) == 0
            s[reg(d) : reg(d) + 2] = [0, 0]
            continue
        if op == "global_prefetch_b8":
            assert pair(a[1]) == 0 and d == "v0"
            continue
        if op.startswith(("s_branch", "s_cbranch")):
            if op == "s_branch" or int(op[-1]) == carry:
                pc += ((int(d, 0) + 32768) % 65536 - 32768) * 4
        elif op.startswith("s_load_b"):
            n = int(op.split("_b")[1]) // 32
            start = reg(d)
            addr = np.array([pair(a[1]) + scalar(a[2]) + off], np.uint64)
            s[start : start + n] = [int(x) for x in memory.access(addr, n)[:, 0]]
        elif op == "s_mov_b32":
            if d == "exec_lo":
                active = (scalar(a[1]) >> np.arange(32) & 1).astype(bool)
            else:
                s[reg(d)] = scalar(a[1])
        elif op.startswith("s_cmp_"):
            x, y = map(scalar, a)
            carry = int({"lt": x < y, "ge": x >= y, "eq": x == y, "lg": x != y}[op.split("_")[2]])
        elif op.startswith("s_"):
            x, y = map(scalar, a[1:])
            if op == "s_add_co_u32" or op == "s_add_co_ci_u32":
                r = x + y + (carry if "_ci_" in op else 0)
                carry = r >> 32
            elif op == "s_sub_co_u32":
                r = x - y
                carry = int(x >= y)
            elif op == "s_mul_i32":
                r = x * y
            elif op == "s_lshl_b32":
                r = x << y
            elif op == "s_lshr_b32":
                r = x >> y
            elif op == "s_and_b32":
                r = x & y
                carry = int(bool(r))
            elif op == "s_or_b32":
                r = x | y
                carry = int(bool(r))
            elif op == "s_cselect_b32":
                r = x if carry else y
            else:
                raise ValueError(op)
            s[reg(d)] = r & MASK
        elif op.startswith("global_load_b"):
            n = int(op.split("_b")[1]) // 32
            addr = src(a[1]).astype(np.uint64) + off
            if a[2] == "off":
                addr += v[reg(a[1]) + 1].astype(np.uint64) << 32
            else:
                addr += pair(a[2])
            assert active.all()
            v[reg(d) : reg(d) + n] = memory.access(addr, n)
        elif op == "global_store_b32":
            addr = src(d)[active].astype(np.uint64) + off + pair(a[2])
            memory.access(addr, 1, src(a[1])[active])
        elif op.startswith("v_mov"):
            put(d, src(a[1]))
        elif op.startswith("v_cmp"):
            x, y = map(src, a[1:])
            vcc = (x < y if "_lt_" in op else x > y) & active
        elif op.startswith("v_cndmask"):
            put(d, np.where(vcc, src(a[2]), src(a[1])))
        elif op.startswith("v_lshlrev_b64"):
            i = reg(a[2])
            r = (v[i].astype(np.uint64) + (v[i + 1].astype(np.uint64) << 32)) << scalar(a[1])
            put(d, r & MASK)
            v[reg(d) + 1] = (r >> 32).astype(np.uint32)
        elif op == "v_mad_co_u64_u32":
            assert active.all()
            base = pair(a[4])
            off64 = src(a[2]).astype(np.uint64) * src(a[3])
            r = off64 + np.uint64(base)
            vcc = r < off64
            put(d, r & MASK)
            v[reg(d) + 1] = (r >> 32).astype(np.uint32)
        elif op.startswith("v_permlane16_swap"):
            assert active.all()
            x, y = map(reg, a)
            v[x, 16:], v[y, :16] = v[y, :16].copy(), v[x, 16:].copy()
        elif op == "v_max_num_f32_dpp":
            assert active.all()
            shift = int(a[2].split("row_xmask:")[1].split()[0])
            x = src(a[1]).view(np.float32)[np.arange(32) ^ shift]
            y = src(a[2]).view(np.float32)
            put(d, np.fmax(x, y).view(np.uint32))
        elif op.startswith("v_pk_"):
            assert active.all()

            def vec2(opnd):
                i = reg(opnd)
                return v[i : i + 2].view(np.float32)

            x, y = map(vec2, a[1:3])
            if op == "v_pk_add_f32":
                r = x + y
            elif op == "v_pk_mul_f32":
                r = x * y
            elif op == "v_pk_fma_f32":
                r = (x.astype(np.float64) * y + vec2(a[3])).astype(np.float32)
            else:
                raise ValueError(op)
            vec2(d)[:] = r
        elif op.startswith("v_add_co"):
            z = src(a[2]).astype(np.uint64) + src(a[3]).astype(np.uint64)
            if "_ci_" in op:
                z += vcc
            put(d, z & MASK)
            vcc = z > MASK
        elif op == "v_wmma_scale_f32_32x16x128_f4":
            assert active.all()
            wmma(v, a)
        elif op == "ds_bpermute_b32":
            put(d, src(a[2])[(src(a[1]) >> 2) & 31])
        elif op.startswith("v_"):
            x, y = map(src, a[1:])
            if op.startswith("v_lshlrev"):
                r = y << x
            elif op.startswith("v_lshrrev"):
                r = y >> x
            elif op.startswith("v_and_"):
                r = x & y
            elif op.startswith("v_or_"):
                r = x | y
            elif op.startswith("v_xor_"):
                r = x ^ y
            elif op.startswith("v_add_nc"):
                r = x + y
            else:
                x, y = x.view(np.float32), y.view(np.float32)
                if op.startswith("v_max_num"):
                    r = np.fmax(x, y)
                elif op.startswith("v_fmac"):
                    r = (x.astype(np.float64) * y + src(d).view(np.float32)).astype(np.float32)
                elif op.startswith("v_add_f32"):
                    r = x + y
                else:
                    raise ValueError(op)
                r = r.view(np.uint32)
            put(d, r)
        else:
            raise ValueError(op)
    raise AssertionError("row loop did not terminate")


def fixture(mem, mapping, rng, ratio, prefix, rows, candidate, page_offset=0):
    ends = np.arange(prefix + 1, prefix + 1 + rows, dtype=np.uint32) // ratio
    n = int(ends[-1])
    pages = (n * ratio + 15) // 16
    capacity = pages + 5
    ids = rng.permutation(capacity).astype(np.uint32)[:pages]
    v = view(ids + np.uint32(page_offset), n, ratio, capacity + page_offset)
    if candidate:
        # Keep a partial newest block first. Block order differs from column order.
        blocks = rng.permutation((n + 7) // 8).astype(np.uint32)
        blocks = np.r_[(n - 1) // 8, blocks[blocks != (n - 1) // 8][:9]].astype(np.uint32)
        tiles = mapping.gather(v, blocks)
        logical = mem.add(np.pad(blocks, (0, -len(blocks) % 8)))
    else:
        blocks = np.arange((n + 7) // 8, dtype=np.uint32)
        tiles, _ = mapping.tiles(v)
        logical = 0

    def q4(shape):
        a = bf(rng.standard_normal((*shape, 4, 32), dtype=np.float32))
        a = np.ldexp(a, rng.integers(-2, 3, size=(*shape, 4, 1)))
        return quant(a.reshape(*shape, 128), "index")

    q, qd, qs = q4((rows, 32))
    k, kd, ks = q4((n,))
    weight = bf(rng.standard_normal((rows, 32), dtype=np.float32) / 64)
    pool = capacity * 16 // ratio
    data = np.zeros((pool, 64), np.uint8)
    scales = np.full((pool, 4), 127, np.uint8)
    r = np.arange(n)
    pos = ids[r * ratio // 16] * (16 // ratio) + r % (16 // ratio)
    data[pos], scales[pos] = kd, ks
    stride = 64 * len(tiles) + 16
    output = np.full((rows, stride), np.nan, np.float32)
    # Model a small populated slice within a large nearly empty physical pool.
    ptrs = [mem.add(a) for a in (qd, qs, weight, data, scales, tiles, output, ends)]
    ptrs[3] -= page_offset * (16 // ratio) * 64
    ptrs[4] -= page_offset * (16 // ratio) * 4
    block_stride = len(tiles) * 8 + 8
    maxima = np.full((rows, block_stride), np.nan, np.float32) if ratio == 1 and not candidate else None
    rec = struct.pack(
        "<9Q4IQ",
        *ptrs,
        logical,
        rows,
        stride * 4,
        len(blocks),
        block_stride * 4,
        mem.add(maxima) if maxima is not None else 0,
    )
    ref = np.full_like(output, -np.inf)
    labels = (blocks[:, None] * 8 + np.arange(8)).reshape(-1)
    for j, end in enumerate(ends):
        col = np.flatnonzero(labels < end)
        live = k[labels[col]]
        ref[j, col] = (np.maximum(q[j] @ live.T, 0) * weight[j, :, None]).sum(0)
    return rec, output, ref, len(tiles), maxima


def main():
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        program = build(d)
        mapping = Mapping(folder)
        rng = np.random.default_rng(124)
        for scenarios in (
            [(1, 126, 6, False), (2, 127, 6, False)],
            [(1, 162, 1, True), (1, 7, 1, False), (1, 65, 1, True)],
            [(2, 0, 6, False), (1, 63, 2, False)],
            [(1, 515, 6, False, 25000000), (2, 1022, 3, False, 25000000), (1, 17001, 1, True, 25000000)],
        ):
            mem = Storage()
            runs = [fixture(mem, mapping, rng, *a) for a in scenarios]
            bits = (max(x[3] for x in runs) - 1).bit_length()
            args = mem.add(struct.pack("<QII", mem.add(b"".join(x[0] for x in runs)), bits, 2**bits - 1))
            for group in range(len(runs) << bits):
                wave(program, mem, args, group)
            for meta, (_, result, ref, tiles, maxima) in zip(scenarios, runs):
                width = 64 * tiles
                assert np.isnan(result[:, width:]).all()
                got = result[:, :width]
                wanted = ref[:, :width]
                np.testing.assert_array_equal(np.isneginf(got), np.isneginf(wanted))
                np.testing.assert_allclose(got, wanted, atol=6e-6, rtol=2e-5)
                if maxima is not None:
                    assert np.isnan(maxima[:, 8 * tiles :]).all()
                    np.testing.assert_array_equal(maxima[:, : 8 * tiles], got.reshape(len(got), -1, 8).max(-1))
                finite = np.isfinite(wanted)
                print(
                    "PASS",
                    meta,
                    "slots",
                    got.size,
                    "valid",
                    finite.sum(),
                    "max error",
                    abs(got[finite] - wanted[finite]).max(),
                )
            assert len(mem.writes) == sum(r.shape[0] * (64 + 8 * (m is not None)) * t for _, r, _, t, m in runs)


if __name__ == "__main__":
    main()
