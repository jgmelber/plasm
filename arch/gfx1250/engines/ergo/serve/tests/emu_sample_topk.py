#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU functional emulator for k_cb_lmhead_sample_topk_ergo (disassembly-driven).
Interprets the llvm-objdump listing (32 Wave32s, exec masks, LDS, barriers) and
compares against a numpy reference. Logic only: no timing, no hazards, exact
exp2/division instead of v_exp_f32/v_rcp_f32. ~1 min for all cases.
  nasm -f bin -I toolchain/isa/ .../k_cb_lmhead_sample_topk_ergo.asm -o /tmp/s.bin
  python3 toolchain/verify/amdgpu.py --arch gfx1250 --objdump \
      /opt/rocm/llvm/bin/llvm-objdump --skip-desc 256 /tmp/s.bin > /tmp/s.dis
  python3 emu_sample_topk.py /tmp/s.dis"""

import re
import struct
import sys

import numpy as np

with open(sys.argv[1]) as _f:
    dis = _f.read().splitlines()
INS = []  # (addr, mnem, ops, target)
for ln in dis:
    m = re.match(r"\s+([a-z_0-9]+)\s*(.*?)\s*//\s*([0-9A-F]+):", ln)
    if not m:
        continue
    mn, ops, addr = m.group(1), m.group(2), int(m.group(3), 16)
    tgt = re.search(r"<samp\+0x([0-9a-f]+)>", ln)
    INS.append((addr, mn, ops, int(tgt.group(1), 16) if tgt else None))
ADDR2IDX = {a: i for i, (a, _, _, _) in enumerate(INS)}


def split_ops(ops):
    out, depth, cur = [], 0, ""
    for ch in ops:
        if ch == "[":
            depth += 1
        if ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


PROG = []
for addr, mn, ops, tgt in INS:
    o = split_ops(ops)
    off = 0
    o2 = []
    for x in o:
        mo = re.search(r"offset:(\d+)", x)
        if mo:
            off = int(mo.group(1))
            x = re.sub(r"\s*offset:\d+", "", x).strip()
            if not x:
                continue
        o2.append(x)
    PROG.append((mn, o2, off, ADDR2IDX.get(tgt) if tgt is not None else None))


def f2u(f):
    return np.float32(f).view(np.uint32)


def u2f(u):
    return np.uint32(u).view(np.float32)


class Mem:
    def __init__(self):
        self.bufs = []

    def add(self, base, arr):
        self.bufs.append((base, arr.view(np.uint8).reshape(-1)))

    def find(self, a, n):
        for base, b in self.bufs:
            if base <= a and a + n <= base + b.size:
                return b, a - base
        raise RuntimeError("bad address %x" % a)

    def rd32(self, a):
        b, o = self.find(a, 4)
        return int(b[o : o + 4].view(np.uint32)[0])

    def wr32(self, a, v):
        b, o = self.find(a, 4)
        b[o : o + 4].view(np.uint32)[0] = v


class Wave:
    def __init__(s, wid, wg):
        s.s = [0] * 128
        s.v = np.zeros((128, 32), np.uint32)
        s.exec = 0xFFFFFFFF
        s.vcc = 0
        s.scc = 0
        s.pc = 0
        s.done = False
        s.wait = False
        s.v[0] = np.arange(32, dtype=np.uint32) + 32 * wid
        s.wg = wg


def run_wg(mem, ka, wg_id, nwaves=32):
    lds = np.zeros(1536 // 4, np.uint32)
    waves = [Wave(i, wg_id) for i in range(nwaves)]
    for w in waves:
        w.s[0] = ka & 0xFFFFFFFF
        w.s[1] = ka >> 32

    def sval(w, x):
        if x == "ttmp9":
            return wg_id
        if x == "vcc_lo":
            return w.vcc
        if x == "exec_lo":
            return w.exec
        if x.startswith("s"):
            return w.s[int(x[1:])]
        if x.startswith("0x"):
            return int(x, 16)
        if x in ("1.0", "-1.0", "0.5", "2.0"):
            return int(f2u(float(x)))
        return int(x) & 0xFFFFFFFF

    def vsrc(w, x):
        if x.startswith("v"):
            return w.v[int(x[1:])].copy()
        return np.full(32, sval(w, x), np.uint32)

    def lanes(w):
        return np.array([(w.exec >> l) & 1 for l in range(32)], bool)

    def vwrite(w, d, val):
        r = int(d[1:])
        m = lanes(w)
        w.v[r][m] = val.astype(np.uint32)[m] if isinstance(val, np.ndarray) else val

    def sw(w, d, val):
        val &= 0xFFFFFFFF
        if d == "exec_lo":
            w.exec = val
        elif d == "vcc_lo":
            w.vcc = val
        else:
            w.s[int(d[1:])] = val

    def regrange(x):
        m = re.match(r"([sv])\[(\d+):(\d+)\]", x)
        return m.group(1), int(m.group(2)), int(m.group(3))

    def step(w):
        mn, o, off, tgt = PROG[w.pc]
        w.pc += 1
        if mn == "s_nop" or mn.startswith("s_wait_") or mn == "s_barrier_signal":
            return
        if mn == "s_barrier_wait":
            w.wait = True
            return
        if mn == "s_endpgm":
            w.done = True
            return
        if mn == "s_branch":
            w.pc = tgt
            return
        if mn == "s_cbranch_scc0":
            if w.scc == 0:
                w.pc = tgt
            return
        if mn == "s_cbranch_scc1":
            if w.scc == 1:
                w.pc = tgt
            return
        if mn == "s_cbranch_execz":
            if w.exec == 0:
                w.pc = tgt
            return
        if mn.startswith("s_load_b") and mn != "s_load_b32":
            _k, a0, a1 = regrange(o[0])
            _, b0, _ = regrange(o[1])
            base = w.s[b0] | (w.s[b0 + 1] << 32)
            base += int(o[2], 0)
            for i in range(a1 - a0 + 1):
                w.s[a0 + i] = mem.rd32(base + 4 * i)
            return
        if mn == "s_load_b32":
            _, b0, _ = regrange(o[1])
            base = w.s[b0] | (w.s[b0 + 1] << 32)
            w.s[int(o[0][1:])] = mem.rd32(base + int(o[2], 0))
            return
        if mn.startswith("s_"):
            if mn == "s_mov_b32":
                sw(w, o[0], sval(w, o[1]))
                return
            if mn == "s_and_saveexec_b32":
                old = w.exec
                sw(w, o[0], old)
                w.exec = old & sval(w, o[1])
                w.scc = int(w.exec != 0)
                return
            a, b = sval(w, o[1]), sval(w, o[2]) if len(o) > 2 else None
            if mn.startswith("s_cmp"):
                a, b = sval(w, o[0]), sval(w, o[1])
                w.scc = int({"s_cmp_eq_u32": a == b, "s_cmp_lt_u32": a < b}[mn])
                return
            if mn == "s_add_co_u32":
                r = a + b
                w.scc = int(r >> 32)
                sw(w, o[0], r)
                return
            if mn == "s_add_co_ci_u32":
                r = a + b + w.scc
                w.scc = int(r >> 32)
                sw(w, o[0], r)
                return
            if mn == "s_sub_co_u32":
                r = a - b
                w.scc = int(r < 0)
                sw(w, o[0], r)
                return
            if mn == "s_mul_i32":
                sw(w, o[0], a * b)
                return
            if mn == "s_mul_hi_u32":
                sw(w, o[0], (a * b) >> 32)
                return
            if mn == "s_lshl_b32":
                r = (a << (b & 31)) & 0xFFFFFFFF
                w.scc = int(r != 0)
                sw(w, o[0], r)
                return
            if mn == "s_lshr_b32":
                r = a >> (b & 31)
                w.scc = int(r != 0)
                sw(w, o[0], r)
                return
            if mn == "s_and_b32":
                r = a & b
                w.scc = int(r != 0)
                sw(w, o[0], r)
                return
            raise NotImplementedError(mn)
        if mn == "v_readfirstlane_b32":
            src = vsrc(w, o[1])
            l = (w.exec & -w.exec).bit_length() - 1 if w.exec else 0
            sw(w, o[0], int(src[l]))
            return
        if mn.startswith("v_cmp"):
            a, b = vsrc(w, o[1]), vsrc(w, o[2])
            if "_f32" in mn:
                a, b = a.view(np.float32), b.view(np.float32)
            r = {"gt": a > b, "lt": a < b, "eq": a == b}[mn.split("_")[2]] & lanes(w)
            w.vcc = int(sum(int(x) << i for i, x in enumerate(r)))
            return
        if mn == "v_cndmask_b32_e32":
            a, b = vsrc(w, o[1]), vsrc(w, o[2])
            m = np.array([(w.vcc >> l) & 1 for l in range(32)], bool)
            vwrite(w, o[0], np.where(m, b, a))
            return
        if mn.startswith("v_"):
            srcs = [vsrc(w, x) for x in o[1:]]
            f = [x.view(np.float32) for x in srcs]
            with np.errstate(all="ignore"):
                if mn == "v_mov_b32_e32":
                    r = srcs[0]
                elif mn == "v_and_b32_e32":
                    r = srcs[0] & srcs[1]
                elif mn == "v_xor_b32_e32":
                    r = srcs[0] ^ srcs[1]
                elif mn == "v_lshlrev_b32_e32":
                    r = srcs[1] << (srcs[0] & 31)
                elif mn == "v_lshrrev_b32_e32":
                    r = srcs[1] >> (srcs[0] & 31)
                elif mn == "v_add_nc_u32_e32":
                    r = srcs[0] + srcs[1]
                elif mn == "v_add_f32_e32":
                    r = (f[0] + f[1]).view(np.uint32)
                elif mn == "v_sub_f32_e32":
                    r = (f[0] - f[1]).view(np.uint32)
                elif mn == "v_mul_f32_e32":
                    r = (f[0] * f[1]).view(np.uint32)
                elif mn == "v_exp_f32_e32":
                    r = np.exp2(f[0]).astype(np.float32).view(np.uint32)
                elif mn == "v_rcp_f32_e32":
                    r = (np.float32(1.0) / f[0]).view(np.uint32)
                else:
                    raise NotImplementedError(mn)
            vwrite(w, o[0], r.astype(np.uint32))
            return
        if mn == "ds_bpermute_b32":
            addr = vsrc(w, o[1])
            src = vsrc(w, o[2])
            vwrite(w, o[0], src[(addr >> 2) & 31])
            return
        if mn == "ds_store_b32":
            addr = vsrc(w, o[0])
            d = vsrc(w, o[1])
            for l in range(32):
                if (w.exec >> l) & 1:
                    lds[(int(addr[l]) + off) // 4] = d[l]
            return
        if mn == "ds_load_b32":
            addr = vsrc(w, o[1])
            r = np.array([lds[(int(addr[l]) + off) // 4] for l in range(32)], np.uint32)
            vwrite(w, o[0], r)
            return
        if mn == "global_load_b128":
            _, d0, _ = regrange(o[0])
            va = vsrc(w, o[1])
            _, s0, _ = regrange(o[2])
            base = w.s[s0] | (w.s[s0 + 1] << 32)
            for l in range(32):
                if (w.exec >> l) & 1:
                    a = base + int(va[l]) + off
                    for i in range(4):
                        w.v[d0 + i][l] = mem.rd32(a + 4 * i)
            return
        if mn == "global_store_b32":
            va = vsrc(w, o[0])
            d = vsrc(w, o[1])
            _, s0, _ = regrange(o[2])
            base = w.s[s0] | (w.s[s0 + 1] << 32)
            for l in range(32):
                if (w.exec >> l) & 1:
                    mem.wr32(base + int(va[l]) + off, int(d[l]))
            return
        raise NotImplementedError(mn)

    n_steps = 0
    while True:
        live = [w for w in waves if not w.done]
        if not live:
            break
        progressed = False
        for w in live:
            if w.wait:
                continue
            while not w.done and not w.wait:
                step(w)
                n_steps += 1
            progressed = True
        live = [w for w in waves if not w.done]
        if live and all(w.wait for w in live):
            for w in live:
                w.wait = False
        elif not progressed:
            raise RuntimeError("deadlock")
    return n_steps


def run_kernel(logits, temps, vocab_offset, K, row_stride_elems=65536):
    R = logits.shape[0]
    mem = Mem()
    LB, TB, CB, SB, KB = 0x10000000, 0x20000000, 0x30000000, 0x40000000, 0x50000000
    cand = np.full(R * K * 2, 0xDEADBEEF, np.uint32)
    stats = np.full(R * 2, 0xDEADBEEF, np.uint32)
    ka = np.zeros(16, np.uint32)
    struct.pack_into(
        "<QQQQIIIIIIQ", ka.view(np.uint8), 0, LB, TB, CB, SB, row_stride_elems * 4, 65536, vocab_offset, R, K, 0, 0
    )
    mem.add(LB, logits.astype(np.float32))
    mem.add(TB, temps.astype(np.float32))
    mem.add(CB, cand)
    mem.add(SB, stats)
    mem.add(KB, ka)
    for r in range(R):
        run_wg(mem, KB, r)
    c = cand.reshape(R, K, 2)
    return c[:, :, 0].view(np.float32), c[:, :, 1], stats.reshape(R, 2).view(np.float32)


def ref(logits, temps, vocab_offset, K):
    R = logits.shape[0]
    out = []
    for r in range(R):
        T = np.float32(temps[r])
        s = (np.float32(1.0) / T) if T > np.float32(1e-4) else np.float32(1.0)
        y = logits[r, :65536].astype(np.float32) * s
        m = y.max()
        Z = np.exp(y.astype(np.float64) - m).sum()
        order = np.argsort(-y, kind="stable")[:K]
        out.append((y[order], order + vocab_offset, m, Z))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    cases = []
    L = (rng.standard_normal((3, 65536)) * 3).astype(np.float32)
    cases.append(("random T=1/0.7/0, K=64, voff=3*65536", L, np.array([1.0, 0.7, 0.0], np.float32), 3 * 65536, 64))
    L2 = np.zeros((1, 65536), np.float32)
    L2[0, 77] = 5
    L2[0, 60000] = 4
    L2[0, 1234] = 6
    cases.append(("ties zeros K=7", L2, np.array([1.0], np.float32), 0, 7))
    L3 = (rng.standard_normal((1, 65536))).astype(np.float32)
    t = 37
    cols = [c * 4096 + 4 * t + q for c in range(16) for q in range(4)]
    L3[0, cols] = 20 + rng.random(64).astype(np.float32)
    cases.append(("top-64 in one thread, K=64", L3, np.array([1.3], np.float32), 65536, 64))
    L4 = (rng.standard_normal((1, 65536)) * 2).astype(np.float32)
    cases.append(("K=1", L4, np.array([0.9], np.float32), 0, 1))
    ok = True
    for name, Lg, T, voff, K in cases:
        cy, cid, st = run_kernel(Lg, T, voff, K)
        rr = ref(Lg, T, voff, K)
        for r, (ry, rid, rm, rZ) in enumerate(rr):
            e_y = np.array_equal(cy[r], ry)
            e_id = np.array_equal(cid[r], rid.astype(np.uint32))
            e_m = st[r, 0] == rm
            zrel = abs(float(st[r, 1]) - rZ) / rZ
            good = e_y and e_m and zrel < 1e-5 and (e_id or name.startswith("ties"))
            if name.startswith("ties"):
                good = good and set(cid[r][:3].tolist()) == {1234, 77, 60000} and list(cid[r][:3]) == [1234, 77, 60000]
            ok &= good
            print(
                "%-40s row %d: y %s id %s m %s Zrel %.2e  %s"
                % (name, r, e_y, e_id, e_m, zrel, "OK" if good else "FAIL")
            )
            if not good:
                print("  got ids", cid[r][:8], "ref", rid[:8])
                print("  got y", cy[r][:8], "ref", ry[:8])
    print("ALL OK" if ok else "FAILURES")
