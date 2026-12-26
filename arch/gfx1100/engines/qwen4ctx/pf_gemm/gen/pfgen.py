#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""pfgen.py - generator for the qwen4 chunked-prefill matrix kernels on gfx1151 (RDNA 3.5, wave32).

Writes LLVM AMDGPU assembly (llvm-mc -mcpu=gfx1151) for every pf_* kernel and a manifest
(pf_manifest.json) with each kernel's kernarg layout, grid, block, LDS and register budget.
The same .s text is what pfemu.py interprets in the CPU tests, so the emulated program and the
assembled program are one text.

Math (all iu8 kernels): Y[m][n] = sum_blocks dx[m,b] * dw[n,b] * sum_k qx[m,k] * qw[k,n]  (+ min terms)
  - activations: Plasm's Q8_1 blocks {f32 d, f32 s = d*sum(q), int8 q[32]} (40 B / 32 values), the
    format Plasm's decode path already feeds every quantized GEMV (k_quant_q8_1, fused epilogues);
  - weights: the in-memory ggml blocks (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS), decoded to int8 in
    registers, never rounded; integer dot products exact (v_wmma_i32_16x16x16_iu8);
  - per-32 (Q6_K: per-16) block scales applied in f32 in the epilogue of each block.
bf16 kernels (router, PLE, indexer): f32 activations split x = hi + lo (two bf16, truncation;
|x - hi - lo| <= 2^-16 |x|), bf16 weights exact, v_wmma_f32_16x16x16_bf16 twice, f32 accumulate.

WMMA operand layout (gfx11 wave32; GPUOpen "How to accelerate AI applications on RDNA 3 using WMMA",
LLVM test/MC/AMDGPU/gfx11_asm_wmma.s, VOP3PInstructions.td neg_lo table):
  A 16x16: lane l (and l+16, replicated) holds row l%16; VGPR v holds k = 4v..4v+3 (iu8) / 2v,2v+1 (bf16)
  B 16x16: lane l (and l+16) holds column l%16; same k packing
  D 16x16 (i32/f32): VGPR v, lane l holds row 2v + l/16, column l%16
  iu8: neg_lo[0]/[1] = 1 means A/B are signed (sext), 0 unsigned (zext).
"""

import json
import os
import sys
from pathlib import Path

# ----------------------------------------------------------------------------------------------
# Model shapes and formats
# ----------------------------------------------------------------------------------------------
FMT = {
    # qk: values per block, bb: bytes per block, sb: B signed, sub: values per scale,
    # mn: has a min term, piece: loader piece bytes, bk: K per LDS chunk
    "Q4_0": {"qk": 32, "bb": 18, "sb": True, "sub": 32, "mn": False, "piece": 16, "bk": 256, "id": 2},
    "Q8_0": {"qk": 32, "bb": 34, "sb": True, "sub": 32, "mn": False, "piece": 16, "bk": 256, "id": 8},
    "Q4_K": {"qk": 256, "bb": 144, "sb": False, "sub": 32, "mn": True, "piece": 16, "bk": 256, "id": 12},
    "Q5_K": {"qk": 256, "bb": 176, "sb": False, "sub": 32, "mn": True, "piece": 16, "bk": 256, "id": 13},
    "Q6_K": {"qk": 256, "bb": 210, "sb": True, "sub": 16, "mn": False, "piece": 16, "bk": 512, "id": 14},
    "IQ4_XS": {"qk": 256, "bb": 136, "sb": True, "sub": 32, "mn": False, "piece": 8, "bk": 256, "id": 23},
}
IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
WG = 128  # threads per workgroup (4 waves) for every GEMM kernel
Q8B = 40  # Plasm Q8_1 block bytes
# The einfo buffer pf_gemm_moe_group writes and the moe_gu / moe_dn kernels read: {u32 off, u32 cnt}[256] at 0,
# then per M-tile height BM a u32 tile count at "cnt" and one {u32 e, u32 row0, u32 R, u32 0} per tile at "list"
# (R <= BM slots of expert e from slot row0, experts ascending). A moe_gu / moe_dn workgroup runs one tile.
# The tests take their buffer sizes and offsets from here (pf_kernels.h, tests/emu_test.py).
EINFO_BYTES = 0x10000
EINFO_TILES = {16: {"cnt": 0x0800, "list": 0x1000}, 32: {"cnt": 0x0804, "list": 0x3000}}


def rowbytes(fmt, k):
    f = FMT[fmt]
    assert k % f["qk"] == 0
    return k // f["qk"] * f["bb"]


def moe_max_tiles(cmax, bm):
    """Upper bound, a multiple of 16, of the M-tiles of bm rows that cmax * 8 slots of 256 experts split into."""
    return ((cmax * 8 - 256) // bm + 256 + 15) // 16 * 16


def u32(x):
    return x & 0xFFFFFFFF


def h(x):
    return "0x%x" % u32(x)


def magic_div(d, nmax):
    """(m, sh) with (p * m) >> (32 + sh) == p // d for all 0 <= p < nmax (v_mul_hi_u32 then shift)."""
    for sh in range(32):
        m = ((1 << (32 + sh)) + d - 1) // d
        if m >= 1 << 32:
            continue
        if all(((p * m) >> (32 + sh)) == p // d for p in range(nmax)):
            return m, sh
    raise ValueError(d)


# ----------------------------------------------------------------------------------------------
# Assembly builder
# ----------------------------------------------------------------------------------------------
class Kern:
    def __init__(self, name):
        self.name = name
        self.L = []
        self.nlab = 0
        self.vtop = 1  # v0 = workitem id
        self.stop = 3  # s[0:1] kernarg, s2 workgroup id
        self.vnames = {}
        self.snames = {}
        self.lds = 0
        self.kargs = []  # (offset, size, name)
        self.karg_size = 0
        self.notes = {}

    def __call__(self, t):
        self.L.append("    " + t)

    def lab(self, l):
        self.L.append(l + ":")

    def new(self, b):
        self.nlab += 1
        return ".L_%s_%s%d" % (self.name, b, self.nlab)

    def comment(self, t):
        self.L.append("    // " + t)

    def va(self, n, name=None, align=1):
        r = (self.vtop + align - 1) // align * align
        self.vtop = r + n
        assert self.vtop <= 256, (self.name, name, self.vtop)
        if name:
            self.vnames[name] = (r, n)
        return r

    def sa(self, n, name=None, align=1):
        r = (self.stop + align - 1) // align * align
        self.stop = r + n
        assert self.stop <= 100, (self.name, name, self.stop)
        if name:
            self.snames[name] = (r, n)
        return r

    def karg(self, name, size):
        off = (self.karg_size + size - 1) // size * size
        self.kargs.append((off, size, name))
        self.karg_size = off + size
        return off

    def load_karg64(self, off):
        s = self.sa(2, align=2)
        self("s_load_b64 s[%d:%d], s[0:1], 0x%x" % (s, s + 1, off))
        return s

    def load_karg32(self, off):
        s = self.sa(1)
        self("s_load_b32 s%d, s[0:1], 0x%x" % (s, off))
        return s

    def depctr(self):
        self("s_waitcnt_depctr depctr_va_vdst(0)")

    def text(self, lds_static=0):
        nv = max(8, self.vtop)
        ns = max(8, self.stop)
        out = [
            "// %s - generated by gen/pfgen.py; do not edit." % self.name,
            '.amdgcn_target "amdgcn-amd-amdhsa--gfx1100"',
            ".text",
            ".globl %s" % self.name,
            ".p2align 8",
            ".type %s,@function" % self.name,
            "%s:" % self.name,
        ]
        out += self.L
        out += [
            ".L%s_end:" % self.name,
            ".size %s, .L%s_end-%s" % (self.name, self.name, self.name),
            "",
            ".rodata",
            ".p2align 6",
            ".amdhsa_kernel %s" % self.name,
            "    .amdhsa_user_sgpr_kernarg_segment_ptr 1",
            "    .amdhsa_system_sgpr_workgroup_id_x 1",
            "    .amdhsa_kernarg_size %d" % max(8, self.karg_size),
            "    .amdhsa_group_segment_fixed_size %d" % lds_static,
            "    .amdhsa_wavefront_size32 1",
            "    .amdhsa_next_free_vgpr %d" % nv,
            "    .amdhsa_next_free_sgpr %d" % ns,
            ".end_amdhsa_kernel",
            "",
        ]
        return "\n".join(out) + "\n"


def V(i):
    return "v%d" % i


def VR(i, n):
    return "v%d" % i if n == 1 else "v[%d:%d]" % (i, i + n - 1)


def S(i):
    return "s%d" % i


def SR(i, n):
    return "s%d" % i if n == 1 else "s[%d:%d]" % (i, i + n - 1)


def s_add64(k, d, a, imm_or_s):
    """d(pair) = a(pair) + 32-bit value (SGPR index as 'sN' string or int literal)."""
    k("s_add_u32 s%d, s%d, %s" % (d, a, imm_or_s if isinstance(imm_or_s, str) else h(imm_or_s)))
    k("s_addc_u32 s%d, s%d, 0" % (d + 1, a + 1))


def s_const(k, val):
    s = k.sa(1)
    k("s_mov_b32 s%d, %s" % (s, h(val)))
    return s


# ----------------------------------------------------------------------------------------------
# Common pieces
# ----------------------------------------------------------------------------------------------
def lane_setup(k):
    """vLane = tid & 31, vL16 = lane & 15, vH = lane >> 4, sWave = tid >> 5 (uniform)."""
    vl = k.va(1, "lane")
    k("v_and_b32 v%d, 31, v0" % vl)
    v16 = k.va(1, "l16")
    k("v_and_b32 v%d, 15, v0" % v16)
    vh = k.va(1, "hb")
    k("v_bfe_u32 v%d, v0, 4, 1" % vh)
    t = k.va(1)
    k("v_lshrrev_b32 v%d, 5, v0" % t)
    sw = k.sa(1, "wave")
    k("v_readfirstlane_b32 s%d, v%d" % (sw, t))
    return vl, v16, vh, sw, t


def emit_div_const(k, dst_q, dst_r, vp, d, nmax, tmp):
    """dst_q = vp // d, dst_r = vp % d (vp < nmax); d a Python int."""
    if d & (d - 1) == 0:
        sh = d.bit_length() - 1
        k("v_lshrrev_b32 v%d, %d, v%d" % (dst_q, sh, vp))
        if dst_r is not None:
            k("v_and_b32 v%d, %s, v%d" % (dst_r, h(d - 1), vp))
        return
    m, sh = magic_div(d, nmax)
    k("v_mul_hi_u32 v%d, v%d, %s" % (dst_q, vp, h(m)))
    if sh:
        k("v_lshrrev_b32 v%d, %d, v%d" % (dst_q, sh, dst_q))
    if dst_r is not None:
        k("v_mul_u32_u24 v%d, %d, v%d" % (tmp, d, dst_q))
        k("v_sub_nc_u32 v%d, v%d, v%d" % (dst_r, vp, tmp))


class Ctx:
    pass


# ----------------------------------------------------------------------------------------------
# LDS byte reader for weight decode: get dwords covering [off, off+n) of a row segment
# ----------------------------------------------------------------------------------------------
def lds_dwords(k, vaddr, off, ndw, dst):
    """dst[0..ndw-1] = dwords at byte offsets off + 4i (off % 4 == 0) from vaddr (row base, 4-aligned).
    Uses ds_load_2addr_b32 pairs (dword offsets <= 255)."""
    assert off % 4 == 0
    i = 0
    while i < ndw:
        o = off // 4 + i
        if i + 1 < ndw and o + 1 <= 255:
            k("ds_load_2addr_b32 v[%d:%d], v%d offset0:%d offset1:%d" % (dst + i, dst + i + 1, vaddr, o, o + 1))
            i += 2
        else:
            k("ds_load_b32 v%d, v%d offset:%d" % (dst + i, vaddr, o * 4))
            i += 1


def bytes_window(off, nbytes):
    """For a byte range [off, off+nbytes) whose start is 2-aligned: (aligned_off, ndw, shift_bytes)."""
    a = off - (off % 4)
    sh = off % 4
    ndw = (sh + nbytes + 3) // 4
    return a, ndw, sh


def realign(k, raw, sh, nout, out):
    """out[i] = bytes sh..sh+3 of {raw[i+1], raw[i]} for i < nout."""
    for i in range(nout):
        if sh == 0:
            if out + i != raw + i:
                k("v_mov_b32 v%d, v%d" % (out + i, raw + i))
        else:
            k("v_alignbyte_b32 v%d, v%d, v%d, %d" % (out + i, raw + i + 1, raw + i, sh))


# ----------------------------------------------------------------------------------------------
# Weight decoders: produce B0[4], B1[4] (int8x16 each), dw (f32), [dw1 (Q6_K)], [nm (f32, -dmin*m)]
# for block step j of the current chunk, for one lane row whose LDS row base is in vaddr.
# ----------------------------------------------------------------------------------------------
class Dec:
    def __init__(self, k, fmt, c):
        self.k = k
        self.fmt = fmt
        self.c = c  # Ctx with constants
        self.g12 = TARGET_ARCH == "gfx1201"
        f = FMT[fmt]
        self.f = f
        self.nsteps = f["bk"] // 32

    def alloc(self, shared=None):
        k = self.k
        if shared is None:
            shared = {"t": k.va(3)}
        self.shared = shared
        if self.g12:
            nraw = {"Q4_0": 3, "Q8_0": 6, "IQ4_XS": 2, "Q6_K": 6}.get(self.fmt, 0)
            self.raw = k.va(nraw) if nraw else None
            self.t = shared["t"]
            self.B = k.va(4)  # half-wave: B0 = B[0:1], B1 = B[2:3]
            self.dw = k.va(1)
            self.dw1 = k.va(1) if self.fmt == "Q6_K" else None
            self.nm = k.va(1) if self.f["mn"] else None
            if self.fmt in ("Q4_K", "Q5_K"):
                self.hdr = k.va(4)  # d|dmin, scales0..2
                self.dF = k.va(1)
                self.dmF = k.va(1)
                if self.fmt == "Q5_K":
                    self.qh = k.va(4)  # half-wave qh: [0:1] for k0..7/8..15, [2:3] for k16..23/24..31
            if self.fmt == "IQ4_XS":
                self.hdr = k.va(2)
                self.dF = k.va(1)
            if self.fmt == "Q6_K":
                self.ql0 = k.va(4)
                self.ql1 = k.va(4)
                self.qh = k.va(4)
                self.scw = k.va(5)
                self.dF = k.va(1)
            return
        nraw = {"Q4_0": 5, "Q8_0": 9, "IQ4_XS": 4, "Q6_K": 9}.get(self.fmt, 0)
        self.raw = k.va(nraw) if nraw else None  # raw dwords window (per decoder: loads of all tn precede decode)
        self.t = shared["t"]  # VALU temps (shared: decode is sequential)
        self.B = k.va(8)  # B0 = B[0:3], B1 = B[4:7]
        self.dw = k.va(1)
        self.dw1 = k.va(1) if self.fmt == "Q6_K" else None
        self.nm = k.va(1) if self.f["mn"] else None
        if self.fmt in ("Q4_K", "Q5_K"):
            self.hdr = k.va(4)  # d|dmin, scales0..2
            self.dF = k.va(1)
            self.dmF = k.va(1)
            if self.fmt == "Q5_K":
                self.qh = k.va(8)
        if self.fmt == "IQ4_XS":
            self.hdr = k.va(2)
            self.dF = k.va(1)
        if self.fmt == "Q6_K":
            self.ql0 = k.va(8)
            self.ql1 = k.va(8)
            self.qh = k.va(8)
            self.scw = k.va(5)
            self.dF = k.va(1)

    # -- loads for step j; returns nothing (waitcnt done by caller)
    def loads(self, j, vaddr, vaddr_h=None):
        k, f = self.k, self.fmt
        if self.g12:
            vh_addr = vaddr_h
            if f == "Q4_0":
                o = 18 * j
                k("ds_load_u16 v%d, v%d offset:%d" % (self.dw, vaddr, o))
                a, ndw, _sh = bytes_window(o + 2, 8)
                lds_dwords(k, vh_addr, a, ndw, self.raw)
            elif f == "Q8_0":
                o = 34 * j
                k("ds_load_u16 v%d, v%d offset:%d" % (self.dw, vaddr, o))
                a0, ndw0, sh0 = bytes_window(o + 2, 8)
                lds_dwords(k, vh_addr, a0, ndw0, self.raw if sh0 else self.B)
                a1, ndw1, sh1 = bytes_window(o + 18, 8)
                lds_dwords(k, vh_addr, a1, ndw1, self.raw + 3 if sh1 else self.B + 2)
            elif f in ("Q4_K", "Q5_K"):
                base = FMT[f]["bb"] * (j // 8)
                s = j % 8
                if s == 0:
                    k("ds_load_b128 v[%d:%d], v%d offset:%d" % (self.hdr, self.hdr + 3, vaddr, base))
                    if f == "Q5_K":
                        k(
                            "ds_load_2addr_b64 v[%d:%d], v%d offset0:%d offset1:%d"
                            % (self.qh, self.qh + 3, vh_addr, (base + 16) // 8, (base + 32) // 8)
                        )
                qo = base + (16 if f == "Q4_K" else 48) + 32 * (s // 2)
                k(
                    "ds_load_2addr_b64 v[%d:%d], v%d offset0:%d offset1:%d"
                    % (self.B, self.B + 3, vh_addr, qo // 8, (qo + 16) // 8)
                )
            elif f == "IQ4_XS":
                if j == 0:
                    k("ds_load_b64 v[%d:%d], v%d" % (self.hdr, self.hdr + 1, vaddr))
                qo = 8 + 16 * j
                k("ds_load_b64 v[%d:%d], v%d offset:%d" % (self.raw, self.raw + 1, vh_addr, qo))
            elif f == "Q6_K":
                sbi, bb = j // 8, j % 8
                hh, r = bb // 4, bb % 4
                base = 210 * sbi
                if bb == 0:
                    a, ndw, _sh = bytes_window(base + 192, 18)
                    lds_dwords(k, vaddr, a, ndw, self.scw)
                if r == 0:
                    for off, dst in (
                        (base + 64 * hh, self.ql0),
                        (base + 64 * hh + 32, self.ql1),
                        (base + 128 + 32 * hh, self.qh),
                    ):
                        a0, ndw0, sh0 = bytes_window(off, 8)
                        a1, ndw1, _sh1 = bytes_window(off + 16, 8)
                        if sh0 == 0:
                            lds_dwords(k, vh_addr, a0, 2, dst)
                            lds_dwords(k, vh_addr, a1, 2, dst + 2)
                        else:
                            lds_dwords(k, vh_addr, a0, ndw0, self.raw)
                            lds_dwords(k, vh_addr, a1, ndw1, self.raw + 3)
                            k("s_waitcnt lgkmcnt(0)")
                            realign(k, self.raw, sh0, 2, dst)
                            realign(k, self.raw + 3, sh0, 2, dst + 2)
            return
        if f in ("Q4_0", "Q8_0"):
            bb = FMT[f]["bb"]
            o = bb * j
            a, ndw, sh = bytes_window(o, bb)
            lds_dwords(k, vaddr, a, ndw, self.raw)
        elif f in ("Q4_K", "Q5_K"):
            base = FMT[f]["bb"] * (j // 8)
            s = j % 8
            if s == 0:
                k("ds_load_b128 v[%d:%d], v%d offset:%d" % (self.hdr, self.hdr + 3, vaddr, base))
                if f == "Q5_K":
                    k("ds_load_b128 v[%d:%d], v%d offset:%d" % (self.qh, self.qh + 3, vaddr, base + 16))
                    k("ds_load_b128 v[%d:%d], v%d offset:%d" % (self.qh + 4, self.qh + 7, vaddr, base + 32))
            # qs of the sub-block pair straight into B (decoded in place)
            qo = base + (16 if f == "Q4_K" else 48) + 32 * (s // 2)
            k("ds_load_b128 v[%d:%d], v%d offset:%d" % (self.B, self.B + 3, vaddr, qo))
            k("ds_load_b128 v[%d:%d], v%d offset:%d" % (self.B + 4, self.B + 7, vaddr, qo + 16))
        elif f == "IQ4_XS":
            if j == 0:
                k("ds_load_b64 v[%d:%d], v%d" % (self.hdr, self.hdr + 1, vaddr))
            qo = 8 + 16 * j
            k(
                "ds_load_2addr_b64 v[%d:%d], v%d offset0:%d offset1:%d"
                % (self.raw, self.raw + 3, vaddr, qo // 8, qo // 8 + 1)
            )
        elif f == "Q6_K":
            sbi, bb = j // 8, j % 8
            hh, r = bb // 4, bb % 4
            base = 210 * sbi
            if bb == 0:
                a, ndw, sh = bytes_window(base + 192, 18)
                lds_dwords(k, vaddr, a, ndw, self.scw)
            if r == 0:
                # ql (two 32-byte groups) and qh for this half, realigned once (reused by r = 0..3)
                for g, dst in ((0, self.ql0), (1, self.ql1)):
                    a, ndw, sh = bytes_window(base + 64 * hh + 32 * g, 32)
                    lds_dwords(k, vaddr, a, ndw, self.raw)
                    k("s_waitcnt lgkmcnt(0)")
                    realign(k, self.raw, sh, 8, dst)
                a, ndw, sh = bytes_window(base + 128 + 32 * hh, 32)
                lds_dwords(k, vaddr, a, ndw, self.raw)
                k("s_waitcnt lgkmcnt(0)")
                realign(k, self.raw, sh, 8, self.qh)

    # -- VALU decode for step j (after s_waitcnt lgkmcnt(0))
    def decode(self, j):
        k, f, c = self.k, self.fmt, self.c
        B, t = self.B, self.t
        if self.g12:
            if f == "Q4_0":
                o = 18 * j
                k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dw, self.dw))
                _a, _ndw, qsh = bytes_window(o + 2, 8)
                q = t + 1
                for i in range(2):
                    if qsh:
                        k("v_alignbyte_b32 v%d, v%d, v%d, %d" % (q, self.raw + i + 1, self.raw + i, qsh))
                        qi = q
                    else:
                        qi = self.raw + i
                    k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, qi))
                    k("v_add_nc_u32 v%d, s%d, v%d" % (B + i, c.c78, B + i))
                    k("v_xor_b32 v%d, s%d, v%d" % (B + i, c.c80, B + i))
                    k("v_lshrrev_b32 v%d, 4, v%d" % (B + 2 + i, qi))
                    k("v_and_b32 v%d, s%d, v%d" % (B + 2 + i, c.c0F, B + 2 + i))
                    k("v_add_nc_u32 v%d, s%d, v%d" % (B + 2 + i, c.c78, B + 2 + i))
                    k("v_xor_b32 v%d, s%d, v%d" % (B + 2 + i, c.c80, B + 2 + i))
            elif f == "Q8_0":
                o = 34 * j
                k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dw, self.dw))
                _a, _ndw, qsh = bytes_window(o + 2, 8)
                if qsh:
                    realign(k, self.raw, qsh, 2, B)
                    realign(k, self.raw + 3, qsh, 2, B + 2)
            elif f in ("Q4_K", "Q5_K"):
                s = j % 8
                hd = self.hdr
                if s == 0:
                    k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dF, hd))
                    k("v_lshrrev_b32 v%d, 16, v%d" % (t, hd))
                    k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dmF, t))
                S0, S1, S2 = hd + 1, hd + 2, hd + 3
                if s < 4:
                    k("v_bfe_u32 v%d, v%d, %d, 6" % (t, S0, 8 * s))
                    k("v_bfe_u32 v%d, v%d, %d, 6" % (t + 1, S1, 8 * s))
                else:
                    b = 8 * (s - 4)
                    k("v_bfe_u32 v%d, v%d, %d, 4" % (t, S2, b))
                    k("v_bfe_u32 v%d, v%d, %d, 2" % (t + 2, S0, b + 6))
                    k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (t, t + 2, t))
                    k("v_bfe_u32 v%d, v%d, %d, 4" % (t + 1, S2, b + 4))
                    k("v_bfe_u32 v%d, v%d, %d, 2" % (t + 2, S1, b + 6))
                    k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (t + 1, t + 2, t + 1))
                k("v_cvt_f32_u32_e32 v%d, v%d" % (t, t))
                k("v_cvt_f32_u32_e32 v%d, v%d" % (t + 1, t + 1))
                k("v_mul_f32_e32 v%d, v%d, v%d" % (self.dw, self.dF, t))
                k("v_mul_f32_e64 v%d, -v%d, v%d" % (self.nm, self.dmF, t + 1))
                for i in range(4):
                    if s % 2 == 0:
                        k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, B + i))
                    else:
                        k("v_lshrrev_b32 v%d, 4, v%d" % (B + i, B + i))
                        k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, B + i))
                    if f == "Q5_K":
                        if s:
                            k("v_lshrrev_b32 v%d, %d, v%d" % (t + 2, s, self.qh + i))
                            k("v_and_b32 v%d, s%d, v%d" % (t + 2, c.c01, t + 2))
                        else:
                            k("v_and_b32 v%d, s%d, v%d" % (t + 2, c.c01, self.qh + i))
                        k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (B + i, t + 2, B + i))
            elif f == "IQ4_XS":
                ib = j
                hd = self.hdr
                if j == 0:
                    k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dF, hd))
                k("v_bfe_u32 v%d, v%d, %d, 4" % (t, hd + 1, 8 * (ib // 2) + 4 * (ib % 2)))
                k("v_bfe_u32 v%d, v%d, %d, 2" % (t + 1, hd, 16 + 2 * ib))
                k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (t, t + 1, t))
                k("v_subrev_nc_u32 v%d, 32, v%d" % (t, t))
                k("v_cvt_f32_i32_e32 v%d, v%d" % (t, t))
                k("v_mul_f32_e32 v%d, v%d, v%d" % (self.dw, self.dF, t))
                for i in range(2):
                    q = self.raw + i
                    for half in (0, 1):
                        o = B + 2 * half + i
                        if half == 0:
                            k("v_and_b32 v%d, s%d, v%d" % (t, c.c07, q))
                            k("v_lshrrev_b32 v%d, 3, v%d" % (t + 1, q))
                        else:
                            k("v_lshrrev_b32 v%d, 4, v%d" % (t, q))
                            k("v_and_b32 v%d, s%d, v%d" % (t, c.c07, t))
                            k("v_lshrrev_b32 v%d, 7, v%d" % (t + 1, q))
                        k("v_and_b32 v%d, s%d, v%d" % (t + 1, c.c01, t + 1))
                        k("v_perm_b32 v%d, s%d, s%d, v%d" % (t + 2, c.T1, c.T0, t))
                        k("v_perm_b32 v%d, s%d, s%d, v%d" % (o, c.T3, c.T2, t))
                        k("v_lshlrev_b32 v%d, 8, v%d" % (t, t + 1))
                        k("v_sub_nc_u32 v%d, v%d, v%d" % (t, t, t + 1))
                        k("v_bfi_b32 v%d, v%d, v%d, v%d" % (o, t, o, t + 2))
            elif f == "Q6_K":
                sbi, bb = j // 8, j % 8
                hh, r = bb // 4, bb % 4
                base = 210 * sbi
                a, _ndw, _sh = bytes_window(base + 192, 18)
                if bb == 0:
                    db = base + 208 - a
                    k("v_bfe_u32 v%d, v%d, %d, 16" % (t, self.scw + db // 4, 8 * (db % 4)))
                    k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dF, t))
                for e, dst in ((0, self.dw), (1, self.dw1)):
                    sbyte = base + 192 + 8 * hh + 2 * r + e - a
                    k("v_bfe_i32 v%d, v%d, %d, 8" % (t, self.scw + sbyte // 4, 8 * (sbyte % 4)))
                    k("v_cvt_f32_i32_e32 v%d, v%d" % (t, t))
                    k("v_mul_f32_e32 v%d, v%d, v%d" % (dst, self.dF, t))
                ql = self.ql0 if r in (0, 2) else self.ql1
                for i in range(4):
                    if r < 2:
                        k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, ql + i))
                    else:
                        k("v_lshrrev_b32 v%d, 4, v%d" % (B + i, ql + i))
                        k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, B + i))
                    if r:
                        k("v_lshrrev_b32 v%d, %d, v%d" % (t, 2 * r, self.qh + i))
                        k("v_and_b32 v%d, s%d, v%d" % (t, c.c03, t))
                    else:
                        k("v_and_b32 v%d, s%d, v%d" % (t, c.c03, self.qh + i))
                    k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (B + i, t, B + i))
                    k("v_add_nc_u32 v%d, s%d, v%d" % (B + i, c.c60, B + i))
                    k("v_xor_b32 v%d, s%d, v%d" % (B + i, c.c80, B + i))
            return
        if f in ("Q4_0", "Q8_0"):
            bb = FMT[f]["bb"]
            o = bb * j
            a, _ndw, sh = bytes_window(o, bb)
            # d: f16 at byte o; qs: bytes o+2 ..
            if sh == 0:
                k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dw, self.raw))
                qsh = 2
                qraw = self.raw
            else:
                k("v_lshrrev_b32 v%d, 16, v%d" % (t, self.raw))
                k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dw, t))
                qsh = 0
                qraw = self.raw + 1
            if f == "Q8_0":
                realign(k, qraw, qsh, 8, B)
            else:
                q = t + 1
                for i in range(4):
                    if qsh:
                        k("v_alignbyte_b32 v%d, v%d, v%d, %d" % (q, qraw + i + 1, qraw + i, qsh))
                        qi = q
                    else:
                        qi = qraw + i
                    k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, qi))
                    k("v_add_nc_u32 v%d, s%d, v%d" % (B + i, c.c78, B + i))
                    k("v_xor_b32 v%d, s%d, v%d" % (B + i, c.c80, B + i))
                    k("v_lshrrev_b32 v%d, 4, v%d" % (B + 4 + i, qi))
                    k("v_and_b32 v%d, s%d, v%d" % (B + 4 + i, c.c0F, B + 4 + i))
                    k("v_add_nc_u32 v%d, s%d, v%d" % (B + 4 + i, c.c78, B + 4 + i))
                    k("v_xor_b32 v%d, s%d, v%d" % (B + 4 + i, c.c80, B + 4 + i))
        elif f in ("Q4_K", "Q5_K"):
            s = j % 8
            hd = self.hdr
            if s == 0:
                k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dF, hd))
                k("v_lshrrev_b32 v%d, 16, v%d" % (t, hd))
                k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dmF, t))
            S0, S1, S2 = hd + 1, hd + 2, hd + 3
            if s < 4:
                k("v_bfe_u32 v%d, v%d, %d, 6" % (t, S0, 8 * s))
                k("v_bfe_u32 v%d, v%d, %d, 6" % (t + 1, S1, 8 * s))
            else:
                b = 8 * (s - 4)
                k("v_bfe_u32 v%d, v%d, %d, 4" % (t, S2, b))
                k("v_bfe_u32 v%d, v%d, %d, 2" % (t + 2, S0, b + 6))
                k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (t, t + 2, t))
                k("v_bfe_u32 v%d, v%d, %d, 4" % (t + 1, S2, b + 4))
                k("v_bfe_u32 v%d, v%d, %d, 2" % (t + 2, S1, b + 6))
                k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (t + 1, t + 2, t + 1))
            k("v_cvt_f32_u32_e32 v%d, v%d" % (t, t))
            k("v_cvt_f32_u32_e32 v%d, v%d" % (t + 1, t + 1))
            k("v_mul_f32_e32 v%d, v%d, v%d" % (self.dw, self.dF, t))
            k("v_mul_f32_e64 v%d, -v%d, v%d" % (self.nm, self.dmF, t + 1))
            for i in range(8):
                if s % 2 == 0:
                    k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, B + i))
                else:
                    k("v_lshrrev_b32 v%d, 4, v%d" % (B + i, B + i))
                    k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, B + i))
                if f == "Q5_K":
                    if s:
                        k("v_lshrrev_b32 v%d, %d, v%d" % (t + 2, s, self.qh + i))
                        k("v_and_b32 v%d, s%d, v%d" % (t + 2, c.c01, t + 2))
                    else:
                        k("v_and_b32 v%d, s%d, v%d" % (t + 2, c.c01, self.qh + i))
                    k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (B + i, t + 2, B + i))
        elif f == "IQ4_XS":
            ib = j
            hd = self.hdr
            if j == 0:
                k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dF, hd))
            k("v_bfe_u32 v%d, v%d, %d, 4" % (t, hd + 1, 8 * (ib // 2) + 4 * (ib % 2)))
            k("v_bfe_u32 v%d, v%d, %d, 2" % (t + 1, hd, 16 + 2 * ib))
            k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (t, t + 1, t))
            k("v_subrev_nc_u32 v%d, 32, v%d" % (t, t))
            k("v_cvt_f32_i32_e32 v%d, v%d" % (t, t))
            k("v_mul_f32_e32 v%d, v%d, v%d" % (self.dw, self.dF, t))
            for i in range(4):
                q = self.raw + i
                for half in (0, 1):
                    o = B + 4 * half + i
                    # lo3 = nibble & 7 ; b3 = bit3 per byte
                    if half == 0:
                        k("v_and_b32 v%d, s%d, v%d" % (t, c.c07, q))
                        k("v_lshrrev_b32 v%d, 3, v%d" % (t + 1, q))
                    else:
                        k("v_lshrrev_b32 v%d, 4, v%d" % (t, q))
                        k("v_and_b32 v%d, s%d, v%d" % (t, c.c07, t))
                        k("v_lshrrev_b32 v%d, 7, v%d" % (t + 1, q))
                    k("v_and_b32 v%d, s%d, v%d" % (t + 1, c.c01, t + 1))
                    k("v_perm_b32 v%d, s%d, s%d, v%d" % (t + 2, c.T1, c.T0, t))
                    k("v_perm_b32 v%d, s%d, s%d, v%d" % (o, c.T3, c.T2, t))
                    k("v_lshlrev_b32 v%d, 8, v%d" % (t, t + 1))
                    k("v_sub_nc_u32 v%d, v%d, v%d" % (t, t, t + 1))
                    k("v_bfi_b32 v%d, v%d, v%d, v%d" % (o, t, o, t + 2))
        elif f == "Q6_K":
            sbi, bb = j // 8, j % 8
            hh, r = bb // 4, bb % 4
            base = 210 * sbi
            a, _ndw, sh = bytes_window(base + 192, 18)
            if bb == 0:
                # d at base+208
                db = base + 208 - a
                k("v_bfe_u32 v%d, v%d, %d, 16" % (t, self.scw + db // 4, 8 * (db % 4)))
                k("v_cvt_f32_f16_e64 v%d, v%d" % (self.dF, t))
            for e, dst in ((0, self.dw), (1, self.dw1)):
                sbyte = base + 192 + 8 * hh + 2 * r + e - a
                k("v_bfe_i32 v%d, v%d, %d, 8" % (t, self.scw + sbyte // 4, 8 * (sbyte % 4)))
                k("v_cvt_f32_i32_e32 v%d, v%d" % (t, t))
                k("v_mul_f32_e32 v%d, v%d, v%d" % (dst, self.dF, t))
            ql = self.ql0 if r in (0, 2) else self.ql1
            for i in range(8):
                if r < 2:
                    k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, ql + i))
                else:
                    k("v_lshrrev_b32 v%d, 4, v%d" % (B + i, ql + i))
                    k("v_and_b32 v%d, s%d, v%d" % (B + i, c.c0F, B + i))
                if r:
                    k("v_lshrrev_b32 v%d, %d, v%d" % (t, 2 * r, self.qh + i))
                    k("v_and_b32 v%d, s%d, v%d" % (t, c.c03, t))
                else:
                    k("v_and_b32 v%d, s%d, v%d" % (t, c.c03, self.qh + i))
                k("v_lshl_or_b32 v%d, v%d, 4, v%d" % (B + i, t, B + i))
                k("v_add_nc_u32 v%d, s%d, v%d" % (B + i, c.c60, B + i))
                k("v_xor_b32 v%d, s%d, v%d" % (B + i, c.c80, B + i))


def setup_consts(k, fmts):
    c = Ctx()
    need = set()
    for f in fmts:
        if f in ("Q4_0",):
            need |= {"c0F", "c78", "c80"}
        if f in ("Q4_K", "Q5_K"):
            need |= {"c0F", "c01"}
        if f == "Q6_K":
            need |= {"c0F", "c03", "c60", "c80"}
        if f == "IQ4_XS":
            need |= {"c07", "c01", "T"}
    vals = {
        "c0F": 0x0F0F0F0F,
        "c78": 0x78787878,
        "c80": 0x80808080,
        "c01": 0x01010101,
        "c03": 0x03030303,
        "c60": 0x60606060,
        "c07": 0x07070707,
    }
    for n in sorted(need):
        if n == "T":
            tb = bytes((x & 0xFF) for x in IQ4NL)
            for i in range(4):
                setattr(c, "T%d" % i, s_const(k, int.from_bytes(tb[4 * i : 4 * i + 4], "little")))
        else:
            setattr(c, n, s_const(k, vals[n]))
    return c


# ----------------------------------------------------------------------------------------------
# iu8 GEMM family: dense (pf_gemm_*), MoE gate/up (pf_gemm_moe_gu_*), MoE down (pf_gemm_moe_dn_*)
# ----------------------------------------------------------------------------------------------
def build_mm(cfg):
    """cfg keys: name, mode ('dense'|'gu'|'dn'), K, segs [(fmt, N)], TM, TN, epi ('f32'|'swiglu'|'wstore'),
    CMAX, xpf (prefetch X)."""
    name, mode, K = cfg["name"], cfg["mode"], cfg["K"]
    segs, TM, TN, epi, CMAX = cfg["segs"], cfg["TM"], cfg["TN"], cfg["epi"], cfg["CMAX"]
    BM = 16 * TM
    k = Kern(name)
    fmts = sorted({f for f, _ in segs}, key=lambda x: [s[0] for s in segs].index(x))
    BKs = {FMT[f]["bk"] for f in fmts}
    assert len(BKs) == 1, "one chunk size per kernel"
    BK = min(cfg.get("BK", BKs.pop()), K)
    nK = K // BK
    assert K % BK == 0
    XROW = K // 32 * Q8B
    XCH = BK // 32 * Q8B
    XPC = XCH // 16
    XP = XCH + 8  # padded LDS pitch (banks)
    k_XP[0] = XP
    XBYTES = BM * XP
    Wrows = 64 * TN  # weight rows staged per WG (TN subtiles x 4 waves)
    BNout = 64 if epi == "swiglu" else 64 * TN
    WOFF = (XBYTES + 15) // 16 * 16
    segb = {f: BK // FMT[f]["qk"] * FMT[f]["bb"] for f in fmts}
    # contiguous tile: one chunk of whole rows and no tail rows -> the WG's weight rows are one byte range
    contig = nK == 1 and all(n % (Wrows // (2 if epi == "swiglu" else 1)) == 0 for _, n in segs)
    for f in fmts:
        assert contig or segb[f] % FMT[f]["piece"] == 0, (name, f)
    WBYTES = max(Wrows * segb[f] for f in fmts)
    LDS = WOFF + WBYTES
    HP = 64 * 4 + 16
    if epi == "swiglu":
        LDS = max(LDS, BM * HP)
    LDS = (LDS + 511) // 512 * 512
    assert LDS <= 65536, (name, LDS)
    k.lds = LDS

    # ---------------- kernarg
    if mode == "dense":
        o_X = k.karg("X", 8)
        o_C = k.karg("C", 4)
        k.karg("pad", 4)
        o_W, o_Y = [], []
        for i, (f, n) in enumerate(segs):
            o_W.append(k.karg("W%d" % i, 8))
            o_Y.append(k.karg("Y%d" % i, 8))
        if epi == "swiglu":
            assert len(segs) == 2
    elif mode == "gu":
        o_X = k.karg("X", 8)
        o_C = k.karg("C", 4)
        k.karg("pad", 4)
        o_W = [k.karg("Wgate", 8), k.karg("Wup", 8)]
        o_Y = [k.karg("H", 8)]
        o_E = k.karg("einfo", 8)
        o_ST = k.karg("slot_tok", 8)
    else:
        o_X = k.karg("H", 8)
        o_C = k.karg("C", 4)
        k.karg("pad", 4)
        o_W = [k.karg("Wdown", 8)]
        o_Y = [k.karg("Ypair", 8)]
        o_E = k.karg("einfo", 8)
        o_SW = k.karg("slot_w", 8)

    # ---------------- scalar setup
    sX = k.load_karg64(o_X)
    sC = k.load_karg32(o_C)
    sWk = [k.load_karg64(o) for o in o_W]
    sYk = [k.load_karg64(o) for o in o_Y]
    if mode != "dense":
        sE = k.load_karg64(o_E)
    if mode == "gu":
        sST = k.load_karg64(o_ST)
    if mode == "dn":
        sSW = k.load_karg64(o_SW)
    k("s_waitcnt lgkmcnt(0)")
    vl, v16, vh, sw, _vt = lane_setup(k)
    c = setup_consts(k, fmts)
    lend = k.new("end")

    sR = k.sa(1, "R")  # valid rows in this M-group (<= BM)
    sRow0 = k.sa(1, "row0")  # first row index of the M-group (token for dense, slot for MoE)
    sNseg = k.sa(1, "Nseg")
    sW = k.sa(2, "W", align=2)  # weight tile base (row n0 of the segment, chunk 0)
    sW2 = k.sa(2, "W2", align=2)  # second weight group base (swiglu up)
    sY = k.sa(2, "Y", align=2)
    sN0 = k.sa(1, "n0")  # first output column of this WG within its segment
    sMg = k.sa(1, "mg")  # M-group start (MoE)

    if mode == "dense":
        MB = CMAX // BM
        assert MB & (MB - 1) == 0
        lg = MB.bit_length() - 1
        sNt = k.sa(1)
        k("s_and_b32 s%d, s2, %d" % (sMg, MB - 1))
        k("s_lshr_b32 s%d, s2, %d" % (sNt, lg))
        k("s_mul_i32 s%d, s%d, %d" % (sRow0, sMg, BM))
        k("s_cmp_ge_u32 s%d, s%d" % (sRow0, sC))
        k("s_cbranch_scc1 %s" % lend)
        k("s_sub_u32 s%d, s%d, s%d" % (sR, sC, sRow0))
        k("s_min_u32 s%d, s%d, %d" % (sR, sR, BM))
        # segment select (static tile ranges)
        if epi == "swiglu":
            (f0, n0_), (f1, n1_) = segs
            assert n0_ == n1_ and f0 == f1
            ranges = [(0, (n0_ + 63) // 64, 0)]
            NT = ranges[0][1]
        else:
            ranges = []
            t0 = 0
            for i, (f, n) in enumerate(segs):
                nt = (n + BNout - 1) // BNout
                ranges.append((t0, t0 + nt, i))
                t0 += nt
            NT = t0
        k.notes["NT"] = NT
        k.notes["MB"] = MB
        k.notes["grid_wg"] = NT * MB
        # dispatch on format group
        bodies = {}
        for f in fmts:
            bodies[f] = k.new("fmt_" + f.replace("_", ""))
        for t0, t1, i in ranges:
            f, n = segs[i]
            nxt = k.new("seg")
            k("s_cmp_lt_u32 s%d, %d" % (sNt, t1))
            k("s_cbranch_scc0 %s" % nxt)
            k("s_sub_u32 s%d, s%d, %d" % (sN0, sNt, t0))
            k("s_mul_i32 s%d, s%d, %d" % (sN0, sN0, BNout))
            k("s_mov_b32 s%d, %d" % (sNseg, n))
            if epi == "swiglu":
                k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sW, sW + 1, sWk[0], sWk[0] + 1))
                k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sW2, sW2 + 1, sWk[1], sWk[1] + 1))
            else:
                k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sW, sW + 1, sWk[i], sWk[i] + 1))
            k(
                "s_mov_b64 s[%d:%d], s[%d:%d]"
                % (sY, sY + 1, sYk[0 if epi == "swiglu" else i], sYk[0 if epi == "swiglu" else i] + 1)
            )
            k("s_branch %s" % bodies[f])
            k.lab(nxt)
        k("s_branch %s" % lend)
    else:
        NTe = (512 if mode == "gu" else 2048) // BNout
        lg = NTe.bit_length() - 1
        assert BM in EINFO_TILES
        max_tiles = moe_max_tiles(CMAX, BM)
        cnt_off, list_off = EINFO_TILES[BM]["cnt"], EINFO_TILES[BM]["list"]
        sTile = k.sa(1)
        sNtiles = k.sa(1)
        k("s_and_b32 s%d, s2, %d" % (sN0, NTe - 1))
        k("s_mul_i32 s%d, s%d, %d" % (sN0, sN0, BNout))
        k("s_lshr_b32 s%d, s2, %d" % (sTile, lg))
        k.notes["NT"] = NTe
        k.notes["max_tiles"] = max_tiles
        k.notes["grid_wg"] = max_tiles * NTe
        k("s_load_b32 s%d, s[%d:%d], %d" % (sNtiles, sE, sE + 1, cnt_off))
        k("s_waitcnt lgkmcnt(0)")
        k("s_cmp_ge_u32 s%d, s%d" % (sTile, sNtiles))
        k("s_cbranch_scc1 %s" % lend)
        td = k.sa(4, align=4)
        k("s_lshl_b32 s%d, s%d, 4" % (sNtiles, sTile))
        k("s_add_u32 s%d, s%d, %d" % (sNtiles, sNtiles, list_off))
        k("s_load_b128 s[%d:%d], s[%d:%d], s%d" % (td, td + 3, sE, sE + 1, sNtiles))
        k("s_waitcnt lgkmcnt(0)")
        sE_ = td
        k("s_mov_b32 s%d, s%d" % (sRow0, td + 1))
        k("s_mov_b32 s%d, s%d" % (sR, td + 2))
        f = fmts[0]
        NE = 512 if mode == "gu" else 2048
        KE = K
        estride = NE * rowbytes(f, KE)
        k("s_mul_i32 s%d, s%d, %d" % (sNtiles, sE_, estride))
        s_add64(k, sW, sWk[0], "s%d" % sNtiles)
        if mode == "gu":
            s_add64(k, sW2, sWk[1], "s%d" % sNtiles)
        k("s_mov_b32 s%d, %d" % (sNseg, NE))
        k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sY, sY + 1, sYk[0], sYk[0] + 1))
        bodies = {f: k.new("fmt")}
        k("s_branch %s" % bodies[f])

    # ---------------- per-format bodies
    # register blocks shared by all bodies (allocated once)
    vt2 = k.va(4, "tmp")
    NXP = (BM * XPC + WG - 1) // WG
    wgroups = 2 if epi == "swiglu" else 1
    rows_per_group = Wrows // wgroups
    maxNWP = max((rows_per_group * segb[f] // FMT[f]["piece"] + WG - 1) // WG for f in fmts)
    maxpfw = max(((rows_per_group * segb[f] // FMT[f]["piece"] + WG - 1) // WG) * (FMT[f]["piece"] // 4) for f in fmts)
    vtid8 = k.va(1)
    vwg = k.va(maxNWP * wgroups, "wg")
    vtid16 = k.va(1)
    vXa = k.va(1)
    vXd = k.va(1)
    vWr = k.va(TN)
    vWrH = k.va(TN) if TARGET_ARCH == "gfx1201" else None
    # nK == 1: no load overlaps compute, so the load staging registers share space with the compute set
    union = nK == 1
    ubase = k.vtop

    def alloc_loadset():
        a = k.va(NXP, "xg")  # X global offset per piece (row part + col part)
        b = k.va(NXP, "xl")  # X LDS offset per piece
        cc = k.va(4 * NXP, "xpf")
        d = k.va(maxpfw * wgroups, "wpf")
        return a, b, cc, d

    if not union:
        vxg, vxl, vxpf, vwpf = alloc_loadset()
    NACC = TM * TN * 8
    vacc = k.va(NACC, "acc")
    nT2 = 2 if FMT[fmts[0]]["sub"] == 16 else 1
    vT = k.va(2 * TN * 8 * nT2, "T")
    a_stride = 4 if TARGET_ARCH == "gfx1201" else 8
    vA = k.va(3 * a_stride, "A")  # 3 buffers: loads for tm+1 never overwrite what tm-1 (epilogue) or tm (WMMA) read
    vdv = k.va(3 * 2, "dval")  # [buf][dval, sval]
    vtmp = k.va(1)
    decs = {}
    # decoders share register space: allocate the largest per TN slot
    save = k.vtop
    top = save
    for f in fmts:
        k.vtop = save
        ds = []
        for tn in range(TN):
            d = Dec(k, f, c)
            d.alloc(ds[0].shared if ds else None)
            ds.append(d)
        decs[f] = ds
        top = max(top, k.vtop)
    k.vtop = top
    if union:
        top = k.vtop
        k.vtop = ubase
        vxg, vxl, vxpf, vwpf = alloc_loadset()
        k.vtop = max(top, k.vtop)
    vmask_tmp = k.va(1)
    sNT = k.sa(1, "nT")
    sKc = k.sa(1)
    sWc = k.sa(2, align=2)
    sW2c = k.sa(2, align=2)
    sXc = k.sa(2, align=2)
    sXg = k.sa(2, align=2)
    sAct = k.sa(1)
    sTmp = k.sa(4, align=2)
    sCm = k.sa(1)
    sEx = k.sa(1)

    # LDS address precompute (independent of format)
    def setup_lane_lds():
        k("v_lshlrev_b32 v%d, 4, v0" % vtid16)  # tid*16 (W pieces, 16 B)
        k("v_mul_u32_u24 v%d, %d, v%d" % (vXa, XP, v16))  # A rows: lane%16
        if TARGET_ARCH == "gfx1201":
            # gfx12 wave32 iu8 WMMA: lane < 16 holds k=0..7, lane >= 16 holds k=8..15 (+8 B)
            k("v_lshl_add_u32 v%d, v%d, 3, v%d" % (vXa, vh, vXa))
            # gfx12 wave32 WMMA D[v] holds row (v + 8*(lane>>4)): load dval[(lane&7) + 8*(lane>>4)]
            k("v_and_b32 v%d, 7, v%d" % (vXd, v16))
            k("v_lshl_or_b32 v%d, v%d, 3, v%d" % (vXd, vh, vXd))
        else:
            k("v_xor_b32 v%d, v%d, v%d" % (vXd, v16, vh))  # dval rows: (lane%16) ^ (lane>>4)
        k("v_mul_u32_u24 v%d, %d, v%d" % (vXd, XP, vXd))

    def wave_rows(tn, f):
        sb = segb[f]
        if epi == "swiglu":
            # tn=0: gate rows 16w..16w+15 (rows 0..63), tn=1: up rows (64..127)
            k("s_lshl_b32 s%d, s%d, 4" % (sTmp, sw))
            k("v_add_nc_u32 v%d, s%d, v%d" % (vWr + tn, sTmp, v16))
            if tn:
                k("v_add_nc_u32 v%d, 64, v%d" % (vWr + tn, vWr + tn))
        else:
            k("s_mul_i32 s%d, s%d, %d" % (sTmp, sw, 16 * TN))
            k("v_add_nc_u32 v%d, s%d, v%d" % (vWr + tn, sTmp, v16))
            if tn:
                k("v_add_nc_u32 v%d, %d, v%d" % (vWr + tn, 16 * tn, vWr + tn))
        k("v_mul_u32_u24 v%d, %d, v%d" % (vWr + tn, sb, vWr + tn))
        k("v_add_nc_u32 v%d, %d, v%d" % (vWr + tn, WOFF, vWr + tn))
        if vWrH is not None:
            k("v_lshl_add_u32 v%d, v%d, 3, v%d" % (vWrH + tn, vh, vWr + tn))

    def x_offsets():
        """vxg/vxl for the current M-group (sRow0 = first row/slot, sR = rows)."""
        tp, tq, tr = vt2, vt2 + 1, vt2 + 2
        k("s_sub_u32 s%d, s%d, 1" % (sTmp, sR))
        if mode == "gu":
            # slot_tok + 4*row0
            k("s_lshl_b32 s%d, s%d, 2" % (sTmp + 1, sRow0))
            s_add64(k, sXg, sST, "s%d" % (sTmp + 1))
        for i in range(NXP):
            k("v_add_nc_u32 v%d, %d, v0" % (tp, WG * i))
            emit_div_const(k, tq, tr, tp, XPC, WG * NXP, vmask_tmp)
            # LDS: row*XP + c*16
            k("v_mul_u32_u24 v%d, %d, v%d" % (vxl + i, XP, tq))
            k("v_lshl_add_u32 v%d, v%d, 4, v%d" % (vxl + i, tr, vxl + i))
            k("v_min_u32 v%d, s%d, v%d" % (tq, sTmp, tq))  # clamp row to R-1
            if mode == "gu":
                k("v_lshlrev_b32 v%d, 2, v%d" % (tp, tq))
                k("global_load_b32 v%d, v%d, s[%d:%d]" % (vxg + i, tp, sXg, sXg + 1))
            else:
                k("v_add_nc_u32 v%d, s%d, v%d" % (vxg + i, sRow0, tq))
            k("v_lshlrev_b32 v%d, 4, v%d" % (tr, tr))
            # keep c*16 in vxl? recompute: c*16 = vxl - row*XP; simpler: store in T scratch
            k("v_mov_b32 v%d, v%d" % (vxpf + i, tr))
        if mode == "gu":
            k("s_waitcnt vmcnt(0)")
        for i in range(NXP):
            k("v_mul_lo_u32 v%d, %d, v%d" % (vxg + i, XROW, vxg + i))
            k("v_add_nc_u32 v%d, v%d, v%d" % (vxg + i, vxg + i, vxpf + i))

    def w_offsets(f):
        piece = FMT[f]["piece"]
        sb = segb[f]
        rb = rowbytes(f, K)
        ppr = sb // piece
        nwp = (rows_per_group * ppr + WG - 1) // WG
        tp, tq, tr = vt2, vt2 + 1, vt2 + 2
        if contig:
            P = rows_per_group * sb // piece
            nwp = (P + WG - 1) // WG
            for i in range(nwp):
                k("v_add_nc_u32 v%d, %d, v0" % (tp, WG * i))
                k("v_mul_u32_u24 v%d, %d, v%d" % (vwg + i, piece, tp))
            return nwp, None
        k("s_sub_u32 s%d, s%d, 1" % (sTmp, sNseg))
        k("s_sub_u32 s%d, s%d, s%d" % (sTmp, sTmp, sN0))  # max row offset within tile
        for i in range(nwp):
            k("v_add_nc_u32 v%d, %d, v0" % (tp, WG * i))
            emit_div_const(k, tq, tr, tp, ppr, WG * nwp, vmask_tmp)
            k("v_min_u32 v%d, s%d, v%d" % (tq, sTmp, tq))
            k("v_mul_u32_u24 v%d, %d, v%d" % (vwg + i, piece, tr))
            k("v_mad_u32_u24 v%d, %d, v%d, v%d" % (vwg + i, rb, tq, vwg + i))
        return nwp, ppr

    def wpieces(f, ppr):
        return rows_per_group * segb[f] // FMT[f]["piece"]

    def issue_w(f, nwp, ppr, sbase, sbase2):
        piece = FMT[f]["piece"]
        P = wpieces(f, ppr)
        ldw = piece // 4
        for g in range(wgroups):
            sb_ = sbase if g == 0 else sbase2
            for i in range(nwp):
                dst = vwpf + (g * nwp + i) * ldw
                partial = WG * (i + 1) > P
                if partial:
                    k("v_cmp_gt_u32_e32 vcc_lo, %d, v0" % (P - WG * i))
                    k("s_and_saveexec_b32 s%d, vcc_lo" % sEx)
                k("global_load_b%d v[%d:%d], v%d, s[%d:%d]" % (piece * 8, dst, dst + ldw - 1, vwg + i, sb_, sb_ + 1))
                if partial:
                    k("s_mov_b32 exec_lo, s%d" % sEx)

    def store_w(f, nwp, ppr):
        piece = FMT[f]["piece"]
        P = wpieces(f, ppr)
        ldw = piece // 4
        sb = segb[f]
        for g in range(wgroups):
            for i in range(nwp):
                src = vwpf + (g * nwp + i) * ldw
                partial = WG * (i + 1) > P
                if partial:
                    k("v_cmp_gt_u32_e32 vcc_lo, %d, v0" % (P - WG * i))
                    k("s_and_saveexec_b32 s%d, vcc_lo" % sEx)
                off = WOFF + g * rows_per_group * sb + WG * i * piece
                if piece == 16:
                    k("ds_store_b128 v%d, v[%d:%d] offset:%d" % (vtid16, src, src + 3, off))
                else:
                    k("ds_store_b64 v%d, v[%d:%d] offset:%d" % (vtid8, src, src + 1, off))
                if partial:
                    k("s_mov_b32 exec_lo, s%d" % sEx)

    def issue_x(sbase):
        P = BM * XPC
        for i in range(NXP):
            partial = WG * (i + 1) > P
            # rows >= R are not loaded at all (their LDS rows are never stored)
            if partial:
                k("v_cmp_gt_u32_e32 vcc_lo, %d, v0" % (P - WG * i))
                k("s_and_saveexec_b32 s%d, vcc_lo" % sEx)
            k("global_load_b128 v[%d:%d], v%d, s[%d:%d]" % (vxpf + 4 * i, vxpf + 4 * i + 3, vxg + i, sbase, sbase + 1))
            if partial:
                k("s_mov_b32 exec_lo, s%d" % sEx)

    def store_x():
        P = BM * XPC
        for i in range(NXP):
            partial = WG * (i + 1) > P
            if partial:
                k("v_cmp_gt_u32_e32 vcc_lo, %d, v0" % (P - WG * i))
                k("s_and_saveexec_b32 s%d, vcc_lo" % sEx)
            k(
                "ds_store_2addr_b64 v%d, v[%d:%d], v[%d:%d] offset0:0 offset1:1"
                % (vxl + i, vxpf + 4 * i, vxpf + 4 * i + 1, vxpf + 4 * i + 2, vxpf + 4 * i + 3)
            )
            if partial:
                k("s_mov_b32 exec_lo, s%d" % sEx)

    for f in fmts:
        k.lab(bodies[f])
        fm = FMT[f]
        sbsz = segb[f]
        nsteps = BK // 32
        if f == "IQ4_XS":
            k("v_lshlrev_b32 v%d, 3, v0" % vtid8)  # tid*8 for 8-B pieces
        setup_lane_lds()
        for tn in range(TN):
            wave_rows(tn, f)
        # this wave's first output column and activity
        k("s_mul_i32 s%d, s%d, %d" % (sTmp, sw, 16 if epi == "swiglu" else 16 * TN))
        k("s_add_u32 s%d, s%d, s%d" % (sTmp + 1, sN0, sTmp))  # wave col0 within segment
        k("s_cmp_lt_u32 s%d, s%d" % (sTmp + 1, sNseg))
        k("s_cselect_b32 s%d, 1, 0" % sAct)
        # column mask for stores: col = wave_col0 + lane16 (+16 tn) < Nseg  (per tn computed at store)
        # tile weight base: W + n0*rowbytes
        k("s_mul_i32 s%d, s%d, %d" % (sTmp, sN0, rowbytes(f, K)))
        s_add64(k, sW, sW, "s%d" % sTmp)
        if epi == "swiglu":
            s_add64(k, sW2, sW2, "s%d" % sTmp)
        nwp, ppr = w_offsets(f)

        # ------------- single M-tile (dense and dynamic MoE both dispatch 1 M-tile per WG)
        # nT = ceil(R/16)
        k("s_add_u32 s%d, s%d, 15" % (sNT, sR))
        k("s_lshr_b32 s%d, s%d, 4" % (sNT, sNT))
        x_offsets()
        # chunk bases
        k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sWc, sWc + 1, sW, sW + 1))
        if epi == "swiglu":
            k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sW2c, sW2c + 1, sW2, sW2 + 1))
        k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sXc, sXc + 1, sX, sX + 1))
        # prologue: chunk 0
        issue_w(f, nwp, ppr, sWc, sW2c)
        issue_x(sXc)
        k("s_waitcnt vmcnt(0)")
        k("s_barrier")
        store_w(f, nwp, ppr)
        store_x()
        k("s_waitcnt lgkmcnt(0)")
        k("s_barrier")
        for i in range(NACC):
            k("v_mov_b32 v%d, 0" % (vacc + i))
        k("s_mov_b32 s%d, 0" % sKc)
        lk = k.new("kloop")
        lcomp_end = k.new("compend")
        k.lab(lk)
        if nK > 1:
            lnopf = k.new("nopf")
            k("s_cmp_ge_u32 s%d, %d" % (sKc, nK - 1))
            k("s_cbranch_scc1 %s" % lnopf)
            s_add64(k, sWc, sWc, sbsz)
            if epi == "swiglu":
                s_add64(k, sW2c, sW2c, sbsz)
            s_add64(k, sXc, sXc, XCH)
            issue_w(f, nwp, ppr, sWc, sW2c)
            if cfg.get("xpf", True):
                issue_x(sXc)
            k.lab(lnopf)
        # ---- compute chunk from LDS (versions by nT)
        k("s_cmp_eq_u32 s%d, 0" % sAct)
        k("s_cbranch_scc1 %s" % lcomp_end)
        vers = [k.new("nt%d_" % n) for n in range(1, TM + 1)]
        for n in range(1, TM):
            k("s_cmp_eq_u32 s%d, %d" % (sNT, n))
            k("s_cbranch_scc1 %s" % vers[n - 1])
        k("s_branch %s" % vers[TM - 1])
        for nt in range(1, TM + 1):
            k.lab(vers[nt - 1])
            emit_chunk(k, f, decs[f], nt, TN, nsteps, vXa, vXd, vWr, vWrH, vA, vdv, vT, vacc, vtmp, fm, TM)
            k("s_branch %s" % lcomp_end)
        k.lab(lcomp_end)
        if nK > 1:
            lnost = k.new("nost")
            k("s_cmp_ge_u32 s%d, %d" % (sKc, nK - 1))
            k("s_cbranch_scc1 %s" % lnost)
            if not cfg.get("xpf", True):
                issue_x(sXc)
            k("s_waitcnt vmcnt(0)")
            k("s_barrier")
            store_w(f, nwp, ppr)
            store_x()
            k("s_waitcnt lgkmcnt(0)")
            k("s_barrier")
            k.lab(lnost)
            k("s_add_u32 s%d, s%d, 1" % (sKc, sKc))
            k("s_cmp_lt_u32 s%d, %d" % (sKc, nK))
            k("s_cbranch_scc1 %s" % lk)

        # ------------- epilogue
        if epi == "f32" or epi == "wstore":
            emit_store(
                k,
                mode,
                epi,
                TM,
                TN,
                vacc,
                vl,
                v16,
                vh,
                sw,
                sR,
                sRow0,
                sY,
                sN0,
                sNseg,
                sAct,
                sTmp,
                sCm,
                vt2,
                vtmp,
                f,
                K,
                cfg,
                sSW if mode == "dn" else None,
                vdv,
            )
        else:
            emit_swiglu_q8(k, mode, TM, vacc, v16, vh, sw, sR, sRow0, sY, sN0, sAct, sTmp, vt2, vtmp, vT, vA, HP, BM, c)
        k("s_branch %s" % lend)
    k.lab(lend)
    k("s_endpgm")
    k.notes.update(
        {
            "BM": BM,
            "BK": BK,
            "nK": nK,
            "LDS": LDS,
            "block": WG,
            "K": K,
            "segs": segs,
            "TM": TM,
            "TN": TN,
            "mode": mode,
            "epi": epi,
            "CMAX": CMAX,
            "XP": XP,
            "WOFF": WOFF,
        }
    )
    return k


def emit_chunk(k, f, decs, nt, TN, nsteps, vXa, vXd, vWr, vWrH, vA, vdv, vT, vacc, vtmp, fm, TM):
    """One LDS chunk: nsteps block steps of 32 K, nt active 16-row subtiles."""
    q6 = f == "Q6_K"
    mn = fm["mn"]
    nb = 2 if q6 else 1
    neg = "[1,1,0]" if fm["sb"] else "[1,0,0]"
    a_stride = 4 if TARGET_ARCH == "gfx1201" else 8
    for j in range(nsteps):
        # LDS loads: weights for every tn, A + dval (+sval) for tm 0
        for tn in range(TN):
            decs[tn].loads(j, vWr + tn, None if vWrH is None else vWrH + tn)

        def a_loads(tm, buf, j=j):
            a = vA + a_stride * buf
            base = tm * 16 * k_XP[0]
            o = base + 40 * j
            if TARGET_ARCH == "gfx1201":
                # vXa already includes (lane >> 4) * 8: load k=0..7/8..15 into a[0:1], k=16..23/24..31 into a[2:3]
                k("ds_load_b64 v[%d:%d], v%d offset:%d" % (a, a + 1, vXa, o + 8))
                k("ds_load_b64 v[%d:%d], v%d offset:%d" % (a + 2, a + 3, vXa, o + 24))
            else:
                for q in range(4):
                    k("ds_load_b64 v[%d:%d], v%d offset:%d" % (a + 2 * q, a + 2 * q + 1, vXa, o + 8 + 8 * q))
            k("ds_load_b32 v%d, v%d offset:%d" % (vdv + 2 * buf, vXd, o))
            if mn:
                k("ds_load_b32 v%d, v%d offset:%d" % (vdv + 2 * buf + 1, vXd, o + 4))

        a_loads(0, 0)
        k("s_waitcnt lgkmcnt(0)")
        for tn in range(TN):
            decs[tn].decode(j)
        for tm in range(nt):
            buf = tm % 3
            if tm + 1 < nt:
                a_loads(tm + 1, (tm + 1) % 3)
            a = vA + a_stride * buf
            if TARGET_ARCH == "gfx1201":
                for tn in range(TN):
                    d = decs[tn]
                    T = vT + ((tm % 2) * TN + tn) * 8 * nb
                    if q6:
                        k(
                            "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], 0 neg_lo:%s"
                            % (T, T + 7, a, a + 1, d.B, d.B + 1, neg)
                        )
                        k(
                            "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], 0 neg_lo:%s"
                            % (T + 8, T + 15, a + 2, a + 3, d.B + 2, d.B + 3, neg)
                        )
                    else:
                        k(
                            "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], 0 neg_lo:%s"
                            % (T, T + 7, a, a + 1, d.B, d.B + 1, neg)
                        )
                if not q6:
                    for tn in range(TN):
                        d = decs[tn]
                        T = vT + ((tm % 2) * TN + tn) * 8
                        k(
                            "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d] neg_lo:%s"
                            % (T, T + 7, a + 2, a + 3, d.B + 2, d.B + 3, T, T + 7, neg)
                        )
            else:
                for tn in range(TN):
                    d = decs[tn]
                    T = vT + ((tm % 2) * TN + tn) * 8 * nb
                    if q6:
                        k(
                            "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], 0 neg_lo:%s"
                            % (T, T + 7, a, a + 3, d.B, d.B + 3, neg)
                        )
                        k(
                            "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], 0 neg_lo:%s"
                            % (T + 8, T + 15, a + 4, a + 7, d.B + 4, d.B + 7, neg)
                        )
                    else:
                        k(
                            "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], 0 neg_lo:%s"
                            % (T, T + 7, a, a + 3, d.B, d.B + 3, neg)
                        )
                if not q6:
                    for tn in range(TN):
                        d = decs[tn]
                        T = vT + ((tm % 2) * TN + tn) * 8
                        k(
                            "v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d] neg_lo:%s"
                            % (T, T + 7, a + 4, a + 7, d.B + 4, d.B + 7, T, T + 7, neg)
                        )
            if tm > 0:
                epi_tile(k, tm - 1, (tm - 1) % 3, decs, TN, vT, vacc, vdv, vtmp, mn, q6, nb)
            if tm + 1 < nt:
                k("s_waitcnt lgkmcnt(0)")
        epi_tile(k, nt - 1, (nt - 1) % 3, decs, TN, vT, vacc, vdv, vtmp, mn, q6, nb)


k_XP = [0]


def epi_tile(k, tm, buf, decs, TN, vT, vacc, vdv, vtmp, mn, q6, nb):
    dval = vdv + 2 * buf
    sval = dval + 1
    for tn in range(TN):
        d = decs[tn]
        T = vT + ((tm % 2) * TN + tn) * 8 * nb
        acc = vacc + (tm * TN + tn) * 8
        for half in range(nb):
            Th = T + 8 * half
            dw = d.dw if half == 0 else d.dw1
            for v in range(8):
                rs = v if TARGET_ARCH == "gfx1201" else 2 * v
                k("v_cvt_f32_i32_e32 v%d, v%d" % (Th + v, Th + v))
                k("v_mul_f32_dpp v%d, v%d, v%d row_share:%d row_mask:0xf bank_mask:0xf" % (vtmp, dval, dw, rs))
                k("v_fmac_f32_e32 v%d, v%d, v%d" % (acc + v, Th + v, vtmp))
                if mn and half == 0:
                    k(
                        "v_fmac_f32_dpp v%d, v%d, v%d row_share:%d row_mask:0xf bank_mask:0xf"
                        % (acc + v, sval, d.nm, rs)
                    )


def emit_row_store(
    k, TM, TN, vacc, v16, vh, sw, sR, sYrow, ldy, sColW, sNseg, sTmp, sCm, vt2, vtmp, colstep, storefn=None
):
    """Store acc tiles as f32 rows: Y[row][col], row = 16tm+2v+h (< R), col = sColW + 16tn + lane16 (< Nseg).
    sYrow = SGPR pair: base of row 0. ldy bytes."""
    vo = vt2
    for tn in range(TN):
        lnext = k.new("st_tn")
        # col = sColW + 16tn + lane16
        k("s_add_u32 s%d, s%d, %d" % (sTmp, sColW, colstep * tn))
        k("s_cmp_lt_u32 s%d, s%d" % (sTmp, sNseg))
        k("s_cbranch_scc0 %s" % lnext)
        k("v_add_nc_u32 v%d, s%d, v%d" % (vo + 1, sTmp, v16))
        k("v_cmp_gt_u32_e64 s%d, s%d, v%d" % (sCm, sNseg, vo + 1))
        k("v_lshlrev_b32 v%d, 2, v%d" % (vo + 1, vo + 1))
        if TARGET_ARCH == "gfx1201":
            k("v_mad_u32_u24 v%d, %d, v%d, v%d" % (vo, 8 * ldy, vh, vo + 1))  # h*8*ldy + col*4
        else:
            k("v_mad_u32_u24 v%d, %d, v%d, v%d" % (vo, ldy, vh, vo + 1))  # h*ldy + col*4
        for tm in range(TM):
            ltm = k.new("st_tm")
            k("s_cmp_le_u32 s%d, %d" % (sR, 16 * tm))
            k("s_cbranch_scc1 %s" % ltm)
            acc = vacc + (tm * TN + tn) * 8
            for v in range(8):
                r0 = 16 * tm + (v if TARGET_ARCH == "gfx1201" else 2 * v)
                lskip = k.new("st_v")
                k("s_sub_i32 s%d, s%d, %d" % (sTmp + 1, sR, r0))
                k("s_cmp_lt_i32 s%d, 1" % (sTmp + 1))
                k("s_cbranch_scc1 %s" % lskip)
                if TARGET_ARCH == "gfx1201":
                    k("s_cmp_le_u32 s%d, 8" % (sTmp + 1))
                else:
                    k("s_cmp_eq_u32 s%d, 1" % (sTmp + 1))
                k("s_cselect_b32 s%d, 0xffff, -1" % (sTmp + 1))
                k("s_and_b32 exec_lo, s%d, s%d" % (sTmp + 1, sCm))
                k("s_add_u32 s%d, s%d, %s" % (sTmp + 2, sYrow, h(r0 * ldy)))
                k("s_addc_u32 s%d, s%d, 0" % (sTmp + 3, sYrow + 1))
                if storefn:
                    storefn(acc + v, v, tm)
                k("global_store_b32 v%d, v%d, s[%d:%d]" % (vo, acc + v, sTmp + 2, sTmp + 3))
                k("s_mov_b32 exec_lo, -1")
                k.lab(lskip)
            k.lab(ltm)
        k.lab(lnext)


def emit_store(
    k,
    mode,
    epi,
    TM,
    TN,
    vacc,
    vl,
    v16,
    vh,
    sw,
    sR,
    sRow0,
    sY,
    sN0,
    sNseg,
    sAct,
    sTmp,
    sCm,
    vt2,
    vtmp,
    f,
    K,
    cfg,
    sSW,
    vdv,
):
    (cfg.get("ldy", None))
    lend = k.new("epi_end")
    k("s_cmp_eq_u32 s%d, 0" % sAct)
    k("s_cbranch_scc1 %s" % lend)
    if mode == "dense":
        segs = cfg["segs"]
        # per-segment ldy: override cfg["ldy"] or N_seg * 4
        ldy_ovr = cfg.get("ldy", None)
        ldys = [ldy_ovr] if ldy_ovr is not None else sorted({n * 4 for _, n in segs})
        sYrow = k.sa(2, align=2)
        sColW = k.sa(1)
        k("s_mul_i32 s%d, s%d, %d" % (sColW, sw, 16 * TN))
        k("s_add_u32 s%d, s%d, s%d" % (sColW, sColW, sN0))
        if len(ldys) == 1:
            ld = ldys[0]
            k("s_mul_i32 s%d, s%d, %d" % (sTmp, sRow0, ld))
            s_add64(k, sYrow, sY, "s%d" % sTmp)
            emit_row_store(k, TM, TN, vacc, v16, vh, sw, sR, sYrow, ld, sColW, sNseg, sTmp, sCm, vt2, vtmp, 16)
        else:
            for ld in ldys:
                lnx = k.new("ld")
                ns = [n for _, n in segs if n * 4 == ld]
                # branch on Nseg membership
                lgo = k.new("ldgo")
                for n in ns:
                    k("s_cmp_eq_u32 s%d, %d" % (sNseg, n))
                    k("s_cbranch_scc1 %s" % lgo)
                k("s_branch %s" % lnx)
                k.lab(lgo)
                k("s_mul_i32 s%d, s%d, %d" % (sTmp, sRow0, ld))
                s_add64(k, sYrow, sY, "s%d" % sTmp)
                emit_row_store(k, TM, TN, vacc, v16, vh, sw, sR, sYrow, ld, sColW, sNseg, sTmp, sCm, vt2, vtmp, 16)
                k("s_branch %s" % lend)
                k.lab(lnx)
    else:
        # MoE down: weighted by slot_w, Ypair[slot][2048]
        ld = 2048 * 4
        sYrow = k.sa(2, align=2)
        sColW = k.sa(1)
        k("s_mul_i32 s%d, s%d, %d" % (sColW, sw, 16 * TN))
        k("s_add_u32 s%d, s%d, s%d" % (sColW, sColW, sN0))
        k("s_mul_i32 s%d, s%d, %d" % (sTmp, sRow0, ld))
        s_add64(k, sYrow, sY, "s%d" % sTmp)
        # wval per tm: lane L reads slot_w[row0 + 16tm + min((L%16)^(L>>4), R-1-16tm)]
        sWb = k.sa(2, align=2)
        k("s_lshl_b32 s%d, s%d, 2" % (sTmp, sRow0))
        s_add64(k, sWb, sSW, "s%d" % sTmp)
        vw = vt2 + 2
        vi = vt2 + 3
        for tm in range(TM):
            ltm = k.new("w_tm")
            k("s_cmp_le_u32 s%d, %d" % (sR, 16 * tm))
            k("s_cbranch_scc1 %s" % ltm)
            if TARGET_ARCH == "gfx1201":
                k("v_and_b32 v%d, 7, v%d" % (vi, v16))
                k("v_lshl_or_b32 v%d, v%d, 3, v%d" % (vi, vh, vi))
            else:
                k("v_xor_b32 v%d, v%d, v%d" % (vi, v16, vh))
            k("v_add_nc_u32 v%d, %d, v%d" % (vi, 16 * tm, vi))
            k("s_sub_u32 s%d, s%d, 1" % (sTmp, sR))
            k("v_min_u32 v%d, s%d, v%d" % (vi, sTmp, vi))
            k("v_lshlrev_b32 v%d, 2, v%d" % (vi, vi))
            k("global_load_b32 v%d, v%d, s[%d:%d]" % (vw, vi, sWb, sWb + 1))
            k("s_waitcnt vmcnt(0)")
            for tn in range(TN):
                acc = vacc + (tm * TN + tn) * 8
                for v in range(8):
                    rs = v if TARGET_ARCH == "gfx1201" else 2 * v
                    k(
                        "v_mul_f32_dpp v%d, v%d, v%d row_share:%d row_mask:0xf bank_mask:0xf"
                        % (acc + v, vw, acc + v, rs)
                    )
            k.lab(ltm)
        emit_row_store(k, TM, TN, vacc, v16, vh, sw, sR, sYrow, ld, sColW, sNseg, sTmp, sCm, vt2, vtmp, 16)
    k.lab(lend)


def emit_swiglu_q8(k, mode, TM, vacc, v16, vh, sw, sR, sRow0, sH, sN0, sAct, sTmp, vt2, vtmp, vx, vS, HP, BM, c):
    """acc[tm][0] = gate, acc[tm][1] = up (16 cols per wave). h = silu(g)*u -> LDS [BM][64] f32,
    then 128 lanes quantize 64 rows x 2 blocks of 32 to Plasm Q8_1 at H[row0+row][(n0/32)+blk]."""
    k("s_barrier")  # all waves done with the X/W LDS tiles
    lskip = k.new("sw_skip")
    k("s_cmp_eq_u32 s%d, 0" % sAct)
    k("s_cbranch_scc1 %s" % lskip)
    va = vt2
    # LDS addr = row*HP + col*4, row = 16tm+2v+h, col = 16w + lane16
    k("s_lshl_b32 s%d, s%d, 4" % (sTmp, sw))
    k("v_add_nc_u32 v%d, s%d, v%d" % (va, sTmp, v16))
    k("v_lshlrev_b32 v%d, 2, v%d" % (va, va))
    k("v_mad_u32_u24 v%d, %d, v%d, v%d" % (va, 8 * HP if TARGET_ARCH == "gfx1201" else HP, vh, va))
    sl2e = s_const(k, 0xBFB8AA3B)  # -log2(e)
    for tm in range(TM):
        ltm = k.new("sw_tm")
        k("s_cmp_le_u32 s%d, %d" % (sR, 16 * tm))
        k("s_cbranch_scc1 %s" % ltm)
        g = vacc + (tm * 2 + 0) * 8
        u = vacc + (tm * 2 + 1) * 8
        e = vS
        for v in range(8):
            k("v_mul_f32_e32 v%d, s%d, v%d" % (e + v, sl2e, g + v))
        for v in range(8):
            k("v_exp_f32_e32 v%d, v%d" % (e + v, e + v))
        k.depctr()
        for v in range(8):
            k("v_add_f32_e32 v%d, 1.0, v%d" % (e + v, e + v))
        for v in range(8):
            k("v_rcp_f32_e32 v%d, v%d" % (e + v, e + v))
        k.depctr()
        for v in range(8):
            k("v_mul_f32_e32 v%d, v%d, v%d" % (e + v, g + v, e + v))
            k("v_mul_f32_e32 v%d, v%d, v%d" % (e + v, e + v, u + v))
            r_off = (16 * tm + (v if TARGET_ARCH == "gfx1201" else 2 * v)) * HP
            k("ds_store_b32 v%d, v%d offset:%d" % (va, e + v, r_off))
        k.lab(ltm)
    k.lab(lskip)
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # quantize: tid -> row = tid>>1, blk = tid&1
    lq = k.new("q_skip")
    vr_ = vt2 + 1
    vb = vt2 + 2
    k("v_lshrrev_b32 v%d, 1, v0" % vr_)
    k("v_and_b32 v%d, 1, v0" % vb)
    k("v_cmp_gt_u32_e32 vcc_lo, s%d, v%d" % (sR, vr_))
    sEx2 = k.sa(1)
    k("s_and_saveexec_b32 s%d, vcc_lo" % sEx2)
    k("s_cbranch_execz %s" % lq)
    # LDS address
    k("v_mul_u32_u24 v%d, %d, v%d" % (va, HP, vr_))
    k("v_lshl_add_u32 v%d, v%d, 7, v%d" % (va, vb, va))
    x = vx  # 32 regs (xpf area is free here)
    for q in range(8):
        k("ds_load_b128 v[%d:%d], v%d offset:%d" % (x + 4 * q, x + 4 * q + 3, va, 16 * q))
    k("s_waitcnt lgkmcnt(0)")
    am, dd, inv, sm, _qf, pk = vS, vS + 1, vS + 2, vS + 3, vS + 4, vS + 5
    k("v_max_f32_e64 v%d, |v%d|, |v%d|" % (am, x, x + 1))
    for i in range(2, 32):
        k("v_max_f32_e64 v%d, v%d, |v%d|" % (am, am, x + i))
    k("v_mul_f32_e32 v%d, 0x3c010204, v%d" % (dd, am))
    k("v_rcp_f32_e32 v%d, v%d" % (inv, am))
    k.depctr()
    k("v_mul_f32_e32 v%d, 0x42fe0000, v%d" % (inv, inv))
    k("v_cmp_lt_f32_e32 vcc_lo, 0, v%d" % am)
    k("v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo" % (inv, inv))
    s127 = s_const(k, 0x42FE0000)
    sm127 = s_const(k, 0xC2FE0000)
    sFF = s_const(k, 0xFF)
    k("v_mov_b32 v%d, 0" % sm)
    for i in range(32):
        k("v_mul_f32_e32 v%d, v%d, v%d" % (x + i, x + i, inv))
        k("v_rndne_f32_e32 v%d, v%d" % (x + i, x + i))
        k("v_min_f32_e32 v%d, s%d, v%d" % (x + i, s127, x + i))
        k("v_max_f32_e32 v%d, s%d, v%d" % (x + i, sm127, x + i))
        k("v_add_f32_e32 v%d, v%d, v%d" % (sm, sm, x + i))
        k("v_cvt_i32_f32_e32 v%d, v%d" % (x + i, x + i))
        k("v_and_b32 v%d, s%d, v%d" % (x + i, sFF, x + i))
    for q in range(8):
        k("v_lshl_or_b32 v%d, v%d, 8, v%d" % (x + 4 * q, x + 4 * q + 1, x + 4 * q))
        k("v_lshl_or_b32 v%d, v%d, 16, v%d" % (x + 4 * q, x + 4 * q + 2, x + 4 * q))
        k("v_lshl_or_b32 v%d, v%d, 24, v%d" % (x + 4 * q, x + 4 * q + 3, x + 4 * q))
    k("v_mul_f32_e32 v%d, v%d, v%d" % (sm, dd, sm))
    # out offset: (row0 + row)*640 + (n0/32 + blk)*40 ; n0 is a multiple of 64
    sHb = k.sa(2, align=2)
    k("s_lshr_b32 s%d, s%d, 5" % (sTmp, sN0))
    k("s_mul_i32 s%d, s%d, 40" % (sTmp, sTmp))
    s_add64(k, sHb, sH, "s%d" % sTmp)
    k("s_mul_i32 s%d, s%d, 640" % (sTmp, sRow0))
    s_add64(k, sHb, sHb, "s%d" % sTmp)
    vo = vt2 + 3
    k("v_mul_u32_u24 v%d, 40, v%d" % (vo, vb))
    k("v_mad_u32_u24 v%d, 640, v%d, v%d" % (vo, vr_, vo))
    k("v_mov_b32 v%d, v%d" % (pk, dd))
    k("v_mov_b32 v%d, v%d" % (pk + 1, sm))
    k("global_store_b64 v%d, v[%d:%d], s[%d:%d]" % (vo, pk, pk + 1, sHb, sHb + 1))
    for q in range(4):
        k("v_mov_b32 v%d, v%d" % (pk, x + 4 * (2 * q)))
        k("v_mov_b32 v%d, v%d" % (pk + 1, x + 4 * (2 * q + 1)))
        k("global_store_b64 v%d, v[%d:%d], s[%d:%d] offset:%d" % (vo, pk, pk + 1, sHb, sHb + 1, 8 + 8 * q))
    k.lab(lq)
    k("s_mov_b32 exec_lo, -1")


# ----------------------------------------------------------------------------------------------
# bf16 family: Y[C][N] = X_f32[C][K] . W_bf16[N][K]^T  (router, PLE, indexer)
# ----------------------------------------------------------------------------------------------
def build_bf16(cfg):
    name, K, segs, CMAX = cfg["name"], cfg["K"], cfg["segs"], cfg["CMAX"]
    TM, TN = 2, 1
    BM = 32
    BK = 128
    nK = K // BK
    k = Kern(name)
    XP = BK * 2 + 16
    XHI = 0
    XLO = BM * XP
    WOFF = 2 * BM * XP
    WP = BK * 2 + 16
    LDS = (WOFF + 64 * WP + 511) // 512 * 512
    k.lds = LDS
    o_X = k.karg("X", 8)
    o_C = k.karg("C", 4)
    k.karg("pad", 4)
    o_W, o_Y = [], []
    for i in range(len(segs)):
        o_W.append(k.karg("W%d" % i, 8))
        o_Y.append(k.karg("Y%d" % i, 8))
    sX = k.load_karg64(o_X)
    sC = k.load_karg32(o_C)
    sWk = [k.load_karg64(o) for o in o_W]
    sYk = [k.load_karg64(o) for o in o_Y]
    k("s_waitcnt lgkmcnt(0)")
    _vl, v16, vh, sw, _vtt = lane_setup(k)
    lend = k.new("end")
    MB = CMAX // BM
    lg = MB.bit_length() - 1
    sMb, sNt, sRow0, sR, sN0, sNseg = [k.sa(1) for _ in range(6)]
    sW, sY = k.sa(2, align=2), k.sa(2, align=2)
    k("s_and_b32 s%d, s2, %d" % (sMb, MB - 1))
    k("s_lshr_b32 s%d, s2, %d" % (sNt, lg))
    k("s_mul_i32 s%d, s%d, %d" % (sRow0, sMb, BM))
    k("s_cmp_ge_u32 s%d, s%d" % (sRow0, sC))
    k("s_cbranch_scc1 %s" % lend)
    k("s_sub_u32 s%d, s%d, s%d" % (sR, sC, sRow0))
    k("s_min_u32 s%d, s%d, %d" % (sR, sR, BM))
    t0 = 0
    lbody = k.new("body")
    for i, (f, n) in enumerate(segs):
        assert f == "BF16" and n % 64 == 0
        nt = n // 64
        nxt = k.new("seg")
        k("s_cmp_lt_u32 s%d, %d" % (sNt, t0 + nt))
        k("s_cbranch_scc0 %s" % nxt)
        k("s_sub_u32 s%d, s%d, %d" % (sN0, sNt, t0))
        k("s_lshl_b32 s%d, s%d, 6" % (sN0, sN0))
        k("s_mov_b32 s%d, %d" % (sNseg, n))
        k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sW, sW + 1, sWk[i], sWk[i] + 1))
        k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sY, sY + 1, sYk[i], sYk[i] + 1))
        k("s_branch %s" % lbody)
        k.lab(nxt)
        t0 += nt
    k("s_branch %s" % lend)
    k.notes.update(NT=t0, MB=MB, grid_wg=t0 * MB)
    k.lab(lbody)
    sTmp = k.sa(4, align=2)
    sCm = k.sa(1)
    # W tile base: W + n0*2K
    k("s_mul_i32 s%d, s%d, %d" % (sTmp, sN0, 2 * K))
    s_add64(k, sW, sW, "s%d" % sTmp)
    # loaders: X pieces: p = tid + 128 i; r = p >> 5 (32 pieces of 16 B per 512-B row chunk), c = p & 31
    NXP = BM * (BK * 4 // 16) // WG  # 8
    NWP = 64 * (BK * 2 // 16) // WG  # 8
    vxg = k.va(NXP)
    vxpf = k.va(4 * NXP)
    vwg = k.va(NWP)
    vwpf = k.va(4 * NWP)
    vxs = k.va(1)
    vws = k.va(1)
    vt = k.va(6)
    vacc = k.va(TM * 8)
    vAh = k.va(TM * 8)
    vAl = k.va(TM * 8)
    vB = k.va(8)
    vXa = k.va(1)
    vWa = k.va(1)
    # X global offsets: row = min(row0 + (tid>>5) + 4i, C-1); off = row*4K + (tid&31)*16
    k("s_sub_u32 s%d, s%d, 1" % (sTmp, sC))
    k("v_lshrrev_b32 v%d, 5, v0" % vt)
    k("v_and_b32 v%d, 31, v0" % (vt + 1))
    k("v_lshlrev_b32 v%d, 4, v%d" % (vt + 1, vt + 1))
    for i in range(NXP):
        k("v_add3_u32 v%d, s%d, v%d, %d" % (vt + 2, sRow0, vt, 4 * i))
        k("v_min_u32 v%d, s%d, v%d" % (vt + 2, sTmp, vt + 2))
        k("v_mul_lo_u32 v%d, %d, v%d" % (vxg + i, 4 * K, vt + 2))
        k("v_add_nc_u32 v%d, v%d, v%d" % (vxg + i, vxg + i, vt + 1))
    # X LDS store addr: (tid>>5)*XP + (tid&31)*8
    k("v_and_b32 v%d, 31, v0" % (vt + 1))
    k("v_mul_u32_u24 v%d, %d, v%d" % (vxs, XP, vt))
    k("v_lshl_add_u32 v%d, v%d, 3, v%d" % (vxs, vt + 1, vxs))
    # W pieces: r = (tid>>4) + 8i, c = tid & 15: global (r*2K + c*16), LDS WOFF + r*WP + c*16
    k("v_lshrrev_b32 v%d, 4, v0" % vt)
    k("v_and_b32 v%d, 15, v0" % (vt + 1))
    k("v_lshlrev_b32 v%d, 4, v%d" % (vt + 1, vt + 1))
    for i in range(NWP):
        k("v_add_nc_u32 v%d, %d, v%d" % (vt + 2, 8 * i, vt))
        k("v_mul_u32_u24 v%d, %d, v%d" % (vwg + i, 2 * K, vt + 2))
        k("v_add_nc_u32 v%d, v%d, v%d" % (vwg + i, vwg + i, vt + 1))
    k("v_mul_u32_u24 v%d, %d, v%d" % (vws, WP, vt))
    k("v_add3_u32 v%d, v%d, v%d, %d" % (vws, vws, vt + 1, WOFF))
    # fragment read addresses
    k("v_mul_u32_u24 v%d, %d, v%d" % (vXa, XP, v16))
    if TARGET_ARCH == "gfx1201":
        # gfx12 wave32 bf16 WMMA: lane < 16 holds k=0..7 (16 B), lane >= 16 holds k=8..15 (+16 B)
        k("v_lshl_add_u32 v%d, v%d, 4, v%d" % (vXa, vh, vXa))
    k("s_lshl_b32 s%d, s%d, 4" % (sTmp, sw))
    k("v_add_nc_u32 v%d, s%d, v%d" % (vWa, sTmp, v16))
    k("v_mul_u32_u24 v%d, %d, v%d" % (vWa, WP, vWa))
    k("v_add_nc_u32 v%d, %d, v%d" % (vWa, WOFF, vWa))
    if TARGET_ARCH == "gfx1201":
        k("v_lshl_add_u32 v%d, v%d, 4, v%d" % (vWa, vh, vWa))
    sAct = k.sa(1)
    k("s_add_u32 s%d, s%d, s%d" % (sTmp + 1, sN0, sTmp))
    k("s_cmp_lt_u32 s%d, s%d" % (sTmp + 1, sNseg))
    k("s_cselect_b32 s%d, 1, 0" % sAct)
    for i in range(TM * 8):
        k("v_mov_b32 v%d, 0" % (vacc + i))
    sXc, sWc = k.sa(2, align=2), k.sa(2, align=2)
    sKc = k.sa(1)
    k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sXc, sXc + 1, sX, sX + 1))
    k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sWc, sWc + 1, sW, sW + 1))
    sPerm = s_const(k, 0x07060302)
    sHiM = s_const(k, 0xFFFF0000)

    def issue():
        for i in range(NWP):
            k("global_load_b128 v[%d:%d], v%d, s[%d:%d]" % (vwpf + 4 * i, vwpf + 4 * i + 3, vwg + i, sWc, sWc + 1))
        for i in range(NXP):
            k("global_load_b128 v[%d:%d], v%d, s[%d:%d]" % (vxpf + 4 * i, vxpf + 4 * i + 3, vxg + i, sXc, sXc + 1))

    def store():
        for i in range(NWP):
            k("ds_store_b128 v%d, v[%d:%d] offset:%d" % (vws, vwpf + 4 * i, vwpf + 4 * i + 3, 8 * i * WP))
        for i in range(NXP):
            x = vxpf + 4 * i
            # lo parts first (needs the f32 x), then hi packing
            for e in range(4):
                k("v_and_b32 v%d, s%d, v%d" % (vt + e, sHiM, x + e))
                k("v_sub_f32_e32 v%d, v%d, v%d" % (vt + e, x + e, vt + e))
            k("v_perm_b32 v%d, v%d, v%d, s%d" % (x, x + 1, x, sPerm))
            k("v_perm_b32 v%d, v%d, v%d, s%d" % (x + 1, x + 3, x + 2, sPerm))
            k("v_perm_b32 v%d, v%d, v%d, s%d" % (x + 2, vt + 1, vt, sPerm))
            k("v_perm_b32 v%d, v%d, v%d, s%d" % (x + 3, vt + 3, vt + 2, sPerm))
            k("ds_store_b64 v%d, v[%d:%d] offset:%d" % (vxs, x, x + 1, XHI + 4 * i * XP))
            k("ds_store_b64 v%d, v[%d:%d] offset:%d" % (vxs, x + 2, x + 3, XLO + 4 * i * XP))

    issue()
    k("s_waitcnt vmcnt(0)")
    store()
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    k("s_mov_b32 s%d, 0" % sKc)
    lk = k.new("kloop")
    k.lab(lk)
    lnopf = k.new("nopf")
    k("s_cmp_ge_u32 s%d, %d" % (sKc, nK - 1))
    k("s_cbranch_scc1 %s" % lnopf)
    s_add64(k, sXc, sXc, BK * 4)
    s_add64(k, sWc, sWc, BK * 2)
    issue()
    k.lab(lnopf)
    lce = k.new("ce")
    k("s_cmp_eq_u32 s%d, 0" % sAct)
    k("s_cbranch_scc1 %s" % lce)
    for kk in range(BK // 16):
        if TARGET_ARCH == "gfx1201":
            k("ds_load_b128 v[%d:%d], v%d offset:%d" % (vB, vB + 3, vWa, 32 * kk))
            for tm in range(TM):
                for _part, base, dst in ((0, XHI, vAh), (1, XLO, vAl)):
                    o = base + tm * 16 * XP + 32 * kk
                    a = dst + 8 * tm
                    k("ds_load_b128 v[%d:%d], v%d offset:%d" % (a, a + 3, vXa, o))
            k("s_waitcnt lgkmcnt(0)")
            for src in (vAh, vAl):
                for tm in range(TM):
                    acc = vacc + 8 * tm
                    a = src + 8 * tm
                    k(
                        "v_wmma_f32_16x16x16_bf16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]"
                        % (acc, acc + 7, a, a + 3, vB, vB + 3, acc, acc + 7)
                    )
        else:
            k("ds_load_b128 v[%d:%d], v%d offset:%d" % (vB, vB + 3, vWa, 32 * kk))
            k("ds_load_b128 v[%d:%d], v%d offset:%d" % (vB + 4, vB + 7, vWa, 32 * kk + 16))
            for tm in range(TM):
                for _part, base, dst in ((0, XHI, vAh), (1, XLO, vAl)):
                    o = base + tm * 16 * XP + 32 * kk
                    a = dst + 8 * tm
                    k("ds_load_b128 v[%d:%d], v%d offset:%d" % (a, a + 3, vXa, o))
                    k("ds_load_b128 v[%d:%d], v%d offset:%d" % (a + 4, a + 7, vXa, o + 16))
            k("s_waitcnt lgkmcnt(0)")
            for src in (vAh, vAl):
                for tm in range(TM):
                    acc = vacc + 8 * tm
                    a = src + 8 * tm
                    k(
                        "v_wmma_f32_16x16x16_bf16 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d]"
                        % (acc, acc + 7, a, a + 7, vB, vB + 7, acc, acc + 7)
                    )
    k.lab(lce)
    lnost = k.new("nost")
    k("s_cmp_ge_u32 s%d, %d" % (sKc, nK - 1))
    k("s_cbranch_scc1 %s" % lnost)
    k("s_waitcnt vmcnt(0)")
    k("s_barrier")
    store()
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    k.lab(lnost)
    k("s_add_u32 s%d, s%d, 1" % (sKc, sKc))
    k("s_cmp_lt_u32 s%d, %d" % (sKc, nK))
    k("s_cbranch_scc1 %s" % lk)
    # store
    lse = k.new("se")
    k("s_cmp_eq_u32 s%d, 0" % sAct)
    k("s_cbranch_scc1 %s" % lse)
    sColW = k.sa(1)
    k("s_lshl_b32 s%d, s%d, 4" % (sColW, sw))
    k("s_add_u32 s%d, s%d, s%d" % (sColW, sColW, sN0))
    ldy_ovr = cfg.get("ldy", None)
    ldys = [ldy_ovr] if ldy_ovr is not None else sorted({n * 4 for _, n in segs})
    sYrow = k.sa(2, align=2)
    vt2 = k.va(4)
    if len(ldys) == 1:
        ld = ldys[0]
        k("s_mul_i32 s%d, s%d, %d" % (sTmp, sRow0, ld))
        s_add64(k, sYrow, sY, "s%d" % sTmp)
        emit_row_store(k, TM, TN, vacc, v16, vh, sw, sR, sYrow, ld, sColW, sNseg, sTmp, sCm, vt2, vt, 16)
    else:
        for ld in ldys:
            lnx = k.new("ld")
            lgo = k.new("ldgo")
            for _, n in segs:
                if n * 4 == ld:
                    k("s_cmp_eq_u32 s%d, %d" % (sNseg, n))
                    k("s_cbranch_scc1 %s" % lgo)
            k("s_branch %s" % lnx)
            k.lab(lgo)
            k("s_mul_i32 s%d, s%d, %d" % (sTmp, sRow0, ld))
            s_add64(k, sYrow, sY, "s%d" % sTmp)
            emit_row_store(k, TM, TN, vacc, v16, vh, sw, sR, sYrow, ld, sColW, sNseg, sTmp, sCm, vt2, vt, 16)
            k("s_branch %s" % lse)
            k.lab(lnx)
    k.lab(lse)
    k.lab(lend)
    k("s_endpgm")
    k.notes.update(
        {
            "BM": BM,
            "BK": BK,
            "nK": nK,
            "LDS": LDS,
            "block": WG,
            "K": K,
            "segs": segs,
            "TM": TM,
            "TN": TN,
            "mode": "bf16",
            "epi": "f32",
            "CMAX": CMAX,
        }
    )
    return k


# ----------------------------------------------------------------------------------------------
# MoE grouping: (token, expert) pairs -> per-expert contiguous slots, deterministic order
# ----------------------------------------------------------------------------------------------
def build_group(CMAX):
    """One workgroup of 1024 threads. In: topk_ids u32[C][8], topk_w f32[C][8], C.
    Out: einfo {u32 off, u32 cnt}[256] followed by the M-tile lists (EINFO_TILES), slot_tok u32[C*8],
    slot_w f32[C*8], tok_slot u32[C][8].
    Slots of expert e are off[e] .. off[e]+cnt[e]-1 in ascending token order (bitmap ranks)."""
    name = "pf_gemm_moe_group_c%d" % CMAX
    k = Kern(name)
    NW = CMAX // 32  # bitmap dwords per expert
    CNT = 256 * NW * 4
    LDS = CNT + 256 * 4 * 2
    k.lds = (LDS + 511) // 512 * 512
    o = [k.karg(n, 8) for n in ("topk_ids", "topk_w")]
    oc = k.karg("C", 4)
    k.karg("pad", 4)
    oo = [k.karg(n, 8) for n in ("einfo", "slot_tok", "slot_w", "tok_slot")]
    sI, sWt = k.load_karg64(o[0]), k.load_karg64(o[1])
    sC = k.load_karg32(oc)
    sE, sST, sSW, sTS = [k.load_karg64(x) for x in oo]
    k("s_waitcnt lgkmcnt(0)")
    v = [k.va(1) for _ in range(12)]
    t = v[0]
    # 1. zero bitmap: 256*NW dwords, 1024 threads
    k("v_mov_b32 v%d, 0" % v[1])
    k("v_lshlrev_b32 v%d, 2, v0" % t)
    for i in range((256 * NW + 1023) // 1024):
        k("ds_store_b32 v%d, v%d offset:%d" % (t, v[1], 4096 * i))
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # 2. set bits: pair p = tid + 1024 i (p < C*8): e = ids[p], t = p >> 3
    sP = k.sa(1)
    k("s_lshl_b32 s%d, s%d, 3" % (sP, sC))
    NPT = CMAX * 8 // 1024
    ids = [k.va(1) for _ in range(NPT)]
    for i in range(NPT):
        k.new("set")
        k("v_add_nc_u32 v%d, %d, v0" % (v[2], 1024 * i))
        k("v_cmp_gt_u32_e32 vcc_lo, s%d, v%d" % (sP, v[2]))
        k("s_and_saveexec_b32 s%d, vcc_lo" % k.sa(1))
        k("v_lshlrev_b32 v%d, 2, v%d" % (v[3], v[2]))
        k("global_load_b32 v%d, v%d, s[%d:%d]" % (ids[i], v[3], sI, sI + 1))
        k("s_waitcnt vmcnt(0)")
        k("v_lshrrev_b32 v%d, 3, v%d" % (v[4], v[2]))  # token
        k("v_lshrrev_b32 v%d, 5, v%d" % (v[5], v[4]))  # token >> 5
        k("v_mad_u32_u24 v%d, %d, v%d, v%d" % (v[5], NW, ids[i], v[5]))  # e*NW + (t>>5)
        k("v_lshlrev_b32 v%d, 2, v%d" % (v[5], v[5]))
        k("v_and_b32 v%d, 31, v%d" % (v[6], v[4]))
        k("v_lshlrev_b32 v%d, v%d, 1" % (v[6], v[6]))
        k("ds_or_b32 v%d, v%d" % (v[5], v[6]))
        k("s_mov_b32 exec_lo, -1")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # 3. counts: thread e < 256: cnt = sum popc(bitmap[e][w])
    sM256 = k.sa(1)
    k("v_cmp_gt_u32_e64 s%d, 256, v0" % sM256)
    k("s_mov_b32 exec_lo, s%d" % sM256)
    k("v_mul_u32_u24 v%d, %d, v0" % (v[1], NW * 4))
    k("v_mov_b32 v%d, 0" % v[2])
    for w in range(NW):
        k("ds_load_b32 v%d, v%d offset:%d" % (v[3], v[1], 4 * w))
        k("s_waitcnt lgkmcnt(0)")
        k("v_bcnt_u32_b32 v%d, v%d, v%d" % (v[2], v[3], v[2]))
    k("v_lshlrev_b32 v%d, 2, v0" % v[3])
    k("ds_store_b32 v%d, v%d offset:%d" % (v[3], v[2], CNT))  # cnt
    k("ds_store_b32 v%d, v%d offset:%d" % (v[3], v[2], CNT + 1024))  # scan buffer (inclusive)
    k("s_mov_b32 exec_lo, -1")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # 4. inclusive scan over 256 (Hillis-Steele, 8 steps) in buffer CNT+1024
    sMd = k.sa(1)
    for st in range(8):
        d = 1 << st
        k("v_cmp_le_u32_e64 s%d, %d, v0" % (sMd, d))
        k("s_and_b32 s%d, s%d, s%d" % (sMd, sMd, sM256))
        k("s_mov_b32 exec_lo, s%d" % sM256)
        k("v_lshlrev_b32 v%d, 2, v0" % v[3])
        k("v_mov_b32 v%d, 0" % v[4])
        k("ds_load_b32 v%d, v%d offset:%d" % (v[5], v[3], CNT + 1024))
        k("s_mov_b32 exec_lo, s%d" % sMd)
        k("ds_load_b32 v%d, v%d offset:%d" % (v[4], v[3], CNT + 1024 - 4 * d))
        k("s_mov_b32 exec_lo, s%d" % sM256)
        k("s_waitcnt lgkmcnt(0)")
        k("v_add_nc_u32 v%d, v%d, v%d" % (v[5], v[5], v[4]))
        k("s_mov_b32 exec_lo, -1")
        k("s_barrier")
        k("s_mov_b32 exec_lo, s%d" % sM256)
        k("ds_store_b32 v%d, v%d offset:%d" % (v[3], v[5], CNT + 1024))
        k("s_mov_b32 exec_lo, -1")
        k("s_waitcnt lgkmcnt(0)")
        k("s_barrier")
    # 5. einfo[e] = {incl - cnt, cnt}
    k("s_mov_b32 exec_lo, s%d" % sM256)
    k("v_lshlrev_b32 v%d, 2, v0" % v[3])
    k("ds_load_b32 v%d, v%d offset:%d" % (v[4], v[3], CNT))
    k("ds_load_b32 v%d, v%d offset:%d" % (v[5], v[3], CNT + 1024))
    k("s_waitcnt lgkmcnt(0)")
    k("v_sub_nc_u32 v%d, v%d, v%d" % (v[6], v[5], v[4]))
    k("v_mov_b32 v%d, v%d" % (v[7], v[4]))
    k("v_lshlrev_b32 v%d, 3, v0" % v[3])
    k("global_store_b64 v%d, v[%d:%d], s[%d:%d]" % (v[3], v[6], v[7], sE, sE + 1))
    k("s_mov_b32 exec_lo, -1")
    sx = k.sa(1)
    # 6. per pair: slot = off[e] + sum_{w < t>>5} popc(bm[e][w]) + popc(bm[e][t>>5] & ((1<<(t&31))-1))
    for i in range(NPT):
        k("v_add_nc_u32 v%d, %d, v0" % (v[2], 1024 * i))
        k("v_cmp_gt_u32_e32 vcc_lo, s%d, v%d" % (sP, v[2]))
        k("s_and_saveexec_b32 s%d, vcc_lo" % sx)
        k("v_lshrrev_b32 v%d, 3, v%d" % (v[4], v[2]))  # token t
        k("v_lshlrev_b32 v%d, 2, v%d" % (v[3], ids[i]))
        k("ds_load_b32 v%d, v%d offset:%d" % (v[5], v[3], CNT + 1024))  # inclusive
        k("ds_load_b32 v%d, v%d offset:%d" % (v[6], v[3], CNT))  # cnt
        k("v_mul_u32_u24 v%d, %d, v%d" % (v[7], NW * 4, ids[i]))  # bitmap row
        k("v_lshrrev_b32 v%d, 5, v%d" % (v[8], v[4]))  # word index of t
        k("s_waitcnt lgkmcnt(0)")
        k("v_sub_nc_u32 v%d, v%d, v%d" % (v[5], v[5], v[6]))  # off
        for w in range(NW):
            # word w < t>>5: full popcount; w == t>>5: masked
            k("ds_load_b32 v%d, v%d offset:%d" % (v[9], v[7], 4 * w))
            k("s_waitcnt lgkmcnt(0)")
            k("v_cmp_lt_u32_e32 vcc_lo, %d, v%d" % (w, v[8]))  # w < word
            k("v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo" % (v[10], v[9]))
            k("v_cmp_eq_u32_e32 vcc_lo, %d, v%d" % (w, v[8]))
            k("v_and_b32 v%d, 31, v%d" % (v[11], v[4]))
            k("v_bfe_u32 v%d, v%d, 0, v%d" % (v[11], v[9], v[11]))  # bits below t&31
            k("v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo" % (v[10], v[10], v[11]))
            k("v_bcnt_u32_b32 v%d, v%d, v%d" % (v[5], v[10], v[5]))
        # v5 = slot
        k("v_lshlrev_b32 v%d, 2, v%d" % (v[3], v[2]))
        k("global_load_b32 v%d, v%d, s[%d:%d]" % (v[6], v[3], sWt, sWt + 1))
        k("global_store_b32 v%d, v%d, s[%d:%d]" % (v[3], v[5], sTS, sTS + 1))
        k("v_lshlrev_b32 v%d, 2, v%d" % (v[7], v[5]))
        k("global_store_b32 v%d, v%d, s[%d:%d]" % (v[7], v[4], sST, sST + 1))
        k("s_waitcnt vmcnt(0)")
        k("global_store_b32 v%d, v%d, s[%d:%d]" % (v[7], v[6], sSW, sSW + 1))
        k("s_mov_b32 exec_lo, -1")
    # 7. the M-tile worklists of the einfo buffer (EINFO_TILES)
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    vdesc = k.va(4)
    for bm in sorted(EINFO_TILES):
        sh_bm, cnt_off, list_off = bm.bit_length() - 1, EINFO_TILES[bm]["cnt"], EINFO_TILES[bm]["list"]
        k("s_mov_b32 exec_lo, s%d" % sM256)
        k("v_lshlrev_b32 v%d, 2, v0" % v[3])
        k("ds_load_b32 v%d, v%d offset:%d" % (v[4], v[3], CNT))
        k("s_waitcnt lgkmcnt(0)")
        k("v_add_nc_u32 v%d, %d, v%d" % (v[5], bm - 1, v[4]))
        k("v_lshrrev_b32 v%d, %d, v%d" % (v[5], sh_bm, v[5]))
        k("ds_store_b32 v%d, v%d offset:0" % (v[3], v[5]))
        k("ds_store_b32 v%d, v%d offset:1024" % (v[3], v[5]))
        k("s_mov_b32 exec_lo, -1")
        k("s_waitcnt lgkmcnt(0)")
        k("s_barrier")
        for st in range(8):
            d = 1 << st
            k("v_cmp_le_u32_e64 s%d, %d, v0" % (sMd, d))
            k("s_and_b32 s%d, s%d, s%d" % (sMd, sMd, sM256))
            k("s_mov_b32 exec_lo, s%d" % sM256)
            k("v_lshlrev_b32 v%d, 2, v0" % v[3])
            k("v_mov_b32 v%d, 0" % v[4])
            k("ds_load_b32 v%d, v%d offset:1024" % (v[5], v[3]))
            k("s_mov_b32 exec_lo, s%d" % sMd)
            k("ds_load_b32 v%d, v%d offset:%d" % (v[4], v[3], 1024 - 4 * d))
            k("s_mov_b32 exec_lo, s%d" % sM256)
            k("s_waitcnt lgkmcnt(0)")
            k("v_add_nc_u32 v%d, v%d, v%d" % (v[5], v[5], v[4]))
            k("s_mov_b32 exec_lo, -1")
            k("s_barrier")
            k("s_mov_b32 exec_lo, s%d" % sM256)
            k("ds_store_b32 v%d, v%d offset:1024" % (v[3], v[5]))
            k("s_mov_b32 exec_lo, -1")
            k("s_waitcnt lgkmcnt(0)")
            k("s_barrier")
        k("s_mov_b32 exec_lo, s%d" % sM256)
        k("v_lshlrev_b32 v%d, 2, v0" % v[3])
        k("ds_load_b32 v%d, v%d offset:%d" % (v[4], v[3], CNT))
        k("ds_load_b32 v%d, v%d offset:%d" % (v[5], v[3], CNT + 1024))
        k("ds_load_b32 v%d, v%d offset:0" % (v[6], v[3]))
        k("ds_load_b32 v%d, v%d offset:1024" % (v[7], v[3]))
        k("s_waitcnt lgkmcnt(0)")
        k("v_sub_nc_u32 v%d, v%d, v%d" % (v[5], v[5], v[4]))  # off
        k("v_sub_nc_u32 v%d, v%d, v%d" % (v[8], v[7], v[6]))  # t0
        k("v_cmp_eq_u32_e32 vcc_lo, 255, v0")
        k("s_and_saveexec_b32 s%d, vcc_lo" % sx)
        k("v_mov_b32 v%d, %d" % (v[9], cnt_off))
        k("global_store_b32 v%d, v%d, s[%d:%d]" % (v[9], v[7], sE, sE + 1))
        k("s_mov_b32 exec_lo, s%d" % sx)
        k("v_mov_b32 v%d, v0" % (vdesc + 0))
        k("v_mov_b32 v%d, 0" % (vdesc + 3))
        k("v_mov_b32 v%d, 0" % v[9])
        lt_loop = k.new("tile_lp")
        lt_done = k.new("tile_dn")
        k.lab(lt_loop)
        k("v_cmp_lt_u32_e32 vcc_lo, v%d, v%d" % (v[9], v[6]))
        k("s_and_b32 exec_lo, exec_lo, vcc_lo")
        k("s_cbranch_execz %s" % lt_done)
        k("v_lshlrev_b32 v%d, %d, v%d" % (v[10], sh_bm, v[9]))
        k("v_add_nc_u32 v%d, v%d, v%d" % (vdesc + 1, v[5], v[10]))
        k("v_sub_nc_u32 v%d, v%d, v%d" % (vdesc + 2, v[4], v[10]))
        k("v_min_u32 v%d, %d, v%d" % (vdesc + 2, bm, vdesc + 2))
        k("v_add_nc_u32 v%d, v%d, v%d" % (v[11], v[8], v[9]))
        k("v_lshlrev_b32 v%d, 4, v%d" % (v[11], v[11]))
        k("v_add_nc_u32 v%d, %d, v%d" % (v[11], list_off, v[11]))
        k("global_store_b128 v%d, v[%d:%d], s[%d:%d]" % (v[11], vdesc, vdesc + 3, sE, sE + 1))
        k("v_add_nc_u32 v%d, 1, v%d" % (v[9], v[9]))
        k("s_branch %s" % lt_loop)
        k.lab(lt_done)
        k("s_mov_b32 exec_lo, -1")
        k("s_barrier")
    k("s_endpgm")
    k.notes.update({"block": 1024, "grid_wg": 1, "LDS": k.lds, "mode": "group", "CMAX": CMAX})
    return k


def build_combine():
    """out[t][n] = sum_{j<8} Ypair[tok_slot[t][j]][n] (j order). Grid C WGs x 256 threads, 8 cols/thread."""
    k = Kern("pf_gemm_moe_combine")
    o = [k.karg(n, 8) for n in ("out", "Ypair", "tok_slot")]
    sO, sY, sT = [k.load_karg64(x) for x in o]
    k("s_waitcnt lgkmcnt(0)")
    sl = k.sa(8, align=4)
    st = k.sa(2, align=2)
    k("s_lshl_b32 s%d, s2, 5" % st)
    k("s_load_b256 s[%d:%d], s[%d:%d], s%d" % (sl, sl + 7, sT, sT + 1, st))
    vo = k.va(1)
    k("v_lshlrev_b32 v%d, 5, v0" % vo)  # 8 floats per thread
    acc = k.va(8)
    x0 = k.va(8)
    x1 = k.va(8)
    vrow = k.va(1)
    k("s_waitcnt lgkmcnt(0)")
    # Pipelined 8-expert gather: keep next expert's 2x global_load_b128 in flight while adding current
    k("s_lshl_b32 s%d, s%d, 13" % (st, sl + 0))
    k("v_add_nc_u32 v%d, s%d, v%d" % (vrow, st, vo))
    k("global_load_b128 v[%d:%d], v%d, s[%d:%d]" % (acc, acc + 3, vrow, sY, sY + 1))
    k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:16" % (acc + 4, acc + 7, vrow, sY, sY + 1))
    k("s_lshl_b32 s%d, s%d, 13" % (st, sl + 1))
    k("v_add_nc_u32 v%d, s%d, v%d" % (vrow, st, vo))
    k("global_load_b128 v[%d:%d], v%d, s[%d:%d]" % (x0, x0 + 3, vrow, sY, sY + 1))
    k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:16" % (x0 + 4, x0 + 7, vrow, sY, sY + 1))
    for j in range(1, 8):
        cur = x0 if (j & 1) else x1
        nxt = x1 if (j & 1) else x0
        if j + 1 < 8:
            k("s_lshl_b32 s%d, s%d, 13" % (st, sl + j + 1))
            k("v_add_nc_u32 v%d, s%d, v%d" % (vrow, st, vo))
            k("global_load_b128 v[%d:%d], v%d, s[%d:%d]" % (nxt, nxt + 3, vrow, sY, sY + 1))
            k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:16" % (nxt + 4, nxt + 7, vrow, sY, sY + 1))
            k("s_waitcnt vmcnt(2)")
        else:
            k("s_waitcnt vmcnt(0)")
        for i in range(8):
            k("v_add_f32_e32 v%d, v%d, v%d" % (acc + i, acc + i, cur + i))
    k("s_lshl_b32 s%d, s2, 13" % st)
    k("v_add_nc_u32 v%d, s%d, v%d" % (vrow, st, vo))
    k("global_store_b128 v%d, v[%d:%d], s[%d:%d]" % (vrow, acc, acc + 3, sO, sO + 1))
    k("global_store_b128 v%d, v[%d:%d], s[%d:%d] offset:16" % (vrow, acc + 4, acc + 7, sO, sO + 1))
    k("s_endpgm")
    k.notes.update({"block": 256, "grid": "C", "LDS": 0, "mode": "combine"})
    return k


def build_dot():
    """y[t] = sum_k X[t][k] * w[k], K = 2048, f32 (shared-expert gate input). Grid C WGs x 32 threads."""
    K = 2048
    k = Kern("pf_gemm_dot_f32_k2048")
    o = [k.karg(n, 8) for n in ("y", "X", "w")]
    sYo, sX, sW = [k.load_karg64(x) for x in o]
    k("s_waitcnt lgkmcnt(0)")
    vo = k.va(1)
    k("v_lshlrev_b32 v%d, 4, v0" % vo)
    sx = k.sa(2, align=2)
    k("s_lshl_b32 s%d, s2, 13" % sx)
    s_add64(k, sx, sX, "s%d" % sx)
    acc = k.va(4)
    a = k.va(4)
    b = k.va(4)
    for i in range(4):
        k("v_mov_b32 v%d, 0" % (acc + i))
    vr = k.va(1)
    for r in range(K // 128):
        k("v_add_nc_u32 v%d, %d, v%d" % (vr, 512 * r, vo))
        k("global_load_b128 v[%d:%d], v%d, s[%d:%d]" % (a, a + 3, vr, sx, sx + 1))
        k("global_load_b128 v[%d:%d], v%d, s[%d:%d]" % (b, b + 3, vr, sW, sW + 1))
        k("s_waitcnt vmcnt(0)")
        for i in range(4):
            k("v_fmac_f32_e32 v%d, v%d, v%d" % (acc + i, a + i, b + i))
    k("v_add_f32_e32 v%d, v%d, v%d" % (acc, acc, acc + 1))
    k("v_add_f32_e32 v%d, v%d, v%d" % (acc + 2, acc + 2, acc + 3))
    k("v_add_f32_e32 v%d, v%d, v%d" % (acc, acc, acc + 2))
    for m in (1, 2, 4, 8):
        k("v_add_f32_dpp v%d, v%d, v%d row_xmask:%d row_mask:0xf bank_mask:0xf" % (acc, acc, acc, m))
    sl = k.sa(2, align=2)
    k("s_mov_b32 s%d, 0x76543210" % sl)
    k("s_mov_b32 s%d, 0xfedcba98" % (sl + 1))
    k("v_permlanex16_b32 v%d, v%d, s%d, s%d" % (acc + 1, acc, sl, sl + 1))
    k("v_add_f32_e32 v%d, v%d, v%d" % (acc, acc, acc + 1))
    k("v_cmp_eq_u32_e32 vcc_lo, 0, v0")
    k("s_and_saveexec_b32 s%d, vcc_lo" % k.sa(1))
    k("s_lshl_b32 s%d, s2, 2" % sl)
    k("v_mov_b32 v%d, s%d" % (vr, sl))
    k("global_store_b32 v%d, v%d, s[%d:%d]" % (vr, acc, sYo, sYo + 1))
    k("s_endpgm")
    k.notes.update({"block": 32, "grid": "C", "LDS": 0, "mode": "dot"})
    return k


# ----------------------------------------------------------------------------------------------
# Variant registry (Plasm in-memory formats, Unsloth UD-Q4_K_M 3260a77d)
# ----------------------------------------------------------------------------------------------
def variants(CMAX):
    c = CMAX
    V = []
    d = {"mode": "dense", "CMAX": c, "xpf": True}
    # trunk dense (Q4_0 repack + Q8_0 HC/beta-alpha; split gdn_ba so gdn_in stays <= 32 KiB LDS)
    V.append(dict(d, name="pf_gemm_gdn_in_c%d" % c, K=2048, segs=[("Q4_0", 12288)], TM=4, TN=1, epi="f32"))
    V.append(dict(d, name="pf_gemm_gdn_ba_c%d" % c, K=2048, segs=[("Q8_0", 64)], TM=2, TN=1, epi="f32"))
    V.append(
        dict(
            d,
            name="pf_gemm_qsa_in_c%d" % c,
            K=2048,
            segs=[("Q4_0", 8192), ("Q4_0", 512), ("Q4_0", 512)],
            TM=4,
            TN=1,
            epi="f32",
        )
    )
    V.append(dict(d, name="pf_gemm_out_c%d" % c, K=4096, segs=[("Q4_0", 2048)], TM=4, TN=1, epi="f32"))
    V.append(
        dict(d, name="pf_gemm_shexp_gu_c%d" % c, K=2048, segs=[("Q4_0", 512), ("Q4_0", 512)], TM=2, TN=2, epi="swiglu")
    )
    V.append(dict(d, name="pf_gemm_shexp_dn_c%d" % c, K=512, segs=[("Q4_0", 2048)], TM=4, TN=1, epi="f32"))
    V.append(dict(d, name="pf_gemm_hc_dn_c%d" % c, K=8192, segs=[("Q8_0", 260)], TM=2, TN=1, epi="f32", ldy=2048))
    V.append(dict(d, name="pf_gemm_hc_up_c%d" % c, K=256, segs=[("Q8_0", 8192)], TM=2, TN=1, epi="f32"))
    # MTP layer blk.40 (all Q5_K)
    V.append(dict(d, name="pf_gemm_mtp_eh_c%d" % c, K=4096, segs=[("Q5_K", 2048)], TM=4, TN=1, epi="f32"))
    V.append(
        dict(
            d,
            name="pf_gemm_mtp_qsa_in_c%d" % c,
            K=2048,
            segs=[("Q5_K", 8192), ("Q5_K", 512), ("Q5_K", 512)],
            TM=4,
            TN=1,
            epi="f32",
        )
    )
    V.append(dict(d, name="pf_gemm_mtp_out_c%d" % c, K=4096, segs=[("Q5_K", 2048)], TM=4, TN=1, epi="f32"))
    V.append(
        dict(
            d,
            name="pf_gemm_mtp_shexp_gu_c%d" % c,
            K=2048,
            segs=[("Q5_K", 512), ("Q5_K", 512)],
            TM=2,
            TN=2,
            epi="swiglu",
        )
    )
    V.append(dict(d, name="pf_gemm_mtp_shexp_dn_c%d" % c, K=512, segs=[("Q5_K", 2048)], TM=4, TN=1, epi="f32"))
    V.append(dict(d, name="pf_gemm_mtp_hc_dn_c%d" % c, K=8192, segs=[("Q5_K", 260)], TM=2, TN=1, epi="f32", ldy=2048))
    V.append(dict(d, name="pf_gemm_mtp_hc_up_c%d" % c, K=256, segs=[("Q5_K", 8192)], TM=4, TN=1, epi="f32"))
    # MoE experts (Q5_K uses TM=1 so LDS stays <= 32 KiB for 2 WG/CU; IQ4_XS/Q4_K use TM=2 for 2x weight reuse)
    for f in ("IQ4_XS", "Q4_K", "Q5_K"):
        V.append(
            {
                "mode": "gu",
                "CMAX": c,
                "xpf": False,
                "name": "pf_gemm_moe_gu_%s_c%d" % (f.lower().replace("_", ""), c),
                "K": 2048,
                "segs": [(f, 512), (f, 512)],
                "TM": 1 if f == "Q5_K" else 2,
                "TN": 2,
                "epi": "swiglu",
            }
        )
    for f in ("Q5_K", "Q6_K"):
        V.append(
            {
                "mode": "dn",
                "CMAX": c,
                "xpf": False,
                "name": "pf_gemm_moe_dn_%s_c%d" % (f.lower().replace("_", ""), c),
                "K": 512,
                "segs": [(f, 2048)],
                "TM": 1,
                "TN": 1,
                "epi": "wstore",
                "BK": 256 if f == "Q5_K" else 512,
            }
        )
    B = []
    B.append({"name": "pf_gemm_bf16_router_c%d" % c, "K": 2048, "segs": [("BF16", 256)], "CMAX": c})
    B.append({"name": "pf_gemm_bf16_ple_c%d" % c, "K": 2048, "segs": [("BF16", 8192), ("BF16", 2048)], "CMAX": c})
    B.append(
        {
            "name": "pf_gemm_bf16_indexer_c%d" % c,
            "K": 2048,
            "segs": [("BF16", 512), ("BF16", 128)],
            "CMAX": c,
            "ldy": 2560,
        }
    )
    return V, B


TARGET_ARCH = "gfx1151"


def generate(outdir, cmaxes=(128, 256, 512), arch="gfx1151"):
    global TARGET_ARCH
    if arch not in ("gfx1151", "gfx1201"):
        raise ValueError(f"unsupported arch {arch}")
    TARGET_ARCH = arch
    os.makedirs(outdir, exist_ok=True)
    if arch == "gfx1201":
        qctx_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
        if qctx_dir not in sys.path:
            sys.path.insert(0, qctx_dir)
        from gfx12_asm import translate_gfx11_to_gfx12
    else:
        translate_gfx11_to_gfx12 = None
    man = {}

    def put(k, cfgd):
        k_text = k.text(lds_static=k.lds)
        if translate_gfx11_to_gfx12 is not None:
            k_text = translate_gfx11_to_gfx12(k_text)
        fn = os.path.join(outdir, k.name + ".s")
        Path(fn).write_text(k_text)
        man[k.name] = {
            "kargs": k.kargs,
            "karg_size": k.karg_size,
            "vgpr": k.vtop,
            "sgpr": k.stop,
            "lds": k.lds,
            "notes": {kk: vv for kk, vv in k.notes.items()},
            "cfg": cfgd,
        }

    for c in cmaxes:
        V, B = variants(c)
        for cfg in V:
            put(build_mm(cfg), cfg)
        for cfg in B:
            put(build_bf16(cfg), cfg)
        put(build_group(c), {"CMAX": c})
    put(build_combine(), {})
    put(build_dot(), {})
    Path(os.path.join(outdir, "pf_manifest.json")).write_text(json.dumps(man, indent=1, sort_keys=True))
    write_abi(outdir, man)
    return man


TYPEID = {"Q4_0": 2, "Q8_0": 8, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_XS": 23, "BF16": 30}
KIND = {"dense": 1, "bf16": 2, "gu": 3, "dn": 4, "group": 5, "combine": 6, "dot": 7}


def write_abi(outdir, man):
    """pf_kernels.h (C table for the GPU harness) and pf_abi.inc (NASM constants for the host path)."""
    h = [
        "// pf_kernels.h - generated by gen/pfgen.py; do not edit. One row per pf_* kernel.",
        "#ifndef PF_KERNELS_H",
        "#define PF_KERNELS_H",
        "// ldy: bytes per output row when the kernel writes into rows wider than a segment (0: N_seg * 4)",
        "typedef struct { const char *name; int kind, K, CMAX, TM, nseg, segt[4], segn[4], ldy, block, lds, grid_wg,",
        "                 karg_size, nk; struct { int off, size; const char *name; } ka[12]; } pf_kernel;",
        "// einfo buffer of pf_gemm_moe_group (gen/pfgen.py EINFO_TILES): per M-tile height bm the offset of the",
        "// u32 tile count and of the tile list",
        "#define PF_EINFO_BYTES %d" % EINFO_BYTES,
        "static const struct { int bm, cnt, list; } PF_EINFO_TILES[] = {%s};"
        % ", ".join("{%d, %d, %d}" % (bm, o["cnt"], o["list"]) for bm, o in sorted(EINFO_TILES.items())),
        "#define PF_EINFO_NTILES (int)(sizeof(PF_EINFO_TILES) / sizeof(PF_EINFO_TILES[0]))",
        "static const pf_kernel PF_KERNELS[] = {",
    ]
    inc = [
        "; pf_abi.inc - generated by gen/pfgen.py; do not edit.",
        "; Prefill matrix kernels (pf_gemm). Per kernel: kernarg field offsets (PFK_<kernel>_<field>), kernarg size,",
        "; block size, LDS bytes (also in the descriptor, so lds_bytes = 0 works), grid in workgroups",
        "; (kfd_enqueue grid_x = GRID_WG * BLOCK threads; GRID_C = one workgroup per token row, C rows).",
        "; All kernels: 1-D grid, workgroup id in s2, kernarg <= 128 B (one KSLOT_KERNARG_STRIDE slot).",
        "; C (u32) = rows in this chunk, 1..CMAX (the _cN suffix); workgroups past C exit at once.",
        "; Data layouts (all bases 16-byte aligned; Plasm BOs and its repack buffers already are):",
        ";   Q8_1 rows: row r = K/32 blocks of 40 B {f32 d, f32 s = d*sum(q), i8 q[32]} (Plasm k_quant_q8_1),",
        ";     row stride K/32*40 B (K = 2048: 2560 B). Input X of every pf_gemm_* iu8 kernel.",
        ";   Y (dense, f32): one matrix per segment, [C][N_seg] floats, row stride N_seg*4 B.",
        ";   W: Plasm in-memory tensor pointers (Q4Layer fields / repacked Q4_0); MoE: expert-0 base of",
        ";     ffn_{gate,up,down}_exps, the kernel adds e * rows * row_bytes.",
        ";   shexp_gu / moe_gu output H: Q8_1 rows of 512 values (640 B); dense: row = token; MoE: row = slot.",
        ";   moe_group in: topk_ids u32[C][8], topk_w f32[C][8] (k_moe_router launched with grid C*256);",
        ";     out: einfo {u32 off, u32 cnt}[256], slot_tok u32[C*8], slot_w f32[C*8], tok_slot u32[C][8];",
        ";     slots of expert e = off..off+cnt-1 in ascending token order (deterministic).",
        ";   moe_dn out: Ypair f32[C*8][2048] by slot, already multiplied by the routing weight.",
        ";   moe_combine out: f32[C][2048] = sum over j = 0..7 of Ypair[tok_slot[t][j]] (in j order).",
        ";   bf16 kernels: X f32 [C][2048]; dot_f32: y f32[C] = X f32[C][2048] . w f32[2048].",
        "; FFN order per layer (each dependent launch with barrier 1): bf16_router + dot_f32 (shexp gate)",
        ";   + shexp_gu -> k_moe_router (grid C*256) -> moe_group -> moe_gu_<gate type> -> moe_dn_<down type>",
        ";   + shexp_dn -> moe_combine -> HC combine (adds sigmoid(gate) * shexp).",
    ]
    for name in sorted(man):
        e = man[name]
        n = e["notes"]
        cfg = e["cfg"] or {}
        segs = cfg.get("segs", [])
        kind = KIND[n.get("mode")]
        grid = n.get("grid_wg", 0) if isinstance(n.get("grid_wg", 0), int) else 0
        st = [TYPEID[f] for f, _ in segs] + [0] * (4 - len(segs))
        sn = [x for _, x in segs] + [0] * (4 - len(segs))
        ka = ", ".join('{%d, %d, "%s"}' % (o, z, nm) for o, z, nm in e["kargs"])
        h.append(
            '  {"%s", %d, %d, %d, %d, %d, {%s}, {%s}, %d, %d, %d, %d, %d, %d, {%s}},'
            % (
                name,
                kind,
                cfg.get("K", 0),
                cfg.get("CMAX", 0),
                cfg.get("TM", 0),
                len(segs),
                ", ".join(map(str, st)),
                ", ".join(map(str, sn)),
                cfg.get("ldy", 0),
                n.get("block", 128),
                e["lds"],
                grid,
                e["karg_size"],
                len(e["kargs"]),
                ka,
            )
        )
        u = name.upper()
        inc.append("; %s: %s" % (name, ", ".join("%s %s" % (f, x) for f, x in segs) or n.get("mode")))
        for o, z, nm in e["kargs"]:
            if nm != "pad":
                inc.append("%%define PFK_%s_%s 0x%02x  ; %s" % (u, nm.upper(), o, "u64" if z == 8 else "u32"))
        inc.append("%%define PFK_%s_KARGS %d" % (u, e["karg_size"]))
        inc.append("%%define PFK_%s_BLOCK %d" % (u, n.get("block", 128)))
        inc.append("%%define PFK_%s_LDS %d" % (u, e["lds"]))
        inc.append("%%define PFK_%s_GRID_WG %s" % (u, grid if grid else "GRID_C"))
    h += ["};", "#define PF_NKERNELS (int)(sizeof(PF_KERNELS) / sizeof(PF_KERNELS[0]))", "#endif", ""]
    Path(os.path.join(outdir, "pf_kernels.h")).write_text("\n".join(h))
    Path(os.path.join(outdir, "pf_abi.inc")).write_text("\n".join(inc) + "\n")


if __name__ == "__main__":
    argv = sys.argv[1:]
    arch = "gfx1151"
    if "--arch" in argv:
        idx = argv.index("--arch")
        arch = argv[idx + 1]
        del argv[idx : idx + 2]
    out = argv[0] if len(argv) > 0 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "src")
    cm = tuple(int(x) for x in argv[1].split(",")) if len(argv) > 1 else (128, 256, 512)
    m = generate(out, cm, arch=arch)
    for n, e in sorted(m.items()):
        print(
            "%-28s vgpr %3d sgpr %3d lds %6d kargs %3d %s"
            % (n, e["vgpr"], e["sgpr"], e["lds"], e["karg_size"], e["notes"].get("grid_wg", e["notes"].get("grid", "")))
        )
