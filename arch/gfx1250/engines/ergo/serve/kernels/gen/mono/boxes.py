# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""boxes.py: the boxes of the hand-offs as data (DESIGN.md 7.1), the only place with box addresses. Generator and tests use it."""

from . import regs as R
from .asm import S, V

EMPTY = 0xFFFFFFFF  # a dword with this value has not been written


class Box:
    """dims: ((name, count), ..) from the outermost to the innermost index, item: bytes behind the innermost index.
    kind: None = in the slab cb_mono_ws[g]; else in an inbox cb_mono_in[g], which starts with [kind]"""

    def __init__(self, name, at, dims, item, scope="DEV", inbox=False):
        self.name, self.at, self.dims, self.item, self.scope, self.inbox = name, at, dims, item, scope, inbox
        self.stride, n = {}, item
        for d, c in reversed(dims):
            self.stride[d] = n
            n *= c
        self.size = n

    def off(self, **index):
        """byte offset in the slab or inbox; indices left out are 0"""
        o = self.at
        for d, i in index.items():
            assert 0 <= i < dict(self.dims)[d], f"{self.name}[{d}={i}]"
            o += i * self.stride[d]
        return o

    def addr(self, a, dst, base=None, **index):
        """emit dst (SGPR pair) = base + the SGPR indices; returns the immediate offset of the integer indices.
        base: SGPR pair, default the own slab (inbox boxes have no default). Clobbers MS[7] and SCC. An SGPR index may be given as
        (S, factor, add): factor * S + add"""
        base = base if base is not None else (None if self.inbox else R.WS)
        assert base is not None, f"{self.name}: give the inbox pointer"
        imm, terms, t = self.at, [], R.MS[7]
        for d, i in index.items():
            f, add = 1, 0
            if isinstance(i, tuple):
                i, f, add = i
            imm += add * self.stride[d]
            if isinstance(i, S):
                terms.append((i, f * self.stride[d]))
            else:
                assert not isinstance(i, V), "lane dependent indices: use stride[] and a VGPR address"
                assert 0 <= i < dict(self.dims)[d], f"{self.name}[{d}={i}]"
                imm += i * self.stride[d]
        hi = imm & ~0x3FFFFF  # keep 4 MiB of room below the 8 MiB limit of the immediate
        imm -= hi
        if hi or not terms:
            a.add64(dst, base, hi)
            base = dst
        for s, k in terms:
            a.smul(t, s, k)
            a.add64(dst, base, t)
            base = dst
        return imm


_X = (("tile", 4), ("block", 128))  # x tile: block of 16 columns = [16 rows][32 B]
_list = [
    Box("QPP", 0x00000000, (("piece", 20), ("row", 64), ("h", 16)), 512),
    Box("QH", 0x00A00000, (("copy", 8), ("row", 64), ("head", 16)), 256),
    Box("KVN", 0x00C00000, (("row", 64), ("kv", 4)), 256),
    Box("OP", 0x00C10000, (("rq", 8), ("head", 16), ("unit", 256)), 256),
    Box("ML", 0x01410000, (("rq", 8), ("head", 16), ("unit", 256)), 8),
    Box("ATT", 0x01450000, (("copy", 8), *_X), 512),
    Box("XQ", 0x01650000, (("tile", 4), ("block", 512)), 512),
    Box("XF", 0x01750000, (("tile", 4), ("block", 512)), 512),
    Box("XF8", 0x01850000, (("h", 16), ("row", 64)), 640),
    Box("LOGP", 0x018F0000, (("row", 64), ("h", 16), ("n", 16)), 64),
    Box("SPP", 0x019F0000, (("row", 64), ("n", 16), ("h", 16)), 512),
    Box("MID", 0x021F0000, (("copy", 8), *_X), 512),
    Box("T8", 0x023F0000, (("par", 2), ("copy", 8), ("row", 64)), 64),
    Box("UPP", 0x02400000, (("row", 64), ("pick", 8), ("d", 32), ("h", 16)), 256),
    Box("INTER", 0x06400000, (("row", 64), ("pick", 8), ("kp", 8)), 768),
    Box("DPP", 0x06700000, (("row", 64), ("pick", 8), ("c", 256), ("kp", 8)), 128),
    Box("SSQ", 0x0E700000, (("copy", 8), ("row", 64), ("pick", 8)), 1024),
    Box("END", 0x0EB00000, (("copy", 8), ("row", 64)), 128),
]
_IN = (("par", 2), ("src", 4), ("c", 256), ("rg", 8))
_list += [Box(n, i << 23, _IN, 512, "SYS", True) for i, n in enumerate(("AR1", "AR2a", "AR2b"))]
BOX = {b.name: b for b in _list}
WS_SIZE = BOX["END"].at + BOX["END"].size  # 235 MiB + 64 KiB
INBOX_SIZE = 24 << 20

for _a, _b in zip(_list[:18], _list[1:18]):  # noqa: RUF007
    assert _a.at + _a.size == _b.at, (_a.name, _b.name)
assert all(b.size == 1 << 23 for b in _list[18:])

# ---- kernarg (DESIGN.md 2) and layer descriptor: byte offsets
KARG = dict(  # noqa: C408
    layer_tab=0x00,
    units=0x08,
    L0=0x10,
    L1=0x14,
    M=0x18,
    M_prev=0x1C,
    seq=0x20,
    rank=0x24,
    flags=0x28,
    cut=0x2C,
    bound=0x30,
    sleep=0x34,
    mono_err=0x38,
    mono_dbg=0x40,
    ws=0x48,
    inbox=0x50,
    x_hidden=0x70,
    x_bf16=0x78,
    bt_full=0x80,
    bt_swa=0x88,
    tok_meta=0x90,
    max_pages_req=0x98,
    nreq=0x9C,
    taps=0xA0,
    stamps=0xA8,
)
KARG_SIZE = 256
FLAG_SKIP, FLAG_TWO, FLAG_READBACK = 1, 2, 4
LTAB = dict(  # noqa: C408
    wqkv=0x00,
    wo=0x08,
    q_norm=0x10,
    k_norm=0x18,
    K=0x20,
    V=0x28,
    Ks=0x30,
    Vs=0x38,
    post_attn_norm=0x40,
    attn_res_bc=0x48,
    attn_res_rc=0x50,
    ffn_norm=0x58,
    gate=0x60,
    router_bias=0x68,
    shared_up=0x70,
    shared_dn=0x78,
    exp_up_w=0x80,
    exp_up_s=0x88,
    exp_dn_w=0x90,
    exp_dn_s=0x98,
    exp_out_norm=0xA0,
    shared_out_norm=0xA8,
    post_ffn_norm=0xB0,
    ffn_res_bc=0xB8,
    ffn_res_rc=0xC0,
    next_norm=0xC8,
    is_glob=0xD0,
    il=0xD4,
    tap=0xD8,
    w2_layout=0xDC,
)
LTAB_SIZE = 256
