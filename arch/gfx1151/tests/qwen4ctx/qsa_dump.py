# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""qsa_dump.py - read the dump files that the QSA GPU tests write (see qsa_gpu.h dump_sec)."""

import struct
from pathlib import Path


def read(path):
    d = Path(path).read_bytes()
    o = 0
    out = {}
    while o < len(d):
        (n,) = struct.unpack_from("<I", d, o)
        o += 4
        name = d[o : o + n].decode()
        o += n
        (b,) = struct.unpack_from("<Q", d, o)
        o += 8
        out[name] = d[o : o + b]
        o += b
    return out


def f32s(b):
    return list(struct.unpack("<%df" % (len(b) // 4), b))


def u32s(b):
    return list(struct.unpack("<%dI" % (len(b) // 4), b))


def u16s(b):
    return list(struct.unpack("<%dH" % (len(b) // 2), b))


def u32(b):
    return struct.unpack("<I", b)[0]
