# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read GGUF metadata (header only) with the stdlib. Usage as a module: load(path) -> dict."""

import struct
import sys


def load(path):
    with open(path, "rb") as f:

        def rd(fmt):
            n = struct.calcsize("<" + fmt)
            return struct.unpack("<" + fmt, f.read(n))

        magic = f.read(4)
        assert magic == b"GGUF", magic
        (_ver,) = rd("I")
        _nt, nkv = rd("QQ")

        def rstr():
            (n,) = rd("Q")
            return f.read(n)

        sc = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def rval(t):
            if t in sc:
                return rd(sc[t])[0]
            if t == 8:
                return rstr()
            if t == 9:
                et, n = rd("IQ")
                if et in sc:
                    fmt = sc[et]
                    return list(struct.unpack("<%d%s" % (n, fmt), f.read(n * struct.calcsize(fmt))))
                return [rval(et) for _ in range(n)]
            raise ValueError(t)

        out = {}
        for _ in range(nkv):
            k = rstr().decode()
            (t,) = rd("I")
            out[k] = rval(t)
        return out


if __name__ == "__main__":
    m = load(sys.argv[1])
    for k, v in m.items():
        if isinstance(v, list):
            print(k, "list", len(v), v[:5])
        elif isinstance(v, bytes):
            print(k, repr(v[:3000]))
        else:
            print(k, v)
