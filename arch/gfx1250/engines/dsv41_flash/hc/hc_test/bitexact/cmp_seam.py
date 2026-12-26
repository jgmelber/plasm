#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Byte-for-byte A/B of the seam CPU model: the reference build (bitexact/dsv41_hc_seam_ref.cpp, the
scalar seam of 12-19 morning) against libhcseam_cpu.so on every run of test_hc_seam.py. Speed rewrites
that must not change results (phase 4 layout, load order, Lamport batching) are checked with this."""

import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import test_hc_seam as T

old = ctypes.CDLL(os.path.join(HERE, "libref.so"))
old.dsv41_hc_seam_cpu.argtypes = T.lib.dsv41_hc_seam_cpu.argtypes
new, orig = T.lib, T.run_kernel
st = {"calls": 0, "diff": 0}


def cp(x):
    if isinstance(x, np.ndarray):
        return np.copy(x)
    if isinstance(x, (list, tuple)):
        return type(x)(cp(y) for y in x)
    return x


def wrapped(*args, **kw):
    T.lib = old
    ko = orig(*[cp(a) for a in args], **kw)
    T.lib = new
    kn = orig(*args, **kw)
    st["calls"] += 1
    for k in kn:
        if k in ("reductions", "groups"):
            continue  # tail count = token groups: differs by HC_TG by design
        a, b = ko[k], kn[k]
        same = np.array_equal(a, b, equal_nan=a.dtype.kind == "f") if isinstance(a, np.ndarray) else a == b
        if not same:
            st["diff"] += 1
            print("DIFF", k)
    return kn


T.run_kernel = wrapped
T.main()
print("old/new runs", st["calls"], "differing outputs", st["diff"])
ok = st["diff"] == 0 and st["calls"] > 10
print("SEAM_BITEXACT_OK" if ok else "SEAM_BITEXACT_FAIL")
sys.exit(0 if ok else 1)
