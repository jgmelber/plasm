# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared paths for the Ergo TEP4 Gluon build scripts (import this before compile_util).

ERGO_TEP4_BUILD  compile output directory (default: ../build/gluon, git-ignored)
AITER_DIR        aiter checkout with aiter/ops/triton/_gluon_kernels/gfx1250 (attention only)
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEP4 = HERE.parent
ROOT = HERE.parents[5]
TOOLS = ROOT / "arch" / "gfx1250" / "tools" / "gluon2plasm"
BUILD = os.environ.get("ERGO_TEP4_BUILD", str(TEP4 / "build" / "gluon"))
for p in (str(TOOLS), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _aiter_stub():
    """Let `import aiter.ops.triton...` load from an aiter checkout without aiter's compiled
    extensions: a stub package whose ops/triton links to the checkout's."""
    src = Path(os.environ["AITER_DIR"]).resolve() / "aiter" / "ops" / "triton"
    ops = Path(BUILD) / "pystub" / "aiter" / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    (ops.parent / "__init__.py").touch()
    (ops / "__init__.py").touch()
    if not (ops / "triton").exists():
        (ops / "triton").symlink_to(src)
    sys.path.insert(0, str(ops.parent.parent))


if os.environ.get("AITER_DIR"):
    _aiter_stub()
