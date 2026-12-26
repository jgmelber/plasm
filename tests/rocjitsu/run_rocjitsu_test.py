#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CLI runner for CPU-executable rocjitsu kernel unit tests (gfx950 & gfx1250).

Examples:
    # Run both gfx950 and gfx1250 test suites on CPU:
    python3 tests/rocjitsu/run_rocjitsu_test.py

    # Run only gfx950 or gfx1250:
    python3 tests/rocjitsu/run_rocjitsu_test.py --arch gfx950
    python3 tests/rocjitsu/run_rocjitsu_test.py --arch gfx1250 --wait-checking all

    # Run a custom pytest file under a specific emulated architecture:
    python3 tests/rocjitsu/run_rocjitsu_test.py --arch gfx1250 -- tests/rocjitsu/test_gfx1250_kernels.py -k rmsnorm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.rocjitsu.harness import run_under_mirage

DEFAULT_SUITES = {
    "gfx950": str(REPO_ROOT / "tests/rocjitsu/test_gfx950_kernels.py"),
    "gfx1250": str(REPO_ROOT / "tests/rocjitsu/test_gfx1250_kernels.py"),
    "gfx1250-strict": str(REPO_ROOT / "tests/rocjitsu/test_gfx1250_kernels.py"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run plasm AMDGPU kernel tests on CPU via rocjitsu.")
    ap.add_argument(
        "--arch",
        choices=["all", "gfx950", "gfx1250", "gfx1250-strict"],
        default="all",
        help="Target AMDGPU architecture to emulate (default: all).",
    )
    ap.add_argument(
        "--cpu-thread-budget",
        type=int,
        default=2,
        help="CPU thread budget for rocjitsu (default: 2 to keep host load low).",
    )
    ap.add_argument(
        "--wait-checking",
        choices=["on", "off", "all"],
        default=None,
        help="Optional rocjitsu waitcnt hazard checker mode (use 'all' for gfx1250 XCNT).",
    )
    ap.add_argument(
        "--exec-mode",
        choices=["functional", "clocked"],
        default="functional",
        help="rocjitsu execution mode (default: functional).",
    )
    ap.add_argument(
        "pytest_args",
        nargs=argparse.REMAINDER,
        help="Optional extra args forwarded to pytest (prefix with --).",
    )
    args = ap.parse_args()

    extra = list(args.pytest_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    arches = ["gfx950", "gfx1250"] if args.arch == "all" else [args.arch]
    if extra and len(arches) > 1:
        ap.error("Specify --arch gfx950, gfx1250, or gfx1250-strict when passing custom pytest args.")

    rc_total = 0
    for arch in arches:
        wait_checking = args.wait_checking
        if wait_checking is None and arch == "gfx1250-strict":
            wait_checking = "all"
        env = {"PYTHONPATH": str(REPO_ROOT), "PLASM_TARGET_ARCH": arch}
        print(
            f"=== rocjitsu CPU test suite: {arch} (threads={args.cpu_thread_budget}, wait_checking={wait_checking}) ===",
            flush=True,
        )
        pytest_cmd = [sys.executable, "-m", "pytest", "-v", "-s"]
        if extra:
            pytest_cmd.extend(extra)
        else:
            pytest_cmd.append(DEFAULT_SUITES[arch])

        res = run_under_mirage(
            arch,
            pytest_cmd,
            cpu_thread_budget=args.cpu_thread_budget,
            wait_checking=wait_checking,
            exec_mode=args.exec_mode,
            env=env,
            check=False,
        )
        if res.returncode != 0:
            rc_total = res.returncode
    return rc_total


if __name__ == "__main__":
    sys.exit(main())
