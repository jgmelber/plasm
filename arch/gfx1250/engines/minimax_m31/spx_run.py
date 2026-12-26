# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run one SPX binary with an advisory lock and CPU-only sysfs monitoring."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

KFD = Path("/sys/class/kfd/kfd")


def spx_cards():
    cards = []
    for node in range(2, 6):
        props = dict(line.split() for line in (KFD / f"topology/nodes/{node}/properties").read_text().splitlines())
        minor = int(props["drm_render_minor"])
        dev = Path(f"/sys/class/drm/renderD{minor}/device")
        if props["gfx_target_version"] != "120500" or (dev / "current_compute_partition").read_text().strip() != "SPX":
            sys.exit(f"Expected gfx1250 SPX on KFD node {node}")
        cards.append(dev.resolve())
    if len(set(cards)) != 4:
        sys.exit("Expected four distinct SPX devices")
    return cards


def status(cards):
    pids = {int(p.name) for p in (KFD / "proc").iterdir() if p.name.isdigit()}
    busy = [int((c / "gpu_busy_percent").read_text()) for c in cards]
    used = [int((c / "mem_info_vram_used").read_text()) >> 20 for c in cards]
    print(time.strftime("%T"), "KFD PIDs", sorted(pids), "busy %", busy, "VRAM MiB", used, flush=True)
    return pids, busy


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.timeout <= 0:
        parser.error("Provide a single-process binary and a positive timeout")
    if os.environ.get("PLASM_KPROF", "0") != "0":
        sys.exit("Dispatch profiling has timed out on this host. Use --timings instead.")
    trace = "--dump-hidden" in args.command
    if trace:
        os.fstat(3)  # Must be open before creating the lock.
    cards = spx_cards()
    lock_dir = Path.home() / "mm31-tools"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / "spx.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in range(2):
            time.sleep(0.3)
            pids, busy = status(cards)
            if pids or any(busy):
                sys.exit("GPU activity detected. Skipping launch.")
        deadline = time.monotonic() + args.timeout
        fds = (lock.fileno(), 3) if trace else (lock.fileno(),)
        proc = subprocess.Popen(args.command, pass_fds=fds)
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=min(290, max(0, deadline - time.monotonic())))
                except subprocess.TimeoutExpired:
                    pids, busy = status(cards)
                    if pids - {proc.pid} or time.monotonic() >= deadline:
                        raise RuntimeError("Unexpected GPU process or timeout")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            time.sleep(1)
            pids, busy = status(cards)
            if pids or any(busy):
                sys.exit("GPU cleanup not confirmed")
        return proc.returncode


if __name__ == "__main__":
    sys.exit(run())
