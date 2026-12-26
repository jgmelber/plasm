# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""serve_client.py - client for Plasm's persistent serve engine (qwen4_kfd built with SERVE=1), used by the
reliability tests in this directory (starts.sh, soak.py, cold_start.py). No GPU lock here: callers hold it.

Wire protocol (arch/gfx1151/tools/serve/plasm_openai.py): "C:<hex>" once after the load, "READY" before every
request; request = u32 n_prompt, u32 max_new, n_prompt u32 ids; reply = one "T:<hex>" line per token, the engine's
stats lines, then "READY". Closing stdin ends the engine (exit 0) at the next request boundary.
Every read has a deadline: a reply that does not arrive in time raises Hang (the caller kills the engine)."""

import os
import select
import struct
import subprocess
import sys
import time

N_VOCAB = 248320  # upper bound for a token id (Q4_N_VOCAB rounds below this)


class Hang(Exception):
    pass


class EngineDied(Exception):
    def __init__(self, rc, tail):
        super().__init__("engine exited rc=%s: %s" % (rc, " | ".join(tail[-4:])))
        self.rc, self.tail = rc, list(tail)


class Engine:
    def __init__(self, path, load_timeout=600.0, env=None):
        self.t0 = time.monotonic()
        self.p = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
        )
        self.buf = b""
        self.lines = []  # every non-token line, for diagnostics
        self.max_total = None
        deadline = self.t0 + load_timeout
        try:
            while True:
                line = self._line(deadline)
                if line.startswith("C:"):
                    self.max_total = int(line[2:], 16)  # noqa: FURB166
                if line.startswith("READY"):
                    break
        except Hang:
            self.kill()  # no handle reaches the caller: do not leave the engine running
            raise
        self.load_s = time.monotonic() - self.t0

    def _line(self, deadline):
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise Hang("no line before the deadline")
            r, _, _ = select.select([self.p.stdout], [], [], min(left, 5.0))
            if not r:
                continue
            chunk = os.read(self.p.stdout.fileno(), 65536)
            if not chunk:
                rc = self.p.wait()
                raise EngineDied(rc, self.lines)
            self.buf += chunk
        raw, self.buf = self.buf.split(b"\n", 1)
        line = raw.decode(errors="replace").rstrip("\r")
        if not line.startswith("T:"):
            self.lines.append(line)
        return line

    def request(self, ids, max_new, timeout):
        """-> dict(ids, n_stats, ttft_s, decode_tok_s, wall_s, stats, bad) ; raises Hang / EngineDied."""
        t_req = time.monotonic()
        deadline = t_req + timeout
        self.p.stdin.write(struct.pack("<II", len(ids), max_new) + struct.pack("<%dI" % len(ids), *ids))
        self.p.stdin.flush()
        toks, times, stats, bad = [], [], [], []
        while True:
            line = self._line(deadline)
            if line.startswith("READY"):
                break
            if line.startswith("T:"):
                try:
                    v = int(line[2:], 16)  # noqa: FURB166
                except ValueError:
                    bad.append(line)
                    continue
                if len(line) != 18 or v >= N_VOCAB:
                    bad.append(line)
                toks.append(v)
                times.append(time.monotonic())
            elif line:
                stats.append(line)
        r = {"ids": toks, "stats": stats, "bad": bad, "wall_s": time.monotonic() - t_req}
        if times:
            r["ttft_s"] = times[0] - t_req
            if len(times) > 1:
                r["decode_tok_s"] = (len(times) - 1) / (times[-1] - times[0])
        return r

    def locked_gib(self):
        """Resident mlock-ed memory of the engine (GiB, "Locked:" of /proc/<pid>/smaps_rollup; VmLck is only the size
        of the locked ranges). With -DPLE_RESIDENT the load mlocks shard 2 and token_embd, ~11.1 GiB in all; less
        means pages of those tables are not resident and decode will fault on them."""
        with open("/proc/%d/smaps_rollup" % self.p.pid) as f:
            for l in f:
                if l.startswith("Locked:"):
                    return int(l.split()[1]) / 2**20
        return None

    def majflt(self):
        """Major page faults of the running engine so far (/proc/<pid>/stat field 12)."""
        with open("/proc/%d/stat" % self.p.pid) as f:
            return int(f.read().rsplit(")", 1)[1].split()[9])

    def mem(self):
        """-> (anonymous rss_kib, gtt_kib or None) of the engine process. Anonymous RSS only: file-backed pages of
        the model mappings come and go with the page cache and are not a leak. GTT: the sum of drm-memory-gtt over
        its DRM fds (fdinfo, amdgpu), None when the kernel does not report it."""
        pid = self.p.pid
        rss = None
        with open("/proc/%d/status" % pid) as f:
            for l in f:
                if l.startswith("RssAnon:"):
                    rss = int(l.split()[1])
        gtt, seen = 0, False
        try:
            for fd in os.listdir("/proc/%d/fdinfo" % pid):
                try:
                    with open("/proc/%d/fdinfo/%s" % (pid, fd)) as f:
                        for l in f:
                            if l.startswith("drm-memory-gtt:"):
                                gtt += int(l.split()[1])
                                seen = True
                except OSError:
                    pass
        except OSError:
            pass
        return rss, (gtt if seen else None)

    def close(self, timeout=120.0):
        """End the engine cleanly (EOF on stdin) -> exit status."""
        try:
            self.p.stdin.close()
        except OSError:
            pass
        end = time.monotonic() + timeout
        while self.p.poll() is None and time.monotonic() < end:
            time.sleep(0.05)
        if self.p.poll() is None:
            self.kill()
            raise Hang("engine did not exit after EOF")
        return self.p.returncode

    def kill(self):
        self.p.kill()
        try:
            self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass  # D state (GPU hang): leave it, the caller reports


def host_mem():
    """-> (MemAvailable GiB, page cache GiB, GPU GTT in use GiB summed over amdgpu devices or None): the host's
    memory state, recorded per engine start to correlate start faults with memory pressure."""
    import glob

    m = {}
    with open("/proc/meminfo") as f:
        for l in f:
            k, v = l.split(":", 1)
            m[k] = int(v.split()[0])
    gtt = None
    for g in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"):
        try:
            gtt = (gtt or 0) + int(open(g).read())  # noqa: SIM115
        except (OSError, ValueError):
            pass
    return m["MemAvailable"] / 2**20, m.get("Cached", 0) / 2**20, None if gtt is None else gtt / 2**30


def majflt_children():
    """Cumulative major faults of this process's waited-for children (RUSAGE_CHILDREN): with one engine per
    client process, the value after the engine has exited is that engine's major-fault count."""
    import resource

    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_majflt


def run_child(eng, idsf, max_new, n_ids=None, load_timeout=900, req_timeout=600):
    """One engine start + one request in a child client (start_once.py --json) -> its result dict (status, rc,
    load_s, ids, dec, majflt, majflt_req; err = the engine's last lines when status != ok). A child client per
    start keeps each engine's major-fault count its own."""
    import json

    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, "-I", os.path.join(here, "start_once.py"), eng, idsf, str(max_new)]
    cmd += [str(n_ids)] if n_ids else []
    p = subprocess.run(  # noqa: PLW1510
        cmd + ["--json"],
        capture_output=True,
        text=True,
        timeout=load_timeout + req_timeout + 300,
        env=dict(os.environ, LOAD_TIMEOUT=str(load_timeout), REQ_TIMEOUT=str(req_timeout)),
    )
    try:
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"rc": p.returncode, "status": "client", "ids": [], "err": (p.stderr or p.stdout)[-400:]}
    if r["status"] != "ok":
        r["err"] = p.stderr[-400:]
    return r


def load_ids(path, n=None):
    import json

    ids = json.load(open(path))["prompt"]  # noqa: SIM115
    return ids[:n] if n else ids


class gpu_lock:
    """with gpu_lock(): hold /tmp/qwen4-gpu.lock (the shared iGPU's lock, flock(1) compatible); waits up to wait_s.
    A blocking flock (bounded by SIGALRM), not a LOCK_NB poll: a poller loses every hand-over to flock(1) waiters,
    which the kernel wakes the moment the lock is released. Main thread only."""

    def __init__(self, wait_s=None, path=None):
        path = path or os.environ.get("GPU_LOCK", "/tmp/qwen4-gpu.lock")
        wait_s = float(os.environ.get("LOCK_WAIT", "3600")) if wait_s is None else wait_s
        self.wait_s, self.path = wait_s, path

    def __enter__(self):
        import fcntl
        import signal

        def expired(*a):
            raise TimeoutError("GPU lock not acquired in %.0f s" % self.wait_s)

        self.f = open(self.path, "a")
        old = signal.signal(signal.SIGALRM, expired)
        signal.alarm(max(1, int(self.wait_s)))
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX)
        except BaseException:
            self.f.close()
            raise
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        return self

    def __exit__(self, *a):
        self.f.close()


def shard_path(n):
    """Shard n (1: everything uploaded to the GPU plus token_embd, 2: per_layer_token_embd) of the qwen4 GGUF."""
    d = os.environ.get("PLASM_MODEL_DIR", "")
    return os.path.join(d, "qwen4-35b-a3b", "Qwen4-35B-A3B-UD-Q4_K_M-%05d-of-00002.gguf" % n)


def evict(path):
    """Drop the file's clean pages from this host's page cache (posix_fadvise DONTNEED; pages another process has
    mlock-ed stay). Returns the file size."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return os.fstat(fd).st_size
    finally:
        os.close(fd)


def resident_fraction(path):
    """Fraction of the file in the page cache (mincore over a read-only mapping), None if unavailable."""
    import ctypes
    import mmap

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        size = os.path.getsize(path)
        pg = mmap.PAGESIZE
        fd = os.open(path, os.O_RDONLY)
        try:
            libc.mmap.restype = ctypes.c_void_p
            libc.mmap.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_long,
            ]
            addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr in (None, ctypes.c_void_p(-1).value):
                return None
            n = (size + pg - 1) // pg
            vec = (ctypes.c_ubyte * n)()
            libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
            ok = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), vec) == 0
            libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))
            if not ok:
                return None
            return sum(v & 1 for v in vec) / n
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        return None
