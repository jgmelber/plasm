#!/usr/bin/env python3
"""cold_start.py <engine> <ids.json> [--n-ids 1024] [--new 128] [--shards 1,2] | --evict-only
Cold-start check of the serve engine. The engine reads two host-side tables per token: one row of shard 2
(11.5 GiB of per-layer token embeddings) and one row of token_embd.weight (the 0.35 GiB tail of shard 1). With
-DPLE_RESIDENT both are faulted in and mlock-ed at load, so evicting the model from the page cache before a start may
cost load time but must not cost decode speed. --shards picks the files evicted (default both; 2 = the PLE file only).

  1. warm: start the engine, run one request (the first --n-ids prompt ids, --new tokens), exit;
  2. cold: drop the shards from this host's page cache (posix_fadvise DONTNEED; mincore shows what is left), start the
     engine again, the same request, exit;
  3. rewarm: start again without eviction (separates a cold-start effect from drift of the machine).
Pass: all runs exit 0 with identical ids, cold decode tok/s >= 0.95 x the mean of warm and rewarm. Reports load s,
major faults (whole run, and during the request), decode tok/s, page-cache residency of the shards before each start.
Holds /tmp/qwen4-gpu.lock for the whole test (the evictions too).
--evict-only: evict the shards and exit (starts.sh COLD=1). Env: PLASM_MODEL_DIR. Exit 0 pass, 1 fail."""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve_client as sc

LOCKED_GIB = 11.0  # shard 2 (10.73 GiB) + token_embd (0.33 GiB) mlock-ed by a -DPLE_RESIDENT load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", nargs="?")
    ap.add_argument("ids", nargs="?")
    ap.add_argument("--n-ids", type=int, default=1024)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--shards", default="1,2")
    ap.add_argument("--evict-only", action="store_true")
    a = ap.parse_args()
    shards = [sc.shard_path(int(n)) for n in a.shards.split(",")]
    if a.evict_only:
        for f in shards:
            sc.evict(f)
        return 0
    res = {}
    with sc.gpu_lock():
        for mode in ("warm", "cold", "rewarm"):
            if mode == "cold":
                for f in shards:
                    sc.evict(f)
            frac = [sc.resident_fraction(f) for f in shards]
            r = sc.run_child(a.engine, a.ids, a.new, a.n_ids)
            r["resident"] = frac
            res[mode] = r
            if r.get("status") == "exit3":  # the known queue-start fault: one retry
                r = sc.run_child(a.engine, a.ids, a.new, a.n_ids)
                r["resident"] = frac
                res[mode] = r
    w, c, w2 = res["warm"], res["cold"], res["rewarm"]
    for m in ("warm", "cold", "rewarm"):
        r = res[m]
        cached = "/".join("-" if x is None else "%.0f%%" % (100 * x) for x in r.get("resident", []))
        lk = r.get("locked_gib")
        print("%s: rc %s, shards %s cached %s, MemAvailable %.0f GiB, load %.1f s, locked %s GiB, majflt %s (%s during "
              "the request), decode %.1f tok/s, %d tokens" % (
                  m, r.get("rc"), a.shards.replace(",", "/"), cached, (r.get("mem") or [0])[0],
                  r.get("load_s") or 0, "-" if lk is None else "%.1f" % lk,
                  r.get("majflt", "-"), r.get("majflt_req", "-"), r.get("dec") or 0, len(r.get("ids", []))))
        cr = r.get("cached_ready") or []
        if cr:
            print("    at READY: shards 1/2 in page cache %s, host page cache %.1f GiB, MemAvailable %.1f GiB" % (
                "/".join("-" if x is None else "%.0f%%" % (100 * x) for x in cr), r["mem_ready"][1],
                r["mem_ready"][0]))
        if "err" in r:
            print("  " + r["err"].replace("\n", " | "))
    ref = (w.get("dec", 0) + w2.get("dec", 0)) / 2
    same = bool(w.get("ids")) and w.get("ids") == c.get("ids") == w2.get("ids")
    ok = (all(r.get("status") == "ok" for r in (w, c, w2)) and same
          and c.get("dec", 0) >= 0.95 * ref)
    short = [m for m in ("warm", "cold", "rewarm") if (res[m].get("locked_gib") or 0) < LOCKED_GIB]
    print("COLD START %s: ids %s, decode cold / mean(warm, rewarm) %.3f%s" % (
        "PASS" if ok else "FAIL", "identical" if same else "DIFFER", c.get("dec", 0) / ref if ref else 0.0,
        "" if not short else " (resident mlock-ed tables below %.1f GiB in %s: decode faults on them)"
        % (LOCKED_GIB, "/".join(short))))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
