#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""start_once.py <engine> <ids.json> [max_new] [n_ids] [--json] - one serve-engine start: start, one request, EOF.
Prints one line: status rc load_s majflt n_tokens avail_gib cache_gib gtt_gib kind   (--json: one JSON object that also has the ids, decode tok/s and
the major faults taken during the request and the engine's mlock-ed GiB after the load, for cold_start.py)
  status: ok | exit3 (the known queue-start fault, README "Known limits") | died (any other exit) | hang (a deadline
  passed: the engine is killed) | bad (malformed reply, more than max_new tokens, a token count that differs from
  the engine's "Decoded tokens", or exit status != 0 after EOF)
  load_s: start -> READY (- if not reached); majflt: the engine's major page faults (RUSAGE_CHILDREN after exit);
  avail/cache/gtt: host MemAvailable, page cache and GPU GTT in use just before the start (GiB; gtt - if unknown).
When the engine fails, its last output lines go to stderr. kind names an exit-3 queue-start fault by its signature:
  vmfault-create  "KFD VM FAULT va: ..." + "QUEUE START FAILED stage=...fffe" (GPU VM fault at CREATE_QUEUE)
  vmfault-fetch   "KFD VM FAULT va: ..." + "stage=...ffff" (fault on the queue's first fetch)
  sync-timeout    "KFD SYNC TIMEOUT" + "stage=...ffff" with no VM fault line (runtimes before the fail-fast report)
  create-failed   "QWEN4-KFD FAIL code=0x...e110" (CREATE_QUEUE itself failed)
  other           any other exit 3;  - when the start did not exit 3.
Since 0cce0a8 the KFD lines go to the engine's stderr, which serve_client merges into the lines read here, and stdout
ends with "QWEN4-KFD FAIL code=0x...e110 / e111 / e112" (create / VM fault at create / start fence); either source
classifies the start.
The caller holds /tmp/qwen4-gpu.lock. Env: LOAD_TIMEOUT (s, default 600), REQ_TIMEOUT (s, default 120)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_client as sc

args = [x for x in sys.argv[1:] if x != "--json"]
as_json = len(args) != len(sys.argv) - 1
eng, idsf = args[0], args[1]
max_new = int(args[2]) if len(args) > 2 else 16
ids = sc.load_ids(idsf, int(args[3]) if len(args) > 3 else None)
res = {
    "kind": "-",
    "status": "ok",
    "rc": 0,
    "load_s": None,
    "ids": [],
    "dec": 0.0,
    "majflt_req": None,
    "mem": sc.host_mem(),
    "locked_gib": None,
}
e = None
try:
    e = sc.Engine(eng, load_timeout=float(os.environ.get("LOAD_TIMEOUT", 600)))  # noqa: PLW1508
    res["load_s"] = e.load_s
    res["locked_gib"] = e.locked_gib()
    res["mem_ready"] = sc.host_mem()
    if as_json:  # page-cache residency of the shards at READY (what the load leaves behind besides its own copy)
        res["cached_ready"] = [sc.resident_fraction(sc.shard_path(k)) for k in (1, 2)]
    f0 = e.majflt()
    r = e.request(ids, max_new, timeout=float(os.environ.get("REQ_TIMEOUT", 120)))  # noqa: PLW1508
    res["majflt_req"] = e.majflt() - f0
    res["ids"], res["dec"] = r["ids"], r.get("decode_tok_s", 0.0)
    res["rc"] = e.close()
    dec = next((l for l in r["stats"] if "Decoded tokens:" in l), None)
    # 0 tokens is a valid reply (the first greedy token was end-of-turn) when the engine's own count agrees
    if (
        r["bad"]
        or res["rc"] != 0
        or len(r["ids"]) > max_new
        or dec is None
        or int(dec.split("Decoded tokens:")[1].split()[0]) != len(r["ids"])
    ):
        res["status"] = "bad"
except sc.EngineDied as x:
    res["rc"] = x.rc
    res["status"] = "exit3" if x.rc == 3 else "died"
    sys.stderr.write("\n".join(x.tail[-8:]) + "\n")
    if x.rc == 3:
        t = "\n".join(x.tail)
        vm = "KFD VM FAULT" in t
        code = t.rsplit("FAIL code=", 1)[1].split()[0].lower() if "FAIL code=" in t else ""
        res["kind"] = (
            "create-failed"
            if code.endswith("e110")
            else "vmfault-create"
            if code.endswith("e111") or (vm and "stage=fffffffffffffffe" in t)
            else "vmfault-fetch"
            if vm
            else "sync-timeout"
            if code.endswith("e112") or "KFD SYNC TIMEOUT" in t
            else "other"
        )
except sc.Hang as x:
    res["status"], res["rc"] = "hang", -1
    sys.stderr.write("%s\n" % x)
    if e is not None:
        e.kill()
res["majflt"] = sc.majflt_children()
if as_json:
    print(json.dumps(res), flush=True)
else:
    av, ca, gt = res["mem"]
    print(
        res["status"],
        res["rc"],
        "-" if res["load_s"] is None else "%.2f" % res["load_s"],
        res["majflt"],
        len(res["ids"]),
        "%.1f" % av,
        "%.1f" % ca,
        "-" if gt is None else "%.1f" % gt,
        res["kind"],
        flush=True,
    )
