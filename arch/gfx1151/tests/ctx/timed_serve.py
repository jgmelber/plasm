#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""timed_serve.py <engine> <ids.json> <max_new> <out.json> [--warmup K]: run Plasm's SERVE_STDIN build on the prompt ids
in ids.json ({"prompt": [...]}) and time one request from the client side:
  load_s  = start -> READY;  ttft_s = request written -> first T: line;  prefill tok/s = n_prompt / ttft_s
  decode tok/s = (n_tokens - 1) / (last T: - first T:)   (client-side times; decode window only)
--warmup K: first K untimed requests on the same engine (the prompt ids reversed: same length, no shared prefix;
16 new tokens), so the timed request runs on a warm engine (code, weights and page cache touched) as a long-running
server would; default 0 (a fresh engine).
The engine's own stats lines are kept too. No GPU lock here: the caller holds it."""

import json
import struct
import subprocess
import sys
import time
from pathlib import Path

args, warm, i = [], 0, 1
while i < len(sys.argv):
    if sys.argv[i] == "--warmup":
        warm, i = int(sys.argv[i + 1]), i + 2
        continue
    if sys.argv[i].startswith("--warmup="):
        warm = int(sys.argv[i].split("=", 1)[1])
    else:
        args.append(sys.argv[i])
    i += 1
eng, idsf, n_new, outf = args[0], args[1], int(args[2]), args[3]
ids = json.loads(Path(idsf).read_text())["prompt"]
t0 = time.monotonic()
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
toks, times, other, pre, t_ready, t_req = [], [], [], [], None, None
for raw in p.stdout:
    line = raw.decode(errors="replace").rstrip("\n")
    now = time.monotonic()
    if t_req is None and line.startswith("READY"):
        if t_ready is None:
            t_ready = now
        if warm > 0:  # an untimed warmup request; its tokens and stats are discarded at the next READY
            warm -= 1
            w = ids[::-1]  # same length, different content: no prefix of the timed prompt is reused
            p.stdin.write(struct.pack("<II", len(w), 16) + struct.pack("<%dI" % len(w), *w))
            p.stdin.flush()
            continue
        p.stdin.write(struct.pack("<II", len(ids), n_new) + struct.pack("<%dI" % len(ids), *ids))
        p.stdin.close()  # EOF: the persistent engine exits after this request
        t_req = time.monotonic()
        continue
    if t_req is None:  # load lines and the warmup requests' output
        if not line.startswith("T:"):
            pre.append(line)
        continue
    if line.startswith("T:"):
        toks.append(int(line.removeprefix("T:"), 16))
        times.append(now)
    else:
        other.append(line)
rc = p.wait()
r = {"rc": rc, "n_prompt": len(ids), "plasm": toks, "engine_lines": (pre + other)[-12:] if not other else other[-12:]}
if t_ready:
    r["load_s"] = t_ready - t0
if times:
    r["ttft_s"] = times[0] - t_req
    r["prefill_tok_s"] = len(ids) / r["ttft_s"]
    r["wall_s"] = times[-1] - t_req
    if len(times) > 1:
        r["decode_tok_s"] = (len(times) - 1) / (times[-1] - times[0])
Path(outf).write_text(json.dumps(r))
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("plasm", "engine_lines")})
