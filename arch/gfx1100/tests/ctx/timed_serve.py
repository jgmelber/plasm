#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""timed_serve.py <engine> <ids.json> <max_new> <out.json>: run Plasm's SERVE_STDIN build once on the prompt ids in
ids.json ({"prompt": [...]}) and time it from the client side:
  load_s  = start -> READY;  ttft_s = request written -> first T: line;  prefill tok/s = n_prompt / ttft_s
  decode tok/s = (n_tokens - 1) / (last T: - first T:)   (client-side times; decode window only)
The engine's own stats lines are kept too. No GPU lock here: the caller holds it."""

import json
import struct
import subprocess
import sys
import time
from pathlib import Path

eng, idsf, n_new, outf = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ids = json.loads(Path(idsf).read_text())["prompt"]
t0 = time.monotonic()
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
toks, times, other, t_ready, t_req = [], [], [], None, None
for raw in p.stdout:
    line = raw.decode(errors="replace").rstrip("\n")
    now = time.monotonic()
    if t_ready is None and line.startswith("READY"):
        t_ready = now
        p.stdin.write(struct.pack("<II", len(ids), n_new) + struct.pack("<%dI" % len(ids), *ids))
        p.stdin.close()  # EOF: the persistent engine exits after this request
        t_req = time.monotonic()
        continue
    if line.startswith("T:"):
        toks.append(int(line.removeprefix("T:"), 16))
        times.append(now)
    else:
        other.append(line)
rc = p.wait()
r = {"rc": rc, "n_prompt": len(ids), "plasm": toks, "engine_lines": other[-12:]}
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
sys.exit(rc)
