# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import os
import socket
import sys
import threading

port = int(sys.argv[1])
res = {}
FAM = int(sys.argv[3]) if len(sys.argv) > 3 else 0  # family offset (another wave of distinct prompts)


def run(q, n, gen):
    h = q % 16 + 1 + FAM  # 16 prompt families (distinct radix branches); the mock model keys on the first token
    if os.environ.get("FAMILY"):
        h = int(os.environ["FAMILY"])  # one family: shared prefixes (radix hits)
    ids = [(7 * p + 3 + 1009 * h) % 129280 for p in range(n)]
    f = ids[0]
    body = json.dumps(
        {"prompt_token_ids": ids, "max_tokens": gen, "stream": True, "ignore_eos": True, "temperature": 0}
    )
    req = f"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n{body}"
    s = socket.create_connection(("127.0.0.1", port), timeout=120)
    s.sendall(req.encode())
    out = b""
    while True:
        d = s.recv(65536)
        if not d:
            break
        out += d
    toks = []
    for line in out.decode().split("\n"):
        if line.startswith("data: {"):
            toks += [int(t) for t in json.loads(line[6:])["choices"][0]["text"].split()]
    want = [(7 * (n + i) + 3 + 1009 * f) % 129280 for i in range(gen)]
    res[q] = (toks == want, len(toks), gen, "[DONE]" in out.decode())


shapes = [(40, 30), (150, 41), (300, 25), (17, 60), (700, 9)]  # 700: several prefill chunks (mid-prefill skips)
if len(sys.argv) > 2:  # N concurrent requests of mixed sizes (scale test)
    n = int(sys.argv[2])
    shapes = [(17 + (q * 37) % 180, 6 + (q * 13) % 19) for q in range(n)]
    if os.environ.get("PLEN"):  # fixed shapes: PLEN prompt tokens (+q), GEN tokens each
        shapes = [(int(os.environ["PLEN"]) + q, int(os.environ.get("GEN", "64"))) for q in range(n)]
th = [threading.Thread(target=run, args=(q, n, g)) for q, (n, g) in enumerate(shapes)]
[t.start() for t in th]
[t.join() for t in th]
ok = all(v[0] and v[3] for v in res.values())
for q in sorted(res)[:8] if len(res) > 8 else sorted(res):
    print(
        "request",
        q,
        "exact" if res[q][0] else "WRONG",
        "%d/%d tokens" % (res[q][1], res[q][2]),
        "done" if res[q][3] else "NO DONE",
    )
bad = [q for q in res if not (res[q][0] and res[q][3])]
print("%d requests, %d wrong" % (len(res), len(bad)), bad[:10])
print("DRY_CLIENT_OK" if ok and len(res) == len(shapes) else "DRY_CLIENT_FAIL")
sys.exit(0 if ok else 1)
