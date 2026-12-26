#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""check_trace_json.py TRACE.json - validate a Chrome Trace Event Format file (stdlib only).

Checks the JSON object form ({"traceEvents": [...]}), required fields per phase type
(X: name/ts/dur/pid/tid, B/E, i/I with scope, C with numeric args, M metadata names,
s/t/f flow events with id), numeric timestamps, non-negative durations, matched flow ids,
and that complete events on one (pid, tid) nest properly (Perfetto drops improperly
nested slices). Exit status 0 = valid.
"""

import collections
import json
import numbers
import sys
from pathlib import Path

META = {"process_name", "process_labels", "process_sort_index", "thread_name", "thread_sort_index"}


def main(path):
    t = json.loads(Path(path).read_text())
    errs = []
    if not isinstance(t, dict) or not isinstance(t.get("traceEvents"), list):
        print("FAIL: top level must be an object with a traceEvents list")
        return 1
    ev = t["traceEvents"]
    cnt = collections.Counter()
    flows = collections.defaultdict(set)
    tracks = collections.defaultdict(list)
    for i, e in enumerate(ev):
        ph = e.get("ph")
        cnt[ph] += 1
        if ph not in ("X", "B", "E", "i", "I", "C", "M", "s", "t", "f"):
            errs.append(f"{i}: unsupported ph {ph!r}")
            continue
        if ph != "M" and not isinstance(e.get("ts"), numbers.Number):
            errs.append(f"{i}: ts must be a number")
        if "pid" not in e:
            errs.append(f"{i}: missing pid")
        if ph == "X":
            if not isinstance(e.get("dur"), numbers.Number) or e["dur"] < 0:
                errs.append(f"{i}: X needs dur >= 0")
            if "tid" not in e or "name" not in e:
                errs.append(f"{i}: X needs tid and name")
            else:
                tracks[(e["pid"], e["tid"])].append((e["ts"], e["ts"] + e["dur"], i))
        elif ph in ("i", "I"):
            if e.get("s", "t") not in ("g", "p", "t"):
                errs.append(f"{i}: instant scope must be g/p/t")
        elif ph == "C":
            a = e.get("args")
            if not isinstance(a, dict) or not a or not all(isinstance(v, numbers.Number) for v in a.values()):
                errs.append(f"{i}: counter args must be numeric")
        elif ph == "M":
            if e.get("name") not in META or not isinstance(e.get("args"), dict):
                errs.append(f"{i}: bad metadata event")
        elif ph in ("s", "t", "f"):
            if "id" not in e:
                errs.append(f"{i}: flow needs id")
            else:
                flows[e["id"]].add(ph)
    for fid, phs in flows.items():
        if "s" not in phs or "f" not in phs:
            errs.append(f"flow {fid}: needs both s and f")
    nest_bad = 0
    for sl in tracks.values():
        sl.sort(key=lambda x: (x[0], -x[1]))
        stack = []
        for b, e, i in sl:
            while stack and stack[-1] <= b + 1e-9:
                stack.pop()
            if stack and e > stack[-1] + 1e-6:
                nest_bad += 1
            stack.append(e)
    if nest_bad:
        errs.append(f"{nest_bad} complete events overlap without nesting on their track")
    print(f"events={len(ev)} by_phase={dict(cnt)} tracks={len(tracks)} flows={len(flows)}")
    for e in errs[:20]:
        print("ERR", e)
    print("PASS" if not errs else f"FAIL ({len(errs)} problems)")
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
