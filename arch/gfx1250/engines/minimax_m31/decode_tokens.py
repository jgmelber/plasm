#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Zero-dependency tokenizer helper for MiniMax M3.1 Flash (reads tokenizer.json)."""

import json
import sys
from pathlib import Path


def load_id_to_tok(model_dir: Path):
    tj = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id2tok = {}
    for tok, tid in tj.get("model", {}).get("vocab", {}).items():
        id2tok[int(tid)] = tok
    for item in tj.get("added_tokens", []):
        id2tok[int(item["id"])] = item["content"]
    return id2tok


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode_ids(model_dir: Path, ids):
    id2tok = load_id_to_tok(model_dir)
    u2b = bytes_to_unicode()
    raw = bytearray()
    out_parts = []
    for tid in ids:
        t = id2tok.get(tid, f"<{tid}>")
        if t.startswith("<") and t.endswith(">") or t in ("]~b]", "[e~[", "]~!b["):
            if raw:
                out_parts.append(raw.decode("utf-8", errors="replace"))
                raw.clear()
            out_parts.append(t)
        else:
            for ch in t:
                if ch in u2b:
                    raw.append(u2b[ch])
                else:
                    if raw:
                        out_parts.append(raw.decode("utf-8", errors="replace"))
                        raw.clear()
                    out_parts.append(ch)
    if raw:
        out_parts.append(raw.decode("utf-8", errors="replace"))
    return "".join(out_parts)


if __name__ == "__main__":
    mdir = Path(sys.argv[1])
    ids = [int(x) for x in sys.argv[2:]]
    print(decode_ids(mdir, ids))
