#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Encode/decode GLM-5.3 token IDs using tokenizer.json (stdlib only)."""

import hashlib
import json
import sys
from pathlib import Path


def load_vocab(tok_json: Path):
    data = json.loads(tok_json.read_text())
    vocab = data["model"]["vocab"]
    id2tok = {int(v): k for k, v in vocab.items()}
    for item in data.get("added_tokens", []):
        id2tok[int(item["id"])] = item["content"]
    return vocab, id2tok


def bytes_unicode_inv():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode_ids(ids, id2tok):
    u2b = bytes_unicode_inv()
    raw = bytearray()
    for tid in ids:
        tok = id2tok.get(tid, f"<{tid}>")
        if tok.startswith("<|") and tok.endswith("|>"):
            raw.extend(tok.encode("utf-8"))
        else:
            for ch in tok:
                if ch in u2b:
                    raw.append(u2b[ch])
                else:
                    raw.extend(ch.encode("utf-8"))
    return raw.decode("utf-8", errors="replace")


if __name__ == "__main__":
    tok_path = Path(sys.argv[1])
    mode = sys.argv[2]
    vocab, id2tok = load_vocab(tok_path)
    if mode == "decode":
        ids = [int(x) for x in sys.argv[3:]]
        h = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]
        print(f"SHA256={h} N={len(ids)}")
        print("IDS:", ids)
        print("TEXT:", decode_ids(ids, id2tok))
    elif mode == "lookup":
        for w in sys.argv[3:]:
            print(w, "->", vocab.get(w))
