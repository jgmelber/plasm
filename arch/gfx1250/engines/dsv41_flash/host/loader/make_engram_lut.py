# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Generate the DSv4.1 Flash Engram table from tokenizer.json on the CPU.

Requires tokenizers (tested with 0.23.3). See build_compressed_token_map
in DeepSeek-V4.1-Flash/inference/engram.py for the training convention.
"""

import argparse
import hashlib
import struct
from pathlib import Path

from tokenizers import Regex, Tokenizer, normalizers

TOKENS = 129280
COMPRESSED = 99092
EXPECTED = "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"


def build_table(tokenizer):
    size = tokenizer.get_vocab_size(with_added_tokens=True)
    if size != TOKENS:
        raise ValueError(f"expected {TOKENS} tokens, got {size}")
    # Protect a standalone space from the strip operation.
    space = "\ue000"
    fold = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex("^ $"), space),
            normalizers.Strip(),
            normalizers.Replace(space, " "),
        ]
    )
    seen = {}
    ids = []
    for i in range(size):
        raw = tokenizer.decode([i], skip_special_tokens=False)
        if "\ufffd" in raw:
            # Preserve the identity of an incomplete byte sequence.
            key = tokenizer.id_to_token(i)
            if key is None:
                raise ValueError(f"missing vocabulary entry {i}")
        else:
            key = fold.normalize_str(raw) or raw
        ids.append(seen.setdefault(key, len(seen)))
    if len(seen) != COMPRESSED:
        raise ValueError(f"expected {COMPRESSED} compressed IDs, got {len(seen)}")
    table = struct.pack(f"<{size}I", *ids)
    actual = hashlib.sha256(table).hexdigest()
    if actual != EXPECTED:
        raise ValueError(f"unexpected Engram table digest {actual}, check tokenizer and tokenizers version")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path, help="DSv4.1 Flash tokenizer.json")
    parser.add_argument("output", type=Path, help="destination engram_lut.u32")
    args = parser.parse_args()
    if args.tokenizer.resolve() == args.output.resolve():
        parser.error("input and output must be different files")
    table = build_table(Tokenizer.from_file(str(args.tokenizer)))
    args.output.write_bytes(table)
    print(f"Wrote {len(table)} bytes to {args.output} (sha256 {EXPECTED})")


if __name__ == "__main__":
    main()
