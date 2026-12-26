# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""fuzz_corpus.py OUT_DIR N SEED: N random prompts (<name>.txt) mixing every class the qwen35 split reads:
ASCII letters/digits/punct, apostrophe contractions, spaces/tabs/CR/LF runs, Unicode whitespace, combining marks,
accented Latin, CJK, Hangul, emoji with ZWJ/variation selectors, non-BMP letters, special-token texts, and
invalid UTF-8 bytes. No NUL bytes."""

import os
import random
import sys
from pathlib import Path

PAL = [
    lambda r: r.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") * r.randint(1, 3),
    lambda r: "".join(r.choice("etaoinshrdlu") for _ in range(r.randint(1, 12))),
    lambda r: r.choice("0123456789") * r.randint(1, 4),
    lambda r: r.choice('!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~'),
    lambda r: "'" + r.choice(["s", "t", "re", "ve", "m", "ll", "d", "S", "T", "RE", "Ve", "mM", "LL", "D", "x", ""]),
    lambda r: " " * r.randint(1, 9),
    lambda r: r.choice(["\t", "\n", "\r", "\r\n", "\n\n", " \n", "\t\n ", "\n   "]),
    lambda r: r.choice(" 　\u0085     \u000b\u000c"),
    lambda r: r.choice("̧́̀̈⃝ःि️‍‌"),
    lambda r: r.choice(["é", "ñ", "ü", "Å", "ø", "ß", "Ł", "ç", "İ", "ı", "ǅ", "ʰ", "µ", "ª"]),
    lambda r: "".join(chr(r.randint(0x4E00, 0x9FA5)) for _ in range(r.randint(1, 5))),
    lambda r: "".join(chr(r.randint(0xAC00, 0xD7A3)) for _ in range(r.randint(1, 3))),
    lambda r: r.choice(["👋", "🌍", "👨‍👩‍👧", "❤️", "1️⃣", "🇺🇸", "👍🏽", "🙂"]),
    lambda r: r.choice(["𝐀𝐁", "𐐀", "𝟘𝟙", "𠀀", "\U0001f600", "\U000e0001", "\U0010fffd"]),
    lambda r: r.choice(
        [
            "<|im_end|>",
            "<think>",
            "</think>",
            "<|im_start|>",
            "<tool_call>",
            "<|endoftext|>",
            "<|im_end",
            "im_end|>",
            "<<think>>",
            "<|vision_pad|>",
            "[PAD248077]",
        ]
    ),
    lambda r: r.choice("²³¹¼½①②٣४৪०Ⅻ"),
    lambda r: r.choice("∑√∞≤→€£¥©®™°±×÷§¶•…‰′″‹›«»"),
    lambda r: r.choice(["=" * 20, "-" * 33, "#" * 7, "*" * 5, "." * 12, "/" * 9]),
]
BAD = [
    b"\x80",
    b"\xbf",
    b"\xc0\xaf",
    b"\xe0\x80\x80",
    b"\xed\xa0\x80",
    b"\xf4\x90\x80\x80",
    b"\xf8",
    b"\xff",
    b"\xe4\xb8",
    b"\xc3",
    b"\xf0\x9f\x98",
]


def main():
    od, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(od, exist_ok=True)
    r = random.Random(seed)
    for i in range(n):
        parts = []
        for _ in range(r.randint(1, 400)):
            if r.random() < 0.03:
                parts.append(r.choice(BAD))
            else:
                parts.append(r.choice(PAL)(r).encode("utf-8"))
        b = b"".join(parts)
        assert b"\0" not in b
        Path(os.path.join(od, "fuzz-%04d.txt" % i)).write_bytes(b)


if __name__ == "__main__":
    main()
