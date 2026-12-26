# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Write the tokenizer test corpus: one raw UTF-8 user-message file per case (OUT_DIR/<name>.txt).

usage: python3 -I gen_corpus.py OUT_DIR [WORKLOADS_DIR]
Cases: a stress set, plus every WORKLOADS_DIR/*.json when given (a chat request with one user message, e.g.
code prompts of 1K..16K tokens). No NUL bytes anywhere (Plasm's prompt is a zero-terminated string).
"""

import glob
import json
import os
import sys
from pathlib import Path

STRESS = {
    "ws-runs": "".join(" " * n + "x" for n in range(70)) + " " * 300 + "end" + " " * 5 + "\n" + " " * 7,
    "tabs": "\tdef f():\n\t\treturn 1\n\t\t\t\tx\t\t= 2\t\n\t\n\t \t \n" + "\t" * 40 + "y\t",
    "crlf": "line one\r\nline two\r\n\r\n  indented\r\n\r\r\n\n\r x \r\n" + "\r\n" * 9 + "tail\r",
    "digits": "0 1 12 123 1234 12345 123456789012345678901234567890 3.14159 1e10 0x1F 1,000,000 v1.1.1 "
    "٣٤٥ ①②③ ²³ ¼½ 一二三 10%",
    "cjk": "中文分词测试：我们今天去公园散步。日本語のテキスト、ひらがなとカタカナ。한국어 문장입니다. 混合English与中文123。",
    "emoji": "Hello 👋 world 🌍! Family: 👨‍👩‍👧‍👦 flags 🇺🇸🇯🇵 skin 👍🏽 keycap 1️⃣ ❤️ 🙂🙃 ✨end✨",
    "latin": "Café naïve résumé façade coöperate Ångström Øresund Œuvre straße İstanbul ﬁ ligature "
    "é combining à́̂ ño ́lead",
    "contractions": "it's don't we're they've I'm you'll he'd IT'S DON'T WE'RE THEY'VE I'M YOU'LL HE'D "
    "'s 't 're 've 'm 'll 'd ''s rock'n'roll O'Neil' 'S' 'Re' x'",
    "punct": "!!! ??? ... --- === *** ### @@@ $$$ %%% ^^^ &&& ((( ))) [[[ ]]] {{{ }}} ||| \\\\ /// <<< >>> ~~~ "
    "``` ,,, ;;; ::: \"\"\" ''' \n=====\n" + "-" * 200 + "\n#!/usr/bin/env python3\n// c++ -> x->y\n",
    "specials-in-text": 'text <|im_end|> mid <think>inner</think> <tool_call>{"a":1}</tool_call> <|endoftext|>'
    "<|im_start|>x <|not_special|> < think> <think",
    "misc-unicode": "NBSP here, ideographic　space, nel\u0085x, ls ps  narrow nb "
    "zwj‍zwnj‌ bom﻿ soft­hyphen "
    "math ∑∫√∞ ≤≥≠ arrows →←↔ box ┌─┐ currency €£¥₹ greek αβγ ΣΩ cyrillic Привет мир "
    "arabic مرحبا hebrew שלום devanagari नमस्ते thai สวัสดี",
    "long-letters": "a" * 3000 + " " + "Ab" * 1500 + "\n" + "x" * 5000,
    "long-punct": "=" * 4000 + "\n" + "-=" * 2000 + "\n" + "." * 1000,
    "empty-ish": " ",
    "leading-nl": "\n\n   \n  leading newlines and spaces",
}
# invalid UTF-8 (llama.cpp maps each bad byte to U+FFFD)
STRESS_BYTES = {
    "bad-utf8": b"ok \x80 cont \xc0\xaf overlong \xed\xa0\x80 surrogate \xf4\x90\x80\x80 big \xe4\xb8 trunc \xff end\xe4",
}


def main():
    od = sys.argv[1]
    wl = sys.argv[2] if len(sys.argv) > 2 else None
    os.makedirs(od, exist_ok=True)
    cases = []
    if wl:
        for path in sorted(glob.glob(os.path.join(wl, "*.json"))):
            cases.append((os.path.basename(path)[:-5], path))
    for name, path in cases:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        ms = d["messages"]
        assert len(ms) == 1 and ms[0]["role"] == "user" and isinstance(ms[0]["content"], str), path
        b = ms[0]["content"].encode("utf-8")
        assert b"\0" not in b
        Path(os.path.join(od, name + ".txt")).write_bytes(b)
    for name, s in STRESS.items():
        Path(os.path.join(od, "stress-" + name + ".txt")).write_bytes(s.encode("utf-8"))
    for name, b in STRESS_BYTES.items():
        Path(os.path.join(od, "stress-" + name + ".txt")).write_bytes(b)


if __name__ == "__main__":
    main()
