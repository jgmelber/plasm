# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Python port of llama.cpp v1.1.1 (commit 1579b0254) tokenization for tokenizer.ggml.pre = "qwen4".

PRE-CHECK ONLY. The reference is llama.cpp itself (llama_ids.sh). This file ports, line for line:
  - unicode.cpp unicode_cpts_from_utf8 / unicode_cpt_from_utf8 (invalid bytes -> U+FFFD, one byte each)
  - unicode.cpp unicode_regex_split_custom_qwen35 (the code llama.cpp runs for the QWEN35 pre type, which "qwen4" maps to)
  - unicode-data.cpp category flags + whitespace set (parsed from the llama.cpp source file)
  - llama-vocab.cpp llm_tokenizer_bpe_session::tokenize with ignore_merges = true (set for "qwen4")
  - llama-vocab.cpp tokenizer_st_partition with parse_special = true (llama-server tokenizes the rendered chat
    template with parse_special = true); special cache = token types CONTROL/USER_DEFINED/UNKNOWN, longest first
  - the GGUF chat template's output for one user message, reasoning effort "off" (what Plasm emits)
"""

import heapq
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pathlib import Path

import gguf_meta

F_UNDEF, F_NUM, F_LET, F_SEP, F_ACC, F_PUN, F_SYM, F_CTL, F_WS = 1, 2, 4, 8, 0x10, 0x20, 0x40, 0x80, 0x100


def load_flags(unicode_data_cpp):
    src = Path(unicode_data_cpp).read_text(encoding="utf-8")
    body = src.split("unicode_ranges_flags = {", 1)[1].split("};", 1)[0]
    ranges = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{(0x[0-9A-Fa-f]+),\s*(0x[0-9A-Fa-f]+)\}", body)]
    wsb = src.split("unicode_set_whitespace = {", 1)[1].split("};", 1)[0]
    ws = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", wsb)]
    fl = [F_UNDEF] * 0x110000
    for i in range(1, len(ranges)):
        s, f = ranges[i - 1]
        e = ranges[i][0]
        for c in range(s, e):
            fl[c] = f
    for c in ws:
        fl[c] |= F_WS
    return fl


class Ref:
    def __init__(self, gguf_path, unicode_data_cpp):
        m = gguf_meta.load(gguf_path)
        assert m["tokenizer.ggml.pre"] == b"qwen4", m["tokenizer.ggml.pre"]
        assert m["tokenizer.ggml.model"] == b"gpt2"
        self.tokens = m["tokenizer.ggml.tokens"]
        self.ttype = m["tokenizer.ggml.token_type"]
        self.tok2id = {}
        for i, t in enumerate(self.tokens):
            self.tok2id[t] = i  # llama.cpp: token_to_id[word] = i (last wins)
        self.ranks = {}
        for i, w in enumerate(m["tokenizer.ggml.merges"]):
            sep = w.find(b" ", 1) if w else -1
            a, b = (w[:sep], w[sep + 1 :]) if sep >= 0 else (w, b"")
            self.ranks.setdefault((a, b), i)  # emplace: first wins
        # special cache: CONTROL(3) | USER_DEFINED(4) | UNKNOWN(2); sorted by text length desc
        sp = [i for i, t in enumerate(self.ttype) if t in (2, 3, 4)]
        sp.sort(key=lambda i: -len(self.tokens[i]))  # NOTE: std::sort is unstable; ties are disjoint "<...>" texts here
        self.special = sp
        self.fl = load_flags(unicode_data_cpp)
        # GPT-2 byte -> unicode
        bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.b2u = {b: chr(c).encode("utf-8") for b, c in zip(bs, cs)}

    # ---- unicode.cpp ----
    @staticmethod
    def cpts_from_utf8(s):
        out = []
        off = 0
        n = len(s)
        while off < n:
            b0 = s[off]
            if not (b0 & 0x80):
                out.append(b0)
                off += 1
                continue
            ok = False
            if b0 & 0x40:
                if not (b0 & 0x20):
                    if not (off + 1 >= n or (s[off + 1] & 0xC0) != 0x80):
                        r = ((b0 & 0x1F) << 6) | (s[off + 1] & 0x3F)
                        if r >= 0x80:
                            out.append(r)
                            off += 2
                            ok = True
                elif not (b0 & 0x10):
                    if not (off + 2 >= n or (s[off + 1] & 0xC0) != 0x80 or (s[off + 2] & 0xC0) != 0x80):
                        r = ((b0 & 0x0F) << 12) | ((s[off + 1] & 0x3F) << 6) | (s[off + 2] & 0x3F)
                        if r >= 0x800:
                            out.append(r)
                            off += 3
                            ok = True
                elif not (b0 & 0x08) and not (
                    off + 3 >= n
                    or (s[off + 1] & 0xC0) != 0x80
                    or (s[off + 2] & 0xC0) != 0x80
                    or (s[off + 3] & 0xC0) != 0x80
                ):
                    r = (
                        ((b0 & 0x07) << 18)
                        | ((s[off + 1] & 0x3F) << 12)
                        | ((s[off + 2] & 0x3F) << 6)
                        | (s[off + 3] & 0x3F)
                    )
                    if 0x10000 <= r <= 0x10FFFF:
                        out.append(r)
                        off += 4
                        ok = True
            if not ok:
                out.append(0xFFFD)
                off += 1
        return out

    @staticmethod
    def cpt_to_utf8(c):
        if c < 0x80:
            return bytes([c])
        if c < 0x800:
            return bytes([0xC0 | (c >> 6), 0x80 | (c & 0x3F)])
        if c < 0x10000:
            return bytes([0xE0 | (c >> 12), 0x80 | ((c >> 6) & 0x3F), 0x80 | (c & 0x3F)])
        return bytes([0xF0 | (c >> 18), 0x80 | ((c >> 12) & 0x3F), 0x80 | ((c >> 6) & 0x3F), 0x80 | (c & 0x3F)])

    def split_qwen35(self, text):
        cpts = self.cpts_from_utf8(text)
        n = len(cpts)
        fl = self.fl
        OOR = 0xFFFFFFFF

        def gc(p):
            return cpts[p] if 0 <= p < n else OOR

        def gf(p):
            if 0 <= p < n:
                c = cpts[p]
                return fl[c] if c < 0x110000 else F_UNDEF
            return 0

        def low(c):
            return c + 32 if 0x41 <= c <= 0x5A else c  # see header: only U+0130->i, U+212A->k map non-ASCII to ASCII

        words = []
        prev = 0

        def add(end):
            nonlocal prev
            ln = end - prev
            if ln > 0:
                words.append((prev, end))
            prev = end
            return ln

        pos = 0
        while pos < n:
            cpt = gc(pos)
            f = gf(pos)
            if cpt == 0x27 and pos + 1 < n:
                cn = low(gc(pos + 1))
                if cn in (0x73, 0x74, 0x6D, 0x64):
                    pos += add(pos + 2)
                    continue
                if pos + 2 < n:
                    cnn = low(gc(pos + 2))
                    if (cn == 0x72 and cnn == 0x65) or (cn == 0x76 and cnn == 0x65) or (cn == 0x6C and cnn == 0x6C):
                        pos += add(pos + 3)
                        continue
            if not (cpt == 13 or cpt == 10 or (f & F_NUM)) and (
                (f & (F_LET | F_ACC)) or (gf(pos + 1) & (F_LET | F_ACC))
            ):
                pos += 1
                while gf(pos) & (F_LET | F_ACC):
                    pos += 1
                add(pos)
                continue
            if f & F_NUM:
                pos += 1
                add(pos)
                continue
            f2 = gf(pos + 1) if cpt == 0x20 else f
            if not (f2 & (F_WS | F_LET | F_ACC | F_NUM)) and f:
                pos += cpt == 0x20
                while not (f2 & (F_WS | F_LET | F_ACC | F_NUM)) and f2:
                    pos += 1
                    f2 = gf(pos)
                c2 = gc(pos)
                while c2 == 13 or c2 == 10:
                    pos += 1
                    c2 = gc(pos)
                add(pos)
                continue
            nws = 0
            last = 0
            while gf(pos + nws) & F_WS:
                c2 = gc(pos + nws)
                if c2 == 13 or c2 == 10:
                    last = pos + nws + 1
                nws += 1
            if last > 0:
                pos = last
                add(pos)
                continue
            if nws > 1 and gc(pos + nws) != OOR:
                pos += nws - 1
                add(pos)
                continue
            if nws > 0:
                pos += nws
                add(pos)
                continue
            pos += 1
            add(pos)
        out = []
        for s, e in words:
            out.append(b"".join(self.cpt_to_utf8(c) for c in cpts[s:e]))
        return out

    # ---- llama-vocab.cpp BPE session ----
    def bpe_word(self, word_bytes):
        enc = b"".join(self.b2u[b] for b in word_bytes)
        tid = self.tok2id.get(enc)
        if tid is not None:  # ignore_merges
            return [tid]
        syms = []  # [text(bytes, gpt2-encoded), prev, next, n]
        chars = [self.b2u[b] for b in word_bytes]
        for i, ch in enumerate(chars):
            syms.append([ch, i - 1, i + 1 if i + 1 < len(chars) else -1])
        q = []

        def add_bigram(l, r):
            if l == -1 or r == -1:
                return
            rk = self.ranks.get((syms[l][0], syms[r][0]))
            if rk is None:
                return
            heapq.heappush(q, (rk, l, r, len(syms[l][0]) + len(syms[r][0])))

        for i in range(1, len(syms)):
            add_bigram(i - 1, i)
        while q:
            _rk, l, r, size = heapq.heappop(q)
            L, R = syms[l], syms[r]
            if not L[0] or not R[0] or len(L[0]) + len(R[0]) != size:
                continue
            L[0] = L[0] + R[0]
            R[0] = b""
            L[2] = R[2]
            if R[2] >= 0:
                syms[R[2]][1] = l
            add_bigram(L[1], l)
            add_bigram(l, L[2])
        out = []
        for s in syms:
            if not s[0]:
                continue
            t = self.tok2id.get(s[0])
            if t is None:
                # per-byte fallback (never taken for this vocab: every merge result is a token)
                raise AssertionError("merge result not in vocab")
            out.append(t)
        return out

    def tokenize_text(self, text):
        out = []
        for w in self.split_qwen35(text):
            out.extend(self.bpe_word(w))
        return out

    # ---- tokenizer_st_partition(parse_special = true) ----
    def tokenize(self, raw, parse_special=True):
        frags = [("t", 0, len(raw))]
        if parse_special:
            for sid in self.special:
                st = self.tokens[sid]
                nf = []
                for fr in frags:
                    if fr[0] != "t":
                        nf.append(fr)
                        continue
                    off, ln = fr[1], fr[2]
                    while True:
                        mt = raw.find(st, off, off + ln)
                        if mt < 0:
                            nf.append(("t", off, ln))
                            break
                        if mt > off:
                            nf.append(("t", off, mt - off))
                        nf.append(("s", sid))
                        end = off + ln
                        off = mt + len(st)
                        ln = end - off
                        if ln <= 0:
                            break
                frags = [f for f in nf if f[0] == "s" or f[2] > 0]
        out = []
        for fr in frags:
            if fr[0] == "s":
                out.append(fr[1])
            else:
                out.extend(self.tokenize_text(raw[fr[1] : fr[1] + fr[2]]))
        return out


def render_chat(user_bytes):
    """The GGUF template for [user] with reasoning effort "off" (enable_thinking=false), add_generation_prompt."""
    return (
        b"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
        + user_bytes
        + b"<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def default_paths():
    # TOK_GGUF: the model's first GGUF shard (or a copy of its header with the vocab);
    # TOK_UDATA: llama.cpp's src/unicode-data.cpp (the same release as the reference ids).
    return os.environ["TOK_GGUF"], os.environ["TOK_UDATA"]


if __name__ == "__main__":
    # usage: tokref.py OUT_DIR file1.txt [file2.txt ...] -> OUT_DIR/<name>.ids (one decimal id per line, chat-rendered)
    g, u = default_paths()
    r = Ref(g, u)
    od = sys.argv[1]
    for p in sys.argv[2:]:
        ids = r.tokenize(render_chat(Path(p).read_bytes()))
        with open(os.path.join(od, os.path.basename(p).rsplit(".", 1)[0] + ".ids"), "w") as f:
            f.write("".join("%d\n" % i for i in ids))
        print(os.path.basename(p), len(ids))
