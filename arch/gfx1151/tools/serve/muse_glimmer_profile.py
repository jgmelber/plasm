# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""muse_glimmer_profile.py: Model profile (tokenizer, ATEM chat template, output stream parser)
for Muse Glimmer 1.5 30B, loaded by plasm_openai.py when serving a Muse Glimmer GGUF.
Python stdlib only.
"""

import heapq
import json
import os
import re
import struct
import sys
import time
import unicodedata

# Compiled ASCII fast-path matching llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O
_GPT4O_ASCII_RE = re.compile(
    r"[^\r\nA-Za-z0-9]?(?:[A-Z]*[a-z]+|[A-Z]+)(?:'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL]))?"
    r"|[0-9]{1,3}"
    r"| ?[^\sA-Za-z0-9]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

HERE = os.path.dirname(os.path.abspath(__file__))
TOKDIR = os.path.abspath(os.path.join(HERE, "..", "..", "..", "gfx1201", "tests", "tok"))

EFFORT_MAP = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}


def detect_gguf_arch(gguf_path):
    """Fast GGUF v3 header peek returning general.architecture (e.g. 'muse-glimmer', 'qwen4exp')."""
    with open(gguf_path, "rb") as f:
        hdr = f.read(24)
        if len(hdr) < 24 or hdr[:4] != b"GGUF":
            return ""
        _, _ver, _nt, nkv = struct.unpack("<4sIQQ", hdr)

        def rstr():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(t):
            if t in (0, 1, 7):
                f.read(1)
            elif t in (2, 3):
                f.read(2)
            elif t in (4, 5, 6):
                f.read(4)
            elif t in (10, 11, 12):
                f.read(8)
            elif t == 8:
                return rstr()
            elif t == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                for _ in range(ln):
                    skip_val(et)
            return None

        for _ in range(nkv):
            k = rstr()
            (t,) = struct.unpack("<I", f.read(4))
            v = skip_val(t)
            if k == "general.architecture" and isinstance(v, str):
                return v
    return ""


class MuseTokenizer:
    """Muse Glimmer 1.5 GGUF vocabulary + exact GPT4O (inkling2) BPE tokenizer."""

    def __init__(self, gguf_path):
        if TOKDIR not in sys.path:
            sys.path.insert(0, TOKDIR)
        import gguf_meta

        m = gguf_meta.load(gguf_path)
        self.tokens = m["tokenizer.ggml.tokens"]
        self.ttype = m["tokenizer.ggml.token_type"]
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.ranks = {}
        for i, w in enumerate(m["tokenizer.ggml.merges"]):
            sep = w.find(b" ", 1) if w else -1
            a, b = (w[:sep], w[sep + 1 :]) if sep >= 0 else (w, b"")
            self.ranks.setdefault((a, b), i)

        # Special tokens: CONTROL(3) | USER_DEFINED(4) | UNKNOWN(2), longest first
        sp = [i for i, t in enumerate(self.ttype) if t in (2, 3, 4) and self.tokens[i]]
        sp.sort(key=lambda i: -len(self.tokens[i]))
        self.special = sp
        self.special_bytes = [(i, self.tokens[i]) for i in sp]

        # GPT-2 byte <-> unicode table
        bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.b2u = {b: chr(c).encode("utf-8") for b, c in zip(bs, cs)}
        u2b = {chr(c): b for b, c in zip(bs, cs)}

        # Piece decode table (control tokens -> empty bytes, matching llama-server)
        self.piece = []
        self.raw_piece = []
        for t, ty in zip(self.tokens, self.ttype):
            try:
                raw_b = bytes(u2b[ch] for ch in t.decode("utf-8"))
            except (KeyError, UnicodeDecodeError):
                raw_b = t
            self.raw_piece.append(raw_b)
            self.piece.append(raw_b if ty in (1, 4, 6) else b"")

        self.id_start = self.tok2id.get(b"<|start|>", 200022)
        self.id_msg = self.tok2id.get(b"<|message|>", 200023)
        self.id_eom = self.tok2id.get(b"<|eom|>", 200007)
        self.id_eot = self.tok2id.get(b"<|eot|>", 200008)
        self.id_eos = self.tok2id.get(b"<|end_of_text|>", 200001)
        self._bpe_cache = {}

    @staticmethod
    def _is_letter_or_mark(ch):
        return unicodedata.category(ch)[0] in ("L", "M")

    @staticmethod
    def _is_number(ch):
        return unicodedata.category(ch)[0] == "N"

    @staticmethod
    def _is_ws(ch):
        return ch.isspace()

    @classmethod
    def _is_upper_ascii(cls, ch):
        cat = unicodedata.category(ch)
        return cat[0] == "M" or cat in ("Lu", "Lt", "Lm", "Lo")

    @classmethod
    def _is_lower_ascii(cls, ch):
        cat = unicodedata.category(ch)
        return cat[0] == "M" or cat in ("Ll", "Lm", "Lo")

    @staticmethod
    def _match_contraction(s, pos, n):
        if pos + 1 >= n or s[pos] != "'":
            return 0
        c1 = s[pos + 1].lower()
        if c1 in ("s", "t", "m", "d"):
            return 2
        if pos + 2 < n:
            c2 = s[pos + 2].lower()
            if (c1 == "r" and c2 == "e") or (c1 == "v" and c2 == "e") or (c1 == "l" and c2 == "l"):
                return 3
        return 0

    @classmethod
    def split_gpt4o(cls, text):
        """Exact port of llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O pre-tokenizer."""
        if text.isascii():
            return [m.group(0).encode("ascii") for m in _GPT4O_ASCII_RE.finditer(text)]
        n = len(text)
        pos = 0
        out = []
        while pos < n:
            ch = text[pos]
            is_pfx = (ch not in ("\r", "\n")) and not cls._is_letter_or_mark(ch) and not cls._is_number(ch)
            start_w = pos + 1 if (is_pfx and pos + 1 < n and cls._is_letter_or_mark(text[pos + 1])) else pos
            if cls._is_letter_or_mark(text[start_w]):
                p = start_w
                p1 = p
                while p1 < n and cls._is_upper_ascii(text[p1]):
                    p1 += 1
                if p1 > p and not (p1 < n and cls._is_lower_ascii(text[p1])) and cls._is_lower_ascii(text[p1 - 1]):
                    p1 -= 1
                p1_lo = p1
                while p1_lo < n and cls._is_lower_ascii(text[p1_lo]):
                    p1_lo += 1
                m1 = p1_lo if p1_lo > p1 else 0
                if m1:
                    m1 += cls._match_contraction(text, m1, n)

                p2 = p
                while p2 < n and cls._is_upper_ascii(text[p2]):
                    p2 += 1
                m2 = 0
                if p2 > p:
                    while p2 < n and cls._is_lower_ascii(text[p2]):
                        p2 += 1
                    m2 = p2 + cls._match_contraction(text, p2, n)

                end = max(m1, m2)
                if end > start_w:
                    out.append(text[pos:end].encode("utf-8"))
                    pos = end
                    continue

            if cls._is_number(ch):
                end = pos + 1
                while end < n and end - pos < 3 and cls._is_number(text[end]):
                    end += 1
                out.append(text[pos:end].encode("utf-8"))
                pos = end
                continue

            p3 = pos + 1 if ch == " " else pos
            if (
                p3 < n
                and not cls._is_ws(text[p3])
                and not cls._is_letter_or_mark(text[p3])
                and not cls._is_number(text[p3])
            ):
                end = p3 + 1
                while (
                    end < n
                    and not cls._is_ws(text[end])
                    and not cls._is_letter_or_mark(text[end])
                    and not cls._is_number(text[end])
                ):
                    end += 1
                while end < n and text[end] in ("\r", "\n", "/"):
                    end += 1
                out.append(text[pos:end].encode("utf-8"))
                pos = end
                continue

            if cls._is_ws(ch):
                end = pos
                last_nl = 0
                while end < n and cls._is_ws(text[end]):
                    if text[end] in ("\r", "\n"):
                        last_nl = end + 1
                    end += 1
                if last_nl > 0:
                    out.append(text[pos:last_nl].encode("utf-8"))
                    pos = last_nl
                elif end - pos > 1 and end < n:
                    out.append(text[pos : end - 1].encode("utf-8"))
                    pos = end - 1
                else:
                    out.append(text[pos:end].encode("utf-8"))
                    pos = end
                continue

            out.append(text[pos : pos + 1].encode("utf-8"))
            pos += 1
        return out

    def bpe_word(self, word_bytes):
        cached = self._bpe_cache.get(word_bytes)
        if cached is not None:
            return cached
        enc = b"".join(self.b2u[b] for b in word_bytes)
        tid = self.tok2id.get(enc)
        if tid is not None:
            res = (tid,)
            if len(self._bpe_cache) < 65536:
                self._bpe_cache[word_bytes] = res
            return res
        chars = [self.b2u[b] for b in word_bytes]
        syms = [[ch, i - 1, i + 1 if i + 1 < len(chars) else -1] for i, ch in enumerate(chars)]
        q = []

        def add_bigram(l, r):
            if l == -1 or r == -1:
                return
            rk = self.ranks.get((syms[l][0], syms[r][0]))
            if rk is not None:
                heapq.heappush(q, (rk, l, r, len(syms[l][0]) + len(syms[r][0])))

        for i in range(1, len(syms)):
            add_bigram(i - 1, i)
        while q:
            _rk, l, r, sz = heapq.heappop(q)
            L, R = syms[l], syms[r]
            if not L[0] or not R[0] or len(L[0]) + len(R[0]) != sz:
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
            if s[0]:
                t = self.tok2id.get(s[0])
                if t is not None:
                    out.append(t)
        res = tuple(out)
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[word_bytes] = res
        return res

    def encode(self, text, parse_special=True):
        raw = text.encode("utf-8") if isinstance(text, str) else text
        frags = [("t", 0, len(raw))]
        if parse_special:
            for sid, st in self.special_bytes:
                if st not in raw:
                    continue
                nf = []
                for fr in frags:
                    if fr[0] != "t":
                        nf.append(fr)
                        continue
                    off, ln = fr[1], fr[2]
                    end = off + ln
                    while off < end:
                        mt = raw.find(st, off, end)
                        if mt < 0:
                            nf.append(("t", off, end - off))
                            break
                        if mt > off:
                            nf.append(("t", off, mt - off))
                        nf.append(("s", sid))
                        off = mt + len(st)
                frags = nf
        out = []
        for fr in frags:
            if fr[0] == "s":
                out.append(fr[1])
            else:
                chunk = raw[fr[1] : fr[1] + fr[2]].decode("utf-8", errors="replace")
                for w in self.split_gpt4o(chunk):
                    out.extend(self.bpe_word(w))
        return out

    def decode(self, ids, skip_special=True):
        tbl = self.piece if skip_special else self.raw_piece
        return b"".join(tbl[i] for i in ids if 0 <= i < len(tbl))


def _esc(val):
    return str(val).replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def _content_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return _esc(c)
    if isinstance(c, list):
        parts = []
        for it in c:
            if isinstance(it, str):
                parts.append(_esc(it))
            elif isinstance(it, dict) and it.get("type") in ("text", "input_text", "output_text"):
                parts.append(_esc(it.get("text") or ""))
        return "".join(parts)
    return _esc(json.dumps(c))


def render_muse_chat(messages, reasoning_effort="xhigh", bad_req_cls=ValueError):
    if not isinstance(messages, list) or not messages:
        raise bad_req_cls("messages must be a non-empty list")
    eff = reasoning_effort if reasoning_effort in EFFORT_MAP else "xhigh"
    instructions = []
    rest = []
    for m in messages:
        if not isinstance(m, dict):
            raise bad_req_cls("each message must be an object")
        role = m.get("role")
        if role == "system" and not rest:
            instructions.append(_content_text(m.get("content")))
        else:
            rest.append(m)

    sys_parts = [
        "You are an open source large language model trained by Meta Superintelligence Labs",
        "Knowledge cutoff: 2026-02-28.",
        f"Current date: {time.strftime('%Y-%m-%d')}.",
    ]
    inst_str = "\n\n".join(p for p in instructions if p)
    if inst_str:
        sys_parts.append(inst_str)
    if "reasoning strength:" not in inst_str.lower():
        sys_parts.append(f"Reasoning strength: {EFFORT_MAP[eff]}.")
    sys_parts.append(
        "Use the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n'
        '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n'
        '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n'
        '# Valid recipients: "self", "commentary", "user".'
    )
    out = ["<|start|>system<|message|>" + "\n\n".join(sys_parts) + "<|eot|>"]

    for m in rest:
        role = m.get("role")
        if role in ("system", "developer"):
            out.append(f"<|start|>{role}<|message|>{_content_text(m.get('content'))}<|eot|>")
        elif role == "user":
            out.append(f"<|start|>user<|message|>{_content_text(m.get('content'))}<|eot|>")
        elif role == "assistant":
            r = m.get("reasoning_content") or m.get("reasoning")
            if r:
                out.append(f"<|start|>assistant to=self<|message|>{_esc(r)}<|eom|>")
            body = _content_text(m.get("content"))
            if body or not r:
                out.append(f"<|start|>assistant to=user<|message|>{body}<|eot|>")
        elif role == "tool":
            name = _esc(m.get("name") or m.get("tool_call_id") or "tool")
            out.append(f"<|start|>{name} to=assistant<|message|>{_content_text(m.get('content'))}<|eom|>")
        else:
            raise bad_req_cls(f"unsupported role {role!r}")

    out.append("<|start|>assistant")
    return "".join(out)


class AtemStreamParser:
    """Splits Muse Glimmer token stream into (reasoning_delta, content_delta) chunks."""

    def __init__(self, tok: MuseTokenizer):
        self.tok = tok
        self.mode = "header"
        self.hdr_buf = bytearray()
        self.utf8_buf = bytearray()

    def _flush_utf8(self):
        if not self.utf8_buf:
            return ""
        n = len(self.utf8_buf)
        for cut in range(n, max(n - 4, 0), -1):
            try:
                s = bytes(self.utf8_buf[:cut]).decode("utf-8")
                del self.utf8_buf[:cut]
                return s
            except UnicodeDecodeError:
                continue
        if n >= 4:
            # Invalid UTF-8 byte sequence: replace leading invalid prefix so streaming never freezes.
            s = bytes(self.utf8_buf[:-3]).decode("utf-8", errors="replace")
            del self.utf8_buf[:-3]
            return s
        return ""

    def feed(self, tid):
        if tid == self.tok.id_start:
            rem = bytes(self.utf8_buf).decode("utf-8", errors="replace") if self.utf8_buf else ""
            self.utf8_buf.clear()
            prev = self.mode
            self.mode = "header"
            self.hdr_buf.clear()
            if rem:
                return (rem, "") if prev == "self" else ("", rem)
            return "", ""
        if tid == self.tok.id_eom:
            rem = bytes(self.utf8_buf).decode("utf-8", errors="replace") if self.utf8_buf else ""
            self.utf8_buf.clear()
            prev = self.mode
            self.mode = "header"
            self.hdr_buf.clear()
            return (rem, "") if prev == "self" else ("", rem)
        if tid == self.tok.id_msg:
            hdr = self.hdr_buf.decode("utf-8", errors="replace").strip()
            self.hdr_buf.clear()
            self.mode = "self" if "to=self" in hdr else "user"
            return "", ""

        b = self.tok.piece[tid] if 0 <= tid < len(self.tok.piece) else b""
        if not b:
            return "", ""
        if self.mode == "header":
            self.hdr_buf.extend(b)
            return "", ""
        self.utf8_buf.extend(b)
        txt = self._flush_utf8()
        if not txt:
            return "", ""
        return (txt, "") if self.mode == "self" else ("", txt)

    def finish(self):
        if not self.utf8_buf:
            return "", ""
        txt = bytes(self.utf8_buf).decode("utf-8", errors="replace")
        self.utf8_buf.clear()
        return (txt, "") if self.mode == "self" else ("", txt)
