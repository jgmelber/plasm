#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
OpenAI-compatible BPE + chat_template proxy for plasm-serve.

Fronts plasm-serve (default http://127.0.0.1:18080) with HuggingFace byte-level BPE
tokenization (`tokenizer.json`), special-token handling, Jinja2 chat template rendering
(`chat_template.jinja` or `tokenizer_config.json`), incremental UTF-8 streaming decode,
EOS stopping, and OpenAI `/v1/chat/completions` + `/v1/completions` compatibility.
"""

import argparse
import bisect
import codecs
import collections
import ctypes
import datetime
import functools
import heapq
import http.client
import itertools
import json
import os
import re
import socket
import threading
import time
import unicodedata
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import jinja2.ext
import jinja2.meta
import jinja2.nodes
from jinja2.compiler import CodeGenerator, optimizeconst
from jinja2.sandbox import ImmutableSandboxedEnvironment

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _json_loads(raw: bytes):
    if _orjson is not None:
        return _orjson.loads(raw)
    return json.loads(raw.decode("utf-8"))


def _json_dumps_bytes(obj) -> bytes:
    if _orjson is not None:
        return _orjson.dumps(obj)
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------------------------------------------
# Tool calls and reasoning (serving/tool_call.c through libplasm_tool_call.so, or the pure-Python port below).
# Generated tokens are parsed before control tokens are dropped: <think>..</think> -> reasoning_content,
# <tool_call>..</tool_call> -> tool_calls (Qwen4 XML <function=..><parameter=..> or a JSON {"name", "arguments"}
# object), the rest -> content. A tool call cut off by max_tokens is not reported (finish_reason "length").
# ---------------------------------------------------------------------------------------------------------------


class _ToolParserConfig(ctypes.Structure):
    _fields_ = [
        ("think", ctypes.c_int32),
        ("think_end", ctypes.c_int32),
        ("tool_call", ctypes.c_int32),
        ("tool_call_end", ctypes.c_int32),
        ("start_in_reasoning", ctypes.c_int),
        ("tools_enabled", ctypes.c_int),
        ("max_calls", ctypes.c_int),
        ("id_seed", ctypes.c_uint64),
    ]


def _load_tool_call_lib():
    if os.environ.get("PLASM_TOOL_CALL_PURE"):
        return None
    path = os.environ.get("PLASM_TOOL_CALL_LIB") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "libplasm_tool_call.so"
    )
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return None
    c_sz_p = ctypes.POINTER(ctypes.c_size_t)
    lib.plasm_tool_parser_new.restype = ctypes.c_void_p
    lib.plasm_tool_parser_new.argtypes = [ctypes.POINTER(_ToolParserConfig), ctypes.c_char_p, ctypes.c_size_t]
    lib.plasm_tool_parser_free.argtypes = [ctypes.c_void_p]
    lib.plasm_tool_parser_feed.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
    lib.plasm_tool_parser_finish.argtypes = [ctypes.c_void_p, ctypes.c_int]
    for fn in ("plasm_tool_parser_take_reasoning", "plasm_tool_parser_take_content"):
        getattr(lib, fn).restype = ctypes.c_void_p
        getattr(lib, fn).argtypes = [ctypes.c_void_p, c_sz_p]
    lib.plasm_tool_parser_num_calls.restype = ctypes.c_size_t
    lib.plasm_tool_parser_num_calls.argtypes = [ctypes.c_void_p]
    for fn in ("plasm_tool_parser_call_id", "plasm_tool_parser_call_name", "plasm_tool_parser_call_arguments"):
        getattr(lib, fn).restype = ctypes.c_char_p
        getattr(lib, fn).argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.plasm_tool_parser_finish_reason.restype = ctypes.c_char_p
    lib.plasm_tool_parser_finish_reason.argtypes = [ctypes.c_void_p]
    lib.plasm_tool_parser_truncated.restype = ctypes.c_int
    lib.plasm_tool_parser_truncated.argtypes = [ctypes.c_void_p]
    lib.plasm_tool_validate_request.restype = ctypes.c_int
    lib.plasm_tool_validate_request.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.plasm_tool_request_options.restype = ctypes.c_int
    lib.plasm_tool_request_options.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    return lib


_TC_LIB = _load_tool_call_lib()


class _CToolParser:
    """PlasmToolParser from libplasm_tool_call.so."""

    def __init__(self, ids, start_in_reasoning, tools_enabled, max_calls, tools):
        cfg = _ToolParserConfig(
            ids.get("think", -1),
            ids.get("think_end", -1),
            ids.get("tool_call", -1),
            ids.get("tool_call_end", -1),
            int(bool(start_in_reasoning)),
            int(bool(tools_enabled)),
            int(max_calls),
            int.from_bytes(os.urandom(8), "little"),
        )
        tj = json.dumps(tools).encode("utf-8") if tools else b""
        self._p = _TC_LIB.plasm_tool_parser_new(ctypes.byref(cfg), tj, len(tj))
        self._sent = 0

    def __del__(self):
        p = getattr(self, "_p", None)
        if p:
            _TC_LIB.plasm_tool_parser_free(p)
            self._p = None

    def feed(self, tid, piece):
        _TC_LIB.plasm_tool_parser_feed(self._p, tid, piece, len(piece))

    def finish(self, hit_length):
        _TC_LIB.plasm_tool_parser_finish(self._p, int(bool(hit_length)))

    def _take(self, fn):
        n = ctypes.c_size_t(0)
        ptr = fn(self._p, ctypes.byref(n))
        return ctypes.string_at(ptr, n.value).decode("utf-8") if n.value else ""

    def take(self):
        """(reasoning delta, content delta, new tool calls)"""
        r = self._take(_TC_LIB.plasm_tool_parser_take_reasoning)
        c = self._take(_TC_LIB.plasm_tool_parser_take_content)
        n = _TC_LIB.plasm_tool_parser_num_calls(self._p)
        new = [self._call(i) for i in range(self._sent, n)]
        self._sent = n
        return r, c, new

    def _call(self, i):
        return {
            "index": i,
            "id": _TC_LIB.plasm_tool_parser_call_id(self._p, i).decode("utf-8"),
            "type": "function",
            "function": {
                "name": _TC_LIB.plasm_tool_parser_call_name(self._p, i).decode("utf-8"),
                "arguments": _TC_LIB.plasm_tool_parser_call_arguments(self._p, i).decode("utf-8"),
            },
        }

    @property
    def finish_reason(self):
        return _TC_LIB.plasm_tool_parser_finish_reason(self._p).decode("ascii")

    @property
    def truncated(self):
        return bool(_TC_LIB.plasm_tool_parser_truncated(self._p))


class _RawNum(str):
    """A JSON number kept as its source text (no float64 round trip)."""


_MISSING = object()


class _Pairs(list):
    """A JSON object as its (key, value) pairs: key order and duplicates as written."""

    def get(self, key, default=None):
        for k, v in reversed(self):  # last duplicate wins, as in Python dicts and plasm_json_get
            if k == key:
                return v
        return default


def _reject_constant(name):
    raise ValueError("invalid JSON constant " + name)


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _fix_surrogates(v):
    """Lone \\uD800-\\uDFFF escapes become U+FFFD, as plasm_json_parse decodes them."""
    if type(v) is str:
        return _LONE_SURROGATE.sub("\ufffd", v)
    if isinstance(v, _Pairs):
        return _Pairs((_fix_surrogates(k), _fix_surrogates(x)) for k, x in v)
    if isinstance(v, list):
        return [_fix_surrogates(x) for x in v]
    return v


def _jloads(s):
    v = json.loads(s, parse_int=_RawNum, parse_float=_RawNum, parse_constant=_reject_constant, object_pairs_hook=_Pairs)
    if "\\u" in s:  # only escapes can produce a lone surrogate
        v = _fix_surrogates(v)
    return v


def _jdump(v):
    """Compact JSON (",", ":"), raw UTF-8, numbers verbatim: what plasm_json_write(style 0) writes."""
    if isinstance(v, _RawNum):
        return str(v)
    if isinstance(v, _Pairs):
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + _jdump(x) for k, x in v) + "}"
    if isinstance(v, list):
        return "[" + ",".join(_jdump(x) for x in v) + "]"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if v is None:
        return "null"
    return json.dumps(v, ensure_ascii=False)


def _name_valid(s):
    """plasm_tool_name_valid: non-empty, no control characters (NUL included), no '<' or '>'."""
    return isinstance(s, str) and bool(s) and not any(c < " " or c in "<>\x7f" for c in s)


def _skip_ws(b, i, end=None):
    end = len(b) if end is None else end
    while i < end and b[i] in _ASCII_WS:
        i += 1
    return i


_JSON_NUM_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_ASCII_WS = " \t\n\r\f\v"
_TY_BITS = {"string": 1, "integer": 2, "number": 4, "boolean": 8, "object": 16, "array": 32, "null": 64}


def _schema_types(s, depth=0):
    if not isinstance(s, dict) or depth > 4:
        return 0
    m = 0
    t = s.get("type")
    if isinstance(t, str):
        m |= _TY_BITS.get(t, 0)
    elif isinstance(t, list):
        for x in t:
            m |= _TY_BITS.get(x, 0) if isinstance(x, str) else 0
    for alt in ("anyOf", "oneOf", "allOf"):
        a = s.get(alt)
        if isinstance(a, list):
            for x in a:
                m |= _schema_types(x, depth + 1)
    if not m and isinstance(s.get("enum"), list):
        for v in s["enum"]:
            if isinstance(v, str):
                m |= 1
            elif v is None:
                m |= 64
            elif isinstance(v, bool):
                m |= 8
            elif isinstance(v, (int, float)):
                m |= 4
            elif isinstance(v, dict):
                m |= 16
            elif isinstance(v, list):
                m |= 32
    return m


def _tool_function(t):
    if not isinstance(t, dict):
        return None
    f = t.get("function")
    if isinstance(f, dict):
        return f
    if "name" in t and "type" not in t:
        return t
    return None


class _PySection:
    def __init__(self):
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.out = []
        self.ws = ""
        self.at_start = True

    def _chars(self, text):
        for ch in text:
            if self.at_start and ch in "\n\r":
                continue
            self.at_start = False
            if ch in " \t\n\r":
                self.ws += ch
                continue
            if self.ws:
                self.out.append(self.ws)
                self.ws = ""
            self.out.append(ch)

    def push(self, b):
        self._chars(self.dec.decode(b))

    def end(self, by_tag):
        self._chars(self.dec.decode(b"", final=True))
        if not by_tag and self.ws:
            self.out.append(self.ws)
        self.ws = ""
        self.at_start = True

    def take(self):
        s = "".join(self.out)
        self.out = []
        return s


class _PyToolParser:
    """Pure-Python port of PlasmToolParser (used when libplasm_tool_call.so is not built)."""

    def __init__(self, ids, start_in_reasoning, tools_enabled, max_calls, tools):
        self.ids = {k: ids.get(k, -1) for k in ("think", "think_end", "tool_call", "tool_call_end")}
        self.state = 1 if start_in_reasoning else 0  # 0 content, 1 reasoning, 2 tool call
        self.sec = [_PySection(), _PySection()]
        self.body = bytearray()
        self.tools_enabled = bool(tools_enabled)
        self.max_calls = int(max_calls)
        self.tools = tools if isinstance(tools, list) else []
        self.calls = []
        self._sent = 0
        self.truncated = False
        self.finished = False
        self.finish_reason = "stop"

    def _add_call(self, name, args):
        if self.max_calls > 0 and len(self.calls) >= self.max_calls:
            return
        alnum = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        cid = "call_" + "".join(alnum[b % 62] for b in os.urandom(24))
        self.calls.append({"id": cid, "name": name, "arguments": args})

    def _param_types(self, fn, key):
        for t in self.tools:
            f = _tool_function(t)
            if not f or f.get("name") != fn:
                continue
            params = f.get("parameters")
            props = params.get("properties") if isinstance(params, dict) else None
            if not isinstance(props, dict):
                return 0
            return _schema_types(props.get(key)) if key in props else 0
        return 0

    @staticmethod
    def _convert(v, types):
        t = v.strip(_ASCII_WS)
        if types & 6 and t and _JSON_NUM_RE.fullmatch(t):
            return t
        tl = t.lower() if t.isascii() else t
        if types & 8 and tl in ("true", "false"):
            return tl
        if types & 64 and tl in ("null", "none"):
            return "null"
        if types & (16 | 32):
            try:
                r = _jloads(t)
            except ValueError:
                r = None
            if (types & 16 and isinstance(r, _Pairs)) or (
                types & 32 and isinstance(r, list) and not isinstance(r, _Pairs)
            ):
                return _jdump(r)
        if types & 1:
            return json.dumps(v, ensure_ascii=False)
        if t:
            try:
                return _jdump(_jloads(t))
            except ValueError:
                pass
        return json.dumps(v, ensure_ascii=False)

    def _parse_xml(self, b):
        """The Qwen4 XML grammar only (see parse_xml in tool_call.c): [(name, arguments JSON)] or None."""
        out = []
        n = len(b)
        pos = _skip_ws(b, 0)
        if pos == n:
            return None
        while pos < n:
            if not b.startswith("<function=", pos):
                return None
            gt = b.find(">", pos + 10)
            if gt < 0:
                return None
            name = b[pos + 10 : gt].strip(_ASCII_WS)
            fe = b.find("</function>", gt + 1)
            if not _name_valid(name) or fe < 0 or b.find("<function=", gt + 1, fe) >= 0:
                return None
            args = []  # [key, json value]
            q = _skip_ws(b, gt + 1, fe)
            while q < fe:
                if not b.startswith("<parameter=", q, fe):
                    return None
                kg = b.find(">", q + 11, fe)
                if kg < 0:
                    return None
                key = b[q + 11 : kg].strip(_ASCII_WS)
                vs = kg + 1
                pe = b.find("</parameter>", vs, fe)
                if not key or "<" in key or "\n" in key or pe < 0 or b.find("<parameter=", vs, pe) >= 0:
                    return None
                val = b[vs:pe]
                val = val.removeprefix("\n")
                val = val.removesuffix("\n")
                jv = self._convert(val, self._param_types(name, key))
                for a in args:
                    if a[0] == key:
                        a[1] = jv
                        break
                else:
                    args.append([key, jv])
                q = _skip_ws(b, pe + 12, fe)
            out.append((name, "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + v for k, v in args) + "}"))
            pos = _skip_ws(b, fe + 11)
        return out

    @staticmethod
    def _json_call(o):
        if not isinstance(o, _Pairs):
            return None
        f = o.get("function")
        src = f if isinstance(f, _Pairs) else o
        name = src.get("name")
        if type(name) is not str or not _name_valid(name):  # a _RawNum is a str subclass: numbers are not names
            return None
        a = src.get("arguments", _MISSING)
        if a is _MISSING:
            a = src.get("parameters")
        if type(a) is str:
            try:
                a = _jloads(a)
            except ValueError:
                return None
        if a is None:
            return name, "{}"
        if isinstance(a, _Pairs):
            return name, _jdump(a)
        return None

    def _body_to_content(self, raw, closed):
        s = self.sec[0]
        s.push(b"<tool_call>")
        s.push(raw.encode("utf-8"))
        if closed:
            s.push(b"</tool_call>")

    def _finish_body(self, closed):
        raw = bytes(self.body).decode("utf-8", "replace")
        self.body = bytearray()
        t = raw.strip(_ASCII_WS)
        calls = None
        if t and t[0] in "{[":
            try:
                r = _jloads(t)
            except ValueError:
                r = None
            if isinstance(r, _Pairs):
                c = self._json_call(r)
                calls = [c] if c else None
            elif isinstance(r, list) and r:
                calls = [self._json_call(x) for x in r]
                if not all(calls):
                    calls = None
        elif t.startswith("<function="):
            calls = self._parse_xml(t)
        if calls:
            for name, args in calls:
                self._add_call(name, args)
        else:
            self._body_to_content(raw, closed)

    def feed(self, tid, piece):
        if self.finished:
            return
        ids = self.ids
        if tid == ids["think"] >= 0:
            if self.state == 0:
                self.sec[0].end(True)
                self.state = 1
                self.sec[1].at_start = True
            elif self.state == 2:
                self.body.extend(b"<think>")
            return
        if tid == ids["think_end"] >= 0:
            if self.state == 1:
                self.sec[1].end(True)
                self.state = 0
                self.sec[0].at_start = True
            elif self.state == 2:
                self.body.extend(b"</think>")
            return
        is_tc = tid == ids["tool_call"] >= 0
        is_tce = tid == ids["tool_call_end"] >= 0
        if not is_tc and not is_tce:
            if not piece:
                return
            if self.state == 2:
                self.body.extend(piece)
            else:
                self.sec[self.state].push(piece)
            return
        tag = b"<tool_call>" if is_tc else b"</tool_call>"
        # tools off, or inside reasoning: the markup stays text; only a call opened in content is executable
        if not self.tools_enabled or self.state == 1:
            self.sec[1 if self.state == 1 else 0].push(tag)
            return
        if is_tc:
            if self.state == 2:  # a second <tool_call> before </tool_call>: the first one never closed
                self._body_to_content(bytes(self.body).decode("utf-8", "replace"), False)
            else:
                self.sec[0].end(True)
            self.state = 2
            self.body = bytearray()
            return
        if self.state == 2:
            self._finish_body(True)
            self.state = 0
            self.sec[0].at_start = True
        else:  # a stray </tool_call> in content
            self.sec[0].push(tag)

    def finish(self, hit_length):
        if self.finished:
            return
        if self.state == 2:
            if hit_length:
                self.truncated = True
                self.body = bytearray()
            else:
                self._finish_body(False)
            self.state = 0
        self.sec[1].end(False)
        self.sec[0].end(False)
        self.finished = True
        if self.truncated or (hit_length and not self.calls):
            self.finish_reason = "length"
        elif self.calls:
            self.finish_reason = "tool_calls"
        else:
            self.finish_reason = "stop"

    def take(self):
        r = self.sec[1].take()
        c = self.sec[0].take()
        new = [
            {
                "index": i,
                "id": self.calls[i]["id"],
                "type": "function",
                "function": {"name": self.calls[i]["name"], "arguments": self.calls[i]["arguments"]},
            }
            for i in range(self._sent, len(self.calls))
        ]
        self._sent = len(self.calls)
        return r, c, new


def make_tool_parser(ids, start_in_reasoning, tools_enabled, max_calls=0, tools=None, pure=False):
    cls = _PyToolParser if (pure or _TC_LIB is None) else _CToolParser
    return cls(ids, start_in_reasoning, tools_enabled, max_calls, tools)


_EFFORTS = ("off", "low", "high", "xhigh")
TEMPLATE_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")


def _py_request_options(req):
    """Pure-Python plasm_tool_request_options: (error message or None, effort name, preserve_thinking)."""
    if not isinstance(req, dict):
        return "body must be a JSON object", None, None
    kw = req.get("chat_template_kwargs")
    if kw is not None and not isinstance(kw, dict):
        return "chat_template_kwargs must be an object", None, None
    for k in kw or {}:
        if k not in TEMPLATE_KWARGS:
            key = k.split("\0", 1)[0].encode("utf-8")[:64].decode("utf-8", "ignore")
            return (
                "chat_template_kwargs.%s is not supported; allowed keys: enable_thinking, reasoning_effort, "
                "preserve_thinking" % key,
                None,
                None,
            )
    tools = req.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            return "tools must be an array", None, None
        for t in tools:
            if not isinstance(t, dict):
                return "each tool must be an object", None, None
            ty = t.get("type")
            if ty is not None and ty != "function":
                return 'only tools of type "function" are supported', None, None
            f = _tool_function(t)
            if f is None:
                return 'each tool needs a "function" object', None, None
            name = f.get("name")
            if not isinstance(name, str) or not name:
                return 'each tool function needs a non-empty "name"', None, None
            if not _name_valid(name):
                return "tool function names must not contain control characters, '<' or '>'", None, None
            if f.get("parameters") is not None and not isinstance(f.get("parameters"), dict):
                return 'tool function "parameters" must be a JSON Schema object', None, None
            if f.get("strict") is True or t.get("strict") is True:
                return (
                    (
                        "strict: true tool schemas need constrained decoding, which this server does not support "
                        "yet; omit strict or set it to false"
                    ),
                    None,
                    None,
                )
    tc = req.get("tool_choice")
    if tc is not None:
        if isinstance(tc, str):
            if tc == "required":
                return (
                    (
                        'tool_choice "required" needs constrained decoding, which this server does not support yet; '
                        'use "auto" or "none"'
                    ),
                    None,
                    None,
                )
            if tc not in ("auto", "none"):
                return 'tool_choice must be "auto" or "none"', None, None
        elif isinstance(tc, dict):
            return (
                (
                    "a named tool_choice needs constrained decoding, which this server does not support yet; "
                    'use "auto" or "none"'
                ),
                None,
                None,
            )
        else:
            return 'tool_choice must be "auto" or "none"', None, None
    ptc = req.get("parallel_tool_calls")
    if ptc is not None and not isinstance(ptc, bool):
        return "parallel_tool_calls must be a boolean", None, None

    def pick(key):
        a = req.get(key)
        b = kw.get(key) if isinstance(kw, dict) else None
        if a is not None and b is not None and (type(a) is not type(b) or isinstance(a, (dict, list)) or a != b):
            return None, "%s and chat_template_kwargs.%s disagree" % (key, key)
        return (a if a is not None else b), None

    re_, err = pick("reasoning_effort")
    if err:
        return err, None, None
    et, err = pick("enable_thinking")
    if err:
        return err, None, None
    if et is not None and not isinstance(et, bool):
        return "enable_thinking must be a boolean", None, None
    eff = None
    if re_ is not None:
        if type(re_) is not str or (re_ != "none" and re_ not in _EFFORTS):
            return 'reasoning_effort must be one of "off", "low", "high", "xhigh"', None, None
        eff = "off" if re_ == "none" else re_
    if et is False:
        if eff not in (None, "off"):
            return "enable_thinking is false but reasoning_effort asks for reasoning", None, None
        eff = "off"
    elif et is True:
        if eff == "off":
            return 'enable_thinking is true but reasoning_effort is "off"', None, None
        if eff is None:
            eff = "high"
    pt, err = pick("preserve_thinking")
    if err:
        return err, None, None
    if pt is not None and not isinstance(pt, bool):
        return "preserve_thinking must be a boolean", None, None
    return None, eff or "high", pt is not False


def _py_validate_request(req):
    """Pure-Python plasm_tool_validate_request(check_effort = 1). Returns an error message or None."""
    return _py_request_options(req)[0]


def request_options(req):
    """(error message or None, reasoning effort, preserve_thinking) for a chat request, resolved once.

    The same rules as the native front (plasm_chat_resolve_options): effort "off", "low", "high" (default),
    "xhigh"; "none" means "off"; top level and chat_template_kwargs must agree; anything else is a 400."""
    if _TC_LIB is None or not isinstance(req, dict):
        return _py_request_options(req)
    try:
        raw = json.dumps(req, allow_nan=False).encode("utf-8")
    except ValueError:  # NaN / Infinity: not JSON for the C parser; the checks do not depend on them
        return _py_request_options(req)
    err = ctypes.create_string_buffer(512)
    eff = ctypes.c_int(0)
    pt = ctypes.c_int(1)
    rc = _TC_LIB.plasm_tool_request_options(raw, len(raw), ctypes.byref(eff), ctypes.byref(pt), err, len(err))
    if rc:
        return err.value.decode("utf-8", "replace"), None, None
    return None, _EFFORTS[eff.value], bool(pt.value)


def validate_tool_request(req):
    """None, or the 400 message for tools / tool_choice / strict / chat_template_kwargs / reasoning options."""
    return request_options(req)[0]


def _fast_lcp(a: str, b: str) -> int:
    """Return exact longest common prefix length of two strings."""
    n = min(len(a), len(b))
    step = 65536
    i = 0
    while i + step <= n and a[i : i + step] == b[i : i + step]:
        i += step
    lo, hi = i, min(n, i + step)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[i:mid] == b[i:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _is_clean_ascii_boundary(text: str, pos: int) -> bool:
    """True when pos sits at a safe ASCII boundary (avoids NFC, digit-group, or multi-space drift)."""
    if pos <= 0 or pos >= len(text):
        return False
    prev_ch = text[pos - 1]
    curr_ch = text[pos]
    if ord(prev_ch) >= 128 or ord(curr_ch) >= 128:
        return False
    if prev_ch.isdigit():
        return False
    return not (prev_ch.isspace() and curr_ch.isspace())


class _PrefixEntry:
    __slots__ = ("anchors_c", "anchors_t", "head_sig", "ids", "text")

    def __init__(self, text: str, ids: list[int], anchors_c: list[int], anchors_t: list[int]):
        self.text = text
        self.ids = ids
        self.anchors_c = anchors_c
        self.anchors_t = anchors_t
        self.head_sig = hash(text[:1024])


class IncrementalPrefixCache:
    """Thread-safe LRU prefix cache for exact incremental BPE tokenization.

    Reuses token IDs from a previously tokenized prompt sharing a long character
    prefix, tokenizing only a short overlap window plus the new suffix, and
    verifies exact token-ID and character-offset synchronization across
    VERIFY_K consecutive tokens strictly before the divergence margin.
    Falls back to full tokenization if verification fails.
    """

    VERIFY_K = 8
    SPARSE_STRIDE = 512
    DENSE_TAIL_TOKENS = 2048
    DENSE_STRIDE = 16
    MIN_CACHE_CHARS = 512
    WARMUP_CHARS = 128

    def __init__(self, max_added_len: int = 32, max_entries: int = 32, max_total_chars: int = 64_000_000):
        self.margin_chars = max(64, 2 * max_added_len)
        self.max_entries = max_entries
        self.max_total_chars = max_total_chars
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[int, _PrefixEntry] = collections.OrderedDict()
        self._next_id = 0
        self._total_chars = 0
        # Counters for observability / testing
        self.hits_exact = 0
        self.hits_incremental = 0
        self.misses = 0
        self.fallbacks = 0

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._total_chars = 0

    @classmethod
    def _sample_anchors(cls, n_tok: int, token_to_chars) -> tuple[list[int], list[int]]:
        if n_tok <= 0:
            return [], []
        dense_start = max(0, n_tok - cls.DENSE_TAIL_TOKENS)
        idxs = list(range(0, dense_start, cls.SPARSE_STRIDE))
        idxs.extend(range(dense_start, n_tok, cls.DENSE_STRIDE))
        ac: list[int] = []
        at: list[int] = []
        last_c = -1
        for ti in idxs:
            sp = token_to_chars(ti)
            if sp is not None and sp[0] > last_c:
                ac.append(sp[0])
                at.append(ti)
                last_c = sp[0]
        return ac, at

    @classmethod
    def _merge_anchors(
        cls,
        prev_ac: list[int],
        prev_at: list[int],
        a1_idx: int,
        tok1: int,
        c0: int,
        j_start: int,
        tail_n_tok: int,
        tail_token_to_chars,
        total_tok: int,
    ) -> tuple[list[int], list[int]]:
        """Keep prefix anchors before tok1 (thinning old dense ones) and append shifted tail anchors."""
        dense_start = max(0, total_tok - cls.DENSE_TAIL_TOKENS)
        ac: list[int] = []
        at: list[int] = []
        last_t = -cls.SPARSE_STRIDE
        for k in range(a1_idx):
            ti = prev_at[k]
            if ti < dense_start and ti - last_t < cls.SPARSE_STRIDE:
                continue
            ac.append(prev_ac[k])
            at.append(ti)
            last_t = ti

        # Add anchors from the spliced tail [j_start .. tail_n_tok)
        tail_dense_j = max(j_start, total_tok - cls.DENSE_TAIL_TOKENS - (tok1 - j_start))
        idxs = list(range(j_start, min(tail_n_tok, tail_dense_j), cls.SPARSE_STRIDE))
        idxs.extend(range(min(tail_n_tok, tail_dense_j), tail_n_tok, cls.DENSE_STRIDE))
        last_c = ac[-1] if ac else -1
        for tj in idxs:
            sp = tail_token_to_chars(tj)
            if sp is not None:
                cpos = c0 + sp[0]
                if cpos > last_c:
                    ac.append(cpos)
                    at.append(tok1 + (tj - j_start))
                    last_c = cpos
        return ac, at

    def _put(self, entry: _PrefixEntry):
        if len(entry.text) < self.MIN_CACHE_CHARS or len(entry.text) > self.max_total_chars:
            return
        with self._lock:
            self._next_id += 1
            self._entries[self._next_id] = entry
            self._total_chars += len(entry.text)
            while len(self._entries) > self.max_entries or self._total_chars > self.max_total_chars:
                _, evicted = self._entries.popitem(last=False)
                self._total_chars -= len(evicted.text)

    def encode(self, text: str, encode_full_fn) -> list[int]:
        """Return exact token IDs for text, using verified prefix reuse when possible.

        encode_full_fn(s) must return (ids, token_to_chars_fn, char_to_token_fn).
        """
        if len(text) < self.MIN_CACHE_CHARS:
            ids, _, _ = encode_full_fn(text)
            return ids

        head_sig = hash(text[:1024])
        # Snapshot candidate entries matching head_sig (MRU first) under lock
        with self._lock:
            candidates = [e for e in reversed(self._entries.values()) if e.head_sig == head_sig][:8]

        best_entry: _PrefixEntry | None = None
        best_lcp = 0
        for entry in candidates:
            lcp = _fast_lcp(entry.text, text)
            if lcp == len(entry.text) == len(text):
                with self._lock:
                    self.hits_exact += 1
                return list(entry.ids)
            if lcp > best_lcp:
                best_lcp = lcp
                best_entry = entry

        if best_entry is not None and best_lcp >= self.MIN_CACHE_CHARS and best_entry.anchors_c:
            safe_end = best_lcp - self.margin_chars
            # Pick a clean splice anchor (c1, tok1) strictly inside safe_end - 64
            max_c1 = safe_end - 64
            a1_pos = bisect.bisect_right(best_entry.anchors_c, max_c1) - 1
            chosen_a1 = -1
            while a1_pos >= 1:
                c1 = best_entry.anchors_c[a1_pos]
                tok1 = best_entry.anchors_t[a1_pos]
                if tok1 + self.VERIFY_K <= len(best_entry.ids) and _is_clean_ascii_boundary(text, c1):
                    chosen_a1 = a1_pos
                    break
                a1_pos -= 1

            if chosen_a1 >= 1:
                c1 = best_entry.anchors_c[chosen_a1]
                tok1 = best_entry.anchors_t[chosen_a1]
                # Pick warm-up anchor (c0, tok0) at least WARMUP_CHARS before c1
                a0_pos = bisect.bisect_right(best_entry.anchors_c, c1 - self.WARMUP_CHARS) - 1
                if a0_pos >= 0:
                    c0 = best_entry.anchors_c[a0_pos]
                    # Only take incremental path when tail is meaningfully shorter than full text
                    if c0 > 0 and (len(text) - c0) < int(0.75 * len(text)):
                        tail_ids, tail_t2c, tail_c2t = encode_full_fn(text[c0:])
                        rel_c1 = c1 - c0
                        j = tail_c2t(rel_c1)
                        if j is not None and j + self.VERIFY_K <= len(tail_ids):
                            sp_j = tail_t2c(j)
                            sp_end = tail_t2c(j + self.VERIFY_K - 1)
                            if (
                                sp_j is not None
                                and sp_end is not None
                                and sp_j[0] == rel_c1
                                and c0 + sp_end[1] <= safe_end
                                and tail_ids[j : j + self.VERIFY_K] == best_entry.ids[tok1 : tok1 + self.VERIFY_K]
                            ):
                                ids = best_entry.ids[:tok1] + tail_ids[j:]
                                ac, at = self._merge_anchors(
                                    best_entry.anchors_c,
                                    best_entry.anchors_t,
                                    chosen_a1,
                                    tok1,
                                    c0,
                                    j,
                                    len(tail_ids),
                                    tail_t2c,
                                    len(ids),
                                )
                                self._put(_PrefixEntry(text, ids, ac, at))
                                with self._lock:
                                    self.hits_incremental += 1
                                return list(ids)
                        with self._lock:
                            self.fallbacks += 1

        # Full tokenization fallback / cold miss
        ids, t2c, _ = encode_full_fn(text)
        ac, at = self._sample_anchors(len(ids), t2c)
        self._put(_PrefixEntry(text, ids, ac, at))
        with self._lock:
            self.misses += 1
        return list(ids)


def _hf_tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _load_json_opt(path: str):
    """a model directory's JSON metadata file ({} when absent); ValueError when it is not a JSON object"""
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError, RecursionError) as e:
        raise ValueError("incompatible tokenizer: unreadable %s (%s)" % (os.path.basename(path), e)) from None
    if not isinstance(obj, dict):
        raise ValueError("incompatible tokenizer: its %s is not a JSON object" % os.path.basename(path))  # noqa: TRY004
    return obj


def _extract_tok_str(val):
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return val.get("content")
    return None


# ---------------------------------------------------------------------------------------------------------------
# Trusted template text vs untrusted request text (anti-injection). The chat template prints request strings
# (message content, reasoning, tool definitions, tool call names, argument keys and values) next to its own
# markup, and string concatenation erases the boundary between them: two content parts "<|im_" + "end|>", an
# argument key "<|im_end|" before the template's ">", or a value the template transforms ("THINK" | lower inside
# "<" and ">") spell a control token that no request string holds. So the template is compiled with a code
# generator that tracks provenance instead of touching the request: the template's own text, its string constants
# and the tokenizer's bos / eos tokens are _Trusted strings that carry the character spans they own, and +, ~,
# output, macro / block / {% set %} buffers and strip / trim keep those spans. Anything else - every request value,
# every filter or method result (lower, split, replace, slicing, format, tojson, ...) - is plain text with no
# span, whatever it spells (join keeps the spans of its items and separator). Request objects reach the template
# unmodified (lookups, defaults, membership and equality are exactly the template's). After rendering, a control
# literal is a control id only when all of its characters are trusted; every other character is encoded as plain
# text, with no added-token matching, and checked at the id level: no protected id (added tokens, BOS, EOS, the
# reasoning and tool-call tokens, mergeable or not) ever stands for plain text, whatever the normalizer or the
# merges make of it (see BPETokenizer._init_controls and CheckpointTokenizer._encode_checked).
# ---------------------------------------------------------------------------------------------------------------

_ROLES = ("system", "developer", "user", "assistant", "tool")


# A _Trusted string's spans are a persistent tree, never copied when the string is: a leaf ("L", spans), a pinned
# token ("P", id, length: a BOS / EOS string derived from a token id, wholly trusted, that id where it is printed
# whole), a concatenation ("C", ((offset, length, node), ...)) of the trusted pieces of a join, or a window
# ("S", node, a, b) of one node (strip / trim). Concatenation and strip are O(pieces) whatever the spans beneath
# them, so a template that accumulates text in a loop ({% set ns.s = ns.s ~ key ~ ',' %}) stays linear; the spans
# are flattened once, when the rendered prompt is encoded (or when a filter needs them).


def _flatten_spans(node, n, pins=None):
    """The sorted, disjoint (start, end) spans of a span tree over a string of length n (adjacent spans merge),
    and, into pins, the (start, end, id) of every pinned token printed whole. Iterative, and a subtree outside the
    window being read is never entered."""
    out = []
    stack = [(node, 0, 0, n)]  # node, absolute position of its 0, window [lo, hi) in its coordinates
    while stack:
        nd, sh, lo, hi = stack.pop()
        kind = nd[0]
        if kind in "LP":
            if kind == "P" and pins is not None and lo == 0 and hi >= nd[2]:
                pins.append((sh, sh + nd[2], nd[1]))
            for x, y in nd[1] if kind == "L" else ((0, nd[2]),):
                x, y = max(x, lo), min(y, hi)
                if x < y:
                    if out and out[-1][1] == x + sh:
                        out[-1] = (out[-1][0], y + sh)
                    else:
                        out.append((x + sh, y + sh))
        elif kind == "C":
            for off, ln, ch in reversed(nd[1]):
                x, y = max(lo - off, 0), min(hi - off, ln)
                if x < y:
                    stack.append((ch, sh + off, x, y))
        else:  # "S": the window [a, b) of a node, shifted to 0
            _, ch, a, b = nd
            x, y = lo + a, min(hi + a, b)
            if x < y:
                stack.append((ch, sh - a, x, y))
    return tuple(out)


# char::is_whitespace (Unicode White_Space): what tokenizers' lstrip / rstrip consume next to an added token
_RUST_WS = "\t\n\x0b\x0c\r \x85\xa0\u1680" + "".join(map(chr, range(0x2000, 0x200B))) + "\u2028\u2029\u202f\u205f\u3000"
_OTHER_ALPHA_SO = ((0x24B6, 0x24E9), (0x1F130, 0x1F149), (0x1F150, 0x1F169), (0x1F170, 0x1F189))


def _word_char(c):
    """a regex \\w character (Alphabetic, marks, decimal digits, connector punctuation, joiners): what a
    single_word added token must not touch"""
    cat = unicodedata.category(c)
    if cat[0] in "LM" or cat in ("Nd", "Nl", "Pc") or c in "\u200c\u200d":
        return True
    o = ord(c)
    return cat == "So" and any(a <= o <= b for a, b in _OTHER_ALPHA_SO)


def _touches(left, right):
    """a single_word added token with these neighbouring characters ("" for none) touches a word character"""
    return bool(left) and _word_char(left) or bool(right) and _word_char(right)


class _Words:
    """An Aho-Corasick automaton over a set of words: which of them a text contains, and whether the text runs into
    one. Linear in the total length of the words, and of each text scanned."""

    def __init__(self, words):
        goto, fail, depth, short = [{}], [0], [0], [0]  # short: the shortest word ending at a state (0: none)
        for w in words:
            s = 0
            for c in w:
                t = goto[s].get(c)
                if t is None:
                    t = goto[s][c] = len(goto)
                    goto.append({})
                    fail.append(0)
                    depth.append(depth[s] + 1)
                    short.append(0)
                s = t
            short[s] = len(w)
        queue = collections.deque(goto[0].values())
        while queue:  # breadth first: a state's failure state (shallower) is final before it
            s = queue.popleft()
            for c, t in goto[s].items():
                f = fail[s]
                while f and c not in goto[f]:
                    f = fail[f]
                f = fail[t] = goto[f].get(c, 0)
                if short[f] and not 0 < short[t] < short[f]:
                    short[t] = short[f]
                queue.append(t)
        self._goto, self._fail, self._depth, self._short = goto, fail, depth, short

    def _states(self, text):
        goto, fail, s = self._goto, self._fail, 0
        for c in text:
            while s and c not in goto[s]:
                s = fail[s]
            s = goto[s].get(c, 0)
            yield s

    def occurs(self, text, proper=False):
        """whether a word occurs in text (proper: a word other than text itself)"""
        n, short = len(text), self._short
        return any(short[s] and (not proper or i < n or short[s] < n) for i, s in enumerate(self._states(text), 1))

    def runs_into(self, text):
        """whether a non-empty proper suffix of text is a prefix of a word"""
        s = 0
        for s in self._states(text):
            pass
        if self._depth[s] == len(text):
            s = self._fail[s]
        return self._depth[s] > 0


def _identity(s):
    return s


@functools.cache
def _norm_fn(forms):
    """the function applying these Unicode normalization forms in order"""
    if not forms:
        return _identity
    if len(forms) == 1:
        return functools.partial(unicodedata.normalize, forms[0])
    return lambda s: functools.reduce(lambda t, f: unicodedata.normalize(f, t), forms, s)


def _norm_forms(nz):
    """the Unicode normalization forms a tokenizer.json normalizer applies, in order (a Sequence's included);
    None when it does anything else"""
    if nz is None:
        return ()
    kind = nz.get("type") if isinstance(nz, dict) else None
    if kind == "Sequence":
        forms = [_norm_forms(n) for n in nz.get("normalizers") or ()]
        return None if None in forms else tuple(f for fs in forms for f in fs)
    return (kind,) if kind in ("NFC", "NFD", "NFKC", "NFKD") else None


def _literal_re(lits):
    """the regex matching any of lits, longest first (None: no literal)"""
    srt = sorted(lits, key=len, reverse=True)
    return re.compile("|".join(map(re.escape, srt))) if srt else None


def _clip(spans, si, x, y):
    """(the parts of the sorted, disjoint spans[si:] inside [x, y), the index of the first span not before x):
    called with ascending, disjoint windows, every span is visited O(1) times"""
    while si < len(spans) and spans[si][1] <= x:
        si += 1
    out, k = [], si
    while k < len(spans) and spans[k][0] < y:
        out.append((max(spans[k][0], x), min(spans[k][1], y)))
        k += 1
    return out, si


# ---------------------------------------------------------------------------------------------------------------
# Unicode support for reproducing a tokenizer.json exactly: its regexes (Oniguruma syntax: \p{..} classes, \s as
# White_Space) as Python regexes, and Unicode normalization with provenance. A normalizer may combine characters
# across a trust boundary (NFC makes template "e" + request U+0301 one "é"), so normalized text is mapped back to
# its source in units: a run of characters normalization may combine starts at a stable boundary (a starter that
# nothing before it can combine with) and is one unit when normalization changes it; every other character is a
# unit of its own. A token is from trusted characters only when its units are.
# ---------------------------------------------------------------------------------------------------------------

_WS_CLASS = "".join("\\u%04x" % ord(c) for c in _RUST_WS)
_CATS = {"Letter": "L", "Mark": "M", "Number": "N", "Punctuation": "P", "Symbol": "S", "Separator": "Z", "Other": "C"}


@functools.cache
def _category_runs():
    """{general category: [(first, last) code point]}, Python's Unicode database"""
    runs, cat, start = {}, None, 0
    for cp in range(0x110000):
        c = unicodedata.category(chr(cp))
        if c != cat:
            if cat is not None:
                runs.setdefault(cat, []).append((start, cp - 1))
            cat, start = c, cp
    runs.setdefault(cat, []).append((start, 0x10FFFF))
    return runs


@functools.cache
def _category_class(name):
    """the body of a regex character class matching \\p{name} (a general category, one or two letters)"""
    name = _CATS.get(name, name)
    runs = sorted(r for c, rs in _category_runs().items() if c == name or (len(name) == 1 and c[0] == name) for r in rs)
    if not runs:
        raise ValueError("unsupported Unicode property %r" % name)
    return "".join("\\U%08x" % a if a == b else "\\U%08x-\\U%08x" % (a, b) for a, b in runs)


def _onig_regex(pat):
    """an Oniguruma pattern (tokenizers' Split / ByteLevel regex) as an equivalent Python regex; ValueError for a
    construct whose meaning could differ"""
    out, i, n, in_class = [], 0, len(pat), False
    while i < n:
        c = pat[i]
        if c == "\\" and i + 1 < n:
            e = pat[i + 1]
            if e in "pP":
                if pat[i + 2 : i + 3] == "{":
                    j = pat.find("}", i + 3)
                    if j < 0:
                        raise ValueError("unterminated \\p{} in %r" % pat)
                    name, i = pat[i + 3 : j], j + 1
                else:
                    name, i = pat[i + 2 : i + 3], i + 3
                neg = (e == "P") != name.startswith("^")
                body = _category_class(name.lstrip("^"))
            elif e in "sS":
                neg, body, i = e == "S", _WS_CLASS, i + 2
            elif e.isalnum() and not (e in "nrtfv" or _hex_escape(e, pat[i + 2 : i + 6])):
                raise ValueError("unsupported regex escape \\%s" % e)
            else:
                out.append(pat[i : i + 2])
                i += 2
                continue
            if in_class:
                if neg:
                    raise ValueError("unsupported negated class inside a class in %r" % pat)
                out.append(body)
            else:
                out.append("[%s%s]" % ("^" if neg else "", body))
            continue
        if in_class:
            if c == "[" or pat.startswith(("&&", "--", "~~", "||"), i):
                raise ValueError("unsupported character class syntax in %r" % pat)
            in_class = c != "]"
        elif c == "[":
            in_class = True
            j = i + 1 + (pat[i + 1 : i + 2] == "^")
            if pat[j : j + 1] == "]":
                raise ValueError("unsupported character class syntax in %r" % pat)
            out.append(pat[i:j])
            i = j
            continue
        elif c in "^$" or pat.startswith("(?<", i) and pat[i + 3 : i + 4] not in ("=", "!"):
            raise ValueError("unsupported regex construct in %r" % pat)
        out.append(c)
        i += 1
    if in_class:
        raise ValueError("unterminated character class in %r" % pat)
    try:
        return re.compile("".join(out))
    except re.error as e:
        raise ValueError("unsupported regex %r: %s" % (pat, e)) from None


def _hex_escape(e, rest):
    """\\xHH or \\uHHHH: the same character in both syntaxes"""
    k = {"x": 2, "u": 4}.get(e)
    return k is not None and re.fullmatch("[0-9a-fA-F]{%d}" % k, rest[:k]) is not None


# GPT-2's pre-tokenizer regex (tokenizers' ByteLevel with use_regex)
_GPT2_RE = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"


@functools.cache
def _comp_seconds():
    """the characters a canonical composition can join to the character before them (Hangul V / T jamo too)"""
    out = {chr(c) for c in (*range(0x1161, 0x1176), *range(0x11A8, 0x11C3))}
    for cp in range(0xC0, 0x2FA1E):  # every decomposition lies in this range
        d = unicodedata.decomposition(chr(cp)).split()
        if len(d) == 2 and not d[0].startswith("<"):
            out.add(chr(int(d[1], 16)))
    return frozenset(out)


@functools.lru_cache(maxsize=65536)
def _norm_stable(c):
    """no Unicode normalization (NFC, NFD, NFKC, NFKD) reaches back across a boundary before c: c (or its first
    character, decomposed) is a starter that cannot be combined with a character before it"""
    d = unicodedata.normalize("NFKD", c)
    return unicodedata.combining(d[0]) == 0 and d[0] not in _comp_seconds()


_NON_ASCII = re.compile(r"[^\x00-\x7f]+")
_BPE_CACHE_MAX = 256  # bytes: longer words are merged without caching


class _NormMap:
    """The normalized text (.n) of text[x:y] and its provenance: segments (source start, normalized start, source
    length, normalized length, identity) in order. In an identity segment every character is a unit; any other
    segment is one unit (characters normalization combined). forms: the tokenizer's Unicode normalization forms
    (None: an unknown normalizer, its text one unit unless normalization leaves it unchanged). Linear in the length
    of the text; characters outside ASCII are looked at one by one."""

    def __init__(self, norm, forms, text, x, y):
        s = text[x:y]
        n = norm(s)
        if n == s:
            self.n, self.segs = s, [(x, 0, y - x, y - x, True)]
        elif forms is None:
            self.n, self.segs = n, [(x, 0, y - x, len(n), False)]
        else:
            segs, parts, pos, npos = [], [], x, 0

            def emit(a, b, t):
                nonlocal npos
                ident = t == text[a:b]
                if ident and segs and segs[-1][4] and segs[-1][0] + segs[-1][2] == a:
                    s0 = segs[-1]
                    segs[-1] = (s0[0], s0[1], s0[2] + b - a, s0[3] + b - a, True)
                else:
                    segs.append((a, npos, b - a, len(t), ident))
                parts.append(t)
                npos += len(t)

            for m in _NON_ASCII.finditer(text, x, y):
                a, b = m.span()
                a0 = a - 1 if a > pos and not _norm_stable(text[a]) else a  # the starter before the run
                if pos < a0:
                    emit(pos, a0, text[pos:a0])
                i = a0
                while i < b:
                    j = i + 1
                    while j < b and not _norm_stable(text[j]):
                        j += 1
                    t = norm(text[i:j])
                    if j - i > 1 and t != text[i:j]:
                        # the starter apart when normalization leaves it apart (fullwidth ">" + a combining accent
                        # NFKC cannot compose: ">" + the accent), so markup ending in it is not one unit with it
                        h, r = norm(text[i]), norm(text[i + 1 : j])
                        if h + r == t:
                            emit(i, i + 1, h)
                            i, t = i + 1, r
                    emit(i, j, t)
                    i = j
                pos = b
            if pos < y:
                emit(pos, y, text[pos:y])
            self.n, self.segs = "".join(parts), segs
        self._nstarts = [sg[1] for sg in self.segs]
        self._sstarts = [sg[0] for sg in self.segs]

    def src(self, p):
        """the source position of normalized position p, or None when p is inside a unit"""
        if len(self.segs) == 1:
            k = 0
        else:
            k = bisect.bisect_right(self._nstarts, p) - 1
        s0, n0, sl, nl, ident = self.segs[k]
        if p == n0:
            return s0
        if p == n0 + nl:
            return s0 + sl
        return s0 + p - n0 if ident else None

    def span(self, c0, c1):
        """the source characters [a, b) of the units normalized characters [c0, c1) lie in ([a, a) when c0 == c1)"""
        ns = self._nstarts
        k = 0 if len(self.segs) == 1 else bisect.bisect_right(ns, c0) - 1
        s0, n0, sl, nl, ident = self.segs[k]
        a = s0 + min(c0 - n0, sl) if ident else (s0 + sl if c0 >= n0 + nl else s0)
        if c1 <= c0:
            return a, a
        k = 0 if len(self.segs) == 1 else bisect.bisect_right(ns, c1 - 1) - 1
        s0, n0, sl, nl, ident = self.segs[k]
        return a, s0 + c1 - n0 if ident else s0 + sl

    def norm_pos(self, a, up):
        """the normalized position of the unit boundary at or after (up) / before source position a"""
        k = 0 if len(self.segs) == 1 else bisect.bisect_right(self._sstarts, a) - 1
        s0, n0, sl, nl, ident = self.segs[k]
        if a >= s0 + sl:
            return n0 + nl
        if a == s0 or ident:
            return n0 + a - s0
        return n0 + nl if up else n0


def _whole(enc):
    """an Encoding of the whole text (never one truncated: the prompt would silently lose its last tokens)"""
    if getattr(enc, "overflowing", None):
        raise ValueError("the tokenizer truncated the prompt; its truncation settings are not supported")


class _Lit(str):
    """a control literal of a split prompt: its text and the control id it is (tid)"""

    def __new__(cls, s, tid):
        o = super().__new__(cls, s)
        o.tid = tid
        return o


class _Trusted(str):
    """Rendered template text with the character spans the template itself produced (see the span tree above)."""

    def __new__(cls, s, node=None):
        o = str.__new__(cls, s)
        o._t = ("L", ((0, len(o)),)) if node is None else node
        return o

    @property
    def spans(self):
        return self._flatten()[0]

    @property
    def pins(self):
        """the (start, end, id) of the pinned tokens printed whole, in order"""
        return self._flatten()[1]

    def _flatten(self):
        f = self.__dict__.get("_flat")
        if f is None:
            pins = []
            f = self._flat = (_flatten_spans(self._t, len(self), pins), tuple(sorted(pins)))
        return f

    def __add__(self, other):
        return _pjoin((self, other)) if isinstance(other, str) else NotImplemented

    def __radd__(self, other):  # str + _Trusted: Python tries the subclass's reflected method first
        return _pjoin((other, self)) if isinstance(other, str) else NotImplemented

    def _sub(self, a, b):
        if a == 0 and b == len(self):
            return self
        s = str.__getitem__(self, slice(a, b))
        return _Trusted(s, ("S", self._t, a, b)) if s else s

    def strip(self, chars=None):
        a = len(self) - len(str.lstrip(self, chars))
        return self._sub(a, max(a, len(str.rstrip(self, chars))))

    def lstrip(self, chars=None):
        return self._sub(len(self) - len(str.lstrip(self, chars)), len(self))

    def rstrip(self, chars=None):
        return self._sub(0, len(str.rstrip(self, chars)))


def _pjoin(seq):
    """ "".join keeping the trusted spans of _Trusted pieces: O(pieces), the pieces' span trees are shared."""
    parts, kids, n = [], [], 0
    for x in seq:
        if type(x) is _Trusted:
            kids.append((n, len(x), x._t))
        parts.append(x)
        n += len(x)
    s = "".join(parts)
    if not kids:
        return s
    if len(kids) == 1 and kids[0][0] == 0 and kids[0][1] == n:
        return _Trusted(s, kids[0][2])
    return _Trusted(s, ("C", tuple(kids)))


def _pout(v):
    """An expression's output: a _Trusted value keeps its spans, anything else is plain text (str(v), as Jinja)."""
    return v if type(v) is _Trusted else str(v)


@jinja2.pass_environment
def _pjoin_filter(environment, value, d="", attribute=None):
    """Jinja's join (autoescape off: str(d).join(map(str, value))) keeping the spans of trusted items and of a
    trusted separator: [bos_token, content, eos_token] | join('') keeps BOS and EOS markup, content stays text."""
    if attribute is not None:
        from jinja2.filters import make_attrgetter

        value = map(make_attrgetter(environment, attribute), value)
    sep = d if type(d) is _Trusted else str(d)
    out = []
    for i, x in enumerate(value):
        if i:
            out.append(sep)
        out.append(_pout(x))
    return _pjoin(out)


class _GenerationExtension(jinja2.ext.Extension):
    """{% generation %} ... {% endgeneration %} as Transformers' AssistantTracker parses it (a call block that
    renders its body unchanged), so whitespace control on the tags ({%- generation -%}) trims as it does there."""

    tags = frozenset({"generation"})

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_generation_support"), [], [], body).set_lineno(lineno)

    def _generation_support(self, caller):
        return caller()


_CONST_COLLECTIONS = (list, tuple, set, frozenset, dict)


def _const_has_str(v):
    if isinstance(v, str):
        return True
    if isinstance(v, dict):
        return any(_const_has_str(k) or _const_has_str(x) for k, x in v.items())
    return isinstance(v, _CONST_COLLECTIONS) and any(_const_has_str(x) for x in v)


def _trusted_const(v):
    """A compile-time constant (Jinja's optimizer folds ['<|im_start|>', '<|im_end|>'] into one) with its strings
    as _Trusted: only template source reaches a constant, request values never do."""
    if isinstance(v, str):
        return _Trusted(v) if v else v
    if isinstance(v, dict):
        return {_trusted_const(k): _trusted_const(x) for k, x in v.items()}
    if isinstance(v, _CONST_COLLECTIONS):
        return type(v)(_trusted_const(x) for x in v)
    return v


class _ProvenanceCodeGenerator(CodeGenerator):
    """Jinja's code generator with template text and string constants as _Trusted, provenance-keeping output and
    ~, and no other change (autoescape is off in both environments below)."""

    def visit_Const(self, node, frame):
        val = node.as_const(frame.eval_ctx)
        if isinstance(val, str):
            self.write(f"environment.trusted({val!r})")
        elif _const_has_str(val):  # a constant-folded collection: its strings are template literals too
            self.write("environment.trusted_const(")
            super().visit_Const(node, frame)
            self.write(")")
        else:
            super().visit_Const(node, frame)

    def visit_TemplateData(self, node, frame):
        self.write(f"environment.trusted({node.data!r})")

    def _output_const_repr(self, group):
        return f"environment.trusted({''.join(map(str, group))!r})"

    def _output_child_pre(self, node, frame, finalize):
        self.write("environment.out(")
        if finalize.src is not None:
            self.write(finalize.src)

    @optimizeconst
    def visit_Concat(self, node, frame):
        self.write("environment.concat(map(environment.out, (")
        for arg in node.nodes:
            self.visit(arg, frame)
            self.write(", ")
        self.write(")))")


class _ProvenanceMixin:
    code_generator_class = _ProvenanceCodeGenerator
    concat = staticmethod(_pjoin)  # template output and every macro / block / {% set %} buffer
    trusted = staticmethod(_Trusted)
    trusted_const = staticmethod(_trusted_const)
    out = staticmethod(_pout)


class _ProvenanceEnvironment(_ProvenanceMixin, jinja2.Environment):
    pass


class _ProvenanceSandbox(_ProvenanceMixin, ImmutableSandboxedEnvironment):
    def wrap_str_format(self, value):
        # The sandbox rebuilds a format result with type(the format string): a computed value, so plain text.
        f = super().wrap_str_format(value)
        return None if f is None else (lambda *a, **kw: str(f(*a, **kw)))


class _TemplateRaise(ValueError, jinja2.TemplateError):
    """What a chat template's raise_exception() raises. Transformers raises jinja2.TemplateError there; the proxy
    answers 400 on a ValueError from rendering, and render_chat's fallback catches what main's caught (a template
    that needs parsed tool-call arguments raises, and gets them). Both, so neither behaviour is lost."""


def _compile_chat_template(src, raise_exc, hf, hidden=None):
    """A chat template under provenance tracking. hf: Transformers' apply_chat_template environment (immutable
    sandbox, trim_blocks and lstrip_blocks); otherwise the proxy's historical BPE-path settings. A template reading
    a variable of hidden ({name: the only Transformers major version binding it}: special tokens one version binds
    and the other does not, see BPETokenizer._check_v5) is refused."""
    exts = [_GenerationExtension, "jinja2.ext.loopcontrols"]  # generation blocks: HF training-only markup
    if hf:
        env = _ProvenanceSandbox(trim_blocks=True, lstrip_blocks=True, extensions=exts)
    else:
        env = _ProvenanceEnvironment(trim_blocks=False, lstrip_blocks=False, extensions=exts)
    env.filters["join"] = _pjoin_filter
    env.globals["raise_exception"] = raise_exc
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now(datetime.timezone.utc).strftime(fmt)
    # tojson as Transformers' chat templates have it: raw UTF-8 and no HTML escaping of < > & '
    env.filters["tojson"] = _hf_tojson
    if hidden:  # (a global - namespace, range, raise_exception - is read as a variable too: kwargs shadow it)
        ast = env.parse(src)
        globs, env.globals = env.globals, {}
        try:
            used = sorted(jinja2.meta.find_undeclared_variables(ast) & set(hidden))
        finally:
            env.globals = globs
        if used:
            raise ValueError(
                "its chat template reads %s"
                % ", ".join("%s, which only Transformers %d binds" % (k, hidden[k]) for k in used)
            )
    return env.from_string(src)


def _trusted_token(s, tid=None):
    """a BOS / EOS string as the template sees it: template markup, pinned to tid when it is derived from that id"""
    if not (isinstance(s, str) and s):
        return s or ""
    return _Trusted(s) if tid is None else _Trusted(s, ("P", tid, len(s)))


def _normalize_messages(messages):
    """A copy of the messages with assistant tool call arguments as objects (both tokenizer paths).

    OpenAI-style clients send arguments as a JSON string; the Qwen4 template iterates a mapping. Integers keep
    their exact value (Python ints). Malformed arguments are a 400 (ValueError), never silently {}."""
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")  # noqa: TRY004 - a 400
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")  # noqa: TRY004 - a 400
        role = m.get("role")
        if type(role) is not str or role not in _ROLES:  # before rendering: a template may print it
            raise ValueError("unsupported role; supported roles are system, developer, user, assistant and tool")
        tcs = m.get("tool_calls")
        if tcs is not None:
            if not isinstance(tcs, list):
                raise ValueError("assistant tool_calls must be an array")
            norm = []
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    raise ValueError('each assistant tool call needs a "function" object')  # noqa: TRY004 - a 400
                if not _name_valid(fn.get("name")):
                    raise ValueError("each assistant tool call needs a function name without control characters")
                a = fn.get("arguments")
                if isinstance(a, str):  # a JSON text: it must hold an object ("null", "[]", "1" are a 400)
                    a = a.strip(_ASCII_WS)
                    if not a:
                        a = {}
                    else:
                        try:
                            a = json.loads(a, parse_constant=_reject_constant)
                        except (ValueError, RecursionError):
                            raise ValueError("tool call arguments must be a JSON object") from None
                        if not isinstance(a, dict):
                            raise ValueError("tool call arguments must be a JSON object")
                elif a is None:  # absent or JSON null: no arguments
                    a = {}
                if not isinstance(a, dict):
                    raise ValueError("tool call arguments must be a JSON object")  # noqa: TRY004 - a 400
                norm.append({**tc, "function": {**fn, "arguments": a}})
            m = {**m, "tool_calls": norm}
        out.append(m)
    return out


# Transformers' special-token attributes, in the order it registers them, and the tokenizer classes the BPE path
# knows: their __init__ defaults (a "...Fast" class shares its base name's; a token named nowhere else is the class
# default; a class that names pad_token takes no default from the serialized padding) and those whose __init__ makes
# a string BOS / EOS / UNK / PAD an AddedToken (normalized=False, special). TokenizersBackend is Transformers 5's
# generic tokenizer.json class (5.x aliases PreTrainedTokenizerFast to it): no defaults, tokenizer.json loaded as is.
_SPECIAL_KEYS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
_CLASS_DEFAULTS = {
    "PreTrainedTokenizer": {},
    "TokenizersBackend": {},
    "GPT2Tokenizer": {"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>"},
    "Qwen2Tokenizer": {"eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>"},
    # (Transformers 5 only - its save_pretrained names a Qwen3.5 checkpoint's class so - and 5.x registers every
    # named BOS / EOS / UNK / PAD string as such an AddedToken)
    "Qwen3_5Tokenizer": {"eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>"},
}
_WRAPS_SPECIALS = frozenset({"Qwen2Tokenizer", "Qwen3_5Tokenizer"})

# Transformers 5 builds these classes' normalizer and pre-tokenizer itself (normalizer, Split regex or None for
# GPT-2's ByteLevel regex), whatever tokenizer.json serializes - which Transformers 4 reads instead
_QWEN2_RE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_QWEN35_RE = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
    r"|\s+(?!\S)|\s+"
)
_V5_REBUILT = {
    "Qwen2Tokenizer": ({"type": "NFC"}, _QWEN2_RE),
    "Qwen3_5Tokenizer": ({"type": "NFC"}, _QWEN35_RE),
    "GPT2Tokenizer": (None, None),
}
# Transformers 5's tokenizer class by config.json model_type (5.27: the model types registered to those classes),
# and the model types whose registered class replaces the one tokenizer_config.json names
_V5_TYPE_CLASS = {
    **dict.fromkeys(
        (
            "audioflamingo3", "colqwen2", "cosmos3_omni", "dots3_note", "fun_asr_nano", "hunyuan_vl", "internvl",
            "lighton_ocr", "llava_onevision1_5", "moss_transcribe_diarize", "ovis2", "qianfan_ocr", "qwen2",
            "qwen2_5_omni", "qwen2_5_vl", "qwen2_audio", "qwen2_moe", "qwen2_vl", "qwen3", "qwen3_asr", "qwen3_moe",
            "qwen3_next", "qwen3_omni_moe", "qwen3_vl", "qwen3_vl_moe", "vibevoice",
        ),
        "Qwen2Tokenizer",
    ),
    **dict.fromkeys(
        (
            "qwen3_5", "qwen3_5_moe", "qwen3_5_moe_text", "qwen3_5_text", "qwen4", "qwen4_exp", "qwen4_moe",
            "qwen4_moe_text", "qwen4_text",
        ),
        "Qwen3_5Tokenizer",
    ),
    **dict.fromkeys(
        (
            "blip-2", "codegen", "dbrx", "emu3", "gpt2", "gpt_neo", "gptj", "hyperclovax_vision_v2", "instructblip",
            "instructblipvideo", "jais2", "opt", "phi", "starcoder2",
        ),
        "GPT2Tokenizer",
    ),
}  # fmt: skip
_V5_FIXED_TYPES = frozenset(
    {"qwen2", "qwen3_5", "qwen3_5_moe", "qwen3_5_moe_text", "qwen4_exp", "hyperclovax_vision_v2"}
)


def _v5_class(tcfg, mcfg):
    """the tokenizer class Transformers 5's AutoTokenizer loads (without "Fast"; None: none named), as it resolves
    it with trust_remote_code off: the one tokenizer_config.json (else config.json) names, unless config.json's
    model_type registers another class that it fixes (qwen3_5: Qwen3_5Tokenizer whatever is named) and
    tokenizer_config.json has no auto_map AutoTokenizer entry (with one, the named class is loaded as is); with none
    named, the model type's. (Where it may instead load the generic TokenizersBackend - a model type registered to
    it - the named class is given: its stricter checks cover both.)"""
    hub = tcfg.get("tokenizer_class") or mcfg.get("tokenizer_class")
    hub = hub.removesuffix("Fast") if isinstance(hub, str) else None
    mt = mcfg.get("model_type")
    reg = _V5_TYPE_CLASS.get(mt) if isinstance(mt, str) else None
    amap = tcfg.get("auto_map")
    amap = amap.get("AutoTokenizer") if isinstance(amap, dict) else amap
    if hub is None or amap is None and reg is not None and mt in _V5_FIXED_TYPES:
        return reg
    return hub


class _AT(collections.namedtuple("_AT", "content lstrip rstrip single_word normalized special")):
    """an AddedToken as Transformers and tokenizers compare one (every field) and print one (its content)"""

    __slots__ = ()

    def __str__(self):
        return self.content

    @classmethod
    def of(cls, d, special=None):
        """AddedToken(**d) (normalized defaults to not special), special set first when given"""
        if not (isinstance(d, dict) and isinstance(d.get("content"), str)):
            raise ValueError(  # noqa: TRY004
                "incompatible tokenizer for the BPE path: malformed added token %r; use --hf-tokenizer" % (d,)
            )
        sp = bool(d.get("special", False)) if special is None else special
        flags = (bool(d.get(k, False)) for k in ("lstrip", "rstrip", "single_word"))
        return cls(d["content"], *flags, bool(d.get("normalized", not sp)), sp)


def _convert_added(v):
    """Transformers' convert_added_tokens: {"__type": "AddedToken", ...} anywhere in a value is an AddedToken"""
    if isinstance(v, dict):
        if v.get("__type") == "AddedToken":
            return _AT.of({k: x for k, x in v.items() if k != "__type"})
        return {k: _convert_added(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)) and not isinstance(v, _AT):
        return [_convert_added(x) for x in v]
    return v


_VERSIONED_TOKENIZER = re.compile(r"tokenizer\.(.*)\.json")  # Transformers' versioned tokenizer file names


def _tokenizer_json(model_dir, tcfg):
    """tokenizer.json, which Transformers loads unless tokenizer_config.json selects another file - a tokenizer_file
    entry, or a versioned fast_tokenizer_files entry (chosen by the running Transformers' version; Transformers
    iterates any collection given, a mapping's keys too) - refused then, as is a fast_tokenizer_files that is not a
    list of file names (null included: Transformers fails to load it)"""
    files = tcfg.get("fast_tokenizer_files")
    versioned = "fast_tokenizer_files" in tcfg and (
        not isinstance(files, list) or any(not isinstance(f, str) or _VERSIONED_TOKENIZER.search(f) for f in files)
    )
    if "tokenizer_file" in tcfg or versioned:
        raise ValueError(
            "incompatible tokenizer for the BPE path: tokenizer_config.json selects the serialized tokenizer "
            "(tokenizer_file / versioned fast_tokenizer_files); use --hf-tokenizer"
        )
    with open(os.path.join(model_dir, "tokenizer.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("incompatible tokenizer: tokenizer.json is not a JSON object")  # noqa: TRY004
    _check_added_tokens(data, "tokenizer.json")
    return data


_ADDED_FLAGS = ("special", "single_word", "lstrip", "rstrip", "normalized")


def _check_added_tokens(data, fname):
    """ValueError unless a serialized tokenizer's added_tokens (absent, or a list) holds complete added tokens as
    tokenizers deserializes them: an unsigned 32-bit id, a string content and every flag a boolean (tokenizers,
    under either Transformers version, fails to load anything else)"""
    items = data.get("added_tokens", [])
    ok = isinstance(items, list) and all(
        isinstance(it, dict)
        and type(it.get("id")) is int
        and 0 <= it["id"] < 1 << 32
        and isinstance(it.get("content"), str)
        and all(type(it.get(k)) is bool for k in _ADDED_FLAGS)
        for it in items
    )
    if not ok:
        raise ValueError("incompatible tokenizer: malformed added_tokens in %s" % fname)


# tokenizer_config.json keys Transformers 5 reads a padding (and so a pad_token) from, which 4.x ignores
_V5_PADDING_KEYS = ("tokenizer_padding", "_json_padding")
_SMAP = "special_tokens_map.json"
_OLD_TRANSFORMERS = "this Transformers predates its class (TokenizersBackend, Qwen3_5Tokenizer): use Transformers 5"


def _smap_tokens(smap):
    """special_tokens_map.json's entries as Transformers reads them: a dictionary is an AddedToken made special (an
    extra_special_tokens list's items too)"""
    out = {}
    for k, v in smap.items():
        if isinstance(v, dict) and k not in ("extra_special_tokens", "model_specific_special_tokens"):
            v = _AT.of(v, True)
        elif k == "extra_special_tokens" and isinstance(v, list):
            v = [_AT.of(t, True) if isinstance(t, dict) else t for t in v]
        out[k] = v
    return out


def _token_strs(v, what):
    """the distinct contents of a special-token list (None: none); ValueError for anything else"""
    if v is None:
        return []
    if not (isinstance(v, list) and all(isinstance(t, (str, _AT)) for t in v)):
        raise ValueError("its %s (not a list of strings and AddedTokens)" % what)
    return list(dict.fromkeys(map(str, v)))


def _additional(tcfg, smap):
    """additional_special_tokens as Transformers 5 reads them (tcfg, smap as for _v5_sources): those of
    tokenizer_config.json become its extra_special_tokens unless those are set (then special_tokens_map.json's own
    extra_special_tokens replaces them unless it is a list, merged in); else those of special_tokens_map.json (or of
    tokenizer_config.json) do, where no extra_special_tokens is left set. ValueError (the reason) unless
    Transformers 4 reads the same tokens - tokenizer_config.json's, special_tokens_map.json's list merged after them
    (its items made special), any other value of it replacing them - so a layout one version reads and the other
    drops is refused."""
    key, ex = "additional_special_tokens", "extra_special_tokens"
    a4, s = tcfg.get(key), smap.get(key)
    if isinstance(s, list):  # (AddedToken dictionaries: Transformers 5 fails to load them, 4.x makes them special)
        s = [_AT.of(t, True) if isinstance(t, dict) else t for t in s]
        a4 = [*(a4 if isinstance(a4, list) else ()), *s]  # (merged: repeated contents count once)
    elif key in smap:
        a4 = s
    if key in tcfg and not tcfg.get(ex):
        a5 = tcfg[key] if ex not in smap or isinstance(smap[ex], list) else None
    else:
        left = not isinstance(smap[ex], dict) if ex in smap else ex in tcfg and not isinstance(tcfg[ex], dict)
        a5 = None if left else s if key in smap else tcfg.get(key)
    w4, w5 = _token_strs(a4, key), _token_strs(a5, key)
    if w4 != w5:
        odd = sorted(set(w4) ^ set(w5))
        raise ValueError(
            "its %s, which Transformers 4 and 5 read differently from tokenizer_config.json and %s (%s)"
            % (key, _SMAP, "%r in one only" % odd[0] if odd else "in another order")
        )
    return a5 or []


def _v5_sources(tcfg, smap):
    """Transformers 5's special tokens from every source it reads them from, file by file, before anything merges
    them: tokenizer_config.json (tcfg, AddedToken dictionaries converted) and special_tokens_map.json (smap, through
    _smap_tokens; {} when unread: beside an added_tokens_decoder). (named, extra): named {name: token}, every name
    5.x binds - each *_token entry, model_specific_special_tokens and a mapping-form extra_special_tokens - a
    template variable (bos_token / eos_token also the ids); extra its extra special tokens, the list-form
    extra_special_tokens and the additional_special_tokens it reads (_additional: refused where 4.x reads others).
    5.x registers each as AddedToken(content, special=True, normalized=False) (an AddedToken as given, made
    special) after loading. ValueError (the reason) for a value Transformers 5 refuses, a configured padding, a
    name bound to two tokens (which one 5.x keeps depends on where each is read, not on what Transformers 4
    reads), an extra_special_tokens in both files that differs (5.x merges them, 4.x reads one), or a list-form
    extra_special_tokens beside additional_special_tokens (5.x then ignores the latter, 4.x reads it)."""
    for key in _V5_PADDING_KEYS:
        if tcfg.get(key) is not None:
            raise ValueError("its %s (Transformers 5 registers its pad_token)" % key)
    if "model_specific_special_tokens" in smap:
        raise ValueError("its %s model_specific_special_tokens (Transformers 5 cannot load it)" % _SMAP)
    both = [src.get("extra_special_tokens") for src in (tcfg, smap)]
    if None not in both and both[0] != both[1]:
        raise ValueError("its extra_special_tokens in both tokenizer_config.json and %s" % _SMAP)
    named, extra = {}, []
    for src in (tcfg, smap):
        groups = [[(k, v) for k, v in src.items() if k.endswith("_token") and isinstance(v, (str, _AT))]]
        ms = src.get("model_specific_special_tokens")
        if ms is not None:
            if not isinstance(ms, dict):
                raise ValueError("its model_specific_special_tokens (not a mapping)")
            groups.append(ms.items())
        ex = src.get("extra_special_tokens")
        if isinstance(ex, dict):
            groups.append(ex.items())
        elif isinstance(ex, list):
            extra += ex
        elif ex is not None:
            raise ValueError("its extra_special_tokens (neither a list nor a mapping)")
        for k, v in (kv for g in groups for kv in g):
            if not isinstance(v, (str, _AT)):
                raise ValueError("its special token %r (not a string or an AddedToken)" % (v,))  # noqa: TRY004
            if str(named.setdefault(k, v)) != str(v):
                raise ValueError("its %s, bound to both %r and %r" % (k, str(named[k]), str(v)))
    for v in extra:
        if not isinstance(v, (str, _AT)):
            raise ValueError("its special token %r (not a string or an AddedToken)" % (v,))  # noqa: TRY004
    if extra and (tcfg.get("additional_special_tokens") or smap.get("additional_special_tokens")):
        raise ValueError("its list-form extra_special_tokens beside additional_special_tokens")
    return named, extra + _additional(tcfg, smap)


def _chat_templates(model_dir, tcfg):
    """The chat template Transformers loads: chat_template.jinja (default) and additional_chat_templates/*.jinja
    (named by file), which replace tokenizer_config.json's chat_template - a source, a {name: source} mapping or
    a list of {"name", "template"} (each name and source a string, else ValueError) - as one source when there is
    only a default, else {name: source}; None for none. Transformers keys the default file chat_template_file and
    each named one chat_template_<name>, so additional_chat_templates/file.jinja takes chat_template.jinja's place
    (the default, chat_template.jinja unread), as a named "default" replaces it."""
    found = {}
    path = os.path.join(model_dir, "chat_template.jinja")
    extra = os.path.join(model_dir, "additional_chat_templates")
    names = sorted(os.listdir(extra)) if os.path.isdir(extra) else ()
    named = [(n[:-6], os.path.join(extra, n)) for n in names if n.endswith(".jinja") and not n.startswith(".")]
    if os.path.isfile(os.path.join(extra, "file.jinja")):
        path = os.path.join(extra, "file.jinja")
    named = [(n, p) for n, p in named if n != "file"]
    for name, p in [("default", path), *named]:  # (a named "default" replaces chat_template.jinja, as there)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                found[name] = f.read()
    if found:
        return found["default"] if list(found) == ["default"] else found
    tpl = tcfg.get("chat_template")
    if isinstance(tpl, list):
        if not all(isinstance(t, dict) and isinstance(t.get("name"), str) and "template" in t for t in tpl):
            raise ValueError("incompatible tokenizer: malformed chat_template list in tokenizer_config.json")
        tpl = {t["name"]: t["template"] for t in tpl}
    return tpl if isinstance(tpl, (str, dict)) else None


def _file_registrations(model_dir, tcfg):
    """(registrations, contents): the added tokens a checkpoint's files register before Transformers' special
    tokens, as the installed Transformers reads them - the serialized tokenizer it loads (tokenizer.json, the
    fast_tokenizer_files entry it selects for its version or, under Transformers 4, tokenizer_config.json's
    tokenizer_file), then tokenizer_config.json's added_tokens_decoder entries or, without one, the legacy decoder
    (added_tokens.json's entries, overwritten id by id by the version-selected file's added tokens) - as _AT, and
    the contents of those registrations (added_tokens.json's surviving entries too: their flags are derived, not
    given). A file Transformers does not load, or a decoder entry it overwrites, registers nothing. ValueError for
    a malformed entry."""
    import transformers
    from transformers.tokenization_utils_base import get_fast_tokenizer_file

    def malformed(what):
        return ValueError("incompatible tokenizer: malformed %s" % what)

    chosen = "tokenizer.json"
    if "fast_tokenizer_files" in tcfg:
        try:
            chosen = get_fast_tokenizer_file(tcfg["fast_tokenizer_files"])
        except (TypeError, ValueError):  # (Transformers fails to load it)
            raise malformed("fast_tokenizer_files in tokenizer_config.json") from None
    selected = loaded = os.path.join(model_dir, chosen)
    tf = tcfg.get("tokenizer_file")
    if isinstance(tf, str) and not hasattr(transformers, "TokenizersBackend"):
        loaded = tf  # (Transformers 4 opens it as given; 5.x ignores it)

    def serialized(path):
        if not os.path.isfile(path):
            return []
        data = _load_json_opt(path)
        _check_added_tokens(data, os.path.basename(path))
        return data.get("added_tokens", [])

    def reg(it, special=None):
        return _AT.of({k: v for k, v in it.items() if k != "id"}, special)

    regs = [reg(it, bool(it.get("special", True))) for it in serialized(loaded)]
    contents = {r.content for r in regs}
    if "added_tokens_decoder" in tcfg:
        dec = tcfg["added_tokens_decoder"]
        if not isinstance(dec, dict) or not all(isinstance(v, dict) and isinstance(v.get("content"), str)
                                                for v in dec.values()):  # fmt: skip
            raise malformed("added_tokens_decoder in tokenizer_config.json")
        by_id = {}  # (Transformers keys the entries by int(key): of "0256" and "256", the later one is id 256's)
        for k, v in dec.items():
            try:
                by_id[int(k)] = v
            except (TypeError, ValueError):
                raise malformed("added_tokens_decoder key %r in tokenizer_config.json" % (k,)) from None
        regs += [reg(v) for v in by_id.values()]
    else:  # Transformers' legacy decoder: a later entry at the same id replaces an earlier one
        legacy = {}
        try:
            for c, idx in _load_json_opt(os.path.join(model_dir, "added_tokens.json")).items():
                legacy[idx] = (c, None)
            for it in serialized(selected):
                legacy[it.get("id")] = (it["content"], reg(it))
        except TypeError:  # (an unhashable id: Transformers fails to load it)
            raise malformed("added token id") from None
        regs += [at for _, at in legacy.values() if at is not None]
        contents.update(c for c, _ in legacy.values())
    contents.update(r.content for r in regs)
    return regs, contents


class BPETokenizer:
    _reconciles = False  # the token tables are final once read (CheckpointTokenizer: after reconciliation)
    _v5_hidden = None  # {template variable: the only Transformers major version binding it} (see _check_v5)

    def __init__(self, model_dir: str, data=None):
        """data: the serialized tokenizer (CheckpointTokenizer: the one Transformers loaded; None: tokenizer.json)"""
        # BOS/EOS metadata from generation_config.json / tokenizer_config.json / special_tokens_map.json / config.json
        gcfg = _load_json_opt(os.path.join(model_dir, "generation_config.json"))
        tcfg = _load_json_opt(os.path.join(model_dir, "tokenizer_config.json"))
        smap = _load_json_opt(os.path.join(model_dir, _SMAP))
        mcfg = _load_json_opt(os.path.join(model_dir, "config.json"))
        if data is None:
            data = _tokenizer_json(model_dir, tcfg)

        self.vocab = data["model"]["vocab"]
        self.id_to_tok = {idx: tok for tok, idx in self.vocab.items()}
        # Added tokens can carry visible content, e.g. MiniMax <mm:think>.
        # Only IDs marked special should be dropped during decoding.
        self.added_special, self.added_ids, self.special_ids = {}, {}, set()
        self.added_rules = {}  # id -> (lstrip, rstrip, single_word): how the tokenizer matches the added token
        self.added_normalized = set()  # added ids matched on the normalized text (after the normalizer)
        # the Unicode normalization forms, in order, normalized added tokens are matched after (their single_word
        # boundaries), a Sequence's included; None: a normalizer the BPE path does not reproduce
        self._norm_cfg = data.get("normalizer")
        self._norm_forms = _norm_forms(self._norm_cfg)

        merges = data["model"]["merges"]
        self.ranks = {tuple(m.split() if isinstance(m, str) else m): i for i, m in enumerate(merges)}

        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.b2u = dict(zip(bs, [chr(c) for c in cs]))
        self.u2b = {chr(c): b for b, c in zip(bs, cs)}

        # The added tokens and the configured BOS / EOS tokens (vocabulary symbols, kept apart from the strings the
        # template sees, which are derived from the resolved ids when none is configured: see _resolve_bos_eos), as
        # Transformers loads them; CheckpointTokenizer takes both from the loaded tokenizer instead
        self._cfg_bos = self._cfg_eos = None
        self._special_map = {}  # the special tokens the chat template sees (Transformers' special_tokens_map)
        self._top_added = -1  # the largest added id so far (tokenizers numbers a new added token after it)
        self._special_set, self._listed, self._nz_hist = set(), {}, {}  # (see _add_tokens)
        self._trie = ([], [])  # tokenizers' special and added token lists, in order (see _add_tokens)
        # split_special_tokens: tokenizers drops a special token's match, its text plain (CheckpointTokenizer only)
        self._split_special = False
        if not self._reconciles:
            if tcfg.get("split_special_tokens"):
                raise ValueError("incompatible tokenizer for the BPE path: split_special_tokens; use --hf-tokenizer")
            added_json = _load_json_opt(os.path.join(model_dir, "added_tokens.json"))
            self._register_added(data, tcfg, smap, mcfg, added_json)
        self._index()
        # the normalizer, pre-tokenizer and BPE model plain text is encoded with, as tokenizers runs them (the BPE path
        # refuses a tokenizer.json it does not reproduce; CheckpointTokenizer encodes with the tokenizer itself)
        try:
            self._pre_steps, self._ignore_merges = self._read_pipeline(data, tcfg)
            if not self._reconciles:
                self._check_v5_pipeline(tcfg, mcfg)
        except ValueError as e:
            if not self._reconciles:
                raise ValueError("incompatible tokenizer for the BPE path: %s; use --hf-tokenizer" % e) from None
            self._pre_steps, self._ignore_merges = None, False
        self.bos_token = self.eos_token = None
        self._extra_controls = set()  # control ids the checkpoint's tokenizer adds (see CheckpointTokenizer)

        # explicit generation metadata (None: not given); the tokenizer's own BOS / EOS tokens are added to it
        bos_id = gcfg.get("bos_token_id")
        self._meta_bos = bos_id if bos_id is not None else mcfg.get("bos_token_id")
        eos = gcfg.get("eos_token_id")
        self._meta_eos = eos if eos is not None else mcfg.get("eos_token_id")
        if not self._reconciles:  # (a checkpoint resolves them over the loaded tokenizer's tables only)
            self._resolve_bos_eos()
            self._init_controls()

        self.chat_src = self.chat_tpl = None
        self._named_tpls = {}
        tpl = _chat_templates(model_dir, tcfg)
        if tpl is not None:
            self.set_chat_template(tpl)

    def _register_added(self, data, tcfg, smap, mcfg, added_json):
        """The added tokens and the special tokens as Transformers loads them, the BPE path having no Transformers to
        ask (a layout it cannot reproduce exactly is refused: ValueError).

        tokenizers loads tokenizer.json's added tokens as one batch (see _add_tokens), whatever ids were serialized:
        a base-vocabulary key is that key's id, a new content the next id, a repeated content keeps its id and
        takes the match rules of its latest registration that is new. Transformers then builds added_tokens_decoder - tokenizer_config.json's, or (with
        none there) added_tokens.json's entries and tokenizer.json's, special_tokens_map.json overriding the
        configured special tokens - resolves the special tokens (a configured one, else the class default; an
        added_tokens_decoder token of the same text stands for it; extra_special_tokens too) and registers, in one
        batch, every decoder entry in id order and every special token not registered yet, each marked special when
        it is one (an entry for an existing content keeps its id)."""
        kw = dict(tcfg)
        # Transformers 5's sources, file by file, before the legacy loading below merges special_tokens_map.json in
        sources = _convert_added(tcfg), {} if "added_tokens_decoder" in tcfg else _smap_tokens(smap)
        try:
            v5 = _v5_sources(*sources)
        except ValueError as e:
            raise ValueError("incompatible tokenizer for the BPE path: %s; use --hf-tokenizer" % e) from None
        serialized = [it for it in data.get("added_tokens") or () if isinstance(it, dict)]
        self._add_tokens([_AT.of({"special": True, **it}) for it in serialized])
        if "added_tokens_decoder" in tcfg:
            raw = tcfg["added_tokens_decoder"]
            if not isinstance(raw, dict):
                raise ValueError("incompatible tokenizer for the BPE path: malformed added_tokens_decoder")
            dec, amap = {}, {}  # (as Transformers: entries by int(key), a later one replacing; the map keeps both)
            for k, v in raw.items():
                try:
                    dec[int(k)] = t = _AT.of(v)
                except (TypeError, ValueError):
                    raise ValueError("incompatible tokenizer: malformed added_tokens_decoder entry %r" % k) from None
                amap[str(t)] = t
        else:  # Transformers' legacy loading
            last = None  # (its loop variable, which keys the added_tokens.json entries in its lookup table)
            for key, value in smap.items():
                if key == "additional_special_tokens" and isinstance(value, list):
                    extra = list(kw.pop(key, None) or [])
                    have = {t for t in extra if isinstance(t, (str, _AT))}  # (anything else is refused below)
                    for last in value:
                        if isinstance(last, dict):
                            last = _AT.of(last, True)
                        if not isinstance(last, (str, _AT)):
                            raise ValueError("incompatible tokenizer: malformed additional_special_tokens")  # noqa: TRY004
                        if last not in have:
                            have.add(last)
                            extra.append(last)
                    value = extra
                elif isinstance(value, dict):
                    value = _AT.of(value, True)
                kw[key] = value
            dec, amap = {}, {}
            if added_json:
                names = set()
                try:
                    for key in (*_SPECIAL_KEYS, "additional_special_tokens"):
                        if kw.get(key) is not None:
                            v = kw[key]
                            names.update(map(str, v) if key == "additional_special_tokens" else [str(v)])
                except TypeError:
                    raise ValueError("incompatible tokenizer: malformed additional_special_tokens") from None
                for content, idx in added_json.items():
                    if type(idx) is not int:
                        raise ValueError("incompatible tokenizer: malformed added_tokens.json entry %r" % content)
                    sp = content in names
                    dec[idx] = amap[str(last)] = _AT(content, False, False, False, not sp, sp)
            for it in serialized:
                if type(it.get("id")) is not int:
                    raise ValueError("incompatible tokenizer: malformed tokenizer.json added token %r" % (it,))
                dec[it["id"]] = t = _AT.of({k: v for k, v in it.items() if k != "id"})
                amap[str(t)] = t
        kw = _convert_added(kw)
        for key in _SPECIAL_KEYS:
            if amap and kw.get(key) is not None:
                kw[key] = amap.get(str(kw[key]), kw[key])

        # the tokenizer class's __init__ (its defaults; a class unknown here must name every special token), then
        # the fast tokenizer's: the serialized padding's pad_token, unless the class names pad_token
        cls = tcfg.get("tokenizer_class")
        base = "PreTrainedTokenizer" if cls is None and not mcfg.get("model_type") else cls
        base = base.removesuffix("Fast") if isinstance(base, str) else None
        defaults = _CLASS_DEFAULTS.get(base)
        pad = data.get("padding")
        if isinstance(pad, dict) and defaults is not None and "pad_token" not in defaults:
            kw.setdefault("pad_token", pad.get("pad_token"))
        cls5 = _v5_class(tcfg, mcfg)
        rebuilt = cls5 in _V5_REBUILT  # (Transformers 5 rebuilds its backend: see _check_rebuilt)
        for key in _SPECIAL_KEYS:
            if key not in kw:
                if defaults is None:
                    raise ValueError(
                        "incompatible tokenizer for the BPE path: the default %s of tokenizer class %r is unknown to "
                        "it; name it in tokenizer_config.json or use --hf-tokenizer" % (key, cls)
                    )
                kw[key] = defaults.get(key)
                if rebuilt and _CLASS_DEFAULTS[cls5].get(key) != kw[key]:
                    raise ValueError(
                        "incompatible tokenizer for the BPE path: Transformers 5 loads it as %s, whose default %s "
                        "(%r) is not %r as here; name it in tokenizer_config.json or use --hf-tokenizer"
                        % (cls5, key, _CLASS_DEFAULTS[cls5].get(key), kw[key])
                    )
            wrapped = base in _WRAPS_SPECIALS and key in ("bos_token", "eos_token", "unk_token", "pad_token")
            if wrapped and isinstance(kw[key], str):
                kw[key] = _AT(kw[key], False, False, False, False, True)

        # the special tokens (SpecialTokensMixin, then the model-specific extra_special_tokens; Transformers 5's
        # further sources are verified once the tables are final)
        specials = {}
        extra = kw.get("extra_special_tokens")
        extra = extra if isinstance(extra, dict) else {}  # (5.x's list form: not in its special_tokens_map)
        # Transformers' attribute order: a model-specific token with a standard name takes that name's place
        std = {k: kw.get(k) for k in (*_SPECIAL_KEYS, "additional_special_tokens")}
        std.update((k, v) for k, v in extra.items() if k in _SPECIAL_KEYS)
        for key, v in [*std.items(), *((k, v) for k, v in extra.items() if k not in _SPECIAL_KEYS)]:
            if v is None:
                continue
            ok = isinstance(v, (str, _AT))
            if key == "additional_special_tokens":
                ok = isinstance(v, (list, tuple)) and all(isinstance(t, (str, _AT)) for t in v)
            if not ok:
                raise ValueError("incompatible tokenizer: special token %s must be a string or an AddedToken" % key)
            specials[key] = v
        ext, seen = [], set()
        for v in specials.values():
            if v:
                new = [t for t in (v if isinstance(v, list) else [v]) if str(t) not in seen]
                seen.update(map(str, new))
                ext += new
        names = set(map(str, ext))

        # one batch: the decoder entries in id order, then the special tokens not registered yet
        def final_batch(known):
            batch = [dec[i] for i in sorted(dec)]
            known, queued = {*known, *map(str, batch)}, set(batch)
            batch += [t for t in ext if not (isinstance(t, str) and t in known) and t not in queued]
            return [
                _AT(t, False, False, False, t not in names, t in names)
                if isinstance(t, str)
                else t._replace(special=t.special or t.content in names)
                for t in batch
            ]

        known = {*self.added_special, *map(str, dec.values())}  # (registered when the special tokens are)
        self._add_tokens(final_batch(self.added_special))
        self._settle_added()
        if rebuilt:
            self._check_rebuilt(cls5, final_batch(()))
        self._special_map = {
            k: [str(t) for t in v] if isinstance(v, list) else str(v) for k, v in specials.items() if v
        }
        self._cfg_bos = str(specials.get("bos_token") or "") or None
        self._cfg_eos = str(specials.get("eos_token") or "") or None
        try:
            self._check_v5(v5, known)
        except ValueError as e:
            raise ValueError("incompatible tokenizer for the BPE path: %s; use --hf-tokenizer" % e) from None

    def _settle_added(self):
        """the registered added tokens' final state: each content its own id, matched normalized or not (never
        both), its normalized flag that one (ValueError for a layout the BPE path cannot reproduce)"""
        base_ids = set(self.vocab.values())
        for c, tid in self.added_special.items():
            if self.added_ids[tid] != c or (c not in self.vocab and tid in base_ids):
                raise ValueError(
                    "incompatible tokenizer for the BPE path: added token %r would share id %d with another "
                    "token; use --hf-tokenizer" % (c, tid)
                )
            if len(self._listed[c]) > 1:
                raise ValueError(
                    "incompatible tokenizer for the BPE path: added token %r is matched both normalized and not; "
                    "use --hf-tokenizer" % c
                )
            if self._norm_cfg is not None and len(self._nz_hist[c]) > 1:
                raise ValueError(
                    "incompatible tokenizer for the BPE path: added token %r is registered both normalized and not "
                    "under a normalizer (tokenizers matches it as first registered, its serialized form as last); "
                    "not supported (with --hf-tokenizer neither)" % c
                )
            (self.added_normalized.add if True in self._listed[c] else self.added_normalized.discard)(tid)

    def _check_rebuilt(self, cls5, batch):
        """ValueError unless Transformers 5's tables are these: it loads the checkpoint as cls5, which rebuilds its
        backend from the base vocabulary and merges alone and registers the added tokens in one batch (batch: the
        added_tokens_decoder entries - tokenizer.json's, keyed by their declared ids, without one in
        tokenizer_config.json - in id order, then the special tokens not among them), where tokenizers numbers
        tokenizer.json's added tokens in their array order (and Transformers 4 reads them so): <think> and
        </think> exchanged in the array, their declared ids kept, take each other's ids in one and not the other;
        a token tokenizer.json alone registers is missing from Transformers 5's"""
        sh = object.__new__(BPETokenizer)
        sh.vocab = self.vocab
        sh.added_special, sh.added_ids, sh.added_rules, sh.added_normalized, sh.special_ids = {}, {}, {}, set(), set()
        sh._top_added, sh._special_set, sh._listed, sh._nz_hist, sh._trie = -1, set(), {}, {}, ([], [])
        sh._norm_cfg = self._norm_cfg
        sh._add_tokens(batch)
        sh._settle_added()
        if sh.added_special != self.added_special:
            diff = sorted(
                (c, self.added_special.get(c), sh.added_special.get(c))
                for c in {*sh.added_special, *self.added_special}
                if self.added_special.get(c) != sh.added_special.get(c)
            )
            c, here, there = diff[0]
            raise ValueError(
                "incompatible tokenizer for the BPE path: Transformers 5 loads it as %s, which registers its added "
                "tokens in declared-id order: %r is id %s there and %s here (tokenizer.json's order); use "
                "--hf-tokenizer" % (cls5, c, there, here)
            )
        for attr, what in (("added_rules", "match rules"), ("added_normalized", "normalized flags"),
                           ("special_ids", "special flags")):  # fmt: skip
            if getattr(sh, attr) != getattr(self, attr):
                raise ValueError(
                    "incompatible tokenizer for the BPE path: Transformers 5 loads it as %s, whose added tokens' %s "
                    "differ from tokenizer.json's; use --hf-tokenizer" % (cls5, what)
                )

    def _check_v5(self, regs, before):
        """ValueError (the reason) unless Transformers 5's special tokens (_v5_sources: named, extra) change nothing
        here: every name it binds is bound to the same token here - or, unbound here (a template variable 5.x
        alone has), never read by a chat template (_v5_hidden, see _compile_chat_template), unless it is BOS / EOS,
        whose ids it sets; a name bound here (Transformers 4's special_tokens_map) and not by 5.x - its
        additional_special_tokens, which 5.x's special_tokens_map omits - is never read by a chat template either
        - and every registration is one tokenizers skips (its content already registered with
        exactly those flags), so the tables are 5.x's as well. before: the added contents registered when the
        special tokens are; the ones 5.x names that are neither (nor base vocabulary) take new ids in its order -
        standard names, other names, extra special tokens - which must be their order here (Transformers 4 puts
        additional_special_tokens before other names)."""
        named, extra = regs
        ours, hidden, adds = self._special_tokens(), {}, list(extra)
        for k, v in named.items():
            have = ours.get(k)
            if have == str(v):
                if k in _SPECIAL_KEYS:
                    continue  # (registered as Transformers 4 registers its special tokens)
            elif have is not None or k in ("bos_token", "eos_token"):
                raise ValueError("Transformers 5 binds its %s to %r, not %r as here" % (k, str(v), have))
            else:
                hidden[k] = 5
            adds.append(v)
        hidden.update((k, 4) for k in ours if k not in named and k not in _SPECIAL_KEYS)  # (Transformers 4's alone)
        self._v5_hidden = hidden
        for v in adds:
            c = str(v)
            want = v._replace(special=True) if isinstance(v, _AT) else _AT(c, False, False, False, False, True)
            tid = self.added_special.get(c)
            rules = self.added_rules.get(tid)
            have = rules and _AT(c, *rules, tid in self.added_normalized, tid in self.special_ids)
            if c and have != want:
                raise ValueError("Transformers 5 registers %r as a special token, which these tables do not hold" % c)
        order = [named[k] for k in _SPECIAL_KEYS if k in named]
        order += [v for k, v in named.items() if k not in _SPECIAL_KEYS] + extra
        new5 = list(dict.fromkeys(c for c in map(str, order) if c and c not in before and c not in self.vocab))
        want = set(new5)
        new = [c for _, c in sorted(self.added_ids.items()) if c in want]
        if new != new5:
            raise ValueError("its special tokens %r, new ids Transformers 5 gives in the order %r" % (new, new5))

    def _add_tokens(self, tokens):
        """tokenizers' add_tokens, one batch: a token equal (every field) to a registered one or to one registered
        earlier in the batch is skipped; any other takes its content's id (added, else base vocabulary) or the next
        new id, after the largest added id when that is not below the base vocabulary's size (else that size) at the
        batch's start. _listed records, per content, the normalized flags
        tokenizers matches it with: its first special registration's, and every later non-special one's; _trie the
        special and added lists those come from (tokenizers' matching order: of equal spellings, the first wins);
        _nz_hist every normalized flag each content is registered with."""
        for t in tokens:
            self._nz_hist.setdefault(t.content, set()).add(t.normalized)
            if t.special and t.content and t.content not in self._special_set:
                self._special_set.add(t.content)
                self._listed.setdefault(t.content, set()).add(t.normalized)
                self._trie[0].append(t)
        rules, nz, sp = self.added_rules, self.added_normalized, self.special_ids
        existing = {_AT(c, *rules[i], i in nz, i in sp) for c, i in self.added_special.items()}
        n, top = len(self.vocab), self._top_added
        nxt = top + 1 if top >= n or not n else n
        for t in tokens:
            if not t.content or t in existing:
                continue
            tid = self.added_special.get(t.content, self.vocab.get(t.content))
            if tid is None:
                tid, nxt = nxt, nxt + 1
            if t.content not in self._special_set:
                self._listed.setdefault(t.content, set()).add(t.normalized)
                self._trie[1].append(t)
            self._register(t.content, t[1:], tid)
            existing.add(t)

    def _register(self, content, flags, tid):
        """register the added token content as id tid (an existing content keeps its id) with these flags: lstrip,
        rstrip, single_word, normalized, special"""
        tid = self.added_special.get(content, tid)
        self._top_added = max(self._top_added, tid)
        self.added_special[content] = tid
        self.added_ids[tid] = content
        ls, rs, sw, nz, sp = flags
        self.added_rules[tid] = (ls, rs, sw)
        (self.added_normalized.add if nz else self.added_normalized.discard)(tid)
        (self.special_ids.add if sp else self.special_ids.discard)(tid)

    def _read_pipeline(self, data, tcfg):
        """tokenizer.json's pre-tokenizer as Transformers loads it - its steps, ("split", regex) or ("bytes",
        add_prefix_space, regex or None) - and its BPE model's ignore_merges; ValueError (the reason) for a
        normalizer, pre-tokenizer or model this class does not reproduce exactly"""
        if self._norm_forms is None:
            raise ValueError("its normalizer %r" % (data.get("normalizer"),))
        model = data.get("model") or {}
        if model.get("type", "BPE") != "BPE" or model.get("dropout") or model.get("byte_fallback"):
            raise ValueError("its model (%s)" % model.get("type", "BPE"))
        if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
            raise ValueError("its BPE subword affixes")
        if any(c not in self.vocab for c in self.b2u.values()):
            raise ValueError("a byte-level vocabulary without every byte")
        pre = data.get("pre_tokenizer")
        aps = tcfg.get("add_prefix_space", False)  # Transformers sets the top-level pre-tokenizer's
        if isinstance(pre, dict) and "add_prefix_space" in pre and isinstance(aps, bool):
            pre = {**pre, "add_prefix_space": aps}
        steps = []

        def add(p):
            kind = p.get("type") if isinstance(p, dict) else None
            if kind == "Sequence":
                for q in p.get("pretokenizers") or ():
                    add(q)
            elif kind == "Split":
                pat = p.get("pattern") or {}
                if p.get("behavior") != "Isolated" or p.get("invert"):
                    raise ValueError("its Split pre-tokenizer behavior %r" % p.get("behavior"))
                if isinstance(pat.get("Regex"), str):
                    steps.append(("split", _onig_regex(pat["Regex"])))
                elif isinstance(pat.get("String"), str) and pat["String"]:
                    steps.append(("split", re.compile(re.escape(pat["String"]))))
                else:
                    raise ValueError("its Split pattern %r" % (pat,))
            elif kind == "ByteLevel":
                rx = _onig_regex(_GPT2_RE) if p.get("use_regex", True) else None
                steps.append(("bytes", bool(p.get("add_prefix_space", True)), rx))
            else:
                raise ValueError("its pre-tokenizer %r" % kind)
            if len(steps) > 1 and steps[-2][0] == "bytes":  # (a step after it sees byte-level symbols: "Ġ" for " ")
                raise ValueError("its pre-tokenizer step after ByteLevel")

        if pre is not None:
            add(pre)
        return steps, bool(model.get("ignore_merges"))

    def _check_v5_pipeline(self, tcfg, mcfg):
        """ValueError (the reason) when Transformers 5 loads a tokenizer class that builds its own normalizer and
        pre-tokenizer (_V5_REBUILT: Qwen2Tokenizer, Qwen3_5Tokenizer, GPT2Tokenizer - _v5_class, config.json's
        model_type included) other than tokenizer.json's, which Transformers 4 reads: the two then encode the same
        text differently (a Qwen3.5 tokenizer.json without config.json is Qwen2Tokenizer's regex under 5.x)"""
        cls = _v5_class(tcfg, mcfg)
        if cls not in _V5_REBUILT:
            return
        nz, rx = _V5_REBUILT[cls]
        aps = tcfg.get("add_prefix_space")
        bl = {"type": "ByteLevel", "add_prefix_space": aps if isinstance(aps, bool) else False, "use_regex": rx is None}
        split = {"type": "Split", "pattern": {"Regex": rx}, "behavior": "Isolated", "invert": False}
        steps, _ = self._read_pipeline({"pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, bl]}
                                        if rx else bl, "model": {}}, {})  # fmt: skip

        def key(ss):
            return [tuple(getattr(v, "pattern", v) for v in st) for st in ss]

        if _norm_forms(nz) != self._norm_forms or key(steps) != key(self._pre_steps) or self._ignore_merges:
            raise ValueError(
                "Transformers 5 loads it as %s, whose own normalizer and pre-tokenizer differ from tokenizer.json's "
                "(which Transformers 4 reads)%s"
                % (cls, "" if mcfg else "; a config.json model_type may select another")
            )

    def _index(self):
        """id_to_tok, id_to_bytes (O(1) streaming decode), the added-token split regex and the id bound, from the
        base vocabulary and the added tokens"""
        self._base_tok = {idx: tok for tok, idx in self.vocab.items()}  # byte-level symbols: one char per byte
        self.id_to_tok = {**self._base_tok, **self.added_ids}
        self.n_vocab = max(self.id_to_tok) + 1 if self.id_to_tok else 0  # generated ids are checked against it
        self.id_to_bytes = {}
        for tid, tok in self.id_to_tok.items():
            if tid in self.added_ids:
                self.id_to_bytes[tid] = tok.encode("utf-8")
            else:
                try:
                    self.id_to_bytes[tid] = bytes(self.u2b[ch] for ch in tok)
                except KeyError:
                    self.id_to_bytes[tid] = tok.encode("utf-8")
        # Regex for splitting special tokens first (longest-first)
        if self.added_special:
            sp_sorted = sorted(self.added_special.keys(), key=len, reverse=True)
            self.special_re = re.compile("(" + "|".join(re.escape(s) for s in sp_sorted) + ")")
        else:
            self.special_re = None

    def _resolve_bos_eos(self, tok_bos_id=None, tok_eos_ids=()):
        """bos_id and eos_ids from the explicit generation metadata and the configured BOS / EOS tokens (with the
        final tables): every EOS any of them names is terminal; BOS is the metadata's, else the tokenizer's. The
        strings the template sees are the configured tokens, else the text of the resolved id (never a string
        derived from an earlier table)."""
        bos = self._meta_bos
        if bos is None:
            bos = tok_bos_id
        if bos is None:
            bos = self._sym_id(self._cfg_bos)
        self.bos_id = int(bos) if bos is not None else None
        eos = self._meta_eos
        eos = [] if eos is None else (eos if isinstance(eos, list) else [eos])
        # the configured EOS token is terminal too, whichever file names it
        eos = [*eos, *tok_eos_ids, self._sym_id(self._cfg_eos)]
        self.eos_ids = {int(x) for x in eos if x is not None}
        # (bos id, eos id) the template strings are derived from (None: configured); see _init_controls
        self._derived = (
            self.bos_id if self._cfg_bos is None else None,
            min(self.eos_ids) if self._cfg_eos is None and self.eos_ids else None,
        )
        self.bos_token = self._cfg_bos if self._cfg_bos is not None else self._id_text(self.bos_id)
        self.eos_token = self._cfg_eos if self._cfg_eos is not None else self._id_text(self._derived[1])

    def _sym_id(self, sym):
        """the id of a vocabulary symbol, as token metadata names one (Transformers' convert_tokens_to_ids): a
        base-vocabulary key exactly as written (a byte-level symbol, "ĊĊ" for two newlines; an added token with the
        same content has that id), else an added token's content; None when neither"""
        if not isinstance(sym, str) or not sym:
            return None
        tid = self.vocab.get(sym)
        return self.added_special.get(sym) if tid is None else tid

    def _sym_text(self, sym):
        """the text a byte-level base-vocabulary symbol stands for (None when it is not valid UTF-8)"""
        try:
            b = bytes(self.u2b[c] for c in sym)
        except KeyError:
            b = sym.encode("utf-8")
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            return None

    def _id_text(self, tid):
        """the text that spells a token id: an added token's content, else its base-vocabulary symbol's text"""
        if tid is None:
            return None
        if tid in self.added_ids:
            return self.added_ids[tid]
        sym = self.id_to_tok.get(tid)
        return (self._sym_text(sym) or None) if sym is not None else None

    def _text_id(self, text):
        """the base-vocabulary id of a text that is one byte-level vocabulary entry, else None (rendered text, not
        a vocabulary symbol: see _sym_id)"""
        if not isinstance(text, str) or not text:
            return None
        return self.vocab.get("".join(self.b2u[b] for b in text.encode("utf-8", "surrogatepass")))

    def _init_controls(self):
        """The control ids request text must never produce, and the literals template markup spells them with.

        Protected: every added token, BOS, every EOS id and the reasoning / tool-call tokens the output parser
        reacts to, even when one of them is an ordinary, mergeable vocabulary entry (<think> in the base vocabulary
        is reachable by BPE merges from the text "<think>"), and whether or not it is also registered as an added
        token. Template markup spells a control as an added literal, matched like the added tokens it stands for: an
        added token's content, or a configured BOS / EOS vocabulary symbol (Transformers registers it as an added
        token: {{ eos_token }} is the id). A BOS / EOS string derived from an id (none configured) is pinned to that
        id: printed whole, it is that token whatever its spelling. Every other character is encoded with merges into
        any protected base-vocabulary entry refused; a protected base-vocabulary token of a single byte could not be
        avoided, so such a tokenizer is refused.

        The text of a protected base-vocabulary token (an alias: a mergeable <think>, a secondary EOS ĠEND) is that
        control in markup only where the tokenizer's normalizer, pre-tokenizer and merges make it one in context.
        CheckpointTokenizer takes those from the loaded tokenizer's own encoding; the BPE path does not reproduce
        them, so it refuses a tokenizer with an alias that added-token matching does not always break up."""
        prot = set(self.added_ids) | self.special_ids | self.eos_ids | self._extra_controls
        for t in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
            tid = self._text_id(t)
            if tid is not None and t not in self.added_special:
                prot.add(tid)
        if self.bos_id is not None:
            prot.add(self.bos_id)
        added = dict(self.added_special)
        for sym in (self._cfg_bos, self._cfg_eos):
            tid = self._sym_id(sym)
            if tid is not None:
                prot.add(tid)
                added.setdefault(sym, tid)
        alias = {}  # text -> the protected base-vocabulary id the merges can make of it
        for t, tid in self.vocab.items():
            if tid in prot:
                txt = self._sym_text(t)
                if txt:
                    alias[txt] = tid
        self._pinned = {}  # template variable -> the id its derived string is pinned to (no special token is one
        # with split_special_tokens: its text is plain text there, as all special tokens' are)
        for attr, tid in zip(("bos_token", "eos_token"), self._derived):
            if tid is not None and not self._split_special:
                setattr(self, attr, self._id_text(tid) or self.id_to_tok.get(tid))
                self._pinned[attr] = tid
        self.control_lits = {**alias, **added}  # every literal markup can spell a control with (added first)
        self.protected_ids = frozenset(prot)
        # every base-vocabulary entry with a protected id, added-token registration or not
        self._protected_toks = frozenset(t for t, i in self.vocab.items() if i in prot)
        for t in self._protected_toks:
            if len(t) < 2:
                raise ValueError(
                    "incompatible tokenizer: control token id %d is the single byte %r, which request text could "
                    "not avoid" % (self.vocab[t], t)
                )
        # how the tokenizer matches each added literal: (lstrip, rstrip, single_word, normalized, dropped: a special
        # token's match with split_special_tokens), the rules only for an added token's content
        info = {}
        for lit, tid in added.items():
            r = self.added_rules.get(tid, ()) if self.added_special.get(lit) == tid else ()
            dropped = self._split_special and lit in self._special_set
            info[lit] = (*(r or (False,) * 3), tid in self.added_normalized, dropped)
        self._added_lits, self._lit_info = added, info
        self._lit_objs = {lit: _Lit(lit, tid) for lit, tid in added.items()}
        self.lit_re = _literal_re(added)
        # tokenizers matches the non-normalized added tokens on the raw text first, then the normalized ones by their
        # normalized spelling on the normalized text (of a shared spelling, the first in its matching order)
        norm, groups = self._normalizer(), {}
        for lit in self._trie_order(added):
            if info[lit][3] and norm(lit):
                groups.setdefault(norm(lit), []).append(lit)
        self._norm_lits = {
            n: self._lit_objs[g[0] if len({added[lit] for lit in g}) == 1 else self._norm_winner(n, g)]
            for n, g in groups.items()
        }
        # The two things a normalizer is needed for here, each with what it needs:
        # - a normalized added token is found by its normalized spelling inside the trusted regions and mapped back
        #   to the characters it came from (_normalized_stage), which needs _NormMap's per-character provenance and
        #   so the Unicode normalization forms themselves (_norm_forms);
        # - an ordinary-vocabulary control (alias) is decided by the analysis right below, which only applies the
        #   normalizer to whole literals - exact wherever _normalizer() is the tokenizer's own (_norm_exact).
        if self._norm_lits and self._norm_forms is None:
            raise ValueError(
                "incompatible tokenizer: its normalizer %r is not reproduced exactly, so where template markup spells "
                "a normalized added token cannot be told; not supported" % (self._norm_cfg,)
            )
        if alias and not self._norm_exact():
            raise ValueError(
                "incompatible tokenizer: its normalizer %r is not reproduced exactly, so where template markup spells "
                "an ordinary-vocabulary control cannot be told; not supported" % (self._norm_cfg,)
            )
        self._stage_re = (_literal_re([lit for lit, r in info.items() if not r[3]]), _literal_re(self._norm_lits))
        # an added literal whose match depends on its context: single_word, dropped with split_special_tokens, or
        # any under a normalizer - normalized (normalization may combine it with a neighbouring character) or not
        # (other spellings, "\uff1cthink\uff1e" under NFKC, normalize to its text without matching it)
        cond = {lit for lit, r in info.items() if r[2] or r[4] or self._norm_forms}
        if self._exact_markup():
            # _encode_exact re-encodes an added token's match that took request text as plain text, the trusted
            # characters it took too: where those are part of an alias's text, the alias the merges would have made
            # of the markup is lost, so a tokenizer is refused where an added token (by its spelling or its
            # normalized spelling) can run into an alias's text from either side or contain it with more: "x<",
            # "k>y", "x<think>\n" or (NFKC) "x＜" beside a mergeable <think>. An alias that is an added token's
            # content matched unconditionally is that token, a predicted literal.
            words = [txt for txt in alias if txt not in added or txt in cond]
            fwd, rev = _Words(words), _Words(w[::-1] for w in words)
            for lit in added:
                for s in {lit, norm(lit)} - {""}:
                    if fwd.occurs(s, proper=True) or fwd.runs_into(s) or rev.runs_into(s[::-1]):
                        raise ValueError(
                            "incompatible tokenizer: added token %r can match request text together with part of "
                            "control token markup, an ordinary vocabulary entry the merges make of it; not supported"
                            % lit
                        )
        else:
            # an added literal inside the alias always breaks it up when no added token's match is conditional
            sure = _Words(() if cond else added)
            for txt, tid in alias.items():
                if not sure.occurs(txt):
                    raise ValueError(
                        "incompatible tokenizer%s: control token id %d (%r) is an ordinary vocabulary entry, a control "
                        "in template markup only where the tokenizer's pre-tokenizer and merges make it one; use "
                        "--hf-tokenizer with a fast tokenizer"
                        % ("" if self._reconciles else " for the BPE path", tid, txt)
                    )

    def _exact_markup(self):
        """whether the tokenizer's own encoding decides which markup is a control (CheckpointTokenizer)"""
        return False

    def _trie_order(self, added):
        """the added literals (each once) in tokenizers' matching order: its special token list, then its added
        token list (_add_tokens), then any other literal"""
        order = dict.fromkeys(t.content for t in (*self._trie[0], *self._trie[1]) if t.content in added)
        order.update(dict.fromkeys(added))
        return order

    def _norm_winner(self, spelling, lits):
        """the literal tokenizers matches for a normalized spelling several added tokens share: the first in its
        matching order (lits are in that order)"""
        return lits[0]

    def set_chat_template(self, src):
        """Compile the chat template under provenance tracking (see _ProvenanceCodeGenerator): one source, or named
        sources {name: source} as Transformers keeps several (see _chat_templates; ValueError for one that is not a
        string)"""
        named = src if isinstance(src, dict) else {"default": src}
        if not all(isinstance(v, str) for v in named.values()):
            raise ValueError("incompatible tokenizer: a chat template that is not a string")
        self._named_tpls = {k: self._compile(v) for k, v in named.items()}
        self.chat_src, self.chat_tpl = named.get("default"), self._named_tpls.get("default")

    def _compile(self, src):
        """src compiled with provenance in Transformers' environment; refused (ValueError) when it reads a template
        variable only one of Transformers 4 and 5 binds (_check_v5)"""
        try:
            return _compile_chat_template(src, self._raise_exc, hf=True, hidden=self._v5_hidden)
        except ValueError as e:
            if self._reconciles:
                raise ValueError("incompatible tokenizer: %s; %s" % (e, _OLD_TRANSFORMERS)) from None
            raise ValueError("incompatible tokenizer for the BPE path: %s; use --hf-tokenizer" % e) from None

    @staticmethod
    def _raise_exc(msg):
        raise _TemplateRaise(msg)

    def _trusted_matches(self, rendered):
        """(text, its trusted spans, [(lo, a, b, hi, literal)]): the control literals of the rendered text, in order,
        each a _Lit wholly inside trusted spans (template markup) that consumes [lo, hi) - the pinned BOS / EOS
        strings, then the added literals in the text between them, matched as tokenizers matches added tokens
        (_added_matches). Everything else, request text included, is plain. Linear in the length of the text."""
        text = str(rendered)
        spans, pins = (rendered.spans, rendered.pins) if type(rendered) is _Trusted else ((), ())
        out, seg, si = [], 0, 0
        for x, y, tid in (*pins, (len(text), len(text), None)):
            regions, si = _clip(spans, si, seg, x)
            out += self._added_matches(text, seg, x, regions)
            if tid is not None:
                out.append((x, x, y, y, _Lit(text[x:y], tid)))
            seg = y
        return text, spans, out

    def _trusted_split(self, rendered, tm=None):
        """The rendered text as [plain, literal, plain, ..., literal, plain] (tm: its _trusted_matches)."""
        text, _, matches = tm or self._trusted_matches(rendered)
        parts, pos = [], 0
        for lo, _a, _b, hi, lit in matches:
            parts += (text[pos:lo], lit)
            pos = hi
        parts.append(text[pos:])
        return parts

    def _added_matches(self, text, x, y, regions):
        """The added literals of the trusted regions of text[x:y] the tokenizer keeps, in order:
        [(lo, a, b, hi, literal)], an lstrip / rstrip literal consuming the whitespace [lo, a) / [b, hi) next to it.
        As tokenizers' AddedVocabulary: the non-normalized added tokens are matched on the raw text first
        (leftmost-longest), then the normalized ones on the normalized text of each piece between those
        (_normalized_stage); a single_word literal touching a word character, or a special one with
        split_special_tokens, is dropped (plain text) once matched."""
        raw_re, norm_re = self._stage_re
        out = self._raw_stage(text, x, y, regions, raw_re)
        if norm_re is None:
            return out
        res, prev, ri = [], x, 0
        for m in (*out, (y, y, y, y, None)):
            gap, ri = _clip(regions, ri, prev, m[0])
            if gap:
                res += self._normalized_stage(text, prev, m[0], gap, norm_re)
            if m[4] is not None:
                res.append(m)
            prev = m[3]
        return res

    def _raw_stage(self, text, x, y, regions, rx):
        """the non-normalized stage over text[x:y] (see _added_matches), single_word judged on the raw text"""
        found = [(m.start(), m.end(), m.group()) for a, b in regions for m in rx.finditer(text, a, b)] if rx else []
        info, objs, out, prev = self._lit_info, self._lit_objs, [], x
        kept = [
            (a, b, lit)
            for a, b, lit in found
            if not (info[lit][4] or info[lit][2] and _touches(text[a - 1 : a], text[b : b + 1]))
        ]
        for k, (a, b, lit) in enumerate(kept):
            ls, rs = info[lit][:2]
            lo, hi = a, b
            if ls:
                while lo > prev and text[lo - 1] in _RUST_WS:
                    lo -= 1
            if rs:
                nxt = kept[k + 1][0] if k + 1 < len(kept) else y
                while hi < nxt and text[hi] in _RUST_WS:
                    hi += 1
            out.append((lo, a, b, hi, objs[lit]))
            prev = hi
        return out

    def _normalized_stage(self, text, x, y, regions, rx):
        """the normalized stage over the piece text[x:y] (see _added_matches): the piece is normalized with its
        provenance (_NormMap); a normalized spelling is found inside the normalized trusted regions, and is a literal
        when it is whole units (its characters, and every character normalization combined with them, trusted) and,
        spelled otherwise there, the tokenizer matches it (_matches); single_word, lstrip and rstrip are judged on the
        normalized piece, whose ends are no word"""
        nm = _NormMap(self._normalizer(), self._norm_forms, text, x, y)
        n, info = nm.n, self._lit_info
        found = []
        for a, b in regions:
            p, q = nm.norm_pos(a, True), nm.norm_pos(b, False)
            for m in rx.finditer(n, p, q) if p < q else ():
                sa, sb = nm.src(m.start()), nm.src(m.end())
                if sa is not None and sb is not None:
                    found.append((m.start(), m.end(), sa, sb, self._norm_lits[m.group()]))
        kept = [
            f
            for f in found
            if not (info[f[4]][4] or info[f[4]][2] and _touches(n[f[0] - 1 : f[0]] if f[0] else "", n[f[1] : f[1] + 1]))
            and (text[f[2] : f[3]] == f[4] or self._matches(text[f[2] : f[3]], f[4].tid))
        ]
        out, prev = [], 0
        for k, (p, q, a, b, lit) in enumerate(kept):
            ls, rs = info[lit][:2]
            lo, hi = a, b
            if ls:
                pp = p
                while pp > prev and n[pp - 1] in _RUST_WS:
                    pp -= 1
                while nm.src(pp) is None:  # (whitespace normalization made inside a unit stays plain)
                    pp += 1
                lo = nm.src(pp)
            if rs:
                nxt = kept[k + 1][0] if k + 1 < len(kept) else len(n)
                q2 = q
                while q2 < nxt and n[q2] in _RUST_WS:
                    q2 += 1
                while nm.src(q2) is None:
                    q2 -= 1
                hi, q = nm.src(q2), q2
            out.append((lo, a, b, hi, lit))
            prev = q
        return out

    def _normalizer(self):
        """the tokenizer's normalizer (normalized added tokens are matched after it; the identity: none)"""
        return _norm_fn(self._norm_forms)

    def _norm_exact(self):
        """whether _normalizer() applies the tokenizer's own normalizer. The BPE path reproduces the Unicode
        normalization forms and nothing else (_norm_forms None: anything else, e.g. the Prepend + Replace a
        SentencePiece conversion writes), so only those. This is weaker than _norm_forms, which is what _NormMap
        needs for character-by-character provenance: a normalizer that is exact but not a normalization form keeps
        _NormMap's conservative reading, where the text it changes is one unit."""
        return self._norm_forms is not None

    def _matches(self, src, tid):
        """whether the tokenizer matches the normalized added token tid on the text src, which normalizes to its
        spelling (the BPE path's tables are tokenizers' own: always)"""
        return True

    def _words(self, text):
        """the pre-tokenized words of normalized text, as tokenizers splits them (_read_pipeline's steps; without
        them, CheckpointTokenizer's fallback when no tokenizers Tokenizer is at hand: whitespace-led words)"""
        if self._pre_steps is None:
            return re.findall(r"\s+\S+|\S+|\s+", text)
        words = [text]
        for step in self._pre_steps:
            if step[0] == "bytes":
                _, aps, rx = step
                if aps:
                    words = [w if w.startswith(" ") else " " + w for w in words]
            else:
                rx = step[1]
            if rx is not None:
                out = []
                for w in words:
                    pos = 0
                    for m in rx.finditer(w):
                        if m.start() > pos:
                            out.append(w[pos : m.start()])
                        if m.end() > m.start():
                            out.append(m.group())
                        pos = m.end()
                    if pos < len(w):
                        out.append(w[pos:])
                words = out
        return words

    def _encode_text(self, text):
        """Plain text: normalized, pre-tokenized and merged as the tokenizer does, with no added-token matching and
        never a protected id."""
        if not text:
            return []
        if self._pre_steps is not None:
            text = self._normalizer()(text)
        ids = []
        for w in self._words(text):
            ids.extend(self._bpe_word_safe(w.encode("utf-8")))
        return ids

    def _encode_parts(self, parts):
        """[plain, literal, ..., plain] (see _trusted_split): literals are their control ids, plain text never is."""
        ids = []
        for i, p in enumerate(parts):
            if i % 2:
                ids.append(p.tid)
            elif p:
                ids.extend(self._encode_text(p))
        return ids

    def encode_rendered(self, rendered):
        """Encode a rendered chat template as apply_chat_template does (no special tokens added): its trusted
        control literals are control ids, all other text is plain text (no added-token matching, no protected id)."""
        return self._encode_parts(self._trusted_split(rendered))

    def _bpe_word_safe(self, wb: bytes):
        """The BPE of one pre-tokenized word, never a protected id: when the ordinary merges reach a protected
        token (a mergeable <think> spelled by request text), the word is merged again with every merge into a
        protected token refused (single protected bytes are refused at load, so this always succeeds)."""
        return self._safe_cached(wb) if len(wb) <= _BPE_CACHE_MAX else self._bpe_safe(wb)

    @functools.lru_cache(maxsize=262144)  # noqa: B019 - one tokenizer per process: the cache is the point
    def _safe_cached(self, wb: bytes):
        return self._bpe_safe(wb)

    def _bpe_safe(self, wb):
        ids = self._bpe_word(wb)
        if self.protected_ids.isdisjoint(ids):
            return ids
        ids = self._bpe_merge(wb, self._protected_toks)
        if not self.protected_ids.isdisjoint(ids):  # cannot happen (see _init_controls): never send one
            raise ValueError("the request text cannot be encoded without a control token by this tokenizer")
        return ids

    def _bpe_word(self, wb: bytes):
        return self._bpe_word_cached(wb) if len(wb) <= _BPE_CACHE_MAX else self._bpe_merge(wb, frozenset())

    @functools.lru_cache(maxsize=262144)  # noqa: B019 - one tokenizer per process: the cache is the point
    def _bpe_word_cached(self, wb: bytes):
        return self._bpe_merge(wb, frozenset())

    def _bpe_merge(self, wb: bytes, forbid):
        """tokenizers' BPE of one word (lowest merge rank first, leftmost first among equals; a whole-word vocabulary
        entry first with ignore_merges), never merging into a token of forbid: O(n log n) in the word's length"""
        syms = [self.b2u[b] for b in wb]
        vocab, ranks, n = self.vocab, self.ranks, len(syms)
        whole = "".join(syms)
        if self._ignore_merges and whole in vocab and whole not in forbid:
            return (vocab[whole],)
        nxt, prv = list(range(1, n + 1)), list(range(-1, n - 1))

        def rank(i, j):
            r = ranks.get((syms[i], syms[j]))
            return None if r is None or (forbid and syms[i] + syms[j] in forbid) else r

        heap = [(r, i) for i in range(n - 1) if (r := rank(i, i + 1)) is not None]
        heapq.heapify(heap)
        while heap:
            r, i = heapq.heappop(heap)
            j = nxt[i]
            if syms[i] is None or j >= n or rank(i, j) != r:
                continue  # a pair that merged away or changed
            syms[i] += syms[j]
            syms[j] = None
            nxt[i] = k = nxt[j]
            if k < n:
                prv[k] = i
            if prv[i] >= 0 and (r2 := rank(prv[i], i)) is not None:
                heapq.heappush(heap, (r2, prv[i]))
            if k < n and (r2 := rank(i, k)) is not None:
                heapq.heappush(heap, (r2, i))
        return tuple(vocab[t] for t in syms if t is not None)

    def encode(self, text: str, add_bos: bool = False):
        """a raw prompt (completions): added tokens anywhere, the rest normalized, pre-tokenized and merged"""
        ids = [self.bos_id] if (add_bos and self.bos_id is not None) else []
        parts = self.special_re.split(text) if self.special_re and text else [text]
        for p in parts:
            sp_id = self.added_special.get(p)
            if sp_id is not None:
                ids.append(sp_id)
            elif p:
                for w in self._words(self._normalizer()(p) if self._pre_steps is not None else p):
                    ids.extend(self._bpe_word(w.encode("utf-8")))
        return ids

    def decode_ids(self, ids):
        buf = bytearray()
        for tid in ids:
            if tid in self.special_ids:
                continue
            b = self.id_to_bytes.get(tid)
            if b:
                buf.extend(b)
        return buf.decode("utf-8", errors="replace")

    def render_chat(self, messages, tools=None, add_generation_prompt=True, reasoning_effort="high", extra=None):
        """The chat template over the request (unmodified), as apply_chat_template renders it: the special tokens
        (markup), the template kwargs, the messages, tools and documents. Encode the result with encode_rendered().

        The messages are validated first (_normalize_messages: an unsupported role, a tool call without a function
        name, malformed arguments are a 400, never silently {}), then rendered **as given**, as apply_chat_template
        does - a template that prints a string tool-call argument keeps it verbatim, so the prompt is byte for byte
        the one the model generated the turn with. Only a template that cannot render them so (it raises: the Qwen4
        one does, on arguments that are not a mapping) is given the normalized copy, whose JSON-string arguments are
        objects."""

        def markup(v):  # the special tokens, additional_special_tokens' items too
            return _trusted_token(v) if isinstance(v, str) else [markup(t) for t in v] if isinstance(v, list) else v

        norm = _normalize_messages(messages)  # validation: whichever copy is rendered
        kwargs = {k: markup(v) for k, v in self._special_tokens().items()}
        for k in ("bos_token", "eos_token"):
            kwargs.setdefault(k, _trusted_token(getattr(self, k), self._pinned.get(k)))
        kwargs.update(extra or {})
        kwargs.update(
            messages=messages,
            tools=tools,
            documents=None,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
        )
        tpl = self._template(tools)
        if all(a is b for a, b in zip(norm, messages)):  # nothing to parse: the one render is the only one
            return tpl.render(**kwargs)
        try:
            return tpl.render(**kwargs)
        except (TypeError, AttributeError, jinja2.TemplateError):
            pass
        kwargs["messages"] = norm
        return tpl.render(**kwargs)

    def _special_tokens(self):
        """Transformers' special_tokens_map: the special tokens a chat template sees"""
        return self._special_map

    def _template(self, tools):
        """the chat template apply_chat_template picks: tool_use, given tools, where there is one; else default"""
        tpl = self._named_tpls.get("tool_use") if tools is not None else None
        if tpl is None:
            tpl = self.chat_tpl
        if tpl is None:
            raise ValueError("Model directory has no chat_template.jinja or tokenizer_config.json chat_template")
        return tpl

    def chat_ids(self, request):
        """Prompt ids for a validated chat request: apply_chat_template's, rendered with provenance (request text
        never becomes a control id); no BOS is added, as there (the template prints one where it wants one)."""
        err, effort, _preserve = request_options(request)
        if err:
            raise ValueError(err)
        rendered = self.render_chat(
            request.get("messages", []),
            tools=request["tools"] if _tools_active(request) else None,
            add_generation_prompt=_add_generation_prompt(request),
            reasoning_effort=effort,
            extra=_template_kwargs(request),
        )
        return self.encode_rendered(rendered)


_KEEPS_TEXT = frozenset({"ByteLevel", "Digits", "UnicodeScripts", "Metaspace", "FixedLength"})


def _pre_tokenizer_traits(pre):
    """(whether a step may prepend a space no text holds - a ByteLevel add_prefix_space, a Metaspace prepend -,
    whether a step may drop text - WhitespaceSplit, a Split / Punctuation that removes its matches, a step not known
    to keep every character) of a serialized pre-tokenizer"""
    aps = drops = False
    stack = [pre]
    while stack:
        p = stack.pop()
        if not isinstance(p, dict):
            continue
        kind = p.get("type")
        if kind == "Sequence":
            stack.extend(p.get("pretokenizers") or ())
        elif kind == "ByteLevel":
            aps = aps or p.get("add_prefix_space", True) is not False
        elif kind == "Metaspace":
            aps = aps or p.get("prepend_scheme", "always") != "never"
        elif kind in ("Split", "Punctuation"):
            drops = drops or str(p.get("behavior", "")).lower() == "removed"
        elif kind not in _KEEPS_TEXT:
            drops = True
    return aps, drops


class CheckpointTokenizer(BPETokenizer):
    """Use the local HF template and exact pre-tokenizer for byte-level BPE models."""

    _reconciles = True
    _pre_traits = (False, False)  # (see _pre_tokenizer_traits: the loaded pre-tokenizer's)

    def __init__(self, model_dir):
        self.hf, v5, ref = self._load(model_dir)
        tk = self._rust_tok = getattr(self.hf, "_tokenizer", None)
        # apply_chat_template encodes with neither truncation nor padding (a tokenizer.json may serialize either; a
        # Transformers call with the defaults disables them the same way)
        for off in ("no_truncation", "no_padding"):
            getattr(tk, off, lambda: None)()
        # the serialized tokenizer Transformers loaded (tokenizer_config.json may select a file other than
        # tokenizer.json): its normalizer, pre-tokenizer and merges are the ones plain text is encoded with
        data = json.loads(tk.to_str()) if callable(getattr(tk, "to_str", None)) else None
        super().__init__(model_dir, data)
        self._split_special = bool(getattr(tk, "encode_special_tokens", False))
        self._pre_traits = _pre_tokenizer_traits((data or {}).get("pre_tokenizer"))
        regs, before = _file_registrations(model_dir, _load_json_opt(os.path.join(model_dir, "tokenizer_config.json")))
        self._offsets_tok = self._offsets_copy(tk)
        if self._offsets_tok is not None:
            self._check_history(tk, regs)
        self._reconcile_checkpoint()
        self._fix_sentencepiece_bytes(model_dir)  # (after the last _index(): it rebuilds id_to_bytes)
        if v5 is not None:
            try:
                self._check_v5(v5, before)
            except ValueError as e:
                raise ValueError("incompatible tokenizer: %s; %s" % (e, _OLD_TRANSFORMERS)) from None
            tpl = getattr(self.hf, "chat_template", None)
            for src in (*(tpl.values() if isinstance(tpl, dict) else [tpl]), self.chat_src):
                if isinstance(src, str):  # (refused when it reads a variable only one of 4.x and 5.x binds)
                    self._compile(src)
        if ref is not None:
            self._check_reference(ref)
        max_added = max((len(k) for k in self.added_special), default=32)
        self._prefix_cache = IncrementalPrefixCache(max_added_len=max_added)

    def _check_reference(self, ref):
        """ValueError unless the loaded tokenizer's tables are ref's (the BPE path's reading of a class the installed
        Transformers lacks, see _load): every added token, its id and match flags, the special tokens and BOS /
        EOS"""
        for attr in ("vocab", "added_special", "added_rules", "added_normalized", "special_ids", "eos_ids", "bos_id"):
            if getattr(self, attr) != getattr(ref, attr):
                raise ValueError(
                    "incompatible tokenizer: the installed Transformers has no Qwen3_5Tokenizer and its generic "
                    "tokenizer loads other %s than Transformers 5 does; use Transformers 5" % attr.replace("_", " ")
                )
        mine = {k: v for k, v in self._special_tokens().items() if k != "additional_special_tokens"}
        if mine != {k: v for k, v in ref._special_map.items() if k != "additional_special_tokens"}:
            raise ValueError(
                "incompatible tokenizer: the installed Transformers has no Qwen3_5Tokenizer and its generic "
                "tokenizer binds other special tokens (%r) than Transformers 5 does; use Transformers 5" % (mine,)
            )

    @staticmethod
    def _load(model_dir):
        """(AutoTokenizer's tokenizer, the Transformers 5 special tokens its tables must already hold or None, the
        BPE path's reading its tables must equal or None). TokenizersBackend (Transformers 5's generic tokenizer.json
        class, the name Qwen4's compatibility tokenizer gives) and Qwen3_5Tokenizer (the name 5.x's save_pretrained
        gives a Qwen3.5 checkpoint) are PreTrainedTokenizerFast where the installed Transformers predates them -
        Qwen3_5Tokenizer with its class's default special tokens, the BPE path's emulation of 5.x's rebuild being
        the reference (_check_reference); 5.x's own special tokens (_v5_sources) are then verified on the loaded
        tables (_check_v5), an extra_special_tokens 4.x cannot read (not a mapping) left to that check. A tokenizer
        Transformers fails to load, whatever the exception, is refused (ValueError)."""
        import transformers

        kw = {"local_files_only": True, "trust_remote_code": False}
        tcfg = _load_json_opt(os.path.join(model_dir, "tokenizer_config.json"))
        smap = _load_json_opt(os.path.join(model_dir, _SMAP))  # (both JSON objects, or refused here)
        v5, ref, load = None, None, transformers.AutoTokenizer
        cls = tcfg.get("tokenizer_class")
        cls = cls.removesuffix("Fast") if isinstance(cls, str) else None
        if cls in ("TokenizersBackend", "Qwen3_5Tokenizer") and not hasattr(transformers, cls):
            if cls == "Qwen3_5Tokenizer":
                # Transformers 5's save_pretrained names a Qwen3.5 checkpoint's class so; 5.x rebuilds its backend
                # (Qwen3.5's normalizer and pre-tokenizer, the added tokens in declared-id order, Qwen2's default
                # special tokens): the generic class must load exactly that, which the BPE path's emulation of both
                # versions verifies - its tables are compared once loaded (_check_reference)
                try:
                    ref = BPETokenizer(model_dir)
                except ValueError as e:
                    why = str(e).removeprefix("incompatible tokenizer for the BPE path: ")
                    raise ValueError(
                        "incompatible tokenizer: Transformers %s has no Qwen3_5Tokenizer and its generic tokenizer "
                        "would not load this checkpoint as Transformers 5 does (%s); use Transformers 5"
                        % (transformers.__version__, why.removesuffix("; use --hf-tokenizer"))
                    ) from None
                named = {*tcfg, *({} if "added_tokens_decoder" in tcfg else smap)}
                kw.update((k, v) for k, v in _CLASS_DEFAULTS[cls].items() if k not in named)
            # (Transformers reads special_tokens_map.json only without an added_tokens_decoder)
            sources = _convert_added(tcfg), _smap_tokens({} if "added_tokens_decoder" in tcfg else smap)
            try:
                v5 = _v5_sources(*sources)
            except ValueError as e:
                raise ValueError("incompatible tokenizer: %s; %s" % (e, _OLD_TRANSFORMERS)) from None
            if not isinstance(tcfg.get("extra_special_tokens", {}), dict):
                kw["extra_special_tokens"] = {}
            load = transformers.PreTrainedTokenizerFast
        try:
            return load.from_pretrained(model_dir, **kw), v5, ref
        except Exception as e:  # noqa: BLE001 - any loader failure (a KeyError on a malformed padding, ...)
            raise ValueError(
                "incompatible tokenizer: Transformers %s cannot load it (%s: %s)"
                % (transformers.__version__, type(e).__name__, e)
            ) from None

    def _reconcile_checkpoint(self):
        """The loaded tokenizer is the authority on token ids: its base vocabulary, its added tokens (tokenizers
        renumbers tokenizer.json entries, tokenizer_config.json registers more) with their match rules, and the
        BOS / EOS ids it resolves (special_tokens_map.json among its sources). Encoding, decoding, the output
        parser's ids, the protected set and the backend's id / EOS checks all follow from these tables."""
        hf = self.hf
        tk = self._rust_tok
        gv = getattr(tk, "get_vocab", None)
        base = gv(with_added_tokens=False) if callable(gv) else None
        if isinstance(base, dict) and base:
            self.vocab = base
        dec = getattr(hf, "added_tokens_decoder", None)
        if not isinstance(dec, dict):  # (a refusal like every incompatible tokenizer, not a TypeError)
            raise ValueError("incompatible tokenizer: it does not list its added tokens (added_tokens_decoder)")  # noqa: TRY004
        self.added_ids, self.added_special, self.added_rules, self.special_ids = {}, {}, {}, set()
        self.added_normalized, self._special_set = set(), set()
        for tid in sorted(t for t in dec if isinstance(t, int) and not isinstance(t, bool)):
            at = dec[tid]
            content = getattr(at, "content", None)
            if isinstance(content, str) and content:
                special = getattr(at, "special", True)
                if special:
                    self._special_set.add(content)
                flags = tuple(bool(getattr(at, k, False)) for k in ("lstrip", "rstrip", "single_word"))
                self._register(content, (*flags, bool(getattr(at, "normalized", not special)), bool(special)), tid)
        self._index()

        # BOS / EOS as the tokenizer resolves them: EOS is terminal whichever file names it; a BOS other than the
        # generation metadata's is a control too
        def tok_id(v):
            return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None

        for attr in ("eos_token", "bos_token"):  # the tokenizer's resolution (special_tokens_map.json first)
            v = getattr(hf, attr, None)
            if isinstance(v, str) and v:
                setattr(self, "_cfg_" + attr[:3], v)
        bid, eid = tok_id(getattr(hf, "bos_token_id", None)), tok_id(getattr(hf, "eos_token_id", None))
        self._resolve_bos_eos(bid, () if eid is None else (eid,))
        if bid is not None and bid != self.bos_id:
            self._extra_controls.add(bid)
        self._init_controls()
        self._safe_cached.cache_clear()
        self._bpe_word_cached.cache_clear()
        self.__dict__.pop("_ways", None)

    def _normalizer(self):
        """the loaded tokenizer's normalizer (normalized added tokens are matched after it)"""
        if self._rust_tok is None:
            return super()._normalizer()
        n = getattr(self._rust_tok, "normalizer", None)
        return n.normalize_str if n is not None else _identity

    def _norm_exact(self):
        """A checkpoint normalizes with the loaded tokenizer's own normalizer (_normalizer), so it is exact whatever
        it is - the Prepend("▁") + Replace(" ", "▁") a SentencePiece conversion writes included, which the
        BPE path cannot reproduce. Without a tokenizers Tokenizer to ask, the BPE path's rule stands."""
        return self._rust_tok is not None or super()._norm_exact()

    @staticmethod
    def _offsets_copy(tk):
        """The loaded tokenizer without its post-processor, whose offset trimming would hide the whitespace a token
        was made of (add_special_tokens=False: the same ids), and without truncation or padding (as
        apply_chat_template encodes), for _encode_exact; None when it is not a tokenizers Tokenizer that copies
        exactly. Rebuilt from its serialization, the copy may match added tokens differently (of a shared normalized
        spelling, tokenizers matches the first in its registration order, which the serialization does not keep: a
        token registered special again moves): a copy that does not match every added token's spelling (raw and
        normalized) as the loaded tokenizer does is refused (ValueError)."""
        try:
            from tokenizers import Tokenizer

            d = json.loads(tk.to_str())
            d.update(post_processor=None, truncation=None, padding=None)
            cp = Tokenizer.from_str(json.dumps(d))
            same = cp.get_vocab(with_added_tokens=True) == tk.get_vocab(with_added_tokens=True)
            norm, spellings = tk.normalizer, []
            for at in tk.get_added_tokens_decoder().values():
                spellings.append(at.content)
                if at.normalized and norm is not None:
                    spellings.append(norm.normalize_str(at.content))
            split = tk.encode_special_tokens  # (not serialized: split_special_tokens)
            tk.encode_special_tokens = False  # (the match, before split_special_tokens drops a special one)
            try:
                want = [e.ids for e in tk.encode_batch(spellings, add_special_tokens=False)]
            finally:
                tk.encode_special_tokens = split
            got = [e.ids for e in cp.encode_batch(spellings, add_special_tokens=False)]
            cp.encode_special_tokens = split
        except (AttributeError, ImportError, TypeError, ValueError):
            return None
        if same and got != want:
            raise ValueError(
                "incompatible tokenizer: its serialized form matches added tokens other than the loaded tokenizer "
                "does (another of a shared normalized spelling wins); not supported"
            )
        return cp if same else None

    @staticmethod
    def _check_history(tk, regs):
        """ValueError unless the loaded tokenizer tk matches every added token as its serialized form - the offsets
        copy - does: tokenizers matches a content with the flags of its first special registration (and of each
        later non-special one) but serializes its last, so each registration the checkpoint's files make (regs, see
        _file_registrations) must carry the flags tk reports - normalized under a normalizer (else a markup or
        request spelling only one of them normalizes to the token is matched by one and not the other), special
        with split_special_tokens"""
        final = {at.content: at for at in tk.get_added_tokens_decoder().values()}
        norm, split = tk.normalizer is not None, bool(tk.encode_special_tokens)
        for r in regs:
            f = final.get(r.content)
            if f is not None and (norm and r.normalized != f.normalized or split and r.special != f.special):
                raise ValueError(
                    "incompatible tokenizer: added token %r is registered with other flags than it reports "
                    "(normalized %s, special %s: tokenizers matches it as first registered); not supported"
                    % (r.content, f.normalized, f.special)
                )

    def _exact_markup(self):
        return self.__dict__.get("_offsets_tok") is not None

    @functools.lru_cache(maxsize=65536)  # noqa: B019 - one tokenizer per process: the cache is the point
    def _matches(self, src, tid):
        """whether the loaded tokenizer, on the text src alone, matches the added token tid src normalizes to: its
        flags may not be the ones it matches with (a special token registered again as normalized keeps its first
        registration's matching), so it is asked"""
        tk = self._rust_tok
        if tk is None:
            return self.hf.encode(src, add_special_tokens=False) == [tid]
        return tk.encode_batch([src], add_special_tokens=False)[0].ids == [tid]

    def _norm_winner(self, spelling, lits):
        """the literal the loaded tokenizer matches for a normalized spelling several added tokens share (its matching
        order is not exposed, so it is asked); ValueError when it does not match one of them"""
        tk, ids = self._rust_tok, None
        if callable(getattr(tk, "encode", None)):
            split = tk.encode_special_tokens
            tk.encode_special_tokens = False  # (the match, before split_special_tokens drops a special one)
            try:
                ids = tk.encode(spelling, add_special_tokens=False).ids
            finally:
                tk.encode_special_tokens = split
        for lit in lits:
            if ids == [self._lit_objs[lit].tid]:
                return lit
        raise ValueError(
            "incompatible tokenizer: added tokens %s share the normalized spelling %r and which one the tokenizer "
            "matches cannot be told; not supported" % (", ".join(map(repr, lits)), spelling)
        )

    def _fix_sentencepiece_bytes(self, model_dir):
        """SentencePiece-style vocabularies (decoder Replace "\u2581" -> " ", ByteFallback, Fuse; e.g. Ergo) are not
        byte-level BPE: a piece's bytes are its text with \u2581 as a space, and <0xNN> pieces are raw bytes."""
        try:
            with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
                dec = json.load(f).get("decoder") or {}
        except (OSError, ValueError):
            return
        parts = dec.get("decoders", [dec])
        if not any(d.get("type") == "ByteFallback" for d in parts):
            return
        byte_piece = re.compile(r"<0x([0-9A-Fa-f]{2})>")
        for tid in list(self.id_to_bytes):
            piece = self.hf.convert_ids_to_tokens(tid)
            if piece is None:
                continue
            m = byte_piece.fullmatch(piece)
            self.id_to_bytes[tid] = bytes([int(m.group(1), 16)]) if m else piece.replace("\u2581", " ").encode("utf-8")

    def _encode_rust_with_spans(self, text: str):
        # The Rust batch binding releases the GIL, even for one prompt.
        enc = self._rust_tok.encode_batch([text], add_special_tokens=False)[0]
        _whole(enc)
        return enc.ids, enc.token_to_chars, enc.char_to_token

    def encode(self, text, add_bos=False):
        if not text:
            ids = []
        elif self._rust_tok is not None:
            ids = self._prefix_cache.encode(text, self._encode_rust_with_spans)
        else:
            ids = self.hf.encode(text, add_special_tokens=False)
        if add_bos and self.bos_id is not None and ids[:1] != [self.bos_id]:
            ids.insert(0, self.bos_id)
        return ids

    def _encode_plain(self, text):
        """Plain text (request text among it) with no added-token matching and never a protected id: the
        tokenizer's normalizer, pre-tokenizer and model, each word checked id by id (a normalized "<think>" from
        a fullwidth spelling, or a mergeable control in the base vocabulary, is merged again without it)."""
        if not text:
            return []
        tk = self._rust_tok
        prot = self.protected_ids
        if tk is None:
            ids = self.hf.encode(text, add_special_tokens=False, split_special_tokens=True)
            return ids if prot.isdisjoint(ids) else self._encode_text(text)
        s = tk.normalizer.normalize_str(text) if tk.normalizer is not None else text
        words = tk.pre_tokenizer.pre_tokenize_str(s) if tk.pre_tokenizer is not None else [(s, None)]
        ids = []
        for w, _ in words:
            wid = [t.id for t in tk.model.tokenize(w)]
            if not prot.isdisjoint(wid):
                try:  # a byte-level word: its bytes, merged with merges into protected tokens refused
                    wb = bytes(self.u2b[c] for c in w)
                except KeyError:
                    raise ValueError(
                        "the request text cannot be encoded without a control token by this tokenizer"
                    ) from None
                wid = self._bpe_word_safe(wb)
            ids.extend(wid)
        return ids

    def _verified(self, ids, parts):
        """True when ids are exactly parts' shape: the protected ids are the trusted literals' ids, in order, and
        the ids between two of them decode to exactly the plain text between those literals (so no protected id
        stands for request text, whatever the normalizer or the merges did)."""
        prot = self.protected_ids
        idx = [i for i, t in enumerate(ids) if t in prot]
        if len(idx) != len(parts) // 2:
            return False
        get = self.id_to_bytes.__getitem__
        prev = 0
        try:
            for k, i in enumerate(idx):
                if ids[i] != parts[2 * k + 1].tid:
                    return False
                if b"".join(map(get, ids[prev:i])) != parts[2 * k].encode("utf-8", "surrogatepass"):
                    return False
                prev = i + 1
            return b"".join(map(get, ids[prev:])) == parts[-1].encode("utf-8", "surrogatepass")
        except KeyError:
            return False

    def encode_rendered(self, rendered):
        return self._encode_checked(rendered)

    def _encode_checked(self, rendered):
        """The checkpoint's own encoding of the whole text (and its prefix cache) when it is verifiably the
        predicted literals (_trusted_split) and nothing else as controls (_verified, on the ids it returns, cached
        or not); else the exact encoding of _encode_exact (or, with no offsets copy, each plain part on its own with
        no added-token matching and no protected id)."""
        tm = self._trusted_matches(rendered)
        parts = self._trusted_split(rendered, tm)
        plain = "".join(parts)
        lits = parts[1::2]
        # request text that spells an added literal outright never takes the whole-text path (it could not verify),
        # nor does a pinned BOS / EOS string (the tokenizer knows nothing of it), nor text the normalizer changes
        whole = (
            all(p is self._lit_objs.get(p) for p in lits)
            and (self.lit_re is None or len(self.lit_re.findall(plain)) == len(lits))
            and self._normalizer()(plain) == plain
        )
        ids = self.encode(plain) if whole else None
        if ids is None or not self._verified(ids, parts):
            if self._exact_markup():
                return self._encode_exact(rendered, tm)
            ids = []  # (no offsets copy: no ordinary-vocabulary alias is markup, see _init_controls)
            for i, p in enumerate(parts):
                if i % 2:
                    ids.append(p.tid)
                elif p:
                    ids.extend(self._encode_plain(p))
        return ids

    def _encode_exact(self, rendered, tm):
        """The loaded tokenizer's own encoding of the rendered text (each pinned BOS / EOS string its id, the text
        between them encoded on its own, as around an added token), except where a protected token is not template
        markup alone. A protected token is markup when it is a predicted added literal (_trusted_matches: an added
        token the tokenizer matched in trusted text, the whitespace it strips included), or when its characters lie
        in one trusted span together with every character normalization may have folded into them (up to the stable
        boundaries around them: a request combining accent NFC composed into it, omitted from the token's offsets,
        is not markup) - a protected base-vocabulary entry the merges made (a mergeable <think>, a secondary EOS),
        or the added token the tokenizer matched where the prediction named another of the same normalized
        spelling. Anything else - request text spelling an added token, a merge or composition across the boundary,
        an added token whose match took request text - is re-encoded with the tokens around it that share its
        characters and the predicted literals it cuts into, those literals kept and the rest plain text
        (_region_ids). Everywhere else this is exactly the tokenizer's encoding, so markup is a control precisely
        where the tokenizer makes it one in context."""
        text, spans, matches = tm
        ctx = (text, spans, [a for a, _ in spans], matches, [m[0] for m in matches])
        pred = {(lo, hi): lit.tid for lo, _a, _b, hi, lit in matches}
        ids, seg = [], 0
        for x, y, tid in (*(rendered.pins if type(rendered) is _Trusted else ()), (len(text), len(text), None)):
            if seg < x:
                ids += self._exact_segment(ctx, pred, seg, x)
            if tid is not None:
                ids.append(tid)
            seg = y
        return ids

    def _exact_segment(self, ctx, pred, x, y):
        """the ids of text[x:y] (see _encode_exact); ValueError, should the offsets copy encode it otherwise than the
        loaded tokenizer (its added tokens matched with other rules: refused at load, see _check_history), whose
        markup it could not then tell. Which characters a token is made of is traced (_sources), never read from
        the tokenizer's offsets alone: through normalization those may give a request character the provenance of
        the trusted one it was composed with (NFC then NFD hands a request accent the offsets of markup "e")."""
        text, spans, starts, matches, mstarts = ctx
        seg = [text[x:y]]
        enc = self._offsets_tok.encode_batch(seg, add_special_tokens=False)[0]
        _whole(enc)
        got, prot = enc.ids, self.protected_ids
        if got != self._rust_tok.encode_batch(seg, add_special_tokens=False)[0].ids:
            raise ValueError("this tokenizer's serialized form encodes the prompt otherwise; not supported")
        if prot.isdisjoint(got):
            return got
        src = self._sources(text, x, y, got, enc.offsets)

        def markup(i):  # a predicted literal, or the tokenizer's own token made of trusted characters only
            a, b = src[i]
            if pred.get((a, b)) == got[i]:
                return True
            k = bisect.bisect_right(starts, a) - 1
            return a < b and k >= 0 and spans[k][1] >= b

        def cut(p):  # the predicted literal p lies strictly inside (None: none)
            k = bisect.bisect_left(mstarts, p) - 1
            return matches[k] if k >= 0 and matches[k][3] > p else None

        # what is re-encoded: [first token, last token, start, end], the tokens sharing characters with a protected
        # token that is not markup (a merge or a composition across the boundary, request text spelling an added
        # token) and the predicted literals they cut into; its ends are where no token or normalization unit
        # crosses, never past a trusted token that does not share characters with it
        regions = []
        for i in (i for i, t in enumerate(got) if t in prot):
            if regions and i <= regions[-1][1] or markup(i):
                continue
            lo, hi, (a, b) = i, i, src[i]
            while True:
                if regions and (lo <= regions[-1][1] or a < regions[-1][3]):
                    lo, _, a0, b0 = regions.pop()
                    a, b = min(a, a0), max(b, b0)
                was = (lo, hi, a, b)
                m = cut(a)  # a predicted literal the region cuts into is re-encoded whole, as that literal
                if m is not None:
                    a = m[0]
                m = cut(b)
                if m is not None:
                    b = m[3]
                while lo > 0 and src[lo - 1][1] > a:
                    lo -= 1
                    a = min(a, src[lo][0])
                while hi + 1 < len(got) and src[hi + 1][0] < b:
                    hi += 1
                    b = max(b, src[hi][1])
                if (lo, hi, a, b) == was:
                    break
            regions.append([lo, hi, a, b])
        ids, k = [], 0
        for lo, hi, a, b in regions:
            ids += got[k:lo]
            ids += self._region_ids(ctx, a, b)
            k = hi + 1
        return ids + got[k:]

    def _raw_added(self, tid, a, b, text):
        """whether token tid at offsets [a, b) is a non-normalized added token matched on the raw text there (its
        offsets exact: matched before normalization), the whitespace an lstrip / rstrip one consumes included"""
        content = self.added_ids.get(tid)
        if content is None or tid in self.added_normalized or self._split_special and tid in self.special_ids:
            return False
        t = text[a:b]
        if t == content:
            return True
        ls, rs = self.added_rules.get(tid, (False, False, False))[:2]
        p = 0
        while True:
            if t.startswith(content, p) and (
                rs and not t[p + len(content) :].strip(_RUST_WS) or p + len(content) == len(t)
            ):
                return True
            if not (ls and p < len(t) and t[p] in _RUST_WS):
                return False
            p += 1

    def _sources(self, text, x, y, ids, offsets):
        """[(a, b)]: the characters of text each token of text[x:y] (ids, the tokenizer's offsets) is made of. A
        non-normalized added token is its offsets (matched on the raw text); the text between those is normalized
        on its own (as tokenizers normalizes each piece), and each other token is the bytes it takes of that
        normalized text, traced to the whole units (_NormMap) they come from - characters normalization combined
        are one unit, so a token holding any part of a unit holds all of its source. Should the tokens not spell
        the normalized piece (a normalizer or pre-tokenizer this does not follow), each of them is the whole piece."""
        offs = [(a + x, b + x) for a, b in offsets]
        if self._rust_tok.normalizer is None:
            return offs
        raw = [self._raw_added(t, *o, text) for t, o in zip(ids, offs)]
        out, i, pos, n = [None] * len(ids), 0, x, len(ids)
        while i < n:
            if raw[i]:
                out[i] = offs[i]
                pos = offs[i][1]
                i += 1
                continue
            j = i
            while j < n and not raw[j]:
                j += 1
            end = offs[j][0] if j < n else y
            self._trace_piece(text, pos, max(pos, end), ids, i, j, out)
            pos, i = max(pos, end), j
        return out

    def _trace_piece(self, text, a0, a1, ids, i, j, out):
        """out[i:j] = the source characters of tokens ids[i:j], which encode the piece text[a0:a1] (see _sources)"""
        norm = self._normalizer()
        nm = _NormMap(norm, self._norm_forms, text, a0, a1)
        nb = nm.n.encode("utf-8", "surrogatepass")
        toks = [self.id_to_bytes.get(t, b"") for t in ids[i:j]]
        aps, drops = self._pre_traits
        if not aps and not drops and self.added_ids.keys().isdisjoint(ids[i:j]) and b"".join(toks) == nb:
            bpos = list(itertools.accumulate(map(len, toks), initial=0))  # (the only way base tokens spell nb)
            rng = list(itertools.pairwise(bpos))
        else:
            rng = self._walk_piece(nb, ids[i:j], self._dropped(nm.n) if drops else frozenset())
            if rng is None:
                out[i:j] = [(a0, a1)] * (j - i)
                return
        if nm.n.isascii():

            def char(p):
                return p

            def char_end(q):
                return q
        else:
            cb = list(itertools.accumulate((len(c.encode("utf-8", "surrogatepass")) for c in nm.n), initial=0))

            def char(p):  # the character byte p lies in
                return bisect.bisect_right(cb, p) - 1

            def char_end(q):  # the end of the character byte q - 1 lies in
                return bisect.bisect_left(cb, q)

        out[i:j] = [nm.span(char(p), char_end(q)) if q > p else nm.span(char(p), char(p)) for p, q in rng]

    def _dropped(self, ns):
        """the byte positions of the normalized piece ns the pre-tokenizer may drop (it has a step that removes
        text): those of the characters its own pre-tokenization of ns leaves out, and every whitespace character
        (pre-tokenized between added tokens, a run may split otherwise)"""
        covered = bytearray(len(ns))
        for _, (a, b) in self._rust_tok.pre_tokenizer.pre_tokenize_str(ns):
            covered[a:b] = b"\x01" * (b - a)
        out, pos = set(), 0
        for k, c in enumerate(ns):
            n = len(c.encode("utf-8", "surrogatepass"))
            if not covered[k] or c in _RUST_WS:
                out.update(range(pos, pos + n))
            pos += n
        return out

    def _token_ways(self, tid):
        """how token tid can spell bytes of a normalized piece: ([its byte-level bytes as the model makes it -
        without the leading space, too, when a ByteLevel add_prefix_space may have prepended one no text holds],
        (lstrip, normalized spelling, rstrip) when the tokenizer can match it there as a normalized added token,
        else None)"""
        ways = self.__dict__.setdefault("_ways", {})
        got = ways.get(tid)
        if got is None:
            plain, added = [], None
            base = self._base_tok.get(tid)
            if base is not None:
                try:
                    bb = bytes(self.u2b[c] for c in base)
                except KeyError:
                    bb = base.encode("utf-8", "surrogatepass")
                plain.append(bb)
                if self._pre_traits[0] and bb[:1] == b" ":
                    plain.append(bb[1:])
            content = self.added_ids.get(tid)
            if content and tid in self.added_normalized and not (self._split_special and tid in self.special_ids):
                ls, rs = self.added_rules.get(tid, (False, False, False))[:2]
                spelled = self._normalizer()(content).encode("utf-8", "surrogatepass")
                if spelled:
                    added = (ls, spelled, rs)
            got = ways[tid] = (plain, added)
        return got

    def _walk_piece(self, nb, ids, drop):
        """[(p, q)]: the bytes of the normalized piece nb each token of ids may take, over every way the tokens can
        spell it (the hull of them, so a token is never given fewer characters than it may hold; None: no way). A
        token the model made is its byte-level bytes where it lies - an added token's strip rules do not apply to
        it, its leading space is no byte of nb only where a ByteLevel add_prefix_space may have prepended it; a
        normalized added token the tokenizer matched there is its normalized spelling with the whitespace an lstrip
        one takes before its leftmost match and an rstrip one after it (_token_ways); bytes the pre-tokenizer
        drops (drop) are no token's."""
        m = len(nb)
        dend = list(range(m + 1))  # dend[p]: the end of the droppable bytes from p
        for p in sorted(drop, reverse=True):
            if p < m:
                dend[p] = dend[p + 1]
        ws = tuple(c.encode() for c in _RUST_WS)

        def space(p):  # the whitespace character at p (None: none)
            return next((w for w in ws if nb.startswith(w, p)), None)

        ways = self.__dict__.get("_ways", {})

        def ends(q, way):  # where token way can end when it starts at q
            plain, added = way
            out = [q + len(b) for b in plain if nb.startswith(b, q)]
            if added is not None:
                ls, spelled, rs = added
                a = q
                while not nb.startswith(spelled, a):  # (lstrip: the whitespace before its leftmost match)
                    w = space(a) if ls else None
                    if w is None:
                        return out
                    a += len(w)
                e = a + len(spelled)
                while rs and (w := space(e)) is not None:
                    e += len(w)
                out.append(e)
            return out

        # one way at a time while there is just one (the common case: no byte dropped, no choice), then every way
        n, k, p, head = len(ids), 0, 0, []
        while k < n and not drop:
            got = ends(p, ways.get(ids[k]) or self._token_ways(ids[k]))
            if len(got) != 1:
                if not got:
                    return None
                break
            head.append((p, got[0]))
            p, k = got[0], k + 1
        layer, edges = (p,), []
        for tid in ids[k:]:
            way = ways.get(tid) or self._token_ways(tid)
            ek = [(p, q, e) for p in layer for q in range(p, dend[p] + 1) for e in ends(q, way)]
            if not ek:
                return None
            layer = {e for _, _, e in ek}
            edges.append(ek)
        good = {e for e in layer if dend[e] == m}
        rng = [None] * len(edges)
        for j in range(len(edges) - 1, -1, -1):
            ok = [(p, q, e) for p, q, e in edges[j] if e in good]
            if not ok:
                return None
            rng[j] = (min(q for _, q, _ in ok), max(e for _, _, e in ok))
            good = {p for p, _, _ in ok}
        return head + rng

    def _region_ids(self, ctx, a, b):
        """text[a:b] as [plain, literal, ..., plain]: the predicted literals wholly inside it, plain text around them"""
        text, _, _, matches, mstarts = ctx
        ids, pos, k = [], a, bisect.bisect_left(mstarts, a)
        while k < len(matches) and matches[k][3] <= b:
            lo, _x, _y, hi, lit = matches[k]
            ids += self._encode_plain(text[pos:lo])
            ids.append(lit.tid)
            pos, k = hi, k + 1
        return ids + self._encode_plain(text[pos:b])

    def _template(self, tools):
        """The checkpoint's chat template (the tokenizer's own, as apply_chat_template picks it, else the model
        directory's), compiled under provenance tracking in Transformers' environment settings."""
        src = getattr(self.hf, "chat_template", None)
        if isinstance(src, dict):  # named templates: apply_chat_template's choice
            src = src.get("tool_use") if tools is not None and "tool_use" in src else src.get("default")
        if not isinstance(src, str):
            src = self.chat_src
        if src is None:
            raise ValueError("Model directory has no chat_template.jinja or tokenizer_config.json chat_template")
        cached = self.__dict__.get("_hf_tpl")
        if cached is None or cached[0] != src:
            cached = (src, self._compile(src))
            self._hf_tpl = cached
        return cached[1]

    def _special_tokens(self):
        stm = getattr(self.hf, "special_tokens_map", None)
        return stm if isinstance(stm, dict) else {}


def _tools_active(req):
    return bool(req.get("tools")) and req.get("tool_choice") != "none"


def _template_kwargs(req):
    """The allowed chat_template_kwargs (TEMPLATE_KWARGS; validation rejects other keys and disagreements) plus
    top-level enable_thinking / preserve_thinking. reasoning_effort is passed resolved, separately."""
    kw = {k: v for k, v in (req.get("chat_template_kwargs") or {}).items() if k in TEMPLATE_KWARGS and v is not None}
    for k in ("enable_thinking", "preserve_thinking"):
        if req.get(k) is not None:
            kw[k] = req[k]
    kw.pop("reasoning_effort", None)
    return kw


def _add_generation_prompt(req):
    v = req.get("add_generation_prompt", True)
    if not isinstance(v, bool):
        raise ValueError("add_generation_prompt must be a boolean")  # noqa: TRY004 - a 400
    return v


def _special_id(tok, text):
    tid = getattr(tok, "added_special", {}).get(text)
    if tid is None:
        tid = getattr(tok, "vocab", {}).get(text)
    return -1 if tid is None else int(tid)


def _chat_tool_parser(tok, req, prompt_ids):
    """PlasmToolParser for one chat request: starts in reasoning when the prompt ends inside an open <think>."""
    ids = {
        "think": _special_id(tok, "<think>"),
        "think_end": _special_id(tok, "</think>"),
        "tool_call": _special_id(tok, "<tool_call>"),
        "tool_call_end": _special_id(tok, "</tool_call>"),
    }
    if all(v < 0 for v in ids.values()):
        return None  # no reasoning / tool call tokens in this vocabulary: plain text
    # the prompt ends inside reasoning when its last reasoning token opens it, whatever follows (whitespace an
    # rstrip did not take, a prefill)
    open_think = False
    if ids["think"] >= 0:
        for tid in reversed(prompt_ids):
            if tid == ids["think_end"]:
                break
            if tid == ids["think"]:
                open_think = True
                break
    return make_tool_parser(
        ids,
        open_think,
        _tools_active(req),
        max_calls=1 if req.get("parallel_tool_calls") is False else 0,
        tools=req.get("tools") if _tools_active(req) else None,
    )


MAX_REQUEST_BODY = 64 << 20  # bytes, as the native front
_MAX_LENGTH_DIGITS = 20  # a longer Content-Length is a 400 before int() sees it
_HTTP_TOKEN_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_HTTP_BAD_VALUE_RE = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")  # CR / LF (folded lines), NUL and other controls
# one raw header line: a token, a colon, a value of visible octets, SP / HTAB and obs-text, then CRLF
# the request line, as the native front takes it: a token method, one SP, a request-target of visible ASCII (no
# control, space, DEL or non-ASCII octet: 0x1c, 0x85 and 0xa0 are whitespace to str.split), one SP, HTTP/1.0 or
# HTTP/1.1, CRLF
_HTTP_REQUEST_LINE_RE = re.compile(rb"[!#$%&'*+\-.^_`|~0-9A-Za-z]+ [\x21-\x7e]+ HTTP/1\.[01]\r\n")
_HTTP_RAW_FIELD_RE = re.compile(rb"([!#$%&'*+\-.^_`|~0-9A-Za-z]+):([^\x00-\x08\x0a-\x1f\x7f]*)\r\n")


class _HeaderRecorder:
    """The connection's reader during parse_request: keeps the raw header lines http.client.parse_headers reads
    (its parser treats a bare CR as a line break, so framing is judged on the raw bytes, never the parsed result)."""

    def __init__(self, f):
        self._f = f
        self.lines = []

    def readline(self, *a):
        line = self._f.readline(*a)
        self.lines.append(line)
        return line

    def __getattr__(self, name):
        return getattr(self._f, name)


class ProxyServer(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        addr,
        handler_cls,
        tok: BPETokenizer,
        model_name: str,
        backend_host: str,
        backend_port: int,
        backend_timeout: int = 1800,
    ):
        super().__init__(addr, handler_cls)
        self.tok = tok
        self.model_name = model_name
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.backend_timeout = backend_timeout
        self.gen_defaults = {}


class ProxyHandler(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True  # Send each SSE token without waiting for a delayed ACK.
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj, extra_headers=None):
        raw = _json_dumps_bytes(obj)
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def parse_request(self):
        """Request framing, checked once for every method and path before routing (a bad frame is answered and the
        connection closed: the next request's start is unknown). The raw request line and header lines are kept
        while the base class parses them."""
        self._clen = None
        self._raw_fields = None
        if not _HTTP_REQUEST_LINE_RE.fullmatch(getattr(self, "raw_requestline", b"")):
            # judged on the raw bytes before the base class splits the line on any whitespace (and before it
            # reads the headers or sends 100 Continue): never routed
            self.command, self.request_version, self.requestline = None, "HTTP/1.1", ""
            self.close_connection = True
            self._send_json(400, {"error": "bad request line"}, {"Connection": "close"})
            return False
        rec = _HeaderRecorder(self.rfile)
        self.rfile = rec
        try:
            ok = super().parse_request()
        finally:
            self.rfile = rec._f
        self._raw_fields = rec.lines
        return ok and (self._clen is not None or self._check_framing())

    def handle_expect_100(self):
        self._raw_fields = self.rfile.lines  # still the recorder: judge the frame before any 100 Continue
        return self._check_framing() and super().handle_expect_100()

    def _check_framing(self):
        self._clen = None
        err = self._framing_error()
        if err:
            code, msg = err
            self.close_connection = True
            self._send_json(code, {"error": msg}, {"Connection": "close"})
            return False
        return True

    def _raw_items(self):
        """(name, value) of every raw header line, or None when a line is not one field: a bare CR or LF, a line
        not ending in CRLF (or a header block cut short), a folded line, a field name that is not a token, a
        control character in a value."""
        lines = self._raw_fields
        rl = getattr(self, "raw_requestline", b"")
        if not rl.endswith(b"\r\n") or b"\r" in rl[:-2] or not lines or lines[-1] != b"\r\n":
            return None
        items = []
        for line in lines[:-1]:
            m = _HTTP_RAW_FIELD_RE.fullmatch(line)
            if m is None:
                return None
            items.append((m.group(1).decode("ascii"), m.group(2).decode("latin-1").strip(" \t")))
        return items

    def _framing_error(self):
        """None (self._clen set), or (status, message). Header lines that are not exactly one field (see
        _raw_items), Transfer-Encoding, more than one Content-Length, and a Content-Length that is not decimal
        digits are 400s; one beyond MAX_REQUEST_BODY is a 413. The digit count is bounded before int()."""
        if getattr(self, "_raw_fields", None) is not None:
            items = self._raw_items()
            if items is None:
                return 400, "malformed header fields"
        else:  # a test driving a handler directly: an http.client.HTTPMessage or a plain mapping
            h = self.headers
            if getattr(h, "defects", None) or (hasattr(h, "get_payload") and h.get_payload()):
                return 400, "malformed header fields"
            items = list(h.raw_items() if hasattr(h, "raw_items") else h.items())
            for name, value in items:
                if not _HTTP_TOKEN_RE.fullmatch(name) or _HTTP_BAD_VALUE_RE.search(value):
                    return 400, "malformed header fields"
        lens = [v for k, v in items if k.lower() == "content-length"]
        if any(k.lower() == "transfer-encoding" for k, _ in items):
            return 400, "both Transfer-Encoding and Content-Length" if lens else "Transfer-Encoding is not supported"
        if len(lens) > 1:
            return 400, "more than one Content-Length"
        self._clen = 0
        if lens:
            v = lens[0].strip(" \t")
            if not (v.isascii() and v.isdigit()) or len(v) > _MAX_LENGTH_DIGITS:
                return 400, "bad Content-Length"
            n = int(v)
            if n > MAX_REQUEST_BODY:
                return 413, "request body too large (at most %d bytes)" % MAX_REQUEST_BODY
            self._clen = n
        return None

    def _body(self):
        """The request body, read on every route so that it is never taken as the next request; None after a
        framing error or a body cut short by EOF (both answered, and the connection closed) - never routed."""
        if getattr(self, "_clen", None) is None and not self._check_framing():
            return None
        if self._clen <= 0:
            return b""
        body = self.rfile.read(self._clen)
        if len(body) != self._clen:
            self.close_connection = True
            self._send_json(400, {"error": "request body shorter than Content-Length"}, {"Connection": "close"})
            return None
        return body

    def _passthrough(self, method, body):
        conn = http.client.HTTPConnection(self.server.backend_host, self.server.backend_port, timeout=120)
        try:
            conn.request(method, self.path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = resp.read()
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        finally:
            conn.close()

    def do_GET(self):
        body = self._body()
        if body is None:
            return
        if self.path.startswith("/v1/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.model_name,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "amd-plasm",
                        }
                    ],
                },
            )
            return
        self._passthrough("GET", body)

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        body = self._body()
        if body is None:
            return
        if path in ("/flush_cache", "/shutdown"):
            self._passthrough("POST", body)
            return
        if path not in ("/v1/completions", "/v1/chat/completions"):
            self._send_json(404, {"error": f"Unknown endpoint {path}"})
            return

        is_chat = path == "/v1/chat/completions"
        # Tool arguments can contain integers beyond the 64-bit range: json keeps them exact (Python ints).
        try:
            req_obj = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            self._send_json(400, {"error": "invalid JSON body: %s" % e})
            return
        if not isinstance(req_obj, dict):
            self._send_json(400, {"error": "body must be a JSON object"})
            return
        max_param = "max_completion_tokens" if req_obj.get("max_completion_tokens") is not None else "max_tokens"
        try:
            opts = _request_scalars(req_obj, self.server.gen_defaults)
        except _ContextLengthExceeded as e:
            error = {
                "message": str(e),
                "type": "invalid_request_error",
                "param": max_param,
                "code": "context_length_exceeded",
            }
            self._send_json(400, {"error": error})
            return
        except (ValueError, TypeError, OverflowError) as e:
            self._send_json(400, {"error": str(e)})
            return
        model, max_tokens, stream, ignore_eos, temperature, top_p, seed, include_usage = opts
        model = model or self.server.model_name

        tok = self.server.tok
        if is_chat:
            try:
                tc_err = validate_tool_request(req_obj)
            except (ValueError, TypeError, OverflowError, RecursionError) as e:
                tc_err = str(e) or "invalid request"
            if tc_err:
                self._send_json(400, {"error": tc_err})
                return

        # Encode prompt -> BPE token IDs
        try:
            if req_obj.get("prompt_token_ids"):
                ptids = req_obj["prompt_token_ids"]
                nv, assigned = _vocab_size(tok), _vocab_ids(tok)
                if not isinstance(ptids, list) or not all(_token_id_ok(x, nv, assigned) for x in ptids):
                    raise ValueError("prompt_token_ids must be a list of token ids in the vocabulary range")
                prompt_ids = list(ptids)
            elif is_chat:
                prompt_ids = tok.chat_ids(req_obj)
            else:
                prompt = req_obj.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                prompt_ids = tok.encode(str(prompt), add_bos=True)
        except (ValueError, TypeError, OverflowError, RecursionError, jinja2.TemplateError) as e:
            self._send_json(400, {"error": str(e)})
            return

        try:
            be_body = _json_dumps_bytes(
                {
                    "model": model,
                    "prompt_token_ids": prompt_ids,
                    "max_tokens": max_tokens,
                    "stream": True,
                    "ignore_eos": ignore_eos,
                    "temperature": temperature,
                    "top_p": top_p,
                    **({"seed": seed} if seed is not None else {}),
                }
            )
        except (ValueError, TypeError, OverflowError) as e:  # e.g. orjson and an integer beyond 64 bits
            self._send_json(400, {"error": "request values out of range: %s" % e})
            return

        conn = http.client.HTTPConnection(
            self.server.backend_host, self.server.backend_port, timeout=self.server.backend_timeout
        )
        try:
            try:
                conn.connect()
                if conn.sock is not None:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.request("POST", "/v1/completions", body=be_body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as e:
                self._send_json(502, {"error": "backend unavailable: %s" % e})
                return
            if resp.status != 200:
                # Surface admission failures before sending a successful SSE header.
                body = resp.read()
                if resp.status == 400 and b"context_length_exceeded" in body:
                    # The token backend sees prompt_token_ids and max_tokens on both routes.
                    try:
                        data = _json_loads(body)
                    except (ValueError, RecursionError):
                        data = None
                    error = data.get("error") if isinstance(data, dict) else None
                    if isinstance(error, dict) and error.get("code") == "context_length_exceeded":
                        if error.get("param") == "prompt_token_ids" and not req_obj.get("prompt_token_ids"):
                            error["param"] = "messages" if is_chat else "prompt"
                        elif error.get("param") == "max_tokens":
                            error["param"] = max_param
                        body = _json_dumps_bytes(data)
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            radix_hits = int(resp.getheader("X-Plasm-Radix-Hit-Tokens") or "0")
            req_id = ("chatcmpl-" if is_chat else "cmpl-") + uuid.uuid4().hex[:16]
            created = int(time.time())
            events = _backend_tokens(resp, tok, ignore_eos)

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Plasm-Radix-Hit-Tokens", str(radix_hits))
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_sse(payload: bytes | str):
                    pl_b = payload if isinstance(payload, bytes) else payload.encode("utf-8")
                    chunk = b"data: " + pl_b + b"\n\n"
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()

                def end_stream():
                    send_sse(b"[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()

                utf8_dec = codecs.getincrementaldecoder("utf-8")("replace")
                comp_toks = 0
                first_chunk = True
                tp = _chat_tool_parser(tok, req_obj, prompt_ids) if is_chat else None

                def chat_chunk(delta, finish=None):
                    return {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }

                def send_parsed():
                    r_d, c_d, calls = tp.take()
                    if r_d:
                        send_sse(_json_dumps_bytes(chat_chunk({"reasoning_content": r_d})))
                    if c_d:
                        send_sse(_json_dumps_bytes(chat_chunk({"content": c_d})))
                    if calls:
                        send_sse(_json_dumps_bytes(chat_chunk({"tool_calls": calls})))

                if tp is not None:
                    send_sse(_json_dumps_bytes(chat_chunk({"role": "assistant", "content": ""})))
                    first_chunk = False

                try:
                    for step in events:
                        comp_toks += len(step.ids)
                        step_bytes = bytearray()
                        for tid in step.ids:
                            b = b"" if tid in tok.special_ids else (tok.id_to_bytes.get(tid) or b"")
                            if tp is not None:
                                tp.feed(tid, b)
                            elif b:
                                step_bytes.extend(b)
                        if tp is not None:
                            send_parsed()
                            continue
                        piece = utf8_dec.decode(bytes(step_bytes)) if step_bytes else ""
                        if piece or first_chunk:
                            first_chunk = False
                            if is_chat:
                                delta = (
                                    {"role": "assistant", "content": piece}
                                    if comp_toks <= 8 and not piece
                                    else {"content": piece}
                                )
                                chunk_obj = chat_chunk(delta)
                            else:
                                chunk_obj = {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model,
                                    "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                                }
                            send_sse(_json_dumps_bytes(chunk_obj))
                except BackendError as e:
                    # The response is already a 200 stream: report the failure as an error event, never as a
                    # normal finish (a completed tool call before the failure is not a successful turn).
                    send_sse(_json_dumps_bytes({"error": {"message": str(e), "type": "server_error"}}))
                    end_stream()
                    return
                finish_reason = events.finish_reason

                if tp is not None:
                    tp.finish(finish_reason == "length")
                    send_parsed()
                    finish_reason = tp.finish_reason
                    fin_choice = {"index": 0, "delta": {}, "finish_reason": finish_reason}
                    if tp.truncated:
                        fin_choice["truncated_tool_call"] = True
                else:
                    tail = utf8_dec.decode(b"", final=True)
                    fin_choice = (
                        {"index": 0, "delta": {"content": tail} if tail else {}, "finish_reason": finish_reason}
                        if is_chat
                        else {"index": 0, "text": tail, "finish_reason": finish_reason}
                    )
                obj_name = "chat.completion.chunk" if is_chat else "text_completion"
                head = {"id": req_id, "object": obj_name, "created": created, "model": model}
                # stream_options.include_usage true: the finish chunk, then a usage chunk with no choices (the
                # OpenAI-style order); false: no usage; not given: the usage rides on the finish chunk, as it always
                # has. Then [DONE]. The native front does the same.
                usage = _usage(len(prompt_ids), comp_toks, radix_hits)
                if include_usage is None:
                    send_sse(_json_dumps_bytes({**head, "choices": [fin_choice], "usage": usage}))
                else:
                    send_sse(_json_dumps_bytes({**head, "choices": [fin_choice]}))
                    if include_usage:
                        send_sse(_json_dumps_bytes({**head, "choices": [], "usage": usage}))
                end_stream()
            else:
                gen_ids = []
                try:
                    for step in events:
                        gen_ids.extend(step.ids)
                except BackendError as e:
                    self._send_json(502, {"error": str(e)})
                    return
                finish_reason = events.finish_reason

                choice_extra = {}
                if is_chat:
                    tp = _chat_tool_parser(tok, req_obj, prompt_ids)
                if is_chat and tp is not None:
                    for tid in gen_ids:
                        tp.feed(tid, b"" if tid in tok.special_ids else (tok.id_to_bytes.get(tid) or b""))
                    tp.finish(finish_reason == "length")
                    reasoning, full_text, calls = tp.take()
                    finish_reason = tp.finish_reason
                    message = {"role": "assistant", "content": full_text if (full_text or not calls) else None}
                    if reasoning:
                        message["reasoning_content"] = reasoning
                    if calls:
                        message["tool_calls"] = calls
                    if tp.truncated:
                        choice_extra["truncated_tool_call"] = True
                else:
                    full_text = tok.decode_ids(gen_ids)
                    message = {"role": "assistant", "content": full_text}
                usage = _usage(len(prompt_ids), len(gen_ids), radix_hits)
                if is_chat:
                    out_obj = {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason, **choice_extra}],
                        "usage": usage,
                    }
                else:
                    out_obj = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "text": full_text, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                self._send_json(200, out_obj, {"X-Plasm-Radix-Hit-Tokens": str(radix_hits)})
        finally:
            conn.close()


MAX_TOKEN_ID = 0x7FFFFFFF  # token ids and counts cross the backend and ctypes as int32


def _vocab_size(tok):
    """the id bound of tok (None: unknown, then only the int32 range applies)"""
    n = getattr(tok, "n_vocab", None)
    return n if isinstance(n, int) and n > 0 else None


def _vocab_ids(tok):
    """the assigned ids of tok (a sparse vocabulary has holes below its bound), or None when unknown"""
    ids = getattr(tok, "id_to_tok", None)
    return ids if isinstance(ids, dict) and ids else None


def _token_id_ok(tid, n_vocab, assigned=None):
    return (
        type(tid) is int
        and 0 <= tid <= MAX_TOKEN_ID
        and (n_vocab is None or tid < n_vocab)
        and (assigned is None or tid in assigned)
    )


_USAGE_COUNTS = ("prompt_tokens", "completion_tokens", "total_tokens", "radix_hit_tokens")


def _usage_only_ok(obj):
    """a genuine usage-only event: a usage object with at least one count, every count a non-negative integer"""
    u = obj.get("usage")
    if not isinstance(u, dict):
        return False
    counts = [u[k] for k in _USAGE_COUNTS if k in u]
    return bool(counts) and all(type(c) is int and 0 <= c <= MAX_TOKEN_ID for c in counts)


def _usage(n_prompt, n_completion, radix_hits):
    return {
        "prompt_tokens": n_prompt,
        "completion_tokens": n_completion,
        "total_tokens": n_prompt + n_completion,
        "radix_hit_tokens": radix_hits,
        "prompt_tokens_details": {"cached_tokens": radix_hits},
    }


class _ContextLengthExceeded(ValueError):
    pass


def _request_scalars(req, gen=None):
    """(model, max_tokens, stream, ignore_eos, temperature, top_p, seed, include_usage: True / False / None);
    ValueError -> 400. gen: the model's generation_config.json sampling defaults, which a request that omits
    temperature or top_p takes (as vLLM does); vLLM's own 1.0 where the checkpoint names neither."""
    gen = gen or {}
    mt = req.get("max_completion_tokens")
    if mt is None:
        mt = req.get("max_tokens")
    if mt is None:
        mt = 256
    if type(mt) is not int or mt < 1:
        raise ValueError("max_tokens must be a positive integer")
    if mt > MAX_TOKEN_ID:  # an upper bound even before the backend checks the model's context
        raise _ContextLengthExceeded(
            f"Requesting {mt} output tokens exceeds the maximum number of tokens allowed by this server ({MAX_TOKEN_ID})."
        )
    temperature = req.get("temperature")
    if temperature is None:
        temperature = gen.get("temperature", 1.0)
    if type(temperature) not in (int, float) or not (temperature >= 0.0) or temperature == float("inf"):
        raise ValueError("temperature must be a finite number >= 0")
    try:
        temperature = float(temperature)  # a 400-digit integer overflows here
    except OverflowError:
        raise ValueError("temperature must be a finite number >= 0") from None
    top_p = req.get("top_p")
    if top_p is None:
        top_p = gen.get("top_p", 1.0)
    if type(top_p) not in (int, float) or not (float("-inf") < top_p < float("inf")):
        raise ValueError("top_p must be a finite number")
    try:
        top_p = float(top_p)
    except OverflowError:
        raise ValueError("top_p must be a finite number") from None
    seed = req.get("seed")  # forwarded as given; the backend reads it as a 64-bit value
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer")
    for k in ("stream", "ignore_eos"):
        if req.get(k) is not None and not isinstance(req.get(k), bool):
            raise ValueError("%s must be a boolean" % k)
    so = req.get("stream_options")
    if so is not None and not isinstance(so, dict):
        raise ValueError("stream_options must be an object")
    iu = so.get("include_usage") if isinstance(so, dict) else None
    if iu is not None and not isinstance(iu, bool):
        raise ValueError("stream_options.include_usage must be a boolean")
    include_usage = iu  # True, False, or None (not given)
    model = req.get("model")
    return (
        model if isinstance(model, str) and model else None,
        mt,
        bool(req.get("stream", False)),
        bool(req.get("ignore_eos", False)),
        temperature,
        top_p,
        seed,
        include_usage,
    )


class BackendError(Exception):
    """The backend failed mid-generation: an error event, a malformed event or a stream cut before [DONE]."""


class _Step:
    __slots__ = ("ids",)

    def __init__(self, ids):
        self.ids = ids


class _backend_tokens:  # used as a generator function
    """Iterate a plasm-serve SSE response as steps of generated token ids (EOS excluded).

    The stream ends at [DONE] only: finish "stop" after an EOS id (unless ignore_eos), else the backend's
    finish_reason, else "length". An EOS id is terminal like a finish event: nothing after it is yielded, and the
    rest of the stream is still read and checked. An error event, an unparseable or malformed event (not exactly
    one choice, a missing or non-string text, an id that is not in the vocabulary anywhere in it, an unknown
    finish reason, any choice after a finish event, generation data after EOS - in a later event or after the EOS
    id in its own event -, an empty or absent choices list without a usage object of integer counts) or EOF
    before [DONE] raises BackendError, before any id of that event is yielded."""

    def __init__(self, resp, tok, ignore_eos):
        self.resp, self.tok, self.ignore_eos = resp, tok, ignore_eos
        self.finish_reason = None

    @staticmethod
    def _bad(what):
        return BackendError("the backend sent a malformed event (%s)" % what)

    def __iter__(self):
        be_finish = None
        eos_seen = False
        n_vocab = _vocab_size(self.tok)
        assigned = _vocab_ids(self.tok)
        while True:
            try:
                raw = self.resp.readline()
            except (OSError, http.client.HTTPException) as e:
                raise BackendError("backend connection failed: %s" % e) from None
            if not raw:
                raise BackendError("the backend closed the stream before it finished")
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):  # blank separators, comments, event: / id: fields
                continue
            pl = line[5:].removeprefix(" ")  # SSE: one optional space after the colon
            if pl == "[DONE]":
                self.finish_reason = "stop" if eos_seen else (be_finish or "length")
                return
            try:
                obj = _json_loads(pl.encode("utf-8"))
            except (ValueError, RecursionError):
                raise self._bad("not JSON") from None
            if not isinstance(obj, dict):
                raise self._bad("not an object")
            if obj.get("error") is not None:
                e = obj["error"]
                msg = e.get("message") if isinstance(e, dict) else e
                raise BackendError("backend error: %s" % (msg if isinstance(msg, str) else json.dumps(msg)))
            choices = obj.get("choices")
            if not choices and ("choices" not in obj or isinstance(choices, list)):
                if _usage_only_ok(obj):  # a usage-only event
                    continue
                raise self._bad("no choices" if "usage" not in obj else "a usage-only event without valid usage")
            if not isinstance(choices, list):
                raise self._bad("choices is not a list")
            # the whole event is checked before any of it is used: one choice (the backend runs one sequence),
            # a string text of valid ids, a known finish reason, and nothing after a finish event
            if len(choices) != 1:
                raise self._bad("%d choices" % len(choices))
            if be_finish is not None:
                raise self._bad("generation data after the finish event")
            ch = choices[0]
            if not isinstance(ch, dict):
                raise self._bad("a choice is not an object")
            fr = ch.get("finish_reason")
            if fr is not None and fr not in ("stop", "length"):  # "error", "abort", ...: never a successful turn
                raise BackendError("the backend finished with %s" % json.dumps(fr))
            if "text" in ch or fr is None:  # only a finish event may leave the text out
                txt = ch.get("text")
                if not isinstance(txt, str):
                    raise self._bad("text is missing" if txt is None else "text is not a string")
            else:
                txt = ""
            ids = []
            for tok_s in txt.split():
                # decimal digits only (int() would also take "+1", "1_0" and non-ASCII digits), in range: an id
                # beyond int32 must not wrap into a control id on its way to the parser
                if not (tok_s.isascii() and tok_s.isdigit()) or len(tok_s) > 10:
                    raise self._bad("token id %r" % tok_s[:24])
                tid = int(tok_s)
                if not _token_id_ok(tid, n_vocab, assigned):
                    raise self._bad("token id %d is not in the vocabulary" % tid)
                ids.append(tid)
            if eos_seen and ids:
                raise self._bad("generation data after EOS")
            be_finish = fr
            if not self.ignore_eos:
                for i, tid in enumerate(ids):
                    if tid in self.tok.eos_ids:  # terminal: nothing may follow it, in this event or a later one
                        if i + 1 < len(ids):
                            raise self._bad("generation data after EOS")
                        eos_seen = True
                        ids = ids[:i]
                        break
            if ids:
                yield _Step(ids)


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible BPE + chat_template proxy for plasm-serve")
    ap.add_argument("--model-dir", required=True, help="HuggingFace model directory containing tokenizer.json")
    ap.add_argument(
        "--model-name", default=None, help="Model ID reported by /v1/models (defaults to model-dir basename)"
    )
    ap.add_argument("--hf-tokenizer", action="store_true", help="Use the local Transformers tokenizer and template")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--backend-host", default="127.0.0.1")
    ap.add_argument("--backend-port", type=int, default=18080)
    ap.add_argument("--backend-timeout", type=int, default=1800, help="Generation socket timeout in seconds")
    args = ap.parse_args()
    if args.backend_timeout <= 0:
        ap.error("--backend-timeout must be positive")

    model_name = args.model_name or os.path.basename(os.path.normpath(args.model_dir))
    t0 = time.monotonic()
    tok = (CheckpointTokenizer if args.hf_tokenizer else BPETokenizer)(args.model_dir)
    print(
        f"Loaded {type(tok).__name__} for {model_name} in {time.monotonic() - t0:.2f}s "
        f"(vocab={len(tok.vocab)}, special={len(tok.special_ids)}, bos={tok.bos_id}, eos={sorted(tok.eos_ids)})",
        flush=True,
    )
    srv = ProxyServer(
        (args.host, args.port),
        ProxyHandler,
        tok,
        model_name,
        args.backend_host,
        args.backend_port,
        backend_timeout=args.backend_timeout,
    )
    gc_path = os.path.join(args.model_dir, "generation_config.json")
    if os.path.isfile(gc_path):
        with open(gc_path, encoding="utf-8") as f:
            gc = json.load(f)
        srv.gen_defaults = {k: gc[k] for k in ("temperature", "top_p") if k in gc}
    print(f"Sampling defaults for requests that omit them: {srv.gen_defaults or 'greedy'}", flush=True)
    print(
        f"OpenAI proxy listening on http://{args.host}:{args.port} -> {args.backend_host}:{args.backend_port}",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
