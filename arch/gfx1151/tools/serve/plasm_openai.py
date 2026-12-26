#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# See LICENSE.

# SPDX-License-Identifier: MIT

"""plasm_openai.py: Unified OpenAI-compatible HTTP front for Plasm persistent serve engines
(Qwen4-35B-A3B and Muse Glimmer 1.5 30B; both SERVE_STDIN and concurrent SERVE_CB).
Python stdlib only.

Model selection (--arch auto|qwen4|muse-glimmer, default auto):
  Peeks general.architecture in --gguf:
    - 'muse-glimmer' -> Muse Glimmer profile (GPT-4o BPE tokenizer, ATEM template, reasoning/content split)
    - otherwise      -> Qwen4 profile (tokref.py tokenizer via --udata, Qwen4 ChatML template)

Usage:
  # Qwen4 (backwards compatible with plasm-qwen4.service):
  plasm_openai.py --engine B/qwen4/build/qwen4_kfd --gguf SHARD1.gguf --udata unicode-data.cpp \\
                  [--host 127.0.0.1] [--port 18563] [--model-id qwen4-35b-a3b-plasm]

  # Muse Glimmer 1.5 30B (auto-detected from GGUF, no --udata needed):
  plasm_openai.py --engine build/muse_glimmer_kfd_cb --gguf Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \\
                  --model-dir ~/plasm-work/models [--host 127.0.0.1] [--port 18565]

Endpoints (OpenAI-compatible, no custom routes):
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream or non-stream)
  POST /v1/completions        (stream or non-stream)
"""

import argparse
import array
import atexit
import contextlib
import json
import math
import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
TOKDIR = os.path.join(HERE, "..", "..", "..", "gfx1201", "tests", "tok")
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import muse_glimmer_profile as mgp

SYSTEM_OFF = "Reasoning effort is set to off."


class BadRequest(Exception):
    pass


class ContextLengthExceeded(BadRequest):
    def __init__(self, limit, n, chat, param=None, value=None):
        prompt = "messages" if chat else "prompt"
        self.param = param or prompt
        msg = f"This model's maximum context length is {limit} tokens. Your {prompt} resulted in {n} token"
        if n != 1:
            msg += "s"
        msg += f" and {param} was set to {value}." if param else ", leaving no room for a completion."
        super().__init__(msg)


def content_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for it in c:
            if isinstance(it, str):
                out.append(it)
            elif isinstance(it, dict) and it.get("type") == "text":
                out.append(it.get("text") or "")
            else:
                raise BadRequest("only text content parts are supported")
        return "".join(out)
    return json.dumps(c)


def render_chat_qwen4(messages):
    """The Qwen4 GGUF template (chat_template.jinja) with enable_thinking=false, no tools."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list")
    s = ["<|im_start|>system\n" + SYSTEM_OFF + "<|im_end|>\n"]
    for m in messages:
        if not isinstance(m, dict):
            raise BadRequest("each message must be an object")
        role = m.get("role")
        role = "system" if role == "developer" else role
        if role in ("system", "user"):
            s.append("<|im_start|>" + role + "\n" + content_text(m.get("content")) + "<|im_end|>\n")
        elif role == "assistant":
            if m.get("tool_calls"):
                raise BadRequest("tool calls are not supported")
            r = m.get("reasoning_content", m.get("reasoning"))
            r = content_text(r).strip() if r is not None else ""
            c = content_text(m.get("content")).strip()
            s.append("<|im_start|>assistant\n<think>" + (r + "</think>" if r else "</think>") + c + "<|im_end|>\n")
        elif role == "tool":
            s.append("<|im_start|>tool\n" + content_text(m.get("content")) + "\n<|im_end|>\n")
        else:
            raise BadRequest("unsupported role %r" % m.get("role"))
    s.append("<|im_start|>assistant\n<think></think>")
    return "".join(s)


class Vocab:
    def __init__(self, gguf, udata):
        sys.path.insert(0, os.path.abspath(TOKDIR))
        import tokref

        self.ref = tokref.Ref(gguf, udata)
        u2b = {v.decode("utf-8"): b for b, v in self.ref.b2u.items()}
        self.piece = []
        for t, ty in zip(self.ref.tokens, self.ref.ttype):
            if ty in (1, 4, 6):
                try:
                    self.piece.append(bytes(u2b[ch] for ch in t.decode("utf-8")))
                except (KeyError, UnicodeDecodeError):
                    self.piece.append(t)
            else:
                self.piece.append(b"")

    def encode(self, text):
        return self.ref.tokenize(text.encode("utf-8"))

    def decode(self, ids):
        return b"".join(self.piece[i] for i in ids)


class Utf8Stream:
    """Bytes in, complete UTF-8 text out (holds back an incomplete tail)."""

    def __init__(self):
        self.buf = b""

    def push(self, b):
        self.buf += b
        n = len(self.buf)
        for back in range(min(4, n) + 1):
            try:
                s = self.buf[: n - back].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.buf = self.buf[n - back :]
            return s
        s = self.buf.decode("utf-8", "replace")
        self.buf = b""
        return s

    def flush(self):
        s = self.buf.decode("utf-8", "replace")
        self.buf = b""
        return s


class PlainTokenParser:
    """Token-by-token UTF-8 stream decoder yielding ('', content_delta)."""

    def __init__(self, vocab):
        self.vocab = vocab
        self.u8 = Utf8Stream()

    def feed(self, tid):
        return "", self.u8.push(self.vocab.decode([tid]))

    def finish(self):
        return "", self.u8.flush()


class Engine:
    def __init__(self, path, model_dir="", qwen4_stats=True, wmma_i8=0, kv8=False):
        self.path = path
        self.model_dir = model_dir
        self.wmma_i8 = int(wmma_i8)
        self.kv8 = bool(kv8)
        # Qwen4 SERVE_CB engines report speculation per request as M: (MTP=3) or F: (DFlash-2) lines; the Muse
        # Glimmer engine uses R: lines and prints M: / F: lines that mean something else.
        self.qwen4_stats = qwen4_stats
        self.lock = threading.Lock()
        self.stdin_lock = threading.Lock()
        self.map_lock = threading.Lock()
        self.p = None
        self.max_total = 0
        self.max_slots = 0
        self.is_cb = False
        self.slot_sem = None
        self.next_id = 1
        self.queues = {}
        self.spec_stats = {}
        self.mtp_stats = {}
        self.ready = False
        self.start()

    def start(self):
        self.ready = False
        env = os.environ.copy()
        if self.model_dir:
            env["PLASM_MODEL_DIR"] = self.model_dir
        env.pop("PLASM_WMMA_I8_DECODE", None)
        env["PLASM_WMMA_I8"] = str(self.wmma_i8)
        env["PLASM_KV8"] = "1" if self.kv8 else "0"
        self.p = subprocess.Popen(
            [self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            bufsize=0,
        )
        t0 = time.monotonic()
        self.max_total = 0
        self.max_slots = 0
        for raw in self.p.stdout:
            line = raw.decode(errors="replace").rstrip("\n")
            if line.startswith("C:"):
                self.max_total = int(line.removeprefix("C:"), 16)
            elif line.startswith("S:"):
                self.max_slots = int(line.removeprefix("S:"), 16)
            elif line == "READY":
                break
            elif line:  # the engine's load log (stderr is merged): upload progress, warnings, KFD diagnostics
                print("engine:", line, file=sys.stderr, flush=True)
        else:
            raise RuntimeError("engine exited during load rc=%s" % self.p.wait())
        if not self.max_total:
            raise RuntimeError("engine did not print its context size (C: line): not a persistent serve build")
        self.is_cb = self.max_slots > 0
        if self.is_cb:
            self.slot_sem = threading.Semaphore(self.max_slots)
            self.queues = {}
            self.mtp_stats = {}
            self.reader = threading.Thread(target=self._cb_read_loop, daemon=True)
            self.reader.start()
        print(
            "engine ready in %.1f s, context %d tokens/req, mode=%s (max_slots=%d)"
            % (time.monotonic() - t0, self.max_total, "SERVE_CB" if self.is_cb else "SERVE_STDIN", self.max_slots or 1),
            file=sys.stderr,
            flush=True,
        )
        self.ready = True

    def _cb_read_loop(self):
        try:
            for raw in self.p.stdout:
                line = raw.decode(errors="replace").strip()
                if line.startswith("T:"):
                    parts = line.split(":")
                    if len(parts) == 3:
                        rid, tid = int(parts[1], 16), int(parts[2], 16)
                        with self.map_lock:
                            q = self.queues.get(rid)
                        if q is not None:
                            q.put(("tok", tid))
                elif self.qwen4_stats and line.startswith("M:"):
                    parts = line.split(":")
                    if len(parts) in (4, 5):
                        rid = int(parts[1], 16)
                        with self.map_lock:
                            self.mtp_stats[rid] = ("mtp3", int(parts[2], 16), int(parts[3], 16), 3)
                elif self.qwen4_stats and line.startswith("F:"):
                    parts = line.split(":")
                    if len(parts) in (4, 5):
                        rid = int(parts[1], 16)
                        df_k = int(parts[4], 16) if len(parts) == 5 else 5
                        with self.map_lock:
                            self.mtp_stats[rid] = ("dflash2", int(parts[2], 16), int(parts[3], 16), df_k)
                elif line.startswith("R:"):
                    parts = line.split(":")
                    if len(parts) == 5:
                        rid = int(parts[1], 16)
                        att = int(parts[2], 16)
                        acc = int(parts[3], 16)
                        dft = int(parts[4], 16)
                        if att > 0:
                            with self.map_lock:
                                self.spec_stats[rid] = (att, acc, dft)
                            print(
                                "[spec-stats] mode=dflash2 attempts=%d accepts=%d drafted=%d" % (att, acc, dft),
                                file=sys.stderr,
                                flush=True,
                            )
                elif line.startswith("D:"):
                    parts = line.split(":")
                    if len(parts) == 3:
                        rid, cnt = int(parts[1], 16), int(parts[2], 16)
                        with self.map_lock:
                            q = self.queues.pop(rid, None)
                            spec = self.spec_stats.pop(rid, None)
                            mode, ms, ma, mk = self.mtp_stats.pop(rid, ("mtp3", 0, 0, 3))
                        if q is not None:
                            end_info = {"decoded": cnt}
                            if spec is not None:
                                end_info["spec"] = spec
                            elif self.qwen4_stats:
                                end_info.update({"mode": mode, "steps": ms, "accepts": ma, "draft_k": mk})
                            q.put(("end", end_info))
                        self.slot_sem.release()
                elif "FAIL" in line:
                    print("engine:", line, file=sys.stderr, flush=True)
        finally:
            self.ready = False
            with self.map_lock:
                for q in self.queues.values():
                    q.put(("err", "engine exited"))
                self.queues.clear()
                self.spec_stats.clear()
                self.mtp_stats.clear()
            for _ in range(self.max_slots):
                self.slot_sem.release()
            with contextlib.suppress(Exception):
                self.p.wait(timeout=1)

    def submit_cb(self, ids, max_new, sampling=None):
        if not self.ready:
            raise RuntimeError("engine not ready")
        self.slot_sem.acquire()
        if not self.ready:
            self.slot_sem.release()
            raise RuntimeError("engine not ready")
        q = queue.Queue()
        with self.map_lock:
            rid = self.next_id
            self.next_id = (self.next_id + 1) & 0xFFFFFFFF or 1
            self.queues[rid] = q
        if sampling and sampling["temperature"] > 0.0:
            hdr = struct.pack(
                "<IIIIffIfQ",
                3,
                rid,
                len(ids),
                max_new,
                sampling["temperature"],
                sampling["top_p"],
                sampling["top_k"],
                sampling["min_p"],
                sampling["seed"],
            )
        else:
            hdr = struct.pack("<IIII", 1, rid, len(ids), max_new)
        frame = hdr + array.array("I", ids).tobytes()
        try:
            with self.stdin_lock:
                self.p.stdin.write(frame)
                self.p.stdin.flush()
        except OSError:
            with self.map_lock:
                self.queues.pop(rid, None)
            self.slot_sem.release()
            raise RuntimeError("engine stdin write failed")
        return rid, q

    def cancel_cb(self, rid):
        with self.map_lock:
            active = rid in self.queues
        if active and self.ready:
            with self.stdin_lock, contextlib.suppress(OSError):
                self.p.stdin.write(struct.pack("<II", 2, rid))
                self.p.stdin.flush()

    def generate_cb(self, ids, max_new, cancel_box, sampling=None):
        rid, q = self.submit_cb(ids, max_new, sampling=sampling)
        cancel_box[0] = rid
        while True:
            kind, val = q.get()
            if kind == "err":
                raise RuntimeError(val)
            yield kind, val
            if kind == "end":
                return

    def generate(self, ids, max_new):
        """Yields ('tok', id) per token, then ('end', stats dict). Caller holds self.lock."""
        try:
            self.p.stdin.write(struct.pack("<II", len(ids), max_new) + array.array("I", ids).tobytes())
            self.p.stdin.flush()
        except BrokenPipeError:
            self.restart()
            raise RuntimeError("engine was not running; restarted")
        stats = {}
        for raw in self.p.stdout:
            line = raw.decode(errors="replace").rstrip("\n")
            if line.startswith("T:") and len(line) == 18:
                yield "tok", int(line.removeprefix("T:"), 16)
            elif line == "READY":
                yield "end", stats
                return
            else:
                for key, name in (
                    ("Decoded tokens: ", "decoded"),
                    ("MTP steps: ", "steps"),
                    ("DFlash2 steps: ", "df_steps"),
                    ("DFlash2 accepts: ", "df_accepts"),
                ):
                    if key in line:
                        stats[name] = int(line.split(key)[1].split()[0])
                if "Decode time (ms): " in line:
                    stats["decode_ms"] = int(line.split("Decode time (ms): ")[1].split()[0])
                if "FAIL" in line:
                    stats["fail"] = line
                if line.startswith("KFD ") or "WARNING" in line or "FATAL" in line or "FAIL" in line:
                    print("engine:", line, file=sys.stderr, flush=True)  # runtime diagnostics to the journal
        rc = self.p.wait()
        self.restart()
        raise RuntimeError("engine exited during a request rc=%s %s" % (rc, stats.get("fail", "")))

    def stop(self):
        self.ready = False
        if self.p is None:
            return
        with contextlib.suppress(Exception):
            if self.p.stdin:
                self.p.stdin.close()
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                self.p.kill()
                self.p.wait(timeout=5)

    def restart(self):
        with contextlib.suppress(Exception):
            self.p.kill()
            self.p.wait()
        self.start()


def resolve_arch(arch_arg, gguf_path, model_id):
    if arch_arg in ("qwen4", "muse-glimmer"):
        return arch_arg
    g_arch = mgp.detect_gguf_arch(gguf_path).lower()
    if g_arch.startswith("muse"):
        return "muse-glimmer"
    if g_arch:
        return "qwen4"
    if model_id and "muse" in model_id.lower():
        return "muse-glimmer"
    return "qwen4"


def resolve_wmma_i8_mode(cli_mode, env=None):
    if cli_mode is not None:
        return int(cli_mode)
    env = os.environ if env is None else env
    env_i8 = env.get("PLASM_WMMA_I8", "")
    if env_i8 in ("0", "1", "2"):
        return int(env_i8)
    if env.get("PLASM_WMMA_I8_DECODE", "0") == "1":
        return 2
    return 0


def resolve_kv8_mode(cli_kv8, env=None):
    if cli_kv8 is not None:
        return bool(cli_kv8)
    env = os.environ if env is None else env
    return env.get("PLASM_KV8", "0") == "1"


def build_arg_parser(env=None):
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--gguf", required=True, help="GGUF file with tokenizer metadata (shard 1 for sharded models)")
    ap.add_argument(
        "--udata", default="", help="llama.cpp src/unicode-data.cpp (required for qwen4; unused for muse-glimmer)"
    )
    ap.add_argument(
        "--arch",
        default="auto",
        choices=("auto", "qwen4", "muse-glimmer"),
        help="model profile (default: auto from GGUF)",
    )
    ap.add_argument("--model-dir", default=env.get("PLASM_MODEL_DIR", ""))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18563)
    ap.add_argument("--model-id", default="", help="served model id (default: auto from arch)")
    wmma_grp = ap.add_mutually_exclusive_group()
    wmma_grp.add_argument(
        "--wmma-i8",
        dest="wmma_i8_mode",
        action="store_const",
        const=1,
        default=None,
        help="enable full opt-in INT8 WMMA path in the child engine (sets PLASM_WMMA_I8=1)",
    )
    wmma_grp.add_argument(
        "--wmma-i8-decode",
        dest="wmma_i8_mode",
        action="store_const",
        const=2,
        help="enable INT8 WMMA for concurrent decode and batched DFlash-2 only (sets PLASM_WMMA_I8=2)",
    )
    ap.add_argument(
        "--kv8",
        action="store_true",
        default=None,
        help="enable opt-in 8.5-bit affine KV8 cache in the child engine (sets PLASM_KV8=1)",
    )
    return ap


class App:
    def __init__(self, a):
        self.a = a
        self.arch = resolve_arch(a.arch, a.gguf, a.model_id)
        if not a.model_id:
            a.model_id = "muse-glimmer-1.5-30b-plasm" if self.arch == "muse-glimmer" else "qwen4-35b-a3b-plasm"
        if self.arch == "muse-glimmer":
            t0 = time.monotonic()
            self.vocab = mgp.MuseTokenizer(a.gguf)
            print(
                "loaded muse-glimmer vocab (%d tokens) in %.2f s" % (len(self.vocab.tokens), time.monotonic() - t0),
                file=sys.stderr,
                flush=True,
            )
        else:
            if not a.udata:
                raise SystemExit("--udata is required when serving qwen4 models")
            self.vocab = Vocab(a.gguf, a.udata)
        wmma_i8_mode = resolve_wmma_i8_mode(getattr(a, "wmma_i8_mode", None))
        kv8_mode = resolve_kv8_mode(getattr(a, "kv8", None))
        self.eng = Engine(
            a.engine,
            getattr(a, "model_dir", ""),
            qwen4_stats=self.arch == "qwen4",
            wmma_i8=wmma_i8_mode,
            kv8=kv8_mode,
        )

    def make_parser(self, chat):
        if self.arch == "muse-glimmer" and chat:
            return mgp.AtemStreamParser(self.vocab)
        return PlainTokenParser(self.vocab)

    def prepare(self, body, chat):
        if chat:
            if self.arch == "muse-glimmer":
                effort = body.get("reasoning_effort", "xhigh")
                text = mgp.render_muse_chat(body.get("messages"), reasoning_effort=effort, bad_req_cls=BadRequest)
            else:
                if body.get("tools"):
                    raise BadRequest("tools are not supported")
                text = render_chat_qwen4(body.get("messages"))
            ids = self.vocab.encode(text)
        else:
            prompt = body.get("prompt")
            if isinstance(prompt, list) and prompt and isinstance(prompt[0], int) and not isinstance(prompt[0], bool):
                n_vocab = len(self.vocab.piece)
                for tok_id in prompt:
                    if type(tok_id) is not int or tok_id < 0 or tok_id >= n_vocab:
                        raise BadRequest("prompt token ids must be integers in [0, %d)" % n_vocab)
                ids = prompt
            else:
                if isinstance(prompt, list) and len(prompt) == 1:
                    prompt = prompt[0]
                if not isinstance(prompt, str):
                    raise BadRequest("prompt must be a string or list of token ids")
                ids = self.vocab.encode(prompt)
        stream_opts = body.get("stream_options")
        if stream_opts is not None and not isinstance(stream_opts, dict):
            raise BadRequest("stream_options must be an object or null")
        if not ids:
            raise BadRequest("the prompt has no tokens")
        room = self.eng.max_total - len(ids)
        if room <= 0:
            raise ContextLengthExceeded(self.eng.max_total, len(ids), chat)
        mt = body.get("max_completion_tokens")
        if mt is None:
            mt = body.get("max_tokens")
        if mt is None:
            mt = min(1024, room) if self.arch == "muse-glimmer" else room
        if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
            raise BadRequest("max_tokens must be a positive integer")
        if len(ids) + mt > self.eng.max_total:
            param = "max_completion_tokens" if body.get("max_completion_tokens") is not None else "max_tokens"
            raise ContextLengthExceeded(self.eng.max_total, len(ids), chat, param, mt)
        st_raw = body.get("stop")
        if st_raw is None:
            stops = []
        elif isinstance(st_raw, str):
            stops = [st_raw] if st_raw else []
        elif isinstance(st_raw, list):
            stops = []
            for x in st_raw:
                if not isinstance(x, str):
                    raise BadRequest("stop entries must be strings")
                if x:
                    stops.append(x)
        else:
            raise BadRequest("stop must be a string or list of strings")

        temp_raw = body.get("temperature", 0.0)
        if temp_raw is None:
            temp_raw = 0.0
        if (
            isinstance(temp_raw, bool)
            or not isinstance(temp_raw, (int, float))
            or math.isnan(temp_raw)
            or math.isinf(temp_raw)
            or temp_raw < 0.0
        ):
            raise BadRequest("temperature must be a finite number >= 0")
        temp = float(temp_raw)

        top_p_raw = body.get("top_p", 1.0)
        if top_p_raw is None:
            top_p_raw = 1.0
        if (
            isinstance(top_p_raw, bool)
            or not isinstance(top_p_raw, (int, float))
            or math.isnan(top_p_raw)
            or math.isinf(top_p_raw)
            or top_p_raw <= 0.0
            or top_p_raw > 1.0
        ):
            raise BadRequest("top_p must be a finite number in (0, 1]")
        top_p = float(top_p_raw)

        top_k_raw = body.get("top_k", 0)
        if top_k_raw is None:
            top_k_raw = 0
        if isinstance(top_k_raw, bool) or not isinstance(top_k_raw, int) or top_k_raw < 0 or top_k_raw > 0xFFFFFFFF:
            raise BadRequest("top_k must be a non-negative 32-bit integer")
        top_k = int(top_k_raw)

        min_p_raw = body.get("min_p", 0.0)
        if min_p_raw is None:
            min_p_raw = 0.0
        if (
            isinstance(min_p_raw, bool)
            or not isinstance(min_p_raw, (int, float))
            or math.isnan(min_p_raw)
            or math.isinf(min_p_raw)
            or min_p_raw < 0.0
            or min_p_raw >= 1.0
        ):
            raise BadRequest("min_p must be a finite number in [0, 1)")
        min_p = float(min_p_raw)

        seed_raw = body.get("seed")
        if seed_raw is None:
            seed = int.from_bytes(os.urandom(8), "little") if temp > 0.0 else 0
        else:
            if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
                raise BadRequest("seed must be an integer or null")
            seed = seed_raw & 0xFFFFFFFFFFFFFFFF

        if temp > 0.0 and not self.eng.is_cb:
            raise BadRequest("stochastic sampling (temperature > 0) requires a continuous-batching engine")

        sampling = {
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "seed": seed,
        }
        return ids, mt, stops, sampling

    def run(self, ids, mt, stops, chat, sampling=None):
        """Yields (reasoning_delta, content_delta); returns (finish_reason, n_tokens, timings)."""
        t0 = time.monotonic()
        t_first = None
        n = 0
        parser = self.make_parser(chat)
        max_stop = max((len(s) for s in stops), default=0)
        c_pend = ""
        stopped = False
        closed = False
        stats = {}

        def _process_token(tid, cancel_fn):
            nonlocal c_pend, stopped
            r_d, c_d = parser.feed(tid)
            emit_c = ""
            if c_d:
                if stops:
                    c_pend += c_d
                    hit_idx = -1
                    for st in stops:
                        pos = c_pend.find(st)
                        if pos >= 0 and (hit_idx < 0 or pos < hit_idx):
                            hit_idx = pos
                    if hit_idx >= 0:
                        emit_c = c_pend[:hit_idx]
                        c_pend = ""
                        stopped = True
                        if cancel_fn is not None:
                            cancel_fn()
                    elif len(c_pend) > max_stop - 1:
                        cut = len(c_pend) - (max_stop - 1)
                        emit_c = c_pend[:cut]
                        c_pend = c_pend[cut:]
                else:
                    emit_c = c_d
            return r_d, emit_c

        if self.eng.is_cb:
            cancel_box = [None]
            cancelled = False

            def do_cancel():
                nonlocal cancelled
                if not cancelled and cancel_box[0] is not None:
                    self.eng.cancel_cb(cancel_box[0])
                    cancelled = True

            for kind, v in self.eng.generate_cb(ids, mt, cancel_box, sampling=sampling):
                if kind == "end":
                    stats = v
                    break
                n += 1
                if t_first is None:
                    t_first = time.monotonic()
                if stopped:
                    continue
                r_d, emit_c = _process_token(v, do_cancel)
                if (r_d or emit_c) and not closed:
                    try:
                        yield r_d, emit_c
                    except GeneratorExit:
                        closed = True
                        do_cancel()
                        return None
                if stopped:
                    break
        else:
            with self.eng.lock:
                for kind, v in self.eng.generate(ids, mt):
                    if kind == "end":
                        stats = v
                        break
                    n += 1
                    if t_first is None:
                        t_first = time.monotonic()
                    if stopped:
                        continue
                    r_d, emit_c = _process_token(v, None)
                    if (r_d or emit_c) and not closed:
                        try:
                            yield r_d, emit_c
                        except GeneratorExit:
                            closed = True
        if closed:
            return None
        if not stopped:
            r_d, c_d = parser.finish()
            c_tail = c_pend + c_d
            c_pend = ""
            if stops and c_tail:
                hit_idx = -1
                for st in stops:
                    pos = c_tail.find(st)
                    if pos >= 0 and (hit_idx < 0 or pos < hit_idx):
                        hit_idx = pos
                if hit_idx >= 0:
                    c_tail = c_tail[:hit_idx]
                    stopped = True
            if r_d or c_tail:
                yield r_d, c_tail
        t_end = time.monotonic()
        finish = "stop" if (stopped or n < mt) else "length"
        dec = stats.get("decoded", n)
        spec = stats.get("spec")
        if spec or self.arch != "qwen4":
            # the engine's R: line (attempts, accepts, drafted; the read loop logged it), or MTP=3 step counts
            steps = stats.get("steps", 0)
            drafted = spec[2] if spec else 3 * steps
            accepts = spec[1] if spec else (max(0, dec - steps) if steps else 0)
        else:
            # Qwen4: M: / F: lines of the SERVE_CB engine, or the stats lines of the SERVE_STDIN engine
            steps = stats.get("df_steps", 0) or stats.get("steps", 0)
            is_df = stats.get("df_steps", 0) > 0 or stats.get("mode") == "dflash2"
            spec_mode = "dflash2" if is_df else "mtp3"
            draft_k = stats.get("draft_k", (stats.get("df_b", 6) - 1) if is_df else 3)
            drafted = max(1, draft_k) * steps
            if is_df:
                accepts = stats.get("df_accepts", stats.get("accepts", max(0, max(0, dec - 1) - steps) if steps else 0))
            else:
                accepts = stats.get("accepts", max(0, max(0, dec - 1) - steps) if steps else 0)
            if steps > 0:
                print(
                    f"[spec-stats] mode={spec_mode} attempts={steps} accepts={accepts} drafted={drafted}",
                    file=sys.stderr,
                    flush=True,
                )
        timings = {
            "prompt_n": len(ids),
            "prompt_ms": round(1000 * ((t_first or t_end) - t0), 3),
            "predicted_n": n,
            "predicted_ms": round(1000 * (t_end - (t_first or t_end)), 3),
            "mtp_steps": steps,
            # each verify step checks its drafts; it emits its first token plus the accepted drafts
            "draft_n": drafted,
            "draft_n_accepted": accepts,
        }
        if spec:
            timings["spec_attempts"] = spec[0]
        return finish, n, timings


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    app = None

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), fmt % args))

    def send_json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def err(self, code, msg, typ="invalid_request_error"):
        error = {"message": str(msg), "type": typ, "code": code}
        if isinstance(msg, ContextLengthExceeded):
            error.update(param=msg.param, code="context_length_exceeded")
        self.send_json(code, {"error": error})

    def do_GET(self):
        if self.path == "/health":
            ok = self.app.eng.ready
            self.send_json(
                200 if ok else 503,
                {"status": "ok" if ok else "loading", "max_slots": self.app.eng.max_slots or 1},
            )
        elif self.path == "/v1/models":
            self.send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.app.a.model_id,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "plasm",
                            "meta": {"n_ctx": self.app.eng.max_total, "arch": self.app.arch},
                        }
                    ],
                },
            )
        else:
            self.err(404, "not found")

    def do_POST(self):
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            return self.err(404, "not found")
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n < 0 or n > 64 * 1024 * 1024:
                raise BadRequest("request body size out of bounds")
            raw = self.rfile.read(n) if n > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise BadRequest("body must be a JSON object")
            ids, mt, stops, sampling = self.app.prepare(body, chat)
        except (BadRequest, ValueError, UnicodeDecodeError) as e:
            return self.err(400, e)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        model = self.app.a.model_id
        obj = "chat.completion" if chat else "text_completion"
        gen = self.app.run(ids, mt, stops, chat, sampling=sampling)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            alive = [True]

            def ev(o):
                if not alive[0]:
                    return
                try:
                    self.wfile.write(b"data: " + json.dumps(o).encode() + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    alive[0] = False

            def chunk(delta, finish=None):
                if chat:
                    c = {"index": 0, "delta": delta, "finish_reason": finish}
                else:
                    c = {"index": 0, "text": delta.get("content", ""), "finish_reason": finish}
                return {
                    "id": rid,
                    "object": obj + ".chunk" if chat else obj,
                    "created": created,
                    "model": model,
                    "choices": [c],
                }

            if chat:
                ev(chunk({"role": "assistant", "content": ""}))
                if not alive[0]:
                    return
            try:
                while True:
                    r_d, c_d = next(gen)
                    delta = {}
                    if r_d:
                        delta["reasoning_content"] = r_d
                    if c_d:
                        delta["content"] = c_d
                    if delta:
                        ev(chunk(delta))
                    if not alive[0]:
                        gen.close()
                        return
            except StopIteration as si:
                if si.value is None:
                    return
                finish, ntok, timings = si.value
            except RuntimeError as e:
                ev({"error": {"message": str(e), "type": "server_error"}})
                if alive[0]:
                    with contextlib.suppress(OSError):
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                return
            ev(chunk({}, finish))
            if (body.get("stream_options") or {}).get("include_usage", True):
                ev(
                    {
                        "id": rid,
                        "object": obj + ".chunk" if chat else obj,
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": len(ids),
                            "completion_tokens": ntok,
                            "total_tokens": len(ids) + ntok,
                        },
                        "timings": timings,
                    }
                )
            if alive[0]:
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, OSError):
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            return
        r_parts, c_parts = [], []
        try:
            while True:
                r_d, c_d = next(gen)
                if r_d:
                    r_parts.append(r_d)
                if c_d:
                    c_parts.append(c_d)
        except StopIteration as si:
            finish, ntok, timings = si.value
        except RuntimeError as e:
            return self.err(500, str(e), "server_error")
        text = "".join(c_parts)
        if chat:
            msg = {"role": "assistant", "content": text}
            if r_parts:
                msg["reasoning_content"] = "".join(r_parts)
            choice = {"index": 0, "message": msg, "finish_reason": finish}
        else:
            choice = {"index": 0, "text": text, "finish_reason": finish}
        self.send_json(
            200,
            {
                "id": rid,
                "object": obj,
                "created": created,
                "model": model,
                "choices": [choice],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": ntok, "total_tokens": len(ids) + ntok},
                "timings": timings,
            },
        )


class PlasmHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 256


def main():
    a = build_arg_parser().parse_args()
    Handler.app = App(a)
    atexit.register(Handler.app.eng.stop)
    srv = PlasmHTTPServer((a.host, a.port), Handler)

    def _on_term(_signum, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_term)
    print(
        "listening on %s:%d (arch=%s, model=%s)" % (a.host, a.port, Handler.app.arch, a.model_id),
        file=sys.stderr,
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        Handler.app.eng.stop()


if __name__ == "__main__":
    main()
