#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# See LICENSE.

# SPDX-License-Identifier: MIT

"""plasm_openai.py: OpenAI-compatible HTTP front for Plasm's persistent serve engine (qwen4_kfd built with
build_qwen4.sh SERVE=1). Python stdlib only.

  plasm_openai.py --engine B/qwen4/build/qwen4_kfd --gguf SHARD1.gguf --udata unicode-data.cpp
                  [--host 127.0.0.1] [--port 18563] [--model-id qwen4-35b-a3b-plasm]
  The engine inherits the environment: set PLASM_MODEL_DIR (the directory that holds qwen4-35b-a3b/).

Engine wire protocol (stdin/stdout of qwen4_kfd, persistent serve build):
  engine -> "C:<16 hex>"   once after the model load: the most tokens per request (prompt + output) = MAX_SEQ - MTP_K - 1
  engine -> "READY"        before every request
  front  -> u32 n_prompt, u32 max_new, n_prompt x u32 token ids (little-endian); 1 <= n_prompt,
            1 <= max_new, n_prompt + max_new <= C. Anything else ends the engine (QWEN4-KFD FAIL code=0xE031/0xE032).
  engine -> "T:<16 hex>"   one line per output token (greedy, MTP=3), then its stats lines, then "READY" again.
            It stops at <|im_end|>, <|endoftext|> or the PLE EOS id (not printed) or after max_new tokens.
  front closes stdin       the engine exits 0 at the next request boundary.

The front renders the GGUF chat template (Qwen4, reasoning effort "off": the system line "Reasoning effort is set to
off.", assistant turns as <think></think>content) and tokenizes it with tokref.py (a port of llama.cpp v1.1.1's
tokenizer for this vocabulary; parse_special as llama-server does). Output ids are decoded with the GGUF vocabulary
(byte-level BPE; control tokens give no text). One request at a time; others wait. Greedy only: sampling fields are
accepted and ignored (temperature 0 is what the engine does).

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (stream or not), POST /v1/completions (prompt
string, no template; stream or not). 400 when the prompt plus max_tokens does not fit the context.
"""

import argparse
import contextlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
TOKDIR = os.path.join(HERE, "..", "..", "..", "gfx1201", "tests", "tok")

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


def render_chat(messages):
    """The GGUF template (chat_template.jinja) with enable_thinking=false, no tools, add_generation_prompt."""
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
            if ty in (1, 4, 6):  # NORMAL, USER_DEFINED (text), BYTE: byte-level text
                try:
                    self.piece.append(bytes(u2b[ch] for ch in t.decode("utf-8")))
                except (KeyError, UnicodeDecodeError):
                    self.piece.append(t)
            else:  # CONTROL, UNKNOWN, UNUSED: no text (llama-server with special=false)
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


class Engine:
    def __init__(self, path, wmma_i8=0, kv8=False):
        self.path = path
        self.wmma_i8 = int(wmma_i8)
        self.kv8 = bool(kv8)
        self.lock = threading.Lock()
        self.p = None
        self.max_total = 0
        self.ready = False
        self.start()

    def start(self):
        self.ready = False
        env = os.environ.copy()
        env.pop("PLASM_WMMA_I8_DECODE", None)
        env["PLASM_WMMA_I8"] = str(self.wmma_i8)
        env["PLASM_KV8"] = "1" if self.kv8 else "0"
        self.p = subprocess.Popen(
            [self.path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
        )
        t0 = time.monotonic()
        for raw in self.p.stdout:
            line = raw.decode(errors="replace").rstrip("\n")
            if line.startswith("C:"):
                self.max_total = int(line.removeprefix("C:"), 16)
            elif line == "READY":
                break
            elif "FAIL" in line or line.startswith("KFD:"):
                print("engine:", line, file=sys.stderr, flush=True)
        else:
            raise RuntimeError("engine exited during load rc=%s" % self.p.wait())
        if not self.max_total:
            raise RuntimeError("engine did not print its context size (C: line): not a persistent serve build")
        print(
            "engine ready in %.1f s, context %d tokens per request" % (time.monotonic() - t0, self.max_total),
            file=sys.stderr,
            flush=True,
        )
        self.ready = True

    def generate(self, ids, max_new):
        """Yields ('tok', id) per token, then ('end', stats dict). Caller holds self.lock."""
        try:
            self.p.stdin.write(struct.pack("<II", len(ids), max_new) + struct.pack("<%dI" % len(ids), *ids))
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
                for key, name in (("Decoded tokens: ", "decoded"), ("MTP steps: ", "steps")):
                    if key in line:
                        stats[name] = int(line.split(key)[1].split()[0])
                if "Decode time (ms): " in line:
                    stats["decode_ms"] = int(line.split("Decode time (ms): ")[1].split()[0])
                if "FAIL" in line:
                    stats["fail"] = line
        rc = self.p.wait()
        self.restart()
        raise RuntimeError("engine exited during a request rc=%s %s" % (rc, stats.get("fail", "")))

    def restart(self):
        with contextlib.suppress(Exception):
            self.p.kill()
            self.p.wait()
        self.start()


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


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--gguf", required=True, help="shard 1 of the UD-Q4_K_M GGUF (tokenizer metadata)")
    ap.add_argument("--udata", required=True, help="llama.cpp v1.1.1 src/unicode-data.cpp (Unicode classes)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18563)
    ap.add_argument("--model-id", default="qwen4-35b-a3b-plasm")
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
        help="enable INT8 WMMA for decode only (sets PLASM_WMMA_I8=2)",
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
        self.vocab = Vocab(a.gguf, a.udata)
        wmma_i8_mode = resolve_wmma_i8_mode(getattr(a, "wmma_i8_mode", None))
        kv8_mode = resolve_kv8_mode(getattr(a, "kv8", None))
        self.eng = Engine(a.engine, wmma_i8=wmma_i8_mode, kv8=kv8_mode)

    def prepare(self, body, chat):
        if chat:
            text = render_chat(body.get("messages"))
        else:
            text = body.get("prompt")
            if isinstance(text, list) and len(text) == 1:
                text = text[0]
            if not isinstance(text, str):
                raise BadRequest("prompt must be a string")
        if body.get("tools"):
            raise BadRequest("tools are not supported")
        ids = self.vocab.encode(text)
        if not ids:
            raise BadRequest("the prompt has no tokens")
        room = self.eng.max_total - len(ids)
        if room <= 0:
            raise ContextLengthExceeded(self.eng.max_total, len(ids), chat)
        mt = body.get("max_completion_tokens", body.get("max_tokens"))
        if mt is None:
            mt = room
        if not isinstance(mt, int) or mt < 1:
            raise BadRequest("max_tokens must be a positive integer")
        if len(ids) + mt > self.eng.max_total:
            param = "max_completion_tokens" if body.get("max_completion_tokens") is not None else "max_tokens"
            raise ContextLengthExceeded(self.eng.max_total, len(ids), chat, param, mt)
        stop = body.get("stop") or []
        if isinstance(stop, str):
            stop = [stop]
        return ids, mt, [s for s in stop if s]

    def run(self, ids, mt, stop):
        """Yields text deltas; returns (finish_reason, n_tokens, timings) via StopIteration value."""
        t0 = time.monotonic()
        t_first = None
        n = 0
        u8 = Utf8Stream()
        text = ""
        stopped = False
        closed = False
        stats = {}
        with self.eng.lock:
            for kind, v in self.eng.generate(ids, mt):
                if kind == "end":
                    stats = v
                    break
                n += 1
                if t_first is None:
                    t_first = time.monotonic()
                if stopped:
                    continue  # drain: the engine has no cancel; keep the protocol in step
                d = u8.push(self.vocab.decode([v]))
                if stop and d:
                    cut = None
                    full = text + d
                    for s in stop:
                        i = full.find(s, max(0, len(text) - len(s)))
                        if i >= 0 and (cut is None or i < cut):
                            cut = i
                    if cut is not None:
                        d = full[len(text) : cut] if cut > len(text) else ""
                        stopped = True
                text += d
                if d and not closed:
                    try:
                        yield d
                    except GeneratorExit:
                        closed = True  # the handler went away: drain the engine, yield nothing more
        if closed:
            return None
        if not stopped:
            d = u8.flush()
            if d:
                yield d
        t_end = time.monotonic()
        finish = "stop" if (stopped or n < mt) else "length"
        steps = stats.get("steps", 0)
        dec = stats.get("decoded", n)
        timings = {
            "prompt_n": len(ids),
            "prompt_ms": round(1000 * ((t_first or t_end) - t0), 3),
            "predicted_n": n,
            "predicted_ms": round(1000 * (t_end - (t_first or t_end)), 3),
            "mtp_steps": steps,
            # each verify step checks 3 drafts; it emits its first token plus the accepted drafts
            "draft_n": 3 * steps,
            "draft_n_accepted": max(0, dec - steps) if steps else 0,
        }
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
            self.send_json(200 if ok else 503, {"status": "ok" if ok else "loading"})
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
                            "meta": {"n_ctx": self.app.eng.max_total},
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
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise BadRequest("body must be a JSON object")
            ids, mt, stop = self.app.prepare(body, chat)
        except (BadRequest, ValueError) as e:
            return self.err(400, e)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        model = self.app.a.model_id
        obj = "chat.completion" if chat else "text_completion"
        gen = self.app.run(ids, mt, stop)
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
                except (BrokenPipeError, ConnectionResetError):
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
            try:
                while True:
                    d = next(gen)
                    ev(chunk({"content": d}))
            except StopIteration as si:
                finish, ntok, timings = si.value
            except RuntimeError as e:
                ev({"error": {"message": str(e), "type": "server_error"}})
                ev_done = b"data: [DONE]\n\n"
                if alive[0]:
                    self.wfile.write(ev_done)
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
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        parts = []
        try:
            while True:
                parts.append(next(gen))
        except StopIteration as si:
            finish, ntok, timings = si.value
        except RuntimeError as e:
            return self.err(500, str(e), "server_error")
        text = "".join(parts)
        if chat:
            choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}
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


def main():
    a = build_arg_parser().parse_args()
    Handler.app = App(a)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print("listening on %s:%d" % (a.host, a.port), file=sys.stderr, flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
