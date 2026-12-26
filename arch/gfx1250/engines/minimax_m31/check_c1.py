# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise a live MiniMax C1 engine through the shared OpenAI proxy."""

import argparse
import http.client
import json


def request(path, body, expected=200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        assert r.status == expected, (r.status, data[:160])
        if body.get("stream") and r.status == 200:
            events = [line[6:] for line in data.splitlines() if line.startswith(b"data: ")]
            assert events[-1] == b"[DONE]"
            chunks = [json.loads(x) for x in events[:-1]]
            return "".join(c["choices"][0]["text"] for c in chunks), chunks[-1]["usage"]
        return json.loads(data)
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18081)
    port = parser.parse_args().port
    path = "/v1/completions"
    ids = [
        200034,
        200019,
        28463,
        10,
        200020,
        10,
        200019,
        53556,
        10,
        200020,
        10,
        200019,
        3995,
        10,
        3376,
        355,
        275,
        5505,
        300,
        5969,
        63,
        200020,
        10,
        200019,
        1361,
        10,
        200060,
    ]
    request("/flush_cache", {})
    body = {"prompt_token_ids": ids, "max_tokens": 24, "stream": True}
    for hit in (0, len(ids) - 1):
        text, usage = request(path, body)
        assert text == "The capital of France is **Paris**.", (text, usage)
        assert usage["prompt_tokens_details"]["cached_tokens"] == hit
        print(text, usage, flush=True)
    request(path, dict(body, prompt_token_ids=[200064]), 400)
    request(path, dict(body, max_tokens=2048), 413)
    request(path, dict(body, temperature=0.8), 400)
    _, usage = request(path, dict(body, ignore_eos=True, max_tokens=10))
    assert usage["completion_tokens"] == 10
    query = {"messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 24}
    chat = request("/v1/chat/completions", query)
    print("Chat usage", chat["usage"], flush=True)
    assert "Paris" in chat["choices"][0]["message"]["content"]
    assert chat["choices"][0]["message"]["content"].startswith("<mm:think>")
    assert chat["usage"]["prompt_tokens"] == 198
    request("/flush_cache", {})
    _, usage = request(path, dict(body, max_tokens=1))
    assert usage["radix_hit_tokens"] == 0
    print("C1 proxy, prefix cache, error propagation, EOS handling and flush passed.")
