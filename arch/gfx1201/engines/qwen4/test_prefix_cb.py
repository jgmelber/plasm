#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise retained prefixes over the Qwen4 CB protocol on a GPU."""

import argparse
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

from test_hardening_qwen4 import CBClient


@dataclass
class Reply:
    tokens: list = field(default_factory=list)
    cached: int | None = None
    ttft: float | None = None
    spec: dict = field(default_factory=dict)


class Requests:
    def __init__(self, client):
        self.client = client
        self.rid = 0

    def run(self, ids, cached, limit=16, cancel_on=None, cancel_delay=0, seed=None):
        self.rid += 1
        start = time.monotonic()
        if seed is None:
            self.client.send_add(self.rid, ids, limit)
        else:
            frame = struct.pack("<IIIIffIfQ", 3, self.rid, len(ids), limit, 0.8, 0.9, 40, 0.0, seed)
            self.client.proc.stdin.write(frame + struct.pack(f"<{len(ids)}I", *ids))
            self.client.proc.stdin.flush()
        reply = self.receive([self.rid], start, cancel_on, cancel_delay)[self.rid]
        assert reply.cached == cached, (self.rid, len(ids), reply.cached, cached)
        if cached is None:
            assert not reply.tokens
        return reply

    def receive(self, rids, start, cancel_on=None, cancel_delay=0):
        replies = {rid: Reply() for rid in rids}
        pending = set(replies)
        while pending:
            fields = self.client.readline().split(":")
            kind = fields[0]
            if kind not in ("P", "T", "M", "F", "D"):
                continue
            rid, value, *rest = (int(f, 16) for f in fields[1:])
            assert rid in pending, fields
            reply = replies[rid]
            if kind == "P":
                assert reply.cached is None and not reply.tokens
                reply.cached = value
            elif kind == "T":
                if not reply.tokens:
                    reply.ttft = time.monotonic() - start
                reply.tokens.append(value)
            elif kind in ("M", "F"):
                assert value > 0 and kind not in reply.spec, fields
                reply.spec[kind] = (value, *rest)
            else:
                assert value == len(reply.tokens)
                pending.remove(rid)
            if kind == cancel_on:
                if cancel_delay:
                    time.sleep(cancel_delay)
                self.client.send_cancel(rid)
                cancel_on = None
        assert cancel_on is None
        return replies

    def forget(self):
        self.client.send_cancel(self.rid)


def saturated(requests, ids, saved, reference):
    # Admit the warm request while every other slot is occupied. Cancel its peers
    # before the first prefill tick so its replay owns the whole draft window.
    peers = range(requests.rid + 1, requests.rid + requests.client.max_slots)
    warm = peers.stop
    overflow = warm + 1
    frames = bytearray()
    for rid in peers:
        frames.extend(struct.pack("<5I", 1, rid, 1, 16, 19))
    frames.extend(struct.pack("<4I", 1, warm, len(ids), 16))
    frames.extend(struct.pack(f"<{len(ids)}I", *ids))
    # Keep the last prompt ID and all following commands in one short pipe write.
    split = len(frames) - 4
    frames.extend(struct.pack("<5I", 1, overflow, 1, 1, 21))
    for rid in peers:
        frames.extend(struct.pack("<2I", 2, rid))
    start = time.monotonic()
    requests.client.proc.stdin.write(frames[:split])
    requests.client.proc.stdin.write(frames[split:])
    requests.client.proc.stdin.flush()
    replies = requests.receive([*peers, warm, overflow], start)
    requests.rid = overflow
    for rid in peers:
        assert replies[rid].cached == 0 and not replies[rid].tokens
    assert replies[overflow].cached is None and not replies[overflow].tokens
    assert replies[warm].cached == saved and replies[warm].tokens == reference.tokens
    assert replies[warm].spec == reference.spec, (replies[warm].spec, reference.spec)


def cached_prefill_order(requests, chunk):
    long_ids = [87] * (chunk + 1)
    short_ids = [51, 52, 53, 54, 55, 56]
    long_ref = requests.run(long_ids, 0, 8)
    short_ref = requests.run(short_ids, 0, 8)
    requests.forget()

    # The solo references used three prefill ticks. On tick four the long
    # prompt has one uncached token, so it should finish prefill first.
    warm = requests.rid + 1
    cold = warm + 1
    stream = requests.client.proc.stdin
    start = time.monotonic()
    stream.write(struct.pack("<4I", 1, warm, len(long_ids), 8))
    stream.write(struct.pack(f"<{len(long_ids) - 1}I", *long_ids[:-1]))
    # Finish the long ADD and submit its cold peer in one atomic pipe write.
    cold_add = struct.pack("<4I", 1, cold, len(short_ids), 8) + struct.pack(f"<{len(short_ids)}I", *short_ids)
    stream.write(struct.pack("<I", long_ids[-1]) + cold_add)
    replies = requests.receive([warm, cold], start)
    assert replies[warm].cached == chunk and replies[cold].cached == 0
    assert long_ref.tokens and replies[warm].tokens == long_ref.tokens
    assert short_ref.tokens and replies[cold].tokens == short_ref.tokens
    assert replies[warm].ttft < replies[cold].ttft, "cache hit queued behind more uncached tokens"
    print(
        f"Cached scheduling: {len(long_ids)} tokens ({chunk} cached) {replies[warm].ttft:.6f}s, "
        f"{len(short_ids)} cold {replies[cold].ttft:.6f}s, "
        f"{len(long_ref.tokens) + len(short_ref.tokens)} greedy tokens matched",
        flush=True,
    )
    requests.client.send_cancel(warm)
    requests.rid = cold
    requests.forget()


def parity(requests, ids, chunk, tail):
    def boundary(n):
        return (n - tail) // chunk * chunk

    saved = boundary(len(ids))
    assert saved > 0
    short = ids[: saved + tail]
    branch = ids[: saved + 1] + [321] + ids[saved + 2 :]
    if branch == ids:
        branch[saved + 1] = 123
    lookahead = list(ids)
    lookahead[saved] ^= 1
    early = list(ids)
    early[min(saved - 1, 2047)] ^= 1
    cases = {"base": ids, "shorter": short, "branch": branch, "lookahead": lookahead, "early": early}

    def cold_reference(prompt):
        reply = requests.run(prompt, 0)
        assert reply.tokens, "parity needs at least the first token"
        requests.forget()
        return reply

    refs = {name: cold_reference(prompt) for name, prompt in cases.items()}
    turn = ids
    output = refs["base"].tokens
    for name in ("turn2", "turn3"):
        turn = turn + output + ids[-chunk:]
        cases[name] = turn
        refs[name] = cold_reference(turn)
        output = refs[name].tokens

    cold = requests.run(ids, 0)
    warm = requests.run(ids, saved)
    assert cold.tokens == warm.tokens == refs["base"].tokens
    assert set(cold.spec) == {"F" if tail > 1 else "M"}, cold.spec
    assert cold.spec == warm.spec == refs["base"].spec
    print(
        f"{len(ids)} tokens, {saved} cached, cold {cold.ttft:.6f}s, warm {warm.ttft:.6f}s, "
        f"{cold.ttft / warm.ttft:.2f}x",
        flush=True,
    )
    saturated(requests, ids, saved, cold)
    for name, expected in [
        ("shorter", saved),
        ("branch", saved),
        ("lookahead", 0),
        ("early", 0),
        ("turn2", saved),
        ("turn3", boundary(len(cases["turn2"]))),
    ]:
        reply = requests.run(cases[name], expected)
        assert reply.tokens == refs[name].tokens and reply.spec == refs[name].spec, (name, reply, refs[name])
        if expected == 0:
            requests.forget()
    requests.forget()
    print("Exact generated lengths:", {name: len(reply.tokens) for name, reply in refs.items()})
    return cold.ttft * chunk / len(ids)


def lifecycle(requests, chunk, tail, chunk_seconds):
    def saved(n):
        return max(0, (n - tail) // chunk) * chunk

    p = [300 + i % 97 for i in range(tail + 4 * chunk + 9)]
    b = p[: tail + 2 * chunk + 9]
    b[chunk + tail] += 1
    # Populate both slots with compatible checkpoints using a concurrent ADD.
    earlier = p[: tail + chunk + 9]
    requests.rid += 1
    first = requests.rid
    requests.client.send_add(first, earlier, 1)
    requests.rid += 1
    requests.client.send_add(requests.rid, p, 1)
    replies = requests.receive([first, requests.rid], time.monotonic())
    assert all(reply.cached == 0 for reply in replies.values())
    requests.run(p, saved(len(p)), 1)
    requests.run(b, saved(len(earlier)), 1)

    miss = [v + 500 for v in p]
    requests.run(miss, 0, 1)
    # Let prefill start on a multi-chunk suffix before cancelling its warm slot.
    extension = miss + miss[: 2 * chunk]
    aborted = requests.run(extension, saved(len(miss)), 128, cancel_on="P", cancel_delay=chunk_seconds / 2)
    assert not aborted.tokens
    requests.run(extension, 0, 128, cancel_on="T")
    requests.run(extension, 0, 1)
    requests.run([], None)
    requests.run([0xFFFFFFFF], None)
    requests.run(extension, None, 0)
    requests.run([19] * requests.client.max_ctx, None)
    requests.run(extension, saved(len(extension)), 1)

    tiny = [51, 52, 53, 54, 55, 56]
    expected = 0 if tail > 1 else len(tiny)
    cold = requests.run(tiny, 0)
    requests.run([901, 902], 0, 1)
    warm = requests.run(tiny, expected)
    assert cold.tokens and cold.tokens == warm.tokens and cold.spec == warm.spec
    sampled = requests.run(tiny, expected, 1, seed=123)
    requests.forget()
    cold_sample = requests.run(tiny, 0, 1, seed=123)
    assert sampled.tokens == cold_sample.tokens

    if tail == 1:
        requests.run(tiny + [57], 0, 1)
        edge = [87] * (chunk + 1)
        requests.run(edge, 0, 1)
        cold = requests.run(edge[:-1], 0)
        warm = requests.run(edge[:-1], chunk)
        assert cold.tokens and cold.tokens == warm.tokens and cold.spec == warm.spec

    # Fill every slot with disjoint prefixes, refresh the oldest, then evict.
    prompts = [[i + 1000] * (tail + chunk + 1) for i in range(requests.client.max_slots + 1)]
    size = saved(len(prompts[0]))
    for prompt in prompts[:-1]:
        requests.run(prompt, 0, 1)
    requests.run(prompts[0], size, 1)
    requests.run(prompts[-1], 0, 1)
    requests.run(prompts[0], size, 1)
    requests.run(prompts[1], 0, 1)
    print("Admission, cancellation, empty and invalid input, exact repeats and LRU passed", flush=True)


def token_prefill(requests):
    ids = [300 + i % 17 for i in range(43)]
    longer = ids + [19, 20, 21]
    lookahead = ids[:-1] + [500]
    cold = {}
    for name, prompt in (("base", ids), ("longer", longer), ("lookahead", lookahead)):
        cold[name] = requests.run(prompt, 0)
        requests.forget()
    saved = len(ids) - 1
    for name, prompt, cached in (("base", ids, saved), ("longer", longer, saved), ("lookahead", lookahead, 0)):
        requests.run(ids, 0)
        reply = requests.run(prompt, cached)
        assert reply.tokens and reply.tokens == cold[name].tokens and reply.spec == cold[name].spec
        requests.forget()
    print("Token prefill repeat, extension and lookahead miss passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--chunk", type=int, default=512, help="prefill build width")
    parser.add_argument("--prompt-ids", type=Path, help="little-endian uint32 token IDs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dflash2", action="store_true", help="expect an enabled 2048-token draft window")
    mode.add_argument("--token-prefill", action="store_true", help="test a dense PF=0 build")
    args = parser.parse_args()
    ids = [1500 + i % 267 for i in range(8166)]
    if args.prompt_ids:
        ids = [v for (v,) in struct.iter_unpack("<I", args.prompt_ids.read_bytes())]
    os.environ["PLASM_DFLASH2"] = "1" if args.dflash2 else "0"
    client = CBClient(args.engine, args.model_dir)
    try:
        requests = Requests(client)
        if args.token_prefill:
            token_prefill(requests)
            return
        assert client.max_slots >= 2
        tail = 2048 if args.dflash2 else 1
        assert len(ids) + 2 * args.chunk + 48 <= client.max_ctx
        if not args.dflash2:
            cached_prefill_order(requests, args.chunk)
        chunk_seconds = parity(requests, ids, args.chunk, tail)
        lifecycle(requests, args.chunk, tail, chunk_seconds)
    finally:
        client.close()


if __name__ == "__main__":
    main()
