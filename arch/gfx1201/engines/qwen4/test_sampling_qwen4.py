#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root.

"""Comprehensive verification & 6-column benchmark for Qwen4 seeded card sampling
and exact maximal-coupling speculative rejection sampling (DFlash2 + MTP=3 + CB).
"""

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


def uniq4_ratio(text: str) -> float:
    words = text.split()
    if len(words) < 4:
        return 1.0
    grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    return len(set(grams)) / max(1, len(grams))


def read_gpu_mem_gib(drm_card: str) -> float:
    total = 0
    for name in ("mem_info_vram_used", "mem_info_gtt_used"):
        p = f"/sys/class/drm/{drm_card}/device/{name}"
        if os.path.exists(p):
            with contextlib.suppress(OSError), open(p) as f:
                total += int(f.read().strip())
    return total / (1024**3)


def detect_drm_card() -> str:
    env_card = os.environ.get("DRM_CARD", "")
    if env_card and os.path.exists(f"/sys/class/drm/{env_card}/device/mem_info_vram_used"):
        return env_card
    for c in ("card1", "card0", "card2"):
        if os.path.exists(f"/sys/class/drm/{c}/device/mem_info_vram_used"):
            return c
    return "card0"


class OpenAIServer:
    def __init__(self, server_py, engine_bin, gguf, udata, model_dir, port, sf, log_path, extra_env=None):
        self.port = port
        self.log_path = log_path
        self.sf = sf
        env = os.environ.copy()
        env["PLASM_MODEL_DIR"] = model_dir
        if extra_env:
            env.update(extra_env)
        cmd = [
            sys.executable,
            "-I",
            server_py,
            "--engine",
            engine_bin,
            "--gguf",
            gguf,
            "--udata",
            udata,
            "--model-dir",
            model_dir,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.sf, stderr=subprocess.STDOUT)

    def wait_ready(self, timeout_s=120):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                self.sf.flush()
                self.sf.seek(0)
                raise RuntimeError(f"Server exited rc={self.proc.returncode}:\n{self.sf.read()[-1500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except (OSError, urllib.error.URLError):
                time.sleep(0.5)
        self.sf.flush()
        self.sf.seek(0)
        raise RuntimeError(f"Server start timeout:\n{self.sf.read()[-1500:]}")

    def close(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def post_raw(self, path, payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def stream_chat(self, messages, max_tokens, drm_card, **params):
        self.sf.flush()
        pos_before = os.path.getsize(self.log_path)
        payload = {
            "model": "qwen4",
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        payload.update(params)
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        t_first = None
        chunks = []
        ptok = ctok = 0
        peak_gib = read_gpu_mem_gib(drm_card)
        with urllib.request.urlopen(req, timeout=420) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    ptok = obj["usage"].get("prompt_tokens", ptok)
                    ctok = obj["usage"].get("completion_tokens", ctok)
                ch = obj.get("choices") or []
                if ch:
                    delta = ch[0].get("delta", {})
                    txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if txt:
                        if t_first is None:
                            t_first = time.monotonic()
                            peak_gib = max(peak_gib, read_gpu_mem_gib(drm_card))
                        chunks.append(txt)
        t_end = time.monotonic()
        peak_gib = max(peak_gib, read_gpu_mem_gib(drm_card))
        time.sleep(0.05)
        self.sf.flush()
        with open(self.log_path) as rf:
            rf.seek(pos_before)
            tail = rf.read()
        hit_str = "-"
        m = re.search(r"\[spec-stats\]\s+mode=(\S+)\s+attempts=(\d+)\s+accepts=(\d+)\s+drafted=(\d+)", tail)
        if m and int(m.group(4)) > 0:
            pct = 100.0 * int(m.group(3)) / int(m.group(4))
            hit_str = f"{pct:.1f}% ({m.group(1)})"
        ttft = (t_first - t0) if t_first else (t_end - t0)
        wall = t_end - t0
        pf_tps = ptok / ttft if ttft > 0 else 0.0
        dec_s = (t_end - t_first) if (t_first and t_end > t_first) else 0.0
        dec_tps = (ctok - 1) / dec_s if (ctok > 1 and dec_s > 0) else 0.0
        text = "".join(chunks)
        return {
            "text": text,
            "sha": hashlib.sha256(text.encode()).hexdigest()[:16],
            "ptok": ptok,
            "ctok": ctok,
            "pf_tps": pf_tps,
            "dec_tps": dec_tps,
            "ttft": ttft,
            "wall": wall,
            "spec": hit_str,
            "mem": peak_gib,
            "uniq4": uniq4_ratio(text),
        }


@contextlib.contextmanager
def run_server(server_py, engine_bin, gguf, udata, model_dir, port, extra_env=None, log_path="/tmp/q4_samp.log"):
    with pathlib.Path(log_path).open("w+") as sf:
        srv = OpenAIServer(server_py, engine_bin, gguf, udata, model_dir, port, sf, log_path, extra_env=extra_env)
        try:
            srv.wait_ready()
            yield srv
        finally:
            srv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cb", required=True, help="multi-slot CB binary, 4 slots or more (e.g. 32K x 4 or 16K x 8)")
    ap.add_argument("--cb1", default="", help="optional 1-slot long-ctx CB binary (e.g. 136K/160K x 1)")
    ap.add_argument("--cb-pf0", default="", help="optional PF=0 CB binary (make PF=0 cb), 4 slots or more")
    ap.add_argument("--server", required=True, help="path to plasm_openai.py")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--udata", required=True)
    ap.add_argument("--coding-json", default="", help="optional 16K coding.json path for p01 benchmark")
    ap.add_argument("--port", type=int, default=18695)
    args = ap.parse_args()

    drm_card = detect_drm_card()
    short_msgs = [{"role": "user", "content": "Write a concise 4-sentence explanation of how GPU memory caches work."}]
    card_params = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}

    print(f"=== Qwen4 Seeded Card Sampling & Speculative Verification (DRM={drm_card}) ===", flush=True)

    # --- Phase 1: Multi-slot CB (DFlash2 + N=4 Batch Invariance + Validation) ---
    # DFlash2 is opt-in (the engine's default is MTP=3): PLASM_DFLASH2=1 reaches the engine through the server.
    with run_server(
        args.server,
        args.cb,
        args.gguf,
        args.udata,
        args.model_dir,
        args.port,
        extra_env={"PLASM_DFLASH2": "1"},
        log_path="/tmp/q4_samp_cb.log",
    ) as srv:
        # Gate 1: HTTP 400 validation on invalid sampling fields
        bad_cases = [
            {"temperature": -0.1},
            {"temperature": True},
            {"top_p": 0.0},
            {"top_p": 1.1},
            {"top_k": -1},
            {"top_k": True},
            {"min_p": -0.1},
            {"min_p": 1.0},
            {"seed": True},
        ]
        for bc in bad_cases:
            p = {"model": "qwen4", "messages": short_msgs, "max_tokens": 8}
            p.update(bc)
            code, body = srv.post_raw("/v1/chat/completions", p)
            assert code == 400, f"Expected 400 for {bc}, got {code}: {body}"
        print("Gate 1 [HTTP 400 sampling param validation]: PASS (9/9 rejected)", flush=True)

        # Gate 2: temperature=0 (cmd=1) vs temperature=1.0, top_k=1, seed=1234 (cmd=3)
        r_g0 = srv.stream_chat(short_msgs, 64, drm_card, temperature=0.0)
        r_tk1 = srv.stream_chat(short_msgs, 64, drm_card, temperature=1.0, top_k=1, top_p=1.0, min_p=0.0, seed=1234)
        assert r_g0["text"] == r_tk1["text"], f"top_k=1 mismatch:\nG0={r_g0['text']!r}\nTK1={r_tk1['text']!r}"
        print(
            f"Gate 2 [temp=0 vs temp=1.0 top_k=1 exact match]: PASS (sha={r_g0['sha']}, spec={r_g0['spec']})",
            flush=True,
        )

        # Gate 3: Card determinism (seed=1234 twice), diversity (1234 vs 4321), coherence (uniq4 > 0.60), omitted seed
        r_c1 = srv.stream_chat(short_msgs, 96, drm_card, seed=1234, **card_params)
        r_c2 = srv.stream_chat(short_msgs, 96, drm_card, seed=1234, **card_params)
        r_c3 = srv.stream_chat(short_msgs, 96, drm_card, seed=4321, **card_params)
        assert r_c1["text"] == r_c2["text"], f"Seed=1234 not deterministic: {r_c1['sha']} vs {r_c2['sha']}"
        assert r_c1["text"] != r_c3["text"], "Seed=1234 and seed=4321 produced identical output!"
        assert r_c1["uniq4"] > 0.60 and r_c3["uniq4"] > 0.60, f"Low uniq4: {r_c1['uniq4']:.2f}, {r_c3['uniq4']:.2f}"
        r_rand1 = srv.stream_chat(short_msgs, 64, drm_card, **card_params)
        r_rand2 = srv.stream_chat(short_msgs, 64, drm_card, **card_params)
        assert r_rand1["text"] != r_rand2["text"], "Omitted seed produced identical outputs!"
        # Also test min_p=0.05 + top_k=0 (full top-512)
        r_mp1 = srv.stream_chat(short_msgs, 64, drm_card, temperature=1.0, top_p=0.95, top_k=0, min_p=0.05, seed=777)
        r_mp2 = srv.stream_chat(short_msgs, 64, drm_card, temperature=1.0, top_p=0.95, top_k=0, min_p=0.05, seed=777)
        assert r_mp1["text"] == r_mp2["text"] and r_mp1["uniq4"] > 0.60
        print(
            f"Gate 3 [Card determinism/diversity/min_p]: PASS "
            f"(s1234={r_c1['sha']} uniq4={r_c1['uniq4']:.2f} spec={r_c1['spec']} | "
            f"s4321={r_c3['sha']} uniq4={r_c3['uniq4']:.2f} | min_p={r_mp1['sha']})",
            flush=True,
        )

        # Gate 4: N=4 concurrent card batch invariance (all 4 seed=1234 == N=1 seed=1234) + mixed greedy/card batch!
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(srv.stream_chat, short_msgs, 96, drm_card, seed=1234, **card_params) for _ in range(4)]
            res_n4 = [f.result() for f in futs]
        for idx, rr in enumerate(res_n4):
            assert rr["text"] == r_c1["text"], f"N=4 slot {idx} mismatch vs N=1: {rr['sha']} vs {r_c1['sha']}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            f_mix = [
                ex.submit(srv.stream_chat, short_msgs, 64, drm_card, temperature=0.0),
                ex.submit(srv.stream_chat, short_msgs, 96, drm_card, seed=1234, **card_params),
                ex.submit(srv.stream_chat, short_msgs, 96, drm_card, seed=4321, **card_params),
                ex.submit(srv.stream_chat, short_msgs, 64, drm_card, temperature=0.0),
            ]
            res_mix = [f.result() for f in f_mix]
        assert res_mix[0]["text"] == r_g0["text"] and res_mix[3]["text"] == r_g0["text"], "Mixed batch greedy mismatch!"
        assert res_mix[1]["text"] == r_c1["text"] and res_mix[2]["text"] == r_c3["text"], "Mixed batch card mismatch!"
        print(
            f"Gate 4 [N=4 card & mixed greedy+card batch invariance]: PASS (4/4 exact vs N=1, sha={r_c1['sha']})",
            flush=True,
        )

    # --- Gate 5: PLASM_DFLASH2=0 (MTP=3) card exact parity vs DFlash2 ---
    with run_server(
        args.server,
        args.cb,
        args.gguf,
        args.udata,
        args.model_dir,
        args.port,
        extra_env={"PLASM_DFLASH2": "0"},
        log_path="/tmp/q4_samp_mtp.log",
    ) as srv_mtp:
        r_m_g0 = srv_mtp.stream_chat(short_msgs, 64, drm_card, temperature=0.0)
        r_m_c1 = srv_mtp.stream_chat(short_msgs, 96, drm_card, seed=1234, **card_params)
        assert r_m_g0["text"] == r_g0["text"], f"MTP=3 greedy mismatch vs DFlash2: {r_m_g0['sha']} vs {r_g0['sha']}"
        assert r_m_c1["text"] == r_c1["text"], f"MTP=3 card mismatch vs DFlash2: {r_m_c1['sha']} vs {r_c1['sha']}"
        print(
            f"Gate 5 [DFlash2 vs MTP=3 exact card parity (seed=1234)]: PASS "
            f"(EXACT sha={r_m_c1['sha']}, MTP spec={r_m_c1['spec']})",
            flush=True,
        )

    # --- Gate 6: 16K p01 (coding.json) 6-column benchmark (greedy vs card DFlash2 vs card MTP=3) ---
    if args.coding_json and os.path.exists(args.coding_json):
        with open(args.coding_json) as cf:
            coding = json.load(cf)
        msgs_16k = coding["messages"]
        bin_16k = args.cb1 or args.cb
        print(f"\n=== Gate 6: 16K p01 (coding.json, max_tokens=1024) on {os.path.basename(bin_16k)} ===", flush=True)
        rows = []

        with run_server(
            args.server,
            bin_16k,
            args.gguf,
            args.udata,
            args.model_dir,
            args.port,
            extra_env={"PLASM_DFLASH2": "1"},
            log_path="/tmp/q4_samp_16k_df.log",
        ) as srv16:
            # Warmup
            srv16.stream_chat(short_msgs, 8, drm_card, temperature=0.0)
            rg = srv16.stream_chat(msgs_16k, 1024, drm_card, temperature=0.0)
            rc_df = srv16.stream_chat(msgs_16k, 1024, drm_card, seed=1234, **card_params)
            rc_df2 = srv16.stream_chat(msgs_16k, 1024, drm_card, seed=1234, **card_params)
            assert rc_df["text"] == rc_df2["text"], "16K card seed=1234 not deterministic!"
            assert rc_df["uniq4"] > 0.60, f"16K card low uniq4={rc_df['uniq4']:.2f}"
            rows.append(("16K greedy (DFlash2)", rg))
            rows.append(("16K card s1234 (DFlash2)", rc_df))

        with run_server(
            args.server,
            bin_16k,
            args.gguf,
            args.udata,
            args.model_dir,
            args.port,
            extra_env={"PLASM_DFLASH2": "0"},
            log_path="/tmp/q4_samp_16k_mtp.log",
        ) as srv16m:
            srv16m.stream_chat(short_msgs, 8, drm_card, temperature=0.0)
            rc_mtp = srv16m.stream_chat(msgs_16k, 1024, drm_card, seed=1234, **card_params)
            rows.append(("16K card s1234 (MTP=3)", rc_mtp))
            exact_16k = rc_df["text"] == rc_mtp["text"]
            print(
                f"  16K card DFlash2 vs MTP=3 parity: EXACT={exact_16k} (DF={rc_df['sha']} vs MTP={rc_mtp['sha']})",
                flush=True,
            )
            assert exact_16k, "16K card DFlash2 vs MTP=3 mismatch!"

        print(
            "\n| Mode | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | uniq4 |",
            flush=True,
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|", flush=True)
        for label, r in rows:
            print(
                f"| {label} | {r['pf_tps']:.1f} | {r['dec_tps']:.2f} | {r['ttft']:.3f} | {r['wall']:.3f} | "
                f"{r['spec']} | {r['mem']:.2f} | {r['uniq4']:.2f} |",
                flush=True,
            )

    # --- Gate 7: PF=0 CB build (dense KV, per-token prefill, MTP=3): the checks of Gates 2-4 ---
    if args.cb_pf0:
        with run_server(
            args.server,
            args.cb_pf0,
            args.gguf,
            args.udata,
            args.model_dir,
            args.port,
            extra_env={"PLASM_DFLASH2": "0"},
            log_path="/tmp/q4_samp_pf0.log",
        ) as srv_pf0:
            p_g0 = srv_pf0.stream_chat(short_msgs, 64, drm_card, temperature=0.0)
            p_tk1 = srv_pf0.stream_chat(
                short_msgs, 64, drm_card, temperature=1.0, top_k=1, top_p=1.0, min_p=0.0, seed=1234
            )
            assert p_g0["text"] == p_tk1["text"], f"PF=0 top_k=1 mismatch:\nG0={p_g0['text']!r}\nTK1={p_tk1['text']!r}"
            p_c1 = srv_pf0.stream_chat(short_msgs, 96, drm_card, seed=1234, **card_params)
            p_c2 = srv_pf0.stream_chat(short_msgs, 96, drm_card, seed=1234, **card_params)
            p_c3 = srv_pf0.stream_chat(short_msgs, 96, drm_card, seed=4321, **card_params)
            assert p_c1["text"] == p_c2["text"], f"PF=0 seed=1234 not deterministic: {p_c1['sha']} vs {p_c2['sha']}"
            assert p_c1["text"] != p_c3["text"], "PF=0 seed=1234 and seed=4321 produced identical output!"
            assert p_c1["uniq4"] > 0.60 and p_c3["uniq4"] > 0.60, (
                f"PF=0 low uniq4: {p_c1['uniq4']:.2f}, {p_c3['uniq4']:.2f}"
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                f_pf0 = [
                    ex.submit(srv_pf0.stream_chat, short_msgs, 64, drm_card, temperature=0.0),
                    ex.submit(srv_pf0.stream_chat, short_msgs, 96, drm_card, seed=1234, **card_params),
                    ex.submit(srv_pf0.stream_chat, short_msgs, 96, drm_card, seed=4321, **card_params),
                    ex.submit(srv_pf0.stream_chat, short_msgs, 64, drm_card, temperature=0.0),
                ]
                res_pf0 = [f.result() for f in f_pf0]
            assert res_pf0[0]["text"] == p_g0["text"] and res_pf0[3]["text"] == p_g0["text"], (
                "PF=0 mixed batch greedy mismatch!"
            )
            assert res_pf0[1]["text"] == p_c1["text"] and res_pf0[2]["text"] == p_c3["text"], (
                "PF=0 mixed batch card mismatch!"
            )
            print(
                f"Gate 7 [PF=0 CB top_k=1 exact, card determinism/diversity, mixed batch invariance]: PASS "
                f"(greedy={p_g0['sha']} | s1234={p_c1['sha']} uniq4={p_c1['uniq4']:.2f} spec={p_c1['spec']} | "
                f"s4321={p_c3['sha']} uniq4={p_c3['uniq4']:.2f})",
                flush=True,
            )

    print("\nALL SAMPLING & SPECULATIVE VERIFICATION GATES PASSED!", flush=True)


if __name__ == "__main__":
    main()
