# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run a short, non-submission AgentX C1 diagnostic on four exclusive SPX GPUs.

The local Weka sample contains complete requests, but only a prefix of each
trajectory. The harness flags mark both this subset and the shortened profile
as scenario overrides. This script never truncates tokens to fit the engine.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
PROXY = ROOT.parents[3] / "serving/openai_proxy.py"
# The first four traces in the June corpus that begin with two short turns
# sharing the same hash sequence. Preserve the trace IDs for synthesis.
PAIRS = {
    "55585e80d717eb04ce0a145395cbcaa15f27",
    "61c4d4d16f2ff84b31dc5970560c55d07dc7",
    "7ff48bb238572dba164f441fc274d0cb6e52",
    "8e9656e01451be8f2bfcad65595a5d48fd7a",
}


def subset(dataset, target, pairs):
    target.mkdir()
    needed = set(PAIRS) if pairs else {"002001296e8a8c38ad9d7cc436d691afc602"}
    with dataset.open("rb") as stream:
        for line in stream:
            # Match only the fixed IDs above and decode one trajectory at a time.
            if not any(key.encode() in line for key in needed):
                continue
            trace = json.loads(line)
            if trace["id"] not in needed:
                continue
            needed.remove(trace["id"])
            trace["requests"] = trace["requests"][: 2 if pairs else 1]
            (target / f"{trace['id']}.json").write_text(json.dumps(trace))
            if not needed:
                return
    raise ValueError(f"Expected cc-traces-weka-062126, missing traces {needed}")


def wait_health(proc, url, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited with status {proc.returncode}")
        try:
            with urlopen(url + "/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError(url)


def run(a):
    if not shutil.which("agentx"):
        raise SystemExit("Install agentx-harness==1.0.14 into the active Python environment")
    if (ROOT / "build/.spx_tp4").read_text().strip() != "1":
        raise SystemExit("Build SPX_TP4=1 before running")
    a.out.mkdir(parents=True, exist_ok=False)
    data = a.out / "subset"
    subset(a.traces, data, a.pairs)
    # Allocate loopback ports before starting either process.
    with socket.socket() as x, socket.socket() as y:
        x.bind(("127.0.0.1", 0))
        y.bind(("127.0.0.1", 0))
        backend, proxy = x.getsockname()[1], y.getsockname()[1]
    base = f"http://127.0.0.1:{backend}"
    url = f"http://127.0.0.1:{proxy}"
    cpu = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        ROCR_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
    )
    agent = [
        "agentx",
        "profile",
        "--url",
        url,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        a.model.name,
        "--tokenizer",
        str(a.model),
        "--concurrency",
        "1",
        "--custom-dataset-type",
        "weka_trace",
        "--input-file",
        str(data),
        "--output-artifact-dir",
        str(a.out / "profile"),
        "--no-gpu-telemetry",
        "--benchmark-duration",
        str(a.seconds),
        "--warmup-requests-per-lane",
        "1",
        "--unsafe-override",
        "--num-dataset-entries",
        str(len(PAIRS) if a.pairs else 1),
        "--extra-inputs",
        "ignore_eos:true",
        "--ui",
        "none",
    ]
    print(f"Non-submission C1 diagnostic. Artifacts in {a.out}", flush=True)
    with (a.out / "engine.log").open("w") as engine, (a.out / "proxy.log").open("w") as log:
        guard = subprocess.Popen(
            [
                sys.executable,
                "spx_run.py",
                "--timeout",
                str(a.seconds + 360),
                "build/minimax_m31_kfd",
                "--model-dir",
                str(a.model),
                "--serve",
                str(backend),
                *(["--timings"] if a.timings else []),
            ],
            cwd=ROOT,
            stdout=engine,
            stderr=subprocess.STDOUT,
        )
        ready = False
        frontend = None
        try:
            wait_health(guard, base, 180)
            ready = True
            frontend = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(PROXY),
                    "--model-dir",
                    str(a.model),
                    "--hf-tokenizer",
                    "--port",
                    str(proxy),
                    "--backend-port",
                    str(backend),
                ],
                env=cpu,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            wait_health(frontend, url, 30)
            if a.check:
                subprocess.run([sys.executable, str(ROOT / "check_c1.py"), "--port", str(proxy)], env=cpu, check=True)
                with urlopen(base + "/flush_cache", data=b"", timeout=5) as resp:
                    resp.read()
            with (a.out / "agentx.log").open("w") as out:
                subprocess.run(
                    agent, env=cpu, stdout=out, stderr=subprocess.STDOUT, timeout=a.seconds + 150, check=True
                )
        finally:
            if frontend is not None:
                frontend.terminate()
                frontend.wait(timeout=10)
            if ready and guard.poll() is None:
                try:
                    with urlopen(base + "/shutdown", data=b"", timeout=75) as resp:
                        resp.read()
                except OSError:
                    pass
            if guard.wait() != 0:
                raise RuntimeError(f"Check GPU cleanup and {engine.name}")
    result = json.loads((a.out / "profile/profile_export_aiperf.json").read_text())
    for k in (
        "request_count",
        "request_error_rate",
        "input_sequence_length",
        "time_to_first_token",
        "inter_token_latency",
        "request_latency",
    ):
        print(k, result[k])
    # The summary excludes warmup. A missing first token would otherwise
    # silently invalidate TTFT even with a zero aggregate error rate.
    with (a.out / "profile/profile_export.jsonl").open() as records:
        for record in map(json.loads, records):
            if record.get("error") or record["metadata"].get("context_overflow_skip"):
                raise RuntimeError(f"Invalid {record['metadata']['phase_kind']} record. Inspect profile_export.jsonl")
    if result["request_error_rate"]["avg"] != 0 or result["request_count"]["avg"] < 1:
        raise RuntimeError("AgentX reported missing or failed requests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "traces", "out"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--timings", action="store_true", help="Synchronize each decode phase for diagnostic timing")
    p.add_argument("--pairs", action="store_true", help="Use four two-turn prefixes instead of the first turn")
    p.add_argument("--check", action="store_true", help="Run proxy and KV correctness checks before the diagnostic")
    p.add_argument("--seconds", type=int, default=65)
    args = p.parse_args()
    if args.seconds < 1:
        p.error("Profile duration must be positive")
    run(args)
