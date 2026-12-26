# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hardware repeatability regression for Muse serving on four gfx1250 devices.

Depends on PR #28 (safe SIGINT/SIGTERM drain before teardown).

Opt in on a dedicated four-device gfx1250 host with:
  PLASM_RUN_GFX1250_TP4=1
  PLASM_MUSE_MODEL_DIR=/path/to/Muse-Spark-Open-816B-A42B-Quark-MXFP4
  PLASM_MUSE_DFLASH2_DIR=/path/to/Muse-Spark-Open-DFlash2  (for draft-on test)

Optional:
  PLASM_MUSE_ENGINE_DIR=/path/to/prebuilt/muse_spark  (skip temporary TP4 build)

Verifies that 10 consecutive requests of the frozen 1,020-token prompt fixture
(`repeatability_prompt_1020.json`) produce identical 64-token outputs across:
  - Draft off: 10 cold trials (flushed before each trial) and 10 warm trials
    (prefix cache hit on 1,008 tokens, M=12 suffix).
  - Draft on:  10 cold trials and 10 warm trials (1,008-token cache hit),
    plus equality between warm draft-on and warm draft-off on all 64 tokens
    for this fixture.
"""

import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
FIXTURE_PATH = Path(__file__).resolve().with_name("repeatability_prompt_1020.json")
PROMPT_LEN = 1020
EXPECTED_WARM_SKIP = ((PROMPT_LEN - 1) // 16) * 16  # 1008
MAX_TOKENS = 64
TRIALS = 10

COPY_SUBDIRS = (
    "arch/gfx1250/engines/muse_spark",
    "arch/gfx1250/runtime",
    "toolchain/isa",
    "tools/prof",
    "serving",
)


def _kfd_pids():
    proc_dir = Path("/sys/class/kfd/kfd/proc")
    if not proc_dir.exists():
        return []
    return sorted(int(p.name) for p in proc_dir.iterdir() if p.name.isdigit())


def _pick_free_port(start=18600):
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free loopback port available")


def _require_tp4_host():
    if os.getenv("PLASM_RUN_GFX1250_TP4") != "1":
        pytest.skip("requires dedicated four-device host and PLASM_RUN_GFX1250_TP4=1")
    if not os.access("/dev/kfd", os.R_OK | os.W_OK):
        pytest.skip("requires KFD access")
    nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    versions = [
        line.split()[1]
        for p in nodes.glob("*/properties")
        for line in p.read_text().splitlines()
        if line.startswith("gfx_target_version ") and line.split()[1] != "0"
    ]
    if versions != ["120500"] * 4:
        pytest.skip("requires four gfx1250 devices in SPX mode")
    existing = _kfd_pids()
    if existing:
        pytest.skip(f"KFD devices busy with existing PIDs: {existing}")


def _require_model_dir():
    raw = os.getenv("PLASM_MUSE_MODEL_DIR")
    if not raw:
        pytest.skip("requires PLASM_MUSE_MODEL_DIR pointing to model files")
    model_dir = Path(raw).resolve()
    if not (model_dir / "config.json").is_file():
        pytest.skip(f"PLASM_MUSE_MODEL_DIR missing config.json: {model_dir}")
    return model_dir


def _require_dflash_dir():
    raw = os.getenv("PLASM_MUSE_DFLASH2_DIR")
    if not raw:
        pytest.skip("requires PLASM_MUSE_DFLASH2_DIR pointing to draft model files")
    dflash_dir = Path(raw).resolve()
    if not dflash_dir.is_dir():
        pytest.skip(f"PLASM_MUSE_DFLASH2_DIR does not exist: {dflash_dir}")
    return dflash_dir


def _load_prompt_ids():
    ids = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert isinstance(ids, list) and len(ids) == PROMPT_LEN
    assert all(isinstance(x, int) and x >= 0 for x in ids)
    return ids


def _copy_ignore(_directory, entries):
    return [e for e in entries if e == "build" or e.endswith((".o", ".bin"))]


@pytest.fixture(scope="module")
def tp4_engine_dir(tmp_path_factory):
    _require_tp4_host()
    prebuilt = os.getenv("PLASM_MUSE_ENGINE_DIR")
    if prebuilt:
        eng = Path(prebuilt).resolve()
        if not (eng / "build/muse_spark_kfd").is_file():
            pytest.skip(f"PLASM_MUSE_ENGINE_DIR missing build/muse_spark_kfd: {eng}")
        return eng
    for tool in ("gcc", "ld", "make", "nasm"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    root = tmp_path_factory.mktemp("muse_tp4_tree")
    for rel in COPY_SUBDIRS:
        shutil.copytree(REPO_ROOT / rel, root / rel, ignore=_copy_ignore)
    eng = root / "arch/gfx1250/engines/muse_spark"
    make = ["make", "-s", "-j4", "ARCH=gfx1250-strict", "SPX_TP4=1"]
    subprocess.run([*make, "all"], cwd=eng, check=True)
    subprocess.run([*make, "kernels"], cwd=eng / "serving", check=True)
    subprocess.run([*make, "kernel-bins"], cwd=eng / "dflash2", check=True)
    return eng


def _wait_ready(proc, log_path: Path, port: int, timeout_s: int = 180):
    needle = f"PLASM-SERVE-816B: listening on 127.0.0.1:{port}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        txt = log_path.read_text(errors="replace") if log_path.exists() else ""
        if needle in txt:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                    body = resp.read().decode("utf-8", errors="replace")
                    if resp.status == 200 and '"status":"ok"' in body and proc.poll() is None:
                        return
            except OSError:
                pass
        time.sleep(0.5)
    raise TimeoutError(f"server PID={proc.pid} did not become ready within {timeout_s}s")


@contextmanager
def _run_server(engine_dir: Path, model_dir: Path, dflash_dir: Path | None, log_path: Path):
    binary = (engine_dir / "build/muse_spark_kfd").resolve()
    if b"PLASM-SERVE-816B: drain complete" not in binary.read_bytes():
        pytest.skip("requires safe SIGINT drain support (PR #28) in muse_spark_kfd")
    port = _pick_free_port()
    cmd = [
        str(binary),
        str(model_dir),
        "65",
        "4",
        "16",
        "build",
    ]
    if dflash_dir is not None:
        cmd += ["--dflash2", str(dflash_dir)]
    cmd += ["--fp8-kv", "--serve", str(port)]
    env = os.environ.copy()
    env["PLASM_CB_FP8_KV"] = "1"
    ready = False
    body_err = None
    with log_path.open("w") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=engine_dir,
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            _wait_ready(proc, log_path, port)
            ready = True
            yield f"http://127.0.0.1:{port}"
        except BaseException as exc:
            body_err = exc
            raise
        finally:
            if proc.poll() is not None:
                if body_err is None:
                    raise RuntimeError(f"server exited unexpectedly before shutdown: rc={proc.returncode}")
            elif not ready:
                if body_err is None:
                    raise RuntimeError(f"startup timed out; PID={proc.pid} left unsignaled")
            else:
                os.kill(proc.pid, signal.SIGINT)
                try:
                    rc = proc.wait(timeout=60.0)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError(f"server PID={proc.pid} did not drain within 60s; left unsignaled") from exc
                if body_err is None:
                    assert rc == 0, f"server exited with rc={rc}"
    if body_err is None:
        log_txt = log_path.read_text(errors="replace")
        assert "PLASM-SERVE-816B: drain complete" in log_txt, "missing drain complete marker in server log"
        time.sleep(0.5)
        assert not _kfd_pids(), f"KFD PIDs still active after stop: {_kfd_pids()}"


def _flush_cache(url: str):
    req = urllib.request.Request(f"{url}/flush_cache", method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
        resp.read()


def _complete(url: str, prompt_ids: list[int]):
    payload = json.dumps(
        {
            "prompt_token_ids": prompt_ids,
            "max_tokens": MAX_TOKENS,
            "stream": False,
            "ignore_eos": True,
        }
    ).encode()
    req = urllib.request.Request(
        f"{url}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    usage = obj.get("usage", {})
    toks = (obj.get("choices") or [{}])[0].get("token_ids") or []
    return toks, usage.get("prefill_skipped_tokens", 0)


def _run_cold_and_warm(url: str, prompt_ids: list[int], label: str):
    cold_runs = []
    for _ in range(TRIALS):
        _flush_cache(url)
        toks, skip = _complete(url, prompt_ids)
        assert len(toks) == MAX_TOKENS
        assert skip == 0
        cold_runs.append(tuple(toks))
    assert len(set(cold_runs)) == 1, f"cold {label} diverged: {len(set(cold_runs))}/{TRIALS} unique"

    _flush_cache(url)
    _, seed_skip = _complete(url, prompt_ids)
    assert seed_skip == 0
    warm_runs = []
    for _ in range(TRIALS):
        toks, skip = _complete(url, prompt_ids)
        assert len(toks) == MAX_TOKENS
        assert skip == EXPECTED_WARM_SKIP
        warm_runs.append(tuple(toks))
    assert len(set(warm_runs)) == 1, f"warm {label} diverged: {len(set(warm_runs))}/{TRIALS} unique"
    return cold_runs[0], warm_runs[0]


@pytest.fixture(scope="module")
def draft_off_outputs(tp4_engine_dir, tmp_path_factory):
    model_dir = _require_model_dir()
    prompt_ids = _load_prompt_ids()
    log_path = tmp_path_factory.mktemp("muse_rep_off") / "srv_nodraft.log"
    with _run_server(tp4_engine_dir, model_dir, None, log_path) as url:
        return _run_cold_and_warm(url, prompt_ids, "draft-off")


def test_repeatability_draft_off_tp4(draft_off_outputs):
    cold_toks, warm_toks = draft_off_outputs
    assert len(cold_toks) == MAX_TOKENS
    assert len(warm_toks) == MAX_TOKENS


def test_repeatability_draft_on_tp4(tp4_engine_dir, draft_off_outputs, tmp_path):
    model_dir = _require_model_dir()
    dflash_dir = _require_dflash_dir()
    prompt_ids = _load_prompt_ids()
    _, warm_off = draft_off_outputs
    with _run_server(tp4_engine_dir, model_dir, dflash_dir, tmp_path / "srv_draft.log") as url:
        _, warm_on = _run_cold_and_warm(url, prompt_ids, "draft-on")
    assert warm_on == warm_off, "warm draft-on tokens differed from warm draft-off on frozen fixture"
