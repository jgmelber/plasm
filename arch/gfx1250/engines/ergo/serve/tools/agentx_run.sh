#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# One AgentX point (engine + OpenAI proxy + client) on four MI455X. Setup, model revisions and what to expect: see serve/AGENTX.md.
#
#   MODEL_DIR=/models/Ergo DRAFTER_DIR=/models/Ergo-dspark OUT=$PWD/run_c32 serve/tools/agentx_run.sh
set -euo pipefail
SERVE=$(cd "$(dirname "$0")/.." && pwd)
ROOT=$(cd "$SERVE/../../../../.." && pwd)
MODEL_DIR=${MODEL_DIR:?directory of Amazon-FMR/Ergo}
DRAFTER_DIR=${DRAFTER_DIR:?directory of Amazon-FMR/Ergo-dspark}
OUT=${OUT:?output directory}
CONC=${CONC:-32}
DURATION=${DURATION:-900}                       # seconds; the client refuses less than 900 without --unsafe-override
BUILD=${BUILD:-$SERVE/build}
PROXY_COMMIT=af9b093                            # serving/openai_proxy.py of this commit, see serve/AGENTX.md; PROXY=<file> overrides
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}  # the client downloads the trace dataset into it
IMAGE=${IMAGE:-agentx-client:1.0.14}
KSTAMP=${KSTAMP:-20}                            # kernel time stamps in every n-th forward, 0: none
ENGINE_PORT=${ENGINE_PORT:-18080}
PROXY_PORT=${PROXY_PORT:-8000}
read -r -a engine_args <<< "${ENGINE_ARGS:-}"

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [ -z "${PROXY:-}" ]; then
  PROXY=$OUT/openai_proxy.py
  git -C "$ROOT" show "$PROXY_COMMIT:serving/openai_proxy.py" > "$PROXY"
fi
if pgrep -x ergo_serve_kfd > /dev/null; then echo "an engine is already running"; exit 1; fi
docker image inspect "$IMAGE" > /dev/null 2>&1 || docker build -t "$IMAGE" -f "$SERVE/tools/agentx_client.Dockerfile" "$SERVE/tools"

stamps=()
[ "$KSTAMP" = 0 ] || stamps=(--kstamp "$OUT/ks.bin" "$KSTAMP")
ulimit -c 0
setsid "$BUILD/ergo_serve_kfd" "$MODEL_DIR" 65 4 --kern-dir "$BUILD" --serve "$ENGINE_PORT" --step-log "$OUT/steps.bin" \
  "${stamps[@]}" --dspark "$DRAFTER_DIR" --spec-k 6 --spec-al 3.96 "${engine_args[@]}" > "$OUT/serve.log" 2>&1 &
engine=$!
proxy=ergo_proxy_$$
cleanup() {
  docker stop "$proxy" > /dev/null 2>&1 || true
  for sig in INT TERM; do                       # never KILL: the process holds the GPUs
    kill -"$sig" "$engine" 2> /dev/null || return 0
    for _ in $(seq 60); do
      kill -0 "$engine" 2> /dev/null || return 0
      sleep 1
    done
  done
  echo "the engine (pid $engine) does not stop"
}
trap cleanup EXIT

until [[ $(curl -sf --max-time 3 "http://127.0.0.1:$ENGINE_PORT/health") == *'"ok"'* ]]; do
  kill -0 "$engine" 2> /dev/null || { tail -n 5 "$OUT/serve.log"; echo "the engine ended"; exit 1; }
  sleep 5
done
docker run -d --rm --name "$proxy" --network host -v "$PROXY:/openai_proxy.py:ro" -v "$MODEL_DIR:$MODEL_DIR:ro" --entrypoint python3 \
  "$IMAGE" /openai_proxy.py --model-dir "$MODEL_DIR" --hf-tokenizer --model-name Amazon-FMR/Ergo --host 127.0.0.1 \
  --port "$PROXY_PORT" --backend-port "$ENGINE_PORT" > /dev/null
proxy_up=0
for _ in $(seq 60); do
  curl -sf --max-time 3 "http://127.0.0.1:$PROXY_PORT/v1/models" > /dev/null && { proxy_up=1; break; }
  sleep 2
done
[ "$proxy_up" = 1 ] || { echo "the proxy did not start"; exit 1; }

short=()
[ "$DURATION" -ge 900 ] || short=(--unsafe-override)
rc=0
docker run --rm --name "ergo_agentx_$$" --network host -e HF_HOME=/hf -v "$HF_CACHE:/hf" -v "$OUT:$OUT" -v "$MODEL_DIR:$MODEL_DIR:ro" \
  "$IMAGE" agentx profile --url "http://127.0.0.1:$PROXY_PORT" --model Amazon-FMR/Ergo --tokenizer "$MODEL_DIR" \
  --concurrency "$CONC" --benchmark-duration "$DURATION" --tokenizer-trust-remote-code --output-artifact-dir "$OUT/client" \
  "${short[@]}" --public-dataset semianalysis_cc_traces_weka_062126 > "$OUT/client.log" 2>&1 || rc=$?
echo "client exit status $rc, results in $OUT/client"
exit "$rc"
