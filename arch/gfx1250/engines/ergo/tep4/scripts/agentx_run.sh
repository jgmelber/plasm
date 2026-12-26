#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# One AgentX point against the Ergo plasm engine (docs/AGENTX_PLAN.md).
#
#   ERGO_ENGINE_PORT=18080 CONC=32 DURATION=1800 OUT=/data/agentx/ergo_c32 scripts/agentx_run.sh
#
# Expects the engine (ergo_serve, token-id backend protocol of serving/openai_proxy.py) listening on
# $ERGO_ENGINE_PORT. Starts the OpenAI proxy (HF tokenizer + Ergo chat template, exact vs HF) on port 8000 inside
# the AgentX client image (it has transformers), then runs aiperf's inferencex-agentx-mvp scenario with the
# client flags of /data/agentx_soak.sh. AgentX reports client metrics from the artifacts in $OUT.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../../.." && pwd)
MODEL_DIR=${MODEL_DIR:-/mnt/data/models/Ergo}
SERVED=${SERVED:-ergo}
IMAGE=${IMAGE:-agentx-client:1016}
ENGINE_PORT=${ERGO_ENGINE_PORT:-18080}
PROXY_PORT=${PROXY_PORT:-8000}
CONC=${CONC:-32}
DURATION=${DURATION:-1800}     # < 900 needs EXTRA_AIPERF=--unsafe-override
DATASET=${DATASET:-semianalysis_cc_traces_weka_062126_256k}
OUT=${OUT:-/data/agentx/ergo_c${CONC}_$(date -u +%Y%m%dT%H%M%S)}
mkdir -p "$OUT"

curl -sf --max-time 5 "http://127.0.0.1:$ENGINE_PORT/health" > /dev/null || {
  echo "engine not answering on :$ENGINE_PORT (start ergo_serve first)"; exit 1; }

PROXY=${CONTAINER_PREFIX:-plasm}_ergo_proxy_$$
docker run -d --rm --name "$PROXY" --network host -v "$ROOT/serving:/plasm_serving:ro" -v "$MODEL_DIR:$MODEL_DIR:ro" \
  --entrypoint python3 "$IMAGE" /plasm_serving/openai_proxy.py --model-dir "$MODEL_DIR" --hf-tokenizer \
  --model-name "$SERVED" --host 0.0.0.0 --port "$PROXY_PORT" --backend-port "$ENGINE_PORT" > "$OUT/proxy.id"
trap 'docker stop "$PROXY" > /dev/null 2>&1 || true' EXIT
for _ in $(seq 60); do
  curl -sf --max-time 3 "http://127.0.0.1:$PROXY_PORT/v1/models" > /dev/null && break
  sleep 2
done
curl -sf --max-time 3 "http://127.0.0.1:$PROXY_PORT/v1/models" > /dev/null || { echo "proxy did not come up"; exit 1; }

docker run --rm --name "${CONTAINER_PREFIX:-plasm}_aiperf_$$" --network host -e HF_HUB_OFFLINE= -e HF_DATASETS_OFFLINE= -e TRANSFORMERS_OFFLINE= -e HF_HOME=/data/agentx/.hf -v /data:/data -v "$MODEL_DIR:$MODEL_DIR:ro" --entrypoint bash "$IMAGE" -lc "
  aiperf profile --scenario inferencex-agentx-mvp \
    --url http://127.0.0.1:$PROXY_PORT \
    --endpoint /v1/chat/completions --endpoint-type chat --streaming \
    --model $SERVED \
    --tokenizer $MODEL_DIR \
    --concurrency $CONC \
    --benchmark-duration $DURATION \
    --max-context-length 163840 \
    --extra-inputs ignore_eos:true \
    --stats-interval 30 --random-seed 42 \
    --failed-request-threshold 0.90 \
    --num-warmup-sessions 1 \
    --warmup-grace-period ${WARMUP_GRACE:-900} \
    --use-server-token-count --no-gpu-telemetry \
    --public-dataset $DATASET \
    --output-artifact-dir $OUT/artifacts ${EXTRA_AIPERF:-}
" 2>&1 | tee "$OUT/aiperf.log"
