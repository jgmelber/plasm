#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Baseline for the Ergo serving work: the unmodified Muse Spark TP4 engine behind serving/openai_proxy.py, driven by
# the AgentX client (scripts/agentx_run.sh). Proves the serve -> proxy -> aiperf path on 4 real GPUs before the Ergo
# fork replaces the model (docs/AGENTX_PLAN.md).
#
#   scripts/muse_baseline.sh            # build, start the engine on :18080, one short AgentX point at c=4
#   CONC=16 DURATION=900 scripts/muse_baseline.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../../../.." && pwd)
MUSE=$ROOT/arch/gfx1250/engines/muse_spark
MODEL=${MUSE_MODEL:-/data/Muse-Spark-Open-816B-A42B-Quark-MXFP4}
PORT=${ENGINE_PORT:-18080}
OUT=${OUT:-/data/agentx/muse_baseline_$(date -u +%Y%m%dT%H%M%S)}
mkdir -p "$OUT"
export PATH=$HOME/plasm_work/tools/nasm/usr/bin:$PATH

make -C "$MUSE" -j16 SPX_TP4=1 CB_PROFILE=0 > "$OUT/build.log" 2>&1
# --serve: muse_main.asm (n_shards 65, 4 GPUs, kernels in build/)
(cd "$MUSE" && setsid ./build/muse_spark_kfd "$MODEL" 65 4 16 build --serve "$PORT" > "$OUT/engine.log" 2>&1 &)
echo "engine starting (log $OUT/engine.log)"
for _ in $(seq 360); do
  curl -sf --max-time 3 "http://127.0.0.1:$PORT/health" > /dev/null && break
  sleep 5
done
curl -sf --max-time 3 "http://127.0.0.1:$PORT/health" || { echo "engine did not come up"; tail -20 "$OUT/engine.log"; exit 1; }
echo
MODEL_DIR=$MODEL SERVED=muse ERGO_ENGINE_PORT=$PORT CONC=${CONC:-4} DURATION=${DURATION:-120} OUT=$OUT \
  WARMUP_GRACE=${WARMUP_GRACE:-60} EXTRA_AIPERF=${EXTRA_AIPERF:---unsafe-override} "$HERE/agentx_run.sh"
echo "stop the engine with: curl -s -X POST http://127.0.0.1:$PORT/shutdown"
