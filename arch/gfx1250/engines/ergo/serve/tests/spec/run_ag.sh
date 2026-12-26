#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# run_ag.sh <dir> [extra engine args...]: frozen copy of the engine build -> serve on 18080 -> AgentX c32 8 min
# (kstamp every 20th step, step log) -> stop the server. Refuses to start if an engine is already running.
set -u
MODEL=${MODEL:-/mnt/data/models/Ergo}
E=$1; shift
SERVE=$(cd "$(dirname "$0")/../.." && pwd)
if pgrep -f '[e]rgo_serve_kfd' >/dev/null; then echo "an ergo_serve_kfd is already running"; exit 1; fi
mkdir -p "$E/bin"
cp "$SERVE"/build/*.bin "$SERVE"/build/ergo_serve_kfd "$E/bin/"
ulimit -c 0
setsid "$E/bin/ergo_serve_kfd" "$MODEL" 65 4 --step-log "$E/steps.bin" --kstamp "$E/ks.bin" 20 \
    --serve 18080 "$@" > "$E/serve.log" 2>&1 &
SPID=$!
for _ in $(seq 1 60); do
    sleep 5
    if ! kill -0 $SPID 2>/dev/null; then echo "engine exited"; tail -5 "$E/serve.log"; exit 1; fi
    curl -s --max-time 3 http://127.0.0.1:18080/health | grep -q '"ok"' && break
done
echo "engine up (pid $SPID) $(TZ=America/Chicago date +%H:%M)"
OUT=/data/agentx/ergo_$(basename "$E")_c32_$(date +%m%d_%H%M)
echo "$OUT" > "$E/out_dir"
cd "$SERVE/../tep4" && MODEL_DIR="$MODEL" ERGO_ENGINE_PORT=18080 CONC=32 DURATION=480 WARMUP_GRACE=120 EXTRA_AIPERF=--unsafe-override \
    OUT=$OUT scripts/agentx_run.sh > "$E/agentx.log" 2>&1
rc=$?
kill -INT $SPID
for _ in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
kill -0 $SPID 2>/dev/null && kill -TERM $SPID
echo "done $(TZ=America/Chicago date +%H:%M) rc=$rc -> $OUT"
[ $rc = 0 ] || { echo "AgentX client failed (rc=$rc): $E/agentx.log"; exit $rc; }
