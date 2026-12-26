#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# DSpark speculative decoding: first GPU tests (run from 08:30 CT 12-21). Each step starts a frozen engine
# copy, runs, stops it. Logs in this directory. Steps: 1 drafter vs numpy reference, 2 greedy A/B (exact),
# 3 real AL at temperature 1.0, 4 AgentX c32 with synthetic acceptance (golden AL 3.96, K = 6).
#   ./spec_run.sh [1 2 3 4]      (default: all)
set -u
D=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HOME/plasm_work/exp/spec_$(date +%m%d)}   # logs and results
mkdir -p "$OUT"
SERVE=$(cd "$D/../.." && pwd)
MODEL=${MODEL:-/mnt/data/models/Ergo}
DSP=${DSP:-/mnt/data/models/Ergo-dspark}
K=${K:-6}
AL=${AL:-3.96}             # golden AL, block rejection, thinking on, K = 6 (InferenceX ergo-mxfp8 dspark curve)
PORT=18080
steps=${*:-1 2 3 4}
ulimit -c 0
mkdir -p "$OUT/bin"
cp "$SERVE"/build/*.bin "$SERVE"/build/ergo_serve_kfd "$OUT/bin/"
PID=

start() {   # start <log> <engine args...>
    local log=$1; shift
    if pgrep -f '[e]rgo_serve_kfd' > /dev/null; then echo "an engine is already running"; exit 1; fi
    setsid "$OUT/bin/ergo_serve_kfd" "$MODEL" 65 4 --serve $PORT "$@" > "$log" 2>&1 &
    PID=$!
    for _ in $(seq 1 90); do
        sleep 5
        kill -0 $PID 2>/dev/null || { echo "engine exited:"; tail -5 "$log"; exit 1; }
        curl -s --max-time 3 http://127.0.0.1:$PORT/health | grep -q '"ok"' && { echo "engine up: $*"; return; }
    done
    echo "engine did not come up"; kill -INT $PID; exit 1
}
stop() {
    kill -INT $PID 2>/dev/null
    for _ in $(seq 1 30); do kill -0 $PID 2>/dev/null || return 0; sleep 2; done
    kill -TERM $PID 2>/dev/null; sleep 5
}

for s in $steps; do
    echo "=== step $s $(TZ=America/Chicago date +%H:%M)"
    case $s in
    1)  start "$OUT/s1_draft.log" --dspark $DSP --spec-k $K --spec-debug
        python3 "$D/spec_test.py" greedy --port $PORT --out "$OUT/s1_rep27.json" --only rep27 --max-tokens 16
        stop
        python3 "$D/spec_test.py" draftcheck "$OUT/s1_draft.log" ;;
    2)  start "$OUT/s2_base.log"
        python3 "$D/spec_test.py" greedy --port $PORT --out "$OUT/s2_base.json"
        stop
        start "$OUT/s2_spec.log" --dspark $DSP --spec-k $K
        python3 "$D/spec_test.py" greedy --port $PORT --out "$OUT/s2_spec.json"
        curl -s http://127.0.0.1:$PORT/health; echo
        stop
        python3 "$D/spec_test.py" compare "$OUT/s2_base.json" "$OUT/s2_spec.json" ;;
    3)  start "$OUT/s3_al.log" --dspark $DSP --spec-k $K
        python3 "$D/spec_test.py" al --port $PORT --conc 32 --n 64 --max-tokens 512 | tee "$OUT/s3_al.txt"
        stop ;;
    4)  "$D/run_ag.sh" "$OUT/ag_spec_k${K}" --dspark $DSP --spec-k $K --spec-al $AL ;;
    esac
done
