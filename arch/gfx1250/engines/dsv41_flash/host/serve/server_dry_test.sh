#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# dry server (fake kfd, real checkpoint headers) + 5 concurrent exact streams (LONE: 1), flags 23 and 31 + synthetic 4.05,
# 55, 55 with big mid-prefill steps (the _big blobs in ../big_build), and plain decode (no DSpark) at 96 and 512 rows
B="$1"; LUT="$2"; M=/mnt/data/models/DeepSeek-V4.1-Flash; fail=0
for mode in "23" "31 --synthetic-405" "55" "55 --big-prefill 1024" "55 --big-prefill 512 --big-prefill-mixed 128" "39 --plain-decode 1" "39 --plain-decode 1 --big-prefill 512" \
            "STAGE:55" "STAGE:55 --big-prefill 1024" "STAGE:39 --plain-decode 1 --big-prefill 512" \
            "31 --conf-sched 1 --conf-lone 0 --readback 1 --conf-log conf_dry.log" "TCACHE:55 --big-prefill 1024" "LONE:31 --conf-sched 1"; do
    lone=0   # LONE: one stream alone under the confidence schedule; its verifies keep the full width
    case "$mode" in LONE:*) lone=1; mode=${mode#LONE:};; esac
    envs=""   # STAGE: staged index publish, checked against the direct expansion every step
    case "$mode" in STAGE:*) envs="DSV41_INDEX_STAGE=1 DSV41_INDEX_CHECK=1"; mode=${mode#STAGE:};; esac
    # TCACHE: per-slot index tile cache; the check also compares every cached tile list with a fresh build
    case "$mode" in TCACHE:*) envs="DSV41_INDEX_STAGE=1 DSV41_INDEX_CHECK=1 DSV41_TILE_CACHE=1"; mode=${mode#TCACHE:};; esac
    set -- $mode; PORT=$((18500 + $1 + ${#mode} + ${#envs})); LOG=$(mktemp)
    env $envs ./dsv41_server_dry --model $M --lut "$LUT" --blobs "$B" --ctx 4096 --max-reqs 4 --port $PORT --flags $mode > $LOG 2>&1 &
    PID=$!
    for i in $(seq 1 90); do sleep 1; grep -q "listening" $LOG && break; kill -0 $PID 2>/dev/null || break; done
    if [ $lone = 1 ]; then PLEN=40 GEN=200 timeout 300 python3 dry_client.py $PORT 1 || fail=1
    else timeout 300 python3 dry_client.py $PORT || fail=1; fi
    # tile cache: shared prompts (radix hits into reused slots: committed page-table entries rewritten)
    case "$envs" in *TILE_CACHE*) FAMILY=3 PLEN=2500 GEN=100 timeout 300 python3 dry_client.py $PORT 10 || fail=1;; esac
    kill -INT $PID; wait $PID || fail=1
    cat $LOG
    grep -q "at most 0 launches skipped" $LOG || { echo "launches skipped"; fail=1; }
    if [ $lone = 1 ]; then
        awk '/confidence schedule:/{ok = ($12 + 0 >= 20)} END{exit !ok}' $LOG || { echo "lone request not kept at full width"; fail=1; }
        mode=lone   # the width checks below are for the multi-stream schedule
    fi
    case "$mode" in *conf-sched*)   # widths really vary: mean verify rows strictly between 1 and 6
        sz=$(stat -c %s conf_dry.log 2>/dev/null || echo 0)   # calibration log: whole 28-byte records
        { [ "$sz" -gt 0 ] && [ $((sz % 28)) = 0 ]; } || { echo "bad confidence log ($sz bytes)"; fail=1; }
        rm -f conf_dry.log
        awk '/confidence schedule:/{ok = ($7 > 1.2 && $7 < 5.5)} END{exit !ok}' $LOG || { echo "confidence widths not chosen"; fail=1; }
        # a verify accepts at most its width, so with the chosen widths applied the acceptance is below their mean
        # (the dry model accepts every row: 4.85 if the widths are ignored; a fixed 3.5 bound was timing-flaky)
        awk '/confidence schedule:/{w = $7 + 0} / steps \(/{a = $13 + 0} END{exit !(a > 1 && a < w && a < 4.6)}' $LOG ||
            { echo "confidence widths not applied"; fail=1; };; esac
    case "$envs" in *TILE_CACHE*)
        grep -q "tiles rebuilt per step" $LOG || { echo "tile cache not used"; fail=1; }
        awk '/ steps \(/{ok = ($16 + 0 > 0)} END{exit !ok}' $LOG || { echo "no radix resumes under the tile cache"; fail=1; };; esac
    case "$mode" in
        *plain*big-prefill*) awk '/largest step/ {exit !($4 > 96)}' $LOG || { echo "no big plain step"; fail=1; };;
        *big-prefill*) grep -q "big prefill steps" $LOG || { echo "no big prefill steps"; fail=1; };;
    esac
done
[ $fail = 0 ] && echo SERVER_DRY_OK || echo SERVER_DRY_FAIL
exit $fail
