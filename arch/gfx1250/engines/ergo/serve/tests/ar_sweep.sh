#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ar_sweep.sh "variant:M[:extra args]" ... : runs ar_bench.py for each, one GPU-lock hold for all.
ulimit -c 0
cd "$(dirname "$0")"
for x in "$@"; do
  IFS=: read -r v m extra <<< "$x"
  timeout 300 ~/plasm_work/venv/bin/python ar_bench.py --variant "$v" --M "$m" $extra 2>&1 | tail -3
done
