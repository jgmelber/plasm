#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1100/tests/p3/p3_set.sh: P3 prompt set (short prompts within Plasm's 2,048-token context and 80-token default).
set -e
S=$(dirname "$0")/p3_run.sh
bash $S "Explain in two short sentences what a GPU is." gpu
bash $S "Write a Python function that returns the n-th Fibonacci number." fib
bash $S "What is the capital of France? Answer in one sentence." paris
bash $S "List three uses of unified memory on an APU." apu
echo SET_DONE
