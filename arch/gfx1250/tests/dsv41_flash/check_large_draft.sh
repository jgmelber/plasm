#!/bin/sh
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# CPU-only. Test the ordinary and large draft paths in the same invocation.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
compiler=${LLVM_BIN:-/opt/rocm/llvm/bin}/clang++
work=${LARGE_BUILD:-../../engines/dsv41_flash/build/cpu-large}
mkdir -p "$work"
src=$PWD
cd "$work"
mkdir -p build
flags="-std=c++17 -O3 -ffp-contract=off -Wall -Werror -Wextra -Wno-psabi"
"$compiler" $flags "$src/check_large_exchange.cpp" -o build/exchange
./build/exchange
for variant in ref big; do
    opts=""
    if test "$variant" = big; then
        opts="-DDSV41_P2 -DDSV41_HEAD_GUARD=960 -DDSV41_EMBED_GUARD=4096 -DDSV41_XCHG_GUARD=1024u -DDSV41_XCHG_LOOP=256u"
    fi
    for unit in draft head markov; do
        "$compiler" $flags $opts -DDS_HEAD48 -fPIC -shared "$src/${unit}_cpu.cpp" -o "build/${unit}_$variant.so"
    done
done
python3 -B -u "$src/check_large_draft.py"
