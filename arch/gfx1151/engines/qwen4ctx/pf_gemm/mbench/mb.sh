#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# mb.sh - build and run the WMMA/VALU microbenchmarks (run from pf_gemm/, takes the GPU lock)
set -e
LLVM=${LLVM:-/opt/rocm/llvm/bin}
O=build/mb; mkdir -p $O
names=$(python3 -I mbench/mb_gen.py $O)
for n in $names; do
  $LLVM/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj $O/$n.s -o $O/$n.o
  python3 -I ../../../tools/mkblob.py $O/$n.o $n $O/$n.bin >/dev/null
done
nasm -w-reloc-rel -w-reloc-abs -f elf64 -I ../../../runtime/ ../../../runtime/kfd.asm -o $O/kfd.o
gcc -O2 -w -no-pie mbench/mb_run.c $O/kfd.o -o $O/mb_run 2>/dev/null
flock -w "${LOCK_WAIT:-3600}" "${GPU_LOCK:-/tmp/qwen4-gpu.lock}" $O/mb_run $O $names
