#!/bin/sh
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Build the large prefill and speculative decode variants. CHECK=1 also
# compares each default variant to its counterpart from Head.mk.
set -e
# quiet: run a command, print only its last line; on failure print all of it and stop (a "| tail -1"
# pipeline would hide the failure: sh takes the exit status of tail)
quiet() { _o=$("$@" 2>&1) || { printf '%s\n' "$_o"; echo "FAILED: $*" >&2; exit 1; }; printf '%s\n' "$_o" | tail -1; }
cd "$(dirname "$0")/.."
L=/opt/rocm/llvm/bin
NASM=${NASM:-nasm}
F="--target=amdgcn-amd-amdhsa -mcpu=gfx1250 -nogpulib -O3 -ffreestanding -std=c++17 -ffp-contract=off -fno-exceptions -fno-rtti"
one() {  # source symbol out defines
    o=big_build/$3
    $L/clang++ $F $4 -S ../kernels/$1.cpp -o $o.s
    $L/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $o.s -o $o.o
    $L/ld.lld -shared $o.o -o $o.co
    quiet env NASM=$NASM python3 -B ../../../tools/co2plasm.py $o.co $2 $o.asm --objdump $L/llvm-objdump --blob $o.bin --verify
}
BIG="-DDSV41_ROW_GUARD=4096 -DDSV41_EMBED_GUARD=4096 -DDSV41_HEAD_GUARD=4096"
# The greedy prefill head and the 960-row speculative head share a source
# but have different entry points. Keep the ordinary draft tap/norm/KV guards.
P2="-DDSV41_P2 -DDSV41_HEAD_GUARD=960 -DDSV41_EMBED_GUARD=4096 -DDSV41_XCHG_GUARD=1024u -DDSV41_XCHG_LOOP=256u"
while read -r src sym defs; do
    case $sym in
        k_dsv41_draft_*|k_dsv41_top_head48) flags=$BIG ;;
        *) flags=$P2 ;;
    esac
    one $src $sym ${sym}_big "$flags $defs"
    if [ -n "$CHECK" ]; then
        one $src $sym ${sym}_ref "$defs"
        cmp big_build/${sym}_ref.bin ../build/head/$sym.bin || { echo "$sym: default build DIFFERS from ../build/head/$sym.bin"; exit 1; }
        echo "$sym: default build == blob"
    fi
done <<LIST
k_dsv41_embed k_dsv41_embed
k_dsv41_draft_tap k_dsv41_draft_tap
k_dsv41_draft_norm k_dsv41_draft_norm
k_dsv41_draft_kv k_dsv41_draft_kv
k_dsv41_head k_dsv41_top_head48 -DDS_GREEDY -DDS_HEAD48
k_dsv41_advance k_dsv41_advance
k_dsv41_confidence k_dsv41_confidence
k_dsv41_head k_dsv41_head48 -DDS_HEAD48
k_dsv41_markov k_dsv41_markov
k_dsv41_top_exchange k_dsv41_top_exchange
LIST
cp gemm_build/k_dsv41_gemm_mxfp8_m6_kw4.bin big_build/k_dsv41_gemm_mxfp8_m6_kw4_big.bin   # row slabs (VGPR-scale fix)
ls big_build/*_big.bin
