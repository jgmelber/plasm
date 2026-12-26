#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# regen_attn.sh [OUT]: regenerate the BF16 attention kernels (keeps each .asm file's header comment) and insert the waits that
# toolchain/verify/g1250_alu_hazards.py asks for (g1250_hazard_fix.py). Default OUT = serve/kernels. Needs nasm; OBJDUMP = llvm-objdump.
set -eu; cd "$(dirname "$0")/.."; O=${1:-serve/kernels}; T=$(mktemp -d); P=${PYTHON:-python3}; V=../../../../toolchain/verify
g() { local n=$1 s=$2; shift 2; env "$@" $P gen/$s $T $n > /dev/null; { grep '^;' serve/kernels/$n.asm | grep -v ' - gfx1250 \| - Red-team '; grep -v '^;' $T/$n.asm; } > $T/$n.new; mv $T/$n.new $O/$n.asm
    $P $V/g1250_hazard_fix.py --objdump ${OBJDUMP:-/opt/rocm/llvm/bin/llvm-objdump} $O/$n.asm -- -I$V/../isa/ -w-all; }
g k_cb_attn_bf16_q8_ergo gen_attn_dec_bf16.py
g k_cb_attn_bf16_q16_ergo agy/gen_attn_pf_bf16_r32.py BQ=16 NST=3
g k_cb_attn_bf16kv_q16_ergo agy/gen_attn_bf16kv_q16_2wg.py
g k_cb_attn_bf16kv_q32_ergo agy/gen_attn_pf_bf16kv.py
g k_cb_attn_bf16kvw_q8_ergo agy/gen_attn_pf_bf16kv.py BQ=8
g k_cb_attn_bf16kvw_q16_ergo agy/gen_attn_pf_bf16kv.py BQ=16
$P gen/gen_attn_gl_bf16.py $T
for n in k_cb_attn_gl_bf16_ergo k_cb_attn_gl_merge_ergo; do mv $T/$n.asm $O/$n.asm
    $P $V/g1250_hazard_fix.py --objdump ${OBJDUMP:-/opt/rocm/llvm/bin/llvm-objdump} $O/$n.asm -- -I$V/../isa/ -w-all; done
rm -rf $T
