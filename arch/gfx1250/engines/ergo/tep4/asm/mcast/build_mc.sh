#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# build_mc.sh [OUT]: agy's six cluster/multicast BF16 GEMMs (see README.md) -> OUT/*.bin (default tep4/build/mcast).
# Three are regenerated here; the qkv, shup and sm kernels are committed asm (their generator settings were not recorded).
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$H/../../../../../../.." && pwd)
OUT=${1:-$H/../../build/mcast}
mkdir -p "$OUT"
TH_A=TDM_FLAG_TH_HT TH_B=TDM_FLAG_TH_HT python3 "$H/gen_gemm_mc4w.py" 256 256 2 2 2 1 1 gemm_mc4w_256x256x128_c2x2_ht "$OUT"
TH_A=TDM_FLAG_TH_NT TH_B=TDM_FLAG_TH_HT python3 "$H/gen_gemm_mc4w.py" 256 256 2 2 2 1 1 gemm_mc4w_256x256x128_c2x2_ntht "$OUT"
TH_A=TDM_FLAG_TH_HT TH_B=TDM_FLAG_TH_HT WM_LEAD=8 REUSE=1 \
  python3 "$H/gen_gemm_mc.py" 256 256 128 2 1 1 0 0 0 gemm_mc8w_256x256x128_c1x1_oproj "$OUT"
cp "$H"/gemm_mc8w_*.asm "$OUT/"
for f in "$OUT"/*.asm; do nasm -I"$ROOT/toolchain/isa/" -Wall -Werror -f bin "$f" -o "${f%.asm}.bin"; done
echo "built $(ls "$OUT"/*.bin | wc -l) kernels in $OUT"
