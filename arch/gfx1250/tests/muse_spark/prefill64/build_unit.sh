#!/usr/bin/env bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Build the standalone executable without running it.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base="$here/../../../engines/muse_spark"
mkdir -p "$base/build/prefill64"
cd "$base/build/prefill64"
python3 -IB - "$base" <<'PY'
from pathlib import Path
import hashlib,sys
base=Path(sys.argv[1])
images=[('ck_image',base/'serving/build/k_cb_gqa_mixed_splitkv_fp8.bin','fa93e7df7db0a00fa7b114d87db1857dde0b73bcc5da7ee0966e8f13e650a685'),
        ('s3_image',base/'serving/build/k_cb_gqa_prefill64_fp8.bin','330e3f53e2e5a97d58fb80cfcc486cc71e4f1f51492505c183321f4d7086a8e0'),
        ('merge_image',base/'serving/build/k_cb_gqa_splitkv_merge_bf16.bin','3dc6b190269cb00938a3c1706cc1c8213afd8be3a7e6b5af906987431ed86c9d')]

with open('embedded.h','w') as out:
 for symbol,path,digest in images:
    b=path.read_bytes()
    if hashlib.sha256(b).hexdigest()!=digest: raise SystemExit(f'Unverified kernel image {path}. See README.md.')
    print('static const B '+symbol+'[]={',file=out)
    for i in range(0,len(b),32):print(','.join(map(str,b[i:i+32]))+',',file=out)
    print('};',file=out)
PY
cc -std=c11 -Wall -Wextra -Werror -O2 -no-pie -I. "$here/staged.c" "$base/build/kfd_mgpu.o" -lm -lpthread -o s3_unit
