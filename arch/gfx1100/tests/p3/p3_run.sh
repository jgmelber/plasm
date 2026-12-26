#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1100/tests/p3/p3_run.sh "<prompt>" <tag>: P3 greedy parity for one prompt on RDNA3 (CLI build, <= 2K context).
#  1. Plasm qwen4_kfd (gfx11.0 runtime, parity build) prints prompt ids (P:) and [id] per output token.
#  2. llama.cpp v1.1.1 llama-server on the same GGUF gets the SAME prompt ids,
#     greedy (top_k 1, temperature 0), no speculation, n_predict = Plasm's token count.
#  3. Compare the id sequences: first divergence position and length.
# Env: ENG (a PRINT_IDS=1 CLI build, default $WORK/b-ids), MODELS (holds qwen4-35b-a3b/, default models/),
#      LL (install prefix of a llama.cpp v1.1.1 build), OUT (default $WORK/p3).
# Every GPU step holds /tmp/qwen4-gpu.lock. Output: $OUT/<tag>.*
set -euo pipefail
P="$1"; TAG="$2"
PORT=$(cd "$(dirname "$0")/../../../.." && pwd)
WORK=${WORK:-$PORT/arch/gfx1100/build}
O=${OUT:-$WORK/p3}; mkdir -p $O
ENG=${ENG:-$WORK/b-ids/qwen4/build/qwen4_kfd}
export PLASM_MODEL_DIR=${MODELS:-${PLASM_MODEL_DIR:-$PORT/models}}
M=$PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
LL=${LL:?set LL to the install prefix of a llama.cpp build (LL/bin/llama-server)}
cd $O || exit
echo "start $(date -u +%FT%TZ)" > $TAG.log
rc=0
flock -w 1800 /tmp/qwen4-gpu.lock timeout -k 10 1800 $ENG "$P" > $TAG.plasm.txt 2>&1 || rc=$?
echo "plasm exit=$rc $(date -u +%FT%TZ)" >> $TAG.log
[ "$rc" = 0 ] || exit "$rc"
python3 -I - $TAG <<'PY'
import re, sys, json
t = sys.argv[1]
s = open(t + ".plasm.txt", errors="replace").read()
pids = [int(x, 16) for x in re.findall(r"^P:([0-9a-f]{16})$", s, re.M)]
oids = [int(x, 16) for x in re.findall(r"\[([0-9a-f]{16})\]", s)]
json.dump({"prompt": pids, "plasm": oids}, open(t + ".ids.json", "w"))
print("prompt tokens", len(pids), "plasm tokens", len(oids))
PY
N=$(python3 -I -c "import json;print(len(json.load(open('$TAG.ids.json'))['plasm']))")
[ "$N" -gt 0 ] || { echo "no plasm tokens" >> $TAG.log; exit 1; }
flock -w 1800 /tmp/qwen4-gpu.lock bash -c "
  LD_LIBRARY_PATH=$LL/lib:$LL/lib/x86_64-linux-gnu $LL/bin/llama-server -m $M -ngl 99 -c 4096 -np 1 --port 18093 --host 127.0.0.1 > $TAG.server.log 2>&1 &
  SP=\$!
  for i in \$(seq 1 300); do curl -sf 127.0.0.1:18093/health >/dev/null && break; sleep 1; done
  python3 -I - $TAG $N <<'PY'
import json, sys, urllib.request
t, n = sys.argv[1], int(sys.argv[2])
d = json.load(open(t + '.ids.json'))
req = {'prompt': d['prompt'], 'n_predict': n, 'temperature': 0, 'top_k': 1, 'samplers': ['top_k'],
       'cache_prompt': False, 'return_tokens': True, 'seed': 1234, 'n_probs': 2}
r = json.load(urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18093/completion',
        data=json.dumps(req).encode(), headers={'Content-Type': 'application/json'}), timeout=1200))
d['llama'] = r.get('tokens', [])
d['llama_text'] = r.get('content', '')
json.dump(d, open(t + '.ids.json', 'w'))
a, b = d['plasm'], d['llama']
if not b:
    sys.exit('no llama tokens')
k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
print('plasm', len(a), 'llama', len(b), 'identical prefix', k, 'first diff', (a[k] if k < len(a) else None, b[k] if k < len(b) else None))
cp = r.get('completion_probabilities') or []
if k < len(cp):
    top = cp[k].get('top_logprobs') or cp[k].get('probs') or []
    print('llama top-2 at first diff:', [(t.get('id'), round(t.get('logprob', t.get('prob', 0)), 4)) for t in top[:2]])
d['llama_probs_at_diff'] = cp[k] if k < len(cp) else None
json.dump(d, open(t + '.ids.json', 'w'))
PY
  rc=\$?
  kill \$SP; wait \$SP 2>/dev/null
  exit \$rc
" >> $TAG.log 2>&1
echo "end $(date -u +%FT%TZ)" >> $TAG.log
cat $TAG.log
