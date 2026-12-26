#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/p3/p3_ctx.sh <n_prompt> <tag> [n_new]: long-context greedy parity on a Strix Halo (QSA path).
#  1. llama.cpp v1.1.1 llama-server (same GGUF) tokenizes a chat prompt around the first
#     tokens of TEXT (default: CPython's argparse.py, ~25K tokens of code) so the prompt has exactly n_prompt
#     ids, and generates n_new tokens greedy (top_k 1, no speculation, n_probs 2). Then the server exits.
#  2. Plasm's serve build (ENG, built with MAX_SEQ > n_prompt + n_new + 4) gets the SAME ids on stdin
#     (token-by-token prefill) and emits n_new tokens.
#  3. Compare the id sequences: identical prefix, first divergence, llama's top-2 logprobs there.
# Env: ENG (the serve engine), MODELS (holds qwen4-35b-a3b/, default models/; exported to the engine as
#      PLASM_MODEL_DIR), LL (install prefix of a llama.cpp v1.1.1 build), OUT (default $WORK/p3ctx).
# Every GPU step holds /tmp/qwen4-gpu.lock. Output: $OUT/<tag>.*
set -u
N="$1"; TAG="$2"; NEW="${3:-64}"
PORT=$(cd "$(dirname "$0")/../../../.." && pwd)
WORK=${WORK:-$PORT/arch/gfx1151/build}
O=${OUT:-$WORK/p3ctx}; mkdir -p $O
ENG=${ENG:-$WORK/engine/qwen4/build/qwen4_kfd}
export PLASM_MODEL_DIR=${MODELS:-$PORT/models}
M=$PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
LL=${LL:?set LL to the install prefix of a llama.cpp build (LL/bin/llama-server)}
TEXT=${TEXT:-$(python3 -I -c 'import argparse; print(argparse.__file__)')}
CTX=$((N + NEW + 512))
cd $O || exit
echo "start $(date -u +%FT%TZ) n_prompt=$N n_new=$NEW text=$TEXT eng=$ENG" > $TAG.log
flock -w "${LOCK_WAIT:-3600}" "${GPU_LOCK:-/tmp/qwen4-gpu.lock}" bash -c "
  LD_LIBRARY_PATH=$LL/lib:$LL/lib/x86_64-linux-gnu $LL/bin/llama-server -m $M -ngl 99 -c $CTX -np 1 --port 18094 --host 127.0.0.1 > $TAG.server.log 2>&1 &
  SP=\$!
  for i in \$(seq 1 300); do curl -sf 127.0.0.1:18094/health >/dev/null && break; sleep 1; done
  python3 -I - '$TAG' '$N' '$NEW' '$TEXT' <<'PY'
import json, sys, urllib.request
tag, n, new, text = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
def post(path, req, timeout=7200):
    r = urllib.request.Request('http://127.0.0.1:18094' + path, data=json.dumps(req).encode(),
                               headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
tok = lambda s: post('/tokenize', {'content': s, 'add_special': False, 'parse_special': True})['tokens']
head = tok('<|im_start|>user\nRead this Python source file.\n\n')
tail = tok('\n\nExplain in detail what the code above does.<|im_end|>\n<|im_start|>assistant\n')
body = tok(open(text, encoding='utf-8', errors='replace').read())
k = n - len(head) - len(tail)
assert 0 < k <= len(body), ('text too short for', n, len(body))
ids = head + body[:k] + tail
assert len(ids) == n
req = {'prompt': ids, 'n_predict': new, 'temperature': 0, 'top_k': 1, 'samplers': ['top_k'],
       'cache_prompt': False, 'return_tokens': True, 'seed': 1234, 'n_probs': 2}
r = post('/completion', req)
json.dump({'prompt': ids, 'llama': r.get('tokens', []), 'llama_text': r.get('content', ''),
           'llama_probs': r.get('completion_probabilities') or [], 'timings': r.get('timings')},
          open(tag + '.ids.json', 'w'))
print('llama tokens', len(r.get('tokens', [])), 'timings', r.get('timings'))
PY
  kill \$SP; wait \$SP 2>/dev/null
" >> $TAG.log 2>&1
[ -s $TAG.ids.json ] || { echo "no llama ids" >> $TAG.log; cat $TAG.log; exit 1; }
flock -w "${LOCK_WAIT:-3600}" "${GPU_LOCK:-/tmp/qwen4-gpu.lock}" timeout -k 10 7200 python3 -I - "$ENG" "$TAG" "$NEW" >> $TAG.log 2>&1 <<'PY'
import json, struct, subprocess, sys, time
eng, tag, new = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(tag + '.ids.json'))
ids = d['prompt']
t0 = time.time()
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
lines = []
for raw in p.stdout:
    line = raw.decode(errors='replace').rstrip('\n'); lines.append(line)
    if line == 'READY':
        break
t1 = time.time()
p.stdin.write(struct.pack('<II', len(ids), new) + struct.pack('<%dI' % len(ids), *ids)); p.stdin.close()
out = []
for raw in p.stdout:
    line = raw.decode(errors='replace').rstrip('\n'); lines.append(line)
    if line.startswith('T:') and len(line) == 18:
        out.append(int(line[2:], 16))
rc = p.wait(); t2 = time.time()
d['plasm'] = out; d['plasm_log'] = [l for l in lines if not l.startswith('T:')][-40:]
a, b = out, d['llama']
k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
d['identical_prefix'] = k
json.dump(d, open(tag + '.ids.json', 'w'))
print('plasm exit', rc, 'load', round(t1 - t0, 1), 's run', round(t2 - t1, 1), 's tokens', len(a))
print('n_prompt', len(ids), 'identical prefix', k, 'of', min(len(a), len(b)),
      'first diff (plasm, llama)', (a[k] if k < len(a) else None, b[k] if k < len(b) else None))
cp = d['llama_probs']
if k < len(cp):
    top = cp[k].get('top_logprobs') or cp[k].get('probs') or []
    print('llama top-2 at first diff:', [(t.get('id'), round(t.get('logprob', t.get('prob', 0)), 4)) for t in top[:2]])
print('\n'.join(d['plasm_log'][-8:]))
PY
echo "end $(date -u +%FT%TZ)" >> $TAG.log
cat $TAG.log
