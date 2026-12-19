#!/bin/bash
# arch/gfx1151/tests/ctx/gates.sh [all|build|unit|gates]: the full-context gates on a Strix Halo (gfx1151) running Linux.
#   1. build: translated Plasm kernels (arch/gfx1151/translate), QSA blobs, chunked-prefill + pf_gemm blobs, serve engines:
#        b-pf   chunked prefill (PF=1 PF_C=512), MAX_SEQ 32768      b-tok  per-token prefill, MAX_SEQ 32768
#   2. unit:  QSA kernel tests, prefill harness, pf_gemm pf_gpu (each with planted failures); tokenizer vs llama.cpp
#   3. gates: for N in 1024 4096 16384: llama.cpp greedy ids (p3_ctx.sh, same GGUF), then Plasm b-pf on the same
#             prompt ids, timed (timed_serve.py): identical prefix, prefill tok/s, decode tok/s; per-token b-tok
#             on 1K as the chunked-vs-per-token check. Kernel-log fault count at the end.
# Env: WORK (outputs, default arch/gfx1151/build), MODELS (holds qwen4-35b-a3b/, default models/), LL (install prefix of a
#      llama.cpp v1.1.1 build, for the reference ids), UDATA (llama.cpp's src/unicode-data.cpp, optional),
#      NASM, LLVM. Every build and GPU run holds /tmp/qwen4-gpu.lock. A dispatch timeout = GPU hang: stop, report.
set -u
PORT=$(cd "$(dirname "$0")/../../../.." && pwd)
WORK=${WORK:-$PORT/arch/gfx1151/build}; export WORK
export PLASM_MODEL_DIR=${MODELS:-$PORT/models}
SHARD1=$PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
O=$WORK/gates; mkdir -p $O
L="flock -w 900 /tmp/qwen4-gpu.lock"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/gates.log; }
stage=${1:-all}
if [ $stage = all ] || [ $stage = build ]; then
  log build start
  $L bash $PORT/arch/gfx1151/translate/build_kernels.sh -o $WORK/isa $PORT/arch/gfx1151/translate/lists/qwen4_mtp3.txt $PORT/arch/gfx1151/translate/lists/qwen4_other.txt > $O/b-isa.log 2>&1; log "isa rc=$?"
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_qsa.sh > $O/b-qsa.log 2>&1; log "qsa rc=$?"
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_lmh.sh > $O/b-lmh.log 2>&1; log "lmh rc=$?"
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_prefill.sh > $O/b-prefill.log 2>&1; log "prefill rc=$?"
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/pf_gemm/build_pf.sh > $O/b-pf.log 2>&1; log "pf_gemm rc=$?"
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_dec.sh > $O/b-dec.log 2>&1; log "dec rc=$?"
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_q4gemv.sh > $O/b-q4gemv.log 2>&1; log "q4gemv rc=$?"
  $L env B=$WORK/b-pf SERVE=1 PF=1 PF_C=512 MAX_SEQ=32768 bash $PORT/arch/gfx1151/tools/build_qwen4.sh > $O/b-eng-pf.log 2>&1; log "engine pf rc=$?"
  $L env B=$WORK/b-tok SERVE=1 MAX_SEQ=32768 bash $PORT/arch/gfx1151/tools/build_qwen4.sh > $O/b-eng-tok.log 2>&1; log "engine tok rc=$?"
fi
if [ $stage = all ] || [ $stage = unit ]; then
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_halo_tests.sh > $O/u-qsa.log 2>&1; log "qsa kernels rc=$? $(tail -1 $O/u-qsa.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_dec_tests.sh > $O/u-dec.log 2>&1; log "decode kernels rc=$? $(tail -1 $O/u-dec.log)"
  (cd $PORT/arch/gfx1151/tests/qwen4ctx && bash run_halo.sh harness && bash run_halo.sh gemm) > $O/u-pf.log 2>&1; log "prefill kernels rc=$? $(tail -1 $O/u-pf.log)"
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_q4gemv_tests.sh > $O/u-q4gemv.log 2>&1; log "q4gemv kernel rc=$? $(tail -1 $O/u-q4gemv.log)"
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_pfattn_tests.sh > $O/u-pfattn.log 2>&1; log "pf attention rc=$? $(tail -1 $O/u-pfattn.log)"
  T=$PORT/arch/gfx1201/tests/tok
  python3 -I $T/gen_corpus.py $WORK/tok-corpus ${WORKLOADS:-} > $O/u-tok.log 2>&1
  MODEL=$SHARD1 bash $T/llama_ids.sh $WORK/tok-corpus $WORK/tok-llama-ids >> $O/u-tok.log 2>&1; log "tokenizer llama ids rc=$?"
  UDATA=${UDATA:-/dev/null} bash $T/run_tests.sh $PORT/arch/gfx1201/engines/qwen4 $SHARD1 $WORK/tok-corpus $WORK/tok-llama-ids $WORK/tok-test >> $O/u-tok.log 2>&1
  log "tokenizer rc=$? $(tail -1 $O/u-tok.log)"
fi
if [ $stage = all ] || [ $stage = gates ]; then
  for N in 1024 4096 16384; do
    OUT=$WORK/p3ctx ENG=$WORK/b-pf/qwen4/build/qwen4_kfd bash $PORT/arch/gfx1151/tests/p3/p3_ctx.sh $N g$N 256 > $O/g$N.p3.log 2>&1
    $L timeout 3600 python3 -I $PORT/arch/gfx1151/tests/ctx/timed_serve.py $WORK/b-pf/qwen4/build/qwen4_kfd $WORK/p3ctx/g$N.ids.json 256 $O/g$N.timed.json > $O/g$N.timed.log 2>&1
    python3 -I - $N $WORK/p3ctx/g$N.ids.json $O/g$N.timed.json <<'PY' | tee -a $O/gates.log
import json, sys
n = sys.argv[1]
d = json.load(open(sys.argv[2])); t = json.load(open(sys.argv[3]))
a, b = t.get('plasm', []), d.get('llama', [])
k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
print('GATE %s: prompt %d, identical prefix %d of %d, prefill %.1f tok/s, decode %.1f tok/s, ttft %.2f s'
      % (n, t['n_prompt'], k, min(len(a), len(b)), t.get('prefill_tok_s', 0), t.get('decode_tok_s', 0), t.get('ttft_s', 0)))
PY
  done
  $L timeout 3600 python3 -I $PORT/arch/gfx1151/tests/ctx/timed_serve.py $WORK/b-tok/qwen4/build/qwen4_kfd $WORK/p3ctx/g1024.ids.json 256 $O/t1024.timed.json > $O/t1024.timed.log 2>&1
  python3 -I -c "import json;a=json.load(open('$O/g1024.timed.json'))['plasm'];b=json.load(open('$O/t1024.timed.json'))['plasm'];k=next((i for i in range(min(len(a),len(b))) if a[i]!=b[i]),min(len(a),len(b)));print('chunked vs per-token at 1K: identical prefix',k,'of',min(len(a),len(b)))" | tee -a $O/gates.log
  log "kernel faults this boot: $(sudo -n journalctl -k -b 0 --no-pager | grep -cE 'page fault|amdgpu.*(error|timeout|hang)')"
fi
