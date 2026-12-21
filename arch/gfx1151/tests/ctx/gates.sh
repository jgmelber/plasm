#!/bin/bash
# arch/gfx1151/tests/ctx/gates.sh [pr|all|build|link|unit|ids|gates|soak]: the gates on a Strix Halo (gfx1151), Linux.
#   pr  = build, link, unit (kernels only), ids: everything a change must pass, no llama.cpp needed (REF required);
#   all = build, link, unit, gates (+ ids when REF is set). Stages:
#   1. build: translated Plasm kernels (arch/gfx1151/translate), QSA blobs, chunked-prefill + pf_gemm blobs, decode
#        kernels, serve engines:  b-pf  chunked prefill (PF=1, PF_C build default), MAX_SEQ 32768
#                                 b-tok per-token prefill, MAX_SEQ 32768
#   link: link_check.sh (CPU: eleven gfx1151 engine configurations assemble and link), gfx1201_ident.sh (the gfx1201
#        engines are byte-identical to BASE, default origin/main) and gfx1100_ident.sh (upstream's gfx1100 engine,
#        PF=0 / SERVE=1 / PF=1, built from the shared sources, byte-identical to BASE; skipped without a gfx1100 tree)
#   2. unit:  QSA kernel tests, decode kernel tests (small kernels, MoE down, HC Q8), prefill harness, pf_gemm pf_gpu,
#        q4gemv, prefill attention, prefill HC chain, prefill MoE top-k/group and GDN scan (each against float64
#        or bit-exact references, with planted failures);
#        tokenizer vs llama.cpp (not in "pr")
#   ids: idcheck.py: b-pf greedy ids on REF's 4 prompts (pN.ids.json) identical to REF's plasm.pN.r0.json
#   3. gates: for N in 1024 4096 16384: llama.cpp greedy ids (p3_ctx.sh, same GGUF), then Plasm b-pf on the same
#             prompt ids, timed (timed_serve.py): identical prefix, prefill tok/s, decode tok/s; per-token b-tok
#             on 1K as the chunked-vs-per-token check. Kernel-log fault count at the end.
#   4. soak (long, opt-in: SOAK=1 with "pr"/"all", or the "soak" stage; prompts from REF, else the gates' p3ctx ids):
#             starts.sh STARTS (default 100) engine starts, soak.py SOAK_N (default 200) requests on one engine,
#             cold_start.py (shard 2 evicted before a start: decode speed must not drop).
# Env: WORK (outputs, default arch/gfx1151/build), MODELS (holds qwen4-35b-a3b/, default models/), LL (install prefix of a
#      llama.cpp v1.1.1 build, for the reference ids), UDATA (llama.cpp's src/unicode-data.cpp, optional),
#      REF (dir with p{128,1024,4096,16384}.ids.json and the reference build's bench_qwen4.py plasm.pN.r0.json;
#      default PLASM_GATES_REF, so a lab can set its current reference once in its environment),
#      BASE (git rev for gfx1201_ident.sh and gfx1100_ident.sh), G1100_REV (rev with arch/gfx1100, default
#      upstream/main), NASM, LLVM.
# Every build and GPU run holds /tmp/qwen4-gpu.lock. A dispatch timeout = GPU hang: stop, report.
# Ends with one line per checked step and "GATES PASS|FAIL"; exit 1 when any step failed.
set -u
PORT=$(cd "$(dirname "$0")/../../../.." && pwd)
WORK=${WORK:-$PORT/arch/gfx1151/build}; export WORK
export PLASM_MODEL_DIR=${MODELS:-$PORT/models}
SHARD1=$PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
O=$WORK/gates; mkdir -p $O
L="flock -w 900 /tmp/qwen4-gpu.lock"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/gates.log; }
SUMMARY=(); FAILED=0
res() { # res NAME RC DETAIL: log a checked step and remember it for the summary
  local v=PASS; [ "$2" = 0 ] || { v=FAIL; FAILED=1; }
  log "$1 rc=$2 $3"; SUMMARY+=("$v  $1  $3")
}
stage=${1:-all}
on() { local s; for s in "$@"; do [ "$stage" = "$s" ] && return 0; done; return 1; }
REF=${REF:-${PLASM_GATES_REF:-}}
if [ -n "${REF:-}" ]; then P1K=$REF/p1024.ids.json; P16K=$REF/p16384.ids.json
else P1K=$WORK/p3ctx/g1024.ids.json; P16K=$WORK/p3ctx/g16384.ids.json; fi
on pr ids && [ -z "${REF:-}" ] && { echo "stage $stage needs REF (dir with pN.ids.json and plasm.pN.r0.json)"; exit 1; }
if on all build pr; then
  log build start
  $L bash $PORT/arch/gfx1151/translate/build_kernels.sh -o $WORK/isa $PORT/arch/gfx1151/translate/lists/qwen4_mtp3.txt $PORT/arch/gfx1151/translate/lists/qwen4_other.txt > $O/b-isa.log 2>&1; res "build isa" $? ""
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_qsa.sh > $O/b-qsa.log 2>&1; res "build qsa" $? ""
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_lmh.sh > $O/b-lmh.log 2>&1; res "build lmh" $? ""
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_prefill.sh > $O/b-prefill.log 2>&1; res "build prefill" $? ""
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/pf_gemm/build_pf.sh > $O/b-pf.log 2>&1; res "build pf_gemm" $? ""
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_dec.sh > $O/b-dec.log 2>&1; res "build dec" $? ""
  $L bash $PORT/arch/gfx1151/engines/qwen4ctx/build_q4gemv.sh > $O/b-q4gemv.log 2>&1; res "build q4gemv" $? ""
  $L env TEST=1 bash $PORT/arch/gfx1151/engines/qwen4ctx/gemv/build_gemv.sh > $O/b-gemv.log 2>&1; res "build gemv" $? ""
  $L env B=$WORK/b-pf SERVE=1 PF=1 MAX_SEQ=32768 bash $PORT/arch/gfx1151/tools/build_qwen4.sh > $O/b-eng-pf.log 2>&1; res "build engine pf" $? ""
  $L env B=$WORK/b-tok SERVE=1 MAX_SEQ=32768 bash $PORT/arch/gfx1151/tools/build_qwen4.sh > $O/b-eng-tok.log 2>&1; res "build engine tok" $? ""
fi
if on all link pr; then
  W=$WORK/link-check bash $PORT/arch/gfx1151/tests/qwen4ctx/link_check.sh > $O/l-link.log 2>&1; res "link check" $? "$(tail -1 $O/l-link.log)"
  WORK=$WORK bash $PORT/arch/gfx1151/tests/ctx/gfx1201_ident.sh ${BASE:-origin/main} > $O/l-ident.log 2>&1; res "gfx1201 identical" $? "$(tail -1 $O/l-ident.log)"
  WORK=$WORK bash $PORT/arch/gfx1151/tests/ctx/gfx1100_ident.sh ${BASE:-origin/main} > $O/l-ident1100.log 2>&1; res "gfx1100 identical" $? "$(tail -1 $O/l-ident1100.log)"
fi
if on all unit pr; then
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_halo_tests.sh > $O/u-qsa.log 2>&1; res "qsa kernels" $? "$(tail -1 $O/u-qsa.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_dec_tests.sh > $O/u-dec.log 2>&1; res "decode kernels" $? "$(tail -1 $O/u-dec.log)"
  (cd $PORT/arch/gfx1151/tests/qwen4ctx && bash run_halo.sh harness && bash run_halo.sh gemm) > $O/u-pf.log 2>&1; res "prefill kernels" $? "$(tail -1 $O/u-pf.log)"
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_q4gemv_tests.sh > $O/u-q4gemv.log 2>&1; res "q4gemv kernel" $? "$(tail -1 $O/u-q4gemv.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_moedn_tests.sh > $O/u-moedn.log 2>&1; res "decode moe down kernels" $? "$(tail -1 $O/u-moedn.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_q8hc_tests.sh > $O/u-q8hc.log 2>&1; res "decode hc q8 kernels" $? "$(tail -1 $O/u-q8hc.log)"
  $L $PORT/arch/gfx1151/engines/qwen4ctx/gemv/build/gemv_gpu $WORK/isa/bin $PORT/arch/gfx1151/engines/qwen4ctx/gemv/build --plant > $O/u-gemv.log 2>&1; res "decode gemv kernels" $? "$(tail -1 $O/u-gemv.log)"
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_pfattn_tests.sh > $O/u-pfattn.log 2>&1; res "pf attention" $? "$(tail -1 $O/u-pfattn.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_pfhc_tests.sh > $O/u-pfhc.log 2>&1; res "prefill hc chain" $? "$(tail -1 $O/u-pfhc.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_route_scan_tests.sh > $O/u-route.log 2>&1; res "prefill route/scan kernels" $? "$(tail -1 $O/u-route.log)"
fi
if on all unit; then
  T=$PORT/arch/gfx1201/tests/tok
  python3 -I $T/gen_corpus.py $WORK/tok-corpus ${WORKLOADS:-} > $O/u-tok.log 2>&1
  MODEL=$SHARD1 bash $T/llama_ids.sh $WORK/tok-corpus $WORK/tok-llama-ids >> $O/u-tok.log 2>&1; log "tokenizer llama ids rc=$?"
  UDATA=${UDATA:-/dev/null} bash $T/run_tests.sh $PORT/arch/gfx1201/engines/qwen4 $SHARD1 $WORK/tok-corpus $WORK/tok-llama-ids $WORK/tok-test >> $O/u-tok.log 2>&1
  res tokenizer $? "$(tail -1 $O/u-tok.log)"
fi
if on pr ids || { on all && [ -n "${REF:-}" ]; }; then
  python3 -I $PORT/arch/gfx1151/tests/ctx/idcheck.py $WORK/b-pf/qwen4/build/qwen4_kfd $REF --out $O/ids > $O/i-ids.log 2>&1
  res "4-prompt ids" $? "$(tail -1 $O/i-ids.log)"
fi
if on all gates; then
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
if on soak || { on all pr && [ "${SOAK:-0}" = 1 ]; }; then
  C=$PORT/arch/gfx1151/tests/ctx
  IDS=$P1K OUT=$O/starts bash $C/starts.sh ${STARTS:-100} $WORK/b-pf/qwen4/build/qwen4_kfd > $O/s-starts.log 2>&1
  res "engine starts" $? "$(grep '^STARTS' $O/s-starts.log)"
  python3 -I $C/soak.py $WORK/b-pf/qwen4/build/qwen4_kfd $P16K --n ${SOAK_N:-200} --probe $P1K --out $O/soak > $O/s-soak.log 2>&1
  res soak $? "$(tail -1 $O/s-soak.log)"
  python3 -I $C/cold_start.py $WORK/b-pf/qwen4/build/qwen4_kfd $P1K > $O/s-cold.log 2>&1
  res "cold start" $? "$(tail -1 $O/s-cold.log)"
fi
printf '%s\n' "${SUMMARY[@]}" | tee -a $O/gates.log
log "GATES $([ $FAILED = 0 ] && echo PASS || echo FAIL) ($stage${REF:+, REF $REF})"
exit $FAILED
