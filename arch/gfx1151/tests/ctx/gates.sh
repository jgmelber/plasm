#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1151/tests/ctx/gates.sh [pr|all|build|link|unit|ids|dflash2|gates|soak|ref REV]: the gates on a Strix Halo
# (gfx1151), Linux.
#   pr  = build, link, unit (kernels only), ids, dflash2: everything a change must pass, no llama.cpp needed (REF
#         required);
#   all = build, link, unit, dflash2, gates (+ ids when REF is set). Stages:
#   1. build: translated Plasm kernels (arch/gfx1151/translate), QSA blobs, chunked-prefill + pf_gemm blobs, decode
#        kernels, serve engines:  b-pf  chunked prefill (PF=1, PF_C build default), MAX_SEQ 32768
#                                 b-tok per-token prefill, MAX_SEQ 32768
#   link: link_check.sh (CPU: every gfx1151 engine configuration it lists assembles and links), gfx1201_ident.sh
#        (the gfx1201 engines are byte-identical to BASE) and gfx1100_ident.sh (upstream's gfx1100 engine, PF=0 /
#        SERVE=1 / PF=1, built from the shared sources, byte-identical to BASE; skipped without a gfx1100 tree)
#   2. unit:  QSA kernel tests, decode kernel tests (small kernels, MoE down, HC Q8), prefill harness, pf_gemm pf_gpu,
#        q4gemv, prefill attention, prefill HC chain, prefill MoE top-k/group and GDN scan (each against float64
#        or bit-exact references, with planted failures);
#        tokenizer vs llama.cpp (not in "pr")
#   ids: idcheck.py: b-pf greedy ids on REF's 4 prompts (pN.ids.json) identical to REF's plasm.pN.r0.json
#   dflash2: dflash2_ids.py: greedy ids of b-pf and b-tok with the DFlash-2 drafter (PLASM_DFLASH2=1, several
#        PLASM_DF_B) identical to their MTP=3 ids. Needs the drafter files in MODELS/qwen4-dflash2/ (not in the
#        repository): without them "pr" and "all" report the step as not run, the "dflash2" stage stops.
#   3. gates: for N in 1024 4096 16384: llama.cpp greedy ids (p3_ctx.sh, same GGUF), then Plasm b-pf on the same
#             prompt ids, timed (timed_serve.py): identical prefix, prefill tok/s, decode tok/s; per-token b-tok
#             on 1K as the chunked-vs-per-token check. Each fails on a failed run or fewer than GATE_MIN_PREFIX
#             (default 1) identical leading ids; tok/s are informational. GPU faults in the kernel log since the start
#             fail the stage when the journal is readable (sudo -n journalctl), else they are reported unavailable.
#   ref REV: build the serve engine of git revision REV (git archive into WORK/ref-src) and write a REF directory,
#        WORK/ref-<rev>, with p{128,1024,4096,16384}.ids.json and plasm.pN.r0.json (bench_qwen4.py --configs plasm).
#        The prompt ids are tokenized by llama.cpp's llama-server (LL), or copied from PROMPTS (a dir with
#        pN.ids.json) when set. Use the revision the change is based on, so its ids are the "before". The ids check
#        is only meaningful when the change keeps the arithmetic; otherwise report the identical prefix per length.
#   4. soak (long, opt-in: SOAK=1 with "pr"/"all", or the "soak" stage; prompts from REF, else the gates' p3ctx ids):
#             starts.sh STARTS (default 100) engine starts, soak.py SOAK_N (default 200) requests on one engine,
#             cold_start.py (shard 2 evicted before a start: decode speed must not drop).
# Env: WORK (outputs, default arch/gfx1151/build), MODELS (holds qwen4-35b-a3b/, default models/), LL (install prefix of a
#      llama.cpp v1.1.1 build, for the reference ids), UDATA (llama.cpp's src/unicode-data.cpp, optional),
#      REF (dir with p{128,1024,4096,16384}.ids.json and the reference build's bench_qwen4.py plasm.pN.r0.json;
#      default PLASM_GATES_REF, so a lab can set its current reference once in its environment),
#      BASE (git rev for gfx1201_ident.sh and gfx1100_ident.sh; default: the merge base of HEAD and origin/main, which
#      must differ from HEAD), G1100_REV (rev with arch/gfx1100, default BASE), PROMPTS (pN.ids.json for
#      "ref"), NASM, LLVM.
# Stages that run the engine (pr, ids, all, gates, soak, ref) first check that both GGUF shards exist.
# Every build and GPU run holds the GPU lock (GPU_LOCK, default /tmp/qwen4-gpu.lock; LOCK_WAIT s, default 3600). Stop
# the example service unit first (arch/gfx1151/tools/serve/plasm-qwen4.service holds the lock while it runs).
# On a host where several users share the GPU and /tmp is sticky with fs.protected_regular=2, another user's lock
# file in /tmp cannot be opened: set GPU_LOCK to a file in a shared, non-sticky directory. A dispatch timeout = GPU
# hang: stop, report.
# Ends with one line per checked step and "GATES PASS|FAIL"; exit 1 when any step failed.
set -u
PORT=$(cd "$(dirname "$0")/../../../.." && pwd)
WORK=${WORK:-$PORT/arch/gfx1151/build}; export WORK
export PLASM_MODEL_DIR=${MODELS:-$PORT/models}
SHARD1=$PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
SHARD2=$PLASM_MODEL_DIR/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
O=$WORK/gates; mkdir -p $O
L="flock -w ${LOCK_WAIT:-3600} ${GPU_LOCK:-/tmp/qwen4-gpu.lock}"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/gates.log; }
SUMMARY=(); FAILED=0; T_START=$(date +%s)
res() { # res NAME RC DETAIL: log a checked step and remember it for the summary
  local v=PASS; [ "$2" = 0 ] || { v=FAIL; FAILED=1; }
  log "$1 rc=$2 $3"; SUMMARY+=("$v  $1  $3")
}
stage=${1:-all}
case "$stage" in
  pr|all|build|link|unit|ids|dflash2|gates|soak|ref) ;;
  -h|--help|help) sed -n '5,/^set -u/p' "$0" | sed '$d'; exit 0 ;;
  *) echo "gates.sh: unknown stage '$stage' (pr|all|build|link|unit|ids|dflash2|gates|soak|ref REV)" >&2; exit 2 ;;
esac
if [ "$stage" != build ] && [ "$stage" != link ] && [ "$stage" != unit ]; then
  for f in "$SHARD1" "$SHARD2"; do
    [ -f "$f" ] || { echo "gates.sh: model not found: $f (set MODELS to the dir holding qwen4-35b-a3b/)" >&2; exit 2; }
  done
fi
on() { local s; for s in "$@"; do [ "$stage" = "$s" ] && return 0; done; return 1; }
REF=${REF:-${PLASM_GATES_REF:-}}
if [ -n "${REF:-}" ]; then P1K=$REF/p1024.ids.json; P16K=$REF/p16384.ids.json
else P1K=$WORK/p3ctx/g1024.ids.json; P16K=$WORK/p3ctx/g16384.ids.json; fi
on pr ids && [ -z "${REF:-}" ] && { echo "stage $stage needs REF (dir with pN.ids.json and plasm.pN.r0.json; make one with: gates.sh ref <base rev>)" >&2; exit 2; }
DRAFTER=$PLASM_MODEL_DIR/qwen4-dflash2
on dflash2 && { [ -f "$DRAFTER/dflash2_q8_0.bin" ] && [ -f "$DRAFTER/dflash2_codebooks.bin" ] || { echo "stage dflash2 needs the drafter: $DRAFTER/dflash2_q8_0.bin and dflash2_codebooks.bin" >&2; exit 2; }; }
build_all() { # build_all PORT WORK: kernels and the two serve engines of the tree PORT into WORK
  local P=$1 W=$2
  $L bash "$P/arch/gfx1151/translate/build_kernels.sh" -o "$W/isa" "$P/arch/gfx1151/translate/lists/qwen4_mtp3.txt" "$P/arch/gfx1151/translate/lists/qwen4_other.txt" > "$O/b-isa.log" 2>&1; res "build isa" $? ""
  $L bash "$P/arch/gfx1151/engines/qwen4ctx/build_qsa.sh" > "$O/b-qsa.log" 2>&1; res "build qsa" $? ""
  $L bash "$P/arch/gfx1151/engines/qwen4ctx/build_lmh.sh" > "$O/b-lmh.log" 2>&1; res "build lmh" $? ""
  $L bash "$P/arch/gfx1151/engines/qwen4ctx/build_prefill.sh" > "$O/b-prefill.log" 2>&1; res "build prefill" $? ""
  $L bash "$P/arch/gfx1151/engines/qwen4ctx/pf_gemm/build_pf.sh" > "$O/b-pf.log" 2>&1; res "build pf_gemm" $? ""
  $L bash "$P/arch/gfx1151/engines/qwen4ctx/build_dec.sh" > "$O/b-dec.log" 2>&1; res "build dec" $? ""
  $L bash "$P/arch/gfx1151/engines/qwen4ctx/build_q4gemv.sh" > "$O/b-q4gemv.log" 2>&1; res "build q4gemv" $? ""
  $L env TEST=1 bash "$P/arch/gfx1151/engines/qwen4ctx/gemv/build_gemv.sh" > "$O/b-gemv.log" 2>&1; res "build gemv" $? ""
  $L env WORK="$W" B="$W/b-pf" SERVE=1 PF=1 MAX_SEQ=32768 bash "$P/arch/gfx1151/tools/build_qwen4.sh" > "$O/b-eng-pf.log" 2>&1; res "build engine pf" $? ""
  $L env WORK="$W" B="$W/b-tok" SERVE=1 PF=0 MAX_SEQ=32768 bash "$P/arch/gfx1151/tools/build_qwen4.sh" > "$O/b-eng-tok.log" 2>&1; res "build engine tok" $? ""
}
if on ref; then
  REV=${2:-}; [ -n "$REV" ] || { echo "usage: gates.sh ref <git rev>" >&2; exit 2; }
  short=$(git -C "$PORT" rev-parse --short "$REV" 2>/dev/null) || { echo "gates.sh: unknown revision $REV" >&2; exit 2; }
  src="$WORK/ref-src"; R="$WORK/ref-$short"
  [ -n "${PROMPTS:-}" ] || [ -n "${LL:-}" ] || { echo "gates.sh ref: set LL (llama.cpp bin dir, to tokenize) or PROMPTS" >&2; exit 2; }
  rm -rf -- "$src"; mkdir -p "$src" "$R"
  git -C "$PORT" archive "$REV" | tar -x -C "$src"; res "ref source $short" $? ""
  log "ref build start ($REV = $short)"
  build_all "$src" "$src/arch/gfx1151/build"
  if [ -n "${PROMPTS:-}" ]; then cp "$PROMPTS"/p{128,1024,4096,16384}.ids.json "$R/"; fi
  python3 -I "$PORT/arch/gfx1151/tools/bench/bench_qwen4.py" --engine "$src/arch/gfx1151/build/b-pf/qwen4/build/qwen4_kfd" \
    --ll "${LL:-/nonexistent}" --models "$PLASM_MODEL_DIR" --configs plasm --lens 128,1024,4096,16384 --reps 1 --out "$R" \
    > "$O/ref.log" 2>&1
  rc=$?; for n in 128 1024 4096 16384; do [ -s "$R/plasm.p$n.r0.json" ] || rc=1; done
  res "ref ids $short" $rc "$R"
  [ $rc = 0 ] && log "REF=$R"
  REF="$R"
fi
if on all build pr; then
  log build start
  build_all $PORT $WORK
fi
if on all link pr; then
  W=$WORK/link-check bash $PORT/arch/gfx1151/tests/qwen4ctx/link_check.sh > $O/l-link.log 2>&1; res "link check" $? "$(tail -1 $O/l-link.log)"
  if [ -z "${BASE:-}" ]; then
    BASE=$(git -C $PORT merge-base HEAD origin/main 2>/dev/null)
    if [ -z "$BASE" ] || [ "$BASE" = "$(git -C $PORT rev-parse HEAD)" ]; then
      echo "gates.sh: set BASE to the revision this change is based on (merge-base with origin/main is HEAD or missing)" >&2
      exit 2
    fi
    log "BASE = merge-base HEAD origin/main = $(git -C $PORT rev-parse --short $BASE)"
  fi
  WORK=$WORK bash $PORT/arch/gfx1151/tests/ctx/gfx1201_ident.sh $BASE > $O/l-ident.log 2>&1; res "gfx1201 identical" $? "$(tail -1 $O/l-ident.log)"
  WORK=$WORK bash $PORT/arch/gfx1151/tests/ctx/gfx1100_ident.sh $BASE > $O/l-ident1100.log 2>&1; res "gfx1100 identical" $? "$(tail -1 $O/l-ident1100.log)"
fi
if on all unit pr; then
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_halo_tests.sh > $O/u-qsa.log 2>&1; res "qsa kernels" $? "$(tail -1 $O/u-qsa.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_dec_tests.sh > $O/u-dec.log 2>&1; res "decode kernels" $? "$(tail -1 $O/u-dec.log)"
  (cd $PORT/arch/gfx1151/tests/qwen4ctx && bash run_halo.sh harness && bash run_halo.sh gemm) > $O/u-pf.log 2>&1; res "prefill kernels" $? "$(tail -1 $O/u-pf.log)"
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_q4gemv_tests.sh > $O/u-q4gemv.log 2>&1; res "q4gemv kernel" $? "$(tail -1 $O/u-q4gemv.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_moedn_tests.sh > $O/u-moedn.log 2>&1; res "decode moe down kernels" $? "$(tail -1 $O/u-moedn.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_q8hc_tests.sh > $O/u-q8hc.log 2>&1; res "decode hc q8 kernels" $? "$(tail -1 $O/u-q8hc.log)"
  ( . $PORT/arch/gfx1151/tests/qwen4ctx/gpu_run.sh; gpu_run 600 $PORT/arch/gfx1151/engines/qwen4ctx/gemv/build/gemv_gpu $WORK/isa/bin $PORT/arch/gfx1151/engines/qwen4ctx/gemv/build --plant ) > $O/u-gemv.log 2>&1; res "decode gemv kernels" $? "$(tail -1 $O/u-gemv.log)"
  bash $PORT/arch/gfx1151/tests/qwen4ctx/run_pfattn_tests.sh > $O/u-pfattn.log 2>&1; res "pf attention" $? "$(tail -1 $O/u-pfattn.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_pfhc_tests.sh > $O/u-pfhc.log 2>&1; res "prefill hc chain" $? "$(tail -1 $O/u-pfhc.log)"
  TBIN=$WORK/isa/bin bash $PORT/arch/gfx1151/tests/qwen4ctx/run_route_scan_tests.sh > $O/u-route.log 2>&1; res "prefill route/scan kernels" $? "$(tail -1 $O/u-route.log)"
fi
if on all unit; then
  T=$PORT/arch/gfx1201/tests/tok
  python3 -I $T/gen_corpus.py $WORK/tok-corpus ${WORKLOADS:-} > $O/u-tok.log 2>&1
  MODEL=$SHARD1 LOCK="${GPU_LOCK:-/tmp/qwen4-gpu.lock}" bash $T/llama_ids.sh $WORK/tok-corpus $WORK/tok-llama-ids >> $O/u-tok.log 2>&1; log "tokenizer llama ids rc=$?"
  UDATA=${UDATA:-/dev/null} bash $T/run_tests.sh $PORT/arch/gfx1201/engines/qwen4 $SHARD1 $WORK/tok-corpus $WORK/tok-llama-ids $WORK/tok-test >> $O/u-tok.log 2>&1
  res tokenizer $? "$(tail -1 $O/u-tok.log)"
fi
if on pr ids || { on all && [ -n "${REF:-}" ]; }; then
  python3 -I $PORT/arch/gfx1151/tests/ctx/idcheck.py $WORK/b-pf/qwen4/build/qwen4_kfd $REF --out $O/ids > $O/i-ids.log 2>&1
  res "4-prompt ids" $? "$(tail -1 $O/i-ids.log)"
fi
if on all pr dflash2; then
  if [ -f "$DRAFTER/dflash2_q8_0.bin" ] && [ -f "$DRAFTER/dflash2_codebooks.bin" ]; then
    D=$PORT/arch/gfx1151/tests/ctx/dflash2_ids.py
    python3 -I $D $WORK/b-pf/qwen4/build/qwen4_kfd --out $O/dflash2-pf > $O/d-pf.log 2>&1
    res "dflash2 ids, chunked prefill" $? "$(tail -1 $O/d-pf.log)"
    python3 -I $D $WORK/b-tok/qwen4/build/qwen4_kfd --df-b 4,6 --long 0 --out $O/dflash2-tok > $O/d-tok.log 2>&1
    res "dflash2 ids, per-token prefill" $? "$(tail -1 $O/d-tok.log)"
  else
    log "dflash2 ids: not run (no drafter in $DRAFTER)"
    SUMMARY+=("INFO  dflash2 ids  not run (no drafter in $DRAFTER)")
  fi
fi
if on all gates; then
  # Each N: llama.cpp reference ids (p3_ctx.sh), then Plasm b-pf timed on the same ids. The step fails when either run
  # fails, the summary is missing, or fewer than GATE_MIN_PREFIX (default 1: the prefill's own token) leading ids agree.
  # The tok/s figures in the line are informational.
  for N in 1024 4096 16384; do
    OUT=$WORK/p3ctx ENG=$WORK/b-pf/qwen4/build/qwen4_kfd bash $PORT/arch/gfx1151/tests/p3/p3_ctx.sh $N g$N 256 > $O/g$N.p3.log 2>&1
    rc_ref=$?
    $L timeout 3600 python3 -I $PORT/arch/gfx1151/tests/ctx/timed_serve.py $WORK/b-pf/qwen4/build/qwen4_kfd $WORK/p3ctx/g$N.ids.json 256 $O/g$N.timed.json > $O/g$N.timed.log 2>&1
    rc_run=$?
    msg=$(python3 -I - $N $WORK/p3ctx/g$N.ids.json $O/g$N.timed.json ${GATE_MIN_PREFIX:-1} <<'PY' 2>&1
import json, sys
n, minp = sys.argv[1], int(sys.argv[4])
d = json.load(open(sys.argv[2])); t = json.load(open(sys.argv[3]))
a, b = t.get('plasm', []), d.get('llama', [])
k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
print('prompt %d, identical prefix %d of %d, prefill %.1f tok/s, decode %.1f tok/s, ttft %.2f s'
      % (t['n_prompt'], k, min(len(a), len(b)), t.get('prefill_tok_s', 0), t.get('decode_tok_s', 0), t.get('ttft_s', 0)))
sys.exit(0 if t.get('rc') == 0 and b and k >= minp else 1)
PY
)
    rc_sum=$?
    rc=0; [ $rc_ref = 0 ] && [ $rc_run = 0 ] && [ $rc_sum = 0 ] || rc=1
    res "gate $N vs llama.cpp" $rc "$(echo "$msg" | tail -1) (p3_ctx rc=$rc_ref, timed rc=$rc_run)"
  done
  $L timeout 3600 python3 -I $PORT/arch/gfx1151/tests/ctx/timed_serve.py $WORK/b-tok/qwen4/build/qwen4_kfd $WORK/p3ctx/g1024.ids.json 256 $O/t1024.timed.json > $O/t1024.timed.log 2>&1
  rc_run=$?
  msg=$(python3 -I - $O/g1024.timed.json $O/t1024.timed.json ${GATE_MIN_PREFIX:-1} <<'PY' 2>&1
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
x, y = a.get('plasm', []), b.get('plasm', [])
k = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
print('identical prefix %d of %d' % (k, min(len(x), len(y))))
sys.exit(0 if a.get('rc') == 0 and b.get('rc') == 0 and y and k >= int(sys.argv[3]) else 1)
PY
)
  rc_sum=$?
  rc=0; [ $rc_run = 0 ] && [ $rc_sum = 0 ] || rc=1
  res "chunked vs per-token at 1K" $rc "$(echo "$msg" | tail -1) (timed rc=$rc_run)"
  # GPU faults logged by the kernel since this run started; needs passwordless journalctl (sudo -n), else unavailable
  if J=$(sudo -n journalctl -k --since "@$T_START" --no-pager 2>/dev/null); then
    nf=$(printf '%s\n' "$J" | grep -cE 'page fault|amdgpu.*(error|timeout|hang)')
    res "kernel GPU faults since start" $([ "$nf" = 0 ] && echo 0 || echo 1) "$nf"
  else
    log "kernel GPU faults since start: unavailable (needs passwordless 'sudo -n journalctl'); not checked"
    SUMMARY+=("INFO  kernel GPU faults  unavailable (no journal access)")
  fi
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
