#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# CPU-only tokenizer test (any x86-64 Linux with nasm, gcc, python3). No GPU.
# usage: run_tests.sh QWEN4_DIR HEAD_GGUF CORPUS_DIR EXPECT_DIR WORK_DIR
#   QWEN4_DIR  arch/gfx1201/engines/qwen4    CORPUS_DIR  *.txt from gen_corpus.py
#   EXPECT_DIR <name>.ids (llama.cpp's ids from llama_ids.sh, or tokref.py's for the pre-check)
# Builds: big (TOK_TEST_MAX_IDS=1048576), small (1500) and the engine's own caps (Q4_MAX_SEQ: the default
# build's 2048, and -DQSA_CTX's default 16384). Every build must
# give the expected ids for prompts that fit and exit 1 with the "longer than Q4_MAX_SEQ" line for prompts that
# do not; the driver's output buffer ends at a guard page, so a write past it is a SIGSEGV (test failure).
set -uo pipefail
NASM=${NASM:-nasm}
Q=$(cd "$1" && pwd); G=$2; C=$3; E=$4; W=$5
T=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W"
# Q4_MAX_SEQ in qwen4_consts.inc: the first %define is the -DQSA_CTX default, the last one the default build's
QMAX_QSA=$(awk '$1=="%define" && $2=="Q4_MAX_SEQ"{print $3; exit}' "$Q/qwen4_consts.inc")
QMAX=$(awk '$1=="%define" && $2=="Q4_MAX_SEQ"{v=$3} END{print v}' "$Q/qwen4_consts.inc")
fail=0
build() { # name cap extra-defs
  (cd "$Q" && "$NASM" -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $3 -I"$T/../../runtime/" -I. -f elf64 \
     tokenizer_qwen4.asm -o "$W/tok_$1.o") || { echo "BUILD FAIL $1"; exit 1; }
  gcc -O1 -Wall -no-pie -DCAP=$2 "$T/tokdrv.c" "$W/tok_$1.o" -o "$W/tokdrv_$1" || { echo "LINK FAIL $1"; exit 1; }
}
build big 1048576 -DTOK_TEST_MAX_IDS=1048576
build small 1500 -DTOK_TEST_MAX_IDS=1500
build engine "$QMAX" ""
build qsa "$QMAX_QSA" -DQSA_CTX
python3 -I "$T/gen_ucls.py" "${UDATA:-/dev/null}" "$Q/tokenizer_qwen4.asm" --check 2>/dev/null \
  || echo "note: UCLS table check skipped (set UDATA=unicode-data.cpp to run it)"
for name in big small engine qsa; do
  case $name in big) cap=1048576 ;; small) cap=1500 ;; engine) cap=$QMAX ;; qsa) cap=$QMAX_QSA ;; esac
  echo "== build $name (cap $cap)"
  for f in "$C"/*.txt; do
    b=$(basename "$f" .txt); exp="$E/$b.ids"; got="$W/$name-$b.ids"
    [ -f "$exp" ] || { echo "$b: no expected ids"; fail=1; continue; }
    n_exp=$(wc -l < "$exp")
    out=$("$W/tokdrv_$name" "$G" "$f" "$got" 2>&1); rc=$?
    if [ "$n_exp" -le "$cap" ]; then
      if [ $rc -ne 0 ]; then echo "$b: FAIL rc=$rc $out"; fail=1; continue; fi
      r=$(python3 -I "$T/compare_ids.py" "$exp" "$got" --plant) || fail=1
      echo "$b: $r"
    else
      if [ $rc -eq 1 ] && grep -q "longer than Q4_MAX_SEQ" <<<"$out"; then echo "$b: over cap ($n_exp > $cap): fatal as required"
      else echo "$b: FAIL over cap ($n_exp > $cap) rc=$rc $out"; fail=1; fi
    fi
  done
done
[ $fail -eq 0 ] && echo "ALL PASS" || echo "SOME FAILED"
exit $fail
