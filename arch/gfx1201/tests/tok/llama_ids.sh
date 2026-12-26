#!/bin/bash
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# llama_ids.sh CORPUS_DIR OUT_DIR: llama.cpp's own ids for the tokenizer corpus (the reference for
# run_tests.sh). llama-server runs on the CPU (-ngl 0); /tmp/qwen4-gpu.lock is held while it runs.
#
#   For each CORPUS_DIR/<name>.txt (one user message):
#     1. /apply-template {messages: [user], chat_template_kwargs: {enable_thinking: false}} and compare with the
#        string Plasm encodes (reasoning effort "off"); the result goes to OUT_DIR/template.tsv.
#     2. /tokenize {content: <Plasm's rendered string>, add_special: true, parse_special: true}: the same call
#        llama-server makes for a chat request -> OUT_DIR/<name>.ids (one id per line).
#   A file that is not valid UTF-8 cannot travel in JSON; it goes through llama-tokenize (same vocab code) if the
#   llama.cpp build has it, else it is listed as skipped.
#
# Env: MODEL (first GGUF shard), LL (install prefix of a llama.cpp v1.1.1 build), PORT (HTTP port),
#      LOCK (default /tmp/qwen4-gpu.lock).
# Then: run_tests.sh <qwen4 dir> <first shard> CORPUS_DIR OUT_DIR <work dir>
set -u
C=$(cd "$1" && pwd); O=$2; mkdir -p "$O"; O=$(cd "$O" && pwd)
M=${MODEL:?set MODEL to the first GGUF shard}
LL=${LL:?set LL to the install prefix of a llama.cpp build (LL/bin/llama-server)}
PORT=${PORT:-18094}
LOCK=${LOCK:-/tmp/qwen4-gpu.lock}
export C O M LL PORT
flock -w 1800 "$LOCK" bash -c '
  LD_LIBRARY_PATH=$LL/lib:$LL/lib/x86_64-linux-gnu $LL/bin/llama-server -m $M -ngl 0 -c 4096 -np 1 --port $PORT \
      --host 127.0.0.1 > $O/server.log 2>&1 &
  SP=$!
  for i in $(seq 1 600); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; sleep 1; done
  python3 -I - <<'"'"'PY'"'"'
import glob, json, os, re, subprocess, urllib.request
C, O, M, LL, PORT = (os.environ[k] for k in ("C", "O", "M", "LL", "PORT"))
PRE = b"<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
SUF = b"<|im_end|>\n<|im_start|>assistant\n<think></think>"
def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:%s%s" % (PORT, path), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))
tpl = open(os.path.join(O, "template.tsv"), "w")
for p in sorted(glob.glob(os.path.join(C, "*.txt"))):
    name = os.path.basename(p)[:-4]
    raw = open(p, "rb").read()
    rendered = PRE + raw + SUF
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        tool = os.path.join(LL, "bin", "llama-tokenize")
        if not os.path.exists(tool):
            print(name, "SKIPPED: not UTF-8 and no llama-tokenize"); continue
        tmp = os.path.join(O, name + ".rendered")
        open(tmp, "wb").write(rendered)
        env = dict(os.environ, LD_LIBRARY_PATH=os.path.join(LL, "lib") + ":" + os.path.join(LL, "lib", "x86_64-linux-gnu"))
        out = subprocess.run([tool, "-m", M, "-f", tmp, "--ids", "--log-disable", "--no-escape"], env=env,
                             capture_output=True, text=True).stdout
        ids = [int(x) for x in re.findall(r"-?\d+", out.strip().splitlines()[-1])] if out.strip() else []
        open(os.path.join(O, name + ".ids"), "w").write("".join("%d\n" % i for i in ids))
        print(name, len(ids), "(llama-tokenize)"); continue
    try:
        r = post("/apply-template", {"messages": [{"role": "user", "content": text}],
                                     "chat_template_kwargs": {"enable_thinking": False}})
        ok = r.get("prompt", "").encode("utf-8") == rendered
        tpl.write("%s\t%s\n" % (name, "same" if ok else "DIFFERENT: " + json.dumps(r.get("prompt", "")[:200])))
    except Exception as e:
        tpl.write("%s\tapply-template failed: %s\n" % (name, e))
    r = post("/tokenize", {"content": rendered.decode("utf-8"), "add_special": True, "parse_special": True})
    ids = [t if isinstance(t, int) else t["id"] for t in r["tokens"]]
    open(os.path.join(O, name + ".ids"), "w").write("".join("%d\n" % i for i in ids))
    print(name, len(ids))
tpl.close()
PY
  kill $SP; wait $SP 2>/dev/null
'
echo "done: $O (template check: $O/template.tsv)"
