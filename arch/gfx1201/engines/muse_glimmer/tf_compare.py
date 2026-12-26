#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Teacher-forced top-1 comparison.

tf_compare.py run <engine> <prompt.ids> <ref.tok> <out.json> [N]
    Run the CLI engine with --no-dflash --tf N on the prompt followed by the first N "T:" ids
    of <ref.tok> (default 512); needs PLASM_MODEL_DIR.
tf_compare.py cmp <a.json> <b.json> [gap_thresh]
    Agreement of a vs b, with a near-tie check on the mismatches.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile


def f32(h):
    """Float value of an f32 bit pattern printed in hex."""
    return struct.unpack("<f", struct.pack("<I", int(h, 16) & 0xFFFFFFFF))[0]


def parse_rows(text):
    """(argmax, top1, top2, nll) per "F:" line of the engine output.

    Every line starts with argmax, top-1 logit and top-2 logit. The rows of forced ids that have
    a next forced id add lse and the logit of that id: nll = lse - logit. The first line (the
    prefill argmax) and the row of the last forced id stop after three fields: nll is None.
    """
    rows = []
    for line in text.splitlines():
        if not line.startswith("F:"):
            continue
        f = line.strip().removeprefix("F:").split(":")
        if len(f) < 3:
            raise ValueError(f"malformed row: {line!r}")
        nll = f32(f[3]) - f32(f[4]) if len(f) >= 5 else None
        rows.append((int(f[0], 16), f32(f[1]), f32(f[2]), nll))
    return rows


def run(eng, pids, ref, out, n):
    if n <= 0:
        sys.exit(f"N must be > 0 (got {n})")
    if "PLASM_MODEL_DIR" not in os.environ:
        sys.exit("PLASM_MODEL_DIR is not set")
    with open(pids, "rb") as fh:
        p = fh.read()
    with open(ref) as fh:
        r = [int(line.removeprefix("T:"), 16) for line in fh if line.startswith("T:")][:n]
    n = len(r)
    if n == 0:
        sys.exit(f"{ref}: no T: lines")
    fd, tmp = tempfile.mkstemp(suffix=".ids")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(p + struct.pack(f"<{n}I", *r))
        cmd = [eng, "--no-dflash", "--ids-file", tmp, "--tf", str(n), "1"]
        o = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=900).stdout
    except subprocess.CalledProcessError as e:
        sys.exit(f"{eng} exited with status {e.returncode}:\n{e.stdout[-2000:]}{e.stderr[-2000:]}")
    finally:
        os.unlink(tmp)
    rows = parse_rows(o)
    # row j predicts r[j] (row 0 = prefill argmax), row n predicts beyond ref
    if len(rows) != n + 1:
        sys.exit(f"{eng}: expected {n + 1} F: rows, got {len(rows)}")
    pred, top1, top2, nll = (list(c) for c in zip(*rows))
    with open(out, "w") as fh:
        json.dump({"ref": r, "pred": pred, "top1": top1, "top2": top2, "nll": nll}, fh)
    agree = sum(1 for j in range(n) if pred[j] == r[j])
    msg = f"{out}: {len(rows)} rows, top1 == ref {agree}/{n}"
    # rows 1..n carry the NLL of the next forced id, r[j] (none for row n: there is no r[n])
    nlls = [x for x in nll[1:] if x is not None]
    if nlls:
        msg += f", mean NLL {sum(nlls) / len(nlls):.4f} over {len(nlls)} rows"
    print(msg)


def compare(a, b, th):
    with open(a) as fh:
        A = json.load(fh)
    with open(b) as fh:
        B = json.load(fh)
    n = min(len(A["pred"]), len(B["pred"]), len(A["ref"]) + 1) - 1
    if n <= 0:
        sys.exit("no rows to compare")
    mism = [j for j in range(n) if A["pred"][j] != B["pred"][j]]

    def gap(D, j):
        return D["top1"][j] - D["top2"][j] if j > 0 else float("nan")

    big = [j for j in mism if not (gap(A, j) < th or gap(B, j) < th)]
    print(
        f"agree {n - len(mism)}/{n} = {100.0 * (n - len(mism)) / n:.2f}%  "
        f"mismatches {len(mism)}, non-near-tie (gap >= {th} in both) {len(big)}"
    )
    for j in mism:
        print(f"  pos {j}: a={A['pred'][j]} gap_a={gap(A, j):.4f}  b={B['pred'][j]} gap_b={gap(B, j):.4f}")


def main(argv):
    if len(argv) >= 6 and argv[1] == "run":
        run(*argv[2:6], int(argv[6]) if len(argv) > 6 else 512)
    elif len(argv) >= 4 and argv[1] == "cmp":
        compare(*argv[2:4], float(argv[4]) if len(argv) > 4 else 0.2)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
