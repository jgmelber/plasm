# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU check: the C1 HTTP server and the engine agree on the sequence limit,
vocabulary and EOS ID in every build mode.

serve_c1() returns 1 without a message when the engine passes a different
value, so a mismatch would stop `--serve` after the weights load.
"""

import re
import struct
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def serve_c1_enum():
    src = (HERE / "serve_c1.c").read_text()
    m = re.search(r"enum\s*\{([^}]*)\}", src)
    return {k: int(v) for k, v in re.findall(r"(\w+)\s*=\s*(\d+)", m.group(1))}


@pytest.mark.parametrize("flags", [[], ["-DMM_SPX_TP4"], ["-DMM_SPX_TP4", "-DMM_BF16_ACT"]])
def test_engine_constants_match_serve_c1(tmp_path, flags):
    asm = tmp_path / "c.asm"
    asm.write_text('%include "minimax_consts.inc"\ndd MM_MAX_SEQ, MM_VOCAB, MM_EOS_ID\n')
    out = tmp_path / "c.bin"
    subprocess.run(["nasm", "-f", "bin", f"-I{HERE}/", *flags, str(asm), "-o", str(out)], check=True)
    max_seq, vocab, eos = struct.unpack("<3I", out.read_bytes())
    c = serve_c1_enum()
    assert (max_seq, vocab, eos) == (c["MAX_SEQ"], c["VOCAB"], c["EOS"]), flags
