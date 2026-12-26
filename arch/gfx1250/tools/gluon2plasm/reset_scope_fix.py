# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Rewrite Lamport inbox resets from write-through NT system-scope stores to device-scope stores.

Gluon's cache_modifier=".wt" lowers to `global_store ... th:TH_STORE_NT scope:SCOPE_SYS` plus
s_wait_storecnt 0. The NT hint is the expensive part on MI455X: each lane writes 16 B at a 32 B stride, and
the non-temporal path handles those partial lines slowly (ergo_boundary_attn 26 us warm; SCOPE_DEV without NT
7.2 us, same code otherwise; 2026-12-17). Device scope keeps what the reset needs: the store writes through
past the XCD's L2, so no dirty -0.0 line can be evicted over a peer's later push. Gluon has no modifier for a
device-scope store without NT (.cg and the default give plain stores, .cs gives NT), so this pass edits the
imported macro asm: only the M_SCOPE_SYS|M_TH(1) flag word of GLOBAL_STORE macros changes (same encoding
length, the waits stay), and the trailing objdump comment is updated to match.
usage: reset_scope_fix.py kernel.asm...
"""

import sys
from pathlib import Path

total = 0
for f in sys.argv[1:]:
    p = Path(f)
    lines = p.read_text().splitlines()
    n = 0
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("G1250_GLOBAL_STORE") and "M_SCOPE_SYS|M_TH(1)" in ln:
            ln = ln.replace("M_SCOPE_SYS|M_TH(1)", "M_SCOPE_DEV")
            lines[i] = ln.replace("th:TH_STORE_NT scope:SCOPE_SYS", "scope:SCOPE_DEV")
            n += 1
    if n:
        p.write_text("\n".join(lines) + "\n")
    print(f"{p.name}: {n} reset store(s) -> SCOPE_DEV")
    total += n
print(f"{total} store(s) rewritten in {len(sys.argv) - 1} file(s)")
