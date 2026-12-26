#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_moe_df.py: barrier-free (_df) versions of the tep4 expert GEMM images, written to tep4/kernels.

The down pass is enqueued without a barrier behind the up pass; a down workgroup waits only for its own expert tile:
  up    output stores at device scope (written through); after s_wait_storecnt 0 every wave stores the epoch to
        F[4 * workgroup + wave]
  down  with its first weights already loading, polls the 4 * NBu words of its tile (NBu = 4096 / BLOCK_N column blocks
        of the up pass) until all of them hold the epoch, then reads the up output
  both  workgroup i works on column block i % NB of tile i / NB, so that tiles finish in order (the Gluon images take
        tile i % max_tiles; the hand-written 64-row images have this order already)
Kernargs are those of the source images with GLOBAL_SCRATCH = F and PROFILE_SCRATCH = epoch (u32), the same for the up
and the down pass of a layer and different from every value left in F.

The down pass does no cache invalidate after the poll. That is safe because the last reads of the up output buffer
(the down pass of the layer before) come before a full barrier with an agent-scope acquire, which itself comes before
the up pass: no cache can hold an old copy of a line that the up pass writes. The caller must keep it that way.
The up workgroups are all launched before the first down workgroup (one queue, in order), so waiting cannot deadlock.

s[96:105] are free in all source images; the down pass also uses 5 VGPRs that the image loads later."""

import os
import re
import subprocess
import sys

ERGO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KDIR = os.path.join(ERGO, "tep4", "kernels")
ISA = os.path.abspath(os.path.join(ERGO, "../../../../toolchain/isa"))
# output stores of a source image that miss the wait for the VALU write of their address (g1250_alu_hazards.py)
LATE_ADDR = {"ergo_moe_dn_m32_n256_k256_b3": ("BUFFER_STORE_B128 34, 234,", "BUFFER_STORE_B128 0, 235,")}
# source image, output image, first of the 5 VGPRs (down pass), workgroup order to change
IMAGES = [
    ("ergo_moe_up_m16_n128_k512_b2", "ergo_moe_up_m16_n128_k512_df", None, True),
    ("ergo_moe_dn_m16_n128_k512_b2", "ergo_moe_dn_m16_n128_k512_df", 100, True),
    ("ergo_moe_up_m32_n256_k256_b3", "ergo_moe_up_m32_n256_k256_df", None, True),
    ("ergo_moe_dn_m32_n256_k256_b3", "ergo_moe_dn_m32_n256_k256_df", 150, True),
    ("ergo_moe_up_m64_n256_k256_v3_agy", "ergo_moe_up_m64_n256_k256_df", None, False),
    ("ergo_moe_dn_m64_n256_k256_v3_agy", "ergo_moe_dn_m64_n256_k256_df", 16, False),
]


def code(line):
    return line.split(";")[0].rstrip()


def entry(ka, nb, perm, up):
    """s[96:97] = F, s98 = epoch; down: s104 = tile, s105 = number of tiles; perm: s100 = workgroup number for the image."""
    out = [f"    G1250_S_LOAD_B128 96, 0, {ka['KA_GLOBAL_SCRATCH']}, S_NULL"]
    if perm:
        out.append(f"    G1250_S_LOAD_B32 101, 0, {ka['KA_MAX_TILES']}, S_NULL")
    if not up:
        out.append(f"    G1250_S_LOAD_B64 102, 0, {ka['KA_META']}, S_NULL")
    out += ["    G1250_S_WAIT_KMCNT 0", f"    G1250_S_LSHR_B32 104, S_TTMP(9), R_IMM({nb.bit_length() - 1})"]
    if perm:
        out += [
            f"    G1250_S_AND_B32 105, S_TTMP(9), R_IMM({nb - 1})",
            "    G1250_S_MUL_I32 100, 105, 101",
            "    R4_S_ADD_CO_U32 100, 100, 104",
        ]
    if not up:
        out.append("    G1250_S_LOAD_B32 105, 102, 0, S_NULL")
    return out


def poll(nbu, v):
    """Wait until the 4 nbu words of tile s104 (< s105) hold the epoch. Keeps VCC; changes SCC."""
    w = nbu * 4 // 32  # words a lane
    out = [
        "    G1250_S_MOV_B32 101, S_VCC_LO",
        "    G1250_S_WAIT_KMCNT 0",
        "    G1250_S_CMP_LT_U32 104, 105",
        "    G1250_S_CBRANCH_SCC0 .df_go",
        f"    G1250_V_MBCNT_LO_U32_B32 {v + 4}, R_NEG(1), R_IMM(0)",
        f"    G1250_V_LSHLREV_B32_E32 {v + 4}, R_IMM({(w * 4).bit_length() - 1}), {v + 4}",
        f"    G1250_S_LSHL_B32 104, 104, R_IMM({(nbu * 16).bit_length() - 1})",
        f"    G1250_V_ADD_NC_U32_E32 {v + 4}, 104, {v + 4}",
        "    G1250_S_WAIT_ALU 0x0f9f",
        ".df_poll:",
        f"    G1250_GLOBAL_LOAD_B{32 * w} {v}, {v + 4}, 96, 0, M_SCOPE_DEV",
        "    G1250_S_WAIT_LOADCNT 0",
    ]
    out += [f"    G1250_V_XOR_B32_E32 {v + i}, 98, {v + i}" for i in range(w)]
    if w == 4:
        out += [
            f"    G1250_V_OR3_B32 {v}, R_VSRC({v}), R_VSRC({v + 1}), R_VSRC({v + 2})",
            f"    G1250_V_OR_B32_E32 {v}, R_VSRC({v}), {v + 3}",
        ]
    else:
        assert w == 2
        out.append(f"    G1250_V_OR_B32_E32 {v}, R_VSRC({v}), {v + 1}")
    return out + [
        f"    G1250_V_CMP_NE_U32_E32 R_IMM(0), {v}",
        "    G1250_S_WAIT_ALU 0x0f9f",
        "    R4_S_CBRANCH_VCCNZ .df_poll",
        "    G1250_S_MOV_B32 S_VCC_LO, 101",
        "    G1250_S_WAIT_ALU 0x0000",
        ".df_go:",
    ]


FLAG = [
    "    G1250_S_WAIT_STORECNT 0",  # the wave's output is visible to the device
    "    G1250_S_BFE_U32 104, S_TTMP(8), S_LIT32, 0x50019",  # wave of the workgroup
    "    G1250_S_LSHL_B32 105, S_TTMP(9), R_IMM(2)",
    "    R4_S_ADD_CO_U32 104, 104, 105",
    "    G1250_S_LSHL_B32 104, 104, R_IMM(2)",
    "    G1250_S_MOV_B32 S_EXEC_LO, R_IMM(1)",
    "    G1250_V_MOV_B32_E32 0, 98",
    "    G1250_V_MOV_B32_E32 1, 104",
    "    G1250_S_WAIT_ALU 0x0f9f",
    "    G1250_GLOBAL_STORE_B32 1, 0, 96, 0, M_SCOPE_DEV",
]


def device_stores(lines):
    n = 0
    for i, line in enumerate(lines):
        c = code(line)
        if re.search(r"BUFFER_STORE_B\d+", c):
            assert c.endswith("M_FMT(1)"), c
            lines[i] = c + "|M_SCOPE_DEV"
            n += 1
        elif re.search(r"GLOBAL_STORE_B\d+", c):
            assert len(c.split(",")) in (4, 5), c
            lines[i] = c + (", " if len(c.split(",")) == 4 else "|") + "M_SCOPE_DEV"  # 5th operand: flags
            n += 1
    assert n
    return n


def late_step(lines):
    """Hand images: step the address of the async scale loads before the next load (after s_wait_asynccnt 0), not right behind the
    load before it, where the load may still be in translation (tools/gluon2plasm/xcnt_fix.py). Saves the s_wait_xcnt there."""
    at = [i for i, x in enumerate(lines) if "LOAD_ASYNC_TO_LDS" in code(x)]
    assert len(at) == 3  # before the loop, one a stage
    for n, i in reversed(list(enumerate(at))):
        xcnt, wait, step = lines[i + 1 : i + 4]
        assert (
            "S_WAIT_XCNT 0" in code(xcnt)
            and "S_WAIT_ALU 0xff83" in code(wait)
            and code(step).split() == ["G1250_V_ADD_NC_U64_E32", "8,", "R_IMM(8),", "8"]
        )
        assert "V_ADD_NC_U32_E32 11," in code(lines[i - 2]) and "S_WAIT_ALU 0x0f9f" in code(lines[i - 1])
        del lines[i + 1 : i + 4]
        if n:
            lines[i - 2 : i - 1] = [wait, lines[i - 2], step]


def make(src, name, vreg, perm):
    up = "_up_" in src
    hand = src.endswith("_agy")
    text = open(f"{KDIR}/{src}.asm").read()  # noqa: SIM115
    inc = open(f"{KDIR}/{src}.inc").read()  # noqa: SIM115
    ka = {m[1]: int(m[2]) for m in re.finditer(r"_(KA_\w+)\s+(\d+)", inc)}
    bn = int(re.search(r"_n(\d+)_", src)[1])
    nb, nbu = (4096 if up else 8192) // bn, 4096 // bn
    lines = text.splitlines()
    while not re.match(r"\s*(bits|%|G1250_|R4_|\w+:)", lines[0]):
        lines.pop(0)  # the source's header comment
    assert not any(
        re.search(r"\b(9[6-9]|10[0-5])\b", re.sub(r"(R_VSRC|R_IMM|S_TTMP|HWREG)\([^)]*\)|S_LIT32.*", "", code(x)))
        for x in lines
        if re.match(r"\s*(G1250|R4)_S_", x)
    ), "s[96:105] in use"
    for st in LATE_ADDR.get(src, ()):
        (i,) = [i for i, x in enumerate(lines) if st in code(x)]
        lines.insert(i, "    G1250_S_WAIT_ALU 0x0f9f")
    if perm:
        hits = [i for i, x in enumerate(lines) if "S_TTMP(9)" in code(x)]
        assert hits
        for i in hits:
            lines[i] = lines[i].replace("S_TTMP(9)", "100", 1)
    if hand:
        late_step(lines)
    n = device_stores(lines) if up else 0
    mode = "HWREG(26, 2, 1)" if hand else "HWREG(26, 0, 2)"
    i = next(i for i, x in enumerate(lines) if mode in code(x))
    lines[i + 1 : i + 1] = entry(ka, nb, perm, up)
    if up:
        if hand:
            i = max(i for i, x in enumerate(lines) if "S_ENDPGM" in code(x))
            assert sum(1 for x in lines if "S_ENDPGM" in code(x)) == 2  # inactive tile, end
        else:
            i = next(i for i, x in enumerate(lines) if "S_SENDMSG 0x3" in code(x)) - 1
            lab = code(lines[i]).strip()
            assert (
                lab.endswith(":") and sum(1 for x in lines if re.search(rf"\b{lab[:-1]}\b", code(x))) == 2
            )  # inactive tile, here
        lines[i:i] = FLAG
    else:
        i = [i for i, x in enumerate(lines) if "TENSOR_LOAD_TO_LDS" in code(x)][1]  # 1st: weights, 2nd: the up output
        lines[i:i] = poll(nbu, vreg)
    what = f"device-scope output stores ({n}), a flag a wave" if up else "waits for its expert tile's flags"
    head = [
        "; Copyright (C) 2026 Advanced Micro Devices, Inc.",
        "; SPDX-License-Identifier: MIT",
        f"; {name}.asm - {src}.asm for a down pass that starts without a barrier:",
        f"; {what}. Written by gen/gen_moe_df.py, which describes the protocol.",
    ]
    open(f"{KDIR}/{name}.asm", "w").write("\n".join(head + lines) + "\n")  # noqa: SIM115
    inc = [x for x in inc.splitlines() if x.startswith("%define")]
    open(f"{KDIR}/{name}.inc", "w").write(  # noqa: SIM115
        "\n".join(
            head[:2]
            + [f"; {name}.inc - launch metadata, as {src}.inc (gen/gen_moe_df.py)"]
            + [x.replace(src.upper(), name.upper()) for x in inc]
        )
        + "\n"
    )
    subprocess.run(
        ["nasm", "-f", "bin", "-Wall", "-Werror", f"-I{ISA}/", f"{KDIR}/{name}.asm", "-o", os.devnull], check=True
    )
    print(name)


for args in IMAGES:
    if len(sys.argv) < 2 or args[1] in sys.argv[1:]:
        make(*args)
