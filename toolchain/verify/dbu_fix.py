#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""dbu_fix.py (Agent T) - lean def-before-use checker: per-basic-block bitset fixpoint, NO path enumeration, NO symbolic facts.

  dbu_fix.py [--json OUT] [--max-per-kernel N] [--mem-gb G] [--fail-undef-all] BIN_OR_DIR [...]

Memory is O(blocks x registers) bits.  Two forward dataflows over the CFG (worklist to fixpoint):
  W  = registers written on EVERY path from entry   (meet = intersection)
  M  = registers written on SOME path from entry    (meet = union)
A read of r at pc with r not in W is UNDEF-ALL (r not in M: no path writes it) or UNDEF-PATH (some path writes it, another
does not - the e1e9078 s32 class).  Dispatch-initialised registers (s[0:nuser), the sys SGPRs after them, v0, exec) are
treated as written.  Self-imposed RLIMIT_AS guard (--mem-gb, default 4) so a bug cannot take the host down."""

import argparse
import json
import os
import re
import resource
import shutil
import struct
import subprocess
import sys
import tempfile

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
_TOOLCHAIN_DIR = os.path.abspath(os.path.join(_TOOLS_DIR, "..", "..", "..", "toolchain"))
if _TOOLCHAIN_DIR not in sys.path:
    sys.path.insert(0, _TOOLCHAIN_DIR)
from amdgpu import wrap_amdgpu_elf

OBJDUMP = os.environ.get("LLVM_OBJDUMP") or shutil.which("llvm-objdump") or "/opt/rocm/llvm/bin/llvm-objdump"
LINE = re.compile(
    r"^\s+([a-z_0-9]+)\s*(.*?)\s*//\s*([0-9A-Fa-f]+):\s*((?:[0-9A-Fa-f]{8}\s*)+)(?:<k(?:\+0x([0-9a-f]+))?>)?\s*$"
)
REG = re.compile(
    r"(?<![\w])([vs])(\d+)(?![\d\w:])|(?<![\w])([vs])\[(\d+):(\d+)\]|\b(vcc_lo|vcc_hi|vcc|exec_lo|exec_hi|exec|m0|scc)\b"
)
MODS = (
    r"\s+(?:row_|quad_perm|row_mask|bank_mask|offset|op_sel|neg_|neg:|clamp|bound_ctrl|fi:|th:|scope:|nv|idxen|offen|"
    r"matrix_|index_key|reuse|byte_sel|lds|dlc|glc|slc|format|dmask|dim|unorm|a16|r128|tfe|d16|wait_|row_share|row_xmask|dpp8)"
)
SCC_W = re.compile(
    r"^s_(add_co|sub_co|add_[iu]32|sub_[iu]32|addc|subb|min_|max_|and_|or_|xor_|nand_|nor_|xnor_|andn2|orn2|"
    r"and_not|or_not|lshl|lshr|ashr|bfe_|absdiff|not_|abs_|bcnt|quadmask|wqm|cmp|bitcmp|addk|cmpk|"
    r"barrier_signal_isfirst|bitreplicate|ff[01]_|flbit|minimum|maximum)|_saveexec|_wrexec"
)
SCC_R = re.compile(r"^s_(cselect|cmov|cmovk|addc|subb|add_co_ci|sub_co_ci|cbranch_scc)")
TERM = ("s_endpgm", "s_endpgm_saved", "s_endpgm_ordered_ps_done", "s_rfe_b64", "s_trap")
NOREG_SOPP = (
    "s_nop",
    "s_wait",
    "s_delay_alu",
    "s_sleep",
    "s_barrier",
    "s_setprio",
    "s_set_inst_prefetch",
    "s_clause",
    "s_icache",
    "s_dcache",
    "s_waitcnt",
    "s_ttrace",
    "s_sendmsg ",
    "s_code_end",
    "s_singleuse",
    "s_version",
    "s_inst_prefetch",
)


class Indirect(Exception):
    pass


def regs(s):
    out = []
    for m in REG.finditer(s):
        if m.group(1):
            out.append(f"{m.group(1)}{m.group(2)}")
        elif m.group(3):
            out += [f"{m.group(3)}{r}" for r in range(int(m.group(4)), int(m.group(5)) + 1)]
        else:
            g = m.group(6)
            out += {"vcc": ["vcc_lo", "vcc_hi"], "exec": ["exec_lo", "exec_hi"]}.get(g, [g])
    return out


def split_ops(ops):
    ops = re.split(MODS, ops)[0]
    parts, depth, cur = [], 0, ""
    for ch in ops:
        if ch in "[(":
            depth += 1
        if ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def R(xs):
    s = set()
    for x in xs:
        s.update(regs(x))
    return s


def vector_du(mn, ops):
    p = split_ops(ops)
    if mn in ("v_nop", "v_pipeflush") or not p:
        return set(), set()
    if mn.startswith("v_cmpx"):
        return {"exec_lo"}, R(p)
    if mn.startswith(("v_permlane16_swap", "v_permlane32_swap", "v_swap_b")):
        d = R(p[:2])
        return d, set(d)
    if mn.startswith(("v_movrel", "v_swaprel")):
        raise Indirect(mn)
    if re.search(r"_co_|^v_div_scale|^v_mad_[iu]64|^v_mad_co_", mn):
        d = R(p[:2])
        u = R(p[2:])
    elif re.match(r"^v_pk_(fma|mul|add|mov|min|max|minimum|maximum)_[bf]?\w*32$", mn) and any("[" in x for x in p[1:]):
        osel = [
            int(x) for x in (re.search(r"op_sel:\[([\d,]+)\]", ops).group(1).split(",") if "op_sel:[" in ops else [])
        ]
        oshi = [
            int(x)
            for x in (re.search(r"op_sel_hi:\[([\d,]+)\]", ops).group(1).split(",") if "op_sel_hi:[" in ops else [])
        ]
        d = R(p[:1])
        u = set()
        for i, x in enumerate(p[1:]):
            rr = regs(x)
            if len(rr) != 2:
                u |= set(rr)
                continue
            if mn.startswith("v_pk_mov"):
                sel = osel[i] if i < len(osel) else 0
                u.add(rr[sel])
                continue
            lo = osel[i] if i < len(osel) else 0
            hi = oshi[i] if i < len(oshi) else 1
            u.add(rr[lo])
            u.add(rr[hi])
    else:
        d = R(p[:1])
        u = R(p[1:])
    d.discard("exec_lo")
    if re.search(r"fmac|^v_mac|dot2c|dot4c|dot8c|dot2acc|^v_swmmac|^v_pk_fmac", mn):
        u |= d
    if mn.startswith("v_div_fmas") or mn.startswith("v_cndmask_b32_e32"):  # noqa: PIE810
        u.add("vcc_lo")
    if "_dpp" in mn or " row_" in ops or "quad_perm" in ops or "dpp8" in ops:
        full = ("row_mask:0xf" in ops or "row_mask" not in ops) and ("bank_mask:0xf" in ops or "bank_mask" not in ops)
        if not full or (
            "bound_ctrl" not in ops
            and "dpp8" not in ops
            and "fi:1" not in ops
            and "row_" in ops
            and not re.search(r"row_(mirror|half_mirror|share|xmask)", ops)
        ):
            u |= d
    return d, u


def du(mn, ops):
    if mn.startswith("v_dual_"):
        a, b = ops.split("::")
        d1, u1 = vector_du(mn, a)
        b = b.strip()
        mn2, _, o2 = b.partition(" ")
        d2, u2 = vector_du(mn2, o2)
        for m_, o_, u_ in ((mn, a, u1), (mn2, o2, u2)):
            if "cndmask" in m_ and "vcc" not in o_:
                u_.add("vcc_lo")
            if re.search(r"fmac|dot2acc", m_):
                u_ |= R(split_ops(o_)[:1])
        return d1 | d2, u1 | u2
    if mn.startswith("v_"):
        return vector_du(mn, ops)
    p = split_ops(ops)
    if re.match(r"^(global|buffer|flat|scratch|ds|tensor|cluster|image)_", mn):
        if re.search(r"store|async|_lds|prefetch|tensor_|_nop|barrier|wb|inv", mn) and "_rtn" not in mn:
            return set(), R(p)
        if "atomic" in mn and not ("_rtn" in mn or "TH_ATOMIC_RETURN" in ops or " glc" in ops):
            return set(), R(p)
        return R(p[:1]), R(p[1:])
    if not mn.startswith("s_"):
        return set(), R(p)
    if mn.startswith(("s_branch", "s_cbranch")):
        u = set()
        if "scc" in mn:
            u.add("scc")
        if "vcc" in mn:
            u.add("vcc_lo")
        if "exec" in mn:
            u.add("exec_lo")
        return set(), u
    if mn.startswith(("s_setpc", "s_swappc", "s_call", "s_movrel", "s_cbranch_g", "s_set_vgpr_msb")):
        raise Indirect(mn)
    if mn.startswith(NOREG_SOPP) or mn in TERM or mn == "s_sendmsg":
        return set(), R(p)
    if mn.startswith(("s_cmp", "s_bitcmp")):
        d, u = set(), R(p)
    elif mn.startswith("s_setreg"):
        d, u = set(), R(p[1:]) | R([x for x in p[:1] if not x.startswith("hwreg")])
    elif mn.startswith(("s_load", "s_buffer_load", "s_getreg", "s_sendmsg_rtn", "s_get_barrier", "s_getpc", "s_get_")):
        d, u = R(p[:1]), R(p[1:])
    elif mn.startswith(("s_store", "s_buffer_store", "s_prefetch", "s_atc", "s_scratch_store", "s_dcache", "s_atomic")):
        d, u = set(), R(p)
    else:
        d, u = R(p[:1]), R(p[1:])
        if mn.startswith(("s_cmov", "s_cmovk", "s_addk", "s_mulk", "s_bitset", "s_setreg", "s_mov_fed")):
            u |= d
    if SCC_W.search(mn):
        d.add("scc")
    if SCC_R.search(mn):
        u.add("scc")
    if "_saveexec" in mn or "_wrexec" in mn:
        d.add("exec_lo")
        u.add("exec_lo")
    return d, u


def disasm(code):
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as f:
        f.write(wrap_amdgpu_elf(code, "k", "gfx1250"))
        path = f.name
    try:
        r = subprocess.run([OBJDUMP, "-d", "--mcpu=gfx1250", path], capture_output=True, text=True)  # noqa: PLW1510
    finally:
        os.unlink(path)
    insts = {}
    for ln in r.stdout.splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        addr = int(m.group(3), 16)
        nd = len(m.group(4).split())
        tgt = int(m.group(5), 16) if m.group(5) else (0 if "<k>" in ln else None)
        insts[addr] = (m.group(1), m.group(2), 4 * nd, tgt)
    return insts


def descriptor(blob):
    lds, scratch, kas = struct.unpack_from("<IIQ", blob, 0)
    entry = struct.unpack_from("<q", blob, 0x10)[0]
    rsrc3, rsrc1, rsrc2 = struct.unpack_from("<III", blob, 0x2C)
    kcp = struct.unpack_from("<H", blob, 0x38)[0]
    nuser = (rsrc2 >> 1) & 0x1F
    sysx = [b for b in (7, 8, 9, 10) if rsrc2 >> b & 1]
    vgpr_alloc = ((rsrc1 & 0x3F) + 1) * (16 if (kcp & (1 << 10)) else 8)
    return dict(  # noqa: C408
        lds=lds,
        scratch=scratch,
        kernarg=kas,
        entry=entry,
        rsrc1=rsrc1,
        rsrc2=rsrc2,
        rsrc3=rsrc3,
        kcp=kcp,
        nuser=nuser,
        sys_bits=sysx,
        vgpr_alloc=vgpr_alloc,
    )


def sum_mask(table, pcs):
    m = 0
    for p in pcs:
        m |= table[p]
    return m


def analyse(path):
    blob = open(path, "rb").read()  # noqa: SIM115
    D = descriptor(blob)
    insts = disasm(blob[256:])
    res = dict(file=path, nuser=D["nuser"], vgpr_alloc=D["vgpr_alloc"], findings=[], notes=[])  # noqa: C408
    entry = D["entry"] - 256
    if entry not in insts:
        res["notes"].append(f"entry 0x{entry:x} not decoded")
        return res
    init = {f"s{i}" for i in range(D["nuser"] + len(D["sys_bits"]))} | {"v0", "exec_lo", "exec_hi", "exec"}
    succ, defuse, seen, work = {}, {}, set(), [entry]
    while work:
        a = work.pop()
        if a in seen:
            continue
        seen.add(a)
        if a not in insts:
            res["notes"].append(f"control reaches undecoded 0x{a:x}")
            succ[a] = []
            continue
        mn, ops, sz, tgt = insts[a]
        try:
            defuse[a] = du(mn, ops)
        except Indirect as e:
            res["notes"].append(f"0x{a:x}: {e} (incomplete past here)")
            defuse[a] = (set(), set())
            if mn.startswith(("s_setpc", "s_swappc", "s_call")):
                succ[a] = []
                continue
        nxt = a + sz
        if mn == "s_branch":
            s = [tgt]
        elif mn.startswith("s_cbranch"):
            s = [nxt, tgt]
        elif mn in TERM:
            s = []
        else:
            s = [nxt]
        s = [x for x in s if x is not None]
        succ[a] = s
        work += s
    names = set(init)
    for d, u in defuse.values():
        names |= d | u
    names = sorted(r for r in names if not r.startswith("ttmp"))
    idx = {r: i for i, r in enumerate(names)}

    def mask(rs):
        m = 0
        for r in rs:
            i = idx.get(r)
            if i is not None:
                m |= 1 << i
        return m

    DEF = {a: mask(defuse[a][0]) for a in defuse}
    USE = {a: mask(defuse[a][1]) for a in defuse}
    lead = {entry}
    for a, ss in succ.items():
        mn, ops, sz, tgt = insts.get(a, ("", "", 4, None))
        if len(ss) != 1 or ss[0] != a + sz:
            lead.update(ss)
    blocks = {}
    for L in sorted(lead):
        if L not in seen:
            continue
        pcs, a = [], L
        while True:
            pcs.append(a)
            ss = succ.get(a, [])
            if len(ss) != 1 or ss[0] in lead or ss[0] != a + insts[a][2]:
                break
            a = ss[0]
        blocks[L] = pcs
    gen = {L: sum_mask(DEF, pcs) for L, pcs in blocks.items()}
    bsucc = {L: [s for s in succ.get(pcs[-1], []) if s in blocks] for L, pcs in blocks.items()}
    m0 = mask(init)
    full = (1 << len(names)) - 1
    W = {L: full for L in blocks}
    M = {L: 0 for L in blocks}
    W[entry], M[entry] = m0, m0
    wl = [entry]
    it = 0
    while wl:
        L = wl.pop()
        it += 1
        wo, mo = W[L] | gen[L], M[L] | gen[L]
        for s in bsucc[L]:
            nw, nm = W[s] & wo, M[s] | mo
            if s == entry:
                nw, nm = nw & m0, nm  # noqa: PLW0127
            if nw != W[s] or nm != M[s]:
                W[s], M[s] = nw, nm
                wl.append(s)
    seen_f = set()
    for L, pcs in blocks.items():
        w, m = W[L], M[L]
        for pc in pcs:
            bad = USE[pc] & ~w
            if bad:
                for r in names:
                    if bad >> idx[r] & 1 and (r, pc) not in seen_f:
                        seen_f.add((r, pc))
                        mn, ops, _, _ = insts[pc]
                        res["findings"].append(
                            dict(  # noqa: C408
                                reg=r,
                                addr=pc,
                                kind="UNDEF-PATH" if m >> idx[r] & 1 else "UNDEF-ALL",
                                inst=f"{mn} {ops}".strip(),
                            )
                        )
            w |= DEF[pc]
            m |= DEF[pc]
    for pc in seen:
        for r in defuse.get(pc, (set(), set()))[0] | defuse.get(pc, (set(), set()))[1]:
            if r[0] == "v" and r[1:].isdigit() and int(r[1:]) >= D["vgpr_alloc"]:
                res["findings"].append(dict(reg=r, addr=pc, kind="VGPR-OOB", inst=insts[pc][0]))  # noqa: C408
    res["nblocks"] = len(blocks)
    res["iters"] = it
    res["ninsts"] = len(seen)
    res["findings"].sort(key=lambda f: (f["addr"], f["reg"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--max-per-kernel", type=int, default=12)
    ap.add_argument("--mem-gb", type=float, default=4)
    ap.add_argument("--fail-undef-all", action="store_true", help="Exit non-zero if any kernel has UNDEF-ALL findings")
    ap.add_argument("--quiet", action="store_true", help="Print only UNDEF-ALL findings and summary line")
    a = ap.parse_args()
    lim = int(a.mem_gb * 2**30)
    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    files = []
    for p in a.paths:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".bin"))
        else:
            files.append(p)
    nflag = nall = npath = 0
    out = []
    for f in files:
        r = analyse(f)
        fl = [x for x in r["findings"]]
        hasall = any(x["kind"] == "UNDEF-ALL" for x in fl)
        nflag += bool(fl)
        nall += hasall
        npath += sum(1 for x in fl if x["kind"] == "UNDEF-PATH")
        if not a.quiet or hasall:
            print(
                f"{'ALL ' if hasall else ('PATH' if fl else 'ok  ')} {os.path.basename(f)} "
                f"blocks={r.get('nblocks')} insts={r.get('ninsts')} iters={r.get('iters')} findings={len(fl)}"
            )
            for n in r["notes"]:
                print(f"     note: {n}")
            for x in sorted(fl, key=lambda x: (x["kind"] != "UNDEF-ALL", x["addr"]))[: a.max_per_kernel]:
                print(f"     {x['kind']:10s} {x['reg']:8s} @0x{x['addr']:x}  {x['inst']}")
        out.append(r)
    print(f"# {len(files)} kernels: {nflag} with findings ({nall} with UNDEF-ALL, {npath} UNDEF-PATH info)")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)  # noqa: SIM115
    if a.fail_undef_all and nall > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
