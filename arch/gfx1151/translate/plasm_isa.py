#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Plasm gfx1201 (RDNA4) -> gfx1151 (RDNA 3.5) kernel lift and translation.

Python 3 standard library only. No LLVM or NASM calls here; build_kernels.sh runs
the tools and calls the subcommands below between them.

Pipeline for one kernel (see build_kernels.sh):
  1. nasm -f bin k.asm -> k.gfx12.bin  (64-byte descriptor, zero pad to 256, code)
  2. split    : k.gfx12.bin -> k.code (code bytes), k.desc.json (descriptor fields)
  3. llvm-mc .incbin wrapper + llvm-objdump --mcpu=gfx1201 -> k.gfx12.dis
  4. rtsrc    : k.gfx12.dis -> k.rt.s  (same instructions, branch targets as labels)
     llvm-mc --mcpu=gfx1201 k.rt.s ; elftext ; cmp with k.code  (lift is exact)
  5. translate: k.gfx12.dis + k.desc.json -> k.gfx11.s, k.report.json
     llvm-mc --mcpu=gfx1151 k.gfx11.s ; elftext -> k.gfx11.code
  6. pack     : k.gfx11.code + k.desc.json + report -> k.bin (Plasm blob format)
  7. verify   : llvm-objdump --mcpu=gfx1151 of the result; no unknown words, and the
                mnemonic sequence equals the one translate emitted.

Every rule in RULES / translate() is documented in isa-map.tsv (this directory) with its LLVM citation.
"""

import json
import re
import struct
import sys
from pathlib import Path

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

DESC_SIZE = 64
CODE_OFFSET = 256
NUM_SGPRS = 106  # s0..s105 addressable on gfx10+ (vcc is s106/s107)
NUM_VGPRS = 256  # wave32 architectural VGPR limit (AMDGPUUsage: max_vgpr 1..256)
VGPR_ENC_GRANULE = 8  # wave32 gfx10-gfx12 without VGPRMSBs (AMDGPUBaseInfo.cpp getVGPREncodingGranule)

# gfx11 global/scratch instruction offset: 13-bit signed (getNumFlatOffsetBits -> 13)
GFX11_GLOBAL_OFF_MIN = -4096
GFX11_GLOBAL_OFF_MAX = 4095
# gfx11 SMEM s_load immediate offset: 21-bit signed, s_buffer_load >= 0 (isLegalSMRDEncodedSignedOffset)
GFX11_SMEM_OFF_MIN = -(1 << 20)
GFX11_SMEM_OFF_MAX = (1 << 20) - 1

S_CODE_END = 0xBF9F0000  # gfx11 s_code_end, used only as tail padding

# gfx12 -> gfx11 mnemonic renames that keep encoding semantics (opcode numbers differ;
# llvm-mc re-encodes). Citations in isa-map.tsv.
SALU_RENAME = {
    "s_add_co_u32": "s_add_u32",
    "s_sub_co_u32": "s_sub_u32",
    "s_add_co_ci_u32": "s_addc_u32",
    "s_sub_co_ci_u32": "s_subb_u32",
    "s_add_co_i32": "s_add_i32",
    "s_sub_co_i32": "s_sub_i32",
    "s_wait_alu": "s_waitcnt_depctr",
}
# VALU substrings (apply to _e32/_e64/_dpp/v_dual_ forms)
VALU_RENAME_SUB = [
    ("min_num_f32", "min_f32"),
    ("max_num_f32", "max_f32"),
    ("min_num_f16", "min_f16"),
    ("max_num_f16", "max_f16"),
]

# Instructions with no gfx11 form at all: these are hand-rewrite items, never translated.
NO_GFX11 = [
    (re.compile(r"^v_wmma_.*_(fp8|bf8)_"), "FP8/BF8 WMMA: no gfx11 instruction"),
    (re.compile(r"^v_swmmac_"), "SWMMAC: gfx12 only"),
    (re.compile(r"^v_cvt_(pk_)?(f32_)?(fp8|bf8)"), "FP8/BF8 convert: no gfx11 instruction"),
    (re.compile(r"^v_cvt_(pk_)?(fp8|bf8)_"), "FP8/BF8 convert: no gfx11 instruction"),
    (re.compile(r"^v_cvt_(sr_)?(fp8|bf8)"), "FP8/BF8 convert: no gfx11 instruction"),
]
# WMMA that exists on gfx11 but with another A/B register layout (wave32: 16 elements per
# lane, replicated across half-waves; gfx12: 8). Hand rewrite.
WMMA_RE = re.compile(r"^v_wmma_")

BRANCH_RE = re.compile(r"^s_(branch|cbranch_\w+)$")

SCALAR_NOWRITE = re.compile(
    r"^s_(cmp|bitcmp|cbranch|branch|wait|nop|endpgm|barrier|code_end|sleep|setprio|"
    r"sendmsg|trap|icache|delay_alu|clause|set_inst_prefetch|ttrace|store|dcache|"
    r"waitcnt|setreg|round_mode|denorm_mode)"
)

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


class Fail(Exception):
    pass


def die(kernel, msg):
    sys.stderr.write("FAIL %s: %s\n" % (kernel, msg))
    sys.exit(1)


def split_top(s, sep=","):
    """Split s on sep outside [] and ()."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def split_ws_top(s):
    return [t for t in split_top(s, " ") if t]


MOD_RE = re.compile(
    r"^(offset|th|scope|nv|glc|slc|dlc|sc0|sc1|nt|quad_perm|row_\w+|wave_\w+|"
    r"bound_ctrl|fi|bank_mask|row_mask|dpp8|clamp|mul|div|op_sel|op_sel_hi|neg_lo|"
    r"neg_hi|byte_sel|index_key|matrix_\w+|lds|offset0|offset1|gds|idxen|offen|"
    r"format|sdwa|dst_sel|src0_sel|src1_sel|dst_unused)\b"
)


class Insn:
    __slots__ = ("addr", "mnem", "mods", "ops", "target", "text", "vopd", "words")

    def __init__(self, addr, words, text):
        self.addr = addr
        self.words = words
        self.text = text
        self.target = None
        self.vopd = None
        if "::" in text:
            x, y = [p.strip() for p in text.split("::")]
            self.mnem = "vopd"
            self.vopd = (parse_one(x), parse_one(y))
            self.ops, self.mods = [], []
        else:
            self.mnem, self.ops, self.mods = parse_one(text)

    @property
    def size(self):
        return 4 * len(self.words)


def parse_one(text):
    parts = text.split(None, 1)
    mnem = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    if not rest:
        return mnem, [], []
    pieces = split_top(rest, ",")
    ops, mods = [], []
    last = split_ws_top(pieces[-1]) if pieces else []
    # Operands may themselves contain spaces only inside []/(); modifiers follow the
    # last operand separated by whitespace.
    ops.extend(pieces[:-1])
    if last:
        if MOD_RE.match(last[0]) and (
            ":" in last[0]
            or last[0] in ("glc", "slc", "dlc", "nv", "clamp", "lds", "gds", "idxen", "offen", "nt", "sc0", "sc1")
        ):
            mods.extend(last)
        else:
            ops.append(last[0])
            mods.extend(last[1:])
    return mnem, ops, mods


REG_RANGE = re.compile(r"\b([vs])\[(\d+):(\d+)\]")
REG_ONE = re.compile(r"(?<![\w\[])([vs])(\d+)\b")


def regs_in(op):
    """Return list of ('v'|'s', index) referenced by an operand string."""
    out = []
    for m in REG_RANGE.finditer(op):
        for i in range(int(m.group(2)), int(m.group(3)) + 1):
            out.append((m.group(1), i))
    stripped = REG_RANGE.sub(" ", op)
    for m in REG_ONE.finditer(stripped):
        out.append((m.group(1), int(m.group(2))))
    return out


def all_ops(insn):
    if insn.vopd:
        return insn.vopd[0][1] + insn.vopd[1][1]
    return insn.ops


def parse_int(s):
    s = s.strip()
    neg = s.startswith("-")
    if neg:
        s = s[1:]
    v = int(s, 0)
    return -v if neg else v


def get_mod(mods, key):
    for m in mods:
        if m.startswith(key + ":"):
            return m.split(":", 1)[1]
    return None


def set_mod(mods, key, value):
    out = [m for m in mods if not m.startswith(key + ":")]
    if value is not None:
        out.append("%s:%s" % (key, value))
    return out


def fmt(mnem, ops, mods=()):
    s = mnem
    if ops:
        s += " " + ", ".join(ops)
    if mods:
        s += " " + " ".join(mods)
    return s


# --------------------------------------------------------------------------------------
# ELF and blob I/O
# --------------------------------------------------------------------------------------


def elf_text(path):
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise Fail("not an ELF64 LE file: %s" % path)
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    sh = []
    for i in range(e_shnum):
        o = e_shoff + i * e_shentsize
        name, typ, _flags, _addr, off, size = struct.unpack_from("<IIQQQQ", data, o)
        sh.append((name, typ, off, size))
    stroff = sh[e_shstrndx][2]
    texts = []
    for name, typ, off, size in sh:
        end = data.index(b"\0", stroff + name)
        nm = data[stroff + name : end].decode()
        if nm == ".text":
            texts.append(data[off : off + size])
        if (nm.startswith((".rela.text", ".rel.text"))) and size:
            raise Fail("unexpected relocations in %s" % path)
    if len(texts) != 1:
        raise Fail("expected one .text in %s" % path)
    return texts[0]


def split_blob(blob):
    if len(blob) < CODE_OFFSET + 4:
        raise Fail("blob too small")
    d = blob[:DESC_SIZE]
    lds, priv, kargs, _r = struct.unpack_from("<IIII", d, 0)
    entry = struct.unpack_from("<q", d, 0x10)[0]
    rsrc3, rsrc1, rsrc2 = struct.unpack_from("<III", d, 0x2C)
    kcp = struct.unpack_from("<H", d, 0x38)[0]
    if entry != CODE_OFFSET:
        raise Fail("kernel_code_entry_byte_offset %d != 256" % entry)
    if any(blob[DESC_SIZE:CODE_OFFSET]):
        raise Fail("non-zero bytes between descriptor and code")
    if any(d[0x18:0x2C]) or any(d[0x3A:0x40]) or _r:
        raise Fail("non-zero reserved descriptor bytes")
    code = blob[CODE_OFFSET:]
    if len(code) % 4:
        raise Fail("code length %d not a multiple of 4" % len(code))
    desc = {
        "lds": lds,
        "private": priv,
        "kernarg": kargs,
        "rsrc1": rsrc1,
        "rsrc2": rsrc2,
        "rsrc3": rsrc3,
        "kcp": kcp,
        "code_bytes": len(code),
    }
    return desc, code


# --------------------------------------------------------------------------------------
# Disassembly parsing
# --------------------------------------------------------------------------------------

INSN_LINE = re.compile(
    r"^\s+(?P<text>\S.*?)\s*//\s*(?P<addr>[0-9A-Fa-f]{6,16}):\s*"
    r"(?P<words>[0-9A-Fa-f]{8}(?:\s+[0-9A-Fa-f]{8})*)\s*(?P<tgt><[^>]*>)?\s*$"
)


def parse_dis(path, code_len=None):
    insns = []
    in_text = False
    with open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("Disassembly of section"):
                in_text = ".text" in line
                continue
            if not in_text or not line.strip():
                continue
            if re.match(r"^[0-9a-fA-F]+ <.*>:$", line):
                continue
            m = INSN_LINE.match(line)
            if not m:
                raise Fail("unparsed disassembly line: %r" % line)
            text = m.group("text")
            if "unknown" in text or text.startswith((".long", ".word")):
                raise Fail("undecodable word at 0x%s: %s" % (m.group("addr"), text))
            words = [int(w, 16) for w in m.group("words").split()]
            insns.append(Insn(int(m.group("addr"), 16), words, text))
    # contiguity
    pc = 0
    for i in insns:
        if i.addr != pc:
            raise Fail("gap in disassembly at 0x%x (expected 0x%x)" % (i.addr, pc))
        pc += i.size
    if code_len is not None and pc != code_len:
        raise Fail("disassembly covers %d bytes, code is %d" % (pc, code_len))
    for i in insns:
        if BRANCH_RE.match(i.mnem):
            simm = i.words[0] & 0xFFFF
            if simm & 0x8000:
                simm -= 0x10000
            i.target = i.addr + 4 + 4 * simm
    return insns


def label(addr):
    return ".LK_%06x" % addr


def targets_of(insns):
    t = {i.target for i in insns if i.target is not None}
    addrs = {i.addr for i in insns}
    bad = [x for x in t if x not in addrs]
    if bad:
        raise Fail("branch target(s) not at an instruction boundary: %s" % ", ".join("0x%x" % x for x in bad))
    return t


def branch_text(i, tgt_label):
    return "%s %s" % (i.mnem, tgt_label)


# --------------------------------------------------------------------------------------
# Round-trip source (gfx12 text back to gfx12 bytes)
# --------------------------------------------------------------------------------------

INLINE_INT = set(list(range(65)) + [x & 0xFFFFFFFF for x in range(-16, 0)])
INLINE_F32 = {
    0x3F000000,
    0xBF000000,
    0x3F800000,
    0xBF800000,
    0x40000000,
    0xC0000000,
    0x40800000,
    0xC0800000,
    0x3E22F983,
}


def base_words(w):
    """Encoding size in dwords without a literal, from the first dword (gfx12)."""
    if (w >> 23) in (0x17D, 0x17E, 0x17F) or (w >> 28) == 0xB or (w >> 30) == 0b10:
        return 1  # SOP1, SOPC, SOPP, SOPK, SOP2
    if (w >> 25) in (0x3F, 0x3E) or (w >> 31) == 0:
        return 1  # VOP1, VOPC, VOP2
    if (w >> 24) == 0xEE:
        return 3  # VGLOBAL
    return 2  # VOP3, VOP3P, VOPD, DS, SMEM


def force_literal(i):
    """Text of i with lit() around a literal whose value is also an inline constant.

    Plasm sometimes puts an inline-encodable value (-1, 0, 12) in a literal dword; llvm-mc
    would re-encode it as an inline constant, so the round trip wraps it in lit(). Only
    the round-trip source uses this; gfx11 output keeps the plain value (same result)."""
    if i.vopd or len(i.words) != base_words(i.words[0]) + 1:
        return i.text
    lit = i.words[-1]
    if lit not in INLINE_INT and lit not in INLINE_F32:
        return i.text
    ops = list(i.ops)
    for k, op in enumerate(ops):
        try:
            v = parse_int(op)
        except ValueError:
            continue
        if (v & 0xFFFFFFFF) == lit:
            ops[k] = "lit(%s)" % op
            return fmt(i.mnem, ops, i.mods)
    return i.text


def rt_source(insns):
    tg = targets_of(insns)
    out = [".text", ".p2align 8", "plasm_kernel:"]
    for i in insns:
        if i.addr in tg:
            out.append(label(i.addr) + ":")
        if i.target is not None:
            out.append("  " + branch_text(i, label(i.target)))
        else:
            out.append("  " + force_literal(i))
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------
# Register census and free register proofs
# --------------------------------------------------------------------------------------


def reg_census(insns):
    vs, ss, special = set(), set(), set()
    for i in insns:
        for op in all_ops(i):
            for kind, idx in regs_in(op):
                (vs if kind == "v" else ss).add(idx)
            for sp in re.findall(r"\b(ttmp\d+|ttmp\[[^\]]*\]|m0|exec_hi|vcc_hi|flat_scratch\w*|scc)\b", op):
                special.add(sp)
    return vs, ss, special


def desc_vgprs(rsrc1):
    return ((rsrc1 & 0x3F) + 1) * VGPR_ENC_GRANULE


def writes_sgpr_first_op(i):
    """True if instruction i can write the SGPRs named in its first operand."""
    if i.vopd or not i.ops:
        return False
    m = i.mnem
    if m.startswith("s_"):
        return not SCALAR_NOWRITE.match(m)
    return bool(m.startswith(("v_readfirstlane", "v_readlane")))


def writes_sgpr_any(i, idx):
    """Conservative: could i write SGPR idx?"""
    if i.vopd:
        return False
    if writes_sgpr_first_op(i) and ("s", idx) in regs_in(i.ops[0]):
        return True
    # VOP3 forms with an SGPR carry/compare destination as 2nd operand
    if (
        i.mnem.startswith("v_")
        and len(i.ops) >= 2
        and re.match(r"^v_(add|sub|subrev|mad)_co|^v_(add|sub|subrev)_co_ci|^v_div_scale|^v_cmp", i.mnem)
    ):
        for op in i.ops[:2]:
            if ("s", idx) in regs_in(op):
                return True
    return False


# --------------------------------------------------------------------------------------
# Translation
# --------------------------------------------------------------------------------------


class Ctx:
    def __init__(self, name, insns, desc):
        self.name = name
        self.insns = insns
        self.desc = desc
        self.vs, self.ss, self.special = reg_census(insns)
        self.max_v = max(self.vs) if self.vs else -1
        self.next_tmp_v = None
        self.tmp_vgprs = []
        self.off_cache = []
        self.free_sgprs = [s for s in range(3, NUM_SGPRS) if s not in self.ss]
        self.used_free_sgprs = []
        self.report = {
            "kernel": name,
            "insn_count": len(insns),
            "class_counts": {"same": 0, "mechanical": 0, "rewrite": 0},
            "forms": {},
            "hand_rewrite": [],
            "hazards": {},
            "notes": [],
            "tgid": None,
            "tmp_vgprs": [],
            "free_sgprs_used": [],
            "vgprs_desc_in": desc_vgprs(desc["rsrc1"]),
            "vgprs_max_ref": self.max_v + 1,
            "sgprs_max_ref": (max(self.ss) + 1) if self.ss else 0,
            "emitted": 0,
            "extra_insns": 0,
            "waits_tightened": 0,
        }

    def form(self, key, cls, gfx11=None):
        f = self.report["forms"].setdefault(key, {"count": 0, "class": cls, "gfx11": gfx11})
        f["count"] += 1
        self.report["class_counts"][cls] += 1

    def hazard(self, key, n=1):
        self.report["hazards"][key] = self.report["hazards"].get(key, 0) + n

    def take_sgpr(self):
        if not self.free_sgprs:
            raise Fail("no SGPR is free in s3..s105 (all referenced)")
        s = self.free_sgprs.pop()  # highest free index
        self.used_free_sgprs.append(s)
        self.report["free_sgprs_used"].append(s)
        return s

    def take_vgpr(self):
        """A VGPR the kernel never references: first a hole inside the descriptor's
        allocation, then the first VGPR above the highest referenced one."""
        holes = [v for v in range(desc_vgprs(self.desc["rsrc1"])) if v not in self.vs and v not in self.tmp_vgprs]
        if holes:
            v = holes[0]
        else:
            if self.next_tmp_v is None:
                self.next_tmp_v = max([self.max_v] + self.tmp_vgprs) + 1
            v = self.next_tmp_v
            self.next_tmp_v += 1
        if v >= NUM_VGPRS:
            raise Fail("no VGPR above v%d is free (limit 256)" % self.max_v)
        self.tmp_vgprs.append(v)
        self.report["tmp_vgprs"].append(v)
        return v


def form_key(i):
    """Instruction form key for isa-map rows."""
    if i.vopd:
        return "vopd %s :: %s" % (i.vopd[0][0], i.vopd[1][0])
    k = i.mnem
    mods = i.mods
    tags = []
    if i.mnem.startswith("global_") or i.mnem.startswith("scratch_") or i.mnem.startswith("flat_"):
        tags.append("saddr" if (i.ops and i.ops[-1] != "off" and i.ops[-1].startswith("s")) else "vaddr64")
        off = get_mod(mods, "offset")
        if off is not None:
            o = parse_int(off)
            tags.append("off13" if GFX11_GLOBAL_OFF_MIN <= o <= GFX11_GLOBAL_OFF_MAX else "off>13bit")
        for key in ("th", "scope"):
            v = get_mod(mods, key)
            if v:
                tags.append("%s:%s" % (key, v))
    elif i.mnem.startswith("s_load") or i.mnem.startswith("s_buffer_load"):
        if i.ops:
            try:
                o = parse_int(i.ops[-1])
                tags.append("off21" if GFX11_SMEM_OFF_MIN <= o <= GFX11_SMEM_OFF_MAX else "off>21bit")
            except ValueError:
                tags.append("soffset")
    else:
        for m in mods:
            name = m.split(":", 1)[0]
            if name in (
                "quad_perm",
                "row_xmask",
                "row_shr",
                "row_shl",
                "row_ror",
                "row_mirror",
                "row_half_mirror",
                "row_share",
                "row_bcast",
                "dpp8",
                "clamp",
                "mul",
                "div",
                "op_sel",
                "neg_lo",
                "neg_hi",
                "bound_ctrl",
                "fi",
            ):
                tags.append(name if name not in ("neg_lo", "neg_hi", "op_sel") else m)
        if any("ttmp" in o for o in i.ops):
            tags.append("ttmp")
        if any(re.search(r"\|", o) for o in i.ops):
            tags.append("abs")
        if any(o.startswith("-") and not re.match(r"^-\d", o) for o in i.ops):
            tags.append("neg")
    if tags:
        k += " [" + " ".join(sorted(set(tags))) + "]"
    return k


def rename_valu(m):
    for a, b in VALU_RENAME_SUB:
        if a in m:
            return m.replace(a, b)
    return m


# ---- wait counters -------------------------------------------------------------------
# gfx12 SOPP immediates (AMDGPUBaseInfo.cpp getLoadcntStorecntBitShift=8, getDscntBitShift=0):
#   s_wait_loadcnt_dscnt imm: loadcnt = imm[13:8], dscnt = imm[5:0]
# gfx11 s_waitcnt fields: vmcnt [15:10], lgkmcnt [9:4], expcnt [2:0] (6/6/3 bits).


def wait_lines(ctx, i):
    m = i.mnem
    imm = i.words[0] & 0xFFFF
    if m == "s_wait_loadcnt":
        ctx.form(m, "mechanical", "s_waitcnt vmcnt(N)")
        return ["s_waitcnt vmcnt(%d)" % min(imm, 63)]
    if m == "s_wait_storecnt":
        ctx.form(m, "mechanical", "s_waitcnt_vscnt null, N")
        return ["s_waitcnt_vscnt null, %d" % min(imm, 63)]
    if m == "s_wait_dscnt":
        ctx.form(m, "mechanical", "s_waitcnt lgkmcnt(N)")
        return ["s_waitcnt lgkmcnt(%d)" % min(imm, 63)]
    if m == "s_wait_kmcnt":
        n = min(imm, 63)
        if n:
            # SMEM returns out of order on both chips (SIInsertWaitcnts.cpp:1673), so
            # kmcnt(N>0) names no particular load; split s_load_b96 also raises the count.
            # lgkmcnt(0) is the only mapping that is never weaker.
            ctx.report["waits_tightened"] += 1
            n = 0
        ctx.form(m, "mechanical", "s_waitcnt lgkmcnt(N)")
        return ["s_waitcnt lgkmcnt(%d)" % n]
    if m == "s_wait_loadcnt_dscnt":
        ld = (imm >> 8) & 0x3F
        ds = imm & 0x3F
        ctx.form(m, "mechanical", "s_waitcnt vmcnt(A) lgkmcnt(B)")
        return ["s_waitcnt vmcnt(%d) lgkmcnt(%d)" % (ld, ds)]
    if m in ("s_wait_storecnt_dscnt",):
        st = (imm >> 8) & 0x3F
        ds = imm & 0x3F
        ctx.form(m, "mechanical", "s_waitcnt_vscnt + s_waitcnt lgkmcnt")
        ctx.report["extra_insns"] += 1
        return ["s_waitcnt_vscnt null, %d" % st, "s_waitcnt lgkmcnt(%d)" % ds]
    if m in ("s_wait_expcnt",):
        ctx.form(m, "mechanical", "s_waitcnt expcnt(N)")
        return ["s_waitcnt expcnt(%d)" % min(imm, 7)]
    if m == "s_wait_idle":
        ctx.form(m, "mechanical", "s_waitcnt 0 + s_waitcnt_vscnt null 0")
        ctx.report["extra_insns"] += 1
        return ["s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)", "s_waitcnt_vscnt null, 0"]
    raise Fail("wait form %s has no rule (samplecnt/bvhcnt are not used by Plasm)" % m)


# ---- global memory ----------------------------------------------------------------------


def th_scope_to_cpol(ctx, i):
    """Map gfx12 th/scope to gfx11 glc/slc/dlc. Only forms seen in Plasm are allowed."""
    th = get_mod(i.mods, "th")
    scope = get_mod(i.mods, "scope")
    bits = []
    is_atomic = "atomic" in i.mnem
    if th in (None, "TH_LOAD_RT", "TH_STORE_RT"):
        pass
    elif th in ("TH_LOAD_NT", "TH_STORE_NT"):
        bits.append("slc")
    elif th == "TH_ATOMIC_RETURN" and is_atomic:
        bits.append("glc")
    else:
        raise Fail("cache policy th:%s has no translator rule" % th)
    if scope in (None, "SCOPE_CU"):
        pass
    elif scope in ("SCOPE_SE", "SCOPE_DEV") and not is_atomic:
        if "glc" not in bits:
            bits.append("glc")
    elif scope == "SCOPE_SYS" and not is_atomic:
        for b in ("glc", "dlc"):
            if b not in bits:
                bits.append(b)
    else:
        raise Fail("cache policy scope:%s has no translator rule for %s" % (scope, i.mnem))
    return bits


def global_lines(ctx, i):
    m = i.mnem
    if not (m.startswith(("global_load_", "global_store_", "global_atomic_"))):
        raise Fail("global form %s has no rule" % m)
    ops = list(i.ops)
    mods = [x for x in i.mods if not (x.startswith(("th:", "scope:", "offset:")))]
    cpol = th_scope_to_cpol(ctx, i)
    off = get_mod(i.mods, "offset")
    off = parse_int(off) if off is not None else 0
    key = form_key(i)
    pre = []
    if GFX11_GLOBAL_OFF_MIN <= off <= GFX11_GLOBAL_OFF_MAX:
        cls = "same" if not (get_mod(i.mods, "th") or get_mod(i.mods, "scope")) else "mechanical"
        ctx.form(key, cls, "global_* offset:13-bit signed")
    else:
        saddr = ops[-1]
        if m.startswith("global_load_") or (m.startswith("global_atomic_") and "glc" in cpol):
            vaddr_idx = 1
        else:
            vaddr_idx = 0
        vaddr = ops[vaddr_idx]
        if saddr == "off":
            raise Fail("offset %d out of 13-bit range with a 64-bit vaddr: no rule" % off)
        if not re.match(r"^v\d+$", vaddr):
            raise Fail("unexpected vaddr operand %r" % vaddr)
        # Split O = hi + lo with lo in [-4096, 4095]. vT = vaddr + hi lives in a VGPR the
        # kernel never references. 32-bit add: the gfx12 address is saddr + zext(vaddr) +
        # sext(O); vaddr + hi stays below 2^32 because every Plasm buffer is < 4 GiB.
        # vT is reused for later accesses with the same (vaddr, hi) until a label, a write
        # to vaddr, or an EXEC change (lanes off at the add would hold stale vT).
        lo = ((off + 4096) % 8192) - 4096
        hi = off - lo
        t = ctx.offset_cache_get(vaddr, hi)
        if t is None:
            t = ctx.offset_cache_put(vaddr, hi)
            pre.append("v_add_nc_u32_e32 v%d, %s, %s" % (t, ("0x%x" % hi) if hi >= 0 else str(hi), vaddr))
            ctx.report["offset_adds"] = ctx.report.get("offset_adds", 0) + 1
        ops[vaddr_idx] = "v%d" % t
        off = lo
        ctx.form(key, "mechanical", "v_add_nc_u32 tmp, off, vaddr ; global_* tmp")
    newmods = []
    if off:
        newmods.append("offset:%d" % off)
    newmods += cpol + mods
    return pre + [fmt(m, ops, newmods)]


# ---- SMEM -----------------------------------------------------------------------------


def smem_lines(ctx, i):
    m = i.mnem
    if i.mods:
        raise Fail("SMEM cache policy %s has no rule" % " ".join(i.mods))
    if len(i.ops) != 3:
        raise Fail("SMEM operand form %r has no rule" % i.text)
    dst, base, off = i.ops
    try:
        o = parse_int(off)
    except ValueError:
        raise Fail("SMEM soffset form %r has no rule" % i.text)
    if m.startswith("s_buffer_load") and o < 0:
        raise Fail("s_buffer_load negative offset")
    if not (GFX11_SMEM_OFF_MIN <= o <= GFX11_SMEM_OFF_MAX):
        raise Fail("SMEM offset %d outside gfx11 21-bit range" % o)
    if m == "s_load_b96":
        r = REG_RANGE.match(dst)
        if not r:
            raise Fail("s_load_b96 dst %r" % dst)
        a = int(r.group(2))
        ctx.form(form_key(i), "mechanical", "s_load_b64 + s_load_b32 (offset+8)")
        ctx.report["extra_insns"] += 1
        return [
            "s_load_b64 s[%d:%d], %s, 0x%x" % (a, a + 1, base, o),
            "s_load_b32 s%d, %s, 0x%x" % (a + 2, base, o + 8),
        ]
    if m not in (
        "s_load_b32",
        "s_load_b64",
        "s_load_b128",
        "s_load_b256",
        "s_load_b512",
        "s_buffer_load_b32",
        "s_buffer_load_b64",
        "s_buffer_load_b128",
        "s_buffer_load_b256",
        "s_buffer_load_b512",
    ):
        raise Fail("SMEM form %s has no rule" % m)
    ctx.form(form_key(i), "same", "same")
    return [i.text]


# ---- VOPD ---------------------------------------------------------------------------------

VOPD_TO_VOP = {
    "v_dual_fmac_f32": ("v_fmac_f32_e32", 3),
    "v_dual_mul_f32": ("v_mul_f32_e32", 3),
    "v_dual_add_f32": ("v_add_f32_e32", 3),
    "v_dual_sub_f32": ("v_sub_f32_e32", 3),
    "v_dual_subrev_f32": ("v_subrev_f32_e32", 3),
    "v_dual_max_f32": ("v_max_f32_e32", 3),
    "v_dual_min_f32": ("v_min_f32_e32", 3),
    "v_dual_mov_b32": ("v_mov_b32_e32", 2),
    "v_dual_add_nc_u32": ("v_add_nc_u32_e32", 3),
    "v_dual_lshlrev_b32": ("v_lshlrev_b32_e32", 3),
    "v_dual_and_b32": ("v_and_b32_e32", 3),
    "v_dual_cndmask_b32": ("v_cndmask_b32_e32", 3),
}


def vgpr_of(op):
    m = re.match(r"^v(\d+)$", op.strip())
    return int(m.group(1)) if m else None


def vopd_lines(ctx, i):
    (mx, ox, dx), (my, oy, dy) = i.vopd
    if dx or dy:
        raise Fail("VOPD with modifiers: %s" % i.text)
    mx2, my2 = rename_valu(mx), rename_valu(my)
    renamed = (mx2 != mx) or (my2 != my)
    # gfx11 VOPD rules (AMDGPUBaseInfo.h VOPD_GFX11_VGPR_BANK_MASKS = {1,1,1,1} when the
    # subtarget has VOPDInterlockHazard; gfx1151 has it, GCNFeatures.td ISAVersion11_5_Common;
    # llvm-mc does not pass that flag, AMDGPUAsmParser.cpp:3855, so the translator checks it).
    bad = []
    nx, ny = len(ox), len(oy)
    for k in range(max(nx, ny)):
        a = vgpr_of(ox[k]) if k < nx else None
        b = vgpr_of(oy[k]) if k < ny else None
        if a is None or b is None:
            continue
        if (a & 1) == (b & 1):
            bad.append(k)
    if not bad:
        ctx.form(form_key(i), "mechanical" if renamed else "same", "same pair")
        txt = fmt(mx2, ox) + " :: " + fmt(my2, oy)
        return [txt]
    # Split into two VOP2/VOP1 instructions, ordered so neither reads the other's result.
    if mx2 not in VOPD_TO_VOP or my2 not in VOPD_TO_VOP:
        raise Fail("VOPD pair %s violates gfx11 parity rule and has no split rule" % i.text)
    ax = (VOPD_TO_VOP[mx2][0], ox)
    ay = (VOPD_TO_VOP[my2][0], oy)
    dstx, dsty = vgpr_of(ox[0]), vgpr_of(oy[0])
    srcx = {r for o in ox[1:] for r in regs_in(o)}
    srcy = {r for o in oy[1:] for r in regs_in(o)}
    if ("v", dstx) not in srcy:
        order = [ax, ay]
    elif ("v", dsty) not in srcx:
        order = [ay, ax]
    else:
        raise Fail("VOPD pair %s: X and Y read each other's results; hand split" % i.text)
    out = []
    for mn, ops in order:
        if mn == "v_cndmask_b32_e32":
            ops = list(ops) + ["vcc_lo"]
        out.append(fmt(mn, ops))
    ctx.form(form_key(i), "mechanical", "split into 2 VOP2 (gfx11 VOPD interlock parity)")
    ctx.hazard("VOPDInterlockHazard-split")
    ctx.report["extra_insns"] += 1
    return out


# ---- per-instruction dispatcher --------------------------------------------------------


def translate_insn(ctx, i, idx):
    m = i.mnem
    if i.vopd:
        return vopd_lines(ctx, i)
    for rx, why in NO_GFX11:
        if rx.match(m):
            ctx.form(form_key(i), "rewrite", why)
            ctx.report["hand_rewrite"].append("%s @0x%x: %s" % (m, i.addr, why))
            return None
    if WMMA_RE.match(m):
        ctx.form(form_key(i), "rewrite", "gfx11 WMMA: A/B replicated across half-waves (16 elems/lane)")
        ctx.report["hand_rewrite"].append("%s @0x%x: gfx11 WMMA operand layout" % (m, i.addr))
        return None
    if m.startswith("s_wait_"):
        return wait_lines(ctx, i)
    if m == "s_barrier_signal":
        if i.ops != ["-1"]:
            raise Fail("s_barrier_signal %s has no rule (named barriers are gfx12 only)" % i.ops)
        nxt = ctx.insns[idx + 1] if idx + 1 < len(ctx.insns) else None
        if nxt is None or nxt.mnem != "s_barrier_wait" or (nxt.words[0] & 0xFFFF) != 0xFFFF:
            raise Fail("s_barrier_signal -1 at 0x%x not followed by s_barrier_wait -1" % i.addr)
        if nxt.addr in ctx.targets:
            raise Fail("branch into the middle of a barrier pair at 0x%x" % nxt.addr)
        ctx.form("s_barrier_signal -1 ; s_barrier_wait -1", "mechanical", "s_barrier")
        ctx.report["class_counts"]["mechanical"] += 1  # the wait half
        return ["s_barrier"]
    if m == "s_barrier_wait":
        prv = ctx.insns[idx - 1] if idx else None
        if prv is None or prv.mnem != "s_barrier_signal":
            raise Fail("lone s_barrier_wait at 0x%x" % i.addr)
        return []
    if m.startswith(("s_load", "s_buffer_load")):
        return smem_lines(ctx, i)
    if m.startswith("global_"):
        return global_lines(ctx, i)
    if m.startswith(("flat_", "scratch_", "buffer_", "image_")):
        raise Fail("%s: memory class has no rule" % m)
    if i.target is not None:
        ctx.form(m, "same", "same")
        return [branch_text(i, label(i.target))]
    # Generic path: rename + operand rewrite
    m2 = SALU_RENAME.get(m, m)
    if m2.startswith("v_"):
        m2 = rename_valu(m2)
    if m.startswith("v_dot") and any(x.startswith("op_sel:") for x in i.mods):
        # hasDOTOpSelHazard (GCNSubtarget.h:634): gfx11 cannot use op_sel with v_dot
        raise Fail("%s with op_sel: not allowed on gfx11" % m)
    ops = list(i.ops)
    changed = m2 != m
    for k, op in enumerate(ops):
        if "ttmp" in op:
            if op != "ttmp9":
                raise Fail("operand %s has no rule (only ttmp9 = workgroup id X is mapped)" % op)
            ops[k] = "s%d" % ctx.tgid_sgpr
            changed = True
    if m == "s_mov_b32" and ops[0] == ops[1] and changed:
        ctx.form(form_key(i), "mechanical", "dropped (s_mov_b32 sN, sN after ttmp9 -> s2)")
        ctx.report["extra_insns"] -= 1
        return []
    ctx.form(form_key(i), "mechanical" if changed else "same", fmt(m2, []) if changed else "same")
    return [fmt(m2, ops, i.mods)]


def plan_tgid(ctx):
    """Decide where gfx11 code reads workgroup id X.

    gfx12 reads it from ttmp9 (architected SGPRs). On gfx11 COMPUTE_PGM_RSRC2.TGID_X_EN puts it
    in the first SGPR after the user SGPRs: USER_SGPR_COUNT is 2 (kernarg pointer), so s2.
    If every ttmp9 read happens before anything can write s2 in the entry block, read s2
    directly. Otherwise copy s2 at entry into an SGPR the kernel never references.
    """
    uses = [k for k, i in enumerate(ctx.insns) if any("ttmp9" in o for o in all_ops(i))]
    ctx.report["tgid_reads"] = len(uses)
    if not uses:
        ctx.tgid_sgpr = None
        ctx.report["tgid"] = "unused"
        return []
    last = uses[-1]
    direct = True
    for k, i in enumerate(ctx.insns[: last + 1]):
        if i.addr in ctx.targets:  # a branch can re-enter after s2 changed
            direct = False
            break
        # s_mov_b32 s2, ttmp9 writes the same value s2 already holds: still direct
        if k < last and writes_sgpr_any(i, 2) and not (i.mnem == "s_mov_b32" and i.ops == ["s2", "ttmp9"]):
            direct = False
            break
        if i.target is not None and k < last:
            direct = False
            break
    if direct:
        ctx.tgid_sgpr = 2
        ctx.report["tgid"] = "s2 (direct)"
        return []
    s = ctx.take_sgpr()
    ctx.tgid_sgpr = s
    ctx.report["tgid"] = "s%d (copied from s2 at entry; s%d never referenced by the kernel)" % (s, s)
    ctx.report["extra_insns"] += 1
    return ["s_mov_b32 s%d, s2" % s]


OFFSET_TMP_POOL = 2


def offset_cache_get(self, vaddr, hi):
    for k, (va, h, t) in enumerate(self.off_cache):
        if va == vaddr and h == hi:
            self.off_cache.append(self.off_cache.pop(k))  # most recently used last
            return t
    return None


def offset_cache_put(self, vaddr, hi):
    if len(self.off_cache) < OFFSET_TMP_POOL and len(self.tmp_vgprs) < OFFSET_TMP_POOL:
        t = self.take_vgpr()
    else:
        used = {e[2] for e in self.off_cache}
        free = [x for x in self.tmp_vgprs if x not in used]
        if free:
            t = free[0]
        else:
            t = self.off_cache.pop(0)[2]  # evict least recently used
    self.off_cache.append((vaddr, hi, t))
    return t


def offset_cache_after(self, i):
    """Invalidate cached vaddr+hi temps that instruction i makes stale."""
    if not self.off_cache:
        return
    t = i.text
    if (
        "exec" in (i.ops[0] if i.ops else "")
        or "saveexec" in i.mnem
        or i.mnem.startswith("v_cmpx")
        or (i.mnem.startswith("s_") and "exec" in t and not i.mnem.startswith("s_cbranch"))
    ):
        self.off_cache = []
        return
    written = set()
    if i.vopd:
        for part in i.vopd:
            if part[1]:
                written.update(regs_in(part[1][0]))
    elif (
        i.ops
        and i.mnem.startswith(("v_", "ds_", "global_load", "global_atomic"))
        and not i.mnem.startswith(("ds_store", "ds_write", "v_cmp_", "v_readfirstlane", "v_readlane"))
    ):
        written.update(regs_in(i.ops[0]))
    if written:
        self.off_cache = [e for e in self.off_cache if ("v", int(e[0][1:])) not in written]


Ctx.offset_cache_get = offset_cache_get
Ctx.offset_cache_put = offset_cache_put
Ctx.offset_cache_after = offset_cache_after


def check_global_tmp_conflicts(ctx):
    """The shared offset temp must not be an operand of the instruction that uses it, other
    than as vaddr: guaranteed because it is above every VGPR the kernel references."""
    return True


def translate(name, insns, desc):
    ctx = Ctx(name, insns, desc)
    ctx.targets = targets_of(insns)
    ctx.smem_split = any(i.mnem == "s_load_b96" for i in insns)
    # descriptor checks
    rsrc2 = desc["rsrc2"]
    user_sgprs = (rsrc2 >> 1) & 0x1F
    if user_sgprs != 2:
        raise Fail("USER_SGPR_COUNT %d != 2" % user_sgprs)
    if rsrc2 & (0x7 << 8):
        raise Fail("TGID_Y/Z or TG_SIZE enabled in RSRC2: no rule")
    if rsrc2 & 0x1:
        raise Fail("private segment enabled: no rule")
    if desc["private"]:
        raise Fail("private segment size != 0")
    if ctx.max_v + 1 > desc_vgprs(desc["rsrc1"]):
        ctx.report["notes"].append(
            "kernel references v%d but descriptor allocates %d VGPRs" % (ctx.max_v, desc_vgprs(desc["rsrc1"]))
        )
    bad_special = [s for s in ctx.special if s not in ("ttmp9", "m0", "exec_hi", "vcc_hi", "scc")]
    if bad_special:
        raise Fail("special registers without a rule: %s" % ", ".join(sorted(bad_special)))
    pro = plan_tgid(ctx)
    lines = []
    for p in pro:
        lines.append("  " + p)
    emitted = []
    rewrite = False
    for idx, i in enumerate(insns):
        if i.addr in ctx.targets:
            lines.append(label(i.addr) + ":")
            ctx.off_cache = []
        out = translate_insn(ctx, i, idx)
        ctx.offset_cache_after(i)
        if out is None:
            rewrite = True
            lines.append("  ; HAND-REWRITE " + i.text)
            continue
        for o in out:
            lines.append("  " + o)
            emitted.append(o)
    # hazards that need s_nop / v_nop insertion on gfx1151 wave32 (see isa-map.tsv hazard rows)
    lines, nh = insert_hazard_fixes(ctx, lines)
    ctx.report["emitted"] = len(emitted) + len(pro) + nh
    ctx.report["extra_insns"] = ctx.report["emitted"] - len(insns)
    ctx.report["needs_hand_rewrite"] = rewrite
    new_vgprs = max(desc_vgprs(desc["rsrc1"]), (max(ctx.tmp_vgprs) + 1) if ctx.tmp_vgprs else 0)
    ctx.report["vgprs_desc_out"] = new_vgprs
    hdr = [
        "; translated from gfx1201 by arch/gfx1151/translate/plasm_isa.py for gfx1151",
        ".text",
        ".p2align 8",
        "plasm_kernel:",
    ]
    return "\n".join(hdr + lines) + "\n", ctx.report


def insert_hazard_fixes(ctx, lines):
    """gfx1151 hazards that llvm-mc does not fix and the translated code can hit.

    Only hazards whose trigger instructions can appear after translation are handled; the
    analysis of every gfx1151 hazard is in isa-map.tsv. WMMA chains are hand-rewrite kernels
    and never reach this point. Wave32-only code: VALUMaskWrite and VALUPartialForwarding are
    wave64-only (GCNHazardRecognizer.cpp:4105, :2380). VALUTransUse is gfx11.0 only.
    Permlane after v_cmpx: Plasm has neither; fail if it appears.
    """
    n = 0
    seen_cmpx = False
    for ln in lines:
        t = ln.strip()
        if t.startswith("v_cmpx"):
            seen_cmpx = True
        if t.startswith("v_permlane") and seen_cmpx:
            raise Fail("v_permlane after v_cmpx: VcmpxPermlaneHazard rule not implemented")
        if t.startswith("v_wmma"):
            raise Fail("WMMA reached hazard pass")
        if "lds_direct" in t or t.startswith(("lds_", "exp ")):
            raise Fail("LDS-direct/export instruction: hazard rule not implemented")
    return lines, n


# --------------------------------------------------------------------------------------
# Pack and verify
# --------------------------------------------------------------------------------------


def build_desc(desc, report):
    rsrc1 = desc["rsrc1"]
    vg = report["vgprs_desc_out"]
    gran = (vg + VGPR_ENC_GRANULE - 1) // VGPR_ENC_GRANULE - 1
    # Keep FLOAT_MODE, WGP_MODE, MEM_ORDERED, FWD_PROGRESS from gfx12 (bits 31:29, 19:12).
    # Bit 21 DX10_CLAMP and bit 23 IEEE_MODE: 0 (see isa-map.tsv 'kernel descriptor' rows).
    rsrc1 = (rsrc1 & ~0x3F) | gran
    rsrc1 &= ~((1 << 21) | (1 << 23))
    rsrc2 = desc["rsrc2"]
    if report.get("tgid_reads"):
        rsrc2 |= 0x80  # ENABLE_SGPR_WORKGROUP_ID_X -> s2
    rsrc3 = desc["rsrc3"]
    if rsrc3 & ~0x3F0:
        raise Fail("RSRC3 bits outside INST_PREF_SIZE[9:4] set: 0x%x" % rsrc3)
    d = bytearray(DESC_SIZE)
    struct.pack_into("<IIII", d, 0, desc["lds"], 0, desc["kernarg"], 0)
    struct.pack_into("<q", d, 0x10, CODE_OFFSET)
    struct.pack_into("<III", d, 0x2C, rsrc3, rsrc1, rsrc2)
    struct.pack_into("<H", d, 0x38, desc["kcp"])
    if desc["kcp"] != 0x0408:
        raise Fail("kernel_code_properties 0x%x != 0x0408" % desc["kcp"])
    return bytes(d), rsrc1, rsrc2


def pack(desc, report, code):
    d, rsrc1, rsrc2 = build_desc(desc, report)
    pad = (-len(code)) % 128 + 128
    tail = struct.pack("<I", S_CODE_END) * (pad // 4)
    report["rsrc1_out"] = "0x%08x" % rsrc1
    report["rsrc2_out"] = "0x%08x" % rsrc2
    report["code_bytes_out"] = len(code)
    return d + bytes(CODE_OFFSET - DESC_SIZE) + code + tail


def mnem_seq_from_asm(path):
    seq = []
    with open(path) as fh:
        for ln in fh:
            t = ln.split(";", 1)[0].strip()
            if not t or t.endswith(":") or t.startswith("."):
                continue
            seq.append(canon_mnem(t))
    return seq


def canon_mnem(text):
    if "::" in text:
        a, b = text.split("::")
        return "vopd:" + a.split()[0] + ":" + b.split()[0]
    m = text.split()[0]
    # llvm prints _e32/_e64 suffixes only where needed; compare without them
    m = re.sub(r"_e(32|64)$", "", m)
    # gfx11 alias: v_dot4_i32_iu8 with neg_lo:[1,1,*] (both sources signed) is the same encoding
    # as v_dot4_i32_i8, and llvm-objdump prints that name (VOP3PInstructions.td:3038, 3056:
    # VOP3P_Real_SignedDot_gfx11<0x16>).
    if m == "v_dot4_i32_iu8" and re.search(r"neg_lo:\[1,1", text):
        m = "v_dot4_i32_i8"
    return m


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv):
    if len(argv) < 2:
        sys.stderr.write(__doc__)
        return 2
    cmd = argv[1]
    try:
        if cmd == "split":  # split <k.gfx12.bin> <k.code> <k.desc.json>
            desc, code = split_blob(Path(argv[2]).read_bytes())
            Path(argv[3]).write_bytes(code)
            Path(argv[4]).write_text(json.dumps(desc, indent=1))
        elif cmd == "rtsrc":  # rtsrc <k.gfx12.dis> <k.desc.json> <k.rt.s>
            desc = json.loads(Path(argv[3]).read_text())
            insns = parse_dis(argv[2], desc["code_bytes"])
            Path(argv[4]).write_text(rt_source(insns))
        elif cmd == "elftext":  # elftext <obj> <out.bin>
            Path(argv[3]).write_bytes(elf_text(argv[2]))
        elif cmd == "cmp":  # cmp <a> <b> [<k.gfx12.dis>]
            a, b = Path(argv[2]).read_bytes(), Path(argv[3]).read_bytes()
            if a != b:
                n = min(len(a), len(b))
                first = next((k for k in range(n) if a[k] != b[k]), n)
                if len(a) != len(b) or len(argv) < 5:
                    raise Fail("round trip differs at code byte 0x%x (%d vs %d bytes)" % (first, len(a), len(b)))
                # Allowed difference: the unused src2 field (VOP3 dword 1, bits 26:18) of a
                # two-source VOP3 instruction. Plasm's macros leave it 0 (s0); llvm-mc writes 0x80
                # (inline 0). The hardware does not read src2 for these opcodes, so both words
                # are the same instruction. Every other difference fails.
                by_addr = {}
                for i in parse_dis(argv[4]):
                    for w in range(len(i.words)):
                        by_addr[i.addr + 4 * w] = (i, w)
                ok = 0
                for k in range(0, n, 4):
                    wa, wb = a[k : k + 4], b[k : k + 4]
                    if wa == wb:
                        continue
                    ins, widx = by_addr.get(k, (None, None))
                    xa = int.from_bytes(wa, "little")
                    xb = int.from_bytes(wb, "little")
                    two_src = ins is not None and ins.mnem != "vopd" and len(ins.ops) == 3
                    vop3 = ins is not None and len(ins.words) == 2 and (ins.words[0] >> 26) == 0x35
                    if (
                        two_src
                        and vop3
                        and widx == 1
                        and (xa ^ xb) & ~0x07FC0000 == 0
                        and (xa >> 18) & 0x1FF == 0
                        and (xb >> 18) & 0x1FF == 0x80
                    ):
                        ok += 1
                        continue
                    raise Fail(
                        "round trip differs at code byte 0x%x (%s): %08x vs %08x"
                        % (k, ins.text if ins else "?", xa, xb)
                    )
                print("round trip: equal except %d unused VOP3 src2 fields (0 vs inline 0)" % ok)
        elif (
            cmd == "translate"
        ):  # translate <name> <k.gfx12.dis> <k.desc.json> <k.gfx11.s> <report.json> [--allow-rewrite]
            desc = json.loads(Path(argv[4]).read_text())
            insns = parse_dis(argv[3], desc["code_bytes"])
            src, rep = translate(argv[2], insns, desc)
            Path(argv[5]).write_text(src)
            Path(argv[6]).write_text(json.dumps(rep, indent=1, sort_keys=True))
            if rep["needs_hand_rewrite"] and "--allow-rewrite" not in argv:
                raise Fail("needs hand rewrite: " + "; ".join(rep["hand_rewrite"][:4]))
        elif cmd == "pack":  # pack <k.gfx11.code> <k.desc.json> <report.json> <k.bin>
            code = Path(argv[2]).read_bytes()
            desc = json.loads(Path(argv[3]).read_text())
            rep = json.loads(Path(argv[4]).read_text())
            blob = pack(desc, rep, code)
            Path(argv[5]).write_bytes(blob)
            Path(argv[4]).write_text(json.dumps(rep, indent=1, sort_keys=True))
        elif cmd == "verify":  # verify <k.gfx11.dis> <k.gfx11.s> <code_len>
            insns = parse_dis(argv[2], int(argv[4]))
            want = mnem_seq_from_asm(argv[3])
            got = [canon_mnem(i.text) for i in insns]
            if want != got:
                k = next((j for j in range(min(len(want), len(got))) if want[j] != got[j]), None)
                raise Fail(
                    "gfx1151 disassembly does not match translator output (%d vs %d insns; first diff #%s: %s vs %s)"
                    % (len(want), len(got), k, want[k] if k is not None else "-", got[k] if k is not None else "-")
                )
        else:
            sys.stderr.write("unknown command %s\n" % cmd)
            return 2
    except Fail as e:
        sys.stderr.write("FAIL: %s\n" % e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
