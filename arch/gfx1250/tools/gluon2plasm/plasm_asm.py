# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Convert imported gfx1250 kernels (hsaco2plasm.py dd-word .asm + .bin) into plasm macro
assembly, and generate the macro include they use.

  python3 plasm_asm.py --inc <out.inc> <kernel.dd.asm>...   (writes <kernel>.asm beside each input)

Pass 1 decodes every instruction of every kernel (g1250_isa.decode refuses any bit it cannot
account for) and collects one macro per mnemonic. Pass 2 writes each kernel as macro calls with
branch targets as labels. Byte parity against the .bin is checked by the caller (NASM + cmp).
"""

import argparse
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from g1250_isa import FAMILIES, decode, nasm_family_macro

CODE_RE = re.compile(r"^\s+dd\s+([0-9a-fx, ]+?)\s*;\s*([0-9a-f]+):\s+(.*?)\s*$")

# --------------------------------------------------------------------------- operand rendering
SPECIAL_S = {
    106: "S_VCC_LO",
    107: "S_VCC_HI",
    124: "S_NULL",
    125: "S_M0",
    126: "S_EXEC_LO",
    127: "S_EXEC_HI",
    253: "S_SCC",
    254: "S_LIT64",
    255: "S_LIT32",
}
INLINE_F = {
    240: "R_F05",
    241: "R_FN05",
    242: "R_F1",
    243: "R_FN1",
    244: "R_F2",
    245: "R_FN2",
    246: "R_F4",
    247: "R_FN4",
    248: "R_INV2PI",
}


def r_src(v):
    if v in SPECIAL_S:
        return SPECIAL_S[v]
    if v < 106:
        return str(v)
    if 108 <= v <= 123:
        return f"S_TTMP({v - 108})"
    if 128 <= v <= 192:
        return f"R_IMM({v - 128})"
    if 193 <= v <= 208:
        return f"R_NEG({v - 192})"
    if v in INLINE_F:
        return INLINE_F[v]
    if 256 <= v <= 511:
        return f"R_VSRC({v - 256})"
    return str(v)


def r_sdst(v):
    return SPECIAL_S.get(v, f"S_TTMP({v - 108})" if 108 <= v <= 123 else str(v))


def r_hex(v):
    return f"0x{v:x}"


def r_s24(v):
    v = v - (1 << 24) if v & 0x800000 else v
    return str(v)


def terms(parts):
    return "|".join(parts) if parts else "0"


def r_vop3_mods(v, mn):
    abs_, neg, opsel, clamp, omod = v & 7, (v >> 3) & 7, (v >> 6) & 15, (v >> 10) & 1, (v >> 11) & 3
    t = []
    if mn.startswith("v_bitop3"):
        t.append(f"BITOP3(0x{(neg | (abs_ << 3) | (omod << 6)):x})")
        abs_ = neg = omod = 0
    if abs_:
        t.append(f"V3_ABS({abs_})")
    if neg:
        t.append(f"V3_NEG({neg})")
    if opsel:
        t.append(f"V3_OPSEL({opsel})")
    if clamp:
        t.append("V3_CLAMP")
    if omod:
        t.append(f"V3_OMOD({omod})")
    return terms(t)


FMT = {0: "MATRIX_FMT_FP8", 1: "MATRIX_FMT_BF8", 2: "MATRIX_FMT_FP6", 3: "MATRIX_FMT_BF6", 4: "MATRIX_FMT_FP4"}


def r_vop3p_mods(v, mn):
    opsel, hi, nlo, nhi, clamp = v & 7, (v >> 3) & 7, (v >> 6) & 7, (v >> 9) & 7, (v >> 12) & 1
    t = []
    if mn.startswith("v_wmma_scale"):
        if opsel:
            t.append(f"WMMA_A_FMT({FMT.get(opsel, opsel)})")
        if hi:
            t.append(f"WMMA_B_FMT({FMT.get(hi, hi)})")
    else:
        if opsel:
            t.append(f"P_OPSEL({opsel})")
        if hi:
            t.append(f"P_OPSEL_HI({hi})")
    if nlo:
        t.append(f"P_NEG_LO({nlo})")
    if nhi:
        t.append(f"P_NEG_HI({nhi})")
    if clamp:
        t.append("P_CLAMP")
    return terms(t)


WS_NAMES = [
    (1 << 11, "WS_A_SCALE_ROW1"),
    (1 << 13, "WS_A_REUSE"),
    (1 << 14, "WS_B_REUSE"),
    (1 << 16, "WS_B_SCALE_ROW1"),
    (1 << 19, "WS_A_SCALE_FMT_E4M3"),
]


def r_bits(v, names):
    t = []
    for bit, name in names:
        if v & bit:
            t.append(name)
            v &= ~bit
    if v:
        t.append(f"0x{v:x}")
    return terms(t)


def r_mflags(v):
    t = []
    if v & 1:
        t.append("M_NV")
    if (v >> 1) & 3:
        t.append({1: "M_SCOPE_SE", 2: "M_SCOPE_DEV", 3: "M_SCOPE_SYS"}[(v >> 1) & 3])
    if (v >> 3) & 7:
        t.append(f"M_TH({(v >> 3) & 7})")
    if v & (1 << 6):
        t.append("M_OFFEN")
    if v & (1 << 7):
        t.append("M_IDXEN")
    if v & (1 << 15):
        t.append("M_SCALE_OFFSET")
        v &= ~(1 << 15)
    if v >> 8:
        t.append(f"M_FMT({v >> 8})")
    return terms(t)


def r_dflags(v):
    t = []
    if (v >> 12) & 15 == 15 and (v >> 8) & 15 == 15:
        t.append("DPP_ALL_ROWS_BANKS")
    else:
        t += [f"DPP_ROW_MASK({(v >> 12) & 15})", f"DPP_BANK_MASK({(v >> 8) & 15})"]
    for bit, name in (
        (1, "DPP_FI"),
        (2, "DPP_BC"),
        (4, "DPP_NEG0"),
        (8, "DPP_ABS0"),
        (16, "DPP_NEG1"),
        (32, "DPP_ABS1"),
    ):
        if v & bit:
            t.append(name)
    return terms(t)


def r_dppctrl(v):
    if v <= 0xFF:
        return f"DPP_QUAD_PERM({v & 3},{(v >> 2) & 3},{(v >> 4) & 3},{(v >> 6) & 3})"
    for base, name in (
        (0x100, "DPP_ROW_SHL"),
        (0x110, "DPP_ROW_SHR"),
        (0x120, "DPP_ROW_ROR"),
        (0x150, "DPP_ROW_SHARE"),
        (0x160, "DPP_ROW_XMASK"),
    ):
        if base < v <= base + 0xF or (base >= 0x150 and base <= v <= base + 0xF):
            return f"{name}({v - base})"
    return {0x140: "DPP_ROW_MIRROR", 0x141: "DPP_ROW_HALF_MIRROR"}.get(v, r_hex(v))


def r_hwreg(v):
    return f"HWREG({v & 0x3F}, {(v >> 6) & 0x1F}, {((v >> 11) & 0x1F) + 1})"


KIND = {
    "sdst": r_sdst,
    "ssrc0": r_src,
    "ssrc1": r_src,
    "simm16": r_hex,
    "sdata": str,
    "sbase": str,
    "ioffset": r_s24,
    "soffset": r_sdst,
    "vdst": str,
    "vaddr": str,
    "vdata": str,
    "saddr": r_sdst,
    "rsrc": str,
    "addr": str,
    "data0": str,
    "data1": str,
    "offset0": str,
    "offset1": str,
    "src0": r_src,
    "src1": r_src,
    "src2": r_src,
    "vsrc1": str,
    "vsrc0": str,
    "ctrl": r_dppctrl,
    "dflags": r_dflags,
    "scale0": r_src,
    "scale1": r_src,
    "ssrc2": r_src,
    "vdstx": str,
    "vdsty": str,
    "src0x": r_src,
    "src0y": r_src,
    "vsrc1x": str,
    "vsrc1y": str,
    "src1x": str,
    "src2x": str,
    "src1y": str,
    "src2y": str,
    "negx": str,
    "negy": str,
    "d0": str,
    "d1": str,
    "d2": str,
    "d3": str,
    "lit": r_hex,
    "offset": r_s24,
    "flags": r_mflags,
}


def text_operands(txt):
    """Comma-separated operands of an objdump line, modifiers dropped."""
    parts = txt.split(None, 1)
    if len(parts) < 2:
        return []
    out, depth, cur = [], 0, ""
    for ch in parts[1]:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    if out:
        out[-1] = out[-1].split()[0]
        if ":" in out[-1] and not out[-1].startswith(("v[", "s[", "-", "|")) and "[" not in out[-1]:
            out.pop()
    return out


# --------------------------------------------------------------------------- macro forms
class Form:
    """One instruction macro: wrapper params, how they map to family args, and how to emit."""

    def __init__(self, mn, fm, op, params, required, enc, hidden=None, special=None):
        self.mn, self.fm, self.op = mn, fm, op
        self.params = params  # [(name, default or None)]
        self.required = required
        self.enc = enc  # family arg -> NASM expr over %n
        self.hidden = hidden or {}  # family arg -> constant
        self.special = special
        self.name = "G1250_" + re.sub(r"[^A-Z0-9_]", "_", mn.upper())
        if self.name in EXISTING:
            self.name += "_M"

    def key(self):
        return (
            self.fm.name,
            self.op,
            tuple(self.params),
            self.required,
            tuple(sorted(self.hidden.items())),
            self.special,
        )

    def macro_text(self):
        n = len(self.params)
        defaults = [str(d) for (_, d) in self.params[self.required :]]
        rng = f"{self.required}-{n} {', '.join(defaults)}" if n > self.required else f"{n}"
        sig = ", ".join(p if i < self.required else f"[{p}]" for i, (p, _) in enumerate(self.params))
        head = f"%macro {self.name} {rng} ; {sig}  ({self.fm.name} op 0x{self.op:x})"
        body = []
        if self.special == "k_lit":
            body += ["%if (%2) == 255", f'  %error "{self.mn}: src0 cannot be a literal"', "%endif"]
        fam_args = []
        for a in self.fm.args:
            if a == "op":
                fam_args.append(f"0x{self.op:x}")
            elif a in self.enc:
                fam_args.append(self.enc[a])
            else:
                fam_args.append(str(self.hidden.get(a, 0)))
        if self.fm.lit_srcs:
            fam_args.append(self.enc.get("lit", "0"))
        body.append(f"    G1250_ENC_{self.fm.name} {', '.join(fam_args)}")
        if self.special in ("k_lit", "lit32"):
            body.append(f"    dd ({self.enc['_k']})")
        return "\n".join([head] + body + ["%endmacro"])


def ident(names, nreq, defaults=None):
    defaults = defaults or {}
    params = [(n, defaults.get(n, 0)) for n in names]
    enc = {n: f"%{i + 1}" for i, n in enumerate(names)}
    return params, nreq, enc


ISA_DIR = Path(__file__).resolve().parents[4] / "toolchain" / "isa"
EXISTING = {
    m.group(1)
    for f in ("gfx1250_strict.inc", "rdna4_gfx12.inc")
    for m in re.finditer(r"^%macro\s+(\w+)", (ISA_DIR / f).read_text(), re.MULTILINE)
}


def reuse_existing(mn, args, nlit):
    """Use a macro from plasm's base gfx1250 include when it encodes this instance identically."""
    if mn == "s_wait_tensorcnt":
        return "G1250_S_WAIT_TENSORCNT", [r_hex(args["simm16"])]
    if (
        mn == "v_wmma_f32_16x16x32_bf16"
        and args["mods"] == (3 << 3)
        and not nlit
        and all(args[s] >= 256 for s in ("src0", "src1", "src2"))
    ):
        return "G1250_V_WMMA_F32_16X16X32_BF16", [str(args["vdst"])] + [
            str(args[s] - 256) for s in ("src0", "src1", "src2")
        ]
    return None


BRANCH = re.compile(r"^s_(c)?branch")
HIDE = {"s_barrier_signal": ["sdst"], "v_nop": ["vdst", "src0"], "s_setreg_imm32_b32": ["sdst"]}


def make_form(mn, fm, args, nlit, txt):
    op = args.get("op", 0)
    F = fm.name
    ops = text_operands(txt)
    hidden = {}
    lit = ["lit"] if fm.lit_srcs else []
    if F in ("SOP1", "SOP2", "SOPC", "SOPK", "VOP1", "VOP2", "VOPC"):
        names = [a for a in fm.args if a != "op" and a not in HIDE.get(mn, [])]
        hidden = {a: args[a] for a in HIDE.get(mn, [])}
        if mn in ("v_fmamk_f32", "v_fmaak_f32"):
            order = ["vdst", "src0", "_k", "vsrc1"] if mn == "v_fmamk_f32" else ["vdst", "src0", "vsrc1", "_k"]
            params = [(n, None) for n in order]
            enc = {n: f"%{i + 1}" for i, n in enumerate(order)}
            return Form(mn, fm, op, params, 4, enc, hidden, "k_lit")
        if mn == "s_setreg_imm32_b32":
            params = [("simm16", None), ("_k", None)]
            return Form(mn, fm, op, params, 2, {"simm16": "%1", "_k": "%2"}, hidden, "lit32")
        params, nreq, enc = ident(names + lit, len(names))
        return Form(mn, fm, op, params, nreq, enc, hidden)
    if F == "SOPP":
        if BRANCH.match(mn):
            return Form(
                mn, fm, op, [("target", None)], 1, {"simm16": "((((%1) - ($ + 4)) >> 2) & 0xFFFF)"}, special="branch"
            )
        params, nreq, enc = ident(["simm16"], 0 if not ops else 1)
        return Form(mn, fm, op, params, nreq, enc)
    if F == "SMEM":
        params, nreq, enc = ident(["sdata", "sbase", "ioffset", "soffset", "flags"], 3, {"soffset": "S_NULL"})
        return Form(mn, fm, op, params, nreq, enc)
    if F == "VGLOBAL":
        if "atomic" in mn:  # vdst (returned value), vaddr, vdata: all operands
            params, nreq, enc = ident(["vdst", "vaddr", "vdata", "saddr", "offset", "flags"], 4)
            return Form(mn, fm, op, params, nreq, enc)
        if "store" in mn:
            names, hidden = ["vaddr", "vdata", "saddr", "offset", "flags"], {"vdst": args["vdst"]}
        else:
            names, hidden = ["vdst", "vaddr", "saddr", "offset", "flags"], {"vdata": args["vdata"]}
        params, nreq, enc = ident(names, 3)
        return Form(mn, fm, op, params, nreq, enc, hidden)
    if F == "VBUFFER":
        params, nreq, enc = ident(["vdata", "vaddr", "rsrc", "soffset", "offset", "flags"], 4)
        return Form(mn, fm, op, params, nreq, enc)
    if F == "VDS":
        two = "_2addr" in mn
        if mn.startswith("ds_load"):
            names = ["vdst", "addr"]
            hidden = {"data0": args["data0"], "data1": args["data1"]}
        elif mn in ("ds_bpermute_b32", "ds_permute_b32"):  # vdst, lane byte address, data
            names = ["vdst", "addr", "data0"]
            hidden = {"data1": args["data1"]}
        elif mn.startswith("ds_store"):
            names = ["addr", "data0"] + (["data1"] if two else [])
            hidden = {"vdst": args["vdst"]} | ({} if two else {"data1": args["data1"]})
        else:
            raise ValueError(f"unsupported DS op {mn}")
        if two:
            params, nreq, enc = ident(names + ["offset0", "offset1"], len(names) + 2)
        else:
            params = [(n, None) for n in names] + [("offset", 0)]
            enc = {n: f"%{i + 1}" for i, n in enumerate(names)}
            k = len(names) + 1
            enc["offset0"] = f"((%{k}) & 0xFF)"
            enc["offset1"] = f"(((%{k}) >> 8) & 0xFF)"
            nreq = len(names)
        return Form(mn, fm, op, params, nreq, enc, hidden)
    if F in ("VOP1_DPP", "VOP2_DPP"):
        names = [a for a in fm.args if a != "op"]
        params, nreq, enc = ident(names, len(names))
        return Form(mn, fm, op, params, nreq, enc)
    if F in ("VOP3", "VOP3SD", "VOP3P"):
        names = [a for a in fm.args if a != "op"] + lit
        params, nreq, enc = ident(names, len(ops))
        return Form(mn, fm, op, params, nreq, enc)
    if F == "VOP3_DPP":
        names = ["vdst", "vsrc0", "src1", "src2", "ctrl", "dflags", "mods"]
        params, nreq, enc = ident(names, 6)
        return Form(mn, fm, op, params, nreq, enc)
    if F == "VOP3PX2":
        names = ["vdst", "src0", "src1", "src2", "scale0", "scale1", "mods", "smods"] + lit
        params, nreq, enc = ident(names, 6)
        return Form(mn, fm, op, params, nreq, enc, {"ssrc2": args["ssrc2"]})
    raise ValueError(f"no form for {F} {mn}")


def form_call(form, args, nlit, lit_val, txt, label_of):
    """Render the macro call for one instruction."""
    if form.special == "branch":
        simm = args["simm16"]
        simm = simm - 0x10000 if simm & 0x8000 else simm
        return form.name, [label_of(simm)]
    for a, v in form.hidden.items():
        if args[a] != v:
            raise ValueError(f"{form.mn}: hidden {a}={args[a]} differs from {v}")
    out = []
    for i, (p, d) in enumerate(form.params):
        if p == "_k" or p == "lit":
            v = lit_val if (p == "_k" or nlit) else 0
            out.append((r_hex(v), v, d))
            continue
        if p == "offset" and form.fm.name == "VDS":
            v = args["offset0"] | (args["offset1"] << 8)
            out.append((str(v), v, d))
            continue
        v = args[p]
        if p == "mods":
            s = {
                "VOP3": r_vop3_mods,
                "VOP3_DPP": r_vop3_mods,
                "VOP3SD": r_vop3_mods,
                "VOP3P": r_vop3p_mods,
                "VOP3PX2": r_vop3p_mods,
            }[form.fm.name](v, form.mn)
        elif p == "smods":
            s = r_bits(v, WS_NAMES)
        elif p == "simm16" and form.mn == "s_setreg_imm32_b32":
            s = r_hwreg(v)
        elif (
            p == "vdst"
            and form.fm.name in ("VOP3", "VOP1", "VOP3SD")
            and txt.split()[1:2]
            and not txt.split()[1].startswith("v")
        ):
            s = r_sdst(v)
        elif p == "offset" and form.fm.name == "VBUFFER":
            s = str(v)
        else:
            s = KIND[p](v)
        out.append((s, v, d))
    # drop trailing optional params equal to their default
    n = len(out)
    while n > form.required:
        s, v, d = out[n - 1]
        dv = 124 if d == "S_NULL" else d
        if v == dv and not (form.params[n - 1][0] == "lit" and nlit):
            n -= 1
        else:
            break
    return form.name, [s for s, _, _ in out[:n]]


# --------------------------------------------------------------------------- VOPD
VOPD_NAME = re.compile(r"v_dual_(\w+)")


def vopd_call(fm, args, nlit, lit_val, txt, consts):
    x, y = VOPD_NAME.findall(txt)[:2]
    pre = "VOPD" if fm.name == "VOPD" else "VOPD3"
    for nm, opk in ((x, "opx"), (y, "opy")):
        cname = f"{pre}_{nm.upper()}"
        if consts.setdefault(cname, args[opk]) != args[opk]:
            raise ValueError(f"{cname}: op {args[opk]} vs {consts[cname]}")
    if fm.name == "VOPD":
        vals = [
            f"VOPD_{x.upper()}",
            str(args["vdstx"]),
            r_src(args["src0x"]),
            str(args["vsrc1x"]),
            f"VOPD_{y.upper()}",
            str(args["vdsty"]),
            r_src(args["src0y"]),
            str(args["vsrc1y"]),
        ]
        if nlit:
            vals.append(r_hex(lit_val))
        return "G1250_V_DUAL", vals
    vals = [
        f"VOPD3_{x.upper()}",
        str(args["vdstx"]),
        r_src(args["src0x"]),
        str(args["src1x"]),
        str(args["src2x"]),
        f"VOPD3_{y.upper()}",
        str(args["vdsty"]),
        r_src(args["src0y"]),
        str(args["src1y"]),
        str(args["src2y"]),
    ]
    if args["negx"] or args["negy"]:
        vals += [str(args["negx"]), str(args["negy"])]
    return "G1250_V_DUAL3", vals


def tdm_call(args):
    d = [args["d0"], args["d1"], args["d2"], args["d3"]]
    fl = args["flags"]
    flag = {0: None, 0x08: "TDM_FLAG_SCOPE_DEV", 0x10: "TDM_FLAG_TH_NT", 0x20: "TDM_FLAG_TH_HT"}.get(fl, r_hex(fl))
    if d[2] == 124 and d[3] == 124:
        vals = [str(d[0]), str(d[1])] + ([flag] if fl else [])
        return "G1250_TENSOR_LOAD_TO_LDS", vals
    return "G1250_TENSOR_LOAD_TO_LDS_D4", [str(x) for x in d] + ([flag] if fl else [])


# --------------------------------------------------------------------------- kernel I/O
def read_kernel(dd_asm):
    header, code = [], []
    for ln in Path(dd_asm).read_text().splitlines():
        if ln.startswith("bits 64"):
            break
        if ln.startswith(";"):
            header.append(ln)
    for ln in Path(dd_asm).read_text().splitlines():
        m = CODE_RE.match(ln)
        if m:
            words = [int(x, 16) for x in m.group(1).replace(" ", "").split(",")]
            code.append((int(m.group(2), 16), words, m.group(3)))
    return header, code


def kd_fields(binp):
    raw = Path(binp).read_bytes()
    grp, priv, karg, res0 = struct.unpack_from("<4I", raw, 0)
    entry = struct.unpack_from("<q", raw, 16)[0]
    rsrc3, rsrc1, rsrc2 = struct.unpack_from("<3I", raw, 44)
    kcp, preload = struct.unpack_from("<2H", raw, 56)
    res1 = struct.unpack_from("<I", raw, 60)[0]
    assert entry == 256 and res0 == 0 and res1 == 0, "unexpected KD"
    assert raw[24:44] == bytes(20) and raw[64:256] == bytes(192), "nonzero KD padding"
    return {
        "grp": grp,
        "priv": priv,
        "karg": karg,
        "rsrc1": rsrc1,
        "rsrc2": rsrc2,
        "rsrc3": rsrc3,
        "kcp": kcp,
        "preload": preload,
    }, raw[256:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inc", required=True, help="macro include to (re)generate")
    ap.add_argument("kernels", nargs="+", help="<name>.dd.asm files (with <name>.bin beside)")
    a = ap.parse_args()

    forms = {}
    decoded = {}
    for k in a.kernels:
        header, code = read_kernel(k)
        rows = []
        for off, words, txt in code:
            mn = txt.split()[0]
            fm, args, nlit = decode(words, mn)
            if mn in ("v_fmamk_f32", "v_fmaak_f32", "s_setreg_imm32_b32"):
                if nlit:
                    raise SystemExit(f"{k} {off:05x}: {mn} with a literal source")
                nlit = 1  # the K / imm32 dword
            if fm.nwords + nlit != len(words):
                raise SystemExit(f"{k} {off:05x} {txt}: {len(words)} words, decoder expects {fm.nwords + nlit}")
            lit_val = (words[fm.nwords] | (words[fm.nwords + 1] << 32 if nlit == 2 else 0)) if nlit else None
            if fm.name not in ("VOPD", "VOPD3", "TDM") and not reuse_existing(mn, args, nlit):
                f = make_form(mn, fm, args, nlit, txt)
                if mn in forms and forms[mn].key() != f.key():
                    old = forms[mn]
                    raise SystemExit(f"{mn}: inconsistent forms {old.key()} vs {f.key()} ({k} {off:05x})")
                forms.setdefault(mn, f)
            rows.append((off, words, txt, fm, args, nlit, lit_val))
        decoded[k] = (header, rows)

    vopd_consts = {}
    outputs = {}
    for k, (header, rows) in decoded.items():
        binp = Path(k).with_name(Path(k).name.replace(".dd.asm", ".bin"))
        kd, code = kd_fields(binp)
        blob = b"".join(struct.pack(f"<{len(r[1])}I", *r[1]) for r in rows)
        if blob != code:
            raise SystemExit(f"{k}: dd words differ from {binp}")
        offs = {r[0] for r in rows}
        targets = {}
        for off, words, txt, fm, args, nlit, lit_val in rows:
            if fm.name == "SOPP" and BRANCH.match(txt.split()[0]):
                simm = args["simm16"]
                simm = simm - 0x10000 if simm & 0x8000 else simm
                t = off + 4 + 4 * simm
                if t not in offs:
                    raise SystemExit(f"{k} {off:05x}: branch target {t:05x} not an instruction")
                targets[t] = f"L_{t:05x}"
        name = Path(k).name.replace(".dd.asm", "")
        out = [
            f"; {name}.asm - plasm macro assembly for gfx1250.",
            "; Generated by arch/gfx1250/tools/gluon2plasm/plasm_asm.py from the Gluon/Triton compile;",
            "; assembles byte-identical to the compiler's code object. Edit freely: branches use labels.",
            "; Operands follow plasm convention: register numbers plain, 9-bit sources as R_VSRC(v),",
            "; R_IMM(n), S_* names. Above v255 the field holds the low 8 bits and s_set_vgpr_msb",
            "; selects the bank (the comment shows the real register).",
        ]
        out += [ln for ln in header[1:]]
        out += [
            '%include "gfx1250_ext.inc"',
            "",
            (
                f"    G1250_KERNEL_DESC_FULL {kd['grp']}, {kd['priv']}, {kd['karg']}, 0x{kd['rsrc1']:08x}, "
                f"0x{kd['rsrc2']:08x}, 0x{kd['rsrc3']:08x}, 0x{kd['kcp']:04x}, 0x{kd['preload']:04x}"
                "  ; lds, private, kernarg, rsrc1, rsrc2, rsrc3, code_props, preload"
            ),
            "",
            "code_start:",
        ]
        for off, words, txt, fm, args, nlit, lit_val in rows:
            if off in targets:
                out.append(f"{targets[off]}:")
            mn = txt.split()[0]
            if fm.name in ("VOPD", "VOPD3"):
                mac, vals = vopd_call(fm, args, nlit, lit_val, txt, vopd_consts)
            elif fm.name == "TDM":
                mac, vals = tdm_call(args)
            elif reuse_existing(mn, args, nlit):
                mac, vals = reuse_existing(mn, args, nlit)
            else:
                mac, vals = form_call(
                    forms[mn], args, nlit, lit_val, txt, lambda s, o=off, tg=targets: tg[o + 4 + 4 * s]
                )
            line = f"    {mac} {', '.join(vals)}".rstrip()
            out.append(f"{line:<78} ; {off:05x}: {txt}")
        outputs[k] = "\n".join(out) + "\n"

    Path(a.inc).write_text(make_include(forms, vopd_consts, [Path(k).name.replace(".dd.asm", "") for k in a.kernels]))
    for k, text in outputs.items():
        Path(k).with_name(Path(k).name.replace(".dd.asm", ".asm")).write_text(text)
    print(f"{len(forms)} instruction macros, {len(vopd_consts)} dual-issue opcodes, {len(outputs)} kernels -> {a.inc}")


def make_include(forms, vopd_consts, kernels):
    fams = sorted({f.fm.name for f in forms.values()} | {"VOPD", "VOPD3"})
    L = [
        "; ============================================================================",
        "; toolchain/isa/gfx1250_ext.inc - gfx1250 instruction macros for compiled kernels",
        ";",
        "; Generated by arch/gfx1250/tools/gluon2plasm/plasm_asm.py; regenerate rather than hand-edit.",
        "; Field layouts were read off `llvm-mc -mcpu=gfx1250 -show-encoding` (AMD LLVM 24);",
        "; every macro is exercised by these kernels, which reassemble byte-identical to the",
        "; Gluon/Triton gfx1250 compiler output:",
    ]
    for i in range(0, len(kernels), 3):
        L.append(";   " + ", ".join(kernels[i : i + 3]))
    L += [
        "; Layered on plasm's base gfx1250 include, gfx1250_strict.inc (and through it",
        "; rdna4_gfx12.inc): reuses R_VSRC/R_IMM/S_* operand names and",
        "; G1250_TENSOR_LOAD_TO_LDS[_D4]; adds G1250_ENC_<format> encoders and one",
        "; G1250_<MNEMONIC> macro per instruction used.",
        "; ============================================================================",
        "",
        "%ifndef GFX1250_EXT_INC",
        "%define GFX1250_EXT_INC",
        '%include "gfx1250_strict.inc"',
        "",
        "; --- operands not named in rdna4_gfx12.inc ---",
        "%define S_EXEC_HI       127",
        "%define S_SCC           253             ; src_scc",
        "%define S_LIT64         254             ; 64-bit literal follows (two dwords)",
        "%define S_TTMP(n)       (108 + (n))",
        "",
        "; --- VOP3 modifiers (packed 'mods' argument) ---",
        "%define V3_ABS(m)       ((m) & 7)                       ; |src0|,|src1|,|src2| bits",
        "%define V3_NEG(m)       (((m) & 7) << 3)                ; -src0,-src1,-src2 bits",
        "%define V3_OPSEL(m)     (((m) & 15) << 6)",
        "%define V3_CLAMP        (1 << 10)",
        "%define V3_OMOD(n)      (((n) & 3) << 11)               ; 1=mul:2 2=mul:4 3=div:2",
        "%define BITOP3(x)       ((((x) >> 3) & 7) | (((x) & 7) << 3) | ((((x) >> 6) & 3) << 11))",
        "",
        "; --- VOP3P modifiers ---",
        "%define P_OPSEL(m)      ((m) & 7)",
        "%define P_OPSEL_HI(m)   (((m) & 7) << 3)",
        "%define P_NEG_LO(m)     (((m) & 7) << 6)",
        "%define P_NEG_HI(m)     (((m) & 7) << 9)",
        "%define P_CLAMP         (1 << 12)",
        "%define MATRIX_FMT_FP8  0",
        "%define MATRIX_FMT_BF8  1",
        "%define MATRIX_FMT_FP6  2",
        "%define MATRIX_FMT_BF6  3",
        "%define MATRIX_FMT_FP4  4",
        "%define WMMA_A_FMT(f)   P_OPSEL(f)                      ; v_wmma_scale*: matrix_a_fmt",
        "%define WMMA_B_FMT(f)   P_OPSEL_HI(f)                   ; v_wmma_scale*: matrix_b_fmt",
        "; v_wmma_scale* scale-prefix modifiers ('smods')",
        "%define WS_A_SCALE_ROW1      (1 << 11)                  ; matrix_a_scale:MATRIX_SCALE_ROW1",
        "%define WS_A_REUSE           (1 << 13)",
        "%define WS_B_REUSE           (1 << 14)",
        "%define WS_B_SCALE_ROW1      (1 << 16)                  ; matrix_b_scale:MATRIX_SCALE_ROW1",
        "%define WS_A_SCALE_FMT_E4M3  (1 << 19)",
        "",
        "; --- memory flags (SMEM / global / buffer 'flags') ---",
        "%define M_NV            1",
        "%define M_SCOPE_SE      (1 << 1)",
        "%define M_SCOPE_DEV     (2 << 1)",
        "%define M_SCOPE_SYS     (3 << 1)",
        "%define M_TH(n)         (((n) & 7) << 3)                ; 1=NT 2=HT 3=LU/NT_HT ... (see comment)",
        "%define M_OFFEN         (1 << 6)                        ; buffer only",
        "%define M_IDXEN         (1 << 7)                        ; buffer only",
        "%define M_FMT(n)        (((n) & 0x7F) << 8)             ; buffer only",
        "%define M_SCALE_OFFSET  (1 << 15)                       ; SMEM/global: scale_offset",
        "",
        "; --- DPP16 ---",
        "%define DPP_FI          1",
        "%define DPP_BC          2                               ; bound_ctrl:1",
        "%define DPP_NEG0        4",
        "%define DPP_ABS0        8",
        "%define DPP_NEG1        16",
        "%define DPP_ABS1        32",
        "%define DPP_BANK_MASK(m) (((m) & 15) << 8)",
        "%define DPP_ROW_MASK(m)  (((m) & 15) << 12)",
        "%define DPP_ALL_ROWS_BANKS (DPP_ROW_MASK(15) | DPP_BANK_MASK(15))",
        "%define DPP_QUAD_PERM(a, b, c, d) ((a) | ((b) << 2) | ((c) << 4) | ((d) << 6))",
        "%define DPP_ROW_SHL(n)  (0x100 + (n))",
        "%define DPP_ROW_SHR(n)  (0x110 + (n))",
        "%define DPP_ROW_ROR(n)  (0x120 + (n))",
        "%define DPP_ROW_MIRROR  0x140",
        "%define DPP_ROW_HALF_MIRROR 0x141",
        "%define DPP_ROW_SHARE(n) (0x150 + (n))",
        "%define DPP_ROW_XMASK(n) (0x160 + (n))",
        "",
        "%define HWREG(id, offset, size) ((id) | ((offset) << 6) | (((size) - 1) << 11))",
        "",
        "; --- dual-issue opcodes (VOPD: 4-bit X / 5-bit Y; VOPD3: 6-bit) ---",
    ]
    for c in sorted(vopd_consts):
        L.append(f"%define {c:<28} {vopd_consts[c]}")
    L += [
        "",
        "; --- kernel descriptor: 64-byte amd_kernel_descriptor_t, code at +256 ---",
        "%macro G1250_KERNEL_DESC_FULL 8 ; lds, private, kernarg, rsrc1, rsrc2, rsrc3, code_props, preload",
        "    dd (%1)",
        "    dd (%2)",
        "    dd (%3)",
        "    dd 0",
        "    dq 256",
        "    times 20 db 0",
        "    dd (%6)",
        "    dd (%4)",
        "    dd (%5)",
        "    dw (%7)",
        "    dw (%8)",
        "    dd 0",
        "    times (256 - 64) db 0",
        "%endmacro",
        "",
        "; --- format encoders ---",
    ]
    for f in fams:
        if f == "TDM":
            continue
        L += [nasm_family_macro(FAMILIES[f]), ""]
    L += [
        "; dual issue: X and Y halves",
        "%macro G1250_V_DUAL 8-9 0 ; opx, vdstx, src0x, vsrc1x, opy, vdsty, src0y, vsrc1y [, lit]",
        "    G1250_ENC_VOPD %1, %2, %3, %4, %5, %6, %7, %8, %9",
        "%endmacro",
        "%macro G1250_V_DUAL3 10-12 0, 0 ; opx, vdstx, src0x, src1x, src2x, opy, vdsty, src0y, src1y, src2y [, negx, negy]",
        "    G1250_ENC_VOPD3 %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12",
        "%endmacro",
        "",
        "; --- instruction macros ---",
    ]
    for mn in sorted(forms, key=lambda m: (forms[m].fm.name, m)):
        L += [forms[mn].macro_text()]
    L += ["", "%endif ; GFX1250_EXT_INC", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
