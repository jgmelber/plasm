# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gfx1250 instruction encodings for plasm macro assembly.

One table drives both directions:
  * decode(words) -> (family, macro arguments), refusing any bit the table does not cover;
  * nasm_family_macro(family) -> the NASM macro that packs those arguments back into words.

Bit layouts were read off `llvm-mc -mcpu=gfx1250 -show-encoding` (AMD LLVM 24, see
probe/*.s).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class F:
    """A bit field: word[lo:lo+width] = (arg >> shift) & mask."""

    arg: str
    word: int
    lo: int
    width: int
    shift: int = 0

    @property
    def mask(self):
        return (1 << self.width) - 1


@dataclass
class Family:
    name: str
    nwords: int
    const: dict  # word index -> constant bits
    fields: list  # [F]
    args: list  # macro argument order
    lit_srcs: tuple = ()  # a literal follows when any of these is 255 (32-bit) or 254 (64-bit)
    extra: str = ""  # "dpp": last word is a DPP16 control word (already in fields)

    def covered(self, w):
        m = self.const_mask(w)
        for f in self.fields:
            if f.word == w:
                m |= f.mask << f.lo
        return m

    def const_mask(self, w):
        return CONST_MASKS[self.name].get(w, 0)


# Mask of the bits each family's constant occupies (its opcode-format prefix plus any
# hard-wired operand such as the DPP marker in src0).
CONST_MASKS = {}

# Packed modifier layouts (argument bit positions); NASM helpers below use the same numbers.
VOP3_MODS = [
    F("mods", 0, 8, 3, 0),
    F("mods", 1, 29, 3, 3),
    F("mods", 0, 11, 4, 6),
    F("mods", 0, 15, 1, 10),
    F("mods", 1, 27, 2, 11),
]  # abs, neg, opsel, clamp, omod
VOP3SD_MODS = [F("mods", 1, 29, 3, 3), F("mods", 0, 15, 1, 10), F("mods", 1, 27, 2, 11)]
VOP3P_MODS = [
    F("mods", 0, 11, 3, 0),
    F("mods", 1, 27, 2, 3),
    F("mods", 0, 14, 1, 5),
    F("mods", 1, 29, 3, 6),
    F("mods", 0, 8, 3, 9),
    F("mods", 0, 15, 1, 12),
]
# opsel[2:0], opsel_hi[2:0] (bit0,bit1 in word1[28:27], bit2 in word0[14]), neg_lo, neg_hi, clamp


def dpp_word(w):
    """DPP16 control word at index w: vsrc0, ctrl and packed flags."""
    return [
        F("vsrc0", w, 0, 8),
        F("ctrl", w, 8, 9),
        F("dflags", w, 18, 1, 0),
        F("dflags", w, 19, 1, 1),  # fi, bound_ctrl
        F("dflags", w, 20, 4, 2),  # neg0, abs0, neg1, abs1
        F("dflags", w, 24, 4, 8),
        F("dflags", w, 28, 4, 12),
    ]  # bank_mask, row_mask


def vop3p_fields(w0, w1):
    return [F("op", w0, 16, 7), F("vdst", w0, 0, 8), F("src0", w1, 0, 9), F("src1", w1, 9, 9), F("src2", w1, 18, 9)] + [
        F(f.arg, w0 if f.word == 0 else w1, f.lo, f.width, f.shift) for f in VOP3P_MODS
    ]


FAMILIES = {}


def fam(name, nwords, const, const_mask, fields, args, lit_srcs=(), extra=""):
    FAMILIES[name] = Family(name, nwords, const, fields, args, lit_srcs, extra)
    CONST_MASKS[name] = const_mask


fam(
    "SOP2",
    1,
    {0: 0x80000000},
    {0: 0xC0000000},
    [F("op", 0, 23, 7), F("sdst", 0, 16, 7), F("ssrc1", 0, 8, 8), F("ssrc0", 0, 0, 8)],
    ["op", "sdst", "ssrc0", "ssrc1"],
    ("ssrc0", "ssrc1"),
)
fam(
    "SOPK",
    1,
    {0: 0xB0000000},
    {0: 0xF0000000},
    [F("op", 0, 23, 5), F("sdst", 0, 16, 7), F("simm16", 0, 0, 16)],
    ["op", "sdst", "simm16"],
)
fam(
    "SOP1",
    1,
    {0: 0xBE800000},
    {0: 0xFF800000},
    [F("sdst", 0, 16, 7), F("op", 0, 8, 8), F("ssrc0", 0, 0, 8)],
    ["op", "sdst", "ssrc0"],
    ("ssrc0",),
)
fam(
    "SOPC",
    1,
    {0: 0xBF000000},
    {0: 0xFF800000},
    [F("op", 0, 16, 7), F("ssrc1", 0, 8, 8), F("ssrc0", 0, 0, 8)],
    ["op", "ssrc0", "ssrc1"],
    ("ssrc0", "ssrc1"),
)
fam("SOPP", 1, {0: 0xBF800000}, {0: 0xFF800000}, [F("op", 0, 16, 7), F("simm16", 0, 0, 16)], ["op", "simm16"])
fam(
    "SMEM",
    2,
    {0: 0xF4000000},
    {0: 0xFC000000},
    [
        F("flags", 0, 20, 1, 0),
        F("flags", 0, 21, 2, 1),
        F("flags", 0, 23, 3, 3),  # nv, scope, th
        F("op", 0, 13, 6),
        F("sdata", 0, 6, 7),
        F("sbase", 0, 0, 6, 1),
        F("soffset", 1, 25, 7),
        F("flags", 1, 24, 1, 15),
        F("ioffset", 1, 0, 24),
    ],  # scale_offset
    ["op", "sdata", "sbase", "ioffset", "soffset", "flags"],
)
fam(
    "VGLOBAL",
    3,
    {0: 0xEE000000},
    {0: 0xFF000000},
    [
        F("flags", 0, 7, 1, 0),
        F("saddr", 0, 0, 7),
        F("op", 0, 14, 8),
        F("vdata", 1, 23, 8),
        F("flags", 1, 20, 3, 3),
        F("flags", 1, 18, 2, 1),
        F("flags", 1, 16, 1, 15),
        F("vdst", 1, 0, 8),  # scale_offset
        F("offset", 2, 8, 24),
        F("vaddr", 2, 0, 8),
    ],
    ["op", "vdst", "vaddr", "vdata", "saddr", "offset", "flags"],
)
fam(
    "VBUFFER",
    3,
    {0: 0xC4000000},
    {0: 0xFF000000},
    [
        F("flags", 0, 7, 1, 0),
        F("soffset", 0, 0, 7),
        F("op", 0, 14, 8),
        F("flags", 1, 31, 1, 7),
        F("flags", 1, 30, 1, 6),
        F("flags", 1, 23, 7, 8),  # idxen, offen, format
        F("flags", 1, 20, 3, 3),
        F("flags", 1, 18, 2, 1),
        F("rsrc", 1, 9, 7),
        F("vdata", 1, 0, 8),
        F("offset", 2, 8, 24),
        F("vaddr", 2, 0, 8),
    ],
    ["op", "vdata", "vaddr", "rsrc", "soffset", "offset", "flags"],
)
fam(
    "VDS",
    2,
    {0: 0xD8000000},
    {0: 0xFC000000},
    [
        F("op", 0, 18, 8),
        F("offset1", 0, 8, 8),
        F("offset0", 0, 0, 8),
        F("vdst", 1, 24, 8),
        F("data1", 1, 16, 8),
        F("data0", 1, 8, 8),
        F("addr", 1, 0, 8),
    ],
    ["op", "vdst", "addr", "data0", "data1", "offset0", "offset1"],
)
fam(
    "VOP1",
    1,
    {0: 0x7E000000},
    {0: 0xFE000000},
    [F("vdst", 0, 17, 8), F("op", 0, 9, 8), F("src0", 0, 0, 9)],
    ["op", "vdst", "src0"],
    ("src0",),
)
fam(
    "VOP2",
    1,
    {0: 0x00000000},
    {0: 0x80000000},
    [F("op", 0, 25, 6), F("vdst", 0, 17, 8), F("vsrc1", 0, 9, 8), F("src0", 0, 0, 9)],
    ["op", "vdst", "src0", "vsrc1"],
    ("src0",),
)
fam(
    "VOPC",
    1,
    {0: 0x7C000000},
    {0: 0xFE000000},
    [F("op", 0, 17, 8), F("vsrc1", 0, 9, 8), F("src0", 0, 0, 9)],
    ["op", "src0", "vsrc1"],
    ("src0",),
)
fam(
    "VOP1_DPP",
    2,
    {0: 0x7E0000FA},
    {0: 0xFE0001FF},
    [F("vdst", 0, 17, 8), F("op", 0, 9, 8)] + dpp_word(1),
    ["op", "vdst", "vsrc0", "ctrl", "dflags"],
    extra="dpp",
)
fam(
    "VOP2_DPP",
    2,
    {0: 0x000000FA},
    {0: 0x800001FF},
    [F("op", 0, 25, 6), F("vdst", 0, 17, 8), F("vsrc1", 0, 9, 8)] + dpp_word(1),
    ["op", "vdst", "vsrc0", "vsrc1", "ctrl", "dflags"],
    extra="dpp",
)
fam(
    "VOP3",
    2,
    {0: 0xD4000000},
    {0: 0xFC000000},
    [F("op", 0, 16, 10), F("vdst", 0, 0, 8), F("src0", 1, 0, 9), F("src1", 1, 9, 9), F("src2", 1, 18, 9)] + VOP3_MODS,
    ["op", "vdst", "src0", "src1", "src2", "mods"],
    ("src0", "src1", "src2"),
)
fam(
    "VOP3SD",
    2,
    {0: 0xD4000000},
    {0: 0xFC000000},
    [
        F("op", 0, 16, 10),
        F("vdst", 0, 0, 8),
        F("sdst", 0, 8, 7),
        F("src0", 1, 0, 9),
        F("src1", 1, 9, 9),
        F("src2", 1, 18, 9),
    ]
    + VOP3SD_MODS,
    ["op", "vdst", "sdst", "src0", "src1", "src2", "mods"],
    ("src0", "src1", "src2"),
)
fam(
    "VOP3_DPP",
    3,
    {0: 0xD4000000, 1: 0xFA},
    {0: 0xFC000000, 1: 0x1FF},
    [F("op", 0, 16, 10), F("vdst", 0, 0, 8), F("src1", 1, 9, 9), F("src2", 1, 18, 9)] + VOP3_MODS + dpp_word(2),
    ["op", "vdst", "vsrc0", "src1", "src2", "mods", "ctrl", "dflags"],
    extra="dpp",
)
fam(
    "VOP3P",
    2,
    {0: 0xCC000000},
    {0: 0xFF800000},
    vop3p_fields(0, 1),
    ["op", "vdst", "src0", "src1", "src2", "mods"],
    ("src0", "src1", "src2"),
)
# v_wmma_scale*: a VOP3P "scale" prefix (op 0x35) carrying the two scale sources, then the
# VOP3P WMMA itself.  smods packs prefix word0[15:0] and prefix word1[31:27].
fam(
    "VOP3PX2",
    4,
    {0: 0xCC350000, 2: 0xCC000000},
    {0: 0xFFFF0000, 2: 0xFF800000},
    [
        F("smods", 0, 0, 16, 0),
        F("smods", 1, 27, 5, 16),
        F("ssrc2", 1, 18, 9),
        F("scale1", 1, 9, 9),
        F("scale0", 1, 0, 9),
    ]
    + vop3p_fields(2, 3),
    ["op", "vdst", "src0", "src1", "src2", "scale0", "scale1", "ssrc2", "mods", "smods"],
    ("src0", "src1", "src2", "scale0", "scale1"),
)
fam(
    "VOPD",
    2,
    {0: 0xC8000000},
    {0: 0xFC000000},
    [
        F("opx", 0, 22, 4),
        F("opy", 0, 17, 5),
        F("vsrc1x", 0, 9, 8),
        F("src0x", 0, 0, 9),
        F("vdstx", 1, 24, 8),
        F("vdsty", 1, 17, 7, 1),
        F("vsrc1y", 1, 9, 8),
        F("src0y", 1, 0, 9),
    ],
    ["opx", "vdstx", "src0x", "vsrc1x", "opy", "vdsty", "src0y", "vsrc1y"],
    ("src0x", "src0y"),
)
fam(
    "VOPD3",
    3,
    {0: 0xCF000000},
    {0: 0xFF000000},
    [
        F("opx", 0, 18, 6),
        F("opy", 0, 12, 6),
        F("src0x", 0, 0, 9),
        F("src2x", 1, 24, 8),
        F("src1x", 1, 16, 8),
        F("negy", 1, 12, 3),
        F("negx", 1, 9, 3),
        F("src0y", 1, 0, 9),
        F("vdsty", 2, 24, 8),
        F("src2y", 2, 16, 8),
        F("src1y", 2, 8, 8),
        F("vdstx", 2, 0, 8),
    ],
    ["opx", "vdstx", "src0x", "src1x", "src2x", "opy", "vdsty", "src0y", "src1y", "src2y", "negx", "negy"],
)
# tensor_load_to_lds: encoded with plasm's own G1250_TENSOR_LOAD_TO_LDS[_D4] macros.
fam(
    "TDM",
    3,
    {0: 0xD0710001, 1: 0x7C000000},
    {0: 0xFFFFFFFF, 1: 0xFF00FFFF},
    [F("flags", 1, 16, 8), F("d0", 2, 0, 7), F("d1", 2, 8, 7), F("d2", 2, 16, 7), F("d3", 2, 24, 7)],
    ["d0", "d1", "d2", "d3", "flags"],
)

VOP3SD_MN = {
    "v_add_co_ci_u32_e64",
    "v_sub_co_ci_u32_e64",
    "v_subrev_co_ci_u32_e64",
    "v_add_co_u32_e64",
    "v_sub_co_u32_e64",
    "v_subrev_co_u32_e64",
    "v_div_scale_f32",
    "v_div_scale_f64",
    "v_mad_co_u64_u32",
    "v_mad_co_i64_i32",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
}


def detect(words, mnemonic):
    w = words[0]
    if (w >> 25) == 0x3F:
        f = "VOP1"
    elif (w >> 25) == 0x3E:
        f = "VOPC"
    elif (w >> 31) == 0:
        f = "VOP2"
    elif (w >> 23) == 0x17D:
        f = "SOP1"
    elif (w >> 23) == 0x17E:
        f = "SOPC"
    elif (w >> 23) == 0x17F:
        f = "SOPP"
    elif (w >> 28) == 0xB:
        f = "SOPK"
    elif (w >> 30) == 0b10:
        f = "SOP2"
    elif (w >> 26) == 0b111101:
        f = "SMEM"
    elif (w >> 26) == 0b110101:
        f = "VOP3SD" if mnemonic in VOP3SD_MN else "VOP3"
        if f == "VOP3" and len(words) > 1 and (words[1] & 0x1FF) == 0xFA and mnemonic.endswith("_dpp"):
            f = "VOP3_DPP"
    elif (w >> 24) == 0xCC:
        f = "VOP3PX2" if ((w >> 16) & 0x7F) == 0x35 else "VOP3P"
    elif (w >> 24) == 0xCF:
        f = "VOPD3"
    elif (w >> 26) == 0b110010:
        f = "VOPD"
    elif (w >> 26) == 0b110110:
        f = "VDS"
    elif (w >> 24) == 0xEE:
        f = "VGLOBAL"
    elif (w >> 24) == 0xC4:
        f = "VBUFFER"
    elif (w >> 24) == 0xD0:
        f = "TDM"
    else:
        raise ValueError(f"unknown encoding {w:08x} ({mnemonic})")
    if f in ("VOP1", "VOP2", "VOPC"):
        s0 = w & 0x1FF
        if s0 in (0xE9, 0xEA):
            raise ValueError(f"DPP8 not supported yet ({mnemonic})")
        if s0 == 0xFA:
            if f == "VOPC":
                raise ValueError(f"VOPC DPP not supported yet ({mnemonic})")
            f += "_DPP"
    return FAMILIES[f]


def decode(words, mnemonic):
    """Return (family, args dict, n_literal_words). Raises if any bit is unaccounted for."""
    fm = detect(words, mnemonic)
    if len(words) < fm.nwords:
        raise ValueError(f"{mnemonic}: {len(words)} words < {fm.nwords} for {fm.name}")
    args = {a: 0 for a in fm.args}
    for f in fm.fields:
        args[f.arg] |= ((words[f.word] >> f.lo) & f.mask) << f.shift
    if fm.name == "VOPD":
        args["vdsty"] |= (args["vdstx"] & 1) ^ 1
    l32 = any(args[s] == 255 for s in fm.lit_srcs)
    l64 = any(args[s] == 254 for s in fm.lit_srcs)
    if l32 and l64:
        raise ValueError(f"{mnemonic}: both 32- and 64-bit literal sources")
    nlit = 2 if l64 else 1 if l32 else 0  # 254 = 64-bit literal (two dwords), 255 = 32-bit
    for wi in range(fm.nwords):
        rebuilt = fm.const.get(wi, 0)
        for f in fm.fields:
            if f.word == wi:
                rebuilt |= ((args[f.arg] >> f.shift) & f.mask) << f.lo
        if rebuilt != words[wi]:
            raise ValueError(
                f"{mnemonic} ({fm.name}): word{wi} {words[wi]:08x} != rebuilt {rebuilt:08x}"
                f" (uncovered bits {words[wi] & ~fm.covered(wi) & 0xFFFFFFFF:08x})"
            )
    return fm, args, nlit


def nasm_family_macro(fm):
    """NASM macro G1250_ENC_<family> taking fm.args (+ lit when the family has literal sources)."""
    idx = {a: i + 1 for i, a in enumerate(fm.args)}
    nparam = len(fm.args) + (1 if fm.lit_srcs else 0)
    lines = [f"%macro G1250_ENC_{fm.name} {nparam} ; {', '.join(fm.args)}" + (", lit" if fm.lit_srcs else "")]
    if fm.name == "VOPD":
        lines += [
            "%if (((%6) ^ (%2)) & 1) == 0",
            '  %error "VOPD: vdsty and vdstx must have opposite parity"',
            "%endif",
        ]
    for wi in range(fm.nwords):
        terms = [f"0x{fm.const.get(wi, 0):08X}"] if fm.const.get(wi, 0) else []
        for f in sorted((f for f in fm.fields if f.word == wi), key=lambda f: -f.lo):
            a = f"(%{idx[f.arg]})"
            if f.shift:
                a = f"({a} >> {f.shift})"
            t = f"({a} & 0x{f.mask:X})"
            terms.append(f"({t} << {f.lo})" if f.lo else t)
        lines.append(f"    dd ({' | '.join(terms) if terms else '0'})")
    if fm.lit_srcs:
        c64 = " || ".join(f"((%{idx[s]}) == 254)" for s in fm.lit_srcs)
        c32 = " || ".join(f"((%{idx[s]}) == 255)" for s in fm.lit_srcs)
        lines += [f"%if {c64}", f"    dq (%{nparam})", f"%elif {c32}", f"    dd (%{nparam})", "%endif"]
    lines.append("%endmacro")
    return "\n".join(lines)
