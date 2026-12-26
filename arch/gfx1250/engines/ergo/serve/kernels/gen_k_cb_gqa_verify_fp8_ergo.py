#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Generate k_cb_gqa_verify_fp8_ergo.asm: split-KV paged FP8 GQA for tiles of up to 8 rows
(DSpark verify, prefill tails, decode), one wave holding all 64 (8 heads x 8 queries) columns.
cld 12-19 (CPU-only bring-up: emulated, not yet run on a GPU).

Same 112 B kernarg ABI, grid (n_tiles * kv_heads * max(n_splits, 1) workgroups), split partition
(32-key chunks of [t_start_all & ~15, seq_pos + tile_m)), causal + window mask, O_part / ml_part
partials (empty split: m = -inf, l = 0) and n_splits == 0 fused BF16 output as
k_cb_gqa_pair_fp8_ergo.inc (read its header). Differences: block 32 (one wave a workgroup),
LDS = NST * 18944 B (NST = 3: 56832), 1024 VGPRs (one workgroup a SIMD, four a CU).

Schedule (64-key tiles; each KV byte read from HBM once per (tile, KV head, split)):
  K, V   TDM (tensor_load_to_lds) of each 16-token page (16 rows x 128 B at row stride kv_heads*128,
         64-bit address: no WIDE_POOL limit): 4 K + 4 V ops a tile into an NST-stage LDS ring, rows
         padded to 144 B, issued NST-1 tiles ahead. The split's last page uses tensor_dim1 = valid
         rows (TDM zero-fills the tail); pages past it are clamped to it (finite, masked). Tiles past
         the split end are still issued (clamped duplicates) so every wait count is static.
  scales per-token k / v f32 scales: two global_load_async_to_lds_b64 a tile (lane = page*8 + chunk).
  pages  block-table entries by s_load_b32, one tile ahead of their TDM.
  QK     S[key][col] = K . Q8 (A = K rows from LDS, ds_load_b128; B = Q8 resident): 4 column groups
         x 4 key blocks x 2 WMMA 16x16x64 FP8 = 32 WMMAs; keys along VGPRs, the 64 columns
         (head 2g + n/8, query n%8) along lanes, so P is the PV B operand with no data movement.
         K(t+1) is read from LDS during tile t; k scales multiply behind the QK WMMAs.
  PV     O^T[dim][col] += V^T . P8 (A = V^T via ds_load_tr8_b64, B = P8): 32 WMMAs; columns along
         lanes, so every per-column factor (alpha, p_scale) is a lane value (no broadcasts).
  softmax two halves a column group (max / m / alpha / FMA, then exp / l / P*v_scale / pv_max /
         E4M3 / O rescale); the exp half of group g runs interleaved with the first half of group
         g+1 (independent registers: two temporary sets), PV WMMAs of group g-1 spread through it.
  FP8 math is Muse's (Q per row E4M3 amax/440; S = (K8.Q8) q_scale k_scale in log2 units; P * v_scale
         per row E4M3 amax/440) except the online-softmax / P-quantization chunk is 64 keys
         (stock: 32): same accuracy against unquantized attention, ~0.3-1% rel L2 from stock's bits.
         O is kept in units of the current p_scale c: O_acc = O_acc (alpha c / p_scale) + P8.V8 (one
         packed multiply a pair, no PV temporaries); p_scale >= 2^-100 bounds O_acc.
         --pscale tile: one p_scale a tile, max(v_scale)/440 (p <= 1), saves the pv_max pass.
VGPR banks: 0 = DS / VMEM operands (K, V^T, scales, addresses), 1 = O (256), 2 = S, P8, softmax
temporaries, 3 = Q8, per-column state. Lowered with s_set_vgpr_msb (greedy lookahead; labels and
branches in mode 0), assembled by host llvm-mc (gfx1250), the lowering checked against
llvm-objdump's effective-VGPR annotations, emitted as dd words for nasm.
Hazards: va_vdst(0) before memory ops read VALU results, vm_vsrc(0) / xcnt(0) before address
VGPRs are rewritten, >= 1 VALU between a WMMA and a VALU reading its result (modelled by
exp/cdx_remeasure/for_cld_from_cdx/bench/emu_verify.py, which also emulates the stream on CPU).

Usage: gen_k_cb_gqa_verify_fp8_ergo.py [-o out.asm] [--nst N] [--pscale column|tile]
       [--listing out.s] [--dump-virtual out.virt]
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("-o", "--out", default=str(Path(__file__).resolve().parent / "k_cb_gqa_verify_fp8_ergo.asm"))
ap.add_argument("--nst", type=int, default=3, help="LDS ring stages (2..4)")
ap.add_argument(
    "--pscale",
    choices=("column", "tile"),
    default="column",
    help="P quantization scale: column = Muse (per column pv_max / 440, a tile); tile = shared "
    "max(v_scale of the tile) / 440 (p <= 1 bound; saves the per-column pv_max pass)",
)
ap.add_argument("--listing", default=None, help="also write the LLVM-syntax listing here")
ap.add_argument("--llvm", default=os.environ.get("LLVM_BIN", "/opt/rocm/llvm/bin"))
ap.add_argument(
    "--dump-virtual", default=None, help="write the instruction stream with unlowered VGPR numbers (emulator input)"
)
args = ap.parse_args()

NST = args.nst
TILE_PS = args.pscale == "tile"
assert 2 <= NST <= 4
ROW = 144  # LDS row: 128 B + 16 B pad (conflict-free ds_load_b128 / ds_load_tr8_b64)
K_OFF, V_OFF, SC_OFF = 0, 64 * ROW, 128 * ROW
STAGE = SC_OFF + 512  # + 4 pages x 16 f32 k scales, then v scales
LDS = NST * STAGE
assert 4 * LDS <= 327680, LDS  # four one-wave workgroups a CU
PAGE_ROWS = 16 * ROW  # 2304

# ---------------------------------------------------------------- VGPR map
V_LANE, V_KL, V_VL, V_SL, V_K, V_V, V_S, V_AOFF, V_ALK, V_ALV, V_C8, V_L8, V_N, V_LH, V_T0, V_T1 = range(16)
KOP = 16  # K operand, key block kb: 16 + 16 kb (+0 dims [64h, +32), +8 dims [64h+32, +32))
VOP = 80  # V^T operand, dim block dt: 80 + 8 dt (pair kb at +2 kb)
KSC = 144  # k scales, key block kb: 144 + 8 kb (VGPR i = key 16 kb + 8 h + i)
VSC = 176
V_ST, V_ST2, V_LH8, V_QA = 208, 209, 210, 211
V_ML = 212  # pair (m, l) for the ml stores
V_B0 = 214  # bank-0 temps 214..223
V_VM, V_PST, V_RPS, V_IVT = 216, 218, 220, 222  # --pscale tile: v_scale max, p_scale, 1/p_scale, 440/max
O = 256  # O[g][dt] = 256 + 64 g + 8 dt; VGPR i = dim 16 dt + 8 h + i of column (lane)
S = 512  # S[g][kb] = 512 + 32 g + 8 kb; VGPR i = key 16 kb + 8 h + i
P8 = 640  # P8[g] = 640 + 8 g
QS = 736  # q scale, pair 736 + 2 g (bank 2: broadcast operand of the S-bank FMA)
Q8 = 768  # Q8[g] = 768 + 16 g (bank 3: only a WMMA operand)
M_, LP, C_ = 832, 840, 848  # per-group pairs (+2 g): running max, lane-partial l, p scale
SPAN, LO, QP, HI = 864, 865, 866, 867
E = 868  # mask key offsets E[kb][i] = 868 + 8 kb + i


class TSet:
    """Temporaries of one softmax pipeline slot: groups g and g+2 share set g % 2, so the
    second half of group g (exps...) can interleave with the first half of group g+1.
    Operands that meet S in the same instruction sit in bank 2 with it (fewer s_set_vgpr_msb)."""

    def __init__(self, tbase, tsbase, b2, b3):
        self.T = tbase  # max-tree temporaries, reduced in place (11; the prologue uses 22)
        self.TS = tsbase  # sum-tree pairs, reduced in place (8 pairs)
        self.MN, self.IV = b2, b2 + 2  # pairs (broadcast operands)
        self.TA, self.TB, self.TC, self.TX = (b2 + 4 + i for i in range(4))
        self.AL, self.FAC, self.PS = b3, b3 + 2, b3 + 4


TSETS = [TSet(672, 688, 748, 900), TSet(704, 720, 756, 906)]
T = TSETS[0].T  # prologue temporaries
MN, AL, FAC, IV, PS = TSETS[0].MN, TSETS[0].AL, TSETS[0].FAC, TSETS[0].IV, TSETS[0].PS
TA, TB, TC, TX = TSETS[0].TA, TSETS[0].TB, TSETS[0].TC, TSETS[0].TX

# ---------------------------------------------------------------- SGPR map (stock numbering where shared)
# s[4:5] O_part, s[6:7] q_rot, s[8:9] k_pool (+kvh*128, hi | TDM type), s[10:11] v_pool, s[12:13] ml_part,
# s14 max_pages_req, s15 n_tiles, s16 window, s17 q_heads, s18 kv_heads, s19 page_idx_mask, s20 tok_base,
# s21 kvh, s22 first q head (kvh*8), s23 tile_m, s24 t_cur, s25 scale page stride, s41 page bytes,
# s[42:43] block-table row, s47 q_pos_min, s49 my_t_end, s51 window start of the last query,
# s60 M_total, s61 n_splits, s62 split, s[64:65] k_scale_pool(+kvh*64), s[66:67] v_scale_pool, s68 fused,
# s70 kv_stride, s71 my_t_start, s72 tiles, s73 t, s74 last page, s75 last rows << 16, s[76:77] permlanex16
# selectors, s78 stage of t, s79 stage(t) + SC_OFF, s69 stage(t) + V_OFF, s63 stage(t+1), s100 stage(u),
# s50 stage(u) + SC_OFF, s99 first page of the issue tile u, s[80:83] its pages, s[84:87] TDM D0,
# s[88:95] TDM D1, s[96:98] lane masks, s104 min(q_pos_min + 1, my_t_end), s105 window or 0x7fffffff.

out = []


def raw(s):
    out.append(("raw", s))


def label(n):
    out.append(("label", n))


def br(s):
    out.append(("br", s))


SLOTS = {"a": 0, "b": 2, "c": 4, "d": 6}  # s_set_vgpr_msb fields: src0, src1, src2, dst


def slot_of(fmt, name):
    """VALU: the msb field follows the operand position (dst, src0, src1, src2) whatever the
    placeholder name; memory instructions: the name (d = vdst, a = address, b = store data)."""
    if not fmt.startswith("v_"):
        return SLOTS[name]
    args = fmt.split(" ", 1)[1]
    pos = [p.strip() for p in re.split(r",(?![^\[]*\])", args)]
    for i, p_ in enumerate(pos):
        if "{" + name + "}" in p_:
            return (6, 0, 2, 4)[i]
    raise KeyError(name)


def I(fmt, allzero=False, **ops):
    out.append(("ins", fmt, ops, allzero))


def vr(x):
    r, n = x if isinstance(x, tuple) else (x, 1)
    lo = r & 255
    assert (r >> 8) == ((r + n - 1) >> 8), f"range crosses a bank: v{r} x {n}"
    return f"v{lo}" if n == 1 else f"v[{lo}:{lo + n - 1}]"


def needs(it):
    """{msb field shift: bank} required by instruction item it."""
    _, fmt, ops, allzero = it
    if allzero:
        return {0: 0, 2: 0, 4: 0, 6: 0}
    need = {}
    for name, x in ops.items():
        r = x[0] if isinstance(x, tuple) else x
        sh = slot_of(fmt, name)
        assert need.get(sh, r >> 8) == r >> 8, (fmt, ops)
        need[sh] = r >> 8
    return need


def lower():
    """Insert s_set_vgpr_msb. On a switch, unconstrained fields take the banks the following
    instructions need (greedy lookahead), so runs of mixed-bank code need fewer switches.
    Labels and branches are reached / left in mode 0."""
    lines = []
    mode = 0
    reqs = [needs(it) if it[0] == "ins" else None for it in out]

    def setm(m):
        nonlocal mode
        if m != mode:
            lines.append(f"s_set_vgpr_msb 0x{(mode << 8) | m:x}")
            mode = m

    def fits(m, need):
        return all(((m >> sh) & 3) == b for sh, b in need.items())

    for idx, it in enumerate(out):
        k = it[0]
        if k == "raw":
            lines.append(it[1])
        elif k == "label":
            setm(0)
            lines.append(f"{it[1]}:")
        elif k == "br":
            setm(0)
            lines.append(it[1])
        else:
            need = reqs[idx]
            if not fits(mode, need):
                acc = dict(need)
                for j in range(idx + 1, len(out)):
                    if out[j][0] in ("label", "br"):
                        break
                    if out[j][0] != "ins":
                        continue
                    nj = reqs[j]
                    if any(acc.get(sh, b) != b for sh, b in nj.items()):
                        break
                    acc.update(nj)
                m = mode
                for sh, b in acc.items():
                    m = (m & ~(3 << sh)) | (b << sh)
                setm(m)
            _, fmt, ops, _ = it
            lines.append(fmt.format(**{n: vr(x) for n, x in ops.items()}))
    setm(0)
    return lines


# ---------------------------------------------------------------- helpers
def pk_mul(d, a, b, mods=""):
    I("v_pk_mul_f32 {d}, {a}, {b}" + mods, d=(d, 2), a=(a, 2), b=(b, 2))


def wmma(d, a, b, acc):
    if acc:
        I("v_wmma_f32_16x16x64_fp8_fp8 {d}, {a}, {b}, {c}", d=(d, 8), a=(a, 8), b=(b, 8), c=(d, 8))
    else:
        I("v_wmma_f32_16x16x64_fp8_fp8 {d}, {a}, {b}, 0", d=(d, 8), a=(a, 8), b=(b, 8))


def max_tree(vals, dst, tbase=None):
    """max over vals -> dst (bank 3); max3 first."""
    T_ = T if tbase is None else tbase
    cur = list(vals)
    while len(cur) > 1:
        nxt, i, ti = [], 0, 0  # in place: output k overwrites a temporary already consumed
        last_level = len(cur) <= 3
        while i < len(cur):
            rem = len(cur) - i
            t = dst if last_level else T_ + ti
            if rem >= 3:
                I("v_max3_num_f32 {d}, {a}, {b}, {c}", d=t, a=cur[i], b=cur[i + 1], c=cur[i + 2])
                i += 3
            elif rem == 2:
                I("v_max_num_f32 {d}, {a}, {b}", d=t, a=cur[i], b=cur[i + 1])
                i += 2
            else:
                nxt.append(cur[i])
                i += 1
                continue
            ti += 1
            nxt.append(t)
        cur = nxt
    assert cur == [dst]


def sum_tree(pairs, dst, tsbase):
    """sum of the f32 pairs -> dst (pk_add tree reduced in place, then one add)."""
    cur = list(pairs)
    while len(cur) > 1:
        nxt, ti = [], 0
        for i in range(0, len(cur) - 1, 2):
            t = tsbase + 2 * ti
            ti += 1  # noqa: SIM113
            I("v_pk_add_f32 {d}, {a}, {b}", d=(t, 2), a=(cur[i], 2), b=(cur[i + 1], 2))
            nxt.append(t)
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur = nxt
    I("v_add_f32 {d}, {a}, {b}", d=dst, a=cur[0], b=cur[0] + 1)


def x16_max(r, tx=None):
    tx = TX if tx is None else tx
    I("v_permlanex16_b32 {d}, {a}, s76, s77", d=tx, a=r)
    I("v_max_num_f32 {d}, {a}, {b}", d=r, a=r, b=tx)


def capture(fn, *a):
    global out
    saved, out = out, []
    fn(*a)
    res, out = out, saved
    return res


def merge(valu, wm, group=2):
    """Spread the WMMAs of wm (in runs of group, fewer s_set_vgpr_msb) through the VALU stream valu."""
    if not wm:
        out.extend(valu)
        return
    groups = [wm[i : i + group] for i in range(0, len(wm), group)]
    n = len(groups)
    pos = [((k + 1) * len(valu)) // (n + 1) for k in range(n)]
    k = 0
    for i, ins in enumerate(valu):
        out.append(ins)
        while k < n and pos[k] == i:
            out.extend(groups[k])
            k += 1
    for gr in groups[k:]:
        out.extend(gr)


def SMA(g, bnd):
    """Softmax of column group g, first half: mask, tile max, m / alpha, p argument (S * q_scale - m)."""
    t = TSETS[g % 2]
    Sg = S + 32 * g
    els = [Sg + 8 * kb + i for kb in range(4) for i in range(8)]
    prs = [Sg + 8 * kb + 2 * j for kb in range(4) for j in range(4)]
    if bnd:
        for kb in range(4):
            for i in range(8):
                I("v_cmp_gt_u32 vcc_lo, {a}, {b}", a=SPAN, b=E + 8 * kb + i)
                I("v_cndmask_b32 {d}, 0xff800000, {b}, vcc_lo", d=Sg + 8 * kb + i, b=Sg + 8 * kb + i)
    max_tree(els, t.TA, t.T)
    x16_max(t.TA, t.TX)
    I("v_mul_f32 {d}, {a}, {b}", d=t.TA, a=QS + 2 * g, b=t.TA)  # tile max in log2 units
    I("v_max_num_f32 {d}, {a}, {b}", d=t.MN, a=M_ + 2 * g, b=t.TA)
    I("v_sub_f32 {d}, {a}, {b}", d=t.TB, a=M_ + 2 * g, b=t.MN)
    I("v_exp_f32 {d}, {a}", d=t.AL, a=t.TB)  # alpha
    I("v_mov_b32 {d}, {a}", d=M_ + 2 * g, a=t.MN)
    for p in prs:  # S * q_scale - m
        I(
            "v_pk_fma_f32 {d}, {a}, {b}, {c} op_sel_hi:[1,0,0] neg_lo:[0,0,1] neg_hi:[0,0,1]",
            d=(p, 2),
            a=(p, 2),
            b=(QS + 2 * g, 2),
            c=(t.MN, 2),
        )


def TILE_PSCALE():
    """--pscale tile: p_scale = max(v_scale of the tile) / 440 for every column (p <= 1), and
    VSC *= 440 / max in place, so P8 = E4M3(p * VSC) (one multiply a pair, no pv_max pass)."""
    max_tree([VSC + 8 * kb + i for kb in range(4) for i in range(8)], V_VM, TSETS[1].T)
    x16_max(V_VM, TX)
    I("v_mul_f32 {d}, 0x3b14f209, {b}", d=V_PST, b=V_VM)
    I("v_max_num_f32 {d}, 0xd800000, {b}", d=V_PST, b=V_PST)  # >= 2^-100
    I("v_rcp_f32 {d}, {a}", d=V_IVT, a=V_VM)
    I("v_mul_f32 {d}, 0x43dc0000, {b}", d=V_IVT, b=V_IVT)
    I("v_min_num_f32 {d}, 0x71800000, {b}", d=V_IVT, b=V_IVT)  # <= 2^100
    I("v_rcp_f32 {d}, {a}", d=V_RPS, a=V_PST)
    for kb in range(4):
        for j in range(4):
            r = VSC + 8 * kb + 2 * j
            pk_mul(r, V_IVT, r, " op_sel_hi:[0,1]")


def SMB(g):
    """Second half: p = exp2(.), l, P * v_scale, per-column E4M3 p_scale, P8[g], O[g] *= alpha c / p_scale."""
    t = TSETS[g % 2]
    Sg = S + 32 * g
    els = [Sg + 8 * kb + i for kb in range(4) for i in range(8)]
    prs = [Sg + 8 * kb + 2 * j for kb in range(4) for j in range(4)]
    for e in els:
        I("v_exp_f32 {d}, {a}", d=e, a=e)
    sum_tree(prs, t.TB, t.TS)
    I("v_fma_f32 {d}, {a}, {b}, {c}", d=LP + 2 * g, a=LP + 2 * g, b=t.AL, c=t.TB)
    if TILE_PS:
        for kb in range(4):
            for j in range(4):
                pk_mul(Sg + 8 * kb + 2 * j, Sg + 8 * kb + 2 * j, VSC + 8 * kb + 2 * j)
        I("v_mul_f32 {d}, {a}, {b}", d=t.TB, a=t.AL, b=V_RPS)
        I("v_mul_f32 {d}, {a}, {b}", d=t.FAC, a=C_ + 2 * g, b=t.TB)  # alpha c / p_scale
        I("v_mov_b32 {d}, {a}", d=C_ + 2 * g, a=V_PST)
        cvt_and_rescale(g, t)
        return
    for kb in range(4):
        for j in range(4):
            pk_mul(Sg + 8 * kb + 2 * j, Sg + 8 * kb + 2 * j, VSC + 8 * kb + 2 * j)
    max_tree(els, t.TC, t.T)
    x16_max(t.TC, t.TX)  # pv_max
    I("v_mul_f32 {d}, 0x3b14f209, {b}", d=t.PS, b=t.TC)  # p_scale = pv_max / 440
    I("v_max_num_f32 {d}, 0xd800000, {b}", d=t.PS, b=t.PS)  # >= 2^-100
    I("v_rcp_f32 {d}, {a}", d=t.IV, a=t.TC)
    I("v_mul_f32 {d}, 0x43dc0000, {b}", d=t.IV, b=t.IV)  # 440 / pv_max
    I("v_min_num_f32 {d}, 0x71800000, {b}", d=t.IV, b=t.IV)  # <= 2^100
    I("v_rcp_f32 {d}, {a}", d=t.TB, a=t.PS)
    I("v_mul_f32 {d}, {a}, {b}", d=t.TB, a=t.AL, b=t.TB)
    I("v_mul_f32 {d}, {a}, {b}", d=t.FAC, a=C_ + 2 * g, b=t.TB)  # alpha c / p_scale
    I("v_mov_b32 {d}, {a}", d=C_ + 2 * g, a=t.PS)
    for p in prs:
        pk_mul(p, t.IV, p, " op_sel_hi:[0,1]")
    cvt_and_rescale(g, t)


def cvt_and_rescale(g, t):
    Sg = S + 32 * g
    for kb in range(4):
        d = P8 + 8 * g + 2 * kb
        e0 = Sg + 8 * kb
        I("v_cvt_pk_fp8_f32 {d}, {a}, {b}", d=d, a=e0, b=e0 + 1)
        I("v_cvt_pk_fp8_f32 {d}, {a}, {b} op_sel:[0,0,1]", d=d, a=e0 + 2, b=e0 + 3)
        I("v_cvt_pk_fp8_f32 {d}, {a}, {b}", d=d + 1, a=e0 + 4, b=e0 + 5)
        I("v_cvt_pk_fp8_f32 {d}, {a}, {b} op_sel:[0,0,1]", d=d + 1, a=e0 + 6, b=e0 + 7)
    for dt in range(8):
        for j in range(4):
            r = O + 64 * g + 8 * dt + 2 * j
            pk_mul(r, t.FAC, r, " op_sel_hi:[0,1]")


def interleave(a, b, run=2):
    """Alternate runs of two independent instruction streams (b's exps hide behind a's VALU)."""
    res, i, j = [], 0, 0
    while i < len(a) or j < len(b):
        res.extend(a[i : i + run])
        i += run
        res.extend(b[j : j + run])
        j += run
    return res


def KSCMUL(g):
    """S[g] *= k_scale (per key = per VGPR)."""
    Sg = S + 32 * g
    for kb in range(4):
        for j in range(4):
            pk_mul(Sg + 8 * kb + 2 * j, Sg + 8 * kb + 2 * j, KSC + 8 * kb + 2 * j)


def QK(g):
    for kb in range(4):
        wmma(S + 32 * g + 8 * kb, KOP + 16 * kb, Q8 + 16 * g, False)
        wmma(S + 32 * g + 8 * kb, KOP + 16 * kb + 8, Q8 + 16 * g + 8, True)


def PV(g):
    for dt in range(8):
        wmma(O + 64 * g + 8 * dt, VOP + 8 * dt, P8 + 8 * g, True)


def lookups():
    """s_load the (clamped) block-table entries of the 4 pages starting at page s99 -> s[80:83]."""
    for j in range(4):
        raw(f"s_add_co_u32 s{26 + j}, s99, {j}")
        raw(f"s_min_u32 s{26 + j}, s{26 + j}, s74")
        raw(f"s_and_b32 s{26 + j}, s{26 + j}, s19")
        raw(f"s_lshl_b32 s{26 + j}, s{26 + j}, 2")
        raw(f"s_load_b32 s{80 + j}, s[42:43], s{26 + j}")


def issue():
    """TDM K/V pages and async scales of the tile whose first page is s99 into stage s100."""
    raw("s_wait_kmcnt 0x0")
    for j in range(4):
        p = 80 + j
        raw(f"s_mul_i32 s{26 + j}, s{p}, s41")
        raw(f"s_mul_hi_u32 s{32 + j}, s{p}, s41")
        raw(f"s_add_co_u32 s103, s99, {j}")
        raw("s_cmp_ge_u32 s103, s74")
        raw(f"s_cselect_b32 s{36 + j}, s75, 0x100000")
        raw(f"s_mul_i32 s{52 + j}, s{p}, s25")
    for base, off in ((8, K_OFF), (10, V_OFF)):
        for j in range(4):
            raw(f"s_add_co_u32 s86, s{base}, s{26 + j}")
            raw(f"s_add_co_ci_u32 s87, s{base + 1}, s{32 + j}")
            raw(f"s_add_co_u32 s85, s100, {off + PAGE_ROWS * j}")
            raw(f"s_mov_b32 s90, s{36 + j}")
            raw("tensor_load_to_lds s[84:87], s[88:95]")
    raw("s_wait_xcnt 0x0")
    raw("s_wait_alu 0xff83")
    I("v_mov_b32 {d}, s52", d=V_AOFF)
    I("v_cndmask_b32_e64 {d}, {a}, s53, s96", d=V_AOFF, a=V_AOFF)
    I("v_cndmask_b32_e64 {d}, {a}, s54, s97", d=V_AOFF, a=V_AOFF)
    I("v_cndmask_b32_e64 {d}, {a}, s55, s98", d=V_AOFF, a=V_AOFF)
    I("v_add_nc_u32 {d}, {a}, {b}", d=V_AOFF, a=V_AOFF, b=V_C8)
    I("v_add_nc_u32 {d}, s50, {b}", d=V_ALK, b=V_L8)
    I("v_add_nc_u32 {d}, 0x100, {b}", d=V_ALV, b=V_ALK)
    raw("s_wait_alu 0xf9f")
    I("global_load_async_to_lds_b64 {d}, {a}, s[64:65]", allzero=True, d=V_ALK, a=V_AOFF)
    I("global_load_async_to_lds_b64 {d}, {a}, s[66:67]", allzero=True, d=V_ALV, a=V_AOFF)


def stage_regs():
    """From s78 (= t % NST): s79, s69 (stage t), s63 (stage t+1), s100, s50 (stage t+NST-1)."""
    raw(f"s_mul_i32 s101, s78, {STAGE}")
    raw(f"s_add_co_u32 s79, s101, {SC_OFF}")
    raw(f"s_add_co_u32 s69, s101, {V_OFF}")
    raw("s_add_co_u32 s102, s78, 1")
    raw(f"s_cmp_eq_u32 s102, {NST}")
    raw("s_cselect_b32 s102, 0, s102")  # (t+1) % NST
    raw(f"s_mul_i32 s63, s102, {STAGE}")
    raw(f"s_add_co_u32 s103, s78, {NST - 1}")
    raw(f"s_cmp_ge_u32 s103, {NST}")
    raw("s_cselect_b32 s101, 1, 0")
    raw(f"s_mul_i32 s101, s101, {NST}")
    raw("s_sub_co_u32 s103, s103, s101")  # (t+NST-1) % NST
    raw(f"s_mul_i32 s100, s103, {STAGE}")
    raw(f"s_add_co_u32 s50, s100, {SC_OFF}")


def load_kop(addr_sgpr):
    raw("s_wait_alu 0xff83")
    I(f"v_add_nc_u32 {{d}}, {addr_sgpr}, {{b}}", d=V_K, b=V_KL)
    raw("s_wait_alu 0xf9f")
    for kb in range(4):
        for q in range(4):
            I(f"ds_load_b128 {{d}}, {{a}} offset:{PAGE_ROWS * kb + 16 * q}", d=(KOP + 16 * kb + 4 * q, 4), a=V_K)


def tile_body(bnd, tag):
    stage_regs()
    # scales of tile t (async loads issued NST-1 tiles ago)
    raw(f"s_wait_asynccnt {2 * (NST - 2)}")
    raw("s_wait_alu 0xff83")
    I("v_add_nc_u32 {d}, s79, {b}", d=V_S, b=V_SL)
    raw("s_wait_alu 0xf9f")
    for base, off in ((KSC, 0), (VSC, 256)):
        for kb in range(4):
            for q in range(2):
                I(f"ds_load_b128 {{d}}, {{a}} offset:{off + 64 * kb + 16 * q}", d=(base + 8 * kb + 4 * q, 4), a=V_S)
    # TDM + scales of tile u = t + NST - 1, then the page lookups of tile u + 1
    issue()
    raw("s_add_co_u32 s99, s99, 4")
    lookups()
    # QK (K of tile t was loaded during tile t-1), k scales applied group by group behind it
    raw("s_wait_dscnt 0x10")
    QK(0)
    raw("s_wait_dscnt 0x8")  # k scales
    for g in range(1, 4):
        merge(capture(KSCMUL, g - 1), capture(QK, g), group=4)
    KSCMUL(3)
    # V^T of tile t
    raw("s_wait_alu 0xff83")
    I("v_add_nc_u32 {d}, s69, {b}", d=V_V, b=V_VL)
    raw("s_wait_alu 0xf9f")
    for dt in range(8):
        for kb in range(4):
            I(f"ds_load_tr8_b64 {{d}}, {{a}} offset:{PAGE_ROWS * kb + 16 * dt}", d=(VOP + 8 * dt + 2 * kb, 2), a=V_V)
    if bnd:
        # E[kb][i] = key - lo(column); zero v scales of keys >= my_t_end
        I("v_add_nc_u32 {d}, s24, {b}", d=TA, b=V_LH8)
        I("v_sub_nc_u32 {d}, {a}, {b}", d=TA, a=TA, b=LO)
        for kb in range(4):
            for i in range(8):
                I(f"v_add_nc_u32 {{d}}, {16 * kb + i}, {{b}}", d=E + 8 * kb + i, b=TA)
        raw("s_sub_co_u32 s101, s49, s24")
        raw("s_wait_dscnt 0x20")
        for kb in range(4):
            for i in range(8):
                I(f"v_add_nc_u32 {{d}}, {16 * kb + i}, {{b}}", d=TB, b=V_LH8)
                I("v_cmp_gt_i32 vcc_lo, s101, {b}", b=TB)
                I("v_cndmask_b32 {d}, 0, {b}, vcc_lo", d=VSC + 8 * kb + i, b=VSC + 8 * kb + i)
    SMA(0, bnd)
    raw("s_wait_dscnt 0x20")  # v scales
    if TILE_PS:
        TILE_PSCALE()
    out.extend(interleave(capture(SMB, 0), capture(SMA, 1, bnd)))
    raw("s_wait_dscnt 0x0")  # V^T of tile t
    merge(interleave(capture(SMB, 1), capture(SMA, 2, bnd)), capture(PV, 0), group=4)
    merge(interleave(capture(SMB, 2), capture(SMA, 3, bnd)), capture(PV, 1), group=4)
    # K of tile t+1 (its TDM is the oldest outstanding)
    raw(f"s_wait_tensorcnt {8 * (NST - 2)}")
    load_kop("s63")
    merge(capture(SMB, 3), capture(PV, 2), group=4)
    PV(3)


# ================================================================ program
raw("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1")
raw("s_mov_b32 s2, ttmp9")
raw("s_load_b256 s[4:11], s[0:1], 0x0")
raw("s_load_b256 s[12:19], s[0:1], 0x20")
raw("s_load_b64 s[60:61], s[0:1], 0x40")
raw("s_load_b64 s[42:43], s[0:1], 0x48")
raw("s_load_b64 s[52:53], s[0:1], 0x50")
raw("s_load_b128 s[64:67], s[0:1], 0x58")
raw("s_wait_kmcnt 0x0")
raw("s_mov_b32 s68, 0")
raw("s_cmp_eq_u32 s61, 0")
br("s_cbranch_scc0 L_ns_nonzero")
raw("s_mov_b32 s68, 1")
raw("s_mov_b32 s61, 1")
label("L_ns_nonzero")
# tgid -> split s62, rest s21 (port of the stock decomposition)
raw("s_sub_co_u32 s30, s61, 1")
raw("s_and_b32 s31, s61, s30")
raw("s_cmp_eq_u32 s31, 0")
br("s_cbranch_scc0 L_div_sp_slow")
raw("s_mov_b32 s31, 0")
raw("s_mov_b32 s21, s61")
label("L_sp_log_lp")
raw("s_cmp_ge_u32 s21, 2")
br("s_cbranch_scc0 L_sp_log_done")
raw("s_lshr_b32 s21, s21, 1")
raw("s_add_co_u32 s31, s31, 1")
br("s_branch L_sp_log_lp")
label("L_sp_log_done")
raw("s_lshr_b32 s21, s2, s31")
raw("s_and_b32 s62, s2, s30")
br("s_branch L_div_sp_done")
label("L_div_sp_slow")
raw("s_mov_b32 s21, 0")
raw("s_mov_b32 s62, s2")
raw("s_lshl_b32 s30, s61, 4")
label("L_div_sp_lp16")
raw("s_cmp_lt_u32 s62, s30")
br("s_cbranch_scc1 L_div_sp_lp")
raw("s_sub_co_u32 s62, s62, s30")
raw("s_add_co_u32 s21, s21, 16")
br("s_branch L_div_sp_lp16")
label("L_div_sp_lp")
raw("s_cmp_lt_u32 s62, s61")
br("s_cbranch_scc1 L_div_sp_done")
raw("s_sub_co_u32 s62, s62, s61")
raw("s_add_co_u32 s21, s21, 1")
br("s_branch L_div_sp_lp")
label("L_div_sp_done")
raw("s_cmp_eq_u32 s18, 4")
br("s_cbranch_scc0 L_chk_kv2")
raw("s_lshr_b32 s20, s21, 2")
raw("s_and_b32 s21, s21, 3")
br("s_branch L_div_done")
label("L_chk_kv2")
raw("s_cmp_eq_u32 s18, 2")
br("s_cbranch_scc0 L_div_kv_slow")
raw("s_lshr_b32 s20, s21, 1")
raw("s_and_b32 s21, s21, 1")
br("s_branch L_div_done")
label("L_div_kv_slow")
raw("s_mov_b32 s20, 0")
label("L_div_lp")
raw("s_cmp_lt_u32 s21, s18")
br("s_cbranch_scc1 L_div_done")
raw("s_sub_co_u32 s21, s21, s18")
raw("s_add_co_u32 s20, s20, 1")
br("s_branch L_div_lp")
label("L_div_done")
raw("s_cmp_lt_u32 s20, s15")
br("s_cbranch_scc1 L_tile_ok")
raw("s_endpgm")
label("L_tile_ok")
raw("s_lshl_b32 s30, s20, 4")
raw("s_add_co_u32 s52, s52, s30")
raw("s_add_co_ci_u32 s53, s53, 0")
raw("s_load_b128 s[56:59], s[52:53], 0x0")
raw("s_wait_kmcnt 0x0")
raw("s_mul_i32 s30, s58, s14")
raw("s_lshl_b32 s30, s30, 2")
raw("s_add_co_u32 s42, s42, s30")
raw("s_add_co_ci_u32 s43, s43, 0")
raw("s_mov_b32 s20, s56")  # tok_base
raw("s_mov_b32 s23, s59")  # tile_m
raw("s_mov_b32 s47, s57")  # q_pos_min
raw("s_add_co_u32 s49, s47, s23")  # t_max_end
raw("s_cmp_eq_u32 s23, 0")
br("s_cbranch_scc0 L_tile_m_ok")
raw("s_endpgm")
label("L_tile_m_ok")
raw("s_lshl_b32 s22, s21, 3")  # first q head
raw("s_lshl_b32 s25, s18, 6")  # scale page stride
raw("s_lshl_b32 s70, s18, 7")  # kv_stride
raw("s_lshl_b32 s41, s18, 11")  # page bytes
raw("s_mov_b32 s76, 0x76543210")
raw("s_mov_b32 s77, 0xfedcba98")
# window bounds: s48 = window start of the first query, s51 = of the last query
raw("s_mov_b32 s48, 0")
raw("s_mov_b32 s51, 0")
raw("s_cmp_eq_u32 s16, 0")
br("s_cbranch_scc1 L_win_done")
raw("s_add_co_u32 s31, s47, 1")
raw("s_cmp_lt_u32 s16, s31")
br("s_cbranch_scc0 L_chk_max_sw")
raw("s_sub_co_u32 s48, s31, s16")
label("L_chk_max_sw")
raw("s_cmp_lt_u32 s16, s49")
br("s_cbranch_scc0 L_win_done")
raw("s_sub_co_u32 s51, s49, s16")
label("L_win_done")
raw("s_and_b32 s24, s48, 0xfffffff0")  # t_start_all
# partition into 32-key chunks: cps (s31) = ceil(n_chunks / n_splits)
raw("s_sub_co_u32 s30, s49, s24")
raw("s_add_co_u32 s30, s30, 31")
raw("s_lshr_b32 s30, s30, 5")
raw("s_add_co_u32 s30, s30, s61")
raw("s_sub_co_u32 s30, s30, 1")
raw("s_sub_co_u32 s34, s61, 1")
raw("s_and_b32 s35, s61, s34")
raw("s_cmp_eq_u32 s35, 0")
br("s_cbranch_scc0 L_div_ch_slow")
raw("s_mov_b32 s35, 0")
raw("s_mov_b32 s31, s61")
label("L_ch_log_lp")
raw("s_cmp_ge_u32 s31, 2")
br("s_cbranch_scc0 L_ch_log_done")
raw("s_lshr_b32 s31, s31, 1")
raw("s_add_co_u32 s35, s35, 1")
br("s_branch L_ch_log_lp")
label("L_ch_log_done")
raw("s_lshr_b32 s31, s30, s35")
br("s_branch L_div_ch_done")
label("L_div_ch_slow")
raw("s_mov_b32 s31, 0")
raw("s_lshl_b32 s34, s61, 4")
label("L_div_ch_lp16")
raw("s_cmp_lt_u32 s30, s34")
br("s_cbranch_scc1 L_div_ch_lp")
raw("s_sub_co_u32 s30, s30, s34")
raw("s_add_co_u32 s31, s31, 16")
br("s_branch L_div_ch_lp16")
label("L_div_ch_lp")
raw("s_cmp_lt_u32 s30, s61")
br("s_cbranch_scc1 L_div_ch_done")
raw("s_sub_co_u32 s30, s30, s61")
raw("s_add_co_u32 s31, s31, 1")
br("s_branch L_div_ch_lp")
label("L_div_ch_done")
raw("s_mul_i32 s30, s62, s31")
raw("s_lshl_b32 s30, s30, 5")
raw("s_add_co_u32 s24, s24, s30")  # my_t_start
raw("s_cmp_lt_u32 s24, s49")
br("s_cbranch_scc1 L_split_nonempty")
# empty split: m = -inf, l = 0 for 8 heads x tile_m queries (lane = 8 q + head, two stores)
raw("s_mul_i32 s34, s62, s60")
raw("s_add_co_u32 s34, s34, s20")
raw("s_mul_i32 s34, s34, s17")
raw("s_add_co_u32 s34, s34, s22")
raw("s_lshl_b32 s30, s34, 3")
raw("s_add_co_u32 s12, s12, s30")
raw("s_add_co_ci_u32 s13, s13, 0")
I("v_and_b32 {d}, 31, {a}", d=V_LANE, a=V_LANE)
I("v_lshrrev_b32 {d}, 3, {a}", d=V_T0, a=V_LANE)  # q
I("v_and_b32 {d}, 7, {a}", d=V_T1, a=V_LANE)  # head
I("v_mul_lo_u32 {d}, {a}, s17", d=V_T0, a=V_T0)
I("v_add_nc_u32 {d}, {a}, {b}", d=V_T0, a=V_T0, b=V_T1)
I("v_lshlrev_b32 {d}, 3, {a}", d=V_ST, a=V_T0)
I("v_mov_b32 {d}, 0xff800000", d=V_ML)
I("v_mov_b32 {d}, 0", d=V_ML + 1)
raw("s_mul_i32 s30, s17, 32")  # 4 rows of q_heads x 8 B
I("v_add_nc_u32 {d}, s30, {b}", d=V_ST2, b=V_ST)
raw("s_wait_alu 0xf9f")
raw("s_mov_b32 s33, exec_lo")
# q in [0,4): lanes 8q + h valid iff q < tile_m
raw("s_mov_b32 s35, 0")
for qq in range(4):
    raw(f"s_cmp_lt_u32 {qq}, s23")
    raw(f"s_cselect_b32 s36, 0x{0xFF << (8 * qq):x}, 0")
    raw("s_or_b32 s35, s35, s36")
raw("s_mov_b32 exec_lo, s35")
I("global_store_b64 {a}, {b}, s[12:13]", allzero=True, a=V_ST, b=(V_ML, 2))
raw("s_mov_b32 s35, 0")
for qq in range(4):
    raw(f"s_cmp_lt_u32 {qq + 4}, s23")
    raw(f"s_cselect_b32 s36, 0x{0xFF << (8 * qq):x}, 0")
    raw("s_or_b32 s35, s35, s36")
raw("s_mov_b32 exec_lo, s35")
I("global_store_b64 {a}, {b}, s[12:13]", allzero=True, a=V_ST2, b=(V_ML, 2))
raw("s_mov_b32 exec_lo, s33")
raw("s_wait_storecnt 0x0")
raw("s_endpgm")

label("L_split_nonempty")
raw("s_lshl_b32 s31, s31, 5")
raw("s_add_co_u32 s31, s24, s31")
raw("s_cmp_lt_u32 s31, s49")
br("s_cbranch_scc0 L_split_end_ok")
raw("s_mov_b32 s49, s31")  # my_t_end
label("L_split_end_ok")
raw("s_mov_b32 s71, s24")
raw("s_sub_co_u32 s72, s49, s24")
raw("s_add_co_u32 s72, s72, 63")
raw("s_lshr_b32 s72, s72, 6")  # tiles
raw("s_sub_co_u32 s74, s49, 1")
raw("s_and_b32 s75, s74, 15")
raw("s_add_co_u32 s75, s75, 1")
raw("s_lshl_b32 s75, s75, 16")  # last page rows << 16
raw("s_lshr_b32 s74, s74, 4")  # last page
raw("s_add_co_u32 s104, s47, 1")
raw("s_min_u32 s104, s104, s49")  # interior tiles end at or below this
raw("s_mov_b32 s105, s16")
raw("s_cmp_eq_u32 s16, 0")
raw("s_cselect_b32 s105, 0x7fffffff, s16")
# pools: + kvh * 128 (K/V rows), + kvh * 64 (scales); TDM type bits in the high words
raw("s_lshl_b32 s30, s21, 7")
raw("s_add_co_u32 s8, s8, s30")
raw("s_add_co_ci_u32 s9, s9, 0")
raw("s_add_co_u32 s10, s10, s30")
raw("s_add_co_ci_u32 s11, s11, 0")
raw("s_and_b32 s9, s9, 0x1ffffff")
raw("s_or_b32 s9, s9, 0x80000000")
raw("s_and_b32 s11, s11, 0x1ffffff")
raw("s_or_b32 s11, s11, 0x80000000")
raw("s_lshl_b32 s30, s21, 6")
raw("s_add_co_u32 s64, s64, s30")
raw("s_add_co_ci_u32 s65, s65, 0")
raw("s_add_co_u32 s66, s66, s30")
raw("s_add_co_ci_u32 s67, s67, 0")
# TDM descriptor: u8, 16 B pad every 128 B, 128 x 16 rows tile, row stride kv_stride
raw("s_mov_b32 s84, 1")
raw("s_mov_b32 s88, 0x7100000")
raw("s_mov_b32 s89, 0x800000")
raw("s_mov_b32 s90, 0x100000")
raw("s_mov_b32 s91, 0x800000")
raw("s_mov_b32 s92, 16")
raw("s_mov_b32 s93, s70")
raw("s_mov_b32 s94, 0")
raw("s_mov_b32 s95, 0")
raw("s_mov_b32 s96, 0xffffff00")
raw("s_mov_b32 s97, 0xffff0000")
raw("s_mov_b32 s98, 0xff000000")
# lane constants
I("v_and_b32 {d}, 31, {a}", d=V_LANE, a=V_LANE)
I("v_and_b32 {d}, 15, {a}", d=V_N, a=V_LANE)
I("v_lshrrev_b32 {d}, 4, {a}", d=V_LH, a=V_LANE)
I("v_mul_u32_u24 {d}, 0x90, {b}", d=V_KL, b=V_N)
I("v_lshl_add_u32 {d}, {a}, 6, {c}", d=V_KL, a=V_LH, c=V_KL)  # n * 144 + 64 h
I("v_and_b32 {d}, 3, {a}", d=V_T0, a=V_N)
I("v_bfe_u32 {d}, {a}, 3, 1", d=V_T1, a=V_N)
I("v_lshl_add_u32 {d}, {a}, 2, {c}", d=V_T0, a=V_T1, c=V_T0)
I("v_lshl_add_u32 {d}, {a}, 3, {c}", d=V_T0, a=V_LH, c=V_T0)  # row = n%4 + 4 (n/8 % 2) + 8 h
I("v_mul_u32_u24 {d}, 0x90, {b}", d=V_VL, b=V_T0)
I("v_bfe_u32 {d}, {a}, 2, 1", d=V_T1, a=V_N)
I("v_lshl_add_u32 {d}, {a}, 3, {c}", d=V_VL, a=V_T1, c=V_VL)  # + 8 (n/4 % 2)
I("v_lshlrev_b32 {d}, 5, {a}", d=V_SL, a=V_LH)
I("v_lshlrev_b32 {d}, 3, {a}", d=V_L8, a=V_LANE)
I("v_and_b32 {d}, 0x38, {a}", d=V_C8, a=V_L8)
I("v_lshlrev_b32 {d}, 3, {a}", d=V_LH8, a=V_LH)
# Q rows: token tok_base + min(n % 8, tile_m - 1), head kvh*8 + n/8 (+ 2 g), dims 64 h + 0..63 (f32) -> O space
raw("s_add_co_u32 s31, s20, s23")
raw("s_sub_co_u32 s31, s31, 1")
I("v_and_b32 {d}, 7, {a}", d=V_T0, a=V_N)
I("v_add_nc_u32 {d}, s20, {b}", d=V_T0, b=V_T0)
I("v_min_u32 {d}, s31, {b}", d=V_T0, b=V_T0)
I("v_mul_lo_u32 {d}, {a}, s17", d=V_T0, a=V_T0)
I("v_lshrrev_b32 {d}, 3, {a}", d=V_T1, a=V_N)
I("v_add_nc_u32 {d}, s22, {b}", d=V_T1, b=V_T1)
I("v_add_nc_u32 {d}, {a}, {b}", d=V_T0, a=V_T0, b=V_T1)
I("v_lshlrev_b32 {d}, 9, {a}", d=V_QA, a=V_T0)
I("v_lshl_add_u32 {d}, {a}, 8, {c}", d=V_QA, a=V_LH, c=V_QA)
raw("s_wait_alu 0xf9f")
for g in range(4):
    for j in range(16):
        I(f"global_load_b128 {{d}}, {{a}}, s[6:7] offset:{1024 * g + 16 * j}", d=(O + 64 * g + 4 * j, 4), a=V_QA)
# first NST-1 tiles: page lookups, TDM, scales; then the lookups of tile NST-1
raw("s_lshr_b32 s99, s24, 4")
raw("s_mov_b32 s78, 0")
for u in range(NST - 1):
    lookups()
    raw(f"s_mov_b32 s100, {u * STAGE}")
    raw(f"s_mov_b32 s50, {u * STAGE + SC_OFF}")
    issue()
    raw("s_add_co_u32 s99, s99, 4")
lookups()
# mask constants: q_pos = seq_pos + n % 8, lo = window start, span = max(min(q_pos + 1, my_t_end) - lo, 0)
I("v_and_b32 {d}, 7, {a}", d=V_T0, a=V_N)
I("v_add_nc_u32 {d}, s47, {b}", d=QP, b=V_T0)
I("v_add_nc_u32 {d}, 1, {b}", d=HI, b=QP)
I("v_sub_nc_u32 {d}, {a}, s105", d=TA, a=HI)
I("v_cmp_gt_u32 vcc_lo, {a}, s105", a=HI)
I("v_cndmask_b32 {d}, 0, {b}, vcc_lo", d=LO, b=TA)
I("v_min_u32 {d}, s49, {b}", d=HI, b=HI)
I("v_sub_nc_u32 {d}, {a}, {b}", d=SPAN, a=HI, b=LO)
I("v_max_i32 {d}, 0, {b}", d=SPAN, b=SPAN)
# Q: scale by log2(e)/sqrt(128), per-column amax, E4M3 (Muse / stock rounding)
raw("s_mov_b32 s26, 0x3e0293ee")
raw("s_wait_loadcnt 0x0")
for g in range(4):
    q0 = O + 64 * g
    for j in range(32):
        I("v_pk_mul_f32 {d}, s[26:27], {b} op_sel_hi:[0,1]", d=(q0 + 2 * j, 2), b=(q0 + 2 * j, 2))
    cur, ti = [q0 + j for j in range(64)], 0
    # abs-max tree
    nxt = []
    for i in range(0, 63, 3):
        I("v_max3_num_f32 {d}, |{a}|, |{b}|, |{c}|", d=T + ti, a=cur[i], b=cur[i + 1], c=cur[i + 2])
        nxt.append(T + ti)
        ti += 1
    I("v_max_num_f32 {d}, |{a}|, {b}", d=T + ti, a=cur[63], b=T + ti - 1)
    nxt[-1] = T + ti
    ti += 1
    max_tree(nxt, TA)
    x16_max(TA)
    I("v_cmp_eq_u32 vcc_lo, 0, {b}", b=TA)
    I("v_mul_f32 {d}, 0x3b14f209, {b}", d=QS + 2 * g, b=TA)
    I("v_cndmask_b32_e64 {d}, {a}, 1.0, vcc_lo", d=QS + 2 * g, a=QS + 2 * g)
    I("v_rcp_f32 {d}, {a}", d=TB, a=TA)
    I("v_mul_f32 {d}, 0x43dc0000, {b}", d=TB, b=TB)
    I("v_cndmask_b32_e64 {d}, {a}, 1.0, vcc_lo", d=IV, a=TB)
    for j in range(32):
        pk_mul(q0 + 2 * j, IV, q0 + 2 * j, " op_sel_hi:[0,1]")
    for half in range(2):
        for k in range(8):
            f = q0 + 32 * half + 4 * k
            d = Q8 + 16 * g + 8 * half + k
            I("v_cvt_pk_fp8_f32 {d}, {a}, {b}", d=d, a=f, b=f + 1)
            I("v_cvt_pk_fp8_f32 {d}, {a}, {b} op_sel:[0,0,1]", d=d, a=f + 2, b=f + 3)
for r in range(O, O + 256, 2):
    I("v_mov_b64 {d}, 0", d=(r, 2))
for g in range(4):
    I("v_mov_b32 {d}, 0xf149f2ca", d=M_ + 2 * g)  # -1e30
    I("v_mov_b32 {d}, 0", d=LP + 2 * g)
    I("v_mov_b32 {d}, 1.0", d=C_ + 2 * g)
# K of tile 0
raw(f"s_wait_tensorcnt {8 * (NST - 2)}")
load_kop("0")
raw("s_mov_b32 s73, 0")
# ---------------------------------------------------------------- tile loop
label("L_tile")
raw("s_cmp_lt_u32 s24, s51")
br("s_cbranch_scc1 L_bnd")
raw("s_add_co_u32 s101, s24, 64")
raw("s_cmp_gt_u32 s101, s104")
br("s_cbranch_scc1 L_bnd")
tile_body(False, "i")
br("s_branch L_next")
label("L_bnd")
tile_body(True, "b")
label("L_next")
raw("s_add_co_u32 s73, s73, 1")
raw("s_add_co_u32 s24, s24, 64")
raw("s_add_co_u32 s78, s78, 1")
raw(f"s_cmp_eq_u32 s78, {NST}")
raw("s_cselect_b32 s78, 0, s78")
raw("s_cmp_lt_u32 s73, s72")
br("s_cbranch_scc1 L_tile")
# ---------------------------------------------------------------- epilogue
I("v_nop")
I("v_nop")
for g in range(4):  # l: add the two lane halves
    I("v_permlanex16_b32 {d}, {a}, s76, s77", d=TX, a=LP + 2 * g)
    I("v_add_f32 {d}, {a}, {b}", d=LP + 2 * g, a=LP + 2 * g, b=TX)
# lanes with query n % 8 < tile_m
raw("s_lshl_b32 s31, 1, s23")
raw("s_sub_co_u32 s31, s31, 1")
raw("s_mul_i32 s31, s31, 0x01010101")
raw("s_mov_b32 s33, exec_lo")
I("v_and_b32 {d}, 7, {a}", d=V_T0, a=V_N)
I("v_lshrrev_b32 {d}, 3, {a}", d=V_T1, a=V_N)
raw("s_cmp_eq_u32 s68, 0")
br("s_cbranch_scc0 L_fused")
# partials: O_part[((split M + tok) q_heads + head) 128 + dim] f32, ml_part (m, l)
raw("s_mul_i32 s34, s62, s60")
raw("s_add_co_u32 s34, s34, s20")
I("v_add_nc_u32 {d}, s34, {b}", d=V_ST, b=V_T0)
I("v_mul_lo_u32 {d}, {a}, s17", d=V_ST, a=V_ST)
I("v_add_nc_u32 {d}, s22, {b}", d=V_ST, b=V_ST)
I("v_add_nc_u32 {d}, {a}, {b}", d=V_ST, a=V_ST, b=V_T1)  # row (split, tok, head)
I("v_lshlrev_b32 {d}, 3, {a}", d=V_ST2, a=V_ST)  # ml offset
I("v_lshlrev_b32 {d}, 9, {a}", d=V_ST, a=V_ST)
I("v_lshl_add_u32 {d}, {a}, 5, {c}", d=V_ST, a=V_LH, c=V_ST)  # + 8 h dims
for g in range(4):
    for dt in range(8):
        for j in range(4):
            r = O + 64 * g + 8 * dt + 2 * j
            pk_mul(r, C_ + 2 * g, r, " op_sel_hi:[0,1]")
raw("s_wait_alu 0xf9f")
raw("s_mov_b32 exec_lo, s31")
for g in range(4):
    for dt in range(8):
        for hh in range(2):
            I(
                f"global_store_b128 {{a}}, {{b}}, s[4:5] offset:{1024 * g + 64 * dt + 16 * hh}",
                a=V_ST,
                b=(O + 64 * g + 8 * dt + 4 * hh, 4),
            )
raw("s_and_b32 exec_lo, s31, 0xffff")
for g in range(4):
    I("v_mov_b32 {d}, {a}", d=V_ML, a=M_ + 2 * g)
    I("v_mov_b32 {d}, {a}", d=V_ML + 1, a=LP + 2 * g)
    raw("s_wait_alu 0xf9f")
    I(f"global_store_b64 {{a}}, {{b}}, s[12:13] offset:{16 * g}", allzero=True, a=V_ST2, b=(V_ML, 2))
    raw("s_wait_storecnt 0x0")  # V_ML reused (WAR on the store data)
br("s_branch L_done")
label("L_fused")
# out_bf16[tok, head * 128 + dim] = O c / l
I("v_add_nc_u32 {d}, s20, {b}", d=V_ST, b=V_T0)
I("v_mul_lo_u32 {d}, {a}, s17", d=V_ST, a=V_ST)
I("v_add_nc_u32 {d}, s22, {b}", d=V_ST, b=V_ST)
I("v_add_nc_u32 {d}, {a}, {b}", d=V_ST, a=V_ST, b=V_T1)
I("v_lshlrev_b32 {d}, 8, {a}", d=V_ST, a=V_ST)
I("v_lshl_add_u32 {d}, {a}, 4, {c}", d=V_ST, a=V_LH, c=V_ST)
for g in range(4):
    I("v_rcp_f32 {d}, {a}", d=TB, a=LP + 2 * g)
    I("v_mul_f32 {d}, {a}, {b}", d=FAC, a=C_ + 2 * g, b=TB)
    for dt in range(8):
        base = O + 64 * g + 8 * dt
        for j in range(4):
            pk_mul(base + 2 * j, FAC, base + 2 * j, " op_sel_hi:[0,1]")
        for k in range(4):
            I("v_cvt_pk_bf16_f32 {d}, {a}, {b}", d=base + k, a=base + 2 * k, b=base + 2 * k + 1)
raw("s_wait_alu 0xf9f")
raw("s_mov_b32 exec_lo, s31")
for g in range(4):
    for dt in range(8):
        I(f"global_store_b128 {{a}}, {{b}}, s[4:5] offset:{512 * g + 32 * dt}", a=V_ST, b=(O + 64 * g + 8 * dt, 4))
label("L_done")
raw("s_mov_b32 exec_lo, s33")
raw("s_wait_storecnt 0x0")
raw("s_wait_dscnt 0x0")
raw("s_wait_tensorcnt 0x0")
raw("s_wait_asynccnt 0x0")
raw("s_wait_kmcnt 0x0")
raw("s_endpgm")

# ---------------------------------------------------------------- assemble
if args.dump_virtual:
    vl = []
    for it in out:
        if it[0] == "label":
            vl.append(f"{it[1]}:")
        elif it[0] in ("raw", "br"):
            vl.append(it[1])
        else:
            _, fmt, ops, _ = it

            def vv(x):
                r, n = x if isinstance(x, tuple) else (x, 1)
                return f"v{r}" if n == 1 else f"v[{r}:{r + n - 1}]"

            vl.append(fmt.format(**{n: vv(x) for n, x in ops.items()}))
    Path(args.dump_virtual).write_text("\n".join(vl) + "\n")
lines = lower()
src = ".text\n.p2align 8\nkstart:\n" + "\n".join("    " + l if not l.endswith(":") else l for l in lines) + "\n"
llvm = Path(args.llvm)
with tempfile.TemporaryDirectory() as td:
    s_path = Path(td) / "k.s"
    o_path = Path(td) / "k.o"
    s_path.write_text(src)
    r = subprocess.run(  # noqa: PLW1510
        [
            str(llvm / "llvm-mc"),
            "--triple=amdgcn-amd-amdhsa",
            "--mcpu=gfx1250",
            "-filetype=obj",
            str(s_path),
            "-o",
            str(o_path),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        sys.stderr.write(r.stderr[:20000])
        if args.listing:
            Path(args.listing).write_text(src)
        sys.exit(1)
    dis = subprocess.run(
        [str(llvm / "llvm-objdump"), "-d", "--mcpu=gfx1250", str(o_path)], capture_output=True, text=True, check=True
    ).stdout
    b_path = Path(td) / "k.bin"
    subprocess.run(
        [str(llvm / "llvm-objcopy"), "-O", "binary", "--only-section=.text", str(o_path), str(b_path)], check=True
    )
    text_bytes = b_path.read_bytes()
if args.listing:
    Path(args.listing).write_text(src)

# dd words straight from the .text bytes; the objdump text only annotates them (cross-checked)
assert len(text_bytes) % 4 == 0
words_all = [int.from_bytes(text_bytes[i : i + 4], "little") for i in range(0, len(text_bytes), 4)]
body = []
nwords = 0
for ln in dis.splitlines():
    m = re.match(r"^\s+(\S.*?)\s*//\s*([0-9A-Fa-f]+):\s+([0-9A-Fa-f ]+)$", ln)
    if m:
        text, addr, words = m.group(1).strip(), int(m.group(2), 16), m.group(3).split()
        assert addr == 4 * nwords, (hex(addr), nwords, ln)
        ws = words_all[nwords : nwords + len(words)]
        assert ws == [int(w, 16) for w in words], ln
        body.append("    dd " + ", ".join(f"0x{w:08x}" for w in ws) + f"  ; {text}")
        nwords += len(words)
    elif re.match(r"^[0-9a-f]+ <(\S+)>:", ln):
        body.append(f"; {ln.strip()}")
assert nwords == len(words_all), (nwords, len(words_all))

# s_set_vgpr_msb lowering check: llvm-objdump annotates the effective VGPR of every operand
# (it tracks the msb state linearly; labels and branches are reached in mode 0). Compare the
# effective VGPRs of every instruction with the unlowered stream.
VRE = re.compile(r"(v\[\d+:\d+\]|v\d+)(?:\.[lh])?(\s*/\*(v\[\d+:\d+\]|v\d+)(?:\.[lh])?\*/)?")


def vlist(text, annotated):
    res = []
    for m in VRE.finditer(text):
        t = m.group(3) if (annotated and m.group(3)) else m.group(1)
        if t.startswith("v["):
            a, b = t[2:-1].split(":")
            res.append((int(a), int(b) - int(a) + 1))
        else:
            res.append((int(t[1:]), 1))
    return res


expect = []
for it in out:
    if it[0] == "ins":
        _, fmt, ops, _ = it
        names = re.findall(r"{(\w)}", fmt)
        expect.append([(ops[n][0], ops[n][1]) if isinstance(ops[n], tuple) else (ops[n], 1) for n in names])
    elif it[0] in ("raw", "br"):
        expect.append(vlist(it[1], False))
got = []
for ln in dis.splitlines():
    m = re.match(r"^\s+(\S.*?)\s*//\s*([0-9A-Fa-f]+):", ln)
    if m and not m.group(1).startswith("s_set_vgpr_msb"):
        got.append(vlist(m.group(1).split("//")[0], True))
assert len(got) == len(expect), (len(got), len(expect))
bad = [(i, e, g) for i, (e, g) in enumerate(zip(expect, got)) if e != g]
if bad:
    for i, e, g in bad[:10]:
        sys.stderr.write(f"msb lowering mismatch at instruction {i}: expected {e} got {g}\n")
    sys.exit(2)
code_bytes = 4 * nwords

hdr = f"""; k_cb_gqa_verify_fp8_ergo.asm - GENERATED by gen_k_cb_gqa_verify_fp8_ergo.py (--nst {NST} --pscale {args.pscale}); do not edit.
; Split-KV paged FP8 GQA (head_dim 128, group 8) for tiles of up to 8 rows, one wave a workgroup.
; Kernarg ABI, grid and outputs as k_cb_gqa_pair_fp8_ergo.inc. Launch: block 32,
; grid = n_tiles * kv_heads * max(n_splits, 1) workgroups, LDS {LDS} B, 1024 VGPRs.
; Code {code_bytes} B. See the generator docstring for the schedule.
bits 64
%define K_CB_GQA_VERIFY_FP8_ERGO_LDS {LDS}
%define K_CB_GQA_VERIFY_FP8_ERGO_BLOCK_X 32
    dd {LDS}                ; group_segment_fixed_size
    dd 0                    ; private_segment_fixed_size
    dd 112                  ; kernarg_size
    dd 0
    dq 256                  ; kernel_code_entry_byte_offset
    times 20 db 0
    dd 0x00000a70           ; compute_pgm_rsrc3 (as the compiler for > 512 VGPRs)
    dd 0xc00f003f           ; compute_pgm_rsrc1: 1024 VGPRs (granule 16), f32/f64 denormals
    dd 0x00000084           ; compute_pgm_rsrc2: 2 user SGPRs (kernarg), tgid x
    dw 0x0408               ; kernarg segment ptr, wave32
    times 6 db 0
    times (256 - 64) db 0
"""
tail = "    times 4096 dd 0xBF800000   ; instruction-prefetch guard: 16 KB of s_nop after the code\n"
Path(args.out).write_text(hdr + "\n".join(body) + "\n" + tail)
print(f"{args.out}: NST={NST} LDS={LDS} code={code_bytes} B ({nwords} dwords)")
