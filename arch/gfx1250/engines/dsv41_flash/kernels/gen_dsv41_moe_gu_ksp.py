# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""gen_dsv41_moe_gu_ksp.py - persistent W4A8 routed-expert GU GEMM + SwiGLU (gfx1250), k_dsv41_moe_gu_ksp.

ABI: Dsv41MoeGuArgs (kernels/dsv41_moe_abi.h, 112 B). Used: x, x_scale, w (packed below; w1s / w3 / w3s unused),
task_list, out_mid, out_mid_scale, n_tasks, flags (bit 0: K640 pad), n_tasks_ptr. Launch: grid G (default 256),
block 128 (4 waves), LDS from the descriptor.
  X [M, 5120] MXFP8, gathered per task row through Dsv41MoeTask.tok_indices (rows >= n_toks are not loaded).
  W packed [E][36 n32 groups][40 k128 steps][2176 B]: Ergo shuffle (ergo_hwtest.shuffle_w / shuffle_ws), 2048 B
    data + 128 B scales a unit, natural scale byte order. 128-row block j = gate rows 64j..64j+63 then up rows
    64j..64j+63 of the TP4 slice.
  mid [slot*16 + r][640] fp8 + [slot*16 + r][20] e8m0: y = bf16(silu(min(g, 10)) * clamp(u, -10, 10) * w_r), then
    MXFP8. Rows r >= n_toks are written as zeros. Flag bit 0: cols 576..639 zero, scale bytes 18, 19 = 127.
Items (task t, block j), j < 9: i = g, g + G, ...; t = i % n_tasks, j = i / n_tasks. An item is 16 rows x 128 W
rows x K 5120; wave w accumulates K quarter w (10 steps of 128) and the partials are reduced through LDS. The TDM
stream runs across items without draining (see ergo/tep4/asm/gen_moe_ksp.py). Epilogue on waves 0, 1: wave w =
output cols 32w..32w+31 of the block's 64; lane l: row l & 15, cols 16 (l >> 4) .. +15 (gate) and the same + 64
(up); the MXFP8 amax pairs lanes l, l ^ 16 by ds_bpermute.
TDM in flight per wave: NS (one W op a step) <= 10.

usage: python3 gen_dsv41_moe_gu_ksp.py [OUT=k_dsv41_moe_gu_ksp.s] [NS=5] [G=256] [XSKIP=1]
"""

import sys

P = {"NS": 5, "LA": 3, "G": 256, "XSKIP": 1, "WTH": "NT", "OUT": "k_dsv41_moe_gu_ksp.s", "SYM": "k_dsv41_moe_gu_ksp"}
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    P[k] = v if k in ("OUT", "WTH", "SYM") else int(v)
NS, LA, G, XSKIP, SYM = P["NS"], P["LA"], P["G"], P["XSKIP"], P["SYM"]

H = 5120  # K (X row bytes)
NW = 1152  # W rows per expert (576 gate + 576 up)
NB = NW // 128  # 9 blocks
BK, BN, WAVES = 128, 128, 4
KW = H // WAVES  # 1280
NSTEP = KW // BK  # 10
NCH = NSTEP
UNIT = 2176
ROWB = UNIT
EXP_STRIDE = (NW // 32) * (H // 128) * UNIT  # 3133440
BLK_STRIDE = 4 * (H // 128) * UNIT  # 348160
MIDK, MIDS = 640, 20
TASK = 208
assert NSTEP % NS == 0 and NSTEP > NS and NS <= 10
LG = lambda v: v.bit_length() - 1

XR = BK + 16  # LDS X row stride
W_BYTES = 4 * ROWB
X_OFF, X_BYTES = W_BYTES, 16 * XR
XS_OFF, XS_BYTES = X_OFF + X_BYTES, 32 * (BK // 32)
SLOT = -(-(XS_OFF + XS_BYTES) // 256) * 256
WREG = NS * SLOT
RR = BN * 4 + 16
PREG = 16 * RR
P_OFF = WAVES * WREG
LDS = P_OFF + WAVES * PREG
assert LDS <= 320 * 1024, LDS

# VGPRs
VW = [2 + 4 * s for s in range(NS)]
VX = [3 + 4 * s for s in range(NS)]
VWS = [4 + 4 * s for s in range(NS)]
VXS = [5 + 4 * s for s in range(NS)]
assert 2 + 4 * NS <= 22
VXSOFF, VTMP = 22, 23
VX0 = 32  # X B operand: v32..47 (parity 0), v48..63 (parity 1)
VSC = [64, 72]  # 4 W scales + 1 X scale per parity
VWR = 96  # W A operand: 4 x 8
R = 128  # reduce temps (low page), v224..227 partial pointers
VXL0 = 240  # 4 LDS address VGPRs of the X async loads (row groups 0..3)
XV0 = 236  # 4 gathered X global offsets
VTN = 244  # 4 next-item tok ids (rows 4i + l/8)
VCH = 248  # (l & 7) * 16
VTX = 249  # next-item tok id of row l & 15 (XS)
VWT = 250  # routing weight of the previous item's row l & 15
VTA = 251  # lane address offsets for the tok loads: (l >> 3) * 4
VTB = 252  # (l & 15) * 4
VXSL = 253  # spare
# SGPRs: s2 next-valid, s3 wave, s4/s5 task/block (current), s7 G, s8:9 X, s10:11 XS, s12:13 W, s16:17 MID,
# s18:19 MIDS, s20:21 tasks, s22 flags, s24 n_tasks, s25 next expert, s26 next block, s27 live rows (loads),
# s28 next task, s29 item state, s30:31 W wave base, s34:35 X wave base, s36:37 XS wave base, s38 wave LDS base,
# s39 partial LDS base, s40..47 W TDM group1, s52:53 next (expert, n_toks), s54:55 next task address,
# s64:65 prev (n_toks, slot), s76..79 XS async base pairs, s80..83 TDM group0, s92..95 X async base pairs,
# s96..103 temps, s104/s105 prev task/block

out = []
EPI = [False]
BLK = [False]


def e(s):
    if s.startswith("s_barrier_signal"):  # FULLBAR: every barrier is a full one
        out.append("\t" + s)
        out.append("\ts_barrier_wait -1")
        return
    if s.startswith("s_barrier_wait"):
        return
    out.append("\t" + s)


def lab(s):
    out.append(s + ":")


def advance_item(first=False):
    """(s28, s26) = next item (task, block); s2 = valid. Invalid -> keep the current item (dummy loads).
    Then start the loads of its (expert, n_toks) and tok ids."""
    if first:
        e("s_mov_b32 s28, ttmp9")
        e("s_mov_b32 s26, 0")
    else:
        e("s_add_co_u32 s28, s4, s7")
        e("s_mov_b32 s26, s5")
    lab(f".Ladv{len(out)}")
    L = out[-1][:-1]
    e("s_cmp_lt_u32 s28, s24")
    e(f"s_cbranch_scc1 {L}_d")
    e("s_sub_co_u32 s28, s28, s24")
    e("s_add_co_u32 s26, s26, 1")
    e(f"s_branch {L}")
    lab(f"{L}_d")
    e(f"s_cmp_lt_u32 s26, {NB}")
    e("s_cselect_b32 s2, 1, 0")
    if first:
        e("s_cbranch_scc0 .Lend")
    else:
        e("s_cselect_b32 s28, s28, s4")
        e("s_cselect_b32 s26, s26, s5")
    e("s_wait_xcnt 0x0")  # earlier VMEM / SMEM ops have taken s[54:55]
    e(f"s_mul_i32 s54, s28, {TASK}")
    e("s_mov_b32 s55, 0")
    e("s_add_nc_u64 s[54:55], s[20:21], s[54:55]")
    e("s_load_b64 s[52:53], s[54:55], 0x0")  # expert, n_toks
    for i in range(4):
        e(f"global_load_b32 v{VTN + i}, v{VTA}, s[54:55] offset:{16 + 16 * i}")
    e(f"global_load_b32 v{VTX}, v{VTB}, s[54:55] offset:16")


def swap_in_next():
    """Live TDM / async state (W base, gathered X / XS offsets, live-row count) <- next item."""
    e("s_wait_kmcnt 0x0")
    e("s_wait_loadcnt 0x0")
    e("s_mov_b32 s25, s52")
    e("s_mov_b32 s27, s53")
    e("s_wait_xcnt 0x0")  # all issued async loads have taken their offset VGPRs
    for i in range(4):
        e(f"v_mad_u32_u24 v{XV0 + i}, v{VTN + i}, {H}, v{VCH}")
    e(f"v_mul_u32_u24 v{VXSOFF}, {H // 32}, v{VTX}")
    e("s_mov_b32 s99, 0")
    e(f"s_mul_i32 s98, s25, {EXP_STRIDE}")
    e(f"s_mul_i32 s97, s26, {BLK_STRIDE}")
    e("s_add_co_u32 s98, s98, s97")
    e(f"s_mul_i32 s97, s3, {NSTEP * UNIT}")
    e("s_add_co_u32 s98, s98, s97")
    e("s_add_nc_u64 s[30:31], s[12:13], s[98:99]")
    e("s_wait_alu depctr_va_vdst(0)")


# ------------------------------------------------------------------ prologue
out.append("// Copyright (C) 2026 Advanced Micro Devices, Inc.\n// SPDX-License-Identifier: MIT")
CFG = " ".join(x for x in sys.argv[1:] if not x.startswith("OUT="))
out.append(f"// Generated by gen_dsv41_moe_gu_ksp.py {CFG}".rstrip() + ": do not edit.")
out.append('\t.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"')
out.append(f"\t.text\n\t.globl\t{SYM}\n\t.p2align\t8\n\t.type\t{SYM},@function")
lab(SYM)
e("s_load_b512 s[8:23], s[0:1], 0x0")  # x xs w w1s w3 w3s tasks mid
e("s_load_b64 s[24:25], s[0:1], 0x40")  # mid_scale
e("s_load_b32 s26, s[0:1], 0x48")  # n_tasks
e("s_load_b32 s27, s[0:1], 0x64")  # flags
e("s_load_b64 s[88:89], s[0:1], 0x68")  # n_tasks_ptr
e("v_and_b32 v0, 0x3ff, v0")
e("v_lshrrev_b32 v1, 5, v0")
e("v_readfirstlane_b32 s3, v1")
e("v_and_b32 v1, 31, v0")
e(f"s_mov_b32 s7, {G}")
e("s_wait_kmcnt 0x0")
# relocate: s[16:17] MID, s[18:19] MIDS, s22 flags (w1s / w3 / w3s pointers unused)
e("s_mov_b64 s[16:17], s[22:23]")
e("s_mov_b64 s[18:19], s[24:25]")
e("s_mov_b32 s22, s27")
e("s_mov_b32 s24, s26")
e("s_cmp_eq_u64 s[88:89], 0")
e("s_cbranch_scc1 .Lnt")
e("s_load_b32 s24, s[88:89], 0x0")
e("s_wait_kmcnt 0x0")
lab(".Lnt")
e("s_cmp_eq_u32 s24, 0")
e("s_cbranch_scc1 .Lend")
e("s_cmp_eq_u32 s24, -1")  # router overflow sentinel: no writes
e("s_cbranch_scc1 .Lend")
# lane constants
e(f"v_lshrrev_b32 v{VTA}, 3, v1")
e(f"v_lshlrev_b32 v{VTA}, 2, v{VTA}")
e(f"v_and_b32 v{VTB}, 15, v1")
e(f"v_lshlrev_b32 v{VTB}, 2, v{VTB}")
e(f"v_and_b32 v{VCH}, 7, v1")
e(f"v_lshlrev_b32 v{VCH}, 4, v{VCH}")
e("s_wait_alu depctr_va_vdst(0)")
advance_item(first=True)
e("s_mov_b32 s99, 0")
e(f"s_mul_i32 s98, s3, {KW}")
e("s_add_nc_u64 s[34:35], s[8:9], s[98:99]")
e(f"s_mul_i32 s98, s3, {KW // 32}")
e("s_add_nc_u64 s[36:37], s[10:11], s[98:99]")
e(f"s_mul_i32 s38, s3, {WREG}")
e(f"s_mul_i32 s39, s3, {PREG}")
e(f"s_add_co_u32 s39, s39, {P_OFF}")
g1w = [0, ROWB << 16, 4 << 16, ROWB << 16, 4, (H // 128) * UNIT, 0, 0]
for i, v in enumerate(g1w):
    e(f"s_mov_b32 s{40 + i}, {v:#x}")
e("v_and_b32 v26, 15, v1")
e("v_lshrrev_b32 v27, 4, v1")
for s in range(NS):
    e(f"s_add_co_u32 s97, s38, {s * SLOT}")
    e(f"v_lshl_add_u32 v{VW[s]}, v1, 4, s97")
    e(f"v_mul_u32_u24 v{VX[s]}, {XR}, v26")
    e(f"v_lshl_add_u32 v{VX[s]}, v27, 4, v{VX[s]}")
    e(f"v_add3_u32 v{VX[s]}, v{VX[s]}, s97, {X_OFF}")
    e(f"v_lshl_add_u32 v{VWS[s]}, v1, 2, s97")
    e(f"v_mul_u32_u24 v{VXS[s]}, {BK // 32}, v1")
    e(f"v_add3_u32 v{VXS[s]}, v{VXS[s]}, s97, {XS_OFF}")
# X async LDS addresses: row 4i + l/8, chunk l%8 of slot 0 (the slot base rides in the offset field)
e("v_lshrrev_b32 v26, 3, v1")
e("v_and_b32 v27, 7, v1")
e("s_wait_alu depctr_va_vdst(0)")
e(f"v_mul_u32_u24 v{VXL0}, {XR}, v26")
e(f"v_lshl_add_u32 v{VXL0}, v27, 4, v{VXL0}")
e(f"v_add3_u32 v{VXL0}, v{VXL0}, s38, {X_OFF}")
e("s_wait_alu depctr_va_vdst(0)")
for i in range(1, 4):
    e(f"v_add_nc_u32 v{VXL0 + i}, {4 * i * XR}, v{VXL0}")
e("s_wait_alu depctr_va_vdst(0)")
swap_in_next()

# ------------------------------------------------------------------ TDM / async issue (static bookkeeping)
tdm_log, async_log, tdm_bound = [], [], [0]
xlog = []


def xwait(pr):
    if pr in xlog:
        k = len(xlog) - 1 - max(i for i, p in enumerate(xlog) if p == pr)
        e(f"s_wait_xcnt {min(k, 63):#x}")
    else:
        e("s_wait_xcnt 0x0")


def issue_step(j, tag):
    sl = j % NS
    base = sl * SLOT
    e("s_wait_xcnt 0x0")
    e("s_mov_b32 s80, 1")
    e(f"s_add_co_u32 s81, s38, {base}")
    e(f"s_add_nc_u64 s[82:83], s[30:31], {j * ROWB:#x}")
    e("s_bitset1_b32 s83, 31")
    assert tdm_bound[0] + 1 <= 10, f"TDM in flight would exceed 10 ({tag})"
    e("tensor_load_to_lds s[80:83], s[40:47]" + (f" th:TH_LOAD_{P['WTH']}" if P.get("WTH") else ""))
    tdm_log.append(tag)
    tdm_bound[0] += 1
    # X: 4 async b128 ops (rows 4i..4i+3, 8 lanes a row), gathered row offsets in v{XV0+i}
    pr = 92 + 2 * (j % 2)
    xwait(pr)
    d = j * BK - base  # the slot part of the LDS address rides in the offset field: compensate the global base
    e(f"s_add_co_u32 s{pr}, s34, {d & 0xFFFFFFFF:#x}")
    e(f"s_add_co_ci_u32 s{pr + 1}, s35, {0xFFFFFFFF if d < 0 else 0:#x}")
    for i in range(4):
        if XSKIP:  # lanes of live rows; at least one lane so the static asynccnt bookkeeping holds
            e(f"s_sub_co_i32 s100, s27, {4 * i}")
            e("s_max_i32 s100, s100, 0")
            e("s_min_i32 s100, s100, 4")
            e("s_lshl_b32 s100, s100, 3")
            e("s_bfm_b32 s101, s100, 0")
            e("s_cmp_ge_u32 s100, 32")
            e("s_cselect_b32 s101, -1, s101")
            e("s_cmp_eq_u32 s101, 0")
            e("s_cselect_b32 exec_lo, 1, s101")
        e(f"global_load_async_to_lds_b128 v{VXL0 + i}, v{XV0 + i}, s[{pr}:{pr + 1}] offset:{base}")
        async_log.append(tag)
        xlog.append(pr)
    # XS: lane l -> row l & 15 (4 B = this step's 4 scale bytes)
    pr = 76 + 2 * (j % 2)
    xwait(pr)
    e(f"s_add_nc_u64 s[{pr}:{pr + 1}], s[36:37], {j * (BK // 32):#x}")
    if XSKIP:
        e("s_bfm_b32 s101, s27, 0")
        e("s_cmp_eq_u32 s101, 0")
        e("s_cselect_b32 exec_lo, 1, s101")
    else:
        e("s_mov_b32 exec_lo, 0xffff")
    e(f"global_load_async_to_lds_b32 v{VXS[sl]}, v{VXSOFF}, s[{pr}:{pr + 1}]")
    e("s_mov_b32 exec_lo, -1")
    xlog.append(pr)
    async_log.append(tag)


def wait_step(tag):
    after = len(tdm_log) - 1 - max(i for i, s in enumerate(tdm_log) if s == tag)
    e(f"s_wait_tensorcnt {after:#x}")
    tdm_bound[0] = min(tdm_bound[0], after)
    n = len(async_log) - 1 - max(i for i, s in enumerate(async_log) if s == tag)
    assert n <= 63
    e(f"s_wait_asynccnt {n:#x}")


# ------------------------------------------------------------------ deferred epilogue blocks
def acc(t, bank):
    return 128 * bank + t * 8  # index inside the high page


def blk_store(pb):
    e("s_wait_xcnt 0x0")
    e("s_barrier_wait -1")  # B0
    # metadata of the item being reduced (prev = s104): (n_toks, slot) and the row weights
    e(f"s_mul_i32 s98, s104, {TASK}")
    e("s_mov_b32 s99, 0")
    e("s_add_nc_u64 s[98:99], s[20:21], s[98:99]")
    e("s_load_b64 s[64:65], s[98:99], 0x4")
    e(f"global_load_b32 v{VWT}, v{VTB}, s[98:99] offset:{0x50}")
    e("v_and_b32 v128, 15, v1")
    e("v_lshrrev_b32 v129, 4, v1")
    e("s_wait_alu depctr_va_vdst(0)")
    e(f"v_mul_u32_u24 v{VTMP}, {RR}, v128")
    e(f"v_lshl_add_u32 v{VTMP}, v129, 5, v{VTMP}")
    e(f"v_add_nc_u32 v{VTMP}, s39, v{VTMP}")
    e("s_wait_alu depctr_va_vdst(0)")
    e("s_set_vgpr_msb 0x4")  # data (src1) from the high page
    for t in range(8):
        d = acc(t, pb)
        e(f"ds_store_b128 v{VTMP}, v[{d}:{d + 3}] offset:{t * 64}")
        e(f"ds_store_b128 v{VTMP}, v[{d + 4}:{d + 7}] offset:{t * 64 + 16}")
    e("s_set_vgpr_msb 0")
    e("s_wait_dscnt 0x0")
    e("s_barrier_signal -1")  # B1


def blk_reduce(final=False):
    e("s_wait_xcnt 0x0")
    e("s_barrier_wait -1")  # B1: all partials in LDS
    lab(f".Lr{len(out)}")
    L = out[-1][:-1]
    e("s_cmp_ge_u32 s3, 2")
    e(f"s_cbranch_scc1 {L}_x")
    # wave w < 2: lane l -> row l & 15, gate cols 32w + 16h .. +15, up cols +64 (h = l >> 4)
    e("v_and_b32 v128, 15, v1")
    e("v_lshrrev_b32 v129, 4, v1")
    e("s_lshl_b32 s97, s3, 7")
    e("s_wait_alu depctr_va_vdst(0)")
    e(f"v_mul_u32_u24 v{VTMP}, {RR}, v128")
    e(f"v_lshl_add_u32 v{VTMP}, v129, 6, v{VTMP}")
    e(f"v_add_nc_u32 v{VTMP}, s97, v{VTMP}")
    e("s_wait_alu depctr_va_vdst(0)")
    for wp in range(4):
        e(f"v_add_nc_u32 v{224 + wp}, {P_OFF + wp * PREG}, v{VTMP}")
    e("s_wait_alu depctr_va_vdst(0)")
    offs = [0, 16, 32, 48, 256, 272, 288, 304]
    for wp in range(3):
        for i in range(8):
            b = R + 32 * wp + 4 * i
            e(f"ds_load_b128 v[{b}:{b + 3}], v{224 + wp} offset:{offs[i]}")
    e("s_wait_dscnt 0x0")
    for wp in (1, 2):
        for i in range(0, 32, 2):
            e(
                f"v_pk_add_f32 v[{R + i}:{R + 1 + i}], v[{R + i}:{R + 1 + i}], v[{R + 32 * wp + i}:{R + 1 + 32 * wp + i}]"
            )
    e("s_wait_alu depctr_va_vdst(0)")
    for i in range(8):
        e(f"ds_load_b128 v[{R + 32 + 4 * i}:{R + 35 + 4 * i}], v227 offset:{offs[i]}")
    e("s_wait_dscnt 0x0")
    lab(f"{L}_x")
    if not final:
        e("s_barrier_signal -1")  # B0: partial region free
    e("s_cmp_ge_u32 s3, 2")
    e(f"s_cbranch_scc1 {L}_e")
    for i in range(0, 32, 2):
        e(f"v_pk_add_f32 v[{R + i}:{R + 1 + i}], v[{R + i}:{R + 1 + i}], v[{R + 32 + i}:{R + 33 + i}]")
    swiglu_out()
    lab(f"{L}_e")


def swiglu_out():
    """v[R..R+15] gate, v[R+16..R+31] up of row l&15 -> MXFP8 (16 cols, scale over the lane pair) -> mid."""
    G_, U_, T_ = R, R + 16, R + 32
    e("s_wait_kmcnt 0x0")  # s64 n_toks, s65 slot of the item
    e("s_wait_loadcnt 0x0")  # v{VWT}
    for i in range(16):
        e(f"v_min_num_f32 v{G_ + i}, 0x41200000, v{G_ + i}")  # min(g, 10)
    for i in range(16):
        e(f"v_mul_f32 v{T_ + i}, 0xbfb8aa3b, v{G_ + i}")  # -g * log2(e)
    for i in range(16):
        e(f"v_exp_f32 v{T_ + i}, v{T_ + i}")
    for i in range(16):
        e(f"v_add_f32 v{T_ + i}, 1.0, v{T_ + i}")
    for i in range(16):
        e(f"v_rcp_f32 v{T_ + i}, v{T_ + i}")
    for i in range(16):
        e(f"v_mul_f32 v{G_ + i}, v{G_ + i}, v{T_ + i}")  # silu
    for i in range(16):
        e(f"v_max_num_f32 v{U_ + i}, 0xc1200000, v{U_ + i}")  # clamp(u, -10, 10)
        e(f"v_min_num_f32 v{U_ + i}, 0x41200000, v{U_ + i}")
    for i in range(16):
        e(f"v_mul_f32 v{G_ + i}, v{G_ + i}, v{U_ + i}")
    for i in range(16):
        e(f"v_mul_f32 v{G_ + i}, v{G_ + i}, v{VWT}")
    # rows >= n_toks -> 0
    e("v_and_b32 v190, 15, v1")
    e("s_wait_alu depctr_va_vdst(0)")
    e("v_cmp_gt_u32_e32 vcc_lo, s64, v190")
    for i in range(16):
        e(f"v_cndmask_b32_e32 v{G_ + i}, 0, v{G_ + i}, vcc_lo")
    # bf16 round (RNE) and back
    for i in range(8):
        e(f"v_cvt_pk_bf16_f32 v{T_ + i}, v{G_ + 2 * i}, v{G_ + 2 * i + 1}")
    for i in range(8):
        e(f"v_lshlrev_b32 v{G_ + 2 * i}, 16, v{T_ + i}")
        e(f"v_and_b32 v{G_ + 2 * i + 1}, 0xffff0000, v{T_ + i}")
    # amax over 16 own values, then the partner lane l ^ 16
    for i in range(8):
        e(f"v_max_num_f32 v{T_ + i}, |v{G_ + i}|, |v{G_ + 8 + i}|")
    for n in (4, 2, 1):
        for i in range(n):
            e(f"v_max_num_f32 v{T_ + i}, v{T_ + i}, v{T_ + n + i}")
    e("v_xor_b32 v191, 16, v1")
    e("s_wait_alu depctr_va_vdst(0)")
    e("v_lshlrev_b32 v191, 2, v191")
    e("s_wait_alu depctr_va_vdst(0)")
    e(f"ds_bpermute_b32 v{T_ + 1}, v191, v{T_}")
    e("s_wait_dscnt 0x0")
    e(f"v_max_num_f32 v{T_}, v{T_}, v{T_ + 1}")
    # e8m0 scale = ceil(log2(amax / 448)), clamped to [1, 254]; multiplier 2^(127 - e)
    e(f"v_mul_f32 v161, 0x3b124925, v{T_}")
    e("v_bfe_u32 v162, v161, 23, 8")
    e("v_and_b32 v163, 0x7fffff, v161")
    e("v_cmp_ne_u32_e32 vcc_lo, 0, v163")
    e("v_cmp_gt_u32_e64 s100, 0xfe, v162")
    e("s_and_b32 vcc_lo, vcc_lo, s100")
    e("v_cndmask_b32_e64 v163, 0, 1, vcc_lo")
    e("v_add_nc_u32 v162, v162, v163")
    e("v_max_u32 v162, 1, v162")
    e("v_sub_nc_u32 v164, 0xfe, v162")
    e("v_lshlrev_b32 v164, 23, v164")
    for i in range(16):
        e(f"v_mul_f32 v{G_ + i}, v{G_ + i}, v164")
    for i in range(2):
        e(f"v_cvt_scalef32_pk8_fp8_f32 v[{170 + 2 * i}:{171 + 2 * i}], v[{G_ + 8 * i}:{G_ + 7 + 8 * i}], 1.0")
    # addresses: row = slot*16 + (l & 15); fp8 at row*640 + block*64 + 32w + 16h; scale at row*20 + 2*block + w
    e("s_lshl_b32 s98, s65, 4")
    e(f"s_mul_i32 s96, s98, {MIDK}")
    e("s_lshl_b32 s97, s105, 6")
    e("s_add_co_u32 s96, s96, s97")
    e("s_lshl_b32 s97, s3, 5")
    e("s_add_co_u32 s96, s96, s97")
    e("s_mov_b32 s97, 0")
    e("s_add_nc_u64 s[100:101], s[16:17], s[96:97]")
    e(f"s_mul_i32 s96, s98, {MIDS}")
    e("s_lshl_b32 s97, s105, 1")
    e("s_add_co_u32 s96, s96, s97")
    e("s_add_co_u32 s96, s96, s3")
    e("s_mov_b32 s97, 0")
    e("s_add_nc_u64 s[102:103], s[18:19], s[96:97]")
    e("v_lshrrev_b32 v191, 4, v1")
    e(f"v_mul_u32_u24 v192, {MIDK}, v190")
    e("s_wait_alu depctr_va_vdst(0)")
    e("v_lshl_add_u32 v192, v191, 4, v192")
    e(f"v_mul_u32_u24 v193, {MIDS}, v190")
    e("s_wait_alu depctr_va_vdst(0)")
    e("global_store_b128 v192, v[170:173], s[100:101]")
    e("s_mov_b32 exec_lo, 0xffff")
    e("global_store_b8 v193, v162, s[102:103]")
    e("s_mov_b32 exec_lo, -1")
    # K640 pad (block 8, flag bit 0): cols 576..639 zero, scales 18..19 = 127
    lab(f".Lp{len(out)}")
    LP = out[-1][:-1]
    e(f"s_cmp_eq_u32 s105, {NB - 1}")
    e(f"s_cbranch_scc0 {LP}_s")
    e("s_bitcmp1_b32 s22, 0")
    e(f"s_cbranch_scc0 {LP}_s")
    for i in range(4):
        e(f"v_mov_b32 v{174 + i}, 0")
    e("v_mov_b32 v178, 0x7f")
    e("s_wait_alu depctr_va_vdst(0)")
    e("global_store_b128 v192, v[174:177], s[100:101] offset:64")
    e("s_mov_b32 exec_lo, 0xffff")
    e("global_store_b8 v193, v178, s[102:103] offset:2")
    e("s_mov_b32 exec_lo, -1")
    lab(f"{LP}_s")


ST_AT = P.get("ST_AT", 1)
RD_AT = P.get("RD_AT", 3)
assert 1 <= ST_AT < RD_AT < NSTEP


def guarded(fn, *a):
    lab(f".Lg{len(out)}")
    L = out[-1][:-1]
    e("s_cmp_eq_u32 s29, 0")
    e(f"s_cbranch_scc1 {L}_s")
    BLK[0] = True
    fn(*a)
    BLK[0] = False
    lab(f"{L}_s")


# ------------------------------------------------------------------ item body (two parities)
for j in range(NS):
    issue_step(j, j)
e("s_mov_b32 s29, 0")
e("s_barrier_signal -1")  # initial B0
INIT_TDM = (list(tdm_log), list(async_log), list(tdm_bound), list(xlog))


def body(bank):
    global tdm_log, async_log, tdm_bound, xlog
    tdm_log, async_log, tdm_bound, xlog = list(INIT_TDM[0]), list(INIT_TDM[1]), list(INIT_TDM[2]), list(INIT_TDM[3])
    pb = 1 - bank
    lab(f".Litem{bank}")
    e("s_mov_b32 s4, s28")
    e("s_mov_b32 s5, s26")
    advance_item()
    groups = []
    for q in range(NCH):
        groups.append(("X", q, -1, q * 8))
        for t in range(8):
            groups.append(("W", q, t, q * 8 + t))
    ds_count, last_ds, gi, waited, next_step = [0], {}, [0], set(), [NS]
    valu, last_read = [0], {}

    def war_guard(key):
        if key in last_read:
            n = valu[0] - 1 - last_read[key]
            if n < 15:
                e(f"s_wait_alu depctr_va_vdst({n})")

    def emit_group(k):
        kind, q, t, _ = groups[k]
        s = q
        sl, p = s % NS, q % 2
        war_guard(("X", p) if kind == "X" else ("W", (q * 8 + t) % 4))
        if kind == "X":
            if s not in waited:
                if s == ST_AT:
                    guarded(blk_store, pb)
                if s == RD_AT:
                    guarded(blk_reduce, False)
                wait_step(s)
                waited.add(s)
            b = VX0 + 16 * p
            for i in range(4):
                e(f"ds_load_b128 v[{b + 4 * i}:{b + 4 * i + 3}], v{VX[sl]} offset:{32 * i}")
                ds_count[0] += 1
            for jp in range(4):
                e(f"ds_load_b32 v{VSC[p] + jp}, v{VWS[sl]} offset:{jp * ROWB + 2048}")
                ds_count[0] += 1
            e(f"ds_load_b32 v{VSC[p] + 4}, v{VXS[sl]}")
            ds_count[0] += 1
        else:
            r = VWR + 8 * ((q * 8 + t) % 4)
            o = (t // 2) * ROWB + (t % 2) * 1024
            e(f"ds_load_b128 v[{r}:{r + 3}], v{VW[sl]} offset:{o}")
            e(f"ds_load_b128 v[{r + 4}:{r + 7}], v{VW[sl]} offset:{o + 512}")
            ds_count[0] += 2
        last_ds[k] = ds_count[0] - 1

    def can_issue(k, u):
        kind, q, _t, need = groups[k]
        if need > u + LA or q >= next_step[0]:
            return False
        if kind == "W":
            return need - 4 < u
        return (q - 1) * 8 <= u

    for u in range(NCH * 8):
        q, t = divmod(u, 8)
        while gi[0] < len(groups) and can_issue(gi[0], u):
            emit_group(gi[0])
            gi[0] += 1
        need = max(last_ds[q * 9], last_ds[q * 9 + 1 + t])
        e(f"s_wait_dscnt {min(63, ds_count[0] - 1 - need):#x}")
        if t == 7:  # all LDS reads of step q done -> refill its slot
            last_of_step = max(v for k, v in last_ds.items() if groups[k][1] == q)
            e(f"s_wait_dscnt {min(63, ds_count[0] - 1 - last_of_step):#x}")
            j = next_step[0]
            if j < NSTEP:
                issue_step(j, j)
                if j == NSTEP - 1:
                    swap_in_next()
            else:
                issue_step(j - NSTEP, f"next{j - NSTEP}")
            next_step[0] += 1
        p = q % 2
        a = VWR + 8 * (u % 4)
        e("s_set_vgpr_msb 0x50")  # D, C in the high page
        b = VX0 + 16 * p
        d = acc(t, bank)
        mods = "matrix_a_fmt:MATRIX_FMT_FP4"
        if t % 2:
            mods += " matrix_a_scale:MATRIX_SCALE_ROW1"
        cin = "0" if q == 0 else f"v[{d}:{d + 7}]"
        e(
            f"v_wmma_scale_f32_16x16x128_f8f6f4 v[{d}:{d + 7}], v[{a}:{a + 7}], v[{b}:{b + 15}], {cin}, "
            f"v{VSC[p] + t // 2}, v{VSC[p] + 4} {mods}"
        )
        last_read[("X", p)] = valu[0]
        last_read[("W", u % 4)] = valu[0]
        valu[0] += 1
        e("s_set_vgpr_msb 0")
    assert gi[0] == len(groups) and next_step[0] == NSTEP + NS
    assert tdm_log[-NS:] == [f"next{j}" for j in range(NS)]
    e("s_mov_b32 s104, s4")
    e("s_mov_b32 s105, s5")
    e("s_add_co_u32 s29, s29, 1")
    e("s_min_u32 s29, s29, 2")
    e("s_cmp_lg_u32 s2, 0")
    e(f"s_cbranch_scc1 .Litem{1 - bank}")
    EPI[0] = True
    e("s_wait_dscnt 0x0")
    blk_store(bank)
    blk_reduce(final=True)
    e("s_branch .Lend")
    EPI[0] = False


body(0)
body(1)
lab(".Lend")
e("s_wait_tensorcnt 0x0")
e("s_wait_asynccnt 0x0")
e("s_wait_storecnt 0x0")
e("s_endpgm")
lab(".Lfunc_end")
e(f".size\t{SYM}, .Lfunc_end-{SYM}")

KA = 112
out.append(
    f"""
	.rodata
	.p2align 6
	.amdhsa_kernel {SYM}
		.amdhsa_group_segment_fixed_size {LDS}
		.amdhsa_kernarg_size {KA}
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_wavefront_size32 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 512
		.amdhsa_next_free_sgpr 106
		.amdhsa_reserve_vcc 1
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
	.end_amdhsa_kernel
	.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
amdhsa.kernels:
  - .name: {SYM}
    .symbol: {SYM}.kd
    .kernarg_segment_size: {KA}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: {LDS}
    .private_segment_fixed_size: 0
    .wavefront_size: 32
    .sgpr_count: 108
    .vgpr_count: 512
    .max_flat_workgroup_size: 128
    .args:
"""
    + "".join(
        f"      - {{ .offset: {o}, .size: 8, .value_kind: global_buffer, .address_space: global }}\n"
        for o in range(0, 72, 8)
    )
    + "".join(f"      - {{ .offset: {o}, .size: 4, .value_kind: by_value }}\n" for o in range(72, 104, 4))
    + "      - { .offset: 104, .size: 8, .value_kind: global_buffer, .address_space: global }\n"
    + "...\n\t.end_amdgpu_metadata\n"
)
with open(P["OUT"], "w") as f:
    f.write("\n".join(out) + "\n")
print(f"{P['OUT']}: NS={NS} G={G} slot={SLOT} B, LDS={LDS} B, {sum(1 for l in out if 'v_wmma' in l)} wmma")
