#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Shared ISA helpers and 2-row sparse union / softmax / epilogue builders for
QSA prefill attention WMMA kernels (gfx1201 RDNA4 & gfx1151 RDNA3.5).
"""

# Shared LDS layout (all 3 kernels fit in 14,352 B <= 16 KiB -> 4 WGs/CU):
#   Union build phase (only when is_joint_dense == 0, before tile loop):
#     0     .. 4095  : L_0[1024] u32
#     4096  .. 8191  : L_1[1024] u32
#     8192  .. 8207  : M[-4..-1] sentinels (0xFFFFFFFF)
#     8208  .. 14335 : M[0..1531] merged list + sentinel tail
#     14336 .. 14351 : WC[4] wave counts
#     Dedup reads M (8204..12816) and writes UL[0..su+3] into 0..4159.
#   Tile loop phase:
#     0     .. 4159  : UL[1040] u32 (live throughout tile loop in sparse union mode)
#     4160  .. 14351 : kernel-specific S_part / V_T / sb_tmp (<= 10,192 B)
LDS_UL = 0
LDS_L0 = 0
LDS_L1 = 4096
LDS_MF = 8192
LDS_MM = 8208
LDS_WC = 14336
LDS_SPART = 4160
LDS_TOTAL = 14352

SENT = 0xFFFFFFFF
MASK_VAL_HEX = "0xF149F2CA"  # -1e30f (finite masked score)
M_INIT_HEX = "0xE0AD78EC"  # -1e20f (finite initial running max; avoids NaN on all-masked tiles)


class AsmCtx:
    """Thin dual-arch (gfx1201 / gfx1151) LLVM AMDGPU assembly emitter."""

    def __init__(self, arch: str):
        assert arch in ("gfx1201", "gfx1151")
        self.arch = arch
        self.is12 = arch == "gfx1201"
        self.lines = []

    def e(self, s: str):
        self.lines.append(s)

    def wait_lgkm(self, n: int = 0):
        self.e(f"    s_wait_dscnt {n}" if self.is12 else f"    s_waitcnt lgkmcnt({n})")

    def wait_km(self, n: int = 0):
        self.e(f"    s_wait_kmcnt {n}" if self.is12 else f"    s_waitcnt lgkmcnt({n})")

    def wait_vm(self, n: int = 0):
        self.e(f"    s_wait_loadcnt {n}" if self.is12 else f"    s_waitcnt vmcnt({n})")

    def barrier(self):
        if self.is12:
            self.e("    s_barrier_signal -1")
            self.e("    s_barrier_wait -1")
        else:
            self.e("    s_barrier")

    def s_add(self, d, a, b):
        self.e(f"    s_add_co_u32 {d}, {a}, {b}" if self.is12 else f"    s_add_u32 {d}, {a}, {b}")

    def s_addc(self, d, a, b):
        self.e(f"    s_add_co_ci_u32 {d}, {a}, {b}" if self.is12 else f"    s_addc_u32 {d}, {a}, {b}")

    def s_sub(self, d, a, b):
        self.e(f"    s_sub_co_u32 {d}, {a}, {b}" if self.is12 else f"    s_sub_u32 {d}, {a}, {b}")

    def s_subb(self, d, a, b):
        self.e(f"    s_sub_co_ci_u32 {d}, {a}, {b}" if self.is12 else f"    s_subb_u32 {d}, {a}, {b}")

    def vmin_f32(self, d, a, b):
        self.e(f"    v_min_num_f32_e32 {d}, {a}, {b}" if self.is12 else f"    v_min_f32_e32 {d}, {a}, {b}")

    def vmax_f32(self, d, a, b):
        self.e(f"    v_max_num_f32_e32 {d}, {a}, {b}" if self.is12 else f"    v_max_f32_e32 {d}, {a}, {b}")

    def cvt_f32_f16(self, d, s):
        op = "v_cvt_f32_f16_e32" if self.is12 else "v_cvt_f32_f16_e64"
        self.e(f"    {op} {d}, {s}")

    def cvt_f16_f32(self, d, s):
        op = "v_cvt_f16_f32_e32" if self.is12 else "v_cvt_f16_f32_e64"
        self.e(f"    {op} {d}, {s}")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def emit_prologue_dispatch(ctx: AsmCtx, kname: str):
    """Emit entry, kernarg load, KV-head-major pair dispatch, and dense/sparse check.

    Live on exit:
      s[4:5]=out, s[6:7]=Q, s[8:9]=K_cache, s[10:11]=V_cache, s[12:13]=gate, s[14:15]=sel,
      s16=pos0, s17=nrows, s18=scale, s20=qd (0..3), s22=g (0..1), s23=pair,
      s24=row0, s25=row1_clamped, s26=r1 (causal max), s28=is_joint_dense (1 or 0),
      s29=MASK_VAL (-1e30f), s30=M_INIT (-1e20f),
      v0=tid (0..127), v1=lane (0..31), v2=col/m (0..15), v3=half (0..1), v4=(lane^16)*4.
    """
    e = ctx.e
    e(".text")
    e(f".globl {kname}")
    e(".p2align 8")
    e(f".type {kname},@function")
    e(f"{kname}:")
    if ctx.is12:
        e("    s_mov_b32 s2, ttmp9")
    e("    s_load_b512 s[4:19], s[0:1], 0x0")
    e("    v_and_b32_e32 v1, 31, v0")  # lane (0..31)
    e("    v_lshrrev_b32_e32 v2, 5, v0")
    e("    v_readfirstlane_b32 s20, v2")  # qd = wave (0..3)
    e("    v_and_b32_e32 v2, 15, v1")  # col = m (0..15)
    e("    v_lshrrev_b32_e32 v3, 4, v1")  # half (0 or 1)
    e("    v_xor_b32_e32 v4, 16, v1")
    e("    v_lshlrev_b32_e32 v4, 2, v4")  # (lane ^ 16) * 4
    ctx.wait_km(0)

    # KV-head-major pair dispatch: n_pairs = (nrows + 1) >> 1 -> s21
    ctx.s_add("s21", "s17", "1")
    e("    s_lshr_b32 s21, s21, 1")
    e("    s_cmp_ge_u32 s2, s21")
    e("    s_cselect_b32 s22, 1, 0")  # g (KV head 0 or 1)
    e("    s_cselect_b32 s23, s21, 0")
    ctx.s_sub("s23", "s2", "s23")  # pair (0..n_pairs-1)
    e("    s_lshl_b32 s24, s23, 1")  # row0 = pair * 2
    e("    s_cmp_ge_u32 s24, s17")
    e("    s_cbranch_scc1 .Lexit")

    # row1_clamped = min(row0 + 1, nrows - 1) -> s25; r1 = pos0 + row1_clamped -> s26
    ctx.s_add("s25", "s24", "1")
    ctx.s_sub("s26", "s17", "1")
    e("    s_cmp_gt_u32 s25, s26")
    e("    s_cselect_b32 s25, s26, s25")
    ctx.s_add("s26", "s16", "s25")  # r1 = pos0 + row1_clamped
    ctx.s_add("s27", "s26", "1")
    e("    s_lshr_b32 s27, s27, 2")  # nv1 = (r1 + 1) >> 2
    e("    s_cmp_le_u32 s27, 512")
    e("    s_cselect_b32 s28, 1, 0")  # is_joint_dense (1 iff nv1 <= 512)
    e(f"    s_mov_b32 s29, {MASK_VAL_HEX}")  # -1e30f
    e(f"    s_mov_b32 s30, {M_INIT_HEX}")  # -1e20f


def emit_union_build(ctx: AsmCtx):
    """Build sorted, deduplicated 2-row block union in LDS_UL (0..4159) when s28 == 0.

    Sets s39 = n_tiles (both dense and sparse union).
    Clobbers v[8:59] and s[62:79] only; preserves v[0:4], s[0:30], s[58:61].
    """
    e = ctx.e
    e("    s_cmp_eq_u32 s28, 1")
    e("    s_cbranch_scc0 .Lunion_build")
    ctx.s_add("s39", "s26", "16")
    e("    s_lshr_b32 s39, s39, 4")  # dense n_tiles = ceil((r1 + 1) / 16)
    e("    s_branch .Lunion_done")

    e(".Lunion_build:")
    # Per-row scalars for j = 0, 1:
    #   s62/s63 = n_j, s64/s65 = sparse_j (-1 or 0), s66/s67 = nv_j, s[68:69]/s[70:71] = sel_j
    # Temps: s72..s77
    for j in range(2):
        ctx.s_add("s72", "s24", str(j))  # b_j = row0 + j
        ctx.s_add("s73", "s16", "s72")  # r_j = pos0 + b_j
        ctx.s_add("s74", "s73", "1")  # r_j + 1
        e("    s_lshr_b32 s75, s74, 2")  # nv_j
        e("    s_and_b32 s76, s74, 3")  # tail_j
        e(f"    s_lshr_b32 s{62 + j}, s73, 2")
        ctx.s_add(f"s{62 + j}", f"s{62 + j}", "1")  # dense n_j = (r_j >> 2) + 1
        e("    s_cmp_lg_u32 s76, 0")
        e("    s_cselect_b32 s76, 1, 0")
        ctx.s_add("s76", "s76", "512")  # sparse n_j = 512 + (tail_j > 0)
        e("    s_cmp_gt_u32 s75, 512")
        e(f"    s_cselect_b32 s{64 + j}, -1, 0")  # sparse_j
        e(f"    s_cselect_b32 s{62 + j}, s76, s{62 + j}")
        e("    s_cmp_lt_u32 s72, s17")
        e(f"    s_cselect_b32 s{62 + j}, s{62 + j}, 0")
        e(f"    s_cselect_b32 s{64 + j}, s{64 + j}, 0")
        e(f"    s_mov_b32 s{66 + j}, s75")  # nv_j
        e(f"    s_lshl_b32 s{68 + 2 * j}, s72, 12")
        ctx.s_add(f"s{68 + 2 * j}", f"s{68 + 2 * j}", "16")
        ctx.s_add(f"s{68 + 2 * j}", "s14", f"s{68 + 2 * j}")
        ctx.s_addc(f"s{69 + 2 * j}", "s15", "0")

    # Phase 1: load sel[b_j][4..] into v[16:19] (j=0) and v[20:23] (j=1); fill M with sentinels
    e("    v_lshlrev_b32_e32 v8, 2, v0")  # 4 * tid
    for j in range(2):
        e(f"    s_cmp_lg_u32 s{64 + j}, 0")
        e(f"    s_cbranch_scc0 .Lunosel{j}")
        for s in range(4):
            e(f"    global_load_b32 v{16 + 4 * j + s}, v8, s[{68 + 2 * j}:{69 + 2 * j}] offset:{512 * s}")
        e(f".Lunosel{j}:")

    e(f"    v_mov_b32_e32 v10, {SENT:#x}")
    e("    v_mov_b32_e32 v11, v10")
    e("    v_mov_b32_e32 v12, v10")
    e("    v_mov_b32_e32 v13, v10")
    e("    v_lshlrev_b32_e32 v9, 4, v0")  # 16 * tid
    for it in range(3):
        e(f"    ds_store_b128 v9, v[10:13] offset:{LDS_MF + 2048 * it}")
    ctx.wait_vm(0)

    # Write L_0 (0..4095) and L_1 (4096..8191), sentinel padded to 1024 entries each
    for j in range(2):
        l_off = LDS_L0 if j == 0 else LDS_L1
        for s in range(8):
            e(f"    v_add_nc_u32_e32 v24, {128 * s}, v0")
            if s < 4:
                e(f"    v_cndmask_b32_e64 v25, v24, v{16 + 4 * j + s}, s{64 + j}")
            elif s == 4:
                e(f"    v_mov_b32_e32 v26, s{66 + j}")
                e(f"    v_cndmask_b32_e64 v25, v24, v26, s{64 + j}")
            else:
                e("    v_mov_b32_e32 v25, v24")
            e(f"    v_lshl_or_b32 v25, v25, 4, {1 << j}")
            e(f"    v_cmp_gt_u32_e32 vcc_lo, s{62 + j}, v24")
            e(f"    v_cndmask_b32_e32 v25, {SENT:#x}, v25, vcc_lo")
            e(f"    ds_store_b32 v8, v25 offset:{l_off + 512 * s}")
    ctx.wait_lgkm(0)
    ctx.barrier()

    # Phase 2: merge-by-rank L_0 and L_1 -> M (at LDS_MM = 8208)
    el = [
        (LDS_L0 if a == 0 else LDS_L1, 128 * s, LDS_L1 if a == 0 else LDS_L0, 62 + a)
        for a in range(2)
        for s in range(5)
    ]
    for i, (sb, ks, ob, ns) in enumerate(el):
        e(f"    ds_load_b32 v{30 + i}, v8 offset:{sb + 4 * ks}")
        e(f"    v_mov_b32_e32 v{40 + i}, {ob}")
    ctx.wait_lgkm(0)
    for st in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        for i in range(len(el)):
            e(f"    ds_load_b32 v{50 + i}, v{40 + i} offset:{4 * (st - 1)}")
        ctx.wait_lgkm(0)
        for i in range(len(el)):
            e(f"    v_cmp_lt_u32_e32 vcc_lo, v{50 + i}, v{30 + i}")
            e(f"    v_cndmask_b32_e64 v{50 + i}, 0, {4 * st}, vcc_lo")
            e(f"    v_add_nc_u32_e32 v{40 + i}, v{40 + i}, v{50 + i}")
    for i, (sb, ks, ob, ns) in enumerate(el):
        imm = (LDS_MM + 4 * ks - ob) & 0xFFFFFFFF
        e(f"    v_add3_u32 v{50 + i}, v{40 + i}, v8, {imm:#x}")
        e(f"    v_add_nc_u32_e32 v24, {ks}, v0")
        e(f"    v_cmp_gt_u32_e32 vcc_lo, s{ns}, v24")
        e("    s_and_saveexec_b32 s72, vcc_lo")
        e(f"    ds_store_b32 v{50 + i}, v{30 + i}")
        e("    s_mov_b32 exec_lo, s72")
    ctx.s_add("s77", "s62", "s63")  # n = n_0 + n_1 (<= 1026)
    ctx.wait_lgkm(0)
    ctx.barrier()

    # Phase 3: dedup M (8204..12816) -> UL (0..4159). Ballots reuse s[66:74], temps s75/s76/s78/s79
    e("    s_mul_i32 s72, s20, 288")
    e("    v_add_nc_u32_e32 v24, s72, v1")  # k0 = 288*qd + lane
    e(f"    v_lshl_add_u32 v25, v24, 2, {LDS_MM - 4}")  # &M[k0 - 1]
    e("    s_mov_b32 s75, 0")  # per-wave count
    for c in range(9):
        for q in range(3):
            e(f"    ds_load_b32 v{30 + 3 * c + q}, v25 offset:{128 * c + 4 * q}")
    ctx.wait_lgkm(0)
    for c in range(9):
        b = 30 + 3 * c
        e(f"    v_xor_b32_e32 v26, v{b}, v{b + 1}")
        e("    v_cmp_lt_u32_e64 s76, 15, v26")  # (M[k-1] ^ M[k]) > 15 -> new block
        e(f"    v_add_nc_u32_e32 v27, {32 * c}, v24")
        e("    v_cmp_gt_u32_e32 vcc_lo, s77, v27")  # k < n
        e(f"    s_and_b32 s{66 + c}, vcc_lo, s76")
        e(f"    s_bcnt1_i32_b32 s76, s{66 + c}")
        ctx.s_add("s75", "s75", "s76")
    e("    v_mov_b32_e32 v26, s75")
    e("    s_lshl_b32 s76, s20, 2")
    e("    v_mov_b32_e32 v27, s76")
    e("    s_mov_b32 exec_lo, 1")
    e(f"    ds_store_b32 v27, v26 offset:{LDS_WC}")
    e("    s_mov_b32 exec_lo, -1")
    ctx.wait_lgkm(0)
    ctx.barrier()

    e("    v_mov_b32_e32 v27, 0")
    e(f"    ds_load_b128 v[16:19], v27 offset:{LDS_WC}")
    ctx.wait_lgkm(0)
    e("    s_mov_b32 s75, 0")  # wave exclusive offset
    e("    s_mov_b32 s78, 0")  # total union count su
    for i in range(4):
        e(f"    v_readfirstlane_b32 s76, v{16 + i}")
        e(f"    s_cmp_lt_u32 {i}, s20")
        e("    s_cselect_b32 s79, s76, 0")
        ctx.s_add("s75", "s75", "s79")
        ctx.s_add("s78", "s78", "s76")

    e("    v_lshlrev_b32_e64 v14, v1, 1")  # 1 << lane
    e("    v_subrev_nc_u32_e32 v14, 1, v14")  # (1 << lane) - 1
    for c in range(9):
        b = 30 + 3 * c
        e(f"    v_and_b32_e32 v25, 15, v{b + 1}")
        e(f"    v_xor_b32_e32 v26, v{b + 1}, v{b + 2}")
        e("    v_cmp_ge_u32_e32 vcc_lo, 15, v26")
        e(f"    v_cndmask_b32_e32 v26, 0, v{b + 2}, vcc_lo")
        e("    v_and_or_b32 v25, v26, 15, v25")
        e(f"    v_and_or_b32 v25, v{b + 1}, 0xfffffff0, v25")
        e(f"    v_and_b32_e32 v26, s{66 + c}, v14")
        e("    v_bcnt_u32_b32 v26, v26, s75")
        e(f"    v_lshl_add_u32 v26, v26, 2, {LDS_UL}")
        e(f"    s_mov_b32 exec_lo, s{66 + c}")
        e("    ds_store_b32 v26, v25")
        e("    s_mov_b32 exec_lo, -1")
        e(f"    s_bcnt1_i32_b32 s76, s{66 + c}")
        ctx.s_add("s75", "s75", "s76")

    # Wave 0 pads UL[su .. su+2] with 0 (block 0, row_mask 0)
    e("    s_cmp_eq_u32 s20, 0")
    e("    s_cbranch_scc0 .Lunopad")
    e("    v_add_nc_u32_e32 v26, s78, v1")
    e(f"    v_lshl_add_u32 v26, v26, 2, {LDS_UL}")
    e("    v_mov_b32_e32 v25, 0")
    e("    s_mov_b32 exec_lo, 7")
    e("    ds_store_b32 v26, v25")
    e("    s_mov_b32 exec_lo, -1")
    e(".Lunopad:")
    ctx.s_add("s39", "s78", "3")
    e("    s_lshr_b32 s39, s39, 2")  # sparse union n_tiles = ceil(su / 4)
    ctx.wait_lgkm(0)
    ctx.barrier()
    e(".Lunion_done:")


def emit_col_addr_setup(ctx: AsmCtx, v_tmp: int):
    """Setup per-col Q/gate/out addressing for all 16 columns (row0 in 0..7, row1_clamped in 8..15).

    Outputs:
      v0 = row_bit (1 for col < 8, 2 for col >= 8) -- reuses dead tid register
      v6 = r_c = pos0 + row_c (causal limit per col)
      v7 = ((row_c * 16 + h_c) * 256 + qd * 64) * 4 (byte offset into Q / gate / out)
    """
    e = ctx.e
    e("    v_and_b32_e32 v5, 7, v2")  # col & 7
    e("    s_lshl_b32 s31, s22, 3")  # g * 8
    e("    v_add_nc_u32_e32 v5, s31, v5")  # h_c (0..15)
    e("    v_cmp_le_u32_e32 vcc_lo, 8, v2")  # col >= 8
    e(f"    v_mov_b32_e32 v{v_tmp}, s25")
    e(f"    v_cndmask_b32_e32 v6, s24, v{v_tmp}, vcc_lo")  # row_c
    e("    v_cndmask_b32_e64 v0, 1, 2, vcc_lo")  # row_bit (1 or 2)
    e("    v_lshlrev_b32_e32 v7, 4, v6")
    e("    v_add_nc_u32_e32 v7, v7, v5")
    e("    v_lshlrev_b32_e32 v7, 10, v7")  # rh * 1024
    e("    s_lshl_b32 s31, s20, 8")  # qd * 256
    e("    v_add_nc_u32_e32 v7, s31, v7")  # base byte offset into Q / gate / out
    e("    v_add_nc_u32_e32 v6, s16, v6")  # r_c = pos0 + row_c


def emit_tile_cells(ctx: AsmCtx, v_cell: int, v_t: int):
    """Compute v_cell = cell_pos[m] and s49 = valid_cell_mask (cell_pos <= r1).

    In sparse union mode, also loads the 4 union entries of this tile into s[52:55].
    Uses scratch v[v_t : v_t+3], s50.
    """
    e = ctx.e
    e("    s_cmp_eq_u32 s28, 1")
    e("    s_cbranch_scc0 .Lcell_union")
    e("    s_lshl_b32 s50, s48, 4")  # tile * 16
    e(f"    v_add_nc_u32_e32 v{v_cell}, s50, v2")
    e(f"    v_cmp_ge_u32_e32 vcc_lo, s26, v{v_cell}")
    e("    s_mov_b32 s49, vcc_lo")
    e("    s_branch .Lcell_ready")

    e(".Lcell_union:")
    e("    s_lshl_b32 s50, s48, 4")  # tile * 16 bytes in LDS_UL
    e(f"    v_mov_b32_e32 v{v_t}, s50")
    e(f"    ds_load_b128 v[{v_t}:{v_t + 3}], v{v_t} offset:{LDS_UL}")
    ctx.wait_lgkm(0)
    for k in range(4):
        e(f"    v_readfirstlane_b32 s{52 + k}, v{v_t + k}")
    e(f"    v_lshrrev_b32_e32 v{v_t}, 2, v2")  # blk_idx = m >> 2
    e(f"    v_and_b32_e32 v{v_t + 1}, 3, v2")  # cell_in_blk = m & 3
    e(f"    v_mov_b32_e32 v{v_cell}, s52")
    for k in (1, 2, 3):
        e(f"    v_cmp_eq_u32_e32 vcc_lo, {k}, v{v_t}")
        e(f"    v_mov_b32_e32 v{v_t + 2}, s{52 + k}")
        e(f"    v_cndmask_b32_e32 v{v_cell}, v{v_cell}, v{v_t + 2}, vcc_lo")
    e(f"    v_lshrrev_b32_e32 v{v_cell}, 4, v{v_cell}")
    e(f"    v_lshl_or_b32 v{v_cell}, v{v_cell}, 2, v{v_t + 1}")
    e(f"    v_cmp_ge_u32_e32 vcc_lo, s26, v{v_cell}")
    e("    s_mov_b32 s49, vcc_lo")
    e(".Lcell_ready:")


def emit_spart_reduce(ctx: AsmCtx, s_base: int, tmp_base: int, slot_stride: int):
    """Fixed-order 0+1+2+3 lane-major LDS reduction of S_part[0..3] across 4 waves.

    Both gfx1201 and gfx1151 use 2x ds_store_b128 + 8x ds_load_b128.
    Requires v42 = LDS_SPART + qd*slot_stride + lane*32, v43 = LDS_SPART + lane*32.
    """
    e = ctx.e
    e(f"    ds_store_b128 v42, v[{s_base}:{s_base + 3}] offset:0")
    e(f"    ds_store_b128 v42, v[{s_base + 4}:{s_base + 7}] offset:16")
    ctx.wait_lgkm(0)
    ctx.barrier()

    # Issue all 4 wave loads (for q=0 into s_base, q=1..3 into tmp_base / pipelined)
    e(f"    ds_load_b128 v[{s_base}:{s_base + 3}], v43 offset:0")
    e(f"    ds_load_b128 v[{s_base + 4}:{s_base + 7}], v43 offset:16")
    for q in range(1, 4):
        e(f"    ds_load_b128 v[{tmp_base}:{tmp_base + 3}], v43 offset:{q * slot_stride + 0}")
        e(f"    ds_load_b128 v[{tmp_base + 4}:{tmp_base + 7}], v43 offset:{q * slot_stride + 16}")
        ctx.wait_lgkm(0)
        for r in range(8):
            e(f"    v_add_f32_e32 v{s_base + r}, v{s_base + r}, v{tmp_base + r}")
    ctx.barrier()


def emit_score_mask(ctx: AsmCtx, s_base: int, vt0: int, vt1: int, vt2: int, vt3: int):
    """Mask out-of-bounds, causal, and union-row-excluded positions to s29 (-1e30f)."""
    e = ctx.e
    e("    s_cmp_eq_u32 s28, 1")
    e("    s_cbranch_scc0 .Lmask_union")
    # Dense causal mask
    e("    s_lshl_b32 s50, s48, 4")
    if ctx.is12:
        e(f"    v_lshlrev_b32_e32 v{vt0}, 3, v3")
        e(f"    v_add_nc_u32_e32 v{vt0}, s50, v{vt0}")
        step = 1
    else:
        e(f"    v_add_nc_u32_e32 v{vt0}, s50, v3")
        step = 2
    for r in range(8):
        e(f"    v_cmp_le_u32_e32 vcc_lo, v{vt0}, v6")
        e(f"    v_cndmask_b32_e32 v{s_base + r}, s29, v{s_base + r}, vcc_lo")
        if r < 7:
            e(f"    v_add_nc_u32_e32 v{vt0}, {step}, v{vt0}")
    e("    s_branch .Lmask_done")

    e(".Lmask_union:")
    e(f"    v_mov_b32_e32 v{vt3}, 0x7FFFFFF0")  # sentinel > any valid r_c
    if ctx.is12:
        # half=0: blocks s52 (r=0..3), s53 (r=4..7); half=1: blocks s54 (r=0..3), s55 (r=4..7)
        e("    v_cmp_eq_u32_e32 vcc_lo, 0, v3")
        e(f"    v_mov_b32_e32 v{vt1}, s52")
        e(f"    v_mov_b32_e32 v{vt2}, s54")
        e(f"    v_cndmask_b32_e32 v{vt0}, v{vt2}, v{vt1}, vcc_lo")  # ea
        e(f"    v_mov_b32_e32 v{vt1}, s53")
        e(f"    v_mov_b32_e32 v{vt2}, s55")
        e(f"    v_cndmask_b32_e32 v{vt1}, v{vt2}, v{vt1}, vcc_lo")  # eb
        for e_reg, r_off in ((vt0, 0), (vt1, 4)):
            e(f"    v_and_b32_e32 v{vt2}, v{e_reg}, v0")
            e(f"    v_lshrrev_b32_e32 v{e_reg}, 4, v{e_reg}")
            e(f"    v_lshlrev_b32_e32 v{e_reg}, 2, v{e_reg}")
            e(f"    v_cmp_ne_u32_e32 vcc_lo, 0, v{vt2}")
            e(f"    v_cndmask_b32_e32 v{e_reg}, v{vt3}, v{e_reg}, vcc_lo")
            for k in range(4):
                e(f"    v_cmp_le_u32_e32 vcc_lo, v{e_reg}, v6")
                e(f"    v_cndmask_b32_e32 v{s_base + r_off + k}, s29, v{s_base + r_off + k}, vcc_lo")
                if k < 3:
                    e(f"    v_add_nc_u32_e32 v{e_reg}, 1, v{e_reg}")
    else:
        # gfx1151: row = 2*r + half -> block b = r >> 1 owns r = 2*b (pos = blk*4 + half) and 2*b+1 (+2)
        for b in range(4):
            e(f"    v_and_b32_e32 v{vt1}, s{52 + b}, v0")
            e(f"    s_lshr_b32 s50, s{52 + b}, 4")
            e("    s_lshl_b32 s50, s50, 2")
            e(f"    v_add_nc_u32_e32 v{vt0}, s50, v3")
            e(f"    v_cmp_ne_u32_e32 vcc_lo, 0, v{vt1}")
            e(f"    v_cndmask_b32_e32 v{vt0}, v{vt3}, v{vt0}, vcc_lo")
            e(f"    v_cmp_le_u32_e32 vcc_lo, v{vt0}, v6")
            e(f"    v_cndmask_b32_e32 v{s_base + 2 * b}, s29, v{s_base + 2 * b}, vcc_lo")
            e(f"    v_add_nc_u32_e32 v{vt0}, 2, v{vt0}")
            e(f"    v_cmp_le_u32_e32 vcc_lo, v{vt0}, v6")
            e(f"    v_cndmask_b32_e32 v{s_base + 2 * b + 1}, s29, v{s_base + 2 * b + 1}, vcc_lo")
    e(".Lmask_done:")


def emit_online_softmax(ctx: AsmCtx, s_base: int, vt0: int, vt1: int, vt2: int, vt3: int, vt4: int):
    """Online softmax on S[0..7] -> P[0..7] in place in v[s_base : s_base+7], rescales O[8..39]."""
    e = ctx.e
    e(".Lsoftmax:")
    ctx.vmax_f32(f"v{vt0}", f"v{s_base + 0}", f"v{s_base + 1}")
    ctx.vmax_f32(f"v{vt1}", f"v{s_base + 2}", f"v{s_base + 3}")
    ctx.vmax_f32(f"v{vt2}", f"v{s_base + 4}", f"v{s_base + 5}")
    ctx.vmax_f32(f"v{vt3}", f"v{s_base + 6}", f"v{s_base + 7}")
    ctx.vmax_f32(f"v{vt0}", f"v{vt0}", f"v{vt1}")
    ctx.vmax_f32(f"v{vt2}", f"v{vt2}", f"v{vt3}")
    ctx.vmax_f32(f"v{vt0}", f"v{vt0}", f"v{vt2}")
    e(f"    ds_bpermute_b32 v{vt1}, v4, v{vt0}")
    ctx.wait_lgkm(0)
    ctx.vmax_f32(f"v{vt0}", f"v{vt0}", f"v{vt1}")  # m_tile

    ctx.vmax_f32(f"v{vt2}", "v40", f"v{vt0}")  # m_new
    e(f"    v_sub_f32_e32 v{vt1}, v40, v{vt2}")
    e(f"    v_exp_f32_e32 v{vt1}, v{vt1}")  # alpha
    e(f"    v_mov_b32_e32 v40, v{vt2}")  # m_run = m_new

    for r in range(8):
        e(f"    v_sub_f32_e32 v{s_base + r}, v{s_base + r}, v{vt2}")
        e(f"    v_exp_f32_e32 v{s_base + r}, v{s_base + r}")

    e(f"    v_add_f32_e32 v{vt0}, v{s_base + 0}, v{s_base + 1}")
    e(f"    v_add_f32_e32 v{vt2}, v{s_base + 2}, v{s_base + 3}")
    e(f"    v_add_f32_e32 v{vt3}, v{s_base + 4}, v{s_base + 5}")
    e(f"    v_add_f32_e32 v{vt4}, v{s_base + 6}, v{s_base + 7}")
    e(f"    v_add_f32_e32 v{vt0}, v{vt0}, v{vt2}")
    e(f"    v_add_f32_e32 v{vt3}, v{vt3}, v{vt4}")
    e(f"    v_add_f32_e32 v{vt0}, v{vt0}, v{vt3}")
    e(f"    ds_bpermute_b32 v{vt2}, v4, v{vt0}")
    ctx.wait_lgkm(0)
    e(f"    v_add_f32_e32 v{vt0}, v{vt0}, v{vt2}")
    e(f"    v_fmac_f32_e32 v{vt0}, v41, v{vt1}")
    e(f"    v_mov_b32_e32 v41, v{vt0}")  # l_run

    # Rescale O[0..31] *= alpha (O starts at 0 and alpha is finite in [0,1])
    for r in range(8, 40):
        e(f"    v_mul_f32_e32 v{r}, v{vt1}, v{r}")


def emit_epilogue(ctx: AsmCtx, vt_addr: int, vt_g: int):
    """Fused epilogue: out = (O / l_run) * sigmoid(gate). Uses b128 batches on gfx1201.

    Uses v[vt_g : vt_g+7] as gate load scratch.
    """
    e = ctx.e
    e("    v_rcp_f32_e32 v41, v41")  # 1 / l_run
    ctx.s_add("s51", "s24", "1")
    e("    s_cmp_lt_u32 s51, s17")
    e("    s_cselect_b32 s50, 16, 8")  # store 16 cols if row0+1 < nrows else 8
    e("    v_cmp_gt_u32_e32 vcc_lo, s50, v2")
    e("    s_and_saveexec_b32 s51, vcc_lo")

    if ctx.is12:
        e(f"    v_lshlrev_b32_e32 v{vt_addr}, 5, v3")  # half * 32 B
        e(f"    v_add_nc_u32_e32 v{vt_addr}, v7, v{vt_addr}")
        for db in range(4):
            off = db * 64
            e(f"    global_load_b128 v[{vt_g}:{vt_g + 3}], v{vt_addr}, s[12:13] offset:{off + 0}")
            e(f"    global_load_b128 v[{vt_g + 4}:{vt_g + 7}], v{vt_addr}, s[12:13] offset:{off + 16}")
            ctx.wait_vm(0)
            for r in range(8):
                e(f"    v_mul_f32_e32 v{vt_g + r}, 0xBFB8AA3B, v{vt_g + r}")
                e(f"    v_exp_f32_e32 v{vt_g + r}, v{vt_g + r}")
                e(f"    v_add_f32_e32 v{vt_g + r}, 1.0, v{vt_g + r}")
                e(f"    v_rcp_f32_e32 v{vt_g + r}, v{vt_g + r}")
                e(f"    v_mul_f32_e32 v{8 + db * 8 + r}, v{8 + db * 8 + r}, v41")
                e(f"    v_mul_f32_e32 v{8 + db * 8 + r}, v{8 + db * 8 + r}, v{vt_g + r}")
            e(f"    global_store_b128 v{vt_addr}, v[{8 + db * 8}:{8 + db * 8 + 3}], s[4:5] offset:{off + 0}")
            e(f"    global_store_b128 v{vt_addr}, v[{8 + db * 8 + 4}:{8 + db * 8 + 7}], s[4:5] offset:{off + 16}")
    else:
        e(f"    v_lshlrev_b32_e32 v{vt_addr}, 2, v3")  # half * 4 B (stride 8 B per r)
        e(f"    v_add_nc_u32_e32 v{vt_addr}, v7, v{vt_addr}")
        for db in range(4):
            for r in range(8):
                off = db * 64 + r * 8
                e(f"    global_load_b32 v{vt_g + r}, v{vt_addr}, s[12:13] offset:{off}")
            ctx.wait_vm(0)
            for r in range(8):
                e(f"    v_mul_f32_e32 v{vt_g + r}, 0xBFB8AA3B, v{vt_g + r}")
                e(f"    v_exp_f32_e32 v{vt_g + r}, v{vt_g + r}")
                e(f"    v_add_f32_e32 v{vt_g + r}, 1.0, v{vt_g + r}")
                e(f"    v_rcp_f32_e32 v{vt_g + r}, v{vt_g + r}")
                e(f"    v_mul_f32_e32 v{8 + db * 8 + r}, v{8 + db * 8 + r}, v41")
                e(f"    v_mul_f32_e32 v{8 + db * 8 + r}, v{8 + db * 8 + r}, v{vt_g + r}")
                off = db * 64 + r * 8
                e(f"    global_store_b32 v{vt_addr}, v{8 + db * 8 + r}, s[4:5] offset:{off}")

    e("    s_mov_b32 exec_lo, s51")
    e(".Lexit:")
    e("    s_endpgm")


def emit_kv8_base_setup(ctx: AsmCtx):
    """Derive sb_off64 = Q4_MAX_SEQ * 512 from V_cache - K_cache = Q4_MAX_SEQ * 544
    and offset K_u8 (s[8:9]), V_u8 (s[10:11]), K_sb (s[58:59]), V_sb (s[60:61]) to (g, qd).
    """
    e = ctx.e
    ctx.s_sub("s31", "s10", "s8")
    ctx.s_subb("s32", "s11", "s9")
    e("    s_lshr_b32 s31, s31, 5")
    e("    s_lshl_b32 s32, s32, 27")
    e("    s_or_b32 s31, s31, s32")  # Q4_MAX_SEQ * 17
    e("    s_mul_i32 s31, s31, 0xf0f0f0f1")  # Q4_MAX_SEQ
    e("    s_lshl_b32 s32, s31, 9")  # sb_off_lo = Q4_MAX_SEQ * 512
    e("    s_lshr_b32 s33, s31, 23")  # sb_off_hi
    e("    s_lshl_b32 s31, s22, 4")  # g * 16
    e("    s_lshl_b32 s34, s20, 2")  # qd * 4
    ctx.s_add("s31", "s31", "s34")
    ctx.s_add("s32", "s32", "s31")
    ctx.s_addc("s33", "s33", "0")
    ctx.s_add("s58", "s8", "s32")
    ctx.s_addc("s59", "s9", "s33")
    ctx.s_add("s60", "s10", "s32")
    ctx.s_addc("s61", "s11", "s33")
    e("    s_lshl_b32 s31, s22, 8")  # g * 256
    e("    s_lshl_b32 s32, s20, 6")  # qd * 64
    ctx.s_add("s31", "s31", "s32")
    ctx.s_add("s8", "s8", "s31")
    ctx.s_addc("s9", "s9", "0")
    ctx.s_add("s10", "s10", "s31")
    ctx.s_addc("s11", "s11", "0")


def emit_sb_store_and_load(
    ctx: AsmCtx, v_sb_raw: int, v_scale_dst: int, v_bias_dst: int, v_t0: int, v_t1: int, v_t2: int
):
    """Unpack packed f16x2 (scale, bias) from v_sb_raw -> wave-private LDS sb_tmp (at s47),
    then load this lane's 8 rows into v[v_scale_dst..+7] and v[v_bias_dst..+7].

    On gfx1151, writes even m into +0..31 and odd m into +32..63 so both halves use ds_load_b128.
    Requires s36 = 0xFFFF, s47 = LDS_SB + qd*256, v46 = s47 + half*32.
    """
    e = ctx.e
    e(f"    v_and_b32_e32 v{v_t0}, s36, v{v_sb_raw}")
    e(f"    v_lshrrev_b32_e32 v{v_t1}, 16, v{v_sb_raw}")
    ctx.cvt_f32_f16(f"v{v_t0}", f"v{v_t0}")
    ctx.cvt_f32_f16(f"v{v_t1}", f"v{v_t1}")
    e("    v_cmp_eq_u32_e32 vcc_lo, 0, v3")
    e("    s_and_saveexec_b32 s50, vcc_lo")
    if ctx.is12:
        e(f"    v_lshlrev_b32_e32 v{v_t2}, 2, v2")
    else:
        # Even m -> (m>>1)*4; odd m -> 32 + (m>>1)*4 so half=0/1 read contiguous 8 floats via b128
        e(f"    v_lshrrev_b32_e32 v{v_t2}, 1, v2")
        e(f"    v_lshlrev_b32_e32 v{v_t2}, 2, v{v_t2}")
        e(f"    v_and_b32_e32 v{v_sb_raw}, 1, v2")
        e(f"    v_lshl_or_b32 v{v_t2}, v{v_sb_raw}, 5, v{v_t2}")
    e(f"    v_add_nc_u32_e32 v{v_t2}, s47, v{v_t2}")
    e(f"    ds_store_b32 v{v_t2}, v{v_t0} offset:0")
    e(f"    ds_store_b32 v{v_t2}, v{v_t1} offset:64")
    e("    s_mov_b32 exec_lo, s50")
    ctx.wait_lgkm(0)

    # Both gfx1201 and gfx1151 load 8 scales + 8 biases with 4x ds_load_b128
    e(f"    ds_load_b128 v[{v_scale_dst}:{v_scale_dst + 3}], v46 offset:0")
    e(f"    ds_load_b128 v[{v_scale_dst + 4}:{v_scale_dst + 7}], v46 offset:16")
    e(f"    ds_load_b128 v[{v_bias_dst}:{v_bias_dst + 3}], v46 offset:64")
    e(f"    ds_load_b128 v[{v_bias_dst + 4}:{v_bias_dst + 7}], v46 offset:80")
    ctx.wait_lgkm(0)


def emit_vt_u8_transpose_store(
    ctx: AsmCtx, v_src_base: int, v_p01: int, s_p23: str, v_c0: int, v_c1: int, v_c2: int, v_c3: int, v_a: int, v_b: int
):
    """Zero-bank-conflict 4x4 byte transpose of V_u8 (8 dwords in v[v_src_base..+7]) -> LDS at v44.

    v44 = LDS_VT + qd*1088 + half*576 + (m&3)*16 + (m>>2)*4.
    Writes 8x ds_store_b32 (offsets k*64) with 0 bank conflicts across all 32 lanes.
    """
    e = ctx.e
    for k in range(8):
        src = v_src_base + k
        e(f"    v_mov_b32_dpp v{v_c0}, v{src} quad_perm:[0,0,0,0] row_mask:0xf bank_mask:0xf")
        e(f"    v_mov_b32_dpp v{v_c1}, v{src} quad_perm:[1,1,1,1] row_mask:0xf bank_mask:0xf")
        e(f"    v_mov_b32_dpp v{v_c2}, v{src} quad_perm:[2,2,2,2] row_mask:0xf bank_mask:0xf")
        e(f"    v_mov_b32_dpp v{v_c3}, v{src} quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf")
        e(f"    v_perm_b32 v{v_a}, v{v_c1}, v{v_c0}, v{v_p01}")
        e(f"    v_perm_b32 v{v_b}, v{v_c3}, v{v_c2}, v{v_p01}")
        e(f"    v_perm_b32 v{v_a}, v{v_b}, v{v_a}, {s_p23}")
        e(f"    ds_store_b32 v44, v{v_a} offset:{k * 64}")


def emit_kd_footer(ctx: AsmCtx, kname: str, vgprs: int, sgprs: int):
    e = ctx.e
    e(f".size {kname}, .-{kname}")
    e("")
    e(".rodata")
    e(".p2align 6")
    e(f".amdhsa_kernel {kname}")
    e(f"    .amdhsa_group_segment_fixed_size {LDS_TOTAL}")
    e("    .amdhsa_private_segment_fixed_size 0")
    e("    .amdhsa_kernarg_size 64")
    e("    .amdhsa_user_sgpr_kernarg_segment_ptr 1")
    e("    .amdhsa_system_sgpr_workgroup_id_x 1")
    e(f"    .amdhsa_next_free_vgpr {vgprs}")
    e(f"    .amdhsa_next_free_sgpr {sgprs}")
    e("    .amdhsa_wavefront_size32 1")
    if ctx.is12:
        e("    .amdhsa_float_denorm_mode_32 3")
        e("    .amdhsa_float_denorm_mode_16_64 3")
    else:
        e("    .amdhsa_ieee_mode 0")
        e("    .amdhsa_dx10_clamp 0")
        e("    .amdhsa_float_denorm_mode_32 3")
        e("    .amdhsa_float_denorm_mode_16_64 3")
    e(".end_amdhsa_kernel")
