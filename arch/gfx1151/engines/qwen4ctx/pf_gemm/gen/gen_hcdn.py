#!/usr/bin/env python3
"""gen_hcdn.py - pf_gemm_hc_dn2: the HC down GEMM (Y[C][260] = Q8_0 W[260][8192] . Q8_1 X[C][8192]) as a
register-pipelined kernel with no LDS and no barriers (imported by pfgen.py; same kernarg as the dense pf_gemm
kernels: X 0x00, C 0x08, W0 0x10, Y0 0x18).

Why: the dense pf_gemm path stages every 128-K chunk of X and W through LDS behind two barriers, so with the
HC chain's 512-row pieces (about 540 16x16 output tiles per launch) each chunk waits a full memory round trip.
Here each wave owns one 16x16 output tile and keeps D blocks of its operands in flight in registers: per 32-K
block a lane loads its row's 32 X quants (2 x b128) and d, its column's 32 W quants (2 x b128, the Q8_0 rows are
only 2-byte aligned) and the f16 scale.

Arithmetic per output (row, col), block b = 0..255 in order, identical to the dense pf_gemm kernels (pfgen.py
emit_chunk / epi_tile): isum_b = sum of the 32 int8 products (two v_wmma_i32_16x16x16_iu8, exact),
tmp = d_x(row, b) * d_w(col, b) (v_mul_f32), acc = fma(f32(isum_b), tmp, acc) (v_fmac_f32), acc starting at 0.
The descriptor keeps pfgen's float modes (no explicit denorm setting), as the kernel it replaces.

Grid: 17 column tiles x ceil(C/64) row groups workgroups of 4 waves; wave w of WG (ct, rg) owns rows
rg*64 + 16w .. +15 and columns ct*16 .. +15 (cols >= 260 and rows >= C are computed on clamped loads and not
stored); WGs past the grid's need exit."""

N, K, QB, XB = 260, 8192, 34, 40          # outputs, K, Q8_0 block bytes, Q8_1 block bytes
NB = K // 32                             # 256 blocks
XROW, WROW, YROW = NB * XB, NB * QB, N * 4
NCT = (N + 15) // 16                     # 17 column tiles


def build_hcdn(Kern, name, CMAX, D=8, wstep=QB, woff=2):
    k = Kern(name)
    o_X = k.karg("X", 8)
    o_C = k.karg("C", 4)
    k.karg("pad", 4)
    o_W = k.karg("W0", 8)
    o_Y = k.karg("Y0", 8)
    sX = k.load_karg64(o_X)
    sC = k.load_karg32(o_C)
    sW = k.load_karg64(o_W)
    sY = k.load_karg64(o_Y)
    k("s_waitcnt lgkmcnt(0)")
    vl = k.va(1, "lane")
    k("v_and_b32 v%d, 31, v0" % vl)
    v16 = k.va(1, "l16")
    k("v_and_b32 v%d, 15, v0" % v16)
    vh = k.va(1, "hb")
    k("v_bfe_u32 v%d, v0, 4, 1" % vh)
    t = k.va(1)
    k("v_lshrrev_b32 v%d, 5, v0" % t)
    sw = k.sa(1, "wave")
    k("v_readfirstlane_b32 s%d, v%d" % (sw, t))
    lend = k.new("end")
    sCt, sRg, sR0, sTmp = k.sa(1), k.sa(1), k.sa(1), k.sa(2, align=2)
    # WG -> (ct, rg); wave -> row tile
    k("s_mul_hi_u32 s%d, s2, 0x%x" % (sRg, ((1 << 32) + NCT - 1) // NCT))  # s2 / 17 (s2 < 2^16)
    k("s_mul_i32 s%d, s%d, %d" % (sCt, sRg, NCT))
    k("s_sub_u32 s%d, s2, s%d" % (sCt, sCt))
    k("s_lshl_b32 s%d, s%d, 6" % (sR0, sRg))
    k("s_lshl_b32 s%d, s%d, 4" % (sTmp, sw))
    k("s_add_u32 s%d, s%d, s%d" % (sR0, sR0, sTmp))  # first row of this wave's tile
    k("s_cmp_ge_u32 s%d, s%d" % (sR0, sC))
    k("s_cbranch_scc1 %s" % lend)
    # per-lane rows / cols (clamped)
    sCm1 = k.sa(1)
    k("s_sub_u32 s%d, s%d, 1" % (sCm1, sC))
    vrow, vrowd, vcol = k.va(1), k.va(1), k.va(1)
    k("v_add_nc_u32 v%d, s%d, v%d" % (vrow, sR0, v16))
    k("v_min_u32 v%d, s%d, v%d" % (vrow, sCm1, vrow))
    k("v_xor_b32 v%d, v%d, v%d" % (vrowd, v16, vh))  # d of row (l%16) ^ (l>>4): row_share 2v -> row 2v + h
    k("v_add_nc_u32 v%d, s%d, v%d" % (vrowd, sR0, vrowd))
    k("v_min_u32 v%d, s%d, v%d" % (vrowd, sCm1, vrowd))
    k("s_lshl_b32 s%d, s%d, 4" % (sTmp, sCt))
    k("v_add_nc_u32 v%d, s%d, v%d" % (vcol, sTmp, v16))
    k("v_min_u32 v%d, %d, v%d" % (vcol, N - 1, vcol))
    vxa, vxd, vwa = k.va(1), k.va(1), k.va(1)  # byte offsets of block 0
    k("v_mul_u32_u24 v%d, %d, v%d" % (vxa, XROW, vrow))
    k("v_add_nc_u32 v%d, 8, v%d" % (vxa, vxa))
    k("v_mul_u32_u24 v%d, %d, v%d" % (vxd, XROW, vrowd))
    k("v_mul_u32_u24 v%d, %d, v%d" % (vwa, WROW, vcol))
    sXb, sWb = k.sa(2, align=2), k.sa(2, align=2)
    k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sXb, sXb + 1, sX, sX + 1))
    k("s_mov_b64 s[%d:%d], s[%d:%d]" % (sWb, sWb + 1, sW, sW + 1))
    acc = k.va(8, "acc")
    for i in range(8):
        k("v_mov_b32 v%d, 0" % (acc + i))
    T = k.va(8, "T")
    vtmp, vdw = k.va(1), k.va(1)
    # stage registers: A 8, B 8, dval 1, dw 1
    ST = [k.va(18) for _ in range(D)]

    def issue(j, s):
        """loads of block (iteration base) + j into stage registers s (offsets relative to the SGPR bases)."""
        a, b, dv, dw = s, s + 8, s + 16, s + 17
        k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:%d" % (a, a + 3, vxa, sXb, sXb + 1, XB * j))
        k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:%d" % (a + 4, a + 7, vxa, sXb, sXb + 1, XB * j + 16))
        k("global_load_b32 v%d, v%d, s[%d:%d] offset:%d" % (dv, vxd, sXb, sXb + 1, XB * j))
        k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:%d" % (b, b + 3, vwa, sWb, sWb + 1, wstep * j + woff))
        k("global_load_b128 v[%d:%d], v%d, s[%d:%d] offset:%d" % (b + 4, b + 7, vwa, sWb, sWb + 1, wstep * j + woff + 16))
        k("global_load_u16 v%d, v%d, s[%d:%d] offset:%d" % (dw, vwa, sWb, sWb + 1, wstep * j))

    LPS = 6  # loads per stage

    def compute(s):
        a, b, dv, dw = s, s + 8, s + 16, s + 17
        k("v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], 0 neg_lo:[1,1,0]" % (T, T + 7, a, a + 3, b, b + 3))
        k("v_wmma_i32_16x16x16_iu8 v[%d:%d], v[%d:%d], v[%d:%d], v[%d:%d] neg_lo:[1,1,0]"
          % (T, T + 7, a + 4, a + 7, b + 4, b + 7, T, T + 7))
        k("v_cvt_f32_f16_e64 v%d, v%d" % (vdw, dw))
        for v in range(8):
            k("v_cvt_f32_i32_e32 v%d, v%d" % (T + v, T + v))
            k("v_mul_f32_dpp v%d, v%d, v%d row_share:%d row_mask:0xf bank_mask:0xf" % (vtmp, dv, vdw, 2 * v))
            k("v_fmac_f32_e32 v%d, v%d, v%d" % (acc + v, T + v, vtmp))

    # prologue: blocks 0..D-1 in flight
    for j in range(D):
        issue(j, ST[j])
    sIt = k.sa(1)
    k("s_mov_b32 s%d, 0" % sIt)
    lp = k.new("blk")
    k.lab(lp)
    # one iteration consumes blocks it*D .. it*D + D-1 and issues it*D + D .. (except on the last iteration)
    llast = k.new("last")
    k("s_cmp_eq_u32 s%d, %d" % (sIt, NB // D - 1))
    k("s_cbranch_scc1 %s" % llast)
    for j in range(D):
        k("s_waitcnt vmcnt(%d)" % (LPS * (D - 1)))
        compute(ST[j])
        if j == 0:  # advance the bases by D blocks once stage 0's loads are consumed (later loads use new bases)
            s_add = lambda d, imm: (k("s_add_u32 s%d, s%d, %d" % (d, d, imm)), k("s_addc_u32 s%d, s%d, 0" % (d + 1, d + 1)))
            s_add(sXb, XB * D)
            s_add(sWb, wstep * D)
        issue(j, ST[j])
    k("s_add_u32 s%d, s%d, 1" % (sIt, sIt))
    k("s_branch %s" % lp)
    k.lab(llast)
    for j in range(D):
        k("s_waitcnt vmcnt(%d)" % (LPS * (D - 1 - j)))
        compute(ST[j])
    # store: VGPR v, lane l -> row r0 + 2v + l/16, col ct*16 + l%16 (row < C, col < 260)
    vo, vm = k.va(1), k.va(1)
    k("s_lshl_b32 s%d, s%d, 4" % (sTmp, sCt))
    k("v_add_nc_u32 v%d, s%d, v%d" % (vm, sTmp, v16))  # col
    k("v_cmp_gt_u32_e32 vcc_lo, %d, v%d" % (N, vm))
    k("s_and_b32 exec_lo, exec_lo, vcc_lo")  # columns < 260 (exec is all lanes here)
    k("s_mov_b32 s%d, exec_lo" % (sTmp + 1))
    k("v_lshlrev_b32 v%d, 2, v%d" % (vo, vm))
    k("v_mad_u32_u24 v%d, %d, v%d, v%d" % (vo, YROW, vh, vo))
    sYb = k.sa(2, align=2)
    k("s_mul_i32 s%d, s%d, %d" % (sTmp, sR0, YROW))
    k("s_add_u32 s%d, s%d, s%d" % (sYb, sY, sTmp))
    k("s_addc_u32 s%d, s%d, 0" % (sYb + 1, sY + 1))
    k("s_sub_u32 s%d, s%d, s%d" % (sCm1, sC, sR0))  # rows left in this tile (>= 1)
    vrr, vov = k.va(1), k.va(1)
    for v in range(8):
        # row 2v + h < rows left
        k("v_add_nc_u32 v%d, %d, v%d" % (vrr, 2 * v, vh))
        k("v_add_nc_u32 v%d, %d, v%d" % (vov, 2 * v * YROW, vo))
        k("v_cmp_gt_u32_e32 vcc_lo, s%d, v%d" % (sCm1, vrr))
        k("s_and_saveexec_b32 s%d, vcc_lo" % sTmp)
        k("global_store_b32 v%d, v%d, s[%d:%d]" % (vov, acc + v, sYb, sYb + 1))
        k("s_mov_b32 exec_lo, s%d" % (sTmp + 1))
    k.lab(lend)
    k("s_endpgm")
    grid = NCT * ((CMAX + 63) // 64)
    k.notes.update({"block": 128, "LDS": 0, "mode": "hcdn", "grid_wg": grid, "CMAX": CMAX, "K": K,
                    "segs": [("Q8_0", N)]})
    return k
