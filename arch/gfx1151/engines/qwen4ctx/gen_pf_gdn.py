#!/usr/bin/env python3
"""gen_pf_gdn.py - generate the chunked (WY/UT) gated-delta-rule prefill kernels (gfx1151 LLVM AMDGPU assembly).

Usage: python3 -I gen_pf_gdn.py <out_dir> [--experiment]
Writes pf_gdn_prep.s and pf_gdn_chunk.s (f32 QKVZ rows) and pf_gdn_prep_h.s, pf_gdn_chunk_h.s (f16 QKVZ rows); they are
committed next to this script and build_prefill.sh regenerates and compares them. --experiment also writes the A/B-only
variants with every product on WMMA (pf_gdn_chunk_x3*: f16 hi/lo x3, pf_gdn_chunk_f16*: plain f16, Loom's precision)
and the hi/lo-record prep they need (pf_gdn_prep*_hl).

Math (one v-head, 32-token chunk, state S [128 k][128 v] f32, log gates a_t = ssm_a * softplus(alpha + dt_bias),
gamma_t = sum_{u<=t} a_u, Gam_t = exp(gamma_t), dec[t][s] = exp(gamma_t - gamma_s), k, q L2-normalised as today):
  A[t][s] = beta_t dec[t][s] (k_t . k_s)  (s < t),   T = (I + A)^-1,   Tb = T diag(beta)
  P[t][s] = dec[t][s] (q_t . k_s)         (s <= t)
  U = Tb (V - diag(Gam) K S),   O = diag(Gam) Q S + P U,   S <- Gam_31 S + K~^T U,  K~_s = exp(gamma_31 - gamma_s) k_s
which is the token-serial recurrence of pf_gdn_scan (S <- g S + k (beta (v - g S^T k))^T, o = S^T q) regrouped.
pf_gdn_prep computes everything that does not depend on S for every (k-head, chunk) in parallel (f32 VALU; gamma in
f64); pf_gdn_chunk walks the chunks of one v-head in order with S in VGPRs.

Precision (rule 10a: no worse than pf_gdn_scan vs float64): Z = K S, Y = Q S and P U run on WMMA as f16 hi/lo pairs
(x3: hi*hi + hi*lo + lo*hi, f32 accumulate); U = Tb R and the state update K~^T U run as f32 VALU FMAs (DPP row_share
broadcasts the coefficients). With those two on WMMA as well (x3), the GDN state error vs float64 is ~2.8x the scan's
on gfx1151, whose WMMA f32 accumulation is ~8x less exact than an f32 FMA chain (pfemu, which sums exactly, does not
show it); with them in f32 it is 1.0-1.36x (tests/qwen4ctx/gpu_test_gdnwy.c).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_pf import K, add64, sigmoid, wave_sum4, check_vopd, LOG2E, LN2, EPS, QSCALE  # noqa: E402

# ------------------------------------------------------------------------------------------------
# chunk record (one per (chunk c, v-head hv), written by pf_gdn_prep, read by pf_gdn_chunk)
# ------------------------------------------------------------------------------------------------
REC = 0x2200
R_TBH, R_TBL, R_PH, R_PL = 0x0000, 0x0800, 0x1000, 0x1800  # f16 [32][32] row-major (t rows, s columns)
R_TC = 0x0000  # f32 [2 parity][16 lane][32] Tb as DPP coefficients (prep tc=True; replaces R_TBH/R_TBL)
R_GAM, R_KD = 0x2000, 0x2080  # f32 [32] in parity-split order: index (t & 1) * 16 + (t >> 1)
R_RK, R_RQ = 0x2100, 0x2180  # f32 [32] natural order: rsq(|k|^2 + eps), rsq(|q|^2 + eps) / sqrt(128)
CH = 32  # tokens per chunk

# operand scales (powers of two; exact): f16 hi/lo pairs keep ~22 bits only away from the f16 subnormal range
SC_T = 16.0  # Tb
SC_P = 256.0  # P (|P| <= 1/sqrt(128))


def f32hex(x):
    import struct

    return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


class MK(K):
    """K with a profiling mute: sections named in skip (and every s_barrier with "BAR") emit nothing. Timing
    attribution only: the results are wrong and such a kernel is never built into the engine."""

    def __init__(self, name, skip=()):
        super().__init__(name)
        self.skip, self.mute = set(skip), False

    def sect(self, name):
        self.mute = name in self.skip

    def __call__(self, s):
        if self.mute or ("BAR" in self.skip and s == "s_barrier"):
            return
        super().__call__(s)


def split_hl(k, x, h, lo, t):
    """h = f16(x) (low half), lo = f16(x - h) (low half); t temp. x preserved."""
    k("v_cvt_f16_f32_e64 v%d, v%d" % (h, x))
    k("v_cvt_f32_f16_e64 v%d, v%d" % (t, h))
    k("v_sub_f32_e32 v%d, v%d, v%d" % (t, x, t))
    k("v_cvt_f16_f32_e64 v%d, v%d" % (lo, t))


# ------------------------------------------------------------------------------------------------
# pf_gdn_prep
# ------------------------------------------------------------------------------------------------
P_QT, P_KT = 0x0000, 0x4800  # f32 [128 i][36] (32 tokens + pad), conv + SiLU outputs (unnormalised)
P_AM = 0x0000  # f32 [2 heads][32 t][36] A (aliases QT after phase 3)
P_TT = 0x2400  # f32 [2 heads][32 t][36] T (aliases)
P_XX = 0x4800  # f32 [2 heads][16][16] A21 T11 (aliases)
P_GM, P_HM = 0x9000, 0xA200  # f32 [32][36] K K^T, Q K^T (normalised)
P_RQ, P_RK = 0xB400, 0xB480  # f32 [32]
P_BETA = 0xB500  # f32 [2][32]
P_GAM = 0xB600  # f64 [2][32]
P_LDS = 0xB800
RS144 = 144


def gen_gdn_prep(h16=True, skip=(), tc=True):
    """tc: Tb as pf_gdn_chunk's f32 DPP coefficient layout (R_TC); else f16 hi/lo [t][s] (R_TBH/R_TBL, x3/f16 chunk)."""
    """h16: QKVZ rows are f16 (24576 B per token); else f32 (49152 B)."""
    RS = 0x6000 if h16 else 0xC000
    ES = 2 if h16 else 4
    k = MK(("pf_gdn_prep_h" if h16 else "pf_gdn_prep") + ("" if tc else "_hl"), skip)
    doc = """
pf_gdn_prep - per (k-head hk, 32-token chunk c) part of the chunked gated delta rule (gen_pf_gdn.py), for the two
v-heads hv = hk, hk + 16 that share the k-head. Depends only on the chunk's own rows (and the conv state for c = 0),
so every chunk of the prefill runs in parallel; pf_gdn_chunk consumes the records in order.
  1. q, k = silu(conv4(QKVZ rows)) for the 128 q and 128 k channels of hk (pf_conv_c's per-channel order; rows before
     the prefill from the conv state); tokens t >= m = min(32, n - 32c) are zero.
  2. rq_t = rsq(|q_t|^2 + 1e-6) / sqrt(128), rk_t = rsq(|k_t|^2 + 1e-6).
  3. G = K K^T, H = Q K^T (f32 VALU, i ascending, one accumulator), scaled by rk_t rk_s / rq_t rk_s.
  4. per v-head: beta_t = sigmoid(beta), a_t = ssm_a * softplus(alpha + dt_bias) (0 and 0 for t >= m),
     gamma_t = inclusive prefix sum of a in f64, Gam_t = exp(gamma_t), kd_t = exp(gamma_31 - gamma_t),
     dec[t][s] = exp(gamma_t - gamma_s) (f64 difference, f32 exp), A[t][s] = (beta_t dec) G (s < t),
     P[t][s] = dec H (s <= t).
  5. T = (I + A)^-1 by 16x16 blocks (T11, T22 by forward substitution, one lane per column; T21 = -T22 A21 T11),
     Tb = T diag(beta).
Record (REC = %d B, at rec + (c * 32 + hv) * REC): Tb as f32 coefficients TC[h][x][2u + p] = Tb[2u + h][2x + (p ? 1 - h
: h)] (the f16 hi/lo [32][32] Tb * %g of the _hl variant), P * %g as f16 hi/lo pairs (x = hi + lo) [32][32] row-major;
Gam, kd (parity-split order (t & 1) * 16 + (t >> 1)); rk, rq.

Kernarg (64 B):
  +0x00 u64 rec       chunk records
  +0x08 u64 qkvz      %s rows, %d B per token: Q[2048] | K[2048] | V[4096] | z[4096]
  +0x10 u64 ba        f32 rows, 256 B per token: beta[32] | alpha[32]
  +0x18 u64 conv_st   f32 [3][8192] conv state, row stride 0x8000 (oldest first; read only)
  +0x20 u64 conv_w    f32 [8192][4]
  +0x28 u64 dt_bias   f32[32]
  +0x30 u64 ssm_a     f32[32]
  +0x38 u32 n_tok     1 .. PF_C; rows up to ceil32(n) must be addressable (read, values unused)
Launch: block_x = 128, grid_x = 16 * ceil(n / 32) * 128, lds_bytes = %d
""" % (REC, SC_T, SC_P, "f16" if h16 else "f32", RS, P_LDS)
    k("s_load_b512 s[4:19], s[0:1], 0x0")
    k("v_and_b32_e32 v1, 31, v0")  # lane
    k("v_lshlrev_b32_e32 v2, %d, v0" % (ES // 2))  # i * ES
    k("v_lshlrev_b32_e32 v3, 2, v0")  # i * 4
    k("v_lshlrev_b32_e32 v4, 4, v0")  # i * 16
    k("v_mul_u32_u24_e32 v5, %d, v0" % RS144)  # i * 144
    k("v_lshrrev_b32_e32 v6, 5, v0")
    k("v_readfirstlane_b32 s29, v6")  # wave id
    k("s_and_b32 s20, s2, 15")  # hk
    k("s_lshr_b32 s21, s2, 4")  # c
    k("s_lshl_b32 s22, s21, 5")  # t0
    k("s_waitcnt lgkmcnt(0)")
    k("s_sub_u32 s23, s18, s22")
    k("s_min_u32 s23, s23, %d" % CH)  # m
    # ---- phase 1: conv + SiLU, thread i = channel i of hk (q and k)
    k.sect("P1")
    XQ, XK, WQ, WK, CY, CS = 8, 43, 80, 84, 88, 89
    # weights: conv_w + (hk*128 + i) * 16 and + (2048 + hk*128 + i) * 16
    k("s_lshl_b32 s30, s20, 11")  # hk * 2048
    add64(k, 32, 12, "s30")
    k("global_load_b128 v[%d:%d], v4, s[32:33]" % (WQ, WQ + 3))
    add64(k, 32, 32, "0x8000")
    k("global_load_b128 v[%d:%d], v4, s[32:33]" % (WK, WK + 3))
    ld = "global_load_u16" if h16 else "global_load_b32"
    # rows -3 .. -1: conv state (c == 0) or QKVZ
    k("s_cmp_eq_u32 s21, 0")
    k("s_cbranch_scc0 .Lprep_prev_rows")
    k("s_lshl_b32 s30, s20, 9")  # hk * 512 (f32 channel bytes)
    add64(k, 32, 10, "s30")  # q: conv state row 0
    add64(k, 34, 32, "0x2000")  # k: + 2048 channels
    for r in range(3):
        k("global_load_b32 v%d, v3, s[32:33]" % (XQ + r))
        k("global_load_b32 v%d, v3, s[34:35]" % (XK + r))
        if r < 2:
            add64(k, 32, 32, "0x8000")
            add64(k, 34, 34, "0x8000")
    k("s_branch .Lprep_rows")
    k.label(".Lprep_prev_rows")
    k("s_sub_u32 s30, s22, 3")
    k("s_mul_i32 s30, s30, 0x%x" % RS)
    k("s_mul_i32 s31, s20, %d" % (128 * ES))
    k("s_add_u32 s30, s30, s31")
    add64(k, 32, 6, "s30")
    add64(k, 34, 32, "0x%x" % (2048 * ES))
    for r in range(3):
        k("%s v%d, v2, s[32:33]" % (ld, XQ + r))
        k("%s v%d, v2, s[34:35]" % (ld, XK + r))
        add64(k, 32, 32, "0x%x" % RS)
        add64(k, 34, 34, "0x%x" % RS)
    k.label(".Lprep_rows")
    # rows 0 .. 31
    k("s_mul_i32 s30, s22, 0x%x" % RS)
    k("s_mul_i32 s31, s20, %d" % (128 * ES))
    k("s_add_u32 s30, s30, s31")
    add64(k, 32, 6, "s30")
    add64(k, 34, 32, "0x%x" % (2048 * ES))
    for r in range(CH):
        k("%s v%d, v2, s[32:33]" % (ld, XQ + 3 + r))
        k("%s v%d, v2, s[34:35]" % (ld, XK + 3 + r))
        if r < CH - 1:
            add64(k, 32, 32, "0x%x" % RS)
            add64(k, 34, 34, "0x%x" % RS)
    k("s_waitcnt vmcnt(0)")
    if h16:
        for r in range(3, 3 + CH):
            k("v_cvt_f32_f16_e64 v%d, v%d" % (XQ + r, XQ + r))
            k("v_cvt_f32_f16_e64 v%d, v%d" % (XK + r, XK + r))
        k("s_cmp_eq_u32 s21, 0")
        k("s_cbranch_scc1 .Lprep_cvt_done")
        for r in range(3):
            k("v_cvt_f32_f16_e64 v%d, v%d" % (XQ + r, XQ + r))
            k("v_cvt_f32_f16_e64 v%d, v%d" % (XK + r, XK + r))
        k.label(".Lprep_cvt_done")
    for X, W in ((XQ, WQ), (XK, WK)):
        for t in range(CH):  # token t reads rows t .. t+3 (x index), output overwrites row t
            k("v_mul_f32_e32 v%d, v%d, v%d" % (CY, W, X + t))
            for d in range(1, 4):
                k("v_fmac_f32_e32 v%d, v%d, v%d" % (CY, W + d, X + t + d))
            sigmoid(k, CS, CY)
            k("v_mul_f32_e32 v%d, v%d, v%d" % (X + t, CY, CS))
    for t in range(CH):  # tokens t >= m -> 0
        k("s_cmp_lt_u32 %d, s23" % t)
        k("s_cselect_b32 s30, -1, 0")
        k("v_cndmask_b32_e64 v%d, 0, v%d, s30" % (XQ + t, XQ + t))
        k("v_cndmask_b32_e64 v%d, 0, v%d, s30" % (XK + t, XK + t))
    for b in range(8):
        k("ds_store_b128 v5, v[%d:%d] offset:%d" % (XQ + 4 * b, XQ + 4 * b + 3, P_QT + 16 * b))
        k("ds_store_b128 v5, v[%d:%d] offset:%d" % (XK + 4 * b, XK + 4 * b + 3, P_KT + 16 * b))
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # ---- phase 2: norms. thread (t = tid >> 2, g = tid & 3) sums i = 32g .. 32g+31; quad reduce
    k.sect("P2")
    k("v_lshrrev_b32_e32 v6, 2, v0")  # t
    k("v_and_b32_e32 v7, 3, v0")  # g
    k("v_mul_u32_u24_e32 v9, %d, v7" % (32 * RS144))
    k("v_lshl_add_u32 v9, v6, 2, v9")  # g*32*144 + t*4
    QV, KV = 16, 48
    for i in range(32):
        k("ds_load_b32 v%d, v9 offset:%d" % (QV + i, P_QT + i * RS144))
        k("ds_load_b32 v%d, v9 offset:%d" % (KV + i, P_KT + i * RS144))
    k("s_waitcnt lgkmcnt(0)")
    for base, acc in ((QV, 80), (KV, 84)):
        for a in range(4):
            k("v_mul_f32_e32 v%d, v%d, v%d" % (acc + a, base + a, base + a))
        for i in range(4, 32):
            k("v_fmac_f32_e32 v%d, v%d, v%d" % (acc + (i & 3), base + i, base + i))
        k("v_add_f32_e32 v%d, v%d, v%d" % (acc, acc, acc + 1))
        k("v_add_f32_e32 v%d, v%d, v%d" % (acc + 2, acc + 2, acc + 3))
        k("v_add_f32_e32 v%d, v%d, v%d" % (acc, acc, acc + 2))
        k("v_add_f32_dpp v%d, v%d, v%d quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" % (acc, acc, acc))
        k("v_add_f32_dpp v%d, v%d, v%d quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" % (acc, acc, acc))
        k("v_add_f32_e32 v%d, %s, v%d" % (acc, EPS, acc))
        k("v_rsq_f32_e32 v%d, v%d" % (acc, acc))
    k("v_mul_f32_e32 v80, %s, v80" % QSCALE)
    k("v_cmp_eq_u32_e32 vcc_lo, 0, v7")
    k("s_and_saveexec_b32 s30, vcc_lo")
    k("v_lshlrev_b32_e32 v10, 2, v6")
    k("ds_store_b32 v10, v80 offset:%d" % P_RQ)
    k("ds_store_b32 v10, v84 offset:%d" % P_RK)
    # record rk/rq for both v-heads
    k("s_mul_i32 s31, s21, 32")
    k("s_add_u32 s31, s31, s20")
    k("s_mul_i32 s31, s31, %d" % REC)  # (c*32 + hk) * REC
    k("s_add_u32 s31, s31, %d" % R_RK)
    add64(k, 36, 4, "s31")
    k("global_store_b32 v10, v84, s[36:37]")
    k("global_store_b32 v10, v80, s[36:37] offset:%d" % (R_RQ - R_RK))
    add64(k, 36, 36, "0x%x" % (16 * REC))
    k("global_store_b32 v10, v84, s[36:37]")
    k("global_store_b32 v10, v80, s[36:37] offset:%d" % (R_RQ - R_RK))
    k("s_mov_b32 exec_lo, s30")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # ---- phase 3: G (waves 0, 1) / H (waves 2, 3) 4x4 blocks; then gates (waves 0, 1)
    k.sect("P3")
    ACC, LA = 8, 24  # acc[16]; loads: 8 i x (a[4], b[4])
    k("v_and_b32_e32 v120, 63, v0")
    k("v_lshrrev_b32_e32 v121, 3, v120")  # tb
    k("v_and_b32_e32 v122, 7, v120")  # sb
    k("v_lshlrev_b32_e32 v123, 4, v121")  # tb * 16 (row block, bytes)
    k("v_lshlrev_b32_e32 v124, 4, v122")  # sb * 16
    k("s_cmp_lt_u32 s29, 2")
    k("s_mov_b32 s30, %d" % P_QT)
    k("s_cselect_b32 s30, %d, s30" % P_KT)  # left operand: K (G) or Q (H)
    k("v_add_nc_u32_e32 v123, s30, v123")
    k("v_add_nc_u32_e32 v124, %d, v124" % P_KT)
    for a in range(16):
        k("v_mov_b32_e32 v%d, 0" % (ACC + a))
    k("s_mov_b32 s31, 0")
    k.label(".Lprep_gh")
    for ii in range(8):
        k("ds_load_b128 v[%d:%d], v123 offset:%d" % (LA + 8 * ii, LA + 8 * ii + 3, ii * RS144))
        k("ds_load_b128 v[%d:%d], v124 offset:%d" % (LA + 8 * ii + 4, LA + 8 * ii + 7, ii * RS144))
    k("s_waitcnt lgkmcnt(0)")
    for ii in range(8):
        for x in range(4):
            for y in range(4):
                k("v_fmac_f32_e32 v%d, v%d, v%d" % (ACC + 4 * x + y, LA + 8 * ii + x, LA + 8 * ii + 4 + y))
    k("v_add_nc_u32_e32 v123, %d, v123" % (8 * RS144))
    k("v_add_nc_u32_e32 v124, %d, v124" % (8 * RS144))
    k("s_add_u32 s31, s31, 1")
    k("s_cmp_lt_u32 s31, 16")
    k("s_cbranch_scc1 .Lprep_gh")
    # scale: rows by rk (G) or rq (H), columns by rk
    k("v_lshlrev_b32_e32 v123, 4, v121")
    k("v_lshlrev_b32_e32 v124, 4, v122")
    k("s_cmp_lt_u32 s29, 2")
    k("s_mov_b32 s30, %d" % P_RQ)
    k("s_cselect_b32 s30, %d, s30" % P_RK)
    k("v_add_nc_u32_e32 v125, s30, v123")
    k("ds_load_b128 v[%d:%d], v125" % (LA, LA + 3))
    k("ds_load_b128 v[%d:%d], v124 offset:%d" % (LA + 4, LA + 7, P_RK))
    k("s_waitcnt lgkmcnt(0)")
    for x in range(4):
        for y in range(4):
            k("v_mul_f32_e32 v%d, v%d, v%d" % (ACC + 4 * x + y, LA + x, ACC + 4 * x + y))
            k("v_mul_f32_e32 v%d, v%d, v%d" % (ACC + 4 * x + y, LA + 4 + y, ACC + 4 * x + y))
    # store rows 4tb + x at GM/HM + row*144 + sb*16
    k("v_mul_u32_u24_e32 v125, %d, v121" % (4 * RS144))
    k("v_add_nc_u32_e32 v125, v125, v124")
    k("s_cmp_lt_u32 s29, 2")
    k("s_mov_b32 s30, %d" % P_HM)
    k("s_cselect_b32 s30, %d, s30" % P_GM)
    k("v_add_nc_u32_e32 v125, s30, v125")
    for x in range(4):
        k("ds_store_b128 v125, v[%d:%d] offset:%d" % (ACC + 4 * x, ACC + 4 * x + 3, x * RS144))
    # gates: waves 0, 1 -> v-head hv = hk + 16 * wave, lane t
    k("s_cmp_ge_u32 s29, 2")
    k("s_cbranch_scc1 .Lprep_gates_done")
    k("s_lshl_b32 s26, s29, 4")
    k("s_add_u32 s26, s26, s20")  # hv
    k("s_lshl_b32 s30, s26, 2")
    k("s_load_b32 s24, s[14:15], s30")  # dt_bias[hv]
    k("s_load_b32 s25, s[16:17], s30")  # ssm_a[hv]
    k("s_lshl_b32 s31, s22, 8")
    add64(k, 32, 8, "s31")  # ba + t0 * 256
    k("v_lshlrev_b32_e32 v12, 8, v1")
    k("v_add_nc_u32_e32 v12, s30, v12")
    k("v_cmp_gt_u32_e32 vcc_lo, s23, v1")  # t < m
    k("s_mov_b32 s27, vcc_lo")
    k("v_mov_b32_e32 v13, 0")
    k("v_mov_b32_e32 v14, 0")
    k("s_and_saveexec_b32 s31, s27")
    k("global_load_b32 v13, v12, s[32:33]")  # beta
    k("global_load_b32 v14, v12, s[32:33] offset:128")  # alpha
    k("s_mov_b32 exec_lo, s31")
    k("s_waitcnt vmcnt(0) lgkmcnt(0)")
    sigmoid(k, 15, 13)  # beta
    k("v_add_f32_e32 v16, s24, v14")  # x = dt_bias + alpha
    k("v_mul_f32_e32 v17, %s, v16" % LOG2E)
    k("v_exp_f32_e32 v17, v17")
    k("v_add_f32_e32 v17, 1.0, v17")
    k("v_log_f32_e32 v17, v17")
    k("v_mul_f32_e32 v17, %s, v17" % LN2)
    k("s_mov_b32 s30, 0x41a00000")
    k("v_cmp_lt_f32_e32 vcc_lo, s30, v16")
    k("v_cndmask_b32_e32 v16, v17, v16, vcc_lo")  # softplus
    k("v_mul_f32_e32 v16, s25, v16")  # a
    k("v_cndmask_b32_e64 v15, 0, v15, s27")  # beta, a = 0 for t >= m
    k("v_cndmask_b32_e64 v16, 0, v16, s27")
    k("v_cvt_f64_f32_e32 v[18:19], v16")
    k("v_mov_b32_e32 v20, 0")
    k("v_mov_b32_e32 v21, 0")
    for s in range(CH):  # gamma_t = sum_{s <= t} a_s, ascending s, f64
        k("v_readlane_b32 s40, v18, %d" % s)
        k("v_readlane_b32 s41, v19, %d" % s)
        k("s_mov_b32 exec_lo, 0x%08x" % ((0xFFFFFFFF << s) & 0xFFFFFFFF))
        k("v_add_f64 v[20:21], s[40:41], v[20:21]")
        k("s_mov_b32 exec_lo, -1")
    k("v_lshlrev_b32_e32 v22, 2, v1")
    k("s_lshl_b32 s30, s29, 7")
    k("v_add_nc_u32_e32 v22, s30, v22")  # h*128 + t*4
    k("ds_store_b32 v22, v15 offset:%d" % P_BETA)
    k("v_lshlrev_b32_e32 v23, 3, v1")
    k("s_lshl_b32 s30, s29, 8")
    k("v_add_nc_u32_e32 v23, s30, v23")  # h*256 + t*8
    k("ds_store_b64 v23, v[20:21] offset:%d" % P_GAM)
    k("v_cvt_f32_f64_e32 v24, v[20:21]")
    k("v_mul_f32_e32 v24, %s, v24" % LOG2E)
    k("v_exp_f32_e32 v24, v24")  # Gam_t
    k("v_readlane_b32 s40, v20, 31")
    k("v_readlane_b32 s41, v21, 31")
    k("v_add_f64 v[26:27], s[40:41], -v[20:21]")
    k("v_cvt_f32_f64_e32 v25, v[26:27]")
    k("v_mul_f32_e32 v25, %s, v25" % LOG2E)
    k("v_exp_f32_e32 v25, v25")  # kd_t
    # parity-split index (t & 1) * 16 + (t >> 1)
    k("v_and_b32_e32 v26, 1, v1")
    k("v_lshrrev_b32_e32 v27, 1, v1")
    k("v_lshl_add_u32 v26, v26, 4, v27")
    k("v_lshlrev_b32_e32 v26, 2, v26")
    k("s_mul_i32 s31, s21, 32")
    k("s_add_u32 s31, s31, s26")
    k("s_mul_i32 s31, s31, %d" % REC)
    k("s_add_u32 s31, s31, %d" % R_GAM)
    add64(k, 36, 4, "s31")
    k("global_store_b32 v26, v24, s[36:37]")
    k("global_store_b32 v26, v25, s[36:37] offset:%d" % (R_KD - R_GAM))
    k.label(".Lprep_gates_done")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # ---- phase 4: dec, A (LDS), P (record). thread: h = tid >> 6, t = (tid >> 1) & 31, half = tid & 1
    k.sect("P4")
    k("v_lshrrev_b32_e32 v6, 6, v0")  # h
    k("v_lshrrev_b32_e32 v7, 1, v0")
    k("v_and_b32_e32 v7, 31, v7")  # t
    k("v_and_b32_e32 v9, 1, v0")  # half
    k("v_lshlrev_b32_e32 v10, 8, v6")
    k("v_lshl_add_u32 v10, v7, 3, v10")  # h*256 + t*8 (gamma_t)
    k("v_lshlrev_b32_e32 v11, 8, v6")
    k("v_lshl_add_u32 v11, v9, 7, v11")  # h*256 + half*128 (gamma_s, s = 16 half ..)
    k("v_lshlrev_b32_e32 v12, 7, v6")
    k("v_lshl_add_u32 v12, v7, 2, v12")  # h*128 + t*4 (beta_t)
    k("v_mul_u32_u24_e32 v13, %d, v7" % RS144)
    k("v_lshl_add_u32 v13, v9, 6, v13")  # t*144 + half*64 (G/H row t cols 16half..)
    GAMT, GAMS, BT, GR, HR = 14, 16, 48, 49, 65  # gamma_t f64 (2), gamma_s f64 x16 (32), beta_t, G 16, H 16
    k("ds_load_b64 v[%d:%d], v10 offset:%d" % (GAMT, GAMT + 1, P_GAM))
    for q in range(8):
        k("ds_load_b128 v[%d:%d], v11 offset:%d" % (GAMS + 4 * q, GAMS + 4 * q + 3, P_GAM + 16 * q))
    k("ds_load_b32 v%d, v12 offset:%d" % (BT, P_BETA))
    for q in range(4):
        k("ds_load_b128 v[%d:%d], v13 offset:%d" % (GR + 4 * q, GR + 4 * q + 3, P_GM + 16 * q))
        k("ds_load_b128 v[%d:%d], v13 offset:%d" % (HR + 4 * q, HR + 4 * q + 3, P_HM + 16 * q))
    k("s_waitcnt lgkmcnt(0)")
    k("v_lshlrev_b32_e32 v81, 4, v9")  # s0 = 16 half
    D64, DF, AV, PV, SV = 82, 84, 85, 101, 117  # f64 diff, dec, A[16], P[16], s index
    for q in range(16):
        k("v_add_f64 v[%d:%d], v[%d:%d], -v[%d:%d]" % (D64, D64 + 1, GAMT, GAMT + 1, GAMS + 2 * q, GAMS + 2 * q + 1))
        k("v_cvt_f32_f64_e32 v%d, v[%d:%d]" % (DF, D64, D64 + 1))
        k("v_mul_f32_e32 v%d, %s, v%d" % (DF, LOG2E, DF))
        k("v_exp_f32_e32 v%d, v%d" % (DF, DF))
        k("v_add_nc_u32_e32 v%d, %d, v81" % (SV, q))  # s
        k("v_mul_f32_e32 v%d, v%d, v%d" % (AV + q, BT, DF))  # beta_t * dec
        k("v_mul_f32_e32 v%d, v%d, v%d" % (AV + q, AV + q, GR + q))
        k("v_mul_f32_e32 v%d, v%d, v%d" % (PV + q, DF, HR + q))
        k("v_cmp_gt_u32_e32 vcc_lo, v7, v%d" % SV)  # s < t
        k("v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo" % (AV + q, AV + q))
        k("v_cmp_ge_u32_e32 vcc_lo, v7, v%d" % SV)  # s <= t
        k("v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo" % (PV + q, PV + q))
    # A -> LDS AM[h][t][16 half ..]
    k("v_mul_u32_u24_e32 v12, %d, v6" % (32 * RS144))
    k("v_add_nc_u32_e32 v12, v12, v13")
    for q in range(4):
        k("ds_store_b128 v12, v[%d:%d] offset:%d" % (AV + 4 * q, AV + 4 * q + 3, P_AM + 16 * q))
    # P * SC_P -> f16 hi/lo -> record rec + (c*32 + hk + 16h)*REC + R_PH/R_PL + t*64 + half*32
    HH, LL, TT = 133, 149, 165
    for q in range(16):
        k("v_mul_f32_e32 v%d, %s, v%d" % (PV + q, f32hex(SC_P), PV + q))
        split_hl(k, PV + q, HH + q, LL + q, TT)
    for q in range(8):
        k("v_pack_b32_f16 v%d, v%d, v%d" % (HH + q, HH + 2 * q, HH + 2 * q + 1))
        k("v_pack_b32_f16 v%d, v%d, v%d" % (LL + q, LL + 2 * q, LL + 2 * q + 1))
    k("v_lshlrev_b32_e32 v14, 4, v6")
    k("v_add_nc_u32_e32 v14, s20, v14")  # hv
    k("s_mul_i32 s31, s21, 32")
    k("v_add_nc_u32_e32 v14, s31, v14")
    k("v_mul_lo_u32 v14, %d, v14" % REC)
    k("v_lshlrev_b32_e32 v15, 6, v7")
    k("v_lshl_add_u32 v15, v9, 5, v15")
    k("v_add_nc_u32_e32 v14, v14, v15")
    add64(k, 36, 4, "0x%x" % R_PH)
    k("global_store_b128 v14, v[%d:%d], s[36:37]" % (HH, HH + 3))
    k("global_store_b128 v14, v[%d:%d], s[36:37] offset:16" % (HH + 4, HH + 7))
    k("global_store_b128 v14, v[%d:%d], s[36:37] offset:%d" % (LL, LL + 3, R_PL - R_PH))
    k("global_store_b128 v14, v[%d:%d], s[36:37] offset:%d" % (LL + 4, LL + 7, R_PL - R_PH + 16))
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # ---- phase 5: T = (I + A)^-1 by 16x16 blocks: T11, T22 by forward substitution (one wave per (head, block),
    # lane = column), T21 = -T22 (A21 T11); then Tb = T diag(beta) -> record (f16 hi/lo)
    k.sect("P5")
    X = 8
    k("v_and_b32_e32 v7, 15, v1")  # c
    k("s_lshr_b32 s30, s29, 1")  # h
    k("s_and_b32 s31, s29, 1")  # d
    k("s_mul_i32 s30, s30, %d" % (32 * RS144))
    k("s_mul_i32 s31, s31, %d" % (16 * RS144 + 64))
    k("s_add_u32 s30, s30, s31")
    k("v_mov_b32_e32 v6, s30")  # AM[h] + 16d rows + 16d cols (uniform)
    for t in range(16):
        k("v_cmp_eq_u32_e32 vcc_lo, %d, v7" % t)
        k("v_cndmask_b32_e64 v%d, 0, 1.0, vcc_lo" % (X + t))
    AB0, AB1 = 24, 40

    def arow(t, buf):
        for q in range((t + 3) // 4):
            k("ds_load_b128 v[%d:%d], v6 offset:%d" % (buf + 4 * q, buf + 4 * q + 3, P_AM + t * RS144 + 16 * q))

    arow(1, AB1)
    for t in range(1, 16):
        buf = AB1 if t % 2 else AB0
        k("s_waitcnt lgkmcnt(0)")
        if t + 1 < 16:
            arow(t + 1, AB0 if t % 2 else AB1)
        k("v_mov_b32_e32 v56, 0")
        for sx in range(t):
            if sx % 2 == 0:
                k("v_fma_f32 v%d, -v%d, v%d, v%d" % (X + t, buf + sx, X + sx, X + t))
            else:
                k("v_fmac_f32_e32 v56, v%d, v%d" % (buf + sx, X + sx))
        k("v_sub_f32_e32 v%d, v%d, v56" % (X + t, X + t))
    # T_dd -> TT[h][16d + t][16d + c] (lanes 0..15)
    k("v_lshlrev_b32_e32 v57, 2, v7")
    k("v_add_nc_u32_e32 v57, v6, v57")
    k("s_mov_b32 exec_lo, 0xffff")
    for t in range(16):
        k("ds_store_b32 v57, v%d offset:%d" % (X + t, P_TT + t * RS144))
    k("s_mov_b32 exec_lo, -1")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # wave (h, p): rows t = 8p + 4 half + (0..3) of a 16x16 product, columns c = lane & 15
    k("v_lshrrev_b32_e32 v10, 4, v1")  # half
    k("s_and_b32 s31, s29, 1")
    k("s_lshl_b32 s31, s31, 3")
    k("v_lshl_add_u32 v10, v10, 2, s31")  # t0 = 8p + 4 half
    k("s_lshr_b32 s30, s29, 1")
    k("s_mul_i32 s30, s30, %d" % (32 * RS144))
    k("v_mul_u32_u24_e32 v11, %d, v10" % RS144)
    k("v_add_nc_u32_e32 v11, s30, v11")  # head h + row t0 (A / TT rows)
    k("v_lshlrev_b32_e32 v12, 2, v7")
    k("v_add_nc_u32_e32 v12, s30, v12")  # head h + column c (TT columns)
    k("s_lshr_b32 s30, s29, 1")
    k("s_lshl_b32 s30, s30, 10")
    k("v_lshlrev_b32_e32 v13, 6, v10")
    k("v_add_nc_u32_e32 v13, s30, v13")  # XX[h] + t0 * 64
    k("v_lshlrev_b32_e32 v14, 2, v7")
    k("v_add_nc_u32_e32 v13, v13, v14")  # XX[h][t0][c]
    k("s_lshr_b32 s30, s29, 1")
    k("s_lshl_b32 s30, s30, 10")
    k("v_add_nc_u32_e32 v14, s30, v14")  # XX[h][0][c]
    ROW = 24  # 4 rows x 16 (A21 or T22 rows); column values (T11 or X) in v[88:103]
    # X = A21 T11: X[t][c] = sum_s A[16 + t][s] T11[s][c]
    for r in range(4):
        for q in range(4):
            k("ds_load_b128 v[%d:%d], v11 offset:%d" % (ROW + 16 * r + 4 * q, ROW + 16 * r + 4 * q + 3, P_AM + (16 + r) * RS144 + 16 * q))
    for sx in range(16):
        k("ds_load_b32 v%d, v12 offset:%d" % (88 + sx, P_TT + sx * RS144))
    k("s_waitcnt lgkmcnt(0)")
    for r in range(4):
        k("v_mul_f32_e32 v%d, v%d, v%d" % (104 + r, 24 + 16 * r, 88))
        for sx in range(1, 16):
            k("v_fmac_f32_e32 v%d, v%d, v%d" % (104 + r, 24 + 16 * r + sx, 88 + sx))
    for r in range(4):
        k("ds_store_b32 v13, v%d offset:%d" % (104 + r, P_XX + r * 64))
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # T21 = -T22 X: T21[t][c] = -sum_u T[16 + t][16 + u] X[u][c]
    for r in range(4):
        for q in range(4):
            k("ds_load_b128 v[%d:%d], v11 offset:%d" % (24 + 16 * r + 4 * q, 27 + 16 * r + 4 * q, P_TT + (16 + r) * RS144 + 64 + 16 * q))
    for u in range(16):
        k("ds_load_b32 v%d, v14 offset:%d" % (88 + u, P_XX + u * 64))
    k("s_waitcnt lgkmcnt(0)")
    for r in range(4):
        k("v_mul_f32_e32 v%d, v%d, v%d" % (104 + r, 24 + 16 * r, 88))
        for u in range(1, 16):
            k("v_fmac_f32_e32 v%d, v%d, v%d" % (104 + r, 24 + 16 * r + u, 88 + u))
        k("v_xor_b32_e32 v%d, 0x80000000, v%d" % (104 + r, 104 + r))
    k("v_mul_u32_u24_e32 v15, %d, v10" % RS144)
    k("v_add_nc_u32_e32 v15, v15, v12")  # TT[h][t0][c]
    for r in range(4):
        k("ds_store_b32 v15, v%d offset:%d" % (104 + r, P_TT + (16 + r) * RS144))
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    if tc:
        # TC[hp][x][q] (q = 2u' + p) = Tb[t][s], t = 2u' + hp, s = 2x + (p ? 1 - hp : hp), zero for s > t:
        # thread (head = tid >> 6, hp = (tid >> 5) & 1, x = (tid >> 1) & 15, qh = tid & 1) writes q = 16qh .. 16qh+15
        k("v_lshrrev_b32_e32 v6, 6, v0")  # head
        k("v_bfe_u32 v7, v0, 5, 1")  # hp
        k("v_bfe_u32 v9, v0, 1, 4")  # x
        k("v_and_b32_e32 v10, 1, v0")  # qh
        k("v_lshlrev_b32_e32 v11, 1, v9")
        k("v_add_nc_u32_e32 v12, v11, v7")  # s0 = 2x + hp
        k("v_xor_b32_e32 v13, 1, v7")
        k("v_add_nc_u32_e32 v13, v11, v13")  # s1 = 2x + 1 - hp
        k("v_lshl_add_u32 v14, v10, 4, v7")  # t of k = 0: 16qh + hp
        k("v_mul_u32_u24_e32 v15, %d, v6" % (32 * RS144))
        k("v_mul_u32_u24_e32 v16, %d, v14" % RS144)
        k("v_add_nc_u32_e32 v15, v15, v16")  # TT[head][t(k=0)]
        k("v_lshl_add_u32 v16, v12, 2, v15")  # + s0*4
        k("v_lshl_add_u32 v17, v13, 2, v15")  # + s1*4
        k("v_lshlrev_b32_e32 v18, 7, v6")
        k("v_lshl_add_u32 v19, v12, 2, v18")  # BETA[head][s0]
        k("v_lshl_add_u32 v18, v13, 2, v18")  # BETA[head][s1]
        TV = 24
        for kk in range(16):
            k("ds_load_b32 v%d, v%d offset:%d" % (TV + kk, 16 + (kk & 1), P_TT + (kk >> 1) * 2 * RS144))
        k("ds_load_b32 v20, v19 offset:%d" % P_BETA)
        k("ds_load_b32 v21, v18 offset:%d" % P_BETA)
        k("s_waitcnt lgkmcnt(0)")
        for kk in range(16):
            k("v_mul_f32_e32 v%d, v%d, v%d" % (TV + kk, TV + kk, 20 + (kk & 1)))
            k("v_add_nc_u32_e32 v22, %d, v14" % (2 * (kk >> 1)))  # t
            k("v_cmp_ge_u32_e32 vcc_lo, v22, v%d" % (12 + (kk & 1)))  # s <= t
            k("v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo" % (TV + kk, TV + kk))
        # record (c*32 + hk + 16 head) + R_TC + hp*2048 + x*128 + qh*64
        k("v_lshlrev_b32_e32 v22, 4, v6")
        k("v_add_nc_u32_e32 v22, s20, v22")
        k("s_mul_i32 s31, s21, 32")
        k("v_add_nc_u32_e32 v22, s31, v22")
        k("v_mul_lo_u32 v22, %d, v22" % REC)
        k("v_lshl_add_u32 v22, v7, 11, v22")
        k("v_lshl_add_u32 v22, v9, 7, v22")
        k("v_lshl_add_u32 v22, v10, 6, v22")
        for q in range(4):
            k("global_store_b128 v22, v[%d:%d], s[4:5] offset:%d" % (TV + 4 * q, TV + 4 * q + 3, R_TC + 16 * q))
    else:
        # Tb[t][c] = T[t][c] beta_c SC_T (c <= t), thread (h = tid >> 6, t = (tid >> 1) & 31, half = tid & 1)
        k("v_lshrrev_b32_e32 v6, 6, v0")  # h
        k("v_lshrrev_b32_e32 v7, 1, v0")
        k("v_and_b32_e32 v7, 31, v7")  # t
        k("v_and_b32_e32 v9, 1, v0")  # half
        k("v_mul_u32_u24_e32 v10, %d, v6" % (32 * RS144))
        k("v_mul_u32_u24_e32 v11, %d, v7" % RS144)
        k("v_add_nc_u32_e32 v10, v10, v11")
        k("v_lshl_add_u32 v10, v9, 6, v10")  # TT[h][t][16 half]
        k("v_lshlrev_b32_e32 v11, 7, v6")
        k("v_lshl_add_u32 v11, v9, 6, v11")  # BETA[h][16 half]
        TV, BV = 24, 40
        for q in range(4):
            k("ds_load_b128 v[%d:%d], v10 offset:%d" % (TV + 4 * q, TV + 4 * q + 3, P_TT + 16 * q))
            k("ds_load_b128 v[%d:%d], v11 offset:%d" % (BV + 4 * q, BV + 4 * q + 3, P_BETA + 16 * q))
        k("s_waitcnt lgkmcnt(0)")
        k("v_lshlrev_b32_e32 v12, 4, v9")  # c0 = 16 half
        HH, LL = 56, 72
        for q in range(16):
            k("v_mul_f32_e32 v%d, v%d, v%d" % (TV + q, TV + q, BV + q))
            k("v_mul_f32_e32 v%d, %s, v%d" % (TV + q, f32hex(SC_T), TV + q))
            k("v_add_nc_u32_e32 v13, %d, v12" % q)
            k("v_cmp_ge_u32_e32 vcc_lo, v7, v13")  # c <= t
            k("v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo" % (TV + q, TV + q))
            split_hl(k, TV + q, HH + q, LL + q, 88)
        for q in range(8):
            k("v_pack_b32_f16 v%d, v%d, v%d" % (HH + q, HH + 2 * q, HH + 2 * q + 1))
            k("v_pack_b32_f16 v%d, v%d, v%d" % (LL + q, LL + 2 * q, LL + 2 * q + 1))
        k("v_lshlrev_b32_e32 v14, 4, v6")
        k("v_add_nc_u32_e32 v14, s20, v14")  # hv
        k("s_mul_i32 s31, s21, 32")
        k("v_add_nc_u32_e32 v14, s31, v14")
        k("v_mul_lo_u32 v14, %d, v14" % REC)
        k("v_lshlrev_b32_e32 v15, 6, v7")
        k("v_lshl_add_u32 v15, v9, 5, v15")
        k("v_add_nc_u32_e32 v14, v14, v15")
        k("global_store_b128 v14, v[%d:%d], s[4:5] offset:%d" % (HH, HH + 3, R_TBH))
        k("global_store_b128 v14, v[%d:%d], s[4:5] offset:%d" % (HH + 4, HH + 7, R_TBH + 16))
        k("global_store_b128 v14, v[%d:%d], s[4:5] offset:%d" % (LL, LL + 3, R_TBL))
        k("global_store_b128 v14, v[%d:%d], s[4:5] offset:%d" % (LL + 4, LL + 7, R_TBL + 16))
    k.sect(None)
    k.label(".Lprep_end")
    return k.text(64, P_LDS, 184, 48, doc)


# ------------------------------------------------------------------------------------------------
# pf_gdn_chunk
# ------------------------------------------------------------------------------------------------
SC_S = 16.0  # state S' = SC_S * S in VGPRs (|S| < 4094 for f16 hi)
SC_K = 16.0  # k^ in the WMMA operands (|k^| <= 1)
SC_Q = 128.0  # q^ (|q^| <= 1/sqrt(128))
SC_R = 4.0  # R = V - Gam Z
SC_U = SC_S / SC_K  # U (K~^T U lands on S' unscaled)
C_QAH, C_QAL, C_KAH, C_KAL = 0x0000, 0x2200, 0x4400, 0x6600  # f16 [32 t][136] (q^, k^ rows; WMMA A for Z, Y)
C_KTH, C_KTL = 0x8800, 0xB000  # f16 [128 i][40] (kd_s k^_s columns; WMMA A for the state update)
C_KP = 0x8800  # hyb: f32 [2 h][8 r][16 x][16 (2v + p)] SC_S kd_s k^_s, DPP coefficients of the state update
C_TBP = 0xD800  # the chunk record's Tb/P hi/lo (8 KiB, record layout R_TBH .. R_PL)
C_OST = 0x0000  # f32 [32 t][132] O rows for the epilogue (aliases QA/KA, dead after the Z/Y products)
C_NRM = 0xF800  # f32 [128] ssm_norm
C_LDS = 0xFA00
OSTR = 528
AST, KST = 272, 80
INLINE = {1.0: "1.0", 2.0: "2.0", 4.0: "4.0", 0.5: "0.5"}
# VGPRs
V_W, V_WV, V_PREVQK, V_PREVV, V_PTB, V_PQK = 128, 132, 136, 139, 144, 152
ST = 192


def gen_gdn_chunk(h16=True, prec="hyb", skip=()):
    """prec 'hyb': Z, Y, P U on WMMA (f16 hi/lo x3), U = Tb R and the state update in f32 VALU (the engine kernel);
    'x3': every product on WMMA as x3; 'f16': every product on WMMA as plain f16 (x3/f16: A/B only, prep tc=False).
    h16: f16 QKVZ rows; the next chunk's q/k, v and z rows are prefetched (packed) during the current chunk.
    f32 rows: only the q/k rows and the record are prefetched; v and z rows are loaded when used."""
    RS = 0x6000 if h16 else 0xC000
    ES = 2 if h16 else 4
    hyb = prec == "hyb"
    x3 = prec in ("x3", "hyb")
    if hyb:  # KP (f32 coefficients of the state update) instead of KT hi/lo
        CTBP, CNRM, CLDS = 0xC800, 0xE800, 0xEA00
    else:
        CTBP, CNRM, CLDS = C_TBP, C_NRM, C_LDS
    V_PV, V_PZ = (168, 184) if h16 else (None, None)
    k = MK("pf_gdn_chunk" + {"hyb": "", "x3": "_x3", "f16": "_f16"}[prec] + ("_h" if h16 else ""), skip)
    if hyb:
        steps = """  B. q^ = silu(conv(q)) rq * %g, k^ = silu(conv(k)) rk (waves 0-3: q channels, 4-7: k channels; pf_conv_c order)
     -> LDS: QA, KA [t][i] as f16 hi/lo (WMMA A operands), KP = %g kd_s k^_s as f32 [h][r][x][2v + p] (G coefficients).
  C. Z = KA S', Y = QA S'                      (WMMA x3, S' converted to f16 hi/lo B operands per tile)
  D. R = V - Gam Z  (V = silu(conv(v)) of column j, rows t >= m zero)
  E. U = Tb R                                  (f32 VALU: Tb from the record as DPP coefficients, R of the other row
                                                parity by permlanex16)
  F. O = Gam Y + P U                           (WMMA x3, P from the record via LDS, U -> f16 hi/lo B operands)
  G. S' = Gam_31 S' + K~^T U                   (f32 VALU, DPP row_share coefficients from KP)""" % (SC_Q, SC_S)
        prod = "Z, Y, P U: f16 hi/lo pairs, hi*hi + hi*lo + lo*hi, f32 accumulate; U = Tb R and K~^T U: f32"
    else:
        steps = """  B. q^ = silu(conv(q)) rq * %g, k^ = silu(conv(k)) rk * %g (waves 0-3: q channels, 4-7: k channels; pf_conv_c order)
     -> LDS as f16 hi/lo: QA, KA [t][i] and KT [i][s] = kd_s k^_s.
  C. Z = KA S', Y = QA S'                      (WMMA, S' converted to f16 hi/lo B operands per tile)
  D. R = V - Gam Z  (V = silu(conv(v)) of column j, rows t >= m zero)
  E. U = Tb R                                  (WMMA, Tb from the record via LDS)
  F. O = Gam Y + P U                           (WMMA, P from the record via LDS)
  G. S' = Gam_31 S' + KT U                     (WMMA into the state tiles)""" % (SC_Q, SC_K)
        prod = "f16 hi/lo pairs, hi*hi + hi*lo + lo*hi, f32 accumulate" if x3 else "f16, f32 accumulate"
    doc = """
pf_gdn_chunk%s - sequential part of the chunked gated delta rule (gen_pf_gdn.py): one workgroup per v-head hv
(8 waves), wave w owns state columns j = 16w .. 16w+15 as eight 16x16 f32 WMMA accumulator tiles (S' = %g S, rows
i = 16r + 2v + h). Per 32-token chunk c (record from pf_gdn_prep; the rows and record of chunk c+1 are prefetched during
chunk c):
%s
  H. y = O rsq(mean_j O^2 + 1e-6) ssm_norm[j] sigmoid(z) -> Q8_1 (rows t < m): O rows through LDS, wave w quantises
     rows 4w .. 4w+3 (block amax and integer sum within 8-lane groups)
Products: %s. End: S written back in place.

Kernarg (64 B):
  +0x00 u64 out_q8    Q8_1 rows, 5120 B per token
  +0x08 u64 qkvz      %s rows, %d B per token: Q[2048] | K[2048] | V[4096] | z[4096]
  +0x10 u64 rec       pf_gdn_prep records
  +0x18 u64 state     f32 [32][128][128] (in place)
  +0x20 u64 conv_st   f32 [3][8192] conv state, row stride 0x8000 (read only)
  +0x28 u64 conv_w    f32 [8192][4]
  +0x30 u64 ssm_norm  f32[128]
  +0x38 u32 n_tok     1 .. PF_C; rows up to ceil32(n) must be addressable
Launch: block_x = 256, grid_x = 32 * 256, lds_bytes = %d
""" % ({"hyb": "", "x3": "_x3", "f16": "_f16"}[prec] + ("_h" if h16 else ""), SC_S, steps, prod,
       "f16" if h16 else "f32", RS, CLDS)

    def c2b(src, dh, dl, sc):
        """C-layout f32 VGPR src (rows 2v + h) -> B-layout f16 pair words (hi part dh, lo part dl), scaled by sc."""
        k("v_fma_mixlo_f16 v8, v%d, %s, 0" % (src, sc))
        if x3:
            k("v_fma_mixhi_f16 v8, v%d, %s, -v8 op_sel_hi:[0,0,1]" % (src, sc))
        k("v_permlanex16_b32 v9, v8, s100, s101")
        k("v_perm_b32 v%d, v9, v8, v6" % dh)
        if x3:
            k("v_perm_b32 v%d, v9, v8, v7" % dl)

    def wmma(d, a, b, c):
        k("v_wmma_f32_16x16x16_f16 v[%d:%d], v[%d:%d], v[%d:%d], %s" % (d, d + 7, a, a + 7, b, b + 7, c))

    def wmma3(d, ah, al, bh, bl, first):
        wmma(d, ah, bh, "0" if first else "v[%d:%d]" % (d, d + 7))
        if x3:
            wmma(d, ah, bl, "v[%d:%d]" % (d, d + 7))
            wmma(d, al, bh, "v[%d:%d]" % (d, d + 7))

    def a_loads(base_v, base_lds, off, regs_hi, regs_lo):
        """A operand tile from LDS: 2 x b128 at base_v + off (hi), + (lo region delta) (lo)."""
        k("ds_load_b128 v[%d:%d], v%d offset:%d" % (regs_hi, regs_hi + 3, base_v, base_lds[0] + off))
        k("ds_load_b128 v[%d:%d], v%d offset:%d" % (regs_hi + 4, regs_hi + 7, base_v, base_lds[0] + off + 16))
        if x3:
            k("ds_load_b128 v[%d:%d], v%d offset:%d" % (regs_lo, regs_lo + 3, base_v, base_lds[1] + off))
            k("ds_load_b128 v[%d:%d], v%d offset:%d" % (regs_lo + 4, regs_lo + 7, base_v, base_lds[1] + off + 16))

    LPT = 4 if x3 else 2  # LDS loads per A tile (hi [+ lo])

    def conv32(X, Wr):
        for t in range(CH):
            k("v_mul_f32_e32 v8, v%d, v%d" % (Wr, X + t))
            for d in range(1, 4):
                k("v_fmac_f32_e32 v8, v%d, v%d" % (Wr + d, X + t + d))
            sigmoid(k, 9, 8)
            k("v_mul_f32_e32 v%d, v8, v9" % (X + t))

    def mask32(X):
        for t in range(CH):
            k("s_cmp_lt_u32 %d, s23" % t)
            k("s_cselect_b32 s30, -1, 0")
            k("v_cndmask_b32_e64 v%d, 0, v%d, s30" % (X + t, X + t))

    def row_loads(dst_packed, dst_f32, voff, s_row0, nrows=CH, stride_rows=1, voff_extra=None):
        """Rows s_row0 + stride_rows*r (r < nrows) of one channel (VGPR byte offset voff): f16 rows packed two per
        VGPR (row r -> dst_packed + r/2, half r&1, d16 loads), or f32 rows one per VGPR (dst_f32 + r)."""
        k("s_mul_i32 s30, %s, 0x%x" % (s_row0, RS))
        add64(k, 98, 6, "s30")
        for r in range(nrows):
            if h16:
                k("global_load_d16%s_b16 v%d, v%d, s[98:99]" % ("_hi" if r & 1 else "", dst_packed + r // 2, voff))
            else:
                k("global_load_b32 v%d, v%d, s[98:99]" % (dst_f32 + r, voff))
            if r < nrows - 1:
                add64(k, 98, 98, "0x%x" % (RS * stride_rows))

    def unpack_rows(dst, src_packed, n):
        for r in range(n):
            k("v_cvt_f32_f16_e64 v%d, v%d%s" % (dst + r, src_packed + r // 2, ".h" if r & 1 else ""))

    # ---------------- setup
    k("s_load_b512 s[4:19], s[0:1], 0x0")
    k("v_and_b32_e32 v1, 31, v0")
    k("v_and_b32_e32 v3, 15, v0")  # n
    k("v_lshrrev_b32_e32 v4, 4, v1")  # h
    k("v_lshrrev_b32_e32 v8, 5, v0")
    k("v_readfirstlane_b32 s24, v8")  # wave
    k("s_lshr_b32 s25, s24, 2")  # role: 0 q, 1 k
    k("v_lshl_or_b32 v2, v8, 4, v3")
    k("v_lshlrev_b32_e32 v2, 2, v2")  # j * 4
    k("s_and_b32 s20, s2, 15")  # hk
    k("s_mov_b32 s100, 0x76543210")
    k("s_mov_b32 s101, 0xfedcba98")
    k("v_cmp_gt_u32_e32 vcc_lo, 16, v1")
    k("v_mov_b32_e32 v6, 0x05040100")
    k("s_mov_b32 s96, 0x01000504")
    k("v_cndmask_b32_e64 v6, s96, v6, vcc_lo")  # selH
    k("v_mov_b32_e32 v7, 0x07060302")
    k("s_mov_b32 s96, 0x03020706")
    k("v_cndmask_b32_e64 v7, s96, v7, vcc_lo")  # selL
    # per-thread channel offsets: q/k role channel ch = role*2048 + hk*128 + (tid & 127); V channel 4096 + hv*128 + j
    k("v_and_b32_e32 v10, 127, v0")
    k("s_lshl_b32 s30, s25, 11")
    k("s_lshl_b32 s31, s20, 7")
    k("s_add_u32 s30, s30, s31")
    k("v_add_nc_u32_e32 v10, s30, v10")  # ch (q/k)
    k("v_lshrrev_b32_e32 v11, 2, v2")
    k("s_lshl_b32 s30, s2, 7")
    k("s_add_u32 s30, s30, 4096")
    k("v_add_nc_u32_e32 v11, s30, v11")  # ch (v)
    k("s_waitcnt lgkmcnt(0)")
    k("v_lshlrev_b32_e32 v12, 4, v10")
    k("global_load_b128 v[%d:%d], v12, s[14:15]" % (V_W, V_W + 3))
    k("v_lshlrev_b32_e32 v12, 4, v11")
    k("global_load_b128 v[%d:%d], v12, s[14:15]" % (V_WV, V_WV + 3))
    k("v_lshlrev_b32_e32 v12, 2, v10")
    k("v_lshlrev_b32_e32 v13, 2, v11")
    for r in range(3):  # rows -3 .. -1 of chunk 0: the conv state (f32)
        add64(k, 98, 12, "0x%x" % (r * 0x8000))
        k("global_load_b32 v%d, v12, s[98:99]" % (V_PREVQK + r))
        k("global_load_b32 v%d, v13, s[98:99]" % (V_PREVV + r))
    k("v_and_b32_e32 v12, 127, v0")
    k("v_lshlrev_b32_e32 v12, 2, v12")
    k("global_load_b32 v5, v12, s[16:17]")  # ssm_norm[tid & 127] -> LDS (stored before the first barrier)
    k("s_lshl_b32 s30, s2, 16")
    add64(k, 28, 10, "s30")
    k("v_lshl_add_u32 v12, v4, 9, v2")  # h*512 + j*4
    for r in range(8):
        for v in range(8):
            if v % 4 == 0:
                add64(k, 96, 28, "0x%x" % ((16 * r + 2 * v) * 512))
            k("global_load_b32 v%d, v12, s[96:97] offset:%d" % (ST + 8 * r + v, (2 * (v % 4)) * 512))
    k("s_waitcnt vmcnt(0)")
    k("v_and_b32_e32 v12, 127, v0")
    k("v_lshlrev_b32_e32 v12, 2, v12")
    k("ds_store_b32 v12, v5 offset:%d" % CNRM)
    for i in range(64):
        k("v_mul_f32_e32 v%d, %s, v%d" % (ST + i, f32hex(SC_S), ST + i))
    # VGPR byte offsets of the channel in a QKVZ row
    k("v_lshlrev_b32_e32 v14, %d, v10" % (ES // 2))  # q/k ch * ES
    k("v_lshlrev_b32_e32 v15, %d, v11" % (ES // 2))  # v ch * ES
    k("s_mov_b32 s21, 0")
    k("s_cmp_eq_u32 s18, 0")
    k("s_cbranch_scc1 .Lck_store")

    def prefetch_qk(s_row0):
        row_loads(V_PQK, V_PQK, 14, s_row0)

    def prefetch_ptb(rec_pair):
        k("v_lshlrev_b32_e32 v12, 5, v0")  # tid * 32
        k("global_load_b128 v[%d:%d], v12, s[%d:%d]" % (V_PTB, V_PTB + 3, rec_pair, rec_pair + 1))
        k("global_load_b128 v[%d:%d], v12, s[%d:%d] offset:16" % (V_PTB + 4, V_PTB + 7, rec_pair, rec_pair + 1))

    def store_ptb():
        k("v_lshlrev_b32_e32 v12, 5, v0")
        k("ds_store_b128 v12, v[%d:%d] offset:%d" % (V_PTB, V_PTB + 3, CTBP))
        k("ds_store_b128 v12, v[%d:%d] offset:%d" % (V_PTB + 4, V_PTB + 7, CTBP + 16))

    def prefetch_v(s_row0):
        row_loads(V_PV, None, 15, s_row0)

    def z_rows(s_row0, dst):
        """z of rows t0 + 4w + r (r < 4), columns 4l .. 4l+3 of head hv: f16 rows -> dst + 2r (b64), f32 -> dst + 4r."""
        k("v_lshlrev_b32_e32 v12, %d, v1" % (3 if h16 else 4))  # lane * 4 values
        k("s_lshl_b32 s30, s2, 7")
        k("s_add_u32 s30, s30, 8192")
        k("s_mul_i32 s30, s30, %d" % ES)
        k("s_lshl_b32 s31, s24, 2")
        k("s_add_u32 s31, s31, %s" % s_row0)
        k("s_mul_i32 s31, s31, 0x%x" % RS)
        k("s_add_u32 s30, s30, s31")
        add64(k, 98, 6, "s30")
        for r in range(4):
            if h16:
                k("global_load_b64 v[%d:%d], v12, s[98:99]" % (dst + 2 * r, dst + 2 * r + 1))
            else:
                k("global_load_b128 v[%d:%d], v12, s[98:99]" % (dst + 4 * r, dst + 4 * r + 3))
            if r < 3:
                add64(k, 98, 98, "0x%x" % RS)

    def prefetch_z(s_row0):
        z_rows(s_row0, V_PZ)

    def smem_rk(rec_pair):
        """rq (q waves) or kd, rk (k waves) of the chunk record at s[rec_pair] -> s[64:95] (and s[32:63])."""
        lab_k, lab_dn = k.lab("rk"), k.lab("rkd")
        k("s_cmp_eq_u32 s25, 0")
        k("s_cbranch_scc0 %s" % lab_k)
        add64(k, 30, rec_pair, "0x%x" % R_RQ)
        k("s_load_b512 s[64:79], s[30:31], 0x0")
        k("s_load_b512 s[80:95], s[30:31], 0x40")
        k("s_branch %s" % lab_dn)
        k.label(lab_k)
        add64(k, 30, rec_pair, "0x%x" % R_KD)
        k("s_load_b512 s[32:47], s[30:31], 0x0")
        k("s_load_b512 s[48:63], s[30:31], 0x40")
        k("s_load_b512 s[64:79], s[30:31], 0x80")  # R_RK = R_KD + 0x80
        k("s_load_b512 s[80:95], s[30:31], 0xc0")
        k.label(lab_dn)

    # prologue: chunk 0 prefetch (q/k rows, record Tb/P, v rows, z rows; issue order fixes the vmcnt waits below)
    k("s_mov_b32 s26, s8")
    k("s_mov_b32 s27, s9")
    k("s_mul_i32 s30, s2, %d" % REC)
    add64(k, 26, 26, "s30")  # rec(0, hv)
    prefetch_qk("0")
    prefetch_ptb(26)
    if h16:
        prefetch_v("0")
        prefetch_z("0")
        k("s_waitcnt vmcnt(36)")
    else:
        k("s_waitcnt vmcnt(0)")
    store_ptb()
    smem_rk(26)
    # ================= chunk loop
    k.label(".Lck_chunk")
    k("s_lshl_b32 s22, s21, 5")  # t0
    k("s_sub_u32 s23, s18, s22")
    k("s_min_u32 s23, s23, %d" % CH)  # m
    k("s_lshl_b32 s30, s21, 5")
    k("s_add_u32 s30, s30, s2")
    k("s_mul_i32 s30, s30, %d" % REC)
    add64(k, 26, 8, "s30")  # rec(c, hv)
    add64(k, 96, 26, "0x%x" % (32 * REC))  # rec(c+1, hv)
    k("s_add_u32 s103, s22, 32")  # t0 of chunk c+1
    k("s_cmp_lt_u32 s103, s18")
    k("s_cselect_b32 s19, 1, 0")  # has_next (s19: kernarg pad)
    # ---------------- B: q/k conv of chunk c
    k.sect("AB")
    X = 16
    k("s_waitcnt vmcnt(%d)" % (36 if h16 else 0))  # PQK(c) (PV(c) 32 and PZ(c) 4 may be outstanding)
    k("s_waitcnt lgkmcnt(0)")  # rq / rk / kd SGPRs
    for r in range(3):
        k("v_mov_b32_e32 v%d, v%d" % (X + r, V_PREVQK + r))
    if h16:
        unpack_rows(X + 3, V_PQK, CH)
    else:
        for r in range(CH):
            k("v_mov_b32_e32 v%d, v%d" % (X + 3 + r, V_PQK + r))
    for r in range(3):  # rows 29..31 are the next chunk's rows -3..-1
        k("v_mov_b32_e32 v%d, v%d" % (V_PREVQK + r, X + 32 + r))
    lab = k.lab("nopq")
    k("s_cmp_eq_u32 s19, 0")
    k("s_cbranch_scc1 %s" % lab)
    prefetch_qk("s103")
    prefetch_ptb(96)
    k.label(lab)
    conv32(X, V_W)
    mask32(X)
    k("v_and_b32_e32 v12, 127, v0")
    k("v_lshlrev_b32_e32 v10, 1, v12")  # i * 2 (QA/KA column)
    k("v_mul_u32_u24_e32 v11, %d, v12" % KST)  # i * 80 (KT row)
    k("s_cmp_eq_u32 s25, 0")
    k("s_cbranch_scc0 .Lck_kst")
    k("s_mov_b32 s103, %s" % f32hex(SC_Q))
    for t in range(CH):
        k("v_mul_f32_e32 v%d, s%d, v%d" % (X + t, 64 + t, X + t))
        k("v_fma_mixlo_f16 v8, v%d, s103, 0" % (X + t))
        k("ds_store_b16 v10, v8 offset:%d" % (C_QAH + t * AST))
        if x3:
            k("v_fma_mixlo_f16 v9, v%d, s103, -v8 op_sel_hi:[0,0,1]" % (X + t))
            k("ds_store_b16 v10, v9 offset:%d" % (C_QAL + t * AST))
    k("s_branch .Lck_stdone")
    k.label(".Lck_kst")
    k("s_mov_b32 s103, %s" % f32hex(SC_K))
    for t in range(CH):
        k("v_mul_f32_e32 v%d, s%d, v%d" % (X + t, 64 + t, X + t))  # k^
        k("v_fma_mixlo_f16 v8, v%d, s103, 0" % (X + t))
        k("ds_store_b16 v10, v8 offset:%d" % (C_KAH + t * AST))
        if x3:
            k("v_fma_mixlo_f16 v9, v%d, s103, -v8 op_sel_hi:[0,0,1]" % (X + t))
            k("ds_store_b16 v10, v9 offset:%d" % (C_KAL + t * AST))
    for t in range(CH):  # kd_t k^_t (kd parity-split in s[32 + (t&1)*16 + (t>>1)])
        k("v_mul_f32_e32 v%d, s%d, v%d" % (X + t, 32 + (t & 1) * 16 + (t >> 1), X + t))
    if hyb:
        # KP[h][r][x][2v + p] = SC_S kd_s k^_s[i], i = 16r + 2v + h, s = 2x + (p ? 1 - h : h): thread i holds column i
        k("v_and_b32_e32 v12, 127, v0")
        k("v_and_b32_e32 v11, 1, v12")
        k("v_lshlrev_b32_e32 v11, 13, v11")  # h * 8192
        k("v_lshrrev_b32_e32 v13, 4, v12")
        k("v_lshl_add_u32 v11, v13, 10, v11")  # + r * 1024
        k("v_bfe_u32 v13, v12, 1, 3")
        k("v_lshl_add_u32 v11, v13, 3, v11")  # + v * 8
        k("s_mov_b32 vcc_lo, 0xaaaaaaaa")  # odd channels: h = 1
        k("s_mov_b32 s103, %s" % f32hex(SC_S))
        for x in range(16):
            k("v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo" % (64 + 2 * x, X + 2 * x, X + 2 * x + 1))  # own
            k("v_cndmask_b32_e32 v%d, v%d, v%d, vcc_lo" % (65 + 2 * x, X + 2 * x + 1, X + 2 * x))  # other
            k("v_mul_f32_e32 v%d, s103, v%d" % (64 + 2 * x, 64 + 2 * x))
            k("v_mul_f32_e32 v%d, s103, v%d" % (65 + 2 * x, 65 + 2 * x))
            k("ds_store_b64 v11, v[%d:%d] offset:%d" % (64 + 2 * x, 65 + 2 * x, C_KP + 64 * x))
        k.label(".Lck_stdone")
    HP, LP = 64, 80
    for p in range(16 if not hyb else 0):
        k("v_fma_mixlo_f16 v%d, v%d, s103, 0" % (HP + p, X + 2 * p))
        k("v_fma_mixhi_f16 v%d, v%d, s103, 0" % (HP + p, X + 2 * p + 1))
        if x3:
            k("v_fma_mixlo_f16 v%d, v%d, s103, -v%d op_sel_hi:[0,0,1]" % (LP + p, X + 2 * p, HP + p))
            k("v_fma_mixhi_f16 v%d, v%d, s103, -v%d op_sel:[0,0,1] op_sel_hi:[0,0,1]" % (LP + p, X + 2 * p + 1, HP + p))
    for q in range(4 if not hyb else 0):
        k("ds_store_b128 v11, v[%d:%d] offset:%d" % (HP + 4 * q, HP + 4 * q + 3, C_KTH + 16 * q))
        if x3:
            k("ds_store_b128 v11, v[%d:%d] offset:%d" % (LP + 4 * q, LP + 4 * q + 3, C_KTL + 16 * q))
    if not hyb:
        k.label(".Lck_stdone")
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")
    # ---------------- C: Z = KA S', Y = QA S' (A operands double-buffered from LDS)
    k.sect("C")
    ZA, YA, SBH, SBL = 16, 32, 48, 56
    BUF = [64, 96]  # per buffer: KAH +0, KAL +8, QAH +16, QAL +24
    k("v_mul_u32_u24_e32 v10, %d, v3" % AST)  # n * 272

    def c_loads(step, buf):
        r, tt = step >> 1, step & 1
        off = tt * 16 * AST + r * 32
        a_loads(10, (C_KAH, C_KAL), off, buf, buf + 8)
        a_loads(10, (C_QAH, C_QAL), off, buf + 16, buf + 24)

    c_loads(0, BUF[0])
    for step in range(16):
        r, tt = step >> 1, step & 1
        buf = BUF[step & 1]
        if step < 15:
            c_loads(step + 1, BUF[(step + 1) & 1])
            k("s_waitcnt lgkmcnt(%d)" % (2 * LPT))
        else:
            k("s_waitcnt lgkmcnt(0)")
        if tt == 0:
            for v in range(8):
                c2b(ST + 8 * r + v, SBH + v, SBL + v, "1.0")
        wmma3(ZA + 8 * tt, buf, buf + 8, SBH, SBL, r == 0)
        wmma3(YA + 8 * tt, buf + 16, buf + 24, SBH, SBL, r == 0)
    k("v_nop")
    # Gam (parity-split) -> s[32:63], Gam_31 -> s102 (SMEM latency hidden by the V conv)
    k.sect("VZ")
    add64(k, 30, 26, "0x%x" % R_GAM)
    k("s_load_b512 s[32:47], s[30:31], 0x0")
    k("s_load_b512 s[48:63], s[30:31], 0x40")
    k("s_load_b32 s102, s[30:31], 0x7c")
    # ---------------- D: V conv, R = V - Gam Z / (SC_K SC_S), Y *= Gam (SC_P SC_U) / (SC_Q SC_S)
    VX = 64
    for r in range(3):
        k("v_mov_b32_e32 v%d, v%d" % (VX + r, V_PREVV + r))
    if h16:
        lab_a, lab_b = k.lab("vw"), k.lab("vwd")
        k("s_cmp_eq_u32 s19, 0")
        k("s_cbranch_scc1 %s" % lab_a)
        k("s_waitcnt vmcnt(38)")  # PV(c) done; PZ(c) 4 + PQK(c+1) 32 + PTB(c+1) 2 outstanding
        k("s_branch %s" % lab_b)
        k.label(lab_a)
        k("s_waitcnt vmcnt(4)")
        k.label(lab_b)
        unpack_rows(VX + 3, V_PV, CH)
    else:
        row_loads(None, VX + 3, 15, "s22")
        k("s_waitcnt vmcnt(0)")
    for r in range(3):
        k("v_mov_b32_e32 v%d, v%d" % (V_PREVV + r, VX + 32 + r))
    if h16:
        lab = k.lab("nopv")
        k("s_cmp_eq_u32 s19, 0")
        k("s_cbranch_scc1 %s" % lab)
        k("s_add_u32 s103, s22, 32")
        prefetch_v("s103")
        k.label(lab)
    conv32(VX, V_WV)
    mask32(VX)
    k("s_waitcnt lgkmcnt(0)")  # Gam
    k("v_cmp_gt_u32_e32 vcc_lo, 16, v1")  # h == 0
    for tt in range(2):
        for v in range(8):
            t0 = 16 * tt + 2 * v
            u = 8 * tt + v
            k("v_cndmask_b32_e32 v10, v%d, v%d, vcc_lo" % (VX + t0 + 1, VX + t0))  # V of row 2v + h (+16tt)
            k("v_mov_b32_e32 v11, s%d" % (32 + u))  # Gam of row t = 2(8tt + v) + h: s[32 + h*16 + u]
            k("v_mov_b32_e32 v12, s%d" % (48 + u))
            k("v_cndmask_b32_e32 v11, v12, v11, vcc_lo")
            k("v_mul_f32_e32 v12, v11, v%d" % (ZA + u))
            k("v_fma_f32 v%d, v12, %s, v10" % (ZA + u, f32hex(-1.0 / (SC_K * SC_S))))  # R
            k("v_mul_f32_e32 v%d, v11, v%d" % (YA + u, YA + u))
            k("v_mul_f32_e32 v%d, %s, v%d" % (YA + u, f32hex(SC_P * SC_U / (SC_Q * SC_S)), YA + u))
    if hyb:
        # ---------------- E (f32 VALU): U[2u'+h] = sum_{u<=u'} TC[2u'](lane u) R_own[u] + TC[2u'+1](lane u) R_oth[u]
        k.sect("EF")
        ROTH, TCV, UA = 48, 64, 112
        for u in range(16):
            k("v_permlanex16_b32 v%d, v%d, s100, s101" % (ROTH + u, ZA + u))
        k("v_lshlrev_b32_e32 v10, 11, v4")
        k("v_lshl_add_u32 v10, v3, 7, v10")  # h*2048 + n*128
        for q in range(8):
            k("ds_load_b128 v[%d:%d], v10 offset:%d" % (TCV + 4 * q, TCV + 4 * q + 3, CTBP + R_TC + 16 * q))
        k("s_waitcnt lgkmcnt(0)")
        dpp = "row_mask:0xf bank_mask:0xf"
        for u in range(16):  # accumulator-interleaved: consecutive FMAs write different U rows
            for pp, src in ((0, ZA + u), (1, ROTH + u)):
                for up in range(u, 16):
                    op = "v_mul_f32_dpp" if (u == 0 and pp == 0) else "v_fmac_f32_dpp"
                    k("%s v%d, v%d, v%d row_share:%d %s" % (op, UA + up, TCV + 2 * up + pp, src, u, dpp))
        # ---------------- F: O = Gam Y + P U (U -> f16 hi/lo B operands)
        UBH, UBL = 48, 64
        TA = 80
        k("v_lshlrev_b32_e32 v10, 6, v3")  # n * 64 (record rows)

        def tbp_loads(hi_off, lo_off, tt):
            for ss in range(2):
                o = tt * 16 * 64 + ss * 32
                a_loads(10, (CTBP + hi_off, CTBP + lo_off), o, TA + 8 * ss, TA + 16 + 8 * ss)

        for ss in range(2):
            for v in range(8):
                c2b(UA + 8 * ss + v, UBH + 8 * ss + v, UBL + 8 * ss + v, INLINE[SC_U])
        tbp_loads(R_PH, R_PL, 0)
        for tt in range(2):
            if tt:
                tbp_loads(R_PH, R_PL, 1)
            k("s_waitcnt lgkmcnt(0)")
            for ss in range(2):
                wmma3(YA + 8 * tt, TA + 8 * ss, TA + 16 + 8 * ss, UBH + 8 * ss, UBL + 8 * ss, False)
            k("v_nop")
        # ---------------- G (f32 VALU): S'[i][j] += sum_s KP (lane u) U[s][j], i = 16r + 2v + h
        k.sect("G")
        UOTH = 16
        for u in range(16):
            k("v_permlanex16_b32 v%d, v%d, s100, s101" % (UOTH + u, UA + u))
        for i in range(64):
            k("v_mul_f32_e32 v%d, s102, v%d" % (ST + i, ST + i))
        # coefficients KP[h][r][x][2v + pp] broadcast from lane x = u of the 16-lane half (DPP row_share)
        k("v_lshlrev_b32_e32 v10, 13, v4")
        k("v_lshl_add_u32 v10, v3, 6, v10")  # h*8192 + n*64
        KPB = [48, 64]
        TMP = 80  # v[80:87] per-element sums

        def kp_loads(r, buf):
            for q in range(4):
                k("ds_load_b128 v[%d:%d], v10 offset:%d" % (buf + 4 * q, buf + 4 * q + 3, C_KP + r * 1024 + 16 * q))

        kp_loads(0, KPB[0])
        for r in range(8):
            buf = KPB[r & 1]
            if r < 7:
                kp_loads(r + 1, KPB[(r + 1) & 1])
                k("s_waitcnt lgkmcnt(4)")
            else:
                k("s_waitcnt lgkmcnt(0)")
            for u in range(16):
                for pp, src in ((0, UA + u), (1, UOTH + u)):
                    for v in range(8):
                        op = "v_mul_f32_dpp" if (u == 0 and pp == 0) else "v_fmac_f32_dpp"
                        k("%s v%d, v%d, v%d row_share:%d %s" % (op, TMP + v, buf + 2 * v + pp, src, u, dpp))
            for v in range(8):
                k("v_add_f32_e32 v%d, v%d, v%d" % (ST + 8 * r + v, ST + 8 * r + v, TMP + v))
    else:
        # ---------------- E: U = Tb R (Tb tiles from LDS)
        k.sect("EF")
        RBH, RBL = 48, 64  # tiles ss: hi v[48 + 8ss], lo v[64 + 8ss]
        TA = 80  # per tt: hi ss0 +0, hi ss1 +8, lo ss0 +16, lo ss1 +24
        UA = 16
        k("v_lshlrev_b32_e32 v10, 6, v3")  # n * 64 (record rows)

        def tbp_loads(hi_off, lo_off, tt):
            for ss in range(2):
                o = tt * 16 * 64 + ss * 32
                a_loads(10, (CTBP + hi_off, CTBP + lo_off), o, TA + 8 * ss, TA + 16 + 8 * ss)

        tbp_loads(R_TBH, R_TBL, 0)
        k("s_mov_b32 s103, %s" % f32hex(SC_R))
        for ss in range(2):
            for v in range(8):
                c2b(ZA + 8 * ss + v, RBH + 8 * ss + v, RBL + 8 * ss + v, "s103")
        for tt in range(2):
            if tt:
                tbp_loads(R_TBH, R_TBL, 1)
            k("s_waitcnt lgkmcnt(0)")
            for ss in range(2):
                wmma3(UA + 8 * tt, TA + 8 * ss, TA + 16 + 8 * ss, RBH + 8 * ss, RBL + 8 * ss, ss == 0)
            k("v_nop")
        # ---------------- F: O = Gam Y + P U'
        UBH, UBL = 48, 64
        tbp_loads(R_PH, R_PL, 0)
        k("s_mov_b32 s103, %s" % f32hex(SC_U / (SC_T * SC_R)))
        for ss in range(2):
            for v in range(8):
                c2b(UA + 8 * ss + v, UBH + 8 * ss + v, UBL + 8 * ss + v, "s103")
        for tt in range(2):
            if tt:
                tbp_loads(R_PH, R_PL, 1)
            k("s_waitcnt lgkmcnt(0)")
            for ss in range(2):
                wmma3(YA + 8 * tt, TA + 8 * ss, TA + 16 + 8 * ss, UBH + 8 * ss, UBL + 8 * ss, False)
            k("v_nop")
        # ---------------- G: S' = Gam_31 S' + KT U'
        k.sect("G")
        for i in range(64):
            k("v_mul_f32_e32 v%d, s102, v%d" % (ST + i, ST + i))
        k("v_mul_u32_u24_e32 v10, %d, v3" % KST)  # n * 80
        KTB = [[80, 88, 96, 104], [16, 24, 112, 120]]  # per buffer: hi ss0, hi ss1, lo ss0, lo ss1

        def kt_loads(r, buf):
            for ss in range(2):
                a_loads(10, (C_KTH, C_KTL), r * 16 * KST + ss * 32, KTB[buf][ss], KTB[buf][2 + ss])

        kt_loads(0, 0)
        for r in range(8):
            buf = r & 1
            if r < 7:
                kt_loads(r + 1, buf ^ 1)
                k("s_waitcnt lgkmcnt(%d)" % (2 * LPT))
            else:
                k("s_waitcnt lgkmcnt(0)")
            for ss in range(2):
                d = ST + 8 * r
                wmma(d, KTB[buf][ss], UBH + 8 * ss, "v[%d:%d]" % (d, d + 7))
                if x3:
                    wmma(d, KTB[buf][ss], UBL + 8 * ss, "v[%d:%d]" % (d, d + 7))
                    wmma(d, KTB[buf][2 + ss], UBH + 8 * ss, "v[%d:%d]" % (d, d + 7))
        k("v_nop")
    # ---------------- H: RMSNorm, gate, Q8_1. O' -> LDS rows (QA/KA are dead); wave w finishes rows 4w .. 4w+3
    k.sect("H")
    k("s_barrier")  # X: every wave is past C (QA/KA), E/F (TBP) and G (KT)
    lab = k.lab("noptb")
    k("s_cmp_eq_u32 s19, 0")
    k("s_cbranch_scc1 %s" % lab)
    k("s_waitcnt vmcnt(%d)" % (32 if h16 else 0))  # PTB(c+1) (PV(c+1) may be outstanding)
    store_ptb()
    k.label(lab)
    OS = YA
    k("v_mul_u32_u24_e32 v10, %d, v4" % OSTR)
    k("v_add_nc_u32_e32 v10, v10, v2")  # h*528 + j*4
    for u in range(16):
        tt, v = u >> 3, u & 7
        k("ds_store_b32 v10, v%d offset:%d" % (OS + u, C_OST + (16 * tt + 2 * v) * OSTR))
    if not h16:
        k("s_waitcnt vmcnt(0)")
        z_rows("s22", 96)
    k("s_waitcnt lgkmcnt(0)")
    k("s_barrier")  # Y
    lab = k.lab("nork")
    k("s_cmp_eq_u32 s19, 0")
    k("s_cbranch_scc1 %s" % lab)
    smem_rk(96)
    k.label(lab)
    OR, ZF, NR = 48, 64, 80  # O rows v[48:63], z v[64:79], ssm_norm v[80:83]
    k("v_lshlrev_b32_e32 v10, 4, v1")  # lane * 16
    k("s_mul_i32 s30, s24, %d" % (4 * OSTR))
    k("v_add_nc_u32_e32 v11, s30, v10")
    for r in range(4):
        k("ds_load_b128 v[%d:%d], v11 offset:%d" % (OR + 4 * r, OR + 4 * r + 3, C_OST + r * OSTR))
    k("ds_load_b128 v[%d:%d], v10 offset:%d" % (NR, NR + 3, CNRM))
    if h16:
        lab_a, lab_b = k.lab("zw"), k.lab("zwd")
        k("s_cmp_eq_u32 s19, 0")
        k("s_cbranch_scc1 %s" % lab_a)
        k("s_waitcnt vmcnt(32)")  # PZ(c) (PV(c+1) may be outstanding)
        k("s_branch %s" % lab_b)
        k.label(lab_a)
        k("s_waitcnt vmcnt(0)")
        k.label(lab_b)
        for r in range(4):
            for i in range(4):
                k("v_cvt_f32_f16_e64 v%d, v%d%s" % (ZF + 4 * r + i, V_PZ + 2 * r + i // 2, ".h" if i & 1 else ""))
        lab = k.lab("nopz")
        k("s_cmp_eq_u32 s19, 0")
        k("s_cbranch_scc1 %s" % lab)
        k("s_add_u32 s103, s22, 32")
        prefetch_z("s103")
        k.label(lab)
    else:
        k("s_waitcnt vmcnt(0)")
        for i in range(16):
            k("v_mov_b32_e32 v%d, v%d" % (ZF + i, 96 + i))
    k("s_waitcnt lgkmcnt(0)")
    for i in range(16):
        k("v_mul_f32_e32 v%d, %s, v%d" % (OR + i, f32hex(1.0 / (SC_P * SC_U)), OR + i))
    SQ = 84  # v[84:87] per-row sum of squares
    for r in range(4):
        o = OR + 4 * r
        k("v_mul_f32_e32 v%d, v%d, v%d" % (SQ + r, o, o))
        for i in range(1, 4):
            k("v_fmac_f32_e32 v%d, v%d, v%d" % (SQ + r, o + i, o + i))
    wave_sum4(k, [SQ + r for r in range(4)], [88 + r for r in range(4)], 100, 101)
    for r in range(4):
        k("v_mul_f32_e32 v%d, 0x3c000000, v%d" % (SQ + r, SQ + r))  # / 128
        k("v_add_f32_e32 v%d, %s, v%d" % (SQ + r, EPS, SQ + r))
        k("v_rsq_f32_e32 v%d, v%d" % (SQ + r, SQ + r))
    for r in range(4):
        for i in range(4):
            y, z = OR + 4 * r + i, ZF + 4 * r + i
            k("v_mul_f32_e32 v%d, v%d, v%d" % (y, y, SQ + r))
            k("v_mul_f32_e32 v%d, v%d, v%d" % (y, y, NR + i))
            sigmoid(k, z, z)
            k("v_mul_f32_e32 v%d, v%d, v%d" % (y, y, z))
    # Q8_1 block b = lane >> 3 (8 lanes x 4 columns): amax, d, inv, q, integer sum within the 8-lane group
    AM, DD, INV, SS = 88, 92, 96, 100  # v[88..91] amax, v[92..95] d, v[96..99] inv, v[100..103] sum
    for r in range(4):
        o = OR + 4 * r
        k("v_max_f32_e64 v%d, |v%d|, |v%d|" % (AM + r, o, o + 1))
        k("v_max_f32_e64 v%d, v%d, |v%d|" % (AM + r, AM + r, o + 2))
        k("v_max_f32_e64 v%d, v%d, |v%d|" % (AM + r, AM + r, o + 3))
    for dpp in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_xmask:4"):
        for r in range(4):
            k("v_max_f32_dpp v%d, v%d, v%d %s row_mask:0xf bank_mask:0xf" % (AM + r, AM + r, AM + r, dpp))
    for r in range(4):
        a = AM + r
        k("v_mul_f32_e32 v%d, 0x3c010204, v%d" % (DD + r, a))  # d = amax / 127
        k("v_rcp_f32_e32 v%d, v%d" % (INV + r, a))
        k("v_mul_f32_e32 v%d, 0x42fe0000, v%d" % (INV + r, INV + r))
        k("v_cmp_lt_f32_e32 vcc_lo, 0, v%d" % a)
        k("v_cndmask_b32_e32 v%d, 0, v%d, vcc_lo" % (INV + r, INV + r))
        for i in range(4):
            y = OR + 4 * r + i
            k("v_mul_f32_e32 v%d, v%d, v%d" % (y, y, INV + r))
            k("v_rndne_f32_e32 v%d, v%d" % (y, y))
            k("v_min_f32_e32 v%d, 0x42fe0000, v%d" % (y, y))
            k("v_max_f32_e32 v%d, 0xc2fe0000, v%d" % (y, y))
        o = OR + 4 * r
        k("v_add_f32_e32 v%d, v%d, v%d" % (SS + r, o, o + 1))
        k("v_add_f32_e32 v%d, v%d, v%d" % (SS + r, SS + r, o + 2))
        k("v_add_f32_e32 v%d, v%d, v%d" % (SS + r, SS + r, o + 3))
    for dpp in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_xmask:4"):
        for r in range(4):
            k("v_add_f32_dpp v%d, v%d, v%d %s row_mask:0xf bank_mask:0xf" % (SS + r, SS + r, SS + r, dpp))
    PK = 104  # packed qs v[104..107]; (d, s) pairs v[108..115]
    for r in range(4):
        o = OR + 4 * r
        k("v_mul_f32_e32 v%d, v%d, v%d" % (109 + 2 * r, DD + r, SS + r))  # s = d * sum q
        k("v_mov_b32_e32 v%d, v%d" % (108 + 2 * r, DD + r))
        for i in range(4):
            k("v_cvt_i32_f32_e32 v%d, v%d" % (o + i, o + i))
            k("v_and_b32_e32 v%d, 0xff, v%d" % (o + i, o + i))
        k("v_lshl_or_b32 v%d, v%d, 8, v%d" % (PK + r, o + 1, o))
        k("v_lshl_or_b32 v%d, v%d, 16, v%d" % (PK + r, o + 2, PK + r))
        k("v_lshl_or_b32 v%d, v%d, 24, v%d" % (PK + r, o + 3, PK + r))
    # stores: out + (t0 + 4w + r)*5120 + hv*160 + (l >> 3)*40: qs dword at +8 + (l & 7)*4, (d, s) by lane l & 7 == 0
    k("v_lshrrev_b32_e32 v10, 3, v1")
    k("v_mul_u32_u24_e32 v10, 40, v10")
    k("v_and_b32_e32 v11, 7, v1")
    k("v_lshl_add_u32 v11, v11, 2, v10")  # (l>>3)*40 + (l&7)*4
    k("v_and_b32_e32 v12, 7, v1")
    k("v_cmp_eq_u32_e32 vcc_lo, 0, v12")
    k("s_mov_b32 s31, vcc_lo")
    k("s_lshl_b32 s30, s24, 2")
    k("s_add_u32 s30, s30, s22")
    k("s_mul_i32 s30, s30, 0x1400")
    k("s_mul_i32 s103, s2, 160")
    k("s_add_u32 s30, s30, s103")
    add64(k, 98, 4, "s30")
    k("s_lshl_b32 s103, s24, 2")  # row of r = 0 (chunk-relative)
    for r in range(4):
        lab = k.lab("q8s")
        k("s_add_u32 s30, s103, %d" % r)
        k("s_cmp_lt_u32 s30, s23")
        k("s_cbranch_scc0 %s" % lab)
        k("global_store_b32 v11, v%d, s[98:99] offset:8" % (PK + r))
        k("s_mov_b32 s30, exec_lo")
        k("s_mov_b32 exec_lo, s31")
        k("global_store_b64 v10, v[%d:%d], s[98:99]" % (108 + 2 * r, 109 + 2 * r))
        k("s_mov_b32 exec_lo, s30")
        k.label(lab)
        if r < 3:
            add64(k, 98, 98, "0x1400")
    k("s_barrier")  # Z: OST reads done before the next chunk's QA/KA writes
    k.sect(None)
    k("s_add_u32 s21, s21, 1")
    k("s_cmp_eq_u32 s19, 0")
    k("s_cbranch_scc0 .Lck_chunk")
    k.label(".Lck_store")
    k("v_lshl_add_u32 v12, v4, 9, v2")
    for i in range(64):
        k("v_mul_f32_e32 v%d, %s, v%d" % (ST + i, f32hex(1.0 / SC_S), ST + i))
    for r in range(8):
        for v in range(8):
            if v % 4 == 0:
                add64(k, 96, 28, "0x%x" % ((16 * r + 2 * v) * 512))
            k("global_store_b32 v12, v%d, s[96:97] offset:%d" % (ST + 8 * r + v, (2 * (v % 4)) * 512))
    return k.text(64, CLDS, 256, 104, doc)


GEN = {
    "pf_gdn_prep": lambda: gen_gdn_prep(h16=False),
    "pf_gdn_chunk": lambda: gen_gdn_chunk(h16=False, prec="hyb"),
    "pf_gdn_prep_h": lambda: gen_gdn_prep(h16=True),
    "pf_gdn_chunk_h": lambda: gen_gdn_chunk(h16=True, prec="hyb"),
}
EXPERIMENT = {  # not built into the engine (A/B only): all products on WMMA, x3 (hi/lo) or f16 (Loom's precision)
    "pf_gdn_prep_hl": lambda: gen_gdn_prep(h16=False, tc=False),
    "pf_gdn_prep_h_hl": lambda: gen_gdn_prep(h16=True, tc=False),
    "pf_gdn_chunk_x3": lambda: gen_gdn_chunk(h16=False, prec="x3"),
    "pf_gdn_chunk_x3_h": lambda: gen_gdn_chunk(h16=True, prec="x3"),
    "pf_gdn_chunk_f16": lambda: gen_gdn_chunk(h16=False, prec="f16"),
    "pf_gdn_chunk_f16_h": lambda: gen_gdn_chunk(h16=True, prec="f16"),
}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    gen = dict(GEN, **EXPERIMENT) if "--experiment" in sys.argv else GEN
    for name, fn in gen.items():
        txt = fn().replace("Generated by gen_pf.py", "Generated by gen_pf_gdn.py")
        bad = check_vopd(txt)
        if bad:
            sys.exit("%s: VOPD parity violations: %s" % (name, bad[:3]))
        with open(os.path.join(out, name + ".s"), "w") as f:
            f.write(txt)
        n = sum(1 for l in txt.split("\n") if l.startswith("    ") and not l.strip().startswith(("//", ".")))
        print("%-20s %5d instructions" % (name, n))


if __name__ == "__main__":
    main()
