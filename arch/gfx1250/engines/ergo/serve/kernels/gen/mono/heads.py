# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""heads.py: P2 (DESIGN.md 6.4): one wave a head. Task t = 20 r + j on CU t & 255, wave t >> 8: j < 16 Q head, 16, 17 K, 18, 19 V.
Sum of the 16 partials of QPP, q / k RMSNorm, RoPE (sliding layers), Q / sqrt(128) -> QH; K, V -> page of the KV cache and KVN.
The arithmetic is that of k_cb_qkv_fused (gen_qkv_fused.py: rope(), epilogue()), step by step: old keys come from there."""

from . import regs as R
from .asm import S
from .boxes import BOX, KARG, LTAB
from .phase import Phase
from .sync import Op

QPP, QH, KVN = BOX["QPP"], BOX["QH"], BOX["KVN"]
# f32(1e6 ^ (-2 i / 128)), the table of gen_qkv_fused.py
FREQ = (
    0x3F800000,
    0x3F4E4BAD,
    0x3F263DE0,
    0x3F05F6EE,
    0x3ED7E89B,
    0x3EADFD00,
    0x3E8C3504,
    0x3E61F836,
    0x3E361888,
    0x3E12BD91,
    0x3DEC7FD7,
    0x3DBE94C7,
    0x3D99940E,
    0x3D778513,
    0x3D47763F,
    0x3D20BC1F,
    0x3D0186E3,
    0x3CD0C1A7,
    0x3CA8398C,
    0x3C879008,
    0x3C5A7BF5,
    0x3C301053,
    0x3C0DE12D,
    0x3BE4AA49,
    0x3BB8449D,
    0x3B947DAE,
    0x3B6F5211,
    0x3B40DAC6,
    0x3B1B690C,
    0x3AFA78EE,
    0x3AC9D761,
    0x3AA2A6F9,
    0x3A831270,
    0x3A533F28,
    0x3A2A3B42,
    0x3A092E06,
    0x39DD172A,
    0x39B229FD,
    0x398F9273,
    0x39676491,
    0x393A7759,
    0x39164327,
    0x38F22CE7,
    0x38C327B7,
    0x389D43A4,
    0x387D75D3,
    0x384C3FC4,
    0x382497AE,
    0x3804A2B5,
    0x37D5C443,
    0x37AC431D,
    0x378AD0F2,
    0x375FBA55,
    0x37344A0A,
    0x371148E4,
    0x36EA273C,
    0x36BCB0C0,
    0x36980E06,
    0x3675106B,
    0x36457BAE,
    0x361F23EC,
    0x36003DEC,
    0x35CEAF80,
    0x35A68E49,
)
F440, INV440, INVSQRT128 = 0x43DC0000, 0x3B14F209, 0x3DB504F3


def across(a, op, v, t):
    """v (one VGPR, every lane) = op over all 32 lanes; op 'add_f32' or 'max_num_f32'. t: free VGPR. EXEC = -1"""
    for c in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_xmask:4", "row_xmask:8"):
        a.i(f"v_{op}_dpp {v}, {v}, {v} {c} row_mask:0xf bank_mask:0xf")
    a.i(f"v_permlanex16_b32 {t}, {v}, 0, 0")
    a.i(f"v_{op}_e32 {v}, {v}, {t}")


def task(a, r, j):
    """row and head of this wave: r = t / 20, j = t % 20"""
    t = R.T[17]
    a.i(f"s_lshl_b32 {t}, {R.W}, 8")
    a.sadd(t, t, R.C)
    a.i(f"s_mul_hi_u32 {r}, {t}, 0x0ccccccd")
    a.i(f"s_mul_i32 {j}, {r}, 20")
    a.i(f"s_sub_co_u32 {j}, {t}, {j}")


class Heads(Phase):
    num, name = 2, "heads"
    needs, gives = ("QPP",), ("QH", "KVN")

    # ---- P1 calls the three steps under its waits; alone, run() does. Every step starts with its own s_wait_kmcnt
    def under_p1(self, a, sy, rf, step):
        T = R.T
        if step == 0:
            c = self.c = dict(  # noqa: C408
                r=rf.s(name="row"),
                j=rf.s(name="head"),
                glob=rf.s(name="is_glob"),
                pos=rf.s(2, name="pos, slot"),
                page=rf.s(name="page"),
                kv=rf.s(2, name="K or V"),
                ks=rf.s(2, name="Ks or Vs"),
                nw=rf.v(4, 2, "norm weights"),
                cs=rf.v(4, 2, "cos, sin"),
            )
            self.p = dict(  # noqa: C408
                args=rf.s(8, name="bt_full, bt_swa, tok_meta, max_pages_req"),
                kn=rf.s(4, name="q_norm, k_norm"),
                kvp=rf.s(8, name="K, V, Ks, Vs"),
            )
            task(a, c["r"], c["j"])
            assert (
                KARG["bt_swa"] == KARG["bt_full"] + 8
                and KARG["tok_meta"] == KARG["bt_full"] + 16
                and KARG["max_pages_req"] == KARG["bt_full"] + 24
            )
            assert LTAB["k_norm"] == LTAB["q_norm"] + 8 and [LTAB[n] - LTAB["K"] for n in ("V", "Ks", "Vs")] == [
                8,
                16,
                24,
            ]
            sy.karg(self.p["args"], "bt_full")
            sy.ltab(self.p["kn"], "q_norm")
            sy.ltab(self.p["kvp"], "K")
            a.i(f"s_load_b32 {c['glob']}, {R.LTE}, 0x{LTAB['is_glob']:x}")
            return
        c, args, kn, kvp = self.c, *self.p.values()
        if step == 1:
            f = self.f = rf.v(2, 2, "RoPE frequencies")
            a.wait0("km")
            t = T[0]
            a.i(f"s_sub_co_u32 {t}, {R.M}, 1")
            a.i(f"s_min_u32 {t}, {t}, {c['r']}")  # waves without a task read the last row's
            a.i(f"s_lshl_b32 {t}, {t}, 3")
            p = S(T[2], 2)
            a.add64(p, args.sub(4, 2), t)
            a.s_load(c["pos"], p, 0)
            a.i(f"s_cmp_lt_u32 {c['j']}, 16")
            a.i(f"s_cselect_b64 {p}, {kn.sub(0, 2)}, {kn.sub(2, 2)}")
            a.load(c["nw"], R.VL16, p, 0, "norm")
            skip = a.newlabel("h1")
            self._rope_or(a, skip)
            for i, x in enumerate(FREQ):  # lane l: pairs 2 l, 2 l + 1
                a.i(f"v_writelane_b32 {f[i & 1]}, 0x{x:08x}, {i >> 1}")
            a.label(skip)
            rf.free(kn)
            return
        a.wait0("km")
        f, pos = self.f, c["pos"]
        t, p = T[0], S(T[2], 2)
        a.i(f"s_cmp_lg_u32 {c['glob']}, 0")
        a.i(f"s_cselect_b64 {p}, {args.sub(0, 2)}, {args.sub(2, 2)}")
        a.i(f"s_mul_i32 {t}, {pos[1]}, {args[6]}")
        a.i(f"s_lshr_b32 {T[1]}, {pos[0]}, 4")
        a.sadd(t, t, T[1])
        a.i(f"s_lshl_b32 {t}, {t}, 2")
        a.add64(p, p, t)
        a.i(f"s_load_b32 {c['page']}, {p}, 0")
        a.i(f"s_cmp_lt_u32 {c['j']}, 18")
        a.i(f"s_cselect_b64 {c['kv']}, {kvp.sub(0, 2)}, {kvp.sub(2, 2)}")
        a.i(f"s_cselect_b64 {c['ks']}, {kvp.sub(4, 2)}, {kvp.sub(6, 2)}")
        skip = a.newlabel("h2")
        self._rope_or(a, skip)
        v = R.VS
        a.i(f"v_cvt_f32_u32_e32 {v[0]}, {pos[0]}")
        for k in range(2):
            a.i(f"v_mul_f32_e32 {v[1 + k]}, {v[0]}, {f[k]}")
            a.i(f"v_mul_f32_e32 {v[1 + k]}, 0.15915494, {v[1 + k]}")  # 1 / (2 pi)
            a.i(f"v_fract_f32_e32 {v[1 + k]}, {v[1 + k]}")
            a.i(f"v_cos_f32_e32 {c['cs'][2 * k]}, {v[1 + k]}")
            a.i(f"v_sin_f32_e32 {c['cs'][2 * k + 1]}, {v[1 + k]}")
        a.label(skip)
        rf.free(args, kvp, f)
        rf.hold("heads", *c.values())

    def _rope_or(self, a, skip):
        """branch to skip unless this wave turns a vector: a row < M, Q or K, sliding layer"""
        c = self.c
        for cond in (f"s_cmp_ge_u32 {c['r']}, {R.M}", f"s_cmp_ge_u32 {c['j']}, 18", f"s_cmp_lg_u32 {c['glob']}, 0"):
            a.i(cond)
            a.br("scc1", skip)

    # ----
    def run(self, a, sy, rf):
        got = rf.claim("heads")
        if got is None:
            for step in range(3):
                self.under_p1(a, sy, rf, step)
            got = rf.claim("heads")
        c = dict(zip(self.c, got))
        r, j, glob, pos, page, nw, cs = (c[k] for k in ("r", "j", "glob", "pos", "page", "nw", "cs"))
        end, value, kv, fp8, kvn, norope = (a.newlabel(x) for x in ("he", "hv", "hk", "h8", "hn", "hr"))
        src, dst = rf.s(2, name="source"), rf.s(2, name="target")
        x = rf.v(64, 2, "16 partials: lane l dims 4 l ..+3")
        t, l8 = rf.v(4, 2, "temporaries"), rf.v(name="8 l")
        bf = rf.v(2, 2, "BF16 result")
        a.i(f"s_cmp_ge_u32 {r}, {R.M}")
        a.br("scc1", end)
        o = QPP.addr(a, src, piece=j, row=r)
        a.i(f"v_lshlrev_b32_e32 {l8}, 3, {R.VLANE}")
        sy.poll([Op(x.sub(4 * h, 4), R.VL16, src, o + 512 * h) for h in range(16)], self.site(1))
        y = x.sub(0, 4)
        for h in range(1, 16):
            for i in (0, 2):
                a.i(f"v_pk_add_f32 {y.sub(i, 2)}, {y.sub(i, 2)}, {x.sub(4 * h + i, 2)}")
        a.wait0("km")
        a.i(f"s_cmp_ge_u32 {j}, 18")
        a.br("scc1", value)

        a.c("Q, K: x * rsqrt(mean x^2 + 1e-12) * norm")
        a.i(f"v_mul_f32_e32 {t[0]}, {y[0]}, {y[0]}")
        for i in range(1, 4):
            a.i(f"v_fmac_f32_e32 {t[0]}, {y[i]}, {y[i]}")
        across(a, "add_f32", t[0], t[1])
        a.i(f"v_mul_f32_e32 {t[0]}, 0x3c000000, {t[0]}")  # 1 / 128
        a.i(f"v_add_f32_e32 {t[0]}, 0x2b8cbccc, {t[0]}")  # 1e-12
        a.i(f"v_rsq_f32_e32 {t[0]}, {t[0]}")
        for i in range(4):
            a.i(f"v_mul_f32_e32 {y[i]}, {y[i]}, {t[0]}")
        for i in range(4):
            a.i(f"v_mul_f32_e32 {y[i]}, {y[i]}, {nw[i]}")
        a.i(f"s_cmp_lg_u32 {glob}, 0")
        a.br("scc1", norope)
        for k in range(2):
            p, q, co, si = y[2 * k], y[2 * k + 1], cs[2 * k], cs[2 * k + 1]
            a.i(f"v_mul_f32_e32 {t[0]}, {p}, {co}")
            a.i(f"v_mul_f32_e32 {t[1]}, {q}, {si}")
            a.i(f"v_sub_f32_e32 {t[0]}, {t[0]}, {t[1]}")
            a.i(f"v_mul_f32_e32 {t[1]}, {p}, {si}")
            a.i(f"v_fmac_f32_e32 {t[1]}, {q}, {co}")
            a.i(f"v_mov_b32_e32 {p}, {t[0]}")
            a.i(f"v_mov_b32_e32 {q}, {t[1]}")
        a.label(norope)
        a.i(f"s_cmp_ge_u32 {j}, 16")
        a.br("scc1", kv)

        a.c("Q / sqrt(128) -> QH, 8 copies")
        o = QH.addr(a, dst, row=r, head=j)
        for i in range(4):
            a.i(f"v_mul_f32_e32 {y[i]}, 0x{INVSQRT128:x}, {y[i]}")
        for i in range(2):
            a.i(f"v_cvt_pk_bf16_f32 {bf[i]}, {y[2 * i]}, {y[2 * i + 1]}")
        for k in range(8):
            a.store(l8, bf, dst, o + k * QH.stride["copy"], "DEV")
        a.br("", end)

        a.label(value)
        a.label(kv)
        a.c("K, V: index in the page plane = (page * 16 + (pos & 15)) * 2 + kv head")
        T = R.T
        nopage, bits, slot, idx, hi = a.newlabel("hp"), T[4], T[5], S(T[6], 2), T[8]
        a.i(f"s_and_b32 {slot}, {pos[0]}, 15")
        a.i(f"s_and_b32 {bits}, {j}, 1")
        a.i(f"s_lshl_b32 {idx[0]}, {page}, 4")
        a.sadd(idx[0], idx[0], slot)
        a.i(f"s_lshl1_add_u32 {idx[0]}, {idx[0]}, {bits}")
        a.smov(idx[1], 0)
        a.i(f"s_cmp_lg_u32 {glob}, 0")
        a.br("scc1", fp8)
        for i in range(2):
            a.i(f"v_cvt_pk_bf16_f32 {bf[i]}, {y[2 * i]}, {y[2 * i + 1]}")
        a.i(f"s_cmp_eq_u32 {page}, -1")
        a.br("scc1", kvn)
        a.i(f"s_lshl_b64 {idx}, {idx}, 8")
        a.i(f"s_add_co_u32 {dst[0]}, {c['kv'][0]}, {idx[0]}")
        a.i(f"s_add_co_ci_u32 {dst[1]}, {c['kv'][1]}, {idx[1]}")
        a.store(l8, bf, dst, 0, "DEV")
        a.br("", kvn)

        a.label(fp8)
        a.c("FP8: scale = amax / 440 (1 if amax is 0), codes = x * 440 / amax")
        am, sc, inv, code = t
        a.i(f"v_max_num_f32_e64 {am}, |{y[0]}|, |{y[1]}|")
        a.i(f"v_max_num_f32_e64 {sc}, |{y[2]}|, |{y[3]}|")
        a.i(f"v_max_num_f32_e32 {am}, {am}, {sc}")
        across(a, "max_num_f32", am, sc)
        a.i(f"v_mul_f32_e32 {sc}, 0x{INV440:x}, {am}")
        a.i(f"v_rcp_f32_e32 {inv}, {am}")
        a.i(f"v_mul_f32_e32 {inv}, 0x{F440:x}, {inv}")
        a.i(f"v_cmp_eq_u32_e32 vcc_lo, 0, {am}")
        a.i(f"v_cndmask_b32_e64 {sc}, {sc}, 1.0, vcc_lo")
        a.i(f"v_cndmask_b32_e64 {inv}, {inv}, 1.0, vcc_lo")
        for i in range(4):
            a.i(f"v_mul_f32_e32 {y[i]}, {y[i]}, {inv}")
        a.i(f"v_cvt_pk_fp8_f32 {code}, {y[0]}, {y[1]}")
        a.i(f"v_cvt_pk_fp8_f32 {code}, {y[2]}, {y[3]} op_sel:[0,0,1]")
        a.c("what later steps will read: code * scale -> BF16")
        for i in range(4):
            a.i(f"v_cvt_f32_fp8_e64 {y[i]}, {code} byte_sel:{i}")
        for i in range(4):
            a.i(f"v_mul_f32_e32 {y[i]}, {y[i]}, {sc}")
        for i in range(2):
            a.i(f"v_cvt_pk_bf16_f32 {bf[i]}, {y[2 * i]}, {y[2 * i + 1]}")
        a.i(f"s_cmp_eq_u32 {page}, -1")
        a.br("scc1", nopage)
        a.i(f"s_lshl_b64 {idx}, {idx}, 7")
        a.i(f"s_add_co_u32 {dst[0]}, {c['kv'][0]}, {idx[0]}")
        a.i(f"s_add_co_ci_u32 {dst[1]}, {c['kv'][1]}, {idx[1]}")
        l4 = x[4]
        a.i(f"v_lshlrev_b32_e32 {l4}, 2, {R.VLANE}")
        a.store(l4, code, dst, 0, "DEV")
        a.i(f"s_lshl1_add_u32 {hi}, {page}, {bits}")
        a.i(f"s_lshl4_add_u32 {hi}, {hi}, {slot}")
        a.i(f"s_lshl_b32 {hi}, {hi}, 2")
        a.add64(src, c["ks"], hi)
        a.exec_(3)  # two lanes, the same word: not a flag for waitcheck.py
        a.store(R.VZERO, sc, src, 0, "DEV")
        a.exec_(-1)
        a.label(nopage)

        a.label(kvn)
        o = KVN.addr(a, dst, row=r, kv=(j, 1, -16))
        a.store(l8, bf, dst, o, "DEV")
        a.label(end)
        if any(q.num == 1 for q in self.build.phases):
            sy.await_all("XINREL", self.site(2))  # P3 writes over XIN
        rf.free(src, dst, x, t, l8, bf, *c.values())
        self.hooks(a, sy, rf)

    def resets(self, a, sy, rf, point, rows, par):
        """the head this wave stored (rows is M here)"""
        r, j, l8 = rf.s(name="row"), rf.s(name="head"), rf.v(name="8 l")
        end, kv = a.newlabel("hx"), a.newlabel("hy")
        p, ff = S(R.T[0], 2), R.VS.sub(0, 2)
        task(a, r, j)
        a.i(f"s_cmp_ge_u32 {r}, {rows}")
        a.br("scc1", end)
        a.i(f"v_lshlrev_b32_e32 {l8}, 3, {R.VLANE}")
        for i in range(2):
            a.i(f"v_mov_b32_e32 {ff[i]}, -1")
        a.i(f"s_cmp_ge_u32 {j}, 16")
        a.br("scc1", kv)
        o = QH.addr(a, p, row=r, head=j)
        for k in range(8):
            a.store(l8, ff, p, o + k * QH.stride["copy"], "DEV")
        a.br("", end)
        a.label(kv)
        o = KVN.addr(a, p, row=r, kv=(j, 1, -16))
        a.store(l8, ff, p, o, "DEV")
        a.label(end)
        rf.free(r, j, l8)


PHASES = {2: Heads()}
