#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_moedn.py - gfx1151 decode MoE down-reduce for the 4-token verify batch (dec_moe_dn_q5k_b128.s,
dec_moe_dn_q6k_b128.s; LLVM AMDGPU assembly, built by build_dec.sh).

Usage: python3 -I gen_moedn.py [out_dir]   (default: next to this script; the .s files are committed)

Drop-in replacements for the translated gfx1201 k_moe_dn_q5k_b128 / k_moe_dn_q6k_b128: same 64-byte kernarg, same
launch (one wave per output row, block 32, grid 2048 x 32), same outputs bit for bit. The translated kernels walk the
unique experts one at a time with a serial chain of memory round trips per expert (3 table s_loads, the weight loads,
then per active token a topk_w s_load and the x loads, each behind a full wait), so a wave never has more than one
expert's bytes in flight. Here:
  - the unique-expert tables and topk_w are loaded once, lane i holding entry i (v_readlane picks them);
  - expert u+1's weights and the x rows of all 4 tokens are in flight while expert u is computed (two register sets);
  - the arithmetic per expert and token is the translated kernel's instruction sequence, copied verbatim below
    (BLOCKS, from arch/gfx1151/build/isa/work/qwen4/k_moe_dn_*_b128/k.gfx11.s) with only the registers renamed:
    the same weight unpack, dot4s, scale products and fmac into the token accumulator, experts in table order,
    tokens 0..3, inactive tokens skipped; the same DPP reduction; the final lane-16 term is read with v_readlane
    instead of ds_bpermute (same operand order in the add).
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_pf import LICENSE_HEADER, K, check_vopd

BLOCKS = {
    "q5k": {
        "setup": """
s_mov_b32 s40, s6
s_mov_b32 s41, s7
s_mov_b32 s17, 0x160
s_mul_i32 s39, s2, s17
s_mov_b32 s50, 0x3f3f3f3f
s_mov_b32 s51, 0xf0f0f0f
s_mov_b32 s52, 0x30303030
s_mov_b32 s53, 0xbe800000
s_mov_b32 s54, 0x1010101
v_mov_b32_e32 v32, 0
v_mov_b32_e32 v33, 0
v_mov_b32_e32 v34, 0
v_mov_b32_e32 v35, 0
v_lshrrev_b32_e32 v40, 4, v0
v_and_b32_e32 v41, 15, v0
v_lshrrev_b32_e32 v8, 2, v41
v_and_b32_e32 v42, 3, v41
s_mov_b32 s14, 0xb0
v_mul_lo_u32 v1, v40, s14
v_lshlrev_b32_e32 v43, 3, v41
v_add_nc_u32_e32 v2, 48, v43
v_add_nc_u32_e32 v2, v1, v2
v_lshlrev_b32_e32 v43, 3, v42
v_add_nc_u32_e32 v3, 16, v43
v_add_nc_u32_e32 v3, v1, v3
s_mov_b32 s14, 0x140
v_mul_lo_u32 v4, v40, s14
s_mov_b32 s14, 0x50
v_mul_lo_u32 v43, v8, s14
v_add_nc_u32_e32 v4, v4, v43
v_lshlrev_b32_e32 v43, 3, v42
v_add_nc_u32_e32 v5, 8, v43
v_add_nc_u32_e32 v5, v4, v5
v_and_b32_e32 v6, 1, v8
v_lshlrev_b32_e32 v6, 4, v6
v_add_nc_u32_e32 v7, 8, v6
v_lshlrev_b32_e32 v9, 1, v8
v_add_nc_u32_e32 v10, 1, v9
""",
        "wloads": """
global_load_b128 v[11:14], v1, s[6:7]
global_load_b64 v[20:21], v2, s[6:7]
global_load_b64 v[22:23], v3, s[6:7]
""",
        "unpack": """
v_cvt_f32_f16_e32 v40, v11.l
v_lshrrev_b32_e32 v11, 16, v11
v_cvt_f32_f16_e32 v41, v11.l
v_and_b32_e32 v42, s50, v12
v_and_b32_e32 v43, s51, v14
v_lshrrev_b32_e32 v11, 2, v12
v_and_b32_e32 v11, s52, v11
v_or_b32_e32 v43, v43, v11
v_cmp_le_u32_e32 vcc_lo, 2, v8
v_cndmask_b32_e32 v11, v42, v43, vcc_lo
v_and_b32_e32 v42, s50, v13
v_lshrrev_b32_e32 v43, 4, v14
v_and_b32_e32 v43, s51, v43
v_lshrrev_b32_e32 v12, 2, v13
v_and_b32_e32 v12, s52, v12
v_or_b32_e32 v43, v43, v12
v_cndmask_b32_e32 v14, v42, v43, vcc_lo
v_bfe_u32 v16, v11, v6, 8
v_bfe_u32 v17, v14, v6, 8
v_bfe_u32 v18, v11, v7, 8
v_bfe_u32 v19, v14, v7, 8
v_cvt_f32_u32_e32 v16, v16
v_cvt_f32_u32_e32 v17, v17
v_cvt_f32_u32_e32 v18, v18
v_cvt_f32_u32_e32 v19, v19
v_mul_f32_e32 v16, v40, v16
v_mul_f32_e32 v17, v41, v17
v_mul_f32_e32 v18, v40, v18
v_mul_f32_e32 v19, v41, v19
v_and_b32_e32 v24, s51, v20
v_lshrrev_b32_e32 v40, v9, v22
v_and_b32_e32 v40, s54, v40
v_lshlrev_b32_e32 v40, 4, v40
v_or_b32_e32 v24, v24, v40
v_lshrrev_b32_e32 v26, 4, v20
v_and_b32_e32 v26, s51, v26
v_lshrrev_b32_e32 v40, v10, v22
v_and_b32_e32 v40, s54, v40
v_lshlrev_b32_e32 v40, 4, v40
v_or_b32_e32 v26, v26, v40
v_and_b32_e32 v25, s51, v21
v_lshrrev_b32_e32 v40, v9, v23
v_and_b32_e32 v40, s54, v40
v_lshlrev_b32_e32 v40, 4, v40
v_or_b32_e32 v25, v25, v40
v_lshrrev_b32_e32 v27, 4, v21
v_and_b32_e32 v27, s51, v27
v_lshrrev_b32_e32 v40, v10, v23
v_and_b32_e32 v40, s54, v40
v_lshlrev_b32_e32 v40, 4, v40
v_or_b32_e32 v27, v27, v40
""",
        "xloads": """
global_load_b64 v[28:29], v4, s[48:49]
global_load_b64 v[36:37], v5, s[48:49]
global_load_b64 v[30:31], v4, s[48:49] offset:40
global_load_b64 v[38:39], v5, s[48:49] offset:40
""",
        "tok": """
v_dot4_i32_iu8 v40, v36, v24, 0 neg_lo:[1,1,0]
v_dot4_i32_iu8 v40, v37, v25, v40 neg_lo:[1,1,0]
v_cvt_f32_i32_e32 v40, v40
v_mul_f32_e32 v41, v16, v28
v_mul_f32_e32 v42, v41, v40
v_mul_f32_e32 v41, v17, v29
v_fmac_f32_e32 v42, s53, v41
v_dot4_i32_iu8 v40, v38, v26, 0 neg_lo:[1,1,0]
v_dot4_i32_iu8 v40, v39, v27, v40 neg_lo:[1,1,0]
v_cvt_f32_i32_e32 v40, v40
v_mul_f32_e32 v41, v18, v30
v_fmac_f32_e32 v42, v41, v40
v_mul_f32_e32 v41, v19, v31
v_fmac_f32_e32 v42, s53, v41
v_fmac_f32_e32 v32, s47, v42
""",
        "red": """
v_add_f32_dpp v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v33, v33, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v33, v33, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v33, v33, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v34, v34, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v34, v34, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v35, v35, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v35, v35, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v35, v35, v35 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
""",
    },
    "q6k": {
        "setup": """
s_mov_b32 s40, s6
s_mov_b32 s41, s7
s_mov_b32 s17, 0x1a4
s_mul_i32 s39, s2, s17
s_mov_b32 s50, 0xf0f0f0f
s_mov_b32 s51, 0x3030303
s_mov_b32 s52, 0x20202020
s_mov_b32 s53, 0x1f1f1f1f
v_mov_b32_e32 v32, 0
v_mov_b32_e32 v33, 0
v_mov_b32_e32 v34, 0
v_mov_b32_e32 v35, 0
v_lshrrev_b32_e32 v24, 4, v0
v_and_b32_e32 v25, 15, v0
v_lshrrev_b32_e32 v26, 3, v25
v_lshrrev_b32_e32 v27, 1, v25
v_and_b32_e32 v27, 3, v27
v_and_b32_e32 v28, 1, v25
s_mov_b32 s14, 0xd2
v_mul_lo_u32 v29, v24, s14
s_mov_b32 s14, 0xd0
v_add_nc_u32_e32 v4, s14, v29
s_mov_b32 s14, 0xc0
v_add_nc_u32_e32 v3, s14, v29
v_add_nc_u32_e32 v3, v3, v25
v_lshlrev_b32_e32 v30, 5, v26
v_lshlrev_b32_e32 v31, 4, v28
s_mov_b32 s14, 0x80
v_add_nc_u32_e32 v2, s14, v29
v_add_nc_u32_e32 v2, v2, v30
v_add_nc_u32_e32 v2, v2, v31
v_lshlrev_b32_e32 v1, 6, v26
v_and_b32_e32 v30, 1, v27
v_lshlrev_b32_e32 v30, 5, v30
v_add_nc_u32_e32 v1, v29, v1
v_add_nc_u32_e32 v1, v1, v30
v_add_nc_u32_e32 v1, v1, v31
v_lshrrev_b32_e32 v6, 1, v27
v_lshlrev_b32_e32 v6, 2, v6
v_lshlrev_b32_e32 v7, 1, v27
s_mov_b32 s14, 0x140
v_mul_lo_u32 v5, v24, s14
v_lshlrev_b32_e32 v30, 2, v26
v_add_nc_u32_e32 v30, v30, v27
v_mul_lo_u32 v30, v30, 40
v_add_nc_u32_e32 v5, v5, v30
v_add_nc_u32_e32 v8, 8, v31
v_add_nc_u32_e32 v8, v5, v8
""",
        "wloads": """
global_load_b128 v[12:15], v1, s[6:7]
global_load_b128 v[16:19], v2, s[6:7]
global_load_i8 v9, v3, s[6:7]
global_load_u16 v10, v4, s[6:7]
""",
        "unpack": """
v_cvt_f32_f16_e32 v10, v10.l
v_cvt_f32_i32_e32 v9, v9
v_mul_f32_e32 v9, v10, v9
v_lshrrev_b32_e32 v12, v6, v12
v_and_b32_e32 v12, s50, v12
v_lshrrev_b32_e32 v24, v7, v16
v_and_b32_e32 v24, s51, v24
v_lshlrev_b32_e32 v24, 4, v24
v_or_b32_e32 v12, v12, v24
v_xor_b32_e32 v24, s52, v12
v_and_b32_e32 v24, s52, v24
v_lshlrev_b32_e32 v25, 1, v24
v_or_b32_e32 v25, v24, v25
v_lshlrev_b32_e32 v24, 2, v24
v_or_b32_e32 v24, v25, v24
v_and_b32_e32 v12, s53, v12
v_or_b32_e32 v12, v12, v24
v_lshrrev_b32_e32 v13, v6, v13
v_and_b32_e32 v13, s50, v13
v_lshrrev_b32_e32 v24, v7, v17
v_and_b32_e32 v24, s51, v24
v_lshlrev_b32_e32 v24, 4, v24
v_or_b32_e32 v13, v13, v24
v_xor_b32_e32 v24, s52, v13
v_and_b32_e32 v24, s52, v24
v_lshlrev_b32_e32 v25, 1, v24
v_or_b32_e32 v25, v24, v25
v_lshlrev_b32_e32 v24, 2, v24
v_or_b32_e32 v24, v25, v24
v_and_b32_e32 v13, s53, v13
v_or_b32_e32 v13, v13, v24
v_lshrrev_b32_e32 v14, v6, v14
v_and_b32_e32 v14, s50, v14
v_lshrrev_b32_e32 v24, v7, v18
v_and_b32_e32 v24, s51, v24
v_lshlrev_b32_e32 v24, 4, v24
v_or_b32_e32 v14, v14, v24
v_xor_b32_e32 v24, s52, v14
v_and_b32_e32 v24, s52, v24
v_lshlrev_b32_e32 v25, 1, v24
v_or_b32_e32 v25, v24, v25
v_lshlrev_b32_e32 v24, 2, v24
v_or_b32_e32 v24, v25, v24
v_and_b32_e32 v14, s53, v14
v_or_b32_e32 v14, v14, v24
v_lshrrev_b32_e32 v15, v6, v15
v_and_b32_e32 v15, s50, v15
v_lshrrev_b32_e32 v24, v7, v19
v_and_b32_e32 v24, s51, v24
v_lshlrev_b32_e32 v24, 4, v24
v_or_b32_e32 v15, v15, v24
v_xor_b32_e32 v24, s52, v15
v_and_b32_e32 v24, s52, v24
v_lshlrev_b32_e32 v25, 1, v24
v_or_b32_e32 v25, v24, v25
v_lshlrev_b32_e32 v24, 2, v24
v_or_b32_e32 v24, v25, v24
v_and_b32_e32 v15, s53, v15
v_or_b32_e32 v15, v15, v24
""",
        "xloads": """
global_load_b32 v10, v5, s[48:49]
global_load_b128 v[20:23], v8, s[48:49]
""",
        "tok": """
v_dot4_i32_iu8 v24, v12, v20, 0 neg_lo:[1,1,0]
v_dot4_i32_iu8 v24, v13, v21, v24 neg_lo:[1,1,0]
v_dot4_i32_iu8 v24, v14, v22, v24 neg_lo:[1,1,0]
v_dot4_i32_iu8 v24, v15, v23, v24 neg_lo:[1,1,0]
v_cvt_f32_i32_e32 v24, v24
v_mul_f32_e32 v25, v9, v10
v_mul_f32_e32 v25, s47, v25
v_fmac_f32_e32 v32, v25, v24
""",
        "red": """
v_add_f32_dpp v32, v32, v32 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v32, v32, v32 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v32, v32, v32 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v32, v32, v32 row_xmask:8 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v33, v33, v33 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v33, v33, v33 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v33, v33, v33 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v33, v33, v33 row_xmask:8 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v34, v34, v34 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v34, v34, v34 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v34, v34, v34 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v34, v34, v34 row_xmask:8 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v35, v35, v35 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v35, v35, v35 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
v_add_f32_dpp v35, v35, v35 row_xmask:4 row_mask:0xf bank_mask:0xf
v_add_f32_dpp v35, v35, v35 row_xmask:8 row_mask:0xf bank_mask:0xf
""",
    },
}


# per type: weight registers renamed in unpack / in the token block, x registers of one token, loads per expert
TYPES = {
    "q5k": dict(w_unpack=[11, 12, 13, 14, 20, 21, 22, 23], w_tok=[], x=[28, 29, 30, 31, 36, 37, 38, 39]),  # noqa: C408
    "q6k": dict(w_unpack=[9, 10, 12, 13, 14, 15, 16, 17, 18, 19], w_tok=[9, 12, 13, 14, 15], x=[10, 20, 21, 22, 23]),  # noqa: C408
}
TAB = (44, 45, 46, 47)  # uniq_ids, uniq_mask, uniq_slots, topk_w (lane i = entry i)
BUF0 = 48


def ren(line, m):
    def one(r):
        return "v%d" % m.get(int(r.group(1)), int(r.group(1)))

    def rng(r):
        a, b = int(r.group(1)), int(r.group(2))
        na, nb = m.get(a, a), m.get(b, b)
        assert nb - na == b - a and all(m.get(a + i, a + i) == na + i for i in range(b - a + 1)), line
        return "v[%d:%d]" % (na, nb)

    line = re.sub(r"v\[(\d+):(\d+)\]", rng, line)
    return re.sub(r"\bv(\d+)\b", one, line)


def gen(t):
    T, B = TYPES[t], BLOCKS[t]
    name = "dec_moe_dn_%s_b128" % t
    k = K("k_" + name)
    nw, nx = len(T["w_unpack"]), len(T["x"])
    per = nw + 4 * nx
    bufs = [BUF0, BUF0 + per]
    assert bufs[1] + per <= 128

    def wmap(b):
        return {r: bufs[b] + i for i, r in enumerate(T["w_unpack"])}

    def xmap(b, tok):
        return {r: bufs[b] + nw + nx * tok + i for i, r in enumerate(T["x"])}

    nload_w = len(B["wloads"].split("\n")) - 2
    nload_x = len(B["xloads"].split("\n")) - 2
    nload = nload_w + 4 * nload_x
    lines = lambda s: [l for l in s.split("\n") if l]

    k("s_load_b256 s[4:11], s[0:1], 0x0")  # out, W, x, topk_w
    k("s_load_b256 s[28:35], s[0:1], 0x20")  # uniq_ids, uniq_mask, uniq_slots, exp_stride
    k("v_lshlrev_b32_e32 v%d, 2, v0" % TAB[0])
    k("s_waitcnt lgkmcnt(0)")
    k("global_load_b32 v%d, v%d, s[30:31]" % (TAB[1], TAB[0]))  # uniq_mask[lane]
    k("global_load_b32 v%d, v%d, s[32:33]" % (TAB[2], TAB[0]))  # uniq_slots[lane]
    k("global_load_b32 v%d, v%d, s[10:11]" % (TAB[3], TAB[0]))  # topk_w[lane] = topk_w[tok][slot], lane = 8 tok + slot
    k("global_load_b32 v%d, v%d, s[28:29]" % (TAB[0], TAB[0]))  # uniq_ids[lane]
    for l in lines(B["setup"]):
        k(l)
    k("s_waitcnt vmcnt(0)")
    # U = index of the first -1 id (32 if none): the translated loop stops there
    k("v_cmp_eq_u32_e64 s20, -1, v%d" % TAB[0])
    k("s_ff1_i32_b32 s22, s20")
    k("s_cmp_lt_i32 s22, 0")
    k("s_cselect_b32 s22, 32, s22")
    k("s_cmp_eq_u32 s22, 0")
    k("s_cbranch_scc1 .Lred")

    def issue(su, b):
        """loads of expert s<su> (SGPR index) into register set b"""
        k("v_readlane_b32 s23, v%d, s%d" % (TAB[0], su))  # e
        k("v_readlane_b32 s24, v%d, s%d" % (TAB[2], su))  # slots
        k("s_mul_i32 s14, s23, s34")
        k("s_add_u32 s6, s40, s14")
        k("s_addc_u32 s7, s41, 0")
        k("s_add_u32 s6, s6, s39")
        k("s_addc_u32 s7, s7, 0")
        for l in lines(B["wloads"]):
            k(ren(l, wmap(b)))
        for tok in range(4):
            k("s_bfe_u32 s25, s24, 0x%x" % ((3 << 16) | (4 * tok)))  # slot_t
            k("s_mulk_i32 s25, 0x280")
            if tok:
                k("s_addk_i32 s25, 0x%x" % (5120 * tok))
            sp = 56 + 2 * tok
            k("s_add_u32 s%d, s8, s25" % sp)
            k("s_addc_u32 s%d, s9, 0" % (sp + 1))
            for l in lines(B["xloads"]):
                k(ren(l, xmap(b, tok)).replace("s[48:49]", "s[%d:%d]" % (sp, sp + 1)))

    def compute(b):
        k("v_readlane_b32 s36, v%d, s38" % TAB[1])  # mask
        k("v_readlane_b32 s37, v%d, s38" % TAB[2])  # slots
        for l in lines(B["unpack"]):
            k(ren(l, wmap(b)))
        wt = {r: wmap(b)[r] for r in T["w_tok"]}
        for tok in range(4):
            skip = k.lab("skip")
            k("s_bitcmp0_b32 s36, %d" % tok)
            k("s_cbranch_scc1 %s" % skip)
            k("s_bfe_u32 s46, s37, 0x%x" % ((3 << 16) | (4 * tok)))
            if tok:
                k("s_add_u32 s46, s46, %d" % (8 * tok))
            k("v_readlane_b32 s47, v%d, s46" % TAB[3])  # topk_w[tok][slot]
            m = dict(wt)
            m.update(xmap(b, tok))
            for l in lines(B["tok"]):
                l = ren(l, m)
                if tok:
                    l = re.sub(r"^(v_fmac_f32_e32) v32,", r"\1 v%d," % (32 + tok), l)
                k(l)
            k.label(skip)

    k("s_mov_b32 s38, 0")
    issue(38, 0)
    k.label(".Lloop")
    for b in (0, 1):
        last = k.lab("last")
        go = k.lab("go")
        k("s_add_u32 s15, s38, 1")
        k("s_cmp_lt_u32 s15, s22")
        k("s_cbranch_scc0 %s" % last)
        issue(15, 1 - b)
        k("s_waitcnt vmcnt(%d)" % nload)
        k("s_branch %s" % go)
        k.label(last)
        k("s_waitcnt vmcnt(0)")
        k.label(go)
        compute(b)
        k("s_add_u32 s38, s38, 1")
        k("s_cmp_lt_u32 s38, s22")
        k("s_cbranch_scc0 .Lred")
    k("s_branch .Lloop")
    k.label(".Lred")
    for l in lines(B["red"]):
        k(l)
    for i in range(4):
        k("v_readlane_b32 s%d, v%d, 16" % (60 + i, 32 + i))
        k("v_add_f32_e64 v%d, v%d, s%d" % (32 + i, 32 + i, 60 + i))
    k("v_cmp_eq_u32_e32 vcc_lo, 0, v0")
    k("s_and_saveexec_b32 s14, vcc_lo")
    k("s_lshl_b32 s18, s2, 2")
    k("s_add_u32 s4, s4, s18")
    k("s_addc_u32 s5, s5, 0")
    k("v_mov_b32_e32 v40, 0")
    for i in range(4):
        if i:
            k("v_mov_b32_e32 v40, 0x%x" % (8192 * i))
        k("global_store_b32 v40, v%d, s[4:5]" % (32 + i))
    return k


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    for t in TYPES:
        k = gen(t)
        txt = k.text(64, 0, 128, 72, __doc__.split("Usage")[0].strip())
        txt = txt.replace("Generated by gen_pf.py", "Generated by gen_moedn.py")
        bad = check_vopd(txt)
        if bad:
            sys.exit("VOPD parity violations: %s" % bad[:3])
        with open(os.path.join(out, "dec_moe_dn_%s_b128.s" % t), "w") as f:
            f.write(LICENSE_HEADER + txt)
        print("dec_moe_dn_%s_b128 %d lines" % (t, len(k.lines)))


if __name__ == "__main__":
    main()
