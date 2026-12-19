#!/usr/bin/env python3
"""gen_q8_b4_k256.py - emit gemv_q8_b4_k256.s: the gfx1151 hc_up of the 4-token verify pass with k_scale_silu
and k_hc_pre_mix folded in (engine option -DHC_UP_MIX).

Plasm runs this step of the hc mix as three dispatches: k_scale_silu (x = Q8_1(silu(0.25 * lo)), 4 tokens x 256),
k_gemv_q8_b4_k256 (gate = up_w [8192][256] Q8_0 x x) and k_hc_pre_mix (cur[i] = 0.25 * sum_c xn[c*2048 + i] *
sigmoid(gate[c*2048 + i]), and Q8_1(cur)). This kernel does all three in one dispatch. Workgroup j (8 waves)
owns the elements i = 32j .. 32j+31 of cur: it computes the 4 x 32 gate rows c*2048 + i they need (wave w: stream
c = w >> 1, 16 rows), keeps them in LDS, and waves 0..3 then mix token w. Every part is bit for bit the kernel it
replaces:
  - prologue (per token, wave w = Q8_1 block w, lane = element), as k_scale_silu / dec_scale_silu.s:
    s = (0.25 x) * rcp(1 + exp2((0.25 x) * -log2 e)); amax over the block; d = amax * (1/127);
    inv = 127 * rcp(amax) (0 when amax = 0); q = clamp(rndne(s * inv), -127, 127); sum q exactly; s_x = d * sum;
  - GEMV (4 rows per group, 8 lanes per row = Q8_0 block), as k_gemv_q8_b4_k256:
    p_b = (f32(d_w) * d_x) * f32(sum of 8 v_dot4_i32_iu8), row sum ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7));
  - mix, as k_hc_pre_mix / dec_hc_pre_mix.s: sigmoid g = rcp(1 + exp2(g * -log2 e)), acc = 0, fmac over
    c = 0..3 in order, times 0.25; then Q8_1 of the 32 elements as above.
The weight and xn loads are issued before the prologue, so the silu work runs while they are in flight. The gate
is not written to memory (nothing else reads it).

Kernarg (72 B): +0x00 (unused, Plasm's y), +0x08 W (Q8_0 [8192][256]), +0x10 lo (f32), +0x18 M (= 8192),
+0x1C K (= 256), +0x20 y_stride (unused), +0x24 lo_stride (bytes between tokens), +0x28 n_tok (= 4),
+0x30 xn f32 [4][4][2048], +0x38 cur f32 [4][2048], +0x40 cur_q8 Q8_1 [4][64].
Launch: block_x = 256, grid_x = 64 * 256 (one workgroup per 32 elements of cur).
Usage: gen_q8_b4_k256.py > gemv_q8_b4_k256.s   (build_gemv.sh does this)
"""

NAME = "k_gemv_q8_b4_k256"
LDS = 4 * 320 + 2048          # x: Q8_1 [4 tokens][8 blocks] x 40 B, then the gate
G = 4                         # groups of 4 rows per wave (16 rows: one wave = 16 elements of one stream)
GB = 1280                     # LDS gate [4 tokens][4 streams][32 elements] f32 after x
XV = 10                       # x token t: d at v[XV+9t], q at v[XV+9t+1 .. +8]
WV = XV + 36                  # group g weights: d v[WV+9g], q v[WV+9g+1 .. +8]
PV = WV + 9 * G               # p[g][t] at v[PV + 4g + t]
LO = PV + 4 * G               # lo[t] at v[LO + t]
XN = LO + 4                   # xn[c] of the mix phase
GT = XN + 4                   # gate[c] of the mix phase
T0 = GT + 4                   # temporaries (6)
NVGPR = T0 + 6


def body():
    o = []
    e = o.append
    e("    s_load_b256     s[4:11], s[0:1], 0x0        // s[4:5] gate y, s[6:7] W, s[8:9] lo, s10 M")
    e("    s_load_b64      s[24:25], s[0:1], 0x20      // s24 y_stride, s25 lo_stride")
    e("    s_load_b128     s[12:15], s[0:1], 0x30      // s[12:13] xn, s[14:15] cur")
    e("    s_load_b64      s[16:17], s[0:1], 0x40      // s[16:17] cur_q8")
    e("    v_and_b32       v0, 0xff, v0                // tid")
    e("    v_and_b32       v3, 31, v0                  // lane")
    e("    v_lshrrev_b32   v4, 5, v0                   // wave")
    e("    v_lshrrev_b32   v5, 3, v3                   // row in group (0..3)")
    e("    v_and_b32       v6, 7, v3                   // Q8_0 block (0..7)")
    e("    s_mov_b32       s38, 0x76543210")
    e("    s_mov_b32       s39, 0xfedcba98")
    e("    v_readfirstlane_b32 s3, v4                  // wave")
    e("    v_lshlrev_b32   v2, 2, v0                   // lo: tid*4")
    e("    s_waitcnt       lgkmcnt(0)")
    for t in range(4):
        e(f"    global_load_b32 v{LO + t}, v2, s[8:9]")
        if t < 3:
            e("    s_add_u32       s8, s8, s25")
            e("    s_addc_u32      s9, s9, 0")
    # xn of token (wave & 3), element 32j + lane, streams c = 0..3
    e("    s_and_b32       s18, s3, 3                  // token of the mix phase")
    e("    s_lshl_b32      s19, s18, 15")
    e("    s_add_u32       s12, s12, s19")
    e("    s_addc_u32      s13, s13, 0                 // xn[t]")
    e("    s_lshl_b32      s19, s2, 7                  // 32j * 4")
    e("    v_lshl_add_u32  v1, v3, 2, s19")
    for c in range(4):
        e(f"    global_load_b32 v{XN + c}, v1, s[12:13]")
        if c < 3:
            e("    v_add_nc_u32    v1, 0x2000, v1")
    # weights: wave w -> stream c = w >> 1, rows c*2048 + 32j + (w & 1)*16 + 4g + (lane >> 3)
    e("    s_lshr_b32      s20, s3, 1")
    e("    s_lshl_b32      s20, s20, 11                // c*2048")
    e("    s_lshl_b32      s21, s2, 5")
    e("    s_add_u32       s20, s20, s21")
    e("    s_and_b32       s21, s3, 1")
    e("    s_lshl_b32      s21, s21, 4")
    e("    s_add_u32       s20, s20, s21               // first row of the wave")
    e("    v_add_nc_u32    v7, s20, v5                 // row of group 0")
    e("    v_mul_lo_u32    v1, v7, 0x110")
    e("    v_mad_u32_u24   v1, v6, 34, v1")
    for g in range(G):
        w = WV + 9 * g
        e(f"    global_load_u16 v{w}, v1, s[6:7] offset:{g * 1088}")
        e(f"    global_load_b128 v[{w + 1}:{w + 4}], v1, s[6:7] offset:{g * 1088 + 2}")
        e(f"    global_load_b128 v[{w + 5}:{w + 8}], v1, s[6:7] offset:{g * 1088 + 18}")
    nw = 3 * G
    # prologue: x = Q8_1(silu(0.25 lo)) into LDS (as before)
    e("    v_mul_u32_u24   v1, 40, v4                  // block w in LDS")
    e("    v_add_nc_u32    v2, 8, v1")
    e("    v_add_nc_u32    v2, v3, v2")
    for t in range(4):
        e(f"    s_waitcnt       vmcnt({3 - t + 4 + nw})")
        silu(e, t)
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_barrier")
    e("    v_mul_u32_u24   v1, 40, v6")
    for t in range(4):
        x = XV + 9 * t
        e(f"    ds_load_b32     v{x}, v1 offset:{320 * t}")
        for k in range(4):
            e(f"    ds_load_b64     v[{x + 1 + 2*k}:{x + 2 + 2*k}], v1 offset:{320 * t + 8 + 8 * k}")
    e("    s_waitcnt       vmcnt(0) lgkmcnt(0)")
    for g in range(G):
        w = WV + 9 * g
        e(f"    v_cvt_f32_f16_e32 v{w}, v{w}.l")
        for t in range(4):
            x = XV + 9 * t
            for k in range(8):
                src = "0" if k == 0 else "v1"
                e(f"    v_dot4_i32_iu8  v1, v{w + 1 + k}, v{x + 1 + k}, {src} neg_lo:[1,1,0]")
            e("    v_cvt_f32_i32_e32 v1, v1")
            e(f"    v_mul_f32_e32   v2, v{w}, v{x}")
            e(f"    v_mul_f32_e32   v{PV + 4*g + t}, v2, v1")
    for ctl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_xmask:4"):
        for i in range(4 * G):
            e(f"    v_add_f32_dpp   v{PV + i}, v{PV + i}, v{PV + i} {ctl} row_mask:0xf bank_mask:0xf")
    # gate -> ACT_HC_GATE (as Plasm's hc_up) and LDS gate[t][c][e], e = (w & 1)*16 + 4g + (lane >> 3)
    e("    v_cmp_eq_u32_e32 vcc_lo, 0, v6")
    e("    s_and_saveexec_b32 s30, vcc_lo")
    e("    s_lshr_b32      s21, s3, 1                  // c")
    e("    s_lshl_b32      s21, s21, 7                 // c*32*4")
    e("    s_and_b32       s22, s3, 1")
    e("    s_lshl_b32      s22, s22, 6                 // (w & 1)*16*4")
    e("    s_add_u32       s21, s21, s22")
    e(f"    s_add_u32       s21, s21, {GB}")
    e("    v_lshl_add_u32  v2, v5, 2, s21              // LDS gate[0][c][e of group 0]")
    for g in range(G):
        for t in range(4):
            e(f"    ds_store_b32    v2, v{PV + 4*g + t} offset:{t * 512 + g * 16}")
    e("    s_mov_b32       exec_lo, s30")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_barrier")
    # mix: waves 0..3 = token t, lane = element 32j + lane, as k_hc_pre_mix / dec_hc_pre_mix.s
    e("    s_cmp_ge_u32    s3, 4")
    e("    s_cbranch_scc1  .Lend")
    e("    v_lshlrev_b32   v2, 2, v3")
    e(f"    v_lshl_add_u32  v2, v4, 9, v2               // LDS gate[t][0][lane] - {GB}")
    for c in range(4):
        e(f"    ds_load_b32     v{GT + c}, v2 offset:{GB + c * 128}")
    e("    s_waitcnt       lgkmcnt(0)")
    for c in range(4):
        gr = GT + c
        e(f"    v_mul_f32_e32   v{gr}, 0xbfb8aa3b, v{gr}")
        e(f"    v_exp_f32_e32   v{gr}, v{gr}")
        e(f"    v_add_f32_e32   v{gr}, 1.0, v{gr}")
        e(f"    v_rcp_f32_e32   v{gr}, v{gr}")
    e("    v_mov_b32       v2, 0")
    for c in range(4):
        e(f"    v_fmac_f32_e32  v2, v{XN + c}, v{GT + c}")
    e("    v_mul_f32_e32   v2, 0x3e800000, v2")
    e("    s_lshl_b32      s19, s18, 13")
    e("    s_add_u32       s14, s14, s19")
    e("    s_addc_u32      s15, s15, 0")
    e("    s_lshl_b32      s19, s2, 7")
    e("    v_lshl_add_u32  v1, v3, 2, s19")
    e("    global_store_b32 v1, v2, s[14:15]             // cur[t][32j + lane]")
    e("    s_mul_i32       s19, s18, 0xa00")
    e("    s_mul_i32       s20, s2, 40")
    e("    s_add_u32       s19, s19, s20")
    e("    s_add_u32       s16, s16, s19")
    e("    s_addc_u32      s17, s17, 0                 // cur_q8[t] block j")
    q8(e, "v2")
    e(".Lend:")
    e("    s_endpgm")
    return o


def silu(e, t):
    lo = LO + t
    e(f"    v_mul_f32_e32   v{lo}, 0x3e800000, v{lo}")
    e(f"    v_mul_f32_e32   v{T0}, 0xbfb8aa3b, v{lo}")
    e(f"    v_exp_f32_e32   v{T0}, v{T0}")
    e(f"    v_add_f32_e32   v{T0}, 1.0, v{T0}")
    e(f"    v_rcp_f32_e32   v{T0}, v{T0}")
    e(f"    v_mul_f32_e32   v{lo}, v{lo}, v{T0}")
    e(f"    v_and_b32_e32   v{T0}, 0x7fffffff, v{lo}")
    e(f"    v_permlanex16_b32 v{T0 + 1}, v{T0}, s38, s39")
    e(f"    v_max_f32_e32   v{T0}, v{T0}, v{T0 + 1}")
    for ctl in ("row_xmask:8", "row_xmask:4", "quad_perm:[2,3,0,1]", "quad_perm:[1,0,3,2]"):
        e(f"    v_max_f32_dpp   v{T0}, v{T0}, v{T0} {ctl} row_mask:0xf bank_mask:0xf")
    e(f"    v_mul_f32_e32   v{T0 + 2}, 0x3c010204, v{T0}")
    e(f"    v_rcp_f32_e32   v{T0 + 1}, v{T0}")
    e(f"    v_mul_f32_e32   v{T0 + 1}, 0x42fe0000, v{T0 + 1}")
    e(f"    v_cmp_lt_f32_e32 vcc_lo, 0, v{T0}")
    e(f"    v_cndmask_b32_e32 v{T0 + 1}, 0, v{T0 + 1}, vcc_lo")
    e(f"    v_mul_f32_e32   v{lo}, v{lo}, v{T0 + 1}")
    e(f"    v_rndne_f32_e32 v{lo}, v{lo}")
    e(f"    v_min_f32_e32   v{lo}, 0x42fe0000, v{lo}")
    e(f"    v_max_f32_e32   v{lo}, 0xc2fe0000, v{lo}")
    e(f"    v_cvt_i32_f32_e32 v{T0 + 1}, v{lo}")
    e(f"    ds_store_b8     v2, v{T0 + 1} offset:{320 * t}")
    e(f"    v_permlanex16_b32 v{T0 + 1}, v{lo}, s38, s39")
    e(f"    v_add_f32_e32   v{lo}, v{lo}, v{T0 + 1}")
    for ctl in ("row_xmask:8", "row_xmask:4", "quad_perm:[2,3,0,1]", "quad_perm:[1,0,3,2]"):
        e(f"    v_add_f32_dpp   v{lo}, v{lo}, v{lo} {ctl} row_mask:0xf bank_mask:0xf")
    e(f"    v_mul_f32_e32   v{T0 + 3}, v{T0 + 2}, v{lo}")
    e("    v_cmp_eq_u32_e32 vcc_lo, 0, v3")
    e("    s_and_saveexec_b32 s30, vcc_lo")
    e(f"    ds_store_b64    v1, v[{T0 + 2}:{T0 + 3}] offset:{320 * t}")
    e("    s_mov_b32       exec_lo, s30")


def q8(e, v):
    # Q8_1 of the 32 lanes' values (one block) to s[16:17], as dec_hc_pre_mix.s
    e(f"    v_and_b32_e32   v{T0}, 0x7fffffff, {v}")
    e(f"    v_permlanex16_b32 v{T0 + 1}, v{T0}, s38, s39")
    e(f"    v_max_f32_e32   v{T0}, v{T0}, v{T0 + 1}")
    for ctl in ("row_xmask:8", "row_xmask:4", "quad_perm:[2,3,0,1]", "quad_perm:[1,0,3,2]"):
        e(f"    v_max_f32_dpp   v{T0}, v{T0}, v{T0} {ctl} row_mask:0xf bank_mask:0xf")
    e(f"    v_mul_f32_e32   v{T0 + 2}, 0x3c010204, v{T0}")
    e(f"    v_rcp_f32_e32   v{T0 + 1}, v{T0}")
    e(f"    v_mul_f32_e32   v{T0 + 1}, 0x42fe0000, v{T0 + 1}")
    e(f"    v_cmp_lt_f32_e32 vcc_lo, 0, v{T0}")
    e(f"    v_cndmask_b32_e32 v{T0 + 1}, 0, v{T0 + 1}, vcc_lo")
    e(f"    v_mul_f32_e32   v{T0 + 4}, {v}, v{T0 + 1}")
    e(f"    v_rndne_f32_e32 v{T0 + 4}, v{T0 + 4}")
    e(f"    v_min_f32_e32   v{T0 + 4}, 0x42fe0000, v{T0 + 4}")
    e(f"    v_max_f32_e32   v{T0 + 4}, 0xc2fe0000, v{T0 + 4}")
    e(f"    v_cvt_i32_f32_e32 v{T0 + 1}, v{T0 + 4}")
    e(f"    v_permlanex16_b32 v{T0 + 5}, v{T0 + 4}, s38, s39")
    e(f"    v_add_f32_e32   v{T0 + 4}, v{T0 + 4}, v{T0 + 5}")
    for ctl in ("row_xmask:8", "row_xmask:4", "quad_perm:[2,3,0,1]", "quad_perm:[1,0,3,2]"):
        e(f"    v_add_f32_dpp   v{T0 + 4}, v{T0 + 4}, v{T0 + 4} {ctl} row_mask:0xf bank_mask:0xf")
    e(f"    v_mul_f32_e32   v{T0 + 3}, v{T0 + 2}, v{T0 + 4}")
    e(f"    global_store_b8 v3, v{T0 + 1}, s[16:17] offset:8")
    e("    v_cmp_eq_u32_e32 vcc_lo, 0, v3")
    e("    s_and_saveexec_b32 s30, vcc_lo")
    e("    v_mov_b32       v1, 0")
    e(f"    global_store_b64 v1, v[{T0 + 2}:{T0 + 3}], s[16:17]")


def main():
    out = [f"// {line}" if line else "//" for line in __doc__.strip().splitlines()]
    out[0] = "// gemv_q8_b4_k256.s - generated by arch/gfx1151/engines/qwen4ctx/gemv/gen_q8_b4_k256.py; do not edit."
    out += ['.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"', ".text", f".globl {NAME}", ".p2align 8",
            f".type {NAME},@function", f"{NAME}:"]
    out += body()
    out += [f".L{NAME}_end:", f".size {NAME}, .L{NAME}_end-{NAME}", "", ".rodata", ".p2align 6",
            f".amdhsa_kernel {NAME}",
            "    .amdhsa_user_sgpr_kernarg_segment_ptr 1",
            "    .amdhsa_system_sgpr_workgroup_id_x 1",
            "    .amdhsa_kernarg_size 72",
            f"    .amdhsa_group_segment_fixed_size {LDS}",
            "    .amdhsa_wavefront_size32 1",
            "    .amdhsa_ieee_mode 0",
            "    .amdhsa_dx10_clamp 0",
            "    .amdhsa_float_denorm_mode_32 3",
            "    .amdhsa_float_denorm_mode_16_64 3",
            f"    .amdhsa_next_free_vgpr {NVGPR}",
            "    .amdhsa_next_free_sgpr 40",
            ".end_amdhsa_kernel"]
    print("\n".join(out))


if __name__ == "__main__":
    main()
