#!/usr/bin/env python3
"""gen_q8_b4_k256.py - emit gemv_q8_b4_k256.s: the gfx1151 hc_up GEMV of the 4-token verify pass with k_scale_silu
folded in (engine option -DHC_UP_SILU).

Plasm runs hc_up as two dispatches: k_scale_silu (x = Q8_1(silu(0.25 * lo)), 4 tokens x 256) and
k_gemv_q8_b4_k256 (y = W_q8_0 [M][256] x x, 4 rows per Wave32). This kernel takes lo (f32) instead of x and
builds x itself, once per workgroup of 8 waves (32 rows), in LDS. Both halves are bit for bit the kernels they
replace:
  - prologue (per token, wave w = Q8_1 block w, lane = element), as k_scale_silu / dec_scale_silu.s:
    s = (0.25 x) * rcp(1 + exp2((0.25 x) * -log2 e)); amax over the block; d = amax * (1/127);
    inv = 127 * rcp(amax) (0 when amax = 0); q = clamp(rndne(s * inv), -127, 127); sum q exactly; s_x = d * sum;
  - GEMV (wave w, rows 4w..4w+3 of the workgroup, 8 lanes per row = Q8_0 block), as k_gemv_q8_b4_k256:
    p_b = (f32(d_w) * d_x) * f32(sum of 8 v_dot4_i32_iu8), row sum ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7)).
The weight loads are issued before the prologue, so the silu work runs while they are in flight.

Kernarg (48 B): +0x00 y, +0x08 W (Q8_0), +0x10 lo (f32), +0x18 M, +0x1C K (= 256), +0x20 y_stride,
+0x24 lo_stride (bytes between tokens). Launch: block_x = 256, grid_x = ceil(M / 32) * 256 (rows >= M skipped).
Usage: gen_q8_b4_k256.py > gemv_q8_b4_k256.s   (build_gemv.sh does this)
"""

NAME = "k_gemv_q8_b4_k256"
LDS = 4 * 320                 # x: Q8_1 [4 tokens][8 blocks] x 40 B
XV = 8                        # x token t: d at v[XV+9t], q at v[XV+9t+1 .. +8]
WV = XV + 36                  # weights: d v[WV], q v[WV+1 .. +8]
PV = WV + 9                   # p[t] at v[PV + t]
LO = PV + 4                   # lo[t] at v[LO + t]
NVGPR = LO + 4 + 12


def body():
    o = []
    e = o.append
    e("    s_load_b256     s[4:11], s[0:1], 0x0        // s[4:5] y, s[6:7] W, s[8:9] lo, s10 M")
    e("    s_load_b64      s[24:25], s[0:1], 0x20      // s24 y_stride, s25 lo_stride")
    e("    v_and_b32       v0, 0xff, v0                // tid")
    e("    v_and_b32       v3, 31, v0                  // lane")
    e("    v_lshrrev_b32   v4, 5, v0                   // wave")
    e("    v_lshrrev_b32   v5, 3, v3                   // row in wave (0..3)")
    e("    v_and_b32       v6, 7, v3                   // Q8_0 block (0..7)")
    e("    v_lshl_add_u32  v7, v4, 2, v5               // row in workgroup (0..31)")
    e("    s_lshl_b32      s12, s2, 5                  // first row")
    e("    s_mov_b32       s38, 0x76543210")
    e("    s_mov_b32       s39, 0xfedcba98")
    e("    v_lshlrev_b32   v2, 2, v0                   // lo: tid*4")
    e("    s_waitcnt       lgkmcnt(0)")
    # lo loads first (waited for before the weights)
    for t in range(4):
        e(f"    global_load_b32 v{LO + t}, v2, s[8:9]")
        if t < 3:
            e("    s_add_u32       s8, s8, s25")
            e("    s_addc_u32      s9, s9, 0")
    # weights: row = s12 + v7 (rows >= M read row s12)
    e("    v_add_nc_u32    v1, s12, v7")
    e("    v_cmp_gt_u32_e32 vcc_lo, s10, v1")
    e("    v_cndmask_b32_e32 v1, s12, v1, vcc_lo")
    e("    v_mul_lo_u32    v1, v1, 0x110")
    e("    v_mad_u32_u24   v1, v6, 34, v1              // row*272 + blk*34")
    e(f"    global_load_u16 v{WV}, v1, s[6:7]")
    e(f"    global_load_b128 v[{WV + 1}:{WV + 4}], v1, s[6:7] offset:2")
    e(f"    global_load_b128 v[{WV + 5}:{WV + 8}], v1, s[6:7] offset:18")
    # prologue: x = Q8_1(silu(0.25 lo)) into LDS, token t: wave w = block w, lane = element
    e("    v_mul_u32_u24   v1, 40, v4                  // block w in LDS")
    e("    v_add_nc_u32    v2, 8, v1")
    e("    v_add_nc_u32    v2, v3, v2                  // its quant byte for this lane")
    e("    v_mov_b32       v4, 0")
    for t in range(4):
        e(f"    s_waitcnt       vmcnt({3 + 3 - t})")
        lo = LO + t
        e(f"    v_mul_f32_e32   v{lo}, 0x3e800000, v{lo}")
        e(f"    v_mul_f32_e32   v{PV}, 0xbfb8aa3b, v{lo}")
        e(f"    v_exp_f32_e32   v{PV}, v{PV}")
        e(f"    v_add_f32_e32   v{PV}, 1.0, v{PV}")
        e(f"    v_rcp_f32_e32   v{PV}, v{PV}")
        e(f"    v_mul_f32_e32   v{lo}, v{lo}, v{PV}")
        e(f"    v_and_b32_e32   v{PV}, 0x7fffffff, v{lo}")
        e(f"    v_permlanex16_b32 v{PV + 1}, v{PV}, s38, s39")
        e(f"    v_max_f32_e32   v{PV}, v{PV}, v{PV + 1}")
        for ctl in ("row_xmask:8", "row_xmask:4", "quad_perm:[2,3,0,1]", "quad_perm:[1,0,3,2]"):
            e(f"    v_max_f32_dpp   v{PV}, v{PV}, v{PV} {ctl} row_mask:0xf bank_mask:0xf")
        e(f"    v_mul_f32_e32   v{PV + 2}, 0x3c010204, v{PV}    // d")
        e(f"    v_rcp_f32_e32   v{PV + 1}, v{PV}")
        e(f"    v_mul_f32_e32   v{PV + 1}, 0x42fe0000, v{PV + 1}")
        e(f"    v_cmp_lt_f32_e32 vcc_lo, 0, v{PV}")
        e(f"    v_cndmask_b32_e32 v{PV + 1}, 0, v{PV + 1}, vcc_lo")
        e(f"    v_mul_f32_e32   v{lo}, v{lo}, v{PV + 1}")
        e(f"    v_rndne_f32_e32 v{lo}, v{lo}")
        e(f"    v_min_f32_e32   v{lo}, 0x42fe0000, v{lo}")
        e(f"    v_max_f32_e32   v{lo}, 0xc2fe0000, v{lo}")
        e(f"    v_cvt_i32_f32_e32 v{PV + 1}, v{lo}")
        e(f"    ds_store_b8     v2, v{PV + 1} offset:{320 * t}")
        e(f"    v_permlanex16_b32 v{PV + 1}, v{lo}, s38, s39")
        e(f"    v_add_f32_e32   v{lo}, v{lo}, v{PV + 1}")
        for ctl in ("row_xmask:8", "row_xmask:4", "quad_perm:[2,3,0,1]", "quad_perm:[1,0,3,2]"):
            e(f"    v_add_f32_dpp   v{lo}, v{lo}, v{lo} {ctl} row_mask:0xf bank_mask:0xf")
        e(f"    v_mul_f32_e32   v{PV + 3}, v{PV + 2}, v{lo}    // s = d * sum q")
        e("    v_cmp_eq_u32_e32 vcc_lo, 0, v3")
        e("    s_and_saveexec_b32 s30, vcc_lo")
        e(f"    ds_store_b64    v1, v[{PV + 2}:{PV + 3}] offset:{320 * t}")
        e("    s_mov_b32       exec_lo, s30")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_barrier")
    # GEMV: x of block (lane & 7) for 4 tokens from LDS
    e("    v_mul_u32_u24   v1, 40, v6")
    for t in range(4):
        x = XV + 9 * t
        e(f"    ds_load_b32     v{x}, v1 offset:{320 * t}")
        for k in range(4):
            e(f"    ds_load_b64     v[{x + 1 + 2*k}:{x + 2 + 2*k}], v1 offset:{320 * t + 8 + 8 * k}")
    e("    s_waitcnt       vmcnt(0) lgkmcnt(0)")
    e(f"    v_cvt_f32_f16_e32 v{WV}, v{WV}.l")
    for t in range(4):
        x = XV + 9 * t
        for k in range(8):
            src = "0" if k == 0 else "v1"
            e(f"    v_dot4_i32_iu8  v1, v{WV + 1 + k}, v{x + 1 + k}, {src} neg_lo:[1,1,0]")
        e("    v_cvt_f32_i32_e32 v1, v1")
        e(f"    v_mul_f32_e32   v2, v{WV}, v{x}")
        e(f"    v_mul_f32_e32   v{PV + t}, v2, v1")
    for ctl in ("quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_xmask:4"):
        for t in range(4):
            e(f"    v_add_f32_dpp   v{PV + t}, v{PV + t}, v{PV + t} {ctl} row_mask:0xf bank_mask:0xf")
    e("    v_add_nc_u32    v1, s12, v7                 // row")
    e("    v_cmp_gt_u32_e32 vcc_lo, s10, v1")
    e("    v_cmp_eq_u32_e64 s31, 0, v6")
    e("    s_and_b32       vcc_lo, vcc_lo, s31")
    e("    s_and_saveexec_b32 s30, vcc_lo")
    e("    v_lshlrev_b32   v1, 2, v1")
    for t in range(4):
        e(f"    global_store_b32 v1, v{PV + t}, s[4:5]")
        if t < 3:
            e("    v_add_nc_u32    v1, s24, v1")
    e("    s_endpgm")
    return o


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
            "    .amdhsa_kernarg_size 48",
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
