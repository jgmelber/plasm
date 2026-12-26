#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""gen_bf16.py - emit gemv_bf16.s, the gfx1151 BF16 GEMV that replaces Plasm's k_gemv_bf16 (same kernarg, same launch).

Plasm's k_gemv_bf16 (arch/gfx1201/engines/qwen4/kernels/k_gemv_bf16.asm): one Wave32 per row, 128 elements per
iteration (lane l: elements 4l..4l+3, one b64 weight load), x in f32. Its loop waits for every load before the next
one, so a wave has 256 B in flight and the GEMV runs at 55-125 GB/s on gfx1151.

This kernel keeps the arithmetic bit for bit: lane l still owns elements 4l..4l+3 of every 128-element block,
v_fmac_f32 in the order w0 x0, w1 x1, w2 x2, w3 x3, blocks in ascending order, then the same reduction (DPP xor 1, 2,
4, 8, then lane 0 + lane 16). What changes is the memory schedule. For K = 2048 (every engine call: router, QSA
indexer, PLE key/value) the wave loads its whole weight row (16 x b64 = 32 VGPRs) at once, then runs the tokens one
after the other, each with its 16 x-loads issued in one go and the next token's x-loads issued before the current
token is computed (two 64-VGPR x buffers). Other K (multiple of 128) take a plain loop with the same arithmetic.

Kernarg (48 B, Plasm's): +0x00 y, +0x08 W bf16 [M][K], +0x10 x f32, +0x18 M, +0x1C K, +0x20 y_stride (0: one token),
+0x24 x_stride, +0x28 n_tok (tokens when y_stride != 0). Launch: block_x = 32, grid_x = M * 32.
Usage: gen_bf16.py > gemv_bf16.s   (build_gemv.sh does this)
"""

NAME = "k_gemv_bf16"
W0 = 8  # v8..v39: weight row, block j in v[W0+2j : W0+2j+1]
XA, XB = 40, 104  # two x buffers, block j in v[X+4j : X+4j+3]
NVGPR = 168


def body():
    o = []
    e = o.append
    e("    s_load_b256     s[4:11], s[0:1], 0x0        // s[4:5] y, s[6:7] W, s[8:9] x, s10 M, s11 K")
    e("    s_load_b128     s[12:15], s[0:1], 0x20      // s12 y_stride, s13 x_stride, s14 n_tok")
    e("    v_lshlrev_b32   v1, 3, v0                   // lane*8: weight bytes of block 0")
    e("    v_lshlrev_b32   v2, 4, v0                   // lane*16: x bytes of block 0")
    e("    v_add_nc_u32    v3, 0x1000, v2              // x bytes of block 8")
    e("    v_mov_b32       v7, 0")
    e("    s_mov_b32       s16, 0xffff0000")
    e("    s_mov_b32       s38, 0x76543210")
    e("    s_mov_b32       s39, 0xfedcba98")
    e("    s_waitcnt       lgkmcnt(0)")
    e("    s_cmp_eq_u32    s12, 0")
    e("    s_cselect_b32   s14, 1, s14                 // n_tok = 1 when y_stride == 0")
    e("    s_lshl_b32      s17, s11, 1                 // row bytes = 2K")
    e("    s_mul_i32       s17, s17, s2")
    e("    s_add_u32       s6, s6, s17")
    e("    s_addc_u32      s7, s7, 0                   // W row")
    e("    s_lshl_b32      s17, s2, 2")
    e("    s_add_u32       s4, s4, s17")
    e("    s_addc_u32      s5, s5, 0                   // &y[0][row]")
    e("    s_mov_b32       s18, 0                      // t")
    e("    s_cmp_eq_u32    s11, 2048")
    e("    s_cbranch_scc0  .Lgeneric")
    # ---------------- K == 2048: whole row resident
    for j in range(16):
        e(f"    global_load_b64 v[{W0 + 2 * j}:{W0 + 2 * j + 1}], v1, s[6:7] offset:{j * 256}")

    def xload(buf, sp):
        for j in range(16):
            va, off = ("v2", j * 512) if j < 8 else ("v3", (j - 8) * 512)
            e(f"    global_load_b128 v[{buf + 4 * j}:{buf + 4 * j + 3}], {va}, s[{sp}:{sp + 1}] offset:{off}")

    def xbase(tsg, sp):
        # s[sp:sp+1] = x + min(t, n_tok-1) * x_stride (the clamped reload of the last token is never used)
        e("    s_sub_u32       s19, s14, 1")
        e(f"    s_min_u32       s19, s{tsg}, s19")
        e("    s_mul_i32       s19, s19, s13")
        e(f"    s_add_u32       s{sp}, s8, s19")
        e(f"    s_addc_u32      s{sp + 1}, s9, 0")

    def compute(buf):
        # 16 loads of the other buffer were issued after this buffer's 16
        e("    v_mov_b32       v4, 0")
        for j in range(16):
            e(f"    s_waitcnt       vmcnt({15 - j + 16})")
            w = W0 + 2 * j
            x = buf + 4 * j
            e(f"    v_lshlrev_b32   v5, 16, v{w}")
            e(f"    v_and_b32       v6, s16, v{w}")
            e(f"    v_fmac_f32      v4, v5, v{x}")
            e(f"    v_fmac_f32      v4, v6, v{x + 1}")
            e(f"    v_lshlrev_b32   v5, 16, v{w + 1}")
            e(f"    v_and_b32       v6, s16, v{w + 1}")
            e(f"    v_fmac_f32      v4, v5, v{x + 2}")
            e(f"    v_fmac_f32      v4, v6, v{x + 3}")
        reduce_store()

    def reduce_store():
        e("    v_add_f32_dpp   v4, v4, v4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf")
        e("    v_add_f32_dpp   v4, v4, v4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf")
        e("    v_add_f32_dpp   v4, v4, v4 row_xmask:4 row_mask:0xf bank_mask:0xf")
        e("    v_add_f32_dpp   v4, v4, v4 row_xmask:8 row_mask:0xf bank_mask:0xf")
        e("    v_permlanex16_b32 v5, v4, s38, s39          // lane 0 <- lane 16")
        e("    v_add_f32_e32   v4, v4, v5")
        e("    s_mul_i32       s19, s18, s12")
        e("    s_add_u32       s20, s4, s19")
        e("    s_addc_u32      s21, s5, 0                  // &y[t][row]")
        e("    v_cmp_eq_u32_e32 vcc_lo, 0, v0")
        e("    s_and_saveexec_b32 s30, vcc_lo")
        e("    global_store_b32 v7, v4, s[20:21]")
        e("    s_mov_b32       exec_lo, s30")
        e("    s_add_u32       s18, s18, 1")

    xbase(18, 22)
    xload(XA, 22)
    e(".Lpair:")
    e("    s_add_u32       s31, s18, 1")
    xbase(31, 24)
    xload(XB, 24)
    compute(XA)
    e("    s_cmp_ge_u32    s18, s14")
    e("    s_cbranch_scc1  .Lend")
    e("    s_add_u32       s31, s18, 1")
    xbase(31, 22)
    xload(XA, 22)
    compute(XB)
    e("    s_cmp_ge_u32    s18, s14")
    e("    s_cbranch_scc0  .Lpair")
    e("    s_branch        .Lend")
    # ---------------- other K: block loop, same arithmetic
    e(".Lgeneric:")
    e("    s_lshr_b32      s28, s11, 7                 // blocks")
    e(".Lg_tok:")
    e("    s_mul_i32       s19, s18, s13")
    e("    s_add_u32       s22, s8, s19")
    e("    s_addc_u32      s23, s9, 0                  // x[t]")
    e("    s_mov_b64       s[24:25], s[6:7]            // W row")
    e("    s_mov_b32       s29, 0")
    e("    v_mov_b32       v4, 0")
    e(".Lg_blk:")
    e(f"    global_load_b64 v[{W0}:{W0 + 1}], v1, s[24:25]")
    e(f"    global_load_b128 v[{XA}:{XA + 3}], v2, s[22:23]")
    e("    s_waitcnt       vmcnt(0)")
    e(f"    v_lshlrev_b32   v5, 16, v{W0}")
    e(f"    v_and_b32       v6, s16, v{W0}")
    e(f"    v_fmac_f32      v4, v5, v{XA}")
    e(f"    v_fmac_f32      v4, v6, v{XA + 1}")
    e(f"    v_lshlrev_b32   v5, 16, v{W0 + 1}")
    e(f"    v_and_b32       v6, s16, v{W0 + 1}")
    e(f"    v_fmac_f32      v4, v5, v{XA + 2}")
    e(f"    v_fmac_f32      v4, v6, v{XA + 3}")
    e("    s_add_u32       s24, s24, 256")
    e("    s_addc_u32      s25, s25, 0")
    e("    s_add_u32       s22, s22, 512")
    e("    s_addc_u32      s23, s23, 0")
    e("    s_add_u32       s29, s29, 1")
    e("    s_cmp_lt_u32    s29, s28")
    e("    s_cbranch_scc1  .Lg_blk")
    reduce_store()
    e("    s_cmp_lt_u32    s18, s14")
    e("    s_cbranch_scc1  .Lg_tok")
    e(".Lend:")
    e("    s_endpgm")
    return o


def main():
    out = [f"// {line}" if line else "//" for line in __doc__.strip().splitlines()]
    out[0] = "// gemv_bf16.s - generated by arch/gfx1151/engines/qwen4ctx/gemv/gen_bf16.py; do not edit."
    out += [
        '.amdgcn_target "amdgcn-amd-amdhsa--gfx1151"',
        ".text",
        f".globl {NAME}",
        ".p2align 8",
        f".type {NAME},@function",
        f"{NAME}:",
    ]
    out += body()
    out += [
        f".L{NAME}_end:",
        f".size {NAME}, .L{NAME}_end-{NAME}",
        "",
        ".rodata",
        ".p2align 6",
        f".amdhsa_kernel {NAME}",
        "    .amdhsa_user_sgpr_kernarg_segment_ptr 1",
        "    .amdhsa_system_sgpr_workgroup_id_x 1",
        "    .amdhsa_kernarg_size 48",
        "    .amdhsa_group_segment_fixed_size 0",
        "    .amdhsa_wavefront_size32 1",
        "    .amdhsa_ieee_mode 0",
        "    .amdhsa_dx10_clamp 0",
        "    .amdhsa_float_denorm_mode_32 3",
        "    .amdhsa_float_denorm_mode_16_64 3",
        f"    .amdhsa_next_free_vgpr {NVGPR}",
        "    .amdhsa_next_free_sgpr 40",
        ".end_amdhsa_kernel",
    ]
    print("\n".join(out))


if __name__ == "__main__":
    main()
