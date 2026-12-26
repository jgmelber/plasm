// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CPU dispatch recorder. The linker has no queue or device implementation.
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t U;
typedef uint64_t Q;
typedef unsigned char B;
typedef struct {
    U *id;
    Q *meta;
    U *tiles, *full, *swa, *out;
    U m, n, req, width, capture, lmstart;
    Q ndecode;
    U *lm;
    U nlm, pad;
} Args;
_Static_assert(sizeof(Args) == 96, "CbFwdArgs layout");

#define ABI __attribute__((force_align_arg_pointer))
extern U sizes[], cb_inited, cb_fp8_kv_enabled, cb_4wg_enabled;
extern U cb_lamp_ag_slot, cb_lamp_rs_slot, cb_ssq_slot, cb_s7_mode;
extern Q cb_kern_va[], cb_kv_base[], cb_kv_scale_base[], cb_lamp_ag[], cb_lamp_rs[];
extern B cb_ws[], *cb_shared_meta, *cb_ep_remap_gpu;
extern int muse_cb_forward_816b(Args *);
extern void s7_env(char **);
U g_n_gpus = 4;
Q g_df_embed_tokens[8], g_df_fc[8], g_df_final_norm[8], g_df_hidden_norm[8];
Q g_df_lm_head[8], g_dflash2_dir, g_embed_tokens_vram[8], g_ep_remap_host;
Q g_final_norm[8], g_kern_dir, g_lm_head[8], g_prof_step, g_prof_tag, g_vocab_per_gpu;
#define UNUSED_STUB(name) ABI void name(void) { abort(); }
UNUSED_STUB(df_get_fc_fp8)
UNUSED_STUB(df_get_fc_sc)
UNUSED_STUB(df_get_fp8_quant_kern)
UNUSED_STUB(df_get_l_fp8)
UNUSED_STUB(df_get_l_sc)
UNUSED_STUB(df_get_lm_fp8)
UNUSED_STUB(df_get_lm_sc)
UNUSED_STUB(df_st_get_layer)
UNUSED_STUB(kfd_mgpu_alloc_shared)
UNUSED_STUB(kfd_mgpu_alloc_vram)
UNUSED_STUB(kfd_mgpu_alloc_vram_p2p)
UNUSED_STUB(muse_print_dec)
UNUSED_STUB(muse_print_str)
UNUSED_STUB(prof_register_kernel)

static B sm[524288], remap[16384], arena[4][8388608] __attribute__((aligned(64)));
static B layers[4][62][1024];
static U ids[4096], tiles[576][4], full[64*66560], swa[64*66560];
static Q meta[4096];
static Args args = {.id=ids, .meta=meta, .tiles=tiles[0], .full=full, .swa=swa,
                    .req=64, .width=66560, .capture=1};
ABI B *st_get_layer(int rank, int layer) {
    assert(rank >= 0 && rank < 4 && layer >= 0 && layer < 62);
    return layers[rank][layer];
}
ABI void kfd_mgpu_kick_all(void) {}
ABI int kfd_mgpu_sync_all(void) { return 0; }

static void prepare(void) {
    cb_inited = cb_fp8_kv_enabled = cb_4wg_enabled = 1;
    cb_shared_meta = sm;
    cb_ep_remap_gpu = remap;
    assert(sizes[3] < 1024);
    for (U g = 0; g < 4; ++g) {
        Q *ws = (Q *)(cb_ws + g*sizes[0]);
        for (U i = 0; i < sizes[0]/8; ++i) ws[i] = 0x10000000ULL + 65536*g + 64*i;
        ws[sizes[1]/8] = (Q)arena[g];
        for (U k = 0; k < sizes[2]; ++k) cb_kern_va[g*sizes[2] + k] = 1000 + 256*g + k;
        cb_lamp_ag[g] = 0x2000000 + g*0x10000;
        cb_lamp_rs[g] = 0x3000000 + g*0x10000;
        cb_kv_base[g] = 0x100000000000ULL + g*0x10000;
        cb_kv_scale_base[g] = 0x8000000000ULL + g*0x10000;
        for (U i = 0; i < 62; ++i) {
            B *v = layers[g][i];
            for (U j = 0; j < sizes[3]/8; ++j) ((Q *)v)[j] = 0x40000000ULL + g*0x100000 + i*1024 + 8*j;
            *(U *)(v + sizes[4]) = i > 0 && i < 61;
            *(U *)(v + sizes[5]) = i % 4 == 1;
        }
    }
}
static U u(const B *p, int i) { U x; memcpy(&x, p+i, 4); return x; }
static Q q(const B *p, int i) { Q x; memcpy(&x, p+i, 8); return x; }
static void inspect(U kind, U g, Q key, B *p, U grid, U block, U lds);
#define ENQ(n, t) ABI void n(U g, Q k, B *p, U grid, U b, U lds) { inspect(t, g, k, p, grid, b, lds); }
ENQ(kfd_mgpu_enqueue, 0)
ENQ(kfd_mgpu_enqueue_sys, 1)
ENQ(kfd_mgpu_enqueue_nobar, 2)
ENQ(kfd_mgpu_enqueue_norel, 3)

extern U offsets[], cb_s7_pass, cb_s7_dec[];
extern void cb_plan_s7(U *, U *, U, U, Q);
static U split, row0, rows0, n0, end0, end1, whole;
static U packets[4];
static U passes[4], merges[4], nonattn[4], dec_rows;
static int active;
static struct { U kind, id, grid, block, lds; } other[4][8192];

static U ceil_div(U x, U y) { return (x + y - 1)/y; }
static U minimum(U x, U y) { return x < y ? x : y; }
static U splits(U end, U n, U m) {
    if (end < 256) return 1;
    int one = n == 1 && end >= 1536;
    U limit = end >= 8192 ? 64 : one ? 16 : 4;
    limit = minimum(limit, ceil_div(end >= 8192 ? 1024 : 256, 4*n));
    limit = minimum(limit, ceil_div(end, one ? 64 : 128));
    limit = minimum(limit, 12288/m);
    U s = 1;
    while (2*s <= limit) s *= 2;
    return s;
}

static Q ptr(U g, U field) { return q(cb_ws + g*sizes[0], offsets[field]); }

static void inspect(U kind, U g, Q key, B *p, U grid, U block, U lds) {
    assert(g < 4 && p >= arena[g] && p + 112 <= arena[g] + sizeof arena[g]);
    ++packets[g];
    U k = key - 1000 - 256*g;
    assert(k < sizes[2] && grid && block);
    if (k != 64 && k != 50) {
        assert(!cb_s7_pass);
        U i = nonattn[g]++;
        assert(i < 8192);
        if (!cb_s7_mode) {
            other[g][i].kind = kind;
            other[g][i].id = k;
            other[g][i].grid = grid;
            other[g][i].block = block;
            other[g][i].lds = lds;
        }
        assert(kind == other[g][i].kind && k == other[g][i].id);
        assert(grid == other[g][i].grid && block == other[g][i].block && lds == other[g][i].lds);
        return;
    }
    assert(!kind);
    if (k == 64) {
        int is_full = u(p, 48);
        int dual = active && is_full;
        U part = dual ? passes[g] % 2 + 1 : 0;
        assert(cb_s7_pass == part);
        row0 = part == 2 ? dec_rows : 0;
        rows0 = part == 0 ? args.m : part == 1 ? dec_rows : args.m - dec_rows;
        n0 = part == 0 ? args.n : part == 1 ? args.ndecode : args.n - args.ndecode;
        U end = part == 1 ? end0 : part == 2 ? end1 : whole;
        split = dual && cb_s7_mode == 2 ? splits(whole, args.n, args.m)
                                      : splits(is_full ? end : minimum(end, 2048), n0, rows0);
        assert(u(p, 44) == n0 && u(p, 64) == rows0 && u(p, 68) == (split > 1 ? split : 0));
        assert(grid == n0*4*256*split && block == 256 && lds == 17408);
        assert(q(p, 8) == ptr(g, 0) + 8192*row0);
        assert(q(p, 72) == (Q)(is_full ? full : swa));
        assert(q(p, 80) == (Q)sm + (part == 2 ? 0x28000 : 0xc000));
        assert(q(p, 0) == (split == 1 ? ptr(g, 1) + 4096*row0 : ptr(g, 3)));
        assert(q(p, 32) == (split == 1 ? ptr(g, 2) + 8192*row0 : ptr(g, 3) + 96*1024*1024));
        assert(split*rows0 <= 12288);
        if (is_full) passes[g]++;
        assert(!merges[g]);
        merges[g] = split > 1;
    } else {
        assert(merges[g] && block == 32 && grid == rows0*32*32 && !lds);
        assert(q(p, 0) == ptr(g, 1) + 4096*row0 && q(p, 24) == ptr(g, 2) + 8192*row0);
        assert(q(p, 8) == ptr(g, 3) && q(p, 16) == ptr(g, 3) + 96*1024*1024);
        assert(u(p, 32) == rows0*32 && u(p, 36) == split);
        merges[g] = 0;
    }
}

static void scenario(U nd, U width, U prefix, U pf, U start) {
    dec_rows = nd ? 8*(nd-1) + width : 0;
    args.n = nd + ceil_div(pf, 8);
    args.m = dec_rows + pf;
    args.ndecode = nd;
    U max_pos = 0;
    end0 = end1 = 0;
    for (U i = 0, m = 0; i < args.n; ++i) {
        U z = i < nd ? (i ? 8 : width) : minimum(8, args.m-m);
        U slot = i < nd ? i : nd, pos = i < nd ? prefix-i : start+m-dec_rows;
        tiles[i][0] = m;
        tiles[i][1] = pos;
        tiles[i][2] = slot;
        tiles[i][3] = z;
        for (U j = 0; j < z; ++j) meta[m++] = ((Q)slot<<32) + pos+j;
        if (pos > max_pos) max_pos = pos;
        if (i < nd && end0 < pos+z) end0 = pos+z;
        if (i >= nd) end1 = pos+z;
    }
    whole = max_pos+8;
    U total[4] = {0};
    for (U mode = 0; mode <= 2; ++mode) {
        active = mode && nd && pf && prefix >= 2*end1;
        cb_s7_mode = mode;
        cb_lamp_ag_slot = cb_lamp_rs_slot = cb_ssq_slot = 0;
        memset(packets, 0, sizeof packets);
        memset(passes, 0, sizeof passes);
        memset(nonattn, 0, sizeof nonattn);
        assert(muse_cb_forward_816b(&args) == 0 && !cb_s7_pass);
        assert(cb_s7_dec[0] == (active ? dec_rows : 0));
        assert(!memcmp(sm+0xc000, tiles, args.n*16));
        if (active) {
            const B *t = sm+0x28000;
            for (U i = nd; i < args.n; ++i, t += 16) {
                assert(u(t, 0)+dec_rows == tiles[i][0]);
                assert(!memcmp(t+4, tiles[i]+1, 12));
            }
        }
        for (U g = 0; g < 4; ++g) {
            // Reserve room for final normalization, selection and barrier.
            assert(packets[g] + 4 < 4096);
            assert(ptr(g, 4) + 256 < sizeof arena[g]);
            if (!mode) total[g] = nonattn[g];
            assert(nonattn[g] && nonattn[g] == total[g] && !merges[g]);
            assert(passes[g] == (active ? 32U : 16U));
        }
    }
}

int main(int argc, char **argv) {
    assert(!cb_s7_mode);
    s7_env(argv + 1);
    if (argc > 1) return cb_s7_mode;
    prepare();
    scenario(0, 0, 0, 1024, 0);
    scenario(1, 8, 366000, 0, 0);
    scenario(1, 8, 2047, 1024, 0);
    scenario(1, 8, 2048, 1024, 0);
    scenario(2, 8, 496402, 1008, 16000);
    scenario(2, 1, 400000, 125, 0);
    scenario(4, 8, 300000, 4064, 20000);
    scenario(63, 8, 366000, 3592, 12000);
    for (U n = 1; n <= 8; ++n) {
        scenario(n, n, 8192, 3, 253);
        scenario(n, 8, 8192, 1, 0);
        scenario(n, n, 400000, 257, 190000);
    }
    U tmp[8], d[8] = {0, 10000, 0, 8, 8, 0, 1, 8};
    cb_plan_s7(d, tmp, 2, 16, 1);
    assert(cb_s7_dec[0] == 8);
    for (U i = 0; i < 8; ++i) {
        U old = d[i];
        d[i] = UINT32_MAX;
        cb_plan_s7(d, tmp, 2, 16, 1);
        assert(!cb_s7_dec[0]);
        d[i] = old;
    }
    return 0;
}
