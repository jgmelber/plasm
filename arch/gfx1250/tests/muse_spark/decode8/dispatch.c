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
extern U cb_lamp_ag_slot, cb_lamp_rs_slot, cb_ssq_slot, cb_s4_mode;
extern Q cb_kern_va[], cb_kv_base[], cb_kv_scale_base[], cb_lamp_ag[], cb_lamp_rs[];
extern B cb_ws[], *cb_shared_meta, *cb_ep_remap_gpu;
extern int muse_cb_forward_816b(Args *);
extern void s4_env(char **);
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

static struct { U kind, k, grid, block, lds; B bytes[112]; } ref[4][8192];
static U n[4], hits[4];

static void inspect(U kind, U g, Q key, B *p, U grid, U block, U lds) {
    assert(g < 4 && n[g] < 8192);
    U k = key - 1000 - g*256, i = n[g]++;
    assert(k < sizes[2] && grid && block);
    if (k == 64 || k == 93) {
        assert(block == 256 && kind == 0 && u(p, 44) == args.n);
        assert(q(p, 72) == (Q)(u(p, 48) ? full : swa) && q(p, 80) == (Q)sm + 0xc000);
        assert(grid == args.n*4*block*(u(p, 68) ? u(p, 68) : 1));
    }
    if (!cb_s4_mode) {
        assert(k != 93);
        ref[g][i].kind = kind;
        ref[g][i].k = k;
        ref[g][i].grid = grid;
        ref[g][i].block = block;
        ref[g][i].lds = lds;
        if (k == 50 || k == 64) memcpy(ref[g][i].bytes, p, k == 50 ? 48 : 112);
        return;
    }
    if (k == 93) {
        U splits = u(p, 68);
        assert(cb_s4_mode == 1 && u(p, 48) == 1);
        assert(splits >= 2 && splits <= 64 && !(splits & (splits-1)));
        assert(lds == 33792 && ref[g][i].lds == 17408);
        k = 64;
        ++hits[g];
    } else assert(lds == ref[g][i].lds);
    assert(k == ref[g][i].k && kind == ref[g][i].kind);
    assert(grid == ref[g][i].grid && block == ref[g][i].block);
    if (k == 50 || k == 64) assert(!memcmp(ref[g][i].bytes, p, k == 50 ? 48 : 112));
}

static void scenario(U c, U pos, U narrow, U prefill) {
    U m = 0;
    for (U i = 0; i < c; ++i) {
        U width = narrow && !i ? 1 : 8;
        U slot = 63-i, start = i ? 63 : pos;
        tiles[i][0] = m;
        tiles[i][1] = start;
        tiles[i][2] = slot;
        tiles[i][3] = width;
        for (U j = 0; j < width; ++j) meta[m++] = ((Q)slot << 32) + start + j;
    }
    args.m = m;
    args.n = c;
    args.ndecode = c-prefill;
    U expected = pos >= 8192 && !narrow && !prefill;
    U total[4] = {0};
    for (U mode = 0; mode <= 2; ++mode) {
        cb_s4_mode = mode;
        cb_lamp_ag_slot = cb_lamp_rs_slot = cb_ssq_slot = 0;
        memset(n, 0, sizeof n);
        memset(hits, 0, sizeof hits);
        assert(muse_cb_forward_816b(&args) == 0);
        for (U g = 0; g < 4; ++g) {
            if (!mode) total[g] = n[g];
            assert(n[g] && n[g] == total[g]);
            assert(hits[g] == (mode == 1 && expected ? 16U : 0U));
        }
    }
}

int main(int argc, char **argv) {
    assert(!cb_s4_mode);
    s4_env(argv + 1);
    if (argc > 1) return cb_s4_mode;
    prepare();
    for (U c = 1; c <= 64; c *= 2) {
        scenario(c, 8191, 0, 0);
        scenario(c, 8192, 0, 0);
        scenario(c, 400001, 1, 0);
        scenario(c, 400001, 0, 1);
        scenario(c, 1064952, 0, 0);
    }
    return 0;
}
