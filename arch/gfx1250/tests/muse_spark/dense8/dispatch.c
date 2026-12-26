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
extern U cb_lamp_ag_slot, cb_lamp_rs_slot, cb_ssq_slot, cb_d3_mode;
extern Q cb_kern_va[], cb_kv_base[], cb_kv_scale_base[], cb_lamp_ag[], cb_lamp_rs[];
extern B cb_ws[], *cb_shared_meta, *cb_ep_remap_gpu;
extern int muse_cb_forward_816b(Args *);
extern void d3_env(char **);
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

typedef struct {
    U id, kind, grid, block, lds;
    B *address;
    B data[64];
} Packet;
static Packet ref[4][1800];
static U count[4], hits[4][4];
static const U ncol[] = {1280, 4608, 8192, 2048};
static const U inner[] = {8192, 8192, 2048, 4096};
static const U splits[] = {16, 8, 4, 8};

static void inspect(U kind, U g, Q key, B *p, U grid, U block, U lds) {
    U k = key - 1000 - g*256;
    assert(g < 4 && k < sizes[2] && grid && block && !(grid % block));
    assert(p >= arena[g] && p+64 <= arena[g]+sizeof arena[g]);
    assert(count[g] < 1800);
    Packet *t = &ref[g][count[g]++];
    if (!cb_d3_mode) {
        assert(k < 93);
        *t = (Packet){.id=k, .kind=kind, .grid=grid, .block=block, .lds=lds, .address=p};
        memcpy(t->data, p, 64);
        return;
    }
    assert(kind == t->kind && p == t->address);
    if (t->id == 76 || t->id == 73) {
        assert(!memcmp(t->data, p, t->id == 76 ? 64 : 48));
        assert(q(p, 0) && q(p, 8) && q(p, 16));
        for (U j = 0; j < 4; ++j) {
            if ((cb_d3_mode & (1U<<j)) && t->id == (j < 2 ? 76U : 73U) &&
                u(p,24) >= 1 && u(p,24) <= 8 && u(p,28) == ncol[j] &&
                u(p,32) == inner[j] && u(p,36) == splits[j] && !u(p,40)) {
                assert(k == j+93 && block == splits[j]*32 && grid == ncol[j]/16*block);
                assert(lds == splits[j]*(3*16*144 + (j < 2 ? 512 : 0)));
                ++hits[g][j];
                return;
            }
        }
    }
    assert(k == t->id && grid == t->grid && block == t->block && lds == t->lds);
}

int main(int argc, char **argv) {
    assert(!cb_d3_mode);
    d3_env(argv+1);
    if (argc > 1) return cb_d3_mode;
    prepare();
    assert(sizes[2] == 97);
    for (U m = 1; m <= 32; ++m) {
        if (m > 9 && m != 16 && m != 32) continue;
        args.m = m;
        args.n = (m+7)/8;
        args.ndecode = m%8 ? 0 : m/8;
        for (U i = 0; i < m; ++i) meta[i] = ((Q)(i/8+1)<<32)+74000+i%8;
        for (U i = 0; i < args.n; ++i) {
            tiles[i][0] = i*8;
            tiles[i][1] = 74000;
            tiles[i][2] = i+1;
            tiles[i][3] = m-i*8 > 8 ? 8 : m-i*8;
        }
        U baseline = 0;
        for (U mode = 0; mode <= 15; ++mode) {
            cb_d3_mode = mode;
            memset(hits, 0, sizeof hits);
            memset(count, 0, sizeof count);
            cb_lamp_ag_slot = cb_lamp_rs_slot = cb_ssq_slot = 0;
            assert(!muse_cb_forward_816b(&args));
            if (!mode) baseline = count[0];
            for (U g = 0; g < 4; ++g) {
                assert(count[g] == baseline);
                for (U j = 0; j < 4; ++j)
                    assert(hits[g][j] == (m <= 8 && (mode & (1U<<j)) ? 62U : 0U));
            }
        }
    }
    return 0;
}
