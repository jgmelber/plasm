/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * CPU test (fake kfd) of the text batch -> engine glue: dsv41_text_prepare / bind / finish through
 * dsv41_engine_text_step / _finish on 4 ranks, with simulated device results.
 *   test_engine_text ENGRAM_LUT BLOB_DIR...
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsv41_engine_text.h"
#include "fake_kfd.h"
#include "dsv41_seed_head.h"
#include "../offload/dsv41_seg_copy.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL " __VA_ARGS__); printf("\n"); ++fails; } } while (0)
typedef uint32_t U;

static Dsv41Engine e;
static Dsv41EngineText x;
static Dsv41EngramSpec spec[2];
static Dsv41TextConfig cfg;
static Dsv41TextState live[16];
static Dsv41TextRun req[16];
static Dsv41TextResult res[16];
static U lut[129280], swa[16][256], fullp[16][256], input[16][96];
static U parity;
static float *rot;
static uint8_t *dummy_g;

static U id_at(U q, U pos) { return (q * 3187u + pos * 733u + (pos >> 4) * 271u) % 129280u; }

static void fill_bind(uint8_t *dummy) {
    static Dsv41WRef W[PL_LAYERS + 4][W_COUNT];
    const uint64_t d = (uint64_t)(uintptr_t)dummy;
    for (int L = 0; L < PL_LAYERS + 4; ++L)
        for (int k = 0; k < W_COUNT; ++k) W[L][k] = (Dsv41WRef){d, d + 64, d + 128, d + 192};
    for (int r = 0; r < e.n_rank; ++r) {
        Dsv41Bind *b = &e.bind[r];
        b->w = (const Dsv41WRef (*)[W_COUNT])W;
        for (int L = 0; L < PL_LAYERS; ++L) {
            Dsv41Pool *p = &b->pool[L];
            p->swa_kv = d; p->swa_sc = d; p->comp_kv = d; p->comp_sc = d; p->prev_v = d + 0x10000; p->prev_g = d + 0x20000;
        }
        for (int c = 0; c < 3; ++c) {
            b->csr[c].indptr_prefix = d; b->csr[c].indices_prefix = d;
            b->csr[c].indptr_extend = d; b->csr[c].indices_extend = d;
        }
        for (int c = 0; c < 2; ++c) { b->csa2[c].emit = d; b->csa2[c].tail = d; }
        for (int i = 0; i < B_COUNT; ++i) if (!e.arena.size[i]) b->ext[i] = d;
        /* persistent per-rank draft weights / banks and Engram tables (kept across steps by the glue) */
        {   /* any non-null weights; only addresses are used here */
            void **wp = (void **)&x.d[r].weights;
            for (size_t i = 0; i < sizeof x.d[r].weights / sizeof(void *); ++i) wp[i] = dummy;
        }
        for (int i = 0; i < 3; ++i) { x.d[r].kv[i] = d + 4096u * i; x.d[r].ks[i] = d + 4096u * i + 2048; }
        for (int l = 0; l < 2; ++l) { x.g[r].table_w[l] = d + 0x100 * (r + 1); x.g[r].table_s[l] = d + 0x200; x.g[r].gw[l] = d + 0x300; }
    }
}

/* index scratch per rank (host addresses only: the fake device never runs) */
static void fill_index(void) {
    static Dsv41IndexTile tiles[1 << 16];
    for (int r = 0; r < e.n_rank; ++r) {
        Dsv41IndexSetup *in = &x.in[r];
        memset(in, 0, sizeof *in);
        in->pages = 4096; in->tiles = tiles; in->tile_count = 1 << 16; in->words = 1000000;
        in->candidates = (void *)0x500000000000ull; in->candidate_count = 1 << 20;
        for (int j = 0; j < 4; ++j) { in->index_k[j] = 0x330000000000ull + j * 0x100000000ull; in->index_ks[j] = in->index_k[j] + 0x80000000; }
        in->rot = rot; in->rot_rows = e.max_pos;
        x.out[r] = aligned_alloc(64, (sizeof(Dsv41IndexBound) + 63) & ~(size_t)63);   /* index_step needs 64 B alignment */
        memset(x.out[r], 0, sizeof(Dsv41IndexBound));
        x.wire[r] = aligned_alloc(64, (sizeof(Dsv41TextWire) + 63) & ~(size_t)63);
        memset(x.wire[r], 0x5a, sizeof(Dsv41TextWire));
    }
}

extern void dsv41_seg_copy_cpu(const Dsv41SegCopyArgs *a);
static int rb_mutate;

/* simulated device: every rank writes the same results; mismatch / errors can be injected */
static void device(U n, U seed, const U *keep, int bad_rank) {
    const Dsv41TextBatch *t = &x.t;
    for (int r = 0; r < e.n_rank; ++r) {
        U *top = dsv41_engine_buf(&e, r, B_TOP_IDS), *dk = dsv41_engine_buf(&e, r, B_DKEEP), *dn = dsv41_engine_buf(&e, r, B_DNEXT);
        for (U j = 0; j < n; ++j) {
            const Dsv41DraftRun *run = &t->wire.runs[j];
            const U q = (U)(t->live[j] - live), p0 = t->before[j].position;
            if (x.seed_head) top[j] = id_at(q, p0 + run->width);   /* K_SEED_HEAD + compact exchange: T tops */
            else for (U h = 0; h < run->width; ++h) top[run->first + h] = id_at(q, p0 + h + 1);
            if (!seed) {
                /* inputs past keep were perturbed by the scheduler: top at keep-1 is the true next token */
                dk[j] = keep[j];
                for (U k = 0; k < 6; ++k) dn[6 * j + k] = id_at(q, p0 + keep[j] + k);
            }
        }
        *(U *)dsv41_engine_buf(&e, r, B_LAMPORT_ERR) = 0;
        *(U *)dsv41_engine_buf(&e, r, B_DERR) = 0;
    }
    if (bad_rank >= 0) ((U *)dsv41_engine_buf(&e, bad_rank, B_TOP_IDS))[x.seed_head ? n - 1 : t->rows - 1] ^= 1;
}

/* on an index_step refusal: which of its input checks fails (diagnostic only) */
static void index_diag(void) {
    const char *w = "";
    const Dsv41Bind *b = &e.bind[0];
    printf("  diag: out align %d, w %d, rank %d, arena %d, tmpl n %u, pages %u, rot %d/%u, plan_check %d (%s)\n",
           (int)((uintptr_t)x.out[0] & 63), b->w != NULL, b->rank, b->arena_va[b->rank] != 0, e.tmpl.n, x.in[0].pages,
           x.in[0].rot != NULL, x.in[0].rot_rows, dsv41_plan_check(&e.tmpl, &e.arena, &w), w);
    for (unsigned f = 0; f < 3; ++f) {
        Dsv41IndexSize z;
        const int rc = dsv41_index_size(x.in[0].runs, x.in[0].count, f, &z);
        printf("  diag: phase %u size rc %d words %u/%u cand %u/%u rows %u (M %u) prefix*4 %llu/%llu tiles %u\n", f, rc, z.words,
               x.in[0].words, z.candidates, x.in[0].candidate_count, z.rows, e.tmpl.l[0].M, (unsigned long long)z.prefix * 4,
               (unsigned long long)e.arena.size[B_TOPK], z.tiles);
    }
    for (unsigned i = 0; i < x.in[0].count; ++i)
        printf("  diag: run %u first_position %u rows %u\n", i, x.in[0].runs[i].first_position, x.in[0].runs[i].rows);
}

static int step(U n, U seed, U width, U it, int bad_rank, int expect_ok) {
    U keep[16], which[16];
    for (U j = 0; j < n; ++j) {
        const U q = seed ? j : (it * 7 + 11 * j) % 16, rows = seed ? width : 1 + (it + 3 * q) % 6, start = live[q].position;
        which[j] = q;
        keep[j] = seed ? rows : 1 + (it * 17 + q) % rows;
        for (U h = 0; h < rows; ++h) {
            input[j][h] = id_at(q, start + h);
            if (!seed && h >= keep[j]) input[j][h] = (input[j][h] + 1) % 129280;
        }
        const U first_page = start < 127 ? 0 : (start - 127) / 16;
        req[j] = (Dsv41TextRun){live + q, input[j], rows, 0, swa[q] + first_page, first_page,
                                (start + rows + 15) / 16 - first_page, fullp[q], 0, 256};
    }
    if (dsv41_text_prepare(&cfg, req, n, seed, parity, &x.t)) { printf("  prepare failed\n"); return -1; }
    const char *why = "";
    const uint32_t f0 = fake_n;
    if (dsv41_engine_text_step(&e, &x, &why)) { printf("  text step: %s\n", why); index_diag(); return -1; }
    CHECK(fake_n > f0, "no launches");
    /* every GPU's queue holds exactly its rank's active launches in plan order (serial and parallel enqueue) */
    for (int r = 0; r < e.n_rank; ++r) {
        uint32_t q = f0, first = 1, bad = 0, nq = 0;
        for (uint32_t i = 0; i < e.plan[0].n && !bad; ++i) {
            const Dsv41Launch *l = &e.plan[0].l[i];
            if (!e.grid[0][i] || !e.kern[l->kernel].code[0]) continue;
            while (q < fake_n && fake_log[q].gpu != r) ++q;
            if (q >= fake_n) { bad = 1; break; }
            const FakeEnq *z = &fake_log[q++];
            bad |= z->karg != e.kargs[r] + e.off[r][i] || z->grid_x != e.grid[r][i] * l->block || z->desc != e.kern[l->kernel].code[r] ||
                   (first ? z->sys != 1 : e.overlap ? z->sys == 1 : z->sys != 0);
            first = 0; ++nq;
        }
        uint32_t rbq = 0;   /* then only the readback copy (staging on), nothing else on this GPU */
        for (; q < fake_n; ++q)
            if (fake_log[q].gpu == r) {
                if (e.rb_stage[0] && fake_log[q].desc == e.rb_code[r] && !rbq) rbq = 1;
                else bad = 1;
            }
        CHECK(!bad && nq && rbq == (e.rb_stage[0] != NULL), "GPU %d queue differs from its rank's launches (%u matched, readback %u)", r, nq, rbq);
    }
    /* kernarg diff copy: the device copy equals this step's build over every byte the plan uses */
    for (int r = 0; r < e.n_rank; ++r)
        CHECK(e.kshadow_used[r] && !memcmp(e.kargs[r], e.kshadow[r][e.kcur[r] ^ 1], e.kshadow_used[r]),
              "rank %d device kargs differ from the build (%u bytes)", r, e.kshadow_used[r]);
    const Dsv41TextBatch *t = &x.t;
    /* per-rank inputs, bindings and wire copies */
    for (int r = 0; r < e.n_rank; ++r) {
        CHECK(!memcmp(dsv41_engine_buf(&e, r, B_TOKENS), t->tokens, 4 * t->rows), "rank %d tokens", r);
        CHECK(!memcmp(dsv41_engine_buf(&e, r, B_POS), t->pos, 4 * t->rows), "rank %d pos", r);
        CHECK(!memcmp(dsv41_engine_buf(&e, r, B_SWA_PIDS), t->phys, 4 * t->rows), "rank %d pids", r);
        if (seed) CHECK(!memcmp(dsv41_engine_buf(&e, r, B_DDEST), t->phys, 4 * t->rows), "rank %d ddest", r);
        const Dsv41Bind *b = &e.bind[r];
        CHECK(b->draft == &x.d[r] && b->engram == &x.g[r] && b->index, "rank %d bind pointers", r);
        CHECK(x.d[r].batch == n && !memcmp(&x.d[r].weights, &x.d[0].weights, sizeof x.d[r].weights), "rank %d draft inputs", r);
        CHECK(x.g[r].table_w[0] == (uint64_t)(uintptr_t)dummy_g + 0x100 * (r + 1), "rank %d Engram table kept", r);
        CHECK(b->ext[B_DRUN] == (uint64_t)(uintptr_t)x.wire[r] + offsetof(Dsv41TextWire, runs), "rank %d wire binding", r);
        CHECK(!memcmp(x.wire[r]->extend_ptr, t->wire.extend_ptr, 4 * (t->rows + 1)) &&
              !memcmp(x.wire[r]->groups[1], t->wire.groups[1], 96 * t->rows), "rank %d wire copy", r);
    }
    if (seed && t->rows > 16) {   /* PL_SEED_HEAD: one K_SEED_HEAD on the T run ends, compact exchange */
        unsigned found = 0;
        for (int r = 0; r < e.n_rank; ++r)
            for (uint32_t i = 0; i < e.plan[r].n; ++i) {
                const Dsv41Launch *l = &e.plan[r].l[i];
                CHECK(l->kernel != K_HEAD && l->kernel != K_HEAD16, "rank %d dense head on a seed-head step", r);
                if (l->kernel != K_SEED_HEAD) continue;
                const Dsv41SeedHead *k = (const Dsv41SeedHead *)(e.kargs[r] + e.off[r][i]);
                int ok = k->head.rows == n && e.grid[r][i] == 2020;
                for (U j = 0; j < n; ++j)
                    ok &= ((k->row[j >> 2] >> (8 * (j & 3))) & 255u) == t->wire.runs[j].first + t->wire.runs[j].width - 1;
                CHECK(ok, "rank %d seed head kargs", r);
                found++;
            }
        CHECK(found == (unsigned)e.n_rank && x.seed_head, "seed head on %u ranks", found);
    } else CHECK(!x.seed_head, "seed head outside a pure seed step with M > 16");
    device(n, seed, keep, bad_rank);
    if (e.rb_stage[0]) {   /* readback staging: poison the host copies, then run the queued copies (CPU model) */
        static const int rbk[] = {B_TOP_IDS, B_DKEEP, B_DNEXT, B_LAMPORT_ERR, B_DERR};
        for (int r = 0; r < e.n_rank; ++r)
            for (int i = 0; i < 5; ++i)
                if (e.rb_soff[rbk[i]] != UINT64_MAX) memset(e.rb_stage[r] + e.rb_soff[rbk[i]], 0xEE, e.arena.size[rbk[i]]);
        U nrb = 0;
        for (U q = f0; q < fake_n; ++q)
            if (fake_log[q].desc == e.rb_code[fake_log[q].gpu]) { if (!rb_mutate) dsv41_seg_copy_cpu(fake_log[q].karg); ++nrb; }
        CHECK(nrb == (U)e.n_rank, "%u readback copies for %d ranks", nrb, e.n_rank);
    }
    const U par0 = parity;
    const int rc = dsv41_engine_text_finish(&e, &x, res, &parity, &why);
    if (!expect_ok) { CHECK(rc != 0 && parity == par0, "bad step accepted"); return rc != 0; }
    CHECK(rc == 0, "finish: %s", why);
    if (rc) return -1;
    for (U j = 0; j < n; ++j) {
        CHECK(res[j].accepted == keep[j], "request %u accepted %u, want %u", which[j], res[j].accepted, keep[j]);
        CHECK(live[which[j]].anchor == id_at(which[j], live[which[j]].position), "request %u anchor", which[j]);
    }
    CHECK(parity == (par0 ^ seed), "parity");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s ENGRAM_LUT BLOB_DIR...\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(lut, sizeof lut, 1, f) != 1) { printf("no LUT\nENGINE_TEXT_FAIL\n"); return 1; }
    fclose(f);
    const char *why = "";
    if (dsv41_engine_init(&e, EN_RANKS, 96, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_SEED_HEAD, 4096, (const char *const *)argv + 2, 1, &why)) {
        printf("init: %s\nENGINE_TEXT_FAIL\n", why); return 1;
    }
    if (getenv("ENGINE_READBACK")) {   /* results staged into host memory by the seg-copy kernel */
        uint8_t blob[1 << 16];
        FILE *bf = fopen("../offload/k_dsv41_seg_copy.bin", "rb");
        const size_t bn = bf ? fread(blob, 1, sizeof blob, bf) : 0;
        if (bf) fclose(bf);
        if (dsv41_engine_readback(&e, blob, bn, &why)) { printf("readback: %s\nENGINE_TEXT_FAIL\n", why); return 1; }
        rb_mutate = getenv("RB_MUTATE") != NULL;
        printf("readback staging on (%u segments per rank)%s\n", e.rb_nseg, rb_mutate ? ", MUTATION: copies not run" : "");
    }
    if (getenv("ENGINE_THREADS")) {   /* kernargs of ranks 1..3 on worker threads */
        if (dsv41_engine_threads(&e, 1)) { printf("threads\nENGINE_TEXT_FAIL\n"); return 1; }
        e.par_enqueue = 1; fake_mt = 1;
        printf("host worker threads on (kernargs and per-GPU enqueue)\n");
    }
    rot = malloc(4096ull * 64 * sizeof(float));
    dsv41_rope_table(rot, 4096, 0);
    uint8_t *dummy = aligned_alloc(4096, 1 << 20);
    memset(dummy, 0, 1 << 20);
    dummy_g = dummy;
    fill_bind(dummy);
    fill_index();
    if (dsv41_engram_init_spec(1, 2, spec) || dsv41_engram_init_spec(14, 2, spec + 1)) { printf("engram spec\n"); return 1; }
    for (U q = 0; q < 16; ++q) {
        dsv41_text_init(live + q, 100 + q, q * 4);
        for (U p = 0; p < 256; ++p) { fullp[q][p] = p * 16 + q; swa[q][p] = (p % 15) * 16 + q; }
    }
    cfg = (Dsv41TextConfig){lut, spec, rot, 4096, 240, 64};
    int ok_steps = 0;
    /* prefill: 4 requests x 24 rows, then all 16 seeded, then 40 verify steps of mixed widths */
    ok_steps += step(4, 1, 24, 0, -1, 1) == 0;
    ok_steps += step(16, 1, 6, 0, -1, 1) == 0;
    for (U it = 1; it <= 40; ++it) ok_steps += step(1 + (7 * it) % 16, 0, 0, it, -1, 1) == 0;
    printf("text steps through the engine: %d of 42 accepted; kargs %.1f KB built, %.1f KB copied per step\n", ok_steps,
           e.karg_bytes_built / 1024.0 / 42, e.karg_bytes_copied / 1024.0 / 42);
    CHECK(e.karg_bytes_copied < e.karg_bytes_built, "diff copy copied everything");
    CHECK(ok_steps == 42, "text steps");
    /* rejections: a rank disagrees on the head; finish twice; step twice */
    CHECK(step(8, 0, 0, 41, 2, 0) == 1, "rank 2 head mismatch not rejected");
    CHECK(dsv41_engine_text_finish(&e, &x, res, &parity, &why) != 0, "finish without a step accepted");
    {   /* a second step before finish is refused; the first one still finishes */
        const char *w2 = "";
        CHECK(dsv41_engine_text_step(&e, &x, &w2) == 0, "re-step of the last batch: %s", w2);
        CHECK(dsv41_engine_text_step(&e, &x, &w2) != 0, "second step before finish accepted");
        x.stepped = 0;
    }
    dsv41_engine_threads(&e, 0);
    printf(fails ? "ENGINE_TEXT_FAIL (%d)\n" : "ENGINE_TEXT_OK\n", fails);
    return fails != 0;
}
