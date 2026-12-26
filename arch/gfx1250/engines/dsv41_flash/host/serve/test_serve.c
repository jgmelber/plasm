/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * CPU test of the DSv4.1 serving core: plasm scheduler (asm, 128-token window) + text batches + step
 * executor on 4 fake ranks; a simulated model with a known ground-truth continuation per request and an
 * imperfect drafter. Every request must emit exactly its ground truth.
 *   test_serve ENGRAM_LUT BLOB_DIR...
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsv41_serve.h"
#include "../engine/fake_kfd.h"

typedef uint32_t U;
static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL " __VA_ARGS__); printf("\n"); ++fails; } } while (0)

static Dsv41Engine e;
static Dsv41EngineText x;
static Dsv41Serve sv;
static Dsv41EngramSpec spec[2];
static U lut[129280];
static float *rot, *rot_yarn;
enum { NREQ = 8, POOL = 2048, MPR = 64 };
static U bt_full[NREQ * 2][MPR], bt_swa[NREQ * 2][MPR];

/* ground truth: requests 2 and 7 share their first 160 tokens (radix prefix hit for 7) */
static const U plen[NREQ] = {40, 150, 300, 17, 96, 200, 33, 230}, gen[NREQ] = {30, 41, 25, 60, 12, 35, 50, 28};
static U truth(U q, U p) {
    const U g = (q == 7 && p < 160) ? 2 : q;
    return (g * 7919u + p * 104729u + (p >> 3) * 31u) % 129000u;
}
static U out[NREQ][128], nout[NREQ], done[NREQ];
extern int sched_preempt_req(void *s, uint32_t slot_idx);

static void emit(void *ctx, uint64_t id, U t, int last) {
    (void)ctx;
    const U q = (U)id - 1000;
    if (q >= NREQ || nout[q] >= 128) { ++fails; return; }
    out[q][nout[q]++] = t;
    if (last) done[q]++;
}

static int mutate;   /* SERVE_MUTATE=1: the model is wrong once for request 3: the test must fail */
/* request index from its prompt's first token (request ids differ between the core and HTTP tests) */
static U req_of(const Dsv41TextState *st) {
    const U slot = (U)(st - sv.st), t0 = sv.tok[slot] ? sv.tok[slot][0] : ~0u;
    for (U q = 0; q < NREQ; ++q) if (truth(q, 0) == t0 && sv.reqs[slot].prompt_len == plen[q]) return q;   /* prompt lengths are distinct */
    return ~0u;
}

/* the simulated device: target head = ground truth; DSpark predictions right except every 7th */
static int device(void *ctx, Dsv41Engine *en, Dsv41EngineText *xx) {
    (void)ctx;
    const Dsv41TextBatch *t = &xx->t;
    for (int r = 0; r < en->n_rank; ++r) {
        U *top = dsv41_engine_buf(en, r, B_TOP_IDS), *dk = dsv41_engine_buf(en, r, B_DKEEP), *dn = dsv41_engine_buf(en, r, B_DNEXT);
        for (U j = 0; j < t->batch; ++j) {
            const Dsv41DraftRun *run = &t->wire.runs[j];
            const U q = req_of(t->live[j]), p0 = t->before[j].position;
            if (xx->seed_head) top[j] = truth(q, p0 + run->width);   /* compact: one top per run end */
            else for (U h = 0; h < run->width; ++h) top[run->first + h] = truth(q, p0 + h + 1) + (mutate && q == 3 && p0 + h + 1 == 50);
            if (j<t->verifies) {
                U keep = 1;
                while (keep < run->width && t->tokens[run->first + keep] == top[run->first + keep - 1]) keep++;
                dk[j] = keep;
                dn[6 * j] = top[run->first + keep - 1];
                for (U k = 1; k < 6; ++k) {
                    const U pos = p0 + keep + k;
                    dn[6 * j + k] = truth(q, pos) + ((pos + q) % 7 == 0);
                }
            }
        }
        *(U *)dsv41_engine_buf(en, r, B_LAMPORT_ERR) = 0;
        *(U *)dsv41_engine_buf(en, r, B_DERR) = 0;
    }
    return 0;
}

static void fill(uint8_t *dummy) {
    static Dsv41WRef W[PL_LAYERS + 4][W_COUNT];
    static Dsv41IndexTile tiles[1 << 16];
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
            b->csr[c].indptr_prefix = d; b->csr[c].indices_prefix = d; b->csr[c].indptr_extend = d; b->csr[c].indices_extend = d;
        }
        for (int c = 0; c < 2; ++c) { b->csa2[c].emit = d; b->csa2[c].tail = d; }
        for (int i = 0; i < B_COUNT; ++i) if (!e.arena.size[i]) b->ext[i] = d;
        void **wp = (void **)&x.d[r].weights;
        for (size_t i = 0; i < sizeof x.d[r].weights / sizeof(void *); ++i) wp[i] = dummy;
        for (int i = 0; i < 3; ++i) { x.d[r].kv[i] = d + 4096u * i; x.d[r].ks[i] = d + 4096u * i + 2048; }
        for (int l = 0; l < 2; ++l) { x.g[r].table_w[l] = d; x.g[r].table_s[l] = d; x.g[r].gw[l] = d; }
        Dsv41IndexSetup *in = &x.in[r];
        memset(in, 0, sizeof *in);
        in->pages = POOL; in->tiles = tiles; in->tile_count = 1 << 16; in->words = 1000000;
        in->candidates = (void *)0x500000000000ull; in->candidate_count = 1 << 20;
        for (int j = 0; j < 4; ++j) { in->index_k[j] = 0x330000000000ull + j * 0x100000000ull; in->index_ks[j] = in->index_k[j] + 0x80000000; }
        in->rot = rot_yarn; in->rot_rows = e.max_pos;   /* CPU mirror of rot[1] (YaRN); text uses the plain table */
        x.out[r] = aligned_alloc(64, (sizeof(Dsv41IndexBound) + 63) & ~(size_t)63);
        memset(x.out[r], 0, sizeof(Dsv41IndexBound));
        x.wire[r] = aligned_alloc(64, (sizeof(Dsv41TextWire) + 63) & ~(size_t)63);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s ENGRAM_LUT BLOB_DIR...\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(lut, sizeof lut, 1, f) != 1) { printf("no LUT\nSERVE_FAIL\n"); return 1; }
    fclose(f);
    const char *why = "";
    if (dsv41_engine_init(&e, EN_RANKS, 96, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_SEED_HEAD, 4096, (const char *const *)argv + 2, 1, &why)) {
        printf("engine init: %s\nSERVE_FAIL\n", why); return 1;
    }
    rot = malloc(4096ull * 64 * sizeof(float)); rot_yarn = malloc(4096ull * 64 * sizeof(float));
    dsv41_rope_table(rot, 4096, 0); dsv41_rope_table(rot_yarn, 4096, 1);
    uint8_t *dummy = aligned_alloc(4096, 1 << 20);
    memset(dummy, 0, 1 << 20);
    fill(dummy);
    if (dsv41_engram_init_spec(1, 2, spec) || dsv41_engram_init_spec(14, 2, spec + 1)) { printf("engram spec\n"); return 1; }
    const Dsv41TextConfig cfg = {lut, spec, rot, 4096, 0, 0};
    if (dsv41_serve_init(&sv, &e, &x, &cfg, NREQ * 2, MPR, POOL, &bt_full[0][0], &bt_swa[0][0], 129200, &why)) {
        printf("serve init: %s\nSERVE_FAIL\n", why); return 1;
    }
    sv.wait = device; sv.emit = emit;
    mutate = getenv("SERVE_MUTATE") != NULL;
    /* 7 requests now; request 7 (shares request 2's first 160 tokens) after request 2 has finished prefill */
    static U prompt[NREQ][512];
    for (U q = 0; q < NREQ; ++q) for (U p = 0; p < plen[q]; ++p) prompt[q][p] = truth(q, p);
    {   /* refused before any side effect: NULL prompt, token past the vocabulary, too long for the block table */
        const U bad_tok[2] = {5, SV_VOCAB};
        CHECK(dsv41_serve_submit(&sv, 999, NULL, 4, 4) < 0, "NULL prompt accepted");
        CHECK(dsv41_serve_submit(&sv, 999, bad_tok, 2, 4) < 0, "token %u accepted", SV_VOCAB);
        CHECK(dsv41_serve_submit(&sv, 999, prompt[0], plen[0], SV_PAGE * MPR) < 0, "request past the block table accepted");
        const uint32_t *sc = (const uint32_t *)sv.sched;
        CHECK(!sc[16] && !sc[17], "refused submit left a request in the scheduler");
    }
    for (U q = 0; q < 7; ++q) CHECK(dsv41_serve_submit(&sv, 1000 + q, prompt[q], plen[q], gen[q]) >= 0, "submit %u", q);
    int it = 0, late = 0, preempted[2] = {0, 0};
    for (; it < 2000; ++it) {
        if (!late && sv.reqs[2].state != SV_WAITING && sv.reqs[2].state != SV_PREFILLING && sv.reqs[2].req_id == 1002) {
            CHECK(dsv41_serve_submit(&sv, 1007, prompt[7], plen[7], gen[7]) >= 0, "submit 7");
            late = 1;
        }
        for (U q = 0; q < 2; ++q) {
            const U target = q ? 3 : 0, when = q ? 10 : 1;
            for (U sl = 0; sl < sv.max_reqs; ++sl)
                if (sv.tok[sl] && sv.reqs[sl].req_id == 1000 + target && sv.emitted[sl] >= when && !preempted[q] &&
                    sv.reqs[sl].state == SV_DECODING) {
                    CHECK(sched_preempt_req(sv.sched, sl) >= 0, "preempt request %u", target);
                    preempted[q] = 1;
                }
        }
        const int rc = dsv41_serve_iteration(&sv, &why);
        if (rc < 0) { printf("  iteration %d: %s\n", it, why); ++fails; break; }
        if (!rc && late) break;
    }
    U wrong = 0, total = 0;
    for (U q = 0; q < NREQ; ++q) {
        U bad = nout[q] != gen[q] || done[q] != 1;
        for (U g = 0; g < nout[q] && g < gen[q]; ++g) bad += out[q][g] != truth(q, plen[q] + g);
        CHECK(!bad, "request %u: %u of %u tokens, done %u, mismatches", q, nout[q], gen[q], done[q]);
        wrong += bad != 0; total += nout[q];
    }
    printf("serve: %d iterations, %llu steps (%llu seed, %llu verify), %llu rows, %u tokens, acceptance %.2f per verify, radix resumes %llu\n",
           it, (unsigned long long)sv.steps, (unsigned long long)sv.seed_steps, (unsigned long long)sv.verify_steps,
           (unsigned long long)sv.rows, total, sv.verify_runs ? (double)sv.accepted / sv.verify_runs : 0.0,
           (unsigned long long)sv.radix_resumes);
    CHECK(sv.mixed_steps > 0, "no mixed step");
    CHECK(sv.radix_resumes >= 1, "request 7 did not resume from the radix prefix");
    CHECK(preempted[0] && preempted[1], "preemptions not exercised (%d %d)", preempted[0], preempted[1]);
    {   /* AgentX synthetic acceptance: mean 4.05 at width 6, clipped to the width, deterministic */
        double sum = 0; U clip = 0, det = 1;
        for (U i = 0; i < 1u << 20; ++i) {
            const U k = dsv41_synthetic405(7, i >> 10, i & 1023, 6);
            sum += k;
            clip |= dsv41_synthetic405(7, i, 3, 2) != 2 || dsv41_synthetic405(7, i, 3, 1) != 1;
            det &= k == dsv41_synthetic405(7, i >> 10, i & 1023, 6) && (k == 4 || k == 5);
        }
        const double mean = sum / (1u << 20);
        printf("synthetic 4.05: mean %.4f over 2^20 draws\n", mean);
        CHECK(mean > 4.045 && mean < 4.055 && !clip && det, "synthetic acceptance mean %.4f clip %u det %u", mean, clip, det);
        CHECK(!sv.synthetic_405, "synthetic acceptance on by default");
    }
    printf(fails ? "SERVE_FAIL (%d)\n" : "SERVE_OK\n", fails);
    return fails != 0;
}
