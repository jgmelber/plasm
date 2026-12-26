/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * CPU test of the E3-X step executor on the fake kfd runtime (nothing runs on a GPU).
 * Checks: blob headers vs table, arena init (inboxes armed, counters zero), RoPE tables vs a float64
 * reference of the model's precompute_freqs_cis, and for every step size: one enqueue per launch and
 * rank with a non-zero grid, in plan order per GPU, with the rank's own code copy, kernarg block, LDS
 * and grid; launches with grid 0 (unbuilt hooks, empty CSA2) are never enqueued.
 *   test_engine BLOB_DIR...
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsv41_engine.h"
#include "fake_kfd.h"
extern void kfd_mgpu_enqueue_sys(int, void *, void *, uint32_t, uint32_t, uint32_t);

static int fails;
static unsigned early_seen;   /* steps checked with DSV41_EARLY_KICK */
static void *pre_code = (void *)0x1234;
static uint32_t pre_calls;
static uint32_t pre_hook(void *ctx) {   /* like dsv41_kv_xfer_flush: one SYSTEM packet per GPU */
    Dsv41Engine *e = ctx;
    for (int g = 0; g < e->n_gpu; ++g) kfd_mgpu_enqueue_sys(g, pre_code, NULL, 256, 256, 0);
    ++pre_calls;
    return (uint32_t)e->n_gpu;
}
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL " __VA_ARGS__); printf("\n"); ++fails; } } while (0)

static double rope_ref(uint32_t p, int j, int yarn, int sn) {
    const int dim = 64;
    const double base = yarn ? 160000.0 : 10000.0;
    double f = 1.0 / pow(base, (double)(2 * j) / dim);
    if (yarn) {
        const double cd32 = dim * log(65536.0 / (32.0 * 2 * 3.14159265358979323846)) / (2 * log(base));
        const double cd1 = dim * log(65536.0 / (1.0 * 2 * 3.14159265358979323846)) / (2 * log(base));
        const int low = (int)fmax(floor(cd32), 0), high = (int)fmin(ceil(cd1), dim - 1);
        double ramp = (j - low) / fmax(high - low, 1e-3);
        ramp = ramp < 0 ? 0 : ramp > 1 ? 1 : ramp;
        f = f / 16.0 * ramp + f * (1 - ramp);
    }
    return sn ? sin(p * f) : cos(p * f);
}

static int check_rope(const Dsv41Engine *e) {
    int bad = 0;
    double worst[2] = {0, 0};
    for (int t = 0; t < 2; ++t)
        for (int r = 0; r < e->n_rank; ++r)
            for (uint32_t p = 0; p < e->max_pos; p += (p < 4096 ? 1 : 997))
                for (int j = 0; j < 32; ++j)
                    for (int s = 0; s < 2; ++s) {
                        /* float32 phase p * f: error grows ~ p * 2^-24; allow 64 ulp of the phase */
                        const double tol = 1e-6 + 64.0 * p * 6e-8;
                        const double d = fabs(e->rot[r][t][((size_t)p * 32 + j) * 2 + s] - rope_ref(p, j, t, s));
                        if (d > worst[t]) worst[t] = d;
                        if (d > tol) ++bad;
                    }
    printf("rope: worst |diff| theta1e4 %.2e, yarn %.2e, over tolerance %d\n", worst[0], worst[1], bad);
    /* YaRN must differ from plain theta 1.6e5 on the slow dims (j >= high) */
    const double plain = cos(100000.0 * (1.0 / pow(160000.0, 62.0 / 64)));
    CHECK(e->max_pos <= 100000 || fabs(e->rot[0][1][((size_t)100000 * 32 + 31) * 2] - plain) > 1e-3, "YaRN table equals plain RoPE");
    return bad;
}

static void fill_bind(Dsv41Engine *e, uint8_t *dummy) {
    static Dsv41WRef W[PL_LAYERS + 1][W_COUNT];
    const uint64_t d = (uint64_t)(uintptr_t)dummy;
    for (int L = 0; L <= PL_LAYERS; ++L)
        for (int k = 0; k < W_COUNT; ++k) W[L][k] = (Dsv41WRef){d, d + 64, d + 128, d + 192};
    for (int r = 0; r < e->n_rank; ++r) {
        Dsv41Bind *b = &e->bind[r];
        b->w = (const Dsv41WRef (*)[W_COUNT])W;
        for (int L = 0; L < PL_LAYERS; ++L) {
            Dsv41Pool *p = &b->pool[L];
            p->swa_kv = d; p->swa_sc = d; p->comp_kv = d; p->comp_sc = d; p->prev_v = d; p->prev_g = d;
        }
        for (int c = 0; c < 3; ++c) {
            b->csr[c].indptr_prefix = d; b->csr[c].indices_prefix = d;
            b->csr[c].indptr_extend = d; b->csr[c].indices_extend = d;
        }
        for (int c = 0; c < 2; ++c) { b->csa2[c].emit = d; b->csa2[c].tail = d; }
        for (int i = 0; i < B_COUNT; ++i) if (!e->arena.size[i]) b->ext[i] = d;
    }
}

/* the code a launch must run, from the test's own rules: KV4 for attention / CSA2 of compressed layers 2..39, seam
 * groups by M, else big or base */
static void *want_code(const Dsv41Engine *e, const Dsv41Launch *l, int gpu) {
    const int k = l->kernel;
    if (dsv41_kernel_has_tg1(k)) {
        const uint32_t t = dsv41_launch_seam_tg(l);
        if (t != 4) return (t == 1 ? e->kern_tg1 : t == 2 ? e->kern_tg2 : e->kern_tg16)[k].code[gpu];
    }
    if (dsv41_kv4() && (k == K_ATTN || k == K_CSA2) && l->layer >= 2 && l->layer < 40 && dsv41_layer_ratio(l->layer))
        return e->kern_kv4[k].code[gpu];
    return dsv41_launch_big(l) ? e->kern_big[k].code[gpu] : e->kern[k].code[gpu];
}

static int step_and_check(Dsv41Engine *e, uint32_t M, uint32_t n_emit2, uint32_t n_tail2, uint32_t n_emit1,
                          uint32_t first, uint32_t last) {
    const char *why = "";
    for (int r = 0; r < e->n_rank; ++r) {
        e->bind[r].csa2[0].n_emit = n_emit2; e->bind[r].csa2[0].n_tails = n_tail2;
        e->bind[r].csa2[1].n_emit = n_emit1; e->bind[r].csa2[1].n_tails = 0;
    }
    const uint32_t before = fake_n, kicks = fake_kicks;
    const char *ek = getenv("DSV41_EARLY_KICK");
    const uint32_t early = ek ? (uint32_t)atoi(ek) : 0;
    uint32_t expect_at_kick = UINT32_MAX;   /* packets of launches [first, first + early) */
    if (dsv41_engine_step_range(e, M, first, last, &why)) { printf("  step M=%u failed: %s\n", M, why); return ++fails, -1; }
    if (last > e->plan[0].n) last = e->plan[0].n;
    const Dsv41Plan *p = &e->plan[0];
    uint32_t pos[EN_RANKS] = {0}, expect = 0, csa2_seen = 0;
    int seen_gpu[EN_RANKS] = {0};
    for (int r = 0; r < e->n_rank; ++r) pos[r] = before;
    for (uint32_t i = first; i < last; ++i) {
        const Dsv41Launch *l = &p->l[i];
        if (early && i == first + early) expect_at_kick = expect;
        for (int r = 0; r < e->n_rank; ++r) {
            const uint32_t g = e->grid[r][i];
            const int gpu = dsv41_engine_gpu(e, r);
            if (l->kernel == K_CSA2) {
                const uint32_t want = dsv41_layer_ratio(l->layer) == 2 ? n_emit2 + n_tail2 : n_emit1;
                CHECK(g == want, "M=%u launch %u CSA2 grid %u, want %u", M, i, g, want);
                ++csa2_seen;
            }
            if (!g || !want_code(e, l, gpu)) continue;
            ++expect;
            /* next enqueue of this GPU in the log: launch-major, rank-minor per queue */
            while (pos[gpu] < fake_n && fake_log[pos[gpu]].gpu != gpu) ++pos[gpu];
            if (pos[gpu] >= fake_n) { CHECK(0, "M=%u launch %u rank %d never enqueued", M, i, r); continue; }
            const FakeEnq *q = &fake_log[pos[gpu]++];
            CHECK((q->sys == 1) == !seen_gpu[gpu], "M=%u launch %u rank %d: SYSTEM acquire only on the first packet of a GPU", M, i, r);
            CHECK(e->overlap || q->sys != 2, "M=%u launch %u rank %d: barrier dropped with overlap off", M, i, r);
            seen_gpu[gpu] = 1;
            CHECK(q->desc == want_code(e, l, gpu), "M=%u launch %u rank %d: wrong code copy", M, i, r);
            CHECK(q->karg == e->kargs[r] + e->off[r][i], "M=%u launch %u rank %d: wrong kernarg block", M, i, r);
            CHECK(q->grid_x == g * l->block && q->block_x == l->block, "M=%u launch %u rank %d: grid %u block %u", M, i, r, q->grid_x, q->block_x);
            CHECK(q->lds == dsv41_kernels[l->kernel].lds, "M=%u launch %u rank %d: LDS %u", M, i, r, q->lds);
        }
    }
    CHECK(fake_n - before == expect, "M=%u enqueued %u, want %u", M, fake_n - before, expect);
    CHECK(e->last_enqueued == expect, "M=%u last_enqueued", M);
    if (expect_at_kick == UINT32_MAX) CHECK(fake_kicks == kicks + 1, "M=%u doorbell not rung once after the step", M);
    else {
        CHECK(fake_kicks == kicks + 2, "M=%u early kick: %u kicks, want 2", M, fake_kicks - kicks);
        CHECK(fake_kick_n[kicks % 64] - before == expect_at_kick, "M=%u early kick after %u packets, want %u", M,
              fake_kick_n[kicks % 64] - before, expect_at_kick);
        CHECK(fake_kick_n[(kicks + 1) % 64] == fake_n, "M=%u final kick before the last packet", M);
        early_seen++;
    }
    printf("gpus %d range [%u,%u) step M=%-3u launches %u enqueued %u skipped %u unbuilt/rank %u csa2 %u\n", e->n_gpu, first, last, M, p->n, e->last_enqueued,
           e->last_skipped, e->last_unbuilt, csa2_seen / e->n_rank);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s BLOB_DIR...\n", argv[0]); return 2; }
    static Dsv41Engine e;
    const char *why = "";
    const uint32_t max_m = 96, max_pos = 1u << 17;
    const char *spush = getenv("DSV41_SEAM_PUSH");
    const int seam_push = spush && !strcmp(spush, "1");
    if (seam_push) { dsv41_engine_use_seam_push(1); printf("seam push builds\n"); }
    const char *s16 = getenv("DSV41_SEAM_TG16");
    const int seam_tg16 = s16 && !strcmp(s16, "1");
    if (seam_tg16) { dsv41_kernels_use_seam_tg16(1); printf("seam tg16 (prefill) on\n"); }
    const char *s4 = getenv("DSV41_KV4");
    const int kv4 = s4 && !strcmp(s4, "1");
    if (kv4) { dsv41_kernels_use_kv4(1); printf("kv4 (FP4 compressed pools) on\n"); }
    if (dsv41_engine_init(&e, EN_RANKS, max_m, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE, max_pos,
                          (const char *const *)argv + 1, 1, &why)) {
        printf("init failed: %s\nENGINE_FAIL\n", why);
        return 1;
    }
    int loaded = 0;
    for (int k = 0; k < K_COUNT; ++k) loaded += e.kern[k].code[0] != NULL;
    if (seam_push) {   /* the seam family came from the *_push.bin blobs (the code bytes are the push build's) */
        CHECK(e.kern[K_HC_SEAM].code[0] && e.kern[K_HC_POST].code[0] && e.kern[K_HC_MIX].code[0], "seam push blobs not loaded");
        printf("seam push blobs loaded: tg1 %d tg2 %d tg16 %d\n", e.kern_tg1[K_HC_SEAM].code[0] != NULL, e.kern_tg2[K_HC_SEAM].code[0] != NULL,
               e.kern_tg16[K_HC_SEAM].code[0] != NULL);
    }
    if (seam_tg16) {   /* the prefill seam (all three seam ids) from *_tg16_push.bin; never without push */
        CHECK(e.kern_tg16[K_HC_SEAM].code[0] && e.kern_tg16[K_HC_POST].code[0] && e.kern_tg16[K_HC_MIX].code[0] && e.kern_tg16[K_HC_SEAM].lds == PL_SEAM_TG16_LDS,
              "seam tg16 blob not loaded");
        CHECK(seam_push, "seam tg16 without push");
        Dsv41Launch l16 = {0};
        l16.kernel = K_HC_SEAM; l16.M = PL_SEAM_TG16_MIN_M + 1;
        Dsv41Launch l96 = l16; l96.M = PL_SEAM_TG16_MIN_M;
        Dsv41Launch lg = l16; lg.kernel = K_GEMM_M6;
        CHECK(dsv41_launch_tg16(&l16) && !dsv41_launch_tg16(&l96) && !dsv41_launch_tg16(&lg) && dsv41_seam_groups(1024) == 64, "seam tg16 selection");
    }
    if (kv4) {   /* attention and CSA2 of the compressed layers from *_kv4.bin, same LDS and kernargs */
        CHECK(e.kern_kv4[K_ATTN].code[0] && e.kern_kv4[K_CSA2].code[0] && e.kern_kv4[K_ATTN].lds == dsv41_kernels[K_ATTN].lds &&
              e.kern_kv4[K_ATTN].code[0] != e.kern[K_ATTN].code[0], "kv4 blobs not loaded");
        Dsv41Launch a = {0};
        a.kernel = K_ATTN;
        int sel = 0, want = 0;
        for (int L = 0; L < 43; ++L) { a.layer = L; sel += dsv41_launch_kv4(&a); want += L < 40 && dsv41_layer_ratio(L) != 0; }
        Dsv41Launch g = a; g.kernel = K_GEMM_M6; g.layer = 2;
        Dsv41Launch c = a; c.kernel = K_CSA2; c.layer = 2;
        CHECK(sel == want && want == 38 && !dsv41_launch_kv4(&g) && dsv41_launch_kv4(&c), "kv4 selection (%d of %d layers)", sel, want);
        printf("kv4 blobs loaded: attn + csa2, %d attention layers on FP4\n", sel);
    } else CHECK(!e.kern_kv4[K_ATTN].code[0] && !e.kern_kv4[K_CSA2].code[0], "kv4 blob loaded with kv4 off");
    printf("kernels loaded %d of %d, arena %.2f MB/rank, device bytes/rank %.1f MB\n", loaded, K_COUNT,
           e.arena.total / 1e6, fake_bytes[0] / 1e6);
    /* arena init */
    for (int r = 0; r < EN_RANKS; ++r) {
        const uint32_t *ib = dsv41_engine_buf(&e, r, B_INBOX0 + 2);
        CHECK(ib && ib[0] == 0x80008000u && ib[e.arena.size[B_INBOX0 + 2] / 4 - 1] == 0x80008000u, "rank %d inbox not armed", r);
        const uint32_t *cn = dsv41_engine_buf(&e, r, B_COUNTERS);
        int nz = 0;
        for (int i = 0; i < 1024; ++i) nz |= cn[i] != 0;
        CHECK(!nz, "rank %d counters not zero", r);
        const uint32_t *hp = dsv41_engine_buf(&e, r, B_HC_PART);
        int bad = 0;
        for (uint64_t i = 0; i < e.arena.size[B_HC_PART] / 4; ++i) bad |= hp[i] != 0xffffffffu;
        CHECK(!bad, "rank %d seam part slots not armed", r);
        CHECK(e.bind[r].arena_va[(r + 1) % 4] == (uint64_t)(uintptr_t)e.arena_va[(r + 1) % 4], "peer map");
        CHECK(e.first_coef[r][0] == 1.f && e.first_coef[r][5] == 1.f && e.first_coef[r][1] == 0.f, "first coef");
    }
    CHECK(check_rope(&e) == 0, "RoPE tables");
    uint8_t *dummy = aligned_alloc(4096, 1 << 20);
    fill_bind(&e, dummy);
    const uint32_t A = 0, Z = PL_MAX_LAUNCH;
    step_and_check(&e, 1, 0, 1, 1, A, Z);
    step_and_check(&e, 16, 8, 0, 16, A, Z);
    step_and_check(&e, 16, 0, 0, 0, A, Z);       /* no compression this step: CSA2 skipped */
    step_and_check(&e, 96, 48, 0, 96, A, Z);
    step_and_check(&e, 7, 3, 1, 7, A, Z);
    step_and_check(&e, 4, 2, 0, 4, 3, 11);       /* layer-0 attention only (the GPU engine smoke range) */
    /* guards: M above capacity, CSA2 table longer than the step */
    CHECK(dsv41_engine_step(&e, 97, &why) != 0, "M=97 accepted");
    for (int r = 0; r < EN_RANKS; ++r) e.bind[r].csa2[0].n_emit = 50, e.bind[r].csa2[0].n_tails = 50;
    CHECK(dsv41_engine_step(&e, 96, &why) != 0, "CSA2 tables of 100 rows accepted at M=96");
    for (int r = 0; r < EN_RANKS; ++r) e.bind[r].csa2[0].n_emit = 48, e.bind[r].csa2[0].n_tails = 0;
    e.allow_missing = 0;   /* GPU mode: unbuilt launches must stop the step before any enqueue */
    const uint32_t n0 = fake_n;
    CHECK(dsv41_engine_step(&e, 96, &why) != 0 && fake_n == n0, "GPU mode ran a step with unbuilt launches");
    e.allow_missing = 1;
    /* GPU mode on a fully built range is allowed: layer-0 attention [3, 11) */
    e.allow_missing = 0;
    for (int r = 0; r < EN_RANKS; ++r) e.bind[r].csa2[0].n_emit = 0;
    CHECK(dsv41_engine_step_range(&e, 4, 3, 11, &why) == 0, "GPU mode refused the built layer-0 range: %s", why);
    /* overlap mode: barrier-free packets only where no hazard exists against everything since the last
     * barrier (independent recheck with buffer sets that include the read-modify-write reads) */
    {
        for (int r = 0; r < EN_RANKS; ++r) { e.bind[r].csa2[0].n_emit = 8; e.bind[r].csa2[0].n_tails = 0; e.bind[r].csa2[1].n_emit = 16; }
        e.overlap = 1;
        const int keep_missing = e.allow_missing;
        e.allow_missing = 1;   /* whole step: unbuilt launches are skipped in fake mode */
        const uint32_t n1 = fake_n;
        CHECK(dsv41_engine_step(&e, 16, &why) == 0, "overlap step failed: %s", why);
        uint32_t nobar = 0, hazards = 0, pkt = n1;
        uint8_t rdset[B_COUNT] = {0}, wrset[B_COUNT] = {0};
        const Dsv41Plan *p = &e.plan[0];
        for (uint32_t i = 0; i < p->n; ++i) {
            if (!e.grid[0][i] || !e.kern[p->l[i].kernel].code[0]) continue;
            while (pkt < fake_n && fake_log[pkt].gpu != 0) ++pkt;
            const int nb = fake_log[pkt++].sys == 2;
            const Dsv41Launch *l = &p->l[i];
            uint8_t W[B_COUNT] = {0}, R[B_COUNT] = {0};
            for (int j = 0; j < l->n_wr; ++j) W[l->wr[j]] = 1;
            for (int j = 0; j < l->n_rd; ++j) {
                const int b = l->rd[j];
                const int rmw = b == B_COUNTERS || b == B_INBOX0 || b == B_INBOX1 || b == B_INBOX2 || ((l->zrd >> j) & 1);
                (rmw ? W : R)[b] = 1;
            }
            if (nb) {
                ++nobar;
                for (int b = 0; b < B_COUNT; ++b) hazards += (R[b] && wrset[b]) || (W[b] && (wrset[b] || rdset[b]));
            } else memset(rdset, 0, sizeof rdset), memset(wrset, 0, sizeof wrset);
            for (int b = 0; b < B_COUNT; ++b) { rdset[b] |= R[b]; wrset[b] |= W[b]; }
        }
        CHECK(hazards == 0, "overlap: %u hazards on barrier-free packets", hazards);
        CHECK(nobar > 0 && nobar + e.last_barriers == e.last_enqueued / EN_RANKS, "overlap: barrier count %u + %u vs %u", nobar, e.last_barriers, e.last_enqueued / EN_RANKS);
        printf("overlap M=16: %u packets/GPU, %u barriers, %u overlapped, hazards %u\n", e.last_enqueued / EN_RANKS, e.last_barriers, nobar, hazards);
        e.overlap = 0;
        e.allow_missing = keep_missing;
        for (int r = 0; r < EN_RANKS; ++r) e.bind[r].csa2[0].n_emit = 0, e.bind[r].csa2[1].n_emit = 0;
    }
    /* pre-step hook (KV copies): runs once, after the checks, before the first step packet of every GPU */
    {
        e.pre_step = pre_hook; e.pre_step_ctx = &e;
        const int keep_missing = e.allow_missing;
        e.allow_missing = 1;
        const uint32_t n1 = fake_n, c1 = pre_calls;
        CHECK(dsv41_engine_step(&e, 16, &why) == 0, "step with pre hook: %s", why);
        int first_is_pre[EN_RANKS] = {0}, seen[EN_RANKS] = {0}, pre_after = 0;
        for (uint32_t i = n1; i < fake_n; ++i) {
            const int g = fake_log[i].gpu;
            if (!seen[g]) first_is_pre[g] = fake_log[i].desc == pre_code;
            else pre_after |= fake_log[i].desc == pre_code;
            seen[g] = 1;
        }
        CHECK(pre_calls == c1 + 1 && first_is_pre[0] && first_is_pre[1] && first_is_pre[2] && first_is_pre[3] && !pre_after,
              "pre-step packets must come first on every GPU, once");
        /* a refused step must not call the hook */
        const uint32_t c2 = pre_calls;
        CHECK(dsv41_engine_step(&e, 97, &why) != 0 && pre_calls == c2, "hook ran for a refused step");
        printf("pre-step hook: first on all 4 GPUs, once per step: %s\n", pre_calls == c2 ? "PASS" : "FAIL");
        e.pre_step = NULL;
        e.allow_missing = keep_missing;
    }
    /* ranks disagreeing on a grid (CSA2 table of rank 1 differs) are refused in every mode */
    {
        const uint32_t n1 = fake_n;
        for (int r = 0; r < EN_RANKS; ++r) e.bind[r].csa2[0].n_emit = 2;
        e.bind[1].csa2[0].n_emit = 1;
        int rc = dsv41_engine_step(&e, 16, &why);
        CHECK(rc != 0 && fake_n == n1, "ranks with different CSA2 grids accepted");
        printf("mutation rank 1 CSA2 grid differs: %s (%s)\n", rc ? "caught PASS" : "missed FAIL", why);
        for (int r = 0; r < EN_RANKS; ++r) e.bind[r].csa2[0].n_emit = 0;
    }
    /* GPU mode: an active launch whose blob is not loaded is refused before any enqueue */
    {
        void *keep = e.kern[K_ATTN].code[2];
        e.kern[K_ATTN].code[2] = NULL;
        const uint32_t n1 = fake_n;
        int rc = dsv41_engine_step_range(&e, 4, 3, 11, &why);
        CHECK(rc != 0 && fake_n == n1, "GPU mode ran attention without its blob on GPU 2");
        printf("mutation attention blob missing on GPU 2: %s (%s)\n", rc ? "caught PASS" : "missed FAIL", why);
        e.kern[K_ATTN].code[2] = keep;
    }
    e.allow_missing = 1;
    dsv41_engine_fini(&e);
    /* one GPU, four virtual ranks: every enqueue on GPU 0, launch-major */
    static Dsv41Engine e1;
    if (dsv41_engine_init(&e1, 1, max_m, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE, 4096,
                          (const char *const *)argv + 1, 1, &why)) { printf("init(1) failed: %s\n", why); ++fails; }
    else {
        fill_bind(&e1, dummy);
        const uint32_t n0 = fake_n;
        step_and_check(&e1, 4, 2, 0, 4, 3, 11);
        int other = 0;
        for (uint32_t i = n0; i < fake_n; ++i) other |= fake_log[i].gpu != 0;
        CHECK(!other, "virtual ranks enqueued on a GPU other than 0");
        /* a whole step of 4 ranks is 2464 packets on one queue: more than half the ring, refused */
        const uint32_t n1 = fake_n;
        CHECK(dsv41_engine_step(&e1, 16, &why) != 0 && fake_n == n1, "one GPU accepted a whole 4-rank step");
        dsv41_engine_fini(&e1);
    }
    free(dummy);
    if (getenv("DSV41_EARLY_KICK")) {
        CHECK(early_seen >= 5, "DSV41_EARLY_KICK set but only %u steps had an early kick", early_seen);
        printf("early kick checked on %u steps\n", early_seen);
    }
    printf(fails ? "ENGINE_FAIL (%d)\n" : "ENGINE_OK\n", fails);
    return fails != 0;
}
