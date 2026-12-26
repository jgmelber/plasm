/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * E3-K kernarg builder check (CPU only).
 *
 * For every flag set, M = 1..96 and each rank: build the plan's kernargs against a synthetic address
 * map, decode each block, and check every pointer range [p, p + extent):
 *  - lies inside one region (arena buffer of some rank, external input, pool, CSR, constant, weight)
 *  - an arena buffer of this rank must be declared by the launch (rd or wr), so the planner's
 *    dependency checks cover every real access
 *  - a peer rank's arena is touched only by pushes, only in its inbox, only in sub-slot `rank`
 *  - weights must be the launch's own (layer, id) entry and the right size
 *  - scalar fields agree with the launch (M, N, K, groups, K slices, slot)
 * Mutations of the plan / arena must be caught.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsv41_kargs.h"
#include "dsv41_kargs_abi.h"

enum { R_ARENA, R_EXT, R_POOL, R_CSR, R_CONST, R_W };
typedef struct { uint64_t lo, hi; int kind, rank, id, layer; } Region;
static Region reg[8192];
static int nreg;
static void add(uint64_t lo, uint64_t n, int kind, int rank, int id, int layer) {
    reg[nreg++] = (Region){lo, lo + n, kind, rank, id, layer};
}

#define ARENA_BASE 0x100000000000ull
#define EXT_BASE   0x200000000000ull
#define W_BASE     0x300000000000ull
#define MAXPOS     8192u
#define POOL_ROWS  4096u

static Dsv41Arena A;
static Dsv41Bind  Bd;
static Dsv41WRef  W[PL_LAYERS + 1][W_COUNT];
static uint64_t   Wsize[W_COUNT][4];
static uint32_t   GRID[PL_MAX_LAUNCH];
static uint64_t wsz(int L, int k, int j) {
    if (k == W_COMP) {
        if (L >= PL_LAYERS || !dsv41_layer_owner(L)) return 0;
        const uint64_t G = dsv41_layer_ratio(L) == 2 ? 2 : 1;
        return j == 0 ? G * 512 * 5120 : j == 1 ? G * 16 * 160 : j == 2 ? 1024 : 0;
    }
    return Wsize[k][j];
}
static Dsv41Plan  P;
static uint8_t    K[1u << 20];
static uint32_t   OFF[PL_MAX_LAUNCH];

static void wsizes(void) {
    static const uint32_t g[W_COUNT][3] = {   /* G, N, K for GEMM weights */
        [W_WQKV_A] = {1, 1792, 5120}, [W_WQ_B] = {1, 8192, 1280}, [W_WO_A] = {2, 1024, 4096},
        [W_WO_B] = {1, 5120, 2048},   [W_SH_GU] = {1, 1152, 5120}, [W_SH_DN] = {1, 5120, 640},
        [W_ENG_WKV] = {1, 25600, 6144}};
    for (int w = 0; w < W_COUNT; ++w)
        if (g[w][0]) { Wsize[w][0] = (uint64_t)g[w][0] * g[w][1] * g[w][2]; Wsize[w][1] = (uint64_t)g[w][0] * (g[w][1] / 32) * (g[w][2] / 32); }
    Wsize[W_HC_ATTN][0] = Wsize[W_HC_FFN][0] = 24ull * 20480 * 4;
    Wsize[W_HC_ATTN][1] = Wsize[W_HC_FFN][1] = 24 * 4;
    Wsize[W_HC_ATTN][2] = Wsize[W_HC_FFN][2] = 3 * 4;
    Wsize[W_HC_ATTN][3] = Wsize[W_HC_FFN][3] = Wsize[W_FINAL][3] = 5120 * 2;
    Wsize[W_QKV_NORMS][0] = 1280 * 2; Wsize[W_QKV_NORMS][1] = 512 * 2;
    Wsize[W_SINK][0] = 16 * 4;
    Wsize[W_ROUTER][0] = 384ull * 5120 * 2; Wsize[W_ROUTER][1] = 384 * 4;
    Wsize[W_MOE_GU][0] = Wsize[W_MOE_GU][2] = 384ull * 576 * 2560;
    Wsize[W_MOE_GU][1] = Wsize[W_MOE_GU][3] = 384ull * 576 * 160;
    Wsize[W_MOE_DN][0] = 384ull * 5120 * 320; Wsize[W_MOE_DN][1] = 384ull * 5120 * 20;
    Wsize[W_SH8_GU][0] = Wsize[W_SH8_GU][2] = 576ull * 5120; Wsize[W_SH8_GU][1] = Wsize[W_SH8_GU][3] = 18 * 160;
    Wsize[W_SH8_DN][0] = 5120ull * 640; Wsize[W_SH8_DN][1] = 160 * 20;
}

static void setup(int rank) {
    nreg = 0;
    memset(&Bd, 0, sizeof Bd);
    Bd.rank = rank;
    for (int r = 0; r < 4; ++r) {
        Bd.arena_va[r] = ARENA_BASE + (uint64_t)r * 0x10000000000ull;
        for (int b = 0; b < B_COUNT; ++b)
            if (A.size[b]) add(Bd.arena_va[r] + A.off[b], A.size[b], R_ARENA, r, b, -1);
    }
    uint64_t e = EXT_BASE;
    for (int b = 0; b < B_COUNT; ++b) {
        if (A.size[b]) continue;
        uint64_t n = 1u << 20;
        if (b == B_NONE || b == B_ROT) continue;
        Bd.ext[b] = e; add(e, n, R_EXT, -1, b, -1); e += n + 4096;
    }
    for (int t = 0; t < 2; ++t) { Bd.rot[t] = e; add(e, MAXPOS * 256ull, R_EXT, t, B_ROT, -1); e += MAXPOS * 256ull + 4096; }
    Bd.first_coef = e; add(e, 4ull * A.max_m * 24, R_CONST, -1, 0, -1); e += 1u << 20;
    Bd.zero_stream = e; add(e, 2ull * A.max_m * 4 * 5120, R_CONST, -1, 1, -1); e += 8u << 20;
    for (int L = 0; L < PL_LAYERS; ++L) {
        Dsv41Pool *p = &Bd.pool[L];
        p->swa_kv = e; add(e, POOL_ROWS * 512ull, R_POOL, -1, 0, L); e += POOL_ROWS * 512ull + 4096;
        p->swa_sc = e; add(e, POOL_ROWS * 16ull, R_POOL, -1, 1, L); e += POOL_ROWS * 16ull + 4096;
        if (dsv41_layer_ratio(L)) {
            p->comp_kv = e; add(e, POOL_ROWS * 512ull, R_POOL, -1, 2, L); e += POOL_ROWS * 512ull + 4096;
            p->comp_sc = e; add(e, POOL_ROWS * 16ull, R_POOL, -1, 3, L); e += POOL_ROWS * 16ull + 4096;
        }
        if (dsv41_layer_owner(L)) {
            uint64_t *f[2] = {&p->prev_v, &p->prev_g};
            for (int k = 0; k < 2; ++k) { *f[k] = e; add(e, 64ull * 2048, R_POOL, -1, 4 + k, L); e += 64ull * 2048 + 4096; }
        }
    }
    for (int c = 0; c < 3; ++c) {
        Dsv41Csr *s = &Bd.csr[c];
        uint64_t *f[4] = {&s->indptr_prefix, &s->indices_prefix, &s->indptr_extend, &s->indices_extend};
        for (int k = 0; k < 4; ++k) { *f[k] = e; add(e, 1u << 16, R_CSR, -1, c * 4 + k, -1); e += (1u << 16) + 4096; }
        s->total_pages = POOL_ROWS; s->total_tokens = POOL_ROWS;
    }
    uint64_t w = W_BASE;
    for (int L = 0; L <= PL_LAYERS; ++L)
        for (int k = 1; k < W_COUNT; ++k) {
            uint64_t *f[4] = {&W[L][k].a, &W[L][k].b, &W[L][k].c, &W[L][k].d};
            for (int j = 0; j < 4; ++j) {
                *f[j] = 0;
                const uint64_t n = wsz(L, k, j);
                if (!n) continue;
                *f[j] = w; add(w, n, R_W, k * 4 + j, k, L); w += n + 4096;
            }
        }
    for (int c = 0; c < 2; ++c) {   /* per-step CSA2 tables (host input, declared as comp_rows) */
        Bd.csa2[c].emit = e; add(e, 16ull * A.max_m, R_EXT, -1, B_COMP_ROWS, -1); e += 16ull * A.max_m + 4096;
        Bd.csa2[c].tail = e; add(e, 8ull * PL_MAX_M, R_EXT, -1, B_COMP_ROWS, -1); e += 8ull * PL_MAX_M + 4096;
    }
    Bd.w = (const Dsv41WRef (*)[W_COUNT])W;
}

static int fails, checks, kv4_attn, kv4_csa2;
static const char *ctx_name;
static uint32_t ctx_i;
static void bad(const char *what, const char *field) {
    if (fails < 12) printf("  FAIL launch %u (%s): %s: %s\n", ctx_i, ctx_name, field, what);
    fails++;
}

/* one pointer range of launch l; wfield = 4*Dsv41Weight + field for weights, else -1 */
static void chk(const Dsv41Launch *l, const void *ptr, uint64_t n, const char *field, int wfield) {
    const uint64_t p = (uint64_t)(uintptr_t)ptr;
    checks++;
    if (!p) { bad("null", field); return; }
    for (int i = 0; i < nreg; ++i) {
        const Region *r = &reg[i];
        if (p < r->lo || p >= r->hi) continue;
        if (p + n > r->hi) { bad("range runs past its region", field); return; }
        if (r->kind == R_ARENA) {
            if (r->rank != Bd.rank) {
                const int ib = r->id - B_INBOX0;
                const uint64_t sub = dsv41_inbox_sub(&A), rel = p - r->lo;
                if (ib < 0 || ib >= PL_LAMPORT_SLOTS || l->lamport_slot != ib) { bad("peer access outside its slot inbox", field); return; }
                if (rel / sub != (uint64_t)Bd.rank || (rel % sub) + n > sub) { bad("peer push outside sub-slot of this rank", field); return; }
                return;
            }
            int declared = 0;
            for (int k = 0; k < l->n_rd; ++k) declared |= l->rd[k] == r->id;
            for (int k = 0; k < l->n_wr; ++k) declared |= l->wr[k] == r->id;
            if (!declared) { bad(dsv41_buf_names[r->id], field); return; }
            return;
        }
        if (r->kind == R_EXT) {
            int declared = 0;
            for (int k = 0; k < l->n_rd; ++k) declared |= l->rd[k] == r->id;
            for (int k = 0; k < l->n_wr; ++k) declared |= l->wr[k] == r->id;
            if (!declared) { bad("undeclared external input", field); return; }
            if (r->id == B_ROT && r->rank != (dsv41_layer_ratio(l->layer) != 0)) { bad("RoPE table of the other theta", field); return; }
            return;
        }
        if (r->kind == R_W) {
            if (wfield < 0 || r->rank != wfield || r->layer != l->wl || (r->id != l->wt && !(l->wt2 && r->id == l->wt2))) { bad("wrong weight entry", field); return; }
            if (p != r->lo || n != r->hi - r->lo) { bad("weight size mismatch", field); return; }
            return;
        }
        if (r->kind == R_POOL && r->layer != l->layer) { bad("pool of another layer", field); return; }
        return;
    }
    bad("address outside every region", field);
}
#define P2(x) ((const void *)(uintptr_t)(x))
#define EQ(a, b, f) do { checks++; if ((long long)(a) != (long long)(b)) bad("scalar mismatch", f); } while (0)

/* counter sub-ranges of B_COUNTERS must never overlap between kernels */
static void counter_range(const Dsv41Launch *l, const void *p, uint64_t n, uint64_t lo, uint64_t hi, const char *f) {
    const uint64_t base = Bd.arena_va[Bd.rank] + A.off[B_COUNTERS], q = (uint64_t)(uintptr_t)p;
    checks++;
    if (q < base + lo || q + n > base + hi) bad("counter range overlaps another kernel's", f);
    (void)l;
}

static void verify(const Dsv41Launch *l, const uint8_t *k) {
    const uint64_t M = l->M;
    if (l->wt != W_NONE) EQ(l->wl, l->layer, "weights of another layer");
    switch (l->kernel) {
    case K_GEMM_M1: case K_GEMM_M2: case K_GEMM_M4: case K_GEMM_M6: {
        const GemmKargs *g = (const GemmKargs *)k;
        const uint64_t G = l->g_g, N = l->g_n, Kp = l->g_kp;
        EQ(g->M, M, "M"); EQ(g->N, N, "N"); EQ(g->Kp, Kp, "Kp"); EQ(g->groups, G, "groups"); EQ(g->kslices, l->g_ks, "kslices");
        const uint64_t shx = (l->g_flags & PL_G_SHARED_X) != 0, row = shx ? Kp : G * Kp;
        EQ(g->ldx, row, "ldx"); EQ(g->x_g, shx ? 0 : Kp, "x_g");
        if (l->g_flags & PL_G_PLANAR) { EQ(g->ldy, N, "ldy"); EQ(g->y_g, (uint64_t)A.max_m * N, "y_g"); }
        else { EQ(g->ldy, G * N, "ldy"); EQ(g->y_g, N, "y_g"); }
        chk(l, g->x, M * row, "x", -1); chk(l, g->xs, M * row / 32, "xs", -1);
        chk(l, g->wp, G * N * Kp, "wp", 4 * l->wt + 0); chk(l, g->ws, G * (N / 32) * (Kp / 32), "ws", 4 * l->wt + 1);
        EQ(g->out_bf16, l->wt == W_ENG_WKV, "Engram bf16");
        chk(l, g->y, (l->g_flags & PL_G_PLANAR) ? ((G - 1) * A.max_m * N + M * N) * 4 : M * G * N * (g->out_bf16?2:4), "y", -1);
        EQ(g->epi.mode, l->epi, "epi.mode");
        if (l->epi) {
            const uint64_t sl = dsv41_slabs(l->M), big = l->M > PL_MAX_M;   /* big: [blocks][slabs] */
            chk(l, g->epi.cnt, G * (N / 32) * sl * 4, "epi.cnt", -1);
            counter_range(l, g->epi.cnt, G * (N / 32) * sl * 4, big ? KC_GEMM_BIG : KC_GEMM,
                          big ? KC_GEMM_BIG + 3072 * sl : 4096, "epi.cnt");
        }
        if (l->epi == EPI_PUSH) {
            EQ(g->epi.n_dst, 4, "n_dst");
            for (int q = 0; q < 4; ++q) chk(l, g->epi.dst[q], M * 5120 * 2, "epi.dst", -1);
        } else if (l->epi) {
            chk(l, g->epi.q, M * G * N, "epi.q", -1); chk(l, g->epi.qs, M * G * N / 32, "epi.qs", -1);
            if (l->epi == EPI_QROPE) { chk(l, g->epi.rot, MAXPOS * 256ull, "epi.rot", -1); chk(l, g->epi.pos, M * 4, "epi.pos", -1); }
        }
        break;
    }
    case K_HC_SEAM: {
        const Dsv41HcSeamArgs *s = (const Dsv41HcSeamArgs *)k;
        const int final_ = l->wt == W_FINAL, first = l->n_rd == 2;
        EQ(s->M, M, "M"); EQ(s->n_src, 4, "n_src"); EQ(s->src_kind, 1, "src_kind"); EQ(s->src_ld, 5120, "src_ld");
        for (int r = 0; r < 4; ++r) chk(l, s->src[r], M * 5120 * 2, "src", -1);
        chk(l, s->R, M * 4 * 5120 * 2, "R", -1); chk(l, s->S, M * 4 * 5120 * 2, "S", -1);
        chk(l, s->coef_in, M * 96, "coef_in", -1);
        if (!final_) {
            chk(l, s->coef_out, M * 96, "coef_out", -1);
            chk(l, s->fn, 24ull * 20480 * 4, "fn", 4 * l->wt + 0);
            chk(l, s->base, 96, "base", 4 * l->wt + 1); chk(l, s->scale, 12, "scale", 4 * l->wt + 2);
        } else {
            checks++;
            if (s->fn || s->coef_out) bad("final seam must have no mixes", "fn");
        }
        chk(l, s->norm_w, 10240, "norm_w", 4 * l->wt + 3);
        chk(l, s->xb, M * 10240, "xb", -1); chk(l, s->part, M * 10 * 26 * 4, "part", -1);
        chk(l, s->counters, dsv41_seam_groups(M) * 4, "counters", -1);
        counter_range(l, s->counters, dsv41_seam_groups(M) * 4, M > PL_MAX_M ? KC_SEAM_BIG : KC_SEAM, M > PL_MAX_M ? KC_GEMM_BIG : KC_ROUTER, "counters");
        chk(l, s->xq, M * 5120, "xq", -1); chk(l, s->xs, M * 160, "xs", -1); chk(l, s->xn, M * 10240, "xn", -1);
        chk(l, s->lamport_err, 4, "lamport_err", -1);
        (void)first;
        break;
    }
    case K_HC_POST: {
        const Dsv41HcSeamArgs *s = (const Dsv41HcSeamArgs *)k;
        EQ(s->M, M, "M"); EQ(s->n_src, 4, "n_src"); EQ(s->src_kind, HC_SRC_LAMPORT, "src_kind");
        for (int r = 0; r < 4; ++r) chk(l, s->src[r], M * 10240, "src", -1);
        chk(l, s->R, M * 4 * 10240, "R", -1); chk(l, s->S, M * 4 * 10240, "S", -1); chk(l, s->coef_in, M * 96, "coef_in", -1);
        chk(l, s->part, M * 10 * 26 * 4, "part", -1); chk(l, s->counters, dsv41_seam_groups(M) * 4, "counters", -1);
        counter_range(l, s->counters, dsv41_seam_groups(M) * 4, M > PL_MAX_M ? KC_SEAM_BIG : KC_SEAM, M > PL_MAX_M ? KC_GEMM_BIG : KC_ROUTER, "counters");
        chk(l, s->lamport_err, 4, "lamport_err", -1);
        checks++;
        if (s->fn || s->norm_w || s->coef_out || s->xb || s->xq || s->xs || s->xn) bad("post-only seam with mixes or norm outputs", "fn");
        break;
    }
    case K_HC_MIX: {
        const Dsv41HcSeamArgs *s = (const Dsv41HcSeamArgs *)k;
        EQ(s->M, M, "M"); EQ(s->n_src, 0, "n_src"); EQ(s->src_kind, HC_SRC_IDENTITY, "src_kind");
        checks++;
        if (s->S || s->src[0]) bad("identity seam must not write S or read sources", "S");
        chk(l, s->R, M * 4 * 10240, "R", -1); chk(l, s->coef_in, M * 96, "coef_in", -1); chk(l, s->coef_out, M * 96, "coef_out", -1);
        chk(l, s->fn, 24ull * 20480 * 4, "fn", 4 * l->wt + 0); chk(l, s->norm_w, 10240, "norm_w", 4 * l->wt + 3);
        chk(l, s->xb, M * 10240, "xb", -1); chk(l, s->part, M * 10 * 26 * 4, "part", -1);
        chk(l, s->xq, M * 5120, "xq", -1); chk(l, s->xs, M * 160, "xs", -1); chk(l, s->xn, M * 10240, "xn", -1);
        chk(l, s->lamport_err, 4, "lamport_err", -1);   /* push builds report a part slot timeout here */
        counter_range(l, s->counters, dsv41_seam_groups(M) * 4, M > PL_MAX_M ? KC_SEAM_BIG : KC_SEAM, M > PL_MAX_M ? KC_GEMM_BIG : KC_ROUTER, "counters");
        break;
    }
    case K_AR_PUSH: {
        const ArPushKargs *p = (const ArPushKargs *)k;
        EQ(p->M, M, "M"); EQ(p->n_dst, 4, "n_dst"); EQ(p->zero_src, l->zrd != 0, "zero_src");
        chk(l, p->a, M * 5120 * 4, "a", -1);
        checks++;
        if ((l->n_rd > 1) != (p->b != 0)) bad("second source mismatch", "b");
        if (p->b) chk(l, p->b, M * 5120 * 4, "b", -1);
        for (int q = 0; q < 4; ++q) chk(l, p->dst[q], M * 5120 * 2, "dst", -1);
        break;
    }
    case K_ROUTER: case K_ROUTER_M16: {
        const Dsv41RouterArgs *r = (const Dsv41RouterArgs *)k;
        const uint64_t T = dsv41_moe_tasks_bound(l->M);
        EQ(r->M, M, "M"); EQ(r->max_tasks, T, "max_tasks"); EQ(r->E, 384, "E"); EQ(r->top_k, 6, "top_k");
        chk(l, r->xn, M * 10240, "xn", -1); chk(l, r->w, 384ull * 10240, "w", 4 * W_ROUTER); chk(l, r->bias, 384 * 4, "bias", 4 * W_ROUTER + 1);
        const uint64_t sl = dsv41_slabs(l->M), big = l->M > PL_MAX_M;   /* router_big: scratch + 1 + slabs counters */
        chk(l, r->part, 8 * M * 384 * 4 + (big ? (sl * 384 + M * 6) * 4 : 0), "part", -1);
        chk(l, r->counter, 4 * (big ? 1 + sl : 1), "counter", -1);
        counter_range(l, r->counter, 4 * (big ? 1 + sl : 4), KC_ROUTER, KC_MOE, "counter");   /* small: [0] + 3 tile counters */
        chk(l, r->topk_ids, M * 24, "topk_ids", -1); chk(l, r->topk_w, M * 24, "topk_w", -1);
        chk(l, r->tasks, 208 * T, "tasks", -1); chk(l, r->n_tasks, 4, "n_tasks", -1);
        checks++;
        if ((uint64_t)(uintptr_t)r->n_tasks < (uint64_t)(uintptr_t)r->tasks + 208 * T) bad("n_tasks overlaps the task list", "n_tasks");
        break;
    }
    case K_DUAL_QKV: {
        const Dsv41DualQkvPrepArgs *d = (const Dsv41DualQkvPrepArgs *)k;
        EQ(d->M, M, "M"); EQ(d->ld_in, 1792, "ld_in");
        chk(l, d->wqkv_a_out, M * 1792 * 4, "in", -1); chk(l, d->q_norm_w, 2560, "q_norm", 4 * W_QKV_NORMS);
        chk(l, d->kv_norm_w, 1024, "kv_norm", 4 * W_QKV_NORMS + 1);
        chk(l, d->rot, MAXPOS * 256ull, "rot", -1); chk(l, d->pos, M * 4, "pos", -1); chk(l, d->swa_pids, M * 4, "pids", -1);
        chk(l, d->qr_x, M * 1280, "qr_x", -1); chk(l, d->qr_xs, M * 40, "qr_xs", -1);
        chk(l, d->swa_kv_ptr, 512, "swa_kv", -1); chk(l, d->swa_kv_sc_ptr, 16, "swa_sc", -1);
        break;
    }
    case K_Q_ROPE: {
        const Dsv41QRopePackArgs *q = (const Dsv41QRopePackArgs *)k;
        EQ(q->M, M, "M");
        chk(l, q->q_in, M * 8192 * 4, "q_in", -1); chk(l, q->q_ptr, M * 8192, "q", -1); chk(l, q->q_sc_ptr, M * 256, "qs", -1);
        chk(l, q->rot, MAXPOS * 256ull, "rot", -1); chk(l, q->pos, M * 4, "pos", -1);
        break;
    }
    case K_INV_ROPE: {
        const Dsv41InvRopePackArgs *v = (const Dsv41InvRopePackArgs *)k;
        EQ(v->M, M, "M");
        chk(l, v->attn_out, M * 8192 * 2, "attn_out", -1); chk(l, v->wo_a_x, M * 8192, "x", -1); chk(l, v->wo_a_xs, M * 256, "xs", -1);
        chk(l, v->rot, MAXPOS * 256ull, "rot", -1); chk(l, v->pos, M * 4, "pos", -1);
        break;
    }
    case K_TO_MXFP8: {
        const Dsv41Bf16ToMxfp8Args *t = (const Dsv41Bf16ToMxfp8Args *)k;
        EQ(t->M, M, "M");
        chk(l, t->in_ptr, M * 2048 * 4, "in", -1); chk(l, t->out_fp8, M * 2048, "out", -1); chk(l, t->out_sc, M * 64, "sc", -1);
        break;
    }
    case K_ATTN: {
        const AttnKargs *t = (const AttnKargs *)k;
        EQ(t->N, M, "N"); EQ(t->H, 16, "H");
        chk(l, t->q_ptr, M * 8192, "q", -1); chk(l, t->q_scale_ptr, M * 256, "qs", -1);
        chk(l, t->out_ptr, M * 8192 * 2, "out", -1); chk(l, t->attn_sink_ptr, 64, "sink", 4 * W_SINK);
        chk(l, t->kv_ptr, 512, "kv", -1); chk(l, t->unified_kv_ptr, 512, "unified", -1);
        chk(l, t->kv_indptr_extend, 4, "indptr_w", -1); chk(l, t->kv_indices_extend, 4, "indices_w", -1);
        checks++;
        if (dsv41_layer_ratio(l->layer) && (uint64_t)(uintptr_t)t->unified_kv_ptr != Bd.pool[l->layer].comp_kv) bad("ratio layer without its compressed pool", "unified");
        {   /* KV4: FP4 rows (256 + 32) exactly on the compressed ratio layers below 40, MXFP8 (512 + 16) elsewhere */
            const int k4 = dsv41_kv4() && l->layer < 40 && dsv41_layer_ratio(l->layer);
            EQ(dsv41_launch_kv4(l), k4, "kv4 launch");
            EQ(t->stride_unified_kv_page, k4 ? 256 : 512, "unified kv stride");
            EQ(t->stride_unified_kv_scale_page, k4 ? 32 : 16, "unified scale stride");
            EQ(t->stride_kv_page, 512, "kv stride"); EQ(t->stride_kv_scale_page, 16, "kv scale stride");
            kv4_attn += k4;
        }
        break;
    }
    case K_MOE_GU: {
        if (dsv41_kernels[K_MOE_GU].karg_size != sizeof(Dsv41MoeGuArgs)) break;
        const Dsv41MoeGuArgs *g = (const Dsv41MoeGuArgs *)k;
        const uint64_t T = dsv41_moe_tasks_bound(l->M);
        EQ(g->n_tasks, T, "n_tasks"); EQ(g->H, 5120, "H"); EQ(g->I_local, 576, "I"); EQ(g->mid_k_stride, 640, "mid_k");
        chk(l, P2(g->x_fp8), M * 5120, "x", -1); chk(l, P2(g->x_scale), M * 160, "xs", -1);
        chk(l, P2(g->w1_fp4), 384ull * 576 * 2560, "w1", 4 * W_MOE_GU); chk(l, P2(g->w1_scale), 384ull * 576 * 160, "w1s", 4 * W_MOE_GU + 1);
        chk(l, P2(g->w3_fp4), 384ull * 576 * 2560, "w3", 4 * W_MOE_GU + 2); chk(l, P2(g->w3_scale), 384ull * 576 * 160, "w3s", 4 * W_MOE_GU + 3);
        EQ((uint64_t)g->exp_w_stride * 384, 384ull * 576 * 2560, "exp_w_stride"); EQ((uint64_t)g->exp_s_stride * 384, 384ull * 576 * 160, "exp_s_stride");
        chk(l, P2(g->task_list), 208 * T, "tasks", -1); chk(l, P2(g->n_tasks_ptr), 4, "n_tasks_ptr", -1);
        chk(l, P2(g->out_mid_fp8), T * 16 * 640, "mid", -1); chk(l, P2(g->out_mid_scale), T * 16 * 20, "mid_s", -1);
        checks++;
        if (g->out_mid_scale < g->out_mid_fp8 + 16ull * A.max_tasks * 640) bad("mid scales overlap mid codes", "mid_s");
        break;
    }
    case K_MOE_DN: {
        if (dsv41_kernels[K_MOE_DN].karg_size != sizeof(Dsv41MoeDnArgs)) break;
        const Dsv41MoeDnArgs *d = (const Dsv41MoeDnArgs *)k;
        const uint64_t T = dsv41_moe_tasks_bound(l->M);
        EQ(d->n_tasks, T, "n_tasks"); EQ(d->w2_row_bytes, 320, "w2_row");
        EQ(d->out_mode, l->epi == 3 ? DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH : DSV41_MOE_DN_OUT_ATOMIC_F32, "out_mode");
        if (l->epi == 3) {
            EQ(d->push_n_dst, 4, "push_n_dst"); EQ(d->push_M, M, "push_M"); EQ(d->push_flags, DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER, "push_flags");
            chk(l, P2(d->push_add2_ptr), M * 5120 * 4, "add2", -1);
            chk(l, P2(d->push_counters_ptr), 80 * 4, "push_counters", -1);
            counter_range(l, P2(d->push_counters_ptr), 80 * 4, KC_MOE, KC_GEMM, "push_counters");
            chk(l, P2(d->push_err_ptr), 4, "push_err", -1);
            for (int q = 0; q < 4; ++q) chk(l, P2(d->push_dst[q]), M * 5120 * 2, "push_dst", -1);
        }
        chk(l, P2(d->mid_fp8), T * 16 * 640, "mid", -1); chk(l, P2(d->mid_scale), T * 16 * 20, "mid_s", -1);
        chk(l, P2(d->w2_fp4), 384ull * 5120 * 320, "w2", 4 * W_MOE_DN); chk(l, P2(d->w2_scale), 384ull * 5120 * 20, "w2s", 4 * W_MOE_DN + 1);
        chk(l, P2(d->task_list), 208 * T, "tasks", -1); chk(l, P2(d->out_ptr), M * 5120 * 4, "out", -1);
        break;
    }
    case K_MOE_GU_SH: {   /* PL_FUSE_SHARED: routed args + shared FP8 weights, sh_M = M, mid slots + ceil(max_m/16) */
        const Dsv41MoeGuSharedArgs *g = (const Dsv41MoeGuSharedArgs *)k;
        const uint64_t T = dsv41_moe_tasks_bound(l->M), S = T + (M + 15) / 16, Smax = A.max_tasks + (A.max_m + 15) / 16;
        EQ(g->sh_M, M, "sh_M"); EQ(g->base.n_tasks, T, "n_tasks"); EQ(g->base.mid_k_stride, 640, "mid_k");
        chk(l, P2(g->base.x_fp8), M * 5120, "x", -1); chk(l, P2(g->base.x_scale), M * 160, "xs", -1);
        chk(l, P2(g->base.w1_fp4), 384ull * 576 * 2560, "w1", 4 * W_MOE_GU); chk(l, P2(g->base.w3_scale), 384ull * 576 * 160, "w3s", 4 * W_MOE_GU + 3);
        chk(l, P2(g->sh_w1_ptr), 576ull * 5120, "sh_w1", 4 * W_SH8_GU); chk(l, P2(g->sh_w1s_ptr), 18 * 160, "sh_w1s", 4 * W_SH8_GU + 1);
        chk(l, P2(g->sh_w3_ptr), 576ull * 5120, "sh_w3", 4 * W_SH8_GU + 2); chk(l, P2(g->sh_w3s_ptr), 18 * 160, "sh_w3s", 4 * W_SH8_GU + 3);
        chk(l, P2(g->base.task_list), 208 * T, "tasks", -1); chk(l, P2(g->base.n_tasks_ptr), 4, "n_tasks_ptr", -1);
        chk(l, P2(g->base.out_mid_fp8), S * 16 * 640, "mid", -1); chk(l, P2(g->base.out_mid_scale), S * 16 * 20, "mid_s", -1);
        checks++;
        if (g->base.out_mid_scale != g->base.out_mid_fp8 + 16ull * Smax * 640) bad("shared mid scales not after max_tasks + shared slots", "mid_s");
        break;
    }
    case K_MOE_DN_SH: {
        const Dsv41MoeDnSharedArgs *d = (const Dsv41MoeDnSharedArgs *)k;
        const uint64_t T = dsv41_moe_tasks_bound(l->M), S = T + (M + 15) / 16, Smax = A.max_tasks + (A.max_m + 15) / 16;
        EQ(d->sh_M, M, "sh_M"); EQ(d->base.n_tasks, T, "n_tasks");
        if (l->epi == 3) {
            EQ(d->base.out_mode, DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH, "out_mode");
            EQ(d->base.push_n_dst, 4, "push_n_dst"); EQ(d->base.push_M, M, "push_M"); EQ(d->base.push_add2_ptr, 0, "add2 (shared is inside moe_out)");
            EQ(d->base.push_flags, DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER, "push_flags");
            chk(l, P2(d->base.push_counters_ptr), 80 * 4, "push_counters", -1);
            counter_range(l, P2(d->base.push_counters_ptr), 80 * 4, KC_MOE, KC_GEMM, "push_counters");
            chk(l, P2(d->base.push_err_ptr), 4, "push_err", -1);
            for (int q = 0; q < 4; ++q) chk(l, P2(d->base.push_dst[q]), M * 5120 * 2, "push_dst", -1);
        } else {
            EQ(d->base.out_mode, DSV41_MOE_DN_OUT_ATOMIC_F32, "out_mode");
        }
        chk(l, P2(d->base.mid_fp8), S * 16 * 640, "mid", -1); chk(l, P2(d->base.mid_scale), S * 16 * 20, "mid_s", -1);
        checks++;
        if (d->base.mid_scale != d->base.mid_fp8 + 16ull * Smax * 640) bad("shared mid scales not after max_tasks + shared slots", "mid_s");
        chk(l, P2(d->base.w2_fp4), 384ull * 5120 * 320, "w2", 4 * W_MOE_DN);
        chk(l, P2(d->sh_w2_ptr), 5120ull * 640, "sh_w2", 4 * W_SH8_DN); chk(l, P2(d->sh_w2s_ptr), 160 * 20, "sh_w2s", 4 * W_SH8_DN + 1);
        chk(l, P2(d->base.task_list), 208 * T, "tasks", -1); chk(l, P2(d->base.out_ptr), M * 5120 * 4, "out", -1);
        break;
    }
    case K_CSA2: {
        const Dsv41Csa2CompressArgs *t = (const Dsv41Csa2CompressArgs *)k;
        const int r2 = dsv41_layer_ratio(l->layer) == 2;
        const Dsv41Csa2Step *st = &Bd.csa2[r2 ? 0 : 1];
        EQ(t->ratio, r2 ? 2 : 1, "ratio"); EQ(t->n_emit, st->n_emit, "n_emit"); EQ(t->n_tails, st->n_tails, "n_tails");
        EQ(GRID[ctx_i], st->n_emit + st->n_tails, "grid");
        chk(l, t->v_in, M * 2048, "v_in", -1);
        if (r2) chk(l, t->g_in, M * 2048, "g_in", -1);
        else { checks++; if (t->g_in || t->prev_g_in || t->prev_g_out) bad("ratio-1 CSA2 with gate inputs", "g_in"); }
        checks++;
        if (r2 && (uint64_t)(uintptr_t)t->g_in != (uint64_t)(uintptr_t)t->v_in + 4ull * A.max_m * 512) bad("gate plane not at + max_m*512", "g_in");
        chk(l, t->prev_v_in, 512 * 4, "prev_v_in", -1);
        if (st->n_tails) chk(l, t->prev_v_out, 512 * 4, "prev_v_out", -1);
        checks++;
        if (st->n_tails && (t->prev_v_out != t->prev_v_in || t->prev_g_out != t->prev_g_in)) bad("CSA2 state must be one persistent plane", "prev");
        chk(l, t->comp_norm_w, 1024, "norm", 4 * W_COMP + 2);
        EQ(t->flags, dsv41_kv4() ? 4u : 0u, "CSA2 flags (KV4 writer mode)");   /* every CSA2 owner is a compressed layer < 40 */
        kv4_csa2 += dsv41_kv4() && t->flags == 4u;
        chk(l, t->rot, MAXPOS * 256ull, "rot", -1);
        if (st->n_emit) chk(l, t->emit_table, 16ull * st->n_emit, "emit", -1);
        if (st->n_tails) chk(l, t->tail_table, 8ull * st->n_tails, "tail", -1);
        chk(l, t->latent_bf16, st->n_emit * 1024ull > 0 ? st->n_emit * 1024ull : 1, "latent", -1);
        chk(l, t->comp_kv_ptr, 512, "comp_kv", -1); chk(l, t->comp_kv_sc_ptr, 16, "comp_sc", -1);
        checks++;
        if ((uint64_t)(uintptr_t)t->comp_kv_ptr != Bd.pool[l->layer].comp_kv) bad("CSA2 writes another layer's pool", "comp_kv");
        break;
    }
    case K_SWIGLU: {
        const Dsv41SharedSwigluPadArgs *w = (const Dsv41SharedSwigluPadArgs *)k;
        EQ(w->M, M, "M"); EQ(w->ld_in, 1152, "ld_in"); 
        chk(l, w->in_ptr, M * 1152 * 4, "in", -1); chk(l, w->out_fp8, M * 640, "out", -1); chk(l, w->out_sc, M * 20, "sc", -1);
        checks++;
        if (((w->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0) != (l->zrd != 0)) bad("ZERO_SRC flag differs from the plan", "flags");
        break;
    }
    default: break;
    }
}

static const char *const knames[K_COUNT] = {
    "embed", "ar_push", "hc_seam", "hc_post", "hc_mix", "eng_gather", "eng_prep", "eng_gate", "gemm_m1", "gemm_m2",
    "gemm_m4", "gemm_m6", "comp_proj", "dual_qkv", "q_rope", "csa2", "index_key", "index_iqw", "index_h32", "select",
    "attn", "inv_rope", "to_mxfp8", "router", "router_m16", "swiglu", "moe_gu", "moe_dn", "head", "head16",
    "top_exchange", "tap", "zero"};

/* seams feed the FFN after the layer's attention, else attention; the last one is W_FINAL at layer 40 */
static void seam_order(void) {
    int last_attn_layer = -1;
    for (uint32_t j = 0; j < P.n; ++j) {
        const Dsv41Launch *l = &P.l[j];
        if (l->kernel == K_ATTN) last_attn_layer = l->layer;
        if (l->kernel != K_HC_SEAM && l->kernel != K_HC_MIX) continue;
        ctx_i = j; ctx_name = "seam order";
        const int want = l->layer == PL_LAYERS ? W_FINAL : last_attn_layer == l->layer ? W_HC_FFN : W_HC_ATTN;
        checks++;
        if (l->wt != want || l->wl != l->layer) bad("seam bound to the weights of the wrong sublayer", "wt");
    }
}

static int run(uint32_t M, uint32_t flags, int rank, int quiet) {
    const char *why = "";
    uint32_t unbuilt = 0;
    Bd.csa2[0].n_emit = M / 2; Bd.csa2[0].n_tails = M % 2;   /* one request: pairs + an odd tail */
    Bd.csa2[1].n_emit = M; Bd.csa2[1].n_tails = 0;
    if (dsv41_kargs_build(&P, &A, &Bd, K, sizeof K, OFF, GRID, &unbuilt, &why)) { printf("  build failed: %s\n", why); return -1; }
    const int f0 = fails;
    uint32_t nbuilt = 0;
    for (uint32_t i = 0; i < P.n; ++i) {
        ctx_i = i; ctx_name = knames[P.l[i].kernel];
        verify(&P.l[i], K + OFF[i]);
        /* explicit built status (dsv41_kargs_built) agrees with the block and the grid */
        const Dsv41Launch *l = &P.l[i];
        const uint32_t ks = dsv41_kernels[l->kernel].karg_size;
        int nz = 0;
        for (uint32_t j = 0; j < ks; ++j) nz |= K[OFF[i] + j];
        checks++;
        if (!dsv41_kargs_built(&Bd, l->kernel) && (nz || GRID[i])) bad("unbuilt launch with a block or a grid", "built");
        if (dsv41_kargs_built(&Bd, l->kernel) && !nz) bad("built launch with a zero block", "built");
        if (dsv41_kargs_built(&Bd, l->kernel) && l->kernel != K_CSA2 && GRID[i] != l->grid_wgs) bad("grid differs from the plan", "grid");
        if (dsv41_kargs_built(&Bd, l->kernel)) nbuilt++;
    }
    checks++;
    if (P.n - nbuilt != unbuilt) bad("unbuilt count differs from dsv41_kargs_built", "unbuilt");
    seam_order();
    if (!quiet) printf("flags=%u M=%-2u rank=%d launches=%u kernarg bytes=%llu unbuilt=%u\n", flags, M, rank, P.n,
                       (unsigned long long)dsv41_kargs_bytes(&P), unbuilt);
    return fails - f0;
}

static int expect_fail(const char *name) {
    const int f0 = fails;
    const int rc=run(96, P.flags, 1, 1);
    const int caught = rc<0 || fails > f0;
    fails = f0;
    printf("mutation %-40s %s\n", name, caught ? "caught PASS" : "missed FAIL");
    return caught;
}

int main(void) {
    int ok = 1;
    /* DSV41_SEAM_TG1=1: the same checks with the seam's 1-token groups (counters M u32 at M <= 16) */
    if (getenv("DSV41_SEAM_TG1")) { dsv41_kernels_use_seam_tg1(1); printf("seam tg1 on\n"); }
    if (getenv("DSV41_SEAM_TG2")) { dsv41_kernels_use_seam_tg2(1); printf("seam tg2 on\n"); }
    if (getenv("DSV41_KV4")) { dsv41_kernels_use_kv4(1); printf("kv4 on\n"); }
    if (getenv("DSV41_SEAM_TG16")) { dsv41_kernels_use_seam_tg16(1); printf("seam tg16 on\n"); }
    if (getenv("DSV41_SEAM_TG8")) { dsv41_kernels_use_seam_tg8(1, PL_SEAM_TG8_MIN_M, PL_SEAM_TG8_MAX_M); printf("seam tg8 on\n"); }
    wsizes();
    for (uint32_t flags = 0; flags <= (PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_FUSE_SHARED); ++flags)
        for (uint32_t M = 1; M <= PL_MAX_M; ++M)
            for (int rank = 0; rank < 4; ++rank) {
                if ((flags & PL_FUSE_SHARED) && !(flags & PL_FUSE_MOE)) continue;
                if (dsv41_arena_init(&A, PL_MAX_M, dsv41_moe_tasks_bound(PL_MAX_M)) || dsv41_plan_step(&P, M, flags)) return 1;
                setup(rank);
                if (run(M, flags, rank, !((M == 6 || M == 96) && rank == 1))) ok = 0;
            }
    /* small arena for small M: capacity follows max_m */
    dsv41_arena_init(&A, 16, dsv41_moe_tasks_bound(16));
    dsv41_plan_step(&P, 16, PL_FUSE_ZERO | PL_FUSE_EPI);
    setup(2);
    if (run(16, P.flags, 2, 0)) ok = 0;
    /* big steps (mid-prefill chunks, M > PL_MAX_M): row slabs, router_big scratch and counters */
    {
        static const uint32_t bigM[] = {97, 200, 300, 1024};
        for (unsigned j = 0; j < 4; ++j)
            for (uint32_t f = 0; f <= (PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_FUSE_SHARED); ++f) {
                if ((f & PL_FUSE_SHARED) && !(f & PL_FUSE_MOE)) continue;
                const uint32_t flags = f | PL_MID_PREFILL;
                if (dsv41_arena_init(&A, PL_MAX_M_BIG, dsv41_moe_tasks_bound(PL_MAX_M_BIG)) || dsv41_plan_step(&P, bigM[j], flags)) {
                    printf("big plan failed M=%u flags=%u\n", bigM[j], flags); return 1;
                }
                setup((int)(j & 3));
                if (run(bigM[j], flags, (int)(j & 3), !(bigM[j] == 1024 && f == 3))) ok = 0;
            }
    }
    /* big plain decode steps (no DSpark, logits on every row): K_HEAD 48-row tiles + top exchange */
    {
        static const uint32_t plainM[] = {97, 512, 1024};
        for (unsigned j = 0; j < 3; ++j)
            for (uint32_t f = 0; f <= (PL_FUSE_ZERO | PL_FUSE_EPI); ++f) {
                if (dsv41_arena_init(&A, PL_MAX_M_BIG, dsv41_moe_tasks_bound(PL_MAX_M_BIG)) || dsv41_plan_step(&P, plainM[j], f)) {
                    printf("big plain plan failed M=%u flags=%u\n", plainM[j], f); return 1;
                }
                setup((int)(j & 3));
                if (run(plainM[j], f, (int)(j & 3), 1)) ok = 0;
            }
    }
    printf("pointer checks: %d, failures: %d\n", checks, fails);
    if (fails) ok = 0;

    /* mutations: each must produce at least one failure */
    dsv41_arena_init(&A, PL_MAX_M, dsv41_moe_tasks_bound(PL_MAX_M));
    Dsv41Plan Q;
    int i;
    dsv41_plan_step(&Q, 96, PL_FUSE_ZERO | PL_FUSE_EPI);
#define RESET() (memcpy(&P, &Q, sizeof Q), setup(1))
#define FIND(k) for (i = 0; i < (int)P.n && P.l[i].kernel != (k); ++i) {}
    RESET(); FIND(K_DUAL_QKV); P.l[i].n_rd = 1;                 /* planner forgets dual_qkv reads pos/rot/pids */
    ok &= expect_fail("planner drops reads of dual_qkv");
    RESET(); A.size[B_HC_PART] /= 2; setup(1);                    /* arena buffer too small */
    ok &= expect_fail("seam partial scratch half size");
    A.size[B_HC_PART] *= 2;
    RESET(); FIND(K_GEMM_M6); P.l[i].wl = 3;                     /* wrong layer of weights */
    ok &= expect_fail("GEMM uses layer 3 weights at layer 0");
    RESET(); for (i = 0; i < (int)P.n && !(P.l[i].kernel == K_GEMM_M6 && P.l[i].epi == EPI_PUSH); ++i) {}
    P.l[i].lamport_slot = (uint16_t)((P.l[i].lamport_slot + 1) % 3);   /* epilogue pushes into another slot */
    ok &= expect_fail("push epilogue slot differs from its inbox write");
    RESET(); for (i = 0; i < (int)P.n && P.l[i].kernel != K_ATTN; ++i) {}
    for (; i < (int)P.n && !(P.l[i].kernel == K_ATTN && dsv41_layer_ratio(P.l[i].layer)); ++i) {}
    Bd.pool[P.l[i].layer].comp_kv = Bd.pool[0].swa_kv;           /* ratio layer bound to a window pool */
    ok &= expect_fail("ratio-2 attention bound to layer-0 window pool");
    RESET(); FIND(K_HC_SEAM); for (++i; i < (int)P.n && P.l[i].kernel != K_HC_SEAM; ++i) {}
    P.l[i].wt = W_HC_ATTN == P.l[i].wt ? W_HC_FFN : W_HC_ATTN;  /* seam feeds the wrong sublayer's weights */
    ok &= expect_fail("seam weights of the wrong sublayer");   /* same-size swap: caught by seam_order */
    RESET(); { uint64_t t = Bd.rot[0]; Bd.rot[0] = Bd.rot[1]; Bd.rot[1] = t; }   /* tables swapped */
    ok &= expect_fail("RoPE tables swapped (theta 1e4 vs YaRN 1.6e5)");
    dsv41_plan_step(&Q, 16, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE);
    RESET(); for (i = 0; i < (int)P.n && P.l[i].kernel != K_MOE_DN; ++i) {}
    P.l[i].rd[2] = B_SH_GU;                                        /* planner declares the wrong add2 */
    ok &= expect_fail("fused MoE push declares sh_gu instead of sh_out");
    dsv41_plan_step(&Q, 96, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE);
    {   /* builder guards: CSA2 tables longer than the step, ratio-1 tails */
        const char *why = "";
        uint32_t ub;
        RESET(); Bd.csa2[0].n_emit = 60; Bd.csa2[0].n_tails = 40;
        int r1 = dsv41_kargs_build(&P, &A, &Bd, K, sizeof K, OFF, GRID, &ub, &why);
        RESET(); Bd.csa2[1].n_emit = 10; Bd.csa2[1].n_tails = 1;
        int r2 = dsv41_kargs_build(&P, &A, &Bd, K, sizeof K, OFF, GRID, &ub, &why);
        printf("mutation %-40s %s\n", "CSA2 tables longer than M / ratio-1 tails", r1 && r2 ? "caught PASS" : "missed FAIL");
        ok &= r1 && r2;
    }
    {   /* PL_FUSE_SHARED: shared weights of another layer are caught; a missing FP8 weight id is refused */
        dsv41_plan_step(&Q, 96, PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_FUSE_SHARED);
        RESET(); FIND(K_MOE_GU_SH); for (++i; i < (int)P.n && P.l[i].kernel != K_MOE_GU_SH; ++i) {}
        P.l[i].wl = 0;                                                /* layer-1 GU_SH reads layer-0 weights */
        ok &= expect_fail("shared GU reads another layer's weights");
        const char *why = "";
        uint32_t ub;
        RESET(); FIND(K_MOE_DN_SH); P.l[i].wt2 = W_SH8_GU;
        const int r1 = dsv41_kargs_build(&P, &A, &Bd, K, sizeof K, OFF, GRID, &ub, &why);
        printf("mutation %-40s %s\n", "shared DN with the GU FP8 weight id", r1 ? "caught PASS" : "missed FAIL");
        ok &= r1 != 0;
    }
    if (dsv41_kv4()) {   /* the KV4 strides must have been checked on real launches */
        printf("kv4 attention launches with FP4 strides: %d, CSA2 in FP4 writer mode: %d %s\n", kv4_attn, kv4_csa2,
               kv4_attn && kv4_csa2 ? "PASS" : "FAIL");
        ok &= kv4_attn > 0 && kv4_csa2 > 0;
    } else ok &= kv4_attn == 0;
    printf(ok ? "KARGS_OK\n" : "KARGS_FAIL\n");
    return ok ? 0 : 1;
}
