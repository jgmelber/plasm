/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * CPU checks of the DSv4.1 step planner: plan every M in 1..96, replay checks, kernel table vs blob
 * headers, launch histogram; mutations of the plan must be rejected.
 *   test_plan [blob_dir ...]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "dsv41_step_plan.h"
#include "dsv41_rows.h"   /* DSV41_DRAFT_MAX (launch_big test) */

static const char *knames[K_COUNT] = {
    [K_EMBED] = "embed", [K_AR_PUSH] = "ar_push", [K_HC_SEAM] = "hc_seam", [K_HC_POST] = "hc_post",
    [K_HC_MIX] = "hc_mix", [K_ENGRAM_GATHER] = "engram_gather", [K_ENGRAM_PREP] = "engram_prep",
    [K_ENGRAM_GATE] = "engram_gate", [K_GEMM_M1] = "gemm_m1", [K_GEMM_M2] = "gemm_m2", [K_GEMM_M4] = "gemm_m4",
    [K_GEMM_M6] = "gemm_m6", [K_COMP_PROJ] = "comp_proj", [K_DUAL_QKV] = "dual_qkv", [K_Q_ROPE] = "q_rope",
    [K_CSA2] = "csa2", [K_INDEX_KEY] = "index_key", [K_INDEX_IQW] = "index_iqw", [K_INDEX_H32] = "index_h32",
    [K_SELECT] = "select", [K_ATTN] = "attn", [K_INV_ROPE] = "inv_rope", [K_TO_MXFP8] = "to_mxfp8",
    [K_ROUTER] = "router", [K_ROUTER_M16] = "router_m16", [K_SWIGLU] = "swiglu", [K_MOE_GU] = "moe_gu",
    [K_MOE_DN] = "moe_dn", [K_HEAD] = "head48", [K_HEAD16] = "head16", [K_TOP_EXCHANGE] = "top_exchange",
    [K_TAP] = "tap", [K_ZERO] = "zero"};

static Dsv41Plan P, Q;

static int expect_reject(const char *name, const Dsv41Arena *a, const char *want) {
    const char *why = "";
    int r = dsv41_plan_check(&Q, a, &why);
    int good = r && (!want || !strcmp(why, want));   /* want NULL: any rejection */
    printf("mutation %-34s %s (%s)\n", name, good ? "rejected PASS" : "FAIL", r ? why : "accepted");
    memcpy(&Q, &P, sizeof(P));
    return good;
}

static int find(const Dsv41Plan *p, int kernel, int nth) {
    for (uint32_t i = 0; i < p->n; ++i)
        if (p->l[i].kernel == kernel && nth-- == 0) return (int)i;
    return -1;
}

static int check_blobs(int argc, char **argv) {
    int ok = 1, seen = 0;
    for (int k = 0; k < K_COUNT; ++k) {
        const Dsv41KernelInfo *ki = &dsv41_kernels[k];
        if (!ki->blob) continue;
        for (int d = 1; d < argc; ++d) {
            char path[1024];
            snprintf(path, sizeof path, "%s/%s", argv[d], ki->blob);
            FILE *f = fopen(path, "rb");
            if (!f) continue;
            unsigned hdr[4] = {0};
            size_t n = fread(hdr, 4, 4, f);
            fclose(f);
            int good = n == 4 && hdr[0] == ki->lds && hdr[2] == ki->karg_size;
            printf("blob %-34s lds %6u/%6u karg %3u/%3u %s\n", ki->blob, hdr[0], ki->lds, hdr[2], ki->karg_size,
                   good ? "PASS" : "FAIL");
            ok &= good;
            seen++;
            break;
        }
    }
    printf("blob headers checked: %d\n", seen);
    return ok;
}

int main(int argc, char **argv) {
    int ok = 1;
    Dsv41Arena A;
    for (uint32_t flags = 0; flags <= (PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_FUSE_SHARED); ++flags)
    for (uint32_t M = 1; M <= PL_MAX_M; ++M) {
        if ((flags & PL_FUSE_SHARED) && !(flags & PL_FUSE_MOE)) {
            if (M == 1 && dsv41_plan_step(&P, M, flags) == 0) { printf("flags=%u (shared without mode 3) accepted FAIL\n", flags); ok = 0; }
            continue;
        }
        const uint32_t P6 = M * 6, U = P6 < 384 ? P6 : 384, T = U + (P6 - U) / 16;
        Dsv41Arena a;
        if (T != dsv41_moe_tasks_bound(M) || dsv41_arena_init(&a, M, T)) { printf("arena M=%u FAIL\n", M); return 1; }
        if (!dsv41_arena_init(&a, M, T - 1)) { printf("arena M=%u max_tasks %u accepted FAIL\n", M, T - 1); ok = 0; }
        dsv41_arena_init(&a, M, T);
        int r = dsv41_plan_step(&P, M, flags);
        const char *why = "";
        int c = r ? -1 : dsv41_plan_check(&P, &a, &why);
        if (r || c) { printf("flags=%u M=%u plan=%d check=%d (%s) FAIL\n", flags, M, r, c, why); ok = 0; }
        if (M == 6 || M == 96) {
            unsigned hist[K_COUNT] = {0}, hooks = 0, dyn = 0;
            for (uint32_t i = 0; i < P.n; ++i) {
                hist[P.l[i].kernel]++;
                hooks += !dsv41_kernels[P.l[i].kernel].blob;
                dyn += P.l[i].grid_wgs == 0;
            }
            printf("flags=%u M=%-2u launches=%u all-reduces=%u (hooks not built: %u, context-sized grids: %u) arena=%.2f MB\n", flags,
                   M, P.n, P.n_allreduce, hooks, dyn, a.total / 1e6);
            for (int k = 0; k < K_COUNT; ++k)
                if (hist[k]) printf("   %-11s x%u%s\n", knames[k], hist[k], dsv41_kernels[k].blob ? "" : "  (hook)");
        }
        if (M == 96) A = a;
    }
    /* every launch of the M=96 plan: grids within limits, M tile right for GEMMs */
    dsv41_plan_step(&P, 96, 0);
    memcpy(&Q, &P, sizeof(P));
    /* mutations */
    int i;
    i = find(&Q, K_ZERO, 0);
    Q.l[i].kernel = K_EMBED;                                   /* drop the zero before split-K accumulate */
    ok &= expect_reject("no zero before split-K GEMM", &A, "accumulate into a buffer that is not zero");
    i = find(&Q, K_AR_PUSH, 3);
    Q.l[i].lamport_slot = Q.l[find(&Q, K_AR_PUSH, 2)].lamport_slot;
    Q.l[i].wr[0] = (uint8_t)(B_INBOX0 + Q.l[i].lamport_slot);
    ok &= expect_reject("consecutive pushes share a slot", &A, "Lamport slot reused by consecutive all-reduces");
    i = find(&Q, K_HC_SEAM, 5);
    Q.l[i].rd[1] = Q.l[i].wr[0];                               /* stream read = stream write */
    ok &= expect_reject("seam in place (no ping-pong)", &A, "read and write of one buffer");
    i = find(&Q, K_DUAL_QKV, 4);
    { Dsv41Launch t = Q.l[i]; Q.l[i] = Q.l[i - 1]; Q.l[i - 1] = t; }   /* swap with its producer GEMM */
    ok &= expect_reject("dual_qkv before its GEMM", &A, "read before write");
    i = find(&Q, K_ROUTER_M16, 0) >= 0 ? find(&Q, K_ROUTER_M16, 0) : find(&Q, K_ROUTER, 0);
    Q.l[i].kernel = K_ROUTER_M16;                              /* small router at M=96 */
    ok &= expect_reject("router_m16 at M=96", &A, "M above the kernel limit");
    i = find(&Q, K_HC_SEAM, 7);
    Q.l[i].lamport_slot = (uint16_t)((Q.l[i].lamport_slot + 1) % PL_LAMPORT_SLOTS);
    ok &= expect_reject("seam reads the wrong inbox slot", &A, "seam does not read its inbox slot");
    while (Q.n && Q.l[Q.n - 1].kernel != K_HC_SEAM) Q.n--;     /* cut before the final seam */
    Q.n--;
    ok &= expect_reject("final all-reduce never consumed", &A, "inbox slot pushed but never consumed");
    /* PL_FUSE_SHARED: no shared GEMM / swiglu launches; GU/DN grids cover the routed bound + ceil(M/16) */
    {
        const uint32_t F = PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE;
        dsv41_plan_step(&P, 96, F);
        const uint32_t n0 = P.n;
        dsv41_plan_step(&P, 96, F | PL_FUSE_SHARED);
        unsigned sw = 0, gu = 0, dn = 0;
        for (uint32_t j = 0; j < P.n; ++j) {
            sw += P.l[j].kernel == K_SWIGLU; gu += P.l[j].kernel == K_MOE_GU_SH; dn += P.l[j].kernel == K_MOE_DN_SH;
            if (P.l[j].kernel == K_MOE_GU || P.l[j].kernel == K_MOE_DN) { printf("fuse-shared: plain MoE launch left FAIL\n"); ok = 0; break; }
        }
        printf("fuse-shared M=96: %u -> %u launches (%d), swiglu %u, GU_SH %u, DN_SH %u\n", n0, P.n, (int)P.n - (int)n0, sw, gu, dn);
        if (sw || gu != PL_LAYERS || dn != PL_LAYERS || n0 - P.n != 3 * PL_LAYERS) { printf("fuse-shared launch counts FAIL\n"); ok = 0; }
        memcpy(&Q, &P, sizeof(P));
        i = find(&Q, K_MOE_GU_SH, 5);
        Q.l[i].grid_wgs -= 18;                                 /* forgets one shared chunk */
        ok &= expect_reject("fuse-shared: GU grid misses a shared task", &A, "MoE grid does not match the task bound");
        dsv41_plan_step(&Q, 16, F | PL_FUSE_SHARED);
        i = find(&Q, K_MOE_DN_SH, 9);
        Q.l[i].lamport_slot = 0xFFFF; Q.l[i].n_wr = 1;           /* DN_SH M<=16 no longer pushes */
        ok &= expect_reject("fuse-shared: DN_SH without its push", &A, NULL);
    }
    /* PL_SEED_HEAD: K_SEED_HEAD (grid 2020) + compact exchange for M > 16; the dense head16 at M <= 16 */
    {
        const uint32_t F = PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_SEED_HEAD;
        int good = 1;
        for (uint32_t M = 1; M <= PL_MAX_M; ++M) {
            const char *w = "";
            if (dsv41_plan_step(&P, M, F) || dsv41_plan_check(&P, &A, &w) || dsv41_append_draft(&P, M, M < 16 ? M : 16, 1)) { good = 0; break; }
            const int hs = find(&P, K_SEED_HEAD, 0), h16 = find(&P, K_HEAD16, 0), x = find(&P, K_TOP_EXCHANGE, 0);
            good &= M > 16 ? hs >= 0 && P.l[hs].grid_wgs == 2020 && find(&P, K_HEAD, 0) < 0 && x >= 0 && P.l[x].epi == 1
                           : hs < 0 && h16 >= 0 && x >= 0 && P.l[x].epi == 0;
        }
        for (uint32_t M = 17; M <= PL_MAX_M; ++M) {
            const char *w = "";
            if (dsv41_plan_step(&P, M, F) || !dsv41_append_draft(&P, M, (M+5)/6, 0)) { good = 0; break; }
            const int x = find(&P, K_TOP_EXCHANGE, 0);
            if (x < 0) { good = 0; break; }
            P.l[x].epi = 0;
            if (!dsv41_plan_check(&P, &A, &w)) { good = 0; break; }
            if (dsv41_plan_step(&P, M, F & ~PL_SEED_HEAD)) { good = 0; break; }
            const int y = find(&P, K_TOP_EXCHANGE, 0);
            if (y < 0) { good = 0; break; }
            P.l[y].epi = 1;
            if (!dsv41_plan_check(&P, &A, &w)) { good = 0; break; }
        }
        printf("seed head plans M=1..96 (+ DSpark seed append): %s\n", good ? "PASS" : "FAIL");
        ok &= good;
    }
    /* PL_FUSE_ZERO mutations */
    dsv41_plan_step(&P, 96, PL_FUSE_ZERO);
    memcpy(&Q, &P, sizeof(P));
    i = find(&Q, K_TO_MXFP8, 9);
    Q.l[i].zrd = 0;                                            /* consumer forgets to zero */
    ok &= expect_reject("fuse-zero: consumer keeps its input", &A, "accumulate into a buffer that is not zero");
    for (i = (int)Q.n - 1; i >= 0 && Q.l[i].kernel != K_AR_PUSH; --i) {}
    Q.l[i].zrd = 0;                                            /* last MoE push keeps its inputs */
    ok &= expect_reject("fuse-zero: last push keeps inputs", &A, "accumulator not zero at step end");
    memcpy(&Q, &P, sizeof(P));
    /* PL_FUSE_EPI mutations */
    dsv41_plan_step(&P, 96, PL_FUSE_ZERO | PL_FUSE_EPI);
    memcpy(&Q, &P, sizeof(P));
    for (i = 0; i < (int)Q.n && !(Q.l[i].lamport_slot != 0xFFFF && Q.l[i].kernel == K_GEMM_M6); ++i) {}
    Q.l[i].epi_zero = 0;                                       /* wo_b epilogue forgets zero_after */
    ok &= expect_reject("fuse-epi: wo_b push keeps its block", &A, "accumulate into a buffer that is not zero");
    for (i = 0; i < (int)Q.n && !(Q.l[i].lamport_slot != 0xFFFF && Q.l[i].kernel == K_GEMM_M6); ++i) {}
    Q.l[i].lamport_slot = Q.l[i + 1].lamport_slot;             /* epilogue pushes into the slot the seam reads next? */
    Q.l[i].wr[Q.l[i].n_wr - 1] = (uint8_t)(B_INBOX0 + (Q.l[i].lamport_slot + 1) % PL_LAMPORT_SLOTS);
    ok &= expect_reject("fuse-epi: push slot != seam slot", &A, "read before write");
    /* capacity and index guards */
    memcpy(&Q, &P, sizeof(P));
    { Dsv41Arena a1; dsv41_arena_init(&a1, 1, dsv41_moe_tasks_bound(1));
      ok &= expect_reject("M=96 plan on an M=1 arena", &a1, "M above the arena capacity"); }
    { Dsv41Arena at = A; at.max_tasks = dsv41_moe_tasks_bound(96) - 1;   /* hand-built arena, too few tasks */
      ok &= expect_reject("arena with max_tasks one short", &at, "MoE tasks above the arena capacity"); }
    i = find(&Q, K_MOE_GU, 3);
    Q.l[i].grid_wgs = 1;
    ok &= expect_reject("MoE GU grid 1", &A, "MoE grid does not match the task bound");
    memcpy(&Q, &P, sizeof(P));
    i = find(&Q, K_MOE_DN, 0);
    Q.l[i].grid_wgs -= 80;
    ok &= expect_reject("MoE DN grid one task short", &A, "MoE grid does not match the task bound");
    memcpy(&Q, &P, sizeof(P));
    Q.l[find(&Q, K_EMBED, 0)].kernel = K_COUNT;
    ok &= expect_reject("kernel id out of range", &A, "bad kernel id");
    memcpy(&Q, &P, sizeof(P));
    Q.l[find(&Q, K_HC_SEAM, 2)].lamport_slot = 7;
    ok &= expect_reject("Lamport slot out of range", &A, "bad Lamport slot");
    memcpy(&Q, &P, sizeof(P));
    Q.l[find(&Q, K_AR_PUSH, 1)].lamport_slot = 0xFFFF;        /* sentinel slot on a pusher */
    ok &= expect_reject("ar_push with the no-slot sentinel", &A, "push without a slot");
    memcpy(&Q, &P, sizeof(P));
    Q.n = PL_MAX_LAUNCH + 1;
    ok &= expect_reject("launch count above the table", &A, "launch count above PL_MAX_LAUNCH");
    /* big steps: mid-prefill chunks of up to PL_MAX_M_BIG rows (row slabs, router_big) */
    {
        Dsv41Arena B;
        const char *why = "";
        int bad = 0;
        const uint32_t BM = 1024, SL = dsv41_slabs(BM), bigf = PL_FUSE_ZERO | PL_FUSE_EPI | PL_MID_PREFILL;
        bad |= SL != 11 || dsv41_slabs(96) != 1 || dsv41_slabs(97) != 2;
        bad |= dsv41_arena_init(&B, PL_MAX_M_BIG + 1, dsv41_moe_tasks_bound(PL_MAX_M_BIG + 1)) != -1;
        bad |= dsv41_arena_init(&B, BM, dsv41_moe_tasks_bound(BM)) != 0;
        bad |= B.size[B_COUNTERS] != KC_GEMM_BIG + 3072ull * SL;
        bad |= B.size[B_ROUTER_PART] != 4ull * (8 * BM * 384 + SL * 384 + BM * 6);
        bad |= dsv41_plan_step(&P, BM, PL_FUSE_ZERO | PL_FUSE_EPI | PL_SEED_HEAD) != -1;   /* seed head: <= 96 rows */
        bad |= dsv41_plan_step(&P, PL_MAX_M_BIG + 1, bigf) != -1;
        bad |= dsv41_plan_step(&P, BM, bigf) != 0;
        memcpy(&Q, &P, sizeof P);
        bad |= dsv41_append_draft_rows(&Q, BM, 4, BM) != -1;                       /* no verify rows in big steps */
        bad |= dsv41_append_draft_rows(&P, BM, 4, 0) != 0;                         /* seed-only DSpark keys */
        bad |= dsv41_plan_check(&P, &B, &why) != 0;
        uint32_t gemms = 0, routers = 0, heads = 0;
        for (uint32_t i = 0; i < P.n; ++i) {
            const Dsv41Launch *l = &P.l[i];
            bad |= l->M != BM;
            if (l->kernel >= K_GEMM_M1 && l->kernel <= K_GEMM_M6) {
                const uint32_t nb = l->g_g * l->g_n / 32;
                bad |= l->kernel != K_GEMM_M6 || l->grid_wgs != nb * l->g_ks * SL || nb * SL * l->g_ks > 512 * (l->g_ks > 1 ? 1 : 1000);
                gemms++;
            }
            if (l->kernel == K_ROUTER) { bad |= l->grid_wgs != 12u * 8 * SL; routers++; }
            heads += l->kernel == K_HEAD || l->kernel == K_HEAD16 || l->kernel == K_SEED_HEAD || l->kernel == K_TOP_EXCHANGE;
        }
        bad |= !gemms || routers != 39 || heads;   /* mid-prefill trims layer 39 FFN, head and exchange */
        printf("big step M=%u: %u launches, %u GEMMs x %u slabs, %u routers, plan_check %s -> %s\n", BM, P.n, gemms, SL,
               routers, why[0] ? why : "ok", bad ? "FAIL" : "PASS");
        ok &= !bad;
        memcpy(&Q, &P, sizeof P);
        Q.flags = (Q.flags & ~PL_MID_PREFILL) | PL_SEED_HEAD;
        ok &= expect_reject("big step with the seed head", &B, "big step with the seed head");
        Q.l[find(&Q, K_ROUTER, 0)].kernel = K_ROUTER_M16;
        ok &= expect_reject("router_m16 in a big step", &B, "M above the kernel limit");
        Q.l[find(&Q, K_ATTN, 0)].M = PL_MAX_M_BIG + 1;
        ok &= expect_reject("big launch above PL_MAX_M_BIG", &B, NULL);
        ok &= expect_reject("big step in an M=96 arena", &A, "M above the arena capacity");
        /* M <= 96 plans are unchanged by big steps: kernels/plan/tools/plan_hash (baseline in tools/) */
    }
    /* dsv41_launch_big (phase 2 big-blob choice) equals the old "M > PL_MAX_M && big kernel" rule at the default
     * DSV41_DRAFT_MAX 16 on every launch: DSpark decode / seed plans at M 1..96, big plain and mid-prefill steps */
#if DSV41_DRAFT_MAX == 16
    {
        static const int old_big[] = {K_GEMM_M6, K_ROUTER, K_EMBED, K_TAP, K_DNORM, K_DKV, K_HEAD, K_TOP_EXCHANGE};
        uint32_t plans = 0, launches = 0, diff = 0;
        for (uint32_t M = 1; M <= PL_MAX_M_BIG && !diff; M += M < PL_MAX_M ? 1 : 211) {
            for (int kind = 0; kind < 3; ++kind) {   /* 0 DSpark decode, 1 DSpark seed, 2 big plain / mid-prefill */
                const uint32_t f = kind == 2 ? (PL_FUSE_ZERO | PL_FUSE_EPI | (M > PL_MAX_M ? PL_MID_PREFILL : 0))
                                             : (PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE);
                if ((kind < 2) != (M <= PL_MAX_M) || dsv41_plan_step(&P, M, f)) continue;
                if (kind == 0 && dsv41_append_draft(&P, M, (M + 5) / 6, 0)) continue;
                if (kind == 1 && dsv41_append_draft(&P, M, M < 16 ? M : 16, 1)) continue;
                ++plans;
                for (uint32_t i = 0; i < P.n; ++i, ++launches) {
                    int old = 0;
                    for (unsigned k = 0; k < sizeof old_big / sizeof old_big[0]; ++k) old |= P.l[i].kernel == old_big[k];
                    old &= P.l[i].M > PL_MAX_M;
                    if (old != dsv41_launch_big(&P.l[i])) {
                        printf("  launch_big differs: M %u kind %d launch %u kernel %u M %u grid %u\n", M, kind, i,
                               P.l[i].kernel, P.l[i].M, P.l[i].grid_wgs);
                        ++diff; break;
                    }
                }
            }
        }
        printf("launch_big = old big rule at DSV41_DRAFT_MAX 16: %u plans, %u launches: %s\n", plans, launches,
               !diff && plans > 150 ? "PASS" : "FAIL");
        ok &= !diff && plans > 150;
    }
#endif
    /* seam TG opt-ins: for each of the 4 (tg1, tg2) settings every seam / post / mix launch takes the
     * expected tokens per group (tg1 on: M <= 16 -> 1; tg2 on: the rest up to 64 -> 2; else 4) and the grid
     * ceil(M / tg) x 10; other kernels never take a TG variant; all off = the old plan */
    {
        uint32_t seams[4] = {0}, n1[4] = {0}, n2[4] = {0}, bad = 0;
        for (int cfg = 0; cfg < 4 && !bad; ++cfg) {
            const int on1 = cfg & 1, on2 = cfg >> 1;
            dsv41_kernels_use_seam_tg1(on1);
            dsv41_kernels_use_seam_tg2(on2);
            for (uint32_t M = 1; M <= PL_MAX_M_BIG && !bad; M += M < 100 ? 1 : 97) {
                const uint32_t f = PL_FUSE_ZERO | PL_FUSE_EPI | (M > PL_MAX_M ? PL_MID_PREFILL : PL_FUSE_MOE);
                if (dsv41_plan_step(&P, M, f)) continue;
                for (uint32_t i = 0; i < P.n && !bad; ++i) {
                    const Dsv41Launch *l = &P.l[i];
                    const int seam = dsv41_kernel_has_tg1(l->kernel);
                    const uint32_t want = !seam ? 4 : on1 && l->M <= PL_SEAM_TG1_MAX_M ? 1
                                        : on2 && l->M <= PL_SEAM_TG2_MAX_M ? 2 : 4;
                    if (dsv41_launch_seam_tg(l) != want || dsv41_launch_tg1(l) != (want == 1)
                        || dsv41_launch_tg2(l) != (want == 2)) bad = 1;
                    if (seam) {
                        ++seams[cfg]; n1[cfg] += want == 1; n2[cfg] += want == 2;
                        if (l->grid_wgs != (l->M + want - 1) / want * 10) bad = 2;
                    }
                    if (bad) printf("  seam tg: tg1 %d tg2 %d M %u launch %u kernel %u grid %u (%s)\n", on1, on2, M, i,
                                    l->kernel, l->grid_wgs, bad == 1 ? "variant" : "grid");
                }
            }
        }
        dsv41_kernels_use_seam_tg1(0);
        dsv41_kernels_use_seam_tg2(0);
        const int good = !bad && seams[0] > 100 && seams[0] == seams[1] && seams[0] == seams[2] && seams[0] == seams[3]
                         && !n1[0] && !n2[0] && n1[1] > 50 && !n2[1] && !n1[2] && n2[2] > n1[1] && n1[3] == n1[1]
                         && n2[3] > 0 && n2[3] < n2[2] && n1[3] + n2[3] == n2[2];
        printf("seam tg opt-ins: %u seam launches; tg1 only %u on tg1; tg2 only %u on tg2; both %u tg1 + %u tg2: %s\n",
               seams[0], n1[1], n2[2], n1[3], n2[3], good ? "PASS" : "FAIL");
        ok &= good;
    }
    /* seam tg8: with tg1, tg2, tg16 and tg8 on, a seam launch takes tg1 for M <= 16, tg8 for
     * lo < M <= hi, tg2 up to 64 below that, tg16 above 96 outside the tg8 range, else tg4; grid ceil(M / tg) x 10;
     * a custom range moves exactly those launches; off again = the old plan */
    {
        uint32_t n8 = 0, n16 = 0, nseam = 0, bad = 0;
        const uint32_t rng[2][2] = {{PL_SEAM_TG8_MIN_M, PL_SEAM_TG8_MAX_M}, {16, 1024}};
        for (int rr = 0; rr < 2 && !bad; ++rr) {
            const uint32_t lo = rng[rr][0], hi = rng[rr][1];
            dsv41_kernels_use_seam_tg1(1); dsv41_kernels_use_seam_tg2(1); dsv41_kernels_use_seam_tg16(1);
            dsv41_kernels_use_seam_tg8(1, lo, hi);
            for (uint32_t M = 1; M <= PL_MAX_M_BIG && !bad; M += M < 130 ? 1 : 61) {
                const uint32_t f = PL_FUSE_ZERO | PL_FUSE_EPI | (M > PL_MAX_M ? PL_MID_PREFILL : PL_FUSE_MOE);
                if (dsv41_plan_step(&P, M, f)) continue;
                for (uint32_t i = 0; i < P.n && !bad; ++i) {
                    const Dsv41Launch *l = &P.l[i];
                    const int seam = dsv41_kernel_has_tg1(l->kernel);
                    const uint32_t want = !seam ? 4 : l->M <= PL_SEAM_TG1_MAX_M ? 1 : l->M > lo && l->M <= hi ? 8
                                        : l->M > PL_SEAM_TG16_MIN_M ? 16 : l->M <= PL_SEAM_TG2_MAX_M ? 2 : 4;
                    if (dsv41_launch_seam_tg(l) != want || dsv41_launch_tg8(l) != (want == 8) || dsv41_launch_tg16(l) != (want == 16)
                        || dsv41_launch_tg1(l) != (want == 1) || dsv41_launch_tg2(l) != (want == 2)) bad = 1;
                    if (seam) {
                        ++nseam; n8 += want == 8; n16 += want == 16;
                        if (l->grid_wgs != (l->M + want - 1) / want * 10) bad = 2;
                    }
                    if (bad) printf("  seam tg8: range %u..%u M %u launch %u kernel %u grid %u (%s)\n", lo, hi, M, i,
                                    l->kernel, l->grid_wgs, bad == 1 ? "variant" : "grid");
                }
            }
        }
        dsv41_kernels_use_seam_tg8(0, PL_SEAM_TG8_MIN_M, PL_SEAM_TG8_MAX_M);
        dsv41_kernels_use_seam_tg1(0); dsv41_kernels_use_seam_tg2(0); dsv41_kernels_use_seam_tg16(0);
        const int good = !bad && n8 > 100 && n16 > 10 && nseam > n8 + n16;
        printf("seam tg8: %u seam launches, %u tg8, %u tg16 over 2 ranges: %s\n", nseam, n8, n16, good ? "PASS" : "FAIL");
        ok &= good;
    }
    /* big plain decode steps (C512_PLAN.md): logits on every row, K_HEAD (48-row tiles) + exchange _big, no DSpark */
    {
        Dsv41Arena B;
        const char *why = "";
        int bad = 0;
        const uint32_t PM = 512, pf = PL_FUSE_ZERO | PL_FUSE_EPI;
        bad |= dsv41_arena_init(&B, PL_MAX_M_BIG, dsv41_moe_tasks_bound(PL_MAX_M_BIG)) != 0;
        bad |= B.size[B_DTBOX] != 2ull * 4 * 96 * 8 + 2ull * 4 * PL_MAX_M_BIG * 8;
        bad |= dsv41_plan_step(&P, PM, pf) != 0;
        bad |= dsv41_plan_check(&P, &B, &why) != 0;
        const int h = find(&P, K_HEAD, 0), x = find(&P, K_TOP_EXCHANGE, 0);
        bad |= h < 0 || x != h + 1 || x != (int)P.n - 1 || find(&P, K_SEED_HEAD, 0) >= 0 || find(&P, K_HEAD16, 0) >= 0;
        if (!bad) bad |= P.l[h].grid_wgs != 2020u * 11 || P.l[x].grid_wgs != 1 || P.l[x].epi || P.l[x].M != PM ||
                         !dsv41_kernel_needs_big(K_HEAD) || !dsv41_kernel_needs_big(K_TOP_EXCHANGE);
        for (uint32_t i = 0; i < P.n; ++i) bad |= P.l[i].M != PM;
        memcpy(&Q, &P, sizeof P);
        bad |= dsv41_append_draft_rows(&Q, PM, 16, 0) != -1;   /* DSpark stays <= 96 rows outside mid-prefill */
        memcpy(&Q, &P, sizeof P);
        printf("big plain step M=%u: %u launches, head grid %u, plan_check %s -> %s\n", PM, P.n, h >= 0 ? P.l[h].grid_wgs : 0,
               why[0] ? why : "ok", bad ? "FAIL" : "PASS");
        ok &= !bad;
        Q.l[find(&Q, K_HEAD, 0)].kernel = K_HEAD16;
        ok &= expect_reject("head16 in a big plain step", &B, "M above the kernel limit");
        Q.flags |= PL_SEED_HEAD;
        ok &= expect_reject("big plain step with the seed head", &B, "big step with the seed head");
    }
    ok &= check_blobs(argc, argv);
    printf(ok ? "PLAN_OK\n" : "PLAN_FAIL\n");
    return ok ? 0 : 1;
}
