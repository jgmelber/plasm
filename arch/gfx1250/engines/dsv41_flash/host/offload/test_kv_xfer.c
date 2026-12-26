/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * Test of the KV offload copy backend + copy kernel.
 * CPU build (fake kfd): the recorded seg-copy launches run through the CPU build of the same kernel
 * source, in queue order; 4 GPUs. GPU build (-DREAL_KFD, GPU window only): one GPU, 4 virtual ranks,
 * planes in host-visible VRAM, host pages in coherent GTT; the queue runs with kick + sync.
 *   test_kv_xfer BLOB
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dsv41_kv_xfer.h"
#include "dsv41_restore_fit.h"
#ifndef REAL_KFD
#include "../engine/fake_kfd.h"
extern void dsv41_seg_copy_cpu(const Dsv41SegCopyArgs *a);
#define NGPU 4
#else
#define NGPU 1
extern void    kfd_mgpu_kick_all(void);
extern int64_t kfd_mgpu_sync_all(void);
extern void    kfd_mgpu_fini(void);
#endif
#define KFD_ALLOC_VRAM_PUBLIC 0xB0000001u
extern int64_t kfd_mgpu_init(int);
extern void *kfd_mgpu_alloc_vram(int, uint64_t, uint32_t);
extern void *kfd_mgpu_alloc_shared(uint64_t);

static int fails;
#define CHECK(c, ...) do { if (!(c)) { printf("  FAIL " __VA_ARGS__); printf("\n"); ++fails; } } while (0)

#ifdef REAL_KFD
static void run_queue(const Dsv41KvXfer *x) {
    (void)x;
    kfd_mgpu_kick_all();
    if (kfd_mgpu_sync_all() < 0) { printf("sync failed\nKV_XFER_FAIL\n"); kfd_mgpu_fini(); exit(2); }
}
#else
static uint32_t ran;   /* fake log entries already executed */
static void run_queue(const Dsv41KvXfer *x) {
    for (; ran < fake_n; ++ran) {
        const FakeEnq *q = &fake_log[ran];
        if (q->desc != x->code[q->gpu]) continue;
        CHECK(q->sys == 1, "seg copy not enqueued with SYSTEM scope");
        CHECK(q->block_x == 256 && q->lds == 0, "seg copy geometry");
        const Dsv41SegCopyArgs *a = q->karg;
        CHECK(q->grid_x == (a->n_segs ? a->n_segs : 1) * 256, "seg copy grid %u for %u segments", q->grid_x, a->n_segs);
        dsv41_seg_copy_cpu(a);
    }
}
#endif

static uint8_t pattern(int pool, uint32_t plane, uint32_t pid, uint32_t i) {
    return (uint8_t)(pool * 131 + plane * 29 + pid * 7 + i * 13 + (i >> 8));
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s BLOB\n", argv[0]); return 64; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "no blob\n"); return 1; }
    static uint8_t blob[65536];
    const size_t bn = fread(blob, 1, sizeof blob, f);
    fclose(f);
    if (kfd_mgpu_init(NGPU) < 0) { printf("kfd_mgpu_init failed\nKV_XFER_FAIL\n"); return 1; }
    static Dsv41KvXfer x;
    const char *why = "";
    if (dsv41_kv_xfer_init(&x, NGPU, blob, bn, 64, 0, &why)) { printf("init: %s\nKV_XFER_FAIL\n", why); return 1; }

    /* full pool, DSv4.1-like: comp KV data + scales for 3 ratio-2 owners (8 rows) and L20 (16 rows),
     * index K data + scales for 4 owners; plus one odd-sized plane (unaligned path) */
    const uint32_t CAP = 32;
    static const uint32_t bpp[] = {8 * 512, 8 * 16, 8 * 512, 8 * 16, 8 * 512, 8 * 16, 16 * 512, 16 * 16,
                                   8 * 64, 8 * 4, 8 * 64, 8 * 4, 8 * 64, 8 * 4, 16 * 64, 16 * 4, 37};
    const uint32_t NP = sizeof bpp / sizeof bpp[0];
    static Dsv41Plane planes[XF_RANKS][XF_MAX_PLANES];
    uint8_t *mem[XF_RANKS][XF_MAX_PLANES];
    uint32_t page_bytes = 0;
    for (uint32_t p = 0; p < NP; ++p) page_bytes += bpp[p];
    for (int r = 0; r < XF_RANKS; ++r)
        for (uint32_t p = 0; p < NP; ++p) {
            mem[r][p] = kfd_mgpu_alloc_vram(r % NGPU, (size_t)bpp[p] * CAP + 64, KFD_ALLOC_VRAM_PUBLIC);
            if (!mem[r][p]) { printf("alloc failed\nKV_XFER_FAIL\n"); return 1; }
            planes[r][p] = (Dsv41Plane){(uint64_t)(uintptr_t)mem[r][p] + (p == NP - 1 ? 1 : 0), bpp[p], 0};
            uint8_t *b = (uint8_t *)(uintptr_t)planes[r][p].base;
            for (uint32_t pid = 0; pid < CAP; ++pid)
                for (uint32_t i = 0; i < bpp[p]; ++i) b[(size_t)pid * bpp[p] + i] = pattern(0, p, pid, i);   /* replicated */
        }
    CHECK(dsv41_kv_xfer_pool(&x, 0, NP, (const Dsv41Plane (*)[XF_MAX_PLANES])planes, CAP) == 0, "pool");
    {   /* a pool with more planes than seg_cap (64 here) can never fit one H2D page: rejected */
        static Dsv41Plane many[XF_RANKS][XF_MAX_PLANES];
        for (int r = 0; r < XF_RANKS; ++r) for (int p = 0; p < 86; ++p) many[r][p] = (Dsv41Plane){0x1000, 256, 0};
        CHECK(dsv41_kv_xfer_pool(&x, 1, 86, (const Dsv41Plane (*)[XF_MAX_PLANES])many, 8) != 0, "86 planes accepted with seg_cap 64");
    }
    CHECK(x.page_bytes[0] == page_bytes, "page bytes %u vs %u", x.page_bytes[0], page_bytes);
    printf("full page: %u planes, %u bytes\n", NP, page_bytes);

    /* demote pages 3, 9, 20 to host pages h0..h2 */
    uint8_t *host = kfd_mgpu_alloc_shared(8ull * (page_bytes + 16));
    memset(host, 0, 8ull * (page_bytes + 16));
    const uint32_t dem[3] = {3, 9, 20};
    uint64_t last = 0;
    uint32_t want_seg[XF_RANKS] = {0};
    for (int i = 0; i < 3; ++i) {
        for (uint32_t p = 0; p < NP; ++p) want_seg[dsv41_kv_xfer_d2h_rank(&x, 0, p)]++;
        const uint64_t t = dsv41_kv_copy_submit(&x, 0, 0, dem[i], (uint64_t)(uintptr_t)(host + (size_t)i * page_bytes));
        CHECK(t == last + 1, "ticket %llu after %llu", (unsigned long long)t, (unsigned long long)last);
        last = t;
    }
    CHECK(dsv41_kv_copy_done(&x) == 0, "done before any launch");
    CHECK(dsv41_kv_xfer_flush(&x) == 4, "flush launches one per rank");
    /* D2H spreads planes over ranks: rank r has segments for planes p % 4 == r of each page */
    for (int r = 0; r < XF_RANKS; ++r) {
        const Dsv41SegCopyArgs *a = (const Dsv41SegCopyArgs *)((uint8_t *)x.args[r] + ((x.open + XF_BATCHES - 1) % XF_BATCHES) * 64ull);
        CHECK(a->n_segs == want_seg[r], "rank %d D2H segments %u, want %u", r, a->n_segs, want_seg[r]);
    }
    run_queue(&x);
    CHECK(dsv41_kv_copy_done(&x) == last, "done %llu after D2H, want %llu", (unsigned long long)dsv41_kv_copy_done(&x), (unsigned long long)last);
    size_t bad = 0;
    for (int i = 0; i < 3; ++i) {
        uint64_t off = 0;
        for (uint32_t p = 0; p < NP; ++p) {
            for (uint32_t k = 0; k < bpp[p]; ++k) bad += host[(size_t)i * page_bytes + off + k] != pattern(0, p, dem[i], k);
            off += bpp[p];
        }
    }
    CHECK(bad == 0, "D2H host pages: %zu bytes wrong", bad);

    /* wipe all ranks, restore h0..h2 into pages 30, 1, 17 on every rank */
    for (int r = 0; r < XF_RANKS; ++r)
        for (uint32_t p = 0; p < NP; ++p) memset((void *)(uintptr_t)planes[r][p].base, 0, (size_t)bpp[p] * CAP);
    const uint32_t res[3] = {30, 1, 17};
    for (int i = 0; i < 3; ++i) last = dsv41_kv_copy_submit(&x, 1, 0, res[i], (uint64_t)(uintptr_t)(host + (size_t)i * page_bytes));
    dsv41_kv_xfer_flush(&x);
    run_queue(&x);
    CHECK(dsv41_kv_copy_done(&x) == last, "done after H2D");
    bad = 0;
    size_t touched = 0;
    for (int r = 0; r < XF_RANKS; ++r)
        for (uint32_t p = 0; p < NP; ++p) {
            const uint8_t *b = (const uint8_t *)(uintptr_t)planes[r][p].base;
            for (uint32_t pid = 0; pid < CAP; ++pid) {
                int which = -1;
                for (int i = 0; i < 3; ++i) if (res[i] == pid) which = i;
                for (uint32_t k = 0; k < bpp[p]; ++k) {
                    const uint8_t v = b[(size_t)pid * bpp[p] + k];
                    if (which < 0) touched += v != 0;
                    else bad += v != pattern(0, p, dem[which], k);
                }
            }
        }
    CHECK(bad == 0 && touched == 0, "H2D: %zu wrong bytes, %zu bytes outside the restored pages", bad, touched);

    /* long restore submitted at once (as kv_offload begin does): full batches launch + kick on their own */
    {
#ifndef REAL_KFD
        const uint32_t k0 = fake_kicks;
#endif
        uint64_t t = 0;
        for (uint32_t pid = 0; pid < 20; ++pid) {
            const uint64_t ti = dsv41_kv_copy_submit(&x, 1, 0, pid, (uint64_t)(uintptr_t)(host + (size_t)(pid % 3) * page_bytes));
            CHECK(ti == t + 1 || (t == 0 && ti), "long restore submit %u refused", pid);
            t = ti;
        }
#ifndef REAL_KFD
        CHECK(fake_kicks - k0 == 20 / (64 / NP) - (20 % (64 / NP) == 0), "auto kicks %u", fake_kicks - k0);
#endif
        dsv41_kv_xfer_kick(&x);
        run_queue(&x);
        CHECK(dsv41_kv_copy_done(&x) == t, "long restore not done");
        size_t wrong = 0;
        for (int r = 0; r < XF_RANKS; ++r)
            for (uint32_t p = 0; p < NP; ++p)
                for (uint32_t pid = 0; pid < 20; ++pid)
                    for (uint32_t k = 0; k < bpp[p]; ++k)
                        wrong += ((const uint8_t *)(uintptr_t)planes[r][p].base)[(size_t)pid * bpp[p] + k] != pattern(0, p, dem[pid % 3], k);
        CHECK(wrong == 0, "long restore: %zu bytes wrong", wrong);
        printf("long restore 20 pages x %u planes x 4 ranks in one go: %s\n", NP, wrong ? "FAIL" : "PASS");
    }
    /* ring: XF_BATCHES batches in flight without running the queue -> the next open batch is refused,
     * and the refused submit enqueues nothing */
    uint64_t okc = 0, ref0 = x.refused;
    for (int i = 0; i < XF_BATCHES + 1; ++i) {
        for (int j = 0; j < 3; ++j) okc += dsv41_kv_copy_submit(&x, 1, 0, (uint32_t)j, (uint64_t)(uintptr_t)host) != 0;
        dsv41_kv_xfer_flush(&x);
    }
    CHECK(x.refused > ref0, "ring full not refused");
#ifndef REAL_KFD
    {
        const uint32_t n0 = fake_n;
        CHECK(dsv41_kv_copy_submit(&x, 1, 0, 0, (uint64_t)(uintptr_t)host) == 0 && fake_n == n0, "refused submit enqueued work");
    }
#endif
    const uint64_t before = dsv41_kv_copy_done(&x);
    run_queue(&x);
    CHECK(dsv41_kv_copy_done(&x) > before, "done did not advance after running the ring");
    CHECK(dsv41_kv_copy_submit(&x, 1, 0, 2, (uint64_t)(uintptr_t)host) != 0, "submit refused after the ring drained");
    dsv41_kv_xfer_flush(&x);
    run_queue(&x);
    printf("ring: %llu submits accepted, %llu refused\n", (unsigned long long)okc, (unsigned long long)(x.refused - ref0));

    /* in-flight byte budget: 2 restores fit, the 3rd is refused until the first batch lands */
    x.max_inflight_bytes = 2ull * page_bytes * XF_RANKS;
    CHECK(dsv41_kv_copy_submit(&x, 1, 0, 4, (uint64_t)(uintptr_t)host) != 0, "budget 1");
    CHECK(dsv41_kv_copy_submit(&x, 1, 0, 5, (uint64_t)(uintptr_t)host) != 0, "budget 2");
    CHECK(dsv41_kv_copy_submit(&x, 1, 0, 6, (uint64_t)(uintptr_t)host) == 0, "budget 3 not refused");
    dsv41_kv_xfer_flush(&x);
    run_queue(&x);
    CHECK(dsv41_kv_copy_submit(&x, 1, 0, 6, (uint64_t)(uintptr_t)host) != 0, "budget after landing");
    /* bad inputs */
    CHECK(dsv41_kv_copy_submit(&x, 1, 0, CAP, (uint64_t)(uintptr_t)host) == 0, "pid >= capacity accepted");
    CHECK(dsv41_kv_copy_submit(&x, 2, 0, 0, (uint64_t)(uintptr_t)host) == 0, "dir 2 accepted");
    CHECK(dsv41_kv_copy_submit(&x, 0, 1, 0, (uint64_t)(uintptr_t)host) == 0, "unset SWA pool accepted");
    /* D2H balance on the real geometry: full page 16 planes [kv, sc, k, ks] x 4 owners,
     * SWA page 86 planes [data, scales] x 43 layers; bytes per rank over 4 consecutive pages */
    {
        static const uint32_t full[16] = {4096, 128, 512, 32, 4096, 128, 512, 32, 4096, 128, 512, 32, 8192, 256, 1024, 64};
        static Dsv41KvXfer y;
        y.n_rank = 4;
        for (int pool = 0; pool < 2; ++pool) {
            const uint32_t n = pool ? 86 : 16;
            uint64_t load[4] = {0}, tot = 0;
            for (int page = 0; page < 4; ++page) {
                for (uint32_t p = 0; p < n; ++p) {
                    const uint32_t b = pool ? (p & 1 ? 256 : 8192) : full[p];
                    load[dsv41_kv_xfer_d2h_rank(&y, (uint32_t)pool, p)] += b;
                    tot += b;
                }
                y.d2h_ordinal[pool]++;
            }
            uint64_t mx = 0;
            for (int r = 0; r < 4; ++r) if (load[r] > mx) mx = load[r];
            printf("D2H balance %s page x4: rank bytes %llu %llu %llu %llu (max/mean %.3f)\n", pool ? "SWA " : "full",
                   (unsigned long long)load[0], (unsigned long long)load[1], (unsigned long long)load[2], (unsigned long long)load[3],
                   (double)mx * 4 / tot);
            CHECK((double)mx * 4 / tot < 1.08, "D2H imbalance %s", pool ? "SWA" : "full");
        }
    }
    /* restore_fit: when it says 1, every submit of that restore is accepted (no device progress) */
    {
        dsv41_kv_xfer_kick(&x);
        run_queue(&x);
        const uint64_t keep = x.max_inflight_bytes;
        x.max_inflight_bytes = 0;
        int agree = 1, tried = 0;
        for (uint32_t n = 1; n <= CAP; n += 5) {
            const int f = dsv41_restore_fit(&x, n, 0);
            if (f != 1) continue;
            ++tried;
            for (uint32_t pid = 0; pid < n; ++pid) agree &= dsv41_kv_copy_submit(&x, 1, 0, pid, (uint64_t)(uintptr_t)host) != 0;
            dsv41_kv_xfer_kick(&x);
            run_queue(&x);
        }
        CHECK(agree && tried > 0, "restore_fit said 1 but a submit was refused (tried %d)", tried);
        printf("restore_fit: %d fitting restores fully accepted: %s\n", tried, agree ? "PASS" : "FAIL");
        x.max_inflight_bytes = keep;
    }
    /* mutation: a D2H segment 16 bytes short (rank 1's first plane) must leave a detectable hole */
    {
        uint8_t *h = kfd_mgpu_alloc_shared(page_bytes + 16);
        memset(h, 0, page_bytes + 16);
        dsv41_kv_xfer_flush(&x);   /* drain: the mutated batch holds only this page */
        run_queue(&x);
        const uint32_t slot = x.open;
        uint32_t mp = 0;
        while (dsv41_kv_xfer_d2h_rank(&x, 0, mp) != 1) ++mp;   /* rank 1's first plane of this page */
        CHECK(dsv41_kv_copy_submit(&x, 0, 0, 30, (uint64_t)(uintptr_t)h) != 0, "mutation submit refused");
        x.segs[1][(uint64_t)slot * x.seg_cap].bytes -= 16;
        dsv41_kv_xfer_flush(&x);
        run_queue(&x);
        size_t wrong = 0;
        uint64_t off = 0;
        for (uint32_t p = 0; p < NP; ++p) {
            for (uint32_t k = 0; k < bpp[p]; ++k) wrong += h[off + k] != pattern(0, p, 3, k);   /* page 30 holds page 3 */
            off += bpp[p];
        }
        /* exactly the last 16 bytes of that plane stay 0 */
        size_t zero_pattern = 0;
        for (uint32_t k = bpp[mp] - 16; k < bpp[mp]; ++k) zero_pattern += pattern(0, mp, 3, k) == 0;
        printf("mutation short D2H segment: %s (%zu bytes wrong, expected %zu)\n", wrong == 16 - zero_pattern ? "caught PASS" : "FAIL",
               wrong, 16 - zero_pattern);
        fails += wrong != 16 - zero_pattern;
    }
#ifdef REAL_KFD
    kfd_mgpu_fini();
#endif
    printf(fails ? "KV_XFER_FAIL (%d)\n" : "KV_XFER_OK\n", fails);
    return fails != 0;
}
