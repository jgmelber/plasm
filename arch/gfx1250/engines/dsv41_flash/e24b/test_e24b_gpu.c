/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/e24b/test_e24b_gpu.c
 * 1-GPU Validation & Microbenchmark Harness for DeepSeek-V4.1-Flash E2-4b Engram
 *
 * Covers both kernels:
 *   0. k_dsv41_engram_gather.bin (grid_x = M * 24, block_x = 64,  LDS = 0 B)
 *   1. k_dsv41_engram_gate.bin   (grid_x = M * 4,  block_x = 256, LDS = 96 B)
 *
 * Usage:
 *   test_e24b_gpu BLOBDIR CASE.bin [CASE.bin ...] [--dry | --gpu DEV] [--bench ITERS]
 *
 * Safety discipline:
 *   - Default mode is --dry: audits both kernel descriptors, parses every
 *     fixture, verifies CPU host hasher/rollback/gather/gate contracts, enforces
 *     ZERO 0xFF E8M0 scale bytes, verifies alignment contracts & virtual
 *     kernarg structs, and exits 0 with E24B_DRY_OK WITHOUT ever opening /dev/kfd.
 *   - --gpu DEV: allocates 512-slot 4 KiB 0xA5-guarded buffers (logging stderr
 *     when full), uses host-pinned UVA (kfd_mgpu_alloc_shared) for Engram tables,
 *     pre-fills outputs with 0xFF/NaN sentinels, tests BOTH out-of-place and
 *     in-place (s_out == s_in) gate modes, verifies outputs + guard bands, and
 *     tears down KFD cleanly on every exit path.
 * ============================================================================ */

#define _POSIX_C_SOURCE 200809L

#include "dsv41_engram_abi.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- Plasm KFD Multi-GPU Runtime (arch/gfx1250/runtime/kfd_mgpu.asm) ---- */
#define KFD_MEM_VRAM          0x00000001u
#define KFD_MEM_WRITABLE      0x80000000u
#define KFD_MEM_EXECUTABLE    0x40000000u
#define KFD_MEM_PUBLIC        0x20000000u
#define KFD_MEM_NO_SUBSTITUTE 0x10000000u
#define KFD_ALLOC_VRAM_PUBLIC (KFD_MEM_VRAM | KFD_MEM_WRITABLE | KFD_MEM_PUBLIC | KFD_MEM_NO_SUBSTITUTE)
#define KFD_ALLOC_VRAM_EXEC   (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)

_Static_assert(KFD_ALLOC_VRAM_PUBLIC == 0xB0000001u, "kfd_pub_flags");
_Static_assert(KFD_ALLOC_VRAM_EXEC   == 0xF0000001u, "kfd_exec_flags");

extern int64_t kfd_mgpu_init(int n_gpus);
extern void   *kfd_mgpu_alloc_vram(int gpu, uint64_t size, uint32_t flags);
extern void   *kfd_mgpu_alloc_shared(uint64_t size);
extern void    kfd_mgpu_enqueue(int gpu, void *desc_va, void *kernarg_va,
                                uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes);
extern int64_t kfd_mgpu_sync_all(void);
extern void    kfd_mgpu_fini(void);

/* ---- Unified Fixture Format (DSV4E24B) ---- */
#define E24B_CASE_MAGIC    "DSV4E24B"
#define E24B_CASE_VERSION  1U

enum E24bKernelKind {
    E24B_K_ENGRAM_GATHER = 0,
    E24B_K_ENGRAM_GATE   = 1,
    E24B_K_COUNT         = 2
};

#define GATE_FIX_INPLACE  (1U << 0)
#define GATE_FIX_HAS_MASK (1U << 1)

typedef struct E24bCaseHdr {
    char     magic[8];
    uint32_t version;
    uint32_t kind;
    uint32_t M;
    uint32_t param0;     /* gather: total_rows */
    uint32_t param1;     /* gather: layer_id */
    uint32_t flags;      /* gather: abi flags; gate: GATE_FIX_* */
    uint32_t kv_is_f32;  /* gate: 0=BF16, 1=FP32 */
    char     name[32];
    uint32_t sec_bytes[8];
    uint32_t seed;
    uint32_t _res[6];
} E24bCaseHdr;

_Static_assert(sizeof(E24bCaseHdr) == 128, "E24bCaseHdr_size");

typedef struct E24bCase {
    uint8_t       *raw;
    size_t         raw_size;
    E24bCaseHdr    hdr;
    const uint8_t *sec[8];
} E24bCase;

typedef struct KernelBlob {
    const char *filename;
    uint32_t    want_ka;
    uint32_t    want_lds;
    uint32_t    block_x;
    uint8_t    *blob;
    size_t      size;
    void       *code_va;
} KernelBlob;

static KernelBlob g_kernels[E24B_K_COUNT] = {
    { "k_dsv41_engram_gather.bin", sizeof(Dsv41EngramGatherArgs), 0U,
      DSV41_ENGRAM_GATHER_BLOCK_X, NULL, 0, NULL },
    { "k_dsv41_engram_gate.bin",   sizeof(Dsv41EngramGateArgs), DSV41_ENGRAM_GATE_LDS_BYTES,
      DSV41_ENGRAM_GATE_BLOCK_X, NULL, 0, NULL },
};

/* ---- 4 KiB 0xA5 Guarded Buffer Registry (512 slots, stderr on full) ---- */
#define GUARD_BYTES 4096U
#define GUARD_BYTE  0xA5U
#define MAX_BUFS    512U

typedef struct GuardBuf {
    const char *label;
    uint8_t    *payload;
    size_t      n_bytes;
} GuardBuf;

static GuardBuf g_bufs[MAX_BUFS];
static size_t   g_nbufs = 0;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static size_t count_ff(const uint8_t *p, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (p[i] == 0xFFU) bad++;
    }
    return bad;
}

static uint8_t *slurp(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long len = ftell(f);
    if (len <= 0) { fprintf(stderr, "ERROR: invalid size for %s\n", path); fclose(f); return NULL; }
    rewind(f);
    uint8_t *b = (uint8_t *)malloc((size_t)len);
    if (!b) { fprintf(stderr, "ERROR: malloc(%ld) failed for %s\n", len, path); fclose(f); return NULL; }
    if (fread(b, 1, (size_t)len, f) != (size_t)len) {
        fprintf(stderr, "ERROR: short read on %s\n", path);
        free(b);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_sz = (size_t)len;
    return b;
}

static int verify_blob(const KernelBlob *kb) {
    if (!kb->blob || kb->size <= 256U || (kb->size % 4U) != 0U) {
        fprintf(stderr, "ERROR: %s: bad blob size %zu\n", kb->filename, kb->size);
        return 0;
    }
    const uint8_t *b = kb->blob;
    uint32_t lds   = rd32(b + 0x00);
    uint32_t priv  = rd32(b + 0x04);
    uint32_t ka    = rd32(b + 0x08);
    uint32_t res0  = rd32(b + 0x0C);
    uint64_t entry = rd64(b + 0x10);
    uint32_t rsrc1 = rd32(b + 0x30);
    uint32_t rsrc2 = rd32(b + 0x34);
    uint16_t props = rd16(b + 0x38);

    if (lds != kb->want_lds || priv != 0U || res0 != 0U || ka != kb->want_ka || entry != 256ULL) {
        fprintf(stderr, "ERROR: %s: desc mismatch lds=%u(want %u) priv=%u ka=%u(want %u) entry=%llu\n",
                kb->filename, lds, kb->want_lds, priv, ka, kb->want_ka, (unsigned long long)entry);
        return 0;
    }
    for (size_t i = 0x40; i < 0x100; i++) {
        if (b[i] != 0U) {
            fprintf(stderr, "ERROR: %s: non-zero pad byte at +0x%zx\n", kb->filename, i);
            return 0;
        }
    }
    uint32_t gran_vgpr = rsrc1 & 0x3FU;
    uint32_t gran_sgpr = (rsrc1 >> 6) & 0xFU;
    uint32_t scratch   = rsrc2 & 1U;
    uint32_t tgid_x    = (rsrc2 >> 7) & 1U;
    if (gran_sgpr != 0U || scratch != 0U || tgid_x != 1U || (props & 0x0408U) != 0x0408U) {
        fprintf(stderr, "ERROR: %s: rsrc1=0x%08x rsrc2=0x%08x props=0x%04x\n",
                kb->filename, rsrc1, rsrc2, props);
        return 0;
    }
    printf("[KDESC] %-28s %5zuB (code %4zuB) ka=%2uB lds=%2uB priv=0B vgprs=%2u(g=%u) OK\n",
           kb->filename, kb->size, kb->size - 256U, ka, lds, (gran_vgpr + 1U) * 16U, gran_vgpr);
    return 1;
}

static int check_align(const char *tag, const char *field, uint64_t addr, uint32_t align) {
    if ((addr & (uint64_t)(align - 1U)) != 0ULL) {
        fprintf(stderr, "ERROR: %s: %s addr 0x%llx not %uB-aligned\n",
                tag, field, (unsigned long long)addr, align);
        return 0;
    }
    return 1;
}

static int parse_and_audit_case(const char *path, E24bCase *c) {
    memset(c, 0, sizeof(*c));
    c->raw = slurp(path, &c->raw_size);
    if (!c->raw || c->raw_size < sizeof(E24bCaseHdr)) {
        fprintf(stderr, "ERROR: %s: truncated fixture\n", path);
        return 0;
    }
    memcpy(&c->hdr, c->raw, sizeof(E24bCaseHdr));
    const E24bCaseHdr *h = &c->hdr;
    if (memcmp(h->magic, E24B_CASE_MAGIC, 8) != 0 || h->version != E24B_CASE_VERSION || h->kind >= E24B_K_COUNT) {
        fprintf(stderr, "ERROR: %s: bad header magic/version/kind\n", path);
        return 0;
    }
    size_t off = sizeof(E24bCaseHdr);
    for (int s = 0; s < 8; s++) {
        c->sec[s] = h->sec_bytes[s] ? (c->raw + off) : NULL;
        off += h->sec_bytes[s];
    }
    if (off != c->raw_size) {
        fprintf(stderr, "ERROR: %s: size mismatch parsed=%zu file=%zu\n", path, off, c->raw_size);
        return 0;
    }

    if (h->kind == E24B_K_ENGRAM_GATHER) {
        size_t elem_sz = (h->flags & DSV41_ENGRAM_FLAG_ROW_IDS_I64) ? 8U : 4U;
        size_t want_rids = (size_t)h->M * DSV41_ENGRAM_N_COLS * elem_sz;
        size_t want_tw   = (size_t)h->param0 * DSV41_ENGRAM_HEAD_DIM;
        size_t want_ts   = (size_t)h->param0 * DSV41_ENGRAM_HEAD_SCALES;
        size_t want_ox   = (size_t)h->M * DSV41_ENGRAM_WKV_IN;
        size_t want_oxs  = (size_t)h->M * DSV41_ENGRAM_WKV_IN_SCALES;
        if (h->sec_bytes[0] != want_rids || h->sec_bytes[1] != want_tw || h->sec_bytes[2] != want_ts ||
            h->sec_bytes[3] != want_ox || h->sec_bytes[4] != want_oxs) {
            fprintf(stderr, "ERROR: %s: gather section size mismatch\n", h->name);
            return 0;
        }
        if (count_ff(c->sec[2], want_ts) != 0 || count_ff(c->sec[4], want_oxs) != 0) {
            fprintf(stderr, "ERROR: %s: 0xFF E8M0 scale found in fixture!\n", h->name);
            return 0;
        }
        /* Audit virtual 4 KiB-guarded kernarg alignments + CPU gather reference */
        uint64_t v_ox = 0x10000000ULL + GUARD_BYTES;
        uint64_t v_oxs = v_ox + ((want_ox + 4095ULL) & ~4095ULL) + 2ULL * GUARD_BYTES;
        if (!check_align(h->name, "out_x", v_ox, DSV41_ENGRAM_ALIGN_FP8) ||
            !check_align(h->name, "out_xs", v_oxs, DSV41_ENGRAM_ALIGN_SCALE)) {
            return 0;
        }
        uint8_t *chk_x  = (uint8_t *)malloc(want_ox);
        uint8_t *chk_xs = (uint8_t *)malloc(want_oxs);
        if (!chk_x || !chk_xs) { free(chk_x); free(chk_xs); return 0; }
        Dsv41EngramGatherArgs ga = {
            c->sec[0], c->sec[1], c->sec[2], chk_x, chk_xs,
            h->M, h->flags, (uint64_t)h->param0, 0ULL
        };
        int rc = dsv41_engram_cpu_gather(&ga);
        int ok = (rc == 0) && (memcmp(chk_x, c->sec[3], want_ox) == 0) &&
                 (memcmp(chk_xs, c->sec[4], want_oxs) == 0);
        free(chk_x);
        free(chk_xs);
        if (!ok) {
            fprintf(stderr, "ERROR: %s: CPU gather self-check mismatch (rc=%d)\n", h->name, rc);
            return 0;
        }
        printf("[DRY]   %-28s GATHER M=%2u WGs=%4u rows=%4u i64=%u 0xFF=0 -> OK\n",
               h->name, h->M, dsv41_engram_gather_wgs(h->M), h->param0,
               (h->flags & DSV41_ENGRAM_FLAG_ROW_IDS_I64) ? 1U : 0U);
    } else {
        size_t want_s  = (size_t)h->M * DSV41_ENGRAM_HC_MULT * DSV41_ENGRAM_HIDDEN * 2U;
        size_t want_kv = (size_t)h->M * DSV41_ENGRAM_WKV_OUT * (h->kv_is_f32 ? 4U : 2U);
        size_t want_gw = (size_t)DSV41_ENGRAM_HC_MULT * DSV41_ENGRAM_HIDDEN * 4U;
        size_t want_mk = (h->flags & GATE_FIX_HAS_MASK) ? (size_t)h->M : 0U;
        if (h->sec_bytes[0] != want_s || h->sec_bytes[1] != want_kv || h->sec_bytes[2] != want_gw ||
            h->sec_bytes[3] != want_mk || h->sec_bytes[4] != want_s) {
            fprintf(stderr, "ERROR: %s: gate section size mismatch\n", h->name);
            return 0;
        }
        uint16_t *chk_out = (uint16_t *)malloc(want_s);
        if (!chk_out) return 0;
        memcpy(chk_out, c->sec[0], want_s);
        Dsv41EngramGateArgs ga = {
            (h->flags & GATE_FIX_INPLACE) ? chk_out : (const uint16_t *)c->sec[0],
            c->sec[1],
            (const float *)c->sec[2],
            (h->flags & GATE_FIX_HAS_MASK) ? c->sec[3] : NULL,
            chk_out,
            h->M, h->kv_is_f32, 0U, {0U, 0U, 0U}
        };
        dsv41_engram_gate_cpu_ref(&ga);
        int ok = (memcmp(chk_out, c->sec[4], want_s) == 0);
        free(chk_out);
        if (!ok) {
            fprintf(stderr, "ERROR: %s: CPU gate self-check mismatch\n", h->name);
            return 0;
        }
        printf("[DRY]   %-28s GATE   M=%2u WGs=%4u kv=%-4s inplace=%u mask=%u -> OK\n",
               h->name, h->M, dsv41_engram_gate_wgs(h->M),
               h->kv_is_f32 ? "F32" : "BF16",
               (h->flags & GATE_FIX_INPLACE) ? 1U : 0U,
               (h->flags & GATE_FIX_HAS_MASK) ? 1U : 0U);
    }
    return 1;
}

/* ---- Guarded Allocation Helpers (--gpu only) ---- */
static void *guarded_alloc(int dev, int shared_uva, const char *label, size_t n_bytes) {
    if (g_nbufs >= MAX_BUFS) {
        fprintf(stderr, "ERROR: guarded buffer table full (MAX_BUFS=%u) while reserving %s (%zu B)\n",
                MAX_BUFS, label, n_bytes);
        return NULL;
    }
    size_t alloc_sz = n_bytes + 2U * GUARD_BYTES;
    uint8_t *raw = shared_uva
        ? (uint8_t *)kfd_mgpu_alloc_shared((uint64_t)alloc_sz)
        : (uint8_t *)kfd_mgpu_alloc_vram(dev, (uint64_t)alloc_sz, KFD_ALLOC_VRAM_PUBLIC);
    if (!raw) {
        fprintf(stderr, "ERROR: %s alloc(%zu B) failed for %s\n",
                shared_uva ? "kfd_mgpu_alloc_shared" : "kfd_mgpu_alloc_vram", alloc_sz, label);
        return NULL;
    }
    memset(raw, GUARD_BYTE, GUARD_BYTES);
    memset(raw + GUARD_BYTES + n_bytes, GUARD_BYTE, GUARD_BYTES);
    g_bufs[g_nbufs].label   = label;
    g_bufs[g_nbufs].payload = raw + GUARD_BYTES;
    g_bufs[g_nbufs].n_bytes = n_bytes;
    g_nbufs++;
    return raw + GUARD_BYTES;
}

static int check_all_guards(const char *tag) {
    int ok = 1;
    for (size_t i = 0; i < g_nbufs; i++) {
        const uint8_t *lo = g_bufs[i].payload - GUARD_BYTES;
        const uint8_t *hi = g_bufs[i].payload + g_bufs[i].n_bytes;
        for (size_t j = 0; j < GUARD_BYTES; j++) {
            if (lo[j] != GUARD_BYTE) {
                fprintf(stderr, "ERROR: %s: LOW guard corrupted in %s at -%zu (0x%02x)\n",
                        tag, g_bufs[i].label, GUARD_BYTES - j, lo[j]);
                ok = 0;
                break;
            }
        }
        for (size_t j = 0; j < GUARD_BYTES; j++) {
            if (hi[j] != GUARD_BYTE) {
                fprintf(stderr, "ERROR: %s: HIGH guard corrupted in %s at +%zu (0x%02x)\n",
                        tag, g_bufs[i].label, j, hi[j]);
                ok = 0;
                break;
            }
        }
    }
    return ok;
}

static int dispatch_sync(int dev, uint32_t kind, void *ka_va, uint32_t wgs, const char *tag) {
    __sync_synchronize();
    kfd_mgpu_enqueue(dev, g_kernels[kind].code_va, ka_va,
                     wgs * g_kernels[kind].block_x, g_kernels[kind].block_x,
                     g_kernels[kind].want_lds);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) {
        fprintf(stderr, "ERROR: %s: kfd_mgpu_sync_all failed (%lld)\n", tag, (long long)rc);
        return -2;
    }
    if (!check_all_guards(tag)) return -1;
    return 0;
}

static int run_gpu_case(int dev, const E24bCase *c, int bench) {
    const E24bCaseHdr *h = &c->hdr;
    void *ka_va = NULL;
    uint32_t wgs = 0;
    double rel = 0.0;
    size_t bad = 0;
    int ok = 1;

    if (h->kind == E24B_K_ENGRAM_GATHER) {
        /* Host-pinned UVA single-copy table (kfd_mgpu_alloc_shared) -> VRAM output! */
        uint8_t *d_rids = (uint8_t *)guarded_alloc(dev, 0, "gath.rids", h->sec_bytes[0]);
        uint8_t *h_tw   = (uint8_t *)guarded_alloc(dev, 1, "gath.uva_table_w", h->sec_bytes[1]);
        uint8_t *h_ts   = (uint8_t *)guarded_alloc(dev, 1, "gath.uva_table_s", h->sec_bytes[2]);
        uint8_t *d_ox   = (uint8_t *)guarded_alloc(dev, 0, "gath.out_x", h->sec_bytes[3]);
        uint8_t *d_oxs  = (uint8_t *)guarded_alloc(dev, 0, "gath.out_xs", h->sec_bytes[4]);
        Dsv41EngramGatherArgs *ka = (Dsv41EngramGatherArgs *)guarded_alloc(dev, 0, "gath.ka", sizeof(*ka));
        if (!d_rids || !h_tw || !h_ts || !d_ox || !d_oxs || !ka) return -1;

        memcpy(d_rids, c->sec[0], h->sec_bytes[0]);
        memcpy(h_tw,   c->sec[1], h->sec_bytes[1]);
        memcpy(h_ts,   c->sec[2], h->sec_bytes[2]);
        /* 0xFF NaN output pre-fills */
        memset(d_ox,  0xFF, h->sec_bytes[3]);
        memset(d_oxs, 0xFF, h->sec_bytes[4]);

        Dsv41EngramGatherArgs k = {
            d_rids, h_tw, h_ts, d_ox, d_oxs,
            h->M, h->flags, (uint64_t)h->param0, 0ULL
        };
        memcpy(ka, &k, sizeof(k));
        ka_va = ka;
        wgs = dsv41_engram_gather_wgs(h->M);

        int rc = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
        if (rc != 0) return rc;

        bad += count_ff(d_oxs, h->sec_bytes[4]);
        for (size_t i = 0; i < h->sec_bytes[3]; i++) {
            if (d_ox[i] != c->sec[3][i]) bad++;
        }
        for (size_t i = 0; i < h->sec_bytes[4]; i++) {
            if (d_oxs[i] != c->sec[4][i]) bad++;
        }
        ok = (bad == 0);
    } else {
        int inplace = (h->flags & GATE_FIX_INPLACE) != 0U;
        int has_mask = (h->flags & GATE_FIX_HAS_MASK) != 0U;
        size_t s_bytes = h->sec_bytes[0];
        size_t n_elems = s_bytes / 2U;

        uint16_t *d_sin  = (uint16_t *)guarded_alloc(dev, 0, "gate.s_in", s_bytes);
        uint8_t  *d_kv   = (uint8_t  *)guarded_alloc(dev, 0, "gate.kv", h->sec_bytes[1]);
        float    *d_gw   = (float    *)guarded_alloc(dev, 0, "gate.gw", h->sec_bytes[2]);
        uint8_t  *d_mask = has_mask ? (uint8_t *)guarded_alloc(dev, 0, "gate.mask", h->sec_bytes[3]) : NULL;
        uint16_t *d_sout = inplace ? d_sin : (uint16_t *)guarded_alloc(dev, 0, "gate.s_out", s_bytes);
        Dsv41EngramGateArgs *ka = (Dsv41EngramGateArgs *)guarded_alloc(dev, 0, "gate.ka", sizeof(*ka));
        if (!d_sin || !d_kv || !d_gw || (has_mask && !d_mask) || !d_sout || !ka) return -1;

        memcpy(d_sin, c->sec[0], s_bytes);
        memcpy(d_kv,  c->sec[1], h->sec_bytes[1]);
        memcpy(d_gw,  c->sec[2], h->sec_bytes[2]);
        if (has_mask) memcpy(d_mask, c->sec[3], h->sec_bytes[3]);
        if (!inplace) memset(d_sout, 0xFF, s_bytes); /* BF16 NaN sentinel pre-fill */

        Dsv41EngramGateArgs k = {
            d_sin, d_kv, d_gw, d_mask, d_sout,
            h->M, h->kv_is_f32, 0U, {0U, 0U, 0U}
        };
        memcpy(ka, &k, sizeof(k));
        ka_va = ka;
        wgs = dsv41_engram_gate_wgs(h->M);

        int rc = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
        if (rc != 0) return rc;

        const uint16_t *ref_u16 = (const uint16_t *)c->sec[4];
        const uint16_t *in_u16  = (const uint16_t *)c->sec[0];
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < n_elems; i++) {
            uint32_t m = (uint32_t)(i / ((size_t)DSV41_ENGRAM_HC_MULT * DSV41_ENGRAM_HIDDEN));
            uint16_t gv = d_sout[i];
            uint16_t rv = ref_u16[i];
            if (has_mask && c->sec[3][m] == 0U) {
                /* Masked token MUST be bit-identical to s_in! */
                if (gv != in_u16[i]) bad++;
                continue;
            }
            float gf = bf16_to_f32(gv);
            float rf = bf16_to_f32(rv);
            if (!isfinite(gf)) { bad++; continue; }
            double diff = (double)gf - (double)rf;
            num += diff * diff;
            den += (double)rf * (double)rf;
        }
        rel = (den > 0.0) ? sqrt(num / den) : sqrt(num);
        if (rel > 2e-3 || bad > 0) ok = 0;

        /* For benching in-place, restore s_in only once; kernel stays finite across bench iters */
    }

    printf("[GPU]   %-28s M=%2u WGs=%4u rel=%.2e bad=%zu guards=ok -> %s\n",
           h->name, h->M, wgs, rel, bad, ok ? "PASS" : "FAIL");

    if (ok && bench > 0 && ka_va) {
        uint64_t t0 = now_ns();
        for (int i = 0; i < bench; i++) {
            kfd_mgpu_enqueue(dev, g_kernels[h->kind].code_va, ka_va,
                             wgs * g_kernels[h->kind].block_x, g_kernels[h->kind].block_x,
                             g_kernels[h->kind].want_lds);
        }
        int64_t rc = kfd_mgpu_sync_all();
        uint64_t t1 = now_ns();
        if (rc < 0) return -2;
        printf("[BENCH] %-28s %.2f us/launch (%d iters)\n",
               h->name, (double)(t1 - t0) / 1e3 / (double)bench, bench);
    }
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    int dry = 1, dev = 0, bench = 0, ncases = 0;
    const char *case_paths[128];

    if (argc < 3) {
        fprintf(stderr, "usage: %s BLOBDIR CASE.bin... [--dry | --gpu DEV] [--bench N]\n", argv[0]);
        return 64;
    }
    const char *blobdir = argv[1];
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--dry")) {
            dry = 1;
        } else if (!strcmp(argv[i], "--gpu") && i + 1 < argc) {
            dry = 0;
            dev = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--bench") && i + 1 < argc) {
            bench = atoi(argv[++i]);
        } else if (ncases < 128) {
            case_paths[ncases++] = argv[i];
        }
    }
    if (ncases == 0) {
        fprintf(stderr, "ERROR: no fixture files provided\n");
        return 64;
    }

    for (int i = 0; i < E24B_K_COUNT; i++) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", blobdir, g_kernels[i].filename);
        g_kernels[i].blob = slurp(path, &g_kernels[i].size);
        if (!verify_blob(&g_kernels[i])) return 1;
    }

    static E24bCase cases[128];
    for (int i = 0; i < ncases; i++) {
        if (!parse_and_audit_case(case_paths[i], &cases[i])) return 1;
    }

    if (dry) {
        printf("E24B_DRY_OK (%d kernels, %d fixtures audited, 0 GPU access)\n", E24B_K_COUNT, ncases);
        return 0;
    }

    if (kfd_mgpu_init(dev + 1) < 0) {
        fprintf(stderr, "ERROR: kfd_mgpu_init(%d) failed\n", dev + 1);
        return 1;
    }
    for (int i = 0; i < E24B_K_COUNT; i++) {
        size_t csz = (g_kernels[i].size + 8191U) & ~(size_t)4095U;
        uint8_t *code = (uint8_t *)kfd_mgpu_alloc_vram(dev, (uint64_t)csz, KFD_ALLOC_VRAM_EXEC);
        if (!code) {
            fprintf(stderr, "ERROR: kfd_mgpu_alloc_vram exec failed for %s\n", g_kernels[i].filename);
            kfd_mgpu_fini();
            return 1;
        }
        memset(code, 0, csz);
        memcpy(code, g_kernels[i].blob, g_kernels[i].size);
        __sync_synchronize();
        if (memcmp(code, g_kernels[i].blob, g_kernels[i].size) != 0) {
            fprintf(stderr, "ERROR: exec code readback mismatch for %s\n", g_kernels[i].filename);
            kfd_mgpu_fini();
            return 1;
        }
        g_kernels[i].code_va = code;
    }

    int fails = 0;
    for (int i = 0; i < ncases; i++) {
        int r = run_gpu_case(dev, &cases[i], bench);
        if (r == -2) { fails++; break; }
        if (r != 0) fails++;
    }
    kfd_mgpu_fini();
    printf(fails ? "E24B_GPU_FAIL (%d)\n" : "E24B_GPU_PASS (%d cases)\n", fails ? fails : ncases);
    return fails ? 1 : 0;
}
