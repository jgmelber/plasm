/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/e24a/test_e24a_gpu.c
 * 1-GPU Validation & Microbenchmark Harness for DeepSeek-V4.1-Flash E2-4a
 *
 * Covers all 6 kernels:
 *   0. k_dsv41_dual_qkv_prep.bin
 *   1. k_dsv41_q_rope_pack.bin
 *   2. k_dsv41_csa2_compress.bin
 *   3. k_dsv41_inv_rope_pack.bin
 *   4. k_dsv41_shared_swiglu_pad.bin
 *   5. k_dsv41_bf16_to_mxfp8.bin
 *
 * Usage:
 *   test_e24a_gpu BLOBDIR CASE.bin [CASE.bin ...] [--dry | --gpu DEV] [--bench ITERS]
 *
 * Safety discipline:
 *   - Default mode is --dry: audits all 6 kernel descriptors, parses every
 *     fixture, enforces ZERO 0xFF E8M0 scale bytes, checks exact alignment
 *     contracts (rot >=8B, fp8 >=16B, scale >=4B, latent_bf16 >=32B), builds
 *     virtual kernarg structs & 4 KiB guard bounds, and exits 0 with
 *     E24A_DRY_OK WITHOUT ever opening /dev/kfd.
 *   - --gpu DEV: allocates 1024-slot 4 KiB 0xA5-guarded VRAM buffers (logging
 *     stderr on reserve()==NULL), pre-fills outputs with 0xFF/NaN sentinels,
 *     dispatches each kernel, verifies exact outputs + untouched scatter rows
 *     + guard bands, and tears down KFD cleanly on every exit path.
 * ============================================================================ */

#define _POSIX_C_SOURCE 200809L

#include "dsv41_e24a_abi.h"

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
extern void    kfd_mgpu_enqueue(int gpu, void *desc_va, void *kernarg_va,
                                uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes);
extern int64_t kfd_mgpu_sync_all(void);
extern void    kfd_mgpu_fini(void);

/* ---- Unified Fixture Format (DSV4E24A) ---- */
#define E24A_CASE_MAGIC   "DSV4E24A"
#define E24A_CASE_VERSION 1U

enum E24aKernelKind {
    E24A_K_DUAL_QKV_PREP     = 0,
    E24A_K_Q_ROPE_PACK       = 1,
    E24A_K_CSA2_COMPRESS     = 2,
    E24A_K_INV_ROPE_PACK     = 3,
    E24A_K_SHARED_SWIGLU_PAD = 4,
    E24A_K_BF16_TO_MXFP8     = 5,
    E24A_K_COUNT             = 6
};

typedef struct E24aCaseHdr {
    char     magic[8];
    uint32_t version;
    uint32_t kind;
    uint32_t M;
    uint32_t param0;
    uint32_t param1;
    uint32_t param2;
    uint32_t param3;
    uint32_t in_bf16;
    uint32_t flags;
    float    fparam;
    uint32_t seed;
    char     name[32];
    uint32_t sec_bytes[11];
} E24aCaseHdr;

_Static_assert(sizeof(E24aCaseHdr) == 128, "E24aCaseHdr_size");

typedef struct E24aCase {
    uint8_t       *raw;
    size_t         raw_size;
    E24aCaseHdr    hdr;
    const uint8_t *sec[11];
} E24aCase;

typedef struct KernelBlob {
    const char *filename;
    uint32_t    want_ka;
    uint32_t    want_lds;
    uint8_t    *blob;
    size_t      size;
    void       *code_va;
} KernelBlob;

static KernelBlob g_kernels[E24A_K_COUNT] = {
    { "k_dsv41_dual_qkv_prep.bin",     sizeof(Dsv41DualQkvPrepArgs),     16U, NULL, 0, NULL },
    { "k_dsv41_q_rope_pack.bin",       sizeof(Dsv41QRopePackArgs),        0U, NULL, 0, NULL },
    { "k_dsv41_csa2_compress.bin",     sizeof(Dsv41Csa2CompressArgs),    16U, NULL, 0, NULL },
    { "k_dsv41_inv_rope_pack.bin",     sizeof(Dsv41InvRopePackArgs),      0U, NULL, 0, NULL },
    { "k_dsv41_shared_swiglu_pad.bin", sizeof(Dsv41SharedSwigluPadArgs),  0U, NULL, 0, NULL },
    { "k_dsv41_bf16_to_mxfp8.bin",     sizeof(Dsv41Bf16ToMxfp8Args),      0U, NULL, 0, NULL },
};

/* ---- 4 KiB Guarded VRAM Buffer Registry (large 1024-slot table) ---- */
#define GUARD_BYTES 4096U
#define GUARD_BYTE  0xA5U
#define MAX_BUFS    1024U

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
    memcpy(&f, &u, 4);
    return f;
}

static float fp8_decode(uint8_t c) {
    uint32_t sign = (c >> 7) & 1U;
    uint32_t mag  = c & 0x7FU;
    if (mag == 0x7FU) return NAN;
    float v = (mag < 8U) ? ((float)mag / 512.0f)
                         : ldexpf(1.0f + (float)(mag & 7U) / 8.0f, (int)(mag >> 3) - 7);
    return sign ? -v : v;
}

static float ue8m0_decode(uint8_t c) {
    if (c == 0xFFU) return NAN;
    if (c == 0U) return ldexpf(1.0f, -127);
    uint32_t u = ((uint32_t)c) << 23;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static size_t count_ff(const uint8_t *p, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) if (p[i] == 0xFFU) bad++;
    return bad;
}

static size_t count_nonzero(const uint8_t *p, size_t n) {
    size_t nz = 0;
    for (size_t i = 0; i < n; i++) if (p[i] != 0U) nz++;
    return nz;
}

/* Verify ZERO_SRC CPU reference behavior in --dry mode:
 *  - outputs with ZERO_SRC are bit-identical to outputs without ZERO_SRC and to fixture golden
 *  - when in_bf16 == 0, every byte of the F32 input buffer is 0x00 (0x00000000) after call
 *  - non-ZERO_SRC (or BF16 + ZERO_SRC) leaves the input buffer untouched */
static int verify_zero_src_dry(const E24aCase *c) {
    const E24aCaseHdr *h = &c->hdr;
    if (!(h->flags & DSV41_E24A_FLAG_ZERO_SRC)) return 1;

    uint8_t *in_plain = (uint8_t *)malloc(h->sec_bytes[0]);
    uint8_t *in_zsrc  = (uint8_t *)malloc(h->sec_bytes[0]);
    if (!in_plain || !in_zsrc) {
        free(in_plain);
        free(in_zsrc);
        fprintf(stderr, "ERROR: %s: malloc failed in verify_zero_src_dry\n", h->name);
        return 0;
    }
    memcpy(in_plain, c->sec[0], h->sec_bytes[0]);
    memcpy(in_zsrc,  c->sec[0], h->sec_bytes[0]);

    int ok = 1;
    switch (h->kind) {
    case E24A_K_DUAL_QKV_PREP: {
        uint8_t *q1 = (uint8_t *)malloc(h->sec_bytes[6]);
        uint8_t *s1 = (uint8_t *)malloc(h->sec_bytes[7]);
        uint8_t *k1 = (uint8_t *)malloc(h->sec_bytes[8]);
        uint8_t *ks1 = (uint8_t *)malloc(h->sec_bytes[9]);
        uint8_t *q2 = (uint8_t *)malloc(h->sec_bytes[6]);
        uint8_t *s2 = (uint8_t *)malloc(h->sec_bytes[7]);
        uint8_t *k2 = (uint8_t *)malloc(h->sec_bytes[8]);
        uint8_t *ks2 = (uint8_t *)malloc(h->sec_bytes[9]);
        if (!q1 || !s1 || !k1 || !ks1 || !q2 || !s2 || !k2 || !ks2) {
            ok = 0;
        } else {
            memset(q1, 0xFE, h->sec_bytes[6]); memset(s1, 0xFF, h->sec_bytes[7]);
            memset(k1, 0xFE, h->sec_bytes[8]); memset(ks1, 0xFF, h->sec_bytes[9]);
            memset(q2, 0xFE, h->sec_bytes[6]); memset(s2, 0xFF, h->sec_bytes[7]);
            memset(k2, 0xFE, h->sec_bytes[8]); memset(ks2, 0xFF, h->sec_bytes[9]);
            Dsv41DualQkvPrepArgs a1 = {
                in_plain, (const uint16_t *)c->sec[1], (const uint16_t *)c->sec[2],
                (const float *)c->sec[3], (const uint32_t *)c->sec[4], (const uint32_t *)c->sec[5],
                q1, s1, k1, ks1, h->M, 1792U, h->in_bf16, h->flags & ~DSV41_E24A_FLAG_ZERO_SRC
            };
            Dsv41DualQkvPrepArgs a2 = a1;
            a2.wqkv_a_out = in_zsrc; a2.qr_x = q2; a2.qr_xs = s2;
            a2.swa_kv_ptr = k2; a2.swa_kv_sc_ptr = ks2; a2.flags = h->flags;
            dsv41_e24a_dual_qkv_prep_cpu(&a1);
            dsv41_e24a_dual_qkv_prep_cpu(&a2);
            if (memcmp(q1, q2, h->sec_bytes[6]) != 0 || memcmp(s1, s2, h->sec_bytes[7]) != 0 ||
                memcmp(k1, k2, h->sec_bytes[8]) != 0 || memcmp(ks1, ks2, h->sec_bytes[9]) != 0 ||
                memcmp(q2, c->sec[6], h->sec_bytes[6]) != 0 || memcmp(s2, c->sec[7], h->sec_bytes[7]) != 0 ||
                memcmp(k2, c->sec[8], h->sec_bytes[8]) != 0 || memcmp(ks2, c->sec[9], h->sec_bytes[9]) != 0) {
                fprintf(stderr, "ERROR: %s: dual_qkv ZERO_SRC output mismatch\n", h->name);
                ok = 0;
            }
        }
        free(q1); free(s1); free(k1); free(ks1);
        free(q2); free(s2); free(k2); free(ks2);
        break;
    }
    case E24A_K_Q_ROPE_PACK: {
        uint32_t H = h->param0 ? h->param0 : 16U;
        uint8_t *q1 = (uint8_t *)malloc(h->sec_bytes[3]);
        uint8_t *s1 = (uint8_t *)malloc(h->sec_bytes[4]);
        uint8_t *q2 = (uint8_t *)malloc(h->sec_bytes[3]);
        uint8_t *s2 = (uint8_t *)malloc(h->sec_bytes[4]);
        if (!q1 || !s1 || !q2 || !s2) {
            ok = 0;
        } else {
            memset(q1, 0xFE, h->sec_bytes[3]); memset(s1, 0xFF, h->sec_bytes[4]);
            memset(q2, 0xFE, h->sec_bytes[3]); memset(s2, 0xFF, h->sec_bytes[4]);
            Dsv41QRopePackArgs a1 = {
                in_plain, (const float *)c->sec[1], (const uint32_t *)c->sec[2],
                q1, s1, h->M, H, H * 512U, h->in_bf16, h->flags & ~DSV41_E24A_FLAG_ZERO_SRC, 0U
            };
            Dsv41QRopePackArgs a2 = a1;
            a2.q_in = in_zsrc; a2.q_ptr = q2; a2.q_sc_ptr = s2; a2.flags = h->flags;
            dsv41_e24a_q_rope_pack_cpu(&a1);
            dsv41_e24a_q_rope_pack_cpu(&a2);
            if (memcmp(q1, q2, h->sec_bytes[3]) != 0 || memcmp(s1, s2, h->sec_bytes[4]) != 0 ||
                memcmp(q2, c->sec[3], h->sec_bytes[3]) != 0 || memcmp(s2, c->sec[4], h->sec_bytes[4]) != 0) {
                fprintf(stderr, "ERROR: %s: q_rope ZERO_SRC output mismatch\n", h->name);
                ok = 0;
            }
        }
        free(q1); free(s1); free(q2); free(s2);
        break;
    }
    case E24A_K_SHARED_SWIGLU_PAD: {
        uint8_t *f1 = (uint8_t *)malloc(h->sec_bytes[1]);
        uint8_t *s1 = (uint8_t *)malloc(h->sec_bytes[2]);
        uint8_t *f2 = (uint8_t *)malloc(h->sec_bytes[1]);
        uint8_t *s2 = (uint8_t *)malloc(h->sec_bytes[2]);
        if (!f1 || !s1 || !f2 || !s2) {
            ok = 0;
        } else {
            memset(f1, 0xFE, h->sec_bytes[1]); memset(s1, 0xFF, h->sec_bytes[2]);
            memset(f2, 0xFE, h->sec_bytes[1]); memset(s2, 0xFF, h->sec_bytes[2]);
            Dsv41SharedSwigluPadArgs a1 = {
                in_plain, NULL, f1, s1, h->M, 1152U, 576U, h->in_bf16, h->fparam,
                h->flags & ~DSV41_E24A_FLAG_ZERO_SRC, {0U, 0U}
            };
            Dsv41SharedSwigluPadArgs a2 = a1;
            a2.in_ptr = in_zsrc; a2.out_fp8 = f2; a2.out_sc = s2; a2.flags = h->flags;
            dsv41_e24a_shared_swiglu_pad_cpu(&a1);
            dsv41_e24a_shared_swiglu_pad_cpu(&a2);
            if (memcmp(f1, f2, h->sec_bytes[1]) != 0 || memcmp(s1, s2, h->sec_bytes[2]) != 0 ||
                memcmp(f2, c->sec[1], h->sec_bytes[1]) != 0 || memcmp(s2, c->sec[2], h->sec_bytes[2]) != 0) {
                fprintf(stderr, "ERROR: %s: swiglu_pad ZERO_SRC output mismatch\n", h->name);
                ok = 0;
            }
        }
        free(f1); free(s1); free(f2); free(s2);
        break;
    }
    case E24A_K_BF16_TO_MXFP8: {
        uint32_t K = h->param0, Kp = h->param1 ? h->param1 : h->param0;
        uint8_t *f1 = (uint8_t *)malloc(h->sec_bytes[1]);
        uint8_t *s1 = (uint8_t *)malloc(h->sec_bytes[2]);
        uint8_t *f2 = (uint8_t *)malloc(h->sec_bytes[1]);
        uint8_t *s2 = (uint8_t *)malloc(h->sec_bytes[2]);
        if (!f1 || !s1 || !f2 || !s2) {
            ok = 0;
        } else {
            memset(f1, 0xFE, h->sec_bytes[1]); memset(s1, 0xFF, h->sec_bytes[2]);
            memset(f2, 0xFE, h->sec_bytes[1]); memset(s2, 0xFF, h->sec_bytes[2]);
            Dsv41Bf16ToMxfp8Args a1 = {
                in_plain, f1, s1, h->M, K, Kp, K, Kp, Kp / 32U, h->in_bf16,
                h->flags & ~DSV41_E24A_FLAG_ZERO_SRC, {0U, 0U}
            };
            Dsv41Bf16ToMxfp8Args a2 = a1;
            a2.in_ptr = in_zsrc; a2.out_fp8 = f2; a2.out_sc = s2; a2.flags = h->flags;
            dsv41_e24a_bf16_to_mxfp8_cpu(&a1);
            dsv41_e24a_bf16_to_mxfp8_cpu(&a2);
            if (memcmp(f1, f2, h->sec_bytes[1]) != 0 || memcmp(s1, s2, h->sec_bytes[2]) != 0 ||
                memcmp(f2, c->sec[1], h->sec_bytes[1]) != 0 || memcmp(s2, c->sec[2], h->sec_bytes[2]) != 0) {
                fprintf(stderr, "ERROR: %s: bf16_to_mxfp8 ZERO_SRC output mismatch\n", h->name);
                ok = 0;
            }
        }
        free(f1); free(s1); free(f2); free(s2);
        break;
    }
    default:
        break;
    }

    if (ok) {
        if (memcmp(in_plain, c->sec[0], h->sec_bytes[0]) != 0) {
            fprintf(stderr, "ERROR: %s: non-ZERO_SRC modified input buffer\n", h->name);
            ok = 0;
        }
        if (h->in_bf16 == 0U) {
            size_t nz = count_nonzero(in_zsrc, h->sec_bytes[0]);
            if (nz != 0U) {
                fprintf(stderr, "ERROR: %s: ZERO_SRC left %zu non-zero bytes in F32 input\n", h->name, nz);
                ok = 0;
            }
        } else if (memcmp(in_zsrc, c->sec[0], h->sec_bytes[0]) != 0) {
            fprintf(stderr, "ERROR: %s: ZERO_SRC modified BF16 input buffer\n", h->name);
            ok = 0;
        }
    }

    free(in_plain);
    free(in_zsrc);
    return ok;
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

/* ---- AMDHSA Kernel Descriptor Verification ---- */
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
    printf("[KDESC] %-29s %5zuB (code %4zuB) ka=%3uB lds=%2uB priv=0B vgprs=%2u(g=%u) OK\n",
           kb->filename, kb->size, kb->size - 256U, ka, lds, (gran_vgpr + 1U) * 16U, gran_vgpr);
    return 1;
}

/* ---- Fixture Loader & Dry-Run Auditor ---- */
static int check_align(const char *tag, const char *field, uint64_t addr, uint32_t align) {
    if ((addr & (uint64_t)(align - 1U)) != 0ULL) {
        fprintf(stderr, "ERROR: %s: %s addr 0x%llx not %uB-aligned\n",
                tag, field, (unsigned long long)addr, align);
        return 0;
    }
    return 1;
}

static int parse_and_audit_case(const char *path, E24aCase *c) {
    memset(c, 0, sizeof(*c));
    c->raw = slurp(path, &c->raw_size);
    if (!c->raw || c->raw_size < sizeof(E24aCaseHdr)) {
        fprintf(stderr, "ERROR: %s: truncated fixture\n", path);
        return 0;
    }
    memcpy(&c->hdr, c->raw, sizeof(E24aCaseHdr));
    const E24aCaseHdr *h = &c->hdr;
    if (memcmp(h->magic, E24A_CASE_MAGIC, 8) != 0 || h->version != E24A_CASE_VERSION ||
        h->kind >= E24A_K_COUNT || h->M == 0U) {
        fprintf(stderr, "ERROR: %s: bad header magic/version/kind/M\n", path);
        return 0;
    }
    size_t off = sizeof(E24aCaseHdr);
    for (int i = 0; i < 11; i++) {
        c->sec[i] = h->sec_bytes[i] ? (c->raw + off) : NULL;
        off += h->sec_bytes[i];
    }
    if (off != c->raw_size) {
        fprintf(stderr, "ERROR: %s: size mismatch got=%zu want=%zu\n", path, c->raw_size, off);
        return 0;
    }

    /* Audit expected section sizes, ZERO 0xFF active scales, grid_x, and alignments */
    uint32_t wgs = 0;
    switch (h->kind) {
    case E24A_K_DUAL_QKV_PREP: {
        uint32_t total_rows = h->param1;
        if (h->sec_bytes[6] != h->M * 1280U || h->sec_bytes[7] != h->M * 40U ||
            h->sec_bytes[8] != total_rows * 512U || h->sec_bytes[9] != total_rows * 16U) {
            fprintf(stderr, "ERROR: %s: dual_qkv section size mismatch\n", h->name);
            return 0;
        }
        if (count_ff(c->sec[7], h->sec_bytes[7]) != 0) {
            fprintf(stderr, "ERROR: %s: 0xFF in ref_qr_xs\n", h->name);
            return 0;
        }
        const uint32_t *pos = (const uint32_t *)c->sec[4];
        const uint32_t *pids = (const uint32_t *)c->sec[5];
        for (uint32_t m = 0; m < h->M; m++) {
            uint32_t pr = (h->flags & DSV41_E24A_FLAG_DIRECT_PHYS_ROW)
                              ? pids[m] : (pids[pos[m] >> 4] * 16U + (pos[m] & 15U));
            if (pr >= total_rows || count_ff(c->sec[9] + (size_t)pr * 16U, 16U) != 0) {
                fprintf(stderr, "ERROR: %s: bad SWA phys_row=%u or 0xFF scale\n", h->name, pr);
                return 0;
            }
        }
        wgs = dsv41_e24a_dual_qkv_prep_wgs(h->M);
        break;
    }
    case E24A_K_Q_ROPE_PACK: {
        uint32_t H = h->param0 ? h->param0 : 16U;
        if (h->sec_bytes[3] != h->M * H * 512U || h->sec_bytes[4] != h->M * H * 16U ||
            count_ff(c->sec[4], h->sec_bytes[4]) != 0) {
            fprintf(stderr, "ERROR: %s: q_rope size/0xFF check failed\n", h->name);
            return 0;
        }
        wgs = dsv41_e24a_q_rope_pack_wgs(h->M, H);
        break;
    }
    case E24A_K_CSA2_COMPRESS: {
        uint32_t n_emit = h->param1, n_tails = h->param2;
        uint32_t total_rows = h->sec_bytes[9] / 512U;
        if (h->sec_bytes[6] != n_emit * sizeof(Dsv41Csa2Emit) ||
            h->sec_bytes[7] != n_tails * sizeof(Dsv41Csa2Tail) ||
            h->sec_bytes[8] != n_emit * 512U * 2U ||
            h->sec_bytes[10] != total_rows * 16U) {
            fprintf(stderr, "ERROR: %s: csa2 section size mismatch\n", h->name);
            return 0;
        }
        const Dsv41Csa2Emit *em = (const Dsv41Csa2Emit *)c->sec[6];
        for (uint32_t r = 0; r < n_emit; r++) {
            if (em[r].phys_row >= total_rows ||
                count_ff(c->sec[10] + (size_t)em[r].phys_row * 16U, 16U) != 0) {
                fprintf(stderr, "ERROR: %s: csa2 emit[%u] bad phys_row or 0xFF\n", h->name, r);
                return 0;
            }
        }
        wgs = dsv41_e24a_csa2_compress_wgs(n_emit, n_tails);
        break;
    }
    case E24A_K_INV_ROPE_PACK: {
        uint32_t H = h->param0 ? h->param0 : 16U;
        if (H != 16U || h->sec_bytes[3] != h->M * 8192U || h->sec_bytes[4] != h->M * 256U ||
            count_ff(c->sec[4], h->sec_bytes[4]) != 0) {
            fprintf(stderr, "ERROR: %s: inv_rope size/0xFF check failed\n", h->name);
            return 0;
        }
        wgs = dsv41_e24a_inv_rope_pack_wgs(h->M, H);
        break;
    }
    case E24A_K_SHARED_SWIGLU_PAD: {
        if (h->sec_bytes[1] != h->M * 640U || h->sec_bytes[2] != h->M * 20U ||
            count_ff(c->sec[2], h->sec_bytes[2]) != 0) {
            fprintf(stderr, "ERROR: %s: swiglu_pad size/0xFF check failed\n", h->name);
            return 0;
        }
        for (uint32_t m = 0; m < h->M; m++) {
            if (c->sec[2][m * 20U + 18U] != 127U || c->sec[2][m * 20U + 19U] != 127U) {
                fprintf(stderr, "ERROR: %s: swiglu_pad ref pad scales != 127\n", h->name);
                return 0;
            }
        }
        wgs = dsv41_e24a_shared_swiglu_pad_wgs(h->M);
        break;
    }
    case E24A_K_BF16_TO_MXFP8: {
        uint32_t K = h->param0, Kp = h->param1 ? h->param1 : h->param0;
        if ((K % 32U) != 0U || (Kp % 32U) != 0U || Kp < K ||
            h->sec_bytes[1] != h->M * Kp || h->sec_bytes[2] != h->M * (Kp / 32U) ||
            count_ff(c->sec[2], h->sec_bytes[2]) != 0) {
            fprintf(stderr, "ERROR: %s: bf16_to_mxfp8 size/0xFF check failed\n", h->name);
            return 0;
        }
        wgs = dsv41_e24a_bf16_to_mxfp8_wgs(h->M, Kp);
        break;
    }
    }

    /* Virtual 4 KiB guarded allocation alignment check (payload always 4096B aligned -> satisfies 32B/16B/8B/4B) */
    uint64_t vaddr = 0x10000000000ULL + GUARD_BYTES;
    if (!check_align(h->name, "rot", vaddr, DSV41_E24A_ALIGN_ROT) ||
        !check_align(h->name, "fp8", vaddr, DSV41_E24A_ALIGN_FP8) ||
        !check_align(h->name, "scale", vaddr, DSV41_E24A_ALIGN_SCALE) ||
        !check_align(h->name, "latent_bf16", vaddr, DSV41_E24A_ALIGN_LATENT)) {
        return 0;
    }

    if (!verify_zero_src_dry(c)) {
        return 0;
    }

    printf("[DRY]   %-28s kind=%u (%-25s) M=%2u WGs=%4u x 128L scales_0xff=0 align=OK%s\n",
           h->name, h->kind, g_kernels[h->kind].filename, h->M, wgs,
           (h->flags & DSV41_E24A_FLAG_ZERO_SRC) ? " zsrc=OK" : "");
    return 1;
}

/* ---- Guarded VRAM Helpers (--gpu mode only) ---- */
static void *vram_reserve(int dev, const char *label, size_t n_bytes) {
    if (n_bytes == 0U) n_bytes = 64U;
    if (g_nbufs >= MAX_BUFS) {
        fprintf(stderr, "ERROR: vram_reserve(%s): guard buffer table full (%u)\n", label, MAX_BUFS);
        return NULL;
    }
    size_t alloc_sz = (size_t)GUARD_BYTES + n_bytes + (size_t)GUARD_BYTES;
    uint8_t *base = (uint8_t *)kfd_mgpu_alloc_vram(dev, (uint64_t)alloc_sz, KFD_ALLOC_VRAM_PUBLIC);
    if (!base) {
        fprintf(stderr, "ERROR: vram_reserve(%s): kfd_mgpu_alloc_vram(dev=%d, %zu B) returned NULL\n",
                label, dev, alloc_sz);
        return NULL;
    }
    memset(base, GUARD_BYTE, GUARD_BYTES);
    memset(base + GUARD_BYTES + n_bytes, GUARD_BYTE, GUARD_BYTES);
    uint8_t *payload = base + GUARD_BYTES;
    g_bufs[g_nbufs++] = (GuardBuf){ label, payload, n_bytes };
    return payload;
}

static int check_guard_band(const uint8_t *band, const char *stage, const char *label, const char *side) {
    uint64_t tmp[GUARD_BYTES / 8U];
    memcpy(tmp, band, GUARD_BYTES);
    for (size_t q = 0; q < GUARD_BYTES / 8U; q++) {
        if (tmp[q] != 0xA5A5A5A5A5A5A5A5ULL) {
            const uint8_t *b = (const uint8_t *)tmp;
            for (size_t j = q * 8U; j < GUARD_BYTES; j++) {
                if (b[j] != GUARD_BYTE) {
                    fprintf(stderr, "GUARD CORRUPT [%s] %s %s[%zu] got=0x%02x want=0x%02x\n",
                            stage, label, side, j, b[j], GUARD_BYTE);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int check_all_guards(const char *stage) {
    for (size_t i = 0; i < g_nbufs; i++) {
        if (!check_guard_band(g_bufs[i].payload - GUARD_BYTES, stage, g_bufs[i].label, "FRONT")) return 0;
        if (!check_guard_band(g_bufs[i].payload + g_bufs[i].n_bytes, stage, g_bufs[i].label, "BACK")) return 0;
    }
    return 1;
}

static int cmp_mxfp8_rows(
    const uint8_t *got_f, const uint8_t *got_s,
    const uint8_t *ref_f, const uint8_t *ref_s,
    size_t n_rows, size_t row_cols,
    const uint8_t *active_mask, /* NULL => all rows active */
    double *out_rel, size_t *out_bad
) {
    size_t nb = row_cols / 32U;
    size_t bad = 0;
    double max_err = 0.0, max_ref = 0.0;
    for (size_t r = 0; r < n_rows; r++) {
        const uint8_t *gf = got_f + r * row_cols;
        const uint8_t *gs = got_s + r * nb;
        const uint8_t *rf = ref_f + r * row_cols;
        const uint8_t *rs = ref_s + r * nb;
        if (active_mask && !active_mask[r]) {
            for (size_t c = 0; c < row_cols; c++) if (gf[c] != 0xFEU) bad++;
            for (size_t b = 0; b < nb; b++) if (gs[b] != 0xFFU) bad++;
            continue;
        }
        for (size_t b = 0; b < nb; b++) {
            if (gs[b] == 0xFFU) { bad++; continue; }
            float sg = ue8m0_decode(gs[b]);
            float sr = ue8m0_decode(rs[b]);
            for (size_t j = 0; j < 32U; j++) {
                size_t c = b * 32U + j;
                if ((gf[c] & 0x7FU) == 0x7FU) { bad++; continue; }
                double vg = (double)fp8_decode(gf[c]) * (double)sg;
                double vr = (double)fp8_decode(rf[c]) * (double)sr;
                if (!isfinite(vg)) { bad++; continue; }
                double d = fabs(vg - vr);
                if (d > max_err) max_err = d;
                if (fabs(vr) > max_ref) max_ref = fabs(vr);
            }
        }
    }
    *out_rel = (max_ref > 1e-12) ? (max_err / max_ref) : max_err;
    *out_bad = bad;
    return (bad == 0 && *out_rel <= 1e-2) ? 1 : 0;
}

static int dispatch_sync(int dev, uint32_t kind, void *ka_va, uint32_t wgs, const char *tag) {
    __sync_synchronize();
    kfd_mgpu_enqueue(dev, g_kernels[kind].code_va, ka_va, wgs * DSV41_E24A_BLOCK_X,
                     DSV41_E24A_BLOCK_X, g_kernels[kind].want_lds);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) {
        fprintf(stderr, "ERROR: GPU sync failed (%lld) in %s\n", (long long)rc, tag);
        return -2;
    }
    if (!check_all_guards(tag)) return -1;
    return 0;
}

static int run_gpu_case(int dev, const E24aCase *c, int bench) {
    const E24aCaseHdr *h = &c->hdr;
    void *ka_va = NULL;
    uint32_t wgs = 0;
    int ok = 1;
    double rel = 0.0;
    size_t bad = 0;

    switch (h->kind) {
    case E24A_K_DUAL_QKV_PREP: {
        uint8_t *d_in   = (uint8_t *)vram_reserve(dev, "dqkv.in", h->sec_bytes[0]);
        uint8_t *d_qw   = (uint8_t *)vram_reserve(dev, "dqkv.qw", h->sec_bytes[1]);
        uint8_t *d_kvw  = (uint8_t *)vram_reserve(dev, "dqkv.kvw", h->sec_bytes[2]);
        uint8_t *d_rot  = (uint8_t *)vram_reserve(dev, "dqkv.rot", h->sec_bytes[3]);
        uint8_t *d_pos  = (uint8_t *)vram_reserve(dev, "dqkv.pos", h->sec_bytes[4]);
        uint8_t *d_pids = (uint8_t *)vram_reserve(dev, "dqkv.pids", h->sec_bytes[5]);
        uint8_t *d_qrx  = (uint8_t *)vram_reserve(dev, "dqkv.qrx", h->sec_bytes[6]);
        uint8_t *d_qrxs = (uint8_t *)vram_reserve(dev, "dqkv.qrxs", h->sec_bytes[7]);
        uint8_t *d_kv   = (uint8_t *)vram_reserve(dev, "dqkv.kv", h->sec_bytes[8]);
        uint8_t *d_kvsc = (uint8_t *)vram_reserve(dev, "dqkv.kvsc", h->sec_bytes[9]);
        Dsv41DualQkvPrepArgs *ka = (Dsv41DualQkvPrepArgs *)vram_reserve(dev, "dqkv.ka", sizeof(*ka));
        if (!d_in || !d_qw || !d_kvw || !d_rot || !d_pos || !d_pids ||
            !d_qrx || !d_qrxs || !d_kv || !d_kvsc || !ka) return -1;
        if (!check_align(h->name, "rot", (uint64_t)(uintptr_t)d_rot, DSV41_E24A_ALIGN_ROT) ||
            !check_align(h->name, "qr_x", (uint64_t)(uintptr_t)d_qrx, DSV41_E24A_ALIGN_FP8) ||
            !check_align(h->name, "qr_xs", (uint64_t)(uintptr_t)d_qrxs, DSV41_E24A_ALIGN_SCALE)) return -1;
        memcpy(d_in, c->sec[0], h->sec_bytes[0]);
        memcpy(d_qw, c->sec[1], h->sec_bytes[1]);
        memcpy(d_kvw, c->sec[2], h->sec_bytes[2]);
        memcpy(d_rot, c->sec[3], h->sec_bytes[3]);
        memcpy(d_pos, c->sec[4], h->sec_bytes[4]);
        memcpy(d_pids, c->sec[5], h->sec_bytes[5]);
        memset(d_qrx, 0xFE, h->sec_bytes[6]);
        memset(d_qrxs, 0xFF, h->sec_bytes[7]);
        memset(d_kv, 0xFE, h->sec_bytes[8]);
        memset(d_kvsc, 0xFF, h->sec_bytes[9]);
        Dsv41DualQkvPrepArgs k = {
            d_in, (const uint16_t *)d_qw, (const uint16_t *)d_kvw, (const float *)d_rot,
            (const uint32_t *)d_pos, (const uint32_t *)d_pids,
            d_qrx, d_qrxs, d_kv, d_kvsc, h->M, 1792U, h->in_bf16, h->flags
        };
        ka_va = ka;
        wgs = dsv41_e24a_dual_qkv_prep_wgs(h->M);

        int check_zsrc = ((h->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0U) && (h->in_bf16 == 0U);
        uint8_t *ref_qrx = NULL, *ref_qrxs = NULL, *ref_kv = NULL, *ref_kvsc = NULL;
        if (check_zsrc) {
            Dsv41DualQkvPrepArgs k0 = k;
            k0.flags &= ~DSV41_E24A_FLAG_ZERO_SRC;
            memcpy(ka, &k0, sizeof(k0));
            int rc0 = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
            if (rc0 != 0) return rc0;
            if (memcmp(d_in, c->sec[0], h->sec_bytes[0]) != 0) { bad++; ok = 0; }
            ref_qrx  = (uint8_t *)malloc(h->sec_bytes[6]);
            ref_qrxs = (uint8_t *)malloc(h->sec_bytes[7]);
            ref_kv   = (uint8_t *)malloc(h->sec_bytes[8]);
            ref_kvsc = (uint8_t *)malloc(h->sec_bytes[9]);
            if (!ref_qrx || !ref_qrxs || !ref_kv || !ref_kvsc) {
                free(ref_qrx); free(ref_qrxs); free(ref_kv); free(ref_kvsc);
                return -1;
            }
            memcpy(ref_qrx, d_qrx, h->sec_bytes[6]);
            memcpy(ref_qrxs, d_qrxs, h->sec_bytes[7]);
            memcpy(ref_kv, d_kv, h->sec_bytes[8]);
            memcpy(ref_kvsc, d_kvsc, h->sec_bytes[9]);
            memcpy(d_in, c->sec[0], h->sec_bytes[0]);
            memset(d_qrx, 0xFE, h->sec_bytes[6]);
            memset(d_qrxs, 0xFF, h->sec_bytes[7]);
            memset(d_kv, 0xFE, h->sec_bytes[8]);
            memset(d_kvsc, 0xFF, h->sec_bytes[9]);
        }

        memcpy(ka, &k, sizeof(k));
        int rc = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
        if (rc != 0) {
            free(ref_qrx); free(ref_qrxs); free(ref_kv); free(ref_kvsc);
            return rc;
        }

        double r1 = 0, r2 = 0;
        size_t b1 = 0, b2 = 0;
        int ok1 = cmp_mxfp8_rows(d_qrx, d_qrxs, c->sec[6], c->sec[7], h->M, 1280U, NULL, &r1, &b1);
        uint32_t total_rows = h->param1;
        uint8_t *mask = (uint8_t *)calloc(total_rows, 1);
        const uint32_t *pos = (const uint32_t *)c->sec[4];
        const uint32_t *pids = (const uint32_t *)c->sec[5];
        for (uint32_t m = 0; m < h->M; m++) {
            uint32_t pr = (h->flags & DSV41_E24A_FLAG_DIRECT_PHYS_ROW)
                              ? pids[m] : (pids[pos[m] >> 4] * 16U + (pos[m] & 15U));
            mask[pr] = 1;
        }
        int ok2 = cmp_mxfp8_rows(d_kv, d_kvsc, c->sec[8], c->sec[9], total_rows, 512U, mask, &r2, &b2);
        free(mask);
        ok = ok && ok1 && ok2;
        rel = (r1 > r2) ? r1 : r2;
        bad += b1 + b2;
        if (check_zsrc) {
            if (memcmp(d_qrx, ref_qrx, h->sec_bytes[6]) != 0 ||
                memcmp(d_qrxs, ref_qrxs, h->sec_bytes[7]) != 0 ||
                memcmp(d_kv, ref_kv, h->sec_bytes[8]) != 0 ||
                memcmp(d_kvsc, ref_kvsc, h->sec_bytes[9]) != 0) {
                fprintf(stderr, "ERROR: %s: GPU ZERO_SRC outputs differ from non-ZERO_SRC\n", h->name);
                bad++; ok = 0;
            }
            size_t nz = count_nonzero(d_in, h->sec_bytes[0]);
            if (nz != 0U) {
                fprintf(stderr, "ERROR: %s: GPU ZERO_SRC left %zu non-zero bytes in d_in\n", h->name, nz);
                bad += nz; ok = 0;
            }
            free(ref_qrx); free(ref_qrxs); free(ref_kv); free(ref_kvsc);
        } else if (memcmp(d_in, c->sec[0], h->sec_bytes[0]) != 0) {
            fprintf(stderr, "ERROR: %s: GPU unexpectedly modified d_in\n", h->name);
            bad++; ok = 0;
        }
        break;
    }
    case E24A_K_Q_ROPE_PACK: {
        uint32_t H = h->param0 ? h->param0 : 16U;
        uint8_t *d_in  = (uint8_t *)vram_reserve(dev, "qrope.in", h->sec_bytes[0]);
        uint8_t *d_rot = (uint8_t *)vram_reserve(dev, "qrope.rot", h->sec_bytes[1]);
        uint8_t *d_pos = (uint8_t *)vram_reserve(dev, "qrope.pos", h->sec_bytes[2]);
        uint8_t *d_q   = (uint8_t *)vram_reserve(dev, "qrope.q", h->sec_bytes[3]);
        uint8_t *d_qs  = (uint8_t *)vram_reserve(dev, "qrope.qs", h->sec_bytes[4]);
        Dsv41QRopePackArgs *ka = (Dsv41QRopePackArgs *)vram_reserve(dev, "qrope.ka", sizeof(*ka));
        if (!d_in || !d_rot || !d_pos || !d_q || !d_qs || !ka) return -1;
        memcpy(d_in, c->sec[0], h->sec_bytes[0]);
        memcpy(d_rot, c->sec[1], h->sec_bytes[1]);
        memcpy(d_pos, c->sec[2], h->sec_bytes[2]);
        memset(d_q, 0xFE, h->sec_bytes[3]);
        memset(d_qs, 0xFF, h->sec_bytes[4]);
        Dsv41QRopePackArgs k = {
            d_in, (const float *)d_rot, (const uint32_t *)d_pos, d_q, d_qs,
            h->M, H, H * 512U, h->in_bf16, h->flags, 0U
        };
        ka_va = ka;
        wgs = dsv41_e24a_q_rope_pack_wgs(h->M, H);
        int check_zsrc = ((h->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0U) && (h->in_bf16 == 0U);
        uint8_t *ref_q = NULL, *ref_qs = NULL;
        if (check_zsrc) {
            Dsv41QRopePackArgs k0 = k;
            k0.flags &= ~DSV41_E24A_FLAG_ZERO_SRC;
            memcpy(ka, &k0, sizeof(k0));
            int rc0 = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
            if (rc0 != 0) return rc0;
            if (memcmp(d_in, c->sec[0], h->sec_bytes[0]) != 0) { bad++; ok = 0; }
            ref_q  = (uint8_t *)malloc(h->sec_bytes[3]);
            ref_qs = (uint8_t *)malloc(h->sec_bytes[4]);
            if (!ref_q || !ref_qs) { free(ref_q); free(ref_qs); return -1; }
            memcpy(ref_q, d_q, h->sec_bytes[3]);
            memcpy(ref_qs, d_qs, h->sec_bytes[4]);
            memcpy(d_in, c->sec[0], h->sec_bytes[0]);
            memset(d_q, 0xFE, h->sec_bytes[3]);
            memset(d_qs, 0xFF, h->sec_bytes[4]);
        }
        memcpy(ka, &k, sizeof(k));
        int rc = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
        if (rc != 0) { free(ref_q); free(ref_qs); return rc; }
        size_t b0 = 0;
        int ok0 = cmp_mxfp8_rows(d_q, d_qs, c->sec[3], c->sec[4], (size_t)h->M * H, 512U, NULL, &rel, &b0);
        ok = ok && ok0;
        bad += b0;
        if (check_zsrc) {
            if (memcmp(d_q, ref_q, h->sec_bytes[3]) != 0 || memcmp(d_qs, ref_qs, h->sec_bytes[4]) != 0) {
                fprintf(stderr, "ERROR: %s: GPU ZERO_SRC outputs differ from non-ZERO_SRC\n", h->name);
                bad++; ok = 0;
            }
            size_t nz = count_nonzero(d_in, h->sec_bytes[0]);
            if (nz != 0U) {
                fprintf(stderr, "ERROR: %s: GPU ZERO_SRC left %zu non-zero bytes in d_in\n", h->name, nz);
                bad += nz; ok = 0;
            }
            free(ref_q); free(ref_qs);
        } else if (memcmp(d_in, c->sec[0], h->sec_bytes[0]) != 0) {
            fprintf(stderr, "ERROR: %s: GPU unexpectedly modified d_in\n", h->name);
            bad++; ok = 0;
        }
        break;
    }
    case E24A_K_CSA2_COMPRESS: {
        uint32_t ratio = h->param0, n_emit = h->param1, n_tails = h->param2;
        uint32_t n_slots = h->sec_bytes[2] ? (h->sec_bytes[2] / (512U * 4U)) : 1U;
        uint32_t total_rows = h->sec_bytes[9] / 512U;
        uint8_t *d_v   = (uint8_t *)vram_reserve(dev, "csa2.v", h->sec_bytes[0]);
        uint8_t *d_g   = h->sec_bytes[1] ? (uint8_t *)vram_reserve(dev, "csa2.g", h->sec_bytes[1]) : NULL;
        uint8_t *d_pvi = h->sec_bytes[2] ? (uint8_t *)vram_reserve(dev, "csa2.pvi", h->sec_bytes[2]) : NULL;
        uint8_t *d_pgi = h->sec_bytes[3] ? (uint8_t *)vram_reserve(dev, "csa2.pgi", h->sec_bytes[3]) : NULL;
        float   *d_pvo = n_tails ? (float *)vram_reserve(dev, "csa2.pvo", (size_t)n_slots * 512U * 4U) : NULL;
        float   *d_pgo = n_tails ? (float *)vram_reserve(dev, "csa2.pgo", (size_t)n_slots * 512U * 4U) : NULL;
        uint8_t *d_cw  = (uint8_t *)vram_reserve(dev, "csa2.cw", h->sec_bytes[4]);
        uint8_t *d_rot = (uint8_t *)vram_reserve(dev, "csa2.rot", h->sec_bytes[5]);
        uint8_t *d_em  = n_emit ? (uint8_t *)vram_reserve(dev, "csa2.em", h->sec_bytes[6]) : NULL;
        uint8_t *d_tl  = n_tails ? (uint8_t *)vram_reserve(dev, "csa2.tl", h->sec_bytes[7]) : NULL;
        uint16_t *d_lat = n_emit ? (uint16_t *)vram_reserve(dev, "csa2.lat", h->sec_bytes[8]) : NULL;
        uint8_t *d_kv  = (uint8_t *)vram_reserve(dev, "csa2.kv", h->sec_bytes[9]);
        uint8_t *d_sc  = (uint8_t *)vram_reserve(dev, "csa2.sc", h->sec_bytes[10]);
        Dsv41Csa2CompressArgs *ka = (Dsv41Csa2CompressArgs *)vram_reserve(dev, "csa2.ka", sizeof(*ka));
        if (!d_v || !d_cw || !d_rot || !d_kv || !d_sc || !ka ||
            (h->sec_bytes[1] && !d_g) || (n_emit && (!d_em || !d_lat)) ||
            (n_tails && (!d_tl || !d_pvo || !d_pgo))) return -1;
        if (d_lat && !check_align(h->name, "latent_bf16", (uint64_t)(uintptr_t)d_lat, DSV41_E24A_ALIGN_LATENT))
            return -1;

        memcpy(d_v, c->sec[0], h->sec_bytes[0]);
        if (d_g) memcpy(d_g, c->sec[1], h->sec_bytes[1]);
        if (d_pvi) memcpy(d_pvi, c->sec[2], h->sec_bytes[2]);
        if (d_pgi) memcpy(d_pgi, c->sec[3], h->sec_bytes[3]);
        memcpy(d_cw, c->sec[4], h->sec_bytes[4]);
        memcpy(d_rot, c->sec[5], h->sec_bytes[5]);
        if (d_em) memcpy(d_em, c->sec[6], h->sec_bytes[6]);
        if (d_tl) memcpy(d_tl, c->sec[7], h->sec_bytes[7]);
        if (d_lat) memset(d_lat, 0xFF, h->sec_bytes[8]);
        if (d_pvo) memset(d_pvo, 0xFF, (size_t)n_slots * 512U * 4U);
        if (d_pgo) memset(d_pgo, 0xFF, (size_t)n_slots * 512U * 4U);
        memset(d_kv, 0xFE, h->sec_bytes[9]);
        memset(d_sc, 0xFF, h->sec_bytes[10]);

        Dsv41Csa2CompressArgs k = {
            d_v, d_g, (const float *)d_pvi, (const float *)d_pgi, d_pvo, d_pgo,
            (const uint16_t *)d_cw, (const float *)d_rot,
            (const Dsv41Csa2Emit *)d_em, (const Dsv41Csa2Tail *)d_tl,
            d_lat, d_kv, d_sc, n_emit, n_tails, ratio,
            h->in_bf16 & 1U, (h->in_bf16 >> 1) & 1U, h->flags
        };
        memcpy(ka, &k, sizeof(k));
        ka_va = ka;
        wgs = dsv41_e24a_csa2_compress_wgs(n_emit, n_tails);
        int rc = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
        if (rc != 0) return rc;

        /* Check pre-RoPE latent_bf16 */
        double r_lat = 0.0;
        if (n_emit > 0U) {
            const uint16_t *ref_lat = (const uint16_t *)c->sec[8];
            double mx_e = 0.0, mx_r = 0.0;
            for (size_t i = 0; i < (size_t)n_emit * 512U; i++) {
                double gv = bf16_to_f32(d_lat[i]);
                double rv = bf16_to_f32(ref_lat[i]);
                if (!isfinite(gv)) { bad++; continue; }
                double d = fabs(gv - rv);
                if (d > mx_e) mx_e = d;
                if (fabs(rv) > mx_r) mx_r = fabs(rv);
            }
            r_lat = (mx_r > 1e-12) ? (mx_e / mx_r) : mx_e;
            if (r_lat > 1e-2) ok = 0;
        }
        /* Check scattered comp_kv + untouched rows */
        uint8_t *mask = (uint8_t *)calloc(total_rows, 1);
        const Dsv41Csa2Emit *em = (const Dsv41Csa2Emit *)c->sec[6];
        for (uint32_t r = 0; r < n_emit; r++) mask[em[r].phys_row] = 1;
        double r_kv = 0.0;
        size_t b_kv = 0;
        if (!cmp_mxfp8_rows(d_kv, d_sc, c->sec[9], c->sec[10], total_rows, 512U, mask, &r_kv, &b_kv)) ok = 0;
        free(mask);
        bad += b_kv;
        /* Check odd-tail saves */
        const Dsv41Csa2Tail *tl = (const Dsv41Csa2Tail *)c->sec[7];
        for (uint32_t t = 0; t < n_tails; t++) {
            for (uint32_t d = 0; d < 512U; d++) {
                float gv = d_pvo[(size_t)tl[t].dst_slot * 512U + d];
                float gg = d_pgo[(size_t)tl[t].dst_slot * 512U + d];
                float rv = (h->in_bf16 & 1U)
                               ? bf16_to_f32(((const uint16_t *)c->sec[0])[(size_t)tl[t].src_idx * 512U + d])
                               : ((const float *)c->sec[0])[(size_t)tl[t].src_idx * 512U + d];
                float rg = ((h->in_bf16 >> 1) & 1U)
                               ? bf16_to_f32(((const uint16_t *)c->sec[1])[(size_t)tl[t].src_idx * 512U + d])
                               : ((const float *)c->sec[1])[(size_t)tl[t].src_idx * 512U + d];
                if (gv != rv || gg != rg) { bad++; ok = 0; }
            }
        }
        rel = (r_lat > r_kv) ? r_lat : r_kv;
        break;
    }
    case E24A_K_INV_ROPE_PACK: {
        uint32_t H = h->param0 ? h->param0 : 16U;
        uint8_t *d_in  = (uint8_t *)vram_reserve(dev, "invr.in", h->sec_bytes[0]);
        uint8_t *d_rot = (uint8_t *)vram_reserve(dev, "invr.rot", h->sec_bytes[1]);
        uint8_t *d_pos = (uint8_t *)vram_reserve(dev, "invr.pos", h->sec_bytes[2]);
        uint8_t *d_x   = (uint8_t *)vram_reserve(dev, "invr.x", h->sec_bytes[3]);
        uint8_t *d_xs  = (uint8_t *)vram_reserve(dev, "invr.xs", h->sec_bytes[4]);
        Dsv41InvRopePackArgs *ka = (Dsv41InvRopePackArgs *)vram_reserve(dev, "invr.ka", sizeof(*ka));
        if (!d_in || !d_rot || !d_pos || !d_x || !d_xs || !ka) return -1;
        memcpy(d_in, c->sec[0], h->sec_bytes[0]);
        memcpy(d_rot, c->sec[1], h->sec_bytes[1]);
        memcpy(d_pos, c->sec[2], h->sec_bytes[2]);
        memset(d_x, 0xFE, h->sec_bytes[3]);
        memset(d_xs, 0xFF, h->sec_bytes[4]);
        Dsv41InvRopePackArgs k = {
            d_in, (const float *)d_rot, (const uint32_t *)d_pos, d_x, d_xs,
            h->M, H, H * 512U, h->in_bf16, h->flags, 0U
        };
        memcpy(ka, &k, sizeof(k));
        ka_va = ka;
        wgs = dsv41_e24a_inv_rope_pack_wgs(h->M, H);
        int rc = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
        if (rc != 0) return rc;
        ok = cmp_mxfp8_rows(d_x, d_xs, c->sec[3], c->sec[4], (size_t)h->M * 2U, 4096U, NULL, &rel, &bad);
        break;
    }
    case E24A_K_SHARED_SWIGLU_PAD: {
        uint8_t *d_in = (uint8_t *)vram_reserve(dev, "swi.in", h->sec_bytes[0]);
        uint8_t *d_f  = (uint8_t *)vram_reserve(dev, "swi.fp8", h->sec_bytes[1]);
        uint8_t *d_s  = (uint8_t *)vram_reserve(dev, "swi.sc", h->sec_bytes[2]);
        Dsv41SharedSwigluPadArgs *ka = (Dsv41SharedSwigluPadArgs *)vram_reserve(dev, "swi.ka", sizeof(*ka));
        if (!d_in || !d_f || !d_s || !ka) return -1;
        memcpy(d_in, c->sec[0], h->sec_bytes[0]);
        memset(d_f, 0xFE, h->sec_bytes[1]);
        memset(d_s, 0xFF, h->sec_bytes[2]);
        Dsv41SharedSwigluPadArgs k = {
            d_in, NULL, d_f, d_s, h->M, 1152U, 576U, h->in_bf16, h->fparam, h->flags, {0U, 0U}
        };
        ka_va = ka;
        wgs = dsv41_e24a_shared_swiglu_pad_wgs(h->M);
        int check_zsrc = ((h->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0U) && (h->in_bf16 == 0U);
        uint8_t *ref_f = NULL, *ref_s = NULL;
        if (check_zsrc) {
            Dsv41SharedSwigluPadArgs k0 = k;
            k0.flags &= ~DSV41_E24A_FLAG_ZERO_SRC;
            memcpy(ka, &k0, sizeof(k0));
            int rc0 = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
            if (rc0 != 0) return rc0;
            if (memcmp(d_in, c->sec[0], h->sec_bytes[0]) != 0) { bad++; ok = 0; }
            ref_f = (uint8_t *)malloc(h->sec_bytes[1]);
            ref_s = (uint8_t *)malloc(h->sec_bytes[2]);
            if (!ref_f || !ref_s) { free(ref_f); free(ref_s); return -1; }
            memcpy(ref_f, d_f, h->sec_bytes[1]);
            memcpy(ref_s, d_s, h->sec_bytes[2]);
            memcpy(d_in, c->sec[0], h->sec_bytes[0]);
            memset(d_f, 0xFE, h->sec_bytes[1]);
            memset(d_s, 0xFF, h->sec_bytes[2]);
        }
        memcpy(ka, &k, sizeof(k));
        int rc = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
        if (rc != 0) { free(ref_f); free(ref_s); return rc; }
        size_t b0 = 0;
        int ok0 = cmp_mxfp8_rows(d_f, d_s, c->sec[1], c->sec[2], h->M, 640U, NULL, &rel, &b0);
        ok = ok && ok0;
        bad += b0;
        /* Strictly assert exact pad bytes (576..639 = 0x00, sc[18..19] = 127) */
        for (uint32_t m = 0; m < h->M; m++) {
            for (uint32_t c0 = 576U; c0 < 640U; c0++) if (d_f[m * 640U + c0] != 0U) { bad++; ok = 0; }
            if (d_s[m * 20U + 18U] != 127U || d_s[m * 20U + 19U] != 127U) { bad++; ok = 0; }
        }
        if (check_zsrc) {
            if (memcmp(d_f, ref_f, h->sec_bytes[1]) != 0 || memcmp(d_s, ref_s, h->sec_bytes[2]) != 0) {
                fprintf(stderr, "ERROR: %s: GPU ZERO_SRC outputs differ from non-ZERO_SRC\n", h->name);
                bad++; ok = 0;
            }
            size_t nz = count_nonzero(d_in, h->sec_bytes[0]);
            if (nz != 0U) {
                fprintf(stderr, "ERROR: %s: GPU ZERO_SRC left %zu non-zero bytes in d_in\n", h->name, nz);
                bad += nz; ok = 0;
            }
            free(ref_f); free(ref_s);
        } else if (memcmp(d_in, c->sec[0], h->sec_bytes[0]) != 0) {
            fprintf(stderr, "ERROR: %s: GPU unexpectedly modified d_in\n", h->name);
            bad++; ok = 0;
        }
        break;
    }
    case E24A_K_BF16_TO_MXFP8: {
        uint32_t K = h->param0, Kp = h->param1 ? h->param1 : h->param0;
        uint8_t *d_in = (uint8_t *)vram_reserve(dev, "b2m.in", h->sec_bytes[0]);
        uint8_t *d_f  = (uint8_t *)vram_reserve(dev, "b2m.fp8", h->sec_bytes[1]);
        uint8_t *d_s  = (uint8_t *)vram_reserve(dev, "b2m.sc", h->sec_bytes[2]);
        Dsv41Bf16ToMxfp8Args *ka = (Dsv41Bf16ToMxfp8Args *)vram_reserve(dev, "b2m.ka", sizeof(*ka));
        if (!d_in || !d_f || !d_s || !ka) return -1;
        memcpy(d_in, c->sec[0], h->sec_bytes[0]);
        memset(d_f, 0xFE, h->sec_bytes[1]);
        memset(d_s, 0xFF, h->sec_bytes[2]);
        Dsv41Bf16ToMxfp8Args k = {
            d_in, d_f, d_s, h->M, K, Kp, K, Kp, Kp / 32U, h->in_bf16, h->flags, {0U, 0U}
        };
        ka_va = ka;
        wgs = dsv41_e24a_bf16_to_mxfp8_wgs(h->M, Kp);
        int check_zsrc = ((h->flags & DSV41_E24A_FLAG_ZERO_SRC) != 0U) && (h->in_bf16 == 0U);
        uint8_t *ref_f = NULL, *ref_s = NULL;
        if (check_zsrc) {
            Dsv41Bf16ToMxfp8Args k0 = k;
            k0.flags &= ~DSV41_E24A_FLAG_ZERO_SRC;
            memcpy(ka, &k0, sizeof(k0));
            int rc0 = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
            if (rc0 != 0) return rc0;
            if (memcmp(d_in, c->sec[0], h->sec_bytes[0]) != 0) { bad++; ok = 0; }
            ref_f = (uint8_t *)malloc(h->sec_bytes[1]);
            ref_s = (uint8_t *)malloc(h->sec_bytes[2]);
            if (!ref_f || !ref_s) { free(ref_f); free(ref_s); return -1; }
            memcpy(ref_f, d_f, h->sec_bytes[1]);
            memcpy(ref_s, d_s, h->sec_bytes[2]);
            memcpy(d_in, c->sec[0], h->sec_bytes[0]);
            memset(d_f, 0xFE, h->sec_bytes[1]);
            memset(d_s, 0xFF, h->sec_bytes[2]);
        }
        memcpy(ka, &k, sizeof(k));
        int rc = dispatch_sync(dev, h->kind, ka_va, wgs, h->name);
        if (rc != 0) { free(ref_f); free(ref_s); return rc; }
        size_t b0 = 0;
        int ok0 = cmp_mxfp8_rows(d_f, d_s, c->sec[1], c->sec[2], h->M, Kp, NULL, &rel, &b0);
        ok = ok && ok0;
        bad += b0;
        for (uint32_t m = 0; m < h->M; m++) {
            for (uint32_t c0 = K; c0 < Kp; c0++) if (d_f[(size_t)m * Kp + c0] != 0U) { bad++; ok = 0; }
            for (uint32_t b = K / 32U; b < Kp / 32U; b++) if (d_s[(size_t)m * (Kp / 32U) + b] != 127U) { bad++; ok = 0; }
        }
        if (check_zsrc) {
            if (memcmp(d_f, ref_f, h->sec_bytes[1]) != 0 || memcmp(d_s, ref_s, h->sec_bytes[2]) != 0) {
                fprintf(stderr, "ERROR: %s: GPU ZERO_SRC outputs differ from non-ZERO_SRC\n", h->name);
                bad++; ok = 0;
            }
            size_t nz = count_nonzero(d_in, h->sec_bytes[0]);
            if (nz != 0U) {
                fprintf(stderr, "ERROR: %s: GPU ZERO_SRC left %zu non-zero bytes in d_in\n", h->name, nz);
                bad += nz; ok = 0;
            }
            free(ref_f); free(ref_s);
        } else if (memcmp(d_in, c->sec[0], h->sec_bytes[0]) != 0) {
            fprintf(stderr, "ERROR: %s: GPU unexpectedly modified d_in\n", h->name);
            bad++; ok = 0;
        }
        break;
    }
    }

    printf("[GPU]   %-28s M=%2u WGs=%4u rel=%.2e bad=%zu guards=ok -> %s\n",
           h->name, h->M, wgs, rel, bad, ok ? "PASS" : "FAIL");
    if (ok && bench > 0 && ka_va) {
        uint64_t t0 = now_ns();
        for (int i = 0; i < bench; i++) {
            kfd_mgpu_enqueue(dev, g_kernels[h->kind].code_va, ka_va,
                             wgs * DSV41_E24A_BLOCK_X, DSV41_E24A_BLOCK_X,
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

    for (int i = 0; i < E24A_K_COUNT; i++) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", blobdir, g_kernels[i].filename);
        g_kernels[i].blob = slurp(path, &g_kernels[i].size);
        if (!verify_blob(&g_kernels[i])) return 1;
    }

    static E24aCase cases[128];
    for (int i = 0; i < ncases; i++) {
        if (!parse_and_audit_case(case_paths[i], &cases[i])) return 1;
    }

    if (dry) {
        printf("E24A_DRY_OK (%d kernels, %d fixtures audited, 0 GPU access)\n", E24A_K_COUNT, ncases);
        return 0;
    }

    if (kfd_mgpu_init(dev + 1) < 0) {
        fprintf(stderr, "ERROR: kfd_mgpu_init(%d) failed\n", dev + 1);
        return 1;
    }
    for (int i = 0; i < E24A_K_COUNT; i++) {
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
    printf(fails ? "E24A_GPU_FAIL (%d)\n" : "E24A_GPU_PASS (%d cases)\n", fails ? fails : ncases);
    return fails ? 1 : 0;
}
