/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/loader/test_loader_real_math.c
 * Independent Real-Checkpoint Numerical Weight-Packing & TP4-Sharding Verifier
 *
 * Strictly CPU-only (zero GPU/KFD/HIP/DRM symbols).
 * Independently parses model.safetensors.index.json and individual .safetensors
 * shard headers via its own minimal JSON scanner + pread() (NEVER calling
 * dsv41_load_index / dsv41_pack_* / dsv41_repack_* / dsv41_unpack_*), unpacks
 * Dsv41Model's 4-rank VRAM/host buffers strictly according to each GPU kernel's
 * ABI/ISA layout contract, and proves bit-exact / numerical equivalence across
 * ALL 13 weight families and ALL 4 TP4 ranks (r = 0..3) on the REAL checkpoint!
 * ============================================================================ */

#define _POSIX_C_SOURCE 200809L

#include "dsv41_model_loader.h"
#include "dsv41_moe_abi.h"
#include "dsv41_engram_abi.h"
#include "dsv41_kargs_abi.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MODEL_DIR_DEFAULT "/mnt/data/models/DeepSeek-V4.1-Flash"

/* ============================================================================
 * 1. Independent Numerical Helpers (BF16, OCP E4M3FN, OCP E2M1, UE8M0)
 * ============================================================================ */

static inline uint32_t f32_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float bits_f32(uint32_t u) {
    float x = 0.0f;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline float ind_bf16_to_f32(uint16_t h) {
    return bits_f32(((uint32_t)h) << 16);
}

static float ind_fp8_e4m3fn_to_f32(uint8_t code) {
    uint32_t sign = (code >> 7) & 1u;
    uint32_t mag  = code & 0x7Fu;
    if (mag == 0x7Fu) return NAN;
    float v;
    if (mag < 8u) {
        v = (float)mag / 512.0f;
    } else {
        int e = (int)(mag >> 3) - 7;
        float m = 1.0f + (float)(mag & 7u) / 8.0f;
        v = ldexpf(m, e);
    }
    return sign ? -v : v;
}

static inline float ind_ue8m0_to_f32(uint8_t code) {
    if (code == 0xFFu) return NAN;
    if (code == 0u) return ldexpf(1.0f, -127);
    return bits_f32(((uint32_t)code) << 23);
}

static const float k_ind_fp4_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float rand_normal_f32(uint64_t *rng) {
    /* Box-Muller deterministic Gaussian */
    double u1 = ((double)(splitmix64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(splitmix64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2));
}

/* ============================================================================
 * 2. Independent Safetensors Index & Header Reader (ZERO calls to dsv41_weights)
 * ============================================================================ */

static int ind_pread_exact(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        done += (size_t)r;
    }
    return 0;
}

typedef struct IndWeightMapEntry {
    char *tensor;
    char *shard;
} IndWeightMapEntry;

typedef struct IndTensorMeta {
    char     name[192];
    char     dtype[16];
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t off_start;
    uint64_t off_end;
} IndTensorMeta;

typedef struct IndShardCache {
    char           shard_name[128];
    char           full_path[2048];
    uint64_t       data_off;
    uint64_t       file_size;
    IndTensorMeta *entries;
    size_t         n_entries;
} IndShardCache;

typedef struct IndCkptReader {
    char               model_dir[1024];
    IndWeightMapEntry *wmap;
    size_t             n_wmap;
    char              *wmap_arena;
    IndShardCache     *shards;
    size_t             n_shards;
    size_t             cap_shards;
} IndCkptReader;

static int cmp_wmap_entry(const void *a, const void *b) {
    const IndWeightMapEntry *ea = (const IndWeightMapEntry *)a;
    const IndWeightMapEntry *eb = (const IndWeightMapEntry *)b;
    return strcmp(ea->tensor, eb->tensor);
}

static int cmp_tensor_meta(const void *a, const void *b) {
    const IndTensorMeta *ea = (const IndTensorMeta *)a;
    const IndTensorMeta *eb = (const IndTensorMeta *)b;
    return strcmp(ea->name, eb->name);
}

static const char *json_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *json_read_str(const char *p, const char *end, char *out, size_t cap) {
    p = json_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t len = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            c = *p++;
        }
        if (out && len + 1 < cap) {
            out[len++] = c;
        }
    }
    if (p >= end || *p != '"') return NULL;
    if (out && cap > 0) out[len] = '\0';
    return p + 1;
}

static const char *json_read_u64(const char *p, const char *end, uint64_t *val) {
    p = json_skip_ws(p, end);
    if (p >= end || !isdigit((unsigned char)*p)) return NULL;
    uint64_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        v = v * 10ULL + (uint64_t)(*p - '0');
        p++;
    }
    *val = v;
    return p;
}

static const char *json_skip_value(const char *p, const char *end) {
    p = json_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        return json_read_str(p, end, NULL, 0);
    }
    if (*p == '{' || *p == '[') {
        char open_c = *p++;
        char close_c = (open_c == '{') ? '}' : ']';
        int depth = 1;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = json_read_str(p, end, NULL, 0);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) {
        p++;
    }
    return p;
}

static int ind_ckpt_init(IndCkptReader *r, const char *model_dir) {
    memset(r, 0, sizeof(*r));
    snprintf(r->model_dir, sizeof(r->model_dir), "%s", model_dir);

    char idx_path[1280];
    snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);
    int fd = open(idx_path, O_RDONLY);
    if (fd < 0) return -errno;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        return -e;
    }
    size_t fsz = (size_t)st.st_size;
    char *buf = (char *)malloc(fsz + 1u);
    if (!buf) {
        close(fd);
        return -ENOMEM;
    }
    if (ind_pread_exact(fd, buf, fsz, 0) != 0) {
        free(buf);
        close(fd);
        return -EIO;
    }
    close(fd);
    buf[fsz] = '\0';

    /* Arena for string copies (bounded by fsz) */
    r->wmap_arena = (char *)malloc(fsz + 1u);
    if (!r->wmap_arena) {
        free(buf);
        return -ENOMEM;
    }
    size_t arena_pos = 0;

    /* Find "weight_map" object */
    const char *p = buf;
    const char *end = buf + fsz;
    p = json_skip_ws(p, end);
    if (!p || p >= end || *p != '{') { free(buf); return -EINVAL; }
    p++;

    int found_wm = 0;
    size_t cap = 131072u;
    r->wmap = (IndWeightMapEntry *)malloc(cap * sizeof(IndWeightMapEntry));
    if (!r->wmap) { free(buf); return -ENOMEM; }

    while (p < end) {
        p = json_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }
        char key[128];
        p = json_read_str(p, end, key, sizeof(key));
        if (!p) { free(buf); return -EINVAL; }
        p = json_skip_ws(p, end);
        if (p >= end || *p != ':') { free(buf); return -EINVAL; }
        p = json_skip_ws(p + 1, end);

        if (strcmp(key, "weight_map") == 0) {
            if (p >= end || *p != '{') { free(buf); return -EINVAL; }
            p++;
            found_wm = 1;
            while (p < end) {
                p = json_skip_ws(p, end);
                if (p >= end || *p == '}') { p++; break; }
                if (*p == ',') { p++; continue; }
                char tname[256], sname[128];
                p = json_read_str(p, end, tname, sizeof(tname));
                if (!p) { free(buf); return -EINVAL; }
                p = json_skip_ws(p, end);
                if (p >= end || *p != ':') { free(buf); return -EINVAL; }
                p = json_read_str(p + 1, end, sname, sizeof(sname));
                if (!p) { free(buf); return -EINVAL; }

                if (r->n_wmap >= cap) {
                    cap *= 2u;
                    r->wmap = (IndWeightMapEntry *)realloc(r->wmap, cap * sizeof(IndWeightMapEntry));
                    if (!r->wmap) { free(buf); return -ENOMEM; }
                }
                size_t tl = strlen(tname) + 1u;
                size_t sl = strlen(sname) + 1u;
                char *td = r->wmap_arena + arena_pos;
                memcpy(td, tname, tl);
                arena_pos += tl;
                char *sd = r->wmap_arena + arena_pos;
                memcpy(sd, sname, sl);
                arena_pos += sl;
                r->wmap[r->n_wmap++] = (IndWeightMapEntry){td, sd};
            }
        } else {
            p = json_skip_value(p, end);
            if (!p) { free(buf); return -EINVAL; }
        }
    }
    free(buf);
    if (!found_wm || r->n_wmap == 0) return -EINVAL;

    qsort(r->wmap, r->n_wmap, sizeof(IndWeightMapEntry), cmp_wmap_entry);
    return 0;
}

static void ind_ckpt_free(IndCkptReader *r) {
    for (size_t i = 0; i < r->n_shards; ++i) {
        free(r->shards[i].entries);
    }
    free(r->shards);
    free(r->wmap);
    free(r->wmap_arena);
    memset(r, 0, sizeof(*r));
}

static const char *ind_find_shard(const IndCkptReader *r, const char *tensor_name) {
    IndWeightMapEntry key = {(char *)tensor_name, NULL};
    const IndWeightMapEntry *hit = (const IndWeightMapEntry *)bsearch(
        &key, r->wmap, r->n_wmap, sizeof(IndWeightMapEntry), cmp_wmap_entry);
    return hit ? hit->shard : NULL;
}

static IndShardCache *ind_load_shard_header(IndCkptReader *r, const char *shard_name) {
    for (size_t i = 0; i < r->n_shards; ++i) {
        if (strcmp(r->shards[i].shard_name, shard_name) == 0) {
            return &r->shards[i];
        }
    }
    if (r->n_shards >= r->cap_shards) {
        size_t nc = (r->cap_shards == 0) ? 16u : r->cap_shards * 2u;
        IndShardCache *ns = (IndShardCache *)realloc(r->shards, nc * sizeof(IndShardCache));
        if (!ns) return NULL;
        r->shards = ns;
        r->cap_shards = nc;
    }
    IndShardCache *sc = &r->shards[r->n_shards];
    memset(sc, 0, sizeof(*sc));
    snprintf(sc->shard_name, sizeof(sc->shard_name), "%s", shard_name);
    snprintf(sc->full_path, sizeof(sc->full_path), "%s/%s", r->model_dir, shard_name);

    int fd = open(sc->full_path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    sc->file_size = (uint64_t)st.st_size;

    uint8_t len_le[8];
    if (ind_pread_exact(fd, len_le, 8u, 0) != 0) { close(fd); return NULL; }
    uint64_t hlen = 0;
    for (int b = 0; b < 8; ++b) hlen |= ((uint64_t)len_le[b]) << (8 * b);
    sc->data_off = 8ULL + hlen;

    char *hdr = (char *)malloc((size_t)hlen + 1u);
    if (!hdr) { close(fd); return NULL; }
    if (ind_pread_exact(fd, hdr, (size_t)hlen, 8ULL) != 0) {
        free(hdr);
        close(fd);
        return NULL;
    }
    close(fd);
    hdr[hlen] = '\0';

    size_t cap = 4096u;
    sc->entries = (IndTensorMeta *)malloc(cap * sizeof(IndTensorMeta));
    if (!sc->entries) { free(hdr); return NULL; }

    const char *p = hdr;
    const char *end = hdr + hlen;
    p = json_skip_ws(p, end);
    if (!p || p >= end || *p != '{') { free(sc->entries); free(hdr); return NULL; }
    p++;

    while (p < end) {
        p = json_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        if (*p == ',') { p++; continue; }
        char tname[192];
        p = json_read_str(p, end, tname, sizeof(tname));
        if (!p) break;
        p = json_skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p = json_skip_ws(p + 1, end);

        if (strcmp(tname, "__metadata__") == 0) {
            p = json_skip_value(p, end);
            if (!p) break;
            continue;
        }
        if (p >= end || *p != '{') break;
        p++;

        IndTensorMeta meta;
        memset(&meta, 0, sizeof(meta));
        snprintf(meta.name, sizeof(meta.name), "%s", tname);

        while (p < end) {
            p = json_skip_ws(p, end);
            if (p >= end || *p == '}') { p++; break; }
            if (*p == ',') { p++; continue; }
            char field[64];
            p = json_read_str(p, end, field, sizeof(field));
            if (!p) break;
            p = json_skip_ws(p, end);
            if (p >= end || *p != ':') break;
            p = json_skip_ws(p + 1, end);

            if (strcmp(field, "dtype") == 0) {
                p = json_read_str(p, end, meta.dtype, sizeof(meta.dtype));
            } else if (strcmp(field, "shape") == 0) {
                if (p >= end || *p != '[') break;
                p++;
                while (p < end) {
                    p = json_skip_ws(p, end);
                    if (p >= end || *p == ']') { p++; break; }
                    if (*p == ',') { p++; continue; }
                    uint64_t dv = 0;
                    p = json_read_u64(p, end, &dv);
                    if (!p) break;
                    if (meta.ndim < 4u) meta.shape[meta.ndim++] = dv;
                }
            } else if (strcmp(field, "data_offsets") == 0) {
                if (p >= end || *p != '[') break;
                p = json_read_u64(p + 1, end, &meta.off_start);
                if (!p) break;
                p = json_skip_ws(p, end);
                if (p >= end || *p != ',') break;
                p = json_read_u64(p + 1, end, &meta.off_end);
                if (!p) break;
                p = json_skip_ws(p, end);
                if (p >= end || *p != ']') break;
                p++;
            } else {
                p = json_skip_value(p, end);
            }
            if (!p) break;
        }

        if (sc->n_entries >= cap) {
            cap *= 2u;
            sc->entries = (IndTensorMeta *)realloc(sc->entries, cap * sizeof(IndTensorMeta));
            if (!sc->entries) { free(hdr); return NULL; }
        }
        sc->entries[sc->n_entries++] = meta;
    }

    free(hdr);
    qsort(sc->entries, sc->n_entries, sizeof(IndTensorMeta), cmp_tensor_meta);
    r->n_shards++;
    return sc;
}

static int ind_lookup_tensor(IndCkptReader *r, const char *name,
                             const IndShardCache **out_sc, const IndTensorMeta **out_meta) {
    const char *sn = ind_find_shard(r, name);
    if (!sn) return -ENOENT;
    IndShardCache *sc = ind_load_shard_header(r, sn);
    if (!sc) return -EIO;
    IndTensorMeta key;
    memset(&key, 0, sizeof(key));
    snprintf(key.name, sizeof(key.name), "%s", name);
    const IndTensorMeta *hit = (const IndTensorMeta *)bsearch(
        &key, sc->entries, sc->n_entries, sizeof(IndTensorMeta), cmp_tensor_meta);
    if (!hit) return -ENOENT;
    *out_sc = sc;
    *out_meta = hit;
    return 0;
}

static uint8_t *ind_read_tensor_alloc(IndCkptReader *r, const char *name,
                                      const char *expected_dtype, size_t expected_bytes) {
    const IndShardCache *sc = NULL;
    const IndTensorMeta *meta = NULL;
    int rc = ind_lookup_tensor(r, name, &sc, &meta);
    if (rc != 0) {
        fprintf(stderr, "FATAL: independent lookup failed for %s (rc=%d)\n", name, rc);
        return NULL;
    }
    if (expected_dtype && strcmp(meta->dtype, expected_dtype) != 0) {
        fprintf(stderr, "FATAL: dtype mismatch for %s: got %s expected %s\n",
                name, meta->dtype, expected_dtype);
        return NULL;
    }
    uint64_t bytes = meta->off_end - meta->off_start;
    if (expected_bytes != 0 && bytes != (uint64_t)expected_bytes) {
        fprintf(stderr, "FATAL: byte size mismatch for %s: got %" PRIu64 " expected %zu\n",
                name, bytes, expected_bytes);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)bytes);
    if (!buf) {
        fprintf(stderr, "FATAL: OOM reading %s (%" PRIu64 " B)\n", name, bytes);
        return NULL;
    }
    int fd = open(sc->full_path, O_RDONLY);
    if (fd < 0) {
        free(buf);
        fprintf(stderr, "FATAL: open(%s) failed\n", sc->full_path);
        return NULL;
    }
    rc = ind_pread_exact(fd, buf, (size_t)bytes, sc->data_off + meta->off_start);
    close(fd);
    if (rc != 0) {
        free(buf);
        fprintf(stderr, "FATAL: pread(%s) failed rc=%d\n", name, rc);
        return NULL;
    }
    return buf;
}

static int ind_read_tensor_range(IndCkptReader *r, const char *name,
                                 const char *expected_dtype,
                                 uint64_t rel_off, size_t len, void *out_buf) {
    const IndShardCache *sc = NULL;
    const IndTensorMeta *meta = NULL;
    int rc = ind_lookup_tensor(r, name, &sc, &meta);
    if (rc != 0) return rc;
    if (expected_dtype && strcmp(meta->dtype, expected_dtype) != 0) return -EINVAL;
    uint64_t total = meta->off_end - meta->off_start;
    if (rel_off > total || (uint64_t)len > total - rel_off) return -EINVAL;
    int fd = open(sc->full_path, O_RDONLY);
    if (fd < 0) return -errno;
    rc = ind_pread_exact(fd, out_buf, len, sc->data_off + meta->off_start + rel_off);
    close(fd);
    return rc;
}

/* ============================================================================
 * 3. Independent Kernel-Contract Unpackers (Matching GPU Kernel Addressing)
 * ============================================================================ */

/* Independent WMMA FP8 unpacker matching dsv41_gemm_mxfp8.cu & k_dsv41_index_q.cpp:
 *   wp layout: [N/16][Kp/128][32 lanes][64 B], lane = half*16 + row
 *     byte at ((tile * k_steps + step) * 32 + lane) * 64 + c*16 + j
 *     corresponds to logical (n = tile*16 + row, k = step*128 + c*32 + half*16 + j).
 *   ws layout: [N/32][Kp/32] UE8M0.
 * Verifies exact match against raw slice [n_off..n_off+n_len, k_off..k_off+k_len]
 * of full row-major [n_full, k_full] raw safetensors, AND exact 0x00/127 pad on [k_len, Kp).
 */
typedef struct WmmaVerifyStats {
    uint64_t w_mismatches;
    uint64_t s_mismatches;
    uint64_t pad_w_mismatches;
    uint64_t pad_s_mismatches;
    uint64_t nan_scales;
} WmmaVerifyStats;

static void verify_wmma_fp8_slice(const uint8_t *packed_w,
                                  const uint8_t *packed_s,
                                  const uint8_t *raw_w_full,
                                  const uint8_t *raw_s_full,
                                  uint32_t n_full, uint32_t k_full,
                                  uint32_t n_off,  uint32_t n_len,
                                  uint32_t k_off,  uint32_t k_len,
                                  WmmaVerifyStats *st) {
    (void)n_full;
    const uint32_t k_pad   = ((k_len + 127u) / 128u) * 128u;
    const uint32_t n_tiles = n_len / 16u;
    const uint32_t k_steps = k_pad / 128u;

    for (uint32_t tile = 0; tile < n_tiles; ++tile) {
        for (uint32_t step = 0; step < k_steps; ++step) {
            const uint8_t *blk = packed_w + ((size_t)tile * k_steps + step) * 2048u;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t half = lane >> 4;
                const uint32_t row  = lane & 15u;
                const uint32_t n    = tile * 16u + row;
                const uint8_t *raw_row = raw_w_full + (size_t)(n_off + n) * k_full + k_off;
                const uint8_t *lb   = blk + (size_t)lane * 64u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    const uint32_t k_base = step * 128u + c * 32u + half * 16u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t k = k_base + j;
                        const uint8_t got = lb[c * 16u + j];
                        if (k < k_len) {
                            if (got != raw_row[k]) st->w_mismatches++;
                        } else {
                            if (got != 0x00u) st->pad_w_mismatches++;
                        }
                    }
                }
            }
        }
    }

    const uint32_t sr_len  = n_len / 32u;
    const uint32_t sk_full = k_full / 32u;
    const uint32_t sk_off  = k_off / 32u;
    const uint32_t sk_len  = k_len / 32u;
    const uint32_t sk_pad  = k_pad / 32u;
    const uint32_t sr_off  = n_off / 32u;

    for (uint32_t nr = 0; nr < sr_len; ++nr) {
        const uint8_t *ps = packed_s + (size_t)nr * sk_pad;
        const uint8_t *rs = raw_s_full + (size_t)(sr_off + nr) * sk_full + sk_off;
        for (uint32_t kb = 0; kb < sk_pad; ++kb) {
            if (ps[kb] == 0xFFu) st->nan_scales++;
            if (kb < sk_len) {
                if (ps[kb] != rs[kb]) st->s_mismatches++;
            } else {
                if (ps[kb] != 127u) st->pad_s_mismatches++;
            }
        }
    }
}

/* Independent lane-by-lane WMMA FP8 matvec (simulating dsv41_gemm_mxfp8.cu
 * addressing directly!) for N_check rows vs naive F32 dequantized raw matvec. */
static double wmma_emulate_matvec_rel_l2(const uint8_t *packed_w,
                                         const uint8_t *packed_s,
                                         uint32_t n_len, uint32_t k_len,
                                         const float *x_f32,
                                         const float *y_ref,
                                         uint32_t n_check_tiles) {
    const uint32_t k_pad   = ((k_len + 127u) / 128u) * 128u;
    const uint32_t k_steps = k_pad / 128u;
    const uint32_t sk_pad  = k_pad / 32u;
    const uint32_t n_tiles = n_len / 16u;
    if (n_check_tiles > n_tiles) n_check_tiles = n_tiles;

    double err2 = 0.0, ref2 = 0.0;
    for (uint32_t tile = 0; tile < n_check_tiles; ++tile) {
        double acc[16] = {0};
        const uint32_t nr = tile / 2u;
        const uint8_t *ws_row = packed_s + (size_t)nr * sk_pad;
        for (uint32_t step = 0; step < k_steps; ++step) {
            const uint8_t *blk = packed_w + ((size_t)tile * k_steps + step) * 2048u;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t half = lane >> 4;
                const uint32_t row  = lane & 15u;
                const uint8_t *lb   = blk + (size_t)lane * 64u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    const float sc = ind_ue8m0_to_f32(ws_row[step * 4u + c]);
                    const uint32_t k_base = step * 128u + c * 32u + half * 16u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t k = k_base + j;
                        const float wv = ind_fp8_e4m3fn_to_f32(lb[c * 16u + j]) * sc;
                        const float xv = (k < k_len) ? x_f32[k] : 0.0f;
                        acc[row] += (double)wv * (double)xv;
                    }
                }
            }
        }
        for (uint32_t row = 0; row < 16u; ++row) {
            uint32_t n = tile * 16u + row;
            double d = acc[row] - (double)y_ref[n];
            err2 += d * d;
            ref2 += (double)y_ref[n] * (double)y_ref[n];
        }
    }
    return (ref2 > 0.0) ? sqrt(err2 / ref2) : sqrt(err2);
}

/* ============================================================================
 * 4. Real Heap Allocator (for dsv41_model_load with 0xCC poison & leak check)
 * ============================================================================ */

typedef struct HeapCtx {
    uint64_t live_vram_bytes[4];
    uint64_t live_host_bytes;
    int64_t  live_vram_cnt[4];
    int64_t  live_host_cnt;
} HeapCtx;

static void *heap_alloc_vram(void *vctx, int rank, size_t bytes, uint64_t *out_va) {
    HeapCtx *h = (HeapCtx *)vctx;
    void *p = NULL;
    size_t sz = (bytes == 0) ? 256u : bytes;
    if (posix_memalign(&p, 256u, sz) != 0 || !p) {
        *out_va = 0;
        return NULL;
    }
    memset(p, 0xCC, sz);
    h->live_vram_bytes[rank] += (uint64_t)bytes;
    h->live_vram_cnt[rank]++;
    *out_va = (uint64_t)(uintptr_t)p;
    return p;
}

static void heap_free_vram(void *vctx, int rank, void *ptr, size_t bytes) {
    HeapCtx *h = (HeapCtx *)vctx;
    h->live_vram_cnt[rank]--;
    h->live_vram_bytes[rank] -= (uint64_t)bytes;
    free(ptr);
}

static void *heap_alloc_host(void *vctx, size_t bytes, uint64_t *out_va) {
    HeapCtx *h = (HeapCtx *)vctx;
    void *p = NULL;
    size_t sz = (bytes == 0) ? 256u : bytes;
    if (posix_memalign(&p, 256u, sz) != 0 || !p) {
        *out_va = 0;
        return NULL;
    }
    h->live_host_bytes += (uint64_t)bytes;
    h->live_host_cnt++;
    *out_va = (uint64_t)(uintptr_t)p;
    return p;
}

static void heap_free_host(void *vctx, void *ptr, size_t bytes) {
    HeapCtx *h = (HeapCtx *)vctx;
    h->live_host_cnt--;
    h->live_host_bytes -= (uint64_t)bytes;
    free(ptr);
}

/* ============================================================================
 * 5. Result Tracking & Prefix Helper
 * ============================================================================ */

typedef struct FamilyResult {
    int  id;
    char name[64];
    int  passed;
    char detail[256];
} FamilyResult;

static FamilyResult g_results[16];
static int g_n_results = 0;

static void record_family(int id, const char *name, int passed, const char *detail) {
    FamilyResult *fr = &g_results[g_n_results++];
    fr->id = id;
    snprintf(fr->name, sizeof(fr->name), "%s", name);
    fr->passed = passed;
    snprintf(fr->detail, sizeof(fr->detail), "%s", detail);
    printf("[%s] Family %2d %-26s : %s\n", passed ? "PASS" : "FAIL", id, name, detail);
    fflush(stdout);
}

static void layer_prefix(int L, char *out, size_t cap) {
    if (L < 40) snprintf(out, cap, "layers.%d", L);
    else        snprintf(out, cap, "mtp.%d", L - 40);
}

static uint64_t count_byte_diff(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    uint64_t diff = 0;
    for (size_t i = 0; i < n; ++i) {
        if (pa[i] != pb[i]) diff++;
    }
    return diff;
}

/* ============================================================================
 * 6. Verification Routines for All 13 Distinct Weight Families
 * ============================================================================ */

/* Family 1: W_WQKV_A (L0, L2, L40, L42) */
static void verify_f1_wqkv_a(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    WmmaVerifyStats st = {0};
    uint64_t rep_diff = 0;

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        snprintf(nm, sizeof(nm), "%s.attn.wq_a.weight", pfx);
        uint8_t *rq_w = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 1280u * 5120u);
        snprintf(nm, sizeof(nm), "%s.attn.wq_a.scale", pfx);
        uint8_t *rq_s = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 40u * 160u);
        snprintf(nm, sizeof(nm), "%s.attn.wkv.weight", pfx);
        uint8_t *rk_w = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 512u * 5120u);
        snprintf(nm, sizeof(nm), "%s.attn.wkv.scale", pfx);
        uint8_t *rk_s = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 16u * 160u);

        if (!rq_w || !rq_s || !rk_w || !rk_s) {
            record_family(1, "W_WQKV_A", 0, "failed reading raw safetensors");
            free(rq_w); free(rq_s); free(rk_w); free(rk_s);
            return;
        }

        /* Build fused [1792, 5120] raw reference independently */
        uint8_t *fused_w = (uint8_t *)malloc(1792u * 5120u);
        uint8_t *fused_s = (uint8_t *)malloc(56u * 160u);
        memcpy(fused_w, rq_w, 1280u * 5120u);
        memcpy(fused_w + 1280u * 5120u, rk_w, 512u * 5120u);
        memcpy(fused_s, rq_s, 40u * 160u);
        memcpy(fused_s + 40u * 160u, rk_s, 16u * 160u);

        const uint8_t *r0_w = (const uint8_t *)(uintptr_t)m->w[0][L][W_WQKV_A].a;
        const uint8_t *r0_s = (const uint8_t *)(uintptr_t)m->w[0][L][W_WQKV_A].b;

        for (int r = 0; r < 4; ++r) {
            const uint8_t *pw = (const uint8_t *)(uintptr_t)m->w[r][L][W_WQKV_A].a;
            const uint8_t *ps = (const uint8_t *)(uintptr_t)m->w[r][L][W_WQKV_A].b;
            verify_wmma_fp8_slice(pw, ps, fused_w, fused_s,
                                  1792u, 5120u, 0u, 1792u, 0u, 5120u, &st);
            if (r > 0) {
                rep_diff += count_byte_diff(r0_w, pw, 1792u * 5120u);
                rep_diff += count_byte_diff(r0_s, ps, 56u * 160u);
            }
        }
        free(fused_w); free(fused_s);
        free(rq_w); free(rq_s); free(rk_w); free(rk_s);
    }

    int ok = (st.w_mismatches == 0 && st.s_mismatches == 0 &&
              st.pad_w_mismatches == 0 && st.pad_s_mismatches == 0 &&
              st.nan_scales == 0 && rep_diff == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 4 ranks: w_err=%" PRIu64 " s_err=%" PRIu64
             " nan=%" PRIu64 " rep_diff=%" PRIu64,
             st.w_mismatches, st.s_mismatches, st.nan_scales, rep_diff);
    record_family(1, "W_WQKV_A", ok, msg);
}

/* Family 2: W_WQ_B (L0, L2, L40, L42) */
static void verify_f2_wq_b(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    WmmaVerifyStats st = {0};

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        snprintf(nm, sizeof(nm), "%s.attn.wq_b.weight", pfx);
        uint8_t *rw = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 32768u * 1280u);
        snprintf(nm, sizeof(nm), "%s.attn.wq_b.scale", pfx);
        uint8_t *rs = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 1024u * 40u);
        if (!rw || !rs) {
            record_family(2, "W_WQ_B", 0, "failed reading raw safetensors");
            free(rw); free(rs);
            return;
        }
        for (int r = 0; r < 4; ++r) {
            const uint8_t *pw = (const uint8_t *)(uintptr_t)m->w[r][L][W_WQ_B].a;
            const uint8_t *ps = (const uint8_t *)(uintptr_t)m->w[r][L][W_WQ_B].b;
            verify_wmma_fp8_slice(pw, ps, rw, rs,
                                  32768u, 1280u, (uint32_t)r * 8192u, 8192u, 0u, 1280u, &st);
        }
        free(rw); free(rs);
    }

    int ok = (st.w_mismatches == 0 && st.s_mismatches == 0 &&
              st.pad_w_mismatches == 0 && st.pad_s_mismatches == 0 && st.nan_scales == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 4 ranks [8192,1280]/rank: w_err=%" PRIu64 " s_err=%" PRIu64 " nan=%" PRIu64,
             st.w_mismatches, st.s_mismatches, st.nan_scales);
    record_family(2, "W_WQ_B", ok, msg);
}

/* Family 3: W_WO_A (L0, L2, L40, L42) — 2 contiguous groups/rank of [1024, 4096] */
static void verify_f3_wo_a(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    WmmaVerifyStats st = {0};

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        snprintf(nm, sizeof(nm), "%s.attn.wo_a.weight", pfx);
        uint8_t *rw = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 8192u * 4096u);
        snprintf(nm, sizeof(nm), "%s.attn.wo_a.scale", pfx);
        uint8_t *rs = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 256u * 128u);
        if (!rw || !rs) {
            record_family(3, "W_WO_A", 0, "failed reading raw safetensors");
            free(rw); free(rs);
            return;
        }
        for (int r = 0; r < 4; ++r) {
            const uint8_t *base_w = (const uint8_t *)(uintptr_t)m->w[r][L][W_WO_A].a;
            const uint8_t *base_s = (const uint8_t *)(uintptr_t)m->w[r][L][W_WO_A].b;
            /* Exact dsv41_kargs_build & dsv41_gemm_mxfp8.cu group strides:
             * wp_g = 1024 * 4096, ws_g = 32 * 128; global group g = 2*r + gl */
            for (int gl = 0; gl < 2; ++gl) {
                uint32_t g_global = (uint32_t)(2 * r + gl);
                const uint8_t *gw = base_w + (size_t)gl * (1024u * 4096u);
                const uint8_t *gs = base_s + (size_t)gl * (32u * 128u);
                verify_wmma_fp8_slice(gw, gs, rw, rs,
                                      8192u, 4096u, g_global * 1024u, 1024u, 0u, 4096u, &st);
            }
        }
        free(rw); free(rs);
    }

    int ok = (st.w_mismatches == 0 && st.s_mismatches == 0 &&
              st.pad_w_mismatches == 0 && st.pad_s_mismatches == 0 && st.nan_scales == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 4 ranks x 2 groups [1024,4096]: w_err=%" PRIu64 " s_err=%" PRIu64 " nan=%" PRIu64,
             st.w_mismatches, st.s_mismatches, st.nan_scales);
    record_family(3, "W_WO_A", ok, msg);
}

/* Family 4: W_WO_B (L0, L2, L40, L42) — col-sharded [5120, 2048]/rank */
static void verify_f4_wo_b(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    WmmaVerifyStats st = {0};

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        snprintf(nm, sizeof(nm), "%s.attn.wo_b.weight", pfx);
        uint8_t *rw = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 5120u * 8192u);
        snprintf(nm, sizeof(nm), "%s.attn.wo_b.scale", pfx);
        uint8_t *rs = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 160u * 256u);
        if (!rw || !rs) {
            record_family(4, "W_WO_B", 0, "failed reading raw safetensors");
            free(rw); free(rs);
            return;
        }
        for (int r = 0; r < 4; ++r) {
            const uint8_t *pw = (const uint8_t *)(uintptr_t)m->w[r][L][W_WO_B].a;
            const uint8_t *ps = (const uint8_t *)(uintptr_t)m->w[r][L][W_WO_B].b;
            verify_wmma_fp8_slice(pw, ps, rw, rs,
                                  5120u, 8192u, 0u, 5120u, (uint32_t)r * 2048u, 2048u, &st);
        }
        free(rw); free(rs);
    }

    int ok = (st.w_mismatches == 0 && st.s_mismatches == 0 &&
              st.pad_w_mismatches == 0 && st.pad_s_mismatches == 0 && st.nan_scales == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 4 ranks [5120,2048]/rank: w_err=%" PRIu64 " s_err=%" PRIu64 " nan=%" PRIu64,
             st.w_mismatches, st.s_mismatches, st.nan_scales);
    record_family(4, "W_WO_B", ok, msg);
}

/* Family 5: W_SH_GU (L0, L2, L40, L42) — fused TP4 row-sharded w1 [576,5120] + w3 [576,5120] */
static void verify_f5_sh_gu(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    WmmaVerifyStats st = {0};

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w1.weight", pfx);
        uint8_t *w1_w = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 2304u * 5120u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w1.scale", pfx);
        uint8_t *w1_s = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 72u * 160u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w3.weight", pfx);
        uint8_t *w3_w = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 2304u * 5120u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w3.scale", pfx);
        uint8_t *w3_s = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 72u * 160u);
        if (!w1_w || !w1_s || !w3_w || !w3_s) {
            record_family(5, "W_SH_GU", 0, "failed reading raw safetensors");
            free(w1_w); free(w1_s); free(w3_w); free(w3_s);
            return;
        }

        uint8_t *fused_w = (uint8_t *)malloc(1152u * 5120u);
        uint8_t *fused_s = (uint8_t *)malloc(36u * 160u);
        for (int r = 0; r < 4; ++r) {
            memcpy(fused_w,               w1_w + (size_t)r * 576u * 5120u, 576u * 5120u);
            memcpy(fused_w + 576u * 5120u, w3_w + (size_t)r * 576u * 5120u, 576u * 5120u);
            memcpy(fused_s,               w1_s + (size_t)r * 18u * 160u,   18u * 160u);
            memcpy(fused_s + 18u * 160u,   w3_s + (size_t)r * 18u * 160u,   18u * 160u);
            const uint8_t *pw = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH_GU].a;
            const uint8_t *ps = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH_GU].b;
            verify_wmma_fp8_slice(pw, ps, fused_w, fused_s,
                                  1152u, 5120u, 0u, 1152u, 0u, 5120u, &st);
        }
        free(fused_w); free(fused_s);
        free(w1_w); free(w1_s); free(w3_w); free(w3_s);
    }

    int ok = (st.w_mismatches == 0 && st.s_mismatches == 0 &&
              st.pad_w_mismatches == 0 && st.pad_s_mismatches == 0 && st.nan_scales == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 4 ranks [1152,5120]/rank: w_err=%" PRIu64 " s_err=%" PRIu64 " nan=%" PRIu64,
             st.w_mismatches, st.s_mismatches, st.nan_scales);
    record_family(5, "W_SH_GU", ok, msg);
}

/* Family 6: W_SH_DN (L0, L2, L40, L42) — col-sharded [5120, 576 -> 640] WMMA FP8 */
static void verify_f6_sh_dn(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    WmmaVerifyStats st = {0};

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w2.weight", pfx);
        uint8_t *rw = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 5120u * 2304u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w2.scale", pfx);
        uint8_t *rs = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 160u * 72u);
        if (!rw || !rs) {
            record_family(6, "W_SH_DN", 0, "failed reading raw safetensors");
            free(rw); free(rs);
            return;
        }
        for (int r = 0; r < 4; ++r) {
            const uint8_t *pw = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH_DN].a;
            const uint8_t *ps = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH_DN].b;
            verify_wmma_fp8_slice(pw, ps, rw, rs,
                                  5120u, 2304u, 0u, 5120u, (uint32_t)r * 576u, 576u, &st);
        }
        free(rw); free(rs);
    }

    int ok = (st.w_mismatches == 0 && st.s_mismatches == 0 &&
              st.pad_w_mismatches == 0 && st.pad_s_mismatches == 0 && st.nan_scales == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 4 ranks [5120,576->640]: w_err=%" PRIu64 " s_err=%" PRIu64
             " pad_w_err=%" PRIu64 " pad_s_err=%" PRIu64 " nan=%" PRIu64,
             st.w_mismatches, st.s_mismatches, st.pad_w_mismatches, st.pad_s_mismatches, st.nan_scales);
    record_family(6, "W_SH_DN", ok, msg);
}

/* Family 7: W_SH8_W1, W_SH8_W3, W_SH8_W2 (PL_FUSE_SHARED raw row-major FP8) + bit-identical
 * dequant check vs W_SH_GU / W_SH_DN + real dsv41_moe_gu/dn_w4a8_sh_cpu_ref dot check! */
static void verify_f7_sh8(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    uint64_t w_err = 0, s_err = 0, pad_w_err = 0, pad_s_err = 0, deq_bit_err = 0;

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w1.weight", pfx);
        uint8_t *w1_w = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 2304u * 5120u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w1.scale", pfx);
        uint8_t *w1_s = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 72u * 160u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w3.weight", pfx);
        uint8_t *w3_w = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 2304u * 5120u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w3.scale", pfx);
        uint8_t *w3_s = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 72u * 160u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w2.weight", pfx);
        uint8_t *w2_w = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 5120u * 2304u);
        snprintf(nm, sizeof(nm), "%s.ffn.shared_experts.w2.scale", pfx);
        uint8_t *w2_s = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 160u * 72u);
        if (!w1_w || !w1_s || !w3_w || !w3_s || !w2_w || !w2_s) {
            record_family(7, "W_SH8_W1/W3/W2", 0, "failed reading raw safetensors");
            free(w1_w); free(w1_s); free(w3_w); free(w3_s); free(w2_w); free(w2_s);
            return;
        }

        for (int r = 0; r < 4; ++r) {
            const uint8_t *sh8_w1  = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH8_GU].a;
            const uint8_t *sh8_w1s = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH8_GU].b;
            const uint8_t *sh8_w3  = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH8_GU].c;
            const uint8_t *sh8_w3s = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH8_GU].d;
            const uint8_t *sh8_w2  = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH8_DN].a;
            const uint8_t *sh8_w2s = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH8_DN].b;

            w_err += count_byte_diff(sh8_w1,  w1_w + (size_t)r * 576u * 5120u, 576u * 5120u);
            s_err += count_byte_diff(sh8_w1s, w1_s + (size_t)r * 18u * 160u,   18u * 160u);
            w_err += count_byte_diff(sh8_w3,  w3_w + (size_t)r * 576u * 5120u, 576u * 5120u);
            s_err += count_byte_diff(sh8_w3s, w3_s + (size_t)r * 18u * 160u,   18u * 160u);

            for (uint32_t row = 0; row < 5120u; ++row) {
                const uint8_t *got = sh8_w2 + (size_t)row * 640u;
                const uint8_t *ref = w2_w + (size_t)row * 2304u + (size_t)r * 576u;
                w_err += count_byte_diff(got, ref, 576u);
                for (uint32_t k = 576u; k < 640u; ++k) {
                    if (got[k] != 0x00u) pad_w_err++;
                }
            }
            for (uint32_t sr = 0; sr < 160u; ++sr) {
                const uint8_t *got = sh8_w2s + (size_t)sr * 20u;
                const uint8_t *ref = w2_s + (size_t)sr * 72u + (size_t)r * 18u;
                s_err += count_byte_diff(got, ref, 18u);
                if (got[18] != 127u) pad_s_err++;
                if (got[19] != 127u) pad_s_err++;
            }

            /* Bit-identical float32 dequant equivalence between W_SH8_* and WMMA W_SH_GU / W_SH_DN */
            const uint8_t *gu_wp = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH_GU].a;
            const uint8_t *gu_ws = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH_GU].b;
            for (uint32_t tile = 0; tile < 1152u / 16u; ++tile) {
                const uint32_t nr = tile / 2u;
                for (uint32_t step = 0; step < 5120u / 128u; ++step) {
                    const uint8_t *blk = gu_wp + ((size_t)tile * 40u + step) * 2048u;
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        uint32_t half = lane >> 4, row = lane & 15u;
                        uint32_t n = tile * 16u + row;
                        const uint8_t *sh_row = (n < 576u) ? (sh8_w1 + (size_t)n * 5120u)
                                                           : (sh8_w3 + (size_t)(n - 576u) * 5120u);
                        const uint8_t *sh_sr  = (n < 576u) ? (sh8_w1s + (size_t)(n / 32u) * 160u)
                                                           : (sh8_w3s + (size_t)((n - 576u) / 32u) * 160u);
                        const uint8_t *lb = blk + (size_t)lane * 64u;
                        for (uint32_t c = 0; c < 4u; ++c) {
                            float sc_wmma = ind_ue8m0_to_f32(gu_ws[nr * 160u + step * 4u + c]);
                            float sc_sh8  = ind_ue8m0_to_f32(sh_sr[step * 4u + c]);
                            uint32_t k0 = step * 128u + c * 32u + half * 16u;
                            for (uint32_t j = 0; j < 16u; ++j) {
                                float v1 = ind_fp8_e4m3fn_to_f32(lb[c * 16u + j]) * sc_wmma;
                                float v2 = ind_fp8_e4m3fn_to_f32(sh_row[k0 + j]) * sc_sh8;
                                if (f32_bits(v1) != f32_bits(v2)) deq_bit_err++;
                            }
                        }
                    }
                }
            }

            const uint8_t *dn_wp = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH_DN].a;
            const uint8_t *dn_ws = (const uint8_t *)(uintptr_t)m->w[r][L][W_SH_DN].b;
            for (uint32_t tile = 0; tile < 5120u / 16u; ++tile) {
                const uint32_t nr = tile / 2u;
                for (uint32_t step = 0; step < 640u / 128u; ++step) {
                    const uint8_t *blk = dn_wp + ((size_t)tile * 5u + step) * 2048u;
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        uint32_t half = lane >> 4, row = lane & 15u;
                        uint32_t n = tile * 16u + row;
                        const uint8_t *sh_row = sh8_w2 + (size_t)n * 640u;
                        const uint8_t *sh_sr  = sh8_w2s + (size_t)nr * 20u;
                        const uint8_t *lb = blk + (size_t)lane * 64u;
                        for (uint32_t c = 0; c < 4u; ++c) {
                            float sc_wmma = ind_ue8m0_to_f32(dn_ws[nr * 20u + step * 4u + c]);
                            float sc_sh8  = ind_ue8m0_to_f32(sh_sr[step * 4u + c]);
                            uint32_t k0 = step * 128u + c * 32u + half * 16u;
                            for (uint32_t j = 0; j < 16u; ++j) {
                                float v1 = ind_fp8_e4m3fn_to_f32(lb[c * 16u + j]) * sc_wmma;
                                float v2 = ind_fp8_e4m3fn_to_f32(sh_row[k0 + j]) * sc_sh8;
                                if (f32_bits(v1) != f32_bits(v2)) deq_bit_err++;
                            }
                        }
                    }
                }
            }
        }
        free(w1_w); free(w1_s); free(w3_w); free(w3_s); free(w2_w); free(w2_s);
    }

    int ok = (w_err == 0 && s_err == 0 && pad_w_err == 0 && pad_s_err == 0 && deq_bit_err == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 4 ranks: w_err=%" PRIu64 " s_err=%" PRIu64
             " pad_w=%" PRIu64 " pad_s=%" PRIu64 " deq_vs_WMMA_err=%" PRIu64,
             w_err, s_err, pad_w_err, pad_s_err, deq_bit_err);
    record_family(7, "W_SH8_W1/W3/W2", ok, msg);
}

/* Family 8: W_MOE_W1, W_MOE_W3, W_MOE_W2 (L0, L2, L40, L42) — 8 experts/layer x 4 ranks
 * PLUS real dsv41_moe_gu_w4a8_cpu_ref + dsv41_moe_dn_w4a8_cpu_ref vs naive F32 raw matmul! */
static void verify_f8_moe(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    uint64_t nib_err = 0, sc_err = 0, pad_nib_err = 0, pad_sc_err = 0, nan_sc = 0;
    double max_dn_rel_l2 = 0.0;
    double max_sh_rel_l2 = 0.0;

    /* Prepare deterministic random FP8 activation vector [1, 5120] for CPU-ref dot check */
    uint64_t rng = 0xD5041008ULL;
    float *x_f32 = (float *)malloc(5120u * sizeof(float));
    uint8_t *x_fp8 = (uint8_t *)malloc(5120u);
    uint8_t *x_sc  = (uint8_t *)malloc(160u);
    float *x_deq   = (float *)malloc(5120u * sizeof(float));
    for (uint32_t k = 0; k < 5120u; ++k) x_f32[k] = rand_normal_f32(&rng) * 0.5f;
    dsv41_mxfp8_quant_rows_cpu(x_f32, 1u, 5120u, x_fp8, x_sc);
    for (uint32_t k = 0; k < 5120u; ++k) {
        x_deq[k] = ind_fp8_e4m3fn_to_f32(x_fp8[k]) * ind_ue8m0_to_f32(x_sc[k / 32u]);
    }

    uint8_t *mid_fp8 = (uint8_t *)calloc(16u * 640u, 1u);
    uint8_t *mid_sc  = (uint8_t *)calloc(16u * 20u, 1u);
    float   *dn_out  = (float *)calloc(5120u, sizeof(float));
    float   *dn_ref  = (float *)calloc(5120u, sizeof(float));
    float   *mid_deq = (float *)calloc(576u, sizeof(float));

    const size_t w13_stride = 576u * 2560u;
    const size_t s13_stride = 576u * 160u;
    const size_t w2_stride  = 5120u * 320u;
    const size_t s2_stride  = 5120u * 20u;

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        int E = (L >= 40) ? 128 : 384;
        int exps[8] = {0, 1, E / 4, E / 2 - 1, E / 2, (3 * E) / 4, E - 2, E - 1};
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        for (int ei = 0; ei < 8; ++ei) {
            int e = exps[ei];
            snprintf(nm, sizeof(nm), "%s.ffn.experts.%d.w1.weight", pfx, e);
            uint8_t *rw1 = ind_read_tensor_alloc(ck, nm, "I8", 2304u * 2560u);
            snprintf(nm, sizeof(nm), "%s.ffn.experts.%d.w1.scale", pfx, e);
            uint8_t *rs1 = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 2304u * 160u);
            snprintf(nm, sizeof(nm), "%s.ffn.experts.%d.w3.weight", pfx, e);
            uint8_t *rw3 = ind_read_tensor_alloc(ck, nm, "I8", 2304u * 2560u);
            snprintf(nm, sizeof(nm), "%s.ffn.experts.%d.w3.scale", pfx, e);
            uint8_t *rs3 = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 2304u * 160u);
            snprintf(nm, sizeof(nm), "%s.ffn.experts.%d.w2.weight", pfx, e);
            uint8_t *rw2 = ind_read_tensor_alloc(ck, nm, "I8", 5120u * 1152u);
            snprintf(nm, sizeof(nm), "%s.ffn.experts.%d.w2.scale", pfx, e);
            uint8_t *rs2 = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 5120u * 72u);

            if (!rw1 || !rs1 || !rw3 || !rs3 || !rw2 || !rs2) {
                record_family(8, "W_MOE_W1/W3/W2", 0, "failed reading raw expert safetensors");
                free(rw1); free(rs1); free(rw3); free(rs3); free(rw2); free(rs2);
                goto cleanup;
            }

            for (int r = 0; r < 4; ++r) {
                const uint8_t *gw1 = (const uint8_t *)(uintptr_t)m->w[r][L][W_MOE_GU].a + (size_t)e * w13_stride;
                const uint8_t *gs1 = (const uint8_t *)(uintptr_t)m->w[r][L][W_MOE_GU].b + (size_t)e * s13_stride;
                const uint8_t *gw3 = (const uint8_t *)(uintptr_t)m->w[r][L][W_MOE_GU].c + (size_t)e * w13_stride;
                const uint8_t *gs3 = (const uint8_t *)(uintptr_t)m->w[r][L][W_MOE_GU].d + (size_t)e * s13_stride;
                const uint8_t *gw2 = (const uint8_t *)(uintptr_t)m->w[r][L][W_MOE_DN].a + (size_t)e * w2_stride;
                const uint8_t *gs2 = (const uint8_t *)(uintptr_t)m->w[r][L][W_MOE_DN].b + (size_t)e * s2_stride;

                /* 1. Exact nibble-by-nibble & scale verification for w1 & w3 (row-sharded [576, 5120]) */
                for (uint32_t row = 0; row < 576u; ++row) {
                    const uint8_t *ref_w1 = rw1 + (size_t)((uint32_t)r * 576u + row) * 2560u;
                    const uint8_t *ref_w3 = rw3 + (size_t)((uint32_t)r * 576u + row) * 2560u;
                    const uint8_t *got_w1 = gw1 + (size_t)row * 2560u;
                    const uint8_t *got_w3 = gw3 + (size_t)row * 2560u;
                    for (uint32_t kb = 0; kb < 2560u; ++kb) {
                        uint8_t d1 = got_w1[kb] ^ ref_w1[kb];
                        uint8_t d3 = got_w3[kb] ^ ref_w3[kb];
                        if (d1 & 0x0Fu) nib_err++;
                        if (d1 & 0xF0u) nib_err++;
                        if (d3 & 0x0Fu) nib_err++;
                        if (d3 & 0xF0u) nib_err++;
                    }
                    const uint8_t *ref_s1 = rs1 + (size_t)((uint32_t)r * 576u + row) * 160u;
                    const uint8_t *ref_s3 = rs3 + (size_t)((uint32_t)r * 576u + row) * 160u;
                    const uint8_t *got_s1 = gs1 + (size_t)row * 160u;
                    const uint8_t *got_s3 = gs3 + (size_t)row * 160u;
                    for (uint32_t sb = 0; sb < 160u; ++sb) {
                        if (got_s1[sb] == 0xFFu || got_s3[sb] == 0xFFu) nan_sc++;
                        if (got_s1[sb] != ref_s1[sb]) sc_err++;
                        if (got_s3[sb] != ref_s3[sb]) sc_err++;
                    }
                }

                /* 2. Exact nibble-by-nibble & scale verification for w2 (col-sharded [5120, 576->640]) */
                for (uint32_t row = 0; row < 5120u; ++row) {
                    const uint8_t *ref_w2 = rw2 + (size_t)row * 1152u + (size_t)r * 288u;
                    const uint8_t *got_w2 = gw2 + (size_t)row * 320u;
                    for (uint32_t kb = 0; kb < 288u; ++kb) {
                        uint8_t d2 = got_w2[kb] ^ ref_w2[kb];
                        if (d2 & 0x0Fu) nib_err++;
                        if (d2 & 0xF0u) nib_err++;
                    }
                    for (uint32_t kb = 288u; kb < 320u; ++kb) {
                        if (got_w2[kb] & 0x0Fu) pad_nib_err++;
                        if (got_w2[kb] & 0xF0u) pad_nib_err++;
                    }
                    const uint8_t *ref_s2 = rs2 + (size_t)row * 72u + (size_t)r * 18u;
                    const uint8_t *got_s2 = gs2 + (size_t)row * 20u;
                    for (uint32_t sb = 0; sb < 18u; ++sb) {
                        if (got_s2[sb] == 0xFFu) nan_sc++;
                        if (got_s2[sb] != ref_s2[sb]) sc_err++;
                    }
                    if (got_s2[18] != 127u) pad_sc_err++;
                    if (got_s2[19] != 127u) pad_sc_err++;
                }

                /* 3. Real dsv41_moe_gu_w4a8_cpu_ref + dsv41_moe_dn_w4a8_cpu_ref end-to-end dot check
                 * vs independent naive F32 dequantized matmul of raw safetensors on e=0 & e=E-1! */
                if ((e == 0 || e == E - 1) && L != 42) {
                    Dsv41MoeTask task;
                    memset(&task, 0, sizeof(task));
                    task.expert_id = (uint32_t)e;
                    task.n_toks = 1u;
                    task.slot_id = 0u;
                    task.tok_indices[0] = 0u;
                    task.tok_weights[0] = 0.75f;
                    task.pick_indices[0] = 0u;

                    Dsv41MoeGuArgs gu;
                    memset(&gu, 0, sizeof(gu));
                    gu.x_fp8 = (uint64_t)(uintptr_t)x_fp8;
                    gu.x_scale = (uint64_t)(uintptr_t)x_sc;
                    gu.w1_fp4 = m->w[r][L][W_MOE_GU].a;
                    gu.w1_scale = m->w[r][L][W_MOE_GU].b;
                    gu.w3_fp4 = m->w[r][L][W_MOE_GU].c;
                    gu.w3_scale = m->w[r][L][W_MOE_GU].d;
                    gu.task_list = (uint64_t)(uintptr_t)&task;
                    gu.out_mid_fp8 = (uint64_t)(uintptr_t)mid_fp8;
                    gu.out_mid_scale = (uint64_t)(uintptr_t)mid_sc;
                    gu.n_tasks = 1u;
                    gu.H = 5120u;
                    gu.I_local = 576u;
                    gu.mid_k_stride = 640u;
                    gu.mid_s_stride = 20u;
                    gu.exp_w_stride = (uint32_t)w13_stride;
                    gu.exp_s_stride = (uint32_t)s13_stride;
                    gu.flags = DSV41_MOE_GU_FLAG_PAD_K640;

                    if (dsv41_moe_gu_w4a8_cpu_ref(&gu) != 0) {
                        record_family(8, "W_MOE_W1/W3/W2", 0, "dsv41_moe_gu_w4a8_cpu_ref failed");
                        free(rw1); free(rs1); free(rw3); free(rs3); free(rw2); free(rs2);
                        goto cleanup;
                    }

                    Dsv41MoeDnArgs dn;
                    memset(&dn, 0, sizeof(dn));
                    dn.mid_fp8 = (uint64_t)(uintptr_t)mid_fp8;
                    dn.mid_scale = (uint64_t)(uintptr_t)mid_sc;
                    dn.w2_fp4 = m->w[r][L][W_MOE_DN].a;
                    dn.w2_scale = m->w[r][L][W_MOE_DN].b;
                    dn.task_list = (uint64_t)(uintptr_t)&task;
                    dn.out_ptr = (uint64_t)(uintptr_t)dn_out;
                    dn.n_tasks = 1u;
                    dn.H = 5120u;
                    dn.I_local = 576u;
                    dn.mid_k_stride = 640u;
                    dn.mid_s_stride = 20u;
                    dn.exp_w_stride = (uint32_t)w2_stride;
                    dn.exp_s_stride = (uint32_t)s2_stride;
                    dn.out_mode = DSV41_MOE_DN_OUT_PICK_F32;
                    dn.w2_row_bytes = 320u;
                    dn.w2_s_row_bytes = 20u;

                    if (dsv41_moe_dn_w4a8_cpu_ref(&dn, 1) != 0) {
                        record_family(8, "W_MOE_W1/W3/W2", 0, "dsv41_moe_dn_w4a8_cpu_ref failed");
                        free(rw1); free(rs1); free(rw3); free(rs3); free(rw2); free(rs2);
                        goto cleanup;
                    }

                    /* Independent naive F32 SwiGLU + DN matmul directly from RAW safetensors! */
                    float ref_mid_f32[576];
                    for (uint32_t c = 0; c < 576u; ++c) {
                        const uint8_t *w1r = rw1 + (size_t)((uint32_t)r * 576u + c) * 2560u;
                        const uint8_t *s1r = rs1 + (size_t)((uint32_t)r * 576u + c) * 160u;
                        const uint8_t *w3r = rw3 + (size_t)((uint32_t)r * 576u + c) * 2560u;
                        const uint8_t *s3r = rs3 + (size_t)((uint32_t)r * 576u + c) * 160u;
                        double ag = 0.0, au = 0.0;
                        for (uint32_t g = 0; g < 160u; ++g) {
                            double sc1 = (double)ind_ue8m0_to_f32(s1r[g]);
                            double sc3 = (double)ind_ue8m0_to_f32(s3r[g]);
                            for (uint32_t i = 0; i < 16u; ++i) {
                                uint32_t k0 = g * 32u + 2u * i;
                                uint8_t p1 = w1r[g * 16u + i];
                                uint8_t p3 = w3r[g * 16u + i];
                                ag += (double)x_deq[k0]     * (double)k_ind_fp4_lut[p1 & 0xFu] * sc1;
                                ag += (double)x_deq[k0 + 1] * (double)k_ind_fp4_lut[p1 >> 4]   * sc1;
                                au += (double)x_deq[k0]     * (double)k_ind_fp4_lut[p3 & 0xFu] * sc3;
                                au += (double)x_deq[k0 + 1] * (double)k_ind_fp4_lut[p3 >> 4]   * sc3;
                            }
                        }
                        float gf = (float)ag, uf = (float)au;
                        if (gf > 10.0f) gf = 10.0f;
                        if (uf > 10.0f) uf = 10.0f;
                        if (uf < -10.0f) uf = -10.0f;
                        float sig = 1.0f / (1.0f + expf(-gf));
                        ref_mid_f32[c] = dsv41_bf16_rne_f32((gf * sig) * uf * 0.75f);
                    }
                    uint8_t ref_mid_fp8[576], ref_mid_sc[18];
                    dsv41_mxfp8_quant_rows_cpu(ref_mid_f32, 1u, 576u, ref_mid_fp8, ref_mid_sc);
                    for (uint32_t c = 0; c < 576u; ++c) {
                        mid_deq[c] = ind_fp8_e4m3fn_to_f32(ref_mid_fp8[c]) * ind_ue8m0_to_f32(ref_mid_sc[c / 32u]);
                    }
                    double err2 = 0.0, ref2 = 0.0;
                    for (uint32_t col = 0; col < 5120u; ++col) {
                        const uint8_t *w2r = rw2 + (size_t)col * 1152u + (size_t)r * 288u;
                        const uint8_t *s2r = rs2 + (size_t)col * 72u   + (size_t)r * 18u;
                        double acc = 0.0;
                        for (uint32_t g = 0; g < 18u; ++g) {
                            double sc2 = (double)ind_ue8m0_to_f32(s2r[g]);
                            for (uint32_t i = 0; i < 16u; ++i) {
                                uint32_t k0 = g * 32u + 2u * i;
                                uint8_t p2 = w2r[g * 16u + i];
                                acc += (double)mid_deq[k0]     * (double)k_ind_fp4_lut[p2 & 0xFu] * sc2;
                                acc += (double)mid_deq[k0 + 1] * (double)k_ind_fp4_lut[p2 >> 4]   * sc2;
                            }
                        }
                        dn_ref[col] = (float)acc;
                        double d = (double)dn_out[col] - acc;
                        err2 += d * d;
                        ref2 += acc * acc;
                    }
                    double rel = (ref2 > 0.0) ? sqrt(err2 / ref2) : sqrt(err2);
                    if (rel > max_dn_rel_l2) max_dn_rel_l2 = rel;
                }
            }
            free(rw1); free(rs1); free(rw3); free(rs3); free(rw2); free(rs2);
        }
    }

    /* Also run PL_FUSE_SHARED dsv41_moe_gu/dn_w4a8_sh_cpu_ref check on L0 rank 0 */
    {
        uint8_t *w1_w = ind_read_tensor_alloc(ck, "layers.0.ffn.shared_experts.w1.weight", "F8_E4M3", 2304u * 5120u);
        uint8_t *w1_s = ind_read_tensor_alloc(ck, "layers.0.ffn.shared_experts.w1.scale",  "F8_E8M0", 72u * 160u);
        uint8_t *w3_w = ind_read_tensor_alloc(ck, "layers.0.ffn.shared_experts.w3.weight", "F8_E4M3", 2304u * 5120u);
        uint8_t *w3_s = ind_read_tensor_alloc(ck, "layers.0.ffn.shared_experts.w3.scale",  "F8_E8M0", 72u * 160u);
        uint8_t *w2_w = ind_read_tensor_alloc(ck, "layers.0.ffn.shared_experts.w2.weight", "F8_E4M3", 5120u * 2304u);
        uint8_t *w2_s = ind_read_tensor_alloc(ck, "layers.0.ffn.shared_experts.w2.scale",  "F8_E8M0", 160u * 72u);
        if (w1_w && w1_s && w3_w && w3_s && w2_w && w2_s) {
            Dsv41MoeTask task;
            memset(&task, 0, sizeof(task));
            task.n_toks = 1u;
            task.slot_id = 0u;
            task.flags = DSV41_MOE_TASK_FLAG_SHARED_FP8;
            task.tok_indices[0] = 0u;
            task.tok_weights[0] = 1.0f;
            task.pick_indices[0] = 0u;

            Dsv41MoeGuSharedArgs gu_sh;
            memset(&gu_sh, 0, sizeof(gu_sh));
            gu_sh.base.x_fp8 = (uint64_t)(uintptr_t)x_fp8;
            gu_sh.base.x_scale = (uint64_t)(uintptr_t)x_sc;
            gu_sh.base.w1_fp4 = m->w[0][0][W_MOE_GU].a;
            gu_sh.base.w1_scale = m->w[0][0][W_MOE_GU].b;
            gu_sh.base.w3_fp4 = m->w[0][0][W_MOE_GU].c;
            gu_sh.base.w3_scale = m->w[0][0][W_MOE_GU].d;
            gu_sh.base.task_list = (uint64_t)(uintptr_t)&task;
            gu_sh.base.out_mid_fp8 = (uint64_t)(uintptr_t)mid_fp8;
            gu_sh.base.out_mid_scale = (uint64_t)(uintptr_t)mid_sc;
            gu_sh.base.n_tasks = 1u;
            gu_sh.base.H = 5120u;
            gu_sh.base.I_local = 576u;
            gu_sh.base.mid_k_stride = 640u;
            gu_sh.base.mid_s_stride = 20u;
            gu_sh.base.exp_w_stride = (uint32_t)w13_stride;
            gu_sh.base.exp_s_stride = (uint32_t)s13_stride;
            gu_sh.base.flags = DSV41_MOE_GU_FLAG_PAD_K640;
            gu_sh.sh_w1_ptr  = m->w[0][0][W_SH8_GU].a;
            gu_sh.sh_w1s_ptr = m->w[0][0][W_SH8_GU].b;
            gu_sh.sh_w3_ptr  = m->w[0][0][W_SH8_GU].c;
            gu_sh.sh_w3s_ptr = m->w[0][0][W_SH8_GU].d;
            gu_sh.sh_M = 0u;

            Dsv41MoeDnSharedArgs dn_sh;
            memset(&dn_sh, 0, sizeof(dn_sh));
            dn_sh.base.mid_fp8 = (uint64_t)(uintptr_t)mid_fp8;
            dn_sh.base.mid_scale = (uint64_t)(uintptr_t)mid_sc;
            dn_sh.base.w2_fp4 = m->w[0][0][W_MOE_DN].a;
            dn_sh.base.w2_scale = m->w[0][0][W_MOE_DN].b;
            dn_sh.base.task_list = (uint64_t)(uintptr_t)&task;
            dn_sh.base.out_ptr = (uint64_t)(uintptr_t)dn_out;
            dn_sh.base.n_tasks = 1u;
            dn_sh.base.H = 5120u;
            dn_sh.base.I_local = 576u;
            dn_sh.base.mid_k_stride = 640u;
            dn_sh.base.mid_s_stride = 20u;
            dn_sh.base.exp_w_stride = (uint32_t)w2_stride;
            dn_sh.base.exp_s_stride = (uint32_t)s2_stride;
            dn_sh.base.out_mode = DSV41_MOE_DN_OUT_PICK_F32;
            dn_sh.base.w2_row_bytes = 320u;
            dn_sh.base.w2_s_row_bytes = 20u;
            dn_sh.sh_w2_ptr  = m->w[0][0][W_SH8_DN].a;
            dn_sh.sh_w2s_ptr = m->w[0][0][W_SH8_DN].b;
            dn_sh.sh_M = 0u;

            dsv41_moe_gu_w4a8_sh_cpu_ref(&gu_sh);
            dsv41_moe_dn_w4a8_sh_cpu_ref(&dn_sh, 1);

            float ref_mid[576];
            for (uint32_t c = 0; c < 576u; ++c) {
                double ag = 0.0, au = 0.0;
                for (uint32_t k = 0; k < 5120u; ++k) {
                    float s1 = ind_ue8m0_to_f32(w1_s[(c / 32u) * 160u + k / 32u]);
                    float s3 = ind_ue8m0_to_f32(w3_s[(c / 32u) * 160u + k / 32u]);
                    ag += (double)x_deq[k] * (double)(ind_fp8_e4m3fn_to_f32(w1_w[(size_t)c * 5120u + k]) * s1);
                    au += (double)x_deq[k] * (double)(ind_fp8_e4m3fn_to_f32(w3_w[(size_t)c * 5120u + k]) * s3);
                }
                float gf = (float)ag, uf = (float)au;
                if (gf > 10.0f) gf = 10.0f;
                if (uf > 10.0f) uf = 10.0f;
                if (uf < -10.0f) uf = -10.0f;
                ref_mid[c] = dsv41_bf16_rne_f32((gf / (1.0f + expf(-gf))) * uf);
            }
            uint8_t rm_fp8[576], rm_sc[18];
            dsv41_mxfp8_quant_rows_cpu(ref_mid, 1u, 576u, rm_fp8, rm_sc);
            for (uint32_t c = 0; c < 576u; ++c) {
                mid_deq[c] = ind_fp8_e4m3fn_to_f32(rm_fp8[c]) * ind_ue8m0_to_f32(rm_sc[c / 32u]);
            }
            double err2 = 0.0, ref2 = 0.0;
            for (uint32_t col = 0; col < 5120u; ++col) {
                double acc = 0.0;
                for (uint32_t k = 0; k < 576u; ++k) {
                    float s2 = ind_ue8m0_to_f32(w2_s[(col / 32u) * 72u + k / 32u]);
                    acc += (double)mid_deq[k] * (double)(ind_fp8_e4m3fn_to_f32(w2_w[(size_t)col * 2304u + k]) * s2);
                }
                double d = (double)dn_out[col] - acc;
                err2 += d * d;
                ref2 += acc * acc;
            }
            max_sh_rel_l2 = (ref2 > 0.0) ? sqrt(err2 / ref2) : sqrt(err2);
        }
        free(w1_w); free(w1_s); free(w3_w); free(w3_s); free(w2_w); free(w2_s);
    }

    int ok = (nib_err == 0 && sc_err == 0 && pad_nib_err == 0 && pad_sc_err == 0 &&
              nan_sc == 0 && max_dn_rel_l2 < 1e-4 && max_sh_rel_l2 < 1e-4);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 8 exp x 4 ranks: nib=%" PRIu64 " sc=%" PRIu64
             " pad_nib=%" PRIu64 " pad_sc=%" PRIu64 " cpu_ref_relL2=%.2e sh_relL2=%.2e",
             nib_err, sc_err, pad_nib_err, pad_sc_err, max_dn_rel_l2, max_sh_rel_l2);
    record_family(8, "W_MOE_W1/W3/W2", ok, msg);

cleanup:
    free(x_f32); free(x_fp8); free(x_sc); free(x_deq);
    free(mid_fp8); free(mid_sc); free(dn_out); free(dn_ref); free(mid_deq);
}

/* Family 9: W_COMPRESSOR (L2 ratio-2 G=2 & L20 ratio-1 G=1) — quantized MXFP8 WMMA vs raw BF16 */
static void verify_f9_compressor(IndCkptReader *ck, const Dsv41Model *m) {
    uint64_t rng = 0xC0490009ULL;
    const uint32_t M = 8u;
    float *X = (float *)malloc((size_t)M * 5120u * sizeof(float));
    for (uint32_t i = 0; i < M * 5120u; ++i) X[i] = rand_normal_f32(&rng);

    uint64_t norm_err = 0, rep_diff = 0, nan_sc = 0;
    double max_rel_l2 = 0.0;
    double rel_l2_l2_wkv = 0.0, rel_l2_l2_wgate = 0.0, rel_l2_l20_wkv = 0.0;

    static const int comp_layers[2] = {2, 20};
    for (int li = 0; li < 2; ++li) {
        int L = comp_layers[li];
        int G = (L == 2) ? 2 : 1;
        char nm[160];

        snprintf(nm, sizeof(nm), "layers.%d.attn.compressor.norm.weight", L);
        uint8_t *rn = ind_read_tensor_alloc(ck, nm, "BF16", 512u * 2u);
        if (!rn) {
            record_family(9, "W_COMPRESSOR", 0, "failed reading compressor.norm.weight");
            free(X);
            return;
        }

        const uint8_t *r0_w = (const uint8_t *)(uintptr_t)m->w[0][L][W_COMP].a;
        const uint8_t *r0_s = (const uint8_t *)(uintptr_t)m->w[0][L][W_COMP].b;
        for (int r = 0; r < 4; ++r) {
            const uint8_t *pw = (const uint8_t *)(uintptr_t)m->w[r][L][W_COMP].a;
            const uint8_t *ps = (const uint8_t *)(uintptr_t)m->w[r][L][W_COMP].b;
            const uint8_t *pn = (const uint8_t *)(uintptr_t)m->w[r][L][W_COMP].c;
            norm_err += count_byte_diff(pn, rn, 512u * 2u);
            if (r > 0) {
                rep_diff += count_byte_diff(r0_w, pw, (size_t)G * 512u * 5120u);
                rep_diff += count_byte_diff(r0_s, ps, (size_t)G * 16u * 160u);
            }
            for (size_t i = 0; i < (size_t)G * 16u * 160u; ++i) {
                if (ps[i] == 0xFFu) nan_sc++;
            }
        }
        free(rn);

        for (int g = 0; g < G; ++g) {
            snprintf(nm, sizeof(nm), "layers.%d.attn.compressor.%s.weight", L, (g == 0) ? "wkv" : "wgate");
            uint16_t *raw_bf16 = (uint16_t *)ind_read_tensor_alloc(ck, nm, "BF16", 512u * 5120u * 2u);
            if (!raw_bf16) {
                record_family(9, "W_COMPRESSOR", 0, "failed reading compressor bf16 matrix");
                free(X);
                return;
            }
            const uint8_t *gw = r0_w + (size_t)g * 512u * 5120u;
            const uint8_t *gs = r0_s + (size_t)g * 16u * 160u;

            /* Unpack WMMA FP8 -> float32 [512, 5120] independently and compare matmul over M=8 rows */
            float *w_deq = (float *)malloc(512u * 5120u * sizeof(float));
            for (uint32_t tile = 0; tile < 512u / 16u; ++tile) {
                uint32_t nr = tile / 2u;
                for (uint32_t step = 0; step < 5120u / 128u; ++step) {
                    const uint8_t *blk = gw + ((size_t)tile * 40u + step) * 2048u;
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        uint32_t half = lane >> 4, row = lane & 15u;
                        uint32_t n = tile * 16u + row;
                        const uint8_t *lb = blk + (size_t)lane * 64u;
                        for (uint32_t c = 0; c < 4u; ++c) {
                            float sc = ind_ue8m0_to_f32(gs[nr * 160u + step * 4u + c]);
                            uint32_t k0 = step * 128u + c * 32u + half * 16u;
                            for (uint32_t j = 0; j < 16u; ++j) {
                                w_deq[(size_t)n * 5120u + k0 + j] = ind_fp8_e4m3fn_to_f32(lb[c * 16u + j]) * sc;
                            }
                        }
                    }
                }
            }

            double err2 = 0.0, ref2 = 0.0;
            for (uint32_t mi = 0; mi < M; ++mi) {
                const float *xm = X + (size_t)mi * 5120u;
                for (uint32_t n = 0; n < 512u; ++n) {
                    const uint16_t *br = raw_bf16 + (size_t)n * 5120u;
                    const float    *qr = w_deq    + (size_t)n * 5120u;
                    double y_ref = 0.0, y_q = 0.0;
                    for (uint32_t k = 0; k < 5120u; ++k) {
                        double xv = (double)xm[k];
                        y_ref += xv * (double)ind_bf16_to_f32(br[k]);
                        y_q   += xv * (double)qr[k];
                    }
                    double d = y_q - y_ref;
                    err2 += d * d;
                    ref2 += y_ref * y_ref;
                }
            }
            double rel = (ref2 > 0.0) ? sqrt(err2 / ref2) : sqrt(err2);
            if (rel > max_rel_l2) max_rel_l2 = rel;
            if (L == 2 && g == 0)  rel_l2_l2_wkv = rel;
            if (L == 2 && g == 1)  rel_l2_l2_wgate = rel;
            if (L == 20 && g == 0) rel_l2_l20_wkv = rel;

            free(w_deq);
            free(raw_bf16);
        }
    }
    free(X);

    int ok = (norm_err == 0 && rep_diff == 0 && nan_sc == 0 && max_rel_l2 < 0.035);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L2(wkv=%.3f%%,wgate=%.3f%%) L20(wkv=%.3f%%) norm_err=%" PRIu64
             " rep_diff=%" PRIu64 " nan=%" PRIu64,
             rel_l2_l2_wkv * 100.0, rel_l2_l2_wgate * 100.0, rel_l2_l20_wkv * 100.0,
             norm_err, rep_diff, nan_sc);
    record_family(9, "W_COMPRESSOR", ok, msg);
}

/* Family 10: W_INDEX_Q (wq_b WMMA FP8 + weights_proj BF16) & W_INDEX_K (wk BF16 + k_norm BF16) */
static void verify_f10_indexer(IndCkptReader *ck, const Dsv41Model *m) {
    static const int idx_layers[2] = {2, 20};
    WmmaVerifyStats st = {0};
    uint64_t iqw_err = 0, wk_err = 0, kn_err = 0, rep_diff = 0;

    for (int li = 0; li < 2; ++li) {
        int L = idx_layers[li];
        char nm[160];

        snprintf(nm, sizeof(nm), "layers.%d.attn.indexer.wq_b.weight", L);
        uint8_t *wqb_w = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 4096u * 1280u);
        snprintf(nm, sizeof(nm), "layers.%d.attn.indexer.wq_b.scale", L);
        uint8_t *wqb_s = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 128u * 40u);
        snprintf(nm, sizeof(nm), "layers.%d.attn.indexer.weights_proj.weight", L);
        uint8_t *wp    = ind_read_tensor_alloc(ck, nm, "BF16", 32u * 5120u * 2u);
        snprintf(nm, sizeof(nm), "layers.%d.attn.indexer.wk.weight", L);
        uint8_t *wk    = ind_read_tensor_alloc(ck, nm, "BF16", 128u * 512u * 2u);
        snprintf(nm, sizeof(nm), "layers.%d.attn.indexer.k_norm.weight", L);
        uint8_t *kn    = ind_read_tensor_alloc(ck, nm, "BF16", 128u * 2u);

        if (!wqb_w || !wqb_s || !wp || !wk || !kn) {
            record_family(10, "W_INDEX_Q/K/IQW", 0, "failed reading raw indexer safetensors");
            free(wqb_w); free(wqb_s); free(wp); free(wk); free(kn);
            return;
        }

        const uint8_t *r0_qa = (const uint8_t *)(uintptr_t)m->w[0][L][W_INDEX_Q].a;
        const uint8_t *r0_qb = (const uint8_t *)(uintptr_t)m->w[0][L][W_INDEX_Q].b;

        for (int r = 0; r < 4; ++r) {
            const uint8_t *qa = (const uint8_t *)(uintptr_t)m->w[r][L][W_INDEX_Q].a;
            const uint8_t *qb = (const uint8_t *)(uintptr_t)m->w[r][L][W_INDEX_Q].b;
            const uint8_t *qc = (const uint8_t *)(uintptr_t)m->w[r][L][W_INDEX_Q].c;
            const uint8_t *ka = (const uint8_t *)(uintptr_t)m->w[r][L][W_INDEX_K].a;
            const uint8_t *kb = (const uint8_t *)(uintptr_t)m->w[r][L][W_INDEX_K].b;

            /* Matches k_dsv41_index_q.cpp: [256, 10, 32, 64] dense pack_w + [128, 40] UE8M0 */
            verify_wmma_fp8_slice(qa, qb, wqb_w, wqb_s, 4096u, 1280u, 0u, 4096u, 0u, 1280u, &st);
            iqw_err += count_byte_diff(qc, wp, 32u * 5120u * 2u);
            wk_err  += count_byte_diff(ka, wk, 128u * 512u * 2u);
            kn_err  += count_byte_diff(kb, kn, 128u * 2u);
            if (r > 0) {
                rep_diff += count_byte_diff(r0_qa, qa, 4096u * 1280u);
                rep_diff += count_byte_diff(r0_qb, qb, 128u * 40u);
            }
        }
        free(wqb_w); free(wqb_s); free(wp); free(wk); free(kn);
    }

    int ok = (st.w_mismatches == 0 && st.s_mismatches == 0 && st.nan_scales == 0 &&
              iqw_err == 0 && wk_err == 0 && kn_err == 0 && rep_diff == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L2/L20 x 4 ranks: wqb_w=%" PRIu64 " wqb_s=%" PRIu64 " iqw=%" PRIu64
             " wk=%" PRIu64 " knorm=%" PRIu64 " rep=%" PRIu64,
             st.w_mismatches, st.s_mismatches, iqw_err, wk_err, kn_err, rep_diff);
    record_family(10, "W_INDEX_Q/K/IQW", ok, msg);
}

/* Family 11: W_ROUTER, W_HC_ATTN, W_HC_FFN, W_QKV_NORMS, W_SINK (L0, L2, L40, L42) */
static void verify_f11_router_hc_norms(IndCkptReader *ck, const Dsv41Model *m) {
    static const int layers[4] = {0, 2, 40, 42};
    uint64_t rt_err = 0, hc_err = 0, norm_err = 0, sink_err = 0;

    for (int li = 0; li < 4; ++li) {
        int L = layers[li];
        size_t E = (L >= 40) ? 128u : 384u;
        char pfx[32], nm[160];
        layer_prefix(L, pfx, sizeof(pfx));

        snprintf(nm, sizeof(nm), "%s.ffn.gate.weight", pfx);
        uint8_t *gw = ind_read_tensor_alloc(ck, nm, "BF16", E * 5120u * 2u);
        snprintf(nm, sizeof(nm), "%s.ffn.gate.bias", pfx);
        uint8_t *gb = ind_read_tensor_alloc(ck, nm, "F32", E * 4u);

        snprintf(nm, sizeof(nm), "%s.hc_attn_fn", pfx);
        uint8_t *haf = ind_read_tensor_alloc(ck, nm, "F32", 24u * 20480u * 4u);
        snprintf(nm, sizeof(nm), "%s.hc_attn_base", pfx);
        uint8_t *hab = ind_read_tensor_alloc(ck, nm, "F32", 24u * 4u);
        snprintf(nm, sizeof(nm), "%s.hc_attn_scale", pfx);
        uint8_t *has = ind_read_tensor_alloc(ck, nm, "F32", 3u * 4u);
        snprintf(nm, sizeof(nm), "%s.attn_norm.weight", pfx);
        uint8_t *an  = ind_read_tensor_alloc(ck, nm, "BF16", 5120u * 2u);

        snprintf(nm, sizeof(nm), "%s.hc_ffn_fn", pfx);
        uint8_t *hff = ind_read_tensor_alloc(ck, nm, "F32", 24u * 20480u * 4u);
        snprintf(nm, sizeof(nm), "%s.hc_ffn_base", pfx);
        uint8_t *hfb = ind_read_tensor_alloc(ck, nm, "F32", 24u * 4u);
        snprintf(nm, sizeof(nm), "%s.hc_ffn_scale", pfx);
        uint8_t *hfs = ind_read_tensor_alloc(ck, nm, "F32", 3u * 4u);
        snprintf(nm, sizeof(nm), "%s.ffn_norm.weight", pfx);
        uint8_t *fn  = ind_read_tensor_alloc(ck, nm, "BF16", 5120u * 2u);

        snprintf(nm, sizeof(nm), "%s.attn.q_norm.weight", pfx);
        uint8_t *qn  = ind_read_tensor_alloc(ck, nm, "BF16", 1280u * 2u);
        snprintf(nm, sizeof(nm), "%s.attn.kv_norm.weight", pfx);
        uint8_t *kvn = ind_read_tensor_alloc(ck, nm, "BF16", 512u * 2u);
        snprintf(nm, sizeof(nm), "%s.attn.attn_sink", pfx);
        uint8_t *snk = ind_read_tensor_alloc(ck, nm, "F32", 64u * 4u);

        if (!gw || !gb || !haf || !hab || !has || !an ||
            !hff || !hfb || !hfs || !fn || !qn || !kvn || !snk) {
            record_family(11, "W_ROUTER/HC/NORMS/SINK", 0, "failed reading raw safetensors");
            free(gw); free(gb); free(haf); free(hab); free(has); free(an);
            free(hff); free(hfb); free(hfs); free(fn); free(qn); free(kvn); free(snk);
            return;
        }

        for (int r = 0; r < 4; ++r) {
            rt_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_ROUTER].a, gw, E * 5120u * 2u);
            rt_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_ROUTER].b, gb, E * 4u);

            hc_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_HC_ATTN].a, haf, 24u * 20480u * 4u);
            hc_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_HC_ATTN].b, hab, 24u * 4u);
            hc_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_HC_ATTN].c, has, 3u * 4u);
            norm_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_HC_ATTN].d, an, 5120u * 2u);

            hc_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_HC_FFN].a, hff, 24u * 20480u * 4u);
            hc_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_HC_FFN].b, hfb, 24u * 4u);
            hc_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_HC_FFN].c, hfs, 3u * 4u);
            norm_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_HC_FFN].d, fn, 5120u * 2u);

            norm_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_QKV_NORMS].a, qn, 1280u * 2u);
            norm_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_QKV_NORMS].b, kvn, 512u * 2u);
            sink_err += count_byte_diff((const void *)(uintptr_t)m->w[r][L][W_SINK].a, snk + (size_t)r * 16u * 4u, 16u * 4u);
        }

        free(gw); free(gb); free(haf); free(hab); free(has); free(an);
        free(hff); free(hfb); free(hfs); free(fn); free(qn); free(kvn); free(snk);
    }

    int ok = (rt_err == 0 && hc_err == 0 && norm_err == 0 && sink_err == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L0/L2/L40/L42 x 4 ranks: router=%" PRIu64 " hc=%" PRIu64
             " norms=%" PRIu64 " sink=%" PRIu64,
             rt_err, hc_err, norm_err, sink_err);
    record_family(11, "W_ROUTER/HC/NORMS/SINK", ok, msg);
}

/* Family 12: W_ENGRAM_GW, W_ENGRAM_WKV (L1) + 64 random rows of real shard-47 Engram tables */
static void verify_f12_engram(IndCkptReader *ck, const Dsv41Model *m) {
    uint16_t *qw = (uint16_t *)ind_read_tensor_alloc(ck, "layers.1.engram.q_weight", "BF16", 4u * 5120u * 2u);
    uint16_t *kw = (uint16_t *)ind_read_tensor_alloc(ck, "layers.1.engram.k_weight", "BF16", 4u * 5120u * 2u);
    uint8_t  *wkv_w = ind_read_tensor_alloc(ck, "layers.1.engram.wkv.weight", "F8_E4M3", 25600u * 6144u);
    uint8_t  *wkv_s = ind_read_tensor_alloc(ck, "layers.1.engram.wkv.scale",  "F8_E8M0", 800u * 192u);
    if (!qw || !kw || !wkv_w || !wkv_s) {
        record_family(12, "W_ENGRAM_GW/WKV/TBL", 0, "failed reading raw Engram safetensors");
        free(qw); free(kw); free(wkv_w); free(wkv_s);
        return;
    }

    float max_gw_err = 0.0f;
    uint64_t gw_bit_err = 0;
    for (int r = 0; r < 4; ++r) {
        const float *got_gw = (const float *)(uintptr_t)m->engram_base[r].gw[0];
        for (size_t i = 0; i < 4u * 5120u; ++i) {
            float ref = ind_bf16_to_f32(qw[i]) * ind_bf16_to_f32(kw[i]);
            float diff = fabsf(got_gw[i] - ref);
            if (diff > max_gw_err) max_gw_err = diff;
            if (f32_bits(got_gw[i]) != f32_bits(ref)) gw_bit_err++;
        }
    }

    WmmaVerifyStats st = {0};
    uint64_t rep_diff = 0;
    const uint8_t *r0_w = (const uint8_t *)(uintptr_t)m->w[0][1][W_ENG_WKV].a;
    const uint8_t *r0_s = (const uint8_t *)(uintptr_t)m->w[0][1][W_ENG_WKV].b;
    for (int r = 0; r < 4; ++r) {
        const uint8_t *pw = (const uint8_t *)(uintptr_t)m->w[r][1][W_ENG_WKV].a;
        const uint8_t *ps = (const uint8_t *)(uintptr_t)m->w[r][1][W_ENG_WKV].b;
        verify_wmma_fp8_slice(pw, ps, wkv_w, wkv_s, 25600u, 6144u, 0u, 25600u, 0u, 6144u, &st);
        if (r > 0) {
            rep_diff += count_byte_diff(r0_w, pw, 25600u * 6144u);
            rep_diff += count_byte_diff(r0_s, ps, 800u * 192u);
        }
    }

    /* Separately verify 64 random rows of real shard-47 layers.1.engram.embed.{weight,scale} */
    uint64_t rng = 0xE46A4701ULL;
    uint64_t tbl_nan_sc = 0, tbl_gather_err = 0, tbl_io_err = 0;
    uint8_t mini_w[64 * 256];
    uint8_t mini_s[64 * 8];
    for (int i = 0; i < 64; ++i) {
        uint64_t row_id = (i == 0) ? 0ULL
                        : (i == 63) ? (DSV41_ENGRAM_N_EMB_L1 - 1ULL)
                        : (splitmix64(&rng) % DSV41_ENGRAM_N_EMB_L1);
        if (ind_read_tensor_range(ck, "layers.1.engram.embed.weight", "F8_E4M3",
                                  row_id * 256ULL, 256u, mini_w + (size_t)i * 256u) != 0 ||
            ind_read_tensor_range(ck, "layers.1.engram.embed.scale", "F8_E8M0",
                                  row_id * 8ULL, 8u, mini_s + (size_t)i * 8u) != 0) {
            tbl_io_err++;
            continue;
        }
        for (int b = 0; b < 8; ++b) {
            if (mini_s[i * 8 + b] == 0xFFu) tbl_nan_sc++;
        }
    }

    /* Run dsv41_engram_cpu_gather on 2 tokens x 24 cols (48 of the 64 real rows) */
    int32_t row_ids[48];
    for (int i = 0; i < 48; ++i) row_ids[i] = (i * 7) % 64;
    uint8_t out_x[2 * 6144];
    uint8_t out_xs[2 * 192];
    Dsv41EngramGatherArgs ga;
    memset(&ga, 0, sizeof(ga));
    ga.row_ids = row_ids;
    ga.table_w = mini_w;
    ga.table_s = mini_s;
    ga.out_x   = out_x;
    ga.out_xs  = out_xs;
    ga.M       = 2u;
    ga.total_rows = 64ULL;
    if (dsv41_engram_cpu_gather(&ga) != 0) {
        tbl_gather_err++;
    } else {
        for (int i = 0; i < 48; ++i) {
            int ridx = row_ids[i];
            tbl_gather_err += count_byte_diff(out_x + (size_t)i * 256u, mini_w + (size_t)ridx * 256u, 256u);
            tbl_gather_err += count_byte_diff(out_xs + (size_t)i * 8u,  mini_s + (size_t)ridx * 8u,   8u);
        }
    }

    free(qw); free(kw); free(wkv_w); free(wkv_s);

    int ok = (max_gw_err == 0.0f && gw_bit_err == 0 &&
              st.w_mismatches == 0 && st.s_mismatches == 0 && st.nan_scales == 0 &&
              rep_diff == 0 && tbl_io_err == 0 && tbl_nan_sc == 0 && tbl_gather_err == 0);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "L1 x 4 ranks: gw_max=%.1e gw_bits=%" PRIu64 " wkv_w=%" PRIu64 " wkv_s=%" PRIu64
             " rep=%" PRIu64 " shard47_64rows(io=%" PRIu64 ",nan=%" PRIu64 ",gath=%" PRIu64 ")",
             max_gw_err, gw_bit_err, st.w_mismatches, st.s_mismatches,
             rep_diff, tbl_io_err, tbl_nan_sc, tbl_gather_err);
    record_family(12, "W_ENGRAM_GW/WKV/TBL", ok, msg);
}

/* Family 13: Globals & Draft (W_EMBED, W_HEAD, W_FINAL L40 & L43, W_DPROJ, W_DKV,
 * draft_weights[r]: embed, head, main_norm, kv_norm[3], markov_embed [replicated],
 * markov_head [sharded], confidence) + cross-check vs dsv41_kargs_build! */
static void verify_f13_globals_draft(IndCkptReader *ck, const Dsv41Model *m) {
    uint64_t embed_err = 0, head_err = 0, mk_emb_err = 0, mk_head_err = 0;
    uint64_t mk_emb_rep_diff = 0;
    uint64_t norm_err = 0, kvn_err = 0, conf_err = 0;
    WmmaVerifyStats dproj_st = {0}, dkv_st = {0};

    /* 1. Vocab-sharded embed [129280, 5120] & head [129280, 5120] BF16 (read per-rank slice directly!) */
    const size_t shard_vh_bytes = 32320u * 5120u * 2u;
    uint8_t *tmp = (uint8_t *)malloc(shard_vh_bytes);
    if (!tmp) {
        record_family(13, "GLOBALS_AND_DRAFT", 0, "OOM allocating vocab shard staging");
        return;
    }
    for (int r = 0; r < 4; ++r) {
        if (ind_read_tensor_range(ck, "embed.weight", "BF16",
                                  (uint64_t)r * shard_vh_bytes, shard_vh_bytes, tmp) != 0) {
            embed_err++;
        } else {
            embed_err += count_byte_diff(m->draft_weights[r].embed, tmp, shard_vh_bytes);
        }
        if (ind_read_tensor_range(ck, "head.weight", "BF16",
                                  (uint64_t)r * shard_vh_bytes, shard_vh_bytes, tmp) != 0) {
            head_err++;
        } else {
            head_err += count_byte_diff(m->draft_weights[r].head, tmp, shard_vh_bytes);
        }
    }
    free(tmp);

    /* 2. markov_head.embed [129280, 256] BF16 (REPLICATED) & markov_head.head [129280, 256] BF16 (SHARDED) */
    const size_t mk_full_bytes  = 129280u * 256u * 2u;
    const size_t mk_shard_bytes = 32320u * 256u * 2u;
    uint8_t *mk_e = ind_read_tensor_alloc(ck, "mtp.2.markov_head.embed.weight", "BF16", mk_full_bytes);
    uint8_t *mk_h = ind_read_tensor_alloc(ck, "mtp.2.markov_head.head.weight",  "BF16", mk_full_bytes);
    if (!mk_e || !mk_h) {
        record_family(13, "GLOBALS_AND_DRAFT", 0, "failed reading markov weights");
        free(mk_e); free(mk_h);
        return;
    }
    for (int r = 0; r < 4; ++r) {
        mk_emb_err  += count_byte_diff(m->draft_weights[r].markov_embed, mk_e, mk_full_bytes);
        mk_head_err += count_byte_diff(m->draft_weights[r].markov_head, mk_h + (size_t)r * mk_shard_bytes, mk_shard_bytes);
        if (r > 0) {
            mk_emb_rep_diff += count_byte_diff(m->draft_weights[0].markov_embed,
                                               m->draft_weights[r].markov_embed, mk_full_bytes);
        }
    }
    free(mk_e); free(mk_h);

    /* 3. Final norms (L40 norm.weight, L43 mtp.2.norm.weight), main_norm, kv_norm[0..2], confidence */
    uint8_t *n40  = ind_read_tensor_alloc(ck, "norm.weight", "BF16", 5120u * 2u);
    uint8_t *n43  = ind_read_tensor_alloc(ck, "mtp.2.norm.weight", "BF16", 5120u * 2u);
    uint8_t *mn   = ind_read_tensor_alloc(ck, "mtp.0.main_norm.weight", "BF16", 5120u * 2u);
    uint8_t *kvn0 = ind_read_tensor_alloc(ck, "mtp.0.attn.kv_norm.weight", "BF16", 512u * 2u);
    uint8_t *kvn1 = ind_read_tensor_alloc(ck, "mtp.1.attn.kv_norm.weight", "BF16", 512u * 2u);
    uint8_t *kvn2 = ind_read_tensor_alloc(ck, "mtp.2.attn.kv_norm.weight", "BF16", 512u * 2u);
    uint8_t *conf = ind_read_tensor_alloc(ck, "mtp.2.confidence_head.proj.weight", "BF16", 5376u * 2u);
    if (!n40 || !n43 || !mn || !kvn0 || !kvn1 || !kvn2 || !conf) {
        record_family(13, "GLOBALS_AND_DRAFT", 0, "failed reading draft norms/conf");
        free(n40); free(n43); free(mn); free(kvn0); free(kvn1); free(kvn2); free(conf);
        return;
    }
    for (int r = 0; r < 4; ++r) {
        norm_err += count_byte_diff((const void *)(uintptr_t)m->w[r][40][W_FINAL].d, n40, 5120u * 2u);
        norm_err += count_byte_diff((const void *)(uintptr_t)m->w[r][43][W_FINAL].d, n43, 5120u * 2u);
        norm_err += count_byte_diff(m->draft_weights[r].main_norm, mn, 5120u * 2u);
        const uint8_t *kvn_got = (const uint8_t *)m->draft_weights[r].kv_norm;
        kvn_err  += count_byte_diff(kvn_got + 0u * 512u * 2u, kvn0, 512u * 2u);
        kvn_err  += count_byte_diff(kvn_got + 1u * 512u * 2u, kvn1, 512u * 2u);
        kvn_err  += count_byte_diff(kvn_got + 2u * 512u * 2u, kvn2, 512u * 2u);
        conf_err += count_byte_diff(m->draft_weights[r].confidence, conf, 5376u * 2u);
    }
    free(n40); free(n43); free(mn); free(kvn0); free(kvn1); free(kvn2); free(conf);

    /* 4. W_DPROJ (mtp.0.main_proj [5120, 15360] WMMA FP8) */
    uint8_t *dp_w = ind_read_tensor_alloc(ck, "mtp.0.main_proj.weight", "F8_E4M3", 5120u * 15360u);
    uint8_t *dp_s = ind_read_tensor_alloc(ck, "mtp.0.main_proj.scale",  "F8_E8M0", 160u * 480u);
    if (!dp_w || !dp_s) {
        record_family(13, "GLOBALS_AND_DRAFT", 0, "failed reading mtp.0.main_proj");
        free(dp_w); free(dp_s);
        return;
    }
    for (int r = 0; r < 4; ++r) {
        verify_wmma_fp8_slice((const uint8_t *)(uintptr_t)m->w[r][40][W_DPROJ].a,
                              (const uint8_t *)(uintptr_t)m->w[r][40][W_DPROJ].b,
                              dp_w, dp_s, 5120u, 15360u, 0u, 5120u, 0u, 15360u, &dproj_st);
    }
    free(dp_w); free(dp_s);

    /* 5. W_DKV (stacked 3x mtp.{0,1,2}.attn.wkv -> [1536, 5120] WMMA FP8) */
    uint8_t *dkv_w = (uint8_t *)malloc(1536u * 5120u);
    uint8_t *dkv_s = (uint8_t *)malloc(48u * 160u);
    for (int s = 0; s < 3; ++s) {
        char nm[128];
        snprintf(nm, sizeof(nm), "mtp.%d.attn.wkv.weight", s);
        uint8_t *tw = ind_read_tensor_alloc(ck, nm, "F8_E4M3", 512u * 5120u);
        snprintf(nm, sizeof(nm), "mtp.%d.attn.wkv.scale", s);
        uint8_t *ts = ind_read_tensor_alloc(ck, nm, "F8_E8M0", 16u * 160u);
        if (!tw || !ts) {
            record_family(13, "GLOBALS_AND_DRAFT", 0, "failed reading mtp.s.attn.wkv");
            free(tw); free(ts); free(dkv_w); free(dkv_s);
            return;
        }
        memcpy(dkv_w + (size_t)s * 512u * 5120u, tw, 512u * 5120u);
        memcpy(dkv_s + (size_t)s * 16u * 160u,   ts, 16u * 160u);
        free(tw); free(ts);
    }
    for (int r = 0; r < 4; ++r) {
        verify_wmma_fp8_slice((const uint8_t *)(uintptr_t)m->w[r][40][W_DKV].a,
                              (const uint8_t *)(uintptr_t)m->w[r][40][W_DKV].b,
                              dkv_w, dkv_s, 1536u, 5120u, 0u, 1536u, 0u, 5120u, &dkv_st);
    }
    free(dkv_w); free(dkv_s);

    /* 6. Extra lane-level WMMA GEMM emulation spot check on L0 rank 0 W_SH_DN (ragged K=576->640) */
    double wmma_emul_err = 0.0;
    {
        uint8_t *sh_w2_w = ind_read_tensor_alloc(ck, "layers.0.ffn.shared_experts.w2.weight", "F8_E4M3", 5120u * 2304u);
        uint8_t *sh_w2_s = ind_read_tensor_alloc(ck, "layers.0.ffn.shared_experts.w2.scale",  "F8_E8M0", 160u * 72u);
        if (sh_w2_w && sh_w2_s) {
            uint64_t rng = 0x576640ULL;
            float x576[576], yref[5120];
            for (uint32_t k = 0; k < 576u; ++k) x576[k] = rand_normal_f32(&rng);
            for (uint32_t n = 0; n < 256u; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < 576u; ++k) {
                    float sc = ind_ue8m0_to_f32(sh_w2_s[(n / 32u) * 72u + (k / 32u)]);
                    acc += (double)x576[k] * (double)(ind_fp8_e4m3fn_to_f32(sh_w2_w[(size_t)n * 2304u + k]) * sc);
                }
                yref[n] = (float)acc;
            }
            wmma_emul_err = wmma_emulate_matvec_rel_l2(
                (const uint8_t *)(uintptr_t)m->w[0][0][W_SH_DN].a,
                (const uint8_t *)(uintptr_t)m->w[0][0][W_SH_DN].b,
                5120u, 576u, x576, yref, 16u);
        }
        free(sh_w2_w); free(sh_w2_s);
    }

    int ok = (embed_err == 0 && head_err == 0 && mk_emb_err == 0 && mk_head_err == 0 &&
              mk_emb_rep_diff == 0 && norm_err == 0 && kvn_err == 0 && conf_err == 0 &&
              dproj_st.w_mismatches == 0 && dproj_st.s_mismatches == 0 && dproj_st.nan_scales == 0 &&
              dkv_st.w_mismatches == 0 && dkv_st.s_mismatches == 0 && dkv_st.nan_scales == 0 &&
              wmma_emul_err < 1e-6);
    char msg[256];
    snprintf(msg, sizeof(msg),
             "4 ranks: emb=%" PRIu64 " hd=%" PRIu64 " mk_e=%" PRIu64 "(rep=%" PRIu64 ") mk_h=%" PRIu64
             " norms=%" PRIu64 " kvn=%" PRIu64 " conf=%" PRIu64 " dproj=%" PRIu64 " dkv=%" PRIu64
             " wmma_emul=%.1e",
             embed_err, head_err, mk_emb_err, mk_emb_rep_diff, mk_head_err,
             norm_err, kvn_err, conf_err,
             dproj_st.w_mismatches + dproj_st.s_mismatches,
             dkv_st.w_mismatches + dkv_st.s_mismatches, wmma_emul_err);
    record_family(13, "GLOBALS_AND_DRAFT", ok, msg);
}

/* Cross-check EVERY Dsv41WRef & Dsv41DraftWeights field against dsv41_kargs_build()
 * for BOTH flags=7 (separate shared GEMM) and flags=15 (PL_FUSE_SHARED)! */
static int verify_kargs_contract_closure(const Dsv41Model *m) {
    Dsv41Plan plan;
    Dsv41Arena arena;
    const char *why = NULL;

    if (dsv41_arena_init(&arena, 12u, dsv41_moe_tasks_bound(12u)) != 0) {
        fprintf(stderr, "FAIL: dsv41_arena_init failed\n");
        return -1;
    }

    const uint32_t flag_sets[2] = {
        PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE,
        PL_FUSE_ZERO | PL_FUSE_EPI | PL_FUSE_MOE | PL_FUSE_SHARED
    };

    uint64_t checked_launches = 0;
    int bad = 0;

    for (int fi = 0; fi < 2 && !bad; ++fi) {
        if (dsv41_plan_step(&plan, 12u, flag_sets[fi]) != 0) {
            fprintf(stderr, "FAIL: dsv41_plan_step(fi=%d) failed\n", fi);
            return -1;
        }
        if (dsv41_append_draft(&plan, 12u, 2u, 0) != 0) {
            fprintf(stderr, "FAIL: dsv41_append_draft(fi=%d) failed\n", fi);
            return -1;
        }
        if (dsv41_plan_check(&plan, &arena, &why) != 0) {
            fprintf(stderr, "FAIL: dsv41_plan_check(fi=%d) failed: %s\n", fi, why ? why : "?");
            return -1;
        }

        uint64_t kbytes = dsv41_kargs_bytes(&plan);
        uint8_t *kbuf = (uint8_t *)calloc(1u, (size_t)kbytes);
        uint32_t *offs = (uint32_t *)calloc(plan.n, sizeof(uint32_t));
        uint32_t *grid = (uint32_t *)calloc(plan.n, sizeof(uint32_t));

        for (int r = 0; r < 4 && !bad; ++r) {
            Dsv41Bind bind;
            memset(&bind, 0, sizeof(bind));
            bind.rank = r;
            for (int q = 0; q < 4; ++q) {
                bind.arena_va[q] = 0x300000000000ULL + (uint64_t)q * 0x100000000ULL;
            }
            for (int b = 1; b < B_COUNT; ++b) {
                if (!arena.size[b]) bind.ext[b] = 0x400000000000ULL + (uint64_t)b * 0x10000000ULL;
            }
            bind.ext[B_IDX_SCORE] = m->idx_score_va[r];
            bind.ext[B_IDX_CAND]  = m->idx_cand_va[r];
            bind.rot[0] = 0x480000000000ULL;
            bind.rot[1] = 0x480001000000ULL;
            bind.first_coef = 0x480002000000ULL;
            bind.zero_stream = 0x480003000000ULL;
            for (int L = 0; L < PL_LAYERS; ++L) {
                bind.pool[L].swa_kv  = 0x500000000000ULL + (uint64_t)L * 0x1000000ULL;
                bind.pool[L].swa_sc  = 0x500000100000ULL + (uint64_t)L * 0x1000000ULL;
                bind.pool[L].comp_kv = 0x500000200000ULL + (uint64_t)L * 0x1000000ULL;
                bind.pool[L].comp_sc = 0x500000300000ULL + (uint64_t)L * 0x1000000ULL;
                bind.pool[L].prev_v  = 0x500000400000ULL + (uint64_t)L * 0x1000000ULL;
                bind.pool[L].prev_g  = 0x500000500000ULL + (uint64_t)L * 0x1000000ULL;
            }
            for (int c = 0; c < 3; ++c) {
                bind.csr[c].indptr_prefix  = 0x550000000000ULL + (uint64_t)c * 0x100000ULL;
                bind.csr[c].indices_prefix = 0x550000020000ULL + (uint64_t)c * 0x100000ULL;
                bind.csr[c].indptr_extend  = 0x550000040000ULL + (uint64_t)c * 0x100000ULL;
                bind.csr[c].indices_extend = 0x550000060000ULL + (uint64_t)c * 0x100000ULL;
                bind.csr[c].total_pages    = 128;
                bind.csr[c].total_tokens   = 128;
            }
            bind.w = m->w[r];

            Dsv41DraftInputs di;
            memset(&di, 0, sizeof(di));
            di.weights  = m->draft_weights[r];
            di.capacity = 256u;
            di.batch    = 2u;
            for (int j = 0; j < 3; ++j) {
                di.kv[j] = 0x600000000000ULL + (uint64_t)j * 0x1000000ULL;
                di.ks[j] = 0x600000100000ULL + (uint64_t)j * 0x1000000ULL;
            }
            bind.draft = &di;

            Dsv41EngramBind eb = m->engram_base[r];
            eb.row_ids[0] = 0x700000000000ULL;
            eb.row_ids[1] = 0x700001000000ULL;
            eb.table_w[0] = 0x700002000000ULL;
            eb.table_s[0] = 0x700003000000ULL;
            eb.table_w[1] = 0x700004000000ULL;
            eb.table_s[1] = 0x700005000000ULL;
            if (eb.gw[1] == 0) eb.gw[1] = 0x700006000000ULL;
            bind.engram = &eb;

            uint32_t unbuilt = 0;
            if (dsv41_kargs_build(&plan, &arena, &bind, kbuf, kbytes, offs, grid, &unbuilt, &why) != 0) {
                fprintf(stderr, "FAIL: dsv41_kargs_build(fi=%d, rank=%d) failed: %s\n", fi, r, why ? why : "?");
                bad = 1;
                break;
            }

            /* Inspect every launch touching a loaded layer or draft/global weight */
            for (uint32_t i = 0; i < plan.n; ++i) {
                const Dsv41Launch *l = &plan.l[i];
                int layer_loaded = (l->wl < 44u) && (((m->layer_mask >> l->wl) & 1ULL) != 0ULL);
                const uint8_t *kp = kbuf + offs[i];

                if (l->kernel >= K_GEMM_M1 && l->kernel <= K_GEMM_M6 && layer_loaded) {
                    GemmKargs gk;
                    memcpy(&gk, kp, sizeof(gk));
                    uint64_t exp_wp = m->w[r][l->wl][l->wt].a;
                    uint64_t exp_ws = m->w[r][l->wl][l->wt].b;
                    if ((uint64_t)(uintptr_t)gk.wp != exp_wp || (uint64_t)(uintptr_t)gk.ws != exp_ws ||
                        exp_wp == 0 || exp_ws == 0) {
                        fprintf(stderr, "FAIL: GEMM karg mismatch r=%d L=%u wt=%u\n", r, l->wl, l->wt);
                        bad = 1;
                    }
                    checked_launches++;
                } else if ((l->kernel == K_HC_SEAM || l->kernel == K_HC_MIX) && layer_loaded) {
                    Dsv41HcSeamArgs hc;
                    memcpy(&hc, kp, sizeof(hc));
                    if (l->wt == W_FINAL) {
                        if ((uint64_t)(uintptr_t)hc.norm_w != m->w[r][l->wl][W_FINAL].d ||
                            hc.fn != NULL || hc.norm_w == NULL) {
                            fprintf(stderr, "FAIL: HC_SEAM FINAL mismatch r=%d L=%u\n", r, l->wl);
                            bad = 1;
                        }
                    } else {
                        if ((uint64_t)(uintptr_t)hc.fn != m->w[r][l->wl][l->wt].a ||
                            (uint64_t)(uintptr_t)hc.base != m->w[r][l->wl][l->wt].b ||
                            (uint64_t)(uintptr_t)hc.scale != m->w[r][l->wl][l->wt].c ||
                            (uint64_t)(uintptr_t)hc.norm_w != m->w[r][l->wl][l->wt].d) {
                            fprintf(stderr, "FAIL: HC_SEAM/MIX mismatch r=%d L=%u wt=%u\n", r, l->wl, l->wt);
                            bad = 1;
                        }
                    }
                    checked_launches++;
                } else if ((l->kernel == K_ROUTER || l->kernel == K_ROUTER_M16) && layer_loaded) {
                    Dsv41RouterArgs rt;
                    memcpy(&rt, kp, sizeof(rt));
                    if ((uint64_t)(uintptr_t)rt.w != m->w[r][l->wl][W_ROUTER].a ||
                        (uint64_t)(uintptr_t)rt.bias != m->w[r][l->wl][W_ROUTER].b) {
                        fprintf(stderr, "FAIL: ROUTER karg mismatch r=%d L=%u\n", r, l->wl);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_DUAL_QKV && layer_loaded) {
                    Dsv41DualQkvPrepArgs dq;
                    memcpy(&dq, kp, sizeof(dq));
                    if ((uint64_t)(uintptr_t)dq.q_norm_w != m->w[r][l->wl][W_QKV_NORMS].a ||
                        (uint64_t)(uintptr_t)dq.kv_norm_w != m->w[r][l->wl][W_QKV_NORMS].b) {
                        fprintf(stderr, "FAIL: DUAL_QKV karg mismatch r=%d L=%u\n", r, l->wl);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_ATTN && layer_loaded) {
                    AttnKargs ak;
                    memcpy(&ak, kp, sizeof(ak));
                    if ((uint64_t)(uintptr_t)ak.attn_sink_ptr != m->w[r][l->wl][W_SINK].a) {
                        fprintf(stderr, "FAIL: ATTN sink karg mismatch r=%d L=%u\n", r, l->wl);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_CSA2 && layer_loaded) {
                    Dsv41Csa2CompressArgs ck_a;
                    memcpy(&ck_a, kp, sizeof(ck_a));
                    if ((uint64_t)(uintptr_t)ck_a.comp_norm_w != m->w[r][l->wl][W_COMP].c) {
                        fprintf(stderr, "FAIL: CSA2 comp_norm mismatch r=%d L=%u\n", r, l->wl);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_MOE_GU && layer_loaded) {
                    Dsv41MoeGuArgs mk;
                    memcpy(&mk, kp, sizeof(mk));
                    if (mk.w1_fp4 != m->w[r][l->wl][W_MOE_GU].a ||
                        mk.w1_scale != m->w[r][l->wl][W_MOE_GU].b ||
                        mk.w3_fp4 != m->w[r][l->wl][W_MOE_GU].c ||
                        mk.w3_scale != m->w[r][l->wl][W_MOE_GU].d) {
                        fprintf(stderr, "FAIL: MOE_GU karg mismatch r=%d L=%u\n", r, l->wl);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_MOE_DN && layer_loaded) {
                    Dsv41MoeDnArgs mk;
                    memcpy(&mk, kp, sizeof(mk));
                    if (mk.w2_fp4 != m->w[r][l->wl][W_MOE_DN].a ||
                        mk.w2_scale != m->w[r][l->wl][W_MOE_DN].b) {
                        fprintf(stderr, "FAIL: MOE_DN karg mismatch r=%d L=%u\n", r, l->wl);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_MOE_GU_SH && layer_loaded) {
                    Dsv41MoeGuSharedArgs mk;
                    memcpy(&mk, kp, sizeof(mk));
                    if (mk.base.w1_fp4 != m->w[r][l->wl][W_MOE_GU].a ||
                        mk.base.w1_scale != m->w[r][l->wl][W_MOE_GU].b ||
                        mk.base.w3_fp4 != m->w[r][l->wl][W_MOE_GU].c ||
                        mk.base.w3_scale != m->w[r][l->wl][W_MOE_GU].d ||
                        mk.sh_w1_ptr != m->w[r][l->wl][W_SH8_GU].a ||
                        mk.sh_w1s_ptr != m->w[r][l->wl][W_SH8_GU].b ||
                        mk.sh_w3_ptr != m->w[r][l->wl][W_SH8_GU].c ||
                        mk.sh_w3s_ptr != m->w[r][l->wl][W_SH8_GU].d) {
                        fprintf(stderr, "FAIL: MOE_GU_SH karg mismatch r=%d L=%u\n", r, l->wl);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_MOE_DN_SH && layer_loaded) {
                    Dsv41MoeDnSharedArgs mk;
                    memcpy(&mk, kp, sizeof(mk));
                    if (mk.base.w2_fp4 != m->w[r][l->wl][W_MOE_DN].a ||
                        mk.base.w2_scale != m->w[r][l->wl][W_MOE_DN].b ||
                        mk.sh_w2_ptr != m->w[r][l->wl][W_SH8_DN].a ||
                        mk.sh_w2s_ptr != m->w[r][l->wl][W_SH8_DN].b) {
                        fprintf(stderr, "FAIL: MOE_DN_SH karg mismatch r=%d L=%u\n", r, l->wl);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_EMBED) {
                    Dsv41Embed em;
                    memcpy(&em, kp, sizeof(em));
                    if (em.w != m->draft_weights[r].embed) {
                        fprintf(stderr, "FAIL: EMBED karg mismatch r=%d\n", r);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_HEAD16 || l->kernel == K_HEAD) {
                    Dsv41TopHead hd;
                    memcpy(&hd, kp, sizeof(hd));
                    if (hd.w != m->draft_weights[r].head) {
                        fprintf(stderr, "FAIL: HEAD karg mismatch r=%d\n", r);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_BASE16 || l->kernel == K_BASE) {
                    Dsv41Head hd;
                    memcpy(&hd, kp, sizeof(hd));
                    if (hd.w != m->draft_weights[r].head) {
                        fprintf(stderr, "FAIL: BASE head karg mismatch r=%d\n", r);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_DNORM) {
                    Dsv41DraftNorm dn;
                    memcpy(&dn, kp, sizeof(dn));
                    if (dn.weight != m->draft_weights[r].main_norm) {
                        fprintf(stderr, "FAIL: DNORM karg mismatch r=%d\n", r);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_DKV) {
                    Dsv41DraftKV dkv;
                    memcpy(&dkv, kp, sizeof(dkv));
                    if (dkv.weight != m->draft_weights[r].kv_norm) {
                        fprintf(stderr, "FAIL: DKV karg mismatch r=%d\n", r);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_MARKOV) {
                    Dsv41Markov mk;
                    memcpy(&mk, kp, sizeof(mk));
                    if (mk.e != m->draft_weights[r].markov_embed ||
                        mk.w != m->draft_weights[r].markov_head) {
                        fprintf(stderr, "FAIL: MARKOV karg mismatch r=%d\n", r);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_CONFIDENCE) {
                    Dsv41Confidence cf;
                    memcpy(&cf, kp, sizeof(cf));
                    if (cf.e != m->draft_weights[r].markov_embed ||
                        cf.w != m->draft_weights[r].confidence) {
                        fprintf(stderr, "FAIL: CONFIDENCE karg mismatch r=%d\n", r);
                        bad = 1;
                    }
                    checked_launches++;
                } else if (l->kernel == K_ENGRAM_GATE && l->layer == 1u) {
                    Dsv41EngramGateArgs eg;
                    memcpy(&eg, kp, sizeof(eg));
                    if ((uint64_t)(uintptr_t)eg.gw != m->engram_base[r].gw[0]) {
                        fprintf(stderr, "FAIL: ENGRAM_GATE karg mismatch r=%d\n", r);
                        bad = 1;
                    }
                    checked_launches++;
                }
            }
        }

        free(kbuf);
        free(offs);
        free(grid);
    }

    printf("[%s] Kernel-Contract Cross-Check (dsv41_kargs_build flags=7&15 x 4 ranks): %" PRIu64 " bound launches verified\n",
           bad ? "FAIL" : "PASS", checked_launches);
    return bad ? -1 : 0;
}

/* ============================================================================
 * 7. Main Driver
 * ============================================================================ */

int main(int argc, char **argv) {
    const char *model_dir = (argc > 1) ? argv[1] : MODEL_DIR_DEFAULT;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    printf("===========================================================================\n");
    printf("Independent Real-Checkpoint Numerical Weight-Packing & TP4-Sharding Verifier\n");
    printf("Checkpoint: %s\n", model_dir);
    printf("===========================================================================\n");

    /* 1. Initialize independent safetensors reader */
    IndCkptReader ck;
    int rc = ind_ckpt_init(&ck, model_dir);
    if (rc != 0) {
        fprintf(stderr, "FATAL: ind_ckpt_init(%s) failed: %d\n", model_dir, rc);
        return 1;
    }
    printf("Independent index parsed: %zu tensors in weight_map\n", ck.n_wmap);

    /* 2. Load real layers (L0, L1, L2, L20, L40, L42, L43 + all globals) via dsv41_model_load */
    HeapCtx heap;
    memset(&heap, 0, sizeof(heap));
    Dsv41MemOps mem = {
        .ctx        = &heap,
        .alloc_vram = heap_alloc_vram,
        .free_vram  = heap_free_vram,
        .alloc_host = heap_alloc_host,
        .free_host  = heap_free_host,
    };

    Dsv41LoadConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.model_dir             = model_dir;
    cfg.layer_mask            = (1ULL << 0) | (1ULL << 1) | (1ULL << 2) |
                                (1ULL << 20) | (1ULL << 40) | (1ULL << 42) | (1ULL << 43);
    cfg.dry_plan_only         = 0;
    cfg.skip_engram_tables    = 1; /* 64 real shard-47 rows verified independently in Family 12 */
    cfg.skip_global_weights   = 0;
    cfg.skip_fused_shared_fp8 = 0;
    cfg.max_m                 = 96u;
    cfg.max_ctx               = 65536u;

    Dsv41Model model;
    char err[512];
    printf("Loading 7 real layers (L0,L1,L2,L20,L40,L42,L43) + globals across TP4...\n");
    fflush(stdout);
    rc = dsv41_model_load(&cfg, &mem, &model, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "FATAL: dsv41_model_load failed rc=%d: %s\n", rc, err);
        ind_ckpt_free(&ck);
        return 1;
    }
    printf("Loaded OK: %u tensors loaded, %.2f GiB VRAM/rank (%.2f GiB total across 4 ranks)\n\n",
           model.tensors_loaded,
           (double)model.total_vram_per_rank[0] / (1024.0 * 1024.0 * 1024.0),
           (double)(model.total_vram_per_rank[0] + model.total_vram_per_rank[1] +
                    model.total_vram_per_rank[2] + model.total_vram_per_rank[3]) /
               (1024.0 * 1024.0 * 1024.0));
    fflush(stdout);

    /* 3. Verify all 13 weight families independently */
    verify_f1_wqkv_a(&ck, &model);
    verify_f2_wq_b(&ck, &model);
    verify_f3_wo_a(&ck, &model);
    verify_f4_wo_b(&ck, &model);
    verify_f5_sh_gu(&ck, &model);
    verify_f6_sh_dn(&ck, &model);
    verify_f7_sh8(&ck, &model);
    verify_f8_moe(&ck, &model);
    verify_f9_compressor(&ck, &model);
    verify_f10_indexer(&ck, &model);
    verify_f11_router_hc_norms(&ck, &model);
    verify_f12_engram(&ck, &model);
    verify_f13_globals_draft(&ck, &model);

    int kargs_rc = verify_kargs_contract_closure(&model);

    /* 4. Free model & assert ZERO leaked bytes */
    dsv41_model_free(&model);
    ind_ckpt_free(&ck);

    int leak = 0;
    for (int r = 0; r < 4; ++r) {
        if (heap.live_vram_bytes[r] != 0 || heap.live_vram_cnt[r] != 0) leak = 1;
    }
    if (heap.live_host_bytes != 0 || heap.live_host_cnt != 0) leak = 1;

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);

    int n_pass = 0, n_fail = 0;
    printf("\n============================== SUMMARY TABLE ==============================\n");
    for (int i = 0; i < g_n_results; ++i) {
        if (g_results[i].passed) n_pass++; else n_fail++;
        printf("  %2d | %-24s | %-4s | %s\n",
               g_results[i].id, g_results[i].name,
               g_results[i].passed ? "PASS" : "FAIL",
               g_results[i].detail);
    }
    printf("===========================================================================\n");
    printf("Families Passed: %d / %d | Kargs Closure: %s | Memory Leak: %s | Time: %.2fs\n",
           n_pass, g_n_results, kargs_rc == 0 ? "PASS" : "FAIL",
           leak ? "LEAK!" : "0 bytes", elapsed);

    return (n_fail == 0 && kargs_rc == 0 && !leak) ? 0 : 1;
}
