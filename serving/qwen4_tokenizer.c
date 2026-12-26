// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/qwen4_tokenizer.c - GGUF vocabulary + Qwen4 byte-level BPE encoder. See qwen4_tokenizer.h.
 */
#define _DEFAULT_SOURCE
#include "qwen4_tokenizer.h"

#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "qwen4_ucls.h"

#define UC_L 1
#define UC_M 2
#define UC_N 4
#define UC_W 8
#define UC_IN 0x80
#define UC_LM (UC_L | UC_M)
#define UC_WLMN (UC_W | UC_L | UC_M | UC_N)
#define CP_OOR 0xFFFFFFFFu

enum { TT_NORMAL = 1, TT_UNKNOWN = 2, TT_CONTROL = 3, TT_USER_DEFINED = 4, TT_UNUSED = 5, TT_BYTE = 6 };

typedef struct {
    uint64_t key; /* left << 32 | right */
    uint32_t rank;
    int32_t merged;
} MergeSlot;

struct PlasmVocab {
    char path[4096];
    void *map;
    size_t map_len;
    uint32_t n;
    const char **tok; /* stored token text (GPT-2 encoded for byte-level tokens), into the mapping */
    uint32_t *tok_len;
    int32_t *ttype;
    uint32_t *ht; /* id + 1 */
    uint32_t ht_mask;
    MergeSlot *mt;
    uint64_t mt_mask;
    uint8_t *pieces; /* decoded output bytes */
    uint32_t *piece_off;
    int32_t byte_ids[256];
    uint16_t b2u[256];   /* byte -> GPT-2 codepoint */
    int16_t u2b[512];    /* GPT-2 codepoint -> byte, -1 */
    int32_t *special;    /* special cache: CONTROL / USER_DEFINED / UNKNOWN ids, longest text first */
    uint32_t nspecial;
    int32_t eos;
    int eos_bad;  /* tokenizer.ggml.eos_token_id present but not a 32-bit integer in [0, 2^31) */
    int eos_seen; /* tokenizer.ggml.eos_token_id key count: a second one is ambiguous, never "the last wins" */
    int32_t ctl[PLASM_CTL_N];
    size_t max_cover;
    uint64_t nmerge;
    uint64_t nmerge_used; /* merges whose parts and result are tokens */
    const char *model, *pre, *tpl; /* tokenizer.ggml.model / .pre / tokenizer.chat_template, into the mapping */
    uint64_t model_len, pre_len, tpl_len;
};

const int32_t plasm_qwen4_ctl_ids[PLASM_CTL_N] = {248045, 248046, 248068, 248069, 248058, 248059};

void plasm_ids_push(PlasmIds *ids, int32_t id) {
    if (ids->n == ids->cap) {
        size_t c = ids->cap ? ids->cap * 2 : 256;
        int32_t *nv = realloc(ids->v, c * sizeof(int32_t));
        if (!nv)
            abort();
        ids->v = nv;
        ids->cap = c;
    }
    ids->v[ids->n++] = id;
}

void plasm_ids_free(PlasmIds *ids) {
    free(ids->v);
    ids->v = NULL;
    ids->n = ids->cap = 0;
}

static uint64_t fnv(const void *s, size_t n, uint64_t h) {
    const unsigned char *p = s;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}
#define FNV0 0xCBF29CE484222325ULL

static int32_t lookup2(const PlasmVocab *v, const char *a, size_t an, const char *b, size_t bn) {
    uint64_t h = fnv(b, bn, fnv(a, an, FNV0));
    for (uint32_t i = (uint32_t)h & v->ht_mask;; i = (i + 1) & v->ht_mask) {
        uint32_t e = v->ht[i];
        if (!e)
            return -1;
        uint32_t id = e - 1;
        if (v->tok_len[id] == an + bn && memcmp(v->tok[id], a, an) == 0 && memcmp(v->tok[id] + an, b, bn) == 0)
            return (int32_t)id;
    }
}

int32_t plasm_vocab_lookup(const PlasmVocab *v, const char *s, size_t n) { return lookup2(v, s, n, "", 0); }

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33;
    return x;
}

static const MergeSlot *merge_find(const PlasmVocab *v, int32_t a, int32_t b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    for (uint64_t i = mix64(key) & v->mt_mask;; i = (i + 1) & v->mt_mask) {
        const MergeSlot *s = &v->mt[i];
        if (s->merged < 0)
            return NULL;
        if (s->key == key)
            return s;
    }
}

/* ---------------------------------------------------------------- GGUF reader */

typedef struct {
    const unsigned char *p;
    size_t n, i;
    int bad;
} Rd;

static int rd_need(Rd *r, size_t k) {
    if (r->bad || r->n - r->i < k) {
        r->bad = 1;
        return 0;
    }
    return 1;
}
static uint32_t rd_u32(Rd *r) {
    uint32_t v = 0;
    if (rd_need(r, 4))
        memcpy(&v, r->p + r->i, 4), r->i += 4;
    return v;
}
static uint64_t rd_u64(Rd *r) {
    uint64_t v = 0;
    if (rd_need(r, 8))
        memcpy(&v, r->p + r->i, 8), r->i += 8;
    return v;
}
static const char *rd_str(Rd *r, uint64_t *len) {
    *len = rd_u64(r);
    if (!rd_need(r, *len))
        return NULL;
    const char *s = (const char *)r->p + r->i;
    r->i += *len;
    return s;
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

static void rd_skip_value(Rd *r, uint32_t t, int depth) {
    if (depth > 4) {
        r->bad = 1;
        return;
    }
    size_t sz = gguf_scalar_size(t);
    if (sz) {
        if (rd_need(r, sz))
            r->i += sz;
        return;
    }
    if (t == 8) {
        uint64_t l;
        rd_str(r, &l);
        return;
    }
    if (t == 9) {
        uint32_t et = rd_u32(r);
        uint64_t cnt = rd_u64(r);
        size_t es = gguf_scalar_size(et);
        if (es) {
            if (cnt > (r->n - r->i) / es) {
                r->bad = 1;
                return;
            }
            r->i += cnt * es;
            return;
        }
        for (uint64_t k = 0; k < cnt && !r->bad; k++)
            rd_skip_value(r, et, depth + 1);
        return;
    }
    r->bad = 1;
}

static int find_gguf(const char *dir, char *out, size_t outn, int depth) {
    DIR *d = opendir(dir);
    if (!d)
        return 0;
    struct dirent *e;
    char first[8192] = "", shard1[8192] = "";
    int count = 0;
    char sub[64][256];
    int nsub = 0;
    while ((e = readdir(d))) {
        const char *nm = e->d_name;
        if (nm[0] == '.')
            continue;
        size_t l = strlen(nm);
        char full[8192];
        if ((size_t)snprintf(full, sizeof(full), "%s/%s", dir, nm) >= sizeof(full))
            continue;
        struct stat st;
        if (stat(full, &st) != 0)
            continue;
        if (S_ISDIR(st.st_mode)) {
            if (nsub < 64 && l < 256)
                snprintf(sub[nsub++], 256, "%s", nm);
            continue;
        }
        if (l < 5 || strcmp(nm + l - 5, ".gguf") != 0)
            continue;
        if (strstr(nm, "-00001-of-")) {
            if (!shard1[0] || strcmp(full, shard1) < 0)
                snprintf(shard1, sizeof(shard1), "%s", full);
        } else if (!strstr(nm, "-of-")) {
            count++;
            if (!first[0] || strcmp(full, first) < 0)
                snprintf(first, sizeof(first), "%s", full);
        }
    }
    closedir(d);
    if (shard1[0]) {
        snprintf(out, outn, "%s", shard1);
        return 1;
    }
    if (count == 1) {
        snprintf(out, outn, "%s", first);
        return 1;
    }
    if (depth < 1)
        for (int k = 0; k < nsub; k++) {
            char full[8192];
            if ((size_t)snprintf(full, sizeof(full), "%s/%s", dir, sub[k]) >= sizeof(full))
                continue;
            if (find_gguf(full, out, outn, depth + 1))
                return 1;
        }
    return 0;
}

static const PlasmVocab *g_sort_vocab; /* qsort has no context argument in C11 */
static int cmp_special_q(const void *a, const void *b) {
    const PlasmVocab *v = g_sort_vocab;
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    if (v->tok_len[x] != v->tok_len[y])
        return v->tok_len[x] > v->tok_len[y] ? -1 : 1;
    return x < y ? -1 : x > y;
}

static int vfail(char *err, size_t errn, const char *msg, const char *path) {
    if (err && errn)
        snprintf(err, errn, "%s: %s", path, msg);
    return -1;
}

static uint32_t utf8_cp(const unsigned char *s, size_t n, size_t *adv) {
    unsigned c = s[0];
    if (c < 0x80) {
        *adv = 1;
        return c;
    }
    if ((c & 0xE0) == 0xC0 && n >= 2 && (s[1] & 0xC0) == 0x80) {
        *adv = 2;
        return ((c & 0x1Fu) << 6) | (s[1] & 0x3Fu);
    }
    *adv = 0;
    return 0;
}

PlasmVocab *plasm_vocab_load(const char *path, char *err, size_t errn) {
    PlasmVocab *v = calloc(1, sizeof(*v));
    if (!v)
        abort();
    v->eos = -1;
    struct stat st;
    if (stat(path, &st) != 0) {
        vfail(err, errn, "not found", path);
        free(v);
        return NULL;
    }
    if (S_ISDIR(st.st_mode)) {
        if (!find_gguf(path, v->path, sizeof(v->path), 0)) {
            vfail(err, errn, "no .gguf file (or *-00001-of-*.gguf shard) in this directory", path);
            free(v);
            return NULL;
        }
    } else {
        snprintf(v->path, sizeof(v->path), "%s", path);
    }
    int fd = open(v->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 24) {
        if (fd >= 0)
            close(fd);
        vfail(err, errn, "cannot open or too small", v->path);
        free(v);
        return NULL;
    }
    v->map_len = (size_t)st.st_size;
    v->map = mmap(NULL, v->map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (v->map == MAP_FAILED) {
        v->map = NULL;
        vfail(err, errn, "mmap failed", v->path);
        plasm_vocab_free(v);
        return NULL;
    }
    Rd r = {v->map, v->map_len, 0, 0};
    if (memcmp(r.p, "GGUF", 4) != 0) {
        vfail(err, errn, "not a GGUF file", v->path);
        plasm_vocab_free(v);
        return NULL;
    }
    r.i = 4;
    uint32_t ver = rd_u32(&r);
    if (ver != 2 && ver != 3) { /* the layouts this reader implements (v1 used 32-bit counts) */
        vfail(err, errn, "unsupported GGUF version", v->path);
        plasm_vocab_free(v);
        return NULL;
    }
    rd_u64(&r); /* tensor count */
    uint64_t nkv = rd_u64(&r);
    size_t tok_at = 0, type_at = 0, merge_at = 0;
    uint64_t ntok = 0, ntype = 0, nmerge = 0;
    /* every key this reader consumes, counted whatever its type: a reader that takes the first entry (the engine's
       gg_meta) and one that takes the last would disagree, so a second entry is refused, valid or not (the EOS
       count is kept apart: plasm_vocab_check_qwen4 reports it) */
    static const char *const consumed[] = {"tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens",
                                           "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
                                           "tokenizer.chat_template"};
    int seen[sizeof(consumed) / sizeof(consumed[0])] = {0};
    const char *dup = NULL;
    for (uint64_t k = 0; k < nkv && !r.bad; k++) {
        uint64_t kl;
        const char *key = rd_str(&r, &kl);
        uint32_t t = rd_u32(&r);
        if (r.bad)
            break;
        for (size_t c = 0; c < sizeof(consumed) / sizeof(consumed[0]); c++)
            if (kl == strlen(consumed[c]) && memcmp(key, consumed[c], kl) == 0 && seen[c]++ && !dup)
                dup = consumed[c];
#define KEYIS(s) (kl == sizeof(s) - 1 && memcmp(key, s, kl) == 0)
        if (t == 9 && (KEYIS("tokenizer.ggml.tokens") || KEYIS("tokenizer.ggml.merges") ||
                       KEYIS("tokenizer.ggml.token_type"))) {
            size_t save = r.i;
            uint32_t et = rd_u32(&r);
            uint64_t cnt = rd_u64(&r);
            if (KEYIS("tokenizer.ggml.token_type")) {
                if (et != 5 && et != 4) {
                    r.bad = 1;
                    break;
                }
                type_at = r.i;
                ntype = cnt;
            } else {
                if (et != 8) {
                    r.bad = 1;
                    break;
                }
                if (KEYIS("tokenizer.ggml.tokens")) {
                    tok_at = r.i;
                    ntok = cnt;
                } else {
                    merge_at = r.i;
                    nmerge = cnt;
                }
            }
            r.i = save;
            rd_skip_value(&r, t, 0);
        } else if (KEYIS("tokenizer.ggml.eos_token_id")) {
            /* absent is fine (-1); present must be one UINT32 / INT32 id, checked before it is narrowed */
            v->eos_seen++;
            if (t == 4 || t == 5) {
                uint32_t u = rd_u32(&r);
                if (u > 0x7FFFFFFFu) /* UINT32 >= 2^31, or a negative INT32 */
                    v->eos_bad = 1;
                else
                    v->eos = (int32_t)u;
            } else {
                v->eos_bad = 1;
                rd_skip_value(&r, t, 0);
            }
        } else if (t == 8 && KEYIS("tokenizer.ggml.model")) {
            v->model = rd_str(&r, &v->model_len);
        } else if (t == 8 && KEYIS("tokenizer.ggml.pre")) {
            v->pre = rd_str(&r, &v->pre_len);
        } else if (t == 8 && KEYIS("tokenizer.chat_template")) {
            v->tpl = rd_str(&r, &v->tpl_len);
        } else {
            rd_skip_value(&r, t, 0);
        }
#undef KEYIS
    }
    if (dup && !r.bad) {
        char m[96];
        snprintf(m, sizeof(m), "%s appears more than once", dup);
        vfail(err, errn, m, v->path);
        plasm_vocab_free(v);
        return NULL;
    }
    /* at most 2^26 tokens: the id hash table (2 x n slots, uint32) cannot overflow */
    if (r.bad || !tok_at || !type_at || ntok != ntype || ntok == 0 || ntok > (1u << 26)) {
        vfail(err, errn, "bad or missing tokenizer.ggml.tokens / token_type metadata", v->path);
        plasm_vocab_free(v);
        return NULL;
    }
    v->n = (uint32_t)ntok;
    v->tok = malloc(sizeof(char *) * v->n);
    v->tok_len = malloc(sizeof(uint32_t) * v->n);
    v->ttype = malloc(sizeof(int32_t) * v->n);
    uint32_t cap = 1;
    while (cap < v->n * 2u) /* n <= 2^26: cap <= 2^27 */
        cap <<= 1;
    v->ht = calloc(cap, sizeof(uint32_t));
    v->ht_mask = cap - 1;
    if (!v->tok || !v->tok_len || !v->ttype || !v->ht)
        abort();
    Rd tr = {v->map, v->map_len, tok_at, 0};
    for (uint32_t i = 0; i < v->n; i++) {
        uint64_t l;
        const char *s = rd_str(&tr, &l);
        if (tr.bad || l > 0xFFFFFF) {
            vfail(err, errn, "truncated token list", v->path);
            plasm_vocab_free(v);
            return NULL;
        }
        v->tok[i] = s;
        v->tok_len[i] = (uint32_t)l;
        uint64_t h = fnv(s, l, FNV0);
        for (uint32_t j = (uint32_t)h & v->ht_mask;; j = (j + 1) & v->ht_mask) {
            uint32_t e = v->ht[j];
            if (!e) {
                v->ht[j] = i + 1;
                break;
            }
            if (v->tok_len[e - 1] == l && memcmp(v->tok[e - 1], s, l) == 0) {
                v->ht[j] = i + 1; /* llama.cpp: token_to_id[text] = i, last wins */
                break;
            }
        }
    }
    memcpy(v->ttype, (const unsigned char *)v->map + type_at, sizeof(int32_t) * v->n);

    /* GPT-2 byte <-> unicode */
    int n = 0;
    for (int i = 0; i < 512; i++)
        v->u2b[i] = -1;
    for (int b = 0; b < 256; b++) {
        int direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        v->b2u[b] = (uint16_t)(direct ? b : 256 + n++);
        v->u2b[v->b2u[b]] = (int16_t)b;
    }
    for (int b = 0; b < 256; b++) {
        char e[2];
        size_t el = 0;
        uint16_t u = v->b2u[b];
        if (u < 0x80)
            e[el++] = (char)u;
        else {
            e[el++] = (char)(0xC0 | (u >> 6));
            e[el++] = (char)(0x80 | (u & 0x3F));
        }
        v->byte_ids[b] = plasm_vocab_lookup(v, e, el);
        if (v->byte_ids[b] < 0) {
            vfail(err, errn, "vocabulary lacks a byte-level token", v->path);
            plasm_vocab_free(v);
            return NULL;
        }
    }

    /* merges: (left id, right id) -> first rank, merged id */
    if (nmerge > ((uint64_t)1 << 28)) {
        vfail(err, errn, "too many merges", v->path);
        plasm_vocab_free(v);
        return NULL;
    }
    v->nmerge = merge_at ? nmerge : 0;
    uint64_t mcap = 1;
    while (mcap < (nmerge ? nmerge : 1) * 2)
        mcap <<= 1;
    v->mt = malloc(sizeof(MergeSlot) * mcap);
    if (!v->mt)
        abort();
    for (uint64_t i = 0; i < mcap; i++)
        v->mt[i].merged = -1;
    v->mt_mask = mcap - 1;
    Rd mr = {v->map, v->map_len, merge_at, 0};
    for (uint64_t i = 0; merge_at && i < nmerge; i++) {
        uint64_t l;
        const char *s = rd_str(&mr, &l);
        if (mr.bad) {
            vfail(err, errn, "truncated merge list", v->path);
            plasm_vocab_free(v);
            return NULL;
        }
        const char *sp = l > 1 ? memchr(s + 1, ' ', l - 1) : NULL;
        const char *a = s, *b;
        size_t al, bl;
        if (sp) {
            al = (size_t)(sp - s);
            b = sp + 1;
            bl = l - al - 1;
        } else {
            al = l;
            b = "";
            bl = 0;
        }
        int32_t ia = plasm_vocab_lookup(v, a, al), ib = plasm_vocab_lookup(v, b, bl);
        int32_t im = lookup2(v, a, al, b, bl);
        if (!al || !bl || ia < 0 || ib < 0 || im < 0) /* both parts non-empty tokens, their join a token */
            continue;
        v->nmerge_used++;
        uint64_t key = ((uint64_t)(uint32_t)ia << 32) | (uint32_t)ib;
        for (uint64_t j = mix64(key) & v->mt_mask;; j = (j + 1) & v->mt_mask) {
            MergeSlot *ms = &v->mt[j];
            if (ms->merged < 0) {
                ms->key = key;
                ms->rank = (uint32_t)i;
                ms->merged = im;
                break;
            }
            if (ms->key == key)
                break; /* first rank wins */
        }
    }

    /* decoded pieces */
    size_t total = 0;
    for (uint32_t i = 0; i < v->n; i++)
        total += v->tok_len[i];
    v->pieces = malloc(total + 1);
    v->piece_off = malloc(sizeof(uint32_t) * ((size_t)v->n + 1));
    if (!v->pieces || !v->piece_off || total > 0xFFFFFFF0u)
        abort();
    size_t off = 0;
    for (uint32_t i = 0; i < v->n; i++) {
        v->piece_off[i] = (uint32_t)off;
        int t = v->ttype[i];
        if (t != TT_NORMAL && t != TT_USER_DEFINED && t != TT_BYTE)
            continue;
        const unsigned char *s = (const unsigned char *)v->tok[i];
        size_t l = v->tok_len[i], o = off, k = 0;
        int ok = 1;
        while (k < l) {
            size_t adv;
            uint32_t cp = utf8_cp(s + k, l - k, &adv);
            if (!adv || cp >= 512 || v->u2b[cp] < 0) {
                ok = 0;
                break;
            }
            v->pieces[o++] = (uint8_t)v->u2b[cp];
            k += adv;
        }
        if (!ok) { /* not byte-level text: raw bytes */
            memcpy(v->pieces + off, s, l);
            o = off + l;
        }
        off = o;
    }
    v->piece_off[v->n] = (uint32_t)off;
    v->max_cover = 1;
    for (uint32_t i = 0; i < v->n; i++) {
        size_t c = v->piece_off[i + 1] - v->piece_off[i];
        if (c > v->max_cover)
            v->max_cover = c;
    }

    /* special cache */
    v->special = malloc(sizeof(int32_t) * v->n);
    if (!v->special)
        abort();
    for (uint32_t i = 0; i < v->n; i++) {
        int t = v->ttype[i];
        if ((t == TT_CONTROL || t == TT_USER_DEFINED || t == TT_UNKNOWN) && v->tok_len[i])
            v->special[v->nspecial++] = (int32_t)i;
    }
    g_sort_vocab = v;
    qsort(v->special, v->nspecial, sizeof(int32_t), cmp_special_q);
    for (uint32_t k = 0; k < v->nspecial; k++)
        if (v->tok_len[v->special[k]] > v->max_cover)
            v->max_cover = v->tok_len[v->special[k]];
    for (int c = 0; c < PLASM_CTL_N; c++)
        v->ctl[c] = plasm_vocab_lookup(v, plasm_ctl_text[c], strlen(plasm_ctl_text[c]));
    return v;
}

static int str_is(const char *s, uint64_t n, const char *w) { return s && n == strlen(w) && !memcmp(s, w, n); }

int plasm_vocab_check_qwen4(const PlasmVocab *v, char *err, size_t errn) {
    const char *why = NULL;
    if (!str_is(v->model, v->model_len, "gpt2"))
        why = "tokenizer.ggml.model is not \"gpt2\" (byte-level BPE)";
    else if (!str_is(v->pre, v->pre_len, "qwen4") && !str_is(v->pre, v->pre_len, "qwen35"))
        why = "tokenizer.ggml.pre is not \"qwen4\": this front implements only the Qwen4 pre-tokenizer";
    else if (!v->nmerge)
        why = "no tokenizer.ggml.merges";
    else if (!v->nmerge_used)
        why = "no usable tokenizer.ggml.merges (no merge joins two tokens into a token)";
    else if (v->n > PLASM_QWEN4_N_VOCAB)
        why = "more tokens than the engine's 248320-token vocabulary";
    else if (v->eos_seen > 1)
        why = "tokenizer.ggml.eos_token_id appears more than once";
    else if (v->eos_bad ||
             (v->eos >= 0 && v->eos != PLASM_QWEN4_ENDOFTEXT && v->eos != plasm_qwen4_ctl_ids[PLASM_CTL_IM_END]))
        why = "tokenizer.ggml.eos_token_id is not a Qwen4 end token (<|endoftext|> 248044 or <|im_end|> 248046)";
    /* the ids the engine stops on and the template's control tokens must be exactly these texts */
    if (!why) {
        uint64_t l = 0;
        const char *t = NULL;
        if ((uint32_t)PLASM_QWEN4_ENDOFTEXT < v->n) {
            t = v->tok[PLASM_QWEN4_ENDOFTEXT];
            l = v->tok_len[PLASM_QWEN4_ENDOFTEXT];
        }
        int ty = plasm_vocab_type(v, PLASM_QWEN4_ENDOFTEXT);
        if (!str_is(t, l, "<|endoftext|>") || (ty != TT_CONTROL && ty != TT_USER_DEFINED) ||
            plasm_vocab_lookup(v, "<|endoftext|>", 13) != PLASM_QWEN4_ENDOFTEXT) {
            if (err && errn)
                snprintf(err, errn, "%s: token %d is not the control token <|endoftext|>: not the Qwen4-35B-A3B "
                         "vocabulary", v->path, (int)PLASM_QWEN4_ENDOFTEXT);
            return -1;
        }
    }
    if (!why)
        for (int c = 0; c < PLASM_CTL_N && !why; c++) {
            int32_t id = plasm_qwen4_ctl_ids[c];
            int t = plasm_vocab_type(v, id);
            if (v->ctl[c] != id || (t != TT_CONTROL && t != TT_USER_DEFINED) ||
                !str_is(v->tok[id], v->tok_len[id], plasm_ctl_text[c])) {
                if (err && errn)
                    snprintf(err, errn, "%s: %s is not the control token %d: not the Qwen4-35B-A3B vocabulary", v->path,
                             plasm_ctl_text[c], (int)id);
                return -1;
            }
        }
    if (why) {
        if (err && errn)
            snprintf(err, errn, "%s: %s", v->path, why);
        return -1;
    }
    return 0;
}

const char *plasm_vocab_chat_template(const PlasmVocab *v, size_t *len) {
    *len = v->tpl ? (size_t)v->tpl_len : 0;
    return v->tpl ? v->tpl : "";
}

size_t plasm_vocab_max_cover(const PlasmVocab *v) { return v->max_cover; }

void plasm_vocab_free(PlasmVocab *v) {
    if (!v)
        return;
    if (v->map)
        munmap(v->map, v->map_len);
    free(v->tok);
    free(v->tok_len);
    free(v->ttype);
    free(v->ht);
    free(v->mt);
    free(v->pieces);
    free(v->piece_off);
    free(v->special);
    free(v);
}

const char *plasm_vocab_path(const PlasmVocab *v) { return v->path; }
uint32_t plasm_vocab_size(const PlasmVocab *v) { return v->n; }
int32_t plasm_vocab_eos(const PlasmVocab *v) { return v->eos; }
int plasm_vocab_type(const PlasmVocab *v, int32_t id) { return id >= 0 && (uint32_t)id < v->n ? v->ttype[id] : 0; }
int32_t plasm_vocab_ctl(const PlasmVocab *v, int ctl) { return ctl >= 0 && ctl < PLASM_CTL_N ? v->ctl[ctl] : -1; }

const uint8_t *plasm_vocab_piece(const PlasmVocab *v, int32_t id, size_t *len) {
    if (id < 0 || (uint32_t)id >= v->n) {
        *len = 0;
        return (const uint8_t *)"";
    }
    *len = v->piece_off[id + 1] - v->piece_off[id];
    return v->pieces + v->piece_off[id];
}

/* ---------------------------------------------------------------- unicode */

static uint32_t ucls_of(uint32_t cp) {
    if (cp < 128)
        return qwen4_ucls_ascii[cp] | UC_IN;
    uint32_t lo = 0, hi = QWEN4_UCLS_N - 1;
    while (lo < hi) {
        uint32_t mid = (lo + hi + 1) / 2;
        if (qwen4_ucls_start[mid] > cp)
            hi = mid - 1;
        else
            lo = mid;
    }
    return qwen4_ucls_cls[lo] | UC_IN;
}

/* llama.cpp unicode_cpts_from_utf8: each invalid byte -> U+FFFD */
static size_t cpts_from_utf8(const unsigned char *s, size_t n, uint32_t *out) {
    size_t off = 0, k = 0;
    while (off < n) {
        unsigned b0 = s[off];
        if (!(b0 & 0x80)) {
            out[k++] = b0;
            off++;
            continue;
        }
        int ok = 0;
        if (b0 & 0x40) {
            if (!(b0 & 0x20)) {
                if (!(off + 1 >= n || (s[off + 1] & 0xC0) != 0x80)) {
                    uint32_t r = ((b0 & 0x1Fu) << 6) | (s[off + 1] & 0x3Fu);
                    if (r >= 0x80) {
                        out[k++] = r;
                        off += 2;
                        ok = 1;
                    }
                }
            } else if (!(b0 & 0x10)) {
                if (!(off + 2 >= n || (s[off + 1] & 0xC0) != 0x80 || (s[off + 2] & 0xC0) != 0x80)) {
                    uint32_t r = ((b0 & 0x0Fu) << 12) | ((s[off + 1] & 0x3Fu) << 6) | (s[off + 2] & 0x3Fu);
                    if (r >= 0x800) {
                        out[k++] = r;
                        off += 3;
                        ok = 1;
                    }
                }
            } else if (!(b0 & 0x08) && !(off + 3 >= n || (s[off + 1] & 0xC0) != 0x80 ||
                                         (s[off + 2] & 0xC0) != 0x80 || (s[off + 3] & 0xC0) != 0x80)) {
                uint32_t r = ((b0 & 0x07u) << 18) | ((s[off + 1] & 0x3Fu) << 12) | ((s[off + 2] & 0x3Fu) << 6) |
                             (s[off + 3] & 0x3Fu);
                if (r >= 0x10000 && r <= 0x10FFFF) {
                    out[k++] = r;
                    off += 4;
                    ok = 1;
                }
            }
        }
        if (!ok) {
            out[k++] = 0xFFFD;
            off++;
        }
    }
    return k;
}

static size_t cpt_to_utf8(uint32_t c, unsigned char *o) {
    if (c < 0x80) {
        o[0] = (unsigned char)c;
        return 1;
    }
    if (c < 0x800) {
        o[0] = (unsigned char)(0xC0 | (c >> 6));
        o[1] = (unsigned char)(0x80 | (c & 0x3F));
        return 2;
    }
    if (c < 0x10000) {
        o[0] = (unsigned char)(0xE0 | (c >> 12));
        o[1] = (unsigned char)(0x80 | ((c >> 6) & 0x3F));
        o[2] = (unsigned char)(0x80 | (c & 0x3F));
        return 3;
    }
    o[0] = (unsigned char)(0xF0 | (c >> 18));
    o[1] = (unsigned char)(0x80 | ((c >> 12) & 0x3F));
    o[2] = (unsigned char)(0x80 | ((c >> 6) & 0x3F));
    o[3] = (unsigned char)(0x80 | (c & 0x3F));
    return 4;
}

/* ---------------------------------------------------------------- BPE */

typedef struct {
    uint32_t rank, left, right, size;
} Bigram;

typedef struct {
    int32_t id;
    uint32_t len; /* GPT-2 encoded bytes, 0 = merged away */
    int32_t prev, next;
} Sym;

typedef struct {
    Sym *syms;
    size_t sym_cap;
    Bigram *heap;
    size_t heap_n, heap_cap;
    unsigned char *gb;
    size_t gb_cap;
} BpeWork;

static int bg_less(const Bigram *a, const Bigram *b) {
    if (a->rank != b->rank)
        return a->rank < b->rank;
    if (a->left != b->left)
        return a->left < b->left;
    if (a->right != b->right)
        return a->right < b->right;
    return a->size < b->size;
}

static void heap_push(BpeWork *w, Bigram g) {
    if (w->heap_n == w->heap_cap) {
        w->heap_cap = w->heap_cap ? w->heap_cap * 2 : 64;
        w->heap = realloc(w->heap, w->heap_cap * sizeof(Bigram));
        if (!w->heap)
            abort();
    }
    size_t i = w->heap_n++;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!bg_less(&g, &w->heap[p]))
            break;
        w->heap[i] = w->heap[p];
        i = p;
    }
    w->heap[i] = g;
}

static Bigram heap_pop(BpeWork *w) {
    Bigram top = w->heap[0];
    Bigram last = w->heap[--w->heap_n];
    size_t i = 0, n = w->heap_n;
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        const Bigram *best = &last;
        if (l < n && bg_less(&w->heap[l], best)) {
            m = l;
            best = &w->heap[l];
        }
        if (r < n && bg_less(&w->heap[r], best))
            m = r;
        if (m == i)
            break;
        w->heap[i] = w->heap[m];
        i = m;
    }
    if (n)
        w->heap[i] = last;
    return top;
}

static void add_bigram(const PlasmVocab *v, BpeWork *w, int32_t l, int32_t r) {
    if (l < 0 || r < 0)
        return;
    const MergeSlot *m = merge_find(v, w->syms[l].id, w->syms[r].id);
    if (!m)
        return;
    heap_push(w, (Bigram){m->rank, (uint32_t)l, (uint32_t)r, w->syms[l].len + w->syms[r].len});
}

static void bpe_word(const PlasmVocab *v, BpeWork *w, const unsigned char *wb, size_t n, PlasmIds *out) {
    if (w->gb_cap < 2 * n + 2) {
        w->gb_cap = 2 * n + 64;
        w->gb = realloc(w->gb, w->gb_cap);
        if (!w->gb)
            abort();
    }
    size_t gl = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t u = v->b2u[wb[i]];
        if (u < 0x80)
            w->gb[gl++] = (unsigned char)u;
        else {
            w->gb[gl++] = (unsigned char)(0xC0 | (u >> 6));
            w->gb[gl++] = (unsigned char)(0x80 | (u & 0x3F));
        }
    }
    int32_t whole = plasm_vocab_lookup(v, (const char *)w->gb, gl);
    if (whole >= 0) { /* ignore_merges */
        plasm_ids_push(out, whole);
        return;
    }
    if (w->sym_cap < n) {
        w->sym_cap = n + 64;
        w->syms = realloc(w->syms, w->sym_cap * sizeof(Sym));
        if (!w->syms)
            abort();
    }
    for (size_t i = 0; i < n; i++) {
        int32_t id = v->byte_ids[wb[i]];
        w->syms[i] = (Sym){id, v->tok_len[id], (int32_t)i - 1, i + 1 < n ? (int32_t)i + 1 : -1};
    }
    w->heap_n = 0;
    for (size_t i = 1; i < n; i++)
        add_bigram(v, w, (int32_t)i - 1, (int32_t)i);
    while (w->heap_n) {
        Bigram g = heap_pop(w);
        Sym *L = &w->syms[g.left], *R = &w->syms[g.right];
        if (!L->len || !R->len || L->len + R->len != g.size)
            continue;
        const MergeSlot *m = merge_find(v, L->id, R->id);
        L->id = m->merged;
        L->len += R->len;
        R->len = 0;
        L->next = R->next;
        if (R->next >= 0)
            w->syms[R->next].prev = (int32_t)g.left;
        add_bigram(v, w, L->prev, (int32_t)g.left);
        add_bigram(v, w, (int32_t)g.left, L->next);
    }
    for (size_t i = 0; i < n; i++)
        if (w->syms[i].len)
            plasm_ids_push(out, w->syms[i].id);
}

/* unicode_regex_split_custom_qwen35 + BPE of each word. -2 once out would hold more than max ids. */
static int encode_text(const PlasmVocab *v, const unsigned char *s, size_t n, size_t max, PlasmIds *out) {
    if (!n)
        return 0;
    if (out->n > max || (n + v->max_cover - 1) / v->max_cover > max - out->n)
        return -2;
    int over = 0;
    uint32_t *cp = malloc(sizeof(uint32_t) * (n + 1));
    uint8_t *fl = malloc(n + 1);
    unsigned char *wb = malloc(4 * n + 4);
    if (!cp || !fl || !wb)
        abort();
    size_t nc = cpts_from_utf8(s, n, cp);
    for (size_t i = 0; i < nc; i++)
        fl[i] = (uint8_t)ucls_of(cp[i]);
    BpeWork w = {0};
#define GC(p) ((p) < nc ? cp[(p)] : CP_OOR)
#define GF(p) ((p) < nc ? (uint32_t)fl[(p)] : 0u)
#define LOW(c) (((c) >= 0x41 && (c) <= 0x5A) ? (c) + 32 : (c))
    size_t prev = 0, pos = 0;
#define ADD(end)                                                                                                       \
    do {                                                                                                               \
        size_t e_ = (end);                                                                                             \
        if (e_ > prev) {                                                                                               \
            size_t wl_ = 0;                                                                                            \
            for (size_t q_ = prev; q_ < e_; q_++)                                                                      \
                wl_ += cpt_to_utf8(cp[q_], wb + wl_);                                                                  \
            if (out->n > max || (wl_ + v->max_cover - 1) / v->max_cover > max - out->n)                                \
                over = 1;                                                                                              \
            else                                                                                                       \
                bpe_word(v, &w, wb, wl_, out);                                                                         \
        }                                                                                                              \
        prev = e_;                                                                                                     \
    } while (0)
    while (pos < nc && !over) {
        uint32_t c = GC(pos), f = GF(pos);
        if (c == 0x27 && pos + 1 < nc) {
            uint32_t cn = LOW(GC(pos + 1));
            if (cn == 0x73 || cn == 0x74 || cn == 0x6D || cn == 0x64) {
                ADD(pos + 2);
                pos += 2;
                continue;
            }
            if (pos + 2 < nc) {
                uint32_t cnn = LOW(GC(pos + 2));
                if ((cn == 0x72 && cnn == 0x65) || (cn == 0x76 && cnn == 0x65) || (cn == 0x6C && cnn == 0x6C)) {
                    ADD(pos + 3);
                    pos += 3;
                    continue;
                }
            }
        }
        if (!(c == 13 || c == 10 || (f & UC_N)) && ((f & UC_LM) || (GF(pos + 1) & UC_LM))) {
            pos++;
            while (GF(pos) & UC_LM)
                pos++;
            ADD(pos);
            continue;
        }
        if (f & UC_N) {
            pos++;
            ADD(pos);
            continue;
        }
        uint32_t f2 = c == 0x20 ? GF(pos + 1) : f;
        if (!(f2 & UC_WLMN) && f) {
            pos += c == 0x20;
            while (!(f2 & UC_WLMN) && f2) {
                pos++;
                f2 = GF(pos);
            }
            uint32_t c2 = GC(pos);
            while (c2 == 13 || c2 == 10) {
                pos++;
                c2 = GC(pos);
            }
            ADD(pos);
            continue;
        }
        size_t nws = 0, last = 0;
        while (GF(pos + nws) & UC_W) {
            uint32_t c2 = GC(pos + nws);
            if (c2 == 13 || c2 == 10)
                last = pos + nws + 1;
            nws++;
        }
        if (last > 0) {
            pos = last;
            ADD(pos);
            continue;
        }
        if (nws > 1 && GC(pos + nws) != CP_OOR) {
            pos += nws - 1;
            ADD(pos);
            continue;
        }
        if (nws > 0) {
            pos += nws;
            ADD(pos);
            continue;
        }
        pos++;
        ADD(pos);
    }
#undef ADD
#undef GC
#undef GF
#undef LOW
    free(w.syms);
    free(w.heap);
    free(w.gb);
    free(cp);
    free(fl);
    free(wb);
    return over || out->n > max ? -2 : 0;
}

/* ---------------------------------------------------------------- special partition */

typedef struct {
    int32_t id; /* >= 0: special token; -1: text */
    size_t off, len;
} Frag;

typedef struct {
    Frag *f;
    size_t n, cap;
} Frags;

static void frag_push(Frags *fs, Frag f) {
    if (fs->n == fs->cap) {
        fs->cap = fs->cap ? fs->cap * 2 : 16;
        fs->f = realloc(fs->f, fs->cap * sizeof(Frag));
        if (!fs->f)
            abort();
    }
    fs->f[fs->n++] = f;
}

static const unsigned char *find_bytes(const unsigned char *h, size_t hn, const unsigned char *nd, size_t nn) {
    if (!nn || nn > hn)
        return NULL;
    const unsigned char *end = h + hn - nn + 1;
    while (h < end) {
        const unsigned char *q = memchr(h, nd[0], (size_t)(end - h));
        if (!q)
            return NULL;
        if (memcmp(q, nd, nn) == 0)
            return q;
        h = q + 1;
    }
    return NULL;
}

/* tokenizer_st_partition: text fragments of s[0..n) split at special token texts, longest first */
static void partition(const PlasmVocab *v, const unsigned char *s, size_t n, Frags *fs) {
    Frags a = {0}, b = {0};
    frag_push(&a, (Frag){-1, 0, n});
    for (uint32_t k = 0; k < v->nspecial; k++) {
        int32_t sid = v->special[k];
        const unsigned char *st = (const unsigned char *)v->tok[sid];
        size_t sl = v->tok_len[sid];
        int hit = 0;
        for (size_t i = 0; i < a.n && !hit; i++)
            if (a.f[i].id < 0 && find_bytes(s + a.f[i].off, a.f[i].len, st, sl))
                hit = 1;
        if (!hit)
            continue;
        b.n = 0;
        for (size_t i = 0; i < a.n; i++) {
            Frag fr = a.f[i];
            if (fr.id >= 0) {
                frag_push(&b, fr);
                continue;
            }
            size_t off = fr.off, len = fr.len;
            while (len > 0) {
                const unsigned char *m = find_bytes(s + off, len, st, sl);
                if (!m) {
                    frag_push(&b, (Frag){-1, off, len});
                    break;
                }
                size_t mo = (size_t)(m - s);
                if (mo > off)
                    frag_push(&b, (Frag){-1, off, mo - off});
                frag_push(&b, (Frag){sid, 0, 0});
                size_t end = off + len;
                off = mo + sl;
                len = end - off;
            }
        }
        Frags t = a;
        a = b;
        b = t;
    }
    for (size_t i = 0; i < a.n; i++)
        frag_push(fs, a.f[i]);
    free(a.f);
    free(b.f);
}

int plasm_vocab_encode_max(const PlasmVocab *v, const uint8_t *text, size_t n, int parse_special, size_t max_ids,
                           PlasmIds *out) {
    if (!parse_special)
        return encode_text(v, text, n, max_ids, out);
    if ((n + v->max_cover - 1) / v->max_cover > max_ids)
        return -2;
    Frags fs = {0};
    partition(v, text, n, &fs);
    int rc = 0;
    for (size_t i = 0; i < fs.n && !rc; i++) {
        if (fs.f[i].id >= 0) {
            if (out->n >= max_ids)
                rc = -2;
            else
                plasm_ids_push(out, fs.f[i].id);
        } else {
            rc = encode_text(v, text + fs.f[i].off, fs.f[i].len, max_ids, out);
        }
    }
    free(fs.f);
    return rc;
}

void plasm_vocab_encode(const PlasmVocab *v, const uint8_t *text, size_t n, int parse_special, PlasmIds *out) {
    plasm_vocab_encode_max(v, text, n, parse_special, (size_t)-1, out);
}

int plasm_vocab_encode_prompt_max(const PlasmVocab *v, const PlasmPrompt *p, size_t max_ids, PlasmIds *out,
                                  char *err, size_t errn) {
    if ((p->text.n + v->max_cover - 1) / v->max_cover > max_ids)
        return -2; /* cannot fit: decided before any work */
    PlasmBuf run = {0};
    const unsigned char *base = (const unsigned char *)p->text.p;
    int rc = 0;
#define FLUSH_RUN()                                                                                                    \
    do {                                                                                                               \
        if (!rc)                                                                                                       \
            rc = encode_text(v, (const unsigned char *)run.p, run.n, max_ids, out);                                    \
        run.n = 0;                                                                                                     \
    } while (0)
#define PUSH_ID(id_)                                                                                                   \
    do {                                                                                                               \
        if (!rc && out->n >= max_ids)                                                                                  \
            rc = -2;                                                                                                   \
        if (!rc)                                                                                                       \
            plasm_ids_push(out, (id_));                                                                                \
    } while (0)
    for (size_t i = 0; i < p->nsegs && !rc; i++) {
        const PlasmSeg *sg = &p->segs[i];
        if (sg->kind == PLASM_SEG_CONTROL) {
            int32_t id = plasm_vocab_ctl(v, sg->ctl);
            if (id < 0) {
                if (err && errn)
                    snprintf(err, errn, "the vocabulary has no %s token", plasm_ctl_text[sg->ctl]);
                plasm_buf_free(&run);
                return -1;
            }
            FLUSH_RUN();
            PUSH_ID(id);
        } else if (sg->kind == PLASM_SEG_DATA) {
            plasm_buf_put(&run, base + sg->off, sg->len);
        } else {
            Frags fs = {0};
            partition(v, base + sg->off, sg->len, &fs);
            for (size_t k = 0; k < fs.n && !rc; k++) {
                if (fs.f[k].id >= 0) {
                    FLUSH_RUN();
                    PUSH_ID(fs.f[k].id);
                } else {
                    plasm_buf_put(&run, base + sg->off + fs.f[k].off, fs.f[k].len);
                }
            }
            free(fs.f);
        }
    }
    FLUSH_RUN();
#undef FLUSH_RUN
#undef PUSH_ID
    plasm_buf_free(&run);
    return rc;
}

int plasm_vocab_encode_prompt(const PlasmVocab *v, const PlasmPrompt *p, PlasmIds *out, char *err, size_t errn) {
    return plasm_vocab_encode_prompt_max(v, p, (size_t)-1, out, err, errn);
}
