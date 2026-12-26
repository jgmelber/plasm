// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// See LICENSE.

/*
 * serving/tool_call.c - Qwen4 tool calling and reasoning: JSON DOM, chat template, streaming parser.
 * C11, libc only (allocation, memory and string functions, vsnprintf). See tool_call.h.
 */
#include "tool_call.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================ buffer */

static void oom(void) {
    static const char m[] = "plasm tool_call: out of memory\n";
    fwrite(m, 1, sizeof(m) - 1, stderr);
    abort();
}

void plasm_buf_reserve(PlasmBuf *b, size_t extra) {
    if (b->n + extra + 1 <= b->cap)
        return;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < b->n + extra + 1) {
        if (cap > ((size_t)-1) / 2)
            oom();
        cap *= 2;
    }
    char *p = realloc(b->p, cap);
    if (!p)
        oom();
    b->p = p;
    b->cap = cap;
}

void plasm_buf_put(PlasmBuf *b, const void *s, size_t n) {
    plasm_buf_reserve(b, n);
    if (n)
        memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

void plasm_buf_puts(PlasmBuf *b, const char *s) { plasm_buf_put(b, s, strlen(s)); }

void plasm_buf_putc(PlasmBuf *b, char c) { plasm_buf_put(b, &c, 1); }

void plasm_buf_printf(PlasmBuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char tmp[256];
    va_list ap2;
    va_copy(ap2, ap);
    int k = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (k < 0) {
        va_end(ap2);
        return;
    }
    if ((size_t)k < sizeof(tmp)) {
        plasm_buf_put(b, tmp, (size_t)k);
    } else {
        plasm_buf_reserve(b, (size_t)k);
        vsnprintf(b->p + b->n, (size_t)k + 1, fmt, ap2);
        b->n += (size_t)k;
    }
    va_end(ap2);
}

void plasm_buf_free(PlasmBuf *b) {
    free(b->p);
    b->p = NULL;
    b->n = b->cap = 0;
}

/* Decode one UTF-8 scalar at s[0..n). Returns its length (1..4), or 0 if the bytes are not valid UTF-8. */
static size_t utf8_dec(const unsigned char *s, size_t n, uint32_t *cp) {
    unsigned c = s[0];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    size_t len;
    uint32_t v;
    unsigned lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
        len = 2;
        v = c & 0x1F;
    } else if (c >= 0xE0 && c <= 0xEF) {
        len = 3;
        v = c & 0x0F;
        if (c == 0xE0)
            lo = 0xA0;
        if (c == 0xED)
            hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
        len = 4;
        v = c & 0x07;
        if (c == 0xF0)
            lo = 0x90;
        if (c == 0xF4)
            hi = 0x8F;
    } else {
        return 0;
    }
    if (n < len)
        return 0;
    for (size_t i = 1; i < len; i++) {
        unsigned d = s[i];
        if (d < lo || d > hi)
            return 0;
        lo = 0x80;
        hi = 0xBF;
        v = (v << 6) | (d & 0x3F);
    }
    *cp = v;
    return len;
}

/* Length of the maximal invalid subpart at s[0..n) (what one U+FFFD replaces in Python's "replace" decoding). */
static size_t utf8_bad_len(const unsigned char *s, size_t n) {
    unsigned c = s[0];
    size_t need;
    unsigned lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF)
        need = 2;
    else if (c >= 0xE0 && c <= 0xEF) {
        need = 3;
        lo = c == 0xE0 ? 0xA0 : 0x80;
        hi = c == 0xED ? 0x9F : 0xBF;
    } else if (c >= 0xF0 && c <= 0xF4) {
        need = 4;
        lo = c == 0xF0 ? 0x90 : 0x80;
        hi = c == 0xF4 ? 0x8F : 0xBF;
    } else
        return 1;
    size_t k = 1;
    while (k < need && k < n && s[k] >= lo && s[k] <= hi) {
        k++;
        lo = 0x80;
        hi = 0xBF;
    }
    return k;
}

static void put_utf8(PlasmBuf *b, uint32_t cp) {
    char t[4];
    if (cp < 0x80) {
        t[0] = (char)cp;
        plasm_buf_put(b, t, 1);
    } else if (cp < 0x800) {
        t[0] = (char)(0xC0 | (cp >> 6));
        t[1] = (char)(0x80 | (cp & 0x3F));
        plasm_buf_put(b, t, 2);
    } else if (cp < 0x10000) {
        t[0] = (char)(0xE0 | (cp >> 12));
        t[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        t[2] = (char)(0x80 | (cp & 0x3F));
        plasm_buf_put(b, t, 3);
    } else {
        t[0] = (char)(0xF0 | (cp >> 18));
        t[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        t[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        t[3] = (char)(0x80 | (cp & 0x3F));
        plasm_buf_put(b, t, 4);
    }
}

void plasm_buf_json_str(PlasmBuf *b, const char *s, size_t n, int ascii) {
    static const char hx[] = "0123456789abcdef";
    plasm_buf_reserve(b, n + 2);
    plasm_buf_putc(b, '"');
    size_t i = 0;
    while (i < n) {
        size_t run = i;
        while (run < n) {
            unsigned char c = (unsigned char)s[run];
            if (c < 0x20 || c == '"' || c == '\\' || (ascii && c >= 0x80))
                break;
            run++;
        }
        if (run > i) {
            plasm_buf_put(b, s + i, run - i);
            i = run;
            continue;
        }
        unsigned char c = (unsigned char)s[i];
        char e[12];
        if (c == '"' || c == '\\') {
            e[0] = '\\';
            e[1] = (char)c;
            plasm_buf_put(b, e, 2);
            i++;
        } else if (c < 0x20) {
            const char *sh = NULL;
            switch (c) {
            case '\n': sh = "\\n"; break;
            case '\r': sh = "\\r"; break;
            case '\t': sh = "\\t"; break;
            case '\b': sh = "\\b"; break;
            case '\f': sh = "\\f"; break;
            default: break;
            }
            if (sh) {
                plasm_buf_put(b, sh, 2);
            } else {
                memcpy(e, "\\u00", 4);
                e[4] = hx[c >> 4];
                e[5] = hx[c & 15];
                plasm_buf_put(b, e, 6);
            }
            i++;
        } else { /* ascii mode, non-ASCII byte */
            uint32_t cp;
            size_t l = utf8_dec((const unsigned char *)s + i, n - i, &cp);
            if (!l) {
                cp = 0xFFFD;
                l = 1;
            }
            i += l;
            uint32_t u[2];
            int nu = 1;
            if (cp >= 0x10000) {
                cp -= 0x10000;
                u[0] = 0xD800 | (cp >> 10);
                u[1] = 0xDC00 | (cp & 0x3FF);
                nu = 2;
            } else {
                u[0] = cp;
            }
            for (int k = 0; k < nu; k++) {
                e[0] = '\\';
                e[1] = 'u';
                e[2] = hx[(u[k] >> 12) & 15];
                e[3] = hx[(u[k] >> 8) & 15];
                e[4] = hx[(u[k] >> 4) & 15];
                e[5] = hx[u[k] & 15];
                plasm_buf_put(b, e, 6);
            }
        }
    }
    plasm_buf_putc(b, '"');
}

/* ============================================================================ JSON DOM */

typedef struct ArenaBlk {
    struct ArenaBlk *next;
    size_t used, cap;
    _Alignas(16) unsigned char data[];
} ArenaBlk;

struct PlasmJsonDoc {
    ArenaBlk *blk;
    PlasmJson *root;
    size_t values; /* values parsed (scalars, arrays and objects) */
};

static void *arena_alloc(PlasmJsonDoc *d, size_t n) {
    n = (n + 15) & ~(size_t)15;
    if (!d->blk || d->blk->cap - d->blk->used < n) {
        size_t cap = n > 65536 ? n : 65536;
        ArenaBlk *b = malloc(sizeof(ArenaBlk) + cap);
        if (!b)
            oom();
        b->next = d->blk;
        b->used = 0;
        b->cap = cap;
        d->blk = b;
    }
    void *p = d->blk->data + d->blk->used;
    d->blk->used += n;
    return p;
}

typedef struct {
    PlasmJsonDoc *d;
    const unsigned char *s;
    size_t n, i;
    int depth;
    char *err;
    size_t errn;
    int failed;
    size_t values, max_values; /* values parsed so far; the limit (0 = none) */
    int too_many;
} JP;

static void jp_fail(JP *p, const char *msg) {
    if (!p->failed && p->err && p->errn)
        snprintf(p->err, p->errn, "invalid JSON: %s at offset %zu", msg, p->i);
    p->failed = 1;
}

static void jp_ws(JP *p) {
    while (p->i < p->n) {
        unsigned char c = p->s[p->i];
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r')
            break;
        p->i++;
    }
}

static PlasmJson *jp_node(JP *p, PlasmJsonType t) {
    PlasmJson *v = arena_alloc(p->d, sizeof(PlasmJson));
    memset(v, 0, sizeof(*v));
    v->type = t;
    return v;
}

static int hexv(unsigned char c) {
    if (c >= '0' && c <= '9')
        return c - '0';
    if (c >= 'a' && c <= 'f')
        return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
        return c - 'A' + 10;
    return -1;
}

static int jp_u4(JP *p, uint32_t *out) {
    if (p->n - p->i < 4)
        return 0;
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
        int h = hexv(p->s[p->i + (size_t)k]);
        if (h < 0)
            return 0;
        v = (v << 4) | (uint32_t)h;
    }
    p->i += 4;
    *out = v;
    return 1;
}

/* Parse a string literal (p->i at the opening quote). Result in arena. */
static int jp_string(JP *p, char **out, size_t *outlen) {
    p->i++;
    size_t start = p->i;
    int simple = 1;
    while (p->i < p->n) {
        unsigned char c = p->s[p->i];
        if (c == '"')
            break;
        if (c == '\\' || c >= 0x80 || c < 0x20) {
            simple = 0;
            break;
        }
        p->i++;
    }
    if (simple) {
        if (p->i >= p->n) {
            jp_fail(p, "unterminated string");
            return 0;
        }
        size_t len = p->i - start;
        char *r = arena_alloc(p->d, len + 1);
        memcpy(r, p->s + start, len);
        r[len] = 0;
        p->i++;
        *out = r;
        *outlen = len;
        return 1;
    }
    p->i = start;
    PlasmBuf b = {0};
    for (;;) {
        if (p->i >= p->n) {
            jp_fail(p, "unterminated string");
            goto bad;
        }
        unsigned char c = p->s[p->i];
        if (c == '"') {
            p->i++;
            break;
        }
        if (c < 0x20) {
            jp_fail(p, "control character in string");
            goto bad;
        }
        if (c == '\\') {
            p->i++;
            if (p->i >= p->n) {
                jp_fail(p, "bad escape");
                goto bad;
            }
            unsigned char e = p->s[p->i++];
            switch (e) {
            case '"': plasm_buf_putc(&b, '"'); break;
            case '\\': plasm_buf_putc(&b, '\\'); break;
            case '/': plasm_buf_putc(&b, '/'); break;
            case 'b': plasm_buf_putc(&b, '\b'); break;
            case 'f': plasm_buf_putc(&b, '\f'); break;
            case 'n': plasm_buf_putc(&b, '\n'); break;
            case 'r': plasm_buf_putc(&b, '\r'); break;
            case 't': plasm_buf_putc(&b, '\t'); break;
            case 'u': {
                uint32_t u;
                if (!jp_u4(p, &u)) {
                    jp_fail(p, "bad \\u escape");
                    goto bad;
                }
                if (u >= 0xD800 && u <= 0xDBFF) {
                    uint32_t lo;
                    size_t save = p->i;
                    if (p->n - p->i >= 6 && p->s[p->i] == '\\' && p->s[p->i + 1] == 'u') {
                        p->i += 2;
                        if (jp_u4(p, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            p->i = save;
                            u = 0xFFFD;
                        }
                    } else {
                        u = 0xFFFD;
                    }
                } else if (u >= 0xDC00 && u <= 0xDFFF) {
                    u = 0xFFFD;
                }
                put_utf8(&b, u);
                break;
            }
            default:
                jp_fail(p, "bad escape");
                goto bad;
            }
            continue;
        }
        if (c >= 0x80) {
            uint32_t cp;
            size_t l = utf8_dec(p->s + p->i, p->n - p->i, &cp);
            if (!l) {
                jp_fail(p, "invalid UTF-8");
                goto bad;
            }
            plasm_buf_put(&b, p->s + p->i, l);
            p->i += l;
            continue;
        }
        plasm_buf_putc(&b, (char)c);
        p->i++;
    }
    {
        char *r = arena_alloc(p->d, b.n + 1);
        if (b.n)
            memcpy(r, b.p, b.n);
        r[b.n] = 0;
        *out = r;
        *outlen = b.n;
        plasm_buf_free(&b);
        return 1;
    }
bad:
    plasm_buf_free(&b);
    return 0;
}

/* Length of a JSON number literal at s[0..n), or 0. */
static size_t json_number_len(const unsigned char *s, size_t n) {
    size_t i = 0;
    if (i < n && s[i] == '-')
        i++;
    if (i >= n)
        return 0;
    if (s[i] == '0') {
        i++;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < n && s[i] >= '0' && s[i] <= '9')
            i++;
    } else {
        return 0;
    }
    if (i < n && s[i] == '.') {
        i++;
        size_t d = i;
        while (i < n && s[i] >= '0' && s[i] <= '9')
            i++;
        if (i == d)
            return 0;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        if (i < n && (s[i] == '+' || s[i] == '-'))
            i++;
        size_t d = i;
        while (i < n && s[i] >= '0' && s[i] <= '9')
            i++;
        if (i == d)
            return 0;
    }
    return i;
}

static PlasmJson *jp_value(JP *p);

static PlasmJson *jp_container(JP *p, int is_obj) {
    if (++p->depth > 512) {
        jp_fail(p, "nesting too deep");
        return NULL;
    }
    p->i++;
    size_t cap = 0, cnt = 0;
    PlasmJson **items = NULL;
    char **keys = NULL;
    size_t *klens = NULL;
    PlasmJson *v = NULL;
    jp_ws(p);
    if (p->i < p->n && p->s[p->i] == (is_obj ? '}' : ']')) {
        p->i++;
        goto done;
    }
    for (;;) {
        char *k = NULL;
        size_t kl = 0;
        jp_ws(p);
        if (is_obj) {
            if (p->i >= p->n || p->s[p->i] != '"') {
                jp_fail(p, "expected object key");
                goto bad;
            }
            if (!jp_string(p, &k, &kl))
                goto bad;
            jp_ws(p);
            if (p->i >= p->n || p->s[p->i] != ':') {
                jp_fail(p, "expected ':'");
                goto bad;
            }
            p->i++;
        }
        PlasmJson *it = jp_value(p);
        if (!it)
            goto bad;
        if (cnt == cap) {
            cap = cap ? cap * 2 : 8;
            PlasmJson **ni = realloc(items, cap * sizeof(*ni));
            if (!ni)
                oom();
            items = ni;
            if (is_obj) {
                char **nk = realloc(keys, cap * sizeof(*nk));
                size_t *nl = realloc(klens, cap * sizeof(*nl));
                if (!nk || !nl)
                    oom();
                keys = nk;
                klens = nl;
            }
        }
        items[cnt] = it;
        if (is_obj) {
            keys[cnt] = k;
            klens[cnt] = kl;
        }
        cnt++;
        jp_ws(p);
        if (p->i < p->n && p->s[p->i] == ',') {
            p->i++;
            continue;
        }
        if (p->i < p->n && p->s[p->i] == (is_obj ? '}' : ']')) {
            p->i++;
            break;
        }
        jp_fail(p, is_obj ? "expected ',' or '}'" : "expected ',' or ']'");
        goto bad;
    }
done:
    v = jp_node(p, is_obj ? PLASM_JSON_OBJECT : PLASM_JSON_ARRAY);
    v->n = cnt;
    if (cnt) {
        v->items = arena_alloc(p->d, cnt * sizeof(PlasmJson *));
        memcpy(v->items, items, cnt * sizeof(PlasmJson *));
        if (is_obj) {
            v->keys = arena_alloc(p->d, cnt * sizeof(char *));
            v->key_lens = arena_alloc(p->d, cnt * sizeof(size_t));
            memcpy(v->keys, keys, cnt * sizeof(char *));
            memcpy(v->key_lens, klens, cnt * sizeof(size_t));
        }
    }
bad:
    free(items);
    free(keys);
    free(klens);
    p->depth--;
    return v;
}

static PlasmJson *jp_value(JP *p) {
    jp_ws(p);
    if (p->i >= p->n) {
        jp_fail(p, "unexpected end");
        return NULL;
    }
    if (++p->values > p->max_values && p->max_values) {
        if (!p->failed && p->err && p->errn)
            snprintf(p->err, p->errn, "the request has more than %zu JSON values", p->max_values);
        p->failed = p->too_many = 1;
        return NULL;
    }
    unsigned char c = p->s[p->i];
    if (c == '{')
        return jp_container(p, 1);
    if (c == '[')
        return jp_container(p, 0);
    if (c == '"') {
        PlasmJson *v = jp_node(p, PLASM_JSON_STRING);
        if (!jp_string(p, &v->str, &v->len))
            return NULL;
        return v;
    }
    static const struct {
        const char *w;
        PlasmJsonType t;
    } lits[] = {{"true", PLASM_JSON_TRUE}, {"false", PLASM_JSON_FALSE}, {"null", PLASM_JSON_NULL}};
    for (size_t k = 0; k < 3; k++) {
        size_t l = strlen(lits[k].w);
        if (p->n - p->i >= l && memcmp(p->s + p->i, lits[k].w, l) == 0) {
            p->i += l;
            return jp_node(p, lits[k].t);
        }
    }
    size_t l = json_number_len(p->s + p->i, p->n - p->i);
    if (l) {
        PlasmJson *v = jp_node(p, PLASM_JSON_NUMBER);
        v->str = arena_alloc(p->d, l + 1);
        memcpy(v->str, p->s + p->i, l);
        v->str[l] = 0;
        v->len = l;
        p->i += l;
        return v;
    }
    jp_fail(p, "unexpected character");
    return NULL;
}

PlasmJsonDoc *plasm_json_parse(const char *s, size_t n, char *err, size_t errn) {
    return plasm_json_parse_max(s, n, 0, NULL, err, errn);
}

PlasmJsonDoc *plasm_json_parse_max(const char *s, size_t n, size_t max_values, int *too_many, char *err, size_t errn) {
    PlasmJsonDoc *d = calloc(1, sizeof(*d));
    if (!d)
        oom();
    JP p = {d, (const unsigned char *)s, n, 0, 0, err, errn, 0, 0, max_values, 0};
    if (too_many)
        *too_many = 0;
    if (err && errn)
        err[0] = 0;
    PlasmJson *v = jp_value(&p);
    if (v && !p.failed) {
        jp_ws(&p);
        if (p.i != n)
            jp_fail(&p, "trailing data");
    }
    if (!v || p.failed) {
        if (too_many)
            *too_many = p.too_many;
        plasm_json_free(d);
        return NULL;
    }
    d->root = v;
    d->values = p.values;
    return d;
}

size_t plasm_json_values(const PlasmJsonDoc *d) { return d ? d->values : 0; }

PlasmJson *plasm_json_root(PlasmJsonDoc *d) { return d ? d->root : NULL; }

void plasm_json_free(PlasmJsonDoc *d) {
    if (!d)
        return;
    ArenaBlk *b = d->blk;
    while (b) {
        ArenaBlk *nx = b->next;
        free(b);
        b = nx;
    }
    free(d);
}

const PlasmJson *plasm_json_get(const PlasmJson *obj, const char *key) {
    if (!obj || obj->type != PLASM_JSON_OBJECT)
        return NULL;
    size_t kl = strlen(key);
    for (size_t i = obj->n; i-- > 0;)
        if (obj->key_lens[i] == kl && memcmp(obj->keys[i], key, kl) == 0)
            return obj->items[i];
    return NULL;
}

int plasm_json_is_str(const PlasmJson *v, const char *s) {
    return v && v->type == PLASM_JSON_STRING && v->len == strlen(s) && memcmp(v->str, s, v->len) == 0;
}

/* A JSON number as Python's json.dumps writes it after json.loads (style 1, the template's view): integers
   keep their exact digits ("-0" is 0), anything with a fraction or exponent is a float written as repr() does:
   the shortest digits that read back as the same double (the closest such digits, ties to even), fixed
   notation for decimal exponents in [-4, 16), ".0" on whole values, "e+XX" / "e-XX" otherwise, Infinity past
   the double range: 1e3 -> 1000.0, 1.00 -> 1.0, 1E-5 -> 1e-05, 2**-24 -> 5.960464477539063e-08.
   The digits come from Ryu (Ulf Adams, "Ryu: fast float-to-string conversion", PLDI 2018), d2d with full
   tables: D2S_POW5_INV_SPLIT[i] = floor(2^(pow5bits(i) - 1 + 125) / 5^i) + 1 and D2S_POW5_SPLIT[i] =
   floor(5^i * 2^125 / 2^pow5bits(i)), as 128-bit {low, high} words. Constant time per value, no libc. */
static const uint64_t D2S_POW5_INV_SPLIT[342][2] = {
    {0x0000000000000001u, 0x2000000000000000u}, {0x999999999999999au, 0x1999999999999999u},
    {0x47ae147ae147ae15u, 0x147ae147ae147ae1u}, {0x6c8b4395810624deu, 0x10624dd2f1a9fbe7u},
    {0x7a786c226809d496u, 0x1a36e2eb1c432ca5u}, {0x61f9f01b866e43abu, 0x14f8b588e368f084u},
    {0xb4c7f34938583622u, 0x10c6f7a0b5ed8d36u}, {0x87a6520ec08d236au, 0x1ad7f29abcaf4857u},
    {0x9fb841a566d74f88u, 0x15798ee2308c39dfu}, {0xe62d01511f12a607u, 0x112e0be826d694b2u},
    {0xd6ae6881cb5109a4u, 0x1b7cdfd9d7bdbab7u}, {0xdef1ed34a2a73aeau, 0x15fd7fe17964955fu},
    {0x7f27f0f6e885c8bbu, 0x119799812dea1119u}, {0x650cb4be40d60df8u, 0x1c25c268497681c2u},
    {0xea70909833de7193u, 0x16849b86a12b9b01u}, {0x21f3a6e0297ec143u, 0x1203af9ee756159bu},
    {0x6985d7cd0f313537u, 0x1cd2b297d889bc2bu}, {0x2137dfd73f5a90f9u, 0x170ef54646d49689u},
    {0xe75fe645cc4873fau, 0x12725dd1d243aba0u}, {0xa5663d3c7a0d865du, 0x1d83c94fb6d2ac34u},
    {0x511e976394d79eb1u, 0x179ca10c9242235du}, {0xda7edf82dd794bc1u, 0x12e3b40a0e9b4f7du},
    {0x2a6498d1625bac68u, 0x1e392010175ee596u}, {0xeeb6e0a781e2f053u, 0x182db34012b25144u},
    {0x58924d52ce4f26a9u, 0x1357c299a88ea76au}, {0x27507bb7b07ea441u, 0x1ef2d0f5da7dd8aau},
    {0x52a6c95fc0655034u, 0x18c240c4aecb13bbu}, {0x0eebd44c99eaa690u, 0x13ce9a36f23c0fc9u},
    {0xb17953adc3110a80u, 0x1fb0f6be50601941u}, {0xc12ddc8b02740867u, 0x195a5efea6b34767u},
    {0x3424b06f3529a052u, 0x14484bfeebc29f86u}, {0x901d59f290ee19dbu, 0x1039d66589687f9eu},
    {0x4cfbc31db4b0295fu, 0x19f623d5a8a73297u}, {0x3d9635b15d59bab2u, 0x14c4e977ba1f5bacu},
    {0x97ab5e277de16228u, 0x109d8792fb4c4956u}, {0xf2abc9d8c9689d0du, 0x1a95a5b7f87a0ef0u},
    {0x5bbca17a3aba173eu, 0x154484932d2e725au}, {0xafca1ac82efb45cbu, 0x11039d428a8b8eaeu},
    {0xb2dcf7a6b1920945u, 0x1b38fb9daa78e44au}, {0xf57d92ebc141a104u, 0x15c72fb1552d836eu},
    {0xc46475896767b403u, 0x116c262777579c58u}, {0x6d6d88dbd8a5ecd2u, 0x1be03d0bf225c6f4u},
    {0x8abe071646eb23dbu, 0x164cfda3281e38c3u}, {0x6efe6c11d255b649u, 0x11d7314f534b609cu},
    {0xb197134fb6ef8a0eu, 0x1c8b821885456760u}, {0x27ac0f72f8bfa1a5u, 0x16d601ad376ab91au},
    {0xb95672c260994e1eu, 0x1244ce242c5560e1u}, {0xf5571e03cdc21695u, 0x1d3ae36d13bbce35u},
    {0x2aac18030b01ababu, 0x17624f8a762fd82bu}, {0xbbbce0026f348956u, 0x12b50c6ec4f31355u},
    {0x92c7ccd0b1eda889u, 0x1dee7a4ad4b81eefu}, {0xdbd30a408e57ba07u, 0x17f1fb6f10934bf2u},
    {0x7ca8d50071dfc806u, 0x1327fc58da0f6ff5u}, {0xfaa7bb33e9660cd6u, 0x1ea6608e29b24cbbu},
    {0x9552fc298784d711u, 0x18851a0b548ea3c9u}, {0xaaa8c9bad2d0ac0eu, 0x139dae6f76d88307u},
    {0xdddadc5e1e1aace3u, 0x1f62b0b257c0d1a5u}, {0x7e48b04b4b488a4fu, 0x191bc08eac9a4151u},
    {0xcb6d59d5d5d3a1d9u, 0x141633a556e1cddau}, {0x3c577b1177dc817bu, 0x1011c2eaabe7d7e2u},
    {0xc6f25e825960cf2au, 0x19b604aaaca62636u}, {0x6bf518684780a5bbu, 0x14919d5556eb51c5u},
    {0x232a79ed06008496u, 0x10747ddddf22a7d1u}, {0xd1dd8fe1a3340756u, 0x1a53fc9631d10c81u},
    {0xa7e4731ae8f66c45u, 0x150ffd44f4a73d34u}, {0x531d28e253f8569eu, 0x10d9976a5d52975du},
    {0xeb61db03b98d5762u, 0x1af5bf109550f22eu}, {0xbc4e48cfc7a445e8u, 0x159165a6ddda5b58u},
    {0x6371d3d96c836b20u, 0x11411e1f17e1e2adu}, {0x9f1c8628ad9f11cdu, 0x1b9b6364f3030448u},
    {0xe5b06b53be18db0bu, 0x1615e91d8f359d06u}, {0xeaf3890fcb4715a2u, 0x11ab20e472914a6bu},
    {0x44b8db4c7871bc37u, 0x1c45016d841baa46u}, {0x03c715d6c6c1635fu, 0x169d9abe03495505u},
    {0x3638de456bcde919u, 0x1217aefe69077737u}, {0x56c163a2461641c1u, 0x1cf2b1970e725858u},
    {0xdf011c81d1ab67ceu, 0x17288e1271f51379u}, {0x7f3416ce4155eca5u, 0x1286d80ec190dc61u},
    {0x6520247d3556476eu, 0x1da48ce468e7c702u}, {0xea801d30f7783925u, 0x17b6d71d20b96c01u},
    {0xbb99b0f3f92cfa84u, 0x12f8ac174d612334u}, {0x5f5c4e532847f739u, 0x1e5aacf215683854u},
    {0x7f7d0b75b9d32c2eu, 0x18488a5b44536043u}, {0x9930d5f7c7dc2358u, 0x136d3b7c36a919cfu},
    {0x8eb4898c72f9d226u, 0x1f152bf9f10e8fb2u}, {0x722a07a38f2e41b8u, 0x18ddbcc7f40ba628u},
    {0xc1bb394fa5be9afau, 0x13e497065cd61e86u}, {0x9c5ec2190930f7f6u, 0x1fd424d6faf030d7u},
    {0x49e56814075a5ff8u, 0x197683df2f268d79u}, {0x6e51201005e1e660u, 0x145ecfe5bf520ac7u},
    {0xf1da800cd181851au, 0x104bd984990e6f05u}, {0x4fc400148268d4f5u, 0x1a12f5a0f4e3e4d6u},
    {0xd96999aa01ed772bu, 0x14dbf7b3f71cb711u}, {0xadee1488018ac5bcu, 0x10aff95cc5b09274u},
    {0x497ceda668de092cu, 0x1ab328946f80ea54u}, {0x3aca57b853e4d424u, 0x155c2076bf9a5510u},
    {0x623b7960431d7683u, 0x1116805effaeaa73u}, {0x9d2bf566d1c8bd9eu, 0x1b5733cb32b110b8u},
    {0x7dbcc452416d647fu, 0x15df5ca28ef40d60u}, {0xcafd69db678ab6ccu, 0x117f7d4ed8c33de6u},
    {0xab2f0fc572778adfu, 0x1bff2ee48e052fd7u}, {0x88f273045b92d580u, 0x1665bf1d3e6a8cacu},
    {0xd3f528d049424466u, 0x11eaff4a98553d56u}, {0xb988414d4203a0a3u, 0x1cab3210f3bb9557u},
    {0x6139cdd76802e6e9u, 0x16ef5b40c2fc7779u}, {0xe761717920025254u, 0x125915cd68c9f92du},
    {0xa568b58e999d5086u, 0x1d5b561574765b7cu}, {0x5120913ee14aa6d2u, 0x177c44ddf6c515fdu},
    {0xa74d40ff1aa21f0eu, 0x12c9d0b1923744cau}, {0x0baece64f769cb4au, 0x1e0fb44f50586e11u},
    {0x3c8bd850c5ee3c3bu, 0x180c903f7379f1a7u}, {0xca0979da37f1c9c9u, 0x133d4032c2c7f485u},
    {0xa9a8c2f6bfe942dbu, 0x1ec866b79e0cba6fu}, {0x2153cf2bccba9be3u, 0x18a0522c7e709526u},
    {0x1aa9728970954982u, 0x13b374f06526ddb8u}, {0xf775840f1a88759du, 0x1f8587e7083e2f8cu},
    {0x5f9136727ba05e17u, 0x19379fec0698260au}, {0x1940f85b9619e4dfu, 0x142c7ff0054684d5u},
    {0xe100c6afab47ea4cu, 0x1023998cd1053710u}, {0xce67a44c453fdd47u, 0x19d28f47b4d524e7u},
    {0xd852e9d69dccb106u, 0x14a8729fc3ddb71fu}, {0x79dbee454b0a2738u, 0x1086c219697e2c19u},
    {0x295fe3a211a9d859u, 0x1a71368f0f30468fu}, {0xbab31c81a7bb137au, 0x15275ed8d8f36ba5u},
    {0x6228e39aec95a92fu, 0x10ec4be0ad8f8951u}, {0x9d0e38f7e0ef7517u, 0x1b13ac9aaf4c0ee8u},
    {0xb0d82d931a592a79u, 0x15a956e225d67253u}, {0x8d79be0f4847552eu, 0x11544581b7dec1dcu},
    {0x158f967eda0bbb7cu, 0x1bba08cf8c979c94u}, {0x77a611ff14d62f97u, 0x162e6d72d6dfb076u},
    {0xf951a7ff43de8c79u, 0x11bebdf578b2f391u}, {0xc21c3ffed2fdad8eu, 0x1c6463225ab7ec1cu},
    {0x01b0333242648ad8u, 0x16b6b5b5155ff017u}, {0x0159c28e9b83a246u, 0x122bc490dde659acu},
    {0xcef604175f3903a3u, 0x1d12d41afca3c2acu}, {0x725e69ac4c2d9c83u, 0x17424348ca1c9bbdu},
    {0xf5185489d68ae39cu, 0x129b69070816e2fdu}, {0xee8d540fbdab05c6u, 0x1dc574d80cf16b2fu},
    {0xbed77672fe226b05u, 0x17d12a4670c1228cu}, {0xff12c528cb4ebc04u, 0x130dbb6b8d674ed6u},
    {0xcb513b74787df9a0u, 0x1e7c5f127bd87e24u}, {0x090dc929f9fe614du, 0x18637f41fcad31b7u},
    {0xa0d7d42194cb810au, 0x1382cc34ca2427c5u}, {0x67bfb9cf5478ce77u, 0x1f37ad21436d0c6fu},
    {0x1fcc94a5dd2d71f9u, 0x18f9574dcf8a7059u}, {0x7fd6dd517dbdf4c7u, 0x13faac3e3fa1f37au},
    {0xffbe2ee8c92fee0bu, 0x1ff779fd329cb8c3u}, {0x6631bf20a0f324d6u, 0x1992c7fdc216fa36u},
    {0xb827cc1a1a5c1d78u, 0x14756ccb01abfb5eu}, {0x935309ae7b7ce460u, 0x105df0a267bcc918u},
    {0x1eeb42b0c594a099u, 0x1a2fe76a3f9474f4u}, {0xe58902270476e6e1u, 0x14f31f8832dd2a5cu},
    {0xb7a0ce859d2bebe7u, 0x10c27fa028b0eeb0u}, {0x59014a6f61dfdfd8u, 0x1ad0cc33744e4ab4u},
    {0xe0cdd525e7e64cadu, 0x1573d68f903ea229u}, {0x4d7177518651d6f1u, 0x11297872d9cbb4eeu},
    {0x7be8bee8d6e957e8u, 0x1b758d848fac54b0u}, {0xfcba3253df211320u, 0x15f7a46a0c89dd59u},
    {0x63c8284318e74280u, 0x1192e9ee706e4aaeu}, {0x060d0d3827d86a66u, 0x1c1e43171a4a1117u},
    {0x6b3da42cecad21ebu, 0x167e9c127b6e7412u}, {0x88fe1cf0bd574e56u, 0x11fee341fc585cdbu},
    {0x419694b462254a23u, 0x1ccb0536608d615fu}, {0x67abaa29e81dd4e9u, 0x1708d0f84d3de77fu},
    {0xb95621bb2017dd87u, 0x126d73f9d764b932u}, {0xc223692b668c95a5u, 0x1d7becc2f23ac1eau},
    {0xce82ba891ed6de1du, 0x179657025b6234bbu}, {0xa53562074bdf1818u, 0x12deac01e2b4f6fcu},
    {0x3b889cd87964f359u, 0x1e3113363787f194u}, {0xfc6d4a46c783f5e1u, 0x18274291c6065adcu},
    {0x30576e9f06032b1au, 0x13529ba7d19eaf17u}, {0x1a257dcb3cd1de90u, 0x1eea92a61c311825u},
    {0x481dfe3c30a7e540u, 0x18bba884e35a79b7u}, {0xd34b31c9c0865100u, 0x13c9539d82aec7c5u},
    {0x5211e942cda3b4cdu, 0x1fa885c8d117a609u}, {0x74db21023e1c90a4u, 0x19539e3a40dfb807u},
    {0xf715b401cb4a0d50u, 0x1442e4fb67196005u}, {0xf8de299b09080aa7u, 0x103583fc527ab337u},
    {0x8e304291a80cddd7u, 0x19ef3993b72ab859u}, {0x3e8d020e200a4b13u, 0x14bf6142f8eef9e1u},
    {0x653d9b3e80083c0fu, 0x10991a9bfa58c7e7u}, {0x6ec8f864000d2ce4u, 0x1a8e90f9908e0ca5u},
    {0x8bd3f9e999a423eau, 0x153eda614071a3b7u}, {0x3ca994bae1501cbbu, 0x10ff151a99f482f9u},
    {0xc775bac49bb3612bu, 0x1b31bb5dc320d18eu}, {0xd2c4956a16291a89u, 0x15c162b168e70e0bu},
    {0xdbd0778811ba7ba1u, 0x11678227871f3e6fu}, {0x2c80bf401c5d929bu, 0x1bd8d03f3e9863e6u},
    {0xbd33cc3349e47549u, 0x16470cff6546b651u}, {0xca8fd68f6e505dd4u, 0x11d270cc51055ea7u},
    {0x4419574be3b3c953u, 0x1c83e7ad4e6efdd9u}, {0x0347790982f63aa9u, 0x16cfec8aa52597e1u},
    {0xcf6c60d468c4fbbau, 0x123ff06eea847980u}, {0xe57a34870e07f92au, 0x1d331a4b10d3f59au},
    {0x512e906c0b399422u, 0x175c1508da432ae2u}, {0xda8ba6bcd5c7a9b5u, 0x12b010d3e1cf5581u},
    {0x90df712e22d90f87u, 0x1de6815302e5559cu}, {0xda4c5a8b4f140c6cu, 0x17eb9aa8cf1dde16u},
    {0xaea37ba2a5a9a38au, 0x1322e220a5b17e78u}, {0x7dd25f6aa2a905a9u, 0x1e9e369aa2b59727u},
    {0x97db7f888220d154u, 0x187e92154ef7ac1fu}, {0x797c6606ce80a777u, 0x139874ddd8c6234cu},
    {0x8f2d700ae4010bf1u, 0x1f5a549627a36badu}, {0x0c2459a25000d65au, 0x191510781fb5efbeu},
    {0x701d1481d99a4515u, 0x1410d9f9b2f7f2feu}, {0xc017439b147b6a77u, 0x100d7b2e28c65bfeu},
    {0xccf205c4ed9243f2u, 0x19af2b7d0e0a2ccau}, {0x0a5b37d0be0e9cc2u, 0x148c22ca71a1bd6fu},
    {0x0848f973cb3ee3ceu, 0x10701bd527b4978cu}, {0xda0e5bec78649fb0u, 0x1a4cf9550c5425acu},
    {0x7b3eaff060507fc0u, 0x150a6110d6a9b7bdu}, {0x95cbbff380406633u, 0x10d51a73deee2c97u},
    {0xefac665266cd7052u, 0x1aee90b964b04758u}, {0x2623850eb8a459dbu, 0x158ba6fab6f36c47u},
    {0x1e82d0d893b6ae49u, 0x113c85955f29236cu}, {0xfd9e1af41f8ab075u, 0x1b9408eefea838acu},
    {0x97b1af29b2d559f7u, 0x16100725988693bdu}, {0xac8e25baf5777b2cu, 0x11a66c1e139edc97u},
    {0x7a7d092b2258c513u, 0x1c3d79c9b8fe2dbfu}, {0x61fda0ef4ead6a76u, 0x169794a160cb57ccu},
    {0xe7fe1a590bbdeec5u, 0x1212dd4de7091309u}, {0xa6635d5b45fcb13au, 0x1ceafbafd80e84dcu},
    {0x851c4aaf6b308dc8u, 0x172262f3133ed0b0u}, {0xd0e36ef2bc26d7d4u, 0x1281e8c275cbda26u},
    {0xb49f17eac6a48c86u, 0x1d9ca79d894629d7u}, {0x2a18dfef0550706bu, 0x17b08617a104ee46u},
    {0x54e0b3259dd9f389u, 0x12f39e794d9d8b6bu}, {0x87cdeb6f62f65274u, 0x1e5297287c2f4578u},
    {0xd30b22bf825ea85du, 0x18421286c9bf6ac6u}, {0x0f3c1bcc684bb9e4u, 0x13680ed23aff889fu},
    {0x18602c7a4079296du, 0x1f0ce4839198da98u}, {0x46b356c833942124u, 0x18d71d360e13e213u},
    {0x388f78a029434db6u, 0x13df4a91a4dcb4dcu}, {0x5a7f2766a86baf8au, 0x1fcbaa82a1612160u},
    {0x153285ebb9efbfa2u, 0x196fbb9bb44db44du}, {0xaa8ed189618c994eu, 0x145962e2f6a4903du},
    {0xeed8a7a11ad6e10cu, 0x1047824f2bb6d9cau}, {0x7e27729b5e249b45u, 0x1a0c03b1df8af611u},
    {0xfe85f549181d4904u, 0x14d6695b193bf80du}, {0xcb9e5dd4134aa0d0u, 0x10ab877c142ff9a4u},
    {0xdf63c9535211014du, 0x1aac0bf9b9e65c3au}, {0x191ca10f74da6771u, 0x15566ffafb1eb02fu},
    {0xadb080d92a4852c1u, 0x1111f32f2f4bc025u}, {0x15e7348eaa0d5134u, 0x1b4feb7eb212cd09u},
    {0xab1f5d3eee710dc4u, 0x15d98932280f0a6du}, {0xbc1917658b8da49du, 0x117ad428200c0857u},
    {0x2cf4f23c127c3a94u, 0x1bf7b9d9cce00d59u}, {0xf0c3f4fcdb969543u, 0x165fc7e170b33de0u},
    {0x5a365d9716121103u, 0x11e6398126f5cb1au}, {0x9056fc24f01ce804u, 0x1ca38f350b22de90u},
    {0xd9df301d8ce3ecd0u, 0x16e93f5da2824ba6u}, {0xe17f59b13d8323dau, 0x125432b14ecea2ebu},
    {0x68cbc2b52f38395cu, 0x1d53844ee47dd179u}, {0x53d6355dbf602de3u, 0x177603725064a794u},
    {0xa9782ab165e68b1cu, 0x12c4cf8ea6b6ec76u}, {0x0f26aab56fd744fau, 0x1e07b27dd78b13f1u},
    {0x3f52222abfdf6a62u, 0x18062864ac6f4327u}, {0x65db4e88997f884eu, 0x1338205089f29c1fu},
    {0x6fc54a7428cc0d4au, 0x1ec033b40fea9365u}, {0x596aa1f68709a43bu, 0x1899c2f673220f84u},
    {0xadeee7f86c07b696u, 0x13ae3591f5b4d936u}, {0x497e3ff3e00c5756u, 0x1f7d228322baf524u},
    {0xd464fff64cd6ac45u, 0x1930e868e89590e9u}, {0x4383fff83d7889d1u, 0x14272053ed4473eeu},
    {0xcf9cccc69793a174u, 0x101f4d0ff1038ff1u}, {0x7f6147a425b90252u, 0x19cbae7fe805b31cu},
    {0xcc4dd2e9b7c7350fu, 0x14a2f1ffecd15c16u}, {0x3d0b0f215fd290d9u, 0x10825b3323dab012u},
    {0x61ab4b689950e7c1u, 0x1a6a2b85062ab350u}, {0x4e22a2ba1440b967u, 0x1521bc6a6b555c40u},
    {0x0b4ee894dd009453u, 0x10e7c9eebc4449cdu}, {0x1217da87c800ed51u, 0x1b0c764ac6d3a948u},
    {0xdb46486ca000bddau, 0x15a391d56bdc876cu}, {0x490506bd4ccd64afu, 0x114fa7ddefe39f8au},
    {0xa8080ac87ae23ab1u, 0x1bb2a62fe638ff43u}, {0x5339a239fbe82ef4u, 0x162884f31e93ff69u},
    {0x75c7b4fb2fecf25du, 0x11ba03f5b20fff87u}, {0x22d92191e647ea2eu, 0x1c5cd322b67fff3fu},
    {0xb57a8141850654f2u, 0x16b0a8e891ffff65u}, {0xc4620101373843f5u, 0x1226ed86db3332b7u},
    {0x3a366801f1f39feeu, 0x1d0b15a491eb8459u}, {0xfb5eb99b27f6198bu, 0x173c115074bc69e0u},
    {0x2f7efae2865e7ad6u, 0x129674405d6387e7u}, {0xe597f7d0d6fd9156u, 0x1dbd86cd6238d971u},
    {0x8479930d78cadaabu, 0x17cad23de82d7ac1u}, {0xd06142712d6f1556u, 0x1308a831868ac89au},
    {0x4d686a4eaf182222u, 0x1e74404f3daada91u}, {0xa453883ef279b4e8u, 0x185d003f6488aedau},
    {0xe9dc6cff28615d87u, 0x137d99cc506d58aeu}, {0xa960ae650d6895a4u, 0x1f2f5c7a1a488de4u},
    {0xbab3beb73ded4483u, 0x18f2b061aea07183u}, {0x2ef6322c318a9d36u, 0x13f559e7bee6c136u},
    {0xe4bd1d13827761f0u, 0x1feef63f97d79b89u}, {0x83ca7da9352c4e5au, 0x198bf832dfdfafa1u},
    {0x9ca1fe20f756a515u, 0x146ff9c24cb2f2e7u}, {0x4a1b31b3f9121daau, 0x1059949b708f28b9u},
    {0x435eb5ecc1b695ddu, 0x1a28edc580e50df5u}, {0x35e55e57015ede4au, 0x14ed8b04671da4c4u},
    {0xc4b77eac0118b1d5u, 0x10be08d0527e1d69u}, {0xa12597799b5ab622u, 0x1ac9a7b3b7302f0fu},
    {0x4db7ac6149155e81u, 0x156e1fc2f8f358d9u}, {0xd7c6238107444b9bu, 0x1124e63593f5e0adu},
    {0x593d059b3ed3ac2bu, 0x1b6e3d2286563449u}, {0xe0fd9e15cbdc89bcu, 0x15f1ca820511c36du},
    {0xb3fe18116fe3a163u, 0x118e3b9b37416924u}, {0x866359b57fd29bd1u, 0x1c16c5c525357507u},
    {0xd1e91491330ee30eu, 0x16789e3750f790d2u}, {0x74ba76da8f3f1c0bu, 0x11fa182c40c60d75u},
    {0xedf72490e531c678u, 0x1cc359e067a348bbu}, {0x8b2c1d40b75b052du, 0x1702ae4d1fb5d3c9u},
    {0x6f567dcd5f7c0424u, 0x12688b70e62b0fd4u}, {0x7ef0c94898c66d06u, 0x1d74124e3d11b2edu},
    {0x98c0a106e09ebd9fu, 0x17900ea4fda7c257u}, {0x470080d24d4bcae6u, 0x12d9a550caec9b79u},
    {0xd800ce1d487944a2u, 0x1e29088144adc58eu}, {0x1333d8176d2dd082u, 0x1820d39a9d57d13fu},
    {0xa8f646792424a6ceu, 0x134d76154aaca765u}, {0x74bd3d8ea03aa47du, 0x1ee25688777aa56fu},
    {0x5d64313ee6955064u, 0x18b51206c5fbb78cu}, {0x4ab68dcbebaaa6b7u, 0x13c40e6bd1962c70u},
    {0x1124161312aaa457u, 0x1fa01712e8f0471au}, {0xda8344dc0eeee9dfu, 0x194cdf4253f36c14u},
    {0xe2029d7cd8bf2180u, 0x143d7f6843292343u}, {0x4e687dfd7a328133u, 0x103132b9cf541c36u},
    {0x4a40c9959050ceb8u, 0x19e851294bb9c6bdu}, {0x0833d477a6a70bc6u, 0x14b9da876fc7d231u},
    {0xa02976c61eec096bu, 0x1094aed2bfd30e8du}, {0x004257a364acdbdfu, 0x1a877e1dffb81749u},
    {0xcd01dfb5ea23e319u, 0x153931b1996012a0u}, {0x70ce4c91881cb5aeu, 0x10fa8e27ade6754du},
    {0x1ae3adb5a69455e2u, 0x1b2a7d0c4970bbafu}, {0x7be957c4854377e8u, 0x15bb973d078d62f2u},
    {0xc987796a0435f987u, 0x1162df64060ab58eu}, {0x75a58f1006bcc271u, 0x1bd1656cd67788e4u},
    {0xf7b7a5a66bca3527u, 0x16411df0ab92d3e9u}, {0x5fc61e1ebca1c41fu, 0x11cdb18d560f0feeu},
    {0xffa363646102d365u, 0x1c7c4f4889b1b316u}, {0x32e91c504d9bdc51u, 0x16c9d906d48e28dfu},
    {0x8f20e37371497d0eu, 0x123b140576d820b2u}, {0x7e9b0585820f2e7cu, 0x1d2b533bf159cdeau},
    {0xcbaf379e01a5becau, 0x1755dc2ff447d7eeu}, {0x0958f94b348498a1u, 0x12ab168cc36cacbfu},
};

static const uint64_t D2S_POW5_SPLIT[326][2] = {
    {0x0000000000000000u, 0x1000000000000000u}, {0x0000000000000000u, 0x1400000000000000u},
    {0x0000000000000000u, 0x1900000000000000u}, {0x0000000000000000u, 0x1f40000000000000u},
    {0x0000000000000000u, 0x1388000000000000u}, {0x0000000000000000u, 0x186a000000000000u},
    {0x0000000000000000u, 0x1e84800000000000u}, {0x0000000000000000u, 0x1312d00000000000u},
    {0x0000000000000000u, 0x17d7840000000000u}, {0x0000000000000000u, 0x1dcd650000000000u},
    {0x0000000000000000u, 0x12a05f2000000000u}, {0x0000000000000000u, 0x174876e800000000u},
    {0x0000000000000000u, 0x1d1a94a200000000u}, {0x0000000000000000u, 0x12309ce540000000u},
    {0x0000000000000000u, 0x16bcc41e90000000u}, {0x0000000000000000u, 0x1c6bf52634000000u},
    {0x0000000000000000u, 0x11c37937e0800000u}, {0x0000000000000000u, 0x16345785d8a00000u},
    {0x0000000000000000u, 0x1bc16d674ec80000u}, {0x0000000000000000u, 0x1158e460913d0000u},
    {0x0000000000000000u, 0x15af1d78b58c4000u}, {0x0000000000000000u, 0x1b1ae4d6e2ef5000u},
    {0x0000000000000000u, 0x10f0cf064dd59200u}, {0x0000000000000000u, 0x152d02c7e14af680u},
    {0x0000000000000000u, 0x1a784379d99db420u}, {0x0000000000000000u, 0x108b2a2c28029094u},
    {0x0000000000000000u, 0x14adf4b7320334b9u}, {0x4000000000000000u, 0x19d971e4fe8401e7u},
    {0x8800000000000000u, 0x1027e72f1f128130u}, {0xaa00000000000000u, 0x1431e0fae6d7217cu},
    {0xd480000000000000u, 0x193e5939a08ce9dbu}, {0xc9a0000000000000u, 0x1f8def8808b02452u},
    {0xbe04000000000000u, 0x13b8b5b5056e16b3u}, {0xad85000000000000u, 0x18a6e32246c99c60u},
    {0xd8e6400000000000u, 0x1ed09bead87c0378u}, {0x878fe80000000000u, 0x13426172c74d822bu},
    {0x6973e20000000000u, 0x1812f9cf7920e2b6u}, {0x03d0da8000000000u, 0x1e17b84357691b64u},
    {0x8262889000000000u, 0x12ced32a16a1b11eu}, {0x22fb2ab400000000u, 0x178287f49c4a1d66u},
    {0xabb9f56100000000u, 0x1d6329f1c35ca4bfu}, {0xcb54395ca0000000u, 0x125dfa371a19e6f7u},
    {0xbe2947b3c8000000u, 0x16f578c4e0a060b5u}, {0x2db399a0ba000000u, 0x1cb2d6f618c878e3u},
    {0xfc90400474400000u, 0x11efc659cf7d4b8du}, {0x7bb4500591500000u, 0x166bb7f0435c9e71u},
    {0xdaa16406f5a40000u, 0x1c06a5ec5433c60du}, {0xa8a4de8459868000u, 0x118427b3b4a05bc8u},
    {0xd2ce16256fe82000u, 0x15e531a0a1c872bau}, {0x87819baecbe22800u, 0x1b5e7e08ca3a8f69u},
    {0xf4b1014d3f6d5900u, 0x111b0ec57e6499a1u}, {0x71dd41a08f48af40u, 0x1561d276ddfdc00au},
    {0x0e549208b31adb10u, 0x1aba4714957d300du}, {0x28f4db456ff0c8eau, 0x10b46c6cdd6e3e08u},
    {0x33321216cbecfb24u, 0x14e1878814c9cd8au}, {0xbffe969c7ee839edu, 0x1a19e96a19fc40ecu},
    {0xf7ff1e21cf512434u, 0x105031e2503da893u}, {0xf5fee5aa43256d41u, 0x14643e5ae44d12b8u},
    {0x337e9f14d3eec892u, 0x197d4df19d605767u}, {0x005e46da08ea7ab6u, 0x1fdca16e04b86d41u},
    {0xa03aec4845928cb2u, 0x13e9e4e4c2f34448u}, {0xc849a75a56f72fdeu, 0x18e45e1df3b0155au},
    {0x7a5c1130ecb4fbd6u, 0x1f1d75a5709c1ab1u}, {0xec798abe93f11d65u, 0x13726987666190aeu},
    {0xa797ed6e38ed64bfu, 0x184f03e93ff9f4dau}, {0x517de8c9c728bdefu, 0x1e62c4e38ff87211u},
    {0xd2eeb17e1c7976b5u, 0x12fdbb0e39fb474au}, {0x87aa5ddda397d462u, 0x17bd29d1c87a191du},
    {0xe994f5550c7dc97bu, 0x1dac74463a989f64u}, {0x11fd195527ce9dedu, 0x128bc8abe49f639fu},
    {0xd67c5faa71c24568u, 0x172ebad6ddc73c86u}, {0x8c1b77950e32d6c2u, 0x1cfa698c95390ba8u},
    {0x57912abd28dfc639u, 0x121c81f7dd43a749u}, {0xad75756c7317b7c8u, 0x16a3a275d494911bu},
    {0x98d2d2c78fdda5bau, 0x1c4c8b1349b9b562u}, {0x9f83c3bcb9ea8794u, 0x11afd6ec0e14115du},
    {0x0764b4abe8652979u, 0x161bcca7119915b5u}, {0x493de1d6e27e73d7u, 0x1ba2bfd0d5ff5b22u},
    {0x6dc6ad264d8f0866u, 0x1145b7e285bf98f5u}, {0xc938586fe0f2ca80u, 0x159725db272f7f32u},
    {0x7b866e8bd92f7d20u, 0x1afcef51f0fb5effu}, {0xad34051767bdae34u, 0x10de1593369d1b5fu},
    {0x9881065d41ad19c1u, 0x15159af804446237u}, {0x7ea147f492186032u, 0x1a5b01b605557ac5u},
    {0x6f24ccf8db4f3c1fu, 0x1078e111c3556cbbu}, {0x4aee003712230b27u, 0x14971956342ac7eau},
    {0xdda98044d6abcdf0u, 0x19bcdfabc13579e4u}, {0x0a89f02b062b60b6u, 0x10160bcb58c16c2fu},
    {0xcd2c6c35c7b638e4u, 0x141b8ebe2ef1c73au}, {0x8077874339a3c71du, 0x1922726dbaae3909u},
    {0xe0956914080cb8e4u, 0x1f6b0f092959c74bu}, {0x6c5d61ac8507f38eu, 0x13a2e965b9d81c8fu},
    {0x4774ba17a649f072u, 0x188ba3bf284e23b3u}, {0x1951e89d8fdc6c8fu, 0x1eae8caef261aca0u},
    {0x0fd3316279e9c3d9u, 0x132d17ed577d0be4u}, {0x13c7fdbb186434cfu, 0x17f85de8ad5c4eddu},
    {0x58b9fd29de7d4203u, 0x1df67562d8b36294u}, {0xb7743e3a2b0e4942u, 0x12ba095dc7701d9cu},
    {0xe5514dc8b5d1db92u, 0x17688bb5394c2503u}, {0xdea5a13ae3465277u, 0x1d42aea2879f2e44u},
    {0x0b2784c4ce0bf38au, 0x1249ad2594c37cebu}, {0xcdf165f6018ef06du, 0x16dc186ef9f45c25u},
    {0x416dbf7381f2ac88u, 0x1c931e8ab871732fu}, {0x88e497a83137abd5u, 0x11dbf316b346e7fdu},
    {0xeb1dbd923d8596cau, 0x1652efdc6018a1fcu}, {0x25e52cf6cce6fc7du, 0x1be7abd3781eca7cu},
    {0x97af3c1a40105dceu, 0x1170cb642b133e8du}, {0xfd9b0b20d0147542u, 0x15ccfe3d35d80e30u},
    {0x3d01cde904199292u, 0x1b403dcc834e11bdu}, {0x462120b1a28ffb9bu, 0x1108269fd210cb16u},
    {0xd7a968de0b33fa82u, 0x154a3047c694fddbu}, {0xcd93c3158e00f923u, 0x1a9cbc59b83a3d52u},
    {0xc07c59ed78c09bb6u, 0x10a1f5b813246653u}, {0xb09b7068d6f0c2a3u, 0x14ca732617ed7fe8u},
    {0xdcc24c830cacf34cu, 0x19fd0fef9de8dfe2u}, {0xc9f96fd1e7ec180fu, 0x103e29f5c2b18bedu},
    {0x3c77cbc661e71e13u, 0x144db473335deee9u}, {0x8b95beb7fa60e598u, 0x1961219000356aa3u},
    {0x6e7b2e65f8f91efeu, 0x1fb969f40042c54cu}, {0xc50cfcffbb9bb35fu, 0x13d3e2388029bb4fu},
    {0xb6503c3faa82a037u, 0x18c8dac6a0342a23u}, {0xa3e44b4f95234844u, 0x1efb1178484134acu},
    {0xe66eaf11bd360d2bu, 0x135ceaeb2d28c0ebu}, {0xe00a5ad62c839075u, 0x183425a5f872f126u},
    {0x980cf18bb7a47493u, 0x1e412f0f768fad70u}, {0x5f0816f752c6c8dcu, 0x12e8bd69aa19cc66u},
    {0xf6ca1cb527787b13u, 0x17a2ecc414a03f7fu}, {0xf47ca3e2715699d7u, 0x1d8ba7f519c84f5fu},
    {0xf8cde66d86d62026u, 0x127748f9301d319bu}, {0xf7016008e88ba830u, 0x17151b377c247e02u},
    {0xb4c1b80b22ae923cu, 0x1cda62055b2d9d83u}, {0x50f91306f5ad1b65u, 0x12087d4358fc8272u},
    {0xe53757c8b318623fu, 0x168a9c942f3ba30eu}, {0x9e852dbadfde7acfu, 0x1c2d43b93b0a8bd2u},
    {0xa3133c94cbeb0cc1u, 0x119c4a53c4e69763u}, {0x8bd80bb9fee5cff1u, 0x16035ce8b6203d3cu},
    {0xaece0ea87e9f43eeu, 0x1b843422e3a84c8bu}, {0x4d40c9294f238a75u, 0x1132a095ce492fd7u},
    {0x2090fb73a2ec6d12u, 0x157f48bb41db7bcdu}, {0x68b53a508ba78856u, 0x1adf1aea12525ac0u},
    {0x417144725748b536u, 0x10cb70d24b7378b8u}, {0x51cd958eed1ae283u, 0x14fe4d06de5056e6u},
    {0xe640faf2a8619b24u, 0x1a3de04895e46c9fu}, {0xefe89cd7a93d00f7u, 0x1066ac2d5daec3e3u},
    {0xebe2c40d938c4134u, 0x14805738b51a74dcu}, {0x26db7510f86f5181u, 0x19a06d06e2611214u},
    {0x9849292a9b4592f1u, 0x100444244d7cab4cu}, {0xbe5b73754216f7adu, 0x1405552d60dbd61fu},
    {0xadf25052929cb598u, 0x1906aa78b912cba7u}, {0x996ee4673743e2ffu, 0x1f485516e7577e91u},
    {0xffe54ec0828a6ddfu, 0x138d352e5096af1au}, {0xbfdea270a32d0957u, 0x18708279e4bc5ae1u},
    {0x2fd64b0ccbf84badu, 0x1e8ca3185deb719au}, {0x5de5eee7ff7b2f4cu, 0x1317e5ef3ab32700u},
    {0x755f6aa1ff59fb1fu, 0x17dddf6b095ff0c0u}, {0x92b7454a7f3079e7u, 0x1dd55745cbb7ecf0u},
    {0x5bb28b4e8f7e4c30u, 0x12a5568b9f52f416u}, {0xf29f2e22335ddf3cu, 0x174eac2e8727b11bu},
    {0xef46f9aac035570bu, 0x1d22573a28f19d62u}, {0xd58c5c0ab8215667u, 0x123576845997025du},
    {0x4aef730d6629ac01u, 0x16c2d4256ffcc2f5u}, {0x9dab4fd0bfb41701u, 0x1c73892ecbfbf3b2u},
    {0xa28b11e277d08e60u, 0x11c835bd3f7d784fu}, {0x8b2dd65b15c4b1f9u, 0x163a432c8f5cd663u},
    {0x6df94bf1db35de77u, 0x1bc8d3f7b3340bfcu}, {0xc4bbcf772901ab0au, 0x115d847ad000877du},
    {0x35eac354f34215cdu, 0x15b4e5998400a95du}, {0x8365742a30129b40u, 0x1b221effe500d3b4u},
    {0xd21f689a5e0ba108u, 0x10f5535fef208450u}, {0x06a742c0f58e894au, 0x1532a837eae8a565u},
    {0x4851137132f22b9du, 0x1a7f5245e5a2cebeu}, {0xed32ac26bfd75b42u, 0x108f936baf85c136u},
    {0xa87f57306fcd3212u, 0x14b378469b673184u}, {0xd29f2cfc8bc07e97u, 0x19e056584240fde5u},
    {0xa3a37c1dd7584f1eu, 0x102c35f729689eafu}, {0x8c8c5b254d2e62e6u, 0x14374374f3c2c65bu},
    {0x6faf71eea079fb9fu, 0x1945145230b377f2u}, {0x0b9b4e6a48987a87u, 0x1f965966bce055efu},
    {0x674111026d5f4c94u, 0x13bdf7e0360c35b5u}, {0xc111554308b71fbau, 0x18ad75d8438f4322u},
    {0x7155aa93cae4e7a8u, 0x1ed8d34e547313ebu}, {0x26d58a9c5ecf10c9u, 0x13478410f4c7ec73u},
    {0xf08aed437682d4fbu, 0x1819651531f9e78fu}, {0xecada89454238a3au, 0x1e1fbe5a7e786173u},
    {0x73ec895cb4963664u, 0x12d3d6f88f0b3ce8u}, {0x90e7abb3e1bbc3fdu, 0x1788ccb6b2ce0c22u},
    {0x352196a0da2ab4fdu, 0x1d6affe45f818f2bu}, {0x0134fe24885ab11eu, 0x1262dfeebbb0f97bu},
    {0xc1823dadaa715d65u, 0x16fb97ea6a9d37d9u}, {0x31e2cd19150db4bfu, 0x1cba7de5054485d0u},
    {0x1f2dc02fad2890f7u, 0x11f48eaf234ad3a2u}, {0xa6f9303b9872b535u, 0x1671b25aec1d888au},
    {0x50b77c4a7e8f6282u, 0x1c0e1ef1a724eaadu}, {0x5272adae8f199d91u, 0x1188d357087712acu},
    {0x670f591a32e004f6u, 0x15eb082cca94d757u}, {0x40d32f60bf980633u, 0x1b65ca37fd3a0d2du},
    {0x4883fd9c77bf03e0u, 0x111f9e62fe44483cu}, {0x5aa4fd0395aec4d8u, 0x156785fbbdd55a4bu},
    {0x314e3c447b1a760eu, 0x1ac1677aad4ab0deu}, {0xded0e5aaccf089c9u, 0x10b8e0acac4eae8au},
    {0x96851f15802cac3bu, 0x14e718d7d7625a2du}, {0xfc2666dae037d74au, 0x1a20df0dcd3af0b8u},
    {0x9d980048cc22e68eu, 0x10548b68a044d673u}, {0x84fe005aff2ba032u, 0x1469ae42c8560c10u},
    {0xa63d8071bef6883eu, 0x198419d37a6b8f14u}, {0xcfcce08e2eb42a4eu, 0x1fe52048590672d9u},
    {0x21e00c58dd309a70u, 0x13ef342d37a407c8u}, {0x2a580f6f147cc10du, 0x18eb0138858d09bau},
    {0xb4ee134ad99bf150u, 0x1f25c186a6f04c28u}, {0x7114cc0ec80176d2u, 0x137798f428562f99u},
    {0xcd59ff127a01d486u, 0x18557f31326bbb7fu}, {0xc0b07ed7188249a8u, 0x1e6adefd7f06aa5fu},
    {0xd86e4f466f516e09u, 0x1302cb5e6f642a7bu}, {0xce89e3180b25c98bu, 0x17c37e360b3d351au},
    {0x822c5bde0def3beeu, 0x1db45dc38e0c8261u}, {0xf15bb96ac8b58575u, 0x1290ba9a38c7d17cu},
    {0x2db2a7c57ae2e6d2u, 0x1734e940c6f9c5dcu}, {0x391f51b6d99ba086u, 0x1d022390f8b83753u},
    {0x03b3931248014454u, 0x1221563a9b732294u}, {0x04a077d6da019569u, 0x16a9abc9424feb39u},
    {0x45c895cc9081fac3u, 0x1c5416bb92e3e607u}, {0x8b9d5d9fda513cbau, 0x11b48e353bce6fc4u},
    {0xae84b507d0e58be8u, 0x1621b1c28ac20bb5u}, {0x1a25e249c51eeee3u, 0x1baa1e332d728ea3u},
    {0xf057ad6e1b33554du, 0x114a52dffc679925u}, {0x6c6d98c9a2002aa1u, 0x159ce797fb817f6fu},
    {0x4788fefc0a803549u, 0x1b04217dfa61df4bu}, {0x0cb59f5d8690214eu, 0x10e294eebc7d2b8fu},
    {0xcfe30734e83429a1u, 0x151b3a2a6b9c7672u}, {0x83dbc9022241340au, 0x1a6208b50683940fu},
    {0xb2695da15568c086u, 0x107d457124123c89u}, {0x1f03b509aac2f0a7u, 0x149c96cd6d16cbacu},
    {0x26c4a24c1573acd1u, 0x19c3bc80c85c7e97u}, {0x783ae56f8d684c03u, 0x101a55d07d39cf1eu},
    {0x16499ecb70c25f03u, 0x1420eb449c8842e6u}, {0x9bdc067e4cf2f6c4u, 0x19292615c3aa539fu},
    {0x82d3081de02fb476u, 0x1f736f9b3494e887u}, {0xb1c3e512ac1dd0c9u, 0x13a825c100dd1154u},
    {0xde34de57572544fcu, 0x18922f31411455a9u}, {0x55c215ed2cee963bu, 0x1eb6bafd91596b14u},
    {0xb5994db43c151de5u, 0x133234de7ad7e2ecu}, {0xe2ffa1214b1a655eu, 0x17fec216198ddba7u},
    {0xdbbf89699de0feb6u, 0x1dfe729b9ff15291u}, {0x2957b5e202ac9f31u, 0x12bf07a143f6d39bu},
    {0xf3ada35a8357c6feu, 0x176ec98994f48881u}, {0x70990c31242db8bdu, 0x1d4a7bebfa31aaa2u},
    {0x865fa79eb69c9376u, 0x124e8d737c5f0aa5u}, {0xe7f791866443b854u, 0x16e230d05b76cd4eu},
    {0xa1f575e7fd54a669u, 0x1c9abd04725480a2u}, {0xa53969b0fe54e801u, 0x11e0b622c774d065u},
    {0x0e87c41d3dea2202u, 0x1658e3ab7952047fu}, {0xd229b5248d64aa82u, 0x1bef1c9657a6859eu},
    {0x435a1136d85eea91u, 0x117571ddf6c81383u}, {0x143095848e76a536u, 0x15d2ce55747a1864u},
    {0x193cbae5b2144e83u, 0x1b4781ead1989e7du}, {0x2fc5f4cf8f4cb112u, 0x110cb132c2ff630eu},
    {0xbbb77203731fdd56u, 0x154fdd7f73bf3bd1u}, {0x2aa54e844fe7d4acu, 0x1aa3d4df50af0ac6u},
    {0xdaa75112b1f0e4ebu, 0x10a6650b926d66bbu}, {0xd15125575e6d1e26u, 0x14cffe4e7708c06au},
    {0x85a56ead360865b0u, 0x1a03fde214caf085u}, {0x7387652c41c53f8eu, 0x10427ead4cfed653u},
    {0x50693e7752368f71u, 0x14531e58a03e8be8u}, {0x64838e1526c4334eu, 0x1967e5eec84e2ee2u},
    {0xfda4719a70754022u, 0x1fc1df6a7a61ba9au}, {0xde86c70086494815u, 0x13d92ba28c7d14a0u},
    {0x162878c0a7db9a1au, 0x18cf768b2f9c59c9u}, {0x5bb296f0d1d280a1u, 0x1f03542dfb83703bu},
    {0x194f9e5683239064u, 0x1362149cbd322625u}, {0x5fa385ec23ec747eu, 0x183a99c3ec7eafaeu},
    {0xf78c67672ce7919du, 0x1e494034e79e5b99u}, {0x3ab7c0a07c10bb02u, 0x12edc82110c2f940u},
    {0x4965b0c89b14e9c3u, 0x17a93a2954f3b790u}, {0x5bbf1cfac1da2433u, 0x1d9388b3aa30a574u},
    {0xb957721cb92856a0u, 0x127c35704a5e6768u}, {0xe7ad4ea3e7726c48u, 0x171b42cc5cf60142u},
    {0xa198a24ce14f075au, 0x1ce2137f74338193u}, {0x44ff65700cd16498u, 0x120d4c2fa8a030fcu},
    {0x563f3ecc1005bdbeu, 0x16909f3b92c83d3bu}, {0x2bcf0e7f14072d2eu, 0x1c34c70a777a4c8au},
    {0x5b61690f6c847c3du, 0x11a0fc668aac6fd6u}, {0xf239c35347a59b4cu, 0x16093b802d578bcbu},
    {0xeec83428198f021fu, 0x1b8b8a6038ad6ebeu}, {0x553d20990ff96153u, 0x1137367c236c6537u},
    {0x2a8c68bf53f7b9a8u, 0x1585041b2c477e85u}, {0x752f82ef28f5a812u, 0x1ae64521f7595e26u},
    {0x093db1d57999890bu, 0x10cfeb353a97dad8u}, {0x0b8d1e4ad7ffeb4eu, 0x1503e602893dd18eu},
    {0x8e7065dd8dffe622u, 0x1a44df832b8d45f1u}, {0xf9063faa78bfefd5u, 0x106b0bb1fb384bb6u},
    {0xb747cf9516efebcau, 0x1485ce9e7a065ea4u}, {0xe519c37a5cabe6bdu, 0x19a742461887f64du},
    {0xaf301a2c79eb7036u, 0x1008896bcf54f9f0u}, {0xdafc20b798664c43u, 0x140aabc6c32a386cu},
    {0x11bb28e57e7fdf54u, 0x190d56b873f4c688u}, {0x1629f31ede1fd72au, 0x1f50ac6690f1f82au},
    {0x4dda37f34ad3e67au, 0x13926bc01a973b1au}, {0xe150c5f01d88e019u, 0x187706b0213d09e0u},
    {0x19a4f76c24eb181fu, 0x1e94c85c298c4c59u}, {0xb0071aa39712ef13u, 0x131cfd3999f7afb7u},
    {0x9c08e14c7cd7aad8u, 0x17e43c8800759ba5u}, {0x030b199f9c0d958eu, 0x1ddd4baa0093028fu},
    {0x61e6f003c1887d79u, 0x12aa4f4a405be199u}, {0xba60ac04b1ea9cd7u, 0x1754e31cd072d9ffu},
    {0xa8f8d705de65440du, 0x1d2a1be4048f907fu}, {0xc99b8663aaff4a88u, 0x123a516e82d9ba4fu},
    {0xbc0267fc95bf1d2au, 0x16c8e5ca239028e3u}, {0xab0301fbbb2ee474u, 0x1c7b1f3cac74331cu},
    {0xeae1e13d54fd4ec9u, 0x11ccf385ebc89ff1u}, {0x659a598caa3ca27bu, 0x1640306766bac7eeu},
    {0xff00efefd4cbcb1au, 0x1bd03c81406979e9u}, {0x3f6095f5e4ff5ef0u, 0x116225d0c841ec32u},
    {0xcf38bb735e3f36acu, 0x15baaf44fa52673eu}, {0x8306ea5035cf0457u, 0x1b295b1638e7010eu},
    {0x11e4527221a162b6u, 0x10f9d8ede39060a9u}, {0x565d670eaa09bb64u, 0x15384f295c7478d3u},
    {0x2bf4c0d2548c2a3du, 0x1a8662f3b3919708u}, {0x1b78f88374d79a66u, 0x1093fdd8503afe65u},
    {0x625736a4520d8100u, 0x14b8fd4e6449bdfeu}, {0xfaed044d6690e140u, 0x19e73ca1fd5c2d7du},
    {0xbcd422b0601a8cc8u, 0x103085e53e599c6eu}, {0x6c092b5c78212ffau, 0x143ca75e8df0038au},
    {0x070b763396297bf8u, 0x194bd136316c046du}, {0x48ce53c07bb3daf6u, 0x1f9ec583bdc70588u},
    {0x2d80f4584d5068dau, 0x13c33b72569c6375u}, {0x78e1316e60a48310u, 0x18b40a4eec437c52u},
};

static uint32_t d2s_pow5bits(int32_t e) { return (uint32_t)(((uint32_t)e * 1217359u) >> 19) + 1; } /* e <= 3528 */
static uint32_t d2s_log10_pow2(int32_t e) { return ((uint32_t)e * 78913u) >> 18; }                /* e <= 1650 */
static uint32_t d2s_log10_pow5(int32_t e) { return ((uint32_t)e * 732923u) >> 20; }               /* e <= 2620 */

static int d2s_pow5_multiple(uint64_t v, uint32_t p) {
    uint32_t n = 0;
    while (v % 5 == 0) {
        v /= 5;
        n++;
    }
    return n >= p;
}

static uint64_t d2s_mul_shift(uint64_t m, const uint64_t *mul, int32_t j) {
    unsigned __int128 b0 = (unsigned __int128)m * mul[0], b2 = (unsigned __int128)m * mul[1];
    return (uint64_t)(((b0 >> 64) + b2) >> (j - 64));
}

/* the shortest decimal digits of a finite nonzero double's magnitude: *exp10 so that value = digits * 10^exp10 */
static uint64_t d2s_digits(uint64_t mant, uint32_t bexp, int32_t *exp10) {
    int32_t e2;
    uint64_t m2;
    if (bexp == 0) {
        e2 = 1 - 1023 - 52 - 2;
        m2 = mant;
    } else {
        e2 = (int32_t)bexp - 1023 - 52 - 2;
        m2 = (1ull << 52) | mant;
    }
    int accept = (m2 & 1) == 0; /* round-to-even reading: an even mantissa owns the interval's bounds */
    uint64_t mv = 4 * m2;
    uint32_t mm_shift = mant != 0 || bexp <= 1;
    uint64_t vr, vp, vm;
    int32_t e10;
    int vm_zeros = 0, vr_zeros = 0;
    if (e2 >= 0) {
        uint32_t q = d2s_log10_pow2(e2) - (e2 > 3);
        e10 = (int32_t)q;
        int32_t k = 125 + (int32_t)d2s_pow5bits((int32_t)q) - 1;
        int32_t i = -e2 + (int32_t)q + k;
        const uint64_t *mul = D2S_POW5_INV_SPLIT[q];
        vr = d2s_mul_shift(4 * m2, mul, i);
        vp = d2s_mul_shift(4 * m2 + 2, mul, i);
        vm = d2s_mul_shift(4 * m2 - 1 - mm_shift, mul, i);
        if (q <= 21) {
            if (mv % 5 == 0)
                vr_zeros = d2s_pow5_multiple(mv, q);
            else if (accept)
                vm_zeros = d2s_pow5_multiple(mv - 1 - mm_shift, q);
            else
                vp -= (uint64_t)d2s_pow5_multiple(mv + 2, q);
        }
    } else {
        uint32_t q = d2s_log10_pow5(-e2) - (-e2 > 1);
        e10 = (int32_t)q + e2;
        int32_t i = -e2 - (int32_t)q;
        int32_t k = (int32_t)d2s_pow5bits(i) - 125;
        int32_t j = (int32_t)q - k;
        const uint64_t *mul = D2S_POW5_SPLIT[i];
        vr = d2s_mul_shift(4 * m2, mul, j);
        vp = d2s_mul_shift(4 * m2 + 2, mul, j);
        vm = d2s_mul_shift(4 * m2 - 1 - mm_shift, mul, j);
        if (q <= 1) {
            vr_zeros = 1;
            if (accept)
                vm_zeros = mm_shift == 1;
            else
                --vp;
        } else if (q < 63) {
            vr_zeros = (mv & ((1ull << q) - 1)) == 0;
        }
    }
    int32_t removed = 0;
    uint32_t last = 0;
    uint64_t out;
    if (vm_zeros || vr_zeros) {
        while (vp / 10 > vm / 10) {
            vm_zeros &= vm % 10 == 0;
            vr_zeros &= last == 0;
            last = (uint32_t)(vr % 10);
            vr /= 10;
            vp /= 10;
            vm /= 10;
            removed++;
        }
        if (vm_zeros) {
            while (vm % 10 == 0) {
                vr_zeros &= last == 0;
                last = (uint32_t)(vr % 10);
                vr /= 10;
                vp /= 10;
                vm /= 10;
                removed++;
            }
        }
        if (vr_zeros && last == 5 && vr % 2 == 0)
            last = 4; /* exactly ...5000: round to even */
        out = vr + ((vr == vm && (!accept || !vm_zeros)) || last >= 5);
    } else {
        int up = 0;
        if (vp / 100 > vm / 100) {
            up = vr % 100 >= 50;
            vr /= 100;
            vp /= 100;
            vm /= 100;
            removed += 2;
        }
        while (vp / 10 > vm / 10) {
            up = vr % 10 >= 5;
            vr /= 10;
            vp /= 10;
            vm /= 10;
            removed++;
        }
        out = vr + (vr == vm || up);
    }
    *exp10 = e10 + removed;
    return out;
}

/* d as Python's repr(): at most 25 bytes ("-2.2250738585072014e-308"), written to o; returns the length */
static size_t py_float_str(char *o, double d) {
    uint64_t bits;
    memcpy(&bits, &d, sizeof(bits));
    uint64_t mant = bits & ((1ull << 52) - 1);
    uint32_t bexp = (uint32_t)(bits >> 52) & 0x7ff;
    size_t n = 0;
    if (bits >> 63)
        o[n++] = '-';
    if (bexp == 0x7ff) { /* strtod's HUGE_VAL past the double range (JSON has no NaN) */
        memcpy(o + n, "Infinity", 8);
        return n + 8;
    }
    if (bexp == 0 && mant == 0) {
        memcpy(o + n, "0.0", 3);
        return n + 3;
    }
    int32_t e10;
    uint64_t v = d2s_digits(mant, bexp, &e10);
    static const char D2[] = "00010203040506070809101112131415161718192021222324252627282930313233343536373839"
                             "40414243444546474849505152535455565758596061626364656667686970717273747576777879"
                             "8081828384858687888990919293949596979899";
    char dig[20] = {0};
    int nd = 1; /* v < 10^17 */
    for (uint64_t t = 10; nd < 17 && v >= t; t *= 10)
        nd++;
    int i = nd;
    for (; i >= 2; i -= 2, v /= 100)
        memcpy(dig + i - 2, D2 + 2 * (v % 100), 2);
    if (i)
        dig[0] = (char)('0' + v);
    int x = e10 + nd - 1; /* the scientific exponent */
    if (x >= -4 && x < 16) {
        if (x >= 0) {
            for (int i = 0; i <= x; i++)
                o[n++] = i < nd ? dig[i] : '0';
            o[n++] = '.';
            if (nd > x + 1) {
                memcpy(o + n, dig + x + 1, (size_t)(nd - x - 1));
                n += (size_t)(nd - x - 1);
            } else {
                o[n++] = '0';
            }
        } else {
            o[n++] = '0';
            o[n++] = '.';
            for (int i = 0; i < -x - 1; i++)
                o[n++] = '0';
            memcpy(o + n, dig, (size_t)nd);
            n += (size_t)nd;
        }
        return n;
    }
    o[n++] = dig[0];
    if (nd > 1) {
        o[n++] = '.';
        memcpy(o + n, dig + 1, (size_t)(nd - 1));
        n += (size_t)(nd - 1);
    }
    int ax = x < 0 ? -x : x;
    o[n++] = 'e';
    o[n++] = x < 0 ? '-' : '+';
    if (ax >= 100)
        o[n++] = (char)('0' + ax / 100);
    o[n++] = (char)('0' + ax / 10 % 10);
    o[n++] = (char)('0' + ax % 10);
    return n;
}

/* A JSON number's text as the nearest double, as strtod rounds it (ties to even), without strtod's cost on long
   significands: Eisel-Lemire (D. Lemire, "Number Parsing at a Gigabyte per Second", 2021; fast_float) over a
   table of 128-bit normalized powers of five, EL_POW5[q + 342] for q in [-342, 308] ({high, low}: 5^q truncated
   for q >= 0, 2^b / 5^-q rounded up for q < 0). Every case it cannot settle exactly (more than 19 significant
   digits, a subnormal or out-of-range result, an ambiguous product) returns 0 and strtod decides. */
static const uint64_t EL_POW5[651][2] = { /* {high, low} */
    {0xeef453d6923bd65au, 0x113faa2906a13b3fu}, {0x9558b4661b6565f8u, 0x4ac7ca59a424c507u},
    {0xbaaee17fa23ebf76u, 0x5d79bcf00d2df649u}, {0xe95a99df8ace6f53u, 0xf4d82c2c107973dcu},
    {0x91d8a02bb6c10594u, 0x79071b9b8a4be869u}, {0xb64ec836a47146f9u, 0x9748e2826cdee284u},
    {0xe3e27a444d8d98b7u, 0xfd1b1b2308169b25u}, {0x8e6d8c6ab0787f72u, 0xfe30f0f5e50e20f7u},
    {0xb208ef855c969f4fu, 0xbdbd2d335e51a935u}, {0xde8b2b66b3bc4723u, 0xad2c788035e61382u},
    {0x8b16fb203055ac76u, 0x4c3bcb5021afcc31u}, {0xaddcb9e83c6b1793u, 0xdf4abe242a1bbf3du},
    {0xd953e8624b85dd78u, 0xd71d6dad34a2af0du}, {0x87d4713d6f33aa6bu, 0x8672648c40e5ad68u},
    {0xa9c98d8ccb009506u, 0x680efdaf511f18c2u}, {0xd43bf0effdc0ba48u, 0x0212bd1b2566def2u},
    {0x84a57695fe98746du, 0x014bb630f7604b57u}, {0xa5ced43b7e3e9188u, 0x419ea3bd35385e2du},
    {0xcf42894a5dce35eau, 0x52064cac828675b9u}, {0x818995ce7aa0e1b2u, 0x7343efebd1940993u},
    {0xa1ebfb4219491a1fu, 0x1014ebe6c5f90bf8u}, {0xca66fa129f9b60a6u, 0xd41a26e077774ef6u},
    {0xfd00b897478238d0u, 0x8920b098955522b4u}, {0x9e20735e8cb16382u, 0x55b46e5f5d5535b0u},
    {0xc5a890362fddbc62u, 0xeb2189f734aa831du}, {0xf712b443bbd52b7bu, 0xa5e9ec7501d523e4u},
    {0x9a6bb0aa55653b2du, 0x47b233c92125366eu}, {0xc1069cd4eabe89f8u, 0x999ec0bb696e840au},
    {0xf148440a256e2c76u, 0xc00670ea43ca250du}, {0x96cd2a865764dbcau, 0x380406926a5e5728u},
    {0xbc807527ed3e12bcu, 0xc605083704f5ecf2u}, {0xeba09271e88d976bu, 0xf7864a44c633682eu},
    {0x93445b8731587ea3u, 0x7ab3ee6afbe0211du}, {0xb8157268fdae9e4cu, 0x5960ea05bad82964u},
    {0xe61acf033d1a45dfu, 0x6fb92487298e33bdu}, {0x8fd0c16206306babu, 0xa5d3b6d479f8e056u},
    {0xb3c4f1ba87bc8696u, 0x8f48a4899877186cu}, {0xe0b62e2929aba83cu, 0x331acdabfe94de87u},
    {0x8c71dcd9ba0b4925u, 0x9ff0c08b7f1d0b14u}, {0xaf8e5410288e1b6fu, 0x07ecf0ae5ee44dd9u},
    {0xdb71e91432b1a24au, 0xc9e82cd9f69d6150u}, {0x892731ac9faf056eu, 0xbe311c083a225cd2u},
    {0xab70fe17c79ac6cau, 0x6dbd630a48aaf406u}, {0xd64d3d9db981787du, 0x092cbbccdad5b108u},
    {0x85f0468293f0eb4eu, 0x25bbf56008c58ea5u}, {0xa76c582338ed2621u, 0xaf2af2b80af6f24eu},
    {0xd1476e2c07286faau, 0x1af5af660db4aee1u}, {0x82cca4db847945cau, 0x50d98d9fc890ed4du},
    {0xa37fce126597973cu, 0xe50ff107bab528a0u}, {0xcc5fc196fefd7d0cu, 0x1e53ed49a96272c8u},
    {0xff77b1fcbebcdc4fu, 0x25e8e89c13bb0f7au}, {0x9faacf3df73609b1u, 0x77b191618c54e9acu},
    {0xc795830d75038c1du, 0xd59df5b9ef6a2417u}, {0xf97ae3d0d2446f25u, 0x4b0573286b44ad1du},
    {0x9becce62836ac577u, 0x4ee367f9430aec32u}, {0xc2e801fb244576d5u, 0x229c41f793cda73fu},
    {0xf3a20279ed56d48au, 0x6b43527578c1110fu}, {0x9845418c345644d6u, 0x830a13896b78aaa9u},
    {0xbe5691ef416bd60cu, 0x23cc986bc656d553u}, {0xedec366b11c6cb8fu, 0x2cbfbe86b7ec8aa8u},
    {0x94b3a202eb1c3f39u, 0x7bf7d71432f3d6a9u}, {0xb9e08a83a5e34f07u, 0xdaf5ccd93fb0cc53u},
    {0xe858ad248f5c22c9u, 0xd1b3400f8f9cff68u}, {0x91376c36d99995beu, 0x23100809b9c21fa1u},
    {0xb58547448ffffb2du, 0xabd40a0c2832a78au}, {0xe2e69915b3fff9f9u, 0x16c90c8f323f516cu},
    {0x8dd01fad907ffc3bu, 0xae3da7d97f6792e3u}, {0xb1442798f49ffb4au, 0x99cd11cfdf41779cu},
    {0xdd95317f31c7fa1du, 0x40405643d711d583u}, {0x8a7d3eef7f1cfc52u, 0x482835ea666b2572u},
    {0xad1c8eab5ee43b66u, 0xda3243650005eecfu}, {0xd863b256369d4a40u, 0x90bed43e40076a82u},
    {0x873e4f75e2224e68u, 0x5a7744a6e804a291u}, {0xa90de3535aaae202u, 0x711515d0a205cb36u},
    {0xd3515c2831559a83u, 0x0d5a5b44ca873e03u}, {0x8412d9991ed58091u, 0xe858790afe9486c2u},
    {0xa5178fff668ae0b6u, 0x626e974dbe39a872u}, {0xce5d73ff402d98e3u, 0xfb0a3d212dc8128fu},
    {0x80fa687f881c7f8eu, 0x7ce66634bc9d0b99u}, {0xa139029f6a239f72u, 0x1c1fffc1ebc44e80u},
    {0xc987434744ac874eu, 0xa327ffb266b56220u}, {0xfbe9141915d7a922u, 0x4bf1ff9f0062baa8u},
    {0x9d71ac8fada6c9b5u, 0x6f773fc3603db4a9u}, {0xc4ce17b399107c22u, 0xcb550fb4384d21d3u},
    {0xf6019da07f549b2bu, 0x7e2a53a146606a48u}, {0x99c102844f94e0fbu, 0x2eda7444cbfc426du},
    {0xc0314325637a1939u, 0xfa911155fefb5308u}, {0xf03d93eebc589f88u, 0x793555ab7eba27cau},
    {0x96267c7535b763b5u, 0x4bc1558b2f3458deu}, {0xbbb01b9283253ca2u, 0x9eb1aaedfb016f16u},
    {0xea9c227723ee8bcbu, 0x465e15a979c1cadcu}, {0x92a1958a7675175fu, 0x0bfacd89ec191ec9u},
    {0xb749faed14125d36u, 0xcef980ec671f667bu}, {0xe51c79a85916f484u, 0x82b7e12780e7401au},
    {0x8f31cc0937ae58d2u, 0xd1b2ecb8b0908810u}, {0xb2fe3f0b8599ef07u, 0x861fa7e6dcb4aa15u},
    {0xdfbdcece67006ac9u, 0x67a791e093e1d49au}, {0x8bd6a141006042bdu, 0xe0c8bb2c5c6d24e0u},
    {0xaecc49914078536du, 0x58fae9f773886e18u}, {0xda7f5bf590966848u, 0xaf39a475506a899eu},
    {0x888f99797a5e012du, 0x6d8406c952429603u}, {0xaab37fd7d8f58178u, 0xc8e5087ba6d33b83u},
    {0xd5605fcdcf32e1d6u, 0xfb1e4a9a90880a64u}, {0x855c3be0a17fcd26u, 0x5cf2eea09a55067fu},
    {0xa6b34ad8c9dfc06fu, 0xf42faa48c0ea481eu}, {0xd0601d8efc57b08bu, 0xf13b94daf124da26u},
    {0x823c12795db6ce57u, 0x76c53d08d6b70858u}, {0xa2cb1717b52481edu, 0x54768c4b0c64ca6eu},
    {0xcb7ddcdda26da268u, 0xa9942f5dcf7dfd09u}, {0xfe5d54150b090b02u, 0xd3f93b35435d7c4cu},
    {0x9efa548d26e5a6e1u, 0xc47bc5014a1a6dafu}, {0xc6b8e9b0709f109au, 0x359ab6419ca1091bu},
    {0xf867241c8cc6d4c0u, 0xc30163d203c94b62u}, {0x9b407691d7fc44f8u, 0x79e0de63425dcf1du},
    {0xc21094364dfb5636u, 0x985915fc12f542e4u}, {0xf294b943e17a2bc4u, 0x3e6f5b7b17b2939du},
    {0x979cf3ca6cec5b5au, 0xa705992ceecf9c42u}, {0xbd8430bd08277231u, 0x50c6ff782a838353u},
    {0xece53cec4a314ebdu, 0xa4f8bf5635246428u}, {0x940f4613ae5ed136u, 0x871b7795e136be99u},
    {0xb913179899f68584u, 0x28e2557b59846e3fu}, {0xe757dd7ec07426e5u, 0x331aeada2fe589cfu},
    {0x9096ea6f3848984fu, 0x3ff0d2c85def7621u}, {0xb4bca50b065abe63u, 0x0fed077a756b53a9u},
    {0xe1ebce4dc7f16dfbu, 0xd3e8495912c62894u}, {0x8d3360f09cf6e4bdu, 0x64712dd7abbbd95cu},
    {0xb080392cc4349decu, 0xbd8d794d96aacfb3u}, {0xdca04777f541c567u, 0xecf0d7a0fc5583a0u},
    {0x89e42caaf9491b60u, 0xf41686c49db57244u}, {0xac5d37d5b79b6239u, 0x311c2875c522ced5u},
    {0xd77485cb25823ac7u, 0x7d633293366b828bu}, {0x86a8d39ef77164bcu, 0xae5dff9c02033197u},
    {0xa8530886b54dbdebu, 0xd9f57f830283fdfcu}, {0xd267caa862a12d66u, 0xd072df63c324fd7bu},
    {0x8380dea93da4bc60u, 0x4247cb9e59f71e6du}, {0xa46116538d0deb78u, 0x52d9be85f074e608u},
    {0xcd795be870516656u, 0x67902e276c921f8bu}, {0x806bd9714632dff6u, 0x00ba1cd8a3db53b6u},
    {0xa086cfcd97bf97f3u, 0x80e8a40eccd228a4u}, {0xc8a883c0fdaf7df0u, 0x6122cd128006b2cdu},
    {0xfad2a4b13d1b5d6cu, 0x796b805720085f81u}, {0x9cc3a6eec6311a63u, 0xcbe3303674053bb0u},
    {0xc3f490aa77bd60fcu, 0xbedbfc4411068a9cu}, {0xf4f1b4d515acb93bu, 0xee92fb5515482d44u},
    {0x991711052d8bf3c5u, 0x751bdd152d4d1c4au}, {0xbf5cd54678eef0b6u, 0xd262d45a78a0635du},
    {0xef340a98172aace4u, 0x86fb897116c87c34u}, {0x9580869f0e7aac0eu, 0xd45d35e6ae3d4da0u},
    {0xbae0a846d2195712u, 0x8974836059cca109u}, {0xe998d258869facd7u, 0x2bd1a438703fc94bu},
    {0x91ff83775423cc06u, 0x7b6306a34627ddcfu}, {0xb67f6455292cbf08u, 0x1a3bc84c17b1d542u},
    {0xe41f3d6a7377eecau, 0x20caba5f1d9e4a93u}, {0x8e938662882af53eu, 0x547eb47b7282ee9cu},
    {0xb23867fb2a35b28du, 0xe99e619a4f23aa43u}, {0xdec681f9f4c31f31u, 0x6405fa00e2ec94d4u},
    {0x8b3c113c38f9f37eu, 0xde83bc408dd3dd04u}, {0xae0b158b4738705eu, 0x9624ab50b148d445u},
    {0xd98ddaee19068c76u, 0x3badd624dd9b0957u}, {0x87f8a8d4cfa417c9u, 0xe54ca5d70a80e5d6u},
    {0xa9f6d30a038d1dbcu, 0x5e9fcf4ccd211f4cu}, {0xd47487cc8470652bu, 0x7647c3200069671fu},
    {0x84c8d4dfd2c63f3bu, 0x29ecd9f40041e073u}, {0xa5fb0a17c777cf09u, 0xf468107100525890u},
    {0xcf79cc9db955c2ccu, 0x7182148d4066eeb4u}, {0x81ac1fe293d599bfu, 0xc6f14cd848405530u},
    {0xa21727db38cb002fu, 0xb8ada00e5a506a7cu}, {0xca9cf1d206fdc03bu, 0xa6d90811f0e4851cu},
    {0xfd442e4688bd304au, 0x908f4a166d1da663u}, {0x9e4a9cec15763e2eu, 0x9a598e4e043287feu},
    {0xc5dd44271ad3cdbau, 0x40eff1e1853f29fdu}, {0xf7549530e188c128u, 0xd12bee59e68ef47cu},
    {0x9a94dd3e8cf578b9u, 0x82bb74f8301958ceu}, {0xc13a148e3032d6e7u, 0xe36a52363c1faf01u},
    {0xf18899b1bc3f8ca1u, 0xdc44e6c3cb279ac1u}, {0x96f5600f15a7b7e5u, 0x29ab103a5ef8c0b9u},
    {0xbcb2b812db11a5deu, 0x7415d448f6b6f0e7u}, {0xebdf661791d60f56u, 0x111b495b3464ad21u},
    {0x936b9fcebb25c995u, 0xcab10dd900beec34u}, {0xb84687c269ef3bfbu, 0x3d5d514f40eea742u},
    {0xe65829b3046b0afau, 0x0cb4a5a3112a5112u}, {0x8ff71a0fe2c2e6dcu, 0x47f0e785eaba72abu},
    {0xb3f4e093db73a093u, 0x59ed216765690f56u}, {0xe0f218b8d25088b8u, 0x306869c13ec3532cu},
    {0x8c974f7383725573u, 0x1e414218c73a13fbu}, {0xafbd2350644eeacfu, 0xe5d1929ef90898fau},
    {0xdbac6c247d62a583u, 0xdf45f746b74abf39u}, {0x894bc396ce5da772u, 0x6b8bba8c328eb783u},
    {0xab9eb47c81f5114fu, 0x066ea92f3f326564u}, {0xd686619ba27255a2u, 0xc80a537b0efefebdu},
    {0x8613fd0145877585u, 0xbd06742ce95f5f36u}, {0xa798fc4196e952e7u, 0x2c48113823b73704u},
    {0xd17f3b51fca3a7a0u, 0xf75a15862ca504c5u}, {0x82ef85133de648c4u, 0x9a984d73dbe722fbu},
    {0xa3ab66580d5fdaf5u, 0xc13e60d0d2e0ebbau}, {0xcc963fee10b7d1b3u, 0x318df905079926a8u},
    {0xffbbcfe994e5c61fu, 0xfdf17746497f7052u}, {0x9fd561f1fd0f9bd3u, 0xfeb6ea8bedefa633u},
    {0xc7caba6e7c5382c8u, 0xfe64a52ee96b8fc0u}, {0xf9bd690a1b68637bu, 0x3dfdce7aa3c673b0u},
    {0x9c1661a651213e2du, 0x06bea10ca65c084eu}, {0xc31bfa0fe5698db8u, 0x486e494fcff30a62u},
    {0xf3e2f893dec3f126u, 0x5a89dba3c3efccfau}, {0x986ddb5c6b3a76b7u, 0xf89629465a75e01cu},
    {0xbe89523386091465u, 0xf6bbb397f1135823u}, {0xee2ba6c0678b597fu, 0x746aa07ded582e2cu},
    {0x94db483840b717efu, 0xa8c2a44eb4571cdcu}, {0xba121a4650e4ddebu, 0x92f34d62616ce413u},
    {0xe896a0d7e51e1566u, 0x77b020baf9c81d17u}, {0x915e2486ef32cd60u, 0x0ace1474dc1d122eu},
    {0xb5b5ada8aaff80b8u, 0x0d819992132456bau}, {0xe3231912d5bf60e6u, 0x10e1fff697ed6c69u},
    {0x8df5efabc5979c8fu, 0xca8d3ffa1ef463c1u}, {0xb1736b96b6fd83b3u, 0xbd308ff8a6b17cb2u},
    {0xddd0467c64bce4a0u, 0xac7cb3f6d05ddbdeu}, {0x8aa22c0dbef60ee4u, 0x6bcdf07a423aa96bu},
    {0xad4ab7112eb3929du, 0x86c16c98d2c953c6u}, {0xd89d64d57a607744u, 0xe871c7bf077ba8b7u},
    {0x87625f056c7c4a8bu, 0x11471cd764ad4972u}, {0xa93af6c6c79b5d2du, 0xd598e40d3dd89bcfu},
    {0xd389b47879823479u, 0x4aff1d108d4ec2c3u}, {0x843610cb4bf160cbu, 0xcedf722a585139bau},
    {0xa54394fe1eedb8feu, 0xc2974eb4ee658828u}, {0xce947a3da6a9273eu, 0x733d226229feea32u},
    {0x811ccc668829b887u, 0x0806357d5a3f525fu}, {0xa163ff802a3426a8u, 0xca07c2dcb0cf26f7u},
    {0xc9bcff6034c13052u, 0xfc89b393dd02f0b5u}, {0xfc2c3f3841f17c67u, 0xbbac2078d443ace2u},
    {0x9d9ba7832936edc0u, 0xd54b944b84aa4c0du}, {0xc5029163f384a931u, 0x0a9e795e65d4df11u},
    {0xf64335bcf065d37du, 0x4d4617b5ff4a16d5u}, {0x99ea0196163fa42eu, 0x504bced1bf8e4e45u},
    {0xc06481fb9bcf8d39u, 0xe45ec2862f71e1d6u}, {0xf07da27a82c37088u, 0x5d767327bb4e5a4cu},
    {0x964e858c91ba2655u, 0x3a6a07f8d510f86fu}, {0xbbe226efb628afeau, 0x890489f70a55368bu},
    {0xeadab0aba3b2dbe5u, 0x2b45ac74ccea842eu}, {0x92c8ae6b464fc96fu, 0x3b0b8bc90012929du},
    {0xb77ada0617e3bbcbu, 0x09ce6ebb40173744u}, {0xe55990879ddcaabdu, 0xcc420a6a101d0515u},
    {0x8f57fa54c2a9eab6u, 0x9fa946824a12232du}, {0xb32df8e9f3546564u, 0x47939822dc96abf9u},
    {0xdff9772470297ebdu, 0x59787e2b93bc56f7u}, {0x8bfbea76c619ef36u, 0x57eb4edb3c55b65au},
    {0xaefae51477a06b03u, 0xede622920b6b23f1u}, {0xdab99e59958885c4u, 0xe95fab368e45ecedu},
    {0x88b402f7fd75539bu, 0x11dbcb0218ebb414u}, {0xaae103b5fcd2a881u, 0xd652bdc29f26a119u},
    {0xd59944a37c0752a2u, 0x4be76d3346f0495fu}, {0x857fcae62d8493a5u, 0x6f70a4400c562ddbu},
    {0xa6dfbd9fb8e5b88eu, 0xcb4ccd500f6bb952u}, {0xd097ad07a71f26b2u, 0x7e2000a41346a7a7u},
    {0x825ecc24c873782fu, 0x8ed400668c0c28c8u}, {0xa2f67f2dfa90563bu, 0x728900802f0f32fau},
    {0xcbb41ef979346bcau, 0x4f2b40a03ad2ffb9u}, {0xfea126b7d78186bcu, 0xe2f610c84987bfa8u},
    {0x9f24b832e6b0f436u, 0x0dd9ca7d2df4d7c9u}, {0xc6ede63fa05d3143u, 0x91503d1c79720dbbu},
    {0xf8a95fcf88747d94u, 0x75a44c6397ce912au}, {0x9b69dbe1b548ce7cu, 0xc986afbe3ee11abau},
    {0xc24452da229b021bu, 0xfbe85badce996168u}, {0xf2d56790ab41c2a2u, 0xfae27299423fb9c3u},
    {0x97c560ba6b0919a5u, 0xdccd879fc967d41au}, {0xbdb6b8e905cb600fu, 0x5400e987bbc1c920u},
    {0xed246723473e3813u, 0x290123e9aab23b68u}, {0x9436c0760c86e30bu, 0xf9a0b6720aaf6521u},
    {0xb94470938fa89bceu, 0xf808e40e8d5b3e69u}, {0xe7958cb87392c2c2u, 0xb60b1d1230b20e04u},
    {0x90bd77f3483bb9b9u, 0xb1c6f22b5e6f48c2u}, {0xb4ecd5f01a4aa828u, 0x1e38aeb6360b1af3u},
    {0xe2280b6c20dd5232u, 0x25c6da63c38de1b0u}, {0x8d590723948a535fu, 0x579c487e5a38ad0eu},
    {0xb0af48ec79ace837u, 0x2d835a9df0c6d851u}, {0xdcdb1b2798182244u, 0xf8e431456cf88e65u},
    {0x8a08f0f8bf0f156bu, 0x1b8e9ecb641b58ffu}, {0xac8b2d36eed2dac5u, 0xe272467e3d222f3fu},
    {0xd7adf884aa879177u, 0x5b0ed81dcc6abb0fu}, {0x86ccbb52ea94baeau, 0x98e947129fc2b4e9u},
    {0xa87fea27a539e9a5u, 0x3f2398d747b36224u}, {0xd29fe4b18e88640eu, 0x8eec7f0d19a03aadu},
    {0x83a3eeeef9153e89u, 0x1953cf68300424acu}, {0xa48ceaaab75a8e2bu, 0x5fa8c3423c052dd7u},
    {0xcdb02555653131b6u, 0x3792f412cb06794du}, {0x808e17555f3ebf11u, 0xe2bbd88bbee40bd0u},
    {0xa0b19d2ab70e6ed6u, 0x5b6aceaeae9d0ec4u}, {0xc8de047564d20a8bu, 0xf245825a5a445275u},
    {0xfb158592be068d2eu, 0xeed6e2f0f0d56712u}, {0x9ced737bb6c4183du, 0x55464dd69685606bu},
    {0xc428d05aa4751e4cu, 0xaa97e14c3c26b886u}, {0xf53304714d9265dfu, 0xd53dd99f4b3066a8u},
    {0x993fe2c6d07b7fabu, 0xe546a8038efe4029u}, {0xbf8fdb78849a5f96u, 0xde98520472bdd033u},
    {0xef73d256a5c0f77cu, 0x963e66858f6d4440u}, {0x95a8637627989aadu, 0xdde7001379a44aa8u},
    {0xbb127c53b17ec159u, 0x5560c018580d5d52u}, {0xe9d71b689dde71afu, 0xaab8f01e6e10b4a6u},
    {0x9226712162ab070du, 0xcab3961304ca70e8u}, {0xb6b00d69bb55c8d1u, 0x3d607b97c5fd0d22u},
    {0xe45c10c42a2b3b05u, 0x8cb89a7db77c506au}, {0x8eb98a7a9a5b04e3u, 0x77f3608e92adb242u},
    {0xb267ed1940f1c61cu, 0x55f038b237591ed3u}, {0xdf01e85f912e37a3u, 0x6b6c46dec52f6688u},
    {0x8b61313bbabce2c6u, 0x2323ac4b3b3da015u}, {0xae397d8aa96c1b77u, 0xabec975e0a0d081au},
    {0xd9c7dced53c72255u, 0x96e7bd358c904a21u}, {0x881cea14545c7575u, 0x7e50d64177da2e54u},
    {0xaa242499697392d2u, 0xdde50bd1d5d0b9e9u}, {0xd4ad2dbfc3d07787u, 0x955e4ec64b44e864u},
    {0x84ec3c97da624ab4u, 0xbd5af13bef0b113eu}, {0xa6274bbdd0fadd61u, 0xecb1ad8aeacdd58eu},
    {0xcfb11ead453994bau, 0x67de18eda5814af2u}, {0x81ceb32c4b43fcf4u, 0x80eacf948770ced7u},
    {0xa2425ff75e14fc31u, 0xa1258379a94d028du}, {0xcad2f7f5359a3b3eu, 0x096ee45813a04330u},
    {0xfd87b5f28300ca0du, 0x8bca9d6e188853fcu}, {0x9e74d1b791e07e48u, 0x775ea264cf55347eu},
    {0xc612062576589ddau, 0x95364afe032a819eu}, {0xf79687aed3eec551u, 0x3a83ddbd83f52205u},
    {0x9abe14cd44753b52u, 0xc4926a9672793543u}, {0xc16d9a0095928a27u, 0x75b7053c0f178294u},
    {0xf1c90080baf72cb1u, 0x5324c68b12dd6339u}, {0x971da05074da7beeu, 0xd3f6fc16ebca5e04u},
    {0xbce5086492111aeau, 0x88f4bb1ca6bcf585u}, {0xec1e4a7db69561a5u, 0x2b31e9e3d06c32e6u},
    {0x9392ee8e921d5d07u, 0x3aff322e62439fd0u}, {0xb877aa3236a4b449u, 0x09befeb9fad487c3u},
    {0xe69594bec44de15bu, 0x4c2ebe687989a9b4u}, {0x901d7cf73ab0acd9u, 0x0f9d37014bf60a11u},
    {0xb424dc35095cd80fu, 0x538484c19ef38c95u}, {0xe12e13424bb40e13u, 0x2865a5f206b06fbau},
    {0x8cbccc096f5088cbu, 0xf93f87b7442e45d4u}, {0xafebff0bcb24aafeu, 0xf78f69a51539d749u},
    {0xdbe6fecebdedd5beu, 0xb573440e5a884d1cu}, {0x89705f4136b4a597u, 0x31680a88f8953031u},
    {0xabcc77118461cefcu, 0xfdc20d2b36ba7c3eu}, {0xd6bf94d5e57a42bcu, 0x3d32907604691b4du},
    {0x8637bd05af6c69b5u, 0xa63f9a49c2c1b110u}, {0xa7c5ac471b478423u, 0x0fcf80dc33721d54u},
    {0xd1b71758e219652bu, 0xd3c36113404ea4a9u}, {0x83126e978d4fdf3bu, 0x645a1cac083126eau},
    {0xa3d70a3d70a3d70au, 0x3d70a3d70a3d70a4u}, {0xccccccccccccccccu, 0xcccccccccccccccdu},
    {0x8000000000000000u, 0x0000000000000000u}, {0xa000000000000000u, 0x0000000000000000u},
    {0xc800000000000000u, 0x0000000000000000u}, {0xfa00000000000000u, 0x0000000000000000u},
    {0x9c40000000000000u, 0x0000000000000000u}, {0xc350000000000000u, 0x0000000000000000u},
    {0xf424000000000000u, 0x0000000000000000u}, {0x9896800000000000u, 0x0000000000000000u},
    {0xbebc200000000000u, 0x0000000000000000u}, {0xee6b280000000000u, 0x0000000000000000u},
    {0x9502f90000000000u, 0x0000000000000000u}, {0xba43b74000000000u, 0x0000000000000000u},
    {0xe8d4a51000000000u, 0x0000000000000000u}, {0x9184e72a00000000u, 0x0000000000000000u},
    {0xb5e620f480000000u, 0x0000000000000000u}, {0xe35fa931a0000000u, 0x0000000000000000u},
    {0x8e1bc9bf04000000u, 0x0000000000000000u}, {0xb1a2bc2ec5000000u, 0x0000000000000000u},
    {0xde0b6b3a76400000u, 0x0000000000000000u}, {0x8ac7230489e80000u, 0x0000000000000000u},
    {0xad78ebc5ac620000u, 0x0000000000000000u}, {0xd8d726b7177a8000u, 0x0000000000000000u},
    {0x878678326eac9000u, 0x0000000000000000u}, {0xa968163f0a57b400u, 0x0000000000000000u},
    {0xd3c21bcecceda100u, 0x0000000000000000u}, {0x84595161401484a0u, 0x0000000000000000u},
    {0xa56fa5b99019a5c8u, 0x0000000000000000u}, {0xcecb8f27f4200f3au, 0x0000000000000000u},
    {0x813f3978f8940984u, 0x4000000000000000u}, {0xa18f07d736b90be5u, 0x5000000000000000u},
    {0xc9f2c9cd04674edeu, 0xa400000000000000u}, {0xfc6f7c4045812296u, 0x4d00000000000000u},
    {0x9dc5ada82b70b59du, 0xf020000000000000u}, {0xc5371912364ce305u, 0x6c28000000000000u},
    {0xf684df56c3e01bc6u, 0xc732000000000000u}, {0x9a130b963a6c115cu, 0x3c7f400000000000u},
    {0xc097ce7bc90715b3u, 0x4b9f100000000000u}, {0xf0bdc21abb48db20u, 0x1e86d40000000000u},
    {0x96769950b50d88f4u, 0x1314448000000000u}, {0xbc143fa4e250eb31u, 0x17d955a000000000u},
    {0xeb194f8e1ae525fdu, 0x5dcfab0800000000u}, {0x92efd1b8d0cf37beu, 0x5aa1cae500000000u},
    {0xb7abc627050305adu, 0xf14a3d9e40000000u}, {0xe596b7b0c643c719u, 0x6d9ccd05d0000000u},
    {0x8f7e32ce7bea5c6fu, 0xe4820023a2000000u}, {0xb35dbf821ae4f38bu, 0xdda2802c8a800000u},
    {0xe0352f62a19e306eu, 0xd50b2037ad200000u}, {0x8c213d9da502de45u, 0x4526f422cc340000u},
    {0xaf298d050e4395d6u, 0x9670b12b7f410000u}, {0xdaf3f04651d47b4cu, 0x3c0cdd765f114000u},
    {0x88d8762bf324cd0fu, 0xa5880a69fb6ac800u}, {0xab0e93b6efee0053u, 0x8eea0d047a457a00u},
    {0xd5d238a4abe98068u, 0x72a4904598d6d880u}, {0x85a36366eb71f041u, 0x47a6da2b7f864750u},
    {0xa70c3c40a64e6c51u, 0x999090b65f67d924u}, {0xd0cf4b50cfe20765u, 0xfff4b4e3f741cf6du},
    {0x82818f1281ed449fu, 0xbff8f10e7a8921a4u}, {0xa321f2d7226895c7u, 0xaff72d52192b6a0du},
    {0xcbea6f8ceb02bb39u, 0x9bf4f8a69f764490u}, {0xfee50b7025c36a08u, 0x02f236d04753d5b4u},
    {0x9f4f2726179a2245u, 0x01d762422c946590u}, {0xc722f0ef9d80aad6u, 0x424d3ad2b7b97ef5u},
    {0xf8ebad2b84e0d58bu, 0xd2e0898765a7deb2u}, {0x9b934c3b330c8577u, 0x63cc55f49f88eb2fu},
    {0xc2781f49ffcfa6d5u, 0x3cbf6b71c76b25fbu}, {0xf316271c7fc3908au, 0x8bef464e3945ef7au},
    {0x97edd871cfda3a56u, 0x97758bf0e3cbb5acu}, {0xbde94e8e43d0c8ecu, 0x3d52eeed1cbea317u},
    {0xed63a231d4c4fb27u, 0x4ca7aaa863ee4bddu}, {0x945e455f24fb1cf8u, 0x8fe8caa93e74ef6au},
    {0xb975d6b6ee39e436u, 0xb3e2fd538e122b44u}, {0xe7d34c64a9c85d44u, 0x60dbbca87196b616u},
    {0x90e40fbeea1d3a4au, 0xbc8955e946fe31cdu}, {0xb51d13aea4a488ddu, 0x6babab6398bdbe41u},
    {0xe264589a4dcdab14u, 0xc696963c7eed2dd1u}, {0x8d7eb76070a08aecu, 0xfc1e1de5cf543ca2u},
    {0xb0de65388cc8ada8u, 0x3b25a55f43294bcbu}, {0xdd15fe86affad912u, 0x49ef0eb713f39ebeu},
    {0x8a2dbf142dfcc7abu, 0x6e3569326c784337u}, {0xacb92ed9397bf996u, 0x49c2c37f07965404u},
    {0xd7e77a8f87daf7fbu, 0xdc33745ec97be906u}, {0x86f0ac99b4e8dafdu, 0x69a028bb3ded71a3u},
    {0xa8acd7c0222311bcu, 0xc40832ea0d68ce0cu}, {0xd2d80db02aabd62bu, 0xf50a3fa490c30190u},
    {0x83c7088e1aab65dbu, 0x792667c6da79e0fau}, {0xa4b8cab1a1563f52u, 0x577001b891185938u},
    {0xcde6fd5e09abcf26u, 0xed4c0226b55e6f86u}, {0x80b05e5ac60b6178u, 0x544f8158315b05b4u},
    {0xa0dc75f1778e39d6u, 0x696361ae3db1c721u}, {0xc913936dd571c84cu, 0x03bc3a19cd1e38e9u},
    {0xfb5878494ace3a5fu, 0x04ab48a04065c723u}, {0x9d174b2dcec0e47bu, 0x62eb0d64283f9c76u},
    {0xc45d1df942711d9au, 0x3ba5d0bd324f8394u}, {0xf5746577930d6500u, 0xca8f44ec7ee36479u},
    {0x9968bf6abbe85f20u, 0x7e998b13cf4e1ecbu}, {0xbfc2ef456ae276e8u, 0x9e3fedd8c321a67eu},
    {0xefb3ab16c59b14a2u, 0xc5cfe94ef3ea101eu}, {0x95d04aee3b80ece5u, 0xbba1f1d158724a12u},
    {0xbb445da9ca61281fu, 0x2a8a6e45ae8edc97u}, {0xea1575143cf97226u, 0xf52d09d71a3293bdu},
    {0x924d692ca61be758u, 0x593c2626705f9c56u}, {0xb6e0c377cfa2e12eu, 0x6f8b2fb00c77836cu},
    {0xe498f455c38b997au, 0x0b6dfb9c0f956447u}, {0x8edf98b59a373fecu, 0x4724bd4189bd5eacu},
    {0xb2977ee300c50fe7u, 0x58edec91ec2cb657u}, {0xdf3d5e9bc0f653e1u, 0x2f2967b66737e3edu},
    {0x8b865b215899f46cu, 0xbd79e0d20082ee74u}, {0xae67f1e9aec07187u, 0xecd8590680a3aa11u},
    {0xda01ee641a708de9u, 0xe80e6f4820cc9495u}, {0x884134fe908658b2u, 0x3109058d147fdcddu},
    {0xaa51823e34a7eedeu, 0xbd4b46f0599fd415u}, {0xd4e5e2cdc1d1ea96u, 0x6c9e18ac7007c91au},
    {0x850fadc09923329eu, 0x03e2cf6bc604ddb0u}, {0xa6539930bf6bff45u, 0x84db8346b786151cu},
    {0xcfe87f7cef46ff16u, 0xe612641865679a63u}, {0x81f14fae158c5f6eu, 0x4fcb7e8f3f60c07eu},
    {0xa26da3999aef7749u, 0xe3be5e330f38f09du}, {0xcb090c8001ab551cu, 0x5cadf5bfd3072cc5u},
    {0xfdcb4fa002162a63u, 0x73d9732fc7c8f7f6u}, {0x9e9f11c4014dda7eu, 0x2867e7fddcdd9afau},
    {0xc646d63501a1511du, 0xb281e1fd541501b8u}, {0xf7d88bc24209a565u, 0x1f225a7ca91a4226u},
    {0x9ae757596946075fu, 0x3375788de9b06958u}, {0xc1a12d2fc3978937u, 0x0052d6b1641c83aeu},
    {0xf209787bb47d6b84u, 0xc0678c5dbd23a49au}, {0x9745eb4d50ce6332u, 0xf840b7ba963646e0u},
    {0xbd176620a501fbffu, 0xb650e5a93bc3d898u}, {0xec5d3fa8ce427affu, 0xa3e51f138ab4cebeu},
    {0x93ba47c980e98cdfu, 0xc66f336c36b10137u}, {0xb8a8d9bbe123f017u, 0xb80b0047445d4184u},
    {0xe6d3102ad96cec1du, 0xa60dc059157491e5u}, {0x9043ea1ac7e41392u, 0x87c89837ad68db2fu},
    {0xb454e4a179dd1877u, 0x29babe4598c311fbu}, {0xe16a1dc9d8545e94u, 0xf4296dd6fef3d67au},
    {0x8ce2529e2734bb1du, 0x1899e4a65f58660cu}, {0xb01ae745b101e9e4u, 0x5ec05dcff72e7f8fu},
    {0xdc21a1171d42645du, 0x76707543f4fa1f73u}, {0x899504ae72497ebau, 0x6a06494a791c53a8u},
    {0xabfa45da0edbde69u, 0x0487db9d17636892u}, {0xd6f8d7509292d603u, 0x45a9d2845d3c42b6u},
    {0x865b86925b9bc5c2u, 0x0b8a2392ba45a9b2u}, {0xa7f26836f282b732u, 0x8e6cac7768d7141eu},
    {0xd1ef0244af2364ffu, 0x3207d795430cd926u}, {0x8335616aed761f1fu, 0x7f44e6bd49e807b8u},
    {0xa402b9c5a8d3a6e7u, 0x5f16206c9c6209a6u}, {0xcd036837130890a1u, 0x36dba887c37a8c0fu},
    {0x802221226be55a64u, 0xc2494954da2c9789u}, {0xa02aa96b06deb0fdu, 0xf2db9baa10b7bd6cu},
    {0xc83553c5c8965d3du, 0x6f92829494e5acc7u}, {0xfa42a8b73abbf48cu, 0xcb772339ba1f17f9u},
    {0x9c69a97284b578d7u, 0xff2a760414536efbu}, {0xc38413cf25e2d70du, 0xfef5138519684abau},
    {0xf46518c2ef5b8cd1u, 0x7eb258665fc25d69u}, {0x98bf2f79d5993802u, 0xef2f773ffbd97a61u},
    {0xbeeefb584aff8603u, 0xaafb550ffacfd8fau}, {0xeeaaba2e5dbf6784u, 0x95ba2a53f983cf38u},
    {0x952ab45cfa97a0b2u, 0xdd945a747bf26183u}, {0xba756174393d88dfu, 0x94f971119aeef9e4u},
    {0xe912b9d1478ceb17u, 0x7a37cd5601aab85du}, {0x91abb422ccb812eeu, 0xac62e055c10ab33au},
    {0xb616a12b7fe617aau, 0x577b986b314d6009u}, {0xe39c49765fdf9d94u, 0xed5a7e85fda0b80bu},
    {0x8e41ade9fbebc27du, 0x14588f13be847307u}, {0xb1d219647ae6b31cu, 0x596eb2d8ae258fc8u},
    {0xde469fbd99a05fe3u, 0x6fca5f8ed9aef3bbu}, {0x8aec23d680043beeu, 0x25de7bb9480d5854u},
    {0xada72ccc20054ae9u, 0xaf561aa79a10ae6au}, {0xd910f7ff28069da4u, 0x1b2ba1518094da04u},
    {0x87aa9aff79042286u, 0x90fb44d2f05d0842u}, {0xa99541bf57452b28u, 0x353a1607ac744a53u},
    {0xd3fa922f2d1675f2u, 0x42889b8997915ce8u}, {0x847c9b5d7c2e09b7u, 0x69956135febada11u},
    {0xa59bc234db398c25u, 0x43fab9837e699095u}, {0xcf02b2c21207ef2eu, 0x94f967e45e03f4bbu},
    {0x8161afb94b44f57du, 0x1d1be0eebac278f5u}, {0xa1ba1ba79e1632dcu, 0x6462d92a69731732u},
    {0xca28a291859bbf93u, 0x7d7b8f7503cfdcfeu}, {0xfcb2cb35e702af78u, 0x5cda735244c3d43eu},
    {0x9defbf01b061adabu, 0x3a0888136afa64a7u}, {0xc56baec21c7a1916u, 0x088aaa1845b8fdd0u},
    {0xf6c69a72a3989f5bu, 0x8aad549e57273d45u}, {0x9a3c2087a63f6399u, 0x36ac54e2f678864bu},
    {0xc0cb28a98fcf3c7fu, 0x84576a1bb416a7ddu}, {0xf0fdf2d3f3c30b9fu, 0x656d44a2a11c51d5u},
    {0x969eb7c47859e743u, 0x9f644ae5a4b1b325u}, {0xbc4665b596706114u, 0x873d5d9f0dde1feeu},
    {0xeb57ff22fc0c7959u, 0xa90cb506d155a7eau}, {0x9316ff75dd87cbd8u, 0x09a7f12442d588f2u},
    {0xb7dcbf5354e9beceu, 0x0c11ed6d538aeb2fu}, {0xe5d3ef282a242e81u, 0x8f1668c8a86da5fau},
    {0x8fa475791a569d10u, 0xf96e017d694487bcu}, {0xb38d92d760ec4455u, 0x37c981dcc395a9acu},
    {0xe070f78d3927556au, 0x85bbe253f47b1417u}, {0x8c469ab843b89562u, 0x93956d7478ccec8eu},
    {0xaf58416654a6babbu, 0x387ac8d1970027b2u}, {0xdb2e51bfe9d0696au, 0x06997b05fcc0319eu},
    {0x88fcf317f22241e2u, 0x441fece3bdf81f03u}, {0xab3c2fddeeaad25au, 0xd527e81cad7626c3u},
    {0xd60b3bd56a5586f1u, 0x8a71e223d8d3b074u}, {0x85c7056562757456u, 0xf6872d5667844e49u},
    {0xa738c6bebb12d16cu, 0xb428f8ac016561dbu}, {0xd106f86e69d785c7u, 0xe13336d701beba52u},
    {0x82a45b450226b39cu, 0xecc0024661173473u}, {0xa34d721642b06084u, 0x27f002d7f95d0190u},
    {0xcc20ce9bd35c78a5u, 0x31ec038df7b441f4u}, {0xff290242c83396ceu, 0x7e67047175a15271u},
    {0x9f79a169bd203e41u, 0x0f0062c6e984d386u}, {0xc75809c42c684dd1u, 0x52c07b78a3e60868u},
    {0xf92e0c3537826145u, 0xa7709a56ccdf8a82u}, {0x9bbcc7a142b17ccbu, 0x88a66076400bb691u},
    {0xc2abf989935ddbfeu, 0x6acff893d00ea435u}, {0xf356f7ebf83552feu, 0x0583f6b8c4124d43u},
    {0x98165af37b2153deu, 0xc3727a337a8b704au}, {0xbe1bf1b059e9a8d6u, 0x744f18c0592e4c5cu},
    {0xeda2ee1c7064130cu, 0x1162def06f79df73u}, {0x9485d4d1c63e8be7u, 0x8addcb5645ac2ba8u},
    {0xb9a74a0637ce2ee1u, 0x6d953e2bd7173692u}, {0xe8111c87c5c1ba99u, 0xc8fa8db6ccdd0437u},
    {0x910ab1d4db9914a0u, 0x1d9c9892400a22a2u}, {0xb54d5e4a127f59c8u, 0x2503beb6d00cab4bu},
    {0xe2a0b5dc971f303au, 0x2e44ae64840fd61du}, {0x8da471a9de737e24u, 0x5ceaecfed289e5d2u},
    {0xb10d8e1456105dadu, 0x7425a83e872c5f47u}, {0xdd50f1996b947518u, 0xd12f124e28f77719u},
    {0x8a5296ffe33cc92fu, 0x82bd6b70d99aaa6fu}, {0xace73cbfdc0bfb7bu, 0x636cc64d1001550bu},
    {0xd8210befd30efa5au, 0x3c47f7e05401aa4eu}, {0x8714a775e3e95c78u, 0x65acfaec34810a71u},
    {0xa8d9d1535ce3b396u, 0x7f1839a741a14d0du}, {0xd31045a8341ca07cu, 0x1ede48111209a050u},
    {0x83ea2b892091e44du, 0x934aed0aab460432u}, {0xa4e4b66b68b65d60u, 0xf81da84d5617853fu},
    {0xce1de40642e3f4b9u, 0x36251260ab9d668eu}, {0x80d2ae83e9ce78f3u, 0xc1d72b7c6b426019u},
    {0xa1075a24e4421730u, 0xb24cf65b8612f81fu}, {0xc94930ae1d529cfcu, 0xdee033f26797b627u},
    {0xfb9b7cd9a4a7443cu, 0x169840ef017da3b1u}, {0x9d412e0806e88aa5u, 0x8e1f289560ee864eu},
    {0xc491798a08a2ad4eu, 0xf1a6f2bab92a27e2u}, {0xf5b5d7ec8acb58a2u, 0xae10af696774b1dbu},
    {0x9991a6f3d6bf1765u, 0xacca6da1e0a8ef29u}, {0xbff610b0cc6edd3fu, 0x17fd090a58d32af3u},
    {0xeff394dcff8a948eu, 0xddfc4b4cef07f5b0u}, {0x95f83d0a1fb69cd9u, 0x4abdaf101564f98eu},
    {0xbb764c4ca7a4440fu, 0x9d6d1ad41abe37f1u}, {0xea53df5fd18d5513u, 0x84c86189216dc5edu},
    {0x92746b9be2f8552cu, 0x32fd3cf5b4e49bb4u}, {0xb7118682dbb66a77u, 0x3fbc8c33221dc2a1u},
    {0xe4d5e82392a40515u, 0x0fabaf3feaa5334au}, {0x8f05b1163ba6832du, 0x29cb4d87f2a7400eu},
    {0xb2c71d5bca9023f8u, 0x743e20e9ef511012u}, {0xdf78e4b2bd342cf6u, 0x914da9246b255416u},
    {0x8bab8eefb6409c1au, 0x1ad089b6c2f7548eu}, {0xae9672aba3d0c320u, 0xa184ac2473b529b1u},
    {0xda3c0f568cc4f3e8u, 0xc9e5d72d90a2741eu}, {0x8865899617fb1871u, 0x7e2fa67c7a658892u},
    {0xaa7eebfb9df9de8du, 0xddbb901b98feeab7u}, {0xd51ea6fa85785631u, 0x552a74227f3ea565u},
    {0x8533285c936b35deu, 0xd53a88958f87275fu}, {0xa67ff273b8460356u, 0x8a892abaf368f137u},
    {0xd01fef10a657842cu, 0x2d2b7569b0432d85u}, {0x8213f56a67f6b29bu, 0x9c3b29620e29fc73u},
    {0xa298f2c501f45f42u, 0x8349f3ba91b47b8fu}, {0xcb3f2f7642717713u, 0x241c70a936219a73u},
    {0xfe0efb53d30dd4d7u, 0xed238cd383aa0110u}, {0x9ec95d1463e8a506u, 0xf4363804324a40aau},
    {0xc67bb4597ce2ce48u, 0xb143c6053edcd0d5u}, {0xf81aa16fdc1b81dau, 0xdd94b7868e94050au},
    {0x9b10a4e5e9913128u, 0xca7cf2b4191c8326u}, {0xc1d4ce1f63f57d72u, 0xfd1c2f611f63a3f0u},
    {0xf24a01a73cf2dccfu, 0xbc633b39673c8cecu}, {0x976e41088617ca01u, 0xd5be0503e085d813u},
    {0xbd49d14aa79dbc82u, 0x4b2d8644d8a74e18u}, {0xec9c459d51852ba2u, 0xddf8e7d60ed1219eu},
    {0x93e1ab8252f33b45u, 0xcabb90e5c942b503u}, {0xb8da1662e7b00a17u, 0x3d6a751f3b936243u},
    {0xe7109bfba19c0c9du, 0x0cc512670a783ad4u}, {0x906a617d450187e2u, 0x27fb2b80668b24c5u},
    {0xb484f9dc9641e9dau, 0xb1f9f660802dedf6u}, {0xe1a63853bbd26451u, 0x5e7873f8a0396973u},
    {0x8d07e33455637eb2u, 0xdb0b487b6423e1e8u}, {0xb049dc016abc5e5fu, 0x91ce1a9a3d2cda62u},
    {0xdc5c5301c56b75f7u, 0x7641a140cc7810fbu}, {0x89b9b3e11b6329bau, 0xa9e904c87fcb0a9du},
    {0xac2820d9623bf429u, 0x546345fa9fbdcd44u}, {0xd732290fbacaf133u, 0xa97c177947ad4095u},
    {0x867f59a9d4bed6c0u, 0x49ed8eabcccc485du}, {0xa81f301449ee8c70u, 0x5c68f256bfff5a74u},
    {0xd226fc195c6a2f8cu, 0x73832eec6fff3111u}, {0x83585d8fd9c25db7u, 0xc831fd53c5ff7eabu},
    {0xa42e74f3d032f525u, 0xba3e7ca8b77f5e55u}, {0xcd3a1230c43fb26fu, 0x28ce1bd2e55f35ebu},
    {0x80444b5e7aa7cf85u, 0x7980d163cf5b81b3u}, {0xa0555e361951c366u, 0xd7e105bcc332621fu},
    {0xc86ab5c39fa63440u, 0x8dd9472bf3fefaa7u}, {0xfa856334878fc150u, 0xb14f98f6f0feb951u},
    {0x9c935e00d4b9d8d2u, 0x6ed1bf9a569f33d3u}, {0xc3b8358109e84f07u, 0x0a862f80ec4700c8u},
    {0xf4a642e14c6262c8u, 0xcd27bb612758c0fau}, {0x98e7e9cccfbd7dbdu, 0x8038d51cb897789cu},
    {0xbf21e44003acdd2cu, 0xe0470a63e6bd56c3u}, {0xeeea5d5004981478u, 0x1858ccfce06cac74u},
    {0x95527a5202df0ccbu, 0x0f37801e0c43ebc8u}, {0xbaa718e68396cffdu, 0xd30560258f54e6bau},
    {0xe950df20247c83fdu, 0x47c6b82ef32a2069u}, {0x91d28b7416cdd27eu, 0x4cdc331d57fa5441u},
    {0xb6472e511c81471du, 0xe0133fe4adf8e952u}, {0xe3d8f9e563a198e5u, 0x58180fddd97723a6u},
    {0x8e679c2f5e44ff8fu, 0x570f09eaa7ea7648u},
};

static int el_parse(const char *s, size_t n, double *out) {
    size_t i = 0;
    int neg = s[0] == '-';
    i += (size_t)neg;
    uint64_t w = 0;
    int nd = 0;   /* significant digits taken into w */
    int64_t q = 0; /* w * 10^q */
    for (; i < n && s[i] >= '0' && s[i] <= '9'; i++) {
        if (nd || s[i] != '0') {
            if (nd == 19)
                return 0;
            w = w * 10 + (uint64_t)(s[i] - '0');
            nd++;
        }
    }
    if (i < n && s[i] == '.') {
        for (i++; i < n && s[i] >= '0' && s[i] <= '9'; i++) {
            if (nd || s[i] != '0') {
                if (nd == 19)
                    return 0;
                w = w * 10 + (uint64_t)(s[i] - '0');
                nd++;
            }
            q--;
        }
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        int xneg = i < n && s[i] == '-';
        if (i < n && (s[i] == '-' || s[i] == '+'))
            i++;
        int64_t x = 0;
        for (; i < n && s[i] >= '0' && s[i] <= '9'; i++) {
            if (x >= 100000)
                return 0; /* an exponent this large is never dropped: a long digit run can bring q back into
                             range ("0.<99,999 zeros>1e1000000" is Infinity), so strtod takes the whole number */
            x = x * 10 + (s[i] - '0');
        }
        q += xneg ? -x : x;
    }
    if (w == 0) {
        *out = neg ? -0.0 : 0.0;
        return 1;
    }
    if (q < -342 || q > 308)
        return 0;
    int lz = __builtin_clzll(w);
    w <<= lz;
    const uint64_t *p = EL_POW5[q + 342];
    unsigned __int128 pr = (unsigned __int128)w * p[0];
    uint64_t hi = (uint64_t)(pr >> 64), lo = (uint64_t)pr;
    if ((hi & 0x1FF) == 0x1FF) { /* the truncated product may be off in the bits that round: add the low word */
        unsigned __int128 p2 = (unsigned __int128)w * p[1];
        uint64_t h2 = (uint64_t)(p2 >> 64);
        lo += h2;
        if (h2 > lo)
            hi++;
        if (lo == UINT64_MAX && (q < -27 || q > 55))
            return 0; /* still ambiguous */
    }
    int upper = (int)(hi >> 63);
    uint64_t m = hi >> (upper + 9);
    int64_t e2 = ((((152170 + 65536) * q) >> 16) + 63) + upper - lz + 1023;
    if (e2 <= 0 || e2 >= 0x7FF)
        return 0; /* subnormal or out of range: strtod */
    if (lo <= 1 && q >= -4 && q <= 23 && (m & 3) == 1 && (m << (upper + 9)) == hi)
        m &= ~(uint64_t)1; /* exactly halfway: round to even */
    m += m & 1;
    m >>= 1;
    if (m >= (2ull << 52)) {
        m = 1ull << 52;
        e2++;
    }
    m &= ~(1ull << 52);
    if (e2 >= 0x7FF)
        return 0;
    uint64_t bits = ((uint64_t)neg << 63) | ((uint64_t)e2 << 52) | m;
    memcpy(out, &bits, sizeof(*out));
    return 1;
}

static void py_number(PlasmBuf *b, const char *s, size_t n) {
    size_t k = 0;
    while (k < n && s[k] != '.' && s[k] != 'e' && s[k] != 'E')
        k++;
    if (k == n) { /* an integer */
        if (n == 2 && s[0] == '-' && s[1] == '0')
            plasm_buf_putc(b, '0');
        else
            plasm_buf_put(b, s, n);
        return;
    }
    double d;
    if (!el_parse(s, n, &d))
        d = strtod(s, NULL); /* s is a NUL-terminated JSON number; out of range: +-HUGE_VAL or +-0 */
    char o[32];
    plasm_buf_put(b, o, py_float_str(o, d));
}

static void json_write(PlasmBuf *b, const PlasmJson *v, int style, int ascii) {
    const char *comma = style ? ", " : ",";
    const char *colon = style ? ": " : ":";
    switch (v->type) {
    case PLASM_JSON_NULL: plasm_buf_puts(b, "null"); break;
    case PLASM_JSON_TRUE: plasm_buf_puts(b, "true"); break;
    case PLASM_JSON_FALSE: plasm_buf_puts(b, "false"); break;
    case PLASM_JSON_NUMBER:
        if (style)
            py_number(b, v->str, v->len);
        else
            plasm_buf_put(b, v->str, v->len);
        break;
    case PLASM_JSON_STRING: plasm_buf_json_str(b, v->str, v->len, ascii); break;
    case PLASM_JSON_ARRAY:
        plasm_buf_putc(b, '[');
        for (size_t i = 0; i < v->n; i++) {
            if (i)
                plasm_buf_puts(b, comma);
            json_write(b, v->items[i], style, ascii);
        }
        plasm_buf_putc(b, ']');
        break;
    case PLASM_JSON_OBJECT:
        plasm_buf_putc(b, '{');
        for (size_t i = 0; i < v->n; i++) {
            if (i)
                plasm_buf_puts(b, comma);
            plasm_buf_json_str(b, v->keys[i], v->key_lens[i], ascii);
            plasm_buf_puts(b, colon);
            json_write(b, v->items[i], style, ascii);
        }
        plasm_buf_putc(b, '}');
        break;
    }
}

void plasm_json_write(PlasmBuf *b, const PlasmJson *v, int style) { json_write(b, v, style, 0); }

/* ============================================================================ names, UTF-8 */

int plasm_tool_name_valid(const char *s, size_t n) {
    if (!s || !n)
        return 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x20 || c == 0x7F || c == '<' || c == '>')
            return 0;
    }
    return 1;
}

size_t plasm_utf8_prefix(const char *s, size_t n, size_t max) {
    if (n <= max)
        return n;
    size_t k = max;
    while (k > 0 && ((unsigned char)s[k] & 0xC0) == 0x80)
        k--;
    return k;
}

/* Python str.isspace(): what str.strip() and the template's trim filter remove */
static int py_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

/* str.strip() on valid UTF-8 */
static void py_strip(const char **s, size_t *n) {
    const unsigned char *u = (const unsigned char *)*s;
    size_t a = 0, e = *n;
    while (a < e) {
        uint32_t cp;
        size_t l = utf8_dec(u + a, e - a, &cp);
        if (!l || !py_space(cp))
            break;
        a += l;
    }
    while (e > a) {
        size_t st = e - 1;
        while (st > a && (u[st] & 0xC0) == 0x80 && e - st < 4)
            st--;
        uint32_t cp;
        size_t l = utf8_dec(u + st, e - st, &cp);
        if (l != e - st || !py_space(cp))
            break;
        e = st;
    }
    *s += a;
    *n = e - a;
}

/* ============================================================================ request options */

const char *const plasm_effort_names[4] = {"off", "low", "high", "xhigh"};
const char *const plasm_template_kwargs[] = {"enable_thinking", "reasoning_effort", "preserve_thinking", NULL};

/* length up to the first NUL (for %.*s of a string that may hold NUL bytes) */
static size_t zlen(const char *s, size_t n) {
    const char *z = memchr(s, 0, n);
    return z ? (size_t)(z - s) : n;
}

static int fail400(char *err, size_t errn, const char *msg) {
    if (err && errn)
        snprintf(err, errn, "%s", msg);
    return 400;
}

/* function object of a tool entry ({"type": "function", "function": {...}} or a bare function) */
static const PlasmJson *tool_function(const PlasmJson *tool) {
    const PlasmJson *f = plasm_json_get(tool, "function");
    if (f && f->type == PLASM_JSON_OBJECT)
        return f;
    if (plasm_json_get(tool, "name") && !plasm_json_get(tool, "type"))
        return tool;
    return NULL;
}

static int effort_from_str(const PlasmJson *v) {
    if (!v || v->type != PLASM_JSON_STRING)
        return -1;
    if (plasm_json_is_str(v, "none"))
        return PLASM_EFFORT_OFF;
    for (int i = 0; i < 4; i++)
        if (plasm_json_is_str(v, plasm_effort_names[i]))
            return i;
    return -1;
}

static int is_nullish(const PlasmJson *v) { return !v || v->type == PLASM_JSON_NULL; }

static int json_equal_scalar(const PlasmJson *a, const PlasmJson *b) {
    if (a->type != b->type)
        return 0;
    if (a->type == PLASM_JSON_STRING || a->type == PLASM_JSON_NUMBER)
        return a->len == b->len && memcmp(a->str, b->str, a->len) == 0;
    return a->type != PLASM_JSON_ARRAY && a->type != PLASM_JSON_OBJECT;
}

/* top-level field or chat_template_kwargs field; 400 when both are present and differ */
static int pick_field(const PlasmJson *body, const char *key, const PlasmJson **out, char *err, size_t errn) {
    const PlasmJson *a = plasm_json_get(body, key);
    const PlasmJson *kw = plasm_json_get(body, "chat_template_kwargs");
    const PlasmJson *b = kw ? plasm_json_get(kw, key) : NULL;
    if (is_nullish(a))
        a = NULL;
    if (is_nullish(b))
        b = NULL;
    if (a && b && !json_equal_scalar(a, b)) {
        if (err && errn)
            snprintf(err, errn, "%s and chat_template_kwargs.%s disagree", key, key);
        return 400;
    }
    *out = a ? a : b;
    return 0;
}

int plasm_chat_resolve_options(const PlasmJson *body, PlasmChatOptions *o, int check_effort, char *err,
                               size_t errn) {
    PlasmChatOptions r = {PLASM_EFFORT_HIGH, 0, 1, 1};
    if (!body || body->type != PLASM_JSON_OBJECT)
        return fail400(err, errn, "body must be a JSON object");
    const PlasmJson *kw = plasm_json_get(body, "chat_template_kwargs");
    if (!is_nullish(kw) && kw->type != PLASM_JSON_OBJECT)
        return fail400(err, errn, "chat_template_kwargs must be an object");
    /* chat_template_kwargs reach the template (and, in the proxy, apply_chat_template): only the model options */
    for (size_t i = 0; kw && kw->type == PLASM_JSON_OBJECT && i < kw->n; i++) {
        int ok = 0;
        for (size_t k = 0; plasm_template_kwargs[k]; k++)
            if (kw->key_lens[i] == strlen(plasm_template_kwargs[k]) &&
                !memcmp(kw->keys[i], plasm_template_kwargs[k], kw->key_lens[i]))
                ok = 1;
        if (!ok) {
            if (err && errn)
                snprintf(err, errn,
                         "chat_template_kwargs.%.*s is not supported; allowed keys: enable_thinking, "
                         "reasoning_effort, preserve_thinking",
                         (int)plasm_utf8_prefix(kw->keys[i], zlen(kw->keys[i], kw->key_lens[i]), 64),
                         kw->keys[i]);
            return 400;
        }
    }

    /* tools */
    size_t ntools = 0;
    const PlasmJson *tools = plasm_json_get(body, "tools");
    if (!is_nullish(tools)) {
        if (tools->type != PLASM_JSON_ARRAY)
            return fail400(err, errn, "tools must be an array");
        for (size_t i = 0; i < tools->n; i++) {
            const PlasmJson *t = tools->items[i];
            if (t->type != PLASM_JSON_OBJECT)
                return fail400(err, errn, "each tool must be an object");
            const PlasmJson *ty = plasm_json_get(t, "type");
            if (!is_nullish(ty) && !plasm_json_is_str(ty, "function"))
                return fail400(err, errn, "only tools of type \"function\" are supported");
            const PlasmJson *f = tool_function(t);
            if (!f)
                return fail400(err, errn, "each tool needs a \"function\" object");
            const PlasmJson *nm = plasm_json_get(f, "name");
            if (!nm || nm->type != PLASM_JSON_STRING || nm->len == 0)
                return fail400(err, errn, "each tool function needs a non-empty \"name\"");
            if (!plasm_tool_name_valid(nm->str, nm->len))
                return fail400(err, errn, "tool function names must not contain control characters, '<' or '>'");
            const PlasmJson *pa = plasm_json_get(f, "parameters");
            if (!is_nullish(pa) && pa->type != PLASM_JSON_OBJECT)
                return fail400(err, errn, "tool function \"parameters\" must be a JSON Schema object");
            const PlasmJson *st = plasm_json_get(f, "strict");
            const PlasmJson *st2 = plasm_json_get(t, "strict");
            if ((st && st->type == PLASM_JSON_TRUE) || (st2 && st2->type == PLASM_JSON_TRUE))
                return fail400(err, errn,
                               "strict: true tool schemas need constrained decoding, which this server does "
                               "not support yet; omit strict or set it to false");
        }
        ntools = tools->n;
    }

    /* tool_choice */
    int choice_none = 0;
    const PlasmJson *tc = plasm_json_get(body, "tool_choice");
    if (!is_nullish(tc)) {
        if (tc->type == PLASM_JSON_STRING) {
            if (plasm_json_is_str(tc, "none"))
                choice_none = 1;
            else if (plasm_json_is_str(tc, "required"))
                return fail400(err, errn,
                               "tool_choice \"required\" needs constrained decoding, which this server does not "
                               "support yet; use \"auto\" or \"none\"");
            else if (!plasm_json_is_str(tc, "auto"))
                return fail400(err, errn, "tool_choice must be \"auto\" or \"none\"");
        } else if (tc->type == PLASM_JSON_OBJECT) {
            return fail400(err, errn,
                           "a named tool_choice needs constrained decoding, which this server does not support "
                           "yet; use \"auto\" or \"none\"");
        } else {
            return fail400(err, errn, "tool_choice must be \"auto\" or \"none\"");
        }
    }
    const PlasmJson *ptc = plasm_json_get(body, "parallel_tool_calls");
    if (!is_nullish(ptc)) {
        if (ptc->type != PLASM_JSON_TRUE && ptc->type != PLASM_JSON_FALSE)
            return fail400(err, errn, "parallel_tool_calls must be a boolean");
        r.parallel_tool_calls = ptc->type == PLASM_JSON_TRUE;
    }
    r.tools_active = ntools > 0 && !choice_none;

    /* reasoning effort */
    const PlasmJson *re = NULL, *et = NULL;
    int rc = pick_field(body, "reasoning_effort", &re, err, errn);
    if (rc)
        return rc;
    rc = pick_field(body, "enable_thinking", &et, err, errn);
    if (rc)
        return rc;
    if (et && et->type != PLASM_JSON_TRUE && et->type != PLASM_JSON_FALSE)
        return fail400(err, errn, "enable_thinking must be a boolean");
    int eff = -1; /* -1: not given */
    if (re) {
        if (check_effort) {
            eff = effort_from_str(re);
            if (eff < 0)
                return fail400(err, errn, "reasoning_effort must be one of \"off\", \"low\", \"high\", \"xhigh\"");
        } else if (re->type == PLASM_JSON_STRING) {
            eff = (plasm_json_is_str(re, "off") || plasm_json_is_str(re, "none")) ? PLASM_EFFORT_OFF
                                                                                   : PLASM_EFFORT_HIGH;
        } else {
            return fail400(err, errn, "reasoning_effort must be a string");
        }
    }
    if (et && et->type == PLASM_JSON_FALSE) {
        if (eff > PLASM_EFFORT_OFF)
            return fail400(err, errn, "enable_thinking is false but reasoning_effort asks for reasoning");
        eff = PLASM_EFFORT_OFF;
    } else if (et && et->type == PLASM_JSON_TRUE) {
        if (eff == PLASM_EFFORT_OFF)
            return fail400(err, errn, "enable_thinking is true but reasoning_effort is \"off\"");
        if (eff < 0)
            eff = PLASM_EFFORT_HIGH;
    }
    r.effort = eff < 0 ? PLASM_EFFORT_HIGH : eff;
    const PlasmJson *pt = NULL;
    rc = pick_field(body, "preserve_thinking", &pt, err, errn);
    if (rc)
        return rc;
    if (pt && pt->type != PLASM_JSON_TRUE && pt->type != PLASM_JSON_FALSE)
        return fail400(err, errn, "preserve_thinking must be a boolean");
    r.preserve_thinking = !pt || pt->type == PLASM_JSON_TRUE;
    if (o)
        *o = r;
    return 0;
}

int plasm_tool_validate_request(const char *json, size_t n, int check_effort, char *err, size_t errn) {
    PlasmJsonDoc *d = plasm_json_parse(json, n, err, errn);
    if (!d)
        return 400;
    int rc = plasm_chat_resolve_options(plasm_json_root(d), NULL, check_effort, err, errn);
    plasm_json_free(d);
    return rc;
}

int plasm_tool_request_options(const char *json, size_t n, int *effort, int *preserve_thinking, char *err,
                               size_t errn) {
    PlasmJsonDoc *d = plasm_json_parse(json, n, err, errn);
    if (!d)
        return 400;
    PlasmChatOptions o;
    int rc = plasm_chat_resolve_options(plasm_json_root(d), &o, 1, err, errn);
    plasm_json_free(d);
    if (!rc) {
        if (effort)
            *effort = o.effort;
        if (preserve_thinking)
            *preserve_thinking = o.preserve_thinking;
    }
    return rc;
}

/* ============================================================================ chat template */

const char *const plasm_ctl_text[PLASM_CTL_N] = {"<|im_start|>", "<|im_end|>",  "<think>",
                                                 "</think>",     "<tool_call>", "</tool_call>"};

void plasm_prompt_free(PlasmPrompt *p) {
    plasm_buf_free(&p->text);
    free(p->segs);
    p->segs = NULL;
    p->nsegs = p->cap = 0;
}

static void seg_add(PlasmPrompt *p, PlasmSegKind k, int ctl, const char *s, size_t n) {
    if (k != PLASM_SEG_CONTROL && n == 0)
        return;
    if (k == PLASM_SEG_CONTROL) {
        s = plasm_ctl_text[ctl];
        n = strlen(s);
    }
    size_t off = p->text.n;
    plasm_buf_put(&p->text, s, n);
    if (k != PLASM_SEG_CONTROL && p->nsegs && p->segs[p->nsegs - 1].kind == k &&
        p->segs[p->nsegs - 1].off + p->segs[p->nsegs - 1].len == off) {
        p->segs[p->nsegs - 1].len += n;
        return;
    }
    if (p->nsegs == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 64;
        PlasmSeg *ns = realloc(p->segs, p->cap * sizeof(*ns));
        if (!ns)
            oom();
        p->segs = ns;
    }
    p->segs[p->nsegs++] = (PlasmSeg){k, ctl, off, n};
}

static void ctl(PlasmPrompt *p, int c) { seg_add(p, PLASM_SEG_CONTROL, c, NULL, 0); }
static void tpl(PlasmPrompt *p, const char *s) { seg_add(p, PLASM_SEG_TEMPLATE, 0, s, strlen(s)); }
static void dat(PlasmPrompt *p, const char *s, size_t n) { seg_add(p, PLASM_SEG_DATA, 0, s, n); }

static int is_sp(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

static void strip(const char **s, size_t *n) {
    while (*n && is_sp((unsigned char)(*s)[0])) {
        (*s)++;
        (*n)--;
    }
    while (*n && is_sp((unsigned char)(*s)[*n - 1]))
        (*n)--;
}

/* message content -> text (string, null, or text parts); 400 on other parts. Other JSON values are written
 * as Python's json.dumps writes them (", ", ": ", ASCII escapes), as PR #104's renderer does. */
static int content_text(const PlasmJson *c, PlasmBuf *out, char *err, size_t errn) {
    out->n = 0;
    plasm_buf_reserve(out, 0);
    out->p[0] = 0;
    if (is_nullish(c))
        return 0;
    if (c->type == PLASM_JSON_STRING) {
        plasm_buf_put(out, c->str, c->len);
        return 0;
    }
    if (c->type == PLASM_JSON_ARRAY) {
        for (size_t i = 0; i < c->n; i++) {
            const PlasmJson *it = c->items[i];
            if (it->type == PLASM_JSON_STRING) {
                plasm_buf_put(out, it->str, it->len);
            } else if (it->type == PLASM_JSON_OBJECT && plasm_json_is_str(plasm_json_get(it, "type"), "text")) {
                const PlasmJson *t = plasm_json_get(it, "text");
                if (t && t->type == PLASM_JSON_STRING)
                    plasm_buf_put(out, t->str, t->len);
                else if (!is_nullish(t))
                    return fail400(err, errn, "text content parts need a string \"text\"");
            } else {
                return fail400(err, errn, "only text content parts are supported");
            }
        }
        return 0;
    }
    json_write(out, c, 1, 1);
    return 0;
}

static const char TOOLS_HEAD[] =
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
static const char TOOLS_TAIL[] =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
    "</parameter>\n</function>\n</tool_call>";

/* as the Qwen4 template: a {"type": "function", "function": ...} spec as given; a spec with "function" but no
   (or a null) "type" as {"type": "function", "function": <its function>} (other keys dropped); a bare
   function object wrapped */
static void render_tool_def(PlasmPrompt *p, const PlasmJson *t, PlasmBuf *tmp) {
    tmp->n = 0;
    const PlasmJson *f = plasm_json_get(t, "function");
    if (f && plasm_json_is_str(plasm_json_get(t, "type"), "function")) {
        plasm_json_write(tmp, t, 1);
    } else if (f) {
        plasm_buf_puts(tmp, "{\"type\": \"function\", \"function\": ");
        plasm_json_write(tmp, f, 1);
        plasm_buf_putc(tmp, '}');
    } else { /* a bare function object: wrap it */
        plasm_buf_puts(tmp, "{\"type\": \"function\", \"function\": ");
        plasm_json_write(tmp, t, 1);
        plasm_buf_putc(tmp, '}');
    }
    dat(p, tmp->p, tmp->n);
    tpl(p, "\n");
}

/* keep_reasoning = 0: preserve_thinking is false and the turn is before the last user turn */
static int render_assistant(PlasmPrompt *p, const PlasmJson *m, int keep_reasoning, size_t *budget, PlasmBuf *tmp,
                            char *err, size_t errn) {
    ctl(p, PLASM_CTL_IM_START);
    tpl(p, "assistant\n");
    ctl(p, PLASM_CTL_THINK);
    /* m.get("reasoning_content", m.get("reasoning")): an explicit null reasoning_content is no reasoning */
    const PlasmJson *r = plasm_json_get(m, "reasoning_content");
    if (!r)
        r = plasm_json_get(m, "reasoning");
    int rc = content_text(r, tmp, err, errn);
    if (rc)
        return rc;
    const char *s = tmp->p;
    size_t n = tmp->n;
    py_strip(&s, &n);
    if (keep_reasoning)
        dat(p, s, n);
    ctl(p, PLASM_CTL_THINK_END);
    rc = content_text(plasm_json_get(m, "content"), tmp, err, errn);
    if (rc)
        return rc;
    s = tmp->p;
    n = tmp->n;
    py_strip(&s, &n);
    dat(p, s, n);
    const PlasmJson *tcs = plasm_json_get(m, "tool_calls");
    if (!is_nullish(tcs)) {
        if (tcs->type != PLASM_JSON_ARRAY)
            return fail400(err, errn, "assistant tool_calls must be an array");
        for (size_t i = 0; i < tcs->n; i++) {
            const PlasmJson *tc = tcs->items[i];
            const PlasmJson *f = tc->type == PLASM_JSON_OBJECT ? plasm_json_get(tc, "function") : NULL;
            if (!f || f->type != PLASM_JSON_OBJECT)
                return fail400(err, errn, "each assistant tool call needs a \"function\" object");
            const PlasmJson *nm = plasm_json_get(f, "name");
            if (!nm || nm->type != PLASM_JSON_STRING || !nm->len)
                return fail400(err, errn, "each assistant tool call needs a function name");
            if (!plasm_tool_name_valid(nm->str, nm->len))
                return fail400(err, errn, "tool function names must not contain control characters, '<' or '>'");
            const PlasmJson *a = plasm_json_get(f, "arguments");
            PlasmJsonDoc *ad = NULL;
            if (a && a->type == PLASM_JSON_STRING) {
                const char *as = a->str;
                size_t al = a->len;
                strip(&as, &al);
                if (al) {
                    /* one budget for every embedded document: string-encoded arguments must not get around the
                       request's JSON value cap (*budget values left; SIZE_MAX = no cap) */
                    int too_many = 0;
                    if (*budget == 0) {
                        too_many = 1;
                    } else {
                        ad = plasm_json_parse_max(as, al, *budget == SIZE_MAX ? 0 : *budget, &too_many, NULL, 0);
                        if (ad && *budget != SIZE_MAX)
                            *budget -= ad->values;
                    }
                    if (too_many) {
                        if (err && errn)
                            snprintf(err, errn, "the request has too many JSON values (tool call arguments included)");
                        return 413;
                    }
                    a = ad ? plasm_json_root(ad) : NULL;
                    if (!a || a->type != PLASM_JSON_OBJECT) {
                        plasm_json_free(ad);
                        return fail400(err, errn, "tool call arguments must be a JSON object");
                    }
                } else {
                    a = NULL;
                }
            } else if (!is_nullish(a) && a->type != PLASM_JSON_OBJECT) {
                return fail400(err, errn, "tool call arguments must be a JSON object");
            }
            ctl(p, PLASM_CTL_TOOL_CALL);
            tpl(p, "\n<function=");
            dat(p, nm->str, nm->len);
            tpl(p, ">\n");
            if (a && a->type == PLASM_JSON_OBJECT) {
                for (size_t k = 0; k < a->n; k++) {
                    tpl(p, "<parameter=");
                    dat(p, a->keys[k], a->key_lens[k]);
                    tpl(p, ">\n");
                    const PlasmJson *v = a->items[k];
                    if (v->type == PLASM_JSON_STRING) {
                        dat(p, v->str, v->len);
                    } else {
                        tmp->n = 0;
                        plasm_json_write(tmp, v, 1);
                        dat(p, tmp->p, tmp->n);
                    }
                    tpl(p, "\n</parameter>\n");
                }
            }
            plasm_json_free(ad);
            tpl(p, "</function>\n");
            ctl(p, PLASM_CTL_TOOL_CALL_END);
        }
    }
    ctl(p, PLASM_CTL_IM_END);
    tpl(p, "\n");
    return 0;
}

static int render_simple(PlasmPrompt *p, const char *role, const PlasmJson *m, int tool, PlasmBuf *tmp, char *err,
                         size_t errn) {
    int rc = content_text(plasm_json_get(m, "content"), tmp, err, errn);
    if (rc)
        return rc;
    ctl(p, PLASM_CTL_IM_START);
    tpl(p, role);
    tpl(p, "\n");
    dat(p, tmp->p, tmp->n);
    if (tool)
        tpl(p, "\n");
    ctl(p, PLASM_CTL_IM_END);
    tpl(p, "\n");
    return 0;
}

/* the role string (exact, length-aware: "user\u0000x" is not "user") */
static int role_is(const PlasmJson *m, const char *role) { return plasm_json_is_str(plasm_json_get(m, "role"), role); }

typedef struct {
    const char *s;
    size_t n, idx;
} IdPos;

static int cmp_idpos(const void *a, const void *b) {
    const IdPos *x = a, *y = b;
    size_t m = x->n < y->n ? x->n : y->n;
    int c = m ? memcmp(x->s, y->s, m) : 0;
    if (c)
        return c;
    if (x->n != y->n)
        return x->n < y->n ? -1 : 1;
    return x->idx < y->idx ? -1 : x->idx > y->idx;
}

/* a run entry: pos = position of its tool call in a.tool_calls, idx = message index (pos values are distinct) */
typedef struct {
    size_t pos, idx;
} RunPos;

static int cmp_runpos(const void *a, const void *b) {
    const RunPos *x = a, *y = b;
    return x->pos < y->pos ? -1 : x->pos > y->pos;
}

/* order[] for a run of tool messages msgs[i..j) after assistant a: by tool_call_id position in a.tool_calls,
 * only when every message names a distinct id of that assistant turn. O(n log n): an id -> position table. */
static void tool_run_order(const PlasmJson *msgs, size_t i, size_t j, const PlasmJson *a, size_t *order) {
    for (size_t k = i; k < j; k++)
        order[k - i] = k;
    const PlasmJson *tcs = a ? plasm_json_get(a, "tool_calls") : NULL;
    if (!tcs || tcs->type != PLASM_JSON_ARRAY || j - i < 2 || !tcs->n)
        return;
    size_t n = j - i, nt = 0;
    IdPos *tab = malloc(tcs->n * sizeof(IdPos));
    RunPos *run = malloc(n * sizeof(RunPos));
    unsigned char *used = calloc(tcs->n, 1);
    if (!tab || !run || !used)
        oom();
    for (size_t t = 0; t < tcs->n; t++) {
        const PlasmJson *tid = plasm_json_get(tcs->items[t], "id");
        if (tid && tid->type == PLASM_JSON_STRING)
            tab[nt++] = (IdPos){tid->str, tid->len, t};
    }
    qsort(tab, nt, sizeof(IdPos), cmp_idpos);
    for (size_t k = 0; k < n; k++) {
        const PlasmJson *id = plasm_json_get(msgs->items[i + k], "tool_call_id");
        if (!id || id->type != PLASM_JSON_STRING)
            goto keep;
        /* lower bound: the first tool call with this id */
        IdPos key = {id->str, id->len, 0};
        size_t lo = 0, hi = nt;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (cmp_idpos(&tab[mid], &key) < 0)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo == nt || tab[lo].n != id->len || (id->len && memcmp(tab[lo].s, id->str, id->len)))
            goto keep;
        size_t found = tab[lo].idx;
        if (used[found])
            goto keep;
        used[found] = 1;
        run[k] = (RunPos){found, i + k};
    }
    qsort(run, n, sizeof(RunPos), cmp_runpos);
    for (size_t k = 0; k < n; k++)
        order[k] = run[k].idx;
keep:
    free(tab);
    free(run);
    free(used);
}

int plasm_render_qwen4_chat(const PlasmJson *body, PlasmPrompt *out, PlasmChatOptions *opts, char *err,
                            size_t errn) {
    return plasm_render_qwen4_chat_max(body, out, opts, SIZE_MAX, err, errn);
}

int plasm_render_qwen4_chat_max(const PlasmJson *body, PlasmPrompt *out, PlasmChatOptions *opts, size_t json_budget,
                                char *err, size_t errn) {
    PlasmChatOptions o;
    int rc = plasm_chat_resolve_options(body, &o, 1, err, errn);
    if (rc)
        return rc;
    const PlasmJson *msgs = plasm_json_get(body, "messages");
    if (!msgs || msgs->type != PLASM_JSON_ARRAY || msgs->n == 0)
        return fail400(err, errn, "messages must be a non-empty list");
    size_t last_user = (size_t)-1;
    for (size_t i = 0; i < msgs->n; i++) {
        const PlasmJson *m = msgs->items[i];
        if (m->type != PLASM_JSON_OBJECT)
            return fail400(err, errn, "each message must be an object");
        const PlasmJson *role = plasm_json_get(m, "role");
        if (!role || role->type != PLASM_JSON_STRING)
            return fail400(err, errn, "each message needs a string role");
        if (!role_is(m, "system") && !role_is(m, "developer") && !role_is(m, "user") && !role_is(m, "assistant") &&
            !role_is(m, "tool")) {
            if (err && errn) {
                size_t l = plasm_utf8_prefix(role->str, zlen(role->str, role->len), 64);
                snprintf(err, errn, "unsupported role '%.*s'", (int)l, role->str);
            }
            return 400;
        }
        if (role_is(m, "user"))
            last_user = i;
    }
    PlasmBuf tmp = {0};
    plasm_buf_reserve(&tmp, 256);
    PlasmPrompt p = {0};

    ctl(&p, PLASM_CTL_IM_START);
    tpl(&p, "system\nReasoning effort is set to ");
    tpl(&p, plasm_effort_names[o.effort]);
    tpl(&p, ".");
    if (o.tools_active) {
        const PlasmJson *tools = plasm_json_get(body, "tools");
        tpl(&p, TOOLS_HEAD);
        for (size_t i = 0; i < tools->n; i++)
            render_tool_def(&p, tools->items[i], &tmp);
        tpl(&p, TOOLS_TAIL);
    }
    ctl(&p, PLASM_CTL_IM_END);
    tpl(&p, "\n");

    size_t *order = malloc(msgs->n * sizeof(size_t));
    if (!order)
        oom();
    for (size_t i = 0; i < msgs->n && !rc;) {
        const PlasmJson *m = msgs->items[i];
        if (role_is(m, "tool")) {
            size_t j = i;
            while (j < msgs->n && role_is(msgs->items[j], "tool"))
                j++;
            const PlasmJson *prev = i > 0 && role_is(msgs->items[i - 1], "assistant") ? msgs->items[i - 1] : NULL;
            tool_run_order(msgs, i, j, prev, order);
            for (size_t k = i; k < j && !rc; k++)
                rc = render_simple(&p, "tool", msgs->items[order[k - i]], 1, &tmp, err, errn);
            i = j;
            continue;
        }
        if (role_is(m, "system") || role_is(m, "developer"))
            rc = render_simple(&p, "system", m, 0, &tmp, err, errn);
        else if (role_is(m, "user"))
            rc = render_simple(&p, "user", m, 0, &tmp, err, errn);
        else
            rc = render_assistant(&p, m, o.preserve_thinking || last_user == (size_t)-1 || i > last_user,
                                  &json_budget, &tmp, err, errn);
        i++;
    }
    free(order);
    plasm_buf_free(&tmp);
    if (rc) {
        plasm_prompt_free(&p);
        return rc;
    }
    ctl(&p, PLASM_CTL_IM_START);
    tpl(&p, "assistant\n");
    ctl(&p, PLASM_CTL_THINK);
    if (o.effort == PLASM_EFFORT_OFF)
        ctl(&p, PLASM_CTL_THINK_END);
    *out = p;
    if (opts)
        *opts = o;
    return 0;
}

char *plasm_render_qwen4_chat_flat(const char *json, size_t n, int *status, char *err, size_t errn) {
    PlasmJsonDoc *d = plasm_json_parse(json, n, err, errn);
    if (!d) {
        if (status)
            *status = 400;
        return NULL;
    }
    PlasmPrompt p = {0};
    int rc = plasm_render_qwen4_chat(plasm_json_root(d), &p, NULL, err, errn);
    plasm_json_free(d);
    if (status)
        *status = rc;
    if (rc)
        return NULL;
    char *s = p.text.p; /* NUL-terminated by plasm_buf_put */
    p.text.p = NULL;
    plasm_prompt_free(&p);
    return s;
}

void plasm_tool_free(void *p) { free(p); }

/* ============================================================================ streaming parser */

void plasm_tool_token_ids_qwen4(PlasmToolTokenIds *ids) {
    ids->think = 248068;
    ids->think_end = 248069;
    ids->tool_call = 248058;
    ids->tool_call_end = 248059;
}

typedef struct {
    PlasmBuf out, taken;
    unsigned char u8[4];
    int nu8, need;
    unsigned char lo, hi; /* allowed range of the next continuation byte */
    int at_start;         /* drop leading newlines */
    PlasmBuf ws;          /* trailing whitespace held back: dropped when a tag ends the section */
} Section;

typedef struct {
    char *id, *name, *args;
} ToolCall;

enum { ST_CONTENT = 0, ST_REASONING = 1, ST_TOOL = 2 };

struct PlasmToolParser {
    PlasmToolParserConfig cfg;
    PlasmJsonDoc *tools;
    int state;
    Section sec[2];
    PlasmBuf body;
    ToolCall *calls;
    size_t ncalls, cap;
    uint64_t rng;
    int finished, truncated;
    const char *finish;
};

static void sec_char(Section *s, const char *c, size_t n) {
    if (s->at_start && n == 1 && (c[0] == '\n' || c[0] == '\r'))
        return;
    s->at_start = 0;
    if (n == 1 && (c[0] == ' ' || c[0] == '\t' || c[0] == '\n' || c[0] == '\r')) {
        plasm_buf_put(&s->ws, c, 1);
        return;
    }
    if (s->ws.n) {
        plasm_buf_put(&s->out, s->ws.p, s->ws.n);
        s->ws.n = 0;
    }
    plasm_buf_put(&s->out, c, n);
}

static void sec_bad(Section *s) { sec_char(s, "\xEF\xBF\xBD", 3); }

/* Incremental UTF-8: invalid sequences become U+FFFD (one per maximal invalid subpart, as Python's
 * "replace" decoder does); an incomplete tail waits for the next token. */
static void sec_bytes(Section *s, const unsigned char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = b[i];
        if (s->nu8) {
            if (c >= s->lo && c <= s->hi) {
                s->u8[s->nu8++] = c;
                s->lo = 0x80;
                s->hi = 0xBF;
                if (s->nu8 == s->need) {
                    sec_char(s, (const char *)s->u8, (size_t)s->nu8);
                    s->nu8 = 0;
                }
                continue;
            }
            s->nu8 = 0;
            sec_bad(s);
            /* reprocess c as a fresh byte */
        }
        if (c < 0x80) {
            char ch = (char)c;
            sec_char(s, &ch, 1);
        } else if (c >= 0xC2 && c <= 0xF4) {
            s->u8[0] = c;
            s->nu8 = 1;
            s->need = c <= 0xDF ? 2 : c <= 0xEF ? 3 : 4;
            s->lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
            s->hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
        } else {
            sec_bad(s);
        }
    }
}

static void sec_end(Section *s, int by_tag) {
    if (s->nu8) {
        s->nu8 = 0;
        sec_bad(s);
    }
    if (!by_tag && s->ws.n)
        plasm_buf_put(&s->out, s->ws.p, s->ws.n);
    s->ws.n = 0;
    s->at_start = 1;
}

static const char *sec_take(Section *s, size_t *len) {
    PlasmBuf t = s->taken;
    s->taken = s->out;
    s->out = t;
    s->out.n = 0;
    if (s->out.p)
        s->out.p[0] = 0;
    if (len)
        *len = s->taken.n;
    return s->taken.p ? s->taken.p : "";
}

PlasmToolParser *plasm_tool_parser_new(const PlasmToolParserConfig *cfg, const char *tools_json, size_t tools_len) {
    PlasmToolParser *p = calloc(1, sizeof(*p));
    if (!p)
        oom();
    p->cfg = *cfg;
    if (tools_json && tools_len)
        p->tools = plasm_json_parse(tools_json, tools_len, NULL, 0);
    p->state = cfg->start_in_reasoning ? ST_REASONING : ST_CONTENT;
    p->sec[0].at_start = p->sec[1].at_start = 1;
    p->rng = cfg->id_seed ? cfg->id_seed : 0x9E3779B97F4A7C15ULL;
    return p;
}

void plasm_tool_parser_free(PlasmToolParser *p) {
    if (!p)
        return;
    for (int k = 0; k < 2; k++) {
        plasm_buf_free(&p->sec[k].out);
        plasm_buf_free(&p->sec[k].taken);
        plasm_buf_free(&p->sec[k].ws);
    }
    plasm_buf_free(&p->body);
    for (size_t i = 0; i < p->ncalls; i++) {
        free(p->calls[i].id);
        free(p->calls[i].name);
        free(p->calls[i].args);
    }
    free(p->calls);
    plasm_json_free(p->tools);
    free(p);
}

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static char *dupn(const char *s, size_t n) {
    char *r = malloc(n + 1);
    if (!r)
        oom();
    memcpy(r, s, n);
    r[n] = 0;
    return r;
}

static void add_call(PlasmToolParser *p, const char *name, size_t nl, const char *args, size_t al) {
    if (p->cfg.max_calls > 0 && p->ncalls >= (size_t)p->cfg.max_calls)
        return;
    if (p->ncalls == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 4;
        ToolCall *nc = realloc(p->calls, p->cap * sizeof(*nc));
        if (!nc)
            oom();
        p->calls = nc;
    }
    static const char al62[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    char id[5 + 24 + 1] = "call_";
    for (int k = 0; k < 24; k++)
        id[5 + k] = al62[rng_next(&p->rng) % 62];
    id[29] = 0;
    ToolCall *c = &p->calls[p->ncalls++];
    c->id = dupn(id, 29);
    c->name = dupn(name, nl);
    c->args = dupn(args, al);
}

/* ---- tool body parsing */

static const char *memfind(const char *h, size_t hn, const char *needle) {
    size_t nn = strlen(needle);
    if (nn > hn)
        return NULL;
    for (size_t i = 0; i + nn <= hn; i++)
        if (h[i] == needle[0] && memcmp(h + i, needle, nn) == 0)
            return h + i;
    return NULL;
}

/* JSON Schema types declared for parameter `key` of function `name` (bit set). */
enum { TY_STRING = 1, TY_INTEGER = 2, TY_NUMBER = 4, TY_BOOLEAN = 8, TY_OBJECT = 16, TY_ARRAY = 32, TY_NULL = 64 };

static int type_bit(const PlasmJson *t) {
    static const char *names[] = {"string", "integer", "number", "boolean", "object", "array", "null"};
    for (int k = 0; k < 7; k++)
        if (plasm_json_is_str(t, names[k]))
            return 1 << k;
    return 0;
}

static int schema_types(const PlasmJson *s, int depth) {
    if (!s || s->type != PLASM_JSON_OBJECT || depth > 4)
        return 0;
    int m = 0;
    const PlasmJson *t = plasm_json_get(s, "type");
    if (t && t->type == PLASM_JSON_STRING)
        m |= type_bit(t);
    else if (t && t->type == PLASM_JSON_ARRAY)
        for (size_t i = 0; i < t->n; i++)
            m |= type_bit(t->items[i]);
    static const char *alts[] = {"anyOf", "oneOf", "allOf"};
    for (int k = 0; k < 3; k++) {
        const PlasmJson *a = plasm_json_get(s, alts[k]);
        if (a && a->type == PLASM_JSON_ARRAY)
            for (size_t i = 0; i < a->n; i++)
                m |= schema_types(a->items[i], depth + 1);
    }
    if (!m) {
        const PlasmJson *e = plasm_json_get(s, "enum");
        if (e && e->type == PLASM_JSON_ARRAY)
            for (size_t i = 0; i < e->n; i++) {
                const PlasmJson *v = e->items[i];
                m |= v->type == PLASM_JSON_STRING   ? TY_STRING
                     : v->type == PLASM_JSON_NUMBER ? TY_NUMBER
                     : v->type == PLASM_JSON_NULL   ? TY_NULL
                     : v->type == PLASM_JSON_OBJECT ? TY_OBJECT
                     : v->type == PLASM_JSON_ARRAY  ? TY_ARRAY
                                                    : TY_BOOLEAN;
            }
    }
    return m;
}

static int param_types(const PlasmToolParser *p, const char *fn, size_t fnl, const char *key, size_t kl) {
    const PlasmJson *tools = plasm_json_root(p->tools);
    if (!tools || tools->type != PLASM_JSON_ARRAY)
        return 0;
    for (size_t i = 0; i < tools->n; i++) {
        const PlasmJson *f = tool_function(tools->items[i]);
        const PlasmJson *nm = f ? plasm_json_get(f, "name") : NULL;
        if (!nm || nm->type != PLASM_JSON_STRING || nm->len != fnl || memcmp(nm->str, fn, fnl))
            continue;
        const PlasmJson *props = plasm_json_get(plasm_json_get(f, "parameters"), "properties");
        if (!props || props->type != PLASM_JSON_OBJECT)
            return 0;
        for (size_t k = props->n; k-- > 0;)
            if (props->key_lens[k] == kl && !memcmp(props->keys[k], key, kl))
                return schema_types(props->items[k], 0);
        return 0;
    }
    return 0;
}

static int ci_eq(const char *s, size_t n, const char *w) {
    size_t wl = strlen(w);
    if (n != wl)
        return 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z')
            c = (char)(c + 32);
        if (c != w[i])
            return 0;
    }
    return 1;
}

/* Append the JSON value for one XML parameter value to out. */
static void convert_value(PlasmBuf *out, const char *v, size_t vn, int types) {
    const char *t = v;
    size_t tn = vn;
    strip(&t, &tn);
    if ((types & (TY_INTEGER | TY_NUMBER)) && tn && json_number_len((const unsigned char *)t, tn) == tn) {
        plasm_buf_put(out, t, tn); /* verbatim: no float64 round trip */
        return;
    }
    if ((types & TY_BOOLEAN) && (ci_eq(t, tn, "true") || ci_eq(t, tn, "false"))) {
        plasm_buf_puts(out, ci_eq(t, tn, "true") ? "true" : "false");
        return;
    }
    if ((types & TY_NULL) && (ci_eq(t, tn, "null") || ci_eq(t, tn, "none"))) {
        plasm_buf_puts(out, "null");
        return;
    }
    if (types & (TY_OBJECT | TY_ARRAY)) {
        PlasmJsonDoc *d = plasm_json_parse(t, tn, NULL, 0);
        const PlasmJson *r = plasm_json_root(d);
        if (r && (((types & TY_OBJECT) && r->type == PLASM_JSON_OBJECT) ||
                  ((types & TY_ARRAY) && r->type == PLASM_JSON_ARRAY))) {
            plasm_json_write(out, r, 0);
            plasm_json_free(d);
            return;
        }
        plasm_json_free(d);
    }
    if (types & TY_STRING) {
        plasm_buf_json_str(out, v, vn, 0);
        return;
    }
    /* no schema type matched: any JSON value, else the text */
    PlasmJsonDoc *d = tn ? plasm_json_parse(t, tn, NULL, 0) : NULL;
    if (d) {
        plasm_json_write(out, plasm_json_root(d), 0);
        plasm_json_free(d);
        return;
    }
    plasm_buf_json_str(out, v, vn, 0);
}

typedef struct {
    PlasmBuf key, val;
} Arg;

/* calls of one <tool_call> body, recorded only when the whole body is well formed */
typedef struct {
    PlasmBuf name, args;
} Pend;

typedef struct {
    Pend *v;
    size_t n, cap;
} Pends;

static Pend *pend_add(Pends *ps) {
    if (ps->n == ps->cap) {
        ps->cap = ps->cap ? ps->cap * 2 : 4;
        Pend *nv = realloc(ps->v, ps->cap * sizeof(Pend));
        if (!nv)
            oom();
        ps->v = nv;
    }
    Pend *e = &ps->v[ps->n++];
    memset(e, 0, sizeof(*e));
    return e;
}

static void pends_free(Pends *ps) {
    for (size_t i = 0; i < ps->n; i++) {
        plasm_buf_free(&ps->v[i].name);
        plasm_buf_free(&ps->v[i].args);
    }
    free(ps->v);
    ps->v = NULL;
    ps->n = ps->cap = 0;
}

static size_t skip_ws(const char *b, size_t n, size_t i) {
    while (i < n && is_sp((unsigned char)b[i]))
        i++;
    return i;
}

static int starts(const char *b, size_t n, size_t i, const char *w) {
    size_t l = strlen(w);
    return n - i >= l && !memcmp(b + i, w, l);
}

/* The Qwen4 XML grammar, nothing else: (ws <function=NAME> ws (<parameter=KEY>VALUE</parameter> ws)*
 * </function>)+ ws. Every tag must be closed; a value may not hold another <parameter= or <function=. */
static int parse_xml(PlasmToolParser *p, const char *b, size_t n, Pends *ps) {
    Arg *args = NULL;
    size_t nargs = 0, acap = 0;
    int ok = 1;
    size_t pos = skip_ws(b, n, 0);
    if (pos == n)
        ok = 0;
    while (ok && pos < n) {
        if (!starts(b, n, pos, "<function=")) {
            ok = 0;
            break;
        }
        const char *ns = b + pos + 10;
        const char *gt = memchr(ns, '>', (size_t)(b + n - ns));
        if (!gt) {
            ok = 0;
            break;
        }
        const char *nm = ns;
        size_t nml = (size_t)(gt - ns);
        strip(&nm, &nml);
        const char *bs = gt + 1;
        const char *fe = memfind(bs, (size_t)(b + n - bs), "</function>");
        if (!plasm_tool_name_valid(nm, nml) || !fe || memfind(bs, (size_t)(fe - bs), "<function=")) {
            ok = 0;
            break;
        }
        size_t used = 0;
        size_t q = skip_ws(b, (size_t)(fe - b), (size_t)(bs - b));
        while (ok && q < (size_t)(fe - b)) {
            size_t fl = (size_t)(fe - b);
            if (!starts(b, fl, q, "<parameter=")) {
                ok = 0;
                break;
            }
            const char *ks = b + q + 11;
            const char *kg = memchr(ks, '>', (size_t)(fe - ks));
            if (!kg) {
                ok = 0;
                break;
            }
            const char *key = ks;
            size_t kl = (size_t)(kg - ks);
            strip(&key, &kl);
            const char *vs = kg + 1;
            const char *pe = memfind(vs, (size_t)(fe - vs), "</parameter>");
            if (!kl || memchr(key, '<', kl) || memchr(key, '\n', kl) || !pe ||
                memfind(vs, (size_t)(pe - vs), "<parameter=")) {
                ok = 0;
                break;
            }
            size_t vl = (size_t)(pe - vs);
            if (vl && vs[0] == '\n') {
                vs++;
                vl--;
            }
            if (vl && vs[vl - 1] == '\n')
                vl--;
            size_t slot = used;
            for (size_t k = 0; k < used; k++)
                if (args[k].key.n == kl && !memcmp(args[k].key.p, key, kl))
                    slot = k;
            if (slot == used) {
                if (used == acap) {
                    size_t nc = acap ? acap * 2 : 8;
                    Arg *na = realloc(args, nc * sizeof(*na));
                    if (!na)
                        oom();
                    memset(na + acap, 0, (nc - acap) * sizeof(*na));
                    args = na;
                    acap = nc;
                }
                if (used == nargs)
                    nargs++;
                used++;
                args[slot].key.n = 0;
                plasm_buf_put(&args[slot].key, key, kl);
            }
            args[slot].val.n = 0;
            convert_value(&args[slot].val, vs, vl, param_types(p, nm, nml, key, kl));
            q = skip_ws(b, fl, (size_t)(pe + 12 - b));
        }
        if (!ok)
            break;
        Pend *e = pend_add(ps);
        plasm_buf_put(&e->name, nm, nml);
        plasm_buf_putc(&e->args, '{');
        for (size_t k = 0; k < used; k++) {
            if (k)
                plasm_buf_putc(&e->args, ',');
            plasm_buf_json_str(&e->args, args[k].key.p, args[k].key.n, 0);
            plasm_buf_putc(&e->args, ':');
            plasm_buf_put(&e->args, args[k].val.p, args[k].val.n);
        }
        plasm_buf_putc(&e->args, '}');
        pos = skip_ws(b, n, (size_t)(fe + 11 - b));
    }
    for (size_t k = 0; k < nargs; k++) {
        plasm_buf_free(&args[k].key);
        plasm_buf_free(&args[k].val);
    }
    free(args);
    return ok;
}

/* {"name", "arguments"} or {"function": {"name", "arguments"}}; arguments: an object, a JSON string holding
 * an object, null or absent ({}) */
static int json_call(const PlasmJson *o, Pends *ps) {
    if (!o || o->type != PLASM_JSON_OBJECT)
        return 0;
    const PlasmJson *f = plasm_json_get(o, "function");
    const PlasmJson *src = (f && f->type == PLASM_JSON_OBJECT) ? f : o;
    const PlasmJson *nm = plasm_json_get(src, "name");
    if (!nm || nm->type != PLASM_JSON_STRING || !plasm_tool_name_valid(nm->str, nm->len))
        return 0;
    const PlasmJson *a = plasm_json_get(src, "arguments");
    if (!a)
        a = plasm_json_get(src, "parameters");
    PlasmJsonDoc *ad = NULL;
    if (a && a->type == PLASM_JSON_STRING) {
        ad = plasm_json_parse(a->str, a->len, NULL, 0);
        a = plasm_json_root(ad);
        if (!a) {
            plasm_json_free(ad);
            return 0;
        }
    }
    if (!is_nullish(a) && a->type != PLASM_JSON_OBJECT) {
        plasm_json_free(ad);
        return 0;
    }
    Pend *e = pend_add(ps);
    plasm_buf_put(&e->name, nm->str, nm->len);
    if (is_nullish(a))
        plasm_buf_puts(&e->args, "{}");
    else
        plasm_json_write(&e->args, a, 0);
    plasm_json_free(ad);
    return 1;
}

/* one call object, or a non-empty array of call objects */
static int parse_json_calls(const char *b, size_t n, Pends *ps) {
    PlasmJsonDoc *d = plasm_json_parse(b, n, NULL, 0);
    const PlasmJson *r = plasm_json_root(d);
    int ok = 0;
    if (r && r->type == PLASM_JSON_OBJECT) {
        ok = json_call(r, ps);
    } else if (r && r->type == PLASM_JSON_ARRAY && r->n) {
        ok = 1;
        for (size_t i = 0; i < r->n && ok; i++)
            ok = json_call(r->items[i], ps);
    }
    plasm_json_free(d);
    return ok;
}

/* the body as whole, valid UTF-8 (invalid bytes -> U+FFFD), so no malformed byte reaches the arguments JSON */
static void body_clean(const PlasmBuf *body, PlasmBuf *clean) {
    plasm_buf_reserve(clean, body->n);
    for (size_t i = 0; i < body->n;) {
        uint32_t cp;
        size_t l = utf8_dec((const unsigned char *)body->p + i, body->n - i, &cp);
        if (l) {
            plasm_buf_put(clean, body->p + i, l);
            i += l;
        } else {
            plasm_buf_put(clean, "\xEF\xBF\xBD", 3);
            i += utf8_bad_len((const unsigned char *)body->p + i, body->n - i);
        }
    }
}

/* a body that is not a call goes back to content, tags included */
static void body_to_content(PlasmToolParser *p, const char *b, size_t n, int closed) {
    Section *s = &p->sec[0];
    sec_bytes(s, (const unsigned char *)"<tool_call>", 11);
    sec_bytes(s, (const unsigned char *)b, n);
    if (closed)
        sec_bytes(s, (const unsigned char *)"</tool_call>", 12);
}

/* The tool call body is complete (closed = </tool_call> seen) or generation ended without the close tag.
 * The grammar follows the body: JSON when it starts with '{' or '[', Qwen4 XML when it starts with
 * <function=. The calls are recorded only when the whole body parses; otherwise it is content. */
static void finish_body(PlasmToolParser *p, int closed) {
    PlasmBuf clean = {0};
    body_clean(&p->body, &clean);
    const char *b = clean.p ? clean.p : "";
    size_t n = clean.n;
    const char *t = b;
    size_t tn = n;
    strip(&t, &tn);
    Pends ps = {0};
    int ok = 0;
    if (tn && (t[0] == '{' || t[0] == '['))
        ok = parse_json_calls(t, tn, &ps);
    else if (starts(t, tn, 0, "<function="))
        ok = parse_xml(p, t, tn, &ps);
    if (ok && ps.n) {
        for (size_t i = 0; i < ps.n; i++)
            add_call(p, ps.v[i].name.p, ps.v[i].name.n, ps.v[i].args.p, ps.v[i].args.n);
    } else {
        body_to_content(p, b, n, closed);
    }
    pends_free(&ps);
    plasm_buf_free(&clean);
    p->body.n = 0;
}

void plasm_tool_parser_feed(PlasmToolParser *p, int32_t id, const uint8_t *piece, size_t len) {
    if (p->finished)
        return;
    const PlasmToolTokenIds *ids = &p->cfg.ids;
    if (id >= 0 && id == ids->think) {
        if (p->state == ST_CONTENT) {
            sec_end(&p->sec[0], 1);
            p->state = ST_REASONING;
            p->sec[1].at_start = 1;
        } else if (p->state == ST_TOOL) {
            plasm_buf_puts(&p->body, "<think>");
        }
        return;
    }
    if (id >= 0 && id == ids->think_end) {
        if (p->state == ST_REASONING) {
            sec_end(&p->sec[1], 1);
            p->state = ST_CONTENT;
            p->sec[0].at_start = 1;
        } else if (p->state == ST_TOOL) {
            plasm_buf_puts(&p->body, "</think>");
        }
        return;
    }
    int is_tc = id >= 0 && id == ids->tool_call, is_tce = id >= 0 && id == ids->tool_call_end;
    if (!is_tc && !is_tce) {
        if (!len)
            return;
        if (p->state == ST_TOOL)
            plasm_buf_put(&p->body, piece, len);
        else
            sec_bytes(&p->sec[p->state], piece, len);
        return;
    }
    const char *tag = is_tc ? "<tool_call>" : "</tool_call>";
    /* tools off, or inside reasoning (a call the model only considers): the markup stays text. Only a call
       opened in content is executable; reasoning lasts until an explicit </think>. */
    if (!p->cfg.tools_enabled || p->state == ST_REASONING) {
        sec_bytes(&p->sec[p->state == ST_REASONING], (const unsigned char *)tag, strlen(tag));
        return;
    }
    if (is_tc) {
        if (p->state == ST_TOOL) { /* a second <tool_call> before </tool_call>: the first one never closed */
            PlasmBuf clean = {0};
            body_clean(&p->body, &clean);
            body_to_content(p, clean.p ? clean.p : "", clean.n, 0);
            plasm_buf_free(&clean);
        } else {
            sec_end(&p->sec[0], 1);
        }
        p->state = ST_TOOL;
        p->body.n = 0;
        return;
    }
    if (p->state == ST_TOOL) {
        finish_body(p, 1);
        p->state = ST_CONTENT;
        p->sec[0].at_start = 1;
    } else { /* a stray </tool_call> in content */
        sec_bytes(&p->sec[0], (const unsigned char *)tag, strlen(tag));
    }
}

void plasm_tool_parser_finish(PlasmToolParser *p, int hit_length) {
    if (p->finished)
        return;
    if (p->state == ST_TOOL) {
        if (hit_length) {
            p->truncated = 1; /* cut off mid-call: never reported as a call */
            p->body.n = 0;
        } else {
            finish_body(p, 0);
        }
        p->state = ST_CONTENT;
    }
    sec_end(&p->sec[1], 0);
    sec_end(&p->sec[0], 0);
    p->finished = 1;
    if (p->truncated || (hit_length && !p->ncalls))
        p->finish = "length";
    else if (p->ncalls)
        p->finish = "tool_calls";
    else
        p->finish = "stop";
}

const char *plasm_tool_parser_take_reasoning(PlasmToolParser *p, size_t *len) { return sec_take(&p->sec[1], len); }
const char *plasm_tool_parser_take_content(PlasmToolParser *p, size_t *len) { return sec_take(&p->sec[0], len); }
size_t plasm_tool_parser_num_calls(const PlasmToolParser *p) { return p->ncalls; }
const char *plasm_tool_parser_call_id(const PlasmToolParser *p, size_t i) { return i < p->ncalls ? p->calls[i].id : NULL; }
const char *plasm_tool_parser_call_name(const PlasmToolParser *p, size_t i) {
    return i < p->ncalls ? p->calls[i].name : NULL;
}
const char *plasm_tool_parser_call_arguments(const PlasmToolParser *p, size_t i) {
    return i < p->ncalls ? p->calls[i].args : NULL;
}
const char *plasm_tool_parser_finish_reason(const PlasmToolParser *p) { return p->finish ? p->finish : "stop"; }
int plasm_tool_parser_truncated(const PlasmToolParser *p) { return p->truncated; }

void plasm_tool_parser_calls_json(const PlasmToolParser *p, size_t from, size_t to, PlasmBuf *b) {
    if (to > p->ncalls)
        to = p->ncalls;
    plasm_buf_putc(b, '[');
    for (size_t i = from; i < to; i++) {
        const ToolCall *c = &p->calls[i];
        if (i > from)
            plasm_buf_putc(b, ',');
        plasm_buf_printf(b, "{\"index\":%zu,\"id\":", i);
        plasm_buf_json_str(b, c->id, strlen(c->id), 0);
        plasm_buf_puts(b, ",\"type\":\"function\",\"function\":{\"name\":");
        plasm_buf_json_str(b, c->name, strlen(c->name), 0);
        plasm_buf_puts(b, ",\"arguments\":");
        plasm_buf_json_str(b, c->args, strlen(c->args), 0);
        plasm_buf_puts(b, "}}");
    }
    plasm_buf_putc(b, ']');
}
