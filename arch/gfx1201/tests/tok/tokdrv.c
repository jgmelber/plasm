// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* CPU-only test driver for tokenizer_qwen4.o (x86-64 Linux, links with libc, -no-pie).
 *
 * usage: tokdrv HEAD.gguf IN.txt OUT.ids
 *   Maps the GGUF header (the tokenizer metadata must be complete in it), serves gg_meta() to the NASM
 *   tokenizer, runs tok_init and tok_encode_chat_prompt(IN as the user message), writes one decimal id per line.
 * The output buffer holds exactly CAP ids (must equal the asm's TOK_MAX_IDS) and ends at a PROT_NONE page, so a
 * write past it faults (exit by SIGSEGV) instead of passing silently. On a too-long prompt the tokenizer itself
 * prints its fatal line and exits 1.
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef CAP
#error "build with -DCAP=<TOK_MAX_IDS>"
#endif

extern void tok_init(void);
extern uint64_t tok_encode_chat_prompt(const char *prompt, uint32_t *out);

static struct { const char *key; size_t klen; const uint8_t *val; } kv[4096];
static size_t n_kv;

__attribute__((force_align_arg_pointer)) void kfd_print_str(const char *s) {
    ssize_t r = write(1, s, strlen(s));
    (void)r;
}

__attribute__((force_align_arg_pointer)) const void *gg_meta(const char *key) {
    size_t l = strlen(key);
    for (size_t i = 0; i < n_kv; i++)
        if (kv[i].klen == l && memcmp(kv[i].key, key, l) == 0) return kv[i].val;
    return NULL;
}

static const uint8_t *skip_val(const uint8_t *p, uint32_t t) {
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, -1, -1, 8, 8, 8};
    if (t == 8) return p + 8 + *(const uint64_t *)p;
    if (t == 9) {
        uint32_t et = *(const uint32_t *)p;
        uint64_t n = *(const uint64_t *)(p + 4);
        p += 12;
        for (uint64_t i = 0; i < n; i++) p = skip_val(p, et);
        return p;
    }
    if (t > 12 || sz[t] < 0) { fprintf(stderr, "bad gguf type %u\n", t); exit(2); }
    return p + sz[t];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: tokdrv HEAD.gguf IN.txt OUT.ids\n"); return 2; }
    int fd = open(argv[1], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(argv[1]); return 2; }
    const uint8_t *g = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (g == MAP_FAILED || memcmp(g, "GGUF", 4)) { fprintf(stderr, "not gguf\n"); return 2; }
    uint64_t nkv = *(const uint64_t *)(g + 16);
    const uint8_t *p = g + 24;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = *(const uint64_t *)p;
        kv[n_kv].key = (const char *)(p + 8);
        kv[n_kv].klen = kl;
        p += 8 + kl;
        kv[n_kv].val = p;
        n_kv++;
        uint32_t t = *(const uint32_t *)p;
        p = skip_val(p + 4, t);
        if (p > g + st.st_size) { fprintf(stderr, "header truncated\n"); return 2; }
    }

    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 2; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *txt = malloc(n + 1);
    if (fread(txt, 1, n, f) != (size_t)n) { perror("read"); return 2; }
    fclose(f);
    txt[n] = 0;
    if ((long)strlen(txt) != n) { fprintf(stderr, "input has a NUL byte\n"); return 2; }

    long pg = sysconf(_SC_PAGESIZE);
    size_t bytes = (size_t)CAP * 4, span = (bytes + pg - 1) / pg * pg;
    uint8_t *m = mmap(NULL, span + pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED || mprotect(m + span, pg, PROT_NONE)) { perror("mmap"); return 2; }
    uint32_t *out = (uint32_t *)(m + span - bytes); /* last id ends at the guard page */

    tok_init();
    uint64_t cnt = tok_encode_chat_prompt(txt, out);
    if (cnt > CAP) { fprintf(stderr, "count %llu > CAP\n", (unsigned long long)cnt); return 3; }
    FILE *o = fopen(argv[3], "w");
    for (uint64_t i = 0; i < cnt; i++) fprintf(o, "%u\n", out[i]);
    fclose(o);
    printf("%s %llu\n", argv[2], (unsigned long long)cnt);
    return 0;
}
