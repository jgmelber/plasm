// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* krun - run plasm gfx1250 flat kernels from a text spec, over the kfd_mgpu runtime.
 *
 *   krun SPEC          (gcc -O2 -no-pie krun.c kfd_mgpu.o -lm; see engines/ergo/tep4/Makefile)
 *
 * The spec is one directive a line ('#' starts a comment). Buffers live in host-visible VRAM and
 * persist across kernels, so one spec can chain dispatches (expert up -> down -> combine).
 *
 *   gpu <index>                          GPU to use (default 0; the first index + 1 GPUs are opened)
 *   gpus <n>                             open n GPUs (first directive); select one with 'on'
 *   on <g>                               later buffers, kernels and dispatches go to GPU g
 *   bufp2p <name> <bytes> zero|fill <b>  VRAM owned by the current GPU, mapped into every open GPU (xGMI)
 *   bufgtt <name> <bytes> <init>         pinned host memory (GTT, KFD flags 0xA0000002) mapped to the
 *                                        current GPU; same <init> forms as buf (host-tier KV arena tests)
 *   stage                                record the current dispatch (GPU, kernel, grid, args) for timestaged
 *   timestaged <warmup> <iters>          every iteration enqueues all staged dispatches (each on its GPU),
 *                                        then one wait: wall time an iteration; 'stage clear' empties the list
 *   nobar 0|1                            1: later staged dispatches carry no barrier bit (they start beside the one before)
 *   buf <name> <bytes> zero              VRAM buffer, zero-filled
 *   buf <name> <bytes> fill <byte>       ... filled with a byte
 *   buf <name> <bytes> u16 <value>       ... filled with a 16-bit pattern (bf16 -0.0 = 0x8000)
 *   buf <name> <bytes> file <path>       ... loaded from a file (rest zero)
 *   load <name> <path>                   reload a buffer from a file
 *   kernel <image.bin>                   select a kernel: 64 B descriptor, code at +256
 *   block <threads>                      workgroup size
 *   grid <gx> [<gy> [<gz>]]              grid in workgroups (y/z need kfd_mgpu_set_grid_yz)
 *   cluster <cx> [<cy> [<cz>]]           workgroup cluster dims (default 1 1 1 = plain dispatch); the grid
 *                                        must be a whole number of clusters on every axis
 *   lds <bytes>                          LDS a workgroup (the descriptor's value is the floor)
 *   kargs <bytes>                        kernarg segment size; clears the argument template
 *   arg <off> ptr <name> [<byte offset>] 8-byte buffer address
 *   arg <off> null                       8-byte zero (Triton's scratch pointers)
 *   arg <off> i32|u32|i64|u64 <value>    integer (decimal or 0x hex)
 *   arg <off> f32 <value>                float
 *   run                                  dispatch once and wait
 *   time <warmup> <iters>                back-to-back dispatches (iters <= 4000), then wait;
 *                                        prints wall time a dispatch (includes dispatch overhead)
 *   dump <name> <path> [<off> <bytes>]   write a buffer (or a byte range of it) to a file
 *   rotate <off> <buf> <buf> ...         ptr arg at <off> cycles through the buffers, one per
 *                                        dispatch of 'time' (defeats the MALL for weight streams);
 *                                        cleared by 'kargs'
 *
 * Exit status: 0 ok, 1 spec or I/O error, 2 GPU timeout.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

extern int64_t kfd_mgpu_init(int n_gpus);
extern void kfd_mgpu_set_gpu_base(uint32_t base);
extern void *kfd_mgpu_alloc_vram(int gpu, uint64_t size, uint32_t flags);
extern void *kfd_mgpu_alloc_vram_p2p(int owner_gpu, uint64_t size);
extern int64_t kfd_mgpu_enqueue(int gpu, void *kern_va, void *ka_va, uint32_t grid_x, uint32_t block_x,
                                uint32_t lds_bytes);
extern int64_t kfd_mgpu_enqueue_nobar(int gpu, void *kern_va, void *ka_va, uint32_t grid_x, uint32_t block_x,
                                      uint32_t lds_bytes);
extern void kfd_mgpu_set_grid_yz(uint32_t groups_y, uint32_t groups_z);
extern void kfd_mgpu_set_cluster(uint32_t cx, uint32_t cy, uint32_t cz);
extern int64_t kfd_mgpu_sync_all(void);
extern void kfd_mgpu_fini(void);

#define KFD_ALLOC_VRAM_PUBLIC 0xB0000001u
#define KFD_ALLOC_VRAM_EXEC 0xF0000001u
/* Kernargs: executable like code. With kernarg preload (descriptor +0x3A) the CP's fetch unit (CPF) reads
 * the kernarg segment into SGPRs and takes a permission fault on a non-executable mapping. */
#define KFD_ALLOC_KERNARG KFD_ALLOC_VRAM_EXEC
#define MAX_BUFS 512
#define MAX_KERNELS 256
#define KA_ARENA (16u << 20) /* MAX_ITERS dispatches of KA_MAX bytes */
#define KA_MAX 4096
#define MAX_ITERS 4000

struct buf { char name[64]; uint8_t *va; uint64_t size; };
struct kern { char path[512]; void *va; int gpu; };

static struct buf bufs[MAX_BUFS];
static int n_bufs;
static struct kern kerns[MAX_KERNELS];
static int n_kerns;
#define MAX_GPUS 8
#define MAX_STAGED 256
static int gpu = -1, line_no, n_open;
static uint8_t *ka_arenas[MAX_GPUS];
static uint8_t *ka_arena;
static uint32_t ka_off;
struct staged { int gpu, nobar; void *kern; uint32_t block_x, grid[3], cluster[3], lds, kargs; uint8_t ka[KA_MAX]; };
static struct staged stg[MAX_STAGED];
static int n_stg, nobar;
static void *cur_kern;
static uint32_t block_x, grid[3] = {1, 1, 1}, cluster[3] = {1, 1, 1}, lds, kargs;
static uint8_t ka_tmpl[KA_MAX];
#define MAX_ROT 4
#define MAX_ROT_BUFS 64
struct rot { uint32_t off, n; uint64_t va[MAX_ROT_BUFS]; };
static struct rot rots[MAX_ROT];
static int n_rots;

static void die(const char *msg, const char *arg) {
    fprintf(stderr, "krun: line %d: %s%s%s\n", line_no, msg, arg ? ": " : "", arg ? arg : "");
    exit(1);
}

/* PLASM_GPU_BASE=k: logical GPU 0 is physical GPU k (skips GPUs below k, e.g. a wedged GPU 0). */
static void apply_gpu_base(void) {
    const char *b = getenv("PLASM_GPU_BASE");
    if (b && *b) kfd_mgpu_set_gpu_base((uint32_t)strtoul(b, NULL, 0));
}

static void open_gpu(void) {
    if (gpu >= 0) return;
    gpu = 0;
    apply_gpu_base();
    if (kfd_mgpu_init(1) < 0) die("kfd_mgpu_init failed", NULL);
    n_open = 1;
}


static uint64_t parse_u64(const char *s) {
    if (!s) die("missing number", NULL);
    char *end;
    errno = 0;
    unsigned long long v = (s[0] == '-') ? (unsigned long long)strtoll(s, &end, 0) : strtoull(s, &end, 0);
    if (errno || *end) die("bad number", s);
    return (uint64_t)v;
}

static struct buf *find_buf(const char *name) {
    for (int i = 0; i < n_bufs; i++)
        if (!strcmp(bufs[i].name, name)) return &bufs[i];
    die("unknown buffer", name);
    return NULL;
}

static uint64_t file_size(const char *path) {
    struct stat st;
    if (stat(path, &st) < 0) die("cannot stat", path);
    return (uint64_t)st.st_size;
}

static void read_file(const char *path, uint8_t *dst, uint64_t cap) {
    uint64_t n = file_size(path);
    if (n > cap) die("file larger than buffer", path);
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("cannot open", path);
    /* stage through host memory: one sequential write burst into the VRAM BAR */
    uint8_t *tmp = malloc(n ? n : 1);
    if (!tmp) die("out of host memory", path);
    for (uint64_t got = 0; got < n;) {
        ssize_t r = read(fd, tmp + got, n - got);
        if (r <= 0) die("read failed", path);
        got += (uint64_t)r;
    }
    close(fd);
    memcpy(dst, tmp, n);
    if (cap > n) memset(dst + n, 0, cap - n);
    free(tmp);
}

static void init_buf(struct buf *b, char **tok, int nt, int first) {
    const char *how = tok[first];
    if (!strcmp(how, "zero")) {
        memset(b->va, 0, b->size);
    } else if (!strcmp(how, "fill") && nt > first + 1) {
        memset(b->va, (int)parse_u64(tok[first + 1]), b->size);
    } else if (!strcmp(how, "u16") && nt > first + 1) {
        uint16_t v = (uint16_t)parse_u64(tok[first + 1]);
        uint16_t *p = (uint16_t *)b->va;
        for (uint64_t i = 0; i < b->size / 2; i++) p[i] = v;
    } else if (!strcmp(how, "file") && nt > first + 1) {
        read_file(tok[first + 1], b->va, b->size);
    } else {
        die("bad buffer init", how);
    }
}

static void write_file(const char *path, const uint8_t *src, uint64_t n) {
    uint8_t *tmp = malloc(n ? n : 1);
    if (!tmp) die("out of host memory", path);
    memcpy(tmp, src, n);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) die("cannot create", path);
    for (uint64_t put = 0; put < n;) {
        ssize_t w = write(fd, tmp + put, n - put);
        if (w <= 0) die("write failed", path);
        put += (uint64_t)w;
    }
    close(fd);
    free(tmp);
}

static void *load_kernel(const char *path) {
    for (int i = 0; i < n_kerns; i++)
        if (!strcmp(kerns[i].path, path) && kerns[i].gpu == gpu) return kerns[i].va;
    if (n_kerns == MAX_KERNELS) die("too many kernels", path);
    uint64_t n = file_size(path);
    if (n <= 256) die("kernel image too small", path);
    void *va = kfd_mgpu_alloc_vram(gpu, (n + 32768 + 4095) & ~4095ull /* 32 KiB prefetch guard */, KFD_ALLOC_VRAM_EXEC);
    if (!va) die("out of VRAM for kernel", path);
    read_file(path, va, n);
    __sync_synchronize();
    snprintf(kerns[n_kerns].path, sizeof(kerns[n_kerns].path), "%s", path);
    kerns[n_kerns].va = va;
    kerns[n_kerns].gpu = gpu;
    n_kerns++;
    return va;
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static void check_cluster(const uint32_t *g, const uint32_t *c) {
    for (int i = 0; i < 3; i++)
        if (c[i] < 1 || c[i] > 16 || g[i] % c[i]) die("grid is not a whole number of clusters", NULL);
}

static void enqueue_one(uint64_t iter) {
    if (!cur_kern || !block_x) die("run before kernel/block", NULL);
    uint32_t sz = (kargs + 63) & ~63u;
    if (ka_off + sz > KA_ARENA) ka_off = 0; /* every earlier dispatch has been waited for */
    uint8_t *ka = ka_arena + ka_off;
    memcpy(ka, ka_tmpl, kargs);
    for (int r = 0; r < n_rots; r++) memcpy(ka + rots[r].off, &rots[r].va[iter % rots[r].n], 8);
    ka_off += sz;
    __sync_synchronize();
    kfd_mgpu_enqueue(gpu, cur_kern, ka, grid[0] * block_x, block_x, lds);
}

static void enqueue_staged(void) {
    for (int i = 0; i < n_stg; i++) {
        struct staged *st = &stg[i];
        uint32_t sz = (st->kargs + 127) & ~127u; /* no acquire fence with nobar: a 128 B line of its own */
        if (ka_off + sz > KA_ARENA) die("timestaged: kernarg arena full, lower iterations", NULL);
        uint8_t *ka = ka_arenas[st->gpu] + ka_off;
        memcpy(ka, st->ka, st->kargs);
        ka_off += sz;
        __sync_synchronize();
        kfd_mgpu_set_grid_yz(st->grid[1], st->grid[2]);
        kfd_mgpu_set_cluster(st->cluster[0], st->cluster[1], st->cluster[2]);
        (st->nobar ? kfd_mgpu_enqueue_nobar : kfd_mgpu_enqueue)(st->gpu, st->kern, ka, st->grid[0] * st->block_x,
                                                                st->block_x, st->lds);
    }
    kfd_mgpu_set_cluster(1, 1, 1);
}

static void wait_all(const char *what) {
    if (kfd_mgpu_sync_all() < 0) {
        fprintf(stderr, "krun: line %d: GPU timeout (%s)\n", line_no, what);
        exit(2);
    }
    ka_off = 0;
}

static void set_arg(char **tok, int nt) {
    if (nt < 3) die("arg needs <off> <type>", NULL);
    uint64_t off = parse_u64(tok[1]);
    const char *ty = tok[2];
    uint32_t w = (!strcmp(ty, "i32") || !strcmp(ty, "u32") || !strcmp(ty, "f32")) ? 4 : 8;
    if (off + w > kargs) die("argument past kargs", tok[1]);
    uint8_t *p = ka_tmpl + off;
    if (!strcmp(ty, "ptr")) {
        if (nt < 4) die("arg ptr needs a buffer", NULL);
        struct buf *b = find_buf(tok[3]);
        uint64_t add = nt > 4 ? parse_u64(tok[4]) : 0;
        if (add > b->size) die("pointer offset past buffer", tok[3]);
        uint64_t va = (uint64_t)(uintptr_t)b->va + add;
        memcpy(p, &va, 8);
    } else if (!strcmp(ty, "null")) {
        memset(p, 0, 8);
    } else if (!strcmp(ty, "f32")) {
        if (nt < 4) die("arg f32 needs a value", NULL);
        char *end;
        float f = strtof(tok[3], &end);
        if (*end) die("bad float", tok[3]);
        memcpy(p, &f, 4);
    } else if (!strcmp(ty, "i32") || !strcmp(ty, "u32")) {
        uint32_t v = (uint32_t)parse_u64(nt > 3 ? tok[3] : NULL);
        memcpy(p, &v, 4);
    } else if (!strcmp(ty, "i64") || !strcmp(ty, "u64")) {
        uint64_t v = parse_u64(nt > 3 ? tok[3] : NULL);
        memcpy(p, &v, 8);
    } else {
        die("unknown arg type", ty);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: krun SPEC\n");
        return 1;
    }
    FILE *f = fopen(argv[1], "r");
    if (!f) {
        perror(argv[1]);
        return 1;
    }
    char line[2048];
    while (fgets(line, sizeof(line), f)) {
        line_no++;
        char *hash = strchr(line, '#');
        if (hash) *hash = 0;
        char *tok[72];
        int nt = 0;
        for (char *t = strtok(line, " \t\r\n"); t && nt < 72; t = strtok(NULL, " \t\r\n")) tok[nt++] = t;
        if (!nt) continue;
        const char *d = tok[0];
        if (!strcmp(d, "gpu")) {
            if (gpu >= 0) die("gpu must come first", NULL);
            gpu = (int)parse_u64(nt > 1 ? tok[1] : NULL);
            apply_gpu_base();
            if (kfd_mgpu_init(gpu + 1) < 0) die("kfd_mgpu_init failed", NULL);
            n_open = gpu + 1;
            continue;
        }
        if (!strcmp(d, "gpus")) {
            if (gpu >= 0) die("gpus must come first", NULL);
            n_open = (int)parse_u64(nt > 1 ? tok[1] : NULL);
            if (n_open < 1 || n_open > MAX_GPUS) die("gpus: 1..8", NULL);
            apply_gpu_base();
            if (kfd_mgpu_init(n_open) < 0) die("kfd_mgpu_init failed", NULL);
            gpu = 0;
            continue;
        }
        open_gpu();
        if (!ka_arenas[gpu]) {
            ka_arenas[gpu] = kfd_mgpu_alloc_vram(gpu, KA_ARENA, KFD_ALLOC_KERNARG);
            if (!ka_arenas[gpu]) die("out of VRAM for kernargs", NULL);
        }
        ka_arena = ka_arenas[gpu];
        if (!strcmp(d, "buf")) {
            if (nt < 4) die("buf needs <name> <bytes> <init>", NULL);
            if (n_bufs == MAX_BUFS) die("too many buffers", tok[1]);
            struct buf *b = &bufs[n_bufs];
            snprintf(b->name, sizeof(b->name), "%s", tok[1]);
            b->size = parse_u64(tok[2]);
            b->va = kfd_mgpu_alloc_vram(gpu, (b->size + 4095) & ~4095ull, KFD_ALLOC_VRAM_PUBLIC);
            if (!b->va) die("out of VRAM", tok[1]);
            init_buf(b, tok, nt, 3);
            n_bufs++;
        } else if (!strcmp(d, "bufgtt")) {
            if (nt < 4) die("bufgtt needs <name> <bytes> <init>", NULL);
            if (n_bufs == MAX_BUFS) die("too many buffers", tok[1]);
            struct buf *b = &bufs[n_bufs];
            snprintf(b->name, sizeof(b->name), "%s", tok[1]);
            b->size = parse_u64(tok[2]);
            b->va = kfd_mgpu_alloc_vram(gpu, (b->size + 4095) & ~4095ull, 0xA0000002u); /* GTT|WRITABLE|PUBLIC */
            if (!b->va) die("out of GTT", tok[1]);
            init_buf(b, tok, nt, 3);
            n_bufs++;
        } else if (!strcmp(d, "bufp2p")) {
            if (nt < 4) die("bufp2p needs <name> <bytes> <init>", NULL);
            if (n_bufs == MAX_BUFS) die("too many buffers", tok[1]);
            struct buf *b = &bufs[n_bufs];
            snprintf(b->name, sizeof(b->name), "%s", tok[1]);
            b->size = parse_u64(tok[2]);
            b->va = kfd_mgpu_alloc_vram_p2p(gpu, (b->size + 4095) & ~4095ull);
            if (!b->va) die("out of P2P VRAM", tok[1]);
            init_buf(b, tok, nt, 3);
            n_bufs++;
        } else if (!strcmp(d, "on")) {
            int g = (int)parse_u64(nt > 1 ? tok[1] : NULL);
            if (g < 0 || g >= n_open) die("on: GPU not open", nt > 1 ? tok[1] : NULL);
            gpu = g;
            cur_kern = NULL; /* kernels are loaded per GPU: give 'kernel' again */
            if (!ka_arenas[gpu]) {
                ka_arenas[gpu] = kfd_mgpu_alloc_vram(gpu, KA_ARENA, KFD_ALLOC_KERNARG);
                if (!ka_arenas[gpu]) die("out of VRAM for kernargs", NULL);
            }
            ka_arena = ka_arenas[gpu];
        } else if (!strcmp(d, "stage")) {
            if (nt > 1 && !strcmp(tok[1], "clear")) {
                n_stg = 0;
            } else {
                if (!cur_kern || !block_x) die("stage before kernel/block", NULL);
                if (n_stg == MAX_STAGED) die("too many staged dispatches", NULL);
                struct staged *st = &stg[n_stg++];
                st->gpu = gpu;
                st->nobar = nobar;
                st->kern = cur_kern;
                st->block_x = block_x;
                memcpy(st->grid, grid, sizeof(grid));
                check_cluster(grid, cluster);
                memcpy(st->cluster, cluster, sizeof(cluster));
                st->lds = lds;
                st->kargs = kargs;
                memcpy(st->ka, ka_tmpl, kargs);
            }
        } else if (!strcmp(d, "timestaged")) {
            uint64_t warm = parse_u64(nt > 1 ? tok[1] : NULL), iters = parse_u64(nt > 2 ? tok[2] : NULL);
            if (!n_stg || !iters || warm > MAX_ITERS || iters > MAX_ITERS) die("timestaged: nothing staged or bad count", NULL);
            for (uint64_t i = 0; i < warm; i++) enqueue_staged();
            wait_all("warmup");
            double t0 = now_us();
            for (uint64_t i = 0; i < iters; i++) enqueue_staged();
            wait_all("timestaged");
            double dt = now_us() - t0;
            kfd_mgpu_set_grid_yz(1, 1);
            printf("timestaged line %d: %.2f us an iteration of %d dispatches over %llu iterations\n", line_no,
                   dt / (double)iters, n_stg, (unsigned long long)iters);
        } else if (!strcmp(d, "load")) {
            if (nt < 3) die("load needs <name> <path>", NULL);
            struct buf *b = find_buf(tok[1]);
            read_file(tok[2], b->va, b->size);
        } else if (!strcmp(d, "kernel")) {
            if (nt < 2) die("kernel needs a path", NULL);
            cur_kern = load_kernel(tok[1]);
        } else if (!strcmp(d, "block")) {
            block_x = (uint32_t)parse_u64(nt > 1 ? tok[1] : NULL);
        } else if (!strcmp(d, "grid")) {
            grid[0] = (uint32_t)parse_u64(nt > 1 ? tok[1] : NULL);
            grid[1] = nt > 2 ? (uint32_t)parse_u64(tok[2]) : 1;
            grid[2] = nt > 3 ? (uint32_t)parse_u64(tok[3]) : 1;
        } else if (!strcmp(d, "cluster")) {
            cluster[0] = (uint32_t)parse_u64(nt > 1 ? tok[1] : NULL);
            cluster[1] = nt > 2 ? (uint32_t)parse_u64(tok[2]) : 1;
            cluster[2] = nt > 3 ? (uint32_t)parse_u64(tok[3]) : 1;
        } else if (!strcmp(d, "nobar")) {
            nobar = parse_u64(nt > 1 ? tok[1] : NULL) != 0;
        } else if (!strcmp(d, "lds")) {
            lds = (uint32_t)parse_u64(nt > 1 ? tok[1] : NULL);
        } else if (!strcmp(d, "kargs")) {
            kargs = (uint32_t)parse_u64(nt > 1 ? tok[1] : NULL);
            if (kargs > KA_MAX) die("kargs too large", tok[1]);
            memset(ka_tmpl, 0, sizeof(ka_tmpl));
            n_rots = 0;
        } else if (!strcmp(d, "arg")) {
            set_arg(tok, nt);
        } else if (!strcmp(d, "run")) {
            check_cluster(grid, cluster);
            kfd_mgpu_set_grid_yz(grid[1], grid[2]);
            kfd_mgpu_set_cluster(cluster[0], cluster[1], cluster[2]);
            double t0 = now_us();
            enqueue_one(0);
            wait_all("run");
            kfd_mgpu_set_grid_yz(1, 1);
            kfd_mgpu_set_cluster(1, 1, 1);
            printf("run line %d: grid %u x %u x %u, block %u: %.1f us (incl. dispatch + sync)\n", line_no,
                   grid[0], grid[1], grid[2], block_x, now_us() - t0);
        } else if (!strcmp(d, "time")) {
            uint64_t warm = parse_u64(nt > 1 ? tok[1] : NULL), iters = parse_u64(nt > 2 ? tok[2] : NULL);
            if (!iters || warm > MAX_ITERS || iters > MAX_ITERS) die("time iterations out of range", NULL);
            check_cluster(grid, cluster);
            kfd_mgpu_set_grid_yz(grid[1], grid[2]);
            kfd_mgpu_set_cluster(cluster[0], cluster[1], cluster[2]);
            for (uint64_t i = 0; i < warm; i++) enqueue_one(i);
            wait_all("warmup");
            double t0 = now_us();
            for (uint64_t i = 0; i < iters; i++) enqueue_one(warm + i);
            wait_all("time");
            double dt = now_us() - t0;
            kfd_mgpu_set_grid_yz(1, 1);
            kfd_mgpu_set_cluster(1, 1, 1);
            printf("time line %d: %.2f us a dispatch over %llu back-to-back dispatches\n", line_no,
                   dt / (double)iters, (unsigned long long)iters);
        } else if (!strcmp(d, "rotate")) {
            if (nt < 4) die("rotate needs <off> and at least 2 buffers", NULL);
            if (n_rots == MAX_ROT) die("too many rotate directives", NULL);
            if (nt - 2 > MAX_ROT_BUFS) die("too many rotate buffers", NULL);
            struct rot *r = &rots[n_rots++];
            r->off = (uint32_t)parse_u64(tok[1]);
            if (r->off + 8 > kargs) die("rotate argument past kargs", tok[1]);
            r->n = (uint32_t)(nt - 2);
            for (uint32_t i = 0; i < r->n; i++) r->va[i] = (uint64_t)(uintptr_t)find_buf(tok[2 + i])->va;
        } else if (!strcmp(d, "dump")) {
            if (nt < 3) die("dump needs <name> <path>", NULL);
            struct buf *b = find_buf(tok[1]);
            uint64_t off = nt > 4 ? parse_u64(tok[3]) : 0, n = nt > 4 ? parse_u64(tok[4]) : b->size;
            if (off > b->size || n > b->size - off) die("dump range outside the buffer", tok[1]);
            write_file(tok[2], (const uint8_t *)b->va + off, n);
        } else {
            die("unknown directive", d);
        }
        fflush(stdout);
    }
    fclose(f);
    if (gpu >= 0) kfd_mgpu_fini();
    return 0;
}
