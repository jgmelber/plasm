// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * serving/plasm_serve.h
 *
 * Serving RFC Phases 4 & 5:
 *   Zero-Libc Raw-Syscall epoll OpenAI HTTP/1.1 + SSE Server
 *   wired to paged_kv.o + radix_tree.o + scheduler.o + http_epoll.o
 *   and pluggable GPU backend hooks (gfx1201 / gfx1151 / gfx950 / gfx1250).
 */
#ifndef PLASM_SERVE_H
#define PLASM_SERVE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Zero-Libc Raw Linux Syscall Layer (http_epoll.o) --- */
extern int64_t plasm_sys_socket(int domain, int type, int protocol);
extern int64_t plasm_sys_setsockopt(int fd, int level, int optname, const void *optval, uint32_t optlen);
extern int64_t plasm_sys_bind(int fd, const void *addr, uint32_t addrlen);
extern int64_t plasm_sys_listen(int fd, int backlog);
extern int64_t plasm_sys_accept4(int fd, void *addr, uint32_t *addrlen, int flags);
extern int64_t plasm_sys_epoll_create1(int flags);
extern int64_t plasm_sys_epoll_ctl(int epfd, int op, int fd, void *event);
extern int64_t plasm_sys_epoll_wait(int epfd, void *events, int maxevents, int timeout_ms);
extern int64_t plasm_sys_read(int fd, void *buf, uint64_t count);
extern int64_t plasm_sys_write(int fd, const void *buf, uint64_t count);
extern int64_t plasm_sys_close(int fd);
extern int64_t plasm_sys_getsockname(int fd, void *addr, uint32_t *addrlen);
extern int64_t plasm_sys_connect(int fd, const void *addr, uint32_t addrlen);
extern int64_t plasm_http_listen_tcp(uint16_t port_host_order, uint16_t *out_bound_port);
extern int64_t plasm_http_write_all(int fd, const void *buf, uint64_t len);

/* --- GPU Kernel Handles (optional; pass NULL for CPU-only loopback testing) --- */
typedef struct {
    void *k_scat;       /* k_paged_kv_scatter_bf16.bin */
    void *k_pg8;        /* k_gqa_paged_wmma_bf16.bin */
    void *k_prefill;    /* k_gqa_chunked_prefill_wmma_bf16.bin */
    void *k_mix;        /* k_gqa_mixed_batch_wmma_bf16.bin */
    void *k_lmhead_fsm; /* k_lmhead_reduce_softcap_argmax_fsm.bin */
} PlasmGpuKernels;

/* --- Pluggable GPU Runtime Backend Hooks (optional; NULL for CPU fallback) --- */
typedef struct {
    void *ctx;
    void *(*alloc_vram)(void *ctx, int gpu, size_t size, uint32_t flags);
    void  (*enqueue)(void *ctx, int gpu, const void *desc_va, const void *kernarg_va,
                     uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes);
    void  (*kick_all)(void *ctx);
    long  (*sync_all)(void *ctx);
} PlasmServeBackend;

typedef struct PlasmServer PlasmServer;

typedef struct {
    uint16_t          port;            /* 0 = ephemeral loopback port */
    uint32_t          kv_pool_pages;   /* pages in FullKvPool & SwaKvPool */
    uint32_t          max_reqs;        /* max concurrent requests (<= 128) */
    uint32_t          token_budget;    /* per-step token budget (e.g. 512) */
    int               gpu_enabled;     /* 1 = execute GPU scatter/GQA/FSM-LMHead via backend */
    PlasmGpuKernels   kernels;         /* valid when gpu_enabled == 1 */
    PlasmServeBackend backend;         /* runtime backend hooks (NULL = CPU fallback) */
    const char       *engine_name;     /* optional /health engine tag (default: "plasm-serve") */
} PlasmServerConfig;

typedef struct {
    uint64_t total_requests;
    uint64_t completed_requests;
    uint64_t total_tokens_emitted;
    uint64_t radix_prefix_hits;
    uint64_t fsm_constrained_reqs;
    uint32_t free_full_pages;
    uint32_t free_swa_pages;
    uint32_t total_pool_pages;
} PlasmServerStats;

/* Create and bind the server (non-blocking epoll listen socket). */
PlasmServer *plasm_serve_create(const PlasmServerConfig *cfg);

/* Returns the actual bound TCP port (host byte order). */
uint16_t plasm_serve_port(const PlasmServer *srv);

/* Run one epoll + scheduler + GPU iteration (poll timeout_ms in milliseconds). */
int plasm_serve_poll_once(PlasmServer *srv, int timeout_ms);

/* Signal the server loop to stop (thread-safe). */
void plasm_serve_request_stop(PlasmServer *srv);

/* Run until plasm_serve_request_stop() is called. */
void plasm_serve_run(PlasmServer *srv);

/* Evict all idle RadixAttention pages and return current server stats. */
void plasm_serve_drain_and_stats(PlasmServer *srv, PlasmServerStats *out_stats);

/* Destroy server, close sockets, free arenas. */
void plasm_serve_destroy(PlasmServer *srv);

#ifdef __cplusplus
}
#endif

#endif /* PLASM_SERVE_H */
