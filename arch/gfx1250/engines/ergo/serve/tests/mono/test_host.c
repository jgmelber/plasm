// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// test_host.c: the engine side of the monokernel on the CPU. Links the real ergo_batch.o and the enqueue code of kfd_mgpu.o with
// every function that could reach a device replaced (KFD is never initialized, allocations are plain memory at fixed addresses,
// kick and sync are a fake packet processor). Driven by test_host.py: commands on stdin, packets and state on stdout.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef unsigned char u8;
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif
static u64 bump = 0x200000000000ull;   // the same allocations give the same addresses in every build
static void *map(u64 n) { n = (n + 0xFFFF) & ~0xFFFFull; void *p = mmap((void *)bump, n, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0); if (p == MAP_FAILED) { perror("mmap"); exit(1); } bump += n + 0x10000; printf("M %lx %lx\n", (u64)p, n); return p; }
u32 g_n_gpus = 4; extern u32 m_n_gpus; extern u8 g_gpus[]; extern u64 cb_kern_va[]; extern const char *cb_kname_tbl[]; extern u32 cb_kern_count, g_mgpu_fatal;
extern void *cb_get_ws(int); extern int ergo_cb_forward(void *); extern u32 ergo_embed_gpu, ergo_cb_debug_layers, ergo_sm_ov, ergo_ar_push_sh, ergo_ar_push_attn, ergo_ar_push_ffn; extern u64 ergo_lamp_err_va; extern u64 (*ergo_cb_sample_hook)(void);
extern u64 cb_kv_lptr[], cb_meta_dev[], cb_bt_full_dev[], cb_bt_swa_dev[];
#define W __attribute__((weak))
extern u32 ergo_mono W, ergo_mono_cut W, ergo_mono_sliding W, ergo_mono_global W, ergo_mono_reqs W, ergo_mono_off W, ergo_mono_bound W, ergo_mono_flags W, ergo_sh8 W;
extern u64 cb_mono_ws[] W, cb_mono_in[] W, cb_mono_meta[] W, cb_mono_ltab[] W, cb_mono_err_va W, cb_mono_dbg_va W, cb_mono_fills W; extern u32 cb_mono_seq W, cb_mono_mprev W;
const char *g_kern_dir; u64 g_ergo_output_w[8], g_ergo_final_norm[8]; void *g_ergo_embed_host; u32 dsp_kern_count; u64 dsp_kern[1];
#define THUNK(name, fn) __asm__(".globl " #name "\n" #name ": push %rbp\n mov %rsp,%rbp\n push %rcx\n push %rdx\n push %rsi\n push %rdi\n push %r8\n push %r9\n push %r10\n push %r11\n and $-16,%rsp\n call " #fn "\n lea -64(%rbp),%rsp\n pop %r11\n pop %r10\n pop %r9\n pop %r8\n pop %rdi\n pop %rsi\n pop %rdx\n pop %rcx\n pop %rbp\n ret\n")
static u8 *layers;   // ErgoLayer[4][64], 256 B
__attribute__((used)) static void *c_layer(int g, int l) { return layers + (g * 64 + l) * 256; } THUNK(ergo_get_layer, c_layer);
__attribute__((used)) static void *c_vram(int g, u64 n) { (void)g; return map(n); } THUNK(kfd_mgpu_alloc_vram, c_vram); THUNK(kfd_mgpu_alloc_vram_p2p, c_vram);
__attribute__((used)) static void *c_shared(u64 n) { return map(n); } THUNK(kfd_mgpu_alloc_shared, c_shared);
__attribute__((used)) static void c_str(const char *s) { fputs(s, stderr); fputs(s, stdout); } THUNK(muse_print_str, c_str);
__attribute__((used)) static void c_dec(u64 v) { fprintf(stderr, "%lu", v); printf("%lu", v); } THUNK(muse_print_dec, c_dec);
__attribute__((used)) static int c_zero(void) { return 0; } THUNK(ergo_cb_dspark_step_df, c_zero); THUNK(kfd_mgpu_kick_all, c_zero);
__attribute__((used)) static int c_tap(int il) { if (il >= 0) { printf("T %d", il); for (int g = 0; g < 4; g++) printf(" %lu", *(u64 *)(g_gpus + g * 256 + 0x48)); printf("\n"); } return 0; } THUNK(ergo_cb_dspark_capture, c_tap);
// ---- the fake packet processor
typedef struct { u16 hdr, setup, wx, wy, wz, r0; u32 gx, gy, gz, priv, grp; u64 obj, ka, r2, sig; } Pkt;
static u64 rptr[4]; static int fail_layer = -1, fail_left;
static int cmp8(const void *a, const void *b) { u64 x = *(u64 *)a, y = *(u64 *)b; return x < y ? -1 : x > y; }
static const char *name_of(int g, u64 obj) { for (u32 i = 0; i < cb_kern_count; i++) if (cb_kern_va[g * cb_kern_count + i] == obj) return cb_kname_tbl[i]; return "?"; }
__attribute__((used)) static long c_sync(void) {
  printf("S\n");
  for (int g = 0; g < 4; g++) { u64 w = *(u64 *)(g_gpus + g * 256 + 0x48); Pkt *ring = *(Pkt **)(g_gpus + g * 256 + 0x10); static u64 kas[4096]; u32 nk = 0;
    for (u64 q = rptr[g]; q < w && nk < 4096; q++) if (ring[q & 4095].obj && ring[q & 4095].ka) kas[nk++] = ring[q & 4095].ka; qsort(kas, nk, 8, cmp8);
    for (; rptr[g] < w; rptr[g]++) { Pkt *p = ring + (rptr[g] & 4095); int type = p->hdr & 255; if (p->sig) *(int64_t *)(p->sig + 8) -= 1; if (type == 3 || type == 1) continue;
      const char *nm = name_of(g, p->obj); u32 n = 256; for (u32 i = 0; i < nk; i++) if (kas[i] > p->ka) { if (kas[i] - p->ka < n) n = kas[i] - p->ka; break; }
      printf("P %d %lu %s %u %u %u %u %lx ", g, rptr[g], nm, p->hdr, p->gx, p->wx, p->grp, p->ka); for (u32 i = 0; i < n; i++) printf("%02x", ((u8 *)p->ka)[i]); printf("\n");
      if (strstr(nm, "_mono_")) { u32 il = ((u32 *)p->ka)[4]; if (g == 2 && (int)il == fail_layer && fail_left > 0) { fail_left--; u64 err = *(u64 *)(p->ka + 0x38), dbg = *(u64 *)(p->ka + 0x40);
            *(u32 *)err = 0x90000000u | 2u << 16 | il << 8 | 6;
            u32 *r = (u32 *)(dbg + ((2 * 256 + 17) * 16 + 3) * 16); r[0] = 6 << 4 | 2; r[1] = il | 1 << 16; r[2] = 99; r[3] = 1;
            u32 *r2 = (u32 *)(dbg + ((0 * 256 + 5) * 16 + 1) * 16); r2[0] = 9 << 4 | 1; r2[1] = il; r2[2] = 7; r2[3] = 1; } } }
    *(u64 *)(*(u8 **)(g_gpus + g * 256 + 0x20) + 0x80) = w; *(u64 *)(g_gpus + g * 256 + 0x50) = w; *(u64 *)(g_gpus + g * 256 + 0xA8) = w; *(u32 *)(g_gpus + g * 256 + 0x0C) = 0; }
  return 0; }
THUNK(kfd_mgpu_sync_all, c_sync);
static u64 c_hook(void) { printf("H\n"); c_sync(); return 0; }   // the sampling hook: syncs as the engine's does
typedef struct { u32 tok_offset, seq_pos, req_slot, tile_m; } Tile;
typedef struct { const u32 *tok_ids; const u64 *tok_meta; const Tile *tiles; const u32 *bt_full, *bt_swa; u32 *out_preds; u32 M, n_tiles, max_reqs, max_pages_req, capture_taps, lm_start_tok; u64 n_decode_reqs; const u32 *lm_row_idx; u32 n_lm, pad; } FwdArgs;
#define PAGES 66560
static u32 ids_[4096], preds[4096], lm[4096]; static u64 meta[4096]; static Tile tiles[4096]; static u32 *btf, *bts;
static void hex(const char *tag, int g, int i, const void *p, u32 n) { printf("%s %d %d ", tag, g, i); for (u32 k = 0; k < n; k++) printf("%02x", ((const u8 *)p)[k]); printf("\n"); }
int main(int ac, char **av) {
  if (ac < 2) return 1; g_kern_dir = av[1]; m_n_gpus = g_n_gpus = 4; ergo_embed_gpu = 0; setvbuf(stdout, 0, _IOFBF, 1 << 20);
  for (int g = 0; g < 4; g++) { *(void **)(g_gpus + g * 256 + 0x10) = map(4096 * 64); for (int o = 0x20; o <= 0x40; o += 8) if (o != 0x30 && o != 0x38) *(void **)(g_gpus + g * 256 + o) = map(4096); g_ergo_output_w[g] = 0x600000000000ull + g * 4096; g_ergo_final_norm[g] = 0x610000000000ull + g * 4096; }
  layers = map(4 * 64 * 256); for (int g = 0; g < 4; g++) for (int l = 0; l < 64; l++) { u64 *L = (u64 *)(layers + (g * 64 + l) * 256); for (int i = 0; i < 26; i++) L[i] = 0x700000000000ull + ((u64)g << 32) + (l << 16) + i * 256; ((u32 *)L)[0xD0 / 4] = l == 0; ((u32 *)L)[0xD4 / 4] = (l + 1) % 4 == 0; }
  g_ergo_embed_host = map(9ull << 30); btf = map((u64)PAGES * 64 * 4); bts = map((u64)PAGES * 64 * 4);
  char cmd[64]; static u32 dbg_layers;
  while (scanf("%63s", cmd) == 1) {
    if (!strcmp(cmd, "set")) { char n[32]; long v; if (scanf("%31s %ld", n, &v) != 2) return 2;
#define V(s) if (!strcmp(n, #s)) { if (!&s) { if (v) return 3; } else s = v; continue; }
      V(ergo_mono) V(ergo_mono_cut) V(ergo_mono_sliding) V(ergo_mono_global) V(ergo_mono_reqs) V(ergo_mono_off) V(ergo_mono_bound) V(ergo_mono_flags) V(ergo_sh8) V(ergo_cb_debug_layers) V(ergo_sm_ov) V(ergo_ar_push_sh) V(ergo_ar_push_attn) V(ergo_ar_push_ffn)
      if (!strcmp(n, "lamp")) { if (ergo_lamp_err_va) *(u32 *)ergo_lamp_err_va = v; continue; }
      return 4; }
    if (!strcmp(cmd, "fail")) { if (scanf("%d %d", &fail_layer, &fail_left) != 2) return 2; continue; }
    if (!strcmp(cmd, "poke")) { if (&cb_mono_ws && cb_mono_ws[0]) { *(u8 *)(cb_mono_ws[3] + 0x6400000) = 0; *(u8 *)(cb_mono_in[1] + 4096) = 0; } continue; }
    if (!strcmp(cmd, "dump")) { if (!&cb_mono_ltab || !cb_mono_ltab[0]) { printf("D none\n"); continue; }
      for (int g = 0; g < 4; g++) { for (int l = 0; l < 64; l++) hex("L", g, l, (u8 *)cb_mono_ltab[g] + l * 256, 256); hex("U", g, 0, (void *)cb_mono_meta[g], 8192);
        for (int l = 0; l < 64; l++) hex("K", g, l, cb_kv_lptr + (g * 64 + l) * 4, 32);
        printf("A %d ltab %lx meta %lx ws %lx in %lx btf %lx bts %lx tok %lx xh %lx xb %lx err %lx dbg %lx fn %lx\n", g, cb_mono_ltab[g], cb_mono_meta[g], cb_mono_ws[g], cb_mono_in[g], cb_bt_full_dev[g], cb_bt_swa_dev[g], cb_meta_dev[g] + 0x4000, ((u64 *)cb_get_ws(g))[0], ((u64 *)cb_get_ws(g))[2], cb_mono_err_va, cb_mono_dbg_va, g_ergo_final_norm[g]); }
      printf("D ok\n"); continue; }
    if (!strcmp(cmd, "step")) { u32 nreq, lmode, M = 0, nt = 0; if (scanf("%u %u", &lmode, &nreq) != 2) return 2;
      for (u32 r = 0; r < nreq; r++) { u32 slot, rows, pos; if (scanf("%u %u %u", &slot, &rows, &pos) != 3) return 2; for (u32 i = 0; i < rows; i++, M++) { if (!(i & 7)) tiles[nt++] = (Tile){ M, pos + i, slot, rows - i < 8 ? rows - i : 8 }; ids_[M] = 1000 + M; meta[M] = (u64)slot << 32 | (pos + i); lm[M] = M; } }
      FwdArgs a = { ids_, meta, tiles, btf, bts, lmode == 2 ? 0 : preds, M, nt, 64, PAGES, 1, 0, nreq, lm, M, 0 }; *(void **)&ergo_cb_sample_hook = lmode == 1 ? (void *)c_hook : 0;
      if (!cb_get_ws(0) || !((u64 *)cb_get_ws(0))[0]) { extern int ergo_cb_init(void); dbg_layers = ergo_cb_debug_layers; if (ergo_cb_init() < 0) return 5; }
      for (int g = 0; g < 4; g++) memset((void *)((u64 *)cb_get_ws(g))[23], 0, 8 << 20);   // the kernarg ring: nothing stale behind a kernarg
      printf("B\n"); int rc = ergo_cb_forward(&a);
      printf("E %d %d %u %u %lu %u %u %d %u\n", rc, g_mgpu_fatal, &cb_mono_seq ? cb_mono_seq : 0, &cb_mono_mprev ? cb_mono_mprev : 0, &cb_mono_fills ? cb_mono_fills : 0, &cb_mono_err_va && cb_mono_err_va ? *(u32 *)cb_mono_err_va : 0, &ergo_mono ? ergo_mono : 0,
             &cb_mono_ws && cb_mono_ws[0] ? *(u8 *)(cb_mono_ws[3] + 0x6400000) : -1, &cb_mono_in && cb_mono_in[0] ? *(u8 *)(cb_mono_in[1] + 4096) : 0);
      fflush(stdout); continue; }
    return 6; }
  return 0; }
