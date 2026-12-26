/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 Flash step planner (E3, Plasm, own source; freestanding C, no libc).
 *
 * Builds the per-rank launch list of one target decode/verify step at TP4 for
 * M rows (requests x verify rows): kernel, grid, block, LDS, and the symbolic
 * buffers each launch reads and writes. A workspace arena gives every buffer
 * an offset for the largest M. dsv41_plan_check() replays the list and rejects:
 * a read of a buffer that no earlier launch (or the step input) wrote, a launch
 * whose reads and writes overlap (ping-pong error), a Lamport slot reused by
 * consecutive all-reduces, kernel shape limits (router M, GEMM M tile, LDS).
 *
 * Kernel arguments are filled by per-kernel builders in a later revision; the
 * launch records already carry what the builders need (buffer ids, layer, M).
 */
#ifndef DSV41_STEP_PLAN_H
#define DSV41_STEP_PLAN_H
#include <stdint.h>

#define PL_MAX_M        96          /* rows per step (16 requests x 6 verify rows) */
#define PL_MAX_M_BIG    1024        /* rows of a big step: mid-prefill chunks only (PL_MID_PREFILL, no logits) */
#define PL_SLAB         96          /* row tile of the big GEMM / router variants */
#define KC_SEAM_BIG     4096u       /* B_COUNTERS byte offsets of big steps: seam ceil(M/4) u32 (<= 1 KB) */
#define KC_GEMM_BIG     8192u       /* GEMM epilogue blocks x slabs (<= 768 u32 per slab) */
#define PL_LAYERS       40
#define PL_MAX_LAUNCH   1536
#define PL_MAX_RW       8
#define PL_LAMPORT_SLOTS 3

typedef enum {
    K_EMBED,          /* k_dsv41_embed: vocab-shard token gather -> f32 partial (all-reduced) */
    K_AR_PUSH,        /* dsv41_ar_push: f32 partial(s) -> bf16 Lamport inbox slots */
    K_HC_SEAM,        /* dsv41_hc_seam: hc_post + mixes + Sinkhorn + hc_pre + RMSNorm + MXFP8 */
    K_HC_POST,        /* seam split for Engram layers: hc_post only (hook, not built yet) */
    K_HC_MIX,         /* seam split for Engram layers: mixes + pre + norm (hook, not built yet) */
    K_ENGRAM_GATHER,  /* E2-4b: n-gram ids + host table rows of this rank's shard -> f32 partial (hook) */
    K_ENGRAM_PREP,    /* E2-4b: sum of the 4 inbox slots (all-reduce consumer) -> MXFP8 [M][6144] (hook) */
    K_ENGRAM_GATE,    /* E2-4b: wkv output + stream -> gated stream update (hook) */
    K_GEMM_M1, K_GEMM_M2, K_GEMM_M4, K_GEMM_M6,   /* MXFP8 GEMM, 16/32/64/96 rows */
    K_COMP_PROJ,      /* unused: the compressor projections run on the MXFP8 GEMM (W_COMP) */
    K_DUAL_QKV,       /* k_dsv41_dual_qkv_prep */
    K_Q_ROPE,         /* k_dsv41_q_rope_pack */
    K_CSA2,           /* k_dsv41_csa2_compress */
    K_INDEX_KEY,      /* k_dsv41_index_key */
    K_INDEX_IQW,      /* k_dsv41_index_iqw: index q (from qr_x) and head weights (from xn) */
    K_INDEX_H32,      /* k_dsv41_index_h32 */
    K_SELECT,         /* k_dsv41_select */
    K_ATTN,           /* k_dsv41_attn_a8w8_h16 */
    K_INV_ROPE,       /* k_dsv41_inv_rope_pack */
    K_TO_MXFP8,       /* k_dsv41_bf16_to_mxfp8 */
    K_ROUTER,         /* dsv41_router (M <= 96) */
    K_ROUTER_M16,     /* dsv41_router small build (M <= 16) */
    K_SWIGLU,         /* k_dsv41_shared_swiglu_pad */
    K_MOE_GU,         /* k_dsv41_moe_gu_w4a8 */
    K_MOE_DN,         /* k_dsv41_moe_dn_w4a8_k640 */
    K_HEAD,           /* k_dsv41_top_head(48): vocab shard + local greedy top-1 key (atomic max) */
    K_HEAD16,         /* k_dsv41_top_head (M <= 16) */
    K_TOP_EXCHANGE,   /* k_dsv41_top_exchange: TP4 max of the keys; clears LOGIT_TOP */
    K_TAP,            /* DSpark tap: S -> packed FP8 [M][15360] stage column block (layers 37..39) */
    K_ZERO,           /* fill a buffer with zeros before f32 atomic accumulation (hook) */
    K_ADVANCE,K_DNORM,K_DKV,K_BASE16,K_BASE,K_MARKOV,K_CONFIDENCE,
    K_MOE_GU_SH,      /* routed GU + implicit shared chunks (tasks n_tasks..n_tasks+ceil(M/16)-1, FP8 weights) */
    K_MOE_DN_SH,      /* routed DN mode 3 + implicit shared chunks; one push of moe_out */
    K_SEED_HEAD,      /* k_dsv41_seed_head: pure seed steps, M > 16: top of each run's last row only */
    K_ATTN_INV,       /* nonsplit H16, packed output and inverse rotation */
    K_GEMM_M32,       /* 4-wave 32x64 2D-tiled MXFP8 GEMM (M in 65..96 fused epilogues, ks=1) */
    K_GEMM_K4,        /* 8-wave 32x32 in-LDS split-K MXFP8 GEMM (M in 65..96, ks=1) */
    K_GEMM_K8,        /* 8-wave 16x32 in-LDS split-K MXFP8 GEMM (M <= 16, ks=1, any epilogue) */
    K_GEMM_K16,       /* 8-wave 16x16 in-LDS split-K MXFP8 GEMM (M <= 16, ks=1, EPI_NONE / EPI_PUSH) */
    K_COUNT
} Dsv41Kernel;

typedef enum {
    B_NONE = 0,
    /* step inputs (written by the host before the step) */
    B_TOKENS, B_POS, B_SWA_PIDS, B_COMP_ROWS, B_ROT, B_COUNTERS,
    /* persistent state (KV pools, written by earlier steps; read and appended) */
    B_SWA_KV, B_COMP_KV, B_INDEX_K, B_CSA2_PREV,
    /* hidden stream (ping-pong) and seam coefficients (ping-pong) */
    B_S0, B_S1, B_COEF0, B_COEF1,
    B_XB, B_XN, B_XQ,
    /* attention */
    B_HC_PART, B_LAMPORT_ERR,
    B_QKV_A, B_QR_X, B_Q_B, B_Q8, B_COMP_VG, B_LATENT, B_IDX_Q, B_IDX_W, B_IDX_SCORE, B_TOPK, B_ATTN_IDX,
    B_ATTN_OUT, B_WO_A_X, B_WO_A_OUT, B_WO_B_X, B_PARTIAL,
    /* MoE */
    B_ROUTER_PART, B_TOPK_IDS, B_TOPK_W, B_TASKS, B_SH_GU, B_SH_ACT, B_SH_OUT, B_MOE_ACT, B_MOE_OUT,
    /* TP all-reduce inboxes (one per slot) */
    B_INBOX0, B_INBOX1, B_INBOX2,
    /* head */
    B_LOGIT_TOP, B_TOP_IDS,
    /* Engram (layers 1, 14) and DSpark taps (layers 37..39) */
    B_ENG_PART, B_ENG_X, B_ENG_KV, B_TAP_X,
    B_DRUN,B_DKEEP,B_DNEXT,B_DDEST,B_DPOS,B_DMAP,B_DPROJ,B_DX,B_DKV,
    B_DROPE,B_DMAIN,B_DDIRECT,B_DNOISE,B_DLOGITS,B_DCONF,B_DTBOX,B_DERR,B_ENG_IDS,B_IDX_MERGE0,B_IDX_MERGE1,B_IDX_CAND,
    B_COUNT
} Dsv41Buf;

typedef struct {
    uint16_t round;
    uint16_t kernel, layer;     /* layer 0..39, 40 = step prologue/epilogue */
    uint16_t lamport_slot;      /* K_AR_PUSH / seam consumer: inbox slot, else 0xFFFF */
    uint16_t n_rd, n_wr;
    uint16_t acc;               /* 1: wr[0] accumulates with f32 atomics (must be zero first) */
    uint16_t zrd;               /* bit r: the launch zeroes rd[r] after reading it (PL_FUSE_ZERO) */
    uint16_t epi_zero;          /* GEMM fused epilogue: wr[0] (the f32 block) is zero again at the end */
    uint8_t  rd[PL_MAX_RW], wr[PL_MAX_RW];
    uint32_t grid_wgs, block, lds, M;
    /* for the kernarg builders (dsv41_kargs.h) */
    uint8_t  wt;                /* Dsv41Weight id of the weights this launch reads (W_NONE = none) */
    uint8_t  epi;               /* GEMM fused epilogue mode (EPI_* of dsv41_gemm_epi.h), 0 = none */
    uint8_t  g_flags;           /* GEMM layout: PL_G_PLANAR, PL_G_SHARED_X */
    uint8_t  wt2;               /* second weight id (PL_FUSE_SHARED: W_SH8_GU / W_SH8_DN), else W_NONE */
    uint16_t wl;                /* layer of the weights (0..39, 40 = final / step level) */
    uint16_t cluster;           /* hardware cluster size in workgroups (0 / 1: plain dispatch); grid_wgs % cluster == 0 */
    uint32_t g_n, g_kp;         /* GEMM: N per group, K (padded) */
    uint16_t g_g, g_ks;         /* GEMM: groups, K slices */
} Dsv41Launch;

/* weights a launch reads, per layer (the E0 loader fills a Dsv41WRef table [PL_LAYERS + 4][W_COUNT]) */
typedef enum {
    W_NONE = 0,
    W_WQKV_A,     /* GEMM: wq_a (1280) + wkv (512) rows, K 5120; a = packed FP8, b = E8M0 [N/32][K/32] */
    W_WQ_B,       /* GEMM: this rank's 8192 rows of wq_b, K 1280 */
    W_WO_A,       /* GEMM: this rank's 2 groups of wo_a, N 1024, K 4096 each; groups contiguous */
    W_WO_B,       /* GEMM: wo_b columns of this rank, N 5120, K 2048 */
    W_SH_GU,      /* GEMM: shared expert gate + up of this rank, N 1152, K 5120 */
    W_SH_DN,      /* GEMM: shared expert down of this rank, N 5120, K 640 (padded) */
    W_ENG_WKV,    /* GEMM: Engram wkv, N 25600, K 6144 */
    W_HC_ATTN,    /* seam into attention: a = fn f32 [24][20480], b = base [24], c = scale [3], d = attn_norm bf16 */
    W_HC_FFN,     /* seam into the FFN: same fields, d = ffn_norm bf16 */
    W_FINAL,      /* final seam (layer 40): d = final norm bf16; no mixes */
    W_QKV_NORMS,  /* dual_qkv: a = q_norm bf16 [1280], b = kv_norm bf16 [512] */
    W_SINK,       /* attention: a = sink f32 [16] (this rank's heads) */
    W_ROUTER,     /* router: a = gate bf16 [384][5120], b = bias f32 [384] */
    W_MOE_GU,     /* routed experts of this rank: a = w1 FP4 [384][576][2560], b = w1 E8M0 [384][576][160],
                     c = w3, d = w3 scales (same shapes; expert stride = one dense expert) */
    W_MOE_DN,     /* a = w2 FP4 [384][5120][320] (K padded to 640), b = w2 E8M0 [384][5120][20] */
    W_COMP,       /* compressor of an owner layer, quantized from BF16 at load: a = packed FP8 [G][512][5120]
                     (G = 2: wkv then wgate, ratio 2; G = 1: wkv, ratio 1), b = E8M0 [G][16][160],
                     c = compressor norm bf16 [512] */
    W_DPROJ,W_DKV,
    W_INDEX_Q, /* a=wq_b packed, b=E8M0, c=weights_proj BF16 [32][5120] */
    W_INDEX_K, /* a=wk BF16 [128][512], b=knorm BF16 [128] */
    W_SH8_GU,  /* PL_FUSE_SHARED, raw checkpoint FP8 row-major: a = w1 [576][5120], b = w1 UE8M0 32x32 [18][160],
                  c = w3, d = w3 scales */
    W_SH8_DN,  /* a = w2 [5120][640] (K 576 zero-padded), b = UE8M0 32x32 [160][20] (cols 18..19 = 127) */
    W_COUNT
} Dsv41Weight;

typedef struct {
    uint64_t off[B_COUNT], size[B_COUNT];
    uint64_t total;
    uint32_t max_m, max_tasks;   /* capacity: plan_check rejects launches above it */
} Dsv41Arena;

#define PL_FUSE_EPI  2u   /* GEMM fused epilogues: wq_b + q RoPE/MXFP8, wo_a + MXFP8, wo_b + Lamport push */
#define PL_G_PLANAR   1u  /* GEMM output [G][max_m][N] (ldy = N, y_g = max_m * N) instead of [M][G * N] */
#define PL_G_SHARED_X 2u  /* all groups read the same input [M][K] (x_g = 0) instead of [M][G][K] */
#define PL_FUSE_MOE  4u   /* routed DN mode 3: atomics + last-arriver Lamport push of
                              moe_out + shared_out (add2), zero_after; no ar_push after the MoE */
#define PL_FUSE_SHARED 8u /* needs PL_FUSE_MOE: the shared expert runs as ceil(M/16) extra tasks inside the
                              routed GU/DN; no shared GEMM / swiglu launches */
/* On a seed append with no needed output, keep through the last KV write
 * in layer 39, then compute all main-context DSpark keys. No exchange. */
#define PL_MID_PREFILL 32u
#define PL_SEED_HEAD 16u  /* pure seed (prefill) step, M > 16: K_SEED_HEAD on the T run ends; the top
                              exchange compacts T rows; the engine sets it per step */
#define PL_FUSE_ZERO 1u   /* no zero launches: accumulators are zeroed once at engine init and every
                              consumer zeroes what it read (ar_push, dual_qkv, q_rope, to_mxfp8, swiglu) */

typedef struct {
    uint32_t    n;
    uint32_t    n_allreduce;
    uint32_t    flags;
    uint8_t     zero_at_init[B_COUNT];   /* PL_FUSE_ZERO: zero at engine init, zero again at step end */
    Dsv41Launch l[PL_MAX_LAUNCH];
} Dsv41Plan;

typedef struct {
    uint32_t block, lds, karg_size, max_m;
    const char *blob;            /* served file name; NULL = hook not built yet */
} Dsv41KernelInfo;

extern Dsv41KernelInfo dsv41_kernels[K_COUNT];   /* change only via the opt-in switches below, before planning */
/* opt-in (DSV41_MOE_GU_SH_K4=1 in the server): K_MOE_GU_SH runs 4-wave split-K blob
 * k_dsv41_moe_gu_w4a8_sh_k4.bin (block 128, LDS 12288, same kernargs and grid). Call before
 * dsv41_engine_init and before any plan is built. */
void dsv41_kernels_use_gu_sh_k4(void);
/* Set before loading kernels and constructing plans. Only the routed 112-byte ABI. */
#define PL_GU_BIG_BLOCK 192u
#define PL_GU_BIG_LDS   12288u
void dsv41_kernels_use_gu_big(int on);
/* opt-in (DSV41_MOE_DN_BIG=1, requires DSV41_MOE_DN_TILE=1): routed K_MOE_DN M > PL_MAX_M (Mode 2)
 * runs k_dsv41_moe_dn_w4a8_k640_big_tile.bin (block 256, LDS 12288, 10 WGs/task). */
#define PL_DN_BIG_BLOCK 256u
#define PL_DN_BIG_LDS   12288u
void dsv41_kernels_use_dn_big(int on);
/* opt-in (DSV41_GEMM_BIG2D=1, requires DSV41_GEMM_PLANE=1): K_GEMM_M6 M > PL_MAX_M runs
 * k_dsv41_gemm_mxfp8_big2d.bin (64x128 tile, 8 waves = 256 threads, LDS 18960, N % 128 == 0). */
#define PL_GEMM_BIG2D_BLOCK 256u
#define PL_GEMM_BIG2D_LDS   18960u
void dsv41_kernels_use_gemm_big2d(int on);
/* opt-in (DSV41_GEMM_M32X64=1, requires DSV41_GEMM_PLANE=1): fused-epilogue GEMMs (epi != 0)
 * with M in 65..96 run k_dsv41_gemm_mxfp8_m32x64.bin (32x64 tile, 4 waves = 128 thr, LDS 9476, ks=1).
 * Optional mask: bit0=W_WQ_B, bit1=W_WO_A, bit2=W_WO_B (default 7 = all). */
#define PL_GEMM_M32_BLOCK   128u
#define PL_GEMM_M32_LDS     9476u
void dsv41_kernels_use_gemm_m32(int on);
void dsv41_kernels_use_gemm_m32_mask(int mask);
int dsv41_gemm_m32_enabled(void);
/* opt-in (DSV41_GEMM_K4=1, requires DSV41_GEMM_PLANE=1): M in 65..96 selected GEMMs run
 * k_dsv41_gemm_mxfp8_m32x32_k4.bin (32x32 tile, 8 waves = 256 thr, LDS 16384, ks=1).
 * Optional mask: bit0=W_WO_A, bit1=W_WQKV_A, bit2=W_COMP, bit3=W_WO_B (default 15 = all). */
#define PL_GEMM_K4_BLOCK    256u
#define PL_GEMM_K4_LDS      16384u
void dsv41_kernels_use_gemm_k4(int on);
void dsv41_kernels_use_gemm_k4_mask(int mask);
int dsv41_gemm_k4_enabled(void);
/* opt-in (DSV41_GEMM_M16_INREG=1, requires DSV41_GEMM_PLANE=1): K_GEMM_M1 runs
 * k_dsv41_gemm_mxfp8_m16x32_inreg.bin (16x32, 4 waves = 128 thr, LDS 8196) with ks=1 on fused epi. */
void dsv41_kernels_use_gemm_m16_inreg(int on);
/* (DSV41_GEMM_K8=mask, needs DSV41_GEMM_PLANE=1): M <= 16 GEMMs of the masked weights run the
 * 8-wave in-LDS split-K blobs, ks=1, block 256: bit0 W_WO_A, bit1 W_WO_B, bit2 W_WQ_B (fused epilogues) on
 * k_dsv41_gemm_mxfp8_m16x32_k8.bin (grid G*N/32, LDS 16384); bit3 W_WQKV_A, bit4 W_COMP (EPI_NONE) on
 * k_dsv41_gemm_mxfp8_m16x16_k8.bin (grid G*N/16, LDS 8192). */
#define PL_GEMM_K8_BLOCK    256u
#define PL_GEMM_K8_LDS      16384u
#define PL_GEMM_K16_LDS     8192u
void dsv41_kernels_use_gemm_k8_mask(int mask);
int dsv41_gemm_k8_mask(void);
int dsv41_gemm_m16_inreg_enabled(void);
/* opt-in (DSV41_ROUTER_BIG_V2=1): K_ROUTER M > PL_MAX_M runs k_dsv41_router_big_v2.bin
 * (ceil(M/32) * (E/32) WGs, block 256, LDS 35332). */
#define PL_ROUTER_BIG_V2_LDS 35332u
void dsv41_kernels_use_router_big_v2(int on);
/* opt-in (DSV41_ROUTER_V3=1): K_ROUTER M > PL_MAX_M runs k_dsv41_router_v3.bin
 * (ceil(M/32) * (E/32) WGs, block 256, LDS 51460). */
#define PL_ROUTER_V3_LDS 51460u
void dsv41_kernels_use_router_v3(int on);
/* row slabs of a step: 1 up to PL_MAX_M, else ceil(M / PL_SLAB) */
static inline uint32_t dsv41_slabs(uint32_t M) { return M > PL_MAX_M ? (M + PL_SLAB - 1) / PL_SLAB : 1; }
/* kernels whose code differs for M > PL_MAX_M: the engine runs "<blob stem>_big.bin" for them
 * (GEMM m6 row slabs, router_big, and the 96-row guards of embed / tap / draft norm / draft kv) */
int dsv41_kernel_needs_big(int k);
/* does this launch run the kernel's _big blob? Big steps (M > PL_MAX_M) for the kernels above, and the
 * phase-2 DSpark variants: advance B > 16 or N > 96, markov / confidence B > 16, base head
 * 5B > 80, draft embed 5B > 80, draft top exchange B > 16. At B <= 16 this equals the old M > PL_MAX_M rule. */
int dsv41_launch_big(const Dsv41Launch *l);
/* opt-in (DSV41_SEAM_TG1=1 in the server): seam launches (hc_seam / hc_post / hc_mix) with
 * M <= PL_SEAM_TG1_MAX_M run "<blob stem>_tg1.bin", the 1-token-per-group build of dsv41_hc_seam
 * (HC_TG 1: grid M x 10, M counters, LDS PL_SEAM_TG1_LDS; same kernargs, byte-identical outputs).
 * Call before dsv41_engine_init and before any plan is built. Off: the plan is unchanged. */
#define PL_SEAM_TG1_MAX_M 16u
#define PL_SEAM_TG1_LDS   27656u
/* opt-in (DSV41_SEAM_TG2=1): the remaining seam launches with M <= PL_SEAM_TG2_MAX_M run "<stem>_tg2.bin"
 * (HC_TG 2: grid ceil(M/2) x 10, ceil(M/2) counters <= 32 u32 = KC_SEAM's 128 bytes, LDS PL_SEAM_TG2_LDS).
 * With both on: M <= 16 TG 1, 17..64 TG 2, above TG 4 (GPU sweep: each tier fastest in its range). */
#define PL_SEAM_TG2_MAX_M 64u
#define PL_SEAM_TG2_LDS   54284u
/* opt-in (DSV41_SEAM_TG16=1, needs DSV41_SEAM_PUSH=1): seam launches with M > PL_SEAM_TG16_MIN_M (prefill)
 * run "<stem>_tg16_push.bin", the HC_BIG build (16-token groups, WMMA mixes, push tail: grid ceil(M/16) x 10,
 * no counters, LDS PL_SEAM_TG16_LDS; same kernargs; S and xb bit-identical, mixes in another f32 order). */
#define PL_SEAM_TG16_MIN_M 96u
#define PL_SEAM_TG16_LDS   100932u
void dsv41_kernels_use_seam_tg16(int on);
int dsv41_launch_tg16(const Dsv41Launch *l);
/* opt-in (DSV41_SEAM_TG8=1, needs DSV41_SEAM_PUSH=1): seam launches with min < M <= max run
 * "<stem>_tg8_push.bin", the HC_BIG build with 8-token groups and wide phase 1 (grid ceil(M/8) x 10, no counters,
 * LDS PL_SEAM_TG8_LDS; same kernargs; outputs bit-identical to the tg16 build). The range wins over tg2 / tg16;
 * tg1 keeps M <= PL_SEAM_TG1_MAX_M. Defaults below; DSV41_SEAM_TG8_MIN / _MAX override (validated). */
#define PL_SEAM_TG8_MIN_M  64u
#define PL_SEAM_TG8_MAX_M  256u   /* crossover: TG8 beats tg2 at 64 (by 0.8 us, kept tg2), tg4 at 80..96, tg16 at 200; tg16 wins at 512 */
#define PL_SEAM_TG8_LDS    50980u
void dsv41_kernels_use_seam_tg8(int on, uint32_t min_m, uint32_t max_m);
int dsv41_launch_tg8(const Dsv41Launch *l);
int dsv41_seam_tg8_enabled(void);
/* opt-in (DSV41_KV4=1): the compressed pools of owners 2, 8, 14, 20 hold packed FP4
 * rows (PL_KV4_ROW B E2M1 + PL_KV4_SC B E4M3, one per 16 channels) instead of MXFP8 (512 + 16). Attention of the
 * compressed ratio layers (2..39) and CSA2 (the writer) run "<stem>_kv4.bin" with the same kernargs, strides from
 * the row sizes. SWA pools, DSpark and the index K stay as they are. Call before dsv41_engine_init and kvmem init. */
#define PL_KV4_ROW 256u
#define PL_KV4_SC  32u
#define PL_CSA2_FLAG_FP4 (1u << 2)   /* CsaKargs.flags: the writer's KV4 mode */
void dsv41_kernels_use_kv4(int on);
int dsv41_kv4(void);
void dsv41_kernels_use_attn_inv(uint32_t min_m);  /* 0 disables fusion */
int dsv41_attn_inv_enabled(void);
int dsv41_kernel_has_kv4(int k);           /* K_ATTN, K_CSA2 */
int dsv41_launch_kv4(const Dsv41Launch *l);
static inline uint32_t dsv41_comp_row_bytes(void) { return dsv41_kv4() ? PL_KV4_ROW : 512u; }
static inline uint32_t dsv41_comp_sc_bytes(void) { return dsv41_kv4() ? PL_KV4_SC : 16u; }
void dsv41_kernels_use_seam_tg1(int on);
/* the TG 1 seam launches as one 10-workgroup hardware cluster per token (seam v12 blob,
 * HC_CLUSTER=1; it flags lamport_err and exits on a plain dispatch). Needs the cluster-packet runtime. */
void dsv41_kernels_use_seam_cluster(int on);
void dsv41_kernels_use_seam_tg2(int on);
int dsv41_kernel_has_tg1(int k);           /* the seam kernels (hc_seam / hc_post / hc_mix): TG variants */
int dsv41_launch_tg1(const Dsv41Launch *l);
int dsv41_launch_tg2(const Dsv41Launch *l);
/* tokens per group of a launch: 1, 2 or 4 (4 for every non-seam kernel) */
uint32_t dsv41_launch_seam_tg(const Dsv41Launch *l);
/* token groups (= seam counters, grid / 10) of a seam launch over M rows */
uint32_t dsv41_seam_groups(uint32_t M);
static inline uint32_t dsv41_shared_tasks(uint32_t M) { return (M + 15) / 16; }
extern const char *const dsv41_buf_names[B_COUNT];

/* layer kind helpers (zero-based layer map of DSv4.1 Flash) */
int dsv41_layer_ratio(int L);       /* 0 (window only), 2 or 1 */
int dsv41_layer_owner(int L);       /* produces compressed KV + index K */
int dsv41_layer_indexes(int L);     /* computes its own top positions (owner or reindex) */
int dsv41_layer_engram(int L);

/* routed MoE task bound for M rows (E=384, top-6): U + (P - U)/16, U = min(P, E), P = 6M */
uint32_t dsv41_moe_tasks_bound(uint32_t M);
/* arena for max_m rows; 0 on success; -1 if max_tasks < dsv41_moe_tasks_bound(max_m) */
int  dsv41_arena_init(Dsv41Arena *a, uint32_t max_m, uint32_t max_tasks);
/* plan one step of M rows (1 <= M <= PL_MAX_M, or <= PL_MAX_M_BIG with PL_MID_PREFILL); 0 on success,
 * else a negative code */
/* batch = number of leading verify runs, or all prompts for pure seed. */
int dsv41_append_draft_rows(Dsv41Plan *p,uint32_t M,uint32_t batch,uint32_t verify_rows);
int dsv41_append_draft(Dsv41Plan *p,uint32_t M,uint32_t batch,int seed_only);
int  dsv41_plan_step(Dsv41Plan *p, uint32_t M, uint32_t flags);
/* replay checks; 0 on success, else the index of the first bad launch + 1 (and *why) */
int  dsv41_plan_check(const Dsv41Plan *p, const Dsv41Arena *a, const char **why);

#endif
