/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * DSv4.1 Flash step planner (E3). See dsv41_step_plan.h. Freestanding C.
 */
#include "dsv41_step_plan.h"
#include "dsv41_rows.h"   /* DSV41_DRAFT_MAX, DSV41_DRAFT_VERIFY_M (phase 2 limits) */

#define DIM      5120u
#define HC       4u
#define NHEAD    16u              /* local heads at TP4 */
#define HDIM     512u
#define QLORA    1280u
#define QKV_A    1792u            /* Q A 1280 + window KV 512 (replicated) */
#define QB_N     (NHEAD * HDIM)   /* 8192 */
#define WOA_G    2u
#define WOA_K    4096u
#define WOA_N    1024u
#define WOB_K    (WOA_G * WOA_N)  /* 2048 */
#define SH_N     576u             /* shared expert inter / TP4 */
#define SH_KP    640u
#define E_ROUTED 384u
#define TOPK     6u
#define IDX_HEADS 32u
#define IDX_TOPK 512u

const char *const dsv41_buf_names[B_COUNT] = {
    "none", "tokens", "pos", "swa_pids", "comp_rows", "rot", "counters",
    "swa_kv", "comp_kv", "index_k", "csa2_prev",
    "S0", "S1", "coef0", "coef1", "xb", "xn", "xq", "hc_part", "lamport_err",
    "qkv_a", "qr_x", "q_b", "q8", "comp_vg", "latent", "idx_q", "idx_w", "idx_score", "topk", "attn_idx",
    "attn_out", "wo_a_x", "wo_a_out", "wo_b_x", "partial",
    "router_part", "topk_ids", "topk_w", "tasks", "sh_gu", "sh_act", "sh_out", "moe_act", "moe_out",
    "inbox0", "inbox1", "inbox2", "logit_top", "top_ids", "eng_part", "eng_x", "eng_kv", "tap_x",
    "drun","dkeep","dnext","ddest","dpos","dmap","dproj","dx","dkv",
    "drope","dmain","ddirect","dnoise","dlogits","dconf","dtbox","derr","eng_ids","idx_merge0","idx_merge1","idx_cand",
};

/* block, LDS, kernarg bytes, max M rows; LDS and kernarg as in the blob headers */
Dsv41KernelInfo dsv41_kernels[K_COUNT] = {
    [K_EMBED]     = {256, 0, 32, PL_MAX_M, "k_dsv41_embed.bin"},
    [K_AR_PUSH]   = {256, 0, 72, 4096, "k_dsv41_ar_push.bin"},
    [K_HC_SEAM]   = {256, 107540, 216, 4096, "k_dsv41_hc_seam.bin"},
    [K_HC_POST]   = {256, 107540, 216, 4096, "k_dsv41_hc_seam.bin"},   /* seam: fn = norm_w = null */
    [K_HC_MIX]    = {256, 107540, 216, 4096, "k_dsv41_hc_seam.bin"},   /* seam: HC_SRC_IDENTITY, S = null */
    [K_ENGRAM_GATHER] = {64,0,64,4096,"k_dsv41_engram_gather.bin"},
    [K_ENGRAM_PREP]   = {256, 0, 0, PL_MAX_M, 0},
    [K_ENGRAM_GATE]   = {256,96,64,4096,"k_dsv41_engram_gate.bin"},
    [K_GEMM_M1]   = {128, 8196, 216, 16, "k_dsv41_gemm_mxfp8_m1_kw4.bin"},     /* + fused epilogues */
    [K_GEMM_M2]   = {128, 16388, 216, 32, "k_dsv41_gemm_mxfp8_m2_kw4.bin"},
    [K_GEMM_M4]   = {128, 32772, 216, 64, "k_dsv41_gemm_mxfp8_m4_kw4.bin"},
    [K_GEMM_M6]   = {128, 49156, 216, 96, "k_dsv41_gemm_mxfp8_m6_kw4.bin"},
    [K_COMP_PROJ] = {256, 0, 0, PL_MAX_M, 0},
    [K_DUAL_QKV]  = {128, 16, 96, 4096, "k_dsv41_dual_qkv_prep.bin"},
    [K_Q_ROPE]    = {128, 0, 64, 4096, "k_dsv41_q_rope_pack.bin"},
    [K_CSA2]      = {128, 16, 128, 4096, "k_dsv41_csa2_compress.bin"},
    [K_INDEX_KEY] = {256, 4096, 8, 4096, "k_dsv41_index_key.bin"},
    [K_INDEX_IQW] = {256, 16384, 8, 4096, "k_dsv41_index_iqw.bin"},
    [K_INDEX_H32] = {32, 0, 16, 4096, "k_dsv41_index_h32.bin"},   /* <= 6 rows per record, records per step free */
    [K_SELECT]    = {256, 8232, 16, 4096, "k_dsv41_select.bin"},
    [K_ATTN]      = {128, 152576, 160, 4096, "k_dsv41_attn_a8w8_h16.bin"},
    [K_ATTN_INV]  = {128, 152576, 184, 4096, "k_dsv41_attn_a8w8_h16_inv.bin"},
    [K_INV_ROPE]  = {128, 0, 64, 4096, "k_dsv41_inv_rope_pack.bin"},
    [K_TO_MXFP8]  = {128, 0, 64, 4096, "k_dsv41_bf16_to_mxfp8.bin"},
    [K_ROUTER]    = {256, 222212, 96, 96, "k_dsv41_router.bin"},
    [K_ROUTER_M16]= {256, 37892, 96, 16, "k_dsv41_router_m16.bin"},
    [K_SWIGLU]    = {128, 0, 64, 4096, "k_dsv41_shared_swiglu_pad.bin"},
    [K_MOE_GU]    = {32, 2048, 112, 4096, "k_dsv41_moe_gu_w4a8.bin"},
    [K_MOE_DN]    = {32, 0, 176, 4096, "k_dsv41_moe_dn_w4a8_k640.bin"},   /* E2-1 v3 layout (Mode 3 push fields) */
    [K_HEAD]      = {256, 24576, 32, PL_MAX_M, "k_dsv41_top_head48.bin"},   /* M <= 16: top_head, LDS 8192 */
    [K_HEAD16]    = {256, 8192, 32, 16, "k_dsv41_top_head.bin"},
    [K_TOP_EXCHANGE] = {256, 0, 72, PL_MAX_M, "k_dsv41_top_exchange.bin"},
    [K_TAP]       = {256,0,32,96,"k_dsv41_draft_tap.bin"},
    [K_ADVANCE]   = {256,64,112,DSV41_DRAFT_VERIFY_M,"k_dsv41_advance.bin"},   /* M = verify rows */
    [K_DNORM]     = {256,32,40,96,"k_dsv41_draft_norm.bin"},
    [K_DKV]       = {256,32,96,96,"k_dsv41_draft_kv.bin"},
    [K_BASE16]    = {256,8192,32,16,"k_dsv41_head.bin"},
    [K_BASE]      = {256,24576,32,5*DSV41_DRAFT_MAX,"k_dsv41_head48.bin"},   /* M = 5 x verify runs */
    [K_MARKOV]    = {256,2048,56,DSV41_DRAFT_MAX,"k_dsv41_markov.bin"},
    [K_CONFIDENCE]= {256,32,48,DSV41_DRAFT_MAX,"k_dsv41_confidence.bin"},
    [K_MOE_GU_SH] = {32, 2048, 160, 4096, "k_dsv41_moe_gu_w4a8_sh.bin"},    /* E2-1 v4 Dsv41MoeGuSharedArgs */
    [K_MOE_DN_SH] = {32, 0, 208, 4096, "k_dsv41_moe_dn_w4a8_k640_sh.bin"},  /* Dsv41MoeDnSharedArgs */
    [K_SEED_HEAD] = {256, 8192, 48, PL_MAX_M, "k_dsv41_seed_head.bin"},     /* Dsv41SeedHead, grid 2020 */
    [K_GEMM_M32]  = {128, 9476, 216, 96, "k_dsv41_gemm_mxfp8_m32x64.bin"},
    [K_GEMM_K4]   = {256, 16384, 216, 96, "k_dsv41_gemm_mxfp8_m32x32_k4.bin"},
    [K_GEMM_K8]   = {256, 16384, 216, 16, "k_dsv41_gemm_mxfp8_m16x32_k8.bin"},
    [K_GEMM_K16]  = {256, 8192, 216, 16, "k_dsv41_gemm_mxfp8_m16x16_k8.bin"},
    [K_ZERO]      = {256, 0, 0, 1u << 30, 0},
};

void dsv41_kernels_use_gu_sh_k4(void) {
    dsv41_kernels[K_MOE_GU_SH].block = 128;
    dsv41_kernels[K_MOE_GU_SH].lds = 12288;
    dsv41_kernels[K_MOE_GU_SH].blob = "k_dsv41_moe_gu_w4a8_sh_k4.bin";
}

static int g_gu_big, g_dn_big;
void dsv41_kernels_use_gu_big(int on) { g_gu_big = on != 0; }
void dsv41_kernels_use_dn_big(int on) { g_dn_big = on != 0; }
static int g_gemm_big2d, g_gemm_m32, g_gemm_k4, g_gemm_m16_inreg, g_router_big_v2, g_router_v3;
void dsv41_kernels_use_gemm_big2d(int on) { g_gemm_big2d = on != 0; }
void dsv41_kernels_use_gemm_m32(int on) { g_gemm_m32 = on ? 7 : 0; }
void dsv41_kernels_use_gemm_m32_mask(int mask) { g_gemm_m32 = mask & 7; }
int dsv41_gemm_m32_enabled(void) { return g_gemm_m32; }
void dsv41_kernels_use_gemm_k4(int on) { g_gemm_k4 = on ? 15 : 0; }
void dsv41_kernels_use_gemm_k4_mask(int mask) { g_gemm_k4 = mask & 15; }
int dsv41_gemm_k4_enabled(void) { return g_gemm_k4; }
void dsv41_kernels_use_gemm_m16_inreg(int on) { g_gemm_m16_inreg = on != 0; }
static int g_gemm_k8;
void dsv41_kernels_use_gemm_k8_mask(int mask) { g_gemm_k8 = mask & 31; }
int dsv41_gemm_k8_mask(void) { return g_gemm_k8; }
static int k8_bit(int wt) {
    return wt == W_WO_A ? 1 : wt == W_WO_B ? 2 : wt == W_WQ_B ? 4 : wt == W_WQKV_A ? 8 : wt == W_COMP ? 16 : 0;
}
int dsv41_gemm_m16_inreg_enabled(void) { return g_gemm_m16_inreg; }
void dsv41_kernels_use_router_big_v2(int on) { g_router_big_v2 = on != 0; }
void dsv41_kernels_use_router_v3(int on) { g_router_v3 = on != 0; }

int dsv41_kernel_needs_big(int k) {
    if (k == K_MOE_GU) return g_gu_big;
    if (k == K_MOE_DN) return g_dn_big;
    return k == K_GEMM_M6 || k == K_ROUTER || k == K_EMBED || k == K_TAP || k == K_DNORM || k == K_DKV ||
           k == K_HEAD || k == K_TOP_EXCHANGE ||   /* big decode steps (C512_PLAN.md): head48 guard, exchange region */
           k == K_ADVANCE || k == K_MARKOV || k == K_CONFIDENCE || k == K_BASE;   /* phase 2 DSpark B > 16 */
}

static int g_seam_tg1, g_seam_tg2, g_seam_tg16, g_seam_tg8, g_seam_cluster;
static uint32_t g_tg8_min = PL_SEAM_TG8_MIN_M, g_tg8_max = PL_SEAM_TG8_MAX_M;
void dsv41_kernels_use_seam_tg16(int on) { g_seam_tg16 = on != 0; }
void dsv41_kernels_use_seam_tg8(int on, uint32_t min_m, uint32_t max_m) { g_seam_tg8 = on != 0; g_tg8_min = min_m; g_tg8_max = max_m; }
void dsv41_kernels_use_seam_tg1(int on) { g_seam_tg1 = on != 0; }
void dsv41_kernels_use_seam_tg2(int on) { g_seam_tg2 = on != 0; }
void dsv41_kernels_use_seam_cluster(int on) { g_seam_cluster = on != 0; }
int dsv41_kernel_has_tg1(int k) { return k == K_HC_SEAM || k == K_HC_POST || k == K_HC_MIX; }
static uint32_t seam_tg(uint32_t M) {
    if (g_seam_tg1 && M <= PL_SEAM_TG1_MAX_M) return 1;  /* before tg8 / tg16: their ranges start above it */
    if (g_seam_tg8 && M > g_tg8_min && M <= g_tg8_max) return 8;
    if (g_seam_tg16 && M > PL_SEAM_TG16_MIN_M) return 16;
    if (g_seam_tg2 && M <= PL_SEAM_TG2_MAX_M) return 2;
    return 4;
}
uint32_t dsv41_seam_groups(uint32_t M) { const uint32_t t = seam_tg(M); return (M + t - 1) / t; }
uint32_t dsv41_launch_seam_tg(const Dsv41Launch *l) { return dsv41_kernel_has_tg1(l->kernel) ? seam_tg(l->M) : 4; }
int dsv41_launch_tg1(const Dsv41Launch *l) { return dsv41_launch_seam_tg(l) == 1; }
int dsv41_launch_tg2(const Dsv41Launch *l) { return dsv41_launch_seam_tg(l) == 2; }
int dsv41_launch_tg16(const Dsv41Launch *l) { return dsv41_launch_seam_tg(l) == 16; }
int dsv41_launch_tg8(const Dsv41Launch *l) { return dsv41_launch_seam_tg(l) == 8; }
int dsv41_seam_tg8_enabled(void) { return g_seam_tg8; }

static int g_kv4;
void dsv41_kernels_use_kv4(int on) { g_kv4 = on != 0; }
int dsv41_kv4(void) { return g_kv4; }
static uint32_t g_attn_inv_min_m;
void dsv41_kernels_use_attn_inv(uint32_t m) { g_attn_inv_min_m = m; }
int dsv41_attn_inv_enabled(void) { return g_attn_inv_min_m != 0; }
int dsv41_kernel_has_kv4(int k) { return k == K_ATTN || k == K_ATTN_INV || k == K_CSA2; }
int dsv41_launch_kv4(const Dsv41Launch *l) {
    return g_kv4 && dsv41_kernel_has_kv4(l->kernel) && l->layer < 40 && dsv41_layer_ratio(l->layer) != 0;
}

int dsv41_launch_big(const Dsv41Launch *l) {
    switch (l->kernel) {
    case K_ADVANCE:      return l->M > PL_MAX_M || l->grid_wgs > 16;   /* M = verify rows N, grid = runs B */
    case K_MARKOV:
    case K_CONFIDENCE:   return l->M > 16;                             /* M = B */
    case K_BASE:         return l->M > 80;                             /* M = 5B */
    case K_EMBED:        /* the draft embed reads B_DNEXT (5B rows); the target embed reads tokens (its layer is 40 too) */
                         return l->M > (l->n_rd && l->rd[0] == B_DNEXT ? 80u : (unsigned)PL_MAX_M);
    case K_TOP_EXCHANGE: return l->M > PL_MAX_M || (l->round && l->M > 16);           /* draft columns: B rows */
    default:             return l->M > PL_MAX_M && dsv41_kernel_needs_big(l->kernel);
    }
}

int dsv41_layer_ratio(int L) { return (L < 2 || L >= 40) ? 0 : L < 20 ? 2 : 1; }
int dsv41_layer_owner(int L) { return L == 2 || L == 8 || L == 14 || L == 20; }
int dsv41_layer_indexes(int L) { return dsv41_layer_owner(L) || L == 24 || L == 28 || L == 32 || L == 36; }
int dsv41_layer_engram(int L) { return L == 1 || L == 14; }

/* ---------------------------------------------------------------- arena */
static uint64_t al(uint64_t x) { return (x + 255u) & ~(uint64_t)255u; }

static uint32_t draft_tasks(uint32_t M) {
    const uint32_t P=3*M,U=P<128?P:128;
    return U+(P-U)/16;
}

uint32_t dsv41_moe_tasks_bound(uint32_t M) {
    const uint32_t P = M * TOPK, U = P < E_ROUTED ? P : E_ROUTED;
    return U + (P - U) / 16;
}

int dsv41_arena_init(Dsv41Arena *a, uint32_t m, uint32_t max_tasks) {
    if (!m || m > PL_MAX_M_BIG || max_tasks < dsv41_moe_tasks_bound(m)) return -1;
    a->max_m = m;
    a->max_tasks = max_tasks;
    uint64_t sz[B_COUNT];
    for (int i = 0; i < B_COUNT; ++i) sz[i] = 0;
    sz[B_TOKENS] = 4ull * m;           sz[B_POS] = 4ull * m;
    sz[B_SWA_PIDS] = 4ull * m;         sz[B_COMP_ROWS] = 16ull * m;
    sz[B_COUNTERS] = 4096;   /* [0,128) seam (ceil(M/4) u32), [128,132) router, [512,832) MoE DN push
                                (80 n tiles), [1024,4096) GEMM epilogue blocks (<= 768) */
    if (m > PL_MAX_M)        /* big steps: router 1 + slabs u32 at 128; seam at KC_SEAM_BIG; GEMM x slabs */
        sz[B_COUNTERS] = KC_GEMM_BIG + 3072ull * dsv41_slabs(m);
    sz[B_S0] = sz[B_S1] = 2ull * m * HC * DIM;
    sz[B_COEF0] = sz[B_COEF1] = 4ull * m * 24;
    sz[B_XB] = sz[B_XN] = 2ull * m * DIM;
    sz[B_XQ] = 1ull * m * DIM + m * (DIM / 32);
    sz[B_QKV_A] = 4ull * m * QKV_A;
    sz[B_QR_X] = 1ull * m * QLORA + m * (QLORA / 32);
    sz[B_Q_B] = 4ull * m * QB_N;
    sz[B_Q8] = 1ull * m * QB_N + m * NHEAD * 16;
    sz[B_COMP_VG] = 4ull * m * 2 * HDIM;
    sz[B_LATENT] = 2ull * m * HDIM;
    sz[B_IDX_Q] = 1ull * m * IDX_HEADS * 64 + m * IDX_HEADS * 4;
    sz[B_HC_PART] = 4ull * m * 10 * 26;            /* seam partial mixes [M][10 chunks][26] */
    sz[B_LAMPORT_ERR] = 4;                         /* sticky: kept apart from the self-resetting counters */
    sz[B_IDX_W] = 4ull * m * IDX_HEADS;
    sz[B_TOPK] = 4ull * m * IDX_TOPK;
    sz[B_ATTN_OUT] = 2ull * m * QB_N;
    sz[B_WO_A_X] = 1ull * m * WOA_G * WOA_K + m * WOA_G * (WOA_K / 32);
    sz[B_WO_A_OUT] = 4ull * m * WOB_K;
    sz[B_WO_B_X] = 1ull * m * WOB_K + m * (WOB_K / 32);
    sz[B_PARTIAL] = 4ull * m * DIM;
    sz[B_ROUTER_PART] = 4ull * 8 * m * E_ROUTED;
    if (m > PL_MAX_M)        /* router_big: + cnt [slabs][E] + rank [M * top_k] u32 */
        sz[B_ROUTER_PART] += 4ull * (dsv41_slabs(m) * E_ROUTED + m * TOPK);
    sz[B_TOPK_IDS] = sz[B_TOPK_W] = 4ull * m * TOPK;
    sz[B_TASKS] = 208ull * max_tasks + 256;   /* + n_tasks word */
    sz[B_SH_GU] = 4ull * m * 2 * SH_N;
    sz[B_SH_ACT] = 1ull * m * SH_KP + m * (SH_KP / 32);
    sz[B_SH_OUT] = sz[B_MOE_OUT] = 4ull * m * DIM;
    sz[B_MOE_ACT] = 16ull * (max_tasks + dsv41_shared_tasks(m)) * (SH_KP + SH_KP / 32);   /* per task slot, + shared (PL_FUSE_SHARED) */
    sz[B_INBOX0] = sz[B_INBOX1] = sz[B_INBOX2] = 4ull * 2 * m * DIM;   /* 4 source slots, bf16 rows */
    sz[B_LOGIT_TOP] = 8ull * m;
    sz[B_TOP_IDS] = 4ull * m;
    sz[B_ENG_PART] = 0;
    sz[B_ENG_X] = 1ull * m * 6144 + m * (6144 / 32);
    sz[B_ENG_KV] = 2ull * m * 25600;  /* require bf16 output, kslices=1 */
    sz[B_TAP_X] = 1ull * m * 15360 + m * (15360 / 32);
    unsigned b=m/5<DSV41_DRAFT_MAX?m/5:DSV41_DRAFT_MAX;
    sz[B_DKEEP]=4ull*b;
    sz[B_DNEXT]=24ull*b;
    sz[B_DDEST]=4ull*m;
    sz[B_DPOS]=20ull*b;
    sz[B_DMAP]=4ull*(2*(5*b+1)+5*b*(128+5));
    sz[B_DPROJ]=4ull*m*DIM;
    sz[B_DX]=1ull*m*(DIM+DIM/32);
    sz[B_DKV]=4ull*m*3*HDIM;
    sz[B_DNOISE]=1ull*m*(HDIM+HDIM/32);
    sz[B_DLOGITS]=4ull*5*b*32320;
    sz[B_DTBOX]=2ull*4*96*8; /* initialize once at rank setup, not per step */
    if (m > PL_MAX_M)        /* top_exchange_big: own [2][4][PL_MAX_M_BIG] u64 region after the [2][4][96] one */
        sz[B_DTBOX]+=2ull*4*PL_MAX_M_BIG*8;
    if (DSV41_DRAFT_MAX > 16)   /* phase 2 exchange: 768 small + 8192 big target + 5 draft columns x [2][4][192] */
        sz[B_DTBOX]=8ull*16640;
    sz[B_DERR]=4;
    sz[B_DCONF]=4ull*5*b;
    /* index scores are sized by the index planner per step (context dependent); KV pools and the
     * RoPE table live outside the step arena */
    uint64_t off = 0;
    for (int i = 0; i < B_COUNT; ++i) {
        a->off[i] = sz[i] ? off : 0;
        a->size[i] = sz[i];
        off += al(sz[i]);
    }
    a->total = off;
    return 0;
}

/* ---------------------------------------------------------------- plan */
typedef struct {
    Dsv41Plan *p;
    uint32_t M;
    int err;
    uint16_t layer;
    uint16_t sub;     /* sublayer the next seam feeds: 0 attention, 1 FFN */
} Ctx;

static Dsv41Launch *emit(Ctx *c, int k, uint32_t wgs, const uint8_t *rd, int nr, const uint8_t *wr, int nw) {
    if (c->err) return 0;
    if (c->p->n >= PL_MAX_LAUNCH || nr > PL_MAX_RW || nw > PL_MAX_RW) { c->err = -2; return 0; }
    Dsv41Launch *l = &c->p->l[c->p->n++];
    l->round = 0;
    l->kernel = (uint16_t)k;
    l->layer = c->layer;
    l->lamport_slot = 0xFFFF;
    l->acc = 0;
    l->zrd = 0;
    l->epi_zero = 0;
    l->n_rd = (uint16_t)nr;
    l->n_wr = (uint16_t)nw;
    for (int i = 0; i < PL_MAX_RW; ++i) {
        l->rd[i] = i < nr ? rd[i] : 0;
        l->wr[i] = i < nw ? wr[i] : 0;
    }
    l->wt = W_NONE;
    l->epi = 0;
    l->g_flags = 0; l->wt2 = 0;
    /* every TG 1 seam-family launch (seam, Engram post / mix) runs the cluster blob: 10 chunks per cluster */
    l->cluster = (uint16_t)(g_seam_cluster && dsv41_kernel_has_tg1(k) && seam_tg(c->M) == 1 ? 10 : 0);
    l->wl = c->layer;
    l->g_n = l->g_kp = 0;
    l->g_g = l->g_ks = 0;
    l->grid_wgs = wgs;
    l->block = dsv41_kernels[k].block;
    l->lds = dsv41_kernels[k].lds;
    l->M = c->M;
    return l;
}
#define RD(...) (const uint8_t[]){__VA_ARGS__}, (int)sizeof((const uint8_t[]){__VA_ARGS__})
#define WR(...) (const uint8_t[]){__VA_ARGS__}, (int)sizeof((const uint8_t[]){__VA_ARGS__})

static uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

/* PL_FUSE_ZERO: the consumer zeroes accumulator inputs after reading them */
static void consume_zero(Ctx *c, Dsv41Launch *l) {
    if (!l || !(c->p->flags & PL_FUSE_ZERO)) return;
    for (int r = 0; r < l->n_rd; ++r)
        if (c->p->zero_at_init[l->rd[r]]) l->zrd |= (uint16_t)(1u << r);
}

static void zero(Ctx *c, int buf, uint32_t bytes) { emit(c, K_ZERO, cdiv(bytes, 4096), 0, 0, WR((uint8_t)buf)); }

/* MXFP8 GEMM: picks the M tile and K slices (>= 4 K steps per slice, <= 512 workgroups). With
 * kslices > 1 the f32 output accumulates and must be zero first (a zero launch is emitted). */
static Dsv41Launch *gemm_ks(Ctx *c, int wt, uint32_t G, uint32_t N, uint32_t Kp, int x, int y, uint32_t max_ks) {
    const uint32_t M = c->M;
    /* 8-wave in-LDS split-K. The 16x32 weights (WO_A, WO_B, WQ_B) only on the fused-epilogue path
     * (PL_FUSE_EPI: gemm_epi / push_epi give them their epilogue); the 16x16 ones (WQKV_A, W_COMP) are plain. */
    const int k8b = k8_bit(wt) & g_gemm_k8 & ((c->p->flags & PL_FUSE_EPI) ? 31 : (8 | 16));
    if (M <= 16 && k8b && (N % 32u) == 0u) {
        const int k16 = (k8_bit(wt) & (8 | 16)) != 0;
        Dsv41Launch *l = emit(c, k16 ? K_GEMM_K16 : K_GEMM_K8, G * N / (k16 ? 16u : 32u), RD((uint8_t)x), WR((uint8_t)y));
        if (!l) return 0;
        l->wt = (uint8_t)wt;
        l->g_g = (uint16_t)G; l->g_n = N; l->g_kp = Kp; l->g_ks = 1;
        return l;
    }
    const int k = M <= 16 ? K_GEMM_M1 : M <= 32 ? K_GEMM_M2 : M <= 64 ? K_GEMM_M4 : K_GEMM_M6;
    const uint32_t nb = G * N / 32, steps = Kp / 128, sl = dsv41_slabs(M);   /* big steps: row slabs */
    uint32_t ks = 1;
    while (ks * 2 <= max_ks && steps / (ks * 2) >= 4 && nb * sl * ks * 2 <= 512) ks *= 2;
    if (ks > 1 && !(c->p->flags & PL_FUSE_ZERO)) zero(c, y, 4u * M * N * G);
    const int big2d = g_gemm_big2d && M > PL_MAX_M;
    if (big2d && (N % 128u) != 0u) { c->err = -4; return 0; }
    const uint32_t wgs = big2d ? (G * (N / 128u)) * ks * cdiv(M, 64u) : nb * ks * sl;
    Dsv41Launch *l = emit(c, k, wgs, RD((uint8_t)x), WR((uint8_t)y));
    if (!l) return 0;
    if (big2d) { l->block = PL_GEMM_BIG2D_BLOCK; l->lds = PL_GEMM_BIG2D_LDS; }
    if (ks > 1) l->acc = 1;
    l->wt = (uint8_t)wt;
    l->g_g = (uint16_t)G; l->g_n = N; l->g_kp = Kp; l->g_ks = (uint16_t)ks;
    return l;
}
static Dsv41Launch *gemm(Ctx *c, int wt, uint32_t G, uint32_t N, uint32_t Kp, int x, int y) {
    return gemm_ks(c, wt, G, N, Kp, x, y, 1u << 30);
}

static Dsv41Launch *gemm_m32(Ctx *c, int wt, uint32_t G, uint32_t N, uint32_t Kp, int x, int y) {
    const uint32_t M = c->M;
    if ((N % 64u) != 0u) { c->err = -4; return 0; }
    const uint32_t wgs = (G * (N / 64u)) * cdiv(M, 32u);
    Dsv41Launch *l = emit(c, K_GEMM_M32, wgs, RD((uint8_t)x), WR((uint8_t)y));
    if (!l) return 0;
    l->wt = (uint8_t)wt;
    l->g_g = (uint16_t)G; l->g_n = N; l->g_kp = Kp; l->g_ks = 1;
    return l;
}

static Dsv41Launch *gemm_k4(Ctx *c, int wt, uint32_t G, uint32_t N, uint32_t Kp, int x, int y) {
    const uint32_t M = c->M;
    if ((N % 32u) != 0u) { c->err = -4; return 0; }
    const uint32_t wgs = (G * (N / 32u)) * cdiv(M, 32u);
    Dsv41Launch *l = emit(c, K_GEMM_K4, wgs, RD((uint8_t)x), WR((uint8_t)y));
    if (!l) return 0;
    l->wt = (uint8_t)wt;
    l->g_g = (uint16_t)G; l->g_n = N; l->g_kp = Kp; l->g_ks = 1;
    return l;
}

/* GEMM + fused epilogue (PL_FUSE_EPI): the epilogue reads the f32 block it accumulated, writes `out`
 * and zeroes the block again (zero_after), so y ends ZEROED for the next use. */
static Dsv41Launch *gemm_epi(Ctx *c, int wt, int mode, uint32_t G, uint32_t N, uint32_t Kp, int x, int y, int out) {
    const int k4_bit = wt == W_WO_A ? 1 : 0;
    const int m32_bit = wt == W_WQ_B ? 1 : wt == W_WO_A ? 2 : 0;
    Dsv41Launch *l = ((g_gemm_k4 & k4_bit) && c->M > 64 && c->M <= PL_MAX_M && (N % 32u) == 0u)
        ? gemm_k4(c, wt, G, N, Kp, x, y)
        : ((g_gemm_m32 & m32_bit) && c->M > 64 && c->M <= PL_MAX_M && (N % 64u) == 0u)
        ? gemm_m32(c, wt, G, N, Kp, x, y)
        : (g_gemm_m16_inreg && c->M <= 16)
        ? gemm_ks(c, wt, G, N, Kp, x, y, 1)
        : gemm(c, wt, G, N, Kp, x, y);
    if (!l || l->n_wr >= PL_MAX_RW || l->n_rd + 1 > PL_MAX_RW) { c->err = -3; return 0; }
    l->wr[l->n_wr++] = (uint8_t)out;
    l->rd[l->n_rd++] = B_COUNTERS;
    l->epi_zero = 1;
    l->epi = (uint8_t)mode;
    return l;
}

/* TP all-reduce: push this rank's partial(s) into slot `slot` of every inbox. */
static int push(Ctx *c, int a, int b) {
    const int slot = (int)(c->p->n_allreduce++ % PL_LAMPORT_SLOTS);
    const uint8_t ib = (uint8_t)(B_INBOX0 + slot);
    Dsv41Launch *l = b ? emit(c, K_AR_PUSH, cdiv(c->M * (DIM / 2), 256), RD((uint8_t)a, (uint8_t)b), WR(ib))
                       : emit(c, K_AR_PUSH, cdiv(c->M * (DIM / 2), 256), RD((uint8_t)a), WR(ib));
    if (l) l->lamport_slot = (uint16_t)slot;
    consume_zero(c, l);
    return slot;
}

/* PL_FUSE_EPI: the wo_b GEMM pushes its block itself (EPI_PUSH, zero_after). */
static int push_epi(Ctx *c) {
    if (c->err || !c->p->n) return 0;
    Dsv41Launch *l = &c->p->l[c->p->n - 1];
    const int slot = (int)(c->p->n_allreduce++ % PL_LAMPORT_SLOTS);
    if (l->n_wr >= PL_MAX_RW || l->n_rd >= PL_MAX_RW) { c->err = -3; return 0; }
    l->wr[l->n_wr++] = (uint8_t)(B_INBOX0 + slot);
    l->rd[l->n_rd++] = B_COUNTERS;
    l->lamport_slot = (uint16_t)slot;
    l->epi_zero = 1;
    l->epi = 1;   /* EPI_PUSH */
    return slot;
}

typedef struct { int S, coef; } Stream;

/* Seam: reads the all-reduced sublayer output (inbox), the stream and its coefficients; writes the
 * next stream, coefficients and the normalized + quantized sublayer input. first: no stream yet. */
static void seam(Ctx *c, Stream *st, int slot, int first, int final_) {
    const uint8_t ib = (uint8_t)(B_INBOX0 + slot);
    const uint8_t Sn = (uint8_t)(st->S == B_S0 ? B_S1 : B_S0), Cn = (uint8_t)(st->coef == B_COEF0 ? B_COEF1 : B_COEF0);
    const uint32_t wgs = dsv41_seam_groups(c->M) * 10;
    Dsv41Launch *l;
    if (first)
        l = emit(c, K_HC_SEAM, wgs, RD(ib, B_COUNTERS), WR(Sn, Cn, B_XB, B_XN, B_XQ, B_HC_PART, B_LAMPORT_ERR));
    else if (final_)
        l = emit(c, K_HC_SEAM, wgs, RD(ib, (uint8_t)st->S, (uint8_t)st->coef, B_COUNTERS), WR(Sn, B_XB, B_XN, B_XQ, B_HC_PART, B_LAMPORT_ERR));
    else
        l = emit(c, K_HC_SEAM, wgs, RD(ib, (uint8_t)st->S, (uint8_t)st->coef, B_COUNTERS), WR(Sn, Cn, B_XB, B_XN, B_XQ, B_HC_PART, B_LAMPORT_ERR));
    if (l) {
        l->lamport_slot = (uint16_t)slot;
        l->wt = (uint8_t)(final_ ? W_FINAL : c->sub == 0 ? W_HC_ATTN : W_HC_FFN);
    }
    st->S = Sn;
    if (!final_) st->coef = Cn;
}

/* Engram layers 1, 14: hc_post, then Engram on the stream, then mixes + pre + norm (seam split).
 * Engram: shared host table -> MXFP8 -> wkv GEMM -> gate. */
static int push(Ctx *c, int a, int b);
static Dsv41Launch *gemm(Ctx *c, int wt, uint32_t G, uint32_t N, uint32_t Kp, int x, int y);
static void seam_engram(Ctx *c, Stream *st, int slot) {
    const uint8_t ib = (uint8_t)(B_INBOX0 + slot);
    const uint8_t Sa = (uint8_t)(st->S == B_S0 ? B_S1 : B_S0), Sb = (uint8_t)st->S;
    const uint8_t Cn = (uint8_t)(st->coef == B_COEF0 ? B_COEF1 : B_COEF0);
    Dsv41Launch *l = emit(c, K_HC_POST, dsv41_seam_groups(c->M) * 10, RD(ib, Sb, (uint8_t)st->coef, B_COUNTERS),
                          WR(Sa, B_HC_PART, B_LAMPORT_ERR));
    if (l) l->lamport_slot = (uint16_t)slot;
    emit(c, K_ENGRAM_GATHER, c->M*24, RD(B_ENG_IDS), WR(B_ENG_X));
    gemm(c, W_ENG_WKV, 1, 25600, 6144, B_ENG_X, B_ENG_KV);
    emit(c, K_ENGRAM_GATE, c->M*4, RD(B_ENG_KV, Sa), WR(Sb));
    l = emit(c, K_HC_MIX, dsv41_seam_groups(c->M) * 10, RD(Sb, (uint8_t)st->coef, B_COUNTERS), WR(Cn, B_XB, B_XN, B_XQ, B_HC_PART, B_LAMPORT_ERR));
    if (l) l->wt = W_HC_ATTN;
    st->S = Sb;
    st->coef = Cn;
}

static void attention(Ctx *c, int L) {
    const uint32_t M = c->M;
    int draft=L>=40;
    uint8_t pos=draft?B_DPOS:B_POS, swa=draft?B_DNOISE:B_SWA_KV, ids=draft?B_DDIRECT:B_SWA_PIDS;
    if ((g_gemm_k4 & 2) && M > 64 && M <= PL_MAX_M)
        gemm_k4(c, W_WQKV_A, 1, QKV_A, DIM, B_XQ, B_QKV_A);
    else
        gemm(c, W_WQKV_A, 1, QKV_A, DIM, B_XQ, B_QKV_A);
    if (dsv41_layer_owner(L)) {
        /* compressor wkv (+ wgate on ratio-2 owners) on the MXFP8 GEMM, planar [G][max_m][512] f32 for
         * CSA2 (v_in, g_in). One K slice: CSA2 cannot zero its input. */
        Dsv41Launch *cp = ((g_gemm_k4 & 4) && M > 64 && M <= PL_MAX_M)
            ? gemm_k4(c, W_COMP, dsv41_layer_ratio(L) == 2 ? 2 : 1, HDIM, DIM, B_XQ, B_COMP_VG)
            : gemm_ks(c, W_COMP, dsv41_layer_ratio(L) == 2 ? 2 : 1, HDIM, DIM, B_XQ, B_COMP_VG, 1);
        if (cp) cp->g_flags = PL_G_PLANAR | PL_G_SHARED_X;
        Dsv41Launch *cs = emit(c, K_CSA2, M, RD(B_COMP_VG, B_CSA2_PREV, B_ROT, B_COMP_ROWS), WR(B_LATENT, B_COMP_KV, B_CSA2_PREV));
        if (cs) cs->wt = W_COMP;                 /* grid n_emit + n_tails: set by the builder per step */
        emit(c, K_INDEX_KEY, 0, RD(B_LATENT, B_ROT, pos), WR(B_INDEX_K));   /* ceil(n_emit/8) records */
    }
    Dsv41Launch *dq = emit(c, K_DUAL_QKV, 2 * M, RD(B_QKV_A, pos, B_ROT, ids), WR(B_QR_X, swa));
    if (dq) dq->wt = W_QKV_NORMS;
    consume_zero(c, dq);
    if (c->p->flags & PL_FUSE_EPI) {
        Dsv41Launch *l = gemm_epi(c, W_WQ_B, 3, 1, QB_N, QLORA, B_QR_X, B_Q_B, B_Q8);   /* EPI_QROPE */
        if (l && l->n_rd + 2 <= PL_MAX_RW) { l->rd[l->n_rd++] = pos; l->rd[l->n_rd++] = B_ROT; }
    } else {
        gemm(c, W_WQ_B, 1, QB_N, QLORA, B_QR_X, B_Q_B);
        consume_zero(c, emit(c, K_Q_ROPE, M * NHEAD, RD(B_Q_B, pos, B_ROT), WR(B_Q8)));
    }
    if (dsv41_layer_indexes(L)) {
        /* grids depend on context length: filled from the index planner at step time (0 here) */
        emit(c, K_INDEX_IQW, 0, RD(B_QR_X, B_XN, pos, B_ROT), WR(B_IDX_Q, B_IDX_W));
        emit(c, K_INDEX_H32, 0, RD(B_IDX_Q, B_IDX_W, B_INDEX_K, pos), WR(B_IDX_SCORE));
        emit(c, K_SELECT, 0, RD(B_IDX_SCORE), WR(B_TOPK));   /* 0..3 levels by length: index planner */
    }
    const int fused = g_attn_inv_min_m && M >= g_attn_inv_min_m;
    Dsv41Launch *at = fused
        ? (draft
           ? emit(c, K_ATTN_INV, M, RD(B_Q8,B_DMAIN,B_DNOISE,B_DMAP,pos,B_ROT), WR(B_WO_A_X))
           : dsv41_layer_ratio(L)
           ? emit(c, K_ATTN_INV, M, RD(B_Q8,swa,B_COMP_KV,B_TOPK,B_ATTN_IDX,pos,B_ROT), WR(B_WO_A_X))
           : emit(c, K_ATTN_INV, M, RD(B_Q8,swa,B_ATTN_IDX,pos,B_ROT), WR(B_WO_A_X)))
        : draft
        ? emit(c,K_ATTN,M,RD(B_Q8,B_DMAIN,B_DNOISE,B_DMAP),WR(B_ATTN_OUT))
        : dsv41_layer_ratio(L)
        ? emit(c, K_ATTN, M, RD(B_Q8, swa, B_COMP_KV, B_TOPK, B_ATTN_IDX, pos), WR(B_ATTN_OUT))
        : emit(c, K_ATTN, M, RD(B_Q8, swa, B_ATTN_IDX, pos), WR(B_ATTN_OUT));
    if (at) at->wt = W_SINK;
    if (!fused) emit(c, K_INV_ROPE, M * NHEAD, RD(B_ATTN_OUT, pos, B_ROT), WR(B_WO_A_X));
    if (c->p->flags & PL_FUSE_EPI) {
        gemm_epi(c, W_WO_A, 2, WOA_G, WOA_N, WOA_K, B_WO_A_X, B_WO_A_OUT, B_WO_B_X);   /* EPI_MXFP8 */
    } else {
        gemm(c, W_WO_A, WOA_G, WOA_N, WOA_K, B_WO_A_X, B_WO_A_OUT);
        consume_zero(c, emit(c, K_TO_MXFP8, M * 16, RD(B_WO_A_OUT), WR(B_WO_B_X)));
    }
    if ((c->p->flags & PL_FUSE_EPI) && (g_gemm_k4 & 8) && M > 64 && M <= PL_MAX_M) {
        gemm_k4(c, W_WO_B, 1, DIM, WOB_K, B_WO_B_X, B_PARTIAL);                    /* push: in dsv41_plan_step */
    } else if ((c->p->flags & PL_FUSE_EPI) && (g_gemm_m32 & 4) && M > 64 && M <= PL_MAX_M) {
        gemm_m32(c, W_WO_B, 1, DIM, WOB_K, B_WO_B_X, B_PARTIAL);                  /* push: in dsv41_plan_step */
    } else if ((c->p->flags & PL_FUSE_EPI) && g_gemm_m16_inreg && M <= 16) {
        gemm_ks(c, W_WO_B, 1, DIM, WOB_K, B_WO_B_X, B_PARTIAL, 1);                /* ks=1 in-reg push */
    } else {
        gemm(c, W_WO_B, 1, DIM, WOB_K, B_WO_B_X, B_PARTIAL);                      /* push: in dsv41_plan_step */
    }
}

/* returns the Lamport slot when the DN pushes itself (PL_FUSE_MOE), else -1 */
static int moe(Ctx *c) {
    const uint32_t M = c->M, E = c->layer>=40?128:E_ROUTED;
    const uint32_t max_tasks=c->layer>=40?draft_tasks(M):dsv41_moe_tasks_bound(M);
    const int big_rt_v3 = g_router_v3 && M > PL_MAX_M;
    const int big_rt_v2 = !big_rt_v3 && g_router_big_v2 && M > PL_MAX_M;
    const uint32_t rt_wgs = (big_rt_v3 || big_rt_v2) ? cdiv(M, 32u) * (E / 32u) : (E / 32u) * 8u * dsv41_slabs(M);
    Dsv41Launch *rt = emit(c, M <= 16 ? K_ROUTER_M16 : K_ROUTER, rt_wgs, RD(B_XN, B_COUNTERS),
                           WR(B_ROUTER_PART, B_TOPK_IDS, B_TOPK_W, B_TASKS));
    if (rt) {
        rt->wt = W_ROUTER;
        if (big_rt_v3) rt->lds = PL_ROUTER_V3_LDS;
        else if (big_rt_v2) rt->lds = PL_ROUTER_BIG_V2_LDS;
    }
    if (c->p->flags & PL_FUSE_SHARED) {
        /* shared expert = tasks n_tasks..n_tasks+ceil(M/16)-1 of the routed GU/DN */
        const uint32_t t = max_tasks + dsv41_shared_tasks(M);
        Dsv41Launch *g = emit(c, K_MOE_GU_SH, t * 18, RD(B_XQ, B_TASKS), WR(B_MOE_ACT));
        if (g) { g->wt = W_MOE_GU; g->wt2 = W_SH8_GU; }
        if (!(c->p->flags & PL_FUSE_ZERO)) zero(c, B_MOE_OUT, 4u * M * DIM);
        if (M > 16) {
            /* M > 16: Mode 2 atomic f32 + K_AR_PUSH avoids Mode 3 serial 1-row push (~30 us vs 289 us at M=96) */
            Dsv41Launch *l = emit(c, K_MOE_DN_SH, t * 80, RD(B_MOE_ACT, B_TASKS), WR(B_MOE_OUT));
            if (!l) return -1;
            l->acc = 1; l->wt = W_MOE_DN; l->wt2 = W_SH8_DN;
            return push(c, B_MOE_OUT, 0);
        }
        const int slot = (int)(c->p->n_allreduce++ % PL_LAMPORT_SLOTS);
        Dsv41Launch *l = emit(c, K_MOE_DN_SH, t * 80, RD(B_MOE_ACT, B_TASKS, B_COUNTERS),
                              WR(B_MOE_OUT, (uint8_t)(B_INBOX0 + slot), B_LAMPORT_ERR));
        if (!l) return -1;
        l->acc = 1; l->wt = W_MOE_DN; l->wt2 = W_SH8_DN;
        l->lamport_slot = (uint16_t)slot;
        l->epi = 3; l->epi_zero = 1;
        return slot;
    }
    gemm(c, W_SH_GU, 1, 2 * SH_N, DIM, B_XQ, B_SH_GU);
    consume_zero(c, emit(c, K_SWIGLU, M, RD(B_SH_GU), WR(B_SH_ACT)));
    gemm(c, W_SH_DN, 1, DIM, SH_KP, B_SH_ACT, B_SH_OUT);
    const int big_gu = g_gu_big && M > PL_MAX_M;
    Dsv41Launch *gu = emit(c, K_MOE_GU, max_tasks * (big_gu ? 3u : 18u), RD(B_XQ, B_TASKS), WR(B_MOE_ACT));   /* max grid, early exit */
    if (gu) {
        gu->wt = W_MOE_GU;
        if (big_gu) { gu->block = PL_GU_BIG_BLOCK; gu->lds = PL_GU_BIG_LDS; }
    }
    if (!(c->p->flags & PL_FUSE_ZERO)) zero(c, B_MOE_OUT, 4u * M * DIM);
    if ((c->p->flags & PL_FUSE_MOE) && M <= 16) {
        /* mode 3: the last arriving task of each 64-column tile pushes moe_out + shared_out, then zeroes both */
        const int slot = (int)(c->p->n_allreduce++ % PL_LAMPORT_SLOTS);
        Dsv41Launch *l = emit(c, K_MOE_DN, max_tasks * 80, RD(B_MOE_ACT, B_TASKS, B_SH_OUT, B_COUNTERS),
                              WR(B_MOE_OUT, (uint8_t)(B_INBOX0 + slot), B_LAMPORT_ERR));
        if (!l) return -1;
        l->acc = 1; l->wt = W_MOE_DN;
        l->lamport_slot = (uint16_t)slot;
        l->epi = 3;                 /* DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH */
        l->epi_zero = 1;            /* moe_out zero again after the push */
        l->zrd = 1u << 2;           /* shared_out (add2) zeroed after the read */
        return slot;
    }
    const int big_dn = g_dn_big && M > PL_MAX_M;
    Dsv41Launch *l = emit(c, K_MOE_DN, max_tasks * (big_dn ? 10u : 80u), RD(B_MOE_ACT, B_TASKS), WR(B_MOE_OUT));
    if (l) {
        l->acc = 1; l->wt = W_MOE_DN;                                        /* DN mode 2: f32 atomics */
        if (big_dn) { l->block = PL_DN_BIG_BLOCK; l->lds = PL_DN_BIG_LDS; }
    }
    return -1;
}

int dsv41_plan_step(Dsv41Plan *p, uint32_t M, uint32_t flags) {
    /* big steps: no logits (mid-prefill), or logits on every row (plain decode: K_HEAD + exchange _big);
     * the seed head indexes rows in 8 bits and serves <= 16 run ends */
    if (!M || M > PL_MAX_M_BIG || (M > PL_MAX_M && (flags & PL_SEED_HEAD) && !(flags & PL_MID_PREFILL))) return -1;
    if ((flags & PL_FUSE_SHARED) && !(flags & PL_FUSE_MOE)) return -1;   /* the shared tasks ride the mode-3 push */
    Ctx c = {p, M, 0, PL_LAYERS, 0};
    p->n = 0;
    p->n_allreduce = 0;
    p->flags = flags;
    for (int i = 0; i < B_COUNT; ++i) p->zero_at_init[i] = 0;
    p->zero_at_init[B_LOGIT_TOP] = 1;    /* the greedy head accumulates; the exchange clears it */
    if (flags & PL_FUSE_ZERO) {          /* decided up front: a consumer must know before the producer runs */
        static const uint8_t acc_bufs[] = {B_QKV_A, B_Q_B, B_WO_A_OUT, B_PARTIAL, B_SH_GU, B_SH_OUT, B_MOE_OUT};
        for (unsigned i = 0; i < sizeof acc_bufs; ++i) p->zero_at_init[acc_bufs[i]] = 1;
    }
    Stream st = {B_S0, B_COEF0};
    /* prologue: embedding (vocab shard) -> all-reduce -> first seam (identity pre, stream = 4 copies) */
    emit(&c, K_EMBED, M, RD(B_TOKENS), WR(B_PARTIAL));
    int slot = push(&c, B_PARTIAL, 0);
    for (int L = 0; L < PL_LAYERS && !c.err; ++L) {
        c.layer = (uint16_t)L;
        c.sub = 0;
        if (L == 0) seam(&c, &st, slot, 1, 0);
        else if (dsv41_layer_engram(L)) seam_engram(&c, &st, slot);
        else seam(&c, &st, slot, 0, 0);
        if (L >= 37) emit(&c, K_TAP, 10 * M, RD((uint8_t)st.S), WR(B_TAP_X));   /* DSpark tap on layer entry */
        attention(&c, L);
        if (flags & PL_FUSE_EPI) slot = push_epi(&c);    /* EPI_PUSH on the wo_b GEMM just emitted */
        else slot = push(&c, B_PARTIAL, 0);
        c.sub = 1;
        seam(&c, &st, slot, 0, 0);
        const int ms = moe(&c);
        slot = ms >= 0 ? ms : push(&c, B_MOE_OUT, B_SH_OUT);
    }
    c.layer = PL_LAYERS;
    seam(&c, &st, slot, 0, 1);                 /* final: hc_post, hc_pre, norm */
    /* greedy head: normalized bf16 XN in, atomic max of a u64
     * (score, id) key per row into LOGIT_TOP, which must start at zero */
    const int sh = (flags & PL_SEED_HEAD) && M > 16;   /* <= 16 run ends instead of M rows */
    Dsv41Launch *h = emit(&c, sh ? K_SEED_HEAD : M <= 16 ? K_HEAD16 : K_HEAD, sh ? 2020u : 2020u * cdiv(M, M <= 16 ? 16 : 48),
                          RD(B_XN), WR(B_LOGIT_TOP));
    if (h) h->acc = 1;
    h = emit(&c, K_TOP_EXCHANGE, 1, RD(B_LOGIT_TOP), WR(B_TOP_IDS,B_DTBOX,B_DERR));       /* clears LOGIT_TOP */
    if (h) { h->zrd = 1; h->epi = (uint8_t)sh; }      /* epi 1: rows = the T run ends (compact) */
    return c.err;
}

/* ---------------------------------------------------------------- checks */
static int is_input(int b) { return b >= B_TOKENS && b <= B_COUNTERS; }
static int is_pool(int b) { return b >= B_SWA_KV && b <= B_CSA2_PREV; }
static int is_inbox(int b) { return b >= B_INBOX0 && b <= B_INBOX2; }
static int is_external(int b) { return b==B_IDX_MERGE0 || b==B_IDX_MERGE1 || b==B_IDX_CAND || b==B_ENG_IDS || b==B_DRUN || b==B_DROPE || b==B_DMAIN || b==B_DDIRECT || is_pool(b) || is_input(b) || b == B_ROT || b == B_IDX_SCORE || b == B_ATTN_IDX; }
static int is_pusher(const Dsv41Launch *l) {
    return l->kernel == K_AR_PUSH || ((l->kernel == K_MOE_DN || l->kernel == K_MOE_DN_SH) && l->lamport_slot != 0xFFFF) ||
           (l->lamport_slot != 0xFFFF && ((l->kernel >= K_GEMM_M1 && l->kernel <= K_GEMM_M6) || l->kernel == K_GEMM_M32 || l->kernel == K_GEMM_K4 ||
                                         l->kernel == K_GEMM_K8 || l->kernel == K_GEMM_K16));
}
static int is_consumer(const Dsv41Launch *l) { return l->lamport_slot != 0xFFFF && !is_pusher(l); }   /* sized elsewhere */

int dsv41_plan_check(const Dsv41Plan *p, const Dsv41Arena *a, const char **why) {
    enum { UNSET, ZEROED, DATA };
    uint8_t st[B_COUNT];
    for (int i = 0; i < B_COUNT; ++i)
        st[i] = is_external(i) ? DATA : p->zero_at_init[i] ? ZEROED : UNSET;
    if (p->n && p->n<=PL_MAX_LAUNCH && p->l[p->n-1].kernel==K_DKV) st[B_DDEST]=DATA;
    int last_push_slot = -1;
    if (p->n > PL_MAX_LAUNCH) { *why = "launch count above PL_MAX_LAUNCH"; return 1; }
    for (uint32_t i = 0; i < p->n; ++i) {
        const Dsv41Launch *l = &p->l[i];
        if (l->kernel == K_SEED_HEAD &&
            (!(p->flags & PL_SEED_HEAD) || l->M <= 16 || l->grid_wgs != 2020 ||
             i+1 >= p->n || p->l[i+1].kernel != K_TOP_EXCHANGE || p->l[i+1].epi != 1 ||
             p->l[i+1].M != l->M || p->l[p->n-1].kernel == K_CONFIDENCE)) {
            *why = "compact head requires a seed exchange"; return (int)i + 1;
        }
        if (l->kernel == K_TOP_EXCHANGE && l->epi &&
            (l->epi != 1 || l->round || !i || p->l[i-1].kernel != K_SEED_HEAD)) {
            *why = "compact exchange requires a seed head"; return (int)i + 1;
        }
        if (l->kernel >= K_COUNT) { *why = "bad kernel id"; return (int)i + 1; }
        const Dsv41KernelInfo *k = &dsv41_kernels[l->kernel];
        if (l->M > (dsv41_launch_big(l) ? PL_MAX_M_BIG : k->max_m)) {
            *why = "M above the kernel limit"; return (int)i + 1;
        }
        if (l->M > PL_MAX_M && (p->flags & PL_SEED_HEAD) && !(p->flags & PL_MID_PREFILL)) {
            *why = "big step with the seed head"; return (int)i + 1;
        }
        if (a && l->M > a->max_m) { *why = "M above the arena capacity"; return (int)i + 1; }
        if (l->n_rd > PL_MAX_RW || l->n_wr > PL_MAX_RW) { *why = "bad buffer count"; return (int)i + 1; }
        if (l->lamport_slot != 0xFFFF && l->lamport_slot >= PL_LAMPORT_SLOTS) { *why = "bad Lamport slot"; return (int)i + 1; }
        if (l->kernel == K_AR_PUSH && l->lamport_slot >= PL_LAMPORT_SLOTS) { *why = "push without a slot"; return (int)i + 1; }
        if (l->kernel == K_MOE_GU || l->kernel == K_MOE_DN || l->kernel == K_MOE_GU_SH || l->kernel == K_MOE_DN_SH) {
            /* early-exit grids must cover every task the router can emit (+ the shared tasks), and the arena must hold them */
            const int sh = l->kernel == K_MOE_GU_SH || l->kernel == K_MOE_DN_SH;
            const uint32_t t=l->layer>=40?draft_tasks(l->M):dsv41_moe_tasks_bound(l->M);
            const uint32_t tt = t + (sh ? dsv41_shared_tasks(l->M) : 0);
            const int big_gu = l->kernel == K_MOE_GU && dsv41_launch_big(l);
            const int big_dn = l->kernel == K_MOE_DN && dsv41_launch_big(l);
            if (l->kernel == K_MOE_GU &&
                (l->block != (big_gu ? PL_GU_BIG_BLOCK : dsv41_kernels[K_MOE_GU].block) ||
                 l->lds != (big_gu ? PL_GU_BIG_LDS : dsv41_kernels[K_MOE_GU].lds))) {
                *why = "MoE GU block or LDS differs from blob"; return (int)i + 1;
            }
            if (l->kernel == K_MOE_DN &&
                (l->block != (big_dn ? PL_DN_BIG_BLOCK : dsv41_kernels[K_MOE_DN].block) ||
                 l->lds != (big_dn ? PL_DN_BIG_LDS : dsv41_kernels[K_MOE_DN].lds) ||
                 (big_dn && l->epi != 0))) {
                *why = "MoE DN block, LDS or epi differs from blob"; return (int)i + 1;
            }
            const uint32_t per_task = big_gu ? 3u : big_dn ? 10u : (l->kernel == K_MOE_GU || l->kernel == K_MOE_GU_SH ? 18u : 80u);
            if (l->grid_wgs != tt * per_task) { *why = "MoE grid does not match the task bound"; return (int)i + 1; }
            if (a && t > a->max_tasks) { *why = "MoE tasks above the arena capacity"; return (int)i + 1; }
        }
        if (l->kernel == K_GEMM_M6 && g_gemm_big2d && dsv41_launch_big(l)) {
            if ((l->g_n % 128u) != 0u) { *why = "gemm_big2d requires N % 128 == 0"; return (int)i + 1; }
            if (l->wt == W_ENG_WKV && (l->g_ks != 1 || l->epi != 0)) { *why = "gemm_big2d bf16 requires ks=1 and no epi"; return (int)i + 1; }
            if (l->block != PL_GEMM_BIG2D_BLOCK || l->lds != PL_GEMM_BIG2D_LDS) { *why = "gemm_big2d block or LDS differs from blob"; return (int)i + 1; }
            if (l->grid_wgs != (l->g_g * (l->g_n / 128u)) * l->g_ks * cdiv(l->M, 64u)) { *why = "gemm_big2d grid mismatch"; return (int)i + 1; }
        }
        if (l->kernel == K_GEMM_M1 && g_gemm_m16_inreg) {
            if (l->wt == W_ENG_WKV && (l->g_ks != 1u || l->epi != 0u)) { *why = "gemm_m16_inreg bf16 requires ks=1 and no epi"; return (int)i + 1; }
            if (l->epi != 0u && l->g_ks != 1u) { *why = "gemm_m16_inreg fused epi requires ks=1"; return (int)i + 1; }
        }
        if (l->kernel == K_GEMM_M32) {
            const int bit = l->wt == W_WQ_B ? 1 : l->wt == W_WO_A ? 2 : l->wt == W_WO_B ? 4 : 0;
            if (!(g_gemm_m32 & bit) || l->M <= 64u || l->M > PL_MAX_M) { *why = "gemm_m32 unexpected M, weight or disabled"; return (int)i + 1; }
            if ((l->g_n % 64u) != 0u || l->g_ks != 1u || l->epi == 0u) { *why = "gemm_m32 requires N % 64 == 0, ks=1, fused epi"; return (int)i + 1; }
            if (l->block != PL_GEMM_M32_BLOCK || l->lds != PL_GEMM_M32_LDS) { *why = "gemm_m32 block or LDS differs from blob"; return (int)i + 1; }
            if (l->grid_wgs != (l->g_g * (l->g_n / 64u)) * cdiv(l->M, 32u)) { *why = "gemm_m32 grid mismatch"; return (int)i + 1; }
        }
        if (l->kernel == K_GEMM_K8 || l->kernel == K_GEMM_K16) {
            const int k16 = l->kernel == K_GEMM_K16, bit = k8_bit(l->wt);
            if (!(g_gemm_k8 & bit) || l->M > 16u || k16 != ((bit & (8 | 16)) != 0)) { *why = "gemm_k8 unexpected M, weight or disabled"; return (int)i + 1; }
            if ((l->g_n % 32u) != 0u || l->g_ks != 1u) { *why = "gemm_k8 requires N % 32 == 0 and ks=1"; return (int)i + 1; }
            if (k16 && l->epi != 0u && l->epi != 1u) { *why = "gemm_k16 allows only EPI_NONE / EPI_PUSH"; return (int)i + 1; }
            if (!k16 && l->epi == 0u) { *why = "gemm_k8 (16x32) is selected only for fused-epilogue weights"; return (int)i + 1; }
            if (l->block != PL_GEMM_K8_BLOCK || l->lds != (k16 ? PL_GEMM_K16_LDS : PL_GEMM_K8_LDS)) { *why = "gemm_k8 block or LDS differs from blob"; return (int)i + 1; }
            if (l->grid_wgs != l->g_g * l->g_n / (k16 ? 16u : 32u)) { *why = "gemm_k8 grid mismatch"; return (int)i + 1; }
        }
        if (l->kernel == K_GEMM_K4) {
            const int bit = l->wt == W_WO_A ? 1 : l->wt == W_WQKV_A ? 2 : l->wt == W_COMP ? 4 : l->wt == W_WO_B ? 8 : 0;
            if (!(g_gemm_k4 & bit) || l->M <= 64u || l->M > PL_MAX_M) { *why = "gemm_k4 unexpected M, weight or disabled"; return (int)i + 1; }
            if ((l->g_n % 32u) != 0u || l->g_ks != 1u) { *why = "gemm_k4 requires N % 32 == 0 and ks=1"; return (int)i + 1; }
            if ((l->wt == W_WO_A || l->wt == W_WO_B) && l->epi == 0u) { *why = "gemm_k4 WO_A/WO_B requires fused epi"; return (int)i + 1; }
            if ((l->wt == W_WQKV_A || l->wt == W_COMP) && l->epi != 0u) { *why = "gemm_k4 WQKV_A/W_COMP requires epi=0"; return (int)i + 1; }
            if (l->block != PL_GEMM_K4_BLOCK || l->lds != PL_GEMM_K4_LDS) { *why = "gemm_k4 block or LDS differs from blob"; return (int)i + 1; }
            if (l->grid_wgs != (l->g_g * (l->g_n / 32u)) * cdiv(l->M, 32u)) { *why = "gemm_k4 grid mismatch"; return (int)i + 1; }
        }
        if (l->kernel == K_ROUTER && (g_router_v3 || g_router_big_v2) && dsv41_launch_big(l)) {
            const uint32_t E = l->layer >= 40 ? 128u : E_ROUTED;
            const uint32_t want_lds = g_router_v3 ? PL_ROUTER_V3_LDS : PL_ROUTER_BIG_V2_LDS;
            if (l->block != 256u || l->lds != want_lds || l->grid_wgs != cdiv(l->M, 32u) * (E / 32u)) {
                *why = "router_big v2/v3 block, LDS or grid differs from blob"; return (int)i + 1;
            }
        }
        if (l->lds > 320u * 1024u) { *why = "LDS above 320 KB"; return (int)i + 1; }
        for (int r = 0; r < l->n_rd; ++r) {
            const int b = l->rd[r];
            if (b <= B_NONE || b >= B_COUNT) { *why = "bad buffer id"; return (int)i + 1; }
            if (st[b] != DATA) { *why = "read before write"; return (int)i + 1; }
            if (!is_external(b) && a && !a->size[b]) { *why = "buffer not in arena"; return (int)i + 1; }
            for (int w = 0; w < l->n_wr; ++w)
                if (l->wr[w] == b && !is_pool(b) && !is_inbox(b)) { *why = "read and write of one buffer"; return (int)i + 1; }
        }
        for (int w = 0; w < l->n_wr; ++w) {
            const int b = l->wr[w];
            if (b <= B_NONE || b >= B_COUNT || is_input(b)) { *why = "bad write target"; return (int)i + 1; }
            if (!is_external(b) && a && !a->size[b]) { *why = "buffer not in arena"; return (int)i + 1; }
            if (w == 0 && l->acc && st[b] != ZEROED) { *why = "accumulate into a buffer that is not zero"; return (int)i + 1; }
        }
        if (is_pusher(l)) {
            if (l->lamport_slot == last_push_slot) { *why = "Lamport slot reused by consecutive all-reduces"; return (int)i + 1; }
            if (st[B_INBOX0 + l->lamport_slot] == DATA) { *why = "push into a slot not yet consumed"; return (int)i + 1; }
            last_push_slot = l->lamport_slot;
        }
        if ((l->kernel == K_HC_SEAM || l->kernel == K_HC_POST || l->kernel == K_ENGRAM_PREP) && !is_consumer(l)) {
            *why = "all-reduce consumer without a slot"; return (int)i + 1;
        }
        if (is_consumer(l) && (l->lamport_slot >= PL_LAMPORT_SLOTS || l->rd[0] != B_INBOX0 + l->lamport_slot)) {
            *why = "seam does not read its inbox slot"; return (int)i + 1;
        }
        for (int r = 0; r < l->n_rd; ++r)
            if (l->zrd & (1u << r)) st[l->rd[r]] = ZEROED;
        for (int w = 0; w < l->n_wr; ++w) {
            const int b = l->wr[w];
            st[b] = l->kernel == K_ZERO ? ZEROED : DATA;
        }
        if (l->epi_zero) st[l->wr[0]] = p->zero_at_init[l->wr[0]] || l->acc ? ZEROED : st[l->wr[0]];
        /* the seam re-arms the inbox slot it read: empty again */
        if (is_consumer(l)) st[B_INBOX0 + l->lamport_slot] = UNSET;
    }
    for (int b = 0; b < B_COUNT; ++b)
            if (p->zero_at_init[b] && st[b] != ZEROED) { *why = "accumulator not zero at step end"; return (int)p->n + 1; }
    for (int s = 0; s < PL_LAMPORT_SLOTS; ++s)
        if (st[B_INBOX0 + s] == DATA) { *why = "inbox slot pushed but never consumed"; return (int)p->n + 1; }
    return 0;
}

#include "append.inc"
