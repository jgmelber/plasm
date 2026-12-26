/* Copyright (C) 2026 Advanced Micro Devices, Inc.
 * SPDX-License-Identifier: MIT
 * ============================================================================
 * arch/gfx1250/engines/dsv41_flash/tests/test_dsv41_moe_gpu.c
 * 1-GPU Validation & Microbenchmark Harness for DeepSeek-V4.1-Flash E2-1 TP4
 * Routed MoE W4A8 Small-M Kernels:
 *   - k_dsv41_moe_gu_w4a8.bin
 *   - k_dsv41_moe_dn_w4a8_k576.bin
 *   - k_dsv41_moe_dn_w4a8_k640.bin
 *
 * Usage:
 *   test_dsv41_moe_gpu BLOBDIR CASE.bin [CASE.bin ...] [--dry | --gpu DEV] [--bench [ITERS]]
 *
 * Safety discipline:
 *   - Default mode is --dry: validates kernel descriptors (VGPR granule,
 *     user_sgpr_count, kernarg_size, lds_size, entry PC 0x100, LLVM 24 entry
 *     prefetch prologue), parses fixtures, checks ZERO 0xFF E8M0 NaN scales,
 *     builds exact Dsv41MoeTask / Dsv41MoeGuArgs / Dsv41MoeDnArgs plans via
 *     dsv41_moe_build_tasks, audits all buffer bounds & 4 KiB guard regions,
 *     and exits 0 with MOE_GPU_DRY_OK WITHOUT ever opening /dev/kfd.
 *   - --gpu <dev_idx>: opens a single GPU via Plasm's kfd_mgpu runtime,
 *     wraps every HBM buffer with 4 KiB front & back 0xA5 guard bands checked
 *     after every kernel sync, pre-fills outputs with NaN/sentinel patterns
 *     (0xFE FP8, 0xFF scales, 0x7FC00000 F32, 0x7FC0 BF16; 0x00 only for
 *     DSV41_MOE_DN_OUT_ATOMIC_F32 == 2), checks GU MID exact pad/inactive rows
 *     and values, checks DN K576 == K640 bit-identity across PICK_F32 and
 *     PICK_BF16 plus ATOMIC_F32 accuracy, checks sparse E=384 table addressing,
 *     and tears down KFD cleanly on every exit path.
 * ============================================================================ */

#define _POSIX_C_SOURCE 200809L

#include "../kernels/dsv41_moe_abi.h"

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

typedef char kfd_flags_pub_chk_t[(KFD_ALLOC_VRAM_PUBLIC == 0xB0000001u) ? 1 : -1];
typedef char kfd_flags_exe_chk_t[(KFD_ALLOC_VRAM_EXEC   == 0xF0000001u) ? 1 : -1];

extern int64_t kfd_mgpu_init(int n_gpus);
extern void   *kfd_mgpu_alloc_vram(int gpu, uint64_t size, uint32_t flags);
extern void    kfd_mgpu_enqueue(int gpu, void *desc_va, void *kernarg_va,
                                uint32_t grid_x, uint32_t block_x, uint32_t lds_bytes);
extern int64_t kfd_mgpu_sync_all(void);
extern void    kfd_mgpu_fini(void);

/* ---- Fixture Format (DSV4MOE1) ---- */
#define MOE_CASE_MAGIC             "DSV4MOE1"
#define MOE_CASE_VERSION           1U
#define MOE_CASE_FLAG_SPARSE_E     (1U << 0)
#define MOE_CASE_FLAG_ALL_DN_MODES (1U << 1)
#define MOE_CASE_FLAG_EXACT_MID    (1U << 2)
#define MOE_CASE_FLAG_PAD_K640     (1U << 3)

typedef struct MoeCaseHdr {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t M;
    uint32_t top_k;
    uint32_t H;
    uint32_t I_local;
    uint32_t E_full;
    uint32_t n_active_e;
    uint32_t n_tasks;
    uint32_t mid_k_stride;
    uint32_t mid_s_stride;
    uint32_t seed;
    float    swiglu_limit;
    uint32_t n_clamped_elems;
    char     name[32];
    uint32_t reserved[8];
} MoeCaseHdr;

typedef char moe_case_hdr_size_chk_t[(sizeof(MoeCaseHdr) == 128) ? 1 : -1];

typedef struct MoeCase {
    uint8_t       *raw_buf;
    size_t         raw_size;
    MoeCaseHdr     hdr;
    const uint32_t *active_expert_ids;
    const int32_t  *topk_ids_full;
    const int32_t  *topk_ids_compact;
    const float    *topk_weights;
    const uint8_t  *x_fp8;
    const uint8_t  *x_scale;
    const uint8_t  *w1_fp4;
    const uint8_t  *w1_scale;
    const uint8_t  *w3_fp4;
    const uint8_t  *w3_scale;
    const uint8_t  *w2_fp4_k576;
    const uint8_t  *w2_scale_k576;
    const uint8_t  *ref_mid_fp8;
    const uint8_t  *ref_mid_scale;
    const float    *ref_pick_f32;
    const uint16_t *ref_pick_bf16;
    const float    *ref_atomic_f32;
    Dsv41MoeTask   *tasks_compact;
    Dsv41MoeTask   *tasks_full;
} MoeCase;

/* ---- Kernel Blob Descriptors ---- */
typedef struct KernelBlob {
    const char *filename;
    uint32_t    want_kernarg;
    uint32_t    want_lds;
    uint32_t    want_vgprs;
    uint32_t    want_user_sgprs;
    uint32_t    block_x;
    uint8_t    *blob;
    size_t      size;
    void       *code_va;
} KernelBlob;

static KernelBlob g_kernels[3] = {
    { "k_dsv41_moe_gu_w4a8.bin",      sizeof(Dsv41MoeGuArgs), 2048U, 160U, 2U,  32U, NULL, 0, NULL },
    { "k_dsv41_moe_dn_w4a8_k576.bin", sizeof(Dsv41MoeDnArgs),    0U, 160U, 2U,  32U, NULL, 0, NULL },
    { "k_dsv41_moe_dn_w4a8_k640.bin", sizeof(Dsv41MoeDnArgs),    0U, 160U, 2U,  32U, NULL, 0, NULL },
};

static KernelBlob g_sh_kernels[2] = {
    { "k_dsv41_moe_gu_w4a8_sh.bin",      sizeof(Dsv41MoeGuSharedArgs), 2048U, 160U, 2U,  32U, NULL, 0, NULL },
    { "k_dsv41_moe_dn_w4a8_k640_sh.bin", sizeof(Dsv41MoeDnSharedArgs),    0U, 160U, 2U,  32U, NULL, 0, NULL },
};

static KernelBlob g_pipe_kernels[2] = {
    { "k_dsv41_moe_gu_w4a8_sh_pipe.bin",      sizeof(Dsv41MoeGuSharedArgs), 2048U, 160U, 2U,  32U, NULL, 0, NULL },
    { "k_dsv41_moe_dn_w4a8_k640_sh_pipe.bin", sizeof(Dsv41MoeDnSharedArgs),    0U, 160U, 2U,  32U, NULL, 0, NULL },
};

static KernelBlob g_k4_kernels[2] = {
    { "k_dsv41_moe_gu_w4a8_sh_k4.bin",        sizeof(Dsv41MoeGuSharedArgs), 12288U, 160U, 2U, 128U, NULL, 0, NULL },
    { "k_dsv41_moe_dn_w4a8_k640_sh_pipe.bin", sizeof(Dsv41MoeDnSharedArgs),     0U, 160U, 2U,  32U, NULL, 0, NULL },
};

#define KIDX_GU     0
#define KIDX_DN576  1
#define KIDX_DN640  2

/* ---- 4 KiB Guarded VRAM Buffer Registry ---- */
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

static size_t align64k(size_t n) {
    return ((n + 65535U) / 65536U) * 65536U;
}

static uint16_t rd16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static uint64_t rd64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static float fp8_e4m3fn_decode(uint8_t code) {
    uint32_t sign = (code >> 7) & 1U;
    uint32_t mag  = code & 0x7FU;
    if (mag == 0x7FU) {
        return NAN;
    }
    float val;
    if (mag < 8U) {
        val = (float)mag / 512.0f;
    } else {
        int exp = (int)(mag >> 3) - 7;
        float mant = 1.0f + (float)(mag & 7U) / 8.0f;
        val = ldexpf(mant, exp);
    }
    return sign ? -val : val;
}

static float ue8m0_decode(uint8_t code) {
    if (code == 0xFFU) {
        return NAN;
    }
    if (code == 0U) {
        return ldexpf(1.0f, -127);
    }
    uint32_t u = ((uint32_t)code) << 23;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint8_t *slurp_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long len = ftell(f);
    if (len <= 0) {
        fprintf(stderr, "ERROR: empty or invalid file %s\n", path);
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)len);
    if (!buf) {
        fprintf(stderr, "ERROR: malloc(%ld) failed for %s\n", len, path);
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)len, f) != (size_t)len) {
        fprintf(stderr, "ERROR: short read on %s\n", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_size = (size_t)len;
    return buf;
}

/* ---- Kernel Descriptor & LLVM 24 Entry Prologue Verification ---- */
static int verify_kernel_blob(const KernelBlob *kb) {
    if (!kb->blob || kb->size <= 256U || (kb->size % 4U) != 0U) {
        fprintf(stderr, "ERROR: %s: invalid binary size %zu\n", kb->filename, kb->size);
        return 0;
    }
    const uint8_t *b = kb->blob;
    size_t code_size = kb->size - 256U;

    uint32_t lds_size   = rd32(b + 0x00);
    uint32_t priv_size  = rd32(b + 0x04);
    uint32_t ka_size    = rd32(b + 0x08);
    uint32_t res0       = rd32(b + 0x0C);
    uint64_t entry_off  = rd64(b + 0x10);
    uint32_t rsrc3      = rd32(b + 0x2C);
    uint32_t rsrc1      = rd32(b + 0x30);
    uint32_t rsrc2      = rd32(b + 0x34);
    uint16_t props      = rd16(b + 0x38);

    if (lds_size != kb->want_lds) {
        fprintf(stderr, "ERROR: %s: lds_size=%u != %u\n", kb->filename, lds_size, kb->want_lds);
        return 0;
    }
    if (priv_size != 0U || res0 != 0U) {
        fprintf(stderr, "ERROR: %s: priv_size=%u res0=%u (expected 0)\n", kb->filename, priv_size, res0);
        return 0;
    }
    if (ka_size != kb->want_kernarg) {
        fprintf(stderr, "ERROR: %s: kernarg_size=%u != %u\n", kb->filename, ka_size, kb->want_kernarg);
        return 0;
    }
    if (entry_off != 0x100ULL) {
        fprintf(stderr, "ERROR: %s: entry_off=0x%llx != 0x100\n",
                kb->filename, (unsigned long long)entry_off);
        return 0;
    }
    for (size_t i = 0x40; i < 0x100; i++) {
        if (b[i] != 0U) {
            fprintf(stderr, "ERROR: %s: non-zero descriptor pad byte at +0x%zx\n", kb->filename, i);
            return 0;
        }
    }

    uint32_t inst_pref = (rsrc3 >> 4) & 0xFFU;
    uint32_t want_pref = (uint32_t)((code_size + 127U) / 128U);
    if (want_pref > 255U) want_pref = 255U;
    if (inst_pref != want_pref) {
        fprintf(stderr, "ERROR: %s: INST_PREF_SIZE=%u != %u (code=%zu B)\n",
                kb->filename, inst_pref, want_pref, code_size);
        return 0;
    }

    uint32_t gran_vgpr = rsrc1 & 0x3FU;
    uint32_t want_gran = ((kb->want_vgprs + 15U) / 16U) - 1U;
    uint32_t gran_sgpr = (rsrc1 >> 6) & 0xFU;
    if (gran_vgpr != want_gran || gran_sgpr != 0U) {
        fprintf(stderr, "ERROR: %s: gran_vgpr=%u (want %u for %u VGPRs), gran_sgpr=%u (want 0)\n",
                kb->filename, gran_vgpr, want_gran, kb->want_vgprs, gran_sgpr);
        return 0;
    }

    uint32_t use_flat_scratch = rsrc2 & 1U;
    uint32_t user_sgpr_count  = (rsrc2 >> 1) & 0x1FU;
    uint32_t tgid_x_en        = (rsrc2 >> 7) & 1U;
    if (use_flat_scratch != 0U || user_sgpr_count != kb->want_user_sgprs || tgid_x_en != 1U) {
        fprintf(stderr, "ERROR: %s: rsrc2=0x%08x (scratch=%u user_sgpr=%u tgid_x=%u)\n",
                kb->filename, rsrc2, use_flat_scratch, user_sgpr_count, tgid_x_en);
        return 0;
    }
    if (props != 0x0408U) {
        fprintf(stderr, "ERROR: %s: kernel_code_properties=0x%04x != 0x0408\n", kb->filename, props);
        return 0;
    }

    /* Verify LLVM 24 gfx1250 entry prefetch prologue at +0x100:
     *   s_mov_b64 s[p:p+1], 0
     *   v_nop
     *   global_prefetch_b8 v0, s[p:p+1] scope:SCOPE_SE
     */
    if (code_size < 20U) {
        fprintf(stderr, "ERROR: %s: code too short (%zu B) for entry prologue\n", kb->filename, code_size);
        return 0;
    }
    uint32_t w0 = rd32(b + 0x100);
    uint32_t w1 = rd32(b + 0x104);
    uint32_t w2 = rd32(b + 0x108);
    uint32_t w3 = rd32(b + 0x10C);
    uint32_t w4 = rd32(b + 0x110);
    uint32_t s_pair = (w0 >> 16) & 0x7FU;
    if ((w0 & 0xFF80FFFFU) != 0xBE800180U || (s_pair & 1U) != 0U ||
        w1 != 0x7E000000U ||
        w2 != (0xEE174000U | s_pair) ||
        w3 != 0x00040000U ||
        w4 != 0x00000000U) {
        fprintf(stderr, "ERROR: %s: invalid LLVM 24 entry prefetch prologue at 0x100: "
                "%08x %08x %08x %08x %08x\n", kb->filename, w0, w1, w2, w3, w4);
        return 0;
    }

    printf("[KDESC] %-28s size=%5zuB code=%4zuB entry=0x100 ka=%3uB lds=%4uB "
           "vgpr_gran=%u(%3u) user_sgpr=%u pref=%2u prologue=s[%u:%u] OK\n",
           kb->filename, kb->size, code_size, ka_size, lds_size,
           gran_vgpr, (gran_vgpr + 1U) * 16U, user_sgpr_count, inst_pref, s_pair, s_pair + 1U);
    return 1;
}

/* ---- Zero 0xFF E8M0 Scale Check ---- */
static size_t count_ff_bytes(const uint8_t *p, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (p[i] == 0xFFU) bad++;
    }
    return bad;
}

/* ---- Fixture Parser & Static Plan / Bounds Auditor ---- */
static int load_and_audit_case(const char *path, MoeCase *mc) {
    memset(mc, 0, sizeof(*mc));
    mc->raw_buf = slurp_file(path, &mc->raw_size);
    if (!mc->raw_buf) return 0;
    if (mc->raw_size < sizeof(MoeCaseHdr)) {
        fprintf(stderr, "ERROR: %s: truncated header (%zu B)\n", path, mc->raw_size);
        return 0;
    }
    memcpy(&mc->hdr, mc->raw_buf, sizeof(MoeCaseHdr));
    const MoeCaseHdr *h = &mc->hdr;
    if (memcmp(h->magic, MOE_CASE_MAGIC, 8) != 0 || h->version != MOE_CASE_VERSION) {
        fprintf(stderr, "ERROR: %s: bad magic/version\n", path);
        return 0;
    }
    if (h->M == 0U || h->M > DSV41_MOE_MAX_M ||
        h->top_k == 0U || h->top_k > DSV41_MOE_MAX_TOPK ||
        h->H != 5120U || h->I_local != 576U ||
        h->mid_k_stride != 640U || h->mid_s_stride != 20U ||
        h->E_full == 0U || h->n_active_e == 0U || h->n_active_e > h->E_full ||
        h->n_tasks == 0U) {
        fprintf(stderr, "ERROR: %s: unsupported geometry M=%u k=%u H=%u I=%u E=%u act=%u tasks=%u\n",
                path, h->M, h->top_k, h->H, h->I_local, h->E_full, h->n_active_e, h->n_tasks);
        return 0;
    }

    size_t picks      = (size_t)h->M * h->top_k;
    size_t sz_act_ids = (size_t)h->n_active_e * sizeof(uint32_t);
    size_t sz_ids     = picks * sizeof(int32_t);
    size_t sz_wts     = picks * sizeof(float);
    size_t sz_x       = (size_t)h->M * h->H;
    size_t sz_xs      = (size_t)h->M * (h->H / 32U);
    size_t sz_gu_w    = (size_t)h->n_active_e * h->I_local * (h->H / 2U);
    size_t sz_gu_s    = (size_t)h->n_active_e * h->I_local * (h->H / 32U);
    size_t sz_w2_w    = (size_t)h->n_active_e * h->H * (h->I_local / 2U);
    size_t sz_w2_s    = (size_t)h->n_active_e * h->H * (h->I_local / 32U);
    size_t sz_mid_f   = (size_t)h->n_tasks * 16U * h->mid_k_stride;
    size_t sz_mid_s   = (size_t)h->n_tasks * 16U * h->mid_s_stride;
    size_t sz_pf32    = picks * h->H * sizeof(float);
    size_t sz_pbf16   = picks * h->H * sizeof(uint16_t);
    size_t sz_af32    = (size_t)h->M * h->H * sizeof(float);

    size_t want = sizeof(MoeCaseHdr) + sz_act_ids + 2U * sz_ids + sz_wts +
                  sz_x + sz_xs + 2U * sz_gu_w + 2U * sz_gu_s + sz_w2_w + sz_w2_s +
                  sz_mid_f + sz_mid_s + sz_pf32 + sz_pbf16 + sz_af32;
    if (mc->raw_size != want) {
        fprintf(stderr, "ERROR: %s: size mismatch got=%zu want=%zu\n", path, mc->raw_size, want);
        return 0;
    }

    const uint8_t *p = mc->raw_buf + sizeof(MoeCaseHdr);
    mc->active_expert_ids = (const uint32_t *)p; p += sz_act_ids;
    mc->topk_ids_full     = (const int32_t *)p;  p += sz_ids;
    mc->topk_ids_compact  = (const int32_t *)p;  p += sz_ids;
    mc->topk_weights      = (const float *)p;    p += sz_wts;
    mc->x_fp8             = p;                   p += sz_x;
    mc->x_scale           = p;                   p += sz_xs;
    mc->w1_fp4            = p;                   p += sz_gu_w;
    mc->w1_scale          = p;                   p += sz_gu_s;
    mc->w3_fp4            = p;                   p += sz_gu_w;
    mc->w3_scale          = p;                   p += sz_gu_s;
    mc->w2_fp4_k576       = p;                   p += sz_w2_w;
    mc->w2_scale_k576     = p;                   p += sz_w2_s;
    mc->ref_mid_fp8       = p;                   p += sz_mid_f;
    mc->ref_mid_scale     = p;                   p += sz_mid_s;
    mc->ref_pick_f32      = (const float *)p;    p += sz_pf32;
    mc->ref_pick_bf16     = (const uint16_t *)p; p += sz_pbf16;
    mc->ref_atomic_f32    = (const float *)p;

    /* 1. Strict ZERO 0xFF (E8M0 NaN) scale audit */
    if (count_ff_bytes(mc->x_scale, sz_xs) != 0 ||
        count_ff_bytes(mc->w1_scale, sz_gu_s) != 0 ||
        count_ff_bytes(mc->w3_scale, sz_gu_s) != 0 ||
        count_ff_bytes(mc->w2_scale_k576, sz_w2_s) != 0) {
        fprintf(stderr, "ERROR: %s: illegal 0xFF E8M0 NaN scale byte detected!\n", h->name);
        return 0;
    }

    /* 2. Build both compact & sparse E_full task lists via dsv41_moe_build_tasks */
    uint32_t cap = h->n_tasks + 16U;
    mc->tasks_compact = (Dsv41MoeTask *)calloc(cap, sizeof(Dsv41MoeTask));
    mc->tasks_full    = (Dsv41MoeTask *)calloc(cap, sizeof(Dsv41MoeTask));
    if (!mc->tasks_compact || !mc->tasks_full) {
        fprintf(stderr, "ERROR: %s: OOM allocating task buffers\n", h->name);
        return 0;
    }

    uint32_t act_c = 0, act_f = 0;
    int nt_c = dsv41_moe_build_tasks(mc->topk_ids_compact, mc->topk_weights,
                                     h->M, h->top_k, h->n_active_e,
                                     mc->tasks_compact, cap, &act_c);
    int nt_f = dsv41_moe_build_tasks(mc->topk_ids_full, mc->topk_weights,
                                     h->M, h->top_k, h->E_full,
                                     mc->tasks_full, cap, &act_f);
    if (nt_c != (int)h->n_tasks || nt_f != (int)h->n_tasks ||
        act_c != h->n_active_e || act_f != h->n_active_e) {
        fprintf(stderr, "ERROR: %s: build_tasks mismatch nt_c=%d nt_f=%d want=%u act_c=%u act_f=%u\n",
                h->name, nt_c, nt_f, h->n_tasks, act_c, act_f);
        return 0;
    }

    /* 3. Audit every task entry & active ref_mid scales against buffer bounds */
    size_t exp_gu_w = align64k((size_t)h->I_local * (h->H / 2U));
    size_t exp_gu_s = align64k((size_t)h->I_local * (h->H / 32U));
    size_t exp_dn_w576 = align64k((size_t)h->H * 288U);
    size_t exp_dn_s576 = align64k((size_t)h->H * 18U);
    size_t exp_dn_w640 = align64k((size_t)h->H * 320U);
    size_t exp_dn_s640 = align64k((size_t)h->H * 20U);

    uint32_t max_toks_in_task = 0, min_toks_in_task = 16U;
    uint32_t exact_zero_rows = 0U;
    for (uint32_t ti = 0; ti < h->n_tasks; ti++) {
        const Dsv41MoeTask *tc = &mc->tasks_compact[ti];
        const Dsv41MoeTask *tf = &mc->tasks_full[ti];
        if (tc->slot_id != ti || tf->slot_id != ti ||
            tc->n_toks != tf->n_toks || tc->n_toks < 1U || tc->n_toks > 16U ||
            tc->expert_id >= h->n_active_e || tf->expert_id >= h->E_full ||
            mc->active_expert_ids[tc->expert_id] != tf->expert_id) {
            fprintf(stderr, "ERROR: %s: task[%u] invariant failed\n", h->name, ti);
            return 0;
        }
        if (tc->n_toks > max_toks_in_task) max_toks_in_task = tc->n_toks;
        if (tc->n_toks < min_toks_in_task) min_toks_in_task = tc->n_toks;

        for (uint32_t r = 0; r < 16U; r++) {
            if (tc->tok_indices[r] >= h->M || tf->tok_indices[r] >= h->M) {
                fprintf(stderr, "ERROR: %s: task[%u].tok_indices[%u] OOB\n", h->name, ti, r);
                return 0;
            }
            if (r < tc->n_toks) {
                if (tc->pick_indices[r] >= (uint32_t)picks || tf->pick_indices[r] != tc->pick_indices[r]) {
                    fprintf(stderr, "ERROR: %s: task[%u].pick_indices[%u] OOB\n", h->name, ti, r);
                    return 0;
                }
                size_t mid_row = (size_t)ti * 16U + r;
                if (count_ff_bytes(mc->ref_mid_scale + mid_row * h->mid_s_stride, h->mid_s_stride) != 0) {
                    fprintf(stderr, "ERROR: %s: ref_mid_scale has 0xFF on active row %zu\n", h->name, mid_row);
                    return 0;
                }
                const uint8_t *rf = mc->ref_mid_fp8 + mid_row * h->mid_k_stride;
                int all_zero = 1;
                for (uint32_t c = 0; c < h->I_local; c++) {
                    if ((rf[c] & 0x7FU) != 0U) {
                        all_zero = 0;
                        break;
                    }
                }
                if (all_zero) exact_zero_rows++;
            }
        }
    }
    if ((h->flags & MOE_CASE_FLAG_EXACT_MID) && exact_zero_rows == 0U) {
        fprintf(stderr, "ERROR: %s: MOE_CASE_FLAG_EXACT_MID set but 0 exact-zero active MID rows found\n", h->name);
        return 0;
    }

    /* 4. Construct virtual Dsv41MoeGuArgs & Dsv41MoeDnArgs & check guard-region bounds */
    uint32_t max_tasks = dsv41_moe_max_tasks(h->M, h->top_k, h->E_full);
    if (h->n_tasks > max_tasks) {
        fprintf(stderr, "ERROR: %s: n_tasks=%u > dsv41_moe_max_tasks(%u,%u,%u)=%u\n",
                h->name, h->n_tasks, h->M, h->top_k, h->E_full, max_tasks);
        return 0;
    }
    uint32_t grid_tasks = (max_tasks > h->n_tasks) ? max_tasks : (h->n_tasks + 4U);
    uint32_t gu_threads = dsv41_moe_gu_grid_threads(h->n_tasks, h->I_local);
    uint32_t dn_threads = dsv41_moe_dn_grid_threads(h->n_tasks, h->H);
    uint32_t gu_ov_threads = dsv41_moe_gu_grid_threads(grid_tasks, h->I_local);
    uint32_t dn_ov_threads = dsv41_moe_dn_grid_threads(grid_tasks, h->H);
    if (gu_threads == 0U || (gu_threads % 32U) != 0U ||
        dn_threads == 0U || (dn_threads % 32U) != 0U ||
        gu_ov_threads == 0U || (gu_ov_threads % 32U) != 0U ||
        dn_ov_threads == 0U || (dn_ov_threads % 32U) != 0U) {
        fprintf(stderr, "ERROR: %s: invalid grid threads gu=%u dn=%u\n", h->name, gu_threads, dn_threads);
        return 0;
    }

    /* Virtual non-overlapping layout check with 4 KiB guard bands (incl. Mode 3 push buffers) */
    uint64_t vcur = 0x0000010000000000ULL;
    size_t n_e = h->n_active_e;
    size_t sz_m3_cnt = (size_t)(h->H / DSV41_MOE_DN_N_TILE) * sizeof(uint32_t);
    size_t sz_m3_dst = (size_t)h->M * (h->H / 2U) * sizeof(uint32_t);
    size_t v_sizes[25] = {
        sz_x, sz_xs,
        n_e * exp_gu_w, n_e * exp_gu_s,
        n_e * exp_gu_w, n_e * exp_gu_s,
        n_e * exp_dn_w576, n_e * exp_dn_s576,
        n_e * exp_dn_w640, n_e * exp_dn_s640,
        (size_t)h->n_tasks * sizeof(Dsv41MoeTask),
        sz_mid_f, sz_mid_s,
        sz_pf32, sz_pbf16, sz_af32,
        sizeof(Dsv41MoeGuArgs) + sizeof(Dsv41MoeDnArgs),
        sizeof(uint32_t),
        sz_af32, sz_m3_cnt, sizeof(uint32_t),
        sz_m3_dst, sz_m3_dst, sz_m3_dst, sz_m3_dst,
    };
    uint64_t v_ptrs[25];
    size_t total_vram = 0;
    for (int i = 0; i < 25; i++) {
        size_t alloc = ((size_t)GUARD_BYTES + v_sizes[i] + (size_t)GUARD_BYTES + 4095U) & ~(size_t)4095U;
        if (alloc < v_sizes[i] + 2U * GUARD_BYTES) {
            fprintf(stderr, "ERROR: %s: size overflow in buffer %d\n", h->name, i);
            return 0;
        }
        v_ptrs[i] = vcur + GUARD_BYTES;
        if ((v_ptrs[i] & 4095ULL) != 0ULL) {
            fprintf(stderr, "ERROR: %s: payload alignment failed\n", h->name);
            return 0;
        }
        vcur += ((alloc + 65535ULL) & ~65535ULL);
        total_vram += alloc;
    }

    Dsv41MoeGuArgs gu;
    memset(&gu, 0, sizeof(gu));
    gu.x_fp8         = v_ptrs[0];
    gu.x_scale       = v_ptrs[1];
    gu.w1_fp4        = v_ptrs[2];
    gu.w1_scale      = v_ptrs[3];
    gu.w3_fp4        = v_ptrs[4];
    gu.w3_scale      = v_ptrs[5];
    gu.task_list     = v_ptrs[10];
    gu.out_mid_fp8   = v_ptrs[11];
    gu.out_mid_scale = v_ptrs[12];
    gu.n_tasks       = h->n_tasks;
    gu.H             = h->H;
    gu.I_local       = h->I_local;
    gu.mid_k_stride  = h->mid_k_stride;
    gu.mid_s_stride  = h->mid_s_stride;
    gu.exp_w_stride  = (uint32_t)exp_gu_w;
    gu.exp_s_stride  = (uint32_t)exp_gu_s;
    gu.flags         = (h->flags & MOE_CASE_FLAG_PAD_K640) ? DSV41_MOE_GU_FLAG_PAD_K640 : 0U;
    gu.n_tasks_ptr   = v_ptrs[17];

    Dsv41MoeDnArgs dn576, dn640, dn576_m3;
    memset(&dn576, 0, sizeof(dn576));
    dn576.mid_fp8        = v_ptrs[11];
    dn576.mid_scale      = v_ptrs[12];
    dn576.w2_fp4         = v_ptrs[6];
    dn576.w2_scale       = v_ptrs[7];
    dn576.task_list      = v_ptrs[10];
    dn576.out_ptr        = v_ptrs[13];
    dn576.n_tasks        = h->n_tasks;
    dn576.H              = h->H;
    dn576.I_local        = h->I_local;
    dn576.mid_k_stride   = h->mid_k_stride;
    dn576.mid_s_stride   = h->mid_s_stride;
    dn576.exp_w_stride   = (uint32_t)exp_dn_w576;
    dn576.exp_s_stride   = (uint32_t)exp_dn_s576;
    dn576.out_mode       = DSV41_MOE_DN_OUT_PICK_F32;
    dn576.w2_row_bytes   = 288U;
    dn576.w2_s_row_bytes = 18U;
    dn576.n_tasks_ptr    = v_ptrs[17];

    dn640 = dn576;
    dn640.w2_fp4         = v_ptrs[8];
    dn640.w2_scale       = v_ptrs[9];
    dn640.exp_w_stride   = (uint32_t)exp_dn_w640;
    dn640.exp_s_stride   = (uint32_t)exp_dn_s640;
    dn640.w2_row_bytes   = 320U;
    dn640.w2_s_row_bytes = 20U;

    dn576_m3 = dn576;
    dn576_m3.out_mode          = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH;
    dn576_m3.out_ptr           = v_ptrs[15];
    dn576_m3.push_add2_ptr     = v_ptrs[18];
    dn576_m3.push_counters_ptr = v_ptrs[19];
    dn576_m3.push_err_ptr      = v_ptrs[20];
    dn576_m3.push_dst[0]       = v_ptrs[21];
    dn576_m3.push_dst[1]       = v_ptrs[22];
    dn576_m3.push_dst[2]       = v_ptrs[23];
    dn576_m3.push_dst[3]       = v_ptrs[24];
    dn576_m3.push_n_dst        = 4U;
    dn576_m3.push_flags        = DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER;
    dn576_m3.push_M            = h->M;
    dn576_m3.push_dst_ld       = 0U;

    /* Sanity-check virtual bounds for last expert, last task, & Mode 3 push args */
    if ((uint64_t)(n_e - 1U) * gu.exp_w_stride + (uint64_t)h->I_local * (h->H / 2U) > v_sizes[2] ||
        (uint64_t)(n_e - 1U) * dn576.exp_w_stride + (uint64_t)h->H * 288U > v_sizes[6] ||
        (uint64_t)(n_e - 1U) * dn640.exp_w_stride + (uint64_t)h->H * 320U > v_sizes[8] ||
        (gu.n_tasks_ptr & 3ULL) != 0ULL || (dn576.n_tasks_ptr & 3ULL) != 0ULL ||
        (dn576_m3.push_counters_ptr & 3ULL) != 0ULL || (dn576_m3.push_err_ptr & 3ULL) != 0ULL ||
        (dn576_m3.push_add2_ptr & 7ULL) != 0ULL || (dn576_m3.push_dst[3] & 3ULL) != 0ULL ||
        dn576_m3.push_n_dst != 4U || dn576_m3.push_M != h->M) {
        fprintf(stderr, "ERROR: %s: expert stride / n_tasks_ptr / mode3 bounds check failed\n", h->name);
        return 0;
    }

    printf("[CASE]  %-18s M=%2u k=%u E=%3u act=%2u tasks=%2u/%3u (nt=%u..%u) "
           "GU_WGs=%4u DN_WGs=%4u clamp=%5u vram=%.1fMB%s%s scales_0xff=0 OK\n",
           h->name, h->M, h->top_k, h->E_full, h->n_active_e, h->n_tasks, max_tasks,
           min_toks_in_task, max_toks_in_task,
           gu_threads / 32U, dn_threads / 32U, h->n_clamped_elems,
           (double)total_vram / (1024.0 * 1024.0),
           (h->flags & MOE_CASE_FLAG_SPARSE_E) ? " +sparseE" : "",
           (h->flags & MOE_CASE_FLAG_EXACT_MID) ? " +exactMID" : "");
    return 1;
}

/* ---- Guarded VRAM Helpers (--gpu mode only) ---- */
static void *vram_reserve(int dev, const char *label, size_t n_bytes) {
    if (g_nbufs >= MAX_BUFS) {
        fprintf(stderr, "ERROR: guard buffer table full (%u)\n", MAX_BUFS);
        return NULL;
    }
    size_t alloc_sz = (size_t)GUARD_BYTES + n_bytes + (size_t)GUARD_BYTES;
    uint8_t *base = (uint8_t *)kfd_mgpu_alloc_vram(dev, (uint64_t)alloc_sz, KFD_ALLOC_VRAM_PUBLIC);
    if (!base) {
        fprintf(stderr, "ERROR: kfd_mgpu_alloc_vram(dev=%d, %zu B) failed for %s\n", dev, alloc_sz, label);
        return NULL;
    }
    memset(base, GUARD_BYTE, GUARD_BYTES);
    memset(base + GUARD_BYTES + n_bytes, GUARD_BYTE, GUARD_BYTES);
    uint8_t *payload = base + GUARD_BYTES;
    g_bufs[g_nbufs].label   = label;
    g_bufs[g_nbufs].payload = payload;
    g_bufs[g_nbufs].n_bytes = n_bytes;
    g_nbufs++;
    return payload;
}

static int check_guard_band(const uint8_t *vram_band, const char *stage, const char *label, const char *side) {
    uint64_t tmp[GUARD_BYTES / 8U];
    memcpy(tmp, vram_band, GUARD_BYTES);
    const uint64_t want64 = 0xA5A5A5A5A5A5A5A5ULL;
    for (size_t q = 0; q < GUARD_BYTES / 8U; q++) {
        if (tmp[q] != want64) {
            const uint8_t *bytes = (const uint8_t *)tmp;
            for (size_t j = q * 8U; j < GUARD_BYTES; j++) {
                if (bytes[j] != GUARD_BYTE) {
                    fprintf(stderr, "GUARD CORRUPT [%s] buf=%s %s[%zu] got=0x%02x want=0x%02x\n",
                            stage, label, side, j, bytes[j], GUARD_BYTE);
                    return 0;
                }
            }
        }
    }
    return 1;
}

static int check_all_guards(const char *stage) {
    for (size_t i = 0; i < g_nbufs; i++) {
        const uint8_t *front = g_bufs[i].payload - GUARD_BYTES;
        const uint8_t *back  = g_bufs[i].payload + g_bufs[i].n_bytes;
        if (!check_guard_band(front, stage, g_bufs[i].label, "FRONT")) return 0;
        if (!check_guard_band(back,  stage, g_bufs[i].label, "BACK"))  return 0;
    }
    return 1;
}

static void fill_f32_nan(void *dst, size_t count) {
    uint32_t *p = (uint32_t *)dst;
    for (size_t i = 0; i < count; i++) {
        p[i] = 0x7FC00000U;
    }
}

static void fill_bf16_nan(void *dst, size_t count) {
    uint16_t *p = (uint16_t *)dst;
    for (size_t i = 0; i < count; i++) {
        p[i] = 0x7FC0U;
    }
}

static void fill_u32_val(void *dst, size_t count, uint32_t val) {
    uint32_t *p = (uint32_t *)dst;
    for (size_t i = 0; i < count; i++) {
        p[i] = val;
    }
}

static void ar_push_ref_host(const float *a, const float *b, uint32_t M, uint32_t H, uint32_t *out_dw) {
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t c = 0; c < H; c += 2U) {
            size_t idx = (size_t)m * H + c;
            float v0 = a[idx + 0U];
            float v1 = a[idx + 1U];
            if (b) {
                v0 += b[idx + 0U];
                v1 += b[idx + 1U];
            }
            uint32_t h0 = (uint32_t)dsv41_bf16_canon_u16(v0);
            uint32_t h1 = (uint32_t)dsv41_bf16_canon_u16(v1);
            out_dw[((size_t)m * H + c) >> 1] = h0 | (h1 << 16);
        }
    }
}

static size_t count_bf16_neg_zero(const uint32_t *dw, size_t n_dw) {
    size_t bad = 0;
    for (size_t i = 0; i < n_dw; i++) {
        if ((dw[i] & 0xFFFFU) == 0x8000U) bad++;
        if ((dw[i] >> 16) == 0x8000U) bad++;
    }
    return bad;
}

static int dispatch_and_sync(int dev, int kidx, void *ka_va, uint32_t grid_x, uint32_t lds, const char *tag) {
    __sync_synchronize();
    kfd_mgpu_enqueue(dev, g_kernels[kidx].code_va, ka_va, grid_x, g_kernels[kidx].block_x, lds);
    int64_t rc = kfd_mgpu_sync_all();
    if (rc < 0) {
        fprintf(stderr, "ERROR: GPU sync/timeout failure (%lld) in %s (kernel=%s, grid_x=%u, block_x=%u)\n",
                (long long)rc, tag, g_kernels[kidx].filename, grid_x, g_kernels[kidx].block_x);
        return -2;
    }
    if (!check_all_guards(tag)) {
        return -1;
    }
    return 0;
}

/* ---- Numerical Comparison Helpers ---- */
typedef struct ErrStats {
    size_t nonfinite;
    double max_abs;
    double max_ref;
    double rel_max;
    double rel_l2;
} ErrStats;

static ErrStats cmp_f32(const float *got, const float *ref, size_t n) {
    ErrStats s;
    memset(&s, 0, sizeof(s));
    double sum_d2 = 0.0, sum_r2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double r = (double)ref[i];
        double g = (double)got[i];
        if (fabs(r) > s.max_ref) s.max_ref = fabs(r);
        sum_r2 += r * r;
        if (!isfinite(g)) {
            s.nonfinite++;
            continue;
        }
        double d = fabs(g - r);
        if (d > s.max_abs) s.max_abs = d;
        sum_d2 += d * d;
    }
    s.rel_max = (s.max_ref > 1e-12) ? (s.max_abs / s.max_ref) : s.max_abs;
    s.rel_l2  = (sum_r2 > 1e-24) ? sqrt(sum_d2 / sum_r2) : sqrt(sum_d2);
    return s;
}

static ErrStats cmp_bf16(const uint16_t *got, const uint16_t *ref, size_t n) {
    ErrStats s;
    memset(&s, 0, sizeof(s));
    double sum_d2 = 0.0, sum_r2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double r = (double)bf16_to_f32(ref[i]);
        double g = (double)bf16_to_f32(got[i]);
        if (fabs(r) > s.max_ref) s.max_ref = fabs(r);
        sum_r2 += r * r;
        if (!isfinite(g)) {
            s.nonfinite++;
            continue;
        }
        double d = fabs(g - r);
        if (d > s.max_abs) s.max_abs = d;
        sum_d2 += d * d;
    }
    s.rel_max = (s.max_ref > 1e-12) ? (s.max_abs / s.max_ref) : s.max_abs;
    s.rel_l2  = (sum_r2 > 1e-24) ? sqrt(sum_d2 / sum_r2) : sqrt(sum_d2);
    return s;
}

static int verify_mid_output(
    const MoeCase *mc,
    const Dsv41MoeTask *tasks,
    const uint8_t *got_fp8,
    const uint8_t *got_sc,
    const char *tag
) {
    const MoeCaseHdr *h = &mc->hdr;
    int do_pad = (h->flags & MOE_CASE_FLAG_PAD_K640) != 0U;
    int exact_mid = (h->flags & MOE_CASE_FLAG_EXACT_MID) != 0U;
    size_t bad_pad_d = 0, bad_pad_s = 0, bad_inact_d = 0, bad_inact_s = 0;
    size_t bad_nan_fp8 = 0, bad_ff_sc = 0;
    size_t exact_sc = 0, total_sc = 0, exact_fp8 = 0, total_fp8 = 0;
    size_t n_exact_zero_rows = 0, bad_zero_d = 0, bad_zero_s = 0;
    int max_sc_step = 0;
    double sum_d2 = 0.0, sum_r2 = 0.0, max_abs = 0.0;

    for (uint32_t ti = 0; ti < h->n_tasks; ti++) {
        uint32_t nt = tasks[ti].n_toks;
        for (uint32_t r = 0; r < 16U; r++) {
            size_t row = (size_t)ti * 16U + r;
            const uint8_t *gf = got_fp8 + row * h->mid_k_stride;
            const uint8_t *gs = got_sc  + row * h->mid_s_stride;
            const uint8_t *rf = mc->ref_mid_fp8   + row * h->mid_k_stride;
            const uint8_t *rs = mc->ref_mid_scale + row * h->mid_s_stride;

            if (r >= nt) {
                /* Inactive row must remain completely untouched (0xFE / 0xFF) */
                for (uint32_t c = 0; c < h->mid_k_stride; c++) {
                    if (gf[c] != 0xFEU) bad_inact_d++;
                }
                for (uint32_t g = 0; g < h->mid_s_stride; g++) {
                    if (gs[g] != 0xFFU) bad_inact_s++;
                }
                continue;
            }

            /* Detect exact-zero active reference row (e.g. x[2]==0.0f in edge_clamp_empty):
             * GPU WMMA + SiLU(0) + 1e-4 amax floor is 100% bit-exact (scales==105, FP8==0). */
            int is_zero_row = 1;
            if (exact_mid) {
                for (uint32_t c = 0; c < h->I_local; c++) {
                    if ((rf[c] & 0x7FU) != 0U) {
                        is_zero_row = 0;
                        break;
                    }
                }
                if (is_zero_row) n_exact_zero_rows++;
            } else {
                is_zero_row = 0;
            }

            /* Active row: verify active scales & FP8 codes */
            uint32_t ng_act = h->I_local / 32U;
            for (uint32_t g = 0; g < ng_act; g++) {
                total_sc++;
                if (gs[g] == 0xFFU) bad_ff_sc++;
                if (gs[g] == rs[g]) exact_sc++;
                int dsc = (int)gs[g] - (int)rs[g];
                if (dsc < 0) dsc = -dsc;
                if (dsc > max_sc_step) max_sc_step = dsc;
                if (is_zero_row && gs[g] != rs[g]) bad_zero_s++;
                float s_got = ue8m0_decode(gs[g]);
                float s_ref = ue8m0_decode(rs[g]);
                for (uint32_t j = 0; j < 32U; j++) {
                    uint32_t c = g * 32U + j;
                    total_fp8++;
                    if ((gf[c] & 0x7FU) == 0x7FU) bad_nan_fp8++;
                    if (gf[c] == rf[c]) exact_fp8++;
                    if (is_zero_row && (gf[c] & 0x7FU) != 0U) bad_zero_d++;
                    double vg = (double)fp8_e4m3fn_decode(gf[c]) * (double)s_got;
                    double vr = (double)fp8_e4m3fn_decode(rf[c]) * (double)s_ref;
                    if (!isfinite(vg)) {
                        bad_nan_fp8++;
                        continue;
                    }
                    double d = fabs(vg - vr);
                    if (d > max_abs) max_abs = d;
                    sum_d2 += d * d;
                    sum_r2 += vr * vr;
                }
            }

            /* Padded tail cols 576..639 == 0x00, scales 18..19 == 127 */
            if (do_pad) {
                for (uint32_t c = h->I_local; c < h->mid_k_stride; c++) {
                    if (gf[c] != 0x00U) bad_pad_d++;
                }
                for (uint32_t g = ng_act; g < h->mid_s_stride; g++) {
                    if (gs[g] != 127U) bad_pad_s++;
                }
            }
        }
    }

    double sc_pct  = 100.0 * (double)exact_sc / (double)(total_sc ? total_sc : 1U);
    double fp8_pct = 100.0 * (double)exact_fp8 / (double)(total_fp8 ? total_fp8 : 1U);
    double rel_l2  = (sum_r2 > 1e-24) ? sqrt(sum_d2 / sum_r2) : sqrt(sum_d2);
    /* Base tolerance accounts for 1-ULP v_exp_f32/v_rcp_f32 & WMMA reduction order on tie boundaries.
     * When MOE_CASE_FLAG_EXACT_MID is set, also enforce bit-exact zero rows (1e-4 floor scale + zero FP8)
     * plus tightened scale-step (<=1), scale match (>=99%), FP8 match (>=98%), and rel_l2 (<=2e-3). */
    int ok = (bad_pad_d == 0 && bad_pad_s == 0 &&
              bad_inact_d == 0 && bad_inact_s == 0 &&
              bad_nan_fp8 == 0 && bad_ff_sc == 0 &&
              rel_l2 <= 5e-3 && sc_pct >= 98.0);
    if (exact_mid) {
        ok = ok && (n_exact_zero_rows > 0 && bad_zero_d == 0 && bad_zero_s == 0 &&
                    max_sc_step <= 1 && rel_l2 <= 2e-3 && sc_pct >= 99.0 && fp8_pct >= 98.0);
    }

    if (exact_mid) {
        printf("  [MID] %-22s rel_l2=%.2e max=%.2e sc_eq=%.2f%% fp8_eq=%.2f%% "
               "exact0=(%zu:%zu,%zu) sc_step=%d pad=(%zu,%zu) inact=(%zu,%zu) nan=(%zu,%zu) -> %s\n",
               tag, rel_l2, max_abs, sc_pct, fp8_pct,
               n_exact_zero_rows, bad_zero_d, bad_zero_s, max_sc_step,
               bad_pad_d, bad_pad_s, bad_inact_d, bad_inact_s, bad_nan_fp8, bad_ff_sc,
               ok ? "PASS" : "FAIL");
    } else {
        printf("  [MID] %-22s rel_l2=%.2e max=%.2e sc_eq=%.2f%% fp8_eq=%.2f%% "
               "pad_err=(%zu,%zu) inact_err=(%zu,%zu) nan=(%zu,%zu) -> %s\n",
               tag, rel_l2, max_abs, sc_pct, fp8_pct,
               bad_pad_d, bad_pad_s, bad_inact_d, bad_inact_s, bad_nan_fp8, bad_ff_sc,
               ok ? "PASS" : "FAIL");
    }
    return ok;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static int bench_kernel(
    int dev,
    const char *label,
    int kidx0, void *ka0, uint32_t grid0, uint32_t lds0,
    int kidx1, void *ka1, uint32_t grid1, uint32_t lds1,
    int iters,
    double weight_bytes
) {
    const int warmup = 5;
    for (int i = 0; i < warmup; i++) {
        kfd_mgpu_enqueue(dev, g_kernels[kidx0].code_va, ka0, grid0, g_kernels[kidx0].block_x, lds0);
        if (kidx1 >= 0) {
            kfd_mgpu_enqueue(dev, g_kernels[kidx1].code_va, ka1, grid1, g_kernels[kidx1].block_x, lds1);
        }
        if (kfd_mgpu_sync_all() < 0) {
            fprintf(stderr, "ERROR: bench warmup timeout on %s\n", label);
            return -2;
        }
    }

    double *samples = (double *)malloc((size_t)iters * sizeof(double));
    if (!samples) return -1;
    for (int i = 0; i < iters; i++) {
        uint64_t t0 = now_ns();
        kfd_mgpu_enqueue(dev, g_kernels[kidx0].code_va, ka0, grid0, g_kernels[kidx0].block_x, lds0);
        if (kidx1 >= 0) {
            kfd_mgpu_enqueue(dev, g_kernels[kidx1].code_va, ka1, grid1, g_kernels[kidx1].block_x, lds1);
        }
        if (kfd_mgpu_sync_all() < 0) {
            fprintf(stderr, "ERROR: bench iter %d timeout on %s\n", i, label);
            free(samples);
            return -2;
        }
        uint64_t t1 = now_ns();
        samples[i] = (double)(t1 - t0) / 1000.0;
    }

    qsort(samples, (size_t)iters, sizeof(double), cmp_double_asc);
    double med = samples[iters / 2];
    double p10 = samples[(iters * 10) / 100];
    double p90 = samples[(iters * 90) / 100];
    double gbps = (med > 0.0) ? (weight_bytes / (med * 1e3)) : 0.0;
    printf("  [BENCH] %-18s iters=%d median=%7.2f us (p10=%6.2f p90=%6.2f) wt=%.1f MB -> %6.0f GB/s\n",
           label, iters, med, p10, p90, weight_bytes / (1024.0 * 1024.0), gbps);
    free(samples);
    return 0;
}

/* ---- Execute One Case on Single GPU ---- */
static int run_case_gpu(int dev, const MoeCase *mc, int bench_iters, int mode_shared) {
    const MoeCaseHdr *h = &mc->hdr;
    size_t picks       = (size_t)h->M * h->top_k;
    size_t n_e         = h->n_active_e;
    size_t exp_gu_w    = align64k((size_t)h->I_local * (h->H / 2U));
    size_t exp_gu_s    = align64k((size_t)h->I_local * (h->H / 32U));
    size_t exp_dn_w576 = align64k((size_t)h->H * 288U);
    size_t exp_dn_s576 = align64k((size_t)h->H * 18U);
    size_t exp_dn_w640 = align64k((size_t)h->H * 320U);
    size_t exp_dn_s640 = align64k((size_t)h->H * 20U);

    size_t sz_x     = (size_t)h->M * h->H;
    size_t sz_xs    = (size_t)h->M * (h->H / 32U);
    size_t sz_mid_f = (size_t)h->n_tasks * 16U * h->mid_k_stride;
    size_t sz_mid_s = (size_t)h->n_tasks * 16U * h->mid_s_stride;
    size_t sz_pf32  = picks * h->H * sizeof(float);
    size_t sz_pbf16 = picks * h->H * sizeof(uint16_t);
    size_t sz_af32  = (size_t)h->M * h->H * sizeof(float);

    printf("\n=== GPU CASE: %s (M=%u k=%u E=%u act=%u tasks=%u) ===\n",
           h->name, h->M, h->top_k, h->E_full, h->n_active_e, h->n_tasks);

    uint8_t *d_x       = (uint8_t *)vram_reserve(dev, "x_fp8", sz_x);
    uint8_t *d_xs      = (uint8_t *)vram_reserve(dev, "x_scale", sz_xs);
    uint8_t *d_w1      = (uint8_t *)vram_reserve(dev, "w1_fp4", n_e * exp_gu_w);
    uint8_t *d_w1s     = (uint8_t *)vram_reserve(dev, "w1_scale", n_e * exp_gu_s);
    uint8_t *d_w3      = (uint8_t *)vram_reserve(dev, "w3_fp4", n_e * exp_gu_w);
    uint8_t *d_w3s     = (uint8_t *)vram_reserve(dev, "w3_scale", n_e * exp_gu_s);
    uint8_t *d_w2_576  = (uint8_t *)vram_reserve(dev, "w2_fp4_k576", n_e * exp_dn_w576);
    uint8_t *d_w2s_576 = (uint8_t *)vram_reserve(dev, "w2_scale_k576", n_e * exp_dn_s576);
    uint8_t *d_w2_640  = (uint8_t *)vram_reserve(dev, "w2_fp4_k640", n_e * exp_dn_w640);
    uint8_t *d_w2s_640 = (uint8_t *)vram_reserve(dev, "w2_scale_k640", n_e * exp_dn_s640);
    Dsv41MoeTask *d_tasks = (Dsv41MoeTask *)vram_reserve(dev, "tasks_compact",
                                                         (size_t)h->n_tasks * sizeof(Dsv41MoeTask));
    uint8_t *d_mid_fp8 = (uint8_t *)vram_reserve(dev, "mid_fp8", sz_mid_f);
    uint8_t *d_mid_sc  = (uint8_t *)vram_reserve(dev, "mid_scale", sz_mid_s);

    float    *d_out576_f32  = (float *)vram_reserve(dev, "out576_pick_f32", sz_pf32);
    float    *d_out640_f32  = (float *)vram_reserve(dev, "out640_pick_f32", sz_pf32);
    uint16_t *d_out576_bf16 = (uint16_t *)vram_reserve(dev, "out576_pick_bf16", sz_pbf16);
    uint16_t *d_out640_bf16 = (uint16_t *)vram_reserve(dev, "out640_pick_bf16", sz_pbf16);
    float    *d_out576_atom = (float *)vram_reserve(dev, "out576_atomic_f32", sz_af32);
    float    *d_out640_atom = (float *)vram_reserve(dev, "out640_atomic_f32", sz_af32);

    Dsv41MoeGuSharedArgs *d_ka_gu_sh    = (Dsv41MoeGuSharedArgs *)vram_reserve(dev, "ka_gu", sizeof(Dsv41MoeGuSharedArgs));
    Dsv41MoeDnArgs       *d_ka_dn576    = (Dsv41MoeDnArgs *)vram_reserve(dev, "ka_dn576", sizeof(Dsv41MoeDnArgs));
    Dsv41MoeDnSharedArgs *d_ka_dn640_sh = (Dsv41MoeDnSharedArgs *)vram_reserve(dev, "ka_dn640", sizeof(Dsv41MoeDnSharedArgs));
    Dsv41MoeGuArgs       *d_ka_gu       = d_ka_gu_sh ? &d_ka_gu_sh->base : NULL;
    Dsv41MoeDnArgs       *d_ka_dn640    = d_ka_dn640_sh ? &d_ka_dn640_sh->base : NULL;

    if (!d_x || !d_xs || !d_w1 || !d_w1s || !d_w3 || !d_w3s ||
        !d_w2_576 || !d_w2s_576 || !d_w2_640 || !d_w2s_640 ||
        !d_tasks || !d_mid_fp8 || !d_mid_sc ||
        !d_out576_f32 || !d_out640_f32 || !d_out576_bf16 || !d_out640_bf16 ||
        !d_out576_atom || !d_out640_atom ||
        !d_ka_gu || !d_ka_dn576 || !d_ka_dn640) {
        return -1;
    }
    memset(d_ka_gu_sh, 0, sizeof(*d_ka_gu_sh));
    memset(d_ka_dn640_sh, 0, sizeof(*d_ka_dn640_sh));

    /* Populate inputs and 64 KiB-strided expert weight tables */
    memcpy(d_x, mc->x_fp8, sz_x);
    memcpy(d_xs, mc->x_scale, sz_xs);
    memcpy(d_tasks, mc->tasks_compact, (size_t)h->n_tasks * sizeof(Dsv41MoeTask));

    size_t gu_w_bytes = (size_t)h->I_local * (h->H / 2U);
    size_t gu_s_bytes = (size_t)h->I_local * (h->H / 32U);
    size_t w2_w_bytes = (size_t)h->H * 288U;
    size_t w2_s_bytes = (size_t)h->H * 18U;
    size_t w2_640_w_bytes = (size_t)h->H * 320U;
    size_t w2_640_s_bytes = (size_t)h->H * 20U;

    /* Stage K=640 padded W2 in host RAM to avoid fine-grained writes over PCIe BAR */
    uint8_t *h_w2_640  = (uint8_t *)malloc(w2_640_w_bytes);
    uint8_t *h_w2s_640 = (uint8_t *)malloc(w2_640_s_bytes);
    uint8_t *h_mid_fp8 = (uint8_t *)malloc(sz_mid_f);
    uint8_t *h_mid_sc  = (uint8_t *)malloc(sz_mid_s);
    float   *h_out576_f32  = (float *)malloc(sz_pf32);
    float   *h_out640_f32  = (float *)malloc(sz_pf32);
    uint16_t *h_out576_bf16 = (uint16_t *)malloc(sz_pbf16);
    uint16_t *h_out640_bf16 = (uint16_t *)malloc(sz_pbf16);
    float   *h_out576_atom = (float *)malloc(sz_af32);
    float   *h_out640_atom = (float *)malloc(sz_af32);
    if (!h_w2_640 || !h_w2s_640 || !h_mid_fp8 || !h_mid_sc ||
        !h_out576_f32 || !h_out640_f32 || !h_out576_bf16 || !h_out640_bf16 ||
        !h_out576_atom || !h_out640_atom) {
        free(h_w2_640); free(h_w2s_640); free(h_mid_fp8); free(h_mid_sc);
        free(h_out576_f32); free(h_out640_f32); free(h_out576_bf16); free(h_out640_bf16);
        free(h_out576_atom); free(h_out640_atom);
        return -1;
    }

    for (size_t e = 0; e < n_e; e++) {
        memcpy(d_w1  + e * exp_gu_w, mc->w1_fp4   + e * gu_w_bytes, gu_w_bytes);
        memcpy(d_w1s + e * exp_gu_s, mc->w1_scale + e * gu_s_bytes, gu_s_bytes);
        memcpy(d_w3  + e * exp_gu_w, mc->w3_fp4   + e * gu_w_bytes, gu_w_bytes);
        memcpy(d_w3s + e * exp_gu_s, mc->w3_scale + e * gu_s_bytes, gu_s_bytes);

        const uint8_t *src_w2  = mc->w2_fp4_k576   + e * w2_w_bytes;
        const uint8_t *src_w2s = mc->w2_scale_k576 + e * w2_s_bytes;
        memcpy(d_w2_576  + e * exp_dn_w576, src_w2,  w2_w_bytes);
        memcpy(d_w2s_576 + e * exp_dn_s576, src_w2s, w2_s_bytes);

        /* Derive K=640 padded W2 (cols 288..319 = 0x00, scales 18..19 = 127) in host RAM */
        for (uint32_t r = 0; r < h->H; r++) {
            uint8_t *rw = h_w2_640 + (size_t)r * 320U;
            memcpy(rw, src_w2 + (size_t)r * 288U, 288U);
            memset(rw + 288U, 0x00, 32U);
            uint8_t *rs = h_w2s_640 + (size_t)r * 20U;
            memcpy(rs, src_w2s + (size_t)r * 18U, 18U);
            rs[18] = 127U;
            rs[19] = 127U;
        }
        memcpy(d_w2_640  + e * exp_dn_w640, h_w2_640,  w2_640_w_bytes);
        memcpy(d_w2s_640 + e * exp_dn_s640, h_w2s_640, w2_640_s_bytes);
    }

    int fails = 0;
    int abort_rc = 0;
    uint32_t gu_mult = g_kernels[KIDX_GU].block_x / 32U;
    uint32_t gu_lds  = g_kernels[KIDX_GU].want_lds;
    uint32_t gu_grid = dsv41_moe_gu_grid_threads(h->n_tasks, h->I_local) * gu_mult;
    uint32_t dn_grid = dsv41_moe_dn_grid_threads(h->n_tasks, h->H);

    /* ---- Stage 1: GU ---- */
    memset(d_mid_fp8, 0xFE, sz_mid_f);
    memset(d_mid_sc,  0xFF, sz_mid_s);

    Dsv41MoeGuArgs ka_gu;
    memset(&ka_gu, 0, sizeof(ka_gu));
    ka_gu.x_fp8         = (uint64_t)(uintptr_t)d_x;
    ka_gu.x_scale       = (uint64_t)(uintptr_t)d_xs;
    ka_gu.w1_fp4        = (uint64_t)(uintptr_t)d_w1;
    ka_gu.w1_scale      = (uint64_t)(uintptr_t)d_w1s;
    ka_gu.w3_fp4        = (uint64_t)(uintptr_t)d_w3;
    ka_gu.w3_scale      = (uint64_t)(uintptr_t)d_w3s;
    ka_gu.task_list     = (uint64_t)(uintptr_t)d_tasks;
    ka_gu.out_mid_fp8   = (uint64_t)(uintptr_t)d_mid_fp8;
    ka_gu.out_mid_scale = (uint64_t)(uintptr_t)d_mid_sc;
    ka_gu.n_tasks       = h->n_tasks;
    ka_gu.H             = h->H;
    ka_gu.I_local       = h->I_local;
    ka_gu.mid_k_stride  = h->mid_k_stride;
    ka_gu.mid_s_stride  = h->mid_s_stride;
    ka_gu.exp_w_stride  = (uint32_t)exp_gu_w;
    ka_gu.exp_s_stride  = (uint32_t)exp_gu_s;
    ka_gu.flags         = (h->flags & MOE_CASE_FLAG_PAD_K640) ? DSV41_MOE_GU_FLAG_PAD_K640 : 0U;
    memcpy(d_ka_gu, &ka_gu, sizeof(ka_gu));

    int rc = dispatch_and_sync(dev, KIDX_GU, d_ka_gu, gu_grid, gu_lds, "GU");
    if (rc == -2) { abort_rc = -2; goto cleanup; }
    if (rc != 0) fails++;
    memcpy(h_mid_fp8, d_mid_fp8, sz_mid_f);
    memcpy(h_mid_sc,  d_mid_sc,  sz_mid_s);
    if (!verify_mid_output(mc, mc->tasks_compact, h_mid_fp8, h_mid_sc, h->name)) fails++;

    /* Common DN kernarg templates */
    Dsv41MoeDnArgs ka_576, ka_640;
    memset(&ka_576, 0, sizeof(ka_576));
    ka_576.mid_fp8        = (uint64_t)(uintptr_t)d_mid_fp8;
    ka_576.mid_scale      = (uint64_t)(uintptr_t)d_mid_sc;
    ka_576.w2_fp4         = (uint64_t)(uintptr_t)d_w2_576;
    ka_576.w2_scale       = (uint64_t)(uintptr_t)d_w2s_576;
    ka_576.task_list      = (uint64_t)(uintptr_t)d_tasks;
    ka_576.n_tasks        = h->n_tasks;
    ka_576.H              = h->H;
    ka_576.I_local        = h->I_local;
    ka_576.mid_k_stride   = h->mid_k_stride;
    ka_576.mid_s_stride   = h->mid_s_stride;
    ka_576.exp_w_stride   = (uint32_t)exp_dn_w576;
    ka_576.exp_s_stride   = (uint32_t)exp_dn_s576;
    ka_576.w2_row_bytes   = 288U;
    ka_576.w2_s_row_bytes = 18U;

    ka_640 = ka_576;
    ka_640.w2_fp4         = (uint64_t)(uintptr_t)d_w2_640;
    ka_640.w2_scale       = (uint64_t)(uintptr_t)d_w2s_640;
    ka_640.exp_w_stride   = (uint32_t)exp_dn_w640;
    ka_640.exp_s_stride   = (uint32_t)exp_dn_s640;
    ka_640.w2_row_bytes   = 320U;
    ka_640.w2_s_row_bytes = 20U;

    /* ---- Stage 2A: DN mode 0 = DSV41_MOE_DN_OUT_PICK_F32 ---- */
    fill_f32_nan(d_out576_f32, picks * h->H);
    fill_f32_nan(d_out640_f32, picks * h->H);

    ka_576.out_mode = DSV41_MOE_DN_OUT_PICK_F32;
    ka_576.out_ptr  = (uint64_t)(uintptr_t)d_out576_f32;
    memcpy(d_ka_dn576, &ka_576, sizeof(ka_576));
    rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_grid, 0U, "DN_K576_PICK_F32");
    if (rc == -2) { abort_rc = -2; goto cleanup; }
    if (rc != 0) fails++;

    ka_640.out_mode = DSV41_MOE_DN_OUT_PICK_F32;
    ka_640.out_ptr  = (uint64_t)(uintptr_t)d_out640_f32;
    memcpy(d_ka_dn640, &ka_640, sizeof(ka_640));
    rc = dispatch_and_sync(dev, KIDX_DN640, d_ka_dn640, dn_grid, 0U, "DN_K640_PICK_F32");
    if (rc == -2) { abort_rc = -2; goto cleanup; }
    if (rc != 0) fails++;

    memcpy(h_out576_f32, d_out576_f32, sz_pf32);
    memcpy(h_out640_f32, d_out640_f32, sz_pf32);
    int id_f32 = (memcmp(h_out576_f32, h_out640_f32, sz_pf32) == 0);
    ErrStats st_f32 = cmp_f32(h_out576_f32, mc->ref_pick_f32, picks * h->H);
    int ok_f32 = id_f32 && st_f32.nonfinite == 0 && st_f32.rel_l2 <= 5e-3 && st_f32.rel_max <= 2e-2;
    printf("  [DN ] mode=0 PICK_F32   K576==K640:%s rel_l2=%.2e rel_max=%.2e nonfin=%zu -> %s\n",
           id_f32 ? "BIT_EQ" : "DIFF!!", st_f32.rel_l2, st_f32.rel_max, st_f32.nonfinite,
           ok_f32 ? "PASS" : "FAIL");
    if (!ok_f32) fails++;

    /* ---- Stage 2B: DN mode 1 = DSV41_MOE_DN_OUT_PICK_BF16 ---- */
    if (h->flags & MOE_CASE_FLAG_ALL_DN_MODES) {
        fill_bf16_nan(d_out576_bf16, picks * h->H);
        fill_bf16_nan(d_out640_bf16, picks * h->H);

        ka_576.out_mode = DSV41_MOE_DN_OUT_PICK_BF16;
        ka_576.out_ptr  = (uint64_t)(uintptr_t)d_out576_bf16;
        memcpy(d_ka_dn576, &ka_576, sizeof(ka_576));
        rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_grid, 0U, "DN_K576_PICK_BF16");
        if (rc == -2) { abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        ka_640.out_mode = DSV41_MOE_DN_OUT_PICK_BF16;
        ka_640.out_ptr  = (uint64_t)(uintptr_t)d_out640_bf16;
        memcpy(d_ka_dn640, &ka_640, sizeof(ka_640));
        rc = dispatch_and_sync(dev, KIDX_DN640, d_ka_dn640, dn_grid, 0U, "DN_K640_PICK_BF16");
        if (rc == -2) { abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        memcpy(h_out576_bf16, d_out576_bf16, sz_pbf16);
        memcpy(h_out640_bf16, d_out640_bf16, sz_pbf16);
        int id_bf16 = (memcmp(h_out576_bf16, h_out640_bf16, sz_pbf16) == 0);
        ErrStats st_bf16 = cmp_bf16(h_out576_bf16, mc->ref_pick_bf16, picks * h->H);
        int ok_bf16 = id_bf16 && st_bf16.nonfinite == 0 && st_bf16.rel_l2 <= 1e-2 && st_bf16.rel_max <= 3e-2;
        printf("  [DN ] mode=1 PICK_BF16  K576==K640:%s rel_l2=%.2e rel_max=%.2e nonfin=%zu -> %s\n",
               id_bf16 ? "BIT_EQ" : "DIFF!!", st_bf16.rel_l2, st_bf16.rel_max, st_bf16.nonfinite,
               ok_bf16 ? "PASS" : "FAIL");
        if (!ok_bf16) fails++;

        /* ---- Stage 2C: DN mode 2 = DSV41_MOE_DN_OUT_ATOMIC_F32 (zero-init!) ---- */
        memset(d_out576_atom, 0x00, sz_af32);
        memset(d_out640_atom, 0x00, sz_af32);

        ka_576.out_mode = DSV41_MOE_DN_OUT_ATOMIC_F32;
        ka_576.out_ptr  = (uint64_t)(uintptr_t)d_out576_atom;
        memcpy(d_ka_dn576, &ka_576, sizeof(ka_576));
        rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_grid, 0U, "DN_K576_ATOMIC_F32");
        if (rc == -2) { abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        ka_640.out_mode = DSV41_MOE_DN_OUT_ATOMIC_F32;
        ka_640.out_ptr  = (uint64_t)(uintptr_t)d_out640_atom;
        memcpy(d_ka_dn640, &ka_640, sizeof(ka_640));
        rc = dispatch_and_sync(dev, KIDX_DN640, d_ka_dn640, dn_grid, 0U, "DN_K640_ATOMIC_F32");
        if (rc == -2) { abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        memcpy(h_out576_atom, d_out576_atom, sz_af32);
        memcpy(h_out640_atom, d_out640_atom, sz_af32);

        /* Compare ATOMIC_F32 K576 vs K640, vs host-reduced PICK_F32, and vs CPU ref */
        float *red_pick = (float *)calloc((size_t)h->M * h->H, sizeof(float));
        if (!red_pick) { abort_rc = -1; goto cleanup; }
        dsv41_moe_reduce_picks_cpu(h_out576_f32, 0, h->M, h->top_k, h->H, red_pick);

        ErrStats st_a56  = cmp_f32(h_out576_atom, h_out640_atom, (size_t)h->M * h->H);
        ErrStats st_ared = cmp_f32(h_out576_atom, red_pick,      (size_t)h->M * h->H);
        ErrStats st_aref = cmp_f32(h_out576_atom, mc->ref_atomic_f32, (size_t)h->M * h->H);
        free(red_pick);

        int ok_atom = (st_a56.nonfinite == 0 && st_a56.rel_max <= 1e-5 &&
                       st_ared.nonfinite == 0 && st_ared.rel_max <= 1e-5 &&
                       st_aref.nonfinite == 0 && st_aref.rel_l2 <= 5e-3);
        printf("  [DN ] mode=2 ATOMIC_F32 K576vs640=%.2e vs_pick=%.2e vs_ref=%.2e nonfin=%zu -> %s\n",
               st_a56.rel_max, st_ared.rel_max, st_aref.rel_l2, st_aref.nonfinite,
               ok_atom ? "PASS" : "FAIL");
        if (!ok_atom) fails++;

        /* ---- Stage 2D: DN mode 3 = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH (E2-1 v3) ---- */
        {
            uint32_t n_tiles = h->H / DSV41_MOE_DN_N_TILE;
            size_t   n_dw    = (size_t)h->M * (h->H / 2U);
            size_t   sz_dw   = n_dw * sizeof(uint32_t);
            uint32_t max_t   = dsv41_moe_max_tasks(h->M, h->top_k, h->E_full);
            uint32_t ov_t    = (max_t > h->n_tasks) ? max_t : (h->n_tasks + 4U);
            uint32_t dn_ov_g = dsv41_moe_dn_grid_threads(ov_t, h->H);

            float    *d_m3_out  = (float *)vram_reserve(dev, "m3_out_f32", sz_af32);
            float    *d_m3_add2 = (float *)vram_reserve(dev, "m3_add2_f32", sz_af32);
            uint32_t *d_m3_cnt  = (uint32_t *)vram_reserve(dev, "m3_counters", (size_t)n_tiles * sizeof(uint32_t));
            uint32_t *d_m3_err  = (uint32_t *)vram_reserve(dev, "m3_err", sizeof(uint32_t));
            uint32_t *d_m3_ovnt = (uint32_t *)vram_reserve(dev, "m3_ov_ntasks", sizeof(uint32_t));
            uint32_t *d_m3_dst[4];
            uint32_t *h_m3_dst[4];
            for (int r = 0; r < 4; r++) {
                d_m3_dst[r] = (uint32_t *)vram_reserve(dev, "m3_inbox", sz_dw);
                h_m3_dst[r] = (uint32_t *)malloc(sz_dw);
            }
            float    *h_m3_out  = (float *)malloc(sz_af32);
            float    *h_m3_add2 = (float *)malloc(sz_af32);
            float    *h_add2_src = (float *)malloc(sz_af32);
            uint32_t *h_m3_cnt  = (uint32_t *)malloc((size_t)n_tiles * sizeof(uint32_t));
            uint32_t *h_want_dw = (uint32_t *)malloc(sz_dw);
            if (!d_m3_out || !d_m3_add2 || !d_m3_cnt || !d_m3_err || !d_m3_ovnt ||
                !d_m3_dst[0] || !d_m3_dst[1] || !d_m3_dst[2] || !d_m3_dst[3] ||
                !h_m3_dst[0] || !h_m3_dst[1] || !h_m3_dst[2] || !h_m3_dst[3] ||
                !h_m3_out || !h_m3_add2 || !h_add2_src || !h_m3_cnt || !h_want_dw) {
                for (int r = 0; r < 4; r++) free(h_m3_dst[r]);
                free(h_m3_out); free(h_m3_add2); free(h_add2_src); free(h_m3_cnt); free(h_want_dw);
                abort_rc = -1;
                goto cleanup;
            }

            /* Deterministic synthetic add2 with -0.0 / tiny negative cancellation on cols 0..3 */
            uint32_t s32 = h->seed ^ 0x5A3C961DU;
            for (size_t i = 0; i < (size_t)h->M * h->H; i++) {
                s32 ^= s32 << 13; s32 ^= s32 >> 17; s32 ^= s32 << 5;
                h_add2_src[i] = ((float)(int32_t)(s32 % 2001U) - 1000.0f) * 0.002f;
            }
            h_add2_src[0] = -h_out576_atom[0] - 1.0e-42f;
            h_add2_src[1] = -h_out576_atom[1] - 1.0e-42f;
            h_add2_src[2] = -h_out576_atom[2];
            h_add2_src[3] = -h_out576_atom[3] - 1.0e-42f;

            /* Subtest M3-A: K576 with add2 != NULL, ZERO_AFTER = 0 -> 100% BIT-EXACT vs ar_push(d_m3_out + add2)! */
            memset(d_m3_out, 0, sz_af32);
            memcpy(d_m3_add2, h_add2_src, sz_af32);
            memset(d_m3_cnt, 0, (size_t)n_tiles * sizeof(uint32_t));
            *d_m3_err = 0U;
            for (int r = 0; r < 4; r++) fill_u32_val(d_m3_dst[r], n_dw, 0x80008000U);

            Dsv41MoeDnArgs m3_576 = ka_576;
            m3_576.out_mode          = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH;
            m3_576.out_ptr           = (uint64_t)(uintptr_t)d_m3_out;
            m3_576.push_add2_ptr     = (uint64_t)(uintptr_t)d_m3_add2;
            m3_576.push_counters_ptr = (uint64_t)(uintptr_t)d_m3_cnt;
            m3_576.push_err_ptr      = (uint64_t)(uintptr_t)d_m3_err;
            for (int r = 0; r < 4; r++) m3_576.push_dst[r] = (uint64_t)(uintptr_t)d_m3_dst[r];
            m3_576.push_n_dst        = 4U;
            m3_576.push_flags        = 0U;
            m3_576.push_M            = h->M;
            m3_576.push_dst_ld       = 0U;
            memcpy(d_ka_dn576, &m3_576, sizeof(m3_576));
            rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_grid, 0U, "DN_K576_M3_EXACT");
            if (rc == -2) {
                for (int r = 0; r < 4; r++) free(h_m3_dst[r]);
                free(h_m3_out); free(h_m3_add2); free(h_add2_src); free(h_m3_cnt); free(h_want_dw);
                abort_rc = -2; goto cleanup;
            }
            if (rc != 0) fails++;

            memcpy(h_m3_out, d_m3_out, sz_af32);
            memcpy(h_m3_cnt, d_m3_cnt, (size_t)n_tiles * sizeof(uint32_t));
            uint32_t got_err_a = *d_m3_err;
            for (int r = 0; r < 4; r++) memcpy(h_m3_dst[r], d_m3_dst[r], sz_dw);
            ar_push_ref_host(h_m3_out, h_add2_src, h->M, h->H, h_want_dw);

            size_t m3a_bit_diff = 0, m3a_neg0 = 0, m3a_cnt_nz = 0;
            for (uint32_t t = 0; t < n_tiles; t++) if (h_m3_cnt[t] != 0U) m3a_cnt_nz++;
            for (int r = 0; r < 4; r++) {
                m3a_neg0 += count_bf16_neg_zero(h_m3_dst[r], n_dw);
                for (size_t i = 0; i < n_dw; i++) if (h_m3_dst[r][i] != h_want_dw[i]) m3a_bit_diff++;
            }

            /* Subtest M3-B: K576 (add2=NULL) & K640 (add2!=NULL) with ZERO_AFTER = 1 */
            memset(d_m3_out, 0, sz_af32);
            memset(d_m3_cnt, 0, (size_t)n_tiles * sizeof(uint32_t));
            *d_m3_err = 0U;
            for (int r = 0; r < 4; r++) fill_u32_val(d_m3_dst[r], n_dw, 0x80008000U);
            m3_576.push_add2_ptr = 0ULL;
            m3_576.push_flags    = DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER;
            memcpy(d_ka_dn576, &m3_576, sizeof(m3_576));
            rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_grid, 0U, "DN_K576_M3_ZERO");
            if (rc == -2) {
                for (int r = 0; r < 4; r++) free(h_m3_dst[r]);
                free(h_m3_out); free(h_m3_add2); free(h_add2_src); free(h_m3_cnt); free(h_want_dw);
                abort_rc = -2; goto cleanup;
            }
            if (rc != 0) fails++;

            memcpy(h_m3_out, d_m3_out, sz_af32);
            memcpy(h_m3_cnt, d_m3_cnt, (size_t)n_tiles * sizeof(uint32_t));
            uint32_t got_err_b1 = *d_m3_err;
            for (int r = 0; r < 4; r++) memcpy(h_m3_dst[r], d_m3_dst[r], sz_dw);
            size_t m3b_zero_err = 0, m3b_rank_diff = 0, m3b_neg0 = 0, m3b_cnt_nz = 0;
            for (uint32_t t = 0; t < n_tiles; t++) if (h_m3_cnt[t] != 0U) m3b_cnt_nz++;
            for (size_t i = 0; i < (size_t)h->M * h->H; i++) if (h_m3_out[i] != 0.0f) m3b_zero_err++;
            for (int r = 0; r < 4; r++) {
                m3b_neg0 += count_bf16_neg_zero(h_m3_dst[r], n_dw);
                if (r > 0 && memcmp(h_m3_dst[r], h_m3_dst[0], sz_dw) != 0) m3b_rank_diff++;
            }
            ar_push_ref_host(h_out576_atom, NULL, h->M, h->H, h_want_dw);
            ErrStats st_m3_576 = cmp_bf16((const uint16_t *)h_m3_dst[0], (const uint16_t *)h_want_dw, (size_t)h->M * h->H);

            /* K640 with add2 != NULL and ZERO_AFTER = 1 */
            memset(d_m3_out, 0, sz_af32);
            memcpy(d_m3_add2, h_add2_src, sz_af32);
            memset(d_m3_cnt, 0, (size_t)n_tiles * sizeof(uint32_t));
            *d_m3_err = 0U;
            for (int r = 0; r < 4; r++) fill_u32_val(d_m3_dst[r], n_dw, 0x80008000U);
            Dsv41MoeDnArgs m3_640 = ka_640;
            m3_640.out_mode          = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH;
            m3_640.out_ptr           = (uint64_t)(uintptr_t)d_m3_out;
            m3_640.push_add2_ptr     = (uint64_t)(uintptr_t)d_m3_add2;
            m3_640.push_counters_ptr = (uint64_t)(uintptr_t)d_m3_cnt;
            m3_640.push_err_ptr      = (uint64_t)(uintptr_t)d_m3_err;
            for (int r = 0; r < 4; r++) m3_640.push_dst[r] = (uint64_t)(uintptr_t)d_m3_dst[r];
            m3_640.push_n_dst        = 4U;
            m3_640.push_flags        = DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER;
            m3_640.push_M            = h->M;
            m3_640.push_dst_ld       = 0U;
            memcpy(d_ka_dn640, &m3_640, sizeof(m3_640));
            rc = dispatch_and_sync(dev, KIDX_DN640, d_ka_dn640, dn_grid, 0U, "DN_K640_M3_ZERO");
            if (rc == -2) {
                for (int r = 0; r < 4; r++) free(h_m3_dst[r]);
                free(h_m3_out); free(h_m3_add2); free(h_add2_src); free(h_m3_cnt); free(h_want_dw);
                abort_rc = -2; goto cleanup;
            }
            if (rc != 0) fails++;

            memcpy(h_m3_out,  d_m3_out,  sz_af32);
            memcpy(h_m3_add2, d_m3_add2, sz_af32);
            memcpy(h_m3_cnt,  d_m3_cnt,  (size_t)n_tiles * sizeof(uint32_t));
            uint32_t got_err_b2 = *d_m3_err;
            for (int r = 0; r < 4; r++) memcpy(h_m3_dst[r], d_m3_dst[r], sz_dw);
            for (uint32_t t = 0; t < n_tiles; t++) if (h_m3_cnt[t] != 0U) m3b_cnt_nz++;
            for (size_t i = 0; i < (size_t)h->M * h->H; i++) {
                if (h_m3_out[i] != 0.0f || h_m3_add2[i] != 0.0f) m3b_zero_err++;
            }
            for (int r = 0; r < 4; r++) {
                m3b_neg0 += count_bf16_neg_zero(h_m3_dst[r], n_dw);
                if (r > 0 && memcmp(h_m3_dst[r], h_m3_dst[0], sz_dw) != 0) m3b_rank_diff++;
            }
            ar_push_ref_host(h_out640_atom, h_add2_src, h->M, h->H, h_want_dw);
            ErrStats st_m3_640 = cmp_bf16((const uint16_t *)h_m3_dst[0], (const uint16_t *)h_want_dw, (size_t)h->M * h->H);

            /* Subtest M3-C: n_tasks == 0xFFFFFFFF & 0 error-guard fallback on GPU! */
            uint32_t ovf_cases[2] = { DSV41_MOE_TASKS_OVERFLOW, 0U };
            size_t m3c_err_bad = 0, m3c_dst_nz = 0, m3c_src_nz = 0, m3c_cnt_nz = 0;
            for (int oi = 0; oi < 2; oi++) {
                *d_m3_ovnt = ovf_cases[oi];
                memcpy(d_m3_out,  h_add2_src, sz_af32);
                memcpy(d_m3_add2, h_add2_src, sz_af32);
                memset(d_m3_cnt, 0, (size_t)n_tiles * sizeof(uint32_t));
                *d_m3_err = 0U;
                for (int r = 0; r < 4; r++) fill_u32_val(d_m3_dst[r], n_dw, 0x80008000U);

                Dsv41MoeDnArgs m3_ov = m3_576;
                m3_ov.n_tasks       = ov_t;
                m3_ov.n_tasks_ptr   = (uint64_t)(uintptr_t)d_m3_ovnt;
                m3_ov.push_add2_ptr = (uint64_t)(uintptr_t)d_m3_add2;
                m3_ov.push_flags    = DSV41_MOE_DN_PUSH_FLAG_ZERO_AFTER;
                memcpy(d_ka_dn576, &m3_ov, sizeof(m3_ov));
                rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_ov_g, 0U, "DN_K576_M3_OVF");
                if (rc == -2) {
                    for (int r = 0; r < 4; r++) free(h_m3_dst[r]);
                    free(h_m3_out); free(h_m3_add2); free(h_add2_src); free(h_m3_cnt); free(h_want_dw);
                    abort_rc = -2; goto cleanup;
                }
                if (rc != 0) fails++;

                if (*d_m3_err != 1U) m3c_err_bad++;
                memcpy(h_m3_out,  d_m3_out,  sz_af32);
                memcpy(h_m3_add2, d_m3_add2, sz_af32);
                memcpy(h_m3_cnt,  d_m3_cnt,  (size_t)n_tiles * sizeof(uint32_t));
                for (uint32_t t = 0; t < n_tiles; t++) if (h_m3_cnt[t] != 0U) m3c_cnt_nz++;
                for (size_t i = 0; i < (size_t)h->M * h->H; i++) {
                    if (h_m3_out[i] != 0.0f || h_m3_add2[i] != 0.0f) m3c_src_nz++;
                }
                for (int r = 0; r < 4; r++) {
                    memcpy(h_m3_dst[r], d_m3_dst[r], sz_dw);
                    for (size_t i = 0; i < n_dw; i++) if (h_m3_dst[r][i] != 0U) m3c_dst_nz++;
                }
            }

            int ok_m3 = (m3a_bit_diff == 0 && m3a_neg0 == 0 && m3a_cnt_nz == 0 && got_err_a == 0U &&
                         m3b_zero_err == 0 && m3b_rank_diff == 0 && m3b_neg0 == 0 && m3b_cnt_nz == 0 &&
                         got_err_b1 == 0U && got_err_b2 == 0U &&
                         st_m3_576.nonfinite == 0 && st_m3_576.rel_max <= 1e-2 &&
                         st_m3_640.nonfinite == 0 && st_m3_640.rel_max <= 1e-2 &&
                         m3c_err_bad == 0 && m3c_dst_nz == 0 && m3c_src_nz == 0 && m3c_cnt_nz == 0);
            printf("  [DN ] mode=3 PUSH_AR    exact_diff=%zu neg0=%zu zero_err=%zu cnt_nz=%zu "
                   "576=%.2e 640=%.2e ovf=(%zu,%zu,%zu) -> %s\n",
                   m3a_bit_diff, m3a_neg0 + m3b_neg0, m3b_zero_err, m3a_cnt_nz + m3b_cnt_nz + m3c_cnt_nz,
                   st_m3_576.rel_max, st_m3_640.rel_max, m3c_err_bad, m3c_dst_nz, m3c_src_nz,
                   ok_m3 ? "PASS" : "FAIL");
            if (!ok_m3) fails++;

            for (int r = 0; r < 4; r++) free(h_m3_dst[r]);
            free(h_m3_out); free(h_m3_add2); free(h_add2_src); free(h_m3_cnt); free(h_want_dw);
        }
    }

    /* ---- Realistic Sparse E_full (e.g. E=384) Table Addressing Check ---- */
    if (h->flags & MOE_CASE_FLAG_SPARSE_E) {
        size_t ef = h->E_full;
        uint8_t *sw1      = (uint8_t *)vram_reserve(dev, "sparse_w1", ef * exp_gu_w);
        uint8_t *sw1s     = (uint8_t *)vram_reserve(dev, "sparse_w1s", ef * exp_gu_s);
        uint8_t *sw3      = (uint8_t *)vram_reserve(dev, "sparse_w3", ef * exp_gu_w);
        uint8_t *sw3s     = (uint8_t *)vram_reserve(dev, "sparse_w3s", ef * exp_gu_s);
        uint8_t *sw2_576  = (uint8_t *)vram_reserve(dev, "sparse_w2_576", ef * exp_dn_w576);
        uint8_t *sw2s_576 = (uint8_t *)vram_reserve(dev, "sparse_w2s_576", ef * exp_dn_s576);
        uint8_t *sw2_640  = (uint8_t *)vram_reserve(dev, "sparse_w2_640", ef * exp_dn_w640);
        uint8_t *sw2s_640 = (uint8_t *)vram_reserve(dev, "sparse_w2s_640", ef * exp_dn_s640);
        Dsv41MoeTask *s_tasks = (Dsv41MoeTask *)vram_reserve(dev, "tasks_sparse",
                                                             (size_t)h->n_tasks * sizeof(Dsv41MoeTask));
        uint8_t *s_mid_f  = (uint8_t *)vram_reserve(dev, "sparse_mid_fp8", sz_mid_f);
        uint8_t *s_mid_s  = (uint8_t *)vram_reserve(dev, "sparse_mid_sc", sz_mid_s);
        float   *s_out576 = (float *)vram_reserve(dev, "sparse_out576_f32", sz_pf32);
        float   *s_out640 = (float *)vram_reserve(dev, "sparse_out640_f32", sz_pf32);

        if (!sw1 || !sw1s || !sw3 || !sw3s || !sw2_576 || !sw2s_576 ||
            !sw2_640 || !sw2s_640 || !s_tasks || !s_mid_f || !s_mid_s ||
            !s_out576 || !s_out640) {
            abort_rc = -1;
            goto cleanup;
        }

        /* Poison ALL idle expert scale slots with 0xFF (NaN!) so any rogue read fails loudly */
        memset(sw1s,     0xFF, ef * exp_gu_s);
        memset(sw3s,     0xFF, ef * exp_gu_s);
        memset(sw2s_576, 0xFF, ef * exp_dn_s576);
        memset(sw2s_640, 0xFF, ef * exp_dn_s640);
        memcpy(s_tasks, mc->tasks_full, (size_t)h->n_tasks * sizeof(Dsv41MoeTask));

        for (size_t e = 0; e < n_e; e++) {
            size_t eid = mc->active_expert_ids[e];
            memcpy(sw1      + eid * exp_gu_w,    mc->w1_fp4        + e * gu_w_bytes, gu_w_bytes);
            memcpy(sw1s     + eid * exp_gu_s,    mc->w1_scale      + e * gu_s_bytes, gu_s_bytes);
            memcpy(sw3      + eid * exp_gu_w,    mc->w3_fp4        + e * gu_w_bytes, gu_w_bytes);
            memcpy(sw3s     + eid * exp_gu_s,    mc->w3_scale      + e * gu_s_bytes, gu_s_bytes);
            const uint8_t *src_w2  = mc->w2_fp4_k576   + e * w2_w_bytes;
            const uint8_t *src_w2s = mc->w2_scale_k576 + e * w2_s_bytes;
            memcpy(sw2_576  + eid * exp_dn_w576, src_w2,  w2_w_bytes);
            memcpy(sw2s_576 + eid * exp_dn_s576, src_w2s, w2_s_bytes);
            for (uint32_t r = 0; r < h->H; r++) {
                uint8_t *rw = h_w2_640 + (size_t)r * 320U;
                memcpy(rw, src_w2 + (size_t)r * 288U, 288U);
                memset(rw + 288U, 0x00, 32U);
                uint8_t *rs = h_w2s_640 + (size_t)r * 20U;
                memcpy(rs, src_w2s + (size_t)r * 18U, 18U);
                rs[18] = 127U;
                rs[19] = 127U;
            }
            memcpy(sw2_640  + eid * exp_dn_w640, h_w2_640,  w2_640_w_bytes);
            memcpy(sw2s_640 + eid * exp_dn_s640, h_w2s_640, w2_640_s_bytes);
        }

        memset(s_mid_f, 0xFE, sz_mid_f);
        memset(s_mid_s, 0xFF, sz_mid_s);
        fill_f32_nan(s_out576, picks * h->H);
        fill_f32_nan(s_out640, picks * h->H);

        Dsv41MoeGuArgs ska_gu = ka_gu;
        ska_gu.w1_fp4        = (uint64_t)(uintptr_t)sw1;
        ska_gu.w1_scale      = (uint64_t)(uintptr_t)sw1s;
        ska_gu.w3_fp4        = (uint64_t)(uintptr_t)sw3;
        ska_gu.w3_scale      = (uint64_t)(uintptr_t)sw3s;
        ska_gu.task_list     = (uint64_t)(uintptr_t)s_tasks;
        ska_gu.out_mid_fp8   = (uint64_t)(uintptr_t)s_mid_f;
        ska_gu.out_mid_scale = (uint64_t)(uintptr_t)s_mid_s;
        memcpy(d_ka_gu, &ska_gu, sizeof(ska_gu));
        rc = dispatch_and_sync(dev, KIDX_GU, d_ka_gu, gu_grid, gu_lds, "SPARSE_GU");
        if (rc == -2) { abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        Dsv41MoeDnArgs ska_576 = ka_576;
        ska_576.mid_fp8   = (uint64_t)(uintptr_t)s_mid_f;
        ska_576.mid_scale = (uint64_t)(uintptr_t)s_mid_s;
        ska_576.w2_fp4    = (uint64_t)(uintptr_t)sw2_576;
        ska_576.w2_scale  = (uint64_t)(uintptr_t)sw2s_576;
        ska_576.task_list = (uint64_t)(uintptr_t)s_tasks;
        ska_576.out_mode  = DSV41_MOE_DN_OUT_PICK_F32;
        ska_576.out_ptr   = (uint64_t)(uintptr_t)s_out576;
        memcpy(d_ka_dn576, &ska_576, sizeof(ska_576));
        rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_grid, 0U, "SPARSE_DN576");
        if (rc == -2) { abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        Dsv41MoeDnArgs ska_640 = ka_640;
        ska_640.mid_fp8   = (uint64_t)(uintptr_t)s_mid_f;
        ska_640.mid_scale = (uint64_t)(uintptr_t)s_mid_s;
        ska_640.w2_fp4    = (uint64_t)(uintptr_t)sw2_640;
        ska_640.w2_scale  = (uint64_t)(uintptr_t)sw2s_640;
        ska_640.task_list = (uint64_t)(uintptr_t)s_tasks;
        ska_640.out_mode  = DSV41_MOE_DN_OUT_PICK_F32;
        ska_640.out_ptr   = (uint64_t)(uintptr_t)s_out640;
        memcpy(d_ka_dn640, &ska_640, sizeof(ska_640));
        rc = dispatch_and_sync(dev, KIDX_DN640, d_ka_dn640, dn_grid, 0U, "SPARSE_DN640");
        if (rc == -2) { abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        uint8_t *hs_mid_f = (uint8_t *)malloc(sz_mid_f);
        uint8_t *hs_mid_s = (uint8_t *)malloc(sz_mid_s);
        float   *hs_o576  = (float *)malloc(sz_pf32);
        float   *hs_o640  = (float *)malloc(sz_pf32);
        if (!hs_mid_f || !hs_mid_s || !hs_o576 || !hs_o640) {
            free(hs_mid_f); free(hs_mid_s); free(hs_o576); free(hs_o640);
            abort_rc = -1;
            goto cleanup;
        }
        memcpy(hs_mid_f, s_mid_f,  sz_mid_f);
        memcpy(hs_mid_s, s_mid_s,  sz_mid_s);
        memcpy(hs_o576,  s_out576, sz_pf32);
        memcpy(hs_o640,  s_out640, sz_pf32);

        int eq_mid = (memcmp(hs_mid_f, h_mid_fp8, sz_mid_f) == 0 &&
                      memcmp(hs_mid_s, h_mid_sc,  sz_mid_s) == 0);
        int eq_576 = (memcmp(hs_o576, h_out576_f32, sz_pf32) == 0);
        int eq_640 = (memcmp(hs_o640, h_out640_f32, sz_pf32) == 0);
        free(hs_mid_f); free(hs_mid_s); free(hs_o576); free(hs_o640);

        int ok_sp = eq_mid && eq_576 && eq_640;
        printf("  [SPR] E=%u sparse vs packed: mid=%s dn576=%s dn640=%s -> %s\n",
               h->E_full, eq_mid ? "BIT_EQ" : "DIFF", eq_576 ? "BIT_EQ" : "DIFF",
               eq_640 ? "BIT_EQ" : "DIFF", ok_sp ? "PASS" : "FAIL");
        if (!ok_sp) fails++;

        /* Restore packed kernargs for optional --bench */
        memcpy(d_ka_gu, &ka_gu, sizeof(ka_gu));
    }

    /* ---- Zero-Host-Sync Device n_tasks_ptr & 0xFFFFFFFF Overflow Sentinel Check ---- */
    {
        uint32_t max_tasks = dsv41_moe_max_tasks(h->M, h->top_k, h->E_full);
        uint32_t grid_tasks = (max_tasks > h->n_tasks) ? max_tasks : (h->n_tasks + 4U);
        uint32_t gu_ov_grid = dsv41_moe_gu_grid_threads(grid_tasks, h->I_local) * gu_mult;
        uint32_t dn_ov_grid = dsv41_moe_dn_grid_threads(grid_tasks, h->H);
        size_t sz_mid_f_ov  = (size_t)grid_tasks * 16U * h->mid_k_stride;
        size_t sz_mid_s_ov  = (size_t)grid_tasks * 16U * h->mid_s_stride;

        uint32_t *d_dev_ntasks = (uint32_t *)vram_reserve(dev, "dev_n_tasks", sizeof(uint32_t));
        uint8_t  *d_mid_fp8_ov = (uint8_t *)vram_reserve(dev, "mid_fp8_ov", sz_mid_f_ov);
        uint8_t  *d_mid_sc_ov  = (uint8_t *)vram_reserve(dev, "mid_scale_ov", sz_mid_s_ov);
        float    *d_o576_ov    = (float *)vram_reserve(dev, "out576_ov_f32", sz_pf32);
        float    *d_o640_ov    = (float *)vram_reserve(dev, "out640_ov_f32", sz_pf32);
        uint8_t  *h_mid_f_ov   = (uint8_t *)malloc(sz_mid_f_ov);
        uint8_t  *h_mid_s_ov   = (uint8_t *)malloc(sz_mid_s_ov);
        float    *h_o576_ov    = (float *)malloc(sz_pf32);
        float    *h_o640_ov    = (float *)malloc(sz_pf32);
        if (!d_dev_ntasks || !d_mid_fp8_ov || !d_mid_sc_ov || !d_o576_ov || !d_o640_ov ||
            !h_mid_f_ov || !h_mid_s_ov || !h_o576_ov || !h_o640_ov) {
            free(h_mid_f_ov); free(h_mid_s_ov); free(h_o576_ov); free(h_o640_ov);
            abort_rc = -1;
            goto cleanup;
        }

        /* Subtest A: over-dispatched grid_tasks > *d_dev_ntasks (scalar n_tasks=0 ignored!) */
        *d_dev_ntasks = h->n_tasks;
        memset(d_mid_fp8_ov, 0xCD, sz_mid_f_ov);
        memset(d_mid_sc_ov,  0xCD, sz_mid_s_ov);
        memset(d_mid_fp8_ov, 0xFE, sz_mid_f);
        memset(d_mid_sc_ov,  0xFF, sz_mid_s);
        fill_f32_nan(d_o576_ov, picks * h->H);
        fill_f32_nan(d_o640_ov, picks * h->H);

        Dsv41MoeGuArgs pka_gu = ka_gu;
        pka_gu.out_mid_fp8   = (uint64_t)(uintptr_t)d_mid_fp8_ov;
        pka_gu.out_mid_scale = (uint64_t)(uintptr_t)d_mid_sc_ov;
        pka_gu.n_tasks       = 0U;
        pka_gu.n_tasks_ptr   = (uint64_t)(uintptr_t)d_dev_ntasks;
        memcpy(d_ka_gu, &pka_gu, sizeof(pka_gu));
        rc = dispatch_and_sync(dev, KIDX_GU, d_ka_gu, gu_ov_grid, gu_lds, "PTR_GU_OVERDISPATCH");
        if (rc == -2) { free(h_mid_f_ov); free(h_mid_s_ov); free(h_o576_ov); free(h_o640_ov); abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        Dsv41MoeDnArgs pka_576 = ka_576;
        pka_576.mid_fp8     = (uint64_t)(uintptr_t)d_mid_fp8_ov;
        pka_576.mid_scale   = (uint64_t)(uintptr_t)d_mid_sc_ov;
        pka_576.out_mode    = DSV41_MOE_DN_OUT_PICK_F32;
        pka_576.out_ptr     = (uint64_t)(uintptr_t)d_o576_ov;
        pka_576.n_tasks     = 0U;
        pka_576.n_tasks_ptr = (uint64_t)(uintptr_t)d_dev_ntasks;
        memcpy(d_ka_dn576, &pka_576, sizeof(pka_576));
        rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_ov_grid, 0U, "PTR_DN576_OVERDISPATCH");
        if (rc == -2) { free(h_mid_f_ov); free(h_mid_s_ov); free(h_o576_ov); free(h_o640_ov); abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        Dsv41MoeDnArgs pka_640 = ka_640;
        pka_640.mid_fp8     = (uint64_t)(uintptr_t)d_mid_fp8_ov;
        pka_640.mid_scale   = (uint64_t)(uintptr_t)d_mid_sc_ov;
        pka_640.out_mode    = DSV41_MOE_DN_OUT_PICK_F32;
        pka_640.out_ptr     = (uint64_t)(uintptr_t)d_o640_ov;
        pka_640.n_tasks     = grid_tasks;
        pka_640.n_tasks_ptr = (uint64_t)(uintptr_t)d_dev_ntasks;
        memcpy(d_ka_dn640, &pka_640, sizeof(pka_640));
        rc = dispatch_and_sync(dev, KIDX_DN640, d_ka_dn640, dn_ov_grid, 0U, "PTR_DN640_OVERDISPATCH");
        if (rc == -2) { free(h_mid_f_ov); free(h_mid_s_ov); free(h_o576_ov); free(h_o640_ov); abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        memcpy(h_mid_f_ov, d_mid_fp8_ov, sz_mid_f_ov);
        memcpy(h_mid_s_ov, d_mid_sc_ov,  sz_mid_s_ov);
        memcpy(h_o576_ov,  d_o576_ov,    sz_pf32);
        memcpy(h_o640_ov,  d_o640_ov,    sz_pf32);

        int eq_ov_mid = (memcmp(h_mid_f_ov, h_mid_fp8, sz_mid_f) == 0 &&
                         memcmp(h_mid_s_ov, h_mid_sc,  sz_mid_s) == 0);
        size_t extra_dirty = 0;
        for (size_t i = sz_mid_f; i < sz_mid_f_ov; i++) if (h_mid_f_ov[i] != 0xCDU) extra_dirty++;
        for (size_t i = sz_mid_s; i < sz_mid_s_ov; i++) if (h_mid_s_ov[i] != 0xCDU) extra_dirty++;
        int eq_ov_576 = (memcmp(h_o576_ov, h_out576_f32, sz_pf32) == 0);
        int eq_ov_640 = (memcmp(h_o640_ov, h_out640_f32, sz_pf32) == 0);

        /* Subtest B: router overflow sentinel 0xFFFFFFFF -> ZERO output writes! */
        *d_dev_ntasks = DSV41_MOE_TASKS_OVERFLOW;
        memset(d_mid_fp8_ov, 0xCD, sz_mid_f_ov);
        memset(d_mid_sc_ov,  0xCD, sz_mid_s_ov);
        fill_f32_nan(d_o576_ov, picks * h->H);
        fill_f32_nan(d_o640_ov, picks * h->H);

        rc = dispatch_and_sync(dev, KIDX_GU,    d_ka_gu,    gu_ov_grid, gu_lds, "PTR_GU_OVERFLOW");
        if (rc == -2) { free(h_mid_f_ov); free(h_mid_s_ov); free(h_o576_ov); free(h_o640_ov); abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;
        rc = dispatch_and_sync(dev, KIDX_DN576, d_ka_dn576, dn_ov_grid, 0U,    "PTR_DN576_OVERFLOW");
        if (rc == -2) { free(h_mid_f_ov); free(h_mid_s_ov); free(h_o576_ov); free(h_o640_ov); abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;
        rc = dispatch_and_sync(dev, KIDX_DN640, d_ka_dn640, dn_ov_grid, 0U,    "PTR_DN640_OVERFLOW");
        if (rc == -2) { free(h_mid_f_ov); free(h_mid_s_ov); free(h_o576_ov); free(h_o640_ov); abort_rc = -2; goto cleanup; }
        if (rc != 0) fails++;

        memcpy(h_mid_f_ov, d_mid_fp8_ov, sz_mid_f_ov);
        memcpy(h_mid_s_ov, d_mid_sc_ov,  sz_mid_s_ov);
        memcpy(h_o576_ov,  d_o576_ov,    sz_pf32);
        memcpy(h_o640_ov,  d_o640_ov,    sz_pf32);

        size_t ovf_dirty = 0;
        for (size_t i = 0; i < sz_mid_f_ov; i++) if (h_mid_f_ov[i] != 0xCDU) ovf_dirty++;
        for (size_t i = 0; i < sz_mid_s_ov; i++) if (h_mid_s_ov[i] != 0xCDU) ovf_dirty++;
        const uint32_t *u576 = (const uint32_t *)h_o576_ov;
        const uint32_t *u640 = (const uint32_t *)h_o640_ov;
        for (size_t i = 0; i < picks * h->H; i++) {
            if (u576[i] != 0x7FC00000U) ovf_dirty++;
            if (u640[i] != 0x7FC00000U) ovf_dirty++;
        }

        free(h_mid_f_ov); free(h_mid_s_ov); free(h_o576_ov); free(h_o640_ov);

        int ok_ptr = eq_ov_mid && (extra_dirty == 0) && eq_ov_576 && eq_ov_640 && (ovf_dirty == 0);
        printf("  [PTR] n_tasks_ptr grid=%u>%u mid=%s extra_dirty=%zu dn576=%s dn640=%s ovf_dirty=%zu -> %s\n",
               grid_tasks, h->n_tasks, eq_ov_mid ? "BIT_EQ" : "DIFF", extra_dirty,
               eq_ov_576 ? "BIT_EQ" : "DIFF", eq_ov_640 ? "BIT_EQ" : "DIFF", ovf_dirty,
               ok_ptr ? "PASS" : "FAIL");
        if (!ok_ptr) fails++;

        /* Restore packed kernarg for optional --bench */
        memcpy(d_ka_gu, &ka_gu, sizeof(ka_gu));
    }

    /* ---- E2-1 v4 Implicit Shared FP8xFP8 + Routed Fused Check (when --shared/--pipe/--k4) ---- */
    if (mode_shared) {
        uint32_t n_sh        = (h->M + DSV41_MOE_M_TILE - 1U) / DSV41_MOE_M_TILE;
        uint32_t total_tasks = h->n_tasks + n_sh;
        uint32_t gu_sh_grid  = dsv41_moe_gu_grid_threads(total_tasks, h->I_local) * gu_mult;
        uint32_t dn_sh_grid  = dsv41_moe_dn_grid_threads(total_tasks, h->H);
        size_t sz_sh_w1      = (size_t)h->I_local * h->H;
        size_t sz_sh_w1s     = (size_t)(h->I_local / 32U) * (h->H / 32U);
        size_t sz_sh_w2      = (size_t)h->H * 640U;
        size_t sz_sh_w2s     = (size_t)(h->H / 32U) * 20U;
        size_t sz_mid_sh_f   = (size_t)total_tasks * 16U * h->mid_k_stride;
        size_t sz_mid_sh_s   = (size_t)total_tasks * 16U * h->mid_s_stride;
        size_t sz_mid_only_f = (size_t)n_sh * 16U * h->mid_k_stride;
        size_t sz_mid_only_s = (size_t)n_sh * 16U * h->mid_s_stride;

        uint8_t *d_sh_w1     = (uint8_t *)vram_reserve(dev, "sh_w1_fp8", sz_sh_w1);
        uint8_t *d_sh_w1s    = (uint8_t *)vram_reserve(dev, "sh_w1_scale", sz_sh_w1s);
        uint8_t *d_sh_w3     = (uint8_t *)vram_reserve(dev, "sh_w3_fp8", sz_sh_w1);
        uint8_t *d_sh_w3s    = (uint8_t *)vram_reserve(dev, "sh_w3_scale", sz_sh_w1s);
        uint8_t *d_sh_w2     = (uint8_t *)vram_reserve(dev, "sh_w2_fp8", sz_sh_w2);
        uint8_t *d_sh_w2s    = (uint8_t *)vram_reserve(dev, "sh_w2_scale", sz_sh_w2s);
        uint8_t *d_sh_mid_f  = (uint8_t *)vram_reserve(dev, "sh_mid_fp8", sz_mid_sh_f);
        uint8_t *d_sh_mid_s  = (uint8_t *)vram_reserve(dev, "sh_mid_scale", sz_mid_sh_s);
        float   *d_sh_atom   = (float *)vram_reserve(dev, "sh_atomic_f32", sz_af32);

        uint8_t *h_sh_w1     = (uint8_t *)malloc(sz_sh_w1);
        uint8_t *h_sh_w1s    = (uint8_t *)malloc(sz_sh_w1s);
        uint8_t *h_sh_w3     = (uint8_t *)malloc(sz_sh_w1);
        uint8_t *h_sh_w3s    = (uint8_t *)malloc(sz_sh_w1s);
        uint8_t *h_sh_w2     = (uint8_t *)malloc(sz_sh_w2);
        uint8_t *h_sh_w2s    = (uint8_t *)malloc(sz_sh_w2s);
        uint8_t *h_sh_mid_f  = (uint8_t *)malloc(sz_mid_sh_f);
        uint8_t *h_sh_mid_s  = (uint8_t *)malloc(sz_mid_sh_s);
        uint8_t *h_ref_sh_mf = (uint8_t *)malloc(sz_mid_only_f);
        uint8_t *h_ref_sh_ms = (uint8_t *)malloc(sz_mid_only_s);
        float   *h_sh_atom   = (float *)malloc(sz_af32);
        float   *h_ref_sh_a  = (float *)calloc((size_t)h->M * h->H, sizeof(float));
        Dsv41MoeTask *sh_tasks = (Dsv41MoeTask *)calloc(n_sh, sizeof(Dsv41MoeTask));

        if (!d_sh_w1 || !d_sh_w1s || !d_sh_w3 || !d_sh_w3s || !d_sh_w2 || !d_sh_w2s ||
            !d_sh_mid_f || !d_sh_mid_s || !d_sh_atom ||
            !h_sh_w1 || !h_sh_w1s || !h_sh_w3 || !h_sh_w3s || !h_sh_w2 || !h_sh_w2s ||
            !h_sh_mid_f || !h_sh_mid_s || !h_ref_sh_mf || !h_ref_sh_ms ||
            !h_sh_atom || !h_ref_sh_a || !sh_tasks) {
            free(h_sh_w1); free(h_sh_w1s); free(h_sh_w3); free(h_sh_w3s);
            free(h_sh_w2); free(h_sh_w2s); free(h_sh_mid_f); free(h_sh_mid_s);
            free(h_ref_sh_mf); free(h_ref_sh_ms); free(h_sh_atom); free(h_ref_sh_a);
            free(sh_tasks);
            abort_rc = -1;
            goto cleanup;
        }

        /* Deterministic non-NaN FP8 shared weights & non-0xFF 32x32 UE8M0 scales */
        uint32_t rng = h->seed ^ 0x51A9E001U;
        for (size_t i = 0; i < sz_sh_w1; i++) {
            rng = rng * 1664525U + 1013904223U;
            h_sh_w1[i] = (uint8_t)(((rng >> 24) & 0x80U) | (0x18U + ((rng >> 16) & 0x1FU)));
            rng = rng * 1664525U + 1013904223U;
            h_sh_w3[i] = (uint8_t)(((rng >> 24) & 0x80U) | (0x18U + ((rng >> 16) & 0x1FU)));
        }
        for (size_t i = 0; i < sz_sh_w1s; i++) {
            rng = rng * 1664525U + 1013904223U;
            h_sh_w1s[i] = (uint8_t)(123U + ((rng >> 24) % 5U));
            rng = rng * 1664525U + 1013904223U;
            h_sh_w3s[i] = (uint8_t)(123U + ((rng >> 24) % 5U));
        }
        for (uint32_t r = 0; r < h->H; r++) {
            uint8_t *row = h_sh_w2 + (size_t)r * 640U;
            for (uint32_t c = 0; c < 576U; c++) {
                rng = rng * 1664525U + 1013904223U;
                row[c] = (uint8_t)(((rng >> 24) & 0x80U) | (0x18U + ((rng >> 16) & 0x1FU)));
            }
            memset(row + 576U, 0x00, 64U);
        }
        for (uint32_t r = 0; r < h->H / 32U; r++) {
            uint8_t *srow = h_sh_w2s + (size_t)r * 20U;
            for (uint32_t c = 0; c < 18U; c++) {
                rng = rng * 1664525U + 1013904223U;
                srow[c] = (uint8_t)(123U + ((rng >> 24) % 5U));
            }
            srow[18] = 127U;
            srow[19] = 127U;
        }
        memcpy(d_sh_w1,  h_sh_w1,  sz_sh_w1);
        memcpy(d_sh_w1s, h_sh_w1s, sz_sh_w1s);
        memcpy(d_sh_w3,  h_sh_w3,  sz_sh_w1);
        memcpy(d_sh_w3s, h_sh_w3s, sz_sh_w1s);
        memcpy(d_sh_w2,  h_sh_w2,  sz_sh_w2);
        memcpy(d_sh_w2s, h_sh_w2s, sz_sh_w2s);

        /* Compute exact CPU ref for ONLY the n_sh shared chunks (routed ref already verified!) */
        for (uint32_t c = 0; c < n_sh; c++) {
            uint32_t tok_base = c * DSV41_MOE_M_TILE;
            uint32_t rem = h->M - tok_base;
            uint32_t nt = (rem < DSV41_MOE_M_TILE) ? rem : DSV41_MOE_M_TILE;
            sh_tasks[c].expert_id = 0U;
            sh_tasks[c].n_toks    = nt;
            sh_tasks[c].slot_id   = c;
            sh_tasks[c].flags     = DSV41_MOE_TASK_FLAG_SHARED_FP8;
            for (uint32_t r = 0; r < 16U; r++) {
                sh_tasks[c].tok_indices[r] = (r < nt) ? (tok_base + r) : tok_base;
                sh_tasks[c].tok_weights[r] = (r < nt) ? 1.0f : 0.0f;
            }
        }
        memset(h_ref_sh_mf, 0xFE, sz_mid_only_f);
        memset(h_ref_sh_ms, 0xFF, sz_mid_only_s);

        Dsv41MoeGuSharedArgs ref_gu_sh;
        memset(&ref_gu_sh, 0, sizeof(ref_gu_sh));
        ref_gu_sh.base.x_fp8         = (uint64_t)(uintptr_t)mc->x_fp8;
        ref_gu_sh.base.x_scale       = (uint64_t)(uintptr_t)mc->x_scale;
        ref_gu_sh.base.w1_fp4        = (uint64_t)(uintptr_t)mc->w1_fp4;
        ref_gu_sh.base.w1_scale      = (uint64_t)(uintptr_t)mc->w1_scale;
        ref_gu_sh.base.w3_fp4        = (uint64_t)(uintptr_t)mc->w3_fp4;
        ref_gu_sh.base.w3_scale      = (uint64_t)(uintptr_t)mc->w3_scale;
        ref_gu_sh.base.task_list     = (uint64_t)(uintptr_t)sh_tasks;
        ref_gu_sh.base.out_mid_fp8   = (uint64_t)(uintptr_t)h_ref_sh_mf;
        ref_gu_sh.base.out_mid_scale = (uint64_t)(uintptr_t)h_ref_sh_ms;
        ref_gu_sh.base.n_tasks       = n_sh;
        ref_gu_sh.base.H             = h->H;
        ref_gu_sh.base.I_local       = h->I_local;
        ref_gu_sh.base.mid_k_stride  = h->mid_k_stride;
        ref_gu_sh.base.mid_s_stride  = h->mid_s_stride;
        ref_gu_sh.base.flags         = DSV41_MOE_GU_FLAG_PAD_K640;
        ref_gu_sh.sh_w1_ptr          = (uint64_t)(uintptr_t)h_sh_w1;
        ref_gu_sh.sh_w1s_ptr         = (uint64_t)(uintptr_t)h_sh_w1s;
        ref_gu_sh.sh_w3_ptr          = (uint64_t)(uintptr_t)h_sh_w3;
        ref_gu_sh.sh_w3s_ptr         = (uint64_t)(uintptr_t)h_sh_w3s;
        ref_gu_sh.sh_M               = 0U;
        if (dsv41_moe_gu_w4a8_sh_cpu_ref(&ref_gu_sh) != 0) fails++;

        Dsv41MoeDnSharedArgs ref_dn_sh;
        memset(&ref_dn_sh, 0, sizeof(ref_dn_sh));
        ref_dn_sh.base.mid_fp8        = (uint64_t)(uintptr_t)h_ref_sh_mf;
        ref_dn_sh.base.mid_scale      = (uint64_t)(uintptr_t)h_ref_sh_ms;
        ref_dn_sh.base.w2_fp4         = (uint64_t)(uintptr_t)h_w2_640;
        ref_dn_sh.base.w2_scale       = (uint64_t)(uintptr_t)h_w2s_640;
        ref_dn_sh.base.task_list      = (uint64_t)(uintptr_t)sh_tasks;
        ref_dn_sh.base.out_ptr        = (uint64_t)(uintptr_t)h_ref_sh_a;
        ref_dn_sh.base.n_tasks        = n_sh;
        ref_dn_sh.base.H              = h->H;
        ref_dn_sh.base.I_local        = h->I_local;
        ref_dn_sh.base.mid_k_stride   = h->mid_k_stride;
        ref_dn_sh.base.mid_s_stride   = h->mid_s_stride;
        ref_dn_sh.base.out_mode       = DSV41_MOE_DN_OUT_ATOMIC_F32;
        ref_dn_sh.base.w2_row_bytes   = 320U;
        ref_dn_sh.base.w2_s_row_bytes = 20U;
        ref_dn_sh.sh_w2_ptr           = (uint64_t)(uintptr_t)h_sh_w2;
        ref_dn_sh.sh_w2s_ptr          = (uint64_t)(uintptr_t)h_sh_w2s;
        ref_dn_sh.sh_M                = 0U;
        if (dsv41_moe_dn_w4a8_sh_cpu_ref(&ref_dn_sh, 1) != 0) fails++;

        /* Add routed atomic ref to obtain full fused routed+shared reference */
        for (size_t i = 0; i < (size_t)h->M * h->H; i++) {
            h_ref_sh_a[i] += mc->ref_atomic_f32[i];
        }

        /* Dispatch fused implicit-shared GU + DN_K640 on GPU */
        memset(d_sh_mid_f, 0xFE, sz_mid_sh_f);
        memset(d_sh_mid_s, 0xFF, sz_mid_sh_s);
        memset(d_sh_atom,  0x00, sz_af32);

        Dsv41MoeGuSharedArgs fka_gu;
        memset(&fka_gu, 0, sizeof(fka_gu));
        fka_gu.base               = ka_gu;
        fka_gu.base.out_mid_fp8   = (uint64_t)(uintptr_t)d_sh_mid_f;
        fka_gu.base.out_mid_scale = (uint64_t)(uintptr_t)d_sh_mid_s;
        fka_gu.base.flags         = DSV41_MOE_GU_FLAG_PAD_K640;
        fka_gu.sh_w1_ptr          = (uint64_t)(uintptr_t)d_sh_w1;
        fka_gu.sh_w1s_ptr         = (uint64_t)(uintptr_t)d_sh_w1s;
        fka_gu.sh_w3_ptr          = (uint64_t)(uintptr_t)d_sh_w3;
        fka_gu.sh_w3s_ptr         = (uint64_t)(uintptr_t)d_sh_w3s;
        fka_gu.sh_M               = h->M;
        memcpy(d_ka_gu_sh, &fka_gu, sizeof(fka_gu));

        rc = dispatch_and_sync(dev, KIDX_GU, d_ka_gu_sh, gu_sh_grid, gu_lds, "FUSED_SH_GU");
        if (rc == -2) {
            free(h_sh_w1); free(h_sh_w1s); free(h_sh_w3); free(h_sh_w3s);
            free(h_sh_w2); free(h_sh_w2s); free(h_sh_mid_f); free(h_sh_mid_s);
            free(h_ref_sh_mf); free(h_ref_sh_ms); free(h_sh_atom); free(h_ref_sh_a);
            free(sh_tasks);
            abort_rc = -2; goto cleanup;
        }
        if (rc != 0) fails++;

        Dsv41MoeDnSharedArgs fka_dn;
        memset(&fka_dn, 0, sizeof(fka_dn));
        fka_dn.base           = ka_640;
        fka_dn.base.mid_fp8   = (uint64_t)(uintptr_t)d_sh_mid_f;
        fka_dn.base.mid_scale = (uint64_t)(uintptr_t)d_sh_mid_s;
        fka_dn.base.out_mode  = DSV41_MOE_DN_OUT_ATOMIC_F32;
        fka_dn.base.out_ptr   = (uint64_t)(uintptr_t)d_sh_atom;
        fka_dn.sh_w2_ptr      = (uint64_t)(uintptr_t)d_sh_w2;
        fka_dn.sh_w2s_ptr     = (uint64_t)(uintptr_t)d_sh_w2s;
        fka_dn.sh_M           = h->M;
        memcpy(d_ka_dn640_sh, &fka_dn, sizeof(fka_dn));

        rc = dispatch_and_sync(dev, KIDX_DN640, d_ka_dn640_sh, dn_sh_grid, 0U, "FUSED_SH_DN640");
        if (rc == -2) {
            free(h_sh_w1); free(h_sh_w1s); free(h_sh_w3); free(h_sh_w3s);
            free(h_sh_w2); free(h_sh_w2s); free(h_sh_mid_f); free(h_sh_mid_s);
            free(h_ref_sh_mf); free(h_ref_sh_ms); free(h_sh_atom); free(h_ref_sh_a);
            free(sh_tasks);
            abort_rc = -2; goto cleanup;
        }
        if (rc != 0) fails++;

        memcpy(h_sh_mid_f, d_sh_mid_f, sz_mid_sh_f);
        memcpy(h_sh_mid_s, d_sh_mid_s, sz_mid_sh_s);
        memcpy(h_sh_atom,  d_sh_atom,  sz_af32);

        int eq_routed_mid = ((h->flags & MOE_CASE_FLAG_PAD_K640) != 0U)
            ? (memcmp(h_sh_mid_f, h_mid_fp8, sz_mid_f) == 0 && memcmp(h_sh_mid_s, h_mid_sc, sz_mid_s) == 0)
            : 1;
        /* Dequantize shared MID rows and compare against CPU ref */
        double sh_sum_d2 = 0.0, sh_sum_r2 = 0.0;
        size_t sh_bad_ff = 0, sh_bad_pad = 0;
        for (uint32_t c = 0; c < n_sh; c++) {
            uint32_t nt = sh_tasks[c].n_toks;
            for (uint32_t r = 0; r < nt; r++) {
                size_t gr = (size_t)(h->n_tasks + c) * 16U + r;
                size_t rr = (size_t)c * 16U + r;
                const uint8_t *gf = h_sh_mid_f  + gr * h->mid_k_stride;
                const uint8_t *gs = h_sh_mid_s  + gr * h->mid_s_stride;
                const uint8_t *rf = h_ref_sh_mf + rr * h->mid_k_stride;
                const uint8_t *rs = h_ref_sh_ms + rr * h->mid_s_stride;
                for (uint32_t g = 0; g < 18U; g++) {
                    if (gs[g] == 0xFFU) sh_bad_ff++;
                    float sg = ue8m0_decode(gs[g]);
                    float sr = ue8m0_decode(rs[g]);
                    for (uint32_t k = 0; k < 32U; k++) {
                        double vg = (double)fp8_e4m3fn_decode(gf[g * 32U + k]) * (double)sg;
                        double vr = (double)fp8_e4m3fn_decode(rf[g * 32U + k]) * (double)sr;
                        double d = vg - vr;
                        sh_sum_d2 += d * d;
                        sh_sum_r2 += vr * vr;
                    }
                }
                for (uint32_t k = 576U; k < 640U; k++) if (gf[k] != 0U) sh_bad_pad++;
                if (gs[18] != 127U || gs[19] != 127U) sh_bad_pad++;
            }
        }
        double sh_mid_rel = (sh_sum_r2 > 0.0) ? sqrt(sh_sum_d2 / sh_sum_r2) : sqrt(sh_sum_d2);
        ErrStats st_sh_dn = cmp_f32(h_sh_atom, h_ref_sh_a, (size_t)h->M * h->H);
        int ok_sh = eq_routed_mid && sh_bad_ff == 0 && sh_bad_pad == 0 && sh_mid_rel <= 2e-2 &&
                    st_sh_dn.nonfinite == 0 && st_sh_dn.rel_l2 <= 5e-3 && st_sh_dn.rel_max <= 2e-2;
        printf("  [SH ] fused %u+%ush: routed_mid=%s sh_mid_rel=%.2e pad=%zu ff=%zu "
               "dn_rel_l2=%.2e dn_rel_max=%.2e -> %s\n",
               h->n_tasks, n_sh, eq_routed_mid ? "BIT_EQ" : "DIFF",
               sh_mid_rel, sh_bad_pad, sh_bad_ff, st_sh_dn.rel_l2, st_sh_dn.rel_max,
               ok_sh ? "PASS" : "FAIL");
        if (!ok_sh) fails++;

        if (fails == 0 && bench_iters > 0) {
            double sh_gu_wt = (double)h->n_tasks * 2.0 * (double)(gu_w_bytes + gu_s_bytes)
                            + 2.0 * (double)(sz_sh_w1 + sz_sh_w1s);
            double sh_dn_wt = (double)h->n_tasks * (double)(w2_640_w_bytes + w2_640_s_bytes)
                            + (double)(sz_sh_w2 + sz_sh_w2s);
            if (bench_kernel(dev, "GU_SH",         KIDX_GU,    d_ka_gu_sh,    gu_sh_grid, gu_lds, -1, NULL, 0, 0, bench_iters, sh_gu_wt) == -2) {
                free(h_sh_w1); free(h_sh_w1s); free(h_sh_w3); free(h_sh_w3s);
                free(h_sh_w2); free(h_sh_w2s); free(h_sh_mid_f); free(h_sh_mid_s);
                free(h_ref_sh_mf); free(h_ref_sh_ms); free(h_sh_atom); free(h_ref_sh_a);
                free(sh_tasks);
                abort_rc = -2; goto cleanup;
            }
            if (bench_kernel(dev, "DN_K640_SH",    KIDX_DN640, d_ka_dn640_sh, dn_sh_grid,    0U, -1, NULL, 0, 0, bench_iters, sh_dn_wt) == -2) {
                free(h_sh_w1); free(h_sh_w1s); free(h_sh_w3); free(h_sh_w3s);
                free(h_sh_w2); free(h_sh_w2s); free(h_sh_mid_f); free(h_sh_mid_s);
                free(h_ref_sh_mf); free(h_ref_sh_ms); free(h_sh_atom); free(h_ref_sh_a);
                free(sh_tasks);
                abort_rc = -2; goto cleanup;
            }
            if (bench_kernel(dev, "GU+DN_K640_SH", KIDX_GU,    d_ka_gu_sh,    gu_sh_grid, gu_lds, KIDX_DN640, d_ka_dn640_sh, dn_sh_grid, 0U, bench_iters, sh_gu_wt + sh_dn_wt) == -2) {
                free(h_sh_w1); free(h_sh_w1s); free(h_sh_w3); free(h_sh_w3s);
                free(h_sh_w2); free(h_sh_w2s); free(h_sh_mid_f); free(h_sh_mid_s);
                free(h_ref_sh_mf); free(h_ref_sh_ms); free(h_sh_atom); free(h_ref_sh_a);
                free(sh_tasks);
                abort_rc = -2; goto cleanup;
            }
        }

        free(h_sh_w1); free(h_sh_w1s); free(h_sh_w3); free(h_sh_w3s);
        free(h_sh_w2); free(h_sh_w2s); free(h_sh_mid_f); free(h_sh_mid_s);
        free(h_ref_sh_mf); free(h_ref_sh_ms); free(h_sh_atom); free(h_ref_sh_a);
        free(sh_tasks);

        /* Restore zero-sh_M routed kernargs for optional routed --bench */
        memset(d_ka_gu_sh, 0, sizeof(*d_ka_gu_sh));
        memcpy(d_ka_gu, &ka_gu, sizeof(ka_gu));
        memset(d_ka_dn640_sh, 0, sizeof(*d_ka_dn640_sh));
    }

    /* ---- Optional Microbenchmark (median us over bench_iters) ---- */
    if (fails == 0 && bench_iters > 0) {
        ka_576.out_mode = DSV41_MOE_DN_OUT_PICK_F32;
        ka_576.out_ptr  = (uint64_t)(uintptr_t)d_out576_f32;
        memcpy(d_ka_dn576, &ka_576, sizeof(ka_576));

        ka_640.out_mode = DSV41_MOE_DN_OUT_PICK_F32;
        ka_640.out_ptr  = (uint64_t)(uintptr_t)d_out640_f32;
        memcpy(d_ka_dn640, &ka_640, sizeof(ka_640));

        double gu_wt  = (double)h->n_tasks * 2.0 * (double)(gu_w_bytes + gu_s_bytes);
        double d5_wt  = (double)h->n_tasks * (double)(w2_w_bytes + w2_s_bytes);
        double d6_wt  = (double)h->n_tasks * (double)(w2_640_w_bytes + w2_640_s_bytes);

        if (bench_kernel(dev, "GU",         KIDX_GU,    d_ka_gu,    gu_grid, gu_lds, -1, NULL, 0, 0, bench_iters, gu_wt) == -2) { abort_rc = -2; goto cleanup; }
        if (bench_kernel(dev, "DN_K576",    KIDX_DN576, d_ka_dn576, dn_grid,    0U, -1, NULL, 0, 0, bench_iters, d5_wt) == -2) { abort_rc = -2; goto cleanup; }
        if (bench_kernel(dev, "DN_K640",    KIDX_DN640, d_ka_dn640, dn_grid,    0U, -1, NULL, 0, 0, bench_iters, d6_wt) == -2) { abort_rc = -2; goto cleanup; }
        if (bench_kernel(dev, "GU+DN_K576", KIDX_GU,    d_ka_gu,    gu_grid, gu_lds, KIDX_DN576, d_ka_dn576, dn_grid, 0U, bench_iters, gu_wt + d5_wt) == -2) { abort_rc = -2; goto cleanup; }
        if (bench_kernel(dev, "GU+DN_K640", KIDX_GU,    d_ka_gu,    gu_grid, gu_lds, KIDX_DN640, d_ka_dn640, dn_grid, 0U, bench_iters, gu_wt + d6_wt) == -2) { abort_rc = -2; goto cleanup; }
        if (!check_all_guards("POST_BENCH")) fails++;
    }

cleanup:
    free(h_w2_640);
    free(h_w2s_640);
    free(h_mid_fp8);
    free(h_mid_sc);
    free(h_out576_f32);
    free(h_out640_f32);
    free(h_out576_bf16);
    free(h_out640_bf16);
    free(h_out576_atom);
    free(h_out640_atom);
    if (abort_rc != 0) return abort_rc;
    return fails ? 1 : 0;
}

static int audit_case_shared_bounds(const MoeCase *mc, uint32_t gu_block_x) {
    const MoeCaseHdr *h = &mc->hdr;
    uint32_t n_sh = (h->M + DSV41_MOE_M_TILE - 1U) / DSV41_MOE_M_TILE;
    uint32_t total_tasks = h->n_tasks + n_sh;
    uint32_t max_sh = dsv41_moe_max_tasks_shared(h->M, h->top_k, h->E_full);
    if (total_tasks > max_sh) {
        fprintf(stderr, "ERROR: %s: total_tasks=%u > max_tasks_shared=%u\n", h->name, total_tasks, max_sh);
        return 0;
    }
    uint32_t gu_mult = gu_block_x / 32U;
    uint32_t gu_sh_threads = dsv41_moe_gu_grid_threads(max_sh, h->I_local) * gu_mult;
    uint32_t dn_sh_threads = dsv41_moe_dn_grid_threads(max_sh, h->H);
    if (gu_block_x == 0U || (gu_block_x % 32U) != 0U ||
        gu_sh_threads == 0U || (gu_sh_threads % gu_block_x) != 0U ||
        dn_sh_threads == 0U || (dn_sh_threads % 32U) != 0U) {
        fprintf(stderr, "ERROR: %s: invalid shared grid threads (gu=%u bx=%u dn=%u)\n",
                h->name, gu_sh_threads, gu_block_x, dn_sh_threads);
        return 0;
    }

    size_t sz_sh_w1  = (size_t)h->I_local * h->H;
    size_t sz_sh_w1s = (size_t)(h->I_local / 32U) * (h->H / 32U);
    size_t sz_sh_w2  = (size_t)h->H * 640U;
    size_t sz_sh_w2s = (size_t)(h->H / 32U) * 20U;
    size_t sz_mid_f  = (size_t)max_sh * 16U * h->mid_k_stride;
    size_t sz_mid_s  = (size_t)max_sh * 16U * h->mid_s_stride;
    size_t sh_sizes[8] = { sz_sh_w1, sz_sh_w1s, sz_sh_w1, sz_sh_w1s, sz_sh_w2, sz_sh_w2s, sz_mid_f, sz_mid_s };
    uint64_t sh_ptrs[8];
    uint64_t vcur = 0x0000020000000000ULL;
    for (int i = 0; i < 8; i++) {
        size_t alloc = ((size_t)GUARD_BYTES + sh_sizes[i] + (size_t)GUARD_BYTES + 4095U) & ~(size_t)4095U;
        sh_ptrs[i] = vcur + GUARD_BYTES;
        if ((sh_ptrs[i] & 4095ULL) != 0ULL || alloc < sh_sizes[i] + 2U * GUARD_BYTES) {
            fprintf(stderr, "ERROR: %s: shared buffer %d alignment/overflow\n", h->name, i);
            return 0;
        }
        vcur += ((alloc + 65535ULL) & ~65535ULL);
    }

    Dsv41MoeGuSharedArgs gu_sh;
    memset(&gu_sh, 0, sizeof(gu_sh));
    gu_sh.base.H = h->H;
    gu_sh.base.I_local = h->I_local;
    gu_sh.base.out_mid_fp8 = sh_ptrs[6];
    gu_sh.base.out_mid_scale = sh_ptrs[7];
    gu_sh.sh_w1_ptr  = sh_ptrs[0];
    gu_sh.sh_w1s_ptr = sh_ptrs[1];
    gu_sh.sh_w3_ptr  = sh_ptrs[2];
    gu_sh.sh_w3s_ptr = sh_ptrs[3];
    gu_sh.sh_M       = h->M;

    Dsv41MoeDnSharedArgs dn_sh;
    memset(&dn_sh, 0, sizeof(dn_sh));
    dn_sh.base.H = h->H;
    dn_sh.base.I_local = h->I_local;
    dn_sh.base.out_mode = DSV41_MOE_DN_OUT_ATOMIC_F32_PUSH;
    dn_sh.base.push_add2_ptr = 0ULL;
    dn_sh.base.push_M = h->M;
    dn_sh.sh_w2_ptr  = sh_ptrs[4];
    dn_sh.sh_w2s_ptr = sh_ptrs[5];
    dn_sh.sh_M       = h->M;

    if (gu_sh.sh_M != h->M || dn_sh.sh_M != h->M || dn_sh.base.push_add2_ptr != 0ULL ||
        (gu_sh.sh_w1s_ptr & 3ULL) != 0ULL || (dn_sh.sh_w2s_ptr & 3ULL) != 0ULL) {
        fprintf(stderr, "ERROR: %s: shared kernarg sanity failed\n", h->name);
        return 0;
    }

    printf("[SH-CASE] %-16s M=%2u n_tasks=%2u+%ush=%2u/%3u GU_sh_WGs=%4u(bx=%3u) DN_sh_WGs=%4u add2=0 OK\n",
           h->name, h->M, h->n_tasks, n_sh, total_tasks, max_sh,
           gu_sh_threads / gu_block_x, gu_block_x, dn_sh_threads / 32U);
    return 1;
}

static void free_case(MoeCase *mc) {
    free(mc->raw_buf);
    free(mc->tasks_compact);
    free(mc->tasks_full);
    memset(mc, 0, sizeof(*mc));
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s BLOBDIR CASE.bin [CASE.bin ...] [--dry | --gpu DEV] [--shared] [--pipe] [--k4] [--bench [ITERS]]\n"
            "  Default: --dry (zero /dev/kfd access)\n",
            prog);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage(argv[0]);
        return 64;
    }

    const char *blobdir = argv[1];
    const char *case_paths[64];
    int n_cases = 0;
    int mode_dry = 0;
    int mode_gpu = 0;
    int mode_shared = 0;
    int mode_pipe = 0;
    int mode_k4 = 0;
    int dev_idx = 0;
    int bench_iters = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--dry") == 0) {
            mode_dry = 1;
        } else if (strcmp(argv[i], "--shared") == 0) {
            mode_shared = 1;
        } else if (strcmp(argv[i], "--pipe") == 0) {
            mode_pipe = 1;
            mode_shared = 1;
        } else if (strcmp(argv[i], "--k4") == 0) {
            mode_k4 = 1;
            mode_pipe = 1;
            mode_shared = 1;
        } else if (strcmp(argv[i], "--gpu") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --gpu requires <dev_idx>\n");
                return 64;
            }
            mode_gpu = 1;
            dev_idx = atoi(argv[++i]);
            if (dev_idx < 0 || dev_idx >= 8) {
                fprintf(stderr, "ERROR: invalid --gpu dev_idx=%d (must be 0..7)\n", dev_idx);
                return 64;
            }
        } else if (strcmp(argv[i], "--bench") == 0) {
            bench_iters = 100;
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9') {
                bench_iters = atoi(argv[++i]);
                if (bench_iters < 1) {
                    fprintf(stderr, "ERROR: --bench iters must be >= 1\n");
                    return 64;
                }
            }
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "ERROR: unknown flag %s\n", argv[i]);
            usage(argv[0]);
            return 64;
        } else {
            if (n_cases >= 64) {
                fprintf(stderr, "ERROR: too many cases (max 64)\n");
                return 64;
            }
            case_paths[n_cases++] = argv[i];
        }
    }

    if (mode_dry && mode_gpu) {
        fprintf(stderr, "ERROR: --dry and --gpu are mutually exclusive\n");
        return 64;
    }
    if (!mode_gpu) {
        mode_dry = 1; /* safe default */
    }
    if (n_cases == 0) {
        fprintf(stderr, "ERROR: at least one CASE.bin fixture is required\n");
        return 64;
    }

    /* Step 1: Load & verify all 3 kernel binary blobs (descriptor + LLVM 24 prologue) */
    for (int i = 0; i < 3; i++) {
        char path[4096];
        int n = snprintf(path, sizeof(path), "%s/%s", blobdir, g_kernels[i].filename);
        if (n < 0 || (size_t)n >= sizeof(path)) {
            fprintf(stderr, "ERROR: blob path too long\n");
            return 1;
        }
        g_kernels[i].blob = slurp_file(path, &g_kernels[i].size);
        if (!g_kernels[i].blob || !verify_kernel_blob(&g_kernels[i])) {
            return 1;
        }
    }

    /* Step 1b: If --shared/--pipe/--k4, also load & verify the 2 additive _sh / _sh_pipe / _sh_k4 blobs */
    KernelBlob *active_sh = mode_k4 ? g_k4_kernels : (mode_pipe ? g_pipe_kernels : g_sh_kernels);
    if (mode_shared) {
        for (int i = 0; i < 2; i++) {
            char path[4096];
            int n = snprintf(path, sizeof(path), "%s/%s", blobdir, active_sh[i].filename);
            if (n < 0 || (size_t)n >= sizeof(path)) {
                fprintf(stderr, "ERROR: shared blob path too long\n");
                return 1;
            }
            active_sh[i].blob = slurp_file(path, &active_sh[i].size);
            if (!active_sh[i].blob || !verify_kernel_blob(&active_sh[i])) {
                return 1;
            }
        }
    }

    /* Step 2: Load & statically audit all fixture cases (zero 0xFF scales + task plans + bounds) */
    MoeCase *cases = (MoeCase *)calloc((size_t)n_cases, sizeof(MoeCase));
    if (!cases) return 1;
    for (int i = 0; i < n_cases; i++) {
        if (!load_and_audit_case(case_paths[i], &cases[i]) ||
            (mode_shared && !audit_case_shared_bounds(&cases[i], active_sh[0].block_x))) {
            for (int j = 0; j <= i; j++) free_case(&cases[j]);
            free(cases);
            return 1;
        }
    }

    /* Step 3: If --dry, exit cleanly WITHOUT ever touching /dev/kfd! */
    if (mode_dry) {
        if (mode_k4) {
            printf("MOE_GPU_K4_DRY_OK (%d kernels [3 base + 2 _sh_k4], %d cases verified, zero /dev/kfd access)\n",
                   5, n_cases);
        } else if (mode_pipe) {
            printf("MOE_GPU_PIPE_DRY_OK (%d kernels [3 base + 2 _sh_pipe], %d cases verified, zero /dev/kfd access)\n",
                   5, n_cases);
        } else if (mode_shared) {
            printf("MOE_GPU_SH_DRY_OK (%d kernels [3 base + 2 _sh], %d cases verified, zero /dev/kfd access)\n",
                   5, n_cases);
        } else {
            printf("MOE_GPU_DRY_OK (%d kernels, %d cases verified, zero /dev/kfd access)\n", 3, n_cases);
        }
        for (int i = 0; i < n_cases; i++) free_case(&cases[i]);
        free(cases);
        for (int i = 0; i < 3; i++) free(g_kernels[i].blob);
        for (int i = 0; i < 2; i++) free(active_sh[i].blob);
        return 0;
    }

    /* Step 4: --gpu <dev_idx> execution via Plasm kfd_mgpu runtime */
    printf("[KFD] Initializing kfd_mgpu for dev=%d (n_gpus=%d)...\n", dev_idx, dev_idx + 1);
    int64_t init_rc = kfd_mgpu_init(dev_idx + 1);
    if (init_rc < 0) {
        fprintf(stderr, "ERROR: kfd_mgpu_init(%d) failed (rc=%lld)\n", dev_idx + 1, (long long)init_rc);
        for (int i = 0; i < n_cases; i++) free_case(&cases[i]);
        free(cases);
        for (int i = 0; i < 3; i++) free(g_kernels[i].blob);
        for (int i = 0; i < 2; i++) free(active_sh[i].blob);
        return 1;
    }

    /* When --shared/--pipe is active, substitute GU and DN640 with the selected _sh / _sh_pipe blobs */
    if (mode_shared) {
        free(g_kernels[KIDX_GU].blob);
        free(g_kernels[KIDX_DN640].blob);
        g_kernels[KIDX_GU]    = active_sh[0];
        g_kernels[KIDX_DN640] = active_sh[1];
        active_sh[0].blob = NULL;
        active_sh[1].blob = NULL;
    }

    /* Upload all 3 active kernel binaries to executable VRAM with readback check */
    for (int i = 0; i < 3; i++) {
        size_t csz = (g_kernels[i].size + 8191U) & ~(size_t)4095U;
        uint8_t *code = (uint8_t *)kfd_mgpu_alloc_vram(dev_idx, (uint64_t)csz, KFD_ALLOC_VRAM_EXEC);
        if (!code) {
            fprintf(stderr, "ERROR: failed to alloc EXEC VRAM for %s\n", g_kernels[i].filename);
            kfd_mgpu_fini();
            return 1;
        }
        memset(code, 0, csz);
        memcpy(code, g_kernels[i].blob, g_kernels[i].size);
        __sync_synchronize();
        if (memcmp(code, g_kernels[i].blob, g_kernels[i].size) != 0) {
            fprintf(stderr, "ERROR: EXEC VRAM readback mismatch for %s\n", g_kernels[i].filename);
            kfd_mgpu_fini();
            return 1;
        }
        g_kernels[i].code_va = code;
    }

    int fails = 0;
    for (int i = 0; i < n_cases; i++) {
        int r = run_case_gpu(dev_idx, &cases[i], bench_iters, mode_shared);
        if (r == -2) {
            fprintf(stderr, "ABORT: stopping remaining cases after GPU sync timeout\n");
            fails++;
            break;
        }
        if (r != 0) {
            fails++;
        }
    }

    kfd_mgpu_fini();
    for (int i = 0; i < n_cases; i++) free_case(&cases[i]);
    free(cases);
    for (int i = 0; i < 3; i++) free(g_kernels[i].blob);

    if (fails == 0) {
        printf("\nMOE_GPU_PASS (%d/%d cases, guards=OK, dev=%d)\n", n_cases, n_cases, dev_idx);
        return 0;
    }
    printf("\nMOE_GPU_FAIL (%d failures, dev=%d)\n", fails, dev_idx);
    return 1;
}
