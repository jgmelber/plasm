// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * arch/gfx1250/engines/muse_spark/serving/test_desc_vram_bt.c
 *
 * Pure-CPU regression test for MS_SPX_TP4 per-GPU BAR VRAM descriptor and
 * block-table placement (cb_desc_vram_fwd.inc / muse_batch_816b.asm).
 *
 * Exercises the exact NASM-assembled cb_desc_vram_upload_fwd routine with
 * zero KFD/DRI dependencies and verifies:
 *   1. Layout constants satisfy non-overlap and non-overflow invariants:
 *      - BT_FULL slot [0x22000, 0x90000) == 450,560 B (440 KiB, 112,640 u32s)
 *      - BT_SWA  slot [0x90000, 0x100000) >= 450,560 B (8 KiB tail spare)
 *   2. batch=64, max_pages_req=1760 (450,560 B):
 *      - Fits cleanly in per-GPU BAR VRAM on all 4 GPUs with zero FULL/SWA
 *        overlap (every FULL and SWA entry exact) and zero tail/guard overflow.
 *   3. batch=64, max_pages_req=1761 (450,816 B):
 *      - Cleanly rejected to host GTT fallback; zero bytes written to VRAM BT
 *        region or trailing guard; descriptors still mirrored to BAR VRAM.
 *   4. batch=64, max_pages_req=1792 (458,752 B, old buggy 448 KiB cap):
 *      - Cleanly rejected to host GTT fallback; zero bytes written to VRAM BT
 *        region or trailing guard.
 *   5. Exact 1-entry boundary (1 * 112,640 fits; 1 * 112,641 falls back to GTT),
 *      1M-context scale (64 * 66,560 -> GTT), 32-bit wraparound guard
 *      (0x40000000 * 4 -> GTT), and PLASM_CB_DESC_VRAM=0 disabled mode.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CB_MAX_GPUS  8
#define TEST_N_GPUS  4
#define GUARD_BYTES  65536u
#define POISON_BYTE  0xA5u

typedef struct {
    const uint32_t *tok_ids;
    const uint64_t *tok_meta;
    const void     *attn_tiles;
    const uint32_t *bt_full;
    const uint32_t *bt_swa;
    uint32_t       *out_preds;
    uint32_t        M;
    uint32_t        n_tiles;
    uint32_t        max_reqs;
    uint32_t        max_pages_req;
    uint32_t        capture_taps;
    uint32_t        lm_start_tok;
    uint64_t        n_decode_reqs;
    const uint32_t *lm_row_idx;
    uint32_t        n_lm;
    uint32_t        _pad_lm;
} CbFwdArgs;

_Static_assert(sizeof(CbFwdArgs) == 96, "CbFwdArgs ABI size mismatch");

typedef struct {
    uint64_t vram_size;
    uint64_t bt_full_off;
    uint64_t bt_swa_off;
    uint64_t bt_max_b;
    uint64_t sm_tok_ids;
    uint64_t sm_tok_meta;
    uint64_t sm_attn_tiles;
    uint64_t sm_lm_rows;
} DescVramLayout;

extern uint64_t g_n_gpus;
extern uint32_t cb_desc_vram_on;
extern uint64_t cb_desc_vram[CB_MAX_GPUS];
extern uint64_t cb_cur_desc_ptr[CB_MAX_GPUS];
extern uint64_t cb_cur_bt_full;
extern uint64_t cb_cur_bt_swa;
extern uint64_t cb_cur_bt_full_gpu[CB_MAX_GPUS];
extern uint64_t cb_cur_bt_swa_gpu[CB_MAX_GPUS];

extern void cb_desc_vram_upload_fwd(const CbFwdArgs *args, void *gtt_sm);
extern void cb_desc_vram_layout_info(DescVramLayout *out);

static int check_poison(const char *tag, const uint8_t *buf, size_t off, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (buf[off + i] != POISON_BYTE) {
            fprintf(stderr, "FAIL [%s]: byte at offset 0x%zx modified (got 0x%02x, expected 0x%02x)\n",
                    tag, off + i, (unsigned)buf[off + i], (unsigned)POISON_BYTE);
            return 1;
        }
    }
    return 0;
}

static int run_case(
    const char *name,
    const DescVramLayout *lay,
    uint8_t *vram[TEST_N_GPUS],
    uint8_t *gtt_sm,
    uint32_t desc_vram_enabled,
    uint32_t max_reqs,
    uint32_t max_pages_req,
    uint32_t alloc_entries,
    int expect_bt_in_vram
) {
    static uint32_t tok_ids[16];
    static uint64_t tok_meta[16];
    static uint64_t attn_tiles[16]; /* 8 x 16-byte AttnTileDesc */
    static uint32_t lm_rows[8];

    for (uint32_t i = 0; i < 16; i++) {
        tok_ids[i] = 0x5000u + i;
        tok_meta[i] = ((uint64_t)i << 32) | (0x700u + i);
        attn_tiles[i] = 0x9900000000000000ull | i;
    }
    for (uint32_t i = 0; i < 8; i++) {
        lm_rows[i] = i * 2u;
    }

    uint32_t *bt_full = (uint32_t *)malloc((size_t)alloc_entries * sizeof(uint32_t));
    uint32_t *bt_swa  = (uint32_t *)malloc((size_t)alloc_entries * sizeof(uint32_t));
    if (!bt_full || !bt_swa) {
        fprintf(stderr, "FAIL [%s]: OOM allocating %u entries\n", name, alloc_entries);
        free(bt_full);
        free(bt_swa);
        return 1;
    }
    for (uint32_t i = 0; i < alloc_entries; i++) {
        bt_full[i] = 0x10000000u ^ (i * 2654435761u);
        bt_swa[i]  = 0x20000000u ^ (i * 2246822519u);
    }

    g_n_gpus = TEST_N_GPUS;
    cb_desc_vram_on = desc_vram_enabled;
    for (uint32_t g = 0; g < TEST_N_GPUS; g++) {
        memset(vram[g], POISON_BYTE, (size_t)lay->vram_size + GUARD_BYTES);
        cb_desc_vram[g] = (uint64_t)(uintptr_t)vram[g];
        cb_cur_desc_ptr[g] = 0;
        cb_cur_bt_full_gpu[g] = 0;
        cb_cur_bt_swa_gpu[g] = 0;
    }
    cb_cur_bt_full = 0;
    cb_cur_bt_swa = 0;

    CbFwdArgs args;
    memset(&args, 0, sizeof(args));
    args.tok_ids       = tok_ids;
    args.tok_meta      = tok_meta;
    args.attn_tiles    = attn_tiles;
    args.bt_full       = bt_full;
    args.bt_swa        = bt_swa;
    args.M             = 16;
    args.n_tiles       = 8;
    args.max_reqs      = max_reqs;
    args.max_pages_req = max_pages_req;
    args.lm_row_idx    = lm_rows;
    args.n_lm          = 8;

    cb_desc_vram_upload_fwd(&args, gtt_sm);

    int fails = 0;
    if (cb_cur_bt_full != (uint64_t)(uintptr_t)bt_full ||
        cb_cur_bt_swa  != (uint64_t)(uintptr_t)bt_swa) {
        fprintf(stderr, "FAIL [%s]: host GTT cb_cur_bt_full/swa pointers wrong\n", name);
        fails++;
    }

    uint64_t total_entries = (uint64_t)max_reqs * (uint64_t)max_pages_req;
    uint64_t total_bytes   = total_entries * 4ull;

    for (uint32_t g = 0; g < TEST_N_GPUS; g++) {
        if (!desc_vram_enabled) {
            if (cb_cur_desc_ptr[g]    != (uint64_t)(uintptr_t)gtt_sm ||
                cb_cur_bt_full_gpu[g] != (uint64_t)(uintptr_t)bt_full ||
                cb_cur_bt_swa_gpu[g]  != (uint64_t)(uintptr_t)bt_swa) {
                fprintf(stderr, "FAIL [%s]: GPU %u disabled-mode fallback pointers wrong\n", name, g);
                fails++;
            }
            fails += check_poison(name, vram[g], 0, (size_t)lay->vram_size + GUARD_BYTES);
            continue;
        }

        if (cb_cur_desc_ptr[g] != (uint64_t)(uintptr_t)vram[g]) {
            fprintf(stderr, "FAIL [%s]: GPU %u cb_cur_desc_ptr != vram[%u]\n", name, g, g);
            fails++;
        }

        /* Verify descriptors copied cleanly */
        if (memcmp(vram[g] + lay->sm_tok_ids, tok_ids, 16 * sizeof(uint32_t)) != 0 ||
            memcmp(vram[g] + lay->sm_tok_meta, tok_meta, 16 * sizeof(uint64_t)) != 0 ||
            memcmp(vram[g] + lay->sm_attn_tiles, attn_tiles, 16 * sizeof(uint64_t)) != 0 ||
            memcmp(vram[g] + lay->sm_lm_rows, lm_rows, 8 * sizeof(uint32_t)) != 0) {
            fprintf(stderr, "FAIL [%s]: GPU %u descriptor copy mismatch\n", name, g);
            fails++;
        }

        /* Post-BAR guard region MUST always remain untouched */
        fails += check_poison(name, vram[g], (size_t)lay->vram_size, GUARD_BYTES);

        if (expect_bt_in_vram) {
            uint64_t exp_full = (uint64_t)(uintptr_t)(vram[g] + lay->bt_full_off);
            uint64_t exp_swa  = (uint64_t)(uintptr_t)(vram[g] + lay->bt_swa_off);
            if (cb_cur_bt_full_gpu[g] != exp_full || cb_cur_bt_swa_gpu[g] != exp_swa) {
                fprintf(stderr, "FAIL [%s]: GPU %u expected VRAM BT pointers, got full=0x%llx swa=0x%llx\n",
                        name, g,
                        (unsigned long long)cb_cur_bt_full_gpu[g],
                        (unsigned long long)cb_cur_bt_swa_gpu[g]);
                fails++;
            }

            /* Verify every single entry of FULL and SWA in BAR VRAM (catches any overlap!) */
            const uint32_t *got_full = (const uint32_t *)(vram[g] + lay->bt_full_off);
            const uint32_t *got_swa  = (const uint32_t *)(vram[g] + lay->bt_swa_off);
            for (uint64_t i = 0; i < total_entries; i++) {
                if (got_full[i] != bt_full[i]) {
                    fprintf(stderr, "FAIL [%s]: GPU %u BT_FULL[%llu] corrupted (got 0x%08x, exp 0x%08x)\n",
                            name, g, (unsigned long long)i, got_full[i], bt_full[i]);
                    fails++;
                    break;
                }
            }
            for (uint64_t i = 0; i < total_entries; i++) {
                if (got_swa[i] != bt_swa[i]) {
                    fprintf(stderr, "FAIL [%s]: GPU %u BT_SWA[%llu] mismatch (got 0x%08x, exp 0x%08x)\n",
                            name, g, (unsigned long long)i, got_swa[i], bt_swa[i]);
                    fails++;
                    break;
                }
            }

            /* Unused tail of FULL slot before SWA_OFF must remain untouched */
            if (lay->bt_full_off + total_bytes < lay->bt_swa_off) {
                fails += check_poison(
                    name, vram[g],
                    (size_t)(lay->bt_full_off + total_bytes),
                    (size_t)(lay->bt_swa_off - (lay->bt_full_off + total_bytes)));
            }
            /* Unused tail of SWA slot before VRAM_SIZE must remain untouched */
            fails += check_poison(
                name, vram[g],
                (size_t)(lay->bt_swa_off + total_bytes),
                (size_t)(lay->vram_size - (lay->bt_swa_off + total_bytes)));
        } else {
            if (cb_cur_bt_full_gpu[g] != (uint64_t)(uintptr_t)bt_full ||
                cb_cur_bt_swa_gpu[g]  != (uint64_t)(uintptr_t)bt_swa) {
                fprintf(stderr, "FAIL [%s]: GPU %u expected GTT fallback pointers, got full=0x%llx swa=0x%llx\n",
                        name, g,
                        (unsigned long long)cb_cur_bt_full_gpu[g],
                        (unsigned long long)cb_cur_bt_swa_gpu[g]);
                fails++;
            }
            /* Entire VRAM BT region [bt_full_off, vram_size) must remain untouched */
            fails += check_poison(
                name, vram[g],
                (size_t)lay->bt_full_off,
                (size_t)(lay->vram_size - lay->bt_full_off));
        }
    }

    if (fails == 0) {
        printf("  PASS [%s]: reqs=%u pages=%u (%llu B) -> %s (0 overlap, 0 overflow across %u GPUs)\n",
               name, max_reqs, max_pages_req, (unsigned long long)total_bytes,
               (!desc_vram_enabled ? "GTT (disabled)" : (expect_bt_in_vram ? "BAR VRAM" : "GTT fallback")),
               TEST_N_GPUS);
    }

    free(bt_full);
    free(bt_swa);
    return fails;
}

int main(void) {
    int fails = 0;
    DescVramLayout lay;
    memset(&lay, 0, sizeof(lay));
    cb_desc_vram_layout_info(&lay);

    printf("=== CB_DESC_VRAM Block-Table Placement CPU Regression Tests ===\n");
    printf("Layout: VRAM_SIZE=0x%llx (%llu B), BT_FULL=0x%llx, BT_SWA=0x%llx, BT_MAX_B=%llu B (0x%llx)\n",
           (unsigned long long)lay.vram_size,
           (unsigned long long)lay.vram_size,
           (unsigned long long)lay.bt_full_off,
           (unsigned long long)lay.bt_swa_off,
           (unsigned long long)lay.bt_max_b,
           (unsigned long long)lay.bt_max_b);

    /* 1. Verify assembled layout constants directly */
    if (lay.vram_size != 1048576ull ||
        lay.bt_full_off != 0x22000ull ||
        lay.bt_swa_off != 0x90000ull ||
        lay.bt_max_b != 450560ull ||
        lay.bt_full_off + lay.bt_max_b > lay.bt_swa_off ||
        lay.bt_swa_off + lay.bt_max_b > lay.vram_size ||
        lay.sm_lm_rows + (4096ull * 4ull) > lay.bt_full_off) {
        fprintf(stderr, "FAIL [layout]: invalid BAR VRAM descriptor/BT layout constants\n");
        return 1;
    }
    printf("  PASS [layout]: FULL [0x%llx, 0x%llx) & SWA [0x%llx, 0x%llx) strictly disjoint within 0x%llx (%llu B spare)\n",
           (unsigned long long)lay.bt_full_off,
           (unsigned long long)(lay.bt_full_off + lay.bt_max_b),
           (unsigned long long)lay.bt_swa_off,
           (unsigned long long)(lay.bt_swa_off + lay.bt_max_b),
           (unsigned long long)lay.vram_size,
           (unsigned long long)(lay.vram_size - (lay.bt_swa_off + lay.bt_max_b)));

    uint8_t *vram[TEST_N_GPUS];
    for (uint32_t g = 0; g < TEST_N_GPUS; g++) {
        vram[g] = (uint8_t *)malloc((size_t)lay.vram_size + GUARD_BYTES);
        if (!vram[g]) {
            fprintf(stderr, "FAIL: OOM allocating GPU %u mock BAR slab\n", g);
            return 1;
        }
    }
    uint8_t *gtt_sm = (uint8_t *)calloc(1, 524288u);
    if (!gtt_sm) {
        fprintf(stderr, "FAIL: OOM allocating mock GTT slab\n");
        return 1;
    }

    /* 2. Exact boundary cases at batch=64: 1760 (fits), 1761 (GTT), 1792 (old cap -> GTT) */
    fails += run_case("batch=64 pages=1760 (exact 450,560 B cap)", &lay, vram, gtt_sm, 1, 64, 1760, 64u * 1760u, 1);
    fails += run_case("batch=64 pages=1761 (450,816 B -> GTT)",   &lay, vram, gtt_sm, 1, 64, 1761, 64u * 1761u, 0);
    fails += run_case("batch=64 pages=1792 (458,752 B old cap -> GTT)", &lay, vram, gtt_sm, 1, 64, 1792, 64u * 1792u, 0);

    /* 3. Single-entry (4-byte) granularity at 450,560 B vs 450,564 B */
    fails += run_case("batch=1 pages=112640 (exact 450,560 B)",   &lay, vram, gtt_sm, 1, 1, 112640, 112640u, 1);
    fails += run_case("batch=1 pages=112641 (450,564 B -> GTT)",  &lay, vram, gtt_sm, 1, 1, 112641, 112641u, 0);

    /* 4. 1M-context scale & 32-bit multiply wraparound guard (no bytes read on GTT fallback) */
    fails += run_case("batch=64 pages=66560 (17 MiB -> GTT)",     &lay, vram, gtt_sm, 1, 64, 66560, 16u, 0);
    fails += run_case("u32-wrap guard (0x40000000 * 4 -> GTT)",   &lay, vram, gtt_sm, 1, 0x40000000u, 4, 16u, 0);

    /* 5. PLASM_CB_DESC_VRAM=0 disabled mode */
    fails += run_case("desc_vram_on=0 (64x1760 disabled -> GTT)", &lay, vram, gtt_sm, 0, 64, 1760, 64u * 1760u, 0);

    free(gtt_sm);
    for (uint32_t g = 0; g < TEST_N_GPUS; g++) {
        free(vram[g]);
    }

    if (fails == 0) {
        printf("=== ALL CB_DESC_VRAM BLOCK-TABLE REGRESSION TESTS PASSED ===\n");
    } else {
        fprintf(stderr, "=== %d CB_DESC_VRAM BLOCK-TABLE REGRESSION TESTS FAILED ===\n", fails);
    }
    return fails ? 1 : 0;
}
