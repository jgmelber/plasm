// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_INDEX_H
#define DSV41_INDEX_H
#include <stdint.h>

/* One H32 tile is eight groups of eight keys. The group IDs address two
 * separate planes. The data offset is (uint64_t)gid * 512. The scale
 * offset is (uint64_t)gid * 32. No flag bits are embedded in IDs. */
typedef struct { uint32_t gid[8]; } Dsv41IndexTile;
typedef struct {
    const uint32_t *pids;  /* logical 16-token block -> full pool page ID */
    uint32_t n_pages;      /* readable length of pids */
    uint32_t capacity;     /* physical pages, at most 2^32 rows */
    uint32_t n_keys;       /* includes new visible keys, excludes stale speculative tail */
    uint32_t ratio;        /* 1 or 2 */
} Dsv41IndexView;

/* Fill count consecutive descriptors, beginning at logical 64-key tile first.
 * Output is indexed from 0, even when first is nonzero. The optional direct
 * array contains one bool per descriptor. A direct tile starts at gid[0]*8
 * physical rows, possibly at a nonzero offset in a 64-row region. Partial
 * tiles gather instead. Ignore the output on error. Return 0 or -1.
 * Caller retains the referenced pages while the descriptors are in use. */
int dsv41_index_tiles(const Dsv41IndexView *view, uint32_t first, uint32_t count,
                      Dsv41IndexTile *tiles, uint8_t *direct);

/* CPU oracle for the candidate mapping that runs after layer 20. Blocks
 * are unique logical block IDs in the desired order. For reindex and lift,\n * sort by logical ID and force the newest visible block to +inf during\n * selection only. DSV41_SELECT_BLOCKS in dsv41_select.h does this.\n * count is the number
 * of live blocks, not the padded storage length. The device keeps logical
 * block IDs for masking, stable tie order and translating the winners. */
int dsv41_index_candidates(const Dsv41IndexView *view, const uint32_t *blocks,
                           uint32_t count, Dsv41IndexTile *tiles);

/* One record per request for dense scans. For a candidate scan with a
 * different selection per query, give each query its own record and rows=1.
 * Pointers are 64-bit byte addresses. All strides below are bytes. */
typedef struct {
    uint64_t q;          /* [rows,32,64] packed E2M1 */
    uint64_t q_scale;    /* [rows,32,4] UE8M0 */
    uint64_t weight;     /* [rows,32] fp32, signed, already scaled by 1/64 */
    uint64_t key;        /* [num_physical_groups,8,64] */
    uint64_t key_scale;  /* [num_physical_groups,8,4] */
    uint64_t tiles;      /* [ceil(n_blocks/8)] Dsv41IndexTile */
    uint64_t scores;     /* float, row_stride >= 256*ceil(n_blocks/8) */
    uint64_t row_ends;   /* [rows] uint32 exclusive absolute visible key count */
    uint64_t blocks;     /* 0 for dense, else uint32 IDs padded to 8 */
    uint32_t rows;       /* 1..6. All rows share this key list */
    uint32_t row_stride;
    uint32_t n_blocks;   /* count of live 8-key blocks */
    uint32_t maxima_stride; /* bytes, >= 32*ceil(n_blocks/8) if enabled */
    uint64_t maxima;        /* optional [rows, padded_blocks] float32 */
} Dsv41ScoreRecord;

typedef struct {
    uint64_t records;
    uint32_t tile_shift; /* ceil(log2(maximum tiles per record)), 0 for one */
    uint32_t tile_mask;  /* (1u << tile_shift) - 1 */
} Dsv41ScoreArgs;

/* k_dsv41_mqa_indexer kernargs: the score args plus the persistent split. A wave scores 1 << ushift
 * consecutive tiles of one record; a WG of 32 << wshift lanes shares one LDS copy of the record's rows.
 * Requires ushift + wshift <= tile_shift. The kernel uses 32-bit key offsets: every gid must be below
 * 2^23 (key plane < 4 GB, scale plane < 256 MB), narrower than the 64-bit offsets described above. */
typedef struct {
    Dsv41ScoreArgs score;
    uint32_t ushift, wshift;
} Dsv41MqaIndexerArgs;
#define DSV41_MQA_INDEXER_WSHIFT 2u     /* 4 waves a WG: block 128 */
#define DSV41_MQA_INDEXER_WAVES 8192u   /* the split aims at no more waves than this */
#define DSV41_MQA_INDEXER_LDS 13824u
#define DSV41_MQA_INDEXER_MAX_GID (1u << 23)
/* Fill the args from a score plan (score args and record count). Returns the grid in WGs, 0 if the
 * records are too short for a 4-wave WG (tile_shift < 2) or there are none. */
static inline uint32_t dsv41_mqa_indexer_args(const Dsv41ScoreArgs *s, uint32_t score_count,
                                              Dsv41MqaIndexerArgs *out) {
    const uint32_t w = DSV41_MQA_INDEXER_WSHIFT;
    if (!s || !out || !score_count || s->tile_shift < w) return 0;
    const uint32_t groups = score_count << s->tile_shift;
    uint32_t u = 0;
    while ((groups >> u) > DSV41_MQA_INDEXER_WAVES && u + w < s->tile_shift) u++;
    *out = (Dsv41MqaIndexerArgs){*s, u, w};
    return groups >> (u + w);
}

typedef char dsv41_record_size[(sizeof(Dsv41ScoreRecord)==96)?1:-1];
typedef char dsv41_args_size[(sizeof(Dsv41ScoreArgs)==16)?1:-1];
typedef char dsv41_mqa_args_size[(sizeof(Dsv41MqaIndexerArgs)==24)?1:-1];
#endif
