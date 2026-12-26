# Flash indexer: MQA indexer scorer and indexer top-k

`k_dsv41_mqa_indexer` and `k_dsv41_indexer_topk` replace the two GPU kernels of the DSv4.1-Flash sparse-attention indexer:
- `k_dsv41_mqa_indexer` replaces `k_dsv41_index_h32`, the MQA scorer: score[key] = Σ over 32 heads of w_h · ReLU(q_h · k), with FP4 q and keys.
- `k_dsv41_indexer_topk` replaces `k_dsv41_select`, the top-512 selection over those scores.

Both produce bit-identical output to the kernels they replace. They read the same records: `Dsv41ScoreRecord` and `Dsv41SelectTask`.

The server does not load them yet. Integration needs an env flag and the changes listed under Open items below.

Together they take the per-step indexer kernel time from ~470 µs to ~330 µs on the 128k bench model.

## Build and check

Run from this directory. You need LLVM (`LLVM_BIN`, default `/opt/rocm/llvm/bin`) and NASM; no GPU is needed.

```sh
make -f MqaIndexer.mk mqa-indexer indexer-topk   # build/k_dsv41_mqa_indexer.bin, build/k_dsv41_indexer_topk.bin
```

`host/Makefile` `deps` (`make blobs`) runs both targets. The top-k target first runs `check_select_barriers.py`, which requires 9 barriers, each with drained LDS on every path. `k_dsv41_select` has 8; the cooperative emit adds one.

| Kernel | Grid | Workgroup | LDS | VGPRs | Kernarg |
|---|---|---:|---:|---:|---|
| k_dsv41_mqa_indexer | `dsv41_mqa_indexer_args()` | 128 (4 waves) | 13824 B | 224 | 24 B `Dsv41MqaIndexerArgs` |
| k_dsv41_indexer_topk | same as k_dsv41_select | 256 | 32808 B | 81 | same as k_dsv41_select (16 B) |

`Dsv41MqaIndexerArgs` and the helper `dsv41_mqa_indexer_args()` are in `dsv41_index.h`. The args are `Dsv41ScoreArgs` plus `ushift`, `wshift`:
- One wave scores 2^ushift consecutive 64-key tiles of one record.
- A workgroup has 2^wshift waves (wshift = 2).
- The helper picks the smallest ushift that gives at most 8192 waves, keeping ushift + wshift ≤ tile_shift.
- It returns the grid: (score_count << tile_shift) >> (ushift + wshift) workgroups.

Restriction: the MQA indexer builds key addresses with 32-bit offsets. Every group id must be below 2^23 (`DSV41_MQA_INDEXER_MAX_GID`): key plane < 4 GB, scale plane < 256 MB, i.e. fewer than 64M index keys per owner per rank. That covers, for example, 16 requests at 1M context (~256 MB). `dsv41_index.h` describes the offsets as 64-bit, and `dsv41_kvmem.c` does not enforce this limit yet.

## Measurements

Method:
- Hardware: GPU 0 of an MI455X.
- Driver: `P12_index/idx_bench` in asm-gen. Times are averages of 30 back-to-back launches after 3 warm-up launches.
- Model: one TP rank of the 128k decode step: 16 requests, 6 verify rows each, ctx 131072, shuffled pages.
- Per step = 3 ratio-2 layers (2, 8, 14) + 1 source layer (20) + 4 reindex layers (24, 28, 32, 36).
- The bench compares every score and maxima word bitwise against `k_dsv41_index_h32`: 22M words, 0 mismatches. The top-k output is byte-identical to the CPU reference on all three phases.

Unique TB/s = unique bytes / time, counting duplicated reads and writes once:
- distinct key groups × 8 keys × 68 B
- q / q_scale / weight rows (2304 B per row)
- score writes (256 B per tile per row)
- layer-20 maxima writes (32 B per tile per row)

Unique bytes per phase: ratio2 96.7 MB, source 199.5 MB, reindex 81.0 MB.

| per launch, µs (unique TB/s) | ratio2 | source | reindex | per step |
|---|---:|---:|---:|---:|
| k_dsv41_index_h32 | 17.7 (5.5) | 41.0 (4.9) | 10.2 (7.9) | 135 |
| **k_dsv41_mqa_indexer** | **13.45 (7.2)** | **27.5 (7.3)** | **8.6 (9.4)** | **102** |

| per launch, µs (level 1 / level 2) | ratio2 | source | reindex | per step |
|---|---:|---:|---:|---:|
| k_dsv41_select | 30.9 / 12.2 | 65.9 / 17.8 | 14.4 / 16.0 | 335 |
| **k_dsv41_indexer_topk** | **18.5 / 10.2** | **37.4 / 13.2** | **12.2 / 10.5** | **227** |

## MQA indexer design

The shipped kernel's work unit is one 64-key tile, scored by one wave for all of a record's rows (up to 6). For every row of every tile, it reloads the row's q (2 KB), q scale and weights from L2 and waits for them before the WMMAs.

The sum stays bit-exact because every design below keeps each score's arithmetic, in the same order:
- 4 WMMAs: `v_wmma_scale_f32_32x16x128_f4`, 32 heads × 16 keys each;
- ReLU;
- per subtile, 4 fixed multiply-add chains over the heads;
- the cross-half add;
- the row-end mask.

Each design was measured as an A/B against the previous step, in the same session; this explains the small differences between the "after" of one row and the "before" of the next. Per step = 3 × ratio2 + source + 4 × reindex.

| # | Design | ratio2 µs | source µs | reindex µs | per step µs |
|---|---|---|---|---|---|
| A | Persistent tiles, rows in LDS | 17.7 → 19.7 | 41.0 → 39.4 | 10.2 → 9.6 | 135 → 137 |
| B | ReLU as VOPD pairs | 19.7 → 18.3 | 39.4 → 35.9 | 9.6 → 9.5 | 137 → 129 |
| C | 4 waves share the rows | 18.7 → 16.75 | 36.3 → 35.0 | 9.4 → 9.4 | 130 → 123 |
| D | Pipelined rows, early tile-0 keys | 16.97 → 16.29 | 34.95 → 34.03 | 9.63 → 9.71 | 124 → 122 |
| E | Interleaved head-sum chains | 16.26 → 14.57 | 33.97 → 30.66 | 9.79 → 9.48 | 122 → 112 |
| F | Key address cleanup | 14.48 → 13.63 | 30.54 → 29.13 | 9.17 → 8.73 | 111 → 105 |
| G | Unmasked loop for fully visible tiles | 13.78 → 13.45 | 29.4 → 28.5 | 8.63 → 8.60 | 105 → 103 |
| H | Full-exec maxima store (layer 20) | — | 29.4 → 27.8 (alone); with G 27.5 | — | 103 → 102 |

**A. Persistent tiles, rows in LDS.**
- One wave owns 2^ushift consecutive tiles of a record.
- The record's q, q scale and weight rows (13.8 KB) are copied into LDS once with async loads, and the row loop reads them with `ds_load`.
- Row ends are loaded into SGPRs once.
- Tile i+1's keys and tile i+2's descriptors are loaded while tile i is scored.

On its own this was not faster. Profiling showed the shipped kernel was not latency-bound on those L2 reloads, as had been assumed. But every later step builds on this structure.

**B. ReLU as VOPD pairs.** ReLU is `v_max_num_f32` with 0. Issuing it as `v_dual_max_num_f32` pairs uses the same opcode, so the result is the same, but it takes half the issue slots: 16 ReLU per lane per WMMA become 8 issues. The kernel is VALU-heavy, so this is a direct win: −8% on source.

**C. 4 waves share the rows.**
- A workgroup of 4 waves holds one LDS copy of the record's rows. Row r is copied by wave r & 3, followed by one barrier.
- Copy traffic drops from 113 MB to 28 MB per launch.
- 8 waves per workgroup was no better, and 1 tile per wave (more, shorter waves) was worse.

**D. Pipelined rows and early tile-0 keys.**
- Row r+1's 9 LDS operand loads go out right after row r's LDS wait, into a second operand register set (A / B alternate).
- The wait for row r's score stores (`s_wait_xcnt`, before their data registers are reused) moves about 40 instructions later, into row r+1.
- The prologue issues tile 0/1 descriptors together with the row-end loads, and tile 0's keys before the workgroup barrier.

Stamps showed wave duration down 18% (7.0 → 5.8 µs on ratio2). The span improved only ~4%: the extra registers leave 4 instead of 5 waves per SIMD.

**E. Interleaved head-sum chains: the largest single gain.**
- Each subtile's head sum is 2 packed accumulator chains: `v_pk_mul` then 3 `v_pk_fma`, products 0,4,8,12 and 2,6,10,14.
- A packed FMA's result is usable about 4.6 cycles after issue. A microbenchmark measured an accumulation chain at 2.32 cycles per FMA with 2 chains in flight, and 1.25 with 4 or more.
- The kernel now processes subtiles in pairs and alternates the two subtiles' chains, so 4 accumulators are in flight. Same instructions, same per-subtile order, so the result is bit-exact.
- Result: −10% on ratio2 and source.

**F. Key address cleanup.** Address math for a tile's 4 key groups (scale + 2 × 16 B of data per lane):
- Before: each group was one serial chain through a shared temp and VCC: 13 VALU, including two 4-cycle `v_mad_u64_u32`, 32 back-to-back dependent pairs per tile.
- Now the groups interleave stage by stage, with 1 compare per tile.
- Each address is a 32-bit `v_lshl_add_u32` offset on a scalar base (`global_load … vOff, s[base]`), with per-lane constants set once: 7 VALU per group.
- The maxima store offset moved from every row to once per tile.

Result: −5 to −6% on every phase. The 32-bit offsets cause the pool restriction above.

**G. Unmasked loop for fully visible tiles.**
- Per tile, one compare decides whether every key id is below the smallest row end. Padded blocks carry id −1 and always fail the test.
- If so, the rows run a second copy of the row loop without the per-output-pair `v_cmp` / `v_cndmask`.
- Almost every tile qualifies; the kernel grows from 7 KB to 11 KB.

**H. Full-exec maxima store (layer 20).** For each row and 8-key block, the maximum is reduced across the block's 8 lanes with DPP, so all 8 lanes hold the same value, and their store offsets are already the same.
- Before: the store set exec to one lane per block, with an `s_wait_xcnt 0` before and after the exec switch.
- Now every lane stores, with no exec switch and no waits.
- The reduction runs in registers that the next row writes only after its own store wait.
- The maxima pointer advances after that wait.

Result: −5% on source; the other phases have no maxima.

**Tried and dropped.** Each of these was bit-exact but not faster:
- dynamic tile claiming (device counters, 1 to 4 tiles per claim): +15 to +60%;
- a one-round grid with a claimed tail or `s_setprio` by remaining work;
- ping-pong of math and memory groups across workgroup barriers;
- 128 keys per row iteration (14% fewer instructions);
- a 168-VGPR build for 6 waves per SIMD;
- issuing the next row's first WMMAs early;
- reordering the row tail so short dependencies sit apart.

Lesson: at 4 waves per SIMD, the other waves hide single-instruction dependencies. What paid off was breaking long serial chains (E) and removing instructions (B, F, G, H).

**Where it stands.** Under this kernel the GPU sits at its 2500 W power cap, with the shader clock at ~1700–1860 MHz. A floor counting only non-overlappable VALU and WMMA issue (~101 cycles per tile-row) is 7.4 / 16.2 / 3.6 µs at that clock. The kernel runs at 55% / 59% / 42% of that floor. In reindex, fixed cost (launch, wave dispatch, prologue) is most of the time.

## Indexer top-k design

Same algorithm as `k_dsv41_select`: per task tile, a radix select with an estimated first-pass window, exact ties, and the same emit rules (lift, physical, mapped). The table above gives the two-level launch times; two changes produce them.

**1. Lane-indexed histogram copies.**
- On gfx1250 an LDS atomic serializes lanes that hit the same address, and the atomic unit is shared by the workgroups on a CU.
- Raw scores cluster in a few bins of the first pass. With 3 workgroups per CU, that pass took 7.0 µs median and up to 23 µs (ratio2 / source level 1, from stamps). With 1 workgroup per CU it took 1.9 µs. Plain stores took 2.2 µs; atomics to lane-unique addresses 0.8 µs.
- Each wave's 256-bin histogram is now spread over C = 4 copies, interleaved [bin][copy]; lane l adds into copy l & 3. The bin sums read the 4 copies with one 128-bit load.
- First-pass bump (median, ratio2 level 1): 7.0 → 3.1 µs.
- C = 2 and C = 8 were measured: C = 2 is slower at level 1 (21.8 vs 18.5 µs), C = 8 slower everywhere (LDS, VGPRs).
- LDS grows from 8232 to 32808 B.

**2. Cooperative emit.**
- Before: each thread walked its own winners with dependent global loads (score, id, page id, then store). Winners cluster in a few threads, so the final-level emit took 8–9 µs on source and reindex.
- Now each winner's tile position goes to an LDS list in output order (it overlays the dead histograms, plus one barrier). Then all 256 threads load scores and ids, then page ids, then store, with each stage's loads in flight together.
- Final-level emit: 8–9 → 1.3–4.0 µs.

Per launch, level 1 / level 2, µs:

| phase | k_dsv41_select | k_dsv41_indexer_topk |
|---|---:|---:|
| ratio2 | 30.9 / 12.2 | 18.5 / 10.2 |
| source | 65.9 / 17.8 | 37.4 / 13.2 |
| reindex | 14.4 / 16.0 | 12.2 / 10.5 |

The per-step total goes from 335 to 227 µs.

Tried and dropped: fusing level 2 into level 1 with a last-arriving-workgroup merge. It was no faster (source 58.9 vs 52.2 µs): back-to-back launches already overlap, and the merge stays on the critical path.

## Open items

- **Engine integration behind an env flag:**
  - MQA indexer:
    - `K_INDEX_H32` entry: block 128, LDS 13824, kernarg 24, blob `k_dsv41_mqa_indexer.bin`.
    - `Dsv41IndexBound.score[]` becomes `Dsv41MqaIndexerArgs`, and the grid comes from `dsv41_mqa_indexer_args()`.
    - Update the karg-size and grid asserts in `host/plan/index_validate.c`, `index_test.c` and `test_kargs.c`.
  - Top-k: `K_SELECT` entry LDS 8232 → 32808, blob `k_dsv41_indexer_topk.bin`; kernargs and grid are unchanged.
  - Enforce the group-id limit for the MQA indexer: in `dsv41_kvmem.c`, or as a fallback to the shipped scorer.
  - Then an end-to-end A/B at 128k context.
- **Mixed context lengths:** the record-major grid pads every record to the longest one. Measure a mixed-length batch before choosing a grid.
- **Request-split TP4:** today every rank scores and selects all 96 rows. Splitting by request would cut that 4×, at the cost of an all-gather of the top-512 lists.
